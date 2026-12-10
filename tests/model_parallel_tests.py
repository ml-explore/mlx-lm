# Copyright © 2026 Apple Inc.

import importlib
import unittest
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers.distributed import PipelineMixin
from mlx_lm.models import model_package, muse_spark, qwen2, qwen3_moe, qwen3_next
from mlx_lm.models.cache import (
    BatchKVCache,
    BatchRotatingKVCache,
    RotatingKVCache,
    make_prompt_cache,
)
from mlx_lm.models.muse_spark import layers as muse_layers
from mlx_lm.models.muse_spark import model as muse_model
from mlx_lm.utils import quantize_model

MUSE_SPARK_OPEN = {
    "model_type": "muse_spark",
    "text_config": {
        "vocab_size": 128,
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "layer_rope_theta": [10000.0, 10000.0, 10000.0, 0],
        "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
        "sliding_window": 8,
        "final_logit_softcapping": 20.0,
        "output_multiplier": 1.0,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "moe_hidden_size": 64,
        "moe_intermediate_size": 128,
    },
}


class Group:
    def __init__(self, rank, size):
        self._rank, self._size = rank, size

    def rank(self):
        return self._rank

    def size(self):
        return self._size


class Stage(PipelineMixin):
    def __init__(self, num_layers):
        super().__init__()
        self.layers = list(range(num_layers))


class TestModelParallel(unittest.TestCase):

    def test_shard(self):
        test_configs = [
            {
                "model_type": "deepseek_v3",
                "vocab_size": 1024,
                "hidden_size": 128,
                "intermediate_size": 256,
                "moe_intermediate_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "n_routed_experts": 4,
                "n_group": 2,
                "topk_group": 1,
                "num_experts_per_tok": 2,
                "n_shared_experts": 1,
                "kv_lora_rank": 4,
                "q_lora_rank": 4,
                "qk_rope_head_dim": 32,
                "v_head_dim": 16,
                "qk_nope_head_dim": 32,
                "rope_scaling": {
                    "beta_fast": 32,
                    "beta_slow": 1,
                    "factor": 40,
                    "mscale": 1.0,
                    "mscale_all_dim": 1.0,
                    "original_max_position_embeddings": 4096,
                    "type": "yarn",
                },
            },
            {
                "model_type": "llama",
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "intermediate_size": 256,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "rms_norm_eps": 1e-5,
                "vocab_size": 128,
                "sliding_window": 4,
                "layer_types": [
                    "full_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention",
                ],
                "tie_word_embeddings": False,
                "rope_theta": 10000.0,
            },
            {
                "model_type": "glm4_moe_lite",
                "vocab_size": 1000,
                "hidden_size": 64,
                "intermediate_size": 128,
                "moe_intermediate_size": 32,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "n_shared_experts": 1,
                "n_routed_experts": 4,
                "routed_scaling_factor": 1.0,
                "kv_lora_rank": 8,
                "q_lora_rank": 8,
                "qk_rope_head_dim": 8,
                "qk_nope_head_dim": 16,
                "v_head_dim": 8,
                "topk_method": "noaux_tc",
                "scoring_func": "sigmoid",
                "norm_topk_prob": True,
                "n_group": 1,
                "topk_group": 1,
                "num_experts_per_tok": 2,
                "moe_layer_freq": 1,
                "first_k_dense_replace": 1,
                "max_position_embeddings": 256,
                "rms_norm_eps": 1e-5,
                "rope_theta": 1000,
                "rope_scaling": None,
                "attention_bias": False,
                "partial_rotary_factor": 1.0,
                "tie_word_embeddings": False,
                "num_nextn_predict_layers": 1,
            },
            {
                "model_type": "qwen3_moe",
                "vocab_size": 128,
                "hidden_size": 64,
                "intermediate_size": 128,
                "moe_intermediate_size": 32,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "decoder_sparse_step": 1,
                "mlp_only_layers": [0],
                "norm_topk_prob": True,
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "max_position_embeddings": 256,
                "tie_word_embeddings": False,
            },
            MUSE_SPARK_OPEN,
        ]
        mx.random.seed(0)
        for config in test_configs:
            model_type = config["model_type"]
            with self.subTest(f"Testing {model_type}", model_type=model_type):
                arch = importlib.import_module(f"mlx_lm.models.{model_package(config)}")
                args = arch.ModelArgs.from_dict(config)
                model = arch.Model(args)
                vocab_size = args.vocab_size
                x = mx.random.randint(0, vocab_size, shape=(32, 4))
                expected = model(x)
                model.shard()
                out = model(x)
                self.assertTrue(mx.allclose(expected, out, rtol=1e-3, atol=1e-3))

    def test_pipeline(self):
        test_configs = [
            {
                "model_type": "qwen3_moe",
                "vocab_size": 128,
                "hidden_size": 64,
                "intermediate_size": 128,
                "moe_intermediate_size": 32,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "decoder_sparse_step": 1,
                "mlp_only_layers": [0],
                "norm_topk_prob": True,
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "max_position_embeddings": 256,
                "tie_word_embeddings": False,
            },
            {
                "model_type": "deepseek_v32",
                "vocab_size": 128,
                "hidden_size": 64,
                "index_head_dim": 16,
                "index_n_heads": 2,
                "index_topk": 4,
                "intermediate_size": 128,
                "moe_intermediate_size": 32,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "n_shared_experts": 1,
                "n_routed_experts": 4,
                "kv_lora_rank": 8,
                "q_lora_rank": 8,
                "qk_rope_head_dim": 8,
                "v_head_dim": 16,
                "qk_nope_head_dim": 16,
                "num_experts_per_tok": 2,
                "first_k_dense_replace": 1,
                "max_position_embeddings": 256,
            },
            {
                "model_type": "qwen2",
                "vocab_size": 128,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "max_position_embeddings": 256,
                "tie_word_embeddings": False,
            },
            {
                "model_type": "qwen3_next",
                "vocab_size": 128,
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "linear_num_value_heads": 4,
                "linear_num_key_heads": 2,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "decoder_sparse_step": 1,
                "shared_expert_intermediate_size": 32,
                "mlp_only_layers": [0],
                "moe_intermediate_size": 32,
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "max_position_embeddings": 256,
                "full_attention_interval": 4,
            },
            MUSE_SPARK_OPEN,
        ]
        mx.random.seed(0)
        for config in test_configs:
            model_type = config["model_type"]
            with self.subTest(f"Testing {model_type}", model_type=model_type):
                arch = importlib.import_module(f"mlx_lm.models.{model_package(config)}")
                args = arch.ModelArgs.from_dict(config)
                model = arch.Model(args)
                vocab_size = args.vocab_size
                x = mx.random.randint(0, vocab_size, shape=(32, 4))
                expected = model(x)
                model.model.pipeline(mx.distributed.init())
                out = model(x)
                self.assertTrue(mx.allclose(expected, out, rtol=1e-3, atol=1e-3))

    def test_muse_spark_decode(self):
        # Prefill uses the whole pooler; decode steps of one token use the
        # row-split pooler and unpooler.
        for mode in (None, "nvfp4"):
            with self.subTest(mode=mode):
                mx.random.seed(0)
                args = muse_spark.ModelArgs.from_dict(MUSE_SPARK_OPEN)
                model = muse_spark.Model(args)
                if mode is not None:
                    quantize_model(model, {}, None, None, mode=mode, global_scale=True)
                x = mx.random.randint(0, args.text.vocab_size, shape=(1, 13))

                def run():
                    cache = make_prompt_cache(model)
                    outputs = [model(x[:, :10], cache=cache)]
                    for i in range(10, 13):
                        outputs.append(model(x[:, i : i + 1], cache=cache))
                    return outputs

                expected = run()
                model.shard()
                for e, out in zip(expected, run()):
                    self.assertTrue(mx.allclose(e, out, rtol=1e-3, atol=1e-3))

    def test_muse_spark_token_split(self):
        # Prefill on 2 or more ranks: the token split gives the same logits as
        # the stock path, at every position. More than 2 ranks: with the sums in
        # rank order on both paths (the backend can add them in another order).
        group = mx.distributed.init()
        N = group.size()
        if N == 1:
            self.skipTest("Needs 2 or more ranks.")
        # Ring and MPI have no sum_scatter: the test gives them one.
        native = muse_layers.supports_sum_scatter(group)

        def create(dtype, mode=None, **text):
            mx.random.seed(0)
            # Sizes that N divides. These are MUSE_SPARK_OPEN's for 2 ranks.
            sizes = {
                "vocab_size": 64 * N,
                "hidden_size": 32 * N,
                "num_attention_heads": 2 * N,
                "num_key_value_heads": N,
                "moe_hidden_size": 32 * N,
                "moe_intermediate_size": 64 * N,
            }
            # Not 1: the split must apply them.
            scales = {"output_multiplier": 2**-0.5, "routed_scaling_factor": 1.5}
            config = {
                **MUSE_SPARK_OPEN,
                "text_config": {
                    **MUSE_SPARK_OPEN["text_config"],
                    **sizes,
                    **scales,
                    **text,
                },
            }
            model = muse_spark.Model(muse_spark.ModelArgs.from_dict(config))
            model.set_dtype(dtype)
            coefficients = muse_layers.residual_gate_coefficients
            norms = [model.model.language_model.norm]
            for layer in model.layers:
                # Random router in fp32, as in the checkpoint: with zeros every
                # token picks the same experts.
                gate = layer.mlp.gate
                shape = gate.weight.shape
                gate.weight = mx.random.normal(shape) * shape[1] ** -0.5
                # Random router bias, residual gates and norms: with the default
                # values, a wrong one in the split gives the same results.
                gate.e_score_correction_bias = mx.random.normal(shape[:1]) * 0.1
                dim = shape[1]
                layer.add_attn_alpha, layer.add_attn_beta = coefficients(
                    mx.random.normal((dim,))
                )
                layer.add_ffn_alpha, layer.add_ffn_beta = coefficients(
                    mx.random.normal((dim,))
                )
                norms += [
                    layer.input_layernorm,
                    layer.pre_feedforward_layernorm,
                    layer.post_feedforward_layernorm,
                    layer.mlp.pre_expert_norm,
                    layer.mlp.experts.post_expert_norm,
                ]
            for norm in norms:
                w = norm.weight
                norm.weight = (1 + 0.2 * mx.random.normal(w.shape)).astype(w.dtype)
            if mode == "nvfp4 o_proj":
                nn.quantize(
                    model,
                    group_size=16,
                    bits=4,
                    mode="nvfp4",
                    class_predicate=lambda path, _: path.endswith("o_proj"),
                )
            elif mode == "8-bit attention":
                # 8-bit attention and NVFP4 experts, as in mlx-community's oQ4e. Its
                # 8-bit pooler is left out: at these small sizes a quantized matmul
                # gives other results for fewer rows (not at Muse Spark's sizes).
                quantize_model(model, {}, None, None, mode="nvfp4", global_scale=True)
                projections = ("o_proj", "qkvg_proj")
                nn.quantize(
                    model,
                    group_size=32,
                    bits=8,
                    mode="affine",
                    class_predicate=lambda path, _: path.endswith(projections),
                )
            model.shard(group)
            mx.eval(model.parameters())
            return model

        # Chunks around the threshold, odd chunks, decode steps past the window
        # (the sliding caches wrap), then more chunks.
        schedule = [2048, 1025, 512, 513, 511, 256, 255, ("d", 10), 700, 9]
        if N > 2:
            # Around the threshold, with up to N - 1 rows that all ranks keep.
            t = muse_model.TOKEN_SPLIT_MIN_ROWS * N
            schedule[1:1] = [t + N - 1, t, t - 1]
        n = sum(x for x in schedule if isinstance(x, int))
        # The same tokens on all ranks.
        x = mx.random.randint(0, 128, shape=(2, n), key=mx.random.key(1))

        def run(model, batch=1, padding=None, schedule=schedule, tokens=x):
            cache = make_prompt_cache(model)
            if padding is not None:
                cache = [
                    (
                        BatchRotatingKVCache(c.max_size, padding)
                        if isinstance(c, RotatingKVCache)
                        else BatchKVCache(padding)
                    )
                    for c in cache
                ]
            outputs, pos = [], 0
            for item in schedule:
                if isinstance(item, tuple):
                    for _ in range(item[1]):
                        y = mx.argmax(outputs[-1][:, -1:], axis=-1)
                        outputs.append(model(y, cache=cache))
                        mx.eval(outputs[-1])
                    continue
                outputs.append(model(tokens[:batch, pos : pos + item], cache=cache))
                mx.eval(outputs[-1], [c.state for c in cache])
                pos += item
            return mx.concatenate(outputs, axis=1)

        no_split = patch.object(muse_model, "TOKEN_SPLIT_MIN_ROWS", 1 << 30)
        one_call = patch.object(muse_layers, "WINDOW_QUERY_BLOCK", 1 << 30)

        def check(model, split, **kwargs):
            with no_split, one_call:
                expected = run(model, **kwargs)
            sum_own_rows = muse_layers.sum_own_rows
            scatter = mx.distributed.sum_scatter
            with patch.object(muse_layers, "sum_own_rows", wraps=sum_own_rows) as f:
                with patch.object(mx.distributed, "sum_scatter", wraps=scatter) as g:
                    out = run(model, **kwargs)
            self.assertTrue(mx.array_equal(expected, out))
            self.assertEqual(f.called, split)
            # The split sums with sum_scatter: all_sum would send twice the bytes.
            self.assertEqual(g.called, split)
            return [c.args[0].shape[0] for c in f.call_args_list]

        if N > 2 or not native:
            # The sums in rank order, for the stock path and the split.
            def rank_sum(x, *, group=None, stream=None):
                parts = mx.distributed.all_gather(x[None], group=group)
                return sum(parts[1:], parts[0])

            def sum_scatter(x, *, group=None, stream=None):
                # As the real op: N must divide the rows.
                assert x.shape[0] % N == 0
                m, r = x.shape[0] // N, group.rank()
                return rank_sum(x, group=group)[r * m : (r + 1) * m]

            self.enterContext(patch.object(mx.distributed, "all_sum", rank_sum))
            self.enterContext(patch.object(mx.distributed, "sum_scatter", sum_scatter))

        cases = [(dtype, None, {}, schedule) for dtype in (mx.bfloat16, mx.float32)]
        cases += [
            # A quantized o_proj: the split uses its quantized partial products.
            (mx.bfloat16, "nvfp4 o_proj", {}, schedule),
            (mx.bfloat16, "8-bit attention", {}, schedule),
            # A router of this size gives other results for fewer rows (chunk 2048) and
            # for more rows (chunk 1025). 4096 x 4096 projections: the same matmul
            # kernel for fewer rows, also without NAX.
            (
                mx.float32,
                None,
                {
                    "hidden_size": 4096 // N * N,
                    "moe_hidden_size": 4096 // N * N,
                    "moe_intermediate_size": 32 * N,
                    "num_local_experts": 256,
                },
                [2048, 1025],
            ),
        ]
        for dtype, mode, text, steps in cases:
            with self.subTest(dtype=dtype, mode=mode, **text):
                check(create(dtype, mode, **text), split=True, schedule=steps)

        # The windowed attention: head_dim 64 has the fused attention kernel, so the
        # longer chunks run as blocks.
        sdpa = mx.fast.scaled_dot_product_attention
        model = create(mx.bfloat16, head_dim=64, sliding_window=64)
        wrap = patch.object(mx.fast, "scaled_dot_product_attention", wraps=sdpa)
        with self.subTest(window="blocks"):
            with wrap as f:
                check(model, split=True)
            queries = [c.args[0].shape[2] for c in f.call_args_list]
            self.assertTrue([q for q in queries if q > 1 and q not in schedule])

        model = create(mx.bfloat16)
        # A chunk that N divides: only sum_scatter sums, 2 calls per layer.
        L = muse_model.TOKEN_SPLIT_MIN_ROWS * N
        all_sum, scatter = mx.distributed.all_sum, mx.distributed.sum_scatter
        with patch.object(mx.distributed, "all_sum", wraps=all_sum) as a:
            with patch.object(mx.distributed, "sum_scatter", wraps=scatter) as s:
                mx.eval(model(x[:1, :L], cache=make_prompt_cache(model)))
        self.assertFalse(a.called)
        rows = [c.args[0].shape[0] for c in s.call_args_list]
        self.assertEqual(rows, [L] * 2 * len(model.layers))

        with self.subTest(batch=2, padding=[0, 37]):
            check(model, split=True, batch=2, padding=[0, 37])

        # The threshold counts B * L rows: decode of B sequences also splits.
        B = 300 * N + N - 1
        y = mx.random.randint(0, 128, shape=(B, 12), key=mx.random.key(2))
        with self.subTest(batch=B):
            rows = check(model, split=True, batch=B, schedule=[12, ("d", 3)], tokens=y)
            self.assertIn(B, rows)

        # Without a cache (training): the stock path.
        model = create(mx.float32)
        tokens = x[:1, : 300 * N]
        with no_split, one_call:
            expected = model(tokens)
        with patch.object(muse_layers, "sum_own_rows", side_effect=AssertionError):
            self.assertTrue(mx.array_equal(expected, model(tokens)))

        # A backend without sum_scatter (ring, MPI): the stock path.
        error = RuntimeError("[ring] sum_scatter not supported.")
        with patch.object(mx.distributed, "sum_scatter", side_effect=error):
            model = create(mx.bfloat16)
            self.assertFalse(model.model.language_model.has_sum_scatter)
            with self.subTest(sum_scatter=False):
                check(model, split=False)

    def test_pipeline_layer_assignment(self):
        def assignment(num_layers, size, split=None):
            blocks = []
            for rank in range(size):
                stage = Stage(num_layers)
                stage.pipeline(Group(rank, size), split=split)
                blocks.append(stage.pipeline_layers)
            return blocks

        # Every layer must run on exactly one rank, also when the layer count
        # does not divide evenly. The uneven cases dropped layers before.
        for num_layers, size in [(4, 2), (7, 2), (10, 4), (48, 3), (62, 4), (5, 5)]:
            blocks = assignment(num_layers, size)
            assigned = sorted(l for block in blocks for l in block)
            self.assertEqual(assigned, list(range(num_layers)), (num_layers, size))
            # Stage order is reverse rank order: the last rank runs the first
            # layers and rank 0 runs the last layers.
            self.assertEqual(blocks[size - 1][0], 0)
            self.assertEqual(blocks[0][-1], num_layers - 1)
            for block in blocks:
                self.assertEqual(block, list(range(block[0], block[-1] + 1)))

        # An explicit split sets the layer count per rank.
        blocks = assignment(4, 2, split=[1, 3])
        self.assertEqual(blocks[0], [3])
        self.assertEqual(blocks[1], [0, 1, 2])
        blocks = assignment(10, 3, split=[2, 3, 5])
        self.assertEqual([len(b) for b in blocks], [2, 3, 5])
        self.assertEqual(sorted(l for b in blocks for l in b), list(range(10)))

        # A bad split is an error, not a silent bad assignment.
        with self.assertRaisesRegex(ValueError, "3 entries for group size 2"):
            assignment(4, 2, split=[1, 1, 2])
        with self.assertRaisesRegex(ValueError, "positive and sum to 4 layers"):
            assignment(4, 2, split=[0, 4])
        with self.assertRaisesRegex(ValueError, "positive and sum to 4 layers"):
            assignment(4, 2, split=[2, 3])

    def test_pipeline_uneven_model(self):
        # 7 layers on 2 ranks: layer 3 ran on no rank before this fix.
        config = {
            "model_type": "qwen3_moe",
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "moe_intermediate_size": 32,
            "num_hidden_layers": 7,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [0],
            "norm_topk_prob": True,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "max_position_embeddings": 256,
            "tie_word_embeddings": False,
        }

        size = 2
        qwen2_config = {
            "model_type": "qwen2",
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 7,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "max_position_embeddings": 256,
            "tie_word_embeddings": False,
        }
        qwen3_next_config = {
            "model_type": "qwen3_next",
            "vocab_size": 128,
            "hidden_size": 64,
            "num_hidden_layers": 7,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "linear_num_value_heads": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "decoder_sparse_step": 1,
            "shared_expert_intermediate_size": 32,
            "mlp_only_layers": [0],
            "moe_intermediate_size": 32,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "max_position_embeddings": 256,
            "full_attention_interval": 4,
        }
        for arch, arch_config in (
            (qwen3_moe, config),
            (qwen2, qwen2_config),
            (qwen3_next, qwen3_next_config),
        ):
            with self.subTest(model_type=arch_config["model_type"]):
                args = arch.ModelArgs.from_dict(arch_config)
                assigned = []
                for rank in range(size):
                    model = arch.Model(args)
                    model.model.pipeline(Group(rank, size))
                    assigned.extend(
                        i for i, l in enumerate(model.model.layers) if l is not None
                    )
                self.assertEqual(sorted(assigned), list(range(7)))

        # Hybrid edge case: 7 layers on 2 ranks puts layers 0-2 (all linear,
        # full_attention_interval=4) on the last rank; its rescan must leave
        # fa_idx as None rather than pointing at a wrong layer. Rank 0 holds
        # layers 3-6, so its full-attention layer sits at local index 0.
        args = qwen3_next.ModelArgs.from_dict(qwen3_next_config)
        model = qwen3_next.Model(args)
        model.model.pipeline(Group(1, size))
        self.assertIsNone(model.model.fa_idx)
        self.assertEqual(model.model.ssm_idx, 0)
        model = qwen3_next.Model(args)
        model.model.pipeline(Group(0, size))
        self.assertEqual(model.model.fa_idx, 0)
        self.assertEqual(model.model.ssm_idx, 1)

        args = qwen3_next.ModelArgs.from_dict(
            {**qwen3_next_config, "full_attention_interval": 1}
        )
        for rank in range(size):
            model = qwen3_next.Model(args)
            model.model.pipeline(Group(rank, size))
            self.assertIsNone(model.model.ssm_idx)
            self.assertEqual(model.model.fa_idx, 0)


if __name__ == "__main__":
    unittest.main()
