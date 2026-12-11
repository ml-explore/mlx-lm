# Copyright © 2025 Apple Inc.

import unittest
from contextlib import contextmanager
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_map

from mlx_lm.tuner.trainer import iterate_batches


class MockDistributedGroup:
    def __init__(self, rank, size):
        self._rank = rank
        self._size = size

    def rank(self):
        return self._rank

    def size(self):
        return self._size


class TestTunerTrainer(unittest.TestCase):
    def test_iterate_batches_ddp(self):
        group = MockDistributedGroup(0, 1)

        def run(rank, size, batch):
            group._rank = rank
            group._size = size

            data = mx.arange(128).reshape(-1, 1).tolist()
            data = [(d, 0) for d in data]

            samples = set()
            for b, _ in iterate_batches(data, batch, 1, comm_group=group):
                samples.add(tuple(mx.flatten(b).tolist()))

            ref_batches = mx.arange(128).reshape(-1, batch).tolist()
            for b in ref_batches:
                self.assertTrue(tuple(b[rank::size]) in samples)

        run(0, 1, 4)
        run(0, 1, 8)
        run(0, 2, 8)
        run(1, 2, 8)
        run(0, 4, 8)
        run(1, 4, 8)
        run(2, 4, 8)
        run(3, 4, 8)

    def test_iterate_batches_seed(self):
        # One distinct token id per row so the batch order is observable.
        data = [([i + 1] * 8, 0) for i in range(64)]

        def order(seed, consume=0):
            np.random.seed(1)
            if consume:
                # Stand-in for anything else drawing from numpy in between.
                np.random.rand(consume)
            batches = iterate_batches(data, 4, 8, loop=True, seed=seed)
            return [b[0].tolist()[0] for b, _ in zip(batches, range(5))]

        # seed=0 must be honored like any other seed. It is also the default
        # in mlx_lm.lora's CONFIG_DEFAULTS, so `if seed:` silently dropped it.
        for seed in (0, 42):
            with self.subTest(seed=seed):
                self.assertEqual(order(seed), order(seed, consume=3))

        self.assertNotEqual(order(0), order(42))

    def _assert_backward(self, model):
        tokens = mx.array([[1, 2, 3, 4]], dtype=mx.int32)

        def loss_fn(current_model, inputs):
            return current_model(inputs).mean()

        loss, gradients = nn.value_and_grad(model, loss_fn)(model, tokens)
        mx.eval(loss, gradients)
        self.assertTrue(mx.isfinite(loss).item())

    def test_qwen3_moe_backward(self):
        from mlx_lm.models import qwen3_moe

        model = qwen3_moe.Model(
            qwen3_moe.ModelArgs(
                model_type="qwen3_moe",
                hidden_size=16,
                num_hidden_layers=1,
                intermediate_size=32,
                num_attention_heads=4,
                num_experts=4,
                num_experts_per_tok=2,
                decoder_sparse_step=1,
                mlp_only_layers=[],
                moe_intermediate_size=16,
                rms_norm_eps=1e-6,
                vocab_size=32,
                num_key_value_heads=2,
                head_dim=4,
                rope_theta=10_000.0,
                tie_word_embeddings=False,
                max_position_embeddings=128,
                norm_topk_prob=True,
            )
        )
        self._assert_backward(model)

    def test_granitemoe_backward(self):
        from mlx_lm.models import granitemoe

        model = granitemoe.Model(
            granitemoe.ModelArgs(
                model_type="granitemoe",
                hidden_size=16,
                num_hidden_layers=1,
                intermediate_size=32,
                num_attention_heads=4,
                rms_norm_eps=1e-6,
                vocab_size=32,
                logits_scaling=1.0,
                attention_multiplier=1.0,
                embedding_multiplier=1.0,
                residual_multiplier=1.0,
                max_position_embeddings=128,
                num_key_value_heads=2,
                attention_bias=False,
                rope_theta=10_000.0,
                num_local_experts=4,
                num_experts_per_tok=2,
            )
        )
        self._assert_backward(model)

    def test_granitemoehybrid_backward(self):
        from mlx_lm.models import granitemoehybrid

        model = granitemoehybrid.Model(
            granitemoehybrid.ModelArgs(
                model_type="granitemoehybrid",
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                max_position_embeddings=128,
                num_attention_heads=4,
                num_key_value_heads=2,
                attention_bias=False,
                embedding_multiplier=1.0,
                attention_multiplier=1.0,
                logits_scaling=1.0,
                residual_multiplier=1.0,
                layer_types=["attention"],
                rms_norm_eps=1e-6,
                rope_theta=10_000.0,
                num_local_experts=4,
                num_experts_per_tok=2,
                shared_intermediate_size=32,
            )
        )
        self._assert_backward(model)

    def test_lfm2_moe_backward(self):
        from mlx_lm.models import lfm2_moe

        model = lfm2_moe.Model(
            lfm2_moe.ModelArgs(
                model_type="lfm2_moe",
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                moe_intermediate_size=16,
                num_hidden_layers=2,
                num_experts=4,
                num_experts_per_tok=2,
                norm_topk_prob=True,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=128,
                use_expert_bias=False,
                num_dense_layers=1,
                norm_eps=1e-6,
                conv_bias=False,
                conv_L_cache=3,
                layer_types=["conv", "full_attention"],
            )
        )
        self._assert_backward(model)

    def test_switch_layers_backward(self):
        # indices.size >= 64 takes the sorted branch, which indexes with argsort output.
        from mlx_lm.layers.moe import SwitchGLU, SwitchMLP

        for cls in (SwitchGLU, SwitchMLP):
            with self.subTest(layer=cls.__name__):
                layer = cls(8, 16, 4)
                x = mx.random.normal((4, 9, 8))

                def loss_fn(x):
                    gates = x.sum(-1, keepdims=True) + mx.arange(4)
                    inds = mx.argpartition(-gates, kth=1, axis=-1)[..., :2]
                    return layer(x, inds).sum()

                mx.eval(mx.grad(loss_fn)(x))

    def test_group_expert_select_backward(self):
        # This gate reads scores back with take_along_axis, outside the switch layers.
        import importlib

        bias = mx.zeros((8,))
        for name in (
            "deepseek_v3",
            "deepseek_v32",
            "dots1",
            "exaone_moe",
            "glm4_moe",
            "glm4_moe_lite",
            "mimo_v2_flash",
            "nemotron_h",
        ):
            with self.subTest(model=name):
                module = importlib.import_module(f"mlx_lm.models.{name}.layers")
                select = module.group_expert_select

                def loss_fn(gates):
                    _, scores = select(gates, bias, 2, 2, 1, 1.0, True)
                    return scores.sum()

                mx.eval(mx.grad(loss_fn)(mx.random.normal((2, 3, 8))))

    def test_mistral4_expert_select_backward(self):
        from mlx_lm.models.mistral4.layers import mistral4_expert_select

        for n_group in (1, 2):
            with self.subTest(n_group=n_group):

                def loss_fn(gates):
                    _, scores = mistral4_expert_select(gates, 2, n_group, 1, 1.0, True)
                    return scores.sum()

                mx.eval(mx.grad(loss_fn)(mx.random.normal((4, 8))))

    def test_minimax_m3_vl_backward(self):
        from mlx_lm.models import minimax_m3_vl

        args = minimax_m3_vl.config.TextArgs(
            hidden_size=16,
            intermediate_size=8,
            shared_intermediate_size=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_local_experts=8,
            num_experts_per_tok=2,
            head_dim=4,
            rotary_dim=4,
            mlp_layer_types=["sparse"],
            layer_types=["minimax_m3_sparse"],
            index_n_heads=2,
            index_head_dim=4,
            index_block_size=2,
            index_topk_blocks=1,
            index_local_blocks=0,
        )
        layer = minimax_m3_vl.layers.DecoderLayer(args, 0)
        # Three key blocks exceed the top-1 budget and exercise sparse selection.
        inputs = mx.random.normal((1, 6, args.hidden_size))

        mx.eval(mx.grad(lambda x: layer(x).sum())(inputs))

    def test_gemma4_per_layer_inputs_backward(self):
        # With embeddings instead of token ids, the lookup gathers with argmin output.
        from mlx_lm.models import gemma4_text

        args = gemma4_text.ModelArgs.from_dict(
            {
                "model_type": "gemma4_text",
                "vocab_size": 32,
                "hidden_size": 8,
                "num_hidden_layers": 1,
                "intermediate_size": 16,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "num_global_key_value_heads": 1,
                "head_dim": 8,
                "global_head_dim": 8,
                "sliding_window": 8,
                "sliding_window_pattern": 1,
                "layer_types": ["full_attention"],
                "hidden_size_per_layer_input": 4,
                "num_kv_shared_layers": 0,
                "tie_word_embeddings": True,
            }
        )
        model = gemma4_text.Model(args).model
        embeddings = mx.random.normal((1, 3, args.hidden_size))

        def loss_fn(x):
            return model._get_per_layer_inputs(None, x).sum()

        mx.eval(mx.grad(loss_fn)(embeddings))


def _frozen_prefix_models():
    from mlx_lm.models import llama, qwen3, qwen3_5, qwen3_moe

    common = dict(
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        rms_norm_eps=1e-5,
        vocab_size=100,
    )
    qwen3_args = dict(
        num_key_value_heads=2,
        max_position_embeddings=128,
        head_dim=16,
        tie_word_embeddings=False,
        rope_theta=10_000.0,
    )
    yield "llama", llama.Model(llama.ModelArgs(model_type="llama", **common))
    yield "qwen3", qwen3.Model(
        qwen3.ModelArgs(model_type="qwen3", **common, **qwen3_args)
    )
    yield "qwen3_moe", qwen3_moe.Model(
        qwen3_moe.ModelArgs(
            model_type="qwen3_moe",
            **common,
            **qwen3_args,
            num_experts=4,
            num_experts_per_tok=2,
            decoder_sparse_step=1,
            mlp_only_layers=[],
            moe_intermediate_size=32,
            norm_topk_prob=True,
        )
    )
    # Models with other differences between training and eval mode.
    from mlx_lm.models import dbrx, kimi_k3, plamo3

    yield "plamo3", plamo3.Model(
        plamo3.ModelArgs(
            model_type="plamo3",
            hidden_size=64,
            num_hidden_layers=4,
            intermediate_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            rms_norm_eps=1e-5,
            vocab_size=100,
            window_size=8,
            sliding_window_pattern=2,
        )
    )
    yield "kimi_k3", kimi_k3.Model(
        kimi_k3.ModelArgs.from_dict(
            {
                "model_type": "kimi_k3",
                "text_config": dict(
                    model_type="kimi_linear",
                    vocab_size=100,
                    hidden_size=64,
                    num_hidden_layers=4,
                    num_attention_heads=4,
                    num_key_value_heads=4,
                    intermediate_size=128,
                    rms_norm_eps=1e-5,
                    linear_attn_config=dict(
                        num_heads=4,
                        head_dim=32,
                        short_conv_kernel_size=4,
                        kda_layers=[1, 2, 3],
                    ),
                    attn_res_block_size=2,
                    q_lora_rank=32,
                    kv_lora_rank=32,
                    qk_nope_head_dim=16,
                    qk_rope_head_dim=16,
                    v_head_dim=16,
                    num_experts=4,
                    num_experts_per_token=2,
                    moe_intermediate_size=32,
                    first_k_dense_replace=1,
                ),
            }
        )
    )
    # The training step does not compile for dbrx, with or without the flag.
    yield "dbrx", dbrx.Model(
        dbrx.ModelArgs(
            model_type="dbrx",
            d_model=64,
            ffn_config={"ffn_hidden_size": 128, "moe_num_experts": 4, "moe_top_k": 2},
            attn_config={"kv_n_heads": 2, "clip_qkv": 8.0, "rope_theta": 10_000},
            n_layers=4,
            n_heads=4,
            vocab_size=100,
        )
    )
    # Linear attention head sizes of 32 select the Metal kernel in eval mode.
    yield "qwen3_5", qwen3_5.Model(
        qwen3_5.ModelArgs.from_dict(
            {
                "model_type": "qwen3_5",
                "text_config": dict(
                    model_type="qwen3_5",
                    **common,
                    num_key_value_heads=2,
                    head_dim=16,
                    linear_num_value_heads=4,
                    linear_num_key_heads=2,
                    linear_key_head_dim=32,
                    linear_value_head_dim=32,
                    full_attention_interval=2,
                ),
            }
        )
    )


class TestFrozenPrefix(unittest.TestCase):
    def setUp(self):
        mx.random.seed(0)

    def _lora(self, model, num_layers=2, dropout=0.0):
        from mlx_lm.tuner.utils import linear_to_lora_layers

        model.set_dtype(mx.float32)
        model.freeze()
        config = {"rank": 4, "scale": 10.0, "dropout": dropout}
        if model.model_type == "kimi_k3":
            # The attention residual projections read their weight directly.
            config["keys"] = [
                "self_attn.qkv_proj",
                "self_attn.o_proj",
                "self_attn.q_a_proj",
                "self_attn.q_b_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ]
        linear_to_lora_layers(model, num_layers, config)
        # Nonzero LoRA outputs so that the gradients of all LoRA weights are nonzero.
        model.update(
            tree_map(
                lambda p: 0.1 * mx.random.normal(p.shape), model.trainable_parameters()
            )
        )
        model.train()
        return model

    def _llama(self, num_layers):
        from mlx_lm.models import llama

        args = llama.ModelArgs(
            model_type="llama",
            hidden_size=32,
            num_hidden_layers=4,
            intermediate_size=64,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=100,
        )
        return self._lora(llama.Model(args), num_layers)

    def assertClose(self, a, b, tol, msg=None):
        # The Metal linear attention kernel rounds differently than the ops.
        err = mx.abs(a - b).max().item()
        self.assertLessEqual(err, tol * mx.abs(a).max().item(), msg)

    @contextmanager
    def _count_kernel_calls(self):
        import mlx_lm.layers.recurrent as recurrent

        kernel = recurrent.gated_delta_kernel
        calls = []

        def counted(*args, **kwargs):
            calls.append(1)
            return kernel(*args, **kwargs)

        with patch.object(recurrent, "gated_delta_kernel", counted):
            yield calls

    def test_frozen_prefix(self):
        from mlx_lm.tuner.trainer import frozen_prefix

        for num_layers in (1, 2, 3, 4):
            m = self._llama(num_layers)
            self.assertEqual(frozen_prefix(m), m.layers[: 4 - num_layers])

        # A trainable parameter in the prefix or outside of the layers.
        for unfreeze in (
            lambda m: m.layers[0].input_layernorm.unfreeze(),
            lambda m: m.layers[0].unfreeze(),
            lambda m: m.model.embed_tokens.unfreeze(),
            lambda m: m.model.norm.unfreeze(),
        ):
            m = self._llama(2)
            unfreeze(m)
            self.assertEqual(frozen_prefix(m), [])
        m = self._llama(2)
        m.freeze()
        self.assertEqual(frozen_prefix(m), [])

    def test_loss_and_grads(self):
        from mlx_lm.tuner.trainer import _train_mode, default_loss, frozen_prefix

        tokens = mx.random.randint(0, 100, (2, 33))
        batch = (tokens, mx.array([[0, 32], [4, 20]]))
        for name, model in _frozen_prefix_models():
            with self.subTest(model=name):
                model = self._lora(model)
                loss_fn = nn.value_and_grad(model, default_loss)
                (loss, ntoks), grads = loss_fn(model, *batch)

                frozen = frozen_prefix(model)
                self.assertEqual(len(frozen), 2)
                _train_mode(model, frozen)
                with self._count_kernel_calls() as calls:
                    (e_loss, e_ntoks), e_grads = loss_fn(model, *batch)
                if name == "qwen3_5" and mx.metal.is_available():
                    # One frozen GatedDeltaNet layer runs the Metal kernel.
                    self.assertEqual(len(calls), 1)

                self.assertEqual(ntoks.item(), e_ntoks.item())
                self.assertClose(loss, e_loss, 1e-4)
                grads, e_grads = tree_flatten(grads), tree_flatten(e_grads)
                self.assertEqual([k for k, _ in grads], [k for k, _ in e_grads])
                for (k, g), (_, e_g) in zip(grads, e_grads):
                    self.assertGreater(mx.abs(g).max().item(), 0, k)
                    self.assertClose(g, e_g, 1e-3, k)

    def test_flag_off_and_fallback(self):
        import io
        import tempfile
        from contextlib import redirect_stdout

        import mlx.optimizers as optim

        from mlx_lm.tuner import trainer

        self.assertFalse(trainer.TrainingArgs().frozen_layers_eval)
        data = [(list(range(1, 31)), 0)] * 2

        def run(model, flag):
            with (
                tempfile.TemporaryDirectory() as path,
                patch.object(trainer, "_train_mode", wraps=trainer._train_mode) as tm,
                redirect_stdout(io.StringIO()) as out,
            ):
                args = trainer.TrainingArgs(
                    batch_size=1,
                    iters=1,
                    val_batches=1,
                    steps_per_eval=100,
                    adapter_file=f"{path}/adapters.safetensors",
                    frozen_layers_eval=flag,
                )
                trainer.train(model, optim.SGD(learning_rate=0.01), data, data, args)
            return tm, out.getvalue()

        # Off: no prefix is passed and no notice is printed.
        model = self._llama(2)
        tm, out = run(model, False)
        self.assertEqual(tm.call_args.args[1], [])
        self.assertNotIn("frozen_layers_eval", out)
        self.assertTrue(all(l.training for l in model.layers))

        # On, with the condition holding: the prefix is in eval mode.
        model = self._llama(2)
        tm, out = run(model, True)
        self.assertEqual(len(tm.call_args.args[1]), 2)
        self.assertNotIn("frozen_layers_eval", out)
        self.assertEqual([l.training for l in model.layers], [False] * 2 + [True] * 2)

        # On, with a trainable parameter in the prefix: notice and no change.
        model = self._llama(2)
        model.layers[0].input_layernorm.unfreeze()
        tm, out = run(model, True)
        self.assertEqual(tm.call_args.args[1], [])
        self.assertEqual(out.count("frozen_layers_eval"), 1)
        self.assertTrue(all(l.training for l in model.layers))

    def test_train(self):
        import tempfile

        import mlx.optimizers as optim

        from mlx_lm.tuner import trainer

        # Two lengths, so that the compiled step traces two shapes.
        data = [(list(range(1, 31 + 30 * (i % 2))), 0) for i in range(4)]
        for checkpoint in (False, True):
            for name, model in _frozen_prefix_models():
                if name == "dbrx":
                    continue
                with self.subTest(model=name, grad_checkpoint=checkpoint):
                    model = self._lora(model, dropout=0.1)
                    weights = model.trainable_parameters()
                    layer_call = type(model.layers[0]).__call__
                    results = []
                    for flag in (False, True):
                        prefix = trainer.frozen_prefix if flag else lambda m: []
                        model.update(weights)
                        np.random.seed(0)
                        mx.random.seed(0)
                        with (
                            tempfile.TemporaryDirectory() as path,
                            self._count_kernel_calls() as calls,
                        ):
                            args = trainer.TrainingArgs(
                                batch_size=1,
                                iters=4,
                                val_batches=1,
                                steps_per_eval=2,
                                steps_per_report=4,
                                adapter_file=f"{path}/adapters.safetensors",
                                grad_checkpoint=checkpoint,
                                grad_accumulation_steps=1 + checkpoint,
                                frozen_layers_eval=flag,
                            )
                            trainer.train(
                                model, optim.SGD(learning_rate=0.01), data, data, args
                            )
                        type(model.layers[0]).__call__ = layer_call
                        self.assertEqual(
                            [l.training for l in model.layers],
                            [len(prefix(model)) <= i for i in range(4)],
                        )
                        results.append(tree_flatten(model.trainable_parameters()))
                    if name == "qwen3_5" and mx.metal.is_available():
                        self.assertGreater(len(calls), 0)

                    initial = dict(tree_flatten(weights))
                    for (k, a), (_, b) in zip(*results):
                        self.assertFalse(mx.array_equal(a, initial[k]), k)
                        self.assertClose(a, b, 1e-3, k)


if __name__ == "__main__":
    unittest.main()
