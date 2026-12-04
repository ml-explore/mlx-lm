# Copyright © 2026 Apple Inc.

import unittest
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers import attention
from mlx_lm.models import deepseek_v32 as D
from mlx_lm.models import glm_moe_dsa as G
from mlx_lm.models.cache import make_prompt_cache

GLM_CONFIG = {
    "model_type": "glm_moe_dsa",
    "vocab_size": 256,
    "hidden_size": 64,
    "index_head_dim": 16,
    "index_n_heads": 8,
    "index_topk": 16,
    "intermediate_size": 128,
    "moe_intermediate_size": 32,
    "num_hidden_layers": 6,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "n_shared_experts": 1,
    "n_routed_experts": 4,
    "routed_scaling_factor": 1.0,
    "kv_lora_rank": 32,
    "q_lora_rank": 32,
    "qk_rope_head_dim": 8,
    "v_head_dim": 16,
    "qk_nope_head_dim": 16,
    "topk_method": "noaux_tc",
    "scoring_func": "sigmoid",
    "norm_topk_prob": True,
    "n_group": 1,
    "topk_group": 1,
    "num_experts_per_tok": 2,
    "moe_layer_freq": 1,
    "first_k_dense_replace": 1,
    "max_position_embeddings": 1024,
    "rms_norm_eps": 1e-6,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    "attention_bias": False,
    "index_topk_pattern": "FSFSFS",
}


# DeepSeek-V3.2 with the same sizes; every layer has its own indexer.
DSV32_CONFIG = {
    **{
        k: v
        for k, v in GLM_CONFIG.items()
        if k not in ("rope_parameters", "index_topk_pattern")
    },
    "model_type": "deepseek_v32",
    "rope_theta": 10000.0,
}


class _SparsePrefillTests:
    module = config = None  # set by the model test classes below

    def _args(self):
        return self.module.ModelArgs.from_dict({**self.config, "sparse_prefill": False})

    def setUp(self):
        # Tiny random models: GPU fp32 matmul rounding is larger than the dense/sparse difference we check.
        self._device = mx.default_device()
        mx.set_default_device(mx.cpu)

    def tearDown(self):
        mx.set_default_device(self._device)

    def _prefill(self, model, tokens, chunk):
        cache = make_prompt_cache(model)
        outs = []
        for s in range(0, tokens.shape[1], chunk):
            outs.append(model(tokens[:, s : s + chunk], cache=cache))
        return mx.concatenate(outs, axis=1)

    def test_default_is_on(self):
        layers = self.module.Model(
            self.module.ModelArgs.from_dict(self.config)
        ).model.layers
        self.assertTrue(all(layer.self_attn.sparse_prefill for layer in layers))
        self.assertTrue(all(layer.self_attn.sparse_prefill_fused for layer in layers))

    def test_sparse_prefill_matches_dense(self):
        mx.random.seed(0)
        model = self.module.Model(self._args())
        mx.eval(model.parameters())
        tokens = mx.random.randint(
            0, 256, (1, 128)
        )  # longer than index_topk, so sparse path is used
        dense = self._prefill(model, tokens, 32)
        for layer in model.model.layers:
            layer.self_attn.sparse_prefill = True
            layer.self_attn.sparse_prefill_min_context = 0
        sparse = self._prefill(model, tokens, 32)
        mx.eval(dense, sparse)
        self.assertLess(float(mx.abs(dense - sparse).max()), 1e-4)
        self.assertTrue(bool(mx.all(mx.argmax(dense, -1) == mx.argmax(sparse, -1))))

    def test_blocked_topk_matches_indexer(self):
        from mlx_lm.layers.attention import create_causal_mask

        model = self.module.Model(self._args())
        mx.eval(model.parameters())
        indexer = model.model.layers[0].self_attn.indexer
        x = mx.random.normal((1, 64, 64))
        qr = mx.random.normal((1, 64, 32))
        mask = create_causal_mask(64)
        # Each call writes the first layer's indexer keys, to a cache of its own
        # that keeps nothing.
        _, stock_cache = model.transient_cache(x)[0]
        _, blocked_cache = model.transient_cache(x)[0]
        stock = indexer(x, qr=qr, mask=mask, cache=stock_cache)
        blocked = attention.blocked_topk(indexer, x, qr, mask, blocked_cache, block=16)
        # Rows with fewer than index_topk causal keys also select masked keys.
        rows = slice(indexer.index_topk - 1, None)
        self.assertTrue(
            bool(
                mx.array_equal(
                    mx.sort(stock[..., rows, :], -1), mx.sort(blocked[..., rows, :], -1)
                )
            )
        )

    def test_short_context_is_unchanged(self):
        # With at most index_topk keys every key is selected, so the dense path runs.
        mx.random.seed(0)
        model = self.module.Model(self._args())
        mx.eval(model.parameters())
        tokens = mx.random.randint(0, 256, (1, 16))
        dense = self._prefill(model, tokens, 16)
        for layer in model.model.layers:
            layer.self_attn.sparse_prefill = True
            layer.self_attn.sparse_prefill_min_context = 0
        sparse = self._prefill(model, tokens, 16)
        self.assertTrue(bool(mx.array_equal(dense, sparse)))

    def test_batch_uses_dense_path(self):
        mx.random.seed(0)
        model = self.module.Model(self._args())
        mx.eval(model.parameters())
        tokens = mx.random.randint(0, 256, (2, 96))
        dense = self._prefill(model, tokens, 32)
        for layer in model.model.layers:
            layer.self_attn.sparse_prefill = True
            layer.self_attn.sparse_prefill_min_context = 0
        sparse = self._prefill(model, tokens, 32)
        self.assertTrue(bool(mx.array_equal(dense, sparse)))

    def test_min_context_uses_dense_path(self):
        mx.random.seed(0)
        model = self.module.Model(self._args())
        mx.eval(model.parameters())
        tokens = mx.random.randint(0, 256, (1, 128))
        dense = self._prefill(model, tokens, 32)
        for layer in model.model.layers:
            layer.self_attn.sparse_prefill = True
            layer.self_attn.sparse_prefill_min_context = 129
        gated = self._prefill(model, tokens, 32)
        self.assertTrue(bool(mx.array_equal(dense, gated)))

    def test_query_blocks_match(self):
        mx.random.seed(0)
        model = self.module.Model(self._args())
        mx.eval(model.parameters())
        for layer in model.model.layers:
            layer.self_attn.sparse_prefill = True
            layer.self_attn.sparse_prefill_min_context = 0
        tokens = mx.random.randint(0, 256, (1, 128))
        whole = self._prefill(model, tokens, 64)
        with patch.object(attention, "SPARSE_QUERY_BLOCK", 24):
            blocked = self._prefill(model, tokens, 64)
        self.assertTrue(bool(mx.array_equal(whole, blocked)))

    def test_decode_after_sparse_prefill(self):
        mx.random.seed(0)
        model = self.module.Model(self._args())
        mx.eval(model.parameters())
        for layer in model.model.layers:
            layer.self_attn.sparse_prefill = True
            layer.self_attn.sparse_prefill_min_context = 0
        cache = make_prompt_cache(model)
        tokens = mx.random.randint(0, 256, (1, 150))
        for s in range(0, 150, 64):
            mx.eval(model(tokens[:, s : s + 64], cache=cache))
        out = model(mx.array([[5]]), cache=cache)
        mx.eval(out)
        self.assertEqual(out.shape, (1, 1, 256))

    @unittest.skipIf(not mx.metal.is_available(), "The kernel needs the Metal backend")
    def test_training_uses_gather_path(self):
        # The fused kernel has no vjp, so training keeps the gather path and its minimum.
        mx.set_default_device(mx.gpu)
        mx.random.seed(0)
        config = {
            **self.config,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "kv_lora_rank": 64,
            "qk_rope_head_dim": 16,
        }
        model = self.module.Model(self.module.ModelArgs.from_dict(config))
        model.set_dtype(mx.bfloat16)
        attn = model.model.layers[0].self_attn
        shapes = [(1, 16, 64, 16), (1, 1, 64, 64), (1, 1, 64, 16)]
        inputs = [mx.zeros(s, mx.bfloat16) for s in shapes]  # q_pe, kv_latent, k_pe
        model.train()
        self.assertEqual(
            attention.min_context(attn, *inputs), attn.sparse_prefill_min_context
        )
        model.eval()
        self.assertEqual(attention.min_context(attn, *inputs), 0)

        for layer in model.model.layers:
            layer.self_attn.sparse_prefill_min_context = 0
        tokens = mx.random.randint(0, 256, (1, 64))  # more keys than index_topk
        loss = lambda model: model(tokens).astype(mx.float32).mean()
        fused = attention.fused_sparse_attention
        with patch.object(attention, "fused_sparse_attention", wraps=fused) as fused:
            model.train()
            mx.eval(nn.value_and_grad(model, loss)(model))
            fused.assert_not_called()
            model.eval()
            mx.eval(model(tokens))
            fused.assert_called()

    @unittest.skipIf(not mx.metal.is_available(), "The kernel needs the Metal backend")
    def test_fused_matches_gather_path(self):
        # The kernel inside the model against the gather path, on the GPU: two head groups,
        # and chunks whose first queries see fewer keys than index_topk, so the mask matters.
        mx.set_default_device(mx.gpu)
        mx.random.seed(0)
        config = {
            **self.config,
            "num_attention_heads": 32,
            "num_key_value_heads": 32,
            "kv_lora_rank": 64,
            "qk_rope_head_dim": 16,
            "index_topk": 32,
        }
        model = self.module.Model(self.module.ModelArgs.from_dict(config))
        model.set_dtype(mx.bfloat16)
        model.eval()
        for layer in model.model.layers:
            layer.self_attn.sparse_prefill_min_context = 0
        tokens = mx.random.randint(0, 256, (1, 96))

        ran = []
        fused = attention.fused_sparse_attention

        def record(*args):
            out = fused(*args)
            ran.append(out is not None)
            return out

        with patch.object(attention, "fused_sparse_attention", record):
            out = self._prefill(model, tokens, 24)
        for layer in model.model.layers:
            layer.self_attn.sparse_prefill_fused = False
        ref = self._prefill(model, tokens, 24)
        self.assertTrue(ran and all(ran))
        # bf16 rounding stays well below these; a dropped mask or a wrong scale doesn't.
        diff = mx.abs(out - ref).astype(mx.float32)
        self.assertLess(float(diff.max()), 0.25)
        self.assertLess(float(diff.mean()), 0.014)


class TestHeadSum(unittest.TestCase):
    def test_matches_ops(self):
        # Same values as the stock ops: ReLU, times the weight, heads added in order.
        mx.random.seed(0)
        device = mx.default_device()
        try:
            for d in (mx.cpu, mx.gpu) if mx.metal.is_available() else (mx.cpu,):
                mx.set_default_device(d)
                # One compiled graph serves all shapes, so the shapes change too.
                for b, s, n, dtype in (
                    (1, 33, 300, mx.bfloat16),
                    (2, 17, 129, mx.bfloat16),
                    (1, 33, 300, mx.float16),
                    (1, 5, 1000, mx.float32),
                ):
                    scores = mx.random.normal((b, 8, s, n)).astype(dtype)
                    weights = mx.random.normal((b, s, 8)).astype(dtype)
                    weights = weights.swapaxes(-1, -2)[..., None]  # as the indexer's
                    ref = mx.maximum(scores, 0) * weights
                    ref = sum(ref[:, h : h + 1] for h in range(ref.shape[1]))
                    out = attention.head_sum(scores, weights)
                    self.assertEqual(out.dtype, dtype)
                    self.assertTrue(bool(mx.array_equal(out, ref)))
        finally:
            mx.set_default_device(device)


class TestGlmSparsePrefill(_SparsePrefillTests, unittest.TestCase):
    module, config = G, GLM_CONFIG


class TestDeepseekV32SparsePrefill(_SparsePrefillTests, unittest.TestCase):
    module, config = D, DSV32_CONFIG


if __name__ == "__main__":
    unittest.main()
