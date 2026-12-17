# Copyright © 2026 Apple Inc.

"""Window-attention kernel tests for Muse Glimmer.

The generic harness in test_models.py checks shapes only and never rotates
the cache, so these tests cover what it cannot: the kernel path is actually
taken (a broken dispatch would silently fall back), and it matches the
masked-SDPA fallback on a sequence that rotates the cache.
"""

import unittest

import mlx.core as mx
from mlx.utils import tree_map

import mlx_lm.models.muse_glimmer.layers as muse_glimmer_layers
from mlx_lm.kernels.sparse_attention import indexed_attention
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.muse_glimmer import ModelArgs
from mlx_lm.models.muse_glimmer.model import Model


def test_config(**overrides):
    config = {
        "model_type": "muse_glimmer",
        "vocab_size": 256,
        "hidden_size": 128,
        "num_hidden_layers": 4,
        "intermediate_size": 256,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "sliding_window": 8,
        "qk_scale_factor": 3.87,
        "rope_theta": 100.0,
        "layer_types": [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
    }
    config.update(overrides)
    return config


class MuseGlimmerWindowTests(unittest.TestCase):
    def _make_model(self, config, dtype=mx.float32, seed=0):
        mx.random.seed(seed)
        args = ModelArgs.from_dict(config)
        model = Model(args)
        model.update(tree_map(lambda p: p.astype(dtype), model.parameters()))
        return model

    def _assert_close(self, a, b, tol, msg=""):
        a = a.astype(mx.float32)
        b = b.astype(mx.float32)
        err = (a - b).abs().max().item()
        self.assertLess(err, tol, f"{msg}: max err {err}")

    def _run(self, model, cache):
        """Prefill past the window, continue prefill (rotates the cache),
        then two decode steps. Returns the outputs of each stage."""
        outs = [
            model(mx.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]]), cache=cache),
            model(mx.array([[13, 14, 15, 16]]), cache=cache),
        ]
        for tok in (17, 18):
            outs.append(model(mx.array([[tok]]), cache=cache))
        return outs

    def test_window_kernel_path_taken(self):
        # head_dim 128 in bf16 runs the window-attention kernel.
        model = self._make_model(test_config(head_dim=128), mx.bfloat16)

        calls = {"kernel": 0, "fallback": 0}
        orig = muse_glimmer_layers.Attention._window_attention

        def probe(self, *args, **kwargs):
            out = orig(self, *args, **kwargs)
            calls["kernel" if out is not None else "fallback"] += 1
            return out

        muse_glimmer_layers.Attention._window_attention = probe
        try:
            self._run(model, make_prompt_cache(model))
        finally:
            muse_glimmer_layers.Attention._window_attention = orig
        self.assertGreater(calls["kernel"], 0, "window kernel path not taken")
        self.assertEqual(calls["fallback"], 0)

    def test_window_kernel_matches_fallback(self):
        # The dispatch is the only change to the stock path, so the masked
        # SDPA fallback is its own reference: same model, kernel on vs off.
        model = self._make_model(test_config(head_dim=128), mx.bfloat16)

        with_kernel = self._run(model, make_prompt_cache(model))

        orig = muse_glimmer_layers.Attention._window_attention
        muse_glimmer_layers.Attention._window_attention = (
            lambda self, q, k, v, cache: None
        )
        try:
            without_kernel = self._run(model, make_prompt_cache(model))
        finally:
            muse_glimmer_layers.Attention._window_attention = orig

        tags = ["prefill", "continue", "decode 0", "decode 1"]
        for a, b, tag in zip(with_kernel, without_kernel, tags):
            self._assert_close(a, b, 2e-2, tag)

    def test_window_indices_match_array_mask(self):
        # Direct check of the index table at a scale with multiple key blocks.
        from mlx_lm.layers.attention import create_causal_mask
        from mlx_lm.models.muse_glimmer.layers import _window_indices

        mx.random.seed(3)
        H, KV, D, L, W = 32, 2, 128, 256, 128
        scale = 3.87 * (D**-0.5)
        q = mx.random.normal((1, H, L, D), dtype=mx.bfloat16)
        k = mx.random.normal((1, KV, L, D), dtype=mx.bfloat16)
        v = mx.random.normal((1, KV, L, D), dtype=mx.bfloat16)
        mask = create_causal_mask(L, window_size=W)
        ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)

        idx = _window_indices(L, L, L, W)
        out = indexed_attention(
            mx.contiguous(q).reshape(H, L, D),
            k.reshape(KV, L, D),
            v.reshape(KV, L, D),
            idx,
            scale,
        )
        self.assertIsNotNone(out, "window kernel unsupported")
        err = (
            (out.reshape(1, H, L, D).astype(mx.float32) - ref.astype(mx.float32))
            .abs()
            .max()
            .item()
        )
        self.assertLess(err, 2e-2, f"window kernel vs array mask: {err}")


if __name__ == "__main__":
    unittest.main()
