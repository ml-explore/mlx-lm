# Copyright © 2026 Apple Inc.

import unittest

import mlx.core as mx

from mlx_lm.layers.attention import (
    create_attention_mask,
    create_sliding_window_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import (
    BatchKVCache,
    BatchRotatingKVCache,
    ChunkedKVCache,
    KVCache,
    QuantizedKVCache,
    RotatingKVCache,
    make_prompt_cache,
)
from mlx_lm.models.gemma3_text.config import ModelArgs as Gemma3Args
from mlx_lm.models.gemma3_text.model import Model as Gemma3Model
from mlx_lm.models.gemma4_text.config import ModelArgs as Gemma4Args
from mlx_lm.models.gemma4_text.model import Model as Gemma4Model
from mlx_lm.models.gpt_oss.config import ModelArgs as GptOssArgs
from mlx_lm.models.gpt_oss.model import Model as GptOssModel


class _CustomCache:
    def make_mask(self, N: int, window_size=None, return_array: bool = False):
        return create_attention_mask(
            mx.zeros((1, N, 1)), cache=None, window_size=window_size, return_array=True
        )


class _RotatingCacheSubclass(RotatingKVCache):
    def make_mask(self, N: int, window_size=None, return_array: bool = False):
        return create_attention_mask(
            mx.zeros((1, N, 1)), cache=None, window_size=window_size, return_array=True
        )


class TestSlidingWindowSDPA(unittest.TestCase):
    @staticmethod
    def _is_metal_gpu() -> bool:
        return mx.metal.is_available() and mx.default_device() == mx.gpu

    def _assert_close(self, a: mx.array, b: mx.array, atol: float = 0.0):
        mx.eval(a, b)
        diff = float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))))
        self.assertLessEqual(diff, atol)

    def test_nocache_and_return_array_and_unknown_cache(self):
        mx.random.seed(0)
        W = 8
        use_metal = self._is_metal_gpu()
        for N in (4, 8, 24):
            q = mx.random.normal((1, 4, N, 64)).astype(mx.bfloat16)
            k = mx.random.normal((1, 2, N, 64)).astype(mx.bfloat16)
            v = mx.random.normal((1, 2, N, 64)).astype(mx.bfloat16)
            h = mx.zeros((1, N, 64))

            m_ref = create_attention_mask(h, None, window_size=W)
            o_ref = scaled_dot_product_attention(q, k, v, None, 64**-0.5, mask=m_ref)

            m_new, ws = create_sliding_window_mask(h, None, window_size=W)
            if use_metal:
                self.assertEqual(m_new, "causal")
                self.assertEqual(ws, W)
            else:
                self.assertIsNone(ws)
            o_new = scaled_dot_product_attention(
                q, k, v, None, 64**-0.5, mask=m_new, window_size=ws
            )
            self._assert_close(o_ref, o_new, atol=1e-3)

        # return_array=True must preserve array mask and return window_size=None
        h = mx.zeros((1, 16, 64))
        m_arr, ws = create_sliding_window_mask(
            h, None, window_size=W, return_array=True
        )
        self.assertIsInstance(m_arr, mx.array)
        self.assertIsNone(ws)

        # Unknown cache and RotatingKVCache subclass must fall back cleanly
        for custom_cache in (_CustomCache(), _RotatingCacheSubclass(max_size=W)):
            m_unk, ws = create_sliding_window_mask(h, custom_cache, window_size=W)
            self.assertIsInstance(m_unk, mx.array)
            self.assertIsNone(ws)

        # Non-Metal device (CPU) must keep the explicit-mask path
        prev_dev = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            m_cpu, ws_cpu = create_sliding_window_mask(h, None, window_size=W)
            self.assertIsInstance(m_cpu, mx.array)
            self.assertIsNone(ws_cpu)
        finally:
            mx.set_default_device(prev_dev)

    def test_rotating_kv_cache_variants(self):
        mx.random.seed(1)
        # Cover max_size == W, max_size > W, max_size < W, and keep > 0
        for max_size, W, keep in [(8, 8, 0), (12, 8, 0), (6, 8, 0), (8, 8, 2)]:
            c_ref = RotatingKVCache(max_size=max_size, keep=keep)
            c_new = RotatingKVCache(max_size=max_size, keep=keep)
            for step_n in (4, 8, 12, 1, 1, 2, 4, 8, 1, 5, 1):
                q = mx.random.normal((1, 4, step_n, 64)).astype(mx.bfloat16)
                k = mx.random.normal((1, 2, step_n, 64)).astype(mx.bfloat16)
                v = mx.random.normal((1, 2, step_n, 64)).astype(mx.bfloat16)
                h = mx.zeros((1, step_n, 64))

                m_ref = create_attention_mask(h, c_ref, window_size=W)
                k_ref, v_ref = c_ref.update_and_fetch(k, v)
                o_ref = scaled_dot_product_attention(
                    q, k_ref, v_ref, c_ref, 64**-0.5, mask=m_ref
                )

                m_new, ws = create_sliding_window_mask(h, c_new, window_size=W)
                if not self._is_metal_gpu() or keep > 0 or step_n == 1:
                    self.assertIsNone(ws)
                else:
                    self.assertEqual(m_new, "causal")
                    self.assertEqual(ws, W)
                k_new, v_new = c_new.update_and_fetch(k, v)
                o_new = scaled_dot_product_attention(
                    q, k_new, v_new, c_new, 64**-0.5, mask=m_new, window_size=ws
                )
                self._assert_close(o_ref, o_new, atol=1e-3)

    def test_kv_chunked_and_quantized_caches(self):
        mx.random.seed(2)
        W = 8
        use_metal = self._is_metal_gpu()
        for make_cache, expect_ws in [
            (lambda: KVCache(), True),
            (lambda: QuantizedKVCache(group_size=64, bits=8), False),
        ]:
            c_ref = make_cache()
            c_new = make_cache()
            for step_n in (4, 8, 12, 1, 2, 1):
                q = mx.random.normal((1, 4, step_n, 64)).astype(mx.bfloat16)
                k = mx.random.normal((1, 2, step_n, 64)).astype(mx.bfloat16)
                v = mx.random.normal((1, 2, step_n, 64)).astype(mx.bfloat16)
                h = mx.zeros((1, step_n, 64))

                m_ref = create_attention_mask(h, c_ref, window_size=W)
                k_ref, v_ref = c_ref.update_and_fetch(k, v)
                o_ref = scaled_dot_product_attention(
                    q * 1.0, k_ref, v_ref, c_ref, 64**-0.5, mask=m_ref
                )

                m_new, ws = create_sliding_window_mask(h, c_new, window_size=W)
                if use_metal and expect_ws and step_n > 1:
                    self.assertEqual(m_new, "causal")
                    self.assertEqual(ws, W)
                else:
                    self.assertIsNone(ws)
                k_new, v_new = c_new.update_and_fetch(k, v)
                o_new = scaled_dot_product_attention(
                    q * 1.0, k_new, v_new, c_new, 64**-0.5, mask=m_new, window_size=ws
                )
                self._assert_close(o_ref, o_new, atol=1e-3)

        # ChunkedKVCache does not implement make_mask and must fall back cleanly.
        m_chunk, ws_chunk = create_sliding_window_mask(
            mx.zeros((1, 12, 64)), ChunkedKVCache(16), window_size=W
        )
        self.assertIsInstance(m_chunk, mx.array)
        self.assertIsNone(ws_chunk)

    def test_batch_caches(self):
        mx.random.seed(3)
        W = 8
        lp = [0, 3, 7]
        for make_cache in (
            lambda: BatchKVCache(lp),
            lambda: BatchRotatingKVCache(W, lp),
            lambda: BatchRotatingKVCache(W + 4, lp),
        ):
            c_ref = make_cache()
            c_new = make_cache()
            pos = 0
            for step_n in (6, 10, 1, 1, 4, 1):
                q = mx.random.normal((3, 4, step_n, 64)).astype(mx.bfloat16)
                k = mx.random.normal((3, 2, step_n, 64)).astype(mx.bfloat16)
                v = mx.random.normal((3, 2, step_n, 64)).astype(mx.bfloat16)
                h = mx.zeros((3, step_n, 64))

                m_ref = create_attention_mask(h, c_ref, window_size=W)
                k_ref, v_ref = c_ref.update_and_fetch(k, v)
                o_ref = scaled_dot_product_attention(
                    q, k_ref, v_ref, c_ref, 64**-0.5, mask=m_ref
                )

                m_new, ws = create_sliding_window_mask(h, c_new, window_size=W)
                self.assertEqual(
                    ws, W if (self._is_metal_gpu() and step_n > 1) else None
                )
                k_new, v_new = c_new.update_and_fetch(k, v)
                o_new = scaled_dot_product_attention(
                    q, k_new, v_new, c_new, 64**-0.5, mask=m_new, window_size=ws
                )
                mx.eval(o_ref, o_new)
                for b, pad in enumerate(lp):
                    vstart = max(0, pad - pos)
                    if vstart < step_n:
                        self._assert_close(
                            o_ref[b, :, vstart:], o_new[b, :, vstart:], atol=1e-3
                        )
                pos += step_n

    def test_grad_equality_short_and_long(self):
        mx.random.seed(4)
        W = 32
        for N in (16, 32, 64):
            q = mx.random.normal((1, 4, N, 64)).astype(mx.bfloat16)
            k = mx.random.normal((1, 2, N, 64)).astype(mx.bfloat16)
            v = mx.random.normal((1, 2, N, 64)).astype(mx.bfloat16)
            h = mx.zeros((1, N, 64))

            def loss_ref(q, k, v):
                m = create_attention_mask(h, None, window_size=W)
                return scaled_dot_product_attention(
                    q, k, v, None, 64**-0.5, mask=m
                ).sum()

            def loss_new(q, k, v):
                m, ws = create_sliding_window_mask(h, None, window_size=W)
                return scaled_dot_product_attention(
                    q, k, v, None, 64**-0.5, mask=m, window_size=ws
                ).sum()

            g_ref = mx.grad(loss_ref, argnums=(0, 1, 2))(q, k, v)
            g_new = mx.grad(loss_new, argnums=(0, 1, 2))(q, k, v)
            for a, b in zip(g_ref, g_new):
                self._assert_close(a, b, atol=1e-2)

    def _run_model_chunked_and_decode(self, model, tokens, step, decode_steps):
        cache = make_prompt_cache(model)
        pos = 0
        logits = None
        while pos < tokens.shape[1]:
            n = min(step, tokens.shape[1] - pos)
            logits = model(tokens[:, pos : pos + n], cache=cache)
            mx.eval([c.state for c in cache], logits)
            pos += n
        outs = [logits[:, -1, :]]
        tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
        for _ in range(decode_steps):
            logits = model(tok, cache=cache)
            mx.eval([c.state for c in cache], logits)
            outs.append(logits[:, -1, :])
            tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
        return mx.concatenate(outs, axis=0)

    def test_models_match_explicit_mask_reference(self):
        import mlx_lm.layers.attention as attn_mod
        import mlx_lm.models.gemma3_text.model as g3_mod
        import mlx_lm.models.gemma4_text.model as g4_mod
        import mlx_lm.models.gpt_oss.model as gpt_mod

        mx.random.seed(5)
        models = [
            Gemma4Model(
                Gemma4Args(
                    model_type="gemma4_text",
                    hidden_size=128,
                    num_hidden_layers=6,
                    intermediate_size=256,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=64,
                    global_head_dim=64,
                    sliding_window=8,
                    num_kv_shared_layers=2,
                    layer_types=[
                        "sliding_attention",
                        "sliding_attention",
                        "full_attention",
                        "sliding_attention",
                        "sliding_attention",
                        "full_attention",
                    ],
                    vocab_size=256,
                    hidden_size_per_layer_input=0,
                    tie_word_embeddings=True,
                )
            ),
            Gemma3Model(
                Gemma3Args(
                    model_type="gemma3_text",
                    hidden_size=128,
                    num_hidden_layers=4,
                    intermediate_size=256,
                    num_attention_heads=4,
                    head_dim=64,
                    rms_norm_eps=1e-6,
                    vocab_size=256,
                    num_key_value_heads=2,
                    sliding_window=8,
                    sliding_window_pattern=2,
                )
            ),
            GptOssModel(
                GptOssArgs(
                    model_type="gpt_oss",
                    num_hidden_layers=4,
                    num_local_experts=4,
                    num_experts_per_tok=2,
                    vocab_size=256,
                    hidden_size=128,
                    intermediate_size=128,
                    head_dim=64,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    sliding_window=8,
                )
            ),
        ]

        tokens = mx.random.randint(0, 256, (1, 24))
        orig_fn = attn_mod.create_sliding_window_mask

        def fallback_mask(h, cache=None, window_size=None, return_array=False):
            return (
                create_attention_mask(
                    h, cache=cache, window_size=window_size, return_array=return_array
                ),
                None,
            )

        for model in models:
            model.set_dtype(mx.bfloat16 if self._is_metal_gpu() else mx.float32)
            mx.eval(model.parameters())

            # New native-window path
            out_new = self._run_model_chunked_and_decode(
                model, tokens, step=12, decode_steps=4
            )
            fwd_new = model(tokens, cache=None)

            # Reference explicit-mask path
            g4_mod.create_sliding_window_mask = fallback_mask
            g3_mod.create_sliding_window_mask = fallback_mask
            gpt_mod.create_sliding_window_mask = fallback_mask
            try:
                out_ref = self._run_model_chunked_and_decode(
                    model, tokens, step=12, decode_steps=4
                )
                fwd_ref = model(tokens, cache=None)
            finally:
                g4_mod.create_sliding_window_mask = orig_fn
                g3_mod.create_sliding_window_mask = orig_fn
                gpt_mod.create_sliding_window_mask = orig_fn

            self._assert_close(out_ref, out_new, atol=1e-3)
            self._assert_close(fwd_ref, fwd_new, atol=1e-3)

    def test_mixed_kv_and_quantized_cache_preserves_window(self):
        """Reuse of a causal+window pair with a QuantizedKVCache must keep the window."""
        mx.random.seed(6)
        W = 8
        q = mx.random.normal((1, 4, 24, 64)).astype(mx.bfloat16)
        k = mx.random.normal((1, 2, 24, 64)).astype(mx.bfloat16)
        v = mx.random.normal((1, 2, 24, 64)).astype(mx.bfloat16)
        h = mx.zeros((1, 24, 64))

        # Test ("causal", W) directly so quantized window masking is verified on all backends.
        qc_new = QuantizedKVCache(group_size=64, bits=8)
        kq_new, vq_new = qc_new.update_and_fetch(k, v)
        o_new = scaled_dot_product_attention(
            q * 1.0, kq_new, vq_new, qc_new, 64**-0.5, mask="causal", window_size=W
        )

        # Reference: explicit windowed bool mask on QuantizedKVCache
        qc_ref = QuantizedKVCache(group_size=64, bits=8)
        m_ref = create_attention_mask(h, qc_ref, window_size=W)
        kq_ref, vq_ref = qc_ref.update_and_fetch(k, v)
        o_ref = scaled_dot_product_attention(
            q * 1.0, kq_ref, vq_ref, qc_ref, 64**-0.5, mask=m_ref
        )
        self._assert_close(o_ref, o_new, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
