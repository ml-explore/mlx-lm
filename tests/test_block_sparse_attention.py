# Copyright © 2026 MLX-LM Contributors

import unittest
from dataclasses import replace

import mlx.core as mx
import numpy as np

from mlx_lm.kernels.block_sparse_attention import (
    block_sparse_attention,
    build_block_mask,
    dense_attention_reference,
)
from mlx_lm.kernels.sparse_attention import VARIANTS, is_available

# Absolute bounds include output rounding. Relative L2 guards nonzero outputs.
TOLERANCES = {
    mx.float16: (1e-3, 8e-4),
    mx.bfloat16: (8e-3, 6e-3),
    mx.float32: (2e-6, 2e-6),
}


def _numpy(x):
    return np.asarray(x.astype(mx.float32))


def _oracle(q, k, v, keep, scale=None):
    q, k, v = [x.astype(np.float64) for x in map(_numpy, (q, k, v))]
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    copies = q.shape[1] // k.shape[1]
    k, v = [np.repeat(x, copies, axis=1) for x in (k, v)]
    scores = (q @ k.swapaxes(-1, -2)) * scale
    keep = keep & np.isfinite(scores)
    live = np.any(keep, axis=-1, keepdims=True)
    scores = np.where(keep, scores, -np.inf)
    maxima = np.where(live, scores.max(-1, keepdims=True), 0)
    exp = np.exp(scores - maxima)
    denom = np.where(live, exp.sum(-1, keepdims=True), 1)
    return (exp / denom) @ v, np.where(live, maxima + np.log(denom), -np.inf)[..., 0]


def _inputs(dtype, batch, qt, kt, d=64, dv=96, noncontiguous=False):
    rng = np.random.default_rng(42)
    shapes = ((batch, 4, qt, d), (batch, 2, kt, d), (batch, 2, kt, dv))
    if noncontiguous:
        arrays = [
            mx.array(rng.normal(size=(b, t, h, w)).astype(np.float32))
            for b, h, t, w in shapes
        ]
        return [x.astype(dtype).swapaxes(1, 2) for x in arrays]
    return [
        mx.array(rng.normal(size=s).astype(np.float32)).astype(dtype) for s in shapes
    ]


class TestBlockMask(unittest.TestCase):
    def test_full_partial_and_omitted_tiles(self):
        token_mask = np.ones((5, 71), dtype=bool)
        token_mask[:4, 32:64] = False
        token_mask[0, 66] = False
        token_mask[4, :64] = False
        mask = build_block_mask(5, 71, block_q=4, block_kv=32, token_mask=token_mask)
        np.testing.assert_array_equal(mask.row_offsets, [0, 2, 3])
        np.testing.assert_array_equal(mask.kv_tiles, [0, 2, 2])
        np.testing.assert_array_equal(mask.tile_kind, [0, 1, 0])
        self.assertEqual(mask.partial_bits[0, 0, 0], 0b1111011)
        np.testing.assert_array_equal(mask.dense(1, 1)[0, 0], token_mask)

    def test_invalid_metadata(self):
        mask = build_block_mask(4, 70, block_q=2, block_kv=32)
        for fields in (
            {"row_offsets": [1, 3, 6]},
            {"row_offsets": [0, 5, 4]},
            {"row_offsets": [0, 3, 5]},
            {"row_offsets": [0, 7, 6]},
            {"row_offsets": [0, 6]},
            {"kv_tiles": [0, 0, 2, 0, 1, 2]},
            {"kv_tiles": [1, 0, 2, 0, 1, 2]},
            {"kv_tiles": [0, 1, 3, 0, 1, 2]},
            {"kv_tiles": [0, 1, 2, 0, 1, 2.5]},
            {"tile_kind": [0, 1, 0, 0, 0, 0]},
            {"q_lengths": [5]},
            {"kv_lengths": [-1]},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                replace(mask, **fields)
        with self.assertRaises(ValueError):
            mask.kv_tiles[0] = 2

    def test_ragged_lower_right_alignment_including_shorter_kv(self):
        mask = build_block_mask(
            11,
            17,
            block_q=4,
            block_kv=8,
            causal=True,
            q_lengths=[6, 11, 3],
            kv_lengths=[13, 4, 0],
        )
        q, k = np.arange(11)[:, None], np.arange(17)[None]
        expected = [
            (q < ql) & (k < kl) & (k <= q + kl - ql)
            for ql, kl in ((6, 13), (11, 4), (3, 0))
        ]
        np.testing.assert_array_equal(mask.dense(3, 4)[:, 0], expected)

    def test_mask_intersection_with_independent_broadcast_axes(self):
        qt, kt = 43, 101
        q_pos = np.arange(qt) + 58
        k_pos = np.arange(kt)
        q_doc, k_doc = q_pos // 23, k_pos // 23
        layout = np.ones((1, 4, 3, 2), bool)
        layout[0, 0, 0, 1] = False
        layout[0, 3, 1, :] = False
        token_mask = np.ones((2, 1, qt, kt), bool)
        token_mask[1, 0, :, 76::2] = False
        mask = build_block_mask(
            qt,
            kt,
            block_q=16,
            block_kv=64,
            tile_mask=layout,
            token_mask=token_mask,
            q_lengths=[43, 29],
            kv_lengths=[101, 87],
            causal=True,
            window_size=17,
            q_positions=q_pos,
            kv_positions=k_pos,
            q_documents=q_doc,
            kv_documents=k_doc,
        )
        qi, ki = np.arange(qt)[:, None], np.arange(kt)[None]
        delta = q_pos[:, None] - k_pos[None]
        expected = (
            (delta >= 0)
            & (delta < 17)
            & (q_doc[:, None] == k_doc[None])
            & token_mask
            & layout[..., qi // 16, ki // 64]
            & (qi < np.array([43, 29])[:, None, None, None])
            & (ki < np.array([101, 87])[:, None, None, None])
        )
        np.testing.assert_array_equal(mask.dense(2, 4), expected)


class TestBlockSparseAttention(unittest.TestCase):
    def _check(self, qkv, mask, keep, dtype, backend, scale=None):
        expected, expected_lse = _oracle(*qkv, keep, scale)
        out, lse = block_sparse_attention(
            *qkv, mask, scale=scale, backend=backend, return_lse=True
        )
        mx.eval(out, lse)
        self.assertEqual(out.dtype, dtype)
        self.assertEqual(lse.dtype, mx.float32)
        out, lse = _numpy(out), _numpy(lse)
        abs_tol, rel_l2 = TOLERANCES[dtype]
        np.testing.assert_allclose(out, expected, atol=abs_tol, rtol=0)
        self.assertLessEqual(
            np.linalg.norm(out - expected), rel_l2 * np.linalg.norm(expected)
        )
        np.testing.assert_allclose(lse, expected_lse, atol=2e-5, rtol=0)
        self.assertTrue(
            np.all(
                out[~np.broadcast_to(keep, (*out.shape[:-1], keep.shape[-1])).any(-1)]
                == 0
            )
        )

    def test_reference_and_auto_fallback(self):
        qkv = _inputs(mx.float32, 1, 27, 21)
        q, k = np.arange(27)[:, None], np.arange(21)[None]
        keep = k <= q - 6
        mask = build_block_mask(27, 21, block_q=5, block_kv=7, causal=True)
        for backend in ("reference", "auto"):
            with self.subTest(backend=backend), mx.stream(mx.cpu):
                self._check(qkv, mask, keep, mx.float32, backend, scale=0.3)
        with self.assertRaisesRegex(ValueError, "max_elements"):
            block_sparse_attention(*qkv, mask, max_dense_elements=100)
        with self.assertRaisesRegex(ValueError, "max_elements"):
            dense_attention_reference(*qkv, mask, max_elements=100)

    def test_bad_call_shapes(self):
        q, k, v = _inputs(mx.float32, 1, 27, 21)
        mask = build_block_mask(27, 21)
        with self.assertRaisesRegex(ValueError, "compatible"):
            block_sparse_attention(q, k, v[:, :1], mask)
        with self.assertRaisesRegex(ValueError, "extents"):
            block_sparse_attention(q[:, :, :26], k, v, mask)
        with self.assertRaisesRegex(ValueError, "backend"):
            block_sparse_attention(q, k, v, mask, backend="invalid")
        with self.assertRaisesRegex(ValueError, "support"):
            block_sparse_attention(q, k, v, mask, backend="simdgroup_matrix")

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_metal_tails_empty_rows_gqa_and_noncontiguous_inputs(self):
        qt, kt, bq, bk = 65, 197, 32, 64
        qi, ki = np.arange(qt)[:, None], np.arange(kt)[None]
        layout = np.array([[1, 0, 1, 1], [0, 0, 0, 1], [1, 0, 1, 1]], dtype=bool)
        token_mask = np.ones((2, 4, qt, kt), bool)
        token_mask[0, 1, 2:17] = False
        token_mask[0, 2, 11:13, 128:151] = False
        token_mask[1, 0] = False
        keep = (
            token_mask
            & layout[qi // bq, ki // bk]
            & (qi < np.array([65, 62])[:, None, None, None])
            & (ki < np.array([197, 190])[:, None, None, None])
        )
        mask = build_block_mask(
            qt,
            kt,
            block_q=bq,
            block_kv=bk,
            tile_mask=layout,
            token_mask=token_mask,
            q_lengths=[65, 62],
            kv_lengths=[197, 190],
        )
        for variant in VARIANTS:
            if not is_available(variant):
                continue
            for dtype in (mx.float16, mx.bfloat16):
                with self.subTest(variant=variant, dtype=dtype):
                    qkv = _inputs(dtype, 2, qt, kt, noncontiguous=True)
                    self._check(qkv, mask, keep, dtype, variant)

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_metal_alternating_short_and_long_csr_rows(self):
        qt, kt, bq, bk = 113, 513, 16, 32
        qi, ki = np.arange(qt)[:, None], np.arange(kt)[None]
        layout = np.ones((8, 17), bool)
        layout[::2, 1:] = False
        keep = layout[qi // bq, ki // bk]
        mask = build_block_mask(qt, kt, block_q=bq, block_kv=bk, tile_mask=layout)
        np.testing.assert_array_equal(np.diff(mask.row_offsets), [1, 17] * 4)
        qkv = _inputs(mx.float16, 1, qt, kt, d=128, dv=128)
        for variant in VARIANTS:
            if is_available(variant):
                self._check(qkv, mask, keep, mx.float16, variant)

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_metal_broadcast_csr_with_ragged_lengths(self):
        qt, kt = 35, 97
        mask = replace(
            build_block_mask(qt, kt, block_q=16, block_kv=32),
            q_lengths=[35, 21, 17],
            kv_lengths=[97, 0, 45],
        )
        keep = (
            np.arange(qt)[:, None] < np.array([35, 21, 17])[:, None, None, None]
        ) & (np.arange(kt)[None] < np.array([97, 0, 45])[:, None, None, None])
        qkv = _inputs(mx.float16, 3, qt, kt)
        for variant in VARIANTS:
            if is_available(variant):
                self._check(qkv, mask, keep, mx.float16, variant)

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_metal_one_tile_and_empty_mask(self):
        qkv = _inputs(mx.float16, 1, 3, 7)
        for active in (True, False):
            for variant in VARIANTS:
                if not is_available(variant):
                    continue
                with self.subTest(variant=variant, active=active):
                    keep = np.full((3, 7), active)
                    mask = build_block_mask(
                        3, 7, block_q=64, block_kv=128, token_mask=keep
                    )
                    self._check(qkv, mask, keep, mx.float16, variant)
                    plain = block_sparse_attention(*qkv, mask, backend=variant)
                    with_lse, _ = block_sparse_attention(
                        *qkv, mask, backend=variant, return_lse=True
                    )
                    np.testing.assert_array_equal(_numpy(plain), _numpy(with_lse))

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_metal_causal_window_document_intersection(self):
        qt, kt = 65, 173
        q_pos = np.arange(qt) + 91
        k_pos = np.arange(kt) - 13
        q_docs, k_docs = q_pos // 48, k_pos // 48
        delta = q_pos[:, None] - k_pos
        keep = (delta >= 0) & (delta < 35) & (q_docs[:, None] == k_docs)
        mask = build_block_mask(
            qt,
            kt,
            block_q=16,
            block_kv=32,
            causal=True,
            window_size=35,
            q_positions=q_pos,
            kv_positions=k_pos,
            q_documents=q_docs,
            kv_documents=k_docs,
        )
        qkv = _inputs(mx.float16, 1, qt, kt, d=80, dv=64)
        for variant in VARIANTS:
            if is_available(variant):
                self._check(qkv, mask, keep, mx.float16, variant)


if __name__ == "__main__":
    unittest.main()
