# Copyright © 2026 Apple Inc.

import unittest
from unittest.mock import patch

import mlx.core as mx

from mlx_lm.kernels import bitlinear
from mlx_lm.layers.common import BitLinear


@unittest.skipUnless(mx.metal.is_available(), "BitLinear needs Metal")
class TestBitLinear(unittest.TestCase):
    def test_batched_parity(self):
        mx.random.seed(0)
        for k, n in ((32, 12), (68, 36), (80, 76)):
            codes = mx.random.randint(0, 3, (4, n // 4, k))
            layer = BitLinear(k, n, bias=False)
            layer.weight = (
                codes[0] | (codes[1] << 2) | (codes[2] << 4) | (codes[3] << 6)
            ).astype(mx.uint8)
            weights = codes.reshape(n, k).astype(mx.float32) - 1

            for dtype, atol in ((mx.float16, 1e-3), (mx.bfloat16, 8e-3)):
                for inverted in (False, True):
                    layer.invert_weight_scales = inverted
                    layer.weight_scale = mx.array([32 if inverted else 1 / 32], dtype)
                    for shape in ((1,), (2,), (3,), (6,), (7,), (8,), (17,), (2, 16)):
                        with self.subTest(k=k, n=n, dtype=dtype, inv=inverted, m=shape):
                            x = mx.random.normal((*shape, k + 4)).astype(dtype)[..., :k]
                            y = layer(x)
                            ref = (x.astype(mx.float32) @ weights.T / 32).astype(dtype)
                            self.assertEqual(y.shape, (*shape, n))
                            self.assertEqual(y.dtype, dtype)
                            self.assertTrue(
                                mx.allclose(y, ref, rtol=0, atol=atol).item()
                            )

    def test_batched_dispatch(self):
        layer = BitLinear(16, 4, bias=False)
        layer.weight_scale = mx.ones((1,), mx.float16)
        with patch.object(
            bitlinear, "_bitlinear_kernel", wraps=bitlinear._bitlinear_kernel
        ) as stock:
            for m in (1, 3, 9):
                mx.eval(layer(mx.ones((m, 16), mx.float16)))
            self.assertEqual(stock.call_count, 1)

    def test_bfloat16_range(self):
        layer = BitLinear(16, 4, bias=False)
        layer.weight = mx.full((1, 16), 0xAA, mx.uint8)
        layer.weight_scale = mx.ones((1,), mx.bfloat16)

        for value in (2.0**20, 2.0**-32):
            with self.subTest(value=value):
                x = mx.full((9, 16), value, mx.bfloat16)
                expected = mx.full((9, 4), value * 16, mx.bfloat16)
                self.assertTrue(mx.array_equal(layer(x), expected).item())
