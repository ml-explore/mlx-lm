# Copyright © 2026 Apple Inc.

import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from mlx_lm.quant.gptq import Catcher, gptq_quantize


class _CorrelatedBF16Model(nn.Module):
    def __init__(self, features: mx.array, dim: int = 128):
        super().__init__()
        self._features = features
        self.proj = nn.Linear(dim, dim, bias=False)
        self.proj.weight = self.proj.weight.astype(mx.bfloat16)

    def __call__(self, idx):
        return self.proj(self._features[idx])


class TestGPTQ(unittest.TestCase):
    def test_catcher_accumulates_gram_in_float32(self):
        mx.random.seed(0)
        a = mx.random.normal((8, 64, 4), dtype=mx.float32) * 8.0
        b = mx.random.normal((4, 128), dtype=mx.float32)
        x = (a @ b).astype(mx.bfloat16)

        catcher = Catcher(nn.Linear(128, 128, bias=False))
        catcher.module.weight = catcher.module.weight.astype(mx.bfloat16)
        out = catcher(x)
        mx.eval(catcher.H, out)

        self.assertEqual(out.dtype, mx.bfloat16)
        self.assertEqual(catcher.H.dtype, mx.float32)

        xf = x.flatten(0, -2).astype(mx.float32)
        expected = xf.T @ xf
        self.assertTrue(mx.allclose(catcher.H, expected, rtol=1e-5, atol=1e-3).item())

    def test_gptq_quantize_bf16_correlated_activations_stay_finite(self):
        mx.random.seed(0)
        a = mx.random.normal((8, 64, 4), dtype=mx.float32) * 8.0
        b = mx.random.normal((4, 128), dtype=mx.float32)
        features = (a @ b).astype(mx.bfloat16)
        data = mx.arange(8)

        model = _CorrelatedBF16Model(features, dim=128)
        gptq_quantize(
            model,
            data,
            bits=4,
            group_size=64,
            fallback_bits=4,
            fallback_group_size=64,
            batch_size=8,
        )
        mx.eval(model.parameters())

        checked = 0
        for key, arr in tree_flatten(model.parameters()):
            if key.endswith((".scales", ".biases")):
                checked += 1
                self.assertTrue(
                    mx.all(mx.isfinite(arr)).item(),
                    f"Nonfinite values found in {key}",
                )
        self.assertEqual(checked, 2)


if __name__ == "__main__":
    unittest.main()
