# Copyright © 2026 Apple Inc.

import json
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

from mlx_lm.models import llama
from mlx_lm.utils import load_model

FORMAT = "macaq-hadamard-mxfp4-w4a16"

TINY = {
    "model_type": "llama",
    "hidden_size": 64,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "intermediate_size": 128,
    "vocab_size": 128,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "max_position_embeddings": 512,
}

TARGET = "model.layers.0.self_attn.q_proj"


def hadamard_config():
    return {
        **TINY,
        "model_file": "macaq_model.py",
        "macaq": {
            "format": FORMAT,
            "format_version": 1,
            "modules": {TARGET: {"block": 32}},
        },
    }


def make_weights():
    """Random but self-consistent weights for a tiny Hadamard-packed model."""
    config = hadamard_config()
    base = llama.Model(llama.ModelArgs.from_dict(config))
    # Build the packed tensors directly so this helper also runs on the base
    # branch, where the test must fail at load() for the right reason.
    weights = dict(tree_flatten(base.parameters()))
    del weights[TARGET + ".weight"]
    w = mx.random.normal((64, 64), key=mx.random.key(0))
    packed, scales = mx.quantize(w, group_size=32, bits=4, mode="mxfp4")
    weights[TARGET + ".weight"] = packed
    weights[TARGET + ".scales"] = scales
    weights[TARGET + ".t"] = mx.ones((64,), dtype=mx.bfloat16)
    return weights


class TestHadamard(unittest.TestCase):
    def test_supported_config(self):
        from mlx_lm.models.hadamard import is_supported_config

        self.assertTrue(is_supported_config(hadamard_config()))
        bad = hadamard_config()
        bad["macaq"]["format"] = "something-else"
        self.assertFalse(is_supported_config(bad))

    def test_apply_requires_linear(self):
        from mlx_lm.models.hadamard import apply_hadamard

        config = hadamard_config()
        config["macaq"]["modules"] = {"model.layers.0": {}}
        with self.assertRaises(ValueError):
            apply_hadamard(llama.Model(llama.ModelArgs.from_dict(config)), config)

    def test_load_without_remote_code(self):
        """A legacy macaq_model.py marker must not force trust_remote_code."""
        weights = make_weights()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "config.json").write_text(json.dumps(hadamard_config()))
            # The generic path must ignore this file entirely.
            (path / "macaq_model.py").write_text(
                'raise RuntimeError("custom model file must not be imported")\n'
            )
            mx.save_safetensors(str(path / "model.safetensors"), weights)
            model, _ = load_model(path, trust_remote_code=False)

        from mlx_lm.models.hadamard import HadamardLinear, apply_hadamard

        layer = dict(model.named_modules())[TARGET]
        self.assertIsInstance(layer, HadamardLinear)
        self.assertEqual(layer.block, 32)
        self.assertEqual(layer.weight.shape, (64, 8))

        ids = mx.array([[1, 2, 3, 4, 5]])
        out = model(ids)
        mx.eval(out)
        self.assertEqual(out.shape, (1, 5, 128))
        self.assertTrue(mx.all(mx.isfinite(out)).item())

        expected_model = apply_hadamard(
            llama.Model(llama.ModelArgs.from_dict(hadamard_config())),
            hadamard_config(),
        )
        expected_model.load_weights(list(weights.items()))
        expected = expected_model(ids)
        mx.eval(expected)
        self.assertTrue(mx.allclose(out, expected, atol=1e-5).item())

    def test_apply_nested_architecture(self):
        from mlx_lm.models import qwen3_5
        from mlx_lm.models.hadamard import HadamardLinear, apply_hadamard

        config = {
            "model_type": "qwen3_5",
            "hidden_size": 512,
            "num_hidden_layers": 4,
            "intermediate_size": 512,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "vocab_size": 256,
            "linear_num_value_heads": 4,
            "linear_num_key_heads": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 2,
            "rms_norm_eps": 1e-6,
            "head_dim": 64,
            "rope_theta": 1000.0,
            "partial_rotary_factor": 0.25,
            "max_position_embeddings": 1000,
        }
        targets = (
            "model.language_model.layers.0.mlp.gate_proj",
            "model.language_model.layers.0.mlp.up_proj",
        )
        config["macaq"] = {
            "format": FORMAT,
            "format_version": 1,
            "modules": {path: {"block": 32} for path in targets},
        }
        model = apply_hadamard(
            qwen3_5.Model(qwen3_5.ModelArgs.from_dict(config)), config
        )
        named = dict(model.named_modules())
        for path in targets:
            self.assertIsInstance(named[path], HadamardLinear)


if __name__ == "__main__":
    unittest.main()
