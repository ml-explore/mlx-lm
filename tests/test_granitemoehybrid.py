# Copyright © 2026 Apple Inc.

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_lm.models import granitemoehybrid
from mlx_lm.models.cache import ArraysCache
from mlx_lm.utils import load_config, load_model, save_config


class TestGraniteMoeHybrid(unittest.TestCase):
    def setUp(self):
        self.config = dict(
            model_type="granitemoehybrid",
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            max_position_embeddings=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            attention_bias=False,
            embedding_multiplier=1.0,
            attention_multiplier=1.0,
            logits_scaling=1.0,
            residual_multiplier=1.0,
            layer_types=["mamba"],
            rms_norm_eps=1e-5,
            mamba_n_heads=2,
            mamba_d_head=16,
            mamba_d_state=32,
            mamba_d_conv=4,
            mamba_n_groups=1,
            mamba_conv_bias=False,
            mamba_proj_bias=False,
        )

    def test_time_step_limit_default(self):
        for args in (
            granitemoehybrid.ModelArgs(**self.config),
            granitemoehybrid.ModelArgs.from_dict(self.config),
        ):
            self.assertEqual(args.time_step_limit, (0.0, float("inf")))

    def test_time_step_limit_override(self):
        for limits in ((0.001, 100.0), [0.01, 10.0], [0.0, float("inf")]):
            with self.subTest(limits=limits):
                config = dict(self.config, time_step_limit=limits)
                args = granitemoehybrid.ModelArgs.from_dict(config)
                self.assertIs(args.time_step_limit, limits)
                model = granitemoehybrid.Model(args)
                self.assertIs(model.layers[0].mamba.time_step_limit, limits)

    def test_time_step_limit_config_round_trip(self):
        default = asdict(granitemoehybrid.ModelArgs.from_dict(self.config))
        for config in (
            self.config,
            default,
            dict(self.config, time_step_limit=[0.001, 100.0]),
            dict(self.config, time_step_limit=[0.0, {"__float__": "Infinity"}]),
        ):
            with self.subTest(limits=config.get("time_step_limit")):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory)
                    save_config(dict(config), path / "config.json")
                    json.loads(
                        (path / "config.json").read_text(),
                        parse_constant=lambda value: self.fail(value),
                    )
                    loaded = load_config(path)
                    args = granitemoehybrid.ModelArgs.from_dict(loaded)
                    expected = (
                        (0.001, 100.0)
                        if config.get("time_step_limit") == [0.001, 100.0]
                        else (0.0, float("inf"))
                    )
                    self.assertEqual(tuple(args.time_step_limit), expected)
                    save_config(asdict(args), path / "config.json")
                    restored = granitemoehybrid.ModelArgs.from_dict(load_config(path))
                    self.assertEqual(tuple(restored.time_step_limit), expected)

    def test_time_step_limit_ssm(self):
        # Check both clamp boundaries against a scalar SSM recurrence.
        for limits in (None, (0.01, 10.0)):
            with self.subTest(limits=limits):
                config = dict(self.config)
                if limits is not None:
                    config["time_step_limit"] = limits
                model = granitemoehybrid.Model(
                    granitemoehybrid.ModelArgs.from_dict(config)
                )
                mixer = model.layers[0].mamba
                mixer.A_log = mx.full((2,), np.log(0.01))
                mixer.D = mx.zeros((2,))
                mixer.dt_bias = mx.zeros((2,))
                x = mx.ones((1, 4, 32))
                B = C = mx.ones((1, 4, 32))
                dt = mx.broadcast_to(mx.array([-12.0, 120.0]), (1, 4, 2))
                delta = np.logaddexp(0.0, np.array([-12.0, 120.0]))
                if limits is not None:
                    delta = np.clip(delta, *limits)
                state = np.zeros(2)
                expected = []
                for _ in range(4):
                    state = np.exp(-0.01 * delta) * state + delta
                    expected.append(np.repeat(32 * state, 16))
                expected = np.array(expected)[None]

                full = mixer._ssm(x, B, C, dt, None, None)
                cache = ArraysCache(size=2)
                parts = [
                    mixer._ssm(x[:, :2], B[:, :2], C[:, :2], dt[:, :2], cache, None)
                ]
                for i in range(2, 4):
                    parts.append(
                        mixer._ssm(
                            x[:, i : i + 1],
                            B[:, i : i + 1],
                            C[:, i : i + 1],
                            dt[:, i : i + 1],
                            cache,
                            None,
                        )
                    )
                for output in (full, mx.concatenate(parts, axis=1)):
                    np.testing.assert_allclose(
                        np.array(output), expected, rtol=5e-4, atol=1e-8
                    )
                expected_state = np.broadcast_to(
                    state[None, :, None, None], (1, 2, 16, 32)
                )
                np.testing.assert_allclose(
                    np.array(cache[1]), expected_state, rtol=5e-4, atol=1e-8
                )

    def test_time_step_limit_load_model(self):
        from mlx.utils import tree_flatten

        model = granitemoehybrid.Model(
            granitemoehybrid.ModelArgs.from_dict(self.config)
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            save_config(dict(self.config), path / "config.json")
            mx.save_safetensors(
                str(path / "model.safetensors"), dict(tree_flatten(model.parameters()))
            )
            loaded, _ = load_model(path)
            self.assertEqual(loaded.args.time_step_limit, (0.0, float("inf")))
            limits = [0.01, 10.0]
            loaded, _ = load_model(path, model_config={"time_step_limit": limits})
            self.assertEqual(loaded.args.time_step_limit, limits)
            self.assertEqual(loaded.layers[0].mamba.time_step_limit, limits)

    def test_time_step_limit_model_cache(self):
        mx.random.seed(0)
        model = granitemoehybrid.Model(
            granitemoehybrid.ModelArgs.from_dict(self.config)
        )
        model.layers[0].mamba.dt_bias = mx.array([-12.0, 120.0])
        tokens = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])
        full = model(tokens)
        cache = model.make_cache()
        parts = [model(tokens[:, :4], cache=cache)]
        for i in range(4, 8):
            parts.append(model(tokens[:, i : i + 1], cache=cache))
        cached = mx.concatenate(parts, axis=1)
        self.assertTrue(mx.all(mx.isfinite(full)).item())
        np.testing.assert_allclose(
            np.array(full), np.array(cached), rtol=1e-4, atol=1e-5
        )


if __name__ == "__main__":
    unittest.main()
