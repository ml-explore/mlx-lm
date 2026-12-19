# Copyright © 2024 Apple Inc.

import copy
import importlib
import json
import math
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest import mock

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_map_with_path

from mlx_lm.kernels.gated_delta import gated_delta_kernel
from mlx_lm.layers import rope as rope_layers
from mlx_lm.layers.attention import create_causal_mask, scaled_dot_product_attention
from mlx_lm.layers.recurrent import (
    gated_delta_ops,
    gated_delta_update,
    ssm_attn,
    ssm_update,
)
from mlx_lm.models import model_package
from mlx_lm.models.cache import (
    ArraysCache,
    BatchKVCache,
    BatchRotatingKVCache,
    KVCache,
    RotatingKVCache,
    make_prompt_cache,
)


class TestModels(unittest.TestCase):
    def raon_args(self, **overrides):
        from mlx_lm.models.raon1_mini import ModelArgs

        args = dict(
            hidden_size=128,
            vocab_size=256,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=2,
            head_dim=128,
            q_lora_rank=64,
            kv_lora_rank=128,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            num_experts=4,
            num_experts_per_token=2,
            moe_intermediate_size=128,
            num_nextn_predict_layers=0,
            rda_decay_rank=128,
            rda_config=dict(
                num_heads=2,
                head_dim=128,
                conv_kernel_size=4,
                full_rank_gate=True,
                gate_lower_bound=-5.0,
                rda_layers=[1, 2],
                mla_layers=[3, 4],
            ),
        )
        args.update(overrides)
        return ModelArgs(**args)

    def test_raon1_mini(self):
        from mlx_lm.models.raon1_mini import Model

        model = Model(self.raon_args())
        self.model_test_runner(model, "raon1_mini", 256, 4)

    def test_raon_mhc_chart(self):
        from mlx_lm.models.raon1_mini import MHC

        mx.random.seed(29)
        module = MHC(self.raon_args())
        module.res.phi_z = mx.random.normal(module.res.phi_z.shape)
        module.res.b_z = mx.random.normal(module.res.b_z.shape)
        stream = mx.random.normal((2, 7, 4, 128))
        pre, post, residual = module.route(stream)
        self.assertEqual(pre.shape, (14, 4))
        self.assertTrue(mx.all((pre >= 0) & (pre <= 1)))
        self.assertTrue(mx.all((post >= 0) & (post <= 2)))
        self.assertTrue(mx.all(residual >= -1e-7))
        self.assertTrue(mx.allclose(residual.sum(-1), mx.ones((14, 4)), atol=1e-6))
        self.assertTrue(mx.allclose(residual.sum(-2), mx.ones((14, 4)), atol=1e-6))
        self.assertFalse(
            any("helmert" in key for key, _ in tree_flatten(module.parameters()))
        )

    def test_raon_cache_chunks(self):
        from mlx_lm.models.raon1_mini import Model

        mx.random.seed(30)
        model = Model(self.raon_args())
        model.eval()
        for layer in model.layers:
            if layer.is_linear:
                for name in ["q_conv1d", "k_conv1d", "v_conv1d"]:
                    conv = getattr(layer.self_attn, name)
                    conv.weight = mx.random.normal(conv.weight.shape) * 0.05
            if layer.is_moe:
                layer.moe.gate.weight = mx.random.normal((4, 128)) * 0.05
        tokens = mx.array([[1, 3, 9, 2, 4, 8, 7, 6, 5]])
        expected = model(tokens)
        for chunk in [1, 2, 4]:
            cache = model.make_cache()
            parts = [
                model(tokens[:, i : i + chunk], cache=cache) for i in range(0, 9, chunk)
            ]
            actual = mx.concatenate(parts, axis=1)
            self.assertTrue(mx.allclose(actual, expected, atol=2e-5, rtol=2e-5))
            self.assertEqual(cache[2].offset, 9)
            self.assertEqual(cache[0][3].dtype, mx.float32)
            self.assertEqual(cache[0][0].shape, (1, 3, 256))

    def test_raon_sanitize(self):
        from mlx_lm.models.raon1_mini import Model

        model = Model(self.raon_args(num_nextn_predict_layers=1))
        weights = dict(tree_flatten(model.parameters()))
        source = dict(weights)
        for i, layer in enumerate(model.layers):
            p = f"model.layers.{i}."
            if layer.is_linear:
                for name in ["q_conv1d", "k_conv1d", "v_conv1d"]:
                    key = p + f"self_attn.{name}.weight"
                    source[key] = source[key].squeeze(-1)
            else:
                q = source.pop(p + "self_attn.embed_q.weight").swapaxes(-1, -2)
                v = source.pop(p + "self_attn.unembed_out.weight")
                source[p + "self_attn.kv_b_proj.weight"] = mx.concatenate(
                    [q, v], axis=1
                ).reshape(-1, 128)
            if layer.is_moe:
                for old, new in [
                    ("gate_proj", "gate_proj"),
                    ("up_proj", "up_proj"),
                    ("down_proj", "down_proj"),
                ]:
                    stacked = source.pop(p + f"moe.switch_mlp.{new}.weight")
                    for e in range(4):
                        source[p + f"moe.experts.{e}.{old}.weight"] = stacked[e]
        source["model.layers.4.enorm.weight"] = mx.ones((128,))
        converted = model.sanitize(source)
        self.assertEqual(set(converted), set(weights))
        for key in weights:
            self.assertTrue(mx.array_equal(converted[key], weights[key]), key)
        again = model.sanitize(converted)
        self.assertEqual(set(again), set(converted))
        for key in converted:
            self.assertTrue(mx.array_equal(again[key], converted[key]), key)

    def test_raon_quantized_roundtrip(self):
        from mlx_lm.models.raon1_mini import Model
        from mlx_lm.utils import load_model, quantize_model, save_model

        for bits in [4, 6, 8]:
            mx.random.seed(31)
            args = self.raon_args()
            model, config = quantize_model(Model(args), asdict(args), 64, bits)
            model.eval()
            inputs = mx.array([[1, 2, 3]])
            expected = model(inputs)
            self.assertTrue(mx.all(mx.isfinite(expected)))
            self.assertEqual(model.layers[1].moe.gate.weight.dtype, mx.float32)
            self.assertEqual(model.layers[1].moe.switch_mlp.gate_proj.bits, bits)
            with tempfile.TemporaryDirectory() as path:
                save_model(path, model)
                (Path(path) / "config.json").write_text(json.dumps(config))
                restored, _ = load_model(Path(path))
                actual = restored(inputs)
                self.assertTrue(mx.array_equal(actual, expected))

    def test_raon_original_mxfp8_checkpoint(self):
        from mlx_lm.models.raon1_mini import Model
        from mlx_lm.utils import load_model

        mx.random.seed(7)
        args = self.raon_args()
        model = Model(args)
        weights = dict(tree_flatten(model.parameters()))
        packed = {}
        for i, layer in enumerate(model.layers):
            if not layer.is_moe:
                continue
            for name in ["gate_proj", "up_proj", "down_proj"]:
                key = f"model.layers.{i}.moe.switch_mlp.{name}"
                w, s = mx.quantize(
                    weights.pop(key + ".weight"), group_size=32, bits=8, mode="mxfp8"
                )
                packed[key] = (w, s)
                # The original checkpoint has one e4m3 tensor per expert.
                for e in range(args.num_experts):
                    expert = f"model.layers.{i}.moe.experts.{e}.{name}"
                    weights[expert + ".weight"] = w[e].view(mx.uint8)
                    weights[expert + ".weight_scale_inv"] = s[e]
        config = asdict(args)
        config["quantization_config"] = {
            "quant_method": "mxfp8",
            "weight_block_size": [1, 32],
        }
        with tempfile.TemporaryDirectory() as path:
            mx.save_safetensors(str(Path(path) / "model.safetensors"), weights)
            (Path(path) / "config.json").write_text(json.dumps(config))
            restored, _ = load_model(Path(path))
        for key, (w, s) in packed.items():
            layer = restored
            for part in key.split("."):
                layer = layer[int(part)] if part.isdigit() else getattr(layer, part)
            self.assertEqual(layer.mode, "mxfp8")
            self.assertTrue(mx.array_equal(layer.weight, w), key)
            self.assertTrue(mx.array_equal(layer.scales, s), key)
        self.assertIsInstance(
            restored.layers[1].moe.shared_experts.gate_proj, nn.Linear
        )
        self.assertIsInstance(restored.lm_head, nn.Linear)
        output = restored(mx.array([[1, 2, 3]]))
        self.assertTrue(mx.all(mx.isfinite(output)))

    def test_raon_quantized_cache(self):
        from mlx_lm.models.cache import QuantizedKVCache
        from mlx_lm.models.raon1_mini import Model

        model = Model(self.raon_args())
        model.eval()
        for bits in [4, 8]:
            cache = model.make_cache()
            for i, layer in enumerate(model.layers):
                if not layer.is_linear:
                    cache[i] = QuantizedKVCache(group_size=64, bits=bits)
            for tokens in [[[1, 2, 3]], [[4]], [[5, 6]]]:
                output = model(mx.array(tokens), cache=cache)
                self.assertEqual(output.shape, (1, len(tokens[0]), 256))
                self.assertTrue(mx.all(mx.isfinite(output)))
            self.assertEqual(cache[2].offset, 6)

    def test_raon_preserve_fp32_head(self):
        from mlx_lm.models.raon1_mini import Model
        from mlx_lm.utils import quantize_model

        args = self.raon_args(raon_fp32_export_head=True)
        model = Model(args)
        head = model.lm_head.weight
        model.update(
            tree_map_with_path(
                lambda key, value: (
                    value.astype(mx.bfloat16) if model.cast_predicate(key) else value
                ),
                model.parameters(),
            )
        )
        model, _ = quantize_model(model, asdict(args), 64, 4)
        output = model(mx.array([[1, 2, 3]]))
        mx.eval(output)
        self.assertIsInstance(model.lm_head, nn.Linear)
        self.assertEqual(model.lm_head.weight.dtype, mx.float32)
        self.assertTrue(mx.array_equal(model.lm_head.weight, head))
        self.assertEqual(output.dtype, mx.float32)
        self.assertTrue(mx.all(mx.isfinite(output)))

    def test_raon_fp16_rda_dynamic_range(self):
        from mlx_lm.models.raon1_mini import RDA

        mx.random.seed(53)
        block = RDA(self.raon_args())
        block.update(
            tree_map_with_path(
                lambda path, value: (
                    value if path in {"A_log", "dt_bias"} else value.astype(mx.float16)
                ),
                block.parameters(),
            )
        )
        block.b_proj.weight = mx.full(block.b_proj.weight.shape, -40 / 128, mx.float16)
        block.rda_w_proj.weight = mx.full(
            block.rda_w_proj.weight.shape, 40 / 128, mx.float16
        )
        block.v_proj.weight = mx.full(block.v_proj.weight.shape, 1 / 128, mx.float16)
        block.v_conv1d.weight = mx.ones_like(block.v_conv1d.weight)
        block.eval()
        result = block(mx.ones((1, 1, 128), dtype=mx.float16))
        mx.eval(result)
        self.assertEqual(result.dtype, mx.float16)
        self.assertTrue(mx.all(mx.isfinite(result)).item())
        reference = copy.deepcopy(block)
        reference.update(
            tree_map(lambda value: value.astype(mx.float32), reference.parameters())
        )
        expected = reference(mx.ones((1, 1, 128), dtype=mx.float32))
        mx.eval(expected)
        self.assertTrue(
            mx.allclose(
                result.astype(mx.float32), expected, rtol=0.01, atol=0.01
            ).item()
        )

    def test_raon_decode_matches_prefill(self):
        from mlx_lm.models.raon1_mini import Model

        mx.random.seed(41)
        model = Model(self.raon_args())
        model.update(
            tree_map(
                lambda p: (mx.random.normal(p.shape) * 0.05).astype(mx.bfloat16),
                model.parameters(),
            )
        )
        model.eval()
        tokens = [5, 17, 3, 99, 42, 7, 64, 21, 8, 130]
        full = model(mx.array([tokens]))[0].astype(mx.float32)
        cache = model.make_cache()
        steps = [model(mx.array([tokens[:4]]), cache=cache)[0, -1]]
        for t in tokens[4:]:
            steps.append(model(mx.array([[t]]), cache=cache)[0, -1])
        steps = mx.stack(steps).astype(mx.float32)
        self.assertTrue(mx.allclose(full[3:], steps, atol=5e-2, rtol=5e-2))
        self.assertTrue(mx.array_equal(full[3:].argmax(-1), steps.argmax(-1)))

    def test_raon_prefill_query_blocks(self):
        import mlx_lm.models.raon1_mini as raon

        mx.random.seed(43)
        model = raon.Model(self.raon_args())
        model.update(
            tree_map(
                lambda p: (mx.random.normal(p.shape) * 0.05).astype(mx.bfloat16),
                model.parameters(),
            )
        )
        model.eval()
        tokens = [(7 * i + 3) % 256 for i in range(37)]

        def run(block):
            old = raon._PREFILL_QUERY_BLOCK
            raon._PREFILL_QUERY_BLOCK = block
            try:
                cache = model.make_cache()
                out = [model(mx.array([tokens]), cache=cache)[0]]
            finally:
                raon._PREFILL_QUERY_BLOCK = old
            for t in (11, 12, 13):
                out.append(model(mx.array([[t]]), cache=cache)[0])
            return mx.concatenate(out)

        expected = run(1 << 30)
        for block in (9, 16, 18):
            self.assertTrue(mx.array_equal(run(block), expected))

    def test_raon_long_batched_generation(self):
        from mlx_lm.generate import BatchGenerator
        from mlx_lm.models.raon1_mini import Model

        def graph_edges(array):
            with tempfile.NamedTemporaryFile(suffix=".dot") as f:
                mx.export_to_dot(f.name, array)
                with open(f.name) as dot:
                    return sum(1 for line in dot if "->" in line)

        mx.random.seed(5)
        model = Model(self.raon_args())
        model.update(
            tree_map(
                lambda p: (mx.random.normal(p.shape) * 0.05).astype(mx.bfloat16),
                model.parameters(),
            )
        )
        model.eval()
        rng = np.random.default_rng(0)
        gen = BatchGenerator(
            model,
            stop_tokens=[[255]],
            completion_batch_size=4,
            prefill_batch_size=4,
            prefill_step_size=64,
            max_kv_size=None,
        )
        prompts = [
            rng.integers(1, 250, int(rng.integers(3, 30))).tolist() for _ in range(16)
        ]
        gen.insert(prompts, max_tokens=rng.integers(80, 200, len(prompts)).tolist())
        steps, worst = 0, 0
        while gen.next_generated():
            steps += 1
            if steps % 50 == 0 and gen._generation_batch is not None:
                for c in gen._generation_batch.prompt_cache:
                    for name in ("offset", "left_padding", "lengths"):
                        value = getattr(c, name, None)
                        if isinstance(value, mx.array):
                            worst = max(worst, graph_edges(value))
        gen.close()
        self.assertGreater(steps, 200)
        self.assertLess(worst, 64 * 8)

    def test_raon_merged_conv(self):
        from mlx_lm.models.raon1_mini import Model

        model = Model(self.raon_args())
        weights = dict(tree_flatten(model.parameters()))
        source = dict(weights)
        names = ["q_conv1d", "k_conv1d", "v_conv1d"]
        for i, layer in enumerate(model.layers):
            if layer.is_linear:
                p = f"model.layers.{i}.self_attn."
                parts = [source.pop(p + f"{name}.weight") for name in names]
                source[p + "qkv_conv1d.weight"] = mx.concatenate(parts, axis=0)
        converted = model.sanitize(source)
        self.assertEqual(set(converted), set(weights))
        for key in weights:
            self.assertTrue(mx.array_equal(converted[key], weights[key]), key)

    def test_raon_global_scaled_linear(self):
        from mlx_lm.models.raon1_mini import GlobalScaledLinear, Model
        from mlx_lm.utils import load_model, quantize_model, save_model

        mx.random.seed(37)
        path = "model.layers.1.moe.shared_experts.down_proj"
        args = self.raon_args()
        model, config = quantize_model(Model(args), asdict(args), 16, 4, mode="nvfp4")
        model.eval()
        linear = model.layers[1].moe.shared_experts.down_proj
        scale = mx.array(0.25, mx.float32)
        inputs = mx.array([[1, 2, 3]])
        with tempfile.TemporaryDirectory() as tmp:
            save_model(tmp, model)
            config["raon_global_scaled_linears"] = [path]
            config["quantization"][path] = False
            weights = mx.load(str(Path(tmp) / "model.safetensors"))
            weights[path + ".global_scale"] = scale
            mx.save_safetensors(str(Path(tmp) / "model.safetensors"), weights)
            (Path(tmp) / "config.json").write_text(json.dumps(config))
            restored, _ = load_model(Path(tmp))
            restored.eval()
            layer = restored.layers[1].moe.shared_experts.down_proj
            self.assertIsInstance(layer, GlobalScaledLinear)
            self.assertEqual(layer.global_scale.dtype, mx.float32)
            x = mx.random.normal((1, 3, linear.weight.shape[1] * 8)).astype(mx.bfloat16)
            expected = (linear(x).astype(mx.float32) * scale).astype(mx.bfloat16)
            self.assertTrue(mx.array_equal(layer(x), expected))
            self.assertTrue(mx.all(mx.isfinite(restored(inputs))))

    def test_raon_invalid_config(self):
        for override in [
            dict(use_grouped_topk=True),
            dict(mla_use_nope=False),
            dict(hidden_act="silu"),
            dict(raon_mhc_streams=1),
            dict(num_experts_per_token=5),
            dict(moe_layer_freq=0),
        ]:
            with self.assertRaises(ValueError):
                self.raon_args(**override)

    def test_kv_cache(self):
        cache = KVCache()

        k = mx.ones((1, 4, 1, 32), mx.float16)
        v = mx.ones((1, 4, 1, 32), mx.float16)

        k_up, v_up = cache.update_and_fetch(k, v)
        self.assertTrue(mx.array_equal(k_up, k))
        self.assertTrue(mx.array_equal(v_up, v))
        self.assertEqual(cache.offset, 1)

        k = mx.ones((1, 4, cache.step, 32), mx.float16)
        v = mx.ones((1, 4, cache.step, 32), mx.float16)
        k_up, v_up = cache.update_and_fetch(k, v)

        expected = mx.ones((1, 4, cache.step + 1, 32), mx.float16)
        self.assertTrue(mx.array_equal(k_up, expected))
        self.assertTrue(mx.array_equal(v_up, expected))
        self.assertEqual(cache.offset, cache.step + 1)

    def test_rotating_kv_cache(self):
        b, h, d = 1, 2, 32
        cache = RotatingKVCache(max_size=8)

        k = mx.random.uniform(shape=(b, h, 2, d))
        v = mx.random.uniform(shape=(b, h, 2, d))

        k_up, v_up = cache.update_and_fetch(k, v)
        self.assertTrue(mx.array_equal(k_up, k))
        self.assertTrue(mx.array_equal(v_up, v))
        self.assertEqual(cache.offset, 2)

        k = mx.random.uniform(shape=(b, h, 5, d))
        v = mx.random.uniform(shape=(b, h, 5, d))
        k_up, v_up = cache.update_and_fetch(k, v)
        self.assertTrue(mx.array_equal(k_up[..., 2:, :], k))
        self.assertTrue(mx.array_equal(v_up[..., 2:, :], v))

        k = mx.random.uniform(shape=(b, h, 4, d))
        v = mx.random.uniform(shape=(b, h, 4, d))
        k_up, v_up = cache.update_and_fetch(k, v)
        self.assertTrue(mx.array_equal(k_up[..., -4:, :], k))
        self.assertTrue(mx.array_equal(v_up[..., -4:, :], v))

        idx = 0
        for _ in range(10):
            k = mx.random.uniform(shape=(b, h, 1, d))
            v = mx.random.uniform(shape=(b, h, 1, d))
            k_up, v_up = cache.update_and_fetch(k, v)
            self.assertTrue(mx.array_equal(k_up[..., idx : idx + 1, :], k))
            self.assertTrue(mx.array_equal(v_up[..., idx : idx + 1, :], v))
            idx += 1
            idx %= 8

        # Try with nonzero keep
        cache = RotatingKVCache(max_size=8, keep=2)

        # Check a large update
        k = mx.random.uniform(shape=(b, h, 20, d))
        v = mx.random.uniform(shape=(b, h, 20, d))
        k_up, v_up = cache.update_and_fetch(k, v)
        self.assertTrue(mx.array_equal(k_up, k))
        self.assertTrue(mx.array_equal(v_up, v))

        # A bunch of small updates
        self.assertEqual(cache.offset, 20)
        idx = 2
        for i in range(10):
            k = mx.random.uniform(shape=(b, h, 1, d))
            v = mx.random.uniform(shape=(b, h, 1, d))
            k_up, v_up = cache.update_and_fetch(k, v)
            self.assertTrue(mx.array_equal(k_up[..., idx : idx + 1, :], k))
            self.assertTrue(mx.array_equal(v_up[..., idx : idx + 1, :], v))
            self.assertEqual(cache.offset, 21 + i)
            idx += 1
            if idx >= 8:
                idx = 2

    def test_rotating_kv_cache_chat_mode(self):
        # Test that the rotating kv cache can handle
        # alternating prompt/prefill with generation
        d = 4
        h = 2
        cache = RotatingKVCache(max_size=18)

        x = mx.random.uniform(shape=(1, h, 8, d))
        k, _ = cache.update_and_fetch(x, x)
        self.assertEqual(k.shape[2], 8)
        self.assertEqual(cache.offset, 8)

        x = mx.random.uniform(shape=(1, h, 1, d))
        k, _ = cache.update_and_fetch(x, x)
        self.assertEqual(k.shape[2], 9)
        self.assertEqual(cache.offset, 9)
        self.assertTrue(mx.allclose(x, k[..., 8:9, :]))

        x = mx.random.uniform(shape=(1, h, 2, d))
        k, _ = cache.update_and_fetch(x, x)
        self.assertEqual(k.shape[2], 11)
        self.assertEqual(cache.offset, 11)
        self.assertTrue(mx.allclose(x, k[..., 9:11, :]))

        x = mx.random.uniform(shape=(1, h, 3, d))
        k, _ = cache.update_and_fetch(x, x)
        self.assertEqual(k.shape[2], 14)
        self.assertEqual(cache.offset, 14)
        self.assertTrue(mx.allclose(x, k[..., 11:14, :]))

        x = mx.random.uniform(shape=(1, h, 6, d))
        k, _ = cache.update_and_fetch(x, x)
        self.assertEqual(cache.offset, 20)
        self.assertTrue(mx.allclose(x, k[..., -6:, :]))

        x = mx.random.uniform(shape=(1, h, 2, d))
        k, _ = cache.update_and_fetch(x, x)
        self.assertEqual(cache.offset, 22)
        self.assertTrue(mx.allclose(x, k[..., -2:, :]))

    def test_causal_mask_padding(self):
        right_padding = mx.array([2, 1, 0])
        mask = create_causal_mask(3, right_padding=right_padding)

        causal_mask = create_causal_mask(3)
        self.assertTrue(
            mx.array_equal(mask[0, 0], causal_mask & mx.array([True, False, False]))
        )
        self.assertTrue(
            mx.array_equal(mask[1, 0], causal_mask & mx.array([True, True, False]))
        )
        self.assertTrue(mx.array_equal(mask[2, 0], causal_mask))

        left_padding = mx.array([2, 1, 0])
        mask = create_causal_mask(3, left_padding=left_padding)

        self.assertTrue(
            mx.array_equal(mask[0, 0], causal_mask & mx.array([False, False, True]))
        )
        self.assertTrue(
            mx.array_equal(mask[1, 0], causal_mask & mx.array([False, True, True]))
        )
        self.assertTrue(mx.array_equal(mask[2, 0], causal_mask))

    def test_mask_with_window(self):
        mask = create_causal_mask(5, 0, window_size=3)
        expected_sums = mx.array([1, 2, 3, 3, 3])
        sums = mask.sum(axis=1)
        self.assertTrue(mx.array_equal(sums, expected_sums))

        mask = create_causal_mask(5, 1, window_size=3)
        self.assertEqual(mask.shape, (5, 6))
        expected_sums = mx.array([2, 3, 3, 3, 3])
        sums = mask.sum(axis=1)
        self.assertTrue(mx.array_equal(sums, expected_sums))

        mask = create_causal_mask(5, 2, window_size=3)
        self.assertEqual(mask.shape, (5, 7))
        expected_sums = mx.array([3, 3, 3, 3, 3])
        sums = mask.sum(axis=1)
        self.assertTrue(mx.array_equal(sums, expected_sums))

    def test_llama_model_sliding_attention(self):
        from mlx_lm.models import llama

        args = llama.ModelArgs(
            model_type="llama",
            hidden_size=64,
            num_hidden_layers=4,
            intermediate_size=256,
            num_attention_heads=8,
            num_key_value_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=128,
            sliding_window=4,
            layer_types=[
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            tie_word_embeddings=False,
            rope_theta=10000.0,
        )
        model = llama.Model(args)

        tokens = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
        out = model(tokens)
        mx.eval(out)
        self.assertEqual(out.shape, (1, 5, args.vocab_size))

        caches = model.make_cache()
        self.assertIsInstance(caches[0], KVCache)
        self.assertIsInstance(caches[1], RotatingKVCache)
        self.assertIsInstance(caches[2], RotatingKVCache)
        self.assertIsInstance(caches[3], KVCache)

        caches = model.make_cache()
        step = model(tokens[:, :2], cache=caches)
        mx.eval(step)
        step = model(tokens[:, 2:3], cache=caches)
        mx.eval(step)
        self.assertEqual(caches[0].offset, 3)
        self.assertEqual(caches[1].offset, 3)

    def test_rope(self):
        rope = rope_layers.initialize_rope(32, base=100, traditional=False)
        self.assertTrue(isinstance(rope, nn.RoPE))

        rope = rope_layers.initialize_rope(
            32,
            base=100,
            traditional=False,
            scaling_config={"rope_type": "linear", "factor": 10.0},
        )
        self.assertTrue(isinstance(rope, nn.RoPE))

        rope = rope_layers.initialize_rope(
            32,
            base=100,
            traditional=False,
            scaling_config={"rope_type": "llama3", "factor": 2.0},
        )
        self.assertTrue(isinstance(rope, rope_layers.Llama3RoPE))

        rope = rope_layers.initialize_rope(
            16,
            base=100.0,
            traditional=False,
            scaling_config={
                "rope_type": "proportional",
                "partial_rotary_factor": 0.5,
            },
        )
        self.assertTrue(isinstance(rope, rope_layers.ProportionalRoPE))
        expected_freqs = 100.0 ** (mx.arange(0, 8, 2, dtype=mx.float32) / 16)
        self.assertTrue(mx.allclose(rope._freqs[:4], expected_freqs))
        self.assertTrue(mx.all(mx.isinf(rope._freqs[4:])))

        x = mx.arange(16, dtype=mx.float32).reshape(1, 1, 1, 16)
        y = rope(x, offset=1)
        expected_rotated = mx.fast.rope(
            mx.concatenate([x[..., :4], x[..., 8:12]], axis=-1),
            8,
            traditional=False,
            base=None,
            scale=1.0,
            offset=1,
            freqs=expected_freqs,
        )
        expected = mx.concatenate(
            [
                expected_rotated[..., :4],
                x[..., 4:8],
                expected_rotated[..., 4:],
                x[..., 12:],
            ],
            axis=-1,
        )
        mx.eval(y, expected)
        self.assertTrue(mx.allclose(y, expected))

    def test_su_scaled_rope_no_mutation(self):
        rope = rope_layers.SuScaledRoPE(
            dims=8,
            max_position_embeddings=131072,
            original_max_position_embeddings=4096,
            long_factor=[1.0] * 4,
        )
        x = mx.ones((1, 2, 4, 8))
        rope(x)
        mx.eval(x)
        self.assertTrue((x == 1).all())

    def test_yarn_rope_no_mutation(self):
        rope = rope_layers.YarnRoPE(
            dims=8,
            scaling_factor=2.0,
            mscale=1.0,
            mscale_all_dim=0,
        )
        x = mx.ones((1, 2, 4, 8))
        rope(x)
        mx.eval(x)
        self.assertTrue((x == 1).all())

    def test_quantized_sdpa(self):
        cache = KVCache()

        k = 1e-1 * mx.random.normal(shape=(1, 1, 256, 32))
        v = 1e-1 * mx.random.normal(shape=(1, 1, 256, 32))

        cache.update_and_fetch(k, v)
        quant_cache = cache.to_quantized(group_size=32, bits=8)

        k = 1e-1 * mx.random.normal(shape=(1, 1, 1, 32))
        v = 1e-1 * mx.random.normal(shape=(1, 1, 1, 32))

        k_up, v_up = cache.update_and_fetch(k, v)
        qk_up, qv_up = quant_cache.update_and_fetch(k, v)

        q = 1e-1 * mx.random.normal(shape=(1, 4, 257, 32))

        mask = "causal"
        out = scaled_dot_product_attention(
            q,
            k_up,
            v_up,
            cache=cache,
            mask=mask,
            scale=1.0,
        )
        qout = scaled_dot_product_attention(
            q,
            qk_up,
            qv_up,
            cache=quant_cache,
            mask=mask,
            scale=1.0,
        )
        self.assertTrue(mx.allclose(out, qout, rtol=1e-2, atol=1e-2))

    def test_quantized_sdpa_gqa_batched_mask(self):
        # Regression test: quantized SDPA with grouped-query attention and a
        # batched (B >= 2) padding mask used to crash with a broadcast error
        # because the mask lacked the n_repeats axis introduced by the GQA
        # reshape of the scores.
        B, n_q_heads, n_kv_heads, L, D = 2, 8, 2, 16, 32

        cache = KVCache()
        k = 1e-1 * mx.random.normal(shape=(B, n_kv_heads, L, D))
        v = 1e-1 * mx.random.normal(shape=(B, n_kv_heads, L, D))
        k_up, v_up = cache.update_and_fetch(k, v)
        quant_cache = cache.to_quantized(group_size=32, bits=8)
        qk_up, qv_up = quant_cache.keys_and_values()

        q = 1e-1 * mx.random.normal(shape=(B, n_q_heads, L, D))

        # Batched padding mask, shape (B, 1, L, L), as produced by BatchKVCache.
        mask = mx.ones((B, 1, L, L), dtype=mx.bool_)
        mask[1, :, :, L // 2 :] = False

        out = scaled_dot_product_attention(
            q, k_up, v_up, cache=cache, mask=mask, scale=1.0
        )
        qout = scaled_dot_product_attention(
            q, qk_up, qv_up, cache=quant_cache, mask=mask, scale=1.0
        )
        mx.eval(out, qout)
        self.assertEqual(qout.shape, (B, n_q_heads, L, D))
        self.assertTrue(mx.all(mx.isfinite(qout)).item())
        self.assertTrue(mx.allclose(out, qout, rtol=1e-2, atol=1e-2))

    def model_test_runner(self, model, model_type, vocab_size, num_layers):
        self.assertEqual(len(model.layers), num_layers)
        self.assertEqual(model.model_type, model_type)

        for t in [mx.float32, mx.float16]:
            # Leave packed integer weights alone
            model.update(
                tree_map(
                    lambda p: (
                        p.astype(t) if mx.issubdtype(p.dtype, mx.floating) else p
                    ),
                    model.parameters(),
                )
            )

            inputs = mx.array([[0, 1]])
            outputs = model(inputs)
            self.assertEqual(outputs.shape, (1, 2, vocab_size))
            self.assertEqual(outputs.dtype, t)

            cache = make_prompt_cache(model)
            outputs = model(inputs, cache=cache)
            self.assertEqual(outputs.shape, (1, 2, vocab_size))
            self.assertEqual(outputs.dtype, t)

            outputs = model(mx.argmax(outputs[0, -1:, :], keepdims=True), cache=cache)
            self.assertEqual(outputs.shape, (1, 1, vocab_size))
            self.assertEqual(outputs.dtype, t)

        # Test batch size > 1
        inputs = mx.array([[0, 1], [2, 3]])
        outputs = model(inputs)
        self.assertEqual(outputs.shape, (2, 2, vocab_size))

        # Make sure the model can be copied / pickled
        copy.deepcopy(model)

    @unittest.skipIf(
        not mx.metal.is_available(), "Global scale is only supported on Metal backend"
    )
    def test_switch_linear_global_scale(self):
        from mlx_lm.layers.moe import SwitchLinear
        from mlx_lm.utils import dequantize_model

        mx.random.seed(0)
        E, N, K = 8, 128, 256
        layer = SwitchLinear(K, N, E, bias=False)
        # Scale the experts apart so a mixed up scale shows in the output.
        layer.weight = layer.weight * mx.array(
            [[1, 2, 4, 8][e % 4] for e in range(E)], mx.float32
        ).reshape((E, 1, 1))

        ql = layer.to_quantized(group_size=16, bits=4, mode="nvfp4", global_scale=True)
        self.assertEqual(ql.global_scale.shape, (E,))
        self.assertEqual(ql.global_scale.dtype, mx.float32)

        x = mx.random.normal((16, 1, K))
        indices = mx.random.randint(0, E, (16,))
        w_hat = mx.stack(
            [
                mx.dequantize(
                    ql.weight[e],
                    ql.scales[e],
                    mode="nvfp4",
                    global_scale=ql.global_scale[e],
                    dtype=x.dtype,
                )
                for e in range(E)
            ]
        )
        expected = x @ w_hat[indices].swapaxes(-1, -2)
        self.assertTrue(mx.allclose(ql(x, indices), expected, atol=1e-4))

        # dequantize_model applies each expert's scale.
        holder = nn.Module()
        holder.layer = ql
        weight = dequantize_model(holder).layer.weight.astype(mx.float32)
        self.assertTrue(mx.allclose(weight, w_hat, rtol=1e-2, atol=1e-6))

        # Without it the layer keeps the plain nvfp4 parameters
        self.assertNotIn(
            "global_scale",
            layer.to_quantized(group_size=16, bits=4, mode="nvfp4", global_scale=False),
        )
        with self.assertRaises(ValueError):
            layer.to_quantized(group_size=32, bits=4, mode="mxfp4", global_scale=True)

    def left_padding_test_runner(self, model):
        # A prompt run on its own must produce the same logits as the same
        # prompt run as a shorter, left-padded member of a batch, both for
        # the prefill and for a subsequent decode step.
        model.update(tree_map(lambda p: p.astype(mx.float32), model.parameters()))

        short = [5, 6, 7]
        long = [11, 12, 13, 14, 15, 16]
        pad = len(long) - len(short)

        cache = make_prompt_cache(model)
        single = model(mx.array([short]), cache=cache)[0, -1]
        next_tok = mx.argmax(single)
        single_next = model(next_tok.reshape(1, 1), cache=cache)[0, -1]

        batch_cache = [
            BatchKVCache(left_padding=[pad, 0]) for _ in make_prompt_cache(model)
        ]
        batch = mx.array([[0] * pad + short, long])
        batched = model(batch, cache=batch_cache)[0, -1]
        next_toks = mx.array([[next_tok.item()], [0]])
        batched_next = model(next_toks, cache=batch_cache)[0, -1]

        self.assertTrue(mx.allclose(single, batched, rtol=1e-4, atol=1e-4))
        self.assertTrue(mx.allclose(single_next, batched_next, rtol=1e-4, atol=1e-4))

    def test_bailing_moe_v3(self):
        from dataclasses import replace

        from mlx_lm import utils
        from mlx_lm.layers.moe import QuantizedSwitchLinear
        from mlx_lm.models import bailing_moe_v3

        args = bailing_moe_v3.ModelArgs(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=32,
            moe_intermediate_size=32,
            moe_shared_expert_intermediate_size=32,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
            num_shared_experts=1,
            n_group=2,
            topk_group=1,
            layer_group_size=4,
            head_dim=32,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_nope_head_dim=16,
            qk_rope_head_dim=16,
            v_head_dim=32,
        )
        model = bailing_moe_v3.Model(args)
        model.eval()
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

        flash_args = replace(args, q_lora_rank=None)
        flash_model = bailing_moe_v3.Model(flash_args)
        flash_model.eval()
        self.assertIsInstance(flash_model.layers[3].attention.q_proj, nn.Linear)
        self.model_test_runner(
            flash_model,
            flash_args.model_type,
            flash_args.vocab_size,
            flash_args.num_hidden_layers,
        )

        fp8_model, _ = utils.quantize_model(
            bailing_moe_v3.Model(args),
            {},
            group_size=None,
            bits=None,
            mode="mxfp8",
        )
        kda = fp8_model.layers[0].attention
        mla = fp8_model.layers[3].attention
        self.assertIsInstance(kda.q_proj, nn.QuantizedLinear)
        self.assertIsInstance(kda.g_proj, nn.QuantizedLinear)
        self.assertIsInstance(kda.b_proj, nn.Linear)
        self.assertIsInstance(
            fp8_model.layers[1].mlp.switch_mlp.gate_proj,
            QuantizedSwitchLinear,
        )
        self.assertIsInstance(fp8_model.model.word_embeddings, nn.Embedding)
        self.assertIsInstance(fp8_model.lm_head, nn.Linear)
        for projection in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "g_proj"):
            self.assertIsInstance(getattr(mla, projection), nn.Linear)
        for projection in ("embed_q", "unembed_out"):
            self.assertIsInstance(
                getattr(mla, projection), bailing_moe_v3.layers.MultiLinear
            )

        base_scale = (args.qk_nope_head_dim + args.qk_rope_head_dim) ** -0.5
        self.assertAlmostEqual(model.layers[3].attention.scale, base_scale)
        yarn_args = replace(
            args,
            rope_scaling={"rope_type": "yarn", "factor": 40.0, "mscale_all_dim": 1.0},
        )
        s = 0.1 * math.log(40.0) + 1.0
        self.assertAlmostEqual(
            bailing_moe_v3.Model(yarn_args).layers[3].attention.scale,
            base_scale * s * s,
        )
        # these must leave the scale alone
        for rs in (
            {"rope_type": "yarn", "factor": 40.0, "mscale_all_dim": 0},
            {"rope_type": "yarn", "factor": 1.0, "mscale_all_dim": 1.0},
            {"rope_type": "default", "factor": 40.0, "mscale_all_dim": 1.0},
        ):
            self.assertAlmostEqual(
                bailing_moe_v3.Model(replace(args, rope_scaling=rs))
                .layers[3]
                .attention.scale,
                base_scale,
            )

        model = bailing_moe_v3.Model(args)
        weights = dict(tree_flatten(model.parameters()))
        saved = {
            k.replace(".attention.o_proj.", ".attention.dense."): v
            for k, v in weights.items()
        }
        self.assertIn("model.layers.0.attention.dense.weight", saved)
        loaded = bailing_moe_v3.Model(args)
        loaded.load_weights(list(loaded.sanitize(saved).items()), strict=True)
        inputs = mx.array([[0, 1, 2]])
        self.assertTrue(mx.allclose(loaded(inputs), model(inputs)).item())

    def test_gear(self):
        from mlx_lm.models import gear

        args = gear.ModelArgs(
            model_type="gear",
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=16,
            rms_norm_eps=1e-6,
            vocab_size=100,
            layer_types=[
                "sliding_attention",
                "conv_mixer",
                "full_attention",
                "conv_mixer",
            ],
            sliding_window=4,
            conv_L_cache=3,
            rope_theta=10000,
            rope_local_base_freq=1000,
        )
        model = gear.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_llama(self):
        from mlx_lm.models import llama

        args = llama.ModelArgs(
            model_type="llama",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
        )
        model = llama.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_lfm2(self):
        from mlx_lm.models import lfm2

        args = lfm2.ModelArgs(
            model_type="lfm2",
            hidden_size=1024,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            norm_eps=1e-5,
            vocab_size=10_000,
            full_attn_idxs=[0, 1, 2],
            rope_theta=10000,
            block_dim=1024,
            block_ffn_dim_multiplier=1.5,
            block_auto_adjust_ff_dim=True,
            block_ff_dim=2048,
            block_multiple_of=256,
            max_position_embeddings=1000,
            conv_bias=True,
            conv_L_cache=3,
        )
        model = lfm2.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_lfm3(self):
        from mlx_lm.models import lfm3

        def make_args(**overrides):
            defaults = dict(
                model_type="lfm3",
                vocab_size=10_000,
                hidden_size=256,
                intermediate_size=512,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=1000,
                norm_eps=1e-5,
                conv_bias=False,
                conv_L_cache=7,
                layer_types=["conv", "full_attention", "conv", "sliding_attention"],
                sliding_window=8,
                rope_parameters={
                    "full_attention": {"rope_theta": 1e6, "partial_rotary_factor": 0.5},
                    "sliding_attention": {"rope_theta": 1e4},
                },
            )
            defaults.update(overrides)
            return lfm3.ModelArgs(**defaults)

        args = make_args()
        self.assertEqual(args.head_dim, 64)
        model = lfm3.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

        # Full attention uses proportional partial RoPE; sliding uses full RoPE.
        fa_rope = model.layers[1].self_attn.rope
        swa_rope = model.layers[3].self_attn.rope
        self.assertIsInstance(fa_rope, rope_layers.ProportionalRoPE)
        self.assertIsInstance(swa_rope, nn.RoPE)
        x = mx.arange(1, 65, dtype=mx.float32).reshape(1, 1, 1, 64)
        y = fa_rope(x, offset=5)
        self.assertTrue(mx.allclose(y[..., 16:32], x[..., 16:32]))
        self.assertTrue(mx.allclose(y[..., 48:64], x[..., 48:64]))
        self.assertFalse(mx.allclose(y[..., :16], x[..., :16]))

        # Subset of layer_types (no sliding_attention or conv) and no sandwich norm.
        subset_model = lfm3.Model(
            make_args(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                layer_types=["full_attention", "full_attention"],
                sliding_window=None,
                use_sandwich_norm=False,
            )
        )
        self.assertFalse(hasattr(subset_model.layers[0], "post_operator_norm"))
        self.assertFalse(hasattr(subset_model.layers[0], "post_ffn_norm"))
        self.assertEqual(
            subset_model(mx.array([[1, 2, 3]]), cache=subset_model.make_cache()).shape,
            (1, 3, 256),
        )

        # Sanitize: prefix strip, g_proj rename, conv transpose, idempotency, tied lm_head.
        conv_w = mx.arange(256 * 7, dtype=mx.float32).reshape(256, 1, 7)
        gate_w = mx.ones((4, 256))
        sanitized = model.sanitize(
            {
                "language_model.model.layers.0.conv.conv.weight": conv_w,
                "model.layers.1.self_attn.g_proj.weight": gate_w,
                "lm_head.weight": mx.zeros((10_000, 256)),
            }
        )
        self.assertTrue(
            mx.array_equal(
                sanitized["model.layers.0.conv.conv.weight"],
                conv_w.transpose(0, 2, 1),
            )
        )
        self.assertIn("model.layers.1.self_attn.gate_proj.weight", sanitized)
        self.assertNotIn("lm_head.weight", sanitized)
        sanitized_twice = model.sanitize(sanitized)
        self.assertTrue(
            mx.array_equal(
                sanitized_twice["model.layers.0.conv.conv.weight"],
                sanitized["model.layers.0.conv.conv.weight"],
            )
        )

        # Cached prefill, chunked prefill, decode, and left-padded batching past window.
        with mx.stream(mx.cpu):
            mx.random.seed(0)
            cache_args = make_args(
                vocab_size=128,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=6,
                layer_types=[
                    "conv",
                    "full_attention",
                    "conv",
                    "sliding_attention",
                    "conv",
                    "sliding_attention",
                ],
                sliding_window=8,
            )
            cache_model = lfm3.Model(cache_args)
            tokens = mx.random.randint(
                0, cache_args.vocab_size, (1, 3 * cache_args.sliding_window)
            )
            full = cache_model(tokens)
            for prefill in [
                1,
                cache_args.sliding_window,
                cache_args.sliding_window + 4,
            ]:
                with self.subTest(prefill=prefill):
                    cache = cache_model.make_cache()
                    steps = [cache_model(tokens[:, :prefill], cache=cache)]
                    for i in range(prefill, tokens.shape[1]):
                        steps.append(cache_model(tokens[:, i : i + 1], cache=cache))
                    cached = mx.concatenate(steps, axis=1)
                    self.assertTrue(mx.allclose(full, cached, atol=1e-4))

            # Multi-token chunked prefill on non-empty caches.
            chunk_cache = cache_model.make_cache()
            chunk_steps = [
                cache_model(tokens[:, i : i + 6], cache=chunk_cache)
                for i in range(0, tokens.shape[1], 6)
            ]
            self.assertTrue(
                mx.allclose(full, mx.concatenate(chunk_steps, axis=1), atol=1e-4)
            )

            # Left-padded heterogeneous batching across conv, full, and sliding layers.
            short = [5, 6, 7, 8, 9]
            long = list(range(10, 23))
            pad = len(long) - len(short)

            single_cache = cache_model.make_cache()
            single = cache_model(mx.array([short]), cache=single_cache)[0, -1]
            next_tok = mx.argmax(single).item()
            single_next = cache_model(mx.array([[next_tok]]), cache=single_cache)[0, -1]

            batch_cache = []
            for layer in cache_model.layers:
                if layer.layer_type == "conv":
                    batch_cache.append(ArraysCache(size=1, left_padding=[pad, 0]))
                elif layer.layer_type == "sliding_attention":
                    batch_cache.append(
                        BatchRotatingKVCache(
                            max_size=cache_args.sliding_window,
                            left_padding=[pad, 0],
                        )
                    )
                else:
                    batch_cache.append(BatchKVCache(left_padding=[pad, 0]))
            batch = mx.array([[0] * pad + short, long])
            batched = cache_model(batch, cache=batch_cache)[0, -1]
            batched_next = cache_model(mx.array([[next_tok], [0]]), cache=batch_cache)[
                0, -1
            ]
            self.assertTrue(mx.allclose(single, batched, rtol=1e-4, atol=1e-4))
            self.assertTrue(
                mx.allclose(single_next, batched_next, rtol=1e-4, atol=1e-4)
            )

    def test_lfm2_intermediate_size(self):
        from mlx_lm.models import lfm2

        # Newer LFM2.5 configs ship intermediate_size instead of block_ff_dim
        args = lfm2.ModelArgs.from_dict(
            {
                "model_type": "lfm2",
                "hidden_size": 1024,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "norm_eps": 1e-5,
                "vocab_size": 10_000,
                "full_attn_idxs": [0, 1, 2],
                "rope_theta": 10000,
                "block_dim": 1024,
                "block_ffn_dim_multiplier": 1.0,
                "block_auto_adjust_ff_dim": False,
                "intermediate_size": 2560,
                "block_multiple_of": 256,
                "max_position_embeddings": 1000,
                "conv_bias": True,
                "conv_L_cache": 3,
            }
        )
        self.assertEqual(args.block_ff_dim, 2560)
        model = lfm2.Model(args)
        self.assertEqual(
            model.model.layers[0].feed_forward.w1.weight.shape, (2560, 1024)
        )

    def test_lfm2_moe(self):
        from mlx_lm.models import lfm2_moe

        args = lfm2_moe.ModelArgs(
            model_type="lfm2_moe",
            hidden_size=1024,
            intermediate_size=7168,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            norm_eps=1e-5,
            vocab_size=10_000,
            full_attn_idxs=[0, 1, 2],
            rope_theta=10000,
            max_position_embeddings=1000,
            conv_bias=True,
            conv_L_cache=3,
            moe_intermediate_size=1792,
            num_dense_layers=2,
            num_experts=4,
            num_experts_per_tok=2,
            norm_topk_prob=True,
            use_expert_bias=True,
        )
        model = lfm2_moe.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_bitnet(self):
        from mlx_lm.models import bitnet

        args = bitnet.ModelArgs(
            model_type="bitnet",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            num_key_value_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
        )
        model = bitnet.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_phi2(self):
        from mlx_lm.models import phi

        args = phi.ModelArgs()
        model = phi.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_phi3(self):
        from mlx_lm.models import phi3

        args = phi3.ModelArgs(
            model_type="phi3",
            hidden_size=3072,
            num_hidden_layers=32,
            intermediate_size=8192,
            num_attention_heads=32,
            rms_norm_eps=1e-5,
            vocab_size=32064,
        )
        model = phi3.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_gemma(self):
        from mlx_lm.models import gemma

        args = gemma.ModelArgs(
            model_type="gemma",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            head_dim=128,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
            num_key_value_heads=4,
        )
        model = gemma.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_mixtral(self):
        from mlx_lm.models import mixtral

        # Make a baby mixtral, because it will actually do the
        # eval
        args = mixtral.ModelArgs(
            model_type="mixtral",
            vocab_size=100,
            hidden_size=32,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_experts_per_tok=2,
            num_key_value_heads=2,
            num_local_experts=4,
        )
        model = mixtral.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_olmo(self):
        from mlx_lm.models import olmo

        args = olmo.ModelArgs(
            model_type="olmo",
            d_model=1024,
            n_layers=4,
            mlp_hidden_size=2048,
            n_heads=2,
            vocab_size=10_000,
            embedding_size=10_000,
        )
        model = olmo.Model(args)
        self.model_test_runner(
            model,
            args.model_type,
            args.vocab_size,
            args.n_layers,
        )

    def test_qwen4_exp(self):
        from mlx_lm.models import qwen4_exp

        args = qwen4_exp.ModelArgs(
            model_type="qwen4_exp",
            text_config=dict(
                hidden_size=64,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=32,
                vocab_size=10_000,
                rms_norm_eps=1e-6,
                full_attention_interval=4,
                num_experts=8,
                num_experts_per_tok=2,
                moe_intermediate_size=32,
                shared_expert_intermediate_size=32,
                linear_num_key_heads=2,
                linear_num_value_heads=4,
                linear_key_head_dim=16,
                linear_value_head_dim=16,
                linear_conv_kernel_dim=4,
                hc_count=4,
                hc_lowrank=16,
                indexer_n_heads=2,
                indexer_kv_heads=1,
                indexer_head_dim=16,
                indexer_budget=8,
                indexer_compress_ratio=4,
                ngram_size=3,
                heads_per_ngram=2,
                ngram_vocab_size_base=101,
                ple_embed_dim=128,
                ple_layer_ids=[2],
                eos_token_id=1,
                rope_parameters={
                    "rope_theta": 10000000,
                    "partial_rotary_factor": 0.25,
                },
            ),
        )
        model = qwen4_exp.Model(args)

        # Each checkpoint layout (split block inject, n-gram row shards, norms as `w`
        # for HF and mlx-vlm) must sanitize to the model weights.
        ref = copy.deepcopy(model)
        nn.quantize(
            ref,
            32,
            4,
            class_predicate=lambda _, m: hasattr(m, "to_quantized")
            and m.weight.shape[-1] % 32 == 0,
        )
        weights = dict(tree_flatten(ref.parameters()))
        self.assertEqual(set(ref.sanitize(weights)), set(weights))
        r = args.text.hc_lowrank
        n = len(ref.model.layers[1].ple.ple_embedding.ngram_embedding)
        layouts = [
            ("model.language_model.", True, "shard_"),  # HF
            ("language_model.model.", True, "shards."),  # mlx-vlm
            ("language_model.model.", False, "shard_"),  # TensorFold
            ("model.", False, "shards."),  # older mlx-lm conversions
        ]
        for pre, raw, shard in layouts:
            ckpt = {}
            for k, v in weights.items():
                if raw and k.endswith(qwen4_exp.checkpoint._FOLD_ONE):
                    v = v - 1
                ckpt[k.replace("model.", pre, 1)] = v
            for k in [k for k in ckpt if k.endswith("input_mix_weight_down.weight")]:
                p = k[: -len("weight")]
                inject = p.replace("input_mix_weight_down", "block_inject_weight")
                for name in ("weight", "scales", "biases"):
                    v = ckpt.pop(p + name)
                    ckpt[p + name] = v[:r]
                    ckpt[inject + name] = v[r:]
            p = pre + "layers.1.ple.ple_embedding.ngram_embedding."
            for name in ("weight", "scales", "biases"):
                table = mx.concatenate([ckpt.pop(f"{p}{h}.{name}") for h in range(n)])
                rows = math.ceil(table.shape[0] / 128) * 128
                table = mx.pad(table, [(0, rows - table.shape[0]), (0, 0)])
                for i, part in enumerate(mx.split(table, 4)):
                    ckpt[f"{p}{shard}{i}.{name}"] = part
            out = ref.sanitize(ckpt)
            self.assertEqual(set(out), set(weights))
            for k, v in weights.items():
                self.assertTrue(mx.array_equal(out[k], v), (pre, k))

        # The checkpoint's n-gram hash constants are checked, then dropped.
        key = "model.layers.1.ple.ple_embedding.layer_multipliers"
        mults = model.model.layers[1].ple.ple_embedding._mults
        self.assertEqual(model.sanitize({key: mults}), {})
        with self.assertRaises(ValueError):
            model.sanitize({key: mults + 2})

        self.model_test_runner(
            model, args.model_type, args.text.vocab_size, args.text.num_hidden_layers
        )

        # The runner leaves the model in float16, too coarse to compare logits.
        model.update(tree_map(lambda p: p.astype(mx.float32), model.parameters()))

        # Past the indexer budget, prefill plus decoding must match a full prefill.
        a = mx.array([list(range(2, 24))])
        full = model(a)
        cache = make_prompt_cache(model)
        steps = [model(a[:, :15], cache=cache)]
        steps += [model(a[:, i : i + 1], cache=cache) for i in range(15, 22)]
        self.assertTrue(mx.allclose(full, mx.concatenate(steps, axis=1), atol=1e-4))

        # A batch must match each row alone: a fresh row merged next to one with
        # state (left padding), and right-padded prompts (batch generator).
        b = mx.array([list(range(30, 37))])
        cache = make_prompt_cache(model)
        model(a[:, :15], cache=cache)
        fresh = make_prompt_cache(model)
        merged = [cs[0].merge(list(cs)) for cs in zip(cache, fresh, strict=True)]
        out = model(mx.concatenate([a[:, 15:], b]), cache=merged)
        self.assertTrue(mx.allclose(out[:1], full[:, 15:], atol=1e-4))
        self.assertTrue(mx.allclose(out[1:], model(b), atol=1e-4))

        empty = zip(make_prompt_cache(model), make_prompt_cache(model), strict=True)
        right = [cs[0].merge(list(cs)) for cs in empty]
        for c in right:
            c.prepare(lengths=[22, 7], right_padding=[0, 15])
        model(mx.concatenate([a, mx.pad(b, [(0, 0), (0, 15)])]), cache=right)
        for c in right:
            c.finalize()
        step = mx.array([[31], [31]])
        out = model(step, cache=right)
        for i, x in enumerate((a, b)):
            alone = model(mx.concatenate([x, step[:1]], axis=1))[:, -1:]
            self.assertTrue(mx.allclose(out[i : i + 1], alone, atol=1e-4))

    def test_qwen3_moe(self):
        from mlx_lm.models import qwen3_moe

        args = qwen3_moe.ModelArgs(
            model_type="qwen3_moe",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            num_key_value_heads=4,
            rms_norm_eps=1e-5,
            head_dim=128,
            vocab_size=10_000,
            decoder_sparse_step=1,
            mlp_only_layers=[],
            num_experts_per_tok=4,
            num_experts=16,
            moe_intermediate_size=1024,
            rope_theta=1000,
            max_position_embeddings=4096,
            tie_word_embeddings=False,
            norm_topk_prob=True,
        )
        model = qwen3_moe.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def check_moe_sanitize(self, model, num_experts, moe_attr):
        """Expert stacking must not be gated on layer 0 being an MoE layer."""
        moe = [i for i, l in enumerate(model.model.layers) if hasattr(l.mlp, moe_attr)]
        self.assertNotIn(0, moe)
        names = ("gate_proj", "up_proj", "down_proj")
        weights = {
            f"model.layers.{i}.mlp.experts.{e}.{n}.weight": mx.zeros((1, 1))
            for i in moe
            for e in range(num_experts)
            for n in names
        }
        self.assertEqual(
            sorted(model.sanitize(weights)),
            sorted(
                f"model.layers.{i}.mlp.{moe_attr}.{n}.weight"
                for i in moe
                for n in names
            ),
        )

    def test_qwen3_moe_sanitize_sparse_step(self):
        from mlx_lm.models import qwen3_moe

        args = qwen3_moe.ModelArgs(
            model_type="qwen3_moe",
            hidden_size=32,
            num_hidden_layers=4,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            head_dim=8,
            vocab_size=128,
            decoder_sparse_step=2,
            mlp_only_layers=[],
            num_experts_per_tok=2,
            num_experts=4,
            moe_intermediate_size=64,
            rope_theta=1000,
            max_position_embeddings=512,
            tie_word_embeddings=False,
            norm_topk_prob=True,
        )
        # A sparse step of 2 makes only the odd layers MoE.
        self.check_moe_sanitize(qwen3_moe.Model(args), args.num_experts, "switch_mlp")

    def test_qwen3_next_sanitize_sparse_step(self):
        from mlx_lm.models import qwen3_next

        args = qwen3_next.ModelArgs(
            model_type="qwen3_next",
            hidden_size=32,
            num_hidden_layers=4,
            intermediate_size=64,
            num_attention_heads=4,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_conv_kernel_dim=4,
            num_experts=4,
            num_experts_per_tok=2,
            decoder_sparse_step=2,
            shared_expert_intermediate_size=64,
            mlp_only_layers=[],
            moe_intermediate_size=64,
            rms_norm_eps=1e-5,
            vocab_size=128,
            num_key_value_heads=2,
            rope_theta=1000.0,
            partial_rotary_factor=0.25,
            max_position_embeddings=512,
            head_dim=8,
        )
        model = qwen3_next.Model(args)
        self.check_moe_sanitize(model, args.num_experts, "switch_mlp")

        # MLX conversions store the norms as 1 + weight; Hugging Face's
        # checkpoints, with the experts one by one, as an offset from 1.
        base = mx.arange(8, dtype=mx.float32)
        converted = model.sanitize(
            {
                "model.layers.1.mlp.switch_mlp.gate_proj.weight": mx.zeros((4, 1, 1)),
                "model.norm.weight": base + 1.0,
            }
        )
        self.assertTrue(mx.array_equal(converted["model.norm.weight"], base + 1.0))
        hf = {"model.norm.weight": base}
        for e in range(args.num_experts):
            for n in ("up_proj", "down_proj", "gate_proj"):
                hf[f"model.layers.1.mlp.experts.{e}.{n}.weight"] = mx.zeros((1, 1))
        hf = model.sanitize(hf)
        self.assertTrue(mx.array_equal(hf["model.norm.weight"], base + 1.0))
        self.assertIn("model.layers.1.mlp.switch_mlp.gate_proj.weight", hf)

    def test_klear_sanitize_sparse_step(self):
        from mlx_lm.models import klear

        args = klear.ModelArgs(
            model_type="Klear",
            hidden_size=32,
            num_hidden_layers=4,
            intermediate_size=64,
            num_attention_heads=4,
            attention_bias=False,
            mlp_only_layers=[],
            num_experts=4,
            num_experts_per_tok=2,
            decoder_sparse_step=2,
            n_shared_experts=1,
            moe_intermediate_size=64,
            rms_norm_eps=1e-5,
            vocab_size=128,
            num_key_value_heads=2,
            rope_theta=1000.0,
            max_position_embeddings=512,
            norm_topk_prob=True,
        )
        self.check_moe_sanitize(klear.Model(args), args.num_experts, "experts")

    def ernie4_5_moe_model(self):
        from mlx_lm.models import ernie4_5_moe

        args = ernie4_5_moe.ModelArgs(
            hidden_size=8,
            intermediate_size=8,
            moe_intermediate_size=8,
            model_type="ernie4_5_moe",
            max_position_embeddings=64,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_hidden_layers=2,
            rms_norm_eps=1e-5,
            vocab_size=16,
            rope_theta=1000.0,
            use_bias=False,
            tie_word_embeddings=True,
            moe_num_experts=4,
            moe_k=2,
            moe_layer_start_index=1,
        )
        return ernie4_5_moe.Model(args)

    def test_ernie4_5_moe_sanitize_correction_bias(self):
        model = self.ernie4_5_moe_model()
        gate = "model.layers.1.mlp.gate.weight"
        old = "model.layers.1.mlp.moe_statics.e_score_correction_bias"
        key = "model.layers.1.mlp.e_score_correction_bias"
        gate_weight = mx.zeros((4, 8))

        # The checkpoint stores the bias as [1, E]. The model expects [E].
        bias = mx.arange(4, dtype=mx.float32)
        weights = model.sanitize({gate: gate_weight, old: bias[None]})
        self.assertNotIn(old, weights)
        self.assertEqual(weights[key].shape, (4,))
        self.assertTrue(mx.array_equal(weights[key], bias))
        weights = model.sanitize(weights)
        self.assertTrue(mx.array_equal(weights[key], bias))

        # A MoE layer without a bias gets zeros.
        weights = model.sanitize({gate: gate_weight})
        self.assertTrue(mx.array_equal(weights[key], mx.zeros((4,))))

        # Pipeline loading can pass only some layers, or none.
        self.assertEqual(model.sanitize({}), {})
        dense = {"model.layers.0.mlp.gate_proj.weight": mx.zeros((8, 8))}
        self.assertEqual(list(model.sanitize(dense)), list(dense))

        # The bias and the gate stay in fp32, as in the checkpoint.
        self.assertFalse(model.cast_predicate(key))
        self.assertFalse(model.cast_predicate(gate))
        self.assertTrue(
            model.cast_predicate("model.layers.1.mlp.switch_mlp.gate_proj.weight")
        )

    def test_ernie4_5_moe_correction_bias_routing(self):
        model = self.ernie4_5_moe_model()
        moe = model.layers[1].mlp

        # With x = ones, the logit of expert e is the sum of its gate row.
        logits = mx.array([2.0, 1.0, 0.99, -3.0])
        bias = mx.array([0.0, 0.0, 0.05, 0.0])
        weights = dict(tree_flatten(model.parameters()))
        weights["model.layers.1.mlp.gate.weight"] = mx.broadcast_to(
            logits[:, None] / 8, (4, 8)
        )
        weights["model.layers.1.mlp.moe_statics.e_score_correction_bias"] = bias[
            None
        ].astype(mx.bfloat16)
        model.load_weights(list(model.sanitize(weights).items()), strict=True)
        self.assertEqual(moe.e_score_correction_bias.dtype, mx.bfloat16)

        probs = mx.softmax(logits)
        unbiased = set(mx.argsort(-probs)[:2].tolist())
        expected = set(mx.argsort(-(probs + bias))[:2].tolist())
        # The bias must flip a near-tie, otherwise the test checks nothing.
        self.assertNotEqual(unbiased, expected)

        # Replace the experts with one-hot outputs to read the routing weights.
        selected = {}

        def switch_mlp(x, inds):
            selected["inds"] = inds
            one_hot = (inds[..., None] == mx.arange(4)).astype(mx.float32)
            return mx.pad(one_hot, [(0, 0), (0, 0), (0, 0), (0, 4)])

        moe.switch_mlp = switch_mlp
        with mock.patch.object(mx, "argpartition", wraps=mx.argpartition) as argpart:
            out = moe(mx.ones((1, 1, 8)))

        # A bf16 bias must not lower the precision of the selection scores.
        self.assertEqual(argpart.call_args.args[0].dtype, mx.float32)
        self.assertEqual(set(selected["inds"].flatten().tolist()), expected)

        expected_weights = mx.zeros(4)
        for i in expected:
            expected_weights[i] = probs[i] / sum(probs[j] for j in expected)
        self.assertTrue(mx.allclose(out[0, 0, :4], expected_weights, atol=1e-5))

    def test_qwen3(self):
        from mlx_lm.models import qwen3

        args = qwen3.ModelArgs(
            model_type="qwen3",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            num_key_value_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
            head_dim=128,
            max_position_embeddings=4096,
            tie_word_embeddings=False,
            rope_theta=1000,
        )
        model = qwen3.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_qwen3_rope_parameters(self):
        # Regression test: configs saved by transformers >= 5 nest rope_theta
        # and rope_scaling under rope_parameters and drop the flat fields.
        from mlx_lm.models import qwen3

        config = {
            "model_type": "qwen3",
            "hidden_size": 1024,
            "num_hidden_layers": 4,
            "intermediate_size": 2048,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "rms_norm_eps": 1e-5,
            "vocab_size": 10_000,
            "head_dim": 128,
            "max_position_embeddings": 4096,
            "tie_word_embeddings": False,
            "rope_parameters": {"rope_theta": 1000.0, "rope_type": "default"},
        }
        args = qwen3.ModelArgs.from_dict(config)
        self.assertEqual(args.rope_theta, 1000.0)
        model = qwen3.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

        # Scaling parameters must reach the rope layer.
        config["rope_parameters"] = {
            "rope_theta": 1000.0,
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 1024,
        }
        args = qwen3.ModelArgs.from_dict(config)
        self.assertEqual(args.rope_theta, 1000.0)
        self.assertEqual(args.rope_scaling, config["rope_parameters"])
        model = qwen3.Model(args)
        self.assertIsInstance(model.layers[0].self_attn.rope, rope_layers.YarnRoPE)

        # Flat fields from older configs still take priority.
        config["rope_theta"] = 2000.0
        config["rope_scaling"] = {"rope_type": "linear", "factor": 2.0}
        args = qwen3.ModelArgs.from_dict(config)
        self.assertEqual(args.rope_theta, 2000.0)
        self.assertEqual(args.rope_scaling, config["rope_scaling"])

        # No rope_theta anywhere is an error, not a silent default.
        del config["rope_theta"], config["rope_scaling"]
        del config["rope_parameters"]["rope_theta"]
        with self.assertRaises(ValueError):
            qwen3.ModelArgs.from_dict(config)

    def test_rope_scaling_reaches_rope_layer(self):
        # Regression test: these model types built nn.RoPE directly, so
        # rope_scaling in the config had no effect.
        llama3 = {
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 16,
        }
        linear = {"rope_type": "linear", "factor": 4.0}
        common = {
            "vocab_size": 100,
            "hidden_size": 64,
            "num_hidden_layers": 1,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
        }
        # model_type -> (extra config, rotary dims, traditional)
        cases = {
            "stablelm": (
                {
                    "rope_theta": 10000,
                    "use_qkv_bias": False,
                    "partial_rotary_factor": 0.25,
                    "layer_norm_eps": 1e-5,
                },
                4,
                False,
            ),
            "phi": ({"partial_rotary_factor": 0.5}, 8, False),
            "mixtral": ({"num_local_experts": 4, "num_experts_per_tok": 2}, 16, False),
            "starcoder2": ({}, 16, False),
            "gemma": ({"head_dim": 16, "rms_norm_eps": 1e-5}, 16, False),
            "cohere": ({}, 16, True),
        }

        def rope_of(module, config):
            args = module.ModelArgs.from_dict(config)
            return module.Model(args).layers[0].self_attn.rope

        for model_type, (extra, dims, traditional) in cases.items():
            with self.subTest(model_type=model_type):
                module = importlib.import_module(f"mlx_lm.models.{model_type}")
                config = {"model_type": model_type, **common, **extra}

                rope = rope_of(module, {**config, "rope_scaling": llama3})
                self.assertIsInstance(rope, rope_layers.Llama3RoPE)
                self.assertEqual(rope.dims, dims)
                self.assertEqual(rope.traditional, traditional)

                rope = rope_of(module, {**config, "rope_scaling": linear})
                self.assertIsInstance(rope, nn.RoPE)
                self.assertEqual(rope.scale, 0.25)
                self.assertEqual(rope.dims, dims)

                # Without rope_scaling the rotary is unchanged.
                rope = rope_of(module, config)
                self.assertIsInstance(rope, nn.RoPE)
                self.assertEqual(rope.scale, 1.0)
                self.assertEqual(rope.dims, dims)
                self.assertEqual(rope.traditional, traditional)

    def test_qwen3_5_family_sanitize(self):
        text_config = {
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "rms_norm_eps": 1e-5,
            "vocab_size": 32,
            "linear_num_value_heads": 1,
            "linear_num_key_heads": 1,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
            "linear_conv_kernel_dim": 1,
            "full_attention_interval": 1,
            "tie_word_embeddings": False,
            "max_position_embeddings": 64,
        }
        norm_key = "model.language_model.layers.0.input_layernorm.weight"
        conv_key = "model.language_model.layers.0.linear_attn.conv1d.weight"
        hf_experts = "model.language_model.layers.0.mlp.experts"
        switch_mlp = "model.language_model.layers.0.mlp.switch_mlp"
        old_norm_key = "language_model.model.layers.0.input_layernorm.weight"
        old_conv_key = "language_model.model.layers.0.linear_attn.conv1d.weight"
        sanitized_keys = sorted(
            [norm_key, conv_key, f"{switch_mlp}.up_proj.weight", "lm_head.weight"]
        )
        base = mx.arange(8, dtype=mx.float32)

        for model_type, mtp_key in (
            ("qwen3_5", "mtp.fc.weights"),
            ("qwen3_5_moe", "mtp.fc.weight"),
        ):
            package = model_package({"model_type": model_type})
            module = importlib.import_module(f"mlx_lm.models.{package}")
            args = module.ModelArgs.from_dict(
                {
                    "model_type": model_type,
                    "text_config": {"model_type": model_type, **text_config},
                }
            )
            model = module.Model(args)

            # Hugging Face's checkpoint.
            gate_up = mx.arange(2 * 6 * 4, dtype=mx.float32).reshape(2, 6, 4)
            converted = model.sanitize(
                {
                    norm_key: base,
                    conv_key: mx.zeros((4, 1, 3)),
                    f"{hf_experts}.gate_up_proj": gate_up,
                    f"{hf_experts}.down_proj": mx.zeros((2, 4, 3)),
                    mtp_key: mx.zeros((1,)),
                    "model.visual.patch_embed.proj.weight": mx.zeros((1,)),
                }
            )
            self.assertTrue(mx.array_equal(converted[norm_key], base + 1.0))
            self.assertEqual(converted[conv_key].shape, (4, 3, 1))
            self.assertTrue(
                mx.array_equal(
                    converted[f"{switch_mlp}.gate_proj.weight"], gate_up[:, :3]
                )
            )
            self.assertTrue(
                mx.array_equal(
                    converted[f"{switch_mlp}.up_proj.weight"], gate_up[:, 3:]
                )
            )
            self.assertIn(f"{switch_mlp}.down_proj.weight", converted)
            self.assertFalse(
                any(k.startswith(("mtp.", "model.visual.")) for k in converted)
            )

            # Converted by this mlx-lm: unchanged.
            again = model.sanitize(dict(converted))
            self.assertEqual(sorted(again), sorted(converted))
            self.assertTrue(mx.array_equal(again[norm_key], base + 1.0))

            # Converted by an older mlx-lm.
            old = model.sanitize(
                {
                    old_norm_key: base + 1.0,
                    old_conv_key: mx.zeros((4, 3, 1)),
                    "language_model.model.layers.0.mlp.switch_mlp.up_proj.weight": (
                        mx.zeros((2, 3, 4))
                    ),
                    "language_model.lm_head.weight": mx.zeros((32, 8)),
                    "vision_tower.patch_embed.proj.weight": mx.zeros((1,)),
                }
            )
            self.assertEqual(sorted(old), sanitized_keys)
            self.assertTrue(mx.array_equal(old[norm_key], base + 1.0))

            # A text-only MLX conversion.
            text = model.sanitize(
                {
                    "model.layers.0.input_layernorm.weight": base + 1.0,
                    "model.layers.0.linear_attn.conv1d.weight": mx.zeros((4, 3, 1)),
                    "model.layers.0.mlp.switch_mlp.up_proj.weight": (
                        mx.zeros((2, 3, 4))
                    ),
                    "lm_head.weight": mx.zeros((32, 8)),
                }
            )
            self.assertEqual(sorted(text), sanitized_keys)
            self.assertTrue(mx.array_equal(text[norm_key], base + 1.0))

            # A text-only Hugging Face checkpoint.
            hf_text = model.sanitize(
                {
                    "model.layers.0.input_layernorm.weight": base,
                    "model.layers.0.linear_attn.conv1d.weight": mx.zeros((4, 1, 3)),
                }
            )
            self.assertTrue(mx.array_equal(hf_text[norm_key], base + 1.0))
            self.assertEqual(hf_text[conv_key].shape, (4, 3, 1))

    def test_qwen3_5_moe_sanitize_stacks_experts(self):
        package = model_package({"model_type": "qwen3_5_moe"})
        module = importlib.import_module(f"mlx_lm.models.{package}")
        args = module.ModelArgs.from_dict(
            {
                "model_type": "qwen3_5_moe",
                "text_config": {
                    "model_type": "qwen3_5_moe_text",
                    "hidden_size": 8,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 1,
                    "num_key_value_heads": 1,
                    "vocab_size": 32,
                    "full_attention_interval": 1,
                    "num_experts": 2,
                    "num_experts_per_tok": 1,
                    "moe_intermediate_size": 3,
                    "shared_expert_intermediate_size": 3,
                },
            }
        )
        model = module.Model(args)
        weights = {}
        for e in range(2):
            experts = f"model.layers.0.mlp.experts.{e}"
            weights[f"{experts}.gate_proj.weight"] = mx.full((3, 8), e)
            weights[f"{experts}.up_proj.weight"] = mx.full((3, 8), 10 + e)
            weights[f"{experts}.down_proj.weight"] = mx.full((8, 3), 20 + e)
        converted = model.sanitize(weights)

        switch_mlp = "model.language_model.layers.0.mlp.switch_mlp"
        names = ("down_proj", "gate_proj", "up_proj")
        self.assertEqual(sorted(converted), [f"{switch_mlp}.{n}.weight" for n in names])
        for n, first, shape in (
            ("gate_proj", 0, (3, 8)),
            ("up_proj", 10, (3, 8)),
            ("down_proj", 20, (8, 3)),
        ):
            expected = mx.stack([mx.full(shape, first), mx.full(shape, first + 1)])
            self.assertTrue(
                mx.array_equal(converted[f"{switch_mlp}.{n}.weight"], expected)
            )

    def _prism_hadamard_packed(self, rows, width, seed):
        # Random 2-bit affine weights that dequantize exactly, and the dense
        # weights they hold once the folded Hadamard rotation is undone.
        from mlx_lm.models import prism_hadamard_qwen35 as phq

        k1, k2, k3 = mx.random.split(mx.random.key(seed), 3)
        codes = mx.random.randint(0, 4, (rows, width // 16, 16), key=k1)
        shifts = 2 * mx.arange(16, dtype=mx.uint32)
        weight = (codes.astype(mx.uint32) << shifts).sum(axis=-1).astype(mx.uint32)
        scales = mx.random.uniform(0.01, 0.05, (rows, width // 128), key=k2)
        scales = scales.astype(mx.float16)
        biases = -1.5 * scales
        signs = mx.where(mx.random.bernoulli(0.5, (width,), key=k3), 1.0, -1.0)
        dense = mx.dequantize(weight, scales, biases, group_size=128, bits=2)
        dense = phq.layers.hadamard_rotate(
            dense.astype(mx.float32), 512, signs, inverse=True
        )
        packed = {"weight": weight, "scales": scales, "biases": biases, "signs": signs}
        return packed, dense

    def test_prism_hadamard_qwen35_layers(self):
        from mlx_lm.models import prism_hadamard_qwen35 as phq

        packed, dense = self._prism_hadamard_packed(192, 1024, 0)
        layer = phq.layers.HadamardQuantizedLinear(1024, 192, 512)
        layer.update(packed)
        x = mx.random.normal((3, 5, 1024), key=mx.random.key(1)).astype(mx.float16)
        self.assertTrue(
            mx.allclose(layer(x), x.astype(mx.float32) @ dense.T, atol=2e-2, rtol=2e-2)
        )

        packed, table = self._prism_hadamard_packed(64, 512, 2)
        embed = phq.layers.HadamardQuantizedEmbedding(512, 64, 512)
        embed.update(packed)
        ids = mx.array([[0, 5, 63], [7, 7, 1]])
        self.assertTrue(mx.allclose(embed(ids), table[ids], atol=1e-2))
        h = mx.random.normal((2, 512), key=mx.random.key(3)).astype(mx.float16)
        self.assertTrue(
            mx.allclose(
                embed.as_linear(h), h.astype(mx.float32) @ table.T, atol=2e-2, rtol=2e-2
            )
        )

        with self.assertRaises(ValueError):
            phq.layers.HadamardQuantizedLinear(1024, 64, 384)
        with self.assertRaises(ValueError):
            phq.layers.HadamardQuantizedLinear(768, 64, 512)

    def test_prism_hadamard_qwen35_matches_qwen3_5(self):
        import json
        import tempfile
        from pathlib import Path

        from mlx_lm.models import prism_hadamard_qwen35 as phq
        from mlx_lm.models import qwen3_5
        from mlx_lm.utils import load_model

        text_config = {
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
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "linear_attn.in_proj_qkv",
            "linear_attn.in_proj_z",
            "linear_attn.out_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )

        def text_path(path):
            # The packs name the modules as qwen3_5's text model did.
            return path.replace("model.language_model.", "model.", 1)

        def build(schema, tied):
            # A packed checkpoint plus a stock qwen3_5 model holding the
            # unfolded weights.
            text = dict(text_config, tie_word_embeddings=tied)
            ref = qwen3_5.Model(
                qwen3_5.ModelArgs.from_dict(
                    {"model_type": "qwen3_5", "text_config": text}
                )
            )
            named = dict(ref.named_modules())
            embed = "model.language_model.embed_tokens"
            paths = [p for p in named if p.endswith(targets) or p in (embed, "lm_head")]
            weights = {text_path(k): v for k, v in tree_flatten(ref.parameters())}
            modules = []
            for seed, path in enumerate(paths):
                rows, width = named[path].weight.shape
                packed, dense = self._prism_hadamard_packed(rows, width, 100 + seed)
                weights.update({f"{text_path(path)}.{k}": v for k, v in packed.items()})
                named[path].weight = dense
                modules.append(
                    {
                        "path": text_path(path),
                        "block": 512,
                        "embedding": path == embed,
                        "dtype": "float16",
                    }
                )
            prefix = "" if schema == 1 else "language_model."
            weights = {prefix + k: v for k, v in weights.items()}
            if schema == 2:
                weights["vision_tower.patch_embed.proj.weight"] = mx.zeros((4, 4))
            config = {
                "model_type": "prism_hadamard_qwen35",
                "schema_version": schema,
                "tensor_namespace": phq.config._NAMESPACES[schema],
                "gdn_activation_layout": "grouped",
                "quantization": {"bits": 2, "group_size": 128, "mode": "affine"},
                "modules": modules,
                "text_config": text,
            }
            return config, weights, ref

        ids = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])
        for schema, tied in [(1, False), (1, True), (2, False), (2, True)]:
            with self.subTest(schema=schema, tied=tied):
                config, weights, ref = build(schema, tied)
                with tempfile.TemporaryDirectory() as d:
                    mx.save_safetensors(str(Path(d) / "model.safetensors"), weights)
                    (Path(d) / "config.json").write_text(json.dumps(config))
                    model, _ = load_model(Path(d))
                self.assertIsInstance(model, phq.Model)
                n_packed = sum(
                    isinstance(m, phq.layers.HadamardQuantizedLinear)
                    for _, m in model.named_modules()
                )
                self.assertEqual(n_packed, len(config["modules"]))
                out = model(ids).astype(mx.float32)
                expected = ref(ids).astype(mx.float32)
                err = mx.abs(out - expected).max() / mx.abs(expected).max()
                self.assertLess(err.item(), 2e-2)

        config, weights, _ = build(1, tied=False)
        with self.assertRaises(ValueError):
            phq.ModelArgs.from_dict(dict(config, tensor_namespace="mlx-vlm-qwen3_5"))
        key = next(k for k in weights if k.endswith(".signs"))
        weights[key] = weights[key] * 2
        model = phq.Model(phq.ModelArgs.from_dict(config))
        with self.assertRaises(ValueError):
            model.sanitize(weights)

    def test_gemma4_convert_then_load_keeps_language_model_prefix(self):
        from mlx_lm.models import gemma4

        args = gemma4.ModelArgs.from_dict(
            {
                "model_type": "gemma4",
                "vocab_size": 32,
                "text_config": {
                    "model_type": "gemma4_text",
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
                    "hidden_size_per_layer_input": 0,
                    "num_kv_shared_layers": 0,
                    "tie_word_embeddings": True,
                },
            }
        )
        model = gemma4.Model(args)

        base = mx.arange(8, dtype=mx.float32)
        norm_key = "model.language_model.layers.0.input_layernorm.weight"
        old_mlx_norm_key = "language_model.model.layers.0.input_layernorm.weight"

        converted = model.sanitize(
            {
                norm_key: base,
                "model.vision_tower.stub": mx.zeros((1,), dtype=mx.float32),
            }
        )
        self.assertEqual(list(converted), [norm_key])
        self.assertTrue(mx.array_equal(converted[norm_key], base))

        # Older MLX conversions
        loaded = model.sanitize({old_mlx_norm_key: base})
        self.assertEqual(list(loaded), [norm_key])
        self.assertTrue(mx.array_equal(loaded[norm_key], base))

    def test_gemma4_raw_hf_language_model_names_unchanged(self):
        from mlx_lm.models import gemma4

        args = gemma4.ModelArgs.from_dict(
            {
                "model_type": "gemma4",
                "vocab_size": 32,
                "text_config": {
                    "model_type": "gemma4_text",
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
                    "hidden_size_per_layer_input": 0,
                    "num_kv_shared_layers": 0,
                    "tie_word_embeddings": True,
                },
            }
        )
        model = gemma4.Model(args)

        base = mx.arange(8, dtype=mx.float32)
        hf_norm_key = "model.language_model.layers.0.input_layernorm.weight"

        converted = model.sanitize({hf_norm_key: base})
        self.assertEqual(list(converted), [hf_norm_key])
        self.assertTrue(mx.array_equal(converted[hf_norm_key], base))

    def test_gemma4_raw_hf_moe_expert_weights_split_for_switch_glu(self):
        from mlx_lm.models import gemma4

        args = gemma4.ModelArgs.from_dict(
            {
                "model_type": "gemma4",
                "vocab_size": 32,
                "text_config": {
                    "model_type": "gemma4_text",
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
                    "hidden_size_per_layer_input": 0,
                    "num_kv_shared_layers": 0,
                    "tie_word_embeddings": True,
                    "enable_moe_block": True,
                    "num_experts": 2,
                    "top_k_experts": 1,
                    "moe_intermediate_size": 3,
                },
            }
        )
        model = gemma4.Model(args)

        gate_up = mx.arange(2 * 6 * 8, dtype=mx.float32).reshape(2, 6, 8)
        down = mx.arange(2 * 8 * 3, dtype=mx.float32).reshape(2, 8, 3)

        converted = model.sanitize(
            {
                "model.language_model.layers.0.experts.gate_up_proj": gate_up,
                "model.language_model.layers.0.experts.down_proj": down,
            }
        )

        gate_key = "model.language_model.layers.0.experts.switch_glu.gate_proj.weight"
        up_key = "model.language_model.layers.0.experts.switch_glu.up_proj.weight"
        down_key = "model.language_model.layers.0.experts.switch_glu.down_proj.weight"

        self.assertIn(gate_key, converted)
        self.assertIn(up_key, converted)
        self.assertIn(down_key, converted)
        self.assertTrue(mx.array_equal(converted[gate_key], gate_up[:, :3, :]))
        self.assertTrue(mx.array_equal(converted[up_key], gate_up[:, 3:, :]))
        self.assertTrue(mx.array_equal(converted[down_key], down))
        self.assertFalse(any("gate_up_proj" in k for k in converted))

    def test_gemma4_moe_router_quantizes_to_8bit(self):
        from mlx_lm.layers.moe import QuantizedSwitchLinear
        from mlx_lm.models import gemma4
        from mlx_lm.utils import quantize_model

        args = gemma4.ModelArgs.from_dict(
            {
                "model_type": "gemma4",
                "vocab_size": 64,
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": 64,
                    "num_hidden_layers": 1,
                    "intermediate_size": 128,
                    "moe_intermediate_size": 128,
                    "num_attention_heads": 1,
                    "num_key_value_heads": 1,
                    "num_global_key_value_heads": 1,
                    "head_dim": 64,
                    "global_head_dim": 64,
                    "sliding_window": 8,
                    "sliding_window_pattern": 1,
                    "layer_types": ["full_attention"],
                    "hidden_size_per_layer_input": 0,
                    "num_kv_shared_layers": 0,
                    "tie_word_embeddings": True,
                    "enable_moe_block": True,
                    "num_experts": 8,
                    "top_k_experts": 2,
                },
            }
        )
        model = gemma4.Model(args)
        model, config = quantize_model(
            model,
            {"model_type": "gemma4", "text_config": copy.deepcopy(args.text_config)},
            group_size=64,
            bits=4,
        )

        layer = model.model.language_model.layers[0]
        self.assertIsInstance(layer.router.proj, nn.QuantizedLinear)
        self.assertEqual(layer.router.proj.bits, 8)
        self.assertIsInstance(layer.experts.switch_glu.gate_proj, QuantizedSwitchLinear)
        self.assertEqual(layer.experts.switch_glu.gate_proj.bits, 4)
        self.assertEqual(
            config["quantization"]["model.language_model.layers.0.router.proj"]["bits"],
            8,
        )
        self.assertEqual(config["quantization"]["bits"], 4)

    def test_gemma4_vocab_size_from_text_config(self):
        from mlx_lm.models import gemma4

        text_config = {
            "model_type": "gemma4_text",
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "intermediate_size": 16,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "global_head_dim": 8,
            "layer_types": ["full_attention"],
            "hidden_size_per_layer_input": 0,
            "num_kv_shared_layers": 0,
        }
        # transformers' Gemma4Config has no top-level vocab_size.
        args = gemma4.ModelArgs.from_dict(
            {"model_type": "gemma4", "text_config": dict(text_config, vocab_size=32)}
        )
        model = gemma4.Model(args)
        self.assertEqual(model.model.language_model.embed_tokens.weight.shape, (32, 8))
        self.assertEqual(model(mx.array([[0, 1, 2]])).shape, (1, 3, 32))

        args = gemma4.ModelArgs.from_dict(
            {"model_type": "gemma4", "vocab_size": 48, "text_config": text_config}
        )
        self.assertEqual(args.text.vocab_size, 48)

    def test_granite_sensitive_projections_quantize_to_8bit(self):
        from mlx_lm.models import granite
        from mlx_lm.utils import quantize_model

        args = granite.ModelArgs(
            model_type="granite",
            hidden_size=64,
            num_hidden_layers=1,
            intermediate_size=128,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=64,
            logits_scaling=1.0,
            attention_multiplier=0.015625,
            embedding_multiplier=1.0,
            residual_multiplier=1.0,
            max_position_embeddings=2048,
            num_key_value_heads=2,
            attention_bias=False,
            mlp_bias=False,
            rope_theta=10000.0,
            tie_word_embeddings=False,
        )
        model = granite.Model(args)
        model, config = quantize_model(
            model,
            {"model_type": "granite"},
            group_size=16,
            bits=4,
            mode="nvfp4",
        )

        layer = model.model.layers[0]
        for sensitive in (layer.self_attn.o_proj, layer.mlp.down_proj, model.lm_head):
            self.assertIsInstance(sensitive, nn.QuantizedLinear)
            self.assertEqual(sensitive.bits, 8)
        self.assertIsInstance(layer.self_attn.q_proj, nn.QuantizedLinear)
        self.assertEqual(layer.self_attn.q_proj.bits, 4)
        self.assertEqual(
            config["quantization"]["model.layers.0.self_attn.o_proj"]["bits"], 8
        )
        self.assertEqual(
            config["quantization"]["model.layers.0.mlp.down_proj"]["bits"], 8
        )
        self.assertEqual(config["quantization"]["lm_head"]["bits"], 8)
        self.assertEqual(config["quantization"]["bits"], 4)

    def test_qwen2_moe(self):
        from mlx_lm.models import qwen2_moe

        args = qwen2_moe.ModelArgs(
            model_type="qwen2_moe",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
            num_experts_per_tok=4,
            num_experts=16,
            moe_intermediate_size=1024,
            shared_expert_intermediate_size=2048,
        )
        model = qwen2_moe.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_qwen2(self):
        from mlx_lm.models import qwen2

        args = qwen2.ModelArgs(
            model_type="qwen2",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            num_key_value_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
        )
        model = qwen2.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_qwen(self):
        from mlx_lm.models import qwen

        args = qwen.ModelArgs(
            model_type="qwen",
        )
        model = qwen.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_plamo(self):
        from mlx_lm.models import plamo

        args = plamo.ModelArgs(
            model_type="plamo",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=8,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
        )
        model = plamo.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_plamo2(self):
        from mlx_lm.models import plamo2

        args = plamo2.ModelArgs(
            model_type="plamo2",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=8,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
        )
        model = plamo2.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_plamo3(self):
        from mlx_lm.models import plamo3

        args = plamo3.ModelArgs(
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
        model = plamo3.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_plamo3_attention_cache_rope_policy(self):
        from mlx_lm.models import plamo3

        class CountingRoPE:
            def __init__(self, rope):
                self.rope = rope
                self.calls = []

            def __call__(self, x, *args, **kwargs):
                self.calls.append((tuple(x.shape), kwargs.get("offset")))
                return self.rope(x, *args, **kwargs)

        args = plamo3.ModelArgs(
            model_type="plamo3",
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            window_size=8,
            sliding_window_pattern=2,
        )

        hidden = mx.random.uniform(shape=(1, 3, args.hidden_size))
        next_hidden = mx.random.uniform(shape=(1, 1, args.hidden_size))

        full_attention = plamo3.layers.Attention(args, layer_idx=1)
        full_rope = CountingRoPE(full_attention.rope)
        full_attention.rope = full_rope
        full_cache = KVCache()
        mx.eval(full_attention(hidden, cache=full_cache))

        full_rope.calls.clear()
        mx.eval(full_attention(next_hidden, cache=full_cache))
        self.assertEqual(
            full_rope.calls,
            [
                ((1, args.num_attention_heads, 1, args.head_dim), 3),
                ((1, args.num_key_value_heads, 1, args.head_dim), 3),
            ],
        )

        sliding_attention = plamo3.layers.Attention(args, layer_idx=0)
        sliding_rope = CountingRoPE(sliding_attention.rope)
        sliding_attention.rope = sliding_rope
        sliding_cache = RotatingKVCache(max_size=args.window_size + 1)
        mx.eval(sliding_attention(hidden, cache=sliding_cache))

        sliding_rope.calls.clear()
        mx.eval(sliding_attention(next_hidden, cache=sliding_cache))
        self.assertEqual(
            sliding_rope.calls,
            [
                ((1, args.num_attention_heads, 1, args.head_dim), 3),
                ((1, args.num_key_value_heads, 1, args.head_dim), 3),
            ],
        )

    def test_plamo3_yarn(self):
        from mlx_lm.models import plamo3

        args = plamo3.ModelArgs(
            hidden_size=128,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=128,
            sliding_window_pattern=2,
            rope_scaling_factor=256.0,
            initial_context_length=4096,
            max_position_embeddings=262144,
        )
        full = plamo3.layers.Attention(args, layer_idx=1)
        local = plamo3.layers.Attention(args, layer_idx=0)

        dims = args.head_dim
        freq = args.rope_theta ** (np.arange(0, dims, 2, dtype=np.float32) / dims)
        low = (
            dims * math.log(4096 / (32 * 2 * math.pi)) / (2 * math.log(args.rope_theta))
        )
        high = dims * math.log(4096 / (2 * math.pi)) / (2 * math.log(args.rope_theta))
        ramp = np.clip(
            (np.arange(dims // 2, dtype=np.float32) - low) / (high - low), 0, 1
        )
        inv_freq = ((1 - ramp) / freq + ramp / (256 * freq)).astype(np.float32)
        np.testing.assert_allclose(1 / np.array(full.rope._freqs), inv_freq, rtol=3e-7)

        x = mx.sin(mx.arange(6 * dims, dtype=mx.float32)).reshape(1, 2, 3, dims)
        x_np = np.array(x)
        rotated = np.concatenate(
            (-x_np[..., dims // 2 :], x_np[..., : dims // 2]), axis=-1
        )
        for offset in (0, 4096):
            phase = np.arange(offset, offset + 3, dtype=np.float32)[:, None] * inv_freq
            phase = np.concatenate((phase, phase), axis=-1)
            expected = (x_np * np.cos(phase) + rotated * np.sin(phase)) * (
                1 + 0.1 * math.log(256)
            )
            np.testing.assert_allclose(
                np.array(full.rope(x, offset=offset)), expected, atol=1e-3, rtol=2e-4
            )
        expected_local = nn.RoPE(dims, traditional=False, base=args.rope_local_theta)
        self.assertTrue(mx.array_equal(local.rope(x), expected_local(x)))

    def test_stablelm(self):
        from mlx_lm.models import stablelm

        args = stablelm.ModelArgs(
            model_type="stablelm",
            vocab_size=10_000,
            hidden_size=1024,
            num_attention_heads=4,
            num_hidden_layers=4,
            num_key_value_heads=2,
            partial_rotary_factor=1.0,
            intermediate_size=2048,
            layer_norm_eps=1e-2,
            rope_theta=10_000,
            use_qkv_bias=False,
        )
        model = stablelm.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

        # StableLM 2
        args = stablelm.ModelArgs(
            model_type="stablelm",
            vocab_size=10000,
            hidden_size=512,
            num_attention_heads=8,
            num_hidden_layers=4,
            num_key_value_heads=2,
            partial_rotary_factor=0.25,
            intermediate_size=1024,
            layer_norm_eps=1e-5,
            rope_theta=10000,
            use_qkv_bias=True,
        )
        model = stablelm.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_starcoder2(self):
        from mlx_lm.models import starcoder2

        args = starcoder2.ModelArgs(
            model_type="starcoder2",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            num_key_value_heads=4,
        )
        model = starcoder2.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_step3p5(self):
        from mlx_lm.models import step3p5

        args = step3p5.ModelArgs(
            model_type="step3p5",
            hidden_size=256,
            num_hidden_layers=4,
            vocab_size=1024,
            num_attention_heads=4,
            num_attention_groups=2,
            head_dim=64,
            intermediate_size=512,
            rms_norm_eps=1e-5,
            rope_theta=[10000.0, 10000.0, 10000.0, 10000.0],
            sliding_window=64,
            layer_types=[
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            partial_rotary_factors=[0.5, 1.0, 1.0, 0.5],
            attention_other_setting={
                "num_attention_heads": 8,
                "num_attention_groups": 2,
            },
            use_head_wise_attn_gate=True,
            moe_num_experts=4,
            moe_top_k=2,
            moe_intermediate_size=256,
            share_expert_dim=256,
            moe_layers_enum="1,2,3",
        )
        model = step3p5.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_step3p5_make_cache_uses_rotating_for_sliding_layers(self):
        from mlx_lm.models import step3p5

        args = step3p5.ModelArgs(
            model_type="step3p5",
            hidden_size=256,
            num_hidden_layers=4,
            vocab_size=1024,
            num_attention_heads=4,
            num_attention_groups=2,
            head_dim=64,
            intermediate_size=512,
            rms_norm_eps=1e-5,
            rope_theta=[10000.0, 10000.0, 10000.0, 10000.0],
            sliding_window=4,
            layer_types=[
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            partial_rotary_factors=[0.5, 1.0, 1.0, 0.5],
            attention_other_setting={
                "num_attention_heads": 8,
                "num_attention_groups": 2,
            },
            use_head_wise_attn_gate=True,
            moe_num_experts=4,
            moe_top_k=2,
            moe_intermediate_size=256,
            share_expert_dim=256,
            moe_layers_enum="1,2,3",
        )
        model = step3p5.Model(args)

        caches = model.make_cache()
        self.assertIsInstance(caches[0], KVCache)
        self.assertIsInstance(caches[1], RotatingKVCache)
        self.assertIsInstance(caches[2], RotatingKVCache)
        self.assertIsInstance(caches[3], KVCache)

        tokens = mx.array([[1, 2, 3, 4, 5, 6, 7]], dtype=mx.int32)
        step = model(tokens[:, :3], cache=caches)
        mx.eval(step)
        for i in range(3, 7):
            step = model(tokens[:, i : i + 1], cache=caches)
            mx.eval(step)

        self.assertEqual(caches[0].size(), 7)
        self.assertEqual(caches[1].size(), args.sliding_window)
        self.assertEqual(caches[2].size(), args.sliding_window)
        self.assertEqual(caches[3].size(), 7)

    def test_step3p5_make_cache_uses_fallback_sliding_pattern(self):
        from mlx_lm.models import step3p5

        args = step3p5.ModelArgs(
            model_type="step3p5",
            hidden_size=256,
            num_hidden_layers=5,
            vocab_size=1024,
            num_attention_heads=4,
            num_attention_groups=2,
            head_dim=64,
            intermediate_size=512,
            rms_norm_eps=1e-5,
            rope_theta=10000.0,
            sliding_window=4,
            partial_rotary_factors=[1.0] * 5,
            use_head_wise_attn_gate=True,
            moe_num_experts=4,
            moe_top_k=2,
            moe_intermediate_size=256,
            share_expert_dim=256,
            moe_layers_enum="1,2,3,4",
        )
        model = step3p5.Model(args)

        caches = model.make_cache()
        self.assertIsInstance(caches[0], RotatingKVCache)
        self.assertIsInstance(caches[1], KVCache)
        self.assertIsInstance(caches[2], RotatingKVCache)
        self.assertIsInstance(caches[3], KVCache)
        self.assertIsInstance(caches[4], RotatingKVCache)

        tokens = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)
        step = model(tokens[:, :2], cache=caches)
        mx.eval(step)
        for i in range(2, 6):
            step = model(tokens[:, i : i + 1], cache=caches)
            mx.eval(step)

        self.assertEqual(caches[0].size(), args.sliding_window)
        self.assertEqual(caches[1].size(), 6)
        self.assertEqual(caches[2].size(), args.sliding_window)
        self.assertEqual(caches[3].size(), 6)
        self.assertEqual(caches[4].size(), args.sliding_window)

    def test_cohere(self):
        from mlx_lm.models import cohere

        args = cohere.ModelArgs(
            model_type="cohere",
        )
        model = cohere.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_dbrx(self):
        from mlx_lm.models import dbrx

        args = dbrx.ModelArgs(
            model_type="dbrx",
            d_model=1024,
            ffn_config={"ffn_hidden_size": 2048, "moe_num_experts": 4, "moe_top_k": 2},
            attn_config={"kv_n_heads": 2, "clip_qkv": True, "rope_theta": 10000},
            n_layers=4,
            n_heads=4,
            vocab_size=10_000,
        )
        model = dbrx.Model(args)
        self.model_test_runner(model, args.model_type, args.vocab_size, args.n_layers)

    def test_minicpm(self):
        from mlx_lm.models import minicpm

        args = minicpm.ModelArgs(
            model_type="minicpm",
            hidden_size=1024,
            dim_model_base=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            rms_norm_eps=1e-4,
            vocab_size=10000,
            num_key_value_heads=2,
            scale_depth=1.0,
            scale_emb=1.0,
        )
        model = minicpm.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_minicpm3(self):
        from mlx_lm.models import minicpm3

        args = minicpm3.ModelArgs(
            model_type="minicpm3",
            hidden_size=64,
            dim_model_base=64,
            num_hidden_layers=2,
            intermediate_size=128,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=100,
            num_key_value_heads=4,
            q_lora_rank=32,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            kv_lora_rank=32,
            scale_depth=1.0,
            scale_emb=1.0,
            max_position_embeddings=64,
            rope_scaling={
                "original_max_position_embeddings": 64,
                "short_factor": [1.0] * 4,
                "long_factor": [1.0] * 4,
            },
        )
        model = minicpm3.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )
        self.left_padding_test_runner(model)

    def test_phixtral(self):
        from mlx_lm.models import phixtral

        args = phixtral.ModelArgs(
            model_type="phixtral",
            num_vocab=100,
            model_dim=64,
            num_heads=4,
            num_layers=2,
            rotary_dim=16,
            num_experts_per_tok=2,
            num_local_experts=4,
        )
        model = phixtral.Model(args)
        self.model_test_runner(model, args.model_type, args.num_vocab, args.num_layers)
        self.left_padding_test_runner(model)

    def test_afm7_left_padding(self):
        from mlx_lm.models import afm7

        args = afm7.ModelArgs(
            model_type="afm7",
            vocab_size=1000,
            hidden_dim=256,
            num_layers=16,
            num_kv_reuse_layers=8,
            num_heads=8,
            num_kv_heads=4,
        )
        model = afm7.Model(args)
        # The KV-reuse layers need the owner layer's offset in a padded batch.
        self.left_padding_test_runner(model)

    def test_mamba(self):
        from mlx_lm.models import mamba

        args = mamba.ModelArgs(
            model_type="mamba",
            vocab_size=10000,
            use_bias=False,
            use_conv_bias=True,
            conv_kernel=4,
            hidden_size=768,
            num_hidden_layers=24,
            state_size=16,
            intermediate_size=1536,
            time_step_rank=48,
        )
        model = mamba.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_falcon_mamba_bcdt_normalization(self):
        from mlx_lm.models import mamba

        args = mamba.ModelArgs(
            model_type="falcon_mamba",
            vocab_size=32,
            use_bias=False,
            use_conv_bias=True,
            conv_kernel=4,
            hidden_size=4,
            num_hidden_layers=1,
            state_size=2,
            intermediate_size=8,
            time_step_rank=2,
        )
        block = mamba.layers.MambaBlock(args)

        x = mx.ones((1, args.intermediate_size))
        A = -mx.ones((args.intermediate_size, args.state_size))

        # Not combined: a parenthesised multi-context `with` needs py3.9
        with mock.patch.object(  # noqa: SIM117
            mx.fast, "rms_norm", wraps=mx.fast.rms_norm
        ) as rms_norm:
            with mock.patch.object(mx, "ones", wraps=mx.ones) as ones:
                y, state = block.ssm_step(x, A)

        mx.eval(y, state)
        self.assertEqual(rms_norm.call_count, 3)
        for call in rms_norm.call_args_list:
            self.assertIsNone(call.kwargs["weight"])
        self.assertEqual(ones.call_count, 0)
        self.assertEqual(y.shape, (1, args.intermediate_size))
        self.assertEqual(state.shape, (1, args.intermediate_size, args.state_size))

    def test_falcon_h1(self):
        from mlx_lm.models import falcon_h1

        args = falcon_h1.ModelArgs(
            model_type="falcon_h1",
            num_hidden_layers=12,
            vocab_size=10000,
        )
        model = falcon_h1.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_falcon_h1_without_cache(self):
        from mlx_lm.models import falcon_h1

        mx.random.seed(0)
        args = falcon_h1.ModelArgs(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            vocab_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            mamba_d_ssm=32,
            mamba_n_heads=2,
            mamba_d_head=16,
            mamba_d_state=8,
        )
        model = falcon_h1.Model(args)
        inputs = mx.array([[0, 1, 2], [2, 1, 0]])
        targets = mx.array([[1, 2, 3], [1, 0, 3]])

        with self.subTest("logits"):
            logits = model(inputs)
            cached_logits = model(inputs, cache=model.make_cache())
            self.assertTrue(mx.allclose(logits, cached_logits, atol=1e-5))

        def loss_fn(model):
            return nn.losses.cross_entropy(model(inputs), targets).mean()

        loss, grads = nn.value_and_grad(model, loss_fn)(model)
        self.assertTrue(mx.isfinite(loss).item())
        for i, layer_grads in enumerate(grads["model"]["layers"]):
            with self.subTest(layer=i):
                grad = layer_grads["feed_forward"]["down_proj"]["weight"]
                self.assertTrue(mx.all(mx.isfinite(grad)).item())
                self.assertGreater(mx.max(mx.abs(grad)).item(), 0)

    def test_gpt2(self):
        from mlx_lm.models import gpt2

        args = gpt2.ModelArgs(
            model_type="gpt2",
            n_ctx=1024,
            n_embd=768,
            n_head=12,
            n_layer=12,
            n_positions=1024,
            layer_norm_epsilon=1e-5,
            vocab_size=50256,
        )
        model = gpt2.Model(args)
        self.model_test_runner(model, args.model_type, args.vocab_size, args.n_layer)

    def test_gpt2_sanitize(self):
        from mlx_lm.models import gpt2

        args = gpt2.ModelArgs(
            model_type="gpt2",
            n_ctx=16,
            n_embd=32,
            n_head=4,
            n_layer=2,
            n_positions=16,
            layer_norm_epsilon=1e-5,
            vocab_size=100,
        )
        model = gpt2.Model(args)
        mlx_weights = dict(tree_flatten(model.parameters()))
        # openai-community/gpt2
        hub = {}
        for k, v in mlx_weights.items():
            if k.endswith(("c_attn.weight", "c_proj.weight", "c_fc.weight")):
                v = v.T
            hub[k.removeprefix("model.")] = v
        for i in range(args.n_layer):
            hub[f"h.{i}.attn.bias"] = mx.zeros((1, 1, 16, 16))
        # distilgpt2
        lm_head_model = {f"transformer.{k}": v for k, v in hub.items()}

        inputs = mx.array([[0, 1, 2]])
        expected = model(inputs)
        for name, weights in (
            ("mlx", mlx_weights),
            ("hub", hub),
            ("lm_head_model", lm_head_model),
        ):
            with self.subTest(layout=name):
                m = gpt2.Model(args)
                m.load_weights(list(m.sanitize(dict(weights)).items()), strict=True)
                self.assertTrue(mx.allclose(m(inputs), expected).item())

    def test_gptj(self):

        from mlx_lm.models import gptj

        args = gptj.ModelArgs(
            model_type="gptj",
            n_embd=4096,
            vocab_size=50400,
            layer_norm_epsilon=1e-5,
            n_positions=2048,
            n_head=16,
            rotary_dim=64,
            n_layer=28,
        )
        model = gptj.Model(args)
        self.model_test_runner(model, args.model_type, args.vocab_size, args.n_layer)

    def test_gpt_neox(self):
        from mlx_lm.models import gpt_neox

        args = gpt_neox.ModelArgs(
            model_type="gpt_neox",
            max_position_embeddings=2048,
            hidden_size=6144,
            num_attention_heads=64,
            num_hidden_layers=44,
            layer_norm_eps=1e-5,
            vocab_size=50432,
            rotary_emb_base=10_000,
            rotary_pct=0.25,
        )
        model = gpt_neox.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_gpt_neox_intermediate_size(self):
        from mlx_lm.models import gpt_neox

        config = {
            "model_type": "gpt_neox",
            "max_position_embeddings": 2048,
            "hidden_size": 64,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "layer_norm_eps": 1e-5,
            "vocab_size": 256,
            "rotary_emb_base": 10_000,
            "rotary_pct": 0.25,
        }
        model = gpt_neox.Model(gpt_neox.ModelArgs.from_dict(config))
        self.assertEqual(model.layers[0].mlp.dense_h_to_4h.weight.shape, (256, 64))

        # sapienzanlp/modello-italia-9b: 2.5 x hidden_size
        config["intermediate_size"] = 160
        model = gpt_neox.Model(gpt_neox.ModelArgs.from_dict(config))
        self.assertEqual(model.layers[0].mlp.dense_h_to_4h.weight.shape, (160, 64))
        self.assertEqual(model.layers[0].mlp.dense_4h_to_h.weight.shape, (64, 160))

    def test_openelm(self):
        from mlx_lm.models import openelm

        args = openelm.ModelArgs(
            model_type="openelm",
            ffn_dim_divisor=256,
            ffn_multipliers=[
                0.5,
                0.73,
                0.97,
                1.2,
                1.43,
                1.67,
                1.9,
                2.13,
                2.37,
                2.6,
                2.83,
                3.07,
                3.3,
                3.53,
                3.77,
                4.0,
            ],
            head_dim=64,
            model_dim=1280,
            normalize_qk_projections=True,
            num_kv_heads=[3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5],
            num_query_heads=[
                12,
                12,
                12,
                12,
                12,
                16,
                16,
                16,
                16,
                16,
                16,
                16,
                20,
                20,
                20,
                20,
            ],
            num_transformer_layers=16,
            vocab_size=32000,
        )

        model = openelm.Model(args)
        self.model_test_runner(
            model,
            args.model_type,
            args.vocab_size,
            len(args.ffn_multipliers),
        )

    def test_internlm2(self):
        from mlx_lm.models import internlm2

        args = internlm2.ModelArgs(
            model_type="internlm2",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=10000,
        )
        model = internlm2.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_llama3_1(self):
        from mlx_lm.models import llama

        args = llama.ModelArgs(
            model_type="llama",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
            max_position_embeddings=128,
            mlp_bias=False,
            num_key_value_heads=2,
            rope_scaling={
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192,
                "rope_type": "llama3",
            },
        )
        model = llama.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_deepseek(self):
        from mlx_lm.models import deepseek

        args = deepseek.ModelArgs(
            model_type="deepseek",
            vocab_size=1024,
            hidden_size=128,
            intermediate_size=256,
            moe_intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=8,
            num_key_value_heads=4,
        )
        model = deepseek.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_deepseek_v2(self):
        from mlx_lm.models import deepseek_v2

        args = deepseek_v2.ModelArgs(
            model_type="deepseek_v2",
            vocab_size=1024,
            hidden_size=128,
            intermediate_size=256,
            moe_intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            kv_lora_rank=4,
            q_lora_rank=4,
            qk_rope_head_dim=32,
            v_head_dim=16,
            qk_nope_head_dim=32,
            rope_scaling={
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 40,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
                "original_max_position_embeddings": 4096,
                "type": "yarn",
            },
        )
        model = deepseek_v2.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_deepseek_v3(self):
        from mlx_lm.models import deepseek_v3

        args = deepseek_v3.ModelArgs(
            model_type="deepseek_v3",
            vocab_size=1024,
            hidden_size=128,
            intermediate_size=256,
            moe_intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            n_routed_experts=4,
            n_group=2,
            topk_group=1,
            num_experts_per_tok=2,
            n_shared_experts=1,
            kv_lora_rank=4,
            q_lora_rank=4,
            qk_rope_head_dim=32,
            v_head_dim=16,
            qk_nope_head_dim=32,
            rope_scaling={
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 40,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
                "original_max_position_embeddings": 4096,
                "type": "yarn",
            },
        )
        model = deepseek_v3.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_deepseek_v41(self):
        from mlx_lm.models import deepseek_v41

        args = deepseek_v41.ModelArgs(
            model_type="deepseek_v41",
            vocab_size=128,
            hidden_size=64,
            num_hidden_layers=6,
            num_attention_heads=4,
            head_dim=32,
            q_lora_rank=32,
            qk_rope_head_dim=8,
            o_groups=2,
            o_lora_rank=16,
            moe_intermediate_size=32,
            n_routed_experts=8,
            num_experts_per_tok=2,
            sliding_window=4,
            compress_ratios=(0, 2, 2, 2, 1, 1),
            kv_source_layer_ids=(1, 4),
            index_source_layer_ids=(1, 2, 4, 5),
            index_n_heads=4,
            index_head_dim=32,
            index_topk=3,
            candidate_source_layer_id=4,
            candidate_topk_blocks=2,
            candidate_block_size=2,
        )
        model = deepseek_v41.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_mistral4(self):
        from mlx_lm.models import mistral4

        args = mistral4.ModelArgs(
            model_type="mistral4",
            vocab_size=1024,
            hidden_size=128,
            intermediate_size=256,
            moe_intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            n_routed_experts=4,
            n_group=2,
            topk_group=1,
            num_experts_per_tok=2,
            n_shared_experts=1,
            routed_scaling_factor=1.0,
            kv_lora_rank=4,
            q_lora_rank=4,
            qk_rope_head_dim=32,
            v_head_dim=16,
            qk_nope_head_dim=32,
            norm_topk_prob=True,
            max_position_embeddings=4096,
            rms_norm_eps=1e-6,
            first_k_dense_replace=0,
            rope_parameters={
                "rope_type": "yarn",
                "factor": 128.0,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
                "beta_fast": 32,
                "beta_slow": 1,
                "original_max_position_embeddings": 4096,
                "rope_theta": 100000.0,
                "llama_4_scaling_beta": 0.1,
            },
        )
        model = mistral4.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

        s = 0.1 * math.log(128.0) + 1.0
        self.assertAlmostEqual(
            model.layers[0].self_attn.scale,
            (args.qk_nope_head_dim + args.qk_rope_head_dim) ** -0.5 * s * s,
        )

        # Real fp8 layout: rank-0 scales, [E, 1, 1] for expert stacks, no "weight_".
        e, mi, h = args.n_routed_experts, args.moe_intermediate_size, args.hidden_size
        fp8 = lambda *s: mx.full(s, 0x38, dtype=mx.uint8)  # 0x38 is 1.0 in e4m3
        scale = lambda v, *s: mx.full(s, v, dtype=mx.bfloat16)
        p = "model.layers.0.mlp"
        out = model.sanitize(
            {
                f"{p}.shared_experts.down_proj.weight": fp8(h, mi),
                f"{p}.shared_experts.down_proj.weight_scale_inv": scale(2.0),
                f"{p}.shared_experts.down_proj.activation_scale": scale(1.0),
                f"{p}.experts.down_proj": fp8(e, h, mi),
                f"{p}.experts.down_proj_scale_inv": scale(4.0, e, 1, 1),
                f"{p}.experts.down_proj_activation_scale": scale(1.0, e, 1, 1),
                f"{p}.experts.gate_up_proj": fp8(e, 2 * mi, h),
                f"{p}.experts.gate_up_proj_scale_inv": scale(8.0, e, 1, 1),
            }
        )
        self.assertFalse([k for k in out if "activation_scale" in k])
        self.assertFalse([k for k, v in out.items() if v.dtype == mx.uint8])
        for name, shape, value in (
            ("shared_experts.down_proj", (h, mi), 2.0),
            ("switch_mlp.down_proj", (e, h, mi), 4.0),
            ("switch_mlp.gate_proj", (e, mi, h), 8.0),
            ("switch_mlp.up_proj", (e, mi, h), 8.0),
        ):
            w = out[f"{p}.{name}.weight"]
            self.assertEqual(w.shape, shape)
            self.assertEqual(w.reshape(-1)[0].item(), value)

    def test_glm_moe_dsa(self):
        from mlx_lm.models import glm_moe_dsa

        args = glm_moe_dsa.ModelArgs(
            model_type="glm_moe_dsa",
            vocab_size=1024,
            hidden_size=128,
            index_head_dim=16,
            index_n_heads=4,
            index_topk=4,
            intermediate_size=256,
            moe_intermediate_size=256,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=4,
            n_shared_experts=1,
            n_routed_experts=4,
            routed_scaling_factor=2.5,
            kv_lora_rank=16,
            q_lora_rank=24,
            qk_rope_head_dim=16,
            v_head_dim=32,
            qk_nope_head_dim=16,
            topk_method="noaux_tc",
            scoring_func="sigmoid",
            norm_topk_prob=True,
            n_group=2,
            topk_group=1,
            num_experts_per_tok=2,
            moe_layer_freq=1,
            first_k_dense_replace=1,
            max_position_embeddings=1024,
            rms_norm_eps=1e-5,
            rope_parameters={"rope_theta": 10000.0},
            attention_bias=False,
            index_topk_pattern="FSFSFS",
        )
        self.assertEqual(
            args.indexer_types,
            ["full", "shared", "full", "shared", "full", "shared"],
        )
        model = glm_moe_dsa.Model(args)

        has_indexer = [l.self_attn.indexer is not None for l in model.model.layers]
        self.assertEqual(has_indexer, [True, False, True, False, True, False])

        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

        prompt = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])
        cache = make_prompt_cache(model)
        logits = model(prompt, cache=cache)
        self.assertEqual(logits.shape, (1, 8, args.vocab_size))
        nxt = mx.argmax(logits[0, -1:, :], keepdims=True)
        logits = model(nxt, cache=cache)
        self.assertEqual(logits.shape, (1, 1, args.vocab_size))
        self.assertTrue(mx.all(mx.isfinite(logits)).item())
        mx.eval([c.state for c in cache])

    def test_ministral3(self):
        from mlx_lm.models import ministral3, mistral3

        h, H, KV, D, I = 64, 4, 2, 32, 128
        text_config = {
            "model_type": "ministral3",
            "hidden_size": h,
            "num_hidden_layers": 2,
            "intermediate_size": I,
            "num_attention_heads": H,
            "num_key_value_heads": KV,
            "head_dim": D,
            "rms_norm_eps": 1e-5,
            "vocab_size": 128,
            "max_position_embeddings": 262144,
            "tie_word_embeddings": False,
            "rope_parameters": {
                "rope_type": "yarn",
                "factor": 64.0,
                "mscale": 1.0,
                "mscale_all_dim": 0.0,
                "beta_fast": 4.0,
                "beta_slow": 1.0,
                "original_max_position_embeddings": 4096,
                "rope_theta": 1000000.0,
                "llama_4_scaling_beta": 0.1,
            },
        }
        args = mistral3.ModelArgs(model_type="mistral3", text_config=text_config)
        model = mistral3.Model(args)
        self.model_test_runner(model, args.model_type, 128, 2)

        # fp8 checkpoint: e4m3 weights with one rank-0 scale per layer. The
        # reference gets the same weights dequantized in fp32.
        fp8_shapes = {
            "self_attn.q_proj": (H * D, h),
            "self_attn.k_proj": (KV * D, h),
            "self_attn.v_proj": (KV * D, h),
            "self_attn.o_proj": (h, H * D),
            "mlp.gate_proj": (I, h),
            "mlp.up_proj": (I, h),
            "mlp.down_proj": (h, I),
        }
        mx.random.seed(0)
        ref = mistral3.Model(args)
        plain = {k: v for k, v in tree_flatten(ref.parameters()) if "_proj" not in k}
        fp8_weights, ref_weights = dict(plain), dict(plain)
        for l in range(2):
            for name, shape in fp8_shapes.items():
                k = f"model.language_model.layers.{l}.{name}"
                s = mx.random.uniform(0.01, 0.05, ()).astype(mx.bfloat16)
                w = mx.to_fp8(mx.random.normal(shape))
                fp8_weights[f"{k}.weight"] = w
                fp8_weights[f"{k}.weight_scale_inv"] = s
                fp8_weights[f"{k}.activation_scale"] = s
                ref_weights[f"{k}.weight"] = mx.from_fp8(w, dtype=mx.float32) * s

        model = mistral3.Model(args)
        model.load_weights(list(model.sanitize(fp8_weights).items()))
        ref.load_weights(list(ref.sanitize(ref_weights).items()))
        # fp8 projections that read the same input are fused, others are not.
        layer = model.layers[0]
        self.assertIsInstance(layer.self_attn.qkv_proj, ministral3.layers.Fp8Linear)
        self.assertEqual(
            layer.self_attn.qkv_proj.output_scale.shape, ((H + 2 * KV) * D,)
        )
        self.assertIsInstance(layer.mlp, ministral3.layers.FusedGLU)
        self.assertIsInstance(layer.mlp.gate_up_proj, ministral3.layers.Fp8Linear)
        self.assertIsInstance(layer.mlp.down_proj, ministral3.layers.Fp8Linear)
        self.assertIsInstance(model.lm_head, nn.Linear)
        self.assertIn("q_proj", ref.layers[0].self_attn)
        self.assertIsInstance(ref.layers[0].mlp, ministral3.layers.MLP)

        # Each rank of a fused projection gets its part of q, k and v, with
        # the matching rows of the per-row scale.
        class FakeGroup:
            def __init__(self, rank):
                self._rank = rank

            def rank(self):
                return self._rank

            def size(self):
                return 2

        h_in = mx.random.normal((1, 3, h))
        split = [H * D, (H + KV) * D]
        full = mx.split(layer.self_attn.qkv_proj(h_in), split, axis=-1)
        shards = [
            mx.split(
                ministral3.model._shard_linear(
                    copy.deepcopy(layer.self_attn.qkv_proj),
                    "all-to-sharded",
                    FakeGroup(r),
                    segments=split,
                )(h_in),
                [s // 2 for s in split],
                axis=-1,
            )
            for r in range(2)
        ]
        for i, f in enumerate(full):
            out = mx.concatenate([s[i] for s in shards], axis=-1)
            self.assertTrue(mx.allclose(out, f, atol=1e-5).item())

        x = mx.random.randint(0, 128, (1, 16))
        expected = ref(x)
        for shard in (False, True):
            if shard:
                # Each sharded fp8 layer keeps its output scale.
                model.shard(mx.distributed.init())
                self.assertIsInstance(
                    model.layers[0].self_attn.o_proj,
                    ministral3.layers.Fp8ShardedToAllLinear,
                )
                # Each rank computes a slice of the vocabulary.
                self.assertIsInstance(model.lm_head, nn.AllToShardedLinear)
                self.assertIsNotNone(model.sharding_group)
            out = model(x)
            # fp32 matmuls on M5 GPUs have ~3e-4 error. A wrong scale gives ~1.
            err = mx.abs(out - expected).max() / mx.abs(expected).max()
            self.assertLess(err.item(), 2e-3)

        # The output scale must not promote bf16 activations to fp32.
        model.set_dtype(mx.bfloat16)
        self.assertEqual(model(x).dtype, mx.bfloat16)

        # An fp8 output layer is an Fp8Linear too.
        model = mistral3.Model(args)
        head = {
            "lm_head.weight": mx.to_fp8(mx.random.normal((128, h))),
            "lm_head.weight_scale_inv": mx.array(0.03, dtype=mx.bfloat16),
        }
        weights = model.sanitize({**fp8_weights, **head})
        model.load_weights(list(weights.items()), strict=True)
        self.assertIsInstance(model.lm_head, ministral3.layers.Fp8Linear)

    def test_gemma2(self):
        from mlx_lm.models import gemma2

        args = gemma2.ModelArgs(
            model_type="gemma2",
            hidden_size=128,
            num_hidden_layers=4,
            intermediate_size=256,
            num_attention_heads=2,
            head_dim=32,
            rms_norm_eps=1e-4,
            vocab_size=1024,
            num_key_value_heads=2,
        )
        model = gemma2.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_gemma3_text(self):
        from mlx_lm.models import gemma3_text

        args = gemma3_text.ModelArgs(
            model_type="gemma3_text",
            hidden_size=128,
            num_hidden_layers=12,
            intermediate_size=256,
            num_attention_heads=4,
            head_dim=32,
            rms_norm_eps=1e-4,
            num_key_value_heads=1,
            sliding_window=1024,
            sliding_window_pattern=6,
        )
        model = gemma3_text.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_gemma3n_kv_shared_layers_ignore_chunking(self):
        # KV-shared layers reuse an earlier layer's cache, which that layer has
        # already advanced by L, so they must not read its offset for RoPE.
        from mlx_lm.models import gemma3n

        args = gemma3n.ModelArgs(
            model_type="gemma3n",
            text_config={
                "model_type": "gemma3n",
                "hidden_size": 32,
                "num_hidden_layers": 4,
                "intermediate_size": 64,
                "num_attention_heads": 2,
                "head_dim": 16,
                "rms_norm_eps": 1e-5,
                "vocab_size": 64,
                "num_key_value_heads": 1,
                "num_kv_shared_layers": 2,
                "vocab_size_per_layer_input": 64,
                "sliding_window": 8,
                "max_position_embeddings": 128,
                "rope_local_base_freq": 1.0,
                "rope_theta": 1000.0,
                "final_logit_softcapping": 1.0,
                "layer_types": [
                    "sliding_attention",
                    "full_attention",
                    "sliding_attention",
                    "full_attention",
                ],
                "activation_sparsity_pattern": [0.0, 0.0, 0.0, 0.0],
                "hidden_size_per_layer_input": 8,
                "altup_num_inputs": 1,
                "altup_coef_clip": 1.0,
                "altup_correct_scale": True,
                "altup_active_idx": 0,
                "laurel_rank": 4,
            },
        )
        model = gemma3n.Model(args)
        mx.eval(model.parameters())

        def last_logits(chunks):
            cache = model.model.language_model.make_cache()
            for chunk in chunks:
                out = model(mx.array([chunk]), cache=cache)
            return out[:, -1]

        whole = last_logits([[1, 2, 3, 4]])
        chunked = last_logits([[1, 2], [3, 4]])
        self.assertTrue(mx.allclose(whole, chunked).item())

    def test_gemma4_text(self):
        from mlx_lm.models import gemma4_text

        args = gemma4_text.ModelArgs(
            model_type="gemma4_text",
            hidden_size=128,
            num_hidden_layers=10,
            intermediate_size=256,
            num_attention_heads=4,
            head_dim=32,
            global_head_dim=64,
            rms_norm_eps=1e-6,
            vocab_size=1000,
            vocab_size_per_layer_input=1000,
            num_key_value_heads=1,
            num_kv_shared_layers=4,
            hidden_size_per_layer_input=32,
            sliding_window=8,
            sliding_window_pattern=5,
            final_logit_softcapping=30.0,
            layer_types=[
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            rope_parameters={
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                },
            },
        )
        model = gemma4_text.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_gemma4_quantized_embedding_preserves_lookup_scale(self):
        from mlx_lm.models import gemma4_text

        args = gemma4_text.ModelArgs(
            model_type="gemma4_text",
            hidden_size=32,
            num_hidden_layers=1,
            intermediate_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_global_key_value_heads=1,
            head_dim=16,
            global_head_dim=16,
            sliding_window=8,
            sliding_window_pattern=1,
            layer_types=["full_attention"],
            hidden_size_per_layer_input=0,
            vocab_size=4,
            num_kv_shared_layers=0,
        )
        model = gemma4_text.model.Gemma4TextModel(args)
        model.embed_tokens.weight = mx.ones((4, 32), dtype=mx.float32)
        model.embed_tokens = model.embed_tokens.to_quantized(group_size=32, bits=8)

        token_ids = mx.array([[0, 1]], dtype=mx.int32)
        lookup = model.embed_tokens(token_ids) * model.embed_scale
        logits = model.embed_tokens.as_linear(mx.ones((1, 1, 32), dtype=mx.float32))
        mx.eval(lookup, logits)

        self.assertTrue(
            mx.allclose(
                lookup,
                mx.ones((1, 2, 32), dtype=mx.float32) * (32.0**0.5),
            )
        )
        self.assertTrue(
            mx.allclose(logits, mx.ones((1, 1, 4), dtype=mx.float32) * 32.0)
        )

    def test_gemma4_kv_shared_layers_omit_kv_projections(self):
        """KV-shared layers must not create k_proj/v_proj/k_norm/v_norm so that
        models saved without redundant weights (e.g. via transformers
        save_pretrained) can be loaded with strict=True."""
        from mlx_lm.models import gemma4_text

        args = gemma4_text.ModelArgs(
            model_type="gemma4_text",
            hidden_size=128,
            num_hidden_layers=10,
            intermediate_size=256,
            num_attention_heads=4,
            head_dim=32,
            global_head_dim=64,
            rms_norm_eps=1e-6,
            vocab_size=1000,
            vocab_size_per_layer_input=1000,
            num_key_value_heads=1,
            num_kv_shared_layers=4,
            hidden_size_per_layer_input=32,
            sliding_window=8,
            sliding_window_pattern=5,
            final_logit_softcapping=30.0,
            layer_types=[
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            rope_parameters={
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                },
            },
        )
        model = gemma4_text.Model(args)

        # Non-shared layers (0-5) should have KV projections
        for i in range(6):
            attn = model.model.layers[i].self_attn
            self.assertTrue(attn.has_kv)
            self.assertTrue(hasattr(attn, "k_proj"))
            self.assertTrue(hasattr(attn, "k_norm"))

        # Shared layers (6-9) should NOT have KV projections
        for i in range(6, 10):
            attn = model.model.layers[i].self_attn
            self.assertFalse(attn.has_kv)
            self.assertFalse(hasattr(attn, "k_proj"))
            self.assertFalse(hasattr(attn, "k_norm"))
            self.assertFalse(hasattr(attn, "v_proj"))

        # Verify the model can load weights that omit shared-layer KV params
        weights = dict(tree_flatten(model.parameters()))
        kv_keys = [
            k for k in weights if "k_proj" in k or "v_proj" in k or "k_norm" in k
        ]
        for k in kv_keys:
            # All KV keys should belong to non-shared layers (0-5)
            layer_idx = int(k.split("layers.")[1].split(".")[0])
            self.assertLess(layer_idx, 6)

    def test_gemma4_input_embeddings_reconstruct_per_layer_inputs(self):
        from mlx_lm.models import gemma4_text

        args = gemma4_text.ModelArgs(
            model_type="gemma4_text",
            hidden_size=32,
            num_hidden_layers=2,
            intermediate_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_global_key_value_heads=1,
            head_dim=16,
            global_head_dim=16,
            sliding_window=8,
            sliding_window_pattern=1,
            layer_types=["full_attention", "full_attention"],
            hidden_size_per_layer_input=8,
            vocab_size=32,
            vocab_size_per_layer_input=32,
            num_kv_shared_layers=0,
        )
        model = gemma4_text.Model(args)
        tokens = mx.array([[1, 2, 3]], dtype=mx.int32)
        embeddings = model.model.embed_tokens(tokens)
        per_layer_inputs = model.model._get_per_layer_inputs(tokens)

        direct = model(tokens)
        from_embeddings = model(None, input_embeddings=embeddings)
        explicit = model(
            None,
            input_embeddings=embeddings,
            per_layer_inputs=per_layer_inputs,
        )
        mx.eval(direct, from_embeddings, explicit)

        self.assertTrue(
            mx.allclose(direct.astype(mx.float32), from_embeddings.astype(mx.float32))
        )
        self.assertTrue(
            mx.allclose(direct.astype(mx.float32), explicit.astype(mx.float32))
        )

    def test_gpt_bigcode(self):
        from mlx_lm.models import gpt_bigcode

        args = gpt_bigcode.ModelArgs(
            model_type="gpt_bigcode",
            n_embd=128,
            n_layer=128,
            n_inner=256,
            n_head=4,
            n_positions=1000,
            layer_norm_epsilon=1e-5,
            vocab_size=1024,
        )
        model = gpt_bigcode.Model(args)
        self.model_test_runner(model, args.model_type, args.vocab_size, args.n_layer)

    def test_nemotron(self):
        from mlx_lm.models import nemotron

        args = nemotron.ModelArgs(
            model_type="nemotron",
            hidden_size=128,
            hidden_act="gelu",
            num_hidden_layers=4,
            intermediate_size=256,
            num_attention_heads=4,
            norm_eps=1e-5,
            vocab_size=1024,
            num_key_value_heads=2,
        )
        model = nemotron.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_nemotron_h_layer_count_from_block_types(self):
        from mlx_lm.models import nemotron_h

        # transformers derives the layer count from layers_block_type and omits
        # num_hidden_layers, so recent checkpoints do not carry the key.
        config = {
            "model_type": "nemotron_h",
            "vocab_size": 1000,
            "hidden_size": 128,
            "intermediate_size": 128,
            "max_position_embeddings": 1000,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "attention_bias": False,
            "mamba_num_heads": 8,
            "mamba_head_dim": 64,
            "mamba_proj_bias": False,
            "ssm_state_size": 128,
            "conv_kernel": 3,
            "n_groups": 4,
            "mlp_bias": False,
            "layer_norm_epsilon": 1e-4,
            "use_bias": True,
            "use_conv_bias": True,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 64,
            "n_shared_experts": 1,
            "moe_shared_expert_intermediate_size": 64,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.0,
            "layers_block_type": ["full_attention", "linear_attention", "mlp", "moe"],
        }
        expected = ["*", "M", "-", "E"]

        args = nemotron_h.ModelArgs.from_dict(config)
        self.assertEqual(args.num_hidden_layers, 4)
        self.assertEqual(args.hybrid_override_pattern, expected)

        # The legacy spellings describe the same stack.
        legacy = dict(config, layers_block_type=["attention", "conv", "mlp", "moe"])
        self.assertEqual(
            nemotron_h.ModelArgs.from_dict(legacy).hybrid_override_pattern, expected
        )
        legacy["layers_block_type"] = ["attention", "mamba", "mlp", "moe"]
        self.assertEqual(
            nemotron_h.ModelArgs.from_dict(legacy).hybrid_override_pattern, expected
        )

        # An unmappable block type is reported instead of raising a KeyError.
        unknown = dict(config, layers_block_type=["sliding_attention"] * 4)
        with self.assertRaises(ValueError) as raised:
            nemotron_h.ModelArgs.from_dict(unknown)
        self.assertIn("sliding_attention", str(raised.exception))

    def test_phi3small(self):
        from mlx_lm.models import phi3small

        args = phi3small.ModelArgs(
            model_type="phi3small",
            hidden_size=128,
            dense_attention_every_n_layers=2,
            ff_intermediate_size=256,
            gegelu_limit=1.0,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            layer_norm_epsilon=1e-4,
            vocab_size=100352,
        )
        model = phi3small.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

        # The dummy tokens are masked in the vocab axis
        out = model(mx.array([[1, 2, 3]]))
        dummy = out[..., model._dummy_tokenizer_ids]
        self.assertTrue(mx.all(dummy == -float("inf")).item())

    def test_phimoe(self):
        from mlx_lm.models import phimoe

        # Near ties share the weight, other picks get 1.
        gates = mx.array([[3.0, 1.0, 0.0, -1.0], [3.0, 2.99, 0.0, -1.0]])
        inds, scores = phimoe.layers.sparsemixer(gates, top_k=2, jitter_eps=0.01)
        self.assertEqual(inds.tolist(), [[0, 1], [0, 1]])
        self.assertTrue(mx.allclose(scores, mx.array([[1.0, 1.0], [0.5025, 1.0]])))
        loss = lambda g: phimoe.layers.sparsemixer(g, top_k=2, jitter_eps=0.01)[1].sum()
        mx.eval(mx.grad(loss)(gates))

        args = phimoe.ModelArgs(
            model_type="phimoe",
            vocab_size=320,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=4,
            rope_scaling={
                "long_factor": [1.0] * 16,
                "long_mscale": 1.243163121016122,
                "original_max_position_embeddings": 4096,
                "short_factor": [1.0] * 16,
                "short_mscale": 1.243163121016122,
                "type": "longrope",
            },
        )
        model = phimoe.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

        args.rope_scaling = None
        model = phimoe.Model(args)
        self.assertIsInstance(model.layers[0].self_attn.rope, nn.RoPE)

        # Phi-tiny-MoE has narrower heads.
        args.head_dim = 16
        model = phimoe.Model(args)
        self.assertEqual(model.layers[0].self_attn.q_proj.weight.shape, (64, 128))
        self.assertEqual(model(mx.array([[0, 1]])).shape, (1, 2, args.vocab_size))

    def test_recurrent_gemma(self):
        from mlx_lm.models import recurrent_gemma

        args = recurrent_gemma.ModelArgs(
            model_type="recurrent_gemma",
            hidden_size=128,
            attention_bias=False,
            conv1d_width=3,
            intermediate_size=256,
            logits_soft_cap=1.0,
            num_attention_heads=4,
            num_hidden_layers=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-4,
            rope_theta=1000,
            attention_window_size=1024,
            vocab_size=1000,
            block_types=["recurrent", "recurrent", "attention"],
        )
        model = recurrent_gemma.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_hunyuan(self):
        from mlx_lm.models import hunyuan

        args = hunyuan.ModelArgs(
            model_type="hunyuan",
            hidden_size=128,
            attention_bias=False,
            intermediate_size=256,
            num_attention_heads=4,
            num_hidden_layers=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-4,
            rope_theta=1000,
            vocab_size=1000,
            moe_topk=2,
            num_experts=2,
            num_shared_expert=1,
            use_mixed_mlp_moe=True,
            use_qk_norm=True,
            rope_scaling={
                "alpha": 1000.0,
                "factor": 1.0,
                "type": "dynamic",
            },
            use_cla=True,
            cla_share_factor=2,
        )
        model = hunyuan.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_hunyuan_v1_dense(self):
        from mlx_lm.models import hunyuan_v1_dense

        args = hunyuan_v1_dense.ModelArgs(
            model_type="hunyuan_v1_dense",
            hidden_size=128,
            attention_bias=False,
            intermediate_size=256,
            num_attention_heads=4,
            num_hidden_layers=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-4,
            rope_theta=1000,
            vocab_size=1000,
            use_qk_norm=True,
            rope_scaling={
                "alpha": 1000.0,
                "factor": 1.0,
                "type": "dynamic",
                "beta_fast": 32,
                "beta_slow": 1,
                "mscale": 1.0,
                "mscale_all_dim": 0.0,
                "original_max_position_embeddings": 8192,
            },
            max_position_embeddings=32768,
        )
        model = hunyuan_v1_dense.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_olmo2(self):
        from mlx_lm.models import olmo2

        args = olmo2.ModelArgs(
            model_type="olmo2",
            hidden_size=128,
            attention_bias=False,
            intermediate_size=256,
            num_attention_heads=4,
            num_hidden_layers=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-4,
            rope_theta=1000,
            vocab_size=1000,
        )
        model = olmo2.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_olmo_hybrid(self):
        from mlx_lm.models import olmo_hybrid

        args = olmo_hybrid.ModelArgs(
            model_type="olmo_hybrid",
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-4,
            vocab_size=1000,
            max_position_embeddings=128,
            linear_num_key_heads=1,
            linear_num_value_heads=2,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=3,
            linear_allow_neg_eigval=False,
            tie_word_embeddings=False,
            attention_bias=False,
            rope_theta=1000,
            layer_types=[
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
        )
        model = olmo_hybrid.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_olmo_hybrid_sanitize(self):
        from mlx_lm.models import olmo_hybrid

        args = olmo_hybrid.ModelArgs(
            model_type="olmo_hybrid",
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=100,
            max_position_embeddings=128,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=12,
            linear_value_head_dim=24,
            linear_conv_kernel_dim=4,
            linear_allow_neg_eigval=True,
            tie_word_embeddings=False,
            attention_bias=False,
            layer_types=["linear_attention", "full_attention"],
        )
        model = olmo_hybrid.Model(args)
        mlx_weights = dict(tree_flatten(model.parameters()))
        # allenai/Olmo-Hybrid-7B
        hub = {}
        for k, v in mlx_weights.items():
            if "conv1d.weight" in k:
                v = v.moveaxis(1, 2)
            hub[k] = v
        # transformers 5: renamed norms, q/k/v conv split into equal thirds.
        saved = {}
        for k, v in hub.items():
            k = k.replace(".input_layernorm.", ".attention_layer_norm.")
            k = k.replace(".post_attention_layernorm.", ".feedforward_layer_norm.")
            saved[k] = v
        prefix = "model.layers.0.linear_attn"
        convs = [f"{prefix}.{p}_conv1d.weight" for p in ("q", "k", "v")]
        fused = mx.concatenate([saved[n] for n in convs], axis=0)
        for n, part in zip(convs, mx.split(fused, 3, axis=0)):
            saved[n] = part
        self.assertEqual(saved[convs[0]].shape, (32, 1, 4))

        inputs = mx.array([[0, 1, 2, 3]])
        expected = model(inputs)
        for name, weights in (("mlx", mlx_weights), ("hub", hub), ("saved", saved)):
            with self.subTest(layout=name):
                m = olmo_hybrid.Model(args)
                m.load_weights(list(m.sanitize(dict(weights)).items()), strict=True)
                self.assertTrue(mx.allclose(m(inputs), expected).item())

    def test_exaone(self):
        from mlx_lm.models import exaone

        args = exaone.ModelArgs(
            model_type="exaone",
            hidden_size=128,
            num_layers=4,
            intermediate_size=256,
            num_attention_heads=8,
            num_key_value_heads=2,
            vocab_size=1000,
            layer_norm_epsilon=1e-4,
            rope_theta=10000,
        )
        model = exaone.Model(args)
        self.model_test_runner(model, args.model_type, args.vocab_size, args.num_layers)

    def test_cohere2(self):
        from mlx_lm.models import cohere2

        args = cohere2.ModelArgs(
            model_type="cohere2",
            hidden_size=4096,
            head_dim=128,
            num_hidden_layers=40,
            sliding_window=4096,
            sliding_window_pattern=4,
        )
        model = cohere2.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_internlm3(self):
        from mlx_lm.models import internlm3

        args = internlm3.ModelArgs(
            model_type="internlm3",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
        )
        model = internlm3.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_iquestloopcoder(self):
        from mlx_lm.models import iquestloopcoder

        args = iquestloopcoder.ModelArgs(
            model_type="iquestloopcoder",
            hidden_size=256,
            num_hidden_layers=2,
            intermediate_size=512,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            head_dim=32,
            vocab_size=1000,
            rope_theta=500000.0,
            tie_word_embeddings=False,
            loop_num=2,
            loop_window_size=32,
        )
        model = iquestloopcoder.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_nanbeige(self):
        from mlx_lm.models import nanbeige

        args = nanbeige.ModelArgs(
            model_type="nanbeige",
            hidden_size=256,
            num_hidden_layers=2,
            intermediate_size=512,
            num_attention_heads=8,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            head_dim=32,
            vocab_size=1000,
            rope_theta=70000000.0,
            tie_word_embeddings=False,
            num_loops=2,
        )
        model = nanbeige.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def test_smollm3(self):
        from mlx_lm.models import smollm3

        args = smollm3.ModelArgs(
            model_type="smollm3",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=10_000,
        )
        model = smollm3.Model(args)
        self.model_test_runner(
            model, "smollm3", args.vocab_size, args.num_hidden_layers
        )

    def test_gpt_oss(self):
        from mlx_lm.models import gpt_oss

        args = gpt_oss.ModelArgs(
            model_type="gpt_oss",
            hidden_size=1024,
            num_hidden_layers=4,
            intermediate_size=2048,
            num_attention_heads=8,
            num_key_value_heads=2,
            num_local_experts=16,
            num_experts_per_tok=2,
            sliding_window=128,
            rope_theta=10000,
            vocab_size=10_000,
            layer_types=[
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention",
            ],
        )
        model = gpt_oss.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

    def _flint_config(self):
        return {
            "model_type": "flint",
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "mlp_only_layers": [0],
            "layer_types": [
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            "sliding_window": 4,
            "rms_norm_eps": 1e-6,
            "vocab_size": 100,
        }

    def test_flint(self):
        from mlx_lm.models import flint

        args = flint.ModelArgs.from_dict(self._flint_config())
        model = flint.Model(args)
        # Inference mode uses the routing kernel, training mode the ops path.
        for training in [False, True]:
            model.train(training)
            self.model_test_runner(
                model, args.model_type, args.vocab_size, args.num_hidden_layers
            )
        model.eval()
        self.left_padding_test_runner(model)

    def test_flint_sanitize(self):
        from mlx_lm.models import flint

        args = flint.ModelArgs.from_dict(self._flint_config())
        model = flint.Model(args)
        model.eval()
        inputs = mx.array([[0, 1, 2, 3, 4, 5]])

        # The HF checkpoint stores one tensor per expert.
        weights = {}
        for k, v in tree_flatten(model.parameters()):
            if ".switch_mlp." in k:
                base, proj = k.split(".switch_mlp.")
                for e in range(args.num_experts):
                    weights[f"{base}.experts.{e}.{proj}"] = v[e]
            else:
                weights[k] = v
        loaded = flint.Model(args)
        loaded.load_weights(list(loaded.sanitize(weights).items()), strict=True)
        loaded.eval()
        self.assertTrue(mx.allclose(loaded(inputs), model(inputs)))

    def test_flint_int4_layout(self):
        import json
        import tempfile
        from pathlib import Path

        from mlx_lm.models import flint
        from mlx_lm.utils import load_model

        config = self._flint_config()
        model = flint.Model(flint.ModelArgs.from_dict(config))
        model.eval()

        # RecursiveSI/flint-int4 stores the packed weights as uint8, and its
        # config gives only the 4 bits of most layers, not the 8-bit embeddings.
        def predicate(path, module):
            if not hasattr(module, "to_quantized") or path.endswith("mlp.gate"):
                return False
            if path == "model.embed_tokens":
                return {"group_size": 64, "bits": 8}
            return {"group_size": 64, "bits": 4}

        nn.quantize(model, class_predicate=predicate)
        inputs = mx.array([[0, 1, 2, 3, 4, 5]])
        expected = model(inputs)
        weights = {}
        for k, v in tree_flatten(model.parameters()):
            if v.dtype == mx.uint32:
                v = v.view(mx.uint8)
            weights[k] = v
        config["quantization"] = {"group_size": 64, "bits": 4}
        with tempfile.TemporaryDirectory() as d:
            mx.save_safetensors(str(Path(d) / "model.safetensors"), weights)
            (Path(d) / "config.json").write_text(json.dumps(config))
            loaded, _ = load_model(Path(d))
        self.assertEqual(loaded.model.embed_tokens.bits, 8)
        self.assertIsInstance(loaded.model.layers[1].mlp.gate, nn.Linear)
        self.assertTrue(mx.allclose(loaded(inputs), expected))

    def test_granitemoehybrid_rope_parameters(self):
        # Regression test: some checkpoints (e.g. Granite 4.0 Hybrid) only
        # provide rope_theta nested under rope_parameters, with no flat
        # rope_theta field, and ship a redundant lm_head.weight even though
        # tie_word_embeddings is True.
        from mlx_lm.models import granitemoehybrid

        config = {
            "model_type": "granitemoehybrid",
            "vocab_size": 1000,
            "hidden_size": 128,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "max_position_embeddings": 1000,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "attention_bias": False,
            "embedding_multiplier": 1.0,
            "attention_multiplier": 1.0,
            "logits_scaling": 1.0,
            "residual_multiplier": 1.0,
            "mamba_n_heads": 8,
            "mamba_d_head": 16,
            "mamba_proj_bias": False,
            "mamba_d_state": 128,
            "mamba_d_conv": 4,
            "mamba_n_groups": 1,
            "mamba_conv_bias": False,
            "layer_types": ["mamba", "attention", "mamba", "attention"],
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": True,
            "rope_parameters": {"rope_theta": 1000.0, "rope_type": "default"},
        }
        args = granitemoehybrid.ModelArgs.from_dict(config)
        self.assertEqual(args.rope_theta, 1000.0)

        model = granitemoehybrid.Model(args)
        self.model_test_runner(
            model, args.model_type, config["vocab_size"], config["num_hidden_layers"]
        )

        weights = dict(tree_flatten(model.parameters()))
        weights["lm_head.weight"] = mx.zeros(
            (config["vocab_size"], config["hidden_size"])
        )
        sanitized = model.sanitize(weights)
        self.assertNotIn("lm_head.weight", sanitized)

    def test_granitemoehybrid_padded_batch(self):
        from mlx_lm.generate import BatchGenerator, generate_step
        from mlx_lm.models import granitemoehybrid

        # Regression for #1908: the SSM update must use cache.lengths.
        mx.random.seed(0)
        args = granitemoehybrid.ModelArgs(
            model_type="granitemoehybrid",
            vocab_size=100,
            hidden_size=64,
            intermediate_size=128,
            shared_intermediate_size=128,
            num_hidden_layers=2,
            layer_types=["mamba", "attention"],
            max_position_embeddings=512,
            num_attention_heads=4,
            num_key_value_heads=2,
            attention_bias=False,
            embedding_multiplier=1.0,
            attention_multiplier=0.25,
            logits_scaling=1.0,
            residual_multiplier=1.0,
            rms_norm_eps=1e-5,
            position_embedding_type="nope",
            mamba_n_heads=4,
            mamba_d_head=32,
            mamba_d_state=32,
            mamba_d_conv=4,
            mamba_n_groups=1,
            mamba_proj_bias=False,
            mamba_conv_bias=True,
        )
        model = granitemoehybrid.Model(args)
        # Random init hides the SSM path; strengthen it so the bug shows.
        mamba = model.layers[0].mamba
        mamba.A_log = mx.full(mamba.A_log.shape, -4.0)
        mamba.conv1d.weight = mamba.conv1d.weight * 30

        _, alone = next(generate_step(mx.array([7, 8, 9]), model, max_tokens=1))

        gen = BatchGenerator(model, max_tokens=1)
        uids = gen.insert([list(range(1, 13)), [7, 8, 9]])
        got = {}
        while len(got) < 2:
            for r in gen.next_generated():
                got[r.uid] = r.logprobs
        gen.close()

        err = mx.abs(got[uids[1]] - alone).max().item()
        self.assertLess(err, 1e-5)

    def test_laguna_sanitize(self):
        from mlx_lm.models import laguna

        args = laguna.ModelArgs(
            model_type="laguna",
            vocab_size=100,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            sliding_window=4,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            layer_types=["full_attention", "sliding_attention"],
            mlp_layer_types=["dense", "sparse"],
        )
        model = laguna.Model(args)
        reference = dict(tree_flatten(model.parameters()))

        def check(weights):
            m = laguna.Model(args)
            m.load_weights(list(m.sanitize(weights).items()), strict=True)
            out = m(mx.array([[0, 1, 2]]))
            self.assertEqual(out.shape, (1, 3, args.vocab_size))

        # Native layout loads unchanged.
        check(dict(reference))

        # Public repacks (e.g. mlx-community/Laguna-XS-2.1-bf16) wrap every
        # tensor in a VLM-style `language_model.` prefix.
        check({f"language_model.{k}": v for k, v in reference.items()})

        # The original poolside layout (e.g. poolside/Laguna-S-2.1-bf16):
        # bare router matrix, correction bias under `experts.`, and
        # individually stored experts.
        original = {}
        for k, v in reference.items():
            if k.endswith(".mlp.gate.proj.weight"):
                original[k.replace(".gate.proj.weight", ".gate.weight")] = v
            elif k.endswith(".mlp.gate.e_score_correction_bias"):
                original[k.replace(".gate.", ".experts.")] = v
            elif ".mlp.switch_mlp." in k:
                base, proj_suffix = k.split(".switch_mlp.")
                proj, suffix = proj_suffix.rsplit(".", 1)
                for e in range(args.num_experts):
                    original[f"{base}.experts.{e}.{proj}.{suffix}"] = v[e]
            else:
                original[k] = v
        check(original)

    def test_laguna_per_element_gating(self):
        from mlx_lm.models import laguna

        config = {
            "model_type": "laguna",
            "vocab_size": 100,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
        }
        per_head = laguna.Model(laguna.ModelArgs(**config))
        per_element = laguna.Model(laguna.ModelArgs(**config, gating="per-element"))
        self.assertEqual(
            per_element.layers[0].self_attn.g_proj.weight.shape, (4 * 8, 32)
        )
        # A head's gate repeated over its channels gates it as a whole.
        weights = dict(tree_flatten(per_head.parameters()))
        key = "model.layers.0.self_attn.g_proj.weight"
        weights[key] = mx.repeat(weights[key], 8, axis=0)
        per_element.load_weights(list(weights.items()), strict=True)
        inputs = mx.array([[0, 1, 2]])
        self.assertTrue(
            mx.allclose(per_element(inputs), per_head(inputs), atol=1e-5).item()
        )

    def test_mimo_v2_flash_attention_value_scale(self):
        from mlx_lm.models import mimo_v2_flash

        config = {
            "model_type": "mimo_v2_flash",
            "num_experts_per_tok": 2,
            "hybrid_layer_pattern": [0, 1],
            "moe_layer_freq": [0, 0],
            "add_swa_attention_sink_bias": True,
            "add_full_attention_sink_bias": False,
            "sliding_window_size": 4,
            "vocab_size": 32,
            "hidden_size": 32,
            "intermediate_size": 64,
            "moe_intermediate_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "n_shared_experts": None,
            "n_routed_experts": 4,
            "routed_scaling_factor": None,
            "topk_method": "noaux_tc",
            "scoring_func": "sigmoid",
            "norm_topk_prob": True,
            "n_group": 1,
            "topk_group": 1,
            "max_position_embeddings": 128,
            "layernorm_epsilon": 1e-5,
            "rope_theta": 1000.0,
            "swa_rope_theta": 1000.0,
            "swa_num_attention_heads": 4,
            "swa_num_key_value_heads": 2,
            "head_dim": 16,
            "v_head_dim": 8,
            "swa_head_dim": 16,
            "swa_v_head_dim": 8,
            "partial_rotary_factor": 0.5,
        }
        value_scale = 0.5
        model = mimo_v2_flash.Model(mimo_v2_flash.ModelArgs.from_dict(config))
        scaled = mimo_v2_flash.Model(
            mimo_v2_flash.ModelArgs.from_dict(
                {**config, "attention_value_scale": value_scale}
            )
        )

        # A scale on the values is equal to the same scale on v_proj.
        weights = tree_flatten(scaled.parameters())
        model.load_weights(
            [
                (k, v * value_scale if k.endswith("v_proj.weight") else v)
                for k, v in weights
            ]
        )
        inputs = mx.array([[0, 1, 2, 3, 4, 5]])
        self.assertTrue(mx.allclose(model(inputs), scaled(inputs)))

    def test_apertus1p5(self):
        from mlx_lm.models import apertus, apertus1p5

        self.assertEqual(model_package({"model_type": "apertus1p5_text"}), "apertus")

        rope_parameters = {
            "rope_type": "llama3",
            "rope_theta": 4000000,
            "factor": 32.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 64,
        }
        text_config = {
            "model_type": "apertus1p5_text",
            "hidden_size": 128,
            "num_hidden_layers": 4,
            "intermediate_size": 256,
            "num_attention_heads": 8,
            "rms_norm_eps": 1e-5,
            "vocab_size": 1000,
            "output_vocab_size": 600,
            "num_key_value_heads": 4,
            "max_position_embeddings": 2048,
            "rope_parameters": rope_parameters,
        }
        args = apertus1p5.ModelArgs.from_dict(
            {
                "model_type": "apertus1p5",
                "text_config": text_config,
                "tie_word_embeddings": True,
            }
        )
        self.assertTrue(args.text.tie_word_embeddings)

        args = apertus1p5.ModelArgs.from_dict(
            {"model_type": "apertus1p5", "text_config": text_config}
        )
        self.assertEqual(args.text.rope_theta, 4000000)
        self.assertEqual(args.text.rope_scaling, rope_parameters)
        self.assertFalse(args.text.tie_word_embeddings)

        model = apertus1p5.Model(args)
        # Image and audio codes can be read but only text tokens are generated.
        self.assertEqual(model.model.language_model.embed_tokens.weight.shape[0], 1000)
        self.model_test_runner(model, "apertus1p5", 600, 4)
        logits = model(mx.array([[0, 999]]))
        self.assertEqual(logits.shape, (1, 2, 600))

        # The checkpoint's image and audio tokenizers are dropped, and the
        # rest loads into the model as it is.
        weights = dict(tree_flatten(model.parameters()))
        checkpoint = {
            **weights,
            "model.vision_tokenizer.quant_conv.weight": mx.zeros((4, 4)),
            "model.audio_tokenizer.head.linear.weight": mx.zeros((4, 4)),
        }
        for k in weights:
            if k.endswith(("alpha_p", "alpha_n")):
                checkpoint[k] = weights[k].reshape(1)
        sanitized = model.sanitize(checkpoint)
        self.assertEqual(set(sanitized), set(weights))
        model.load_weights(list(sanitized.items()))

        # The same text model, with Apertus 1.0's flat rope settings.
        flat = dict(text_config, model_type="apertus")
        flat.pop("rope_parameters")
        flat["rope_theta"] = 4000000
        flat["rope_scaling"] = rope_parameters
        text = apertus.Model(apertus.ModelArgs.from_dict(flat))
        text.load_weights(
            [
                (k.replace("model.language_model.", "model."), v)
                for k, v in tree_flatten(model.parameters())
            ]
        )
        inputs = mx.array([[0, 1, 2, 999]])
        self.assertTrue(mx.allclose(text(inputs), model(inputs)))

    def test_apertus_tied_output_vocab(self):
        from mlx_lm.models import apertus

        args = apertus.ModelArgs.from_dict(
            {
                "model_type": "apertus",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "intermediate_size": 128,
                "mlp_bias": False,
                "num_attention_heads": 4,
                "attention_bias": False,
                "rms_norm_eps": 1e-5,
                "vocab_size": 100,
                "output_vocab_size": 60,
                "num_key_value_heads": 2,
                "max_position_embeddings": 128,
                "rope_theta": 10000,
                "post_norm": False,
                "qk_norm": True,
                "tie_word_embeddings": True,
            }
        )
        model = apertus.Model(args)
        inputs = mx.array([[0, 99]])
        logits = model(inputs)
        self.assertEqual(logits.shape, (1, 2, 60))
        full = model.model.embed_tokens.as_linear(model.model(inputs))
        self.assertTrue(mx.allclose(logits, full[..., :60]))

    def test_all_models(self):
        test_configs = [
            {
                "model_type": "afm7",
                "vocab_size": 1000,
                "hidden_dim": 256,
                "num_layers": 16,
                "num_hidden_layers": 16,
                "num_kv_reuse_layers": 8,
                "num_heads": 8,
                "num_kv_heads": 4,
            },
            {
                "model_type": "apertus",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 256,
                "mlp_bias": True,
                "num_attention_heads": 8,
                "attention_bias": False,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "num_key_value_heads": 4,
                "max_position_embeddings": 1000,
                "rope_theta": 1000,
                "post_norm": True,
                "qk_norm": True,
                "tie_word_embeddings": False,
            },
            {
                "model_type": "baichuan_m1",
                "vocab_size": 1000,
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "rope_theta": 1000,
                "sliding_window": 128,
                "sliding_window_layers": [0, 2],
                "conv_window": 2,
                "rms_norm_eps": 1e-5,
            },
            {
                "model_type": "bailing_moe",
                "hidden_size": 64,
                "intermediate_size": 128,
                "max_position_embeddings": 1000,
                "moe_intermediate_size": 128,
                "num_experts": 4,
                "num_shared_experts": 1,
                "norm_topk_prob": True,
                "num_attention_heads": 4,
                "num_experts_per_tok": 2,
                "num_hidden_layers": 4,
                "num_key_value_heads": 2,
                "rms_norm_eps": 1e-5,
                "rope_theta": 1000,
                "vocab_size": 1000,
                "first_k_dense_replace": 2,
            },
            {
                "model_type": "dots1",
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "max_position_embeddings": None,
                "num_key_value_heads": 2,
                "first_k_dense_replace": 1,
                "moe_intermediate_size": 64,
                "n_routed_experts": 4,
                "n_shared_experts": 1,
                "norm_topk_prob": True,
                "num_experts_per_tok": 1,
                "rope_theta": 1000,
                "routed_scaling_factor": 1.0,
            },
            {
                "hidden_size": 128,
                "intermediate_size": 128,
                "model_type": "ernie4_5",
                "max_position_embeddings": 1000,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": None,
                "num_hidden_layers": 4,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "rope_theta": 10000,
                "use_bias": False,
                "tie_word_embeddings": True,
            },
            {
                "hidden_size": 128,
                "intermediate_size": 128,
                "model_type": "ernie4_5_moe",
                "max_position_embeddings": 1000,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_hidden_layers": 4,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "rope_theta": 1000,
                "use_bias": False,
                "tie_word_embeddings": False,
                "moe_num_experts": 4,
            },
            {
                "model_type": "exaone4",
                "hidden_size": 128,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "vocab_size": 1000,
                "rms_norm_eps": 1e-5,
                "num_hidden_layers": 4,
                "max_position_embeddings": 1000,
                "rope_theta": 10000,
                "layer_norm_epsilon": 1e-5,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "tie_word_embeddings": False,
                "rope_scaling": None,
                "sliding_window": 8,
                "sliding_window_pattern": "LLGL",
            },
            {
                "model_type": "gemma4",
                "num_hidden_layers": 10,
                "vocab_size": 1000,
                "text_config": {
                    "model_type": "gemma4_text",
                    "hidden_size": 128,
                    "num_hidden_layers": 10,
                    "intermediate_size": 128,
                    "num_attention_heads": 4,
                    "head_dim": 32,
                    "global_head_dim": 64,
                    "rms_norm_eps": 1e-6,
                    "vocab_size": 1000,
                    "vocab_size_per_layer_input": 1000,
                    "num_key_value_heads": 1,
                    "num_kv_shared_layers": 4,
                    "hidden_size_per_layer_input": 32,
                    "sliding_window": 8,
                    "sliding_window_pattern": 5,
                    "final_logit_softcapping": 30.0,
                    "layer_types": [
                        "sliding_attention",
                        "sliding_attention",
                        "sliding_attention",
                        "sliding_attention",
                        "full_attention",
                        "sliding_attention",
                        "sliding_attention",
                        "sliding_attention",
                        "sliding_attention",
                        "full_attention",
                    ],
                    "rope_parameters": {
                        "full_attention": {
                            "partial_rotary_factor": 0.25,
                            "rope_theta": 1000000.0,
                        },
                        "sliding_attention": {
                            "rope_theta": 10000.0,
                        },
                    },
                },
            },
            {
                "model_type": "gemma3n",
                "num_hidden_layers": 4,
                "vocab_size": 1000,
                "text_config": {
                    "model_type": "gemma3n",
                    "hidden_size": 128,
                    "num_hidden_layers": 4,
                    "intermediate_size": 128,
                    "num_attention_heads": 4,
                    "head_dim": 32,
                    "rms_norm_eps": 1e-5,
                    "vocab_size": 1000,
                    "num_key_value_heads": 2,
                    "num_kv_shared_layers": 2,
                    "vocab_size_per_layer_input": 1000,
                    "sliding_window": 8,
                    "max_position_embeddings": 1000,
                    "rope_local_base_freq": 1.0,
                    "rope_theta": 1000.0,
                    "final_logit_softcapping": 1.0,
                    "layer_types": [
                        "sliding_attention",
                        "full_attention",
                        "sliding_attention",
                        "full_attention",
                    ],
                    "activation_sparsity_pattern": [0.5, 0.5, 0.5, 0.5],
                    "hidden_size_per_layer_input": 256,
                    "altup_num_inputs": 4,
                    "altup_coef_clip": 1.0,
                    "altup_correct_scale": True,
                    "altup_active_idx": 0,
                    "laurel_rank": 8,
                },
            },
            {
                "model_type": "glm4",
                "hidden_size": 256,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "attention_bias": False,
                "head_dim": 64,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "num_key_value_heads": 2,
                "partial_rotary_factor": 0.5,
                "rope_theta": 1000,
            },
            {
                "model_type": "glm4_moe",
                "vocab_size": 1000,
                "hidden_size": 128,
                "intermediate_size": 128,
                "max_position_embeddings": 1000,
                "moe_intermediate_size": 128,
                "norm_topk_prob": True,
                "num_attention_heads": 4,
                "n_group": 2,
                "head_dim": 32,
                "topk_group": 1,
                "n_shared_experts": 1,
                "n_routed_experts": 4,
                "routed_scaling_factor": 1.0,
                "num_experts_per_tok": 2,
                "first_k_dense_replace": 1,
                "num_hidden_layers": 4,
                "num_key_value_heads": 2,
                "rms_norm_eps": 1e-5,
                "rope_theta": 1000,
                "rope_scaling": None,
                "use_qk_norm": True,
                "tie_word_embeddings": False,
                "attention_bias": False,
                "partial_rotary_factor": 0.5,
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
                "model_type": "granite",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "logits_scaling": 1.0,
                "attention_multiplier": 1.0,
                "embedding_multiplier": 1.0,
                "residual_multiplier": 1.0,
                "max_position_embeddings": 1000,
                "num_key_value_heads": 2,
                "attention_bias": False,
                "mlp_bias": False,
                "rope_theta": 1000,
            },
            {
                "model_type": "granitemoe",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "logits_scaling": 1.0,
                "attention_multiplier": 1.0,
                "embedding_multiplier": 1.0,
                "residual_multiplier": 1.0,
                "max_position_embeddings": 1000,
                "num_key_value_heads": 2,
                "attention_bias": False,
                "rope_theta": 1000,
                "num_local_experts": 4,
                "num_experts_per_tok": 2,
            },
            {
                "hidden_size": 256,
                "num_hidden_layers": 4,
                "intermediate_size": 256,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "attention_bias": False,
                "head_dim": 64,
                "max_position_embeddings": 1000,
                "mlp_bias": False,
                "model_type": "helium",
                "rope_theta": 1000,
                "tie_word_embeddings": False,
            },
            {
                "text_config": {
                    "vocab_size": 1000,
                    "hidden_size": 128,
                    "intermediate_size": 128,
                    "moe_intermediate_size": 128,
                    "num_hidden_layers": 4,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "n_shared_experts": 1,
                    "n_routed_experts": 4,
                    "kv_lora_rank": 32,
                    "q_lora_rank": 32,
                    "qk_rope_head_dim": 8,
                    "v_head_dim": 16,
                    "qk_nope_head_dim": 16,
                },
                "model_type": "kimi_vl",
                "num_hidden_layers": 4,
                "vocab_size": 1000,
            },
            {
                "model_type": "lfm2-vl",
                "vocab_size": 1000,
                "num_hidden_layers": 4,
                "text_config": {
                    "model_type": "lfm2",
                    "vocab_size": 1000,
                    "hidden_size": 128,
                    "num_hidden_layers": 4,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "max_position_embeddings": 1000,
                    "norm_eps": 1e-5,
                    "conv_bias": False,
                    "conv_L_cache": 3,
                    "block_dim": 128,
                    "block_ff_dim": 128,
                    "block_multiple_of": 4,
                    "block_ffn_dim_multiplier": 2,
                    "block_auto_adjust_ff_dim": True,
                    "layer_types": ["full_attention", "", "full_attention", ""],
                    "rope_theta": 1000,
                },
            },
            {
                "model_type": "laguna",
                "vocab_size": 10_000,
                "hidden_size": 128,
                "intermediate_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "rms_norm_eps": 1e-6,
                "sliding_window": 4,
                "partial_rotary_factor": 0.5,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 128,
                "shared_expert_intermediate_size": 128,
                "moe_routed_scaling_factor": 2.5,
                "moe_router_score_func": "sqrtsoftplus",
                "layer_types": [
                    "full_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "sliding_attention",
                ],
                "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
                "num_attention_heads_per_layer": [4, 4, 4, 4],
                "rope_parameters": {
                    "full_attention": {
                        "rope_type": "yarn",
                        "rope_theta": 500000.0,
                        "factor": 8.0,
                        "original_max_position_embeddings": 4096,
                        "beta_slow": 1.0,
                        "beta_fast": 32.0,
                        "partial_rotary_factor": 0.5,
                    },
                    "sliding_attention": {
                        "rope_type": "default",
                        "rope_theta": 10000.0,
                        "partial_rotary_factor": 1.0,
                    },
                },
            },
            {
                "model_type": "llama4",
                "text_config": {
                    "attention_bias": False,
                    "attention_chunk_size": 8,
                    "head_dim": 32,
                    "hidden_size": 128,
                    "interleave_moe_layer_step": 2,
                    "intermediate_size": 128,
                    "intermediate_size_mlp": 128,
                    "max_position_embeddings": 1000,
                    "model_type": "llama4",
                    "num_attention_heads": 4,
                    "num_experts_per_tok": 1,
                    "num_hidden_layers": 4,
                    "num_key_value_heads": 2,
                    "num_local_experts": 2,
                    "rms_norm_eps": 1e-4,
                    "rope_scaling": None,
                    "rope_theta": 1000,
                    "use_qk_norm": True,
                    "vocab_size": 1000,
                },
                "num_hidden_layers": 4,
                "vocab_size": 1000,
            },
            {
                "model_type": "longcat_flash_ngram",
                "attention_method": "MLA",
                "zero_expert_type": "identity",
                "hidden_size": 128,
                "ffn_hidden_size": 128,
                "moe_topk": 2,
                "expert_ffn_hidden_size": 128,
                "n_routed_experts": 2,
                "zero_expert_num": 2,
                "num_layers": 4,
                "num_hidden_layers": 4,
                "vocab_size": 1000,
                "max_position_embeddings": 1000,
                "num_attention_heads": 4,
                "kv_lora_rank": 16,
                "q_lora_rank": 16,
                "qk_rope_head_dim": 8,
                "qk_nope_head_dim": 8,
                "v_head_dim": 8,
                "routed_scaling_factor": 1.0,
                "rms_norm_eps": 1e-5,
                "rope_theta": 1000,
                "mla_scale_q_lora": True,
                "mla_scale_kv_lora": True,
                "attention_bias": False,
            },
            {
                "model_type": "longcat_flash",
                "attention_method": "MLA",
                "zero_expert_type": "identity",
                "hidden_size": 128,
                "ffn_hidden_size": 128,
                "moe_topk": 2,
                "expert_ffn_hidden_size": 128,
                "n_routed_experts": 2,
                "zero_expert_num": 2,
                "num_layers": 4,
                "num_hidden_layers": 4,
                "vocab_size": 1000,
                "max_position_embeddings": 1000,
                "num_attention_heads": 4,
                "kv_lora_rank": 16,
                "q_lora_rank": 16,
                "qk_rope_head_dim": 8,
                "qk_nope_head_dim": 8,
                "v_head_dim": 8,
                "routed_scaling_factor": 1.0,
                "rms_norm_eps": 1e-5,
                "rope_theta": 1000,
                "mla_scale_q_lora": True,
                "mla_scale_kv_lora": True,
                "attention_bias": False,
            },
            {
                "model_type": "mimo",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "num_key_value_heads": 2,
            },
            {
                "model_type": "nemotron-nas",
                "hidden_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "rms_norm_eps": 1e-5,
                "vocab_size": 128256,
                "block_configs": [
                    {
                        "attention": {
                            "n_heads_in_group": 8,
                            "no_op": False,
                            "replace_with_linear": False,
                        },
                        "ffn": {
                            "ffn_mult": 1.3125,
                            "no_op": False,
                            "replace_with_linear": False,
                        },
                    },
                ]
                * 4,
            },
            {
                "model_type": "nemotron_h",
                "vocab_size": 1000,
                "hidden_size": 128,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "max_position_embeddings": 1000,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "attention_bias": False,
                "mamba_num_heads": 8,
                "mamba_head_dim": 64,
                "mamba_proj_bias": False,
                "ssm_state_size": 128,
                "conv_kernel": 3,
                "n_groups": 4,
                "time_step_limit": [1.0, 2.0],
                "mlp_bias": False,
                "layer_norm_epsilon": 1e-4,
                "rms_norm_eps": 1e-5,
                "use_bias": True,
                "use_conv_bias": True,
                "residual_in_fp32": True,
                "hybrid_override_pattern": ["*", "M", "*", "M"],
            },
            {
                "model_type": "olmoe",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 2,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "num_experts": 4,
                "num_experts_per_tok": 2,
            },
            {
                "model_type": "pixtral",
                "text_config": {
                    "model_type": "llama",
                    "hidden_size": 1024,
                    "num_hidden_layers": 4,
                    "intermediate_size": 2048,
                    "num_attention_heads": 4,
                    "rms_norm_eps": 1e-5,
                    "vocab_size": 1000,
                },
                "num_hidden_layers": 4,
                "vocab_size": 1000,
            },
            {
                "model_type": "qwen3_vl_moe",
                "text_config": {
                    "model_type": "qwen3_moe",
                    "hidden_size": 128,
                    "num_hidden_layers": 4,
                    "intermediate_size": 256,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "rms_norm_eps": 1e-5,
                    "head_dim": 32,
                    "vocab_size": 1000,
                    "decoder_sparse_step": 1,
                    "mlp_only_layers": [],
                    "num_experts_per_tok": 2,
                    "num_experts": 4,
                    "moe_intermediate_size": 128,
                    "rope_theta": 1000,
                    "max_position_embeddings": 1000,
                    "tie_word_embeddings": False,
                    "norm_topk_prob": True,
                },
                "num_hidden_layers": 4,
                "vocab_size": 1000,
            },
            {
                "model_type": "qwen3_vl",
                "text_config": {
                    "model_type": "qwen3",
                    "hidden_size": 128,
                    "num_hidden_layers": 4,
                    "intermediate_size": 256,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "rms_norm_eps": 1e-5,
                    "vocab_size": 1000,
                    "head_dim": 32,
                    "max_position_embeddings": 1000,
                    "tie_word_embeddings": False,
                    "rope_theta": 1000,
                },
                "num_hidden_layers": 4,
                "vocab_size": 1000,
            },
            {
                "model_type": "seed_oss",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 2,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "num_key_value_heads": 2,
                "head_dim": 64,
            },
            {
                "model_type": "Klear",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "attention_bias": False,
                "mlp_only_layers": [0],
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "decoder_sparse_step": 2,
                "n_shared_experts": 1,
                "moe_intermediate_size": 128,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "num_key_value_heads": 4,
                "rope_theta": 1000.0,
                "max_position_embeddings": 1000,
                "norm_topk_prob": True,
            },
            {
                "model_type": "lille-130m",
                "block_size": 128,
                "num_hidden_layers": 4,
                "n_layer": 4,
                "n_head": 4,
                "n_kv_heads": 4,
                "n_embd": 128,
                "vocab_size": 1000,
                "rope_theta": 1000,
                "layer_norm_eps": 1e-5,
            },
            {
                "model_type": "granitemoehybrid",
                "vocab_size": 1000,
                "hidden_size": 128,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "max_position_embeddings": 1000,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "attention_bias": False,
                "embedding_multiplier": 1.0,
                "attention_multiplier": 1.0,
                "logits_scaling": 1.0,
                "residual_multiplier": 1.0,
                "num_local_experts": 8,
                "num_experts_per_tok": 2,
                "shared_intermediate_size": 128,
                "mamba_n_heads": 8,
                "mamba_d_head": 16,
                "mamba_proj_bias": False,
                "mamba_d_state": 128,
                "mamba_d_conv": 4,
                "mamba_n_groups": 1,
                "mamba_conv_bias": False,
                "layer_types": ["mamba", "attention", "mamba", "attention"],
                "rms_norm_eps": 1e-5,
                "rope_theta": 1000.0,
            },
            {
                "model_type": "glm",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "head_dim": 32,
                "num_key_value_heads": 2,
            },
            {
                "model_type": "llama4_text",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "rms_norm_eps": 1e-5,
                "vocab_size": 1000,
                "num_key_value_heads": 2,
                "intermediate_size_mlp": 128,
                "rope_theta": 1000.0,
                "head_dim": 8,
                "tie_word_embeddings": False,
                "no_rope_layers": [0, 0, 1, 1],
                "use_qk_norm": True,
            },
            {
                "model_type": "mamba2",
                "num_heads": 8,
                "head_dim": 16,
                "vocab_size": 1000,
                "hidden_size": 128,
                "intermediate_size": 128,
                "state_size": 32,
                "num_hidden_layers": 4,
                "layer_norm_epsilon": 1e-4,
                "conv_kernel": 3,
                "n_groups": 4,
                "use_bias": False,
                "use_conv_bias": False,
                "tie_word_embeddings": True,
                "time_step_limit": (0.01, 10),
                "time_step_rank": "auto",
            },
            {
                "model_type": "olmo3",
                "num_heads": 8,
                "head_dim": 16,
                "vocab_size": 1000,
                "hidden_size": 128,
                "intermediate_size": 128,
                "num_attention_heads": 8,
                "rope_theta": 1000,
                "num_hidden_layers": 8,
                "rms_norm_eps": 1e-4,
                "sliding_window": 128,
                "tie_word_embeddings": True,
                "max_position_embeddings": 1000,
            },
            {
                "model_type": "jamba",
                "hidden_size": 128,
                "intermediate_size": 128,
                "num_hidden_layers": 8,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "attn_layer_offset": 1,
                "attn_layer_period": 2,
                "expert_layer_offset": 1,
                "expert_layer_period": 2,
                "mamba_d_conv": 4,
                "mamba_d_state": 128,
                "mamba_expand": 128,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "rms_norm_eps": 1e-5,
                "max_position_embeddings": 1000,
                "vocab_size": 1000,
            },
            {
                "model_type": "nanochat",
                "hidden_size": 1280,
                "num_hidden_layers": 20,
                "vocab_size": 32,
                "intermediate_size": 128,
            },
            {
                "model_type": "minimax",
                "hidden_size": 128,
                "intermediate_size": 128,
                "num_attention_heads": 8,
                "num_key_value_heads": 8,
                "max_position_embeddings": 1000,
                "num_experts_per_tok": 2,
                "num_local_experts": 8,
                "shared_intermediate_size": 128,
                "num_hidden_layers": 4,
                "rms_norm_eps": 1e-4,
                "rope_theta": 1000,
                "rotary_dim": 16,
                "vocab_size": 1000,
            },
            {
                "model_type": "bailing_moe_linear",
                "hidden_size": 1024,
                "num_hidden_layers": 4,
                "intermediate_size": 2048,
                "moe_intermediate_size": 1024,
                "num_experts_per_tok": 2,
                "num_experts": 4,
                "norm_topk_prob": True,
                "num_shared_experts": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "rms_norm_eps": 1e-5,
                "vocab_size": 10_000,
                "rope_theta": 1000,
                "first_k_dense_replace": 0,
                "layer_group_size": 2,
                "group_norm_size": 1,
                "max_position_embeddings": 1000,
            },
            {
                "model_type": "bailing_hybrid",
                "hidden_size": 256,
                "intermediate_size": 512,
                "moe_intermediate_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "num_shared_experts": 1,
                "n_group": 2,
                "topk_group": 1,
                "first_k_dense_replace": 1,
                "layer_group_size": 2,
                "group_norm_size": 4,
                "vocab_size": 1000,
                "rms_norm_eps": 1e-5,
                "rope_theta": 1000,
                "max_position_embeddings": 1000,
                "routed_scaling_factor": 2.5,
                "head_dim": 64,
                "kv_lora_rank": 64,
                "q_lora_rank": 96,
                "qk_rope_head_dim": 16,
                "qk_nope_head_dim": 32,
                "v_head_dim": 32,
                "rope_interleave": True,
                "partial_rotary_factor": 0.5,
                "use_qk_norm": True,
                "score_function": "sigmoid",
                "norm_topk_prob": True,
                "moe_router_enable_expert_bias": True,
            },
            {
                "model_type": "qwen3_next",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "vocab_size": 1000,
                "linear_num_value_heads": 4,
                "linear_num_key_heads": 4,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
                "linear_conv_kernel_dim": 3,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "decoder_sparse_step": 1,
                "shared_expert_intermediate_size": 128,
                "mlp_only_layers": [0],
                "moe_intermediate_size": 128,
                "rms_norm_eps": 1e-5,
                "head_dim": 64,
                "rope_theta": 1000.0,
                "partial_rotary_factor": 0.5,
                "max_position_embeddings": 1000,
            },
            {
                "model_type": "qwen3_5",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "intermediate_size": 128,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "vocab_size": 1000,
                "linear_num_value_heads": 4,
                "linear_num_key_heads": 4,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
                "linear_conv_kernel_dim": 3,
                "rms_norm_eps": 1e-5,
                "head_dim": 64,
                "rope_theta": 1000.0,
                "partial_rotary_factor": 0.5,
                "max_position_embeddings": 1000,
            },
            {
                "model_type": "qwen3_5_moe",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "vocab_size": 1000,
                "linear_num_value_heads": 4,
                "linear_num_key_heads": 4,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
                "linear_conv_kernel_dim": 3,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "shared_expert_intermediate_size": 128,
                "moe_intermediate_size": 128,
                "rms_norm_eps": 1e-5,
                "head_dim": 64,
                "rope_theta": 1000.0,
                "partial_rotary_factor": 0.5,
                "max_position_embeddings": 1000,
            },
            {
                "model_type": "prism_hadamard_qwen35",
                "vocab_size": 1000,
                "num_hidden_layers": 4,
                "schema_version": 1,
                "tensor_namespace": "mlx-lm-text",
                "quantization": {"bits": 2, "group_size": 128, "mode": "affine"},
                "modules": [
                    {
                        "path": path,
                        "block": block,
                        "embedding": path == "model.embed_tokens",
                        "dtype": "float16",
                    }
                    for path, block in [
                        ("model.embed_tokens", 512),
                        ("model.layers.0.linear_attn.in_proj_qkv", 512),
                        ("model.layers.2.mlp.down_proj", 0),
                        ("model.layers.3.self_attn.o_proj", 512),
                        ("lm_head", 512),
                    ]
                ],
                "text_config": {
                    "hidden_size": 512,
                    "num_hidden_layers": 4,
                    "intermediate_size": 512,
                    "num_attention_heads": 8,
                    "num_key_value_heads": 4,
                    "vocab_size": 1000,
                    "linear_num_value_heads": 4,
                    "linear_num_key_heads": 4,
                    "linear_key_head_dim": 128,
                    "linear_value_head_dim": 128,
                    "linear_conv_kernel_dim": 3,
                    "rms_norm_eps": 1e-5,
                    "head_dim": 64,
                    "rope_theta": 1000.0,
                    "partial_rotary_factor": 0.5,
                    "max_position_embeddings": 1000,
                    "tie_word_embeddings": False,
                },
            },
            {
                "model_type": "kimi_linear",
                "vocab_size": 1000,
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "intermediate_size": 128,
                "head_dim": 32,
                "rope_theta": 100.0,
                "rms_norm_eps": 1e-6,
                "linear_attn_config": {
                    "num_heads": 8,
                    "head_dim": 32,
                    "kda_layers": [1],
                },
                "model_max_length": 1000,
                "num_experts": 2,
                "moe_intermediate_size": 128,
                "kv_lora_rank": 8,
                "qk_nope_head_dim": 16,
                "qk_rope_head_dim": 16,
                "v_head_dim": 16,
            },
            {
                "model_type": "kimi_k3",
                "vocab_size": 1000,
                "num_hidden_layers": 4,
                "text_config": {
                    "model_type": "kimi_linear",
                    "vocab_size": 1000,
                    "hidden_size": 64,
                    "num_hidden_layers": 4,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "intermediate_size": 96,
                    "rms_norm_eps": 1e-5,
                    "hidden_act": "situ",
                    "activation_situ_beta": 4.0,
                    "activation_situ_linear_beta": 25.0,
                    "linear_attn_config": {
                        "kda_layers": [1, 2, 3],
                        "full_attn_layers": [4],
                        "num_heads": 2,
                        "head_dim": 32,
                        "short_conv_kernel_size": 4,
                        "gate_lower_bound": -5.0,
                        "use_full_rank_gate": True,
                    },
                    "num_experts": 8,
                    "moe_intermediate_size": 32,
                    "q_lora_rank": 24,
                    "kv_lora_rank": 16,
                    "qk_nope_head_dim": 16,
                    "qk_rope_head_dim": 8,
                    "v_head_dim": 16,
                    "mla_use_nope": True,
                    "mla_use_output_gate": True,
                    "num_experts_per_token": 2,
                    "num_shared_experts": 1,
                    "first_k_dense_replace": 1,
                    "routed_expert_hidden_size": 32,
                    "latent_moe_use_norm": True,
                    "attn_res_block_size": 2,
                },
            },
            {
                "model_type": "afmoe",
                "vocab_size": 1000,
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "intermediate_size": 128,
                "head_dim": 32,
                "rope_theta": 100.0,
                "layer_types": [
                    "full_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention",
                ],
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 128,
            },
            {
                "model_type": "deepseek_v32",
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
                "model_type": "mimo_v2_flash",
                "num_experts_per_tok": 2,
                "hybrid_layer_pattern": [0, 1, 0, 1],
                "moe_layer_freq": [0, 1, 0, 1],
                "add_swa_attention_sink_bias": True,
                "add_full_attention_sink_bias": False,
                "sliding_window_size": 32,
                "vocab_size": 1000,
                "hidden_size": 512,
                "intermediate_size": 512,
                "moe_intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "n_shared_experts": 1,
                "n_routed_experts": 8,
                "routed_scaling_factor": None,
                "topk_method": "noaux_tc",
                "scoring_func": "sigmoid",
                "norm_topk_prob": True,
                "n_group": 2,
                "topk_group": 1,
                "max_position_embeddings": 1000,
                "layernorm_epsilon": 1e-5,
                "rope_theta": 1000.0,
                "swa_rope_theta": 1000.0,
                "swa_num_attention_heads": 4,
                "swa_num_key_value_heads": 2,
                "head_dim": 128,
                "v_head_dim": 64,
                "swa_head_dim": 128,
                "swa_v_head_dim": 64,
                "partial_rotary_factor": 0.5,
                "attention_value_scale": 0.707,
            },
            {
                "model_type": "rwkv7",
                "vocab_size": 1000,
                "hidden_size": 128,
                "intermediate_size": 128,
                "norm_eps": 1e-5,
                "head_dim": 32,
                "num_hidden_layers": 4,
                "a_low_rank_dim": 16,
                "v_low_rank_dim": 16,
                "gate_low_rank_dim": 16,
                "decay_low_rank_dim": 16,
            },
            {
                "model_type": "exaone_moe",
                "vocab_size": 1000,
                "hidden_size": 128,
                "intermediate_size": 256,
                "moe_intermediate_size": 64,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "num_shared_experts": 1,
                "n_group": 1,
                "topk_group": 1,
                "routed_scaling_factor": 2.5,
                "norm_topk_prob": True,
                "sliding_window": 32,
                "max_position_embeddings": 1000,
                "rms_norm_eps": 1e-5,
                "rope_theta": 1000.0,
                "layer_types": [
                    "sliding_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention",
                ],
                "is_moe_layer": [False, True, True, True],
                "tie_word_embeddings": False,
            },
            {
                "model_type": "youtu_llm",
                "vocab_size": 1000,
                "hidden_size": 128,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "kv_lora_rank": 128,
                "q_lora_rank": 256,
            },
            {
                "model_type": "telechat3",
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "intermediate_size": 256,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "rms_norm_eps": 1e-5,
                "vocab_size": 128,
                "rope_theta": 10000.0,
                "max_position_embeddings": 1000,
            },
            {
                "model_type": "minimax_m3_vl",
                "vocab_size": 128,
                "num_hidden_layers": 4,
                "text_config": {
                    "model_type": "minimax_m3_vl",
                    "vocab_size": 128,
                    "hidden_size": 64,
                    "intermediate_size": 32,
                    "dense_intermediate_size": 64,
                    "shared_intermediate_size": 32,
                    "num_hidden_layers": 4,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "rotary_dim": 8,
                    "num_local_experts": 4,
                    "num_experts_per_tok": 2,
                    "moe_layer_freq": [0, 0, 1, 1],
                    "rms_norm_eps": 1e-5,
                    "rope_theta": 1000.0,
                    "max_position_embeddings": 1000,
                },
            },
            {
                "model_type": "talkie",
                "vocab_size": 1000,
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "head_dim": 32,
                "intermediate_size": 256,
                "rope_theta": 1000.0,
                "max_position_embeddings": 256,
            },
            {
                "model_type": "muse_glimmer",
                "vocab_size": 1000,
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
            },
        ]
        for config in test_configs:
            model_type = config["model_type"]
            with self.subTest(f"Testing {model_type}", model_type=model_type):
                arch = importlib.import_module(f"mlx_lm.models.{model_package(config)}")
                args = arch.ModelArgs.from_dict(config)
                model = arch.Model(args)
                self.model_test_runner(
                    model,
                    args.model_type,
                    config["vocab_size"],
                    config["num_hidden_layers"],
                )

    def test_minimax_m3_vl(self):
        from mlx_lm.generate import _merge_caches
        from mlx_lm.models import minimax_m3_vl

        blk, topk = 4, 2
        budget = blk * topk
        base = {
            "model_type": "minimax_m3_vl",
            "vocab_size": 64,
            "hidden_size": 64,
            "intermediate_size": 32,
            "dense_intermediate_size": 32,
            "shared_intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "rotary_dim": 8,
            "num_local_experts": 4,
            "num_experts_per_tok": 2,
            "rms_norm_eps": 1e-5,
            "rope_theta": 1000.0,
            "max_position_embeddings": 512,
            "mlp_layer_types": ["dense", "sparse"],
            "layer_types": ["full_attention", "minimax_m3_sparse"],
            "index_n_heads": 2,
            "index_head_dim": 8,
            "index_block_size": blk,
            "index_topk_blocks": topk,
            "index_local_blocks": 1,
        }

        def build(**overrides):
            config = {
                "model_type": "minimax_m3_vl",
                "text_config": {**base, **overrides},
            }
            return minimax_m3_vl.Model(minimax_m3_vl.ModelArgs.from_dict(config))

        model = build()
        self.assertEqual([l.is_moe for l in model.layers], [False, True])
        self.assertEqual(
            [l.self_attn.is_sparse_attn for l in model.layers], [False, True]
        )

        # The published config nests the same values.
        nested = build(
            layer_types=None,
            index_block_size=None,
            sparse_attention_config={
                "use_sparse_attention": True,
                "sparse_num_index_heads": 2,
                "sparse_index_dim": 8,
                "sparse_block_size": blk,
                "sparse_topk_blocks": topk,
                "sparse_local_block": 1,
                "sparse_attention_freq": [0, 1],
            },
        )
        self.assertEqual(
            [l.self_attn.is_sparse_attn for l in nested.layers], [False, True]
        )

        dense = build(index_block_size=None)
        model.update(dense.parameters())
        for n in (budget, budget + blk):
            x = mx.arange(n)[None] % base["vocab_size"]
            same = bool(mx.allclose(model(x), dense(x), atol=1e-5))
            self.assertEqual(same, n <= budget, f"length {n}")

        # A batched cache holds a per-row offset array and advances it in place.
        n = budget * 5
        ids = mx.arange(n)[None] % base["vocab_size"]
        want = model(ids)
        got = model(ids, cache=_merge_caches([model.make_cache()]))
        self.assertTrue(mx.allclose(got, want, atol=1e-5))

    @unittest.skipIf(
        not mx.metal.is_available(), "Global scale is only supported on Metal backend"
    )
    def test_minimax_m3_vl_nvfp4_experts(self):
        from mlx_lm.models import minimax_m3_vl

        mx.random.seed(0)
        config = {
            "model_type": "minimax_m3_vl",
            "text_config": {
                "vocab_size": 64,
                "hidden_size": 64,
                "intermediate_size": 32,
                "dense_intermediate_size": 32,
                "shared_intermediate_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "rotary_dim": 8,
                "num_local_experts": 4,
                "num_experts_per_tok": 2,
                "mlp_layer_types": ["dense", "sparse"],
            },
        }
        args = minimax_m3_vl.ModelArgs.from_dict(config)
        dense = minimax_m3_vl.Model(args)
        model = minimax_m3_vl.Model(args)
        model.update(dense.parameters())

        # Compressed-tensors NVFP4 stores w = fp4 * scale / G per expert.
        moe = "model.language_model.layers.1.block_sparse_moe"
        weights = dict(tree_flatten(dense.parameters()))
        projs = (("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj"))
        for _, dst in projs:
            weights.pop(f"{moe}.switch_mlp.{dst}.weight")
        for src, dst in projs:
            mlp = getattr(dense.layers[1].block_sparse_moe.switch_mlp, dst)
            w_hat = []
            for e, w in enumerate(mlp.weight):
                gs = mx.abs(w).max().astype(mx.float32)
                q, s = mx.quantize(w, 16, 4, mode="nvfp4", global_scale=gs)
                base = f"{moe}.experts.{e}.{src}"
                weights[f"{base}.weight_packed"] = q.view(mx.uint8)
                weights[f"{base}.weight_scale"] = s
                weights[f"{base}.weight_global_scale"] = 2688.0 / gs
                weights[f"{base}.input_global_scale"] = mx.array(1.0)
                w_hat.append(
                    mx.dequantize(q, s, mode="nvfp4", global_scale=gs, dtype=w.dtype)
                )
            mlp.weight = mx.stack(w_hat)

        weights = model.sanitize(weights)
        gs = weights[f"{moe}.switch_mlp.gate_proj.global_scale"]
        self.assertEqual(gs.shape, (4,))
        self.assertEqual(gs.dtype, mx.float32)
        self.assertFalse(any(".experts." in k for k in weights))

        nn.quantize(
            model,
            class_predicate=lambda p, m: (
                {"group_size": 16, "bits": 4, "mode": "nvfp4", "global_scale": True}
                if p.endswith(("gate_proj", "up_proj", "down_proj"))
                and "switch_mlp" in p
                else False
            ),
        )
        model.load_weights(list(weights.items()))

        x = mx.arange(8)[None]
        self.assertTrue(mx.allclose(model(x), dense(x), atol=1e-3, rtol=1e-3))

    def test_llama4_chunked_kv_cache(self):
        # Regression test for ChunkedKVCache.maybe_trim_front: it must trim on
        # the number of valid cached tokens, not on the padded buffer size.
        # When the chunk size is smaller than the cache allocation step, the old
        # logic dropped live tokens on the first decode step, so incremental
        # generation diverged from a single full forward pass.
        from mlx_lm.models import llama4

        args = llama4.ModelArgs.from_dict(
            {
                "model_type": "llama4",
                "vocab_size": 1000,
                "num_hidden_layers": 4,
                "text_config": {
                    "attention_bias": False,
                    "attention_chunk_size": 4,
                    "head_dim": 32,
                    "hidden_size": 128,
                    "interleave_moe_layer_step": 2,
                    "intermediate_size": 128,
                    "intermediate_size_mlp": 128,
                    "max_position_embeddings": 1000,
                    "model_type": "llama4",
                    "num_attention_heads": 4,
                    "num_experts_per_tok": 1,
                    "num_hidden_layers": 4,
                    "num_key_value_heads": 2,
                    "num_local_experts": 2,
                    "rms_norm_eps": 1e-4,
                    "rope_scaling": None,
                    "rope_theta": 1000,
                    "use_qk_norm": True,
                    "vocab_size": 1000,
                },
            }
        )
        model = llama4.Model(args)
        model.update(tree_map(lambda p: p.astype(mx.float32), model.parameters()))

        # A sequence several chunks long so the trim path runs repeatedly.
        tokens = mx.array([list(range(1, 13))])
        full = model(tokens)

        cache = make_prompt_cache(model)
        step = [model(tokens[:, :1], cache=cache)]
        for i in range(1, tokens.shape[1]):
            step.append(model(tokens[:, i : i + 1], cache=cache))
        step = mx.concatenate(step, axis=1)

        self.assertTrue(mx.allclose(full, step, atol=1e-3, rtol=1e-3))

    def test_ssm(self):
        for batch_size in [1, 2]:
            for n_group in [1, 4]:
                num_heads = 48
                head_dim = 64
                state_dim = 128

                hidden_states = mx.random.normal(
                    shape=(batch_size, 1, num_heads, head_dim)
                )
                B = mx.random.normal(shape=(batch_size, 1, n_group, state_dim))
                C = mx.random.normal(shape=(batch_size, 1, n_group, state_dim))
                dt = mx.random.normal(shape=(batch_size, 1, num_heads))
                dt_bias = mx.random.normal(shape=(num_heads,))
                A_log = mx.random.normal(shape=(num_heads,))
                D = mx.random.normal(shape=(num_heads,))
                state = mx.random.normal(
                    shape=(batch_size, num_heads, head_dim, state_dim)
                )

                out, out_state = ssm_attn(
                    hidden_states, A_log, B, C, D, dt, dt_bias, state
                )
                out_c, out_state_c = ssm_update(
                    hidden_states, A_log, B, C, D, dt, dt_bias, state
                )
                self.assertTrue(mx.allclose(out, out_c, atol=1e-4, rtol=1e-4))
                self.assertTrue(
                    mx.allclose(out_state, out_state_c, atol=1e-4, rtol=1e-4)
                )

    def test_ssm_masked(self):
        batch_size = 1
        n_group = 1
        num_heads = 48
        head_dim = 64
        state_dim = 128
        seq_len = 4
        pad = 2

        hidden_states = mx.random.normal(
            shape=(batch_size, seq_len + pad, num_heads, head_dim)
        )
        B = mx.random.normal(shape=(batch_size, seq_len + pad, n_group, state_dim))
        C = mx.random.normal(shape=(batch_size, seq_len + pad, n_group, state_dim))
        dt = mx.random.normal(shape=(batch_size, seq_len + pad, num_heads))
        dt_bias = mx.random.normal(shape=(num_heads,))
        A_log = mx.random.normal(shape=(num_heads,))
        D = mx.random.normal(shape=(num_heads,))
        out, out_state = ssm_attn(
            hidden_states[:, pad:],
            A_log,
            B[:, pad:],
            C[:, pad:],
            D,
            dt[:, pad:],
            dt_bias,
        )
        mask = mx.array([[False] * pad + [True] * seq_len])
        out_m, out_state_m = ssm_attn(
            hidden_states, A_log, B, C, D, dt, dt_bias, mask=mask
        )
        out_m = out_m[:, pad:]
        self.assertTrue(mx.allclose(out, out_m, atol=1e-4, rtol=1e-4))
        self.assertTrue(mx.allclose(out_state, out_state_m, atol=1e-4, rtol=1e-4))

    def test_ssm_right_pad(self):
        batch_size = 1
        n_group = 1
        num_heads = 48
        head_dim = 64
        state_dim = 128
        seq_len = 4
        pad = 2

        hidden_states = mx.random.normal(
            shape=(batch_size, seq_len + pad, num_heads, head_dim)
        )
        B = mx.random.normal(shape=(batch_size, seq_len + pad, n_group, state_dim))
        C = mx.random.normal(shape=(batch_size, seq_len + pad, n_group, state_dim))
        dt = mx.random.normal(shape=(batch_size, seq_len + pad, num_heads))
        dt_bias = mx.random.normal(shape=(num_heads,))
        A_log = mx.random.normal(shape=(num_heads,))
        D = mx.random.normal(shape=(num_heads,))
        state = mx.random.normal(shape=(batch_size, num_heads, head_dim, state_dim))
        out, out_state = ssm_attn(
            hidden_states[:, :-pad],
            A_log,
            B[:, :-pad],
            C[:, :-pad],
            D,
            dt[:, :-pad],
            dt_bias,
            state,
        )
        mask = mx.array([[True] * seq_len + [False] * pad])
        lengths = mx.array([seq_len])
        out_m, out_state_m = ssm_attn(
            hidden_states,
            A_log,
            B,
            C,
            D,
            dt,
            dt_bias,
            state,
            mask=mask,
            lengths=lengths,
        )
        out_m = out_m[:, :-pad]
        self.assertTrue(mx.allclose(out, out_m, atol=1e-4, rtol=1e-4))
        self.assertTrue(mx.allclose(out_state, out_state_m, atol=1e-4, rtol=1e-4))

    def test_gated_delta(self):
        mx.random.seed(0)
        for B in [1, 2]:
            for T in [1, 2]:
                Hk = 16
                Hv = 32
                Dk = 128
                Dv = 128

                q = mx.random.normal(shape=(B, T, Hk, Dk))
                k = mx.random.normal(shape=(B, T, Hk, Dk))
                v = mx.random.normal(shape=(B, T, Hv, Dv))
                g = mx.random.uniform(shape=(B, T, Hv))
                beta = mx.random.uniform(shape=(B, T, Hv))
                state = mx.random.normal(shape=(B, Hv, Dk, Dv))

                y_op, st_op = gated_delta_ops(q, k, v, g, beta, state)
                y_c, st_c = gated_delta_kernel(q, k, v, g, beta, state)
                self.assertTrue(mx.allclose(y_op, y_c, rtol=1e-4, atol=1e-4))
                self.assertTrue(mx.allclose(st_op, st_c, rtol=1e-4, atol=1e-4))

    def test_gated_delta_lower_bound(self):
        mx.random.seed(0)
        q = mx.random.normal(shape=(1, 2, 2, 4))
        k = mx.random.normal(shape=(1, 2, 2, 4))
        v = mx.random.normal(shape=(1, 2, 2, 3))
        a = mx.random.normal(shape=(1, 2, 2, 4))
        b = mx.random.normal(shape=(1, 2, 2))
        A_log = mx.log(mx.array([1.0, 2.0]))[:, None]
        dt_bias = mx.random.normal(shape=(2, 4))
        lower_bound = -5.0

        g = mx.exp(
            lower_bound * mx.sigmoid(mx.exp(A_log) * (a.astype(mx.float32) + dt_bias))
        )
        expected, expected_state = gated_delta_ops(q, k, v, g, mx.sigmoid(b))
        output, state = gated_delta_update(
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            use_kernel=False,
            lower_bound=lower_bound,
        )

        self.assertTrue(mx.allclose(output, expected))
        self.assertTrue(mx.allclose(state, expected_state))

    def test_gated_delta_contract(self):
        # HF reference recurrence: the helper must not apply any readout scale
        # of its own, since callers fold the Dk**-0.5 factor into q. Adding a
        # Dv**-0.5 scale at this boundary would multiply the output by 0.088
        # (Dv=128) and fail below.
        def softplus(x):
            return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)

        def sigmoid(x):
            return 1.0 / (1.0 + np.exp(-x))

        def rms_norm(x, eps):
            d = x.shape[-1]
            return np.sqrt(d) * x / np.sqrt((x * x).sum(-1, keepdims=True) + d * eps)

        def hf_recurrence(q, k, v, g_log, beta):
            B, T, Hk, Dk = k.shape
            Hv, Dv = v.shape[-2:]
            rep = Hv // Hk
            q = np.repeat(q, rep, -2)
            k = np.repeat(k, rep, -2)
            state = np.zeros((B, Hv, Dk, Dv))
            out = np.zeros((B, T, Hv, Dv))
            for t in range(T):
                decay = np.exp(g_log[:, t])
                if decay.ndim == 3:
                    state *= decay[..., None]
                else:
                    state *= decay[..., None, None]
                k_t, q_t, v_t = k[:, t], q[:, t], v[:, t]
                beta_t = beta[:, t][..., None]
                mem = (state * k_t[..., None]).sum(-2)
                delta = (v_t - mem) * beta_t
                state += k_t[..., None] * delta[..., None, :]
                out[:, t] = (state * q_t[..., None]).sum(-2)
            return out

        def run_case(Hk, Hv, Dk, Dv, vector_gate, rms_eps):
            rng = np.random.default_rng(0)
            B, T = 1, 6
            q = rng.standard_normal((B, T, Hk, Dk))
            k = rng.standard_normal((B, T, Hk, Dk))
            v = rng.standard_normal((B, T, Hv, Dv))
            a = rng.standard_normal((B, T, Hv, Dk) if vector_gate else (B, T, Hv))
            b = rng.standard_normal((B, T, Hv))
            param = (Hv, Dk) if vector_gate else (Hv,)
            A_log = rng.standard_normal(param) * 0.5
            dt_bias = rng.standard_normal(param) * 0.5

            inv_scale = Dk**-0.5
            q_pp = (inv_scale**2) * rms_norm(q, rms_eps)
            k_pp = inv_scale * rms_norm(k, rms_eps)
            g_log = -np.exp(A_log) * softplus(a + dt_bias)
            ref = hf_recurrence(q_pp, k_pp, v, g_log, sigmoid(b)).astype(np.float32)

            f32 = lambda x: mx.array(x, dtype=mx.float32)
            qm = (inv_scale**2) * mx.fast.rms_norm(f32(q), None, rms_eps)
            km = inv_scale * mx.fast.rms_norm(f32(k), None, rms_eps)
            for use_kernel in (False, True):
                out, _ = gated_delta_update(
                    qm,
                    km,
                    f32(v),
                    f32(a),
                    f32(b),
                    f32(A_log),
                    f32(dt_bias),
                    use_kernel=use_kernel,
                )
                self.assertTrue(
                    mx.allclose(out, mx.array(ref), rtol=1e-4, atol=1e-4),
                    f"Hk={Hk} Hv={Hv} Dk={Dk} Dv={Dv} "
                    f"vector={vector_gate} kernel={use_kernel}",
                )

        # Qwen3-Next defaults: scalar gate
        run_case(16, 32, 128, 128, False, 1e-6)
        # qwen3_5 defaults: Dk != Dv
        run_case(16, 64, 192, 128, False, 1e-6)
        # Kimi-style vector gate
        run_case(8, 8, 128, 128, True, 1e-6 / 128)

    def test_gated_delta_precision(self):
        mx.random.seed(42)

        N_STEPS = 512
        B = 1
        Hk = 4
        Hv = 4
        Dk = 64
        Dv = 64

        A_log = mx.zeros((Hv,))
        dt_bias = mx.ones((Hv,))

        all_q = mx.random.normal(shape=(N_STEPS, B, 1, Hk, Dk)) * 0.1
        all_k = mx.random.normal(shape=(N_STEPS, B, 1, Hk, Dk)) * 0.1
        all_v = mx.random.normal(shape=(N_STEPS, B, 1, Hv, Dv)) * 0.1
        all_a = -7.0 + mx.random.normal(shape=(N_STEPS, B, 1, Hv)) * 0.3
        all_b = mx.random.normal(shape=(N_STEPS, B, 1, Hv))
        mx.eval(all_q, all_k, all_v, all_a, all_b, A_log, dt_bias)

        state_ref = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
        for t in range(N_STEPS):
            y_ref, state_ref = gated_delta_update(
                all_q[t],
                all_k[t],
                all_v[t],
                all_a[t],
                all_b[t],
                A_log,
                dt_bias,
                state_ref,
                use_kernel=False,
            )
            mx.eval(y_ref, state_ref)

        for use_kernel in (False, True):
            state_lo = mx.zeros((B, Hv, Dv, Dk), dtype=mx.bfloat16)
            for t in range(N_STEPS):
                y_lo, state_lo = gated_delta_update(
                    all_q[t].astype(mx.bfloat16),
                    all_k[t].astype(mx.bfloat16),
                    all_v[t].astype(mx.bfloat16),
                    all_a[t].astype(mx.bfloat16),
                    all_b[t].astype(mx.bfloat16),
                    A_log,
                    dt_bias,
                    state_lo,
                    use_kernel=use_kernel,
                )
                mx.eval(y_lo, state_lo)

            self.assertTrue(mx.allclose(state_lo, state_ref, rtol=0.05, atol=0.01))
            self.assertTrue(mx.allclose(y_lo, y_ref, rtol=0.05, atol=0.01))

    def test_gated_delta_masked(self):
        B = 1
        T = 3
        Hk = 16
        Hv = 32
        Dk = 128
        Dv = 128

        mx.random.seed(0)
        q = mx.random.normal(shape=(B, T, Hk, Dk))
        k = mx.random.normal(shape=(B, T, Hk, Dk))
        v = mx.random.normal(shape=(B, T, Hv, Dv))
        g = mx.random.normal(shape=(B, T, Hv))
        beta = mx.random.normal(shape=(B, T, Hv))
        state = mx.random.normal(shape=(B, Hv, Dk, Dv))

        for s, e, mask in [
            (1, 3, mx.array([[False, True, True]])),
            (0, 2, mx.array([[True, True, False]])),
        ]:
            y_gt, st_gt = gated_delta_ops(
                q[:, s:e],
                k[:, s:e],
                v[:, s:e],
                g[:, s:e],
                beta[:, s:e],
                state,
            )
            for fn in [gated_delta_ops, gated_delta_kernel]:
                y, st = fn(q, k, v, g, beta, state, mask)
                y = y[:, s:e]
                self.assertTrue(mx.allclose(y, y_gt, rtol=1e-4, atol=1e-4))
                self.assertTrue(mx.allclose(st, st_gt, rtol=1e-4, atol=1e-3))

    def _spark2_5_args(self, **overrides):
        from mlx_lm.models import spark2_5

        config = dict(
            model_type="spark2_5",
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=64,
            vocab_size=1000,
            sliding_window=32,
            rope_parameters={
                "sliding_attention": {
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 1.0,
                },
                "full_attention": {
                    "rope_theta": 5e6,
                    "partial_rotary_factor": 0.25,
                },
            },
        )
        config.update(overrides)
        return spark2_5.ModelArgs(**config)

    def test_spark2_5(self):
        from mlx_lm.models import spark2_5
        from mlx_lm.models.cache import KVCache, RotatingKVCache

        args = self._spark2_5_args()
        model = spark2_5.Model(args)
        self.model_test_runner(
            model, args.model_type, args.vocab_size, args.num_hidden_layers
        )

        # Sliding layers need a bounded cache, full layers an unbounded one.
        caches = model.make_cache()
        for layer, cache in zip(model.layers, caches):
            expected = RotatingKVCache if layer.is_sliding else KVCache
            self.assertIsInstance(cache, expected)

    def test_spark2_5_chunked_vs_oneshot_prefill(self):
        from mlx_lm.models import spark2_5

        # sliding_window=16 with 40 tokens makes the rotating cache wrap.
        args = self._spark2_5_args(sliding_window=16)
        model = spark2_5.Model(args)
        model.update(tree_map(lambda p: p.astype(mx.float32), model.parameters()))

        ids = mx.array([list(range(40))])
        oneshot_cache = make_prompt_cache(model)
        oneshot = model(ids, cache=oneshot_cache)

        chunked_cache = make_prompt_cache(model)
        c1 = model(ids[:, :20], cache=chunked_cache)
        c2 = model(ids[:, 20:], cache=chunked_cache)
        chunked = mx.concatenate([c1, c2], axis=1)

        self.assertTrue(
            mx.allclose(chunked, oneshot, rtol=1e-4, atol=1e-4),
            f"chunked/oneshot mismatch: max {mx.max(mx.abs(chunked - oneshot))}",
        )

        # The next decode step must agree however the prompt entered the cache.
        last = mx.argmax(oneshot[0, -1:, :], keepdims=True)
        from_chunked = model(last, cache=chunked_cache)
        from_oneshot = model(last, cache=oneshot_cache)
        self.assertTrue(mx.allclose(from_chunked, from_oneshot, rtol=1e-4, atol=1e-4))


class TestVLSanitize(unittest.TestCase):
    # Newer layout
    HF_WEIGHTS = {
        "model.visual.blocks.0.attn.qkv.weight": None,
        "model.visual.merger.norm.weight": None,
        "model.language_model.embed_tokens.weight": None,
        "model.language_model.layers.0.self_attn.q_proj.weight": None,
        "model.language_model.norm.weight": None,
        "lm_head.weight": None,
    }

    # Older layout
    LEGACY_WEIGHTS = {
        "visual.blocks.0.attn.qkv.weight": None,
        "model.embed_tokens.weight": None,
        "model.layers.0.self_attn.q_proj.weight": None,
        "model.norm.weight": None,
        "lm_head.weight": None,
    }

    # Converted by an older mlx-lm or by mlx-vlm
    MLX_WEIGHTS = {
        "vision_tower.blocks.0.attn.qkv.weight": None,
        "language_model.model.embed_tokens.weight": None,
        "language_model.model.layers.0.self_attn.q_proj.weight": None,
        "language_model.model.norm.weight": None,
        "language_model.lm_head.weight": None,
    }

    def _assert_sanitized(self, result):
        self.assertEqual(
            sorted(result),
            [
                "lm_head.weight",
                "model.language_model.embed_tokens.weight",
                "model.language_model.layers.0.self_attn.q_proj.weight",
                "model.language_model.norm.weight",
            ],
        )

    def _text_config(self, model_type, **extra):
        config = {
            "model_type": model_type,
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 100,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": False,
            "rope_theta": 100000.0,
            "max_position_embeddings": 4096,
        }
        config.update(extra)
        return config

    def test_qwen2_vl(self):
        from mlx_lm.models.qwen2_vl import Model, ModelArgs

        model = Model(
            ModelArgs(model_type="qwen2_vl", text_config=self._text_config("qwen2"))
        )
        for name, weights in (
            ("hf", self.HF_WEIGHTS),
            ("legacy", self.LEGACY_WEIGHTS),
            ("mlx", self.MLX_WEIGHTS),
        ):
            with self.subTest(layout=name):
                self._assert_sanitized(model.sanitize(dict(weights)))

    def test_qwen3_vl(self):
        from mlx_lm.models.qwen3_vl import Model, ModelArgs

        model = Model(
            ModelArgs(model_type="qwen3_vl", text_config=self._text_config("qwen3"))
        )
        for name, weights in (
            ("hf", self.HF_WEIGHTS),
            ("legacy", self.LEGACY_WEIGHTS),
            ("mlx", self.MLX_WEIGHTS),
        ):
            with self.subTest(layout=name):
                self._assert_sanitized(model.sanitize(dict(weights)))

    def test_qwen3_vl_moe(self):
        from mlx_lm.models.qwen3_vl import Model, ModelArgs

        text_config = self._text_config(
            "qwen3_moe",
            num_experts=4,
            num_experts_per_tok=2,
            decoder_sparse_step=1,
            mlp_only_layers=[],
            moe_intermediate_size=16,
            norm_topk_prob=True,
        )
        model = Model(ModelArgs(model_type="qwen3_vl_moe", text_config=text_config))
        for name, weights in (("hf", self.HF_WEIGHTS), ("mlx", self.MLX_WEIGHTS)):
            with self.subTest(layout=name):
                self._assert_sanitized(model.sanitize(dict(weights)))

    def test_qwen3_vl_moe_experts(self):
        # hidden_size 32: gate_up_proj is square at 16, down_proj at 32.
        from mlx_lm.models.qwen3_vl import Model, ModelArgs

        experts = "model.language_model.layers.0.mlp.experts"
        switch_mlp = "model.language_model.layers.0.mlp.switch_mlp"
        for inter in (8, 16, 32):
            text_config = self._text_config(
                "qwen3_moe",
                num_experts=4,
                num_experts_per_tok=2,
                decoder_sparse_step=1,
                mlp_only_layers=[],
                moe_intermediate_size=inter,
                norm_topk_prob=True,
            )
            model = Model(ModelArgs(model_type="qwen3_vl_moe", text_config=text_config))
            gate_up = mx.arange(4 * 2 * inter * 32, dtype=mx.float32)
            gate_up = gate_up.reshape(4, 2 * inter, 32)
            down = mx.arange(4 * 32 * inter, dtype=mx.float32).reshape(4, 32, inter)
            expected = {
                f"{switch_mlp}.gate_proj.weight": gate_up[:, :inter],
                f"{switch_mlp}.up_proj.weight": gate_up[:, inter:],
                f"{switch_mlp}.down_proj.weight": down,
            }
            for name, stored_gate_up, stored_down in (
                ("transformers", gate_up, down),
                ("released", gate_up.swapaxes(1, 2), down.swapaxes(1, 2)),
            ):
                with self.subTest(moe_intermediate_size=inter, layout=name):
                    converted = model.sanitize(
                        {
                            f"{experts}.gate_up_proj": stored_gate_up,
                            f"{experts}.down_proj": stored_down,
                        }
                    )
                    self.assertEqual(sorted(converted), sorted(expected))
                    for k, v in expected.items():
                        self.assertTrue(mx.array_equal(converted[k], v), k)

    def test_tie_word_embeddings_at_top_level(self):
        # Hugging Face's checkpoints keep it out of text_config.
        from mlx_lm.models import qwen2_vl, qwen3_vl

        moe = dict(
            num_experts=4,
            num_experts_per_tok=2,
            decoder_sparse_step=1,
            mlp_only_layers=[],
            moe_intermediate_size=16,
            norm_topk_prob=True,
        )
        for package, model_type, text_config in (
            (qwen2_vl, "qwen2_vl", self._text_config("qwen2")),
            (qwen3_vl, "qwen3_vl", self._text_config("qwen3")),
            (qwen3_vl, "qwen3_vl_moe", self._text_config("qwen3_moe", **moe)),
        ):
            del text_config["tie_word_embeddings"]
            for tie in (False, True):
                with self.subTest(model_type=model_type, tie=tie):
                    args = package.ModelArgs.from_dict(
                        {
                            "model_type": model_type,
                            "text_config": text_config,
                            "tie_word_embeddings": tie,
                        }
                    )
                    self.assertEqual(args.text.tie_word_embeddings, tie)

    def test_mistral3_layouts(self):
        # LLaVA: older Hugging Face checkpoints and MLX conversions. Text: text-only
        # conversions.
        from mlx_lm.models import mistral3

        model = mistral3.Model(
            mistral3.ModelArgs.from_dict(
                {"model_type": "mistral3", "text_config": self._text_config("mistral")}
            )
        )
        current = dict(tree_flatten(model.parameters()))
        llava = {}
        for k, v in current.items():
            if k.startswith("model.language_model."):
                k = "language_model.model." + k.removeprefix("model.language_model.")
            else:
                k = "language_model." + k
            llava[k] = v
        text = {}
        for k, v in current.items():
            text[k.replace("model.language_model.", "model.", 1)] = v
        hf_encoders = {
            "model.vision_tower.patch_conv.weight": None,
            "model.multi_modal_projector.linear_1.weight": None,
        }
        llava_encoders = {
            "vision_tower.patch_conv.weight": None,
            "multi_modal_projector.linear_1.weight": None,
        }
        for name, weights in (
            ("hf", {**current, **hf_encoders}),
            ("llava", {**llava, **llava_encoders}),
            ("text", text),
        ):
            with self.subTest(layout=name):
                self.assertEqual(sorted(model.sanitize(weights)), sorted(current))

    def test_mistral3_shard_output_layer(self):
        # Only Ministral 3 shards its output layer.
        from mlx_lm.models import mistral3

        model = mistral3.Model(
            mistral3.ModelArgs.from_dict(
                {"model_type": "mistral3", "text_config": self._text_config("mistral")}
            )
        )
        model.shard(mx.distributed.init())
        self.assertIsInstance(model.lm_head, nn.Linear)
        self.assertIsNone(model.sharding_group)

    def test_mistral3_mistral_defaults(self):
        # transformers leaves Mistral's defaults out of the text_config it saves:
        # mistral-community/pixtral-12b has no num_attention_heads.
        from mlx_lm.models import mistral3

        text_config = self._text_config("mistral")
        del text_config["num_attention_heads"]
        del text_config["num_key_value_heads"]
        args = mistral3.ModelArgs.from_dict(
            {"model_type": "llava", "text_config": text_config}
        )
        self.assertEqual(args.text.num_attention_heads, 32)
        self.assertEqual(args.text.num_key_value_heads, 8)


if __name__ == "__main__":
    unittest.main()
