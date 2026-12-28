# Copyright © 2025 Apple Inc.

import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from mlx_lm.generate import BatchGenerator, generate_step
from mlx_lm.models import llama
from mlx_lm.models.cache import KVCache, make_prompt_cache
from mlx_lm.quant.dynamic_quant import estimate_sensitivities
from mlx_lm.tuner.trainer import grad_checkpoint, iterate_batches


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


class TestGradCheckpoint(unittest.TestCase):
    def _make_llama(self, seed: int = 0):
        mx.random.seed(seed)
        args = llama.ModelArgs(
            model_type="llama",
            hidden_size=16,
            num_hidden_layers=2,
            intermediate_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            vocab_size=32,
        )
        model = llama.Model(args)
        mx.eval(model.parameters())
        return model

    def _checkpoint_llama_layers(self, model):
        layer_cls = type(model.layers[0])
        orig_call = layer_cls.__call__
        self.addCleanup(setattr, layer_cls, "__call__", orig_call)
        grad_checkpoint(model.layers[0])

    def test_grad_checkpoint_idempotent(self):
        class CountingLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(4, 4, bias=False)
                self.calls = 0

            def __call__(self, x, mask=None, cache=None):
                self.calls += 1
                return self.linear(x)

        layer = CountingLayer()
        grad_checkpoint(layer)
        wrapped = type(layer).__call__
        grad_checkpoint(layer)
        self.assertIs(type(layer).__call__, wrapped)

        x = mx.random.normal((2, 4))
        layer.train()
        loss, grads = nn.value_and_grad(layer, lambda m, inp: m(inp).sum())(layer, x)
        mx.eval(loss, grads)
        # Forward + one recomputation pass, not double-wrapped.
        self.assertEqual(layer.calls, 2)

    def test_grad_checkpoint_train_matches_uncheckpointed(self):
        tokens = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
        ref_model = self._make_llama(seed=0)
        ref_model.train()
        ref_loss, ref_grads = nn.value_and_grad(ref_model, lambda m, x: m(x).sum())(
            ref_model, tokens
        )
        mx.eval(ref_loss, ref_grads)

        ckpt_model = self._make_llama(seed=0)
        self._checkpoint_llama_layers(ckpt_model)
        ckpt_model.train()
        ckpt_loss, ckpt_grads = nn.value_and_grad(ckpt_model, lambda m, x: m(x).sum())(
            ckpt_model, tokens
        )
        mx.eval(ckpt_loss, ckpt_grads)

        self.assertTrue(mx.allclose(ref_loss, ckpt_loss, atol=1e-5))
        for (k, g_ref), (_, g_ckpt) in zip(
            tree_flatten(ref_grads), tree_flatten(ckpt_grads)
        ):
            self.assertTrue(mx.allclose(g_ref, g_ckpt, atol=1e-5), k)

    def test_grad_checkpoint_eval_decodes_with_cache(self):
        class CountingLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(4, 4, bias=False)
                self.calls = 0

            def __call__(self, x, mask=None, cache=None):
                self.calls += 1
                return self.linear(x)

        # Pure forward without grad executes once even when checkpointed.
        layer = CountingLayer()
        grad_checkpoint(layer)
        layer.eval()
        x = mx.random.normal((2, 4))
        mx.eval(layer(x))
        self.assertEqual(layer.calls, 1)

        # Verify KVCache (generate_step) and BatchKVCache (BatchGenerator) decode
        # identically to an uncheckpointed model in eval mode.
        ref_model = self._make_llama(seed=1)
        ref_model.eval()
        prompt = mx.array([1, 2, 3])
        ref_tokens = [t for t, _ in generate_step(prompt, ref_model, max_tokens=4)]

        ref_batch = BatchGenerator(ref_model, max_tokens=4)
        ref_uids = ref_batch.insert([[1, 2, 3], [4, 5]])
        ref_batch_tokens = {uid: [] for uid in ref_uids}
        while responses := ref_batch.next_generated():
            for r in responses:
                ref_batch_tokens[r.uid].append(r.token)
        ref_batch.close()

        ckpt_model = self._make_llama(seed=1)
        self._checkpoint_llama_layers(ckpt_model)
        ckpt_model.eval()
        ckpt_tokens = [t for t, _ in generate_step(prompt, ckpt_model, max_tokens=4)]
        self.assertEqual(ckpt_tokens, ref_tokens)

        ckpt_batch = BatchGenerator(ckpt_model, max_tokens=4)
        ckpt_uids = ckpt_batch.insert([[1, 2, 3], [4, 5]])
        ckpt_batch_tokens = {uid: [] for uid in ckpt_uids}
        while responses := ckpt_batch.next_generated():
            for r in responses:
                ckpt_batch_tokens[r.uid].append(r.token)
        ckpt_batch.close()
        self.assertEqual(
            [ckpt_batch_tokens[u] for u in ckpt_uids],
            [ref_batch_tokens[u] for u in ref_uids],
        )

    def test_grad_checkpoint_with_cache_bypasses(self):
        class DummyCache:
            def __init__(self):
                self.updates = 0

        class StandardLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(4, 4, bias=False)
                self.calls = 0

            def __call__(self, x, mask=None, cache=None):
                self.calls += 1
                if cache is not None:
                    cache.updates += 1
                return self.linear(x)

        class CacheFirstLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(4, 4, bias=False)
                self.calls = 0

            def __call__(self, x, cache=None, mask=None):
                self.calls += 1
                if cache is not None:
                    cache.updates += 1
                return self.linear(x)

        class KwOnlyCacheLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(4, 4, bias=False)
                self.calls = 0

            def __call__(self, x, *, mask=None, cache=None):
                self.calls += 1
                if cache is not None:
                    cache.updates += 1
                return self.linear(x)

        x = mx.random.normal((2, 4))

        # Positional cache with standard (x, mask, cache) signature.
        layer = StandardLayer()
        grad_checkpoint(layer)
        layer.train()
        cache = DummyCache()
        loss, grads = nn.value_and_grad(
            layer, lambda m, inp: m(inp, None, cache).sum()
        )(layer, x)
        mx.eval(loss, grads)
        self.assertEqual(layer.calls, 1)
        self.assertEqual(cache.updates, 1)

        # Keyword cache with standard signature.
        layer.calls = 0
        cache = DummyCache()
        loss, grads = nn.value_and_grad(
            layer, lambda m, inp: m(inp, cache=cache).sum()
        )(layer, x)
        mx.eval(loss, grads)
        self.assertEqual(layer.calls, 1)
        self.assertEqual(cache.updates, 1)

        # Positional cache at non-standard index (x, cache, mask).
        layer_cf = CacheFirstLayer()
        grad_checkpoint(layer_cf)
        layer_cf.train()
        cache = DummyCache()
        loss, grads = nn.value_and_grad(
            layer_cf, lambda m, inp: m(inp, cache, None).sum()
        )(layer_cf, x)
        mx.eval(loss, grads)
        self.assertEqual(layer_cf.calls, 1)
        self.assertEqual(cache.updates, 1)

        # Keyword-only cache signature.
        layer_kw = KwOnlyCacheLayer()
        grad_checkpoint(layer_kw)
        layer_kw.train()
        cache = DummyCache()
        loss, grads = nn.value_and_grad(
            layer_kw, lambda m, inp: m(inp, cache=cache).sum()
        )(layer_kw, x)
        mx.eval(loss, grads)
        self.assertEqual(layer_kw.calls, 1)
        self.assertEqual(cache.updates, 1)

        # Varargs wrapper passing positional KVCache must still bypass checkpoint.
        block_args = llama.ModelArgs(
            model_type="llama",
            hidden_size=16,
            num_hidden_layers=1,
            intermediate_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-5,
            vocab_size=32,
        )

        class ForwardedBlock(llama.layers.TransformerBlock):
            def __call__(self, *args, **kwargs):
                return super().__call__(*args, **kwargs)

        mx.random.seed(82)
        h = mx.random.normal((1, 3, 16))
        mx.random.seed(9)
        ref_block = ForwardedBlock(block_args).train()
        mx.eval(ref_block.parameters())
        ref_kv = KVCache()
        ref_val, ref_bgrads = nn.value_and_grad(
            ref_block, lambda m, inp: m(inp, None, ref_kv).square().sum()
        )(ref_block, h)
        mx.eval(ref_val, ref_bgrads)

        mx.random.seed(9)
        ckpt_block = ForwardedBlock(block_args).train()
        mx.eval(ckpt_block.parameters())
        grad_checkpoint(ckpt_block)
        ckpt_kv = KVCache()
        ckpt_val, ckpt_bgrads = nn.value_and_grad(
            ckpt_block, lambda m, inp: m(inp, None, ckpt_kv).square().sum()
        )(ckpt_block, h)
        mx.eval(ckpt_val, ckpt_bgrads)

        self.assertEqual(ckpt_kv.offset, 3)
        self.assertTrue(mx.allclose(ref_val, ckpt_val, atol=1e-5))
        for (k, g_ref), (_, g_ckpt) in zip(
            tree_flatten(ref_bgrads), tree_flatten(ckpt_bgrads)
        ):
            self.assertTrue(mx.allclose(g_ref, g_ckpt, atol=1e-5), k)

        # Varargs wrapper with no cache still checkpoints; list of caches bypasses.
        class VarargsLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(4, 4, bias=False)
                self.calls = 0

            def __call__(self, *args, **kwargs):
                self.calls += 1
                return self.linear(args[0])

        vlayer = VarargsLayer()
        grad_checkpoint(vlayer)
        loss, grads = nn.value_and_grad(vlayer, lambda m, inp: m(inp).sum())(vlayer, x)
        mx.eval(loss, grads)
        self.assertEqual(vlayer.calls, 2)

        vlayer.calls = 0
        loss, grads = nn.value_and_grad(
            vlayer, lambda m, inp: m(inp, [KVCache()]).sum()
        )(vlayer, x)
        mx.eval(loss, grads)
        self.assertEqual(vlayer.calls, 1)

        # End-to-end transformer model with KVCache in train mode.
        tokens = mx.array([[1, 2, 3]], dtype=mx.int32)
        ref_model = self._make_llama(seed=2)
        ref_model.train()
        ref_cache = make_prompt_cache(ref_model)
        ref_loss, ref_grads = nn.value_and_grad(
            ref_model, lambda m, inp: m(inp, cache=ref_cache).sum()
        )(ref_model, tokens)
        mx.eval(ref_loss, ref_grads)

        ckpt_model = self._make_llama(seed=2)
        self._checkpoint_llama_layers(ckpt_model)
        ckpt_model.train()
        ckpt_cache = make_prompt_cache(ckpt_model)
        ckpt_loss, ckpt_grads = nn.value_and_grad(
            ckpt_model, lambda m, inp: m(inp, cache=ckpt_cache).sum()
        )(ckpt_model, tokens)
        mx.eval(ckpt_loss, ckpt_grads)

        self.assertEqual([c.offset for c in ckpt_cache], [3, 3])
        self.assertTrue(mx.allclose(ref_loss, ckpt_loss, atol=1e-5))
        for (k, g_ref), (_, g_ckpt) in zip(
            tree_flatten(ref_grads), tree_flatten(ckpt_grads)
        ):
            self.assertTrue(mx.allclose(g_ref, g_ckpt, atol=1e-5), k)

    def test_grad_checkpoint_preserves_eval_calibration_in_dynamic_quant(self):
        class CalibBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(32, 32, bias=False)
                self.bn = nn.BatchNorm(32)
                self.drop = nn.Dropout(0.5)
                self.calls = 0

            def __call__(self, x):
                self.calls += 1
                return self.drop(self.bn(self.linear(x)))

        class CalibModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = [CalibBlock()]

            def __call__(self, x):
                return self.layers[0](x)

        mx.random.seed(80)
        model = CalibModel()
        data = mx.random.normal((4, 32))
        mx.eval(model.parameters(), data)
        model.eval()

        mx.random.seed(123)
        sens_plain = dict(
            estimate_sensitivities(
                model,
                data,
                low_bits=4,
                low_group_size=32,
                high_bits=8,
                high_group_size=32,
                batch_size=4,
                gradient_checkpoint=False,
            )
        )
        self.assertEqual(mx.abs(model.layers[0].bn.running_mean).max().item(), 0.0)

        mx.random.seed(123)
        sens_ckpt = dict(
            estimate_sensitivities(
                model,
                data,
                low_bits=4,
                low_group_size=32,
                high_bits=8,
                high_group_size=32,
                batch_size=4,
                gradient_checkpoint=True,
            )
        )
        self.assertEqual(mx.abs(model.layers[0].bn.running_mean).max().item(), 0.0)
        self.assertAlmostEqual(
            sens_plain["layers.0.linear"], sens_ckpt["layers.0.linear"], places=5
        )
        # Eval-mode value_and_grad still runs checkpointing (2 calls).
        block = model.layers[0]
        block.calls = 0
        loss, grads = nn.value_and_grad(block, lambda m, inp: m(inp).sum())(block, data)
        mx.eval(loss, grads)
        self.assertEqual(block.calls, 2)
        self.assertEqual(mx.abs(block.bn.running_mean).max().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
