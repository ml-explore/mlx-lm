# Copyright © 2026 Apple Inc.

import unittest

import mlx.core as mx

from mlx_lm.cache import (
    KVCache,
    KVHandle,
    LayerCache,
    ModelCache,
    StateCache,
)
from mlx_lm.models import gemma3n, llama, qwen3_next
from mlx_lm.models.cache import make_prompt_cache


def tiny_llama():
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=64,
        sliding_window=4,
        layer_types=[
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
    )
    return llama.Model(args)


def tiny_qwen3_next():
    args = qwen3_next.ModelArgs(
        model_type="qwen3_next",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        linear_num_value_heads=2,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=3,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        shared_expert_intermediate_size=64,
        mlp_only_layers=[0],
        moe_intermediate_size=64,
        rms_norm_eps=1e-5,
        head_dim=16,
        rope_theta=1000.0,
        partial_rotary_factor=0.5,
        max_position_embeddings=1000,
    )
    return qwen3_next.Model(args)


def qwen3_next_layers(model, max_rollback=0):
    # Until Qwen3-Next defines its own: a GDN layer keeps its conv window and
    # its recurrent state, an attention layer its keys and values.
    args = model.args
    key_dim = args.linear_num_key_heads * args.linear_key_head_dim
    value_dim = args.linear_num_value_heads * args.linear_value_head_dim
    conv = (args.linear_conv_kernel_dim - 1, 2 * key_dim + value_dim)
    state = (
        args.linear_num_value_heads,
        args.linear_value_head_dim,
        args.linear_key_head_dim,
    )
    layers = []
    for layer in model.layers:
        if layer.is_linear:
            layers.append(StateCache((conv, state), (mx.float32, mx.float32)))
        else:
            heads, dim = args.num_key_value_heads, args.head_dim
            layers.append(KVCache(heads, dim, mx.float32, max_rollback=max_rollback))
    return layers


def tiny_gemma3n():
    # Layers 2 and 3 reuse the keys and values of layers 0 and 1.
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
            "sliding_window": 4,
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
    return gemma3n.Model(args)


def gemma3n_layers():
    # An entry for each of the two layers that compute keys and values.
    return [KVCache(1, 16, mx.float32, window=4), KVCache(1, 16, mx.float32)]


class Rows:
    """Drives a ModelCache and checks every row against the model run alone."""

    def __init__(self, test, model, layers, chunk=8):
        self.test = test
        self.model = model
        self.chunk = chunk
        self.cache = ModelCache(layers)
        self.history = []

    def alone(self, history, new):
        cache = make_prompt_cache(self.model)
        self.model(mx.array(history)[None], cache=cache)
        return self.model(mx.array(new)[None], cache=cache)[0]

    def check(self, logits, new):
        for row, tokens in enumerate(new):
            expected = self.alone(self.history[row], tokens)
            self.test.assertTrue(
                mx.allclose(logits[row], expected, atol=1e-4),
                f"row {row} differs: {mx.abs(logits[row] - expected).max().item()}",
            )

    def add(self, prompt):
        row = self.cache.add_row()
        for i in range(0, len(prompt), self.chunk):
            chunk = prompt[i : i + self.chunk]
            handles = self.cache.begin(len(chunk), row=row)
            self.model(mx.array(chunk)[None], cache=handles)
        self.history.append(list(prompt))
        return row

    def decode(self, new):
        logits = self.model(mx.array(new), cache=self.cache.begin(len(new[0])))
        self.check(logits, new)
        for row, tokens in enumerate(new):
            self.history[row] += tokens

    def rollback(self, num_tokens):
        self.cache.rollback(num_tokens)
        for row, n in enumerate(num_tokens):
            if n > 0:
                self.history[row] = self.history[row][:-n]

    def remove(self, rows):
        order = self.cache.remove_rows(rows)
        self.history = [self.history[old] for old in order]


def tokens(*shape):
    return mx.random.randint(0, 64, shape).tolist()


class CountCache(StateCache):
    """A plug-in's own cache kind: one counter per row, kept like a state."""

    def __init__(self):
        super().__init__([()], [mx.int32])

    def begin(self, forward):
        counts = self.states[0]
        counts[forward.rows] = counts[forward.rows] + forward.num_tokens
        return super().begin(forward)


class TestCache(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        mx.random.seed(0)
        cls.llama = tiny_llama()
        cls.qwen3_next = tiny_qwen3_next()
        cls.gemma3n = tiny_gemma3n()
        mx.eval(
            cls.llama.parameters(),
            cls.qwen3_next.parameters(),
            cls.gemma3n.parameters(),
        )

    def models(self, max_rollback=0):
        """Each test model with fresh caches."""
        return [
            (self.llama, self.llama.layer_caches(max_rollback)),
            (self.qwen3_next, qwen3_next_layers(self.qwen3_next, max_rollback)),
        ]

    def test_default_layer_caches(self):
        layers = self.llama.layer_caches(max_rollback=2)
        self.assertEqual([type(c) for c in layers], [KVCache] * 4)
        self.assertEqual([c.window for c in layers], [None, 4, 4, None])
        self.assertEqual([c.ring_size for c in layers], [None, 6, 6, None])
        keys = layers[1].keys
        self.assertEqual((keys.shape, keys.dtype), ((0, 2, 6, 16), mx.float32))

    def test_state_arrays(self):
        cache = ModelCache(qwen3_next_layers(self.qwen3_next))
        self.assertEqual([type(c) for c in cache.layers], [StateCache] * 3 + [KVCache])
        cache.add_row()
        conv, state = cache.layers[0].states
        self.assertEqual((conv.shape, state.shape), ((1, 2, 96), (1, 2, 16, 16)))
        self.assertFalse(mx.any(state).item())

    def test_rows_match_alone(self):
        for model, layers in self.models():
            rows = Rows(self, model, layers)
            for n in (5, 3, 7):
                rows.add(tokens(n))
            for _ in range(12):  # the window rings wrap
                rows.decode(tokens(3, 1))

    def test_one_row_has_the_fast_mask(self):
        cache = ModelCache(self.llama.layer_caches())
        cache.add_row()
        handles = cache.begin(3, row=0)
        self.assertEqual(handles[0].make_mask(3), "causal")
        self.assertEqual(handles[1].make_mask(3, window_size=4), "causal")
        self.llama(mx.array(tokens(1, 3)), cache=handles)
        self.assertIsNone(cache.begin(1)[0].make_mask(1))

    def test_rollback(self):
        rows = Rows(self, self.llama, self.llama.layer_caches(max_rollback=3))
        for n in (6, 2, 4):
            rows.add(tokens(n))
        for _ in range(10):  # the window rings wrap
            rows.decode(tokens(3, 1))
        for drop in ([2, 0, 3], [0, 0, 0], [1, 3, 0]):
            rows.decode(tokens(3, 3))
            rows.rollback(drop)
            rows.decode(tokens(3, 1))

    def test_large_window_forwards(self):
        # Forwards larger than max_rollback + 1 attend over the ordered view,
        # here with rows of different histories, before and after the rings wrap.
        layers = self.llama.layer_caches(max_rollback=1)
        rows = Rows(self, self.llama, layers)
        for n in (5, 2, 9):
            rows.add(tokens(n))
        for _ in range(3):
            rows.decode(tokens(3, 6))
            rows.decode(tokens(3, 1))
        self.assertGreater(min(rows.cache.lengths), layers[1].ring_size)  # wrapped

    def test_rollback_limits(self):
        cache = ModelCache(self.llama.layer_caches(max_rollback=2))
        cache.add_row()
        cache.begin(4)
        with self.assertRaises(ValueError):
            cache.rollback([3])  # more than max_rollback below the longest
        cache.rollback([2])
        with self.assertRaises(ValueError):
            cache.rollback([1])  # 3 below the longest the row has been
        cache.begin(1)
        cache.rollback([1])
        for counts in ([-1], [4]):
            with self.assertRaises(ValueError):
                cache.rollback(counts)

    def test_full_attention_rolls_back_freely(self):
        cache = ModelCache([KVCache(1, 4, mx.float32)])
        cache.add_row()
        cache.begin(10)
        cache.rollback([9])
        self.assertEqual(cache.lengths, [1])

    def test_state_refuses_rollback(self):
        layers = qwen3_next_layers(self.qwen3_next, max_rollback=2)
        rows = Rows(self, self.qwen3_next, layers)
        for n in (4, 5):
            rows.add(tokens(n))
        rows.decode(tokens(2, 2))
        with self.assertRaises(ValueError):
            rows.rollback([1, 0])  # no history to go back to
        rows.rollback([0, 0])
        rows.decode(tokens(2, 1))  # the refused rollback changed nothing

    def test_remove_and_add(self):
        for model, layers in self.models():
            rows = Rows(self, model, layers)
            for n in (5, 3, 7, 2):
                rows.add(tokens(n))
            rows.decode(tokens(4, 1))
            rows.remove([1])
            rows.decode(tokens(3, 1))
            rows.add(tokens(6))
            rows.decode(tokens(4, 1))
            rows.remove([0, 3])
            rows.decode(tokens(2, 1))

    def test_shared_layers(self):
        rows = Rows(self, self.gemma3n, gemma3n_layers())
        for n in (5, 3):
            rows.add(tokens(n))
        for _ in range(10):
            rows.decode(tokens(2, 1))

    def test_layer_with_two_caches(self):
        attention = KVCache(1, 8, mx.float32)
        state = StateCache(((4,),), (mx.float32,))
        cache = ModelCache([(attention, state)])
        for _ in range(3):
            cache.add_row()
        handles = cache.begin(2)
        attention_handle, state_handle = handles[0]
        self.assertIs(attention_handle.cache, attention)
        attention_handle.update_and_fetch(mx.ones((3, 1, 2, 8)), mx.ones((3, 1, 2, 8)))
        state_handle[0] = mx.arange(3, dtype=mx.float32)[:, None] * mx.ones((3, 4))
        self.assertEqual(cache.remove_rows([0]), [2, 1])
        self.assertTrue(mx.array_equal(state.states[0][0], 2 * mx.ones(4)))
        self.assertEqual(cache.lengths, [2, 2])

    def test_writes_are_checked(self):
        state = StateCache(((2, 96), (2, 16, 16)), (mx.float32, mx.float32))
        cache = ModelCache([KVCache(2, 8, mx.float32), state])
        cache.add_row()
        handles = cache.begin(1)
        good = mx.zeros((1, 2, 1, 8))
        bad_keys = (
            mx.zeros((1, 3, 1, 8)),
            mx.zeros((1, 2, 1, 4)),
            good.astype(mx.float16),
        )
        for keys in bad_keys:
            with self.assertRaises(ValueError):
                handles[0].update_and_fetch(keys, good)
        two_tokens = mx.zeros((1, 2, 2, 8))
        with self.assertRaises(ValueError):
            handles[0].update_and_fetch(two_tokens, two_tokens)  # the forward adds 1
        with self.assertRaises(ValueError):
            handles[1][1] = mx.zeros(
                (1, 2, 16, 8)
            )  # the recurrent state is 2 x 16 x 16

    def test_plugin_cache_kind(self):
        counts = CountCache()
        cache = ModelCache([counts, KVCache(1, 4, mx.float32)])
        for _ in range(3):
            cache.add_row()
        cache.begin(2)
        cache.begin(1, row=1)
        self.assertEqual(counts.states[0].tolist(), [2, 3, 2])
        self.assertEqual(cache.remove_rows([0]), [2, 1])
        self.assertEqual(counts.states[0].tolist(), [2, 3])
        with self.assertRaises(ValueError):
            cache.rollback([1, 0])  # a cache with no history refuses a rollback

    def test_layer_cache_is_abstract(self):
        class Incomplete(LayerCache):
            def add_row(self, row):
                pass

        with self.assertRaises(TypeError):
            Incomplete()  # begin, check_rollback, keep_rows and nbytes are missing

    def test_refusals(self):
        cache = ModelCache(self.llama.layer_caches())
        with self.assertRaises(ValueError):
            cache.begin(1)  # no rows
        cache.add_row()
        cache.add_row()
        for num_tokens, row in ((0, None), (1, 2), (1, -1)):
            with self.assertRaises(ValueError):
                cache.begin(num_tokens, row=row)
        handles = cache.begin(2, row=0)
        self.assertIsInstance(handles[0], KVHandle)
        with self.assertRaises(ValueError):
            handles[0].make_mask(3)  # the forward adds 2 tokens
        with self.assertRaises(ValueError):
            handles[1].make_mask(2, window_size=8)  # the model and cache disagree
        with self.assertRaises(ValueError):
            handles[0].keys_and_values()  # nothing written yet
        with self.assertRaises(ValueError):
            cache.rollback([1])  # one count per row
        self.assertEqual(cache.lengths, [2, 0])


if __name__ == "__main__":
    unittest.main()
