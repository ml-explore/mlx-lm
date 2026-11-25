# Copyright © 2026 Apple Inc.

import copy
import functools
import math
import unittest

import mlx.core as mx

from mlx_lm.cache import (
    KVCache,
    KVCacheHandle,
    LayerCache,
    LayerCacheHandle,
    ModelCache,
    QuantizedEncoding,
    StateCache,
    StateCacheHandle,
)
from mlx_lm.cache.kv.storage import PagedKVStorage
from mlx_lm.models import gemma3n, llama, qwen3_next
from mlx_lm.models.cache import make_prompt_cache

# Small blocks, so that tiny sequences cross block edges.
PAGED = functools.partial(KVCache, block_size=4)


def tiny_llama(sliding_window=4, hidden_size=64):
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=hidden_size,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=64,
        sliding_window=sliding_window,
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


def qwen3_next_layers(model, max_rollback=0, kv=KVCache):
    # Until Qwen3-Next defines its own layer_caches.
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
            layers.append(
                kv(
                    num_heads=heads,
                    key_dim=dim,
                    dtype=mx.float32,
                    max_rollback=max_rollback,
                )
            )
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


def gemma3n_layers(kv=KVCache):
    return [
        kv(num_heads=1, key_dim=16, dtype=mx.float32, window=4),
        kv(num_heads=1, key_dim=16, dtype=mx.float32),
    ]


class Sequences:
    """Checks every sequence against the model run alone. Each prompt is
    prefilled in its own cache and then copied in."""

    def __init__(
        self, test, model, make_layers, make_prefill_layers=None, chunk=8, atol=1e-4
    ):
        self.test = test
        self.model = model
        self.make_prefill_layers = make_prefill_layers or make_layers
        self.chunk = chunk
        self.atol = atol
        self.layers = make_layers()
        self.cache = ModelCache(self.layers)
        self.history = []

    def alone(self, history, new):
        cache = make_prompt_cache(self.model)
        self.model(mx.array(history)[None], cache=cache)
        return self.model(mx.array(new)[None], cache=cache)[0]

    def check(self, logits, new):
        for sequence, tokens in enumerate(new):
            expected = self.alone(self.history[sequence], tokens)
            self.test.assertTrue(
                mx.allclose(logits[sequence], expected, atol=self.atol),
                f"sequence {sequence} differs: {mx.abs(logits[sequence] - expected).max().item()}",
            )

    def add(self, prompt):
        prefill = ModelCache(self.make_prefill_layers())
        prefill.add_sequence()
        for i in range(0, len(prompt), self.chunk):
            chunk = prompt[i : i + self.chunk]
            self.model(mx.array(chunk)[None], cache=prefill.begin(len(chunk)))
        self.history.append(list(prompt))
        return self.cache.add_sequence_from(prefill, 0)

    def decode(self, new):
        logits = self.model(mx.array(new), cache=self.cache.begin(len(new[0])))
        self.check(logits, new)
        for sequence, tokens in enumerate(new):
            self.history[sequence] += tokens

    def rollback(self, num_tokens):
        self.cache.rollback(num_tokens)
        for sequence, n in enumerate(num_tokens):
            if n > 0:
                self.history[sequence] = self.history[sequence][:-n]

    def remove(self, sequences):
        order = self.cache.remove_sequences(sequences)
        self.history = [self.history[old] for old in order]


def tokens(*shape):
    return mx.random.randint(0, 64, shape).tolist()


def check_blocks(test, layers, lengths):
    """Every block of a paged storage is free or in exactly one table, each
    table holds exactly the blocks its sequence needs, and a window's no more
    than it can reach."""
    for layer in layers:
        storage = getattr(layer, "_storage", None)
        if not isinstance(storage, PagedKVStorage):
            continue

        used = [block for table in storage._tables for block in table.blocks]
        all_blocks = list(range(storage._num_blocks))
        test.assertEqual(sorted(used + storage._free), all_blocks)

        block_size = storage._block_size
        for table, length in zip(storage._tables, lengths, strict=True):
            needed = math.ceil(length / block_size) - table.first
            test.assertEqual(len(table.blocks), needed)
            if storage._window is not None:
                reach = storage._window + storage._max_rollback
                test.assertLessEqual(len(table.blocks), reach // block_size + 2)


def write_zeros(cache, num_tokens):
    """A forward over a cache with one KVCache of 1 head and 4 dims."""
    zeros = mx.zeros((cache.num_sequences, 1, num_tokens, 4))
    cache.begin(num_tokens)[0].update_and_fetch(zeros, zeros)


class CountCache(StateCache):
    """A plug-in's cache kind: a counter per sequence."""

    def __init__(self):
        super().__init__([()], [mx.int32])

    def begin(self, span):
        self.write(0, self.read(0) + span.num_tokens)
        return super().begin(span)


class TestCache(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        mx.random.seed(0)
        cls.llama = tiny_llama()
        cls.wide_llama = tiny_llama(sliding_window=600)
        # Heads of 32 dims: the smallest group MLX quantizes.
        cls.quantizable_llama = tiny_llama(hidden_size=128)
        cls.qwen3_next = tiny_qwen3_next()
        cls.gemma3n = tiny_gemma3n()
        mx.eval(
            cls.llama.parameters(),
            cls.wide_llama.parameters(),
            cls.quantizable_llama.parameters(),
            cls.qwen3_next.parameters(),
            cls.gemma3n.parameters(),
        )

    def models(self, max_rollback=0, kv=KVCache):
        """Each test model, with a function that makes its layer caches."""
        return [
            (self.llama, lambda: self.llama.layer_caches(max_rollback, kv=kv)),
            (
                self.qwen3_next,
                lambda: qwen3_next_layers(self.qwen3_next, max_rollback, kv=kv),
            ),
        ]

    def test_default_layer_caches(self):
        layers = self.llama.layer_caches(max_rollback=2)
        self.assertEqual([type(c) for c in layers], [KVCache] * 4)

        cache = ModelCache(layers)
        cache.add_sequence()
        self.llama(mx.array(tokens(1, 10)), cache=cache.begin(10))

        # The sliding layers stop at window + max_rollback slots; the others
        # grow in chunks of 256.
        shapes = [c.state[0].shape for c in layers]
        self.assertEqual(
            shapes, [(1, 2, 256, 16), (1, 2, 6, 16), (1, 2, 6, 16), (1, 2, 256, 16)]
        )
        self.assertEqual(layers[1].state[0].dtype, mx.float32)

    def test_state_arrays(self):
        layers = qwen3_next_layers(self.qwen3_next)
        self.assertEqual([type(c) for c in layers], [StateCache] * 3 + [KVCache])
        cache = ModelCache(layers)
        cache.add_sequence()
        conv, state = layers[0].state
        self.assertEqual((conv.shape, state.shape), ((1, 2, 96), (1, 2, 16, 16)))
        self.assertFalse(mx.any(state).item())

    def test_sequences_match_alone(self):
        for model, make_layers in self.models():
            sequences = Sequences(self, model, make_layers)
            for n in (5, 3, 7):
                sequences.add(tokens(n))
            for _ in range(12):  # the window rings wrap
                sequences.decode(tokens(3, 1))

    def test_one_sequence_has_the_fast_mask(self):
        cache = ModelCache(self.llama.layer_caches())
        cache.add_sequence()
        handles = cache.begin(3)
        self.assertEqual(handles[0].make_mask(3), "causal")
        self.assertEqual(handles[1].make_mask(3, window_size=4), "causal")
        self.llama(mx.array(tokens(1, 3)), cache=handles)
        self.assertIsNone(cache.begin(1)[0].make_mask(1))

    def test_rollback(self):
        sequences = Sequences(
            self, self.llama, lambda: self.llama.layer_caches(max_rollback=3)
        )
        for n in (6, 2, 4):
            sequences.add(tokens(n))
        for _ in range(10):  # the window rings wrap
            sequences.decode(tokens(3, 1))
        for drop in ([2, 0, 3], [0, 0, 0], [1, 3, 0]):
            sequences.decode(tokens(3, 3))
            sequences.rollback(drop)
            sequences.decode(tokens(3, 1))

    def test_large_window_forwards(self):
        # Forwards larger than max_rollback + 1, before and after the rings wrap.
        sequences = Sequences(
            self, self.llama, lambda: self.llama.layer_caches(max_rollback=1)
        )
        for n in (5, 2, 9):
            sequences.add(tokens(n))
        for _ in range(3):
            sequences.decode(tokens(3, 6))
            sequences.decode(tokens(3, 1))
        # The rings of 4 + 1 slots wrapped.
        self.assertGreater(min(sequences.cache.lengths), 5)

    def test_rollback_limits(self):
        cache = ModelCache(self.llama.layer_caches(max_rollback=2))
        cache.add_sequence()
        cache.begin(4)
        with self.assertRaises(ValueError):
            cache.rollback([3])  # more than max_rollback below the longest
        cache.rollback([2])
        with self.assertRaises(ValueError):
            cache.rollback([1])  # 3 below the longest the sequence has been
        cache.begin(1)
        cache.rollback([1])
        for counts in ([-1], [4]):
            with self.assertRaises(ValueError):
                cache.rollback(counts)

    def test_full_attention_rolls_back_freely(self):
        cache = ModelCache([KVCache(num_heads=1, key_dim=4, dtype=mx.float32)])
        cache.add_sequence()
        cache.begin(10)
        cache.rollback([9])
        self.assertEqual(cache.lengths, (1,))

    def test_state_refuses_rollback(self):
        sequences = Sequences(
            self,
            self.qwen3_next,
            lambda: qwen3_next_layers(self.qwen3_next, max_rollback=2),
        )
        for n in (4, 5):
            sequences.add(tokens(n))
        sequences.decode(tokens(2, 2))
        with self.assertRaises(ValueError):
            sequences.rollback([1, 0])  # no history to go back to
        sequences.rollback([0, 0])
        sequences.decode(tokens(2, 1))  # the refused rollback changed nothing

    def test_remove_and_add(self):
        for model, make_layers in self.models():
            sequences = Sequences(self, model, make_layers)
            for n in (5, 3, 7, 2):
                sequences.add(tokens(n))
            sequences.decode(tokens(4, 1))
            sequences.remove([1])
            sequences.decode(tokens(3, 1))
            sequences.add(tokens(6))
            sequences.decode(tokens(4, 1))
            sequences.remove([0, 3])
            sequences.decode(tokens(2, 1))

    def test_shared_layers(self):
        sequences = Sequences(self, self.gemma3n, gemma3n_layers)
        for n in (5, 3):
            sequences.add(tokens(n))
        for _ in range(10):
            sequences.decode(tokens(2, 1))

    def test_layer_with_two_caches(self):
        attention = KVCache(num_heads=1, key_dim=8, dtype=mx.float32)
        recurrent = StateCache(((4,),), (mx.float32,))
        cache = ModelCache([(attention, recurrent)])
        for _ in range(3):
            cache.add_sequence()

        handles = cache.begin(2)
        attention_handle, state_handle = handles[0]
        self.assertIsInstance(attention_handle, KVCacheHandle)
        self.assertIsInstance(state_handle, StateCacheHandle)
        for handle in handles[0]:
            self.assertIsInstance(handle, LayerCacheHandle)

        attention_handle.update_and_fetch(mx.ones((3, 1, 2, 8)), mx.ones((3, 1, 2, 8)))
        state_handle[0] = mx.arange(3, dtype=mx.float32)[:, None] * mx.ones((3, 4))

        self.assertEqual(cache.remove_sequences([0]), (2, 1))
        self.assertTrue(mx.array_equal(recurrent.state[0][0], 2 * mx.ones(4)))
        self.assertEqual(cache.lengths, (2, 2))

    def test_writes_are_checked(self):
        state = StateCache(((2, 96), (2, 16, 16)), (mx.float32, mx.float32))
        cache = ModelCache([KVCache(num_heads=2, key_dim=8, dtype=mx.float32), state])
        cache.add_sequence()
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

        for wrong in (mx.zeros((1, 2, 2, 8)), mx.zeros((2, 2, 1, 8))):
            with self.assertRaises(ValueError):
                handles[0].update_and_fetch(wrong, wrong)  # 1 token, 1 sequence

        with self.assertRaises(ValueError):
            # The recurrent state is 2 x 16 x 16.
            handles[1][1] = mx.zeros((1, 2, 16, 8))

    def test_plugin_cache_kind(self):
        counts = CountCache()
        cache = ModelCache([counts])
        for _ in range(3):
            cache.add_sequence()
        cache.begin(2)

        other = ModelCache([CountCache()])
        other.add_sequence()
        other.begin(5)
        cache.add_sequence_from(other, 0)
        self.assertEqual(counts.state[0].tolist(), [2, 2, 2, 5])

        self.assertEqual(cache.remove_sequences([0]), (3, 1, 2))
        self.assertEqual(counts.state[0].tolist(), [5, 2, 2])
        with self.assertRaises(ValueError):
            cache.rollback([1, 0, 0])  # a cache with no history refuses a rollback

    def test_layer_cache_is_abstract(self):
        class Incomplete(LayerCache):
            def add_sequence(self, sequence):
                pass

        with self.assertRaises(TypeError):
            Incomplete()  # begin, can_rollback, copy_sequence, ... are missing

    def test_refusals(self):
        cache = ModelCache(self.llama.layer_caches())
        with self.assertRaises(ValueError):
            cache.begin(1)  # no sequences

        cache.add_sequence()
        cache.add_sequence()
        with self.assertRaises(ValueError):
            cache.begin(0)

        handles = cache.begin(2)
        self.assertIsInstance(handles[0], KVCacheHandle)
        with self.assertRaises(ValueError):
            handles[0].make_mask(3)  # the forward adds 2 tokens
        with self.assertRaises(ValueError):
            handles[1].make_mask(2, window_size=8)  # the model and cache disagree
        with self.assertRaises(ValueError):
            handles[0].keys_and_values()  # nothing written yet

        with self.assertRaises(ValueError):
            cache.rollback([1])  # one count per sequence
        for sequences in ([-1], [2]):
            with self.assertRaises(ValueError):
                cache.remove_sequences(sequences)

        self.assertEqual(cache.lengths, (2, 2))

    def test_copy_refusals(self):
        cache = ModelCache(
            [KVCache(num_heads=1, key_dim=4, dtype=mx.float32, window=4)]
        )
        cache.add_sequence()

        others = (
            ModelCache([StateCache([(4,)], [mx.float32])]),  # another kind
            ModelCache(
                [
                    KVCache(
                        num_heads=1,
                        key_dim=4,
                        dtype=mx.float32,
                        window=4,
                        max_rollback=2,
                    )
                ]
            ),
            ModelCache(
                [KVCache(num_heads=2, key_dim=4, dtype=mx.float32, window=4)]
            ),  # other heads
            ModelCache([KVCache(num_heads=1, key_dim=4, dtype=mx.float32, window=4)]),
        )
        for other in others:
            other.add_sequence()

        for other, sequence in zip(others, (0, 0, 0, 1), strict=True):
            with self.assertRaises(ValueError):
                cache.add_sequence_from(other, sequence)
        self.assertEqual(cache.num_sequences, 1)  # the refused copies changed nothing

    def test_deep_copy(self):
        cache = ModelCache(qwen3_next_layers(self.qwen3_next))
        cache.add_sequence()
        self.qwen3_next(mx.array(tokens(1, 3)), cache=cache.begin(3))

        clone = copy.deepcopy(cache)
        self.qwen3_next(mx.array(tokens(1, 1)), cache=clone.begin(1))
        self.assertEqual((cache.lengths, clone.lengths), ((3,), (4,)))

    def test_quantized_keys_and_values(self):
        model = self.quantizable_llama
        kv = functools.partial(
            KVCache, encoding=QuantizedEncoding(bits=8, group_size=32)
        )
        sequences = Sequences(self, model, lambda: model.layer_caches(kv=kv), atol=0.05)
        for n in (5, 3, 7):
            sequences.add(tokens(n))
        for _ in range(6):  # the rings wrap
            sequences.decode(tokens(3, 1))

        full = KVCache(num_heads=2, key_dim=32, dtype=mx.float32)
        quantized = kv(num_heads=2, key_dim=32, dtype=mx.float32)
        for layer in (full, quantized):
            cache = ModelCache([layer])
            cache.add_sequence()
            x = mx.random.normal((1, 2, 300, 32))
            cache.begin(300)[0].update_and_fetch(x, x)
        self.assertLess(3 * quantized.nbytes, full.nbytes)

    def test_copies_encode(self):
        prefill = ModelCache([KVCache(num_heads=1, key_dim=32, dtype=mx.float32)])
        prefill.add_sequence()
        keys = mx.random.normal((1, 1, 5, 32))
        prefill.begin(5)[0].update_and_fetch(keys, keys)

        encoding = QuantizedEncoding(bits=8, group_size=32)
        target = KVCache(num_heads=1, key_dim=32, dtype=mx.float32, encoding=encoding)
        batch = ModelCache([target])
        batch.add_sequence_from(prefill, 0)

        packed, scales, biases = target.state[:3]
        self.assertEqual(packed.dtype, mx.uint32)
        restored = mx.dequantize(packed, scales, biases, group_size=32, bits=8)
        restored = restored[:, :, :5]
        self.assertTrue(mx.allclose(restored, keys, atol=0.05))

    def test_storage_grows_and_shrinks(self):
        layer = KVCache(num_heads=1, key_dim=4, dtype=mx.float32)
        cache = ModelCache([layer])
        for _ in range(8):
            cache.add_sequence()

        # One entry per sequence, and slots in chunks of 256.
        self.assertEqual(layer.state[0].shape, (8, 1, 0, 4))
        write_zeros(cache, 1000)
        self.assertEqual(layer.state[0].shape, (8, 1, 1024, 4))

        # Sequences that leave take their entries along; the slots shrink once
        # less than half of them is in use.
        cache.remove_sequences(list(range(1, 8)))
        self.assertEqual(layer.state[0].shape, (1, 1, 1024, 4))
        cache.rollback([999])
        write_zeros(cache, 1)
        self.assertEqual(layer.state[0].shape, (1, 1, 256, 4))

    def test_rings_grow_and_shrink(self):
        model = self.wide_llama  # windows of 600
        sequences = Sequences(self, model, model.layer_caches, chunk=256)
        for n in (1000, 5, 7):
            sequences.add(tokens(n))
        ring = sequences.layers[1]
        self.assertEqual(ring.state[0].shape, (3, 2, 600, 16))  # the long one wrapped
        sequences.decode(tokens(3, 1))

        sequences.remove([0])
        sequences.decode(tokens(2, 1))  # the short ones need one chunk
        self.assertEqual(ring.state[0].shape, (2, 2, 256, 16))

    def test_shrinking_keeps_the_data(self):
        sequences = Sequences(self, self.llama, self.llama.layer_caches, chunk=128)
        for n in (600, 5, 7):
            sequences.add(tokens(n))

        sequences.decode(tokens(3, 1))
        sequences.remove([0])
        sequences.decode(tokens(2, 1))  # the slots shrink from 768 to 256

        self.assertEqual(sequences.layers[0].state[0].shape, (2, 2, 256, 16))

    def test_paged_matches_alone(self):
        dense = self.models()
        paged = self.models(kv=PAGED)
        for (model, make_layers), (_, make_prefill_layers) in zip(
            paged, dense, strict=True
        ):
            sequences = Sequences(
                self, model, make_layers, make_prefill_layers=make_prefill_layers
            )
            for n in (5, 3, 7, 2):
                sequences.add(tokens(n))
            for _ in range(10):  # the windows drop blocks
                sequences.decode(tokens(4, 1))
                check_blocks(self, sequences.layers, sequences.cache.lengths)

            sequences.remove([1])
            sequences.decode(tokens(3, 1))
            sequences.add(tokens(6))
            sequences.decode(tokens(4, 3))
            sequences.remove([0, 3])
            sequences.decode(tokens(2, 1))
            check_blocks(self, sequences.layers, sequences.cache.lengths)

    def test_paged_rollback(self):
        model = self.llama
        sequences = Sequences(
            self,
            model,
            lambda: model.layer_caches(max_rollback=3, kv=PAGED),
            make_prefill_layers=lambda: model.layer_caches(max_rollback=3),
        )
        for n in (6, 2, 4):
            sequences.add(tokens(n))
        for _ in range(10):
            sequences.decode(tokens(3, 1))

        for drop in ([2, 0, 3], [0, 0, 0], [1, 3, 0]):
            sequences.decode(tokens(3, 3))
            sequences.rollback(drop)
            sequences.decode(tokens(3, 1))
            check_blocks(self, sequences.layers, sequences.cache.lengths)

    def test_paged_shared_layers(self):
        sequences = Sequences(
            self,
            self.gemma3n,
            lambda: gemma3n_layers(PAGED),
            make_prefill_layers=gemma3n_layers,
        )
        for n in (5, 3):
            sequences.add(tokens(n))
        for _ in range(10):
            sequences.decode(tokens(2, 1))

    def test_paged_copies_out(self):
        model = self.llama
        batch = Sequences(
            self,
            model,
            lambda: model.layer_caches(kv=PAGED),
            make_prefill_layers=model.layer_caches,
        )
        for n in (9, 4):
            batch.add(tokens(n))
        batch.decode(tokens(2, 3))

        # A sequence copied out of the paged batch carries on in a dense cache.
        alone = Sequences(self, model, model.layer_caches)
        alone.cache.add_sequence_from(batch.cache, 1)
        alone.history.append(batch.history[1])
        alone.decode(tokens(1, 2))

    def test_paged_holds_only_what_is_needed(self):
        layer = KVCache(num_heads=1, key_dim=4, dtype=mx.float32, block_size=16)
        cache = ModelCache([layer])
        for _ in range(8):
            cache.add_sequence()
        write_zeros(cache, 128)

        bytes_per_token = 2 * 4 * 4  # keys and values of one head of 4 floats
        self.assertEqual(layer.nbytes, 8 * 128 * bytes_per_token)

        # Most of the pool is free once 7 leave: it shrinks to the one left.
        cache.remove_sequences(list(range(1, 8)))
        self.assertEqual(layer.nbytes, 128 * bytes_per_token)

    def test_paged_quantized(self):
        model = self.quantizable_llama
        encoding = QuantizedEncoding(bits=8, group_size=32)
        kv = functools.partial(KVCache, encoding=encoding, block_size=4)
        sequences = Sequences(
            self,
            model,
            lambda: model.layer_caches(kv=kv),
            make_prefill_layers=model.layer_caches,
            atol=0.05,
        )
        for n in (5, 3, 7):
            sequences.add(tokens(n))
        for _ in range(6):
            sequences.decode(tokens(3, 1))


if __name__ == "__main__":
    unittest.main()
