# Copyright © 2026 Apple Inc.

import copy
import dataclasses
import functools
import io
import math
import os
import tempfile
import unittest
from typing import Callable, Sequence

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.cache import (
    DenseTokenStorage,
    Encoding,
    EncodingPolicy,
    IdentityEncoding,
    KeyCache,
    KVCache,
    KVCacheHandle,
    LayerCache,
    LayerCacheHandle,
    LayerEntry,
    ModelCache,
    PagedTokenStorage,
    PrefixCache,
    QuantizedEncoding,
    RawKVCache,
    ShapeDtype,
    StateCache,
    StateCacheHandle,
    StoredTokens,
    TokenStorageFactory,
    TransientTokenStorage,
    load_sequence,
    read_metadata,
    save_sequence,
)
from mlx_lm.models import cache as legacy_cache
from mlx_lm.models import gemma3n, llama, qwen3_next

# Small blocks, so that tiny sequences cross block edges.
BLOCK_SIZE = 4


def token_storage_for(
    *,
    max_rollback: int = 0,
    block_size: int | None = None,
    encoding: Encoding = IdentityEncoding(),
) -> TokenStorageFactory:
    """Dense storage, or paged storage when given a block size, with keys and
    values in ``encoding``."""
    encoding_policy = EncodingPolicy(encoding)
    if block_size is None:
        return functools.partial(
            DenseTokenStorage,
            max_rollback=max_rollback,
            encoding_policy=encoding_policy,
        )
    return functools.partial(
        PagedTokenStorage,
        block_size=block_size,
        max_rollback=max_rollback,
        encoding_policy=encoding_policy,
    )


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


def full_attention_llama(hidden_size=64):
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=hidden_size,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=64,
    )
    return llama.Model(args)


def llama_layers(
    model: nn.Module,
    *,
    max_rollback: int = 0,
    block_size: int | None = None,
    encoding: Encoding = IdentityEncoding(),
) -> list[LayerEntry]:
    """The caches of tiny_llama, with the storage and encoding a test asks for."""
    token_storage = token_storage_for(
        max_rollback=max_rollback, block_size=block_size, encoding=encoding
    )
    layers: list[LayerEntry] = []
    for layer in model.layers:
        window = None
        if layer.use_sliding:
            window = model.model.sliding_window

        attention = layer.self_attn
        layers.append(
            KVCache(
                num_heads=attention.n_kv_heads,
                key_dim=attention.head_dim,
                dtype=mx.float32,
                window=window,
                token_storage=token_storage,
            )
        )
    return layers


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


def qwen3_next_layers(
    model: nn.Module, *, max_rollback: int = 0, block_size: int | None = None
) -> list[LayerEntry]:
    """The caches of tiny_qwen3_next, with the storage a test asks for."""
    token_storage = token_storage_for(max_rollback=max_rollback, block_size=block_size)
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
            layers.append(
                StateCache(
                    (
                        ShapeDtype(conv, dtype=mx.float32),
                        ShapeDtype(state, dtype=mx.float32),
                    )
                )
            )
        else:
            heads, dim = args.num_key_value_heads, args.head_dim
            layers.append(
                KVCache(
                    num_heads=heads,
                    key_dim=dim,
                    dtype=mx.float32,
                    token_storage=token_storage,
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


def gemma3n_layers(*, block_size: int | None = None) -> list[LayerEntry]:
    """The caches of tiny_gemma3n, with the storage a test asks for."""
    token_storage = token_storage_for(block_size=block_size)
    return [
        KVCache(
            num_heads=1,
            key_dim=16,
            dtype=mx.float32,
            window=4,
            token_storage=token_storage,
        ),
        KVCache(num_heads=1, key_dim=16, dtype=mx.float32, token_storage=token_storage),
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
        cache = legacy_cache.make_prompt_cache(self.model)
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
        self.history.append(list(prompt))
        return self.cache.copy_sequence_from(self.prefilled(prompt), sequence=0)

    def replace(self, sequence, prompt):
        self.history[sequence] = list(prompt)
        prefill = self.prefilled(prompt)
        self.cache.replace_sequences((sequence,), source=prefill, sequences=(0,))

    def copy_within(self, targets, *, sources):
        """Replace each of ``targets`` with a copy of the sequence in the same
        place of ``sources``, in the same cache."""
        self.cache.replace_sequences(targets, source=self.cache, sequences=sources)
        copies = [list(self.history[source]) for source in sources]
        for target, history in zip(targets, copies, strict=True):
            self.history[target] = history

    def decode(self, new):
        logits = self.model(
            mx.array(new), cache=self.cache.allocate_tokens(num_tokens=len(new[0]))
        )
        self.check(logits, new)
        for sequence, tokens in enumerate(new):
            self.history[sequence] += tokens

    def rollback(self, num_tokens):
        self.cache.rollback(num_tokens)
        for sequence, n in enumerate(num_tokens):
            if n > 0:
                self.history[sequence] = self.history[sequence][:-n]

    def remove(self, sequences):
        order = self.cache.free_sequences(sequences)
        self.history = [self.history[old] for old in order]

    def prefilled(self, prompt):
        """A cache of one sequence holding ``prompt``, prefilled in chunks."""
        prefill = ModelCache(self.make_prefill_layers())
        prefill.allocate_sequence()
        for i in range(0, len(prompt), self.chunk):
            chunk = prompt[i : i + self.chunk]
            self.model(
                mx.array(chunk)[None],
                cache=prefill.allocate_tokens(num_tokens=len(chunk)),
            )
        return prefill


def tokens(*shape):
    return mx.random.randint(0, 64, shape).tolist()


def check_blocks(test, layers, lengths):
    """Every block of a paged storage is free or in exactly one table, each
    table holds exactly the blocks its sequence needs, and a window's no more
    than it can reach."""
    storages = [layer.storage for layer in layers]
    for storage in storages:
        if not isinstance(storage, PagedTokenStorage):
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
    """A forward over a cache of KVCaches of 1 head and 4 dims."""
    zeros = mx.zeros((cache.num_sequences, 1, num_tokens, 4))
    for handle in cache.allocate_tokens(num_tokens=num_tokens):
        handle.update_and_fetch(zeros, zeros)


class CountCache(StateCache):
    """A plug-in's cache kind: a counter per sequence."""

    def __init__(self):
        super().__init__([ShapeDtype((), dtype=mx.int32)])

    def handle(self, *, starts, num_tokens, offset, positions):
        handle = super().handle(
            starts=starts, num_tokens=num_tokens, offset=offset, positions=positions
        )
        handle[0] = handle[0] + num_tokens
        return handle


# What a join or a leave may leave for the next forward to evaluate: a few
# operations for each array of a tiny model's cache.
GRAPH_LIMIT = 64


def held_arrays(value: object) -> list[mx.array]:
    """The arrays ``value`` holds, metadata included: through lists, tuples and
    dicts, and the attributes of the cache package's objects."""
    if isinstance(value, mx.array):
        return [value]
    if isinstance(value, (list, tuple)):
        children = value
    elif isinstance(value, dict):
        children = value.values()
    elif type(value).__module__.startswith("mlx_lm.cache"):
        children = vars(value).values()
    else:
        return []
    return [array for child in children for array in held_arrays(child)]


def reference_attention(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    *,
    start: int,
    window: int | None,
    num_sinks: int,
) -> mx.array:
    """One sequence's attention from ``start`` over all its keys and values so
    far, [tokens, width]: a query sees each key before it that is in its window
    or a sink."""
    query_positions = (start + mx.arange(queries.shape[0]))[:, None]
    key_positions = mx.arange(keys.shape[0])[None]
    seen = key_positions <= query_positions
    if window is not None:
        in_window = key_positions > query_positions - window
        seen = seen & (in_window | (key_positions < num_sinks))
    scores = mx.where(seen, queries @ keys.T, -mx.inf)
    return mx.softmax(scores, axis=-1) @ values


def graph_size(arrays: Sequence[mx.array]) -> int:
    """The unevaluated operations the arrays depend on."""
    output = io.StringIO()
    mx.export_to_dot(output, *arrays)
    return output.getvalue().count("shape=rectangle")


@dataclasses.dataclass(frozen=True)
class Request:
    """A prompt and the tokens after it. The request joins the decoding batch at
    ``join_step`` with its last prompt token, and feeds one token a step."""

    tokens: tuple[int, ...]
    prompt_length: int
    join_step: int

    @property
    def leave_step(self) -> int:
        """The step that feeds the last token."""
        return self.join_step + len(self.tokens) - self.prompt_length

    def token_at(self, step: int) -> int:
        return self.tokens[self.prompt_length - 1 + step - self.join_step]


def own_layers(model: nn.Module) -> list[LayerEntry]:
    return model.layer_caches(dtype=mx.float32, token_storage=DenseTokenStorage)


def log_probabilities(logits: mx.array) -> mx.array:
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def reference_log_probabilities(model: nn.Module, request: Request) -> mx.array:
    """What the model gives after each token the request feeds, run over all
    its tokens without a cache: [fed tokens, vocabulary]."""
    logits = model(mx.array([list(request.tokens)]))[0]
    return log_probabilities(logits[request.prompt_length - 1 :])


def prefilled(
    model: nn.Module,
    request: Request,
    *,
    make_layers: Callable[[], list[LayerEntry]],
) -> ModelCache:
    """A cache of the request's own, holding its prompt but the last token,
    never evaluated."""
    cache = ModelCache(make_layers())
    cache.allocate_sequence()

    num_prefilled = request.prompt_length - 1
    if num_prefilled > 0:
        prompt = mx.array([list(request.tokens[:num_prefilled])])
        model(prompt, cache=cache.allocate_tokens(num_tokens=num_prefilled))
    return cache


def decode_batch(
    model: nn.Module,
    requests: Sequence[Request],
    *,
    make_layers: Callable[[], list[LayerEntry]],
) -> tuple[list[mx.array], list[int]]:
    """Decode the requests in one batch, evaluating only what the model gives.
    Each request joins at its step and leaves after its last token. Returns what
    each request got, [fed tokens, vocabulary], and the size of the graph the
    cache held before each step."""
    batch = ModelCache(make_layers())
    # The request in each of the batch's sequences.
    decoding: list[int] = []
    outputs: list[list[mx.array]] = [[] for _ in requests]
    sizes: list[int] = []

    last_step = max(request.leave_step for request in requests)
    for step in range(last_step + 1):
        for index, request in enumerate(requests):
            if step == request.join_step:
                batch.copy_sequence_from(
                    prefilled(model, request, make_layers=make_layers), sequence=0
                )
                decoding.append(index)

        sizes.append(graph_size(held_arrays(batch)))
        inputs = mx.array([[requests[index].token_at(step)] for index in decoding])
        logits = model(inputs, cache=batch.allocate_tokens(num_tokens=1))[:, -1]
        step_outputs = log_probabilities(logits)
        mx.eval(step_outputs)
        for sequence, index in enumerate(decoding):
            outputs[index].append(step_outputs[sequence])

        leaving = [
            sequence
            for sequence, index in enumerate(decoding)
            if step == requests[index].leave_step
        ]
        if leaving:
            remaining = batch.free_sequences(leaving)
            decoding = [decoding[old] for old in remaining]

    return [mx.stack(output) for output in outputs], sizes


def next_logits(model: nn.Module, cache: ModelCache, tokens: Sequence[int]) -> mx.array:
    """Run ``tokens`` on the cache's one sequence; the logits after the last."""
    inputs = mx.array([list(tokens)])
    logits = model(inputs, cache=cache.allocate_tokens(num_tokens=len(tokens)))
    return logits[0, -1]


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

    def models(self, *, max_rollback: int = 0, block_size: int | None = None):
        """Each test model, with a function that makes its layer caches."""
        return [
            (
                self.llama,
                lambda: llama_layers(
                    self.llama, max_rollback=max_rollback, block_size=block_size
                ),
            ),
            (
                self.qwen3_next,
                lambda: qwen3_next_layers(
                    self.qwen3_next, max_rollback=max_rollback, block_size=block_size
                ),
            ),
        ]

    def test_default_layer_caches(self):
        token_storage = functools.partial(DenseTokenStorage, max_rollback=2)
        layers = self.llama.layer_caches(dtype=mx.float32, token_storage=token_storage)
        self.assertEqual([type(c) for c in layers], [KVCache] * 4)

        cache = ModelCache(layers)
        cache.allocate_sequence()
        self.llama(mx.array(tokens(1, 10)), cache=cache.allocate_tokens(num_tokens=10))

        # Full attention grows in chunks of 256; a window holds the window and
        # the forward's rows, until decode shrinks it to window + max_rollback.
        shapes = [c.state[0].shape for c in layers]
        self.assertEqual(
            shapes, [(1, 2, 256, 16), (1, 2, 13, 16), (1, 2, 13, 16), (1, 2, 256, 16)]
        )
        self.llama(mx.array(tokens(1, 1)), cache=cache.allocate_tokens(num_tokens=1))
        self.assertEqual(layers[1].state[0].shape, (1, 2, 6, 16))
        self.assertEqual(layers[1].state[0].dtype, mx.float32)

    def test_state_arrays(self):
        layers = qwen3_next_layers(self.qwen3_next)
        self.assertEqual([type(c) for c in layers], [StateCache] * 3 + [KVCache])
        cache = ModelCache(layers)
        cache.allocate_sequence()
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
        cache = self.llama.create_cache()
        cache.allocate_sequence()
        handles = cache.allocate_tokens(num_tokens=3)
        self.assertEqual(handles[0].make_mask(3), "causal")
        self.assertEqual(handles[1].make_mask(3, window_size=4), "causal")
        self.llama(mx.array(tokens(1, 3)), cache=handles)
        self.assertIsNone(cache.allocate_tokens(num_tokens=1)[0].make_mask(1))

    def test_rollback(self):
        token_storage = functools.partial(DenseTokenStorage, max_rollback=3)
        sequences = Sequences(
            self,
            self.llama,
            lambda: self.llama.layer_caches(
                dtype=mx.float32, token_storage=token_storage
            ),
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
        token_storage = functools.partial(DenseTokenStorage, max_rollback=1)
        sequences = Sequences(
            self,
            self.llama,
            lambda: self.llama.layer_caches(
                dtype=mx.float32, token_storage=token_storage
            ),
        )
        for n in (5, 2, 9):
            sequences.add(tokens(n))
        for _ in range(3):
            sequences.decode(tokens(3, 6))
            sequences.decode(tokens(3, 1))
        # The rings of 4 + 1 slots wrapped.
        self.assertGreater(min(sequences.cache.lengths), 5)

    def test_rollback_limits(self):
        token_storage = functools.partial(DenseTokenStorage, max_rollback=2)
        cache = self.llama.create_cache(token_storage=token_storage)
        cache.allocate_sequence()
        cache.allocate_tokens(num_tokens=4)
        with self.assertRaises(ValueError):
            cache.rollback([3])  # more than max_rollback below the longest
        cache.rollback([2])
        with self.assertRaises(ValueError):
            cache.rollback([1])  # 3 below the longest the sequence has been
        cache.allocate_tokens(num_tokens=1)
        cache.rollback([1])
        for counts in ([-1], [4]):
            with self.assertRaises(ValueError):
                cache.rollback(counts)

    def test_full_attention_rolls_back_freely(self):
        cache = ModelCache(
            [
                KVCache(
                    num_heads=1,
                    key_dim=4,
                    dtype=mx.float32,
                    token_storage=DenseTokenStorage,
                )
            ]
        )
        cache.allocate_sequence()
        cache.allocate_tokens(num_tokens=10)
        cache.rollback([9])
        self.assertEqual(cache.lengths, (1,))

    def test_max_rollback(self):
        # The least of the layers' limits: a window's max_rollback, none for full
        # attention, and 0 for a state.
        token_storage = functools.partial(DenseTokenStorage, max_rollback=2)
        cache = self.llama.create_cache(token_storage=token_storage)
        self.assertEqual(cache.max_rollback, 2)
        full = KVCache(
            num_heads=1,
            key_dim=4,
            dtype=mx.float32,
            token_storage=token_storage_for(max_rollback=2),
        )
        self.assertIsNone(ModelCache([full]).max_rollback)
        layers = qwen3_next_layers(self.qwen3_next, max_rollback=2)
        self.assertEqual(ModelCache(layers).max_rollback, 0)

    def test_qk_positions(self):
        # Two sequences at different starts; full attention keeps every key at
        # its own position.
        cache = ModelCache(
            [
                KVCache(
                    num_heads=1,
                    key_dim=4,
                    dtype=mx.float32,
                    token_storage=DenseTokenStorage,
                )
            ]
        )
        cache.allocate_sequence()
        cache.allocate_tokens(num_tokens=3)
        cache.allocate_sequence()
        (handle,) = cache.allocate_tokens(num_tokens=2)
        queries, keys = handle.qk_positions()
        self.assertEqual(queries.tolist(), [[3, 4], [0, 1]])
        self.assertEqual(keys.tolist(), [[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]])

    def test_model_cache_handle(self):
        # The handles, a tuple that models index, iterate and slice.
        state = StateCache((ShapeDtype((2,), dtype=mx.float32),))
        cache = ModelCache(
            [
                KVCache(
                    num_heads=1,
                    key_dim=4,
                    dtype=mx.float32,
                    token_storage=DenseTokenStorage,
                ),
                state,
            ]
        )
        cache.allocate_sequence()
        cache.allocate_tokens(num_tokens=3)
        cache.allocate_sequence()
        forward = cache.allocate_tokens(num_tokens=2)

        self.assertIsInstance(forward, tuple)
        keys_handle, state_handle = forward
        self.assertIsInstance(keys_handle, KVCacheHandle)
        self.assertEqual(keys_handle.starts, (3, 0))
        self.assertEqual(keys_handle.offset.tolist(), [3, 0])
        self.assertEqual(state_handle.starts, (3, 0))
        self.assertEqual(state_handle.offset.tolist(), [3, 0])
        self.assertEqual(forward[1:], (state_handle,))

        # Evaluating the cache evaluates what a handle depends on.
        sent = mx.ones((2,)) * 2
        keys_handle.depends_on(sent)
        self.assertGreater(graph_size([sent]), 0)
        mx.eval(cache.state)
        self.assertEqual(graph_size([sent]), 0)

    def test_transient_cache(self):
        # Transient storage gives what an empty cache gives, past llama's
        # window and with states too, and a forward given no cache runs on it.
        inputs = mx.array(tokens(2, 7))

        def logits(model: nn.Module, token_storage: TokenStorageFactory) -> mx.array:
            cache = model.create_cache(token_storage=token_storage)
            cache.allocate_sequences(num_sequences=2)
            return model(inputs, cache=cache.allocate_tokens(num_tokens=7))

        for model in (self.llama, self.qwen3_next):
            dense = logits(model, DenseTokenStorage)
            self.assertTrue(mx.array_equal(logits(model, TransientTokenStorage), dense))

        expected = logits(self.llama, DenseTokenStorage)
        self.assertTrue(mx.array_equal(self.llama(inputs), expected))

    def test_transient_refusals(self):
        # Transient storage keeps nothing, holds one forward from position 0
        # and takes no copies.
        inputs = mx.array(tokens(2, 7))
        cache = self.llama.create_cache(token_storage=TransientTokenStorage)
        cache.allocate_sequences(num_sequences=2)
        self.llama(inputs, cache=cache.allocate_tokens(num_tokens=7))
        self.assertEqual(cache.nbytes, 0)
        with self.assertRaises(ValueError):
            self.llama(inputs[:, :1], cache=cache.allocate_tokens(num_tokens=1))

        dense = self.llama.create_cache()
        dense.allocate_sequence()
        for target, source in ((cache, dense), (dense, cache)):
            with self.assertRaises(ValueError):
                target.copy_sequence_from(source, sequence=0)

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

    def test_replace_sequences(self):
        for model, make_layers in self.models():
            sequences = Sequences(self, model, make_layers)
            for n in (5, 3, 7):
                sequences.add(tokens(n))
            sequences.decode(tokens(3, 1))
            sequences.replace(1, tokens(9))
            sequences.decode(tokens(3, 1))
            sequences.replace(0, tokens(2))  # shorter than what it replaces
            sequences.decode(tokens(3, 1))

    def test_replace_within_a_cache(self):
        # Each target gets its source as it was before the call.
        for block_size in (None, BLOCK_SIZE):
            for model, make_layers in self.models(block_size=block_size):
                sequences = Sequences(self, model, make_layers)
                for n in (5, 3, 7):
                    sequences.add(tokens(n))
                sequences.decode(tokens(3, 1))
                sequences.copy_within((1, 2), sources=(0, 1))
                sequences.decode(tokens(3, 1))

    def test_replace_refusals(self):
        def one_layer() -> ModelCache:
            layer = KVCache(
                num_heads=1,
                key_dim=4,
                dtype=mx.float32,
                token_storage=DenseTokenStorage,
            )
            cache = ModelCache([layer])
            cache.allocate_sequences(num_sequences=2)
            return cache

        cache, source = one_layer(), one_layer()
        refused = {
            "repeated targets": ((0, 0), (0, 1)),
            "no such target": ((2,), (0,)),
            "no such source sequence": ((0,), (2,)),
            "unequal counts": ((0, 1), (0,)),
        }
        for reason, (targets, sequences) in refused.items():
            with self.subTest(reason), self.assertRaises(ValueError):
                cache.replace_sequences(targets, source=source, sequences=sequences)
        self.assertEqual(cache.num_sequences, 2)  # the refused ones changed nothing

        # Refused before any write, as the other refusals.
        states = ModelCache([StateCache((ShapeDtype((4,), dtype=mx.float32),))])
        states.allocate_sequence()
        with self.assertRaises(ValueError):
            cache.replace_sequences((1,), source=states, sequences=(0,))
        self.assertEqual(cache.num_sequences, 2)

    def test_shared_layers(self):
        sequences = Sequences(self, self.gemma3n, gemma3n_layers)
        for n in (5, 3):
            sequences.add(tokens(n))
        for _ in range(10):
            sequences.decode(tokens(2, 1))

    def test_layer_with_two_caches(self):
        attention = KVCache(
            num_heads=1, key_dim=8, dtype=mx.float32, token_storage=DenseTokenStorage
        )
        recurrent = StateCache((ShapeDtype((4,), dtype=mx.float32),))
        cache = ModelCache([(attention, recurrent)])
        for _ in range(3):
            cache.allocate_sequence()

        handles = cache.allocate_tokens(num_tokens=2)
        attention_handle, state_handle = handles[0]
        self.assertIsInstance(attention_handle, KVCacheHandle)
        self.assertIsInstance(state_handle, StateCacheHandle)
        for handle in handles[0]:
            self.assertIsInstance(handle, LayerCacheHandle)

        attention_handle.update_and_fetch(mx.ones((3, 1, 2, 8)), mx.ones((3, 1, 2, 8)))
        state_handle[0] = mx.arange(3, dtype=mx.float32)[:, None] * mx.ones((3, 4))

        self.assertEqual(cache.free_sequences([0]), (2, 1))
        self.assertTrue(mx.array_equal(recurrent.state[0][0], 2 * mx.ones(4)))
        self.assertEqual(cache.lengths, (2, 2))

    def test_writes_are_checked(self):
        state = StateCache(
            (
                ShapeDtype((2, 96), dtype=mx.float32),
                ShapeDtype((2, 16, 16), dtype=mx.float32),
            )
        )
        cache = ModelCache(
            [
                KVCache(
                    num_heads=2,
                    key_dim=8,
                    dtype=mx.float32,
                    token_storage=DenseTokenStorage,
                ),
                state,
            ]
        )
        cache.allocate_sequence()
        handles = cache.allocate_tokens(num_tokens=1)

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
            cache.allocate_sequence()
        cache.allocate_tokens(num_tokens=2)

        other = ModelCache([CountCache()])
        other.allocate_sequence()
        other.allocate_tokens(num_tokens=5)
        cache.copy_sequence_from(other, sequence=0)
        self.assertEqual(counts.state[0].tolist(), [2, 2, 2, 5])

        self.assertEqual(cache.free_sequences([0]), (3, 1, 2))
        self.assertEqual(counts.state[0].tolist(), [5, 2, 2])
        with self.assertRaises(ValueError):
            cache.rollback([1, 0, 0])  # a cache with no history refuses a rollback

    def test_layer_cache_is_abstract(self):
        class Incomplete(LayerCache):
            def allocate_sequence(self):
                pass

        with self.assertRaises(TypeError):
            Incomplete()  # storage and handle are missing

    def test_refusals(self):
        cache = self.llama.create_cache()
        with self.assertRaises(ValueError):
            cache.allocate_tokens(num_tokens=1)  # no sequences

        cache.allocate_sequence()
        cache.allocate_sequence()
        with self.assertRaises(ValueError):
            cache.allocate_tokens(num_tokens=0)

        handles = cache.allocate_tokens(num_tokens=2)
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
                cache.free_sequences(sequences)

        self.assertEqual(cache.lengths, (2, 2))
        layer = KVCache(
            num_heads=1, key_dim=4, dtype=mx.float32, token_storage=DenseTokenStorage
        )
        with self.assertRaises(ValueError):
            ModelCache([((layer,),)])  # entries are one level deep
        with self.assertRaises(ValueError):
            StateCache(())

    def test_copy_refusals(self):
        def windowed(*, num_heads: int = 1, max_rollback: int = 0) -> ModelCache:
            token_storage = functools.partial(
                DenseTokenStorage, max_rollback=max_rollback
            )
            layer = KVCache(
                num_heads=num_heads,
                key_dim=4,
                dtype=mx.float32,
                window=4,
                token_storage=token_storage,
            )
            cache = ModelCache([layer])
            cache.allocate_sequence()
            # Past the window, so that rollback room changes what is kept.
            (handle,) = cache.allocate_tokens(num_tokens=6)
            rows = mx.zeros((1, num_heads, 6, 4))
            handle.update_and_fetch(rows, rows)
            return cache

        states = ModelCache([StateCache((ShapeDtype((4,), dtype=mx.float32),))])
        states.allocate_sequence()

        cache = windowed()
        refused = {
            "another kind": (states, 0),
            "other rollback room": (windowed(max_rollback=2), 0),
            "other heads": (windowed(num_heads=2), 0),
            "no such sequence": (windowed(), 1),
        }
        for reason, (source, sequence) in refused.items():
            with self.subTest(reason), self.assertRaises(ValueError):
                cache.copy_sequence_from(source, sequence=sequence)
        self.assertEqual(cache.num_sequences, 1)  # the refused copies changed nothing

        # Rollback room only changes what a window keeps.
        def full(*, max_rollback: int) -> ModelCache:
            token_storage = functools.partial(
                DenseTokenStorage, max_rollback=max_rollback
            )
            layer = KVCache(
                num_heads=1, key_dim=4, dtype=mx.float32, token_storage=token_storage
            )
            full_cache = ModelCache([layer])
            full_cache.allocate_sequence()
            return full_cache

        target = full(max_rollback=0)
        target.copy_sequence_from(full(max_rollback=2), sequence=0)
        self.assertEqual(target.num_sequences, 2)

    def test_saved_sequences(self):
        # A saved sequence loads into a new cache, which then continues as the
        # one saved.
        q8 = QuantizedEncoding(bits=8, group_size=32)
        llama_model, wide = self.llama, self.quantizable_llama
        # Its 9 tokens are past the 4 sinks and inside the cap.
        capped = functools.partial(DenseTokenStorage, max_kv_size=16)
        cases = {
            "windows and full attention": (
                llama_model,
                lambda: llama_layers(llama_model),
                lambda: llama_layers(llama_model),
                1e-5,
            ),
            "states": (
                self.qwen3_next,
                lambda: qwen3_next_layers(self.qwen3_next),
                lambda: qwen3_next_layers(self.qwen3_next),
                1e-5,
            ),
            "paged into dense": (
                llama_model,
                lambda: llama_layers(llama_model, block_size=BLOCK_SIZE),
                lambda: llama_layers(llama_model),
                1e-5,
            ),
            "8 bits into rows as written": (
                wide,
                lambda: llama_layers(wide, encoding=q8),
                lambda: llama_layers(wide),
                0.05,
            ),
            "capped, inside the cap": (
                llama_model,
                lambda: llama_model.layer_caches(
                    dtype=mx.float32, token_storage=capped
                ),
                lambda: llama_model.layer_caches(
                    dtype=mx.float32, token_storage=capped
                ),
                1e-5,
            ),
        }
        for name, (model, saved_layers, loaded_layers, atol) in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as directory:
                file_name = os.path.join(directory, "sequence.safetensors")
                saved = ModelCache(saved_layers())
                saved.allocate_sequence()
                prompt = mx.array(tokens(1, 9))
                model(prompt, cache=saved.allocate_tokens(num_tokens=9))
                save_sequence(saved, file_name, sequence=0, metadata={"model": name})

                loaded = ModelCache(loaded_layers())
                self.assertEqual(load_sequence(loaded, file_name), 0)
                self.assertEqual(loaded.lengths, (9,))
                self.assertEqual(read_metadata(file_name), {"model": name})

                step = mx.array(tokens(1, 1))
                want = model(step, cache=saved.allocate_tokens(num_tokens=1))
                got = model(step, cache=loaded.allocate_tokens(num_tokens=1))
                self.assertTrue(mx.allclose(want, got, atol=atol))

    def test_copies_keep_the_rollback_room(self):
        # After a rollback a window no longer holds the rows a deeper rollback
        # would need: a copy and a load roll back no further than the source.
        model = self.llama
        source = ModelCache(llama_layers(model, max_rollback=2))
        source.allocate_sequence()
        model(mx.array(tokens(1, 10)), cache=source.allocate_tokens(num_tokens=10))
        model(mx.array(tokens(1, 2)), cache=source.allocate_tokens(num_tokens=2))
        source.rollback((2,))
        self.assertEqual((source.lengths, source.longest), ((10,), (12,)))

        copied = ModelCache(llama_layers(model, max_rollback=2))
        copied.copy_sequence_from(source, sequence=0)
        with tempfile.TemporaryDirectory() as directory:
            file_name = os.path.join(directory, "sequence.safetensors")
            save_sequence(source, file_name, sequence=0)
            loaded = ModelCache(llama_layers(model, max_rollback=2))
            load_sequence(loaded, file_name)
        for name, cache in (("copied", copied), ("loaded", loaded)):
            with self.subTest(name):
                self.assertEqual(cache.longest, (12,))
                with self.assertRaises(ValueError):
                    cache.rollback((1,))

        # A window keeps what a query can still attend: from 12 - 2 - 4 + 1.
        contents = source.read_sequence(0)
        self.assertEqual(contents[1].ranges, ((7, 10),))
        for length, longest in ((10, 9), (10, 13), (-1, 12)):
            with self.subTest(length=length, longest=longest):
                with self.assertRaises(ValueError):
                    loaded.add_sequence(contents, length=length, longest=longest)

    def test_saved_sequence_refusals(self):
        with tempfile.TemporaryDirectory() as directory:
            file_name = os.path.join(directory, "sequence.safetensors")
            cache = ModelCache(llama_layers(self.llama))
            cache.allocate_sequence()
            prompt = mx.array(tokens(1, 6))
            self.llama(prompt, cache=cache.allocate_tokens(num_tokens=6))
            save_sequence(cache, file_name, sequence=0)

            # Windows with rollback room keep other positions.
            other = ModelCache(llama_layers(self.llama, max_rollback=2))
            with self.assertRaises(ValueError):
                load_sequence(other, file_name)
            self.assertEqual(other.num_sequences, 0)

            # Not a saved sequence, as a prompt cache of an older mlx-lm is not.
            other_file = os.path.join(directory, "other.safetensors")
            mx.save_safetensors(other_file, {"x": mx.zeros(1)}, {"model": "tiny"})
            with self.assertRaises(ValueError):
                read_metadata(other_file)
            with self.assertRaises(ValueError):
                load_sequence(ModelCache(llama_layers(self.llama)), other_file)

    def test_deep_copy(self):
        cache = ModelCache(qwen3_next_layers(self.qwen3_next))
        cache.allocate_sequence()
        self.qwen3_next(
            mx.array(tokens(1, 3)), cache=cache.allocate_tokens(num_tokens=3)
        )

        clone = copy.deepcopy(cache)
        self.qwen3_next(
            mx.array(tokens(1, 1)), cache=clone.allocate_tokens(num_tokens=1)
        )
        self.assertEqual((cache.lengths, clone.lengths), ((3,), (4,)))

    def test_quantized_keys_and_values(self):
        model = self.quantizable_llama
        encoding = QuantizedEncoding(bits=8, group_size=32)
        sequences = Sequences(
            self, model, lambda: llama_layers(model, encoding=encoding), atol=0.05
        )
        for n in (5, 3, 7):
            sequences.add(tokens(n))
        for _ in range(6):  # the rings wrap
            sequences.decode(tokens(3, 1))

        full = KVCache(
            num_heads=2, key_dim=32, dtype=mx.float32, token_storage=DenseTokenStorage
        )
        quantized = KVCache(
            num_heads=2,
            key_dim=32,
            dtype=mx.float32,
            token_storage=token_storage_for(encoding=encoding),
        )
        for layer in (full, quantized):
            cache = ModelCache([layer])
            cache.allocate_sequence()
            x = mx.random.normal((1, 2, 300, 32))
            cache.allocate_tokens(num_tokens=300)[0].update_and_fetch(x, x)
        self.assertLess(3 * quantized.nbytes, full.nbytes)

    def test_copies_encode(self):
        prefill = ModelCache(
            [
                KVCache(
                    num_heads=1,
                    key_dim=32,
                    dtype=mx.float32,
                    token_storage=DenseTokenStorage,
                )
            ]
        )
        prefill.allocate_sequence()
        keys = mx.random.normal((1, 1, 5, 32))
        prefill.allocate_tokens(num_tokens=5)[0].update_and_fetch(keys, keys)

        encoding = QuantizedEncoding(bits=8, group_size=32)
        target = KVCache(
            num_heads=1,
            key_dim=32,
            dtype=mx.float32,
            token_storage=token_storage_for(encoding=encoding),
        )
        batch = ModelCache([target])
        batch.copy_sequence_from(prefill, sequence=0)

        packed, scales, biases = target.state[:3]
        self.assertEqual(packed.dtype, mx.uint32)
        restored = mx.dequantize(packed, scales, biases, group_size=32, bits=8)
        restored = restored[:, :, :5]
        self.assertTrue(mx.allclose(restored, keys, atol=0.05))

    def test_copies_decode(self):
        def one_layer(encoding: Encoding) -> ModelCache:
            layer = KVCache(
                num_heads=1,
                key_dim=32,
                dtype=mx.float32,
                token_storage=token_storage_for(encoding=encoding),
            )
            return ModelCache([layer])

        prompt = mx.random.normal((1, 1, 5, 32))
        token = mx.random.normal((1, 1, 1, 32))
        prefill = one_layer(QuantizedEncoding(bits=8, group_size=32))
        prefill.allocate_sequence()
        (handle,) = prefill.allocate_tokens(num_tokens=5)
        handle.update_and_fetch(prompt, prompt)

        # From 8 bits into the identity and into 4 bits; the next forward
        # reads the copied keys back.
        expected = mx.concatenate([prompt, token], axis=2)
        targets = (
            (IdentityEncoding(), 0.05),
            (QuantizedEncoding(bits=4, group_size=32), 0.5),
        )
        for encoding, atol in targets:
            cache = one_layer(encoding)
            cache.copy_sequence_from(prefill, sequence=0)
            (handle,) = cache.allocate_tokens(num_tokens=1)
            keys, _ = handle.update_and_fetch(token, token)
            self.assertTrue(mx.allclose(encoding.decode(keys), expected, atol=atol))

    def check_attention(
        self,
        token_storage: TokenStorageFactory,
        *,
        window: int | None,
        num_sinks: int,
        atol: float = 1e-5,
    ) -> None:
        """Forwards, rollbacks and a copy on two sequences of one layer, checking
        each forward's attention against ``reference_attention``."""

        def one_layer() -> ModelCache:
            layer = KVCache(
                num_heads=1, key_dim=32, dtype=mx.float32, token_storage=token_storage
            )
            return ModelCache([layer])

        cache = one_layer()
        cache.allocate_sequences(num_sequences=2)
        history = [(mx.zeros((0, 32)), mx.zeros((0, 32))) for _ in range(2)]
        # A rollback makes the starts differ, and 11 tokens overflow the ring.
        schedule = [3, 2, (0, 1), 1, 1, 1, 1, 1, 1, 11, 1, (2, 1), 3, "copy", 1, 4]
        for step in schedule:
            if step == "copy":
                # Sequence 1 becomes a copy of sequence 0, through another cache.
                other = one_layer()
                other.copy_sequence_from(cache, sequence=0)
                cache.free_sequences((1,))
                cache.copy_sequence_from(other, sequence=0)
                history[1] = history[0]
                continue
            if isinstance(step, tuple):
                cache.rollback(step)
                history = [
                    (keys[: len(keys) - count], values[: len(values) - count])
                    for (keys, values), count in zip(history, step, strict=True)
                ]
                continue

            starts = cache.lengths
            (handle,) = cache.allocate_tokens(num_tokens=step)
            queries = mx.random.normal((2, 1, step, 32))
            keys = mx.random.normal((2, 1, step, 32))
            values = mx.random.normal((2, 1, step, 32))
            stored = handle.update_and_fetch(keys, values)
            mask = handle.make_mask(step)
            output = handle.attention(queries, *stored, scale=1.0, mask=mask)
            for i in range(2):
                history[i] = (
                    mx.concatenate([history[i][0], keys[i, 0]]),
                    mx.concatenate([history[i][1], values[i, 0]]),
                )
                expected = reference_attention(
                    queries[i, 0],
                    *history[i],
                    start=starts[i],
                    window=window,
                    num_sinks=num_sinks,
                )
                self.assertTrue(mx.allclose(output[i, 0], expected, atol=atol))

    def test_capped_caches_keep_sinks(self):
        # Under max_kv_size a layer keeps its first num_sinks positions and the
        # last max_kv_size - num_sinks; the sinks may outnumber the window.
        for max_kv_size, num_sinks in ((8, 2), (6, 4), (12, 0)):
            token_storage = functools.partial(
                DenseTokenStorage,
                max_rollback=2,
                max_kv_size=max_kv_size,
                num_sinks=num_sinks,
            )
            with self.subTest(max_kv_size=max_kv_size, num_sinks=num_sinks):
                self.check_attention(
                    token_storage, window=max_kv_size - num_sinks, num_sinks=num_sinks
                )
        # Paged storage caps without sinks.
        paged = functools.partial(
            PagedTokenStorage,
            block_size=BLOCK_SIZE,
            max_rollback=2,
            max_kv_size=7,
            num_sinks=0,
        )
        self.check_attention(paged, window=7, num_sinks=0)

    def test_encoding_policy(self):
        # As written until a sequence holds 6 tokens, then 8 bits.
        q8 = QuantizedEncoding(bits=8, group_size=32)
        policy = EncodingPolicy(q8, from_length=6)
        token_storages = (
            functools.partial(
                DenseTokenStorage, max_rollback=2, encoding_policy=policy
            ),
            functools.partial(
                PagedTokenStorage,
                block_size=BLOCK_SIZE,
                max_rollback=2,
                encoding_policy=policy,
            ),
        )
        identity = IdentityEncoding()
        for token_storage in token_storages:
            layer = KVCache(
                num_heads=1, key_dim=32, dtype=mx.float32, token_storage=token_storage
            )
            storage = layer.storage
            cache = ModelCache([layer])
            cache.allocate_sequence()
            encodings = []
            for _ in range(4):
                (handle,) = cache.allocate_tokens(num_tokens=2)
                x = mx.random.normal((1, 1, 2, 32))
                handle.update_and_fetch(x, x)
                encodings.append(storage.encoding)
            self.assertEqual(encodings, [identity, identity, q8, q8])

        # Attention stays within 8-bit error, before and after the switch.
        token_storage = token_storages[0]
        self.check_attention(token_storage, window=None, num_sinks=0, atol=0.1)

        # A copy of a sequence that long converts on its way in.
        layer = KVCache(
            num_heads=1, key_dim=32, dtype=mx.float32, token_storage=token_storage
        )
        ModelCache([layer]).copy_sequence_from(cache, sequence=0)
        self.assertEqual(layer.storage.encoding, q8)

        # It stays encoded when a rollback takes the sequence below the length.
        layer = KVCache(
            num_heads=1, key_dim=32, dtype=mx.float32, token_storage=token_storage
        )
        cache = ModelCache([layer])
        cache.allocate_sequence()
        (handle,) = cache.allocate_tokens(num_tokens=6)
        x = mx.random.normal((1, 1, 6, 32))
        handle.update_and_fetch(x, x)
        cache.rollback((2,))
        (handle,) = cache.allocate_tokens(num_tokens=1)
        handle.update_and_fetch(x[:, :, :1], x[:, :, :1])
        self.assertEqual(layer.storage.encoding, q8)

    def test_key_cache(self):
        # Keys only, next to the attention's keys and values: as written, then 8
        # bits once a sequence holds 6 tokens, scored in their encoding.
        q8 = QuantizedEncoding(bits=8, group_size=32)
        token_storage = functools.partial(
            DenseTokenStorage,
            max_rollback=2,
            encoding_policy=EncodingPolicy(q8, from_length=6),
        )
        index = KeyCache(
            num_heads=2, key_dim=32, dtype=mx.float32, token_storage=token_storage
        )
        attention = KVCache(
            num_heads=2, key_dim=32, dtype=mx.float32, token_storage=token_storage
        )
        cache = ModelCache([(attention, index)])
        cache.allocate_sequence()

        written = []
        # Tolerances for 8-bit keys of 32 dims: a dequantize, and a sum of 32.
        steps = ((4, IdentityEncoding(), 1e-5, 1e-5), (3, q8, 0.05, 0.25))
        for num_tokens, encoding, keys_atol, scores_atol in steps:
            attention_handle, index_handle = cache.allocate_tokens(
                num_tokens=num_tokens
            )[0]
            keys = mx.random.normal((1, 2, num_tokens, 32))
            written.append(keys)
            attention_handle.update_and_fetch(keys, keys)
            stored = index_handle.update_and_fetch(keys)
            all_keys = mx.concatenate(written, axis=2)

            self.assertEqual(index.storage.encoding, encoding)
            self.assertEqual(len(index.state), len(attention.state) // 2)
            self.assertIs(index_handle.keys, stored)
            self.assertEqual(index_handle.num_keys, all_keys.shape[2])
            self.assertTrue(
                mx.array_equal(
                    index_handle.qk_positions()[1], attention_handle.qk_positions()[1]
                )
            )

            # Four query heads read each key head.
            queries = mx.random.normal((1, 8, num_tokens, 32))
            rows = queries.reshape(1, 2, 4 * num_tokens, 32)
            expected = rows @ all_keys.swapaxes(-1, -2)
            expected = expected.reshape(1, 8, num_tokens, -1)
            scores = index_handle.scores(queries, stored)
            self.assertTrue(mx.allclose(scores, expected, atol=scores_atol))
            some = index_handle.scores(queries, stored, start=1, stop=3)
            self.assertTrue(mx.allclose(some, expected[..., 1:3], atol=scores_atol))
            decoded = index_handle.decode(stored)
            self.assertTrue(mx.allclose(decoded, all_keys, atol=keys_atol))

    def test_policy_converts_stored_rows(self):
        # The switch to 8 bits re-encodes the rows stored before it.
        q8 = QuantizedEncoding(bits=8, group_size=32)
        token_storage = functools.partial(
            DenseTokenStorage, encoding_policy=EncodingPolicy(q8, from_length=6)
        )
        layer = KVCache(
            num_heads=1, key_dim=32, dtype=mx.float32, token_storage=token_storage
        )
        cache = ModelCache([layer])
        cache.allocate_sequence()
        (handle,) = cache.allocate_tokens(num_tokens=5)
        keys = mx.random.normal((1, 1, 5, 32))
        handle.update_and_fetch(keys, keys)
        self.assertEqual(layer.state[0].dtype, mx.float32)

        (handle,) = cache.allocate_tokens(num_tokens=1)
        handle.update_and_fetch(keys[:, :, :1], keys[:, :, :1])
        self.assertEqual(layer.state[0].dtype, mx.uint32)
        (stored,) = cache.read_sequence(0)
        restored = q8.decode(stored.rows[0]["keys"])[:, :, :5]
        self.assertTrue(mx.allclose(restored, keys, atol=0.05))

        # Transient storage keeps rows as given.
        with self.assertRaises(ValueError):
            TransientTokenStorage(
                rows={"keys": ShapeDtype((1, 32), dtype=mx.float32)},
                window=None,
                encoding_policy=EncodingPolicy(q8),
            )

    def test_raw_cache_refuses_encodings(self):
        # A layer that reads its keys and values itself gets them as written.
        q8 = QuantizedEncoding(bits=8, group_size=32)
        for policy in (EncodingPolicy(q8), EncodingPolicy(q8, from_length=5000)):
            token_storage = functools.partial(DenseTokenStorage, encoding_policy=policy)
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                RawKVCache(
                    num_heads=1,
                    key_dim=32,
                    dtype=mx.float32,
                    token_storage=token_storage,
                )

        layer = RawKVCache(
            num_heads=1, key_dim=32, dtype=mx.float32, token_storage=DenseTokenStorage
        )
        cache = ModelCache([layer])
        cache.allocate_sequence()
        (handle,) = cache.allocate_tokens(num_tokens=3)
        keys = mx.random.normal((1, 1, 3, 32))
        fetched_keys, fetched_values = handle.update_and_fetch(keys, 2 * keys)
        self.assertTrue(mx.array_equal(fetched_keys, keys))
        self.assertTrue(mx.array_equal(fetched_values, 2 * keys))

    def test_quantized_attention_refuses_sinks(self):
        # Attending over decoded rows would decode the whole cache at every
        # forward: slower than not quantizing.
        q8 = QuantizedEncoding(bits=8, group_size=32)
        queries = mx.zeros((1, 1, 2, 32))
        rows = q8.encode(queries)
        with self.assertRaises(ValueError):
            q8.attention(
                queries, rows, rows, scale=1.0, mask=None, sinks=mx.zeros((1,))
            )

    def test_quantized_grouped_query_attention(self):
        # Two query heads per key head; values wider than keys.
        q8 = QuantizedEncoding(bits=8, group_size=32)
        queries = mx.random.normal((1, 4, 3, 32))
        keys = q8.encode(mx.random.normal((1, 2, 3, 32)))
        values = q8.encode(mx.random.normal((1, 2, 3, 64)))
        output = q8.attention(
            queries, keys, values, scale=1.0, mask="causal", sinks=None
        )

        expected = mx.fast.scaled_dot_product_attention(
            queries,
            mx.repeat(q8.decode(keys), 2, axis=1),
            mx.repeat(q8.decode(values), 2, axis=1),
            scale=1.0,
            mask="causal",
        )
        self.assertTrue(mx.allclose(output, expected, atol=1e-4))

    def test_storage_arguments_are_checked(self):
        rows = {"keys": ShapeDtype((1, 4), dtype=mx.float32)}
        refused = (
            {"max_rollback": -1},
            {"num_sinks": -1},
            {"max_kv_size": 4, "num_sinks": 4},
        )
        for arguments in refused:
            with self.subTest(**arguments), self.assertRaises(ValueError):
                DenseTokenStorage(rows=rows, window=None, **arguments)
        refused = (
            {"block_size": 0},
            {"block_size": 4, "max_kv_size": 8, "num_sinks": 1},
        )
        for arguments in refused:
            with self.subTest(**arguments), self.assertRaises(ValueError):
                PagedTokenStorage(rows=rows, window=None, **arguments)
        PagedTokenStorage(rows=rows, window=None, block_size=4, max_kv_size=8)
        with self.assertRaises(ValueError):
            EncodingPolicy(QuantizedEncoding(), from_length=-1)

        # A cap leaves smaller windows alone.
        token_storage = functools.partial(DenseTokenStorage, max_kv_size=8)
        layer = KVCache(
            num_heads=1,
            key_dim=4,
            dtype=mx.float32,
            window=3,
            token_storage=token_storage,
        )
        storage = layer.storage
        self.assertEqual((storage.window, storage.num_sinks), (3, 0))

    def test_stored_prefix_bounds(self):
        rows = {"keys": (mx.zeros((1, 1, 5, 4)),)}
        stored = StoredTokens(
            ranges=((0, 5),), rows=(rows,), encoding=IdentityEncoding()
        )
        for length in (-1, 6):
            with self.subTest(length=length), self.assertRaises(ValueError):
                stored.prefix(length)
        with self.assertRaises(ValueError):
            dataclasses.replace(stored, ranges=((4, 9),)).prefix(0)  # a window's

    def test_storage_grows_and_shrinks(self):
        layer = KVCache(
            num_heads=1, key_dim=4, dtype=mx.float32, token_storage=DenseTokenStorage
        )
        cache = ModelCache([layer])
        for _ in range(8):
            cache.allocate_sequence()

        # One entry per sequence, and slots in chunks of 256.
        self.assertEqual(layer.state[0].shape, (8, 1, 0, 4))
        write_zeros(cache, 1000)
        self.assertEqual(layer.state[0].shape, (8, 1, 1024, 4))

        # Sequences that leave take their entries along; the slots shrink once
        # less than half of them is in use.
        cache.free_sequences(list(range(1, 8)))
        self.assertEqual(layer.state[0].shape, (1, 1, 1024, 4))
        cache.rollback([999])
        write_zeros(cache, 1)
        self.assertEqual(layer.state[0].shape, (1, 1, 256, 4))

    def test_storage_grows_by_an_eighth(self):
        layer = KVCache(
            num_heads=1, key_dim=4, dtype=mx.float32, token_storage=DenseTokenStorage
        )
        cache = ModelCache([layer])
        cache.allocate_sequence()
        write_zeros(cache, 4096)
        self.assertEqual(layer.state[0].shape, (1, 1, 4096, 4))

        # Past 4096 slots, an eighth more: 4608.
        write_zeros(cache, 1)
        self.assertEqual(layer.state[0].shape, (1, 1, 4608, 4))

    def test_reserve(self):
        layer = KVCache(
            num_heads=1, key_dim=4, dtype=mx.float32, token_storage=DenseTokenStorage
        )
        ring = KVCache(
            num_heads=1,
            key_dim=4,
            dtype=mx.float32,
            window=8,
            token_storage=DenseTokenStorage,
        )
        cache = ModelCache([layer, ring])
        cache.allocate_sequence()
        cache.reserve(1000)

        # The first write takes the reserved slots, chunked; the later ones fit.
        write_zeros(cache, 1)
        self.assertEqual(layer.state[0].shape, (1, 1, 1024, 4))
        write_zeros(cache, 998)
        write_zeros(cache, 1)
        self.assertEqual(layer.state[0].shape, (1, 1, 1024, 4))
        # A window holds its ring at decode, whatever the reservation.
        self.assertEqual(ring.state[0].shape, (1, 1, 8, 4))

    def test_freeing_all_sequences_frees_slots(self):
        layer = KVCache(
            num_heads=1, key_dim=4, dtype=mx.float32, token_storage=DenseTokenStorage
        )
        cache = ModelCache([layer])
        cache.allocate_sequence()
        write_zeros(cache, 1000)
        cache.free_sequences((0,))

        cache.allocate_sequences(num_sequences=2)
        self.assertEqual(layer.state[0].shape, (2, 1, 0, 4))

    def test_rings_grow_and_shrink(self):
        model = self.wide_llama  # windows of 600
        sequences = Sequences(
            self,
            model,
            lambda: model.layer_caches(
                dtype=mx.float32, token_storage=DenseTokenStorage
            ),
            chunk=256,
        )
        for n in (1000, 5, 7):
            sequences.add(tokens(n))
        ring = sequences.layers[1]
        self.assertEqual(ring.state[0].shape, (3, 2, 600, 16))  # the long one wrapped
        sequences.decode(tokens(3, 1))

        sequences.remove([0])
        sequences.decode(tokens(2, 1))  # the short ones need one chunk
        self.assertEqual(ring.state[0].shape, (2, 2, 256, 16))

    def test_shrinking_keeps_the_data(self):
        sequences = Sequences(
            self,
            self.llama,
            lambda: self.llama.layer_caches(
                dtype=mx.float32, token_storage=DenseTokenStorage
            ),
            chunk=128,
        )
        for n in (600, 5, 7):
            sequences.add(tokens(n))

        sequences.decode(tokens(3, 1))
        sequences.remove([0])
        sequences.decode(tokens(2, 1))  # the slots shrink from 768 to 256

        self.assertEqual(sequences.layers[0].state[0].shape, (2, 2, 256, 16))

    def test_paged_matches_alone(self):
        dense = self.models()
        paged = self.models(block_size=BLOCK_SIZE)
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
        dense_storage = functools.partial(DenseTokenStorage, max_rollback=3)
        sequences = Sequences(
            self,
            model,
            lambda: llama_layers(model, max_rollback=3, block_size=BLOCK_SIZE),
            make_prefill_layers=lambda: model.layer_caches(
                dtype=mx.float32, token_storage=dense_storage
            ),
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
            lambda: gemma3n_layers(block_size=BLOCK_SIZE),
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
            lambda: llama_layers(model, block_size=BLOCK_SIZE),
            make_prefill_layers=lambda: model.layer_caches(
                dtype=mx.float32, token_storage=DenseTokenStorage
            ),
        )
        for n in (9, 4):
            batch.add(tokens(n))
        batch.decode(tokens(2, 3))

        # A sequence copied out of the paged batch carries on in a dense cache.
        alone = Sequences(
            self,
            model,
            lambda: model.layer_caches(
                dtype=mx.float32, token_storage=DenseTokenStorage
            ),
        )
        alone.cache.copy_sequence_from(batch.cache, sequence=1)
        alone.history.append(batch.history[1])
        alone.decode(tokens(1, 2))

    def test_paged_holds_only_what_is_needed(self):
        layer = KVCache(
            num_heads=1,
            key_dim=4,
            dtype=mx.float32,
            token_storage=token_storage_for(block_size=16),
        )
        cache = ModelCache([layer])
        for _ in range(8):
            cache.allocate_sequence()
        write_zeros(cache, 128)

        bytes_per_token = 2 * 4 * 4  # keys and values of one head of 4 floats
        self.assertEqual(layer.nbytes, 8 * 128 * bytes_per_token)

        # Most of the pool is free once 7 leave: it shrinks to the one left.
        cache.free_sequences(list(range(1, 8)))
        self.assertEqual(layer.nbytes, 128 * bytes_per_token)

    def test_paged_quantized(self):
        model = self.quantizable_llama
        encoding = QuantizedEncoding(bits=8, group_size=32)
        sequences = Sequences(
            self,
            model,
            lambda: llama_layers(model, block_size=BLOCK_SIZE, encoding=encoding),
            make_prefill_layers=lambda: model.layer_caches(
                dtype=mx.float32, token_storage=DenseTokenStorage
            ),
            atol=0.05,
        )
        for n in (5, 3, 7):
            sequences.add(tokens(n))
        for _ in range(6):
            sequences.decode(tokens(3, 1))

    def test_requests_joining_a_decoding_batch(self):
        # The path of #1845: each request is prefilled in a cache of its own and
        # joins the decoding batch with its last prompt token, and only what the
        # model gives is evaluated. Lazily updated lengths grew the graph at
        # every step there. No array the cache holds may carry a growing graph
        # here, and each request must decode as it does without a cache.

        # The count must see unevaluated operations, or the checks pass vacuously.
        lazy = mx.ones((2,)) + 1
        self.assertGreater(graph_size([lazy]), 0)
        mx.eval(lazy)
        self.assertEqual(graph_size([lazy]), 0)

        mx.random.seed(0)
        schedule = (
            # Prompt length, number of tokens, join step.
            (6, 31, 0),
            # Nothing to prefill: the request joins empty, and leaves at step 8.
            (1, 7, 2),
            (4, 26, 3),
            # Takes the second request's place, and leaves at step 14.
            (3, 8, 9),
        )
        requests = tuple(
            Request(
                tokens=tuple(mx.random.randint(0, 64, (num_tokens,)).tolist()),
                prompt_length=prompt_length,
                join_step=join_step,
            )
            for prompt_length, num_tokens, join_step in schedule
        )
        # Steps 16 to 25: the first and third requests decode, nothing joins or
        # leaves, and step 15 evaluated what the last leave did.
        settled = slice(16, 26)

        # Each model, with what makes its caches from it.
        cases = (
            ("qwen3_next", tiny_qwen3_next, own_layers),
            (
                "qwen3_next paged",
                tiny_qwen3_next,
                functools.partial(qwen3_next_layers, block_size=BLOCK_SIZE),
            ),
            ("llama with windows", tiny_llama, own_layers),
            (
                "llama with windows, paged",
                tiny_llama,
                functools.partial(llama_layers, block_size=BLOCK_SIZE),
            ),
        )
        for name, build, layers_of in cases:
            with self.subTest(name):
                mx.random.seed(1)
                model = build()
                mx.eval(model.parameters())

                make_layers = functools.partial(layers_of, model)
                outputs, sizes = decode_batch(model, requests, make_layers=make_layers)
                _, sizes_alone = decode_batch(
                    model, requests[:1], make_layers=make_layers
                )

                # Joins and leaves leave nothing behind: once settled, the
                # batch's cache holds the graph of one request decoding alone.
                self.assertLessEqual(max(sizes), GRAPH_LIMIT, sizes)
                self.assertEqual(set(sizes[settled]), {sizes_alone[-1]}, sizes)
                for request, given in zip(requests, outputs, strict=True):
                    expected = reference_log_probabilities(model, request)
                    self.assertTrue(mx.allclose(given, expected, atol=1e-4).item())

    def test_one_cache_in_two_entries_is_refused(self):
        layer = KVCache(
            num_heads=1, key_dim=4, dtype=mx.float32, token_storage=DenseTokenStorage
        )
        with self.assertRaises(ValueError):
            ModelCache([layer, layer])
        with self.assertRaises(ValueError):
            ModelCache([(layer, layer)])

    def test_arguments_are_checked(self):
        sizes = {"num_heads": 1, "key_dim": 4, "dtype": mx.float32}
        with self.assertRaises(ValueError):
            KVCache(**sizes, window=0, token_storage=DenseTokenStorage)
        token_storage = functools.partial(DenseTokenStorage, max_rollback=3)
        with self.assertRaises(ValueError):
            # More rollback room than the window keeps.
            KVCache(**sizes, window=2, token_storage=token_storage)

    def test_lengths_are_read_only(self):
        cache = ModelCache(
            [
                KVCache(
                    num_heads=1,
                    key_dim=4,
                    dtype=mx.float32,
                    token_storage=DenseTokenStorage,
                )
            ]
        )
        cache.allocate_sequence()
        with self.assertRaises(AttributeError):
            cache.lengths = (5,)

    def test_depends_on(self):
        # A pipeline stage ties its send to the cache, since a prefill evaluates
        # only the cache. Evaluating the cache must evaluate the tied arrays and
        # leave what the cache gives unchanged.
        mx.random.seed(0)
        model = tiny_qwen3_next()
        mx.eval(model.parameters())
        prompt = mx.random.randint(0, 64, (1, 6))
        token = mx.random.randint(0, 64, (1, 1))

        for name, block_size in (("dense", None), ("paged", BLOCK_SIZE)):
            with self.subTest(name):
                plain = ModelCache(qwen3_next_layers(model, block_size=block_size))
                tied = ModelCache(qwen3_next_layers(model, block_size=block_size))
                plain.allocate_sequence()
                tied.allocate_sequence()

                model(prompt, cache=plain.allocate_tokens(num_tokens=prompt.shape[1]))
                handles = tied.allocate_tokens(num_tokens=prompt.shape[1])
                model(prompt, cache=handles)

                # A lazy array for each layer, gated delta and attention alike.
                sent = [mx.ones((2,)) * index for index in range(len(handles))]
                for handle, array in zip(handles, sent, strict=True):
                    handle.depends_on(array)
                self.assertGreater(graph_size(sent), 0)
                mx.eval(tied.state)
                self.assertEqual(graph_size(sent), 0)

                want = model(token, cache=plain.allocate_tokens(num_tokens=1))
                got = model(token, cache=tied.allocate_tokens(num_tokens=1))
                self.assertTrue(mx.array_equal(want, got).item())

    def test_legacy_depends_on(self):
        # The old caches have the same method until they go.
        model = tiny_qwen3_next()
        mx.eval(model.parameters())
        caches = legacy_cache.make_prompt_cache(model)
        model(mx.array([[1, 2, 3]]), cache=caches)

        pair = legacy_cache.CacheList(legacy_cache.KVCache(), legacy_cache.KVCache())
        pair[0].update_and_fetch(mx.zeros((1, 2, 3, 16)), mx.zeros((1, 2, 3, 16)))

        sent = [mx.ones((2,)) * index for index in range(len(caches) + 1)]
        for cache, array in zip([*caches, pair], sent, strict=True):
            cache.depends_on(array)
        self.assertGreater(graph_size(sent), 0)
        mx.eval([cache.state for cache in caches], pair[0].state)
        self.assertEqual(graph_size(sent), 0)


class TestPrefixCache(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        mx.random.seed(0)
        cls.full_llama = full_attention_llama()
        # Heads of 32 dims: the smallest group MLX quantizes.
        cls.quantizable_llama = full_attention_llama(hidden_size=128)
        cls.llama = tiny_llama()
        cls.qwen3_next = tiny_qwen3_next()
        mx.eval(
            cls.full_llama.parameters(),
            cls.quantizable_llama.parameters(),
            cls.llama.parameters(),
            cls.qwen3_next.parameters(),
        )

    def models(self):
        """Each kind of model: full attention, with windows, and with states."""
        return [
            ("full attention", self.full_llama),
            ("windows", self.llama),
            ("states", self.qwen3_next),
        ]

    def storages(self) -> list[tuple[str, TokenStorageFactory]]:
        """Dense and paged storage, and dense storage capped past the prompts'
        sinks and lengths, which keeps no positions on their own."""
        return [
            ("dense", DenseTokenStorage),
            ("paged", functools.partial(PagedTokenStorage, block_size=4)),
            ("capped", functools.partial(DenseTokenStorage, max_kv_size=16)),
        ]

    def prefilled(
        self,
        model: nn.Module,
        prompt: Sequence[int],
        *,
        token_storage: TokenStorageFactory = DenseTokenStorage,
    ) -> ModelCache:
        cache = ModelCache(
            model.layer_caches(dtype=mx.float32, token_storage=token_storage)
        )
        cache.allocate_sequence()
        next_logits(model, cache, prompt)
        return cache

    def keep_tokens(
        self, store: PrefixCache, tokens: Sequence[int], *, kind: str = "assistant"
    ) -> None:
        """Keep ``tokens`` in ``store``, from a one-layer cache of zeros."""
        layer = KVCache(
            num_heads=1, key_dim=4, dtype=mx.float32, token_storage=DenseTokenStorage
        )
        cache = ModelCache([layer])
        cache.allocate_sequence()
        if tokens:
            write_zeros(cache, len(tokens))
        store.keep(tokens, cache=cache, sequence=0, kind=kind)

    def restored_lengths(
        self, store: PrefixCache, prompts: Sequence[Sequence[int]]
    ) -> list[int]:
        """How much of each prompt a one-layer cache restores."""
        layer = KVCache(
            num_heads=1, key_dim=4, dtype=mx.float32, token_storage=DenseTokenStorage
        )
        cache = ModelCache([layer])
        return [store.restore(prompt, cache=cache)[1] for prompt in prompts]

    def test_restore_matches_a_cold_prefill(self):
        prompt = list(range(3, 14))
        for name, model in self.models():
            for storage_name, token_storage in self.storages():
                with self.subTest(model=name, storage=storage_name):
                    store = PrefixCache()
                    cold = self.prefilled(
                        model, prompt[:8], token_storage=token_storage
                    )
                    store.keep(prompt[:8], cache=cold, sequence=0)
                    expected = next_logits(model, cold, prompt[8:])

                    restored = ModelCache(
                        model.layer_caches(
                            dtype=mx.float32, token_storage=token_storage
                        )
                    )
                    self.assertEqual(store.restore(prompt[:-1], cache=restored), (0, 8))
                    logits = next_logits(model, restored, prompt[8:])
                    # Not exact: a restored ring may be laid out apart.
                    self.assertTrue(mx.allclose(logits, expected, atol=1e-4))

    def test_longer_sequences_serve_their_prefixes(self):
        # Only where the cache rolls a sequence back that far: not past a
        # window's rollback room, nor any way with states.
        prompt = list(range(3, 14))
        for (name, model), expected in zip(self.models(), (5, 0, 0), strict=True):
            with self.subTest(model=name):
                store = PrefixCache()
                store.keep(prompt, cache=self.prefilled(model, prompt), sequence=0)
                restored = ModelCache(own_layers(model))
                self.assertEqual(store.restore(prompt, cache=restored), (0, 11))
                self.assertEqual(
                    store.restore(prompt[:5], cache=restored), (1, expected)
                )
                # Only the prefix is written.
                self.assertEqual(restored.longest, (11, expected))

        # The rolled-back sequence goes on as the cold one rolled back does.
        model = self.full_llama
        store = PrefixCache()
        cold = self.prefilled(model, prompt)
        store.keep(prompt, cache=cold, sequence=0)
        cold.rollback((6,))
        expected = next_logits(model, cold, prompt[5:8])
        restored = ModelCache(own_layers(model))
        store.restore(prompt[:5], cache=restored)
        logits = next_logits(model, restored, prompt[5:8])
        self.assertTrue(mx.array_equal(logits, expected))

    def test_keeps_drop_the_prefixes_they_serve(self):
        prompt = list(range(3, 14))
        for (name, model), expected in zip(self.models(), (1, 2, 2), strict=True):
            with self.subTest(model=name):
                store = PrefixCache()
                cache = self.prefilled(model, prompt[:6])
                store.keep(prompt[:6], cache=cache, sequence=0)
                next_logits(model, cache, prompt[6:])
                store.keep(prompt, cache=cache, sequence=0)
                self.assertEqual(len(store), expected)

    def test_keeps_spare_prefixes_of_later_kinds(self):
        store = PrefixCache()
        self.keep_tokens(store, [1, 2], kind="system")
        self.keep_tokens(store, [1, 2, 3])
        self.assertEqual(len(store), 2)

    def test_keeps_replace_prefixes_before_evicting(self):
        store = PrefixCache(max_sequences=2)
        for tokens in ([1, 2], [3, 4], [3, 4, 5]):
            self.keep_tokens(store, tokens)
        lengths = self.restored_lengths(store, [[1, 2], [3, 4, 5]])
        self.assertEqual(lengths, [2, 3])

    def test_evicted_keeps_leave_their_prefixes(self):
        store = PrefixCache()
        self.keep_tokens(store, [1, 2])
        store = PrefixCache(max_bytes=3 * store.nbytes)
        self.keep_tokens(store, [1, 2])
        self.keep_tokens(store, [7, 8, 9, 10], kind="user")
        self.keep_tokens(store, [1, 2, 3])  # evicted at once
        self.assertEqual(self.restored_lengths(store, [[1, 2, 3]]), [2])

    def test_keeping_again_keeps_the_later_kind(self):
        store = PrefixCache(max_sequences=2)
        self.keep_tokens(store, [1, 2], kind="system")
        for tokens in ([1, 2], [5, 6], [7, 8]):
            self.keep_tokens(store, tokens)
        lengths = self.restored_lengths(store, [[1, 2], [5, 6]])
        self.assertEqual(lengths, [2, 0])

    def test_eviction_order(self):
        store = PrefixCache(max_sequences=2)
        for tokens in ([1, 2], [2, 3], [3, 4]):
            self.keep_tokens(store, tokens)
        lengths = self.restored_lengths(store, [[1, 2], [2, 3], [3, 4]])
        self.assertEqual(lengths, [0, 2, 2])

        # The oldest go first, from the earliest kind that holds at least as
        # many as the next: assistant sequences before user ones.
        self.keep_tokens(store, [4, 5], kind="user")
        lengths = self.restored_lengths(store, [[2, 3], [3, 4], [4, 5]])
        self.assertEqual(lengths, [0, 2, 2])
        self.keep_tokens(store, [5, 6])
        self.keep_tokens(store, [6, 7])
        lengths = self.restored_lengths(store, [[5, 6], [6, 7], [4, 5]])
        self.assertEqual(lengths, [0, 2, 2])

    def test_byte_budget(self):
        store = PrefixCache()
        self.keep_tokens(store, [1, 2, 3, 4])
        nbytes = store.nbytes

        store = PrefixCache(max_bytes=nbytes)
        self.keep_tokens(store, [1, 2, 3, 4])
        self.keep_tokens(store, [5, 6, 7, 8])
        self.assertEqual((len(store), store.nbytes), (1, nbytes))
        lengths = self.restored_lengths(store, [[1, 2, 3, 4], [5, 6, 7, 8]])
        self.assertEqual(lengths, [0, 4])

    def test_keeps_skip_empty_and_oversized_sequences(self):
        store = PrefixCache()
        self.keep_tokens(store, [])
        self.assertEqual(len(store), 0)

        self.keep_tokens(store, [1, 2])
        store = PrefixCache(max_bytes=store.nbytes)
        self.keep_tokens(store, [1, 2, 3])
        self.assertEqual(len(store), 0)

    def test_restores_keep_the_rollback_room(self):
        # A sequence kept after a rollback restores no deeper rollback than it
        # could make.
        token_storage = functools.partial(DenseTokenStorage, max_rollback=2)
        prompt = list(range(3, 15))
        cache = self.prefilled(self.llama, prompt[:12], token_storage=token_storage)
        cache.rollback((2,))
        store = PrefixCache()
        store.keep(prompt[:10], cache=cache, sequence=0)

        restored = ModelCache(
            self.llama.layer_caches(dtype=mx.float32, token_storage=token_storage)
        )
        self.assertEqual(store.restore(prompt[:10], cache=restored), (0, 10))
        self.assertEqual(restored.longest, (12,))
        with self.assertRaises(ValueError):
            restored.rollback((1,))

    def test_quantized_sequences(self):
        # As written until 6 tokens, then 8 bits: restored in 8 bits, exactly.
        q8 = QuantizedEncoding(bits=8, group_size=32)
        token_storage = functools.partial(
            DenseTokenStorage, encoding_policy=EncodingPolicy(q8, from_length=6)
        )
        model = self.quantizable_llama
        prompt = list(range(3, 14))
        store = PrefixCache()
        cold = self.prefilled(model, prompt[:8], token_storage=token_storage)
        store.keep(prompt[:8], cache=cold, sequence=0)
        expected = next_logits(model, cold, prompt[8:])

        restored = ModelCache(
            model.layer_caches(dtype=mx.float32, token_storage=token_storage)
        )
        self.assertEqual(store.restore(prompt[:-1], cache=restored), (0, 8))
        self.assertEqual(restored.storages[0].encoding, q8)
        logits = next_logits(model, restored, prompt[8:])
        self.assertTrue(mx.array_equal(logits, expected))

    def test_refusals(self):
        store = PrefixCache()
        prompt = list(range(3, 11))
        cache = self.prefilled(self.llama, prompt)
        with self.assertRaises(ValueError):
            store.keep(prompt[:5], cache=cache, sequence=0)  # not what it holds
        with self.assertRaises(ValueError):
            store.keep(prompt, cache=cache, sequence=0, kind="tool")
        for arguments in ({"max_sequences": -1}, {"max_bytes": -1}):
            with self.subTest(**arguments), self.assertRaises(ValueError):
                PrefixCache(**arguments)


if __name__ == "__main__":
    unittest.main()
