# Copyright © 2026 Apple Inc.

import unittest
from itertools import product
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
from model_parallel_tests import Group

from mlx_lm.models import muse_spark
from mlx_lm.models.cache import (
    BatchKVCache,
    BatchRotatingKVCache,
    QuantizedKVCache,
    RotatingKVCache,
)
from mlx_lm.models.muse_spark import layers as muse_layers
from mlx_lm.models.muse_spark import model as muse_model

# Layers 0-2 are sliding (window 64) with RoPE, layer 3 is full and NoPE.
# head_dim 64: a head size of the fused attention kernel (window blocks).
CONFIG = {
    "model_type": "muse_spark",
    "text_config": {
        "vocab_size": 256,
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "layer_rope_theta": [10000.0, 10000.0, 10000.0, 0],
        "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
        "sliding_window": 64,
        "final_logit_softcapping": 20.0,
        "output_multiplier": 2**-0.5,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "moe_hidden_size": 32,
        "moe_intermediate_size": 32,
        "routed_scaling_factor": 1.5,
    },
}

ONE_CALL = patch.object(muse_layers, "WINDOW_QUERY_BLOCK", 1 << 30)


def create_model(dtype=mx.bfloat16, **text):
    mx.random.seed(0)
    config = {**CONFIG, "text_config": {**CONFIG["text_config"], **text}}
    model = muse_spark.Model(muse_spark.ModelArgs.from_dict(config))
    # Random router and residual gates: with the zero defaults every token
    # picks the same experts.
    for layer in model.layers:
        gate = layer.mlp.gate
        gate.weight = mx.random.normal(gate.weight.shape) * 0.5
        bias = gate.e_score_correction_bias
        gate.e_score_correction_bias = mx.random.normal(bias.shape) * 0.1
        dim = layer.add_attn_alpha.shape[-1]
        coefficients = muse_layers.residual_gate_coefficients
        layer.add_attn_alpha, layer.add_attn_beta = coefficients(
            mx.random.normal((dim,))
        )
        layer.add_ffn_alpha, layer.add_ffn_beta = coefficients(mx.random.normal((dim,)))
    model.set_dtype(dtype)
    mx.eval(model.parameters())
    return model


def run(model, tokens, schedule, cache=None):
    """The logits of every position and the cache. Ints in schedule are prefill
    chunks, ("d", n) are n greedy decode steps."""
    cache = model.make_cache() if cache is None else cache
    out, pos = [], 0
    for item in schedule:
        if isinstance(item, tuple):
            for _ in range(item[1]):
                y = mx.argmax(out[-1][:, -1:], axis=-1)
                out.append(model(y, cache=cache))
                mx.eval(out[-1])
            continue
        out.append(model(tokens[:, pos : pos + item], cache=cache))
        mx.eval(out[-1], [c.state for c in cache])
        pos += item
    return mx.concatenate(out, axis=1), cache


def tokens_for(schedule, batch=1, vocab=256):
    n = sum(x for x in schedule if isinstance(x, int))
    return mx.random.randint(0, vocab, (batch, n), key=mx.random.key(1))


def devices():
    return [mx.cpu] + ([mx.gpu] if mx.metal.is_available() else [])


def counting_sdpa():
    """A wrapper of MLX's attention and the list of its calls: (queries, keys)."""
    sdpa = mx.fast.scaled_dot_product_attention
    calls = []

    def counting(queries, keys, *args, **kwargs):
        calls.append((queries.shape[2], keys.shape[2]))
        return sdpa(queries, keys, *args, **kwargs)

    return patch.object(mx.fast, "scaled_dot_product_attention", counting), calls


def window_calls(calls, schedule):
    """The queries of each block call (fewer queries than the chunk)."""
    return [q for q, _ in calls if q > 1 and q not in schedule]


class TestMuseSparkPrefill(unittest.TestCase):
    @unittest.skipIf(not mx.metal.is_available(), "Window blocks run on the GPU.")
    def test_window_blocks_match_one_call(self):
        # Odd chunks, decode steps (the sliding caches rotate), then more
        # chunks. In 1071, the oldest key of a block is the last key of a 64-key group.
        # 4500 reads more than 4096 keys: below that, unfused attention is exact too.
        schedule = [300, 129, 65, ("d", 3), 257, 3, 1071, 4500]
        tokens = tokens_for(schedule)
        # Every listed head size: on a chip where one has no fused kernel, this fails.
        dtypes = (mx.bfloat16, mx.float16, mx.float32)
        block_64 = patch.object(muse_layers, "WINDOW_QUERY_BLOCK", 64)
        with mx.stream(mx.gpu):
            for dtype, head_dim in product(dtypes, muse_layers.WINDOW_HEAD_DIMS):
                model = create_model(dtype, head_dim=head_dim)
                with ONE_CALL:
                    expected, _ = run(model, tokens, schedule)
                with self.subTest(dtype=dtype, head_dim=head_dim):
                    counting, calls = counting_sdpa()
                    with counting, block_64:
                        out, cache = run(model, tokens, schedule)
                    self.assertTrue(mx.array_equal(expected, out))
                    self.assertIsInstance(cache[0], RotatingKVCache)
                    # The blocks ran: at most 64 queries of a longer chunk each.
                    blocks = window_calls(calls, schedule)
                    self.assertTrue(blocks and max(blocks) <= 64)

    @unittest.skipIf(not mx.metal.is_available(), "Window blocks run on the GPU.")
    def test_window_blocks_with_a_long_window(self):
        # Muse Spark's window and prefill step (2048), two sequences: the first chunk
        # has the mask "causal" (one call); each block of the next one reads keys up
        # to 2047 back. Then no cache (as in an evaluation run).
        schedule = [2048, 2048]
        tokens = tokens_for(schedule, batch=2)
        model = create_model(sliding_window=2048)
        with ONE_CALL:
            expected, _ = run(model, tokens, schedule)
            no_cache = model(tokens[:, :2100])
        # (queries, keys) of each call: 3 sliding layers, 1 full layer. A block
        # reads the 2047 keys before its first query and its own 512 keys.
        counting, calls = counting_sdpa()
        with counting:
            out, _ = run(model, tokens, schedule)
        self.assertTrue(mx.array_equal(expected, out))
        first, full = [(2048, 2048)] * 4, [(2048, 4096)]
        self.assertEqual(calls, first + [(512, 2559)] * 12 + full)
        self.assertTrue(mx.array_equal(no_cache, model(tokens[:, :2100])))

    def test_window_blocks_off(self):
        # One call: left-padded queries see no keys (the output depends on the call),
        # quantized keys are tuples, head_dim 16 has no fused attention kernel.
        def padded_cache(model):
            return [
                (
                    BatchRotatingKVCache(c.max_size, [0, 37])
                    if isinstance(c, RotatingKVCache)
                    else BatchKVCache([0, 37])
                )
                for c in model.make_cache()
            ]

        def quantized_cache(model):
            return [QuantizedKVCache(group_size=64, bits=8) for _ in model.layers]

        cases = [
            ("left padding", 64, padded_cache, [300, ("d", 3), 600], 2),
            ("quantized cache", 64, quantized_cache, [600, ("d", 3), 700], 1),
            ("head_dim 16", 16, muse_spark.Model.make_cache, [4500], 1),
        ]
        for name, head_dim, make_cache, schedule, batch in cases:
            with self.subTest(name):
                model = create_model(head_dim=head_dim)
                tokens = tokens_for(schedule, batch)
                caches = [make_cache(model) for _ in range(2)]
                with ONE_CALL:
                    expected, _ = run(model, tokens, schedule, caches[0])
                counting, calls = counting_sdpa()
                with counting, patch.object(muse_layers, "WINDOW_QUERY_BLOCK", 64):
                    out, _ = run(model, tokens, schedule, caches[1])
                self.assertTrue(mx.array_equal(expected, out))
                self.assertFalse(window_calls(calls, schedule))

    def test_window_blocks_one_call_on_cpu(self):
        # Some ops give other results for fewer rows on the CPU.
        q = mx.zeros((1, 4, 1024, 64))
        k = mx.zeros((1, 2, 1024, 64))
        mask = mx.ones((1024, 1024), dtype=mx.bool_)
        # (queries, keys) of each call on the GPU: two blocks.
        counting, calls = counting_sdpa()
        with counting:
            for device in devices():
                calls.clear()
                with mx.stream(device):
                    muse_layers.windowed_attention(
                        q, k, k, cache=None, scale=1.0, mask=mask, window=64
                    )
                expected = (
                    [(512, 512), (512, 576)] if device == mx.gpu else [(1024, 1024)]
                )
                self.assertEqual(calls, expected, device)

    def test_own_rows_of_4_ranks(self):
        # The token split of 23 rows on 4 ranks: all ranks keep the last 3 rows.
        # The stand-in collectives see the inputs of all ranks.
        N, m, rows = 4, 5, 23
        parts = [mx.random.normal((rows, 8), key=mx.random.key(r)) for r in range(N)]
        total = sum(parts[1:], parts[0])
        own = [muse_layers.own_rows(total, Group(r, N)) for r in range(N)]
        for r in range(N):

            def sum_scatter(x, group, r=r):
                return sum(p[: x.shape[0]] for p in parts)[r * m : (r + 1) * m]

            def all_sum(x, group):
                return sum(p[rows - x.shape[0] :] for p in parts)

            def all_gather(x, group):
                return mx.concatenate([o[: x.shape[0]] for o in own])

            with (
                patch.object(mx.distributed, "sum_scatter", sum_scatter),
                patch.object(mx.distributed, "all_sum", all_sum),
                patch.object(mx.distributed, "all_gather", all_gather),
            ):
                group = Group(r, N)
                summed = muse_layers.sum_own_rows(parts[r], group)
                self.assertTrue(mx.array_equal(summed, own[r]), r)
                gathered = muse_layers.gather_rows(own[r], group, rows)
                self.assertTrue(mx.array_equal(gathered, total), r)

    def test_token_split_conditions(self):
        # The token split needs 2 or more ranks with sum_scatter, no pipeline, a
        # cache, the GPU and TOKEN_SPLIT_MIN_ROWS rows per rank.
        # model_parallel_tests.py checks its results.
        def text_model(size=2, sum_scatter=True, **text):
            model = create_model(**text)

            # The backend for the sum_scatter probe of Model.shard.
            def fake_sum_scatter(x, group):
                if not sum_scatter:
                    raise RuntimeError("[ring] sum_scatter not supported.")
                return x[: x.shape[0] // group.size()]

            with patch.object(mx.distributed, "sum_scatter", fake_sum_scatter):
                model.shard(Group(0, size))
            return model.model.language_model, model.make_cache()

        text, cache = text_model()
        text4, cache4 = text_model(size=4, num_key_value_heads=4)
        stage, stage_cache = text_model()
        stage.pipeline(Group(0, 2))
        # (text model, cache, (B, L), rows of the split on the GPU)
        cases = [
            (text, cache, (1, 511), None),
            (text, cache, (1, 512), 512),
            (text, cache, (1, 513), 513),
            (text, cache, (2, 256), 512),
            # 4 ranks: from 1024 rows; the last 3 rows are on all ranks.
            (text4, cache4, (1, 1023), None),
            (text4, cache4, (1, 1027), 1027),
            # No cache (training), one rank, no sum_scatter, a pipeline stage.
            (text, [None] * len(cache), (1, 1024), None),
            (*text_model(size=1), (1, 1024), None),
            (*text_model(sum_scatter=False), (1, 1024), None),
            (*text_model(4, sum_scatter=False, num_key_value_heads=4), (1, 1024), None),
            (stage, stage_cache, (1, 1024), None),
        ]
        for device in devices():
            with self.subTest(device=device), mx.stream(device):
                for model, c, shape, rows in cases:
                    expected = rows if device == mx.gpu else None
                    h = mx.zeros((*shape, 64))
                    self.assertEqual(model._token_split_rows(h, c), expected)

    @unittest.skipIf(not mx.metal.is_available(), "The token split runs on the GPU.")
    def test_pooler_own_rows_match_all_rows(self):
        # The split runs the pooler and unpooler on the rows of this rank. MLX picks
        # the matmul kernel by the number of rows: Muse Spark's sizes (bf16, 8-bit as
        # in oQ4e) give the same results from TOKEN_SPLIT_MIN_ROWS rows per rank.
        mx.random.seed(0)
        m = muse_model.TOKEN_SPLIT_MIN_ROWS
        for dims in [(8192, 4096), (4096, 8192)]:
            linear = nn.Linear(*dims, bias=False)
            linear.set_dtype(mx.bfloat16)
            quantized = nn.QuantizedLinear.from_linear(linear, group_size=64, bits=8)
            for layer, (N, tail) in product(
                [linear, quantized], [(2, 0), (2, 1), (4, 3), (8, 7)]
            ):
                x = mx.random.normal((N * m + tail, dims[0])).astype(mx.bfloat16)
                full = layer(x)
                for r in range(N):
                    own = layer(muse_layers.own_rows(x, Group(r, N)))
                    expected = muse_layers.own_rows(full, Group(r, N))
                    message = (dims, type(layer).__name__, N, r)
                    self.assertTrue(mx.array_equal(own, expected), message)


if __name__ == "__main__":
    unittest.main()
