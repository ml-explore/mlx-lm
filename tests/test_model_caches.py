# Copyright © 2026 Apple Inc.

"""Every model's layer_caches give the logits of the model run over the whole
sequence without a cache: for one sequence, a token at a time after the prompt,
also after rollbacks and under an encoding, and for requests that join and leave
a decoding batch. Every model reads its cached keys and values through the
handles, or refuses an encoding."""

import dataclasses
import functools
import pkgutil
import types
import unittest
from collections.abc import Callable

import mlx.core as mx
import mlx.nn as nn

import mlx_lm.models
from mlx_lm.cache import (
    DenseTokenStorage,
    IdentityEncoding,
    LengthEncodingPolicy,
    TokenStorageFactory,
)
from tests.test_cache import Request, decode_batch, reference_log_probabilities
from tests.tiny_models import (
    full_attention_a,
    full_attention_b,
    sliding_windows,
    special,
    state_caches,
)

PACKAGES = sorted(
    info.name for info in pkgutil.iter_modules(mlx_lm.models.__path__) if info.ispkg
)
# Each package has a tiny model in one group.
GROUPS = (full_attention_a, full_attention_b, sliding_windows, state_caches, special)

PROMPT_LENGTH = 7
NUM_DECODE_STEPS = 3
# The prompt in one forward, then in two that end on the same position.
PROMPT_CHUNKS = ((PROMPT_LENGTH,), (4, 3))
# No room to roll back, and the room of a speculative round, which makes window
# layers keep more positions. With room, each decode step first writes that many
# other tokens and rolls them back, as far as the cache allows.
MAX_ROLLBACKS = (0, 2)
# Encoded from this length on: the encoding switches between the prompt's two
# chunks.
ENCODED_FROM = 5
# Requests decoding together, as prompt length, number of tokens and join step:
# the second has nothing to prefill, and the first two leave together.
SCHEDULE = ((5, 9, 0), (1, 4, 1), (3, 6, 2))
ATOL = 1e-4
# Changing the second to last token must move the last logits by at least this
# much, or matching them within ATOL would show little.
HISTORY_EFFECT = 100 * ATOL
# Below every tiny model's vocabulary.
NUM_TOKEN_IDS = 32
# Packages with a stopgap cache of their own: it holds one sequence, so they
# can't decode in a batch, and refuses an encoding it can't keep.
OWN_CACHE = frozenset({"deepseek_v41"})
# Packages whose sparse attention picks key columns, which a capped ring
# reorders: they refuse a max_kv_size cap.
SPARSE_ATTENTION = frozenset(
    {"deepseek_v32", "glm_moe_dsa", "minimax_m3_vl", "qwen4_exp"}
)
# Packages whose layers read their cached keys or values themselves, not through
# the handle (MLA's latents and rope keys; softcapping, block-sparse, float32
# or tiled attention): their RawKVCache keeps them as written and refuses an
# encoding.
RAW_KV_CACHE = frozenset(
    {
        "bailing_hybrid",
        "bailing_moe_v3",
        "deepseek_v3",
        "deepseek_v32",
        "gemma2",
        "glm4_moe_lite",
        "glm_moe_dsa",
        "kimi_k25",
        "kimi_k3",
        "kimi_linear",
        "kimi_vl",
        "longcat_flash",
        "longcat_flash_ngram",
        "mistral4",
        "phi",
        "phi3small",
        "phixtral",
        "plamo",
        "stablelm",
    }
)


def reference_logits(model: nn.Module, tokens: mx.array) -> list[mx.array]:
    """The logits at the prompt's last token and at each decode step, from one
    forward over the whole sequence without a cache."""
    logits = model(tokens)
    num_tokens = tokens.shape[1]
    return [logits[:, position] for position in range(PROMPT_LENGTH - 1, num_tokens)]


def layer_cache_logits(
    model: nn.Module,
    tokens: mx.array,
    *,
    prompt_chunks: tuple[int, ...],
    token_storage: TokenStorageFactory,
    num_rolled_back: int = 0,
) -> list[mx.array]:
    """The same logits through a ModelCache: the prompt in chunks, then one token
    per forward, each after ``num_rolled_back`` others written and rolled back."""
    cache = model.create_cache(token_storage=token_storage)
    cache.allocate_sequence()
    if cache.max_rollback is not None:
        num_rolled_back = min(num_rolled_back, cache.max_rollback)

    start = 0
    for chunk in prompt_chunks:
        chunk_tokens = tokens[:, start : start + chunk]
        last_logits = model(
            chunk_tokens, cache=cache.allocate_tokens(num_tokens=chunk)
        )[:, -1]
        start += chunk

    logits = [last_logits]
    for position in range(start, tokens.shape[1]):
        if num_rolled_back:
            others = mx.random.randint(0, NUM_TOKEN_IDS, (1, num_rolled_back))
            model(others, cache=cache.allocate_tokens(num_tokens=num_rolled_back))
            cache.rollback((num_rolled_back,))
        step = tokens[:, position : position + 1]
        logits.append(model(step, cache=cache.allocate_tokens(num_tokens=1))[:, -1])
    return logits


def scheduled_requests() -> tuple[Request, ...]:
    return tuple(
        Request(
            tokens=tuple(mx.random.randint(0, NUM_TOKEN_IDS, (num_tokens,)).tolist()),
            prompt_length=prompt_length,
            join_step=join_step,
        )
        for prompt_length, num_tokens, join_step in SCHEDULE
    )


@dataclasses.dataclass(frozen=True)
class RenamedIdentity(IdentityEncoding):
    """Rows as written, under an encoding that isn't the identity."""


class TestModelCaches(unittest.TestCase):
    def check_group(self, group: types.ModuleType) -> None:
        for package, build in group.TINY_MODELS.items():
            with self.subTest(package=package):
                self.check_model(
                    build,
                    batched=package not in OWN_CACHE,
                    encodable=package not in RAW_KV_CACHE | OWN_CACHE,
                )

    def check_model(
        self,
        build: Callable[[], nn.Module],
        *,
        batched: bool = True,
        encodable: bool = True,
    ) -> None:
        mx.random.seed(0)
        model = build()
        mx.eval(model.parameters())
        tokens = mx.random.randint(
            0, NUM_TOKEN_IDS, (1, PROMPT_LENGTH + NUM_DECODE_STEPS)
        )
        expected = reference_logits(model, tokens)

        with self.subTest("the tokens before matter"):
            num_tokens = tokens.shape[1]
            second_to_last = mx.arange(num_tokens) == num_tokens - 2
            changed = mx.where(second_to_last, (tokens + 1) % NUM_TOKEN_IDS, tokens)
            effect = mx.abs(reference_logits(model, changed)[-1] - expected[-1]).max()
            self.assertGreater(effect.item(), HISTORY_EFFECT)

        for max_rollback in MAX_ROLLBACKS:
            for prompt_chunks in PROMPT_CHUNKS:
                with self.subTest(
                    max_rollback=max_rollback, prompt_chunks=prompt_chunks
                ):
                    token_storage = functools.partial(
                        DenseTokenStorage, max_rollback=max_rollback
                    )
                    given = layer_cache_logits(
                        model,
                        tokens,
                        prompt_chunks=prompt_chunks,
                        token_storage=token_storage,
                        num_rolled_back=max_rollback,
                    )
                    self.check_steps(expected, given)

        if encodable:
            with self.subTest("encoded"):
                policy = LengthEncodingPolicy(
                    RenamedIdentity(), from_length=ENCODED_FROM
                )
                token_storage = functools.partial(
                    DenseTokenStorage,
                    max_rollback=MAX_ROLLBACKS[-1],
                    encoding_policy=policy,
                )
                given = layer_cache_logits(
                    model,
                    tokens,
                    prompt_chunks=PROMPT_CHUNKS[-1],
                    token_storage=token_storage,
                    num_rolled_back=MAX_ROLLBACKS[-1],
                )
                self.check_steps(expected, given)

        if not batched:
            return
        with self.subTest(batch=SCHEDULE):
            requests = scheduled_requests()
            make_layers = functools.partial(
                model.layer_caches,
                dtype=model.compute_dtype,
                token_storage=DenseTokenStorage,
            )
            outputs, _ = decode_batch(model, requests, make_layers=make_layers)
            for index, (request, given) in enumerate(
                zip(requests, outputs, strict=True)
            ):
                want = reference_log_probabilities(model, request)
                close = mx.allclose(want, given, atol=ATOL).item()
                self.assertTrue(close, f"request {index} differs")

    def check_steps(self, expected: list[mx.array], given: list[mx.array]) -> None:
        for step, (want, got) in enumerate(zip(expected, given, strict=True)):
            close = mx.allclose(want, got, atol=ATOL).item()
            self.assertTrue(close, f"step {step} differs")

    def test_full_attention_a(self) -> None:
        self.check_group(full_attention_a)

    def test_full_attention_b(self) -> None:
        self.check_group(full_attention_b)

    def test_sliding_windows(self) -> None:
        self.check_group(sliding_windows)

    def test_state_caches(self) -> None:
        self.check_group(state_caches)

    def test_special(self) -> None:
        self.check_group(special)

    def test_mistral3_language_models(self) -> None:
        # mistral3 runs a language model from another package.
        for package, text_config in sliding_windows.MISTRAL3_LANGUAGE_MODELS.items():
            with self.subTest(language_model=package):
                build = functools.partial(
                    sliding_windows.tiny_mistral3_with, text_config
                )
                self.check_model(build, encodable=package not in RAW_KV_CACHE)

    def test_softcapped_gear(self) -> None:
        # Softcapped attention reads its rows itself, from a RawKVCache.
        build = functools.partial(state_caches.tiny_gear, attn_logit_softcapping=5.0)
        self.check_model(build, encodable=False)
        token_storage = functools.partial(
            DenseTokenStorage, encoding_policy=LengthEncodingPolicy(RenamedIdentity())
        )
        with self.assertRaises(ValueError):
            build().create_cache(token_storage=token_storage)

    def test_packages_that_read_their_rows_refuse_encodings(self) -> None:
        # Every other package reads its rows through the handles, which follow
        # any encoding: here one without groups for the tiny heads to fit.
        token_storage = functools.partial(
            DenseTokenStorage, encoding_policy=LengthEncodingPolicy(RenamedIdentity())
        )
        for group in GROUPS:
            for package, build in group.TINY_MODELS.items():
                with self.subTest(package=package):
                    model = build()
                    if package in RAW_KV_CACHE | OWN_CACHE:
                        with self.assertRaises(ValueError):
                            model.create_cache(token_storage=token_storage)
                    else:
                        model.create_cache(token_storage=token_storage)

    def test_sparse_attention_refuses_caps(self) -> None:
        token_storage = functools.partial(DenseTokenStorage, max_kv_size=8)
        for group in GROUPS:
            for package, build in group.TINY_MODELS.items():
                if package in SPARSE_ATTENTION:
                    with self.subTest(package=package), self.assertRaises(ValueError):
                        build().create_cache(token_storage=token_storage)

    def test_every_package_is_listed_once(self) -> None:
        listed = sorted(package for group in GROUPS for package in group.TINY_MODELS)
        self.assertEqual(listed, PACKAGES)


if __name__ == "__main__":
    unittest.main()
