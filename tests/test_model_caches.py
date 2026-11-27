# Copyright © 2026 Apple Inc.

"""Every model's layer_caches give the logits of the model run over the whole
sequence without a cache: for one sequence, a token at a time after the prompt,
and for requests that join and leave a decoding batch."""

import functools
import pkgutil
import types
import unittest
from typing import Callable

import mlx.core as mx
import mlx.nn as nn

import mlx_lm.models
from mlx_lm.cache import DenseAllocator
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
# Each package has a tiny model in one group, or one group lists it as not yet
# checked.
GROUPS = (full_attention_a, full_attention_b, sliding_windows, state_caches, special)

PROMPT_LENGTH = 7
NUM_DECODE_STEPS = 3
# The prompt in one forward, then in two that end on the same position.
PROMPT_CHUNKS = ((PROMPT_LENGTH,), (4, 3))
# No room to roll back, and the room of a speculative round, which makes window
# layers keep more positions.
MAX_ROLLBACKS = (0, 2)
# Requests decoding together, as prompt length, number of tokens and join step:
# the second has nothing to prefill, and the first two leave together.
SCHEDULE = ((5, 9, 0), (1, 4, 1), (3, 6, 2))
ATOL = 1e-4
# Changing the second to last token must move the last logits by at least this
# much, or matching them within ATOL would show little.
HISTORY_EFFECT = 100 * ATOL
# Below every tiny model's vocabulary.
NUM_TOKEN_IDS = 32
# Packages whose caches hold one sequence, so they can't decode in a batch.
ONE_SEQUENCE = frozenset({"deepseek_v41"})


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
    max_rollback: int,
) -> list[mx.array]:
    """The same logits through a ModelCache: the prompt in chunks, then one token
    per forward."""
    cache = model.create_cache(allocator=DenseAllocator(max_rollback=max_rollback))
    cache.allocate_sequence()

    start = 0
    for chunk in prompt_chunks:
        chunk_tokens = tokens[:, start : start + chunk]
        last_logits = model(
            chunk_tokens, cache=cache.allocate_tokens(num_tokens=chunk)
        )[:, -1]
        start += chunk

    logits = [last_logits]
    for position in range(start, tokens.shape[1]):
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


class TestModelCaches(unittest.TestCase):
    def check_group(self, group: types.ModuleType) -> None:
        for package, build in group.TINY_MODELS.items():
            with self.subTest(package=package):
                self.check_model(build, batched=package not in ONE_SEQUENCE)

    def check_model(
        self, build: Callable[[], nn.Module], *, batched: bool = True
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
                    given = layer_cache_logits(
                        model,
                        tokens,
                        prompt_chunks=prompt_chunks,
                        max_rollback=max_rollback,
                    )
                    for step, (want, got) in enumerate(
                        zip(expected, given, strict=True)
                    ):
                        close = mx.allclose(want, got, atol=ATOL).item()
                        self.assertTrue(close, f"step {step} differs")

        if not batched:
            return
        with self.subTest(batch=SCHEDULE):
            requests = scheduled_requests()
            make_layers = functools.partial(
                model.layer_caches,
                dtype=model.compute_dtype,
                allocator=DenseAllocator(),
            )
            outputs, _ = decode_batch(model, requests, make_layers=make_layers)
            for index, (request, given) in enumerate(
                zip(requests, outputs, strict=True)
            ):
                want = reference_log_probabilities(model, request)
                close = mx.allclose(want, given, atol=ATOL).item()
                self.assertTrue(close, f"request {index} differs")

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
                self.check_model(build)

    def test_every_package_is_listed_once(self) -> None:
        listed = sorted(
            package
            for group in GROUPS
            for package in (*group.TINY_MODELS, *group.NOT_YET_CHECKED)
        )
        self.assertEqual(listed, PACKAGES)


if __name__ == "__main__":
    unittest.main()
