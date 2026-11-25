# Copyright © 2026 Apple Inc.

from collections.abc import Sequence
from typing import Any

import mlx.core as mx

from .layers import LayerCache, TokenSpan

LayerEntry = LayerCache | tuple[LayerCache, ...]


class ModelCache:
    """A model's layer caches for sequences numbered from 0."""

    def __init__(self, layers: Sequence[LayerEntry]):
        self.layers = list(layers)
        self._caches: list[LayerCache] = []
        for entry in self.layers:
            if isinstance(entry, tuple):
                self._caches.extend(entry)
            else:
                self._caches.append(entry)
        self.lengths: list[int] = []
        self._longest: list[int] = []

    @property
    def num_sequences(self) -> int:
        return len(self.lengths)

    def add_sequence(self) -> int:
        sequence = self.num_sequences
        for cache in self._caches:
            cache.add_sequence(sequence)
        self.lengths.append(0)
        self._longest.append(0)
        return sequence

    def remove_sequences(self, sequences: Sequence[int]) -> list[int]:
        """The last sequences move into the gaps. Returns the old index of each
        remaining sequence."""
        remaining = list(range(self.num_sequences))
        for sequence in sorted(set(sequences), reverse=True):
            remaining[sequence] = remaining[-1]
            remaining.pop()
        for cache in self._caches:
            cache.keep_sequences(remaining)
        self.lengths = [self.lengths[old] for old in remaining]
        self._longest = [self._longest[old] for old in remaining]
        return remaining

    def begin(self, num_tokens: int, *, sequence: int | None = None) -> list[Any]:
        """Start a forward of ``num_tokens`` tokens for every sequence, or one.
        Returns the handles to pass to the model."""
        if num_tokens < 1:
            raise ValueError(f"A forward adds at least 1 token, not {num_tokens}.")
        if self.num_sequences == 0:
            raise ValueError("The cache has no sequences.")
        if sequence is None:
            sequences = slice(0, self.num_sequences)
        elif 0 <= sequence < self.num_sequences:
            sequences = slice(sequence, sequence + 1)
        else:
            raise ValueError(f"The cache has no sequence {sequence}.")
        starts = tuple(self.lengths[sequences])
        span = TokenSpan(sequences, starts, num_tokens, mx.array(starts))
        handles: list[Any] = []
        for entry in self.layers:
            if isinstance(entry, tuple):
                handles.append(tuple(cache.begin(span) for cache in entry))
            else:
                handles.append(entry.begin(span))
        for b in range(sequences.start, sequences.stop):
            self.lengths[b] += num_tokens
            self._longest[b] = max(self._longest[b], self.lengths[b])
        return handles

    def rollback(self, num_tokens: Sequence[int]) -> None:
        """Drop the last ``num_tokens[b]`` tokens of each sequence b, if every
        layer allows it."""
        if len(num_tokens) != self.num_sequences:
            raise ValueError(
                f"Give one count for each of the {self.num_sequences} sequences."
            )
        for b, (n, length) in enumerate(zip(num_tokens, self.lengths)):
            if not 0 <= n <= length:
                raise ValueError(
                    f"Sequence {b} holds {length} tokens; it cannot drop {n}."
                )
        new_lengths = [length - n for length, n in zip(self.lengths, num_tokens)]
        for cache in self._caches:
            cache.check_rollback(
                lengths=self.lengths, new_lengths=new_lengths, longest=self._longest
            )
        self.lengths = new_lengths

    @property
    def nbytes(self) -> int:
        return sum(cache.nbytes for cache in self._caches)
