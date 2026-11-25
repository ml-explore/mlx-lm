# Copyright © 2026 Apple Inc.

from collections.abc import Sequence
from typing import Any

import mlx.core as mx

from mlx_lm.cache.layers import LayerCache, LayerCacheHandle, TokenSpan

__all__ = ["LayerEntry", "ModelCache"]

LayerEntry = LayerCache | tuple[LayerCache, ...]


class ModelCache:
    """A model's layer caches for sequences numbered from 0."""

    def __init__(self, layers: Sequence[LayerEntry]):
        self._layers = list(layers)
        self._caches: list[LayerCache] = []
        for entry in self._layers:
            if isinstance(entry, tuple):
                self._caches.extend(entry)
            else:
                self._caches.append(entry)

        self.lengths: list[int] = []
        self._longest: list[int] = []

    def add_sequence(self) -> int:
        sequence = self.num_sequences
        for cache in self._caches:
            cache.add_sequence(sequence)

        self.lengths.append(0)
        self._longest.append(0)
        return sequence

    def add_sequence_from(self, source: "ModelCache", sequence: int) -> int:
        """Add a copy of ``source``'s ``sequence`` after the others and return
        its index."""
        if not 0 <= sequence < source.num_sequences:
            raise ValueError(f"The source has no sequence {sequence}.")
        kinds = [type(cache) for cache in self._caches]
        if [type(cache) for cache in source._caches] != kinds:
            raise ValueError("The source's layer caches differ from these.")

        new = self.add_sequence()
        try:
            for cache, source_cache in zip(self._caches, source._caches, strict=True):
                cache.copy_sequence(new, source=source_cache, source_sequence=sequence)
        except ValueError:
            self.remove_sequences([new])
            raise

        self.lengths[new] = source.lengths[sequence]
        self._longest[new] = source._longest[sequence]
        return new

    def begin(
        self, num_tokens: int
    ) -> list[LayerCacheHandle | tuple[LayerCacheHandle, ...]]:
        """Start a forward of ``num_tokens`` tokens for every sequence. Returns
        the handles to pass to the model."""
        if num_tokens < 1:
            raise ValueError(f"A forward adds at least 1 token, not {num_tokens}.")
        if self.num_sequences == 0:
            raise ValueError("The cache has no sequences.")

        starts = tuple(self.lengths)
        span = TokenSpan(starts, num_tokens, mx.array(starts))
        handles: list[Any] = []
        for entry in self._layers:
            if isinstance(entry, tuple):
                handles.append(tuple(cache.begin(span) for cache in entry))
            else:
                handles.append(entry.begin(span))

        self.lengths = [length + num_tokens for length in self.lengths]
        self._longest = [
            max(most, length)
            for most, length in zip(self._longest, self.lengths, strict=True)
        ]
        return handles

    def rollback(self, num_tokens: Sequence[int]) -> None:
        """Drop the last ``num_tokens[b]`` tokens of each sequence b, if every
        layer allows it."""
        if len(num_tokens) != self.num_sequences:
            raise ValueError(
                f"Give one count for each of the {self.num_sequences} sequences."
            )
        for b, (n, length) in enumerate(zip(num_tokens, self.lengths, strict=True)):
            if not 0 <= n <= length:
                raise ValueError(
                    f"Sequence {b} holds {length} tokens; it cannot drop {n}."
                )

        new_lengths = [
            length - n for length, n in zip(self.lengths, num_tokens, strict=True)
        ]
        for cache in self._caches:
            if not cache.can_rollback(
                lengths=self.lengths, new_lengths=new_lengths, longest=self._longest
            ):
                raise ValueError(
                    f"{type(cache).__name__} cannot roll back to {new_lengths} tokens."
                )

        self.lengths = new_lengths

    def remove_sequences(self, sequences: Sequence[int]) -> list[int]:
        """The last sequences move into the gaps. Returns the old index of each
        remaining sequence."""
        for sequence in sequences:
            if not 0 <= sequence < self.num_sequences:
                raise ValueError(f"The cache has no sequence {sequence}.")

        remaining = list(range(self.num_sequences))
        for sequence in sorted(set(sequences), reverse=True):
            remaining[sequence] = remaining[-1]
            remaining.pop()

        for cache in self._caches:
            cache.keep_sequences(remaining)
        self.lengths = [self.lengths[old] for old in remaining]
        self._longest = [self._longest[old] for old in remaining]
        return remaining

    @property
    def num_sequences(self) -> int:
        return len(self.lengths)

    @property
    def nbytes(self) -> int:
        return sum(cache.nbytes for cache in self._caches)
