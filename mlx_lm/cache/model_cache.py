# Copyright © 2026 Apple Inc.

import collections.abc

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map

from mlx_lm.cache.layer_cache import LayerCache, LayerCacheHandle, TokenSpan

__all__ = ["LayerEntry", "ModelCache"]

LayerEntry = LayerCache | tuple[LayerCache, ...]


class ModelCache:
    """A model's layer caches for sequences numbered from 0."""

    def __init__(self, layers: collections.abc.Sequence[LayerEntry]):
        self._layers = tuple(layers)
        self._caches: tuple[LayerCache, ...] = tuple(
            cache for _, cache in tree_flatten(self._layers)
        )
        if len({id(cache) for cache in self._caches}) != len(self._caches):
            raise ValueError("A layer cache is in more than one entry.")

        self._lengths: tuple[int, ...] = ()
        self._longest: tuple[int, ...] = ()

    def allocate_sequence(self) -> int:
        sequence = self.num_sequences
        for cache in self._caches:
            cache.allocate_sequence()

        self._lengths = (*self._lengths, 0)
        self._longest = (*self._longest, 0)
        return sequence

    def copy_sequence_from(self, source: "ModelCache", sequence: int) -> int:
        """Copy ``source``'s ``sequence`` into a new sequence after the others,
        and return its index."""
        if not 0 <= sequence < source.num_sequences:
            raise ValueError(f"The source has no sequence {sequence}.")
        if len(source._caches) != len(self._caches):
            raise ValueError(
                f"The source has {len(source._caches)} layer caches, not "
                f"{len(self._caches)}."
            )

        target = self.allocate_sequence()
        length = source.lengths[sequence]
        try:
            for cache, source_cache in zip(self._caches, source._caches, strict=True):
                cache.copy_sequence(
                    source=source_cache,
                    source_sequence=sequence,
                    length=length,
                )
        except ValueError:
            self.free_sequences((target,))
            raise

        # The copy is the last sequence.
        self._lengths = (*self._lengths[:target], length)
        self._longest = (*self._longest[:target], source._longest[sequence])

        # A lazy copy would keep the whole source alive.
        mx.eval(self.state)
        return target

    def begin(
        self, num_tokens: int
    ) -> list[LayerCacheHandle | tuple[LayerCacheHandle, ...]]:
        """Start a forward of ``num_tokens`` tokens for every sequence. Returns
        the handles to pass to the model."""
        if num_tokens < 1:
            raise ValueError(f"A forward adds at least 1 token, not {num_tokens}.")
        if self.num_sequences == 0:
            raise ValueError("The cache has no sequences.")

        starts = self._lengths
        span = TokenSpan(starts=starts, num_tokens=num_tokens)
        handles = tree_map(lambda cache: cache.begin(span), self._layers)

        self._lengths = tuple(length + num_tokens for length in self._lengths)
        self._longest = tuple(
            max(most, length)
            for most, length in zip(self._longest, self._lengths, strict=True)
        )
        # Some models extend the list of caches they get.
        return list(handles)

    def rollback(self, num_tokens: collections.abc.Sequence[int]) -> None:
        """Drop the last ``num_tokens[i]`` tokens of each sequence i, if every
        layer allows it."""
        if len(num_tokens) != self.num_sequences:
            raise ValueError(
                f"Give one count for each of the {self.num_sequences} sequences."
            )
        for sequence, (count, length) in enumerate(
            zip(num_tokens, self._lengths, strict=True)
        ):
            if not 0 <= count <= length:
                raise ValueError(
                    f"Sequence {sequence} holds {length} tokens; it cannot drop {count}."
                )

        new_lengths = tuple(
            length - count
            for length, count in zip(self._lengths, num_tokens, strict=True)
        )
        for cache in self._caches:
            if not cache.can_rollback(
                lengths=self._lengths, new_lengths=new_lengths, longest=self._longest
            ):
                raise ValueError(
                    f"{type(cache).__name__} cannot roll back to {new_lengths} tokens."
                )

        self._lengths = new_lengths

    def free_sequences(
        self, sequences: collections.abc.Sequence[int]
    ) -> tuple[int, ...]:
        """The last sequences move into the gaps. Returns the old index of each
        remaining sequence."""
        for sequence in sequences:
            if not 0 <= sequence < self.num_sequences:
                raise ValueError(f"The cache has no sequence {sequence}.")

        order = list(range(self.num_sequences))
        for sequence in sorted(set(sequences), reverse=True):
            order[sequence] = order[-1]
            order.pop()

        remaining = tuple(order)
        for cache in self._caches:
            cache.keep_sequences(remaining)
        self._lengths = tuple(self._lengths[old] for old in remaining)
        self._longest = tuple(self._longest[old] for old in remaining)
        return remaining

    @property
    def lengths(self) -> tuple[int, ...]:
        """The tokens each sequence holds."""
        return self._lengths

    @property
    def num_sequences(self) -> int:
        return len(self._lengths)

    @property
    def state(self) -> tuple[mx.array, ...]:
        return tuple(array for cache in self._caches for array in cache.state)

    @property
    def nbytes(self) -> int:
        return sum(cache.nbytes for cache in self._caches)
