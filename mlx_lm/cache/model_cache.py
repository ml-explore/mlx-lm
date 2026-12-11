# Copyright © 2026 Apple Inc.

from collections.abc import Sequence
from typing import Any

import mlx.core as mx

from mlx_lm.cache.layer_cache import LayerCache, LayerCacheHandle, Storage

__all__ = ["LayerEntry", "HandleEntry", "ModelCacheHandle", "ModelCache"]

LayerEntry = LayerCache | tuple[LayerCache, ...]
HandleEntry = LayerCacheHandle | tuple[LayerCacheHandle, ...]
# A model cache during one forward: a handle per layer entry.
ModelCacheHandle = tuple[HandleEntry, ...]


class ModelCache:
    """A model's layer caches for sequences numbered from 0."""

    def __init__(self, layers: Sequence[LayerEntry]):
        self._layers = tuple(layers)
        caches = []
        for entry in self._layers:
            if isinstance(entry, tuple):
                caches.extend(entry)
            else:
                caches.append(entry)
        if not all(isinstance(cache, LayerCache) for cache in caches):
            raise ValueError("A layer entry is a layer cache or a tuple of them.")
        if len({id(cache) for cache in caches}) != len(caches):
            raise ValueError("A layer cache is in more than one entry.")
        self._storages: tuple[Storage, ...] = tuple(cache.storage for cache in caches)
        if len({id(storage) for storage in self._storages}) != len(self._storages):
            raise ValueError("A storage belongs to more than one layer cache.")

        self._lengths: tuple[int, ...] = ()
        self._longest: tuple[int, ...] = ()

    def allocate_sequences(self, *, num_sequences: int) -> range:
        """Add ``num_sequences`` empty sequences after the others; returns their
        indices. If a storage refuses, none of them changes."""
        if num_sequences < 0:
            raise ValueError(f"Cannot allocate {num_sequences} sequences.")
        first = self.num_sequences
        if num_sequences == 0:
            return range(first, first)

        allocated: list[Storage] = []
        try:
            for storage in self._storages:
                storage.allocate_sequences(num_sequences)
                allocated.append(storage)
        except Exception:
            # New sequences come last: keeping the old ones undoes the allocation.
            for storage in allocated:
                storage.keep_sequences(tuple(range(first)))
            raise

        self._lengths = (*self._lengths, *(0 for _ in range(num_sequences)))
        self._longest = (*self._longest, *(0 for _ in range(num_sequences)))
        return range(first, first + num_sequences)

    def allocate_sequence(self) -> int:
        return self.allocate_sequences(num_sequences=1)[0]

    def add_sequence(
        self, contents: Sequence[Any], *, length: int, longest: int | None = None
    ) -> int:
        """Add a sequence of ``length`` tokens whose storages hold ``contents``, as
        ``read_sequence`` gives them; returns its index. ``longest``, by default
        ``length``, bounds its rollbacks."""
        if longest is None:
            longest = length
        return self._add_sequences([(contents, length, longest)])[0]

    def copy_sequences_from(
        self, source: "ModelCache", *, sequences: Sequence[int]
    ) -> range:
        """Copy ``source``'s ``sequences``, which may repeat, after the others;
        returns their indices."""
        return self._add_sequences(self._read_copies(source, tuple(sequences)))

    def copy_sequence_from(self, source: "ModelCache", *, sequence: int) -> int:
        return self.copy_sequences_from(source, sequences=(sequence,))[0]

    def read_sequence(self, sequence: int) -> tuple[Any, ...]:
        """What each storage keeps of ``sequence``."""
        if not 0 <= sequence < self.num_sequences:
            raise ValueError(f"The cache has no sequence {sequence}.")
        length, longest = self._lengths[sequence], self._longest[sequence]
        return tuple(
            storage.read_sequence(sequence, length=length, longest=longest)
            for storage in self._storages
        )

    def free_sequences(self, sequences: Sequence[int]) -> tuple[int, ...]:
        """Free ``sequences``; the last sequences move into the gaps. Returns
        the old index of each remaining sequence."""
        for sequence in sequences:
            if not 0 <= sequence < self.num_sequences:
                raise ValueError(f"The cache has no sequence {sequence}.")
        if not sequences:
            return tuple(range(self.num_sequences))

        order = list(range(self.num_sequences))
        for sequence in sorted(set(sequences), reverse=True):
            order[sequence] = order[-1]
            order.pop()

        remaining = tuple(order)
        for storage in self._storages:
            storage.keep_sequences(remaining)
        self._lengths = tuple(self._lengths[old] for old in remaining)
        self._longest = tuple(self._longest[old] for old in remaining)
        return remaining

    def reserve(self, length: int) -> None:
        """Make room for every sequence to hold ``length`` tokens, so that the
        forwards up to there don't grow the storages. A later call replaces it:
        a lower one lets them shrink."""
        if length < 0:
            raise ValueError(f"A sequence holds at least 0 tokens, not {length}.")
        for storage in self._storages:
            storage.reserve(length)

    def allocate_tokens(self, *, num_tokens: int) -> ModelCacheHandle:
        """Give every sequence ``num_tokens`` more tokens; returns the handle
        for the forward that writes them. The lengths grow now, so after a failed
        forward the cache is unusable."""
        if num_tokens < 1:
            raise ValueError(f"A forward adds at least 1 token, not {num_tokens}.")
        if self.num_sequences == 0:
            raise ValueError("The cache has no sequences.")

        starts = self._lengths
        offset = mx.array(starts)
        positions = offset[:, None] + mx.arange(num_tokens)

        def handle(cache: LayerCache) -> LayerCacheHandle:
            return cache.handle(
                starts=starts, num_tokens=num_tokens, offset=offset, positions=positions
            )

        handles = []
        for entry in self._layers:
            if isinstance(entry, tuple):
                handles.append(tuple(handle(cache) for cache in entry))
            else:
                handles.append(handle(entry))

        self._lengths = tuple(length + num_tokens for length in self._lengths)
        self._longest = tuple(
            max(most, length)
            for most, length in zip(self._longest, self._lengths, strict=True)
        )
        return tuple(handles)

    def rollback(self, counts: Sequence[int]) -> None:
        """Drop the last ``counts[i]`` tokens of each sequence i, if every
        layer allows it."""
        if len(counts) != self.num_sequences:
            raise ValueError(
                f"Give one count for each of the {self.num_sequences} sequences."
            )
        for sequence, (count, length) in enumerate(
            zip(counts, self._lengths, strict=True)
        ):
            if not 0 <= count <= length:
                raise ValueError(
                    f"Sequence {sequence} holds {length} tokens; it cannot drop {count}."
                )

        new_lengths = tuple(
            length - count for length, count in zip(self._lengths, counts, strict=True)
        )
        limit = self.max_rollback
        if limit is not None:
            for new_length, most in zip(new_lengths, self._longest, strict=True):
                if new_length < most - limit:
                    raise ValueError(
                        f"The cache rolls back at most {limit} tokens below the "
                        f"longest a sequence has been, not to {new_lengths}."
                    )

        self._lengths = new_lengths

    @property
    def lengths(self) -> tuple[int, ...]:
        return self._lengths

    @property
    def longest(self) -> tuple[int, ...]:
        """The longest each sequence has been: it rolls back at most
        ``max_rollback`` below that."""
        return self._longest

    @property
    def num_sequences(self) -> int:
        return len(self._lengths)

    @property
    def max_rollback(self) -> int | None:
        """The least of the storages' limits; None for no limit."""
        limits = [
            limit
            for storage in self._storages
            if (limit := storage.max_rollback) is not None
        ]
        if not limits:
            return None
        return min(limits)

    @property
    def state(self) -> tuple[mx.array, ...]:
        return tuple(array for storage in self._storages for array in storage.state)

    @property
    def nbytes(self) -> int:
        return sum(storage.nbytes for storage in self._storages)

    def _check_contents(
        self, contents: Sequence[Any], *, length: int, longest: int
    ) -> None:
        """Raise unless the storages take ``contents`` for a sequence of ``length``
        tokens that held ``longest``."""
        if length < 0:
            raise ValueError(f"A sequence holds no fewer than 0 tokens, not {length}.")
        if longest < length:
            raise ValueError(
                f"A sequence of {length} tokens has been at least that long, not "
                f"{longest}."
            )
        limit = self.max_rollback
        if limit is not None and longest - length > limit:
            raise ValueError(
                f"The cache rolls back at most {limit} tokens, not {longest - length}."
            )
        if len(contents) != len(self._storages):
            raise ValueError(
                f"Contents for {len(contents)} storages, not {len(self._storages)}."
            )
        for storage, part in zip(self._storages, contents, strict=True):
            storage.check_sequence(part, length=length, longest=longest)

    def _read_copies(
        self, source: "ModelCache", sequences: tuple[int, ...]
    ) -> list[tuple[Sequence[Any], int, int]]:
        """The contents, length and longest of each of ``source``'s
        ``sequences``."""
        for sequence in sequences:
            if not 0 <= sequence < source.num_sequences:
                raise ValueError(f"The source has no sequence {sequence}.")

        # Every read before any write: the source may be this cache.
        return [
            (
                source.read_sequence(sequence),
                source.lengths[sequence],
                source.longest[sequence],
            )
            for sequence in sequences
        ]

    def _add_sequences(self, copies: Sequence[tuple[Sequence[Any], int, int]]) -> range:
        """Check ``copies``, each ``(contents, length, longest)``, allocate
        sequences for them and write them in; a failed write frees the allocated
        sequences."""
        if not copies:
            first = self.num_sequences
            return range(first, first)

        for parts, length, most in copies:
            self._check_contents(parts, length=length, longest=most)

        targets = self.allocate_sequences(num_sequences=len(copies))
        try:
            for target, (parts, length, most) in zip(targets, copies, strict=True):
                for storage, part in zip(self._storages, parts, strict=True):
                    storage.write_sequence(
                        target, contents=part, length=length, longest=most
                    )
        except Exception:
            self.free_sequences(tuple(targets))
            raise

        lengths, longest = list(self._lengths), list(self._longest)
        for target, (_, length, most) in zip(targets, copies, strict=True):
            lengths[target] = length
            longest[target] = most
        self._lengths, self._longest = tuple(lengths), tuple(longest)

        # Evaluated so as not to keep the source alive; asynchronously so as not to
        # wait for the queued work.
        mx.async_eval(self.state)
        return targets
