# Copyright © 2026 Apple Inc.

from typing import Any, Sequence

import mlx.core as mx
from mlx.utils import tree_flatten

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
        self._caches: tuple[LayerCache, ...] = tuple(
            cache for _, cache in tree_flatten(self._layers)
        )
        if len({id(cache) for cache in self._caches}) != len(self._caches):
            raise ValueError("A layer cache is in more than one entry.")
        self._storages: tuple[Storage, ...] = tuple(
            cache.storage for cache in self._caches
        )
        if len({id(storage) for storage in self._storages}) != len(self._storages):
            raise ValueError("A storage belongs to more than one layer cache.")

        self._lengths: tuple[int, ...] = ()
        self._longest: tuple[int, ...] = ()

    def allocate_sequences(self, *, num_sequences: int) -> range:
        """Add ``num_sequences`` empty sequences after the others; returns their
        indices."""
        if num_sequences < 0:
            raise ValueError(f"Cannot allocate {num_sequences} sequences.")
        first = self.num_sequences
        for storage in self._storages:
            storage.allocate_sequences(num_sequences)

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
        if longest < length:
            raise ValueError(
                f"A sequence of {length} tokens has been at least that long, not "
                f"{longest}."
            )
        if len(contents) != len(self._storages):
            raise ValueError(
                f"Contents for {len(contents)} storages, not {len(self._storages)}."
            )
        sequence = self.allocate_sequence()
        try:
            for storage, part in zip(self._storages, contents, strict=True):
                storage.write_sequence(sequence, contents=part, length=length)
        except Exception:
            self.free_sequences((sequence,))
            raise

        self._lengths = (*self._lengths[:sequence], length)
        self._longest = (*self._longest[:sequence], longest)
        return sequence

    def copy_sequences_from(
        self, source: "ModelCache", *, sequences: Sequence[int]
    ) -> range:
        """Copy ``source``'s ``sequences``, which may repeat, after the others;
        returns their indices."""
        sequences = tuple(sequences)
        self._check_source(source, sequences)

        targets = self.allocate_sequences(num_sequences=len(sequences))
        try:
            self._copy_rows(source, targets=targets, sequences=sequences)
        except Exception:
            self.free_sequences(tuple(targets))
            raise
        return targets

    def copy_sequence_from(self, source: "ModelCache", *, sequence: int) -> int:
        return self.copy_sequences_from(source, sequences=(sequence,))[0]

    def replace_sequences(
        self, targets: Sequence[int], *, source: "ModelCache", sequences: Sequence[int]
    ) -> None:
        """Make each of ``targets`` a copy of the ``source`` sequence in the same
        place of ``sequences``, as it was before the call; ``source`` may be this
        cache. If a copy fails, the targets are freed."""
        targets, sequences = tuple(targets), tuple(sequences)
        if len(targets) != len(sequences):
            raise ValueError(
                f"{len(targets)} targets for {len(sequences)} source sequences."
            )
        if len(set(targets)) != len(targets):
            raise ValueError(f"The targets {targets} repeat.")
        for target in targets:
            if not 0 <= target < self.num_sequences:
                raise ValueError(f"The cache has no sequence {target}.")
        self._check_source(source, sequences)

        try:
            self._copy_rows(source, targets=targets, sequences=sequences)
        except Exception:
            self.free_sequences(targets)
            raise

    def read_sequence(self, sequence: int) -> tuple[Any, ...]:
        """What each storage keeps of ``sequence``."""
        if not 0 <= sequence < self.num_sequences:
            raise ValueError(f"The cache has no sequence {sequence}.")
        length = self._lengths[sequence]
        return tuple(
            storage.read_sequence(sequence, length=length) for storage in self._storages
        )

    def free_sequences(self, sequences: Sequence[int]) -> tuple[int, ...]:
        """Free ``sequences``; the last sequences move into the gaps. Returns
        the old index of each remaining sequence."""
        for sequence in sequences:
            if not 0 <= sequence < self.num_sequences:
                raise ValueError(f"The cache has no sequence {sequence}.")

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
        forwards up to there don't grow the storages."""
        for storage in self._storages:
            storage.reserve(length)

    def allocate_tokens(self, *, num_tokens: int) -> ModelCacheHandle:
        """Give every sequence ``num_tokens`` more tokens; returns the handle
        for the forward that writes them."""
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

    def rollback(self, num_tokens: Sequence[int]) -> None:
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
            storage.max_rollback
            for storage in self._storages
            if storage.max_rollback is not None
        ]
        if not limits:
            return None
        return min(limits)

    @property
    def storages(self) -> tuple[Storage, ...]:
        return self._storages

    @property
    def state(self) -> tuple[mx.array, ...]:
        return tuple(array for storage in self._storages for array in storage.state)

    @property
    def nbytes(self) -> int:
        return sum(storage.nbytes for storage in self._storages)

    def _check_source(self, source: "ModelCache", sequences: tuple[int, ...]) -> None:
        """Raise unless ``source`` has ``sequences`` and storages to copy from."""
        for sequence in sequences:
            if not 0 <= sequence < source.num_sequences:
                raise ValueError(f"The source has no sequence {sequence}.")
        if len(source._storages) != len(self._storages):
            raise ValueError(
                f"The source has {len(source._storages)} storages, not "
                f"{len(self._storages)}."
            )

    def _copy_rows(
        self,
        source: "ModelCache",
        *,
        targets: Sequence[int],
        sequences: tuple[int, ...],
    ) -> None:
        """Write into each of ``targets`` what the storages of ``source`` keep of
        the sequence in the same place of ``sequences``."""
        for storage, source_storage in zip(
            self._storages, source._storages, strict=True
        ):
            # Every read before the writes: the source may be this cache.
            contents = [
                source_storage.read_sequence(sequence, length=source.lengths[sequence])
                for sequence in sequences
            ]
            for target, sequence, part in zip(
                targets, sequences, contents, strict=True
            ):
                storage.write_sequence(
                    target, contents=part, length=source.lengths[sequence]
                )

        lengths, longest = list(self._lengths), list(self._longest)
        for target, sequence in zip(targets, sequences, strict=True):
            lengths[target] = source.lengths[sequence]
            longest[target] = source.longest[sequence]
        self._lengths, self._longest = tuple(lengths), tuple(longest)

        # Evaluated so as not to keep the source alive; asynchronously so as not to
        # wait for the queued work.
        mx.async_eval(self.state)
