# Copyright © 2026 Apple Inc.

from typing import Iterable, Sequence

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map

from mlx_lm.cache.layer_cache import LayerCache, LayerCacheHandle, Storage

__all__ = ["LayerEntry", "HandleEntry", "ModelCacheHandle", "ModelCache"]

LayerEntry = LayerCache | tuple[LayerCache, ...]
HandleEntry = LayerCacheHandle | tuple[LayerCacheHandle, ...]


class ModelCacheHandle(Sequence):
    """A model cache during one forward over every sequence, as the model uses
    it: a handle per layer entry (a tuple of handles for a tuple entry), and
    what they share. It is read-only; a slice is a tuple of entries."""

    def __init__(
        self,
        handles: Iterable[HandleEntry],
        *,
        starts: tuple[int, ...],
        num_tokens: int,
    ):
        self._handles = tuple(handles)
        self._starts = starts
        self._num_tokens = num_tokens

    def __getitem__(self, index: int | slice) -> HandleEntry | tuple[HandleEntry, ...]:
        return self._handles[index]

    def __len__(self) -> int:
        return len(self._handles)

    @property
    def starts(self) -> tuple[int, ...]:
        """Each sequence's length before the forward."""
        return self._starts

    @property
    def num_tokens(self) -> int:
        return self._num_tokens

    @property
    def offset(self) -> mx.array:
        """The starts as an array, as RoPE takes them."""
        return mx.array(self._starts)

    def depends_on(self, array: mx.array | tuple[mx.array, ...]) -> None:
        """Evaluating any of the forward's caches evaluates ``array`` too."""
        for _, handle in tree_flatten(self._handles):
            handle.depends_on(array)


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
            storage for cache in self._caches for storage in cache.storages
        )
        if len({id(storage) for storage in self._storages}) != len(self._storages):
            raise ValueError("A storage belongs to more than one layer cache.")

        self._lengths: tuple[int, ...] = ()
        self._longest: tuple[int, ...] = ()

    def allocate_sequences(self, *, num_sequences: int) -> range:
        """Allocate ``num_sequences`` empty sequences after the others, each
        storage growing once, and return their indices."""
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

    def copy_sequences_from(
        self, source: "ModelCache", *, sequences: Sequence[int]
    ) -> range:
        """Copy ``source``'s ``sequences`` into new sequences after the others, in
        order, and return their indices. A sequence may repeat."""
        sequences = tuple(sequences)
        for sequence in sequences:
            if not 0 <= sequence < source.num_sequences:
                raise ValueError(f"The source has no sequence {sequence}.")
        if len(source._storages) != len(self._storages):
            raise ValueError(
                f"The source has {len(source._storages)} storages, not "
                f"{len(self._storages)}."
            )

        targets = self.allocate_sequences(num_sequences=len(sequences))
        lengths = tuple(source.lengths[sequence] for sequence in sequences)
        try:
            for storage, source_storage in zip(
                self._storages, source._storages, strict=True
            ):
                storage.copy_sequences(
                    source=source_storage, sequences=sequences, lengths=lengths
                )
        except ValueError:
            self.free_sequences(tuple(targets))
            raise

        # The copies are the last sequences.
        longest = tuple(source._longest[sequence] for sequence in sequences)
        self._lengths = (*self._lengths[: targets.start], *lengths)
        self._longest = (*self._longest[: targets.start], *longest)

        # A lazy copy would keep the whole source alive.
        mx.eval(self.state)
        return targets

    def copy_sequence_from(self, source: "ModelCache", *, sequence: int) -> int:
        return self.copy_sequences_from(source, sequences=(sequence,))[0]

    def allocate_tokens(self, *, num_tokens: int) -> ModelCacheHandle:
        """Give every sequence ``num_tokens`` more tokens, which the next forward
        writes. Returns the handle to pass to the model as ``cache=``."""
        if num_tokens < 1:
            raise ValueError(f"A forward adds at least 1 token, not {num_tokens}.")
        if self.num_sequences == 0:
            raise ValueError("The cache has no sequences.")

        starts = self._lengths
        handles = tree_map(
            lambda cache: cache.handle(starts=starts, num_tokens=num_tokens),
            self._layers,
        )

        self._lengths = tuple(length + num_tokens for length in self._lengths)
        self._longest = tuple(
            max(most, length)
            for most, length in zip(self._longest, self._lengths, strict=True)
        )
        return ModelCacheHandle(handles, starts=starts, num_tokens=num_tokens)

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

    def free_sequences(self, sequences: Sequence[int]) -> tuple[int, ...]:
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
        for storage in self._storages:
            storage.keep_sequences(remaining)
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
    def max_rollback(self) -> int | None:
        """How far below the longest it has been a sequence can roll back: the
        least of the layers' limits, None for no limit."""
        limits = [
            storage.max_rollback
            for storage in self._storages
            if storage.max_rollback is not None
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
