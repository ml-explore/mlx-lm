# Copyright © 2026 Apple Inc.

from typing import Any, Iterable, Mapping, Sequence

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map

from mlx_lm.cache import io
from mlx_lm.cache.layer_cache import LayerCache, LayerCacheHandle, Storage

__all__ = ["LayerEntry", "HandleEntry", "ModelCacheHandle", "ModelCache"]

LayerEntry = LayerCache | tuple[LayerCache, ...]
HandleEntry = LayerCacheHandle | tuple[LayerCacheHandle, ...]


class ModelCacheHandle(Sequence):
    """A model cache during one forward: a handle per layer entry, read-only."""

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

    def copy_sequences_from(
        self, source: "ModelCache", *, sequences: Sequence[int]
    ) -> range:
        """Copy ``source``'s ``sequences``, which may repeat, after the others;
        returns their indices."""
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
        except Exception:
            self.free_sequences(tuple(targets))
            raise

        longest = tuple(source._longest[sequence] for sequence in sequences)
        self._lengths = (*self._lengths[: targets.start], *lengths)
        self._longest = (*self._longest[: targets.start], *longest)

        # A lazy copy would keep the whole source alive.
        mx.eval(self.state)
        return targets

    def copy_sequence_from(self, source: "ModelCache", *, sequence: int) -> int:
        return self.copy_sequences_from(source, sequences=(sequence,))[0]

    def read_sequence(self, sequence: int) -> tuple[Any, ...]:
        """What each storage keeps of ``sequence``."""
        if not 0 <= sequence < self.num_sequences:
            raise ValueError(f"The cache has no sequence {sequence}.")
        length = self._lengths[sequence]
        return tuple(
            storage.read_sequence(sequence, length=length) for storage in self._storages
        )

    def add_sequence(self, contents: Sequence[Any], *, length: int) -> int:
        """Add a sequence of ``length`` tokens whose storages hold ``contents``, one
        each as ``read_sequence`` gives them; returns its index."""
        if len(contents) != len(self._storages):
            raise ValueError(
                f"Contents for {len(contents)} storages, not {len(self._storages)}."
            )
        sequence = self.allocate_sequence()
        try:
            for storage, part in zip(self._storages, contents, strict=True):
                storage.write_sequence(sequence, part, length=length)
        except Exception:
            self.free_sequences((sequence,))
            raise

        self._lengths = (*self._lengths[:sequence], length)
        self._longest = (*self._longest[:sequence], length)
        return sequence

    def save_sequence(
        self,
        file_name: str,
        *,
        sequence: int,
        metadata: Mapping[str, str] | None = None,
    ) -> None:
        """Save what each storage keeps of ``sequence``, as stored."""
        io.save(
            file_name,
            self.read_sequence(sequence),
            length=self._lengths[sequence],
            metadata=metadata,
        )

    def load_sequence(self, file_name: str) -> int:
        """Add the sequence saved in ``file_name``; returns its index."""
        saved = io.load(file_name)
        sequence = self.add_sequence(saved.contents, length=saved.length)
        # Loading is lazy: read the file before it can change.
        mx.eval(self.state)
        return sequence

    def allocate_tokens(self, *, num_tokens: int) -> ModelCacheHandle:
        """Give every sequence ``num_tokens`` more tokens; returns the handle
        for the forward that writes them."""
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

    @property
    def lengths(self) -> tuple[int, ...]:
        return self._lengths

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
