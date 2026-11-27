# Copyright © 2026 Apple Inc.

import collections.abc

import mlx.core as mx
from mlx.utils import tree_flatten, tree_map

from mlx_lm.cache.layer_cache import LayerCache, LayerCacheHandle, TokenSpan

__all__ = ["LayerEntry", "HandleEntry", "ForwardBatch", "ModelCache"]

LayerEntry = LayerCache | tuple[LayerCache, ...]
HandleEntry = LayerCacheHandle | tuple[LayerCacheHandle, ...]


class ForwardBatch(collections.abc.Sequence):
    """One forward over every sequence: the handles to pass to the model, one per
    layer entry (a tuple of handles for a tuple entry), and what they share. It
    is read-only; a slice is a tuple of entries."""

    def __init__(
        self,
        span: TokenSpan,
        handles: collections.abc.Iterable[HandleEntry],
    ):
        # The handles keep the span, not the forward, so no cycle keeps them alive.
        self._span = span
        self._handles = tuple(handles)

    def __getitem__(self, index: int | slice) -> HandleEntry | tuple[HandleEntry, ...]:
        return self._handles[index]

    def __len__(self) -> int:
        return len(self._handles)

    @property
    def starts(self) -> tuple[int, ...]:
        """Each sequence's length before the forward."""
        return self._span.starts

    @property
    def num_tokens(self) -> int:
        return self._span.num_tokens

    @property
    def offset(self) -> mx.array:
        """The starts as an array, as RoPE takes them."""
        return self._span.offset

    def depends_on(self, array: mx.array) -> None:
        """Evaluating any of the forward's caches evaluates ``array`` too."""
        for _, handle in tree_flatten(self._handles):
            handle.depends_on(array)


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

    def copy_sequence_from(self, source: "ModelCache", *, sequence: int) -> int:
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

    def allocate_tokens(self, *, num_tokens: int) -> ForwardBatch:
        """Give every sequence ``num_tokens`` more tokens, which the next forward
        writes. Returns the forward to pass to the model as ``cache=``."""
        if num_tokens < 1:
            raise ValueError(f"A forward adds at least 1 token, not {num_tokens}.")
        if self.num_sequences == 0:
            raise ValueError("The cache has no sequences.")

        starts = self._lengths
        span = TokenSpan(starts=starts, num_tokens=num_tokens)
        handles = tree_map(lambda cache: cache.handle(span), self._layers)

        self._lengths = tuple(length + num_tokens for length in self._lengths)
        self._longest = tuple(
            max(most, length)
            for most, length in zip(self._longest, self._lengths, strict=True)
        )
        return ForwardBatch(span, handles)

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
        limit = self.max_rollback
        if limit is not None:
            for new_length, most in zip(new_lengths, self._longest, strict=True):
                if new_length < most - limit:
                    raise ValueError(
                        f"The cache rolls back at most {limit} tokens below the "
                        f"longest a sequence has been, not to {new_lengths}."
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
    def max_rollback(self) -> int | None:
        """How far below the longest it has been a sequence can roll back: the
        least of the layers' limits, None for no limit."""
        limits = [
            cache.max_rollback
            for cache in self._caches
            if cache.max_rollback is not None
        ]
        if not limits:
            return None
        return min(limits)

    @property
    def state(self) -> tuple[mx.array, ...]:
        return tuple(array for cache in self._caches for array in cache.state)

    @property
    def nbytes(self) -> int:
        return sum(cache.nbytes for cache in self._caches)
