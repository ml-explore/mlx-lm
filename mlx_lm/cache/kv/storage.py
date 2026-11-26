# Copyright © 2026 Apple Inc.

import abc
import collections.abc
import dataclasses
import math
from typing import Generic

import mlx.core as mx
from mlx.utils import tree_map

from mlx_lm.cache.kv.encodings import Encoded
from mlx_lm.cache.layer_cache import TokenSpan, leaves

__all__ = ["KVStorage", "DenseKVStorage", "PagedKVStorage"]

# Keys and values, and the dense buffers that hold them, are [sequences,
# heads, tokens, width].
_TOKEN_AXIS = 2

_LENGTH_CHUNK = 256


def _num_tokens(encoded: Encoded) -> int:
    return leaves(encoded)[0].shape[_TOKEN_AXIS]


class KVStorage(abc.ABC, Generic[Encoded]):
    """Where an attention layer's encoded keys and values live. It knows which
    position each token is at, not what attention does with them; ``KVCache``
    uses it and checks what goes in."""

    @abc.abstractmethod
    def allocate_sequence(self) -> None:
        """Allocate a sequence after the others."""

    @abc.abstractmethod
    def read(self, sequence: int, *, start: int, stop: int) -> tuple[Encoded, Encoded]:
        """Positions ``[start, stop)`` of ``sequence``, in order."""

    @abc.abstractmethod
    def place(self, *, start: int, keys: Encoded, values: Encoded) -> None:
        """Make ``keys`` and ``values`` the positions of the last sequence from
        ``start``."""

    @abc.abstractmethod
    def aligned_key_range(self, span: TokenSpan) -> tuple[int, int] | None:
        """``(low, end)`` when every sequence's keys are positions ``low`` to
        ``end - 1``, in order; otherwise None."""

    @abc.abstractmethod
    def key_positions(self, span: TokenSpan) -> mx.array:
        """The position of each key ``write`` returns, [sequences, keys];
        negative where there is none."""

    @abc.abstractmethod
    def write(
        self, span: TokenSpan, *, keys: Encoded, values: Encoded
    ) -> tuple[Encoded, Encoded]:
        """Store the span's keys and values; return those its queries attend
        to, laid out as ``key_positions`` says."""

    @abc.abstractmethod
    def depends_on(self, array: mx.array) -> None:
        """Evaluating the stored keys evaluates ``array`` too."""

    @abc.abstractmethod
    def keep_sequences(self, sequences: tuple[int, ...]) -> None:
        """Keep ``sequences``, in that order."""

    @property
    @abc.abstractmethod
    def state(self) -> tuple[mx.array, ...]: ...


def _resized(stored: mx.array, *, num_sequences: int, num_slots: int) -> mx.array:
    """A copy of ``stored`` that holds ``num_sequences`` sequences of
    ``num_slots`` slots."""
    kept = stored[:num_sequences, :, :num_slots]
    kept_sequences, _, kept_slots, _ = kept.shape

    padding = [
        (0, num_sequences - kept_sequences),
        (0, 0),
        (0, num_slots - kept_slots),
        (0, 0),
    ]
    return mx.pad(kept, padding)


def _last_tokens(encoded: Encoded, num_tokens: int) -> Encoded:
    return tree_map(lambda array: array[:, :, -num_tokens:], encoded)


def _first_tokens(encoded: Encoded, num_tokens: int) -> Encoded:
    return tree_map(lambda array: array[:, :, :num_tokens], encoded)


def _concatenated_tokens(*, earlier: Encoded, later: Encoded) -> Encoded:
    def concatenated(earlier_array: mx.array, later_array: mx.array) -> mx.array:
        return mx.concatenate([earlier_array, later_array], axis=_TOKEN_AXIS)

    return tree_map(concatenated, earlier, later)


class DenseKVStorage(KVStorage[Encoded]):
    """Buffers of [sequences, heads, slots, width], one per encoded array: all
    positions, or a ring of the last ``window`` plus ``max_rollback``. They hold
    exactly one entry per sequence, and their slots grow in chunks as the
    sequences do, up to the ring for a window."""

    def __init__(
        self,
        *,
        empty_keys: Encoded,
        empty_values: Encoded,
        window: int | None,
        max_rollback: int,
    ):
        super().__init__()
        self._keys = empty_keys
        self._values = empty_values
        self._window = window
        self._max_rollback = max_rollback

        self._ring_size: int | None = None
        if window is not None:
            self._ring_size = window + max_rollback

    def allocate_sequence(self) -> None:
        self._resize(num_sequences=self._num_sequences + 1, num_slots=self._num_slots)

    def read(self, sequence: int, *, start: int, stop: int) -> tuple[Encoded, Encoded]:
        slots = mx.arange(start, stop)
        if self._ring_size is not None:
            slots = slots % self._ring_size

        def entry(array: mx.array) -> mx.array:
            return mx.take(array[sequence : sequence + 1], slots, axis=_TOKEN_AXIS)

        return tree_map(entry, self._keys), tree_map(entry, self._values)

    def place(self, *, start: int, keys: Encoded, values: Encoded) -> None:
        sequence = self._num_sequences - 1
        num_tokens = _num_tokens(keys)
        # Only grow: the other sequences may need more slots than this one.
        needed, target = self._slots_for(start + num_tokens)
        if self._num_slots < needed:
            self._resize(num_sequences=self._num_sequences, num_slots=target)

        def write(stored: mx.array, new: mx.array) -> mx.array:
            entry = stored[sequence : sequence + 1]
            stored[sequence : sequence + 1] = self._write_into(
                entry, starts=(start,), new=new
            )
            return stored

        self._keys = tree_map(write, self._keys, keys)
        self._values = tree_map(write, self._values, values)

    def aligned_key_range(self, span: TokenSpan) -> tuple[int, int] | None:
        if len(set(span.starts)) > 1:
            return None

        start = span.starts[0]
        end = start + span.num_tokens
        if self._is_ordered(span):
            return start - self._history_length(span), end
        if self._ring_size is not None and end > self._ring_size:
            return None
        return 0, end

    def key_positions(self, span: TokenSpan) -> mx.array:
        if self._is_ordered(span):
            history = self._history_length(span)
            return span.offset[:, None] - history + mx.arange(history + span.num_tokens)

        end = max(span.starts) + span.num_tokens
        if self._ring_size is None or end <= self._ring_size:
            num_sequences = len(span.starts)
            return mx.broadcast_to(mx.arange(end), (num_sequences, end))

        # Each slot's latest position up to the last query; negative if unwritten.
        slots = mx.arange(self._ring_size)
        last = span.offset[:, None] + span.num_tokens - 1
        return slots + self._ring_size * ((last - slots) // self._ring_size)

    def write(
        self, span: TokenSpan, *, keys: Encoded, values: Encoded
    ) -> tuple[Encoded, Encoded]:
        # Room for every position the forward reads or writes.
        self._fit_length(max(span.starts) + span.num_tokens)

        if not self._is_ordered(span):
            self._store(span, keys=keys, values=values)
            num_slots = self._slots_in_use(span)
            return (
                _first_tokens(self._keys, num_slots),
                _first_tokens(self._values, num_slots),
            )

        # Read the history before storing, which overwrites part of it.
        history_keys, history_values = self._history(span)
        self._store(span, keys=keys, values=values)
        return (
            _concatenated_tokens(earlier=history_keys, later=keys),
            _concatenated_tokens(earlier=history_values, later=values),
        )

    def depends_on(self, array: mx.array) -> None:
        self._keys = tree_map(lambda keys: mx.depends(keys, array), self._keys)

    def keep_sequences(self, sequences: tuple[int, ...]) -> None:
        # One gather into buffers of exactly the sequences kept.
        indices = mx.array(sequences, dtype=mx.int32)
        self._keys = tree_map(lambda array: array[indices], self._keys)
        self._values = tree_map(lambda array: array[indices], self._values)

    @property
    def state(self) -> tuple[mx.array, ...]:
        return leaves((self._keys, self._values))

    def _resize(self, *, num_sequences: int, num_slots: int) -> None:
        def resized(array: mx.array) -> mx.array:
            return _resized(array, num_sequences=num_sequences, num_slots=num_slots)

        self._keys = tree_map(resized, self._keys)
        self._values = tree_map(resized, self._values)

    @property
    def _num_slots(self) -> int:
        return leaves(self._keys)[0].shape[_TOKEN_AXIS]

    def _slots_for(self, length: int) -> tuple[int, int]:
        """The slots ``length`` positions need, and the chunked size to give
        them; at most the ring."""
        needed = length
        target = math.ceil(length / _LENGTH_CHUNK) * _LENGTH_CHUNK
        if self._ring_size is not None:
            needed = min(needed, self._ring_size)
            target = min(target, self._ring_size)
        return needed, target

    @property
    def _num_sequences(self) -> int:
        return leaves(self._keys)[0].shape[0]

    def _write_into(
        self, stored: mx.array, *, starts: tuple[int, ...], new: mx.array
    ) -> mx.array:
        num_tokens = new.shape[_TOKEN_AXIS]
        slots = starts
        if self._ring_size is not None:
            slots = tuple(start % self._ring_size for start in starts)

        if len(set(slots)) == 1:
            # One run of slots, or two if it wraps around the ring.
            slot = slots[0]
            first = num_tokens
            if self._ring_size is not None:
                first = min(num_tokens, self._ring_size - slot)

            stored[:, :, slot : slot + first] = new[:, :, :first]
            if first < num_tokens:
                stored[:, :, : num_tokens - first] = new[:, :, first:]
            return stored

        # The sequences start at different slots: one scatter.
        indices = mx.array(starts)[:, None] + mx.arange(num_tokens)
        if self._ring_size is not None:
            indices = indices % self._ring_size

        indices = mx.broadcast_to(indices[:, None, :, None], new.shape)
        return mx.put_along_axis(stored, indices, new, axis=_TOKEN_AXIS)

    def _is_ordered(self, span: TokenSpan) -> bool:
        # Storing more than max_rollback + 1 tokens in the ring overwrites keys
        # that their own first queries need.
        return self._window is not None and span.num_tokens > self._max_rollback + 1

    def _history_length(self, span: TokenSpan) -> int:
        return min(self._window - 1, max(span.starts))

    def _fit_length(self, length: int) -> None:
        """Grow the slots to hold ``length`` positions, the most any sequence
        has, or shrink them once less than half of them is in use."""
        needed, target = self._slots_for(length)
        num_slots = self._num_slots
        if num_slots < needed or 2 * target < num_slots:
            self._resize(num_sequences=self._num_sequences, num_slots=target)

    def _store(self, span: TokenSpan, *, keys: Encoded, values: Encoded) -> None:
        starts = span.starts
        if self._ring_size is not None and span.num_tokens > self._ring_size:
            # Only the newest tokens fit in the ring.
            newest = self._ring_size
            keys = _last_tokens(keys, newest)
            values = _last_tokens(values, newest)
            starts = tuple(start + span.num_tokens - newest for start in starts)

        def write(stored: mx.array, new: mx.array) -> mx.array:
            return self._write_into(stored, starts=starts, new=new)

        self._keys = tree_map(write, self._keys, keys)
        self._values = tree_map(write, self._values, values)

    def _slots_in_use(self, span: TokenSpan) -> int:
        end = max(span.starts) + span.num_tokens
        if self._ring_size is None:
            return end
        return min(end, self._ring_size)

    def _history(self, span: TokenSpan) -> tuple[Encoded, Encoded]:
        length = self._history_length(span)
        positions = span.offset[:, None] - length + mx.arange(length)
        # Sequences with a shorter history read slot 0 there, which the mask
        # hides; a ring that isn't full yet has no slots for the negatives.
        positions = mx.maximum(positions, 0)
        slots = (positions % self._ring_size)[:, None, :, None]

        def gathered(array: mx.array) -> mx.array:
            return mx.take_along_axis(array, slots, axis=_TOKEN_AXIS)

        return tree_map(gathered, self._keys), tree_map(gathered, self._values)


def _empty_pool(empty: mx.array) -> mx.array:
    """A pool for arrays like ``empty`` [0, heads, 0, width]: [slots, heads,
    width]."""
    _, num_heads, _, width = empty.shape
    return mx.zeros((0, num_heads, width), empty.dtype)


@dataclasses.dataclass(frozen=True)
class _Table:
    """A sequence's blocks: ``blocks[i]`` holds the positions from
    ``(first + i) * block_size``. A window drops the blocks before ``first``."""

    blocks: tuple[int, ...] = ()
    first: int = 0


def _gathered(pool: mx.array, *, slots: mx.array) -> mx.array:
    """The tokens in ``slots`` [sequences, tokens], as [sequences, heads,
    tokens, width]."""
    return pool[slots].swapaxes(1, 2)


def _scattered(pool: mx.array, *, slots: mx.array, new: mx.array) -> mx.array:
    """``pool`` with the tokens of ``new`` [sequences, heads, tokens, width] in
    ``slots`` [sequences, tokens]."""
    num_sequences, num_heads, num_tokens, width = new.shape
    tokens = new.swapaxes(1, 2)
    pool[slots.reshape(-1)] = tokens.reshape(
        num_sequences * num_tokens, num_heads, width
    )
    return pool


class PagedKVStorage(KVStorage[Encoded]):
    """A pool per encoded array, of blocks of ``block_size`` tokens, and a table
    of block ids per sequence. Each pool is [blocks * block_size, heads, width],
    block b being its slots from ``b * block_size``. A sequence holds only the
    blocks its tokens need, so adding or rolling back a sequence moves no keys.
    Removing one moves the blocks in use only once more than half of the pool is
    free, to give that memory back."""

    def __init__(
        self,
        *,
        empty_keys: Encoded,
        empty_values: Encoded,
        window: int | None,
        max_rollback: int,
        block_size: int,
    ):
        super().__init__()
        self._keys = tree_map(_empty_pool, empty_keys)
        self._values = tree_map(_empty_pool, empty_values)
        self._window = window
        self._max_rollback = max_rollback
        self._block_size = block_size

        self._tables: list[_Table] = []
        self._free: list[int] = []

    def allocate_sequence(self) -> None:
        self._tables.append(_Table())

    def read(self, sequence: int, *, start: int, stop: int) -> tuple[Encoded, Encoded]:
        positions = mx.arange(start, stop)[None]
        slots = self._slots((self._tables[sequence],), positions)

        def gathered(pool: mx.array) -> mx.array:
            return _gathered(pool, slots=slots)

        return tree_map(gathered, self._keys), tree_map(gathered, self._values)

    def place(self, *, start: int, keys: Encoded, values: Encoded) -> None:
        num_tokens = _num_tokens(keys)
        self._free.extend(self._tables[-1].blocks)

        first = start // self._block_size
        last = math.ceil((start + num_tokens) / self._block_size)
        table = _Table(self._allocate(last - first), first)
        self._tables[-1] = table
        self._scatter((table,), starts=(start,), keys=keys, values=values)

    def aligned_key_range(self, span: TokenSpan) -> tuple[int, int] | None:
        lows, ends = self._key_bounds(span)
        if len(set(lows)) > 1 or len(set(ends)) > 1:
            return None
        return lows[0], ends[0]

    def key_positions(self, span: TokenSpan) -> mx.array:
        lows, ends = self._key_bounds(span)
        num_keys = max(end - low for low, end in zip(lows, ends, strict=True))
        return mx.array(lows)[:, None] + mx.arange(num_keys)

    def write(
        self, span: TokenSpan, *, keys: Encoded, values: Encoded
    ) -> tuple[Encoded, Encoded]:
        for sequence, start in enumerate(span.starts):
            self._fit(sequence, start=start, end=start + span.num_tokens)
        self._scatter(self._tables, starts=span.starts, keys=keys, values=values)

        # Past its end a sequence reads its last position; the mask hides it.
        _, ends = self._key_bounds(span)
        positions = mx.minimum(self.key_positions(span), mx.array(ends)[:, None] - 1)
        slots = self._slots(self._tables, positions)

        def gathered(pool: mx.array) -> mx.array:
            return _gathered(pool, slots=slots)

        return tree_map(gathered, self._keys), tree_map(gathered, self._values)

    def depends_on(self, array: mx.array) -> None:
        self._keys = tree_map(lambda keys: mx.depends(keys, array), self._keys)

    def keep_sequences(self, sequences: tuple[int, ...]) -> None:
        kept = set(sequences)
        for index, table in enumerate(self._tables):
            if index not in kept:
                self._free.extend(table.blocks)
        self._tables = [self._tables[index] for index in sequences]

        # Give the memory back once most of the pool is free.
        if 2 * len(self._free) > self._num_blocks:
            self._compact()

    @property
    def state(self) -> tuple[mx.array, ...]:
        return leaves((self._keys, self._values))

    def _slots(
        self, tables: collections.abc.Sequence[_Table], positions: mx.array
    ) -> mx.array:
        """The pool slots of ``positions`` [sequences, tokens] of ``tables``."""
        num_blocks = max(len(table.blocks) for table in tables)
        padded = [
            table.blocks + (0,) * (num_blocks - len(table.blocks)) for table in tables
        ]
        blocks = mx.array(padded, dtype=mx.int32)
        firsts = mx.array([table.first for table in tables], dtype=mx.int32)

        block_size = self._block_size
        indices = positions // block_size - firsts[:, None]
        block_ids = mx.take_along_axis(blocks, indices, axis=1)
        return block_ids * block_size + positions % block_size

    def _allocate(self, count: int) -> tuple[int, ...]:
        if count <= 0:
            return ()
        if len(self._free) < count:
            self._grow(count - len(self._free))

        blocks = tuple(self._free[-count:])
        del self._free[-count:]
        return blocks

    def _grow(self, missing: int) -> None:
        """Add at least ``missing`` blocks to the pools, and an eighth more so
        that growing copies them rarely."""
        num_blocks = self._num_blocks
        added = max(missing, num_blocks // 8)
        padding = [(0, added * self._block_size), (0, 0), (0, 0)]

        self._keys = tree_map(lambda pool: mx.pad(pool, padding), self._keys)
        self._values = tree_map(lambda pool: mx.pad(pool, padding), self._values)
        self._free.extend(range(num_blocks, num_blocks + added))

    @property
    def _num_blocks(self) -> int:
        return leaves(self._keys)[0].shape[0] // self._block_size

    def _scatter(
        self,
        tables: collections.abc.Sequence[_Table],
        *,
        starts: tuple[int, ...],
        keys: Encoded,
        values: Encoded,
    ) -> None:
        num_tokens = _num_tokens(keys)
        if num_tokens == 0:
            return

        positions = mx.array(starts)[:, None] + mx.arange(num_tokens)
        slots = self._slots(tables, positions)

        def scattered(pool: mx.array, new: mx.array) -> mx.array:
            return _scattered(pool, slots=slots, new=new)

        self._keys = tree_map(scattered, self._keys, keys)
        self._values = tree_map(scattered, self._values, values)

    def _key_bounds(self, span: TokenSpan) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """The positions each sequence's queries may attend to: from its low to
        its end."""
        ends = tuple(start + span.num_tokens for start in span.starts)
        if self._window is None:
            return (0,) * len(ends), ends
        lows = tuple(max(0, start - self._window + 1) for start in span.starts)
        return lows, ends

    def _fit(self, sequence: int, *, start: int, end: int) -> None:
        """Give ``sequence`` exactly the blocks a forward from ``start`` to
        ``end`` needs, and the ones a rollback can still bring back."""
        block_size = self._block_size
        table = self._tables[sequence]
        first = table.first
        last = math.ceil(end / block_size)

        # Blocks after the new tokens hold only rolled-back positions.
        kept = last - first
        self._free.extend(table.blocks[kept:])
        blocks = table.blocks[:kept]

        if self._window is not None:
            # The first query reaches back to here, now or after a rollback.
            floor = min(start, end - self._max_rollback) - self._window + 1
            dropped = max(0, floor // block_size - first)
            self._free.extend(blocks[:dropped])
            blocks = blocks[dropped:]
            first += dropped

        missing = last - first - len(blocks)
        self._tables[sequence] = _Table(blocks + self._allocate(missing), first)

    def _compact(self) -> None:
        """Move the blocks in use to the front of pools that hold only them."""
        used = [block for table in self._tables for block in table.blocks]
        numbers = {block: number for number, block in enumerate(used)}
        blocks = mx.array(used, dtype=mx.int32)
        slots = (
            blocks[:, None] * self._block_size + mx.arange(self._block_size)
        ).reshape(-1)

        self._keys = tree_map(lambda pool: pool[slots], self._keys)
        self._values = tree_map(lambda pool: pool[slots], self._values)
        self._tables = [
            _Table(tuple(numbers[block] for block in table.blocks), table.first)
            for table in self._tables
        ]
        self._free = []
