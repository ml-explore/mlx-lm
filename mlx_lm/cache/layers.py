# Copyright © 2026 Apple Inc.

"""The caches of one layer for a batch of rows, and the handles a model uses
during one forward.

A cache is storage: ``ModelCache`` calls ``begin``, ``check_rollback``,
``add_row`` and ``keep_rows`` on it, and it holds no state about a forward. Each
forward gets a handle per cache, with the methods the model calls: ``offset``,
``update_and_fetch``, ``keys_and_values`` and ``make_mask`` for attention, and
``handle[i]`` for state.
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx

# What attention gets as its mask.
Mask = mx.array | str | None

# Full-attention buffers grow by multiples of this many tokens.
_LENGTH_CHUNK = 256


def _grown_size(current: int, needed: int, multiple: int = 1) -> int:
    """At least ``needed`` and twice ``current``, rounded up to ``multiple``."""
    size = max(needed, 2 * current)
    return math.ceil(size / multiple) * multiple


@dataclass(frozen=True)
class Forward:
    """One forward over a batch of rows: it adds ``num_tokens`` tokens to each of
    ``rows``, row b from position ``starts[b]``."""

    rows: slice
    starts: tuple[int, ...]
    num_tokens: int
    # The starts as an array, for the model's positions; shared by every layer.
    offset: mx.array


class LayerCache(ABC):
    """The storage of one layer for a batch of rows, driven by ``ModelCache``.

    Every forward is final as it is written. A rollback only shortens the rows'
    lengths, once every layer has checked it; a layer that must undo something
    does so when the next forward begins.
    """

    @abstractmethod
    def begin(self, forward: Forward) -> Any:
        """Get ready for ``forward`` and return the handle the model uses
        during it."""

    @abstractmethod
    def check_rollback(
        self, lengths: list[int], new_lengths: list[int], longest: list[int]
    ) -> None:
        """Raise if a row cannot go back from ``lengths[b]`` to ``new_lengths[b]``
        tokens, having held at most ``longest[b]``."""

    @abstractmethod
    def add_row(self, row: int) -> None:
        """Add ``row``, empty, after the others."""

    @abstractmethod
    def keep_rows(self, order: list[int]) -> None:
        """Keep ``len(order)`` rows, row i taking the place of old row ``order[i]``.
        ``order[i]`` is i or a row at or past ``len(order)``."""

    @property
    @abstractmethod
    def nbytes(self) -> int:
        """The bytes the storage takes."""


class KVCache(LayerCache):
    """Keys and values of one attention layer: all tokens, or the last
    ``window`` of them.

    ``keys`` and ``values`` are [rows, heads, slots, dims], with spare rows.
    Without a window, row b holds its positions in order and any rollback is
    fine. With one, position p is at slot p % ring_size, and the ring has room
    for the window plus ``max_rollback`` tokens, so a row can go back
    ``max_rollback`` tokens below the longest it has been. A forward of at most
    ``max_rollback + 1`` tokens is written into the ring and attends over it. A
    larger one would overwrite keys that its own first queries need, so it
    attends over an ordered view, the row's last ``window - 1`` keys and then
    its new ones, and only afterwards writes its newest positions.
    """

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        dtype: mx.Dtype,
        *,
        value_dim: int | None = None,
        window: int | None = None,
        max_rollback: int = 0,
    ):
        self.window = window
        self.max_rollback = max_rollback
        self.ring_size: int | None = None
        length = 0
        if window is not None:
            self.ring_size = window + max_rollback
            length = self.ring_size
        if value_dim is None:
            value_dim = head_dim
        self.keys = mx.zeros((0, num_heads, length, head_dim), dtype)
        self.values = mx.zeros((0, num_heads, length, value_dim), dtype)

    def begin(self, forward: Forward) -> "KVHandle":
        return KVHandle(self, forward)

    def write(
        self, forward: Forward, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Write the forward's keys and values, and return the keys and values
        its queries attend to."""
        if keys.shape[2] != forward.num_tokens:
            raise ValueError(
                f"The forward adds {forward.num_tokens} tokens, not {keys.shape[2]}."
            )
        self._check(keys, values)
        if self._is_ordered(forward):
            return self._ordered_write(forward, keys, values)
        self._write(forward.rows, forward.starts, keys, values)
        size = self._size(forward)
        return self.keys[forward.rows, :, :size], self.values[forward.rows, :, :size]

    def mask(
        self,
        forward: Forward,
        N: int,
        return_array: bool = False,
        window_size: int | None = None,
    ) -> Mask:
        """The mask of the forward's queries over the keys ``write`` returns."""
        if N != forward.num_tokens:
            raise ValueError(f"The forward adds {forward.num_tokens} tokens, not {N}.")
        if window_size is not None and window_size != self.window:
            raise ValueError(
                f"The model's window is {window_size}, the cache's {self.window}."
            )
        if self._is_ordered(forward):
            return self._ordered_mask(forward, N, return_array)
        end = max(forward.starts) + N
        wrapped = self.ring_size is not None and end > self.ring_size
        if len(set(forward.starts)) == 1 and not wrapped:
            if self.window is None or end <= self.window:
                if N == 1:
                    return None
                if not return_array:
                    return "causal"
        queries = forward.offset[:, None, None] + mx.arange(N)[:, None]
        if wrapped:
            # The latest position up to the last query at each slot; negative
            # if the row has not reached that slot yet.
            slots = mx.arange(self.ring_size)
            last = queries[:, -1:]
            positions = slots + self.ring_size * ((last - slots) // self.ring_size)
        else:
            positions = mx.arange(end)
        mask = (positions <= queries) & (positions >= 0)
        if self.window is not None:
            mask = mask & (positions > queries - self.window)
        return mask[:, None]

    def check_rollback(
        self, lengths: list[int], new_lengths: list[int], longest: list[int]
    ) -> None:
        """Without a window any rollback is fine: the slots past a row's length
        are dead. With one, a row can go back ``max_rollback`` tokens below the
        longest it has been."""
        if self.window is None:
            return
        for row, (new_length, most) in enumerate(zip(new_lengths, longest)):
            if new_length < most - self.max_rollback:
                raise ValueError(
                    f"Row {row} can go back to {most - self.max_rollback} tokens, "
                    f"not {new_length}."
                )

    def add_row(self, row: int) -> None:
        """Make room for ``row``. The mask hides its slots until a forward writes
        them, so they need no clearing."""
        self._ensure_rows(row + 1)

    def keep_rows(self, order: list[int]) -> None:
        """Copy each moved row into its gap; the rows past the end become spare."""
        for row, old in enumerate(order):
            if old != row:
                self.keys[row : row + 1] = self.keys[old : old + 1]
                self.values[row : row + 1] = self.values[old : old + 1]

    @property
    def nbytes(self) -> int:
        return self.keys.nbytes + self.values.nbytes

    # Storage.

    def _is_ordered(self, forward: Forward) -> bool:
        """Whether the forward attends over an ordered view."""
        return self.window is not None and forward.num_tokens > self.max_rollback + 1

    def _tail(self, forward: Forward) -> int:
        """How many earlier keys of each row the ordered view starts with."""
        return min(self.window - 1, max(forward.starts))

    def _ordered_write(
        self, forward: Forward, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Attend over each row's last ``window - 1`` keys, in position order,
        and the new ones; then keep the newest positions in the ring."""
        tail = self._tail(forward)
        num_tokens = keys.shape[2]
        # Rows with a shorter history get negative positions, which the mask hides.
        positions = mx.array(forward.starts)[:, None] - tail + mx.arange(tail)
        slots = (positions % self.ring_size)[:, None, :, None]
        old_keys = mx.take_along_axis(self.keys[forward.rows], slots, axis=2)
        old_values = mx.take_along_axis(self.values[forward.rows], slots, axis=2)
        view = (
            mx.concatenate([old_keys, keys], axis=2),
            mx.concatenate([old_values, values], axis=2),
        )
        newest = min(num_tokens, self.ring_size)
        starts = [start + num_tokens - newest for start in forward.starts]
        self._write(forward.rows, starts, keys[:, :, -newest:], values[:, :, -newest:])
        return view

    def _ordered_mask(self, forward: Forward, N: int, return_array: bool) -> Mask:
        """The mask over the ordered view: causal, within the window."""
        tail = self._tail(forward)
        if tail == 0 and N <= self.window and not return_array:
            return "causal"
        queries = forward.offset[:, None, None] + mx.arange(N)[:, None]
        keys = forward.offset[:, None, None] - tail + mx.arange(tail + N)
        mask = (keys >= 0) & (keys <= queries) & (keys > queries - self.window)
        return mask[:, None]

    def _size(self, forward: Forward) -> int:
        """How many slots the forward's queries attend to."""
        end = max(forward.starts) + forward.num_tokens
        if self.ring_size is None:
            return end
        return min(end, self.ring_size)

    def _check(self, keys: mx.array, values: mx.array) -> None:
        """Raise if the keys or values differ from what this cache was built for."""
        for name, part, stored in (
            ("keys", keys, self.keys),
            ("values", values, self.values),
        ):
            expected = (stored.shape[1], stored.shape[3], stored.dtype)
            given = (part.shape[1], part.shape[3], part.dtype)
            if given != expected:
                raise ValueError(
                    f"The cache holds {name} of {expected[0]} heads, "
                    f"{expected[1]} dims and {expected[2]}, not {given[0]}, "
                    f"{given[1]} and {given[2]}."
                )

    def _ensure_rows(self, num_rows: int) -> None:
        capacity = self.keys.shape[0]
        if num_rows > capacity:
            extra = _grown_size(capacity, num_rows) - capacity
            pad = [(0, extra), (0, 0), (0, 0), (0, 0)]
            self.keys = mx.pad(self.keys, pad)
            self.values = mx.pad(self.values, pad)

    def _ensure_length(self, length: int) -> None:
        size = self.keys.shape[2]
        if self.ring_size is None and length > size:
            extra = _grown_size(size, length, _LENGTH_CHUNK) - size
            pad = [(0, 0), (0, 0), (0, extra), (0, 0)]
            self.keys = mx.pad(self.keys, pad)
            self.values = mx.pad(self.values, pad)

    def _write(
        self, rows: slice, starts: Sequence[int], keys: mx.array, values: mx.array
    ) -> None:
        self._ensure_length(max(starts) + keys.shape[2])
        self._ensure_rows(rows.stop)
        self.keys = self._write_into(self.keys, rows, starts, keys)
        self.values = self._write_into(self.values, rows, starts, values)

    def _write_into(
        self, stored: mx.array, rows: slice, starts: Sequence[int], new: mx.array
    ) -> mx.array:
        """``stored`` with ``new`` written at the slots of ``starts``."""
        num_tokens = new.shape[2]
        if self.ring_size is None:
            slots = list(starts)
        else:
            slots = [start % self.ring_size for start in starts]
        if len(set(slots)) == 1:
            # One run of slots, or two if it wraps around the ring.
            slot = slots[0]
            first = num_tokens
            if self.ring_size is not None:
                first = min(num_tokens, self.ring_size - slot)
            stored[rows, :, slot : slot + first] = new[:, :, :first]
            if first < num_tokens:
                stored[rows, :, : num_tokens - first] = new[:, :, first:]
            return stored
        # The rows start at different slots: one scatter over the whole buffer.
        # The spare rows past the forward's rows write zeros at slot 0, which
        # no query reads.
        indices = mx.array(starts)[:, None] + mx.arange(num_tokens)
        if self.ring_size is not None:
            indices = indices % self.ring_size
        spare = stored.shape[0] - len(starts)
        indices = mx.pad(indices, [(0, spare), (0, 0)])[:, None, :, None]
        new = mx.pad(new, [(0, spare), (0, 0), (0, 0), (0, 0)])
        return mx.put_along_axis(
            stored, mx.broadcast_to(indices, new.shape), new, axis=2
        )


class KVHandle:
    """A ``KVCache`` during one forward, as the model uses it."""

    def __init__(self, cache: KVCache, forward: Forward):
        self.cache = cache
        self.forward = forward
        # What the forward's queries attend to, once written. Layers that share
        # this cache read it with ``keys_and_values``.
        self._fetched: tuple[mx.array, mx.array] | None = None

    @property
    def offset(self) -> mx.array:
        return self.forward.offset

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        self._fetched = self.cache.write(self.forward, keys, values)
        return self._fetched

    def keys_and_values(self) -> tuple[mx.array, mx.array]:
        if self._fetched is None:
            raise ValueError("No keys and values were written in this forward yet.")
        return self._fetched

    def make_mask(
        self,
        N: int,
        return_array: bool = False,
        window_size: int | None = None,
        **kwargs: Any,
    ) -> Mask:
        return self.cache.mask(self.forward, N, return_array, window_size)


class StateCache(LayerCache):
    """Arrays that a layer replaces at every forward, such as the conv window
    and the recurrent state of a GDN or Mamba layer, given by their shapes
    (without the row axis) and dtypes. ``states`` holds exactly one row per
    sequence, and a new row starts at zeros. It keeps no history yet (replay,
    from a checkpoint and a redo log, comes next), so it refuses any rollback."""

    def __init__(self, shapes: Sequence[tuple[int, ...]], dtypes: Sequence[mx.Dtype]):
        self.states = [
            mx.zeros((0, *shape), dtype) for shape, dtype in zip(shapes, dtypes)
        ]

    def begin(self, forward: Forward) -> "StateHandle":
        return StateHandle(self, forward)

    def read(self, forward: Forward, index: int) -> mx.array:
        """State ``index`` of the forward's rows, after their last token."""
        return self.states[index][forward.rows]

    def write(self, forward: Forward, index: int, value: mx.array) -> None:
        """Set state ``index`` of the forward's rows, after its last token."""
        state = self.states[index]
        expected = (tuple(state.shape[1:]), state.dtype)
        given = (tuple(value.shape[1:]), value.dtype)
        if given != expected:
            raise ValueError(
                f"The cache holds state {index} as {expected[0]} in "
                f"{expected[1]}, not {given[0]} in {given[1]}."
            )
        if forward.rows == slice(0, state.shape[0]):
            # The forward covers every row: replace the array instead of copying.
            self.states[index] = value
        else:
            state[forward.rows] = value

    def check_rollback(
        self, lengths: list[int], new_lengths: list[int], longest: list[int]
    ) -> None:
        """No history yet: no row can go back."""
        for row, (length, new_length) in enumerate(zip(lengths, new_lengths)):
            if new_length < length:
                raise ValueError(f"StateCache cannot roll back row {row} yet.")

    def add_row(self, row: int) -> None:
        """Add ``row`` after the others, holding zeros."""
        self.states = [
            mx.concatenate([state, mx.zeros((1, *state.shape[1:]), state.dtype)])
            for state in self.states
        ]

    def keep_rows(self, order: list[int]) -> None:
        indices = mx.array(order, dtype=mx.int32)
        self.states = [state[indices] for state in self.states]

    @property
    def nbytes(self) -> int:
        return sum(state.nbytes for state in self.states)


class StateHandle:
    """A ``StateCache`` during one forward, as the model uses it."""

    # The padding fields of the old caches, for models written for them: rows
    # are never padded.
    lengths = None
    left_padding = None

    def __init__(self, cache: StateCache, forward: Forward):
        self.cache = cache
        self.forward = forward

    def __getitem__(self, index: int) -> mx.array:
        return self.cache.read(self.forward, index)

    def __setitem__(self, index: int, value: mx.array) -> None:
        self.cache.write(self.forward, index, value)

    def make_mask(self, N: int, **kwargs: Any) -> None:
        return None

    def advance(self, N: int) -> None:
        """For models written for the old caches: a forward's length is known."""
