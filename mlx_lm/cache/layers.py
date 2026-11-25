# Copyright © 2026 Apple Inc.

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx

__all__ = [
    "KVCache",
    "KVCacheHandle",
    "LayerCache",
    "LayerCacheHandle",
    "StateCache",
    "StateCacheHandle",
    "TokenSpan",
]

_Mask = mx.array | str | None

_LENGTH_CHUNK = 256


def _check_array(
    name: str, array: mx.array, *, shape: tuple[int, ...], dtype: mx.Dtype
) -> None:
    if (tuple(array.shape), array.dtype) != (shape, dtype):
        raise ValueError(
            f"Expected {name} of shape {shape} and {dtype}, "
            f"not {tuple(array.shape)} and {array.dtype}."
        )


@dataclass(frozen=True)
class TokenSpan:
    """New tokens for every sequence."""

    starts: tuple[int, ...]
    num_tokens: int
    offset: mx.array


class LayerCacheHandle(ABC):
    """A layer cache during one forward, as the model uses it."""

    @abstractmethod
    def make_mask(self, N: int, **kwargs: Any) -> _Mask: ...


class LayerCache(ABC):
    """One layer's storage. A rollback only shortens the lengths, so a layer
    that must undo something does it in the next ``begin``."""

    @abstractmethod
    def add_sequence(self, sequence: int) -> None: ...

    @abstractmethod
    def copy_sequence(
        self, sequence: int, *, source: "LayerCache", source_sequence: int
    ) -> None:
        """Copy ``source``'s ``source_sequence`` into ``sequence``."""

    @abstractmethod
    def begin(self, span: TokenSpan) -> LayerCacheHandle:
        """Return the handle the model uses during the forward."""

    @abstractmethod
    def can_rollback(
        self, *, lengths: list[int], new_lengths: list[int], longest: list[int]
    ) -> bool:
        """Whether every sequence can go back to ``new_lengths``."""

    @abstractmethod
    def keep_sequences(self, sequences: list[int]) -> None:
        """Keep ``sequences``, in that order."""

    @property
    @abstractmethod
    def nbytes(self) -> int: ...


class KVCacheHandle(LayerCacheHandle):
    def __init__(self, cache: "KVCache", span: TokenSpan):
        super().__init__()
        self._cache = cache
        self._span = span
        # Read by layers that share this cache.
        self._fetched: tuple[mx.array, mx.array] | None = None

    def make_mask(
        self,
        N: int,
        *,
        return_array: bool = False,
        window_size: int | None = None,
        **kwargs: Any,
    ) -> _Mask:
        return self._cache.mask(
            self._span, N, return_array=return_array, window_size=window_size
        )

    @property
    def offset(self) -> mx.array:
        return self._span.offset

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        self._fetched = self._cache.write(self._span, keys, values)
        return self._fetched

    def keys_and_values(self) -> tuple[mx.array, mx.array]:
        if self._fetched is None:
            raise ValueError("No keys and values were written in this forward yet.")
        return self._fetched


def _sequence_capacity(num_sequences: int) -> int:
    # A quarter more, so that most new sequences need no copy.
    return num_sequences + num_sequences // 4


def _resized(stored: mx.array, capacity: int, num_slots: int) -> mx.array:
    """A copy of ``stored`` with room for ``capacity`` sequences of
    ``num_slots`` slots."""
    kept = stored[:capacity, :, :num_slots]
    kept_sequences = kept.shape[0]
    kept_slots = kept.shape[2]
    padding = [
        (0, capacity - kept_sequences),
        (0, 0),
        (0, num_slots - kept_slots),
        (0, 0),
    ]
    return mx.pad(kept, padding)


class KVCache(LayerCache):
    """Keys and values of an attention layer: all of them, or a ring of the
    last ``window`` plus ``max_rollback``."""

    def __init__(
        self,
        num_heads: int,
        key_dim: int,
        dtype: mx.Dtype,
        *,
        value_dim: int | None = None,
        window: int | None = None,
        max_rollback: int = 0,
    ):
        super().__init__()
        self._window = window
        self._max_rollback = max_rollback
        self._ring_size: int | None = None
        length = 0
        if window is not None:
            self._ring_size = window + max_rollback
            length = self._ring_size
        if value_dim is None:
            value_dim = key_dim
        self._num_heads = num_heads
        self._key_dim = key_dim
        self._value_dim = value_dim
        self._dtype = dtype
        self.keys = mx.zeros((0, num_heads, length, key_dim), dtype)
        self.values = mx.zeros((0, num_heads, length, value_dim), dtype)

    def add_sequence(self, sequence: int) -> None:
        # Old data in reused slots needs no clearing: the mask hides it.
        capacity = self.keys.shape[0]
        if sequence >= capacity:
            num_slots = self.keys.shape[2]
            self._resize(_sequence_capacity(sequence + 1), num_slots)

    def copy_sequence(
        self, sequence: int, *, source: "KVCache", source_sequence: int
    ) -> None:
        if source._ring_size != self._ring_size:
            raise ValueError(
                f"Cannot copy a ring of {source._ring_size} slots into one of "
                f"{self._ring_size}."
            )
        source_slots = source.keys.shape[2]
        num_slots = self.keys.shape[2]
        if source_slots > num_slots:
            capacity = self.keys.shape[0]
            self._resize(capacity, source_slots)
        for name, stored, given, dim in (
            ("keys", self.keys, source.keys, self._key_dim),
            ("values", self.values, source.values, self._value_dim),
        ):
            part = given[source_sequence : source_sequence + 1]
            shape = (1, self._num_heads, source_slots, dim)
            _check_array(name, part, shape=shape, dtype=self._dtype)
            stored[sequence : sequence + 1, :, :source_slots] = part

    def begin(self, span: TokenSpan) -> KVCacheHandle:
        return KVCacheHandle(self, span)

    def write(
        self, span: TokenSpan, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Return the keys and values the queries attend to."""
        num_sequences = len(span.starts)
        for name, given, dim in (
            ("keys", keys, self._key_dim),
            ("values", values, self._value_dim),
        ):
            shape = (num_sequences, self._num_heads, span.num_tokens, dim)
            _check_array(name, given, shape=shape, dtype=self._dtype)
        if not self._is_ordered(span):
            self._store(span, keys, values)
            size = self._size(span)
            return (
                self.keys[:num_sequences, :, :size],
                self.values[:num_sequences, :, :size],
            )
        # Read before storing, which overwrites part of it.
        old_keys, old_values = self._history(span)
        self._store(span, keys, values)
        return (
            mx.concatenate([old_keys, keys], axis=2),
            mx.concatenate([old_values, values], axis=2),
        )

    def mask(
        self,
        span: TokenSpan,
        N: int,
        *,
        return_array: bool = False,
        window_size: int | None = None,
    ) -> _Mask:
        if N != span.num_tokens:
            raise ValueError(f"The forward adds {span.num_tokens} tokens, not {N}.")
        if window_size is not None and window_size != self._window:
            raise ValueError(
                f"The model's window is {window_size}, the cache's {self._window}."
            )
        if self._is_ordered(span):
            return self._ordered_mask(span, N, return_array=return_array)
        end = max(span.starts) + N
        wrapped = self._ring_size is not None and end > self._ring_size
        if len(set(span.starts)) == 1 and not wrapped:
            if self._window is None or end <= self._window:
                if N == 1:
                    return None
                if not return_array:
                    return "causal"
        queries = span.offset[:, None, None] + mx.arange(N)[:, None]
        if wrapped:
            # Each slot's latest position up to the last query; negative if unwritten.
            slots = mx.arange(self._ring_size)
            last = queries[:, -1:]
            positions = slots + self._ring_size * ((last - slots) // self._ring_size)
        else:
            positions = mx.arange(end)
        mask = (positions <= queries) & (positions >= 0)
        if self._window is not None:
            mask = mask & (positions > queries - self._window)
        return mask[:, None]

    def can_rollback(
        self, *, lengths: list[int], new_lengths: list[int], longest: list[int]
    ) -> bool:
        if self._window is None:
            return True
        return all(
            new_length >= most - self._max_rollback
            for new_length, most in zip(new_lengths, longest)
        )

    def keep_sequences(self, sequences: list[int]) -> None:
        targets = [new for new, old in enumerate(sequences) if old != new]
        if targets:
            sources = mx.array([sequences[new] for new in targets])
            keys = self.keys[sources]
            values = self.values[sources]
            # Evaluated apart from the buffers, so the writes below happen in
            # place instead of copying the whole buffers.
            mx.eval(keys, values)
            self.keys[mx.array(targets)] = keys
            self.values[mx.array(targets)] = values
        capacity = self.keys.shape[0]
        if 2 * len(sequences) < capacity:
            num_slots = self.keys.shape[2]
            self._resize(_sequence_capacity(len(sequences)), num_slots)

    @property
    def nbytes(self) -> int:
        return self.keys.nbytes + self.values.nbytes

    def _resize(self, capacity: int, num_slots: int) -> None:
        self.keys = _resized(self.keys, capacity, num_slots)
        self.values = _resized(self.values, capacity, num_slots)

    def _is_ordered(self, span: TokenSpan) -> bool:
        # Storing more than max_rollback + 1 tokens in the ring overwrites keys
        # that their own first queries need.
        return self._window is not None and span.num_tokens > self._max_rollback + 1

    def _store(self, span: TokenSpan, keys: mx.array, values: mx.array) -> None:
        starts = span.starts
        if self._ring_size is None:
            self._fit_length(max(starts) + span.num_tokens)
        elif span.num_tokens > self._ring_size:
            # Only the newest tokens fit in the ring.
            keys = keys[:, :, -self._ring_size :]
            values = values[:, :, -self._ring_size :]
            starts = [start + span.num_tokens - self._ring_size for start in starts]
        self.keys = self._write_into(self.keys, starts, keys)
        self.values = self._write_into(self.values, starts, values)

    def _fit_length(self, length: int) -> None:
        """Grow the slots to hold ``length``, or shrink them once less than half
        of them is in use."""
        num_slots = self.keys.shape[2]
        target = math.ceil(length / _LENGTH_CHUNK) * _LENGTH_CHUNK
        if num_slots < length or 2 * target < num_slots:
            capacity = self.keys.shape[0]
            self._resize(capacity, target)

    def _write_into(
        self, stored: mx.array, starts: Sequence[int], new: mx.array
    ) -> mx.array:
        num_sequences = len(starts)
        num_tokens = new.shape[2]
        if self._ring_size is None:
            slots = list(starts)
        else:
            slots = [start % self._ring_size for start in starts]
        if len(set(slots)) == 1:
            # One run of slots, or two if it wraps around the ring.
            slot = slots[0]
            first = num_tokens
            if self._ring_size is not None:
                first = min(num_tokens, self._ring_size - slot)
            stored[:num_sequences, :, slot : slot + first] = new[:, :, :first]
            if first < num_tokens:
                stored[:num_sequences, :, : num_tokens - first] = new[:, :, first:]
            return stored
        # The sequences start at different slots: one scatter over the whole
        # buffer, with zeros at slot 0 of the spare entries.
        indices = mx.array(starts)[:, None] + mx.arange(num_tokens)
        if self._ring_size is not None:
            indices = indices % self._ring_size
        capacity = stored.shape[0]
        spare = capacity - num_sequences
        indices = mx.pad(indices, [(0, spare), (0, 0)])[:, None, :, None]
        new = mx.pad(new, [(0, spare), (0, 0), (0, 0), (0, 0)])
        return mx.put_along_axis(
            stored, mx.broadcast_to(indices, new.shape), new, axis=2
        )

    def _size(self, span: TokenSpan) -> int:
        end = max(span.starts) + span.num_tokens
        if self._ring_size is None:
            return end
        return min(end, self._ring_size)

    def _history(self, span: TokenSpan) -> tuple[mx.array, mx.array]:
        length = self._history_length(span)
        # Negative for sequences with a shorter history; the mask hides them.
        positions = span.offset[:, None] - length + mx.arange(length)
        slots = (positions % self._ring_size)[:, None, :, None]
        num_sequences = len(span.starts)
        return (
            mx.take_along_axis(self.keys[:num_sequences], slots, axis=2),
            mx.take_along_axis(self.values[:num_sequences], slots, axis=2),
        )

    def _history_length(self, span: TokenSpan) -> int:
        return min(self._window - 1, max(span.starts))

    def _ordered_mask(self, span: TokenSpan, N: int, *, return_array: bool) -> _Mask:
        length = self._history_length(span)
        if length == 0 and N <= self._window and not return_array:
            return "causal"
        queries = span.offset[:, None, None] + mx.arange(N)[:, None]
        keys = span.offset[:, None, None] - length + mx.arange(length + N)
        mask = (keys >= 0) & (keys <= queries) & (keys > queries - self._window)
        return mask[:, None]


class StateCacheHandle(LayerCacheHandle):
    # For models written for the old caches.
    lengths = None
    left_padding = None

    def __init__(self, cache: "StateCache"):
        super().__init__()
        self._cache = cache

    def make_mask(self, N: int, **kwargs: Any) -> None:
        return None

    def __getitem__(self, index: int) -> mx.array:
        return self._cache.read(index)

    def __setitem__(self, index: int, value: mx.array) -> None:
        self._cache.write(index, value)

    def advance(self, N: int) -> None:
        pass


class StateCache(LayerCache):
    """Arrays a layer replaces at every forward, such as GDN states, given by
    their shapes per sequence. No rollback until replay."""

    def __init__(self, shapes: Sequence[tuple[int, ...]], dtypes: Sequence[mx.Dtype]):
        super().__init__()
        self._shapes = [tuple(shape) for shape in shapes]
        self._dtypes = list(dtypes)
        self.states = [
            mx.zeros((0, *shape), dtype)
            for shape, dtype in zip(self._shapes, self._dtypes)
        ]

    def add_sequence(self, sequence: int) -> None:
        self.states = [
            mx.concatenate([state, mx.zeros((1, *shape), dtype)])
            for state, shape, dtype in zip(self.states, self._shapes, self._dtypes)
        ]

    def copy_sequence(
        self, sequence: int, *, source: "StateCache", source_sequence: int
    ) -> None:
        if len(source.states) != len(self.states):
            raise ValueError(
                f"Cannot copy {len(source.states)} states into {len(self.states)}."
            )
        for index, (state, source_state) in enumerate(zip(self.states, source.states)):
            part = source_state[source_sequence : source_sequence + 1]
            shape = (1, *self._shapes[index])
            _check_array(f"state {index}", part, shape=shape, dtype=self._dtypes[index])
            state[sequence : sequence + 1] = part

    def begin(self, span: TokenSpan) -> StateCacheHandle:
        return StateCacheHandle(self)

    def read(self, index: int) -> mx.array:
        return self.states[index]

    def write(self, index: int, value: mx.array) -> None:
        state = self.states[index]
        _check_array(
            f"state {index}", value, shape=tuple(state.shape), dtype=state.dtype
        )
        self.states[index] = value

    def can_rollback(
        self, *, lengths: list[int], new_lengths: list[int], longest: list[int]
    ) -> bool:
        del longest
        return new_lengths == lengths

    def keep_sequences(self, sequences: list[int]) -> None:
        indices = mx.array(sequences, dtype=mx.int32)
        self.states = [state[indices] for state in self.states]

    @property
    def nbytes(self) -> int:
        return sum(state.nbytes for state in self.states)
