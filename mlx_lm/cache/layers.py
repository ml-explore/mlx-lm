# Copyright © 2026 Apple Inc.

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx

Mask = mx.array | str | None

_LENGTH_CHUNK = 256


def _grown_size(current: int, needed: int, multiple: int = 1) -> int:
    size = max(needed, 2 * current)
    return math.ceil(size / multiple) * multiple


@dataclass(frozen=True)
class TokenSpan:
    """New tokens for ``sequences``: one sequence, or all of them."""

    sequences: slice
    starts: tuple[int, ...]
    num_tokens: int
    offset: mx.array


class LayerCache(ABC):
    """One layer's storage. A rollback only shortens the lengths, so a layer
    that must undo something does it in the next ``begin``."""

    @abstractmethod
    def begin(self, span: TokenSpan) -> Any:
        """Return the handle the model uses during the forward."""

    @abstractmethod
    def check_rollback(
        self, *, lengths: list[int], new_lengths: list[int], longest: list[int]
    ) -> None:
        """Raise if a sequence cannot go back to ``new_lengths``."""

    @abstractmethod
    def add_sequence(self, sequence: int) -> None: ...

    @abstractmethod
    def keep_sequences(self, sequences: list[int]) -> None:
        """Keep ``sequences``, in that order."""

    @property
    @abstractmethod
    def nbytes(self) -> int: ...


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
        self.window = window
        self.max_rollback = max_rollback
        self.ring_size: int | None = None
        length = 0
        if window is not None:
            self.ring_size = window + max_rollback
            length = self.ring_size
        if value_dim is None:
            value_dim = key_dim
        self.keys = mx.zeros((0, num_heads, length, key_dim), dtype)
        self.values = mx.zeros((0, num_heads, length, value_dim), dtype)

    def begin(self, span: TokenSpan) -> "KVCacheHandle":
        return KVCacheHandle(self, span)

    def write(
        self, span: TokenSpan, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Return the keys and values the queries attend to."""
        if keys.shape[2] != span.num_tokens:
            raise ValueError(
                f"The forward adds {span.num_tokens} tokens, not {keys.shape[2]}."
            )
        self._check(keys, values)
        if not self._is_ordered(span):
            self._store(span, keys, values)
            size = self._size(span)
            return (
                self.keys[span.sequences, :, :size],
                self.values[span.sequences, :, :size],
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
    ) -> Mask:
        if N != span.num_tokens:
            raise ValueError(f"The forward adds {span.num_tokens} tokens, not {N}.")
        if window_size is not None and window_size != self.window:
            raise ValueError(
                f"The model's window is {window_size}, the cache's {self.window}."
            )
        if self._is_ordered(span):
            return self._ordered_mask(span, N, return_array=return_array)
        end = max(span.starts) + N
        wrapped = self.ring_size is not None and end > self.ring_size
        if len(set(span.starts)) == 1 and not wrapped:
            if self.window is None or end <= self.window:
                if N == 1:
                    return None
                if not return_array:
                    return "causal"
        queries = span.offset[:, None, None] + mx.arange(N)[:, None]
        if wrapped:
            # Each slot's latest position up to the last query; negative if unwritten.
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
        self, *, lengths: list[int], new_lengths: list[int], longest: list[int]
    ) -> None:
        if self.window is None:
            return
        for sequence, (new_length, most) in enumerate(zip(new_lengths, longest)):
            if new_length < most - self.max_rollback:
                raise ValueError(
                    f"Sequence {sequence} can go back to "
                    f"{most - self.max_rollback} tokens, not {new_length}."
                )

    def add_sequence(self, sequence: int) -> None:
        # Old data in reused slots needs no clearing: the mask hides it.
        capacity = self.keys.shape[0]
        if sequence >= capacity:
            extra = _grown_size(capacity, sequence + 1) - capacity
            pad = [(0, extra), (0, 0), (0, 0), (0, 0)]
            self.keys = mx.pad(self.keys, pad)
            self.values = mx.pad(self.values, pad)

    def keep_sequences(self, sequences: list[int]) -> None:
        targets = [new for new, old in enumerate(sequences) if old != new]
        if not targets:
            return
        sources = mx.array([sequences[new] for new in targets])
        keys = self.keys[sources]
        values = self.values[sources]
        # Evaluated apart from the buffers, so the writes below happen in place
        # instead of copying the whole buffers.
        mx.eval(keys, values)
        self.keys[mx.array(targets)] = keys
        self.values[mx.array(targets)] = values

    @property
    def nbytes(self) -> int:
        return self.keys.nbytes + self.values.nbytes

    def _is_ordered(self, span: TokenSpan) -> bool:
        # Storing more than max_rollback + 1 tokens in the ring overwrites keys
        # that their own first queries need.
        return self.window is not None and span.num_tokens > self.max_rollback + 1

    def _history_length(self, span: TokenSpan) -> int:
        return min(self.window - 1, max(span.starts))

    def _history(self, span: TokenSpan) -> tuple[mx.array, mx.array]:
        length = self._history_length(span)
        # Negative for sequences with a shorter history; the mask hides them.
        positions = span.offset[:, None] - length + mx.arange(length)
        slots = (positions % self.ring_size)[:, None, :, None]
        return (
            mx.take_along_axis(self.keys[span.sequences], slots, axis=2),
            mx.take_along_axis(self.values[span.sequences], slots, axis=2),
        )

    def _ordered_mask(self, span: TokenSpan, N: int, *, return_array: bool) -> Mask:
        length = self._history_length(span)
        if length == 0 and N <= self.window and not return_array:
            return "causal"
        queries = span.offset[:, None, None] + mx.arange(N)[:, None]
        keys = span.offset[:, None, None] - length + mx.arange(length + N)
        mask = (keys >= 0) & (keys <= queries) & (keys > queries - self.window)
        return mask[:, None]

    def _size(self, span: TokenSpan) -> int:
        end = max(span.starts) + span.num_tokens
        if self.ring_size is None:
            return end
        return min(end, self.ring_size)

    def _check(self, keys: mx.array, values: mx.array) -> None:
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

    def _ensure_length(self, length: int) -> None:
        size = self.keys.shape[2]
        if self.ring_size is None and length > size:
            extra = _grown_size(size, length, _LENGTH_CHUNK) - size
            pad = [(0, 0), (0, 0), (0, extra), (0, 0)]
            self.keys = mx.pad(self.keys, pad)
            self.values = mx.pad(self.values, pad)

    def _store(self, span: TokenSpan, keys: mx.array, values: mx.array) -> None:
        starts = span.starts
        if self.ring_size is not None and span.num_tokens > self.ring_size:
            # Only the newest tokens fit in the ring.
            keys = keys[:, :, -self.ring_size :]
            values = values[:, :, -self.ring_size :]
            starts = [start + span.num_tokens - self.ring_size for start in starts]
        self._ensure_length(max(starts) + keys.shape[2])
        self.keys = self._write_into(self.keys, span.sequences, starts, keys)
        self.values = self._write_into(self.values, span.sequences, starts, values)

    def _write_into(
        self, stored: mx.array, sequences: slice, starts: Sequence[int], new: mx.array
    ) -> mx.array:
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
            stored[sequences, :, slot : slot + first] = new[:, :, :first]
            if first < num_tokens:
                stored[sequences, :, : num_tokens - first] = new[:, :, first:]
            return stored
        # Spans cover one sequence or all of them, so this is all of them: one
        # scatter over the whole buffer, with zeros at slot 0 of the spare entries.
        indices = mx.array(starts)[:, None] + mx.arange(num_tokens)
        if self.ring_size is not None:
            indices = indices % self.ring_size
        spare = stored.shape[0] - len(starts)
        indices = mx.pad(indices, [(0, spare), (0, 0)])[:, None, :, None]
        new = mx.pad(new, [(0, spare), (0, 0), (0, 0), (0, 0)])
        return mx.put_along_axis(
            stored, mx.broadcast_to(indices, new.shape), new, axis=2
        )


class KVCacheHandle:
    def __init__(self, cache: KVCache, span: TokenSpan):
        self.cache = cache
        self.span = span
        # Read by layers that share this cache.
        self._fetched: tuple[mx.array, mx.array] | None = None

    @property
    def offset(self) -> mx.array:
        return self.span.offset

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        self._fetched = self.cache.write(self.span, keys, values)
        return self._fetched

    def keys_and_values(self) -> tuple[mx.array, mx.array]:
        if self._fetched is None:
            raise ValueError("No keys and values were written in this forward yet.")
        return self._fetched

    def make_mask(
        self,
        N: int,
        *,
        return_array: bool = False,
        window_size: int | None = None,
        **kwargs: Any,
    ) -> Mask:
        return self.cache.mask(
            self.span, N, return_array=return_array, window_size=window_size
        )


class StateCache(LayerCache):
    """Arrays a layer replaces at every forward, such as GDN states, given by
    their shapes per sequence. No rollback until replay."""

    def __init__(self, shapes: Sequence[tuple[int, ...]], dtypes: Sequence[mx.Dtype]):
        super().__init__()
        self.states = [
            mx.zeros((0, *shape), dtype) for shape, dtype in zip(shapes, dtypes)
        ]

    def begin(self, span: TokenSpan) -> "StateCacheHandle":
        return StateCacheHandle(self, span)

    def read(self, span: TokenSpan, index: int) -> mx.array:
        return self.states[index][span.sequences]

    def write(self, span: TokenSpan, index: int, value: mx.array) -> None:
        state = self.states[index]
        expected = (tuple(state.shape[1:]), state.dtype)
        given = (tuple(value.shape[1:]), value.dtype)
        if given != expected:
            raise ValueError(
                f"The cache holds state {index} as {expected[0]} in "
                f"{expected[1]}, not {given[0]} in {given[1]}."
            )
        if span.sequences == slice(0, state.shape[0]):
            self.states[index] = value
        else:
            state[span.sequences] = value

    def check_rollback(
        self, *, lengths: list[int], new_lengths: list[int], longest: list[int]
    ) -> None:
        for sequence, (length, new_length) in enumerate(zip(lengths, new_lengths)):
            if new_length < length:
                raise ValueError(
                    f"StateCache cannot roll back sequence {sequence} yet."
                )

    def add_sequence(self, sequence: int) -> None:
        self.states = [
            mx.concatenate([state, mx.zeros((1, *state.shape[1:]), state.dtype)])
            for state in self.states
        ]

    def keep_sequences(self, sequences: list[int]) -> None:
        indices = mx.array(sequences, dtype=mx.int32)
        self.states = [state[indices] for state in self.states]

    @property
    def nbytes(self) -> int:
        return sum(state.nbytes for state in self.states)


class StateCacheHandle:
    # For models written for the old caches.
    lengths = None
    left_padding = None

    def __init__(self, cache: StateCache, span: TokenSpan):
        self.cache = cache
        self.span = span

    def __getitem__(self, index: int) -> mx.array:
        return self.cache.read(self.span, index)

    def __setitem__(self, index: int, value: mx.array) -> None:
        self.cache.write(self.span, index, value)

    def make_mask(self, N: int, **kwargs: Any) -> None:
        return None

    def advance(self, N: int) -> None:
        pass
