# Copyright © 2026 Apple Inc.

import abc
import dataclasses
import functools
import math
from collections.abc import Callable, Mapping
from typing import Any, Protocol

import mlx.core as mx

from mlx_lm.cache.kv.encodings import (
    Encoded,
    Encoding,
    EncodingContext,
    EncodingPolicy,
    IdentityEncoding,
    LengthEncodingPolicy,
    QuantizedEncoding,
)
from mlx_lm.cache.layer_cache import (
    Mask,
    ShapeDtype,
    Storage,
    append_zeros,
    check_array,
)

__all__ = [
    "StoredTokens",
    "TokenStorage",
    "TokenStorageFactory",
    "DenseTokenStorage",
    "TransientTokenStorage",
    "make_token_storage",
]

# Rows and dense buffers are [sequences, heads, tokens, width].
_TOKEN_AXIS = 2

# Dense buffers grow by a multiple of this many slots.
_LENGTH_CHUNK = 256

_IDENTITY = IdentityEncoding()


@dataclasses.dataclass(frozen=True, kw_only=True)
class StoredTokens:
    """A sequence's tokens as a token storage keeps them: the rows of each live
    range, in ``encoding``."""

    ranges: tuple[tuple[int, int], ...]
    rows: tuple[dict[str, Encoded], ...]
    encoding: Encoding


class TokenStorage(Storage):
    """Rows per sequence along a position axis: named arrays of [heads, width]
    per token, for every position or the last ``window`` plus ``max_rollback``.
    With ``max_kv_size``, a layer whose window is missing or larger keeps its
    first ``num_sinks`` positions and the last ``max_kv_size - num_sinks``."""

    def __init__(
        self,
        *,
        rows: Mapping[str, ShapeDtype],
        window: int | None,
        max_rollback: int = 0,
        max_kv_size: int | None = None,
        num_sinks: int = 4,
    ):
        super().__init__()
        if not rows:
            raise ValueError(
                "A token storage keeps at least one named array per token."
            )
        if max_rollback < 0:
            raise ValueError(f"max_rollback can't be negative, but is {max_rollback}.")
        if num_sinks < 0:
            raise ValueError(f"num_sinks can't be negative, but is {num_sinks}.")
        if max_kv_size is not None and max_kv_size < 1:
            raise ValueError(f"max_kv_size can't be less than 1, but is {max_kv_size}.")
        if max_kv_size is not None and num_sinks >= max_kv_size:
            raise ValueError(
                f"A layer capped at {max_kv_size} positions keeps fewer sinks "
                f"than that, not {num_sinks}."
            )

        if max_kv_size is not None and (window is None or window > max_kv_size):
            window = max_kv_size - num_sinks
        else:
            num_sinks = 0
        if window is not None and window < 1:
            raise ValueError(f"A window holds at least 1 position, not {window}.")
        if window is not None and max_rollback > window:
            raise ValueError(
                f"A window of {window} can't roll back {max_rollback} tokens."
            )

        # Arrays, since copy.deepcopy can't copy an mx.Dtype.
        self._empty_rows = {}
        for name, row in rows.items():
            num_heads, width = row.shape
            self._empty_rows[name] = mx.zeros((0, num_heads, 0, width), row.dtype)
        self._window = window
        self._max_rollback = max_rollback
        self._num_sinks = num_sinks

    def write(
        self,
        rows: Mapping[str, mx.array],
        *,
        starts: tuple[int, ...],
        num_tokens: int,
        positions: mx.array,
    ) -> tuple[dict[str, Encoded], Encoding]:
        """Store a forward's rows, at ``positions`` [sequences, tokens]; return
        those its queries attend to, laid out as ``key_positions`` says, and the
        encoding they are in."""
        self._check_arrays(rows, num_sequences=len(starts), num_tokens=num_tokens)
        return self._write(
            rows, starts=starts, num_tokens=num_tokens, positions=positions
        )

    def mask(
        self,
        *,
        starts: tuple[int, ...],
        num_tokens: int,
        positions: mx.array,
        return_array: bool = False,
    ) -> Mask | None:
        """Which of the rows ``write`` returns each query of a forward of
        ``num_tokens`` tokens from ``starts``, at ``positions``, attends to:
        None for every row, "causal", or [sequences, 1, queries, rows]."""
        if num_tokens == 1 and self._returns_only_attended_rows(starts=starts):
            return None
        end = self._aligned_key_end(starts=starts, num_tokens=num_tokens)
        if end is not None:
            # Every key before a query is in its sinks or window.
            if self._window is None or end <= self._window + self._num_sinks:
                if num_tokens == 1:
                    return None
                if not return_array:
                    return "causal"

        queries = positions[:, :, None]
        keys = self.key_positions(
            starts=starts, num_tokens=num_tokens, positions=positions
        )[:, None, :]
        mask = (keys >= 0) & (keys <= queries)
        if self._window is not None:
            seen = keys > queries - self._window
            if self._num_sinks:
                seen = seen | (keys < self._num_sinks)
            mask = mask & seen
        return mask[:, None]

    @abc.abstractmethod
    def key_positions(
        self, *, starts: tuple[int, ...], num_tokens: int, positions: mx.array
    ) -> mx.array:
        """The position of each row ``write`` returns, [sequences, rows];
        negative where there is none. Past a shorter sequence's end, rows carry
        positions after its queries, which the mask hides."""

    @abc.abstractmethod
    def take(self, positions: mx.array) -> dict[str, mx.array]:
        """The rows at ``positions`` [sequences, picked], decoded: [sequences,
        heads, picked, width] per name."""

    @property
    def max_rollback(self) -> int | None:
        # Without a window every row is kept.
        if self._window is None:
            return None
        return self._max_rollback

    @property
    @abc.abstractmethod
    def encoding(self) -> Encoding:
        """How the rows are stored now."""

    @property
    def encoding_policy(self) -> EncodingPolicy | None:
        """The policy that chooses encodings; None when rows stay as written."""
        return None

    @property
    def window(self) -> int | None:
        return self._window

    @property
    def num_sinks(self) -> int:
        """The first positions kept besides the window."""
        return self._num_sinks

    @abc.abstractmethod
    def _write(
        self,
        rows: Mapping[str, mx.array],
        *,
        starts: tuple[int, ...],
        num_tokens: int,
        positions: mx.array,
    ) -> tuple[dict[str, Encoded], Encoding]:
        """``write``, after the rows are checked."""

    def _returns_only_attended_rows(self, *, starts: tuple[int, ...]) -> bool:
        """Whether ``write`` returns only rows that a forward of one token from
        ``starts`` attends to."""
        del starts
        return False

    @abc.abstractmethod
    def _aligned_key_end(
        self, *, starts: tuple[int, ...], num_tokens: int
    ) -> int | None:
        """``end`` when every sequence's rows are positions 0 to ``end - 1``, in
        order; otherwise None."""

    def _check_arrays(
        self, rows: Mapping[str, mx.array], *, num_sequences: int, num_tokens: int
    ) -> None:
        """Raise unless ``rows`` holds ``num_sequences`` x ``num_tokens`` rows of
        each array, as written."""
        if rows.keys() != self._empty_rows.keys():
            raise ValueError(
                f"Expected rows {sorted(self._empty_rows)}, not {sorted(rows)}."
            )
        for name, array in rows.items():
            empty = self._empty_rows[name]
            _, num_heads, _, width = empty.shape
            shape = (num_sequences, num_heads, num_tokens, width)
            check_array(array, name=name, shape=shape, dtype=empty.dtype)


class TokenStorageFactory(Protocol):
    """A storage class, or a functools.partial of one with the caller's
    settings: a layer calls it with its rows and window."""

    def __call__(
        self, *, rows: Mapping[str, ShapeDtype], window: int | None
    ) -> TokenStorage: ...


class DenseTokenStorage(TokenStorage):
    """A buffer per encoded array, [sequences, heads, slots, width]: a slot per
    position, or with a window, the slots of a ``Ring``. The slots grow in
    chunks, by an eighth at least, or to what ``reserve`` asked for. Before
    every write and copy it asks ``encoding_policy``, if any, which encoding to
    keep its rows in."""

    def __init__(
        self,
        *,
        rows: Mapping[str, ShapeDtype],
        window: int | None,
        max_rollback: int = 0,
        max_kv_size: int | None = None,
        num_sinks: int = 4,
        encoding_policy: EncodingPolicy | None = None,
    ):
        super().__init__(
            rows=rows,
            window=window,
            max_rollback=max_rollback,
            max_kv_size=max_kv_size,
            num_sinks=num_sinks,
        )
        if encoding_policy is not None:
            # Found now, not once the policy first encodes.
            encoding_policy.check_rows(rows)
        self._encoding_policy = encoding_policy
        self._encoding: Encoding = _IDENTITY
        self._ring: "Ring | None" = None
        if self._window is not None:
            self._ring = Ring(
                window=self._window,
                max_rollback=self._max_rollback,
                num_sinks=self._num_sinks,
            )
        self._reset()

    def allocate_sequences(self, num_sequences: int) -> None:
        self._rows = _map_rows(
            lambda array: append_zeros(array, num_sequences, axis=0), self._rows
        )

    def keep_sequences(self, sequences: tuple[int, ...]) -> None:
        # With none kept, the next sequences start as in a new storage.
        if not sequences:
            self._reset()
            return

        indices = mx.array(sequences, dtype=mx.int32)
        self._rows = _map_rows(lambda array: array[indices], self._rows)

    def read_sequence(
        self, sequence: int, *, length: int, longest: int
    ) -> StoredTokens:
        ranges = self._live_ranges(length, longest=longest)
        return StoredTokens(
            ranges=ranges,
            rows=tuple(
                self._read_rows(sequence, start=start, stop=stop)
                for start, stop in ranges
            ),
            encoding=self._encoding,
        )

    def check_sequence(self, contents: Any, *, length: int, longest: int) -> None:
        if not isinstance(contents, StoredTokens):
            raise ValueError(
                f"A token storage takes StoredTokens, not {type(contents).__name__}."
            )
        if contents.ranges != self._live_ranges(length, longest=longest):
            raise ValueError(
                f"Rows of positions {contents.ranges} are not what a sequence of "
                f"{length} tokens that held {longest} keeps here."
            )

        for (start, stop), rows in zip(contents.ranges, contents.rows, strict=True):
            decoded = {
                name: contents.encoding.decode(stored) for name, stored in rows.items()
            }
            self._check_arrays(decoded, num_sequences=1, num_tokens=stop - start)

    def write_sequence(
        self, sequence: int, *, contents: StoredTokens, length: int, longest: int
    ) -> None:
        self.check_sequence(contents, length=length, longest=longest)

        # The encoding stays after a rollback, so follow the longest.
        self._apply_policy(longest)
        rows = contents.rows
        if contents.encoding != self._encoding:
            rows = tuple(
                {
                    name: self._encoding.encode(contents.encoding.decode(stored))
                    for name, stored in range_rows.items()
                }
                for range_rows in rows
            )

        # Only grow: the other sequences may need more slots than this one.
        needed, target = self._slots_for(length)
        if self._num_slots < needed:
            self._resize(target)
        for (start, stop), range_rows in zip(contents.ranges, rows, strict=True):
            self._place(
                range_rows,
                sequences=slice(sequence, sequence + 1),
                start=start,
                num_tokens=stop - start,
            )

    def reserve(self, length: int) -> None:
        # Applied the next time the slots grow; holds until the next reserve or
        # until the storage empties.
        self._reserved = length

    def key_positions(
        self, *, starts: tuple[int, ...], num_tokens: int, positions: mx.array
    ) -> mx.array:
        start = max(starts)
        end = start + num_tokens
        ring = self._ring
        if ring is not None and end > ring.capacity_for(num_tokens, start=start):
            last = positions[:, -1:]
            return ring.slot_positions(last, num_tokens=num_tokens, start=start)
        return mx.broadcast_to(mx.arange(end), (len(starts), end))

    def take(self, positions: mx.array) -> dict[str, mx.array]:
        if positions.ndim != 2 or positions.shape[0] != self._num_sequences:
            raise ValueError(
                f"Expected positions [sequences, picked] for {self._num_sequences} "
                f"sequences, not of shape {tuple(positions.shape)}."
            )
        # From the whole buffers: a gather from a slice of them is slower.
        slots = self._slot_of(positions)[:, None, :, None]
        taken = _map_rows(
            lambda array: mx.take_along_axis(array, slots, axis=_TOKEN_AXIS),
            self._rows,
        )
        return {name: self._encoding.decode(encoded) for name, encoded in taken.items()}

    def depends_on(self, *arrays: mx.array) -> None:
        # The first stored array, as evaluating the rows evaluates it.
        name, encoded = next(iter(self._rows.items()))
        tied = (mx.depends(encoded[0], list(arrays)), *encoded[1:])
        self._rows = {**self._rows, name: tied}

    @property
    def encoding(self) -> Encoding:
        return self._encoding

    @property
    def encoding_policy(self) -> EncodingPolicy | None:
        return self._encoding_policy

    @property
    def state(self) -> tuple[mx.array, ...]:
        return tuple(array for encoded in self._rows.values() for array in encoded)

    def _reset(self) -> None:
        self._encoding = _IDENTITY
        self._rows = {
            name: self._encoding.encode(mx.zeros_like(empty))
            for name, empty in self._empty_rows.items()
        }
        if self._ring is not None:
            self._ring.reset()
        self._reserved = 0
        self._longest_since_empty = 0

    def _read_rows(self, sequence: int, *, start: int, stop: int) -> dict[str, Encoded]:
        """Positions ``[start, stop)`` of ``sequence``, in order, as stored."""
        slots = self._slot_of(mx.arange(start, stop))

        def taken(array: mx.array) -> mx.array:
            return mx.take(array[sequence : sequence + 1], slots, axis=_TOKEN_AXIS)

        return _map_rows(taken, self._rows)

    def _write(
        self,
        rows: Mapping[str, mx.array],
        *,
        starts: tuple[int, ...],
        num_tokens: int,
        positions: mx.array,
    ) -> tuple[dict[str, Encoded], Encoding]:
        end = max(starts) + num_tokens
        self._apply_policy(end)
        encoded = {name: self._encoding.encode(array) for name, array in rows.items()}
        if self._ring is not None:
            self._fit_ring(
                self._ring, starts=starts, num_tokens=num_tokens, positions=positions
            )
        self._fit_length(end)
        self._store(encoded, starts=starts, num_tokens=num_tokens, positions=positions)

        slots = self._slots_in_use(end)
        if slots == self._num_slots:
            return self._rows, self._encoding
        sliced = {
            name: tuple(array[:, :, :slots] for array in arrays)
            for name, arrays in self._rows.items()
        }
        return sliced, self._encoding

    def _returns_only_attended_rows(self, *, starts: tuple[int, ...]) -> bool:
        # A full ring of exactly the window holds only what the newest query
        # sees, besides the sinks.
        return (
            self._window is not None
            and self._max_rollback == 0
            and min(starts) >= self._num_sinks + self._window - 1
        )

    def _aligned_key_end(
        self, *, starts: tuple[int, ...], num_tokens: int
    ) -> int | None:
        if len(set(starts)) > 1:
            return None

        end = starts[0] + num_tokens
        ring = self._ring
        if ring is not None and end > ring.capacity_for(num_tokens, start=starts[0]):
            return None
        return end

    def _live_ranges(self, length: int, *, longest: int) -> tuple[tuple[int, int], ...]:
        """The positions a query can still attend in a sequence of ``length``
        tokens that held ``longest``, in ranges apart: all of them, or the sinks
        and what the queries after the deepest rollback see."""
        if self._window is None:
            return ((0, length),) if length else ()
        recent = longest - self._window - self._max_rollback + 1
        if recent <= self._num_sinks:
            return ((0, length),) if length else ()

        ranges = []
        if self._num_sinks and length:
            ranges.append((0, min(self._num_sinks, length)))
        if recent < length:
            ranges.append((recent, length))
        return tuple(ranges)

    def _apply_policy(self, length: int) -> None:
        if self._encoding_policy is None:
            return

        self._longest_since_empty = max(self._longest_since_empty, length)
        context = EncodingContext(longest_since_empty=self._longest_since_empty)
        encoding = self._encoding_policy.choose(context)
        if encoding == self._encoding:
            return

        converted = {}
        for name, stored in self._rows.items():
            decoded = self._encoding.decode(stored)
            # On the GPU, MLX 0.32 crashes writing into what quantizing an
            # empty array made by another op gives; fresh zeros are fine.
            if decoded.size == 0:
                decoded = mx.zeros(decoded.shape, decoded.dtype)
            converted[name] = encoding.encode(decoded)
        self._rows = converted
        self._encoding = encoding

    def _place(
        self, rows: dict[str, Encoded], *, sequences: slice, start: int, num_tokens: int
    ) -> None:
        """Write ``rows`` as ``num_tokens`` positions of ``sequences`` from
        ``start``, into slots they have. In place: a new array would copy the
        whole buffer."""
        runs = self._runs(start=start, num_tokens=num_tokens)
        for name, new_arrays in rows.items():
            for stored, new in zip(self._rows[name], new_arrays, strict=True):
                for slot, first, stop in runs:
                    # A slice costs a call per array: only a split write slices.
                    run = new if stop - first == num_tokens else new[:, :, first:stop]
                    run = mx.contiguous(run) if run.shape == stored.shape else run
                    stored[sequences, :, slot : slot + stop - first] = run

    def _fit_ring(
        self,
        ring: "Ring",
        *,
        starts: tuple[int, ...],
        num_tokens: int,
        positions: mx.array,
    ) -> None:
        """Size ``ring`` for a forward of ``num_tokens``, moving the rows that
        change slots."""
        sources = ring.resize(starts=starts, num_tokens=num_tokens, positions=positions)
        if sources is None:
            return

        indices = sources[:, None, :, None]

        def moved(array: mx.array) -> mx.array:
            return mx.take_along_axis(array, indices, axis=_TOKEN_AXIS)

        self._rows = _map_rows(moved, self._rows)

    def _fit_length(self, length: int) -> None:
        """Grow the slots to hold ``length`` positions, or shrink them once less
        than half is in use or the ring keeps fewer."""
        needed, target = self._slots_for(length)
        num_slots = self._num_slots
        if num_slots < needed:
            _, grown = self._slots_for(num_slots + num_slots // 8)
            self._resize(max(target, grown))
        elif 2 * target < num_slots or (
            self._ring is not None and num_slots > self._ring.capacity
        ):
            self._resize(target)

    def _store(
        self,
        rows: dict[str, Encoded],
        *,
        starts: tuple[int, ...],
        num_tokens: int,
        positions: mx.array,
    ) -> None:
        """Write every sequence's rows into its slots: in slices when they all
        start at one position, otherwise in one scatter."""
        if len(set(starts)) == 1:
            self._place(
                rows, sequences=slice(None), start=starts[0], num_tokens=num_tokens
            )
            return

        slots = self._slot_of(positions)[:, None, :, None]
        scattered = {}
        for name, new_arrays in rows.items():
            pairs = zip(self._rows[name], new_arrays, strict=True)
            scattered[name] = tuple(
                mx.put_along_axis(
                    stored, mx.broadcast_to(slots, new.shape), new, axis=_TOKEN_AXIS
                )
                for stored, new in pairs
            )
        self._rows = scattered

    def _resize(self, num_slots: int) -> None:
        self._rows = _map_rows(
            lambda array: _resized(array, num_slots=num_slots), self._rows
        )

    def _slot_of(self, positions: mx.array) -> mx.array:
        if self._ring is None:
            return positions
        return self._ring.slot_of(positions)

    def _runs(self, *, start: int, num_tokens: int) -> list[tuple[int, int, int]]:
        if self._ring is None:
            return [(start, 0, num_tokens)]
        return self._ring.runs(start=start, num_tokens=num_tokens)

    def _slots_for(self, length: int) -> tuple[int, int]:
        """The slots ``length`` positions need, and the size to give them:
        chunked, at least the reservation, at most the sinks and the ring."""
        needed = length
        target = math.ceil(max(length, self._reserved) / _LENGTH_CHUNK) * _LENGTH_CHUNK
        if self._ring is not None:
            needed = min(needed, self._ring.capacity)
            target = min(target, self._ring.capacity)
        return needed, target

    def _slots_in_use(self, end: int) -> int:
        """The slots holding positions before ``end``."""
        if self._ring is None:
            return end
        return min(end, self._ring.capacity)

    @property
    def _num_sequences(self) -> int:
        return next(iter(self._rows.values()))[0].shape[0]

    @property
    def _num_slots(self) -> int:
        return next(iter(self._rows.values()))[0].shape[_TOKEN_AXIS]


class TransientTokenStorage(TokenStorage):
    """The rows of one forward from position 0, returned as given and not kept."""

    def __init__(self, *, rows: Mapping[str, ShapeDtype], window: int | None):
        super().__init__(rows=rows, window=window)

    def allocate_sequences(self, num_sequences: int) -> None:
        del num_sequences

    def keep_sequences(self, sequences: tuple[int, ...]) -> None:
        del sequences

    def read_sequence(
        self, sequence: int, *, length: int, longest: int
    ) -> StoredTokens:
        del sequence, length, longest
        raise ValueError("A transient storage keeps no rows to copy.")

    def check_sequence(self, contents: Any, *, length: int, longest: int) -> None:
        del contents, length, longest
        raise ValueError("A transient storage holds one forward; it takes no copies.")

    def write_sequence(
        self, sequence: int, *, contents: StoredTokens, length: int, longest: int
    ) -> None:
        del sequence
        self.check_sequence(contents, length=length, longest=longest)

    def key_positions(
        self, *, starts: tuple[int, ...], num_tokens: int, positions: mx.array
    ) -> mx.array:
        del num_tokens
        self._check_from_start(starts)
        return positions

    def take(self, positions: mx.array) -> dict[str, mx.array]:
        del positions
        raise ValueError("A transient storage keeps no rows to take.")

    def depends_on(self, *arrays: mx.array) -> None:
        del arrays

    @property
    def encoding(self) -> Encoding:
        return _IDENTITY

    @property
    def max_rollback(self) -> int:
        # It keeps no rows to roll back to.
        return 0

    @property
    def state(self) -> tuple[mx.array, ...]:
        return ()

    def _write(
        self,
        rows: Mapping[str, mx.array],
        *,
        starts: tuple[int, ...],
        num_tokens: int,
        positions: mx.array,
    ) -> tuple[dict[str, Encoded], Encoding]:
        del num_tokens, positions
        self._check_from_start(starts)
        return {name: (array,) for name, array in rows.items()}, _IDENTITY

    def _aligned_key_end(
        self, *, starts: tuple[int, ...], num_tokens: int
    ) -> int | None:
        self._check_from_start(starts)
        return num_tokens

    def _check_from_start(self, starts: tuple[int, ...]) -> None:
        if any(starts):
            raise ValueError(
                "A transient storage holds one forward from position 0, not "
                f"one from {starts}."
            )


def make_token_storage(
    *,
    max_rollback: int = 0,
    max_kv_size: int | None = None,
    bits: int | None = None,
    group_size: int = 64,
    quantize_from: int = 0,
) -> TokenStorageFactory:
    """Dense token storage with rollback room, a size cap, and rows quantized to
    ``bits`` once a sequence holds ``quantize_from`` tokens."""
    encoding_policy = None
    if bits is not None:
        quantized = QuantizedEncoding(bits=bits, group_size=group_size)
        encoding_policy = LengthEncodingPolicy(quantized, from_length=quantize_from)
    return functools.partial(
        DenseTokenStorage,
        max_rollback=max_rollback,
        max_kv_size=max_kv_size,
        encoding_policy=encoding_policy,
    )


class Ring:
    """Where a dense storage with a window keeps positions: the first
    ``num_sinks`` in slots of their own, then a ring of the last ``window`` plus
    ``max_rollback``. A longer forward grows the ring to hold its own rows and
    the window before them that the sequence has; decode shrinks it back."""

    def __init__(self, *, window: int, max_rollback: int, num_sinks: int):
        self._window = window
        self._max_rollback = max_rollback
        self._num_sinks = num_sinks
        self._size = window + max_rollback

    def capacity_for(self, num_tokens: int, *, start: int) -> int:
        """The slots of a forward of ``num_tokens`` from ``start``: the sinks and
        its ring."""
        return self._num_sinks + self._size_for(num_tokens, start=start)

    def slot_of(self, positions: mx.array) -> mx.array:
        sinks = self._num_sinks
        if not sinks:
            return positions % self._size
        return mx.where(
            positions < sinks, positions, sinks + (positions - sinks) % self._size
        )

    def runs(self, *, start: int, num_tokens: int) -> list[tuple[int, int, int]]:
        """Where the rows of a write from ``start`` go: ``(slot, first, stop)``
        puts rows ``first`` to ``stop - 1`` in the slots from ``slot``."""
        end = start + num_tokens
        sinks = self._num_sinks
        runs = []
        position = start
        while position < end:
            # The sinks and the ring's first lap are one run of slots.
            slot = position
            if position >= sinks:
                slot = sinks + (position - sinks) % self._size
            stop = min(end, position + self.capacity - slot)
            runs.append((slot, position - start, stop - start))
            position = stop
        return runs

    def slot_positions(
        self, last: mx.array, *, num_tokens: int, start: int
    ) -> mx.array:
        """Each slot's latest position up to ``last`` [sequences, 1], in the ring
        of a forward of ``num_tokens`` from ``start``: [sequences, slots];
        negative where there is none."""
        size = self._size_for(num_tokens, start=start)
        sinks = self._num_sinks
        slots = mx.arange(size)
        if not sinks:
            return slots + size * ((last - slots) // size)
        turns = (last - sinks - slots) // size
        recent = mx.where(turns >= 0, sinks + slots + size * turns, -1)
        first = mx.arange(sinks)
        first = mx.where(first <= last, first, -1)
        return mx.concatenate([first, recent], axis=1)

    def resize(
        self, *, starts: tuple[int, ...], num_tokens: int, positions: mx.array
    ) -> mx.array | None:
        """Size the ring for a forward of ``num_tokens`` at ``positions``; return
        the old slot of each new slot's row [sequences, slots], None if no rows
        move."""
        start = max(starts)
        size = self._size_for(num_tokens, start=start)
        if size == self._size:
            return None
        # Until either ring wraps, every position keeps its slot.
        if start <= self._num_sinks + min(self._size, size):
            self._size = size
            return None

        # Positions a sequence doesn't hold read some slot; the mask hides them.
        held = self.slot_positions(
            positions[:, :1] - 1, num_tokens=num_tokens, start=start
        )
        # Map through the old ring before switching to the new size.
        sources = self.slot_of(mx.maximum(held, 0))
        self._size = size
        return sources

    def reset(self) -> None:
        self._size = self._window + self._max_rollback

    @property
    def capacity(self) -> int:
        """The slots it keeps now: the sinks and the ring."""
        return self._num_sinks + self._size

    def _size_for(self, num_tokens: int, *, start: int) -> int:
        """The ring a forward of ``num_tokens`` from ``start`` writes into: its
        own rows and as much of the window before its first query as the sequence
        has, or the rollback room if larger. A shorter prefill keeps a larger
        ring."""
        if num_tokens - 1 <= self._max_rollback:
            return self._window + self._max_rollback
        return max(self._size, min(start, self._window - 1) + num_tokens)


def _map_rows(
    function: Callable[[mx.array], mx.array], rows: dict[str, Encoded]
) -> dict[str, Encoded]:
    return {
        name: tuple(function(array) for array in encoded)
        for name, encoded in rows.items()
    }


def _resized(stored: mx.array, *, num_slots: int) -> mx.array:
    """``stored`` with ``num_slots`` slots per sequence, in a new buffer: the
    first slots it has, then zeros."""
    _, _, num_stored, _ = stored.shape
    if num_slots > num_stored:
        return append_zeros(stored, num_slots - num_stored, axis=_TOKEN_AXIS)

    # A copy, not a view, which would keep the whole buffer.
    return mx.contiguous(stored[:, :, :num_slots])
