# Copyright © 2026 Apple Inc.

import abc
import dataclasses
import math
from typing import Callable, Mapping, Sequence

import mlx.core as mx

from mlx_lm.cache.kv.encoding_policy import EncodingPolicy
from mlx_lm.cache.kv.encodings import Encoded, Encoding, IdentityEncoding
from mlx_lm.cache.layer_cache import Mask, ShapeDtype, Storage, check_array, leaves

__all__ = [
    "StoredTokens",
    "TokenStorage",
    "TokenStorageFactory",
    "DenseTokenStorage",
    "PagedTokenStorage",
    "TransientTokenStorage",
]

# Rows and dense buffers are [sequences, heads, tokens, width].
_TOKEN_AXIS = 2

_LENGTH_CHUNK = 256


def _first_array(rows: dict[str, Encoded]) -> mx.array:
    return next(iter(rows.values()))[0]


def _num_tokens(rows: dict[str, Encoded]) -> int:
    return _first_array(rows).shape[_TOKEN_AXIS]


def _map_rows(
    function: Callable[[mx.array], mx.array], rows: dict[str, Encoded]
) -> dict[str, Encoded]:
    """``rows`` with ``function`` applied to each stored array."""
    return {
        name: tuple(function(array) for array in encoded)
        for name, encoded in rows.items()
    }


def _map_row_pairs(
    function: Callable[[mx.array, mx.array], mx.array],
    rows: dict[str, Encoded],
    other_rows: dict[str, Encoded],
) -> dict[str, Encoded]:
    """``function`` of each stored array of ``rows`` and the array in the same
    place of ``other_rows``."""
    mapped = {}
    for name, encoded in rows.items():
        pairs = zip(encoded, other_rows[name], strict=True)
        mapped[name] = tuple(function(array, other) for array, other in pairs)
    return mapped


def _joined_ranges(ranges: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """``ranges`` with each run of adjacent ones made one."""
    joined: list[tuple[int, int]] = []
    for start, stop in ranges:
        if joined and joined[-1][1] == start:
            first, _ = joined.pop()
            joined.append((first, stop))
        else:
            joined.append((start, stop))
    return tuple(joined)


@dataclasses.dataclass(frozen=True, kw_only=True)
class StoredTokens:
    """A sequence's tokens as a token storage keeps them: the rows of each live
    range, or of adjacent pieces of one, each range in its encoding."""

    ranges: tuple[tuple[int, int], ...]
    rows: tuple[dict[str, Encoded], ...]
    encodings: tuple[Encoding, ...]


class TokenStorage(Storage):
    """Rows per sequence along a position axis: named arrays of [heads, width]
    per token, for every position or the last ``window`` plus ``max_rollback``.
    With ``max_kv_size``, a layer whose window is missing or larger keeps its
    first ``num_sinks`` positions and the last ``max_kv_size - num_sinks``.
    Before every write and copy it asks ``encoding_policy`` which encoding to
    keep them in."""

    def __init__(
        self,
        *,
        rows: Mapping[str, ShapeDtype],
        window: int | None,
        max_rollback: int = 0,
        max_kv_size: int | None = None,
        num_sinks: int = 4,
        encoding_policy: EncodingPolicy = EncodingPolicy(IdentityEncoding()),
    ):
        super().__init__()
        if max_rollback < 0:
            raise ValueError(f"max_rollback can't be negative, but is {max_rollback}.")
        if num_sinks < 0:
            raise ValueError(f"num_sinks can't be negative, but is {num_sinks}.")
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
        # Dropping old rows needs rollbacks within the window.
        if window is not None and max_rollback > window:
            raise ValueError(
                f"A window of {window} can't roll back {max_rollback} tokens."
            )

        # Rows as written, with no tokens: writes are checked against them.
        # Arrays, since copy.deepcopy can't copy an mx.Dtype.
        self._empty_rows = {}
        for name, row in rows.items():
            num_heads, width = row.shape
            self._empty_rows[name] = mx.zeros((0, num_heads, 0, width), row.dtype)
        self._window = window
        self._max_rollback = max_rollback
        self._num_sinks = num_sinks
        self._encoding_policy = encoding_policy
        # Nothing is stored yet: the first write or copy asks the policy.
        self._encoding: Encoding = IdentityEncoding()

    def read_sequence(self, sequence: int, *, length: int) -> StoredTokens:
        ranges = self._live_ranges(length)
        return StoredTokens(
            ranges=ranges,
            rows=tuple(
                self.read_rows(sequence, start=start, stop=stop)
                for start, stop in ranges
            ),
            encodings=(self._encoding,) * len(ranges),
        )

    def read_positions(
        self, sequence: int, *, start: int, stop: int
    ) -> StoredTokens | None:
        if self._window is not None:
            return None
        rows = self.read_rows(sequence, start=start, stop=stop)
        return StoredTokens(
            ranges=((start, stop),), rows=(rows,), encodings=(self._encoding,)
        )

    def write_sequence(
        self, sequence: int, *, contents: StoredTokens, length: int
    ) -> None:
        if not isinstance(contents, StoredTokens):
            raise ValueError(
                f"A token storage takes StoredTokens, not {type(contents).__name__}."
            )
        if _joined_ranges(contents.ranges) != self._live_ranges(length):
            raise ValueError(
                f"Rows of positions {contents.ranges} are not what a sequence of "
                f"{length} tokens keeps here."
            )
        # Check the rows as written before the policy re-encodes what's stored.
        decoded = [
            {name: encoding.decode(stored) for name, stored in rows.items()}
            for rows, encoding in zip(contents.rows, contents.encodings, strict=True)
        ]
        for (start, stop), rows in zip(contents.ranges, decoded, strict=True):
            self._check_rows(rows, num_sequences=1, num_tokens=stop - start)

        self._apply_policy(length)
        encoded = []
        for rows, decoded_rows, encoding in zip(
            contents.rows, decoded, contents.encodings, strict=True
        ):
            # Rows kept before a policy changed the encoding convert as stored
            # rows do.
            if encoding != self._encoding:
                rows = {
                    name: self._encoding.encode(array)
                    for name, array in decoded_rows.items()
                }
            encoded.append(rows)
        self._write_sequence(
            sequence, ranges=contents.ranges, rows=tuple(encoded), length=length
        )

    def write(
        self,
        rows: Mapping[str, mx.array],
        *,
        starts: tuple[int, ...],
        num_tokens: int,
    ) -> dict[str, Encoded]:
        """Store a forward's rows; return those its queries attend to, laid out
        as ``key_positions`` says."""
        self._check_rows(rows, num_sequences=len(starts), num_tokens=num_tokens)
        self._apply_policy(max(starts) + num_tokens)
        encoded = {name: self._encoding.encode(array) for name, array in rows.items()}
        return self._write(encoded, starts=starts, num_tokens=num_tokens)

    def mask(
        self, *, starts: tuple[int, ...], num_tokens: int, return_array: bool = False
    ) -> Mask | None:
        """Which of the rows ``write`` returns each query of a forward of
        ``num_tokens`` tokens from ``starts`` attends to: None for every row,
        "causal", or [sequences, 1, queries, rows]."""
        if num_tokens == 1 and self._returns_only_attended_rows(starts=starts):
            return None
        key_range = self._aligned_key_range(starts=starts, num_tokens=num_tokens)
        if key_range is not None:
            low, end = key_range
            # Every key before a query is in its sinks or window.
            if self._window is None or end - low <= self._window + self._num_sinks:
                if num_tokens == 1:
                    return None
                if not return_array:
                    return "causal"

        query_positions = mx.array(starts)[:, None] + mx.arange(num_tokens)
        queries = query_positions[:, :, None]
        keys = self.key_positions(starts=starts, num_tokens=num_tokens)[:, None, :]
        mask = (keys >= 0) & (keys <= queries)
        if self._window is not None:
            seen = keys > queries - self._window
            if self._num_sinks:
                seen = seen | (keys < self._num_sinks)
            mask = mask & seen
        return mask[:, None]

    @abc.abstractmethod
    def key_positions(self, *, starts: tuple[int, ...], num_tokens: int) -> mx.array:
        """The position of each row ``write`` returns, [sequences, rows];
        negative where there is none."""

    @abc.abstractmethod
    def read_rows(self, sequence: int, *, start: int, stop: int) -> dict[str, Encoded]:
        """Positions ``[start, stop)`` of ``sequence``, in order, as stored."""

    @abc.abstractmethod
    def depends_on(self, *arrays: mx.array) -> None: ...

    @property
    def max_rollback(self) -> int | None:
        # Without a window every row is kept.
        if self._window is None:
            return None
        return self._max_rollback

    @property
    def encoding(self) -> Encoding:
        """How the rows are stored now."""
        return self._encoding

    @property
    def encoding_policy(self) -> EncodingPolicy:
        return self._encoding_policy

    @property
    def window(self) -> int | None:
        return self._window

    @property
    def num_sinks(self) -> int:
        """The first positions kept besides the window."""
        return self._num_sinks

    def _live_ranges(self, length: int) -> tuple[tuple[int, int], ...]:
        """The positions a sequence of ``length`` tokens may still need, in ranges
        apart: all of them, or the sinks and what a rollback can bring back."""
        if self._window is None:
            return ((0, length),)
        recent = length - self._window - self._max_rollback
        ranges = [(0, min(self._num_sinks, length))]
        ranges.append((max(self._num_sinks, recent, 0), length))
        return _joined_ranges([(start, stop) for start, stop in ranges if stop > start])

    def _check_rows(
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

    def _apply_policy(self, length: int) -> None:
        encoding = self._encoding_policy.next_encoding(self._encoding, length=length)
        self._convert(encoding)

    def _convert(self, encoding: Encoding) -> None:
        """Store the rows in ``encoding`` from now on, re-encoding those stored."""
        if encoding == self._encoding:
            return
        old = self._encoding

        def converted(stored: Encoded) -> Encoded:
            decoded = old.decode(stored)
            # On the GPU, MLX 0.32 crashes writing into what quantizing an
            # empty array made by another op gives; fresh zeros are fine.
            if decoded.size == 0:
                decoded = mx.zeros(decoded.shape, decoded.dtype)
            return encoding.encode(decoded)

        self._convert_rows(converted)
        self._encoding = encoding

    @abc.abstractmethod
    def _convert_rows(self, converted: Callable[[Encoded], Encoded]) -> None:
        """Replace every stored array with what ``converted`` makes of it."""

    @abc.abstractmethod
    def _write_sequence(
        self,
        sequence: int,
        *,
        ranges: tuple[tuple[int, int], ...],
        rows: tuple[dict[str, Encoded], ...],
        length: int,
    ) -> None:
        """``write_sequence``, after the rows are checked and encoded: the rows
        of each range, which together are the live ranges of ``length`` tokens."""

    @abc.abstractmethod
    def _write(
        self, rows: dict[str, Encoded], *, starts: tuple[int, ...], num_tokens: int
    ) -> dict[str, Encoded]:
        """``write``, after the rows are checked and encoded."""

    def _returns_only_attended_rows(self, *, starts: tuple[int, ...]) -> bool:
        """Whether ``write`` returns only rows that a forward of one token from
        ``starts`` attends to."""
        del starts
        return False

    @abc.abstractmethod
    def _aligned_key_range(
        self, *, starts: tuple[int, ...], num_tokens: int
    ) -> tuple[int, int] | None:
        """``(low, end)`` when every sequence's rows are positions ``low`` to
        ``end - 1``, in order; otherwise None."""


# A storage class, or a functools.partial of one with the caller's settings: a
# layer calls it with its rows and window.
TokenStorageFactory = Callable[..., TokenStorage]


def _resized(stored: mx.array, *, num_sequences: int, num_slots: int) -> mx.array:
    """A copy of ``stored`` with ``num_sequences`` sequences of ``num_slots`` slots."""
    _, num_heads, _, width = stored.shape
    resized = mx.zeros((num_sequences, num_heads, num_slots, width), stored.dtype)
    kept = stored[:num_sequences, :, :num_slots]
    if kept.size:
        resized[: kept.shape[0], :, : kept.shape[_TOKEN_AXIS]] = kept
    return resized


def _concatenated_tokens(
    *, earlier: dict[str, Encoded], later: dict[str, Encoded]
) -> dict[str, Encoded]:
    def concatenated(earlier_array: mx.array, later_array: mx.array) -> mx.array:
        return mx.concatenate([earlier_array, later_array], axis=_TOKEN_AXIS)

    return _map_row_pairs(concatenated, earlier, later)


class DenseTokenStorage(TokenStorage):
    """A buffer per encoded array, [sequences, heads, slots, width]: every
    position, or a ring of the last ``window`` plus ``max_rollback`` after the
    first ``num_sinks``. With sinks it has a spare slot past the ring for rows a
    forward overwrites itself."""

    def __init__(
        self,
        *,
        rows: Mapping[str, ShapeDtype],
        window: int | None,
        max_rollback: int = 0,
        max_kv_size: int | None = None,
        num_sinks: int = 4,
        encoding_policy: EncodingPolicy = EncodingPolicy(IdentityEncoding()),
    ):
        super().__init__(
            rows=rows,
            window=window,
            max_rollback=max_rollback,
            max_kv_size=max_kv_size,
            num_sinks=num_sinks,
            encoding_policy=encoding_policy,
        )
        self._rows = {
            name: self._encoding.encode(mx.zeros_like(empty))
            for name, empty in self._empty_rows.items()
        }

        self._ring_size: int | None = None
        if self._window is not None:
            self._ring_size = self._window + max_rollback

    def allocate_sequences(self, num_sequences: int) -> None:
        # Appending zeros writes the buffer once; a resize writes it twice.
        def added(stored: mx.array) -> mx.array:
            zeros = mx.zeros((num_sequences, *stored.shape[1:]), stored.dtype)
            # Concatenating onto no sequences would copy the zeros once more.
            if stored.shape[0] == 0:
                return zeros
            return mx.concatenate([stored, zeros])

        self._rows = _map_rows(added, self._rows)

    def keep_sequences(self, sequences: tuple[int, ...]) -> None:
        indices = mx.array(sequences, dtype=mx.int32)
        self._rows = _map_rows(lambda array: array[indices], self._rows)

    def key_positions(self, *, starts: tuple[int, ...], num_tokens: int) -> mx.array:
        offset = mx.array(starts)
        if self._is_ordered(num_tokens):
            new = offset[:, None] + mx.arange(num_tokens)
            return mx.concatenate([self._history_positions(starts), new], axis=1)

        end = max(starts) + num_tokens
        if self._ring_size is None or end <= self._capacity:
            return mx.broadcast_to(mx.arange(end), (len(starts), end))

        # Each slot's latest position up to the last query; negative if unwritten.
        last = offset[:, None] + num_tokens - 1
        ring, sinks = self._ring_size, self._num_sinks
        slots = mx.arange(ring)
        if not sinks:
            return slots + ring * ((last - slots) // ring)
        turns = (last - sinks - slots) // ring
        recent = mx.where(turns >= 0, sinks + slots + ring * turns, -1)
        first = mx.arange(sinks)
        first = mx.where(first <= last, first, -1)
        return mx.concatenate([first, recent], axis=1)

    def read_rows(self, sequence: int, *, start: int, stop: int) -> dict[str, Encoded]:
        slots = self._slot_of(mx.arange(start, stop))

        def entry(array: mx.array) -> mx.array:
            return mx.take(array[sequence : sequence + 1], slots, axis=_TOKEN_AXIS)

        return _map_rows(entry, self._rows)

    def depends_on(self, *arrays: mx.array) -> None:
        # One array is enough: evaluating the storage evaluates them all.
        first = next(iter(self._rows))
        first_rows = {first: self._rows[first]}
        tied = _map_rows(lambda stored: mx.depends(stored, list(arrays)), first_rows)
        self._rows = {**self._rows, **tied}

    @property
    def state(self) -> tuple[mx.array, ...]:
        return leaves(self._rows)

    def _resize(self, *, num_sequences: int, num_slots: int) -> None:
        def resized(array: mx.array) -> mx.array:
            return _resized(array, num_sequences=num_sequences, num_slots=num_slots)

        self._rows = _map_rows(resized, self._rows)

    @property
    def _num_sequences(self) -> int:
        return _first_array(self._rows).shape[0]

    @property
    def _num_slots(self) -> int:
        return _first_array(self._rows).shape[_TOKEN_AXIS]

    def _is_ordered(self, num_tokens: int) -> bool:
        # Storing more than max_rollback + 1 tokens in the ring overwrites rows
        # that their own first queries need.
        return self._window is not None and num_tokens > self._max_rollback + 1

    def _history_positions(self, starts: tuple[int, ...]) -> mx.array:
        """The positions an ordered forward reads before its own: the sinks,
        then the last ``window - 1``; negative where there are none."""
        offset = mx.array(starts)
        if not self._num_sinks:
            length = self._history_length(starts)
            return offset[:, None] - length + mx.arange(length)

        sinks = self._num_sinks
        longest = max(starts)
        parts = []
        if longest > 0:
            first = mx.arange(sinks)
            parts.append(mx.where(first < offset[:, None], first, -1))
        length = min(self._window - 1, max(longest - sinks, 0))
        recent = offset[:, None] - length + mx.arange(length)
        parts.append(mx.where(recent >= sinks, recent, -1))
        return mx.concatenate(parts, axis=1)

    def _history_length(self, starts: tuple[int, ...]) -> int:
        return min(self._window - 1, max(starts))

    @property
    def _capacity(self) -> int:
        """The slots a window keeps: the sinks and the ring."""
        return self._num_sinks + self._ring_size

    def _slot_of(self, positions: mx.array) -> mx.array:
        if self._ring_size is None:
            return positions
        sinks = self._num_sinks
        if not sinks:
            return positions % self._ring_size
        return mx.where(
            positions < sinks, positions, sinks + (positions - sinks) % self._ring_size
        )

    def _convert_rows(self, converted: Callable[[Encoded], Encoded]) -> None:
        self._rows = {name: converted(rows) for name, rows in self._rows.items()}

    def _write_sequence(
        self,
        sequence: int,
        *,
        ranges: tuple[tuple[int, int], ...],
        rows: tuple[dict[str, Encoded], ...],
        length: int,
    ) -> None:
        # Only grow: the other sequences may need more slots than this one.
        needed, target = self._slots_for(length)
        if self._num_slots < needed:
            self._resize(num_sequences=self._num_sequences, num_slots=target)
        for (start, _), range_rows in zip(ranges, rows, strict=True):
            self._place(sequence, start=start, rows=range_rows)

    def _place(self, sequence: int, *, start: int, rows: dict[str, Encoded]) -> None:
        """Write ``rows`` as the positions of ``sequence`` from ``start``, into
        slots it has."""
        num_tokens = _num_tokens(rows)

        def write(stored: mx.array, new: mx.array) -> mx.array:
            # Straight into the buffer: rows made from a view of it would copy
            # all of it.
            for slot, first, stop in self._runs(start=start, num_tokens=num_tokens):
                # A run of every row needs no slice.
                run = new if stop - first == num_tokens else new[:, :, first:stop]
                stored[sequence : sequence + 1, :, slot : slot + stop - first] = run
            return stored

        self._rows = _map_row_pairs(write, self._rows, rows)

    def _slots_for(self, length: int) -> tuple[int, int]:
        """The slots ``length`` positions need, and the chunked size to give
        them, at most the ring."""
        if self._num_sinks:
            size = self._capacity + 1
            return size, size
        needed = length
        target = math.ceil(length / _LENGTH_CHUNK) * _LENGTH_CHUNK
        if self._ring_size is not None:
            needed = min(needed, self._ring_size)
            target = min(target, self._ring_size)
        return needed, target

    def _write_into(
        self, stored: mx.array, *, starts: tuple[int, ...], new: mx.array
    ) -> mx.array:
        num_tokens = new.shape[_TOKEN_AXIS]
        if len(set(starts)) == 1:
            for slot, first, stop in self._runs(start=starts[0], num_tokens=num_tokens):
                # A run of every row needs no slice.
                rows = new if stop - first == num_tokens else new[:, :, first:stop]
                stored[:, :, slot : slot + stop - first] = rows
            return stored
        if self._num_sinks:
            return self._scatter_kept(stored, starts=starts, new=new)

        # The sequences start at different slots: one scatter.
        indices = mx.array(starts)[:, None] + mx.arange(num_tokens)
        if self._ring_size is not None:
            indices = indices % self._ring_size

        indices = mx.broadcast_to(indices[:, None, :, None], new.shape)
        return mx.put_along_axis(stored, indices, new, axis=_TOKEN_AXIS)

    def _runs(self, *, start: int, num_tokens: int) -> list[tuple[int, int, int]]:
        """Where the rows of a write from ``start`` go: ``(slot, first, stop)``
        puts rows ``first`` to ``stop - 1`` in the slots from ``slot``. Ring
        rows that the write's own later rows overwrite are left out."""
        end = start + num_tokens
        if self._ring_size is None:
            return [(start, 0, num_tokens)]

        sinks = self._num_sinks
        ring = self._ring_size
        runs = []
        if start < sinks:
            runs.append((start, 0, min(end, sinks) - start))
        # The ring keeps the newest positions after the sinks, in one run or
        # two if they wrap around it.
        position = max(start, sinks, end - ring)
        while position < end:
            slot = sinks + (position - sinks) % ring
            stop = min(end, position + sinks + ring - slot)
            runs.append((slot, position - start, stop - start))
            position = stop
        return runs

    def _scatter_kept(
        self, stored: mx.array, *, starts: tuple[int, ...], new: mx.array
    ) -> mx.array:
        """Write every row to its slot in one scatter; ring rows that the
        forward's own later rows overwrite go to the spare slot."""
        num_tokens = new.shape[_TOKEN_AXIS]
        positions = mx.array(starts)[:, None] + mx.arange(num_tokens)
        newest = positions[:, -1:] - self._ring_size
        kept = (positions < self._num_sinks) | (positions > newest)
        slots = mx.where(kept, self._slot_of(positions), self._capacity)
        indices = mx.broadcast_to(slots[:, None, :, None], new.shape)
        return mx.put_along_axis(stored, indices, new, axis=_TOKEN_AXIS)

    def _write(
        self, rows: dict[str, Encoded], *, starts: tuple[int, ...], num_tokens: int
    ) -> dict[str, Encoded]:
        end = max(starts) + num_tokens
        self._fit_length(end)

        if not self._is_ordered(num_tokens):
            self._store(rows, starts=starts, num_tokens=num_tokens)
            slots = self._slots_in_use(end)
            return _map_rows(lambda array: array[:, :, :slots], self._rows)

        # Read the history before storing, which overwrites part of it.
        history = self._history(starts)
        self._store(rows, starts=starts, num_tokens=num_tokens)
        return _concatenated_tokens(earlier=history, later=rows)

    def _fit_length(self, length: int) -> None:
        """Grow the slots to hold ``length`` positions, or shrink them once less
        than half is in use."""
        needed, target = self._slots_for(length)
        num_slots = self._num_slots
        if num_slots < needed or 2 * target < num_slots:
            self._resize(num_sequences=self._num_sequences, num_slots=target)

    def _store(
        self, rows: dict[str, Encoded], *, starts: tuple[int, ...], num_tokens: int
    ) -> None:
        too_long = self._ring_size is not None and num_tokens > self._ring_size
        if too_long and not self._num_sinks:
            # Only the newest tokens fit in the ring.
            newest = self._ring_size
            rows = _map_rows(lambda array: array[:, :, -newest:], rows)
            starts = tuple(start + num_tokens - newest for start in starts)

        def write(stored: mx.array, new: mx.array) -> mx.array:
            return self._write_into(stored, starts=starts, new=new)

        self._rows = _map_row_pairs(write, self._rows, rows)

    def _slots_in_use(self, end: int) -> int:
        """The slots holding positions before ``end``."""
        if self._ring_size is None:
            return end
        return min(end, self._capacity)

    def _history(self, starts: tuple[int, ...]) -> dict[str, Encoded]:
        # Sequences with a shorter history read slot 0 there, which the mask
        # hides; a ring that isn't full yet has no slots for the negatives.
        positions = mx.maximum(self._history_positions(starts), 0)
        slots = self._slot_of(positions)[:, None, :, None]

        def gathered(array: mx.array) -> mx.array:
            return mx.take_along_axis(array, slots, axis=_TOKEN_AXIS)

        return _map_rows(gathered, self._rows)

    def _returns_only_attended_rows(self, *, starts: tuple[int, ...]) -> bool:
        # A full ring of exactly the window holds only what the newest query
        # sees, besides the sinks.
        return (
            self._ring_size is not None
            and self._max_rollback == 0
            and min(starts) >= self._capacity - 1
        )

    def _aligned_key_range(
        self, *, starts: tuple[int, ...], num_tokens: int
    ) -> tuple[int, int] | None:
        if len(set(starts)) > 1:
            return None

        start = starts[0]
        end = start + num_tokens
        if self._is_ordered(num_tokens):
            # The history then holds the sinks, apart from the recent rows.
            if self._num_sinks and start > 0:
                return None
            return start - self._history_length(starts), end
        if self._ring_size is not None and end > self._capacity:
            return None
        return 0, end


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


class PagedTokenStorage(TokenStorage):
    """A pool per encoded array, [blocks * block_size, heads, width], and a
    table of block ids per sequence. A sequence holds only the blocks it needs;
    the pool shrinks once more than half of it is free."""

    def __init__(
        self,
        *,
        rows: Mapping[str, ShapeDtype],
        window: int | None,
        max_rollback: int = 0,
        max_kv_size: int | None = None,
        num_sinks: int = 4,
        block_size: int,
        encoding_policy: EncodingPolicy = EncodingPolicy(IdentityEncoding()),
    ):
        super().__init__(
            rows=rows,
            window=window,
            max_rollback=max_rollback,
            max_kv_size=max_kv_size,
            num_sinks=num_sinks,
            encoding_policy=encoding_policy,
        )
        if block_size < 1:
            raise ValueError(f"A block holds at least 1 position, not {block_size}.")
        if self._num_sinks:
            raise ValueError(
                "Paged storage doesn't keep sink positions yet: give num_sinks=0, "
                "or use dense storage."
            )
        self._rows = {}
        for name, row in rows.items():
            num_heads, width = row.shape
            pool = mx.zeros((0, num_heads, width), row.dtype)
            self._rows[name] = self._encoding.encode(pool)
        self._block_size = block_size

        self._tables: list[_Table] = []
        self._free: list[int] = []

    def allocate_sequences(self, num_sequences: int) -> None:
        self._tables.extend(_Table() for _ in range(num_sequences))

    def keep_sequences(self, sequences: tuple[int, ...]) -> None:
        kept = set(sequences)
        for index, table in enumerate(self._tables):
            if index not in kept:
                self._free.extend(table.blocks)
        self._tables = [self._tables[index] for index in sequences]

        if 2 * len(self._free) > self._num_blocks:
            self._compact()

    def key_positions(self, *, starts: tuple[int, ...], num_tokens: int) -> mx.array:
        lows, ends = self._key_bounds(starts=starts, num_tokens=num_tokens)
        num_keys = max(end - low for low, end in zip(lows, ends, strict=True))
        return mx.array(lows)[:, None] + mx.arange(num_keys)

    def read_rows(self, sequence: int, *, start: int, stop: int) -> dict[str, Encoded]:
        positions = mx.arange(start, stop)[None]
        slots = self._slots((self._tables[sequence],), positions)

        def gathered(pool: mx.array) -> mx.array:
            return _gathered(pool, slots=slots)

        return _map_rows(gathered, self._rows)

    def depends_on(self, *arrays: mx.array) -> None:
        # One array is enough: evaluating the storage evaluates them all.
        first = next(iter(self._rows))
        first_rows = {first: self._rows[first]}
        tied = _map_rows(lambda pool: mx.depends(pool, list(arrays)), first_rows)
        self._rows = {**self._rows, **tied}

    @property
    def state(self) -> tuple[mx.array, ...]:
        return leaves(self._rows)

    @property
    def _num_blocks(self) -> int:
        return _first_array(self._rows).shape[0] // self._block_size

    def _compact(self) -> None:
        """Move the blocks in use to the front of pools that hold only them."""
        used = [block for table in self._tables for block in table.blocks]
        numbers = {block: number for number, block in enumerate(used)}
        blocks = mx.array(used, dtype=mx.int32)
        slots = (
            blocks[:, None] * self._block_size + mx.arange(self._block_size)
        ).reshape(-1)

        self._rows = _map_rows(lambda pool: pool[slots], self._rows)
        self._tables = [
            _Table(tuple(numbers[block] for block in table.blocks), table.first)
            for table in self._tables
        ]
        self._free = []

    def _key_bounds(
        self, *, starts: tuple[int, ...], num_tokens: int
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Each sequence's attended positions, from its low to its end."""
        ends = tuple(start + num_tokens for start in starts)
        if self._window is None:
            return (0,) * len(ends), ends
        lows = tuple(max(0, start - self._window + 1) for start in starts)
        return lows, ends

    def _slots(self, tables: Sequence[_Table], positions: mx.array) -> mx.array:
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

    def _convert_rows(self, converted: Callable[[Encoded], Encoded]) -> None:
        self._rows = {name: converted(pool) for name, pool in self._rows.items()}

    def _write_sequence(
        self,
        sequence: int,
        *,
        ranges: tuple[tuple[int, int], ...],
        rows: tuple[dict[str, Encoded], ...],
        length: int,
    ) -> None:
        self._free.extend(self._tables[sequence].blocks)
        # Without sinks the live positions are one range, from the first piece.
        first = ranges[0][0] // self._block_size if ranges else 0
        last = math.ceil(length / self._block_size)
        table = _Table(self._allocate(last - first), first)
        self._tables[sequence] = table
        for (start, _), range_rows in zip(ranges, rows, strict=True):
            self._scatter((table,), starts=(start,), rows=range_rows)

    def _allocate(self, count: int) -> tuple[int, ...]:
        if count <= 0:
            return ()
        if len(self._free) < count:
            self._grow(count - len(self._free))

        blocks = tuple(self._free[-count:])
        del self._free[-count:]
        return blocks

    def _grow(self, missing: int) -> None:
        """Add at least ``missing`` blocks, and an eighth more so that growing
        is rare."""
        num_blocks = self._num_blocks
        added = max(missing, num_blocks // 8)
        padding = [(0, added * self._block_size), (0, 0), (0, 0)]

        self._rows = _map_rows(lambda pool: mx.pad(pool, padding), self._rows)
        self._free.extend(range(num_blocks, num_blocks + added))

    def _scatter(
        self,
        tables: Sequence[_Table],
        *,
        starts: tuple[int, ...],
        rows: dict[str, Encoded],
    ) -> None:
        num_tokens = _num_tokens(rows)
        if num_tokens == 0:
            return

        positions = mx.array(starts)[:, None] + mx.arange(num_tokens)
        slots = self._slots(tables, positions)

        def scattered(pool: mx.array, new: mx.array) -> mx.array:
            return _scattered(pool, slots=slots, new=new)

        self._rows = _map_row_pairs(scattered, self._rows, rows)

    def _write(
        self, rows: dict[str, Encoded], *, starts: tuple[int, ...], num_tokens: int
    ) -> dict[str, Encoded]:
        for sequence, start in enumerate(starts):
            self._fit(sequence, start=start, end=start + num_tokens)
        self._scatter(self._tables, starts=starts, rows=rows)

        # Past its end a sequence reads its last position; the mask hides it.
        _, ends = self._key_bounds(starts=starts, num_tokens=num_tokens)
        positions = self.key_positions(starts=starts, num_tokens=num_tokens)
        positions = mx.minimum(positions, mx.array(ends)[:, None] - 1)
        slots = self._slots(self._tables, positions)

        def gathered(pool: mx.array) -> mx.array:
            return _gathered(pool, slots=slots)

        return _map_rows(gathered, self._rows)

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

    def _aligned_key_range(
        self, *, starts: tuple[int, ...], num_tokens: int
    ) -> tuple[int, int] | None:
        lows, ends = self._key_bounds(starts=starts, num_tokens=num_tokens)
        if len(set(lows)) > 1 or len(set(ends)) > 1:
            return None
        return lows[0], ends[0]


class TransientTokenStorage(TokenStorage):
    """The rows of one forward from position 0, returned as given and not kept."""

    def __init__(
        self,
        *,
        rows: Mapping[str, ShapeDtype],
        window: int | None,
        encoding_policy: EncodingPolicy = EncodingPolicy(IdentityEncoding()),
    ):
        super().__init__(
            rows=rows,
            window=window,
            max_rollback=0,
            encoding_policy=encoding_policy,
        )

    def allocate_sequences(self, num_sequences: int) -> None:
        del num_sequences

    def keep_sequences(self, sequences: tuple[int, ...]) -> None:
        del sequences

    def key_positions(self, *, starts: tuple[int, ...], num_tokens: int) -> mx.array:
        self._check_from_start(starts)
        return mx.broadcast_to(mx.arange(num_tokens), (len(starts), num_tokens))

    def read_rows(self, sequence: int, *, start: int, stop: int) -> dict[str, Encoded]:
        del sequence, start, stop
        raise ValueError("A transient storage keeps no rows to copy.")

    def depends_on(self, *arrays: mx.array) -> None:
        del arrays

    @property
    def state(self) -> tuple[mx.array, ...]:
        return ()

    def _check_from_start(self, starts: tuple[int, ...]) -> None:
        if any(starts):
            raise ValueError(
                "A transient storage holds one forward from position 0, not "
                f"one from {starts}."
            )

    def _convert_rows(self, converted: Callable[[Encoded], Encoded]) -> None:
        del converted
        raise ValueError("A transient storage keeps rows as given.")

    def _write_sequence(
        self,
        sequence: int,
        *,
        ranges: tuple[tuple[int, int], ...],
        rows: tuple[dict[str, Encoded], ...],
        length: int,
    ) -> None:
        del sequence, ranges, rows, length
        raise ValueError("A transient storage holds one forward; it takes no copies.")

    def _write(
        self, rows: dict[str, Encoded], *, starts: tuple[int, ...], num_tokens: int
    ) -> dict[str, Encoded]:
        del num_tokens
        self._check_from_start(starts)
        return rows

    def _aligned_key_range(
        self, *, starts: tuple[int, ...], num_tokens: int
    ) -> tuple[int, int] | None:
        self._check_from_start(starts)
        return 0, num_tokens
