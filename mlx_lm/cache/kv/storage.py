# Copyright © 2026 Apple Inc.

import abc
import dataclasses
import math
from typing import Any, Callable, Mapping, Sequence

import mlx.core as mx

from mlx_lm.cache.kv.encoding_policy import EncodingPolicy
from mlx_lm.cache.kv.encodings import Encoded, Encoding, IdentityEncoding
from mlx_lm.cache.layer_cache import Mask, ShapeDtype, Storage, check_array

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

# Dense buffers grow by a multiple of this many slots.
_LENGTH_CHUNK = 256


@dataclasses.dataclass(frozen=True, kw_only=True)
class StoredTokens:
    """A sequence's tokens as a token storage keeps them: the rows of each live
    range, in ``encoding``."""

    ranges: tuple[tuple[int, int], ...]
    rows: tuple[dict[str, Encoded], ...]
    encoding: Encoding

    def prefix(self, length: int) -> "StoredTokens":
        """The rows of the first ``length`` positions, from a storage that keeps
        every position."""
        if self.ranges and (len(self.ranges) != 1 or self.ranges[0][0] != 0):
            raise ValueError(f"Rows of positions {self.ranges} aren't every position.")
        stop = self.ranges[0][1] if self.ranges else 0
        if not 0 <= length <= stop:
            raise ValueError(
                f"Rows of positions {self.ranges} hold no prefix of {length} tokens."
            )
        if length == 0:
            return StoredTokens(ranges=(), rows=(), encoding=self.encoding)

        (rows,) = self.rows
        prefix_rows = {
            name: tuple(array[:, :, :length] for array in encoded)
            for name, encoded in rows.items()
        }
        return StoredTokens(
            ranges=((0, length),), rows=(prefix_rows,), encoding=self.encoding
        )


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
        self._encoding_policy = encoding_policy
        # Until the first write or copy asks the policy.
        self._encoding: Encoding = IdentityEncoding()

    def read_sequence(
        self, sequence: int, *, length: int, longest: int
    ) -> StoredTokens:
        ranges = self._live_ranges(length, longest=longest)
        return StoredTokens(
            ranges=ranges,
            rows=tuple(
                self.read_rows(sequence, start=start, stop=stop)
                for start, stop in ranges
            ),
            encoding=self._encoding,
        )

    def check_sequence(self, contents: Any, *, length: int, longest: int) -> None:
        self._checked_rows(contents, length=length, longest=longest)

    def write_sequence(
        self, sequence: int, *, contents: StoredTokens, length: int, longest: int
    ) -> None:
        decoded = self._checked_rows(contents, length=length, longest=longest)

        self._apply_policy(length)
        rows = contents.rows
        if contents.encoding != self._encoding:
            rows = tuple(
                {
                    name: self._encoding.encode(array)
                    for name, array in range_rows.items()
                }
                for range_rows in decoded
            )
        self._write_sequence(sequence, ranges=contents.ranges, rows=rows, length=length)

    def write(
        self,
        rows: Mapping[str, mx.array],
        *,
        starts: tuple[int, ...],
        num_tokens: int,
        positions: mx.array,
    ) -> dict[str, Encoded]:
        """Store a forward's rows, at ``positions`` [sequences, tokens]; return
        those its queries attend to, laid out as ``key_positions`` says."""
        self._check_rows(rows, num_sequences=len(starts), num_tokens=num_tokens)
        self._apply_policy(max(starts) + num_tokens)
        encoded = {name: self._encoding.encode(array) for name, array in rows.items()}
        return self._write(
            encoded, starts=starts, num_tokens=num_tokens, positions=positions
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
        key_range = self._aligned_key_range(starts=starts, num_tokens=num_tokens)
        if key_range is not None:
            low, end = key_range
            # Every key before a query is in its sinks or window.
            if self._window is None or end - low <= self._window + self._num_sinks:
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
    def read_rows(self, sequence: int, *, start: int, stop: int) -> dict[str, Encoded]:
        """Positions ``[start, stop)`` of ``sequence``, in order, as stored."""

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
        self,
        rows: dict[str, Encoded],
        *,
        starts: tuple[int, ...],
        num_tokens: int,
        positions: mx.array,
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

    def _checked_rows(
        self, contents: Any, *, length: int, longest: int
    ) -> tuple[dict[str, mx.array], ...]:
        """The rows of ``contents``, decoded; raise unless a sequence of ``length``
        tokens that held ``longest`` keeps them here."""
        if not isinstance(contents, StoredTokens):
            raise ValueError(
                f"A token storage takes StoredTokens, not {type(contents).__name__}."
            )
        if contents.ranges != self._live_ranges(length, longest=longest):
            raise ValueError(
                f"Rows of positions {contents.ranges} are not what a sequence of "
                f"{length} tokens that held {longest} keeps here."
            )

        decoded = []
        for (start, stop), rows in zip(contents.ranges, contents.rows, strict=True):
            range_rows = {
                name: contents.encoding.decode(stored) for name, stored in rows.items()
            }
            self._check_rows(range_rows, num_sequences=1, num_tokens=stop - start)
            decoded.append(range_rows)
        return tuple(decoded)

    def _live_ranges(self, length: int, *, longest: int) -> tuple[tuple[int, int], ...]:
        """The positions a query can still attend in a sequence of ``length``
        tokens that held ``longest``, in ranges apart: all of them, or the sinks
        and what the queries after the deepest rollback see."""
        if self._window is None:
            return ((0, length),) if length else ()
        recent = longest - self._window - self._max_rollback + 1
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
        # Rows in the policy's encoding stay in it.
        if self._encoding is self._encoding_policy.encoding:
            return
        encoding = self._encoding_policy.next_encoding(self._encoding, length=length)
        self._convert(encoding)

    def _convert(self, encoding: Encoding) -> None:
        """Store the rows in ``encoding`` from now on, re-encoding those stored."""
        if encoding != self._encoding:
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


# A storage class, or a functools.partial of one with the caller's settings: a
# layer calls it with its rows and window.
TokenStorageFactory = Callable[..., TokenStorage]


class DenseTokenStorage(TokenStorage):
    """A buffer per encoded array, [sequences, heads, slots, width]: a slot per
    position, or with a window, the slots of a ``Ring``. The slots grow in
    chunks, by an eighth at least, or to what ``reserve`` asked for."""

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

        self._ring: "Ring | None" = None
        if self._window is not None:
            self._ring = Ring(
                window=self._window,
                max_rollback=self._max_rollback,
                num_sinks=self._num_sinks,
            )
        self._reserved = 0

    def allocate_sequences(self, num_sequences: int) -> None:
        def added(stored: mx.array) -> mx.array:
            zeros = mx.zeros((num_sequences, *stored.shape[1:]), stored.dtype)
            if stored.shape[0] == 0:
                return zeros
            return mx.concatenate([stored, zeros])

        self._rows = _map_rows(added, self._rows)

    def keep_sequences(self, sequences: tuple[int, ...]) -> None:
        # With none kept, the next sequences start as in a new storage.
        if not sequences:
            self._rows = _map_rows(_emptied, self._rows)
            if self._ring is not None:
                self._ring.reset()
            return

        indices = mx.array(sequences, dtype=mx.int32)
        self._rows = _map_rows(lambda array: array[indices], self._rows)

    def reserve(self, length: int) -> None:
        # Applied the next time the slots grow.
        self._reserved = length

    def key_positions(
        self, *, starts: tuple[int, ...], num_tokens: int, positions: mx.array
    ) -> mx.array:
        end = max(starts) + num_tokens
        if self._ring is not None and end > self._ring.capacity_for(num_tokens):
            return self._ring.slot_positions(positions[:, -1:], num_tokens=num_tokens)
        return mx.broadcast_to(mx.arange(end), (len(starts), end))

    def read_rows(self, sequence: int, *, start: int, stop: int) -> dict[str, Encoded]:
        slots = self._slot_of(mx.arange(start, stop))

        def taken(array: mx.array) -> mx.array:
            return mx.take(array[sequence : sequence + 1], slots, axis=_TOKEN_AXIS)

        return _map_rows(taken, self._rows)

    def depends_on(self, *arrays: mx.array) -> None:
        self._rows = _tied(self._rows, arrays)

    @property
    def state(self) -> tuple[mx.array, ...]:
        return _stored_arrays(self._rows)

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
            self._resize(target)
        for (start, _), range_rows in zip(ranges, rows, strict=True):
            self._place(sequence, start=start, rows=range_rows)

    def _write(
        self,
        rows: dict[str, Encoded],
        *,
        starts: tuple[int, ...],
        num_tokens: int,
        positions: mx.array,
    ) -> dict[str, Encoded]:
        end = max(starts) + num_tokens
        if self._ring is not None:
            self._fit_ring(
                self._ring, starts=starts, num_tokens=num_tokens, positions=positions
            )
        self._fit_length(end)
        self._store(rows, starts=starts, num_tokens=num_tokens, positions=positions)

        slots = self._slots_in_use(end)
        if slots == self._num_slots:
            return self._rows
        return {
            name: tuple(array[:, :, :slots] for array in arrays)
            for name, arrays in self._rows.items()
        }

    def _returns_only_attended_rows(self, *, starts: tuple[int, ...]) -> bool:
        # A full ring of exactly the window holds only what the newest query
        # sees, besides the sinks.
        return (
            self._window is not None
            and self._max_rollback == 0
            and min(starts) >= self._num_sinks + self._window - 1
        )

    def _aligned_key_range(
        self, *, starts: tuple[int, ...], num_tokens: int
    ) -> tuple[int, int] | None:
        if len(set(starts)) > 1:
            return None

        end = starts[0] + num_tokens
        if self._ring is not None and end > self._ring.capacity_for(num_tokens):
            return None
        return 0, end

    def _place(self, sequence: int, *, start: int, rows: dict[str, Encoded]) -> None:
        """Write ``rows`` as the positions of ``sequence`` from ``start``, into
        slots it has."""
        num_tokens = _num_tokens(rows)

        def write(stored: mx.array, new: mx.array) -> mx.array:
            # In place: a new array would copy the whole buffer.
            for slot, first, stop in self._runs(start=start, num_tokens=num_tokens):
                run = new[:, :, first:stop]
                stored[sequence : sequence + 1, :, slot : slot + stop - first] = run
            return stored

        self._rows = _map_row_pairs(write, self._rows, rows)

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

        _, num_slots = self._slots_for(max(starts) + num_tokens)
        indices = sources[:, None, :num_slots, None]

        def moved(array: mx.array) -> mx.array:
            return mx.take_along_axis(array, indices, axis=_TOKEN_AXIS)

        self._rows = _map_rows(moved, self._rows)

    def _fit_length(self, length: int) -> None:
        """Grow the slots to hold ``length`` positions, or shrink them once less
        than half is in use."""
        needed, target = self._slots_for(length)
        num_slots = self._num_slots
        if num_slots < needed:
            _, grown = self._slots_for(num_slots + num_slots // 8)
            self._resize(max(target, grown))
        elif 2 * target < num_slots:
            self._resize(target)

    def _store(
        self,
        rows: dict[str, Encoded],
        *,
        starts: tuple[int, ...],
        num_tokens: int,
        positions: mx.array,
    ) -> None:
        """Write every sequence's rows into its slots: in one slice when they all
        land in one run, otherwise in one scatter."""
        runs = []
        if len(set(starts)) == 1:
            runs = self._runs(start=starts[0], num_tokens=num_tokens)
        if len(runs) == 1:
            ((slot, _, _),) = runs
            # Slice assignment updates the stored arrays in place.
            for name, new_arrays in rows.items():
                for stored, new in zip(self._rows[name], new_arrays, strict=True):
                    stored[:, :, slot : slot + num_tokens] = new
            return

        slots = self._slot_of(positions)[:, None, :, None]

        def scattered(stored: mx.array, new: mx.array) -> mx.array:
            indices = mx.broadcast_to(slots, new.shape)
            return mx.put_along_axis(stored, indices, new, axis=_TOKEN_AXIS)

        self._rows = _map_row_pairs(scattered, self._rows, rows)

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
    def _num_slots(self) -> int:
        return _first_array(self._rows).shape[_TOKEN_AXIS]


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
        num_sinks: int = 0,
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

        self._tables: list["BlockTable"] = []
        self._free: list[int] = []

    def allocate_sequences(self, num_sequences: int) -> None:
        self._tables.extend(BlockTable() for _ in range(num_sequences))

    def keep_sequences(self, sequences: tuple[int, ...]) -> None:
        kept = set(sequences)
        for index, table in enumerate(self._tables):
            if index not in kept:
                self._free.extend(table.blocks)
        self._tables = [self._tables[index] for index in sequences]

        if 2 * len(self._free) > self._num_blocks:
            self._compact()

    def key_positions(
        self, *, starts: tuple[int, ...], num_tokens: int, positions: mx.array
    ) -> mx.array:
        del positions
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
        self._rows = _tied(self._rows, arrays)

    @property
    def state(self) -> tuple[mx.array, ...]:
        return _stored_arrays(self._rows)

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
        # Without sinks the live positions are one range; with none, the next
        # write's block is the first.
        first = (
            ranges[0][0] // self._block_size if ranges else length // self._block_size
        )
        last = math.ceil(length / self._block_size)
        table = BlockTable(self._allocate(last - first), first)
        self._tables[sequence] = table
        for (start, _), range_rows in zip(ranges, rows, strict=True):
            positions = mx.arange(start, start + _num_tokens(range_rows))[None]
            self._scatter((table,), positions=positions, rows=range_rows)

    def _write(
        self,
        rows: dict[str, Encoded],
        *,
        starts: tuple[int, ...],
        num_tokens: int,
        positions: mx.array,
    ) -> dict[str, Encoded]:
        for sequence, start in enumerate(starts):
            self._fit(sequence, start=start, end=start + num_tokens)
        self._scatter(self._tables, positions=positions, rows=rows)

        # Past its end a sequence reads its last position; the mask hides it.
        keys = self.key_positions(
            starts=starts, num_tokens=num_tokens, positions=positions
        )
        keys = mx.minimum(keys, positions[:, -1:])
        slots = self._slots(self._tables, keys)

        def gathered(pool: mx.array) -> mx.array:
            return _gathered(pool, slots=slots)

        return _map_rows(gathered, self._rows)

    def _aligned_key_range(
        self, *, starts: tuple[int, ...], num_tokens: int
    ) -> tuple[int, int] | None:
        lows, ends = self._key_bounds(starts=starts, num_tokens=num_tokens)
        if len(set(lows)) > 1 or len(set(ends)) > 1:
            return None
        return lows[0], ends[0]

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
        self._tables[sequence] = BlockTable(blocks + self._allocate(missing), first)

    def _scatter(
        self,
        tables: Sequence["BlockTable"],
        *,
        positions: mx.array,
        rows: dict[str, Encoded],
    ) -> None:
        """Write ``rows`` at ``positions`` [sequences, tokens] of ``tables``."""
        if _num_tokens(rows) == 0:
            return

        slots = self._slots(tables, positions)

        def scattered(pool: mx.array, new: mx.array) -> mx.array:
            return _scattered(pool, slots=slots, new=new)

        self._rows = _map_row_pairs(scattered, self._rows, rows)

    def _allocate(self, count: int) -> tuple[int, ...]:
        if count <= 0:
            return ()
        if len(self._free) < count:
            self._grow(count - len(self._free))

        blocks = tuple(self._free[-count:])
        del self._free[-count:]
        return blocks

    def _grow(self, missing: int) -> None:
        """Add ``missing`` blocks, or an eighth of the pool if that's more."""
        num_blocks = self._num_blocks
        added = max(missing, num_blocks // 8)
        padding = [(0, added * self._block_size), (0, 0), (0, 0)]

        self._rows = _map_rows(lambda pool: mx.pad(pool, padding), self._rows)
        self._free.extend(range(num_blocks, num_blocks + added))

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
            BlockTable(tuple(numbers[block] for block in table.blocks), table.first)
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

    def _slots(self, tables: Sequence["BlockTable"], positions: mx.array) -> mx.array:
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

    @property
    def _num_blocks(self) -> int:
        return _first_array(self._rows).shape[0] // self._block_size


class TransientTokenStorage(TokenStorage):
    """The rows of one forward from position 0, returned as given and not kept."""

    def __init__(
        self,
        *,
        rows: Mapping[str, ShapeDtype],
        window: int | None,
        encoding_policy: EncodingPolicy = EncodingPolicy(IdentityEncoding()),
    ):
        if encoding_policy.encoding != IdentityEncoding():
            raise ValueError(
                "A transient storage keeps rows as given; it can't follow "
                f"{encoding_policy}."
            )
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

    def read_sequence(
        self, sequence: int, *, length: int, longest: int
    ) -> StoredTokens:
        del sequence, length, longest
        raise ValueError("A transient storage keeps no rows to copy.")

    def check_sequence(self, contents: Any, *, length: int, longest: int) -> None:
        del contents, length, longest
        raise ValueError("A transient storage holds one forward; it takes no copies.")

    def key_positions(
        self, *, starts: tuple[int, ...], num_tokens: int, positions: mx.array
    ) -> mx.array:
        del num_tokens
        self._check_from_start(starts)
        return positions

    def read_rows(self, sequence: int, *, start: int, stop: int) -> dict[str, Encoded]:
        del sequence, start, stop
        raise ValueError("A transient storage keeps no rows to copy.")

    def depends_on(self, *arrays: mx.array) -> None:
        del arrays

    @property
    def state(self) -> tuple[mx.array, ...]:
        return ()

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
        self,
        rows: dict[str, Encoded],
        *,
        starts: tuple[int, ...],
        num_tokens: int,
        positions: mx.array,
    ) -> dict[str, Encoded]:
        del num_tokens, positions
        self._check_from_start(starts)
        return rows

    def _aligned_key_range(
        self, *, starts: tuple[int, ...], num_tokens: int
    ) -> tuple[int, int] | None:
        self._check_from_start(starts)
        return 0, num_tokens

    def _check_from_start(self, starts: tuple[int, ...]) -> None:
        if any(starts):
            raise ValueError(
                "A transient storage holds one forward from position 0, not "
                f"one from {starts}."
            )


class Ring:
    """Where a dense storage with a window keeps positions: the first
    ``num_sinks`` in slots of their own, then a ring of the last ``window`` plus
    ``max_rollback``. A longer forward grows the ring to hold the window before
    it and its own rows; decode shrinks it back."""

    def __init__(self, *, window: int, max_rollback: int, num_sinks: int):
        self._window = window
        self._max_rollback = max_rollback
        self._num_sinks = num_sinks
        self._size = window + max_rollback

    def capacity_for(self, num_tokens: int) -> int:
        """The slots of a forward of ``num_tokens``: the sinks and its ring."""
        return self._num_sinks + self._size_for(num_tokens)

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
        if start < sinks:
            runs.append((start, 0, min(end, sinks) - start))
        position = max(start, sinks)
        while position < end:
            slot = sinks + (position - sinks) % self._size
            stop = min(end, position + sinks + self._size - slot)
            runs.append((slot, position - start, stop - start))
            position = stop
        return runs

    def slot_positions(self, last: mx.array, *, num_tokens: int) -> mx.array:
        """Each slot's latest position up to ``last`` [sequences, 1], in the ring
        of a forward of ``num_tokens``: [sequences, slots]; negative where there
        is none."""
        size = self._size_for(num_tokens)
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
        size = self._size_for(num_tokens)
        if size == self._size:
            return None
        if max(starts) == 0:
            self._size = size
            return None

        # Positions a sequence doesn't hold read some slot; the mask hides them.
        held = self.slot_positions(positions[:, :1] - 1, num_tokens=num_tokens)
        sources = self.slot_of(mx.maximum(held, 0))
        self._size = size
        return sources

    def reset(self) -> None:
        self._size = self._window + self._max_rollback

    @property
    def capacity(self) -> int:
        """The slots it keeps now: the sinks and the ring."""
        return self._num_sinks + self._size

    def _size_for(self, num_tokens: int) -> int:
        """The ring a forward of ``num_tokens`` writes into: the window before
        its first query and its own rows, or the rollback room if larger. A
        shorter prefill keeps a larger ring."""
        if num_tokens - 1 <= self._max_rollback:
            return self._window + self._max_rollback
        return max(self._size, self._window + num_tokens - 1)


@dataclasses.dataclass(frozen=True)
class BlockTable:
    """A sequence's blocks: ``blocks[i]`` holds the positions from
    ``(first + i) * block_size``. A window drops the blocks before ``first``."""

    blocks: tuple[int, ...] = ()
    first: int = 0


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


def _stored_arrays(rows: dict[str, Encoded]) -> tuple[mx.array, ...]:
    return tuple(array for encoded in rows.values() for array in encoded)


def _tied(rows: dict[str, Encoded], arrays: Sequence[mx.array]) -> dict[str, Encoded]:
    """``rows`` with their first array depending on ``arrays``: evaluating the
    rows evaluates them all."""
    name, encoded = next(iter(rows.items()))
    tied = (mx.depends(encoded[0], list(arrays)), *encoded[1:])
    return {**rows, name: tied}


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


def _emptied(stored: mx.array) -> mx.array:
    """A new buffer like ``stored``, with no sequences and no slots."""
    _, num_heads, _, width = stored.shape
    return mx.zeros((0, num_heads, 0, width), stored.dtype)


def _resized(stored: mx.array, *, num_slots: int) -> mx.array:
    """``stored`` with ``num_slots`` slots per sequence, in a new buffer: the
    first slots it has, then zeros."""
    num_sequences, num_heads, num_stored, width = stored.shape
    if num_slots > num_stored:
        zeros = mx.zeros(
            (num_sequences, num_heads, num_slots - num_stored, width), stored.dtype
        )
        if num_stored == 0:
            return zeros
        return mx.concatenate([stored, zeros], axis=_TOKEN_AXIS)

    # A copy, not a view, which would keep the whole buffer.
    resized = mx.zeros((num_sequences, num_heads, num_slots, width), stored.dtype)
    resized[:] = stored[:, :, :num_slots]
    return resized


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
