# Copyright © 2026 Apple Inc.

import array
import collections
import dataclasses
import hashlib
from typing import Any, Sequence

import mlx.core as mx

from mlx_lm.cache.kv.storage import StoredTokens
from mlx_lm.cache.model_cache import ModelCache

__all__ = ["PrefixCache"]

# What a block or a snapshot keeps of each storage of a cache.
_Contents = tuple[Any, ...]


def _chained_key(parent: bytes, tokens: Sequence[int]) -> bytes:
    """The key of ``tokens`` after the prefix that ``parent`` names."""
    # Token ids as int64: media ids are negative.
    data = parent + array.array("q", tokens).tobytes()
    return hashlib.blake2b(data, digest_size=16).digest()


def _block_keys(tokens: Sequence[int], *, block_size: int) -> list[bytes]:
    """The keys of the full blocks of ``tokens``, each chained on the last."""
    keys = []
    parent = b""
    for start in range(0, len(tokens) - block_size + 1, block_size):
        parent = _chained_key(parent, tokens[start : start + block_size])
        keys.append(parent)
    return keys


def _snapshot_key(
    tokens: Sequence[int], *, block_keys: Sequence[bytes], block_size: int
) -> bytes:
    """The key of a snapshot of ``tokens``, chained on its last full block."""
    num_blocks = len(tokens) // block_size
    parent = block_keys[num_blocks - 1] if num_blocks else b""
    return _chained_key(parent, tokens[num_blocks * block_size :])


def _concatenated(pieces: Sequence[StoredTokens]) -> StoredTokens:
    """Pieces of one storage's positions, in order, as one; empty ones left out."""
    ranges, rows, encodings = [], [], []
    for piece in pieces:
        for span, span_rows, encoding in zip(
            piece.ranges, piece.rows, piece.encodings, strict=True
        ):
            start, stop = span
            if start < stop:
                ranges.append(span)
                rows.append(span_rows)
                encodings.append(encoding)
    return StoredTokens(
        ranges=tuple(ranges), rows=tuple(rows), encodings=tuple(encodings)
    )


def _arrays(value: Any) -> list[mx.array]:
    """The arrays in what storages read: dataclasses, dicts and tuples of them."""
    if isinstance(value, mx.array):
        return [value]
    if dataclasses.is_dataclass(value):
        value = [getattr(value, field.name) for field in dataclasses.fields(value)]
    elif isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        return [array for part in value for array in _arrays(part)]
    return []


@dataclasses.dataclass(frozen=True)
class _Snapshot:
    """Where a kept snapshot ends, and how many blocks before it a restore
    needs: none when no storage keeps every position."""

    length: int
    num_blocks: int


class _LeastRecentlyUsed:
    """Values and their sizes by key, dropped least recently used first once
    their sizes pass a budget."""

    def __init__(self, *, max_bytes: int):
        self._max_bytes = max_bytes
        self._values: collections.OrderedDict[bytes, Any] = collections.OrderedDict()
        self._sizes: dict[bytes, int] = {}
        self._nbytes = 0

    def __contains__(self, key: bytes) -> bool:
        return key in self._values

    def __getitem__(self, key: bytes) -> Any:
        return self._values[key]

    def add(self, key: bytes, value: Any, *, nbytes: int) -> None:
        self._values[key] = value
        self._sizes[key] = nbytes
        self._nbytes += nbytes

    def use(self, keys: Sequence[bytes]) -> None:
        """Mark those of ``keys`` that are kept used, the last of them most
        recently."""
        for key in keys:
            if key in self._values:
                self._values.move_to_end(key)

    def evict(self) -> list[bytes]:
        """Drop the least recently used values until the budget holds; return
        their keys."""
        evicted = []
        while self._nbytes > self._max_bytes:
            key, _ = self._values.popitem(last=False)
            self._nbytes -= self._sizes.pop(key)
            evicted.append(key)
        return evicted

    @property
    def nbytes(self) -> int:
        return self._nbytes


class PrefixCache:
    """Kept prefixes of sequences' caches, found by their tokens. A block holds
    the positions of the storages that keep every position, shared by every
    prompt that starts with it; a snapshot holds the rest at a sequence's end.
    One byte budget: the least recently used go first. Every decision uses
    sizes the ranks of ``group`` agree on, so that they keep the same."""

    def __init__(
        self,
        *,
        max_bytes: int,
        block_size: int = 256,
        group: mx.distributed.Group | None = None,
    ):
        if max_bytes < 0:
            raise ValueError(f"max_bytes can't be negative, but is {max_bytes}.")
        if block_size < 1:
            raise ValueError(f"A block holds at least 1 token, not {block_size}.")
        self._block_size = block_size
        self._group = group
        self._entries = _LeastRecentlyUsed(max_bytes=max_bytes)
        self._snapshots: dict[bytes, _Snapshot] = {}

    def restore(self, tokens: Sequence[int], *, cache: ModelCache) -> tuple[int, int]:
        """Add a sequence holding the longest kept prefix of ``tokens`` to
        ``cache``; return its index and the prefix's length, 0 for an empty
        sequence. The prefix can be all of ``tokens``: leave out a prompt's last
        token to have one to forward."""
        block_keys = _block_keys(tokens, block_size=self._block_size)
        blocks = self._kept_blocks(block_keys)
        snapshot, length = self._longest_snapshot(
            tokens, block_keys=block_keys, num_kept=len(blocks)
        )
        # Blocks alone resume a prefix when they keep every storage.
        resumable = bool(blocks) and all(
            part is not None for part in self._entries[blocks[-1]]
        )
        if resumable and len(blocks) * self._block_size > length:
            snapshot, length = None, len(blocks) * self._block_size
        if length == 0:
            return cache.allocate_sequence(), 0

        blocks = blocks[: length // self._block_size]
        contents = self._contents(cache, blocks=blocks, snapshot=snapshot)
        sequence = cache.add_sequence(contents, length=length)
        self._use(blocks, snapshot=snapshot)
        return sequence, length

    def keep_blocks(
        self, tokens: Sequence[int], *, cache: ModelCache, sequence: int
    ) -> None:
        """Keep the full blocks of ``tokens`` that ``sequence`` holds and that
        aren't kept yet."""
        if cache.lengths[sequence] < len(tokens):
            raise ValueError(
                f"Sequence {sequence} holds {cache.lengths[sequence]} tokens, not "
                f"{len(tokens)}."
            )
        block_keys = _block_keys(tokens, block_size=self._block_size)
        self._add_blocks(block_keys, cache=cache, sequence=sequence)
        self._use(block_keys, snapshot=None)
        self._evict()

    def keep_snapshot(
        self, tokens: Sequence[int], *, cache: ModelCache, sequence: int
    ) -> None:
        """Keep, at the end of ``tokens``, what blocks can't hold, and the blocks
        before it; ``sequence`` holds exactly ``tokens``."""
        length = len(tokens)
        if cache.lengths[sequence] != length:
            raise ValueError(
                f"A snapshot keeps a sequence's end: sequence {sequence} holds "
                f"{cache.lengths[sequence]} tokens, not {length}."
            )
        block_keys = _block_keys(tokens, block_size=self._block_size)
        self._add_blocks(block_keys, cache=cache, sequence=sequence)
        key = _snapshot_key(tokens, block_keys=block_keys, block_size=self._block_size)
        if key not in self._entries:
            # A storage keeps every position when its blocks are kept: a restore
            # then needs them.
            kept_blocks = any(block in self._entries for block in block_keys)
            num_blocks = len(block_keys) if kept_blocks else 0
            self._add_snapshot(
                key,
                _Snapshot(length=length, num_blocks=num_blocks),
                cache=cache,
                sequence=sequence,
            )
        # Evicting only now leaves every key this keeps to mark used.
        self._use(block_keys, snapshot=key)
        self._evict()

    @property
    def nbytes(self) -> int:
        return self._entries.nbytes

    def _kept_blocks(self, block_keys: Sequence[bytes]) -> list[bytes]:
        """The leading keys of ``block_keys`` that are kept."""
        kept = []
        for key in block_keys:
            if key not in self._entries:
                break
            kept.append(key)
        return kept

    def _longest_snapshot(
        self, tokens: Sequence[int], *, block_keys: Sequence[bytes], num_kept: int
    ) -> tuple[bytes | None, int]:
        """The longest kept snapshot of a prefix of ``tokens`` that needs at most
        the first ``num_kept`` blocks of ``block_keys``, the keys of the full
        blocks of ``tokens``; and its length. None and 0 if there is none."""
        lengths = {snapshot.length for snapshot in self._snapshots.values()}
        for length in sorted(lengths, reverse=True):
            if length > len(tokens):
                continue
            key = _snapshot_key(
                tokens[:length], block_keys=block_keys, block_size=self._block_size
            )
            snapshot = self._snapshots.get(key)
            if snapshot is not None and snapshot.num_blocks <= num_kept:
                return key, length
        return None, 0

    def _contents(
        self, cache: ModelCache, *, blocks: Sequence[bytes], snapshot: bytes | None
    ) -> list[Any]:
        """What a restore from ``blocks`` and ``snapshot`` writes to each storage
        of ``cache``."""
        contents = []
        for index in range(len(cache.storages)):
            parts = [self._entries[block][index] for block in blocks]
            if snapshot is not None:
                parts.append(self._entries[snapshot][index])
            # The snapshot's part alone: there are no blocks, or they keep
            # nothing of this storage.
            if len(parts) == 1 or parts[0] is None:
                contents.append(parts[-1])
            else:
                contents.append(_concatenated(parts))
        return contents

    def _add_blocks(
        self, block_keys: Sequence[bytes], *, cache: ModelCache, sequence: int
    ) -> None:
        """Keep the blocks of ``block_keys`` of ``sequence`` that aren't kept
        yet: what the storages that keep every position hold of them."""
        new = {}
        for index, key in enumerate(block_keys):
            if key not in self._entries:
                start = index * self._block_size
                stop = start + self._block_size
                new[key] = tuple(
                    storage.read_positions(sequence, start=start, stop=stop)
                    for storage in cache.storages
                )
        self._add(new)

    def _add_snapshot(
        self, key: bytes, snapshot: _Snapshot, *, cache: ModelCache, sequence: int
    ) -> None:
        """Keep ``snapshot`` of ``sequence``: its positions after its full blocks
        in the storages that keep every position, and all the others keep."""
        length = snapshot.length
        start = length // self._block_size * self._block_size
        contents = []
        for storage in cache.storages:
            part = storage.read_positions(sequence, start=start, stop=length)
            if part is None:
                part = storage.read_sequence(sequence, length=length)
            contents.append(part)
        self._add({key: tuple(contents)})
        # A snapshot of no bytes isn't kept.
        if key in self._entries:
            self._snapshots[key] = snapshot

    def _add(self, new: dict[bytes, _Contents]) -> None:
        """Keep ``new`` entries, at sizes every rank agrees on; those of no bytes
        hold nothing a restore needs."""
        if not new:
            return
        sizes = self._agreed_sizes(
            [sum(array.nbytes for array in _arrays(entry)) for entry in new.values()]
        )
        kept = []
        for (key, entry), size in zip(new.items(), sizes, strict=True):
            if size > 0:
                self._entries.add(key, entry, nbytes=size)
                kept.append(entry)
        # Copies: once evaluated, they don't hold the caches they came from.
        mx.async_eval(_arrays(kept))

    def _agreed_sizes(self, sizes: list[int]) -> list[int]:
        """The largest of each size over the group: a pipeline rank holds only
        its own layers, and every rank must evict the same."""
        if self._group is None:
            return sizes
        agreed = mx.distributed.all_max(
            mx.array(sizes, dtype=mx.int64), group=self._group
        )
        return agreed.tolist()

    def _use(self, blocks: Sequence[bytes], *, snapshot: bytes | None) -> None:
        """Mark a snapshot and its blocks used: the snapshot first, then the
        blocks from the last, so that a prefix is evicted after what extends it."""
        if snapshot is not None:
            self._entries.use([snapshot])
        self._entries.use(list(reversed(blocks)))

    def _evict(self) -> None:
        for key in self._entries.evict():
            self._snapshots.pop(key, None)
