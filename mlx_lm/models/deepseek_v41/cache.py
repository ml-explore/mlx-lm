# Copyright © 2026 Apple Inc.

import dataclasses
from typing import Any

import mlx.core as mx

from mlx_lm.cache import LayerCache, LayerCacheHandle, Storage

__all__ = [
    "CompressedCache",
    "CompressedCacheHandle",
    "CompressedSequence",
    "CompressedStorage",
    "append",
]


def append(cached: mx.array | None, new: mx.array) -> mx.array:
    """``new`` after ``cached``, along the token axis."""
    if cached is None:
        return new
    return mx.concatenate([cached, new], axis=1)


@dataclasses.dataclass(kw_only=True)
class CompressedSequence:
    """What a compressed storage keeps of its sequence: the positions it has
    seen, the sliding window, the closed groups' compressed KV and index keys,
    and the rows of the group still open."""

    offset: int = 0
    window: mx.array | None = None
    compress_kv: mx.array | None = None
    index_k: mx.array | None = None
    pending_kv: mx.array | None = None
    pending_gate: mx.array | None = None


class CompressedStorage(Storage):
    """One sequence's arrays for one layer, with a window of ``window_size``
    rows, until a storage kind for compressed groups exists. It can't roll
    back: evicted window rows and closed groups are gone."""

    def __init__(self, *, window_size: int):
        super().__init__()
        if window_size < 1:
            raise ValueError(f"A window holds at least 1 position, not {window_size}.")
        self._window_size = window_size
        self._sequence: CompressedSequence | None = None

    def allocate_sequences(self, num_sequences: int) -> None:
        if num_sequences == 0:
            return
        if self._sequence is not None or num_sequences > 1:
            raise ValueError("DeepSeek-V4.1's cache holds one sequence.")
        self._sequence = CompressedSequence()

    def keep_sequences(self, sequences: tuple[int, ...]) -> None:
        if not sequences:
            self._sequence = None

    def read_sequence(
        self, sequence: int, *, length: int, longest: int
    ) -> CompressedSequence:
        del sequence, length, longest
        # A copy: the handles change the stored one in place.
        return dataclasses.replace(self.sequence)

    def check_sequence(self, contents: Any, *, length: int, longest: int) -> None:
        del longest
        if not isinstance(contents, CompressedSequence):
            raise ValueError(
                "A compressed storage takes a CompressedSequence, not "
                f"{type(contents).__name__}."
            )
        if contents.offset != length:
            raise ValueError(
                f"The sequence has seen {contents.offset} positions, not {length}."
            )

    def write_sequence(
        self,
        sequence: int,
        *,
        contents: CompressedSequence,
        length: int,
        longest: int,
    ) -> None:
        del sequence
        self.check_sequence(contents, length=length, longest=longest)
        self._sequence = dataclasses.replace(contents)

    def depends_on(self, *arrays: mx.array) -> None:
        sequence = self.sequence
        if sequence.window is None:
            raise ValueError(
                "Before a forward, the cache holds no window to tie the arrays to."
            )
        sequence.window = mx.depends(sequence.window, list(arrays))

    @property
    def sequence(self) -> CompressedSequence:
        """The sequence's arrays, which a forward's handle reads and replaces."""
        if self._sequence is None:
            raise ValueError("The cache holds no sequence.")
        return self._sequence

    @property
    def window_size(self) -> int:
        return self._window_size

    @property
    def max_rollback(self) -> int:
        return 0

    @property
    def state(self) -> tuple[mx.array, ...]:
        if self._sequence is None:
            return ()

        sequence = self._sequence
        arrays = (
            sequence.window,
            sequence.compress_kv,
            sequence.index_k,
            sequence.pending_kv,
            sequence.pending_gate,
        )
        return tuple(array for array in arrays if array is not None)


class CompressedCacheHandle(LayerCacheHandle):
    """A forward's view of a compressed storage: the window the queries attend
    to, and the groups the compressor pools."""

    def __init__(self, storage: CompressedStorage):
        super().__init__()
        self._storage = storage

    def update_window(self, kv: mx.array) -> mx.array:
        """The window the queries attend to: the kept rows, then ``kv``. Keeps
        the last ``window_size`` rows."""
        sequence = self._storage.sequence
        window = append(sequence.window, kv)
        sequence.window = mx.contiguous(window[:, -self._storage.window_size :])
        sequence.offset += kv.shape[1]
        return window

    def keep_open_group(self, kv: mx.array, gate: mx.array) -> None:
        """Make ``kv`` and ``gate`` the rows of the group still open."""
        sequence = self._storage.sequence
        sequence.pending_kv = kv
        sequence.pending_gate = gate

    def add_compress_kv(self, rows: mx.array) -> None:
        """Add the compressed KV of groups that closed."""
        sequence = self._storage.sequence
        sequence.compress_kv = append(sequence.compress_kv, rows)

    def add_index_k(self, rows: mx.array) -> None:
        """Add the index keys of groups that closed."""
        sequence = self._storage.sequence
        sequence.index_k = append(sequence.index_k, rows)

    def depends_on(self, *arrays: mx.array) -> None:
        self._storage.depends_on(*arrays)

    # For the legacy caches' callers.
    def is_trimmable(self) -> bool:
        return False

    def empty(self) -> bool:
        return self.offset == 0

    @property
    def offset(self) -> int:
        """The positions the window has seen."""
        return self._storage.sequence.offset

    @property
    def window(self) -> mx.array | None:
        return self._storage.sequence.window

    @property
    def open_group(self) -> tuple[mx.array | None, mx.array | None]:
        """The KV and gate rows of the group still open."""
        sequence = self._storage.sequence
        return sequence.pending_kv, sequence.pending_gate

    @property
    def compress_kv(self) -> mx.array | None:
        return self._storage.sequence.compress_kv

    @property
    def index_k(self) -> mx.array | None:
        return self._storage.sequence.index_k

    # For the legacy caches' callers too.
    @property
    def state(self) -> tuple[mx.array, ...]:
        return self._storage.state

    @property
    def nbytes(self) -> int:
        return self._storage.nbytes


class CompressedCache(LayerCache):
    """A layer's compressed storage, with a window of ``window_size`` rows."""

    def __init__(self, *, window_size: int):
        super().__init__()
        self._storage = CompressedStorage(window_size=window_size)

    def handle(
        self,
        *,
        starts: tuple[int, ...],
        num_tokens: int,
        offset: mx.array,
        positions: mx.array,
    ) -> CompressedCacheHandle:
        # The storage counts its sequence's positions itself.
        del starts, num_tokens, offset, positions
        return CompressedCacheHandle(self._storage)

    @property
    def storage(self) -> CompressedStorage:
        return self._storage
