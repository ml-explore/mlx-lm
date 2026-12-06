# Copyright © 2026 Apple Inc.

import abc
import dataclasses
from typing import Any

import mlx.core as mx

__all__ = [
    "Mask",
    "ShapeDtype",
    "check_array",
    "append_zeros",
    "LayerCacheHandle",
    "Storage",
    "LayerCache",
]

# A mask array, or "causal".
Mask = mx.array | str


@dataclasses.dataclass(frozen=True)
class ShapeDtype:
    """An array's shape and dtype, without its sequence and token axes."""

    shape: tuple[int, ...]
    dtype: mx.Dtype = dataclasses.field(kw_only=True)


def check_array(
    array: mx.array, *, name: str, shape: tuple[int, ...], dtype: mx.Dtype
) -> None:
    if (array.shape, array.dtype) != (shape, dtype):
        raise ValueError(
            f"Expected {name} of shape {shape} and {dtype}, "
            f"not {tuple(array.shape)} and {array.dtype}."
        )


def append_zeros(array: mx.array, count: int, *, axis: int) -> mx.array:
    """``array`` with ``count`` zeros after it along ``axis``, in a new buffer."""
    shape = list(array.shape)
    shape[axis] = count
    zeros = mx.zeros(shape, array.dtype)
    if array.shape[axis] == 0:
        return zeros
    return mx.concatenate([array, zeros], axis=axis)


class LayerCacheHandle(abc.ABC):
    """A layer cache during one forward, as the model uses it."""

    @abc.abstractmethod
    def depends_on(self, *arrays: mx.array) -> None:
        """Evaluating the cache evaluates ``arrays`` too. Call after the
        forward's writes."""


class Storage(abc.ABC):
    """A layer's arrays for every sequence. A rollback only shortens the
    lengths: storage that must undo something does it at the next forward."""

    @abc.abstractmethod
    def allocate_sequences(self, num_sequences: int) -> None: ...

    @abc.abstractmethod
    def keep_sequences(self, sequences: tuple[int, ...]) -> None:
        """Keep ``sequences``, distinct, in that order."""

    @abc.abstractmethod
    def read_sequence(self, sequence: int, *, length: int, longest: int) -> Any:
        """What the storage keeps of ``sequence``, which holds ``length`` tokens
        and has held ``longest``: copies, not views of the storage's buffers, so a
        kept sequence doesn't hold the whole batch."""

    @abc.abstractmethod
    def check_sequence(self, contents: Any, *, length: int, longest: int) -> None:
        """Raise unless ``write_sequence`` takes ``contents``."""

    @abc.abstractmethod
    def write_sequence(
        self, sequence: int, *, contents: Any, length: int, longest: int
    ) -> None:
        """Make ``sequence`` hold ``contents``, as ``read_sequence`` gave them."""

    @abc.abstractmethod
    def depends_on(self, *arrays: mx.array) -> None:
        """Evaluating the storage evaluates ``arrays`` too. Need not survive
        later writes."""

    def reserve(self, length: int) -> None:
        """Make room for sequences of ``length`` tokens, if the storage grows with
        them, so that the writes up to there don't."""
        del length

    @property
    @abc.abstractmethod
    def max_rollback(self) -> int | None:
        """How far below its longest a sequence can roll back; None for no limit."""

    @property
    @abc.abstractmethod
    def state(self) -> tuple[mx.array, ...]: ...

    @property
    def nbytes(self) -> int:
        return sum(array.nbytes for array in self.state)


class LayerCache(abc.ABC):
    """A layer's cache: its storage, and a handle per forward."""

    @abc.abstractmethod
    def handle(
        self,
        *,
        starts: tuple[int, ...],
        num_tokens: int,
        offset: mx.array,
        positions: mx.array,
    ) -> LayerCacheHandle:
        """The handle for a forward that adds ``num_tokens`` tokens to sequences
        of ``starts`` tokens. ``offset`` is ``starts`` as an array and
        ``positions`` the new tokens' positions, [sequences, tokens]: made once
        for all the forward's handles."""

    @property
    @abc.abstractmethod
    def storage(self) -> Storage: ...

    @property
    def state(self) -> tuple[mx.array, ...]:
        return self.storage.state

    @property
    def nbytes(self) -> int:
        return self.storage.nbytes
