# Copyright © 2026 Apple Inc.

import abc
import dataclasses
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten

__all__ = [
    "Mask",
    "ShapeDtype",
    "leaves",
    "check_array",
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


def leaves(tree: Any) -> tuple[mx.array, ...]:
    return tuple(leaf for _, leaf in tree_flatten(tree))


def check_array(
    array: mx.array, *, name: str, shape: tuple[int, ...], dtype: mx.Dtype
) -> None:
    if (tuple(array.shape), array.dtype) != (shape, dtype):
        raise ValueError(
            f"Expected {name} of shape {shape} and {dtype}, "
            f"not {tuple(array.shape)} and {array.dtype}."
        )


class LayerCacheHandle(abc.ABC):
    """A layer cache during one forward, as the model uses it."""

    @abc.abstractmethod
    def depends_on(self, *arrays: mx.array) -> None:
        """Evaluating the cache evaluates ``arrays`` too."""


class Storage(abc.ABC):
    """A layer's arrays for every sequence. A rollback only shortens the
    lengths: storage that must undo something does it at the next forward."""

    @abc.abstractmethod
    def allocate_sequences(self, num_sequences: int) -> None: ...

    @abc.abstractmethod
    def keep_sequences(self, sequences: tuple[int, ...]) -> None:
        """Keep ``sequences``, in that order."""

    @abc.abstractmethod
    def read_sequence(self, sequence: int, *, length: int) -> Any:
        """What the storage keeps of ``sequence``, which holds ``length`` tokens."""

    def read_positions(self, sequence: int, *, start: int, stop: int) -> Any | None:
        """Positions ``start`` to ``stop - 1`` of ``sequence``, if the storage keeps
        every position; None if it keeps only some of them, or a state."""
        del sequence, start, stop
        return None

    @abc.abstractmethod
    def write_sequence(self, sequence: int, *, contents: Any, length: int) -> None:
        """Make ``sequence`` hold ``contents``, as ``read_sequence`` gave them, or
        as pieces from ``read_positions`` that cover them."""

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
    """A layer's cache: its storages, and a handle per forward."""

    @property
    @abc.abstractmethod
    def storages(self) -> tuple[Storage, ...]: ...

    @abc.abstractmethod
    def handle(self, *, starts: tuple[int, ...], num_tokens: int) -> LayerCacheHandle:
        """The handle for a forward that adds ``num_tokens`` tokens to sequences
        of ``starts`` tokens."""

    @property
    def state(self) -> tuple[mx.array, ...]:
        return tuple(array for storage in self.storages for array in storage.state)

    @property
    def nbytes(self) -> int:
        return sum(storage.nbytes for storage in self.storages)
