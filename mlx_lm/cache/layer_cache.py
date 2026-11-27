# Copyright © 2026 Apple Inc.

import abc
import dataclasses
import functools
from typing import Any, Hashable

import mlx.core as mx
from mlx.utils import tree_flatten

__all__ = [
    "Mask",
    "leaves",
    "check_array",
    "TokenSpan",
    "LayerCacheHandle",
    "Storage",
    "LayerCache",
]

# A mask array, or "causal".
Mask = mx.array | str


def leaves(tree: Any) -> tuple[mx.array, ...]:
    """The arrays of an array, or of a tuple of them."""
    return tuple(leaf for _, leaf in tree_flatten(tree))


def check_array(
    name: str, array: mx.array, *, shape: tuple[int, ...], dtype: mx.Dtype
) -> None:
    if (tuple(array.shape), array.dtype) != (shape, dtype):
        raise ValueError(
            f"Expected {name} of shape {shape} and {dtype}, "
            f"not {tuple(array.shape)} and {array.dtype}."
        )


@dataclasses.dataclass(frozen=True, eq=False)
class TokenSpan:
    """New tokens for every sequence, and what the forward's layers work out
    for them once."""

    starts: tuple[int, ...]
    num_tokens: int

    # Made by the first storage of each layout that needs them, and shared by
    # the storages of that layout.
    key_positions: dict[Hashable, mx.array] = dataclasses.field(
        default_factory=dict, init=False, repr=False
    )
    masks: dict[tuple[Hashable, bool], Mask | None] = dataclasses.field(
        default_factory=dict, init=False, repr=False
    )

    @property
    def num_sequences(self) -> int:
        return len(self.starts)

    @functools.cached_property
    def offset(self) -> mx.array:
        """``starts`` as an array, as models use it."""
        return mx.array(self.starts)

    @functools.cached_property
    def query_positions(self) -> mx.array:
        """The position of each new token, [sequences, tokens]."""
        return self.offset[:, None] + mx.arange(self.num_tokens)


class LayerCacheHandle(abc.ABC):
    """A layer cache during one forward, as the model uses it."""

    @abc.abstractmethod
    def make_mask(
        self,
        num_queries: int,
        *,
        return_array: bool = False,
        window_size: int | None = None,
    ) -> Mask | None: ...

    @abc.abstractmethod
    def depends_on(self, array: mx.array) -> None:
        """Evaluating the cache evaluates ``array`` too."""


class Storage(abc.ABC):
    """A layer's arrays for every sequence: what ``ModelCache`` allocates,
    copies, keeps and rolls back. A rollback only shortens the lengths, so
    storage that must undo something does it at the next forward."""

    @abc.abstractmethod
    def allocate_sequences(self, num_sequences: int) -> None:
        """Allocate ``num_sequences`` sequences after the others."""

    @abc.abstractmethod
    def copy_sequences(
        self,
        *,
        source: "Storage",
        sequences: tuple[int, ...],
        lengths: tuple[int, ...],
    ) -> None:
        """Copy ``source``'s ``sequences``, which hold ``lengths`` tokens, into
        the last ``len(sequences)`` sequences, in order."""

    @abc.abstractmethod
    def keep_sequences(self, sequences: tuple[int, ...]) -> None:
        """Keep ``sequences``, in that order."""

    @property
    @abc.abstractmethod
    def max_rollback(self) -> int | None:
        """How far below the longest it has been a sequence can roll back; None
        for no limit."""

    @property
    @abc.abstractmethod
    def state(self) -> tuple[mx.array, ...]:
        """The arrays held, to evaluate or measure."""

    @property
    def nbytes(self) -> int:
        return sum(array.nbytes for array in self.state)


class LayerCache(abc.ABC):
    """A layer's cache: its storages, and the handle its layer uses during a
    forward."""

    @property
    @abc.abstractmethod
    def storages(self) -> tuple[Storage, ...]: ...

    @abc.abstractmethod
    def handle(self, span: TokenSpan) -> LayerCacheHandle:
        """Return the handle the model uses during the forward."""

    @property
    def state(self) -> tuple[mx.array, ...]:
        return tuple(array for storage in self.storages for array in storage.state)

    @property
    def nbytes(self) -> int:
        return sum(storage.nbytes for storage in self.storages)
