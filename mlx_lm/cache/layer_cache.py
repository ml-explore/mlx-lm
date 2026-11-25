# Copyright © 2026 Apple Inc.

import abc
import dataclasses
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten

__all__ = [
    "Mask",
    "leaves",
    "check_array",
    "TokenSpan",
    "LayerCacheHandle",
    "LayerCache",
]

Mask = mx.array | str | None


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


@dataclasses.dataclass(frozen=True)
class TokenSpan:
    """New tokens for every sequence."""

    starts: tuple[int, ...]
    num_tokens: int
    offset: mx.array


class LayerCacheHandle(abc.ABC):
    """A layer cache during one forward, as the model uses it."""

    @abc.abstractmethod
    def make_mask(self, num_queries: int, **kwargs: Any) -> Mask: ...


class LayerCache(abc.ABC):
    """One layer's storage. A rollback only shortens the lengths, so a layer
    that must undo something does it in the next ``begin``."""

    @abc.abstractmethod
    def add_sequence(self, sequence: int) -> None: ...

    @abc.abstractmethod
    def copy_sequence(
        self, sequence: int, *, source: "LayerCache", source_sequence: int, length: int
    ) -> None:
        """Copy ``source``'s ``source_sequence``, which holds ``length`` tokens,
        into ``sequence``."""

    @abc.abstractmethod
    def begin(self, span: TokenSpan) -> LayerCacheHandle:
        """Return the handle the model uses during the forward."""

    @abc.abstractmethod
    def can_rollback(
        self,
        *,
        lengths: tuple[int, ...],
        new_lengths: tuple[int, ...],
        longest: tuple[int, ...],
    ) -> bool:
        """Whether every sequence can go back to ``new_lengths``."""

    @abc.abstractmethod
    def keep_sequences(self, sequences: tuple[int, ...]) -> None:
        """Keep ``sequences``, in that order."""

    @property
    @abc.abstractmethod
    def state(self) -> tuple[mx.array, ...]:
        """The arrays the cache holds, to evaluate or measure."""

    @property
    def nbytes(self) -> int:
        return sum(array.nbytes for array in self.state)
