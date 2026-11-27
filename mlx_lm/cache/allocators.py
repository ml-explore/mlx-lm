# Copyright © 2026 Apple Inc.

import abc
from typing import Mapping, Sequence

import mlx.core as mx

from mlx_lm.cache.kv.encodings import Encoding, FullPrecisionEncoding
from mlx_lm.cache.kv.storage import (
    DenseTokenStorage,
    PagedTokenStorage,
    TokenStorage,
    TransientTokenStorage,
)
from mlx_lm.cache.state_cache import StateStorage

__all__ = ["Allocator", "DenseAllocator", "PagedAllocator", "TransientAllocator"]


class Allocator(abc.ABC):
    """The caller's choices for a model cache's storages: where they live, how
    much rollback room they keep, and how keys and values are encoded. A
    layer's cache kind calls it to make its storages."""

    def __init__(self, *, max_rollback: int = 0, encoding: Encoding | None = None):
        super().__init__()
        if max_rollback < 0:
            raise ValueError(f"max_rollback can't be negative, but is {max_rollback}.")
        self._max_rollback = max_rollback
        self._encoding = encoding

    @property
    def max_rollback(self) -> int:
        """How many tokens below the longest a sequence has been every layer can
        roll back, at least."""
        return self._max_rollback

    @property
    def encoding(self) -> Encoding | None:
        """The encoding the caller asked for the keys and values that attention
        reads; None for full precision."""
        return self._encoding

    @abc.abstractmethod
    def token_storage(
        self,
        *,
        shapes: Mapping[str, tuple[int, int]],
        dtypes: Mapping[str, mx.Dtype],
        window: int | None = None,
        encoding: Encoding | None = None,
    ) -> TokenStorage:
        """Rows of ``shapes`` [heads, width] per token, in ``encoding`` (full
        precision when None)."""

    def state_storage(
        self,
        *,
        shapes: Sequence[tuple[int, ...]],
        dtypes: Sequence[mx.Dtype],
    ) -> StateStorage:
        return StateStorage(shapes=shapes, dtypes=dtypes)


class DenseAllocator(Allocator):
    """One buffer per array, with a row per sequence: what suits a single
    sequence best."""

    def token_storage(
        self,
        *,
        shapes: Mapping[str, tuple[int, int]],
        dtypes: Mapping[str, mx.Dtype],
        window: int | None = None,
        encoding: Encoding | None = None,
    ) -> TokenStorage:
        if encoding is None:
            encoding = FullPrecisionEncoding()
        return DenseTokenStorage(
            shapes=shapes,
            dtypes=dtypes,
            window=window,
            max_rollback=self._max_rollback,
            encoding=encoding,
        )


class PagedAllocator(Allocator):
    """Blocks of ``block_size`` tokens from a pool per array, so that each
    sequence holds only the blocks it needs."""

    def __init__(
        self,
        *,
        block_size: int,
        max_rollback: int = 0,
        encoding: Encoding | None = None,
    ):
        super().__init__(max_rollback=max_rollback, encoding=encoding)
        if block_size < 1:
            raise ValueError(f"A block holds at least 1 position, not {block_size}.")
        self._block_size = block_size

    def token_storage(
        self,
        *,
        shapes: Mapping[str, tuple[int, int]],
        dtypes: Mapping[str, mx.Dtype],
        window: int | None = None,
        encoding: Encoding | None = None,
    ) -> TokenStorage:
        if encoding is None:
            encoding = FullPrecisionEncoding()
        return PagedTokenStorage(
            shapes=shapes,
            dtypes=dtypes,
            window=window,
            max_rollback=self._max_rollback,
            encoding=encoding,
            block_size=self._block_size,
        )


class TransientAllocator(Allocator):
    """Storage for one forward from position 0 that keeps nothing: what a model
    runs on without a cache."""

    def __init__(self):
        super().__init__()

    def token_storage(
        self,
        *,
        shapes: Mapping[str, tuple[int, int]],
        dtypes: Mapping[str, mx.Dtype],
        window: int | None = None,
        encoding: Encoding | None = None,
    ) -> TokenStorage:
        if encoding is not None and not isinstance(encoding, FullPrecisionEncoding):
            raise ValueError(
                f"A transient storage keeps rows as given, not in {encoding}."
            )
        return TransientTokenStorage(
            shapes=shapes,
            dtypes=dtypes,
            window=window,
            encoding=FullPrecisionEncoding(),
        )
