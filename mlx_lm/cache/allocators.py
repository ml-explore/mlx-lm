# Copyright © 2026 Apple Inc.

import abc
import dataclasses
from typing import Mapping, Sequence

import mlx.core as mx

from mlx_lm.cache.kv.encoding_policies import EncodingPolicy, StaticEncodingPolicy
from mlx_lm.cache.kv.encodings import IdentityEncoding
from mlx_lm.cache.kv.storage import (
    DenseTokenStorage,
    PagedTokenStorage,
    TokenStorage,
    TransientTokenStorage,
)
from mlx_lm.cache.state_cache import StateStorage

__all__ = ["Allocator", "DenseAllocator", "PagedAllocator", "TransientAllocator"]


@dataclasses.dataclass(frozen=True, kw_only=True)
class Allocator(abc.ABC):
    """The caller's choices for a model cache's storages: where they live, how
    much rollback room they keep, the most positions a layer keeps, and how keys
    and values are encoded. A layer's cache kind calls it to make its storages.

    ``max_rollback`` is how many tokens below the longest a sequence has been
    every layer can roll back, at least. With ``max_kv_size``, a layer whose
    window is missing or larger keeps its first ``num_sinks`` positions and the
    last ``max_kv_size - num_sinks``. ``encoding_policy`` moves the keys and
    values attention reads from one encoding to the next."""

    max_rollback: int = 0
    max_kv_size: int | None = None
    num_sinks: int = 4
    encoding_policy: EncodingPolicy = StaticEncodingPolicy(encoding=IdentityEncoding())

    def __post_init__(self) -> None:
        if self.max_rollback < 0:
            raise ValueError(
                f"max_rollback can't be negative, but is {self.max_rollback}."
            )
        if self.num_sinks < 0:
            raise ValueError(f"num_sinks can't be negative, but is {self.num_sinks}.")
        if self.max_kv_size is not None and self.num_sinks >= self.max_kv_size:
            raise ValueError(
                f"A layer capped at {self.max_kv_size} positions keeps fewer "
                f"sinks than that, not {self.num_sinks}."
            )

    def token_storage(
        self,
        *,
        shapes: Mapping[str, tuple[int, int]],
        dtypes: Mapping[str, mx.Dtype],
        window: int | None = None,
        encoding_policy: EncodingPolicy,
    ) -> TokenStorage:
        """Rows of ``shapes`` [heads, width] per token for a layer with
        ``window``, encoded as ``encoding_policy`` says: the allocator's for
        the keys and values attention reads, the identity for others. Where
        ``max_kv_size`` is smaller, the storage keeps the cap's window and
        sinks instead."""
        num_sinks = 0
        cap = self.max_kv_size
        if cap is not None and (window is None or window > cap):
            window = cap - self.num_sinks
            num_sinks = self.num_sinks
        return self._token_storage(
            shapes=shapes,
            dtypes=dtypes,
            window=window,
            num_sinks=num_sinks,
            encoding_policy=encoding_policy,
        )

    def state_storage(
        self,
        *,
        shapes: Sequence[tuple[int, ...]],
        dtypes: Sequence[mx.Dtype],
    ) -> StateStorage:
        return StateStorage(shapes=shapes, dtypes=dtypes)

    @abc.abstractmethod
    def _token_storage(
        self,
        *,
        shapes: Mapping[str, tuple[int, int]],
        dtypes: Mapping[str, mx.Dtype],
        window: int | None,
        num_sinks: int,
        encoding_policy: EncodingPolicy,
    ) -> TokenStorage:
        """A token storage keeping ``window`` and ``num_sinks``, the cap
        applied."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class DenseAllocator(Allocator):
    """One buffer per array, with a row per sequence: what suits a single
    sequence best."""

    def _token_storage(
        self,
        *,
        shapes: Mapping[str, tuple[int, int]],
        dtypes: Mapping[str, mx.Dtype],
        window: int | None,
        num_sinks: int,
        encoding_policy: EncodingPolicy,
    ) -> TokenStorage:
        return DenseTokenStorage(
            shapes=shapes,
            dtypes=dtypes,
            window=window,
            max_rollback=self.max_rollback,
            num_sinks=num_sinks,
            encoding_policy=encoding_policy,
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class PagedAllocator(Allocator):
    """Blocks of ``block_size`` tokens from a pool per array, so that each
    sequence holds only the blocks it needs."""

    block_size: int

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.block_size < 1:
            raise ValueError(
                f"A block holds at least 1 position, not {self.block_size}."
            )
        if self.max_kv_size is not None and self.num_sinks:
            raise ValueError(
                "Paged storage doesn't keep sink positions yet: give num_sinks=0, "
                "or use a DenseAllocator."
            )

    def _token_storage(
        self,
        *,
        shapes: Mapping[str, tuple[int, int]],
        dtypes: Mapping[str, mx.Dtype],
        window: int | None,
        num_sinks: int,
        encoding_policy: EncodingPolicy,
    ) -> TokenStorage:
        return PagedTokenStorage(
            shapes=shapes,
            dtypes=dtypes,
            window=window,
            max_rollback=self.max_rollback,
            num_sinks=num_sinks,
            block_size=self.block_size,
            encoding_policy=encoding_policy,
        )


@dataclasses.dataclass(frozen=True, init=False)
class TransientAllocator(Allocator):
    """Storage for one forward from position 0 that keeps nothing: what a model
    runs on without a cache. It takes no settings."""

    def __init__(self):
        super().__init__()

    def _token_storage(
        self,
        *,
        shapes: Mapping[str, tuple[int, int]],
        dtypes: Mapping[str, mx.Dtype],
        window: int | None,
        num_sinks: int,
        encoding_policy: EncodingPolicy,
    ) -> TokenStorage:
        # Without a cap there are no sinks.
        del num_sinks
        if encoding_policy != StaticEncodingPolicy(encoding=IdentityEncoding()):
            raise ValueError(
                "A transient storage keeps rows as given, not as "
                f"{encoding_policy} says."
            )
        return TransientTokenStorage(
            shapes=shapes,
            dtypes=dtypes,
            window=window,
            encoding_policy=encoding_policy,
        )
