# Copyright © 2026 Apple Inc.

from typing import TYPE_CHECKING, Generic

import mlx.core as mx

from mlx_lm.cache.kv.encodings import Encoded, IdentityEncoding, QuantizedEncoding
from mlx_lm.cache.kv.storage import TokenStorage
from mlx_lm.cache.layer_cache import (
    LayerCache,
    LayerCacheHandle,
    Mask,
    Storage,
    TokenSpan,
)
from mlx_lm.layers.attention import quantized_scaled_dot_product_attention

if TYPE_CHECKING:
    from mlx_lm.cache.allocators import Allocator

__all__ = ["KVCacheHandle", "KVCache"]


class KVCacheHandle(LayerCacheHandle, Generic[Encoded]):
    def __init__(self, cache: "KVCache[Encoded]", span: TokenSpan):
        super().__init__()
        self._cache = cache
        self._span = span

        # Read by layers that share this cache.
        self._fetched: tuple[Encoded, Encoded] | None = None

    def make_mask(
        self,
        num_queries: int,
        *,
        return_array: bool = False,
        window_size: int | None = None,
    ) -> Mask | None:
        return self._cache._mask(
            self._span,
            num_queries,
            return_array=return_array,
            window_size=window_size,
        )

    @property
    def offset(self) -> mx.array:
        return self._span.offset

    @property
    def starts(self) -> tuple[int, ...]:
        return self._span.starts

    def qk_positions(self) -> tuple[mx.array, mx.array]:
        """Query positions [sequences, tokens] and key positions [sequences, keys]."""
        return self._cache._qk_positions(self._span)

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[Encoded, Encoded]:
        self._fetched = self._cache._write(self._span, keys=keys, values=values)
        return self._fetched

    def keys_and_values(self) -> tuple[Encoded, Encoded]:
        if self._fetched is None:
            raise ValueError("No keys and values were written in this forward yet.")
        return self._fetched

    def attention(
        self,
        queries: mx.array,
        keys: Encoded,
        values: Encoded,
        *,
        scale: float,
        mask: Mask | None,
        sinks: mx.array | None = None,
    ) -> mx.array:
        """Attention over the keys and values ``update_and_fetch`` returned,
        with the kernel that reads their encoding."""
        encoding = self._cache._storage.encoding
        if isinstance(encoding, IdentityEncoding):
            return mx.fast.scaled_dot_product_attention(
                queries, keys, values, scale=scale, mask=mask, sinks=sinks
            )
        if isinstance(encoding, QuantizedEncoding):
            if sinks is not None:
                raise ValueError("Quantized attention does not support sinks.")
            return quantized_scaled_dot_product_attention(
                queries,
                keys,
                values,
                scale=scale,
                mask=mask,
                group_size=encoding.group_size,
                bits=encoding.bits,
            )
        raise ValueError(f"No attention reads keys and values in {encoding}.")

    def depends_on(self, array: mx.array) -> None:
        self._cache._storage.depends_on(array)


class KVCache(LayerCache, Generic[Encoded]):
    """The keys and values of an attention layer: all of them, or the last
    ``window`` plus the allocator's ``max_rollback``. They live in one token
    storage the allocator makes, encoded as its encoding policy says."""

    def __init__(
        self,
        *,
        num_heads: int,
        key_dim: int,
        dtype: mx.Dtype,
        value_dim: int | None = None,
        window: int | None = None,
        allocator: "Allocator",
    ):
        super().__init__()
        if value_dim is None:
            value_dim = key_dim
        # The layer's window; a cap may make the storage's smaller.
        self._window = window

        self._storage: TokenStorage[Encoded] = allocator.token_storage(
            shapes={"keys": (num_heads, key_dim), "values": (num_heads, value_dim)},
            dtypes={"keys": dtype, "values": dtype},
            window=window,
            encoding_policy=allocator.encoding_policy,
        )

    @property
    def storages(self) -> tuple[Storage, ...]:
        return (self._storage,)

    def handle(self, span: TokenSpan) -> KVCacheHandle[Encoded]:
        return KVCacheHandle(self, span)

    def _mask(
        self,
        span: TokenSpan,
        num_queries: int,
        *,
        return_array: bool = False,
        window_size: int | None = None,
    ) -> Mask | None:
        """The mask of the span's queries over the keys ``_write`` returns, made
        once per forward for each layout."""
        if num_queries != span.num_tokens:
            raise ValueError(
                f"The forward adds {span.num_tokens} tokens, not {num_queries}."
            )
        if window_size is not None and window_size != self._window:
            raise ValueError(
                f"The model's window is {window_size}, the cache's {self._window}."
            )

        key = (self._storage.layout, return_array)
        if key not in span.masks:
            span.masks[key] = self._new_mask(span, return_array=return_array)
        return span.masks[key]

    def _new_mask(self, span: TokenSpan, *, return_array: bool) -> Mask | None:
        window = self._storage.window
        sinks = self._storage.num_sinks
        key_range = self._storage.aligned_key_range(span)
        if key_range is not None:
            low, end = key_range
            # Every query sees every key before it while the sinks and the
            # window hold them all.
            if window is None or end - low <= window + sinks:
                if span.num_tokens == 1:
                    return None
                if not return_array:
                    return "causal"

        query_positions, key_positions = self._qk_positions(span)
        queries = query_positions[:, :, None]
        keys = key_positions[:, None, :]
        mask = (keys >= 0) & (keys <= queries)
        if window is not None:
            seen = keys > queries - window
            if sinks:
                seen = seen | (keys < sinks)
            mask = mask & seen
        return mask[:, None]

    def _qk_positions(self, span: TokenSpan) -> tuple[mx.array, mx.array]:
        return span.query_positions, self._storage.key_positions(span)

    def _write(
        self, span: TokenSpan, *, keys: mx.array, values: mx.array
    ) -> tuple[Encoded, Encoded]:
        """Store the span's keys and values; return those its queries attend
        to."""
        rows = self._storage.write(span, {"keys": keys, "values": values})
        return rows["keys"], rows["values"]
