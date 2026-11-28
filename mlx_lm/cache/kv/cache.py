# Copyright © 2026 Apple Inc.

from typing import TYPE_CHECKING, Generic

import mlx.core as mx
from mlx.utils import tree_map

from mlx_lm.cache.kv.encodings import Encoded, IdentityEncoding, QuantizedEncoding
from mlx_lm.cache.kv.storage import TokenStorage
from mlx_lm.cache.layer_cache import (
    LayerCache,
    LayerCacheHandle,
    Mask,
    Storage,
    leaves,
)
from mlx_lm.layers.attention import quantized_scaled_dot_product_attention

if TYPE_CHECKING:
    from mlx_lm.cache.allocators import Allocator

__all__ = [
    "TokenCacheHandle",
    "TokenCache",
    "KVCacheHandle",
    "KVCache",
    "KeyCacheHandle",
    "KeyCache",
]

# Stored keys are [sequences, heads, tokens, key_dim].
_TOKEN_AXIS = 2


class TokenCacheHandle(LayerCacheHandle, Generic[Encoded]):
    """A forward's view of a token cache: ``num_tokens`` tokens added to
    sequences of ``starts`` tokens."""

    def __init__(
        self, cache: "TokenCache[Encoded]", *, starts: tuple[int, ...], num_tokens: int
    ):
        super().__init__()
        self._cache = cache
        self._starts = starts
        self._num_tokens = num_tokens
        self._offset = mx.array(starts)

    @property
    def offset(self) -> mx.array:
        return self._offset

    @property
    def starts(self) -> tuple[int, ...]:
        return self._starts

    def make_mask(
        self,
        num_queries: int,
        *,
        return_array: bool = False,
        window_size: int | None = None,
    ) -> Mask | None:
        if num_queries != self._num_tokens:
            raise ValueError(
                f"The forward adds {self._num_tokens} tokens, not {num_queries}."
            )
        layer_window = self._cache._window
        if window_size is not None and window_size != layer_window:
            raise ValueError(
                f"The model's window is {window_size}, the cache's {layer_window}."
            )

        storage = self._cache._storage
        if self._num_tokens == 1 and storage.returns_only_attended_rows(
            starts=self._starts
        ):
            return None
        window = storage.window
        sinks = storage.num_sinks
        key_range = storage.aligned_key_range(
            starts=self._starts, num_tokens=self._num_tokens
        )
        if key_range is not None:
            low, end = key_range
            # Every key before a query is in its sinks or window.
            if window is None or end - low <= window + sinks:
                if self._num_tokens == 1:
                    return None
                if not return_array:
                    return "causal"

        query_positions, key_positions = self.qk_positions()
        queries = query_positions[:, :, None]
        keys = key_positions[:, None, :]
        mask = (keys >= 0) & (keys <= queries)
        if window is not None:
            seen = keys > queries - window
            if sinks:
                seen = seen | (keys < sinks)
            mask = mask & seen
        return mask[:, None]

    def qk_positions(self) -> tuple[mx.array, mx.array]:
        """Query positions [sequences, tokens] and key positions [sequences, keys]."""
        query_positions = self._offset[:, None] + mx.arange(self._num_tokens)
        key_positions = self._cache._storage.key_positions(
            starts=self._starts, num_tokens=self._num_tokens
        )
        return query_positions, key_positions

    def depends_on(self, array: mx.array | tuple[mx.array, ...]) -> None:
        self._cache._storage.depends_on(array)

    def _write(self, rows: dict[str, mx.array]) -> dict[str, Encoded]:
        return self._cache._storage.write(
            rows, starts=self._starts, num_tokens=self._num_tokens
        )


class TokenCache(LayerCache, Generic[Encoded]):
    """A layer cache over one token storage."""

    def __init__(self, *, window: int | None, storage: TokenStorage[Encoded]):
        super().__init__()
        # The layer's window; a cap may make the storage's smaller.
        self._window = window
        self._storage = storage

    @property
    def storages(self) -> tuple[Storage, ...]:
        return (self._storage,)


class KVCacheHandle(TokenCacheHandle[Encoded]):
    _cache: "KVCache[Encoded]"

    def __init__(
        self,
        cache: "KVCache[Encoded]",
        *,
        starts: tuple[int, ...],
        num_tokens: int,
    ):
        super().__init__(cache, starts=starts, num_tokens=num_tokens)
        # Read by layers that share this cache.
        self._fetched: tuple[Encoded, Encoded] | None = None

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[Encoded, Encoded]:
        rows = self._write({"keys": keys, "values": values})
        self._fetched = rows["keys"], rows["values"]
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
        """Attention over what ``update_and_fetch`` returned: the quantized
        kernel for quantized rows without sinks, the full one over decoded rows
        otherwise."""
        encoding = self._cache._storage.encoding
        if isinstance(encoding, QuantizedEncoding) and sinks is None:
            return quantized_scaled_dot_product_attention(
                queries,
                keys,
                values,
                scale=scale,
                mask=mask,
                group_size=encoding.group_size,
                bits=encoding.bits,
            )
        keys = encoding.decode(keys)
        values = encoding.decode(values)
        return mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=scale, mask=mask, sinks=sinks
        )


class KVCache(TokenCache[Encoded]):
    """The keys and values of an attention layer, in one token storage. A layer
    that reads them itself, not through ``attention``, passes ``read_by_model``:
    they stay as written, and an allocator that would encode them is refused."""

    def __init__(
        self,
        *,
        num_heads: int,
        key_dim: int,
        dtype: mx.Dtype,
        value_dim: int | None = None,
        window: int | None = None,
        read_by_model: bool = False,
        allocator: "Allocator",
    ):
        if read_by_model and allocator.encoding_policy.encoding != IdentityEncoding():
            raise ValueError(
                "A layer that reads its keys and values itself keeps them as "
                f"written; it can't follow {allocator.encoding_policy}."
            )
        if value_dim is None:
            value_dim = key_dim
        storage = allocator.token_storage(
            shapes={"keys": (num_heads, key_dim), "values": (num_heads, value_dim)},
            dtypes={"keys": dtype, "values": dtype},
            window=window,
        )
        super().__init__(window=window, storage=storage)

    def handle(
        self, *, starts: tuple[int, ...], num_tokens: int
    ) -> KVCacheHandle[Encoded]:
        return KVCacheHandle(self, starts=starts, num_tokens=num_tokens)


class KeyCacheHandle(TokenCacheHandle[Encoded]):
    """A forward's view of a key cache."""

    _cache: "KeyCache[Encoded]"

    def __init__(
        self,
        cache: "KeyCache[Encoded]",
        *,
        starts: tuple[int, ...],
        num_tokens: int,
    ):
        super().__init__(cache, starts=starts, num_tokens=num_tokens)
        self._fetched: Encoded | None = None

    def update_and_fetch(self, keys: mx.array) -> Encoded:
        """Store keys [sequences, heads, tokens, key_dim]; return those the
        queries see, as stored."""
        self._fetched = self._write({"keys": keys})["keys"]
        return self._fetched

    @property
    def keys(self) -> Encoded:
        """What ``update_and_fetch`` returned in this forward, for ties."""
        if self._fetched is None:
            raise ValueError("No keys were written in this forward yet.")
        return self._fetched

    @property
    def num_keys(self) -> int:
        """How many keys each query sees: the last axis of ``scores``."""
        return leaves(self.keys)[0].shape[_TOKEN_AXIS]

    def scores(
        self,
        queries: mx.array,
        keys: Encoded,
        *,
        start: int = 0,
        stop: int | None = None,
    ) -> mx.array:
        """``queries`` [sequences, query heads, tokens, key_dim] against the
        stored keys from ``start`` to ``stop``: [sequences, query heads, tokens,
        keys]."""
        keys = tree_map(lambda array: _tokens(array, start=start, stop=stop), keys)
        num_sequences, num_query_heads, num_tokens, key_dim = queries.shape
        num_key_heads = self._cache.num_heads
        # One product per key head reads each key once; one per query head would make
        # 8-bit keys slower than bf16.
        grouped = queries.reshape(num_sequences, num_key_heads, -1, key_dim)

        encoding = self._cache._storage.encoding
        if isinstance(encoding, QuantizedEncoding):
            scores = mx.quantized_matmul(
                grouped,
                *keys,
                transpose=True,
                group_size=encoding.group_size,
                bits=encoding.bits,
            )
        else:
            keys = encoding.decode(keys).astype(queries.dtype)
            scores = grouped @ keys.swapaxes(-1, -2)
        return scores.reshape(num_sequences, num_query_heads, num_tokens, -1)

    def decode(self, keys: Encoded) -> mx.array:
        """``keys`` as one array, for reads ``scores`` doesn't cover."""
        return self._cache._storage.encoding.decode(keys)


class KeyCache(TokenCache[Encoded]):
    """The keys a layer reads itself, such as a sparse indexer's, without values."""

    def __init__(
        self,
        *,
        num_heads: int,
        key_dim: int,
        dtype: mx.Dtype,
        allocator: "Allocator",
    ):
        storage = allocator.token_storage(
            shapes={"keys": (num_heads, key_dim)},
            dtypes={"keys": dtype},
        )
        super().__init__(window=None, storage=storage)
        self._num_heads = num_heads

    @property
    def num_heads(self) -> int:
        return self._num_heads

    def handle(
        self, *, starts: tuple[int, ...], num_tokens: int
    ) -> KeyCacheHandle[Encoded]:
        return KeyCacheHandle(self, starts=starts, num_tokens=num_tokens)


def _tokens(array: mx.array, *, start: int, stop: int | None) -> mx.array:
    return array[:, :, start:stop]
