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

# Stored keys are [sequences, heads, tokens, key_dim], each array of them when
# they are encoded as several.
_TOKEN_AXIS = 2


class TokenCacheHandle(LayerCacheHandle, Generic[Encoded]):
    """A forward's view of a layer cache over one token storage: the
    ``num_tokens`` tokens it adds to sequences of ``starts`` tokens, and the
    masks and positions that follow."""

    def __init__(
        self, cache: "TokenCache[Encoded]", *, starts: tuple[int, ...], num_tokens: int
    ):
        super().__init__()
        self._cache = cache
        self._starts = starts
        self._num_tokens = num_tokens
        # What RoPE, masks and positions read: one array per forward.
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
        """The mask of the forward's queries over the keys a write returns."""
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
        window = storage.window
        sinks = storage.num_sinks
        key_range = storage.aligned_key_range(
            starts=self._starts, num_tokens=self._num_tokens
        )
        if key_range is not None:
            low, end = key_range
            # Every query sees every key before it while the sinks and the
            # window hold them all.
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
        """Store the forward's rows; return those its queries see, as stored."""
        return self._cache._storage.write(
            rows, starts=self._starts, num_tokens=self._num_tokens
        )


class TokenCache(LayerCache, Generic[Encoded]):
    """A layer cache over one token storage, made by the allocator for a layer
    with ``window``."""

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
        """Attention over the keys and values ``update_and_fetch`` returned:
        by the quantized kernel for quantized rows, and by the full one for
        any other encoding, decoded (free for the identity)."""
        encoding = self._cache._storage.encoding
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
        keys = encoding.decode(keys)
        values = encoding.decode(values)
        return mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=scale, mask=mask, sinks=sinks
        )


class KVCache(TokenCache[Encoded]):
    """The keys and values of an attention layer: all of them, or the last
    ``window`` plus the allocator's ``max_rollback``. They live in one token
    storage the allocator makes, encoded as its encoding policy says. A layer
    that reads them itself rather than through ``attention`` passes
    ``read_by_model``: they stay as written, and an allocator that would
    encode them is refused."""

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
    """A forward's view of a key cache: the keys it stores, and the scores of
    queries against them, read in the keys' encoding."""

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
        """Store the forward's keys [sequences, heads, tokens, key_dim]; return
        those its queries see, as stored."""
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
        keys ``update_and_fetch`` returned, from ``start`` to ``stop``:
        [sequences, query heads, tokens, keys], in the queries' dtype: by
        ``mx.quantized_matmul`` for quantized keys, and by a matmul for any other
        encoding, decoded (free for the identity)."""
        keys = tree_map(lambda array: _tokens(array, start=start, stop=stop), keys)
        num_sequences, num_query_heads, num_tokens, key_dim = queries.shape
        num_key_heads = self._cache.num_heads
        # The query heads that share a key head, stacked into one matrix: one
        # product per key head reads each key once. A product per query head
        # reads every key once per head, and makes 8-bit keys slower than bf16.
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
        # Back to the scores of each query head's tokens.
        return scores.reshape(num_sequences, num_query_heads, num_tokens, -1)

    def decode(self, keys: Encoded) -> mx.array:
        """``keys`` as one array [sequences, heads, keys, key_dim], for reads
        ``scores`` doesn't cover: a dequantize of them all when encoded."""
        return self._cache._storage.encoding.decode(keys)


class KeyCache(TokenCache[Encoded]):
    """The keys a layer reads itself, such as a sparse indexer's, with no
    values: one token storage the allocator makes, encoded as its encoding
    policy says. Its handle reads them in their encoding."""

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
    """The tokens of a stored array from ``start`` to ``stop``."""
    return array[:, :, start:stop]
