# Copyright © 2026 Apple Inc.

from typing import Any

import mlx.core as mx

from mlx_lm.cache.kv.encodings import Encoded, IdentityEncoding
from mlx_lm.cache.kv.storage import TokenStorage, TokenStorageFactory
from mlx_lm.cache.layer_cache import LayerCache, LayerCacheHandle, Mask, ShapeDtype

__all__ = [
    "TokenCacheHandle",
    "TokenCache",
    "KVCacheHandle",
    "KVCache",
    "RawKVCacheHandle",
    "RawKVCache",
    "KeyCacheHandle",
    "KeyCache",
]


class TokenCacheHandle(LayerCacheHandle):
    """A forward's view of a token storage: ``num_tokens`` tokens added to
    sequences of ``starts`` tokens, in a layer with ``window``."""

    def __init__(
        self,
        storage: TokenStorage,
        *,
        window: int | None,
        starts: tuple[int, ...],
        num_tokens: int,
        offset: mx.array,
        positions: mx.array,
    ):
        super().__init__()
        self._storage = storage
        self._window = window
        self._starts = starts
        self._num_tokens = num_tokens
        self._offset = offset
        self._positions = positions
        # What the forward wrote, read by layers that share this cache.
        self._fetched: Any = None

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
        if window_size is not None and window_size != self._window:
            raise ValueError(
                f"The model's window is {window_size}, the cache's {self._window}."
            )

        return self._storage.mask(
            starts=self._starts,
            num_tokens=self._num_tokens,
            positions=self._positions,
            return_array=return_array,
        )

    def qk_positions(self) -> tuple[mx.array, mx.array]:
        """Query positions [sequences, tokens] and key positions [sequences, keys]."""
        key_positions = self._storage.key_positions(
            starts=self._starts, num_tokens=self._num_tokens, positions=self._positions
        )
        return self._positions, key_positions

    def depends_on(self, *arrays: mx.array) -> None:
        self._storage.depends_on(*arrays)

    @property
    def offset(self) -> mx.array:
        return self._offset

    @property
    def starts(self) -> tuple[int, ...]:
        return self._starts

    def _write(self, rows: dict[str, mx.array]) -> dict[str, Encoded]:
        return self._storage.write(
            rows,
            starts=self._starts,
            num_tokens=self._num_tokens,
            positions=self._positions,
        )


class TokenCache(LayerCache):
    """A layer cache over one token storage."""

    def __init__(self, *, window: int | None, storage: TokenStorage):
        super().__init__()
        # The layer's window; a cap may make the storage's smaller.
        self._window = window
        self._storage = storage

    @property
    def storage(self) -> TokenStorage:
        return self._storage


class KVCacheHandle(TokenCacheHandle):
    """A forward's view of a KV cache: the keys and values as stored, which
    ``attention`` reads."""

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
        """Attention over what ``update_and_fetch`` returned."""
        return self._storage.encoding.attention(
            queries, keys, values, scale=scale, mask=mask, sinks=sinks
        )


class KVCache(TokenCache):
    """The keys and values of an attention layer, in one token storage."""

    def __init__(
        self,
        *,
        num_heads: int,
        key_dim: int,
        dtype: mx.Dtype,
        value_dim: int | None = None,
        window: int | None = None,
        token_storage: TokenStorageFactory,
    ):
        storage = _keys_and_values_storage(
            num_heads=num_heads,
            key_dim=key_dim,
            value_dim=value_dim,
            dtype=dtype,
            window=window,
            token_storage=token_storage,
        )
        super().__init__(window=window, storage=storage)

    def handle(
        self,
        *,
        starts: tuple[int, ...],
        num_tokens: int,
        offset: mx.array,
        positions: mx.array,
    ) -> KVCacheHandle:
        return KVCacheHandle(
            self._storage,
            window=self._window,
            starts=starts,
            num_tokens=num_tokens,
            offset=offset,
            positions=positions,
        )


class RawKVCacheHandle(TokenCacheHandle):
    """A forward's view of a raw KV cache: the keys and values as written,
    which the layer reads itself."""

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        rows = self._write({"keys": keys, "values": values})
        # Rows kept as written are one array each.
        (stored_keys,) = rows["keys"]
        (stored_values,) = rows["values"]
        self._fetched = stored_keys, stored_values
        return self._fetched

    def keys_and_values(self) -> tuple[mx.array, mx.array]:
        if self._fetched is None:
            raise ValueError("No keys and values were written in this forward yet.")
        return self._fetched


class RawKVCache(TokenCache):
    """The keys and values of a layer that reads them itself, not through
    ``attention``: kept raw, as written, so a storage that would encode them is
    refused."""

    def __init__(
        self,
        *,
        num_heads: int,
        key_dim: int,
        dtype: mx.Dtype,
        value_dim: int | None = None,
        window: int | None = None,
        token_storage: TokenStorageFactory,
    ):
        storage = _keys_and_values_storage(
            num_heads=num_heads,
            key_dim=key_dim,
            value_dim=value_dim,
            dtype=dtype,
            window=window,
            token_storage=token_storage,
        )

        policy = storage.encoding_policy
        if policy.encoding != IdentityEncoding():
            raise ValueError(
                "A layer that reads its keys and values itself keeps them as "
                f"written; it can't follow {policy}."
            )

        super().__init__(window=window, storage=storage)

    def handle(
        self,
        *,
        starts: tuple[int, ...],
        num_tokens: int,
        offset: mx.array,
        positions: mx.array,
    ) -> RawKVCacheHandle:
        return RawKVCacheHandle(
            self._storage,
            window=self._window,
            starts=starts,
            num_tokens=num_tokens,
            offset=offset,
            positions=positions,
        )


class KeyCacheHandle(TokenCacheHandle):
    """A forward's view of a key cache."""

    def update_and_fetch(self, keys: mx.array) -> Encoded:
        """Store keys [sequences, heads, tokens, key_dim]; return those the
        queries see, as stored."""
        self._fetched = self._write({"keys": keys})["keys"]
        return self._fetched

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
        keys = tuple(array[:, :, start:stop] for array in keys)
        num_sequences, num_query_heads, num_tokens, key_dim = queries.shape
        _, num_key_heads, _, _ = keys[0].shape
        if num_query_heads % num_key_heads:
            raise ValueError(
                f"{num_query_heads} query heads can't share {num_key_heads} key "
                "heads evenly."
            )
        # One product per key head reads each key once; one per query head would make
        # 8-bit keys slower than bf16.
        grouped = queries.reshape(num_sequences, num_key_heads, -1, key_dim)
        scores = self._storage.encoding.scores(grouped, keys)
        return scores.reshape(num_sequences, num_query_heads, num_tokens, -1)

    def decode(self, keys: Encoded) -> mx.array:
        """``keys`` as one array, for reads ``scores`` doesn't cover."""
        return self._storage.encoding.decode(keys)

    @property
    def keys(self) -> Encoded:
        """What ``update_and_fetch`` returned in this forward, for ties."""
        if self._fetched is None:
            raise ValueError("No keys were written in this forward yet.")
        return self._fetched

    @property
    def num_keys(self) -> int:
        """How many keys each query sees: the last axis of ``scores``."""
        _, _, num_keys, _ = self.keys[0].shape
        return num_keys


class KeyCache(TokenCache):
    """The keys a layer reads itself, such as a sparse indexer's, without values."""

    def __init__(
        self,
        *,
        num_heads: int,
        key_dim: int,
        dtype: mx.Dtype,
        token_storage: TokenStorageFactory,
    ):
        storage = token_storage(
            rows={"keys": ShapeDtype((num_heads, key_dim), dtype=dtype)}, window=None
        )
        super().__init__(window=None, storage=storage)

    def handle(
        self,
        *,
        starts: tuple[int, ...],
        num_tokens: int,
        offset: mx.array,
        positions: mx.array,
    ) -> KeyCacheHandle:
        return KeyCacheHandle(
            self._storage,
            window=self._window,
            starts=starts,
            num_tokens=num_tokens,
            offset=offset,
            positions=positions,
        )


def _keys_and_values_storage(
    *,
    num_heads: int,
    key_dim: int,
    value_dim: int | None,
    dtype: mx.Dtype,
    window: int | None,
    token_storage: TokenStorageFactory,
) -> TokenStorage:
    if value_dim is None:
        value_dim = key_dim
    return token_storage(
        rows={
            "keys": ShapeDtype((num_heads, key_dim), dtype=dtype),
            "values": ShapeDtype((num_heads, value_dim), dtype=dtype),
        },
        window=window,
    )
