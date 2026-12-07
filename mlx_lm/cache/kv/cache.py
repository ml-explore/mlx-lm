# Copyright © 2026 Apple Inc.

import mlx.core as mx

from mlx_lm.cache.kv.encodings import Encoded, Encoding
from mlx_lm.cache.kv.storage import TokenStorage, TokenStorageFactory
from mlx_lm.cache.layer_cache import LayerCache, LayerCacheHandle, Mask, ShapeDtype

__all__ = [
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
        # What the forward wrote, and the encoding it was stored in.
        self._write_result: tuple[dict[str, Encoded], Encoding] | None = None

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
    def encoding(self) -> Encoding:
        """How the rows this forward wrote are encoded, even after the storage
        switches to another encoding."""
        _, encoding = self._written()
        return encoding

    def _write(self, rows: dict[str, mx.array]) -> dict[str, Encoded]:
        written, encoding = self._storage.write(
            rows,
            starts=self._starts,
            num_tokens=self._num_tokens,
            positions=self._positions,
        )
        self._write_result = written, encoding
        return written

    def _written(self) -> tuple[dict[str, Encoded], Encoding]:
        if self._write_result is None:
            raise ValueError("Nothing was written in this forward yet.")
        return self._write_result


class TokenCache(LayerCache):
    """A layer cache over one token storage, with handles of ``_handle_class``."""

    _handle_class: type[TokenCacheHandle]

    def __init__(self, *, window: int | None, storage: TokenStorage):
        super().__init__()
        # The layer's window; a cap may make the storage's smaller.
        self._window = window
        self._storage = storage

    def handle(
        self,
        *,
        starts: tuple[int, ...],
        num_tokens: int,
        offset: mx.array,
        positions: mx.array,
    ) -> TokenCacheHandle:
        return self._handle_class(
            self._storage,
            window=self._window,
            starts=starts,
            num_tokens=num_tokens,
            offset=offset,
            positions=positions,
        )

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
        return rows["keys"], rows["values"]

    def keys_and_values(self) -> tuple[Encoded, Encoded]:
        rows, _ = self._written()
        return rows["keys"], rows["values"]

    def take(self, positions: mx.array) -> tuple[mx.array, mx.array]:
        """The keys and values at ``positions`` [sequences, picked], decoded:
        [sequences, heads, picked, dim] each, for a layer that reads only some."""
        self._written()
        rows = self._storage.take(positions)
        return rows["keys"], rows["values"]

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
        return self.encoding.attention(
            queries, keys, values, scale=scale, mask=mask, sinks=sinks
        )


class KVCache(TokenCache):
    """The keys and values of an attention layer, in one token storage."""

    _handle_class = KVCacheHandle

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
        return stored_keys, stored_values


class RawKVCache(TokenCache):
    """The keys and values of a layer that reads them itself, not through
    ``attention``: kept raw, as written, so a storage that would encode them is
    refused."""

    _handle_class = RawKVCacheHandle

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
        if policy is not None:
            raise ValueError(
                "A layer that reads its keys and values itself keeps them as "
                f"written; it takes no encoding policy, not {policy}."
            )

        super().__init__(window=window, storage=storage)


class KeyCacheHandle(TokenCacheHandle):
    def update_and_fetch(self, keys: mx.array) -> Encoded:
        """Store keys [sequences, heads, tokens, key_dim]; return those the
        queries see, as stored."""
        return self._write({"keys": keys})["keys"]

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
        _, num_key_heads, num_keys, _ = keys[0].shape
        if num_query_heads % num_key_heads:
            raise ValueError(
                f"{num_query_heads} query heads can't share {num_key_heads} key "
                "heads evenly."
            )
        # One product per key head reads each key once; one per query head would make
        # 8-bit keys slower than bf16.
        grouped = queries.reshape(num_sequences, num_key_heads, -1, key_dim)
        scores = self.encoding.scores(grouped, keys)
        return scores.reshape(num_sequences, num_query_heads, num_tokens, num_keys)

    def decode(self, keys: Encoded) -> mx.array:
        """``keys`` as one array, for reads ``scores`` doesn't cover."""
        return self.encoding.decode(keys)

    @property
    def keys(self) -> Encoded:
        """What ``update_and_fetch`` returned in this forward, for ties."""
        rows, _ = self._written()
        return rows["keys"]

    @property
    def num_keys(self) -> int:
        """How many keys each query sees: the last axis of ``scores``."""
        _, _, num_keys, _ = self.keys[0].shape
        return num_keys


class KeyCache(TokenCache):
    """The keys a layer reads itself, such as a sparse indexer's, without values."""

    _handle_class = KeyCacheHandle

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
        # Keys without a window get one only from a max_kv_size cap.
        if storage.window is not None:
            raise ValueError(
                "A KeyCache's readers take its key columns as positions; it can't "
                "keep a max_kv_size cap."
            )
        super().__init__(window=None, storage=storage)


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
