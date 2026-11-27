# Copyright © 2026 Apple Inc.

from typing import Generic

import mlx.core as mx

from mlx_lm.cache.kv.encodings import Encoded, Encoding, FullPrecisionEncoding
from mlx_lm.cache.kv.storage import DenseKVStorage, KVStorage, PagedKVStorage
from mlx_lm.cache.layer_cache import (
    LayerCache,
    LayerCacheHandle,
    Mask,
    TokenSpan,
    check_array,
    leaves,
)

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
    ) -> Mask:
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
        mask: Mask,
        sinks: mx.array | None = None,
    ) -> mx.array:
        return self._cache._attention(
            queries, keys, values, scale=scale, mask=mask, sinks=sinks
        )

    def depends_on(self, array: mx.array) -> None:
        self._cache._depends_on(array)


class KVCache(LayerCache, Generic[Encoded]):
    """The keys and values of an attention layer: all of them, or the last
    ``window`` plus ``max_rollback``. The encoding decides how they are stored
    and read. With a ``block_size`` they live in blocks from a pool, each
    sequence holding only the blocks it needs; otherwise in one buffer per
    sequence, which suits a single sequence best."""

    def __init__(
        self,
        *,
        num_heads: int,
        key_dim: int,
        dtype: mx.Dtype,
        value_dim: int | None = None,
        window: int | None = None,
        max_rollback: int = 0,
        encoding: Encoding[Encoded] | None = None,
        block_size: int | None = None,
    ):
        super().__init__()
        if window is not None and window < 1:
            raise ValueError(f"A window holds at least 1 position, not {window}.")
        if max_rollback < 0:
            raise ValueError(f"max_rollback can't be negative, but is {max_rollback}.")
        if block_size is not None and block_size < 1:
            raise ValueError(f"A block holds at least 1 position, not {block_size}.")

        # Storage that drops old keys relies on a sequence never going back
        # further than its window.
        if window is not None and max_rollback > window:
            raise ValueError(
                f"A window of {window} can't roll back {max_rollback} tokens."
            )
        if value_dim is None:
            value_dim = key_dim
        if encoding is None:
            encoding = FullPrecisionEncoding()

        self._num_heads = num_heads
        self._window = window
        self._max_rollback = max_rollback
        self._encoding = encoding

        # Encoding nothing gives arrays of the widths and dtypes to store.
        self._empty_keys = encoding.encode(mx.zeros((0, num_heads, 0, key_dim), dtype))
        self._empty_values = encoding.encode(
            mx.zeros((0, num_heads, 0, value_dim), dtype)
        )
        self._storage: KVStorage[Encoded]
        if block_size is None:
            self._storage = DenseKVStorage(
                empty_keys=self._empty_keys,
                empty_values=self._empty_values,
                window=window,
                max_rollback=max_rollback,
            )
        else:
            self._storage = PagedKVStorage(
                empty_keys=self._empty_keys,
                empty_values=self._empty_values,
                window=window,
                max_rollback=max_rollback,
                block_size=block_size,
            )

    def allocate_sequence(self) -> None:
        self._storage.allocate_sequence()

    def copy_sequence(
        self, *, source: LayerCache, source_sequence: int, length: int
    ) -> None:
        self._check_source(source)

        # The positions this cache keeps, in order.
        start = self._live_start(length)
        keys, values = source._storage.read(source_sequence, start=start, stop=length)
        if source._encoding != self._encoding:
            if not isinstance(source._encoding, FullPrecisionEncoding):
                raise ValueError(
                    f"Cannot copy keys in {source._encoding} into {self._encoding}."
                )
            keys = self._encoding.encode(keys)
            values = self._encoding.encode(values)

        self._check_encoded(
            keys=keys, values=values, num_sequences=1, num_tokens=length - start
        )
        self._storage.place(start=start, keys=keys, values=values)

    def handle(self, span: TokenSpan) -> KVCacheHandle[Encoded]:
        return KVCacheHandle(self, span)

    def _mask(
        self,
        span: TokenSpan,
        num_queries: int,
        *,
        return_array: bool = False,
        window_size: int | None = None,
    ) -> Mask:
        """The mask of the span's queries over the keys ``_write`` returns."""
        self._check_mask(span, num_queries=num_queries, window_size=window_size)

        key_range = self._storage.aligned_key_range(span)
        if key_range is not None:
            low, end = key_range
            if self._window is None or end - low <= self._window:
                if num_queries == 1:
                    return None
                if not return_array:
                    return "causal"

        query_positions, key_positions = self._qk_positions(span)
        queries = query_positions[:, :, None]
        keys = key_positions[:, None, :]
        mask = (keys >= 0) & (keys <= queries)
        if self._window is not None:
            mask = mask & (keys > queries - self._window)
        return mask[:, None]

    def _qk_positions(self, span: TokenSpan) -> tuple[mx.array, mx.array]:
        queries = span.offset[:, None] + mx.arange(span.num_tokens)
        return queries, self._storage.key_positions(span)

    def _write(
        self, span: TokenSpan, *, keys: mx.array, values: mx.array
    ) -> tuple[Encoded, Encoded]:
        """Store the span's keys and values; return those its queries attend
        to."""
        encoded_keys = self._encoding.encode(keys)
        encoded_values = self._encoding.encode(values)
        self._check_encoded(
            keys=encoded_keys,
            values=encoded_values,
            num_sequences=len(span.starts),
            num_tokens=span.num_tokens,
        )

        return self._storage.write(span, keys=encoded_keys, values=encoded_values)

    def _attention(
        self,
        queries: mx.array,
        keys: Encoded,
        values: Encoded,
        *,
        scale: float,
        mask: Mask,
        sinks: mx.array | None = None,
    ) -> mx.array:
        return self._encoding.attention(
            queries, keys, values, scale=scale, mask=mask, sinks=sinks
        )

    def _depends_on(self, array: mx.array) -> None:
        """Evaluating the stored keys evaluates ``array`` too."""
        self._storage.depends_on(array)

    @property
    def max_rollback(self) -> int | None:
        # Full attention keeps every key.
        if self._window is None:
            return None
        return self._max_rollback

    def keep_sequences(self, sequences: tuple[int, ...]) -> None:
        self._storage.keep_sequences(sequences)

    @property
    def state(self) -> tuple[mx.array, ...]:
        return self._storage.state

    def _check_source(self, source: LayerCache) -> None:
        if not isinstance(source, KVCache):
            raise ValueError(f"Cannot copy a {type(source).__name__} into a KVCache.")
        if (source._window, source._max_rollback) != (self._window, self._max_rollback):
            raise ValueError(
                f"Cannot copy keys kept for a window of {source._window} and a "
                f"rollback of {source._max_rollback} into one of {self._window} "
                f"and {self._max_rollback}."
            )

    def _live_start(self, length: int) -> int:
        """The first position a sequence of ``length`` tokens may still need:
        all of them, or for a window the ones a rollback can bring back."""
        if self._window is None:
            return 0
        return max(0, length - self._window - self._max_rollback)

    def _check_encoded(
        self, *, keys: Encoded, values: Encoded, num_sequences: int, num_tokens: int
    ) -> None:
        """Raise unless the keys and values hold ``num_sequences`` x
        ``num_tokens`` tokens, encoded like the ones stored."""
        for name, given, empty in (
            ("keys", keys, self._empty_keys),
            ("values", values, self._empty_values),
        ):
            for given_array, empty_array in zip(
                leaves(given), leaves(empty), strict=True
            ):
                width = empty_array.shape[-1]
                shape = (num_sequences, self._num_heads, num_tokens, width)
                check_array(name, given_array, shape=shape, dtype=empty_array.dtype)

    def _check_mask(
        self, span: TokenSpan, *, num_queries: int, window_size: int | None
    ) -> None:
        if num_queries != span.num_tokens:
            raise ValueError(
                f"The forward adds {span.num_tokens} tokens, not {num_queries}."
            )
        if window_size is not None and window_size != self._window:
            raise ValueError(
                f"The model's window is {window_size}, the cache's {self._window}."
            )
