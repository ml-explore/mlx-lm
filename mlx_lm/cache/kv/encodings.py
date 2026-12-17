# Copyright © 2026 Apple Inc.

import abc
import dataclasses
from collections.abc import Mapping

import mlx.core as mx

from mlx_lm.cache.layer_cache import Mask, ShapeDtype
from mlx_lm.layers.attention import quantized_scaled_dot_product_attention

__all__ = [
    "Encoded",
    "Encoding",
    "IdentityEncoding",
    "QuantizedEncoding",
    "EncodingContext",
    "EncodingPolicy",
    "LengthEncodingPolicy",
]

# Rows as stored: the arrays an encoding makes of them, each [sequences, heads,
# tokens, width]; a per-token scalar is width 1.
Encoded = tuple[mx.array, ...]

# From this many queries on (prefill chunks), decoding for mx.fast is faster.
_DECODED_ATTENTION_QUERIES = 256


class Encoding(abc.ABC):
    """How rows are stored: encoded from what a layer writes, decoded back, and
    read by the kernels as stored. Encodings compare by value: a storage encodes
    its rows again whenever its policy picks an encoding not equal to its own."""

    def check_rows(self, rows: Mapping[str, ShapeDtype]) -> None:
        """Raise unless this encoding can store ``rows``."""
        del rows

    @abc.abstractmethod
    def encode(self, array: mx.array) -> Encoded:
        """``array`` [sequences, heads, tokens, width] as stored, keeping its
        sequence and token axes even when they are empty."""

    @abc.abstractmethod
    def decode(self, encoded: Encoded) -> mx.array: ...

    @abc.abstractmethod
    def attention(
        self,
        queries: mx.array,
        keys: Encoded,
        values: Encoded,
        *,
        scale: float,
        mask: Mask | None,
        sinks: mx.array | None,
    ) -> mx.array:
        """``queries`` [sequences, heads, tokens, key_dim] attending to stored
        keys and values."""

    @abc.abstractmethod
    def scores(self, queries: mx.array, keys: Encoded) -> mx.array:
        """``queries`` [sequences, key heads, queries, key_dim] against stored
        keys: [sequences, key heads, queries, keys]."""


@dataclasses.dataclass(frozen=True)
class IdentityEncoding(Encoding):
    """Rows as written, in the layer's dtype."""

    def encode(self, array: mx.array) -> Encoded:
        return (array,)

    def decode(self, encoded: Encoded) -> mx.array:
        (array,) = encoded
        return array

    def attention(
        self,
        queries: mx.array,
        keys: Encoded,
        values: Encoded,
        *,
        scale: float,
        mask: Mask | None,
        sinks: mx.array | None,
    ) -> mx.array:
        return mx.fast.scaled_dot_product_attention(
            queries,
            self.decode(keys),
            self.decode(values),
            scale=scale,
            mask=mask,
            sinks=sinks,
        )

    def scores(self, queries: mx.array, keys: Encoded) -> mx.array:
        keys = self.decode(keys).astype(queries.dtype)
        return queries @ keys.swapaxes(-1, -2)


@dataclasses.dataclass(frozen=True, kw_only=True)
class QuantizedEncoding(Encoding):
    """``mx.quantize`` in groups along the head dimension: packed values, scales
    and biases."""

    bits: int = 8
    group_size: int = 64

    def __post_init__(self) -> None:
        if self.bits not in (2, 3, 4, 5, 6, 8):
            raise ValueError(f"bits must be 2, 3, 4, 5, 6 or 8, not {self.bits}.")
        if self.group_size not in (32, 64, 128):
            raise ValueError(
                f"group_size must be 32, 64 or 128, not {self.group_size}."
            )

    def check_rows(self, rows: Mapping[str, ShapeDtype]) -> None:
        for name, row in rows.items():
            if not mx.issubdtype(row.dtype, mx.floating):
                raise ValueError(
                    f"Can't quantize {name} of {row.dtype}; quantization needs a float."
                )
            _, width = row.shape
            if width % self.group_size:
                raise ValueError(
                    f"Groups of {self.group_size} don't divide {name} of width {width}."
                )

    def encode(self, array: mx.array) -> Encoded:
        return tuple(mx.quantize(array, group_size=self.group_size, bits=self.bits))

    def decode(self, encoded: Encoded) -> mx.array:
        weights, scales, biases = encoded
        return mx.dequantize(
            weights, scales, biases, group_size=self.group_size, bits=self.bits
        )

    def attention(
        self,
        queries: mx.array,
        keys: Encoded,
        values: Encoded,
        *,
        scale: float,
        mask: Mask | None,
        sinks: mx.array | None,
    ) -> mx.array:
        # TODO: a fused quantized kernel, like mx.fast's, to replace both paths.
        _, _, num_queries, _ = queries.shape
        if num_queries >= _DECODED_ATTENTION_QUERIES:
            return mx.fast.scaled_dot_product_attention(
                queries,
                self.decode(keys),
                self.decode(values),
                scale=scale,
                mask=mask,
                sinks=sinks,
            )
        return quantized_scaled_dot_product_attention(
            queries,
            keys,
            values,
            scale=scale,
            mask=mask,
            group_size=self.group_size,
            bits=self.bits,
            sinks=sinks,
        )

    def scores(self, queries: mx.array, keys: Encoded) -> mx.array:
        return mx.quantized_matmul(
            queries,
            *keys,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class EncodingContext:
    """What a token storage tells an encoding policy before a write.

    ``longest_since_empty`` is the longest any sequence has been since the
    storage was last empty, so rollbacks don't revert an encoding switch.
    """

    longest_since_empty: int


class EncodingPolicy(abc.ABC):
    """Chooses which ``Encoding`` a token storage keeps rows in."""

    @abc.abstractmethod
    def check_rows(self, rows: Mapping[str, ShapeDtype]) -> None:
        """Raise unless ``rows`` can follow this policy."""

    @abc.abstractmethod
    def choose(self, context: EncodingContext) -> Encoding:
        """The encoding to store rows in under ``context``."""


@dataclasses.dataclass(frozen=True)
class LengthEncodingPolicy(EncodingPolicy):
    """Rows as written until a sequence reaches ``from_length`` tokens, then in
    ``encoding``, which stays after a rollback below the length."""

    encoding: Encoding
    from_length: int = dataclasses.field(default=0, kw_only=True)

    def __post_init__(self) -> None:
        if self.from_length < 0:
            raise ValueError(
                f"from_length can't be negative, but is {self.from_length}."
            )

    def check_rows(self, rows: Mapping[str, ShapeDtype]) -> None:
        self.encoding.check_rows(rows)

    def choose(self, context: EncodingContext) -> Encoding:
        if context.longest_since_empty >= self.from_length:
            return self.encoding
        return IdentityEncoding()
