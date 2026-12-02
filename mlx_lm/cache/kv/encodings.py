# Copyright © 2026 Apple Inc.

import abc
import dataclasses

import mlx.core as mx

from mlx_lm.cache.layer_cache import Mask
from mlx_lm.layers.attention import quantized_scaled_dot_product_attention

__all__ = [
    "Encoded",
    "Encoding",
    "IdentityEncoding",
    "QuantizedEncoding",
    "EncodingPolicy",
]

# Rows as stored: the arrays an encoding makes of them, with the tokens on the
# same axis.
Encoded = tuple[mx.array, ...]


class Encoding(abc.ABC):
    """How rows are stored: encoded from what a layer writes, decoded back, and
    read by the kernels as stored."""

    def check_width(self, width: int, *, name: str) -> None:
        """Raise unless rows of ``name``, ``width`` wide, can be stored so."""
        del width, name

    @abc.abstractmethod
    def encode(self, array: mx.array) -> Encoded:
        """``array`` [sequences, heads, tokens, width] as stored."""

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

    def check_width(self, width: int, *, name: str) -> None:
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
        # The quantized kernel has no sinks. Attending over decoded rows instead
        # would decode the whole cache at every forward: slower than not
        # quantizing.
        if sinks is not None:
            raise ValueError(
                "Quantized attention has no sinks: don't quantize the keys and "
                "values of a model with sinks."
            )
        return quantized_scaled_dot_product_attention(
            queries,
            keys,
            values,
            scale=scale,
            mask=mask,
            group_size=self.group_size,
            bits=self.bits,
        )

    def scores(self, queries: mx.array, keys: Encoded) -> mx.array:
        return mx.quantized_matmul(
            queries,
            *keys,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )


@dataclasses.dataclass(frozen=True)
class EncodingPolicy:
    """Rows as they are until a sequence holds ``from_length`` tokens, then in
    ``encoding``, which stays after a rollback below the length."""

    encoding: Encoding
    from_length: int = dataclasses.field(default=0, kw_only=True)

    def __post_init__(self) -> None:
        if self.from_length < 0:
            raise ValueError(
                f"from_length can't be negative, but is {self.from_length}."
            )

    def next_encoding(self, current: Encoding, *, length: int) -> Encoding:
        """The encoding for rows stored in ``current``, once the longest
        sequence holds ``length`` tokens."""
        if length >= self.from_length:
            return self.encoding
        return current
