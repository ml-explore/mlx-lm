# Copyright © 2026 Apple Inc.

import abc
import dataclasses
from typing import Generic, TypeVar

import mlx.core as mx

from mlx_lm.cache.layer_cache import Mask
from mlx_lm.layers.attention import quantized_scaled_dot_product_attention

__all__ = ["Encoded", "Encoding", "FullPrecisionEncoding", "QuantizedEncoding"]

Encoded = TypeVar("Encoded", mx.array, tuple[mx.array, ...])


class Encoding(abc.ABC, Generic[Encoded]):
    """How keys or values are stored, and how attention reads them."""

    @abc.abstractmethod
    def encode(self, array: mx.array) -> Encoded:
        """``array`` [sequences, heads, tokens, width] as stored: an array, or a
        tuple of them, each with the tokens on the same axis."""

    @abc.abstractmethod
    def attention(
        self,
        queries: mx.array,
        keys: Encoded,
        values: Encoded,
        *,
        scale: float,
        mask: Mask,
        sinks: mx.array | None = None,
    ) -> mx.array: ...


@dataclasses.dataclass(frozen=True)
class FullPrecisionEncoding(Encoding[mx.array]):
    """Keys and values as they are."""

    def encode(self, array: mx.array) -> mx.array:
        return array

    def attention(
        self,
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        *,
        scale: float,
        mask: Mask,
        sinks: mx.array | None = None,
    ) -> mx.array:
        return mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=scale, mask=mask, sinks=sinks
        )


@dataclasses.dataclass(frozen=True, kw_only=True)
class QuantizedEncoding(Encoding[tuple[mx.array, ...]]):
    """``mx.quantize`` per token, in groups along the head dimension: the packed
    values, then the scales and biases."""

    bits: int = 8
    group_size: int = 64

    def encode(self, array: mx.array) -> tuple[mx.array, ...]:
        return tuple(mx.quantize(array, group_size=self.group_size, bits=self.bits))

    def attention(
        self,
        queries: mx.array,
        keys: tuple[mx.array, ...],
        values: tuple[mx.array, ...],
        *,
        scale: float,
        mask: Mask,
        sinks: mx.array | None = None,
    ) -> mx.array:
        if sinks is not None:
            raise ValueError("Quantized attention does not support attention sinks.")
        return quantized_scaled_dot_product_attention(
            queries,
            keys,
            values,
            scale=scale,
            mask=mask,
            group_size=self.group_size,
            bits=self.bits,
        )
