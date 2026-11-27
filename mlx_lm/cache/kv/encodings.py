# Copyright © 2026 Apple Inc.

import abc
import dataclasses
from typing import Generic, TypeVar

import mlx.core as mx

__all__ = ["Encoded", "Encoding", "IdentityEncoding", "QuantizedEncoding"]

Encoded = TypeVar("Encoded", mx.array, tuple[mx.array, ...])


class Encoding(abc.ABC, Generic[Encoded]):
    """How keys or values are stored: encoded from the arrays a layer writes,
    and decoded back."""

    @abc.abstractmethod
    def encode(self, array: mx.array) -> Encoded:
        """``array`` [sequences, heads, tokens, width] as stored: an array, or a
        tuple of them, each with the tokens on the same axis."""

    @abc.abstractmethod
    def decode(self, encoded: Encoded) -> mx.array:
        """The array ``encode`` stored, as closely as the encoding keeps it."""


@dataclasses.dataclass(frozen=True)
class IdentityEncoding(Encoding[mx.array]):
    """Keys and values as written, in the layer's dtype."""

    def encode(self, array: mx.array) -> mx.array:
        return array

    def decode(self, encoded: mx.array) -> mx.array:
        return encoded


@dataclasses.dataclass(frozen=True, kw_only=True)
class QuantizedEncoding(Encoding[tuple[mx.array, ...]]):
    """``mx.quantize`` per token, in groups along the head dimension: the packed
    values, then the scales and biases."""

    bits: int = 8
    group_size: int = 64

    def encode(self, array: mx.array) -> tuple[mx.array, ...]:
        return tuple(mx.quantize(array, group_size=self.group_size, bits=self.bits))

    def decode(self, encoded: tuple[mx.array, ...]) -> mx.array:
        return mx.dequantize(*encoded, group_size=self.group_size, bits=self.bits)
