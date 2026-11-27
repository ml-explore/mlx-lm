# Copyright © 2026 Apple Inc.

import abc
import dataclasses

from mlx_lm.cache.kv.encodings import Encoding

__all__ = ["StorageUsage", "EncodingPolicy", "StaticEncodingPolicy", "EncodeFrom"]


@dataclasses.dataclass(frozen=True, kw_only=True)
class StorageUsage:
    """What a token storage holds when it asks its policy: its longest sequence,
    with the write or copy at hand, and its bytes."""

    length: int
    nbytes: int


class EncodingPolicy(abc.ABC):
    """How a token storage's rows go from one encoding to the next. The storage
    asks before every write and copy, and converts when the answer changes."""

    @abc.abstractmethod
    def next_encoding(self, current: Encoding, *, usage: StorageUsage) -> Encoding:
        """The encoding for rows stored in ``current``, in a storage that holds
        ``usage``."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class StaticEncodingPolicy(EncodingPolicy):
    """Always ``encoding``."""

    encoding: Encoding

    def next_encoding(self, current: Encoding, *, usage: StorageUsage) -> Encoding:
        del current, usage
        return self.encoding


@dataclasses.dataclass(frozen=True, kw_only=True)
class EncodeFrom(EncodingPolicy):
    """Rows stay as they are until a sequence holds ``length`` tokens, then go
    to ``encoding``: legacy's ``quantized_kv_start``, as new storage starts from
    the identity. A rollback below ``length`` leaves them in ``encoding``."""

    length: int
    encoding: Encoding

    def __post_init__(self) -> None:
        if self.length < 0:
            raise ValueError(f"length can't be negative, but is {self.length}.")

    def next_encoding(self, current: Encoding, *, usage: StorageUsage) -> Encoding:
        if usage.length >= self.length:
            return self.encoding
        return current
