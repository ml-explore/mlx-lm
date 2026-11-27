# Copyright © 2026 Apple Inc.

import dataclasses

from mlx_lm.cache.kv.encodings import Encoding

__all__ = ["EncodingPolicy"]


@dataclasses.dataclass(frozen=True)
class EncodingPolicy:
    """How a token storage's rows go from one encoding to the next: as they are
    until a sequence holds ``from_length`` tokens, then in ``encoding``, which
    stays after a rollback below the length. From 0, always ``encoding``;
    ``from_length`` is legacy's ``quantized_kv_start``."""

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
