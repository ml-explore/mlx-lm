# Copyright © 2026 Apple Inc.

"""The caches of a model for a batch of rows."""

from collections.abc import Sequence
from typing import Any

import mlx.core as mx

from .layers import Forward, LayerCache

# The caches of one layer: one, or a tuple of them.
LayerEntry = LayerCache | tuple[LayerCache, ...]


class ModelCache:
    """The caches of a model for a batch of rows.

    Rows are indices in [0, num_rows). ``begin(n)`` starts a forward that adds n
    tokens to every row, or to one row, and returns the handles to pass to the
    model. Every forward is final as written. ``rollback(counts)`` drops the
    last tokens of the rows again, as far back as every layer allows.
    """

    def __init__(self, layers: Sequence[LayerEntry]):
        self.layers = list(layers)
        self._caches: list[LayerCache] = []
        for entry in self.layers:
            if isinstance(entry, tuple):
                self._caches.extend(entry)
            else:
                self._caches.append(entry)
        # The tokens each row holds, and the most it has held.
        self.lengths: list[int] = []
        self._longest: list[int] = []

    @property
    def num_rows(self) -> int:
        return len(self.lengths)

    # Rows.

    def add_row(self) -> int:
        """Add an empty row after the others and return its index."""
        row = self.num_rows
        for cache in self._caches:
            cache.add_row(row)
        self.lengths.append(0)
        self._longest.append(0)
        return row

    def remove_rows(self, rows: Sequence[int]) -> list[int]:
        """Remove rows; the last rows move into the gaps. Return the old index of
        each remaining row."""
        order = list(range(self.num_rows))
        for row in sorted(set(rows), reverse=True):
            order[row] = order[-1]
            order.pop()
        for cache in self._caches:
            cache.keep_rows(order)
        self.lengths = [self.lengths[old] for old in order]
        self._longest = [self._longest[old] for old in order]
        return order

    # Forwards.

    def begin(self, num_tokens: int, row: int | None = None) -> list[Any]:
        """Start a forward that adds ``num_tokens`` tokens to every row, or to
        ``row``. Return the handles to pass to the model: one per layer, or a
        tuple for a layer with several caches."""
        if num_tokens < 1:
            raise ValueError(f"A forward adds at least 1 token, not {num_tokens}.")
        if row is None:
            rows = range(self.num_rows)
        elif 0 <= row < self.num_rows:
            rows = range(row, row + 1)
        else:
            raise ValueError(f"The cache has no row {row}.")
        if len(rows) == 0:
            raise ValueError("The cache has no rows.")
        starts = tuple(self.lengths[b] for b in rows)
        forward = Forward(
            slice(rows.start, rows.stop), starts, num_tokens, mx.array(starts)
        )
        handles: list[Any] = []
        for entry in self.layers:
            if isinstance(entry, tuple):
                handles.append(tuple(cache.begin(forward) for cache in entry))
            else:
                handles.append(entry.begin(forward))
        for b in rows:
            self.lengths[b] += num_tokens
            self._longest[b] = max(self._longest[b], self.lengths[b])
        return handles

    def rollback(self, num_tokens: Sequence[int]) -> None:
        """Drop the last ``num_tokens[b]`` tokens of each row b. Every layer
        checks first, and only then the lengths change, so a refused rollback
        changes nothing."""
        if len(num_tokens) != self.num_rows:
            raise ValueError(f"Give one count for each of the {self.num_rows} rows.")
        for b, (n, length) in enumerate(zip(num_tokens, self.lengths)):
            if not 0 <= n <= length:
                raise ValueError(f"Row {b} holds {length} tokens; it cannot drop {n}.")
        new_lengths = [length - n for length, n in zip(self.lengths, num_tokens)]
        for cache in self._caches:
            cache.check_rollback(self.lengths, new_lengths, self._longest)
        self.lengths = new_lengths

    @property
    def nbytes(self) -> int:
        return sum(cache.nbytes for cache in self._caches)
