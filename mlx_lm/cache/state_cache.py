# Copyright © 2026 Apple Inc.

import collections.abc

import mlx.core as mx

from mlx_lm.cache.layer_cache import (
    LayerCache,
    LayerCacheHandle,
    TokenSpan,
    check_array,
)

__all__ = ["StateCacheHandle", "StateCache"]


class StateCacheHandle(LayerCacheHandle):
    # For models written for the old caches.
    lengths = None
    left_padding = None

    def __init__(self, cache: "StateCache", span: TokenSpan):
        super().__init__()
        self._cache = cache
        self._span = span

    @property
    def offset(self) -> mx.array:
        return self._span.offset

    @property
    def starts(self) -> tuple[int, ...]:
        return self._span.starts

    def make_mask(
        self,
        num_queries: int,
        *,
        return_array: bool = False,
        window_size: int | None = None,
    ) -> None:
        del num_queries, return_array, window_size
        return None

    def __getitem__(self, index: int) -> mx.array:
        return self._cache._read(index)

    def __setitem__(self, index: int, value: mx.array) -> None:
        self._cache._write(index, value)

    def depends_on(self, array: mx.array) -> None:
        self._cache._depends_on(array)

    def advance(self, num_tokens: int) -> None:
        del num_tokens


class StateCache(LayerCache):
    """Arrays a layer replaces at every forward, such as GDN states, given by
    their shapes per sequence. No rollback until replay."""

    def __init__(
        self,
        shapes: collections.abc.Sequence[tuple[int, ...]],
        dtypes: collections.abc.Sequence[mx.Dtype],
    ):
        super().__init__()
        self._shapes = tuple(tuple(shape) for shape in shapes)
        self._states = [
            mx.zeros((0, *shape), dtype)
            for shape, dtype in zip(self._shapes, dtypes, strict=True)
        ]

    def allocate_sequence(self) -> None:
        self._states = [
            mx.concatenate([state, mx.zeros((1, *shape), state.dtype)])
            for state, shape in zip(self._states, self._shapes, strict=True)
        ]

    def copy_sequence(
        self, *, source: LayerCache, source_sequence: int, length: int
    ) -> None:
        del length
        if not isinstance(source, StateCache):
            raise ValueError(
                f"Cannot copy a {type(source).__name__} into a StateCache."
            )
        for index, (state, source_state) in enumerate(
            zip(self._states, source._states, strict=True)
        ):
            part = source_state[source_sequence : source_sequence + 1]
            shape = (1, *self._shapes[index])
            check_array(f"state {index}", part, shape=shape, dtype=state.dtype)
            state[-1:] = part

    def handle(self, span: TokenSpan) -> StateCacheHandle:
        return StateCacheHandle(self, span)

    def _read(self, index: int) -> mx.array:
        return self._states[index]

    def _write(self, index: int, value: mx.array) -> None:
        state = self._states[index]
        check_array(
            f"state {index}", value, shape=tuple(state.shape), dtype=state.dtype
        )

        self._states[index] = value

    def _depends_on(self, array: mx.array) -> None:
        """Evaluating the first state evaluates ``array`` too."""
        self._states[0] = mx.depends(self._states[0], array)

    @property
    def max_rollback(self) -> int:
        return 0

    def keep_sequences(self, sequences: tuple[int, ...]) -> None:
        indices = mx.array(sequences, dtype=mx.int32)
        self._states = [state[indices] for state in self._states]

    @property
    def state(self) -> tuple[mx.array, ...]:
        return tuple(self._states)
