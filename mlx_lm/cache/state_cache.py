# Copyright © 2026 Apple Inc.

from typing import TYPE_CHECKING, Sequence

import mlx.core as mx

from mlx_lm.cache.layer_cache import (
    LayerCache,
    LayerCacheHandle,
    Storage,
    check_array,
)

if TYPE_CHECKING:
    from mlx_lm.cache.allocators import Allocator

__all__ = ["StateStorage", "StateCacheHandle", "StateCache"]


class StateStorage(Storage):
    """Arrays of a fixed shape per sequence, replaced whole at every forward.
    No rollback until replay."""

    def __init__(
        self,
        *,
        shapes: Sequence[tuple[int, ...]],
        dtypes: Sequence[mx.Dtype],
    ):
        super().__init__()
        self._shapes = tuple(tuple(shape) for shape in shapes)
        self._states = [
            mx.zeros((0, *shape), dtype)
            for shape, dtype in zip(self._shapes, dtypes, strict=True)
        ]

    def allocate_sequences(self, num_sequences: int) -> None:
        states = []
        for state, shape in zip(self._states, self._shapes, strict=True):
            added = mx.zeros((num_sequences, *shape), state.dtype)
            # Concatenating onto no sequences would copy the zeros once more.
            if state.shape[0] == 0:
                states.append(added)
            else:
                states.append(mx.concatenate([state, added]))
        self._states = states

    def copy_sequences(
        self,
        *,
        source: Storage,
        sequences: tuple[int, ...],
        lengths: tuple[int, ...],
    ) -> None:
        del lengths
        if not isinstance(source, StateStorage):
            raise ValueError(
                f"Cannot copy a {type(source).__name__} into a StateStorage."
            )
        count = len(sequences)
        if count == 0:
            return

        # One gather per state, into the last sequences.
        indices = mx.array(sequences, dtype=mx.int32)
        for index, (state, source_state) in enumerate(
            zip(self._states, source._states, strict=True)
        ):
            part = source_state[indices]
            shape = (count, *self._shapes[index])
            check_array(f"state {index}", part, shape=shape, dtype=state.dtype)
            state[-count:] = part

    def read(self, index: int) -> mx.array:
        return self._states[index]

    def write(self, index: int, value: mx.array) -> None:
        state = self._states[index]
        check_array(
            f"state {index}", value, shape=tuple(state.shape), dtype=state.dtype
        )

        self._states[index] = value

    def depends_on(self, array: mx.array | tuple[mx.array, ...]) -> None:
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


class StateCacheHandle(LayerCacheHandle):
    # For models written for the old caches.
    lengths = None
    left_padding = None

    def __init__(self, storage: StateStorage, *, starts: tuple[int, ...]):
        super().__init__()
        self._storage = storage
        self._starts = starts

    @property
    def offset(self) -> mx.array:
        return mx.array(self._starts)

    @property
    def starts(self) -> tuple[int, ...]:
        return self._starts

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
        return self._storage.read(index)

    def __setitem__(self, index: int, value: mx.array) -> None:
        self._storage.write(index, value)

    def depends_on(self, array: mx.array | tuple[mx.array, ...]) -> None:
        self._storage.depends_on(array)

    def advance(self, num_tokens: int) -> None:
        del num_tokens


class StateCache(LayerCache):
    """Arrays a layer replaces at every forward, such as GDN states, given by
    their shapes per sequence. No rollback until replay."""

    def __init__(
        self,
        shapes: Sequence[tuple[int, ...]],
        dtypes: Sequence[mx.Dtype],
        *,
        allocator: "Allocator",
    ):
        super().__init__()
        self._storage = allocator.state_storage(shapes=shapes, dtypes=dtypes)

    @property
    def storages(self) -> tuple[Storage, ...]:
        return (self._storage,)

    def handle(self, *, starts: tuple[int, ...], num_tokens: int) -> StateCacheHandle:
        del num_tokens
        return StateCacheHandle(self._storage, starts=starts)
