# Copyright © 2026 Apple Inc.

from typing import Sequence

import mlx.core as mx

from mlx_lm.cache.layer_cache import (
    LayerCache,
    LayerCacheHandle,
    ShapeDtype,
    Storage,
    check_array,
)

__all__ = ["StateStorage", "StateCacheHandle", "StateCache"]


class StateStorage(Storage):
    """Arrays of a fixed shape per sequence, replaced whole at every forward."""

    def __init__(self, *, states: Sequence[ShapeDtype]):
        super().__init__()
        self._shapes = tuple(tuple(state.shape) for state in states)
        self._states = [mx.zeros((0, *state.shape), state.dtype) for state in states]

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

    def keep_sequences(self, sequences: tuple[int, ...]) -> None:
        indices = mx.array(sequences, dtype=mx.int32)
        self._states = [state[indices] for state in self._states]

    def read_sequence(self, sequence: int, *, length: int) -> tuple[mx.array, ...]:
        del length
        # Copies, not views: a view kept elsewhere holds every sequence's states.
        index = mx.array([sequence])
        return tuple(mx.take(state, index, axis=0) for state in self._states)

    def write_sequence(
        self, sequence: int, *, contents: tuple[mx.array, ...], length: int
    ) -> None:
        del length
        if not isinstance(contents, tuple) or len(contents) != len(self._states):
            raise ValueError(
                f"A state storage takes a tuple of its {len(self._states)} states."
            )
        for index, (state, part) in enumerate(zip(self._states, contents, strict=True)):
            shape = (1, *self._shapes[index])
            check_array(part, name=f"state {index}", shape=shape, dtype=state.dtype)
            state[sequence : sequence + 1] = part

    def read(self, index: int) -> mx.array:
        return self._states[index]

    def write(self, index: int, *, value: mx.array) -> None:
        state = self._states[index]
        check_array(value, name="state", shape=state.shape, dtype=state.dtype)

        self._states[index] = value

    def depends_on(self, *arrays: mx.array) -> None:
        self._states[0] = mx.depends(self._states[0], list(arrays))

    @property
    def max_rollback(self) -> int:
        return 0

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

    def __getitem__(self, index: int) -> mx.array:
        return self._storage.read(index)

    def __setitem__(self, index: int, value: mx.array) -> None:
        self._storage.write(index, value=value)

    def depends_on(self, *arrays: mx.array) -> None:
        self._storage.depends_on(*arrays)

    def advance(self, num_tokens: int) -> None:
        del num_tokens


class StateCache(LayerCache):
    """Arrays a layer replaces at every forward, such as GDN states."""

    def __init__(self, states: Sequence[ShapeDtype]):
        super().__init__()
        self._storage = StateStorage(states=states)

    @property
    def storages(self) -> tuple[Storage, ...]:
        return (self._storage,)

    def handle(self, *, starts: tuple[int, ...], num_tokens: int) -> StateCacheHandle:
        del num_tokens
        return StateCacheHandle(self._storage, starts=starts)
