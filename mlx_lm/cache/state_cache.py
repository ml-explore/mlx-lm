# Copyright © 2026 Apple Inc.

from typing import Any, Sequence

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
        if not states:
            raise ValueError("A state storage keeps at least one state.")
        self._shapes = tuple(tuple(state.shape) for state in states)
        self._states = [mx.zeros((0, *state.shape), state.dtype) for state in states]

    def allocate_sequences(self, num_sequences: int) -> None:
        states = []
        for state, shape in zip(self._states, self._shapes, strict=True):
            added = mx.zeros((num_sequences, *shape), state.dtype)
            if state.shape[0] == 0:
                states.append(added)
            else:
                states.append(mx.concatenate([state, added]))
        self._states = states

    def keep_sequences(self, sequences: tuple[int, ...]) -> None:
        indices = mx.array(sequences, dtype=mx.int32)
        self._states = [state[indices] for state in self._states]

    def read_sequence(
        self, sequence: int, *, length: int, longest: int
    ) -> tuple[mx.array, ...]:
        del length, longest
        # Copies, not views: a view kept elsewhere holds every sequence's states.
        index = mx.array([sequence])
        return tuple(mx.take(state, index, axis=0) for state in self._states)

    def check_sequence(self, contents: Any, *, length: int, longest: int) -> None:
        del length, longest
        if not isinstance(contents, tuple) or len(contents) != len(self._states):
            raise ValueError(
                f"A state storage takes a tuple of its {len(self._states)} states."
            )
        for index, (state, part) in enumerate(zip(self._states, contents, strict=True)):
            shape = (1, *self._shapes[index])
            check_array(part, name=f"state {index}", shape=shape, dtype=state.dtype)

    def write_sequence(
        self,
        sequence: int,
        *,
        contents: tuple[mx.array, ...],
        length: int,
        longest: int,
    ) -> None:
        self.check_sequence(contents, length=length, longest=longest)
        for state, part in zip(self._states, contents, strict=True):
            state[sequence : sequence + 1] = part

    def depends_on(self, *arrays: mx.array) -> None:
        self._states[0] = mx.depends(self._states[0], list(arrays))

    @property
    def states(self) -> list[mx.array]:
        """Every sequence's states, which a forward's handle reads and replaces."""
        return self._states

    @property
    def max_rollback(self) -> int:
        return 0

    @property
    def state(self) -> tuple[mx.array, ...]:
        return tuple(self._states)


class StateCacheHandle(LayerCacheHandle):
    """A forward's view of a state storage: its states by index."""

    # For models written for the old caches.
    lengths = None
    left_padding = None

    def __init__(
        self, storage: StateStorage, *, starts: tuple[int, ...], offset: mx.array
    ):
        super().__init__()
        self._storage = storage
        self._starts = starts
        self._offset = offset

    def __getitem__(self, index: int) -> mx.array:
        return self._storage.states[index]

    def __setitem__(self, index: int, value: mx.array) -> None:
        states = self._storage.states
        state = states[index]
        check_array(value, name="state", shape=state.shape, dtype=state.dtype)
        states[index] = value

    def depends_on(self, *arrays: mx.array) -> None:
        self._storage.depends_on(*arrays)

    def advance(self, num_tokens: int) -> None:
        # For models written for the old caches: states advance as replaced.
        del num_tokens

    @property
    def offset(self) -> mx.array:
        return self._offset

    @property
    def starts(self) -> tuple[int, ...]:
        return self._starts


class StateCache(LayerCache):
    """Arrays a layer replaces at every forward, such as GDN states."""

    def __init__(self, states: Sequence[ShapeDtype]):
        super().__init__()
        self._storage = StateStorage(states=states)

    def handle(
        self,
        *,
        starts: tuple[int, ...],
        num_tokens: int,
        offset: mx.array,
        positions: mx.array,
    ) -> StateCacheHandle:
        del num_tokens, positions
        return StateCacheHandle(self._storage, starts=starts, offset=offset)

    @property
    def storage(self) -> StateStorage:
        return self._storage
