# Copyright © 2026 Apple Inc.

from collections.abc import Sequence
from typing import Any

import mlx.core as mx

from mlx_lm.cache.layer_cache import (
    LayerCache,
    LayerCacheHandle,
    ShapeDtype,
    Storage,
    append_zeros,
    check_array,
)

__all__ = ["StateCacheHandle", "StateCache"]


class StateStorage(Storage):
    """Arrays of a fixed shape per sequence, replaced whole at every forward."""

    def __init__(self, *, states: Sequence[ShapeDtype]):
        super().__init__()
        if not states:
            raise ValueError("A state storage keeps at least one state.")
        self._states = [mx.zeros((0, *state.shape), state.dtype) for state in states]

    def allocate_sequences(self, num_sequences: int) -> None:
        self._states = [
            append_zeros(state, num_sequences, axis=0) for state in self._states
        ]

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
            shape = (1, *state.shape[1:])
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

    def replace_state(self, index: int, value: mx.array) -> None:
        """Replace state ``index`` for every sequence."""
        state = self._states[index]
        check_array(value, name=f"state {index}", shape=state.shape, dtype=state.dtype)
        # A copy if value views a bigger array, which the state would keep alive.
        self._states[index] = mx.contiguous(value)

    def depends_on(self, *arrays: mx.array) -> None:
        self._states[0] = mx.depends(self._states[0], list(arrays))

    @property
    def max_rollback(self) -> int:
        return 0

    @property
    def state(self) -> tuple[mx.array, ...]:
        return tuple(self._states)


class StateCacheHandle(LayerCacheHandle):
    """A forward's view of a state storage: its states by index, as they were
    when the forward began. A write replaces the stored state; a recompute of
    the forward, as gradient checkpointing does, reads the same states."""

    # For models written for the old caches.
    lengths = None
    left_padding = None

    def __init__(self, storage: StateStorage, *, offset: mx.array):
        super().__init__()
        self._storage = storage
        self._states = storage.state
        self._offset = offset

    def __getitem__(self, index: int) -> mx.array:
        return self._states[index]

    def __setitem__(self, index: int, value: mx.array) -> None:
        self._storage.replace_state(index, value)

    def depends_on(self, *arrays: mx.array) -> None:
        self._storage.depends_on(*arrays)

    def advance(self, num_tokens: int) -> None:
        # For models written for the old caches: states advance as replaced.
        del num_tokens

    @property
    def offset(self) -> mx.array:
        return self._offset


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
        del starts, num_tokens, positions
        return StateCacheHandle(self._storage, offset=offset)

    @property
    def storage(self) -> StateStorage:
        return self._storage
