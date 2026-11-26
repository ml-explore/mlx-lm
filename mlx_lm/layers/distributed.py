# Copyright © 2025 Apple Inc.

import mlx.core as mx

from mlx_lm.cache import LayerCacheHandle

__all__ = [
    "PipelineMixin",
    "gather_last_axis",
]


def gather_last_axis(x: mx.array, group: mx.distributed.Group) -> mx.array:
    """Gather the last axis of ``x``, which is split across ``group``."""
    n, size = group.size(), x.shape[-1]
    parts = mx.distributed.all_gather(x.reshape(-1, size), group=group)
    # (ranks * rows, size) to (rows, ranks * size), in rank order.
    parts = parts.reshape(n, -1, size).transpose(1, 0, 2)
    return parts.reshape(*x.shape[:-1], n * size)


class PipelineMixin:
    def __init__(self):
        super().__init__()
        self.pipeline_rank = 0
        self.pipeline_size = 1
        self.start_idx = 0
        self.end_idx = None

    @property
    def pipeline_layers(self):
        return self.layers[self.start_idx : self.end_idx]

    def pipeline(self, group, split=None):
        # Split layers in reverse so rank=0 gets the last layers and
        # rank=pipeline_size-1 gets the first
        self.pipeline_rank = group.rank()
        self.pipeline_size = group.size()
        if split is None:
            # Even split; the low ranks get the extra layers.
            base, extra = divmod(len(self.layers), self.pipeline_size)
            split = [base + (1 if r < extra else 0) for r in range(self.pipeline_size)]
        if len(split) != self.pipeline_size:
            raise ValueError(
                f"split has {len(split)} entries for group size {self.pipeline_size}"
            )
        if any(s <= 0 for s in split) or sum(split) != len(self.layers):
            raise ValueError(
                f"split {split} must be positive and sum to {len(self.layers)} layers"
            )
        # Rank r runs the layers after the layers of ranks r+1 ... size-1.
        self.start_idx = sum(split[self.pipeline_rank + 1 :])
        self.end_idx = self.start_idx + split[self.pipeline_rank]
        self.layers = self.layers[: self.end_idx]
        # Keep the layer numbers the same for model loading
        self.layers[: self.start_idx] = [None] * self.start_idx

    def pipeline_receive(self, hidden: mx.array) -> mx.array:
        """The hidden states from the rank that runs the layers before this
        rank's. The last rank, which runs the first layers, keeps its own."""
        if self.pipeline_rank < self.pipeline_size - 1:
            return mx.distributed.recv_like(hidden, self.pipeline_rank + 1)
        return hidden

    def pipeline_send(
        self, hidden: mx.array, *, cache: LayerCacheHandle | None
    ) -> mx.array:
        """Send the hidden states to the rank that runs the next layers, and
        return the hidden states of the last layers on every rank. The send is
        tied to ``cache``, so a prefill that evaluates only the cache sends."""
        if self.pipeline_rank > 0:
            hidden = mx.distributed.send(hidden, self.pipeline_rank - 1)
            if cache is not None:
                cache.depends_on(hidden)

        if self.pipeline_size > 1:
            hidden = mx.distributed.all_gather(hidden)[: hidden.shape[0]]
        return hidden
