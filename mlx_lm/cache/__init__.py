# Copyright © 2026 Apple Inc.

"""The cache of a model for a batch of rows.

A ``ModelCache`` holds the model's layer caches, from
``model.layer_caches(max_rollback)``: a ``KVCache`` or ``StateCache`` per entry,
or a plug-in's own ``LayerCache``. ``cache.begin(n)`` starts a forward and
returns the handles the model uses during it. Every forward is final as written;
``cache.rollback(counts)`` drops rejected draft tokens.
"""

from .cache import ModelCache
from .layers import Forward, KVCache, KVHandle, LayerCache, StateCache, StateHandle

__all__ = [
    "Forward",
    "KVCache",
    "KVHandle",
    "LayerCache",
    "ModelCache",
    "StateCache",
    "StateHandle",
]
