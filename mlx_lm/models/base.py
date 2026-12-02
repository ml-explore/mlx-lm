# Copyright © 2023 Apple Inc.

import collections
import inspect
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from mlx_lm.cache import (
    DenseTokenStorage,
    LayerEntry,
    ModelCache,
    ModelCacheHandle,
    TokenStorageFactory,
    TransientTokenStorage,
)

__all__ = [
    "BaseModel",
    "BaseModelArgs",
]


@dataclass
class BaseModelArgs:
    @classmethod
    def from_dict(cls, params):
        return cls(
            **{
                k: v
                for k, v in params.items()
                if k in inspect.signature(cls).parameters
            }
        )


class BaseModel(nn.Module):
    """The base of every model, built-in or plug-in. ``model_args`` is the class
    of its arguments, set in the class body: ``model_args = ModelArgs``.

    Its ``__call__`` takes the inputs [sequences, tokens] positionally and the
    rest by keyword: ``model(inputs, cache=cache, input_embeddings=...)``. Given
    no cache, it runs on ``self.transient_cache``. Every module below
    that takes a cache follows the same rule: its data positionally, then
    ``cache`` and the rest by keyword."""

    model_args: type[BaseModelArgs]

    def create_cache(
        self, *, token_storage: TokenStorageFactory = DenseTokenStorage
    ) -> ModelCache:
        """An empty cache for this model's layers, with token storages from
        ``token_storage``: dense, with no rollback room, by default."""
        layers = self.layer_caches(
            dtype=self.compute_dtype, token_storage=token_storage
        )
        return ModelCache(layers)

    def transient_cache(
        self, inputs: mx.array | None, *, input_embeddings: mx.array | None = None
    ) -> ModelCacheHandle:
        """The cache a forward of ``input_embeddings``, if given, or ``inputs``
        [sequences, tokens, ...] runs on when given none: storage for that one
        forward, which keeps nothing."""
        batch = input_embeddings if input_embeddings is not None else inputs
        num_sequences, num_tokens = batch.shape[:2]
        dtype = self.compute_dtype
        # Embeddings of another float dtype make the forward compute in float32.
        if mx.issubdtype(batch.dtype, mx.floating) and batch.dtype != dtype:
            dtype = mx.float32
        layers = self.layer_caches(dtype=dtype, token_storage=TransientTokenStorage)
        cache = ModelCache(layers)
        cache.allocate_sequences(num_sequences=num_sequences)
        return cache.allocate_tokens(num_tokens=num_tokens)

    def layer_caches(
        self, *, dtype: mx.Dtype, token_storage: TokenStorageFactory
    ) -> list[LayerEntry]:
        """A cache for each of ``self.layers``, the one its ``layer_cache``
        gives, for a model computing in ``dtype``, usually ``compute_dtype``.
        Models whose forward pairs caches with layers differently override
        this."""
        return [
            layer.layer_cache(dtype=dtype, token_storage=token_storage)
            for layer in self.layers
        ]

    @property
    def compute_dtype(self) -> mx.Dtype:
        """The dtype the model computes in: what its token embedding outputs."""
        token_ids = mx.zeros((1,), dtype=mx.uint32)
        return self._token_embedding()(token_ids).dtype

    def _token_embedding(self) -> nn.Module:
        """The shallowest embedding, the first in definition order."""
        modules = collections.deque([self])
        while modules:
            module = modules.popleft()
            if isinstance(module, (nn.Embedding, nn.QuantizedEmbedding)):
                return module

            # Pipeline stages keep None in place of the other stages' layers.
            children = tree_flatten(
                module.children(), is_leaf=lambda value: isinstance(value, nn.Module)
            )
            for _, child in children:
                if isinstance(child, nn.Module):
                    modules.append(child)
        raise ValueError("The model has no token embedding to take the dtype from.")
