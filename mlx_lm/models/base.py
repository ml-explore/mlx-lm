# Copyright © 2023 Apple Inc.

import collections.abc
import inspect
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.cache import KVCache, LayerEntry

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
    of its arguments, set in the class body: ``model_args = ModelArgs``."""

    model_args: type[BaseModelArgs]

    def layer_caches(
        self,
        max_rollback: int = 0,
        *,
        kv: collections.abc.Callable[..., KVCache] = KVCache,
    ) -> list[LayerEntry]:
        """A cache per layer from the config, made by ``kv``, which picks the
        layout and encoding of keys and values. Models with other caches
        override this and pass ``kv`` on."""
        args = self.args
        num_heads = getattr(args, "num_key_value_heads", None)
        if num_heads is None:
            num_heads = args.num_attention_heads

        head_dim = getattr(args, "head_dim", None)
        if head_dim is None:
            head_dim = args.hidden_size // args.num_attention_heads

        layer_types = getattr(args, "layer_types", None)
        if layer_types is None:
            layer_types = ["full_attention"] * args.num_hidden_layers

        dtype = self._activation_dtype()
        caches = []
        for layer_type in layer_types:
            window = None
            if layer_type == "sliding_attention":
                window = args.sliding_window
            caches.append(
                kv(
                    num_heads=num_heads,
                    key_dim=head_dim,
                    dtype=dtype,
                    window=window,
                    max_rollback=max_rollback,
                )
            )
        return caches

    def _activation_dtype(self) -> mx.Dtype:
        for _, module in self.named_modules():
            if isinstance(module, nn.QuantizedEmbedding):
                return module.scales.dtype
            if isinstance(module, nn.Embedding):
                return module.weight.dtype
        raise ValueError("The model has no embedding to take the dtype from.")
