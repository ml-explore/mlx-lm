# Copyright © 2025 Apple Inc.

import collections.abc
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.cache import KVCache, LayerEntry, StateCache
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.distributed import PipelineMixin
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models import cache as legacy_cache
from mlx_lm.models.base import BaseModel
from mlx_lm.models.qwen3_next import checkpoint
from mlx_lm.models.qwen3_next.config import ModelArgs
from mlx_lm.models.qwen3_next.layers import Qwen3NextDecoderLayer

__all__ = [
    "Model",
    "Qwen3NextModel",
]


class Qwen3NextModel(PipelineMixin, nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            Qwen3NextDecoderLayer(args=args, layer_idx=i)
            for i in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.ssm_idx = 0
        self.fa_idx = args.full_attention_interval - 1

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Any] = None,
    ) -> mx.array:
        hidden_states = self.embed_tokens(inputs)

        pipeline_rank = self.pipeline_rank
        pipeline_size = self.pipeline_size

        if cache is None:
            cache = [None] * len(self.pipeline_layers)

        fa_mask = None
        ssm_mask = None
        if self.fa_idx is not None:
            fa_mask = create_attention_mask(hidden_states, cache[self.fa_idx])
        if self.ssm_idx is not None:
            ssm_mask = create_ssm_mask(hidden_states, cache[self.ssm_idx])

        # Receive from the previous process in the pipeline
        if pipeline_rank < pipeline_size - 1:
            hidden_states = mx.distributed.recv_like(hidden_states, (pipeline_rank + 1))

        for layer, c in zip(self.pipeline_layers, cache):
            mask = ssm_mask if layer.is_linear else fa_mask
            hidden_states = layer(hidden_states, mask=mask, cache=c)

        # Send to the next process in the pipeline
        if pipeline_rank != 0:
            hidden_states = mx.distributed.send(
                hidden_states, (pipeline_rank - 1) % pipeline_size
            )
            if cache[-1] is not None:
                # Linear layers cache arrays instead of keys and values.
                if isinstance(cache[-1], legacy_cache.ArraysCache):
                    cache[-1][0] = mx.depends(cache[-1][0], hidden_states)
                else:
                    cache[-1].keys = mx.depends(cache[-1].keys, hidden_states)

        # Broadcast h while keeping it in the graph
        if pipeline_size > 1:
            hidden_states = mx.distributed.all_gather(hidden_states)[
                : hidden_states.shape[0]
            ]

        return self.norm(hidden_states)

    def pipeline(self, group, split=None):
        super().pipeline(group, split=split)
        # A rank always holds at least one layer, so at most one index is None.
        layers = self.pipeline_layers
        self.ssm_idx = next((e for e, l in enumerate(layers) if l.is_linear), None)
        self.fa_idx = next((e for e, l in enumerate(layers) if not l.is_linear), None)


class Model(BaseModel):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Qwen3NextModel(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[Any] = None,
    ) -> mx.array:
        out = self.model(inputs, cache)
        if self.args.tie_word_embeddings:
            out = self.model.embed_tokens.as_linear(out)
        else:
            out = self.lm_head(out)
        return out

    def sanitize(self, weights):
        return checkpoint.sanitize(self, weights)

    @property
    def quant_predicate(self):
        def predicate(path, _):
            if path.endswith("mlp.gate") or path.endswith("shared_expert_gate"):
                return {"group_size": 64, "bits": 8}
            return True

        return predicate

    @property
    def layers(self):
        return self.model.pipeline_layers

    def make_cache(self):
        return [
            legacy_cache.ArraysCache(size=2) if l.is_linear else legacy_cache.KVCache()
            for l in self.layers
        ]

    def layer_caches(
        self,
        max_rollback: int = 0,
        *,
        kv: collections.abc.Callable[..., KVCache] = KVCache,
    ) -> list[LayerEntry]:
        """Each attention layer's keys and values, and each gated-delta layer's
        conv window and recurrent state, sized by the layers themselves."""
        dtype = self._activation_dtype()

        caches: list[LayerEntry] = []
        for layer in self.layers:
            if layer.is_linear:
                mixer = layer.linear_attn
                conv_window = (mixer.conv_kernel_size - 1, mixer.conv_dim)
                recurrent_state = (
                    mixer.num_v_heads,
                    mixer.head_v_dim,
                    mixer.head_k_dim,
                )
                caches.append(
                    StateCache((conv_window, recurrent_state), (dtype, mx.float32))
                )
            else:
                attention = layer.self_attn
                caches.append(
                    kv(
                        num_heads=attention.num_key_value_heads,
                        key_dim=attention.head_dim,
                        dtype=dtype,
                        max_rollback=max_rollback,
                    )
                )
        return caches
