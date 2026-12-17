# Copyright © 2026 Apple Inc.

from typing import Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.distributed import shard_inplace, shard_linear

from mlx_lm.cache import ModelCacheHandle
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models import cache as legacy_cache
from mlx_lm.models.base import BaseModel
from mlx_lm.models.step3p5 import checkpoint
from mlx_lm.models.step3p5.config import ModelArgs
from mlx_lm.models.step3p5.layers import Step3p5DecoderLayer, Step3p5MLP

__all__ = [
    "Model",
    "Step3p5Model",
]


class Step3p5Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.vocab_size = args.vocab_size
        self.num_layers = args.num_hidden_layers

        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            Step3p5DecoderLayer(args, layer_idx)
            for layer_idx in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

        self._swa_idx = next(
            (i for i, l in enumerate(self.layers) if l.is_sliding), None
        )
        self._full_idx = next(
            (i for i, l in enumerate(self.layers) if not l.is_sliding), None
        )

    def __call__(self, inputs: mx.array, *, cache: ModelCacheHandle) -> mx.array:
        h = self.embed_tokens(inputs)

        full_mask = None
        swa_mask = None

        if self._full_idx is not None:
            full_mask = create_attention_mask(h, cache[self._full_idx])

        if self._swa_idx is not None:
            swa_mask = create_attention_mask(
                h, cache[self._swa_idx], window_size=self.args.sliding_window
            )

        for layer, c in zip(self.layers, cache):
            mask = swa_mask if layer.is_sliding else full_mask
            h = layer(h, mask=mask, cache=c)

        return self.norm(h)


class Model(BaseModel):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Step3p5Model(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self, inputs: mx.array, *, cache: ModelCacheHandle | None = None
    ) -> mx.array:
        if cache is None:
            cache = self.transient_cache(inputs)
        out = self.model(inputs, cache=cache)
        return self.lm_head(out)

    def sanitize(self, weights):
        return checkpoint.sanitize(self, weights)

    @property
    def cast_predicate(self):
        def predicate(k):
            return "router_bias" not in k

        return predicate

    @property
    def quant_predicate(self):
        def predicate(path, _):
            if "mlp.gate.gate" in path:
                return {"group_size": 64, "bits": 8}
            return True

        return predicate

    def shard(self, group: Optional[mx.distributed.Group] = None):
        group = group or mx.distributed.init()
        N = group.size()

        for layer in self.model.layers:
            layer.self_attn.q_proj = shard_linear(
                layer.self_attn.q_proj, "all-to-sharded", group=group
            )
            layer.self_attn.k_proj = shard_linear(
                layer.self_attn.k_proj, "all-to-sharded", group=group
            )
            layer.self_attn.v_proj = shard_linear(
                layer.self_attn.v_proj, "all-to-sharded", group=group
            )
            layer.self_attn.o_proj = shard_linear(
                layer.self_attn.o_proj, "sharded-to-all", group=group
            )
            layer.self_attn.num_heads //= N
            layer.self_attn.num_kv_heads //= N

            if layer.self_attn.use_head_wise_attn_gate:
                layer.self_attn.g_proj = shard_linear(
                    layer.self_attn.g_proj, "all-to-sharded", group=group
                )

            if isinstance(layer.mlp, Step3p5MLP):
                layer.mlp.gate_proj = shard_linear(
                    layer.mlp.gate_proj, "all-to-sharded", group=group
                )
                layer.mlp.up_proj = shard_linear(
                    layer.mlp.up_proj, "all-to-sharded", group=group
                )
                layer.mlp.down_proj = shard_linear(
                    layer.mlp.down_proj, "sharded-to-all", group=group
                )
            else:
                layer.mlp.sharding_group = group
                shard_inplace(
                    layer.mlp.share_expert.gate_proj, "all-to-sharded", group=group
                )
                shard_inplace(
                    layer.mlp.share_expert.up_proj, "all-to-sharded", group=group
                )
                shard_inplace(
                    layer.mlp.share_expert.down_proj, "sharded-to-all", group=group
                )
                shard_inplace(
                    layer.mlp.switch_mlp.gate_proj, "all-to-sharded", group=group
                )
                shard_inplace(
                    layer.mlp.switch_mlp.up_proj, "all-to-sharded", group=group
                )
                shard_inplace(
                    layer.mlp.switch_mlp.down_proj, "sharded-to-all", group=group
                )

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return [
            (
                legacy_cache.RotatingKVCache(max_size=self.args.sliding_window)
                if layer.is_sliding
                else legacy_cache.KVCache()
            )
            for layer in self.layers
        ]
