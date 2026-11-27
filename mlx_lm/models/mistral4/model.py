# Copyright © 2026 Apple Inc.

from typing import Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.distributed import shard_inplace, shard_linear

from mlx_lm.cache import ModelCacheHandle
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.distributed import PipelineMixin
from mlx_lm.models.base import BaseModel
from mlx_lm.models.deepseek_v3.layers import DeepseekV3MLP
from mlx_lm.models.deepseek_v3.model import DeepseekV3Model
from mlx_lm.models.ministral3.layers import get_llama_4_attn_scale
from mlx_lm.models.mistral4 import checkpoint
from mlx_lm.models.mistral4.config import ModelArgs
from mlx_lm.models.mistral4.layers import Mistral4DecoderLayer

__all__ = [
    "Mistral4Model",
    "Model",
    "shard_layers",
]


class Mistral4Model(DeepseekV3Model, PipelineMixin, nn.Module):
    def __init__(self, args: ModelArgs):
        PipelineMixin.__init__(self)
        self.args = args
        self.vocab_size = args.vocab_size
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            Mistral4DecoderLayer(args, idx) for idx in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(
        self,
        inputs: mx.array,
        *,
        cache: ModelCacheHandle,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        h = (
            input_embeddings
            if input_embeddings is not None
            else self.embed_tokens(inputs)
        )

        offset = cache[0].offset if cache[0] is not None else 0
        # "causal" suits prefill; at L == 1 it is None, which decode wants.
        mask = create_attention_mask(h, cache[0])

        attn_scale = get_llama_4_attn_scale(
            h.shape[1],
            offset,
            self.args.rope_parameters["llama_4_scaling_beta"],
            self.args.rope_parameters["original_max_position_embeddings"],
        ).astype(h.dtype)

        h = self.pipeline_receive(h)

        for l, c in zip(self.pipeline_layers, cache):
            h = l(h, attn_scale=attn_scale, mask=mask, cache=c)

        h = self.pipeline_send(h, cache=cache[-1])

        return self.norm(h)


def shard_layers(layers, group: mx.distributed.Group):
    """Shard the decoder layers for tensor parallelism."""
    N = group.size()

    for layer in layers:
        if layer.self_attn.q_lora_rank is None:
            layer.self_attn.q_proj = shard_linear(
                layer.self_attn.q_proj, "all-to-sharded", group=group
            )
        else:
            layer.self_attn.q_b_proj = shard_linear(
                layer.self_attn.q_b_proj, "all-to-sharded", group=group
            )

        layer.self_attn.num_heads //= N
        num_heads = layer.self_attn.num_heads
        sh = group.rank() * num_heads
        eh = sh + num_heads

        def shard_heads(w):
            return w[sh:eh]

        layer.self_attn.embed_q.apply(shard_heads)
        layer.self_attn.unembed_out.apply(shard_heads)

        layer.self_attn.o_proj = shard_linear(
            layer.self_attn.o_proj, "sharded-to-all", group=group
        )

        if isinstance(layer.mlp, DeepseekV3MLP):
            layer.mlp.gate_proj = shard_linear(
                layer.mlp.gate_proj, "all-to-sharded", group=group
            )
            layer.mlp.down_proj = shard_linear(
                layer.mlp.down_proj, "sharded-to-all", group=group
            )
            layer.mlp.up_proj = shard_linear(
                layer.mlp.up_proj, "all-to-sharded", group=group
            )

        else:
            # Shard in place: the MoE aggregates the partial sums itself.
            layer.mlp.sharding_group = group
            if hasattr(layer.mlp, "shared_experts"):
                shard_inplace(
                    layer.mlp.shared_experts.gate_proj,
                    "all-to-sharded",
                    group=group,
                )
                shard_inplace(
                    layer.mlp.shared_experts.down_proj,
                    "sharded-to-all",
                    group=group,
                )
                shard_inplace(
                    layer.mlp.shared_experts.up_proj, "all-to-sharded", group=group
                )
            shard_inplace(layer.mlp.switch_mlp.gate_proj, "all-to-sharded", group=group)
            shard_inplace(layer.mlp.switch_mlp.down_proj, "sharded-to-all", group=group)
            shard_inplace(layer.mlp.switch_mlp.up_proj, "all-to-sharded", group=group)


class Model(BaseModel):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Mistral4Model(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        *,
        cache: ModelCacheHandle | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        if cache is None:
            batch = input_embeddings if input_embeddings is not None else inputs
            cache = self.transient_cache(batch)
        out = self.model(inputs, cache=cache, input_embeddings=input_embeddings)
        if self.args.tie_word_embeddings:
            out = self.model.embed_tokens.as_linear(out)
        else:
            out = self.lm_head(out)
        return out

    def sanitize(self, weights):
        return checkpoint.sanitize(self, weights)

    def shard(self, group: Optional[mx.distributed.Group] = None):
        shard_layers(self.model.layers, group or mx.distributed.init())

    @property
    def layers(self):
        return self.model.pipeline_layers
