# Copyright © 2025 Apple Inc.

import mlx.core as mx

from mlx_lm.cache import (
    KeyCache,
    KeyCacheHandle,
    RawKVCache,
    RawKVCacheHandle,
    TokenStorageFactory,
)
from mlx_lm.layers.attention import (
    blocked_topk,
    min_context,
    scaled_dot_product_attention,
    sparse_attention,
)
from mlx_lm.models import cache as legacy_cache
from mlx_lm.models.deepseek_v32.layers import (
    DeepseekV32Attention,
    DeepseekV32DecoderLayer,
    tie_index_cache,
)
from mlx_lm.models.glm_moe_dsa.config import ModelArgs

__all__ = [
    "GlmMoeDsaAttention",
    "GlmMoeDsaDecoderLayer",
]


class GlmMoeDsaAttention(DeepseekV32Attention):
    def __init__(self, config: ModelArgs, layer_idx: int):
        super().__init__(config)
        self.skip_topk = config.indexer_types[layer_idx] == "shared"
        self.sparse_prefill = config.sparse_prefill
        self.sparse_prefill_min_context = config.sparse_prefill_min_context
        self.sparse_prefill_fused = config.sparse_prefill_fused
        self.sparse_prefill_fused_min_context = config.sparse_prefill_fused_min_context
        if self.skip_topk:
            self.indexer = None

    def __call__(
        self,
        x: mx.array,
        *,
        mask: mx.array | None = None,
        cache: tuple[RawKVCacheHandle, KeyCacheHandle] | tuple[RawKVCacheHandle],
        prev_topk_indices: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        B, L, D = x.shape

        qr = self.q_a_layernorm(self.q_a_proj(x))
        q = self.q_b_proj(qr)

        q = q.reshape(B, L, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
        q_nope, q_pe = mx.split(q, [self.qk_nope_head_dim], axis=-1)
        compressed_kv = self.kv_a_proj_with_mqa(x)
        compressed_kv, k_pe = mx.split(compressed_kv, [self.kv_lora_rank], axis=-1)
        k_pe = k_pe.reshape(B, L, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)
        kv_latent = self.kv_a_layernorm(compressed_kv)

        offset = cache[0].offset
        q_pe = self.rope(q_pe, offset)
        k_pe = self.rope(k_pe, offset)

        kv_latent = mx.expand_dims(kv_latent, axis=1)

        kv_latent, k_pe = cache[0].update_and_fetch(kv_latent, k_pe)

        # Sparse prefill supports one sequence. Batches use the masked dense path.
        # Below the minimum context the dense path is faster (see dsa.min_context).
        sparse = (
            self.sparse_prefill
            and B == 1
            and L > 1
            and kv_latent.shape[2] >= min_context(self, q_pe, kv_latent, k_pe)
        )
        if self.indexer is not None:
            index_cache = legacy_cache.key_cache_handle(cache[1])
            if sparse:
                topk_indices = blocked_topk(self.indexer, x, qr, mask, index_cache)
            else:
                topk_indices = self.indexer(x, qr=qr, mask=mask, cache=index_cache)
        else:
            topk_indices = prev_topk_indices

        if sparse and topk_indices is not None:
            if self.indexer is not None:
                tie_index_cache(cache[0], index_cache)
            out = sparse_attention(
                self, q_nope, q_pe, kv_latent, k_pe, topk_indices, mask, B, L
            )
            return out, topk_indices

        if topk_indices is not None:
            if L == 1:
                idx = topk_indices[:, :, 0, :, None]
                kv_latent = mx.take_along_axis(
                    kv_latent,
                    mx.broadcast_to(idx, idx.shape[:-1] + (kv_latent.shape[-1],)),
                    axis=2,
                )
                k_pe = mx.take_along_axis(
                    k_pe,
                    mx.broadcast_to(idx, idx.shape[:-1] + (k_pe.shape[-1],)),
                    axis=2,
                )
                if mask is not None:
                    mask = mx.take_along_axis(mask, topk_indices, axis=-1)
            else:
                shape = list(topk_indices.shape)
                shape[-1] = kv_latent.shape[2]
                sparse_mask = mx.zeros(shape, dtype=mx.bool_)
                sparse_mask = mx.put_along_axis(
                    sparse_mask, topk_indices, mx.array(True), axis=-1
                )
                if mask is not None:
                    sparse_mask = sparse_mask & mask
                mask = sparse_mask

        # Ensure the indexer cache is evaluated even if the topk_indices are unused
        # to keep the graph from getting too large
        if self.indexer is not None:
            tie_index_cache(cache[0], index_cache)

        pe_scores = (q_pe * self.scale) @ k_pe.swapaxes(-1, -2)
        if mask is not None:
            pe_scores = mx.where(
                mask,
                pe_scores,
                mx.array(mx.finfo(pe_scores.dtype).min, pe_scores.dtype),
            )

        if L == 1:
            q_nope = self.embed_q(q_nope)
            k = v = kv_latent
        else:
            k = self.embed_q(kv_latent, transpose=False)
            v = self.unembed_out(kv_latent)

        output = scaled_dot_product_attention(
            q_nope, k, v, cache=cache[0], scale=self.scale, mask=pe_scores
        )
        if L == 1:
            output = self.unembed_out(output)

        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output), topk_indices


class GlmMoeDsaDecoderLayer(DeepseekV32DecoderLayer):
    def __init__(self, config: ModelArgs, layer_idx: int):
        super().__init__(config, layer_idx)
        self.self_attn = GlmMoeDsaAttention(config, layer_idx)

    def __call__(
        self,
        x: mx.array,
        *,
        mask: mx.array | None = None,
        cache: tuple[RawKVCacheHandle, KeyCacheHandle] | tuple[RawKVCacheHandle],
        prev_topk_indices: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        r, topk_indices = self.self_attn(
            self.input_layernorm(x),
            mask=mask,
            cache=cache,
            prev_topk_indices=prev_topk_indices,
        )
        h = x + r
        r = self.mlp(self.post_attention_layernorm(h))
        return h + r, topk_indices

    def layer_cache(
        self, *, dtype: mx.Dtype, token_storage: TokenStorageFactory
    ) -> tuple[RawKVCache, KeyCache] | tuple[RawKVCache]:
        """A shared layer runs no indexer: it keeps only the latent and rope
        keys."""
        attention = self.self_attn
        if attention.indexer is not None:
            return super().layer_cache(dtype=dtype, token_storage=token_storage)
        return (attention.latent_cache(dtype=dtype, token_storage=token_storage),)
