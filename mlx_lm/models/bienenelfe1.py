# Copyright © 2026 Apple Inc.
"""Bienenelfe-Mini (`bienenelfe1`) — native MLX port for mlx-lm.

Forward pass follows the reference implementation from
``aleph-alpha-inference`` (Apache-2.0): sandwich norms, hybrid
sliding-window/full attention (RoPE only on sliding-window layers), and
sigmoid-logit-add MoE routing with an expert bias applied *before* top-k.
"""

from dataclasses import dataclass
from typing import List, Optional

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers.attention import (
    create_attention_mask,
    scaled_dot_product_attention,
)
from mlx_lm.layers.common import swiglu
from mlx_lm.layers.moe import SwitchGLU
from mlx_lm.layers.rope import initialize_rope
from mlx_lm.models.base import BaseModelArgs
from mlx_lm.models.cache import KVCache, RotatingKVCache

__all__ = [
    "Model",
    "ModelArgs",
    "sigmoid_logit_add_select",
]


def sigmoid_logit_add_select(
    gates: mx.array,
    e_score_correction_bias: mx.array,
    top_k: int,
    renormalize: bool = False,
):
    """Bienenelfe-specific ``sigmoid_logit_add`` router score function.

    Expert selection uses ``logits + bias`` (bias pre-top-k); the returned
    weights are ``sigmoid(logits)`` of the selected experts taken from the
    *unbiased* logits, without renormalization (Mini: ``norm_topk_prob=false``).
    Ties resolve to the lowest expert index, matching the reference's
    ``torch.topk`` behaviour.

    Args:
        gates: ``[..., E]`` float32 router logits (any leading batch dims).
        e_score_correction_bias: ``[E]`` float32 expert bias.
        top_k: number of experts to select per token.
        renormalize: kept for API parity; Mini never renormalizes.

    Returns:
        ``(ids, weights)`` with ``ids`` int32 ``[T, top_k]`` and ``weights``
        float32 ``[T, top_k]``.

    Non-finite safety (review hardening): NaN scores never win selection
    (an all-NaN row falls back to the lowest indices); ±inf stay selectable
    (+inf collapses to finfo.max, which still dominates every finite score,
    so the selection order is unchanged); NaN logits map to weight 0.5
    instead of propagating NaN. Finite inputs are bit-identical to the
    unprotected path.
    """
    scores = (gates + e_score_correction_bias).astype(mx.float32)
    # NaN and -inf collapse to the lowest finite float: they never win over
    # real scores, and an all-degenerate row still selects deterministically
    # (lowest indices) instead of re-picking masked slots.
    neg = mx.finfo(scores.dtype).min
    scores = mx.nan_to_num(scores, nan=neg, neginf=neg)
    expert_range = mx.arange(scores.shape[-1])
    ids = []
    for _ in range(top_k):
        idx = mx.argmax(scores, axis=-1)  # ties -> lowest index
        ids.append(idx)
        scores = mx.where(expert_range == mx.expand_dims(idx, -1), -mx.inf, scores)
    ids = mx.stack(ids, axis=-1).astype(mx.int32)
    selected = mx.take_along_axis(gates.astype(mx.float32), ids, axis=-1)
    weights = mx.sigmoid(mx.nan_to_num(selected, nan=0.0))
    if renormalize:
        weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20)
    return ids, weights


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "bienenelfe1"
    vocab_size: int = 128000
    hidden_size: int = 1024
    num_hidden_layers: int = 50
    num_attention_heads: int = 20
    num_key_value_heads: int = 2
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 2000.0
    max_position_embeddings: int = 262144
    num_experts: int = 384
    num_experts_per_tok: int = 6
    moe_intermediate_size: int = 192
    shared_expert_intermediate_size: int = 192
    norm_topk_prob: bool = False
    sliding_window: int = 513
    layer_types: Optional[List[str]] = None
    attention_bias: bool = False
    tie_word_embeddings: bool = False
    quantization_config: Optional[dict] = None

    def __post_init__(self):
        if self.layer_types is None:
            raise ValueError(
                "bienenelfe1 requires 'layer_types' in the config "
                "(per-layer sliding_attention/full_attention list)."
            )
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types has {len(self.layer_types)} entries but "
                f"num_hidden_layers is {self.num_hidden_layers}."
            )


class Bienenelfe1Attention(nn.Module):
    def __init__(self, config: ModelArgs, layer_idx: int):
        super().__init__()
        is_full = config.layer_types[layer_idx] == "full_attention"
        n_heads = config.num_attention_heads
        n_kv_heads = config.num_key_value_heads
        head_dim = config.head_dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5

        self.q_proj = nn.Linear(config.hidden_size, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, config.hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(head_dim, eps=config.rms_norm_eps)

        # RoPE only on sliding-window layers; full-attention layers run
        # without rotary embeddings (reference: rotary_emb = None).
        if is_full:
            self.rope = None
        else:
            self.rope = initialize_rope(
                dims=head_dim,
                base=config.rope_theta,
                traditional=False,
                max_position_embeddings=config.max_position_embeddings,
            )

    def __call__(self, x, mask=None, cache=None):
        B, L, _ = x.shape
        q = (
            self.q_proj(x)
            .reshape(B, L, self.n_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )
        k = (
            self.k_proj(x)
            .reshape(B, L, self.n_kv_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )
        v = (
            self.v_proj(x)
            .reshape(B, L, self.n_kv_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )

        # Q/K-norm per head, BEFORE RoPE (reference lines 175-181).
        q = self.q_norm(q)
        k = self.k_norm(k)

        if self.rope is not None:
            offset = cache.offset if cache is not None else 0
            q = self.rope(q, offset)
            k = self.rope(k, offset)

        if cache is not None:
            k, v = cache.update_and_fetch(k, v)

        out = scaled_dot_product_attention(
            q, k, v, cache=cache, scale=self.scale, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(B, L, self.n_heads * self.head_dim)
        return self.o_proj(out)


class MLP(nn.Module):
    """Dense SwiGLU MLP (used for the ungated shared expert)."""

    def __init__(self, input_dims: int, hidden_dims: int):
        super().__init__()
        self.gate_proj = nn.Linear(input_dims, hidden_dims, bias=False)
        self.up_proj = nn.Linear(input_dims, hidden_dims, bias=False)
        self.down_proj = nn.Linear(hidden_dims, input_dims, bias=False)

    def __call__(self, x):
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class MoEGate(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.weight = mx.zeros((config.num_experts, config.hidden_size))
        self.e_score_correction_bias = mx.zeros((config.num_experts,))

    def __call__(self, x):
        # Router logits in float32 (reference: GateLinear out_dtype=float32;
        # the trained expert bias has magnitudes up to ~20).
        logits = x.astype(mx.float32) @ self.weight.T
        return sigmoid_logit_add_select(
            logits, self.e_score_correction_bias, self.top_k
        )


class Bienenelfe1MoE(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.switch_mlp = SwitchGLU(
            config.hidden_size,
            config.moe_intermediate_size,
            config.num_experts,
        )
        self.gate = MoEGate(config)
        self.shared_experts = MLP(
            config.hidden_size, config.shared_expert_intermediate_size
        )

    def __call__(self, x):
        inds, scores = self.gate(x)
        y = self.switch_mlp(x, inds)
        y = (y * scores[..., None]).sum(axis=-2).astype(y.dtype)
        # Shared expert runs ungated (reference: expert_gate=None).
        return y + self.shared_experts(x)


class Bienenelfe1DecoderLayer(nn.Module):
    """Sandwich-norm decoder block (reference lines 432-450)."""

    def __init__(self, config: ModelArgs, layer_idx: int):
        super().__init__()
        self.self_attn = Bienenelfe1Attention(config, layer_idx)
        self.mlp = Bienenelfe1MoE(config)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attn_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_ffn_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(self, x, residual, mask=None, cache=None):
        if residual is None:
            residual = x
            h = self.input_layernorm(residual)
        else:
            residual = x + residual
            h = self.input_layernorm(residual)
        a = self.self_attn(h, mask, cache)
        a = self.post_attn_norm(a)
        residual = residual + a
        h = self.post_attention_layernorm(residual)
        m = self.mlp(h)
        m = self.post_ffn_norm(m)
        return m, residual


class Bienenelfe1Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            Bienenelfe1DecoderLayer(args, i) for i in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, inputs, cache=None):
        h = self.embed_tokens(inputs)
        residual = None
        if cache is None:
            cache = [None] * len(self.layers)

        layer_types = self.args.layer_types
        full_indices = [i for i, t in enumerate(layer_types) if t == "full_attention"]
        if full_indices:
            full_mask = create_attention_mask(h, cache[full_indices[0]])
        else:
            full_mask = None
        sw_mask = create_attention_mask(
            h, cache[0], window_size=self.args.sliding_window
        )

        for i, (layer, c) in enumerate(zip(self.layers, cache)):
            mask = full_mask if layer_types[i] == "full_attention" else sw_mask
            h, residual = layer(h, residual, mask, c)

        # Final fused norm over hidden state + residual (reference line 540).
        return self.norm(h + residual)


class Model(nn.Module):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Bienenelfe1Model(args)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(self, inputs, cache=None):
        return self.lm_head(self.model(inputs, cache))

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return [
            (
                KVCache()
                if t == "full_attention"
                else RotatingKVCache(max_size=self.args.sliding_window)
            )
            for t in self.args.layer_types
        ]

    def sanitize(self, weights):
        args = self.args
        qc = args.quantization_config or {}
        block = qc.get("weight_block_size") or [64, 64]
        bs = block[0]

        def dequant(weight, scale_inv):
            weight = mx.from_fp8(weight, dtype=mx.bfloat16)
            m, n = weight.shape
            pad_bottom = (-m) % bs
            pad_side = (-n) % bs
            weight = mx.pad(weight, ((0, pad_bottom), (0, pad_side)))
            weight = weight.reshape(
                ((m + pad_bottom) // bs, bs, (n + pad_side) // bs, bs)
            )
            weight = (weight * scale_inv[:, None, :, None]).reshape(
                m + pad_bottom, n + pad_side
            )
            return weight[:m, :n].astype(mx.bfloat16)

        new_weights = {}

        # 1. FP8 block dequantization; drop the scale keys.
        scale_keys = [k for k in weights if k.endswith("weight_scale_inv")]
        for k, v in weights.items():
            if not k.endswith("weight_scale_inv"):
                new_weights[k] = v
        for k in scale_keys:
            base = k[: -len("weight_scale_inv")] + "weight"
            new_weights[base] = dequant(weights[base], weights[k])

        # 2. Router bias: moe.router.expert_bias -> mlp.gate.e_score_correction_bias.
        for k in list(new_weights):
            if ".moe.router.expert_bias" in k:
                nk = k.replace(
                    ".moe.router.expert_bias", ".mlp.gate.e_score_correction_bias"
                )
                if nk in new_weights:
                    raise ValueError(f"Conflicting router bias keys: {k} and {nk}")
                new_weights[nk] = new_weights.pop(k).astype(mx.float32)

        # 3. Router gate weight stays float32 (selection is logit-sensitive).
        for k in list(new_weights):
            if k.endswith(".mlp.gate.weight"):
                new_weights[k] = new_weights[k].astype(mx.float32)

        # 4. Stack per-expert weights into SwitchGLU layout [E, out, in].
        #    Idempotent: an already-converted checkpoint (no per-expert keys,
        #    switch_mlp present) passes through untouched, so reloading a
        #    converted model does not fail here.
        for l in range(args.num_hidden_layers):
            src = f"model.layers.{l}.mlp.experts."
            for proj in ("gate_proj", "up_proj", "down_proj"):
                dst = f"model.layers.{l}.mlp.switch_mlp.{proj}.weight"
                if f"{src}0.{proj}.weight" not in new_weights:
                    if dst not in new_weights:
                        raise KeyError(f"Missing expert weights for {dst}")
                    continue
                stacked = []
                for e in range(args.num_experts):
                    key = f"{src}{e}.{proj}.weight"
                    if key not in new_weights:
                        raise KeyError(f"Missing expert weight: {key}")
                    stacked.append(new_weights.pop(key))
                new_weights[dst] = mx.stack(stacked)

        return new_weights

    @property
    def cast_predicate(self):
        def predicate(k):
            return "e_score_correction_bias" not in k and ".mlp.gate.weight" not in k

        return predicate
