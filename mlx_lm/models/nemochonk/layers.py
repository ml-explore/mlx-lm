# Copyright © 2026 Apple Inc.

import math
from functools import partial
from typing import Any, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers.attention import head_sum
from mlx_lm.layers.moe import SwitchLinear, _gather_sort, _scatter_unsort
from mlx_lm.layers.recurrent import compute_g, gated_delta_ops, normalize_qk
from mlx_lm.models.nemochonk.config import ModelArgs

__all__ = [
    "DSAAttention",
    "DenseFFN",
    "GDPAttention",
    "LatentMoE",
    "LightningIndexer",
    "NemoChonkDecoderLayer",
    "WideResidualConnection",
    "clamped_squared_relu",
]


@partial(mx.compile, shapeless=True)
def clamped_squared_relu(x: mx.array, limit: float = 16.0) -> mx.array:
    if limit > 0.0:
        x = limit * mx.tanh(x * (1.0 / limit))
    x = mx.maximum(x, 0.0)
    return x * x


@partial(mx.compile, shapeless=True)
def _wide_read_norm(
    streams: mx.array, read_weight: mx.array, norm_weight: mx.array, eps: float
) -> mx.array:
    w = read_weight.astype(streams.dtype)[None, None, :, None]
    return mx.fast.rms_norm(mx.sum(streams * w, axis=2), norm_weight, eps)


@partial(mx.compile, shapeless=True)
def _wide_write(
    streams: mx.array,
    retain_weight: mx.array,
    write_weight: mx.array,
    update: mx.array,
) -> mx.array:
    r = retain_weight.astype(streams.dtype)[None, None, :, None]
    w = write_weight.astype(streams.dtype)[None, None, :, None]
    return streams * r + update[:, :, None, :] * w


@partial(mx.compile, shapeless=True)
def _gdp_gate_norm(
    y: mx.array,
    gate_in: mx.array,
    o_norm: mx.array,
    num_heads: int,
    head_dim: int,
    eps: float,
) -> mx.array:
    y = mx.unflatten(y * nn.silu(gate_in), -1, (num_heads, head_dim))
    y = mx.flatten(mx.fast.rms_norm(y, None, eps), -2)
    return y * o_norm


def _make_gdp_householder_kernel():
    if not mx.metal.is_available():
        return None
    source = """
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        auto q_ = q_tok + b_idx * Ntok * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * Ntok * R * Hk * Dk + hk_idx * Dk;
        auto v_ = v + b_idx * Ntok * R * Hv * Dv + hv_idx * Dv;
        auto g_ = g_tok + b_idx * Ntok * Hv;
        auto beta_ = beta + b_idx * Ntok * R * Hv;
        y += b_idx * Ntok * Hv * Dv + hv_idx * Dv;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;

        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;

        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
          state[i] = static_cast<float>(i_state[n_per_t * dk_idx + i]);
        }

        for (int tok = 0; tok < Ntok; ++tok) {
          float g_val = static_cast<float>(g_[hv_idx]);
          for (int i = 0; i < n_per_t; ++i) {
            state[i] = state[i] * g_val;
          }

          for (int r = 0; r < R; ++r) {
            float kv_mem = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {
              auto s_idx = n_per_t * dk_idx + i;
              kv_mem += state[i] * static_cast<float>(k_[s_idx]);
            }
            kv_mem = simd_sum(kv_mem);

            float delta =
                (static_cast<float>(v_[dv_idx]) - kv_mem) *
                static_cast<float>(beta_[hv_idx]);

            for (int i = 0; i < n_per_t; ++i) {
              auto s_idx = n_per_t * dk_idx + i;
              state[i] = state[i] + static_cast<float>(k_[s_idx]) * delta;
            }
            k_ += Hk * Dk;
            v_ += Hv * Dv;
            beta_ += Hv;
          }

          float out = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            out += state[i] * static_cast<float>(q_[s_idx]);
          }
          out = simd_sum(out);
          if (thread_index_in_simdgroup == 0) {
            y[dv_idx] = static_cast<InT>(out);
          }

          q_ += Hk * Dk;
          g_ += Hv;
          y += Hv * Dv;
        }

        for (int i = 0; i < n_per_t; ++i) {
          o_state[n_per_t * dk_idx + i] = static_cast<StT>(state[i]);
        }
    """
    return mx.fast.metal_kernel(
        name="nemochonk_gdp_householder",
        input_names=["q_tok", "k", "v", "g_tok", "beta", "state_in", "Ntok"],
        output_names=["y", "state_out"],
        source=source,
    )


_GDP_HOUSEHOLDER_KERNEL = _make_gdp_householder_kernel()


def gdp_householder_update(
    q_tok: mx.array,
    k: mx.array,
    v: mx.array,
    g_tok: mx.array,
    beta: mx.array,
    state: mx.array,
    num_householder: int,
) -> Tuple[mx.array, mx.array]:
    B, T, Hk, Dk = q_tok.shape
    Hv, Dv = v.shape[2], v.shape[3]
    if (
        _GDP_HOUSEHOLDER_KERNEL is not None
        and mx.default_device() == mx.gpu
        and Dk >= 32
        and Dk % 32 == 0
    ):
        return _GDP_HOUSEHOLDER_KERNEL(
            inputs=[q_tok, k, v, g_tok, beta, state, T],
            template=[
                ("InT", q_tok.dtype),
                ("StT", state.dtype),
                ("Dk", Dk),
                ("Dv", Dv),
                ("Hk", Hk),
                ("Hv", Hv),
                ("R", num_householder),
            ],
            grid=(32, Dv, B * Hv),
            threadgroup=(32, 4, 1),
            output_shapes=[(B, T, Hv, Dv), state.shape],
            output_dtypes=[q_tok.dtype, state.dtype],
        )

    R = num_householder
    q_zeros = mx.zeros((B, T, R - 1, Hk, Dk), dtype=q_tok.dtype)
    q_exp = mx.concatenate([q_zeros, q_tok[:, :, None, :, :]], axis=2).reshape(
        B, T * R, Hk, Dk
    )
    g_ones = mx.ones((B, T, R - 1, Hv), dtype=g_tok.dtype)
    g_exp = mx.concatenate([g_tok[:, :, None, :], g_ones], axis=2).reshape(
        B, T * R, Hv
    )
    y_exp, new_state = gated_delta_ops(q_exp, k, v, g_exp, beta, state)
    return y_exp[:, R - 1 :: R, :, :], new_state


class WideResidualConnection(nn.Module):
    def __init__(self, num_residuals: int = 3):
        super().__init__()
        self.read_weight = mx.ones((num_residuals,), dtype=mx.float32) / num_residuals
        self.write_weight = mx.ones((num_residuals,), dtype=mx.float32)
        self.retain_weight = mx.ones((num_residuals,), dtype=mx.float32)

    def read(self, streams: mx.array, norm: nn.RMSNorm) -> mx.array:
        return _wide_read_norm(streams, self.read_weight, norm.weight, norm.eps)

    def write(self, streams: mx.array, update: mx.array) -> mx.array:
        return _wide_write(streams, self.retain_weight, self.write_weight, update)


class GDPAttention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.num_heads = args.gdp_n_qk_heads
        self.dk = args.gdp_qk_head_dim
        self.dv = args.gdp_v_head_dim
        self.num_householder = args.gdp_num_householder
        self.conv_kernel_size = args.gdp_conv_kernel_size
        self.rms_norm_eps = args.rms_norm_eps
        self.decay_lower_bound = args.gdp_decay_lower_bound

        self.d_q = self.num_heads * self.dk
        self.d_k = self.num_heads * self.dk * self.num_householder
        self.d_v = self.num_heads * self.dv * self.num_householder
        self.conv_dim = self.d_q + self.d_k + self.d_v
        self.v_inner = self.num_heads * self.dv

        self.q_proj = nn.Linear(args.hidden_size, self.d_q, bias=False)
        self.k_proj = nn.Linear(args.hidden_size, self.d_k, bias=False)
        self.v_proj = nn.Linear(args.hidden_size, self.d_v, bias=False)
        self.o_gate = nn.Linear(args.hidden_size, self.v_inner, bias=False)
        self.o_proj = nn.Linear(self.v_inner, args.hidden_size, bias=False)
        self.decay_proj = nn.Linear(args.hidden_size, self.num_heads, bias=False)
        self.beta_proj = nn.Linear(
            args.hidden_size, self.num_heads * self.num_householder, bias=False
        )

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        self.A_log = mx.zeros((self.num_heads,), dtype=mx.float32)
        self.dt_bias = mx.zeros((self.num_heads,), dtype=mx.float32)
        self.o_norm = mx.ones((self.v_inner,), dtype=mx.bfloat16)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        B, T, _ = x.shape
        H, Dk, Dv, R = self.num_heads, self.dk, self.dv, self.num_householder

        qkv = mx.concatenate([self.q_proj(x), self.k_proj(x), self.v_proj(x)], axis=-1)

        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros(
                (B, self.conv_kernel_size - 1, self.conv_dim), dtype=qkv.dtype
            )

        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)
        conv_in = mx.concatenate([conv_state, qkv], axis=1)
        if cache is not None:
            cache[0] = conv_in[:, -(self.conv_kernel_size - 1) :, :]

        mixed = nn.silu(self.conv1d(conv_in))

        q_raw = mixed[..., : self.d_q].reshape(B, T, 1, H, Dk)
        k_raw = mixed[..., self.d_q : self.d_q + self.d_k].reshape(B, T, R, H, Dk)
        v_raw = mixed[..., self.d_q + self.d_k :].reshape(B, T, R, H, Dv)

        q_norm, k_norm = normalize_qk(q_raw, k_raw, inv_scale=Dk**-0.5, eps=1e-6)
        q_tok = q_norm.reshape(B, T, H, Dk)
        k_exp = k_norm.reshape(B, T * R, H, Dk)
        v_exp = v_raw.reshape(B, T * R, H, Dv)

        g_tok = compute_g(self.A_log, self.decay_proj(x), self.dt_bias)
        if self.decay_lower_bound is not None:
            g_tok = mx.clip(g_tok, math.exp(self.decay_lower_bound), 1.0)
        beta_exp = mx.sigmoid(self.beta_proj(x).astype(mx.float32)).reshape(
            B, T * R, H
        )
        if mask is not None:
            g_tok = mx.where(mask[..., None], g_tok, 1.0)
            mask_exp = mx.repeat(mask, R, axis=1)[..., None]
            beta_exp = mx.where(mask_exp, beta_exp, 0.0)

        state = cache[1] if cache is not None and cache[1] is not None else None
        if state is None:
            state = mx.zeros((B, H, Dv, Dk), dtype=mx.float32)

        y_tok, new_state = gdp_householder_update(
            q_tok,
            k_exp,
            v_exp,
            g_tok.astype(q_tok.dtype),
            beta_exp.astype(q_tok.dtype),
            state,
            R,
        )
        if cache is not None:
            cache[1] = new_state
            cache.advance(T)

        y = _gdp_gate_norm(
            y_tok.reshape(B, T, self.v_inner),
            self.o_gate(x),
            self.o_norm,
            H,
            Dv,
            self.rms_norm_eps,
        )
        return self.o_proj(y)


class LightningIndexer(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_heads = args.dsa_n_heads
        self.head_dim = args.dsa_head_dim
        self.topk = args.dsa_topk
        self.weight_scale = (self.head_dim * self.n_heads) ** -0.5

        self.q_input_norm = nn.LayerNorm(args.hidden_size, eps=args.dsa_norm_eps)
        self.wq_b = nn.Linear(
            args.hidden_size, self.n_heads * self.head_dim, bias=False
        )
        self.wk = nn.Linear(args.hidden_size, self.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=args.dsa_norm_eps)
        self.weights_proj = nn.Linear(args.hidden_size, self.n_heads, bias=False)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[Any],
        cache: Optional[Any] = None,
    ) -> Optional[mx.array]:
        B, T, _ = x.shape
        k = self.k_norm(self.wk(x)).reshape(B, 1, T, self.head_dim)
        if cache is not None:
            k, _ = cache.update_and_fetch(k, k)
            cache.values = mx.zeros_like(cache.keys)
        if k.shape[2] <= self.topk:
            return None

        q = self.wq_b(self.q_input_norm(x)).reshape(B, T, self.n_heads, self.head_dim)
        q = q.swapaxes(1, 2)
        scores = q.astype(mx.float32) @ k.astype(mx.float32).swapaxes(-1, -2)
        weights = (
            self.weights_proj(x).astype(mx.float32) * self.weight_scale
        ).swapaxes(-1, -2)[..., None]
        if T > 1:
            scores = head_sum(scores, weights)
        else:
            scores = (mx.maximum(scores, 0) * weights).sum(axis=1, keepdims=True)
        if isinstance(mask, mx.array):
            if mask.dtype == mx.bool_:
                scores = mx.where(mask, scores, -float("inf"))
            else:
                scores = scores + mask
        return mx.argpartition(scores, kth=-self.topk, axis=-1)[..., -self.topk :]


class DSAAttention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.num_heads = args.num_attention_heads
        self.num_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(
            args.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            args.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            args.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, args.hidden_size, bias=False
        )
        self.indexer = LightningIndexer(args)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[Any] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        B, T, _ = x.shape
        kv_cache = cache[0] if cache is not None else None
        idx_cache = cache[1] if cache is not None else None

        q = self.q_proj(x).reshape(B, T, self.num_heads, self.head_dim).swapaxes(1, 2)
        k = self.k_proj(x).reshape(B, T, self.num_kv_heads, self.head_dim).swapaxes(1, 2)
        v = self.v_proj(x).reshape(B, T, self.num_kv_heads, self.head_dim).swapaxes(1, 2)

        if kv_cache is not None:
            k, v = kv_cache.update_and_fetch(k, v)

        topk_indices = self.indexer(x, mask=mask, cache=idx_cache)
        if topk_indices is None:
            out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=mask
            )
        elif T == 1:
            idx = topk_indices[:, :, 0, :]
            k_sel = mx.take_along_axis(k, idx[..., None], axis=2)
            v_sel = mx.take_along_axis(v, idx[..., None], axis=2)
            sel_mask = None
            if isinstance(mask, mx.array):
                m = mx.broadcast_to(mask, (B, 1, 1, k.shape[2]))
                sel_mask = mx.take_along_axis(m, topk_indices, axis=-1)
                if sel_mask.dtype != mx.bool_:
                    sel_mask = sel_mask.astype(q.dtype)
            out = mx.fast.scaled_dot_product_attention(
                q, k_sel, v_sel, scale=self.scale, mask=sel_mask
            )
        else:
            S = k.shape[2]
            sel_mask = mx.full((B, 1, T, S), -float("inf"), dtype=q.dtype)
            sel_mask = mx.put_along_axis(
                sel_mask,
                topk_indices,
                mx.zeros(topk_indices.shape, dtype=q.dtype),
                axis=-1,
            )
            if isinstance(mask, mx.array):
                if mask.dtype == mx.bool_:
                    sel_mask = mx.where(mask, sel_mask, -float("inf"))
                else:
                    sel_mask = sel_mask + mask.astype(q.dtype)
            out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=sel_mask
            )

        out = out.swapaxes(1, 2).reshape(B, T, self.num_heads * self.head_dim)
        return self.o_proj(out)


class DenseFFN(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.clamp_limit = args.squared_relu_tanh_clamp_scale
        self.w1 = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.w2 = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(clamped_squared_relu(self.w1(x), self.clamp_limit))


class SharedFFN(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.clamp_limit = args.squared_relu_tanh_clamp_scale
        self.w1 = nn.Linear(args.hidden_size, args.moe_expert_hidden_dim, bias=False)
        self.w2 = nn.Linear(args.moe_expert_hidden_dim, args.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(clamped_squared_relu(self.w1(x), self.clamp_limit))


class SwitchSquaredReluMLP(nn.Module):
    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        num_experts: int,
        clamp_limit: float = 16.0,
    ):
        super().__init__()
        self.clamp_limit = clamp_limit
        self.w1 = SwitchLinear(input_dims, hidden_dims, num_experts, bias=False)
        self.w2 = SwitchLinear(hidden_dims, input_dims, num_experts, bias=False)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        x = mx.expand_dims(x, (-2, -3))
        do_sort = indices.size >= 64
        idx = indices
        inv_order = None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, indices)
        x = self.w1(x, idx, sorted_indices=do_sort)
        x = clamped_squared_relu(x, self.clamp_limit)
        x = self.w2(x, idx, sorted_indices=do_sort)
        if do_sort:
            x = _scatter_unsort(x, inv_order, indices.shape)
        return x.squeeze(-2)


@partial(mx.compile, shapeless=True)
def _router_probs_sel(
    logits: mx.array, router_biases: mx.array, bias_on_logits: bool
):
    lf = logits.astype(mx.float32)
    probs = mx.sigmoid(lf)
    sel = (lf if bias_on_logits else probs) + router_biases
    return probs, sel


@partial(mx.compile, shapeless=True)
def _router_norm_scale(
    scores: mx.array, routed_scale: float, norm_weights: bool, ref: mx.array
):
    if norm_weights:
        scores = scores / (mx.sum(scores, axis=-1, keepdims=True) + 1e-20)
    return (scores * routed_scale).astype(ref.dtype)


class LatentMoE(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.num_experts = args.moe_num_experts
        self.top_k = args.moe_num_experts_per_tok
        self.routed_scale = args.moe_routed_scale
        self.norm_weights = args.moe_renorm_strategy == "NORMALIZED_SIGMOID"
        self.bias_on_logits = args.moe_router_bias_space == "logit"

        self.gate = nn.Linear(args.hidden_size, self.num_experts, bias=False)
        self.router_biases = mx.zeros((self.num_experts,), dtype=mx.float32)

        self.routed_expert_down_proj = nn.Linear(
            args.hidden_size, args.moe_expert_latent_dim, bias=False
        )
        self.routed_expert_up_proj = nn.Linear(
            args.moe_expert_latent_dim, args.hidden_size, bias=False
        )
        self.routed_expert_norm = nn.RMSNorm(
            args.moe_expert_latent_dim, eps=args.rms_norm_eps
        )
        self.switch_mlp = SwitchSquaredReluMLP(
            args.moe_expert_latent_dim,
            args.moe_expert_hidden_dim,
            self.num_experts,
            clamp_limit=args.squared_relu_tanh_clamp_scale,
        )
        self.shared_experts = SharedFFN(args)

    def __call__(self, x_shared: mx.array, x_shortcut: mx.array) -> mx.array:
        shared_out = self.shared_experts(x_shared)

        logits = self.gate(x_shortcut)
        probs, sel = _router_probs_sel(logits, self.router_biases, self.bias_on_logits)
        inds = mx.argpartition(-sel, kth=self.top_k - 1, axis=-1)[..., : self.top_k]
        scores = _router_norm_scale(
            mx.take_along_axis(probs, inds, axis=-1),
            self.routed_scale,
            self.norm_weights,
            x_shortcut,
        )

        latent = self.routed_expert_down_proj(x_shortcut)
        routed_lat = self.switch_mlp(latent, inds)
        routed_lat = (routed_lat * scores[..., None]).sum(axis=-2)
        routed_lat = self.routed_expert_norm(routed_lat)
        return shared_out + self.routed_expert_up_proj(routed_lat)


class NemoChonkDecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, block_spec: str):
        super().__init__()
        self.block_spec = block_spec
        self.is_linear = "M" in block_spec
        self.has_dense = "-" in block_spec
        self.has_moe = "E" in block_spec

        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.attn_conn = WideResidualConnection(args.num_residuals)
        if self.is_linear:
            self.linear_attn = GDPAttention(args)
        else:
            self.self_attn = DSAAttention(args)

        if self.has_dense or self.has_moe:
            self.post_attention_layernorm = nn.RMSNorm(
                args.hidden_size, eps=args.rms_norm_eps
            )
            self.ffn_conn = WideResidualConnection(args.num_residuals)
        if self.has_dense:
            self.mlp = DenseFFN(args)
        if self.has_moe:
            self.shortcut_read_weight = (
                mx.ones((args.num_residuals,), dtype=mx.float32) / args.num_residuals
            )
            self.shortcut_pre_norm = nn.RMSNorm(
                args.hidden_size, eps=args.rms_norm_eps
            )
            self.mlp = LatentMoE(args)

    def __call__(
        self,
        streams: mx.array,
        mask: Optional[Any] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        cur = self.attn_conn.read(streams, self.input_layernorm)
        shortcut = None
        if self.has_moe:
            shortcut = _wide_read_norm(
                streams,
                self.shortcut_read_weight,
                self.shortcut_pre_norm.weight,
                self.shortcut_pre_norm.eps,
            )

        if self.is_linear:
            attn_out = self.linear_attn(cur, mask=mask, cache=cache)
        else:
            attn_out = self.self_attn(cur, mask=mask, cache=cache)
        streams = self.attn_conn.write(streams, attn_out)

        if self.has_moe:
            ffn_in = self.ffn_conn.read(streams, self.post_attention_layernorm)
            streams = self.ffn_conn.write(streams, self.mlp(ffn_in, shortcut))
        elif self.has_dense:
            ffn_in = self.ffn_conn.read(streams, self.post_attention_layernorm)
            streams = self.ffn_conn.write(streams, self.mlp(ffn_in))

        return streams
