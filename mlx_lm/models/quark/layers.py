# Copyright © 2026 Apple Inc.

from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.attention import scaled_dot_product_attention
from mlx_lm.layers.common import swiglu
from mlx_lm.models.quark.config import ModelArgs

__all__ = [
    "FastRAMLayer",
    "HierarchicalModularFFN",
    "NoPEGQAAttention",
    "QuarkLayer",
    "SwiGLUMlp",
    "causal_context_ema",
    "parallel_linear_scan",
]


def parallel_linear_scan(
    decay: mx.array,
    inp: mx.array,
    init_state: mx.array | None = None,
    mask: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    seq_len = inp.shape[1]
    if seq_len == 0:
        out_state = (
            init_state.astype(mx.float32)
            if init_state is not None
            else mx.zeros((inp.shape[0], inp.shape[2]), dtype=mx.float32)
        )
        return inp.astype(mx.float32), out_state

    d = decay.astype(mx.float32)
    b = inp.astype(mx.float32)
    if mask is not None:
        d = mx.where(mask[..., None] if d.ndim == 3 else mask, d, 1.0)
        b = mx.where(mask[..., None], b, 0.0)

    if seq_len == 1:
        if init_state is not None:
            s0 = init_state.astype(mx.float32)[:, None, :]
            states = (d * s0 + b) if d.ndim == 3 else (d[..., None] * s0 + b)
        else:
            states = b
        return states, states[:, 0, :]

    stride = 1
    while stride < seq_len:
        if d.ndim == b.ndim:
            d_hi = d[:, stride:, :]
            d_lo = d[:, :-stride, :]
            b_hi = b[:, stride:, :]
            b_lo = b[:, :-stride, :]
            b = mx.concatenate([b[:, :stride, :], d_hi * b_lo + b_hi], axis=1)
            d = mx.concatenate([d[:, :stride, :], d_hi * d_lo], axis=1)
        else:
            d_hi = d[:, stride:]
            d_lo = d[:, :-stride]
            b_hi = b[:, stride:, :]
            b_lo = b[:, :-stride, :]
            b = mx.concatenate(
                [b[:, :stride, :], d_hi[..., None] * b_lo + b_hi], axis=1
            )
            d = mx.concatenate([d[:, :stride], d_hi * d_lo], axis=1)
        stride *= 2

    if init_state is not None:
        s0 = init_state.astype(mx.float32)[:, None, :]
        states = (d * s0 + b) if d.ndim == b.ndim else (d[..., None] * s0 + b)
    else:
        states = b
    return states, states[:, -1, :]


def causal_context_ema(
    x: mx.array,
    decay: float,
    cache: Any | None = None,
    mask: mx.array | None = None,
) -> mx.array:
    B, L, _ = x.shape
    d_val = float(decay)
    d = mx.full((B, L), d_val, dtype=mx.float32)
    inp = (1.0 - d_val) * x.astype(mx.float32)
    init_state = cache[0] if (cache is not None and cache[0] is not None) else None
    states, final_state = parallel_linear_scan(d, inp, init_state=init_state, mask=mask)
    if cache is not None:
        cache[0] = final_state
        cache.advance(L)
    return states.astype(x.dtype)


class FastRAMLayer(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.d_model = args.d_model
        self.conv_kernel = args.slot_conv_kernel
        self.g_rank = min(128, max(16, self.d_model // 8))

        self.conv_weight = mx.zeros((self.conv_kernel, self.d_model))
        self.conv_bias = mx.zeros((self.d_model,))
        self.in_proj = nn.Linear(
            self.d_model, 2 * self.d_model + self.g_rank, bias=False
        )
        self.g_up = nn.Linear(self.g_rank, self.d_model, bias=True)
        self.out_norm = nn.RMSNorm(self.d_model, eps=1e-5)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)

    def _causal_local_mix(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
    ) -> mx.array:
        B, L, D = x.shape
        k_pad = self.conv_kernel - 1
        w = self.conv_weight.astype(x.dtype)
        b = self.conv_bias.astype(x.dtype)
        x_in = mx.where(mask[..., None], x, 0) if mask is not None else x

        if k_pad <= 0 or L == 0:
            return nn.silu(x_in * w[0] + b)

        if cache is not None:
            conv_state = (
                mx.zeros((B, k_pad, D), dtype=x.dtype)
                if cache[0] is None
                else cache[0].astype(x.dtype)
            )
            x_pad = mx.concatenate([conv_state, x_in], axis=1)
            if cache.lengths is not None:
                ends = mx.clip(cache.lengths, 0, L)
                positions = (ends[:, None] + mx.arange(k_pad))[..., None]
                cache[0] = mx.take_along_axis(x_pad, positions, axis=1)
            else:
                cache[0] = x_pad[:, -k_pad:, :]
        else:
            x_pad = mx.pad(x_in, [(0, 0), (k_pad, 0), (0, 0)])

        y = x_pad[:, k_pad : k_pad + L, :] * w[0] + b
        for k in range(1, self.conv_kernel):
            off = k_pad - k
            y = y + x_pad[:, off : off + L, :] * w[k]
        return nn.silu(y)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
    ) -> mx.array:
        L = x.shape[1]
        h = self._causal_local_mix(x, mask=mask, cache=cache)
        v_val, r_log, g_low = mx.split(
            self.in_proj(h),
            [self.d_model, 2 * self.d_model],
            axis=-1,
        )
        g = mx.sigmoid(self.g_up(g_low).astype(mx.float32))
        v = v_val.astype(mx.float32)
        r = nn.silu(r_log.astype(mx.float32))

        init_reg = cache[1] if (cache is not None and cache[1] is not None) else None
        states, final_reg = parallel_linear_scan(
            1.0 - g, g * v, init_state=init_reg, mask=mask
        )
        if cache is not None:
            cache[1] = final_reg
            cache.advance(L)

        y = (r * states).astype(x.dtype)
        return self.o_proj(self.out_norm(y))


class NoPEGQAAttention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.d_model = args.d_model
        self.n_head = args.n_head
        self.n_kv_head = args.n_kv_head
        self.d_head = self.d_model // self.n_head
        self.scale = self.d_head**-0.5
        self.q_dim = self.n_head * self.d_head
        self.kv_dim = self.n_kv_head * self.d_head

        self.qkv_proj = nn.Linear(
            self.d_model, self.q_dim + 2 * self.kv_dim, bias=False
        )
        self.o_proj = nn.Linear(self.q_dim, self.d_model, bias=False)
        self.q_norm = nn.RMSNorm(self.d_head, eps=1e-5)
        self.k_norm = nn.RMSNorm(self.d_head, eps=1e-5)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
    ) -> mx.array:
        B, L, _ = x.shape
        q_raw, k_raw, v_raw = mx.split(
            self.qkv_proj(x),
            [self.q_dim, self.q_dim + self.kv_dim],
            axis=-1,
        )
        queries = self.q_norm(q_raw.reshape(B, L, self.n_head, self.d_head)).transpose(
            0, 2, 1, 3
        )
        keys = self.k_norm(k_raw.reshape(B, L, self.n_kv_head, self.d_head)).transpose(
            0, 2, 1, 3
        )
        values = v_raw.reshape(B, L, self.n_kv_head, self.d_head).transpose(0, 2, 1, 3)

        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)

        out = scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=self.scale, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(out)


class SwiGLUMlp(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        g, u = mx.split(self.w_gate_up(x), 2, axis=-1)
        return self.w_down(swiglu(g, u))


class HierarchicalModularFFN(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.d_model = args.d_model
        self.d_shared = args.d_core_shared
        self.d_bench = args.d_bench
        self.n_rooms = args.n_rooms
        self.n_benches = args.n_rooms * args.n_benches_per_room
        total_ff = self.d_shared + self.n_benches * self.d_bench

        self._room_idx = mx.array(
            [r for r in range(args.n_rooms) for _ in range(args.n_benches_per_room)],
            dtype=mx.int32,
        )
        self.room_gate = nn.Linear(self.d_model, self.n_rooms, bias=True)
        self.bench_gate = nn.Linear(self.d_model, self.n_benches, bias=True)
        self.gate_proj = nn.Linear(self.d_model, total_ff, bias=False)
        self.up_proj = nn.Linear(self.d_model, total_ff, bias=False)
        self.down_proj = nn.Linear(total_ff, self.d_model, bias=False)

    def __call__(self, x: mx.array, ctx_ema: mx.array) -> mx.array:
        B, L, _ = x.shape
        room_gates = mx.sigmoid(self.room_gate(ctx_ema).astype(mx.float32))
        bench_gates = mx.sigmoid(self.bench_gate(x).astype(mx.float32))
        eff_gates = (mx.take(room_gates, self._room_idx, axis=-1) * bench_gates).astype(
            x.dtype
        )

        eff_exp = mx.repeat(eff_gates, self.d_bench, axis=-1)
        ones = mx.ones((B, L, self.d_shared), dtype=x.dtype)
        gate_full = mx.concatenate([ones, eff_exp], axis=-1)

        h_all = swiglu(self.gate_proj(x), self.up_proj(x)) * gate_full
        return self.down_proj(h_all)


class QuarkLayer(nn.Module):
    def __init__(
        self,
        args: ModelArgs,
        *,
        use_attention: bool,
        modular_ffn: bool,
        dynamic_layer_gate: bool,
    ):
        super().__init__()
        self.use_attention = use_attention
        self.modular_ffn = modular_ffn
        self.has_dynamic_layer_gate = dynamic_layer_gate

        self.norm1 = nn.RMSNorm(args.d_model, eps=args.rms_eps)
        self.norm2 = nn.RMSNorm(args.d_model, eps=args.rms_eps)
        self.mixer = NoPEGQAAttention(args) if use_attention else FastRAMLayer(args)
        self.ffn = (
            HierarchicalModularFFN(args)
            if modular_ffn
            else SwiGLUMlp(args.d_model, args.d_ff_outer)
        )

        if dynamic_layer_gate:
            self.layer_gate_proj = nn.Linear(args.d_model, 1, bias=True)
            self.layer_res_scale = mx.ones((1,), dtype=mx.float32)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | None = None,
        cache: Any | None = None,
        ctx_ema: mx.array | None = None,
    ) -> mx.array:
        scale = None
        if self.has_dynamic_layer_gate:
            layer_g = mx.sigmoid(self.layer_gate_proj(x).astype(mx.float32)).astype(
                x.dtype
            )
            scale = layer_g * self.layer_res_scale.astype(x.dtype)

        m_delta = self.mixer(self.norm1(x), mask=mask, cache=cache)
        x_mid = (x + scale * m_delta) if scale is not None else (x + m_delta)

        h2 = self.norm2(x_mid)
        f_delta = self.ffn(h2, ctx_ema) if self.modular_ffn else self.ffn(h2)
        return (x_mid + scale * f_delta) if scale is not None else (x_mid + f_delta)
