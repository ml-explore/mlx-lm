# Copyright © 2026 Apple Inc.

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.qwen4_exp.config import VisionArgs

__all__ = [
    "VisionModel",
]


def _rotate(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    x = x.astype(mx.float32)
    return x * cos + mx.concatenate([-x[..., half:], x[..., :half]], axis=-1) * sin


class VisionAttention(nn.Module):
    def __init__(self, dims: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dims, 3 * dims, bias=True)
        self.proj = nn.Linear(dims, dims, bias=True)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        N, D = x.shape
        q, k, v = self.qkv(x).reshape(N, 3, self.num_heads, -1).transpose(1, 0, 2, 3)
        q = _rotate(q, cos, sin).astype(x.dtype)
        k = _rotate(k, cos, sin).astype(x.dtype)
        q, k, v = (t.transpose(1, 0, 2)[None] for t in (q, k, v))
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5)
        return self.proj(out[0].transpose(1, 0, 2).reshape(N, D))


class VisionMLP(nn.Module):
    def __init__(self, dims: int, hidden: int):
        super().__init__()
        self.linear_fc1 = nn.Linear(dims, hidden, bias=True)
        self.linear_fc2 = nn.Linear(hidden, dims, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear_fc2(nn.gelu_approx(self.linear_fc1(x)))


class VisionBlock(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.norm1 = nn.LayerNorm(args.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(args.hidden_size, eps=1e-6)
        self.attn = VisionAttention(args.hidden_size, args.num_heads)
        self.mlp = VisionMLP(args.hidden_size, args.intermediate_size)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        patch = args.in_channels * args.temporal_patch_size * args.patch_size**2
        self.proj = nn.Linear(patch, args.hidden_size, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.proj(x)


class PatchMerger(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.dims = args.hidden_size * args.spatial_merge_size**2
        self.norm = nn.LayerNorm(args.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.dims, self.dims, bias=True)
        self.linear_fc2 = nn.Linear(self.dims, args.out_hidden_size, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.norm(x).reshape(-1, self.dims)
        return self.linear_fc2(nn.gelu(self.linear_fc1(x)))


class VisionModel(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.patch_size = args.patch_size
        self.merge = args.spatial_merge_size
        self.temporal = args.temporal_patch_size
        self.side = int(args.num_position_embeddings**0.5)
        self.patch_embed = PatchEmbed(args)
        self.pos_embed = nn.Embedding(args.num_position_embeddings, args.hidden_size)
        self.blocks = [VisionBlock(args) for _ in range(args.depth)]
        self.merger = PatchMerger(args)
        theta = (args.rope_parameters or {}).get("rope_theta", 10000.0)
        dims = args.hidden_size // args.num_heads // 2
        self._inv_freq = theta ** (-mx.arange(0, dims, 2, dtype=mx.float32) / dims)

    def __call__(self, pixels: mx.array) -> mx.array:
        """One image (C, H, W) to one row per merged patch."""
        C, H, W = pixels.shape
        P, M, T = self.patch_size, self.merge, self.temporal
        gh, gw = H // P, W // P
        # As the HF processor: merge-block order, the frame repeated over T.
        x = pixels.reshape(C, gh // M, M, P, gw // M, M, P)
        x = x.transpose(1, 4, 2, 5, 0, 3, 6)[..., None, :, :]
        x = mx.broadcast_to(x, x.shape[:5] + (T, P, P)).reshape(gh * gw, -1)
        h = self.patch_embed(x.astype(self.patch_embed.proj.weight.dtype))

        shape = (gh // M, gw // M, M, M)
        rows = mx.broadcast_to(mx.arange(gh).reshape(gh // M, 1, M, 1), shape)
        cols = mx.broadcast_to(mx.arange(gw).reshape(1, gw // M, 1, M), shape)
        rows, cols = rows.reshape(-1), cols.reshape(-1)
        h = h + self._position_embedding(rows, cols, gh, gw).astype(h.dtype)

        freqs = mx.concatenate(
            [rows[:, None] * self._inv_freq, cols[:, None] * self._inv_freq], axis=-1
        )
        freqs = mx.concatenate([freqs, freqs], axis=-1)[:, None]
        cos, sin = mx.cos(freqs), mx.sin(freqs)
        for block in self.blocks:
            h = block(h, cos, sin)
        return self.merger(h)

    def _position_embedding(
        self, rows: mx.array, cols: mx.array, gh: int, gw: int
    ) -> mx.array:
        """The learned grid resampled to (gh, gw), bilinear, corners aligned."""

        def taps(i: mx.array, n: int) -> tuple[mx.array, mx.array]:
            src = i.astype(mx.float32) * (self.side - 1) / max(n - 1, 1)
            lo = mx.floor(src)
            frac = src - lo
            lo = lo.astype(mx.int32)
            idx = mx.stack([lo, mx.minimum(lo + 1, self.side - 1)], axis=-1)
            return idx, mx.stack([1 - frac, frac], axis=-1)

        (ri, rw), (ci, cw) = taps(rows, gh), taps(cols, gw)
        idx = (ri[:, :, None] * self.side + ci[:, None, :]).reshape(-1, 4)
        w = (rw[:, :, None] * cw[:, None, :]).reshape(-1, 4, 1)
        return (self.pos_embed(idx) * w).sum(axis=1)
