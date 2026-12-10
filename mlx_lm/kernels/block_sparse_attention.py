# Copyright © 2026 MLX-LM Contributors

"""Experimental forward block-sparse prefill attention."""

import math
from functools import lru_cache

import mlx.core as mx

from ._block_mask import BlockMask, build_block_mask
from .sparse_attention import VARIANTS, _HEADER, default_variant, is_available

__all__ = [
    "BlockMask",
    "block_sparse_attention",
    "build_block_mask",
    "dense_attention_reference",
    "supports_block_sparse",
]

_SOURCE = r"""
  using F = SmlaFrag;
  using ScoreTile = SmlaTile<F, 32>;
  using OutTile = SmlaTile<F, DV>;
  constexpr short TM = ScoreTile::kM;

  const int thread_id = thread_index_in_threadgroup;
  const short2 coord = smla_coord<F>(thread_index_in_simdgroup);
  const short fn = coord.x, fm = coord.y;
  const int q_base = threadgroup_position_in_grid.x * BQ;
  const int h = threadgroup_position_in_grid.y;
  const int b = threadgroup_position_in_grid.z;
  const int Q = q_shape[2], K = k_shape[2];
  const int H = q_shape[1], KH = k_shape[1];
  const int q_len = q_lengths[q_lengths_shape[0] == 1 ? 0 : b];
  const int k_len = kv_lengths[kv_lengths_shape[0] == 1 ? 0 : b];
  const int q_tile_count = (Q - 1) / BQ + 1;
  const int mask_b = layout[0] == 1 ? 0 : b;
  const int mask_h = layout[1] == 1 ? 0 : h;
  const long row = (long(mask_b) * layout[1] + mask_h) * q_tile_count
                 + threadgroup_position_in_grid.x;
  const int begin = clamp(row_offsets[row], 0, kv_tiles_shape[0]);
  const int end = clamp(row_offsets[row + 1], begin, kv_tiles_shape[0]);

  const long q_head = (long(b) * H + h) * Q;
  const long kv_head = (long(b) * KH + h / (H / KH)) * K;
  const int qr = int(simdgroup_index_in_threadgroup) * 16 + fm;

  threadgroup T qt[BQ * D];
  threadgroup T kt[32 * D];
  threadgroup T vt[32 * DV];

  OutTile acc;
  SMLA_UNROLL for (short i = 0; i < TM; i++) {
    SMLA_UNROLL for (short n = 0; n < OutTile::kN; n++) acc.f[i][n] = 0;
  }
  float2 m = float2(-FLT_MAX);
  float2 l = 0;

  if (begin < end && q_base < q_len) {
    for (int i = thread_id; i < BQ * D; i += BQ * 2) {
      const int qi = q_base + i / D;
      qt[i] = qi < q_len ? q[(q_head + qi) * D + i % D] : T(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = begin; i < end; i++) {
      const int tile = kv_tiles[i];
      if (uint(tile) >= uint((k_len + long(BK) - 1) / BK)) continue;
      const int part = partial_index[i];
      const long bits_base = long(part) * BQ * (BK / 32);
      if (part >= 0 && bits_base + BQ * (BK / 32) > partial_bits_shape[0]) continue;
      const long tile_base = long(tile) * BK;
      for (int chunk = 0; chunk < BK && tile_base + chunk < k_len; chunk += 32) {
        const int k_base = int(tile_base + chunk);
        for (int j = thread_id; j < 32 * D; j += BQ * 2) {
          const int key = k_base + j / D;
          kt[j] = key < k_len ? k[(kv_head + key) * D + j % D] : T(0);
        }
        for (int j = thread_id; j < 32 * DV; j += BQ * 2) {
          const int key = k_base + j / DV;
          vt[j] = key < k_len ? v[(kv_head + key) * DV + j % DV] : T(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ScoreTile s;
        SMLA_UNROLL for (short r = 0; r < TM; r++) {
          SMLA_UNROLL for (short n = 0; n < ScoreTile::kN; n++) s.f[r][n] = 0;
        }
        QK_UNROLL for (int d = 0; d < D; d += F::kStep) {
          vec<T, F::kQVals> qv[2];
          vec<T, F::kKVals> kv[F::kKeys];
          SMLA_UNROLL for (short r = 0; r < 2; r++) {
            const int base = (qr + 8 * r) * D + d + F::q_offset(fn);
            SMLA_UNROLL for (short c = 0; c < F::kQVals; c++) qv[r][c] = qt[base + c];
          }
          SMLA_UNROLL for (short n = 0; n < F::kKeys; n++) {
            const int base = F::key(n, fn, fm) * D + d + F::k_offset(fn, fm);
            SMLA_UNROLL for (short c = 0; c < F::kKVals; c++) kv[n][c] = kt[base + c];
          }
          F::score(s, qv, kv);
        }

        SMLA_UNROLL for (short r = 0; r < 2; r++) {
          const int local_q = qr + 8 * r;
          const bool live = q_base + local_q < q_len;
          const uint bits = part < 0 ? ~0u :
              partial_bits[bits_base + local_q * (BK / 32) + chunk / 32];
          bool valid[ScoreTile::kCols];
          float mx_row = m[r];
          SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) {
            const short col = ScoreTile::col(c, fn);
            const float score = s.at(r, c) * scale[0];
            const bool finite = (as_type<uint>(score) & 0x7f800000u) != 0x7f800000u;
            valid[c] = live && k_base + col < k_len && (bits & (1u << col)) && finite;
            s.at(r, c) = valid[c] ? score : -FLT_MAX;
            mx_row = max(mx_row, s.at(r, c));
          }
          mx_row = max(mx_row, simd_shuffle_xor(mx_row, ushort(1)));
          mx_row = max(mx_row, simd_shuffle_xor(mx_row, ushort(8)));
          const float factor = l[r] > 0 ? fast::exp(m[r] - mx_row) : 0.f;
          float sum = 0;
          SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) {
            const float p = valid[c] ? fast::exp(s.at(r, c) - mx_row) : 0.f;
            s.at(r, c) = p;
            sum += p;
          }
          sum += simd_shuffle_xor(sum, ushort(1));
          sum += simd_shuffle_xor(sum, ushort(8));
          m[r] = mx_row;
          l[r] = l[r] * factor + sum;
          SMLA_UNROLL for (short c = 0; c < OutTile::kCols; c++) acc.at(r, c) *= factor;
        }

        SMLA_UNROLL for (short key = 0; key < 32 / F::kSize; key++) {
          typename F::template frag<float> p[TM];
          SMLA_UNROLL for (short r = 0; r < TM; r++) p[r] = s.f[r][key];
          SMLA_UNROLL for (short c0 = 0; c0 < OutTile::kCols; c0 += 8) {
            typename F::template frag<T> vv[8 / F::kCols];
            SMLA_UNROLL for (short c = 0; c < 8; c++) {
              SMLA_UNROLL for (short r = 0; r < F::kRows; r++) {
                const int vr = key * F::kSize + fm + 8 * r;
                vv[c / F::kCols][r * F::kCols + c % F::kCols] =
                    vt[vr * DV + F::out_col(c0 + c, fn)];
              }
            }
            F::accumulate(acc.f, c0 / F::kCols, p, vv);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  SMLA_UNROLL for (short r = 0; r < 2; r++) {
    const int qi = q_base + qr + 8 * r;
    if (qi >= Q) continue;
    const long output_row = q_head + qi;
    const float inv = l[r] > 0 ? 1.f / l[r] : 0.f;
    SMLA_UNROLL for (short c = 0; c < OutTile::kCols; c++) {
      out[output_row * DV + F::out_col(c, fn)] = T(acc.at(r, c) * inv);
    }
    WRITE_LSE
  }
"""


@lru_cache(maxsize=4)
def _kernel(variant, return_lse):
    stats = "if (fn == 0) lse[output_row] = l[r] > 0 ? m[r] + log(l[r]) : -INFINITY;"
    source = _SOURCE.replace("WRITE_LSE", stats if return_lse else "").replace(
        "QK_UNROLL", f'_Pragma("clang loop unroll_count({variant.qk_unroll})")'
    )
    return mx.fast.metal_kernel(
        name=f"block_sparse_{variant.name}" + ("_lse" if return_lse else ""),
        input_names=[
            "q",
            "k",
            "v",
            "row_offsets",
            "kv_tiles",
            "partial_index",
            "partial_bits",
            "q_lengths",
            "kv_lengths",
            "layout",
            "scale",
        ],
        output_names=["out", "lse"] if return_lse else ["out"],
        header=_HEADER + variant.header,
        source=source,
    )


def _validate(q, k, v, mask, scale):
    if any(x.ndim != 4 or x.size == 0 for x in (q, k, v)):
        raise ValueError(
            "q, k, and v must be nonempty [batch, head, token, width] arrays"
        )
    b, h, qt, d = q.shape
    kb, kh, kt, kd = k.shape
    if kb != b or v.shape[:3] != k.shape[:3] or d != kd or h % kh:
        raise ValueError("q, k, and v must have compatible shapes for GQA")
    if (qt, kt) != (mask.q_tokens, mask.kv_tokens):
        raise ValueError("block mask token extents must match q and k")
    if (
        q.dtype not in (mx.float16, mx.bfloat16, mx.float32)
        or k.dtype != q.dtype
        or v.dtype != q.dtype
    ):
        raise ValueError("q, k, and v must share a supported floating-point dtype")
    mask._check_shape(b, h)
    scale = d**-0.5 if scale is None else float(scale)
    if not math.isfinite(scale) or abs(scale) > mx.finfo(mx.float32).max:
        raise ValueError("scale must be finite in float32")
    return scale


def supports_block_sparse(q, k, v, mask, *, variant=None):
    """Check Metal dispatch eligibility for otherwise compatible inputs."""
    variant = default_variant() if variant is None else variant
    if (
        variant not in VARIANTS
        or not is_available(variant)
        or mx.default_device() != mx.gpu
    ):
        return False
    d, dv = q.shape[-1], v.shape[-1]
    return (
        q.dtype in (mx.float16, mx.bfloat16)
        and k.dtype == v.dtype == q.dtype
        and mask.block_q in (16, 32, 64)
        and mask.block_kv in (32, 64, 128)
        and 0 < d <= 256
        and d % VARIANTS[variant].step == 0
        and 0 < dv <= 256
        and dv % 32 == 0
        and 2 * (mask.block_q * d + 32 * (d + dv)) <= 32 * 1024
    )


def _dense_reference(q, k, v, mask, scale, return_lse, max_elements):
    b, h, qt, d = q.shape
    kh, kt = k.shape[1:3]
    keep = mask.dense(b, h, max_elements=max_elements).reshape(
        -1,
        kh if mask.mask_heads > 1 else 1,
        h // kh if mask.mask_heads > 1 else 1,
        qt,
        kt,
    )
    qf = q.astype(mx.float32).reshape(b, kh, h // kh, qt, d)
    kf = k.astype(mx.float32)[:, :, None]
    vf = v.astype(mx.float32)[:, :, None]
    scores = (qf @ kf.swapaxes(-1, -2)) * scale
    keep = keep & mx.isfinite(scores)
    scores = mx.where(keep, scores, -mx.inf)
    live = mx.any(keep, axis=-1, keepdims=True)
    safe_scores = mx.where(live, scores, 0)
    probs = mx.where(keep, mx.softmax(safe_scores, axis=-1), 0)
    out = (probs @ vf).reshape(b, h, qt, v.shape[-1]).astype(q.dtype)
    if return_lse:
        lse = mx.where(live, mx.logsumexp(safe_scores, axis=-1, keepdims=True), -mx.inf)
        return out, lse.reshape(b, h, qt)
    return out


def dense_attention_reference(
    q, k, v, mask, *, scale=None, return_lse=False, max_elements=16_777_216
):
    """Compute FP32 attention from the expanded mask with a bounded score grid."""
    scale = _validate(q, k, v, mask, scale)
    return _dense_reference(q, k, v, mask, scale, return_lse, max_elements)


def block_sparse_attention(
    q,
    k,
    v,
    mask,
    *,
    scale=None,
    backend="auto",
    return_lse=False,
    max_dense_elements=16_777_216,
):
    """Run forward attention with an optional FP32 log-normalizer.

    Backend can be auto, reference, simdgroup_matrix, or tensor_ops. Auto
    uses the bounded reference when Metal cannot run the inputs. A forced
    Metal backend raises on unsupported inputs. The Metal path is forward only.
    """
    scale = _validate(q, k, v, mask, scale)
    if backend not in ("auto", "reference", *VARIANTS):
        raise ValueError(f"unknown block-sparse backend {backend!r}")
    variant = default_variant() if backend == "auto" else backend
    if backend == "reference" or not supports_block_sparse(
        q, k, v, mask, variant=variant
    ):
        if backend in VARIANTS:
            raise ValueError(f"{backend} does not support these block-sparse inputs")
        return _dense_reference(q, k, v, mask, scale, return_lse, max_dense_elements)

    b, h, qt, d = q.shape
    dv = v.shape[-1]
    shape = (b, h, qt, dv)
    if not mask.kv_tiles.size:
        out = mx.zeros(shape, dtype=q.dtype)
        return (out, mx.full((b, h, qt), -mx.inf, mx.float32)) if return_lse else out

    nthreads = 2 * mask.block_q
    results = _kernel(VARIANTS[variant], return_lse)(
        inputs=[
            q,
            k,
            v,
            *mask._metal_inputs,
            mx.array([mask.mask_batches, mask.mask_heads], mx.int32),
            mx.array([scale], mx.float32),
        ],
        template=[
            ("T", q.dtype),
            ("D", d),
            ("DV", dv),
            ("BQ", mask.block_q),
            ("BK", mask.block_kv),
        ],
        grid=(nthreads * mask.q_tile_count, h, b),
        threadgroup=(nthreads, 1, 1),
        output_shapes=[shape, (b, h, qt)] if return_lse else [shape],
        output_dtypes=[q.dtype, mx.float32] if return_lse else [q.dtype],
    )
    return tuple(results) if return_lse else results[0]
