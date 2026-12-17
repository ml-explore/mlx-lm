# Copyright © 2025 Apple Inc.

"""BitNet's ternary matmul Metal kernel."""

import mlx.core as mx

__all__ = [
    "bitlinear_matmul",
    "make_bitlinear_kernel",
]


def make_bitlinear_kernel():
    """
    Custom Metal kernel that performs matrix multiplication directly on
    packed weights and scales the output. This eliminates the need to
    store unpacked weights in memory.
    """
    source = """
    constexpr int M = 4;
    constexpr int BLOCK = 32;

    uint tid = thread_position_in_grid.y;
    uint in_offset = thread_position_in_grid.x;

    uint batch_idx = tid / (out_features / 4);
    uint row_idx = tid % (out_features / 4);

    float sum[4] = {0.0};

    for (uint i = in_offset * M; i < in_features; i += BLOCK * M) {
        float v[M];
        for (int j=0; j<M; j++) {
            v[j] = x[batch_idx * in_features + i + j];
        }

        for (int j=0; j<M; j++) {
            uint8_t w = packed_weights[row_idx * in_features + i + j];
            sum[0] += v[j] * ((w & 3) - 1);
            sum[1] += v[j] * (((w >> 2) & 3) - 1);
            sum[2] += v[j] * (((w >> 4) & 3) - 1);
            sum[3] += v[j] * (((w >> 6) & 3) - 1);
        }
    }

    for (int j=0; j<4; j++) {
        sum[j] = simd_sum(sum[j]);
    }

    // Apply weight scaling by diving them or multiplying them
    if (in_offset == 0) {
        float scale = invert_weight_scales ? 1 / weight_scale[0] : weight_scale[0];
        for (int i=0; i<4; i++) {
            out[batch_idx * out_features + row_idx + i * (out_features/4)] = static_cast<T>(sum[i] * scale);
        }
    }
    """

    return mx.fast.metal_kernel(
        name="bitlinear_matmul",
        input_names=["x", "packed_weights", "weight_scale"],
        output_names=["out"],
        source=source,
    )


def make_bitlinear_batched_kernel():
    """
    Reuse each packed weight across M_BLK tokens in registers.
    """
    source = """
    uint lane = thread_position_in_threadgroup.x;
    uint sg_id = thread_position_in_threadgroup.y;
    uint row_q = threadgroup_position_in_grid.x * 4u + sg_id;
    uint m0 = threadgroup_position_in_grid.y * M_BLK;

    uint N_q = out_features >> 2;
    if (row_q >= N_q) return;

    uint M = x_shape[0];
    uint K = in_features;
    uint K4 = K >> 2;

    const device uint* w_u32 = (const device uint*)(packed_weights + row_q * K);
    const device vec<T, 4>* x4 = (const device vec<T, 4>*)x;

    float s0[M_BLK];
    float s1[M_BLK];
    float s2[M_BLK];
    float s3[M_BLK];
    #pragma unroll
    for (uint m = 0u; m < M_BLK; ++m) {
        s0[m] = 0.0f; s1[m] = 0.0f; s2[m] = 0.0f; s3[m] = 0.0f;
    }

    for (uint k4 = lane; k4 < K4; k4 += 32u) {
        uint pw = w_u32[k4];
        uint b0 = pw & 255u;
        uint b1 = (pw >> 8) & 255u;
        uint b2 = (pw >> 16) & 255u;
        uint b3 = pw >> 24;

        float4 w_r0 = float4(float(int(b0 & 3u) - 1),        float(int(b1 & 3u) - 1),        float(int(b2 & 3u) - 1),        float(int(b3 & 3u) - 1));
        float4 w_r1 = float4(float(int((b0 >> 2) & 3u) - 1), float(int((b1 >> 2) & 3u) - 1), float(int((b2 >> 2) & 3u) - 1), float(int((b3 >> 2) & 3u) - 1));
        float4 w_r2 = float4(float(int((b0 >> 4) & 3u) - 1), float(int((b1 >> 4) & 3u) - 1), float(int((b2 >> 4) & 3u) - 1), float(int((b3 >> 4) & 3u) - 1));
        float4 w_r3 = float4(float(int((b0 >> 6) & 3u) - 1), float(int((b1 >> 6) & 3u) - 1), float(int((b2 >> 6) & 3u) - 1), float(int((b3 >> 6) & 3u) - 1));

        #pragma unroll
        for (uint m = 0u; m < M_BLK; ++m) {
            uint gm = m0 + m;
            if (gm < M) {
                float4 xv = float4(x4[gm * K4 + k4]);
                s0[m] += metal::dot(xv, w_r0);
                s1[m] += metal::dot(xv, w_r1);
                s2[m] += metal::dot(xv, w_r2);
                s3[m] += metal::dot(xv, w_r3);
            }
        }
    }

    float scale = invert_weight_scales ? (1 / weight_scale[0]) : weight_scale[0];
    #pragma unroll
    for (uint m = 0u; m < M_BLK; ++m) {
        float v0 = simd_sum(s0[m]);
        float v1 = simd_sum(s1[m]);
        float v2 = simd_sum(s2[m]);
        float v3 = simd_sum(s3[m]);
        uint gm = m0 + m;
        if (lane == 0u && gm < M) {
            uint ob = gm * out_features + row_q;
            out[ob]            = static_cast<T>(v0 * scale);
            out[ob + N_q]      = static_cast<T>(v1 * scale);
            out[ob + 2u * N_q] = static_cast<T>(v2 * scale);
            out[ob + 3u * N_q] = static_cast<T>(v3 * scale);
        }
    }
    """

    return mx.fast.metal_kernel(
        name="bitlinear_matmul_batched",
        input_names=["x", "packed_weights", "weight_scale"],
        output_names=["out"],
        source=source,
    )


def make_bitlinear_simdgroup_kernel():
    """
    Load a 16x16 packed weight tile once, then unpack one quarter per SIMD group.
    """
    source = """
    threadgroup T X_sh[16 * 16];
    threadgroup uint P_sh[16 * 4];
    threadgroup T W_sh[4][16 * 16];
    threadgroup float Out_sh[4][16 * 16];

    uint lane = thread_position_in_threadgroup.x;
    uint sg_id = thread_position_in_threadgroup.y;
    uint tid = sg_id * 32u + lane;

    uint tg_x = threadgroup_position_in_grid.x;
    uint tg_y = threadgroup_position_in_grid.y;
    uint m0 = tg_y * 16u;
    uint q0 = tg_x * 16u;

    uint M = x_shape[0];
    uint K = in_features;
    uint K4 = K >> 2;
    uint N_q = out_features >> 2;
    bool has_hi_m = (m0 + 8u < M);

    threadgroup T* w_buf = W_sh[sg_id];
    threadgroup float* o_buf = Out_sh[sg_id];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint lane_r = lane >> 1;
    uint lane_h = lane & 1u;
    uint shift = sg_id * 2u;

    const device uint* pw_u32 = (const device uint*)packed_weights;
    uint pr = tid >> 2;
    uint pw_c = tid & 3u;
    bool valid_p = (tid < 64u) && (q0 + pr < N_q);

    for (uint k0 = 0u; k0 < K; k0 += 16u) {
        #pragma unroll
        for (uint e = 0u; e < 2u; ++e) {
            uint idx = tid + e * 128u;
            uint mr = idx >> 4;
            uint kc = idx & 15u;
            uint gm = m0 + mr;
            X_sh[idx] = (gm < M) ? x[gm * K + k0 + kc] : T(0);
        }

        if (tid < 64u) {
            P_sh[tid] = valid_p ? pw_u32[(q0 + pr) * K4 + (k0 >> 2) + pw_c] : 0x55555555u;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint p0 = P_sh[lane_r * 4u + lane_h * 2u] >> shift;
        uint p1 = P_sh[lane_r * 4u + lane_h * 2u + 1u] >> shift;
        vec<T, 4> w0 = vec<T, 4>(short4(p0 & 3u, (p0 >> 8) & 3u, (p0 >> 16) & 3u, (p0 >> 24) & 3u) - 1);
        vec<T, 4> w1 = vec<T, 4>(short4(p1 & 3u, (p1 >> 8) & 3u, (p1 >> 16) & 3u, (p1 >> 24) & 3u) - 1);
        threadgroup vec<T, 4>* dst = (threadgroup vec<T, 4>*)(w_buf + lane_r * 16u + lane_h * 8u);
        dst[0] = w0;
        dst[1] = w1;

        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<T, 8, 8> x00, x01;
        simdgroup_load(x00, X_sh + 0u * 16u + 0u, 16);
        simdgroup_load(x01, X_sh + 0u * 16u + 8u, 16);

        simdgroup_matrix<T, 8, 8> wt00, wt10, wt01, wt11;
        simdgroup_load(wt00, w_buf + 0u * 16u + 0u, 16, ulong2(0, 0), true);
        simdgroup_load(wt10, w_buf + 0u * 16u + 8u, 16, ulong2(0, 0), true);
        simdgroup_load(wt01, w_buf + 8u * 16u + 0u, 16, ulong2(0, 0), true);
        simdgroup_load(wt11, w_buf + 8u * 16u + 8u, 16, ulong2(0, 0), true);

        simdgroup_multiply_accumulate(acc00, x00, wt00, acc00);
        simdgroup_multiply_accumulate(acc00, x01, wt10, acc00);
        simdgroup_multiply_accumulate(acc01, x00, wt01, acc01);
        simdgroup_multiply_accumulate(acc01, x01, wt11, acc01);

        if (has_hi_m) {
            simdgroup_matrix<T, 8, 8> x10, x11;
            simdgroup_load(x10, X_sh + 8u * 16u + 0u, 16);
            simdgroup_load(x11, X_sh + 8u * 16u + 8u, 16);
            simdgroup_multiply_accumulate(acc10, x10, wt00, acc10);
            simdgroup_multiply_accumulate(acc10, x11, wt10, acc10);
            simdgroup_multiply_accumulate(acc11, x10, wt01, acc11);
            simdgroup_multiply_accumulate(acc11, x11, wt11, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, o_buf + 0u * 16u + 0u, 16);
    simdgroup_store(acc01, o_buf + 0u * 16u + 8u, 16);
    if (has_hi_m) {
        simdgroup_store(acc10, o_buf + 8u * 16u + 0u, 16);
        simdgroup_store(acc11, o_buf + 8u * 16u + 8u, 16);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float scale = invert_weight_scales ? (1 / weight_scale[0]) : weight_scale[0];
    uint c = lane & 15u;
    uint m_start = (lane >> 4) * 8u;
    if (q0 + c < N_q) {
        uint out_col = sg_id * N_q + q0 + c;
        for (uint dm = 0u; dm < 8u; ++dm) {
            uint lm = m_start + dm;
            uint gm = m0 + lm;
            if (gm < M) {
                out[gm * out_features + out_col] = static_cast<T>(o_buf[lm * 16u + c] * scale);
            }
        }
    }
    """

    return mx.fast.metal_kernel(
        name="bitlinear_matmul_simdgroup",
        input_names=["x", "packed_weights", "weight_scale"],
        output_names=["out"],
        source=source,
    )


_bitlinear_kernel = make_bitlinear_kernel()
_bitlinear_batched_kernel = make_bitlinear_batched_kernel()
_bitlinear_simdgroup_kernel = make_bitlinear_simdgroup_kernel()


def bitlinear_matmul(
    x: mx.array,
    packed_weights: mx.array,
    weight_scale: mx.array,
    *,
    out_features: int,
    invert_weight_scales: bool,
) -> mx.array:
    """x times the ternary weights, packed four to a byte."""
    original_shape = x.shape
    if len(original_shape) > 2:
        x = x.reshape(-1, original_shape[-1])
    total_batch_elements, in_features = x.shape

    dtype = weight_scale.dtype
    assert x.dtype == dtype, "Wrong type for input."
    template = [
        ("T", dtype),
        ("invert_weight_scales", invert_weight_scales),
        ("in_features", in_features),
        ("out_features", out_features),
    ]
    n_q = out_features // 4
    if (
        total_batch_elements >= 2
        and dtype in (mx.float16, mx.bfloat16)
        and in_features % 4 == 0
        and out_features % 4 == 0
    ):
        threadgroup = (32, 4, 1)
        if total_batch_elements >= 7 and in_features % 16 == 0:
            kernel = _bitlinear_simdgroup_kernel
            grid = ((n_q + 15) // 16 * 32, (total_batch_elements + 15) // 16 * 4, 1)
        else:
            kernel = _bitlinear_batched_kernel
            m_blk = min(total_batch_elements, 4)
            template.append(("M_BLK", m_blk))
            grid = (
                (n_q + 3) // 4 * 32,
                (total_batch_elements + m_blk - 1) // m_blk * 4,
                1,
            )
    else:
        kernel = _bitlinear_kernel
        grid = (32, total_batch_elements * out_features // 4, 1)
        threadgroup = (32, 1, 1)

    out = kernel(
        inputs=[x, packed_weights, weight_scale],
        template=template,
        grid=grid,
        threadgroup=threadgroup,
        output_shapes=[(total_batch_elements, out_features)],
        output_dtypes=[dtype],
    )[0]

    if len(original_shape) > 2:
        out = out.reshape(*original_shape[:-1], out_features)
    return out
