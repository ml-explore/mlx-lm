"""Distinct-expert MoE kernel for MLX (Apple GPU).

MLX's stock path (SwitchGLU -> gather_qmm) does the work per (row, expert)
pair: if 8 rows all pick expert 5, expert 5's weights are streamed 8 times.
At decode/verify sizes the expert matmuls are memory-bound, so that makes
verify cost grow with pairs instead of with distinct experts.

This kernel reads each distinct expert's weights ONCE per call and applies
them to every row that chose it.

Structure (two dispatches, no cross-threadgroup synchronization):

  kernel 1 (gate_up): h[p, :] = silu(Wg[e] x_r) * (Wu[e] x_r)   for every pair p=(r, k)
  kernel 2 (down):    y[p, :] = Wd[e] h[p, :]

  Work unit: one threadgroup = (slot, tile). A slot is one distinct expert; a
  tile is NSG consecutive output neurons, one per simdgroup. The simdgroup's
  32 lanes stride over the packed weight row (coalesced uint32 loads),
  dequantize each word once, and FMA it into an accumulator per row of that
  expert (at most MAXR rows). simd_sum reduces at the end.

  Task table: every threadgroup rebuilds the (tiny) table "distinct experts ->
  pairs" from the routing indices in threadgroup memory (P = rows*top_k <= 256
  entries, O(P^2) integer compares). That costs a few hundred cycles but
  needs no extra dispatch and no host round trip. Slots beyond the number of
  distinct experts exit immediately.

  Kernel 1 -> kernel 2 is a true dependency (a down tile of expert e needs
  all of h for e's pairs), which is what a single-dispatch version would
  have to synchronize across threadgroups (global barrier or per-expert
  ready counters). This two-dispatch version is the baseline for that study.

Weights use MLX's affine quantization unchanged: W = scale * q + bias, q packed
lowest bits first into uint32, group size along the input dimension. Gate and
up must share bits/group; down may differ (Granite: 4-bit gate/up, 8-bit down).
Math is float32 (activations, dequantized weights, accumulators); the output
is cast back to the input dtype.
"""

import math

import mlx.core as mx

NSG = 8           # simdgroups (= output neurons) per threadgroup
TG = 32 * NSG     # threads per threadgroup
MAX_PAIRS = TG    # task table lives in one threadgroup: rows * top_k <= 256

# ---------------------------------------------------------------------------
# Metal source. INPUT_ROW_BASE / STORE are filled in per kernel.
# ---------------------------------------------------------------------------

_TABLE = r"""
    const uint tid  = thread_position_in_threadgroup.x;
    const uint tg   = threadgroup_position_in_grid.x;
    const uint lane = tid & 31u;
    const uint sg   = tid >> 5;

    const int IN  = dims[0];   // input dim of this projection
    const int OUT = dims[1];   // output dim
    const int K   = dims[2];   // top-k
    const int P   = dims[3];   // pairs = rows * K
    const int NT  = dims[4];   // tiles per slot = ceil(OUT / NSG)

    // ---- task table: distinct experts in order of first appearance ----
    threadgroup int t_e[256];
    threadgroup int t_first[256];
    threadgroup int slot_e[256];

    if ((int)tid < P) t_e[tid] = (int)idx[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((int)tid < P) {
        int e = t_e[tid];
        int f = 1;
        for (int q = 0; q < (int)tid; q++) { if (t_e[q] == e) { f = 0; break; } }
        t_first[tid] = f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((int)tid < P && t_first[tid] != 0) {
        int s = 0;
        for (int q = 0; q < (int)tid; q++) s += t_first[q];
        slot_e[s] = t_e[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int nslots = 0;
    for (int q = 0; q < P; q++) nslots += t_first[q];

    const int slot = (int)tg / NT;
    const int o    = ((int)tg % NT) * NSG + (int)sg;   // this simdgroup's output neuron
    if (slot >= nslots || o >= OUT) return;            // no barriers after this point

    const int e = slot_e[slot];
    int pr[MAXR];                                      // pairs routed to expert e
    int cnt = 0;
    for (int q = 0; q < P; q++) {
        if (t_e[q] == e && cnt < MAXR) { pr[cnt] = q; cnt++; }
    }

    constexpr int  PER  = 32 / BITS;                   // values per uint32
    constexpr uint MASK = (1u << BITS) - 1u;
    const int WPR = IN / PER;                          // uint32 words per weight row
    const int GPR = IN / GS;                           // quant groups per weight row
    const size_t wrow = (size_t)e * (size_t)OUT + (size_t)o;
"""

_GATE_UP = _TABLE + r"""
    const device uint32_t* wg = wq_g + wrow * WPR;
    const device uint32_t* wu = wq_u + wrow * WPR;
    const size_t srow = wrow * GPR;

    int xb[MAXR];
    for (int i = 0; i < MAXR; i++) xb[i] = (i < cnt) ? (pr[i] / K) * IN : 0;

    float ag[MAXR];
    float au[MAXR];
    for (int i = 0; i < MAXR; i++) { ag[i] = 0.0f; au[i] = 0.0f; }

    for (int w = (int)lane; w < WPR; w += 32) {
        const uint qg = wg[w];
        const uint qu = wu[w];
        const int c0 = w * PER;
        const int gi = c0 / GS;
        const float sgv = static_cast<float>(s_g[srow + gi]);
        const float bgv = static_cast<float>(b_g[srow + gi]);
        const float suv = static_cast<float>(s_u[srow + gi]);
        const float buv = static_cast<float>(b_u[srow + gi]);
        float vg[PER];
        float vu[PER];
        for (int t = 0; t < PER; t++) {
            vg[t] = static_cast<float>((qg >> (t * BITS)) & MASK) * sgv + bgv;
            vu[t] = static_cast<float>((qu >> (t * BITS)) & MASK) * suv + buv;
        }
        for (int i = 0; i < MAXR; i++) {
            if (i < cnt) {
                float a = ag[i];
                float b = au[i];
                for (int t = 0; t < PER; t++) {
                    const float xv = static_cast<float>(x[xb[i] + c0 + t]);
                    a = fma(vg[t], xv, a);
                    b = fma(vu[t], xv, b);
                }
                ag[i] = a;
                au[i] = b;
            }
        }
    }
    for (int i = 0; i < MAXR; i++) {
        const float g = simd_sum(ag[i]);
        const float u = simd_sum(au[i]);
        if (lane == 0 && i < cnt) {
            h[(size_t)pr[i] * (size_t)OUT + (size_t)o] = (g / (1.0f + metal::exp(-g))) * u;
        }
    }
"""

_DOWN = _TABLE + r"""
    const device uint32_t* wd = wq_d + wrow * WPR;
    const size_t srow = wrow * GPR;

    int hb[MAXR];
    for (int i = 0; i < MAXR; i++) hb[i] = (i < cnt) ? pr[i] * IN : 0;

    float ay[MAXR];
    for (int i = 0; i < MAXR; i++) ay[i] = 0.0f;

    for (int w = (int)lane; w < WPR; w += 32) {
        const uint qd = wd[w];
        const int c0 = w * PER;
        const int gi = c0 / GS;
        const float sdv = static_cast<float>(s_d[srow + gi]);
        const float bdv = static_cast<float>(b_d[srow + gi]);
        float vd[PER];
        for (int t = 0; t < PER; t++) {
            vd[t] = static_cast<float>((qd >> (t * BITS)) & MASK) * sdv + bdv;
        }
        for (int i = 0; i < MAXR; i++) {
            if (i < cnt) {
                float a = ay[i];
                for (int t = 0; t < PER; t++) {
                    a = fma(vd[t], hin[hb[i] + c0 + t], a);
                }
                ay[i] = a;
            }
        }
    }
    for (int i = 0; i < MAXR; i++) {
        const float v = simd_sum(ay[i]);
        if (lane == 0 && i < cnt) {
            y[(size_t)pr[i] * (size_t)OUT + (size_t)o] = v;
        }
    }
"""

# ---------------------------------------------------------------------------
# v1: simdgroup-matrix tiles (rows <= 8)
#
# v0 is load-bound: every (row, output) dot product re-reads all IN activations
# one scalar at a time. v1 makes each simdgroup compute an 8-output x 8-row
# tile with Apple's 8x8 simdgroup matrix multiply-accumulate:
#   A = 8 rows of activations (loaded straight from device memory as 8x8 blocks)
#   B = 8 x KC dequantized weights of this expert, staged in threadgroup memory
# Each weight word is dequantized exactly once per call (weights stay read-once),
# and activations are shared by 8 outputs.
#
# Kernel 1 multiplies ALL rows (padded to 8) by expert e's weights and keeps
# only the rows routed to e: the extra MMA work is cheap, and it needs no
# gather. It writes h in an expert-grouped layout hg[slot*8 + i, :] (i = i-th
# pair routed to that expert) so kernel 2 can load its A blocks contiguously.
# ---------------------------------------------------------------------------

_HEADER_V1 = r"""
#include <metal_simdgroup_matrix>
using namespace metal;
"""

_TABLE_V1 = r"""
    const uint tid  = thread_position_in_threadgroup.x;
    const uint tg   = threadgroup_position_in_grid.x;
    const uint lane = tid & 31u;
    const uint sg   = tid >> 5;

    const int IN  = dims[0];
    const int OUT = dims[1];
    const int K   = dims[2];
    const int P   = dims[3];
    const int NT  = dims[4];   // tiles per slot = ceil(OUT / (8 * NSG))

    threadgroup int t_e[64];
    threadgroup int t_first[64];
    threadgroup int slot_e[64];

    if ((int)tid < P) t_e[tid] = (int)idx[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((int)tid < P) {
        int e = t_e[tid];
        int f = 1;
        for (int q = 0; q < (int)tid; q++) { if (t_e[q] == e) { f = 0; break; } }
        t_first[tid] = f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((int)tid < P && t_first[tid] != 0) {
        int s = 0;
        for (int q = 0; q < (int)tid; q++) s += t_first[q];
        slot_e[s] = t_e[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int nslots = 0;
    for (int q = 0; q < P; q++) nslots += t_first[q];

    const int slot = (int)tg / NT;
    const int o0   = (((int)tg % NT) * NSG + (int)sg) * 8;   // first of this simdgroup's 8 outputs
    if (slot >= nslots || o0 >= OUT) return;                  // only simdgroup barriers below

    const int e = slot_e[slot];
    int pr[8];
    int cnt = 0;
    for (int q = 0; q < P; q++) {
        if (t_e[q] == e && cnt < 8) { pr[cnt] = q; cnt++; }
    }

    constexpr int  PER  = 32 / BITS;
    constexpr uint MASK = (1u << BITS) - 1u;
    constexpr int  VPL  = KC / 4;          // weight values each lane dequantizes per chunk
    constexpr int  WPL  = VPL / PER;       // uint32 words each lane loads per chunk
    const int WPR = IN / PER;
    const int GPR = IN / GS;
    const int n    = (int)(lane >> 2);     // which of the 8 outputs this lane stages
    const int part = (int)(lane & 3u);     // which quarter of the KC-wide chunk
    const size_t wrow = (size_t)e * (size_t)OUT + (size_t)(o0 + n);
"""

_GATE_UP_V1 = _TABLE_V1 + r"""
    threadgroup float Bg[NSG][8][KC];
    threadgroup float Bu[NSG][8][KC];
    threadgroup float Cs[NSG][2][64];

    const device uint32_t* wg = wq_g + wrow * WPR;
    const device uint32_t* wu = wq_u + wrow * WPR;
    const size_t srow = wrow * GPR;

    simdgroup_float8x8 Cg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Cu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 A;
    simdgroup_float8x8 B;

    for (int kc = 0; kc < IN; kc += KC) {
        const int c0 = kc + part * VPL;
        const int gi = c0 / GS;
        const float sgv = static_cast<float>(s_g[srow + gi]);
        const float bgv = static_cast<float>(b_g[srow + gi]);
        const float suv = static_cast<float>(s_u[srow + gi]);
        const float buv = static_cast<float>(b_u[srow + gi]);
        for (int wi = 0; wi < WPL; wi++) {
            const uint qg = wg[c0 / PER + wi];
            const uint qu = wu[c0 / PER + wi];
            for (int t = 0; t < PER; t++) {
                const int col = part * VPL + wi * PER + t;
                Bg[sg][n][col] = static_cast<float>((qg >> (t * BITS)) & MASK) * sgv + bgv;
                Bu[sg][n][col] = static_cast<float>((qu >> (t * BITS)) & MASK) * suv + buv;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < KC; kk += 8) {
            simdgroup_load(A, xa + kc + kk, IN);
            simdgroup_load(B, &Bg[sg][0][kk], KC, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(Cg, A, B, Cg);
            simdgroup_load(B, &Bu[sg][0][kk], KC, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(Cu, A, B, Cu);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(Cg, &Cs[sg][0][0], 8);
    simdgroup_store(Cu, &Cs[sg][1][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (int j = (int)lane; j < 64; j += 32) {
        const int r  = j >> 3;    // activation row
        const int nn = j & 7;     // output within the tile
        for (int i = 0; i < 8; i++) {
            if (i < cnt && pr[i] / K == r) {
                const float g = Cs[sg][0][j];
                const float u = Cs[sg][1][j];
                hg[((size_t)slot * 8 + (size_t)i) * (size_t)OUT + (size_t)(o0 + nn)] =
                    (g / (1.0f + metal::exp(-g))) * u;
            }
        }
    }
"""

_DOWN_V1 = _TABLE_V1 + r"""
    threadgroup float Bd[NSG][8][KC];
    threadgroup float Cs[NSG][64];

    const device uint32_t* wd = wq_d + wrow * WPR;
    const size_t srow = wrow * GPR;
    const device float* ha = hg + (size_t)slot * 8 * (size_t)IN;   // this expert's 8 h rows

    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 A;
    simdgroup_float8x8 B;

    for (int kc = 0; kc < IN; kc += KC) {
        const int c0 = kc + part * VPL;
        const int gi = c0 / GS;
        const float sdv = static_cast<float>(s_d[srow + gi]);
        const float bdv = static_cast<float>(b_d[srow + gi]);
        for (int wi = 0; wi < WPL; wi++) {
            const uint qd = wd[c0 / PER + wi];
            for (int t = 0; t < PER; t++) {
                Bd[sg][n][part * VPL + wi * PER + t] = static_cast<float>((qd >> (t * BITS)) & MASK) * sdv + bdv;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < KC; kk += 8) {
            simdgroup_load(A, ha + kc + kk, IN);
            simdgroup_load(B, &Bd[sg][0][kk], KC, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(C, A, B, C);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(C, &Cs[sg][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (int j = (int)lane; j < 64; j += 32) {
        const int i  = j >> 3;    // i-th pair routed to this expert
        const int nn = j & 7;
        if (i < cnt) {
            y[(size_t)pr[i] * (size_t)OUT + (size_t)(o0 + nn)] = Cs[sg][j];
        }
    }
"""

# ---------------------------------------------------------------------------
# v2: weights dequantized straight into simdgroup-matrix registers
#
# v1 writes every dequantized weight to threadgroup memory as a float (8x the
# 4-bit weight bytes) and reads it back with simdgroup_load; that traffic, not
# DRAM, capped it at ~200 GB/s. v2 skips threadgroup memory for weights: each
# lane fills its own two elements of the 8x8 B matrix in registers
# (thread_elements()).
#
# To make each lane's values come from whole packed words, the 8 columns of
# every 8x8 tile are taken with a stride of 8 inside each 64-column block:
#   tile t, matrix column k  <->  input column kc + 8*k + t
# so across the 8 tiles of a block, element (k, n) walks columns kc+8k .. kc+8k+7,
# which is exactly one 32-bit word (4-bit) or two (8-bit). Activations are
# permuted the same way once on the host side (x is tiny), and kernel 1 writes
# h in that permuted order so kernel 2 can use it directly. The sum over k is
# unchanged by the reordering, and the math stays float32.
#
# Which (row, col) of the 8x8 matrix a lane holds is not documented, so each
# simdgroup measures it at start: load a matrix whose entries are their own
# positions and read back thread_elements().
# ---------------------------------------------------------------------------

_TASK_V2 = r"""
    const uint tid  = thread_position_in_threadgroup.x;
    const uint tg   = threadgroup_position_in_grid.x;
    const uint lane = tid & 31u;
    const uint sg   = tid >> 5;

    const int IN  = dims[0];
    const int OUT = dims[1];
    const int K   = dims[2];
    const int P   = dims[3];
    const int NT  = dims[4];

    threadgroup int t_e[64];
    threadgroup int t_first[64];
    threadgroup int slot_e[64];
    threadgroup float probe[NSG][64];

    if ((int)tid < P) t_e[tid] = (int)idx[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((int)tid < P) {
        int e = t_e[tid];
        int f = 1;
        for (int q = 0; q < (int)tid; q++) { if (t_e[q] == e) { f = 0; break; } }
        t_first[tid] = f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((int)tid < P && t_first[tid] != 0) {
        int s = 0;
        for (int q = 0; q < (int)tid; q++) s += t_first[q];
        slot_e[s] = t_e[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int nslots = 0;
    for (int q = 0; q < P; q++) nslots += t_first[q];

    const int slot = (int)tg / NT;
    const int o0   = (((int)tg % NT) * NSG + (int)sg) * 8;
    if (slot >= nslots || o0 >= OUT) return;                  // only simdgroup barriers below

    const int e = slot_e[slot];
    int pr[8];
    int cnt = 0;
    for (int q = 0; q < P; q++) {
        if (t_e[q] == e && cnt < 8) { pr[cnt] = q; cnt++; }
    }

    // which two elements of an 8x8 simdgroup matrix this lane holds
    probe[sg][lane] = (float)lane;
    probe[sg][lane + 32] = (float)(lane + 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 Pm;
    simdgroup_load(Pm, &probe[sg][0], 8);
    const int pe0 = (int)Pm.thread_elements()[0];
    const int pe1 = (int)Pm.thread_elements()[1];
    const int k0 = pe0 >> 3, n0 = pe0 & 7;     // element 0: B row k0 (input), col n0 (output)
    const int k1 = pe1 >> 3, n1 = pe1 & 7;

    constexpr int  PER  = 32 / BITS;
    constexpr uint MASK = (1u << BITS) - 1u;
    constexpr int  WPE  = 8 / PER;             // words per element per 64-column block
    const int WPR = IN / PER;
    const int GPR = IN / GS;
    const size_t row0 = (size_t)e * (size_t)OUT + (size_t)(o0 + n0);
    const size_t row1 = (size_t)e * (size_t)OUT + (size_t)(o0 + n1);
"""

_GATE_UP_V2 = _TASK_V2 + r"""
    threadgroup float Cs[NSG][2][64];

    const device uint32_t* wg0 = wq_g + row0 * WPR;
    const device uint32_t* wg1 = wq_g + row1 * WPR;
    const device uint32_t* wu0 = wq_u + row0 * WPR;
    const device uint32_t* wu1 = wq_u + row1 * WPR;

    simdgroup_float8x8 Cg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Cu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 A;
    simdgroup_float8x8 Bg;
    simdgroup_float8x8 Bu;

    for (int kc = 0; kc < IN; kc += 64) {
        const int c0 = kc + 8 * k0;
        const int c1 = kc + 8 * k1;
        const float sg0 = static_cast<float>(s_g[row0 * GPR + c0 / GS]);
        const float bg0 = static_cast<float>(b_g[row0 * GPR + c0 / GS]);
        const float sg1 = static_cast<float>(s_g[row1 * GPR + c1 / GS]);
        const float bg1 = static_cast<float>(b_g[row1 * GPR + c1 / GS]);
        const float su0 = static_cast<float>(s_u[row0 * GPR + c0 / GS]);
        const float bu0 = static_cast<float>(b_u[row0 * GPR + c0 / GS]);
        const float su1 = static_cast<float>(s_u[row1 * GPR + c1 / GS]);
        const float bu1 = static_cast<float>(b_u[row1 * GPR + c1 / GS]);
        uint qg0[WPE], qg1[WPE], qu0[WPE], qu1[WPE];
        for (int w = 0; w < WPE; w++) {
            qg0[w] = wg0[c0 / PER + w];
            qg1[w] = wg1[c1 / PER + w];
            qu0[w] = wu0[c0 / PER + w];
            qu1[w] = wu1[c1 / PER + w];
        }
        for (int t = 0; t < 8; t++) {
            const int wi = t / PER;
            const int sh = (t % PER) * BITS;
            Bg.thread_elements()[0] = static_cast<float>((qg0[wi] >> sh) & MASK) * sg0 + bg0;
            Bg.thread_elements()[1] = static_cast<float>((qg1[wi] >> sh) & MASK) * sg1 + bg1;
            Bu.thread_elements()[0] = static_cast<float>((qu0[wi] >> sh) & MASK) * su0 + bu0;
            Bu.thread_elements()[1] = static_cast<float>((qu1[wi] >> sh) & MASK) * su1 + bu1;
            simdgroup_load(A, xa + kc + t * 8, IN);
            simdgroup_multiply_accumulate(Cg, A, Bg, Cg);
            simdgroup_multiply_accumulate(Cu, A, Bu, Cu);
        }
    }
    simdgroup_store(Cg, &Cs[sg][0][0], 8);
    simdgroup_store(Cu, &Cs[sg][1][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (int j = (int)lane; j < 64; j += 32) {
        const int r  = j >> 3;
        const int nn = j & 7;
        const int o  = o0 + nn;
        const int op = (o & ~63) + (o & 7) * 8 + ((o & 63) >> 3);   // permuted column of h
        for (int i = 0; i < 8; i++) {
            if (i < cnt && pr[i] / K == r) {
                const float g = Cs[sg][0][j];
                const float u = Cs[sg][1][j];
                hg[((size_t)slot * 8 + (size_t)i) * (size_t)OUT + (size_t)op] = (g / (1.0f + metal::exp(-g))) * u;
            }
        }
    }
"""

_DOWN_V2 = _TASK_V2 + r"""
    threadgroup float Cs[NSG][64];

    const device uint32_t* wd0 = wq_d + row0 * WPR;
    const device uint32_t* wd1 = wq_d + row1 * WPR;
    const device float* ha = hg + (size_t)slot * 8 * (size_t)IN;

    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 A;
    simdgroup_float8x8 B;

    for (int kc = 0; kc < IN; kc += 64) {
        const int c0 = kc + 8 * k0;
        const int c1 = kc + 8 * k1;
        const float sd0 = static_cast<float>(s_d[row0 * GPR + c0 / GS]);
        const float bd0 = static_cast<float>(b_d[row0 * GPR + c0 / GS]);
        const float sd1 = static_cast<float>(s_d[row1 * GPR + c1 / GS]);
        const float bd1 = static_cast<float>(b_d[row1 * GPR + c1 / GS]);
        uint qd0[WPE], qd1[WPE];
        for (int w = 0; w < WPE; w++) {
            qd0[w] = wd0[c0 / PER + w];
            qd1[w] = wd1[c1 / PER + w];
        }
        for (int t = 0; t < 8; t++) {
            const int wi = t / PER;
            const int sh = (t % PER) * BITS;
            B.thread_elements()[0] = static_cast<float>((qd0[wi] >> sh) & MASK) * sd0 + bd0;
            B.thread_elements()[1] = static_cast<float>((qd1[wi] >> sh) & MASK) * sd1 + bd1;
            simdgroup_load(A, ha + kc + t * 8, IN);
            simdgroup_multiply_accumulate(C, A, B, C);
        }
    }
    simdgroup_store(C, &Cs[sg][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (int j = (int)lane; j < 64; j += 32) {
        const int i  = j >> 3;
        const int nn = j & 7;
        if (i < cnt) {
            y[(size_t)pr[i] * (size_t)OUT + (size_t)(o0 + nn)] = Cs[sg][j];
        }
    }
"""

# ---------------------------------------------------------------------------
# v3: v2 + split-K + software pipelining
#
# v2 gives each simdgroup its own 8 outputs and walks all IN columns serially,
# one dependent load per 64-column block; at 2-8 rows there are too few
# simdgroups to hide memory latency, so it streams ~210 GB/s vs stock's ~260-310.
# v3: the NSG simdgroups of a threadgroup share ONE 8-output tile and split the
# input columns (block b goes to simdgroup b % NSG), so there are NSG x more
# independent streams in flight; partial 8x8 sums are added through
# threadgroup memory at the end. Each simdgroup also loads the next block's
# weights and scales before doing the current block's matrix multiplies.
# ---------------------------------------------------------------------------

_TASK_V3 = _TASK_V2.replace(
    "const int o0   = (((int)tg % NT) * NSG + (int)sg) * 8;",
    "const int o0   = ((int)tg % NT) * 8;                     // whole threadgroup: one tile",
).replace(
    "if (slot >= nslots || o0 >= OUT) return;                  // only simdgroup barriers below",
    "if (slot >= nslots || o0 >= OUT) return;                  // uniform across the threadgroup",
)

_GATE_UP_V3 = _TASK_V3 + r"""
    threadgroup float Cs[NSG][2][64];

    const device uint32_t* wg0 = wq_g + row0 * WPR;
    const device uint32_t* wg1 = wq_g + row1 * WPR;
    const device uint32_t* wu0 = wq_u + row0 * WPR;
    const device uint32_t* wu1 = wq_u + row1 * WPR;

    simdgroup_float8x8 Cg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Cu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 A;
    simdgroup_float8x8 Bg;
    simdgroup_float8x8 Bu;

    const int NB = IN / 64;
    uint ng0[WPE], ng1[WPE], nu0[WPE], nu1[WPE];      // next block's words
    float nsg0 = 0, nbg0 = 0, nsg1 = 0, nbg1 = 0, nsu0 = 0, nbu0 = 0, nsu1 = 0, nbu1 = 0;

    int b = (int)sg;
    if (b < NB) {
        const int c0 = b * 64 + 8 * k0;
        const int c1 = b * 64 + 8 * k1;
        for (int w = 0; w < WPE; w++) {
            ng0[w] = wg0[c0 / PER + w]; ng1[w] = wg1[c1 / PER + w];
            nu0[w] = wu0[c0 / PER + w]; nu1[w] = wu1[c1 / PER + w];
        }
        nsg0 = static_cast<float>(s_g[row0 * GPR + c0 / GS]); nbg0 = static_cast<float>(b_g[row0 * GPR + c0 / GS]);
        nsg1 = static_cast<float>(s_g[row1 * GPR + c1 / GS]); nbg1 = static_cast<float>(b_g[row1 * GPR + c1 / GS]);
        nsu0 = static_cast<float>(s_u[row0 * GPR + c0 / GS]); nbu0 = static_cast<float>(b_u[row0 * GPR + c0 / GS]);
        nsu1 = static_cast<float>(s_u[row1 * GPR + c1 / GS]); nbu1 = static_cast<float>(b_u[row1 * GPR + c1 / GS]);
    }
    for (; b < NB; b += NSG) {
        const int kc = b * 64;
        uint qg0[WPE], qg1[WPE], qu0[WPE], qu1[WPE];
        for (int w = 0; w < WPE; w++) { qg0[w] = ng0[w]; qg1[w] = ng1[w]; qu0[w] = nu0[w]; qu1[w] = nu1[w]; }
        const float sg0 = nsg0, bg0 = nbg0, sg1 = nsg1, bg1 = nbg1;
        const float su0 = nsu0, bu0 = nbu0, su1 = nsu1, bu1 = nbu1;

        const int bn = b + NSG;                      // prefetch the next block
        if (bn < NB) {
            const int c0 = bn * 64 + 8 * k0;
            const int c1 = bn * 64 + 8 * k1;
            for (int w = 0; w < WPE; w++) {
                ng0[w] = wg0[c0 / PER + w]; ng1[w] = wg1[c1 / PER + w];
                nu0[w] = wu0[c0 / PER + w]; nu1[w] = wu1[c1 / PER + w];
            }
            nsg0 = static_cast<float>(s_g[row0 * GPR + c0 / GS]); nbg0 = static_cast<float>(b_g[row0 * GPR + c0 / GS]);
            nsg1 = static_cast<float>(s_g[row1 * GPR + c1 / GS]); nbg1 = static_cast<float>(b_g[row1 * GPR + c1 / GS]);
            nsu0 = static_cast<float>(s_u[row0 * GPR + c0 / GS]); nbu0 = static_cast<float>(b_u[row0 * GPR + c0 / GS]);
            nsu1 = static_cast<float>(s_u[row1 * GPR + c1 / GS]); nbu1 = static_cast<float>(b_u[row1 * GPR + c1 / GS]);
        }
        for (int t = 0; t < 8; t++) {
            const int wi = t / PER;
            const int sh = (t % PER) * BITS;
            Bg.thread_elements()[0] = static_cast<float>((qg0[wi] >> sh) & MASK) * sg0 + bg0;
            Bg.thread_elements()[1] = static_cast<float>((qg1[wi] >> sh) & MASK) * sg1 + bg1;
            Bu.thread_elements()[0] = static_cast<float>((qu0[wi] >> sh) & MASK) * su0 + bu0;
            Bu.thread_elements()[1] = static_cast<float>((qu1[wi] >> sh) & MASK) * su1 + bu1;
            simdgroup_load(A, xa + kc + t * 8, IN);
            simdgroup_multiply_accumulate(Cg, A, Bg, Cg);
            simdgroup_multiply_accumulate(Cu, A, Bu, Cu);
        }
    }
    simdgroup_store(Cg, &Cs[sg][0][0], 8);
    simdgroup_store(Cu, &Cs[sg][1][0], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64) {
        float g = 0.0f, u = 0.0f;
        for (int s = 0; s < NSG; s++) { g += Cs[s][0][tid]; u += Cs[s][1][tid]; }
        const int r  = (int)tid >> 3;
        const int o  = o0 + ((int)tid & 7);
        const int op = (o & ~63) + (o & 7) * 8 + ((o & 63) >> 3);
        for (int i = 0; i < 8; i++) {
            if (i < cnt && pr[i] / K == r) {
                hg[((size_t)slot * 8 + (size_t)i) * (size_t)OUT + (size_t)op] = (g / (1.0f + metal::exp(-g))) * u;
            }
        }
    }
"""

_DOWN_V3 = _TASK_V3 + r"""
    threadgroup float Cs[NSG][64];

    const device uint32_t* wd0 = wq_d + row0 * WPR;
    const device uint32_t* wd1 = wq_d + row1 * WPR;
    const device float* ha = hg + (size_t)slot * 8 * (size_t)IN;

    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 A;
    simdgroup_float8x8 B;

    const int NB = IN / 64;
    uint nd0[WPE], nd1[WPE];
    float nsd0 = 0, nbd0 = 0, nsd1 = 0, nbd1 = 0;

    int b = (int)sg;
    if (b < NB) {
        const int c0 = b * 64 + 8 * k0;
        const int c1 = b * 64 + 8 * k1;
        for (int w = 0; w < WPE; w++) { nd0[w] = wd0[c0 / PER + w]; nd1[w] = wd1[c1 / PER + w]; }
        nsd0 = static_cast<float>(s_d[row0 * GPR + c0 / GS]); nbd0 = static_cast<float>(b_d[row0 * GPR + c0 / GS]);
        nsd1 = static_cast<float>(s_d[row1 * GPR + c1 / GS]); nbd1 = static_cast<float>(b_d[row1 * GPR + c1 / GS]);
    }
    for (; b < NB; b += NSG) {
        const int kc = b * 64;
        uint qd0[WPE], qd1[WPE];
        for (int w = 0; w < WPE; w++) { qd0[w] = nd0[w]; qd1[w] = nd1[w]; }
        const float sd0 = nsd0, bd0 = nbd0, sd1 = nsd1, bd1 = nbd1;

        const int bn = b + NSG;
        if (bn < NB) {
            const int c0 = bn * 64 + 8 * k0;
            const int c1 = bn * 64 + 8 * k1;
            for (int w = 0; w < WPE; w++) { nd0[w] = wd0[c0 / PER + w]; nd1[w] = wd1[c1 / PER + w]; }
            nsd0 = static_cast<float>(s_d[row0 * GPR + c0 / GS]); nbd0 = static_cast<float>(b_d[row0 * GPR + c0 / GS]);
            nsd1 = static_cast<float>(s_d[row1 * GPR + c1 / GS]); nbd1 = static_cast<float>(b_d[row1 * GPR + c1 / GS]);
        }
        for (int t = 0; t < 8; t++) {
            const int wi = t / PER;
            const int sh = (t % PER) * BITS;
            B.thread_elements()[0] = static_cast<float>((qd0[wi] >> sh) & MASK) * sd0 + bd0;
            B.thread_elements()[1] = static_cast<float>((qd1[wi] >> sh) & MASK) * sd1 + bd1;
            simdgroup_load(A, ha + kc + t * 8, IN);
            simdgroup_multiply_accumulate(C, A, B, C);
        }
    }
    simdgroup_store(C, &Cs[sg][0], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64) {
        float v = 0.0f;
        for (int s = 0; s < NSG; s++) v += Cs[s][tid];
        const int i = (int)tid >> 3;
        if (i < cnt) {
            y[(size_t)pr[i] * (size_t)OUT + (size_t)(o0 + ((int)tid & 7))] = v;
        }
    }
"""

# ---------------------------------------------------------------------------
# v4 / v5: task table built ONCE per call
#
# v0-v3 rebuild the "distinct experts -> pairs" table inside every
# threadgroup (O(P^2) loops + 3 threadgroup barriers), and the host must
# launch min(P, E) slots because it cannot know how many experts are distinct
# without a GPU->CPU sync. So the overhead grows with rows even when the
# work does not (8 rows, "same" routing: 56 of 64 slots are empty but still
# build the table). v4/v5 run a one-threadgroup kernel that writes the table
# to memory; the main kernels read their slot and exit at once if it is empty.
#   tbl[0]                 number of distinct experts (slots in use)
#   tbl[1 + s]             expert of slot s
#   tbl[65 + s]            pairs routed to it (<= 8)
#   tbl[129 + 8*s + i]     i-th pair index p = row*K + k
# v4 = v2's compute body, v5 = v3's (split-K + prefetch).
# ---------------------------------------------------------------------------

_TABLE_KERNEL = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const int P = dims[0];
    threadgroup int t_e[64];
    threadgroup int t_first[64];
    threadgroup int slot_e[64];

    if ((int)tid < P) t_e[tid] = (int)idx[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((int)tid < P) {
        int e = t_e[tid];
        int f = 1;
        for (int q = 0; q < (int)tid; q++) { if (t_e[q] == e) { f = 0; break; } }
        t_first[tid] = f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((int)tid < P && t_first[tid] != 0) {
        int s = 0;
        for (int q = 0; q < (int)tid; q++) s += t_first[q];
        slot_e[s] = t_e[tid];
        tbl[1 + s] = t_e[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int ns = 0;
    for (int q = 0; q < P; q++) ns += t_first[q];
    if (tid == 0) tbl[0] = ns;
    if ((int)tid < ns) {
        const int e = slot_e[tid];
        int c = 0;
        for (int q = 0; q < P; q++) {
            if (t_e[q] == e && c < 8) { tbl[129 + (int)tid * 8 + c] = q; c++; }
        }
        tbl[65 + (int)tid] = c;
    }
"""

_TASK_TBL = r"""
    const uint tid  = thread_position_in_threadgroup.x;
    const uint tg   = threadgroup_position_in_grid.x;
    const uint lane = tid & 31u;
    const uint sg   = tid >> 5;

    const int IN  = dims[0];
    const int OUT = dims[1];
    const int K   = dims[2];
    const int NT  = dims[4];

    threadgroup float probe[NSG][64];

    const int slot = (int)tg / NT;
    O0_LINE
    if (slot >= tbl[0] || o0 >= OUT) return;

    const int e   = tbl[1 + slot];
    const int cnt = tbl[65 + slot];
    int pr[8];
    for (int i = 0; i < 8; i++) pr[i] = (i < cnt) ? tbl[129 + slot * 8 + i] : 0;

    probe[sg][lane] = (float)lane;
    probe[sg][lane + 32] = (float)(lane + 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 Pm;
    simdgroup_load(Pm, &probe[sg][0], 8);
    const int pe0 = (int)Pm.thread_elements()[0];
    const int pe1 = (int)Pm.thread_elements()[1];
    const int k0 = pe0 >> 3, n0 = pe0 & 7;
    const int k1 = pe1 >> 3, n1 = pe1 & 7;

    constexpr int  PER  = 32 / BITS;
    constexpr uint MASK = (1u << BITS) - 1u;
    constexpr int  WPE  = 8 / PER;
    const int WPR = IN / PER;
    const int GPR = IN / GS;
    const size_t row0 = (size_t)e * (size_t)OUT + (size_t)(o0 + n0);
    const size_t row1 = (size_t)e * (size_t)OUT + (size_t)(o0 + n1);
"""

_O0_V2 = "const int o0 = (((int)tg % NT) * NSG + (int)sg) * 8;   // each simdgroup: own 8 outputs"
_O0_V3 = "const int o0 = ((int)tg % NT) * 8;                     // whole threadgroup: one tile"

_GATE_UP_V4 = _TASK_TBL.replace("O0_LINE", _O0_V2) + _GATE_UP_V2[len(_TASK_V2):]
_DOWN_V4 = _TASK_TBL.replace("O0_LINE", _O0_V2) + _DOWN_V2[len(_TASK_V2):]
_GATE_UP_V5 = _TASK_TBL.replace("O0_LINE", _O0_V3) + _GATE_UP_V3[len(_TASK_V3):]
_DOWN_V5 = _TASK_TBL.replace("O0_LINE", _O0_V3) + _DOWN_V3[len(_TASK_V3):]

# ---------------------------------------------------------------------------
# v6 / v7: 3 GPU operations per layer
#
# v4 runs ~7 small GPU operations per layer (cast to float32, pad to 8 rows,
# permute columns, cast indices, table, gate_up, down, cast back to bf16);
# stock runs ~4-5. At 32-48 layers the extra launches cost ~0.5 ms per
# verify pass. v6/v7: one "prep" kernel builds the task table (threadgroup 0)
# AND writes the padded, permuted float32 activations (all threads); the
# router's indices are read as they are; the down kernel writes the model
# dtype directly. v6 = v4's compute, v7 = v5's (split-K).
# ---------------------------------------------------------------------------

_PREP_KERNEL = r"""
    const uint gid = thread_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint tg  = threadgroup_position_in_grid.x;
    const int R = dims[0];
    const int H = dims[1];
    const int P = dims[2];
    threadgroup int t_e[64];          // threadgroup arrays must be declared at kernel scope
    threadgroup int t_first[64];
    threadgroup int slot_e[64];

    // padded + permuted float32 activations: xa[r][blk*64 + t*8 + k] = x[r][blk*64 + k*8 + t]
    if ((int)gid < 8 * H) {
        const int r = (int)gid / H;
        const int c = (int)gid % H;
        const int dst = (c & ~63) + (c & 7) * 8 + ((c & 63) >> 3);
        xa[r * H + dst] = (r < R) ? static_cast<float>(x[r * H + c]) : 0.0f;
    }

    if (tg == 0) {
        if ((int)tid < P) t_e[tid] = (int)idx[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((int)tid < P) {
            int e = t_e[tid];
            int f = 1;
            for (int q = 0; q < (int)tid; q++) { if (t_e[q] == e) { f = 0; break; } }
            t_first[tid] = f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((int)tid < P && t_first[tid] != 0) {
            int s = 0;
            for (int q = 0; q < (int)tid; q++) s += t_first[q];
            slot_e[s] = t_e[tid];
            tbl[1 + s] = t_e[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int ns = 0;
        for (int q = 0; q < P; q++) ns += t_first[q];
        if (tid == 0) tbl[0] = ns;
        if ((int)tid < ns) {
            const int e = slot_e[tid];
            int c = 0;
            for (int q = 0; q < P; q++) {
                if (t_e[q] == e && c < 8) { tbl[129 + (int)tid * 8 + c] = q; c++; }
            }
            tbl[65 + (int)tid] = c;
        }
    }
"""

def _out_typed(src, old):
    """Make the down kernel write the output dtype (template OT) instead of float."""
    assert old in src, old
    return src.replace(old, old.replace("= ", "= static_cast<OT>(", 1).rstrip(";") + ");")


_GATE_UP_V6, _GATE_UP_V7 = _GATE_UP_V4, _GATE_UP_V5
_DOWN_V6 = _out_typed(_DOWN_V4, "y[(size_t)pr[i] * (size_t)OUT + (size_t)(o0 + nn)] = Cs[sg][j];")
_DOWN_V7 = _out_typed(_DOWN_V5, "y[(size_t)pr[i] * (size_t)OUT + (size_t)(o0 + ((int)tid & 7))] = v;")

# ---------------------------------------------------------------------------
# v11 / v11h: v7 in half precision
#
# v7 converts activations to float32 and multiplies float32 8x8 tiles; every
# weight is dequantized (s*q + b) in float32. v11 keeps v7's structure (prep +
# split-K gate_up + split-K down, 3 operations) but stores the activations
# (xa) and the gate/up output (hg) as half, dequantizes in half, and feeds
# half tiles to the matrix unit: half the bytes for xa/hg, half-width
# dequant arithmetic, and half-precision MMA. Accumulators stay float32 in
# v11 (mixed precision); v11h accumulates in half too (fallback if the
# Metal compiler refuses mixed-type simdgroup_multiply_accumulate).
# Accuracy: ~1e-3 relative, the same order as casting the result to bf16.
# ---------------------------------------------------------------------------

def _to_half(src):
    reps = [
        ("simdgroup_float8x8 Cg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);",
         "simdgroup_matrix<CT, 8, 8> Cg = make_filled_simdgroup_matrix<CT, 8, 8>((CT)0);"),
        ("simdgroup_float8x8 Cu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);",
         "simdgroup_matrix<CT, 8, 8> Cu = make_filled_simdgroup_matrix<CT, 8, 8>((CT)0);"),
        ("simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);",
         "simdgroup_matrix<CT, 8, 8> C = make_filled_simdgroup_matrix<CT, 8, 8>((CT)0);"),
        ("simdgroup_float8x8 A;", "simdgroup_matrix<MT, 8, 8> A;"),
        ("simdgroup_float8x8 Bg;", "simdgroup_matrix<MT, 8, 8> Bg;"),
        ("simdgroup_float8x8 Bu;", "simdgroup_matrix<MT, 8, 8> Bu;"),
        ("simdgroup_float8x8 B;", "simdgroup_matrix<MT, 8, 8> B;"),
        ("float nsg0 = 0,", "MT nsg0 = 0,"),
        ("float nsd0 = 0,", "MT nsd0 = 0,"),
        ("const float sg0 = nsg0,", "const MT sg0 = nsg0,"),
        ("const float su0 = nsu0,", "const MT su0 = nsu0,"),
        ("const float sd0 = nsd0,", "const MT sd0 = nsd0,"),
        ("static_cast<float>(s_", "static_cast<MT>(s_"),
        ("static_cast<float>(b_", "static_cast<MT>(b_"),
        ("static_cast<float>((q", "static_cast<MT>((q"),
        ("threadgroup float Cs[", "threadgroup CT Cs["),
        ("const device float* ha", "const device MT* ha"),
        ("= (g / (1.0f + metal::exp(-g))) * u;", "= static_cast<MT>((g / (1.0f + metal::exp(-g))) * u);"),
    ]
    n = 0
    for a, b in reps:
        if a in src:
            src = src.replace(a, b)
            n += 1
    assert "simdgroup_float8x8 A;" not in src and "static_cast<float>((q" not in src
    return src


_GATE_UP_V11 = _to_half(_GATE_UP_V7)
_DOWN_V11 = _to_half(_DOWN_V7)
_PREP_KERNEL_HALF = _PREP_KERNEL.replace(
    "xa[r * H + dst] = (r < R) ? static_cast<float>(x[r * H + c]) : 0.0f;",
    "xa[r * H + dst] = (r < R) ? static_cast<half>(x[r * H + c]) : (half)0;",
)
assert _PREP_KERNEL_HALF != _PREP_KERNEL
_HEADER_V11 = _HEADER_V1 + "#define MT half\n#define CT float\n"
_HEADER_V11H = _HEADER_V1 + "#define MT half\n#define CT half\n"
_HALF_VARIANTS = ("v11", "v11h", "v12")

# ---------------------------------------------------------------------------
# v12: v11 + scale/bias applied once per 64-column block (gate/up only)
#
# v7/v11 dequantize every weight (s*q + b) before it enters the 8x8 tile.
# Within one quantization group the scale s and bias b are constant for an
# output row, so for a block of 64 columns (one group when group_size = 64):
#     sum_c x_c * (s*q_c + b) = s * (sum_c x_c * q_c) + b * (sum_c x_c)
# v12 multiplies RAW q values (exact small integers in half) into a per-block
# accumulator Q, then folds Cg += s*Q + b*xsum once per block. xsum (per row,
# per block) is computed once by the prep kernel. Per weight: one int->half
# convert instead of convert + multiply + add. Scales stay float32.
# Needs group_size % 64 == 0 (scale constant across a 64-column block).
# The down projection keeps v11's per-weight dequantization: its input (h) is
# produced across many threadgroups, so its block sums are not free.
# ---------------------------------------------------------------------------

def _fold_gate_up(src):
    """v7 gate_up source -> v12: half A/B tiles, raw-q B, per-block fold."""
    reps = [
        ("simdgroup_float8x8 Cg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);",
         "simdgroup_float8x8 Cg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
         "    simdgroup_float8x8 Qg;\n    simdgroup_float8x8 Qu;"),
        ("simdgroup_float8x8 A;", "simdgroup_matrix<half, 8, 8> A;"),
        ("simdgroup_float8x8 Bg;", "simdgroup_matrix<half, 8, 8> Bg;"),
        ("simdgroup_float8x8 Bu;", "simdgroup_matrix<half, 8, 8> Bu;"),
        ("        const int kc = b * 64;\n",
         "        const int kc = b * 64;\n"
         "        Qg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
         "        Qu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"),
        ("static_cast<float>((qg0[wi] >> sh) & MASK) * sg0 + bg0;", "static_cast<half>((qg0[wi] >> sh) & MASK);"),
        ("static_cast<float>((qg1[wi] >> sh) & MASK) * sg1 + bg1;", "static_cast<half>((qg1[wi] >> sh) & MASK);"),
        ("static_cast<float>((qu0[wi] >> sh) & MASK) * su0 + bu0;", "static_cast<half>((qu0[wi] >> sh) & MASK);"),
        ("static_cast<float>((qu1[wi] >> sh) & MASK) * su1 + bu1;", "static_cast<half>((qu1[wi] >> sh) & MASK);"),
        ("simdgroup_multiply_accumulate(Cg, A, Bg, Cg);", "simdgroup_multiply_accumulate(Qg, A, Bg, Qg);"),
        ("simdgroup_multiply_accumulate(Cu, A, Bu, Cu);\n        }\n    }\n",
         "simdgroup_multiply_accumulate(Qu, A, Bu, Qu);\n        }\n"
         "        // fold: accumulator element [j] sits at (row r = kj, output n = nj),\n"
         "        // and row0/row1's scales are exactly those outputs' scales\n"
         "        const float xs0 = xs[k0 * NB + b];\n"
         "        const float xs1 = xs[k1 * NB + b];\n"
         "        Cg.thread_elements()[0] += sg0 * Qg.thread_elements()[0] + bg0 * xs0;\n"
         "        Cg.thread_elements()[1] += sg1 * Qg.thread_elements()[1] + bg1 * xs1;\n"
         "        Cu.thread_elements()[0] += su0 * Qu.thread_elements()[0] + bu0 * xs0;\n"
         "        Cu.thread_elements()[1] += su1 * Qu.thread_elements()[1] + bu1 * xs1;\n"
         "    }\n"),
        ("= (g / (1.0f + metal::exp(-g))) * u;", "= static_cast<half>((g / (1.0f + metal::exp(-g))) * u);"),
    ]
    for a, b in reps:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    return src


_GATE_UP_V12 = _fold_gate_up(_GATE_UP_V7)
_DOWN_V12 = _DOWN_V11
_PREP_KERNEL_FOLD = _PREP_KERNEL_HALF.replace(
    "    if (tg == 0) {",
    """    // per-row, per-64-column-block sums of the half-rounded activations (for v12's fold)
    if ((int)gid < 8 * (H / 64)) {
        const int NBk = H / 64;
        const int r = (int)gid / NBk;
        const int blk = (int)gid % NBk;
        float acc = 0.0f;
        if (r < R) {
            for (int j = 0; j < 64; j++) acc += (float)static_cast<half>(x[r * H + blk * 64 + j]);
        }
        xs[gid] = acc;
    }

    if (tg == 0) {""", 1)
assert _PREP_KERNEL_FOLD != _PREP_KERNEL_HALF

NSG_V1 = 4          # simdgroups per threadgroup in v1 (each owns 8 outputs)
TG_V1 = 32 * NSG_V1
KC_V1 = 64          # input columns staged per step

_kernels = {}


def _get_kernels():
    if not _kernels:
        _kernels["gate_up"] = mx.fast.metal_kernel(
            name="moe_distinct_gate_up",
            input_names=["x", "idx", "wq_g", "s_g", "b_g", "wq_u", "s_u", "b_u", "dims"],
            output_names=["h"],
            source=_GATE_UP,
        )
        _kernels["down"] = mx.fast.metal_kernel(
            name="moe_distinct_down",
            input_names=["hin", "idx", "wq_d", "s_d", "b_d", "dims"],
            output_names=["y"],
            source=_DOWN,
        )
        _kernels["gate_up_v1"] = mx.fast.metal_kernel(
            name="moe_distinct_gate_up_v1",
            input_names=["xa", "idx", "wq_g", "s_g", "b_g", "wq_u", "s_u", "b_u", "dims"],
            output_names=["hg"],
            source=_GATE_UP_V1,
            header=_HEADER_V1,
        )
        _kernels["down_v1"] = mx.fast.metal_kernel(
            name="moe_distinct_down_v1",
            input_names=["hg", "idx", "wq_d", "s_d", "b_d", "dims"],
            output_names=["y"],
            source=_DOWN_V1,
            header=_HEADER_V1,
        )
        _kernels["gate_up_v2"] = mx.fast.metal_kernel(
            name="moe_distinct_gate_up_v2",
            input_names=["xa", "idx", "wq_g", "s_g", "b_g", "wq_u", "s_u", "b_u", "dims"],
            output_names=["hg"],
            source=_GATE_UP_V2,
            header=_HEADER_V1,
        )
        _kernels["down_v2"] = mx.fast.metal_kernel(
            name="moe_distinct_down_v2",
            input_names=["hg", "idx", "wq_d", "s_d", "b_d", "dims"],
            output_names=["y"],
            source=_DOWN_V2,
            header=_HEADER_V1,
        )
        _kernels["gate_up_v3"] = mx.fast.metal_kernel(
            name="moe_distinct_gate_up_v3",
            input_names=["xa", "idx", "wq_g", "s_g", "b_g", "wq_u", "s_u", "b_u", "dims"],
            output_names=["hg"],
            source=_GATE_UP_V3,
            header=_HEADER_V1,
        )
        _kernels["down_v3"] = mx.fast.metal_kernel(
            name="moe_distinct_down_v3",
            input_names=["hg", "idx", "wq_d", "s_d", "b_d", "dims"],
            output_names=["y"],
            source=_DOWN_V3,
            header=_HEADER_V1,
        )
        _kernels["table"] = mx.fast.metal_kernel(
            name="moe_distinct_table",
            input_names=["idx", "dims"],
            output_names=["tbl"],
            source=_TABLE_KERNEL,
        )
        for v, gu, dn in (("v4", _GATE_UP_V4, _DOWN_V4), ("v5", _GATE_UP_V5, _DOWN_V5)):
            _kernels[f"gate_up_{v}"] = mx.fast.metal_kernel(
                name=f"moe_distinct_gate_up_{v}",
                input_names=["xa", "tbl", "wq_g", "s_g", "b_g", "wq_u", "s_u", "b_u", "dims"],
                output_names=["hg"],
                source=gu,
                header=_HEADER_V1,
            )
            _kernels[f"down_{v}"] = mx.fast.metal_kernel(
                name=f"moe_distinct_down_{v}",
                input_names=["hg", "tbl", "wq_d", "s_d", "b_d", "dims"],
                output_names=["y"],
                source=dn,
                header=_HEADER_V1,
            )
        _kernels["prep"] = mx.fast.metal_kernel(
            name="moe_distinct_prep",
            input_names=["x", "idx", "dims"],
            output_names=["tbl", "xa"],
            source=_PREP_KERNEL,
        )
        for v, gu, dn in (("v6", _GATE_UP_V6, _DOWN_V6), ("v7", _GATE_UP_V7, _DOWN_V7)):
            _kernels[f"gate_up_{v}"] = mx.fast.metal_kernel(
                name=f"moe_distinct_gate_up_{v}",
                input_names=["xa", "tbl", "wq_g", "s_g", "b_g", "wq_u", "s_u", "b_u", "dims"],
                output_names=["hg"],
                source=gu,
                header=_HEADER_V1,
            )
            _kernels[f"down_{v}"] = mx.fast.metal_kernel(
                name=f"moe_distinct_down_{v}",
                input_names=["hg", "tbl", "wq_d", "s_d", "b_d", "dims"],
                output_names=["y"],
                source=dn,
                header=_HEADER_V1,
            )
    return _kernels


def _get_half_kernels(v):
    """v11 / v11h kernels, compiled on first use (a compile error here does not break v0-v10)."""
    k = _get_kernels()
    if f"down_{v}" not in k:
        if "prep_half" not in k:
            k["prep_half"] = mx.fast.metal_kernel(
                name="moe_distinct_prep_half",
                input_names=["x", "idx", "dims"],
                output_names=["tbl", "xa"],
                source=_PREP_KERNEL_HALF,
            )
        hdr = _HEADER_V11 if v == "v11" else _HEADER_V11H
        k[f"gate_up_{v}"] = mx.fast.metal_kernel(
            name=f"moe_distinct_gate_up_{v}",
            input_names=["xa", "tbl", "wq_g", "s_g", "b_g", "wq_u", "s_u", "b_u", "dims"],
            output_names=["hg"],
            source=_GATE_UP_V11,
            header=hdr,
        )
        k[f"down_{v}"] = mx.fast.metal_kernel(
            name=f"moe_distinct_down_{v}",
            input_names=["hg", "tbl", "wq_d", "s_d", "b_d", "dims"],
            output_names=["y"],
            source=_DOWN_V11,
            header=hdr,
        )
    return k


def _get_v12_kernels():
    k = _get_kernels()
    if "down_v12" not in k:
        k["prep_fold"] = mx.fast.metal_kernel(
            name="moe_distinct_prep_fold",
            input_names=["x", "idx", "dims"],
            output_names=["tbl", "xa", "xs"],
            source=_PREP_KERNEL_FOLD,
        )
        k["gate_up_v12"] = mx.fast.metal_kernel(
            name="moe_distinct_gate_up_v12",
            input_names=["xa", "xs", "tbl", "wq_g", "s_g", "b_g", "wq_u", "s_u", "b_u", "dims"],
            output_names=["hg"],
            source=_GATE_UP_V12,
            header=_HEADER_V1,
        )
        k["down_v12"] = mx.fast.metal_kernel(
            name="moe_distinct_down_v12",
            input_names=["hg", "tbl", "wq_d", "s_d", "b_d", "dims"],
            output_names=["y"],
            source=_DOWN_V12,
            header=_HEADER_V11,
        )
    return k


def _distinct_v12(mod, x, indices, out_dtype):
    """v11 with the gate/up scale+bias folded once per 64-column block."""
    k = _get_v12_kernels()
    g, u, d = mod.gate_proj, mod.up_proj, mod.down_proj
    H = x.shape[-1]
    K = indices.shape[-1]
    xr = x.reshape(-1, H)
    R = xr.shape[0]
    P = R * K
    I = g.output_dims
    slots = min(P, g.num_experts)
    tbl, xa, xs = k["prep_fold"](
        inputs=[xr, indices.reshape(-1), _dims(R, H, P)],
        grid=(max(256, math.ceil(8 * H / 256) * 256), 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1 + 64 + 64 + 64 * 8,), (8, H), (8, H // 64)],
        output_dtypes=[mx.int32, mx.float16, mx.float32],
    )
    nt1 = math.ceil(I / 8)
    (hg,) = k["gate_up_v12"](
        inputs=[xa, xs, tbl, g.weight, g.scales, g.biases, u.weight, u.scales, u.biases, _dims(H, I, K, P, nt1)],
        template=[("BITS", g.bits), ("GS", g.group_size), ("NSG", NSG_V1)],
        grid=(slots * nt1 * TG_V1, 1, 1),
        threadgroup=(TG_V1, 1, 1),
        output_shapes=[(slots * 8, I)],
        output_dtypes=[mx.float16],
    )
    nt2 = math.ceil(H / 8)
    (y,) = k["down_v12"](
        inputs=[hg, tbl, d.weight, d.scales, d.biases, _dims(I, H, K, P, nt2)],
        template=[("BITS", d.bits), ("GS", d.group_size), ("NSG", NSG_V1), ("OT", out_dtype)],
        grid=(slots * nt2 * TG_V1, 1, 1),
        threadgroup=(TG_V1, 1, 1),
        output_shapes=[(P, H)],
        output_dtypes=[out_dtype],
    )
    return y


_dims_cache = {}
_zeros_cache = {}


def _dims(*vals):
    a = _dims_cache.get(vals)
    if a is None:
        a = _dims_cache[vals] = mx.array(list(vals), dtype=mx.int32)
    return a


def _pad8(xr):
    """[R, H] float32 -> [8, H], zero rows appended (R <= 8)."""
    R, H = xr.shape
    if R == 8:
        return xr
    z = _zeros_cache.get((8 - R, H))
    if z is None:
        z = _zeros_cache[(8 - R, H)] = mx.zeros((8 - R, H), mx.float32)
    return mx.concatenate([xr, z], axis=0)


def _perm64(a):
    """Within every 64-column block, column 8*k + t moves to 8*t + k (v2's tile order)."""
    r, D = a.shape
    return a.reshape(r, D // 64, 8, 8).swapaxes(2, 3).reshape(r, D)


def _distinct_v45(mod, x, indices, v):
    """v4 (one tile per simdgroup) or v5 (split-K), both reading a shared task table."""
    k = _get_kernels()
    g, u, d = mod.gate_proj, mod.up_proj, mod.down_proj
    H = x.shape[-1]
    K = indices.shape[-1]
    xr = x.reshape(-1, H).astype(mx.float32)
    R = xr.shape[0]
    P = R * K
    I = g.output_dims
    E = g.num_experts
    idx = indices.reshape(-1).astype(mx.int32)
    slots = min(P, E)
    xa = _perm64(_pad8(xr))

    (tbl,) = k["table"](
        inputs=[idx, _dims(P)],
        grid=(64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(1 + 64 + 64 + 64 * 8,)],
        output_dtypes=[mx.int32],
    )
    per_tg = 8 * NSG_V1 if v == "v4" else 8           # outputs per threadgroup
    nt1 = math.ceil(I / per_tg)
    (hg,) = k[f"gate_up_{v}"](
        inputs=[xa, tbl, g.weight, g.scales, g.biases, u.weight, u.scales, u.biases, _dims(H, I, K, P, nt1)],
        template=[("BITS", g.bits), ("GS", g.group_size), ("NSG", NSG_V1)],
        grid=(slots * nt1 * TG_V1, 1, 1),
        threadgroup=(TG_V1, 1, 1),
        output_shapes=[(slots * 8, I)],
        output_dtypes=[mx.float32],
    )
    nt2 = math.ceil(H / per_tg)
    (y,) = k[f"down_{v}"](
        inputs=[hg, tbl, d.weight, d.scales, d.biases, _dims(I, H, K, P, nt2)],
        template=[("BITS", d.bits), ("GS", d.group_size), ("NSG", NSG_V1)],
        grid=(slots * nt2 * TG_V1, 1, 1),
        threadgroup=(TG_V1, 1, 1),
        output_shapes=[(P, H)],
        output_dtypes=[mx.float32],
    )
    return y


def _distinct_v67(mod, x, indices, v, out_dtype, nsg=None):
    """3 GPU operations: prep (table + activations), gate_up, down (writes out_dtype)."""
    nsg = nsg or HOT_NSG
    if v == "v6":
        nsg = NSG_V1                     # v6 tiles depend on NSG; only the split-K versions are swept
    tg = 32 * nsg
    half = v in _HALF_VARIANTS
    k = _get_half_kernels(v) if half else _get_kernels()
    mid = mx.float16 if half else mx.float32
    g, u, d = mod.gate_proj, mod.up_proj, mod.down_proj
    H = x.shape[-1]
    K = indices.shape[-1]
    xr = x.reshape(-1, H)
    R = xr.shape[0]
    P = R * K
    I = g.output_dims
    E = g.num_experts
    slots = min(P, E)

    tbl, xa = k["prep_half" if half else "prep"](
        inputs=[xr, indices.reshape(-1), _dims(R, H, P)],
        grid=(max(256, math.ceil(8 * H / 256) * 256), 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1 + 64 + 64 + 64 * 8,), (8, H)],
        output_dtypes=[mx.int32, mid],
    )
    per_tg = 8 * NSG_V1 if v == "v6" else 8
    nt1 = math.ceil(I / per_tg)
    (hg,) = k[f"gate_up_{v}"](
        inputs=[xa, tbl, g.weight, g.scales, g.biases, u.weight, u.scales, u.biases, _dims(H, I, K, P, nt1)],
        template=[("BITS", g.bits), ("GS", g.group_size), ("NSG", nsg)],
        grid=(slots * nt1 * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(slots * 8, I)],
        output_dtypes=[mid],
    )
    nt2 = math.ceil(H / per_tg)
    (y,) = k[f"down_{v}"](
        inputs=[hg, tbl, d.weight, d.scales, d.biases, _dims(I, H, K, P, nt2)],
        template=[("BITS", d.bits), ("GS", d.group_size), ("NSG", nsg), ("OT", out_dtype)],
        grid=(slots * nt2 * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(P, H)],
        output_dtypes=[out_dtype],
    )
    return y


def _single_dispatch():
    try:
        from . import single_dispatch as sd
    except ImportError:
        import single_dispatch as sd
    return sd


def v8_ok(mod, rows):
    return _single_dispatch().ok(mod, rows)


def v10_ok(mod, rows):
    return _single_dispatch().ok(mod, rows)


def v9_ok(mod, rows):
    return _single_dispatch().ok(mod, rows)


def v6_ok(mod, rows):
    return v2_ok(mod, rows)


def v7_ok(mod, rows):
    return v2_ok(mod, rows)


def v11_ok(mod, rows):
    return v2_ok(mod, rows)


def v11h_ok(mod, rows):
    return v2_ok(mod, rows)


def v12_ok(mod, rows):
    """v12 also needs the gate/up group size to be a multiple of 64 (scale constant per block)."""
    return v2_ok(mod, rows) and mod.gate_proj.group_size % 64 == 0 and mod.up_proj.group_size % 64 == 0


def v4_ok(mod, rows):
    return v2_ok(mod, rows)


def v5_ok(mod, rows):
    return v2_ok(mod, rows)


def v3_ok(mod, rows):
    return v2_ok(mod, rows)


def _distinct_v3(mod, x, indices):
    k = _get_kernels()
    g, u, d = mod.gate_proj, mod.up_proj, mod.down_proj
    H = x.shape[-1]
    K = indices.shape[-1]
    xr = x.reshape(-1, H).astype(mx.float32)
    R = xr.shape[0]
    P = R * K
    I = g.output_dims
    E = g.num_experts
    idx = indices.reshape(-1).astype(mx.int32)
    slots = min(P, E)
    xa = _perm64(_pad8(xr))

    nt1 = I // 8                                   # one 8-output tile per threadgroup
    (hg,) = k["gate_up_v3"](
        inputs=[xa, idx, g.weight, g.scales, g.biases, u.weight, u.scales, u.biases, _dims(H, I, K, P, nt1)],
        template=[("BITS", g.bits), ("GS", g.group_size), ("NSG", NSG_V1)],
        grid=(slots * nt1 * TG_V1, 1, 1),
        threadgroup=(TG_V1, 1, 1),
        output_shapes=[(slots * 8, I)],
        output_dtypes=[mx.float32],
    )
    nt2 = H // 8
    (y,) = k["down_v3"](
        inputs=[hg, idx, d.weight, d.scales, d.biases, _dims(I, H, K, P, nt2)],
        template=[("BITS", d.bits), ("GS", d.group_size), ("NSG", NSG_V1)],
        grid=(slots * nt2 * TG_V1, 1, 1),
        threadgroup=(TG_V1, 1, 1),
        output_shapes=[(P, H)],
        output_dtypes=[mx.float32],
    )
    return y


def v2_ok(mod, rows):
    """v2: <= 8 rows, 4- or 8-bit, dims that tile by 8 outputs / 64 columns, group >= 8."""
    if rows > 8:
        return False
    for p in (mod.gate_proj, mod.up_proj, mod.down_proj):
        if p.bits not in (4, 8) or p.output_dims % 64 or p.input_dims % 64 or p.group_size % 8:
            return False
    return True


def _distinct_v2(mod, x, indices):
    k = _get_kernels()
    g, u, d = mod.gate_proj, mod.up_proj, mod.down_proj
    H = x.shape[-1]
    K = indices.shape[-1]
    xr = x.reshape(-1, H).astype(mx.float32)
    R = xr.shape[0]
    P = R * K
    I = g.output_dims
    E = g.num_experts
    idx = indices.reshape(-1).astype(mx.int32)
    slots = min(P, E)
    xa = _perm64(_pad8(xr))

    nt1 = math.ceil(I / (8 * NSG_V1))
    (hg,) = k["gate_up_v2"](
        inputs=[xa, idx, g.weight, g.scales, g.biases, u.weight, u.scales, u.biases, _dims(H, I, K, P, nt1)],
        template=[("BITS", g.bits), ("GS", g.group_size), ("NSG", NSG_V1)],
        grid=(slots * nt1 * TG_V1, 1, 1),
        threadgroup=(TG_V1, 1, 1),
        output_shapes=[(slots * 8, I)],
        output_dtypes=[mx.float32],
    )
    nt2 = math.ceil(H / (8 * NSG_V1))
    (y,) = k["down_v2"](
        inputs=[hg, idx, d.weight, d.scales, d.biases, _dims(I, H, K, P, nt2)],
        template=[("BITS", d.bits), ("GS", d.group_size), ("NSG", NSG_V1)],
        grid=(slots * nt2 * TG_V1, 1, 1),
        threadgroup=(TG_V1, 1, 1),
        output_shapes=[(P, H)],
        output_dtypes=[mx.float32],
    )
    return y


def v1_ok(mod, rows):
    """v1 handles <= 8 rows when every dimension tiles by 8 outputs / KC columns."""
    g, u, d = mod.gate_proj, mod.up_proj, mod.down_proj
    if rows > 8:
        return False
    for p in (g, u, d):
        if p.output_dims % 8 or p.input_dims % KC_V1:
            return False
        per = 32 // p.bits
        if (KC_V1 // 4) % per or p.group_size % (KC_V1 // 4):
            return False
    return True


def _distinct_v1(mod, x, indices):
    k = _get_kernels()
    g, u, d = mod.gate_proj, mod.up_proj, mod.down_proj
    H = x.shape[-1]
    K = indices.shape[-1]
    xr = x.reshape(-1, H).astype(mx.float32)
    R = xr.shape[0]
    P = R * K
    I = g.output_dims
    E = g.num_experts
    idx = indices.reshape(-1).astype(mx.int32)
    slots = min(P, E)
    xa = xr if R == 8 else mx.concatenate([xr, mx.zeros((8 - R, H), mx.float32)], axis=0)

    nt1 = math.ceil(I / (8 * NSG_V1))
    dims1 = _dims(H, I, K, P, nt1)
    (hg,) = k["gate_up_v1"](
        inputs=[xa, idx, g.weight, g.scales, g.biases, u.weight, u.scales, u.biases, dims1],
        template=[("BITS", g.bits), ("GS", g.group_size), ("KC", KC_V1), ("NSG", NSG_V1)],
        grid=(slots * nt1 * TG_V1, 1, 1),
        threadgroup=(TG_V1, 1, 1),
        output_shapes=[(slots * 8, I)],
        output_dtypes=[mx.float32],
    )

    nt2 = math.ceil(H / (8 * NSG_V1))
    dims2 = _dims(I, H, K, P, nt2)
    (y,) = k["down_v1"](
        inputs=[hg, idx, d.weight, d.scales, d.biases, dims2],
        template=[("BITS", d.bits), ("GS", d.group_size), ("KC", KC_V1), ("NSG", NSG_V1)],
        grid=(slots * nt2 * TG_V1, 1, 1),
        threadgroup=(TG_V1, 1, 1),
        output_shapes=[(P, H)],
        output_dtypes=[mx.float32],
    )
    return y


def _maxr(rows):
    for m in (8, 16, 32):
        if rows <= m:
            return m
    raise ValueError("more than 32 rows")


def _static_reason(mod):
    """Checks that depend only on the module (not on the call); None if eligible."""
    from mlx_lm.models import switch_layers as SL

    projs = (mod.gate_proj, mod.up_proj, mod.down_proj)
    if not all(isinstance(p, SL.QuantizedSwitchLinear) for p in projs):
        return "not quantized"
    if any(getattr(p, "mode", "affine") != "affine" for p in projs):
        return "not affine quantization"
    if any(p.get("biases") is None for p in projs):
        return "no quantization biases"
    if any("bias" in p for p in projs):
        return "projection has an additive bias"
    if getattr(mod.gate_proj, "global_scale", None) is not None:
        return "global scale"
    if type(mod.activation).__name__ != "SwiGLU":
        return f"activation {type(mod.activation).__name__}"
    g, u, d = projs
    if (g.bits, g.group_size) != (u.bits, u.group_size):
        return "gate/up quantization differs"
    for p in projs:
        if p.bits not in (2, 4, 8):
            return f"{p.bits}-bit weights"
        if p.input_dims % p.group_size or p.group_size % (32 // p.bits):
            return "group size does not tile the row"
    return None


def _rows_reason(x, indices):
    K = indices.shape[-1]
    rows = x.size // x.shape[-1]
    if rows > 32 or rows * K > MAX_PAIRS:
        return f"{rows} rows x top-{K} exceeds the task table"
    return None


def why_not_eligible(mod, x, indices):
    """None if the fused path can handle this call, else a reason string."""
    return _static_reason(mod) or _rows_reason(x, indices)


def distinct_switch_glu(mod, x, indices, out_dtype=None, variant="auto"):
    """Same result as SwitchGLU.__call__(x, indices), shape [..., K, H].

    Math is float32; the result is cast to out_dtype (default: x.dtype).
    variant: "v6" / "v7" (v4 / v5 with 3 GPU operations per call), "v4" (v2 + shared task table), "v5" (v3 + shared task table),
    "v3" (v2 + split-K + prefetch, <= 8 rows), "v2" (register-direct simdgroup-matrix, <= 8 rows), "v1" (simdgroup-matrix
    with threadgroup staging, <= 8 rows), "v0" (simple, <= 32 rows), or "auto" (best that applies).
    """
    H = x.shape[-1]
    rows = x.size // H
    if variant == "auto":
        variant = "v7" if v4_ok(mod, rows) else ("v1" if v1_ok(mod, rows) else "v0")
    if variant in ("v8", "v9", "v10"):
        sd = _single_dispatch()
        if not sd.ok(mod, rows):
            raise ValueError(f"{variant} needs <= 8 rows, 4/8-bit weights, dims divisible by 64, one scale dtype")
        return sd.switch_glu(mod, x, indices, variant, out_dtype or x.dtype)
    if variant == "v12":
        if not v12_ok(mod, rows):
            raise ValueError("v12 needs <= 8 rows, 4/8-bit weights, dims divisible by 64 and gate/up group size % 64 == 0")
        return _distinct_v12(mod, x, indices, out_dtype or x.dtype).reshape(*indices.shape, H)
    if variant in ("v6", "v7", "v11", "v11h"):
        if not v2_ok(mod, rows):
            raise ValueError(f"{variant} needs <= 8 rows, 4/8-bit weights and dims divisible by 64")
        y = _distinct_v67(mod, x, indices, variant, out_dtype or x.dtype)
        return y.reshape(*indices.shape, H)
    if variant in ("v4", "v5"):
        if not v2_ok(mod, rows):
            raise ValueError(f"{variant} needs <= 8 rows, 4/8-bit weights and dims divisible by 64")
        y = _distinct_v45(mod, x, indices, variant)
    elif variant == "v3":
        if not v3_ok(mod, rows):
            raise ValueError("v3 needs <= 8 rows, 4/8-bit weights and dims divisible by 64")
        y = _distinct_v3(mod, x, indices)
    elif variant == "v2":
        if not v2_ok(mod, rows):
            raise ValueError("v2 needs <= 8 rows, 4/8-bit weights and dims divisible by 64")
        y = _distinct_v2(mod, x, indices)
    elif variant == "v1":
        if not v1_ok(mod, rows):
            raise ValueError("v1 needs <= 8 rows and dims that tile by 8 outputs / 64 columns")
        y = _distinct_v1(mod, x, indices)
    else:
        y = _distinct_v0(mod, x, indices)
    return y.reshape(*indices.shape, H).astype(out_dtype or x.dtype)


def _distinct_v0(mod, x, indices):
    k = _get_kernels()
    g, u, d = mod.gate_proj, mod.up_proj, mod.down_proj
    H = x.shape[-1]
    K = indices.shape[-1]
    xr = x.reshape(-1, H)
    R = xr.shape[0]
    P = R * K
    I = g.output_dims
    E = g.num_experts
    idx = indices.reshape(-1).astype(mx.int32)
    slots = min(P, E)
    maxr = _maxr(R)

    nt1 = math.ceil(I / NSG)
    dims1 = mx.array([H, I, K, P, nt1], dtype=mx.int32)
    (h,) = k["gate_up"](
        inputs=[xr, idx, g.weight, g.scales, g.biases, u.weight, u.scales, u.biases, dims1],
        template=[("BITS", g.bits), ("GS", g.group_size), ("MAXR", maxr), ("NSG", NSG)],
        grid=(slots * nt1 * TG, 1, 1),
        threadgroup=(TG, 1, 1),
        output_shapes=[(P, I)],
        output_dtypes=[mx.float32],
    )

    nt2 = math.ceil(H / NSG)
    dims2 = mx.array([I, H, K, P, nt2], dtype=mx.int32)
    (y,) = k["down"](
        inputs=[h, idx, d.weight, d.scales, d.biases, dims2],
        template=[("BITS", d.bits), ("GS", d.group_size), ("MAXR", maxr), ("NSG", NSG)],
        grid=(slots * nt2 * TG, 1, 1),
        threadgroup=(TG, 1, 1),
        output_shapes=[(P, H)],
        output_dtypes=[mx.float32],
    )
    return y


# ---------------------------------------------------------------------------
# Patching mlx-lm so whole models use the kernel
# ---------------------------------------------------------------------------

_saved = {}
STATS = {"fused": 0, "fallback": 0, "reasons": {}}


_UNSET = object()

# which <= 8-row kernel install() uses; override with FUSED_VARIANT=v7 etc.
import os as _os
HOT_VARIANT = _os.environ.get("FUSED_VARIANT", "v7")
# Simdgroups per threadgroup for the split-K kernels (v7 / v11): each threadgroup
# computes one 8-output x 8-row tile and splits the input columns NSG ways.
# Threadgroup size = 32 * NSG. Valid: 2, 4, 8 (the final reduction needs >= 64 threads).
HOT_NSG = int(_os.environ.get("FUSED_NSG", "4"))
# Fewest rows routed to the fused kernel; smaller calls use stock MLX. On a full
# Granite verify pass (Dec 4) v7 was slower than stock at 2-6 rows (fixed cost of
# 3 dispatches) and tied/won at 7-8. Re-measure the crossover with
# diag_verify.py --min-rows 2 and set FUSED_MIN_ROWS to the first winning row count.
MIN_ROWS = int(_os.environ.get("FUSED_MIN_ROWS", "7"))


def _fused_call(self, x, indices):
    """Patched SwitchGLU.__call__. Kept lean: during a verify pass MLX builds the whole
    graph in Python before the GPU starts, so per-call Python work adds to latency."""
    static = self.__dict__.get("_fused_static", _UNSET)
    if static is _UNSET:                                   # module checks: once per module
        static = _static_reason(self)
        self.__dict__["_fused_static"] = static
    rows = x.size // x.shape[-1]
    if static is None and max(2, MIN_ROWS) <= rows <= 8 and _v2_static_ok(self):
        STATS["fused"] += 1
        if HOT_VARIANT == "v12" and self.__dict__.get("_fused_v12ok", None) is not False:
            ok12 = self.__dict__.get("_fused_v12ok")
            if ok12 is None:
                ok12 = v12_ok(self, 1)
                self.__dict__["_fused_v12ok"] = ok12
            if ok12:
                return _distinct_v12(self, x, indices, x.dtype).reshape(*indices.shape, x.shape[-1])
        if HOT_VARIANT in ("v6", "v7", "v11", "v11h") or HOT_VARIANT == "v12":
            y = _distinct_v67(self, x, indices, "v11" if HOT_VARIANT == "v12" else HOT_VARIANT, x.dtype)
            return y.reshape(*indices.shape, x.shape[-1])
        return distinct_switch_glu(self, x, indices, variant=HOT_VARIANT)
    if static is None and rows <= 8 and _v2_static_ok(self):
        reason = f"{rows} rows < MIN_ROWS={MIN_ROWS} (stock is faster)"
    else:
        reason = static or ("1 row (stock is faster)" if rows == 1 else _rows_reason(x, indices))
    if reason is None:                                     # 9-32 rows: simple kernel
        STATS["fused"] += 1
        return distinct_switch_glu(self, x, indices)
    STATS["fallback"] += 1
    STATS["reasons"][reason] = STATS["reasons"].get(reason, 0) + 1
    return _saved["orig"](self, x, indices)


def _v2_static_ok(mod):
    ok = mod.__dict__.get("_fused_v2ok", _UNSET)
    if ok is _UNSET:
        ok = v2_ok(mod, 1)
        mod.__dict__["_fused_v2ok"] = ok
    return ok


def set_variant(spec):
    """'v11' or 'v11@8' (variant @ simdgroups per threadgroup) -> sets HOT_VARIANT / HOT_NSG."""
    global HOT_VARIANT, HOT_NSG
    v, _, n = spec.partition("@")
    HOT_VARIANT = v
    HOT_NSG = int(n) if n else int(_os.environ.get("FUSED_NSG", "4"))
    if HOT_NSG not in (2, 4, 8):
        raise ValueError("NSG must be 2, 4 or 8")


def install():
    """Route every SwitchGLU call through the distinct-expert kernel (with fallback).

    Works with or without common.py's routing recorder: if common is
    imported, its wrapper keeps recording and calls the fused path inside.
    """
    import sys

    from mlx_lm.models import switch_layers as SL

    if _saved:
        return
    common = sys.modules.get("common")
    if common is not None and hasattr(common, "_ORIG_SWITCHGLU_CALL"):
        _saved["orig"] = common._ORIG_SWITCHGLU_CALL
        _saved["where"] = "common"
        common._ORIG_SWITCHGLU_CALL = _fused_call
    else:
        _saved["orig"] = SL.SwitchGLU.__call__
        _saved["where"] = "class"
        SL.SwitchGLU.__call__ = _fused_call


def uninstall():
    import sys

    from mlx_lm.models import switch_layers as SL

    if not _saved:
        return
    if _saved["where"] == "common":
        sys.modules["common"]._ORIG_SWITCHGLU_CALL = _saved["orig"]
    else:
        SL.SwitchGLU.__call__ = _saved["orig"]
    _saved.clear()
