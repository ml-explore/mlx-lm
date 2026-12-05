"""Single-dispatch MoE block: the cross-threadgroup synchronization study.

v7 runs the MoE block as three dependent dispatches (prep -> gate_up -> down).
Each dispatch boundary is an implicit device-wide barrier, but also a launch
and a pipeline drain, which is the per-call latency v7 still loses on. Here
the whole block is ONE dispatch and the dependencies are enforced inside it.

Phases and dependencies
  prep      item 0 builds the task table; every prep item writes a chunk of
            the padded, permuted float32 activations (xa)
  gate_up   one item per (slot, 8-output tile); needs the table and all of xa
  down      one item per (slot, 8-output tile); needs every gate_up tile of
            THAT slot (expert), not of all experts

v8: per-expert ready flags + ordered work queue (one item per threadgroup)
  Each threadgroup claims an item number from an atomic counter, so items are
  claimed in order prep < gate_up < down. A gate_up item waits until the
  "prep done" counter reaches the number of prep items; a down item for slot s
  waits until ready[s] reaches the number of gate_up tiles per slot.
  Deadlock freedom does not need any co-residency guarantee: an item only
  waits on lower-numbered items, which were claimed by threadgroups that are
  already running.

v9: global barriers + persistent threadgroups
  NP threadgroups (FUSED_PERSIST, default 80) loop over each phase's items
  with stride NP and meet at a grid-wide barrier (atomic arrival counter)
  between phases. Every expert waits for the slowest tile of the previous
  phase. If the NP threadgroups are not all resident at once this would
  deadlock; Metal gives no guarantee, so every spin is bounded and sets an
  error flag instead of hanging.

v10: v8 with a lagged slot-major claim order (gu(s+1) is claimed before down(s)),
  so fewer threadgroups sit spinning on unfinished experts. Same deadlock argument.

Handoffs use device-scope sequentially consistent fences, which our Metal
litmus tests (base M5) showed are required and sufficient for cross-
threadgroup message passing.

Counters (int32, zeroed per call)
  ctr[0] work queue   ctr[1] prep items done   ctr[2 + s] gate_up tiles done for slot s
  ctr[66] barrier arrivals   ctr[67] error flag (a bounded spin timed out)

The compute (split-K over the 4 simdgroups, weights dequantized straight into
simdgroup-matrix registers, permuted 64-column blocks) is v7's, moved into
device functions.
"""

import math
import os

import mlx.core as mx

NSG = 4
TG = 32 * NSG
N_CTR = 68
SPIN_LIMIT = 1 << 24
PERSIST = int(os.environ.get("FUSED_PERSIST", "80"))
LAST_CTR = {}          # last counter buffer per variant, for checking the error flag

_HEADER = r"""
#include <metal_simdgroup_matrix>
#include <metal_atomic>
using namespace metal;

#define CTR_QUEUE   0
#define CTR_PREP    1
#define CTR_READY   2
#define CTR_BARRIER 66
#define CTR_ERROR   67

inline void sd_lane_coords(threadgroup float* probe, uint lane,
                           thread int& k0, thread int& n0, thread int& k1, thread int& n1) {
    probe[lane] = (float)lane;
    probe[lane + 32] = (float)(lane + 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 Pm;
    simdgroup_load(Pm, probe, 8);
    const int pe0 = (int)Pm.thread_elements()[0];
    const int pe1 = (int)Pm.thread_elements()[1];
    k0 = pe0 >> 3; n0 = pe0 & 7;
    k1 = pe1 >> 3; n1 = pe1 & 7;
}

// ---- handoff primitives -------------------------------------------------
// publish: every thread's prior device writes become visible, then one atomic add
inline void sd_publish(device atomic_int* c, uint tid) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) atomic_fetch_add_explicit(c, 1, memory_order_relaxed);
}

// wait until *c >= target (bounded), then every thread fences before reading
inline void sd_wait(device atomic_int* c, int target, device atomic_int* err, uint tid) {
    if (tid == 0) {
        uint spins = 0;
        while (atomic_load_explicit(c, memory_order_relaxed) < target) {
            if (++spins > SPIN_LIMIT) { atomic_store_explicit(err, 1, memory_order_relaxed); break; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
}

// ---- phase 1: prep ------------------------------------------------------
template <typename XT, typename IT>
inline void sd_prep(int item, const device XT* x, const device IT* idx, int R, int H, int P,
                    device float* xa, device int* tbl,
                    threadgroup int* t_e, threadgroup int* t_first, threadgroup int* slot_e,
                    uint tid, int tg_size) {
    const int gid = item * tg_size + (int)tid;
    if (gid < 8 * H) {
        const int r = gid / H;
        const int c = gid % H;
        const int dst = (c & ~63) + (c & 7) * 8 + ((c & 63) >> 3);
        xa[r * H + dst] = (r < R) ? static_cast<float>(x[r * H + c]) : 0.0f;
    }
    if (item == 0) {
        if ((int)tid < P) t_e[tid] = (int)idx[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((int)tid < P) {
            const int e = t_e[tid];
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
}

// ---- phases 2 and 3: one 8-output tile, split-K over the NSG simdgroups ----
// MODE 0: gate_up (A = xa rows, writes silu(g)*u into hg in permuted order)
// MODE 1: down    (A = this slot's hg rows, writes y)
template <int MODE, int BITS, int GS, int NSG, typename ST, typename OT>
inline void sd_tile(int slot, int o0, const device int* tbl, int K, int IN, int OUT,
                    const device float* A_base,
                    const device uint32_t* wq0, const device ST* s0, const device ST* b0,
                    const device uint32_t* wq1, const device ST* s1, const device ST* b1,
                    device float* hg, device OT* y,
                    threadgroup float* Cs, threadgroup float* probe,
                    uint tid, uint lane, uint sg) {
    const int e   = tbl[1 + slot];
    const int cnt = tbl[65 + slot];
    int pr[8];
    for (int i = 0; i < 8; i++) pr[i] = (i < cnt) ? tbl[129 + slot * 8 + i] : 0;

    int k0, n0, k1, n1;
    sd_lane_coords(probe + sg * 64, lane, k0, n0, k1, n1);

    constexpr int  PER  = 32 / BITS;
    constexpr uint MASK = (1u << BITS) - 1u;
    constexpr int  WPE  = 8 / PER;
    const int WPR = IN / PER;
    const int GPR = IN / GS;
    const size_t row0 = (size_t)e * (size_t)OUT + (size_t)(o0 + n0);
    const size_t row1 = (size_t)e * (size_t)OUT + (size_t)(o0 + n1);
    const device uint32_t* w00 = wq0 + row0 * WPR;
    const device uint32_t* w01 = wq0 + row1 * WPR;
    const device uint32_t* w10 = wq1 + row0 * WPR;   // MODE 0 only (up_proj)
    const device uint32_t* w11 = wq1 + row1 * WPR;
    const device float* Ap = (MODE == 0) ? A_base : A_base + (size_t)slot * 8 * (size_t)IN;

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 Am, B0, B1;

    const int NB = IN / 64;
    for (int b = (int)sg; b < NB; b += NSG) {
        const int kc = b * 64;
        const int c0 = kc + 8 * k0;
        const int c1 = kc + 8 * k1;
        const float sa0 = static_cast<float>(s0[row0 * GPR + c0 / GS]);
        const float ba0 = static_cast<float>(b0[row0 * GPR + c0 / GS]);
        const float sa1 = static_cast<float>(s0[row1 * GPR + c1 / GS]);
        const float ba1 = static_cast<float>(b0[row1 * GPR + c1 / GS]);
        float sb0 = 0, bb0 = 0, sb1 = 0, bb1 = 0;
        uint qa0[WPE], qa1[WPE], qb0[WPE], qb1[WPE];
        for (int w = 0; w < WPE; w++) { qa0[w] = w00[c0 / PER + w]; qa1[w] = w01[c1 / PER + w]; }
        if (MODE == 0) {
            sb0 = static_cast<float>(s1[row0 * GPR + c0 / GS]);
            bb0 = static_cast<float>(b1[row0 * GPR + c0 / GS]);
            sb1 = static_cast<float>(s1[row1 * GPR + c1 / GS]);
            bb1 = static_cast<float>(b1[row1 * GPR + c1 / GS]);
            for (int w = 0; w < WPE; w++) { qb0[w] = w10[c0 / PER + w]; qb1[w] = w11[c1 / PER + w]; }
        }
        for (int t = 0; t < 8; t++) {
            const int wi = t / PER;
            const int sh = (t % PER) * BITS;
            B0.thread_elements()[0] = static_cast<float>((qa0[wi] >> sh) & MASK) * sa0 + ba0;
            B0.thread_elements()[1] = static_cast<float>((qa1[wi] >> sh) & MASK) * sa1 + ba1;
            simdgroup_load(Am, Ap + kc + t * 8, IN);
            simdgroup_multiply_accumulate(C0, Am, B0, C0);
            if (MODE == 0) {
                B1.thread_elements()[0] = static_cast<float>((qb0[wi] >> sh) & MASK) * sb0 + bb0;
                B1.thread_elements()[1] = static_cast<float>((qb1[wi] >> sh) & MASK) * sb1 + bb1;
                simdgroup_multiply_accumulate(C1, Am, B1, C1);
            }
        }
    }
    simdgroup_store(C0, Cs + (sg * 2 + 0) * 64, 8);
    simdgroup_store(C1, Cs + (sg * 2 + 1) * 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64) {
        float v0 = 0.0f, v1 = 0.0f;
        for (int s = 0; s < NSG; s++) { v0 += Cs[(s * 2 + 0) * 64 + tid]; v1 += Cs[(s * 2 + 1) * 64 + tid]; }
        const int r  = (int)tid >> 3;       // MODE 0: activation row; MODE 1: i-th pair of the slot
        const int nn = (int)tid & 7;
        if (MODE == 0) {
            const int o  = o0 + nn;
            const int op = (o & ~63) + (o & 7) * 8 + ((o & 63) >> 3);
            for (int i = 0; i < 8; i++) {
                if (i < cnt && pr[i] / K == r) {
                    hg[((size_t)slot * 8 + (size_t)i) * (size_t)OUT + (size_t)op] = (v0 / (1.0f + metal::exp(-v0))) * v1;
                }
            }
        } else if (r < cnt) {
            y[(size_t)pr[r] * (size_t)OUT + (size_t)(o0 + nn)] = static_cast<OT>(v0);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);   // Cs is reused by the next item
}
"""

_BODY = r"""
    const uint tid  = thread_position_in_threadgroup.x;
    const uint tg   = threadgroup_position_in_grid.x;
    const uint lane = tid & 31u;
    const uint sg   = tid >> 5;
    const int TGS = 32 * NSG;

    const int R     = dims[0];
    const int H     = dims[1];
    const int I     = dims[2];
    const int K     = dims[3];
    const int P     = dims[4];
    const int SLOTS = dims[5];
    const int NPREP = dims[6];
    const int NP    = dims[7];
    const int NT1 = I / 8;
    const int NT2 = H / 8;
    const int N1 = NPREP;
    const int N2 = N1 + SLOTS * NT1;
    const int N3 = N2 + SLOTS * NT2;

    threadgroup float Cs[NSG * 2 * 64];
    threadgroup float probe[NSG * 64];
    threadgroup int t_e[64];
    threadgroup int t_first[64];
    threadgroup int slot_e[64];
    threadgroup int item_sh;

    device atomic_int* ctr = (device atomic_int*)(ctr_in);
    device atomic_int* err = ctr + CTR_ERROR;

    if (VARIANT == 0) {
        // ---- v8: ordered work queue, per-expert ready flags ----
        if (tid == 0) item_sh = atomic_fetch_add_explicit(ctr + CTR_QUEUE, 1, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int item = item_sh;
        if (item < N1) {
            sd_prep(item, x, idx, R, H, P, xa, tbl, t_e, t_first, slot_e, tid, TGS);
            sd_publish(ctr + CTR_PREP, tid);
        } else if (item < N2) {
            sd_wait(ctr + CTR_PREP, N1, err, tid);
            const int slot = (item - N1) / NT1;
            const int o0 = ((item - N1) % NT1) * 8;
            if (slot < tbl[0]) {
                sd_tile<0, BITS_GU, GS_GU, NSG, ST, OT>(slot, o0, tbl, K, H, I, xa,
                    wq_g, s_g, b_g, wq_u, s_u, b_u, hg, y, Cs, probe, tid, lane, sg);
                sd_publish(ctr + CTR_READY + slot, tid);
            }
        } else if (item < N3) {
            sd_wait(ctr + CTR_PREP, N1, err, tid);
            const int slot = (item - N2) / NT2;
            const int o0 = ((item - N2) % NT2) * 8;
            if (slot < tbl[0]) {
                sd_wait(ctr + CTR_READY + slot, NT1, err, tid);
                sd_tile<1, BITS_D, GS_D, NSG, ST, OT>(slot, o0, tbl, K, I, H, hg,
                    wq_d, s_d, b_d, wq_d, s_d, b_d, hg, y, Cs, probe, tid, lane, sg);
            }
        }
    } else if (VARIANT == 2) {
        // ---- v10: v8 with a lagged slot-major claim order ----
        // claim order after prep: gu(0) | gu(1) down(0) | gu(2) down(1) | ... | down(SLOTS-1)
        // so down(s) is claimed only after gu(s+1), giving gu(s) time to finish
        // (fewer threadgroups spinning). Down still waits only on lower-numbered items.
        if (tid == 0) item_sh = atomic_fetch_add_explicit(ctr + CTR_QUEUE, 1, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int item = item_sh;
        if (item < N1) {
            sd_prep(item, x, idx, R, H, P, xa, tbl, t_e, t_first, slot_e, tid, TGS);
            sd_publish(ctr + CTR_PREP, tid);
        } else if (item < N3) {
            int kind, slot, tile;
            const int r = item - N1;
            const int G = NT1 + NT2;
            if (r < NT1) { kind = 0; slot = 0; tile = r; }
            else {
                const int r2 = r - NT1;
                const int g = 1 + r2 / G;
                const int t = r2 % G;
                if (g < SLOTS) {
                    if (t < NT1) { kind = 0; slot = g; tile = t; }
                    else         { kind = 1; slot = g - 1; tile = t - NT1; }
                } else { kind = 1; slot = SLOTS - 1; tile = r2 - (SLOTS - 1) * G; }
            }
            sd_wait(ctr + CTR_PREP, N1, err, tid);
            if (slot < tbl[0]) {
                if (kind == 0) {
                    sd_tile<0, BITS_GU, GS_GU, NSG, ST, OT>(slot, tile * 8, tbl, K, H, I, xa,
                        wq_g, s_g, b_g, wq_u, s_u, b_u, hg, y, Cs, probe, tid, lane, sg);
                    sd_publish(ctr + CTR_READY + slot, tid);
                } else {
                    sd_wait(ctr + CTR_READY + slot, NT1, err, tid);
                    sd_tile<1, BITS_D, GS_D, NSG, ST, OT>(slot, tile * 8, tbl, K, I, H, hg,
                        wq_d, s_d, b_d, wq_d, s_d, b_d, hg, y, Cs, probe, tid, lane, sg);
                }
            }
        }
    } else {
        // ---- v9: NP persistent threadgroups, global barrier between phases ----
        for (int item = (int)tg; item < N1; item += NP) {
            sd_prep(item, x, idx, R, H, P, xa, tbl, t_e, t_first, slot_e, tid, TGS);
        }
        sd_publish(ctr + CTR_BARRIER, tid);
        sd_wait(ctr + CTR_BARRIER, NP, err, tid);
        const int ns = tbl[0];
        for (int item = N1 + (int)tg; item < N2; item += NP) {
            const int slot = (item - N1) / NT1;
            if (slot < ns) {
                sd_tile<0, BITS_GU, GS_GU, NSG, ST, OT>(slot, ((item - N1) % NT1) * 8, tbl, K, H, I, xa,
                    wq_g, s_g, b_g, wq_u, s_u, b_u, hg, y, Cs, probe, tid, lane, sg);
            }
        }
        sd_publish(ctr + CTR_BARRIER, tid);
        sd_wait(ctr + CTR_BARRIER, 2 * NP, err, tid);
        for (int item = N2 + (int)tg; item < N3; item += NP) {
            const int slot = (item - N2) / NT2;
            if (slot < ns) {
                sd_tile<1, BITS_D, GS_D, NSG, ST, OT>(slot, ((item - N2) % NT2) * 8, tbl, K, I, H, hg,
                    wq_d, s_d, b_d, wq_d, s_d, b_d, hg, y, Cs, probe, tid, lane, sg);
            }
        }
    }
"""

_kernel = {}


def _get():
    if "k" not in _kernel:
        _kernel["k"] = mx.fast.metal_kernel(
            name="moe_single_dispatch",
            input_names=["x", "idx", "ctr_in", "wq_g", "s_g", "b_g", "wq_u", "s_u", "b_u",
                         "wq_d", "s_d", "b_d", "dims"],
            output_names=["y", "hg", "xa", "tbl"],
            source=_BODY.replace("SPIN_LIMIT", str(SPIN_LIMIT)),
            header=_HEADER.replace("SPIN_LIMIT", str(SPIN_LIMIT)),
        )
    return _kernel["k"]


def ok(mod, rows):
    try:
        from .fused import v2_ok
    except ImportError:
        from fused import v2_ok
    g, d = mod.gate_proj, mod.down_proj
    same_scale_dtype = g.scales.dtype == d.scales.dtype == mod.up_proj.scales.dtype
    return v2_ok(mod, rows) and same_scale_dtype


def switch_glu(mod, x, indices, variant="v8", out_dtype=None, persist=None):
    """One dispatch for the whole MoE block.
    variant: "v8" (ready flags), "v10" (ready flags, lagged slot-major order), "v9" (global barrier)."""
    g, u, d = mod.gate_proj, mod.up_proj, mod.down_proj
    H = x.shape[-1]
    K = indices.shape[-1]
    xr = x.reshape(-1, H)
    R = xr.shape[0]
    P = R * K
    I = g.output_dims
    E = g.num_experts
    slots = min(P, E)
    nprep = math.ceil(8 * H / TG)
    n_items = nprep + slots * (I // 8) + slots * (H // 8)
    np_ = persist or PERSIST
    n_tg = np_ if variant == "v9" else n_items
    out_dtype = out_dtype or x.dtype
    ctr = mx.zeros((N_CTR,), mx.int32)
    LAST_CTR[variant] = ctr
    dims = mx.array([R, H, I, K, P, slots, nprep, np_], dtype=mx.int32)
    y, _, _, _ = _get()(
        inputs=[xr, indices.reshape(-1), ctr, g.weight, g.scales, g.biases, u.weight, u.scales, u.biases,
                d.weight, d.scales, d.biases, dims],
        template=[("VARIANT", {"v8": 0, "v9": 1, "v10": 2}[variant]), ("NSG", NSG),
                  ("BITS_GU", g.bits), ("GS_GU", g.group_size), ("BITS_D", d.bits), ("GS_D", d.group_size),
                  ("ST", g.scales.dtype), ("OT", out_dtype)],
        grid=(n_tg * TG, 1, 1),
        threadgroup=(TG, 1, 1),
        output_shapes=[(P, H), (slots * 8, I), (8, H), (1 + 64 + 64 + 64 * 8,)],
        output_dtypes=[out_dtype, mx.float32, mx.float32, mx.int32],
    )
    return y.reshape(*indices.shape, H)


def timed_out(variant):
    """True if the last call of this variant hit a bounded spin (deadlock guard)."""
    c = LAST_CTR.get(variant)
    return bool(c is not None and int(c[67].item()) != 0)
