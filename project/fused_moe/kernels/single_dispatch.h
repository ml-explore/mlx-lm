#include <metal_simdgroup_matrix>
#include <metal_atomic>
using namespace metal;

// Offsets into the shared counter array
#define CTR_QUEUE   0
#define CTR_PREP    1
#define CTR_READY   2
#define CTR_BARRIER 66
#define CTR_ERROR   67

// Find which 8x8 tile elements this lane holds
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

// Make this threadgroup's writes visible device-wide, then increment the counter
inline void sd_publish(device atomic_int* c, uint tid) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) atomic_fetch_add_explicit(c, 1, memory_order_relaxed);
}

// Spin until the counter reaches target (setting the error flag past the spin limit), then fence
inline void sd_wait(device atomic_int* c, int target, device atomic_int* err, uint tid) {
    if (tid == 0) {
        uint spins = 0;
        while (atomic_load_explicit(c, memory_order_relaxed) < target) {
            if (++spins > 16777216) { atomic_store_explicit(err, 1, memory_order_relaxed); break; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
}

// Same work as prep.metal, for one work item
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

// One (expert, 8-output tile): gate/up when MODE is 0, down when MODE is 1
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
    const device uint32_t* w10 = wq1 + row0 * WPR;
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
        const int r  = (int)tid >> 3;
        const int nn = (int)tid & 7;
        if (MODE == 0) {
            const int o  = o0 + nn;
            const int op = (o & ~63) + (o & 7) * 8 + ((o & 63) >> 3);
            for (int i = 0; i < 8; i++) {
                if (i < cnt && pr[i] / K == r) {
                    const size_t dst = ((size_t)slot * 8 + (size_t)i) * (size_t)OUT + (size_t)op;
                    hg[dst] = (v0 / (1.0f + metal::exp(-v0))) * v1;
                }
            }
        } else if (r < cnt) {
            y[(size_t)pr[r] * (size_t)OUT + (size_t)(o0 + nn)] = static_cast<OT>(v0);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
