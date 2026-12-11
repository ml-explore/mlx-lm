import math
import os

import mlx.core as mx

_HEADER = r"""
#include <metal_simdgroup_matrix>
using namespace metal;
"""

_PREP = r"""
    const uint gid = thread_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint tg  = threadgroup_position_in_grid.x;
    const int R = dims[0];
    const int H = dims[1];
    const int P = dims[2];
    threadgroup int t_e[64];
    threadgroup int t_first[64];
    threadgroup int slot_e[64];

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

_GATE_UP = r"""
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
    const int o0 = ((int)tg % NT) * 8;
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
    uint ng0[WPE], ng1[WPE], nu0[WPE], nu1[WPE];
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

        const int bn = b + NSG;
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

_DOWN = r"""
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
    const int o0 = ((int)tg % NT) * 8;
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
            y[(size_t)pr[i] * (size_t)OUT + (size_t)(o0 + ((int)tid & 7))] = static_cast<OT>(v);
        }
    }
"""



def _to_half(src):
    replacements = [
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
        ("= (g / (1.0f + metal::exp(-g))) * u;",
         "= static_cast<MT>((g / (1.0f + metal::exp(-g))) * u);"),
    ]
    for old, new in replacements:
        src = src.replace(old, new)
    return src


_SOURCES = {
    "v7": {
        "header": _HEADER,
        "prep": _PREP,
        "gate_up": _GATE_UP,
        "down": _DOWN,
        "mid": mx.float32,
    },
    "v11": {
        "header": _HEADER + "#define MT half\n#define CT float\n",
        "prep": _PREP.replace(
            "xa[r * H + dst] = (r < R) ? static_cast<float>(x[r * H + c]) : 0.0f;",
            "xa[r * H + dst] = (r < R) ? static_cast<half>(x[r * H + c]) : (half)0;",
        ),
        "gate_up": _to_half(_GATE_UP),
        "down": _to_half(_DOWN),
        "mid": mx.float16,
    },
}

_kernels = {}


def get_kernels(variant):
    if variant not in _kernels:
        s = _SOURCES[variant]
        _kernels[variant] = {
            "prep": mx.fast.metal_kernel(
                name=f"moe_distinct_prep_{variant}",
                input_names=["x", "idx", "dims"],
                output_names=["tbl", "xa"],
                source=s["prep"],
            ),
            "gate_up": mx.fast.metal_kernel(
                name=f"moe_distinct_gate_up_{variant}",
                input_names=["xa", "tbl", "wq_g", "s_g", "b_g", "wq_u", "s_u", "b_u", "dims"],
                output_names=["hg"],
                source=s["gate_up"],
                header=s["header"],
            ),
            "down": mx.fast.metal_kernel(
                name=f"moe_distinct_down_{variant}",
                input_names=["hg", "tbl", "wq_d", "s_d", "b_d", "dims"],
                output_names=["y"],
                source=s["down"],
                header=s["header"],
            ),
        }
    return _kernels[variant]


_dims_cache = {}


def dims(*vals):
    if vals not in _dims_cache:
        _dims_cache[vals] = mx.array(list(vals), dtype=mx.int32)
    return _dims_cache[vals]


def prep(mod, x, indices, variant):
    H = x.shape[-1]
    xr = x.reshape(-1, H)
    R = xr.shape[0]
    P = R * indices.shape[-1]
    return get_kernels(variant)["prep"](
        inputs=[xr, indices.reshape(-1), dims(R, H, P)],
        grid=(max(256, math.ceil(8 * H / 256) * 256), 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1 + 64 + 64 + 64 * 8,), (8, H)],
        output_dtypes=[mx.int32, _SOURCES[variant]["mid"]],
    )


def gate_up(mod, x, indices, tbl, xa, variant, nsg):
    g = mod.gate_proj
    u = mod.up_proj
    H = x.shape[-1]
    K = indices.shape[-1]
    P = (x.size // H) * K
    I = g.output_dims
    slots = min(P, g.num_experts)
    tiles = math.ceil(I / 8)
    (hg,) = get_kernels(variant)["gate_up"](
        inputs=[
            xa, tbl,
            g.weight, g.scales, g.biases,
            u.weight, u.scales, u.biases,
            dims(H, I, K, P, tiles),
        ],
        template=[("BITS", g.bits), ("GS", g.group_size), ("NSG", nsg)],
        grid=(slots * tiles * 32 * nsg, 1, 1),
        threadgroup=(32 * nsg, 1, 1),
        output_shapes=[(slots * 8, I)],
        output_dtypes=[_SOURCES[variant]["mid"]],
    )
    return hg


def down(mod, x, indices, tbl, hg, variant, nsg, out_dtype):
    d = mod.down_proj
    H = x.shape[-1]
    K = indices.shape[-1]
    P = (x.size // H) * K
    I = mod.gate_proj.output_dims
    slots = min(P, mod.gate_proj.num_experts)
    tiles = math.ceil(H / 8)
    (y,) = get_kernels(variant)["down"](
        inputs=[hg, tbl, d.weight, d.scales, d.biases, dims(I, H, K, P, tiles)],
        template=[("BITS", d.bits), ("GS", d.group_size), ("NSG", nsg), ("OT", out_dtype)],
        grid=(slots * tiles * 32 * nsg, 1, 1),
        threadgroup=(32 * nsg, 1, 1),
        output_shapes=[(P, H)],
        output_dtypes=[out_dtype],
    )
    return y


def fused_moe(mod, x, indices, variant, out_dtype, nsg=None):
    if nsg is None:
        nsg = HOT_NSG
    tbl, xa = prep(mod, x, indices, variant)
    hg = gate_up(mod, x, indices, tbl, xa, variant, nsg)
    return down(mod, x, indices, tbl, hg, variant, nsg, out_dtype)


def supported(mod, rows):
    if rows > 8:
        return False
    for p in (mod.gate_proj, mod.up_proj, mod.down_proj):
        if p.bits not in (4, 8):
            return False
        if p.output_dims % 64 or p.input_dims % 64 or p.group_size % 8:
            return False
    return True


def why_not_eligible(mod):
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
    if type(mod.activation).__name__ != "SwiGLU":
        return f"activation {type(mod.activation).__name__}"
    g, u, _ = projs
    if (g.bits, g.group_size) != (u.bits, u.group_size):
        return "gate/up quantization differs"
    if not supported(mod, 1):
        return "needs 4/8-bit weights and dims divisible by 64"
    return None


def distinct_switch_glu(mod, x, indices, variant, out_dtype=None):
    if out_dtype is None:
        out_dtype = x.dtype
    H = x.shape[-1]
    if variant in ("v8", "v9", "v10"):
        from fused_moe import single_dispatch
        y = single_dispatch.switch_glu(mod, x, indices, variant, out_dtype)
    else:
        y = fused_moe(mod, x, indices, variant, out_dtype)
    return y.reshape(*indices.shape, H)


HOT_VARIANT = os.environ.get("FUSED_VARIANT", "v11")
HOT_NSG = int(os.environ.get("FUSED_NSG", "4"))
MIN_ROWS = int(os.environ.get("FUSED_MIN_ROWS", "7"))
STATS = {"fused": 0, "fallback": 0}
_saved = {}


def _fused_call(self, x, indices):
    if "_fused_reason" not in self.__dict__:
        self.__dict__["_fused_reason"] = why_not_eligible(self)
    rows = x.size // x.shape[-1]
    if self.__dict__["_fused_reason"] is None and MIN_ROWS <= rows <= 8:
        STATS["fused"] += 1
        return distinct_switch_glu(self, x, indices, HOT_VARIANT)
    STATS["fallback"] += 1
    return _saved["orig"](self, x, indices)


def set_variant(spec):
    global HOT_VARIANT, HOT_NSG
    variant, _, nsg = spec.partition("@")
    HOT_VARIANT = variant
    if nsg:
        HOT_NSG = int(nsg)


def install():
    import common

    if _saved:
        return
    _saved["orig"] = common._ORIG_SWITCHGLU_CALL
    common._ORIG_SWITCHGLU_CALL = _fused_call


def uninstall():
    import common

    if not _saved:
        return
    common._ORIG_SWITCHGLU_CALL = _saved["orig"]
    _saved.clear()
