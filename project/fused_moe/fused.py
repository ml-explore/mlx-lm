import math
import os

import mlx.core as mx

KERNEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")


def read_kernel(name):
    with open(os.path.join(KERNEL_DIR, name)) as f:
        return f.read()


_PRECISION = {
    "v7": ("float", mx.float32),
    "v11": ("half", mx.float16),
}


def _sources(variant):
    tile_type, _ = _PRECISION[variant]
    header = read_kernel("moe.h") + f"#define MT {tile_type}\n#define CT float\n"
    return {
        "header": header,
        "prep": read_kernel("prep.metal"),
        "gate_up": read_kernel("gate_up.metal"),
        "down": read_kernel("down.metal"),
    }


_kernels = {}


def get_kernels(variant):
    if variant not in _kernels:
        s = _sources(variant)
        _kernels[variant] = {
            "prep": mx.fast.metal_kernel(
                name=f"moe_distinct_prep_{variant}",
                input_names=["x", "idx", "dims"],
                output_names=["tbl", "xa"],
                source=s["prep"],
                header=s["header"],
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
        output_dtypes=[mx.int32, _PRECISION[variant][1]],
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
        output_dtypes=[_PRECISION[variant][1]],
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
    rows = x.size // x.shape[-1]
    if MIN_ROWS <= rows <= 8:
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
