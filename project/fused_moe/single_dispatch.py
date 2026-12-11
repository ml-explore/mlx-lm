import math
import os

import mlx.core as mx

NSG = 4
TG = 32 * NSG
N_CTR = 68
PERSIST = int(os.environ.get("FUSED_PERSIST", "80"))
LAST_CTR = {}

KERNEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")


def _read(name):
    with open(os.path.join(KERNEL_DIR, name)) as f:
        return f.read()


_kernel = {}


def _get():
    if "k" not in _kernel:
        _kernel["k"] = mx.fast.metal_kernel(
            name="moe_single_dispatch",
            input_names=["x", "idx", "ctr_in", "wq_g", "s_g", "b_g", "wq_u", "s_u", "b_u",
                         "wq_d", "s_d", "b_d", "dims"],
            output_names=["y", "hg", "xa", "tbl"],
            source=_read("single_dispatch.metal"),
            header=_read("single_dispatch.h"),
        )
    return _kernel["k"]


def switch_glu(mod, x, indices, variant="v8", out_dtype=None, persist=None):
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
    return int(LAST_CTR[variant][67].item()) != 0
