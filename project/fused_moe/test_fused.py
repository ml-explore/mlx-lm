import os
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import fused_moe.fused as fused

SHAPES = [
    ("granite", 1536, 512, 40, 8),
    ("qwen", 2048, 768, 128, 4),
]
TOLERANCE = {"v7": 1e-2, "v11": 2e-2}


def make_module(H, I, E, down_bits, seed):
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU

    mx.random.seed(seed)
    mod = SwitchGLU(H, I, E)
    nn.quantize(mod, group_size=64, bits=4)
    if down_bits != 4:
        mod.down_proj = QuantizedSwitchLinear(I, H, E, bias=False, group_size=64, bits=down_bits)
    mod.set_dtype(mx.bfloat16)
    return mod


def routing(R, K, E, kind, rng):
    if kind == "same":
        return np.tile(np.arange(K), (R, 1))
    if kind == "distinct":
        return (np.arange(R * K) % E).reshape(R, K)
    return np.stack([rng.choice(E, K, replace=False) for _ in range(R)])


def rel_err(got, ref):
    got = np.array(got.astype(mx.float32))
    ref = np.array(ref.astype(mx.float32))
    return float(np.abs(got - ref).max() / np.abs(ref).max())


def main():
    rng = np.random.default_rng(0)
    K = 8
    fails = 0
    n = 0
    print(f"{'shape':8s} {'var':4s} {'rows':>4} {'routing':8s} {'rel err':>9}")
    for name, H, I, E, down_bits in SHAPES:
        mod = make_module(H, I, E, down_bits, seed=H + E)
        for R in range(1, 9):
            for kind in ("random", "same", "distinct"):
                idx = routing(R, K, E, kind, rng)
                x = mx.random.normal((1, R, H)).astype(mx.bfloat16)
                xi = mx.array(idx.astype(np.uint32)).reshape(1, R, K)
                stock = mod(x, xi)
                for v in TOLERANCE:
                    err = rel_err(fused.distinct_switch_glu(mod, x, xi, v), stock)
                    ok = err <= TOLERANCE[v]
                    fails += not ok
                    n += 1
                    status = "FAIL"
                    if ok:
                        status = "ok"
                    print(f"{name:8s} {v:4s} {R:>4} {kind:8s} {err:>9.2e}  {status}")
    print(f"\n{n - fails}/{n} pass")
    sys.exit(int(fails > 0))


if __name__ == "__main__":
    main()
