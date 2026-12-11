import os
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import emulate
from trace_format import fp32_expert_output


def make_module(H, I, E, down_bits, seed):
    from mlx_lm.models.switch_layers import SwitchGLU

    mx.random.seed(seed)
    mod = SwitchGLU(H, I, E)
    nn.quantize(mod, group_size=64, bits=4)
    if down_bits != 4:
        from mlx_lm.models.switch_layers import QuantizedSwitchLinear

        d = QuantizedSwitchLinear(I, H, E, bias=False, group_size=64, bits=down_bits)
        mod.down_proj = d
    mod.set_dtype(mx.bfloat16)
    return mod


def proj_np(p):
    return (np.array(p.weight), np.array(p.scales.astype(mx.float32)),
            np.array(p.biases.astype(mx.float32)), p.bits, p.group_size)


def routing(R, K, E, kind, rng):
    if kind == "same":
        return np.tile(np.arange(K), (R, 1))
    if kind == "distinct":
        return (np.arange(R * K) % E).reshape(R, K)
    return np.stack([rng.choice(E, K, replace=False) for _ in range(R)])


def main():
    rng = np.random.default_rng(1)
    worst = 0.0
    n = 0
    for (H, I, E, db) in [(128, 64, 16, 4), (192, 128, 40, 8), (256, 192, 64, 4)]:
        mod = make_module(H, I, E, db, seed=7 + H)
        gate = proj_np(mod.gate_proj)
        up = proj_np(mod.up_proj)
        down = proj_np(mod.down_proj)
        for R in (1, 3, 8):
            for kind in ("random", "same", "distinct"):
                K = 8
                idx = routing(R, K, E, kind, rng)
                x = mx.random.normal((1, R, H)).astype(mx.bfloat16)
                xi = mx.array(idx.astype(np.uint32)).reshape(1, R, K)
                ref = np.array(fp32_expert_output(mod, x, xi).astype(mx.float32)).reshape(R, K, H)
                xf = np.array(x.astype(mx.float32)).reshape(R, H)
                got, table = emulate.tiled_switch_glu(xf, idx, gate, up, down)
                pairs = sorted(p for _, ps in table for p in ps)
                assert pairs == list(range(R * K)), "task table misses or repeats a pair"
                assert len(table) == len(np.unique(idx)), "slot count != distinct experts"
                rel = float(np.abs(got - ref).max() / np.abs(ref).max())
                worst = max(worst, rel)
                n += 1
                status = "FAIL"
                if rel < 1e-4:
                    status = "ok"
                print(f"H={H:4d} I={I:4d} E={E:3d} down={db}b rows={R} {kind:8s} "
                      f"distinct={len(table):3d}  rel err {rel:.2e}  {status}")
                assert rel < 1e-4
    print(f"\n{n}/{n} cases match MLX's float32 gather_qmm (worst rel err {worst:.1e})")


if __name__ == "__main__":
    main()
