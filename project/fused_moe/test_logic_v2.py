"""Check v2's indexing (emulate.distinct_switch_glu_v2) against MLX's gather_qmm.

  python fused_moe/test_logic_v2.py
"""
import os
import sys

import mlx.core as mx
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import emulate  # noqa: E402
from test_logic import make_module, proj_np, routing  # noqa: E402
from trace_format import fp32_expert_output  # noqa: E402


def main():
    rng = np.random.default_rng(1)
    n = 0
    worst = 0.0
    for (H, I, E, db) in [(128, 64, 16, 4), (192, 128, 40, 8), (256, 192, 64, 4)]:
        mod = make_module(H, I, E, db, seed=7 + H)
        gate, up, down = proj_np(mod.gate_proj), proj_np(mod.up_proj), proj_np(mod.down_proj)
        for R in (1, 3, 8):
            for kind in ("random", "same", "distinct"):
                K = 8
                idx = routing(R, K, E, kind, rng)
                x = mx.random.normal((1, R, H)).astype(mx.bfloat16)
                xi = mx.array(idx.astype(np.uint32)).reshape(1, R, K)
                ref = np.array(fp32_expert_output(mod, x, xi).astype(mx.float32)).reshape(R, K, H)
                got, table = emulate.distinct_switch_glu_v2(np.array(x.astype(mx.float32)).reshape(R, H), idx,
                                                            gate, up, down)
                rel = float(np.abs(got - ref).max() / np.abs(ref).max())
                worst = max(worst, rel)
                n += 1
                print(f"H={H:4d} I={I:4d} E={E:3d} down={db}b rows={R} {kind:8s} distinct={len(table):3d} "
                      f"rel err {rel:.2e} {'ok' if rel < 1e-4 else 'FAIL'}")
                assert rel < 1e-4
    print(f"\n{n}/{n} v2 cases match MLX's float32 gather_qmm (worst rel err {worst:.1e})")


if __name__ == "__main__":
    main()
