"""v9 (global-barrier, persistent threadgroups): how many threadgroups can it use?

For each persistent count NP, runs v9 on one real MoE layer at 8 rows and reports
whether a bounded spin tripped (= not all NP threadgroups were resident, i.e. the
barrier would have deadlocked), whether the output matches v7, and the time.
Too few threadgroups leaves the GPU idle; too many deadlocks. v8 (ready flags)
needs no such tuning, which is part of the comparison.

  python fused_moe/sweep_persist.py --target models/granite-3b-a800m-4bit
"""

import argparse
import os
import statistics
import sys
import time

import mlx.core as mx
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import fused  # noqa: E402
import single_dispatch as sd  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True)
    ap.add_argument("--counts", default="8,16,32,64,80,120,160,240,320,480,640,960")
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args()

    import common
    from mlx_lm import load

    model, _ = load(args.target)
    layers = common.find_moe_layers(model)
    mod = layers[len(layers) // 2][2]
    K = common.top_k_of(model)
    E = mod.gate_proj.num_experts
    H = mod.gate_proj.input_dims
    rng = np.random.default_rng(0)
    x = mx.random.normal((1, args.rows, H)).astype(mod.gate_proj.scales.dtype)
    idx = mx.array(np.stack([rng.choice(E, K, replace=False) for _ in range(args.rows)]).astype(np.uint32))
    idx = idx.reshape(1, args.rows, K)
    ref = fused.distinct_switch_glu(mod, x, idx, out_dtype=mx.float32, variant="v7")
    mx.eval(ref)

    def t(fn):
        mx.eval(fn())
        ts = []
        for _ in range(args.reps):
            t0 = time.perf_counter()
            mx.eval(fn())
            ts.append(time.perf_counter() - t0)
        return statistics.median(ts) * 1e3

    print(f"{args.target}: one MoE layer, {args.rows} rows (single call incl. launch, median ms)\n")
    print(f"v7 (3 dispatches): {t(lambda: fused.distinct_switch_glu(mod, x, idx, variant='v7')):.3f} ms")
    print(f"v8 (ready flags):  {t(lambda: sd.switch_glu(mod, x, idx, 'v8')):.3f} ms\n")
    print(f"{'NP':>5} {'deadlock guard':>15} {'matches v7':>11} {'v9 ms':>8}")
    for n in [int(c) for c in args.counts.split(",")]:
        got = sd.switch_glu(mod, x, idx, "v9", out_dtype=mx.float32, persist=n)
        mx.eval(got)
        tripped = sd.timed_out("v9")
        rel = float(np.abs(np.array(got) - np.array(ref)).max() / np.abs(np.array(ref)).max())
        ms = float("nan") if tripped else t(lambda: sd.switch_glu(mod, x, idx, "v9", persist=n))
        print(f"{n:>5} {'TRIPPED' if tripped else 'ok':>15} {'yes' if rel < 1e-4 else 'NO':>11} {ms:>8.3f}")
    print("\nTRIPPED = some threadgroup spun past the limit: not all NP were resident, so a real barrier"
          " would deadlock. Use the fastest NP below the first TRIPPED for v9 (FUSED_PERSIST=...).")


if __name__ == "__main__":
    main()
