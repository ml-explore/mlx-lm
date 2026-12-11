import argparse
import os
import random
import sys

import mlx.core as mx
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import common
import fused_moe.fused as fused
import fused_moe.profile_layer as pl


def routing(rows, D, k, n_experts, rng):
    # Rows take consecutive windows of a repeated list of D experts, so they use exactly D distinct experts
    pool = rng.sample(range(n_experts), D)
    repeats = (rows * k) // D + 2
    seq = (pool * repeats)[:rows * k]
    return mx.array(np.array(seq, dtype=np.uint32).reshape(1, rows, k))


def linear_fit(xs, ys):
    xs = np.array(xs)
    ys = np.array(ys)
    slope, intercept = np.polyfit(xs, ys, 1)
    resid = ys - (intercept + slope * xs)
    r2 = 1 - (resid ** 2).sum() / ((ys - ys.mean()) ** 2).sum()
    return intercept, slope, r2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--reps", type=int, default=30)
    args = ap.parse_args()

    from mlx_lm import load

    fused.uninstall()
    model, tok = load(args.target)
    ids = common.encode_prompt(tok, common.PROMPTS[0])
    cache = common.new_cache(model)
    y = common.prefill(model, cache, ids)
    rows_all = mx.concatenate([y, mx.array(tok.encode(" a b c d e f g")[:7], mx.uint32)])
    calls, stock_call = pl.record_layers(model, cache, rows_all, 8)

    mods = [c[0] for c in calls]
    L = len(mods)
    k = calls[0][2].shape[-1]
    H = calls[0][1].shape[-1]
    dtype = calls[0][1].dtype
    E = mods[0].gate_proj.num_experts
    first = mods[0]
    bytes_expert = (
        pl.expert_bytes(first.gate_proj)
        + pl.expert_bytes(first.up_proj)
        + pl.expert_bytes(first.down_proj)
    )
    rng = random.Random(0)

    def measure(rows, D):
        idx = [routing(rows, D, k, E, rng) for _ in mods]
        xs = [mx.random.normal((1, rows, H)).astype(dtype) for _ in mods]
        mx.eval(idx, xs)

        def run_stock():
            return [stock_call(m, x, i) for m, x, i in zip(mods, xs, idx)]

        def run_v11():
            return [fused.fused_moe(m, x, i, "v11", dtype) for m, x, i in zip(mods, xs, idx)]

        return common.median_ms(run_stock, args.reps), common.median_ms(run_v11, args.reps)

    print()
    print(f"{args.target}: {L} MoE layers in one batch, top-{k} of {E} experts, "
          f"{bytes_expert / 2**20:.2f} MiB per expert, {args.reps} reps, medians")
    print()
    print("8 rows, varying distinct experts D")
    print(f"{'D':>4} {'stock ms':>9} {'v11 ms':>8} {'v11 faster':>11}")
    Ds = list(range(8, E + 1, 4))
    stock_times = []
    v11_times = []
    for D in Ds:
        ts, tv = measure(8, D)
        stock_times.append(ts)
        v11_times.append(tv)
        print(f"{D:>4} {ts:>9.3f} {tv:>8.3f} {100 * (1 - tv / ts):>+10.1f}%")

    fits = {}
    for name, times in (("stock", stock_times), ("v11", v11_times)):
        fixed, per_expert, r2 = linear_fit(Ds, times)
        fits[name] = (fixed, per_expert)
        bandwidth = bytes_expert * L / (per_expert * 1e-3) / 1e9
        print(f"  {name:>5}: {fixed:.3f} ms fixed + {per_expert * 1e3:.1f} us per distinct expert, "
              f"marginal {bandwidth:.0f} GB/s, R^2 = {r2:.3f}")

    D = 24
    stock_fixed, stock_slope = fits["stock"]
    v11_fixed, v11_slope = fits["v11"]
    fixed_gap = stock_fixed - v11_fixed
    per_expert_gap = (stock_slope - v11_slope) * D
    print(f"  at D = {D}: gap {fixed_gap + per_expert_gap:.3f} ms = "
          f"fixed {fixed_gap:+.3f} ms + per-expert {per_expert_gap:+.3f} ms")

    print()
    print("D = 16, varying rows")
    print(f"{'rows':>4} {'pairs':>6} {'stock ms':>9} {'v11 ms':>8}")
    for rows in (2, 3, 4, 6, 8):
        ts, tv = measure(rows, 16)
        print(f"{rows:>4} {rows * k:>6} {ts:>9.3f} {tv:>8.3f}")


if __name__ == "__main__":
    main()
