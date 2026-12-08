"""Where does the time in one verify pass go? Stock vs fused, same process.

For one real context it times a verify pass at the given row counts with
stock mlx-lm and with each fused variant in --variants (default v6,v7).
(An earlier version also had a "wrapper" mode, the patch forwarding to stock:
it matched stock, so the patch's Python cost is negligible.)
and splits each pass into
  build    host time to construct the forward graph (Python + MLX dispatch;
           the GPU has not started yet)
  total    build + GPU execution (mx.eval)

If fused's GPU part (total - build) is smaller than stock's but total is not,
the loss is on the host side.

  python fused_moe/diag_verify.py --target models/granite-3b-a800m-4bit
"""

import argparse
import os
import statistics
import sys
import time

import mlx.core as mx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import common  # noqa: E402
import fused_moe.fused as fused  # noqa: E402


def run_mode(model, cache, rows_all, rows, reps):
    builds, totals = [], []
    for i in range(reps + 3):
        t0 = time.perf_counter()
        out = model(rows_all[:rows][None], cache=cache)
        t1 = time.perf_counter()
        mx.eval(out)
        t2 = time.perf_counter()
        common.trim(cache, rows)
        if i >= 3:                         # warm-up passes
            builds.append(t1 - t0)
            totals.append(t2 - t0)
    return statistics.median(builds) * 1e3, statistics.median(totals) * 1e3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True)
    ap.add_argument("--rows", default="2,4,7,8")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--variants", default="v7,v8,v10,v9")
    ap.add_argument("--min-rows", type=int, default=2,
                    help="fused.MIN_ROWS during the run (2 = always use the fused kernel, to measure the raw crossover)")
    args = ap.parse_args()

    from mlx_lm import load

    model, tok = load(args.target)
    ids = common.encode_prompt(tok, common.PROMPTS[0])
    cache = common.new_cache(model)
    y = common.prefill(model, cache, ids)
    cont = tok.encode(" The quick brown fox jumps over the lazy dog again and again")[:7]
    rows_all = mx.concatenate([y, mx.array(cont, mx.uint32)])

    def use(variant):
        def setup():
            if variant == "stock":
                fused.uninstall()
            else:
                fused.install()
                fused.set_variant(variant)            # "v11" or "v11@8" (simdgroups per threadgroup)
                fused.MIN_ROWS = args.min_rows
        return setup

    modes = [("stock", use("stock"))] + [(v, use(v)) for v in args.variants.split(",")]
    print(f"{args.target}: verify pass, {args.reps} reps per cell (medians, ms)\n")
    print(f"{'rows':>4} | " + " | ".join(f"{m:>7} build  total    gpu" for m, _ in modes))
    for r in [int(v) for v in args.rows.split(",")]:
        cells = []
        for name, setup in modes:
            setup()
            b, t = run_mode(model, cache, rows_all, r, args.reps)
            cells.append(f"{'':>7} {b:>5.2f} {t:>6.2f} {t - b:>6.2f}")
        print(f"{r:>4} | " + " | ".join(cells))
    fused.uninstall()
    print("\nbuild = host time to construct the graph; gpu = total - build (approximately GPU time)")


if __name__ == "__main__":
    main()
