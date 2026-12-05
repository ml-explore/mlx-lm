"""One MoE layer, stock MLX vs the distinct-expert kernel, rows 1..8.

Three routings with the same number of (row, expert) pairs:
  same      every row picks the same top-k experts   (distinct = k)
  random    each row picks k random experts           (realistic-ish)
  distinct  rows pick disjoint experts                (distinct = rows*k, capped at E)

The fused kernel should follow distinct experts: "same" stays near the 1-row
cost. Effective bandwidth = distinct experts x bytes per expert / time.

Warm vs cold: by default one layer is timed with 20 back-to-back calls, so its
weights partly stay in the GPU's caches and bandwidth looks higher than in a
real forward pass. --cold instead calls every MoE layer once per timed step
(each layer has its own weights, far more than fit in cache) and reports the
mean per layer, which is what a verify pass actually sees.

  python fused_moe/bench_layer.py --target mlx-community/Qwen3-30B-A3B-4bit
  python fused_moe/bench_layer.py --target models/granite-3.1-3b-a800m-4bit --layer 16
"""

import argparse
import json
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


def timeit(fn, reps, inner=20):
    """Median over reps of the mean time of `inner` back-to-back calls (one eval)."""
    mx.eval(fn())
    mx.eval(fn())
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        outs = [fn() for _ in range(inner)]
        mx.eval(outs)
        ts.append((time.perf_counter() - t0) / inner)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True)
    ap.add_argument("--layer", type=int, default=None, help="MoE layer index (default: middle)")
    ap.add_argument("--max-rows", type=int, default=8)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--variants", default="v7,v8,v9", help="fused variants to time (stock always included)")
    ap.add_argument("--cold", action="store_true", help="cycle through all MoE layers (cache-cold weights)")
    ap.add_argument("--out", default=None, help="optional JSON output path")
    args = ap.parse_args()

    import common
    from mlx_lm import load

    model, _ = load(args.target)
    layers = common.find_moe_layers(model)
    li = len(layers) // 2 if args.layer is None else args.layer
    _, _, mod = layers[li]
    facts = common.moe_facts(model)
    K = common.top_k_of(model)
    E = facts["num_experts"]
    H = facts["hidden"]
    bpe = facts["bytes_per_expert"][li]
    dtype = mod.gate_proj.scales.dtype
    reason = fused.why_not_eligible(mod, mx.zeros((1, 1, H), dtype), mx.zeros((1, 1, K), mx.uint32))
    if reason:
        sys.exit(f"fused kernel cannot run this layer: {reason}")
    print(f"{args.target}: MoE layer {li}, {E} experts, top-{K}, {bpe / 2**20:.2f} MiB per expert, "
          f"bits gate/up/down {facts['proj_bits']}")

    rng = np.random.default_rng(0)
    mods = [m for _, _, m in layers] if args.cold else [mod]
    if args.cold:
        bpe = sum(facts["bytes_per_expert"]) / len(facts["bytes_per_expert"])
        print(f"cold: one call per MoE layer per step ({len(mods)} layers), times are per layer")
    inner = 1 if args.cold else 20

    def per_layer(fn):
        return timeit(lambda: [fn(m) for m in mods], args.reps, inner=inner) / len(mods)

    def cpu_ms(fn):
        """Host time to build one step's graph (no GPU work): Python + MLX dispatch."""
        ts = []
        for _ in range(max(3, args.reps // 3)):
            t0 = time.perf_counter()
            outs = [fn(m) for m in mods]
            ts.append((time.perf_counter() - t0) / len(mods))
            mx.eval(outs)
        return statistics.median(ts) * 1e3

    variants = [("stock", lambda m, x, xi: m(x, xi))] + [
        (v, (lambda v: lambda m, x, xi: fused.distinct_switch_glu(m, x, xi, variant=v))(v))
        for v in args.variants.split(",")]
    best = args.variants.split(",")[-1]
    rows_out = []
    print(f"\n{'rows':>4} {'routing':8s} {'distinct':>8} " + " ".join(f"{n + ' ms':>9}" for n, _ in variants)
          + f" {best + ' vs stock':>11} {'stock GB/s':>10} {best + ' GB/s':>8}")
    for r in range(1, args.max_rows + 1):
        x = mx.random.normal((1, r, H)).astype(dtype)
        for kind in ("same", "random", "distinct"):
            if kind == "same":
                idx = np.tile(np.arange(K), (r, 1))
            elif kind == "distinct":
                idx = (np.arange(r * K) % E).reshape(r, K)
            else:
                idx = np.stack([rng.choice(E, K, replace=False) for _ in range(r)])
            u = len(np.unique(idx))
            xi = mx.array(idx.astype(np.uint32)).reshape(1, r, K)
            t = {}
            for name, fn in variants:
                ok = name == "stock" or name == "v0" or getattr(fused, f"{name}_ok")(mod, r)
                t[name] = per_layer(lambda m: fn(m, x, xi)) if ok else float("nan")
            rec = dict(rows=r, routing=kind, distinct=u, **{f"{n}_ms": v * 1e3 for n, v in t.items()},
                       stock_GBps=u * bpe / t["stock"] / 1e9, best_GBps=u * bpe / t[best] / 1e9)
            rows_out.append(rec)
            print(f"{r:>4} {kind:8s} {u:>8} " + " ".join(f"{t[n] * 1e3:>9.3f}" for n, _ in variants)
                  + f" {t['stock'] / t[best]:>10.2f}x {rec['stock_GBps']:>10.1f} {rec['best_GBps']:>8.1f}")
    # host-side cost per call: if a variant's GPU time is below this, it is CPU-bound
    x = mx.random.normal((1, 8, H)).astype(dtype)
    xi = mx.array(np.stack([rng.choice(E, K, replace=False) for _ in range(8)]).astype(np.uint32)).reshape(1, 8, K)
    print("\nhost (CPU) time to dispatch one call at 8 rows, per layer:")
    for name, fn in variants:
        print(f"  {name:6s} {cpu_ms(lambda m: fn(m, x, xi)):.3f} ms")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(dict(target=args.target, layer=li, cold=args.cold, bytes_per_expert=bpe, results=rows_out), f, indent=1)
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
