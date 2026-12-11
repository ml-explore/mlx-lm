import argparse
import itertools
import os
import random
import statistics
import sys
import time

import mlx.core as mx
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import common
import fused_moe.fused as fused


def wilcoxon_greater(x):
    ranks = np.argsort(np.argsort(np.abs(x))) + 1
    w = sum(r for r, v in zip(ranks, x) if v > 0)
    count = 0
    total = 0
    for signs in itertools.product((0, 1), repeat=len(x)):
        total += 1
        if sum(r for r, s in zip(ranks, signs) if s) >= w:
            count += 1
    return count / total


def set_mode(mode):
    if mode == "stock":
        fused.uninstall()
    else:
        fused.install()
        fused.set_variant("v11")
        fused.MIN_ROWS = 7


def one_pass(model, cache, rows):
    mx.synchronize()
    t0 = time.perf_counter()
    mx.eval(model(rows[None], cache=cache))
    mx.synchronize()
    t = time.perf_counter() - t0
    common.trim(cache, rows.shape[0])
    return t


def greedy_rows(model, tok, text, n):
    ids = common.encode_prompt(tok, text)
    cache = common.new_cache(model)
    y = common.prefill(model, cache, ids)
    seq = [int(y.item())]
    for _ in range(n - 1):
        logits = model(mx.array([seq[-1]], mx.uint32)[None], cache=cache)
        seq.append(int(mx.argmax(logits[0, -1]).item()))
    return ids, seq


def time_pairs(model, cache, rows, pairs, rng):
    for mode in ("stock", "v11"):
        set_mode(mode)
        for _ in range(3):
            one_pass(model, cache, rows)

    savings = []
    for _ in range(pairs):
        order = ["stock", "v11"]
        rng.shuffle(order)
        times = {}
        for mode in order:
            set_mode(mode)
            times[mode] = one_pass(model, cache, rows)
        savings.append((times["stock"] - times["v11"]) / times["stock"])
    return statistics.median(savings)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--rows", default="6,7,8")
    ap.add_argument("--pairs", type=int, default=30)
    ap.add_argument("--prompts", type=int, default=len(common.PROMPTS))
    args = ap.parse_args()

    from mlx_lm import load

    rng = random.Random(0)
    model, tok = load(args.target)
    row_counts = [int(r) for r in args.rows.split(",")]
    savings = {r: [] for r in row_counts}

    for pid, text in enumerate(common.PROMPTS[:args.prompts]):
        set_mode("stock")
        ids, seq = greedy_rows(model, tok, text, max(row_counts))
        cache = common.new_cache(model)
        common.prefill(model, cache, ids)

        for r in row_counts:
            rows = mx.array(seq[:r], mx.uint32)
            savings[r].append(time_pairs(model, cache, rows, args.pairs, rng))

        summary = []
        for r in row_counts:
            summary.append(f"{r} rows {100 * savings[r][-1]:+.1f}%")
        print(f"prompt {pid}: " + "  ".join(summary), flush=True)

    fused.uninstall()

    boot_rng = np.random.default_rng(0)
    print()
    print(f"{args.target}: interleaved A/B, {args.prompts} prompts x {args.pairs} pairs per row count")
    print()
    print(f"{'rows':>4}  {'saving':>8}  {'95% CI (prompts)':>18}  {'Wilcoxon p':>10}  {'faster':>8}")
    for r in row_counts:
        s = np.array(savings[r])
        boots = [np.median(boot_rng.choice(s, len(s))) for _ in range(5000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        p = wilcoxon_greater(s)
        faster = int((s > 0).sum())
        interval = f"{100 * lo:+.2f}% to {100 * hi:+.2f}%"
        print(f"{r:>4}  {100 * np.median(s):>+7.2f}%  {interval:>18}  {p:>10.2g}  {faster:>3} of {len(s)}")


if __name__ == "__main__":
    main()
