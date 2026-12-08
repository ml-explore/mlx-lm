"""Does a fused kernel pick the same next token as stock MLX? (no drift)

Speculative-decoding runs cannot answer this cleanly: once one near-tie
token flips, the rest of the text differs and acceptance is compared on
different continuations. Here every mode sees IDENTICAL inputs:

  1. For each prompt, generate a greedy continuation with stock MLX one
     token at a time (1-row passes, like plain decoding).
  2. Walk that text in windows of --rows tokens. For each window run one
     verify pass per mode on the same cache and the same rows, and take the
     argmax token of every row.
  3. Report how often modes agree, and how close the stock logits were
     (top-1 minus top-2 gap) where they disagree.

The "stock 8-row vs 1-row" line is the floor: MLX itself picks a different
kernel for 8 rows than for 1, so some near-ties already flip with stock.

  python fused_moe/agree.py --target models/granite-3b-a800m-4bit
"""

import argparse
import os
import statistics
import sys

import mlx.core as mx
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import common  # noqa: E402
import fused_moe.fused as fused  # noqa: E402


def set_mode(mode):
    if mode == "stock":
        fused.uninstall()
    else:
        fused.install()
        fused.set_variant(mode)
        fused.MIN_ROWS = 2


def greedy_continuation(model, ids, n):
    set_mode("stock")
    cache = common.new_cache(model)
    y = common.prefill(model, cache, ids)
    out = []
    for _ in range(n):
        t = mx.argmax(model(y[None], cache=cache)[0, -1])
        mx.eval(t)
        out.append(t.item())
        y = t.reshape(1).astype(mx.uint32)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True)
    ap.add_argument("--variants", default="v7,v11")
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=256, help="greedy tokens per prompt")
    ap.add_argument("--prompts", type=int, default=len(common.PROMPTS))
    args = ap.parse_args()

    from mlx_lm import load

    model, tok = load(args.target)
    variants = args.variants.split(",")
    modes = variants + ["stock"]          # stock last: its cache entries are the ones kept
    R = args.rows

    n_pos = 0
    agree = {v: 0 for v in variants}          # variant vs stock 8-row
    agree_greedy = {m: 0 for m in modes}      # mode vs 1-row greedy token
    gaps_dis = {v: [] for v in variants}      # stock top1-top2 gap where variant disagrees
    gaps_all = []
    maxdiff = {v: [] for v in variants}       # max |logit - stock logit| per row

    for pid, text in enumerate(common.PROMPTS[: args.prompts]):
        ids = common.encode_prompt(tok, text)
        cont = greedy_continuation(model, ids, args.tokens)
        cache = common.new_cache(model)
        y = common.prefill(model, cache, ids)
        seq = [int(y.item())] + cont          # row j of a window predicts seq[w + j + 1]
        for w in range(0, len(cont) - R + 1, R):
            rows = mx.array(seq[w: w + R], mx.uint32)[None]
            target = np.array(seq[w + 1: w + R + 1])
            logits = {}
            for m in modes:
                set_mode(m)
                out = model(rows, cache=cache)[0].astype(mx.float32)
                mx.eval(out)
                logits[m] = np.array(out)
                if m != "stock":
                    common.trim(cache, R)
            s = logits["stock"]
            s_arg = s.argmax(-1)
            top2 = np.sort(s, axis=-1)[:, -2:]
            gap = top2[:, 1] - top2[:, 0]
            gaps_all.extend(gap.tolist())
            n_pos += R
            for m in modes:
                agree_greedy[m] += int((logits[m].argmax(-1) == target).sum())
            for v in variants:
                a = logits[v].argmax(-1)
                same = a == s_arg
                agree[v] += int(same.sum())
                gaps_dis[v].extend(gap[~same].tolist())
                maxdiff[v].extend(np.abs(logits[v] - s).max(-1).tolist())
        print(f"prompt {pid}: {n_pos} positions so far", flush=True)
    fused.uninstall()

    print(f"\n{args.target}: {n_pos} positions ({args.prompts} prompts x {args.tokens} tokens, {R}-row verify passes)\n")
    print(f"{'comparison':38s} {'same token':>11s}")
    print(f"{'stock 8-row vs 1-row greedy':38s} {100 * agree_greedy['stock'] / n_pos:>10.2f}%")
    for v in variants:
        print(f"{v + ' vs stock 8-row':38s} {100 * agree[v] / n_pos:>10.2f}%")
    for v in variants:
        print(f"{v + ' vs 1-row greedy':38s} {100 * agree_greedy[v] / n_pos:>10.2f}%")
    print(f"\nstock top-1 minus top-2 logit gap: median {statistics.median(gaps_all):.3f} over all positions")
    for v in variants:
        d = gaps_dis[v]
        med = f"{statistics.median(d):.3f}" if d else "-"
        mx_ = f"{max(d):.3f}" if d else "-"
        print(f"  where {v} disagrees with stock: {len(d)} positions, gap median {med}, max {mx_};"
              f" max |logit diff| per row: median {statistics.median(maxdiff[v]):.3f}")


if __name__ == "__main__":
    main()
