import argparse
import os
import statistics
import sys
import time

import mlx.core as mx
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import common
import fused_moe.fused as fused


def timed(fn, reps):
    for _ in range(3):
        mx.eval(fn())
    times = []
    for _ in range(reps):
        mx.synchronize()
        t0 = time.perf_counter()
        mx.eval(fn())
        mx.synchronize()
        times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1e3


def expert_bytes(lin):
    return lin.weight[0].nbytes + lin.scales[0].nbytes + lin.biases[0].nbytes


def record_layers(model, cache, rows_all, rows):
    calls = []
    stock_call = common._ORIG_SWITCHGLU_CALL

    def record(self, x, indices):
        calls.append((self, x, indices))
        return stock_call(self, x, indices)

    common._ORIG_SWITCHGLU_CALL = record
    mx.eval(model(rows_all[:rows][None], cache=cache))
    common.trim(cache, rows)
    common._ORIG_SWITCHGLU_CALL = stock_call

    tensors = []
    for _, x, indices in calls:
        tensors.append(x)
        tensors.append(indices)
    mx.eval(tensors)
    return calls, stock_call


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--reps", type=int, default=30)
    args = ap.parse_args()

    from mlx_lm import load

    fused.uninstall()
    model, tok = load(args.target)
    ids = common.encode_prompt(tok, common.PROMPTS[0])
    cache = common.new_cache(model)
    y = common.prefill(model, cache, ids)
    continuation = tok.encode(" The quick brown fox jumps over the lazy dog again and again")[:7]
    rows_all = mx.concatenate([y, mx.array(continuation, mx.uint32)])

    calls, stock_call = record_layers(model, cache, rows_all, args.rows)

    preps = []
    for m, x, i in calls:
        preps.append(fused.prep(m, x, i, "v11"))
    mx.eval(preps)

    hgs = []
    for (m, x, i), (tbl, xa) in zip(calls, preps):
        hgs.append(fused.gate_up(m, x, i, tbl, xa, "v11", fused.HOT_NSG))
    mx.eval(hgs)

    def run_stock():
        return [stock_call(m, x, i) for m, x, i in calls]

    def run_v11():
        return [fused.fused_moe(m, x, i, "v11", x.dtype) for m, x, i in calls]

    def run_prep():
        return [fused.prep(m, x, i, "v11") for m, x, i in calls]

    def run_gate_up():
        out = []
        for (m, x, i), (tbl, xa) in zip(calls, preps):
            out.append(fused.gate_up(m, x, i, tbl, xa, "v11", fused.HOT_NSG))
        return out

    def run_down():
        out = []
        for (m, x, i), (tbl, _), hg in zip(calls, preps, hgs):
            out.append(fused.down(m, x, i, tbl, hg, "v11", fused.HOT_NSG, x.dtype))
        return out

    t_stock = timed(run_stock, args.reps)
    t_v11 = timed(run_v11, args.reps)
    t_prep = timed(run_prep, args.reps)
    t_gate_up = timed(run_gate_up, args.reps)
    t_down = timed(run_down, args.reps)

    bytes_gate_up = 0
    bytes_down = 0
    distinct = []
    for m, _, i in calls:
        n = len(np.unique(np.array(i)))
        distinct.append(n)
        bytes_gate_up += n * (expert_bytes(m.gate_proj) + expert_bytes(m.up_proj))
        bytes_down += n * expert_bytes(m.down_proj)
    bytes_all = bytes_gate_up + bytes_down

    print()
    print(f"{args.target}: {len(calls)} MoE layers, {args.rows} rows, "
          f"{statistics.mean(distinct):.1f} distinct experts per layer, "
          f"{args.reps} reps, medians")
    print()
    print(f"{'stage':<26}{'ms (all layers)':>16}{'share of v11':>14}{'GB/s':>8}")

    rows = [
        ("stock MLX (whole layer)", t_stock, bytes_all),
        ("v11 (whole layer)", t_v11, bytes_all),
        ("  prep", t_prep, 0),
        ("  gate/up", t_gate_up, bytes_gate_up),
        ("  down", t_down, bytes_down),
        ("  sum of stages", t_prep + t_gate_up + t_down, 0),
    ]
    for name, t, b in rows:
        share = f"{100 * t / t_v11:.0f}%"
        if name.startswith("stock"):
            share = ""
        bandwidth = ""
        if b > 0:
            bandwidth = f"{b / t / 1e6:.0f}"
        print(f"{name:<26}{t:>16.3f}{share:>14}{bandwidth:>8}")


if __name__ == "__main__":
    main()
