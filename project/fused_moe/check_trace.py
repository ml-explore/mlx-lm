"""Run the Metal kernel on a recorded trace (real weights, inputs and routing).

Same checks as the CUDA replay: strict against y32 (MLX's float32 recompute),
informational against y (what MLX actually produced in bf16).

  python fused_moe/check_trace.py runs/granite/trace
  python fused_moe/check_trace.py runs/qwen/trace
"""

import os
import sys
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import fused  # noqa: E402


def read_meta(root):
    meta = {}
    with open(os.path.join(root, "meta.txt")) as f:
        for line in f:
            if line.strip():
                k, _, v = line.strip().partition(" ")
                meta[k] = v
    return meta


def kv(s):
    return {a: int(b) for a, b in (t.split(":") for t in s.split())}


def load_proj(root, layer, name, bits, group):
    base = os.path.join(root, "weights", f"L{layer}_{name}")
    w = mx.array(np.load(base + "_q.npy"))
    s = mx.array(np.load(base + "_s.npy"))
    b = mx.array(np.load(base + "_b.npy"))
    return SimpleNamespace(weight=w, scales=s, biases=b, bits=bits, group_size=group,
                           output_dims=w.shape[1], num_experts=w.shape[0],
                           input_dims=s.shape[2] * group)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "runs/granite/trace"
    meta = read_meta(root)
    pb = kv(meta["proj_bits"]) if "proj_bits" in meta else {n: int(meta["bits"]) for n in ("gate", "up", "down")}
    pg = kv(meta["proj_group"]) if "proj_group" in meta else {n: int(meta["group_size"]) for n in ("gate", "up", "down")}
    layers = [int(l) for l in meta["layers"].split()]
    rounds = [tuple(int(v) for v in t.split(":")) for t in meta["rounds"].split()]
    print(f"{root}: {meta['num_experts']} experts, top-{meta['top_k']}, hidden {meta['hidden']}, "
          f"intermediate {meta['intermediate']}, bits gate/up/down {pb['gate']}/{pb['up']}/{pb['down']}")
    print(f"\n{'layer':>5} {'var':>3} {'round':>5} {'rows':>4} {'distinct':>8}  {'strict rel':>10}  {'vs-mlx rel':>10} {'cos':>9}")
    n = fails = 0
    for l in layers:
        mod = SimpleNamespace(**{f"{p}_proj": load_proj(root, l, p, pb[p], pg[p]) for p in ("gate", "up", "down")})
        for r, rows in rounds:
            base = os.path.join(root, "rounds", f"R{r}_L{l}")
            if not os.path.exists(base + "_x.npy"):
                continue
            x = mx.array(np.load(base + "_x.npy"))
            idx = mx.array(np.load(base + "_idx.npy"))
            y = np.load(base + "_y.npy")
            y32 = np.load(base + "_y32.npy")
            for v in ["v0"] + (["v1"] if fused.v1_ok(mod, rows) else []) + (["v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10"] if fused.v2_ok(mod, rows) else []):
                got = np.array(fused.distinct_switch_glu(mod, x, idx, out_dtype=mx.float32, variant=v))
                srel = float(np.abs(got - y32).max() / np.abs(y32).max())
                vrel = float(np.abs(got - y).max() / np.abs(y).max())
                cos = float((got.ravel() @ y.ravel()) / (np.linalg.norm(got) * np.linalg.norm(y)))
                ok = srel <= 1e-4
                n += 1
                fails += not ok
                print(f"{l:>5} {v:>3} {r:>5} {rows:>4} {len(np.unique(np.array(idx))):>8}  {srel:>10.2e}  "
                      f"{vrel:>10.2e} {cos:>9.6f}  {'ok' if ok else 'FAIL'}")
    print(f"\n{n - fails}/{n} checks pass strict (rel err <= 1e-4 vs MLX float32 recompute)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
