"""Correctness of the Metal distinct-expert kernel (needs an Apple GPU).

For each case it compares the kernel's output with
  strict:  MLX's float32 recompute of SwitchGLU (same weights, float32 math);
           must match to rel err <= 1e-4 (only summation order differs)
  vs-mlx:  the stock bf16 SwitchGLU output; informational, expected within
           ~2% / cosine >= 0.9999 because MLX rounds to bf16 in between.

Shapes include the real Granite (1536/512/40 experts, 8-bit down) and Qwen
(2048/768/128 experts) expert sizes with random weights.

  python fused_moe/test_fused.py
"""

import os
import sys

import mlx.core as mx
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import fused  # noqa: E402
from test_logic import make_module, routing  # noqa: E402
from trace_format import fp32_expert_output  # noqa: E402


def compare(got, ref):
    got = np.array(got.astype(mx.float32)).ravel()
    ref = np.array(ref.astype(mx.float32)).ravel()
    rel = float(np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-30))
    cos = float(got @ ref / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-30))
    return rel, cos


# half-precision variants (v11: half inputs, float accumulate; v11h: all half).
# Tolerance: casting the result to bf16 alone costs ~2e-3, so 5e-3 is "as accurate as the model's own output".
HALF = [v for v in ("v11", "v11h", "v12") if v in __import__("os").environ.get("HALF_VARIANTS", "v11").split(",")]
HALF_TOL = 5e-3
ONLY_HALF = False


def main():
    if not mx.metal.is_available():
        sys.exit("Metal is not available: run this on the Mac (Apple GPU).")
    rng = np.random.default_rng(0)
    global HALF
    if "--only-half" in sys.argv:
        global ONLY_HALF
        ONLY_HALF = True
    configs = [
        ("small", 256, 128, 16, 4),
        ("granite-shaped", 1536, 512, 40, 8),
        ("qwen-shaped", 2048, 768, 128, 4),
    ]
    fails = 0
    n = 0
    print(f"{'config':15s} {'var':3s} {'rows':>4} {'routing':8s} {'distinct':>8}  {'strict rel':>10}  {'vs-mlx rel':>10} {'cos':>9}")
    for name, H, I, E, db in configs:
        mod = make_module(H, I, E, db, seed=H + E)
        for R in (1, 2, 4, 8, 16, 32):
            for kind in ("random", "same", "distinct"):
                K = 8
                idx = routing(R, K, E, kind, rng)
                x = mx.random.normal((1, R, H)).astype(mx.bfloat16)
                xi = mx.array(idx.astype(np.uint32)).reshape(1, R, K)
                assert fused.why_not_eligible(mod, x, xi) is None
                ref32 = fp32_expert_output(mod, x, xi)
                stock = mod(x, xi)
                variants = ["v0"] + (["v1"] if fused.v1_ok(mod, R) else []) + (["v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10"] + HALF if fused.v2_ok(mod, R) else [])
                if ONLY_HALF:
                    variants = [v for v in variants if v in fused._HALF_VARIANTS]
                for v in variants:
                    # compare the float32 result: casting to bf16 alone costs ~2e-3
                    got = fused.distinct_switch_glu(mod, x, xi, out_dtype=mx.float32, variant=v)
                    mx.eval(got, ref32, stock)
                    assert got.shape == stock.shape, (got.shape, stock.shape)
                    srel, _ = compare(got, ref32)
                    vrel, vcos = compare(got, stock)
                    ok = srel <= (HALF_TOL if v in fused._HALF_VARIANTS else 1e-4)
                    fails += not ok
                    n += 1
                    print(f"{name:15s} {v:4s} {R:>4} {kind:8s} {len(np.unique(idx)):>8}  {srel:>10.2e}  "
                          f"{vrel:>10.2e} {vcos:>9.6f}  {'ok' if ok else 'FAIL'}")
    print(f"\n{n - fails}/{n} cases pass (rel err vs MLX float32 <= 1e-4; half variants {HALF} <= {HALF_TOL:g})")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
