"""Side-by-side verify cost: stock MLX vs the distinct-expert kernel.

Reads two bench.json files written by bench_verify.py (one without and one
with --fused) and prints, per row count, the full verify pass, the MoE-only
time, and the same-vs-distinct expert test.

  python fused_moe/compare_bench.py runs/qwen/bench.json runs/qwen_fused/bench.json
"""

import json
import statistics
import sys


def by_rows(bench):
    out = {}
    for rec in bench["verify"]:
        out.setdefault(rec["rows"], []).append(rec)
    return {r: dict(verify=statistics.median(x["verify_ms_median"] for x in v),
                    moe=statistics.median(x["moe_ms_median"] for x in v),
                    uniq=statistics.mean(x["bytes_read_unique"] for x in v))
            for r, v in out.items()}


def main():
    a = json.load(open(sys.argv[1]))
    b = json.load(open(sys.argv[2]))
    A, B = by_rows(a), by_rows(b)
    print(f"{'rows':>4} | {'verify stock':>12} {'fused':>8} {'x1-row':>7} | {'MoE stock':>9} {'fused':>8} {'speedup':>8} "
          f"| {'fused MoE GB/s':>14}")
    for r in sorted(A):
        if r not in B:
            continue
        ra, rb = A[r], B[r]
        print(f"{r:>4} | {ra['verify']:>12.2f} {rb['verify']:>8.2f} {rb['verify'] / B[1]['verify']:>6.2f}x | "
              f"{ra['moe']:>9.2f} {rb['moe']:>8.2f} {ra['moe'] / rb['moe']:>7.2f}x | "
              f"{rb['uniq'] / (rb['moe'] / 1e3) / 1e9:>14.1f}")
    print(f"\n(stock verify cost at {max(A)} rows: {A[max(A)]['verify'] / A[1]['verify']:.2f}x one row)")
    print(f"\n{'rows':>4} | {'same: stock':>11} {'fused':>8} | {'distinct: stock':>15} {'fused':>8}")
    for xa, xb in zip(a["repeated_experts"], b["repeated_experts"]):
        print(f"{xa['rows']:>4} | {xa['same']['ms']:>11.3f} {xb['same']['ms']:>8.3f} | "
              f"{xa['distinct']['ms']:>15.3f} {xb['distinct']['ms']:>8.3f}")


if __name__ == "__main__":
    main()
