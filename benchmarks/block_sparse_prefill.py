# Copyright © 2026 MLX-LM Contributors

"""Profile the block-sparse attention stage of prefill on synthetic Q/K/V."""

import argparse
import itertools
import json
import math
import os
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_lm.kernels.block_sparse_attention import (
    block_sparse_attention,
    build_block_mask,
    dense_attention_reference,
    supports_block_sparse,
)
from mlx_lm.kernels.sparse_attention import default_variant, indexed_attention


def _run(fn):
    start = time.perf_counter_ns()
    out = fn()
    if out is None:
        raise ValueError("backend does not support these inputs")
    mx.eval(out)
    mx.synchronize()
    return (time.perf_counter_ns() - start) / 1e6


def _summary(samples):
    return {
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "p90_ms": float(np.percentile(samples, 90)),
        "samples_ms": samples,
    }


def _measure(fn, warmup, repeats):
    first = _run(fn)
    for _ in range(warmup):
        _run(fn)
    active = mx.get_active_memory()
    mx.reset_peak_memory()
    samples = [_run(fn) for _ in range(repeats)]
    stats = _summary(samples)
    return {
        **stats,
        "first_call_ms": first,
        "first_call_overhead_ms": max(0, first - stats["median_ms"]),
        "peak_extra_bytes": max(0, mx.get_peak_memory() - active),
    }


def _measure_builder(fn, repeats):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return _summary(samples)


def _layout(qt, kt, bq, bk, density, pattern, seed):
    rows, cols = math.ceil(qt / bq), math.ceil(kt / bk)
    if pattern in ("full", "causal", "window", "document"):
        return None
    rng = np.random.default_rng(seed)
    count = round(density * cols)
    layout = np.zeros((rows, cols), dtype=bool)
    for row in range(rows):
        if pattern == "clustered":
            center = min((kt - qt + row * bq) // bk, cols - 1)
            start = min(max(center - count // 2, 0), cols - count)
            layout[row, start : start + count] = True
        else:
            layout[row, rng.choice(cols, count, replace=False)] = True
    return layout


def _indexed_rows(boolean, max_elements):
    keep = np.asarray(boolean)[0, 0]
    width = int(keep.sum(axis=1).max())
    if not width or keep.shape[0] * width > max_elements:
        return None
    indices = np.full((keep.shape[0], width), -1, np.int32)
    for i, row in enumerate(keep):
        keys = np.flatnonzero(row)
        indices[i, : keys.size] = keys
    return mx.array(indices)


def _baseline_calls(args, q, k, v, mask, scale, pattern):
    equal_widths = q.shape[-1] == v.shape[-1]
    if equal_widths:
        causal = pattern in ("causal", "window")
        window = args.window_size if pattern == "window" else -1
        equivalent = pattern in ("full", "causal", "window")
        live = None
        if causal and q.shape[2] > k.shape[2]:
            live = (mx.arange(q.shape[2]) >= q.shape[2] - k.shape[2])[:, None]

        def native():
            out = mx.fast.scaled_dot_product_attention(
                q,
                k,
                v,
                scale=scale,
                mask="causal" if causal else None,
                window_size=window,
            )
            return out if live is None else mx.where(live, out, 0)

        yield "sdpa_native", equivalent, 0, native

    if not args.boolean and not args.indexed:
        return
    start = time.perf_counter_ns()
    try:
        boolean = mask.dense(1, 1, max_elements=args.max_mask_elements)
    except ValueError as error:
        yield "mask_expansion", True, 0, str(error)
        return
    live_rows = mx.any(boolean, axis=-1, keepdims=True)
    all_live = mx.all(live_rows).item()
    mask_ms = (time.perf_counter_ns() - start) / 1e6
    if args.boolean and equal_widths:

        def boolean_sdpa():
            out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=scale, mask=boolean
            )
            # The reference and the sparse kernel return zero for an empty row.
            return out if all_live else mx.where(live_rows, out, 0)

        yield "sdpa_boolean", True, mask_ms, boolean_sdpa

    if args.indexed and equal_widths:
        start = time.perf_counter_ns()
        indices = _indexed_rows(boolean, args.max_index_elements)
        index_ms = (time.perf_counter_ns() - start) / 1e6
        if indices is None:
            yield "indexed_attention", True, mask_ms + index_ms, "empty or exceeds the index element limit"
        else:
            yield "indexed_attention", True, mask_ms + index_ms, lambda: indexed_attention(
                q[0], k[0], v[0], indices, scale
            )


def _capture(path, fn):
    mx.synchronize()
    mx.metal.start_capture(str(path))
    try:
        _run(fn)
    finally:
        mx.metal.stop_capture()


def _case(args, qt, kt, bq, bk, pattern, density):
    layout = _layout(qt, kt, bq, bk, density, pattern, args.seed)
    q_docs = k_docs = None
    if pattern == "document":
        q_docs = (np.arange(qt) + kt - qt) // args.document_size
        k_docs = np.arange(kt) // args.document_size

    def make_mask():
        return build_block_mask(
            qt,
            kt,
            block_q=bq,
            block_kv=bk,
            tile_mask=layout,
            causal=pattern in ("causal", "window", "document"),
            window_size=args.window_size if pattern == "window" else None,
            q_documents=q_docs,
            kv_documents=k_docs,
        )

    dtype = getattr(mx, args.dtype)
    mx.random.seed(args.seed)
    q = mx.random.normal((1, args.heads, qt, args.head_dim)).astype(dtype)
    k = mx.random.normal((1, args.kv_heads, kt, args.head_dim)).astype(dtype)
    v = mx.random.normal((1, args.kv_heads, kt, args.value_dim)).astype(dtype)
    mx.eval(q, k, v)
    mx.synchronize()
    scale = args.head_dim**-0.5
    start = time.perf_counter_ns()
    mask = make_mask()
    stats = {
        "pattern": pattern,
        "requested_density": density,
        "q_tokens": qt,
        "kv_tokens": kt,
        "block_q": bq,
        "block_kv": bk,
        "mask_build_first_ms": (time.perf_counter_ns() - start) / 1e6,
        "mask_bytes": sum(
            array.nbytes
            for array in (
                mask.row_offsets,
                mask.kv_tiles,
                mask.tile_kind,
                mask.partial_bits,
                mask.q_lengths,
                mask.kv_lengths,
            )
        ),
        "visited_tiles": int(mask.kv_tiles.size) * args.heads,
        "partial_tiles": int(mask.tile_kind.sum()) * args.heads,
        "dense_tiles": mask.q_tile_count * mask.kv_tile_count * args.heads,
    }
    variant = default_variant() if args.backend == "auto" else args.backend
    metal = supports_block_sparse(q, k, v, mask, variant=variant)
    dispatch = variant if metal else "reference"
    stats["dispatch"] = "empty" if metal and not mask.kv_tiles.size else dispatch
    stats["actual_tile_density"] = stats["visited_tiles"] / stats["dense_tiles"]

    def sparse(block_mask):
        return block_sparse_attention(
            q, k, v, block_mask, scale=scale, backend=args.backend
        )

    def cached_mask():
        return sparse(mask)

    def rebuilt_mask():
        return sparse(make_mask())

    stats["cached_mask"] = _measure(cached_mask, args.warmup, args.repeats)
    stats["rebuild_and_dispatch"] = _measure(rebuilt_mask, args.warmup, args.repeats)

    stats["mask_builder"] = _measure_builder(make_mask, args.repeats)

    reference = None
    if args.check:
        try:
            reference = dense_attention_reference(q, k, v, mask, scale=scale)
            mx.eval(reference)
        except ValueError as error:
            stats["reference"] = str(error)
        else:
            stats["reference_max_abs_error"] = mx.max(
                mx.abs(cached_mask().astype(mx.float32) - reference.astype(mx.float32))
            ).item()

    stats["baselines"] = {}
    for name, equivalent, prepare_ms, fn in _baseline_calls(
        args, q, k, v, mask, scale, pattern
    ):
        if isinstance(fn, str):
            stats["baselines"][name] = {"skipped": fn}
            continue
        try:
            timing = _measure(fn, args.warmup, args.repeats)
        except ValueError as error:
            stats["baselines"][name] = {"skipped": str(error)}
            continue
        timing["same_mask"] = equivalent
        timing["prepare_ms"] = prepare_ms
        if equivalent:
            timing["speedup_cached_mask"] = (
                timing["median_ms"] / stats["cached_mask"]["median_ms"]
            )
            timing["speedup_rebuild"] = (
                timing["median_ms"] / stats["rebuild_and_dispatch"]["median_ms"]
            )
            if reference is not None:
                out = fn().reshape(reference.shape).astype(mx.float32)
                timing["reference_max_abs_error"] = mx.max(
                    mx.abs(out - reference.astype(mx.float32))
                ).item()
        stats["baselines"][name] = timing
    if args.capture:
        _capture(args.capture, cached_mask)
        stats["capture"] = str(args.capture)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q-tokens", type=int, nargs="+", default=[1024])
    parser.add_argument("--kv-tokens", type=int, help="Defaults to each query length")
    parser.add_argument("--block-q", type=int, nargs="+", default=[32])
    parser.add_argument("--block-kv", type=int, nargs="+", default=[64])
    parser.add_argument("--density", type=float, nargs="+", default=[0.1])
    parser.add_argument(
        "--pattern",
        nargs="+",
        choices=["full", "causal", "window", "document", "clustered", "irregular"],
        default=["clustered", "irregular"],
    )
    parser.add_argument("--window-size", type=int, default=512)
    parser.add_argument("--document-size", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--value-dim", type=int, help="Defaults to head width")
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="bfloat16")
    parser.add_argument(
        "--backend",
        choices=["auto", "simdgroup_matrix", "tensor_ops", "reference"],
        default="auto",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--boolean", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--indexed", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--max-mask-elements", type=int, default=67_108_864)
    parser.add_argument("--max-index-elements", type=int, default=8_388_608)
    parser.add_argument(
        "--capture", type=Path, help="Capture one warmed case to a .gputrace path"
    )
    args = parser.parse_args()
    args.value_dim = args.head_dim if args.value_dim is None else args.value_dim
    sizes = [
        args.heads,
        args.kv_heads,
        args.head_dim,
        args.value_dim,
        args.repeats,
        args.window_size,
        args.document_size,
        *args.q_tokens,
        *args.block_q,
        *args.block_kv,
    ]
    if args.kv_tokens is not None:
        sizes.append(args.kv_tokens)
    if min(sizes) <= 0 or args.warmup < 0 or args.heads % args.kv_heads:
        parser.error(
            "sizes and repeats must be positive, and heads must be divisible by kv-heads"
        )
    if any(not 0 <= d <= 1 for d in args.density):
        parser.error("density must be in [0, 1]")
    cases = itertools.product(args.q_tokens, args.block_q, args.block_kv, args.pattern)
    cases = [
        (qt, args.kv_tokens or qt, bq, bk, pattern, density)
        for qt, bq, bk, pattern in cases
        for density in (
            args.density if pattern in ("irregular", "clustered") else [None]
        )
    ]
    if args.capture:
        if (
            len(cases) != 1
            or args.capture.suffix != ".gputrace"
            or args.capture.exists()
        ):
            parser.error("capture requires one case and a new .gputrace path")
        if not mx.metal.is_available() or os.environ.get("MTL_CAPTURE_ENABLED") != "1":
            parser.error("capture requires Metal and MTL_CAPTURE_ENABLED=1")
        args.capture = args.capture.resolve()

    print(
        json.dumps(
            {
                "device": mx.device_info(),
                "mlx_version": mx.__version__,
                "backend": args.backend,
                "dtype": args.dtype,
                "heads": args.heads,
                "kv_heads": args.kv_heads,
                "head_dim": args.head_dim,
                "value_dim": args.value_dim,
                "seed": args.seed,
                "warmup": args.warmup,
                "repeats": args.repeats,
            }
        ),
        flush=True,
    )
    for case in cases:
        print(json.dumps(_case(args, *case)), flush=True)


if __name__ == "__main__":
    main()
