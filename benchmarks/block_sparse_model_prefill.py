# Copyright © 2026 MLX-LM Contributors

"""Profile full prompt prefill with a local Llama or Qwen3 checkpoint."""

import argparse
import importlib
import json
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from benchmarks.block_sparse_prefill import _measure, _measure_builder
from mlx_lm.kernels.block_sparse_attention import (
    block_sparse_attention,
    build_block_mask,
)
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model


def _logit_error(actual, expected):
    actual, expected = actual.astype(mx.float32), expected.astype(mx.float32)
    error = actual - expected
    return {
        "max_abs": mx.max(mx.abs(error)).item(),
        "relative_l2": (
            mx.linalg.norm(error) / mx.maximum(mx.linalg.norm(expected), 1e-12)
        ).item(),
        "same_next_token": mx.argmax(actual).item() == mx.argmax(expected).item(),
    }


def _case(model, layers, tokens, args, pattern):
    length = tokens.shape[1]
    docs = np.arange(length) // args.document_size if pattern == "document" else None

    def make_mask():
        return build_block_mask(
            length,
            length,
            block_q=args.block_q,
            block_kv=args.block_kv,
            causal=True,
            q_documents=docs,
            kv_documents=docs,
        )

    def sparse_attention(layout):
        def attention(q, k, v, cache, scale, mask):
            return block_sparse_attention(
                q, k, v, layout, scale=scale, backend=args.backend
            )

        return attention

    def make_boolean():
        pos = mx.arange(length)
        keep = pos[:, None] >= pos[None, :]
        if docs is not None:
            doc = pos // args.document_size
            keep = keep & (doc[:, None] == doc[None, :])
        return keep

    def boolean_attention(keep):
        def attention(q, k, v, cache, scale, mask):
            return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=keep)

        return attention

    def prefill():
        cache = make_prompt_cache(model)
        hidden = model.model(tokens, cache=cache)[:, -1:]
        if model.args.tie_word_embeddings:
            logits = model.model.embed_tokens.as_linear(hidden)
        else:
            logits = model.lm_head(hidden)
        return logits, [entry.state for entry in cache]

    def rebuilt(layout_fn, attention_fn):
        with patch.object(
            layers, "scaled_dot_product_attention", attention_fn(layout_fn())
        ):
            return prefill()

    layout = make_mask()
    keep = make_boolean()
    mx.eval(keep)
    measure = lambda fn: _measure(fn, args.warmup, args.repeats)
    if pattern == "causal":
        native = measure(prefill)
    else:
        native = None
    with patch.object(layers, "scaled_dot_product_attention", boolean_attention(keep)):
        boolean = measure(prefill)
        expected, _ = prefill()
        mx.eval(expected)
    boolean_rebuild = measure(lambda: rebuilt(make_boolean, boolean_attention))
    with patch.object(layers, "scaled_dot_product_attention", sparse_attention(layout)):
        sparse = measure(prefill)
        actual, _ = prefill()
        mx.eval(actual)
    sparse_rebuild = measure(lambda: rebuilt(make_mask, sparse_attention))
    return {
        "tokens": length,
        "pattern": pattern,
        "tile_density": layout.kv_tiles.size
        / (layout.q_tile_count * layout.kv_tile_count),
        "mask_builder": _measure_builder(make_mask, args.repeats),
        "sparse_cached_mask": sparse,
        "sparse_rebuild": sparse_rebuild,
        "boolean_cached_mask": boolean,
        "boolean_rebuild": boolean_rebuild,
        "native_causal": native,
        "logit_error_vs_boolean": _logit_error(actual, expected),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, type=Path, help="Local checkpoint directory"
    )
    parser.add_argument("--q-tokens", type=int, nargs="+", default=[1024, 4096])
    parser.add_argument(
        "--pattern",
        choices=["causal", "document"],
        nargs="+",
        default=["causal", "document"],
    )
    parser.add_argument("--document-size", type=int, default=256)
    parser.add_argument("--block-q", type=int, default=32)
    parser.add_argument("--block-kv", type=int, default=64)
    parser.add_argument(
        "--backend",
        choices=["simdgroup_matrix", "tensor_ops"],
        default="simdgroup_matrix",
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-mask-elements", type=int, default=67_108_864)
    args = parser.parse_args()
    if not (args.model / "config.json").is_file():
        parser.error("--model must point to a local model directory")
    if (
        min(
            *args.q_tokens,
            args.document_size,
            args.block_q,
            args.block_kv,
            args.repeats,
        )
        <= 0
        or args.warmup < 0
    ):
        parser.error(
            "sizes and repeats must be positive and warmup must be nonnegative"
        )

    if max(args.q_tokens) ** 2 > args.max_mask_elements:
        parser.error("boolean mask exceeds --max-mask-elements")
    config = json.loads((args.model / "config.json").read_text())
    kind = config["model_type"]
    if (
        kind not in ("llama", "qwen3")
        or config.get("sliding_window")
        or config.get("use_sliding_window")
    ):
        parser.error(
            "this probe supports Llama and Qwen3 checkpoints with full attention"
        )
    model, config = load_model(args.model)
    layers = importlib.import_module(f"mlx_lm.models.{kind}.layers")
    print(
        json.dumps(
            {
                "model": str(args.model),
                "model_type": kind,
                "device": mx.device_info(),
                "mlx_version": mx.__version__,
                "layers": len(model.layers),
                "block_q": args.block_q,
                "block_kv": args.block_kv,
                "backend": args.backend,
                "document_size": args.document_size,
                "seed": args.seed,
                "warmup": args.warmup,
                "repeats": args.repeats,
            }
        ),
        flush=True,
    )
    rng = np.random.default_rng(args.seed)
    ids = rng.integers(
        config["vocab_size"], size=(1, max(args.q_tokens)), dtype=np.int32
    )
    for length in args.q_tokens:
        tokens = mx.array(ids[:, :length])
        for pattern in args.pattern:
            print(
                json.dumps(
                    _case(model, layers, tokens, args, pattern), allow_nan=False
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
