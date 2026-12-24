# Copyright © 2026 Apple Inc.

import mlx.core as mx
from mlx_lm.models.quark.config import ModelArgs

__all__ = [
    "sanitize",
]


def _pack_modular_ffn(
    weights: dict[str, mx.array], args: ModelArgs
) -> dict[str, mx.array]:
    d_s = args.d_core_shared
    d_b = args.d_bench
    n_rooms = args.n_rooms
    n_benches = args.n_rooms * args.n_benches_per_room

    for l in range(args.n_core):
        prefix = f"core.{l}.ffn"
        if f"{prefix}.core_gate_up.weight" not in weights:
            continue

        core_gu = weights.pop(f"{prefix}.core_gate_up.weight")
        bench_gus = [
            weights.pop(f"{prefix}.bench_gate_up.{b}.weight") for b in range(n_benches)
        ]
        weights[f"{prefix}.gate_proj.weight"] = mx.concatenate(
            [core_gu[:d_s]] + [w[:d_b] for w in bench_gus], axis=0
        )
        weights[f"{prefix}.up_proj.weight"] = mx.concatenate(
            [core_gu[d_s:]] + [w[d_b:] for w in bench_gus], axis=0
        )

        core_dn = weights.pop(f"{prefix}.core_down.weight")
        bench_dns = [
            weights.pop(f"{prefix}.bench_down.{b}.weight") for b in range(n_benches)
        ]
        weights[f"{prefix}.down_proj.weight"] = mx.concatenate(
            [core_dn] + bench_dns, axis=1
        )

        weights[f"{prefix}.room_gate.weight"] = mx.stack(
            [weights.pop(f"{prefix}.room_gate_weights.{r}") for r in range(n_rooms)],
            axis=0,
        )
        weights[f"{prefix}.room_gate.bias"] = mx.concatenate(
            [weights.pop(f"{prefix}.room_gate_biases.{r}") for r in range(n_rooms)],
            axis=0,
        )
        weights[f"{prefix}.bench_gate.weight"] = mx.stack(
            [weights.pop(f"{prefix}.bench_gate_weights.{b}") for b in range(n_benches)],
            axis=0,
        )
        weights[f"{prefix}.bench_gate.bias"] = mx.concatenate(
            [weights.pop(f"{prefix}.bench_gate_biases.{b}") for b in range(n_benches)],
            axis=0,
        )

    return weights


def sanitize(model, weights: dict[str, mx.array]) -> dict[str, mx.array]:
    weights = {
        k: v
        for k, v in weights.items()
        if not k.startswith(("mtp_blocks.", "ponder_head."))
    }

    if model.args.tie_word_embeddings:
        weights.pop("lm_head.weight", None)

    if any(".ffn.core_gate_up." in k for k in weights):
        weights = _pack_modular_ffn(weights, model.args)

    for k, v in weights.items():
        if k == "loop_valves" or k.endswith(".layer_res_scale"):
            weights[k] = v.astype(mx.float32)

    return weights
