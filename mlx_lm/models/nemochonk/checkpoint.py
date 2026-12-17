# Copyright © 2026 Apple Inc.

from typing import Dict

import mlx.core as mx

__all__ = [
    "sanitize",
]


def _reorder_gdp_updates(w: mx.array, n_heads: int, n_householder: int) -> mx.array:
    in_dim = w.shape[1]
    return (
        w.reshape(n_heads, n_householder, -1, in_dim)
        .transpose(1, 0, 2, 3)
        .reshape(w.shape)
    )


def _sigmoid_f32(x: mx.array) -> mx.array:
    return mx.sigmoid(x.astype(mx.float32))


def sanitize(model, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
    filtered = {
        k: v
        for k, v in weights.items()
        if not k.startswith(
            (
                "vision_encoder.",
                "patch_merger.",
                "pre_mm_projector_norm.",
                "vision_language_adapter.",
                "mtp.",
                "mtp_",
            )
        )
        and not k.endswith(".qscale_weight")
    }

    if "model.embed_tokens.weight" in filtered:
        return filtered

    args = model.args
    n_heads_gdp = args.gdp_n_qk_heads
    n_hh = args.gdp_num_householder
    num_experts = args.moe_num_experts
    max_forget = args.max_forget

    raw_to_block = []
    pos = 0
    for blk in args.blocks:
        if len(blk) == 1:
            raw_to_block.append((pos, None))
            pos += 1
        elif blk[1] == "-":
            raw_to_block.append((pos, pos + 1))
            pos += 2
        else:
            raw_to_block.append((pos, pos))
            pos += 2

    out: Dict[str, mx.array] = {}
    if "tok_embeddings.weight" in filtered:
        out["model.embed_tokens.weight"] = filtered["tok_embeddings.weight"]
    if "wide_residual_readout.read_logit" in filtered:
        out["model.head_read_weight"] = _sigmoid_f32(
            filtered["wide_residual_readout.read_logit"]
        )
    if "norm.weight" in filtered:
        out["model.norm.weight"] = filtered["norm.weight"]
    if "output.weight" in filtered:
        out["lm_head.weight"] = filtered["output.weight"]

    def _map_wide_conn(src_pref: str, dst_pref: str):
        if f"{src_pref}.reader.read_logit" in filtered:
            out[f"{dst_pref}.read_weight"] = _sigmoid_f32(
                filtered[f"{src_pref}.reader.read_logit"]
            )
        if f"{src_pref}.writer.write_logit" in filtered:
            out[f"{dst_pref}.write_weight"] = 2.0 * _sigmoid_f32(
                filtered[f"{src_pref}.writer.write_logit"]
            )
        if f"{src_pref}.writer.discount.retention_logit" in filtered:
            ret = filtered[f"{src_pref}.writer.discount.retention_logit"]
            out[f"{dst_pref}.retain_weight"] = 1.0 - max_forget * _sigmoid_f32(-ret)

    for bid, (blk, (attn_raw, ffn_raw)) in enumerate(zip(args.blocks, raw_to_block)):
        ap = f"layers.{attn_raw}"
        bp = f"model.layers.{bid}"

        if f"{ap}.attention_norm.weight" in filtered:
            out[f"{bp}.input_layernorm.weight"] = filtered[f"{ap}.attention_norm.weight"]
        _map_wide_conn(f"{ap}.attention_connection", f"{bp}.attn_conn")

        if "M" in blk:
            sp = f"{ap}.attention"
            dp = f"{bp}.linear_attn"
            if f"{sp}.wq.weight" in filtered:
                out[f"{dp}.q_proj.weight"] = filtered[f"{sp}.wq.weight"]
                out[f"{dp}.k_proj.weight"] = _reorder_gdp_updates(
                    filtered[f"{sp}.wk.weight"], n_heads_gdp, n_hh
                )
                out[f"{dp}.v_proj.weight"] = _reorder_gdp_updates(
                    filtered[f"{sp}.wv.weight"], n_heads_gdp, n_hh
                )
                out[f"{dp}.beta_proj.weight"] = _reorder_gdp_updates(
                    filtered[f"{sp}.w_beta.weight"], n_heads_gdp, n_hh
                )
                out[f"{dp}.decay_proj.weight"] = filtered[f"{sp}.w_decay.weight"]
                out[f"{dp}.o_gate.weight"] = filtered[f"{sp}.wo_gate.weight"]
                out[f"{dp}.o_proj.weight"] = filtered[f"{sp}.wo.weight"]
                qc = filtered[f"{sp}.q_conv1d.weight"]
                kc = _reorder_gdp_updates(
                    filtered[f"{sp}.k_conv1d.weight"], n_heads_gdp, n_hh
                )
                vc = _reorder_gdp_updates(
                    filtered[f"{sp}.v_conv1d.weight"], n_heads_gdp, n_hh
                )
                out[f"{dp}.conv1d.weight"] = mx.concatenate([qc, kc, vc], axis=0)[
                    ..., None
                ]
                out[f"{dp}.A_log"] = filtered[f"{sp}.decay.A_log"].astype(mx.float32)
                out[f"{dp}.dt_bias"] = filtered[f"{sp}.decay.dt_bias"].astype(
                    mx.float32
                )
                out[f"{dp}.o_norm"] = filtered[f"{sp}.o_norm.weight"]
        else:
            sp = f"{ap}.attention"
            dp = f"{bp}.self_attn"
            for src_n, dst_n in (
                ("wq", "q_proj"),
                ("wk", "k_proj"),
                ("wv", "v_proj"),
                ("wo", "o_proj"),
            ):
                if f"{sp}.{src_n}.weight" in filtered:
                    out[f"{dp}.{dst_n}.weight"] = filtered[f"{sp}.{src_n}.weight"]
            for sub in (
                "q_input_norm.weight",
                "q_input_norm.bias",
                "k_norm.weight",
                "k_norm.bias",
                "wq_b.weight",
                "wk.weight",
                "weights_proj.weight",
            ):
                if f"{sp}.indexer.{sub}" in filtered:
                    out[f"{dp}.indexer.{sub}"] = filtered[f"{sp}.indexer.{sub}"]

        if ffn_raw is None:
            continue
        fp = f"layers.{ffn_raw}"
        if f"{fp}.ffn_norm.weight" in filtered:
            out[f"{bp}.post_attention_layernorm.weight"] = filtered[
                f"{fp}.ffn_norm.weight"
            ]
        _map_wide_conn(f"{fp}.ffn_connection", f"{bp}.ffn_conn")

        if "-" in blk:
            for p in ("w1", "w2"):
                if f"{fp}.ffn.ffn.{p}.weight" in filtered:
                    out[f"{bp}.mlp.{p}.weight"] = filtered[f"{fp}.ffn.ffn.{p}.weight"]
        elif "E" in blk:
            if f"{fp}.shortcut_moe_reader.read_logit" in filtered:
                out[f"{bp}.shortcut_read_weight"] = _sigmoid_f32(
                    filtered[f"{fp}.shortcut_moe_reader.read_logit"]
                )
            if f"{fp}.shortcut_moe_pre_norm.weight" in filtered:
                out[f"{bp}.shortcut_pre_norm.weight"] = filtered[
                    f"{fp}.shortcut_moe_pre_norm.weight"
                ]
            if f"{fp}.gate.weight" in filtered:
                out[f"{bp}.mlp.gate.weight"] = filtered[f"{fp}.gate.weight"]
            if f"{fp}.router_biases" in filtered:
                out[f"{bp}.mlp.router_biases"] = filtered[f"{fp}.router_biases"].astype(
                    mx.float32
                )
            for name in (
                "routed_expert_down_proj.weight",
                "routed_expert_up_proj.weight",
                "routed_expert_norm.weight",
            ):
                if f"{fp}.{name}" in filtered:
                    out[f"{bp}.mlp.{name}"] = filtered[f"{fp}.{name}"]
            for p in ("w1", "w2"):
                if f"{fp}.shared_experts.{p}.weight" in filtered:
                    out[f"{bp}.mlp.shared_experts.{p}.weight"] = filtered[
                        f"{fp}.shared_experts.{p}.weight"
                    ]
                if f"{fp}.experts.0.{p}.weight" in filtered:
                    w0 = filtered[f"{fp}.experts.0.{p}.weight"]
                    if (
                        w0.dtype == mx.uint8
                        and f"{fp}.experts.0.{p}.weight_scale" in filtered
                    ):
                        ws = [
                            filtered[f"{fp}.experts.{e}.{p}.weight"].view(mx.uint32)
                            for e in range(num_experts)
                        ]
                        ss = [
                            filtered[f"{fp}.experts.{e}.{p}.weight_scale"]
                            for e in range(num_experts)
                        ]
                        out[f"{bp}.mlp.switch_mlp.{p}.weight"] = mx.stack(ws, axis=0)
                        out[f"{bp}.mlp.switch_mlp.{p}.scales"] = mx.stack(ss, axis=0)
                    else:
                        ws = [
                            filtered[f"{fp}.experts.{e}.{p}.weight"]
                            for e in range(num_experts)
                        ]
                        out[f"{bp}.mlp.switch_mlp.{p}.weight"] = mx.stack(ws, axis=0)

    return out
