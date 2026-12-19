# Copyright © 2026 Apple Inc.
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from mlx_lm.models.bienenelfe1 import Model, ModelArgs


def tiny_args():
    return ModelArgs(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-6,
        rope_theta=2000.0,
        max_position_embeddings=128,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=24,
        shared_expert_intermediate_size=24,
        norm_topk_prob=False,
        sliding_window=7,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
    )


def test_forward_prefill_decode_consistency():
    mx.random.seed(0)
    model = Model(tiny_args())
    x = mx.random.randint(0, 64, (1, 10))
    logits = model(x)
    assert logits.shape == (1, 10, 64)
    cache = model.make_cache()
    prefill = model(x, cache)
    # Prefill mit Cache muss ohne-Cache-Prefill reproduzieren
    np.testing.assert_allclose(
        np.asarray(prefill), np.asarray(logits), rtol=1e-5, atol=1e-5
    )
    nxt = prefill[:, -1:].argmax(-1)
    decode = model(nxt, cache)
    assert decode.shape == (1, 1, 64)
    # Korrekte Identität: inkrementeller Decode-Schritt (Position 10, Kontext
    # x+nxt) muss dem Ohne-Cache-Recompute über [x, nxt] an der letzten
    # Position entsprechen. (Nicht prefill[:,-1]: das sagt Token 10 voraus,
    # decode sagt Token 11 voraus.)
    full = model(mx.concatenate([x, nxt], axis=1))
    diff = mx.abs(decode[:, 0] - full[:, -1]).max().item()
    assert diff < 0.02 * mx.abs(full).max().item()


def test_rope_only_on_sliding_layers():
    model = Model(tiny_args())
    for i, layer in enumerate(model.layers):
        expect_rope = tiny_args().layer_types[i] == "sliding_attention"
        assert (layer.self_attn.rope is not None) == expect_rope


def test_make_cache_types():
    from mlx_lm.models.cache import KVCache, RotatingKVCache

    model = Model(tiny_args())
    caches = model.make_cache()
    assert len(caches) == 4
    assert isinstance(caches[0], RotatingKVCache)
    assert caches[0].max_size == 7
    assert isinstance(caches[3], KVCache)


def test_long_prefill_beyond_window():
    # L=20 > window=7: RotatingKVCache trimt, Ausgabe bleibt endlich & deterministisch
    mx.random.seed(1)
    model = Model(tiny_args())
    x = mx.random.randint(0, 64, (1, 20))
    out1 = model(x)
    cache = model.make_cache()
    out2 = model(x, cache)
    assert mx.isfinite(out2[:, -1]).all()
    diff = mx.abs(out1[:, -1] - out2[:, -1]).max().item()
    assert diff < 0.02 * mx.abs(out1).max().item()


def test_sanitize_covers_real_checkpoint_keys():
    idx = json.load(open(Path(__file__).resolve().parents[2] / "ref" / "index.json"))
    real_keys = list(idx["weight_map"].keys())
    real_set = set(real_keys)
    # V=128, H=64, D=64, NH=2, NKV=1, INTER=SHARED=64 – alles % 64 == 0.
    # E=384 muss zur echten Key-Anzahl pro Layer passen (sonst stapelt sanitize nur 8 von 384).
    H, D, NH, NKV, INTER, SHARED, E, V = 64, 64, 2, 1, 64, 64, 384, 128

    def shape_of(k):
        if k == "lm_head.weight":
            return (V, H)
        if k == "model.embed_tokens.weight":
            return (V, H)
        if (
            k.endswith(
                (
                    "input_layernorm.weight",
                    "post_attention_layernorm.weight",
                    "post_attn_norm.weight",
                    "post_ffn_norm.weight",
                )
            )
            or k == "model.norm.weight"
        ):
            return (H,)
        if k.endswith("q_proj.weight"):
            return (NH * D, H)
        if k.endswith(("k_proj.weight", "v_proj.weight")):
            return (NKV * D, H)
        if k.endswith("o_proj.weight"):
            return (NH * D, H)
        if k.endswith(("q_norm.weight", "k_norm.weight")):
            return (D,)
        if k.endswith("mlp.gate.weight"):
            return (E, H)
        if k.endswith("expert_bias"):
            return (E,)
        inter = INTER if ".experts." in k else SHARED
        if k.endswith(("gate_proj.weight", "up_proj.weight")):
            return (inter, H)
        if k.endswith("down_proj.weight"):
            return (H, inter)
        raise ValueError(f"unmapped key: {k}")

    weights = {}
    for k in real_keys:
        if k.endswith("weight_scale_inv"):
            base_shape = shape_of(k[: -len("weight_scale_inv")] + "weight")
            weights[k] = mx.ones(tuple(s // 64 for s in base_shape))
        elif k + "_scale_inv" in real_set:
            # MLX 0.33 repräsentiert fp8-e4m3 als uint8-Rohbytes (mx.to_fp8/from_fp8)
            weights[k] = mx.to_fp8(mx.random.normal(shape_of(k)))
        elif k.endswith("expert_bias") or k.endswith("mlp.gate.weight"):
            weights[k] = mx.random.normal(shape_of(k)).astype(mx.float32)
        else:
            weights[k] = mx.random.normal(shape_of(k)).astype(mx.bfloat16)
    model = Model(
        ModelArgs(
            vocab_size=V,
            hidden_size=H,
            num_hidden_layers=50,
            num_attention_heads=NH,
            num_key_value_heads=NKV,
            head_dim=D,
            rms_norm_eps=1e-6,
            rope_theta=2000.0,
            max_position_embeddings=262144,
            num_experts=E,
            num_experts_per_tok=2,
            moe_intermediate_size=INTER,
            shared_expert_intermediate_size=SHARED,
            norm_topk_prob=False,
            sliding_window=513,
            layer_types=[
                "full_attention" if i % 5 == 4 else "sliding_attention"
                for i in range(50)
            ],
            quantization_config={"weight_block_size": [64, 64]},
        )
    )
    sanitized = model.sanitize(dict(weights))
    param_keys = {k for k, _ in tree_flatten(model.parameters())}
    leftover = set(sanitized) - param_keys
    missing = param_keys - set(sanitized)
    assert not leftover, f"ungemappte Keys: {sorted(leftover)[:10]}"
    assert not missing, f"fehlende Parameter: {sorted(missing)[:10]}"


def test_sanitize_idempotent():
    # Reload-Sicherheit: load() ruft sanitize bedingungslos auf. Ein bereits
    # konvertierter Checkpoint (switch_mlp gestapelt, Bias umbenannt, kein
    # fp8 mehr) muss sanitize-stabil durchlaufen — sonst scheitert jedes
    # erneute Laden des konvertierten Modells.
    args = tiny_args()
    H, D, NH, NKV, INTER, E, V = 32, 16, 4, 2, 24, 8, 64

    def fp8(shape):
        arr = mx.to_fp8(mx.random.normal(shape))
        scales = mx.ones(tuple(max(1, s // 64) for s in shape))
        return arr, scales

    w = {
        "model.embed_tokens.weight": mx.random.normal((V, H)).astype(mx.bfloat16),
        "lm_head.weight": mx.random.normal((V, H)).astype(mx.bfloat16),
        "model.norm.weight": mx.random.normal((H,)).astype(mx.bfloat16),
    }
    for l in range(args.num_hidden_layers):
        p = f"model.layers.{l}."
        for n in (
            "input_layernorm",
            "post_attention_layernorm",
            "post_attn_norm",
            "post_ffn_norm",
        ):
            w[p + n + ".weight"] = mx.random.normal((H,)).astype(mx.bfloat16)
        a = p + "self_attn."
        for name, shape in (
            ("q_proj", (NH * D, H)),
            ("k_proj", (NKV * D, H)),
            ("v_proj", (NKV * D, H)),
            ("o_proj", (NH * D, H)),
        ):
            arr, sc = fp8(shape)
            w[a + name + ".weight"] = arr
            w[a + name + ".weight_scale_inv"] = sc
        w[a + "q_norm.weight"] = mx.random.normal((D,)).astype(mx.bfloat16)
        w[a + "k_norm.weight"] = mx.random.normal((D,)).astype(mx.bfloat16)
        w[p + "mlp.gate.weight"] = mx.random.normal((E, H)).astype(mx.float32)
        w[p + "moe.router.expert_bias"] = mx.random.normal((E,)).astype(mx.float32)
        expert_shapes = (
            ("gate_proj", (INTER, H)),
            ("up_proj", (INTER, H)),
            ("down_proj", (H, INTER)),
        )
        for e in range(E):
            for proj, shape in expert_shapes:
                arr, sc = fp8(shape)
                w[f"{p}mlp.experts.{e}.{proj}.weight"] = arr
                w[f"{p}mlp.experts.{e}.{proj}.weight_scale_inv"] = sc
        for proj, shape in expert_shapes:
            arr, sc = fp8(shape)
            w[f"{p}mlp.shared_experts.{proj}.weight"] = arr
            w[f"{p}mlp.shared_experts.{proj}.weight_scale_inv"] = sc

    model = Model(args)
    out1 = model.sanitize(dict(w))
    out2 = model.sanitize(dict(out1))
    assert set(out1) == set(out2)
    for k in out1:
        np.testing.assert_allclose(
            np.asarray(out1[k].astype(mx.float32)),
            np.asarray(out2[k].astype(mx.float32)),
        )
