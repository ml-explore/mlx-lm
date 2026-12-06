# Copyright © 2026 Apple Inc.

"""Packages with recurrent layers that keep a state cache (gated delta, Mamba,
RWKV, short convolutions), alone or next to attention layers."""

from collections.abc import Callable

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map

from mlx_lm.models import (
    baichuan_m1,
    bailing_hybrid,
    bailing_moe_linear,
    bailing_moe_v3,
    falcon_h1,
    gear,
    granitemoehybrid,
    jamba,
    kimi_k3,
    kimi_linear,
    lfm2,
    lfm2_moe,
    lfm2_vl,
    mamba,
    mamba2,
    nemotron_h,
    olmo_hybrid,
    plamo2,
    prism_hadamard_qwen35,
    qwen3_5,
    recurrent_gemma,
    rwkv7,
)
from tests.test_cache import tiny_qwen3_next

# The SSM update kernel needs a state size that is a multiple of 32.
SSM_STATE_SIZE = 32

# Kimi's linear attention: KDA in layers 0 and 2, which the config counts from 1.
KIMI_LINEAR_ATTENTION_CONFIG = {
    "kda_layers": [1, 3],
    "num_heads": 4,
    "head_dim": 16,
    "short_conv_kernel_size": 3,
}

# LFM2's text model: short convolutions in layers 0 and 2, attention in 1 and 3.
LFM2_CONFIG = {
    "model_type": "lfm2",
    "vocab_size": 64,
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 1000,
    "norm_eps": 1e-5,
    "conv_bias": True,
    "conv_L_cache": 3,
    "block_dim": 64,
    "block_multiple_of": 16,
    "block_ffn_dim_multiplier": 1.0,
    "block_auto_adjust_ff_dim": False,
    "block_ff_dim": 128,
    "full_attn_idxs": [1, 3],
}

# Qwen 3.5's text model: gated delta in layers 0 to 2, attention in layer 3.
QWEN3_5_TEXT_CONFIG = {
    "model_type": "qwen3_5_text",
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "intermediate_size": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 64,
    "linear_num_value_heads": 2,
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 3,
    "head_dim": 16,
    "rms_norm_eps": 1e-5,
    "max_position_embeddings": 1000,
    "rope_parameters": {
        "type": "default",
        "rope_theta": 1000.0,
        "partial_rotary_factor": 0.5,
    },
}


def tiny_baichuan_m1() -> nn.Module:
    # Layers 0 and 2 keep a window of 4, with one key and value head.
    args = baichuan_m1.ModelArgs(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        rope_theta=10000.0,
        sliding_window=4,
        sliding_window_layers=[0, 2],
        conv_window=2,
        rms_norm_eps=1e-5,
        num_swa_key_value_heads=1,
    )
    model = baichuan_m1.Model(args)

    # The convolutions of the keys and values start at zero, which zeros them.
    for layer in model.layers:
        attention = layer.self_attn
        attention.conv_k = mx.random.uniform(shape=attention.conv_k.shape)
        attention.conv_v = mx.random.uniform(shape=attention.conv_v.shape)
    return model


def tiny_bailing_hybrid() -> nn.Module:
    # Linear attention in layers 0 and 2, MLA in 1 and 3.
    args = bailing_hybrid.ModelArgs(
        model_type="bailing_hybrid",
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        n_group=1,
        topk_group=1,
        first_k_dense_replace=1,
        layer_group_size=2,
        group_norm_size=2,
        vocab_size=64,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        max_position_embeddings=1000,
        routed_scaling_factor=1.0,
        head_dim=16,
        kv_lora_rank=16,
        qk_rope_head_dim=8,
        qk_nope_head_dim=16,
        v_head_dim=16,
    )
    return bailing_hybrid.Model(args)


def tiny_bailing_moe_linear() -> nn.Module:
    # Linear attention in layers 0 and 2, global attention in 1 and 3.
    args = bailing_moe_linear.ModelArgs(
        model_type="bailing_moe_linear",
        hidden_size=64,
        intermediate_size=128,
        max_position_embeddings=1000,
        moe_intermediate_size=32,
        num_experts=4,
        num_shared_experts=1,
        norm_topk_prob=True,
        num_attention_heads=4,
        num_experts_per_tok=2,
        num_hidden_layers=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        vocab_size=64,
        first_k_dense_replace=1,
        layer_group_size=2,
        group_norm_size=2,
        use_qk_norm=True,
        partial_rotary_factor=0.5,
    )
    return bailing_moe_linear.Model(args)


def tiny_bailing_moe_v3() -> nn.Module:
    # KDA in layers 0 and 2, MLA in 1 and 3.
    args = bailing_moe_v3.ModelArgs(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        moe_shared_expert_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        first_k_dense_replace=1,
        n_group=2,
        topk_group=1,
        layer_group_size=2,
        head_dim=16,
        q_lora_rank=None,
        kv_lora_rank=16,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        short_conv_kernel_size=3,
    )
    return bailing_moe_v3.Model(args)


def tiny_falcon_h1() -> nn.Module:
    # Untied, since the tied head scales the logits down 145 times.
    args = falcon_h1.ModelArgs(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        mamba_d_ssm=64,
        mamba_n_heads=4,
        mamba_d_head=16,
        mamba_d_state=SSM_STATE_SIZE,
        mamba_d_conv=4,
        tie_word_embeddings=False,
    )
    return falcon_h1.Model(args)


def tiny_gear() -> nn.Module:
    # A short convolution in layers 0 and 3, a window of 4 in layer 1.
    args = gear.ModelArgs(
        model_type="gear",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-5,
        layer_types=[
            "conv_mixer",
            "sliding_attention",
            "full_attention",
            "conv_mixer",
        ],
        sliding_window=4,
        conv_L_cache=3,
        rope_theta=10000.0,
        rope_local_base_freq=1000.0,
    )
    return gear.Model(args)


def tiny_granitemoehybrid() -> nn.Module:
    args = granitemoehybrid.ModelArgs(
        model_type="granitemoehybrid",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=4,
        max_position_embeddings=1000,
        num_attention_heads=4,
        num_key_value_heads=2,
        attention_bias=False,
        embedding_multiplier=1.0,
        attention_multiplier=0.25,
        logits_scaling=1.0,
        residual_multiplier=1.0,
        layer_types=["mamba", "attention", "mamba", "attention"],
        rms_norm_eps=1e-5,
        num_local_experts=4,
        num_experts_per_tok=2,
        shared_intermediate_size=64,
        mamba_n_heads=4,
        mamba_d_head=16,
        mamba_proj_bias=False,
        mamba_d_state=SSM_STATE_SIZE,
        mamba_d_conv=4,
        mamba_n_groups=1,
        mamba_conv_bias=True,
    )
    return granitemoehybrid.Model(args)


def tiny_jamba() -> nn.Module:
    # Mamba in layers 0 and 2, attention in 1 and 3.
    args = jamba.ModelArgs(
        model_type="jamba",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        attn_layer_offset=1,
        attn_layer_period=2,
        expert_layer_offset=1,
        expert_layer_period=2,
        mamba_d_conv=4,
        mamba_d_state=16,
        mamba_expand=2,
        num_experts=4,
        num_experts_per_tok=2,
        rms_norm_eps=1e-5,
        max_position_embeddings=1000,
    )
    return jamba.Model(args)


def tiny_kimi_k3() -> nn.Module:
    text_config = {
        "vocab_size": 64,
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "intermediate_size": 128,
        "rms_norm_eps": 1e-5,
        "linear_attn_config": KIMI_LINEAR_ATTENTION_CONFIG,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 8,
        "v_head_dim": 16,
        "num_experts": 4,
        "num_experts_per_token": 2,
        "num_shared_experts": 1,
        "moe_intermediate_size": 32,
        "first_k_dense_replace": 1,
    }
    args = kimi_k3.ModelArgs(model_type="kimi_k3", text_config=text_config)
    return kimi_k3.Model(args)


def tiny_kimi_linear() -> nn.Module:
    args = kimi_linear.ModelArgs(
        model_type="kimi_linear",
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        intermediate_size=128,
        head_dim=16,
        rope_theta=10000.0,
        rms_norm_eps=1e-5,
        linear_attn_config=KIMI_LINEAR_ATTENTION_CONFIG,
        model_max_length=1000,
        num_experts=4,
        moe_intermediate_size=32,
        kv_lora_rank=16,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        num_experts_per_token=2,
        num_shared_experts=1,
        first_k_dense_replace=1,
    )
    return kimi_linear.Model(args)


def tiny_lfm2() -> nn.Module:
    return lfm2.Model(lfm2.ModelArgs.from_dict(LFM2_CONFIG))


def tiny_lfm2_moe() -> nn.Module:
    # Short convolutions in layers 0 and 2, attention in 1 and 3.
    args = lfm2_moe.ModelArgs(
        model_type="lfm2_moe",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_experts=4,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1000,
        use_expert_bias=True,
        num_dense_layers=1,
        norm_eps=1e-5,
        conv_bias=False,
        conv_L_cache=3,
        full_attn_idxs=[1, 3],
    )
    return lfm2_moe.Model(args)


def tiny_lfm2_vl() -> nn.Module:
    args = lfm2_vl.ModelArgs(model_type="lfm2_vl", text_config=LFM2_CONFIG)
    return lfm2_vl.Model(args)


def tiny_mamba() -> nn.Module:
    args = mamba.ModelArgs(
        model_type="mamba",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        state_size=16,
        num_hidden_layers=2,
        conv_kernel=4,
        use_bias=False,
        use_conv_bias=True,
        time_step_rank="auto",
    )
    return mamba.Model(args)


def tiny_mamba2() -> nn.Module:
    args = mamba2.ModelArgs(
        model_type="mamba2",
        num_heads=4,
        head_dim=16,
        vocab_size=64,
        hidden_size=64,
        intermediate_size=64,
        state_size=SSM_STATE_SIZE,
        num_hidden_layers=2,
        layer_norm_epsilon=1e-5,
        conv_kernel=4,
        n_groups=2,
        use_bias=False,
        use_conv_bias=True,
        tie_word_embeddings=True,
        time_step_limit=(0.001, 100.0),
        time_step_rank="auto",
    )
    return mamba2.Model(args)


def tiny_nemotron_h() -> nn.Module:
    # Mamba, attention, an MLP without a cache, and Mamba again.
    args = nemotron_h.ModelArgs(
        model_type="nemotron_h",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        max_position_embeddings=1000,
        num_attention_heads=4,
        num_key_value_heads=2,
        attention_bias=False,
        mamba_num_heads=4,
        mamba_head_dim=16,
        mamba_proj_bias=False,
        ssm_state_size=SSM_STATE_SIZE,
        conv_kernel=4,
        n_groups=2,
        mlp_bias=False,
        layer_norm_epsilon=1e-5,
        use_bias=False,
        use_conv_bias=True,
        hybrid_override_pattern=["M", "*", "-", "M"],
    )
    return nemotron_h.Model(args)


def tiny_olmo_hybrid() -> nn.Module:
    # Gated delta in layers 0 and 2, attention in 1 and 3.
    args = olmo_hybrid.ModelArgs(
        model_type="olmo_hybrid",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        max_position_embeddings=1000,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=3,
        linear_allow_neg_eigval=True,
        tie_word_embeddings=False,
        attention_bias=False,
        layer_types=[
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
        ],
    )
    return olmo_hybrid.Model(args)


def tiny_plamo2() -> nn.Module:
    # Mamba in layers 0 and 2, attention in 1 and 3.
    args = plamo2.ModelArgs(
        model_type="plamo2",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        rms_norm_eps=1e-5,
        num_attention_heads=4,
        num_key_value_heads=2,
        hidden_size_per_head=16,
        max_position_embeddings=1000,
        mamba_d_state=SSM_STATE_SIZE,
        mamba_d_conv=4,
        mamba_num_heads=4,
        mamba_step=2,
    )
    return plamo2.Model(args)


def tiny_prism_hadamard_qwen35() -> nn.Module:
    # A pack holds at least one 2-bit module, whose input is a multiple of 128
    # wide: here the first MLP's down projection.
    args = prism_hadamard_qwen35.ModelArgs(
        model_type="prism_hadamard_qwen35",
        text_config={**QWEN3_5_TEXT_CONFIG, "intermediate_size": 128},
        schema_version=1,
        tensor_namespace="mlx-lm-text",
        quantization={"bits": 2, "group_size": 128, "mode": "affine"},
        modules=[
            {
                "path": "model.layers.0.mlp.down_proj",
                "embedding": False,
                "dtype": "float16",
                "block": 0,
            }
        ],
    )
    return prism_hadamard_qwen35.Model(args)


def tiny_qwen3_5() -> nn.Module:
    args = qwen3_5.ModelArgs(model_type="qwen3_5", text_config=QWEN3_5_TEXT_CONFIG)
    return qwen3_5.Model(args)


def tiny_recurrent_gemma() -> nn.Module:
    # Two recurrent layers, then local attention over the last 4 positions.
    args = recurrent_gemma.ModelArgs(
        model_type="recurrent_gemma",
        attention_bias=False,
        conv1d_width=4,
        hidden_size=64,
        intermediate_size=128,
        logits_soft_cap=30.0,
        num_attention_heads=4,
        num_hidden_layers=3,
        num_key_value_heads=1,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_window_size=4,
        vocab_size=64,
        block_types=["recurrent", "recurrent", "attention"],
    )
    model = recurrent_gemma.Model(args)
    # The convolutions and the RG-LRU start at zero, which leaves the cached
    # states unused.
    model.update(
        tree_map(
            lambda parameter: mx.random.normal(parameter.shape, scale=0.5),
            model.parameters(),
        )
    )
    return model


def tiny_rwkv7() -> nn.Module:
    # The wkv kernel needs a head dim that is a multiple of 32.
    args = rwkv7.ModelArgs(
        model_type="rwkv7",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        norm_eps=1e-5,
        head_dim=32,
        num_hidden_layers=2,
        a_low_rank_dim=16,
        v_low_rank_dim=16,
        gate_low_rank_dim=16,
        decay_low_rank_dim=16,
    )
    model = rwkv7.Model(args)

    # The token-shift and output-norm weights start at zero, which leaves the
    # cached states unused.
    model.update(
        tree_map(
            lambda parameter: mx.random.normal(parameter.shape, scale=0.5),
            model.parameters(),
        )
    )
    return model


# A tiny model per package, with random weights.
TINY_MODELS: dict[str, Callable[[], nn.Module]] = {
    "baichuan_m1": tiny_baichuan_m1,
    "bailing_hybrid": tiny_bailing_hybrid,
    "bailing_moe_linear": tiny_bailing_moe_linear,
    "bailing_moe_v3": tiny_bailing_moe_v3,
    "falcon_h1": tiny_falcon_h1,
    "gear": tiny_gear,
    "granitemoehybrid": tiny_granitemoehybrid,
    "jamba": tiny_jamba,
    "kimi_k3": tiny_kimi_k3,
    "kimi_linear": tiny_kimi_linear,
    "lfm2": tiny_lfm2,
    "lfm2_moe": tiny_lfm2_moe,
    "lfm2_vl": tiny_lfm2_vl,
    "mamba": tiny_mamba,
    "mamba2": tiny_mamba2,
    "nemotron_h": tiny_nemotron_h,
    "olmo_hybrid": tiny_olmo_hybrid,
    "plamo2": tiny_plamo2,
    "prism_hadamard_qwen35": tiny_prism_hadamard_qwen35,
    "qwen3_5": tiny_qwen3_5,
    "qwen3_next": tiny_qwen3_next,
    "recurrent_gemma": tiny_recurrent_gemma,
    "rwkv7": tiny_rwkv7,
}

# This group's packages that no tiny model checks yet. A package leaves the set
# when it gets a tiny model above, so the set only shrinks.
NOT_YET_CHECKED: frozenset[str] = frozenset()
