# Copyright © 2026 Apple Inc.

"""Packages whose make_cache gives some layers a sliding window, and mistral3,
which takes its language model from ministral3, mistral4 or llama."""

from collections.abc import Callable
from typing import Any

import mlx.nn as nn

from mlx_lm.models import (
    afmoe,
    cohere2,
    exaone4,
    exaone_moe,
    flint,
    gemma3,
    gemma3_text,
    gemma4,
    gemma4_text,
    gpt_oss,
    laguna,
    mellum,
    mimo_v2_flash,
    ministral3,
    mistral3,
    muse_glimmer,
    muse_spark,
    olmo3,
    plamo3,
    spark2_5,
    step3p5,
)
from tests.tiny_models.full_attention_a import MISTRAL4_CONFIG

# Layers 0 and 2 with a window, layers 1 and 3 global.
ALTERNATING_LAYER_TYPES = [
    "sliding_attention",
    "full_attention",
    "sliding_attention",
    "full_attention",
]


def tiny_afmoe() -> nn.Module:
    args = afmoe.ModelArgs(
        model_type="afmoe",
        layer_types=ALTERNATING_LAYER_TYPES,
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=1000,
        num_experts=4,
        num_experts_per_tok=2,
        num_dense_layers=1,
        sliding_window=4,
    )
    return afmoe.Model(args)


def tiny_cohere2() -> nn.Module:
    # Layers 1 and 3 global.
    args = cohere2.ModelArgs(
        model_type="cohere2",
        hidden_size=64,
        head_dim=16,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        sliding_window=4,
        sliding_window_pattern=2,
    )
    return cohere2.Model(args)


def tiny_exaone4() -> nn.Module:
    # Layers 0 and 2 local, layers 1 and 3 global.
    args = exaone4.ModelArgs(
        model_type="exaone4",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        rms_norm_eps=1e-5,
        vocab_size=64,
        num_key_value_heads=2,
        max_position_embeddings=1000,
        rope_theta=10000.0,
        head_dim=16,
        tie_word_embeddings=False,
        rope_scaling=None,
        sliding_window=4,
        sliding_window_pattern="LG",
    )
    return exaone4.Model(args)


def tiny_exaone_moe() -> nn.Module:
    args = exaone_moe.ModelArgs(
        model_type="exaone_moe",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        rms_norm_eps=1e-5,
        max_position_embeddings=1000,
        sliding_window=4,
        layer_types=ALTERNATING_LAYER_TYPES,
        is_moe_layer=[False, True, True, True],
    )
    return exaone_moe.Model(args)


def tiny_flint() -> nn.Module:
    args = flint.ModelArgs(
        model_type="flint",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        mlp_only_layers=[0],
        layer_types=ALTERNATING_LAYER_TYPES,
        sliding_window=4,
        rms_norm_eps=1e-5,
        vocab_size=64,
    )
    return flint.Model(args)


# Gemma 3's text model: layers 1 and 3 global, layers 0 and 2 with a window of 4.
GEMMA3_TEXT_CONFIG = {
    "model_type": "gemma3_text",
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 1,
    "head_dim": 16,
    "rms_norm_eps": 1e-5,
    "query_pre_attn_scalar": 16,
    "sliding_window": 4,
    "sliding_window_pattern": 2,
    "max_position_embeddings": 1000,
}


def tiny_gemma3_text() -> nn.Module:
    args = gemma3_text.ModelArgs.from_dict({**GEMMA3_TEXT_CONFIG, "vocab_size": 64})
    return gemma3_text.Model(args)


def tiny_gemma3() -> nn.Module:
    args = gemma3.ModelArgs(
        model_type="gemma3", text_config=GEMMA3_TEXT_CONFIG, vocab_size=64
    )
    return gemma3.Model(args)


# Gemma 4's text model: layer 0 with a window of 4, and layer 1 global with
# wider heads, more key-value heads and no value projection. Layers 2 and 3
# attend to the keys and values of layers 0 and 1.
GEMMA4_TEXT_CONFIG = {
    "model_type": "gemma4_text",
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "head_dim": 16,
    "global_head_dim": 32,
    "num_key_value_heads": 1,
    "num_global_key_value_heads": 2,
    "attention_k_eq_v": True,
    "num_kv_shared_layers": 2,
    "hidden_size_per_layer_input": 8,
    "vocab_size_per_layer_input": 64,
    "sliding_window": 4,
    "layer_types": ALTERNATING_LAYER_TYPES,
    "max_position_embeddings": 1000,
}


def tiny_gemma4_text() -> nn.Module:
    args = gemma4_text.ModelArgs.from_dict({**GEMMA4_TEXT_CONFIG, "vocab_size": 64})
    return gemma4_text.Model(args)


def tiny_gemma4() -> nn.Module:
    args = gemma4.ModelArgs(
        model_type="gemma4", text_config=GEMMA4_TEXT_CONFIG, vocab_size=64
    )
    return gemma4.Model(args)


def tiny_gpt_oss() -> nn.Module:
    args = gpt_oss.ModelArgs(
        model_type="gpt_oss",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_local_experts=4,
        num_experts_per_tok=2,
        sliding_window=4,
        rope_theta=10000,
        vocab_size=64,
        layer_types=[
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
        ],
    )
    return gpt_oss.Model(args)


def tiny_laguna() -> nn.Module:
    args = laguna.ModelArgs(
        model_type="laguna",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=1000,
        sliding_window=4,
        layer_types=ALTERNATING_LAYER_TYPES,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    return laguna.Model(args)


def tiny_mellum() -> nn.Module:
    args = mellum.ModelArgs(
        model_type="mellum",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        rms_norm_eps=1e-5,
        vocab_size=64,
        num_key_value_heads=2,
        head_dim=16,
        tie_word_embeddings=False,
        max_position_embeddings=1000,
        norm_topk_prob=True,
        sliding_window=4,
        layer_types=ALTERNATING_LAYER_TYPES,
        rope_parameters={
            "full_attention": {"rope_theta": 1000000.0},
            "sliding_attention": {"rope_theta": 10000.0},
        },
    )
    return mellum.Model(args)


def tiny_mimo_v2_flash() -> nn.Module:
    # Layers 0 and 2 with a window and more key-value heads; values half as wide
    # as keys.
    args = mimo_v2_flash.ModelArgs(
        model_type="mimo_v2_flash",
        num_experts_per_tok=2,
        hybrid_layer_pattern=[1, 0, 1, 0],
        moe_layer_freq=[0, 1, 1, 1],
        add_swa_attention_sink_bias=True,
        add_full_attention_sink_bias=False,
        sliding_window_size=4,
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        n_shared_experts=None,
        n_routed_experts=4,
        routed_scaling_factor=None,
        topk_method="noaux_tc",
        scoring_func="sigmoid",
        norm_topk_prob=True,
        n_group=1,
        topk_group=1,
        max_position_embeddings=1000,
        layernorm_epsilon=1e-5,
        rope_theta=1000000.0,
        swa_rope_theta=10000.0,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        head_dim=16,
        v_head_dim=8,
        swa_head_dim=16,
        swa_v_head_dim=8,
        partial_rotary_factor=0.5,
    )
    return mimo_v2_flash.Model(args)


# Ministral 3, whose queries are scaled from position 4 on.
MINISTRAL3_CONFIG = {
    "model_type": "ministral3",
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "rms_norm_eps": 1e-5,
    "vocab_size": 64,
    "max_position_embeddings": 1000,
    "sliding_window": 4,
    "layer_types": ALTERNATING_LAYER_TYPES,
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000.0,
        "llama_4_scaling_beta": 0.1,
        "original_max_position_embeddings": 4,
    },
}


def tiny_ministral3() -> nn.Module:
    args = ministral3.ModelArgs.from_dict(MINISTRAL3_CONFIG)
    return ministral3.Model(args)


# Mistral's language model, which llama runs.
MISTRAL_CONFIG = {
    "model_type": "mistral",
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-5,
    "vocab_size": 64,
    "max_position_embeddings": 1000,
}

# mistral3's language model, from each package that can run it.
MISTRAL3_LANGUAGE_MODELS: dict[str, dict[str, Any]] = {
    "ministral3": MINISTRAL3_CONFIG,
    "mistral4": MISTRAL4_CONFIG,
    "llama": MISTRAL_CONFIG,
}


def tiny_mistral3_with(text_config: dict[str, Any]) -> nn.Module:
    args = mistral3.ModelArgs(model_type="mistral3", text_config=text_config)
    return mistral3.Model(args)


def tiny_mistral3() -> nn.Module:
    return tiny_mistral3_with(MINISTRAL3_CONFIG)


def tiny_muse_glimmer() -> nn.Module:
    # Layers 0 to 2 with a window, layer 3 global and without RoPE.
    args = muse_glimmer.ModelArgs(
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=64,
        sliding_window=4,
        max_position_embeddings=1000,
    )
    return muse_glimmer.Model(args)


def tiny_muse_spark() -> nn.Module:
    text_config = {
        "hidden_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "num_hidden_layers": 4,
        "vocab_size": 64,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 500000.0},
        # The global layers without RoPE.
        "layer_rope_theta": [500000.0, 0, 500000.0, 0],
        "layer_types": ALTERNATING_LAYER_TYPES,
        "sliding_window": 4,
        "final_logit_softcapping": 30.0,
        "output_multiplier": 0.25,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "moe_hidden_size": 32,
        "moe_intermediate_size": 32,
    }
    args = muse_spark.ModelArgs(model_type="muse_spark", text_config=text_config)
    return muse_spark.Model(args)


def tiny_olmo3() -> nn.Module:
    # Layers 0 to 2 with a window, layer 3 global.
    args = olmo3.ModelArgs(
        model_type="olmo3",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-5,
        vocab_size=64,
        max_position_embeddings=1000,
        sliding_window=4,
        rope_theta=10000.0,
    )
    return olmo3.Model(args)


def tiny_plamo3() -> nn.Module:
    # Layers 1 and 3 global. Without RoPE scaling the window counts only past
    # tokens, so a window of 3 attends to 4.
    args = plamo3.ModelArgs(
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=1000,
        window_size=3,
        sliding_window_pattern=2,
        intermediate_size=128,
        vocab_size=64,
    )
    return plamo3.Model(args)


def tiny_spark2_5() -> nn.Module:
    # Layers 0 to 2 with a window, layer 3 global.
    args = spark2_5.ModelArgs(
        model_type="spark2_5",
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=64,
        sliding_window=4,
        rope_parameters={
            "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.5},
            "sliding_attention": {"rope_theta": 10000.0},
        },
    )
    return spark2_5.Model(args)


def tiny_step3p5() -> nn.Module:
    # The window layers have fewer heads.
    args = step3p5.ModelArgs(
        model_type="step3p5",
        hidden_size=64,
        num_hidden_layers=4,
        vocab_size=64,
        num_attention_heads=4,
        num_attention_groups=2,
        head_dim=16,
        intermediate_size=128,
        sliding_window=4,
        layer_types=ALTERNATING_LAYER_TYPES,
        attention_other_setting={"num_attention_heads": 2, "num_attention_groups": 1},
        moe_num_experts=4,
        moe_top_k=2,
        moe_intermediate_size=32,
        share_expert_dim=32,
    )
    return step3p5.Model(args)


# A tiny model per package, with random weights.
TINY_MODELS: dict[str, Callable[[], nn.Module]] = {
    "afmoe": tiny_afmoe,
    "cohere2": tiny_cohere2,
    "exaone4": tiny_exaone4,
    "exaone_moe": tiny_exaone_moe,
    "flint": tiny_flint,
    "gemma3": tiny_gemma3,
    "gemma3_text": tiny_gemma3_text,
    "gemma4": tiny_gemma4,
    "gemma4_text": tiny_gemma4_text,
    "gpt_oss": tiny_gpt_oss,
    "laguna": tiny_laguna,
    "mellum": tiny_mellum,
    "mimo_v2_flash": tiny_mimo_v2_flash,
    "ministral3": tiny_ministral3,
    "mistral3": tiny_mistral3,
    "muse_glimmer": tiny_muse_glimmer,
    "muse_spark": tiny_muse_spark,
    "olmo3": tiny_olmo3,
    "plamo3": tiny_plamo3,
    "spark2_5": tiny_spark2_5,
    "step3p5": tiny_step3p5,
}

# This group's packages that no tiny model checks yet. A package leaves the set
# when it gets a tiny model above, so the set only shrinks.
NOT_YET_CHECKED: frozenset[str] = frozenset()
