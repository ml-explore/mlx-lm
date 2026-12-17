# Copyright © 2026 Apple Inc.

"""Packages without a make_cache of their own, whose layers all keep
full-attention keys and values: apertus to llama4_text, and mistral4 with the
DeepSeek models it builds on. full_attention_b has the others."""

import math
from collections.abc import Callable

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers.common import BitLinear
from mlx_lm.models import (
    apertus,
    apertus1p5,
    bailing_moe,
    bitnet,
    cohere,
    dbrx,
    deepseek,
    deepseek_v2,
    deepseek_v3,
    dots1,
    ernie4_5,
    ernie4_5_moe,
    exaone,
    gemma,
    gemma2,
    glm,
    glm4,
    glm4_moe,
    glm4_moe_lite,
    gpt2,
    gpt_bigcode,
    gpt_neox,
    gptj,
    granite,
    granitemoe,
    helium,
    hunyuan,
    hunyuan_v1_dense,
    internlm2,
    internlm3,
    kimi_k25,
    kimi_vl,
    klear,
    lille_130m,
    llama4_text,
    mistral4,
)

# DeepSeek V3's text model, which the Kimi models use: latent keys of 32 dims
# and rope keys of 8, a dense layer 0 and MoE layers after it.
DEEPSEEK_V3_CONFIG = {
    "model_type": "deepseek_v3",
    "vocab_size": 64,
    "hidden_size": 64,
    "intermediate_size": 128,
    "moe_intermediate_size": 32,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "n_shared_experts": 1,
    "n_routed_experts": 4,
    "num_experts_per_tok": 2,
    "kv_lora_rank": 32,
    "q_lora_rank": 32,
    "qk_rope_head_dim": 8,
    "v_head_dim": 16,
    "qk_nope_head_dim": 16,
    "first_k_dense_replace": 1,
    "max_position_embeddings": 1000,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
}


def tiny_apertus() -> nn.Module:
    args = apertus.ModelArgs(
        model_type="apertus",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        mlp_bias=False,
        num_attention_heads=4,
        attention_bias=False,
        rms_norm_eps=1e-5,
        vocab_size=64,
        num_key_value_heads=2,
        max_position_embeddings=1000,
        rope_theta=10000.0,
        post_norm=False,
        qk_norm=True,
        tie_word_embeddings=False,
    )
    return apertus.Model(args)


def tiny_apertus1p5() -> nn.Module:
    args = apertus1p5.ModelArgs(
        model_type="apertus1p5",
        text_config={
            "model_type": "apertus1p5_text",
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "rms_norm_eps": 1e-5,
            "vocab_size": 64,
            "num_key_value_heads": 2,
            "max_position_embeddings": 1000,
            "rope_theta": 10000.0,
        },
    )
    return apertus1p5.Model(args)


def tiny_bailing_moe() -> nn.Module:
    args = bailing_moe.ModelArgs(
        model_type="bailing_moe",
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
        use_qk_norm=True,
        partial_rotary_factor=0.5,
    )
    return bailing_moe.Model(args)


def tiny_bitnet() -> nn.Module:
    args = bitnet.ModelArgs(
        model_type="bitnet",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=64,
        max_position_embeddings=1000,
    )
    model = bitnet.Model(args)

    # BitLinear starts at zeros, which unpack to -1 everywhere. Give it ternary
    # weights, four 2-bit codes of 0 to 2 per byte, scaled as a linear layer's.
    for _, module in model.named_modules():
        if isinstance(module, BitLinear):
            codes = mx.random.randint(0, 3, (4, *module.weight.shape))
            packed = codes[0] | (codes[1] << 2) | (codes[2] << 4) | (codes[3] << 6)
            module.weight = packed.astype(mx.uint8)
            module.weight_scale = mx.array([1 / math.sqrt(module.in_features)])
    return model


def tiny_cohere() -> nn.Module:
    args = cohere.ModelArgs(
        model_type="cohere",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rope_theta=10000.0,
        vocab_size=64,
    )
    return cohere.Model(args)


def tiny_dbrx() -> nn.Module:
    args = dbrx.ModelArgs(
        model_type="dbrx",
        vocab_size=64,
        d_model=64,
        ffn_config={"ffn_hidden_size": 64, "moe_num_experts": 4, "moe_top_k": 2},
        attn_config={"kv_n_heads": 2, "clip_qkv": 8.0, "rope_theta": 10000.0},
        n_layers=4,
        n_heads=4,
    )
    return dbrx.Model(args)


def tiny_deepseek() -> nn.Module:
    args = deepseek.ModelArgs(
        model_type="deepseek",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        n_shared_experts=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        max_position_embeddings=1000,
        rms_norm_eps=1e-5,
    )
    return deepseek.Model(args)


def tiny_deepseek_v2() -> nn.Module:
    # Keys of 24 dims, the nope and rope parts together, and values of 16.
    args = deepseek_v2.ModelArgs(
        model_type="deepseek_v2",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        kv_lora_rank=32,
        q_lora_rank=32,
        qk_rope_head_dim=8,
        v_head_dim=16,
        qk_nope_head_dim=16,
        first_k_dense_replace=1,
        max_position_embeddings=1000,
        rms_norm_eps=1e-5,
        rope_scaling={"factor": 1.0},
    )
    return deepseek_v2.Model(args)


def tiny_deepseek_v3() -> nn.Module:
    args = deepseek_v3.ModelArgs(**DEEPSEEK_V3_CONFIG)
    return deepseek_v3.Model(args)


def tiny_dots1() -> nn.Module:
    args = dots1.ModelArgs(
        model_type="dots1",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        rms_norm_eps=1e-5,
        vocab_size=64,
        max_position_embeddings=1000,
        num_key_value_heads=2,
        first_k_dense_replace=1,
        moe_intermediate_size=32,
        n_routed_experts=4,
        n_shared_experts=1,
        norm_topk_prob=True,
        num_experts_per_tok=2,
        rope_theta=10000.0,
        routed_scaling_factor=1.0,
        head_dim=16,
    )
    return dots1.Model(args)


def tiny_ernie4_5() -> nn.Module:
    args = ernie4_5.ModelArgs(
        hidden_size=64,
        intermediate_size=128,
        model_type="ernie4_5",
        max_position_embeddings=1000,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_hidden_layers=4,
        rms_norm_eps=1e-5,
        vocab_size=64,
        rope_theta=10000.0,
        use_bias=False,
        tie_word_embeddings=True,
    )
    return ernie4_5.Model(args)


def tiny_ernie4_5_moe() -> nn.Module:
    args = ernie4_5_moe.ModelArgs(
        hidden_size=64,
        intermediate_size=128,
        model_type="ernie4_5_moe",
        max_position_embeddings=1000,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=4,
        rms_norm_eps=1e-5,
        vocab_size=64,
        rope_theta=10000.0,
        use_bias=False,
        tie_word_embeddings=False,
        moe_num_experts=4,
        moe_layer_start_index=1,
        moe_intermediate_size=32,
        moe_k=2,
        moe_num_shared_experts=1,
        head_dim=16,
    )
    return ernie4_5_moe.Model(args)


def tiny_exaone() -> nn.Module:
    args = exaone.ModelArgs(
        model_type="exaone",
        hidden_size=64,
        num_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        vocab_size=64,
        rope_theta=10000.0,
        layer_norm_epsilon=1e-5,
        num_key_value_heads=2,
        max_position_embeddings=1000,
        tie_word_embeddings=False,
    )
    return exaone.Model(args)


def tiny_gemma() -> nn.Module:
    args = gemma.ModelArgs(
        model_type="gemma",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        head_dim=16,
        rms_norm_eps=1e-5,
        vocab_size=64,
        num_key_value_heads=1,
    )
    return gemma.Model(args)


def tiny_gemma2() -> nn.Module:
    # Each key-value head serves 2 query heads.
    args = gemma2.ModelArgs(
        model_type="gemma2",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        head_dim=16,
        rms_norm_eps=1e-5,
        vocab_size=64,
        num_key_value_heads=2,
        query_pre_attn_scalar=16.0,
    )
    return gemma2.Model(args)


def tiny_glm() -> nn.Module:
    args = glm.ModelArgs(
        model_type="glm",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        rms_norm_eps=1e-5,
        vocab_size=64,
        head_dim=16,
        num_key_value_heads=2,
        max_position_embeddings=1000,
        attention_bias=True,
    )
    return glm.Model(args)


def tiny_glm4() -> nn.Module:
    args = glm4.ModelArgs(
        model_type="glm4",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        attention_bias=True,
        head_dim=16,
        rms_norm_eps=1e-5,
        vocab_size=64,
        num_key_value_heads=2,
        partial_rotary_factor=0.5,
        rope_theta=10000.0,
    )
    return glm4.Model(args)


def tiny_glm4_moe() -> nn.Module:
    args = glm4_moe.ModelArgs(
        model_type="glm4_moe",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        max_position_embeddings=1000,
        moe_intermediate_size=32,
        norm_topk_prob=True,
        num_attention_heads=4,
        head_dim=16,
        n_shared_experts=1,
        n_routed_experts=4,
        routed_scaling_factor=1.0,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        num_hidden_layers=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        tie_word_embeddings=False,
        partial_rotary_factor=0.5,
        use_qk_norm=True,
    )
    return glm4_moe.Model(args)


def tiny_glm4_moe_lite() -> nn.Module:
    # Latent keys of 32 dims and rope keys of 8.
    args = glm4_moe_lite.ModelArgs(
        model_type="glm4_moe_lite",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=4,
        kv_lora_rank=32,
        q_lora_rank=32,
        qk_rope_head_dim=8,
        qk_nope_head_dim=16,
        v_head_dim=16,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        max_position_embeddings=1000,
    )
    return glm4_moe_lite.Model(args)


def tiny_gpt2() -> nn.Module:
    args = gpt2.ModelArgs(
        model_type="gpt2",
        n_ctx=64,
        n_embd=64,
        n_head=4,
        n_layer=4,
        n_positions=64,
        layer_norm_epsilon=1e-5,
        vocab_size=64,
    )
    return gpt2.Model(args)


def tiny_gpt_bigcode() -> nn.Module:
    # Multi-query attention: one key-value head.
    args = gpt_bigcode.ModelArgs(
        model_type="gpt_bigcode",
        n_embd=64,
        n_layer=2,
        n_inner=128,
        n_head=4,
        n_positions=64,
        layer_norm_epsilon=1e-5,
        vocab_size=64,
    )
    return gpt_bigcode.Model(args)


def tiny_gpt_neox() -> nn.Module:
    args = gpt_neox.ModelArgs(
        model_type="gpt_neox",
        max_position_embeddings=1000,
        hidden_size=64,
        num_attention_heads=4,
        num_hidden_layers=4,
        layer_norm_eps=1e-5,
        vocab_size=64,
        rotary_emb_base=10000,
        rotary_pct=0.25,
    )
    return gpt_neox.Model(args)


def tiny_gptj() -> nn.Module:
    args = gptj.ModelArgs(
        model_type="gptj",
        n_embd=64,
        vocab_size=64,
        layer_norm_epsilon=1e-5,
        n_positions=1000,
        n_head=4,
        rotary_dim=8,
        n_layer=4,
    )
    return gptj.Model(args)


def tiny_granite() -> nn.Module:
    args = granite.ModelArgs(
        model_type="granite",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        rms_norm_eps=1e-5,
        vocab_size=64,
        logits_scaling=4.0,
        attention_multiplier=0.25,
        embedding_multiplier=4.0,
        residual_multiplier=0.5,
        max_position_embeddings=1000,
        num_key_value_heads=2,
        attention_bias=False,
        mlp_bias=False,
        rope_theta=10000.0,
    )
    return granite.Model(args)


def tiny_granitemoe() -> nn.Module:
    args = granitemoe.ModelArgs(
        model_type="granitemoe",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=32,
        num_attention_heads=4,
        rms_norm_eps=1e-5,
        vocab_size=64,
        logits_scaling=4.0,
        attention_multiplier=0.25,
        embedding_multiplier=4.0,
        residual_multiplier=0.5,
        max_position_embeddings=1000,
        num_key_value_heads=2,
        attention_bias=False,
        rope_theta=10000.0,
        num_local_experts=4,
        num_experts_per_tok=2,
    )
    return granitemoe.Model(args)


def tiny_helium() -> nn.Module:
    args = helium.ModelArgs(
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=64,
        attention_bias=False,
        head_dim=16,
        max_position_embeddings=1000,
        mlp_bias=False,
        model_type="helium",
        rope_theta=10000.0,
        tie_word_embeddings=False,
    )
    return helium.Model(args)


def tiny_hunyuan() -> nn.Module:
    # Layers 1 and 3 reuse the key and value projections of layers 0 and 2.
    args = hunyuan.ModelArgs(
        model_type="hunyuan",
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        attention_bias=False,
        moe_topk=2,
        num_experts=4,
        num_shared_expert=1,
        use_mixed_mlp_moe=True,
        use_qk_norm=True,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        use_cla=True,
        cla_share_factor=2,
        moe_intermediate_size=32,
        rope_scaling={"alpha": 1.0, "factor": 1.0, "type": "dynamic"},
    )
    return hunyuan.Model(args)


def tiny_hunyuan_v1_dense() -> nn.Module:
    args = hunyuan_v1_dense.ModelArgs(
        model_type="hunyuan_v1_dense",
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        head_dim=16,
    )
    return hunyuan_v1_dense.Model(args)


def tiny_internlm2() -> nn.Module:
    args = internlm2.ModelArgs(
        model_type="internlm2",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        rms_norm_eps=1e-5,
        vocab_size=64,
        num_key_value_heads=2,
    )
    return internlm2.Model(args)


def tiny_internlm3() -> nn.Module:
    args = internlm3.ModelArgs(
        model_type="internlm3",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        rms_norm_eps=1e-5,
        vocab_size=64,
        num_key_value_heads=2,
    )
    return internlm3.Model(args)


def tiny_kimi_k25() -> nn.Module:
    args = kimi_k25.ModelArgs(text_config=DEEPSEEK_V3_CONFIG)
    return kimi_k25.Model(args)


def tiny_kimi_vl() -> nn.Module:
    args = kimi_vl.ModelArgs(text_config=DEEPSEEK_V3_CONFIG, model_type="kimi_vl")
    return kimi_vl.Model(args)


def tiny_klear() -> nn.Module:
    args = klear.ModelArgs(
        model_type="klear",
        hidden_size=64,
        num_hidden_layers=4,
        intermediate_size=128,
        num_attention_heads=4,
        attention_bias=False,
        mlp_only_layers=[0],
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        n_shared_experts=1,
        moe_intermediate_size=32,
        rms_norm_eps=1e-5,
        vocab_size=64,
        num_key_value_heads=2,
        rope_theta=10000.0,
        max_position_embeddings=1000,
        norm_topk_prob=True,
    )
    return klear.Model(args)


def tiny_lille_130m() -> nn.Module:
    args = lille_130m.ModelArgs(
        model_type="lille-130m",
        block_size=64,
        layer_norm_eps=1e-5,
        n_embd=64,
        n_head=4,
        n_kv_heads=2,
        n_layer=4,
        rope_theta=10000.0,
        vocab_size=64,
    )
    return lille_130m.Model(args)


def tiny_llama4_text() -> nn.Module:
    # Layer 3 has no rope.
    args = llama4_text.ModelArgs(
        model_type="llama4_text",
        hidden_size=64,
        num_attention_heads=4,
        num_hidden_layers=4,
        vocab_size=64,
        intermediate_size=128,
        intermediate_size_mlp=128,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        head_dim=16,
        tie_word_embeddings=False,
        no_rope_layers=[1, 1, 1, 0],
        use_qk_norm=True,
    )
    return llama4_text.Model(args)


# Mistral 4's language model: latent keys of 32 dims and rope keys of 8; the
# llama 4 scale of the queries steps up every 4 positions.
MISTRAL4_CONFIG = {
    "model_type": "mistral4",
    "vocab_size": 64,
    "hidden_size": 64,
    "intermediate_size": 128,
    "moe_intermediate_size": 32,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "n_shared_experts": 1,
    "n_routed_experts": 4,
    "routed_scaling_factor": 1.0,
    "kv_lora_rank": 32,
    "q_lora_rank": 32,
    "norm_topk_prob": True,
    "max_position_embeddings": 1000,
    "rms_norm_eps": 1e-5,
    "topk_group": 1,
    "num_experts_per_tok": 2,
    "first_k_dense_replace": 1,
    "n_group": 1,
    "qk_rope_head_dim": 8,
    "qk_nope_head_dim": 16,
    "v_head_dim": 16,
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000.0,
        "llama_4_scaling_beta": 0.1,
        "original_max_position_embeddings": 4,
    },
}


def tiny_mistral4() -> nn.Module:
    args = mistral4.ModelArgs.from_dict(MISTRAL4_CONFIG)
    return mistral4.Model(args)


# A tiny model per package, with random weights.
TINY_MODELS: dict[str, Callable[[], nn.Module]] = {
    "apertus": tiny_apertus,
    "apertus1p5": tiny_apertus1p5,
    "bailing_moe": tiny_bailing_moe,
    "bitnet": tiny_bitnet,
    "cohere": tiny_cohere,
    "dbrx": tiny_dbrx,
    "deepseek": tiny_deepseek,
    "deepseek_v2": tiny_deepseek_v2,
    "deepseek_v3": tiny_deepseek_v3,
    "dots1": tiny_dots1,
    "ernie4_5": tiny_ernie4_5,
    "ernie4_5_moe": tiny_ernie4_5_moe,
    "exaone": tiny_exaone,
    "gemma": tiny_gemma,
    "gemma2": tiny_gemma2,
    "glm": tiny_glm,
    "glm4": tiny_glm4,
    "glm4_moe": tiny_glm4_moe,
    "glm4_moe_lite": tiny_glm4_moe_lite,
    "gpt2": tiny_gpt2,
    "gpt_bigcode": tiny_gpt_bigcode,
    "gpt_neox": tiny_gpt_neox,
    "gptj": tiny_gptj,
    "granite": tiny_granite,
    "granitemoe": tiny_granitemoe,
    "helium": tiny_helium,
    "hunyuan": tiny_hunyuan,
    "hunyuan_v1_dense": tiny_hunyuan_v1_dense,
    "internlm2": tiny_internlm2,
    "internlm3": tiny_internlm3,
    "kimi_k25": tiny_kimi_k25,
    "kimi_vl": tiny_kimi_vl,
    "klear": tiny_klear,
    "lille_130m": tiny_lille_130m,
    "llama4_text": tiny_llama4_text,
    "mistral4": tiny_mistral4,
}
