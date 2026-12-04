# Copyright © 2026 Apple Inc.

"""Packages whose caches are more than one cache per layer: chunked attention,
concatenated or shared keys and values, looped layers, sparse-attention
indexers, layers without attention, and models that reach into their caches."""

from collections.abc import Callable

import mlx.nn as nn

from mlx_lm.models import (
    afm7,
    deepseek_v32,
    deepseek_v41,
    gemma3n,
    glm_moe_dsa,
    iquestloopcoder,
    llama4,
    longcat_flash,
    longcat_flash_ngram,
    minimax_m3_vl,
    nanbeige,
    nemotron_nas,
    qwen4_exp,
)

# DeepSeek sparse attention: latent keys of 32 dims and rope keys of 8, and an
# indexer that keeps 4 keys per query once there are more. Prefill of one
# sequence takes the sparse path from the first key.
DSA_CONFIG = {
    "vocab_size": 64,
    "hidden_size": 64,
    "intermediate_size": 128,
    "moe_intermediate_size": 32,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "n_shared_experts": 1,
    "n_routed_experts": 4,
    "routed_scaling_factor": 1.0,
    "num_experts_per_tok": 2,
    "kv_lora_rank": 32,
    "q_lora_rank": 32,
    "qk_rope_head_dim": 8,
    "v_head_dim": 16,
    "qk_nope_head_dim": 16,
    "index_n_heads": 4,
    "index_head_dim": 16,
    "index_topk": 4,
    "topk_method": "noaux_tc",
    "scoring_func": "sigmoid",
    "norm_topk_prob": True,
    "n_group": 1,
    "topk_group": 1,
    "moe_layer_freq": 1,
    "first_k_dense_replace": 1,
    "max_position_embeddings": 1000,
    "rms_norm_eps": 1e-5,
    "attention_bias": False,
    "sparse_prefill_min_context": 0,
}

# LongCat-Flash: two attentions per layer, with latent keys of 16 dims and rope
# keys of 8.
LONGCAT_FLASH_CONFIG = {
    "attention_method": "MLA",
    "zero_expert_type": "identity",
    "hidden_size": 64,
    "ffn_hidden_size": 64,
    "moe_topk": 2,
    "expert_ffn_hidden_size": 64,
    "n_routed_experts": 2,
    "zero_expert_num": 2,
    "num_layers": 2,
    "vocab_size": 64,
    "max_position_embeddings": 1000,
    "num_attention_heads": 4,
    "kv_lora_rank": 16,
    "q_lora_rank": 16,
    "qk_rope_head_dim": 8,
    "qk_nope_head_dim": 8,
    "v_head_dim": 16,
    "routed_scaling_factor": 1.0,
    "rms_norm_eps": 1e-5,
    "rope_theta": 1000.0,
    "mla_scale_q_lora": True,
    "mla_scale_kv_lora": True,
    "attention_bias": False,
}


def tiny_afm7() -> nn.Module:
    # The last 2 of the 4 layers attend to the keys and values of layer 1.
    args = afm7.ModelArgs(
        model_type="afm7",
        vocab_size=64,
        hidden_dim=64,
        num_layers=4,
        num_kv_reuse_layers=2,
        num_heads=4,
        num_kv_heads=2,
        hidden_dim_scale_factor=2.0,
        rope_theta=10000.0,
    )
    return afm7.Model(args)


def tiny_deepseek_v32() -> nn.Module:
    args = deepseek_v32.ModelArgs.from_dict(
        {
            **DSA_CONFIG,
            "model_type": "deepseek_v32",
            "num_hidden_layers": 2,
            "rope_theta": 10000.0,
        }
    )
    model = deepseek_v32.Model(args)
    # Layer 1 prefills through the masked dense path, layer 0 through the
    # sparse one.
    model.layers[1].self_attn.sparse_prefill = False
    return model


def tiny_deepseek_v41() -> nn.Module:
    # A window of 4. Layers 1 to 3 compress groups of 2 positions and layers 4
    # and 5 groups of 1, with index keys, top-k and candidate blocks.
    args = deepseek_v41.ModelArgs(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        head_dim=32,
        q_lora_rank=32,
        qk_rope_head_dim=8,
        o_groups=2,
        o_lora_rank=16,
        moe_intermediate_size=32,
        n_routed_experts=8,
        num_experts_per_tok=2,
        sliding_window=4,
        compress_ratios=(0, 2, 2, 2, 1, 1),
        kv_source_layer_ids=(1, 4),
        index_source_layer_ids=(1, 2, 4, 5),
        index_n_heads=4,
        index_head_dim=32,
        index_topk=3,
        candidate_source_layer_id=4,
        candidate_topk_blocks=2,
        candidate_block_size=2,
    )
    return deepseek_v41.Model(args)


def tiny_gemma3n() -> nn.Module:
    # Layers 2 and 3 reuse the keys and values of layers 0 and 1.
    args = gemma3n.ModelArgs(
        model_type="gemma3n",
        text_config={
            "model_type": "gemma3n",
            "hidden_size": 32,
            "num_hidden_layers": 4,
            "intermediate_size": 64,
            "num_attention_heads": 2,
            "head_dim": 16,
            "rms_norm_eps": 1e-5,
            "vocab_size": 64,
            "num_key_value_heads": 1,
            "num_kv_shared_layers": 2,
            "vocab_size_per_layer_input": 64,
            "sliding_window": 4,
            "max_position_embeddings": 128,
            "rope_local_base_freq": 1.0,
            "rope_theta": 1000.0,
            "final_logit_softcapping": 1.0,
            "layer_types": [
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention",
            ],
            "activation_sparsity_pattern": [0.0, 0.0, 0.0, 0.0],
            "hidden_size_per_layer_input": 8,
            "altup_num_inputs": 1,
            "altup_coef_clip": 1.0,
            "altup_correct_scale": True,
            "altup_active_idx": 0,
            "laurel_rank": 4,
        },
    )
    return gemma3n.Model(args)


def tiny_glm_moe_dsa() -> nn.Module:
    # Layers 0 and 3 run an indexer, and layers 1 and 2 reuse the top-k of the
    # layer before. Layers 1 and 3 prefill through the masked dense path, 0 and
    # 2 through the sparse one.
    args = glm_moe_dsa.ModelArgs.from_dict(
        {
            **DSA_CONFIG,
            "model_type": "glm_moe_dsa",
            "num_hidden_layers": 4,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "index_topk_pattern": "FSSF",
        }
    )
    model = glm_moe_dsa.Model(args)
    for layer in model.layers[1::2]:
        layer.self_attn.sparse_prefill = False
    return model


def tiny_iquestloopcoder() -> nn.Module:
    # The layers run twice: the first loop keeps all keys, the second a window
    # of 4.
    args = iquestloopcoder.ModelArgs(
        model_type="iquestloopcoder",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-5,
        vocab_size=64,
        rope_theta=10000.0,
        loop_window_size=4,
    )
    return iquestloopcoder.Model(args)


def tiny_llama4() -> nn.Module:
    # Chunks of 4 positions in layers 0 to 2. Layer 3 attends to everything,
    # with a temperature that changes every 2 positions.
    text_config = {
        "attention_bias": False,
        "attention_chunk_size": 4,
        "head_dim": 16,
        "hidden_size": 64,
        "interleave_moe_layer_step": 2,
        "intermediate_size": 64,
        "intermediate_size_mlp": 128,
        "max_position_embeddings": 1000,
        "model_type": "llama4_text",
        "num_attention_heads": 4,
        "num_experts_per_tok": 1,
        "num_hidden_layers": 4,
        "num_key_value_heads": 2,
        "num_local_experts": 2,
        "rms_norm_eps": 1e-5,
        "rope_scaling": None,
        "rope_theta": 10000.0,
        "use_qk_norm": True,
        "vocab_size": 64,
        "floor_scale": 2,
    }
    args = llama4.ModelArgs(model_type="llama4", text_config=text_config)
    return llama4.Model(args)


def tiny_longcat_flash() -> nn.Module:
    args = longcat_flash.ModelArgs.from_dict(
        {**LONGCAT_FLASH_CONFIG, "model_type": "longcat_flash"}
    )
    return longcat_flash.Model(args)


def tiny_longcat_flash_ngram() -> nn.Module:
    # The n-gram embedding reads the 2 tokens before each new one.
    args = longcat_flash_ngram.ModelArgs.from_dict(
        {
            **LONGCAT_FLASH_CONFIG,
            "model_type": "longcat_flash_ngram",
            "ngram_vocab_size_ratio": 2,
            "emb_neighbor_num": 3,
            "emb_split_num": 2,
        }
    )
    return longcat_flash_ngram.Model(args)


def tiny_minimax_m3_vl() -> nn.Module:
    # Layer 0 attends to every key. Past 2 blocks of 2 keys, each query of layer
    # 1 attends to its own block and to the best other one.
    text_config = {
        "model_type": "minimax_m3_vl",
        "vocab_size": 64,
        "hidden_size": 64,
        "intermediate_size": 32,
        "dense_intermediate_size": 64,
        "shared_intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rotary_dim": 8,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
        "rms_norm_eps": 1e-5,
        "rope_theta": 1000.0,
        "max_position_embeddings": 1000,
        "mlp_layer_types": ["dense", "sparse"],
        "layer_types": ["full_attention", "minimax_m3_sparse"],
        "index_n_heads": 2,
        "index_head_dim": 8,
        "index_block_size": 2,
        "index_topk_blocks": 2,
        "index_local_blocks": 1,
    }
    args = minimax_m3_vl.ModelArgs(text_config=text_config)
    return minimax_m3_vl.Model(args)


def tiny_nanbeige() -> nn.Module:
    # The layers run twice, each loop with its own caches.
    args = nanbeige.ModelArgs(
        model_type="nanbeige",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-5,
        vocab_size=64,
        num_loops=2,
    )
    return nanbeige.Model(args)


def tiny_nemotron_nas() -> nn.Module:
    # Attention with 2 key-value heads, no attention, a linear layer in place of
    # attention, and attention with 1 key-value head.
    block_configs = [
        {"attention": {"n_heads_in_group": 2}, "ffn": {"ffn_mult": 1.0}},
        {"attention": {"no_op": True}, "ffn": {"ffn_mult": 1.0}},
        {
            "attention": {"replace_with_linear": True},
            "ffn": {"replace_with_linear": True},
        },
        {"attention": {"n_heads_in_group": 4}, "ffn": {"no_op": True}},
    ]
    args = nemotron_nas.ModelArgs(
        model_type="nemotron-nas",
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        rms_norm_eps=1e-5,
        vocab_size=64,
        block_configs=block_configs,
    )
    return nemotron_nas.Model(args)


def tiny_qwen4_exp() -> nn.Module:
    # Layers 0 and 1 are gated deltanets, layer 0 with an n-gram embedding of
    # up to 3-grams (PLE). Past 4 keys, each query of the attention layer 2
    # attends to its best 2 blocks of 2 keys and to its own partial block.
    text_config = {
        "hidden_size": 64,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "vocab_size": 64,
        "rms_norm_eps": 1e-6,
        "full_attention_interval": 3,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "hc_count": 4,
        "hc_lowrank": 16,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 16,
        "indexer_budget": 4,
        "indexer_compress_ratio": 2,
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "ngram_vocab_size_base": 101,
        "ple_embed_dim": 128,
        "ple_layer_ids": [1],
        "eos_token_id": 1,
        "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.25},
    }
    args = qwen4_exp.ModelArgs(model_type="qwen4_exp", text_config=text_config)
    return qwen4_exp.Model(args)


# A tiny model per package, with random weights.
TINY_MODELS: dict[str, Callable[[], nn.Module]] = {
    "afm7": tiny_afm7,
    "deepseek_v32": tiny_deepseek_v32,
    "deepseek_v41": tiny_deepseek_v41,
    "gemma3n": tiny_gemma3n,
    "glm_moe_dsa": tiny_glm_moe_dsa,
    "iquestloopcoder": tiny_iquestloopcoder,
    "llama4": tiny_llama4,
    "longcat_flash": tiny_longcat_flash,
    "longcat_flash_ngram": tiny_longcat_flash_ngram,
    "minimax_m3_vl": tiny_minimax_m3_vl,
    "nanbeige": tiny_nanbeige,
    "nemotron_nas": tiny_nemotron_nas,
    "qwen4_exp": tiny_qwen4_exp,
}

# This group's packages that no tiny model checks yet. A package leaves the set
# when it gets a tiny model above, so the set only shrinks.
NOT_YET_CHECKED: frozenset[str] = frozenset()
