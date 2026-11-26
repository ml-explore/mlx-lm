# Copyright © 2026 Apple Inc.

"""Packages whose caches are more than one cache per layer: chunked attention,
concatenated or shared keys and values, looped layers, sparse-attention
indexers, layers without attention, and models that reach into their caches."""

from typing import Callable

import mlx.nn as nn

from mlx_lm.models import (
    iquestloopcoder,
    longcat_flash,
    longcat_flash_ngram,
    nanbeige,
    nemotron_nas,
)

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


# A tiny model per package, with random weights.
TINY_MODELS: dict[str, Callable[[], nn.Module]] = {
    "iquestloopcoder": tiny_iquestloopcoder,
    "longcat_flash": tiny_longcat_flash,
    "longcat_flash_ngram": tiny_longcat_flash_ngram,
    "nanbeige": tiny_nanbeige,
    "nemotron_nas": tiny_nemotron_nas,
}

# This group's packages that no tiny model checks yet. A package leaves the set
# when it gets a tiny model above, so the set only shrinks.
NOT_YET_CHECKED = frozenset(
    {
        "afm7",
        "deepseek_v32",
        "deepseek_v41",
        "gemma3n",
        "glm_moe_dsa",
        "llama4",
        "minimax_m3_vl",
        "qwen4_exp",
    }
)
