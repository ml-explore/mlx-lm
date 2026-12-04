# Copyright © 2026 Apple Inc.

"""Packages without a make_cache of their own, whose layers all keep
full-attention keys and values: llama, and mimo to youtu_llm with the Qwen
vision-language models. full_attention_a has the others."""

from collections.abc import Callable

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models import (
    mimo,
    minicpm,
    minicpm3,
    minimax,
    mixtral,
    nanochat,
    nemotron,
    olmo,
    olmo2,
    olmoe,
    openelm,
    phi,
    phi3,
    phi3small,
    phimoe,
    phixtral,
    plamo,
    qwen,
    qwen2,
    qwen2_moe,
    qwen2_vl,
    qwen3,
    qwen3_moe,
    qwen3_vl,
    seed_oss,
    smollm3,
    stablelm,
    starcoder2,
    talkie,
    telechat3,
    youtu_llm,
)
from tests.test_cache import tiny_llama

# Qwen2's language model, alone and in Qwen2-VL.
QWEN2_CONFIG = {
    "model_type": "qwen2",
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-5,
    "vocab_size": 64,
}

# Qwen3's language model, alone and in Qwen3-VL.
QWEN3_CONFIG = {
    "model_type": "qwen3",
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "rms_norm_eps": 1e-5,
    "vocab_size": 64,
    "max_position_embeddings": 1000,
    "rope_theta": 10000.0,
    "tie_word_embeddings": False,
}

# Qwen3-MoE's language model, alone and in Qwen3-VL: layer 0 dense, layer 1 with
# experts.
QWEN3_MOE_CONFIG = {
    **QWEN3_CONFIG,
    "model_type": "qwen3_moe",
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "decoder_sparse_step": 1,
    "mlp_only_layers": [0],
    "moe_intermediate_size": 32,
    "norm_topk_prob": True,
}


def tiny_mimo() -> nn.Module:
    args = mimo.ModelArgs(
        model_type="mimo",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=64,
    )
    return mimo.Model(args)


def tiny_minicpm() -> nn.Module:
    args = minicpm.ModelArgs(
        model_type="minicpm",
        hidden_size=64,
        dim_model_base=32,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=64,
        scale_depth=1.4,
        scale_emb=2.0,
    )
    return minicpm.Model(args)


def tiny_minicpm3() -> nn.Module:
    # Keys of 16 + 8 dims, values of 16.
    args = minicpm3.ModelArgs(
        model_type="minicpm3",
        hidden_size=64,
        dim_model_base=32,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=4,
        rms_norm_eps=1e-5,
        vocab_size=64,
        q_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        kv_lora_rank=32,
        scale_depth=1.4,
        scale_emb=2.0,
        max_position_embeddings=1000,
        rope_scaling={},
    )
    return minicpm3.Model(args)


def tiny_minimax() -> nn.Module:
    args = minimax.ModelArgs(
        model_type="minimax",
        hidden_size=64,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=1000,
        num_experts_per_tok=2,
        num_local_experts=4,
        shared_intermediate_size=64,
        num_hidden_layers=2,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        rotary_dim=8,
        vocab_size=64,
    )
    return minimax.Model(args)


def tiny_mixtral() -> nn.Module:
    args = mixtral.ModelArgs(
        model_type="mixtral",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=4,
        num_experts_per_tok=2,
    )
    return mixtral.Model(args)


def tiny_nanochat() -> nn.Module:
    args = nanochat.ModelArgs(
        model_type="nanochat",
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        intermediate_size=128,
    )
    return nanochat.Model(args)


def tiny_nemotron() -> nn.Module:
    args = nemotron.ModelArgs(
        model_type="nemotron",
        hidden_size=64,
        hidden_act="relu2",
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        norm_eps=1e-5,
        vocab_size=64,
    )
    return nemotron.Model(args)


def tiny_olmo() -> nn.Module:
    args = olmo.ModelArgs(
        model_type="olmo",
        d_model=64,
        n_layers=2,
        mlp_hidden_size=256,
        n_heads=4,
        vocab_size=64,
        embedding_size=64,
    )
    return olmo.Model(args)


def tiny_olmo2() -> nn.Module:
    args = olmo2.ModelArgs(
        model_type="olmo2",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=64,
    )
    return olmo2.Model(args)


def tiny_olmoe() -> nn.Module:
    args = olmoe.ModelArgs(
        model_type="olmoe",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=64,
        num_experts=4,
        num_experts_per_tok=2,
    )
    return olmoe.Model(args)


def tiny_openelm() -> nn.Module:
    # Each layer has its own head counts.
    args = openelm.ModelArgs(
        model_type="openelm",
        head_dim=16,
        num_transformer_layers=3,
        model_dim=64,
        vocab_size=64,
        ffn_dim_divisor=16,
        num_query_heads=[2, 4, 4],
        num_kv_heads=[1, 2, 4],
        ffn_multipliers=[1.0, 2.0, 2.0],
    )
    return openelm.Model(args)


def tiny_phi() -> nn.Module:
    args = phi.ModelArgs(
        model_type="phi",
        vocab_size=64,
        hidden_size=64,
        num_attention_heads=4,
        num_hidden_layers=2,
        num_key_value_heads=2,
        intermediate_size=128,
    )
    return phi.Model(args)


def tiny_phi3() -> nn.Module:
    args = phi3.ModelArgs(
        model_type="phi3",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=64,
    )
    return phi3.Model(args)


def tiny_phi3small() -> nn.Module:
    # Block-sparse attention in layers 0 and 2, dense in 1 and 3.
    args = phi3small.ModelArgs(
        model_type="phi3small",
        hidden_size=64,
        dense_attention_every_n_layers=2,
        ff_intermediate_size=64,
        gegelu_limit=20.0,
        num_hidden_layers=4,
        num_attention_heads=4,
        layer_norm_epsilon=1e-5,
        vocab_size=64,
        num_key_value_heads=2,
        blocksparse_block_size=32,
    )
    return phi3small.Model(args)


def tiny_phimoe() -> nn.Module:
    args = phimoe.ModelArgs(
        model_type="phimoe",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=4,
        num_experts_per_tok=2,
    )
    return phimoe.Model(args)


def tiny_phixtral() -> nn.Module:
    args = phixtral.ModelArgs(
        model_type="phixtral",
        num_vocab=64,
        model_dim=64,
        num_heads=4,
        num_layers=2,
        rotary_dim=8,
        num_experts_per_tok=2,
        num_local_experts=4,
    )
    return phixtral.Model(args)


def tiny_plamo() -> nn.Module:
    # Two key and value heads, shared by four query heads.
    args = plamo.ModelArgs(
        model_type="plamo",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        n_shared_head=2,
        rms_norm_eps=1e-5,
        vocab_size=64,
    )
    return plamo.Model(args)


def tiny_qwen() -> nn.Module:
    args = qwen.ModelArgs(
        model_type="qwen",
        hidden_size=64,
        num_attention_heads=4,
        num_hidden_layers=2,
        kv_channels=16,
        intermediate_size=256,
        vocab_size=64,
    )
    return qwen.Model(args)


def tiny_qwen2() -> nn.Module:
    return qwen2.Model(qwen2.ModelArgs.from_dict(QWEN2_CONFIG))


def tiny_qwen2_moe() -> nn.Module:
    args = qwen2_moe.ModelArgs(
        model_type="qwen2_moe",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts_per_tok=2,
        num_experts=4,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=64,
        rms_norm_eps=1e-5,
        vocab_size=64,
    )
    return qwen2_moe.Model(args)


def tiny_qwen2_vl() -> nn.Module:
    args = qwen2_vl.ModelArgs(model_type="qwen2_vl", text_config=QWEN2_CONFIG)
    return qwen2_vl.Model(args)


def tiny_qwen3() -> nn.Module:
    return qwen3.Model(qwen3.ModelArgs.from_dict(QWEN3_CONFIG))


def tiny_qwen3_moe() -> nn.Module:
    return qwen3_moe.Model(qwen3_moe.ModelArgs.from_dict(QWEN3_MOE_CONFIG))


def tiny_qwen3_vl() -> nn.Module:
    # With the MoE language model, which runs its pipeline layers.
    args = qwen3_vl.ModelArgs(model_type="qwen3_vl", text_config=QWEN3_MOE_CONFIG)
    return qwen3_vl.Model(args)


def tiny_seed_oss() -> nn.Module:
    args = seed_oss.ModelArgs(
        model_type="seed_oss",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        attention_bias=True,
        rms_norm_eps=1e-5,
        vocab_size=64,
    )
    return seed_oss.Model(args)


def tiny_smollm3() -> nn.Module:
    # Layer 1 has no rope.
    args = smollm3.ModelArgs(
        model_type="smollm3",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=64,
        no_rope_layer_interval=2,
    )
    return smollm3.Model(args)


def tiny_stablelm() -> nn.Module:
    args = stablelm.ModelArgs(
        model_type="stablelm",
        vocab_size=64,
        hidden_size=64,
        num_attention_heads=4,
        num_hidden_layers=2,
        num_key_value_heads=2,
        intermediate_size=128,
        rope_theta=10000.0,
        use_qkv_bias=True,
        partial_rotary_factor=0.25,
        layer_norm_eps=1e-5,
        qk_layernorm=True,
    )
    return stablelm.Model(args)


def tiny_starcoder2() -> nn.Module:
    args = starcoder2.ModelArgs(
        model_type="starcoder2",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
    )
    return starcoder2.Model(args)


def tiny_talkie() -> nn.Module:
    args = talkie.ModelArgs(
        model_type="talkie",
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        head_dim=16,
        intermediate_size=128,
        vocab_size=64,
        max_position_embeddings=1000,
    )
    model = talkie.Model(args)
    # The output projection is zeros until loaded, which would make every logit 0.
    model.lm_head = mx.random.normal(model.lm_head.shape, scale=args.hidden_size**-0.5)
    return model


def tiny_telechat3() -> nn.Module:
    args = telechat3.ModelArgs(
        model_type="telechat3",
        hidden_size=64,
        intermediate_size=128,
        max_position_embeddings=1000,
        num_attention_heads=4,
        num_hidden_layers=2,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-5,
        vocab_size=64,
        rope_theta=10000.0,
    )
    return telechat3.Model(args)


def tiny_youtu_llm() -> nn.Module:
    # Keys of 16 + 8 dims, values of 16.
    args = youtu_llm.ModelArgs(
        model_type="youtu_llm",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        kv_lora_rank=32,
        q_lora_rank=32,
        qk_rope_head_dim=8,
        v_head_dim=16,
        qk_nope_head_dim=16,
        max_position_embeddings=1000,
    )
    return youtu_llm.Model(args)


# A tiny model per package, with random weights.
TINY_MODELS: dict[str, Callable[[], nn.Module]] = {
    "llama": tiny_llama,
    "mimo": tiny_mimo,
    "minicpm": tiny_minicpm,
    "minicpm3": tiny_minicpm3,
    "minimax": tiny_minimax,
    "mixtral": tiny_mixtral,
    "nanochat": tiny_nanochat,
    "nemotron": tiny_nemotron,
    "olmo": tiny_olmo,
    "olmo2": tiny_olmo2,
    "olmoe": tiny_olmoe,
    "openelm": tiny_openelm,
    "phi": tiny_phi,
    "phi3": tiny_phi3,
    "phi3small": tiny_phi3small,
    "phimoe": tiny_phimoe,
    "phixtral": tiny_phixtral,
    "plamo": tiny_plamo,
    "qwen": tiny_qwen,
    "qwen2": tiny_qwen2,
    "qwen2_moe": tiny_qwen2_moe,
    "qwen2_vl": tiny_qwen2_vl,
    "qwen3": tiny_qwen3,
    "qwen3_moe": tiny_qwen3_moe,
    "qwen3_vl": tiny_qwen3_vl,
    "seed_oss": tiny_seed_oss,
    "smollm3": tiny_smollm3,
    "stablelm": tiny_stablelm,
    "starcoder2": tiny_starcoder2,
    "talkie": tiny_talkie,
    "telechat3": tiny_telechat3,
    "youtu_llm": tiny_youtu_llm,
}

# This group's packages that no tiny model checks yet. A package leaves the set
# when it gets a tiny model above, so the set only shrinks.
NOT_YET_CHECKED: frozenset[str] = frozenset()
