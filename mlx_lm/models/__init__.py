# Copyright © 2024 Apple Inc.

from typing import Any

__all__ = [
    "MODEL_ARCHITECTURE_REMAPPING",
    "MODEL_REMAPPING",
    "lookup_name",
    "model_package",
]

# TODO: Make these tables read-only. Code outside mlx-lm still changes them.
# Keys are lookup names: lower case, with _ for -.
MODEL_ARCHITECTURE_REMAPPING = {
    # Ling-3.x reuses Ling-2.6's model type.
    ("bailing_hybrid", "BailingMoeV3ForCausalLM"): "bailing_moe_v3",
}

MODEL_REMAPPING = {
    "mistral": "llama",
    "llava": "mistral3",
    "pixtral": "mistral3",
    "phi_msft": "phixtral",
    "falcon_mamba": "mamba",
    "joyai_llm_flash": "deepseek_v3",
    "kimi_k2": "deepseek_v3",
    "qwen2_5_vl": "qwen2_vl",
    "minimax_m2": "minimax",
    "iquestcoder": "llama",
    "xverse": "llama",
    "gemma4_unified": "gemma4",  # encoder-free multimodal variant; vision/audio weights stripped by sanitize()
    "deepseek_v41_text": "deepseek_v41",
    "apertus1p5_text": "apertus",
    "qwen3_5_moe": "qwen3_5",
    "qwen3_vl_moe": "qwen3_vl",
    "solar_open": "glm4_moe",
    "inkling2_loop": "inkling2",
}


def model_package(config: dict[str, Any]) -> str:
    """The name of a configuration's model: a built-in package or a plug-in's entry."""
    model_type = lookup_name(config["model_type"])
    architectures = config.get("architectures") or ()
    if isinstance(architectures, str):
        architectures = (architectures,)
    for architecture in architectures:
        if (model_type, architecture) in MODEL_ARCHITECTURE_REMAPPING:
            return MODEL_ARCHITECTURE_REMAPPING[model_type, architecture]
    return MODEL_REMAPPING.get(model_type, model_type)


def lookup_name(name: str) -> str:
    """``name`` in lower case, with ``_`` for ``-``."""
    return name.lower().replace("-", "_")
