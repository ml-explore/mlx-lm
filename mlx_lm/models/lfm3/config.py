# Copyright © 2026 Apple Inc.

from dataclasses import dataclass
from typing import Any

from mlx_lm.models.base import BaseModelArgs

__all__ = [
    "ModelArgs",
]


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    max_position_embeddings: int
    norm_eps: float
    conv_bias: bool
    conv_L_cache: int
    layer_types: list[str]
    rope_parameters: dict[str, dict[str, Any]]
    head_dim: int | None = None
    sliding_window: int | None = None
    use_sandwich_norm: bool = True
    tie_word_embeddings: bool = True

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        # LFM3's "default" partial RoPE is proportional (full-head frequencies, zero tail).
        self.rope_parameters = {
            layer_type: (
                {**params, "rope_type": "proportional"}
                if params.get("partial_rotary_factor", 1.0) < 1.0
                and params.get("rope_type", "default") == "default"
                else params
            )
            for layer_type, params in self.rope_parameters.items()
        }
