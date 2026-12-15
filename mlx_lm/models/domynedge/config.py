# Copyright © 2026 Apple Inc.

from dataclasses import dataclass
from typing import List, Optional

from mlx_lm.models.base import BaseModelArgs

__all__ = [
    "ModelArgs",
]


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    hidden_size: int
    num_hidden_layers: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float
    vocab_size: int
    head_sizes: List[int]
    layer_types: List[str]
    position_layers: List[str]
    sliding_window: Optional[int] = 1025
    attention_bias: bool = False
    tie_word_embeddings: bool = True
    rope_theta: Optional[float] = None
    rope_parameters: Optional[dict] = None

    def __post_init__(self):
        if self.rope_theta is None:
            params = self.rope_parameters or {}
            self.rope_theta = params.get("rope_theta", 10000.0)
        for name in ("head_sizes", "layer_types", "position_layers"):
            if len(getattr(self, name)) != self.num_hidden_layers:
                raise ValueError(f"Length of {name} must be num_hidden_layers.")
        if not set(self.position_layers) <= {"rope", "nope"}:
            raise ValueError("position_layers must be 'rope' or 'nope'.")
        if not set(self.layer_types) <= {"full_attention", "sliding_attention"}:
            raise ValueError(
                "layer_types must be 'full_attention' or 'sliding_attention'."
            )
        if "sliding_attention" in self.layer_types and self.sliding_window is None:
            raise ValueError("sliding_window is required for sliding layers.")
        # The reference uses one RoPE dimension for all RoPE layers.
        rope_dims = {
            hs for hs, pl in zip(self.head_sizes, self.position_layers) if pl == "rope"
        }
        if len(rope_dims) > 1:
            raise ValueError("All RoPE layers must have the same head size.")
