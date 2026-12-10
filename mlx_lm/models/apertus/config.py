# Copyright © 2023 Apple Inc.

from dataclasses import dataclass
from typing import Dict, Optional, Union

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
    mlp_bias: bool
    num_attention_heads: int
    attention_bias: bool
    rms_norm_eps: float
    vocab_size: int
    num_key_value_heads: int
    max_position_embeddings: int
    post_norm: bool
    qk_norm: bool
    tie_word_embeddings: bool
    rope_theta: Optional[float] = None
    rope_traditional: bool = False
    rope_scaling: Optional[Dict[str, Union[float, str]]] = None
    # Apertus 1.5 stores rope_theta and rope_scaling together in one dict.
    rope_parameters: Optional[Dict[str, Union[float, str]]] = None
    # Apertus 1.5 embeds more tokens (image and audio codes) than it can
    # generate: its output layer covers only the first output_vocab_size.
    output_vocab_size: Optional[int] = None

    def __post_init__(self):
        if self.rope_parameters is not None:
            self.rope_theta = self.rope_parameters.get("rope_theta", self.rope_theta)
            if self.rope_scaling is None:
                self.rope_scaling = self.rope_parameters
        if self.rope_theta is None:
            raise ValueError(
                "Apertus config has neither rope_theta nor rope_parameters"
            )
        if self.output_vocab_size is None:
            self.output_vocab_size = self.vocab_size
