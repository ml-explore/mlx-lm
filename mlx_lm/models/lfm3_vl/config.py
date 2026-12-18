# Copyright © 2026 Apple Inc.

from dataclasses import dataclass

from mlx_lm.models.base import BaseModelArgs
from mlx_lm.models.lfm3.config import ModelArgs as TextModelArgs

__all__ = [
    "ModelArgs",
]


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    text_config: dict
    tie_word_embeddings: bool = True

    def __post_init__(self):
        # HF checkpoints can keep tie_word_embeddings at the top level.
        self.text = TextModelArgs.from_dict(
            {
                "model_type": self.model_type,
                "tie_word_embeddings": self.tie_word_embeddings,
                **self.text_config,
            }
        )

    @classmethod
    def from_dict(cls, params):
        if "text_config" not in params:
            return cls(model_type=params["model_type"], text_config=params)
        return super().from_dict(params)
