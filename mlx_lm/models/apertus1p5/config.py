# Copyright © 2026 Apple Inc.

from dataclasses import dataclass

from mlx_lm.models.apertus.config import ModelArgs as TextModelArgs
from mlx_lm.models.base import BaseModelArgs

__all__ = [
    "ModelArgs",
]


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    text_config: dict

    def __post_init__(self):
        self.text = TextModelArgs.from_dict(
            {"model_type": self.model_type, **self.text_config}
        )
