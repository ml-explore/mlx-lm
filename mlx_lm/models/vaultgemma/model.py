# Copyright © 2026 Apple Inc.

from mlx_lm.models.gemma2 import model as gemma2
from mlx_lm.models.vaultgemma.config import ModelArgs
from mlx_lm.models.vaultgemma.layers import TransformerBlock

__all__ = [
    "Model",
]


class Model(gemma2.Model):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__(args)
        self.model.layers = [
            TransformerBlock(args=args) for _ in range(args.num_hidden_layers)
        ]
