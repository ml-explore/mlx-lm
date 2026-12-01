# Copyright © 2025 Apple Inc.

from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.gemma4 import checkpoint
from mlx_lm.models.gemma4.config import ModelArgs
from mlx_lm.models.gemma4_text.model import (
    Gemma4TextModel,
    check_shardable,
    logit_softcap,
    make_cache,
    moe_quant_predicate,
    shard_layers,
)

__all__ = [
    "Gemma4Model",
    "Model",
]


class Gemma4Model(nn.Module):
    """Puts the language model at model.language_model, as the checkpoint names it."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.language_model = Gemma4TextModel(args.text)

    # mlx_lm.utils pipelines model.model with these.
    @property
    def layers(self):
        return self.language_model.layers

    @property
    def start_idx(self):
        return self.language_model.start_idx

    @property
    def end_idx(self):
        return self.language_model.end_idx

    def pipeline(self, group, split=None):
        self.language_model.pipeline(group, split)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Gemma4Model(args)
        if not args.text.tie_word_embeddings:
            self.lm_head = nn.Linear(
                args.text.hidden_size, args.text.vocab_size, bias=False
            )

    def __call__(
        self,
        inputs: mx.array,
        cache=None,
        input_embeddings: Optional[mx.array] = None,
        per_layer_inputs: Optional[mx.array] = None,
    ):
        language_model = self.model.language_model
        out = language_model(
            inputs,
            cache=cache,
            input_embeddings=input_embeddings,
            per_layer_inputs=per_layer_inputs,
        )
        if self.args.text.tie_word_embeddings:
            out = language_model.embed_tokens.as_linear(out)
        else:
            out = self.lm_head(out)
        softcap = self.args.text.final_logit_softcapping
        if softcap is not None:
            out = logit_softcap(softcap, out)
        return out

    def sanitize(self, weights):
        return checkpoint.sanitize(self, weights)

    @property
    def quant_predicate(self):
        return moe_quant_predicate

    @property
    def layers(self):
        return self.model.language_model.pipeline_layers

    def shard(self, group: Optional[mx.distributed.Group] = None):
        group = group or mx.distributed.init()
        check_shardable(self.args.text, group)
        shard_layers(self.model.language_model.layers, group)

    def make_cache(self):
        language_model = self.model.language_model
        return make_cache(
            self.args.text, language_model.start_idx, language_model.end_idx
        )
