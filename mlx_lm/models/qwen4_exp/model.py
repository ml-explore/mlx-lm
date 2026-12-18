# Copyright © 2026 Apple Inc.

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.common import splice
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.qwen4_exp import checkpoint
from mlx_lm.models.qwen4_exp.config import ModelArgs, TextArgs, VisionArgs
from mlx_lm.models.qwen4_exp.layers import (
    DecoderLayer,
    GatedResidual,
    image_positions,
)
from mlx_lm.models.qwen4_exp.vision import VisionModel

__all__ = [
    "Model",
    "Qwen4ExpModel",
]


def _image_deltas(
    ids: np.ndarray, grids: list[tuple[int, int]], token_id: int
) -> np.ndarray:
    """The position minus the index of each token, as get_rope_index in HF."""
    deltas = np.zeros((ids.size, 3), dtype=np.int32)
    is_image = ids == token_id
    starts = np.flatnonzero(is_image & ~np.concatenate([[False], is_image[:-1]]))
    if len(starts) != len(grids):
        raise ValueError(f"The prompt has {len(starts)} images, not {len(grids)}.")
    shift = end = 0
    for start, (gh, gw) in zip(starts, grids):
        deltas[end:start] = shift
        rows, cols = np.divmod(np.arange(gh * gw), gw)
        pos = start + shift
        end = start + gh * gw
        deltas[start:end] = (
            pos
            + np.stack([0 * rows, rows, cols], axis=-1)
            - np.arange(start, end)[:, None]
        )
        shift = pos + max(gh, gw) - end
    deltas[end:] = shift
    return deltas


@dataclass
class _ImagePrompt:
    """The deltas from `embed_inputs`, taken by the next prefill calls."""

    deltas: mx.array
    start: int = 0
    carry: Any = 0


class Qwen4ExpModel(nn.Module):
    def __init__(self, args: TextArgs, vision: VisionArgs | None = None):
        super().__init__()
        self.hc = args.hc_count
        self.block = args.indexer_compress_ratio
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            DecoderLayer(args, layer_idx=i) for i in range(args.num_hidden_layers)
        ]
        # No final norm: the mixer normalizes the streams before it merges them.
        self.hyper_connection_mixer = GatedResidual(args, use_combine=False)
        self.first_attention = args.layer_types.index("full_attention")
        self.first_linear = args.layer_types.index("linear_attention")
        if vision is not None:
            self.vision_tower = VisionModel(vision)

    def __call__(
        self,
        ids: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
        deltas: mx.array | None = None,
    ) -> mx.array:
        h = self.embed_tokens(ids) if input_embeddings is None else input_embeddings
        if cache is None:
            cache = [None] * len(self.layers)

        # Each kind of layer shares the mask of its first layer.
        attn_cache = cache[self.first_attention]
        mask = create_attention_mask(
            h, cache=attn_cache[0] if attn_cache is not None else None
        )
        # The deltanet and PLE must skip the padding.
        conv_mask = create_ssm_mask(h, cache=cache[self.first_linear])
        positions = image_positions(
            deltas,
            self.position_state(cache),
            attn_cache[0].offset if attn_cache is not None else 0,
            length=h.shape[1],
            block=self.block,
        )

        h = mx.tile(h, (1, 1, self.hc))
        for layer, c in zip(self.layers, cache, strict=True):
            h = layer(
                h, mask=mask, conv_mask=conv_mask, cache=c, ids=ids, positions=positions
            )
        return self.hyper_connection_mixer(h)

    def position_state(self, cache: list[Any] | None) -> ArraysCache | None:
        if cache is None or cache[self.first_attention] is None:
            return None
        if "vision_tower" not in self:
            return None
        return cache[self.first_attention][2]


class Model(nn.Module):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Qwen4ExpModel(args.text, args.vision)
        if not args.text.tie_word_embeddings:
            self.lm_head = nn.Linear(
                args.text.hidden_size, args.text.vocab_size, bias=False
            )
        self._image_prompt = None

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
    ) -> mx.array:
        deltas = None
        if input_embeddings is not None and self._image_prompt is not None:
            deltas = self._take_deltas(input_embeddings.shape[1], cache)
        out = self.model(inputs, cache, input_embeddings, deltas)
        if self.args.text.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)

    def _take_deltas(self, n: int, cache: list[Any] | None) -> mx.array:
        prompt = self._image_prompt
        if prompt.start == 0:
            # Continue from the positions in the cache.
            state = self.model.position_state(cache)
            if state is not None and state[0] is not None:
                prompt.carry = state[0][:, -1].max(axis=-1)[:, None, None]
        deltas = prompt.deltas[None, prompt.start : prompt.start + n] + prompt.carry
        prompt.start += n
        if prompt.start >= prompt.deltas.shape[0]:
            self._image_prompt = None
        return deltas

    def embed_inputs(
        self,
        inputs: mx.array,
        *,
        pixel_values: mx.array | list[mx.array] | None = None,
    ) -> mx.array:
        """Embeds the image rows; the next prefill calls take their positions."""
        self._image_prompt = None
        h = self.model.embed_tokens(inputs)
        if pixel_values is None:
            return h
        if isinstance(pixel_values, mx.array) and pixel_values.ndim == 3:
            pixel_values = [pixel_values]
        tower = self.model.vision_tower
        rows = mx.concatenate([tower(p) for p in pixel_values])
        h = splice(h, inputs, rows=rows, token_id=self.args.image_token_id)
        unit = tower.patch_size * tower.merge
        grids = [(p.shape[1] // unit, p.shape[2] // unit) for p in pixel_values]
        ids = np.array(inputs).reshape(-1)
        deltas = _image_deltas(ids, grids, self.args.image_token_id)
        self._image_prompt = _ImagePrompt(mx.array(deltas))
        return h

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return checkpoint.sanitize(self, weights)

    @property
    def quant_predicate(self) -> Callable[[str, nn.Module], bool]:
        def predicate(path: str, _: nn.Module) -> bool:
            # The MoE router and the vision tower are not quantized.
            return not path.endswith("mlp.gate") and "vision_tower" not in path

        return predicate

    @property
    def layers(self) -> list[DecoderLayer]:
        return self.model.layers

    def make_cache(self) -> list[Any]:
        caches = []
        for i, layer in enumerate(self.layers):
            if layer.layer_type == "full_attention":
                c = [KVCache(), KVCache()]
                if i == self.model.first_attention and "vision_tower" in self.model:
                    c.append(ArraysCache(1))
                caches.append(CacheList(*c))
            else:
                # The deltanet conv and recurrent state; a PLE layer adds its
                # conv state and n-gram context.
                caches.append(ArraysCache(2 if layer.ple is None else 4))
        return caches
