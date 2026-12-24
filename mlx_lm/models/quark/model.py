# Copyright © 2026 Apple Inc.

from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.quark import checkpoint
from mlx_lm.models.quark.config import ModelArgs
from mlx_lm.models.quark.layers import QuarkLayer, causal_context_ema

__all__ = [
    "Model",
]


def _make_mixer_cache(layer: QuarkLayer):
    return KVCache() if layer.use_attention else ArraysCache(size=2)


class Model(nn.Module):
    model_args = ModelArgs

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        use_global = args.attn_indexing.strip().lower() == "global"

        def is_attn(offset: int, idx: int) -> bool:
            pos = (offset + idx) if use_global else idx
            return ((pos + 1) % args.attn_every) == 0

        self.embed = nn.Embedding(args.vocab_size, args.d_model)
        self.prelude = [
            QuarkLayer(
                args,
                use_attention=is_attn(0, i),
                modular_ffn=False,
                dynamic_layer_gate=False,
            )
            for i in range(args.n_prelude)
        ]
        self.core = [
            QuarkLayer(
                args,
                use_attention=is_attn(args.n_prelude, i),
                modular_ffn=True,
                dynamic_layer_gate=args.dynamic_layer_gate,
            )
            for i in range(args.n_core)
        ]

        self.loop_step_embed = nn.Embedding(max(8, args.max_loops + 2), args.d_model)
        self.loop_inject_proj = nn.Linear(2 * args.d_model, args.d_model, bias=False)
        self.loop_norm = nn.RMSNorm(args.d_model, eps=args.rms_eps)
        self.loop_valves = mx.full(
            (max(1, args.max_loops + 1),),
            float(args.loop_valve_init),
            dtype=mx.float32,
        )

        self.coda = [
            QuarkLayer(
                args,
                use_attention=is_attn(args.n_prelude + args.n_core, i),
                modular_ffn=False,
                dynamic_layer_gate=False,
            )
            for i in range(args.n_coda)
        ]
        self.final_norm = nn.RMSNorm(args.d_model, eps=args.rms_eps)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.d_model, args.vocab_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
    ) -> mx.array:
        x = self.embed(inputs)
        n_pre = len(self.prelude)
        n_core = len(self.core)
        k_runs = max(1, min(self.args.default_loops, self.args.max_loops + 2))

        if cache is None:
            pre_cache = [None] * n_pre
            core_cache = [None] * n_core
            coda_cache = [None] * len(self.coda)
        else:
            pre_cache = cache[:n_pre]
            core_cache = cache[n_pre : n_pre + n_core]
            coda_cache = cache[n_pre + n_core :]

        outer_attn_ref = next(
            (
                c
                for l, c in zip(self.prelude + self.coda, pre_cache + coda_cache)
                if l.use_attention and c is not None
            ),
            None,
        )
        outer_ssm_ref = next(
            (
                c
                for l, c in zip(self.prelude + self.coda, pre_cache + coda_cache)
                if not l.use_attention and c is not None
            ),
            None,
        )
        outer_attn_mask = create_attention_mask(x, outer_attn_ref)
        outer_ssm_mask = create_ssm_mask(x, outer_ssm_ref)

        for layer, c in zip(self.prelude, pre_cache):
            mask = outer_attn_mask if layer.use_attention else outer_ssm_mask
            x = layer(x, mask=mask, cache=c)

        h_prelude = x
        h_cur = h_prelude

        for k in range(k_runs):
            step_e = (
                self.loop_step_embed.weight[k].reshape(1, 1, -1).astype(h_cur.dtype)
            )
            if k == 0:
                xk = h_cur + step_e
            else:
                fused = self.loop_inject_proj(
                    mx.concatenate([h_prelude, h_cur], axis=-1)
                )
                xk = self.loop_norm(h_cur + fused) + step_e

            ema_c = core_cache[0][k] if core_cache[0] is not None else None
            loop_ssm_mask = create_ssm_mask(xk, ema_c)
            ctx_ema = causal_context_ema(
                xk,
                decay=self.args.context_ema_decay,
                cache=ema_c,
                mask=loop_ssm_mask,
            )

            loop_attn_ref = next(
                (
                    (core_cache[0][k_runs + k] if i == 0 else core_cache[i][k])
                    for i, l in enumerate(self.core)
                    if l.use_attention and core_cache[i] is not None
                ),
                None,
            )
            loop_attn_mask = create_attention_mask(xk, loop_attn_ref)

            for i, layer in enumerate(self.core):
                if core_cache[i] is None:
                    c_lk = None
                elif i == 0:
                    c_lk = core_cache[0][k_runs + k]
                else:
                    c_lk = core_cache[i][k]
                mask = loop_attn_mask if layer.use_attention else loop_ssm_mask
                xk = layer(xk, mask=mask, cache=c_lk, ctx_ema=ctx_ema)

            if k >= 1:
                valve = mx.tanh(self.loop_valves[k - 1].astype(mx.float32)).astype(
                    h_cur.dtype
                )
                h_cur = h_cur + valve * (xk - h_cur)
            else:
                h_cur = xk

        h_out = h_cur
        for layer, c in zip(self.coda, coda_cache):
            mask = outer_attn_mask if layer.use_attention else outer_ssm_mask
            h_out = layer(h_out, mask=mask, cache=c)

        h_out = self.final_norm(h_out)
        if self.args.tie_word_embeddings:
            return self.embed.as_linear(h_out)
        return self.lm_head(h_out)

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return checkpoint.sanitize(self, weights)

    @property
    def cast_predicate(self):
        def predicate(k: str) -> bool:
            return not (k == "loop_valves" or k.endswith(".layer_res_scale"))

        return predicate

    @property
    def quant_predicate(self):
        def predicate(path: str, module: nn.Module) -> bool:
            if not hasattr(module, "to_quantized"):
                return False
            if path.endswith(
                ("room_gate", "bench_gate", "layer_gate_proj", "loop_step_embed")
            ):
                return False
            weight = getattr(module, "weight", None)
            if weight is not None and weight.shape[-1] < 64:
                return False
            return True

        return predicate

    @property
    def layers(self) -> list[QuarkLayer]:
        return self.prelude + self.core + self.coda

    def make_cache(self) -> list[Any]:
        k_runs = max(1, min(self.args.default_loops, self.args.max_loops + 2))
        caches: list[Any] = [_make_mixer_cache(l) for l in self.prelude]
        for i, layer in enumerate(self.core):
            if i == 0:
                caches.append(
                    CacheList(
                        *(ArraysCache(size=1) for _ in range(k_runs)),
                        *(_make_mixer_cache(layer) for _ in range(k_runs)),
                    )
                )
            else:
                caches.append(
                    CacheList(*(_make_mixer_cache(layer) for _ in range(k_runs)))
                )
        caches.extend(_make_mixer_cache(l) for l in self.coda)
        return caches
