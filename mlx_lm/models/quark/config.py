# Copyright © 2026 Apple Inc.

from dataclasses import dataclass

from mlx_lm.models.base import BaseModelArgs

__all__ = [
    "ModelArgs",
]


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "quark"
    vocab_size: int = 49152
    d_model: int = 1152
    n_prelude: int = 4
    n_core: int = 8
    n_coda: int = 4
    n_head: int = 18
    n_kv_head: int = 6
    attn_every: int = 3
    attn_indexing: str = "global"
    slot_ram_slots: int = 16
    slot_conv_kernel: int = 4
    slot_chunk_size: int = 64
    d_ff_outer: int = 2816
    d_core_shared: int = 1024
    n_rooms: int = 4
    n_benches_per_room: int = 4
    d_bench: int = 256
    context_ema_decay: float = 0.9
    dynamic_layer_gate: bool = True
    max_loops: int = 4
    default_loops: int = 3
    loop_valve_init: float = 0.0
    rms_eps: float = 1e-5
    tie_embeddings: bool = True
    tie_word_embeddings: bool | None = None

    def __post_init__(self):
        if self.tie_word_embeddings is None:
            self.tie_word_embeddings = bool(self.tie_embeddings)
        else:
            self.tie_embeddings = bool(self.tie_word_embeddings)
