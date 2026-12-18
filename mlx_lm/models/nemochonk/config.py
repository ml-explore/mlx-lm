# Copyright © 2026 Apple Inc.

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from mlx_lm.models.base import BaseModelArgs

__all__ = [
    "ModelArgs",
]


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "nemochonk"
    vocab_size: int = 262144
    hidden_size: int = 3072
    intermediate_size: int = 12288
    num_hidden_layers: int = 72
    num_attention_heads: int = 16
    num_key_value_heads: int = 1
    head_dim: int = 256
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 1048576
    tie_word_embeddings: bool = False
    hybrid_layer_pattern: str = (
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    )
    squared_relu_tanh_clamp_scale: float = 16.0
    unemb_logits_in_fp32: bool = True

    gdp: Dict[str, Any] = field(default_factory=dict)
    dsa: Dict[str, Any] = field(default_factory=dict)
    moe: Dict[str, Any] = field(default_factory=dict)
    residual: Dict[str, Any] = field(default_factory=dict)

    # Mistral params.json aliases
    dim: Optional[int] = None
    hidden_dim: Optional[int] = None
    n_layers: Optional[int] = None
    n_heads: Optional[int] = None
    n_kv_heads: Optional[int] = None
    norm_eps: Optional[float] = None
    tied_embeddings: Optional[bool] = None

    blocks: List[str] = field(default_factory=list)

    def __post_init__(self):
        if self.dim is not None:
            self.hidden_size = self.dim
        if self.hidden_dim is not None:
            self.intermediate_size = self.hidden_dim
        if self.n_layers is not None:
            self.num_hidden_layers = self.n_layers
        if self.n_heads is not None:
            self.num_attention_heads = self.n_heads
        if self.n_kv_heads is not None:
            self.num_key_value_heads = self.n_kv_heads
        if self.norm_eps is not None:
            self.rms_norm_eps = self.norm_eps
        if self.tied_embeddings is not None:
            self.tie_word_embeddings = self.tied_embeddings

        self.blocks = re.findall(r"[M*][-E]?", self.hybrid_layer_pattern)
        if "".join(self.blocks) != self.hybrid_layer_pattern:
            raise ValueError(
                f"Invalid hybrid_layer_pattern: {self.hybrid_layer_pattern!r}"
            )

        gdp = self.gdp or {}
        self.gdp_n_qk_heads: int = gdp.get("n_qk_heads", 24)
        self.gdp_n_v_heads: int = gdp.get("n_v_heads", 24)
        self.gdp_qk_head_dim: int = gdp.get("qk_head_dim", 128)
        self.gdp_v_head_dim: int = gdp.get("v_head_dim", 64)
        self.gdp_conv_kernel_size: int = gdp.get("conv_kernel_size", 4)
        self.gdp_num_householder: int = gdp.get("num_householder", 3)
        decay = gdp.get("decay") or {}
        self.gdp_decay_lower_bound: Optional[float] = decay.get("lower_bound")

        dsa = self.dsa or {}
        self.dsa_topk: int = dsa.get("topk", 2048)
        self.dsa_n_heads: int = dsa.get("n_heads", 4)
        self.dsa_head_dim: int = dsa.get("head_dim", 128)
        self.dsa_norm_eps: float = dsa.get("norm_eps", 1e-6)

        moe = self.moe or {}
        self.moe_num_experts: int = moe.get("num_experts", 512)
        self.moe_num_experts_per_tok: int = moe.get("num_experts_per_tok", 10)
        self.moe_routed_scale: float = moe.get("routed_scale", 3.16)
        self.moe_expert_hidden_dim: int = moe.get("expert_hidden_dim", 4096)
        self.moe_expert_latent_dim: int = moe.get("expert_latent_dim", 768)
        self.moe_renorm_strategy: str = moe.get(
            "renorm_strategy", "NORMALIZED_SIGMOID"
        )
        self.moe_router_bias_space: str = moe.get("router_bias_space", "score")

        wr = (self.residual or {}).get("wide_residual") or {}
        self.num_residuals: int = wr.get("num_residuals", 3)
        retention = wr.get("retention") or {}
        self.max_forget: float = retention.get("max_forget", 0.1)
