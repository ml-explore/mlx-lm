# Copyright © 2026 Apple Inc.

"""Generic, config-driven Hadamard-rotated linear layers.

A checkpoint can request these layers from its ``config.json`` instead of
shipping a per-model ``model_file``::

    "hadamard": {
      "format": "macaq-hadamard-mxfp4-w4a16",
      "format_version": 1,
      "modules": {"layers.0.self_attn.q_proj": {"block": 32}}
    }

Each named module must be a plain ``nn.Linear`` without bias in the base
architecture. Stored weights are the MXFP4 codes of the rotated matrix
``(W / t) @ B``; inference applies ``x * t`` and the matching blockwise
Hadamard transform before the stock quantized matmul. Because the transform
is folded into the matmul input, the base model's residual stream needs no
changes and the same layer works across model families.

The legacy ``macaq`` section emitted by ``macaq-mlx`` is accepted unchanged,
so existing checkpoints load without ``trust_remote_code=True``.
"""

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten

FORMAT = "macaq-hadamard-mxfp4-w4a16"
FORMAT_VERSION = 1

_INTEGER_SCALES = ("mxfp4", "nvfp4", "mxfp8")


class HadamardLinear(nn.Module):
    """A packed linear whose input axis carries a blockwise Hadamard rotation."""

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        block: int = 32,
        bits: int = 4,
        group_size: int | None = None,
        mode: str = "mxfp4",
        scale: bool = True,
        rotate: bool = True,
    ):
        super().__init__()
        group_size = group_size or block
        if block <= 0 or group_size <= 0:
            raise ValueError("Hadamard block and group size must be positive")
        if input_dims % block:
            raise ValueError(f"input dimension {input_dims} not divisible by {block}")
        if input_dims % group_size:
            raise ValueError(
                f"input dimension {input_dims} not divisible by group {group_size}"
            )
        if mode not in _INTEGER_SCALES and mode != "affine":
            raise ValueError(f"unsupported Hadamard quantization mode {mode!r}")

        self.block = int(block)
        self.group_size = int(group_size)
        self.bits = int(bits)
        self.mode = mode
        self.rotate = bool(rotate)
        self.weight = mx.zeros((output_dims, input_dims * bits // 32), dtype=mx.uint32)
        scale_dtype = mx.uint8 if mode in _INTEGER_SCALES else mx.float16
        self.scales = mx.zeros(
            (output_dims, input_dims // group_size), dtype=scale_dtype
        )
        if mode == "affine":
            self.biases = mx.zeros_like(self.scales)
        if scale:
            self.t = mx.ones((input_dims,), dtype=mx.bfloat16)

    def __call__(self, x):
        if "t" in self:
            x = x * self.t.astype(x.dtype)
        if self.rotate:
            shape = x.shape
            x = mx.hadamard_transform(
                x.reshape(*shape[:-1], shape[-1] // self.block, self.block)
            ).reshape(shape)
        kwargs = {}
        if self.mode == "affine":
            kwargs["biases"] = self.biases
        return mx.quantized_matmul(
            x,
            self.weight,
            self.scales,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            **kwargs,
        )


def hadamard_config(config: dict) -> dict | None:
    """Return the Hadamard metadata in ``config``, or ``None``."""
    meta = config.get("hadamard", config.get("macaq"))
    if not isinstance(meta, dict):
        return None
    return meta


def is_supported_config(config: dict) -> bool:
    """Whether ``config`` describes a Hadamard pack this loader understands."""
    meta = hadamard_config(config)
    return bool(
        meta
        and meta.get("format") == FORMAT
        and int(meta.get("format_version", FORMAT_VERSION)) <= FORMAT_VERSION
        and isinstance(meta.get("modules"), dict)
        and meta["modules"]
    )


def apply_hadamard(model: nn.Module, config: dict) -> nn.Module:
    """Replace the linear modules named in ``config`` with Hadamard layers."""
    meta = hadamard_config(config)
    if meta is None:
        return model
    if meta.get("format") != FORMAT:
        raise ValueError(f"unsupported Hadamard format {meta.get('format')!r}")
    if int(meta.get("format_version", FORMAT_VERSION)) > FORMAT_VERSION:
        raise ValueError("config requires a newer Hadamard loader")

    modules = meta.get("modules")
    if not isinstance(modules, dict) or not modules:
        raise ValueError("Hadamard config has no module manifest")

    named = dict(model.named_modules())
    replacements = []
    for path, spec in modules.items():
        module = named.get(path)
        if module is None or not isinstance(module, nn.Linear):
            raise ValueError(f"Hadamard module {path!r} is not a Linear in this model")
        linear: nn.Linear = module
        if getattr(linear, "bias", None) is not None:
            raise ValueError(
                f"Hadamard module {path!r} has a bias, which is unsupported"
            )
        spec = dict(spec) if isinstance(spec, dict) else {}
        input_dims = int(linear.weight.shape[1])
        output_dims = int(linear.weight.shape[0])
        replacements.append(
            (
                path,
                HadamardLinear(
                    input_dims,
                    output_dims,
                    block=int(spec.get("block", 32)),
                    bits=int(spec.get("bits", 4)),
                    group_size=spec.get("group_size"),
                    mode=spec.get("mode", "mxfp4"),
                    scale=bool(spec.get("scale", True)),
                    rotate=bool(spec.get("rotate", True)),
                ),
            )
        )
    model.update_modules(tree_unflatten(replacements))
    return model
