# Copyright © 2023 Apple Inc.

import argparse
import copy
import glob
import importlib
import inspect
import json
import math
import os
import re
import resource
import shutil
import warnings
from decimal import Decimal
from pathlib import Path
from textwrap import dedent
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Tuple,
    Type,
    Union,
)

import mlx.core as mx
import mlx.nn as nn

if os.getenv("MLXLM_USE_MODELSCOPE", "False").lower() == "true":
    try:
        from modelscope import snapshot_download
    except ImportError as e:
        raise ImportError("Run `pip install modelscope` to use ModelScope.") from e
else:
    from huggingface_hub import snapshot_download

# For large models with lots of files
resource.setrlimit(resource.RLIMIT_NOFILE, (2048, 4096))

from mlx.utils import tree_flatten, tree_map, tree_reduce, tree_unflatten

# Local imports
from .tokenizer_utils import TokenizerWrapper
from .tokenizer_utils import load as _load_tokenizer

# Constants
MODEL_REMAPPING = {
    "mistral": "llama",
    "llava": "mistral3",
    "pixtral": "mistral3",
    "phi-msft": "phixtral",
    "falcon_mamba": "mamba",
    "joyai_llm_flash": "deepseek_v3",
    "kimi_k2": "deepseek_v3",
    "qwen2_5_vl": "qwen2_vl",
    "minimax_m2": "minimax",
    "iquestcoder": "llama",
    "xverse": "llama",
    "gemma4_unified": "gemma4",  # encoder-free multimodal variant; vision/audio weights stripped by sanitize()
    "deepseek_v41_text": "deepseek_v41",
    "qwen3_5_moe": "qwen3_5",
    "qwen3_vl_moe": "qwen3_vl",
    "solar_open": "glm4_moe",
    # Package names cannot have hyphens.
    "lfm2-vl": "lfm2_vl",
    "lille-130m": "lille_130m",
    "nemotron-nas": "nemotron_nas",
    # Package names are lower case.
    "Klear": "klear",
}

MODEL_ARCHITECTURE_REMAPPING = {
    ("bailing_hybrid", "BailingMoeV3ForCausalLM"): "bailing_moe_v3",
}

MAX_FILE_SIZE_GB = 5


def can_run_metal():
    return mx.default_device() == mx.gpu and mx.metal.is_available()


def maybe_set_recommended_wired_limit() -> Optional[int]:
    """Set the wired limit to the recommended size.

    Returns the previous limit, or ``None`` if the device reports no
    recommended size.
    """
    max_rec_size = mx.device_info().get("max_recommended_working_set_size")
    if max_rec_size is None:
        return None
    return mx.set_wired_limit(max_rec_size)


def _parse_size(x):
    sizes = {"M": 10**6, "G": 10**9, "MB": 10**6, "GB": 10**9, "": 1}
    split = 0
    for xi in x:
        if not (xi.isdigit() or xi == "."):
            break
        split += 1
    digits = Decimal(x[:split])
    size = (x[split:]).strip().upper()
    return int(digits * sizes[size])


def _unpack_awq_weights(qweight: mx.array) -> mx.array:
    bits = 4
    pack_factor = 32 // bits
    out_features, packed_in = qweight.shape
    in_features = packed_in * pack_factor
    mask = (1 << bits) - 1  # e.g., 0xF for 4-bit
    shifts = mx.array([0, 4, 1, 5, 2, 6, 3, 7]) * bits
    unpacked = (qweight[..., None] >> shifts) & mask
    return unpacked.reshape(out_features, in_features)


def _transform_awq_weights(
    weights: Dict[str, mx.array],
    quantization_config: Dict[str, Any],
) -> Tuple[Dict[str, mx.array], Dict[str, Any]]:
    bits = quantization_config.get("bits", 4)
    if bits != 4:
        raise ValueError(f"Only {bits=} is supported for AutoAWQ/GPTQ models.")
    group_size = quantization_config.get("group_size", 128)

    new_weights = {}

    for key in list(weights.keys()):
        if key.endswith(".g_idx"):
            raise ValueError(
                f"Found {key} in weights. Models with non-contiguous group indices "
                "(g_idx) are not currently supported. Please use a model without g_idx "
                "or re-quantize the model using mlx_lm.convert."
            )

        if key.endswith(".qweight"):
            prefix = key[:-8]  # Remove ".qweight"

            qweight = weights[f"{prefix}.qweight"]
            scales_key = f"{prefix}.scales"
            qzeros_key = f"{prefix}.qzeros"

            scales = weights[scales_key]

            # AutoAWQ stores qweight as [in_features, out_features // pack_factor]
            # MLX expects [out_features, in_features // pack_factor]
            # We need to unpack, transpose, and repack

            pack_factor = 32 // bits
            in_features, packed_out = qweight.shape
            out_features = packed_out * pack_factor

            # Unpack qweight: [in_features, out_features // pack_factor] -> [in_features, out_features]
            unpacked_weight = _unpack_awq_weights(qweight)
            # Transpose to MLX format: [out_features, in_features]
            unpacked_weight = unpacked_weight.T

            # Repack for MLX: [out_features, in_features] -> [out_features, in_features // pack_factor]
            packed_in = in_features // pack_factor
            repacked = unpacked_weight.reshape(out_features, packed_in, pack_factor)
            shifts = mx.arange(pack_factor) * bits
            weight = (
                (repacked.astype(mx.uint32) << shifts).sum(axis=-1).astype(mx.uint32)
            )

            scales = mx.contiguous(scales.T)

            # Handle qzeros if present (asymmetric quantization)
            if qzeros_key in weights:
                qzeros = weights[qzeros_key]
                # qzeros shape: [n_groups, out_features // pack_factor]
                # Unpack to get [n_groups, out_features]
                unpacked_zeros = _unpack_awq_weights(qzeros)
                # Transpose to [out_features, n_groups]
                unpacked_zeros = unpacked_zeros.T

                # Compute biases: MLX dequant = weight * scale + bias
                # AWQ dequant = (weight - zero) * scale
                # So: bias = -zero * scale
                biases = -unpacked_zeros.astype(mx.float32) * scales
            else:
                # Symmetric quantization - zeros are implicitly 2^(bits-1)
                zero_point = 1 << (bits - 1)  # e.g., 8 for 4-bit
                biases = mx.full(scales.shape, -zero_point, dtype=mx.float32) * scales

            new_weights[f"{prefix}.weight"] = weight
            new_weights[f"{prefix}.scales"] = scales
            new_weights[f"{prefix}.biases"] = biases.astype(scales.dtype)
            model_dtype = scales.dtype

        elif not any(
            key.endswith(suffix) for suffix in [".qweight", ".qzeros", ".scales"]
        ):
            new_weights[key] = weights[key]

    for k, w in new_weights.items():
        if mx.issubdtype(w.dtype, mx.floating):
            new_weights[k] = w.astype(model_dtype)

    mlx_quantization = {
        "group_size": group_size,
        "bits": bits,
    }

    return new_weights, mlx_quantization


def model_package(config: dict) -> str:
    """The package in ``mlx_lm.models`` of the model of a configuration."""
    model_type = config["model_type"]
    architectures = config.get("architectures") or ()
    if isinstance(architectures, str):
        architectures = (architectures,)
    for architecture in architectures:
        remapped = MODEL_ARCHITECTURE_REMAPPING.get((model_type, architecture))
        if remapped is not None:
            return remapped
    return MODEL_REMAPPING.get(model_type, model_type)


def _get_classes(config: dict):
    """
    Retrieve the model and model args classes based on the configuration.

    Args:
        config (dict): The model configuration.

    Returns:
        A tuple containing the Model class and the ModelArgs class.
    """
    model_type = model_package(config)
    try:
        arch = importlib.import_module(f"mlx_lm.models.{model_type}")
    except ImportError as e:
        msg = f"Model type {model_type} not supported."
        raise ValueError(msg) from e

    return arch.Model, arch.ModelArgs


def get_total_parameters(model):
    leaf_modules = tree_flatten(
        model.leaf_modules(), is_leaf=lambda m: isinstance(m, nn.Module)
    )

    def nparams(m):
        if hasattr(m, "bits"):
            n = 0 if not hasattr(m, "bias") else m.bias.size
            return n + m.weight.size * 32 // m.bits
        return sum(v.size for _, v in tree_flatten(m.parameters()))

    return sum(nparams(m) for _, m in leaf_modules)


def compute_bits_per_weight(model):
    model_bytes = tree_reduce(
        lambda acc, x: acc + x.nbytes if isinstance(x, mx.array) else acc, model, 0
    )
    model_params = get_total_parameters(model)
    return model_bytes * 8 / model_params


DEFAULT_ALLOW_PATTERNS = [
    "*.json",
    "model*.safetensors",
    "*.py",
    "tokenizer.model",
    "*.tiktoken",
    "tiktoken.model",
    "*.txt",
    "*.jsonl",
    "*.jinja",
]


def _download(
    path_or_hf_repo: str,
    revision: Optional[str] = None,
    allow_patterns: Optional[List[str]] = None,
) -> Path:
    """
    Ensures the model is available locally. If the path does not exist locally,
    it is downloaded from the Hugging Face Hub.

    Args:
        path_or_hf_repo (str): The local path or Hugging Face repository ID of the model.
        revision (str, optional): A revision id which can be a branch name, a tag, or a commit hash.

    Returns:
        Path: The local file path.
    """
    model_path = Path(path_or_hf_repo)

    if not model_path.exists():
        allow_patterns = allow_patterns or DEFAULT_ALLOW_PATTERNS
        model_path = Path(
            snapshot_download(
                path_or_hf_repo,
                revision=revision,
                allow_patterns=allow_patterns,
            )
        )

    return model_path


def hf_repo_to_path(hf_repo):
    # Restrict to the same patterns that `_download` fetches so the snapshot
    # completeness check does not fail on files that were never downloaded
    # (e.g. `.gitattributes`), which would raise an IncompleteSnapshotError.
    return Path(
        snapshot_download(
            hf_repo,
            local_files_only=True,
            allow_patterns=DEFAULT_ALLOW_PATTERNS,
        )
    )


def _compressed_tensors_quantization(quantization_config: dict) -> dict:
    """Map a compressed-tensors config to an MLX quantization dict.

    ``compressed-tensors`` is a container format. Only packed integer formats that
    MLX already implements are accepted. Unknown formats such as ``float-quantized``
    (FP8) used to fall through to 4-bit affine and silently misinterpret F8_E4M3
    weights.
    """
    fmt = quantization_config.get("format")
    if fmt == "nvfp4-pack-quantized":
        return {"group_size": 16, "bits": 4, "mode": "nvfp4"}
    if fmt == "mxfp4-pack-quantized":
        return {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    if fmt == "pack-quantized":
        return {"group_size": 32, "bits": 4, "mode": "affine"}
    raise ValueError(
        f"unsupported compressed-tensors format {fmt!r}; "
        "dequantize to bf16 before converting"
    )


# transformers tags non-finite floats so config.json stays valid JSON, e.g.
# {"__float__": "Infinity"}. Undo it or the value arrives as a dict.
_FLOAT_TAG_KEY = "__float__"
_FLOAT_TAGS = {
    "Infinity": float("inf"),
    "-Infinity": float("-inf"),
    "NaN": float("nan"),
}


def _decode_tagged_floats(obj: Any) -> Any:
    if isinstance(obj, dict):
        if set(obj) == {_FLOAT_TAG_KEY} and obj[_FLOAT_TAG_KEY] in _FLOAT_TAGS:
            return _FLOAT_TAGS[obj[_FLOAT_TAG_KEY]]
        return {k: _decode_tagged_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_tagged_floats(v) for v in obj]
    return obj


def _encode_tagged_floats(obj: Any) -> Any:
    """Tag non-finite floats again, so a saved config stays valid JSON."""
    if isinstance(obj, float) and not math.isfinite(obj):
        if math.isnan(obj):
            return {_FLOAT_TAG_KEY: "NaN"}
        return {_FLOAT_TAG_KEY: "Infinity" if obj > 0 else "-Infinity"}
    if isinstance(obj, dict):
        return {k: _encode_tagged_floats(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_encode_tagged_floats(v) for v in obj]
    return obj


def load_config(model_path: Path) -> dict:
    with open(model_path / "config.json", "r") as f:
        config = _decode_tagged_floats(json.load(f))

    generation_config_file = model_path / "generation_config.json"
    if generation_config_file.exists():
        generation_config = {}
        try:
            with open(generation_config_file, "r") as f:
                generation_config = json.load(f)
        except json.JSONDecodeError:
            pass

        if eos_token_id := generation_config.get("eos_token_id", False):
            config["eos_token_id"] = eos_token_id

    return config


def infer_quant_config(path: str, module: nn.Module, weights: dict) -> dict:
    """Recover the group_size, bits and mode a saved weight was packed with.

    Use this for paths the per-tensor quantization map does not name, where the
    top-level default can be wrong. ``module`` must still be unquantized.
    """
    scales = weights[f"{path}.scales"]
    in_dims = module.weight.shape[-1]
    group_size = in_dims // scales.shape[-1]
    bits = (weights[f"{path}.weight"].shape[-1] * 32) // in_dims
    # Only affine keeps the scales in the weight dtype. Each of the other modes
    # allows exactly one (bits, group_size) pair.
    if scales.dtype != mx.uint8:
        return {"group_size": group_size, "bits": bits, "mode": "affine"}
    if (bits, group_size) == (4, 16):
        return {"group_size": group_size, "bits": bits, "mode": "nvfp4"}
    if (bits, group_size) == (4, 32):
        return {"group_size": group_size, "bits": bits, "mode": "mxfp4"}
    if (bits, group_size) == (8, 32):
        return {"group_size": group_size, "bits": bits, "mode": "mxfp8"}

    raise ValueError(
        f"Cannot infer the quantization mode of {path}: "
        f"{bits} bits with group size {group_size}."
    )


def load_model(
    model_path: Path,
    lazy: bool = False,
    strict: bool = True,
    model_config: Optional[Dict[str, Any]] = None,
    get_model_classes: Callable[[dict], Tuple[Type[nn.Module], Type]] = _get_classes,
    trust_remote_code: bool = False,
) -> Tuple[nn.Module, dict]:
    """
    Load and initialize the model from a given path.

    Args:
        model_path (Path): The path to load the model from.
        lazy (bool): If False eval the model parameters to make sure they are
            loaded in memory before returning, otherwise they will be loaded
            when needed. Default: ``False``
        strict (bool): Whether or not to raise an exception if weights don't
            match. Default: ``True``
        model_config (dict, optional): Optional configuration parameters for the
            model. Defaults to an empty dictionary.
        get_model_classes (Callable[[dict], Tuple[Type[nn.Module], Type]], optional):
            A function that returns the model class and model args class given a config.
            Defaults to the ``_get_classes`` function.
        trust_remote_code (bool): If ``True``, allow executing a custom model
            architecture file specified by the config's ``model_file`` key.
            Default: ``False``.

    Returns:
        Tuple[nn.Module, dict[str, Any]]: The loaded and initialized model and config.

    Raises:
        FileNotFoundError: If the weight files (.safetensors) are not found.
        ValueError: If the model class or args class are not found or cannot be
            instantiated, or if the config requests a custom ``model_file`` and
            ``trust_remote_code`` is not enabled.
    """
    config = load_config(model_path)
    if model_config is not None:
        config.update(model_config)

    weight_files = glob.glob(str(model_path / "model*.safetensors"))

    if not weight_files and strict:
        raise FileNotFoundError(f"No safetensors found in {model_path}")

    weights = {}
    for wf in weight_files:
        weights.update(mx.load(wf))

    if (model_file := config.get("model_file")) is not None:
        if not trust_remote_code:
            raise ValueError(
                f"The model at {model_path} requires importing and running a "
                f"custom module ({model_file!r}) to build its architecture. This "
                "is disabled by default. Pass trust_remote_code=True if you "
                "trust this model."
            )
        spec = importlib.util.spec_from_file_location(
            "custom_model",
            model_path / model_file,
        )
        arch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(arch)
        model_class, model_args_class = arch.Model, arch.ModelArgs
    else:
        model_class, model_args_class = get_model_classes(config=config)

    if "quantization_config" not in config:
        text_config = config.get("text_config", {})
        if "quantization_config" in text_config:
            config["quantization_config"] = text_config["quantization_config"]

    if "quantization_config" not in config:
        # NVIDIA ModelOpt exports keep their quantization metadata in a separate
        # file rather than in config.json.
        hf_quant_config = model_path / "hf_quant_config.json"
        if hf_quant_config.exists():
            with open(hf_quant_config, "r") as fid:
                config["quantization_config"] = json.load(fid)

    model_args = model_args_class.from_dict(config)

    model = model_class(model_args)

    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)

    def _quantize(quantization):
        def class_predicate(p, m):
            # Handle custom per layer quantizations
            if p in config["quantization"]:
                return config["quantization"][p]
            if not hasattr(m, "to_quantized"):
                return False
            if f"{p}.scales" not in weights:
                return False
            params = infer_quant_config(p, m, weights)
            if f"{p}.global_scale" in weights and _takes_global_scale(m):
                params["global_scale"] = True
            return params

        nn.quantize(
            model,
            group_size=quantization["group_size"],
            bits=quantization["bits"],
            mode=quantization.get("mode", "affine"),
            class_predicate=class_predicate,
        )

    if (quantization := config.get("quantization", None)) is not None:
        _quantize(quantization)

    elif quantization_config := config.get("quantization_config", False):
        # Handle legacy quantization config
        quant_method = quantization_config["quant_method"]
        if quant_method == "bitnet":
            from mlx_lm.layers.common import bitnet_quantize

            model = bitnet_quantize(model, quantization_config)
        elif quant_method == "mxfp4":
            quantization = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
            config["quantization"] = quantization
            config["quantization_config"] = quantization
            _quantize(quantization)
        elif quant_method == "mxfp8":
            quantization = {"group_size": 32, "bits": 8, "mode": "mxfp8"}
            config["quantization"] = quantization
            config["quantization_config"] = quantization
            _quantize(quantization)
        elif (
            quant_method == "fp8"
            and quantization_config.get("scale_fmt") == "ue8m0"
            and list(quantization_config.get("weight_block_size", ())) == [32, 32]
        ):
            # Power-of-two scales over 32x32 blocks are mxfp8, so the weights
            # stay packed. Other fp8 checkpoints dequantize in their sanitize.
            quantization = {"group_size": 32, "bits": 8, "mode": "mxfp8"}
            config["quantization"] = quantization
            config["quantization_config"] = quantization
            _quantize(quantization)
        elif quant_method == "compressed-tensors":
            quantization = _compressed_tensors_quantization(quantization_config)
            config["quantization"] = quantization
            config["quantization_config"] = quantization
            _quantize(quantization)
        elif quant_method == "modelopt":
            # NVIDIA ModelOpt.
            # hf_quant_config.json nests the settings, config.json does not.
            settings = quantization_config.get("quantization", quantization_config)
            algo = settings["quant_algo"]
            if algo != "NVFP4":
                raise ValueError(f"Unsupported modelopt quant_algo: {algo}")
            quantization = {
                "group_size": settings.get("group_size", 16),
                "bits": 4,
                "mode": "nvfp4",
            }
            config["quantization"] = quantization
            config["quantization_config"] = quantization
            _quantize(quantization)
        elif quant_method in ("awq", "gptq"):
            # Transform AutoAWQ/GPTQ packed weights to MLX format
            weights, quantization = _transform_awq_weights(weights, quantization_config)
            config["quantization"] = quantization
            config["quantization_config"] = quantization
            _quantize(quantization)

    if config.get("quantize_activations", False):

        def _maybe_qq(m):
            if isinstance(m, nn.QuantizedLinear):
                if m.mode not in ("nvfp4", "mxfp8"):
                    raise ValueError(
                        "Mode ({m.mode}) does not support activation quantization"
                    )
                if m.get("bias", False):
                    raise ValueError(
                        "Linear layer with bias does not support activation quantization"
                    )
                out_dims, in_dims = m.weight.shape
                in_dims *= 32 // m.bits
                return nn.QQLinear(in_dims, out_dims, m.group_size, m.bits, m.mode)
            else:
                return m

        leaves = tree_map(_maybe_qq, model.leaf_modules(), is_leaf=nn.Module.is_module)

        model.update_modules(leaves)

    model.eval()
    model.load_weights(list(weights.items()), strict=strict)

    if not lazy:
        mx.eval(model.parameters())

    return model, config


# Steps of this many tokens (B x L) or fewer send each layer early: decode,
# speculative verify steps and small batches.
EAGER_DISPATCH_MAX_TOKENS = 32
# Eager dispatch when load() or a command line does not choose (eager_dispatch=None).
EAGER_DISPATCH_ON_START = False
EAGER_DISPATCH_HELP = (
    "Send each layer's output to the GPU early in steps of "
    f"{EAGER_DISPATCH_MAX_TOKENS} tokens or fewer (decode). Each layer first "
    "waits for the output of the layer two places after it in the step before. "
    f"Default: {'on' if EAGER_DISPATCH_ON_START else 'off'}."
)


def add_eager_dispatch_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--eager-dispatch",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=EAGER_DISPATCH_HELP,
    )


_EAGER_CLASSES = {}
_EAGER_MODEL_CLASSES = {}
_TRANSFORM_ERRORS = (
    "[eval] Attempting to eval an array during function transformations",
    "[async_eval] Not allowed inside a graph transformation",
)


# The model and its layers share this object.
# It stores the step counter, step size (small) and warning flags.
class _EagerState:
    __slots__ = ("step", "small", "check_done", "send_skipped", "layer_called")

    def __init__(self):
        self.step = 0
        self.small = False
        self.check_done = False
        self.send_skipped = False
        self.layer_called = False


def _first_array(args, kwargs):
    if args:
        return args[0]
    return next((v for v in kwargs.values() if isinstance(v, mx.array)), None)


# The input of the model: input_embedding if given, otherwise the first array.
def _model_input(args, kwargs):
    embeddings = kwargs.get("input_embeddings")
    if isinstance(embeddings, mx.array):
        return embeddings
    return _first_array(args, kwargs)


def _is_small(x, max_tokens: int) -> bool:
    return (
        isinstance(x, mx.array) and x.ndim > 1 and x.shape[0] * x.shape[1] <= max_tokens
    )


def _eager_class(cls: type, max_tokens: int) -> type:
    if (cls, max_tokens) not in _EAGER_CLASSES:

        def __call__(self, *args, **kwargs):
            state = self.__dict__.get("_eager_state")
            # Eager dispatch only for small steps: B x L of the input <= max_tokens.
            if state is not None:
                small = state.small
            else:
                small = _is_small(_first_array(args, kwargs), max_tokens)
            # Each layer keeps its last output and the link to the layer it waits for
            # in its own __dict__: an array attribute would become a parameter.
            step = None if state is None else state.step
            if state is not None:
                state.layer_called = True
            prev = self.__dict__.pop("_eager_prev", None)
            made = self.__dict__.get("_eager_made")
            nxt = self.__dict__.get("_eager_next")
            if nxt is not None:
                prev = nxt.__dict__.get("_eager_prev")
                made = nxt.__dict__.get("_eager_made")

            # We check if we wait.
            if small and prev is not None and (step is None or made != step):
                try:
                    # Wait for layer i+2 of the step before, so the update of
                    # this layer's KV cache writes in place instead of copying.
                    mx.eval(prev)
                except ValueError as e:
                    if not str(e).startswith(_TRANSFORM_ERRORS):
                        raise
            out = cls.__call__(self, *args, **kwargs)

            # We check if we send, and save the hidden state for the next step's wait.
            if small:
                try:
                    mx.async_eval(out)
                except ValueError as e:
                    # mx.compile, grad and vmap do not allow async_eval: skip the send.
                    if not str(e).startswith(_TRANSFORM_ERRORS):
                        raise
                    if state is not None:
                        state.send_skipped = True
                    return out
                hidden = out
                if not isinstance(out, mx.array):
                    hidden = next(
                        (v for _, v in tree_flatten(out) if isinstance(v, mx.array)),
                        None,
                    )
                if hidden is not None:
                    self.__dict__["_eager_prev"] = hidden
                    self.__dict__["_eager_made"] = step
            return out

        _EAGER_CLASSES[cls, max_tokens] = type(
            cls.__name__, (cls,), {"__call__": __call__, "_eager_base": cls}
        )
    return _EAGER_CLASSES[cls, max_tokens]


# This class counts the steps. It adds 1 for each model call.
# In case of looped models, we can tell the output of this step
# from the output of the step before.
def _eager_model_class(cls: type, max_tokens: int) -> type:
    if (cls, max_tokens) not in _EAGER_MODEL_CLASSES:

        def __call__(self, *args, **kwargs):
            state = self.__dict__["_eager_state"]
            state.step += 1
            state.send_skipped = state.layer_called = False
            state.small = _is_small(_model_input(args, kwargs), max_tokens)
            out = cls.__call__(self, *args, **kwargs)
            if not state.check_done and not state.send_skipped and state.small:
                state.check_done = True
                if not state.layer_called:
                    warnings.warn(
                        f"Eager dispatch is on, but {cls.__name__} does not call "
                        "its layers, so it runs without eager dispatch.",
                        stacklevel=2,
                    )
            return out

        __call__.__wrapped__ = cls.__call__

        _EAGER_MODEL_CLASSES[cls, max_tokens] = type(
            cls.__name__, (cls,), {"__call__": __call__, "_eager_base": cls}
        )
    return _EAGER_MODEL_CLASSES[cls, max_tokens]


def set_eager_dispatch(
    model: nn.Module, enabled: bool, max_tokens: int = EAGER_DISPATCH_MAX_TOKENS
) -> None:
    """Turn eager dispatch on or off for ``model``.

    On: each layer's output is sent to the GPU as soon as the layer is built,
    in steps of ``max_tokens`` tokens or fewer (B x L): decode, speculative
    verify steps and small batches; prefill runs as before. Before a layer
    sends again, it waits for the output of the layer two places after it in
    the step before (the last layer, for the last two layers), so the update
    of its KV cache writes in place. Off: the model and its layers get their
    original classes back. Calling it again with the same value changes nothing.

    The steps are counted in ``model.__call__``, and the size of a step (B x L) is
    taken from the model's input there: call the model itself, not an inner module
    such as ``model.model``, or the layers do not wait.
    """
    # Models without a list of layers run as stock.
    layers = getattr(model, "layers", None) or []
    if not layers:
        return
    base = getattr(type(model), "_eager_base", type(model))
    model.__class__ = _eager_model_class(base, max_tokens) if enabled else base
    state = _EagerState()
    model.__dict__["_eager_state"] = state
    last = len(layers) - 1
    for i, layer in enumerate(layers):
        base = getattr(type(layer), "_eager_base", type(layer))
        layer.__class__ = _eager_class(base, max_tokens) if enabled else base
        # Saved outputs and links of an earlier setting are not used again.
        for key in ("_eager_prev", "_eager_made", "_eager_next", "_eager_state"):
            layer.__dict__.pop(key, None)
        if enabled:
            layer.__dict__["_eager_state"] = state
            if i < last:
                layer.__dict__["_eager_next"] = layers[min(i + 2, last)]
    if not enabled:
        model.__dict__.pop("_eager_state", None)


def get_eager_dispatch(model: nn.Module) -> bool:
    """Return ``True`` if eager dispatch is on for ``model``."""
    layers = getattr(model, "layers", None) or []
    return any(hasattr(type(layer), "_eager_base") for layer in layers)


def enable_eager_dispatch(
    model: nn.Module, max_tokens: int = EAGER_DISPATCH_MAX_TOKENS
) -> None:
    """Turn eager dispatch on: ``set_eager_dispatch(model, True, max_tokens)``."""
    set_eager_dispatch(model, True, max_tokens)


def load_adapters(model: nn.Module, adapter_path: str) -> nn.Module:
    from .tuner.utils import load_adapters as _load_adapters

    return _load_adapters(model, adapter_path)


def load_tokenizer(model_path, tokenizer_config_extra=None, eos_token_ids=None):
    """Load a huggingface tokenizer and try to infer the type of streaming
    detokenizer to use.
    """
    model_path = _download(
        model_path,
        allow_patterns=[
            "*.json",
            "*.py",
            "tokenizer.model",
            "*.tiktoken",
            "tiktoken.model",
            "*.txt",
            "*.jsonl",
            "*.jinja",
        ],
    )
    return _load_tokenizer(
        model_path,
        tokenizer_config_extra,
        eos_token_ids=eos_token_ids,
        defaults=_tokenizer_defaults(model_path),
    )


def _tokenizer_defaults(model_path: Path) -> Optional[Dict[str, Any]]:
    """The TOKENIZER_DEFAULTS of the model package, if any."""
    try:
        package = model_package(load_config(model_path))
        module = importlib.import_module(f"mlx_lm.models.{package}")
    except (FileNotFoundError, KeyError, ValueError, ImportError):
        return None
    return getattr(module, "TOKENIZER_DEFAULTS", None)


def load(
    path_or_hf_repo: str,
    tokenizer_config: Optional[Dict[str, Any]] = None,
    model_config: Optional[Dict[str, Any]] = None,
    adapter_path: Optional[str] = None,
    lazy: bool = False,
    return_config: bool = False,
    revision: Optional[str] = None,
    trust_remote_code: bool = False,
    eager_dispatch: Optional[bool] = None,
) -> Union[
    Tuple[nn.Module, TokenizerWrapper],
    Tuple[nn.Module, TokenizerWrapper, Dict[str, Any]],
]:
    """
    Load the model and tokenizer from a given path or a huggingface repository.

    Args:
        path_or_hf_repo (Path): The path or the huggingface repository to load the model from.
        tokenizer_config (dict, optional): Configuration parameters specifically for the tokenizer.
            Defaults to an empty dictionary.
        model_config(dict, optional): Configuration parameters specifically for the model.
            Defaults to an empty dictionary.
        adapter_path (str, optional): Path to the LoRA adapters. If provided, applies LoRA layers
            to the model. Default: ``None``.
        lazy (bool): If ``False`` eval the model parameters to make sure they are
            loaded in memory before returning, otherwise they will be loaded
            when needed. Default: ``False``
        return_config (bool: If ``True`` return the model config as the last item..
        revision (str, optional): A revision id which can be a branch name, a tag, or a commit hash.
        trust_remote_code (bool): If ``True``, allow loading models that require
            executing a custom Python file specified in their config.
            Default: ``False``.
        eager_dispatch (bool, optional): If ``True``, steps of
            ``EAGER_DISPATCH_MAX_TOKENS`` tokens or fewer (decode) send layer outputs
            to the GPU while the next layers are built; each layer first waits for
            the output of the layer two places after it in the step before.
            Default: ``None``, which uses ``EAGER_DISPATCH_ON_START``.
    Returns:
        Union[Tuple[nn.Module, TokenizerWrapper], Tuple[nn.Module, TokenizerWrapper, Dict[str, Any]]]:
            A tuple containing the loaded model, tokenizer and, if requested, the model config.

    Raises:
        FileNotFoundError: If config file or safetensors are not found.
        ValueError: If model class or args class are not found.
    """
    model_path = _download(path_or_hf_repo, revision=revision)

    model, config = load_model(
        model_path,
        lazy,
        model_config=model_config,
        trust_remote_code=trust_remote_code,
    )
    if adapter_path is not None:
        model = load_adapters(model, adapter_path)
        model.eval()
    if eager_dispatch is None:
        eager_dispatch = EAGER_DISPATCH_ON_START
    if eager_dispatch:
        set_eager_dispatch(model, True)
    tokenizer = load_tokenizer(
        model_path, tokenizer_config, eos_token_ids=config.get("eos_token_id", None)
    )

    if return_config:
        return model, tokenizer, config
    else:
        return model, tokenizer


def sharded_load(
    repo,
    pipeline_group: Optional[mx.distributed.Group] = None,
    tensor_group: Optional[mx.distributed.Group] = None,
    return_config: bool = False,
    *,
    tokenizer_config: Optional[Dict[str, Any]] = None,
    trust_remote_code: bool = False,
    eager_dispatch: Optional[bool] = None,
):
    # Get model path with everything but weight safetensors
    model_path = _download(
        repo,
        allow_patterns=[
            "*.json",
            "*.py",
            "tokenizer.model",
            "*.tiktoken",
            "tiktoken.model",
            "*.txt",
            "*.jsonl",
            "*.jinja",
        ],
    )

    # Lazy load model to figure out what type of sharding we can do and which
    # weights we need to download.
    model, config = load_model(
        model_path, lazy=True, strict=False, trust_remote_code=trust_remote_code
    )

    has_pipelining = hasattr(model, "model") and hasattr(model.model, "pipeline")
    has_tensor_parallel = hasattr(model, "shard")

    if pipeline_group is not None and not has_pipelining:
        raise ValueError(
            "The model does not support pipelining but a pipeline_group was provided"
        )
    if tensor_group is not None and not has_tensor_parallel:
        raise ValueError(
            "The model does not support tensor parallelism but a tensor_group was provided"
        )
    if not has_pipelining and not has_tensor_parallel:
        raise ValueError("The model does not support any sharding")

    if pipeline_group is tensor_group is None:
        if has_tensor_parallel:
            tensor_group = mx.distributed.init()
        elif has_pipelining:
            pipeline_group = mx.distributed.init()

    # If pipelining then figure out which files we need for the local shard
    if pipeline_group is not None:
        num_layers = len(model.model.layers)
        model.model.pipeline(pipeline_group)
        start, end = model.model.start_idx, model.model.end_idx

        # Figure out which files we need for the local shard
        with open(model_path / "model.safetensors.index.json", "r") as fid:
            weight_index = json.load(fid)["weight_map"]

        # Match weights by layer number, since sanitize can rename them.
        ckpt_layers = set()
        local_files = set()
        for k, f in weight_index.items():
            m = re.search(r"(?:^|\.)layers\.(\d+)\.", k)
            if m is None:
                # Every stage keeps the embeddings, the final norm and the head.
                local_files.add(f)
            else:
                layer = int(m.group(1))
                ckpt_layers.add(layer)
                if start <= layer < end:
                    local_files.add(f)

        # Layers past the last model layer are MTP layers, which sanitize drops.
        missing = set(range(num_layers)) - ckpt_layers
        if missing:
            raise ValueError(
                f"The checkpoint has no weights for layers {sorted(missing)}. "
                "Convert the model with mlx_lm.convert first."
            )

        # Download weights for local shard
        _download(repo, allow_patterns=local_files)
    else:
        _download(repo)

    # Load and shard the model, and load the weights
    tokenizer = load_tokenizer(
        model_path,
        tokenizer_config or {"trust_remote_code": True},
        eos_token_ids=config.get("eos_token_id", None),
    )
    model, _ = load_model(
        model_path, lazy=True, strict=False, trust_remote_code=trust_remote_code
    )
    if tensor_group is not None:
        model.shard(tensor_group)
    if pipeline_group is not None:
        model.model.pipeline(pipeline_group)
    mx.eval(model.parameters())

    # Synchronize processes to avoid timeout
    mx.eval(mx.distributed.all_sum(mx.array(1.0), stream=mx.cpu))
    if eager_dispatch is None:
        eager_dispatch = EAGER_DISPATCH_ON_START
    if eager_dispatch:
        set_eager_dispatch(model, True)
    if return_config:
        return model, tokenizer, config
    else:
        return model, tokenizer


def pipeline_load(repo, return_config=False):
    return sharded_load(repo, mx.distributed.init(), None, return_config)


def make_shards(weights: dict, max_file_size_gb: int = MAX_FILE_SIZE_GB) -> list:
    """
    Splits the weights into smaller shards.

    A tensor larger than the limit gets a shard of its own, since a single
    tensor cannot be split.

    Args:
        weights (dict): Model weights.
        max_file_size_gb (int): Maximum size of each shard in gigabytes.

    Returns:
        list: List of weight shards.
    """
    max_file_size_bytes = max_file_size_gb << 30
    shards = []
    shard_size = 0
    for k, v in weights.items():
        if not shards or shard_size + v.nbytes > max_file_size_bytes:
            shards.append({})
            shard_size = 0
        shards[-1][k] = v
        shard_size += v.nbytes
    return shards


def create_model_card(path: Union[str, Path], hf_path: Union[str, Path, None]):
    """
    Uploads the model to Hugging Face hub.

    Args:
        path (Union[str, Path]): Local path to the model.
        hf_path (Union[str, Path, None]): Path to the original Hugging Face model.
    """
    from huggingface_hub import ModelCard, ModelCardData

    if hf_path is None:
        card = ModelCard.from_template(ModelCardData(language="en"))
    else:
        card = ModelCard.load(hf_path)
    card.data.library_name = "mlx"
    card.data.pipeline_tag = "text-generation"
    if card.data.tags is None:
        card.data.tags = ["mlx"]
    elif "mlx" not in card.data.tags:
        card.data.tags += ["mlx"]
    if hf_path is not None:
        card.data.base_model = str(hf_path)
    card.text = ""
    card.save(os.path.join(path, "README.md"))


def upload_to_hub(path: str, upload_repo: str):
    """
    Uploads the model to Hugging Face hub.

    Args:
        path (str): Local path to the model.
        upload_repo (str): Name of the HF repo to upload to.
    """
    from huggingface_hub import HfApi, ModelCard, logging

    from . import __version__

    logging.set_verbosity_info()
    card_path = Path(path) / "README.md"
    card = ModelCard.load(card_path)

    hf_path = card.data.base_model

    if hf_path is not None:
        provenance = f"""
        This model [{upload_repo}](https://huggingface.co/{upload_repo}) was
        converted to MLX format from [{hf_path}](https://huggingface.co/{hf_path})
        using mlx-lm version **{__version__}**.
        """
    else:
        provenance = ""

    card.text = dedent(f"""
        # {upload_repo}
        {provenance}
        ## Use with mlx

        ```bash
        pip install mlx-lm
        ```

        ```python
        from mlx_lm import load, generate

        model, tokenizer = load("{upload_repo}")

        prompt = "hello"

        if tokenizer.chat_template is not None:
            messages = [{{"role": "user", "content": prompt}}]
            prompt = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_dict=False,
            )

        response = generate(model, tokenizer, prompt=prompt, verbose=True)
        ```
        """)
    card.save(card_path)

    api = HfApi()
    api.create_repo(repo_id=upload_repo, exist_ok=True)
    api.upload_large_folder(
        folder_path=path,
        repo_id=upload_repo,
        repo_type="model",
    )
    print(f"Upload successful, go to https://huggingface.co/{upload_repo} for details.")


def save_model(
    save_path: Union[str, Path],
    model: nn.Module,
    *,
    donate_model: bool = False,
) -> None:
    """Save model weights and metadata index into specified directory."""
    if isinstance(save_path, str):
        save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    weights = dict(tree_flatten(model.parameters()))
    shards = make_shards(weights)
    shards_count = len(shards)
    shard_file_format = (
        "model-{:05d}-of-{:05d}.safetensors"
        if shards_count > 1
        else "model.safetensors"
    )

    total_size = sum(v.nbytes for v in weights.values())
    index_data = {
        "metadata": {
            "total_size": total_size,
            "total_parameters": get_total_parameters(model),
        },
        "weight_map": {},
    }
    if donate_model:
        model.update(tree_map(lambda _: mx.array([]), model.parameters()))

    # Write the weights and make sure no references are kept other than the
    # necessary ones
    weights.clear()
    del weights

    for i in range(len(shards)):
        shard = shards[i]
        shards[i] = None
        shard_name = shard_file_format.format(i + 1, shards_count)
        shard_path = save_path / shard_name

        mx.save_safetensors(str(shard_path), shard, metadata={"format": "mlx"})

        for weight_name in shard.keys():
            index_data["weight_map"][weight_name] = shard_name
        del shard

    index_data["weight_map"] = {
        k: index_data["weight_map"][k] for k in sorted(index_data["weight_map"])
    }

    with open(save_path / "model.safetensors.index.json", "w") as f:
        json.dump(
            index_data,
            f,
            indent=4,
        )


def _takes_global_scale(module: nn.Module) -> bool:
    """Only some layers hold an nvfp4 tensor scale."""
    params = inspect.signature(module.to_quantized).parameters
    return "global_scale" in params


def quantize_model(
    model: nn.Module,
    config: dict,
    group_size: Optional[int],
    bits: Optional[int],
    mode: str = "affine",
    global_scale: bool = False,
    quant_predicate: Optional[Callable[[str, nn.Module], Union[bool, dict]]] = None,
) -> Tuple[nn.Module, dict]:
    """
    Applies quantization to the model weights.

    Args:
        model (nn.Module): The model to be quantized.
        config (dict): Model configuration.
        group_size (Optional[int]): Group size for quantization.
        bits (Optional[int]): Bits per weight for quantization.
        mode (str): The quantization mode.
        global_scale (bool): Use one ``nvfp4`` tensor scale per expert on the
          switch layers. Only these layers support it for now.
        quant_predicate (Callable): A callable that decides how to quantize
          each layer based on the path. Accepts the layer `path` and the
          `module`. Returns either a bool to signify quantize/no quantize or
          a dict of quantization parameters to pass to `to_quantized`.

    Returns:
        Tuple: Tuple containing quantized model and config.
    """

    def defaults_for_mode(mode, group_size, bits):
        mode_defaults = {
            "affine": (64, 4),
            "mxfp4": (32, 4),
            "nvfp4": (16, 4),
            "mxfp8": (32, 8),
        }
        default_group_size, default_bits = mode_defaults[mode]
        return group_size or default_group_size, bits or default_bits

    quantized_config = copy.deepcopy(config)

    quant_predicate = quant_predicate or getattr(model, "quant_predicate", None)
    group_size, bits = defaults_for_mode(mode, group_size, bits)
    quant_params = {"group_size": group_size, "bits": bits, "mode": mode}
    if "quantization" in quantized_config:
        # If the model is already partially quantized, return params so that
        # the config is set on a per-layer basis
        fine_grained_config = True
    else:
        fine_grained_config = False
        quantized_config["quantization"] = dict(quant_params)

    def wrapped_predicate(path, module):
        if not hasattr(module, "to_quantized"):
            return False
        if module.weight.shape[-1] % group_size != 0:
            return False
        bool_or_params = True
        if quant_predicate is not None:
            bool_or_params = quant_predicate(path, module)
        # The scale is a parameter of the layer, so the config must record it
        # for the loader to rebuild the same shapes.
        if global_scale and bool_or_params and _takes_global_scale(module):
            if not isinstance(bool_or_params, dict):
                bool_or_params = dict(quant_params)
            bool_or_params["global_scale"] = True
        if isinstance(bool_or_params, dict):
            quantized_config["quantization"][path] = bool_or_params
        elif fine_grained_config and bool_or_params:
            quantized_config["quantization"][path] = quant_params
        return bool_or_params

    nn.quantize(
        model,
        group_size,
        bits,
        mode=mode,
        class_predicate=wrapped_predicate,
    )
    # support hf model tree #957
    quantized_config["quantization_config"] = quantized_config["quantization"]

    bpw = compute_bits_per_weight(model)
    print(f"[INFO] Quantized model with {bpw:.3f} bits per weight.")

    return model, quantized_config


def dequantize_model(model: nn.Module) -> nn.Module:
    """
    Dequantize the quantized layers in the model.

    Args:
        model (nn.Module): The model with quantized layers.

    Returns:
        nn.Module: The model with dequantized layers.
    """
    from mlx_lm.layers.moe import QuantizedSwitchLinear, SwitchLinear

    dequantize_layers = []
    for name, module in model.named_modules():
        bias = "bias" in module
        if isinstance(module, nn.QuantizedLinear):
            cls = nn.Linear
            kwargs = {"bias": bias}
        elif isinstance(module, nn.QuantizedEmbedding):
            kwargs = {}
            cls = nn.Embedding
        elif isinstance(module, QuantizedSwitchLinear):
            kwargs = {"bias": bias}
            cls = SwitchLinear
        else:
            continue
        if (global_scale := module.get("global_scale")) is not None:
            # dequantize takes one scalar nvfp4 tensor scale, so go per expert.
            weight = mx.stack(
                [
                    mx.dequantize(
                        module.weight[e],
                        module.scales[e],
                        group_size=module.group_size,
                        bits=module.bits,
                        mode=module.mode,
                        global_scale=global_scale[e],
                    )
                    for e in range(global_scale.shape[0])
                ]
            )
        else:
            weight = mx.dequantize(
                module.weight,
                module.scales,
                module.biases,
                module.group_size,
                module.bits,
                module.mode,
            )
        args = weight.shape[::-1]
        m = cls(*args, **kwargs)
        if bias:
            m.bias = module.bias
        m.weight = weight
        dequantize_layers.append((name, m))

    if len(dequantize_layers) > 0:
        model.update_modules(tree_unflatten(dequantize_layers))
    return model


def save_config(
    config: dict,
    config_path: Union[str, Path],
    *,
    keep_vision_config: bool = False,
) -> None:
    """Save the model configuration to the ``config_path``.

    The final configuration will be sorted before saving for better readability.

    Args:
        config (dict): The model configuration.
        config_path (Union[str, Path]): Model configuration file path.
        keep_vision_config (bool): Keep ``vision_config``, for models that keep
            their vision tower. Default: ``False``.
    """
    # Clean unused keys
    config.pop("_name_or_path", None)
    if not keep_vision_config:
        config.pop("vision_config", None)
    if "quantization" in config:
        config["quantization_config"] = config["quantization"]

    # sort the config for better readability
    config = dict(sorted(config.items()))

    # write the updated config to the config_path (if provided)
    with open(config_path, "w") as fid:
        json.dump(_encode_tagged_floats(config), fid, indent=4)


def save(
    dst_path: Union[str, Path],
    src_path_or_repo: Union[str, Path],
    model: nn.Module,
    tokenizer: TokenizerWrapper,
    config: Dict[str, Any],
    donate_model: bool = True,
):

    src_path = Path(src_path_or_repo)
    if not src_path.exists():
        hf_repo = src_path_or_repo
        src_path = hf_repo_to_path(hf_repo)
    else:
        hf_repo = None

    dst_path = Path(dst_path)
    # Models with a vision tower need vision_config to load it again.
    keep_vision_config = "vision_tower" in getattr(model, "model", {})
    save_model(dst_path, model, donate_model=donate_model)
    save_config(
        config,
        config_path=dst_path / "config.json",
        keep_vision_config=keep_vision_config,
    )
    tokenizer.save_pretrained(dst_path)

    for p in ["*.py", "generation_config.json"]:
        for file in glob.glob(str(src_path / p)):
            shutil.copy(file, dst_path)

    create_model_card(dst_path, hf_repo)


def common_prefix_len(list1, list2):
    """
    Calculates the length of the common prefix of two lists.

    Args:
        list1: The first list of strings.
        list2: The second list of strings.

    Returns:
        The length of the common prefix. Returns 0 if lists are empty
        or do not match at the first element.
    """
    # Determine the maximum possible length of the common prefix
    min_len = min(len(list1), len(list2))

    # Iterate up to the length of the shorter list
    for i in range(min_len):
        if list1[i] != list2[i]:
            # Mismatch found, the common prefix length is the current index
            return i

    # No mismatch found within the bounds of the shorter list,
    # so the common prefix length is the length of the shorter list.
    return min_len


def does_model_support_input_embeddings(model: nn.Module) -> bool:
    """
    Check if the model supports input_embeddings in its call signature.
    Args:
        model (nn.Module): The model to check.
    Returns:
        bool: True if the model supports input_embeddings, False otherwise.
    """
    try:
        signature = inspect.signature(model.__call__)
        return "input_embeddings" in signature.parameters
    except (ValueError, TypeError):
        return False
