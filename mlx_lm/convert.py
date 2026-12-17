# Copyright © 2023 Apple Inc.

import argparse
import json
import tomllib
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Callable, Optional, Union

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map_with_path

from .utils import (
    dequantize_model,
    load,
    quantize_model,
    save,
    upload_to_hub,
)


def mixed_quant_predicate_builder(
    recipe: str, model: nn.Module, group_size: int = 64
) -> Callable[[str, nn.Module, dict], Union[bool, dict]]:
    mode = "affine"
    high_bits = 6

    if recipe == "mixed_2_6":
        low_bits = 2
    elif recipe == "mixed_3_4":
        low_bits = 3
        high_bits = 4
    elif recipe == "mixed_3_6":
        low_bits = 3
    elif recipe == "mixed_4_6":
        low_bits = 4
    else:
        raise ValueError(f"Invalid quant recipe {recipe}")

    down_keys = [k for k, _ in model.named_modules() if "down_proj" in k]
    if len(down_keys) == 0:
        raise ValueError("Model does not have expected keys for mixed quant.")

    # Look for the layer index location in the path:
    for layer_location, k in enumerate(down_keys[0].split(".")):  # noqa: B007
        if k.isdigit():
            break
    num_layers = len(model.layers)

    def mixed_quant_predicate(
        path: str,
        module: nn.Module,
    ) -> Union[bool, dict]:
        """Implements mixed quantization predicates with similar choices to, for example, llama.cpp's Q4_K_M.
        Ref: https://github.com/ggerganov/llama.cpp/blob/917786f43d0f29b7c77a0c56767c0fa4df68b1c5/src/llama.cpp#L5265
        By Alex Barron: https://gist.github.com/barronalex/84addb8078be21969f1690c1454855f3
        """
        index = (
            int(path.split(".")[layer_location])
            if len(path.split(".")) > layer_location
            else 0
        )
        use_more_bits = (
            index < num_layers // 8
            or index >= 7 * num_layers // 8
            or (index - num_layers // 8) % 3 == 2
        )
        if (
            "v_proj" in path or "v_a_proj" in path or "v_b_proj" in path
        ) and use_more_bits:
            return {"group_size": group_size, "bits": high_bits, "mode": mode}
        if "down_proj" in path and use_more_bits:
            return {"group_size": group_size, "bits": high_bits, "mode": mode}
        if "lm_head" in path:
            return {"group_size": group_size, "bits": high_bits, "mode": mode}

        return {"group_size": group_size, "bits": low_bits, "mode": mode}

    return mixed_quant_predicate


QUANT_RECIPES = ["mixed_2_6", "mixed_3_4", "mixed_3_6", "mixed_4_6"]

MODEL_CONVERSION_DTYPES = ["float16", "bfloat16", "float32"]

_PREDICATE_META_KEYS = frozenset(
    {"bits", "default_bits", "group_size", "mode", "default", "rules", "schema"}
)


def file_quant_predicate_builder(
    recipe_path: Union[str, Path],
    group_size: Optional[int] = None,
    bits: Optional[int] = None,
    mode: str = "affine",
) -> Callable[[str, nn.Module], Union[bool, dict]]:
    path = Path(recipe_path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    elif suffix == ".toml":
        with open(path, "rb") as f:
            data = tomllib.load(f)
    else:
        raise ValueError(
            f"Unsupported quant predicate file {recipe_path!r}; expected .json or .toml."
        )

    if isinstance(data.get("quantization"), dict):
        data = data["quantization"]

    default_mode = str(data.get("mode", mode or "affine"))
    default_group_size = int(data.get("group_size") or group_size or 64)
    default_bits = int(data.get("bits") or data.get("default_bits") or bits or 4)
    default_val = data.get("default", True)

    def _normalize_spec(spec: Union[bool, dict]) -> Union[bool, dict]:
        if isinstance(spec, bool):
            return (
                {
                    "group_size": default_group_size,
                    "bits": default_bits,
                    "mode": default_mode,
                }
                if spec
                else False
            )
        if not isinstance(spec, dict):
            raise ValueError(
                f"Invalid quant rule value {spec!r}; expected bool or dict."
            )
        if spec.get("quantize") is False:
            return False
        return {
            "group_size": int(spec.get("group_size", default_group_size)),
            "bits": int(spec.get("bits", default_bits)),
            "mode": str(spec.get("mode", default_mode)),
        }

    exact_overrides: dict[str, Union[bool, dict]] = {}
    glob_rules: list[tuple[str, Union[bool, dict]]] = []

    for rule in data.get("rules") or ():
        if not isinstance(rule, dict) or "pattern" not in rule:
            raise ValueError(
                f"Each entry in 'rules' must be a dict with 'pattern': {rule!r}"
            )
        spec_val = (
            rule["quantize"]
            if isinstance(rule.get("quantize"), (bool, dict)) and len(rule) == 2
            else {k: v for k, v in rule.items() if k != "pattern"}
        )
        glob_rules.append((str(rule["pattern"]), _normalize_spec(spec_val)))

    for key, val in data.items():
        if key in _PREDICATE_META_KEYS or not isinstance(val, (bool, dict)):
            continue
        norm = _normalize_spec(val)
        if any(ch in key for ch in "*?["):
            glob_rules.append((key, norm))
        else:
            exact_overrides[key] = norm

    resolved_default = _normalize_spec(default_val)

    def predicate(layer_path: str, module: nn.Module) -> Union[bool, dict]:
        if layer_path in exact_overrides:
            return exact_overrides[layer_path]
        for pattern, spec in glob_rules:
            if fnmatchcase(layer_path, pattern) or fnmatchcase(
                layer_path.lower(), pattern.lower()
            ):
                return spec
        return (
            dict(resolved_default)
            if isinstance(resolved_default, dict)
            else resolved_default
        )

    return predicate


def convert(
    hf_path: str,
    mlx_path: str = "mlx_model",
    quantize: bool = False,
    q_group_size: Optional[int] = None,
    q_bits: Optional[int] = None,
    q_mode: str = "affine",
    dtype: Optional[str] = None,
    upload_repo: Optional[str] = None,
    revision: Optional[str] = None,
    dequantize: bool = False,
    quant_predicate: Optional[
        Union[Callable[[str, nn.Module, dict], Union[bool, dict]], str, Path]
    ] = None,
    trust_remote_code: bool = False,
):
    # Check the save path is empty
    if isinstance(mlx_path, str):
        mlx_path = Path(mlx_path)

    if mlx_path.exists():
        raise ValueError(
            f"Cannot save to the path {mlx_path} as it already exists."
            " Please delete the file/directory or specify a new path to save to."
        )

    print("[INFO] Loading")
    model, tokenizer, config = load(
        hf_path,
        revision=revision,
        return_config=True,
        tokenizer_config={"trust_remote_code": trust_remote_code},
        lazy=True,
        trust_remote_code=trust_remote_code,
    )

    if isinstance(quant_predicate, (str, Path)):
        if isinstance(quant_predicate, str) and quant_predicate in QUANT_RECIPES:
            if q_mode != "affine":
                raise ValueError("Quant predicates only support 'affine' quantization.")
            quant_predicate = mixed_quant_predicate_builder(
                quant_predicate,
                model,
                q_group_size or 64,
            )
        elif Path(quant_predicate).is_file():
            quant_predicate = file_quant_predicate_builder(
                quant_predicate,
                group_size=q_group_size,
                bits=q_bits,
                mode=q_mode,
            )
        else:
            raise ValueError(
                f"Invalid quant recipe {quant_predicate!r}. Expected one of "
                f"{QUANT_RECIPES} or an existing .json/.toml file."
            )

    if dtype is None:
        dtype = config.get("torch_dtype", None)
    if dtype is None and (text_config := config.get("text_config", None)):
        dtype = text_config.get("dtype", None)
    if dtype in MODEL_CONVERSION_DTYPES:
        print("[INFO] Using dtype:", dtype)
        dtype = getattr(mx, dtype)
        cast_predicate = getattr(model, "cast_predicate", lambda _: True)

        def set_dtype(k, v):
            # nvfp4 global scales must stay float32 for gather_qmm.
            if k.endswith("global_scale"):
                return v
            if cast_predicate(k) and mx.issubdtype(v.dtype, mx.floating):
                return v.astype(dtype)
            else:
                return v

        model.update(tree_map_with_path(set_dtype, model.parameters()))

    if quantize and dequantize:
        raise ValueError("Choose either quantize or dequantize, not both.")

    if quantize:
        print("[INFO] Quantizing")
        model, config = quantize_model(
            model,
            config,
            q_group_size,
            q_bits,
            mode=q_mode,
            quant_predicate=quant_predicate,
        )

    if dequantize:
        print("[INFO] Dequantizing")
        config.pop("quantization", None)
        config.pop("quantization_config", None)
        model = dequantize_model(model)

    save(
        mlx_path,
        hf_path,
        model,
        tokenizer,
        config,
    )

    if upload_repo is not None:
        upload_to_hub(mlx_path, upload_repo)


def configure_parser() -> argparse.ArgumentParser:
    """
    Configures and returns the argument parser for the script.

    Returns:
        argparse.ArgumentParser: Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description="Convert Hugging Face model to MLX format"
    )

    parser.add_argument(
        "--hf-path",
        "--model",
        type=str,
        help="Path to the model. This can be a local path or a Hugging Face Hub model identifier.",
    )
    parser.add_argument(
        "--mlx-path", type=str, default="mlx_model", help="Path to save the MLX model."
    )
    parser.add_argument(
        "-q", "--quantize", help="Generate a quantized model.", action="store_true"
    )
    parser.add_argument(
        "--q-group-size",
        help="Group size for quantization.",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--q-bits",
        help="Bits per weight for quantization.",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--q-mode",
        help="The quantization mode.",
        type=str,
        default="affine",
        choices=["affine", "mxfp4", "nvfp4", "mxfp8"],
    )
    parser.add_argument(
        "--quant-predicate",
        help=(
            f"Mixed-bit quantization recipe ({', '.join(QUANT_RECIPES)}) "
            "or path to a .json/.toml predicate config."
        ),
        type=str,
        required=False,
    )
    parser.add_argument(
        "--dtype",
        help="Type to save the non-quantized parameters. Defaults to config.json's `torch_dtype` or the current model weights dtype.",
        type=str,
        choices=MODEL_CONVERSION_DTYPES,
        default=None,
    )
    parser.add_argument(
        "--upload-repo",
        help="The Hugging Face repo to upload the model to.",
        type=str,
        default=None,
    )
    parser.add_argument(
        "-d",
        "--dequantize",
        help="Dequantize a quantized model.",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--trust-remote-code",
        help="Trust remote code when loading tokenizer.",
        action="store_true",
        default=False,
    )
    return parser


def main():
    parser = configure_parser()
    args = parser.parse_args()
    convert(**vars(args))


if __name__ == "__main__":
    print(
        "Calling `python -m mlx_lm.convert ...` directly is deprecated."
        " Use `mlx_lm.convert ...` or `python -m mlx_lm convert ...` instead."
    )
    main()
