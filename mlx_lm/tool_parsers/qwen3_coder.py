# Copyright © 2025 Apple Inc.

"""
Modified from:
https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/blob/main/qwen3coder_tool_parser.py
"""

import ast
import json
from typing import Any, Optional

import regex as re

_function_regex = re.compile(r"<function=(.*?)</function>$", re.DOTALL)
_parameter_regex = re.compile(r"<parameter=(.*?)</parameter>", re.DOTALL)
_name_regex = re.compile(r"\s*([^\s<>]+)>?")

_string_types = {"string", "str", "text", "varchar", "char", "enum"}
_bool_types = {"boolean", "bool", "binary"}
_obj_types = {"object", "array", "arr"}


def _get_arguments_config(func_name: str, tools: Optional[Any]) -> dict:
    """Extract argument configuration for a function."""
    if tools is None:
        return {}
    for tool in tools:
        if not (function := tool.get("function", False)):
            continue
        if function["name"] == func_name:
            if not (params := function.get("parameters", False)):
                return {}
            return params.get("properties", {})
    return {}


def _convert_param_value(param_value: str, param_name: str, param_config: dict) -> Any:
    """Convert parameter value based on its type in the schema."""
    param = param_config.get(param_name)
    param_type = None
    if isinstance(param, dict) and "type" in param:
        raw_type = param["type"]
        if isinstance(raw_type, list):
            if raw_type and all(
                isinstance(t, str) and t.strip().lower() in _string_types
                for t in raw_type
            ):
                return param_value
            param_type = str(raw_type).strip().lower()
        else:
            param_type = str(raw_type).strip().lower()
            if param_type in _string_types:
                return param_value

    if param_value.lower() == "null":
        return None

    if not param:
        return param_value

    if param_type is None:
        try:
            value = json.loads(param_value)
        except json.JSONDecodeError:
            return param_value
        return value if isinstance(value, (dict, list)) else param_value

    if (
        param_type.startswith("int")
        or param_type.startswith("uint")
        or param_type.startswith("long")
        or param_type.startswith("short")
        or param_type.startswith("unsigned")
    ):
        float_param_value = float(param_value)
        int_param_value = int(float_param_value)
        if float_param_value - int_param_value != 0:
            raise ValueError(f"Invalid integer literal {param_value!r}")
        return int_param_value
    elif param_type.startswith("num") or param_type.startswith("float"):
        float_param_value = float(param_value)
        int_param_value = int(float_param_value)
        return (
            float_param_value
            if (float_param_value - int_param_value) != 0
            else int_param_value
        )
    elif param_type in _bool_types:
        return param_value.lower() == "true"
    else:
        if (
            param_type in _obj_types
            or param_type.startswith("dict")
            or param_type.startswith("list")
        ):
            try:
                return json.loads(param_value, strict=False)
            except json.JSONDecodeError:
                pass

        try:
            return ast.literal_eval(param_value)
        except (ValueError, SyntaxError):
            return param_value


def _parse_xml_function_call(function_call_str: str, tools: Optional[Any]):
    name_match = _name_regex.match(function_call_str)
    if name_match is None:
        raise ValueError("No function name provided.")
    function_name = name_match.group(1)
    param_config = _get_arguments_config(function_name, tools)
    parameters = function_call_str[name_match.end() :]
    param_dict = {}
    for match_text in _parameter_regex.findall(parameters):
        param_match = _name_regex.match(match_text)
        if param_match is None:
            continue
        param_name = param_match.group(1)
        param_value = str(match_text[param_match.end() :])
        if param_value.startswith("\n"):
            param_value = param_value[1:]
        if param_value.endswith("\n"):
            param_value = param_value[:-1]

        param_dict[param_name] = _convert_param_value(
            param_value, param_name, param_config
        )
    return dict(name=function_name, arguments=param_dict)


tool_call_start = "<tool_call>"

tool_call_end = "</tool_call>"


def parse_tool_call(
    model_output: str,
    tools: Optional[Any] = None,
):
    match = _function_regex.findall(model_output)
    if not match:
        raise ValueError("No function provided.")
    return _parse_xml_function_call(match[0], tools)
