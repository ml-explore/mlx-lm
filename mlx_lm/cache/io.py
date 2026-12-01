# Copyright © 2026 Apple Inc.

import dataclasses
import json
import os
import tempfile
from typing import Any, Mapping

import mlx.core as mx

from mlx_lm.cache.kv.encodings import Encoding, IdentityEncoding, QuantizedEncoding
from mlx_lm.cache.kv.storage import StoredTokens
from mlx_lm.cache.model_cache import ModelCache

__all__ = ["read_metadata", "save_sequence", "load_sequence"]

# The safetensors metadata key that holds the layout of the saved arrays.
_LAYOUT_KEY = "mlx_lm.sequence"
_VERSION = 1
_ENCODINGS = {
    encoding.__name__: encoding for encoding in (IdentityEncoding, QuantizedEncoding)
}


def read_metadata(file_name: str) -> dict[str, str]:
    """The caller's metadata of a saved sequence, without reading its arrays."""
    # Loading is lazy: it reads only the header.
    _, metadata = mx.load(file_name, return_metadata=True)
    _layout(metadata, file_name=file_name)
    return {key: value for key, value in metadata.items() if key != _LAYOUT_KEY}


def save_sequence(
    cache: ModelCache,
    file_name: str,
    *,
    sequence: int,
    metadata: Mapping[str, str] | None = None,
) -> None:
    """Save what each of ``cache``'s storages keeps of ``sequence``, as stored."""
    metadata = {} if metadata is None else metadata
    if _LAYOUT_KEY in metadata:
        raise ValueError(f"The metadata key {_LAYOUT_KEY} is the format's own.")

    arrays = {}
    storages = []
    for index, part in enumerate(cache.read_sequence(sequence)):
        if isinstance(part, StoredTokens):
            storages.append(_rows_layout(part))
            for range_index, rows in enumerate(part.rows):
                for name, encoded in rows.items():
                    for leaf, array in enumerate(encoded):
                        arrays[f"{index}.{range_index}.{name}.{leaf}"] = array
        elif isinstance(part, tuple) and all(
            isinstance(array, mx.array) for array in part
        ):
            storages.append({"states": len(part)})
            for state, array in enumerate(part):
                arrays[f"{index}.{state}"] = array
        else:
            raise ValueError(
                f"Storage {index} keeps a {type(part).__name__}, which this format "
                "can't save."
            )

    layout = {
        "version": _VERSION,
        "length": cache.lengths[sequence],
        "longest": cache.longest[sequence],
        "storages": storages,
    }
    # The name mx.save_safetensors would give the file.
    if not file_name.endswith(".safetensors"):
        file_name += ".safetensors"
    # Written aside and moved in place: a reader sees the old file or the new
    # one, whole.
    parent = os.path.dirname(os.path.abspath(file_name))
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        written = os.path.join(directory, os.path.basename(file_name))
        mx.save_safetensors(
            written, arrays, {**metadata, _LAYOUT_KEY: json.dumps(layout)}
        )
        os.replace(written, file_name)


def load_sequence(cache: ModelCache, file_name: str) -> int:
    """Add the sequence saved in ``file_name`` to ``cache``; returns its index."""
    arrays, metadata = mx.load(file_name, return_metadata=True)
    layout = _layout(metadata, file_name=file_name)
    try:
        contents = []
        for index, storage in enumerate(layout["storages"]):
            if "states" in storage:
                states = range(_non_negative(storage["states"]))
                contents.append(tuple(arrays[f"{index}.{state}"] for state in states))
            else:
                contents.append(_rows(storage, arrays, index=index))
        length = _non_negative(layout["length"])
        longest = _non_negative(layout["longest"])
    except KeyError as error:
        raise ValueError(
            f"{file_name} has no {error}: it isn't a whole saved sequence."
        ) from error
    except (AttributeError, TypeError) as error:
        raise ValueError(f"{file_name} has a malformed layout: {error}") from error

    sequence = cache.add_sequence(contents, length=length, longest=longest)
    # Loading is lazy: read the file before it can change.
    mx.eval(arrays)
    return sequence


def _layout(metadata: Mapping[str, str], *, file_name: str) -> dict[str, Any]:
    """The layout of a saved sequence's arrays, in this version of the format."""
    if _LAYOUT_KEY not in metadata:
        raise ValueError(
            f"{file_name} holds no saved sequence. A prompt cache saved by an older "
            "mlx-lm must be saved again with mlx_lm.cache_prompt."
        )

    try:
        layout = json.loads(metadata[_LAYOUT_KEY])
    except json.JSONDecodeError as error:
        raise ValueError(f"{file_name} has a malformed layout: {error}") from error
    if not isinstance(layout, dict):
        raise ValueError(
            f"{file_name} has a malformed layout: a {type(layout).__name__}, not a "
            "mapping."
        )

    # Only an int: a float or a bool may equal it too.
    version = layout.get("version")
    if type(version) is not int or version != _VERSION:
        raise ValueError(
            f"{file_name} has version {version!r} of the format, not {_VERSION}."
        )
    return layout


def _encoding_layout(encoding: Encoding) -> list[Any]:
    """How an encoding is saved: its class name and fields."""
    if type(encoding) not in _ENCODINGS.values():
        raise ValueError(f"Rows in {encoding} can't be saved.")
    return [type(encoding).__name__, dataclasses.asdict(encoding)]


def _rows_layout(part: StoredTokens) -> dict[str, Any]:
    """How a token storage's rows are saved: everything but the arrays."""
    return {
        "ranges": [list(span) for span in part.ranges],
        "encoding": _encoding_layout(part.encoding),
        "leaves": [
            {name: len(encoded) for name, encoded in rows.items()} for rows in part.rows
        ],
    }


def _encoding(name: str, fields: dict[str, Any]) -> Encoding:
    """The encoding ``_encoding_layout`` saved."""
    if name not in _ENCODINGS:
        raise ValueError(f"Rows in {name} can't be loaded.")
    return _ENCODINGS[name](**fields)


def _rows(
    storage: dict[str, Any], arrays: Mapping[str, mx.array], *, index: int
) -> StoredTokens:
    """A token storage's saved rows, as ``_rows_layout`` described them."""
    rows = []
    for range_index, leaves in enumerate(storage["leaves"]):
        range_rows = {}
        for name, count in leaves.items():
            prefix = f"{index}.{range_index}.{name}"
            range_rows[name] = tuple(
                arrays[f"{prefix}.{leaf}"] for leaf in range(_non_negative(count))
            )
        rows.append(range_rows)

    return StoredTokens(
        ranges=tuple(
            (_non_negative(start), _non_negative(stop))
            for start, stop in storage["ranges"]
        ),
        rows=tuple(rows),
        encoding=_encoding(*storage["encoding"]),
    )


def _non_negative(value: Any) -> int:
    """``value``, if it's an int, not a bool, and not negative."""
    if type(value) is not int or value < 0:
        raise ValueError(f"{value!r} in a saved layout isn't a non-negative int.")
    return value
