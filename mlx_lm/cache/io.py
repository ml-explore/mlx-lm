# Copyright © 2026 Apple Inc.

import dataclasses
import json
from typing import Any, Mapping, Sequence

import mlx.core as mx

from mlx_lm.cache.kv.encodings import Encoding, IdentityEncoding, QuantizedEncoding
from mlx_lm.cache.kv.storage import StoredTokens

__all__ = ["SavedSequence", "read_metadata", "save", "load"]

# The safetensors metadata key that holds the layout of the saved arrays.
_LAYOUT_KEY = "mlx_lm.sequence"
_VERSION = 1
_ENCODINGS = {
    encoding.__name__: encoding for encoding in (IdentityEncoding, QuantizedEncoding)
}


@dataclasses.dataclass(frozen=True, kw_only=True)
class SavedSequence:
    """A saved sequence: what each storage keeps of it, and its length."""

    contents: tuple[Any, ...]
    length: int


def read_metadata(file_name: str) -> dict[str, str]:
    """The caller's metadata of a saved sequence, without reading its arrays."""
    # Loading is lazy: it reads only the header.
    _, metadata = mx.load(file_name, return_metadata=True)
    _layout(metadata, file_name=file_name)
    return {key: value for key, value in metadata.items() if key != _LAYOUT_KEY}


def save(
    file_name: str,
    contents: Sequence[Any],
    *,
    length: int,
    metadata: Mapping[str, str] | None = None,
) -> None:
    """Save ``contents``, one per storage as ``Storage.read_sequence`` gives them,
    of a sequence of ``length`` tokens."""
    arrays = {}
    storages = []
    for index, part in enumerate(contents):
        if isinstance(part, StoredTokens):
            storages.append(_rows_layout(part))
            for range_index, rows in enumerate(part.rows):
                for name, encoded in rows.items():
                    leaves = encoded if isinstance(encoded, tuple) else (encoded,)
                    for leaf, array in enumerate(leaves):
                        arrays[f"{index}.{range_index}.{name}.{leaf}"] = array
        else:
            storages.append({"states": len(part)})
            for state, array in enumerate(part):
                arrays[f"{index}.{state}"] = array

    layout = {"version": _VERSION, "length": length, "storages": storages}
    metadata = {} if metadata is None else metadata
    if _LAYOUT_KEY in metadata:
        raise ValueError(f"The metadata key {_LAYOUT_KEY} is the format's own.")
    mx.save_safetensors(
        file_name, arrays, {**metadata, _LAYOUT_KEY: json.dumps(layout)}
    )


def load(file_name: str) -> SavedSequence:
    """The sequence saved in ``file_name``."""
    arrays, metadata = mx.load(file_name, return_metadata=True)
    layout = _layout(metadata, file_name=file_name)
    try:
        contents = []
        for index, storage in enumerate(layout["storages"]):
            if "states" in storage:
                states = range(storage["states"])
                contents.append(tuple(arrays[f"{index}.{state}"] for state in states))
            else:
                contents.append(_rows(storage, arrays, index=index))
        return SavedSequence(contents=tuple(contents), length=layout["length"])
    except KeyError as error:
        raise ValueError(
            f"{file_name} has no {error}: it isn't a whole saved sequence."
        ) from error


def _layout(metadata: Mapping[str, str], *, file_name: str) -> dict[str, Any]:
    """The layout of a saved sequence's arrays, in this version of the format."""
    if _LAYOUT_KEY not in metadata:
        raise ValueError(
            f"{file_name} holds no saved sequence. A prompt cache saved by an older "
            "mlx-lm must be saved again with mlx_lm.cache_prompt."
        )
    layout = json.loads(metadata[_LAYOUT_KEY])
    if layout.get("version") != _VERSION:
        raise ValueError(
            f"{file_name} has version {layout.get('version')!r} of the format, "
            f"not {_VERSION}."
        )
    return layout


def _rows_layout(part: StoredTokens) -> dict[str, Any]:
    """How a token storage's rows are saved: everything but the arrays."""
    encoding = part.encoding
    if type(encoding).__name__ not in _ENCODINGS:
        raise ValueError(f"Rows in {encoding} can't be saved.")
    first = part.rows[0] if part.rows else {}
    return {
        "ranges": [list(span) for span in part.ranges],
        "encoding": [type(encoding).__name__, dataclasses.asdict(encoding)],
        "leaves": {
            name: len(encoded) if isinstance(encoded, tuple) else None
            for name, encoded in first.items()
        },
    }


def _rows(
    storage: dict[str, Any], arrays: Mapping[str, mx.array], *, index: int
) -> StoredTokens:
    """A token storage's saved rows, as ``_rows_layout`` described them."""
    encoding_name, fields = storage["encoding"]
    if encoding_name not in _ENCODINGS:
        raise ValueError(f"Rows in {encoding_name} can't be loaded.")
    encoding: Encoding = _ENCODINGS[encoding_name](**fields)

    rows = []
    for range_index, _ in enumerate(storage["ranges"]):
        range_rows = {}
        for name, count in storage["leaves"].items():
            prefix = f"{index}.{range_index}.{name}"
            if count is None:
                range_rows[name] = arrays[f"{prefix}.0"]
            else:
                range_rows[name] = tuple(
                    arrays[f"{prefix}.{leaf}"] for leaf in range(count)
                )
        rows.append(range_rows)

    return StoredTokens(
        ranges=tuple((start, stop) for start, stop in storage["ranges"]),
        rows=tuple(rows),
        encoding=encoding,
    )
