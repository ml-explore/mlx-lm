# Copyright © 2026 Apple Inc.

"""MongrelKV v1/v2 sparse KV and hybrid recurrent-state (MHSP/CHSP) support for mlx-lm."""

from __future__ import annotations

import errno
import hashlib
import hmac
import json
import logging
import math
import os
import re
import stat
import struct
import sys
import threading
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import mlx.core as mx
import numpy as np

from .cache import ArraysCache, CacheList, KVCache, RotatingKVCache, make_prompt_cache

logger = logging.getLogger(__name__)

DEFAULT_DIGEST_CACHE_MAX_ENTRIES = 256
DEFAULT_DIGEST_CACHE_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_PATH_META_CACHE_MAX_ENTRIES = 1024
DEFAULT_PATH_META_CACHE_MAX_BYTES = 16 * 1024 * 1024
DEFAULT_IMMUTABLE_CACHE_MAX_ENTRIES = 256
DEFAULT_IMMUTABLE_CACHE_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_HYDRATED_CACHE_MAX_ENTRIES = 16
DEFAULT_HYDRATED_CACHE_MAX_BYTES = 2 * 1024 * 1024 * 1024

__all__ = [
    "BASE_FINGERPRINT_FILENAME",
    "BASE_FINGERPRINT_SCHEMA_V1",
    "BASE_FINGERPRINT_SCHEMA_V2",
    "BOLT_KV_HEADS",
    "CHSP_FIXED_HEADER_BYTES",
    "CHSP_MAGIC",
    "DEFAULT_DIGEST_CACHE_MAX_BYTES",
    "DEFAULT_DIGEST_CACHE_MAX_ENTRIES",
    "DEFAULT_HYDRATED_CACHE_MAX_BYTES",
    "DEFAULT_HYDRATED_CACHE_MAX_ENTRIES",
    "DEFAULT_IMMUTABLE_CACHE_MAX_BYTES",
    "DEFAULT_IMMUTABLE_CACHE_MAX_ENTRIES",
    "DEFAULT_PATH_META_CACHE_MAX_BYTES",
    "DEFAULT_PATH_META_CACHE_MAX_ENTRIES",
    "GLOBAL_LAYERS",
    "HYBRID_ENVELOPE_BYTES",
    "HYBRID_FINGERPRINT_BYTES",
    "HYBRID_FLAG_ENABLE_THINKING",
    "HYBRID_FLAG_RECURRENT_QUANT_BF16",
    "HYBRID_FLAG_RECURRENT_QUANT_INT8_G32",
    "HYBRID_FLAG_RECURRENT_QUANT_MASK",
    "HYBRID_RECURRENT_GROUP_SIZE",
    "HYBRID_STATE_PAGE_VERSION_V1",
    "HYBRID_STATE_PAGE_VERSION_V2",
    "MAX_DECODED_BYTES",
    "MAX_HMAC_KEY_BYTES",
    "MAX_HYBRID_PAGE_BYTES",
    "MAX_MANIFEST_BYTES",
    "MAX_MONGREL_KV_BLOB_BYTES",
    "MONGRELKV_SALT_PREFIX",
    "STANDARD_SALT_ESCAPE_PREFIX",
    "MHSP_FIXED_HEADER_BYTES",
    "MHSP_INDEXER_RING_ENTRIES",
    "MHSP_LAYER_ROW_BYTES",
    "MHSP_MAGIC",
    "MHSP_PRESENCE_CONV",
    "MHSP_PRESENCE_GDN",
    "MHSP_PRESENCE_INDEXER",
    "MHSP_PRESENCE_KV",
    "MKKV_HEADER_BYTES",
    "MKKV_MAGIC",
    "MKKV_QUANT_MIXED_V2",
    "MKKV_V1_LAYER_DESC_BYTES",
    "MKKV_V2_LAYER_DESC_BYTES",
    "MKKV_VERSION_V1",
    "MKKV_VERSION_V2",
    "SCOPE_LAYERS",
    "SCOPE_TO_WIRE_ID",
    "WIRE_ID_TO_SCOPE",
    "CascadeAttnLayer",
    "CascadeHeader",
    "CascadeKvType",
    "CascadeMambaLayer",
    "CascadeStatePage",
    "HybridEnvelope",
    "HybridRecurrentQuant",
    "KvQuantKind",
    "LoadedMongrelKVPage",
    "MongrelKVCompatibilityError",
    "MongrelKVError",
    "MongrelKVHydrationResult",
    "MongrelKVCapabilities",
    "MongrelKVIntegrityError",
    "MongrelKVLayer",
    "MongrelKVPage",
    "MongrelKVPageCache",
    "MongrelKVSecurityError",
    "MongrelKVValidationError",
    "Qwen4GdnState",
    "Qwen4Header",
    "Qwen4IndexerState",
    "Qwen4KvType",
    "Qwen4LayerRow",
    "Qwen4LayerState",
    "Qwen4StatePage",
    "bf16_bytes_to_f32",
    "canonical_manifest_signing_bytes",
    "compute_base_vo_fingerprint",
    "compute_combined_page_checksum",
    "compute_crc32",
    "compute_mongrelkv_cache_key",
    "compute_prefix_cache_isolation_salt",
    "compute_sha256_hex",
    "compute_system_prompt_sha256",
    "decode_hybrid_kv_tensor",
    "dequantize_mkkv_tensor",
    "dequantize_recurrent_state",
    "describe_mongrelkv_capabilities",
    "encode_chsp",
    "encode_hybrid_kv_tensor",
    "encode_mhsp",
    "encode_mkkv_v1",
    "encode_mkkv_v2",
    "enforce_mongrel_kv_thinking_disabled",
    "escape_standard_cache_salt",
    "estimate_parsed_page_expanded_bytes",
    "extract_chat_system_prompt",
    "extract_chsp_page",
    "extract_mhsp_page",
    "extract_mkkv_page",
    "extract_mongrelkv_page",
    "f16_u16_to_f32",
    "f32_to_bf16_bytes",
    "f32_to_f16_u16",
    "hydrate_prompt_cache",
    "is_global_layer",
    "load_hmac_key_file",
    "load_mongrelkv_page",
    "match_tok_hist_prefix_le32",
    "pack_tok_hist_le32",
    "parse_chsp",
    "parse_mhsp",
    "parse_mkkv",
    "parse_mongrelkv_page",
    "parse_mongrelkv_page_metadata",
    "prepare_and_hydrate_prompt_cache",
    "quantize_mkkv_tensor",
    "quantize_recurrent_state",
    "read_base_fingerprint",
    "rebase_partial_rope_keys",
    "resolve_local_model_base_fingerprint",
    "resolve_max_blob_bytes",
    "resolve_max_decoded_bytes",
    "resolve_mongrelkv_page_path",
    "scope_has_local_layers",
    "sign_manifest_hmac",
    "validate_mkkv_tensor_bytes",
    "validate_recurrent_state_bytes",
    "verify_blob_digests",
    "verify_crc32",
    "verify_effective_system_prompt",
    "verify_local_model_base_fingerprint",
    "verify_manifest_hmac",
    "verify_page_security",
    "warmup_mongrelkv_mlx",
]

# Wire format constants matching Mindfall's canonical Rust codecs.
MKKV_MAGIC = b"MKKV"
MKKV_VERSION_V1 = 1
MKKV_VERSION_V2 = 2
MKKV_QUANT_MIXED_V2 = 0xFF
MKKV_HEADER_FMT = "<4sHBBHHIHH"
MKKV_HEADER_BYTES = struct.calcsize(MKKV_HEADER_FMT)  # 20
MKKV_V1_LAYER_DESC_FMT = "<HHBBIIII"
MKKV_V1_LAYER_DESC_BYTES = struct.calcsize(MKKV_V1_LAYER_DESC_FMT)  # 22
MKKV_V2_LAYER_DESC_FMT = "<HHBBBBIIII"
MKKV_V2_LAYER_DESC_BYTES = struct.calcsize(MKKV_V2_LAYER_DESC_FMT)  # 24

# Default MKKV wire and worst-case FP32 decoded ceilings.
# Note: parse_mkkv performs zero eager CPU FP32 allocation and MLX hydration
# stages directly into native model dtype (typically BF16/FP16 = 2 B/elem),
# while layer_decoded accounts for worst-case FP32 (4 B/elem) materialization.
# Defaults support 30B-70B models at 4K-32K context out of the box and can be
# overridden via MONGRELKV_MAX_BLOB_BYTES / MONGRELKV_MAX_DECODED_BYTES or
# per-call max_blob_bytes / max_decoded_bytes keyword arguments.
MAX_MONGREL_KV_BLOB_BYTES = 1 * 1024 * 1024 * 1024
MAX_DECODED_BYTES = 4 * 1024 * 1024 * 1024
_MAX_CONFIGURABLE_BYTE_LIMIT = min(1 << 40, sys.maxsize - 1)
_POSITIVE_INT_RE = re.compile(r"^[0-9]+$")
_BLOB_LIMIT_OVERRIDE_HINT = (
    "set MONGRELKV_MAX_BLOB_BYTES or pass max_blob_bytes=... to override"
)
_DECODED_LIMIT_OVERRIDE_HINT = (
    "set MONGRELKV_MAX_DECODED_BYTES or pass max_decoded_bytes=... to override"
)
MAX_MODEL_SHARD_BYTES = 128 * 1024 * 1024 * 1024
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_HMAC_KEY_BYTES = 4096
MONGRELKV_SALT_PREFIX = "mongrelkv:"
STANDARD_SALT_ESCAPE_PREFIX = "standard:"
MAX_HEAD_DIM = 2048
BOLT_KV_HEADS = 2
BOLT_LOCAL_HEAD_DIM = 256
BOLT_GLOBAL_HEAD_DIM = 512

GLOBAL_LAYERS = frozenset({5, 11, 17, 23, 29, 35, 41})

SCOPE_LAYERS: Dict[str, Tuple[int, ...]] = {
    "full_0_23": tuple(range(24)),
    "top_17_23": (17, 18, 19, 20, 21, 22, 23),
    "donor_22_23": (22, 23),
    "donor_23_only": (23,),
    "fa_5_11_17_23": (5, 11, 17, 23),
    "fa_plus_22": (5, 11, 17, 22, 23),
    "fa_plus_top17": (5, 11, 17, 18, 19, 20, 21, 22, 23),
    "top_11_23": tuple(range(11, 24)),
}

GENERIC_GLOBAL_SCOPE = "generic_global"
MAX_GENERIC_GLOBAL_LAYERS = 64

SCOPE_TO_WIRE_ID: Dict[str, int] = {
    "full_0_23": 0,
    "top_17_23": 1,
    "donor_22_23": 2,
    "donor_23_only": 3,
    "fa_5_11_17_23": 4,
    "fa_plus_22": 5,
    "fa_plus_top17": 6,
    "top_11_23": 7,
    GENERIC_GLOBAL_SCOPE: 8,
}
WIRE_ID_TO_SCOPE: Dict[int, str] = {v: k for k, v in SCOPE_TO_WIRE_ID.items()}

# Hybrid state page (CHSP / MHSP) wire constants.
CHSP_MAGIC = b"CHSP"
MHSP_MAGIC = b"MHSP"
HYBRID_STATE_PAGE_VERSION_V1 = 1
HYBRID_STATE_PAGE_VERSION_V2 = 2
MAX_HYBRID_PAGE_BYTES = 1 * 1024 * 1024 * 1024
HYBRID_ENVELOPE_FMT = "<4sHHIIII32s32s32s32s"
HYBRID_ENVELOPE_BYTES = struct.calcsize(HYBRID_ENVELOPE_FMT)  # 152
HYBRID_FINGERPRINT_BYTES = 32
HYBRID_RECURRENT_GROUP_SIZE = 32

HYBRID_FLAG_ENABLE_THINKING = 0x0001
HYBRID_FLAG_RECURRENT_QUANT_MASK = 0x000E
HYBRID_FLAG_RECURRENT_QUANT_INT8_G32 = 0x0002
HYBRID_FLAG_RECURRENT_QUANT_BF16 = 0x0004

MHSP_FIXED_HEADER_FMT = "<18IBBBB"
MHSP_FIXED_HEADER_BYTES = struct.calcsize(MHSP_FIXED_HEADER_FMT)  # 76
MHSP_LAYER_ROW_FMT = "<HBBIII"
MHSP_LAYER_ROW_BYTES = struct.calcsize(MHSP_LAYER_ROW_FMT)  # 16
MHSP_INDEXER_RING_ENTRIES = 64

MHSP_PRESENCE_KV = 0b0001
MHSP_PRESENCE_INDEXER = 0b0010
MHSP_PRESENCE_GDN = 0b0100
MHSP_PRESENCE_CONV = 0b1000

MHSP_LAYER_TYPE_GDN = 1
MHSP_LAYER_TYPE_QSA = 2
MHSP_LAYER_TYPE_MTP = 3

CHSP_FIXED_HEADER_FMT = "<13IBBHH"
CHSP_FIXED_HEADER_BYTES = struct.calcsize(CHSP_FIXED_HEADER_FMT)  # 58

BASE_FINGERPRINT_FILENAME = "mindfall_base_fingerprint.json"
BASE_FINGERPRINT_SCHEMA_V1 = "mindfall.base_vo_fingerprint.v1"
BASE_FINGERPRINT_SCHEMA_V2 = "mindfall.base_vo_fingerprint.v2"
SUPPORTED_BASE_FINGERPRINT_SCHEMAS = (
    BASE_FINGERPRINT_SCHEMA_V1,
    BASE_FINGERPRINT_SCHEMA_V2,
)

_VO_WEIGHT_NAME_RE = re.compile(
    r"(?:^|\.)layers\.(?:5|11|17|23|29|35|41)\.self_attn\.(?:q_proj|k_proj|v_proj|o_proj)\.weight$"
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX8_RE = re.compile(r"^(?:0x)?[0-9a-f]{1,8}$")

# Canonical MemoryPageManifest field order matching Mindfall Rust `serde_json::to_vec`.
_MANIFEST_REQUIRED_FIELDS: Tuple[Tuple[str, Any], ...] = (
    ("memory_id", 0),
    ("revision_id", 0),
    ("parent_id", None),
    ("lineage_id", 0),
    ("principal_scope", [0, 0]),
    ("policy_generation", 0),
    ("transaction_generation", 0),
    ("valid_from_ts", 0),
    ("valid_to_ts", 0),
    ("content_hash", ""),
    ("source_byte_ranges", []),
    ("tokenizer_fingerprint", ""),
    ("token_ids", []),
    ("byte_token_map", []),
    ("embedder_fingerprint", ""),
    ("representation_kind", ""),
    ("model_fingerprint", ""),
    ("adapter_fingerprint", None),
    ("layer_set", []),
    ("shape", []),
    ("dtype", ""),
    ("quantization", ""),
    ("position_contract", ""),
    ("payload_reference", ""),
    ("checksum", ""),
)

_MANIFEST_OPTIONAL_FIELDS: Tuple[Tuple[str, str], ...] = (
    ("manifest_schema", "opt"),
    ("ordered_revisions", "ordered_revisions"),
    ("prefix_token_sha256", "opt"),
    ("n_pos", "opt"),
    ("tmax", "opt"),
    ("enable_thinking", "opt"),
    ("separator", "opt"),
    ("family", "opt"),
    ("question_sha256", "opt"),
    ("system_prompt_sha256", "opt"),
    ("chunk_spans", "chunk_spans"),
    ("rank0_chunk_id", "opt"),
    ("chunk_layout_unknown", "bool_true"),
    ("constituent_memory_ids", "nonempty_list"),
    ("captured_token_origin", "opt"),
    ("base_fingerprint", "base_fingerprint"),
)

_BASE_FINGERPRINT_KEYS: Tuple[str, ...] = (
    "schema",
    "base_model_name_or_path",
    "vo_basis_sha256",
    "is_oscar_rv_folded",
    "rotation_kind",
    "rotation_layers",
    "rotation_sha256",
)

_ORDERED_REVISION_KEYS: Tuple[str, ...] = (
    "memory_id",
    "revision_id",
    "lineage_id",
    "content_hash",
    "valid_from_ts",
    "valid_to_ts",
    "repo_id",
)

_CHUNK_SPAN_KEYS: Tuple[str, ...] = ("id", "start", "end")

_MANIFEST_ALL_ALLOWED_KEYS = frozenset(
    {k for k, _ in _MANIFEST_REQUIRED_FIELDS}
    | {k for k, _ in _MANIFEST_OPTIONAL_FIELDS}
    | {"manifest_hmac_hex"}
)
_BASE_FINGERPRINT_ALLOWED_KEYS = frozenset(_BASE_FINGERPRINT_KEYS)
_ORDERED_REVISION_ALLOWED_KEYS = frozenset(_ORDERED_REVISION_KEYS)
_CHUNK_SPAN_ALLOWED_KEYS = frozenset(_CHUNK_SPAN_KEYS)


class MongrelKVError(ValueError):
    """Base fail-closed error for MongrelKV parsing, verification, and hydration."""


class MongrelKVValidationError(MongrelKVError):
    """Malformed binary wire payload, out-of-bounds length, or non-finite value."""


class MongrelKVIntegrityError(MongrelKVError):
    """CRC32, SHA-256, or manifest checksum verification failed."""


class MongrelKVSecurityError(MongrelKVError):
    """Path allowlist, fingerprint, or system_prompt_sha256 verification failed."""


class MongrelKVCompatibilityError(MongrelKVError):
    """Page geometry, layer type, RoPE contract, or cache state mismatches model."""


class KvQuantKind(IntEnum):
    """MKKV tensor quantization kinds (v1 wire IDs are 0/1/2; v2 IDs are 1/2/3)."""

    BF16 = 0
    INT8_G32 = 1
    INT4_G32 = 2

    @classmethod
    def from_v1_u8(cls, value: int) -> "KvQuantKind":
        if value == 0:
            return cls.BF16
        if value == 1:
            return cls.INT8_G32
        if value == 2:
            return cls.INT4_G32
        raise MongrelKVValidationError(f"Unknown MKKV v1 quant_id {value}")

    @classmethod
    def from_v2_u8(cls, value: int) -> "KvQuantKind":
        if value == 1:
            return cls.BF16
        if value == 2:
            return cls.INT8_G32
        if value == 3:
            return cls.INT4_G32
        raise MongrelKVValidationError(
            f"Invalid MKKV v2 layer_quant_id {value} (expected 1=bf16, 2=int8_g32, 3=int4_g32)"
        )

    @classmethod
    def from_str(cls, raw: str) -> "KvQuantKind":
        norm = str(raw).strip().lower()
        if norm == "bf16":
            return cls.BF16
        if norm == "int8_g32":
            return cls.INT8_G32
        if norm == "int4_g32":
            return cls.INT4_G32
        raise MongrelKVValidationError(f"Unknown MKKV quantization kind {raw!r}")

    def as_v1_u8(self) -> int:
        return int(self.value)

    def as_v2_u8(self) -> int:
        return int(self.value) + 1

    @property
    def group_size(self) -> int:
        return 0 if self == KvQuantKind.BF16 else 32

    @property
    def label(self) -> str:
        if self == KvQuantKind.BF16:
            return "bf16"
        if self == KvQuantKind.INT8_G32:
            return "int8_g32"
        return "int4_g32"


class HybridRecurrentQuant(IntEnum):
    """Disk storage layout for MHSP/CHSP recurrent state matrices."""

    FP32 = 0
    INT8_G32 = 1
    BF16 = 2

    @property
    def wire_version(self) -> int:
        return (
            HYBRID_STATE_PAGE_VERSION_V1
            if self == HybridRecurrentQuant.FP32
            else HYBRID_STATE_PAGE_VERSION_V2
        )

    @property
    def wire_flags(self) -> int:
        if self == HybridRecurrentQuant.FP32:
            return 0
        if self == HybridRecurrentQuant.INT8_G32:
            return HYBRID_FLAG_RECURRENT_QUANT_INT8_G32
        return HYBRID_FLAG_RECURRENT_QUANT_BF16

    @property
    def label(self) -> str:
        if self == HybridRecurrentQuant.FP32:
            return "fp32"
        if self == HybridRecurrentQuant.INT8_G32:
            return "int8_g32"
        return "bf16"

    def encoded_byte_len(self, n_elements: int, what: str) -> int:
        if n_elements < 0:
            raise MongrelKVValidationError(
                f"{what} negative element count {n_elements}"
            )
        if self == HybridRecurrentQuant.FP32:
            return _checked_hybrid_byte_len((n_elements, 4), what)
        if self == HybridRecurrentQuant.BF16:
            return _checked_hybrid_byte_len((n_elements, 2), what)
        n_groups = (
            n_elements + HYBRID_RECURRENT_GROUP_SIZE - 1
        ) // HYBRID_RECURRENT_GROUP_SIZE
        total = n_groups * 2 + n_elements
        if total > MAX_HYBRID_PAGE_BYTES:
            raise MongrelKVValidationError(
                f"{what} byte size {total} exceeds {MAX_HYBRID_PAGE_BYTES}"
            )
        return total


class Qwen4KvType(IntEnum):
    """Attention KV layout for MHSP pages."""

    F16 = 0
    Q8_0 = 1

    @classmethod
    def from_u8(cls, value: int) -> "Qwen4KvType":
        if value == 0:
            return cls.F16
        if value == 1:
            return cls.Q8_0
        raise MongrelKVValidationError(f"Unknown MHSP kv_type {value}")

    def head_bytes(self, head_dim: int) -> int:
        if head_dim <= 0:
            raise MongrelKVValidationError(
                f"MHSP head_dim must be >= 1, got {head_dim}"
            )
        if self == Qwen4KvType.F16:
            return _checked_hybrid_byte_len((head_dim, 2), "MHSP FP16 head bytes")
        if head_dim % 32 != 0:
            raise MongrelKVValidationError(
                f"MHSP Q8_0 head_dim ({head_dim}) must be a multiple of 32"
            )
        return _checked_hybrid_byte_len((head_dim // 32, 34), "MHSP Q8_0 head bytes")


class CascadeKvType(IntEnum):
    """Attention KV layout for CHSP pages (kv_type=2 F32 is explicitly rejected)."""

    F16 = 0
    Q8_0 = 1

    @classmethod
    def from_u8(cls, value: int) -> "CascadeKvType":
        if value == 0:
            return cls.F16
        if value == 1:
            return cls.Q8_0
        if value == 2:
            raise MongrelKVValidationError(
                "CHSP kv_type 2 (F32) is rejected; served Cascade KV is F16 or Q8_0"
            )
        raise MongrelKVValidationError(f"Unknown CHSP kv_type {value}")

    def head_bytes(self, head_dim: int) -> int:
        if head_dim <= 0:
            raise MongrelKVValidationError(
                f"CHSP head_dim must be >= 1, got {head_dim}"
            )
        if self == CascadeKvType.F16:
            return _checked_hybrid_byte_len((head_dim, 2), "CHSP F16 head bytes")
        if head_dim % 32 != 0:
            raise MongrelKVValidationError(
                f"CHSP Q8_0 head_dim ({head_dim}) must be a multiple of 32"
            )
        return _checked_hybrid_byte_len((head_dim // 32, 34), "CHSP Q8_0 head bytes")


def is_global_layer(layer_id: int) -> bool:
    """Return True for global full-attention layers in Bolt E4B (42L)."""
    return int(layer_id) in GLOBAL_LAYERS


def scope_has_local_layers(scope: str) -> bool:
    """Return True if the named MKKV scope contains any local SWA layer."""
    if scope == GENERIC_GLOBAL_SCOPE:
        return False
    if scope not in SCOPE_LAYERS:
        raise MongrelKVValidationError(f"Unknown MKKV scope {scope!r}")
    return any(not is_global_layer(lid) for lid in SCOPE_LAYERS[scope])


def _checked_hybrid_byte_len(factors: Sequence[int], what: str) -> int:
    total = 1
    for f in factors:
        if f < 0:
            raise MongrelKVValidationError(f"{what} negative factor {f}")
        total *= int(f)
        if total > MAX_HYBRID_PAGE_BYTES:
            raise MongrelKVValidationError(
                f"{what} byte size {total} exceeds {MAX_HYBRID_PAGE_BYTES}"
            )
    return total


# ---------------------------------------------------------------------------
# Exact IEEE-754 conversions & quantization primitives
# ---------------------------------------------------------------------------


def f16_u16_to_f32(bits: int) -> float:
    """Exact IEEE-754 binary16 bit pattern to float32."""
    return float(struct.unpack("<e", struct.pack("<H", int(bits) & 0xFFFF))[0])


def f32_to_f16_u16(val: float) -> int:
    """Exact IEEE-754 float32 -> binary16 RNE matching Rust `f32_to_f16`."""
    try:
        raw = struct.pack("<f", float(val))
    except OverflowError:
        return 0xFC00 if float(val) < 0 else 0x7C00
    bits = struct.unpack("<I", raw)[0]
    sign = ((bits >> 31) & 1) << 15
    exp = (bits >> 23) & 0xFF
    frac = bits & 0x007FFFFF
    if exp == 0xFF:
        return sign | (0x7E00 if frac != 0 else 0x7C00)
    unb = exp - 127 + 15
    if unb >= 0x1F:
        return sign | 0x7C00
    if unb <= 0:
        if unb < -10:
            return sign
        mant = frac | 0x00800000
        shift = 14 - unb
        half_lsb = 1 << (shift - 1)
        rem_mask = (1 << shift) - 1
        out = mant >> shift
        rem = mant & rem_mask
        if rem > half_lsb or (rem == half_lsb and (out & 1) == 1):
            out += 1
        return sign | (out & 0xFFFF)
    h_exp = unb
    h_frac = frac >> 13
    rem = frac & 0x1FFF
    if rem > 0x1000 or (rem == 0x1000 and (h_frac & 1) == 1):
        h_frac += 1
        if h_frac == 0x0400:
            h_frac = 0
            h_exp += 1
            if h_exp >= 0x1F:
                return sign | 0x7C00
    return sign | (h_exp << 10) | h_frac


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round-to-nearest-even FP32 -> BF16 LE bytes, rejecting non-finite or RNE overflow."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(f32)):
        raise MongrelKVValidationError("BF16 input contains non-finite FP32 value")
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")
    if np.any((bf16 & np.uint16(0x7F80)) == np.uint16(0x7F80)):
        raise MongrelKVValidationError("BF16 RNE conversion overflowed to non-finite")
    return bf16.tobytes()


def _build_int4_byte_lut_i8() -> np.ndarray:
    """256x2 int8 lookup table mapping packed int4 byte -> (lo_s4, hi_s4)."""
    b = np.arange(256, dtype=np.int16)
    lo = b & 0x0F
    lo = np.where(lo >= 8, lo - 16, lo)
    hi = (b >> 4) & 0x0F
    hi = np.where(hi >= 8, hi - 16, hi)
    return np.stack((lo, hi), axis=1).astype(np.int8)


_INT4_BYTE_LUT_I8: np.ndarray = _build_int4_byte_lut_i8()
_INT4_BYTE_LUT_I8.setflags(write=False)


def bf16_bytes_to_f32(
    data: Union[bytes, bytearray, memoryview], shape: Tuple[int, ...]
) -> np.ndarray:
    """Decode BF16 LE bytes into FP32 array, rejecting any NaN/Inf (zero redundant copy)."""
    expected_elems = math.prod(shape)
    if len(data) != expected_elems * 2:
        raise MongrelKVValidationError(
            f"BF16 buffer length {len(data)} != expected {expected_elems * 2}"
        )
    u16 = np.frombuffer(data, dtype="<u2")
    if np.any((u16 & np.uint16(0x7F80)) == np.uint16(0x7F80)):
        raise MongrelKVValidationError("BF16 payload contains non-finite value")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(shape)


def _expected_mkkv_layer_lengths(
    quant: KvQuantKind, n_tokens: int, n_kv_heads: int, head_dim: int
) -> Tuple[int, int]:
    if n_tokens <= 0 or n_kv_heads <= 0 or head_dim <= 0:
        raise MongrelKVValidationError(
            f"Invalid MKKV geometry n_tokens={n_tokens} n_kv_heads={n_kv_heads} head_dim={head_dim}"
        )
    if head_dim > MAX_HEAD_DIM or head_dim % 2 != 0:
        raise MongrelKVValidationError(
            f"Invalid MKKV head_dim {head_dim} (must be even and <= {MAX_HEAD_DIM})"
        )
    n_el = n_tokens * n_kv_heads * head_dim
    if quant == KvQuantKind.BF16:
        return n_el * 2, 0
    if head_dim % 32 != 0:
        raise MongrelKVValidationError(
            f"MKKV {quant.label} head_dim ({head_dim}) must be a multiple of 32"
        )
    scales_len = (n_el // 32) * 2
    if quant == KvQuantKind.INT8_G32:
        return n_el, scales_len
    if n_el % 2 != 0:
        raise MongrelKVValidationError("MKKV int4_g32 element count must be even")
    return n_el // 2, scales_len


def quantize_mkkv_tensor(arr: np.ndarray, quant: KvQuantKind) -> Tuple[bytes, bytes]:
    """Pack a contiguous FP32 tensor into canonical MKKV `(data, scales_f16)` bytes."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(f32)):
        raise MongrelKVValidationError(
            "MKKV quantization input contains non-finite value"
        )
    if quant == KvQuantKind.BF16:
        return f32_to_bf16_bytes(f32), b""
    flat = f32.reshape(-1)
    if flat.size % 32 != 0:
        raise MongrelKVValidationError(
            f"MKKV {quant.label} element count {flat.size} must be divisible by 32"
        )
    groups = flat.reshape(-1, 32)
    amax = np.max(np.abs(groups), axis=1)
    qmax = np.float32(127.0 if quant == KvQuantKind.INT8_G32 else 7.0)
    raw_scales = np.where(amax > 0.0, amax / qmax, np.float32(1.0)).astype(np.float32)
    scales_f16 = raw_scales.astype("<f2")
    scales_u16 = scales_f16.view("<u2")
    if np.any((scales_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
        raise MongrelKVValidationError("MKKV quantization scale overflowed FP16")
    underflow = (amax > 0.0) & ((scales_u16 & np.uint16(0x7FFF)) == 0)
    scales_u16 = np.where(underflow, np.uint16(0x0001), scales_u16)
    scales_f16 = scales_u16.view("<f2")
    eff_scales = scales_f16.astype(np.float32)[:, None]
    eff_scales = np.where(eff_scales > 0.0, eff_scales, np.float32(1.0))
    scaled = np.rint(groups / eff_scales)
    if quant == KvQuantKind.INT8_G32:
        q_i8 = np.clip(scaled, -127.0, 127.0).astype(np.int8)
        return q_i8.tobytes(), scales_f16.tobytes()
    q_i8 = np.clip(scaled, -8.0, 7.0).astype(np.int8).reshape(-1)
    even = q_i8[0::2].astype(np.uint8) & np.uint8(0x0F)
    odd = q_i8[1::2].astype(np.uint8) & np.uint8(0x0F)
    packed = (even | (odd << np.uint8(4))).astype(np.uint8)
    return packed.tobytes(), scales_f16.tobytes()


def validate_mkkv_tensor_bytes(
    data: Union[bytes, bytearray, memoryview],
    scales_f16: Union[bytes, bytearray, memoryview],
    quant: KvQuantKind,
    shape: Tuple[int, int, int],
) -> None:
    """Validate canonical MKKV wire bytes and numeric invariants without allocating FP32 arrays."""
    if len(shape) != 3:
        raise MongrelKVValidationError(
            f"Expected 3D shape (n_tokens, n_kv_heads, head_dim), got {shape}"
        )
    exp_data_len, exp_scales_len = _expected_mkkv_layer_lengths(
        quant, shape[0], shape[1], shape[2]
    )
    if len(data) != exp_data_len or len(scales_f16) != exp_scales_len:
        raise MongrelKVValidationError(
            f"MKKV {quant.label} buffer length mismatch: got ({len(data)}, {len(scales_f16)}), "
            f"expected ({exp_data_len}, {exp_scales_len})"
        )
    if quant == KvQuantKind.BF16:
        u16 = np.frombuffer(data, dtype="<u2")
        if bool(np.any((u16 & np.uint16(0x7F80)) == np.uint16(0x7F80))):
            raise MongrelKVValidationError("BF16 tensor contains NaN or Inf (rejected)")
        return
    scales_u16 = np.frombuffer(scales_f16, dtype="<u2")
    if bool(np.any((scales_u16 & np.uint16(0x8000)) != 0)):
        raise MongrelKVValidationError("MKKV scales contain negative FP16 value")
    if bool(np.any((scales_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00))):
        raise MongrelKVValidationError("MKKV scales contain non-finite FP16 value")
    zero_scales = scales_u16 == 0
    if quant == KvQuantKind.INT8_G32:
        q_i8 = np.frombuffer(data, dtype=np.int8).reshape(-1, 32)
        if bool(np.any(q_i8 == np.int8(-128))):
            raise MongrelKVValidationError(
                "MKKV int8_g32 contains non-canonical quantized value -128"
            )
        if bool(np.any(zero_scales)) and bool(np.any(q_i8[zero_scales] != 0)):
            raise MongrelKVValidationError(
                "MKKV int8_g32 has zero scale with non-zero quantized element"
            )
    elif quant == KvQuantKind.INT4_G32:
        if bool(np.any(zero_scales)):
            packed = np.frombuffer(data, dtype=np.uint8).reshape(-1, 16)
            if bool(np.any(packed[zero_scales] != 0)):
                raise MongrelKVValidationError(
                    "MKKV int4_g32 has zero scale with non-zero quantized element"
                )
    else:
        raise MongrelKVValidationError(f"Unsupported MKKV quant kind {quant!r}")


def dequantize_mkkv_tensor(
    data: Union[bytes, bytearray, memoryview],
    scales_f16: Union[bytes, bytearray, memoryview],
    quant: KvQuantKind,
    shape: Tuple[int, int, int],
) -> np.ndarray:
    """Dequantize canonical MKKV `(data, scales_f16)` bytes to finite FP32 `[T, H_kv, D]`."""
    if len(shape) != 3:
        raise MongrelKVValidationError(
            f"Expected 3D shape (n_tokens, n_kv_heads, head_dim), got {shape}"
        )
    exp_data_len, exp_scales_len = _expected_mkkv_layer_lengths(
        quant, shape[0], shape[1], shape[2]
    )
    if len(data) != exp_data_len or len(scales_f16) != exp_scales_len:
        raise MongrelKVValidationError(
            f"MKKV {quant.label} buffer length mismatch: got ({len(data)}, {len(scales_f16)}), "
            f"expected ({exp_data_len}, {exp_scales_len})"
        )
    if quant == KvQuantKind.BF16:
        return bf16_bytes_to_f32(data, shape)
    scales_u16 = np.frombuffer(scales_f16, dtype="<u2")
    if np.any((scales_u16 & np.uint16(0x8000)) != 0):
        raise MongrelKVValidationError("MKKV scales contain negative FP16 value")
    if np.any((scales_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
        raise MongrelKVValidationError("MKKV scales contain non-finite FP16 value")
    scales = scales_u16.view("<f2").astype(np.float32)
    zero_scales = scales_u16 == 0
    if quant == KvQuantKind.INT8_G32:
        q_i8 = np.frombuffer(data, dtype=np.int8).reshape(-1, 32)
        if np.any(q_i8 == np.int8(-128)):
            raise MongrelKVValidationError(
                "MKKV int8_g32 contains non-canonical quantized value -128"
            )
        if np.any(zero_scales[:, None] & (q_i8 != 0)):
            raise MongrelKVValidationError(
                "MKKV int8_g32 has zero scale with non-zero quantized element"
            )
        out = (q_i8.astype(np.float32) * scales[:, None]).reshape(shape)
    else:
        packed = np.frombuffer(data, dtype=np.uint8)
        q_groups = _INT4_BYTE_LUT_I8[packed].reshape(-1, 32)
        if np.any(zero_scales[:, None] & (q_groups != 0)):
            raise MongrelKVValidationError(
                "MKKV int4_g32 has zero scale with non-zero quantized element"
            )
        out = (q_groups.astype(np.float32) * scales[:, None]).reshape(shape)
    if not np.all(np.isfinite(out)):
        raise MongrelKVValidationError(
            f"MKKV {quant.label} dequantization produced non-finite value"
        )
    return out


def encode_hybrid_kv_tensor(
    arr: np.ndarray, kv_type: Union[Qwen4KvType, CascadeKvType]
) -> bytes:
    """Encode `[n_pos, n_kv_heads, head_dim]` FP32 KV array into F16 or GGML Q8_0 bytes."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if f32.ndim != 3:
        raise MongrelKVValidationError(
            f"Hybrid KV tensor must be 3D [n_pos, n_kv_heads, head_dim], got {f32.shape}"
        )
    if not np.all(np.isfinite(f32)):
        raise MongrelKVValidationError(
            "Hybrid KV tensor contains non-finite FP32 value"
        )
    head_dim = f32.shape[2]
    if int(kv_type) == 0:  # F16
        f16 = f32.astype("<f2")
        if np.any((f16.view("<u2") & np.uint16(0x7C00)) == np.uint16(0x7C00)):
            raise MongrelKVValidationError("Hybrid F16 KV encode overflowed to Inf/NaN")
        return f16.tobytes()
    if head_dim % 32 != 0:
        raise MongrelKVValidationError(
            f"Hybrid Q8_0 KV head_dim ({head_dim}) must be a multiple of 32"
        )
    blocks = f32.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    scales_f32 = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(0.0)).astype(
        np.float32
    )
    scales_f16 = scales_f32.astype("<f2")
    scales_u16 = scales_f16.view("<u2")
    if np.any((scales_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
        raise MongrelKVValidationError("Hybrid Q8_0 KV scale overflowed FP16")
    # Clamp subnormal underflow on non-zero blocks to smallest positive FP16 subnormal.
    underflow = (amax > 0.0) & ((scales_u16 & np.uint16(0x7FFF)) == 0)
    scales_u16 = np.where(underflow, np.uint16(0x0001), scales_u16)
    scales_eff = scales_u16.view("<f2").astype(np.float32)[:, None]
    safe_s = np.where(scales_eff > 0.0, scales_eff, np.float32(1.0))
    q_i8 = np.where(
        scales_eff > 0.0,
        np.clip(np.rint(blocks / safe_s), -127.0, 127.0),
        0.0,
    ).astype(np.int8)
    n_blocks = blocks.shape[0]
    out = np.empty((n_blocks, 34), dtype=np.uint8)
    out[:, :2] = scales_u16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = q_i8.view(np.uint8)
    return out.tobytes()


def _validate_hybrid_kv_bytes_finite(
    raw: Union[bytes, bytearray, memoryview],
    kv_type: Union[Qwen4KvType, CascadeKvType],
    shape: Tuple[int, int, int],
) -> None:
    """Zero-copy vectorized finiteness check on hybrid F16 values or Q8_0 FP16 scales."""
    n_pos, n_kv_heads, head_dim = shape
    if n_pos <= 0 or n_kv_heads <= 0 or head_dim <= 0:
        raise MongrelKVValidationError(f"Invalid hybrid KV shape {shape}")
    if int(kv_type) == 0:  # F16
        exp_bytes = n_pos * n_kv_heads * head_dim * 2
        if len(raw) != exp_bytes:
            raise MongrelKVValidationError(
                f"Hybrid F16 KV length {len(raw)} != expected {exp_bytes}"
            )
        u16 = np.frombuffer(raw, dtype="<u2")
        if np.any((u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
            raise MongrelKVValidationError("Hybrid F16 KV contains non-finite value")
        return
    if int(kv_type) != 1:
        raise MongrelKVValidationError(f"Unsupported hybrid kv_type {kv_type}")
    if head_dim % 32 != 0:
        raise MongrelKVValidationError(
            f"Hybrid Q8_0 KV head_dim ({head_dim}) must be a multiple of 32"
        )
    n_blocks = n_pos * n_kv_heads * (head_dim // 32)
    exp_bytes = n_blocks * 34
    if len(raw) != exp_bytes:
        raise MongrelKVValidationError(
            f"Hybrid Q8_0 KV length {len(raw)} != expected {exp_bytes}"
        )
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    # In LE binary16, exponent bits 0x7C00 live exclusively in byte 1 (0x7C).
    if np.any((buf[:, 1] & np.uint8(0x7C)) == np.uint8(0x7C)):
        raise MongrelKVValidationError("Hybrid Q8_0 KV contains non-finite FP16 scale")


def decode_hybrid_kv_tensor(
    raw: Union[bytes, bytearray, memoryview],
    kv_type: Union[Qwen4KvType, CascadeKvType],
    shape: Tuple[int, int, int],
) -> np.ndarray:
    """Decode MHSP/CHSP F16 or Q8_0 KV bytes into finite FP32 `[n_pos, n_kv_heads, head_dim]`."""
    n_pos, n_kv_heads, head_dim = shape
    if n_pos <= 0 or n_kv_heads <= 0 or head_dim <= 0:
        raise MongrelKVValidationError(f"Invalid hybrid KV shape {shape}")
    if int(kv_type) == 0:  # F16
        exp_bytes = n_pos * n_kv_heads * head_dim * 2
        if len(raw) != exp_bytes:
            raise MongrelKVValidationError(
                f"Hybrid F16 KV length {len(raw)} != expected {exp_bytes}"
            )
        u16 = np.frombuffer(raw, dtype="<u2")
        if np.any((u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
            raise MongrelKVValidationError("Hybrid F16 KV contains non-finite value")
        return u16.view("<f2").astype(np.float32).reshape(shape)
    if int(kv_type) != 1:
        raise MongrelKVValidationError(f"Unsupported hybrid kv_type {kv_type}")
    if head_dim % 32 != 0:
        raise MongrelKVValidationError(
            f"Hybrid Q8_0 KV head_dim ({head_dim}) must be a multiple of 32"
        )
    n_blocks = n_pos * n_kv_heads * (head_dim // 32)
    exp_bytes = n_blocks * 34
    if len(raw) != exp_bytes:
        raise MongrelKVValidationError(
            f"Hybrid Q8_0 KV length {len(raw)} != expected {exp_bytes}"
        )
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    if np.any((buf[:, 1] & np.uint8(0x7C)) == np.uint8(0x7C)):
        raise MongrelKVValidationError("Hybrid Q8_0 KV contains non-finite FP16 scale")
    scales = (
        np.ascontiguousarray(buf[:, :2]).view("<f2").reshape(-1).astype(np.float32)
    )
    q = buf[:, 2:].view(np.int8).astype(np.float32)
    out = (q * scales[:, None]).reshape(shape)
    if not np.all(np.isfinite(out)):
        raise MongrelKVValidationError(
            "Hybrid Q8_0 KV dequant produced non-finite value"
        )
    return out


def quantize_recurrent_state(
    values: Union[np.ndarray, Sequence[float]],
    quant: HybridRecurrentQuant,
) -> bytes:
    """Disk-only recurrent-state encoder matching Rust `push_recurrent_state` bit-for-bit."""
    arr = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(arr)):
        raise MongrelKVValidationError("Recurrent state contains non-finite FP32 value")
    if quant == HybridRecurrentQuant.FP32:
        return arr.astype("<f4").tobytes()
    if quant == HybridRecurrentQuant.BF16:
        return f32_to_bf16_bytes(arr)
    if quant != HybridRecurrentQuant.INT8_G32:
        raise MongrelKVValidationError(f"Unsupported recurrent quant {quant!r}")

    n = int(arr.size)
    if n == 0:
        return b""
    n_full = n // HYBRID_RECURRENT_GROUP_SIZE
    tail = n % HYBRID_RECURRENT_GROUP_SIZE
    out = bytearray(quant.encoded_byte_len(n, "recurrent state"))
    cursor = 0

    if n_full > 0:
        full_blocks = arr[: n_full * HYBRID_RECURRENT_GROUP_SIZE].reshape(
            n_full, HYBRID_RECURRENT_GROUP_SIZE
        )
        amax = np.max(np.abs(full_blocks), axis=1)
        nonzero = amax > 0.0
        raw_scales = np.where(
            nonzero, amax / np.float32(127.0), np.float32(0.0)
        ).astype(np.float32)
        scales_u16 = raw_scales.astype("<f2").view("<u2")
        if np.any((scales_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
            raise MongrelKVValidationError("Int8Group32 scale overflowed FP16")
        # Clamp non-zero underflowing scale to smallest positive FP16 subnormal (2^-24).
        underflow = nonzero & (scales_u16 == 0)
        scales_u16 = np.where(underflow, np.uint16(0x0001), scales_u16)
        s_eff = scales_u16.view("<f2").astype(np.float32)[:, None]
        # Avoid divide-by-zero on zero blocks; results are masked to 0 below.
        safe_s = np.where(s_eff > 0.0, s_eff, np.float32(1.0))
        q_i8 = np.where(
            nonzero[:, None],
            np.clip(np.rint(full_blocks / safe_s), -127.0, 127.0),
            0.0,
        ).astype(np.int8)
        # Canonicalize all-zero quantized blocks so scale == 0 iff all q == 0.
        all_zero_q = ~np.any(q_i8 != 0, axis=1)
        scales_u16 = np.where(all_zero_q, np.uint16(0), scales_u16)
        q_i8 = np.where(all_zero_q[:, None], np.int8(0), q_i8)

        packed = np.empty((n_full, 2 + HYBRID_RECURRENT_GROUP_SIZE), dtype=np.uint8)
        packed[:, :2] = scales_u16.view(np.uint8).reshape(n_full, 2)
        packed[:, 2:] = q_i8.view(np.uint8)
        raw_full = packed.tobytes()
        out[cursor : cursor + len(raw_full)] = raw_full
        cursor += len(raw_full)

    if tail > 0:
        chunk = arr[n_full * HYBRID_RECURRENT_GROUP_SIZE :]
        amax_t = float(np.max(np.abs(chunk)))
        if amax_t == 0.0:
            out[cursor : cursor + 2 + tail] = b"\x00" * (2 + tail)
        else:
            raw_s = float(np.float32(amax_t) / np.float32(127.0))
            s_bits = f32_to_f16_u16(raw_s)
            if (s_bits & 0x7C00) == 0x7C00:
                raise MongrelKVValidationError("Int8Group32 tail scale overflowed FP16")
            if s_bits == 0:
                s_bits = 0x0001
            s_eff_t = np.float32(f16_u16_to_f32(s_bits))
            q_tail = np.clip(np.rint(chunk / s_eff_t), -127.0, 127.0).astype(np.int8)
            if not np.any(q_tail != 0):
                out[cursor : cursor + 2 + tail] = b"\x00" * (2 + tail)
            else:
                struct.pack_into("<H", out, cursor, s_bits)
                out[cursor + 2 : cursor + 2 + tail] = q_tail.tobytes()
    return bytes(out)


def validate_recurrent_state_bytes(
    raw: Union[bytes, bytearray, memoryview],
    n_elements: int,
    quant: HybridRecurrentQuant,
    what: str = "recurrent state",
) -> None:
    """Validate MHSP/CHSP recurrent state wire bytes with zero FP32 allocation (fail closed)."""
    if not isinstance(quant, HybridRecurrentQuant):
        raise MongrelKVValidationError(f"Unsupported recurrent quant {quant!r}")
    exp_len = quant.encoded_byte_len(n_elements, what)
    if len(raw) != exp_len:
        raise MongrelKVValidationError(
            f"{what} length {len(raw)} != expected {exp_len} for {quant.label}"
        )
    if n_elements == 0:
        return
    if quant == HybridRecurrentQuant.FP32:
        u32 = np.frombuffer(raw, dtype="<u4")
        if bool(np.any((u32 & np.uint32(0x7F800000)) == np.uint32(0x7F800000))):
            raise MongrelKVValidationError(f"{what} contains non-finite FP32 value")
        return
    if quant == HybridRecurrentQuant.BF16:
        u16 = np.frombuffer(raw, dtype="<u2")
        if bool(np.any((u16 & np.uint16(0x7F80)) == np.uint16(0x7F80))):
            raise MongrelKVValidationError(f"{what} BF16 payload contains non-finite value")
        return
    if quant != HybridRecurrentQuant.INT8_G32:
        raise MongrelKVValidationError(f"Unsupported recurrent quant {quant!r}")

    n_full = n_elements // HYBRID_RECURRENT_GROUP_SIZE
    tail = n_elements % HYBRID_RECURRENT_GROUP_SIZE
    cursor = 0
    if n_full > 0:
        full_bytes = n_full * (2 + HYBRID_RECURRENT_GROUP_SIZE)
        buf = np.frombuffer(raw, dtype=np.uint8, count=full_bytes, offset=0).reshape(
            n_full, 2 + HYBRID_RECURRENT_GROUP_SIZE
        )
        byte0 = buf[:, 0]
        byte1 = buf[:, 1]
        if bool(np.any((byte1 & np.uint8(0x80)) != 0)):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains negative FP16 scale"
            )
        if bool(np.any((byte1 & np.uint8(0x7C)) == np.uint8(0x7C))):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains non-finite FP16 scale"
            )
        q_i8 = buf[:, 2:].view(np.int8)
        if bool(np.any(q_i8 == np.int8(-128))):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains non-canonical quantized value -128"
            )
        zero_scales = (byte0 == 0) & (byte1 == 0)
        if bool(np.any(zero_scales)) and bool(np.any(q_i8[zero_scales] != 0)):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 has zero scale with non-zero quantized element"
            )
        cursor = full_bytes
    if tail > 0:
        s_bits = struct.unpack_from("<H", raw, cursor)[0]
        if s_bits & 0x8000:
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains negative FP16 scale (0x{s_bits:04x})"
            )
        if (s_bits & 0x7C00) == 0x7C00:
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains non-finite FP16 scale (0x{s_bits:04x})"
            )
        q_tail = np.frombuffer(raw, dtype=np.int8, count=tail, offset=cursor + 2)
        if bool(np.any(q_tail == np.int8(-128))):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains non-canonical quantized value -128"
            )
        if s_bits == 0 and bool(np.any(q_tail != 0)):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 has zero scale with non-zero quantized element"
            )


def dequantize_recurrent_state(
    raw: Union[bytes, bytearray, memoryview],
    n_elements: int,
    quant: HybridRecurrentQuant,
    what: str = "recurrent state",
) -> np.ndarray:
    """Restore disk-quantized MHSP/CHSP recurrent state once to finite FP32."""
    exp_len = quant.encoded_byte_len(n_elements, what)
    if len(raw) != exp_len:
        raise MongrelKVValidationError(
            f"{what} length {len(raw)} != expected {exp_len} for {quant.label}"
        )
    if n_elements == 0:
        return np.empty((0,), dtype=np.float32)
    if quant == HybridRecurrentQuant.FP32:
        out = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
        if not np.all(np.isfinite(out)):
            raise MongrelKVValidationError(f"{what} contains non-finite FP32 value")
        return out
    if quant == HybridRecurrentQuant.BF16:
        return bf16_bytes_to_f32(raw, (n_elements,))
    if quant != HybridRecurrentQuant.INT8_G32:
        raise MongrelKVValidationError(f"Unsupported recurrent quant {quant!r}")

    out = np.empty((n_elements,), dtype=np.float32)
    n_full = n_elements // HYBRID_RECURRENT_GROUP_SIZE
    tail = n_elements % HYBRID_RECURRENT_GROUP_SIZE
    cursor = 0

    if n_full > 0:
        full_bytes = n_full * (2 + HYBRID_RECURRENT_GROUP_SIZE)
        buf = np.frombuffer(raw, dtype=np.uint8, count=full_bytes, offset=0).reshape(
            n_full, 2 + HYBRID_RECURRENT_GROUP_SIZE
        )
        scales_u16 = np.ascontiguousarray(buf[:, :2]).view("<u2").reshape(-1)
        if np.any((scales_u16 & np.uint16(0x8000)) != 0):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains negative FP16 scale"
            )
        if np.any((scales_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains non-finite FP16 scale"
            )
        q_i8 = buf[:, 2:].view(np.int8)
        if np.any(q_i8 == np.int8(-128)):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains non-canonical quantized value -128"
            )
        zero_scales = scales_u16 == 0
        if np.any(zero_scales[:, None] & (q_i8 != 0)):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 has zero scale with non-zero quantized element"
            )
        scales = scales_u16.view("<f2").astype(np.float32)
        decoded = q_i8.astype(np.float32) * scales[:, None]
        if not np.all(np.isfinite(decoded)):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 decoded non-finite FP32 value"
            )
        out[: n_full * HYBRID_RECURRENT_GROUP_SIZE] = decoded.reshape(-1)
        cursor = full_bytes

    if tail > 0:
        s_bits = struct.unpack_from("<H", raw, cursor)[0]
        if s_bits & 0x8000:
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains negative FP16 scale (0x{s_bits:04x})"
            )
        if (s_bits & 0x7C00) == 0x7C00:
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains non-finite FP16 scale (0x{s_bits:04x})"
            )
        q_tail = np.frombuffer(raw, dtype=np.int8, count=tail, offset=cursor + 2)
        if np.any(q_tail == np.int8(-128)):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 contains non-canonical quantized value -128"
            )
        if s_bits == 0 and np.any(q_tail != 0):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 has zero scale with non-zero quantized element"
            )
        scale_t = np.float32(f16_u16_to_f32(s_bits))
        dec_tail = q_tail.astype(np.float32) * scale_t
        if not np.all(np.isfinite(dec_tail)):
            raise MongrelKVValidationError(
                f"{what} Int8Group32 decoded non-finite FP32 value"
            )
        out[n_full * HYBRID_RECURRENT_GROUP_SIZE :] = dec_tail

    return out


# ---------------------------------------------------------------------------
# Integrity, CRC32, fingerprints, and path security
# ---------------------------------------------------------------------------


def compute_crc32(data: bytes) -> int:
    """Compute unsigned IEEE 802.3 CRC32 over raw page bytes."""
    return zlib.crc32(data) & 0xFFFFFFFF


def _parse_expected_crc32(expected: Union[int, str]) -> int:
    if isinstance(expected, bool):
        raise MongrelKVIntegrityError("expected_crc32 must be an int or hex string")
    if isinstance(expected, int):
        if expected < 0 or expected > 0xFFFFFFFF:
            raise MongrelKVIntegrityError(
                f"expected_crc32 {expected} out of uint32 range"
            )
        return expected
    if isinstance(expected, str):
        norm = expected.strip().lower()
        if not _HEX8_RE.match(norm):
            raise MongrelKVIntegrityError(f"Invalid CRC32 hex string {expected!r}")
        return int(norm, 16)
    raise MongrelKVIntegrityError("expected_crc32 must be an int or hex string")


def verify_crc32(data: bytes, expected_crc32: Union[int, str]) -> int:
    """Verify CRC32 over the full serialized page blob; fail closed on mismatch."""
    want = _parse_expected_crc32(expected_crc32)
    got = compute_crc32(data)
    if not hmac.compare_digest(f"{got:08x}", f"{want:08x}"):
        raise MongrelKVIntegrityError(
            f"MongrelKV CRC32 mismatch: got 0x{got:08x}, expected 0x{want:08x}"
        )
    return got


def compute_sha256_hex(data: Union[bytes, bytearray, memoryview]) -> str:
    """Compute lowercase 64-char hex SHA-256."""
    return hashlib.sha256(data).hexdigest()


def verify_blob_digests(
    raw_blob: Union[bytes, bytearray, memoryview],
    *,
    expected_sha256: Optional[str] = None,
    expected_crc32: Optional[Union[int, str]] = None,
    precomputed_sha256: Optional[str] = None,
    precomputed_crc32: Optional[Union[int, str]] = None,
) -> Tuple[str, int]:
    """Compute (or reuse precomputed) SHA-256 and IEEE CRC32 and verify optional pins."""
    blob_sha256 = (
        _normalize_hex_digest(precomputed_sha256, "precomputed_sha256")
        if precomputed_sha256 is not None
        else compute_sha256_hex(raw_blob)
    )
    blob_crc32 = (
        _parse_expected_crc32(precomputed_crc32)
        if precomputed_crc32 is not None
        else compute_crc32(raw_blob)
    )
    if expected_crc32 is not None:
        want_crc = _parse_expected_crc32(expected_crc32)
        if not hmac.compare_digest(f"{blob_crc32:08x}", f"{want_crc:08x}"):
            raise MongrelKVIntegrityError(
                f"MongrelKV CRC32 mismatch: got 0x{blob_crc32:08x}, expected 0x{want_crc:08x}"
            )
    if expected_sha256 is not None:
        want_sha = _normalize_hex_digest(expected_sha256, "expected_sha256")
        if not hmac.compare_digest(blob_sha256, want_sha):
            raise MongrelKVIntegrityError("MongrelKV payload SHA-256 mismatch")
    return blob_sha256, blob_crc32


def pack_tok_hist_le32(tok_hist: Union[np.ndarray, Sequence[int]]) -> bytes:
    """Pack a 1D non-negative int32 token history into exact 4 B/token little-endian bytes."""
    if isinstance(tok_hist, np.ndarray):
        if tok_hist.ndim != 1:
            raise MongrelKVValidationError(
                f"tok_hist must be 1D, got shape {tok_hist.shape}"
            )
        if tok_hist.dtype == np.bool_ or not np.issubdtype(
            tok_hist.dtype, np.integer
        ):
            raise MongrelKVValidationError(
                f"tok_hist must be integer dtype, got {tok_hist.dtype}"
            )
        if tok_hist.size == 0:
            return b""
        if np.issubdtype(tok_hist.dtype, np.unsignedinteger):
            if bool(np.any(tok_hist >= np.uint64(0x80000000))):
                raise MongrelKVValidationError(
                    "tok_hist contains token ID outside [0, 2^31)"
                )
        else:
            tok_i64 = tok_hist.astype(np.int64, copy=False)
            if bool(np.any((tok_i64 < 0) | (tok_i64 >= 0x80000000))):
                raise MongrelKVValidationError(
                    "tok_hist contains token ID outside [0, 2^31)"
                )
        return np.ascontiguousarray(tok_hist, dtype="<i4").tobytes()
    if isinstance(tok_hist, (str, bytes, bytearray, memoryview)):
        raise MongrelKVValidationError(
            "tok_hist must be a sequence of integer token IDs"
        )
    items = list(tok_hist)
    if not items:
        return b""
    checked: List[int] = []
    for tok in items:
        if isinstance(tok, bool) or not isinstance(tok, (int, np.integer)):
            raise MongrelKVValidationError(
                f"tok_hist element must be an integer, got {type(tok).__name__}"
            )
        val = int(tok)
        if val < 0 or val >= 0x80000000:
            raise MongrelKVValidationError(
                f"tok_hist token ID {val} outside [0, 2^31)"
            )
        checked.append(val)
    return np.asarray(checked, dtype="<i4").tobytes()


def match_tok_hist_prefix_le32(
    packed_le32: Union[bytes, bytearray, memoryview],
    prompt_token_ids: Union[np.ndarray, Sequence[int]],
) -> bool:
    """Overflow-safe prefix check matching packed le32 `tok_hist` against `prompt_token_ids`."""
    if not isinstance(packed_le32, (bytes, bytearray, memoryview)):
        raise MongrelKVValidationError("packed_le32 must be bytes-like")
    if len(packed_le32) % 4 != 0:
        raise MongrelKVValidationError(
            f"packed_le32 byte length ({len(packed_le32)}) must be a multiple of 4"
        )
    n_pos = len(packed_le32) // 4
    if n_pos == 0:
        return True
    if len(prompt_token_ids) < n_pos:
        return False
    expected = np.frombuffer(packed_le32, dtype="<i4").astype(np.int64, copy=False)
    try:
        prefix = np.asarray(prompt_token_ids[:n_pos], dtype=np.int64)
    except (OverflowError, TypeError, ValueError):
        return False
    if prefix.ndim != 1 or prefix.shape[0] != n_pos:
        return False
    return bool(np.array_equal(expected, prefix))


def estimate_parsed_page_expanded_bytes(page: Any) -> int:
    """Return heap bytes retained by decoded NumPy arrays on a parsed MongrelKV page (F5)."""
    target = page.page if isinstance(page, LoadedMongrelKVPage) else page
    if isinstance(target, MongrelKVPage):
        total = 0
        for lv in target.layers:
            if lv._k is not None:
                total += int(lv._k.nbytes)
            if lv._v is not None:
                total += int(lv._v.nbytes)
        return total
    if isinstance(target, Qwen4StatePage):
        total = (
            int(target.ple_conv.nbytes)
            + int(target.tok_hist.nbytes)
            + int(target.last_h_nextn.nbytes)
        )
        for layer in target.layers:
            if layer.indexer is not None:
                total += int(layer.indexer.ring.nbytes) + int(
                    layer.indexer.pooled_keys.nbytes
                )
            if layer.gdn is not None:
                if layer.gdn.conv_state is not None:
                    total += int(layer.gdn.conv_state.nbytes)
                if layer.gdn.state is not None:
                    total += int(layer.gdn.state.nbytes)
        return total
    if isinstance(target, CascadeStatePage):
        total = int(target.last_hidden.nbytes)
        for ml in target.mamba_layers:
            total += int(ml.conv_state.nbytes)
            if ml.ssm_state is not None:
                total += int(ml.ssm_state.nbytes)
        return total
    raise MongrelKVValidationError(
        f"Unsupported page type for expanded byte estimate: {type(page).__name__}"
    )


def compute_system_prompt_sha256(system_prompt: Optional[str]) -> str:
    """Compute canonical SHA-256 hex of a system prompt string (empty string when None)."""
    return hashlib.sha256((system_prompt or "").encode("utf-8")).hexdigest()


def compute_combined_page_checksum(
    raw_bytes: bytes, latent_blob: Optional[bytes]
) -> str:
    """Match Mindfall `MemoryPageStore` combined SHA-256 checksum byte-for-byte."""
    h = hashlib.sha256()
    h.update(raw_bytes)
    if latent_blob is not None:
        h.update(b"\x01")
        h.update(latent_blob)
    else:
        h.update(b"\x00")
    return h.hexdigest()


def _normalize_fingerprint_value(value: Union[str, bytes], label: str) -> str:
    if isinstance(value, (bytes, bytearray)):
        if len(value) != 32:
            raise MongrelKVSecurityError(f"{label} bytes length {len(value)} != 32")
        return bytes(value).hex()
    if not isinstance(value, str) or not value.strip():
        raise MongrelKVSecurityError(f"{label} must be a non-empty string or 32 bytes")
    stripped = value.strip()
    low = stripped.lower()
    return low if _HEX64_RE.match(low) else stripped


def _infer_model_dtype(model: Optional[Any]) -> mx.Dtype:
    """Infer activation/KV floating dtype from model embeddings or linear weights."""
    if model is None:
        return mx.float32
    candidates = []
    for attr in ("model", "backbone"):
        sub = getattr(model, attr, None)
        if sub is not None:
            candidates.append(sub)
            lm = getattr(sub, "language_model", None)
            if lm is not None:
                candidates.append(lm)
    candidates.append(model)
    for obj in candidates:
        for emb_name in ("embed_tokens", "embeddings"):
            emb = getattr(obj, emb_name, None)
            w = getattr(emb, "weight", None)
            if isinstance(w, mx.array) and w.dtype in (
                mx.float32,
                mx.float16,
                mx.bfloat16,
            ):
                return w.dtype
        norm = getattr(obj, "norm", None) or getattr(obj, "norm_f", None)
        w = getattr(norm, "weight", None)
        if isinstance(w, mx.array) and w.dtype in (
            mx.float32,
            mx.float16,
            mx.bfloat16,
        ):
            return w.dtype
    return mx.float32


def _normalize_hex_digest(value: Union[str, bytes], label: str) -> str:
    if isinstance(value, (bytes, bytearray)):
        if len(value) != 32:
            raise MongrelKVSecurityError(f"{label} bytes length {len(value)} != 32")
        return bytes(value).hex()
    if not isinstance(value, str):
        raise MongrelKVSecurityError(
            f"{label} must be a 64-char hex string or 32 bytes"
        )
    norm = value.strip().lower()
    if not _HEX64_RE.match(norm):
        raise MongrelKVSecurityError(f"{label} must be a 64-char lowercase hex SHA-256")
    return norm


def _path_exists_no_follow(p: Path) -> bool:
    try:
        os.lstat(p)
        return True
    except OSError:
        return False


def _open_confined_regular_fd(allowed_dir: Union[str, Path], raw_path: str) -> int:
    """Open a regular file inside `allowed_dir` via descriptor-pinned `O_NOFOLLOW` + `fstat(S_ISREG)`."""
    dir_fd, leaf = _open_confined_parent_dirfd(raw_path, allowed_dir)
    leaf_flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        try:
            fd = os.open(leaf, leaf_flags, dir_fd=dir_fd)
        except FileNotFoundError:
            raise MongrelKVSecurityError(
                f"MongrelKV file not found: {raw_path!r}"
            ) from None
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise MongrelKVSecurityError(
                    f"Refusing to open symlinked file: {raw_path!r}"
                ) from exc
            raise MongrelKVSecurityError(
                f"Path is not a readable regular file: {raw_path!r} ({exc})"
            ) from exc
    finally:
        os.close(dir_fd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise MongrelKVSecurityError(f"Path is not a regular file: {raw_path!r}")
    except Exception:
        os.close(fd)
        raise
    return fd


def compute_base_vo_fingerprint(
    model_dir: Union[str, Path],
    *,
    max_bytes_per_tensor: Optional[int] = None,
) -> Optional[str]:
    """Compute Mindfall V/O basis SHA-256 over global Q/K/V/O weights in a local model dir."""
    root = Path(model_dir)
    if not root.is_dir():
        return None
    index_path = root / "model.safetensors.index.json"
    shard_to_tensors: Dict[str, List[str]] = {}
    if _path_exists_no_follow(index_path):
        dir_fd, leaf = _open_confined_parent_dirfd("model.safetensors.index.json", root)
        try:
            idx_raw = _read_confined_leaf_fd(
                dir_fd, leaf, MAX_MANIFEST_BYTES, optional=False
            )
            assert idx_raw is not None
        finally:
            os.close(dir_fd)
        try:
            idx_obj = json.loads(idx_raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise MongrelKVSecurityError(
                f"Malformed model.safetensors.index.json in {root}: {exc}"
            ) from exc
        if not isinstance(idx_obj, dict) or not isinstance(
            idx_obj.get("weight_map"), dict
        ):
            raise MongrelKVSecurityError(
                f"model.safetensors.index.json in {root} missing valid object 'weight_map'"
            )
        wmap = idx_obj["weight_map"]
        if not wmap:
            raise MongrelKVSecurityError(
                f"model.safetensors.index.json in {root} has empty 'weight_map'"
            )
        vo_names = sorted(k for k in wmap if _VO_WEIGHT_NAME_RE.search(str(k)))
        if not vo_names:
            vo_names = sorted(str(k) for k in wmap)[:8]
        for tname in vo_names:
            rel_shard = wmap[tname]
            if not isinstance(rel_shard, str) or not rel_shard:
                raise MongrelKVSecurityError(
                    f"Invalid shard path for tensor {tname!r} in model.safetensors.index.json"
                )
            shard_to_tensors.setdefault(rel_shard, []).append(tname)
    else:
        st_names = sorted(
            entry.name
            for entry in root.iterdir()
            if entry.name.endswith(".safetensors")
        )
        if not st_names:
            return None
        for name in st_names:
            shard_to_tensors[name] = []

    h = hashlib.sha256()
    cfg_path = root / "config.json"
    if _path_exists_no_follow(cfg_path):
        dir_fd, leaf = _open_confined_parent_dirfd("config.json", root)
        try:
            cfg_bytes = _read_confined_leaf_fd(
                dir_fd, leaf, MAX_MANIFEST_BYTES, optional=False
            )
            assert cfg_bytes is not None
        finally:
            os.close(dir_fd)
        h.update(b"config:")
        h.update(cfg_bytes)

    hashed_any = False
    for rel_shard in sorted(shard_to_tensors.keys()):
        fd = _open_confined_regular_fd(root, rel_shard)
        try:
            st_buf = os.fstat(fd)
            file_size = int(st_buf.st_size)
            if file_size > MAX_MODEL_SHARD_BYTES:
                raise MongrelKVSecurityError(
                    f"Model shard {rel_shard!r} size {file_size} exceeds {MAX_MODEL_SHARD_BYTES}-byte ceiling"
                )
            f = os.fdopen(fd, "rb")
        except Exception:
            os.close(fd)
            raise
        with f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                raise MongrelKVSecurityError(
                    f"Truncated safetensors header length in shard {rel_shard!r}"
                )
            hdr_len = int(struct.unpack("<Q", raw_len)[0])
            if hdr_len <= 0 or hdr_len > 64 * 1024 * 1024 or 8 + hdr_len > file_size:
                raise MongrelKVSecurityError(
                    f"Invalid safetensors header length {hdr_len} in shard {rel_shard!r}"
                )
            hdr_bytes = f.read(hdr_len)
            if len(hdr_bytes) != hdr_len:
                raise MongrelKVSecurityError(
                    f"Truncated safetensors JSON header in shard {rel_shard!r}"
                )
            try:
                hdr = json.loads(hdr_bytes.decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as exc:
                raise MongrelKVSecurityError(
                    f"Malformed safetensors JSON header in shard {rel_shard!r}: {exc}"
                ) from exc
            if not isinstance(hdr, dict):
                raise MongrelKVSecurityError(
                    f"Safetensors header in shard {rel_shard!r} must be a JSON object"
                )
            data_base = 8 + hdr_len
            targets = shard_to_tensors[rel_shard]
            if not targets:
                all_keys = [k for k in hdr.keys() if k != "__metadata__"]
                targets = sorted(
                    k for k in all_keys if _VO_WEIGHT_NAME_RE.search(str(k))
                )
                if not targets:
                    targets = sorted(all_keys)[:8]
            for tname in sorted(targets):
                meta = hdr.get(tname)
                if not isinstance(meta, dict):
                    raise MongrelKVSecurityError(
                        f"Missing or malformed tensor metadata {tname!r} in shard {rel_shard!r}"
                    )
                offs = meta.get("data_offsets")
                if (
                    not isinstance(offs, list)
                    or len(offs) != 2
                    or isinstance(offs[0], bool)
                    or isinstance(offs[1], bool)
                    or not isinstance(offs[0], int)
                    or not isinstance(offs[1], int)
                ):
                    raise MongrelKVSecurityError(
                        f"Malformed data_offsets for tensor {tname!r} in shard {rel_shard!r}"
                    )
                st_off, en_off = offs[0], offs[1]
                if st_off < 0 or en_off < st_off or data_base + en_off > file_size:
                    raise MongrelKVSecurityError(
                        f"Out-of-bounds data_offsets [{st_off}, {en_off}] for tensor {tname!r} in shard {rel_shard!r}"
                    )
                f.seek(data_base + st_off)
                h.update(tname.encode("utf-8"))
                h.update(str(meta.get("dtype", "")).encode("utf-8"))
                h.update(json.dumps(meta.get("shape", [])).encode("utf-8"))
                h.update(struct.pack("<QQ", st_off, en_off))
                total_len = en_off - st_off
                remaining = (
                    min(int(max_bytes_per_tensor), total_len)
                    if max_bytes_per_tensor is not None
                    else total_len
                )
                while remaining > 0:
                    chunk = f.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise MongrelKVSecurityError(
                            f"Unexpected EOF reading tensor {tname!r} in shard {rel_shard!r}"
                        )
                    h.update(chunk)
                    remaining -= len(chunk)
                hashed_any = True
    if not hashed_any:
        raise MongrelKVSecurityError(
            f"Safetensors model directory {root} contained no hashable weight tensors"
        )
    return h.hexdigest()


def _parse_strict_json_object(raw: bytes, label: str) -> Dict[str, Any]:
    """Parse a UTF-8 JSON object <= 4 MiB rejecting duplicate keys and non-standard NaN/Infinity."""
    if len(raw) > MAX_MANIFEST_BYTES:
        raise MongrelKVSecurityError(
            f"{label} size {len(raw)} exceeds MAX_MANIFEST_BYTES={MAX_MANIFEST_BYTES}"
        )

    def _no_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key {k!r}")
            out[k] = v
        return out

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"non-standard JSON constant {token!r}")

    try:
        obj = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except Exception as exc:
        raise MongrelKVSecurityError(f"Malformed {label}: {exc}") from exc
    if not isinstance(obj, dict):
        raise MongrelKVSecurityError(f"Malformed {label}: root must be a JSON object")
    return obj


def _validate_base_fingerprint_obj(
    obj: Any, source: str, *, require_schema: bool = True
) -> Dict[str, Any]:
    """Strictly validate a `mindfall_base_fingerprint.json` or nested `base_fingerprint` object."""
    if not isinstance(obj, Mapping):
        raise MongrelKVSecurityError(f"{source} must be a JSON object")
    extra = sorted(set(obj.keys()) - _BASE_FINGERPRINT_ALLOWED_KEYS)
    if extra:
        raise MongrelKVSecurityError(f"{source} contains unknown field(s): {extra}")
    schema = obj.get("schema")
    if schema is None:
        if require_schema:
            raise MongrelKVSecurityError(f"{source} missing required schema field")
    elif schema not in SUPPORTED_BASE_FINGERPRINT_SCHEMAS:
        raise MongrelKVSecurityError(f"Unsupported {source} schema {schema!r}")
    for sf in ("base_model_name_or_path", "rotation_kind"):
        if obj.get(sf) is not None and not isinstance(obj[sf], str):
            raise MongrelKVSecurityError(f"{source}.{sf} must be a string")
    if "is_oscar_rv_folded" in obj and obj["is_oscar_rv_folded"] is not None:
        if not isinstance(obj["is_oscar_rv_folded"], bool):
            raise MongrelKVSecurityError(
                f"{source}.is_oscar_rv_folded must be a boolean"
            )
    if obj.get("vo_basis_sha256") is not None:
        _normalize_hex_digest(obj["vo_basis_sha256"], f"{source}.vo_basis_sha256")
    if obj.get("rotation_sha256") is not None:
        _normalize_hex_digest(obj["rotation_sha256"], f"{source}.rotation_sha256")
    if obj.get("rotation_layers") is not None:
        rl = obj["rotation_layers"]
        if not isinstance(rl, list) or any(
            isinstance(x, bool) or not isinstance(x, int) or x < 0 or x > 0xFFFFFFFF
            for x in rl
        ):
            raise MongrelKVSecurityError(
                f"{source}.rotation_layers must be a list of uint32 integers"
            )
    return dict(obj)


def read_base_fingerprint(model_dir: Union[str, Path]) -> Optional[Dict[str, Any]]:
    """Read `mindfall_base_fingerprint.json` from `model_dir`, failing closed if malformed or symlinked."""
    fp_path = Path(model_dir) / BASE_FINGERPRINT_FILENAME
    try:
        st = os.lstat(fp_path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise MongrelKVSecurityError(
            f"Cannot stat {BASE_FINGERPRINT_FILENAME}: {exc}"
        ) from exc
    if stat.S_ISLNK(st.st_mode):
        raise MongrelKVSecurityError(
            f"Refusing symlinked {BASE_FINGERPRINT_FILENAME}: {fp_path}"
        )
    if not stat.S_ISREG(st.st_mode):
        raise MongrelKVSecurityError(
            f"{BASE_FINGERPRINT_FILENAME} is not a regular file: {fp_path}"
        )
    raw = _read_bounded_regular_file(fp_path, MAX_MANIFEST_BYTES)
    obj = _parse_strict_json_object(raw, BASE_FINGERPRINT_FILENAME)
    return _validate_base_fingerprint_obj(
        obj, BASE_FINGERPRINT_FILENAME, require_schema=True
    )


def load_hmac_key_file(path: Union[str, Path]) -> bytes:
    """Load an HMAC key from a regular owner-only (0600) file <= 4096 bytes (fail closed)."""
    p = Path(path)
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(str(p), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise MongrelKVSecurityError(
                f"Refusing symlinked HMAC key file: {p}"
            ) from exc
        if exc.errno in (errno.ENXIO, errno.EISDIR):
            raise MongrelKVSecurityError(
                f"HMAC key file is not a regular file: {p}"
            ) from exc
        raise MongrelKVSecurityError(f"Cannot open HMAC key file {p}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise MongrelKVSecurityError(f"HMAC key file is not a regular file: {p}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise MongrelKVSecurityError(
                f"HMAC key file must be owned by the current user: {p}"
            )
        if (st.st_mode & 0o077) != 0:
            raise MongrelKVSecurityError(
                f"HMAC key file must have owner-only permissions (0600): {p}"
            )
        if st.st_size > MAX_HMAC_KEY_BYTES:
            raise MongrelKVSecurityError(
                f"HMAC key file size {st.st_size} exceeds {MAX_HMAC_KEY_BYTES}-byte limit"
            )
        with os.fdopen(fd, "rb") as f:
            fd = -1
            data = f.read(MAX_HMAC_KEY_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > MAX_HMAC_KEY_BYTES:
        raise MongrelKVSecurityError(
            f"HMAC key file exceeded {MAX_HMAC_KEY_BYTES}-byte limit during read"
        )
    key = data.strip(b" \t\r\n")
    if not key:
        raise MongrelKVSecurityError(f"HMAC key file is empty: {p}")
    return key


def _open_confined_parent_dirfd(
    raw_path: str, allowed_dir: Union[str, Path]
) -> Tuple[int, str]:
    """Open `allowed_dir` and walk every intermediate directory with `O_NOFOLLOW | O_DIRECTORY`.

    Returns `(parent_dir_fd, leaf_name)` so the page, `.manifest.json`, and `.raw`
    sidecars are all opened from the SAME pinned parent directory descriptor.
    """
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise MongrelKVSecurityError("mongrel_kv_page path must be a non-empty string")
    if "\x00" in raw_path or "\\" in raw_path or raw_path.startswith("~"):
        raise MongrelKVSecurityError(
            "mongrel_kv_page path contains forbidden characters"
        )
    rel = Path(raw_path)
    if rel.is_absolute() or any(part in ("..", "", ".") for part in rel.parts):
        raise MongrelKVSecurityError(
            f"mongrel_kv_page must be a safe relative path without '..': {raw_path!r}"
        )
    parts = rel.parts
    if not parts:
        raise MongrelKVSecurityError("mongrel_kv_page path must not be empty")
    try:
        root = Path(allowed_dir).resolve(strict=True)
    except OSError as exc:
        raise MongrelKVSecurityError(
            f"Allowed MongrelKV directory does not exist: {allowed_dir}"
        ) from exc
    if not root.is_dir():
        raise MongrelKVSecurityError(
            f"Allowed MongrelKV path is not a directory: {allowed_dir}"
        )

    dir_flags = (
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    )
    step_flags = dir_flags | getattr(os, "O_NOFOLLOW", 0)
    try:
        cur_fd = os.open(str(root), dir_flags)
    except OSError as exc:
        raise MongrelKVSecurityError(
            f"Cannot open allowed MongrelKV directory {allowed_dir}: {exc}"
        ) from exc
    try:
        for comp in parts[:-1]:
            try:
                next_fd = os.open(comp, step_flags, dir_fd=cur_fd)
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise MongrelKVSecurityError(
                        f"Refusing symlink or non-directory component {comp!r} in {raw_path!r}"
                    ) from exc
                raise MongrelKVSecurityError(
                    f"MongrelKV directory component not accessible ({comp!r}): {exc}"
                ) from exc
            os.close(cur_fd)
            cur_fd = next_fd
        return cur_fd, parts[-1]
    except Exception:
        os.close(cur_fd)
        raise


def _parse_bool_env(names: Sequence[str], default: bool = False) -> bool:
    for name in names:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            continue
        low = raw.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    return default


def _resolve_positive_byte_limit(
    explicit: Optional[int],
    env_names: Sequence[str],
    default: int,
    *,
    param_name: str,
) -> int:
    """Resolve a positive byte cap from explicit kwarg > env var > module default (fail closed)."""
    if explicit is not None:
        if (
            isinstance(explicit, bool)
            or not isinstance(explicit, int)
            or explicit <= 0
            or explicit > _MAX_CONFIGURABLE_BYTE_LIMIT
        ):
            raise MongrelKVValidationError(
                f"{param_name} must be a positive integer <= {_MAX_CONFIGURABLE_BYTE_LIMIT}, "
                f"got {explicit!r}"
            )
        return int(explicit)

    resolved_env: Optional[Tuple[str, int]] = None
    for name in env_names:
        raw = os.environ.get(name)
        if raw is None:
            continue
        if not _POSITIVE_INT_RE.fullmatch(raw):
            raise MongrelKVValidationError(
                f"Invalid {name}={raw!r}: expected a positive integer byte count"
            )
        val = int(raw)
        if val <= 0 or val > _MAX_CONFIGURABLE_BYTE_LIMIT:
            raise MongrelKVValidationError(
                f"Invalid {name}={raw!r}: must be in 1..={_MAX_CONFIGURABLE_BYTE_LIMIT}"
            )
        if resolved_env is not None and resolved_env[1] != val:
            raise MongrelKVValidationError(
                f"Conflicting byte limit env vars {resolved_env[0]}={resolved_env[1]} "
                f"and {name}={val}"
            )
        resolved_env = (name, val)

    if resolved_env is not None:
        return resolved_env[1]

    if (
        isinstance(default, bool)
        or not isinstance(default, int)
        or default <= 0
        or default > _MAX_CONFIGURABLE_BYTE_LIMIT
    ):
        raise MongrelKVValidationError(
            f"{param_name} default must be a positive integer <= {_MAX_CONFIGURABLE_BYTE_LIMIT}, "
            f"got {default!r}"
        )
    return int(default)


def resolve_max_blob_bytes(max_blob_bytes: Optional[int] = None) -> int:
    """Resolve effective MKKV blob byte cap (kwarg > MONGRELKV_MAX_BLOB_BYTES > default)."""
    return _resolve_positive_byte_limit(
        max_blob_bytes,
        ("MONGRELKV_MAX_BLOB_BYTES", "MLX_MONGRELKV_MAX_BLOB_BYTES"),
        MAX_MONGREL_KV_BLOB_BYTES,
        param_name="max_blob_bytes",
    )


def resolve_max_decoded_bytes(max_decoded_bytes: Optional[int] = None) -> int:
    """Resolve effective MKKV decoded FP32 byte cap (kwarg > MONGRELKV_MAX_DECODED_BYTES > default)."""
    return _resolve_positive_byte_limit(
        max_decoded_bytes,
        ("MONGRELKV_MAX_DECODED_BYTES", "MLX_MONGRELKV_MAX_DECODED_BYTES"),
        MAX_DECODED_BYTES,
        param_name="max_decoded_bytes",
    )


def _blob_limit_override_hint(required_bytes: Optional[int] = None) -> str:
    if required_bytes is not None:
        if required_bytes > _MAX_CONFIGURABLE_BYTE_LIMIT:
            return f"exceeds hard maximum {_MAX_CONFIGURABLE_BYTE_LIMIT} bytes"
        return (
            f"set MONGRELKV_MAX_BLOB_BYTES to at least {required_bytes} "
            f"or pass max_blob_bytes={required_bytes} to override"
        )
    return _BLOB_LIMIT_OVERRIDE_HINT


def _decoded_limit_override_hint(required_bytes: Optional[int] = None) -> str:
    if required_bytes is not None:
        if required_bytes > _MAX_CONFIGURABLE_BYTE_LIMIT:
            return f"exceeds hard maximum {_MAX_CONFIGURABLE_BYTE_LIMIT} bytes"
        return (
            f"set MONGRELKV_MAX_DECODED_BYTES to at least {required_bytes} "
            f"or pass max_decoded_bytes={required_bytes} to override"
        )
    return _DECODED_LIMIT_OVERRIDE_HINT


def _format_ceiling_error(
    msg: str,
    override_hint: Optional[Union[str, Callable[[Optional[int]], str]]],
    *,
    required_bytes: Optional[int] = None,
) -> str:
    if override_hint:
        hint = (
            override_hint(required_bytes)
            if callable(override_hint)
            else override_hint
        )
        if hint:
            return f"{msg} ({hint})"
    return msg


def _mkkv_page_decoded_fp32_bytes(page: MongrelKVPage) -> int:
    return sum(
        page.n_tokens * page.n_kv_heads * lv.head_dim * 2 * 4 for lv in page.layers
    )


@dataclass(frozen=True)
class _FileStatIdentity:
    """POSIX stat identity capturing dev, ino, size, mtime_ns, and ctime_ns."""

    dev: int
    ino: int
    size: int
    mtime_ns: int
    ctime_ns: int


@dataclass(frozen=True)
class _BundleStatIdentity:
    """Stat identity across the page blob and optional manifest / .raw sidecars."""

    page: _FileStatIdentity
    manifest: Optional[_FileStatIdentity] = None
    raw_sidecar: Optional[_FileStatIdentity] = None


def _stat_identity_from_stat_result(st: os.stat_result) -> _FileStatIdentity:
    return _FileStatIdentity(
        dev=int(st.st_dev),
        ino=int(st.st_ino),
        size=int(st.st_size),
        mtime_ns=int(st.st_mtime_ns),
        ctime_ns=int(st.st_ctime_ns),
    )


def _stat_confined_leaf_fd(
    parent_fd: int,
    leaf: str,
    max_bytes: int,
    *,
    optional: bool = False,
    override_hint: Optional[str] = None,
) -> Optional[_FileStatIdentity]:
    """Stat a regular file inside pinned `parent_fd` with `follow_symlinks=False` (fail closed)."""
    if not leaf or "/" in leaf or "\\" in leaf or "\x00" in leaf or leaf in (".", ".."):
        raise MongrelKVSecurityError(f"Invalid leaf filename: {leaf!r}")
    try:
        st = os.stat(leaf, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        if optional:
            return None
        raise MongrelKVValidationError(f"Cannot stat {leaf!r}: file not found") from None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise MongrelKVSecurityError(
                f"Refusing to open symlinked file: {leaf!r}"
            ) from exc
        raise MongrelKVValidationError(f"Cannot stat {leaf!r}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise MongrelKVSecurityError(f"Refusing to open symlinked file: {leaf!r}")
    if not stat.S_ISREG(st.st_mode):
        raise MongrelKVSecurityError(f"Path is not a regular file: {leaf!r}")
    if st.st_size > max_bytes:
        hint = (
            _blob_limit_override_hint(st.st_size)
            if override_hint == _BLOB_LIMIT_OVERRIDE_HINT
            else override_hint
        )
        raise MongrelKVValidationError(
            _format_ceiling_error(
                f"File {leaf!r} size {st.st_size} exceeds {max_bytes}-byte ceiling",
                hint,
                required_bytes=st.st_size,
            )
        )
    return _stat_identity_from_stat_result(st)


def _stat_local_regular_file(
    path: Path,
    max_bytes: int,
    *,
    optional: bool = False,
    label: str = "file",
    override_hint: Optional[str] = None,
) -> Optional[_FileStatIdentity]:
    """Stat a local file with `follow_symlinks=False`, rejecting symlinks/non-regular/oversized."""
    try:
        st = os.stat(path, follow_symlinks=False)
    except FileNotFoundError:
        if optional:
            return None
        if label == "page":
            raise MongrelKVValidationError(f"MongrelKV page not found: {path}") from None
        raise MongrelKVSecurityError(f"{label} not found: {path}") from None
    except OSError as exc:
        raise MongrelKVValidationError(f"Cannot stat {path}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise MongrelKVSecurityError(f"Refusing to open symlinked {label}: {path}")
    if not stat.S_ISREG(st.st_mode):
        raise MongrelKVSecurityError(f"Path is not a regular file: {path}")
    if st.st_size > max_bytes:
        hint = (
            _blob_limit_override_hint(st.st_size)
            if override_hint == _BLOB_LIMIT_OVERRIDE_HINT
            else override_hint
        )
        raise MongrelKVValidationError(
            _format_ceiling_error(
                f"File {path} size {st.st_size} exceeds {max_bytes}-byte ceiling",
                hint,
                required_bytes=st.st_size,
            )
        )
    return _stat_identity_from_stat_result(st)


def _read_confined_leaf_fd_with_id(
    parent_fd: int,
    leaf: str,
    max_bytes: int,
    *,
    optional: bool = False,
    override_hint: Optional[str] = None,
) -> Tuple[Optional[bytes], Optional[_FileStatIdentity]]:
    """Read a regular file inside pinned `parent_fd` with `O_NOFOLLOW` and pre/post `fstat`."""
    if not leaf or "/" in leaf or "\\" in leaf or "\x00" in leaf or leaf in (".", ".."):
        raise MongrelKVSecurityError(f"Invalid leaf filename: {leaf!r}")
    leaf_flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(leaf, leaf_flags, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno == errno.ENOENT and optional:
            return None, None
        if exc.errno == errno.ELOOP:
            raise MongrelKVSecurityError(
                f"Refusing to open symlinked file: {leaf!r}"
            ) from exc
        if exc.errno == errno.ENXIO:
            raise MongrelKVSecurityError(
                f"Refusing to open non-regular file (FIFO/device): {leaf!r}"
            ) from exc
        raise MongrelKVValidationError(f"Cannot open {leaf!r}: {exc}") from exc
    file_id: Optional[_FileStatIdentity] = None
    try:
        st_pre = os.fstat(fd)
        if not stat.S_ISREG(st_pre.st_mode):
            raise MongrelKVSecurityError(f"Path is not a regular file: {leaf!r}")
        if st_pre.st_size > max_bytes:
            hint = (
                _blob_limit_override_hint(st_pre.st_size)
                if override_hint == _BLOB_LIMIT_OVERRIDE_HINT
                else override_hint
            )
            raise MongrelKVValidationError(
                _format_ceiling_error(
                    f"File {leaf!r} size {st_pre.st_size} exceeds {max_bytes}-byte ceiling",
                    hint,
                    required_bytes=st_pre.st_size,
                )
            )
        id_pre = _stat_identity_from_stat_result(st_pre)
        with os.fdopen(fd, "rb") as f:
            fd = -1
            data = f.read(max_bytes + 1)
            st_post = os.fstat(f.fileno())
            if stat.S_ISREG(st_post.st_mode):
                id_post = _stat_identity_from_stat_result(st_post)
                if id_pre == id_post and len(data) == id_post.size:
                    file_id = id_post
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > max_bytes:
        raise MongrelKVValidationError(
            _format_ceiling_error(
                f"File {leaf!r} exceeded {max_bytes}-byte ceiling during read",
                override_hint,
            )
        )
    return data, file_id


def _read_confined_leaf_fd(
    parent_fd: int,
    leaf: str,
    max_bytes: int,
    *,
    optional: bool = False,
    override_hint: Optional[str] = None,
) -> Optional[bytes]:
    """Read a regular file inside pinned `parent_fd` with `O_NOFOLLOW | O_NONBLOCK | fstat(S_ISREG)`."""
    data, _ = _read_confined_leaf_fd_with_id(
        parent_fd,
        leaf,
        max_bytes,
        optional=optional,
        override_hint=override_hint,
    )
    return data


def resolve_mongrelkv_page_path(
    raw_path: str,
    allowed_dir: Union[str, Path],
    *,
    max_blob_bytes: Optional[int] = None,
) -> Path:
    """Resolve an untrusted HTTP/API page path strictly inside `allowed_dir` (fail closed)."""
    eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
    dir_fd, leaf = _open_confined_parent_dirfd(raw_path, allowed_dir)
    try:
        leaf_flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        try:
            fd = os.open(leaf, leaf_flags, dir_fd=dir_fd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise MongrelKVSecurityError(
                    f"Refusing symlinked MongrelKV page: {raw_path!r}"
                ) from exc
            raise MongrelKVSecurityError(
                f"MongrelKV page file not found or inaccessible: {raw_path!r}"
            ) from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise MongrelKVSecurityError(
                    f"MongrelKV page path is not a regular file: {raw_path!r}"
                )
            if st.st_size <= 0 or st.st_size > eff_max_blob:
                raise MongrelKVValidationError(
                    _format_ceiling_error(
                        f"MongrelKV page file size {st.st_size} outside [1, {eff_max_blob}]",
                        _blob_limit_override_hint(st.st_size)
                        if st.st_size > eff_max_blob
                        else None,
                    )
                )
        finally:
            os.close(fd)
    finally:
        os.close(dir_fd)
    root = Path(allowed_dir).resolve(strict=True)
    return root / Path(raw_path)


def _read_bounded_regular_file_with_id(
    path: Path,
    max_bytes: int,
    *,
    override_hint: Optional[str] = None,
) -> Tuple[bytes, Optional[_FileStatIdentity]]:
    """Atomically open without following final-component symlinks, pre/post fstat, and bound read."""
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise MongrelKVSecurityError(
                f"Refusing to open symlinked file: {path}"
            ) from exc
        if exc.errno == errno.ENXIO:
            raise MongrelKVSecurityError(
                f"Refusing to open non-regular file (FIFO/device): {path}"
            ) from exc
        raise MongrelKVValidationError(f"Cannot open {path}: {exc}") from exc
    file_id: Optional[_FileStatIdentity] = None
    try:
        st_pre = os.fstat(fd)
        if not stat.S_ISREG(st_pre.st_mode):
            raise MongrelKVSecurityError(f"Path is not a regular file: {path}")
        if st_pre.st_size > max_bytes:
            hint = (
                _blob_limit_override_hint(st_pre.st_size)
                if override_hint == _BLOB_LIMIT_OVERRIDE_HINT
                else override_hint
            )
            raise MongrelKVValidationError(
                _format_ceiling_error(
                    f"File {path} size {st_pre.st_size} exceeds {max_bytes}-byte ceiling",
                    hint,
                    required_bytes=st_pre.st_size,
                )
            )
        id_pre = _stat_identity_from_stat_result(st_pre)
        with os.fdopen(fd, "rb") as f:
            fd = -1
            data = f.read(max_bytes + 1)
            st_post = os.fstat(f.fileno())
            if stat.S_ISREG(st_post.st_mode):
                id_post = _stat_identity_from_stat_result(st_post)
                if id_pre == id_post and len(data) == id_post.size:
                    file_id = id_post
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > max_bytes:
        raise MongrelKVValidationError(
            _format_ceiling_error(
                f"File {path} exceeded {max_bytes}-byte ceiling during read",
                override_hint,
            )
        )
    return data, file_id


def _read_bounded_regular_file(
    path: Path,
    max_bytes: int,
    *,
    override_hint: Optional[str] = None,
) -> bytes:
    """Atomically open without following final-component symlinks or blocking on FIFOs, fstat, and bound read."""
    data, _ = _read_bounded_regular_file_with_id(
        path, max_bytes, override_hint=override_hint
    )
    return data


_LOCAL_MODEL_FP_CACHE: Dict[
    Tuple[str, Tuple[Tuple[str, int, int], ...]], Tuple[Optional[str], Optional[bool]]
] = {}


def _resolve_local_model_provenance(
    model_path: Optional[Union[str, Path]],
) -> Tuple[Optional[str], Optional[bool]]:
    """Return cached `(vo_basis_sha256, is_oscar_rv_folded)` from local model dir."""
    if model_path is None:
        return None, None
    p = Path(model_path)
    if not p.is_dir():
        return None, None
    try:
        root = p.resolve(strict=True)
    except OSError:
        return None, None
    fp_file = root / BASE_FINGERPRINT_FILENAME
    fp_exists = _path_exists_no_follow(fp_file)
    sig_items: List[Tuple[str, int, int]] = []
    if fp_exists:
        st = os.lstat(fp_file)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            read_base_fingerprint(root)
        sig_items.append((BASE_FINGERPRINT_FILENAME, st.st_size, st.st_mtime_ns))
    else:
        cacheable = True
        for name in ("config.json", "model.safetensors.index.json"):
            cand = root / name
            if _path_exists_no_follow(cand):
                st = os.lstat(cand)
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                    cacheable = False
                    break
                sig_items.append((name, st.st_size, st.st_mtime_ns))
        if cacheable:
            for sf in sorted(
                entry for entry in root.iterdir() if entry.name.endswith(".safetensors")
            ):
                st = os.lstat(sf)
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                    cacheable = False
                    break
                sig_items.append((sf.name, st.st_size, st.st_mtime_ns))
        if not cacheable:
            return compute_base_vo_fingerprint(root), None
    cache_key = (str(root), tuple(sig_items))
    if cache_key in _LOCAL_MODEL_FP_CACHE:
        return _LOCAL_MODEL_FP_CACHE[cache_key]

    result_fp: Optional[str] = None
    result_folded: Optional[bool] = None
    if fp_exists:
        obj = read_base_fingerprint(root)
        if obj is not None:
            vo_val = obj.get("vo_basis_sha256")
            if isinstance(vo_val, str) and vo_val.strip():
                result_fp = _normalize_hex_digest(vo_val, "vo_basis_sha256")
            if result_fp is None:
                raise MongrelKVSecurityError(
                    f"{BASE_FINGERPRINT_FILENAME} missing vo_basis_sha256"
                )
            if "is_oscar_rv_folded" in obj and obj["is_oscar_rv_folded"] is not None:
                result_folded = bool(obj["is_oscar_rv_folded"])
    else:
        result_fp = compute_base_vo_fingerprint(root)

    if len(_LOCAL_MODEL_FP_CACHE) >= 32:
        _LOCAL_MODEL_FP_CACHE.pop(next(iter(_LOCAL_MODEL_FP_CACHE)))
    _LOCAL_MODEL_FP_CACHE[cache_key] = (result_fp, result_folded)
    return result_fp, result_folded


def resolve_local_model_base_fingerprint(
    model_path: Optional[Union[str, Path]],
) -> Optional[str]:
    """Return cached local model base/VO fingerprint from `mindfall_base_fingerprint.json` or `.safetensors`."""
    local_fp, _ = _resolve_local_model_provenance(model_path)
    return local_fp


def verify_local_model_base_fingerprint(
    loaded_page: "LoadedMongrelKVPage",
    model_path: Optional[Union[str, Path]],
    *,
    expected_base_fingerprint: Optional[Union[str, bytes]] = None,
    expected_is_oscar_rv_folded: Optional[bool] = None,
    fallback_model_path: Optional[Union[str, Path]] = None,
) -> Optional[str]:
    """Always enforce local model `mindfall_base_fingerprint.json`/safetensors V/O basis & fold state."""
    local_fp, local_folded = _resolve_local_model_provenance(model_path)
    if local_fp is None and fallback_model_path is not None:
        local_fp, local_folded = _resolve_local_model_provenance(fallback_model_path)
    if expected_is_oscar_rv_folded is not None and not isinstance(
        expected_is_oscar_rv_folded, bool
    ):
        raise MongrelKVSecurityError("expected_is_oscar_rv_folded must be a boolean")
    if local_fp is None:
        if expected_is_oscar_rv_folded is not None and (
            loaded_page.is_oscar_rv_folded is not expected_is_oscar_rv_folded
        ):
            raise MongrelKVSecurityError(
                "MongrelKV page is_oscar_rv_folded does not match expected fold state"
            )
        return None
    if expected_base_fingerprint is not None:
        exp_norm = _normalize_hex_digest(
            expected_base_fingerprint, "expected_base_fingerprint"
        )
        if not hmac.compare_digest(exp_norm, local_fp):
            raise MongrelKVSecurityError(
                "Requested/configured base_fingerprint does not match local serving model fingerprint"
            )
    if loaded_page.base_fingerprint is None:
        raise MongrelKVSecurityError(
            "MongrelKV page missing authenticated base_fingerprint required to verify against local serving model"
        )
    page_fp = _normalize_hex_digest(
        loaded_page.base_fingerprint, "page.base_fingerprint"
    )
    if not hmac.compare_digest(page_fp, local_fp):
        raise MongrelKVSecurityError(
            "MongrelKV page base_fingerprint does not match local model fingerprint"
        )
    if local_folded is not None:
        if (
            expected_is_oscar_rv_folded is not None
            and expected_is_oscar_rv_folded is not local_folded
        ):
            raise MongrelKVSecurityError(
                "Requested/configured is_oscar_rv_folded does not match local serving model fold state"
            )
        if (
            loaded_page.is_oscar_rv_folded is None
            or loaded_page.is_oscar_rv_folded is not local_folded
        ):
            raise MongrelKVSecurityError(
                "MongrelKV page base_fingerprint.is_oscar_rv_folded missing or mismatches local serving model"
            )
    elif expected_is_oscar_rv_folded is not None and (
        loaded_page.is_oscar_rv_folded is not expected_is_oscar_rv_folded
    ):
        raise MongrelKVSecurityError(
            "MongrelKV page base_fingerprint.is_oscar_rv_folded mismatches expected fold state"
        )
    return local_fp


def extract_chat_system_prompt(messages: Sequence[Any]) -> str:
    """Extract canonical chat system/developer prompt text (handling OpenAI text fragments; fail closed)."""
    parts: List[str] = []
    for msg in messages:
        if not isinstance(msg, Mapping) or msg.get("role") not in (
            "system",
            "developer",
        ):
            continue
        content = msg.get("content")
        if content is None:
            parts.append("")
        elif isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            frags: List[str] = []
            for item in content:
                if (
                    not isinstance(item, Mapping)
                    or item.get("type") not in ("text", "input_text")
                    or not isinstance(item.get("text"), str)
                ):
                    raise MongrelKVSecurityError(
                        "System message content list must contain only text blocks for MongrelKV verification"
                    )
                frags.append(item["text"])
            parts.append("".join(frags))
        else:
            raise MongrelKVSecurityError(
                "System message content must be a string or list of text blocks"
            )
    return "\n".join(parts)


def verify_effective_system_prompt(
    loaded_page: "LoadedMongrelKVPage",
    system_prompt: Optional[str],
    *,
    expected_system_prompt_sha256: Optional[str] = None,
) -> None:
    """Always verify the effective system prompt SHA-256 against policy and page manifest."""
    effective_sha = compute_system_prompt_sha256(system_prompt)
    if expected_system_prompt_sha256 is not None:
        exp_sha = _normalize_hex_digest(
            expected_system_prompt_sha256, "expected_system_prompt_sha256"
        )
        if not hmac.compare_digest(effective_sha, exp_sha):
            raise MongrelKVSecurityError(
                "Effective system prompt SHA-256 does not match expected system_prompt_sha256"
            )
    if loaded_page.system_prompt_sha256 is not None:
        page_sha = _normalize_hex_digest(
            loaded_page.system_prompt_sha256, "manifest.system_prompt_sha256"
        )
        if not hmac.compare_digest(effective_sha, page_sha):
            raise MongrelKVSecurityError(
                "Effective system prompt SHA-256 does not match MongrelKV page system_prompt_sha256"
            )


def compute_prefix_cache_isolation_salt(
    tenant_id: str,
    page_sha256s: Sequence[str],
    *,
    system_prompt_sha256: Optional[str] = None,
    base_fingerprint: Optional[str] = None,
    pos_offset: int = 0,
) -> str:
    """Compute the exact `spec/SECURITY.md §5` cross-language prefix-cache isolation salt."""
    if not isinstance(tenant_id, str) or "\x00" in tenant_id:
        raise MongrelKVSecurityError(
            "cache salt tenant_id must be a string without NUL bytes"
        )
    if (
        isinstance(pos_offset, bool)
        or not isinstance(pos_offset, int)
        or pos_offset < 0
        or pos_offset > 0xFFFFFFFF
    ):
        raise MongrelKVValidationError(
            f"cache salt pos_offset must be uint32 (0..=4294967295), got {pos_offset!r}"
        )
    norm_sys = ""
    if system_prompt_sha256 is not None:
        if not isinstance(system_prompt_sha256, str) or "\x00" in system_prompt_sha256:
            raise MongrelKVSecurityError(
                "cache salt system_prompt_sha256 must be a string without NUL bytes"
            )
        norm_sys = system_prompt_sha256.strip().lower()
    norm_bfp = ""
    if base_fingerprint is not None:
        if not isinstance(base_fingerprint, str) or "\x00" in base_fingerprint:
            raise MongrelKVSecurityError(
                "cache salt base_fingerprint must be a string without NUL bytes"
            )
        norm_bfp = base_fingerprint.strip().lower()
    h = hashlib.sha256()
    h.update(b"mongrelkv:salt_v1:")
    h.update(tenant_id.encode("utf-8"))
    h.update(b"\x00")
    h.update(struct.pack("<I", pos_offset))
    h.update(b"\x00")
    h.update(norm_sys.encode("utf-8"))
    h.update(b"\x00")
    h.update(norm_bfp.encode("utf-8"))
    for sha in page_sha256s:
        if not isinstance(sha, str) or "\x00" in sha:
            raise MongrelKVSecurityError(
                "cache salt page_sha256 must be a string without NUL bytes"
            )
        h.update(b"\x00")
        h.update(sha.strip().lower().encode("utf-8"))
    return f"{MONGRELKV_SALT_PREFIX}{h.hexdigest()}"


def escape_standard_cache_salt(salt: str) -> str:
    """Escape any standard request `cache_salt` attempting to spoof `mongrelkv:`."""
    if salt.startswith(MONGRELKV_SALT_PREFIX):
        return f"{STANDARD_SALT_ESCAPE_PREFIX}{salt}"
    return salt


def compute_mongrelkv_cache_key(
    *,
    model_key: Any,
    page_sha256: str,
    system_prompt_sha256: Optional[str] = None,
    base_fingerprint: Optional[str] = None,
    tenant_id: Optional[str] = None,
    pos_offset: int = 0,
) -> Tuple[Any, str]:
    """Build an isolated cache namespace key using the canonical `spec/SECURITY.md §5` salt."""
    salt = compute_prefix_cache_isolation_salt(
        tenant_id or "",
        [_normalize_hex_digest(page_sha256, "page_sha256")],
        system_prompt_sha256=(
            _normalize_hex_digest(system_prompt_sha256, "system_prompt_sha256")
            if system_prompt_sha256 is not None
            else None
        ),
        base_fingerprint=(
            _normalize_hex_digest(base_fingerprint, "base_fingerprint")
            if base_fingerprint is not None
            else None
        ),
        pos_offset=pos_offset,
    )
    return (model_key, salt)


# ---------------------------------------------------------------------------
# MKKV v1 / v2 dataclasses, parser, and encoder
# ---------------------------------------------------------------------------


class MongrelKVLayer:
    """One MKKV layer retaining raw wire slices and materializing FP32 K/V `[T, H_kv, D]` lazily.

    Raw validated wire slices (`k_data`, `v_data`, `k_scales_f16`, `v_scales_f16`, and BF16
    `uint16` views) let `_hydrate_mkkv()` dequantize directly on MLX device without allocating
    intermediate CPU FP32 arrays, while `.k` and `.v` materialize exact FP32 arrays lazily.
    """

    __slots__ = (
        "layer_id",
        "head_dim",
        "is_global",
        "quant",
        "_k",
        "_v",
        "_k_bf16_u16",
        "_v_bf16_u16",
        "k_data",
        "v_data",
        "k_scales_f16",
        "v_scales_f16",
        "_shape",
    )

    def __init__(
        self,
        layer_id: int,
        head_dim: int,
        is_global: bool,
        quant: KvQuantKind,
        k: Optional[np.ndarray] = None,
        v: Optional[np.ndarray] = None,
        *,
        _k_bf16_u16: Optional[np.ndarray] = None,
        _v_bf16_u16: Optional[np.ndarray] = None,
        k_data: Optional[Union[bytes, memoryview]] = None,
        v_data: Optional[Union[bytes, memoryview]] = None,
        k_scales_f16: Optional[Union[bytes, memoryview]] = None,
        v_scales_f16: Optional[Union[bytes, memoryview]] = None,
        _shape: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        object.__setattr__(self, "layer_id", layer_id)
        object.__setattr__(self, "head_dim", head_dim)
        object.__setattr__(self, "is_global", is_global)
        object.__setattr__(self, "quant", quant)
        object.__setattr__(self, "_k", k)
        object.__setattr__(self, "_v", v)
        object.__setattr__(self, "_k_bf16_u16", _k_bf16_u16)
        object.__setattr__(self, "_v_bf16_u16", _v_bf16_u16)
        object.__setattr__(self, "k_data", k_data)
        object.__setattr__(self, "v_data", v_data)
        object.__setattr__(self, "k_scales_f16", k_scales_f16)
        object.__setattr__(self, "v_scales_f16", v_scales_f16)
        object.__setattr__(self, "_shape", _shape)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("MongrelKVLayer is immutable")

    @property
    def k(self) -> np.ndarray:
        arr = self._k
        if arr is None:
            if self._k_bf16_u16 is not None:
                arr = (self._k_bf16_u16.astype(np.uint32) << np.uint32(16)).view(
                    np.float32
                )
            elif self.k_data is not None and self._shape is not None:
                arr = dequantize_mkkv_tensor(
                    self.k_data,
                    self.k_scales_f16 if self.k_scales_f16 is not None else b"",
                    self.quant,
                    self._shape,
                )
            else:
                raise MongrelKVValidationError(
                    f"MKKV layer {self.layer_id} has neither decoded K nor raw wire bytes"
                )
            object.__setattr__(self, "_k", arr)
        return arr

    @property
    def v(self) -> np.ndarray:
        arr = self._v
        if arr is None:
            if self._v_bf16_u16 is not None:
                arr = (self._v_bf16_u16.astype(np.uint32) << np.uint32(16)).view(
                    np.float32
                )
            elif self.v_data is not None and self._shape is not None:
                arr = dequantize_mkkv_tensor(
                    self.v_data,
                    self.v_scales_f16 if self.v_scales_f16 is not None else b"",
                    self.quant,
                    self._shape,
                )
            else:
                raise MongrelKVValidationError(
                    f"MKKV layer {self.layer_id} has neither decoded V nor raw wire bytes"
                )
            object.__setattr__(self, "_v", arr)
        return arr

    def __repr__(self) -> str:
        return (
            f"MongrelKVLayer(layer_id={self.layer_id}, head_dim={self.head_dim}, "
            f"is_global={self.is_global}, quant={self.quant!r})"
        )


@dataclass(frozen=True)
class MongrelKVPage:
    """Decoded and validated MKKV v1 or v2 binary page."""

    version: int
    is_mixed_v2: bool
    scope: str
    page_quant: KvQuantKind
    group_size: int
    n_kv_heads: int
    n_tokens: int
    layers: Tuple[MongrelKVLayer, ...]

    @property
    def magic(self) -> bytes:
        return MKKV_MAGIC

    @property
    def layer_ids(self) -> Tuple[int, ...]:
        return tuple(layer.layer_id for layer in self.layers)

    @property
    def has_local_layers(self) -> bool:
        return any(not layer.is_global for layer in self.layers)

    @property
    def has_decoded_tensors(self) -> bool:
        return all(lv._k is not None and lv._v is not None for lv in self.layers)

    def validate_numeric(self) -> None:
        """Validate canonical numeric invariants across all layers with zero FP32 allocation."""
        for lv in self.layers:
            shape = (self.n_tokens, self.n_kv_heads, lv.head_dim)
            if lv.k_data is not None and lv.v_data is not None:
                ks = lv.k_scales_f16 if lv.k_scales_f16 is not None else b""
                vs = lv.v_scales_f16 if lv.v_scales_f16 is not None else b""
                validate_mkkv_tensor_bytes(lv.k_data, ks, lv.quant, shape)
                validate_mkkv_tensor_bytes(lv.v_data, vs, lv.quant, shape)
            else:
                if not bool(np.all(np.isfinite(lv.k))) or not bool(
                    np.all(np.isfinite(lv.v))
                ):
                    raise MongrelKVValidationError(
                        f"MKKV layer {lv.layer_id} contains non-finite value"
                    )


def encode_mkkv_v1(
    *,
    scope: str,
    quant: Union[KvQuantKind, str],
    n_tokens: int,
    layers_kv: Mapping[int, Tuple[np.ndarray, np.ndarray]],
    n_kv_heads: int = BOLT_KV_HEADS,
    strict_bolt_geometry: bool = False,
    max_blob_bytes: Optional[int] = None,
) -> bytes:
    """Encode layer KV tensors `{layer_id: (k, v)}` into canonical MKKV v1 bytes."""
    eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
    is_generic_global = scope == GENERIC_GLOBAL_SCOPE
    if not is_generic_global and scope not in SCOPE_LAYERS:
        raise MongrelKVValidationError(f"Unknown MKKV scope {scope!r}")
    qkind = quant if isinstance(quant, KvQuantKind) else KvQuantKind.from_str(quant)
    if n_tokens <= 0 or n_kv_heads <= 0:
        raise MongrelKVValidationError("MKKV n_tokens and n_kv_heads must be >= 1")
    if is_generic_global:
        if strict_bolt_geometry:
            raise MongrelKVValidationError(
                "MKKV scope 'generic_global' is incompatible with strict_bolt_geometry=True"
            )
        exp_layers = tuple(sorted(int(lid) for lid in layers_kv.keys()))
        if not (1 <= len(exp_layers) <= MAX_GENERIC_GLOBAL_LAYERS) or any(
            lid < 0 or lid > 0xFFFF for lid in exp_layers
        ):
            raise MongrelKVValidationError(
                f"MKKV generic_global requires 1..={MAX_GENERIC_GLOBAL_LAYERS} valid u16 layer_ids"
            )
    else:
        if strict_bolt_geometry and n_kv_heads != BOLT_KV_HEADS:
            raise MongrelKVValidationError(
                f"Bolt E4B requires n_kv_heads={BOLT_KV_HEADS}, got {n_kv_heads}"
            )
        exp_layers = SCOPE_LAYERS[scope]
        extra = sorted(set(layers_kv.keys()) - set(exp_layers))
        if extra:
            raise MongrelKVValidationError(
                f"MKKV v1 encode received layers outside scope {scope!r}: {extra}"
            )

    # Pre-validate layer geometry and compute exact total wire size across all layers
    # so ceiling errors report the exact full-page minimum required byte cap.
    prepared_v1: List[Tuple[int, int, bool, np.ndarray, np.ndarray]] = []
    total_v1_bytes = MKKV_HEADER_BYTES
    for lid in exp_layers:
        if lid not in layers_kv:
            raise MongrelKVValidationError(f"Missing layer {lid} for scope {scope!r}")
        k_arr, v_arr = layers_kv[lid]
        k_f32 = np.ascontiguousarray(k_arr, dtype=np.float32)
        v_f32 = np.ascontiguousarray(v_arr, dtype=np.float32)
        if k_f32.ndim != 3 or k_f32.shape != v_f32.shape:
            raise MongrelKVValidationError(
                f"Layer {lid} K/V shape mismatch: {k_f32.shape} vs {v_f32.shape}"
            )
        if k_f32.shape[0] != n_tokens or k_f32.shape[1] != n_kv_heads:
            raise MongrelKVValidationError(
                f"Layer {lid} shape {k_f32.shape} mismatches ({n_tokens}, {n_kv_heads}, D)"
            )
        hd = int(k_f32.shape[2])
        is_glob = True if is_generic_global else is_global_layer(lid)
        if not is_generic_global and strict_bolt_geometry:
            exp_hd = BOLT_GLOBAL_HEAD_DIM if is_glob else BOLT_LOCAL_HEAD_DIM
            if hd != exp_hd:
                raise MongrelKVValidationError(
                    f"Bolt E4B layer {lid} head_dim {hd} != expected {exp_hd}"
                )
        exp_dlen, exp_slen = _expected_mkkv_layer_lengths(
            qkind, n_tokens, n_kv_heads, hd
        )
        total_v1_bytes += MKKV_V1_LAYER_DESC_BYTES + 2 * exp_dlen + 2 * exp_slen
        prepared_v1.append((lid, hd, is_glob, k_f32, v_f32))
    if total_v1_bytes > eff_max_blob:
        raise MongrelKVValidationError(
            _format_ceiling_error(
                f"MKKV v1 blob size {total_v1_bytes} exceeds {eff_max_blob} bytes",
                _blob_limit_override_hint(total_v1_bytes),
            )
        )

    out = bytearray()
    out.extend(
        struct.pack(
            MKKV_HEADER_FMT,
            MKKV_MAGIC,
            MKKV_VERSION_V1,
            SCOPE_TO_WIRE_ID[scope],
            qkind.as_v1_u8(),
            qkind.group_size,
            n_kv_heads,
            n_tokens,
            len(exp_layers),
            0,
        )
    )
    for lid, hd, is_glob, k_f32, v_f32 in prepared_v1:
        k_data, k_scales = quantize_mkkv_tensor(k_f32, qkind)
        v_data, v_scales = quantize_mkkv_tensor(v_f32, qkind)
        out.extend(
            struct.pack(
                MKKV_V1_LAYER_DESC_FMT,
                lid,
                hd,
                1 if is_glob else 0,
                0,
                len(k_data),
                len(v_data),
                len(k_scales),
                len(v_scales),
            )
        )
        out.extend(k_data)
        out.extend(v_data)
        out.extend(k_scales)
        out.extend(v_scales)
    return bytes(out)


def encode_mkkv_v2(
    *,
    scope: str,
    n_tokens: int,
    layers_kv: Mapping[int, Tuple[np.ndarray, np.ndarray]],
    layer_quants: Mapping[int, Union[KvQuantKind, str]],
    n_kv_heads: int = BOLT_KV_HEADS,
    strict_bolt_geometry: bool = False,
    max_blob_bytes: Optional[int] = None,
) -> bytes:
    """Encode mixed per-layer precision KV tensors into canonical MKKV v2 bytes."""
    eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
    is_generic_global = scope == GENERIC_GLOBAL_SCOPE
    if not is_generic_global and scope not in SCOPE_LAYERS:
        raise MongrelKVValidationError(f"Unknown MKKV scope {scope!r}")
    if n_tokens <= 0 or n_kv_heads <= 0:
        raise MongrelKVValidationError("MKKV v2 n_tokens and n_kv_heads must be >= 1")
    if is_generic_global:
        if strict_bolt_geometry:
            raise MongrelKVValidationError(
                "MKKV scope 'generic_global' is incompatible with strict_bolt_geometry=True"
            )
        exp_layers = tuple(sorted(int(lid) for lid in layers_kv.keys()))
        if not (1 <= len(exp_layers) <= MAX_GENERIC_GLOBAL_LAYERS) or any(
            lid < 0 or lid > 0xFFFF for lid in exp_layers
        ):
            raise MongrelKVValidationError(
                f"MKKV generic_global requires 1..={MAX_GENERIC_GLOBAL_LAYERS} valid u16 layer_ids"
            )
        exp_set = set(exp_layers)
        extra_q = sorted(set(layer_quants.keys()) - exp_set)
        if extra_q:
            raise MongrelKVValidationError(
                f"MKKV v2 layer_quants outside layers_kv for generic_global: {extra_q}"
            )
    else:
        if strict_bolt_geometry and n_kv_heads != BOLT_KV_HEADS:
            raise MongrelKVValidationError(
                f"Bolt E4B requires n_kv_heads={BOLT_KV_HEADS}, got {n_kv_heads}"
            )
        exp_layers = SCOPE_LAYERS[scope]
        exp_set = set(exp_layers)
        extra_q = sorted(set(layer_quants.keys()) - exp_set)
        extra_kv = sorted(set(layers_kv.keys()) - exp_set)
        if extra_q or extra_kv:
            raise MongrelKVValidationError(
                f"MKKV v2 layers outside scope {scope!r}: quants={extra_q}, kv={extra_kv}"
            )

    # Pre-validate layer geometry and compute exact total wire size across all layers
    # so ceiling errors report the exact full-page minimum required byte cap.
    prepared_v2: List[Tuple[int, int, KvQuantKind, np.ndarray, np.ndarray]] = []
    total_v2_bytes = MKKV_HEADER_BYTES
    for lid in exp_layers:
        if lid not in layers_kv or lid not in layer_quants:
            raise MongrelKVValidationError(
                f"Missing KV tensors or quant kind for layer {lid} in scope {scope!r}"
            )
        raw_q = layer_quants[lid]
        lq = raw_q if isinstance(raw_q, KvQuantKind) else KvQuantKind.from_str(raw_q)
        k_arr, v_arr = layers_kv[lid]
        k_f32 = np.ascontiguousarray(k_arr, dtype=np.float32)
        v_f32 = np.ascontiguousarray(v_arr, dtype=np.float32)
        if k_f32.ndim != 3 or k_f32.shape != v_f32.shape:
            raise MongrelKVValidationError(
                f"Layer {lid} K/V shape mismatch: {k_f32.shape} vs {v_f32.shape}"
            )
        if k_f32.shape[0] != n_tokens or k_f32.shape[1] != n_kv_heads:
            raise MongrelKVValidationError(
                f"Layer {lid} shape {k_f32.shape} mismatches ({n_tokens}, {n_kv_heads}, D)"
            )
        hd = int(k_f32.shape[2])
        is_glob = True if is_generic_global else is_global_layer(lid)
        if not is_generic_global and strict_bolt_geometry:
            exp_hd = BOLT_GLOBAL_HEAD_DIM if is_glob else BOLT_LOCAL_HEAD_DIM
            if hd != exp_hd:
                raise MongrelKVValidationError(
                    f"Bolt E4B layer {lid} head_dim {hd} != expected {exp_hd}"
                )
        exp_dlen, exp_slen = _expected_mkkv_layer_lengths(
            lq, n_tokens, n_kv_heads, hd
        )
        total_v2_bytes += MKKV_V2_LAYER_DESC_BYTES + 2 * exp_dlen + 2 * exp_slen
        prepared_v2.append((lid, hd, lq, k_f32, v_f32))
    if total_v2_bytes > eff_max_blob:
        raise MongrelKVValidationError(
            _format_ceiling_error(
                f"MKKV v2 blob size {total_v2_bytes} exceeds {eff_max_blob} bytes",
                _blob_limit_override_hint(total_v2_bytes),
            )
        )

    out = bytearray()
    out.extend(
        struct.pack(
            MKKV_HEADER_FMT,
            MKKV_MAGIC,
            MKKV_VERSION_V2,
            SCOPE_TO_WIRE_ID[scope],
            MKKV_QUANT_MIXED_V2,
            0,
            n_kv_heads,
            n_tokens,
            len(exp_layers),
            0,
        )
    )
    for lid, hd, lq, k_f32, v_f32 in prepared_v2:
        k_data, k_scales = quantize_mkkv_tensor(k_f32, lq)
        v_data, v_scales = quantize_mkkv_tensor(v_f32, lq)
        out.extend(
            struct.pack(
                MKKV_V2_LAYER_DESC_FMT,
                lid,
                hd,
                lq.as_v2_u8(),
                lq.group_size,
                0,
                0,
                len(k_data),
                len(v_data),
                len(k_scales),
                len(v_scales),
            )
        )
        out.extend(k_data)
        out.extend(v_data)
        out.extend(k_scales)
        out.extend(v_scales)
    return bytes(out)


def parse_mkkv(
    blob: Union[bytes, bytearray, memoryview],
    *,
    strict_bolt_geometry: bool = False,
    validate_numeric: bool = True,
    decode_tensors: bool = True,
    max_blob_bytes: Optional[int] = None,
    max_decoded_bytes: Optional[int] = None,
) -> MongrelKVPage:
    """Strictly parse an MKKV v1 or v2 binary page (fail closed, zero CPU FP32 eager alloc)."""
    eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
    eff_max_decoded = resolve_max_decoded_bytes(max_decoded_bytes)
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise MongrelKVValidationError("MKKV payload must be bytes")
    data = memoryview(blob)
    if len(data) > eff_max_blob:
        raise MongrelKVValidationError(
            _format_ceiling_error(
                f"MKKV blob length {len(data)} exceeds {eff_max_blob} bytes",
                _blob_limit_override_hint(len(data)),
            )
        )
    if len(data) < MKKV_HEADER_BYTES:
        raise MongrelKVValidationError(
            f"MKKV blob truncated: {len(data)} < {MKKV_HEADER_BYTES}-byte header"
        )
    (
        magic,
        version,
        scope_id,
        quant_byte,
        group_size,
        n_kv_heads,
        n_tokens,
        n_layers,
        flags,
    ) = struct.unpack_from(MKKV_HEADER_FMT, data, 0)
    if magic != MKKV_MAGIC:
        raise MongrelKVValidationError(
            f"MKKV magic mismatch: got {magic!r}, expected {MKKV_MAGIC!r}"
        )
    if flags != 0:
        raise MongrelKVValidationError(f"Unsupported non-zero MKKV flags 0x{flags:04x}")
    if scope_id not in WIRE_ID_TO_SCOPE:
        raise MongrelKVValidationError(f"Unknown MKKV scope_id {scope_id}")
    scope = WIRE_ID_TO_SCOPE[scope_id]
    is_generic_global = scope == GENERIC_GLOBAL_SCOPE
    if is_generic_global:
        if strict_bolt_geometry:
            raise MongrelKVValidationError(
                "MKKV scope_id 8 ('generic_global') is incompatible with strict_bolt_geometry=True"
            )
        exp_layers: Optional[Tuple[int, ...]] = None
        if n_layers < 1 or n_layers > MAX_GENERIC_GLOBAL_LAYERS:
            raise MongrelKVValidationError(
                f"MKKV generic_global n_layers ({n_layers}) must be in 1..={MAX_GENERIC_GLOBAL_LAYERS}"
            )
    else:
        exp_layers = SCOPE_LAYERS[scope]
        if n_layers != len(exp_layers):
            raise MongrelKVValidationError(
                f"MKKV n_layers ({n_layers}) != expected {len(exp_layers)} for scope {scope!r}"
            )
    if n_tokens == 0 or n_kv_heads == 0:
        raise MongrelKVValidationError(
            f"MKKV invalid geometry n_tokens={n_tokens} n_kv_heads={n_kv_heads}"
        )
    if not is_generic_global and strict_bolt_geometry and n_kv_heads != BOLT_KV_HEADS:
        raise MongrelKVValidationError(
            f"MKKV n_kv_heads ({n_kv_heads}) does not match Bolt E4B ({BOLT_KV_HEADS})"
        )

    if version == MKKV_VERSION_V1:
        is_mixed_v2 = False
        page_quant = KvQuantKind.from_v1_u8(quant_byte)
        if group_size != page_quant.group_size:
            raise MongrelKVValidationError(
                f"MKKV v1 group_size ({group_size}) != expected {page_quant.group_size}"
            )
        desc_size = MKKV_V1_LAYER_DESC_BYTES
    elif version == MKKV_VERSION_V2:
        is_mixed_v2 = True
        page_quant = KvQuantKind.BF16
        if quant_byte != MKKV_QUANT_MIXED_V2:
            raise MongrelKVValidationError(
                f"MKKV v2 header quant_id (0x{quant_byte:02x}) must be 0xFF"
            )
        if group_size != 0:
            raise MongrelKVValidationError(
                f"MKKV v2 header group_size ({group_size}) must be 0"
            )
        desc_size = MKKV_V2_LAYER_DESC_BYTES
    else:
        raise MongrelKVValidationError(
            f"Unsupported MKKV version {version} (expected 1 or 2)"
        )

    # First pass: validate all descriptors and total decoded memory before dequantizing.
    pos = MKKV_HEADER_BYTES
    specs = []
    total_decoded_bytes = 0
    prev_lid = -1
    for idx in range(n_layers):
        if pos + desc_size > len(data):
            raise MongrelKVValidationError(
                f"MKKV truncated layer descriptor at index {idx}"
            )
        if not is_mixed_v2:
            lid, hd, is_glob_b, res, k_len, v_len, ks_len, vs_len = struct.unpack_from(
                MKKV_V1_LAYER_DESC_FMT, data, pos
            )
            if is_glob_b > 1:
                raise MongrelKVValidationError(
                    f"MKKV v1 invalid is_global byte {is_glob_b}"
                )
            if res != 0:
                raise MongrelKVValidationError(
                    f"MKKV v1 layer {lid} non-zero reserved byte 0x{res:02x}"
                )
            if is_generic_global:
                if is_glob_b != 1:
                    raise MongrelKVValidationError(
                        f"MKKV v1 generic_global layer {lid} requires is_global=1"
                    )
                exp_glob = True
            else:
                assert exp_layers is not None
                exp_glob = is_global_layer(exp_layers[idx])
                if (is_glob_b == 1) != exp_glob:
                    raise MongrelKVValidationError(
                        f"MKKV v1 layer {lid} is_global={is_glob_b == 1} != expected {exp_glob}"
                    )
            lq = page_quant
        else:
            lid, hd, lq_byte, lgs, res0, res1, k_len, v_len, ks_len, vs_len = (
                struct.unpack_from(MKKV_V2_LAYER_DESC_FMT, data, pos)
            )
            lq = KvQuantKind.from_v2_u8(lq_byte)
            if lgs != lq.group_size:
                raise MongrelKVValidationError(
                    f"MKKV v2 layer {lid} layer_group_size ({lgs}) != expected {lq.group_size}"
                )
            if res0 != 0 or res1 != 0:
                raise MongrelKVValidationError(
                    f"MKKV v2 layer {lid} non-zero reserved bytes ({res0}, {res1})"
                )
            if is_generic_global:
                exp_glob = True
            else:
                assert exp_layers is not None
                exp_glob = is_global_layer(exp_layers[idx])
        pos += desc_size

        if is_generic_global:
            if lid <= prev_lid:
                raise MongrelKVValidationError(
                    f"MKKV generic_global layer[{idx}] id ({lid}) must be strictly ascending after {prev_lid}"
                )
            prev_lid = lid
        else:
            assert exp_layers is not None
            exp_lid = exp_layers[idx]
            if lid != exp_lid:
                raise MongrelKVValidationError(
                    f"MKKV layer[{idx}] id ({lid}) != expected {exp_lid} for scope {scope!r}"
                )
        if not is_generic_global and strict_bolt_geometry:
            exp_hd = BOLT_GLOBAL_HEAD_DIM if exp_glob else BOLT_LOCAL_HEAD_DIM
            if hd != exp_hd:
                raise MongrelKVValidationError(
                    f"MKKV layer {lid} head_dim ({hd}) != expected Bolt E4B {exp_hd}"
                )
        exp_data_len, exp_scales_len = _expected_mkkv_layer_lengths(
            lq, n_tokens, n_kv_heads, hd
        )
        if k_len != exp_data_len or v_len != exp_data_len:
            raise MongrelKVValidationError(
                f"MKKV layer {lid} k/v byte lengths ({k_len}/{v_len}) != expected {exp_data_len}"
            )
        if ks_len != exp_scales_len or vs_len != exp_scales_len:
            raise MongrelKVValidationError(
                f"MKKV layer {lid} scale byte lengths ({ks_len}/{vs_len}) != expected {exp_scales_len}"
            )
        need = k_len + v_len + ks_len + vs_len
        if pos + need > len(data):
            raise MongrelKVValidationError(
                f"MKKV layer {lid} truncated payload: need {need} bytes at offset {pos}"
            )
        layer_decoded = n_tokens * n_kv_heads * hd * 2 * 4
        total_decoded_bytes += layer_decoded
        k_start = pos
        v_start = k_start + k_len
        ks_start = v_start + v_len
        vs_start = ks_start + ks_len
        pos = vs_start + vs_len
        specs.append(
            (
                lid,
                hd,
                exp_glob,
                lq,
                k_start,
                k_len,
                v_start,
                v_len,
                ks_start,
                ks_len,
                vs_start,
                vs_len,
            )
        )

    if pos != len(data):
        raise MongrelKVValidationError(
            f"MKKV trailing bytes after payload: {len(data) - pos} unexpected byte(s)"
        )
    if total_decoded_bytes > eff_max_decoded:
        raise MongrelKVValidationError(
            _format_ceiling_error(
                f"MKKV decoded FP32 size {total_decoded_bytes} exceeds {eff_max_decoded} bytes",
                _decoded_limit_override_hint(total_decoded_bytes),
            )
        )

    layers: List[MongrelKVLayer] = []
    for lid, hd, is_glob, lq, ks, kl, vs, vl, kss, ksl, vss, vsl in specs:
        shape = (n_tokens, n_kv_heads, hd)
        k_view = data[ks : ks + kl]
        v_view = data[vs : vs + vl]
        ks_view = data[kss : kss + ksl]
        vs_view = data[vss : vss + vsl]
        if validate_numeric:
            validate_mkkv_tensor_bytes(k_view, ks_view, lq, shape)
            validate_mkkv_tensor_bytes(v_view, vs_view, lq, shape)
        if lq is KvQuantKind.BF16:
            k_u16 = (
                np.frombuffer(k_view, dtype="<u2").reshape(shape)
                if decode_tensors
                else None
            )
            v_u16 = (
                np.frombuffer(v_view, dtype="<u2").reshape(shape)
                if decode_tensors
                else None
            )
            layers.append(
                MongrelKVLayer(
                    layer_id=lid,
                    head_dim=hd,
                    is_global=is_glob,
                    quant=lq,
                    _k_bf16_u16=k_u16,
                    _v_bf16_u16=v_u16,
                    k_data=k_view,
                    v_data=v_view,
                    k_scales_f16=ks_view,
                    v_scales_f16=vs_view,
                    _shape=shape,
                )
            )
            continue
        layers.append(
            MongrelKVLayer(
                layer_id=lid,
                head_dim=hd,
                is_global=is_glob,
                quant=lq,
                k_data=k_view,
                v_data=v_view,
                k_scales_f16=ks_view,
                v_scales_f16=vs_view,
                _shape=shape,
            )
        )

    return MongrelKVPage(
        version=version,
        is_mixed_v2=is_mixed_v2,
        scope=scope,
        page_quant=page_quant,
        group_size=group_size,
        n_kv_heads=n_kv_heads,
        n_tokens=n_tokens,
        layers=tuple(layers),
    )


# ---------------------------------------------------------------------------
# Hybrid state common envelope, MHSP v1/v2 (Qwen4), CHSP v1/v2 (Cascade 3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HybridEnvelope:
    """Common 152-byte envelope shared by CHSP and MHSP v1/v2 pages."""

    magic: bytes
    version: int
    flags: int
    header_bytes: int
    payload_bytes: int
    n_pos: int
    tmax: int
    model_fingerprint: bytes
    tokenizer_fingerprint: bytes
    adapter_fingerprint: bytes
    prefix_token_sha256: bytes

    @property
    def recurrent_quant(self) -> HybridRecurrentQuant:
        if self.flags & HYBRID_FLAG_ENABLE_THINKING:
            raise MongrelKVValidationError(
                "hybrid-state page flags bit 0 (enable_thinking) must be 0"
            )
        if self.version == HYBRID_STATE_PAGE_VERSION_V1:
            if self.flags != 0:
                raise MongrelKVValidationError(
                    f"hybrid-state v1 reserved flag bits must be zero (flags=0x{self.flags:04x})"
                )
            return HybridRecurrentQuant.FP32
        if self.version == HYBRID_STATE_PAGE_VERSION_V2:
            if self.flags & ~(
                HYBRID_FLAG_ENABLE_THINKING | HYBRID_FLAG_RECURRENT_QUANT_MASK
            ):
                raise MongrelKVValidationError(
                    f"hybrid-state v2 reserved flag bits must be zero (flags=0x{self.flags:04x})"
                )
            qbits = self.flags & HYBRID_FLAG_RECURRENT_QUANT_MASK
            if qbits == HYBRID_FLAG_RECURRENT_QUANT_INT8_G32:
                return HybridRecurrentQuant.INT8_G32
            if qbits == HYBRID_FLAG_RECURRENT_QUANT_BF16:
                return HybridRecurrentQuant.BF16
            raise MongrelKVValidationError(
                f"hybrid-state v2 requires valid recurrent quant flag (got 0x{qbits:04x})"
            )
        raise MongrelKVValidationError(
            f"Unsupported hybrid-state page version {self.version}"
        )

    def validate(self) -> HybridRecurrentQuant:
        if self.magic not in (CHSP_MAGIC, MHSP_MAGIC):
            raise MongrelKVValidationError(
                f"Unknown hybrid-state page magic {self.magic!r}"
            )
        rq = self.recurrent_quant
        if self.header_bytes < HYBRID_ENVELOPE_BYTES:
            raise MongrelKVValidationError(
                f"hybrid-state header_bytes {self.header_bytes} < {HYBRID_ENVELOPE_BYTES}"
            )
        if self.n_pos <= 0:
            raise MongrelKVValidationError("hybrid-state page n_pos must be >= 1")
        if self.tmax <= 0:
            raise MongrelKVValidationError("hybrid-state page tmax must be >= 1")
        if self.n_pos > self.tmax:
            raise MongrelKVValidationError(
                f"hybrid-state page n_pos {self.n_pos} exceeds tmax {self.tmax}"
            )
        total = self.header_bytes + self.payload_bytes
        if total > MAX_HYBRID_PAGE_BYTES:
            raise MongrelKVValidationError(
                f"hybrid-state page {total} bytes exceeds {MAX_HYBRID_PAGE_BYTES}"
            )
        for name, fp in (
            ("model_fingerprint", self.model_fingerprint),
            ("tokenizer_fingerprint", self.tokenizer_fingerprint),
            ("adapter_fingerprint", self.adapter_fingerprint),
            ("prefix_token_sha256", self.prefix_token_sha256),
        ):
            if (
                not isinstance(fp, (bytes, bytearray))
                or len(fp) != HYBRID_FINGERPRINT_BYTES
            ):
                raise MongrelKVValidationError(
                    f"hybrid-state {name} must be {HYBRID_FINGERPRINT_BYTES} bytes"
                )
        return rq

    def encode(self) -> bytes:
        self.validate()
        return struct.pack(
            HYBRID_ENVELOPE_FMT,
            self.magic,
            self.version,
            self.flags,
            self.header_bytes,
            self.payload_bytes,
            self.n_pos,
            self.tmax,
            self.model_fingerprint,
            self.tokenizer_fingerprint,
            self.adapter_fingerprint,
            self.prefix_token_sha256,
        )

    @classmethod
    def decode(cls, data: bytes) -> "HybridEnvelope":
        if len(data) < HYBRID_ENVELOPE_BYTES:
            raise MongrelKVValidationError(
                f"hybrid-state page truncated: {len(data)} < {HYBRID_ENVELOPE_BYTES}"
            )
        if len(data) > MAX_HYBRID_PAGE_BYTES:
            raise MongrelKVValidationError(
                f"hybrid-state page {len(data)} exceeds {MAX_HYBRID_PAGE_BYTES}"
            )
        fields = struct.unpack_from(HYBRID_ENVELOPE_FMT, data, 0)
        env = cls(*fields)
        env.validate()
        total = env.header_bytes + env.payload_bytes
        if total != len(data):
            raise MongrelKVValidationError(
                f"hybrid-state page size mismatch: declared {total}, got {len(data)}"
            )
        return env

    def verify_fingerprints(
        self,
        *,
        expected_model: Optional[Union[str, bytes]],
        expected_tokenizer: Optional[Union[str, bytes]] = None,
        expected_adapter: Optional[Union[str, bytes]] = None,
    ) -> None:
        """Fail closed unless every supplied fingerprint matches in constant time."""
        if expected_model is not None:
            want_m = _normalize_hex_digest(expected_model, "expected_model")
            if not hmac.compare_digest(self.model_fingerprint.hex(), want_m):
                raise MongrelKVSecurityError(
                    "hybrid-state page model_fingerprint mismatch"
                )
        if expected_tokenizer is not None:
            want_t = _normalize_hex_digest(expected_tokenizer, "expected_tokenizer")
            if not hmac.compare_digest(self.tokenizer_fingerprint.hex(), want_t):
                raise MongrelKVSecurityError(
                    "hybrid-state page tokenizer_fingerprint mismatch"
                )
        if expected_adapter is not None:
            want_a = _normalize_hex_digest(expected_adapter, "expected_adapter")
            if not hmac.compare_digest(self.adapter_fingerprint.hex(), want_a):
                raise MongrelKVSecurityError(
                    "hybrid-state page adapter_fingerprint mismatch"
                )


class _BinaryReader:
    """Bounds-checked little-endian binary reader over untrusted bytes (zero-copy)."""

    def __init__(self, data: Union[bytes, bytearray, memoryview]):
        self._data = memoryview(data)
        self._pos = 0

    @property
    def remaining(self) -> int:
        return len(self._data) - self._pos

    def take(self, n: int, what: str) -> memoryview:
        if n < 0 or self._pos + n > len(self._data):
            raise MongrelKVValidationError(
                f"{what} truncated: need {n} bytes, {self.remaining} remain"
            )
        out = self._data[self._pos : self._pos + n]
        self._pos += n
        return out

    def skip(self, n: int, what: str) -> None:
        if n < 0 or self._pos + n > len(self._data):
            raise MongrelKVValidationError(
                f"{what} truncated: need {n} bytes, {self.remaining} remain"
            )
        self._pos += n

    def unpack(self, fmt: str, what: str) -> Tuple[Any, ...]:
        sz = struct.calcsize(fmt)
        return struct.unpack(fmt, self.take(sz, what))

    def f32_array(self, n: int, what: str) -> np.ndarray:
        raw = self.take(n * 4, what)
        arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
        if not np.all(np.isfinite(arr)):
            raise MongrelKVValidationError(f"{what} contains non-finite FP32 value")
        return arr

    def expect_end(self, what: str) -> None:
        if self.remaining != 0:
            raise MongrelKVValidationError(
                f"{what} has {self.remaining} trailing unparsed byte(s)"
            )


def _pack_finite_f32(arr: np.ndarray, what: str) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(f32)):
        raise MongrelKVValidationError(f"{what} contains non-finite FP32 value")
    return f32.astype("<f4").tobytes()


# --- Qwen4 MHSP v1 / v2 ---


@dataclass(frozen=True)
class Qwen4Header:
    hidden: int
    n_layers: int
    n_qsa: int
    n_gdn: int
    n_kv_heads: int
    head_dim: int
    idx_hd: int
    idx_kpool: int
    ple_index: int
    hc: int
    gdn_nk: int
    gdn_nv: int
    gdn_dk: int
    gdn_dv: int
    gdn_dconv: int
    ple_conv_k: int
    ple_ngram: int
    vocab: int
    kv_type: Qwen4KvType
    has_mtp: int = 0
    enable_thinking: int = 0
    reserved: int = 0

    def gdn_c(self) -> int:
        return 2 * self.gdn_nk * self.gdn_dk + self.gdn_nv * self.gdn_dv

    def gdn_conv_elements(self) -> int:
        if self.gdn_dconv == 0:
            raise MongrelKVValidationError("MHSP gdn_dconv must be >= 1")
        return _checked_hybrid_byte_len(
            (self.gdn_dconv - 1, self.gdn_c()), "MHSP GDN conv elements"
        )

    def gdn_state_elements(self) -> int:
        return _checked_hybrid_byte_len(
            (self.gdn_nv, self.gdn_dk, self.gdn_dv), "MHSP GDN state elements"
        )

    def ple_conv_elements(self) -> int:
        if self.ple_conv_k == 0:
            raise MongrelKVValidationError("MHSP ple_conv_k must be >= 1")
        return _checked_hybrid_byte_len(
            (self.ple_conv_k - 1, self.ple_ngram, self.hc, self.hidden),
            "MHSP PLE conv elements",
        )

    def nextn_elements(self) -> int:
        return _checked_hybrid_byte_len((self.hc, self.hidden), "MHSP last_h_nextn")

    def kv_tensor_bytes(self, n_pos: int) -> int:
        return _checked_hybrid_byte_len(
            (n_pos, self.n_kv_heads, self.kv_type.head_bytes(self.head_dim)),
            "MHSP KV tensor bytes",
        )

    def kv_f32_bytes(self, n_pos: int) -> int:
        return _checked_hybrid_byte_len(
            (n_pos, self.n_kv_heads, self.head_dim, 4),
            "MHSP materialized FP32 KV tensor bytes",
        )

    def indexer_ring_elements(self) -> int:
        return _checked_hybrid_byte_len(
            (MHSP_INDEXER_RING_ENTRIES, self.idx_hd), "MHSP indexer ring elements"
        )

    def validate(self) -> None:
        if self.enable_thinking != 0:
            raise MongrelKVValidationError(
                f"MHSP enable_thinking must be 0 (got {self.enable_thinking})"
            )
        if self.reserved != 0:
            raise MongrelKVValidationError(
                f"MHSP header reserved byte must be 0 (got {self.reserved})"
            )
        if self.has_mtp not in (0, 1):
            raise MongrelKVValidationError(
                f"MHSP has_mtp must be 0 or 1 (got {self.has_mtp})"
            )
        if self.n_qsa + self.n_gdn != self.n_layers:
            raise MongrelKVValidationError(
                f"MHSP n_qsa ({self.n_qsa}) + n_gdn ({self.n_gdn}) != n_layers ({self.n_layers})"
            )
        max_layers = 65535 if self.has_mtp else 65536
        if self.n_layers > max_layers:
            raise MongrelKVValidationError(
                f"MHSP n_layers ({self.n_layers}) exceeds maximum {max_layers}"
            )
        if self.n_layers > 0 and self.ple_index >= self.n_layers:
            raise MongrelKVValidationError(
                f"MHSP ple_index ({self.ple_index}) >= n_layers ({self.n_layers})"
            )
        if self.ple_ngram > 64:
            raise MongrelKVValidationError(
                f"MHSP ple_ngram ({self.ple_ngram}) exceeds maximum 64"
            )
        if (
            self.hidden <= 0
            or self.head_dim <= 0
            or self.n_kv_heads <= 0
            or self.vocab <= 0
        ):
            raise MongrelKVValidationError(
                "MHSP hidden, head_dim, n_kv_heads, and vocab must be >= 1"
            )
        self.kv_type.head_bytes(self.head_dim)
        self.gdn_conv_elements()
        self.gdn_state_elements()
        self.ple_conv_elements()
        self.nextn_elements()

    def encode(self) -> bytes:
        self.validate()
        return struct.pack(
            MHSP_FIXED_HEADER_FMT,
            self.hidden,
            self.n_layers,
            self.n_qsa,
            self.n_gdn,
            self.n_kv_heads,
            self.head_dim,
            self.idx_hd,
            self.idx_kpool,
            self.ple_index,
            self.hc,
            self.gdn_nk,
            self.gdn_nv,
            self.gdn_dk,
            self.gdn_dv,
            self.gdn_dconv,
            self.ple_conv_k,
            self.ple_ngram,
            self.vocab,
            int(self.kv_type),
            self.has_mtp,
            self.enable_thinking,
            self.reserved,
        )

    @classmethod
    def decode(cls, data: bytes) -> "Qwen4Header":
        if len(data) != MHSP_FIXED_HEADER_BYTES:
            raise MongrelKVValidationError(
                f"MHSP family header must be {MHSP_FIXED_HEADER_BYTES} bytes, got {len(data)}"
            )
        vals = struct.unpack(MHSP_FIXED_HEADER_FMT, data)
        hdr = cls(
            hidden=vals[0],
            n_layers=vals[1],
            n_qsa=vals[2],
            n_gdn=vals[3],
            n_kv_heads=vals[4],
            head_dim=vals[5],
            idx_hd=vals[6],
            idx_kpool=vals[7],
            ple_index=vals[8],
            hc=vals[9],
            gdn_nk=vals[10],
            gdn_nv=vals[11],
            gdn_dk=vals[12],
            gdn_dv=vals[13],
            gdn_dconv=vals[14],
            ple_conv_k=vals[15],
            ple_ngram=vals[16],
            vocab=vals[17],
            kv_type=Qwen4KvType.from_u8(vals[18]),
            has_mtp=vals[19],
            enable_thinking=vals[20],
            reserved=vals[21],
        )
        hdr.validate()
        return hdr


@dataclass(frozen=True)
class Qwen4LayerRow:
    layer_id: int
    layer_type: int
    presence: int
    pool_stride: int
    n_pool: int
    reserved: int = 0

    def validate(self, n_pos: int) -> None:
        if self.layer_type not in (
            MHSP_LAYER_TYPE_GDN,
            MHSP_LAYER_TYPE_QSA,
            MHSP_LAYER_TYPE_MTP,
        ):
            raise MongrelKVValidationError(
                f"MHSP layer {self.layer_id} unknown layer_type {self.layer_type}"
            )
        if self.reserved != 0:
            raise MongrelKVValidationError(
                f"MHSP layer {self.layer_id} reserved field must be 0"
            )
        if self.presence & ~0b1111:
            raise MongrelKVValidationError(
                f"MHSP layer {self.layer_id} unknown presence bits 0x{self.presence:02x}"
            )
        if self.layer_type == MHSP_LAYER_TYPE_GDN:
            allowed_presence = MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN
        elif self.layer_type == MHSP_LAYER_TYPE_QSA:
            allowed_presence = MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER
        else:
            allowed_presence = MHSP_PRESENCE_KV
        if self.presence & ~allowed_presence:
            raise MongrelKVValidationError(
                f"MHSP layer {self.layer_id} (type={self.layer_type}) has forbidden presence bits 0x{self.presence:02x}"
            )
        if self.pool_stride <= 0:
            raise MongrelKVValidationError(
                f"MHSP layer {self.layer_id} pool_stride must be >= 1"
            )
        if (self.presence & MHSP_PRESENCE_INDEXER) and self.pool_stride > 64:
            raise MongrelKVValidationError(
                f"MHSP layer {self.layer_id} indexer pool_stride {self.pool_stride} > 64"
            )
        expected_pool = n_pos // self.pool_stride
        if self.n_pool != expected_pool:
            raise MongrelKVValidationError(
                f"MHSP layer {self.layer_id} n_pool {self.n_pool} != n_pos // pool_stride ({expected_pool})"
            )

    def encode(self) -> bytes:
        return struct.pack(
            MHSP_LAYER_ROW_FMT,
            self.layer_id,
            self.layer_type,
            self.presence,
            self.pool_stride,
            self.n_pool,
            self.reserved,
        )


@dataclass(frozen=True)
class Qwen4IndexerState:
    ring: np.ndarray  # [64, idx_hd] FP32
    pooled_keys: np.ndarray  # [n_pool, idx_hd] FP32


@dataclass(frozen=True)
class Qwen4GdnState:
    conv_state: Optional[np.ndarray]  # [gdn_dconv - 1, gdn_c] FP32
    state: Optional[
        np.ndarray
    ] = None  # [gdn_nv, gdn_dv, gdn_dk] FP32 (None when decode_recurrent_states=False)
    raw_state_bytes: Optional[bytes] = None


@dataclass(frozen=True)
class Qwen4LayerState:
    row: Qwen4LayerRow
    k_bytes: Optional[bytes] = None
    v_bytes: Optional[bytes] = None
    indexer: Optional[Qwen4IndexerState] = None
    gdn: Optional[Qwen4GdnState] = None


@dataclass(frozen=True)
class Qwen4StatePage:
    """Validated MHSP v1/v2 page (supports zero-dequant metadata & raw-recurrent modes)."""

    envelope: HybridEnvelope
    header: Qwen4Header
    layers: Tuple[Qwen4LayerState, ...]
    ple_conv: np.ndarray  # [ple_conv_k - 1, ple_ngram, hc, hidden] FP32 (empty if metadata-only)
    tok_hist: np.ndarray  # [n_pos] int32
    last_h_nextn: np.ndarray  # [hc, hidden] FP32 (empty if metadata-only)
    tensors_decoded: bool = True

    @property
    def magic(self) -> bytes:
        return MHSP_MAGIC

    @property
    def recurrent_quant(self) -> HybridRecurrentQuant:
        return self.envelope.recurrent_quant

    def validate(self) -> None:
        self.envelope.validate()
        if self.envelope.magic != MHSP_MAGIC:
            raise MongrelKVValidationError("MHSP envelope magic mismatch")
        self.header.validate()
        expected_rows = self.header.n_layers + self.header.has_mtp
        if len(self.layers) != expected_rows:
            raise MongrelKVValidationError(
                f"MHSP per-layer table has {len(self.layers)} rows, expected {expected_rows}"
            )
        n_pos = self.envelope.n_pos
        kv_bytes = self.header.kv_tensor_bytes(n_pos)
        ring_el = self.header.indexer_ring_elements()
        conv_el = self.header.gdn_conv_elements()
        state_el = self.header.gdn_state_elements()
        rquant = self.envelope.recurrent_quant
        exp_state_bytes = rquant.encoded_byte_len(state_el, "MHSP GDN state")

        qsa_rows = 0
        gdn_rows = 0
        mtp_rows = 0
        seen_ids = set()
        for layer in self.layers:
            row = layer.row
            row.validate(n_pos)
            p = row.presence
            if p & MHSP_PRESENCE_INDEXER:
                if self.header.idx_hd <= 0:
                    raise MongrelKVValidationError(
                        f"MHSP layer {row.layer_id} has PRESENCE_INDEXER but header idx_hd == 0"
                    )
                if row.pool_stride != self.header.idx_kpool:
                    raise MongrelKVValidationError(
                        f"MHSP layer {row.layer_id} pool_stride {row.pool_stride} != idx_kpool {self.header.idx_kpool}"
                    )
            if self.tensors_decoded:
                if bool(p & MHSP_PRESENCE_KV) != (
                    layer.k_bytes is not None and layer.v_bytes is not None
                ):
                    raise MongrelKVValidationError(
                        f"MHSP layer {row.layer_id} KV presence mismatch"
                    )
                if layer.k_bytes is not None and layer.v_bytes is not None:
                    if len(layer.k_bytes) != kv_bytes or len(layer.v_bytes) != kv_bytes:
                        raise MongrelKVValidationError(
                            f"MHSP layer {row.layer_id} K/V byte length mismatch"
                        )
                    _validate_hybrid_kv_bytes_finite(
                        layer.k_bytes,
                        self.header.kv_type,
                        (n_pos, self.header.n_kv_heads, self.header.head_dim),
                    )
                    _validate_hybrid_kv_bytes_finite(
                        layer.v_bytes,
                        self.header.kv_type,
                        (n_pos, self.header.n_kv_heads, self.header.head_dim),
                    )
                if bool(p & MHSP_PRESENCE_INDEXER) != (layer.indexer is not None):
                    raise MongrelKVValidationError(
                        f"MHSP layer {row.layer_id} indexer presence mismatch"
                    )
                if layer.indexer is not None:
                    pooled_el = _checked_hybrid_byte_len(
                        (row.n_pool, self.header.idx_hd), "MHSP pooled indexer keys"
                    )
                    if (
                        layer.indexer.ring.size != ring_el
                        or layer.indexer.pooled_keys.size != pooled_el
                    ):
                        raise MongrelKVValidationError(
                            f"MHSP layer {row.layer_id} indexer size mismatch"
                        )
                if bool(p & (MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV)) != (
                    layer.gdn is not None
                ):
                    raise MongrelKVValidationError(
                        f"MHSP layer {row.layer_id} GDN presence mismatch"
                    )
                if layer.gdn is not None:
                    if bool(p & MHSP_PRESENCE_CONV) != (
                        layer.gdn.conv_state is not None
                    ):
                        raise MongrelKVValidationError(
                            f"MHSP layer {row.layer_id} conv presence mismatch"
                        )
                    has_gdn_state = (
                        layer.gdn.state is not None
                        or layer.gdn.raw_state_bytes is not None
                    )
                    if bool(p & MHSP_PRESENCE_GDN) != has_gdn_state:
                        raise MongrelKVValidationError(
                            f"MHSP layer {row.layer_id} state presence mismatch"
                        )
                    if (
                        layer.gdn.conv_state is not None
                        and layer.gdn.conv_state.size != conv_el
                    ):
                        raise MongrelKVValidationError(
                            f"MHSP layer {row.layer_id} conv length {layer.gdn.conv_state.size} != {conv_el}"
                        )
                    if (
                        layer.gdn.state is not None
                        and layer.gdn.state.size != state_el
                    ):
                        raise MongrelKVValidationError(
                            f"MHSP layer {row.layer_id} state length {layer.gdn.state.size} != {state_el}"
                        )
                    if (
                        layer.gdn.raw_state_bytes is not None
                        and len(layer.gdn.raw_state_bytes) != exp_state_bytes
                    ):
                        raise MongrelKVValidationError(
                            f"MHSP layer {row.layer_id} raw_state_bytes length "
                            f"{len(layer.gdn.raw_state_bytes)} != {exp_state_bytes}"
                        )
            if row.layer_type in (MHSP_LAYER_TYPE_QSA, MHSP_LAYER_TYPE_GDN):
                if row.layer_type == MHSP_LAYER_TYPE_QSA:
                    qsa_rows += 1
                else:
                    gdn_rows += 1
                if row.layer_id >= self.header.n_layers:
                    raise MongrelKVValidationError(
                        f"MHSP layer {row.layer_id} must be < n_layers ({self.header.n_layers})"
                    )
                if row.layer_id in seen_ids:
                    raise MongrelKVValidationError(
                        f"MHSP duplicate layer_id {row.layer_id}"
                    )
                seen_ids.add(row.layer_id)
            else:
                mtp_rows += 1
                if row.layer_id != self.header.n_layers:
                    raise MongrelKVValidationError(
                        f"MHSP MTP layer_id {row.layer_id} must equal n_layers ({self.header.n_layers})"
                    )

        if qsa_rows != self.header.n_qsa:
            raise MongrelKVValidationError(
                f"MHSP QSA row count {qsa_rows} != n_qsa {self.header.n_qsa}"
            )
        if gdn_rows != self.header.n_gdn:
            raise MongrelKVValidationError(
                f"MHSP GDN row count {gdn_rows} != n_gdn {self.header.n_gdn}"
            )
        if mtp_rows != self.header.has_mtp:
            raise MongrelKVValidationError(
                f"MHSP MTP row count {mtp_rows} != has_mtp {self.header.has_mtp}"
            )
        if self.tensors_decoded and self.ple_conv.size != self.header.ple_conv_elements():
            raise MongrelKVValidationError("MHSP PLE conv element count mismatch")
        if self.tok_hist.size != n_pos:
            raise MongrelKVValidationError(
                f"MHSP tok_hist length {self.tok_hist.size} != n_pos {n_pos}"
            )
        if np.any((self.tok_hist < 0) | (self.tok_hist >= self.header.vocab)):
            raise MongrelKVValidationError(
                f"MHSP tok_hist contains token outside [0, {self.header.vocab})"
            )
        exp_prefix_sha = hashlib.sha256(
            np.ascontiguousarray(self.tok_hist, dtype="<i4").tobytes()
        ).digest()
        if not hmac.compare_digest(self.envelope.prefix_token_sha256, exp_prefix_sha):
            raise MongrelKVValidationError(
                "MHSP envelope prefix_token_sha256 does not match SHA-256(le32(tok_hist))"
            )
        if self.tensors_decoded and self.last_h_nextn.size != self.header.nextn_elements():
            raise MongrelKVValidationError("MHSP last_h_nextn element count mismatch")


def encode_mhsp(
    page: Qwen4StatePage,
    quant: HybridRecurrentQuant = HybridRecurrentQuant.FP32,
) -> bytes:
    """Serialize a validated `Qwen4StatePage` to MHSP v1 (`FP32`) or v2 (`INT8_G32`/`BF16`)."""
    page.validate()
    family_header = page.header.encode()
    header_bytes = HYBRID_ENVELOPE_BYTES + len(family_header)

    # Pre-validate aggregate wire AND expanded FP32 budgets BEFORE allocating payload buffers.
    n_pos = page.envelope.n_pos
    kv_wire_pair = _checked_hybrid_byte_len(
        (2, page.header.kv_tensor_bytes(n_pos)), "MHSP KV wire pair"
    )
    kv_fp32_pair = _checked_hybrid_byte_len(
        (2, page.header.kv_f32_bytes(n_pos)), "MHSP KV FP32 pair"
    )
    ring_b = _checked_hybrid_byte_len(
        (page.header.indexer_ring_elements(), 4), "MHSP indexer ring bytes"
    )
    conv_b = _checked_hybrid_byte_len(
        (page.header.gdn_conv_elements(), 4), "MHSP GDN conv bytes"
    )
    state_el = page.header.gdn_state_elements()
    wire_state_b = quant.encoded_byte_len(state_el, "MHSP GDN state")
    fp32_state_b = _checked_hybrid_byte_len(
        (state_el, 4), "MHSP expanded FP32 GDN state"
    )
    ple_b = _checked_hybrid_byte_len(
        (page.header.ple_conv_elements(), 4), "MHSP PLE conv bytes"
    )
    tok_b = _checked_hybrid_byte_len((n_pos, 4), "MHSP tok_hist bytes")
    nextn_b = _checked_hybrid_byte_len(
        (page.header.nextn_elements(), 4), "MHSP last_h_nextn bytes"
    )
    row_table_b = _checked_hybrid_byte_len(
        (len(page.layers), MHSP_LAYER_ROW_BYTES), "MHSP layer rows"
    )
    wire_body = 0
    expanded_body = 0
    for layer in page.layers:
        p = layer.row.presence
        if p & MHSP_PRESENCE_KV:
            wire_body += kv_wire_pair
            expanded_body += kv_fp32_pair
        if p & MHSP_PRESENCE_INDEXER:
            pool_b = _checked_hybrid_byte_len(
                (layer.row.n_pool, page.header.idx_hd, 4), "MHSP pooled indexer bytes"
            )
            wire_body += ring_b + pool_b
            expanded_body += ring_b + pool_b
        if p & MHSP_PRESENCE_CONV:
            wire_body += conv_b
            expanded_body += conv_b
        if p & MHSP_PRESENCE_GDN:
            wire_body += wire_state_b
            expanded_body += fp32_state_b
    tail_b = ple_b + tok_b + nextn_b
    total = header_bytes + row_table_b + wire_body + tail_b
    if total > MAX_HYBRID_PAGE_BYTES:
        raise MongrelKVValidationError(
            f"MHSP page {total} bytes exceeds {MAX_HYBRID_PAGE_BYTES}"
        )
    expanded_total = header_bytes + row_table_b + expanded_body + tail_b
    if expanded_total > MAX_HYBRID_PAGE_BYTES:
        raise MongrelKVValidationError(
            f"MHSP expanded FP32 size {expanded_total} exceeds {MAX_HYBRID_PAGE_BYTES}"
        )

    payload = bytearray()
    for layer in page.layers:
        payload.extend(layer.row.encode())
    for layer in page.layers:
        if layer.k_bytes is not None and layer.v_bytes is not None:
            payload.extend(layer.k_bytes)
            payload.extend(layer.v_bytes)
    for layer in page.layers:
        if layer.indexer is not None:
            payload.extend(_pack_finite_f32(layer.indexer.ring, "MHSP indexer ring"))
            payload.extend(
                _pack_finite_f32(layer.indexer.pooled_keys, "MHSP pooled indexer keys")
            )
    for layer in page.layers:
        if layer.gdn is not None:
            if layer.gdn.conv_state is not None:
                payload.extend(
                    _pack_finite_f32(layer.gdn.conv_state, "MHSP GDN conv state")
                )
            if layer.gdn.state is not None:
                payload.extend(quantize_recurrent_state(layer.gdn.state, quant))
    payload.extend(_pack_finite_f32(page.ple_conv, "MHSP PLE conv state"))
    payload.extend(np.ascontiguousarray(page.tok_hist, dtype="<i4").tobytes())
    payload.extend(_pack_finite_f32(page.last_h_nextn, "MHSP last_h_nextn"))

    env = HybridEnvelope(
        magic=MHSP_MAGIC,
        version=quant.wire_version,
        flags=quant.wire_flags,
        header_bytes=header_bytes,
        payload_bytes=len(payload),
        n_pos=page.envelope.n_pos,
        tmax=page.envelope.tmax,
        model_fingerprint=page.envelope.model_fingerprint,
        tokenizer_fingerprint=page.envelope.tokenizer_fingerprint,
        adapter_fingerprint=page.envelope.adapter_fingerprint,
        prefix_token_sha256=page.envelope.prefix_token_sha256,
    )
    return env.encode() + family_header + bytes(payload)


def parse_mhsp(
    blob: bytes,
    *,
    decode_tensors: bool = True,
    decode_recurrent_states: bool = True,
) -> Qwen4StatePage:
    """Strictly parse an MHSP v1 or v2 page (supports zero-dequant metadata & raw-recurrent modes)."""
    data = bytes(blob)
    if len(data) < 4 or data[:4] != MHSP_MAGIC:
        raise MongrelKVValidationError(f"Expected MHSP magic, got {data[:4]!r}")
    envelope = HybridEnvelope.decode(data)
    rquant = envelope.recurrent_quant
    family_header_bytes = data[HYBRID_ENVELOPE_BYTES : envelope.header_bytes]
    payload_bytes = data[envelope.header_bytes :]
    header = Qwen4Header.decode(family_header_bytes)

    n_pos = envelope.n_pos
    kv_bytes = header.kv_tensor_bytes(n_pos)
    ring_el = header.indexer_ring_elements()
    conv_el = header.gdn_conv_elements()
    state_el = header.gdn_state_elements()
    ple_el = header.ple_conv_elements()
    nextn_el = header.nextn_elements()

    r = _BinaryReader(payload_bytes)
    expected_rows = header.n_layers + header.has_mtp
    max_rows = r.remaining // MHSP_LAYER_ROW_BYTES
    if expected_rows > max_rows:
        raise MongrelKVValidationError(
            f"MHSP declares {expected_rows} rows but only {max_rows} fit in remaining payload"
        )
    rows: List[Qwen4LayerRow] = []
    for _ in range(expected_rows):
        row = Qwen4LayerRow(*r.unpack(MHSP_LAYER_ROW_FMT, "MHSP layer row"))
        row.validate(n_pos)
        rows.append(row)

    # Pre-validate exact aggregate wire size and expanded FP32 decompression-bomb ceiling.
    ple_bytes = _checked_hybrid_byte_len((ple_el, 4), "MHSP PLE conv bytes")
    tok_hist_bytes = _checked_hybrid_byte_len((n_pos, 4), "MHSP tok_hist bytes")
    nextn_bytes = _checked_hybrid_byte_len((nextn_el, 4), "MHSP last_h_nextn bytes")
    expected_body = 0
    expanded_body = 0
    pre_tok_hist_skip = 0
    for row in rows:
        if row.presence & MHSP_PRESENCE_KV:
            pair = _checked_hybrid_byte_len((2, kv_bytes), "MHSP KV pair bytes")
            pair_f32 = _checked_hybrid_byte_len(
                (2, header.kv_f32_bytes(n_pos)),
                "MHSP materialized FP32 KV pair bytes",
            )
            expected_body += pair
            expanded_body += pair_f32
            pre_tok_hist_skip += pair
        if row.presence & MHSP_PRESENCE_INDEXER:
            ring_b = _checked_hybrid_byte_len((ring_el, 4), "MHSP indexer ring bytes")
            pool_b = _checked_hybrid_byte_len(
                (row.n_pool, header.idx_hd, 4), "MHSP pooled indexer bytes"
            )
            expected_body += ring_b + pool_b
            expanded_body += ring_b + pool_b
            pre_tok_hist_skip += ring_b + pool_b
        if row.presence & MHSP_PRESENCE_CONV:
            conv_b = _checked_hybrid_byte_len((conv_el, 4), "MHSP GDN conv bytes")
            expected_body += conv_b
            expanded_body += conv_b
            pre_tok_hist_skip += conv_b
        if row.presence & MHSP_PRESENCE_GDN:
            state_b = rquant.encoded_byte_len(state_el, "MHSP GDN state bytes")
            fp32_b = _checked_hybrid_byte_len(
                (state_el, 4), "MHSP expanded FP32 GDN state bytes"
            )
            expected_body += state_b
            expanded_body += fp32_b
            pre_tok_hist_skip += state_b
    expected_body += ple_bytes + tok_hist_bytes + nextn_bytes
    if expected_body != r.remaining:
        raise MongrelKVValidationError(
            f"MHSP payload body length {r.remaining} != expected {expected_body} (including tok_hist)"
        )
    expanded_total = (
        envelope.header_bytes
        + expected_rows * MHSP_LAYER_ROW_BYTES
        + expanded_body
        + ple_bytes
        + tok_hist_bytes
        + nextn_bytes
    )
    if expanded_total > MAX_HYBRID_PAGE_BYTES:
        raise MongrelKVValidationError(
            f"MHSP expanded FP32 size {expanded_total} exceeds {MAX_HYBRID_PAGE_BYTES}"
        )

    if not decode_tensors:
        r.skip(pre_tok_hist_skip + ple_bytes, "MHSP tensor payload")
        tok_raw = r.take(tok_hist_bytes, "MHSP tok_hist")
        tok_hist = np.frombuffer(tok_raw, dtype="<i4").astype(np.int32, copy=True)
        r.skip(nextn_bytes, "MHSP last_h_nextn")
        r.expect_end("MHSP payload")
        layers = tuple(Qwen4LayerState(row=rows[i]) for i in range(expected_rows))
        page = Qwen4StatePage(
            envelope=envelope,
            header=header,
            layers=layers,
            ple_conv=np.empty((0,), dtype=np.float32),
            tok_hist=tok_hist,
            last_h_nextn=np.empty((0,), dtype=np.float32),
            tensors_decoded=False,
        )
        page.validate()
        return page

    kv_list: List[Optional[Tuple[bytes, bytes]]] = [None] * expected_rows
    for idx, row in enumerate(rows):
        if row.presence & MHSP_PRESENCE_KV:
            k_b = r.take(kv_bytes, f"MHSP layer {idx} K")
            v_b = r.take(kv_bytes, f"MHSP layer {idx} V")
            kv_list[idx] = (k_b, v_b)

    idx_list: List[Optional[Qwen4IndexerState]] = [None] * expected_rows
    for idx, row in enumerate(rows):
        if row.presence & MHSP_PRESENCE_INDEXER:
            ring = r.f32_array(ring_el, f"MHSP layer {idx} indexer ring").reshape(
                MHSP_INDEXER_RING_ENTRIES, header.idx_hd
            )
            pooled = r.f32_array(
                row.n_pool * header.idx_hd, f"MHSP layer {idx} pooled keys"
            ).reshape(row.n_pool, header.idx_hd)
            idx_list[idx] = Qwen4IndexerState(ring=ring, pooled_keys=pooled)

    gdn_list: List[Optional[Qwen4GdnState]] = [None] * expected_rows
    gdn_c = header.gdn_c()
    for idx, row in enumerate(rows):
        if row.presence & (MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV):
            conv = None
            state = None
            raw_state: Optional[bytes] = None
            if row.presence & MHSP_PRESENCE_CONV:
                conv = r.f32_array(conv_el, f"MHSP layer {idx} GDN conv").reshape(
                    header.gdn_dconv - 1, gdn_c
                )
            if row.presence & MHSP_PRESENCE_GDN:
                s_bytes = r.take(
                    rquant.encoded_byte_len(state_el, f"MHSP layer {idx} GDN state"),
                    f"MHSP layer {idx} GDN state",
                )
                if decode_recurrent_states:
                    state = dequantize_recurrent_state(
                        s_bytes, state_el, rquant, f"MHSP layer {idx} GDN state"
                    ).reshape(header.gdn_nv, header.gdn_dv, header.gdn_dk)
                else:
                    raw_state = bytes(s_bytes)
            gdn_list[idx] = Qwen4GdnState(
                conv_state=conv, state=state, raw_state_bytes=raw_state
            )

    ple_conv = r.f32_array(ple_el, "MHSP PLE conv state").reshape(
        header.ple_conv_k - 1, header.ple_ngram, header.hc, header.hidden
    )
    tok_raw = r.take(tok_hist_bytes, "MHSP tok_hist")
    tok_hist = np.frombuffer(tok_raw, dtype="<i4").astype(np.int32, copy=True)
    last_h_nextn = r.f32_array(nextn_el, "MHSP last_h_nextn").reshape(
        header.hc, header.hidden
    )
    r.expect_end("MHSP payload")

    layers = tuple(
        Qwen4LayerState(
            row=rows[i],
            k_bytes=kv_list[i][0] if kv_list[i] is not None else None,
            v_bytes=kv_list[i][1] if kv_list[i] is not None else None,
            indexer=idx_list[i],
            gdn=gdn_list[i],
        )
        for i in range(expected_rows)
    )
    page = Qwen4StatePage(
        envelope=envelope,
        header=header,
        layers=layers,
        ple_conv=ple_conv,
        tok_hist=tok_hist,
        last_h_nextn=last_h_nextn,
        tensors_decoded=True,
    )
    page.validate()
    return page


# --- Cascade 3 CHSP v1 / v2 ---


@dataclass(frozen=True)
class CascadeHeader:
    hidden: int
    n_mamba: int
    n_attn: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    rope_dim: int
    ssm_conv_kernel: int
    ssm_inner_size: int
    ssm_n_groups: int
    ssm_state_size: int
    ssm_n_heads: int
    ssm_head_dim: int
    kv_type: CascadeKvType
    last_hidden_valid: int = 1
    position_contract: bytes = b""
    layer_pattern: bytes = b""

    def conv_dim(self) -> int:
        return self.ssm_inner_size + 2 * self.ssm_n_groups * self.ssm_state_size

    def conv_elements(self) -> int:
        if self.ssm_conv_kernel == 0:
            raise MongrelKVValidationError("CHSP ssm_conv_kernel must be >= 1")
        return _checked_hybrid_byte_len(
            (self.ssm_conv_kernel - 1, self.conv_dim()), "CHSP conv elements"
        )

    def ssm_elements(self) -> int:
        return _checked_hybrid_byte_len(
            (self.ssm_n_heads, self.ssm_head_dim, self.ssm_state_size),
            "CHSP SSM elements",
        )

    def attn_tensor_bytes(self, n_pos: int) -> int:
        return _checked_hybrid_byte_len(
            (n_pos, self.n_kv_heads, self.kv_type.head_bytes(self.head_dim)),
            "CHSP attention tensor bytes",
        )

    def attn_f32_tensor_bytes(self, n_pos: int) -> int:
        return _checked_hybrid_byte_len(
            (n_pos, self.n_kv_heads, self.head_dim, 4),
            "CHSP materialized FP32 attention tensor bytes",
        )

    def validate(self) -> None:
        if self.last_hidden_valid != 1:
            raise MongrelKVValidationError(
                f"CHSP last_hidden_valid must be 1 (got {self.last_hidden_valid})"
            )
        if self.hidden <= 0 or self.head_dim <= 0 or self.n_kv_heads <= 0:
            raise MongrelKVValidationError(
                "CHSP hidden, head_dim, and n_kv_heads must be >= 1"
            )
        if self.n_mamba > 65536 or self.n_attn > 65536:
            raise MongrelKVValidationError(
                f"CHSP layer counts ({self.n_mamba}, {self.n_attn}) exceed 65536"
            )
        if (
            self.rope_dim < 0
            or self.rope_dim > self.head_dim
            or (self.rope_dim % 2) != 0
        ):
            raise MongrelKVValidationError(
                f"CHSP rope_dim ({self.rope_dim}) must be even and <= head_dim ({self.head_dim})"
            )
        if self.n_mamba > 0 and (
            self.ssm_n_heads <= 0
            or self.ssm_head_dim <= 0
            or self.ssm_state_size <= 0
        ):
            raise MongrelKVValidationError(
                "CHSP with n_mamba > 0 requires ssm_n_heads, ssm_head_dim, and ssm_state_size >= 1"
            )
        if self.ssm_inner_size != self.ssm_n_heads * self.ssm_head_dim:
            raise MongrelKVValidationError(
                f"CHSP ssm_inner_size ({self.ssm_inner_size}) != ssm_n_heads * ssm_head_dim ({self.ssm_n_heads * self.ssm_head_dim})"
            )
        if len(self.position_contract) > 0xFFFF or len(self.layer_pattern) > 0xFFFF:
            raise MongrelKVValidationError(
                "CHSP position_contract / layer_pattern exceeds u16 length"
            )
        if any(b < 0x20 or b > 0x7E for b in self.position_contract):
            raise MongrelKVValidationError(
                "CHSP position_contract must contain only printable ASCII bytes"
            )
        if self.layer_pattern:
            allowed_pat = frozenset(b"MA*E-")
            if any(b not in allowed_pat for b in self.layer_pattern):
                raise MongrelKVValidationError(
                    f"CHSP layer_pattern contains unsupported characters: {self.layer_pattern!r}"
                )
            pat_m = self.layer_pattern.count(ord("M"))
            pat_a = self.layer_pattern.count(ord("A")) + self.layer_pattern.count(
                ord("*")
            )
            if pat_m != self.n_mamba or pat_a != self.n_attn:
                raise MongrelKVValidationError(
                    f"CHSP layer_pattern counts (M={pat_m}, A/*={pat_a}) != header (n_mamba={self.n_mamba}, n_attn={self.n_attn})"
                )
        self.kv_type.head_bytes(self.head_dim)
        self.conv_elements()
        self.ssm_elements()

    def encode(self) -> bytes:
        self.validate()
        return (
            struct.pack(
                CHSP_FIXED_HEADER_FMT,
                self.hidden,
                self.n_mamba,
                self.n_attn,
                self.n_heads,
                self.n_kv_heads,
                self.head_dim,
                self.rope_dim,
                self.ssm_conv_kernel,
                self.ssm_inner_size,
                self.ssm_n_groups,
                self.ssm_state_size,
                self.ssm_n_heads,
                self.ssm_head_dim,
                int(self.kv_type),
                self.last_hidden_valid,
                len(self.position_contract),
                len(self.layer_pattern),
            )
            + self.position_contract
            + self.layer_pattern
        )

    @classmethod
    def decode(cls, data: Union[bytes, bytearray, memoryview]) -> "CascadeHeader":
        r = _BinaryReader(data)
        vals = r.unpack(CHSP_FIXED_HEADER_FMT, "CHSP fixed header")
        contract_len = vals[15]
        pattern_len = vals[16]
        position_contract = bytes(r.take(contract_len, "CHSP position_contract"))
        layer_pattern = bytes(r.take(pattern_len, "CHSP layer_pattern"))
        r.expect_end("CHSP family header")
        hdr = cls(
            hidden=vals[0],
            n_mamba=vals[1],
            n_attn=vals[2],
            n_heads=vals[3],
            n_kv_heads=vals[4],
            head_dim=vals[5],
            rope_dim=vals[6],
            ssm_conv_kernel=vals[7],
            ssm_inner_size=vals[8],
            ssm_n_groups=vals[9],
            ssm_state_size=vals[10],
            ssm_n_heads=vals[11],
            ssm_head_dim=vals[12],
            kv_type=CascadeKvType.from_u8(vals[13]),
            last_hidden_valid=vals[14],
            position_contract=position_contract,
            layer_pattern=layer_pattern,
        )
        hdr.validate()
        return hdr


@dataclass(frozen=True)
class CascadeMambaLayer:
    conv_state: np.ndarray  # [ssm_conv_kernel - 1, conv_dim] FP32
    ssm_state: Optional[np.ndarray] = None  # [ssm_n_heads, ssm_head_dim, ssm_state_size] FP32
    raw_state_bytes: Optional[bytes] = None


@dataclass(frozen=True)
class CascadeAttnLayer:
    k_bytes: bytes
    v_bytes: bytes


@dataclass(frozen=True)
class CascadeStatePage:
    """Validated CHSP v1/v2 page (supports zero-dequant metadata & raw-recurrent modes)."""

    envelope: HybridEnvelope
    header: CascadeHeader
    mamba_layers: Tuple[CascadeMambaLayer, ...]
    attn_layers: Tuple[CascadeAttnLayer, ...]
    last_hidden: np.ndarray  # [hidden] FP32 (empty if metadata-only)
    tensors_decoded: bool = True

    @property
    def magic(self) -> bytes:
        return CHSP_MAGIC

    @property
    def recurrent_quant(self) -> HybridRecurrentQuant:
        return self.envelope.recurrent_quant

    def validate(self) -> None:
        self.envelope.validate()
        if self.envelope.magic != CHSP_MAGIC:
            raise MongrelKVValidationError("CHSP envelope magic mismatch")
        self.header.validate()
        if not self.tensors_decoded:
            return
        if len(self.mamba_layers) != self.header.n_mamba:
            raise MongrelKVValidationError(
                f"CHSP mamba layer count {len(self.mamba_layers)} != n_mamba {self.header.n_mamba}"
            )
        if len(self.attn_layers) != self.header.n_attn:
            raise MongrelKVValidationError(
                f"CHSP attn layer count {len(self.attn_layers)} != n_attn {self.header.n_attn}"
            )
        conv_el = self.header.conv_elements()
        ssm_el = self.header.ssm_elements()
        exp_ssm_bytes = self.envelope.recurrent_quant.encoded_byte_len(
            ssm_el, "CHSP SSM state"
        )
        for idx, layer in enumerate(self.mamba_layers):
            if layer.conv_state.size != conv_el:
                raise MongrelKVValidationError(
                    f"CHSP mamba layer {idx} conv length {layer.conv_state.size} != {conv_el}"
                )
            if layer.ssm_state is not None:
                if layer.ssm_state.size != ssm_el:
                    raise MongrelKVValidationError(
                        f"CHSP mamba layer {idx} ssm length {layer.ssm_state.size} != {ssm_el}"
                    )
            elif layer.raw_state_bytes is not None:
                if len(layer.raw_state_bytes) != exp_ssm_bytes:
                    raise MongrelKVValidationError(
                        f"CHSP mamba layer {idx} raw_state_bytes length "
                        f"{len(layer.raw_state_bytes)} != {exp_ssm_bytes}"
                    )
            else:
                raise MongrelKVValidationError(
                    f"CHSP mamba layer {idx} missing both ssm_state and raw_state_bytes"
                )
        n_pos = self.envelope.n_pos
        tensor_bytes = self.header.attn_tensor_bytes(n_pos)
        for idx, layer in enumerate(self.attn_layers):
            if len(layer.k_bytes) != tensor_bytes or len(layer.v_bytes) != tensor_bytes:
                raise MongrelKVValidationError(
                    f"CHSP attn layer {idx} K/V length ({len(layer.k_bytes)}/{len(layer.v_bytes)}) != {tensor_bytes}"
                )
            _validate_hybrid_kv_bytes_finite(
                layer.k_bytes,
                self.header.kv_type,
                (n_pos, self.header.n_kv_heads, self.header.head_dim),
            )
            _validate_hybrid_kv_bytes_finite(
                layer.v_bytes,
                self.header.kv_type,
                (n_pos, self.header.n_kv_heads, self.header.head_dim),
            )
        if self.last_hidden.size != self.header.hidden:
            raise MongrelKVValidationError(
                f"CHSP last_hidden length {self.last_hidden.size} != hidden {self.header.hidden}"
            )


def encode_chsp(
    page: CascadeStatePage,
    quant: HybridRecurrentQuant = HybridRecurrentQuant.FP32,
) -> bytes:
    """Serialize a validated `CascadeStatePage` to CHSP v1 (`FP32`) or v2 (`INT8_G32`/`BF16`)."""
    page.validate()
    family_header = page.header.encode()
    header_bytes = HYBRID_ENVELOPE_BYTES + len(family_header)

    conv_el = page.header.conv_elements()
    ssm_el = page.header.ssm_elements()
    conv_bytes = _checked_hybrid_byte_len((conv_el, 4), "CHSP conv bytes")
    ssm_bytes = quant.encoded_byte_len(ssm_el, "CHSP SSM state bytes")
    total_mamba_bytes = _checked_hybrid_byte_len(
        (page.header.n_mamba, conv_bytes + ssm_bytes), "CHSP total mamba bytes"
    )
    total_attn_bytes = _checked_hybrid_byte_len(
        (page.header.n_attn, 2, page.header.attn_tensor_bytes(page.envelope.n_pos)),
        "CHSP total attn bytes",
    )
    last_hidden_bytes = _checked_hybrid_byte_len(
        (page.header.hidden, 4), "CHSP last_hidden bytes"
    )
    total = header_bytes + total_mamba_bytes + total_attn_bytes + last_hidden_bytes
    if total > MAX_HYBRID_PAGE_BYTES:
        raise MongrelKVValidationError(
            f"CHSP page {total} bytes exceeds {MAX_HYBRID_PAGE_BYTES}"
        )
    expanded_mamba_layer = _checked_hybrid_byte_len(
        (conv_el + ssm_el, 4), "CHSP expanded FP32 mamba layer"
    )
    expanded_attn_bytes = _checked_hybrid_byte_len(
        (
            page.header.n_attn,
            2,
            page.header.attn_f32_tensor_bytes(page.envelope.n_pos),
        ),
        "CHSP materialized FP32 attn bytes",
    )
    expanded_total = (
        header_bytes
        + _checked_hybrid_byte_len(
            (page.header.n_mamba, expanded_mamba_layer), "CHSP expanded FP32 mamba"
        )
        + expanded_attn_bytes
        + last_hidden_bytes
    )
    if expanded_total > MAX_HYBRID_PAGE_BYTES:
        raise MongrelKVValidationError(
            f"CHSP expanded FP32 size {expanded_total} exceeds {MAX_HYBRID_PAGE_BYTES}"
        )

    payload = bytearray()
    for layer in page.mamba_layers:
        payload.extend(_pack_finite_f32(layer.conv_state, "CHSP conv state"))
        payload.extend(quantize_recurrent_state(layer.ssm_state, quant))
    for layer in page.attn_layers:
        payload.extend(layer.k_bytes)
        payload.extend(layer.v_bytes)
    payload.extend(_pack_finite_f32(page.last_hidden, "CHSP last_hidden"))
    env = HybridEnvelope(
        magic=CHSP_MAGIC,
        version=quant.wire_version,
        flags=quant.wire_flags,
        header_bytes=header_bytes,
        payload_bytes=len(payload),
        n_pos=page.envelope.n_pos,
        tmax=page.envelope.tmax,
        model_fingerprint=page.envelope.model_fingerprint,
        tokenizer_fingerprint=page.envelope.tokenizer_fingerprint,
        adapter_fingerprint=page.envelope.adapter_fingerprint,
        prefix_token_sha256=page.envelope.prefix_token_sha256,
    )
    return env.encode() + family_header + bytes(payload)


def parse_chsp(
    blob: bytes,
    *,
    decode_tensors: bool = True,
    decode_recurrent_states: bool = True,
) -> CascadeStatePage:
    """Strictly parse a CHSP v1 or v2 page (supports zero-dequant metadata & raw-recurrent modes)."""
    data = bytes(blob)
    if len(data) < 4 or data[:4] != CHSP_MAGIC:
        raise MongrelKVValidationError(f"Expected CHSP magic, got {data[:4]!r}")
    envelope = HybridEnvelope.decode(data)
    rquant = envelope.recurrent_quant
    family_header_bytes = data[HYBRID_ENVELOPE_BYTES : envelope.header_bytes]
    payload_bytes = data[envelope.header_bytes :]
    header = CascadeHeader.decode(family_header_bytes)

    conv_el = header.conv_elements()
    ssm_el = header.ssm_elements()
    tensor_bytes = header.attn_tensor_bytes(envelope.n_pos)
    conv_bytes = _checked_hybrid_byte_len((conv_el, 4), "CHSP conv bytes")
    ssm_bytes = rquant.encoded_byte_len(ssm_el, "CHSP SSM state bytes")
    total_mamba_bytes = _checked_hybrid_byte_len(
        (header.n_mamba, conv_bytes + ssm_bytes), "CHSP total mamba bytes"
    )
    total_attn_bytes = _checked_hybrid_byte_len(
        (header.n_attn, 2, tensor_bytes), "CHSP total attn bytes"
    )
    last_hidden_bytes = _checked_hybrid_byte_len(
        (header.hidden, 4), "CHSP last_hidden bytes"
    )
    expected_payload = total_mamba_bytes + total_attn_bytes + last_hidden_bytes
    if expected_payload != len(payload_bytes):
        raise MongrelKVValidationError(
            f"CHSP payload length {len(payload_bytes)} does not match header geometry ({expected_payload} expected)"
        )
    expanded_mamba_layer = _checked_hybrid_byte_len(
        (conv_el + ssm_el, 4), "CHSP expanded FP32 mamba layer"
    )
    expanded_attn_bytes = _checked_hybrid_byte_len(
        (header.n_attn, 2, header.attn_f32_tensor_bytes(envelope.n_pos)),
        "CHSP materialized FP32 attn bytes",
    )
    expanded_total = (
        envelope.header_bytes
        + _checked_hybrid_byte_len(
            (header.n_mamba, expanded_mamba_layer), "CHSP expanded FP32 mamba"
        )
        + expanded_attn_bytes
        + last_hidden_bytes
    )
    if expanded_total > MAX_HYBRID_PAGE_BYTES:
        raise MongrelKVValidationError(
            f"CHSP expanded FP32 size {expanded_total} exceeds {MAX_HYBRID_PAGE_BYTES}"
        )

    if not decode_tensors:
        page = CascadeStatePage(
            envelope=envelope,
            header=header,
            mamba_layers=(),
            attn_layers=(),
            last_hidden=np.empty((0,), dtype=np.float32),
            tensors_decoded=False,
        )
        page.validate()
        return page

    r = _BinaryReader(payload_bytes)
    conv_dim = header.conv_dim()
    mamba_layers: List[CascadeMambaLayer] = []
    for idx in range(header.n_mamba):
        conv_state = r.f32_array(conv_el, f"CHSP mamba layer {idx} conv").reshape(
            header.ssm_conv_kernel - 1, conv_dim
        )
        ssm_raw = r.take(ssm_bytes, f"CHSP mamba layer {idx} ssm")
        if decode_recurrent_states:
            ssm_state: Optional[np.ndarray] = dequantize_recurrent_state(
                ssm_raw, ssm_el, rquant, f"CHSP mamba layer {idx} ssm"
            ).reshape(header.ssm_n_heads, header.ssm_head_dim, header.ssm_state_size)
            raw_state: Optional[bytes] = None
        else:
            ssm_state = None
            raw_state = bytes(ssm_raw)
        mamba_layers.append(
            CascadeMambaLayer(
                conv_state=conv_state, ssm_state=ssm_state, raw_state_bytes=raw_state
            )
        )
    attn_layers: List[CascadeAttnLayer] = []
    for idx in range(header.n_attn):
        k_b = r.take(tensor_bytes, f"CHSP attn layer {idx} K")
        v_b = r.take(tensor_bytes, f"CHSP attn layer {idx} V")
        attn_layers.append(CascadeAttnLayer(k_bytes=k_b, v_bytes=v_b))
    last_hidden = r.f32_array(header.hidden, "CHSP last_hidden")
    r.expect_end("CHSP payload")

    page = CascadeStatePage(
        envelope=envelope,
        header=header,
        mamba_layers=tuple(mamba_layers),
        attn_layers=tuple(attn_layers),
        last_hidden=last_hidden,
        tensors_decoded=True,
    )
    page.validate()
    return page


ParsedPage = Union[MongrelKVPage, Qwen4StatePage, CascadeStatePage]


def parse_mongrelkv_page(
    blob: bytes,
    *,
    strict_bolt_geometry: bool = False,
    decode_tensors: bool = True,
    decode_recurrent_states: bool = True,
    validate_numeric: bool = True,
    max_blob_bytes: Optional[int] = None,
    max_decoded_bytes: Optional[int] = None,
) -> ParsedPage:
    """Dispatch on 4-byte wire magic (`MKKV`, `MHSP`, `CHSP`); unknown magic fails closed."""
    data = bytes(blob)
    if len(data) < 4:
        raise MongrelKVValidationError(
            f"MongrelKV page truncated before 4-byte magic ({len(data)} bytes)"
        )
    magic = data[:4]
    if magic == MKKV_MAGIC:
        return parse_mkkv(
            data,
            strict_bolt_geometry=strict_bolt_geometry,
            validate_numeric=validate_numeric,
            decode_tensors=decode_tensors,
            max_blob_bytes=max_blob_bytes,
            max_decoded_bytes=max_decoded_bytes,
        )
    if magic == MHSP_MAGIC:
        return parse_mhsp(
            data,
            decode_tensors=decode_tensors,
            decode_recurrent_states=decode_recurrent_states,
        )
    if magic == CHSP_MAGIC:
        return parse_chsp(
            data,
            decode_tensors=decode_tensors,
            decode_recurrent_states=decode_recurrent_states,
        )
    raise MongrelKVValidationError(
        f"Unknown MongrelKV page magic {magic!r} (expected b'MKKV', b'MHSP', or b'CHSP')"
    )


def parse_mongrelkv_page_metadata(
    blob: bytes,
    *,
    strict_bolt_geometry: bool = False,
    validate_numeric: bool = True,
    max_blob_bytes: Optional[int] = None,
    max_decoded_bytes: Optional[int] = None,
) -> ParsedPage:
    """Zero-dequant scheduler/admission parser validating framing, ceilings, and MHSP tok_hist."""
    return parse_mongrelkv_page(
        blob,
        strict_bolt_geometry=strict_bolt_geometry,
        decode_tensors=False,
        decode_recurrent_states=False,
        validate_numeric=validate_numeric,
        max_blob_bytes=max_blob_bytes,
        max_decoded_bytes=max_decoded_bytes,
    )


# ---------------------------------------------------------------------------
# Security verification and file loader
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoadedMongrelKVPage:
    """A parsed, integrity-checked, and security-verified page with metadata."""

    page: ParsedPage
    sha256: str
    crc32: int
    nbytes: int
    manifest: Optional[Dict[str, Any]] = None
    source_path: Optional[Path] = None

    @property
    def system_prompt_sha256(self) -> Optional[str]:
        if self.manifest is None:
            return None
        val = self.manifest.get("system_prompt_sha256")
        return (
            str(val).strip().lower() if isinstance(val, str) and val.strip() else None
        )

    @property
    def captured_token_origin(self) -> int:
        if not isinstance(self.manifest, Mapping):
            return 0
        raw = self.manifest.get("captured_token_origin")
        if raw is None:
            return 0
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            raise MongrelKVSecurityError(
                f"manifest.captured_token_origin must be integer >= 0, got {raw!r}"
            )
        return raw

    @property
    def base_fingerprint(self) -> Optional[str]:
        """Authenticated V/O basis digest (`manifest.base_fingerprint.vo_basis_sha256` ONLY)."""
        if isinstance(self.manifest, Mapping):
            bf = self.manifest.get("base_fingerprint")
            if isinstance(bf, Mapping):
                vo = bf.get("vo_basis_sha256")
                if isinstance(vo, str) and vo.strip():
                    return vo.strip().lower()
        return None

    @property
    def is_oscar_rv_folded(self) -> Optional[bool]:
        if isinstance(self.manifest, Mapping):
            bf = self.manifest.get("base_fingerprint")
            if isinstance(bf, Mapping):
                val = bf.get("is_oscar_rv_folded")
                if isinstance(val, bool):
                    return val
        return None

    @property
    def model_fingerprint(self) -> Optional[str]:
        if isinstance(self.page, (Qwen4StatePage, CascadeStatePage)):
            return self.page.envelope.model_fingerprint.hex()
        if isinstance(self.manifest, Mapping):
            val = self.manifest.get("model_fingerprint")
            if isinstance(val, str) and val.strip():
                return val.strip()
        return None


def _validate_closed_manifest_keys(manifest: Mapping[str, Any]) -> None:
    if not isinstance(manifest, Mapping):
        raise MongrelKVSecurityError("Manifest must be a JSON object")
    extra = sorted(set(manifest.keys()) - _MANIFEST_ALL_ALLOWED_KEYS)
    if extra:
        raise MongrelKVSecurityError(
            f"Manifest contains unknown / unsigned top-level field(s): {extra}"
        )


def _check_int_range(val: Any, lo: int, hi: int, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < lo or val > hi:
        raise MongrelKVSecurityError(
            f"Manifest field {label} must be integer in [{lo}, {hi}], got {val!r}"
        )
    return val


def _check_i64(val: Any, label: str) -> int:
    return _check_int_range(val, -(1 << 63), (1 << 63) - 1, label)


def _check_u64(val: Any, label: str) -> int:
    return _check_int_range(val, 0, (1 << 64) - 1, label)


def _check_u32(val: Any, label: str) -> int:
    return _check_int_range(val, 0, 0xFFFFFFFF, label)


def _check_u16(val: Any, label: str) -> int:
    return _check_int_range(val, 0, 0xFFFF, label)


def _validate_closed_manifest_schema(manifest: Mapping[str, Any]) -> None:
    """Strictly validate full closed MemoryPageManifest schema (types, bounds, nested keys)."""
    _validate_closed_manifest_keys(manifest)
    missing = [name for name, _ in _MANIFEST_REQUIRED_FIELDS if name not in manifest]
    if missing:
        raise MongrelKVSecurityError(f"Manifest missing required field(s): {missing}")
    _check_i64(manifest["memory_id"], "memory_id")
    _check_i64(manifest["revision_id"], "revision_id")
    if manifest["parent_id"] is not None:
        _check_i64(manifest["parent_id"], "parent_id")
    _check_i64(manifest["lineage_id"], "lineage_id")

    ps = manifest["principal_scope"]
    if not isinstance(ps, (list, tuple)) or len(ps) != 2:
        raise MongrelKVSecurityError(
            f"Manifest field principal_scope must be [i64, i64], got {ps!r}"
        )
    _check_i64(ps[0], "principal_scope[0]")
    _check_i64(ps[1], "principal_scope[1]")

    _check_u64(manifest["policy_generation"], "policy_generation")
    _check_u64(manifest["transaction_generation"], "transaction_generation")
    _check_i64(manifest["valid_from_ts"], "valid_from_ts")
    _check_i64(manifest["valid_to_ts"], "valid_to_ts")

    for sfield in (
        "content_hash",
        "tokenizer_fingerprint",
        "embedder_fingerprint",
        "representation_kind",
        "model_fingerprint",
        "dtype",
        "quantization",
        "position_contract",
        "payload_reference",
        "checksum",
    ):
        if not isinstance(manifest[sfield], str):
            raise MongrelKVSecurityError(
                f"Manifest field {sfield} must be a string, got {manifest[sfield]!r}"
            )
    if manifest["adapter_fingerprint"] is not None and not isinstance(
        manifest["adapter_fingerprint"], str
    ):
        raise MongrelKVSecurityError(
            "Manifest field adapter_fingerprint must be string or null"
        )

    for pair_list_field in ("source_byte_ranges", "byte_token_map"):
        pl = manifest[pair_list_field]
        if not isinstance(pl, list):
            raise MongrelKVSecurityError(
                f"Manifest field {pair_list_field} must be a list of [u64, u64] pairs"
            )
        for idx, item in enumerate(pl):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise MongrelKVSecurityError(
                    f"Manifest field {pair_list_field}[{idx}] must be a 2-element pair"
                )
            _check_u64(item[0], f"{pair_list_field}[{idx}][0]")
            _check_u64(item[1], f"{pair_list_field}[{idx}][1]")

    tids = manifest["token_ids"]
    if not isinstance(tids, list):
        raise MongrelKVSecurityError("Manifest field token_ids must be a list of u32")
    for idx, tok in enumerate(tids):
        _check_u32(tok, f"token_ids[{idx}]")

    lset = manifest["layer_set"]
    if not isinstance(lset, list):
        raise MongrelKVSecurityError("Manifest field layer_set must be a list of u16")
    for idx, lid in enumerate(lset):
        _check_u16(lid, f"layer_set[{idx}]")

    shp = manifest["shape"]
    if not isinstance(shp, list):
        raise MongrelKVSecurityError("Manifest field shape must be a list of u64")
    for idx, dim in enumerate(shp):
        _check_u64(dim, f"shape[{idx}]")

    for u32_opt in ("manifest_schema", "n_pos", "tmax", "captured_token_origin"):
        if u32_opt in manifest and manifest[u32_opt] is not None:
            _check_u32(manifest[u32_opt], u32_opt)

    for str_opt in (
        "manifest_hmac_hex",
        "prefix_token_sha256",
        "separator",
        "family",
        "question_sha256",
        "system_prompt_sha256",
        "rank0_chunk_id",
    ):
        if (
            str_opt in manifest
            and manifest[str_opt] is not None
            and not isinstance(manifest[str_opt], str)
        ):
            raise MongrelKVSecurityError(
                f"Manifest field {str_opt} must be string or null"
            )

    for bool_opt in ("enable_thinking", "chunk_layout_unknown"):
        if (
            bool_opt in manifest
            and manifest[bool_opt] is not None
            and not isinstance(manifest[bool_opt], bool)
        ):
            raise MongrelKVSecurityError(
                f"Manifest field {bool_opt} must be boolean or null"
            )

    if (
        "constituent_memory_ids" in manifest
        and manifest["constituent_memory_ids"] is not None
    ):
        cmids = manifest["constituent_memory_ids"]
        if not isinstance(cmids, list):
            raise MongrelKVSecurityError(
                "Manifest field constituent_memory_ids must be a list of i64"
            )
        for idx, cid in enumerate(cmids):
            _check_i64(cid, f"constituent_memory_ids[{idx}]")

    if "ordered_revisions" in manifest and manifest["ordered_revisions"] is not None:
        orevs = manifest["ordered_revisions"]
        if not isinstance(orevs, list):
            raise MongrelKVSecurityError(
                "Manifest field ordered_revisions must be a list"
            )
        for idx, item in enumerate(orevs):
            if not isinstance(item, Mapping):
                raise MongrelKVSecurityError(
                    f"ordered_revisions[{idx}] must be a JSON object"
                )
            extra_r = sorted(set(item.keys()) - _ORDERED_REVISION_ALLOWED_KEYS)
            if extra_r:
                raise MongrelKVSecurityError(
                    f"ordered_revisions[{idx}] has unknown key(s): {extra_r}"
                )
            missing_r = [k for k in _ORDERED_REVISION_KEYS if k not in item]
            if missing_r:
                raise MongrelKVSecurityError(
                    f"ordered_revisions[{idx}] missing required key(s): {missing_r}"
                )
            for rf in (
                "memory_id",
                "revision_id",
                "lineage_id",
                "valid_from_ts",
                "valid_to_ts",
                "repo_id",
            ):
                _check_i64(item[rf], f"ordered_revisions[{idx}].{rf}")
            if not isinstance(item["content_hash"], str):
                raise MongrelKVSecurityError(
                    f"ordered_revisions[{idx}].content_hash must be a string"
                )

    if "chunk_spans" in manifest and manifest["chunk_spans"] is not None:
        cspans = manifest["chunk_spans"]
        if not isinstance(cspans, list):
            raise MongrelKVSecurityError("Manifest field chunk_spans must be a list")
        for idx, item in enumerate(cspans):
            if not isinstance(item, Mapping):
                raise MongrelKVSecurityError(
                    f"chunk_spans[{idx}] must be a JSON object"
                )
            extra_s = sorted(set(item.keys()) - _CHUNK_SPAN_ALLOWED_KEYS)
            if extra_s:
                raise MongrelKVSecurityError(
                    f"chunk_spans[{idx}] has unknown key(s): {extra_s}"
                )
            missing_s = [k for k in _CHUNK_SPAN_KEYS if k not in item]
            if missing_s:
                raise MongrelKVSecurityError(
                    f"chunk_spans[{idx}] missing required key(s): {missing_s}"
                )
            if not isinstance(item["id"], str):
                raise MongrelKVSecurityError(f"chunk_spans[{idx}].id must be a string")
            _check_u32(item["start"], f"chunk_spans[{idx}].start")
            _check_u32(item["end"], f"chunk_spans[{idx}].end")

    if "base_fingerprint" in manifest and manifest["base_fingerprint"] is not None:
        _validate_base_fingerprint_obj(
            manifest["base_fingerprint"],
            "manifest.base_fingerprint",
            require_schema=False,
        )


def canonical_manifest_signing_bytes(manifest: Mapping[str, Any]) -> bytes:
    """Serialize `MemoryPageManifest` matching Mindfall Rust `serde_json::to_vec` byte-for-byte."""
    _validate_closed_manifest_schema(manifest)
    ordered: Dict[str, Any] = {}
    for name, default in _MANIFEST_REQUIRED_FIELDS:
        val = manifest.get(name, default)
        if name == "principal_scope" and isinstance(val, tuple):
            val = list(val)
        ordered[name] = val
    for name, mode in _MANIFEST_OPTIONAL_FIELDS:
        val = manifest.get(name)
        if mode == "opt":
            if val is not None:
                ordered[name] = val
        elif mode == "bool_true":
            if val is True:
                ordered[name] = True
            elif val not in (None, False):
                raise MongrelKVSecurityError(
                    f"Manifest field {name} must be boolean, got {val!r}"
                )
        elif mode == "nonempty_list":
            if val:
                ordered[name] = list(val)
        elif mode == "ordered_revisions":
            if val:
                ordered[name] = [
                    {k: item[k] for k in _ORDERED_REVISION_KEYS} for item in val
                ]
        elif mode == "chunk_spans":
            if val:
                ordered[name] = [{k: item[k] for k in _CHUNK_SPAN_KEYS} for item in val]
        elif mode == "base_fingerprint":
            if val is not None:
                bfp: Dict[str, Any] = {}
                for k in _BASE_FINGERPRINT_KEYS:
                    if k in val and val[k] is not None:
                        bfp[k] = val[k]
                ordered[name] = bfp
    return json.dumps(ordered, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )


def sign_manifest_hmac(manifest: Mapping[str, Any], hmac_key: Union[bytes, str]) -> str:
    """Compute canonical RFC 2104 HMAC-SHA256 hex tag matching Mindfall `MemoryPageManifest::sign_hmac`."""
    key_bytes = (
        hmac_key.encode("utf-8") if isinstance(hmac_key, str) else bytes(hmac_key)
    )
    if not key_bytes:
        raise MongrelKVSecurityError("HMAC key must not be empty")
    msg = canonical_manifest_signing_bytes(manifest)
    return hmac.new(key_bytes, msg, hashlib.sha256).hexdigest()


def verify_manifest_hmac(
    manifest: Mapping[str, Any], hmac_key: Union[bytes, str]
) -> str:
    """Verify RFC 2104 HMAC-SHA256 tag on a manifest dict in constant time (fail closed)."""
    if not isinstance(manifest, Mapping):
        raise MongrelKVSecurityError("Manifest must be a JSON object")
    tag = manifest.get("manifest_hmac_hex")
    if not isinstance(tag, str) or not tag.strip():
        raise MongrelKVSecurityError(
            "Manifest missing required manifest_hmac_hex under HMAC verification policy"
        )
    got_norm = _normalize_hex_digest(tag, "manifest.manifest_hmac_hex")
    expected = sign_manifest_hmac(manifest, hmac_key)
    if not hmac.compare_digest(got_norm, expected):
        raise MongrelKVSecurityError("Manifest HMAC-SHA256 verification failed")
    return expected


_DISABLED_EFFORTS = frozenset({"none", "off"})
_DISABLED_THINKING_MODES = frozenset({"disabled", "off", "none"})
_BUDGET_KEYS = (
    "reasoning_max_tokens",
    "reasoning_budget",
    "reasoning_budget_tokens",
    "thinking_budget",
    "thinking_token_budget",
    "thinking_budget_tokens",
    "max_thinking_tokens",
    "budget_tokens",
)


def enforce_mongrel_kv_thinking_disabled(
    *,
    chat_template_kwargs: Optional[Any] = None,
    server_template_args: Optional[Any] = None,
    body: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Fail closed on ANY thinking/reasoning/effort/budget/output_config/preserve_thinking control."""
    merged: Dict[str, Any] = {}
    for label, src in (
        ("server chat_template_args", server_template_args),
        ("chat_template_kwargs", chat_template_kwargs),
    ):
        if src is None:
            continue
        if not isinstance(src, Mapping):
            raise MongrelKVCompatibilityError(f"{label} must be a JSON object")
        merged.update(src)

    def _check_mapping_controls(m: Mapping[str, Any], prefix: str) -> None:
        et = m.get("enable_thinking")
        if et is not None and et is not False:
            raise MongrelKVCompatibilityError(
                f"{prefix}enable_thinking must be false with MongrelKV pages (spec/SECURITY.md §2.3)"
            )
        pt = m.get("preserve_thinking")
        if pt is not None and pt is not False:
            raise MongrelKVCompatibilityError(
                f"{prefix}preserve_thinking must be false with MongrelKV pages"
            )
        for ek in ("reasoning_effort", "effort", "effort_name"):
            ev = m.get(ek)
            if ev is not None and (
                not isinstance(ev, str) or ev.strip().lower() not in _DISABLED_EFFORTS
            ):
                raise MongrelKVCompatibilityError(
                    f"{prefix}{ek} must be disabled with MongrelKV pages (got {ev!r})"
                )
        tm = m.get("thinking_mode")
        if tm is not None and tm is not False:
            if (
                not isinstance(tm, str)
                or tm.strip().lower() not in _DISABLED_THINKING_MODES
            ):
                raise MongrelKVCompatibilityError(
                    f"{prefix}thinking_mode must be disabled with MongrelKV pages (got {tm!r})"
                )
        for bk in _BUDGET_KEYS:
            if m.get(bk) is not None:
                raise MongrelKVCompatibilityError(
                    f"{prefix}{bk} is forbidden with MongrelKV pages"
                )
        bt = m.get("thinking")
        if bt is not None and bt is not False:
            if isinstance(bt, Mapping):
                tt = bt.get("type")
                if not isinstance(tt, str) or tt.strip().lower() != "disabled":
                    raise MongrelKVCompatibilityError(
                        f"{prefix}thinking mode is forbidden with MongrelKV pages (spec/SECURITY.md §2.3)"
                    )
                if bt.get("budget_tokens") is not None:
                    raise MongrelKVCompatibilityError(
                        f"{prefix}thinking.budget_tokens is forbidden with MongrelKV pages"
                    )
            else:
                raise MongrelKVCompatibilityError(
                    f"{prefix}thinking mode is forbidden with MongrelKV pages (spec/SECURITY.md §2.3)"
                )
        br = m.get("reasoning")
        if br is not None and br is not False:
            if isinstance(br, Mapping):
                if not br:
                    raise MongrelKVCompatibilityError(
                        f"{prefix}Empty reasoning object is forbidden with MongrelKV pages"
                    )
                if br.get("enabled") not in (None, False):
                    raise MongrelKVCompatibilityError(
                        f"{prefix}reasoning.enabled must be false with MongrelKV pages"
                    )
                reff = br.get("effort")
                if reff is not None and (
                    not isinstance(reff, str)
                    or reff.strip().lower() not in _DISABLED_EFFORTS
                ):
                    raise MongrelKVCompatibilityError(
                        f"{prefix}reasoning.effort must be disabled with MongrelKV pages (got {reff!r})"
                    )
                if (
                    br.get("max_tokens") is not None
                    or br.get("budget_tokens") is not None
                ):
                    raise MongrelKVCompatibilityError(
                        f"{prefix}reasoning token budgets are forbidden with MongrelKV pages"
                    )
            else:
                raise MongrelKVCompatibilityError(
                    f"{prefix}reasoning mode is forbidden with MongrelKV pages"
                )
        oc = m.get("output_config")
        if isinstance(oc, Mapping):
            oc_eff = oc.get("effort")
            if oc_eff is not None and (
                not isinstance(oc_eff, str)
                or oc_eff.strip().lower() not in _DISABLED_EFFORTS
            ):
                raise MongrelKVCompatibilityError(
                    f"{prefix}output_config.effort must be disabled with MongrelKV pages (got {oc_eff!r})"
                )

    _check_mapping_controls(merged, "chat_template.")
    if isinstance(body, Mapping):
        _check_mapping_controls(body, "")

    merged["enable_thinking"] = False
    return merged


def verify_page_security(
    raw_blob: bytes,
    page: ParsedPage,
    *,
    manifest: Optional[Mapping[str, Any]] = None,
    raw_sidecar_bytes: Optional[bytes] = None,
    expected_crc32: Optional[Union[int, str]] = None,
    expected_sha256: Optional[str] = None,
    precomputed_sha256: Optional[str] = None,
    precomputed_crc32: Optional[Union[int, str]] = None,
    expected_system_prompt_sha256: Optional[str] = None,
    expected_base_fingerprint: Optional[Union[str, bytes]] = None,
    expected_is_oscar_rv_folded: Optional[bool] = None,
    expected_model_fingerprint: Optional[Union[str, bytes]] = None,
    expected_tokenizer_fingerprint: Optional[Union[str, bytes]] = None,
    expected_adapter_fingerprint: Optional[Union[str, bytes]] = None,
    expected_prefix_token_sha256: Optional[Union[str, bytes]] = None,
    hmac_key: Optional[Union[bytes, str]] = None,
    require_manifest: bool = False,
    require_checksum: bool = False,
    require_system_prompt_sha256: bool = False,
    require_base_fingerprint: bool = False,
    require_complete_hybrid_contract: bool = False,
    expected_principal_scope: Optional[Tuple[int, int]] = None,
    min_policy_generation: Optional[int] = None,
    min_transaction_generation: Optional[int] = None,
    current_unix_ts: Optional[int] = None,
) -> Tuple[str, int]:
    """Enforce fail-closed CRC32, SHA-256, HMAC, closed-schema manifest, temporal, and provenance checks."""
    blob_sha256, blob_crc32 = verify_blob_digests(
        raw_blob,
        expected_sha256=expected_sha256,
        expected_crc32=expected_crc32,
        precomputed_sha256=precomputed_sha256,
        precomputed_crc32=precomputed_crc32,
    )

    need_manifest_auth = (
        require_manifest
        or hmac_key is not None
        or require_checksum
        or expected_principal_scope is not None
        or min_policy_generation is not None
        or min_transaction_generation is not None
        or current_unix_ts is not None
    )
    if need_manifest_auth and manifest is None:
        raise MongrelKVSecurityError(
            "Sidecar manifest is required by security policy but absent"
        )

    if manifest is not None:
        _validate_closed_manifest_schema(manifest)
        if hmac_key is not None:
            verify_manifest_hmac(manifest, hmac_key)
        if "enable_thinking" in manifest:
            et = manifest["enable_thinking"]
            if et is not None and et is not False:
                raise MongrelKVSecurityError(
                    f"MongrelKV manifest enable_thinking must be false or null, got {et!r}"
                )
        if expected_principal_scope is not None:
            ps = manifest.get("principal_scope")
            if (
                not isinstance(ps, (list, tuple))
                or len(ps) != 2
                or tuple(ps) != tuple(expected_principal_scope)
            ):
                raise MongrelKVSecurityError(
                    f"Manifest principal_scope {ps!r} does not match authorized scope {expected_principal_scope!r}"
                )
        if min_policy_generation is not None:
            pg = manifest.get("policy_generation", 0)
            if (
                isinstance(pg, bool)
                or not isinstance(pg, int)
                or pg < min_policy_generation
            ):
                raise MongrelKVSecurityError(
                    f"Manifest policy_generation {pg!r} < required {min_policy_generation}"
                )
        if min_transaction_generation is not None:
            tg = manifest.get("transaction_generation", 0)
            if (
                isinstance(tg, bool)
                or not isinstance(tg, int)
                or tg < min_transaction_generation
            ):
                raise MongrelKVSecurityError(
                    f"Manifest transaction_generation {tg!r} < required {min_transaction_generation}"
                )
        if current_unix_ts is not None:
            if isinstance(current_unix_ts, bool) or not isinstance(
                current_unix_ts, int
            ):
                raise MongrelKVSecurityError(
                    f"current_unix_ts must be an integer, got {current_unix_ts!r}"
                )
            vf = manifest.get("valid_from_ts", 0)
            vt = manifest.get("valid_to_ts", 0)
            if (
                isinstance(vf, bool)
                or isinstance(vt, bool)
                or not isinstance(vf, int)
                or not isinstance(vt, int)
                or current_unix_ts < vf
                or (vt > 0 and current_unix_ts > vt)
            ):
                raise MongrelKVSecurityError(
                    f"Manifest validity window [{vf}, {vt}] excludes timestamp {current_unix_ts}"
                )

        # Mandatory Page-Digest Binding whenever HMAC authentication or require_checksum is active.
        ch_raw = manifest.get("content_hash")
        chk_raw = manifest.get("checksum")
        has_ch = isinstance(ch_raw, str) and bool(ch_raw.strip())
        has_chk = isinstance(chk_raw, str) and bool(chk_raw.strip())
        if hmac_key is not None or require_checksum:
            if not has_ch or not has_chk:
                raise MongrelKVSecurityError(
                    "Authenticated / checksum-required manifest must bind non-empty content_hash and checksum"
                )
        if has_ch or has_chk:
            if raw_sidecar_bytes is None:
                if has_ch:
                    raise MongrelKVIntegrityError(
                        "MongrelKV manifest declares content_hash but sibling .raw payload is missing"
                    )
                raise MongrelKVIntegrityError(
                    "MongrelKV manifest declares combined checksum but sibling .raw payload is missing"
                )
            # Hash raw_sidecar_bytes once and clone digest state for combined checksum.
            h_raw = hashlib.sha256(raw_sidecar_bytes)
            if has_ch:
                want_raw = _normalize_hex_digest(ch_raw, "manifest.content_hash")
                if not hmac.compare_digest(h_raw.hexdigest(), want_raw):
                    raise MongrelKVIntegrityError(
                        "MongrelKV sibling .raw content_hash mismatch"
                    )
            if has_chk:
                want_chk = _normalize_hex_digest(chk_raw, "manifest.checksum")
                h_comb = h_raw.copy()
                h_comb.update(b"\x01")
                h_comb.update(raw_blob)
                if not hmac.compare_digest(h_comb.hexdigest(), want_chk):
                    raise MongrelKVIntegrityError(
                        "MongrelKV manifest combined checksum mismatch"
                    )

        if isinstance(page, MongrelKVPage):
            rep_k = manifest.get("representation_kind")
            if isinstance(rep_k, str) and rep_k and rep_k != "mongrel_kv":
                raise MongrelKVSecurityError(
                    f"MongrelKV manifest representation_kind {rep_k!r} != 'mongrel_kv'"
                )
            raw_ls = manifest.get("layer_set")
            if raw_ls is not None and raw_ls != []:
                if tuple(raw_ls) != page.layer_ids:
                    raise MongrelKVSecurityError(
                        "MongrelKV manifest layer_set does not match binary payload"
                    )
            if page.is_mixed_v2:
                exp_quants, exp_dtype = ("mixed_v2",), "mixed_v2"
            elif page.page_quant == KvQuantKind.BF16:
                exp_quants, exp_dtype = ("none", "bf16"), "bf16"
            elif page.page_quant == KvQuantKind.INT8_G32:
                exp_quants, exp_dtype = ("int8_g32",), "int8"
            else:
                exp_quants, exp_dtype = ("int4_g32",), "int4"
            mq = manifest.get("quantization")
            if isinstance(mq, str) and mq and mq not in exp_quants:
                raise MongrelKVSecurityError(
                    f"MongrelKV manifest quantization {mq!r} not in {exp_quants!r}"
                )
            md = manifest.get("dtype")
            if isinstance(md, str) and md and md != exp_dtype:
                raise MongrelKVSecurityError(
                    f"MongrelKV manifest dtype {md!r} != {exp_dtype!r}"
                )
            raw_shape = manifest.get("shape")
            if raw_shape is not None and raw_shape != []:
                exp_shape = [len(page.layers), page.n_tokens, page.n_kv_heads]
                if raw_shape != exp_shape:
                    raise MongrelKVSecurityError(
                        f"MongrelKV manifest shape {raw_shape!r} != {exp_shape!r}"
                    )
        elif isinstance(page, (Qwen4StatePage, CascadeStatePage)):
            if manifest.get("captured_token_origin") not in (None, 0):
                raise MongrelKVSecurityError(
                    f"Hybrid manifest captured_token_origin must be 0, got {manifest.get('captured_token_origin')!r}"
                )
            exp_family = "qwen4" if isinstance(page, Qwen4StatePage) else "cascade"
            exp_rep = (
                "qwen4_hybrid_state"
                if isinstance(page, Qwen4StatePage)
                else "cascade_hybrid_state"
            )
            if manifest.get("family") is not None and manifest["family"] != exp_family:
                raise MongrelKVSecurityError(
                    f"Hybrid manifest family {manifest['family']!r} != {exp_family!r}"
                )
            rep_k = manifest.get("representation_kind")
            if isinstance(rep_k, str) and rep_k and rep_k != exp_rep:
                raise MongrelKVSecurityError(
                    f"Hybrid manifest representation_kind {rep_k!r} != {exp_rep!r}"
                )
            if manifest.get("n_pos") is not None:
                if manifest["n_pos"] != page.envelope.n_pos:
                    raise MongrelKVSecurityError(
                        f"Hybrid manifest n_pos {manifest['n_pos']!r} != envelope {page.envelope.n_pos}"
                    )
            if manifest.get("tmax") is not None:
                if manifest["tmax"] != page.envelope.tmax:
                    raise MongrelKVSecurityError(
                        f"Hybrid manifest tmax {manifest['tmax']!r} != envelope {page.envelope.tmax}"
                    )
            if manifest.get("prefix_token_sha256") is not None:
                want_pt = _normalize_hex_digest(
                    manifest["prefix_token_sha256"], "manifest.prefix_token_sha256"
                )
                if not hmac.compare_digest(
                    page.envelope.prefix_token_sha256.hex(), want_pt
                ):
                    raise MongrelKVSecurityError(
                        "Hybrid manifest prefix_token_sha256 does not match envelope"
                    )

    # Mandatory manifest provenance for system_prompt_sha256.
    m_sys = (
        manifest.get("system_prompt_sha256") if isinstance(manifest, Mapping) else None
    )
    m_sys_norm = (
        _normalize_hex_digest(m_sys, "manifest.system_prompt_sha256")
        if m_sys is not None
        else None
    )
    if require_system_prompt_sha256 or expected_system_prompt_sha256 is not None:
        if m_sys_norm is None:
            raise MongrelKVSecurityError(
                "MongrelKV page missing required system_prompt_sha256 in manifest"
            )
        if expected_system_prompt_sha256 is not None:
            want_sys = _normalize_hex_digest(
                expected_system_prompt_sha256, "expected_system_prompt_sha256"
            )
            if not hmac.compare_digest(m_sys_norm, want_sys):
                raise MongrelKVSecurityError("MongrelKV system_prompt_sha256 mismatch")

    # Mandatory nested manifest.base_fingerprint provenance (never falls back to envelope or model_fingerprint).
    if (
        require_base_fingerprint
        or expected_base_fingerprint is not None
        or expected_is_oscar_rv_folded is not None
    ):
        bfp_obj = (
            manifest.get("base_fingerprint") if isinstance(manifest, Mapping) else None
        )
        if not isinstance(bfp_obj, Mapping):
            raise MongrelKVSecurityError(
                "base_fingerprint verification requires nested manifest.base_fingerprint provenance"
            )
        if require_base_fingerprint or expected_base_fingerprint is not None:
            vo_val = bfp_obj.get("vo_basis_sha256")
            if not isinstance(vo_val, str) or not vo_val.strip():
                raise MongrelKVSecurityError(
                    "manifest.base_fingerprint missing required vo_basis_sha256"
                )
            got_vo = _normalize_hex_digest(
                vo_val, "manifest.base_fingerprint.vo_basis_sha256"
            )
            if expected_base_fingerprint is not None:
                want_base = _normalize_hex_digest(
                    expected_base_fingerprint, "expected_base_fingerprint"
                )
                if not hmac.compare_digest(got_vo, want_base):
                    raise MongrelKVSecurityError(
                        "MongrelKV manifest.base_fingerprint.vo_basis_sha256 does not match expected base_fingerprint"
                    )
        if expected_is_oscar_rv_folded is not None:
            if not isinstance(expected_is_oscar_rv_folded, bool):
                raise MongrelKVSecurityError(
                    "expected_is_oscar_rv_folded must be a boolean"
                )
            if bfp_obj.get("is_oscar_rv_folded") is not expected_is_oscar_rv_folded:
                raise MongrelKVSecurityError(
                    "manifest.base_fingerprint.is_oscar_rv_folded mismatches expected fold state"
                )

    is_hybrid = isinstance(page, (Qwen4StatePage, CascadeStatePage))
    if is_hybrid:
        page.envelope.verify_fingerprints(
            expected_model=expected_model_fingerprint,
            expected_tokenizer=expected_tokenizer_fingerprint,
            expected_adapter=expected_adapter_fingerprint,
        )
        if expected_prefix_token_sha256 is not None:
            want_pre = _normalize_hex_digest(
                expected_prefix_token_sha256, "expected_prefix_token_sha256"
            )
            if not hmac.compare_digest(
                page.envelope.prefix_token_sha256.hex(), want_pre
            ):
                raise MongrelKVSecurityError(
                    "Hybrid envelope prefix_token_sha256 mismatch"
                )
    else:
        if expected_model_fingerprint is not None:
            want_m = _normalize_fingerprint_value(
                expected_model_fingerprint, "expected_model_fingerprint"
            )
            got_m = (
                manifest.get("model_fingerprint")
                if isinstance(manifest, Mapping)
                else None
            )
            if not isinstance(got_m, str) or not got_m.strip():
                raise MongrelKVSecurityError(
                    "MongrelKV page missing model_fingerprint in manifest"
                )
            if not hmac.compare_digest(
                _normalize_fingerprint_value(got_m, "manifest.model_fingerprint"),
                want_m,
            ):
                raise MongrelKVSecurityError("MongrelKV model_fingerprint mismatch")
        if expected_tokenizer_fingerprint is not None:
            want_tok = _normalize_fingerprint_value(
                expected_tokenizer_fingerprint, "expected_tokenizer_fingerprint"
            )
            got_tok = (
                manifest.get("tokenizer_fingerprint")
                if isinstance(manifest, Mapping)
                else None
            )
            if not isinstance(got_tok, str) or not got_tok.strip():
                raise MongrelKVSecurityError(
                    "MongrelKV page missing tokenizer_fingerprint in manifest"
                )
            if not hmac.compare_digest(
                _normalize_fingerprint_value(got_tok, "manifest.tokenizer_fingerprint"),
                want_tok,
            ):
                raise MongrelKVSecurityError("MongrelKV tokenizer_fingerprint mismatch")
        if expected_adapter_fingerprint is not None:
            want_adp = _normalize_fingerprint_value(
                expected_adapter_fingerprint, "expected_adapter_fingerprint"
            )
            got_adp = (
                manifest.get("adapter_fingerprint")
                if isinstance(manifest, Mapping)
                else None
            )
            if not isinstance(got_adp, str) or not got_adp.strip():
                raise MongrelKVSecurityError(
                    "MongrelKV page missing adapter_fingerprint in manifest"
                )
            if not hmac.compare_digest(
                _normalize_fingerprint_value(got_adp, "manifest.adapter_fingerprint"),
                want_adp,
            ):
                raise MongrelKVSecurityError("MongrelKV adapter_fingerprint mismatch")
        if expected_prefix_token_sha256 is not None:
            want_pre = _normalize_hex_digest(
                expected_prefix_token_sha256, "expected_prefix_token_sha256"
            )
            got_pre = (
                manifest.get("prefix_token_sha256")
                if isinstance(manifest, Mapping)
                else None
            )
            if not isinstance(got_pre, str) or not got_pre.strip():
                raise MongrelKVSecurityError(
                    "MongrelKV page missing prefix_token_sha256 in manifest"
                )
            if not hmac.compare_digest(
                _normalize_hex_digest(got_pre, "manifest.prefix_token_sha256"), want_pre
            ):
                raise MongrelKVSecurityError("MongrelKV prefix_token_sha256 mismatch")

    return blob_sha256, blob_crc32


def _discover_sidecar_manifest(
    page_path: Path,
) -> Tuple[Optional[Path], Optional[Path]]:
    candidates = [
        page_path.with_suffix(".manifest.json"),
        Path(f"{page_path}.manifest.json"),
    ]
    manifest_path = next((p for p in candidates if _path_exists_no_follow(p)), None)
    raw_path = page_path.with_suffix(".raw")
    return manifest_path, (raw_path if _path_exists_no_follow(raw_path) else None)


def load_mongrelkv_page(
    path: Union[str, Path],
    *,
    allowed_dir: Optional[Union[str, Path]] = None,
    manifest_path: Optional[Union[str, Path]] = None,
    expected_crc32: Optional[Union[int, str]] = None,
    expected_sha256: Optional[str] = None,
    expected_system_prompt_sha256: Optional[str] = None,
    expected_base_fingerprint: Optional[Union[str, bytes]] = None,
    expected_is_oscar_rv_folded: Optional[bool] = None,
    expected_model_fingerprint: Optional[Union[str, bytes]] = None,
    expected_tokenizer_fingerprint: Optional[Union[str, bytes]] = None,
    expected_adapter_fingerprint: Optional[Union[str, bytes]] = None,
    expected_prefix_token_sha256: Optional[Union[str, bytes]] = None,
    hmac_key: Optional[Union[bytes, str]] = None,
    require_manifest: bool = False,
    require_checksum: bool = False,
    require_system_prompt_sha256: bool = False,
    require_base_fingerprint: bool = False,
    require_complete_hybrid_contract: bool = False,
    expected_principal_scope: Optional[Tuple[int, int]] = None,
    min_policy_generation: Optional[int] = None,
    min_transaction_generation: Optional[int] = None,
    current_unix_ts: Optional[int] = None,
    strict_bolt_geometry: bool = False,
    decode_tensors: bool = True,
    decode_recurrent_states: bool = True,
    validate_numeric: bool = True,
    max_blob_bytes: Optional[int] = None,
    max_decoded_bytes: Optional[int] = None,
) -> LoadedMongrelKVPage:
    """Load, parse, and verify a MongrelKV (`.mkkv`, `MHSP`, or `CHSP`) page from disk.

    When `allowed_dir` is provided, opens the parent directory ONCE via component-wise
    `O_NOFOLLOW | O_DIRECTORY` and reads the page, `.manifest.json`, and `.raw` sidecars
    from that single pinned `dir_fd` (eliminating root/intermediate directory TOCTOU).
    """
    eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
    eff_max_decoded = resolve_max_decoded_bytes(max_decoded_bytes)
    manifest_obj: Optional[Dict[str, Any]] = None
    raw_sidecar_bytes: Optional[bytes] = None
    if allowed_dir is not None:
        dir_fd, leaf = _open_confined_parent_dirfd(str(path), allowed_dir)
        try:
            raw_blob = _read_confined_leaf_fd(
                dir_fd,
                leaf,
                eff_max_blob,
                optional=False,
                override_hint=_BLOB_LIMIT_OVERRIDE_HINT,
            )
            assert raw_blob is not None
            stem = (
                leaf[: leaf.rfind(".")] if "." in leaf and leaf.rfind(".") > 0 else leaf
            )
            raw_sidecar_bytes = _read_confined_leaf_fd(
                dir_fd,
                f"{stem}.raw",
                eff_max_blob,
                optional=True,
                override_hint=_BLOB_LIMIT_OVERRIDE_HINT,
            )
            if manifest_path is None:
                raw_manifest = _read_confined_leaf_fd(
                    dir_fd,
                    f"{stem}.manifest.json",
                    MAX_MANIFEST_BYTES,
                    optional=True,
                )
                if (
                    raw_manifest is None
                    and f"{leaf}.manifest.json" != f"{stem}.manifest.json"
                ):
                    raw_manifest = _read_confined_leaf_fd(
                        dir_fd,
                        f"{leaf}.manifest.json",
                        MAX_MANIFEST_BYTES,
                        optional=True,
                    )
                if raw_manifest is not None:
                    manifest_obj = _parse_strict_json_object(
                        raw_manifest, f"sidecar manifest for {leaf}"
                    )
        finally:
            os.close(dir_fd)
        if manifest_path is not None:
            m_dir_fd, m_leaf = _open_confined_parent_dirfd(
                str(manifest_path), allowed_dir
            )
            try:
                raw_manifest = _read_confined_leaf_fd(
                    m_dir_fd, m_leaf, MAX_MANIFEST_BYTES, optional=False
                )
                assert raw_manifest is not None
            finally:
                os.close(m_dir_fd)
            manifest_obj = _parse_strict_json_object(
                raw_manifest, f"sidecar manifest {manifest_path}"
            )
        resolved = Path(allowed_dir).resolve(strict=True) / Path(str(path))
    else:
        resolved = Path(path)
        try:
            st = os.lstat(resolved)
        except OSError as exc:
            raise MongrelKVValidationError(f"MongrelKV page not found: {path}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise MongrelKVSecurityError(f"Refusing to open symlinked file: {path}")
        raw_blob = _read_bounded_regular_file(
            resolved, eff_max_blob, override_hint=_BLOB_LIMIT_OVERRIDE_HINT
        )
        mpath: Optional[Path] = (
            Path(manifest_path) if manifest_path is not None else None
        )
        rpath: Optional[Path] = None
        if mpath is None:
            mpath, rpath = _discover_sidecar_manifest(resolved)
        else:
            rpath = resolved.with_suffix(".raw")
            if not _path_exists_no_follow(rpath):
                rpath = None
        if mpath is not None:
            try:
                mst = os.lstat(mpath)
            except OSError as exc:
                raise MongrelKVSecurityError(
                    f"Sidecar manifest not found: {mpath}"
                ) from exc
            if stat.S_ISLNK(mst.st_mode):
                raise MongrelKVSecurityError(
                    f"Refusing to open symlinked sidecar manifest: {mpath}"
                )
            raw_manifest = _read_bounded_regular_file(mpath, MAX_MANIFEST_BYTES)
            manifest_obj = _parse_strict_json_object(
                raw_manifest, f"sidecar manifest {mpath}"
            )
        if rpath is not None:
            try:
                rst = os.lstat(rpath)
            except OSError as exc:
                raise MongrelKVSecurityError(
                    f"Sidecar .raw file not found: {rpath}"
                ) from exc
            if stat.S_ISLNK(rst.st_mode):
                raise MongrelKVSecurityError(
                    f"Refusing to open symlinked sidecar .raw file: {rpath}"
                )
            raw_sidecar_bytes = _read_bounded_regular_file(
                rpath, eff_max_blob, override_hint=_BLOB_LIMIT_OVERRIDE_HINT
            )

    page = parse_mongrelkv_page(
        raw_blob,
        strict_bolt_geometry=strict_bolt_geometry,
        decode_tensors=decode_tensors,
        decode_recurrent_states=decode_recurrent_states,
        validate_numeric=validate_numeric,
        max_blob_bytes=eff_max_blob,
        max_decoded_bytes=eff_max_decoded,
    )
    blob_sha256, blob_crc32 = verify_page_security(
        raw_blob,
        page,
        manifest=manifest_obj,
        raw_sidecar_bytes=raw_sidecar_bytes,
        expected_crc32=expected_crc32,
        expected_sha256=expected_sha256,
        expected_system_prompt_sha256=expected_system_prompt_sha256,
        expected_base_fingerprint=expected_base_fingerprint,
        expected_is_oscar_rv_folded=expected_is_oscar_rv_folded,
        expected_model_fingerprint=expected_model_fingerprint,
        expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
        expected_adapter_fingerprint=expected_adapter_fingerprint,
        expected_prefix_token_sha256=expected_prefix_token_sha256,
        hmac_key=hmac_key,
        require_manifest=require_manifest,
        require_checksum=require_checksum,
        require_system_prompt_sha256=require_system_prompt_sha256,
        require_base_fingerprint=require_base_fingerprint,
        require_complete_hybrid_contract=require_complete_hybrid_contract,
        expected_principal_scope=expected_principal_scope,
        min_policy_generation=min_policy_generation,
        min_transaction_generation=min_transaction_generation,
        current_unix_ts=current_unix_ts,
    )
    return LoadedMongrelKVPage(
        page=page,
        sha256=blob_sha256,
        crc32=blob_crc32,
        nbytes=len(raw_blob),
        manifest=manifest_obj,
        source_path=resolved,
    )


# ---------------------------------------------------------------------------
# RoPE position rebasing (exact FP64 -> FP32 parity with Mindfall & MLX)
# ---------------------------------------------------------------------------


def rebase_partial_rope_keys(
    keys: np.ndarray,
    *,
    delta_pos: int,
    rope_dim: int,
    rope_base: float = 1_000_000.0,
    rope_type: str = "proportional",
    factor: float = 1.0,
    freq_scale: Optional[float] = None,
    has_k_norm_after_rope: bool = False,
    ext_factor: float = 0.0,
) -> np.ndarray:
    """Apply exact FP64 RoPE position delta rotation to keys of shape `[..., head_dim]`.

    Supports Gemma4 proportional split-half RoPE (`rope_type='proportional'`, pairing
    `(j, j + head_dim // 2)` for `j in 0..(rope_dim // 2)` with full `head_dim`
    denominator), standard NEOX (`rope_type='neox'`, pairing `(j, j + rope_dim // 2)`
    with `rope_dim` denominator), and interleaved (`rope_type='traditional'`).
    """
    if isinstance(delta_pos, bool) or not isinstance(delta_pos, int):
        raise MongrelKVValidationError(
            f"RoPE rebase delta_pos must be an integer, got {delta_pos!r}"
        )
    if abs(delta_pos) > (1 << 53) - 1:
        raise MongrelKVValidationError(
            f"RoPE rebase |delta_pos| ({abs(delta_pos)}) exceeds 2^53 - 1 FP64 exactness bound"
        )
    arr = np.ascontiguousarray(keys, dtype=np.float32)
    if arr.ndim < 1:
        raise MongrelKVValidationError(
            "RoPE rebase keys must have at least 1 dimension"
        )
    if not np.all(np.isfinite(arr)):
        raise MongrelKVValidationError(
            "RoPE rebase input keys contain non-finite value"
        )
    if delta_pos != 0 and has_k_norm_after_rope:
        raise MongrelKVCompatibilityError(
            "Non-zero RoPE delta is unsupported for models applying K-norm after RoPE"
        )
    if delta_pos != 0 and (not math.isfinite(ext_factor) or ext_factor != 0.0):
        raise MongrelKVCompatibilityError(
            f"Non-zero RoPE delta is unsupported for YaRN ext_factor={ext_factor!r}"
        )
    head_dim = int(arr.shape[-1])
    if head_dim <= 0 or head_dim % 2 != 0 or head_dim > MAX_HEAD_DIM:
        raise MongrelKVValidationError(f"Invalid head_dim {head_dim} for RoPE rebase")
    if rope_dim < 0 or rope_dim % 2 != 0 or rope_dim > head_dim:
        raise MongrelKVValidationError(
            f"Invalid rope_dim {rope_dim} for head_dim {head_dim}"
        )
    if not math.isfinite(rope_base) or rope_base <= 1.0:
        raise MongrelKVValidationError(f"Invalid rope_base {rope_base}")
    if freq_scale is not None:
        if not math.isfinite(freq_scale) or freq_scale <= 0.0:
            raise MongrelKVValidationError(f"Invalid RoPE freq_scale {freq_scale}")
        eff_scale = float(freq_scale)
    else:
        if not math.isfinite(factor) or factor <= 0.0:
            raise MongrelKVValidationError(f"Invalid RoPE scaling factor {factor}")
        eff_scale = 1.0 / float(factor)
    norm_rope_type = {
        "proportional": "proportional",
        "gemma4_proportional": "proportional",
        "neox": "neox",
        "traditional": "traditional",
        "norm": "traditional",
        "interleaved": "traditional",
        "none": "none",
        "nope": "none",
    }.get(str(rope_type).strip().lower())
    if norm_rope_type is None:
        raise MongrelKVCompatibilityError(
            f"Unsupported rope_type {rope_type!r} for RoPE rebasing"
        )
    if norm_rope_type == "none":
        return arr.copy()
    if delta_pos == 0 or rope_dim == 0 or arr.size == 0:
        return arr.copy()

    pairs = rope_dim // 2
    j = np.arange(pairs, dtype=np.float64)
    denom = float(head_dim if norm_rope_type == "proportional" else rope_dim)
    theta = float(delta_pos) * (float(rope_base) ** (-2.0 * j / denom)) * eff_scale
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    out = arr.copy()
    if norm_rope_type == "proportional":
        half = head_dim // 2
        x0 = out[..., :pairs].astype(np.float64)
        x1 = out[..., half : half + pairs].astype(np.float64)
        y0 = (x0 * cos_t - x1 * sin_t).astype(np.float32)
        y1 = (x0 * sin_t + x1 * cos_t).astype(np.float32)
        out[..., :pairs] = y0
        out[..., half : half + pairs] = y1
    elif norm_rope_type == "neox":
        x0 = out[..., :pairs].astype(np.float64)
        x1 = out[..., pairs:rope_dim].astype(np.float64)
        y0 = (x0 * cos_t - x1 * sin_t).astype(np.float32)
        y1 = (x0 * sin_t + x1 * cos_t).astype(np.float32)
        out[..., :pairs] = y0
        out[..., pairs:rope_dim] = y1
    else:
        x0 = out[..., 0:rope_dim:2].astype(np.float64)
        x1 = out[..., 1:rope_dim:2].astype(np.float64)
        y0 = (x0 * cos_t - x1 * sin_t).astype(np.float32)
        y1 = (x0 * sin_t + x1 * cos_t).astype(np.float32)
        out[..., 0:rope_dim:2] = y0
        out[..., 1:rope_dim:2] = y1

    if not np.all(np.isfinite(out)):
        raise MongrelKVValidationError("RoPE rebase produced non-finite keys")
    return out


# ---------------------------------------------------------------------------
# Native mlx_lm cache hydration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MongrelKVHydrationResult:
    """Summary returned after hydrating a MongrelKV / MHSP / CHSP page into mlx_lm caches."""

    format: str
    n_tokens: int
    pos_offset: int
    populated_layers: Tuple[int, ...]
    untouched_swa_layers: Tuple[int, ...] = ()
    recurrent_layers: Tuple[int, ...] = ()
    mtp_kv_present: bool = False
    last_hidden: Optional[mx.array] = None
    last_h_nextn: Optional[mx.array] = None
    extra_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MongrelKVCapabilities:
    """Dynamic MongrelKV + Hybrid capability summary for a loaded MLX model."""

    arch_family: str
    model_type: str
    supports_mkkv: bool
    supports_mhsp: bool
    supports_chsp: bool
    supports_inject: bool
    supports_extract: bool
    is_looped: bool
    concrete_layers: int
    global_layers: Tuple[int, ...] = ()
    swa_layers: Tuple[int, ...] = ()
    gdn_layers: Tuple[int, ...] = ()
    mamba2_layers: Tuple[int, ...] = ()
    ple_layer_index: Optional[int] = None
    supported_mkkv_scopes: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arch_family": self.arch_family,
            "model_type": self.model_type,
            "supports_mkkv": self.supports_mkkv,
            "supports_mhsp": self.supports_mhsp,
            "supports_chsp": self.supports_chsp,
            "supports_inject": self.supports_inject,
            "supports_extract": self.supports_extract,
            "is_looped": self.is_looped,
            "concrete_layers": self.concrete_layers,
            "global_layers": list(self.global_layers),
            "swa_layers": list(self.swa_layers),
            "gdn_layers": list(self.gdn_layers),
            "mamba2_layers": list(self.mamba2_layers),
            "ple_layer_index": self.ple_layer_index,
            "supported_mkkv_scopes": list(self.supported_mkkv_scopes),
        }


def _is_looped_model(model: Optional[Any]) -> bool:
    if model is None:
        return False
    candidates = [model]
    args = getattr(model, "args", None)
    if args is not None:
        candidates.append(args)
        for sub in ("text", "text_config"):
            nested = getattr(args, sub, None)
            if nested is not None:
                candidates.append(nested)
    for obj in candidates:
        for attr in ("is_looped", "looped"):
            if getattr(obj, attr, False) is True:
                return True
        for attr in (
            "loop_count",
            "num_loops",
            "recurrent_depth",
            "num_recurrent_steps",
        ):
            val = getattr(obj, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val > 1:
                return True
        loop_obj = getattr(obj, "loop", None)
        if loop_obj is not None and getattr(loop_obj, "active", False) is True:
            return True
    return False


def _resolve_model_layers(model: Any) -> Optional[Sequence[Any]]:
    layers = getattr(model, "layers", None)
    if layers is not None:
        return layers
    for attr in ("model", "backbone"):
        sub = getattr(model, attr, None)
        if sub is not None and getattr(sub, "layers", None) is not None:
            return sub.layers
    return None


def _concrete_layer_count(model: Any, model_layers: Sequence[Any]) -> int:
    total = len(model_layers)
    args = getattr(model, "args", None)
    text_args = (
        getattr(args, "text", None) or getattr(args, "text_config", None) or args
    )
    shared = (
        getattr(text_args, "num_kv_shared_layers", 0) if text_args is not None else 0
    )
    if isinstance(shared, int) and 0 < shared < total:
        return total - shared
    return total


def _classify_model_layer(ml: Any) -> str:
    bt = getattr(ml, "block_type", None)
    if isinstance(bt, str):
        bt = bt.lower()
    if bt == "m":
        return "mamba2"
    if bt in ("*", "a"):
        return "full_attention"
    if bt in ("e", "-"):
        return "other"
    ltype = getattr(ml, "layer_type", None)
    if ltype == "linear_attention" or getattr(ml, "linear_attn", None) is not None:
        return "gdn"
    if getattr(ml, "mamba", None) is not None:
        return "mamba2"
    if ltype == "sliding_attention":
        return "sliding_attention"
    if ltype == "full_attention":
        return "full_attention"
    attn = getattr(ml, "self_attn", None) or getattr(ml, "mixer", None)
    if attn is None:
        return "other"
    if not hasattr(attn, "n_kv_heads") and not hasattr(attn, "num_key_value_heads"):
        return "mamba2"
    if getattr(attn, "is_sliding", False):
        return "sliding_attention"
    return "full_attention"


def describe_mongrelkv_capabilities(model: Optional[Any]) -> MongrelKVCapabilities:
    """Dynamically inspect a loaded MLX model's MongrelKV + Hybrid capabilities (zero MLX ops)."""
    model_type = str(
        getattr(model, "model_type", "")
        or getattr(getattr(model, "args", None), "model_type", "")
        or ""
    )
    layers = _resolve_model_layers(model) if model is not None else None
    if not layers:
        return MongrelKVCapabilities(
            arch_family="unsupported",
            model_type=model_type,
            supports_mkkv=False,
            supports_mhsp=False,
            supports_chsp=False,
            supports_inject=False,
            supports_extract=False,
            is_looped=False,
            concrete_layers=0,
        )
    looped = _is_looped_model(model)
    concrete = _concrete_layer_count(model, layers)
    global_ids: List[int] = []
    swa_ids: List[int] = []
    gdn_ids: List[int] = []
    mamba_ids: List[int] = []
    ple_idx: Optional[int] = None
    for i in range(concrete):
        ml = layers[i]
        kind = _classify_model_layer(ml)
        if kind == "full_attention":
            global_ids.append(i)
        elif kind == "sliding_attention":
            swa_ids.append(i)
        elif kind == "gdn":
            gdn_ids.append(i)
        elif kind == "mamba2":
            mamba_ids.append(i)
        if getattr(ml, "ple", None) is not None and ple_idx is None:
            ple_idx = i

    g_tuple = tuple(global_ids)
    s_tuple = tuple(swa_ids)
    all_attn = tuple(sorted(global_ids + swa_ids))
    matched_scopes: List[str] = []
    if not looped and not gdn_ids and not mamba_ids and global_ids:
        for scope_name, scope_layers in SCOPE_LAYERS.items():
            if tuple(scope_layers) == g_tuple:
                matched_scopes.append(scope_name)
        for scope_name, scope_layers in SCOPE_LAYERS.items():
            st = tuple(scope_layers)
            if all_attn and st == all_attn and scope_name not in matched_scopes:
                matched_scopes.append(scope_name)
        if 1 <= len(global_ids) <= MAX_GENERIC_GLOBAL_LAYERS:
            matched_scopes.append(GENERIC_GLOBAL_SCOPE)

    if looped:
        arch = "looped_unsupported"
    elif gdn_ids and not mamba_ids and not swa_ids:
        arch = "qwen4_hybrid"
    elif mamba_ids and not gdn_ids and not swa_ids:
        arch = "nemotron_h_cascade"
    elif swa_ids and global_ids and not gdn_ids and not mamba_ids:
        arch = "gemma4"
    elif global_ids and not swa_ids and not gdn_ids and not mamba_ids:
        arch = "standard_transformer"
    else:
        arch = "unsupported"

    supports_mkkv = bool(not looped and matched_scopes)
    supports_mhsp = bool(not looped and arch == "qwen4_hybrid")
    supports_chsp = bool(not looped and arch == "nemotron_h_cascade")
    any_sup = supports_mkkv or supports_mhsp or supports_chsp
    return MongrelKVCapabilities(
        arch_family=arch,
        model_type=model_type,
        supports_mkkv=supports_mkkv,
        supports_mhsp=supports_mhsp,
        supports_chsp=supports_chsp,
        supports_inject=any_sup,
        supports_extract=any_sup,
        is_looped=looped,
        concrete_layers=concrete,
        global_layers=g_tuple,
        swa_layers=s_tuple,
        gdn_layers=tuple(gdn_ids),
        mamba2_layers=tuple(mamba_ids),
        ple_layer_index=ple_idx,
        supported_mkkv_scopes=tuple(matched_scopes),
    )


def _infer_layer_rope_params(
    model: Any, layer_idx: int, head_dim: int
) -> Tuple[int, float, str, float]:
    """Extract `(rope_dim, rope_base, rope_type, factor)` for a model attention layer (fail closed)."""
    layers = _resolve_model_layers(model)
    if layers is None or layer_idx >= len(layers):
        raise MongrelKVCompatibilityError(
            f"Cannot resolve RoPE parameters for layer {layer_idx}"
        )
    layer = layers[layer_idx]
    attn = getattr(layer, "self_attn", None) or getattr(layer, "mixer", None)
    if attn is None:
        raise MongrelKVCompatibilityError(
            f"Layer {layer_idx} has no attention module for RoPE rebasing"
        )
    cfg = getattr(attn, "config", None) or getattr(model, "args", None)
    model_type = str(
        getattr(model, "model_type", "") or getattr(cfg, "model_type", "") or ""
    ).lower()
    if model_type in ("nemotron_h", "nemotron_h_puzzle", "nemotron_h_omni"):
        return 0, 10000.0, "none", 1.0
    if (
        getattr(attn, "k_norm_after_rope", False)
        or getattr(attn, "has_k_norm_after_rope", False)
        or (cfg is not None and getattr(cfg, "has_k_norm_after_rope", False))
    ):
        raise MongrelKVCompatibilityError(
            f"Layer {layer_idx} applies K-norm after RoPE; non-zero RoPE delta is unsupported"
        )
    rope = getattr(attn, "rope", None)
    if rope is None:
        return 0, 10000.0, "none", 1.0

    # Check both nested and flat `rope_parameters` / `rope_scaling`.
    is_sliding = getattr(attn, "is_sliding", False)
    key = "sliding_attention" if is_sliding else "full_attention"
    rp: Optional[Dict[str, Any]] = None
    if cfg is not None:
        for attr_name in ("rope_parameters", "rope_scaling"):
            raw_rp = getattr(cfg, attr_name, None)
            if not isinstance(raw_rp, dict):
                continue
            nested = raw_rp.get(key)
            if isinstance(nested, dict):
                rp = nested
                break
            if "full_attention" not in raw_rp and "sliding_attention" not in raw_rp:
                rp = raw_rp
                break
    if isinstance(rp, dict):
        rtype = str(rp.get("type") or rp.get("rope_type", "default")).lower()
        if (
            float(rp.get("ext_factor", 0.0)) != 0.0
            or float(rp.get("mscale", 1.0)) != 1.0
            or float(rp.get("mscale_all_dim", 1.0)) != 1.0
            or rp.get("beta_fast") is not None
            or rp.get("beta_slow") is not None
        ):
            raise MongrelKVCompatibilityError(
                f"Non-zero pos_offset is unsupported for YaRN/mscale RoPE on layer {layer_idx}"
            )
        base = float(rp.get("rope_theta", getattr(cfg, "rope_theta", 10000.0)))
        prf = float(
            rp.get("partial_rotary_factor", getattr(cfg, "partial_rotary_factor", 1.0))
        )
        factor = float(rp.get("factor", 1.0))
        if not math.isfinite(factor) or factor <= 0.0:
            raise MongrelKVCompatibilityError(
                f"Invalid non-positive RoPE factor {factor!r} on layer {layer_idx}"
            )
        if rtype == "proportional":
            return int(round(head_dim * prf)), base, "proportional", factor
        if rtype in ("default", "linear"):
            if rtype == "default" and factor != 1.0:
                raise MongrelKVCompatibilityError(
                    f"Unsupported RoPE factor {factor!r} for rope_type='default' on layer {layer_idx}"
                )
            traditional = bool(getattr(cfg, "rope_traditional", False))
            return (
                int(round(head_dim * prf)),
                base,
                "traditional" if traditional else "neox",
                factor if rtype == "linear" else 1.0,
            )
        raise MongrelKVCompatibilityError(
            f"Non-zero pos_offset is unsupported for RoPE type {rtype!r}"
        )

    rope_cls = type(rope).__name__
    if rope_cls == "ProportionalRoPE":
        freqs = np.asarray(rope._freqs)
        finite_count = int(np.sum(np.isfinite(freqs)))
        if finite_count == 0:
            return 0, 10000.0, "proportional", 1.0
        # freqs[j] = factor * base^(2j / dims)
        factor = float(freqs[0])
        if finite_count > 1:
            ratio = float(freqs[1]) / factor
            base = ratio ** (float(rope.dims) / 2.0)
        else:
            base = 1_000_000.0
        return finite_count * 2, base, "proportional", factor
    if rope_cls == "RoPE":
        traditional = bool(getattr(rope, "traditional", False))
        base = float(getattr(rope, "base", 10000.0))
        scale = float(getattr(rope, "scale", 1.0))
        return (
            int(rope.dims),
            base,
            "traditional" if traditional else "neox",
            1.0 / scale if scale > 0 else 1.0,
        )
    raise MongrelKVCompatibilityError(
        f"Non-zero pos_offset is unsupported for RoPE class {rope_cls!r}"
    )


def _cast_mx_lazy(arr_f32: np.ndarray, dtype: mx.Dtype) -> mx.array:
    mx_arr = mx.array(arr_f32, dtype=mx.float32)
    if dtype != mx.float32:
        mx_arr = mx_arr.astype(dtype)
    return mx_arr


# ---------------------------------------------------------------------------
# Compiled shapeless MLX dequantization kernels & startup warmup (I6/I7/Issue 11)
# ---------------------------------------------------------------------------


def _mx_dequant_int8_g32_impl(
    q: mx.array, s_u16: mx.array, s_f16: mx.array
) -> Tuple[mx.array, mx.array]:
    m_sign = mx.array(0x8000, dtype=mx.uint16)
    m_exp = mx.array(0x7C00, dtype=mx.uint16)
    zero_u16 = mx.array(0, dtype=mx.uint16)
    zero_i8 = mx.array(0, dtype=mx.int8)
    min_i8 = mx.array(-128, dtype=mx.int8)
    bad_scale = mx.any(((s_u16 & m_sign) != zero_u16) | ((s_u16 & m_exp) == m_exp))
    bad_q = mx.any(q == min_i8)
    bad_z = mx.any((s_u16 == zero_u16) & (q != zero_i8))
    ok = ~(bad_scale | bad_q | bad_z)
    out = q.astype(mx.float32) * s_f16.astype(mx.float32)
    return out, ok


def _mx_dequant_int4_g32_impl(
    packed: mx.array, s_u16: mx.array, s_f16: mx.array
) -> Tuple[mx.array, mx.array]:
    m_sign = mx.array(0x8000, dtype=mx.uint16)
    m_exp = mx.array(0x7C00, dtype=mx.uint16)
    zero_u16 = mx.array(0, dtype=mx.uint16)
    zero_u8 = mx.array(0, dtype=mx.uint8)
    m_lo = mx.array(0x0F, dtype=mx.uint8)
    s_hi = mx.array(4, dtype=mx.uint8)
    eight_i8 = mx.array(8, dtype=mx.int8)
    sixteen_i8 = mx.array(16, dtype=mx.int8)
    bad_scale = mx.any(((s_u16 & m_sign) != zero_u16) | ((s_u16 & m_exp) == m_exp))
    bad_z = mx.any((s_u16 == zero_u16) & (packed != zero_u8))
    lo = (packed & m_lo).astype(mx.int8)
    hi = ((packed >> s_hi) & m_lo).astype(mx.int8)
    lo = mx.where(lo >= eight_i8, lo - sixteen_i8, lo)
    hi = mx.where(hi >= eight_i8, hi - sixteen_i8, hi)
    q = mx.stack([lo, hi], axis=-1).reshape(-1, 32)
    out = q.astype(mx.float32) * s_f16.astype(mx.float32)
    return out, ~(bad_scale | bad_z)


def _mx_dequant_q8_0_impl(
    q: mx.array, s_u16: mx.array, s_f16: mx.array
) -> Tuple[mx.array, mx.array]:
    m_exp = mx.array(0x7C00, dtype=mx.uint16)
    bad_scale = mx.any((s_u16 & m_exp) == m_exp)
    out = q.astype(mx.float32) * s_f16.astype(mx.float32)
    return out, ~bad_scale


def _mx_dequant_bf16_impl(
    u16: mx.array, bf16: mx.array
) -> Tuple[mx.array, mx.array]:
    m_exp = mx.array(0x7F80, dtype=mx.uint16)
    bad = mx.any((u16 & m_exp) == m_exp)
    return bf16.astype(mx.float32), ~bad


_mx_dequant_int8_g32 = mx.compile(_mx_dequant_int8_g32_impl, shapeless=True)
_mx_dequant_int4_g32 = mx.compile(_mx_dequant_int4_g32_impl, shapeless=True)
_mx_dequant_q8_0 = mx.compile(_mx_dequant_q8_0_impl, shapeless=True)
_mx_dequant_bf16 = mx.compile(_mx_dequant_bf16_impl, shapeless=True)

_WARMUP_LOCK = threading.Lock()
_WARMED_DTYPES: set = set()


def warmup_mongrelkv_mlx(
    *,
    dtypes: Optional[Sequence[mx.Dtype]] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Warm up compiled MLX dequantization kernels on tiny synthetic shapes at startup (Issue 11)."""
    target_dtypes = (
        tuple(dtypes)
        if dtypes is not None
        else (mx.bfloat16, mx.float16, mx.float32)
    )
    dtype_labels = [str(dt) for dt in target_dtypes]
    with _WARMUP_LOCK:
        if not force and all(lbl in _WARMED_DTYPES for lbl in dtype_labels):
            return {
                "mlx_available": True,
                "warmed": False,
                "already_warmed": True,
                "dtypes": dtype_labels,
                "kernels": [
                    "int8_g32",
                    "int4_g32",
                    "q8_0",
                    "bf16",
                    "recurrent_int8_g32_tail",
                ],
            }
        q_full = mx.zeros((1, 32), dtype=mx.int8)
        q_tail = mx.zeros((1, 5), dtype=mx.int8)
        p_full = mx.zeros((1, 16), dtype=mx.uint8)
        s_u16 = mx.full((1, 1), 0x3C00, dtype=mx.uint16)
        s_f16 = s_u16.view(mx.float16)
        bf_u16 = mx.full((1, 32), 0x3F80, dtype=mx.uint16)
        bf_arr = bf_u16.view(mx.bfloat16)
        o_i8, ok_i8 = _mx_dequant_int8_g32(q_full, s_u16, s_f16)
        o_i8t, ok_i8t = _mx_dequant_int8_g32(q_tail, s_u16, s_f16)
        o_i4, ok_i4 = _mx_dequant_int4_g32(p_full, s_u16, s_f16)
        o_q8, ok_q8 = _mx_dequant_q8_0(q_full, s_u16, s_f16)
        o_bf, ok_bf = _mx_dequant_bf16(bf_u16, bf_arr)
        evals: List[mx.array] = [
            o_i8,
            ok_i8,
            o_i8t,
            ok_i8t,
            o_i4,
            ok_i4,
            o_q8,
            ok_q8,
            o_bf,
            ok_bf,
        ]
        for dt in target_dtypes:
            if dt != mx.float32:
                evals.append(o_i8.astype(dt))
                evals.append(o_i4.astype(dt))
                evals.append(o_q8.astype(dt))
            if dt != mx.bfloat16:
                evals.append(bf_arr.astype(dt))
        mx.eval(*evals)
        _WARMED_DTYPES.update(dtype_labels)
    return {
        "mlx_available": True,
        "warmed": True,
        "already_warmed": False,
        "dtypes": dtype_labels,
        "kernels": [
            "int8_g32",
            "int4_g32",
            "q8_0",
            "bf16",
            "recurrent_int8_g32_tail",
        ],
    }


def _stage_bf16_wire_mx(
    raw_bytes: Union[bytes, memoryview],
    shape_thd: Tuple[int, int, int],
    dtype: mx.Dtype,
    *,
    token_start: int = 0,
    token_count: Optional[int] = None,
) -> Tuple[mx.array, bool]:
    n_tok, n_h, hd = shape_thd
    expected_bytes = n_tok * n_h * hd * 2
    if len(raw_bytes) != expected_bytes:
        raise MongrelKVValidationError(
            f"MKKV BF16 buffer length ({len(raw_bytes)}) != expected {expected_bytes}"
        )
    load_tok = (n_tok - token_start) if token_count is None else token_count
    u16_full = np.frombuffer(raw_bytes, dtype="<u2").reshape(shape_thd)
    u16 = u16_full[token_start : token_start + load_tok]
    if bool(np.any((u16 & np.uint16(0x7F80)) == np.uint16(0x7F80))):
        raise MongrelKVValidationError(
            f"Casting MongrelKV tensor to {dtype} produced non-finite value"
        )
    u16_bhtd = np.ascontiguousarray(u16.transpose(1, 0, 2))[None, ...]
    if dtype == mx.float16 and bool(
        np.any((u16_bhtd & np.uint16(0x7FFF)) >= np.uint16(0x4780))
    ):
        raise MongrelKVValidationError(
            f"Casting MongrelKV tensor to {dtype} produced non-finite value"
        )
    mx_arr = mx.array(u16_bhtd).view(mx.bfloat16)
    if dtype != mx.bfloat16:
        mx_arr = mx_arr.astype(dtype)
    return mx_arr, (dtype == mx.float16)


def _stage_mkkv_quant_wire_mx(
    raw_data: Union[bytes, memoryview],
    raw_scales: Union[bytes, memoryview],
    quant: KvQuantKind,
    shape_thd: Tuple[int, int, int],
    dtype: mx.Dtype,
    *,
    token_start: int = 0,
    token_count: Optional[int] = None,
    bool_checks: Optional[List[mx.array]] = None,
) -> Tuple[mx.array, bool]:
    """Dequantize MKKV BF16 / INT8_G32 / INT4_G32 wire bytes directly via MLX ops (zero CPU FP32)."""
    if quant == KvQuantKind.BF16:
        return _stage_bf16_wire_mx(
            raw_data,
            shape_thd,
            dtype,
            token_start=token_start,
            token_count=token_count,
        )
    n_tok, n_h, hd = shape_thd
    load_tok = (n_tok - token_start) if token_count is None else token_count
    row_el = n_h * hd
    g_per_row = row_el // 32
    s_start = token_start * g_per_row * 2
    s_end = (token_start + load_tok) * g_per_row * 2
    n_groups = load_tok * g_per_row
    s_u16_np = np.frombuffer(raw_scales[s_start:s_end], dtype="<u2").reshape(
        n_groups, 1
    )
    s_u16_mx = mx.array(s_u16_np)
    s_f16_mx = s_u16_mx.view(mx.float16)

    if quant == KvQuantKind.INT8_G32:
        d_start = token_start * row_el
        d_end = (token_start + load_tok) * row_el
        q_mx = mx.array(
            np.frombuffer(raw_data[d_start:d_end], dtype=np.int8).reshape(n_groups, 32)
        )
        out_f32, ok_canon = _mx_dequant_int8_g32(q_mx, s_u16_mx, s_f16_mx)
    elif quant == KvQuantKind.INT4_G32:
        d_start = (token_start * row_el) // 2
        d_end = ((token_start + load_tok) * row_el) // 2
        p_mx = mx.array(
            np.frombuffer(raw_data[d_start:d_end], dtype=np.uint8).reshape(
                n_groups, 16
            )
        )
        out_f32, ok_canon = _mx_dequant_int4_g32(p_mx, s_u16_mx, s_f16_mx)
    else:
        raise MongrelKVValidationError(f"Unsupported MKKV quant kind {quant!r}")

    if bool_checks is not None:
        bool_checks.append(ok_canon)
    out_bhtd = mx.transpose(out_f32.reshape(load_tok, n_h, hd), (1, 0, 2))[None, ...]
    if dtype != mx.float32:
        out_bhtd = out_bhtd.astype(dtype)
    return out_bhtd, True


def _stage_hybrid_kv_mx(
    raw_bytes: Union[bytes, bytearray, memoryview],
    kv_type: Union[Qwen4KvType, CascadeKvType, int],
    shape_thd: Tuple[int, int, int],
    dtype: mx.Dtype,
    *,
    bool_checks: Optional[List[mx.array]] = None,
) -> Tuple[mx.array, bool]:
    n_pos, n_h, hd = shape_thd
    if int(kv_type) == 0:
        expected_bytes = n_pos * n_h * hd * 2
        if len(raw_bytes) != expected_bytes:
            raise MongrelKVValidationError(
                f"Hybrid F16 KV buffer length ({len(raw_bytes)}) != expected {expected_bytes}"
            )
        u16 = np.frombuffer(raw_bytes, dtype="<u2").reshape(shape_thd)
        if bool(np.any((u16 & np.uint16(0x7C00)) == np.uint16(0x7C00))):
            raise MongrelKVValidationError(
                f"Casting MongrelKV tensor to {dtype} produced non-finite value"
            )
        u16_bhtd = np.ascontiguousarray(u16.transpose(1, 0, 2))[None, ...]
        mx_arr = mx.array(u16_bhtd).view(mx.float16)
        if dtype != mx.float16:
            mx_arr = mx_arr.astype(dtype)
        return mx_arr, False
    if int(kv_type) != 1:
        raise MongrelKVValidationError(f"Unsupported hybrid kv_type {kv_type}")
    if hd % 32 != 0:
        raise MongrelKVValidationError(
            f"Hybrid Q8_0 KV head_dim ({hd}) must be a multiple of 32"
        )
    n_blocks = n_pos * n_h * (hd // 32)
    exp_bytes = n_blocks * 34
    if len(raw_bytes) != exp_bytes:
        raise MongrelKVValidationError(
            f"Hybrid Q8_0 KV length {len(raw_bytes)} != expected {exp_bytes}"
        )
    buf = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blocks, 34)
    s_u16_mx = mx.array(
        np.ascontiguousarray(buf[:, :2]).view("<u2").reshape(n_blocks, 1)
    )
    s_f16_mx = s_u16_mx.view(mx.float16)
    q_mx = mx.array(np.ascontiguousarray(buf[:, 2:]).view(np.int8))
    out_f32, ok_scale = _mx_dequant_q8_0(q_mx, s_u16_mx, s_f16_mx)
    if bool_checks is not None:
        bool_checks.append(ok_scale)
    out_bhtd = mx.transpose(out_f32.reshape(n_pos, n_h, hd), (1, 0, 2))[None, ...]
    if dtype != mx.float32:
        out_bhtd = out_bhtd.astype(dtype)
    return out_bhtd, True


def _stage_recurrent_state_mx(
    raw_bytes: Union[bytes, bytearray, memoryview],
    shape: Tuple[int, ...],
    quant: HybridRecurrentQuant,
    *,
    bool_checks: Optional[List[mx.array]] = None,
) -> mx.array:
    """Dequantize MHSP/CHSP recurrent state wire bytes directly into FP32 `[1, *shape]` via MLX."""
    n_el = 1
    for dim in shape:
        n_el *= int(dim)
    exp_len = quant.encoded_byte_len(n_el, "recurrent state")
    if len(raw_bytes) != exp_len:
        raise MongrelKVValidationError(
            f"recurrent state length {len(raw_bytes)} != expected {exp_len} for {quant.label}"
        )
    if n_el == 0:
        return mx.zeros((1, *shape), dtype=mx.float32)
    if quant == HybridRecurrentQuant.FP32:
        u32_mx = mx.array(np.frombuffer(raw_bytes, dtype="<u4"))
        f32_mx = u32_mx.view(mx.float32).reshape(1, *shape)
        if bool_checks is not None:
            bool_checks.append(mx.all(mx.isfinite(f32_mx)))
        return f32_mx
    if quant == HybridRecurrentQuant.BF16:
        u16_mx = mx.array(np.frombuffer(raw_bytes, dtype="<u2"))
        bf16_mx = u16_mx.view(mx.bfloat16)
        out_f32, ok_bf = _mx_dequant_bf16(u16_mx, bf16_mx)
        if bool_checks is not None:
            bool_checks.append(ok_bf)
        return out_f32.reshape(1, *shape)
    if quant != HybridRecurrentQuant.INT8_G32:
        raise MongrelKVValidationError(f"Unsupported recurrent quant {quant!r}")

    n_full = n_el // HYBRID_RECURRENT_GROUP_SIZE
    tail = n_el % HYBRID_RECURRENT_GROUP_SIZE
    parts: List[mx.array] = []
    cursor = 0
    if n_full > 0:
        full_bytes = n_full * (2 + HYBRID_RECURRENT_GROUP_SIZE)
        buf = np.frombuffer(
            raw_bytes, dtype=np.uint8, count=full_bytes, offset=0
        ).reshape(n_full, 2 + HYBRID_RECURRENT_GROUP_SIZE)
        s_u16_mx = mx.array(
            np.ascontiguousarray(buf[:, :2]).view("<u2").reshape(n_full, 1)
        )
        s_f16_mx = s_u16_mx.view(mx.float16)
        q_mx = mx.array(np.ascontiguousarray(buf[:, 2:]).view(np.int8))
        dec_full, ok_full = _mx_dequant_int8_g32(q_mx, s_u16_mx, s_f16_mx)
        if bool_checks is not None:
            bool_checks.append(ok_full)
        parts.append(dec_full.reshape(-1))
        cursor = full_bytes
    if tail > 0:
        s_u16_t = mx.array(
            np.frombuffer(raw_bytes, dtype="<u2", count=1, offset=cursor).reshape(1, 1)
        )
        s_f16_t = s_u16_t.view(mx.float16)
        q_t = mx.array(
            np.frombuffer(
                raw_bytes, dtype=np.int8, count=tail, offset=cursor + 2
            ).reshape(1, tail)
        )
        dec_tail, ok_tail = _mx_dequant_int8_g32(q_t, s_u16_t, s_f16_t)
        if bool_checks is not None:
            bool_checks.append(ok_tail)
        parts.append(dec_tail.reshape(-1))
    flat = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
    return flat.reshape(1, *shape)


def _eval_and_verify_mx_finite(
    finiteness_flags: Sequence[mx.array],
    arrays_to_eval: Sequence[mx.array],
    dtype: mx.Dtype,
    *,
    check_arrays: Sequence[mx.array] = (),
) -> None:
    """Evaluate all staged MLX arrays and finiteness/canonical predicates in ONE sync."""
    preds: List[mx.array] = [mx.all(mx.isfinite(a)) for a in check_arrays]
    preds.extend(finiteness_flags)
    if not preds:
        if arrays_to_eval:
            mx.eval(*arrays_to_eval)
        return
    all_finite = mx.all(mx.stack(preds))
    mx.eval(all_finite, *arrays_to_eval)
    if not bool(all_finite.item()):
        raise MongrelKVValidationError(
            f"Casting MongrelKV tensor to {dtype} produced non-finite value or failed canonical validation"
        )


# ---------------------------------------------------------------------------
# Bounded LRU caches: TOCTOU-safe digest cache, opt-in immutable path cache,
# and tenant-isolated hydrated MLX array cache (I6/I7/F5)
# ---------------------------------------------------------------------------


class _BoundedLruCache:
    """Thread-safe bounded LRU cache enforcing both entry-count and byte caps."""

    def __init__(self, max_entries: int, max_bytes: int) -> None:
        if isinstance(max_entries, bool) or max_entries < 0:
            raise MongrelKVValidationError("max_entries must be an int >= 0")
        if isinstance(max_bytes, bool) or max_bytes < 0:
            raise MongrelKVValidationError("max_bytes must be an int >= 0")
        self._max_entries = int(max_entries)
        self._max_bytes = int(max_bytes)
        self._lock = threading.RLock()
        self._entries: "OrderedDict[Any, Tuple[Any, int]]" = OrderedDict()
        self._total_bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def max_entries(self) -> int:
        return self._max_entries

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    @property
    def evictions(self) -> int:
        with self._lock:
            return self._evictions

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "resident_bytes": self._total_bytes,
                "max_entries": self._max_entries,
                "max_bytes": self._max_bytes,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
            }

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def get(self, key: Any) -> Optional[Any]:
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                self._misses += 1
                return None
            self._hits += 1
            self._entries.move_to_end(key)
            return item[0]

    def put(self, key: Any, value: Any, nbytes: int) -> bool:
        size = max(0, int(nbytes))
        with self._lock:
            if (
                self._max_entries <= 0
                or self._max_bytes <= 0
                or size > self._max_bytes
            ):
                return False
            existing = self._entries.pop(key, None)
            if existing is not None:
                self._total_bytes -= existing[1]
            while self._entries and (
                len(self._entries) >= self._max_entries
                or self._total_bytes + size > self._max_bytes
            ):
                _, (_, old_sz) = self._entries.popitem(last=False)
                self._total_bytes -= old_sz
                self._evictions += 1
            self._entries[key] = (value, size)
            self._total_bytes += size
            return True

    def contains(self, key: Any) -> bool:
        with self._lock:
            return key in self._entries

    def has_matching(self, predicate: Callable[[Any], bool]) -> bool:
        with self._lock:
            return any(predicate(k) for k in self._entries.keys())

    def delete(self, key: Any) -> bool:
        with self._lock:
            existing = self._entries.pop(key, None)
            if existing is None:
                return False
            self._total_bytes -= existing[1]
            return True

    def delete_matching(self, predicate: Callable[[Any], bool]) -> int:
        with self._lock:
            keys = [k for k in self._entries.keys() if predicate(k)]
            for k in keys:
                existing = self._entries.pop(k, None)
                if existing is not None:
                    self._total_bytes -= existing[1]
            return len(keys)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._total_bytes = 0


def _estimate_mlx_arrays_bytes(arrays: Sequence[Any]) -> int:
    seen: set = set()
    total = 0
    for arr in arrays:
        if arr is None:
            continue
        oid = id(arr)
        if oid in seen:
            continue
        seen.add(oid)
        nb = getattr(arr, "nbytes", None)
        if isinstance(nb, int):
            total += nb
    return total


@dataclass(frozen=True)
class _VerifiedPageSummary:
    """Compact metadata-only verification summary (zero FP32 tensors, packed 4B/tok tok_hist)."""

    page_metadata: ParsedPage
    sha256: str
    crc32: int
    nbytes: int
    manifest: Optional[Dict[str, Any]]
    manifest_sha256: str
    raw_sha256: str
    source_path: Optional[Path]
    mhsp_tok_hist_le32: Optional[bytes]
    memory_bytes: int

    def to_loaded_page(self, page: Optional[ParsedPage] = None) -> LoadedMongrelKVPage:
        return LoadedMongrelKVPage(
            page=self.page_metadata if page is None else page,
            sha256=self.sha256,
            crc32=self.crc32,
            nbytes=self.nbytes,
            manifest=self.manifest,
            source_path=self.source_path,
        )

    def matches_prompt_tokens(self, prompt_token_ids: Sequence[int]) -> bool:
        if self.mhsp_tok_hist_le32 is None:
            return True
        return match_tok_hist_prefix_le32(self.mhsp_tok_hist_le32, prompt_token_ids)


@dataclass(frozen=True)
class _HydratedMlxPage:
    """Immutable, pre-evaluated MLX arrays cached per-tenant for zero-dequant repeated hydration."""

    format: str
    n_tokens: int
    memory_bytes: int
    mkkv_layers: Optional[Tuple[Tuple[int, mx.array, mx.array], ...]] = None
    mkkv_meta: Optional[Dict[str, Any]] = None
    mkkv_has_local_layers: bool = False
    mkkv_scope: Optional[str] = None
    mhsp_qsa: Optional[
        Tuple[Tuple[int, mx.array, mx.array, Optional[Tuple[mx.array, mx.array]]], ...]
    ] = None
    mhsp_gdn: Optional[
        Tuple[
            Tuple[
                int,
                mx.array,
                mx.array,
                Optional[mx.array],
                Optional[mx.array],
            ],
            ...,
        ]
    ] = None
    mhsp_mtp_kv_present: bool = False
    mhsp_last_h_nextn: Optional[mx.array] = None
    mhsp_meta: Optional[Dict[str, Any]] = None
    chsp_mamba: Optional[Tuple[Tuple[int, mx.array, mx.array], ...]] = None
    chsp_attn: Optional[Tuple[Tuple[int, mx.array, mx.array], ...]] = None
    chsp_last_hidden: Optional[mx.array] = None
    chsp_meta: Optional[Dict[str, Any]] = None


def _compute_policy_digest(
    *,
    hmac_key: Optional[Union[bytes, str]],
    require_manifest: bool,
    require_checksum: bool,
    require_system_prompt_sha256: bool,
    require_base_fingerprint: bool,
    require_complete_hybrid_contract: bool,
    strict_bolt_geometry: bool,
) -> str:
    h = hashlib.sha256()
    h.update(b"mlx_lm.mongrelkv:policy_v1:")
    if hmac_key is not None:
        kb = hmac_key.encode("utf-8") if isinstance(hmac_key, str) else bytes(hmac_key)
        h.update(b"1:")
        h.update(hashlib.sha256(kb).digest())
    else:
        h.update(b"0:")
    flags = (
        (1 if require_manifest else 0)
        | (2 if require_checksum else 0)
        | (4 if require_system_prompt_sha256 else 0)
        | (8 if require_base_fingerprint else 0)
        | (16 if require_complete_hybrid_contract else 0)
        | (32 if strict_bolt_geometry else 0)
    )
    h.update(bytes([flags]))
    return h.hexdigest()


def _strip_page_blob_views(page: ParsedPage) -> ParsedPage:
    """Return lightweight metadata-only page retaining zero raw blob buffers or memoryviews."""
    if isinstance(page, MongrelKVPage):
        stripped_layers = tuple(
            MongrelKVLayer(
                layer_id=lv.layer_id,
                head_dim=lv.head_dim,
                is_global=lv.is_global,
                quant=lv.quant,
                k=None,
                v=None,
                _k_bf16_u16=None,
                _v_bf16_u16=None,
                k_data=None,
                v_data=None,
                k_scales_f16=None,
                v_scales_f16=None,
                _shape=lv._shape,
            )
            for lv in page.layers
        )
        return MongrelKVPage(
            version=page.version,
            is_mixed_v2=page.is_mixed_v2,
            scope=page.scope,
            page_quant=page.page_quant,
            group_size=page.group_size,
            n_kv_heads=page.n_kv_heads,
            n_tokens=page.n_tokens,
            layers=stripped_layers,
        )
    return page


def _strip_summary_blob_views(summary: _VerifiedPageSummary) -> _VerifiedPageSummary:
    """Clone `_VerifiedPageSummary` with all raw blob/tensor references stripped."""
    stripped_meta = _strip_page_blob_views(summary.page_metadata)
    if stripped_meta is summary.page_metadata:
        return summary
    return _VerifiedPageSummary(
        page_metadata=stripped_meta,
        sha256=summary.sha256,
        crc32=summary.crc32,
        nbytes=summary.nbytes,
        manifest=summary.manifest,
        manifest_sha256=summary.manifest_sha256,
        raw_sha256=summary.raw_sha256,
        source_path=summary.source_path,
        mhsp_tok_hist_le32=summary.mhsp_tok_hist_le32,
        memory_bytes=summary.memory_bytes,
    )


@dataclass(frozen=True)
class _PathMetaEntry:
    """Lightweight stat-verified metadata cache entry (never retains raw page blobs)."""

    bundle_id: _BundleStatIdentity
    summary: _VerifiedPageSummary
    canonical_path: str


class MongrelKVPageCache:
    """Bounded TOCTOU-safe digest cache, stat-verified path-meta cache, opt-in immutable path cache, and tenant-isolated MLX cache."""

    def __init__(
        self,
        *,
        immutable_page_cache: bool = False,
        strict_disk_reverify: Optional[bool] = None,
        digest_cache_max_entries: int = DEFAULT_DIGEST_CACHE_MAX_ENTRIES,
        digest_cache_max_bytes: int = DEFAULT_DIGEST_CACHE_MAX_BYTES,
        path_meta_cache_max_entries: int = DEFAULT_PATH_META_CACHE_MAX_ENTRIES,
        path_meta_cache_max_bytes: int = DEFAULT_PATH_META_CACHE_MAX_BYTES,
        immutable_cache_max_entries: int = DEFAULT_IMMUTABLE_CACHE_MAX_ENTRIES,
        immutable_cache_max_bytes: int = DEFAULT_IMMUTABLE_CACHE_MAX_BYTES,
        hydrated_cache_max_entries: int = DEFAULT_HYDRATED_CACHE_MAX_ENTRIES,
        hydrated_cache_max_bytes: int = DEFAULT_HYDRATED_CACHE_MAX_BYTES,
    ) -> None:
        if not isinstance(immutable_page_cache, bool):
            raise MongrelKVValidationError("immutable_page_cache must be a bool")
        if strict_disk_reverify is None:
            resolved_strict = _parse_bool_env(
                ("MONGRELKV_STRICT_DISK_REVERIFY", "MLX_MONGRELKV_STRICT_DISK_REVERIFY"),
                False,
            )
        elif isinstance(strict_disk_reverify, bool):
            resolved_strict = strict_disk_reverify
        else:
            raise MongrelKVValidationError("strict_disk_reverify must be a bool")
        self.immutable_page_cache = immutable_page_cache
        self.strict_disk_reverify = resolved_strict
        self.digest_cache = _BoundedLruCache(
            digest_cache_max_entries, digest_cache_max_bytes
        )
        self.path_meta_cache = _BoundedLruCache(
            path_meta_cache_max_entries, path_meta_cache_max_bytes
        )
        self.immutable_path_cache = _BoundedLruCache(
            immutable_cache_max_entries, immutable_cache_max_bytes
        )
        self.hydrated_cache = _BoundedLruCache(
            hydrated_cache_max_entries, hydrated_cache_max_bytes
        )
        self._gen_lock = threading.Lock()
        self._path_meta_generation = 0
        self._tenant_path_meta_generations: Dict[str, int] = {}
        self._immutable_generation = 0
        self._hydrated_generation = 0
        self.stats: Dict[str, int] = {
            "digest_hits": 0,
            "digest_misses": 0,
            "immutable_hits": 0,
            "immutable_misses": 0,
            "hydrated_hits": 0,
            "hydrated_misses": 0,
            "stat_fast_path_hits": 0,
            "stat_fast_path_misses": 0,
            "stat_stale_evictions": 0,
        }

    @property
    def path_meta_generation(self) -> int:
        with self._gen_lock:
            return self._path_meta_generation

    @property
    def immutable_generation(self) -> int:
        with self._gen_lock:
            return self._immutable_generation

    @property
    def hydrated_generation(self) -> int:
        with self._gen_lock:
            return self._hydrated_generation

    def invalidate_path_meta_cache(self) -> int:
        with self._gen_lock:
            self._path_meta_generation += 1
            gen = self._path_meta_generation
        self.path_meta_cache.clear()
        return gen

    def invalidate_immutable_page_cache(self) -> int:
        with self._gen_lock:
            self._immutable_generation += 1
            gen = self._immutable_generation
        self.immutable_path_cache.clear()
        return gen

    def invalidate_hydrated_cache(self) -> int:
        with self._gen_lock:
            self._hydrated_generation += 1
            gen = self._hydrated_generation
        self.hydrated_cache.clear()
        return gen

    def _path_meta_epoch(self, tenant_id: str) -> Tuple[int, int]:
        with self._gen_lock:
            return (
                self._path_meta_generation,
                self._tenant_path_meta_generations.get(tenant_id, 0),
            )

    def invalidate_tenant(self, tenant_id: str) -> None:
        """Invalidate path-meta, immutable-path, and hydrated caches for `tenant_id` without evicting other tenants."""
        with self._gen_lock:
            self._tenant_path_meta_generations[tenant_id] = (
                self._tenant_path_meta_generations.get(tenant_id, 0) + 1
            )
        self.path_meta_cache.delete_matching(
            lambda k: isinstance(k, tuple) and len(k) > 0 and k[0] == tenant_id
        )
        self.immutable_path_cache.delete_matching(
            lambda k: isinstance(k, tuple) and len(k) > 0 and k[0] == tenant_id
        )
        self.hydrated_cache.delete_matching(
            lambda k: isinstance(k, tuple) and len(k) > 0 and k[0] == tenant_id
        )

    def invalidate_path(
        self,
        path: Union[str, Path],
        *,
        tenant_id: Optional[str] = None,
        allowed_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        """Invalidate cached path-meta and immutable-path entries matching `path`."""
        path_str = str(path)
        canon_candidates = {path_str}
        if allowed_dir is not None:
            try:
                canon_candidates.add(
                    str(Path(allowed_dir).resolve(strict=True) / Path(path_str))
                )
            except OSError:
                pass
        else:
            try:
                canon_candidates.add(str(Path(path_str).absolute()))
            except OSError:
                pass
        with self._gen_lock:
            if tenant_id is None:
                self._path_meta_generation += 1
            else:
                self._tenant_path_meta_generations[tenant_id] = (
                    self._tenant_path_meta_generations.get(tenant_id, 0) + 1
                )
        self.path_meta_cache.delete_matching(
            lambda k: (
                isinstance(k, tuple)
                and len(k) >= 2
                and (tenant_id is None or k[0] == tenant_id)
                and k[1] in canon_candidates
            )
        )
        self.immutable_path_cache.delete_matching(
            lambda k: (
                isinstance(k, tuple)
                and len(k) >= 2
                and (tenant_id is None or k[0] == tenant_id)
                and k[1] in canon_candidates
            )
        )

    def clear(self) -> None:
        self.digest_cache.clear()
        self.invalidate_path_meta_cache()
        self.invalidate_immutable_page_cache()
        self.invalidate_hydrated_cache()

    def get_cache_stats(self) -> Dict[str, Dict[str, int]]:
        """Return bounded LRU hit/miss/eviction/byte telemetry for all caches."""
        return {
            "digest_cache": self.digest_cache.stats(),
            "path_meta_cache": self.path_meta_cache.stats(),
            "immutable_path_cache": self.immutable_path_cache.stats(),
            "hydrated_cache": self.hydrated_cache.stats(),
            "stat_fast_path": {
                "hits": self.stats["stat_fast_path_hits"],
                "misses": self.stats["stat_fast_path_misses"],
                "stale_evictions": self.stats["stat_stale_evictions"],
            },
        }

    def _has_hydrated_for_summary(
        self,
        summary: _VerifiedPageSummary,
        *,
        tenant_id: str,
        policy_digest: str,
        hydrated_key: Optional[Any] = None,
    ) -> bool:
        if self.hydrated_cache.max_entries <= 0 or self.hydrated_cache.max_bytes <= 0:
            return False
        if hydrated_key is not None:
            return self.hydrated_cache.contains(hydrated_key)
        want_prefix = (
            tenant_id,
            summary.sha256,
            summary.crc32,
            summary.page_metadata.magic,
            policy_digest,
            self.hydrated_generation,
        )
        return self.hydrated_cache.has_matching(
            lambda k: isinstance(k, tuple) and len(k) >= 6 and k[:6] == want_prefix
        )

    @staticmethod
    def _stat_page_bundle(
        path: Union[str, Path],
        *,
        allowed_dir: Optional[Union[str, Path]] = None,
        manifest_path: Optional[Union[str, Path]] = None,
        max_blob_bytes: Optional[int] = None,
    ) -> Tuple[_BundleStatIdentity, str, Path]:
        eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
        manifest_id: Optional[_FileStatIdentity] = None
        raw_sidecar_id: Optional[_FileStatIdentity] = None
        if allowed_dir is not None:
            dir_fd, leaf = _open_confined_parent_dirfd(str(path), allowed_dir)
            try:
                page_id = _stat_confined_leaf_fd(
                    dir_fd,
                    leaf,
                    eff_max_blob,
                    optional=False,
                    override_hint=_BLOB_LIMIT_OVERRIDE_HINT,
                )
                assert page_id is not None
                stem = (
                    leaf[: leaf.rfind(".")]
                    if "." in leaf and leaf.rfind(".") > 0
                    else leaf
                )
                raw_sidecar_id = _stat_confined_leaf_fd(
                    dir_fd,
                    f"{stem}.raw",
                    eff_max_blob,
                    optional=True,
                    override_hint=_BLOB_LIMIT_OVERRIDE_HINT,
                )
                if manifest_path is None:
                    manifest_id = _stat_confined_leaf_fd(
                        dir_fd,
                        f"{stem}.manifest.json",
                        MAX_MANIFEST_BYTES,
                        optional=True,
                    )
                    if (
                        manifest_id is None
                        and f"{leaf}.manifest.json" != f"{stem}.manifest.json"
                    ):
                        manifest_id = _stat_confined_leaf_fd(
                            dir_fd,
                            f"{leaf}.manifest.json",
                            MAX_MANIFEST_BYTES,
                            optional=True,
                        )
            finally:
                os.close(dir_fd)
            if manifest_path is not None:
                m_dir_fd, m_leaf = _open_confined_parent_dirfd(
                    str(manifest_path), allowed_dir
                )
                try:
                    manifest_id = _stat_confined_leaf_fd(
                        m_dir_fd, m_leaf, MAX_MANIFEST_BYTES, optional=False
                    )
                    assert manifest_id is not None
                finally:
                    os.close(m_dir_fd)
            resolved = Path(allowed_dir).resolve(strict=True) / Path(str(path))
            canon_key = str(resolved)
        else:
            resolved = Path(path)
            page_id = _stat_local_regular_file(
                resolved,
                eff_max_blob,
                optional=False,
                label="page",
                override_hint=_BLOB_LIMIT_OVERRIDE_HINT,
            )
            assert page_id is not None
            mpath: Optional[Path] = (
                Path(manifest_path) if manifest_path is not None else None
            )
            rpath: Optional[Path] = None
            if mpath is None:
                mpath, rpath = _discover_sidecar_manifest(resolved)
            else:
                rpath = resolved.with_suffix(".raw")
                if not _path_exists_no_follow(rpath):
                    rpath = None
            if mpath is not None:
                manifest_id = _stat_local_regular_file(
                    mpath, MAX_MANIFEST_BYTES, optional=False, label="sidecar manifest"
                )
            if rpath is not None:
                raw_sidecar_id = _stat_local_regular_file(
                    rpath,
                    eff_max_blob,
                    optional=False,
                    label="sidecar .raw file",
                    override_hint=_BLOB_LIMIT_OVERRIDE_HINT,
                )
            canon_key = str(resolved.absolute())
        return (
            _BundleStatIdentity(
                page=page_id,
                manifest=manifest_id,
                raw_sidecar=raw_sidecar_id,
            ),
            canon_key,
            resolved,
        )

    @staticmethod
    def _read_page_bundle_with_id(
        path: Union[str, Path],
        *,
        allowed_dir: Optional[Union[str, Path]] = None,
        manifest_path: Optional[Union[str, Path]] = None,
        max_blob_bytes: Optional[int] = None,
    ) -> Tuple[
        bytes,
        Optional[bytes],
        Optional[bytes],
        Path,
        Optional[_BundleStatIdentity],
        str,
    ]:
        eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
        raw_manifest: Optional[bytes] = None
        raw_sidecar_bytes: Optional[bytes] = None
        page_id: Optional[_FileStatIdentity] = None
        manifest_id: Optional[_FileStatIdentity] = None
        raw_sidecar_id: Optional[_FileStatIdentity] = None
        bundle_id_ok = True
        if allowed_dir is not None:
            dir_fd, leaf = _open_confined_parent_dirfd(str(path), allowed_dir)
            try:
                raw_blob, page_id = _read_confined_leaf_fd_with_id(
                    dir_fd,
                    leaf,
                    eff_max_blob,
                    optional=False,
                    override_hint=_BLOB_LIMIT_OVERRIDE_HINT,
                )
                assert raw_blob is not None
                if page_id is None:
                    bundle_id_ok = False
                stem = (
                    leaf[: leaf.rfind(".")]
                    if "." in leaf and leaf.rfind(".") > 0
                    else leaf
                )
                raw_sidecar_bytes, raw_sidecar_id = _read_confined_leaf_fd_with_id(
                    dir_fd,
                    f"{stem}.raw",
                    eff_max_blob,
                    optional=True,
                    override_hint=_BLOB_LIMIT_OVERRIDE_HINT,
                )
                if raw_sidecar_bytes is not None and raw_sidecar_id is None:
                    bundle_id_ok = False
                if manifest_path is None:
                    raw_manifest, manifest_id = _read_confined_leaf_fd_with_id(
                        dir_fd,
                        f"{stem}.manifest.json",
                        MAX_MANIFEST_BYTES,
                        optional=True,
                    )
                    if (
                        raw_manifest is None
                        and f"{leaf}.manifest.json" != f"{stem}.manifest.json"
                    ):
                        raw_manifest, manifest_id = _read_confined_leaf_fd_with_id(
                            dir_fd,
                            f"{leaf}.manifest.json",
                            MAX_MANIFEST_BYTES,
                            optional=True,
                        )
                    if raw_manifest is not None and manifest_id is None:
                        bundle_id_ok = False
            finally:
                os.close(dir_fd)
            if manifest_path is not None:
                m_dir_fd, m_leaf = _open_confined_parent_dirfd(
                    str(manifest_path), allowed_dir
                )
                try:
                    raw_manifest, manifest_id = _read_confined_leaf_fd_with_id(
                        m_dir_fd, m_leaf, MAX_MANIFEST_BYTES, optional=False
                    )
                    assert raw_manifest is not None
                    if manifest_id is None:
                        bundle_id_ok = False
                finally:
                    os.close(m_dir_fd)
            resolved = Path(allowed_dir).resolve(strict=True) / Path(str(path))
            canon_key = str(resolved)
        else:
            resolved = Path(path)
            try:
                st = os.lstat(resolved)
            except OSError as exc:
                raise MongrelKVValidationError(
                    f"MongrelKV page not found: {path}"
                ) from exc
            if stat.S_ISLNK(st.st_mode):
                raise MongrelKVSecurityError(
                    f"Refusing to open symlinked file: {path}"
                )
            raw_blob, page_id = _read_bounded_regular_file_with_id(
                resolved, eff_max_blob, override_hint=_BLOB_LIMIT_OVERRIDE_HINT
            )
            if page_id is None:
                bundle_id_ok = False
            mpath: Optional[Path] = (
                Path(manifest_path) if manifest_path is not None else None
            )
            rpath: Optional[Path] = None
            if mpath is None:
                mpath, rpath = _discover_sidecar_manifest(resolved)
            else:
                rpath = resolved.with_suffix(".raw")
                if not _path_exists_no_follow(rpath):
                    rpath = None
            if mpath is not None:
                try:
                    mst = os.lstat(mpath)
                except OSError as exc:
                    raise MongrelKVSecurityError(
                        f"Sidecar manifest not found: {mpath}"
                    ) from exc
                if stat.S_ISLNK(mst.st_mode):
                    raise MongrelKVSecurityError(
                        f"Refusing to open symlinked sidecar manifest: {mpath}"
                    )
                raw_manifest, manifest_id = _read_bounded_regular_file_with_id(
                    mpath, MAX_MANIFEST_BYTES
                )
                if manifest_id is None:
                    bundle_id_ok = False
            if rpath is not None:
                try:
                    rst = os.lstat(rpath)
                except OSError as exc:
                    raise MongrelKVSecurityError(
                        f"Sidecar .raw file not found: {rpath}"
                    ) from exc
                if stat.S_ISLNK(rst.st_mode):
                    raise MongrelKVSecurityError(
                        f"Refusing to open symlinked sidecar .raw file: {rpath}"
                    )
                raw_sidecar_bytes, raw_sidecar_id = _read_bounded_regular_file_with_id(
                    rpath, eff_max_blob, override_hint=_BLOB_LIMIT_OVERRIDE_HINT
                )
                if raw_sidecar_id is None:
                    bundle_id_ok = False
            canon_key = str(resolved.absolute())
        bundle_id = (
            _BundleStatIdentity(
                page=page_id,
                manifest=manifest_id,
                raw_sidecar=raw_sidecar_id,
            )
            if (bundle_id_ok and page_id is not None)
            else None
        )
        return (
            raw_blob,
            raw_manifest,
            raw_sidecar_bytes,
            resolved,
            bundle_id,
            canon_key,
        )

    @staticmethod
    def _read_page_bundle(
        path: Union[str, Path],
        *,
        allowed_dir: Optional[Union[str, Path]] = None,
        manifest_path: Optional[Union[str, Path]] = None,
        max_blob_bytes: Optional[int] = None,
    ) -> Tuple[bytes, Optional[bytes], Optional[bytes], Path]:
        raw_blob, raw_manifest, raw_sidecar_bytes, resolved, _, _ = (
            MongrelKVPageCache._read_page_bundle_with_id(
                path,
                allowed_dir=allowed_dir,
                manifest_path=manifest_path,
                max_blob_bytes=max_blob_bytes,
            )
        )
        return raw_blob, raw_manifest, raw_sidecar_bytes, resolved

    def _recheck_summary_constraints(
        self,
        summary: _VerifiedPageSummary,
        *,
        expected_crc32: Optional[Union[int, str]] = None,
        expected_sha256: Optional[str] = None,
        expected_system_prompt_sha256: Optional[str] = None,
        expected_base_fingerprint: Optional[Union[str, bytes]] = None,
        expected_is_oscar_rv_folded: Optional[bool] = None,
        expected_model_fingerprint: Optional[Union[str, bytes]] = None,
        expected_tokenizer_fingerprint: Optional[Union[str, bytes]] = None,
        expected_adapter_fingerprint: Optional[Union[str, bytes]] = None,
        expected_prefix_token_sha256: Optional[Union[str, bytes]] = None,
        require_manifest: bool = False,
        require_checksum: bool = False,
        require_system_prompt_sha256: bool = False,
        require_base_fingerprint: bool = False,
        require_complete_hybrid_contract: bool = False,
        expected_principal_scope: Optional[Tuple[int, int]] = None,
        min_policy_generation: Optional[int] = None,
        min_transaction_generation: Optional[int] = None,
        current_unix_ts: Optional[int] = None,
        max_blob_bytes: Optional[int] = None,
        max_decoded_bytes: Optional[int] = None,
    ) -> None:
        eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
        eff_max_decoded = resolve_max_decoded_bytes(max_decoded_bytes)
        if summary.nbytes > eff_max_blob:
            raise MongrelKVValidationError(
                _format_ceiling_error(
                    f"MKKV blob length {summary.nbytes} exceeds {eff_max_blob} bytes",
                    _blob_limit_override_hint(summary.nbytes),
                )
            )
        if isinstance(summary.page_metadata, MongrelKVPage):
            dec_bytes = _mkkv_page_decoded_fp32_bytes(summary.page_metadata)
            if dec_bytes > eff_max_decoded:
                raise MongrelKVValidationError(
                    _format_ceiling_error(
                        f"MKKV decoded FP32 size {dec_bytes} exceeds {eff_max_decoded} bytes",
                        _decoded_limit_override_hint(dec_bytes),
                    )
                )
        verify_blob_digests(
            b"",
            expected_sha256=expected_sha256,
            expected_crc32=expected_crc32,
            precomputed_sha256=summary.sha256,
            precomputed_crc32=summary.crc32,
        )
        manifest_for_recheck = summary.manifest
        if manifest_for_recheck is not None:
            recheck_manifest: Optional[Dict[str, Any]] = dict(manifest_for_recheck)
            recheck_manifest["content_hash"] = ""
            recheck_manifest["checksum"] = ""
        else:
            recheck_manifest = None
        verify_page_security(
            b"",
            summary.page_metadata,
            manifest=recheck_manifest,
            raw_sidecar_bytes=None,
            expected_crc32=expected_crc32,
            expected_sha256=expected_sha256,
            precomputed_sha256=summary.sha256,
            precomputed_crc32=summary.crc32,
            expected_system_prompt_sha256=expected_system_prompt_sha256,
            expected_base_fingerprint=expected_base_fingerprint,
            expected_is_oscar_rv_folded=expected_is_oscar_rv_folded,
            expected_model_fingerprint=expected_model_fingerprint,
            expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
            expected_adapter_fingerprint=expected_adapter_fingerprint,
            expected_prefix_token_sha256=expected_prefix_token_sha256,
            hmac_key=None,
            require_manifest=require_manifest,
            require_checksum=False,
            require_system_prompt_sha256=require_system_prompt_sha256,
            require_base_fingerprint=require_base_fingerprint,
            require_complete_hybrid_contract=require_complete_hybrid_contract,
            expected_principal_scope=expected_principal_scope,
            min_policy_generation=min_policy_generation,
            min_transaction_generation=min_transaction_generation,
            current_unix_ts=current_unix_ts,
        )
        if require_checksum:
            if not isinstance(summary.manifest, Mapping) or not (
                isinstance(summary.manifest.get("content_hash"), str)
                and summary.manifest["content_hash"].strip()
                and isinstance(summary.manifest.get("checksum"), str)
                and summary.manifest["checksum"].strip()
            ):
                raise MongrelKVSecurityError(
                    "Checksum-required policy rejects manifest without bound content_hash and checksum"
                )

    def load_verified_summary(
        self,
        path: Union[str, Path],
        *,
        tenant_id: str = "",
        allowed_dir: Optional[Union[str, Path]] = None,
        manifest_path: Optional[Union[str, Path]] = None,
        expected_crc32: Optional[Union[int, str]] = None,
        expected_sha256: Optional[str] = None,
        expected_system_prompt_sha256: Optional[str] = None,
        expected_base_fingerprint: Optional[Union[str, bytes]] = None,
        expected_is_oscar_rv_folded: Optional[bool] = None,
        expected_model_fingerprint: Optional[Union[str, bytes]] = None,
        expected_tokenizer_fingerprint: Optional[Union[str, bytes]] = None,
        expected_adapter_fingerprint: Optional[Union[str, bytes]] = None,
        expected_prefix_token_sha256: Optional[Union[str, bytes]] = None,
        hmac_key: Optional[Union[bytes, str]] = None,
        require_manifest: bool = False,
        require_checksum: bool = False,
        require_system_prompt_sha256: bool = False,
        require_base_fingerprint: bool = False,
        require_complete_hybrid_contract: bool = False,
        expected_principal_scope: Optional[Tuple[int, int]] = None,
        min_policy_generation: Optional[int] = None,
        min_transaction_generation: Optional[int] = None,
        current_unix_ts: Optional[int] = None,
        enforce_manifest_validity_ts: Optional[int] = None,
        strict_bolt_geometry: bool = False,
        strict_disk_reverify: Optional[bool] = None,
        hydrated_key: Optional[Any] = None,
        max_blob_bytes: Optional[int] = None,
        max_decoded_bytes: Optional[int] = None,
    ) -> Tuple[_VerifiedPageSummary, Optional[bytes], str]:
        """Verify page metadata using TOCTOU-safe stat-verified hydrated-first fast path, digest cache, or opt-in immutable cache."""
        eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
        eff_max_decoded = resolve_max_decoded_bytes(max_decoded_bytes)
        if strict_disk_reverify is None:
            strict = self.strict_disk_reverify
        elif isinstance(strict_disk_reverify, bool):
            strict = strict_disk_reverify
        else:
            raise MongrelKVValidationError("strict_disk_reverify must be a bool")

        policy_digest = _compute_policy_digest(
            hmac_key=hmac_key,
            require_manifest=require_manifest,
            require_checksum=require_checksum,
            require_system_prompt_sha256=require_system_prompt_sha256,
            require_base_fingerprint=require_base_fingerprint,
            require_complete_hybrid_contract=require_complete_hybrid_contract,
            strict_bolt_geometry=strict_bolt_geometry,
        )

        def _eff_ts(has_manifest: bool) -> Optional[int]:
            if current_unix_ts is not None:
                return current_unix_ts
            if has_manifest and enforce_manifest_validity_ts is not None:
                return enforce_manifest_validity_ts
            return None

        imm_key = None
        if self.immutable_page_cache and not strict:
            imm_key = (
                tenant_id,
                str(path),
                str(allowed_dir) if allowed_dir is not None else None,
                str(manifest_path) if manifest_path is not None else None,
                policy_digest,
                self.immutable_generation,
                strict_bolt_geometry,
            )
            cached_imm = self.immutable_path_cache.get(imm_key)
            if cached_imm is not None:
                self._recheck_summary_constraints(
                    cached_imm,
                    expected_crc32=expected_crc32,
                    expected_sha256=expected_sha256,
                    expected_system_prompt_sha256=expected_system_prompt_sha256,
                    expected_base_fingerprint=expected_base_fingerprint,
                    expected_is_oscar_rv_folded=expected_is_oscar_rv_folded,
                    expected_model_fingerprint=expected_model_fingerprint,
                    expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
                    expected_adapter_fingerprint=expected_adapter_fingerprint,
                    expected_prefix_token_sha256=expected_prefix_token_sha256,
                    require_manifest=require_manifest,
                    require_checksum=require_checksum,
                    require_system_prompt_sha256=require_system_prompt_sha256,
                    require_base_fingerprint=require_base_fingerprint,
                    require_complete_hybrid_contract=require_complete_hybrid_contract,
                    expected_principal_scope=expected_principal_scope,
                    min_policy_generation=min_policy_generation,
                    min_transaction_generation=min_transaction_generation,
                    current_unix_ts=_eff_ts(cached_imm.manifest is not None),
                    max_blob_bytes=eff_max_blob,
                    max_decoded_bytes=eff_max_decoded,
                )
                self.stats["immutable_hits"] += 1
                return cached_imm, None, policy_digest
            self.stats["immutable_misses"] += 1

        allowed_dir_key = (
            str(Path(allowed_dir).resolve(strict=False))
            if allowed_dir is not None
            else None
        )
        manifest_key = str(manifest_path) if manifest_path is not None else None
        if (
            not self.immutable_page_cache
            and not strict
            and self.path_meta_cache.max_entries > 0
            and self.path_meta_cache.max_bytes > 0
        ):
            cur_bundle_id, stat_canon_key, _ = self._stat_page_bundle(
                path,
                allowed_dir=allowed_dir,
                manifest_path=manifest_path,
                max_blob_bytes=eff_max_blob,
            )
            meta_key = (
                tenant_id,
                stat_canon_key,
                allowed_dir_key,
                manifest_key,
                policy_digest,
                strict_bolt_geometry,
            )
            cached_meta = self.path_meta_cache.get(meta_key)
            if cached_meta is not None:
                if cached_meta.bundle_id != cur_bundle_id:
                    # Fail-closed eviction on any stat identity mismatch (incl. ctime change).
                    self.path_meta_cache.delete(meta_key)
                    self.stats["stat_stale_evictions"] += 1
                    self.stats["stat_fast_path_misses"] += 1
                else:
                    self._recheck_summary_constraints(
                        cached_meta.summary,
                        expected_crc32=expected_crc32,
                        expected_sha256=expected_sha256,
                        expected_system_prompt_sha256=expected_system_prompt_sha256,
                        expected_base_fingerprint=expected_base_fingerprint,
                        expected_is_oscar_rv_folded=expected_is_oscar_rv_folded,
                        expected_model_fingerprint=expected_model_fingerprint,
                        expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
                        expected_adapter_fingerprint=expected_adapter_fingerprint,
                        expected_prefix_token_sha256=expected_prefix_token_sha256,
                        require_manifest=require_manifest,
                        require_checksum=require_checksum,
                        require_system_prompt_sha256=require_system_prompt_sha256,
                        require_base_fingerprint=require_base_fingerprint,
                        require_complete_hybrid_contract=require_complete_hybrid_contract,
                        expected_principal_scope=expected_principal_scope,
                        min_policy_generation=min_policy_generation,
                        min_transaction_generation=min_transaction_generation,
                        current_unix_ts=_eff_ts(cached_meta.summary.manifest is not None),
                        max_blob_bytes=eff_max_blob,
                        max_decoded_bytes=eff_max_decoded,
                    )
                    if self._has_hydrated_for_summary(
                        cached_meta.summary,
                        tenant_id=tenant_id,
                        policy_digest=policy_digest,
                        hydrated_key=hydrated_key,
                    ):
                        self.stats["stat_fast_path_hits"] += 1
                        return cached_meta.summary, None, policy_digest
                    self.stats["stat_fast_path_misses"] += 1
            else:
                self.stats["stat_fast_path_misses"] += 1

        meta_gen_before = self._path_meta_epoch(tenant_id)
        (
            raw_blob,
            raw_manifest,
            raw_sidecar_bytes,
            resolved,
            read_bundle_id,
            read_canon_key,
        ) = self._read_page_bundle_with_id(
            path,
            allowed_dir=allowed_dir,
            manifest_path=manifest_path,
            max_blob_bytes=eff_max_blob,
        )
        blob_sha256, blob_crc32 = verify_blob_digests(
            raw_blob,
            expected_sha256=expected_sha256,
            expected_crc32=expected_crc32,
        )
        manifest_sha = (
            compute_sha256_hex(raw_manifest) if raw_manifest is not None else ""
        )
        raw_sha = (
            compute_sha256_hex(raw_sidecar_bytes)
            if raw_sidecar_bytes is not None
            else ""
        )
        digest_key = (
            blob_sha256,
            blob_crc32,
            manifest_sha,
            raw_sha,
            policy_digest,
            strict_bolt_geometry,
        )
        cached_dig = self.digest_cache.get(digest_key)
        if cached_dig is not None:
            self._recheck_summary_constraints(
                cached_dig,
                expected_crc32=expected_crc32,
                expected_sha256=expected_sha256,
                expected_system_prompt_sha256=expected_system_prompt_sha256,
                expected_base_fingerprint=expected_base_fingerprint,
                expected_is_oscar_rv_folded=expected_is_oscar_rv_folded,
                expected_model_fingerprint=expected_model_fingerprint,
                expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
                expected_adapter_fingerprint=expected_adapter_fingerprint,
                expected_prefix_token_sha256=expected_prefix_token_sha256,
                require_manifest=require_manifest,
                require_checksum=require_checksum,
                require_system_prompt_sha256=require_system_prompt_sha256,
                require_base_fingerprint=require_base_fingerprint,
                require_complete_hybrid_contract=require_complete_hybrid_contract,
                expected_principal_scope=expected_principal_scope,
                min_policy_generation=min_policy_generation,
                min_transaction_generation=min_transaction_generation,
                current_unix_ts=_eff_ts(cached_dig.manifest is not None),
                max_blob_bytes=eff_max_blob,
                max_decoded_bytes=eff_max_decoded,
            )
            self.stats["digest_hits"] += 1
            if imm_key is not None:
                self.immutable_path_cache.put(
                    imm_key, _strip_summary_blob_views(cached_dig), cached_dig.memory_bytes
                )
            if (
                not strict
                and read_bundle_id is not None
                and self._path_meta_epoch(tenant_id) == meta_gen_before
            ):
                light_summary = _strip_summary_blob_views(cached_dig)
                self.path_meta_cache.put(
                    (
                        tenant_id,
                        read_canon_key,
                        allowed_dir_key,
                        manifest_key,
                        policy_digest,
                        strict_bolt_geometry,
                    ),
                    _PathMetaEntry(
                        bundle_id=read_bundle_id,
                        summary=light_summary,
                        canonical_path=read_canon_key,
                    ),
                    light_summary.memory_bytes,
                )
            return cached_dig, raw_blob, policy_digest

        self.stats["digest_misses"] += 1
        manifest_obj = (
            _parse_strict_json_object(raw_manifest, str(manifest_path or resolved))
            if raw_manifest is not None
            else None
        )
        page_meta = parse_mongrelkv_page_metadata(
            raw_blob,
            strict_bolt_geometry=strict_bolt_geometry,
            validate_numeric=True,
            max_blob_bytes=eff_max_blob,
            max_decoded_bytes=eff_max_decoded,
        )
        verify_page_security(
            raw_blob,
            page_meta,
            manifest=manifest_obj,
            raw_sidecar_bytes=raw_sidecar_bytes,
            expected_crc32=expected_crc32,
            expected_sha256=expected_sha256,
            precomputed_sha256=blob_sha256,
            precomputed_crc32=blob_crc32,
            expected_system_prompt_sha256=expected_system_prompt_sha256,
            expected_base_fingerprint=expected_base_fingerprint,
            expected_is_oscar_rv_folded=expected_is_oscar_rv_folded,
            expected_model_fingerprint=expected_model_fingerprint,
            expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
            expected_adapter_fingerprint=expected_adapter_fingerprint,
            expected_prefix_token_sha256=expected_prefix_token_sha256,
            hmac_key=hmac_key,
            require_manifest=require_manifest,
            require_checksum=require_checksum,
            require_system_prompt_sha256=require_system_prompt_sha256,
            require_base_fingerprint=require_base_fingerprint,
            require_complete_hybrid_contract=require_complete_hybrid_contract,
            expected_principal_scope=expected_principal_scope,
            min_policy_generation=min_policy_generation,
            min_transaction_generation=min_transaction_generation,
            current_unix_ts=_eff_ts(manifest_obj is not None),
        )
        tok_le32 = (
            pack_tok_hist_le32(page_meta.tok_hist)
            if isinstance(page_meta, Qwen4StatePage)
            else None
        )
        mem_bytes = (
            512
            + (len(tok_le32) if tok_le32 is not None else 0)
            + (len(raw_manifest) if raw_manifest is not None else 0)
            + estimate_parsed_page_expanded_bytes(page_meta)
        )
        summary = _VerifiedPageSummary(
            page_metadata=page_meta,
            sha256=blob_sha256,
            crc32=blob_crc32,
            nbytes=len(raw_blob),
            manifest=manifest_obj,
            manifest_sha256=manifest_sha,
            raw_sha256=raw_sha,
            source_path=resolved,
            mhsp_tok_hist_le32=tok_le32,
            memory_bytes=mem_bytes,
        )
        light_summary = _strip_summary_blob_views(summary)
        self.digest_cache.put(digest_key, light_summary, mem_bytes)
        if imm_key is not None:
            self.immutable_path_cache.put(imm_key, light_summary, mem_bytes)
        if (
            not strict
            and read_bundle_id is not None
            and self._path_meta_epoch(tenant_id) == meta_gen_before
        ):
            self.path_meta_cache.put(
                (
                    tenant_id,
                    read_canon_key,
                    allowed_dir_key,
                    manifest_key,
                    policy_digest,
                    strict_bolt_geometry,
                ),
                _PathMetaEntry(
                    bundle_id=read_bundle_id,
                    summary=light_summary,
                    canonical_path=read_canon_key,
                ),
                mem_bytes,
            )
        return summary, raw_blob, policy_digest

    def load_pinned_blob(
        self,
        path: Union[str, Path],
        summary: _VerifiedPageSummary,
        *,
        allowed_dir: Optional[Union[str, Path]] = None,
        max_blob_bytes: Optional[int] = None,
    ) -> bytes:
        """Re-read a page blob after an immutable metadata hit, pinning `(sha256, crc32)` fail closed."""
        raw_blob, _, _, _ = self._read_page_bundle(
            path, allowed_dir=allowed_dir, max_blob_bytes=max_blob_bytes
        )
        verify_blob_digests(
            raw_blob,
            expected_sha256=summary.sha256,
            expected_crc32=summary.crc32,
        )
        return raw_blob


def _rollback_kv_entries(
    saved: Sequence[Tuple[Any, Any, Any, int, Optional[int]]],
) -> None:
    """Restore saved KVCache/RotatingKVCache states defensively per entry (F2)."""
    for c_obj, old_k, old_v, old_off, old_idx in saved:
        try:
            c_obj.keys = old_k
            c_obj.values = old_v
            c_obj.offset = old_off
            if old_idx is not None and hasattr(c_obj, "_idx"):
                c_obj._idx = old_idx
        except Exception:
            logger.exception("Failed rolling back KV cache entry %r", c_obj)


def _rollback_array_entries(saved: Sequence[Tuple[Any, List[Any]]]) -> None:
    """Restore saved ArraysCache slot states defensively per entry (F2)."""
    for target, old_slots in saved:
        for slot_i, slot_v in enumerate(old_slots):
            try:
                target[slot_i] = slot_v
            except Exception:
                logger.exception(
                    "Failed rolling back ArraysCache %r slot %d", target, slot_i
                )


def _is_pure_gqa_mkkv_cache(
    model: Optional[Any],
    cache: Sequence[Any],
    page_has_local_layers: bool,
) -> bool:
    """Return True iff target model/cache is complete pure-GQA (no SWA, no recurrent, no local)."""
    if page_has_local_layers or not cache:
        return False
    for c in cache:
        if not isinstance(c, KVCache) or isinstance(c, RotatingKVCache):
            return False
    if model is not None:
        if _is_looped_model(model):
            return False
        model_layers = _resolve_model_layers(model)
        if model_layers is not None:
            concrete = _concrete_layer_count(model, model_layers)
            for idx in range(concrete):
                if _classify_model_layer(model_layers[idx]) != "full_attention":
                    return False
    return True


def _hydrate_mkkv(
    model: Optional[Any],
    cache: List[Any],
    page: MongrelKVPage,
    *,
    pos_offset: int,
    captured_token_origin: int,
    dtype: mx.Dtype,
    rope_dim: Optional[int],
    rope_base: Optional[float],
    rope_type: Optional[str],
    allow_partial_layer_type_mismatch: bool,
    allow_verified_prefilled_swa: bool,
    hydrated_entry: Optional[_HydratedMlxPage] = None,
    hydrated_cache_store: Optional[Tuple[MongrelKVPageCache, Any]] = None,
) -> MongrelKVHydrationResult:
    if _is_looped_model(model):
        raise MongrelKVCompatibilityError(
            "MKKV hydration is unsupported for looped/recurrent-depth models"
        )
    if (
        isinstance(pos_offset, bool)
        or not isinstance(pos_offset, int)
        or pos_offset < 0
    ):
        raise MongrelKVValidationError(
            f"pos_offset must be an integer >= 0, got {pos_offset!r}"
        )
    if (
        isinstance(captured_token_origin, bool)
        or not isinstance(captured_token_origin, int)
        or captured_token_origin < 0
    ):
        raise MongrelKVValidationError(
            f"captured_token_origin must be an integer >= 0, got {captured_token_origin!r}"
        )
    delta_pos = pos_offset - captured_token_origin
    if (pos_offset > 0 or delta_pos != 0) and page.has_local_layers:
        raise MongrelKVCompatibilityError(
            "Non-zero pos_offset or RoPE delta is unsupported for MKKV scopes containing local SWA layers"
        )

    model_layers = _resolve_model_layers(model) if model is not None else None
    n_cache = len(cache)
    populated_set = set()
    layer_offsets: set = set()

    # Pass 1: validate bounds, types, model geometry, and cache offsets before staging.
    for lv in page.layers:
        lid = lv.layer_id
        if lid < 0 or lid >= n_cache:
            raise MongrelKVCompatibilityError(
                f"MKKV layer_id {lid} out of range for cache length {n_cache}"
            )
        if lid in populated_set:
            raise MongrelKVCompatibilityError(f"Duplicate MKKV layer_id {lid}")
        target = cache[lid]
        if isinstance(target, ArraysCache):
            raise MongrelKVCompatibilityError(
                f"MKKV layer {lid} cannot hydrate into recurrent ArraysCache"
            )
        if lv.is_global:
            if not isinstance(target, KVCache) or isinstance(target, RotatingKVCache):
                raise MongrelKVCompatibilityError(
                    f"MKKV global layer {lid} requires KVCache, got {type(target).__name__}"
                )
        else:
            if not isinstance(target, (RotatingKVCache, KVCache)):
                raise MongrelKVCompatibilityError(
                    f"MKKV local layer {lid} requires RotatingKVCache/KVCache, got {type(target).__name__}"
                )

        if model_layers is not None:
            if lid >= len(model_layers):
                raise MongrelKVCompatibilityError(
                    f"MKKV layer_id {lid} out of range for model with {len(model_layers)} layers"
                )
            ml = model_layers[lid]
            ltype = getattr(ml, "layer_type", None)
            if ltype is not None:
                model_is_global = ltype == "full_attention"
                if model_is_global != lv.is_global:
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer {lid} is_global={lv.is_global} mismatches model layer_type={ltype!r}"
                    )
            attn = getattr(ml, "self_attn", None)
            if attn is not None:
                m_nkv = getattr(attn, "n_kv_heads", None)
                m_hd = getattr(attn, "head_dim", None)
                if m_nkv is not None and int(m_nkv) != page.n_kv_heads:
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer {lid} n_kv_heads={page.n_kv_heads} != model {m_nkv}"
                    )
                if m_hd is not None and int(m_hd) != lv.head_dim:
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer {lid} head_dim={lv.head_dim} != model {m_hd}"
                    )

        layer_offsets.add(int(target.offset))
        populated_set.add(lid)

    # Resolve pure-GQA partial/full prefix overlap (I4) vs fail-closed offset mismatch.
    if len(layer_offsets) > 1:
        raise MongrelKVCompatibilityError(
            f"MKKV target layers have inconsistent cache offsets {sorted(layer_offsets)}"
        )
    existing_offset = next(iter(layer_offsets)) if layer_offsets else pos_offset
    page_end = pos_offset + page.n_tokens
    is_pure_gqa = _is_pure_gqa_mkkv_cache(model, cache, page.has_local_layers)
    source_token_start = 0
    load_tokens = page.n_tokens
    partial_overlap = False

    if existing_offset < pos_offset:
        raise MongrelKVCompatibilityError(
            f"MKKV target cache offset ({existing_offset}) < requested pos_offset ({pos_offset})"
        )
    if existing_offset > pos_offset:
        if not is_pure_gqa:
            raise MongrelKVCompatibilityError(
                f"MKKV target cache offset ({existing_offset}) != requested pos_offset ({pos_offset}); "
                "partial prefix overlap is only supported for complete pure-GQA global caches"
            )
        partial_overlap = True
        if hydrated_entry is None and not page.has_decoded_tensors:
            page.validate_numeric()
        if existing_offset >= page_end:
            return MongrelKVHydrationResult(
                format=f"mkkv_v{page.version}",
                n_tokens=0,
                pos_offset=pos_offset,
                populated_layers=(),
                untouched_swa_layers=(),
                extra_metadata={
                    "scope": page.scope,
                    "is_mixed_v2": page.is_mixed_v2,
                    "captured_token_origin": captured_token_origin,
                    "delta_pos": delta_pos,
                    "layer_quants": {lv.layer_id: lv.quant.label for lv in page.layers},
                    "partial_overlap": True,
                    "already_covered": True,
                    "source_token_start": page.n_tokens,
                    "page_n_tokens": page.n_tokens,
                    "effective_start_offset": existing_offset,
                    "injected_tokens": 0,
                    "hydrated_cache_hit": hydrated_entry is not None,
                },
            )
        source_token_start = existing_offset - pos_offset
        load_tokens = page_end - existing_offset

    expired_swa_lids: List[int] = []
    for lid, c in enumerate(cache):
        if isinstance(c, RotatingKVCache) and lid not in populated_set:
            if allow_verified_prefilled_swa and pos_offset > 0:
                if c.offset != pos_offset:
                    raise MongrelKVCompatibilityError(
                        f"Untouched SWA layer {lid} cache offset ({c.offset}) != verified pos_offset ({pos_offset})"
                    )
                max_sz = getattr(c, "max_size", None)
                if max_sz is not None and page.n_tokens >= int(max_sz):
                    expired_swa_lids.append(lid)
            elif pos_offset == 0 and (not c.empty() or c.offset != 0):
                raise MongrelKVCompatibilityError(
                    f"Untouched SWA layer {lid} cache is non-empty (offset={c.offset}); "
                    "refusing stale SWA state during sparse MKKV hydration"
                )
    expired_swa_set = set(expired_swa_lids)

    if not allow_partial_layer_type_mismatch:
        final_offsets_by_type: Dict[str, set] = {}
        for lid, c in enumerate(cache):
            if isinstance(c, RotatingKVCache):
                kind = "sliding_attention"
            elif isinstance(c, KVCache):
                kind = "full_attention"
            else:
                continue
            final_off = (
                page_end
                if lid in populated_set
                else (0 if lid in expired_swa_set else c.offset)
            )
            final_offsets_by_type.setdefault(kind, set()).add(final_off)
        for kind, offs in final_offsets_by_type.items():
            if len(offs) > 1:
                raise MongrelKVCompatibilityError(
                    f"Partial scope {page.scope!r} leaves {kind} layers at inconsistent offsets {sorted(offs)}"
                )
        if (
            "full_attention" in final_offsets_by_type
            and page_end not in final_offsets_by_type["full_attention"]
        ):
            raise MongrelKVCompatibilityError(
                f"MKKV page scope {page.scope!r} does not populate global attention layers"
            )

    # Pass 2: stage MLX tensors via hydrated cache or direct MLX GPU dequantization.
    staged: List[Tuple[int, mx.array, mx.array]] = []
    check_list: List[mx.array] = []
    bool_checks: List[mx.array] = []

    if hydrated_entry is not None and hydrated_entry.mkkv_layers is not None:
        for lid, k_cached, v_cached in hydrated_entry.mkkv_layers:
            if source_token_start > 0:
                staged.append(
                    (
                        lid,
                        k_cached[:, :, source_token_start:, :],
                        v_cached[:, :, source_token_start:, :],
                    )
                )
            else:
                staged.append((lid, k_cached, v_cached))
    else:
        for lv in page.layers:
            lid = lv.layer_id
            shape_thd = (page.n_tokens, page.n_kv_heads, lv.head_dim)
            ks = lv.k_scales_f16 if lv.k_scales_f16 is not None else b""
            vs = lv.v_scales_f16 if lv.v_scales_f16 is not None else b""

            if delta_pos == 0 and lv.k_data is not None:
                k_mx, k_needs_check = _stage_mkkv_quant_wire_mx(
                    lv.k_data,
                    ks,
                    lv.quant,
                    shape_thd,
                    dtype,
                    token_start=source_token_start,
                    token_count=load_tokens,
                    bool_checks=bool_checks,
                )
                if k_needs_check:
                    check_list.append(k_mx)
            elif delta_pos == 0 and lv._k_bf16_u16 is not None:
                k_u16_slice = lv._k_bf16_u16[
                    source_token_start : source_token_start + load_tokens
                ]
                k_u16_bhtd = np.ascontiguousarray(
                    np.transpose(k_u16_slice, (1, 0, 2))[None, ...]
                )
                if dtype == mx.float16 and bool(
                    np.any((k_u16_bhtd & np.uint16(0x7FFF)) >= np.uint16(0x4780))
                ):
                    raise MongrelKVValidationError(
                        f"Casting MongrelKV tensor to {dtype} produced non-finite value"
                    )
                k_mx = mx.array(k_u16_bhtd).view(mx.bfloat16)
                if dtype != mx.bfloat16:
                    k_mx = k_mx.astype(dtype)
                    if dtype == mx.float16:
                        check_list.append(k_mx)
            else:
                k_np = lv.k[source_token_start : source_token_start + load_tokens]
                if delta_pos != 0:
                    if rope_dim is not None:
                        r_dim = int(rope_dim)
                        r_base = float(
                            rope_base if rope_base is not None else 1_000_000.0
                        )
                        r_type = str(
                            rope_type if rope_type is not None else "proportional"
                        )
                        r_factor = 1.0
                    elif model is not None:
                        r_dim, r_base, r_type, r_factor = _infer_layer_rope_params(
                            model, lid, lv.head_dim
                        )
                    else:
                        r_dim = lv.head_dim // 4
                        r_base = float(
                            rope_base if rope_base is not None else 1_000_000.0
                        )
                        r_type = str(
                            rope_type if rope_type is not None else "proportional"
                        )
                        r_factor = 1.0
                    # Critical I4 invariant: delta_pos = pos_offset - captured_token_origin (never double-shifted).
                    k_np = rebase_partial_rope_keys(
                        k_np,
                        delta_pos=delta_pos,
                        rope_dim=r_dim,
                        rope_base=r_base,
                        rope_type=r_type,
                        factor=r_factor,
                    )
                k_mx = _cast_mx_lazy(np.transpose(k_np, (1, 0, 2))[None, ...], dtype)
                check_list.append(k_mx)

            if lv.v_data is not None:
                v_mx, v_needs_check = _stage_mkkv_quant_wire_mx(
                    lv.v_data,
                    vs,
                    lv.quant,
                    shape_thd,
                    dtype,
                    token_start=source_token_start,
                    token_count=load_tokens,
                    bool_checks=bool_checks,
                )
                if v_needs_check:
                    check_list.append(v_mx)
            elif lv._v_bf16_u16 is not None:
                v_u16_slice = lv._v_bf16_u16[
                    source_token_start : source_token_start + load_tokens
                ]
                v_u16_bhtd = np.ascontiguousarray(
                    np.transpose(v_u16_slice, (1, 0, 2))[None, ...]
                )
                if dtype == mx.float16 and bool(
                    np.any((v_u16_bhtd & np.uint16(0x7FFF)) >= np.uint16(0x4780))
                ):
                    raise MongrelKVValidationError(
                        f"Casting MongrelKV tensor to {dtype} produced non-finite value"
                    )
                v_mx = mx.array(v_u16_bhtd).view(mx.bfloat16)
                if dtype != mx.bfloat16:
                    v_mx = v_mx.astype(dtype)
                    if dtype == mx.float16:
                        check_list.append(v_mx)
            else:
                v_np = lv.v[source_token_start : source_token_start + load_tokens]
                v_mx = _cast_mx_lazy(np.transpose(v_np, (1, 0, 2))[None, ...], dtype)
                check_list.append(v_mx)

            staged.append((lid, k_mx, v_mx))

        if staged:
            staged_arrs = [arr for _, k_mx, v_mx in staged for arr in (k_mx, v_mx)]
            _eval_and_verify_mx_finite(
                bool_checks, staged_arrs, dtype, check_arrays=check_list
            )
            if hydrated_cache_store is not None and source_token_start == 0:
                pcache, hkey = hydrated_cache_store
                entry = _HydratedMlxPage(
                    format=f"mkkv_v{page.version}",
                    n_tokens=page.n_tokens,
                    memory_bytes=256 + _estimate_mlx_arrays_bytes(staged_arrs),
                    mkkv_layers=tuple(staged),
                    mkkv_has_local_layers=page.has_local_layers,
                    mkkv_scope=page.scope,
                    mkkv_meta={
                        "scope": page.scope,
                        "is_mixed_v2": page.is_mixed_v2,
                        "layer_quants": {
                            lv.layer_id: lv.quant.label for lv in page.layers
                        },
                    },
                )
                pcache.hydrated_cache.put(hkey, entry, entry.memory_bytes)

    # Phase 2 transactional commit with per-entry try/except rollback (F2).
    saved_kv = [
        (
            cache[lid],
            cache[lid].keys,
            cache[lid].values,
            cache[lid].offset,
            getattr(cache[lid], "_idx", None),
        )
        for lid, _, _ in staged
    ]
    saved_swa = [
        (
            cache[lid],
            cache[lid].keys,
            cache[lid].values,
            cache[lid].offset,
            getattr(cache[lid], "_idx", None),
        )
        for lid in expired_swa_lids
    ]
    try:
        for lid, k_mx, v_mx in staged:
            cache[lid].update_and_fetch(k_mx, v_mx)
        for lid in expired_swa_lids:
            cache[lid].keys = None
            cache[lid].values = None
            cache[lid].offset = 0
            if hasattr(cache[lid], "_idx"):
                cache[lid]._idx = 0
    except Exception:
        _rollback_kv_entries(saved_kv)
        _rollback_kv_entries(saved_swa)
        raise

    untouched_swa = tuple(
        lid
        for lid, c in enumerate(cache)
        if isinstance(c, RotatingKVCache) and lid not in populated_set
    )
    return MongrelKVHydrationResult(
        format=f"mkkv_v{page.version}",
        n_tokens=load_tokens,
        pos_offset=pos_offset,
        populated_layers=tuple(lid for lid, _, _ in staged),
        untouched_swa_layers=untouched_swa,
        extra_metadata={
            "scope": page.scope,
            "is_mixed_v2": page.is_mixed_v2,
            "captured_token_origin": captured_token_origin,
            "delta_pos": delta_pos,
            "layer_quants": {lv.layer_id: lv.quant.label for lv in page.layers},
            "partial_overlap": partial_overlap,
            "source_token_start": source_token_start,
            "page_n_tokens": page.n_tokens,
            "effective_start_offset": existing_offset,
            "injected_tokens": load_tokens,
            "hydrated_cache_hit": hydrated_entry is not None,
        },
    )


def _hydrate_mhsp(
    model: Optional[Any],
    cache: List[Any],
    page: Qwen4StatePage,
    *,
    pos_offset: int,
    dtype: mx.Dtype,
    ple_eos_token_id: Optional[int],
    hydrated_entry: Optional[_HydratedMlxPage] = None,
    hydrated_cache_store: Optional[Tuple[MongrelKVPageCache, Any]] = None,
) -> MongrelKVHydrationResult:
    if _is_looped_model(model):
        raise MongrelKVCompatibilityError(
            "MHSP hydration is unsupported for looped/recurrent-depth Qwen4 models"
        )
    if pos_offset != 0:
        raise MongrelKVCompatibilityError(
            "MHSP hybrid-state pages are full prefix snapshots and require pos_offset == 0"
        )
    if hydrated_entry is None and not page.tensors_decoded:
        raise MongrelKVValidationError(
            "Cannot hydrate metadata-only MHSP page without decoded tensors or raw_blob"
        )
    hdr = page.header
    n_pos = page.envelope.n_pos
    if page.tok_hist is not None and len(page.tok_hist) > 0:
        if int(np.min(page.tok_hist)) < 0 or (
            hdr.vocab > 0 and int(np.max(page.tok_hist)) >= hdr.vocab
        ):
            raise MongrelKVCompatibilityError(
                f"MHSP tok_hist contains out-of-range token IDs for vocab={hdr.vocab}"
            )
    if len(cache) != hdr.n_layers:
        raise MongrelKVCompatibilityError(
            f"MHSP header declares n_layers={hdr.n_layers}, but model cache has {len(cache)} entries"
        )

    model_layers = getattr(model, "layers", None) if model is not None else None
    if model_layers is not None and len(model_layers) != hdr.n_layers:
        raise MongrelKVCompatibilityError(
            f"MHSP n_layers={hdr.n_layers} != model layers {len(model_layers)}"
        )

    if model is not None:
        raw_args = getattr(model, "args", None)
        text_args = getattr(raw_args, "text", None) or raw_args
        if text_args is not None:
            for attr, exp in (
                ("hidden_size", hdr.hidden),
                ("vocab_size", hdr.vocab),
                ("hc_count", hdr.hc),
                ("ple_conv_kernel_size", hdr.ple_conv_k),
                ("ngram_size", hdr.ple_ngram),
            ):
                val = getattr(text_args, attr, None)
                if val is not None and int(val) != exp:
                    raise MongrelKVCompatibilityError(
                        f"MHSP {attr}={exp} mismatches model {val}"
                    )

    ple_cache_indices = [
        i
        for i, c in enumerate(cache)
        if isinstance(c, ArraysCache) and len(c.cache) >= 4
    ]
    if ple_cache_indices and ple_cache_indices != [hdr.ple_index]:
        raise MongrelKVCompatibilityError(
            f"MHSP ple_index={hdr.ple_index} mismatches cache PLE layer(s) {ple_cache_indices}"
        )

    resolved_ple_eos = ple_eos_token_id
    if model_layers is not None:
        model_ple_indices = [
            i
            for i, ml in enumerate(model_layers)
            if getattr(ml, "ple", None) is not None
        ]
        if model_ple_indices:
            if model_ple_indices != [hdr.ple_index]:
                raise MongrelKVCompatibilityError(
                    f"MHSP ple_index={hdr.ple_index} mismatches model PLE layer(s) {model_ple_indices}"
                )
            ple_cache = cache[hdr.ple_index]
            if not isinstance(ple_cache, ArraysCache) or len(ple_cache.cache) < 4:
                raise MongrelKVCompatibilityError(
                    f"MHSP PLE layer {hdr.ple_index} requires ArraysCache(size>=4)"
                )
            ple_mod = model_layers[hdr.ple_index].ple
            if int(getattr(ple_mod, "d", hdr.hidden)) != hdr.hidden:
                raise MongrelKVCompatibilityError(
                    f"MHSP hidden={hdr.hidden} mismatches model PLE d={ple_mod.d}"
                )
            if int(getattr(ple_mod, "hc", hdr.hc)) != hdr.hc:
                raise MongrelKVCompatibilityError(
                    f"MHSP hc={hdr.hc} mismatches model PLE hc={ple_mod.hc}"
                )
            exp_conv_len = (hdr.ple_conv_k - 1) * hdr.ple_ngram
            if (
                int(getattr(ple_mod, "short_conv_state_len", exp_conv_len))
                != exp_conv_len
            ):
                raise MongrelKVCompatibilityError(
                    f"MHSP PLE conv length {exp_conv_len} mismatches model {ple_mod.short_conv_state_len}"
                )
            if hasattr(ple_mod, "ple_embedding"):
                if (
                    int(getattr(ple_mod.ple_embedding, "ngram_size", hdr.ple_ngram))
                    != hdr.ple_ngram
                ):
                    raise MongrelKVCompatibilityError(
                        f"MHSP ple_ngram={hdr.ple_ngram} mismatches model {ple_mod.ple_embedding.ngram_size}"
                    )
                model_eos = int(ple_mod.ple_embedding.eos_token_id)
                if resolved_ple_eos is None:
                    resolved_ple_eos = model_eos
                elif resolved_ple_eos != model_eos:
                    raise MongrelKVCompatibilityError(
                        f"ple_eos_token_id ({resolved_ple_eos}) != model PLE eos_token_id ({model_eos})"
                    )
    if resolved_ple_eos is None:
        resolved_ple_eos = 0

    staged_qsa: List[
        Tuple[int, mx.array, mx.array, Optional[Tuple[mx.array, mx.array]]]
    ] = []
    staged_gdn: List[
        Tuple[
            int,
            mx.array,
            mx.array,
            Optional[mx.array],
            Optional[mx.array],
        ]
    ] = []
    check_list_mhsp: List[mx.array] = []
    bool_checks_mhsp: List[mx.array] = []
    mtp_kv_present = False
    ple_hydrated = False

    if (
        hydrated_entry is not None
        and hydrated_entry.mhsp_qsa is not None
        and hydrated_entry.mhsp_gdn is not None
    ):
        for lid, k_mx, v_mx, idx_pair in hydrated_entry.mhsp_qsa:
            target = cache[lid]
            if isinstance(target, CacheList):
                if len(target.caches) < 2 or not (
                    isinstance(target[0], KVCache) and isinstance(target[1], KVCache)
                ):
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} CacheList must hold (KVCache, KVCache)"
                    )
                if not target[0].empty() or not target[1].empty():
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} target cache must be empty before hydration"
                    )
                if idx_pair is None:
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} missing indexer state required by CacheList(KVCache, KVCache)"
                    )
            elif isinstance(target, KVCache) and not isinstance(
                target, RotatingKVCache
            ):
                if not target.empty():
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} target KVCache must be empty before hydration"
                    )
            else:
                raise MongrelKVCompatibilityError(
                    f"MHSP QSA layer {lid} requires CacheList or KVCache, got {type(target).__name__}"
                )
            staged_qsa.append((lid, k_mx, v_mx, idx_pair))
        for lid, conv_mx, state_mx, ple_conv_mx, ple_tok_mx in hydrated_entry.mhsp_gdn:
            target = cache[lid]
            if not isinstance(target, ArraysCache) or len(target.cache) < 2:
                raise MongrelKVCompatibilityError(
                    f"MHSP GDN layer {lid} requires ArraysCache(size>=2), got {type(target).__name__}"
                )
            if not target.empty():
                raise MongrelKVCompatibilityError(
                    f"MHSP GDN layer {lid} target ArraysCache must be empty before hydration"
                )
            if lid == hdr.ple_index and len(target.cache) >= 4:
                ple_hydrated = True
            staged_gdn.append((lid, conv_mx, state_mx, ple_conv_mx, ple_tok_mx))
        if ple_cache_indices and not ple_hydrated:
            raise MongrelKVCompatibilityError(
                f"MHSP did not populate model PLE layer {hdr.ple_index}"
            )
        mtp_kv_present = hydrated_entry.mhsp_mtp_kv_present
        last_h_nextn_mx = hydrated_entry.mhsp_last_h_nextn
    else:
        seen_mhsp_lids: set = set()
        seen_mtp = False
        for layer in page.layers:
            row = layer.row
            if row.layer_type == MHSP_LAYER_TYPE_MTP:
                if seen_mtp:
                    raise MongrelKVCompatibilityError("Duplicate MHSP MTP layer row")
                seen_mtp = True
                mtp_kv_present = layer.k_bytes is not None
                continue
            lid = row.layer_id
            if lid < 0 or lid >= len(cache):
                raise MongrelKVCompatibilityError(
                    f"MHSP layer_id {lid} out of range for cache length {len(cache)}"
                )
            if lid in seen_mhsp_lids:
                raise MongrelKVCompatibilityError(f"Duplicate MHSP layer_id {lid}")
            seen_mhsp_lids.add(lid)
            target = cache[lid]
            if row.layer_type == MHSP_LAYER_TYPE_QSA:
                if isinstance(target, CacheList):
                    if len(target.caches) < 2 or not (
                        isinstance(target[0], KVCache)
                        and isinstance(target[1], KVCache)
                    ):
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} CacheList must hold (KVCache, KVCache)"
                        )
                    if not target[0].empty() or not target[1].empty():
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} target cache must be empty before hydration"
                        )
                    has_idx_cache = True
                elif isinstance(target, KVCache) and not isinstance(
                    target, RotatingKVCache
                ):
                    if not target.empty():
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} target KVCache must be empty before hydration"
                        )
                    has_idx_cache = False
                else:
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} requires CacheList or KVCache, got {type(target).__name__}"
                    )

                if model_layers is not None:
                    attn = getattr(model_layers[lid], "self_attn", None)
                    if attn is None:
                        raise MongrelKVCompatibilityError(
                            f"Model layer {lid} is not a QSA attention layer"
                        )
                    if (
                        int(attn.n_kv_heads) != hdr.n_kv_heads
                        or int(attn.head_dim) != hdr.head_dim
                    ):
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} KV geometry mismatches model"
                        )
                    idx_mod = getattr(attn, "indexer", None)
                    if idx_mod is not None:
                        if int(idx_mod.head_dim) != hdr.idx_hd:
                            raise MongrelKVCompatibilityError(
                                f"MHSP QSA layer {lid} indexer head_dim={hdr.idx_hd} != model {idx_mod.head_dim}"
                            )
                        if int(idx_mod.compress_ratio) != hdr.idx_kpool:
                            raise MongrelKVCompatibilityError(
                                f"MHSP QSA layer {lid} idx_kpool={hdr.idx_kpool} != model {idx_mod.compress_ratio}"
                            )
                        if row.pool_stride != int(idx_mod.compress_ratio):
                            raise MongrelKVCompatibilityError(
                                f"MHSP QSA layer {lid} pool_stride={row.pool_stride} != model {idx_mod.compress_ratio}"
                            )

                if layer.k_bytes is None or layer.v_bytes is None:
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} missing KV payload"
                    )
                kv_shape = (n_pos, hdr.n_kv_heads, hdr.head_dim)
                k_mx, k_chk = _stage_hybrid_kv_mx(
                    layer.k_bytes,
                    hdr.kv_type,
                    kv_shape,
                    dtype,
                    bool_checks=bool_checks_mhsp,
                )
                v_mx, v_chk = _stage_hybrid_kv_mx(
                    layer.v_bytes,
                    hdr.kv_type,
                    kv_shape,
                    dtype,
                    bool_checks=bool_checks_mhsp,
                )
                if k_chk:
                    check_list_mhsp.append(k_mx)
                if v_chk:
                    check_list_mhsp.append(v_mx)

                idx_pair: Optional[Tuple[mx.array, mx.array]] = None
                if has_idx_cache:
                    if layer.indexer is None:
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} missing indexer state required by CacheList(KVCache, KVCache)"
                        )
                    if row.pool_stride > MHSP_INDEXER_RING_ENTRIES:
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} pool_stride={row.pool_stride} exceeds ring capacity {MHSP_INDEXER_RING_ENTRIES}"
                        )
                    raw_k_buf = np.zeros((1, 1, n_pos, hdr.idx_hd), dtype=np.float32)
                    ring_start = max(0, n_pos - MHSP_INDEXER_RING_ENTRIES)
                    if ring_start < n_pos:
                        ring_pos = np.arange(ring_start, n_pos, dtype=np.int64)
                        raw_k_buf[0, 0, ring_start:n_pos, :] = layer.indexer.ring[
                            ring_pos & (MHSP_INDEXER_RING_ENTRIES - 1)
                        ]
                    blk_v_buf = np.zeros((1, 1, n_pos, hdr.idx_hd), dtype=np.float32)
                    if row.n_pool > 0:
                        end_rows = (
                            np.arange(1, row.n_pool + 1, dtype=np.int64)
                            * row.pool_stride
                            - 1
                        )
                        blk_v_buf[0, 0, end_rows, :] = layer.indexer.pooled_keys[
                            : row.n_pool
                        ]
                    idx_pair = (
                        _cast_mx_lazy(raw_k_buf, dtype),
                        _cast_mx_lazy(blk_v_buf, dtype),
                    )
                    check_list_mhsp.extend(idx_pair)
                staged_qsa.append((lid, k_mx, v_mx, idx_pair))

            elif row.layer_type == MHSP_LAYER_TYPE_GDN:
                if not isinstance(target, ArraysCache) or len(target.cache) < 2:
                    raise MongrelKVCompatibilityError(
                        f"MHSP GDN layer {lid} requires ArraysCache(size>=2), got {type(target).__name__}"
                    )
                if not target.empty():
                    raise MongrelKVCompatibilityError(
                        f"MHSP GDN layer {lid} target ArraysCache must be empty before hydration"
                    )
                if model_layers is not None:
                    lin = getattr(model_layers[lid], "linear_attn", None)
                    if lin is None:
                        raise MongrelKVCompatibilityError(
                            f"Model layer {lid} is not a GatedDeltaNet linear_attention layer"
                        )
                    if (
                        int(lin.n_k) != hdr.gdn_nk
                        or int(lin.n_v) != hdr.gdn_nv
                        or int(lin.dk) != hdr.gdn_dk
                        or int(lin.dv) != hdr.gdn_dv
                        or int(lin.conv_kernel_size) != hdr.gdn_dconv
                    ):
                        raise MongrelKVCompatibilityError(
                            f"MHSP GDN layer {lid} geometry mismatches model"
                        )
                if (
                    layer.gdn is None
                    or layer.gdn.conv_state is None
                    or (
                        layer.gdn.state is None
                        and layer.gdn.raw_state_bytes is None
                    )
                ):
                    raise MongrelKVCompatibilityError(
                        f"MHSP GDN layer {lid} missing conv_state or recurrent state"
                    )
                conv_mx = _cast_mx_lazy(layer.gdn.conv_state[None, ...], dtype)
                check_list_mhsp.append(conv_mx)
                if layer.gdn.raw_state_bytes is not None:
                    state_mx = _stage_recurrent_state_mx(
                        layer.gdn.raw_state_bytes,
                        (hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk),
                        page.recurrent_quant,
                        bool_checks=bool_checks_mhsp,
                    )
                else:
                    assert layer.gdn.state is not None
                    state_mx = mx.array(layer.gdn.state[None, ...], dtype=mx.float32)

                ple_conv_mx = None
                ple_tok_mx = None
                if lid == hdr.ple_index and len(target.cache) >= 4:
                    ple_len = (hdr.ple_conv_k - 1) * hdr.ple_ngram
                    ple_dim = hdr.hc * hdr.hidden
                    ple_conv_mx = _cast_mx_lazy(
                        page.ple_conv.reshape(1, ple_len, ple_dim), dtype
                    )
                    check_list_mhsp.append(ple_conv_mx)
                    hist_need = max(0, hdr.ple_ngram - 1)
                    if hist_need > 0:
                        tail = page.tok_hist[-hist_need:].tolist()
                        if len(tail) < hist_need:
                            tail = [resolved_ple_eos] * (hist_need - len(tail)) + tail
                        xored = [int(t) ^ int(resolved_ple_eos) for t in tail]
                        ple_tok_mx = mx.array([xored], dtype=mx.int32)
                    ple_hydrated = True
                staged_gdn.append((lid, conv_mx, state_mx, ple_conv_mx, ple_tok_mx))

        if ple_cache_indices and not ple_hydrated:
            raise MongrelKVCompatibilityError(
                f"MHSP did not populate model PLE layer {hdr.ple_index}"
            )

        last_h_nextn_mx = mx.array(page.last_h_nextn, dtype=mx.float32)
        mhsp_arrays: List[mx.array] = [last_h_nextn_mx]
        for _, k_mx, v_mx, idx_pair in staged_qsa:
            mhsp_arrays.extend((k_mx, v_mx))
            if idx_pair is not None:
                mhsp_arrays.extend(idx_pair)
        for _, conv_mx, state_mx, ple_conv_mx, ple_tok_mx in staged_gdn:
            mhsp_arrays.extend((conv_mx, state_mx))
            if ple_conv_mx is not None:
                mhsp_arrays.append(ple_conv_mx)
            if ple_tok_mx is not None:
                mhsp_arrays.append(ple_tok_mx)
        _eval_and_verify_mx_finite(
            bool_checks_mhsp, mhsp_arrays, dtype, check_arrays=check_list_mhsp
        )
        if hydrated_cache_store is not None:
            pcache, hkey = hydrated_cache_store
            entry = _HydratedMlxPage(
                format=f"mhsp_v{page.envelope.version}",
                n_tokens=n_pos,
                memory_bytes=256 + _estimate_mlx_arrays_bytes(mhsp_arrays),
                mhsp_qsa=tuple(staged_qsa),
                mhsp_gdn=tuple(staged_gdn),
                mhsp_mtp_kv_present=mtp_kv_present,
                mhsp_last_h_nextn=last_h_nextn_mx,
                mhsp_meta={
                    "recurrent_quant": page.recurrent_quant.label,
                    "kv_type": "f16" if hdr.kv_type == Qwen4KvType.F16 else "q8_0",
                    "ple_index": hdr.ple_index,
                },
            )
            pcache.hydrated_cache.put(hkey, entry, entry.memory_bytes)

    # Phase 2 transactional commit with per-entry try/except rollback (F2).
    saved_qsa = []
    for lid, _, _, idx_pair in staged_qsa:
        target = cache[lid]
        if isinstance(target, CacheList):
            saved_qsa.append(
                (
                    target[0],
                    target[0].keys,
                    target[0].values,
                    target[0].offset,
                    getattr(target[0], "_idx", None),
                )
            )
            if idx_pair is not None:
                saved_qsa.append(
                    (
                        target[1],
                        target[1].keys,
                        target[1].values,
                        target[1].offset,
                        getattr(target[1], "_idx", None),
                    )
                )
        else:
            saved_qsa.append(
                (
                    target,
                    target.keys,
                    target.values,
                    target.offset,
                    getattr(target, "_idx", None),
                )
            )
    saved_gdn = [(cache[lid], list(cache[lid].cache)) for lid, _, _, _, _ in staged_gdn]
    try:
        for lid, k_mx, v_mx, idx_pair in staged_qsa:
            target = cache[lid]
            if isinstance(target, CacheList):
                target[0].update_and_fetch(k_mx, v_mx)
                if idx_pair is not None:
                    target[1].update_and_fetch(idx_pair[0], idx_pair[1])
            else:
                target.update_and_fetch(k_mx, v_mx)
        for lid, conv_mx, state_mx, ple_conv_mx, ple_tok_mx in staged_gdn:
            target = cache[lid]
            target[0] = conv_mx
            target[1] = state_mx
            if ple_conv_mx is not None:
                target[2] = ple_conv_mx
            if ple_tok_mx is not None:
                target[3] = ple_tok_mx
    except Exception:
        _rollback_kv_entries(saved_qsa)
        _rollback_array_entries(saved_gdn)
        raise

    return MongrelKVHydrationResult(
        format=f"mhsp_v{page.envelope.version}",
        n_tokens=n_pos,
        pos_offset=0,
        populated_layers=tuple(lid for lid, _, _, _ in staged_qsa),
        recurrent_layers=tuple(lid for lid, _, _, _, _ in staged_gdn),
        mtp_kv_present=mtp_kv_present,
        last_h_nextn=last_h_nextn_mx,
        extra_metadata={
            "recurrent_quant": page.recurrent_quant.label,
            "kv_type": "f16" if hdr.kv_type == Qwen4KvType.F16 else "q8_0",
            "ple_index": hdr.ple_index,
            "hydrated_cache_hit": hydrated_entry is not None,
        },
    )


def _hydrate_chsp(
    model: Optional[Any],
    cache: List[Any],
    page: CascadeStatePage,
    *,
    pos_offset: int,
    dtype: mx.Dtype,
    hydrated_entry: Optional[_HydratedMlxPage] = None,
    hydrated_cache_store: Optional[Tuple[MongrelKVPageCache, Any]] = None,
) -> MongrelKVHydrationResult:
    if _is_looped_model(model):
        raise MongrelKVCompatibilityError(
            "CHSP hydration is unsupported for looped/recurrent-depth models"
        )
    if pos_offset != 0:
        raise MongrelKVCompatibilityError(
            "CHSP hybrid-state pages are full prefix snapshots and require pos_offset == 0"
        )
    if hydrated_entry is None and not page.tensors_decoded:
        raise MongrelKVValidationError(
            "Cannot hydrate metadata-only CHSP page without decoded tensors or raw_blob"
        )
    hdr = page.header
    n_pos = page.envelope.n_pos
    expected_entries = hdr.n_mamba + hdr.n_attn
    if len(cache) != expected_entries:
        raise MongrelKVCompatibilityError(
            f"CHSP expects {expected_entries} cache entries ({hdr.n_mamba} Mamba + {hdr.n_attn} Attn), got {len(cache)}"
        )

    pattern_slots: List[str] = []
    if hdr.layer_pattern:
        try:
            pat_str = hdr.layer_pattern.decode("ascii")
        except UnicodeDecodeError as exc:
            raise MongrelKVValidationError(
                "CHSP layer_pattern must be valid ASCII"
            ) from exc
        for ch in pat_str:
            if ch == "M":
                pattern_slots.append("M")
            elif ch in ("*", "A"):
                pattern_slots.append("*")
            elif ch in ("E", "-"):
                continue
            else:
                raise MongrelKVValidationError(
                    f"CHSP layer_pattern contains unsupported char {ch!r}"
                )
        if len(pattern_slots) != expected_entries:
            raise MongrelKVCompatibilityError(
                f"CHSP layer_pattern has {len(pattern_slots)} stateful layers != n_mamba+n_attn ({expected_entries})"
            )

    if model is not None:
        args = getattr(model, "args", None)
        if args is not None:
            checks = [
                ("mamba_num_heads", hdr.ssm_n_heads),
                ("mamba_head_dim", hdr.ssm_head_dim),
                ("ssm_state_size", hdr.ssm_state_size),
                ("conv_kernel", hdr.ssm_conv_kernel),
                ("n_groups", hdr.ssm_n_groups),
                ("num_key_value_heads", hdr.n_kv_heads),
            ]
            for attr, exp in checks:
                val = getattr(args, attr, None)
                if val is not None and int(val) != exp:
                    raise MongrelKVCompatibilityError(
                        f"CHSP {attr}={exp} mismatches model {val}"
                    )
            m_hd = getattr(args, "head_dim", None)
            if m_hd is None and getattr(args, "num_attention_heads", None):
                m_hd = int(args.hidden_size) // int(args.num_attention_heads)
            if m_hd is not None and int(m_hd) != hdr.head_dim:
                raise MongrelKVCompatibilityError(
                    f"CHSP head_dim={hdr.head_dim} mismatches model {m_hd}"
                )

    staged_mamba: List[Tuple[int, mx.array, mx.array]] = []
    staged_attn: List[Tuple[int, mx.array, mx.array]] = []
    check_list_chsp: List[mx.array] = []
    bool_checks_chsp: List[mx.array] = []

    if (
        hydrated_entry is not None
        and hydrated_entry.chsp_mamba is not None
        and hydrated_entry.chsp_attn is not None
    ):
        for c_idx, conv_mx, ssm_mx in hydrated_entry.chsp_mamba:
            target = cache[c_idx]
            if not isinstance(target, ArraysCache) or len(target.cache) < 2:
                raise MongrelKVCompatibilityError(
                    f"CHSP cache[{c_idx}] ArraysCache requires size >= 2"
                )
            if not target.empty():
                raise MongrelKVCompatibilityError(
                    f"CHSP cache[{c_idx}] ArraysCache must be empty before hydration"
                )
            staged_mamba.append((c_idx, conv_mx, ssm_mx))
        for c_idx, k_mx, v_mx in hydrated_entry.chsp_attn:
            target = cache[c_idx]
            if not isinstance(target, KVCache) or isinstance(target, RotatingKVCache):
                raise MongrelKVCompatibilityError(
                    f"CHSP cache[{c_idx}] requires KVCache"
                )
            if not target.empty():
                raise MongrelKVCompatibilityError(
                    f"CHSP cache[{c_idx}] KVCache must be empty before hydration"
                )
            staged_attn.append((c_idx, k_mx, v_mx))
        last_hidden_mx = hydrated_entry.chsp_last_hidden
    else:
        mamba_idx = 0
        attn_idx = 0
        for c_idx, target in enumerate(cache):
            expected_slot = pattern_slots[c_idx] if pattern_slots else None
            if isinstance(target, ArraysCache):
                if expected_slot is not None and expected_slot != "M":
                    raise MongrelKVCompatibilityError(
                        f"CHSP cache[{c_idx}] is ArraysCache but layer_pattern expects attention"
                    )
                if len(target.cache) < 2:
                    raise MongrelKVCompatibilityError(
                        f"CHSP cache[{c_idx}] ArraysCache requires size >= 2"
                    )
                if not target.empty():
                    raise MongrelKVCompatibilityError(
                        f"CHSP cache[{c_idx}] ArraysCache must be empty before hydration"
                    )
                if mamba_idx >= hdr.n_mamba:
                    raise MongrelKVCompatibilityError(
                        f"Model cache has more ArraysCache entries than CHSP n_mamba={hdr.n_mamba}"
                    )
                mlayer = page.mamba_layers[mamba_idx]
                conv_mx = _cast_mx_lazy(mlayer.conv_state[None, ...], dtype)
                check_list_chsp.append(conv_mx)
                if mlayer.raw_state_bytes is not None:
                    ssm_mx = _stage_recurrent_state_mx(
                        mlayer.raw_state_bytes,
                        (hdr.ssm_n_heads, hdr.ssm_head_dim, hdr.ssm_state_size),
                        page.recurrent_quant,
                        bool_checks=bool_checks_chsp,
                    )
                else:
                    assert mlayer.ssm_state is not None
                    ssm_mx = mx.array(mlayer.ssm_state[None, ...], dtype=mx.float32)
                staged_mamba.append((c_idx, conv_mx, ssm_mx))
                mamba_idx += 1
            elif isinstance(target, KVCache) and not isinstance(
                target, RotatingKVCache
            ):
                if expected_slot is not None and expected_slot != "*":
                    raise MongrelKVCompatibilityError(
                        f"CHSP cache[{c_idx}] is KVCache but layer_pattern expects Mamba"
                    )
                if not target.empty():
                    raise MongrelKVCompatibilityError(
                        f"CHSP cache[{c_idx}] KVCache must be empty before hydration"
                    )
                if attn_idx >= hdr.n_attn:
                    raise MongrelKVCompatibilityError(
                        f"Model cache has more KVCache entries than CHSP n_attn={hdr.n_attn}"
                    )
                alayer = page.attn_layers[attn_idx]
                kv_shape = (n_pos, hdr.n_kv_heads, hdr.head_dim)
                k_mx, k_chk = _stage_hybrid_kv_mx(
                    alayer.k_bytes,
                    hdr.kv_type,
                    kv_shape,
                    dtype,
                    bool_checks=bool_checks_chsp,
                )
                v_mx, v_chk = _stage_hybrid_kv_mx(
                    alayer.v_bytes,
                    hdr.kv_type,
                    kv_shape,
                    dtype,
                    bool_checks=bool_checks_chsp,
                )
                if k_chk:
                    check_list_chsp.append(k_mx)
                if v_chk:
                    check_list_chsp.append(v_mx)
                staged_attn.append((c_idx, k_mx, v_mx))
                attn_idx += 1
            else:
                raise MongrelKVCompatibilityError(
                    f"CHSP cache[{c_idx}] unsupported cache type {type(target).__name__}"
                )

        if mamba_idx != hdr.n_mamba or attn_idx != hdr.n_attn:
            raise MongrelKVCompatibilityError(
                f"CHSP slot count mismatch: hydrated ({mamba_idx} Mamba, {attn_idx} Attn), "
                f"expected ({hdr.n_mamba}, {hdr.n_attn})"
            )

        last_hidden_mx = mx.array(page.last_hidden, dtype=mx.float32)
        chsp_arrays: List[mx.array] = [last_hidden_mx]
        for _, conv_mx, ssm_mx in staged_mamba:
            chsp_arrays.extend((conv_mx, ssm_mx))
        for _, k_mx, v_mx in staged_attn:
            chsp_arrays.extend((k_mx, v_mx))
        _eval_and_verify_mx_finite(
            bool_checks_chsp, chsp_arrays, dtype, check_arrays=check_list_chsp
        )
        if hydrated_cache_store is not None:
            pcache, hkey = hydrated_cache_store
            entry = _HydratedMlxPage(
                format=f"chsp_v{page.envelope.version}",
                n_tokens=n_pos,
                memory_bytes=256 + _estimate_mlx_arrays_bytes(chsp_arrays),
                chsp_mamba=tuple(staged_mamba),
                chsp_attn=tuple(staged_attn),
                chsp_last_hidden=last_hidden_mx,
                chsp_meta={
                    "recurrent_quant": page.recurrent_quant.label,
                    "kv_type": "f16" if hdr.kv_type == CascadeKvType.F16 else "q8_0",
                    "position_contract": hdr.position_contract.decode(
                        "utf-8", errors="replace"
                    ),
                },
            )
            pcache.hydrated_cache.put(hkey, entry, entry.memory_bytes)

    # Phase 2 transactional commit with per-entry try/except rollback (F2).
    saved_mamba = [
        (cache[c_idx], list(cache[c_idx].cache)) for c_idx, _, _ in staged_mamba
    ]
    saved_attn = [
        (
            cache[c_idx],
            cache[c_idx].keys,
            cache[c_idx].values,
            cache[c_idx].offset,
            getattr(cache[c_idx], "_idx", None),
        )
        for c_idx, _, _ in staged_attn
    ]
    try:
        for c_idx, conv_mx, ssm_mx in staged_mamba:
            cache[c_idx][0] = conv_mx
            cache[c_idx][1] = ssm_mx
        for c_idx, k_mx, v_mx in staged_attn:
            cache[c_idx].update_and_fetch(k_mx, v_mx)
    except Exception:
        _rollback_array_entries(saved_mamba)
        _rollback_kv_entries(saved_attn)
        raise

    return MongrelKVHydrationResult(
        format=f"chsp_v{page.envelope.version}",
        n_tokens=n_pos,
        pos_offset=0,
        populated_layers=tuple(c_idx for c_idx, _, _ in staged_attn),
        recurrent_layers=tuple(c_idx for c_idx, _, _ in staged_mamba),
        last_hidden=last_hidden_mx,
        extra_metadata={
            "recurrent_quant": page.recurrent_quant.label,
            "kv_type": "f16" if hdr.kv_type == CascadeKvType.F16 else "q8_0",
            "position_contract": hdr.position_contract.decode(
                "utf-8", errors="replace"
            ),
            "hydrated_cache_hit": hydrated_entry is not None,
        },
    )


def _resolve_captured_token_origin(
    page: Union[ParsedPage, LoadedMongrelKVPage],
    explicit_origin: Optional[int],
) -> int:
    manifest_origin: Optional[int] = None
    if isinstance(page, LoadedMongrelKVPage) and isinstance(page.manifest, Mapping):
        raw_orig = page.manifest.get("captured_token_origin")
        if raw_orig is not None:
            if (
                isinstance(raw_orig, bool)
                or not isinstance(raw_orig, int)
                or raw_orig < 0
            ):
                raise MongrelKVValidationError(
                    f"manifest.captured_token_origin must be integer >= 0, got {raw_orig!r}"
                )
            manifest_origin = raw_orig
    if explicit_origin is not None:
        if (
            isinstance(explicit_origin, bool)
            or not isinstance(explicit_origin, int)
            or explicit_origin < 0
        ):
            raise MongrelKVValidationError(
                f"captured_token_origin must be integer >= 0, got {explicit_origin!r}"
            )
        if manifest_origin is not None and manifest_origin != explicit_origin:
            raise MongrelKVCompatibilityError(
                f"Explicit captured_token_origin ({explicit_origin}) conflicts with manifest ({manifest_origin})"
            )
        return explicit_origin
    return manifest_origin if manifest_origin is not None else 0


def hydrate_prompt_cache(
    model: Optional[Any],
    cache: List[Any],
    page: Union[ParsedPage, LoadedMongrelKVPage],
    *,
    pos_offset: int = 0,
    captured_token_origin: Optional[int] = None,
    dtype: Optional[mx.Dtype] = None,
    rope_dim: Optional[int] = None,
    rope_base: Optional[float] = None,
    rope_type: Optional[str] = None,
    ple_eos_token_id: Optional[int] = None,
    allow_partial_layer_type_mismatch: bool = False,
    _allow_verified_prefilled_swa: bool = False,
    page_cache: Optional[MongrelKVPageCache] = None,
    raw_blob: Optional[bytes] = None,
    raw_blob_loader: Optional[Callable[[], bytes]] = None,
    tenant_id: str = "",
    policy_digest: str = "",
    model_key: Any = None,
    strict_bolt_geometry: bool = False,
    max_blob_bytes: Optional[int] = None,
    max_decoded_bytes: Optional[int] = None,
) -> MongrelKVHydrationResult:
    """Hydrate a validated `.mkkv`, `MHSP`, or `CHSP` page into native mlx_lm caches."""
    resolved_dtype = _infer_model_dtype(model) if dtype is None else dtype
    origin = _resolve_captured_token_origin(page, captured_token_origin)
    inner = page.page if isinstance(page, LoadedMongrelKVPage) else page

    hydrated_entry: Optional[_HydratedMlxPage] = None
    hydrated_store: Optional[Tuple[MongrelKVPageCache, Any]] = None
    if page_cache is not None and isinstance(page, LoadedMongrelKVPage):
        delta_pos = pos_offset - origin
        rope_key = (
            (delta_pos, rope_dim, rope_base, rope_type)
            if isinstance(inner, MongrelKVPage)
            else None
        )
        m_id = (
            model_key
            if model_key is not None
            else (id(model) if model is not None else None)
        )
        hkey = (
            tenant_id,
            page.sha256,
            page.crc32,
            inner.magic,
            policy_digest,
            page_cache.hydrated_generation,
            m_id,
            str(resolved_dtype),
            rope_key,
            ple_eos_token_id if isinstance(inner, Qwen4StatePage) else None,
        )
        hydrated_entry = page_cache.hydrated_cache.get(hkey)
        if hydrated_entry is not None:
            page_cache.stats["hydrated_hits"] += 1
        else:
            page_cache.stats["hydrated_misses"] += 1
            hydrated_store = (page_cache, hkey)

    if hydrated_entry is None:
        if (
            isinstance(inner, (Qwen4StatePage, CascadeStatePage))
            and not inner.tensors_decoded
        ):
            blob_bytes = raw_blob
            if blob_bytes is None and raw_blob_loader is not None:
                blob_bytes = raw_blob_loader()
            if blob_bytes is not None:
                inner = parse_mongrelkv_page(
                    blob_bytes,
                    strict_bolt_geometry=strict_bolt_geometry,
                    decode_tensors=True,
                    decode_recurrent_states=False,
                    validate_numeric=False,
                    max_blob_bytes=max_blob_bytes,
                    max_decoded_bytes=max_decoded_bytes,
                )
        elif isinstance(inner, MongrelKVPage) and any(
            lv._k is None and lv._k_bf16_u16 is None and lv.k_data is None
            for lv in inner.layers
        ):
            blob_bytes = raw_blob
            if blob_bytes is None and raw_blob_loader is not None:
                blob_bytes = raw_blob_loader()
            if blob_bytes is not None:
                inner = parse_mongrelkv_page(
                    blob_bytes,
                    strict_bolt_geometry=strict_bolt_geometry,
                    decode_tensors=False,
                    decode_recurrent_states=False,
                    validate_numeric=False,
                    max_blob_bytes=max_blob_bytes,
                    max_decoded_bytes=max_decoded_bytes,
                )

    if isinstance(inner, MongrelKVPage):
        return _hydrate_mkkv(
            model,
            cache,
            inner,
            pos_offset=pos_offset,
            captured_token_origin=origin,
            dtype=resolved_dtype,
            rope_dim=rope_dim,
            rope_base=rope_base,
            rope_type=rope_type,
            allow_partial_layer_type_mismatch=allow_partial_layer_type_mismatch,
            allow_verified_prefilled_swa=_allow_verified_prefilled_swa,
            hydrated_entry=hydrated_entry,
            hydrated_cache_store=hydrated_store,
        )
    if origin != 0:
        raise MongrelKVCompatibilityError(
            f"Hybrid state pages require captured_token_origin == 0, got {origin}"
        )
    if isinstance(inner, Qwen4StatePage):
        return _hydrate_mhsp(
            model,
            cache,
            inner,
            pos_offset=pos_offset,
            dtype=resolved_dtype,
            ple_eos_token_id=ple_eos_token_id,
            hydrated_entry=hydrated_entry,
            hydrated_cache_store=hydrated_store,
        )
    if isinstance(inner, CascadeStatePage):
        return _hydrate_chsp(
            model,
            cache,
            inner,
            pos_offset=pos_offset,
            dtype=resolved_dtype,
            hydrated_entry=hydrated_entry,
            hydrated_cache_store=hydrated_store,
        )
    raise MongrelKVValidationError(f"Unsupported page type {type(inner).__name__}")


def prepare_and_hydrate_prompt_cache(
    model: Any,
    prompt_tokens: Sequence[int],
    page: Union[ParsedPage, LoadedMongrelKVPage],
    *,
    pos_offset: int = 0,
    captured_token_origin: Optional[int] = None,
    max_kv_size: Optional[int] = None,
    input_embeddings: Optional[mx.array] = None,
    prefill_step_size: int = 2048,
    dtype: Optional[mx.Dtype] = None,
    rope_dim: Optional[int] = None,
    rope_base: Optional[float] = None,
    rope_type: Optional[str] = None,
    ple_eos_token_id: Optional[int] = None,
    prompt_cache: Optional[List[Any]] = None,
    page_cache: Optional[MongrelKVPageCache] = None,
    raw_blob: Optional[bytes] = None,
    raw_blob_loader: Optional[Callable[[], bytes]] = None,
    tenant_id: str = "",
    policy_digest: str = "",
    model_key: Any = None,
    strict_bolt_geometry: bool = False,
    max_blob_bytes: Optional[int] = None,
    max_decoded_bytes: Optional[int] = None,
) -> Tuple[List[Any], List[int], MongrelKVHydrationResult]:
    """Allocate (or reuse) a cache, optionally prefill `prompt_tokens[:pos_offset]`, and hydrate."""
    if (
        isinstance(pos_offset, bool)
        or not isinstance(pos_offset, int)
        or pos_offset < 0
    ):
        raise MongrelKVValidationError(
            f"pos_offset must be an integer >= 0, got {pos_offset!r}"
        )
    origin = _resolve_captured_token_origin(page, captured_token_origin)
    delta_pos = pos_offset - origin
    inner = page.page if isinstance(page, LoadedMongrelKVPage) else page
    tokens = [int(t) for t in prompt_tokens]
    if pos_offset > 0 or delta_pos != 0:
        if not isinstance(inner, MongrelKVPage):
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset or captured_token_origin is only supported for global-only .mkkv pages"
            )
        if inner.has_local_layers:
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset or RoPE delta is unsupported for MKKV scopes containing local SWA layers"
            )
        if input_embeddings is not None:
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset or RoPE delta is not supported with multimodal input_embeddings"
            )
    if pos_offset > 0 and len(tokens) <= pos_offset:
        raise MongrelKVValidationError(
            f"Prompt token length ({len(tokens)}) must exceed pos_offset ({pos_offset}) "
            "to leave at least 1 continuation token"
        )

    cache = (
        prompt_cache
        if prompt_cache is not None
        else make_prompt_cache(model, max_kv_size=max_kv_size)
    )
    existing_off = (
        int(cache[0].offset)
        if (prompt_cache is not None and cache and hasattr(cache[0], "offset"))
        else 0
    )
    if pos_offset > existing_off:
        step = max(1, int(prefill_step_size))
        prefix = tokens[existing_off:pos_offset]
        y = mx.array(prefix, dtype=mx.int32)
        for start in range(0, len(prefix), step):
            chunk = y[start : start + step]
            model(chunk[None], cache=cache)
            mx.eval([c.state for c in cache])
        continuation = tokens[pos_offset:]
    elif pos_offset > 0:
        continuation = tokens[pos_offset:]
    else:
        continuation = tokens

    hydration = hydrate_prompt_cache(
        model,
        cache,
        page,
        pos_offset=pos_offset,
        captured_token_origin=origin,
        dtype=dtype,
        rope_dim=rope_dim,
        rope_base=rope_base,
        rope_type=rope_type,
        ple_eos_token_id=ple_eos_token_id,
        _allow_verified_prefilled_swa=(pos_offset > 0 and prompt_cache is None),
        page_cache=page_cache,
        raw_blob=raw_blob,
        raw_blob_loader=raw_blob_loader,
        tenant_id=tenant_id,
        policy_digest=policy_digest,
        model_key=model_key,
        strict_bolt_geometry=strict_bolt_geometry,
        max_blob_bytes=max_blob_bytes,
        max_decoded_bytes=max_decoded_bytes,
    )
    return cache, continuation, hydration


# ---------------------------------------------------------------------------
# Live MLX Cache Extraction (Bolt MKKV v1/v2, Qwen4 MHSP v1/v2, Cascade 3 CHSP v1/v2)
# ---------------------------------------------------------------------------


def _stage_kv_entry_f32(entry: Any, layer_id: int) -> Tuple[mx.array, mx.array]:
    if not isinstance(entry, (KVCache, RotatingKVCache)):
        raise MongrelKVCompatibilityError(
            f"Layer {layer_id} expected KVCache for extraction, got {type(entry).__name__}"
        )
    if entry.keys is None or entry.values is None or entry.offset <= 0:
        raise MongrelKVCompatibilityError(
            f"Layer {layer_id} KVCache is empty (offset={entry.offset})"
        )
    n_tok = int(entry.offset)
    if isinstance(entry, RotatingKVCache) and n_tok > int(entry.max_size):
        raise MongrelKVCompatibilityError(
            f"Layer {layer_id} RotatingKVCache has wrapped (offset={n_tok} > max_size={entry.max_size})"
        )
    return (
        entry.keys[:, :, :n_tok, :].astype(mx.float32),
        entry.values[:, :, :n_tok, :].astype(mx.float32),
    )


def _finalize_kv_entry_thd_f32(
    k_slice: mx.array, v_slice: mx.array, layer_id: int
) -> Tuple[np.ndarray, np.ndarray]:
    k_np = np.asarray(k_slice, dtype=np.float32)
    v_np = np.asarray(v_slice, dtype=np.float32)
    if k_np.ndim != 4 or k_np.shape[0] != 1 or k_np.shape != v_np.shape:
        raise MongrelKVCompatibilityError(
            f"Layer {layer_id} K/V cache shape {k_np.shape} invalid for batch-1 extraction"
        )
    k_thd = np.ascontiguousarray(np.transpose(k_np[0], (1, 0, 2)), dtype=np.float32)
    v_thd = np.ascontiguousarray(np.transpose(v_np[0], (1, 0, 2)), dtype=np.float32)
    if not bool(np.all(np.isfinite(k_thd))) or not bool(np.all(np.isfinite(v_thd))):
        raise MongrelKVValidationError(
            f"Layer {layer_id} extracted K/V contains non-finite value"
        )
    return k_thd, v_thd


def _extract_kv_entry_thd_f32(
    entry: Any, layer_id: int
) -> Tuple[np.ndarray, np.ndarray]:
    k_slice, v_slice = _stage_kv_entry_f32(entry, layer_id)
    mx.eval(k_slice, v_slice)
    return _finalize_kv_entry_thd_f32(k_slice, v_slice, layer_id)


def _resolve_ple_eos_token_id(model: Any) -> int:
    raw_args = getattr(model, "args", None)
    for obj in (
        raw_args,
        getattr(raw_args, "text", None),
        getattr(raw_args, "text_config", None),
    ):
        if obj is None:
            continue
        val = (
            obj.get("eos_token_id")
            if isinstance(obj, Mapping)
            else getattr(obj, "eos_token_id", None)
        )
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        if isinstance(val, list) and val and isinstance(val[0], int):
            return val[0]
    return 0


def extract_mkkv_page(
    model: Any,
    cache: Sequence[Any],
    *,
    version: int = 2,
    scope: Optional[str] = None,
    quant: Union[KvQuantKind, str] = KvQuantKind.INT4_G32,
    last_layer_q8: bool = True,
    strict_bolt_geometry: bool = False,
    max_blob_bytes: Optional[int] = None,
) -> bytes:
    """Extract a populated MLX prompt cache into canonical `.mkkv` v1/v2 wire bytes (1 batched mx.eval)."""
    caps = describe_mongrelkv_capabilities(model)
    if not caps.supports_mkkv:
        raise MongrelKVCompatibilityError(
            f"Model arch {caps.arch_family!r} does not support MKKV extraction"
        )
    eff_scope = scope or caps.supported_mkkv_scopes[0]
    if eff_scope == GENERIC_GLOBAL_SCOPE:
        target_lids = caps.global_layers
        if not (1 <= len(target_lids) <= MAX_GENERIC_GLOBAL_LAYERS):
            raise MongrelKVCompatibilityError(
                f"Model global layer count {len(target_lids)} invalid for generic_global"
            )
    elif eff_scope in SCOPE_LAYERS:
        target_lids = SCOPE_LAYERS[eff_scope]
    else:
        raise MongrelKVCompatibilityError(f"Unknown MKKV scope {eff_scope!r}")
    eff_quant = (
        quant if isinstance(quant, KvQuantKind) else KvQuantKind.from_str(str(quant))
    )

    staged_slices: List[Tuple[int, mx.array, mx.array]] = []
    pending_eval: List[mx.array] = []
    for lid in target_lids:
        if lid >= len(cache):
            raise MongrelKVCompatibilityError(
                f"Scope {eff_scope!r} layer {lid} out of range for cache length {len(cache)}"
            )
        k_sl, v_sl = _stage_kv_entry_f32(cache[lid], lid)
        staged_slices.append((lid, k_sl, v_sl))
        pending_eval.extend((k_sl, v_sl))
    if pending_eval:
        mx.eval(*pending_eval)

    layers_kv: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    n_tokens: Optional[int] = None
    n_kv_heads: Optional[int] = None
    for lid, k_sl, v_sl in staged_slices:
        k_thd, v_thd = _finalize_kv_entry_thd_f32(k_sl, v_sl, lid)
        t_cur, h_cur, _ = k_thd.shape
        if n_tokens is None:
            n_tokens, n_kv_heads = int(t_cur), int(h_cur)
        elif t_cur != n_tokens or h_cur != n_kv_heads:
            raise MongrelKVCompatibilityError(
                f"Layer {lid} shape {(t_cur, h_cur)} disagrees with {(n_tokens, n_kv_heads)}"
            )
        layers_kv[lid] = (k_thd, v_thd)

    assert n_tokens is not None and n_kv_heads is not None
    if version == 1:
        return encode_mkkv_v1(
            scope=eff_scope,
            quant=eff_quant,
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=strict_bolt_geometry,
            max_blob_bytes=max_blob_bytes,
        )
    if version == 2:
        layer_quants = {lid: eff_quant for lid in target_lids}
        if last_layer_q8 and target_lids:
            layer_quants[target_lids[-1]] = KvQuantKind.INT8_G32
        return encode_mkkv_v2(
            scope=eff_scope,
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            layer_quants=layer_quants,
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=strict_bolt_geometry,
            max_blob_bytes=max_blob_bytes,
        )
    raise MongrelKVValidationError(f"Unsupported MKKV version {version}")


def extract_mhsp_page(
    model: Any,
    cache: Sequence[Any],
    tok_hist: Sequence[int],
    *,
    recurrent_quant: HybridRecurrentQuant = HybridRecurrentQuant.INT8_G32,
    kv_type: Qwen4KvType = Qwen4KvType.F16,
    model_fingerprint: bytes = b"\x00" * 32,
    tokenizer_fingerprint: bytes = b"\x00" * 32,
    adapter_fingerprint: bytes = b"\x00" * 32,
    prefix_token_sha256: Optional[bytes] = None,
    tmax: Optional[int] = None,
    last_h_nextn: Optional[np.ndarray] = None,
) -> bytes:
    """Extract a populated Qwen4 MLX cache into canonical `MHSP` v1/v2 (`rec8`) bytes (1 batched mx.eval)."""
    caps = describe_mongrelkv_capabilities(model)
    if not caps.supports_mhsp:
        raise MongrelKVCompatibilityError(
            f"Model arch {caps.arch_family!r} does not support MHSP extraction"
        )
    model_layers = _resolve_model_layers(model)
    assert model_layers is not None
    n_layers = len(model_layers)
    if len(cache) != n_layers:
        raise MongrelKVCompatibilityError(
            f"Cache length {len(cache)} != model layers {n_layers}"
        )
    tok_arr = np.asarray(list(tok_hist), dtype=np.int32)
    if tok_arr.ndim != 1 or tok_arr.size == 0:
        raise MongrelKVCompatibilityError(
            "MHSP extraction requires non-empty 1D tok_hist"
        )
    n_pos = int(tok_arr.size)
    computed_prefix_sha = hashlib.sha256(tok_arr.astype("<i4").tobytes()).digest()
    if prefix_token_sha256 is None:
        eff_prefix_sha = computed_prefix_sha
    else:
        if bytes(prefix_token_sha256) != computed_prefix_sha:
            raise MongrelKVValidationError(
                "Explicit prefix_token_sha256 does not match SHA-256(le32(tok_hist))"
            )
        eff_prefix_sha = bytes(prefix_token_sha256)

    def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
        if obj is None:
            return default
        if isinstance(obj, Mapping):
            return obj.get(key, default)
        return getattr(obj, key, default)

    raw_args = getattr(model, "args", None)
    text_args = (
        _cfg_get(raw_args, "text") or _cfg_get(raw_args, "text_config") or raw_args
    )
    hidden = int(_cfg_get(text_args, "hidden_size"))
    vocab = int(_cfg_get(text_args, "vocab_size"))
    if int(np.min(tok_arr)) < 0 or int(np.max(tok_arr)) >= vocab:
        raise MongrelKVCompatibilityError("tok_hist contains out-of-range token IDs")
    hc = int(_cfg_get(text_args, "hc_count", 1))
    ple_conv_k = int(_cfg_get(text_args, "ple_conv_kernel_size", 3))
    ple_ngram = int(_cfg_get(text_args, "ngram_size", 3))
    ple_index = caps.ple_layer_index if caps.ple_layer_index is not None else 0

    first_qsa = model_layers[caps.global_layers[0]].self_attn
    n_kv_heads = int(first_qsa.n_kv_heads)
    head_dim = int(first_qsa.head_dim)
    idx_mod = getattr(first_qsa, "indexer", None)
    idx_hd = int(idx_mod.head_dim) if idx_mod is not None else 0
    idx_kpool = int(idx_mod.compress_ratio) if idx_mod is not None else 1

    first_gdn = model_layers[caps.gdn_layers[0]].linear_attn
    gdn_nk = int(first_gdn.n_k)
    gdn_nv = int(first_gdn.n_v)
    gdn_dk = int(first_gdn.dk)
    gdn_dv = int(first_gdn.dv)
    gdn_dconv = int(first_gdn.conv_kernel_size)
    ple_eos = _resolve_ple_eos_token_id(model)

    global_set = set(caps.global_layers)
    pending_eval: List[mx.array] = []
    staged_entries: List[Tuple[str, int, Any]] = []
    for lid in range(n_layers):
        entry = cache[lid]
        if lid in global_set:
            if isinstance(entry, CacheList):
                kv_c, idx_c = entry[0], entry[1]
            else:
                kv_c, idx_c = entry, None
            k_sl, v_sl = _stage_kv_entry_f32(kv_c, lid)
            pending_eval.extend((k_sl, v_sl))
            raw_k_mx = None
            blk_v_mx = None
            if idx_c is not None and idx_hd > 0:
                if (
                    idx_c.keys is None
                    or idx_c.values is None
                    or int(idx_c.offset) != n_pos
                ):
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} indexer cache offset != n_pos ({n_pos})"
                    )
                raw_k_mx = idx_c.keys[0, 0, :n_pos, :].astype(mx.float32)
                blk_v_mx = idx_c.values[0, 0, :n_pos, :].astype(mx.float32)
                pending_eval.extend((raw_k_mx, blk_v_mx))
            staged_entries.append(("qsa", lid, (k_sl, v_sl, raw_k_mx, blk_v_mx)))
        else:
            if not isinstance(entry, ArraysCache) or len(entry.cache) < 2:
                raise MongrelKVCompatibilityError(
                    f"MHSP GDN layer {lid} requires populated ArraysCache(size>=2)"
                )
            if entry[0] is None or entry[1] is None:
                raise MongrelKVCompatibilityError(
                    f"MHSP GDN layer {lid} cache is empty"
                )
            conv_mx = entry[0][0].astype(mx.float32)
            state_mx = entry[1][0].astype(mx.float32)
            pending_eval.extend((conv_mx, state_mx))
            ple_mx = None
            ple_tok_mx = None
            if lid == ple_index and len(entry.cache) >= 4:
                if entry[2] is None:
                    raise MongrelKVCompatibilityError(
                        f"MHSP PLE layer {lid} conv state missing"
                    )
                ple_mx = entry[2][0].astype(mx.float32)
                pending_eval.append(ple_mx)
                if entry[3] is not None and ple_ngram > 1:
                    ple_tok_mx = entry[3]
                    pending_eval.append(ple_tok_mx)
            staged_entries.append(
                ("gdn", lid, (conv_mx, state_mx, ple_mx, ple_tok_mx))
            )

    if pending_eval:
        mx.eval(*pending_eval)

    layer_states: List[Qwen4LayerState] = []
    ple_conv_arr: Optional[np.ndarray] = None
    pool_stride = max(1, idx_kpool)
    n_pool = n_pos // pool_stride
    for kind, lid, payload in staged_entries:
        if kind == "qsa":
            k_sl, v_sl, raw_k_mx, blk_v_mx = payload
            k_thd, v_thd = _finalize_kv_entry_thd_f32(k_sl, v_sl, lid)
            if k_thd.shape != (n_pos, n_kv_heads, head_dim):
                raise MongrelKVCompatibilityError(
                    f"MHSP QSA layer {lid} KV shape {k_thd.shape} != {(n_pos, n_kv_heads, head_dim)}"
                )
            k_bytes = encode_hybrid_kv_tensor(k_thd, kv_type)
            v_bytes = encode_hybrid_kv_tensor(v_thd, kv_type)
            presence = MHSP_PRESENCE_KV
            indexer_state = None
            if raw_k_mx is not None and blk_v_mx is not None:
                raw_k = np.asarray(raw_k_mx, dtype=np.float32)
                blk_v = np.asarray(blk_v_mx, dtype=np.float32)
                ring = np.zeros((MHSP_INDEXER_RING_ENTRIES, idx_hd), dtype=np.float32)
                ring_start = max(0, n_pos - MHSP_INDEXER_RING_ENTRIES)
                if ring_start < n_pos:
                    ring_pos = np.arange(ring_start, n_pos, dtype=np.int64)
                    ring[ring_pos & (MHSP_INDEXER_RING_ENTRIES - 1)] = raw_k[
                        ring_start:n_pos
                    ]
                if n_pool > 0:
                    end_rows = (
                        np.arange(1, n_pool + 1, dtype=np.int64) * pool_stride - 1
                    )
                    pooled = np.ascontiguousarray(blk_v[end_rows], dtype=np.float32)
                else:
                    pooled = np.zeros((0, idx_hd), dtype=np.float32)
                indexer_state = Qwen4IndexerState(ring=ring, pooled_keys=pooled)
                presence |= MHSP_PRESENCE_INDEXER
            layer_states.append(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=lid,
                        layer_type=MHSP_LAYER_TYPE_QSA,
                        presence=presence,
                        pool_stride=pool_stride,
                        n_pool=n_pool,
                    ),
                    k_bytes=k_bytes,
                    v_bytes=v_bytes,
                    indexer=indexer_state,
                )
            )
        else:
            conv_mx, state_mx, ple_mx, ple_tok_mx = payload
            conv_np = np.ascontiguousarray(np.asarray(conv_mx, dtype=np.float32))
            state_np = np.ascontiguousarray(np.asarray(state_mx, dtype=np.float32))
            if ple_mx is not None:
                ple_conv_arr = np.ascontiguousarray(
                    np.asarray(ple_mx, dtype=np.float32).reshape(
                        ple_conv_k - 1, ple_ngram, hc, hidden
                    )
                )
                if ple_tok_mx is not None and ple_ngram > 1:
                    cached_prev = [
                        int(x) ^ int(ple_eos)
                        for x in np.asarray(ple_tok_mx[0]).tolist()
                    ]
                    need = ple_ngram - 1
                    exp_tail = tok_arr[-need:].tolist()
                    if len(exp_tail) < need:
                        exp_tail = [ple_eos] * (need - len(exp_tail)) + exp_tail
                    if cached_prev != exp_tail:
                        raise MongrelKVCompatibilityError(
                            f"MHSP PLE cached token tail {cached_prev} disagrees with tok_hist tail {exp_tail}"
                        )
            layer_states.append(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=lid,
                        layer_type=MHSP_LAYER_TYPE_GDN,
                        presence=MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV,
                        pool_stride=pool_stride,
                        n_pool=n_pool,
                    ),
                    gdn=Qwen4GdnState(conv_state=conv_np, state=state_np),
                )
            )

    if ple_conv_arr is None:
        ple_conv_arr = np.zeros(
            (ple_conv_k - 1, ple_ngram, hc, hidden), dtype=np.float32
        )
    nextn_arr = (
        np.zeros((hc, hidden), dtype=np.float32)
        if last_h_nextn is None
        else np.ascontiguousarray(last_h_nextn, dtype=np.float32).reshape(hc, hidden)
    )
    version = (
        HYBRID_STATE_PAGE_VERSION_V1
        if recurrent_quant == HybridRecurrentQuant.FP32
        else HYBRID_STATE_PAGE_VERSION_V2
    )
    flags = 0
    if recurrent_quant == HybridRecurrentQuant.INT8_G32:
        flags = HYBRID_FLAG_RECURRENT_QUANT_INT8_G32
    elif recurrent_quant == HybridRecurrentQuant.BF16:
        flags = HYBRID_FLAG_RECURRENT_QUANT_BF16
    env = HybridEnvelope(
        magic=MHSP_MAGIC,
        version=version,
        flags=flags,
        header_bytes=HYBRID_ENVELOPE_BYTES
        + MHSP_FIXED_HEADER_BYTES
        + len(layer_states) * MHSP_LAYER_ROW_BYTES,
        payload_bytes=0,
        n_pos=n_pos,
        tmax=max(n_pos, int(tmax)) if tmax is not None else n_pos,
        model_fingerprint=model_fingerprint,
        tokenizer_fingerprint=tokenizer_fingerprint,
        adapter_fingerprint=adapter_fingerprint,
        prefix_token_sha256=eff_prefix_sha,
    )
    hdr = Qwen4Header(
        hidden=hidden,
        n_layers=n_layers,
        n_qsa=len(caps.global_layers),
        n_gdn=len(caps.gdn_layers),
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        idx_hd=idx_hd,
        idx_kpool=idx_kpool,
        ple_index=ple_index,
        hc=hc,
        gdn_nk=gdn_nk,
        gdn_nv=gdn_nv,
        gdn_dk=gdn_dk,
        gdn_dv=gdn_dv,
        gdn_dconv=gdn_dconv,
        ple_conv_k=ple_conv_k,
        ple_ngram=ple_ngram,
        vocab=vocab,
        kv_type=kv_type,
        has_mtp=0,
        enable_thinking=0,
    )
    page = Qwen4StatePage(
        envelope=env,
        header=hdr,
        layers=tuple(layer_states),
        ple_conv=ple_conv_arr,
        tok_hist=tok_arr,
        last_h_nextn=nextn_arr,
    )
    return encode_mhsp(page, quant=recurrent_quant)


def extract_chsp_page(
    model: Any,
    cache: Sequence[Any],
    *,
    recurrent_quant: HybridRecurrentQuant = HybridRecurrentQuant.INT8_G32,
    kv_type: CascadeKvType = CascadeKvType.F16,
    model_fingerprint: bytes = b"\x00" * 32,
    tokenizer_fingerprint: bytes = b"\x00" * 32,
    adapter_fingerprint: bytes = b"\x00" * 32,
    prefix_token_sha256: bytes = b"\x00" * 32,
    tmax: Optional[int] = None,
    last_hidden: Optional[np.ndarray] = None,
    position_contract: bytes = b"cascade_nope_v1",
) -> bytes:
    """Extract a populated Cascade 3 / Nemotron-H MLX cache into canonical `CHSP` v1/v2 (`rec8`) bytes (1 batched mx.eval)."""
    caps = describe_mongrelkv_capabilities(model)
    if not caps.supports_chsp:
        raise MongrelKVCompatibilityError(
            f"Model arch {caps.arch_family!r} does not support CHSP extraction"
        )
    expected_entries = len(caps.mamba2_layers) + len(caps.global_layers)
    if len(cache) != expected_entries:
        raise MongrelKVCompatibilityError(
            f"CHSP extraction expects {expected_entries} cache entries, got {len(cache)}"
        )
    args = getattr(model, "args", None)
    hidden = int(getattr(args, "hidden_size"))
    n_heads = int(getattr(args, "num_attention_heads"))
    n_kv_heads = int(getattr(args, "num_key_value_heads"))
    head_dim = int(getattr(args, "head_dim", None) or (hidden // n_heads))
    ssm_conv_kernel = int(getattr(args, "conv_kernel"))
    ssm_n_heads = int(getattr(args, "mamba_num_heads"))
    ssm_head_dim = int(getattr(args, "mamba_head_dim"))
    ssm_inner_size = ssm_n_heads * ssm_head_dim
    ssm_n_groups = int(getattr(args, "n_groups"))
    ssm_state_size = int(getattr(args, "ssm_state_size"))

    pattern_str = getattr(args, "hybrid_override_pattern", None)
    if isinstance(pattern_str, str) and pattern_str:
        layer_pattern = pattern_str.encode("ascii")
    elif isinstance(pattern_str, (list, tuple)) and pattern_str:
        layer_pattern = "".join(str(c) for c in pattern_str).encode("ascii")
    else:
        model_layers = _resolve_model_layers(model) or ()
        chars = []
        for ml in model_layers:
            k = _classify_model_layer(ml)
            chars.append(
                "M" if k == "mamba2" else ("*" if k == "full_attention" else "E")
            )
        layer_pattern = "".join(chars).encode("ascii")

    pending_eval: List[mx.array] = []
    staged_entries: List[Tuple[str, int, mx.array, mx.array]] = []
    for c_idx, entry in enumerate(cache):
        if isinstance(entry, ArraysCache):
            if len(entry.cache) < 2 or entry[0] is None or entry[1] is None:
                raise MongrelKVCompatibilityError(f"CHSP Mamba cache[{c_idx}] is empty")
            conv_mx = entry[0][0].astype(mx.float32)
            ssm_mx = entry[1][0].astype(mx.float32)
            pending_eval.extend((conv_mx, ssm_mx))
            staged_entries.append(("mamba", c_idx, conv_mx, ssm_mx))
        elif isinstance(entry, KVCache) and not isinstance(entry, RotatingKVCache):
            k_sl, v_sl = _stage_kv_entry_f32(entry, c_idx)
            pending_eval.extend((k_sl, v_sl))
            staged_entries.append(("attn", c_idx, k_sl, v_sl))
        else:
            raise MongrelKVCompatibilityError(
                f"Unsupported CHSP cache[{c_idx}] type {type(entry).__name__}"
            )

    if pending_eval:
        mx.eval(*pending_eval)

    mamba_layers: List[CascadeMambaLayer] = []
    attn_layers: List[CascadeAttnLayer] = []
    n_pos: Optional[int] = None
    for kind, c_idx, a_mx, b_mx in staged_entries:
        if kind == "mamba":
            mamba_layers.append(
                CascadeMambaLayer(
                    conv_state=np.ascontiguousarray(
                        np.asarray(a_mx, dtype=np.float32)
                    ),
                    ssm_state=np.ascontiguousarray(
                        np.asarray(b_mx, dtype=np.float32)
                    ),
                )
            )
        else:
            k_thd, v_thd = _finalize_kv_entry_thd_f32(a_mx, b_mx, c_idx)
            if n_pos is None:
                n_pos = int(k_thd.shape[0])
            elif int(k_thd.shape[0]) != n_pos:
                raise MongrelKVCompatibilityError(
                    f"CHSP attention cache[{c_idx}] n_pos={k_thd.shape[0]} != {n_pos}"
                )
            attn_layers.append(
                CascadeAttnLayer(
                    k_bytes=encode_hybrid_kv_tensor(k_thd, kv_type),
                    v_bytes=encode_hybrid_kv_tensor(v_thd, kv_type),
                )
            )

    if n_pos is None or n_pos <= 0:
        raise MongrelKVCompatibilityError(
            "CHSP extraction requires non-empty attention KV cache"
        )
    lh_arr = (
        np.zeros((hidden,), dtype=np.float32)
        if last_hidden is None
        else np.ascontiguousarray(last_hidden, dtype=np.float32).reshape(hidden)
    )
    version = (
        HYBRID_STATE_PAGE_VERSION_V1
        if recurrent_quant == HybridRecurrentQuant.FP32
        else HYBRID_STATE_PAGE_VERSION_V2
    )
    flags = 0
    if recurrent_quant == HybridRecurrentQuant.INT8_G32:
        flags = HYBRID_FLAG_RECURRENT_QUANT_INT8_G32
    elif recurrent_quant == HybridRecurrentQuant.BF16:
        flags = HYBRID_FLAG_RECURRENT_QUANT_BF16
    env = HybridEnvelope(
        magic=CHSP_MAGIC,
        version=version,
        flags=flags,
        header_bytes=HYBRID_ENVELOPE_BYTES
        + CHSP_FIXED_HEADER_BYTES
        + len(position_contract)
        + len(layer_pattern),
        payload_bytes=0,
        n_pos=n_pos,
        tmax=max(n_pos, int(tmax)) if tmax is not None else n_pos,
        model_fingerprint=model_fingerprint,
        tokenizer_fingerprint=tokenizer_fingerprint,
        adapter_fingerprint=adapter_fingerprint,
        prefix_token_sha256=prefix_token_sha256,
    )
    hdr = CascadeHeader(
        hidden=hidden,
        n_mamba=len(mamba_layers),
        n_attn=len(attn_layers),
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        rope_dim=0,
        ssm_conv_kernel=ssm_conv_kernel,
        ssm_inner_size=ssm_inner_size,
        ssm_n_groups=ssm_n_groups,
        ssm_state_size=ssm_state_size,
        ssm_n_heads=ssm_n_heads,
        ssm_head_dim=ssm_head_dim,
        kv_type=kv_type,
        last_hidden_valid=1,
        position_contract=position_contract,
        layer_pattern=layer_pattern,
    )
    page = CascadeStatePage(
        envelope=env,
        header=hdr,
        mamba_layers=tuple(mamba_layers),
        attn_layers=tuple(attn_layers),
        last_hidden=lh_arr,
    )
    return encode_chsp(page, quant=recurrent_quant)


def extract_mongrelkv_page(
    model: Any,
    cache: Sequence[Any],
    *,
    tok_hist: Optional[Sequence[int]] = None,
    **kwargs: Any,
) -> bytes:
    """Unified auto-dispatch extractor routing Bolt MKKV, Qwen4 MHSP, and Cascade 3 CHSP."""
    caps = describe_mongrelkv_capabilities(model)
    if caps.supports_mkkv:
        return extract_mkkv_page(model, cache, **kwargs)
    if caps.supports_mhsp:
        if tok_hist is None:
            raise MongrelKVCompatibilityError("MHSP extraction requires tok_hist")
        return extract_mhsp_page(model, cache, tok_hist, **kwargs)
    if caps.supports_chsp:
        return extract_chsp_page(model, cache, **kwargs)
    raise MongrelKVCompatibilityError(
        f"Loaded model arch {caps.arch_family!r} does not support MongrelKV extraction"
    )
