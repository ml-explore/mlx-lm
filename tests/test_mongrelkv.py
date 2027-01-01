# Copyright © 2026 Apple Inc.

import hashlib
import io
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from mlx_lm.generate import setup_arg_parser as setup_generate_arg_parser
from mlx_lm.layers.rope import ProportionalRoPE
from mlx_lm.models import gemma4_text, nemotron_h, qwen4_exp
from mlx_lm.models.cache import (
    ArraysCache,
    CacheList,
    KVCache,
    LRUPromptCache,
    RotatingKVCache,
    make_prompt_cache,
)
from mlx_lm.models.mongrelkv import (
    BASE_FINGERPRINT_FILENAME,
    BASE_FINGERPRINT_SCHEMA_V2,
    CHSP_MAGIC,
    HYBRID_ENVELOPE_BYTES,
    HYBRID_FLAG_ENABLE_THINKING,
    MHSP_INDEXER_RING_ENTRIES,
    MHSP_MAGIC,
    MHSP_PRESENCE_CONV,
    MHSP_PRESENCE_GDN,
    MHSP_PRESENCE_INDEXER,
    MHSP_PRESENCE_KV,
    MKKV_HEADER_BYTES,
    SCOPE_LAYERS,
    CascadeAttnLayer,
    CascadeHeader,
    CascadeKvType,
    CascadeMambaLayer,
    CascadeStatePage,
    HybridEnvelope,
    HybridRecurrentQuant,
    KvQuantKind,
    MongrelKVCapabilities,
    MongrelKVCompatibilityError,
    MongrelKVIntegrityError,
    MongrelKVPageCache,
    MongrelKVSecurityError,
    MongrelKVValidationError,
    Qwen4GdnState,
    Qwen4Header,
    Qwen4IndexerState,
    Qwen4KvType,
    Qwen4LayerRow,
    Qwen4LayerState,
    Qwen4StatePage,
    canonical_manifest_signing_bytes,
    compute_base_vo_fingerprint,
    compute_combined_page_checksum,
    compute_crc32,
    compute_mongrelkv_cache_key,
    compute_prefix_cache_isolation_salt,
    compute_sha256_hex,
    compute_system_prompt_sha256,
    dequantize_recurrent_state,
    describe_mongrelkv_capabilities,
    encode_chsp,
    encode_hybrid_kv_tensor,
    encode_mhsp,
    encode_mkkv_v1,
    encode_mkkv_v2,
    enforce_mongrel_kv_thinking_disabled,
    escape_standard_cache_salt,
    extract_chat_system_prompt,
    extract_chsp_page,
    extract_mhsp_page,
    extract_mkkv_page,
    extract_mongrelkv_page,
    hydrate_prompt_cache,
    is_global_layer,
    load_hmac_key_file,
    load_mongrelkv_page,
    parse_chsp,
    parse_mhsp,
    parse_mkkv,
    parse_mongrelkv_page,
    parse_mongrelkv_page_metadata,
    prepare_and_hydrate_prompt_cache,
    quantize_recurrent_state,
    read_base_fingerprint,
    rebase_partial_rope_keys,
    resolve_mongrelkv_page_path,
    scope_has_local_layers,
    sign_manifest_hmac,
    verify_crc32,
    verify_effective_system_prompt,
    verify_local_model_base_fingerprint,
    verify_manifest_hmac,
    verify_page_security,
    warmup_mongrelkv_mlx,
)
from mlx_lm.server import (
    APIHandler,
    CompletionRequest,
    GenerationArguments,
    LogitsProcessorArguments,
    ModelDescription,
    MongrelKVArguments,
    ResponseGenerator,
    SamplingArguments,
)
from mlx_lm.server import setup_arg_parser as setup_server_arg_parser
from mlx_lm.tokenizer_utils import TokenizerWrapper


def _fp(seed: int) -> bytes:
    return bytes([seed & 0xFF]) * 32


def _dyadic(i: int, bias: int, scale_pow2: float) -> np.float32:
    return np.float32(((i % 17) - bias) * scale_pow2)


def _make_manifest(**overrides):
    base = {
        "memory_id": 1,
        "revision_id": 1,
        "parent_id": None,
        "lineage_id": 1,
        "principal_scope": [0, 0],
        "policy_generation": 0,
        "transaction_generation": 0,
        "valid_from_ts": 0,
        "valid_to_ts": 0,
        "content_hash": "",
        "source_byte_ranges": [],
        "tokenizer_fingerprint": "",
        "token_ids": [],
        "byte_token_map": [],
        "embedder_fingerprint": "",
        "representation_kind": "",
        "model_fingerprint": "",
        "adapter_fingerprint": None,
        "layer_set": [],
        "shape": [],
        "dtype": "",
        "quantization": "",
        "position_contract": "",
        "payload_reference": "",
        "checksum": "",
    }
    base.update(overrides)
    return base


def _build_rust_parity_mhsp(n_pos: int = 8) -> Qwen4StatePage:
    """Deterministic dyadic MHSP fixture matching compiled Mindfall Rust golden bytes."""
    qh = Qwen4Header(
        hidden=16,
        n_layers=2,
        n_qsa=1,
        n_gdn=1,
        n_kv_heads=2,
        head_dim=64,
        idx_hd=8,
        idx_kpool=4,
        ple_index=1,
        hc=2,
        gdn_nk=2,
        gdn_nv=2,
        gdn_dk=8,
        gdn_dv=8,
        gdn_dconv=4,
        ple_conv_k=3,
        ple_ngram=3,
        vocab=128,
        kv_type=Qwen4KvType.Q8_0,
        has_mtp=1,
        enable_thinking=0,
        reserved=0,
    )
    kv_b = qh.kv_tensor_bytes(n_pos)
    k_q8 = bytearray()
    v_q8 = bytearray()
    for blk in range(kv_b // 34):
        k_q8.extend(struct.pack("<H", 0x3C00))
        k_q8.extend(((blk + j) & 0xFF) % 10 for j in range(32))
        v_q8.extend(struct.pack("<H", 0x3800))
        v_q8.extend((-(j % 7)) & 0xFF for j in range(32))
    k_bytes = bytes(k_q8)
    v_bytes = bytes(v_q8)

    ring = np.array(
        [_dyadic(i, 8, 0.0625) for i in range(64 * 8)],
        dtype=np.float32,
    ).reshape(64, 8)
    pooled = np.array(
        [_dyadic(i, 4, 0.125) for i in range(2 * 8)], dtype=np.float32
    ).reshape(2, 8)
    conv = np.array(
        [_dyadic(i, 8, 0.03125) for i in range(qh.gdn_conv_elements())],
        dtype=np.float32,
    ).reshape(qh.gdn_dconv - 1, qh.gdn_c())
    state = np.array(
        [
            np.float32(1.0e-6) if i < 32 else _dyadic(i, 8, 0.25)
            for i in range(qh.gdn_state_elements())
        ],
        dtype=np.float32,
    ).reshape(qh.gdn_nv, qh.gdn_dv, qh.gdn_dk)
    ple = np.array(
        [_dyadic(i, 6, 0.0625) for i in range(qh.ple_conv_elements())],
        dtype=np.float32,
    ).reshape(qh.ple_conv_k - 1, qh.ple_ngram, qh.hc, qh.hidden)
    tok_hist = np.arange(1, n_pos + 1, dtype=np.int32)
    nextn = np.array(
        [_dyadic(i, 8, 0.25) for i in range(qh.nextn_elements())],
        dtype=np.float32,
    ).reshape(qh.hc, qh.hidden)
    env = HybridEnvelope(
        magic=MHSP_MAGIC,
        version=1,
        flags=0,
        header_bytes=HYBRID_ENVELOPE_BYTES + 76,
        payload_bytes=0,
        n_pos=n_pos,
        tmax=128,
        model_fingerprint=_fp(0x11),
        tokenizer_fingerprint=_fp(0x22),
        adapter_fingerprint=_fp(0x33),
        prefix_token_sha256=hashlib.sha256(tok_hist.astype("<i4").tobytes()).digest(),
    )
    return Qwen4StatePage(
        envelope=env,
        header=qh,
        layers=(
            Qwen4LayerState(
                row=Qwen4LayerRow(
                    layer_id=0,
                    layer_type=2,
                    presence=MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                    pool_stride=4,
                    n_pool=n_pos // 4,
                    reserved=0,
                ),
                k_bytes=k_bytes,
                v_bytes=v_bytes,
                indexer=Qwen4IndexerState(ring=ring, pooled_keys=pooled),
            ),
            Qwen4LayerState(
                row=Qwen4LayerRow(
                    layer_id=1,
                    layer_type=1,
                    presence=MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                    pool_stride=1,
                    n_pool=n_pos,
                    reserved=0,
                ),
                gdn=Qwen4GdnState(conv_state=conv, state=state),
            ),
            Qwen4LayerState(
                row=Qwen4LayerRow(
                    layer_id=2,
                    layer_type=3,
                    presence=MHSP_PRESENCE_KV,
                    pool_stride=1,
                    n_pool=n_pos,
                    reserved=0,
                ),
                k_bytes=k_bytes,
                v_bytes=v_bytes,
            ),
        ),
        ple_conv=ple,
        tok_hist=tok_hist,
        last_h_nextn=nextn,
    )


def _build_rust_parity_chsp(n_pos: int = 8) -> CascadeStatePage:
    """Deterministic dyadic CHSP fixture matching compiled Mindfall Rust golden bytes."""
    ch = CascadeHeader(
        hidden=16,
        n_mamba=2,
        n_attn=1,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        rope_dim=0,
        ssm_conv_kernel=4,
        ssm_inner_size=16,
        ssm_n_groups=2,
        ssm_state_size=8,
        ssm_n_heads=2,
        ssm_head_dim=8,
        kv_type=CascadeKvType.F16,
        last_hidden_valid=1,
        position_contract=b"engine_post_rope",
        layer_pattern=b"MM*",
    )
    kv_el = n_pos * ch.n_kv_heads * ch.head_dim
    c_k = np.array([_dyadic(i, 8, 0.125) for i in range(kv_el)], dtype="<f2").tobytes()
    c_v = np.array(
        [_dyadic(i + 3, 8, 0.0625) for i in range(kv_el)], dtype="<f2"
    ).tobytes()
    mamba_layers = []
    for m in range(2):
        conv = np.array(
            [_dyadic(i + m, 8, 0.0625) for i in range(ch.conv_elements())],
            dtype=np.float32,
        ).reshape(ch.ssm_conv_kernel - 1, ch.conv_dim())
        ssm = np.array(
            [
                (
                    np.float32(-7.5e-7)
                    if (m == 0 and i < 32)
                    else _dyadic(i + m * 5, 8, 0.25)
                )
                for i in range(ch.ssm_elements())
            ],
            dtype=np.float32,
        ).reshape(ch.ssm_n_heads, ch.ssm_head_dim, ch.ssm_state_size)
        mamba_layers.append(CascadeMambaLayer(conv_state=conv, ssm_state=ssm))
    last_hidden = np.array(
        [_dyadic(i, 8, 0.125) for i in range(ch.hidden)],
        dtype=np.float32,
    )
    env = HybridEnvelope(
        magic=CHSP_MAGIC,
        version=1,
        flags=0,
        header_bytes=HYBRID_ENVELOPE_BYTES
        + 58
        + len(ch.position_contract)
        + len(ch.layer_pattern),
        payload_bytes=0,
        n_pos=n_pos,
        tmax=64,
        model_fingerprint=_fp(0xAA),
        tokenizer_fingerprint=_fp(0xBB),
        adapter_fingerprint=_fp(0xCC),
        prefix_token_sha256=_fp(0xDD),
    )
    return CascadeStatePage(
        envelope=env,
        header=ch,
        mamba_layers=tuple(mamba_layers),
        attn_layers=(CascadeAttnLayer(k_bytes=c_k, v_bytes=c_v),),
        last_hidden=last_hidden,
    )


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf)))


class TestMongrelKVCodecs(unittest.TestCase):
    """Byte-exact wire codec roundtrip and Mindfall Rust parity tests."""

    def test_mkkv_v1_and_v2_mixed_roundtrip(self):
        rng = np.random.default_rng(123)
        n_tok = 6
        layers_kv = {
            lid: (
                rng.normal(0.0, 0.7, size=(n_tok, 2, 512)).astype(np.float32),
                rng.normal(0.0, 0.7, size=(n_tok, 2, 512)).astype(np.float32),
            )
            for lid in (5, 11, 17, 23)
        }

        sizes = {}
        for quant in (KvQuantKind.BF16, KvQuantKind.INT8_G32, KvQuantKind.INT4_G32):
            blob = encode_mkkv_v1(
                scope="fa_5_11_17_23",
                quant=quant,
                n_tokens=n_tok,
                layers_kv=layers_kv,
                strict_bolt_geometry=True,
            )
            sizes[quant] = len(blob)
            page = parse_mongrelkv_page(blob, strict_bolt_geometry=True)
            self.assertEqual(page.version, 1)
            self.assertFalse(page.is_mixed_v2)
            self.assertEqual(page.scope, "fa_5_11_17_23")
            self.assertEqual(page.layer_ids, (5, 11, 17, 23))
            self.assertFalse(page.has_local_layers)
            for lv in page.layers:
                k0, v0 = layers_kv[lv.layer_id]
                self.assertEqual(lv.k.shape, (n_tok, 2, 512))
                min_cos = 0.999 if quant != KvQuantKind.INT4_G32 else 0.985
                self.assertGreater(_cosine(k0, lv.k), min_cos)
                self.assertGreater(_cosine(v0, lv.v), min_cos)

        # Mixed v2 l23q8_restq4: layer 23 INT8_G32, layers 5/11/17 INT4_G32.
        lquants = {
            5: KvQuantKind.INT4_G32,
            11: KvQuantKind.INT4_G32,
            17: KvQuantKind.INT4_G32,
            23: KvQuantKind.INT8_G32,
        }
        v2_blob = encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=n_tok,
            layers_kv=layers_kv,
            layer_quants=lquants,
            strict_bolt_geometry=True,
        )
        self.assertGreater(sizes[KvQuantKind.BF16], len(v2_blob))
        self.assertGreater(sizes[KvQuantKind.INT8_G32], len(v2_blob))
        self.assertLess(sizes[KvQuantKind.INT4_G32], len(v2_blob))
        page_v2 = parse_mkkv(v2_blob, strict_bolt_geometry=True)
        self.assertEqual(page_v2.version, 2)
        self.assertTrue(page_v2.is_mixed_v2)
        self.assertEqual({lv.layer_id: lv.quant for lv in page_v2.layers}, lquants)
        # Re-encoding decoded mixed tensors produces valid v2 wire bytes.
        re_v2 = encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=n_tok,
            layers_kv={lv.layer_id: (lv.k, lv.v) for lv in page_v2.layers},
            layer_quants=lquants,
            strict_bolt_geometry=True,
        )
        self.assertEqual(len(re_v2), len(v2_blob))

    def test_mhsp_v1_v2_rust_golden_parity_and_compression_ratio(self):
        page = _build_rust_parity_mhsp(n_pos=8)
        v1 = encode_mhsp(page, HybridRecurrentQuant.FP32)
        v2_i8 = encode_mhsp(page, HybridRecurrentQuant.INT8_G32)
        v2_bf = encode_mhsp(page, HybridRecurrentQuant.BF16)

        # Exact byte lengths, CRC32, and SHA-256 verified against canonical mongrelkv R4 codec.
        self.assertEqual(len(v1), 8756)
        self.assertEqual(len(v2_i8), 8380)
        self.assertEqual(len(v2_bf), 8500)
        self.assertEqual(compute_crc32(v1), 0xC270D1B0)
        self.assertEqual(compute_crc32(v2_i8), 0xF570BD93)
        self.assertEqual(compute_crc32(v2_bf), 0x77E4D65A)
        self.assertEqual(
            compute_sha256_hex(v1),
            "44bbe0fa0ebae23b20737645097317e4e006b23504860178ebb9956e7603e8d7",
        )
        self.assertEqual(
            compute_sha256_hex(v2_i8),
            "a89ed785eedfb31b9e13f6a624679a159fb817eedb3cdb5760a54483802fe185",
        )
        self.assertEqual(
            compute_sha256_hex(v2_bf),
            "06c8ce62d7df4762d86395001feecdd9d0d8721655228a798b0c5da5ee615c6d",
        )

        dec_v1 = parse_mongrelkv_page(v1)
        self.assertIsInstance(dec_v1, Qwen4StatePage)
        self.assertEqual(encode_mhsp(dec_v1, HybridRecurrentQuant.FP32), v1)

        for blob, q in (
            (v2_i8, HybridRecurrentQuant.INT8_G32),
            (v2_bf, HybridRecurrentQuant.BF16),
        ):
            dec = parse_mhsp(blob)
            self.assertEqual(dec.envelope.version, 2)
            self.assertEqual(dec.recurrent_quant, q)
            self.assertEqual(encode_mhsp(dec, q), blob)
            # Non-GDN-state tensors stay bit-identical across v2 compression.
            self.assertTrue(np.array_equal(dec.ple_conv, page.ple_conv))
            self.assertTrue(np.array_equal(dec.tok_hist, page.tok_hist))
            self.assertTrue(np.array_equal(dec.last_h_nextn, page.last_h_nextn))
            self.assertEqual(dec.layers[0].k_bytes, page.layers[0].k_bytes)
            self.assertEqual(dec.layers[2].v_bytes, page.layers[2].v_bytes)
            self.assertTrue(
                np.array_equal(
                    dec.layers[1].gdn.conv_state, page.layers[1].gdn.conv_state
                )
            )
            orig_s = page.layers[1].gdn.state
            got_s = dec.layers[1].gdn.state
            self.assertEqual(got_s.dtype, np.float32)
            self.assertGreater(_cosine(orig_s, got_s), 0.9999)
            # Verify subnormal clamp preserved weak 1e-6 entries instead of zeroing.
            self.assertTrue(np.all(got_s.reshape(-1)[:32] > 0.0))

        # Production Qwen4-35B-A3B 3.22x whole-page compression ratio check.
        gdn_el = 32 * 128 * 128
        gdn_v1 = 30 * HybridRecurrentQuant.FP32.encoded_byte_len(gdn_el, "v1")
        gdn_v2 = 30 * HybridRecurrentQuant.INT8_G32.encoded_byte_len(gdn_el, "v2")
        self.assertEqual(gdn_v1, 62_914_560)
        self.assertEqual(gdn_v2, 16_711_680)
        mhsp_v1_38 = 67_058_316
        mhsp_v2_38 = mhsp_v1_38 - gdn_v1 + gdn_v2
        self.assertEqual(mhsp_v2_38, 20_855_436)
        self.assertAlmostEqual(mhsp_v1_38 / mhsp_v2_38, 3.2154, places=3)

    def test_chsp_v1_v2_rust_golden_parity_and_compression_ratio(self):
        page = _build_rust_parity_chsp(n_pos=8)
        v1 = encode_chsp(page, HybridRecurrentQuant.FP32)
        v2_i8 = encode_chsp(page, HybridRecurrentQuant.INT8_G32)
        v2_bf = encode_chsp(page, HybridRecurrentQuant.BF16)

        self.assertEqual(len(v1), 4517)
        self.assertEqual(len(v2_i8), 3765)
        self.assertEqual(len(v2_bf), 4005)
        self.assertEqual(compute_crc32(v1), 0x42A54654)
        self.assertEqual(compute_crc32(v2_i8), 0x13931A82)
        self.assertEqual(compute_crc32(v2_bf), 0xBCC388ED)
        self.assertEqual(
            compute_sha256_hex(v1),
            "5445ba218ad42e886ca440b1746d1542b2cfdabd71932116175a1b2229f90807",
        )
        self.assertEqual(
            compute_sha256_hex(v2_i8),
            "a51a1e3b8ddcce57086d6e3014250ba628c1a8ee50e62811f07d816bcb55f763",
        )
        self.assertEqual(
            compute_sha256_hex(v2_bf),
            "03f1fe5ff666da32fdfcb8b114b1c64321d1a5f4733d6745b9582f65e24d9558",
        )

        dec_v1 = parse_mongrelkv_page(v1)
        self.assertIsInstance(dec_v1, CascadeStatePage)
        self.assertEqual(encode_chsp(dec_v1, HybridRecurrentQuant.FP32), v1)

        for blob, q in (
            (v2_i8, HybridRecurrentQuant.INT8_G32),
            (v2_bf, HybridRecurrentQuant.BF16),
        ):
            dec = parse_chsp(blob)
            self.assertEqual(dec.envelope.version, 2)
            self.assertEqual(dec.recurrent_quant, q)
            self.assertEqual(encode_chsp(dec, q), blob)
            self.assertTrue(np.array_equal(dec.last_hidden, page.last_hidden))
            self.assertEqual(dec.attn_layers, page.attn_layers)
            for orig_m, got_m in zip(page.mamba_layers, dec.mamba_layers):
                self.assertTrue(np.array_equal(got_m.conv_state, orig_m.conv_state))
                self.assertEqual(got_m.ssm_state.dtype, np.float32)
                self.assertGreater(_cosine(orig_m.ssm_state, got_m.ssm_state), 0.9999)

        # Production Cascade 3-30B-A3B 3.42x whole-page compression ratio check.
        ssm_el = 64 * 64 * 128
        ssm_v1 = 23 * HybridRecurrentQuant.FP32.encoded_byte_len(ssm_el, "v1")
        ssm_v2 = 23 * HybridRecurrentQuant.INT8_G32.encoded_byte_len(ssm_el, "v2")
        self.assertEqual(ssm_v1, 48_234_496)
        self.assertEqual(ssm_v2, 12_812_288)
        chsp_v1_37 = 50_061_996
        chsp_v2_37 = chsp_v1_37 - ssm_v1 + ssm_v2
        self.assertAlmostEqual(chsp_v1_37 / chsp_v2_37, 3.4196, places=3)

    def test_recurrent_quant_tail_subnormal_and_canonical_zero(self):
        # Partial tail group (37 elements) roundtrip.
        vals = np.array(
            [((i - 18) * 0.137) + (2.5 if i % 5 == 0 else -0.4) for i in range(37)],
            dtype=np.float32,
        )
        for q in (
            HybridRecurrentQuant.FP32,
            HybridRecurrentQuant.INT8_G32,
            HybridRecurrentQuant.BF16,
        ):
            raw = quantize_recurrent_state(vals, q)
            dec = dequantize_recurrent_state(raw, 37, q)
            self.assertGreater(_cosine(vals, dec), 0.9999)

        # Subnormal scale clamp (1e-6 -> s_bits == 0x0001).
        small = np.array(
            [1.0e-6 if i % 2 == 0 else -7.5e-7 for i in range(32)], dtype=np.float32
        )
        raw_small = quantize_recurrent_state(small, HybridRecurrentQuant.INT8_G32)
        self.assertEqual(struct.unpack_from("<H", raw_small, 0)[0], 0x0001)
        dec_small = dequantize_recurrent_state(
            raw_small, 32, HybridRecurrentQuant.INT8_G32
        )
        self.assertTrue(np.all(np.abs(dec_small - small) / np.abs(small) < 0.05))

        # Sub-ULP (< 2^-25) canonicalizes cleanly to all-zero block.
        raw_tiny = quantize_recurrent_state(
            np.full(32, 1.0e-12, dtype=np.float32), HybridRecurrentQuant.INT8_G32
        )
        self.assertEqual(raw_tiny, b"\x00" * 34)


class TestMongrelKVNativeHydration(unittest.TestCase):
    """Native mlx_lm cache hydration, RoPE rebasing, and real MLX CPU forward passes."""

    def _make_bolt_gemma4_model(self, num_layers: int = 24, num_shared: int = 0):
        layer_types = [
            "full_attention" if is_global_layer(i) else "sliding_attention"
            for i in range(num_layers)
        ]
        args = gemma4_text.ModelArgs(
            hidden_size=32,
            num_hidden_layers=num_layers,
            intermediate_size=64,
            num_attention_heads=2,
            head_dim=256,
            global_head_dim=512,
            global_partial_rotary_factor=0.25,
            vocab_size=64,
            vocab_size_per_layer_input=64,
            num_key_value_heads=2,
            num_kv_shared_layers=num_shared,
            hidden_size_per_layer_input=16,
            sliding_window=512,
            sliding_window_pattern=6,
            layer_types=layer_types,
            use_double_wide_mlp=False,
        )
        return gemma4_text.Model(args)

    def test_proportional_rope_rebase_matches_mlx_fast_rope(self):
        rng = np.random.default_rng(9)
        head_dim = 512
        rope_dim = 128
        rope_base = 1_000_000.0
        delta_pos = 37
        rope = ProportionalRoPE(
            dims=head_dim, rotated_dims=rope_dim, traditional=False, base=rope_base
        )
        raw_k = mx.array(
            rng.normal(0.0, 1.0, size=(1, 2, 5, head_dim)), dtype=mx.float32
        )
        k_at_0 = rope(raw_k, offset=0)
        k_at_delta = rope(raw_k, offset=delta_pos)
        mx.eval(k_at_0, k_at_delta)

        rebased = rebase_partial_rope_keys(
            np.asarray(k_at_0),
            delta_pos=delta_pos,
            rope_dim=rope_dim,
            rope_base=rope_base,
            rope_type="proportional",
        )
        diff = np.max(np.abs(rebased - np.asarray(k_at_delta)))
        self.assertLess(diff, 1e-5)
        # Non-rotary slices [64..256) and [320..512) are untouched bit-for-bit.
        k0_np = np.asarray(k_at_0)
        self.assertTrue(
            np.array_equal(
                rebased[..., 64:256].view(np.uint32), k0_np[..., 64:256].view(np.uint32)
            )
        )
        self.assertTrue(
            np.array_equal(
                rebased[..., 320:512].view(np.uint32),
                k0_np[..., 320:512].view(np.uint32),
            )
        )

    def test_bolt_sparse_4layer_hydration_leaves_swa_untouched_and_runs_forward(self):
        mx.random.seed(7)
        # 30 layers with 6 KV-shared layers -> 24 owning layers (0..23), global at 5,11,17,23.
        model = self._make_bolt_gemma4_model(num_layers=30, num_shared=6)
        cache = make_prompt_cache(model)
        self.assertEqual(len(cache), 24)

        rng = np.random.default_rng(21)
        n_tok = 6
        layers_kv = {
            lid: (
                rng.normal(0.0, 0.3, size=(n_tok, 2, 512)).astype(np.float32),
                rng.normal(0.0, 0.3, size=(n_tok, 2, 512)).astype(np.float32),
            )
            for lid in (5, 11, 17, 23)
        }
        blob = encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=n_tok,
            layers_kv=layers_kv,
            layer_quants={
                5: KvQuantKind.INT4_G32,
                11: KvQuantKind.INT4_G32,
                17: KvQuantKind.INT4_G32,
                23: KvQuantKind.INT8_G32,
            },
            strict_bolt_geometry=True,
        )
        page = parse_mkkv(blob, strict_bolt_geometry=True)
        res = hydrate_prompt_cache(model, cache, page, pos_offset=0)
        self.assertEqual(res.format, "mkkv_v2")
        self.assertEqual(res.populated_layers, (5, 11, 17, 23))
        self.assertEqual(len(res.untouched_swa_layers), 20)

        for lid in range(24):
            if lid in (5, 11, 17, 23):
                self.assertIsInstance(cache[lid], KVCache)
                self.assertEqual(cache[lid].offset, n_tok)
                k, v = cache[lid].keys_and_values()
                self.assertEqual(k.shape, (1, 2, n_tok, 512))
                self.assertEqual(v.shape, (1, 2, n_tok, 512))
            else:
                self.assertIsInstance(cache[lid], RotatingKVCache)
                self.assertTrue(cache[lid].empty())
                self.assertEqual(cache[lid].offset, 0)
                self.assertEqual(cache[lid].nbytes, 0)

        # Real MLX forward pass: 3-token continuation prefill + 2 single-token decode steps.
        cont = mx.array([[4, 9, 12]], dtype=mx.int32)
        logits = model(cont, cache=cache)
        mx.eval(logits)
        self.assertEqual(logits.shape, (1, 3, 64))
        self.assertTrue(bool(mx.all(mx.isfinite(logits)).item()))
        for lid in (5, 11, 17, 23):
            self.assertEqual(cache[lid].offset, n_tok + 3)
        for lid in res.untouched_swa_layers:
            self.assertEqual(cache[lid].offset, 3)

        for step in range(2):
            nxt = mx.argmax(logits[:, -1:, :], axis=-1)
            logits = model(nxt, cache=cache)
            mx.eval(logits)
            self.assertTrue(bool(mx.all(mx.isfinite(logits)).item()))
            for lid in (5, 11, 17, 23):
                self.assertEqual(cache[lid].offset, n_tok + 4 + step)
            for lid in res.untouched_swa_layers:
                self.assertEqual(cache[lid].offset, 4 + step)

    def test_bolt_pos_offset_rebasing_after_system_prompt(self):
        mx.random.seed(11)
        model = self._make_bolt_gemma4_model(num_layers=24, num_shared=0)
        cache = make_prompt_cache(model)

        # Prefill a 5-token system prompt first.
        sys_tokens = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
        _ = model(sys_tokens, cache=cache)
        mx.eval([c.state for c in cache])
        self.assertEqual(cache[5].offset, 5)
        self.assertEqual(cache[0].offset, 5)
        swa_l0_before = np.asarray(cache[0].keys_and_values()[0]).copy()

        # Hydrate a pos_base=0 sparse page at pos_offset=5.
        rng = np.random.default_rng(55)
        n_tok = 4
        layers_kv = {
            lid: (
                rng.normal(0.0, 0.25, size=(n_tok, 2, 512)).astype(np.float32),
                rng.normal(0.0, 0.25, size=(n_tok, 2, 512)).astype(np.float32),
            )
            for lid in (5, 11, 17, 23)
        }
        blob = encode_mkkv_v1(
            scope="fa_5_11_17_23",
            quant=KvQuantKind.BF16,
            n_tokens=n_tok,
            layers_kv=layers_kv,
            strict_bolt_geometry=True,
        )
        page = parse_mkkv(blob, strict_bolt_geometry=True)
        res = hydrate_prompt_cache(model, cache, page, pos_offset=5)
        self.assertEqual(res.pos_offset, 5)

        # Global layers now have 5 + 4 = 9 tokens with RoPE-rebased keys at [5..9).
        expected_k5 = rebase_partial_rope_keys(
            page.layers[0].k, delta_pos=5, rope_dim=128, rope_base=1_000_000.0
        )
        for lid in (5, 11, 17, 23):
            self.assertEqual(cache[lid].offset, 9)
        got_k5_tail = np.transpose(
            np.asarray(cache[5].keys_and_values()[0])[0, :, 5:9, :], (1, 0, 2)
        )
        self.assertLess(np.max(np.abs(got_k5_tail - expected_k5)), 1e-5)

        # SWA layers remained completely untouched at offset 5.
        self.assertEqual(cache[0].offset, 5)
        self.assertTrue(
            np.array_equal(np.asarray(cache[0].keys_and_values()[0]), swa_l0_before)
        )

        # Continuation runs cleanly after rebased injection.
        logits = model(mx.array([[7, 8]], dtype=mx.int32), cache=cache)
        mx.eval(logits)
        self.assertTrue(bool(mx.all(mx.isfinite(logits)).item()))
        self.assertEqual(cache[5].offset, 11)
        self.assertEqual(cache[0].offset, 7)

    def test_qwen4_mhsp_v1_v2_hydration_exact_continuation_parity(self):
        mx.random.seed(19)
        text_cfg = {
            "hidden_size": 16,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 64,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.25},
            "eos_token_id": 63,
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "hc_count": 2,
            "hc_lowrank": 4,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_budget": 8,
            "indexer_compress_ratio": 4,
            "ngram_size": 3,
            "heads_per_ngram": 1,
            "ngram_vocab_size_base": 17,
            "ple_embed_dim": 8,
            "ple_layer_ids": [2],  # 1-indexed -> 0-indexed layer 1
            "ple_conv_kernel_size": 3,
            "full_attention_interval": 4,  # layer 3 is full_attention (QSA)
            "sparse_attention": True,
            "sparse_prefill_fused": False,
        }
        model = qwen4_exp.Model(
            qwen4_exp.ModelArgs(model_type="qwen4_exp", text_config=text_cfg)
        )
        ref_cache = model.make_cache()
        # 12 prefix tokens (> indexer_budget=8) exercises live QSA sparse block selection!
        prefix_ids = [1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45]
        cont_ids = [3, 7, 11]
        _ = model(mx.array([prefix_ids], dtype=mx.int32), cache=ref_cache)
        mx.eval([c.state for c in ref_cache])

        # Capture live MLX cache into a real MHSP page.
        n_pos = len(prefix_ids)
        hdr = Qwen4Header(
            hidden=16,
            n_layers=4,
            n_qsa=1,
            n_gdn=3,
            n_kv_heads=2,
            head_dim=32,
            idx_hd=16,
            idx_kpool=4,
            ple_index=1,
            hc=2,
            gdn_nk=2,
            gdn_nv=2,
            gdn_dk=8,
            gdn_dv=8,
            gdn_dconv=4,
            ple_conv_k=3,
            ple_ngram=3,
            vocab=64,
            kv_type=Qwen4KvType.F16,
            has_mtp=0,
        )
        layer_states = []
        ple_conv_np = None
        for lid, c in enumerate(ref_cache):
            if isinstance(c, CacheList):
                k_mx, v_mx = c[0].keys_and_values()
                k_t = np.transpose(np.asarray(k_mx, dtype=np.float32)[0], (1, 0, 2))
                v_t = np.transpose(np.asarray(v_mx, dtype=np.float32)[0], (1, 0, 2))
                idx_k, idx_v = c[1].keys_and_values()
                idx_k_np = np.asarray(idx_k, dtype=np.float32)[0, 0]
                idx_v_np = np.asarray(idx_v, dtype=np.float32)[0, 0]
                ring = np.zeros((MHSP_INDEXER_RING_ENTRIES, 16), dtype=np.float32)
                for p in range(n_pos):
                    ring[p & 63] = idx_k_np[p]
                pooled = idx_v_np[3 : (n_pos // 4) * 4 : 4].copy()
                layer_states.append(
                    Qwen4LayerState(
                        row=Qwen4LayerRow(
                            layer_id=lid,
                            layer_type=2,
                            presence=MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                            pool_stride=4,
                            n_pool=n_pos // 4,
                        ),
                        k_bytes=encode_hybrid_kv_tensor(k_t, Qwen4KvType.F16),
                        v_bytes=encode_hybrid_kv_tensor(v_t, Qwen4KvType.F16),
                        indexer=Qwen4IndexerState(ring=ring, pooled_keys=pooled),
                    )
                )
            else:
                conv_np = np.asarray(c[0], dtype=np.float32)[0]
                state_np = np.asarray(c[1], dtype=np.float32)[0]
                if lid == 1:
                    ple_conv_np = np.asarray(c[2], dtype=np.float32)[0].reshape(
                        hdr.ple_conv_k - 1, hdr.ple_ngram, hdr.hc, hdr.hidden
                    )
                layer_states.append(
                    Qwen4LayerState(
                        row=Qwen4LayerRow(
                            layer_id=lid,
                            layer_type=1,
                            presence=MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                            pool_stride=1,
                            n_pool=n_pos,
                        ),
                        gdn=Qwen4GdnState(conv_state=conv_np, state=state_np),
                    )
                )

        page = Qwen4StatePage(
            envelope=HybridEnvelope(
                magic=MHSP_MAGIC,
                version=1,
                flags=0,
                header_bytes=HYBRID_ENVELOPE_BYTES + 76,
                payload_bytes=0,
                n_pos=n_pos,
                tmax=64,
                model_fingerprint=_fp(1),
                tokenizer_fingerprint=_fp(2),
                adapter_fingerprint=_fp(3),
                prefix_token_sha256=hashlib.sha256(
                    np.array(prefix_ids, dtype="<i4").tobytes()
                ).digest(),
            ),
            header=hdr,
            layers=tuple(layer_states),
            ple_conv=ple_conv_np,
            tok_hist=np.array(prefix_ids, dtype=np.int32),
            last_h_nextn=np.zeros((hdr.hc, hdr.hidden), dtype=np.float32),
        )

        # Reference continuation from live MLX cache.
        ref_logits = model(mx.array([cont_ids], dtype=mx.int32), cache=ref_cache)
        mx.eval(ref_logits)
        ref_np = np.asarray(ref_logits, dtype=np.float32)

        for q in (HybridRecurrentQuant.FP32, HybridRecurrentQuant.INT8_G32):
            blob = encode_mhsp(page, q)
            parsed = parse_mhsp(blob)
            fresh_cache = model.make_cache()
            res = hydrate_prompt_cache(model, fresh_cache, parsed)
            self.assertEqual(res.populated_layers, (3,))
            self.assertEqual(res.recurrent_layers, (0, 1, 2))
            # GDN recurrent state must ALWAYS restore to FP32!
            for lid in (0, 1, 2):
                self.assertEqual(fresh_cache[lid][1].dtype, mx.float32)
            # PLE slot 3 holds trailing tokens XOR'd with eos_token_id=63.
            self.assertEqual((fresh_cache[1][3] ^ 63).tolist(), [[41, 45]])
            got_logits = model(mx.array([cont_ids], dtype=mx.int32), cache=fresh_cache)
            mx.eval(got_logits)
            got_np = np.asarray(got_logits, dtype=np.float32)
            self.assertGreater(_cosine(ref_np, got_np), 0.9999)
            self.assertEqual(
                np.argmax(ref_np, axis=-1).tolist(),
                np.argmax(got_np, axis=-1).tolist(),
            )

    def test_cascade3_chsp_v1_v2_hydration_exact_continuation_parity(self):
        mx.random.seed(23)
        args = nemotron_h.ModelArgs(
            model_type="nemotron_h",
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            max_position_embeddings=128,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=32,
            attention_bias=False,
            mamba_num_heads=2,
            mamba_head_dim=16,
            mamba_proj_bias=False,
            ssm_state_size=8,
            conv_kernel=4,
            n_groups=2,
            mlp_bias=False,
            layer_norm_epsilon=1e-5,
            use_bias=False,
            use_conv_bias=True,
            hybrid_override_pattern=["M", "-", "M", "*", "-"],
        )
        model = nemotron_h.Model(args)
        ref_cache = model.make_cache()
        self.assertEqual(len(ref_cache), 3)  # M, M, *
        prefix_ids = [2, 4, 6, 8, 10, 12]
        cont_ids = [14, 16, 18]
        _ = model(mx.array([prefix_ids], dtype=mx.int32), cache=ref_cache)
        mx.eval([c.state for c in ref_cache])

        n_pos = len(prefix_ids)
        hdr = CascadeHeader(
            hidden=32,
            n_mamba=2,
            n_attn=1,
            n_heads=2,
            n_kv_heads=2,
            head_dim=32,
            rope_dim=0,
            ssm_conv_kernel=4,
            ssm_inner_size=32,
            ssm_n_groups=2,
            ssm_state_size=8,
            ssm_n_heads=2,
            ssm_head_dim=16,
            kv_type=CascadeKvType.Q8_0,
            last_hidden_valid=1,
            position_contract=b"engine_post_rope",
            layer_pattern=b"M-M*-",
        )
        mamba_layers = tuple(
            CascadeMambaLayer(
                conv_state=np.asarray(ref_cache[i][0], dtype=np.float32)[0],
                ssm_state=np.asarray(ref_cache[i][1], dtype=np.float32)[0],
            )
            for i in (0, 1)
        )
        k_mx, v_mx = ref_cache[2].keys_and_values()
        k_t = np.transpose(np.asarray(k_mx, dtype=np.float32)[0], (1, 0, 2))
        v_t = np.transpose(np.asarray(v_mx, dtype=np.float32)[0], (1, 0, 2))
        page = CascadeStatePage(
            envelope=HybridEnvelope(
                magic=CHSP_MAGIC,
                version=1,
                flags=0,
                header_bytes=HYBRID_ENVELOPE_BYTES
                + 58
                + len(hdr.position_contract)
                + len(hdr.layer_pattern),
                payload_bytes=0,
                n_pos=n_pos,
                tmax=128,
                model_fingerprint=_fp(5),
                tokenizer_fingerprint=_fp(6),
                adapter_fingerprint=_fp(7),
                prefix_token_sha256=_fp(8),
            ),
            header=hdr,
            mamba_layers=mamba_layers,
            attn_layers=(
                CascadeAttnLayer(
                    k_bytes=encode_hybrid_kv_tensor(k_t, CascadeKvType.Q8_0),
                    v_bytes=encode_hybrid_kv_tensor(v_t, CascadeKvType.Q8_0),
                ),
            ),
            last_hidden=np.zeros((32,), dtype=np.float32),
        )

        ref_logits = model(mx.array([cont_ids], dtype=mx.int32), cache=ref_cache)
        mx.eval(ref_logits)
        ref_np = np.asarray(ref_logits, dtype=np.float32)

        for q in (HybridRecurrentQuant.FP32, HybridRecurrentQuant.INT8_G32):
            blob = encode_chsp(page, q)
            parsed = parse_chsp(blob)
            fresh_cache = model.make_cache()
            res = hydrate_prompt_cache(model, fresh_cache, parsed)
            self.assertEqual(res.recurrent_layers, (0, 1))
            self.assertEqual(res.populated_layers, (2,))
            for i in (0, 1):
                self.assertEqual(fresh_cache[i][1].dtype, mx.float32)
            self.assertEqual(fresh_cache[2].offset, n_pos)
            got_logits = model(mx.array([cont_ids], dtype=mx.int32), cache=fresh_cache)
            mx.eval(got_logits)
            got_np = np.asarray(got_logits, dtype=np.float32)
            self.assertGreater(_cosine(ref_np, got_np), 0.9999)
            self.assertEqual(
                np.argmax(ref_np, axis=-1).tolist(),
                np.argmax(got_np, axis=-1).tolist(),
            )


class TestMongrelKVFailClosedSecurity(unittest.TestCase):
    """Fail-closed negative, corruption, fingerprint, path, and isolation tests."""

    def _sample_mkkv_v2(self) -> bytes:
        rng = np.random.default_rng(3)
        layers_kv = {
            lid: (
                rng.normal(0.0, 0.5, size=(2, 2, 512)).astype(np.float32),
                rng.normal(0.0, 0.5, size=(2, 2, 512)).astype(np.float32),
            )
            for lid in (5, 11, 17, 23)
        }
        return encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=2,
            layers_kv=layers_kv,
            layer_quants={
                5: KvQuantKind.INT4_G32,
                11: KvQuantKind.INT4_G32,
                17: KvQuantKind.INT4_G32,
                23: KvQuantKind.INT8_G32,
            },
            strict_bolt_geometry=True,
        )

    def test_corrupt_crc_truncated_trailing_magic_version(self):
        blob = self._sample_mkkv_v2()
        good_crc = compute_crc32(blob)
        self.assertEqual(verify_crc32(blob, good_crc), good_crc)
        with self.assertRaises(MongrelKVIntegrityError):
            verify_crc32(blob, good_crc ^ 1)

        # Truncation & trailing bytes fail closed.
        for cut in (0, 3, 19, MKKV_HEADER_BYTES + 10, len(blob) - 1):
            with self.assertRaises(MongrelKVValidationError):
                parse_mongrelkv_page(blob[:cut])
        with self.assertRaises(MongrelKVValidationError):
            parse_mongrelkv_page(blob + b"\x00")

        # Wrong magic / version / v2 quant sentinel / v2 layer_quant_id == 0 / non-zero flags.
        bad_magic = b"NOPE" + blob[4:]
        with self.assertRaises(MongrelKVValidationError):
            parse_mongrelkv_page(bad_magic)
        bad_ver = blob[:4] + struct.pack("<H", 3) + blob[6:]
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bad_ver)
        bad_v2_q = blob[:7] + b"\x01" + blob[8:]
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bad_v2_q)
        bad_v2_lq0 = bytearray(blob)
        bad_v2_lq0[MKKV_HEADER_BYTES + 4] = 0
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bytes(bad_v2_lq0))
        bad_flags = blob[:18] + struct.pack("<H", 1) + blob[20:]
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bad_flags)

        # Cross-family magic dispatch fails closed.
        mhsp_b = encode_mhsp(_build_rust_parity_mhsp(), HybridRecurrentQuant.FP32)
        chsp_b = encode_chsp(_build_rust_parity_chsp(), HybridRecurrentQuant.FP32)
        with self.assertRaises(MongrelKVValidationError):
            parse_chsp(mhsp_b)
        with self.assertRaises(MongrelKVValidationError):
            parse_mhsp(chsp_b)
        with self.assertRaises(MongrelKVValidationError):
            parse_mhsp(blob)

    def test_nan_inf_and_adversarial_int8_g32_rejected(self):
        # MKKV BF16 NaN (0x7FC0) and FP16 scale Inf (0x7C00) rejected.
        layers_kv = {
            lid: (
                np.zeros((1, 2, 64), dtype=np.float32),
                np.zeros((1, 2, 64), dtype=np.float32),
            )
            for lid in (5, 11, 17, 23)
        }
        bf16_blob = bytearray(
            encode_mkkv_v1(
                scope="fa_5_11_17_23",
                quant=KvQuantKind.BF16,
                n_tokens=1,
                layers_kv=layers_kv,
            )
        )
        bf16_blob[MKKV_HEADER_BYTES + 22 : MKKV_HEADER_BYTES + 24] = struct.pack(
            "<H", 0x7FC0
        )
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bytes(bf16_blob))

        q8_blob = bytearray(
            encode_mkkv_v1(
                scope="fa_5_11_17_23",
                quant=KvQuantKind.INT8_G32,
                n_tokens=1,
                layers_kv=layers_kv,
            )
        )
        # First layer scales start at header(20) + desc(22) + k_data(128) + v_data(128).
        sc_off = MKKV_HEADER_BYTES + 22 + 128 + 128
        q8_blob[sc_off : sc_off + 2] = struct.pack("<H", 0x7C00)
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bytes(q8_blob))

        # Adversarial Int8Group32 recurrent state decode bytes all fail closed.
        for bad_raw in (
            bytes([0x00, 0x80, 0x00, 0x00]),  # -0.0 negative scale
            bytes([0x01, 0x80, 0x01, 0x00]),  # negative subnormal scale
            bytes([0x00, 0x7C, 0x01, 0x00]),  # +Inf scale
            bytes([0x00, 0x7E, 0x01, 0x00]),  # NaN scale
            bytes([0x00, 0x00, 0x01, 0x00]),  # zero scale with non-zero q
            bytes([0x00, 0x3C, 0x80, 0x00]),  # non-canonical q == -128
        ):
            with self.assertRaises(MongrelKVValidationError):
                dequantize_recurrent_state(bad_raw, 2, HybridRecurrentQuant.INT8_G32)

        # Non-finite BF16 (+Inf = 0x7F80) and RNE BF16 overflow rejected.
        with self.assertRaises(MongrelKVValidationError):
            dequantize_recurrent_state(b"\x80\x7f", 1, HybridRecurrentQuant.BF16)
        f32_bf16_ov = struct.unpack("<f", struct.pack("<I", 0x7F7F8000))[0]
        with self.assertRaises(MongrelKVValidationError):
            quantize_recurrent_state([f32_bf16_ov], HybridRecurrentQuant.BF16)

        # CHSP kv_type 2 (F32) and MHSP enable_thinking=1 rejected.
        chsp_b = bytearray(
            encode_chsp(_build_rust_parity_chsp(), HybridRecurrentQuant.FP32)
        )
        chsp_b[HYBRID_ENVELOPE_BYTES + 52] = 2  # kv_type = 2 (F32)
        with self.assertRaises(MongrelKVValidationError):
            parse_chsp(bytes(chsp_b))
        mhsp_b = bytearray(
            encode_mhsp(_build_rust_parity_mhsp(), HybridRecurrentQuant.FP32)
        )
        mhsp_b[6:8] = struct.pack("<H", HYBRID_FLAG_ENABLE_THINKING)
        with self.assertRaises(MongrelKVValidationError):
            parse_mhsp(bytes(mhsp_b))

    def test_crafted_huge_layer_counts_rejected_before_alloc(self):
        mhsp_b = bytearray(
            encode_mhsp(_build_rust_parity_mhsp(), HybridRecurrentQuant.FP32)
        )
        mhsp_b[HYBRID_ENVELOPE_BYTES + 4 : HYBRID_ENVELOPE_BYTES + 8] = struct.pack(
            "<I", 0xFFFFFFFF
        )
        with self.assertRaises(MongrelKVValidationError):
            parse_mhsp(bytes(mhsp_b))

        chsp_b = bytearray(
            encode_chsp(_build_rust_parity_chsp(), HybridRecurrentQuant.FP32)
        )
        chsp_b[HYBRID_ENVELOPE_BYTES + 4 : HYBRID_ENVELOPE_BYTES + 8] = struct.pack(
            "<I", 100_000
        )
        with self.assertRaises(MongrelKVValidationError):
            parse_chsp(bytes(chsp_b))

    def test_manifest_crc32_system_prompt_and_base_fingerprint_enforcement(self):
        blob = self._sample_mkkv_v2()
        raw_text = b"synthetic memory page evidence\n"
        sys_sha = compute_system_prompt_sha256("You are a concise assistant.")
        base_fp = hashlib.sha256(b"bolt-e4b-base-v2").hexdigest()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            page_path = root / "doc1.mkkv"
            raw_path = root / "doc1.raw"
            man_path = root / "doc1.manifest.json"
            page_path.write_bytes(blob)
            raw_path.write_bytes(raw_text)
            manifest = _make_manifest(
                content_hash=compute_sha256_hex(raw_text),
                checksum=compute_combined_page_checksum(raw_text, blob),
                representation_kind="mongrel_kv",
                layer_set=[5, 11, 17, 23],
                system_prompt_sha256=sys_sha,
                base_fingerprint={"vo_basis_sha256": base_fp},
                enable_thinking=False,
            )
            man_path.write_text(json.dumps(manifest), encoding="utf-8")

            loaded = load_mongrelkv_page(
                "doc1.mkkv",
                allowed_dir=root,
                expected_crc32=compute_crc32(blob),
                expected_sha256=compute_sha256_hex(blob),
                expected_system_prompt_sha256=sys_sha,
                expected_base_fingerprint=base_fp,
                strict_bolt_geometry=True,
            )
            self.assertEqual(loaded.crc32, compute_crc32(blob))
            self.assertEqual(loaded.system_prompt_sha256, sys_sha)
            self.assertEqual(loaded.base_fingerprint, base_fp)

            # Wrong system_prompt_sha256 fails closed.
            with self.assertRaises(MongrelKVSecurityError):
                load_mongrelkv_page(
                    "doc1.mkkv",
                    allowed_dir=root,
                    expected_system_prompt_sha256=compute_system_prompt_sha256("wrong"),
                )
            # Wrong base_fingerprint fails closed.
            with self.assertRaises(MongrelKVSecurityError):
                load_mongrelkv_page(
                    "doc1.mkkv",
                    allowed_dir=root,
                    expected_base_fingerprint=hashlib.sha256(b"other").hexdigest(),
                )
            # Corrupt manifest combined checksum fails closed.
            bad_man = dict(manifest, checksum=hashlib.sha256(b"corrupt").hexdigest())
            man_path.write_text(json.dumps(bad_man), encoding="utf-8")
            with self.assertRaises(MongrelKVIntegrityError):
                load_mongrelkv_page("doc1.mkkv", allowed_dir=root)
            # Unknown / unsigned manifest field fails closed.
            unknown_man = dict(manifest, payload_crc32=f"{compute_crc32(blob):08x}")
            man_path.write_text(json.dumps(unknown_man), encoding="utf-8")
            with self.assertRaises(MongrelKVSecurityError):
                load_mongrelkv_page("doc1.mkkv", allowed_dir=root)

            # Missing manifest fails closed when system_prompt_sha256 or base_fingerprint required.
            man_path.unlink()
            with self.assertRaises(MongrelKVSecurityError):
                load_mongrelkv_page(
                    "doc1.mkkv", allowed_dir=root, expected_system_prompt_sha256=sys_sha
                )
            with self.assertRaises(MongrelKVSecurityError):
                load_mongrelkv_page(
                    "doc1.mkkv", allowed_dir=root, expected_base_fingerprint=base_fp
                )

    def test_path_traversal_and_symlink_escape_rejected(self):
        blob = self._sample_mkkv_v2()
        with tempfile.TemporaryDirectory() as outer:
            allowed = Path(outer) / "pages"
            allowed.mkdir()
            secret = Path(outer) / "secret.mkkv"
            secret.write_bytes(blob)
            link = allowed / "escape.mkkv"
            link.symlink_to(secret)

            for bad in (
                "../secret.mkkv",
                str(secret),
                "escape.mkkv",
                "a\\b.mkkv",
                "x\x00.mkkv",
                "",
            ):
                with self.assertRaises(MongrelKVSecurityError):
                    resolve_mongrelkv_page_path(bad, allowed)

    def test_out_of_range_and_layer_type_mismatch_fail_closed(self):
        blob = self._sample_mkkv_v2()
        page = parse_mkkv(blob, strict_bolt_geometry=True)

        # Out-of-range layer index (only 12 cache slots, page has layer 23).
        short_cache = [KVCache() for _ in range(12)]
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(None, short_cache, page)

        # Layer-type mismatch: global layer 5 aimed at RotatingKVCache or ArraysCache.
        wrong_cache = [RotatingKVCache(512) for _ in range(24)]
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(None, wrong_cache, page)
        wrong_cache2 = [ArraysCache(2) for _ in range(24)]
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(None, wrong_cache2, page)

        # Non-zero pos_offset rejected for scopes with local SWA layers.
        rng = np.random.default_rng(7)
        local_blob = encode_mkkv_v1(
            scope="fa_plus_22",
            quant=KvQuantKind.BF16,
            n_tokens=2,
            layers_kv={
                lid: (
                    rng.normal(
                        0.0, 0.2, size=(2, 2, 512 if is_global_layer(lid) else 256)
                    ).astype(np.float32),
                    rng.normal(
                        0.0, 0.2, size=(2, 2, 512 if is_global_layer(lid) else 256)
                    ).astype(np.float32),
                )
                for lid in SCOPE_LAYERS["fa_plus_22"]
            },
        )
        local_page = parse_mkkv(local_blob)
        full_cache = [
            KVCache() if is_global_layer(i) else RotatingKVCache(512) for i in range(24)
        ]
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(None, full_cache, local_page, pos_offset=4)

        # Non-zero pos_offset rejected for MHSP and CHSP.
        mhsp_page = parse_mhsp(encode_mhsp(_build_rust_parity_mhsp()))
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(
                None,
                [CacheList(KVCache(), KVCache()), ArraysCache(4)],
                mhsp_page,
                pos_offset=2,
            )
        chsp_page = parse_chsp(encode_chsp(_build_rust_parity_chsp()))
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(
                None,
                [ArraysCache(2), ArraysCache(2), KVCache()],
                chsp_page,
                pos_offset=2,
            )

        # Cache-key isolation helper produces strictly distinct keys across tenants/prompts/pages.
        h1 = compute_sha256_hex(b"page-a")
        h2 = compute_sha256_hex(b"page-b")
        s1 = compute_system_prompt_sha256("sys-1")
        s2 = compute_system_prompt_sha256("sys-2")
        k_a1 = compute_mongrelkv_cache_key(
            model_key="m", page_sha256=h1, system_prompt_sha256=s1, tenant_id="t1"
        )
        k_a2 = compute_mongrelkv_cache_key(
            model_key="m", page_sha256=h1, system_prompt_sha256=s1, tenant_id="t2"
        )
        k_s2 = compute_mongrelkv_cache_key(
            model_key="m", page_sha256=h1, system_prompt_sha256=s2, tenant_id="t1"
        )
        k_b1 = compute_mongrelkv_cache_key(
            model_key="m", page_sha256=h2, system_prompt_sha256=s1, tenant_id="t1"
        )
        self.assertEqual(len({k_a1, k_a2, k_s2, k_b1}), 4)


class TestMongrelKVCliAndServerWiring(unittest.TestCase):
    """CLI flag parsing, HTTP allowlist security, and LRUPromptCache isolation tests."""

    def test_generate_cli_defaults_noop_and_parses_mongrel_flags(self):
        parser = setup_generate_arg_parser()
        default_args = parser.parse_args([])
        self.assertIsNone(default_args.mongrel_kv_page)
        self.assertEqual(default_args.mongrel_kv_pos_offset, 0)
        self.assertIsNone(default_args.mongrel_kv_system_prompt_sha256)
        self.assertIsNone(default_args.mongrel_kv_base_fingerprint)

        parsed = parser.parse_args(
            [
                "--mongrel-kv-page",
                "/tmp/doc.mkkv",
                "--mongrel-kv-pos-offset",
                "16",
                "--mongrel-kv-system-prompt-sha256",
                "a" * 64,
                "--mongrel-kv-base-fingerprint",
                "b" * 64,
            ]
        )
        self.assertEqual(parsed.mongrel_kv_page, "/tmp/doc.mkkv")
        self.assertEqual(parsed.mongrel_kv_pos_offset, 16)
        self.assertEqual(parsed.mongrel_kv_system_prompt_sha256, "a" * 64)
        self.assertEqual(parsed.mongrel_kv_base_fingerprint, "b" * 64)

    def _make_handler(self, *, mongrel_kv_dir=None, mongrel_kv_page=None, body=None):
        handler = APIHandler.__new__(APIHandler)
        cli_args = SimpleNamespace(
            mongrel_kv_dir=mongrel_kv_dir,
            mongrel_kv_page=mongrel_kv_page,
            mongrel_kv_system_prompt_sha256=None,
            mongrel_kv_base_fingerprint=None,
            kv_bits=None,
        )
        handler.response_generator = SimpleNamespace(cli_args=cli_args)
        payload = body or {}
        handler.body = dict(payload)
        handler.stream = False
        handler.max_tokens = 16
        handler.temperature = 0.0
        handler.top_p = 1.0
        handler.top_k = 0
        handler.min_p = 0.0
        handler.num_draft_tokens = 0
        handler.repetition_penalty = 0.0
        handler.repetition_context_size = 20
        handler.presence_penalty = 0.0
        handler.presence_context_size = 20
        handler.frequency_penalty = 0.0
        handler.frequency_context_size = 20
        handler.logprobs = False
        handler.top_logprobs = -1
        handler.xtc_probability = 0.0
        handler.xtc_threshold = 0.1
        handler.requested_model = "default_model"
        handler.adapter = None
        handler.seed = None
        handler.logit_bias = None
        handler.stop = None
        handler.mongrel_kv_page = payload.get("mongrel_kv_page")
        handler.mongrel_kv_pos_offset = payload.get("mongrel_kv_pos_offset")
        handler.mongrel_kv_system_prompt_sha256 = payload.get(
            "mongrel_kv_system_prompt_sha256"
        )
        handler.mongrel_kv_base_fingerprint = payload.get("mongrel_kv_base_fingerprint")
        handler.mongrel_kv_args = None
        return handler

    def test_server_http_allowlist_and_noop_validation(self):
        # Default request without mongrel_kv_page -> no-op.
        h_noop = self._make_handler()
        h_noop.validate_model_parameters()
        self.assertIsNone(h_noop.mongrel_kv_args)

        # Request with mongrel_kv_page when --mongrel-kv-dir is unset -> rejected.
        h_disabled = self._make_handler(body={"mongrel_kv_page": "doc.mkkv"})
        with self.assertRaises(ValueError):
            h_disabled.validate_model_parameters()

        # Request with mongrel_kv_pos_offset without page -> rejected.
        h_orphan_off = self._make_handler(body={"mongrel_kv_pos_offset": 8})
        with self.assertRaises(ValueError):
            h_orphan_off.validate_model_parameters()

        # With --mongrel-kv-dir set, valid relative file succeeds while traversal fails closed.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "ok.mkkv").write_bytes(b"MKKV" + b"\x00" * 32)
            h_ok = self._make_handler(
                mongrel_kv_dir=str(root),
                body={"mongrel_kv_page": "ok.mkkv", "mongrel_kv_pos_offset": 0},
            )
            h_ok.validate_model_parameters()
            self.assertIsNotNone(h_ok.mongrel_kv_args)
            self.assertEqual(h_ok.mongrel_kv_args.page, "ok.mkkv")
            self.assertTrue(h_ok.mongrel_kv_args.from_request)

            h_trav = self._make_handler(
                mongrel_kv_dir=str(root),
                body={"mongrel_kv_page": "../ok.mkkv"},
            )
            with self.assertRaises(MongrelKVSecurityError):
                h_trav.validate_model_parameters()

    def test_server_response_generator_isolates_lru_prompt_cache(self):
        mx.random.seed(31)
        args_cfg = nemotron_h.ModelArgs(
            model_type="nemotron_h",
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            max_position_embeddings=128,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=32,
            attention_bias=False,
            mamba_num_heads=2,
            mamba_head_dim=16,
            mamba_proj_bias=False,
            ssm_state_size=8,
            conv_kernel=4,
            n_groups=2,
            mlp_bias=False,
            layer_norm_epsilon=1e-5,
            use_bias=False,
            use_conv_bias=True,
            hybrid_override_pattern=["M", "-", "M", "*", "-"],
        )
        model = nemotron_h.Model(args_cfg)

        class _FakeDetokenizer:
            def __init__(self):
                self.last_segment = ""

            def add_token(self, tok):
                self.last_segment = f"t{tok}"

            def finalize(self):
                self.last_segment = ""

        class _FakeTokenizer(TokenizerWrapper):
            def __init__(self):
                self._detokenizer = _FakeDetokenizer()

            has_chat_template = False
            has_thinking = False
            has_tool_calling = False
            tool_parser = None
            eos_token_ids = {63}
            bos_token = None
            structural_markers = ()
            response_transitions = {}
            response_initial_state = None

            @property
            def detokenizer(self):
                return _FakeDetokenizer()

            def encode(self, text, add_special_tokens=True):
                return [1, 2, 3]

        # Build a valid CHSP page for this nemotron_h model.
        pref_cache = model.make_cache()
        _ = model(mx.array([[5, 6, 7, 8]], dtype=mx.int32), cache=pref_cache)
        mx.eval([c.state for c in pref_cache])
        hdr = CascadeHeader(
            hidden=32,
            n_mamba=2,
            n_attn=1,
            n_heads=2,
            n_kv_heads=2,
            head_dim=32,
            rope_dim=0,
            ssm_conv_kernel=4,
            ssm_inner_size=32,
            ssm_n_groups=2,
            ssm_state_size=8,
            ssm_n_heads=2,
            ssm_head_dim=16,
            kv_type=CascadeKvType.F16,
            last_hidden_valid=1,
            position_contract=b"engine_post_rope",
            layer_pattern=b"M-M*-",
        )
        k_mx, v_mx = pref_cache[2].keys_and_values()
        chsp_blob = encode_chsp(
            CascadeStatePage(
                envelope=HybridEnvelope(
                    magic=CHSP_MAGIC,
                    version=1,
                    flags=0,
                    header_bytes=HYBRID_ENVELOPE_BYTES
                    + 58
                    + len(hdr.position_contract)
                    + len(hdr.layer_pattern),
                    payload_bytes=0,
                    n_pos=4,
                    tmax=128,
                    model_fingerprint=_fp(1),
                    tokenizer_fingerprint=_fp(2),
                    adapter_fingerprint=_fp(3),
                    prefix_token_sha256=_fp(4),
                ),
                header=hdr,
                mamba_layers=tuple(
                    CascadeMambaLayer(
                        conv_state=np.asarray(pref_cache[i][0], dtype=np.float32)[0],
                        ssm_state=np.asarray(pref_cache[i][1], dtype=np.float32)[0],
                    )
                    for i in (0, 1)
                ),
                attn_layers=(
                    CascadeAttnLayer(
                        k_bytes=encode_hybrid_kv_tensor(
                            np.transpose(
                                np.asarray(k_mx, dtype=np.float32)[0], (1, 0, 2)
                            ),
                            CascadeKvType.F16,
                        ),
                        v_bytes=encode_hybrid_kv_tensor(
                            np.transpose(
                                np.asarray(v_mx, dtype=np.float32)[0], (1, 0, 2)
                            ),
                            CascadeKvType.F16,
                        ),
                    ),
                ),
                last_hidden=np.zeros((32,), dtype=np.float32),
            ),
            HybridRecurrentQuant.INT8_G32,
        )

        with tempfile.TemporaryDirectory() as td:
            page_dir = Path(td)
            (page_dir / "state.chsp").write_bytes(chsp_blob)

            provider = SimpleNamespace(
                model=model,
                tokenizer=_FakeTokenizer(),
                draft_model=None,
                processor=None,
                model_key=("fake-nemotron", None, None),
                is_batchable=True,
                cli_args=SimpleNamespace(
                    prefill_step_size=64,
                    kv_bits=None,
                    kv_group_size=64,
                    quantized_kv_start=5000,
                    mongrel_kv_dir=str(page_dir),
                    mongrel_kv_page=None,
                ),
            )
            lru = LRUPromptCache(max_size=10)
            # Pre-seed a standard text cache entry under [1, 2, 3].
            sentinel_cache = model.make_cache()
            lru.insert_cache(provider.model_key, [1, 2, 3], sentinel_cache)
            self.assertEqual(len(lru), 1)

            rg = ResponseGenerator.__new__(ResponseGenerator)
            rg.model_provider = provider
            rg.prompt_cache = lru
            rg._is_distributed = False

            gen_args = GenerationArguments(
                model=ModelDescription("default_model", "default_model", None),
                sampling=SamplingArguments(0.0, 1.0, 0, 0.0, 0.0, 0.1),
                logits=LogitsProcessorArguments(None, 0.0, 20, 0.0, 20, 0.0, 20),
                stop_words=[],
                max_tokens=2,
                num_draft_tokens=0,
                logprobs=False,
                top_logprobs=-1,
                seed=None,
                chat_template_kwargs=None,
                mongrel_kv=MongrelKVArguments(page="state.chsp", from_request=True),
            )
            # Legacy args without mongrel_kv stay batchable; MongrelKV requests never batch.
            legacy_args = type("args", (object,), {"seed": None})
            self.assertTrue(rg._is_batchable(legacy_args))
            self.assertFalse(rg._is_batchable(gen_args))

            from queue import Queue

            rq = Queue()
            req = CompletionRequest("text", "hello", [], None, None)
            rg._serve_single(
                (rq, req, gen_args), mx.default_stream(mx.default_device())
            )

            items = []
            while not rq.empty():
                items.append(rq.get())
            self.assertFalse(any(isinstance(x, Exception) for x in items), items)
            ctx = items[0]
            self.assertEqual(ctx.prompt_cache_count, 0)
            # Shared LRUPromptCache was neither polluted nor replaced by the MongrelKV cache!
            self.assertEqual(len(lru), 1)
            cached, rest = lru.fetch_nearest_cache(provider.model_key, [1, 2, 3])
            self.assertEqual(rest, [])
            self.assertTrue(cached[2].empty())

    def test_server_cli_flags_and_base_vo_fingerprint_safetensors(self):
        srv_parser = setup_server_arg_parser()
        defaults = srv_parser.parse_args([])
        self.assertIsNone(defaults.mongrel_kv_page)
        self.assertIsNone(defaults.mongrel_kv_dir)
        self.assertIsNone(defaults.mongrel_kv_system_prompt_sha256)
        self.assertIsNone(defaults.mongrel_kv_base_fingerprint)

        # Verify compute_base_vo_fingerprint covers tail bytes in v2 schema.
        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td)
            (model_dir / "config.json").write_text(
                '{"model_type":"gemma4_text"}', encoding="utf-8"
            )
            w = mx.ones((64, 64), dtype=mx.float32)
            mx.save_safetensors(
                str(model_dir / "model.safetensors"),
                {"model.layers.5.self_attn.v_proj.weight": w},
            )
            fp_v2 = compute_base_vo_fingerprint(model_dir)
            fp_v1 = compute_base_vo_fingerprint(model_dir, max_bytes_per_tensor=4096)
            self.assertIsNotNone(fp_v2)
            self.assertEqual(len(fp_v2), 64)
            self.assertNotEqual(fp_v2, fp_v1)

            # Mutating tail bytes changes v2 fingerprint while v1 slice stays unchanged.
            w_mut = mx.array(np.ones((64, 64), dtype=np.float32))
            w_mut = w_mut.at[-1, -1].add(1.0)
            mx.save_safetensors(
                str(model_dir / "model.safetensors"),
                {"model.layers.5.self_attn.v_proj.weight": w_mut},
            )
            self.assertNotEqual(compute_base_vo_fingerprint(model_dir), fp_v2)
            self.assertEqual(
                compute_base_vo_fingerprint(model_dir, max_bytes_per_tensor=4096), fp_v1
            )

            # Valid mindfall_base_fingerprint.json loads cleanly; unknown schema fails closed.
            (model_dir / BASE_FINGERPRINT_FILENAME).write_text(
                json.dumps(
                    {"schema": BASE_FINGERPRINT_SCHEMA_V2, "vo_basis_sha256": fp_v2}
                ),
                encoding="utf-8",
            )
            self.assertEqual(read_base_fingerprint(model_dir)["vo_basis_sha256"], fp_v2)
            (model_dir / BASE_FINGERPRINT_FILENAME).write_text(
                json.dumps({"schema": "unknown.v99", "vo_basis_sha256": fp_v2}),
                encoding="utf-8",
            )
            with self.assertRaises(MongrelKVSecurityError):
                read_base_fingerprint(model_dir)

    def test_server_http_400_on_mongrel_kv_error(self):
        handler = self._make_handler()
        handler.request_id = "cmpl-test"
        handler.object_type = "text_completion"
        handler.requested_draft_model = "default_model"
        handler.chat_template_kwargs = None
        handler.stream_options = None
        handler.wfile = io.BytesIO()
        codes = []
        handler._set_completion_headers = lambda code=200: codes.append(code)
        handler.end_headers = lambda: None

        def _raise_mk(*_a, **_kw):
            raise MongrelKVSecurityError("bad fingerprint")

        handler.response_generator = SimpleNamespace(
            cli_args=handler.response_generator.cli_args,
            generate=_raise_mk,
        )
        req = CompletionRequest("text", "hi", [], None, None)
        handler.handle_completion(req, [])
        self.assertEqual(codes, [400])
        self.assertIn(b"bad fingerprint", handler.wfile.getvalue())

        # Also verify do_POST turns MongrelKVSecurityError from path traversal into HTTP 400.
        with tempfile.TemporaryDirectory() as td:
            post_h = self._make_handler(mongrel_kv_dir=td)
            post_h.path = "/v1/completions"
            body_bytes = json.dumps(
                {"prompt": "hi", "mongrel_kv_page": "../escape.mkkv"}
            ).encode()
            post_h.headers = {"Content-Length": str(len(body_bytes))}
            post_h.rfile = io.BytesIO(body_bytes)
            post_h.wfile = io.BytesIO()
            post_h.response_generator.cli_args.num_draft_tokens = 0
            post_h.response_generator.cli_args.max_tokens = 16
            post_h.response_generator.cli_args.temp = 0.0
            post_h.response_generator.cli_args.top_p = 1.0
            post_h.response_generator.cli_args.top_k = 0
            post_h.response_generator.cli_args.min_p = 0.0
            post_codes = []
            post_h._set_completion_headers = lambda code=200: post_codes.append(code)
            post_h.end_headers = lambda: None
            post_h.do_POST()
            self.assertEqual(post_codes, [400])
            self.assertIn(b"safe relative path", post_h.wfile.getvalue())

    def test_mkkv_v1_v2_rust_golden_parity(self):
        """Bit-exact CRC32 and SHA-256 parity against compiled Mindfall Rust MKKV encoders."""

        def _dyadic_tensor(seed: int) -> np.ndarray:
            n = 2 * 2 * 512
            idx = np.arange(n, dtype=np.int64)
            vals = (
                (((idx * 13 + seed * 7) % 31) - 15).astype(np.float32)
            ) * np.float32(0.0625)
            return vals.reshape(2, 2, 512)

        layers_kv = {
            lid: (_dyadic_tensor(i * 2 + 1), _dyadic_tensor(i * 2 + 2))
            for i, lid in enumerate((5, 11, 17, 23))
        }
        golden = {
            "mkkv_v1_bf16": (
                encode_mkkv_v1(
                    scope="fa_5_11_17_23",
                    quant=KvQuantKind.BF16,
                    n_tokens=2,
                    layers_kv=layers_kv,
                    strict_bolt_geometry=True,
                ),
                32876,
                0x44C8264F,
                "34fcb904eca751da8cbad85d42e866c0ef79eb35148652fad1cabee325701c78",
            ),
            "mkkv_v1_int8_g32": (
                encode_mkkv_v1(
                    scope="fa_5_11_17_23",
                    quant=KvQuantKind.INT8_G32,
                    n_tokens=2,
                    layers_kv=layers_kv,
                    strict_bolt_geometry=True,
                ),
                17516,
                0x7713B94D,
                "5c78d2e399eb0ecda09a1cffb9712b82a4cd2294c2df8667b84d8973ed4755d0",
            ),
            "mkkv_v1_int4_g32": (
                encode_mkkv_v1(
                    scope="fa_5_11_17_23",
                    quant=KvQuantKind.INT4_G32,
                    n_tokens=2,
                    layers_kv=layers_kv,
                    strict_bolt_geometry=True,
                ),
                9324,
                0xC382CF52,
                "f39aca7e5a6e3b8825630eaa76394f4c3626af0006b366aae93d161c0a063d4b",
            ),
            "mkkv_v2_l23q8_restq4": (
                encode_mkkv_v2(
                    scope="fa_5_11_17_23",
                    n_tokens=2,
                    layers_kv=layers_kv,
                    layer_quants={
                        5: KvQuantKind.INT4_G32,
                        11: KvQuantKind.INT4_G32,
                        17: KvQuantKind.INT4_G32,
                        23: KvQuantKind.INT8_G32,
                    },
                    strict_bolt_geometry=True,
                ),
                11380,
                0x28D119FD,
                "4e6c818f4c344ef92cc52278973f6b0fd115e5c4d5d98120a5729c62eb539da2",
            ),
        }
        for name, (blob, exp_len, exp_crc, exp_sha) in golden.items():
            self.assertEqual(len(blob), exp_len, name)
            self.assertEqual(compute_crc32(blob), exp_crc, name)
            self.assertEqual(compute_sha256_hex(blob), exp_sha, name)
            parsed = parse_mkkv(blob, strict_bolt_geometry=True)
            self.assertEqual(parsed.layer_ids, (5, 11, 17, 23))

    def test_system_prompt_sha256_strict_enforcement_and_structured_content(self):
        rng = np.random.default_rng(71)
        blob = encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=2,
            layers_kv={
                lid: (
                    rng.normal(0.0, 0.25, size=(2, 2, 512)).astype(np.float32),
                    rng.normal(0.0, 0.25, size=(2, 2, 512)).astype(np.float32),
                )
                for lid in (5, 11, 17, 23)
            },
            layer_quants={
                5: KvQuantKind.INT4_G32,
                11: KvQuantKind.INT4_G32,
                17: KvQuantKind.INT4_G32,
                23: KvQuantKind.INT8_G32,
            },
        )
        s1 = "You are a strict verifier."
        s1_sha = compute_system_prompt_sha256(s1)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sys.mkkv"
            p.write_bytes(blob)
            (Path(td) / "sys.manifest.json").write_text(
                json.dumps(_make_manifest(system_prompt_sha256=s1_sha)),
                encoding="utf-8",
            )
            loaded = load_mongrelkv_page(p)

            # Matching plain string passes; omitted/empty system prompt fails closed!
            verify_effective_system_prompt(loaded, s1)
            with self.assertRaises(MongrelKVSecurityError):
                verify_effective_system_prompt(loaded, None)
            with self.assertRaises(MongrelKVSecurityError):
                verify_effective_system_prompt(loaded, "")

            # Even when explicit policy matches manifest, conflicting effective prompt fails closed!
            with self.assertRaises(MongrelKVSecurityError):
                verify_effective_system_prompt(
                    loaded, "Conflicting prompt", expected_system_prompt_sha256=s1_sha
                )

            # Structured OpenAI text fragments extract cleanly; non-text or non-str fail closed.
            self.assertEqual(
                extract_chat_system_prompt(
                    [
                        {
                            "role": "system",
                            "content": [
                                {"type": "text", "text": "You are "},
                                {"type": "text", "text": "a strict verifier."},
                            ],
                        },
                        {"role": "user", "content": "hi"},
                    ]
                ),
                s1,
            )
            with self.assertRaises(MongrelKVSecurityError):
                extract_chat_system_prompt(
                    [
                        {
                            "role": "system",
                            "content": [{"type": "image_url", "image_url": "data:..."}],
                        }
                    ]
                )
            with self.assertRaises(MongrelKVSecurityError):
                extract_chat_system_prompt([{"role": "system", "content": 12345}])

            # Manifest binding empty system prompt allows omitted system prompt.
            p_empty = Path(td) / "empty_sys.mkkv"
            p_empty.write_bytes(blob)
            (Path(td) / "empty_sys.manifest.json").write_text(
                json.dumps(
                    _make_manifest(
                        system_prompt_sha256=compute_system_prompt_sha256("")
                    )
                ),
                encoding="utf-8",
            )
            verify_effective_system_prompt(load_mongrelkv_page(p_empty), None)

    def test_server_and_cli_pos_offset_gt_zero_and_local_base_fp_auto_enforce(self):
        mx.random.seed(61)
        layer_types = [
            "full_attention" if i in (5, 11, 17, 23) else "sliding_attention"
            for i in range(24)
        ]
        args_cfg = gemma4_text.ModelArgs(
            model_type="gemma4_text",
            hidden_size=64,
            num_hidden_layers=24,
            intermediate_size=64,
            num_attention_heads=2,
            head_dim=32,
            global_head_dim=64,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            sliding_window=16,
            vocab_size=64,
            layer_types=layer_types,
            num_kv_shared_layers=0,
            attention_k_eq_v=False,
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "type": "default"},
                "full_attention": {
                    "rope_theta": 1_000_000.0,
                    "partial_rotary_factor": 0.25,
                    "type": "proportional",
                },
            },
        )
        model = gemma4_text.Model(args_cfg)
        page_tokens = [10, 11, 12]
        page_cache = model.make_cache()
        _ = model(mx.array([page_tokens], dtype=mx.int32), cache=page_cache)
        mx.eval([c.state for c in page_cache])
        layers_kv = {}
        for lid in (5, 11, 17, 23):
            k_mx, v_mx = page_cache[lid].keys_and_values()
            layers_kv[lid] = (
                np.transpose(np.asarray(k_mx, dtype=np.float32)[0], (1, 0, 2)),
                np.transpose(np.asarray(v_mx, dtype=np.float32)[0], (1, 0, 2)),
            )
        mkkv_blob = encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=len(page_tokens),
            layers_kv=layers_kv,
            layer_quants={
                5: KvQuantKind.INT4_G32,
                11: KvQuantKind.INT4_G32,
                17: KvQuantKind.INT4_G32,
                23: KvQuantKind.INT8_G32,
            },
        )

        # Direct prepare_and_hydrate_prompt_cache with pos_offset > 0 works & rejects short prompts.
        parsed_page = parse_mkkv(mkkv_blob)
        cache, cont, res = prepare_and_hydrate_prompt_cache(
            model, [1, 2, 3, 4, 5, 6], parsed_page, pos_offset=4
        )
        self.assertEqual(cont, [5, 6])
        self.assertEqual(res.pos_offset, 4)
        self.assertEqual(cache[5].offset, 4 + len(page_tokens))
        self.assertEqual(cache[0].offset, 4)
        with self.assertRaises(MongrelKVValidationError):
            prepare_and_hydrate_prompt_cache(
                model, [1, 2, 3, 4], parsed_page, pos_offset=4
            )
        with self.assertRaises(MongrelKVCompatibilityError):
            prepare_and_hydrate_prompt_cache(
                model,
                [1, 2, 3, 4, 5],
                _build_rust_parity_chsp(),
                pos_offset=2,
            )

        # End-to-end server _serve_single with pos_offset > 0 + auto local base_fingerprint enforcement.
        class _FakeDetok:
            def __init__(self):
                self.last_segment = ""

            def add_token(self, tok):
                self.last_segment = f"t{tok}"

            def finalize(self):
                self.last_segment = ""

        class _FakeTok(TokenizerWrapper):
            def __init__(self):
                self._detokenizer = _FakeDetok()

            has_chat_template = False
            has_thinking = False
            has_tool_calling = False
            tool_parser = None
            eos_token_ids = {63}
            bos_token = None
            structural_markers = ()
            response_transitions = {}
            response_initial_state = None

            @property
            def detokenizer(self):
                return _FakeDetok()

            def encode(self, text, add_special_tokens=True):
                return [1, 2, 3, 4, 5, 6]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_dir = root / "local_model"
            page_dir = root / "pages"
            model_dir.mkdir()
            page_dir.mkdir()
            good_fp = hashlib.sha256(b"local-bolt-vo").hexdigest()
            bad_fp = hashlib.sha256(b"other-bolt-vo").hexdigest()
            (model_dir / BASE_FINGERPRINT_FILENAME).write_text(
                json.dumps(
                    {"schema": BASE_FINGERPRINT_SCHEMA_V2, "vo_basis_sha256": good_fp}
                ),
                encoding="utf-8",
            )
            (page_dir / "ok.mkkv").write_bytes(mkkv_blob)
            (page_dir / "ok.manifest.json").write_text(
                json.dumps(
                    _make_manifest(base_fingerprint={"vo_basis_sha256": good_fp})
                ),
                encoding="utf-8",
            )
            (page_dir / "bad_fp.mkkv").write_bytes(mkkv_blob)
            (page_dir / "bad_fp.manifest.json").write_text(
                json.dumps(
                    _make_manifest(base_fingerprint={"vo_basis_sha256": bad_fp})
                ),
                encoding="utf-8",
            )

            # Matching local fingerprint passes; mismatched fails closed even without explicit flag!
            verify_local_model_base_fingerprint(
                load_mongrelkv_page(page_dir / "ok.mkkv"), model_dir
            )
            with self.assertRaises(MongrelKVSecurityError):
                verify_local_model_base_fingerprint(
                    load_mongrelkv_page(page_dir / "bad_fp.mkkv"), model_dir
                )

            provider = SimpleNamespace(
                model=model,
                tokenizer=_FakeTok(),
                draft_model=None,
                processor=None,
                model_key=(str(model_dir), None, None),
                is_batchable=True,
                cli_args=SimpleNamespace(
                    model=str(model_dir),
                    prefill_step_size=64,
                    kv_bits=None,
                    kv_group_size=64,
                    quantized_kv_start=5000,
                    mongrel_kv_dir=str(page_dir),
                    mongrel_kv_page=None,
                ),
            )
            rg = ResponseGenerator.__new__(ResponseGenerator)
            rg.model_provider = provider
            rg.prompt_cache = LRUPromptCache(max_size=10)
            rg._is_distributed = False

            from queue import Queue

            # pos_offset = 4 succeeds end-to-end on real gemma4_text with matching local base fp!
            gen_ok = GenerationArguments(
                model=ModelDescription(str(model_dir), "default_model", None),
                sampling=SamplingArguments(0.0, 1.0, 0, 0.0, 0.0, 0.1),
                logits=LogitsProcessorArguments(None, 0.0, 20, 0.0, 20, 0.0, 20),
                stop_words=[],
                max_tokens=2,
                num_draft_tokens=0,
                logprobs=False,
                top_logprobs=-1,
                seed=None,
                chat_template_kwargs=None,
                mongrel_kv=MongrelKVArguments(
                    page="ok.mkkv", pos_offset=4, from_request=True
                ),
            )
            rq_ok = Queue()
            rg._serve_single(
                (rq_ok, CompletionRequest("text", "sys+user", [], None, None), gen_ok),
                mx.default_stream(mx.default_device()),
            )
            items_ok = []
            while not rq_ok.empty():
                items_ok.append(rq_ok.get())
            self.assertFalse(any(isinstance(x, Exception) for x in items_ok), items_ok)

            # Mismatched local model base_fingerprint fails closed in _serve_single!
            gen_bad = GenerationArguments(
                model=ModelDescription(str(model_dir), "default_model", None),
                sampling=SamplingArguments(0.0, 1.0, 0, 0.0, 0.0, 0.1),
                logits=LogitsProcessorArguments(None, 0.0, 20, 0.0, 20, 0.0, 20),
                stop_words=[],
                max_tokens=2,
                num_draft_tokens=0,
                logprobs=False,
                top_logprobs=-1,
                seed=None,
                chat_template_kwargs=None,
                mongrel_kv=MongrelKVArguments(
                    page="bad_fp.mkkv", pos_offset=4, from_request=True
                ),
            )
            rq_bad = Queue()
            rg._serve_single(
                (
                    rq_bad,
                    CompletionRequest("text", "sys+user", [], None, None),
                    gen_bad,
                ),
                mx.default_stream(mx.default_device()),
            )
            self.assertIsInstance(rq_bad.get(), MongrelKVSecurityError)

    def test_mhsp_strict_ple_indexer_and_gdn_fail_closed(self):
        base = _build_rust_parity_mhsp(n_pos=8)
        # Sanity: valid cache `[QSA CacheList, GDN+PLE ArraysCache(4)]` hydrates cleanly.
        valid_cache = [CacheList(KVCache(), KVCache()), ArraysCache(4)]
        hydrate_prompt_cache(None, valid_cache, base)
        self.assertIsNotNone(valid_cache[1][2])
        self.assertIsNotNone(valid_cache[1][3])

        # 1. Mismatched ple_index against cache PLE slot (ArraysCache(4) at layer 0 vs ple_index=1) fails closed.
        with self.assertRaisesRegex(MongrelKVCompatibilityError, "ple_index"):
            hydrate_prompt_cache(None, [ArraysCache(4), ArraysCache(2)], base)

        # 2. Missing MHSP_PRESENCE_INDEXER on a CacheList(KVCache, KVCache) layer fails closed.
        qsa_layer = base.layers[0]
        qsa_no_idx = Qwen4LayerState(
            row=Qwen4LayerRow(
                layer_id=qsa_layer.row.layer_id,
                layer_type=qsa_layer.row.layer_type,
                presence=MHSP_PRESENCE_KV,
                pool_stride=qsa_layer.row.pool_stride,
                n_pool=0,
            ),
            k_bytes=qsa_layer.k_bytes,
            v_bytes=qsa_layer.v_bytes,
            indexer=None,
        )
        page_no_idx = Qwen4StatePage(
            envelope=base.envelope,
            header=base.header,
            layers=(qsa_no_idx, base.layers[1], base.layers[2]),
            ple_conv=base.ple_conv,
            tok_hist=base.tok_hist,
            last_h_nextn=base.last_h_nextn,
        )
        with self.assertRaisesRegex(
            MongrelKVCompatibilityError, "missing indexer state"
        ):
            hydrate_prompt_cache(
                None, [CacheList(KVCache(), KVCache()), ArraysCache(4)], page_no_idx
            )

        # 3. Missing GDN conv_state/state fails closed.
        gdn_layer = base.layers[1]
        gdn_missing = Qwen4LayerState(
            row=Qwen4LayerRow(
                layer_id=gdn_layer.row.layer_id,
                layer_type=gdn_layer.row.layer_type,
                presence=MHSP_PRESENCE_CONV,
                pool_stride=0,
                n_pool=0,
            ),
            gdn=Qwen4GdnState(conv_state=gdn_layer.gdn.conv_state, state=None),
        )
        page_no_gdn_state = Qwen4StatePage(
            envelope=base.envelope,
            header=base.header,
            layers=(base.layers[0], gdn_missing, base.layers[2]),
            ple_conv=base.ple_conv,
            tok_hist=base.tok_hist,
            last_h_nextn=base.last_h_nextn,
        )
        with self.assertRaisesRegex(
            MongrelKVCompatibilityError, "missing conv_state or recurrent state"
        ):
            hydrate_prompt_cache(
                None,
                [CacheList(KVCache(), KVCache()), ArraysCache(4)],
                page_no_gdn_state,
            )

    def test_manifest_cross_validation_hardening(self):
        rng = np.random.default_rng(73)
        mkkv_blob = encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=2,
            layers_kv={
                lid: (
                    rng.normal(0.0, 0.25, size=(2, 2, 512)).astype(np.float32),
                    rng.normal(0.0, 0.25, size=(2, 2, 512)).astype(np.float32),
                )
                for lid in (5, 11, 17, 23)
            },
            layer_quants={
                5: KvQuantKind.INT4_G32,
                11: KvQuantKind.INT4_G32,
                17: KvQuantKind.INT4_G32,
                23: KvQuantKind.INT8_G32,
            },
        )
        mkkv_page = parse_mkkv(mkkv_blob)

        # enable_thinking must be False or None (rejects 1, 0, "false", True).
        for bad_et in (True, 1, 0, "false", "true"):
            with self.assertRaises(MongrelKVSecurityError):
                verify_page_security(
                    mkkv_blob,
                    mkkv_page,
                    manifest=_make_manifest(enable_thinking=bad_et),
                )

        # Standalone content_hash verified even without combined checksum.
        raw_bytes = b"hello world"
        with self.assertRaises(MongrelKVIntegrityError):
            verify_page_security(
                mkkv_blob,
                mkkv_page,
                manifest=_make_manifest(content_hash="0" * 64),
                raw_sidecar_bytes=raw_bytes,
            )

        # Valid MKKV manifest metadata passes; mismatches fail closed.
        valid_mkkv_manifest = _make_manifest(
            representation_kind="mongrel_kv",
            layer_set=[5, 11, 17, 23],
            quantization="mixed_v2",
            dtype="mixed_v2",
            shape=[4, 2, 2],
            enable_thinking=False,
        )
        verify_page_security(mkkv_blob, mkkv_page, manifest=valid_mkkv_manifest)
        for bad_patch in (
            {"quantization": "int4_g32"},
            {"dtype": "bf16"},
            {"shape": [4, 99, 2]},
            {"layer_set": [0, 1, 2, 3]},
            {"representation_kind": "qwen4_hybrid_state"},
        ):
            with self.assertRaises(MongrelKVSecurityError):
                verify_page_security(
                    mkkv_blob,
                    mkkv_page,
                    manifest={**valid_mkkv_manifest, **bad_patch},
                )

        # Hybrid MHSP manifest cross-validation.
        mhsp_blob = encode_mhsp(
            _build_rust_parity_mhsp(), HybridRecurrentQuant.INT8_G32
        )
        mhsp_page = parse_mhsp(mhsp_blob)
        valid_mhsp_manifest = _make_manifest(
            family="qwen4",
            representation_kind="qwen4_hybrid_state",
            n_pos=mhsp_page.envelope.n_pos,
            tmax=mhsp_page.envelope.tmax,
            prefix_token_sha256=mhsp_page.envelope.prefix_token_sha256.hex(),
        )
        verify_page_security(mhsp_blob, mhsp_page, manifest=valid_mhsp_manifest)
        for bad_patch in (
            {"family": "cascade"},
            {"representation_kind": "cascade_hybrid_state"},
            {"n_pos": mhsp_page.envelope.n_pos + 1},
            {"tmax": mhsp_page.envelope.tmax + 1},
            {"prefix_token_sha256": "f" * 64},
            {"captured_token_origin": 4},
        ):
            with self.assertRaises(MongrelKVSecurityError):
                verify_page_security(
                    mhsp_blob,
                    mhsp_page,
                    manifest={**valid_mhsp_manifest, **bad_patch},
                )

    def test_capabilities_live_extraction_and_r4_security_hardening(self):
        # 1. Dynamic capabilities + live extract -> hydrate -> forward parity across ALL 3 families.
        mx.random.seed(91)
        g4_args = gemma4_text.ModelArgs(
            model_type="gemma4_text",
            hidden_size=32,
            num_hidden_layers=24,
            intermediate_size=32,
            num_attention_heads=2,
            head_dim=32,
            global_head_dim=64,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            sliding_window=8,
            vocab_size=64,
            layer_types=[
                "full_attention" if i in (5, 11, 17, 23) else "sliding_attention"
                for i in range(24)
            ],
            num_kv_shared_layers=0,
            attention_k_eq_v=False,
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "type": "default"},
                "full_attention": {
                    "rope_theta": 1_000_000.0,
                    "partial_rotary_factor": 0.25,
                    "type": "proportional",
                },
            },
        )
        g4_model = gemma4_text.Model(g4_args)
        g4_caps = describe_mongrelkv_capabilities(g4_model)
        self.assertIsInstance(g4_caps, MongrelKVCapabilities)
        self.assertTrue(g4_caps.supports_mkkv)
        self.assertFalse(g4_caps.supports_mhsp)
        self.assertFalse(g4_caps.supports_chsp)
        self.assertEqual(g4_caps.global_layers, (5, 11, 17, 23))
        self.assertEqual(g4_caps.supported_mkkv_scopes[0], "fa_5_11_17_23")

        g4_cache = g4_model.make_cache()
        _ = g4_model(mx.array([[2, 3, 4, 5]], dtype=mx.int32), cache=g4_cache)
        mx.eval([c.state for c in g4_cache])
        mkkv_blob = extract_mongrelkv_page(g4_model, g4_cache, version=2)
        mkkv_parsed = parse_mkkv(mkkv_blob)
        self.assertEqual(mkkv_parsed.scope, "fa_5_11_17_23")
        self.assertEqual(mkkv_parsed.layer_ids, (5, 11, 17, 23))
        # Expired pre-window SWA reset when pos_offset > 0 and n_tokens >= sliding_window (8).
        g4_long_cache = g4_model.make_cache()
        _ = g4_model(
            mx.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=mx.int32), cache=g4_long_cache
        )
        mx.eval([c.state for c in g4_long_cache])
        mkkv_long = parse_mkkv(extract_mkkv_page(g4_model, g4_long_cache, version=2))
        hyd_cache, cont_toks, hyd_res = prepare_and_hydrate_prompt_cache(
            g4_model, [10, 11, 12, 13], mkkv_long, pos_offset=2
        )
        self.assertEqual(cont_toks, [12, 13])
        self.assertEqual(hyd_res.pos_offset, 2)
        self.assertEqual(hyd_cache[5].offset, 10)
        # SWA layers were reset because n_tokens (8) >= sliding_window (8)!
        self.assertTrue(hyd_cache[0].empty())

        # Real Qwen4 (with active 1-indexed PLELayer at layer 0!) extract -> hydrate -> forward parity.
        q4_text_cfg = {
            "model_type": "qwen4_exp_text",
            "hidden_size": 16,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 64,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.25},
            "eos_token_id": 63,
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "hc_count": 2,
            "hc_lowrank": 4,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_budget": 8,
            "indexer_compress_ratio": 4,
            "ngram_size": 3,
            "heads_per_ngram": 1,
            "ngram_vocab_size_base": 17,
            "ple_embed_dim": 8,
            "ple_layer_ids": [1],  # 1-indexed -> 0-indexed layer 0
            "ple_conv_kernel_size": 3,
            "full_attention_interval": 4,  # layer 3 is full_attention (QSA)
            "sparse_attention": True,
            "sparse_prefill_fused": False,
        }
        q4_model = qwen4_exp.Model(
            qwen4_exp.ModelArgs(model_type="qwen4_exp", text_config=q4_text_cfg)
        )
        q4_caps = describe_mongrelkv_capabilities(q4_model)
        self.assertTrue(q4_caps.supports_mhsp)
        self.assertEqual(q4_caps.global_layers, (3,))
        self.assertEqual(q4_caps.gdn_layers, (0, 1, 2))
        self.assertEqual(q4_caps.ple_layer_index, 0)

        # Looped Qwen4 fails closed in capabilities AND hydration!
        q4_model.is_looped = True
        self.assertFalse(describe_mongrelkv_capabilities(q4_model).supports_mhsp)
        self.assertTrue(describe_mongrelkv_capabilities(q4_model).is_looped)
        q4_model.is_looped = False

        q4_pref = [5, 6, 7, 8, 9, 10, 11, 12]
        q4_cont = [13, 14]
        q4_ref_cache = q4_model.make_cache()
        _ = q4_model(mx.array([q4_pref], dtype=mx.int32), cache=q4_ref_cache)
        mx.eval([c.state for c in q4_ref_cache])
        mhsp_blob = extract_mhsp_page(
            q4_model,
            q4_ref_cache,
            tok_hist=q4_pref,
            recurrent_quant=HybridRecurrentQuant.INT8_G32,
        )
        self.assertEqual(
            extract_mongrelkv_page(
                q4_model,
                q4_ref_cache,
                tok_hist=q4_pref,
                recurrent_quant=HybridRecurrentQuant.INT8_G32,
            ),
            mhsp_blob,
        )
        q4_ref_logits = q4_model(
            mx.array([q4_cont], dtype=mx.int32), cache=q4_ref_cache
        )
        mx.eval(q4_ref_logits)
        q4_hyd_cache = q4_model.make_cache()
        q4_hyd_res = hydrate_prompt_cache(q4_model, q4_hyd_cache, parse_mhsp(mhsp_blob))
        self.assertEqual(q4_hyd_res.populated_layers, (3,))
        q4_got_logits = q4_model(
            mx.array([q4_cont], dtype=mx.int32), cache=q4_hyd_cache
        )
        mx.eval(q4_got_logits)
        self.assertGreater(
            _cosine(
                np.asarray(q4_ref_logits, dtype=np.float32),
                np.asarray(q4_got_logits, dtype=np.float32),
            ),
            0.995,
        )

        # Real Cascade 3 / nemotron_h (list hybrid_override_pattern!) extract -> hydrate -> forward parity.
        nh_args = nemotron_h.ModelArgs(
            model_type="nemotron_h",
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            max_position_embeddings=128,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=32,
            attention_bias=False,
            mamba_num_heads=2,
            mamba_head_dim=16,
            mamba_proj_bias=False,
            ssm_state_size=8,
            conv_kernel=4,
            n_groups=2,
            mlp_bias=False,
            layer_norm_epsilon=1e-5,
            use_bias=False,
            use_conv_bias=True,
            hybrid_override_pattern=["M", "-", "M", "*", "-"],
        )
        nh_model = nemotron_h.Model(nh_args)
        nh_caps = describe_mongrelkv_capabilities(nh_model)
        self.assertTrue(nh_caps.supports_chsp)
        self.assertEqual(nh_caps.mamba2_layers, (0, 2))
        self.assertEqual(nh_caps.global_layers, (3,))
        nh_ref_cache = nh_model.make_cache()
        _ = nh_model(mx.array([[3, 4, 5, 6]], dtype=mx.int32), cache=nh_ref_cache)
        mx.eval([c.state for c in nh_ref_cache])
        chsp_blob = extract_chsp_page(
            nh_model, nh_ref_cache, recurrent_quant=HybridRecurrentQuant.INT8_G32
        )
        self.assertEqual(
            extract_mongrelkv_page(
                nh_model, nh_ref_cache, recurrent_quant=HybridRecurrentQuant.INT8_G32
            ),
            chsp_blob,
        )
        chsp_parsed = parse_chsp(chsp_blob)
        self.assertEqual(chsp_parsed.header.layer_pattern, b"M-M*-")
        nh_ref_logits = nh_model(mx.array([[7, 8]], dtype=mx.int32), cache=nh_ref_cache)
        mx.eval(nh_ref_logits)
        nh_hyd_cache = nh_model.make_cache()
        hydrate_prompt_cache(nh_model, nh_hyd_cache, chsp_parsed)
        nh_got_logits = nh_model(mx.array([[7, 8]], dtype=mx.int32), cache=nh_hyd_cache)
        mx.eval(nh_got_logits)
        self.assertGreater(
            _cosine(
                np.asarray(nh_ref_logits, dtype=np.float32),
                np.asarray(nh_got_logits, dtype=np.float32),
            ),
            0.995,
        )

        # 2. Normative R4 codec negative guards + Q8_0 round-ties-to-even + RoPE bounds.
        # Q8_0 half-integer ties: scale = 127/127 = 1.0 -> 0.5 -> 0, 1.5 -> 2, 2.5 -> 2.
        tie_arr = np.zeros((1, 1, 32), dtype=np.float32)
        tie_arr[0, 0, 0] = 127.0
        tie_arr[0, 0, 1] = 0.5
        tie_arr[0, 0, 2] = 1.5
        tie_arr[0, 0, 3] = 2.5
        tie_arr[0, 0, 4] = -1.5
        q8_raw = encode_hybrid_kv_tensor(tie_arr, CascadeKvType.Q8_0)
        q8_vals = np.frombuffer(q8_raw[2:], dtype=np.int8)
        self.assertEqual(q8_vals[:5].tolist(), [127, 0, 2, 2, -2])

        # MHSP idx_hd == 0 with PRESENCE_INDEXER fails closed!
        bad_mhsp_hdr = bytearray(mhsp_blob)
        struct.pack_into(
            "<I", bad_mhsp_hdr, HYBRID_ENVELOPE_BYTES + 24, 0
        )  # idx_hd = 0
        with self.assertRaises(MongrelKVValidationError):
            parse_mhsp(bytes(bad_mhsp_hdr))
        # MHSP prefix_token_sha256 mismatch fails closed!
        bad_mhsp_sha = bytearray(mhsp_blob)
        bad_mhsp_sha[120] ^= 0xFF
        with self.assertRaises(MongrelKVValidationError):
            parse_mhsp(bytes(bad_mhsp_sha))
        # CHSP NUL in position_contract & invalid layer_pattern fail closed!
        with self.assertRaises(MongrelKVValidationError):
            CascadeHeader(
                hidden=16,
                n_mamba=1,
                n_attn=1,
                n_heads=2,
                n_kv_heads=2,
                head_dim=32,
                rope_dim=0,
                ssm_conv_kernel=4,
                ssm_inner_size=16,
                ssm_n_groups=2,
                ssm_state_size=8,
                ssm_n_heads=2,
                ssm_head_dim=8,
                kv_type=CascadeKvType.F16,
                position_contract=b"bad\x00contract",
                layer_pattern=b"M*",
            ).validate()
        with self.assertRaises(MongrelKVValidationError):
            CascadeHeader(
                hidden=16,
                n_mamba=1,
                n_attn=1,
                n_heads=2,
                n_kv_heads=2,
                head_dim=32,
                rope_dim=0,
                ssm_conv_kernel=4,
                ssm_inner_size=16,
                ssm_n_groups=2,
                ssm_state_size=8,
                ssm_n_heads=2,
                ssm_head_dim=8,
                kv_type=CascadeKvType.F16,
                position_contract=b"ok",
                layer_pattern=b"MX*",
            ).validate()
        # RoPE exactness & fail-closed guards.
        k_sample = np.ones((1, 2, 64), dtype=np.float32)
        with self.assertRaises(MongrelKVValidationError):
            rebase_partial_rope_keys(k_sample, delta_pos=1 << 53, rope_dim=32)
        with self.assertRaises(MongrelKVCompatibilityError):
            rebase_partial_rope_keys(k_sample, delta_pos=4, rope_dim=32, ext_factor=1.0)
        with self.assertRaises(MongrelKVCompatibilityError):
            rebase_partial_rope_keys(
                k_sample, delta_pos=4, rope_dim=32, has_k_norm_after_rope=True
            )

        # 3. Single-dirfd confinement (intermediate symlink + FIFO) & HMAC + mandatory .raw.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            outside = root / "outside"
            outside.mkdir()
            (outside / "secret.mkkv").write_bytes(mkkv_blob)
            pages = root / "pages"
            pages.mkdir()
            (pages / "sublink").symlink_to(outside)
            with self.assertRaises(MongrelKVSecurityError):
                load_mongrelkv_page("sublink/secret.mkkv", allowed_dir=pages)
            fifo_path = pages / "pipe.mkkv"
            os.mkfifo(fifo_path)
            with self.assertRaises(MongrelKVSecurityError):
                load_mongrelkv_page("pipe.mkkv", allowed_dir=pages)

            # HMAC-SHA256 signing + mandatory .raw binding under HMAC.
            hmac_key = b"super-secret-r4-test-key"
            (pages / "signed.mkkv").write_bytes(mkkv_blob)
            raw_evidence = b"verified raw payload"
            (pages / "signed.raw").write_bytes(raw_evidence)
            man = _make_manifest(
                content_hash=compute_sha256_hex(raw_evidence),
                checksum=compute_combined_page_checksum(raw_evidence, mkkv_blob),
                representation_kind="mongrel_kv",
                enable_thinking=False,
            )
            sig = sign_manifest_hmac(man, hmac_key)
            man["manifest_hmac_hex"] = sig
            self.assertTrue(isinstance(canonical_manifest_signing_bytes(man), bytes))
            verify_manifest_hmac(man, hmac_key)
            (pages / "signed.manifest.json").write_text(
                json.dumps(man), encoding="utf-8"
            )
            loaded_signed = load_mongrelkv_page(
                "signed.mkkv", allowed_dir=pages, hmac_key=hmac_key
            )
            self.assertEqual(loaded_signed.sha256, compute_sha256_hex(mkkv_blob))
            with self.assertRaises(MongrelKVSecurityError):
                load_mongrelkv_page(
                    "signed.mkkv", allowed_dir=pages, hmac_key=b"wrong-key"
                )
            # Removing .raw under HMAC must fail closed!
            (pages / "signed.raw").unlink()
            with self.assertRaises(MongrelKVIntegrityError):
                load_mongrelkv_page("signed.mkkv", allowed_dir=pages, hmac_key=hmac_key)

        # 4. Complete R4 thinking/reasoning controls fail-closed + CLI hmac flag + /v1/completions sys_sha reject + GET /v1/mongrelkv/capabilities.
        for bad_kw, bad_body in (
            ({"enable_thinking": True}, None),
            ({"enable_thinking": "true"}, None),
            ({"thinking": True}, None),
            ({"reasoning": True}, None),
            ({"reasoning_effort": "high"}, None),
            ({"preserve_thinking": True}, None),
            (None, {"thinking": {}}),
            (None, {"reasoning": {}}),
            ("not-a-dict", None),
            (None, {"thinking": {"type": "enabled", "budget_tokens": 1024}}),
            (None, {"reasoning": {"effort": "low"}}),
            (None, {"reasoning_effort": "medium"}),
            (None, {"output_config": {"effort": "high"}}),
        ):
            with self.assertRaises(MongrelKVCompatibilityError):
                enforce_mongrel_kv_thinking_disabled(
                    chat_template_kwargs=bad_kw, body=bad_body
                )
        self.assertEqual(
            enforce_mongrel_kv_thinking_disabled(chat_template_kwargs={}),
            {"enable_thinking": False},
        )
        clean_tpl = enforce_mongrel_kv_thinking_disabled()
        self.assertEqual(clean_tpl, {"enable_thinking": False})

        self.assertEqual(
            setup_generate_arg_parser()
            .parse_args(["--mongrel-kv-hmac-key-file", "/tmp/k.key"])
            .mongrel_kv_hmac_key_file,
            "/tmp/k.key",
        )
        self.assertEqual(
            setup_server_arg_parser()
            .parse_args(["--mongrel-kv-hmac-key-file", "/tmp/k.key"])
            .mongrel_kv_hmac_key_file,
            "/tmp/k.key",
        )

        # GET /v1/mongrelkv/capabilities returns dynamic model capabilities.
        cap_h = self._make_handler(mongrel_kv_dir="/tmp")
        cap_h.path = "/v1/mongrelkv/capabilities"
        cap_h.response_generator.model_provider = SimpleNamespace(model=q4_model)
        cap_h.wfile = io.BytesIO()
        cap_codes = []
        cap_h._set_completion_headers = lambda code=200: cap_codes.append(code)
        cap_h.end_headers = lambda: None
        cap_h.do_GET()
        self.assertEqual(cap_codes, [200])
        cap_resp = json.loads(cap_h.wfile.getvalue().decode("utf-8"))
        self.assertTrue(cap_resp["enabled"])
        self.assertTrue(cap_resp["model"]["supports_mhsp"])
        self.assertEqual(cap_resp["model"]["ple_layer_index"], 0)

        # /v1/completions unconditionally rejects pages binding system_prompt_sha256 (even sha256("")).
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            (pdir / "empty_sys.chsp").write_bytes(chsp_blob)
            (pdir / "empty_sys.manifest.json").write_text(
                json.dumps(
                    _make_manifest(
                        system_prompt_sha256=compute_system_prompt_sha256("")
                    )
                ),
                encoding="utf-8",
            )

            class _MinTok(TokenizerWrapper):
                def __init__(self):
                    pass

                has_chat_template = False
                has_thinking = False
                has_tool_calling = False
                tool_parser = None
                eos_token_ids = {63}
                bos_token = None
                structural_markers = ()
                response_transitions = {}
                response_initial_state = None

                def encode(self, text, add_special_tokens=True):
                    return [1, 2, 3]

            provider = SimpleNamespace(
                model=nh_model,
                tokenizer=_MinTok(),
                draft_model=None,
                processor=None,
                model_key=("fake-nh", None, None),
                is_batchable=True,
                cli_args=SimpleNamespace(
                    prefill_step_size=64,
                    kv_bits=None,
                    kv_group_size=64,
                    quantized_kv_start=5000,
                    mongrel_kv_dir=str(pdir),
                    mongrel_kv_page=None,
                ),
            )
            rg = ResponseGenerator.__new__(ResponseGenerator)
            rg.model_provider = provider
            rg.prompt_cache = LRUPromptCache(max_size=4)
            rg._is_distributed = False
            from queue import Queue

            rq_c = Queue()
            rg._serve_single(
                (
                    rq_c,
                    CompletionRequest("text", "hi", [], None, None),
                    GenerationArguments(
                        model=ModelDescription("m", "m", None),
                        sampling=SamplingArguments(0.0, 1.0, 0, 0.0, 0.0, 0.1),
                        logits=LogitsProcessorArguments(
                            None, 0.0, 20, 0.0, 20, 0.0, 20
                        ),
                        stop_words=[],
                        max_tokens=2,
                        num_draft_tokens=0,
                        logprobs=False,
                        top_logprobs=-1,
                        seed=None,
                        chat_template_kwargs=None,
                        mongrel_kv=MongrelKVArguments(
                            page="empty_sys.chsp", from_request=True
                        ),
                    ),
                ),
                mx.default_stream(mx.default_device()),
            )
            self.assertIsInstance(rq_c.get(), MongrelKVCompatibilityError)

    def test_pr_review_strict_json_knorm_and_pure_nope(self):
        """Regression tests for strict JSON manifest/fingerprint parsing, cfg K-norm, and pure-NoPE."""
        from mlx_lm.models.mongrelkv import (
            BASE_FINGERPRINT_FILENAME,
            _infer_layer_rope_params,
            read_base_fingerprint,
        )

        # 1. Duplicate JSON keys and NaN/Infinity MUST fail closed in .manifest.json
        #    (both direct path and confined allowed_dir path) and base_fingerprint.
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            tiny_kv = {
                lid: (
                    np.zeros((2, 2, 32), dtype=np.float32),
                    np.zeros((2, 2, 32), dtype=np.float32),
                )
                for lid in (5, 11, 17, 23)
            }
            page_blob = encode_mkkv_v2(
                scope="fa_5_11_17_23",
                n_tokens=2,
                layers_kv=tiny_kv,
                layer_quants={
                    5: KvQuantKind.INT4_G32,
                    11: KvQuantKind.INT4_G32,
                    17: KvQuantKind.INT4_G32,
                    23: KvQuantKind.INT8_G32,
                },
            )
            (pdir / "p.mkkv").write_bytes(page_blob)

            for bad_json in (
                '{"enable_thinking": false, "enable_thinking": true}',
                '{"captured_token_origin": NaN}',
                '{"captured_token_origin": Infinity}',
                '["not", "an", "object"]',
            ):
                (pdir / "p.manifest.json").write_text(bad_json, encoding="utf-8")
                with self.assertRaises(MongrelKVSecurityError):
                    load_mongrelkv_page(pdir / "p.mkkv")
                with self.assertRaises(MongrelKVSecurityError):
                    load_mongrelkv_page("p.mkkv", allowed_dir=pdir)

            for bad_fp in (
                '{"schema": "mindfall.base_fingerprint.v2", "schema": "mindfall.base_fingerprint.v2"}',
                '{"schema": "mindfall.base_fingerprint.v2", "score": NaN}',
                '{"schema": "mindfall.base_fingerprint.v2", "is_oscar_rv_folded": "yes"}',
            ):
                (pdir / BASE_FINGERPRINT_FILENAME).write_text(bad_fp, encoding="utf-8")
                with self.assertRaises(MongrelKVSecurityError):
                    read_base_fingerprint(pdir)

        # 2. cfg.has_k_norm_after_rope=True MUST fail closed in _infer_layer_rope_params.
        knorm_model = SimpleNamespace(
            model_type="qwen3",
            layers=[
                SimpleNamespace(
                    self_attn=SimpleNamespace(
                        config=SimpleNamespace(
                            model_type="qwen3",
                            has_k_norm_after_rope=True,
                            rope_theta=10000.0,
                        ),
                        rope=SimpleNamespace(dims=64),
                    )
                )
            ],
        )
        with self.assertRaises(MongrelKVCompatibilityError):
            _infer_layer_rope_params(knorm_model, 0, 64)

        # 3. Pure-NoPE Nemotron-H MUST return rope_dim=0, rope_type="none" regardless
        #    of any unused partial_rotary_factor on config/rope_parameters.
        nope_model = SimpleNamespace(
            model_type="nemotron_h",
            args=SimpleNamespace(
                model_type="nemotron_h",
                partial_rotary_factor=0.5,
                rope_parameters={
                    "rope_type": "default",
                    "rope_theta": 1000000.0,
                    "partial_rotary_factor": 0.5,
                },
            ),
            layers=[
                SimpleNamespace(
                    mixer=SimpleNamespace(
                        config=SimpleNamespace(
                            model_type="nemotron_h",
                            partial_rotary_factor=0.5,
                        ),
                        rope=SimpleNamespace(dims=32),
                    )
                )
            ],
        )
        self.assertEqual(
            _infer_layer_rope_params(nope_model, 0, 64),
            (0, 10000.0, "none", 1.0),
        )

    def test_pass2_security_conformance_and_hardening(self):
        """Regression tests for Mindfall canonical HMAC, closed schema, 0600 keyfile, and local BFP fail-closed."""
        # 1. Official security conformance fixtures (canonical Mindfall HMAC order + closed schema + bound bundle).
        conf_env = os.environ.get("MONGRELKV_CONFORMANCE_DIR")
        if conf_env:
            sec_dir = Path(conf_env) / "security"
            if sec_dir.is_dir():
                for fname in ("golden_manifest.json", "golden_manifest_pretty.json"):
                    man = json.loads((sec_dir / fname).read_text(encoding="utf-8"))
                    verify_manifest_hmac(man, b"mindfall-hmac-golden-key")
                    with self.assertRaises(MongrelKVSecurityError):
                        verify_manifest_hmac(man, b"wrong-key")

                loaded_bound = load_mongrelkv_page(
                    "bound_page.mkkv",
                    allowed_dir=sec_dir,
                    hmac_key=b"mongrelkv-conformance-bundle-key",
                )
                self.assertEqual(loaded_bound.page.n_tokens, 4)

                # unknown_field_manifest.json MUST fail closed!
                unknown_man = json.loads(
                    (sec_dir / "unknown_field_manifest.json").read_text(
                        encoding="utf-8"
                    )
                )
                with self.assertRaises(MongrelKVSecurityError):
                    verify_page_security(
                        (sec_dir / "bound_page.mkkv").read_bytes(),
                        loaded_bound.page,
                        manifest=unknown_man,
                    )

                # unbound_hmac_manifest.json (empty content_hash/checksum) MUST fail closed under HMAC!
                unbound_man = json.loads(
                    (sec_dir / "unbound_hmac_manifest.json").read_text(encoding="utf-8")
                )
                verify_manifest_hmac(unbound_man, b"mongrelkv-conformance-bundle-key")
                with self.assertRaises(MongrelKVSecurityError):
                    verify_page_security(
                        (sec_dir / "bound_page.mkkv").read_bytes(),
                        loaded_bound.page,
                        manifest=unbound_man,
                        raw_sidecar_bytes=(sec_dir / "bound_page.raw").read_bytes(),
                        hmac_key=b"mongrelkv-conformance-bundle-key",
                    )

                # duplicate_key_manifest.json MUST fail closed on load!
                with tempfile.TemporaryDirectory() as td:
                    tdir = Path(td)
                    (tdir / "dup.mkkv").write_bytes(
                        (sec_dir / "bound_page.mkkv").read_bytes()
                    )
                    (tdir / "dup.manifest.json").write_bytes(
                        (sec_dir / "duplicate_key_manifest.json").read_bytes()
                    )
                    with self.assertRaises(MongrelKVSecurityError):
                        load_mongrelkv_page("dup.mkkv", allowed_dir=tdir)

                # mindfall_base_fingerprint.json loads cleanly via read_base_fingerprint.
                bfp = read_base_fingerprint(sec_dir)
                self.assertIsNotNone(bfp)
                self.assertIn("vo_basis_sha256", bfp)

        # 2. Local model base_fingerprint MUST NOT be bypassed by manifest-less pages or mismatched client expected_base_fingerprint!
        tiny_kv = {
            lid: (
                np.zeros((2, 2, 32), dtype=np.float32),
                np.zeros((2, 2, 32), dtype=np.float32),
            )
            for lid in (5, 11, 17, 23)
        }
        page_blob = encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=2,
            layers_kv=tiny_kv,
            layer_quants={
                5: KvQuantKind.INT4_G32,
                11: KvQuantKind.INT4_G32,
                17: KvQuantKind.INT4_G32,
                23: KvQuantKind.INT8_G32,
            },
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mdir = root / "model"
            pdir = root / "pages"
            mdir.mkdir()
            pdir.mkdir()
            local_vo = hashlib.sha256(b"local-model-vo").hexdigest()
            other_vo = hashlib.sha256(b"attacker-model-vo").hexdigest()
            (mdir / BASE_FINGERPRINT_FILENAME).write_text(
                json.dumps(
                    {
                        "schema": BASE_FINGERPRINT_SCHEMA_V2,
                        "vo_basis_sha256": local_vo,
                        "is_oscar_rv_folded": True,
                    }
                ),
                encoding="utf-8",
            )

            # Manifest-less page MUST fail closed against local model base_fingerprint!
            (pdir / "noman.mkkv").write_bytes(page_blob)
            loaded_noman = load_mongrelkv_page("noman.mkkv", allowed_dir=pdir)
            with self.assertRaises(MongrelKVSecurityError):
                verify_local_model_base_fingerprint(loaded_noman, mdir)

            # Client expected_base_fingerprint mismatching local model MUST fail closed!
            (pdir / "attacker.mkkv").write_bytes(page_blob)
            (pdir / "attacker.manifest.json").write_text(
                json.dumps(
                    _make_manifest(
                        base_fingerprint={
                            "vo_basis_sha256": other_vo,
                            "is_oscar_rv_folded": True,
                        }
                    )
                ),
                encoding="utf-8",
            )
            loaded_att = load_mongrelkv_page(
                "attacker.mkkv",
                allowed_dir=pdir,
                expected_base_fingerprint=other_vo,
            )
            with self.assertRaises(MongrelKVSecurityError):
                verify_local_model_base_fingerprint(
                    loaded_att, mdir, expected_base_fingerprint=other_vo
                )

            # Mismatched is_oscar_rv_folded fails closed; matching vo + fold passes.
            (pdir / "unfolded.mkkv").write_bytes(page_blob)
            (pdir / "unfolded.manifest.json").write_text(
                json.dumps(
                    _make_manifest(
                        base_fingerprint={
                            "vo_basis_sha256": local_vo,
                            "is_oscar_rv_folded": False,
                        }
                    )
                ),
                encoding="utf-8",
            )
            with self.assertRaises(MongrelKVSecurityError):
                verify_local_model_base_fingerprint(
                    load_mongrelkv_page("unfolded.mkkv", allowed_dir=pdir), mdir
                )

            (pdir / "good.mkkv").write_bytes(page_blob)
            (pdir / "good.manifest.json").write_text(
                json.dumps(
                    _make_manifest(
                        base_fingerprint={
                            "vo_basis_sha256": local_vo,
                            "is_oscar_rv_folded": True,
                        }
                    )
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                verify_local_model_base_fingerprint(
                    load_mongrelkv_page("good.mkkv", allowed_dir=pdir), mdir
                ),
                local_vo,
            )

            # Symlinked local page path (allowed_dir=None) MUST fail closed!
            sym_page = root / "sym.mkkv"
            sym_page.symlink_to(pdir / "good.mkkv")
            with self.assertRaises(MongrelKVSecurityError):
                load_mongrelkv_page(sym_page)

            # 3. load_hmac_key_file enforces 0600, regular file, <= 4096 B, non-empty, no symlinks/FIFOs.
            kf = root / "hmac.key"
            kf.write_bytes(b"  secret-hmac-key\n")
            os.chmod(kf, 0o644)
            with self.assertRaises(MongrelKVSecurityError):
                load_hmac_key_file(kf)
            os.chmod(kf, 0o600)
            self.assertEqual(load_hmac_key_file(kf), b"secret-hmac-key")

            kf_empty = root / "empty.key"
            kf_empty.write_bytes(b"  \r\n")
            os.chmod(kf_empty, 0o600)
            with self.assertRaises(MongrelKVSecurityError):
                load_hmac_key_file(kf_empty)

            kf_big = root / "big.key"
            kf_big.write_bytes(b"k" * 4097)
            os.chmod(kf_big, 0o600)
            with self.assertRaises(MongrelKVSecurityError):
                load_hmac_key_file(kf_big)

            kf_link = root / "link.key"
            kf_link.symlink_to(kf)
            with self.assertRaises(MongrelKVSecurityError):
                load_hmac_key_file(kf_link)

            kf_fifo = root / "fifo.key"
            os.mkfifo(kf_fifo, 0o600)
            with self.assertRaises(MongrelKVSecurityError):
                load_hmac_key_file(kf_fifo)

        # 4. Developer system role + extra thinking controls + normative §5 salt escaping.
        self.assertEqual(
            extract_chat_system_prompt(
                [
                    {"role": "developer", "content": "Be concise."},
                    {
                        "role": "system",
                        "content": [{"type": "input_text", "text": "No leaks."}],
                    },
                    {"role": "user", "content": "hi"},
                ]
            ),
            "Be concise.\nNo leaks.",
        )
        for bad_body in (
            {"effort_name": "high"},
            {"thinking_mode": "enabled"},
            {"reasoning_budget_tokens": 512},
        ):
            with self.assertRaises(MongrelKVCompatibilityError):
                enforce_mongrel_kv_thinking_disabled(body=bad_body)

        salt = compute_prefix_cache_isolation_salt("tenant-a", ["a" * 64], pos_offset=4)
        self.assertTrue(salt.startswith("mongrelkv:"))
        self.assertEqual(
            escape_standard_cache_salt("mongrelkv:spoof"), "standard:mongrelkv:spoof"
        )
        self.assertEqual(escape_standard_cache_salt("normal"), "normal")

    def test_nemotron_h_uppercase_moe_layer_classification_and_chsp_extract(self):
        """Nemotron-H uppercase 'E' MoE blocks must classify as 'other', not 'mamba2'."""
        args = nemotron_h.ModelArgs(
            model_type="nemotron_h",
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            max_position_embeddings=128,
            num_attention_heads=2,
            num_key_value_heads=2,
            attention_bias=False,
            mamba_num_heads=2,
            mamba_head_dim=16,
            mamba_proj_bias=False,
            ssm_state_size=8,
            conv_kernel=4,
            n_groups=2,
            mlp_bias=False,
            layer_norm_epsilon=1e-5,
            use_bias=False,
            use_conv_bias=True,
            moe_intermediate_size=32,
            moe_shared_expert_intermediate_size=32,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            n_group=1,
            topk_group=1,
            norm_topk_prob=True,
            routed_scaling_factor=1.0,
            hybrid_override_pattern=["M", "E", "M", "*", "E"],
        )
        model = nemotron_h.Model(args)
        caps = describe_mongrelkv_capabilities(model)
        self.assertTrue(caps.supports_chsp)
        self.assertEqual(caps.mamba2_layers, (0, 2))
        self.assertEqual(caps.global_layers, (3,))

        cache = model.make_cache()
        self.assertEqual(len(cache), 3)
        _ = model(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=cache)
        mx.eval([c.state for c in cache])
        blob = extract_chsp_page(model, cache)
        parsed = parse_chsp(blob)
        self.assertEqual(parsed.header.n_mamba, 2)
        self.assertEqual(parsed.header.n_attn, 1)
        self.assertEqual(parsed.header.layer_pattern, b"MEM*E")

    def test_mhsp_chsp_expanded_fp32_kv_accounting_and_zero_width_ssm_guard(self):
        """MHSP/CHSP encode and parse must enforce expanded FP32 KV bytes against the ceiling."""
        from unittest import mock
        import mlx_lm.models.mongrelkv as mk_mod

        # 1. CHSP zero-width SSM guard when n_mamba > 0.
        with self.assertRaises(MongrelKVValidationError):
            CascadeHeader(
                hidden=32,
                n_mamba=1,
                n_attn=0,
                n_heads=2,
                n_kv_heads=2,
                head_dim=32,
                rope_dim=0,
                ssm_conv_kernel=4,
                ssm_inner_size=0,
                ssm_n_groups=1,
                ssm_state_size=8,
                ssm_n_heads=0,
                ssm_head_dim=0,
                kv_type=CascadeKvType.Q8_0,
            ).validate()

        # 2. CHSP Q8_0 KV wire size < ceiling, but expanded FP32 KV > ceiling.
        n_pos = 16
        k_f32 = np.zeros((n_pos, 2, 32), dtype=np.float32)
        kv_q8 = encode_hybrid_kv_tensor(k_f32, CascadeKvType.Q8_0)
        chsp_hdr = CascadeHeader(
            hidden=32,
            n_mamba=0,
            n_attn=1,
            n_heads=2,
            n_kv_heads=2,
            head_dim=32,
            rope_dim=0,
            ssm_conv_kernel=4,
            ssm_inner_size=32,
            ssm_n_groups=2,
            ssm_state_size=8,
            ssm_n_heads=2,
            ssm_head_dim=16,
            kv_type=CascadeKvType.Q8_0,
            last_hidden_valid=1,
            position_contract=b"cascade_nope_v1",
            layer_pattern=b"*",
        )
        chsp_env = HybridEnvelope(
            magic=CHSP_MAGIC,
            version=1,
            flags=0,
            header_bytes=HYBRID_ENVELOPE_BYTES + len(chsp_hdr.encode()),
            payload_bytes=0,
            n_pos=n_pos,
            tmax=128,
            model_fingerprint=b"\x11" * 32,
            tokenizer_fingerprint=b"\x22" * 32,
            adapter_fingerprint=b"\x00" * 32,
            prefix_token_sha256=b"\x33" * 32,
        )
        chsp_page = CascadeStatePage(
            envelope=chsp_env,
            header=chsp_hdr,
            mamba_layers=(),
            attn_layers=(CascadeAttnLayer(k_bytes=kv_q8, v_bytes=kv_q8),),
            last_hidden=np.zeros((32,), dtype=np.float32),
        )
        chsp_blob = encode_chsp(chsp_page)
        # Wire size is ~2.5 KiB, expanded FP32 KV alone is 2 * 16 * 2 * 32 * 4 = 8192 B.
        mid_ceiling = len(chsp_blob) + 1024
        self.assertLess(len(chsp_blob), mid_ceiling)
        self.assertGreater(2 * chsp_hdr.attn_f32_tensor_bytes(n_pos), mid_ceiling)
        with mock.patch.object(mk_mod, "MAX_HYBRID_PAGE_BYTES", mid_ceiling):
            with self.assertRaises(MongrelKVValidationError):
                encode_chsp(chsp_page)
            with self.assertRaises(MongrelKVValidationError):
                parse_chsp(chsp_blob)

        # 3. MHSP Q8_0 KV wire size < ceiling, but expanded FP32 KV > ceiling.
        mhsp_hdr = Qwen4Header(
            hidden=32,
            n_layers=1,
            n_qsa=1,
            n_gdn=0,
            n_kv_heads=2,
            head_dim=32,
            idx_hd=8,
            idx_kpool=1,
            ple_index=0,
            hc=1,
            gdn_nk=2,
            gdn_nv=2,
            gdn_dk=8,
            gdn_dv=8,
            gdn_dconv=4,
            ple_conv_k=2,
            ple_ngram=2,
            vocab=64,
            kv_type=Qwen4KvType.Q8_0,
            has_mtp=0,
            enable_thinking=0,
            reserved=0,
        )
        tok_hist = np.arange(1, n_pos + 1, dtype=np.int32)
        prefix_sha = hashlib.sha256(
            np.ascontiguousarray(tok_hist, dtype="<i4").tobytes()
        ).digest()
        mhsp_env = HybridEnvelope(
            magic=MHSP_MAGIC,
            version=1,
            flags=0,
            header_bytes=HYBRID_ENVELOPE_BYTES + len(mhsp_hdr.encode()),
            payload_bytes=0,
            n_pos=n_pos,
            tmax=128,
            model_fingerprint=b"\x11" * 32,
            tokenizer_fingerprint=b"\x22" * 32,
            adapter_fingerprint=b"\x00" * 32,
            prefix_token_sha256=prefix_sha,
        )
        mhsp_page = Qwen4StatePage(
            envelope=mhsp_env,
            header=mhsp_hdr,
            layers=(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=0,
                        layer_type=mk_mod.MHSP_LAYER_TYPE_QSA,
                        presence=MHSP_PRESENCE_KV,
                        pool_stride=1,
                        n_pool=n_pos,
                    ),
                    k_bytes=encode_hybrid_kv_tensor(k_f32, Qwen4KvType.Q8_0),
                    v_bytes=encode_hybrid_kv_tensor(k_f32, Qwen4KvType.Q8_0),
                    indexer=None,
                    gdn=None,
                ),
            ),
            ple_conv=np.zeros((1, 2, 1, 32), dtype=np.float32),
            tok_hist=tok_hist,
            last_h_nextn=np.zeros((1, 32), dtype=np.float32),
        )
        mhsp_blob = encode_mhsp(mhsp_page)
        mhsp_ceiling = len(mhsp_blob) + 1024
        self.assertLess(len(mhsp_blob), mhsp_ceiling)
        self.assertGreater(2 * mhsp_hdr.kv_f32_bytes(n_pos), mhsp_ceiling)
        with mock.patch.object(mk_mod, "MAX_HYBRID_PAGE_BYTES", mhsp_ceiling):
            with self.assertRaises(MongrelKVValidationError):
                encode_mhsp(mhsp_page)
            with self.assertRaises(MongrelKVValidationError):
                parse_mhsp(mhsp_blob)

    def test_fast_path_parity_bf16_view_q8_bitmask_and_batched_hydration(self):
        """Verify bit-exact parity of BF16 direct view, lightweight MHSP/CHSP
        bitmask validation (zero full decode inside validate()), vectorized
        QSA ring/pooled hydration, and batched MLX finiteness checks."""
        from unittest import mock
        import mlx_lm.models.mongrelkv as mk_mod

        rng = np.random.default_rng(919)
        n_tokens = 16
        layers_kv = {
            lid: (
                rng.normal(0.0, 0.5, (n_tokens, 2, 64)).astype(np.float32),
                rng.normal(0.0, 0.5, (n_tokens, 2, 64)).astype(np.float32),
            )
            for lid in (5, 11, 17, 23)
        }
        blobs = {
            "bf16": encode_mkkv_v1(
                scope="fa_5_11_17_23",
                quant=KvQuantKind.BF16,
                n_tokens=n_tokens,
                layers_kv=layers_kv,
                n_kv_heads=2,
            ),
            "int8": encode_mkkv_v1(
                scope="fa_5_11_17_23",
                quant=KvQuantKind.INT8_G32,
                n_tokens=n_tokens,
                layers_kv=layers_kv,
                n_kv_heads=2,
            ),
            "int4": encode_mkkv_v1(
                scope="fa_5_11_17_23",
                quant=KvQuantKind.INT4_G32,
                n_tokens=n_tokens,
                layers_kv=layers_kv,
                n_kv_heads=2,
            ),
            "mixed_v2": encode_mkkv_v2(
                scope="fa_5_11_17_23",
                n_tokens=n_tokens,
                layers_kv=layers_kv,
                layer_quants={
                    5: KvQuantKind.INT4_G32,
                    11: KvQuantKind.INT4_G32,
                    17: KvQuantKind.INT4_G32,
                    23: KvQuantKind.INT8_G32,
                },
                n_kv_heads=2,
            ),
        }

        # 1) MKKV bit-exact parity across bf16/int8/int4/mixed_v2 and mx dtypes
        for name, blob in blobs.items():
            page = parse_mkkv(blob)
            if name == "bf16":
                self.assertIsNotNone(page.layers[0]._k_bf16_u16)
                self.assertIsNone(page.layers[0]._k)  # lazy FP32 not expanded
            for dtype in (mx.bfloat16, mx.float16, mx.float32):
                cache = [KVCache() for _ in range(24)]
                hydrate_prompt_cache(
                    None,
                    cache,
                    page,
                    dtype=dtype,
                    allow_partial_layer_type_mismatch=True,
                )
                for lv in page.layers:
                    ref_k = mx.array(
                        np.transpose(lv.k, (1, 0, 2))[None, ...], dtype=mx.float32
                    ).astype(dtype)
                    ref_v = mx.array(
                        np.transpose(lv.v, (1, 0, 2))[None, ...], dtype=mx.float32
                    ).astype(dtype)
                    mx.eval(ref_k, ref_v)
                    got_k = cache[lv.layer_id].keys[:, :, :n_tokens, :]
                    got_v = cache[lv.layer_id].values[:, :, :n_tokens, :]
                    self.assertTrue(bool(mx.array_equal(got_k, ref_k).item()))
                    self.assertTrue(bool(mx.array_equal(got_v, ref_v).item()))

            # Non-zero pos_offset RoPE rebase parity for BF16 & mixed_v2
            if name in ("bf16", "mixed_v2"):
                page_off = parse_mkkv(blob)
                cache_off = [KVCache() for _ in range(24)]
                for lid in (5, 11, 17, 23):
                    cache_off[lid].update_and_fetch(
                        mx.zeros((1, 2, 8, 64), dtype=mx.bfloat16),
                        mx.zeros((1, 2, 8, 64), dtype=mx.bfloat16),
                    )
                hydrate_prompt_cache(
                    None,
                    cache_off,
                    page_off,
                    pos_offset=8,
                    dtype=mx.bfloat16,
                    allow_partial_layer_type_mismatch=True,
                )
                for lv in page_off.layers:
                    k_reb = rebase_partial_rope_keys(
                        lv.k,
                        delta_pos=8,
                        rope_dim=16,
                        rope_base=1_000_000.0,
                        rope_type="proportional",
                    )
                    ref_k = mx.array(
                        np.transpose(k_reb, (1, 0, 2))[None, ...], dtype=mx.float32
                    ).astype(mx.bfloat16)
                    ref_v = mx.array(
                        np.transpose(lv.v, (1, 0, 2))[None, ...], dtype=mx.float32
                    ).astype(mx.bfloat16)
                    mx.eval(ref_k, ref_v)
                    got_k = cache_off[lv.layer_id].keys[:, :, 8 : 8 + n_tokens, :]
                    got_v = cache_off[lv.layer_id].values[:, :, 8 : 8 + n_tokens, :]
                    self.assertTrue(bool(mx.array_equal(got_k, ref_k).item()))
                    self.assertTrue(bool(mx.array_equal(got_v, ref_v).item()))

        # 2) MHSP & CHSP validate() must NOT invoke decode_hybrid_kv_tensor()
        n_pos = 16
        k_f32 = rng.normal(0.0, 0.5, (n_pos, 2, 64)).astype(np.float32)
        v_f32 = rng.normal(0.0, 0.5, (n_pos, 2, 64)).astype(np.float32)
        tok_hist = np.arange(1, n_pos + 1, dtype=np.int32)
        for kv_t in (Qwen4KvType.F16, Qwen4KvType.Q8_0):
            qh = Qwen4Header(
                hidden=32,
                n_layers=2,
                n_qsa=1,
                n_gdn=1,
                n_kv_heads=2,
                head_dim=64,
                idx_hd=8,
                idx_kpool=4,
                ple_index=1,
                hc=2,
                gdn_nk=2,
                gdn_nv=2,
                gdn_dk=8,
                gdn_dv=8,
                gdn_dconv=4,
                ple_conv_k=2,
                ple_ngram=2,
                vocab=128,
                kv_type=kv_t,
                has_mtp=0,
            )
            ring_arr = rng.normal(0.0, 0.25, (MHSP_INDEXER_RING_ENTRIES, 8)).astype(
                np.float32
            )
            pooled_arr = rng.normal(0.0, 0.25, (n_pos // 4, 8)).astype(np.float32)
            mhsp_page = Qwen4StatePage(
                envelope=HybridEnvelope(
                    magic=MHSP_MAGIC,
                    version=1,
                    flags=0,
                    header_bytes=HYBRID_ENVELOPE_BYTES + len(qh.encode()),
                    payload_bytes=0,
                    n_pos=n_pos,
                    tmax=128,
                    model_fingerprint=_fp(1),
                    tokenizer_fingerprint=_fp(2),
                    adapter_fingerprint=_fp(3),
                    prefix_token_sha256=hashlib.sha256(
                        tok_hist.astype("<i4").tobytes()
                    ).digest(),
                ),
                header=qh,
                layers=(
                    Qwen4LayerState(
                        row=Qwen4LayerRow(
                            0,
                            mk_mod.MHSP_LAYER_TYPE_QSA,
                            MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                            4,
                            n_pos // 4,
                        ),
                        k_bytes=encode_hybrid_kv_tensor(k_f32, kv_t),
                        v_bytes=encode_hybrid_kv_tensor(v_f32, kv_t),
                        indexer=Qwen4IndexerState(
                            ring=ring_arr, pooled_keys=pooled_arr
                        ),
                    ),
                    Qwen4LayerState(
                        row=Qwen4LayerRow(
                            1,
                            mk_mod.MHSP_LAYER_TYPE_GDN,
                            MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                            4,
                            n_pos // 4,
                        ),
                        gdn=Qwen4GdnState(
                            conv_state=rng.normal(0.0, 0.1, (3, qh.gdn_c())).astype(
                                np.float32
                            ),
                            state=rng.normal(0.0, 0.1, (2, 8, 8)).astype(np.float32),
                        ),
                    ),
                ),
                ple_conv=rng.normal(0.0, 0.1, (2, 2, 1, 32)).astype(np.float32),
                tok_hist=tok_hist,
                last_h_nextn=rng.normal(0.0, 0.1, (2, 32)).astype(np.float32),
            )
            mhsp_blob = encode_mhsp(mhsp_page, HybridRecurrentQuant.INT8_G32)

            with mock.patch.object(
                mk_mod,
                "decode_hybrid_kv_tensor",
                wraps=mk_mod.decode_hybrid_kv_tensor,
            ) as spy_dec:
                parsed_m = parse_mhsp(mhsp_blob)
                self.assertEqual(spy_dec.call_count, 0)

            for dtype in (mx.bfloat16, mx.float16, mx.float32):
                cache_m = [CacheList(KVCache(), KVCache()), ArraysCache(4)]
                hydrate_prompt_cache(None, cache_m, parsed_m, dtype=dtype)
                ref_k = mx.array(
                    np.transpose(
                        mk_mod.decode_hybrid_kv_tensor(
                            parsed_m.layers[0].k_bytes, kv_t, (n_pos, 2, 64)
                        ),
                        (1, 0, 2),
                    )[None, ...],
                    dtype=mx.float32,
                ).astype(dtype)
                ref_v = mx.array(
                    np.transpose(
                        mk_mod.decode_hybrid_kv_tensor(
                            parsed_m.layers[0].v_bytes, kv_t, (n_pos, 2, 64)
                        ),
                        (1, 0, 2),
                    )[None, ...],
                    dtype=mx.float32,
                ).astype(dtype)
                mx.eval(ref_k, ref_v)
                self.assertTrue(
                    bool(
                        mx.array_equal(
                            cache_m[0].caches[0].keys[:, :, :n_pos, :], ref_k
                        ).item()
                    )
                )
                self.assertTrue(
                    bool(
                        mx.array_equal(
                            cache_m[0].caches[0].values[:, :, :n_pos, :], ref_v
                        ).item()
                    )
                )
                # Vectorized QSA indexer ring + pooled keys parity
                idx_k = np.asarray(
                    cache_m[0].caches[1].keys[:, :, :n_pos, :].astype(mx.float32)
                )[0, 0]
                idx_v = np.asarray(
                    cache_m[0].caches[1].values[:, :, :n_pos, :].astype(mx.float32)
                )[0, 0]
                expected_ring = np.asarray(
                    mx.array(ring_arr[:n_pos], dtype=mx.float32)
                    .astype(dtype)
                    .astype(mx.float32)
                )
                np.testing.assert_array_equal(idx_k, expected_ring)
                expected_pooled = np.zeros((n_pos, 8), dtype=np.float32)
                expected_pooled[np.arange(1, n_pos // 4 + 1) * 4 - 1] = np.asarray(
                    mx.array(pooled_arr, dtype=mx.float32)
                    .astype(dtype)
                    .astype(mx.float32)
                )
                np.testing.assert_array_equal(idx_v, expected_pooled)

        for kv_t in (CascadeKvType.F16, CascadeKvType.Q8_0):
            ch = CascadeHeader(
                hidden=32,
                n_mamba=1,
                n_attn=1,
                n_heads=2,
                n_kv_heads=2,
                head_dim=64,
                rope_dim=0,
                ssm_conv_kernel=4,
                ssm_inner_size=32,
                ssm_n_groups=2,
                ssm_state_size=8,
                ssm_n_heads=2,
                ssm_head_dim=16,
                kv_type=kv_t,
                last_hidden_valid=1,
                position_contract=b"cascade_nope_v1",
                layer_pattern=b"M*",
            )
            chsp_page = CascadeStatePage(
                envelope=HybridEnvelope(
                    magic=CHSP_MAGIC,
                    version=1,
                    flags=0,
                    header_bytes=HYBRID_ENVELOPE_BYTES + len(ch.encode()),
                    payload_bytes=0,
                    n_pos=n_pos,
                    tmax=128,
                    model_fingerprint=_fp(4),
                    tokenizer_fingerprint=_fp(5),
                    adapter_fingerprint=_fp(6),
                    prefix_token_sha256=_fp(7),
                ),
                header=ch,
                mamba_layers=(
                    CascadeMambaLayer(
                        conv_state=rng.normal(0.0, 0.1, (3, ch.conv_dim())).astype(
                            np.float32
                        ),
                        ssm_state=rng.normal(0.0, 0.1, (2, 16, 8)).astype(np.float32),
                    ),
                ),
                attn_layers=(
                    CascadeAttnLayer(
                        k_bytes=encode_hybrid_kv_tensor(k_f32, kv_t),
                        v_bytes=encode_hybrid_kv_tensor(v_f32, kv_t),
                    ),
                ),
                last_hidden=rng.normal(0.0, 0.1, (32,)).astype(np.float32),
            )
            chsp_blob = encode_chsp(chsp_page, HybridRecurrentQuant.INT8_G32)
            with mock.patch.object(
                mk_mod,
                "decode_hybrid_kv_tensor",
                wraps=mk_mod.decode_hybrid_kv_tensor,
            ) as spy_dec:
                parsed_c = parse_chsp(chsp_blob)
                self.assertEqual(spy_dec.call_count, 0)
            for dtype in (mx.bfloat16, mx.float16, mx.float32):
                cache_c = [ArraysCache(2), KVCache()]
                hydrate_prompt_cache(None, cache_c, parsed_c, dtype=dtype)
                ref_k = mx.array(
                    np.transpose(
                        mk_mod.decode_hybrid_kv_tensor(
                            parsed_c.attn_layers[0].k_bytes, kv_t, (n_pos, 2, 64)
                        ),
                        (1, 0, 2),
                    )[None, ...],
                    dtype=mx.float32,
                ).astype(dtype)
                mx.eval(ref_k)
                self.assertTrue(
                    bool(
                        mx.array_equal(
                            cache_c[1].keys[:, :, :n_pos, :], ref_k
                        ).item()
                    )
                )

    def test_fast_path_rejects_nonfinite_overflow_and_single_pass_security_hashing(
        self,
    ):
        """Verify lightweight bitmask finiteness checks, batched FP16 overflow
        rollback, and single-pass CRC32/SHA-256 reuse in verify_page_security()."""
        from unittest import mock
        import mlx_lm.models.mongrelkv as mk_mod

        # 1) Lightweight bitmask rejects F16 NaN/Inf and Q8_0 non-finite scales
        for bad_u16 in (0x7E00, 0x7C00, 0xFC00):
            f16_bad = np.full((1, 1, 32), bad_u16, dtype="<u2").tobytes()
            with self.assertRaises(MongrelKVValidationError):
                mk_mod._validate_hybrid_kv_bytes_finite(
                    f16_bad, Qwen4KvType.F16, (1, 1, 32)
                )
            q8_bad = np.zeros((1, 34), dtype=np.uint8)
            q8_bad[:, :2] = np.array([bad_u16], dtype="<u2").view(np.uint8)
            with self.assertRaises(MongrelKVValidationError):
                mk_mod._validate_hybrid_kv_bytes_finite(
                    q8_bad.tobytes(), CascadeKvType.Q8_0, (1, 1, 32)
                )

        # 2) BF16->FP16 overflow fails closed with zero cache mutation
        ovf_arr = np.full((2, 2, 32), 65536.0, dtype=np.float32)
        blob_ovf = encode_mkkv_v1(
            scope="donor_23_only",
            quant=KvQuantKind.BF16,
            n_tokens=2,
            layers_kv={23: (ovf_arr, np.zeros_like(ovf_arr))},
            n_kv_heads=2,
        )
        page_ovf = parse_mkkv(blob_ovf)
        cache = [KVCache() for _ in range(24)]
        with self.assertRaises(MongrelKVValidationError):
            hydrate_prompt_cache(
                None,
                cache,
                page_ovf,
                dtype=mx.float16,
                allow_partial_layer_type_mismatch=True,
            )
        self.assertEqual(cache[23].offset, 0)
        self.assertIsNone(cache[23].keys)

        # 3) Single-pass CRC32 + SHA-256 reuse in verify_page_security()
        raw_doc = b"grounded source document for single-pass hash verification"
        hmac_key = b"mlx-single-pass-hmac-key"
        small = np.ones((2, 2, 32), dtype=np.float32)
        blob = encode_mkkv_v1(
            scope="donor_23_only",
            quant=KvQuantKind.BF16,
            n_tokens=2,
            layers_kv={23: (small, small)},
            n_kv_heads=2,
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_file = root / "doc.mkkv"
            p_file.write_bytes(blob)
            (root / "doc.raw").write_bytes(raw_doc)
            (root / "doc.crc32").write_text(f"{compute_crc32(blob):08x}\n")
            man = {
                "memory_id": 1,
                "revision_id": 1,
                "parent_id": None,
                "lineage_id": 1,
                "principal_scope": [1, 2],
                "policy_generation": 1,
                "transaction_generation": 1,
                "valid_from_ts": 1_700_000_000,
                "valid_to_ts": 1_900_000_000,
                "content_hash": compute_sha256_hex(raw_doc),
                "source_byte_ranges": [[0, len(raw_doc)]],
                "tokenizer_fingerprint": "tok",
                "token_ids": [1, 2],
                "byte_token_map": [[0, 0]],
                "embedder_fingerprint": "none",
                "representation_kind": "mongrel_kv",
                "model_fingerprint": "bolt",
                "adapter_fingerprint": None,
                "layer_set": [23],
                "shape": [1, 2, 2],
                "dtype": "bf16",
                "quantization": "bf16",
                "position_contract": "rope_delta",
                "payload_reference": "doc.mkkv",
                "checksum": compute_combined_page_checksum(raw_doc, blob),
            }
            man["manifest_hmac_hex"] = sign_manifest_hmac(man, hmac_key)
            (root / "doc.manifest.json").write_text(json.dumps(man))

            parsed_doc = parse_mkkv(blob)
            exp_crc = compute_crc32(blob)
            with mock.patch.object(
                mk_mod, "compute_crc32", wraps=mk_mod.compute_crc32
            ) as spy_crc, mock.patch.object(
                mk_mod, "compute_sha256_hex", wraps=mk_mod.compute_sha256_hex
            ) as spy_sha:
                got_sha, got_crc = verify_page_security(
                    blob,
                    parsed_doc,
                    manifest=man,
                    raw_sidecar_bytes=raw_doc,
                    expected_crc32=exp_crc,
                    hmac_key=hmac_key,
                    require_manifest=True,
                    require_checksum=True,
                )
                self.assertEqual(got_crc, exp_crc)
                self.assertEqual(got_sha, compute_sha256_hex(blob))
                self.assertEqual(spy_crc.call_count, 1)
                self.assertEqual(spy_sha.call_count, 1)

            # 1-byte tamper in .raw still fails closed
            with self.assertRaises(MongrelKVIntegrityError):
                verify_page_security(
                    blob,
                    parsed_doc,
                    manifest=man,
                    raw_sidecar_bytes=raw_doc + b"!",
                    expected_crc32=exp_crc,
                    hmac_key=hmac_key,
                    require_manifest=True,
                    require_checksum=True,
                )

    def test_gemma4_30l_60l_e2b_scope8_generic_global_and_24l_fail_closed(self):
        from types import SimpleNamespace

        for n_layers, n_shared, nkv, lids, ver in (
            (30, 0, 2, (5, 11, 17, 23, 29), 2),
            (60, 0, 4, (5, 11, 17, 23, 29, 35, 41, 47, 53, 59), 1),
            (35, 20, 1, (4, 9, 14), 2),
        ):
            layers = [
                SimpleNamespace(
                    layer_type="full_attention" if i in lids else "sliding_attention",
                    self_attn=SimpleNamespace(
                        is_sliding=(i not in lids),
                        n_kv_heads=nkv if i in lids else nkv * 4,
                        head_dim=512 if i in lids else 256,
                    ),
                )
                for i in range(n_layers)
            ]
            model = SimpleNamespace(
                model_type="gemma4",
                layers=layers,
                args=SimpleNamespace(num_kv_shared_layers=n_shared, model_type="gemma4"),
            )
            caps = describe_mongrelkv_capabilities(model)
            self.assertTrue(caps.supports_mkkv)
            self.assertIn("generic_global", caps.supported_mkkv_scopes)
            self.assertEqual(caps.global_layers, lids)

            lmap = {
                lid: (
                    np.ones((4, nkv, 64), dtype=np.float32),
                    np.ones((4, nkv, 64), dtype=np.float32) * 0.5,
                )
                for lid in lids
            }
            if ver == 1:
                blob = encode_mkkv_v1(scope="generic_global", quant="bf16", n_tokens=4, layers_kv=lmap, n_kv_heads=nkv)
            else:
                blob = encode_mkkv_v2(
                    scope="generic_global",
                    n_tokens=4,
                    layers_kv=lmap,
                    layer_quants={lid: "bf16" for lid in lids},
                    n_kv_heads=nkv,
                )
            parsed = parse_mkkv(blob, strict_bolt_geometry=False)
            self.assertEqual(parsed.scope, "generic_global")
            self.assertEqual(parsed.layer_ids, lids)
            self.assertFalse(parsed.has_local_layers)
            self.assertFalse(scope_has_local_layers("generic_global"))
            with self.assertRaises(MongrelKVValidationError):
                parse_mkkv(blob, strict_bolt_geometry=True)

    def test_wave3_i1_i2_startup_hmac_cache_and_batched_extract_eval(self):
        import unittest.mock as mock
        import mlx_lm.server as server_mod
        from mlx_lm.models import llama as llama_mod

        # 1. Batched mx.eval in extract_mkkv_page / extract_chsp_page (1 eval per extract).
        mx.random.seed(101)
        llama_cfg = llama_mod.ModelArgs(
            model_type="llama",
            hidden_size=64,
            num_hidden_layers=4,
            intermediate_size=128,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=128,
            head_dim=32,
            num_key_value_heads=2,
        )
        gqa_model = llama_mod.Model(llama_cfg)
        gqa_cache = make_prompt_cache(gqa_model)
        _ = gqa_model(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=gqa_cache)
        mx.eval([c.state for c in gqa_cache])

        orig_eval = mx.eval
        eval_calls = []

        def _counting_eval(*args, **kwargs):
            eval_calls.append(len(args))
            return orig_eval(*args, **kwargs)

        with mock.patch.object(mx, "eval", side_effect=_counting_eval):
            blob = extract_mkkv_page(
                gqa_model,
                gqa_cache,
                scope="generic_global",
                quant=KvQuantKind.INT8_G32,
            )
        self.assertEqual(len(eval_calls), 1)
        self.assertGreater(len(blob), 20)

        # 2. Server caches HMAC key once at startup/init (not re-reading per request).
        with tempfile.TemporaryDirectory() as td:
            kf = Path(td) / "hmac.key"
            kf.write_bytes(b"super-secret-key")
            os.chmod(kf, 0o600)
            provider = SimpleNamespace(
                model=gqa_model,
                tokenizer=None,
                draft_model=None,
                processor=None,
                model_key=("llama-test", None, None),
                is_batchable=True,
                cli_args=SimpleNamespace(mongrel_kv_hmac_key_file=str(kf)),
            )
            rg = ResponseGenerator.__new__(ResponseGenerator)
            rg.model_provider = provider
            rg._mongrel_kv_hmac_key_path = None
            rg._mongrel_kv_hmac_key = None
            with mock.patch.object(
                server_mod,
                "load_hmac_key_file",
                wraps=server_mod.load_hmac_key_file,
            ) as spy:
                k1 = rg._get_mongrel_kv_hmac_key()
                k2 = rg._get_mongrel_kv_hmac_key()
                k3 = rg._get_mongrel_kv_hmac_key()
                self.assertEqual(k1, b"super-secret-key")
                self.assertEqual(k2, k1)
                self.assertEqual(k3, k1)
                self.assertEqual(spy.call_count, 1)

    def test_wave3_i3_server_pins_and_temporal_window(self):
        import time as _time

        raw_blob = encode_mkkv_v1(
            scope="generic_global",
            quant=KvQuantKind.INT8_G32,
            n_tokens=4,
            layers_kv={
                0: (
                    np.ones((4, 2, 32), dtype=np.float32) * 0.25,
                    np.ones((4, 2, 32), dtype=np.float32) * -0.5,
                )
            },
            n_kv_heads=2,
        )
        got_sha = compute_sha256_hex(raw_blob)
        got_crc = compute_crc32(raw_blob)
        parsed = parse_mkkv(raw_blob)

        # Temporal window enforcement [valid_from_ts, valid_to_ts].
        now = int(_time.time())
        man_ok = _make_manifest(
            representation_kind="mongrel_kv",
            layer_set=[0],
            shape=[1, 4, 2],
            dtype="int8",
            quantization="int8_g32",
            valid_from_ts=now - 60,
            valid_to_ts=now + 60,
        )
        verify_page_security(raw_blob, parsed, manifest=man_ok, current_unix_ts=now)

        man_expired = dict(man_ok, valid_to_ts=now - 1)
        with self.assertRaises(MongrelKVSecurityError):
            verify_page_security(
                raw_blob, parsed, manifest=man_expired, current_unix_ts=now
            )

        man_future = dict(man_ok, valid_from_ts=now + 60, valid_to_ts=now + 120)
        with self.assertRaises(MongrelKVSecurityError):
            verify_page_security(
                raw_blob, parsed, manifest=man_future, current_unix_ts=now
            )

        # Server CLI & request pin validation (conflict & pin enforcement).
        parser = setup_server_arg_parser()
        cli_args = parser.parse_args(
            [
                "--mongrel-kv-dir",
                "/tmp",
                "--mongrel-kv-crc32",
                f"{got_crc:08x}",
                "--mongrel-kv-sha256",
                got_sha,
                "--mongrel-kv-immutable-page-cache",
            ]
        )
        self.assertEqual(cli_args.mongrel_kv_crc32, f"{got_crc:08x}")
        self.assertEqual(cli_args.mongrel_kv_sha256, got_sha)
        self.assertTrue(cli_args.mongrel_kv_immutable_page_cache)

        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            (pdir / "doc.mkkv").write_bytes(raw_blob)
            handler = APIHandler.__new__(APIHandler)
            handler.response_generator = SimpleNamespace(
                cli_args=SimpleNamespace(
                    mongrel_kv_page=None,
                    mongrel_kv_dir=str(pdir),
                    mongrel_kv_system_prompt_sha256=None,
                    mongrel_kv_base_fingerprint=None,
                    mongrel_kv_crc32=f"{got_crc:08x}",
                    mongrel_kv_sha256=got_sha,
                    chat_template_args={},
                )
            )
            handler.body = {"mongrel_kv_page": "doc.mkkv"}
            handler.mongrel_kv_page = "doc.mkkv"
            handler.mongrel_kv_pos_offset = None
            handler.mongrel_kv_system_prompt_sha256 = None
            handler.mongrel_kv_base_fingerprint = None
            handler.mongrel_kv_crc32 = f"{got_crc:08x}"
            handler.mongrel_kv_sha256 = got_sha
            handler.mongrel_kv_tenant_id = "tenant-a"
            handler._validate_mongrel_kv_parameters()
            self.assertEqual(handler.mongrel_kv_args.expected_crc32, got_crc)
            self.assertEqual(handler.mongrel_kv_args.expected_sha256, got_sha)
            self.assertEqual(handler.mongrel_kv_args.tenant_id, "tenant-a")

            # Conflicting request pin must fail closed.
            handler.mongrel_kv_crc32 = "deadbeef"
            with self.assertRaises(ValueError):
                handler._validate_mongrel_kv_parameters()

    def test_wave3_i4_i5_pure_gqa_partial_overlap_salted_lru_and_batchable(self):
        from mlx_lm.models import llama as llama_mod

        mx.random.seed(202)
        llama_cfg = llama_mod.ModelArgs(
            model_type="llama",
            hidden_size=64,
            num_hidden_layers=2,
            intermediate_size=128,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=128,
            head_dim=32,
            num_key_value_heads=2,
        )
        model = llama_mod.Model(llama_cfg)
        n_tok = 8
        rng = np.random.default_rng(77)
        lmap = {
            lid: (
                rng.standard_normal((n_tok, 2, 32)).astype(np.float32) * 0.5,
                rng.standard_normal((n_tok, 2, 32)).astype(np.float32) * 0.5,
            )
            for lid in (0, 1)
        }
        blob = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=n_tok,
            layers_kv=lmap,
            layer_quants={0: KvQuantKind.INT4_G32, 1: KvQuantKind.INT8_G32},
            n_kv_heads=2,
        )
        parsed = parse_mkkv(blob)

        # 1. Pure-GQA partial-overlap slice-injection with FP64 RoPE delta_pos (never double-shifted).
        pos_offset = 4
        captured_origin = 2  # delta_pos = +2
        full_cache = make_prompt_cache(model)
        _ = model(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=full_cache)
        mx.eval([c.state for c in full_cache])
        hydrate_prompt_cache(
            model,
            full_cache,
            parsed,
            pos_offset=pos_offset,
            captured_token_origin=captured_origin,
            dtype=mx.float32,
        )

        # Pre-populate partial cache with prefix [0..4) + first 3 page tokens [4..7) => offset=7.
        part_cache = make_prompt_cache(model)
        for lid in (0, 1):
            k_part = full_cache[lid].keys[:, :, :7, :]
            v_part = full_cache[lid].values[:, :, :7, :]
            part_cache[lid].update_and_fetch(k_part, v_part)
        res_part = hydrate_prompt_cache(
            model,
            part_cache,
            parsed,
            pos_offset=pos_offset,
            captured_token_origin=captured_origin,
            dtype=mx.float32,
        )
        self.assertTrue(res_part.extra_metadata["partial_overlap"])
        self.assertEqual(res_part.extra_metadata["source_token_start"], 3)
        self.assertEqual(res_part.extra_metadata["delta_pos"], 2)
        self.assertEqual(res_part.n_tokens, 5)
        for lid in (0, 1):
            self.assertEqual(part_cache[lid].offset, 12)
            diff_k = float(
                mx.max(
                    mx.abs(
                        part_cache[lid].keys[:, :, :12, :]
                        - full_cache[lid].keys[:, :, :12, :]
                    )
                ).item()
            )
            diff_v = float(
                mx.max(
                    mx.abs(
                        part_cache[lid].values[:, :, :12, :]
                        - full_cache[lid].values[:, :, :12, :]
                    )
                ).item()
            )
            self.assertLess(diff_k, 1e-6)
            self.assertLess(diff_v, 1e-6)

        # Full overlap returns 0-token no-op without modifying offsets.
        res_cov = hydrate_prompt_cache(
            model,
            part_cache,
            parsed,
            pos_offset=pos_offset,
            captured_token_origin=captured_origin,
            dtype=mx.float32,
        )
        self.assertTrue(res_cov.extra_metadata["already_covered"])
        self.assertEqual(res_cov.n_tokens, 0)

        # 2. Pure-GQA is batchable in ResponseGenerator (I5 — no blanket solo drain!)
        # and uses salted LRUPromptCache isolation (I4).
        class _FakeDetok:
            def __init__(self):
                self.last_segment = ""

            def add_token(self, tok):
                self.last_segment = f"t{tok}"

            def finalize(self):
                self.last_segment = ""

        class _FakeTok(TokenizerWrapper):
            def __init__(self):
                pass

            has_chat_template = False
            has_thinking = False
            has_tool_calling = False
            tool_parser = None
            eos_token_ids = {127}
            bos_token = None
            structural_markers = ()
            response_transitions = {}
            response_initial_state = None

            @property
            def detokenizer(self):
                return _FakeDetok()

            def encode(self, text, add_special_tokens=True):
                return [10, 11, 12]

        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            (pdir / "gqa.mkkv").write_bytes(blob)
            provider = SimpleNamespace(
                model=model,
                tokenizer=_FakeTok(),
                draft_model=None,
                processor=None,
                model_key=("llama-gqa", None, None),
                is_batchable=True,
                cli_args=SimpleNamespace(
                    prefill_step_size=64,
                    kv_bits=None,
                    kv_group_size=64,
                    quantized_kv_start=5000,
                    mongrel_kv_dir=str(pdir),
                    mongrel_kv_page=None,
                    chat_template_args={},
                ),
            )
            lru = LRUPromptCache(max_size=10)
            sentinel = make_prompt_cache(model)
            lru.insert_cache(provider.model_key, [10, 11, 12], sentinel)
            rg = ResponseGenerator.__new__(ResponseGenerator)
            rg.model_provider = provider
            rg.prompt_cache = lru
            rg._is_distributed = False

            mk_args = GenerationArguments(
                model=ModelDescription("default_model", "default_model", None),
                sampling=SamplingArguments(0.0, 1.0, 0, 0.0, 0.0, 0.1),
                logits=LogitsProcessorArguments(None, 0.0, 20, 0.0, 20, 0.0, 20),
                stop_words=[],
                max_tokens=2,
                num_draft_tokens=0,
                logprobs=False,
                top_logprobs=-1,
                seed=None,
                chat_template_kwargs=None,
                mongrel_kv=MongrelKVArguments(
                    page="gqa.mkkv", from_request=True, tenant_id="tenant-alpha"
                ),
            )
            # Pure-GQA MKKV IS batchable (no blanket solo drain!).
            self.assertTrue(rg._is_batchable(mk_args))

            from queue import Queue

            rq1 = Queue()
            rg._serve_single(
                (rq1, CompletionRequest("text", "hi", [], None, None), mk_args),
                mx.default_stream(mx.default_device()),
            )
            items1 = []
            while not rq1.empty():
                items1.append(rq1.get())
            self.assertFalse(any(isinstance(x, Exception) for x in items1), items1)
            # Unsalted standard entry is untouched, and salted entry was inserted!
            self.assertEqual(len(lru), 2)
            std_c, std_rem = lru.fetch_nearest_cache(provider.model_key, [10, 11, 12])
            self.assertEqual(std_rem, [])
            self.assertTrue(std_c[0].empty())

            # Second request for SAME tenant hits the salted LRUPromptCache!
            rq2 = Queue()
            rg._serve_single(
                (rq2, CompletionRequest("text", "hi", [], None, None), mk_args),
                mx.default_stream(mx.default_device()),
            )
            ctx2 = rq2.get()
            self.assertGreater(ctx2.prompt_cache_count, 0)

            # Different tenant MUST NOT hit tenant-alpha's salted cache!
            mk_args_b = GenerationArguments(
                model=mk_args.model,
                sampling=mk_args.sampling,
                logits=mk_args.logits,
                stop_words=[],
                max_tokens=2,
                num_draft_tokens=0,
                logprobs=False,
                top_logprobs=-1,
                seed=None,
                chat_template_kwargs=None,
                mongrel_kv=MongrelKVArguments(
                    page="gqa.mkkv", from_request=True, tenant_id="tenant-beta"
                ),
            )
            rq3 = Queue()
            rg._serve_single(
                (rq3, CompletionRequest("text", "hi", [], None, None), mk_args_b),
                mx.default_stream(mx.default_device()),
            )
            ctx3 = rq3.get()
            self.assertEqual(ctx3.prompt_cache_count, 0)

    def test_wave3_i6_i7_f2_cache_toctou_gpu_dequant_warmup_and_rollback(self):
        # 1. Startup warmup hook (Issue 11) is idempotent and warms all kernels.
        w1 = warmup_mongrelkv_mlx(force=True)
        self.assertTrue(w1["warmed"])
        w2 = warmup_mongrelkv_mlx()
        self.assertTrue(w2["already_warmed"])

        # 2. Zero-dequant metadata parse + TOCTOU-safe digest cache vs opt-in immutable cache.
        rng = np.random.default_rng(19)
        lmap1 = {
            0: (
                rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.4,
                rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.4,
            )
        }
        lmap2 = {
            0: (
                rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.7,
                rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.7,
            )
        }
        b1 = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=4,
            layers_kv=lmap1,
            layer_quants={0: KvQuantKind.INT4_G32},
            n_kv_heads=2,
        )
        b2 = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=4,
            layers_kv=lmap2,
            layer_quants={0: KvQuantKind.INT8_G32},
            n_kv_heads=2,
        )
        meta = parse_mongrelkv_page_metadata(b1)
        self.assertFalse(meta.has_decoded_tensors)

        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            p = pdir / "page.mkkv"
            p.write_bytes(b1)

            # Default immutable_page_cache=False detects on-disk overwrite (TOCTOU-safe!).
            pc_mut = MongrelKVPageCache()
            self.assertFalse(pc_mut.immutable_page_cache)
            s1, raw1, pd1 = pc_mut.load_verified_summary("page.mkkv", allowed_dir=pdir)
            s1b, _, _ = pc_mut.load_verified_summary("page.mkkv", allowed_dir=pdir)
            self.assertEqual(pc_mut.stats["digest_hits"], 1)
            self.assertEqual(s1.sha256, s1b.sha256)

            # Hydrated cache hit on repeat hydration.
            c_a = [KVCache()]
            r_a = hydrate_prompt_cache(
                None,
                c_a,
                s1.to_loaded_page(),
                dtype=mx.bfloat16,
                page_cache=pc_mut,
                raw_blob=raw1,
                tenant_id="t1",
                policy_digest=pd1,
            )
            self.assertFalse(r_a.extra_metadata["hydrated_cache_hit"])
            c_b = [KVCache()]
            r_b = hydrate_prompt_cache(
                None,
                c_b,
                s1.to_loaded_page(),
                dtype=mx.bfloat16,
                page_cache=pc_mut,
                raw_blob=raw1,
                tenant_id="t1",
                policy_digest=pd1,
            )
            self.assertTrue(r_b.extra_metadata["hydrated_cache_hit"])
            self.assertEqual(pc_mut.stats["hydrated_hits"], 1)

            # Overwrite file on disk -> TOCTOU-safe default cache detects new SHA-256!
            p.write_bytes(b2)
            s2, _, _ = pc_mut.load_verified_summary("page.mkkv", allowed_dir=pdir)
            self.assertNotEqual(s2.sha256, s1.sha256)

            # Opt-in immutable_page_cache=True skips disk re-read until invalidated.
            pc_imm = MongrelKVPageCache(immutable_page_cache=True)
            si1, _, _ = pc_imm.load_verified_summary("page.mkkv", allowed_dir=pdir)
            p.write_bytes(b1)
            si2, raw_imm, _ = pc_imm.load_verified_summary("page.mkkv", allowed_dir=pdir)
            self.assertIsNone(raw_imm)
            self.assertEqual(si2.sha256, si1.sha256)
            pc_imm.invalidate_immutable_page_cache()
            si3, _, _ = pc_imm.load_verified_summary("page.mkkv", allowed_dir=pdir)
            self.assertEqual(si3.sha256, compute_sha256_hex(b1))

        # 3. F2: Per-entry try/except in rollback scrubs remaining entries even if one rollback raises.
        class _BoomCommitCache(KVCache):
            def update_and_fetch(self, keys, values):
                raise RuntimeError("injected Phase-2 commit failure")

        class _FlakyRollbackCache(KVCache):
            def __init__(self):
                super().__init__()
                self._fail_rollback = False

            @property
            def offset(self):
                return self._off_val

            @offset.setter
            def offset(self, v):
                if getattr(self, "_fail_rollback", False):
                    raise RuntimeError("injected rollback failure on entry 0")
                self._off_val = v

        b_two = encode_mkkv_v1(
            scope="generic_global",
            quant=KvQuantKind.BF16,
            n_tokens=4,
            layers_kv={
                0: lmap1[0],
                1: lmap1[0],
                2: lmap1[0],
            },
            n_kv_heads=2,
        )
        p_two = parse_mkkv(b_two)
        c0 = _FlakyRollbackCache()
        c1 = KVCache()
        c2 = _BoomCommitCache()
        orig_uaf = c1.update_and_fetch

        def _arm_flaky(k, v):
            res = orig_uaf(k, v)
            c0._fail_rollback = True
            return res

        c1.update_and_fetch = _arm_flaky  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError):
            hydrate_prompt_cache(None, [c0, c1, c2], p_two, dtype=mx.float32)
        # Entry 1 MUST still be completely rolled back despite entry 0's rollback raising!
        self.assertIsNone(c1.keys)
        self.assertIsNone(c1.values)
        self.assertEqual(c1.offset, 0)

    def test_hydrated_cache_2gib_default_and_lru_stats(self):
        from mlx_lm.models.mongrelkv import (
            DEFAULT_HYDRATED_CACHE_MAX_BYTES,
            DEFAULT_HYDRATED_CACHE_MAX_ENTRIES,
            MAX_DECODED_BYTES,
            MAX_HYBRID_PAGE_BYTES,
            MAX_MONGREL_KV_BLOB_BYTES,
            MongrelKVPageCache,
            _BoundedLruCache,
        )

        two_gib = 2 * 1024 * 1024 * 1024
        one_gib = 1 * 1024 * 1024 * 1024
        four_gib = 4 * 1024 * 1024 * 1024
        self.assertEqual(DEFAULT_HYDRATED_CACHE_MAX_BYTES, two_gib)
        self.assertEqual(DEFAULT_HYDRATED_CACHE_MAX_ENTRIES, 16)
        self.assertEqual(MAX_MONGREL_KV_BLOB_BYTES, one_gib)
        self.assertEqual(MAX_DECODED_BYTES, four_gib)
        self.assertEqual(MAX_HYBRID_PAGE_BYTES, one_gib)

        pc = MongrelKVPageCache()
        self.assertEqual(pc.hydrated_cache.max_bytes, two_gib)
        self.assertEqual(pc.hydrated_cache.max_entries, 16)
        all_stats = pc.get_cache_stats()
        self.assertEqual(all_stats["hydrated_cache"]["max_bytes"], two_gib)
        self.assertEqual(all_stats["hydrated_cache"]["max_entries"], 16)

        cache = _BoundedLruCache(max_entries=2, max_bytes=100)
        self.assertIsNone(cache.get("a"))
        self.assertTrue(cache.put("a", "va", 60))
        self.assertEqual(cache.get("a"), "va")
        self.assertTrue(cache.put("b", "vb", 60))
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.get("b"), "vb")
        self.assertEqual(
            cache.stats(),
            {
                "entries": 1,
                "resident_bytes": 60,
                "max_entries": 2,
                "max_bytes": 100,
                "hits": 2,
                "misses": 2,
                "evictions": 1,
            },
        )

    def test_stat_verified_hydrated_first_fast_path(self):
        import time
        from unittest.mock import patch

        import mlx_lm.models.mongrelkv as _mk_mod
        from mlx_lm.models.mongrelkv import (
            DEFAULT_PATH_META_CACHE_MAX_ENTRIES,
            MongrelKVIntegrityError,
            MongrelKVPageCache,
            MongrelKVSecurityError,
            MongrelKVValidationError,
        )

        rng = np.random.default_rng(73)
        lmap1 = {
            0: (
                rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.4,
                rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.4,
            )
        }
        lmap2 = {
            0: (
                rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.7,
                rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.7,
            )
        }
        blob1 = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=4,
            layers_kv=lmap1,
            layer_quants={0: KvQuantKind.INT8_G32},
            n_kv_heads=2,
        )
        blob2 = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=4,
            layers_kv=lmap2,
            layer_quants={0: KvQuantKind.INT8_G32},
            n_kv_heads=2,
        )
        self.assertEqual(len(blob1), len(blob2))
        sha1 = compute_sha256_hex(blob1)
        crc1 = compute_crc32(blob1)
        sha2 = compute_sha256_hex(blob2)
        self.assertNotEqual(sha1, sha2)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_path = root / "doc1.mkkv"
            p_path.write_bytes(blob1)

            pc = MongrelKVPageCache()
            self.assertFalse(pc.immutable_page_cache)
            self.assertFalse(pc.strict_disk_reverify)
            self.assertEqual(
                pc.path_meta_cache.max_entries, DEFAULT_PATH_META_CACHE_MAX_ENTRIES
            )

            # Cold load reads disk, populates path_meta_cache (blob-free!), then hydrates.
            s1, raw1, pd1 = pc.load_verified_summary(
                "doc1.mkkv",
                allowed_dir=root,
                tenant_id="t1",
                expected_sha256=sha1,
                expected_crc32=crc1,
            )
            self.assertIsNotNone(raw1)
            self.assertEqual(pc.stats["stat_fast_path_hits"], 0)
            self.assertEqual(pc.stats["stat_fast_path_misses"], 1)
            self.assertEqual(len(pc.path_meta_cache), 1)
            meta_vals = [v[0] for v in pc.path_meta_cache._entries.values()]
            self.assertTrue(
                all(
                    lv._k is None and lv.k_data is None
                    for lv in meta_vals[0].summary.page_metadata.layers
                )
            )

            c_cold = [KVCache()]
            hr_cold = hydrate_prompt_cache(
                None,
                c_cold,
                s1.to_loaded_page(),
                dtype=mx.float32,
                page_cache=pc,
                raw_blob=raw1,
                tenant_id="t1",
                policy_digest=pd1,
            )
            self.assertFalse(hr_cold.extra_metadata["hydrated_cache_hit"])

            # 1. Warm hydrated hit under default immutable_page_cache=False performs
            #    ZERO blob read and ZERO SHA-256 re-hash, returning exact hydrated state!
            read_calls = 0
            hash_calls = 0
            orig_read = MongrelKVPageCache._read_page_bundle_with_id
            orig_sha = _mk_mod.compute_sha256_hex

            def _counting_read(*a, **kw):
                nonlocal read_calls
                read_calls += 1
                return orig_read(*a, **kw)

            def _counting_sha(data):
                nonlocal hash_calls
                hash_calls += 1
                return orig_sha(data)

            with patch.object(
                MongrelKVPageCache, "_read_page_bundle_with_id", side_effect=_counting_read
            ), patch.object(_mk_mod, "compute_sha256_hex", side_effect=_counting_sha):
                s_warm, raw_warm, pd_warm = pc.load_verified_summary(
                    "doc1.mkkv",
                    allowed_dir=root,
                    tenant_id="t1",
                    expected_sha256=sha1,
                    expected_crc32=crc1,
                )
                self.assertIsNone(raw_warm)
                self.assertEqual(s_warm.sha256, sha1)
                self.assertEqual(s_warm.crc32, crc1)
                self.assertEqual(read_calls, 0)
                self.assertEqual(hash_calls, 0)
                self.assertEqual(pc.stats["stat_fast_path_hits"], 1)

                c_warm = [KVCache()]
                hr_warm = hydrate_prompt_cache(
                    None,
                    c_warm,
                    s_warm.to_loaded_page(),
                    dtype=mx.float32,
                    page_cache=pc,
                    raw_blob=raw_warm,
                    raw_blob_loader=lambda: pc.load_pinned_blob(
                        "doc1.mkkv", s_warm, allowed_dir=root
                    ),
                    tenant_id="t1",
                    policy_digest=pd_warm,
                )
                self.assertTrue(hr_warm.extra_metadata["hydrated_cache_hit"])
                self.assertEqual(read_calls, 0)
                self.assertEqual(hash_calls, 0)

            np.testing.assert_array_equal(
                np.asarray(c_warm[0].keys, dtype=np.float32),
                np.asarray(c_cold[0].keys, dtype=np.float32),
            )
            np.testing.assert_array_equal(
                np.asarray(c_warm[0].values, dtype=np.float32),
                np.asarray(c_cold[0].values, dtype=np.float32),
            )

            # 2. Fail-closed digest-pin mismatch rejection on a warm stat-verified hit!
            with self.assertRaises(MongrelKVIntegrityError):
                pc.load_verified_summary(
                    "doc1.mkkv",
                    allowed_dir=root,
                    tenant_id="t1",
                    expected_sha256="0" * 64,
                )
            with self.assertRaises(MongrelKVIntegrityError):
                pc.load_verified_summary(
                    "doc1.mkkv",
                    allowed_dir=root,
                    tenant_id="t1",
                    expected_crc32=(crc1 ^ 0x1),
                )

            # 3. strict_disk_reverify=True (kwarg and env var) forces full re-read!
            read_calls = 0
            with patch.object(
                MongrelKVPageCache, "_read_page_bundle_with_id", side_effect=_counting_read
            ):
                s_strict, raw_strict, _ = pc.load_verified_summary(
                    "doc1.mkkv",
                    allowed_dir=root,
                    tenant_id="t1",
                    expected_sha256=sha1,
                    strict_disk_reverify=True,
                )
                self.assertIsNotNone(raw_strict)
                self.assertEqual(s_strict.sha256, sha1)
                self.assertEqual(read_calls, 1)

            with patch.dict(os.environ, {"MONGRELKV_STRICT_DISK_REVERIFY": "1"}):
                pc_env = MongrelKVPageCache()
                self.assertTrue(pc_env.strict_disk_reverify)
                read_calls = 0
                with patch.object(
                    MongrelKVPageCache,
                    "_read_page_bundle_with_id",
                    side_effect=_counting_read,
                ):
                    _, raw_env, _ = pc_env.load_verified_summary(
                        "doc1.mkkv", allowed_dir=root, tenant_id="t1"
                    )
                    self.assertIsNotNone(raw_env)
                    self.assertEqual(read_calls, 1)
                    self.assertEqual(len(pc_env.path_meta_cache), 0)

            # Tenant isolation + invalidate_tenant leaves other tenants intact.
            s_t2, raw_t2, pd_t2 = pc.load_verified_summary(
                "doc1.mkkv", allowed_dir=root, tenant_id="t2"
            )
            self.assertIsNotNone(raw_t2)
            hydrate_prompt_cache(
                None,
                [KVCache()],
                s_t2.to_loaded_page(),
                dtype=mx.float32,
                page_cache=pc,
                raw_blob=raw_t2,
                tenant_id="t2",
                policy_digest=pd_t2,
            )
            pc.invalidate_tenant("t2")
            self.assertEqual(len(pc.path_meta_cache), 1)
            s_t1_still, raw_t1_still, _ = pc.load_verified_summary(
                "doc1.mkkv", allowed_dir=root, tenant_id="t1"
            )
            self.assertIsNone(raw_t1_still)
            self.assertEqual(s_t1_still.sha256, sha1)

            # 4. Symlink rejection (O_NOFOLLOW / follow_symlinks=False) in stat path!
            sym_path = root / "sym_doc.mkkv"
            os.symlink(p_path, sym_path)
            with self.assertRaises(MongrelKVSecurityError):
                pc.load_verified_summary("sym_doc.mkkv", allowed_dir=root, tenant_id="t1")
            with self.assertRaises(MongrelKVSecurityError):
                pc.load_verified_summary(sym_path, tenant_id="t1")

            # 5. Same-size in-place overwrite + mtime restore (os.utime) changing ctime
            #    MUST detect corrupted/mutated bytes fail-closed!
            st_orig = os.stat(p_path)
            time.sleep(0.02)
            corrupt_blob = bytearray(blob2)
            corrupt_blob[0:4] = b"XXXX"
            self.assertEqual(len(corrupt_blob), len(blob1))
            wfd = os.open(str(p_path), os.O_WRONLY)
            try:
                os.write(wfd, bytes(corrupt_blob))
            finally:
                os.close(wfd)
            os.utime(p_path, ns=(st_orig.st_atime_ns, st_orig.st_mtime_ns))
            st_after = os.stat(p_path)
            self.assertEqual(st_after.st_ino, st_orig.st_ino)
            self.assertEqual(st_after.st_size, st_orig.st_size)
            self.assertEqual(st_after.st_mtime_ns, st_orig.st_mtime_ns)
            self.assertNotEqual(st_after.st_ctime_ns, st_orig.st_ctime_ns)

            evictions_before = pc.stats["stat_stale_evictions"]
            with self.assertRaises(MongrelKVIntegrityError):
                pc.load_verified_summary(
                    "doc1.mkkv",
                    allowed_dir=root,
                    tenant_id="t1",
                    expected_sha256=sha1,
                )
            self.assertEqual(pc.stats["stat_stale_evictions"], evictions_before + 1)
            self.assertEqual(len(pc.path_meta_cache), 0)

            with self.assertRaises(MongrelKVValidationError):
                pc.load_verified_summary("doc1.mkkv", allowed_dir=root, tenant_id="t1")

            # Valid same-size overwrite + mtime restore serves NEW page (never stale!).
            p_path.write_bytes(blob1)
            s_re, raw_re, pd_re = pc.load_verified_summary(
                "doc1.mkkv", allowed_dir=root, tenant_id="t1"
            )
            hydrate_prompt_cache(
                None,
                [KVCache()],
                s_re.to_loaded_page(),
                dtype=mx.float32,
                page_cache=pc,
                raw_blob=raw_re,
                tenant_id="t1",
                policy_digest=pd_re,
            )
            st_re = os.stat(p_path)
            time.sleep(0.02)
            wfd2 = os.open(str(p_path), os.O_WRONLY)
            try:
                os.write(wfd2, blob2)
            finally:
                os.close(wfd2)
            os.utime(p_path, ns=(st_re.st_atime_ns, st_re.st_mtime_ns))
            s_new, raw_new, _ = pc.load_verified_summary(
                "doc1.mkkv", allowed_dir=root, tenant_id="t1"
            )
            self.assertIsNotNone(raw_new)
            self.assertEqual(s_new.sha256, sha2)

            stats_all = pc.get_cache_stats()
            self.assertIn("path_meta_cache", stats_all)
            self.assertIn("stat_fast_path", stats_all)
            self.assertGreaterEqual(stats_all["stat_fast_path"]["hits"], 1)
            self.assertGreaterEqual(stats_all["stat_fast_path"]["stale_evictions"], 2)
            s_cli = setup_server_arg_parser().parse_args(
                ["--mongrel-kv-strict-disk-reverify"]
            )
            self.assertTrue(s_cli.mongrel_kv_strict_disk_reverify)

    def test_mkkv_byte_caps_gemma4_31b_and_configurable_overrides(self):
        from unittest.mock import patch

        from mlx_lm.models.mongrelkv import (
            MAX_DECODED_BYTES,
            MAX_MONGREL_KV_BLOB_BYTES,
            MKKV_HEADER_FMT,
            MKKV_MAGIC,
            MKKV_QUANT_MIXED_V2,
            MKKV_V2_LAYER_DESC_FMT,
            MKKV_VERSION_V2,
            SCOPE_TO_WIRE_ID,
            resolve_max_blob_bytes,
            resolve_max_decoded_bytes,
            resolve_mongrelkv_page_path,
        )

        self.assertEqual(MAX_MONGREL_KV_BLOB_BYTES, 1 * 1024 * 1024 * 1024)
        self.assertEqual(MAX_DECODED_BYTES, 4 * 1024 * 1024 * 1024)
        self.assertEqual(resolve_max_blob_bytes(), 1 * 1024 * 1024 * 1024)
        self.assertEqual(resolve_max_decoded_bytes(), 4 * 1024 * 1024 * 1024)

        def _build_zero_gemma4_31b_v2_blob(n_tokens: int) -> bytes:
            # Gemma-4-31B global geometry: 10 global layers, 4 KV heads, head_dim=512,
            # 9 x int4_g32 + last layer int8_g32. All-zero quants + FP16 1.0 scales.
            lids = (5, 11, 17, 23, 29, 35, 41, 47, 53, 59)
            n_kv_heads = 4
            hd = 512
            n_el = n_tokens * n_kv_heads * hd
            scales_len = (n_el // 32) * 2
            scales_one = b"\x00\x3c" * (scales_len // 2)
            q4_len = n_el // 2
            q8_len = n_el
            q4_zeros = bytes(q4_len)
            q8_zeros = bytes(q8_len)
            buf = bytearray()
            buf.extend(
                struct.pack(
                    MKKV_HEADER_FMT,
                    MKKV_MAGIC,
                    MKKV_VERSION_V2,
                    SCOPE_TO_WIRE_ID["generic_global"],
                    MKKV_QUANT_MIXED_V2,
                    0,
                    n_kv_heads,
                    n_tokens,
                    len(lids),
                    0,
                )
            )
            for lid in lids:
                is_last = lid == lids[-1]
                lq = KvQuantKind.INT8_G32 if is_last else KvQuantKind.INT4_G32
                d_bytes = q8_zeros if is_last else q4_zeros
                buf.extend(
                    struct.pack(
                        MKKV_V2_LAYER_DESC_FMT,
                        lid,
                        hd,
                        lq.as_v2_u8(),
                        lq.group_size,
                        0,
                        0,
                        len(d_bytes),
                        len(d_bytes),
                        scales_len,
                        scales_len,
                    )
                )
                buf.extend(d_bytes)
                buf.extend(d_bytes)
                buf.extend(scales_one)
                buf.extend(scales_one)
            return bytes(buf)

        # 1. Exact Gemma-4-31B 4,004-token page (~95.8 MiB wire, 625.6 MiB worst-case FP32)
        #    used to fail at layer 5 (328,007,680 > 268,435,456); must succeed by default!
        g4_4k_blob = _build_zero_gemma4_31b_v2_blob(4004)
        self.assertGreater(len(g4_4k_blob), 95 * 1024 * 1024)
        expected_4k_fp32 = 10 * 4004 * 4 * 512 * 2 * 4
        self.assertEqual(expected_4k_fp32, 656_015_360)
        parsed_4k = parse_mkkv(g4_4k_blob, validate_numeric=True, decode_tensors=False)
        self.assertEqual(parsed_4k.n_tokens, 4004)
        self.assertEqual(len(parsed_4k.layers), 10)

        with tempfile.TemporaryDirectory() as td:
            p4k = Path(td) / "gemma4_31b_4004.mkkv"
            p4k.write_bytes(g4_4k_blob)
            loaded_4k = load_mongrelkv_page(p4k, decode_tensors=False)
            self.assertEqual(loaded_4k.page.n_tokens, 4004)

            # Reproduce the old 256 MiB cap explicitly and verify the error prints the
            # FULL-PAGE decoded size (656,015,360 — NOT a mid-loop partial layer sum!)
            # so retrying with the exact value printed in the error immediately succeeds!
            import re

            with self.assertRaises(MongrelKVValidationError) as ctx_old:
                load_mongrelkv_page(
                    p4k, decode_tensors=False, max_decoded_bytes=256 * 1024 * 1024
                )
            msg_old = str(ctx_old.exception)
            self.assertNotIn("328007680", msg_old)
            m_dec = re.search(
                r"set MONGRELKV_MAX_DECODED_BYTES to at least (\d+) or pass max_decoded_bytes=(\d+)",
                msg_old,
            )
            self.assertIsNotNone(m_dec, msg_old)
            assert m_dec is not None
            self.assertEqual(m_dec.group(1), m_dec.group(2))
            suggested_dec = int(m_dec.group(1))
            self.assertEqual(suggested_dec, expected_4k_fp32)
            # Setting MONGRELKV_MAX_DECODED_BYTES to the exact printed integer succeeds on retry!
            with patch.dict(
                os.environ, {"MONGRELKV_MAX_DECODED_BYTES": str(suggested_dec)}
            ):
                retried_dec = load_mongrelkv_page(p4k, decode_tensors=False)
                self.assertEqual(retried_dec.page.n_tokens, 4004)

            # Verify env var override also enforces bounds on load_mongrelkv_page.
            with patch.dict(
                os.environ, {"MONGRELKV_MAX_DECODED_BYTES": str(256 * 1024 * 1024)}
            ):
                with self.assertRaises(MongrelKVValidationError) as ctx_env_dec:
                    load_mongrelkv_page(p4k, decode_tensors=False)
                self.assertIn(
                    f"to at least {expected_4k_fp32}", str(ctx_env_dec.exception)
                )
                # Explicit kwarg takes precedence over env var.
                loaded_override = load_mongrelkv_page(
                    p4k, decode_tensors=False, max_decoded_bytes=expected_4k_fp32
                )
                self.assertEqual(loaded_override.page.n_tokens, 4004)

            # Verify blob byte cap via kwarg and env var across load/resolve/cache
            # prints exact full blob size and succeeds immediately on retry.
            with self.assertRaises(MongrelKVValidationError) as ctx_blob:
                load_mongrelkv_page(
                    p4k, decode_tensors=False, max_blob_bytes=len(g4_4k_blob) - 1
                )
            msg_blob = str(ctx_blob.exception)
            m_blob = re.search(
                r"set MONGRELKV_MAX_BLOB_BYTES to at least (\d+) or pass max_blob_bytes=(\d+)",
                msg_blob,
            )
            self.assertIsNotNone(m_blob, msg_blob)
            assert m_blob is not None
            self.assertEqual(int(m_blob.group(1)), len(g4_4k_blob))
            self.assertEqual(int(m_blob.group(2)), len(g4_4k_blob))
            with patch.dict(
                os.environ, {"MONGRELKV_MAX_BLOB_BYTES": m_blob.group(1)}
            ):
                retried_blob = load_mongrelkv_page(p4k, decode_tensors=False)
                self.assertEqual(retried_blob.page.n_tokens, 4004)

            with self.assertRaises(MongrelKVValidationError) as ctx_res:
                resolve_mongrelkv_page_path(
                    "gemma4_31b_4004.mkkv",
                    td,
                    max_blob_bytes=len(g4_4k_blob) - 1,
                )
            self.assertIn(
                f"set MONGRELKV_MAX_BLOB_BYTES to at least {len(g4_4k_blob)}",
                str(ctx_res.exception),
            )

            # Hard upper bound never suggests an impossible env value.
            from mlx_lm.models.mongrelkv import (
                _MAX_CONFIGURABLE_BYTE_LIMIT,
                _blob_limit_override_hint,
                _decoded_limit_override_hint,
            )
            hard_dec_hint = _decoded_limit_override_hint(
                _MAX_CONFIGURABLE_BYTE_LIMIT + 1
            )
            self.assertIn("hard maximum", hard_dec_hint)
            self.assertNotIn("MONGRELKV_MAX_DECODED_BYTES", hard_dec_hint)
            hard_blob_hint = _blob_limit_override_hint(
                _MAX_CONFIGURABLE_BYTE_LIMIT + 1
            )
            self.assertIn("hard maximum", hard_blob_hint)
            self.assertNotIn("MONGRELKV_MAX_BLOB_BYTES", hard_blob_hint)

            with patch.dict(
                os.environ, {"MONGRELKV_MAX_BLOB_BYTES": str(len(g4_4k_blob) - 1)}
            ):
                with self.assertRaises(MongrelKVValidationError):
                    resolve_mongrelkv_page_path("gemma4_31b_4004.mkkv", td)
                with self.assertRaises(MongrelKVValidationError):
                    load_mongrelkv_page(p4k, decode_tensors=False)
                # Explicit kwarg overrides stricter env var.
                self.assertEqual(
                    resolve_mongrelkv_page_path(
                        "gemma4_31b_4004.mkkv", td, max_blob_bytes=len(g4_4k_blob)
                    ),
                    p4k.resolve(),
                )

            # Verify MongrelKVPageCache enforces stricter caps even on cached hits.
            pc = MongrelKVPageCache()
            summary, _, _ = pc.load_verified_summary(
                "gemma4_31b_4004.mkkv", allowed_dir=td, tenant_id="t1"
            )
            self.assertEqual(summary.page_metadata.n_tokens, 4004)
            with self.assertRaises(MongrelKVValidationError) as ctx_cache_dec:
                pc.load_verified_summary(
                    "gemma4_31b_4004.mkkv",
                    allowed_dir=td,
                    tenant_id="t1",
                    max_decoded_bytes=256 * 1024 * 1024,
                )
            self.assertIn("MONGRELKV_MAX_DECODED_BYTES", str(ctx_cache_dec.exception))
            with self.assertRaises(MongrelKVValidationError) as ctx_cache_blob:
                pc.load_verified_summary(
                    "gemma4_31b_4004.mkkv",
                    allowed_dir=td,
                    tenant_id="t1",
                    max_blob_bytes=len(g4_4k_blob) - 1,
                )
            self.assertIn("MONGRELKV_MAX_BLOB_BYTES", str(ctx_cache_blob.exception))

        # 2. Small real encoded page tests encode_mkkv_v1/v2 & parse_mkkv bounds.
        rng = np.random.default_rng(17)
        small_kv = {
            0: (
                rng.standard_normal((8, 2, 32)).astype(np.float32) * 0.2,
                rng.standard_normal((8, 2, 32)).astype(np.float32) * 0.2,
            )
        }
        small_v1 = encode_mkkv_v1(
            scope="generic_global",
            quant=KvQuantKind.INT8_G32,
            n_tokens=8,
            layers_kv=small_kv,
            n_kv_heads=2,
        )
        small_v2 = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=8,
            layers_kv=small_kv,
            layer_quants={0: KvQuantKind.INT8_G32},
            n_kv_heads=2,
        )
        with self.assertRaises(MongrelKVValidationError) as ctx_ev1:
            encode_mkkv_v1(
                scope="generic_global",
                quant=KvQuantKind.INT8_G32,
                n_tokens=8,
                layers_kv=small_kv,
                n_kv_heads=2,
                max_blob_bytes=len(small_v1) - 1,
            )
        self.assertIn("MONGRELKV_MAX_BLOB_BYTES", str(ctx_ev1.exception))
        with self.assertRaises(MongrelKVValidationError) as ctx_ev2:
            encode_mkkv_v2(
                scope="generic_global",
                n_tokens=8,
                layers_kv=small_kv,
                layer_quants={0: KvQuantKind.INT8_G32},
                n_kv_heads=2,
                max_blob_bytes=len(small_v2) - 1,
            )
        self.assertIn("MONGRELKV_MAX_BLOB_BYTES", str(ctx_ev2.exception))
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(small_v2, max_blob_bytes=len(small_v2) - 1)
        # Decoded FP32 size of small_v2 is 8 * 2 * 32 * 2 * 4 = 4096 bytes.
        self.assertEqual(parse_mkkv(small_v2, max_decoded_bytes=4096).n_tokens, 8)
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(small_v2, max_decoded_bytes=4095)

        # 3. Fail-closed validation of malformed/non-positive env vars and kwargs.
        bad_env_vals = [
            "",
            "   ",
            "0",
            "-1",
            "+1024",
            " 1024 ",
            "100MB",
            "1.5",
            "0x1000",
            "abc",
            str((1 << 40) + 1),
        ]
        for bad in bad_env_vals:
            with patch.dict(os.environ, {"MONGRELKV_MAX_BLOB_BYTES": bad}):
                with self.assertRaises(MongrelKVValidationError):
                    resolve_max_blob_bytes()
            with patch.dict(os.environ, {"MONGRELKV_MAX_DECODED_BYTES": bad}):
                with self.assertRaises(MongrelKVValidationError):
                    resolve_max_decoded_bytes()

        with patch.dict(
            os.environ,
            {
                "MONGRELKV_MAX_BLOB_BYTES": "1048576",
                "MLX_MONGRELKV_MAX_BLOB_BYTES": "2097152",
            },
        ):
            with self.assertRaises(MongrelKVValidationError):
                resolve_max_blob_bytes()

        for bad_kw in (0, -1, True, False, "1024", 1.5, (1 << 40) + 1):
            with self.assertRaises(MongrelKVValidationError):
                resolve_max_blob_bytes(bad_kw)  # type: ignore[arg-type]
            with self.assertRaises(MongrelKVValidationError):
                resolve_max_decoded_bytes(bad_kw)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
