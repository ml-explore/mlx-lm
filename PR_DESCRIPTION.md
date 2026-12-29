# Add Opt-In Mindfall MongrelKV v1/v2, MHSP, and CHSP Cache Hydration

## Summary

This PR adds opt-in support for loading and hydrating precomputed Mindfall binary memory pages into native `mlx-lm` prompt caches:

- **Sparse global-only `.mkkv` v1/v2 pages** (e.g., Gemma 4 / Bolt E4B `fa_5_11_17_23` with uniform `bf16`/`int8_g32`/`int4_g32` in v1 or mixed per-layer precision such as `l23q8_restq4` in v2).
- **Qwen4 hybrid recurrent-state `MHSP` v1/v2 pages** (QSA global KV + `QSAIndexer` cache, GatedDeltaNet conv + FP32 recurrent state, and PLE conv/token history).
- **Cascade 3 / Nemotron-H hybrid recurrent-state `CHSP` v1/v2 pages** (Mamba-2 conv + FP32 SSM recurrent state + NoPE global attention KV).

The feature is strictly opt-in (`--mongrel-kv-page` in `mlx_lm.generate` and `mlx_lm.server`). When unset, CLI, server, batching, and prompt-caching behavior are unchanged.

## Motivation & Apple Silicon Unified-Memory Benefits

Large hybrid and sliding-window models on Apple Silicon Macs (such as 30B–35B MoEs like Qwen4-35B-A3B and Cascade 3-30B-A3B, as well as Bolt E4B) spend substantial unified memory and prefill latency recomputing recurring context prefixes. Precomputed binary pages eliminate repeated prompt prefill while keeping disk and unified-memory footprints compact:

| Architecture | Page Format | On-Disk Footprint | Live MLX Cache Hydration |
| --- | --- | --- | --- |
| Gemma 4 / Bolt E4B (`gemma4_text`) | `.mkkv` v2 (`fa_5_11_17_23`, `l23q8_restq4`) | `5,632 B/tok` (~10.18× smaller than 24-layer BF16, ~2.91× smaller than 4-layer BF16) | Global layers `(5, 11, 17, 23)` hydrated into `KVCache`; 20 SWA `RotatingKVCache` entries remain empty/untouched |
| Qwen4-35B-A3B (`qwen4_exp`) | `MHSP` v2 (`Int8Group32` recurrent + `Q8_0` KV) | ~3.22× smaller than FP32 `MHSP` v1 | QSA hydrated into `CacheList(KVCache, KVCache)` (`self_attn` + `QSAIndexer`); GDN & PLE hydrated into `ArraysCache` with FP32 recurrent state |
| Cascade 3-30B-A3B (`nemotron_h`) | `CHSP` v2 (`Int8Group32` recurrent + `Q8_0` KV) | ~3.42× smaller than FP32 `CHSP` v1 | Mamba-2 hydrated into `ArraysCache(2)` with FP32 SSM state; attention hydrated into `KVCache` |

## Architecture

### New Module: `mlx_lm/models/mongrelkv.py`

1. **Fail-Closed Binary Codecs (byte-exact with Mindfall's Rust codecs)**
   - **`.mkkv` v1/v2**: Exact IEEE-754 BF16/FP16 RNE conversion, `int8_g32` (`[-127, 127]`), and packed nibble two's-complement `int4_g32` (`[-8, 7]`, low nibble = even index, high nibble = odd index). Rejects bad magic, unsupported versions, non-zero flags, invalid v2 quant sentinels (`0xFF` header / `layer_quant_id == 0`), truncation, trailing bytes, out-of-range layer IDs, huge decoded sizes (checked before allocation), and any NaN/Inf tensors or scales.
   - **`MHSP` v1/v2 & `CHSP` v1/v2**: Common 152-byte `HybridEnvelope`, full Qwen4 / Cascade headers, `Q8_0` (`32` int8 weights + FP16 scale) and `F16` KV codecs, and recurrent v2 `Int8Group32` / `BF16` codecs with all adversarial decode checks (`-0.0`/negative/Inf/NaN scale, zero scale with non-zero weight, non-canonical `q == -128`, decompression-bomb FP32 expansion ceiling before allocation, and strict rejection of `HYBRID_FLAG_ENABLE_THINKING`).
   - **Integrity, Provenance & TOCTOU Hardening**: CRC32 (`verify_crc32`), SHA-256, RFC 2104 HMAC-SHA256 sidecar authentication (`--mongrel-kv-hmac-key-file` with mandatory sibling `.raw` + combined checksum binding), single-pinned-`dirfd` component-wise `O_NOFOLLOW | O_DIRECTORY` + `O_NONBLOCK` + `fstat(S_ISREG)` confined bundle loading, sidecar `.manifest.json` cross-validation, mandatory effective `system_prompt_sha256` verification (unconditionally rejected on `/v1/completions`), complete thinking/reasoning control fail-closed guards, and automatic local-model `base_fingerprint` / `vo_basis_sha256` enforcement (`resolve_local_model_base_fingerprint`).

2. **Exact RoPE Position Rebasing, Native Cache Hydration, Live Extraction & Capability Discovery**
   - `rebase_partial_rope_keys` applies exact FP64-accumulated RoPE delta rotations (`pos_offset - captured_token_origin`, `|delta_pos| <= 2^53 - 1`) matching Gemma 4 `ProportionalRoPE`, NEOX, and interleaved (`traditional`) RoPE, failing closed on YaRN `ext_factor != 0` and post-RoPE K-norm.
   - `hydrate_prompt_cache` validates every layer index, cache class (`KVCache`, `RotatingKVCache`, `CacheList`, `ArraysCache`), model head/layer geometry, looped-model guard, and target cache offset before committing atomically (resetting expired pre-window SWA `RotatingKVCache` entries when `pos_offset > 0` and `n_tokens >= sliding_window`):
     - **Bolt sparse `fa_5_11_17_23`**: Hydrates only global `KVCache` layers and verifies discarded SWA `RotatingKVCache` layers remain clean/empty.
     - **Qwen4 `MHSP`**: Hydrates `CacheList(KVCache, KVCache)` (preserving `QSAIndexer` raw key ring and pooled block keys at `(blk + 1) * stride - 1`), `ArraysCache(2)` GDN conv + FP32 recurrent state `[1, Hv, Dv, Dk]`, and `ArraysCache(4)` PLE conv state + EOS-XORed trailing n-gram token history.
     - **Cascade 3 `CHSP`**: Validates `layer_pattern` ordering against `nemotron_h.make_cache()` (`ArraysCache(2)` for `"M"` with FP32 SSM state, `KVCache` for `"*"`).
   - **Live Cache Extraction & Dynamic Capabilities**: `extract_mkkv_page`, `extract_mhsp_page`, `extract_chsp_page`, and unified `extract_mongrelkv_page` serialize live MLX prompt caches directly into canonical `.mkkv` v1/v2, `MHSP` v1/v2 (`rec8`), and `CHSP` v1/v2 (`rec8`) pages; `describe_mongrelkv_capabilities(model)` exposes dynamic capability discovery (surfaced via `GET /v1/mongrelkv/capabilities`).

### Opt-In CLI & Server Wiring

- **`mlx_lm/generate.py`**:
  - Adds `--mongrel-kv-page`, `--mongrel-kv-pos-offset`, `--mongrel-kv-system-prompt-sha256`, and `--mongrel-kv-base-fingerprint`.
  - Rejects combining `--prompt-cache-file` or `--draft-model` with `--mongrel-kv-page` and rejects auxiliary flags when `--mongrel-kv-page` is unset.
  - Always enforces effective `--system-prompt` SHA-256 against policy and manifest `system_prompt_sha256` (including empty `""`), auto-enforces local model `mindfall_base_fingerprint.json` / `.safetensors` V/O basis fingerprint, and prefills `prompt[:pos_offset]` before RoPE-rebased hydration when `--mongrel-kv-pos-offset > 0`.
- **`mlx_lm/server.py`**:
  - Factors out `setup_arg_parser()` and adds `--mongrel-kv-page`, `--mongrel-kv-dir`, `--mongrel-kv-system-prompt-sha256`, and `--mongrel-kv-base-fingerprint`.
  - Per-request JSON fields (`mongrel_kv_page`, `mongrel_kv_pos_offset`, `mongrel_kv_system_prompt_sha256`, `mongrel_kv_base_fingerprint`) fail closed unless `--mongrel-kv-dir` is configured; `resolve_mongrelkv_page_path` blocks absolute paths, `..`, backslashes, NUL bytes, non-regular files, and symlink escapes.
  - Always enforces effective chat/text system prompt SHA-256 (supporting OpenAI text fragments, failing closed on empty/conflicting system prompts), auto-enforces local model base fingerprints, supports end-to-end `mongrel_kv_pos_offset > 0` prefix prefill + RoPE-rebased hydration, and cannot weaken server policy digests.
  - MongrelKV requests bypass `BatchGenerator` (`_is_batchable` returns `False`), hydrate into a fresh per-request cache, never read from or insert into the shared text-prefix `LRUPromptCache`, and return HTTP `400` on `MongrelKVError`.

## Usage Examples

### CLI (`mlx_lm.generate`)

```bash
python -m mlx_lm generate \
  --model /path/to/model \
  --mongrel-kv-page /path/to/context.mkkv \
  --mongrel-kv-base-fingerprint <64-hex-sha256> \
  --prompt "Summarize the key constraint from the loaded page."
```

### Server (`mlx_lm.server`)

```bash
python -m mlx_lm server \
  --model /path/to/model \
  --mongrel-kv-dir /srv/mongrelkv-pages \
  --mongrel-kv-base-fingerprint <64-hex-sha256>
```

```bash
curl -s http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "What was the contract deadline?"}],
    "mongrel_kv_page": "tenant-a/contract.mhsp",
    "max_tokens": 128
  }'
```

### Python API (with prefilled system prompt + RoPE rebasing)

```python
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.mongrelkv import hydrate_prompt_cache, load_mongrelkv_page

model, tokenizer = load("/path/to/bolt-e4b")
cache = make_prompt_cache(model)

# Optional: prefill S system-prompt tokens first, then inject page at pos_offset=S.
sys_tokens = tokenizer.encode(system_prompt)
model(mx.array([sys_tokens]), cache=cache)

page = load_mongrelkv_page(
    "/path/to/memory.mkkv",
    expected_base_fingerprint=base_fp,
)
hydrate_prompt_cache(model, cache, page, pos_offset=len(sys_tokens))
```

## Verification

All checks ran in an isolated Python 3.12 venv with real `mlx` (`mlx-cpu==0.33.0`):

```bash
ruff check mlx_lm/models/mongrelkv.py mlx_lm/generate.py mlx_lm/server.py tests/test_mongrelkv.py
black --check mlx_lm/models/mongrelkv.py mlx_lm/generate.py mlx_lm/server.py tests/test_mongrelkv.py
isort --check --profile=black mlx_lm/models/mongrelkv.py mlx_lm/generate.py mlx_lm/server.py tests/test_mongrelkv.py
pytest -v tests/test_mongrelkv.py
python -m unittest -v tests.test_mongrelkv tests.test_model_packages \
  tests.test_server.TestTextStateMachine tests.test_server.TestApplyStopWords \
  tests.test_server.TestHandleCompletion tests.test_server.TestToolCallFormatter \
  tests.test_server.TestKeepalive
```

Results:
- **Codecs & Golden Parity**: Verified bit-exact CRC32 and SHA-256 parity against Mindfall's compiled Rust encoders across all 4 `.mkkv` formats (`v1 bf16`, `v1 int8_g32`, `v1 int4_g32`, `v2 l23q8_restq4`) and all 6 `MHSP` v1/v2 & `CHSP` v1/v2 formats (FP32, `Int8Group32`, `BF16`), plus tail/subnormal/canonical-zero edge cases.
- **Native MLX Execution**: Verified real MLX forward passes on `gemma4_text` (sparse 4-layer `fa_5_11_17_23` with untouched `RotatingKVCache` + RoPE rebasing after system prompt + end-to-end server/CLI `pos_offset > 0`), `qwen4_exp` (`MHSP` v1/v2 with live sparse `QSAIndexer` selection and PLE, cosine > 0.9999 and 100% argmax parity vs full prefill), and `nemotron_h` (`CHSP` v1/v2, cosine > 0.9999 and 100% argmax parity vs full prefill).
- **Fail-Closed Security & Isolation**: Verified corrupt CRC32, truncation, trailing bytes, bad magic/version/flags, NaN/Inf/adversarial `Int8Group32`, decompression-bomb header rejection before allocation, strict effective `system_prompt_sha256` & auto local-model `base_fingerprint` enforcement, manifest cross-validation, `O_NOFOLLOW` + `fstat` reads, path traversal / symlink escape rejection, strict MHSP PLE/indexer/GDN validation, HTTP 400 error mapping, `LRUPromptCache` non-pollution, and CLI/server default no-op regressions.
- **Lint & Existing Suite**: `ruff`, `black`, `isort`, `tests/test_mongrelkv.py` (26/26, including live 3-family extract -> hydrate -> forward parity, dynamic capability discovery, and R4 security hardening), `tests.test_model_packages` (5/5), and non-HF `tests.test_server` unit tests (18/18) all pass (49/49 unittest) on Linux x86_64 `mlx-cpu==0.33.0`; Apple Silicon Metal runtime benchmarks require a macOS Apple Silicon host.
