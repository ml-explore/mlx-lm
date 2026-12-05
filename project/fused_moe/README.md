# Distinct-expert MoE kernel (Metal, via MLX)

MLX's stock MoE path (`gather_qmm`) streams an expert's weights once per (row, expert)
pair, so 8 rows that all pick expert 5 read expert 5 eight times. This kernel reads each
**distinct** expert once per call and applies it to every row that chose it.

It is written with `mx.fast.metal_kernel`: no MLX fork, no C++ build. `install()` routes
every eligible `SwitchGLU` call in mlx-lm through it and falls back to stock MLX for
anything it does not handle (prefill with more than 32 rows, unquantized models, etc.).

## Synchronization study: one dispatch (v8, v9)

v7 runs the MoE block as three dependent dispatches (prep -> gate_up -> down); every boundary
is an implicit device-wide barrier but also a launch and pipeline drain. `single_dispatch.py`
does the whole block in ONE dispatch and enforces the dependencies inside it:

- **v8, per-expert ready flags + ordered work queue.** Threadgroups claim work items from an
  atomic counter (prep < gate_up < down). gate_up waits on a "prep done" counter; a down tile
  for expert e waits only on e's gate_up tiles. Deadlock-free without any co-residency
  guarantee: an item only waits on lower-numbered items, already claimed by running threadgroups
  (`test_sync_logic.py` simulates this for resident limits 1..10000).
- **v9, global barriers + persistent threadgroups.** FUSED_PERSIST threadgroups (default 80) loop
  over each phase and meet at a grid-wide barrier. Deadlocks if they are not all resident, which
  Metal does not guarantee, so spins are bounded and set an error flag; `sweep_persist.py` finds
  the limit.
- Both publish with device-scope seq_cst fences, as our Metal litmus tests require.

## Versions

`--fused` / `install()` uses v7 for 2-8 rows (FUSED_VARIANT=v8/v9 to switch), v0 for 9-32 rows, and stock MLX for 1 row (with one
row nothing is shared between rows, and stock `gather_qmv` is faster).

- **v6 (default for 2-8 rows) / v7: 3 GPU operations per layer.** One prep kernel builds the task
  table and writes the padded, permuted float32 activations; the router's indices are read as-is;
  the down kernel writes the model dtype directly. v6 = v4's compute, v7 = v5's.
- **v4 / v5: task table built once.** v0-v3 rebuild the "distinct experts
  -> rows" table in every threadgroup, and the host has to launch min(rows*k, E) slots because it
  cannot know the distinct count without a GPU->CPU sync, so that overhead grows with rows even
  when the work does not. v4/v5 run a one-threadgroup kernel that writes the table to memory; the
  main kernels read their slot and empty slots exit at once. v4 = v2's compute, v5 = v3's.
- **v3: v2 + split-K + software pipelining.** The 4 simdgroups of a
  threadgroup share one 8-output tile and split the input columns, so there is 4x more independent
  memory traffic in flight; partial sums are added in threadgroup memory. Each simdgroup loads the
  next block's weights before multiplying the current block.
- **v2: weights dequantized straight into matrix registers.** Same 8x8
  simdgroup tiles as v1, but each lane writes its two elements of the weight matrix directly
  (`thread_elements()`) instead of staging every weight in threadgroup memory as a float. Columns
  inside each 64-column block are visited with stride 8 (activations permuted the same way on the
  host, `h` written permuted), so each lane's values come from whole packed words. Exact float32.
  The lane -> element layout is measured at run time by each simdgroup, not assumed.
- **v1: simdgroup-matrix tiles with threadgroup staging.** Each simdgroup computes 8 outputs x 8 rows
  with Apple's 8x8 `simdgroup_multiply_accumulate`. Activations load straight from memory as 8x8
  blocks shared by all 8 outputs; each weight word is dequantized once into threadgroup memory.
  Kernel 1 multiplies all (padded) rows by the expert and keeps only rows routed to it, and writes
  `h` grouped by expert so kernel 2 loads it contiguously.
- **v0 (fallback, 9-32 rows): one output per simdgroup, scalar dot products.** Correct but
  load-bound: each (row, output) dot product re-reads every activation one at a time, so its cost
  grows with rows even when the weights are read once. Kept as the simple reference.

## Design (shared by both: two dispatches)

| | |
|---|---|
| Kernel 1 (gate_up) | `h[p] = silu(Wg[e] x[row(p)]) * (Wu[e] x[row(p)])` for every pair p = (row, k) |
| Kernel 2 (down) | `y[p] = Wd[e] h[p]` |
| Work unit | one threadgroup = (slot, tile): slot = one distinct expert, tile = 8 output neurons, one per simdgroup |
| Inner loop | 32 lanes stride over the packed weight row (coalesced `uint32` loads), dequantize each word once, FMA into one accumulator per row of that expert, `simd_sum` at the end |
| Task table | every threadgroup rebuilds "distinct experts -> pairs" from the routing ids in threadgroup memory (<= 256 pairs); no extra dispatch, no host sync; unused slots exit at once |
| Weights | MLX affine format as-is (4- or 8-bit, group 64; Granite's 8-bit down works) |
| Math | float32 throughout; output cast back to the model dtype |

Kernel 1 -> kernel 2 is a real dependency: a down tile for expert e needs all of `h` for
e's pairs. Fusing them into **one** dispatch is exactly where cross-threadgroup
synchronization is needed (global barrier, or per-expert "ready" counters that down tiles
spin on). This two-dispatch version is the correctness reference and the baseline those
variants have to beat.

## Files

| File | What it does | Needs a Mac GPU? |
|---|---|---|
| `fused.py` | the kernels, `distinct_switch_glu()`, `install()` / `uninstall()` | yes to run |
| `emulate.py`, `test_logic*.py` | NumPy models of v0's, v1's and v2's indexing, checked against MLX's `gather_qmm` | no |
| `test_fused.py` | Metal kernel vs MLX float32 (strict) and vs stock bf16, synthetic weights at real Granite/Qwen sizes | yes |
| `check_trace.py` | Metal kernel on a recorded trace (real weights, inputs, routing) | yes |
| `bench_layer.py` | one layer, stock vs fused, same/random/distinct routing at 1-8 rows | yes |
| `diag_verify.py` | one real verify pass split into host graph-build time and GPU time: stock vs patch-only vs fused | yes |
| `single_dispatch.py` | v8 / v9: the MoE block in one dispatch with in-kernel synchronization | yes to run |
| `test_sync_logic.py` | scheduler simulation: v8 never deadlocks, v9 deadlocks iff NP > resident | no |
| `sweep_persist.py` | v9 residency limit and best persistent count on your GPU | yes |
| `compare_bench.py` | side-by-side of two `bench_verify.py` outputs (stock vs `--fused`) | no |

`bench_verify.py` and `spec_decode.py` now take `--fused`.

## How to test (from the project folder, venv active)

Run these in order and stop at the first failure.

1. **Logic check (CPU).** `python fused_moe/test_logic.py` -> `45/45`;
   `python fused_moe/test_logic_v1.py` -> `27/27`; `python fused_moe/test_logic_v2.py` -> `27/27`.
2. **Kernels compile and are correct.** `python fused_moe/test_fused.py` -> every row `ok` for
   v0 through v7, strict rel err around 1e-6, vs-mlx under ~2%, cosine >= 0.9999. A Metal compile
   error shows up here first; paste it to fix.
3. **Real traces.** `python fused_moe/check_trace.py runs/granite/trace` and
   `python fused_moe/check_trace.py runs/qwen/trace` -> `N/N rounds pass strict`.
4. **Per-layer speed, cache-cold (the realistic one).**
   `python fused_moe/bench_layer.py --target mlx-community/Qwen3-30B-A3B-4bit --cold --out runs/qwen_fused/layer_cold.json`
   and the same with `--target models/granite-3b-a800m-4bit`. Without `--cold`, one layer's
   weights stay partly cached across back-to-back calls and every kernel looks faster than it
   is in a real pass. The key check: v6's `same` at 8 rows should cost close to `same` at 1 row.
   The last lines print host (CPU) dispatch time per call; a variant whose GPU time is near
   that number is CPU-bound, not GPU-bound.
5. **Full verify cost table.**
   `python bench_verify.py --target mlx-community/Qwen3-30B-A3B-4bit --fused --out runs/qwen_fused`
   then `python fused_moe/compare_bench.py runs/qwen/bench.json runs/qwen_fused/bench.json`.
   The last line printed by bench_verify shows how many calls used the kernel vs fell back.
6. **End to end.** `python spec_decode.py --target ... --draft ... --fused --baseline --out runs/qwen_fused_spec`
   (`--fused` applies to the draft model too if it is MoE).

The milestone target is 8-row MoE time on Qwen of about 20 ms (stock: 35.8 ms).
