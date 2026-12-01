# Tier 1 - Implementation and Verification Summary

**Team:** Lost-Lake-League (Arian Shamaei, Sam Choi, Leilani Guzman)
**Category:** FP32 | **Tier:** 1 (batched GEMM path) | **Batch:** 64
**Machine:** Amazon WorkSpace, Tesla T4 (sm_75) | **Pack:** `C:\resnet18\resnet18_pack`
**Submission package:** `Lost-Lake-League_T1_20261201T064340Z.zip` (15 files, 0.16 MB), built with `tools\submit.py --category fp32 --batch 64 --tier 1`
**Branch:** `tier1`

---

## 1. Result at a glance

| Tier | Set | Batch | images/s | vs. T0 | % of FP32 roofline (2,231 img/s) | Gate |
|---|---|---|---|---|---|---|
| T0 (starter, spec measurement on the course T4) | val | - | 18.5 | 1.0x | 0.8% | PASS |
| **T1 (this work)** | **val** | **64** | **195.2** | **~10.6x** | **~8.7%** | **PASS** |

Full val set (3,925 images): top-1 error 19.03% and top-5 error 4.03%, both identical to the PyTorch reference. Top-1 agreement with the reference logits is 100%. Max logit error is 4.6e-05.

195.2 img/s x 3.63 GFLOP/img is about 0.71 TFLOPS end to end, against the T4's 8.1 TFLOPS FP32 peak.

---

## 2. What we implemented

All T1 work is in two files. Nothing else in the starter was changed.

### 2.1 `starter/src/kernels/conv_im2col.cu`

The starter already provided the explicit im2col lowering: `im2col_kernel` writes the matrix `A[M][Kdim]` with `M = B*OH*OW` and `Kdim = k*k*Cin`, and a GEMM then computes `out[m][n] = sum_k A[m][k] * W[n][k]`. We kept `im2col_kernel` unchanged and replaced the one-thread-per-element GEMM with `gemm_tiled_epilogue_kernel`, a shared-memory tiled GEMM:

| Design point | Choice | Why |
|---|---|---|
| Tile / block | 32x32 output tile, 32x32 threads (1,024), one output per thread, K stepped by 32 | Simplest correct SMEM tiling for T1 |
| Coalescing | `A` rows and `W` rows are both K-contiguous, so each thread loads `A[row*Kdim + k0+tx]` and `W[wrow*Kdim + k0+tx]` | Adjacent lanes read adjacent addresses |
| Bank conflicts | Weight tile padded to `Ws[32][33]` | The inner loop reads `Ws[tx][kk]` (stride across lanes), a 32-way conflict at width 32 and conflict-free at 33. `As[ty][kk]` is a same-address broadcast |
| Edge handling | Every global load is bounds-checked and zero-filled (`row < M`, `wrow < N`, `k < Kdim`) | The stem has K = 147; downsample convs have K = 64/128/256; the debug batch gives M = 8*49 = 392 |
| Grid layout | `grid.x` = M tiles, `grid.y` = N tiles | `grid.y` is capped at 65,535, and M/32 exceeds that at large batch |
| Epilogue | `acc + bias[n]`, then `+ skip[m][n]` if `AddRelu`, then ReLU, all in fp32 registers before the store | Same semantics as the starter; no extra passes |
| Types | Templated on `T`, arithmetic in fp32 (`to_f32` / `from_f32<T>`) | Same pattern as the starter |
| Resources | 48 registers/thread, 8,320 B shared memory per block (4,096 B `As` + 4,224 B `Ws`) | Measured / computed from the code |

The old `gemm_naive_epilogue_kernel` remains in the file as a reference and is never instantiated.

### 2.2 `starter/src/main.cu`

Default conv mode changed from `direct` to `im2col`:

```cpp
std::string pack, set = "dev", out = "out", precision = "fp32", conv = "im2col";
```

The grader passes only `--pack --set --out --batch --precision --iters --warmup` plus declared engine arguments. With the old default it would have run the Tier 0 direct kernel and labelled it Tier 1. `--conv direct` is still selectable for A/B comparison.

### 2.3 Memory

The executor sizes the im2col scratch buffer as the largest `A` over all convs: about 472 MB in fp32 at batch 64 (stem: 64 x 12,544 x 147 x 4 B; each stage-1 conv: 64 x 3,136 x 576 x 4 B, about 462 MB). This fits comfortably in the T4's 16 GB.

---

## 3. Verification

All commands were run from the repo root in the x64 Native Tools Command Prompt with `PACK=C:\resnet18\resnet18_pack`.

### 3.1 Per-layer check (debug set, 8 images)

```
python tools\check.py --pack %PACK% --out out\debug --set debug --layers --engine starter\build\Release\engine.exe --conv im2col
```

Tolerance: max|err| / max|ref| <= 1e-3. All 25 tensors pass. The worst relative error is 1.87e-06, about 500x inside the gate.

| tensor | rel err | tensor | rel err | tensor | rel err |
|---|---|---|---|---|---|
| input | 1.81e-07 | l2b0_ds | 7.29e-07 | l3b1_out | 1.83e-06 |
| stem | 2.80e-07 | l2b0_out | 8.17e-07 | l4b0_h | 1.41e-06 |
| pool0 | 2.80e-07 | l2b1_h | 9.68e-07 | l4b0_ds | 1.54e-06 |
| l1b0_h | 4.71e-07 | l2b1_out | 8.48e-07 | l4b0_out | 1.26e-06 |
| l1b0_out | 4.71e-07 | l3b0_h | 8.56e-07 | l4b1_h | 1.43e-06 |
| l1b1_h | 6.41e-07 | l3b0_ds | 1.07e-06 | l4b1_out | 1.23e-06 |
| l1b1_out | 1.22e-06 | l3b0_out | 1.07e-06 | feat | 5.74e-07 |
| l2b0_h | 1.37e-06 | l3b1_h | 1.87e-06 | logits | 7.54e-07 |
| top5 | exact rows 1.000, top-1 match 1.000 | | | | |

The edge-case layers pass: `stem` (K = 147) and `l2b0_ds` / `l3b0_ds` / `l4b0_ds` (K = 64 / 128 / 256) exercise the zero-fill bounds handling.

### 3.2 End-to-end gate, dev set (500 images), batch sweep

```
python tools\check.py --pack %PACK% --out out\dev_t1[_batchNN] --set dev --engine starter\build\Release\engine.exe --batch {32|64|128} --iters 3 --warmup 1 --conv im2col
```

| Batch | median ms | images/s | top-1 agree | top-1 err | top-5 err | max logit err | Result |
|---|---|---|---|---|---|---|---|
| 32 | 2514.45 | 198.9 | 100.00% | 19.20% (ref 19.20%) | 3.20% (ref 3.20%) | 3.05e-05 | PASS |
| 64 | 2499.36 | 200.1 | 100.00% | 19.20% (ref 19.20%) | 3.20% (ref 3.20%) | 3.05e-05 | PASS |
| 128 | 2492.95 | 200.6 | 100.00% | 19.20% (ref 19.20%) | 3.20% (ref 3.20%) | 3.05e-05 | PASS |

Throughput is flat (<1% spread) across batch 32-128. The GPU is already saturated at batch 32, so the limit is per-kernel efficiency rather than occupancy from small M (stage 4 has M = 49 rows per image). We used batch 64: it sits in the flat region and keeps the scratch buffer at about 470 MB.

### 3.3 End-to-end gate, full val set (3,925 images), the scored configuration

```
python tools\check.py --pack %PACK% --out out\val_t1 --set val --engine starter\build\Release\engine.exe --batch 64 --iters 5 --warmup 1 --conv im2col
```

| Metric | Measured | Gate | Result |
|---|---|---|---|
| Throughput (median of 5) | **195.2 images/s** (20,111.46 ms per pass) | - | - |
| Top-1 agreement with reference logits | 100.00% | >= 99.5% | PASS |
| Logit error vs. reference | max 4.578e-05, mean 1.724e-06, all finite | finite | PASS |
| Top-1 error vs. labels | 19.03% (reference 19.03%) | within 0.5 pp | PASS |
| Top-5 error vs. labels | 4.03% (reference 4.03%) | within 0.5 pp | PASS |
| `top5.bin` consistent with own logits | 100.00% of rows | 100% | PASS |

### 3.4 Confirming the run used the Tier 1 path

- The engine summary line prints `conv=im2col`, and `timing.json` records `"conv_mode": "im2col"`.
- The default in `main.cu` is `im2col`, so the grader (which passes no `--conv`) runs the same path we tested.
- Forbidden-identifier scan: the only match in the source tree is the starter's existing `torch_name` field in `manifest.cpp` / `manifest.h`, which was already present in the T0 submission. `conv_im2col.cu` contains none of the listed identifiers.

---

## 4. Nsight Compute profile of the T1 GEMM kernel

**Setup.** Profiled on the T4 with the debug set at batch 8, `--conv im2col`, filtering to `gemm_tiled_epilogue_kernel` and capturing the first 4 launches. Metrics were exported from the saved report with `ncu --import ... --page raw --csv`. The raw export is in [`gemm_metrics.csv`](gemm_metrics.csv).

The grid sizes identify the layers: grid.x = M/32, so 3,136 tiles is M = 8 x 12,544 (the stem conv) and 784 tiles is M = 8 x 3,136 (a stage-1 3x3 conv). N = 64 gives 2 tiles in grid.y for all four.

| Launch | Layer | Grid | Duration (ms) | Bank conflicts | Regs/thread | SM throughput (% peak) | Warps active (% peak) | Achieved GFLOP/s |
|---|---|---|---|---|---|---|---|---|
| 0 | conv1 (stem, K=147) | (3136, 2) | 2.108 | **0** | 48 | 69.0 | 99.6 | 896 |
| 1 | l1b0_conv1 (K=576) | (784, 2) | 1.857 | **0** | 48 | 69.6 | 100.0 | 996 |
| 2 | l1b0_conv2 (K=576) | (784, 2) | 1.885 | **0** | 48 | 69.1 | 99.9 | 981 |
| 3 | l1b1_conv1 (K=576) | (784, 2) | 1.855 | **0** | 48 | 69.6 | 100.1 | 997 |

Block size is (32, 32, 1) for every launch. "Achieved GFLOP/s" is derived: 2 x M x N x K divided by the kernel duration. Warps active above 100% (100.06) is measurement rounding, not a real excess. Durations are from Nsight Compute's profiling run, so they will not match the end-to-end timings exactly.

### What the profile shows

- **No shared-memory bank conflicts.** `l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum` is 0 on all four launches, so the `Ws[32][33]` padding does its job. This is the T1 "bank-conflict-free tiles" requirement.
- **Full occupancy.** Warps active is about 100% on every launch. At 48 registers x 1,024 threads = 49,152 registers per block, one block fills a Turing SM (65,536 registers, 32 resident warps), so occupancy is not the limiter.
- **The SM is busy but not doing mostly math.** SM throughput sits at about 69% of peak, yet the achieved rate is about 0.9-1.0 TFLOP/s, roughly 11-12% of the 8.1 TFLOPS FP32 peak. The kernel keeps the SM occupied while spending most of its issue slots on something other than FMAs. This fits the design: with one output per thread, every FMA needs two shared-memory loads (`As[ty][kk]` and `Ws[tx][kk]`), so shared-memory load traffic and the per-tile `__syncthreads()` dominate over arithmetic.
- **Consistent across layers.** The three stage-1 3x3 launches are within 2% of each other in time, SM throughput and GFLOP/s, as expected for identical shapes. The stem is slightly slower per FLOP, which is consistent with its irregular K = 147: it needs 5 K-tiles of 32, and the last one is only 19/32 filled, so about 8% of the loaded K work is zero padding.

---

## 5. Analysis

**Why about 10x faster than T0.** The naive GEMM had every thread re-read its full `A` row and `W` row from global memory with no reuse. The tiled kernel loads each 32x32 tile once into shared memory and reuses it 32 times, cutting the GEMM's global-memory traffic by about 32x.

**Why still about 9% of the FP32 ceiling.** Two limits are visible in the design and the profile:

1. **Shared-memory-bound inner loop.** One output per thread means two shared loads per FMA. The GEMM kernel alone reaches about 1.0 TFLOP/s (section 4), well below the 8.1 TFLOPS peak.
2. **Explicit im2col buffer.** The 0.71 TFLOPS end-to-end figure is lower than the GEMM-only rate because every conv first runs `im2col_kernel`, which writes and reads back a matrix of hundreds of MB (about 462 MB per stage-1 conv at batch 64), using a `long long` divide/modulo chain per element.

---

## 6. Deliverables recorded for Tier 1

| Item | Result |
|---|---|
| Per-layer check (debug set) | PASS, 25/25 tensors, worst rel. err 1.87e-06 |
| Dev-set gate, batch 32 / 64 / 128 | PASS at all three (198.9 / 200.1 / 200.6 img/s) |
| Val-set gate, batch 64 | PASS, 195.2 img/s, errors identical to the reference |
| Nsight Compute profile of the GEMM kernel | 0 bank conflicts, 48 regs/thread, ~100% occupancy, ~69% SM throughput, ~1.0 TFLOP/s |
| Submission package | `Lost-Lake-League_T1_20261201T064340Z.zip`, fp32, batch 64, tier 1 |