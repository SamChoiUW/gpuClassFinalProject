# Tier 3 - Implementation and Verification Summary

**Team:** Lost-Lake-League (Arian Shamaei, Sam Choi, Leilani Guzman)
**Category:** FP32 | **Tier:** 3 (register-tiled implicit GEMM) | **Batch:** 64
**Machine:** Amazon WorkSpace, Tesla T4 (sm_75, 40 SMs) | **Pack:** `C:\resnet18\resnet18_pack`
**Branch:** `tier3` (commit `c49e72b`) | **Kernel:** `starter/src/kernels/conv_igemm_t3.cu`, selected with `--conv igemm_t3` (the default in `main.cu`)

---

## 1. Result at a glance

| Tier | Set | Batch | images/s | vs. T0 | vs. T2 (same session) | % of FP32 roofline (2,231 img/s) | Gate |
|---|---|---|---|---|---|---|---|
| T0 (starter, spec measurement) | val | - | 18.5 | 1.0x | - | 0.8% | PASS |
| T1 (tiled GEMM on im2col) | val | 64 | 195.2 | 10.6x | - | 8.7% | PASS |
| T2 (implicit GEMM), re-measured | val | 64 | 207.2 | 11.2x | 1.0x | 9.3% | PASS |
| **T3 (this work)** | **val** | **64** | **632.6** | **34.2x** | **3.05x** | **28.4%** | **PASS** |

Full val set (3,925 images), T3: median pass 6,204.77 ms, top-1 error 19.03% and top-5 error 4.03% (both identical to the PyTorch reference), 100% top-1 agreement with the reference logits, max logit error 4.578e-05, mean 1.724e-06. T2 in the same session: 18,938.96 ms (207.2 img/s) with identical error figures.

632.6 img/s x 3.63 GFLOP/img is about 2.30 TFLOPS end to end, 28.4% of the 8.1 TFLOPS FP32 peak.

---

## 2. What the T3 kernel does

Same implicit GEMM as T2 (`out[m][n] = sum_k A[m][k] * W[n][k]`, with A gathered straight from the NHWC input), but each thread now owns a patch of outputs and keeps the running sums in registers.

| Design point | Choice |
|---|---|
| Block tile / thread patch | 64x64 outputs per block, 4x4 patch per thread, 16x16 = 256 threads (`__launch_bounds__(256)`) |
| K step | BK = 16 values of k per step |
| Shared memory | `As[64][20]` + `Ws[16][68]` floats = 9,472 B per block (measured 9.47 KB). Padding of 4 on both tiles; inner-loop reads are float4 |
| Loads from global memory | Vector path: one 128-bit load per thread for 4 consecutive k, used when `C % 4 == 0` and both pointers are 16-byte aligned. Scalar path otherwise (the stem, C = 3, and any misaligned pointer) |
| Pipelining | The next K step is fetched into registers while the current tile is multiplied from shared memory (software prefetch; the T4 has no `cp.async`) |
| Index math | The `(b, oy, ox)` of each A row is computed once before the K loop, not per step |
| Epilogue | Bias, optional residual add, optional ReLU in fp32 registers, then the store (unchanged semantics) |
| Alternative shapes | `--t3cfg 0` = 64x64 / 4x4 (default for every layer), `1` = 128x64 / 8x4, `2` = 128x128 / 8x8, each with 256 threads |

Shared-memory loads per product fall from 2 (T1, T2) to (TM+TN)/(TM*TN) = 0.5 for the 4x4 patch.

---

## 3. Verification

### 3.1 Per-layer check (debug set, 8 images)

```
python tools\check.py --pack %PACK% --out out\debug_t3 --set debug --layers --engine starter\build\Release\engine.exe --conv igemm_t3
```

Tolerance: max|err| / max|ref| <= 1e-3. **All 25 tensors PASS**; the worst relative error is 1.87e-06 (`l3b1_h`), about 500x inside the gate. The two layers that exercise the scalar path and the K padding (`stem`, C = 3, K = 147) and the 1x1 downsamples (`l2b0_ds`, `l3b0_ds`, `l4b0_ds`) pass at 2.80e-07, 7.29e-07, 1.07e-06 and 1.54e-06. `logits` 7.54e-07, `top5` exact (rows 1.000, top-1 match 1.000). End to end on the debug set: 100% top-1 agreement, max logit error 1.144e-05, top-1 and top-5 error 12.50% (reference 12.50%), `top5.bin` consistent.

### 3.2 End-to-end gate, full val set (the scored configuration)

```
python tools\check.py --pack %PACK% --out out\val_t3 --set val --engine starter\build\Release\engine.exe --batch 64 --iters 5 --warmup 1 --conv igemm_t3
```

| Metric | T3 | T2 (same session) | Gate | Result |
|---|---|---|---|---|
| Throughput (median of 5) | **632.6 img/s** (6,204.77 ms) | 207.2 img/s (18,938.96 ms) | - | - |
| Top-1 agreement with reference logits | 100.00% | 100.00% | >= 99.5% | PASS |
| Logit error vs. reference | max 4.578e-05, mean 1.724e-06, finite | same | finite | PASS |
| Top-1 error vs. labels | 19.03% (ref 19.03%) | 19.03% | within 0.5 pp | PASS |
| Top-5 error vs. labels | 4.03% (ref 4.03%) | 4.03% | within 0.5 pp | PASS |
| `top5.bin` consistent with own logits | 100.00% of rows | 100.00% | 100% | PASS |

### 3.3 Kernel test harness (`starter/tests/test_igemm.cu`, T2 and T3 side by side)

Exact mode: integer inputs in {-2..2}, zero tolerance, every ResNet-18 conv shape at its real size plus three tail shapes (fc-like 1x1 512 to 1000, 3x3 on 9x9, 7x7 on 23x23). Every shape is run for both kernels, once with aligned pointers and once with pointers shifted by one float (which forces the T3 scalar fallback). The output buffer is pre-filled with a NaN pattern, so an unwritten element also fails.

| Check | Result |
|---|---|
| Exact mode, T2 and T3, aligned and shifted pointers | **72 runs, 0 failed** |
| Vectorised T3 path exercised | yes: every shape with `C % 4 == 0` and aligned pointers (all 3x3 and 1x1 shapes from stage 1 on) |
| Scalar T3 path exercised | yes: the stem and the 7x7 tail (C = 3), and every shape with the shifted pointers |
| `compute-sanitizer --tool memcheck` over the same 72 runs | **ERROR SUMMARY: 0 errors** |
| `compute-sanitizer --tool synccheck` over the same 72 runs | **ERROR SUMMARY: 0 errors** |

`racecheck` did not finish on the full shape list, so no data-race result is recorded.

### 3.4 Per-shape kernel timing, T2 vs. T3 (`test_igemm --time --batch 64 --iters 20`)

Random fp32 data, every conv shape class at batch 64, CUDA events around 20 launches of one shape after 3 warm-up launches. ms per launch, GFLOP/s = 2 x M x N x K / time.

| Shape | M | N | K | T2 ms | T2 GFLOP/s | T3 ms | T3 GFLOP/s | T2 / T3 |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| stem 7x7 s2 3->64 | 802,816 | 64 | 147 | 41.760 | 362 | 11.014 | 1,372 | 3.8x |
| l1 3x3 s1 64 relu | 200,704 | 64 | 576 | 36.135 | 410 | 9.076 | 1,630 | 4.0x |
| l1 3x3 s1 64 add_relu | 200,704 | 64 | 576 | 38.096 | 388 | 9.037 | 1,637 | 4.2x |
| l2.0 3x3 s2 64->128 | 50,176 | 128 | 576 | 20.002 | 370 | 5.067 | 1,460 | 3.9x |
| l2 ds 1x1 s2 64->128 | 50,176 | 128 | 64 | 2.380 | 345 | 0.355 | 2,315 | 6.7x |
| l2 3x3 s1 128 relu | 50,176 | 128 | 1,152 | 37.681 | 393 | 9.786 | 1,512 | 3.9x |
| l2 3x3 s1 128 add_relu | 50,176 | 128 | 1,152 | 35.972 | 411 | 8.981 | 1,648 | 4.0x |
| l3.0 3x3 s2 128->256 | 12,544 | 256 | 1,152 | 18.631 | 397 | 4.603 | 1,607 | 4.0x |
| l3 ds 1x1 s2 128->256 | 12,544 | 256 | 128 | 2.300 | 357 | 0.300 | 2,740 | 7.7x |
| l3 3x3 s1 256 relu | 12,544 | 256 | 2,304 | 35.946 | 412 | 10.020 | 1,477 | 3.6x |
| l3 3x3 s1 256 add_relu | 12,544 | 256 | 2,304 | 37.265 | 397 | 9.147 | 1,618 | 4.1x |
| l4.0 3x3 s2 256->512 | 3,136 | 512 | 2,304 | 20.506 | 361 | 5.431 | 1,362 | 3.8x |
| l4 ds 1x1 s2 256->512 | 3,136 | 512 | 256 | 2.188 | 376 | 0.245 | 3,356 | 8.9x |
| l4 3x3 s1 512 relu | 3,136 | 512 | 4,608 | 37.239 | 397 | 9.878 | 1,498 | 3.8x |
| l4 3x3 s1 512 add_relu | 3,136 | 512 | 4,608 | 36.249 | 408 | 10.390 | 1,424 | 3.5x |
| **All 20 convolutions (with multiplicity)** | | | | **586.068** | | **149.962** | | **3.9x** |

T3 is 3.5x to 4.2x faster than T2 on every 3x3 shape and the stem, and 6.7x to 8.9x faster on the three 1x1 downsamples. The isolated-kernel ratio (3.9x) is larger than the end-to-end ratio (3.05x), which is consistent with the unchanged non-convolution kernels being part of the end-to-end time.

Three timing views of the 20 convolutions at batch 64 differ in absolute value: 149.96 ms in this harness (random data, 20 back-to-back launches of one shape), 63.08 ms summed from the Nsight Compute launches in 4.1 (each kernel profiled in isolation), and about 101 ms per batch for the whole network end to end (6,204.77 ms / 61.3 batches, including the non-convolution kernels). They were taken under different conditions and are not reconciled here; the ratios between T2 and T3 are the comparable quantity.

### 3.5 Tile-shape and batch sweep on the T4 (dev set, 500 images)

All runs: 1 warm-up + 3 timed passes, `--conv igemm_t3`.

| Tile shape (`--t3cfg`), batch 64 | median ms | images/s | vs. shape 0 |
|---|---|---|---|
| 0: 64x64 block, 4x4 patch (default) | 779.93 | 641.1 | 1.00x |
| 1: 128x64 block, 8x4 patch | 609.51 | **820.3** | **1.28x** |
| 2: 128x128 block, 8x8 patch | 655.79 | 762.4 | 1.19x |

| Batch (shape 0) | median ms | images/s |
|---|---|---|
| 32 | 769.24 | 650.0 |
| 64 | 788.83 | 633.8 |
| 128 | 789.58 | 633.2 |

Batch size is flat (2.6% spread, comparable to the 1.1% run-to-run difference between the two batch-64 shape-0 runs). Tile shape is not: on the T4 the 128x64 shape is 28% faster than the default and the 128x128 shape 19% faster. The code comment records that the default was chosen from a sweep on a different GPU (an RTX 4070 SUPER); the T4 sweep above does not agree with it. All T3 end-to-end numbers in sections 1 and 3.2 use shape 0.

---

## 4. Nsight Compute profile of the T3 kernel

Profiled on the T4 with the dev set at batch 64, shape 0, first 20 `conv_igemm_t3_kernel` launches (one per convolution, in network order). Raw export: [`ncu_t3_all_metrics.csv`](ncu_t3_all_metrics.csv). Full reports for three launches: `ncu_t3_stem_details.txt`, `ncu_t3_l1_details.txt`, `ncu_t3_l4_details.txt`. GFLOP/s is derived (2 x M x N x K / duration).

### 4.1 All 20 convolutions

| Layer | Duration (ms) | GFLOP/s | SM (% peak) | DRAM (% peak) | Warps active (%) | Regs/thread | Shared-store bank conflicts (M) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| conv1 (stem) | 4.418 | 3,419 | 57.2 | 33.9 | 74.4 | 80 | 8.03 |
| l1b0_conv1 | 3.940 | 3,756 | 49.5 | 16.3 | 98.6 | 64 | 7.79 |
| l1b0_conv2 | 4.009 | 3,691 | 48.7 | 23.9 | 98.4 | 64 | 7.99 |
| l1b1_conv1 | 3.940 | 3,756 | 49.5 | 16.3 | 98.6 | 64 | 7.80 |
| l1b1_conv2 | 4.005 | 3,695 | 48.7 | 23.8 | 98.4 | 64 | 8.00 |
| l2b0_conv1 | 2.021 | 3,661 | 48.5 | 63.1 | 97.3 | 64 | 3.89 |
| l2b0_ds | 0.354 | 2,320 | 31.8 | 84.3 | 97.1 | 64 | 0.50 |
| l2b0_conv2 | 3.970 | 3,727 | 48.8 | 40.9 | 97.3 | 64 | 7.74 |
| l2b1_conv1 | 3.947 | 3,749 | 49.4 | 35.8 | 97.3 | 64 | 7.66 |
| l2b1_conv2 | 3.986 | 3,712 | 48.8 | 40.5 | 97.3 | 64 | 7.74 |
| l3b0_conv1 | 2.061 | 3,589 | 47.3 | 72.2 | 94.8 | 64 | 3.79 |
| l3b0_ds | 0.300 | 2,741 | 37.1 | 79.5 | 95.4 | 64 | 0.47 |
| l3b0_conv2 | 3.995 | 3,704 | 48.7 | 67.6 | 94.7 | 64 | 7.60 |
| l3b1_conv1 | 3.977 | 3,721 | 49.0 | 66.3 | 94.8 | 64 | 7.54 |
| l3b1_conv2 | 3.990 | 3,708 | 48.6 | 67.6 | 94.7 | 64 | 7.59 |
| l4b0_conv1 | 2.023 | 3,657 | 47.8 | 60.2 | 89.5 | 64 | 3.74 |
| l4b0_ds | 0.239 | 3,436 | 45.7 | 42.7 | 89.7 | 64 | 0.44 |
| l4b0_conv2 | 3.973 | 3,724 | 48.8 | 41.7 | 89.6 | 64 | 7.49 |
| l4b1_conv1 | 3.964 | 3,733 | 49.0 | 40.8 | 89.6 | 64 | 7.48 |
| l4b1_conv2 | 3.972 | 3,725 | 48.8 | 41.8 | 89.6 | 64 | 7.50 |
| **Sum / overall** | **63.08** | **3,680** | | | | | |

The 20 kernels add up to 63.08 ms per 64-image batch and 232.1 GFLOP, which is 3,680 GFLOP/s, about 45% of the 8.1 TFLOPS peak when each kernel runs on its own. The end-to-end val pass costs about 101 ms per 64-image batch (6,204.77 ms for 3,925 images), so the isolated kernel times do not add up to the end-to-end time (see the note after the table in 3.4).

### 4.2 Three launches in detail

| | conv1 (stem) | l1b0_conv1 | l4b1_conv1 |
| :---- | :---- | :---- | :---- |
| Kernel instance | 64x64 / 4x4, scalar loads | 64x64 / 4x4, vector loads | 64x64 / 4x4, vector loads |
| Grid x block | (12,544, 1) x (16, 16) | (3,136, 1) x (16, 16) | (49, 8) x (16, 16) |
| Duration (ms) | 4.49 | 4.00 | 4.03 |
| Registers per thread | 80 | 64 | 64 |
| Static shared memory per block | 9.47 KB | 9.47 KB | 9.47 KB |
| Theoretical / achieved occupancy | 75% / 74.45% | 100% / 98.56% | 100% / 89.60% |
| SM throughput | 57.22% | 49.47% | 48.92% |
| DRAM throughput | 33.15% | 16.35% | 40.95% |
| L1/TEX throughput | 98.36% | 98.86% | 95.56% |
| Issue slots busy | 48.17% | 38.05% | 37.25% |
| Local-memory (spill) requests | 0 | 928,256 | 906,304 |
| Shared-store bank conflicts | 2.0-way, 8,028,160 (50.0% of store wavefronts) | 3.3-way, 7,550,362 (51.1%) | 3.3-way, 7,450,159 (50.8%) |
| Global stores: bytes used per 32-byte sector | 8.0 | 8.0 | 8.0 |
| Warp cycles per issued instruction | 12.34 | 20.63 | 18.71 |

Durations here come from the full-set profiling runs and differ by 1 to 2% from the lighter metric run in 4.1.

### 4.3 Guidance reported by Nsight Compute

Estimated speedups as reported (stem / l1b0_conv1 / l4b1_conv1). They overlap and are not additive.

| Item | Estimated speedup | Detail |
| :---- | :---- | :---- |
| Uncoalesced global stores | 73.77% / 74.15% / 71.67% | Only 8.0 of 32 bytes per sector used: each thread writes its 4 channels as separate scalar stores, and neighbouring threads are 4 channels apart |
| Shared-store bank conflicts | 49.18% / 50.52% / 48.50% | 2.0-way (stem) and 3.3-way (vector path) conflicts on the shared tile stores; about half of all store wavefronts are conflict replays |
| Register spills to local memory | none / 21.21% / 21.21% | Vector-path kernels use 64 registers and spill; 9.49% of L1TEX sectors in l1b0_conv1 are local memory |
| Uncoalesced global loads | 39.66% / 2.03% / 0.27% | Stem (scalar path, C = 3): 19.1 of 32 bytes used. Vector path: 31.3 of 32 |
| MIO (shared-memory instruction queue) stalls | not reported / 39.30% / 37.07% | 8.1 of 20.6 cycles between issues (l1b0_conv1), 6.9 of 18.7 (l4b1_conv1) |
| Scheduler: too few eligible warps | 42.78% / 50.53% / 51.08% (local) | 1.12 / 0.95 / 0.91 eligible warps per scheduler |
| Occupancy | 25% / none / 10.40% | Stem: theoretical occupancy 75%, limited by registers and shared memory. l4b1_conv1: achieved 89.6% vs 100% |
| Partial last wave | none / none / 33.33% | Stage 4 launches 392 blocks: 2 full waves plus a partial wave of 73 blocks |
| Excessive global sectors | 40.76% / 13.50% / - | Stem: 46% of sectors excessive; l1b0_conv1: 15% |

### 4.4 Reading

- **Throughput is limited by shared-memory traffic and spills, not DRAM or occupancy.** On the 3x3 convolutions L1/TEX throughput is 96 to 99%, the leading stall is the shared-memory instruction queue (about 39% of the cycles between issues), SM throughput is about 49%, and issue slots are busy about 38% of the time. Occupancy is 95 to 99% on stages 1 to 3.
- **The vector path spills registers.** Both vector-path launches show about 0.9 million local-memory requests at 64 registers per thread. The stem kernel, at 80 registers, has none.
- **Bank conflicts are no longer zero.** T1's tiled kernel had none; the T3 kernel has about 7.5 to 8.0 million conflicts per launch, all in shared-memory stores.
- **The stem is slower per FLOP than the stage-1 convolutions** (3,419 GFLOP/s against about 3,750): scalar loads with C = 3, 75% occupancy, and 46% of global-load sectors excessive.
- **The 1x1 downsample convolutions run slower than the 3x3 ones** (2,320 to 3,436 GFLOP/s) and their DRAM utilization is high (43 to 84%), consistent with their short K loops.

---

## 5. Deliverables recorded for Tier 3

| Item | Result |
|---|---|
| Per-layer check (debug set) | PASS, 25/25 tensors, worst relative error 1.87e-06 |
| Val-set gate, batch 64, shape 0 | PASS, 632.6 img/s (T2 in the same session: 207.2 img/s) |
| Exact-mode kernel tests (T2 and T3, aligned and shifted pointers) | 72 runs, 0 failed |
| `compute-sanitizer` memcheck, synccheck | 0 errors each |
| Per-shape kernel timing, batch 64 | all 20 convolutions: T2 586.07 ms, T3 149.96 ms (3.9x) |
| Tile-shape sweep, dev set, batch 64 | shape 0: 641.1, shape 1: 820.3, shape 2: 762.4 img/s |
| Batch sweep, shape 0 | 650.0 / 633.8 / 633.2 img/s at batch 32 / 64 / 128 |
| Nsight Compute | 20 convolution launches (metrics CSV) and 3 full reports |
