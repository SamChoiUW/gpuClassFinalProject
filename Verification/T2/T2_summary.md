# Tier 2 - Implementation and Verification Summary

**Team:** Lost-Lake-League (Arian Shamaei, Sam Choi, Leilani Guzman)
**Category:** FP32 | **Tier:** 2 (implicit GEMM) | **Batch:** 64 | **Submitted:** 2 Dec
**Machine:** Tesla T4 (sm_75, 40 SMs) | **Pack:** `C:\resnet18\resnet18_pack`
**Branch:** `tier2` | **Kernel:** `starter/src/kernels/conv_igemm.cu` (`conv_igemm_kernel`, launched as `launch_conv_igemm_t2`), selected with `--conv igemm_t2` (the default in `main.cu` on this branch)

---

## 1. Result at a glance

| Tier | Set | Batch | images/s | vs. T0 | vs. T1 | % of FP32 roofline (2,231 img/s) | Gate |
|---|---|---|---|---|---|---|---|
| T0 (starter, spec measurement) | val | - | 18.5 | 1.0x | - | 0.8% | PASS |
| T1 (tiled GEMM on im2col) | val | 64 | 195.2 | 10.6x | 1.00x | 8.7% | PASS |
| **T2 (implicit GEMM), as submitted** | **val** | **64** | **209.3** | **11.3x** | **1.07x** | **9.4%** | **PASS** |

T2 as submitted: median pass 18,757.43 ms on the full val set (3,925 images), top-1 error 19.03% and top-5 error 4.03% (identical to the PyTorch reference), 100% top-1 agreement, max logit error 4.578e-05, mean 1.724e-06. A later run in a separate session gave 207.2 img/s (18,938.96 ms) with identical error figures.

T2 is 7.2% faster than T1 end to end. The gain comes from deleting the explicit im2col pass; the GEMM itself got slightly slower (section 4).

---

## 2. What the T2 kernel does

The T1 shared-memory tiled GEMM with the im2col matrix removed. When a thread loads its element of the A tile, `load_a()` turns the pair (output row, k) into an input address and reads the NHWC input directly:

```
row -> (b, oy, ox)                        computed once per thread, before the K loop
k   -> ci = k % C,  kw = (k / C) % KW,  kh = k / (C * KW)
iy = oy*stride - pad + kh,  ix = ox*stride - pad + kw
A   = (iy, ix inside the image) ? in[((b*H + iy)*W + ix)*C + ci] : 0
```

Padded positions and `k >= Kdim` return 0, so the stem (K = 147) and the 1x1 downsamples (K = 64 to 256) need no special case.

| Design point | Choice |
|---|---|
| Tile / block | 32x32 output tile per block, 32x32 = 1,024 threads, one output per thread, K stepped by 32 |
| Grid | `(ceil(M/32), ceil(N/32))`, M tiles on `grid.x` |
| Shared memory | `As[32][32]` + `Ws[32][33]` floats = 8,320 B per block; `Ws` padded to 33 columns (inner loop reads `Ws[tx][kk]`) |
| Registers | 48 per thread, no spills (Nsight Compute); one 1,024-thread block per SM uses 49,152 of 65,536 registers |
| A loads | Gathered per element from the input (`load_a`); coalescing follows the NHWC layout (adjacent `tx` are adjacent `k`, so adjacent `ci` when C >= 32) |
| W loads | `w[wrow*Kdim + k]`, coalesced along K, bounds-checked and zero-filled |
| Epilogue | Bias, optional residual add, optional ReLU in fp32 registers before the store (same as T1) |
| Memory | No scratch buffer: the executor allocates the im2col scratch only in `im2col` mode, which removes up to 472 MB of writes and reads per convolution at batch 64 |

---

## 3. Verification

### 3.1 Per-layer check (debug set, 8 images)

```
python tools\check.py --pack %PACK% --out out\debug --set debug --layers --engine starter\build\Release\engine.exe --conv igemm_t2
```

Tolerance: max|err| / max|ref| <= 1e-3. **All 24 tensors PASS plus `top5` exact** (rows 1.000, top-1 match 1.000). Worst relative error 1.87e-06 (`l3b1_h`), about 500x inside the gate. The stem and the three 1x1 downsamples pass at 2.80e-07 (`stem`), 7.29e-07, 1.07e-06 and 1.54e-06 (`l2b0_ds`, `l3b0_ds`, `l4b0_ds`). End to end on the debug set: 100% top-1 agreement, max logit error 1.144e-05, top-1 and top-5 error 12.50% (reference 12.50%). The same result was reproduced in a second session. Screenshot: `Verification/T2/end_to_end_dev_set.PNG` (the screenshot shows the debug-set run, despite its file name).

### 3.2 End-to-end gate, full val set (as submitted)

```
python tools\check.py --pack %PACK% --out out\val_t2 --set val --engine starter\build\Release\engine.exe --conv igemm_t2 --batch 64 --iters 3 --warmup 1
```

| Metric | T2 | Gate | Result |
|---|---|---|---|
| Throughput (median of 3) | **209.3 img/s** (18,757.43 ms) | - | - |
| Top-1 agreement with reference logits | 100.00% | >= 99.5% | PASS |
| Logit error vs. reference | max 4.578e-05, mean 1.724e-06, finite | finite | PASS |
| Top-1 error vs. labels | 19.03% (ref 19.03%) | within 0.5 pp | PASS |
| Top-5 error vs. labels | 4.03% (ref 4.03%) | within 0.5 pp | PASS |
| `top5.bin` consistent with own logits | 100.00% of rows | 100% | PASS |

Screenshot: `Verification/T2/end_to_end_Val_set.PNG`.

### 3.3 Re-measurement in a later session (same machine type, batch 64, 1 warm-up + timed passes)

| Set | Images | median ms | images/s | top-1 agree | top-1 / top-5 error | max logit error |
|---|---|---|---|---|---|---|
| dev | 500 | 2,386.02 | 209.6 | 100.00% | 19.20% / 3.20% (ref 19.20% / 3.20%) | 3.052e-05 |
| val | 3,925 | 18,938.96 | 207.2 | 100.00% | 19.03% / 4.03% (ref 19.03% / 4.03%) | 4.578e-05 |

Both PASS. The val figure is 1% below the submitted run, which is ordinary run-to-run variation. Logs: `Verification/T3/check_dev_t2.txt`, `check_val_t2.txt`, `check_debug_layers_t2.txt`.

### 3.4 Kernel-level tests

The T2 kernel is also covered by `starter/tests/test_igemm.cu`: exact mode (integer inputs in {-2..2}, zero tolerance) on every ResNet-18 conv shape plus three tail shapes (fc-like 1x1, 3x3 on 9x9, 7x7 on 23x23), with aligned and shifted pointers. T2 passed all of its runs (72 runs including T3, 0 failed), and `compute-sanitizer` memcheck and synccheck over the same runs reported 0 errors. `conv_igemm.cu` is identical on the `tier2` and `tier3` branches, so those results apply to the T2 kernel as submitted.

---

## 4. Nsight Compute profile of the T2 kernel

T4, dev set, batch 64, all 20 `conv_igemm_kernel` launches of one pass, in network order. Source: `ncu_t2_igemm.ncu-repz`, exported to `igemm_metrics.csv` (both at the repository root of the `tier2` branch) and to the full per-launch details in `ncu_t2_details.txt`. Achieved GFLOP/s = 2 x M x N x K / duration. Every row was checked against `igemm_metrics.csv`; warps-active values slightly above 100% (100.1 in launches 10 and 16) are measurement rounding, not a real excess.

| Launch | Layer | Grid | Duration (ms) | Bank conflicts | Regs per thread | SM throughput (% peak) | Warps active (% peak) | Achieved GFLOP/s |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| 0 | conv1 (stem, K = 147) | (25,088, 2) | 20.127 | 0 | 48 | 57.8 | 99.6 | 751 |
| 1 | l1b0_conv1 (K = 576) | (6,272, 2) | 17.284 | 0 | 48 | 59.8 | 99.9 | 856 |
| 2 | l1b0_conv2 | (6,272, 2) | 17.416 | 0 | 48 | 59.5 | 99.8 | 850 |
| 3 | l1b1_conv1 | (6,272, 2) | 17.208 | 0 | 48 | 59.8 | 99.9 | 860 |
| 4 | l1b1_conv2 | (6,272, 2) | 17.298 | 0 | 48 | 59.5 | 99.9 | 855 |
| 5 | l2b0_conv1 (3x3 s2) | (1,568, 4) | 8.970 | 0 | 48 | 57.4 | 99.8 | 825 |
| 6 | l2b0_ds (1x1 s2, K = 64) | (1,568, 4) | 1.236 | 0 | 48 | 49.1 | 99.3 | 665 |
| 7 | l2b0_conv2 | (1,568, 4) | 17.364 | 0 | 48 | 59.0 | 100.0 | 852 |
| 8 | l2b1_conv1 | (1,568, 4) | 17.289 | 0 | 48 | 59.2 | 100.0 | 856 |
| 9 | l2b1_conv2 | (1,568, 4) | 17.325 | 0 | 48 | 58.9 | 99.9 | 854 |
| 10 | l3b0_conv1 (3x3 s2) | (392, 8) | 8.950 | 0 | 48 | 57.4 | 100.1 | 827 |
| 11 | l3b0_ds (1x1 s2, K = 128) | (392, 8) | 1.146 | 0 | 48 | 52.3 | 99.5 | 718 |
| 12 | l3b0_conv2 | (392, 8) | 17.369 | 0 | 48 | 58.8 | 100.0 | 852 |
| 13 | l3b1_conv1 | (392, 8) | 17.463 | 0 | 48 | 58.8 | 100.0 | 847 |
| 14 | l3b1_conv2 | (392, 8) | 17.341 | 0 | 48 | 58.7 | 100.0 | 853 |
| 15 | l4b0_conv1 (3x3 s2) | (98, 16) | 9.091 | 0 | 48 | 56.6 | 100.0 | 814 |
| 16 | l4b0_ds (1x1 s2, K = 256) | (98, 16) | 1.078 | 0 | 48 | 54.9 | 100.1 | 763 |
| 17 | l4b0_conv2 | (98, 16) | 17.413 | 0 | 48 | 58.7 | 100.0 | 850 |
| 18 | l4b1_conv1 | (98, 16) | 17.393 | 0 | 48 | 58.6 | 100.0 | 851 |
| 19 | l4b1_conv2 | (98, 16) | 17.394 | 0 | 48 | 58.5 | 99.9 | 851 |
| **Total** | 20 convolutions | | **276.15** | | | | | **841** (232.1 GFLOP) |

### Reading

- **Same profile as T1 on the resource side.** No shared-memory bank conflicts, about 100% warps active, 48 registers per thread, one 1,024-thread block per SM.
- **Every full 3x3 convolution costs the same.** Each does 14.8 GFLOP and takes about 17.3 ms in every stage, so the 32x32 tile performs the same from the (6,272, 2) grid of stage 1 to the (98, 16) grid of stage 4. Throughput is about 850 GFLOP/s, 10.5% of the 8.1 TFLOPS peak.
- **The GEMM itself got slower than T1's.** T1's GEMM kernel alone reached about 996 GFLOP/s (debug set, batch 8), so T2's is about 14% lower, and SM throughput fell from about 69% to about 59%. The kernel does extra integer work on every tile load (`load_a` computes a divide and modulo per element); the profile below shows the kernel's leading stall is shared-memory queue pressure, as in T1, and does not isolate how much of the 14% the gather accounts for.
- **T2 still wins end to end (+7.2% on val)** because it removes the im2col kernel and its writes and reads of the A matrix.
- **Least efficient launches:** the 1x1 downsamples (665 to 763 GFLOP/s) have only 1 to 8 K steps, and the stem (751 GFLOP/s) has 13 of 160 K values per tile as padding and uncoalesced loads at C = 3.
- **Convolution is about 90% of a pass.** The 20 convolutions sum to 276.15 ms against about 306 ms per 64-image batch in the val run (18,757.43 ms / 61.3 batches). Nsight Compute's replay can change kernel times, so the share is approximate.

### Stall profile and Nsight guidance (all 20 launches)

Full report text: `ncu_t2_details.txt`. Per-launch values vary little within a shape class.

| Launch class | Launches | DRAM (% peak) | L1/TEX (% peak) | Issue slots busy (%) | Warp cycles per issued instruction | MIO stall share of those cycles |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| Stem (7x7 s2) | 1 | 5.78 | 70.83 | 36.33 | 21.75 | 49.4% |
| 3x3 s1 | 13 | 3.16 - 5.01 | 69.43 - 70.86 | 31.87 - 34.19 | 23.32 - 24.75 | 53.8 - 54.5% |
| 3x3 s2 | 3 | 11.42 - 15.04 | 67.12 - 68.03 | 31.23 - 32.82 | 24.33 - 25.49 | 51.4 - 52.1% |
| 1x1 s2 downsample | 3 | 7.23 - 27.10 | 57.75 - 64.97 | 32.93 - 36.22 | 21.35 - 23.75 | 42.1 - 50.4% |

Guidance items Nsight Compute reports, with the estimated speedups as printed (the estimates overlap and are not additive):

| Section | Reported on | Estimated speedup | What it says |
| :---- | :---- | :---- | :---- |
| GPU Speed Of Light Throughput | all 20 launches | none given | Low compute throughput and memory bandwidth relative to peak (below 60%), which typically indicates latency issues |
| Warp State Statistics | all 20 launches | 40.21% - 45.44% | Warps stall most on the MIO (memory input/output) instruction queue: 9.0 to 13.4 cycles of the 21.4 to 25.5 between issues. The report suggests fewer, wider shared-memory loads |
| Scheduler Statistics | all 20 launches | 40.21% - 50.92% (local) | One instruction issued every 2.7 to 3.2 cycles per scheduler, with 1.30 to 1.51 eligible warps out of about 8 active |
| Memory Workload Analysis Tables | stem only | 18.01% | Global loads use 23.9 of 32 bytes per sector (the stem's C = 3 gather) |
| Source Counters | stem only | 6.371% | Uncoalesced accesses: 20,048,000 excessive sectors, 21% of 93,563,648 |
| GPU and Memory Workload Distribution | 3 launches (0, 1, 7) | 5.068% - 6.045% | Uneven L2 slice activity |

Other measured values: no register spills (0 local-memory spilling requests), 8.32 KB static shared memory per block, achieved occupancy 99.3% to 100.1%. The stem's L1/TEX hit rate is 83.3% and its L2 hit rate 88.6%.

**What it shows.** T2 has the same bottleneck as T1: the inner loop's two shared-memory loads per product keep the shared-memory queue full (MIO is about half of the cycles between issues), while occupancy is already about 100% and DRAM is mostly idle (3 to 15% on the large convolutions). Only the stem shows a global-load problem. That is the case for register tiling: more products per shared-memory load.

---

## 5. Deliverables recorded for Tier 2

| Item | Result |
|---|---|
| Per-layer check (debug set) | PASS, 24 tensors + top5 exact, worst relative error 1.87e-06 |
| Val-set gate, batch 64 | PASS, 209.3 img/s as submitted (207.2 in a later session) |
| Dev-set gate, batch 64 (later session) | PASS, 209.6 img/s |
| Kernel tests (exact mode, memcheck, synccheck) | 0 failures, 0 errors |
| Nsight Compute | 20 convolution launches: 0 bank conflicts, 48 registers, about 850 GFLOP/s on 3x3 convolutions; leading stall is the shared-memory (MIO) queue, about 54% of cycles between issues on 3x3 convolutions |
