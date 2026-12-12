// conv_igemm_t3.cu - implicit GEMM with register tiling (Tier 3).
//
// Same matrix multiply as conv_igemm.cu: out[m][n] = sum_k A[m][k] * W[n][k], where
//   m = output pixel (b, oy, ox), n = output channel, k = (kh, kw, ci),
//   and A[m][k] is read straight from the input image (zero for padding and for k >= Kdim).
//
// What changes from Tier 2: a thread no longer computes one output. It computes a TM x TN patch of
// outputs and keeps all TM*TN running sums in registers. One block still computes one BM x BN output
// tile, but with (BM/TM) x (BN/TN) threads instead of BM x BN threads.
//
//   block tile   BM x BN outputs                thread patch   TM x TN outputs   (three shapes, below)
//   K step       BK = 16 values of k            threads/block  (BM/TM) * (BN/TN) = 256 in every shape
//
// Per K step a thread reads TM values of A and TN values of W from shared memory and does TM*TN
// multiply-adds, so shared-memory loads per product fall from 2 (Tier 2) to (TM+TN)/(TM*TN):
// 0.5 for 4x4, 0.375 for 8x4, 0.25 for 8x8. Bigger patches cost registers and need bigger tiles,
// so the launcher picks a shape per layer (see pick_cfg).
//
// Shared-memory layouts (chosen for the reads in the inner loop, which run BK*TM*TN times per step):
//   As[BM][BK+4]   k is contiguous, so a thread reads 4 consecutive k of one pixel row as one float4.
//                  The two pixel rows a warp touches sit 4*(BK+4) = 80 floats apart, which is 16 mod 32,
//                  so their float4 reads land in different banks.
//   Ws[BK][BN+4]   n is contiguous, so a thread reads its output channels for one k as float4 chunks;
//                  the 16 threads of a half-warp read 16 consecutive float4: no bank is hit twice.
// A patch wider than 4 is built from 4-wide chunks spread half a tile apart (rows ty*4 + c*BM/2, columns
// tx*4 + q*BN/2), which keeps every float4 read of a warp on distinct banks.
// Both tiles are filled from global memory with k as the fastest thread index, so every global load
// is coalesced (W rows and the NHWC channel axis are both contiguous along k).
#include <cstdint>
#include <type_traits>
#include "kernels.h"

constexpr int BK = 16;            // k values loaded per step
constexpr int kThreads = 256;     // threads per block in every configuration
constexpr int kRowStep = kThreads / BK;   // tile rows covered by one pass of the block's load loop

// VEC = true: each thread fetches 4 consecutive k values with one 128-bit load. Needs T = float,
// C % 4 == 0 (so the 4 values share one filter tap) and 16-byte aligned pointers; the launcher checks.
template <typename T, int BM, int BN, int TM, int TN, bool VEC>
__global__ void __launch_bounds__(kThreads) conv_igemm_t3_kernel(ConvParams p, const T* __restrict__ in,
    const T* __restrict__ w, const T* __restrict__ bias, const T* __restrict__ skip, T* __restrict__ out) {
    constexpr int kThreadsX = BN / TN;               // threadIdx.x walks output channels
    constexpr int kThreadsY = BM / TM;               // threadIdx.y walks output pixels
    constexpr int kALoads = BM / kRowStep;           // A elements each thread loads per K step
    constexpr int kWLoads = BN / kRowStep;           // W elements each thread loads per K step
    constexpr int kMChunks = TM / 4, kNChunks = TN / 4;
    static_assert(kThreadsX * kThreadsY == kThreads, "tile and patch must give 256 threads");
    static_assert(BM % kRowStep == 0 && BN % kRowStep == 0, "load mapping must tile evenly");
    static_assert(TM % 4 == 0 && TN % 4 == 0, "patches are built from float4 chunks");

    __shared__ __align__(16) float As[BM][BK + 4];
    __shared__ __align__(16) float Ws[BK][BN + 4];

    const int M = p.B * p.OH * p.OW;
    const int N = p.K;
    const int Kdim = p.k * p.k * p.C;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int t = ty * kThreadsX + tx;

    // First output pixel and first output channel of this block's tile.
    const int tile_m0 = blockIdx.x * BM;
    const int tile_n0 = blockIdx.y * BN;

    // Load mapping: thread t always loads k offset kL of rows rL, rL + kRowStep, ... of both tiles, so
    // the pixel coordinates of its A rows are computed once, here, not on every K step.
    const int kL = t % BK;
    const int rL = t / BK;
    int a_b[kALoads], a_iy0[kALoads], a_ix0[kALoads];
    bool a_ok[kALoads];
#pragma unroll
    for (int i = 0; i < kALoads; ++i) {
        const int m = tile_m0 + rL + i * kRowStep;
        a_ok[i] = m < M;
        const int mm = a_ok[i] ? m : 0;
        const int ox = mm % p.OW;
        const int oy = (mm / p.OW) % p.OH;
        a_b[i] = mm / (p.OH * p.OW);
        a_iy0[i] = oy * p.s - p.p;
        a_ix0[i] = ox * p.s - p.p;
    }

    // The TM*TN running sums of this thread's patch.
    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    // Fetch this thread's share of the K step starting at k0 from global memory into registers.
    // Each element is converted to float here, and rows or k values out of range become 0.
    float av[kALoads], wr[kWLoads];
    [[maybe_unused]] auto fetch = [&](int k0) {
        const int k = k0 + kL;
        const bool k_ok = k < Kdim;
        int ci = 0, kw = 0, kh = 0;
        if (k_ok) {
            ci = k % p.C;
            const int tap = k / p.C;
            kw = tap % p.k;
            kh = tap / p.k;
        }
#pragma unroll
        for (int i = 0; i < kALoads; ++i) {
            float v = 0.0f;
            const int iy = a_iy0[i] + kh, ix = a_ix0[i] + kw;
            if (a_ok[i] && k_ok && iy >= 0 && iy < p.H && ix >= 0 && ix < p.W)
                v = to_f32(in[(((long long)a_b[i] * p.H + iy) * p.W + ix) * p.C + ci]);
            av[i] = v;
        }
#pragma unroll
        for (int j = 0; j < kWLoads; ++j) {
            const int n = tile_n0 + rL + j * kRowStep;
            float v = 0.0f;
            if (n < N && k_ok) v = to_f32(w[(long long)n * Kdim + k]);
            wr[j] = v;
        }
    };

    // ---- vector path: thread t loads k offset kV..kV+3 of rows rV, rV + 64, ... of both tiles ----
    constexpr int kRowStepV = kThreads / (BK / 4);
    constexpr int kAV = BM / kRowStepV, kWV = BN / kRowStepV;
    [[maybe_unused]] const int kV = (t % (BK / 4)) * 4;
    [[maybe_unused]] const int rV = t / (BK / 4);
    [[maybe_unused]] float4 av4[VEC ? kAV : 1], wr4[VEC ? kWV : 1];
    [[maybe_unused]] int v_b[VEC ? kAV : 1], v_iy0[VEC ? kAV : 1], v_ix0[VEC ? kAV : 1];
    [[maybe_unused]] bool v_ok[VEC ? kAV : 1];
    if constexpr (VEC) {
#pragma unroll
        for (int i = 0; i < kAV; ++i) {
            const int m = tile_m0 + rV + i * kRowStepV;
            v_ok[i] = m < M;
            const int mm = v_ok[i] ? m : 0;
            v_b[i] = mm / (p.OH * p.OW);
            v_iy0[i] = ((mm / p.OW) % p.OH) * p.s - p.p;
            v_ix0[i] = (mm % p.OW) * p.s - p.p;
        }
    }
    auto fetch_v = [&](int k0) {
        if constexpr (VEC) {
            const int k = k0 + kV;
            const bool k_ok = k < Kdim;
            int ci = 0, kw = 0, kh = 0;
            if (k_ok) { ci = k % p.C; const int tap = k / p.C; kw = tap % p.k; kh = tap / p.k; }
#pragma unroll
            for (int i = 0; i < kAV; ++i) {
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                const int iy = v_iy0[i] + kh, ix = v_ix0[i] + kw;
                if (v_ok[i] && k_ok && iy >= 0 && iy < p.H && ix >= 0 && ix < p.W)
                    v = *reinterpret_cast<const float4*>(&in[(((long long)v_b[i] * p.H + iy) * p.W + ix) * p.C + ci]);
                av4[i] = v;
            }
#pragma unroll
            for (int j = 0; j < kWV; ++j) {
                const int n = tile_n0 + rV + j * kRowStepV;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (n < N && k_ok) v = *reinterpret_cast<const float4*>(&w[(long long)n * Kdim + k]);
                wr4[j] = v;
            }
        }
    };
    auto store_v = [&]() {
        if constexpr (VEC) {
#pragma unroll
            for (int i = 0; i < kAV; ++i) *reinterpret_cast<float4*>(&As[rV + i * kRowStepV][kV]) = av4[i];
#pragma unroll
            for (int j = 0; j < kWV; ++j) {
                Ws[kV + 0][rV + j * kRowStepV] = wr4[j].x;
                Ws[kV + 1][rV + j * kRowStepV] = wr4[j].y;
                Ws[kV + 2][rV + j * kRowStepV] = wr4[j].z;
                Ws[kV + 3][rV + j * kRowStepV] = wr4[j].w;
            }
        }
    };

    // Software pipeline: the registers hold K step s while the block computes on K step s-1's tile in
    // shared memory, so the global-memory latency of the next step overlaps the multiply-adds.
    if constexpr (VEC) fetch_v(0); else fetch(0);
    for (int k0 = 0; k0 < Kdim; k0 += BK) {
        // ---- store phase: the registers fetched last iteration become this step's tiles -----
        if constexpr (VEC) {
            store_v();
        } else {
#pragma unroll
            for (int i = 0; i < kALoads; ++i) As[rL + i * kRowStep][kL] = av[i];
#pragma unroll
            for (int j = 0; j < kWLoads; ++j) Ws[kL][rL + j * kRowStep] = wr[j];
        }
        __syncthreads();
        if (k0 + BK < Kdim) { if constexpr (VEC) fetch_v(k0 + BK); else fetch(k0 + BK); }   // loads in flight while the compute phase runs

        // ---- compute phase: registers feed the TM*TN multiply-adds --------------------------
#pragma unroll
        for (int kg = 0; kg < BK / 4; ++kg) {
            float ar[TM][4];
#pragma unroll
            for (int c = 0; c < kMChunks; ++c)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 v = *reinterpret_cast<const float4*>(&As[c * (BM / kMChunks) + ty * 4 + i][kg * 4]);
                    ar[c * 4 + i][0] = v.x; ar[c * 4 + i][1] = v.y; ar[c * 4 + i][2] = v.z; ar[c * 4 + i][3] = v.w;
                }
#pragma unroll
            for (int kq = 0; kq < 4; ++kq) {
                float wv[TN];
#pragma unroll
                for (int q = 0; q < kNChunks; ++q) {
                    const float4 wq = *reinterpret_cast<const float4*>(&Ws[kg * 4 + kq][q * (BN / kNChunks) + tx * 4]);
                    wv[q * 4 + 0] = wq.x; wv[q * 4 + 1] = wq.y; wv[q * 4 + 2] = wq.z; wv[q * 4 + 3] = wq.w;
                }
#pragma unroll
                for (int i = 0; i < TM; ++i)
#pragma unroll
                    for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(ar[i][kq], wv[j], acc[i][j]);
            }
        }
        __syncthreads();
    }

    // ---- epilogue: bias, optional skip add, optional ReLU, one store per output ---------------
    float bv[TN];
#pragma unroll
    for (int q = 0; q < kNChunks; ++q)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = tile_n0 + q * (BN / kNChunks) + tx * 4 + j;
            bv[q * 4 + j] = (n < N) ? to_f32(bias[n]) : 0.0f;
        }
#pragma unroll
    for (int c = 0; c < kMChunks; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = tile_m0 + c * (BM / kMChunks) + ty * 4 + i;
            if (m >= M) continue;
#pragma unroll
            for (int q = 0; q < kNChunks; ++q)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int n = tile_n0 + q * (BN / kNChunks) + tx * 4 + j;
                    if (n >= N) continue;
                    const long long idx = (long long)m * N + n;
                    float v = acc[c * 4 + i][q * 4 + j] + bv[q * 4 + j];
                    if (p.epi == Epi::AddRelu) v += to_f32(skip[idx]);
                    if (p.epi != Epi::None) v = fmaxf(v, 0.0f);
                    out[idx] = from_f32<T>(v);
                }
        }
}

// Tile shapes. 0: 64x64 with 4x4 patches, 1: 128x64 with 8x4, 2: 128x128 with 8x8 (256 threads each).
// cfg -1 (the default) lets pick_cfg choose; 0..2 force one shape for every layer (sweeps, --t3cfg).
// Sweep on an RTX 4070 SUPER, batch 64, per-layer kernel times: the three shapes land within 2% of each
// other on most layers, 8x4 spills registers once the prefetch is in, and 8x8 is slower on every layer
// with N = 64 and on most others. So every layer takes 64x64 / 4x4 until a sweep on the T4 says otherwise.
static int g_t3_cfg = -1;
static bool g_t3_vec = true;   // 128-bit loads when the layer allows them
void set_t3_config(int cfg) { g_t3_cfg = cfg; }

static int pick_cfg(const ConvParams&) {
    return g_t3_cfg >= 0 ? g_t3_cfg : 0;
}

template <typename T, int BM, int BN, int TM, int TN, bool VEC>
static void run_t3(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    long long M = (long long)p.B * p.OH * p.OW;
    dim3 block(BN / TN, BM / TM);
    dim3 grid((unsigned)((M + BM - 1) / BM), (unsigned)((p.K + BN - 1) / BN));
    LAUNCH((conv_igemm_t3_kernel<T, BM, BN, TM, TN, VEC>), grid, block, p, in, w, bias, skip, out);
    CUDA_CHECK(cudaGetLastError());
}

template <typename T, bool VEC>
static void dispatch_t3(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    switch (pick_cfg(p)) {
        case 1: run_t3<T, 128, 64, 8, 4, VEC>(p, in, w, bias, skip, out); break;
        case 2: run_t3<T, 128, 128, 8, 8, VEC>(p, in, w, bias, skip, out); break;
        default: run_t3<T, 64, 64, 4, 4, VEC>(p, in, w, bias, skip, out); break;
    }
}

template <typename T>
void launch_conv_igemm_t3(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    if constexpr (std::is_same<T, float>::value) {
        const bool aligned = ((reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(w)) & 15) == 0;
        if (g_t3_vec && aligned && p.C % 4 == 0) { dispatch_t3<T, true>(p, in, w, bias, skip, out); return; }
    }
    dispatch_t3<T, false>(p, in, w, bias, skip, out);
}

template void launch_conv_igemm_t3<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*);
#ifdef ENABLE_FP16
template void launch_conv_igemm_t3<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*);
#endif
