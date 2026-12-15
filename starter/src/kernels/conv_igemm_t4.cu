// conv_igemm_t4.cu - implicit GEMM on the tensor cores (Tier 4): fp16 operands, fp32 accumulation.
//
// Same matrix multiply as Tiers 2 and 3: out[m][n] = sum_k A[m][k] * W[n][k], m = output pixel (b, oy, ox),
// n = output channel, k = (kh, kw, ci), A gathered from the NHWC input (zero for padding).
//
// The multiply-add is one instruction, mma.sync m16n8k8: a warp multiplies a 16x8 piece of A by an 8x8 piece
// of W and adds the 16x8 result to fp32 sums held in registers. Each warp owns a 32 x 64 patch of outputs
// (2 x 8 of those results, 64 fp32 sums per thread).
//
//   block tile   BM = 224 output pixels  x  BN = 64 * WN output channels,   7 x WN warps
//   K step       8 * G input channels, all k*k filter taps
//
// BM = 224 is a multiple of every output width in the network (112, 56, 28, 14, 7), so a tile is always
// whole output rows: 2, 4, 8, 16 or 32 of them.
//
// The gather costs no copies. Tiers 2 and 3 store A itself in shared memory, so an input pixel used by 9
// output pixels is loaded and stored 9 times. Here shared memory holds the input region under the tile, each
// pixel once, and ldmatrix does the gather: every thread supplies the address of one 16-byte row of the
// fragment, and lane t points at input pixel (oy*s - p + kh, ox*s - p + kw) of output pixel t. Those k*k
// addresses do not depend on the channel, so they are computed once per block. Padding points at a zero row.
//
// Shared-memory layouts; one slot = 16 bytes = 8 consecutive channels of one pixel or filter tap:
//   As[G][pixels + 1]   consecutive output pixels read consecutive slots, so the 8 rows of each 8x8 matrix
//                       cover 128 contiguous bytes: no bank conflicts. With stride 2 the even input columns
//                       are stored before the odd ones, which keeps that property. Last slot = zeros;
//                       lanes at the image border read it instead, and those few reads can conflict.
//   Ws[G][taps][BN]     consecutive output channels are consecutive slots: no bank conflicts.
//
// Bias values stay fp32: they are added to fp32 sums, so rounding them would only cost accuracy.
// Global loads are 16 bytes wide. The next K step is fetched into registers while the current one computes.
#include "kernels.h"

#ifndef CPU_EMULATION
#include <type_traits>

namespace {

constexpr int kBM = 224;       // output pixels per block
constexpr int kWarpM = 32;     // output pixels per warp
constexpr int kWarpN = 64;     // output channels per warp

__device__ __forceinline__ unsigned smem_addr(const void* p) {
    unsigned a;
    asm volatile("{ .reg .u64 s; cvta.to.shared.u64 s, %1; cvt.u32.u64 %0, s; }" : "=r"(a) : "l"(p));
    return a;
}

// Four 8x8 fp16 matrices: lanes 0-7, 8-15, 16-23, 24-31 each give the row addresses of one of them.
__device__ __forceinline__ void ldmatrix_x4(unsigned (&r)[4], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

// c[16][8] += a[16][8] * b[8][8]. Lane t holds c of rows t/4 and t/4 + 8, columns 2*(t%4) and 2*(t%4) + 1.
__device__ __forceinline__ void mma_16x8x8(float (&c)[4], unsigned a0, unsigned a1, unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}

// Bias, optional skip add, optional ReLU, then one 4-byte store per two neighbouring channels.
// m0, n0: first output pixel and channel of this warp's patch. N is even and a multiple of 64.
__device__ __forceinline__ void epilogue(const ConvParams& p, const float (&acc)[2][8][4], int m0, int n0, int M,
                                         const float* __restrict__ bias, const half* __restrict__ skip, half* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int N = p.K;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int n = n0 + j * 8 + (lane & 3) * 2;
        const float b0 = bias[n], b1 = bias[n + 1];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = m0 + i * 16 + h * 8 + (lane >> 2);
                if (m >= M) continue;
                const long long idx = (long long)m * N + n;
                float v0 = acc[i][j][h * 2] + b0, v1 = acc[i][j][h * 2 + 1] + b1;
                if (p.epi == Epi::AddRelu) {
                    const half2 s = *reinterpret_cast<const half2*>(skip + idx);
                    v0 += __half2float(s.x);
                    v1 += __half2float(s.y);
                }
                if (p.epi != Epi::None) { v0 = fmaxf(v0, 0.f); v1 = fmaxf(v1, 0.f); }
                *reinterpret_cast<half2*>(out + idx) = __floats2half2_rn(v0, v1);
            }
    }
}

// ---------------------------------------------------------------------------------- 3x3 and 1x1 convolutions
// Input pixels under one tile: every row the tile's output rows touch, full width.
//   1x1:     only the sampled pixels, one per output pixel
//   3x3 s1:  (rows + 2) * W       = BM + 2 W      <= 224 + 112  (W = 56)
//   3x3 s2:  (2 rows + 1) * W     = 4 BM + W      <= 896 + 56   (W = 56)
template <int KS, int ST> constexpr int region_pixels() { return KS == 1 ? kBM : (ST == 1 ? kBM + 112 : 4 * kBM + 56); }

template <int KS, int ST, int WN, int G>
__global__ void __launch_bounds__(kBM * WN) conv_igemm_t4_kernel(ConvParams p, const half* __restrict__ in,
    const half* __restrict__ w, const float* __restrict__ bias, const half* __restrict__ skip, half* __restrict__ out) {
    constexpr int kThreads = kBM * WN;
    constexpr int BN = kWarpN * WN;
    constexpr int kTaps = KS * KS;
    constexpr int kPix = region_pixels<KS, ST>();
    constexpr int kPlane = kPix + 1;                                  // + the zero slot
    constexpr int kALoads = (G * kPix + kThreads - 1) / kThreads;     // 16-byte loads per thread and K step
    constexpr int kWLoads = (G * kTaps * BN + kThreads - 1) / kThreads;

    __shared__ uint4 As[G][kPlane];
    __shared__ uint4 Ws[G][kTaps][BN];

    const int M = p.B * p.OH * p.OW;
    const int Kdim = kTaps * p.C;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int tile_m0 = blockIdx.x * kBM, tile_n0 = blockIdx.y * BN;
    const int warp_m0 = tile_m0 + (warp % (kBM / kWarpM)) * kWarpM;
    const int warp_n = (warp / (kBM / kWarpM)) * kWarpN;              // first channel of this warp, inside the tile

    // Rows are counted across the whole batch: input row b*H + iy, output row b*OH + oy. With H = OH * s a
    // tile's output rows are consecutive in that numbering, and so are the input rows under them.
    const int row0 = tile_m0 / p.OW;
    const int vrow0 = row0 * ST - p.p;                                // first input row of the region
    const int region_rows = (kBM / p.OW - 1) * ST + KS;
    const int region = KS == 1 ? kBM : region_rows * p.W;

    if (t < G) As[t][kPix] = make_uint4(0, 0, 0, 0);

    // ---- the gather: shared-memory address of each filter tap's input pixel, for this lane's output pixel ----
    unsigned tap_addr[kTaps];
    {
        const int m = warp_m0 + lane;
        const int R = m / p.OW, ox = m - R * p.OW;
        const int b = R / p.OH, oy = R - b * p.OH;
        const unsigned base = smem_addr(&As[0][0]);
#pragma unroll
        for (int kh = 0; kh < KS; ++kh)
#pragma unroll
            for (int kw = 0; kw < KS; ++kw) {
                const int iy = oy * ST - p.p + kh, ix = ox * ST - p.p + kw;
                int slot = kPix;
                if (m < M && iy >= 0 && iy < p.H && ix >= 0 && ix < p.W) {
                    if (KS == 1) slot = m - tile_m0;
                    else slot = (b * p.H + iy - vrow0) * p.W + (ST == 1 ? ix : (ix >> 1) + (ix & 1) * (p.W >> 1));
                }
                tap_addr[kh * KS + kw] = base + slot * 16;
            }
    }
    const unsigned w_addr = smem_addr(&Ws[0][0][0]) + (warp_n + lane) * 16;

    // ---- load plan: which slots this thread fills. Channel groups are the fastest index, then pixels
    // or output channels, so neighbouring threads also store to neighbouring slots (no bank conflicts) ----
    long long a_off[kALoads];                                         // element offset at channel 0, or -1
#pragma unroll
    for (int i = 0; i < kALoads; ++i) {
        const int item = i * kThreads + t, px = item / G, g = item % G;
        a_off[i] = -1;
        if (px >= region) continue;
        int vr, ix;
        if (KS == 1) {
            const int m = tile_m0 + px, R = m / p.OW;
            vr = R * ST; ix = (m - R * p.OW) * ST;
            if (m >= M) continue;
        } else {
            vr = vrow0 + px / p.W; ix = px % p.W;
        }
        if (vr < 0 || vr >= p.B * p.H) continue;
        a_off[i] = ((long long)vr * p.W + ix) * p.C + g * 8;
    }
    uint4 ra[kALoads], rw[kWLoads];
    auto fetch = [&](int c0) {
#pragma unroll
        for (int i = 0; i < kALoads; ++i)
            if (a_off[i] >= 0) ra[i] = *reinterpret_cast<const uint4*>(in + a_off[i] + c0);
#pragma unroll
        for (int i = 0; i < kWLoads; ++i) {
            const int item = i * kThreads + t, g = item % G, n = (item / G) % BN, tap = item / (G * BN);
            if (tap < kTaps) rw[i] = *reinterpret_cast<const uint4*>(w + (tile_n0 + n) * Kdim + tap * p.C + c0 + g * 8);
        }
    };
    auto store = [&]() {
#pragma unroll
        for (int i = 0; i < kALoads; ++i) {
            if (a_off[i] < 0) continue;
            const int item = i * kThreads + t, px = item / G, g = item % G;
            int slot = px;
            if (KS != 1 && ST == 2) { const int x = px % p.W; slot = px - x + (x >> 1) + (x & 1) * (p.W >> 1); }
            As[g][slot] = ra[i];
        }
#pragma unroll
        for (int i = 0; i < kWLoads; ++i) {
            const int item = i * kThreads + t, g = item % G, n = (item / G) % BN, tap = item / (G * BN);
            if (tap < kTaps) Ws[g][tap][n] = rw[i];
        }
    };

    float acc[2][8][4];
#pragma unroll
    for (int i = 0; i < 64; ++i) acc[i >> 5][(i >> 2) & 7][i & 3] = 0.f;

    fetch(0);
    for (int c0 = 0; c0 < p.C; c0 += 8 * G) {
        store();
        __syncthreads();
        if (c0 + 8 * G < p.C) fetch(c0 + 8 * G);                      // in flight while the tensor cores work
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int tap = 0; tap < kTaps; ++tap) {
                unsigned a[4];
                ldmatrix_x4(a, tap_addr[tap] + g * kPlane * 16);
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    unsigned b[4];
                    ldmatrix_x4(b, w_addr + ((g * kTaps + tap) * BN + q * 32) * 16);
#pragma unroll
                    for (int i = 0; i < 2; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j) mma_16x8x8(acc[i][q * 4 + j], a[i * 2], a[i * 2 + 1], b[j]);
                }
            }
        __syncthreads();
    }
    epilogue(p, acc, warp_m0, tile_n0 + warp_n, M, bias, skip, out);
}

// ------------------------------------------------------------------------------------- the 7x7 stem (3 channels)
// Reads the uint8 image directly; the normalize step is folded into the filter and the bias (see fold_normalize
// in executor.cu). A pixel byte is stored as (u - center) / 64, which fp16 holds exactly, so the network input
// carries no rounding error. Zero padding of the normalized image becomes the constant pad[c] in these units.
//
// One filter row is 7 * 3 = 21 consecutive values, in the image and in the filter. Each row is padded with
// zeros to 24 = 3 groups of 8, so K grows from 147 to 168. Windows start at any byte, which ldmatrix cannot
// address, so here A itself is built in shared memory, one filter row per step.
__global__ void __launch_bounds__(kBM) conv_stem_t4_kernel(ConvParams p, const uint8_t* __restrict__ img,
    const half* __restrict__ w, const float* __restrict__ bias, int3 center, float3 pad, half* __restrict__ out) {
    constexpr int kRow = 21, kGroups = 3, kTapRows = 7;
    constexpr int kWLoads = kTapRows * kGroups * kWarpN / kBM;        // = 6 slots per thread
    __shared__ uint4 As[kGroups][kBM];
    __shared__ uint4 Ws[kTapRows][kGroups][kWarpN];

    const int M = p.B * p.OH * p.OW;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int tile_m0 = blockIdx.x * kBM, tile_n0 = blockIdx.y * kWarpN;
    const half zero = __float2half(0.f);

#pragma unroll
    for (int i = 0; i < kWLoads; ++i) {
        const int item = i * kBM + t, n = item % kWarpN, grp = (item / kWarpN) % kGroups, kh = item / (kWarpN * kGroups);
        const half* src = w + (tile_n0 + n) * (kRow * kTapRows) + kh * kRow + grp * 8;
        half v[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = (grp * 8 + e < kRow) ? src[e] : zero;
        Ws[kh][grp][n] = *reinterpret_cast<uint4*>(v);
    }

    const int m = tile_m0 + t;                                        // this thread builds row t of A
    const int R = m / p.OW, ix0 = (m - R * p.OW) * p.s - p.p;
    const int b = R / p.OH, iy0 = (R - b * p.OH) * p.s - p.p;
    const int ctr[3] = {center.x, center.y, center.z};
    const half pv[3] = {__float2half(pad.x), __float2half(pad.y), __float2half(pad.z)};
    const unsigned* words = reinterpret_cast<const unsigned*>(img);
    const long long n_words = (long long)p.B * p.H * p.W * 3 / 4;

    // The 21 bytes of a window lie in 6 consecutive 4-byte words; funnel shifts then move byte 0 to bit 0 of word 0.
    unsigned raw[7];
    raw[6] = 0u;
    int shift = 0;
    bool row_ok = false;
    auto fetch = [&](int kh) {
        const int iy = iy0 + kh;
        row_ok = m < M && iy >= 0 && iy < p.H;
        if (!row_ok) return;
        const long long byte0 = ((long long)(b * p.H + iy) * p.W + ix0) * 3;
        const long long word0 = byte0 >> 2;                           // rounds down, also for the negative start at pixel 0
        shift = (int)(byte0 & 3);
#pragma unroll
        for (int i = 0; i < 6; ++i) raw[i] = (word0 + i >= 0 && word0 + i < n_words) ? words[word0 + i] : 0u;
    };
    auto store = [&]() {
        alignas(16) half av[24];
        unsigned win[6];
#pragma unroll
        for (int i = 0; i < 6; ++i) win[i] = __funnelshift_r(raw[i], raw[i + 1], shift * 8);
#pragma unroll
        for (int e = 0; e < kRow; ++e) {
            const int kw = e / 3, c = e % 3;
            const int u = (int)((win[e >> 2] >> (8 * (e & 3))) & 255u);
            const bool ok = row_ok && ix0 + kw >= 0 && ix0 + kw < p.W;
            av[e] = ok ? __float2half((float)(u - ctr[c]) * (1.f / 64.f)) : pv[c];
        }
        av[21] = av[22] = av[23] = zero;
#pragma unroll
        for (int g = 0; g < kGroups; ++g) As[g][t] = *reinterpret_cast<uint4*>(&av[g * 8]);
    };

    float acc[2][8][4];
#pragma unroll
    for (int i = 0; i < 64; ++i) acc[i >> 5][(i >> 2) & 7][i & 3] = 0.f;
    const unsigned a_addr = smem_addr(&As[0][0]) + t * 16, w_addr = smem_addr(&Ws[0][0][0]) + lane * 16;

    fetch(0);
    for (int kh = 0; kh < kTapRows; ++kh) {
        store();
        __syncthreads();
        if (kh + 1 < kTapRows) fetch(kh + 1);
#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            unsigned a[4];
            ldmatrix_x4(a, a_addr + g * kBM * 16);
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                unsigned bb[4];
                ldmatrix_x4(bb, w_addr + ((kh * kGroups + g) * kWarpN + q * 32) * 16);
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) mma_16x8x8(acc[i][q * 4 + j], a[i * 2], a[i * 2 + 1], bb[j]);
            }
        }
        __syncthreads();
    }
    epilogue(p, acc, tile_m0 + warp * kWarpM, tile_n0, M, bias, nullptr, out);
}

// ---------------------------------------------------------------------------------------------------- launch
int g_t4_cfg = -1;

template <int KS, int ST, int WN, int G>
void run_t4(const ConvParams& p, const half* in, const half* w, const float* bias, const half* skip, half* out) {
    const int M = p.B * p.OH * p.OW, BN = kWarpN * WN;
    LAUNCH((conv_igemm_t4_kernel<KS, ST, WN, G>), dim3((M + kBM - 1) / kBM, p.K / BN), dim3(kBM * WN), p, in, w, bias, skip, out);
    CUDA_CHECK(cudaGetLastError());
}

// Configurations: WN = warps along the channels (tile 224 x 64 or 224 x 128), G = channel groups of 8 per K step.
// 0: WN 1, G 1    1: WN 1, G 2    2: WN 2, G 1    3: WN 2, G 2
template <int KS, int ST>
void dispatch_t4(const ConvParams& p, const half* in, const half* w, const float* bias, const half* skip, half* out) {
    // Sweep on an RTX 4070 SUPER: 0 is the fastest for every layer except the 3x3 stride-2 ones, whose input region is
    // large enough that sharing it between two warp columns (2) wins by about 10%.
    int cfg = g_t4_cfg >= 0 ? g_t4_cfg : (KS == 3 && ST == 2 ? 2 : 0);
    if (p.K % 128 != 0) cfg &= 1;                                     // 64-channel layers: one warp column
    if constexpr (KS == 3 && ST == 2) {                               // the s2 region is 4x larger: G = 2 exceeds 48 KB
        if (cfg & 2) run_t4<KS, ST, 2, 1>(p, in, w, bias, skip, out);
        else run_t4<KS, ST, 1, 1>(p, in, w, bias, skip, out);
    } else {
        if (cfg == 1) run_t4<KS, ST, 1, 2>(p, in, w, bias, skip, out);
        else if (cfg == 2) run_t4<KS, ST, 2, 1>(p, in, w, bias, skip, out);
        else if (cfg == 3) run_t4<KS, ST, 2, 2>(p, in, w, bias, skip, out);
        else run_t4<KS, ST, 1, 1>(p, in, w, bias, skip, out);
    }
}

bool aligned16(const void* a) { return (reinterpret_cast<uintptr_t>(a) & 15) == 0; }

}  // namespace

void set_t4_config(int cfg) { g_t4_cfg = cfg; }

// Every ResNet-18 convolution but the stem meets the conditions below; any other shape runs the Tier 3 kernel.
void launch_conv_igemm_t4(const ConvParams& p, const half* in, const half* w, const float* bias, const half* bias16, const half* skip, half* out) {
    const bool rows_fit = kBM % p.OW == 0 && p.H == p.OH * p.s && p.W == p.OW * p.s && p.K % kWarpN == 0;
    const bool ptr_ok = aligned16(in) && aligned16(w) && aligned16(out) && (!skip || aligned16(skip));
    if (rows_fit && ptr_ok) {
        if (p.C % 16 == 0 && p.W <= 56) {
            if (p.k == 3 && p.s == 1 && p.p == 1) return dispatch_t4<3, 1>(p, in, w, bias, skip, out);
            if (p.k == 3 && p.s == 2 && p.p == 1) return dispatch_t4<3, 2>(p, in, w, bias, skip, out);
            if (p.k == 1 && p.s == 2 && p.p == 0) return dispatch_t4<1, 2>(p, in, w, bias, skip, out);
        }
    }
    launch_conv_igemm_t3<half>(p, in, w, bias16, skip, out);
}
bool stem_t4_supports(const ConvParams& p) {
    return p.k == 7 && p.s == 2 && p.p == 3 && p.C == 3 && p.epi != Epi::AddRelu && kBM % p.OW == 0 && p.H == p.OH * 2 &&
           p.W == p.OW * 2 && p.K % kWarpN == 0 && (p.H * p.W) % 4 == 0;
}

void launch_stem_t4(const ConvParams& p, const uint8_t* img, const half* w, const float* bias, const int center[3], const float pad[3], half* out) {
    const int M = p.B * p.OH * p.OW;
    LAUNCH(conv_stem_t4_kernel, dim3((M + kBM - 1) / kBM, p.K / kWarpN), dim3(kBM), p, img, w, bias,
           make_int3(center[0], center[1], center[2]), make_float3(pad[0], pad[1], pad[2]), out);
    CUDA_CHECK(cudaGetLastError());
}
#else
bool stem_t4_supports(const ConvParams&) { return false; }
void launch_stem_t4(const ConvParams&, const uint8_t*, const half*, const float*, const int*, const float*, half*) {}
void set_t4_config(int) {}
void launch_conv_igemm_t4(const ConvParams& p, const half* in, const half* w, const float* bias, const half* bias16, const half* skip, half* out) {
    (void)bias;
    launch_conv_direct<half>(p, in, w, bias16, skip, out);              // no tensor cores in the CPU build
}
#endif
