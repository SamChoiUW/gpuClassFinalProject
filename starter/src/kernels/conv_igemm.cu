// conv_igemm.cu - implicit GEMM: the Tier 1 shared-memory tiled GEMM, but A is read from the input, not stored (Tier 2).
//   Same matrix multiply as conv_im2col.cu: out[m][n] = sum_k A[m][k] * W[n][k], with m = output pixel (b, oy, ox),
//   n = output channel, k = (kh, kw, ci). There is no im2col buffer: each thread reads its A value straight from the
//   input image when it loads the A tile. One 32x32 output tile per block, one output per thread; bias, skip, ReLU fused.
#include "kernels.h"

constexpr int kTile = 32;

template <typename T>
__device__ float load_a(const ConvParams& p, const T* in, int b, int oy, int ox, int k) {
    int Kdim = p.k * p.k * p.C;
    if (k >= Kdim) return 0.0f;
    int ci = k % p.C;
    int kw = (k / p.C) % p.k;
    int kh = k / (p.C * p.k);
    int iy = oy * p.s - p.p + kh;
    int ix = ox * p.s - p.p + kw;
    if (iy < 0 || iy >= p.H || ix < 0 || ix >= p.W) return 0.0f;
    return to_f32(in[(((long long)b * p.H + iy) * p.W + ix) * p.C + ci]);
}

template <typename T>
__global__ void conv_igemm_kernel(ConvParams p, const T* __restrict__ in, const T* __restrict__ w,
    const T* __restrict__ bias, const T* __restrict__ skip, T* __restrict__ out) {
    __shared__ float As[kTile][kTile];
    __shared__ float Ws[kTile][kTile + 1];

    long long M = (long long)p.B * p.OH * p.OW;
    int N = p.K;
    int Kdim = p.k * p.k * p.C;
    int tx = threadIdx.x, ty = threadIdx.y;
    long long row = (long long)blockIdx.x * kTile + ty;
    int col = blockIdx.y * kTile + tx;
    int wrow = blockIdx.y * kTile + ty;

    int ox = (int)(row % p.OW);
    int oy = (int)((row / p.OW) % p.OH);
    int b = (int)(row / ((long long)p.OH * p.OW));

    float acc = 0.0f;
    for (int k0 = 0; k0 < Kdim; k0 += kTile) {
        int k = k0 + tx;
        As[ty][tx] = (row < M) ? load_a(p, in, b, oy, ox, k) : 0.0f;
        Ws[ty][tx] = (wrow < N && k < Kdim) ? to_f32(w[(long long)wrow * Kdim + k]) : 0.0f;
        __syncthreads();
        for (int kk = 0; kk < kTile; ++kk) acc += As[ty][kk] * Ws[tx][kk];
        __syncthreads();
    }

    if (row < M && col < N) {
        long long i = row * N + col;
        acc += to_f32(bias[col]);
        if (p.epi == Epi::AddRelu) acc += to_f32(skip[i]);
        if (p.epi != Epi::None) acc = fmaxf(acc, 0.0f);
        out[i] = from_f32<T>(acc);
    }
}

template <typename T>
void launch_conv_igemm_t2(const ConvParams& p, const T* in, const T* w, const T* bias, const T* skip, T* out) {
    long long M = (long long)p.B * p.OH * p.OW;
    dim3 block(kTile, kTile);
    dim3 grid((unsigned)((M + kTile - 1) / kTile), (unsigned)((p.K + kTile - 1) / kTile));
    LAUNCH(conv_igemm_kernel<T>, grid, block, p, in, w, bias, skip, out);
    CUDA_CHECK(cudaGetLastError());
}

template void launch_conv_igemm_t2<float>(const ConvParams&, const float*, const float*, const float*, const float*, float*);
#ifdef ENABLE_FP16
template void launch_conv_igemm_t2<half>(const ConvParams&, const half*, const half*, const half*, const half*, half*);
#endif