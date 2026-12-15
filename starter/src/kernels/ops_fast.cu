// ops_fast.cu - the operations around the convolutions: normalize, max pool, fully connected, top-5.
//
// The starter versions use one thread per output element (or per image, for top-5). That is invisible next to a
// slow convolution, but once the convolutions run on the tensor cores these ops become a large share of a pass.
#include <type_traits>
#include "kernels.h"

#ifndef CPU_EMULATION

// ---- normalize: each thread turns 4 consecutive bytes into 4 values: one 4-byte load, one 8- or 16-byte store.
// scale[c] = 1 / (255 std[c]), shift[c] = mean[c] / std[c], computed once on the host.
template <typename T>
__global__ void normalize_fast_kernel(const uint8_t* __restrict__ in, T* __restrict__ out, long long quads, float3 scale, float3 shift) {
    const long long q = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (q >= quads) return;
    const unsigned v = reinterpret_cast<const unsigned*>(in)[q];
    const float s[3] = {scale.x, scale.y, scale.z}, d[3] = {shift.x, shift.y, shift.z};
    int c = (int)((q * 4) % 3);
    float r[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        r[i] = (float)((v >> (8 * i)) & 255u) * s[c] - d[c];
        c = c == 2 ? 0 : c + 1;
    }
    if constexpr (std::is_same<T, float>::value) {
        reinterpret_cast<float4*>(out)[q] = make_float4(r[0], r[1], r[2], r[3]);
    } else {
        const half2 a = __floats2half2_rn(r[0], r[1]), b = __floats2half2_rn(r[2], r[3]);
        reinterpret_cast<uint2*>(out)[q] = make_uint2(*reinterpret_cast<const unsigned*>(&a), *reinterpret_cast<const unsigned*>(&b));
    }
}

// ---- max pool: each thread handles 16 bytes of neighbouring channels (4 floats or 8 halves) of one output pixel.
template <typename T>
__global__ void maxpool_fast_kernel(PoolParams p, const T* __restrict__ in, T* __restrict__ out) {
    constexpr int kVec = 16 / sizeof(T);
    const int groups = p.C / kVec;
    const long long n = (long long)p.B * p.OH * p.OW * groups;
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int g = (int)(i % groups);
    const int px = (int)(i / groups);
    const int ox = px % p.OW, row = px / p.OW, oy = row % p.OH, b = row / p.OH;
    const float ninf = -INFINITY;
    const half2 hinf = __floats2half2_rn(ninf, ninf);
    float4 mf = make_float4(ninf, ninf, ninf, ninf);
    half2 mh[4] = {hinf, hinf, hinf, hinf};
    for (int kh = 0; kh < p.k; ++kh) {
        const int iy = oy * p.s + kh - p.p;
        if (iy < 0 || iy >= p.H) continue;
        for (int kw = 0; kw < p.k; ++kw) {
            const int ix = ox * p.s + kw - p.p;
            if (ix < 0 || ix >= p.W) continue;
            const T* src = in + (((long long)b * p.H + iy) * p.W + ix) * p.C + g * kVec;
            if constexpr (std::is_same<T, float>::value) {
                const float4 v = *reinterpret_cast<const float4*>(src);
                mf.x = fmaxf(mf.x, v.x); mf.y = fmaxf(mf.y, v.y); mf.z = fmaxf(mf.z, v.z); mf.w = fmaxf(mf.w, v.w);
            } else {
                const uint4 v = *reinterpret_cast<const uint4*>(src);
                const unsigned u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) mh[j] = __hmax2(mh[j], *reinterpret_cast<const half2*>(&u[j]));
            }
        }
    }
    if constexpr (std::is_same<T, float>::value) *reinterpret_cast<float4*>(out + i * kVec) = mf;
    else *reinterpret_cast<uint4*>(out + i * kVec) = *reinterpret_cast<const uint4*>(mh);
}

// ---- fully connected, fp32: one thread per class computes that class for 8 images at once.
// The 8 feature vectors sit in shared memory, transposed, so a whole warp reads the same two float4 per k.
// The weights are stored transposed ([k][class], prepared on the host), so a warp's weight loads are contiguous.
constexpr int kFcImages = 8;
constexpr int kFcMaxK = 512;

template <typename T>
__global__ void fc_fast_kernel(int B, int K, int N, const T* __restrict__ in, const float* __restrict__ Wt,
                               const float* __restrict__ bias, float* __restrict__ out) {
    __shared__ float4 X[kFcMaxK][kFcImages / 4];
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int b0 = blockIdx.y * kFcImages;
    for (int i = threadIdx.x; i < K * kFcImages; i += blockDim.x) {
        const int b = i / K, k = i % K;
        reinterpret_cast<float*>(&X[k][0])[b] = b0 + b < B ? to_f32(in[(long long)(b0 + b) * K + k]) : 0.f;
    }
    __syncthreads();
    if (n >= N) return;
    float acc[kFcImages];
    const float bv = bias[n];
#pragma unroll
    for (int b = 0; b < kFcImages; ++b) acc[b] = bv;
#pragma unroll 8
    for (int k = 0; k < K; ++k) {
        const float w = Wt[(long long)k * N + n];
#pragma unroll
        for (int q = 0; q < kFcImages / 4; ++q) {
            const float4 x = X[k][q];
            acc[q * 4 + 0] = fmaf(x.x, w, acc[q * 4 + 0]);
            acc[q * 4 + 1] = fmaf(x.y, w, acc[q * 4 + 1]);
            acc[q * 4 + 2] = fmaf(x.z, w, acc[q * 4 + 2]);
            acc[q * 4 + 3] = fmaf(x.w, w, acc[q * 4 + 3]);
        }
    }
#pragma unroll
    for (int b = 0; b < kFcImages; ++b)
        if (b0 + b < B) out[(long long)(b0 + b) * N + n] = acc[b];
}

// ---- top-k: one warp per image. Lane t scans classes t, t+32, ... once and keeps its own k best, sorted.
// Then k rounds: the warp finds the best list head with shuffles and the lane that owns it moves to its next entry.
// Order: higher logit first, lower class index first on ties.
constexpr int kMaxTop = 8;

__global__ void topk_fast_kernel(int N, int k, const float* __restrict__ logits, int* __restrict__ out) {
    const int b = blockIdx.x, lane = threadIdx.x;
    const float* row = logits + (long long)b * N;
    float v[kMaxTop + 1];
    int id[kMaxTop + 1];
#pragma unroll
    for (int i = 0; i <= kMaxTop; ++i) { v[i] = -INFINITY; id[i] = N; }
    for (int j = lane; j < N; j += 32) {
        float x = row[j];
        int xi = j;
        for (int i = 0; i < k; ++i)                    // insertion; indices arrive ascending, so strict > keeps the tie rule
            if (x > v[i]) {
                const float tv = v[i]; const int ti = id[i];
                v[i] = x; id[i] = xi;
                x = tv; xi = ti;
            }
    }
    int head = 0;
    for (int r = 0; r < k; ++r) {
        float bv = v[head];
        int bi = id[head];
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, d);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, d);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (bi == id[head] && bi < N) ++head;
        if (lane == 0) out[(long long)b * k + r] = bi;
    }
}

static bool aligned(const void* a, size_t n) { return (reinterpret_cast<uintptr_t>(a) & (n - 1)) == 0; }
#endif

template <typename T>
void launch_normalize_fast(const uint8_t* in, T* out, int B, int H, int W, int C, NormParams np) {
#ifndef CPU_EMULATION
    const long long n = (long long)B * H * W * C;
    if (C == 3 && n % 4 == 0 && aligned(in, 4) && aligned(out, 4 * sizeof(T))) {
        const float3 scale = make_float3(1.f / (255.f * np.std[0]), 1.f / (255.f * np.std[1]), 1.f / (255.f * np.std[2]));
        const float3 shift = make_float3(np.mean[0] / np.std[0], np.mean[1] / np.std[1], np.mean[2] / np.std[2]);
        LAUNCH(normalize_fast_kernel<T>, grid1d(n / 4), dim3(kDefaultBlock), in, out, n / 4, scale, shift);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
    launch_normalize<T>(in, out, B, H, W, C, np);
}

template <typename T>
void launch_maxpool_fast(const PoolParams& p, const T* in, T* out) {
#ifndef CPU_EMULATION
    if (p.C % (16 / sizeof(T)) == 0 && aligned(in, 16) && aligned(out, 16)) {
        const long long n = (long long)p.B * p.OH * p.OW * (p.C / (16 / sizeof(T)));
        LAUNCH(maxpool_fast_kernel<T>, grid1d(n), dim3(kDefaultBlock), p, in, out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
    launch_maxpool<T>(p, in, out);
}

template <typename T>
bool launch_fc_fast(int B, int K, int N, const T* in, const float* Wt, const float* bias, float* out) {
#ifndef CPU_EMULATION
    if (K <= kFcMaxK) {
        LAUNCH(fc_fast_kernel<T>, dim3((N + 255) / 256, (B + kFcImages - 1) / kFcImages), dim3(256), B, K, N, in, Wt, bias, out);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
#endif
    return false;
}

void launch_topk_fast(int B, int N, int k, const float* logits, int* out) {
#ifndef CPU_EMULATION
    if (k <= kMaxTop) {
        LAUNCH(topk_fast_kernel, dim3(B), dim3(32), N, k, logits, out);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
    launch_topk(B, N, k, logits, out);
}

template void launch_normalize_fast<float>(const uint8_t*, float*, int, int, int, int, NormParams);
template void launch_maxpool_fast<float>(const PoolParams&, const float*, float*);
template bool launch_fc_fast<float>(int, int, int, const float*, const float*, const float*, float*);
#ifdef ENABLE_FP16
template void launch_normalize_fast<half>(const uint8_t*, half*, int, int, int, int, NormParams);
template void launch_maxpool_fast<half>(const PoolParams&, const half*, half*);
template bool launch_fc_fast<half>(int, int, int, const half*, const float*, const float*, float*);
#endif
