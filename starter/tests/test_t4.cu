// test_t4.cu - exact test of the Tier 4 tensor-core kernels (not part of the engine build; submit.py does not package tests/).
//
//   nvcc -O3 -std=c++17 -arch=sm_75 -DENABLE_FP16=1 --expt-relaxed-constexpr -I starter\include starter\tests\test_t4.cu
//        starter\src\kernels\conv_igemm_t4.cu starter\src\kernels\conv_igemm_t3.cu -o test_t4.exe
//
// Integer inputs in {-2..2}, zero tolerance: every sum stays far below 2^24, so the fp32 accumulation is exact whatever
// the order, and the only rounding is the final store to fp16, which the reference applies too. Any difference is a bug.
// Every conv shape of ResNet-18, every tile configuration, batches that end inside a tile.
//     test_t4.exe
//     compute-sanitizer --tool memcheck --error-exitcode 1 test_t4.exe
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "kernels.h"

struct Shape { const char* name; int H, C, K, k, s, p; Epi epi; };
static const Shape kShapes[] = {
    {"l1 3x3 s1 64", 56, 64, 64, 3, 1, 1, Epi::AddRelu},    {"l2.0 3x3 s2 64->128", 56, 64, 128, 3, 2, 1, Epi::Relu},
    {"l2 ds 1x1 s2", 56, 64, 128, 1, 2, 0, Epi::None},      {"l2 3x3 s1 128", 28, 128, 128, 3, 1, 1, Epi::AddRelu},
    {"l3.0 3x3 s2 128->256", 28, 128, 256, 3, 2, 1, Epi::Relu}, {"l3 ds 1x1 s2", 28, 128, 256, 1, 2, 0, Epi::None},
    {"l3 3x3 s1 256", 14, 256, 256, 3, 1, 1, Epi::AddRelu}, {"l4.0 3x3 s2 256->512", 14, 256, 512, 3, 2, 1, Epi::Relu},
    {"l4 ds 1x1 s2", 14, 256, 512, 1, 2, 0, Epi::None},     {"l4 3x3 s1 512", 7, 512, 512, 3, 1, 1, Epi::AddRelu},
    {"l4 3x3 s1 512 relu", 7, 512, 512, 3, 1, 1, Epi::Relu},
};

template <typename T> struct Dev {
    T* p = nullptr;
    explicit Dev(const std::vector<T>& v) {
        CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(T)));
        CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Dev() { cudaFree(p); }
};

static int check(const char* name, int B, const std::vector<float>& ref, const half* d, const char* how) {
    std::vector<half> got(ref.size());
    CUDA_CHECK(cudaMemcpy(got.data(), d, got.size() * sizeof(half), cudaMemcpyDeviceToHost));
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < ref.size(); ++i)
        if (!(__half2float(got[i]) == __half2float(__float2half(ref[i])))) { if (!bad) first = i; ++bad; }
    std::printf("%-22s batch %-3d %-6s %s", name, B, how, bad ? "FAIL" : "PASS");
    if (bad) std::printf("  %zu wrong, first at %zu: got %g want %g", bad, first, __half2float(got[first]), ref[first]);
    std::printf("\n");
    return bad != 0;
}

int main() {
    std::mt19937 rng(1);
    std::uniform_int_distribution<int> U(-2, 2), B8(0, 255);
    int fails = 0, runs = 0;
    for (const Shape& s : kShapes)
        for (int B : {1, 3, 5}) {
            ConvParams p{B, s.H, s.H, s.C, s.H / s.s, s.H / s.s, s.K, s.k, s.s, s.p, s.epi};
            const size_t Kd = (size_t)s.k * s.k * s.C, M = (size_t)B * p.OH * p.OW;
            std::vector<half> in((size_t)B * s.H * s.H * s.C), w(s.K * Kd), sk(M * s.K), b16(s.K);
            std::vector<float> b(s.K), ref(M * s.K);
            for (auto* v : {&in, &w, &sk}) for (half& x : *v) x = __float2half((float)U(rng));
            for (int n = 0; n < s.K; ++n) { b[n] = (float)U(rng); b16[n] = __float2half(b[n]); }
            std::vector<int> ii(in.size()), wi(w.size());
            for (size_t i = 0; i < in.size(); ++i) ii[i] = (int)__half2float(in[i]);
            for (size_t i = 0; i < w.size(); ++i) wi[i] = (int)__half2float(w[i]);
            for (size_t m = 0; m < M; ++m)
                for (int n = 0; n < s.K; ++n) {
                    const int ox = m % p.OW, oy = m / p.OW % p.OH, bb = (int)(m / (p.OW * p.OH));
                    long long a = (long long)b[n];
                    for (int kh = 0; kh < s.k; ++kh)
                        for (int kw = 0; kw < s.k; ++kw) {
                            const int iy = oy * s.s - s.p + kh, ix = ox * s.s - s.p + kw;
                            if (iy < 0 || iy >= s.H || ix < 0 || ix >= s.H) continue;
                            const int* x = &ii[(((size_t)bb * s.H + iy) * s.H + ix) * s.C];
                            const int* y = &wi[n * Kd + (kh * s.k + kw) * s.C];
                            for (int c = 0; c < s.C; ++c) a += x[c] * y[c];
                        }
                    if (s.epi == Epi::AddRelu) a += (long long)__half2float(sk[m * s.K + n]);
                    if (s.epi != Epi::None && a < 0) a = 0;
                    ref[m * s.K + n] = (float)a;
                }
            Dev<half> di(in), dw(w), ds(sk), db16(b16), dout(std::vector<half>(ref.size()));
            Dev<float> db(b);
            for (int cfg = -1; cfg < 4; ++cfg) {
                CUDA_CHECK(cudaMemset(dout.p, 0xFF, ref.size() * sizeof(half)));   // NaN: an unwritten output fails
                set_t4_config(cfg);
                launch_conv_igemm_t4(p, di.p, dw.p, db.p, db16.p, s.epi == Epi::AddRelu ? ds.p : nullptr, dout.p);
                const std::string how = "cfg " + std::to_string(cfg);
                fails += check(s.name, B, ref, dout.p, how.c_str());
                ++runs;
            }
        }
    // stem: bytes 64 * {-2..2} + center, so (u - center) / 64 is an integer; padding value 1
    for (int B : {1, 3}) {
        ConvParams p{B, 224, 224, 3, 112, 112, 64, 7, 2, 3, Epi::Relu};
        const int center[3] = {128, 128, 128};
        const float pad[3] = {1.f, 1.f, 1.f};
        std::vector<uint8_t> img((size_t)B * 224 * 224 * 3);
        std::vector<half> w(64 * 147);
        std::vector<float> b(64), ref((size_t)B * 112 * 112 * 64);
        for (auto& u : img) u = (uint8_t)(128 + 64 * std::uniform_int_distribution<int>(-2, 1)(rng));
        for (auto& x : w) x = __float2half((float)U(rng));
        for (auto& x : b) x = (float)U(rng);
        for (size_t m = 0; m < ref.size() / 64; ++m)
            for (int n = 0; n < 64; ++n) {
                const int ox = m % 112, oy = m / 112 % 112, bb = (int)(m / 12544);
                int a = (int)b[n];
                for (int kh = 0; kh < 7; ++kh)
                    for (int kw = 0; kw < 7; ++kw)
                        for (int c = 0; c < 3; ++c) {
                            const int iy = oy * 2 - 3 + kh, ix = ox * 2 - 3 + kw;
                            const bool in_img = iy >= 0 && iy < 224 && ix >= 0 && ix < 224;
                            const int x = in_img ? ((int)img[(((size_t)bb * 224 + iy) * 224 + ix) * 3 + c] - 128) / 64 : 1;
                            a += x * (int)__half2float(w[n * 147 + (kh * 7 + kw) * 3 + c]);
                        }
                ref[m * 64 + n] = a > 0 ? (float)a : 0.f;
            }
        Dev<uint8_t> di(img);
        Dev<half> dw(w), dout(std::vector<half>(ref.size()));
        Dev<float> db(b);
        CUDA_CHECK(cudaMemset(dout.p, 0xFF, ref.size() * sizeof(half)));
        launch_stem_t4(p, di.p, dw.p, db.p, center, pad, dout.p);
        fails += check("stem 7x7 s2 (uint8)", B, ref, dout.p, "-");
        ++runs;
    }
    std::printf("\n%d runs, %d failed\n", runs, fails);
    return fails != 0;
}
