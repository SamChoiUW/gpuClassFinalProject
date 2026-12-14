// test_igemm.cu - standalone GPU test and timing harness for the Tier 2 kernel in src/kernels/conv_igemm.cu (not part of the engine build;
// submit.py only packages CMakeLists.txt, src/, include/ and third_party/, so this folder is never submitted).
//
// Build (x64 Native Tools prompt, from the folder that contains starter\):
//   nvcc -O3 -std=c++17 -arch=sm_75 -I starter\include starter\tests\test_igemm.cu starter\src\kernels\conv_igemm.cu starter\src\kernels\conv_igemm_t3.cu -o test_igemm.exe
//
// Exact mode (default): integer inputs in {-2..2}, zero tolerance (Lecture 9 "Testing and Verification").
//   Every ResNet-18 conv shape at its real spatial size, plus tail shapes; the per-tap gather (C % 32 == 0) and
//   the per-element gather (the stem; and every shape again with pointers shifted by one float). All partial sums stay below
//   2^24, so every fp32 result is exact whatever the summation order: any difference at all is a bug.
//     test_igemm.exe                   (batch 2)
//     compute-sanitizer --tool memcheck  --error-exitcode 1 test_igemm.exe
//     compute-sanitizer --tool racecheck --error-exitcode 1 test_igemm.exe
//     compute-sanitizer --tool synccheck --error-exitcode 1 test_igemm.exe
//
// Timing mode: random fp32 data, every conv shape class, CUDA-event timing (the T2 row of the tuning matrix).
//     test_igemm.exe --time --batch 64 --iters 20
#include "kernels.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

struct Shape {
    const char* name;
    int H, C, K, k, s, p;   // input H = W, Cin, Cout, kernel, stride, padding
    Epi epi;
    int count;              // how many convs of this shape ResNet-18 has (for the timing total)
};

// The 11 conv shape classes of ResNet-18 at their real sizes (+ the residual-add variant of each 3x3 s1 class).
const Shape kShapes[] = {
    {"stem 7x7 s2 3->64",        224,   3,  64, 7, 2, 3, Epi::Relu,    1},
    {"l1 3x3 s1 64 relu",         56,  64,  64, 3, 1, 1, Epi::Relu,    2},
    {"l1 3x3 s1 64 add_relu",     56,  64,  64, 3, 1, 1, Epi::AddRelu, 2},
    {"l2.0 3x3 s2 64->128",       56,  64, 128, 3, 2, 1, Epi::Relu,    1},
    {"l2 ds 1x1 s2 64->128",      56,  64, 128, 1, 2, 0, Epi::None,    1},
    {"l2 3x3 s1 128 relu",        28, 128, 128, 3, 1, 1, Epi::Relu,    1},
    {"l2 3x3 s1 128 add_relu",    28, 128, 128, 3, 1, 1, Epi::AddRelu, 2},
    {"l3.0 3x3 s2 128->256",      28, 128, 256, 3, 2, 1, Epi::Relu,    1},
    {"l3 ds 1x1 s2 128->256",     28, 128, 256, 1, 2, 0, Epi::None,    1},
    {"l3 3x3 s1 256 relu",        14, 256, 256, 3, 1, 1, Epi::Relu,    1},
    {"l3 3x3 s1 256 add_relu",    14, 256, 256, 3, 1, 1, Epi::AddRelu, 2},
    {"l4.0 3x3 s2 256->512",      14, 256, 512, 3, 2, 1, Epi::Relu,    1},
    {"l4 ds 1x1 s2 256->512",     14, 256, 512, 1, 2, 0, Epi::None,    1},
    {"l4 3x3 s1 512 relu",         7, 512, 512, 3, 1, 1, Epi::Relu,    1},
    {"l4 3x3 s1 512 add_relu",     7, 512, 512, 3, 1, 1, Epi::AddRelu, 2},
};
// Extra shapes for exact mode only: an N that no tiled kernel covers (fc-like, falls back to T2) and odd sizes.
const Shape kTailShapes[] = {
    {"tail: 1x1 512->1000 (fc-like)", 1, 512, 1000, 1, 1, 0, Epi::None,    0},
    {"tail: 3x3 s1 64 on 9x9",        9,  64,   64, 3, 1, 1, Epi::AddRelu, 0},
    {"tail: 7x7 s2 3->64 on 23x23",  23,   3,   64, 7, 2, 3, Epi::Relu,    0},
};

const char* kTiles[] = {"T2", "T3"};

// Launch the kernel a tile name stands for (T2: conv_igemm.cu, T3: conv_igemm_t3.cu).
void launch_named(const char* t, const ConvParams& p, const float* in, const float* w, const float* b, const float* sk, float* out) {
    if (std::strcmp(t, "T3") == 0) launch_conv_igemm_t3<float>(p, in, w, b, sk, out);
    else launch_conv_igemm_t2<float>(p, in, w, b, sk, out);
}

bool tile_legal(const Shape&, const char*) { return true; }   // the T2 and T3 kernels take any shape

ConvParams make_params(const Shape& s, int B) {
    ConvParams p{};
    p.B = B; p.H = p.W = s.H; p.C = s.C; p.K = s.K; p.k = s.k; p.s = s.s; p.p = s.p; p.epi = s.epi;
    p.OH = p.OW = (s.H + 2 * s.p - s.k) / s.s + 1;
    return p;
}

// int64 reference: exact for integer data
void ref_conv(const ConvParams& p, const float* in, const float* w, const float* b, const float* skip, std::vector<float>& out) {
    for (int bb = 0; bb < p.B; ++bb)
        for (int oy = 0; oy < p.OH; ++oy)
            for (int ox = 0; ox < p.OW; ++ox) {
                const size_t o = (((size_t)bb * p.OH + oy) * p.OW + ox) * p.K;
                for (int co = 0; co < p.K; ++co) {
                    long long acc = (long long)b[co];
                    for (int kh = 0; kh < p.k; ++kh) {
                        const int iy = oy * p.s + kh - p.p;
                        if (iy < 0 || iy >= p.H) continue;
                        for (int kw = 0; kw < p.k; ++kw) {
                            const int ix = ox * p.s + kw - p.p;
                            if (ix < 0 || ix >= p.W) continue;
                            const float* ip = in + (((size_t)bb * p.H + iy) * p.W + ix) * p.C;
                            const float* wp = w + (((size_t)co * p.k + kh) * p.k + kw) * p.C;
                            for (int ci = 0; ci < p.C; ++ci) acc += (long long)ip[ci] * (long long)wp[ci];
                        }
                    }
                    if (p.epi == Epi::AddRelu) acc += (long long)skip[o + co];
                    if (p.epi != Epi::None && acc < 0) acc = 0;
                    out[o + co] = (float)acc;
                }
            }
}

struct DevBuf {
    float* p = nullptr;
    explicit DevBuf(size_t n) { CUDA_CHECK(cudaMalloc(&p, n * sizeof(float))); }
    ~DevBuf() { cudaFree(p); }
};

int run_exact(int B) {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> U(-2, 2);
    std::vector<Shape> shapes(std::begin(kShapes), std::end(kShapes));
    shapes.insert(shapes.end(), std::begin(kTailShapes), std::end(kTailShapes));
    int runs = 0, fails = 0;
    std::printf("exact mode, batch %d: integer data in {-2..2}, zero tolerance\n\n", B);
    for (const Shape& s : shapes) {
        const ConvParams p = make_params(s, B);
        const size_t nin = (size_t)p.B * p.H * p.W * p.C, nw = (size_t)p.K * p.k * p.k * p.C;
        const size_t nout = (size_t)p.B * p.OH * p.OW * p.K;
        // +1 float of slack on every array: the misaligned run starts each one at offset 1
        std::vector<float> in(nin + 1), w(nw + 1), b(p.K + 1), sk(nout + 1), ref(nout), got(nout);
        for (auto* v : {&in, &w, &b, &sk}) for (float& x : *v) x = (float)U(rng);
        DevBuf din(nin + 1), dw(nw + 1), db(p.K + 1), dsk(nout + 1), dout(nout + 1);
        CUDA_CHECK(cudaMemcpy(din.p, in.data(), in.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw.p, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(db.p, b.data(), b.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dsk.p, sk.data(), sk.size() * 4, cudaMemcpyHostToDevice));
        for (int mis = 0; mis < 2; ++mis) {
            ref_conv(p, in.data() + mis, w.data() + mis, b.data() + mis, sk.data() + mis, ref);
            for (const char* t : kTiles) {
                if (!tile_legal(s, t)) continue;
                CUDA_CHECK(cudaMemset(dout.p, 0xFF, (nout + 1) * 4));   // NaN pattern: unwritten outputs fail
                const float* skp = p.epi == Epi::AddRelu ? dsk.p + mis : nullptr;
                launch_named(t, p, din.p + mis, dw.p + mis, db.p + mis, skp, dout.p + mis);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(got.data(), dout.p + mis, nout * 4, cudaMemcpyDeviceToHost));
                size_t bad = 0, first = 0;
                for (size_t i = 0; i < nout; ++i)
                    if (!(got[i] == ref[i])) { if (!bad) first = i; ++bad; }
                ++runs;
                fails += bad != 0;
                const bool vec = !mis && (std::strcmp(t, "T3") == 0 ? p.C % 4 == 0 : p.C % 32 == 0);   // T3: 128-bit loads need C % 4 and aligned pointers
                std::printf("%-32s M=%-7lld tile %-2s %-8s %s", s.name, (long long)p.B * p.OH * p.OW, t,
                            vec ? "vectorised" : "scalar", bad ? "FAIL" : "PASS");
                if (bad) std::printf("  (%zu wrong; first at %zu: got %g, want %g)", bad, first, got[first], ref[first]);
                std::printf("\n");
            }
        }
    }
    std::printf("\n%d runs, %d failed\n", runs, fails);
    return fails ? 1 : 0;
}

int run_timing(int B, int iters) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    std::printf("timing mode, batch %d, %d iterations per measurement (ms per launch; GFLOP/s = 2*M*N*K / time)\n\n", B, iters);
    std::printf("%-26s %8s %4s %5s |", "shape", "M", "N", "K");
    for (const char* t : kTiles) std::printf(" %13s", t);
    std::printf("\n");
    double total_auto = 0, total_best = 0, total_t[2] = {0, 0};
    for (const Shape& s : kShapes) {
        const ConvParams p = make_params(s, B);
        const long long M = (long long)p.B * p.OH * p.OW;
        const int Kd = p.k * p.k * p.C;
        const size_t nin = (size_t)p.B * p.H * p.W * p.C, nw = (size_t)p.K * Kd, nout = (size_t)M * p.K;
        std::vector<float> h(std::max(std::max(nin, nw), nout));
        DevBuf din(nin), dw(nw), db(p.K), dsk(nout), dout(nout);
        for (auto [d, n] : {std::pair<float*, size_t>{din.p, nin}, {dw.p, nw}, {db.p, (size_t)p.K}, {dsk.p, nout}}) {
            for (size_t i = 0; i < n; ++i) h[i] = U(rng);
            CUDA_CHECK(cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice));
        }
        const double flop = 2.0 * M * p.K * Kd;
        std::printf("%-26s %8lld %4d %5d |", s.name, M, p.K, Kd);
        double best = 1e30, autot = 0;
        const char* bestname = "";
        const std::string autoname = "T2";
        int ti = 0;
        for (const char* t : kTiles) {
            if (!tile_legal(s, t)) { std::printf(" %13s", "-"); continue; }
            const float* skp = p.epi == Epi::AddRelu ? dsk.p : nullptr;
            for (int i = 0; i < 3; ++i) launch_named(t, p, din.p, dw.p, db.p, skp, dout.p);   // warm-up
            CUDA_CHECK(cudaEventRecord(e0));
            for (int i = 0; i < iters; ++i) launch_named(t, p, din.p, dw.p, db.p, skp, dout.p);
            CUDA_CHECK(cudaEventRecord(e1));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
            ms /= iters;
            std::printf(" %6.3f/%6.0f", ms, flop / (ms * 1e6));
            if (ms < best) { best = ms; bestname = t; }
            if (autoname == t) autot = ms;
            total_t[ti++] += ms * s.count;
        }
        std::printf("\n");
        (void)bestname;
        total_auto += autot * s.count;
        total_best += best * s.count;
    }
    std::printf("\nall 20 convs (counted with multiplicity): T2 %.3f ms, T3 %.3f ms\n", total_t[0], total_t[1]);
    (void)total_auto;
    (void)total_best;
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool timing = false;
    int B = -1, iters = 20;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--time") timing = true;
        else if (a == "--batch" && i + 1 < argc) B = std::atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else { std::printf("usage: test_igemm [--time] [--batch B] [--iters N]\n"); return 2; }
    }
    if (B <= 0) B = timing ? 64 : 2;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) std::printf("device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    return timing ? run_timing(B, iters) : run_exact(B);
}
