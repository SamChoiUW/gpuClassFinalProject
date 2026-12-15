// executor.cu - Engine<T> implementation. Host code only; every kernel is reached through the launch_* functions
// declared in kernels.h, so replacing a kernel never requires touching this file. The places you might touch it:
//   * forward_batch(): to fuse ops (e.g. stem conv + maxpool) or to add a new ConvMode
//   * alloc_tensors(): to re-plan buffers (ping-pong instead of one buffer per tensor)
#include "executor.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <type_traits>

#include "kernels.h"
#include "nlohmann/json.hpp"

namespace {

std::vector<char> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    f.seekg(0, std::ios::end);
    std::vector<char> buf((size_t)f.tellg());
    f.seekg(0);
    f.read(buf.data(), (std::streamsize)buf.size());
    return buf;
}

std::string join(const std::string& a, const std::string& b) {
    if (a.empty()) return b;
    char last = a.back();
    return (last == '/' || last == '\\') ? a + b : a + "/" + b;
}

void write_file(const std::string& path, const void* data, size_t bytes) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write((const char*)data, (std::streamsize)bytes);
}

template <typename T> const char* precision_name();
template <> const char* precision_name<float>() { return "fp32"; }
#ifdef ENABLE_FP16
template <> const char* precision_name<half>() { return "fp16"; }
#endif

Epi parse_epi(const std::string& e) {
    if (e == "none") return Epi::None;
    if (e == "relu") return Epi::Relu;
    return Epi::AddRelu;
}

}  // namespace

ConvMode parse_conv_mode(const std::string& s) {
    if (s == "direct") return ConvMode::Direct;
    if (s == "im2col") return ConvMode::Im2col;
    if (s == "igemm_t2") return ConvMode::IgemmT2;
    if (s == "igemm_t3") return ConvMode::IgemmT3;
    if (s == "igemm_t4") return ConvMode::IgemmT4;
    throw std::runtime_error("unknown --conv mode: " + s + " (direct | im2col | igemm_t2 | igemm_t3 | igemm_t4)");
}

// ------------------------------------------------------------------------------------------------ construction
template <typename T>
Engine<T>::Engine(const Manifest& m, const std::string& pack_dir, int batch, ConvMode mode, EngineOptions opt)
    : m_(m), pack_dir_(pack_dir), batch_(batch), mode_(mode), precision_(precision_name<T>()), opt_(opt) {
    if (batch_ < 1) throw std::runtime_error("batch must be >= 1");
    img_bytes_ = (size_t)m_.image_shape[0] * m_.image_shape[1] * m_.image_shape[2];
    upload_weights();
    alloc_tensors();
}

template <typename T>
Engine<T>::~Engine() {
    for (auto& b : bufs_) if (b.d && b.name != "image_u8") cudaFree(b.d);
    if (d_weights_) cudaFree(d_weights_);
    if (d_weights32_) cudaFree(d_weights32_);
    if (d_images_) cudaFree(d_images_);
    if (d_scratch_) cudaFree(d_scratch_);
}

template <typename T>
void Engine<T>::upload_weights() {
    const std::string& file = (precision_ == "fp16") ? m_.weights_fp16 : m_.weights_fp32;
    std::vector<char> blob = read_file(join(pack_dir_, file));
    if (blob.size() != m_.weight_elems * sizeof(T))
        throw std::runtime_error("weights file size does not match manifest.weights.elements");
    std::vector<char> blob32 = precision_ == "fp32" ? blob : read_file(join(pack_dir_, m_.weights_fp32));
    if (blob32.size() != m_.weight_elems * sizeof(float)) throw std::runtime_error("fp32 weights file size does not match the manifest");
    float* w32 = reinterpret_cast<float*>(blob32.data());
    if constexpr (!std::is_same<T, float>::value) {
        T* w16 = reinterpret_cast<T*>(blob.data());
        if (mode_ == ConvMode::IgemmT4 && opt_.fold_stem) fold_normalize(w32);
        if (folded_stem_) {
            const Op& op = *folded_stem_;
            const size_t kdim = op.w_count / op.cout;
            for (int n = 0; n < op.cout; ++n) {
                double s = 0;                                  // the constant part: what a normalized 0 contributes
                for (size_t i = 0; i < kdim; ++i) {
                    T& w = w16[op.w_offset + n * kdim + i];
                    w = from_f32<T>(w32[op.w_offset + n * kdim + i]);
                    s += (double)to_f32(w) * stem_pad_[i % 3];
                }
                w32[op.b_offset + n] = (float)(w32[op.b_offset + n] - s);
            }
        }
    }
    CUDA_CHECK(cudaMalloc(&d_weights_, blob.size()));
    CUDA_CHECK(cudaMemcpy(d_weights_, blob.data(), blob.size(), cudaMemcpyHostToDevice));
    for (const auto& op : m_.ops) {                            // fc weights: [class][k] -> [k][class]
        if (op.type != OpType::FC) continue;
        std::vector<float> src(w32 + op.w_offset, w32 + op.w_offset + op.w_count);
        for (int n = 0; n < op.cout; ++n)
            for (int k = 0; k < op.cin; ++k) w32[op.w_offset + (size_t)k * op.cout + n] = src[(size_t)n * op.cin + k];
    }
    CUDA_CHECK(cudaMalloc(&d_weights32_, blob32.size()));
    CUDA_CHECK(cudaMemcpy(d_weights32_, w32, blob32.size(), cudaMemcpyHostToDevice));
}

// The stem sees x = (u/255 - mean) / std. Write a byte as a = (u - center) / 64, which is exact in fp16 for an integer
// center near 255 mean. Then x = (a - pad) * 64 / (255 std) with pad = (255 mean - center) / 64, so the stem can use
// weights W * 64 / (255 std) and bias - sum(weights * pad), with padding pixels (x = 0) entering as a = pad.
template <typename T>
void Engine<T>::fold_normalize(float* w32) {
    for (size_t i = 0; i + 1 < m_.ops.size(); ++i) {
        const Op &norm = m_.ops[i], &conv = m_.ops[i + 1];
        if (norm.type != OpType::Normalize || conv.type != OpType::Conv || conv.in != norm.out) continue;
        ConvParams p{batch_, conv.in_hw[0], conv.in_hw[1], conv.cin, conv.out_hw[0], conv.out_hw[1], conv.cout, conv.k, conv.stride, conv.pad,
                     parse_epi(conv.epilogue)};
        if (!stem_t4_supports(p)) continue;
        for (int c = 0; c < 3; ++c) {
            stem_center_[c] = (int)std::lround(255.0 * norm.mean[c]);
            stem_pad_[c] = to_f32(from_f32<T>((float)((255.0 * norm.mean[c] - stem_center_[c]) / 64.0)));
        }
        for (size_t e = 0; e < conv.w_count; ++e) w32[conv.w_offset + e] *= 64.f / (255.f * norm.std[e % 3]);
        folded_norm_ = &norm;
        folded_stem_ = &conv;
        return;
    }
}

template <typename T>
void Engine<T>::alloc_tensors() {
    bufs_.resize(m_.tensors.size());
    for (size_t i = 0; i < m_.tensors.size(); ++i) {
        const auto& t = m_.tensors[i];
        Buf& b = bufs_[i];
        b.name = t.name;
        b.elems_per_img = t.elems;
        b.is_int = (t.name == "top5");
        b.is_f32 = (t.name == "logits");
        if (t.name == "image_u8") continue;                    // points into d_images_ per batch
        b.capacity_imgs = (size_t)batch_;                      // logits/top5 are re-sized in load_images()
        size_t bytes = b.elems_per_img * b.capacity_imgs * b.elem_bytes(sizeof(T));
        CUDA_CHECK(cudaMalloc(&b.d, bytes));
    }
    // im2col scratch: the largest A over all convs at this batch size
    scratch_elems_ = 0;
    if (mode_ == ConvMode::Im2col) {
        for (const auto& op : m_.ops) {
            if (op.type != OpType::Conv) continue;
            ConvParams p{batch_, op.in_hw[0], op.in_hw[1], op.cin, op.out_hw[0], op.out_hw[1], op.cout, op.k, op.stride, op.pad, Epi::None};
            scratch_elems_ = std::max(scratch_elems_, im2col_scratch_elems(p));
        }
        CUDA_CHECK(cudaMalloc(&d_scratch_, scratch_elems_ * sizeof(T)));
    }
}

template <typename T>
void Engine<T>::load_images(const std::string& set_name) {
    auto it = m_.image_sets.find(set_name);
    if (it == m_.image_sets.end()) throw std::runtime_error("unknown image set " + set_name);
    const ImageSet& s = it->second;
    std::vector<char> blob = read_file(join(pack_dir_, s.images));
    if (blob.size() != (size_t)s.count * img_bytes_) throw std::runtime_error("image file size mismatch for set " + set_name);
    n_images_ = s.count;
    if (d_images_) cudaFree(d_images_);
    CUDA_CHECK(cudaMalloc(&d_images_, blob.size()));
    CUDA_CHECK(cudaMemcpy(d_images_, blob.data(), blob.size(), cudaMemcpyHostToDevice));
    // logits and top5 hold the whole set so nothing has to leave the device inside the timed region
    for (const char* name : {"logits", "top5"}) {
        Buf& b = bufs_[m_.tensor_index.at(name)];
        size_t need = std::max((size_t)n_images_, (size_t)batch_);
        if (need != b.capacity_imgs) {
            cudaFree(b.d);
            b.capacity_imgs = need;
            CUDA_CHECK(cudaMalloc(&b.d, b.elems_per_img * need * b.elem_bytes(sizeof(T))));
        }
    }
}

// ------------------------------------------------------------------------------------------------ pointers
template <typename T>
T* Engine<T>::tensor_ptr(const std::string& name, int b0) const {
    (void)b0;
    const Buf& b = bufs_[m_.tensor_index.at(name)];
    if (b.is_f32 || b.is_int) throw std::runtime_error(name + " is not a storage-type tensor; use logits_ptr/top5_ptr");
    return (T*)b.d;                                                        // per-batch buffer
}
template <typename T>
float* Engine<T>::logits_ptr(int b0) const {
    const Buf& b = bufs_[m_.tensor_index.at("logits")];
    return (float*)b.d + (size_t)b0 * b.elems_per_img;                     // full-set buffer
}
template <typename T>
int* Engine<T>::top5_ptr(int b0) const {
    const Buf& b = bufs_[m_.tensor_index.at("top5")];
    return (int*)b.d + (size_t)b0 * b.elems_per_img;
}

// ------------------------------------------------------------------------------------------------ forward
template <typename T>
void Engine<T>::forward_batch(int b0, int Bc) {
    const uint8_t* img = d_images_ + (size_t)b0 * img_bytes_;
    for (const auto& op : m_.ops) {
        switch (op.type) {
            case OpType::Normalize: {
                if (&op == folded_norm_ && !opt_.keep_input) break;
                NormParams np;
                for (int i = 0; i < 3; ++i) { np.mean[i] = op.mean[i]; np.std[i] = op.std[i]; }
                if (opt_.fast_ops) launch_normalize_fast<T>(img, tensor_ptr(op.out, b0), Bc, m_.image_shape[0], m_.image_shape[1], m_.image_shape[2], np);
                else launch_normalize<T>(img, tensor_ptr(op.out, b0), Bc, m_.image_shape[0], m_.image_shape[1], m_.image_shape[2], np);
                break;
            }
            case OpType::Conv: {
                ConvParams p{Bc, op.in_hw[0], op.in_hw[1], op.cin, op.out_hw[0], op.out_hw[1], op.cout, op.k, op.stride, op.pad,
                             parse_epi(op.epilogue)};
                const T* w = d_weights_ + op.w_offset;
                const T* bias = d_weights_ + op.b_offset;
                const T* skip = op.skip.empty() ? nullptr : tensor_ptr(op.skip, b0);
                T* out = tensor_ptr(op.out, b0);
                const T* in = tensor_ptr(op.in, b0);
                if constexpr (!std::is_same<T, float>::value) {
                    if (&op == folded_stem_) {
                        launch_stem_t4(p, img, w, d_weights32_ + op.b_offset, stem_center_, stem_pad_, out);
                        break;
                    }
                }
                switch (mode_) {
                    case ConvMode::Direct: launch_conv_direct<T>(p, in, w, bias, skip, out); break;
                    case ConvMode::Im2col: launch_conv_im2col<T>(p, in, w, bias, skip, out, d_scratch_); break;
                    case ConvMode::IgemmT2: launch_conv_igemm_t2<T>(p, in, w, bias, skip, out); break;
                    case ConvMode::IgemmT3: launch_conv_igemm_t3<T>(p, in, w, bias, skip, out); break;
                    case ConvMode::IgemmT4: 
                        // tensor cores take fp16 operands; the fp32 engine runs Tier 3
                        if constexpr (std::is_same<T, float>::value) launch_conv_igemm_t3<T>(p, in, w, bias, skip, out);
                        else launch_conv_igemm_t4(p, in, w, d_weights32_ + op.b_offset, bias, skip, out);
                        break;
                }
                break;
            }
            case OpType::MaxPool: {
                PoolParams p{Bc, op.in_hw[0], op.in_hw[1], op.c, op.out_hw[0], op.out_hw[1], op.k, op.stride, op.pad};
                if (opt_.fast_ops) launch_maxpool_fast<T>(p, tensor_ptr(op.in, b0), tensor_ptr(op.out, b0));
                else launch_maxpool<T>(p, tensor_ptr(op.in, b0), tensor_ptr(op.out, b0));
                break;
            }
            case OpType::AvgPool:
                launch_avgpool<T>(Bc, op.in_hw[0] * op.in_hw[1], op.c, tensor_ptr(op.in, b0), tensor_ptr(op.out, b0));
                break;
            case OpType::FC:
                if (opt_.fast_ops && launch_fc_fast<T>(Bc, op.cin, op.cout, tensor_ptr(op.in, b0), d_weights32_ + op.w_offset,
                                                       d_weights32_ + op.b_offset, logits_ptr(b0))) break;
                launch_fc<T>(Bc, op.cin, op.cout, tensor_ptr(op.in, b0), d_weights_ + op.w_offset, d_weights_ + op.b_offset,
                             logits_ptr(b0));
                break;
            case OpType::TopK:
                if (opt_.fast_ops) launch_topk_fast(Bc, m_.num_classes, op.topk, logits_ptr(b0), top5_ptr(b0));
                else launch_topk(Bc, m_.num_classes, op.topk, logits_ptr(b0), top5_ptr(b0));
                break;
        }
        if (op_events_) {
            cudaEvent_t e;
            CUDA_CHECK(cudaEventCreate(&e));
            CUDA_CHECK(cudaEventRecord(e));
            op_events_->push_back(e);
        }
    }
}

template <typename T>
void Engine<T>::run(int warmup, int iters, TimingResult& tr) {
    if (n_images_ == 0) throw std::runtime_error("load_images() first");
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    tr.device = prop.name;
    tr.precision = precision_;
    tr.conv_mode = mode_ == ConvMode::Direct ? "direct" : mode_ == ConvMode::Im2col ? "im2col" : mode_ == ConvMode::IgemmT2 ? "igemm_t2" : mode_ == ConvMode::IgemmT3 ? "igemm_t3" : "igemm_t4";
    tr.images = n_images_;
    tr.batch = batch_;
    tr.iters = iters;
    tr.warmup = warmup;
#ifdef CPU_EMULATION
    tr.emulation = true;
#endif
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    tr.iter_ms.clear();
    for (int it = 0; it < warmup + iters; ++it) {
        CUDA_CHECK(cudaEventRecord(start));
        for (int b0 = 0; b0 < n_images_; b0 += batch_) forward_batch(b0, std::min(batch_, n_images_ - b0));
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        if (it >= warmup) tr.iter_ms.push_back(ms);
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    std::vector<float> sorted = tr.iter_ms;
    std::sort(sorted.begin(), sorted.end());
    tr.median_ms = sorted.empty() ? 0.f : sorted[sorted.size() / 2];
    tr.images_per_s = tr.median_ms > 0 ? n_images_ / (tr.median_ms / 1000.0) : 0.0;
}

template <typename T>
void Engine<T>::profile_ops(const std::string& outdir, int passes) {
    std::vector<std::vector<float>> per_pass(m_.ops.size());              // op -> ms of each pass
    for (int pass = 0; pass < passes; ++pass) {
        std::vector<cudaEvent_t> ev(1);
        CUDA_CHECK(cudaEventCreate(&ev[0]));
        CUDA_CHECK(cudaEventRecord(ev[0]));
        op_events_ = &ev;
        for (int b0 = 0; b0 < n_images_; b0 += batch_) forward_batch(b0, std::min(batch_, n_images_ - b0));
        op_events_ = nullptr;
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> sum(m_.ops.size(), 0.f);
        for (size_t i = 0; i + 1 < ev.size(); ++i) {
            float ms = 0.f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev[i], ev[i + 1]));
            sum[i % m_.ops.size()] += ms;
        }
        for (auto e : ev) cudaEventDestroy(e);
        for (size_t i = 0; i < sum.size(); ++i) per_pass[i].push_back(sum[i]);
    }
    nlohmann::ordered_json j;
    j["conv_mode"] = mode_ == ConvMode::IgemmT4 ? "igemm_t4" : mode_ == ConvMode::IgemmT3 ? "igemm_t3" : mode_ == ConvMode::IgemmT2 ? "igemm_t2" : mode_ == ConvMode::Im2col ? "im2col" : "direct";
    j["precision"] = precision_;
    j["images"] = n_images_;
    j["batch"] = batch_;
    for (size_t i = 0; i < m_.ops.size(); ++i) {
        std::sort(per_pass[i].begin(), per_pass[i].end());
        j["ms"][m_.ops[i].name] = per_pass[i][per_pass[i].size() / 2];
    }
    std::ofstream f(join(outdir, "layers.json"));
    f << j.dump(1) << "\n";
}

// ------------------------------------------------------------------------------------------------ outputs
template <typename T>
void Engine<T>::write_outputs(const std::string& outdir, const TimingResult& tr) const {
    // logits are fp32 on the device in every build
    const Buf& lb = bufs_[m_.tensor_index.at("logits")];
    std::vector<float> logits((size_t)n_images_ * lb.elems_per_img);
    CUDA_CHECK(cudaMemcpy(logits.data(), lb.d, logits.size() * sizeof(float), cudaMemcpyDeviceToHost));
    write_file(join(outdir, "logits.bin"), logits.data(), logits.size() * sizeof(float));

    const Buf& tb = bufs_[m_.tensor_index.at("top5")];
    std::vector<int> top5((size_t)n_images_ * tb.elems_per_img);
    CUDA_CHECK(cudaMemcpy(top5.data(), tb.d, top5.size() * sizeof(int), cudaMemcpyDeviceToHost));
    write_file(join(outdir, "top5.bin"), top5.data(), top5.size() * sizeof(int));

    nlohmann::json j;
    j["device"] = tr.device;
    j["precision"] = tr.precision;
    j["conv_mode"] = tr.conv_mode;
    j["emulation"] = tr.emulation;
    j["images"] = tr.images;
    j["batch"] = tr.batch;
    j["warmup"] = tr.warmup;
    j["iters"] = tr.iters;
    j["iter_ms"] = tr.iter_ms;
    j["median_ms"] = tr.median_ms;
    j["images_per_s"] = tr.images_per_s;
    std::ofstream f(join(outdir, "timing.json"));
    f << j.dump(1) << "\n";
}

template <typename T>
void Engine<T>::dump(const std::string& outdir) const {
    if (n_images_ > batch_)
        throw std::runtime_error("--dump needs the whole set in one batch: use --batch >= " + std::to_string(n_images_));
    for (const auto& b : bufs_) {
        if (b.name == "image_u8") continue;
        size_t n = (size_t)n_images_ * b.elems_per_img;
        std::string path = join(outdir, b.name + ".bin");
        if (b.is_int) {
            std::vector<int> v(n);
            CUDA_CHECK(cudaMemcpy(v.data(), b.d, n * sizeof(int), cudaMemcpyDeviceToHost));
            write_file(path, v.data(), n * sizeof(int));
        } else if (b.is_f32) {
            std::vector<float> v(n);
            CUDA_CHECK(cudaMemcpy(v.data(), b.d, n * sizeof(float), cudaMemcpyDeviceToHost));
            write_file(path, v.data(), n * sizeof(float));
        } else {
            std::vector<T> raw(n);
            CUDA_CHECK(cudaMemcpy(raw.data(), b.d, n * sizeof(T), cudaMemcpyDeviceToHost));
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = to_f32(raw[i]);
            write_file(path, v.data(), n * sizeof(float));
        }
    }
}

template class Engine<float>;
#ifdef ENABLE_FP16
template class Engine<half>;
#endif
