// MiniMax-H3 20B DiT inference engine for 2x Ascend 310P3 (CANN 9.2.0).
//
// Numerical stability note (exact zero-overhead residual scaling):
// MiniMax-H3's residual stream x and late-block mlp.fc2 outputs exhibit
// massive activations up to ~6.8e5 (block 49), exceeding FP16 max (65504).
// We store the residual stream scaled by inv_s = 1/256 (exact power of two):
//   - Initial packed sequence h is divided by 256 before Block 0.
//   - attn.out_proj and mlp.fc2 weight_scale are multiplied by inv_s (with 32x V compensation on out_proj)
//     once at upload time (in FP32), so QMM_V4 outputs op*inv_s and fc2*inv_s directly in FP16.
//   - h3_gated_residual computes x*inv_s + (y*inv_s)*gate = (x + y*gate)*inv_s
//     with unmodified mod_table.
//   - h3_adaln_modulate receives eps_scaled = eps * inv_s^2, so RMSNorm is
//     mathematically invariant to inv_s and produces unscaled 1.0x activations
//     for attention, MLP, and final_layer.

#include "h3_dit.h"

#include "acl_env.h"
#include "attention.h"
#include "h3_kernels.h"
#include "linear_nz.h"
#include "op_cache.h"
#include "p2p_comm.h"
#include "weight_loader.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace h3 {

// Exact power-of-two FP16 dynamic-range scales (zero mantissa loss, zero runtime overhead):
// 1) Residual stream scaled by 1/256 -> extends FP16 headroom from 65,504 to 16,769,024.
// 2) DiT Q/K norm weights pre-scaled by 1/4 with attention scale = 16/sqrt(128) = sqrt(2),
//    reducing raw Q@K^T inside PFA_V3(innerPrecise=1) by 16x (eliminates blk 48-49 QK FP16 Inf/NaN).
// 3) DiT V slice of qkv_proj scaled by 1/32 (compensated by 32x on out_proj),
//    reducing V and PFA_V3 unnormalized sum(exp)*V accumulator by 32x (eliminates blk 46-49 V Inf/NaN).
static constexpr float kResidualScale = 256.0f;
static constexpr float kInvResidualScale = 1.0f / kResidualScale;
static constexpr float kScaledNormEps = kNormEps * kInvResidualScale * kInvResidualScale;
static constexpr float kQKPreScale = 0.25f;
static constexpr double kAttnScaleScaled = (1.0 / (double(kQKPreScale) * double(kQKPreScale))) / 11.313708498984761; // 16 / sqrt(128)
static constexpr float kVScale = 32.0f;
static constexpr float kInvVScale = 1.0f / kVScale;
static constexpr float kOutProjScale = kVScale * kInvResidualScale; // 32 / 256 = 1/8

double time_shift_sigma(double sigma, double from_shift, double to_shift) {
    if (sigma <= 0.0) return 0.0;
    if (sigma >= 1.0) return 1.0;
    double base = sigma / (from_shift + sigma * (1.0 - from_shift));
    return to_shift * base / (1.0 + (to_shift - 1.0) * base);
}

std::vector<double> build_shifted_sigmas(int32_t steps, double shift) {
    std::vector<double> g;
    g.reserve((size_t)steps + 1);
    for (int32_t i = 0; i <= steps; ++i) {
        double q = (double)(steps - i) / (double)steps;
        g.push_back(time_shift_sigma(q, 1.0, shift));
    }
    return g;
}

namespace {

// Exact IEEE-754 FP32 -> FP16 round-to-nearest-even (preserves NaN/Inf, clamps finite overflow to ±65504).
inline uint16_t f32_to_f16_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp == 128) {
        if (mant != 0) return (uint16_t)(sign | 0x7E00u);  // preserve NaN
        return (uint16_t)(sign | 0x7C00u);                 // preserve ±Inf
    }
    if (exp > 15) return (uint16_t)(sign | 0x7BFFu);       // clamp overflow to ±65504
    if (exp < -14) {
        if (exp < -25) return (uint16_t)sign;
        mant |= 0x800000u;
        int32_t shift = -1 - exp;  // in [14..24]
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t sub = mant >> shift;
        if (rem > round_bit || (rem == round_bit && (sub & 1u))) sub++;
        return (uint16_t)(sign | sub);
    }
    uint32_t h_exp = (uint32_t)(exp + 15);
    uint32_t h_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        h_mant++;
        if (h_mant == 0x400u) {
            h_mant = 0;
            h_exp++;
            if (h_exp >= 31u) return (uint16_t)(sign | 0x7BFFu);
        }
    }
    return (uint16_t)(sign | (h_exp << 10) | h_mant);
}

inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            float val = std::ldexp((float)mant, -24);
            return (h & 0x8000u) ? -val : val;
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

// Precomputed 65536-entry FP16 -> FP32 LUT for fast host AdaLN matmul & unpack.
const float* f16_lut() {
    static const std::vector<float> lut = [] {
        std::vector<float> t(65536);
        for (uint32_t i = 0; i < 65536; ++i) t[i] = f16_to_f32((uint16_t)i);
        return t;
    }();
    return lut.data();
}

void write_f32_file(const std::string& path, const float* data, size_t count) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("failed to open dump file: " + path);
    if (count > 0 && std::fwrite(data, sizeof(float), count, f) != count) {
        std::fclose(f);
        throw std::runtime_error("failed to write dump file: " + path);
    }
    std::fclose(f);
}

// ---------- PackedLayout math (host, FP64, ComfyUI-exact) ----------
std::vector<double> axis_from_sqrt_area(int32_t dim, int32_t patch, double sqrt_area) {
    double ratio = (double)dim / sqrt_area;
    int32_t n = dim / patch;
    std::vector<double> out(n);
    for (int32_t i = 0; i < n; ++i) {
        out[i] = (i * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0;
    }
    return out;
}

struct FrameGrid {
    std::vector<std::array<double, 2>> frame;
    std::vector<double> w_grid;
};

FrameGrid frame_grid(int32_t h, int32_t w) {
    double area = std::sqrt((double)h * (double)w);
    auto hh = axis_from_sqrt_area(h, 2, area);
    auto ww = axis_from_sqrt_area(w, 2, area);
    FrameGrid fg;
    fg.w_grid = ww;
    fg.frame.reserve(hh.size() * ww.size());
    for (double a : hh) {
        for (double b : ww) fg.frame.push_back({a, b});
    }
    return fg;
}

std::vector<double> video_t_spans(int32_t n) {
    std::vector<double> s(n);
    for (int32_t k = 0; k < n; ++k) s[k] = kFrameRescale * kFramePerToken[k % 5];
    return s;
}

std::vector<double> video_t_grid(int32_t n, double origin) {
    auto spans = video_t_spans(n);
    std::vector<double> out(n);
    double acc = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        out[i] = origin + acc;
        if (i + 1 < n) acc += spans[i];
    }
    return out;
}

void append_audio_grid(std::vector<double>& pos, double cursor, int32_t t,
                       double w_low, double w_high) {
    size_t base = pos.size();
    pos.resize(base + (size_t)t * 2 * 3, 0.0);
    for (int32_t i = 0; i < t; ++i) {
        pos[base + (size_t)i * 3 + 0] = cursor + (double)i;
        pos[base + (size_t)i * 3 + 2] = w_low;
        pos[base + (size_t)(t + i) * 3 + 0] = cursor + (double)i;
        pos[base + (size_t)(t + i) * 3 + 2] = w_high;
    }
}

void append_video_grid(std::vector<double>& pos, int32_t vt,
                       const FrameGrid& frame, double cursor) {
    auto tg = video_t_grid(vt, cursor);
    for (int32_t i = 0; i < vt; ++i) {
        for (const auto& fr : frame.frame) {
            pos.push_back(tg[i]);
            pos.push_back(fr[0]);
            pos.push_back(fr[1]);
        }
    }
}

int32_t seg_tag_of(const std::string& kind) {
    if (kind == "text") return 1;
    if (kind == "audio" || kind == "cond_audio" || kind == "ref_audio") return 2;
    return 0;  // video / cond / ref_img
}

// patchify [C, T, H, W] -> rows [T * (H/2) * (W/2), C * 4]
std::vector<float> patchify_video(const float* src, int32_t C, int32_t T, int32_t H, int32_t W) {
    int32_t h = H / 2, w = W / 2;
    std::vector<float> out((size_t)T * h * w * C * 4);
    for (int32_t ti = 0; ti < T; ++ti) {
        for (int32_t hi = 0; hi < h; ++hi) {
            for (int32_t wi = 0; wi < w; ++wi) {
                size_t row = ((size_t)ti * h + hi) * w + wi;
                float* dst = out.data() + row * (size_t)C * 4;
                for (int32_t c = 0; c < C; ++c) {
                    const float* base = src + ((size_t)c * T + ti) * H * W;
                    dst[(size_t)c * 4 + 0] = base[(size_t)(hi * 2 + 0) * W + (wi * 2 + 0)];
                    dst[(size_t)c * 4 + 1] = base[(size_t)(hi * 2 + 0) * W + (wi * 2 + 1)];
                    dst[(size_t)c * 4 + 2] = base[(size_t)(hi * 2 + 1) * W + (wi * 2 + 0)];
                    dst[(size_t)c * 4 + 3] = base[(size_t)(hi * 2 + 1) * W + (wi * 2 + 1)];
                }
            }
        }
    }
    return out;
}

// unpatchify rows [t * h * w, C * 4] -> [C, t, h*2, w*2]
void unpatchify_video(const float* rows, int32_t t, int32_t h, int32_t w,
                      int32_t C, float* dst, bool negate) {
    int32_t H = h * 2, W = w * 2;
    float s = negate ? -1.0f : 1.0f;
    for (int32_t ti = 0; ti < t; ++ti) {
        for (int32_t hi = 0; hi < h; ++hi) {
            for (int32_t wi = 0; wi < w; ++wi) {
                size_t row = ((size_t)ti * h + hi) * w + wi;
                const float* src = rows + row * (size_t)C * 4;
                for (int32_t c = 0; c < C; ++c) {
                    float* base = dst + ((size_t)c * t + ti) * H * W;
                    base[(size_t)(hi * 2 + 0) * W + (wi * 2 + 0)] = s * src[(size_t)c * 4 + 0];
                    base[(size_t)(hi * 2 + 0) * W + (wi * 2 + 1)] = s * src[(size_t)c * 4 + 1];
                    base[(size_t)(hi * 2 + 1) * W + (wi * 2 + 0)] = s * src[(size_t)c * 4 + 2];
                    base[(size_t)(hi * 2 + 1) * W + (wi * 2 + 1)] = s * src[(size_t)c * 4 + 3];
                }
            }
        }
    }
}

// [C, 2, T] -> [2*T, C] channel-major stereo rows
std::vector<float> pack_audio_rows(const float* src, int32_t C, int32_t T) {
    std::vector<float> out((size_t)2 * T * C);
    for (int32_t ch = 0; ch < 2; ++ch) {
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t c = 0; c < C; ++c) {
                out[((size_t)ch * T + t) * C + c] = src[((size_t)c * 2 + ch) * T + t];
            }
        }
    }
    return out;
}

void unpack_audio_rows(const float* rows, int32_t C, int32_t T, float* dst, bool negate) {
    float s = negate ? -1.0f : 1.0f;
    for (int32_t ch = 0; ch < 2; ++ch) {
        for (int32_t t = 0; t < T; ++t) {
            for (int32_t c = 0; c < C; ++c) {
                dst[((size_t)c * 2 + ch) * T + t] = s * rows[((size_t)ch * T + t) * C + c];
            }
        }
    }
}

// Host FP32 AdaLN projection: [Nt, 8] @ [N, 8]^T + bias[N] -> [Nt, N] FP16.
// Exact FP32 accumulation (matching ComfyUI adaln_dtype=torch.float32).
void compute_adaln_mod_f16(const float* t_emb, int32_t Nt,
                           const uint16_t* w_f16, const uint16_t* b_f16,
                           int32_t N, uint16_t* out_f16) {
    const float* lut = f16_lut();
    for (int32_t n = 0; n < N; ++n) {
        const uint16_t* wr = w_f16 + (size_t)n * 8;
        float w0 = lut[wr[0]], w1 = lut[wr[1]], w2 = lut[wr[2]], w3 = lut[wr[3]];
        float w4 = lut[wr[4]], w5 = lut[wr[5]], w6 = lut[wr[6]], w7 = lut[wr[7]];
        float b = lut[b_f16[n]];
        for (int32_t m = 0; m < Nt; ++m) {
            const float* t = t_emb + (size_t)m * 8;
            float acc = b
                + t[0] * w0 + t[1] * w1 + t[2] * w2 + t[3] * w3
                + t[4] * w4 + t[5] * w5 + t[6] * w6 + t[7] * w7;
            out_f16[(size_t)m * N + n] = f32_to_f16_bits(acc);
        }
    }
}

} // namespace

PackedLayout PackedLayout::build(int32_t text_len, int32_t latent_t, int32_t latent_h,
                                 int32_t latent_w, int32_t audio_t,
                                 const std::vector<RefBlock>& refs) {
    PackedLayout L;
    L.text_len = text_len;
    L.latent_t = latent_t;
    L.latent_h = latent_h;
    L.latent_w = latent_w;
    L.audio_t = audio_t;

    auto frame = frame_grid(latent_h, latent_w);
    int32_t frame_rows = (int32_t)frame.frame.size();

    struct SegSpec { std::string kind; int32_t n; };
    std::vector<SegSpec> specs{{"text", text_len}};
    std::vector<double> pos;
    pos.reserve((size_t)(text_len + latent_t * frame_rows + audio_t * 2) * 3);
    for (int32_t i = 0; i < text_len; ++i) {
        pos.push_back((double)i);
        pos.push_back(0.0);
        pos.push_back(0.0);
    }

    double target_w_low = frame.w_grid.front();
    double target_w_high = frame.w_grid.back();
    int32_t row = text_len;

    // ComfyUI model.py:440 — refs always start at cursor = float(text_len).
    double cursor = (double)text_len;
    for (const auto& blk : refs) {
        if (blk.kind == RefKind::kImage) {
            auto fg = frame_grid(blk.latent_h, blk.latent_w);
            int32_t n = (int32_t)fg.frame.size();
            specs.push_back({"ref_img", n});
            size_t base = pos.size();
            pos.resize(base + (size_t)n * 3);
            for (int32_t i = 0; i < n; ++i) {
                pos[base + (size_t)i * 3 + 0] = cursor;
                pos[base + (size_t)i * 3 + 1] = fg.frame[i][0];
                pos[base + (size_t)i * 3 + 2] = fg.frame[i][1];
            }
            for (int32_t i = 0; i < n; ++i) L.img_pos.push_back(row + i);
            L.img_update.insert(L.img_update.end(), (size_t)n, 0);
            row += n;
            cursor += 1.0;
        } else if (blk.kind == RefKind::kAudio) {
            if (blk.ref_audio_t > 0) {
                int32_t n = blk.ref_audio_t * 2;
                specs.push_back({"ref_audio", n});
                append_audio_grid(pos, cursor, blk.ref_audio_t, target_w_low, target_w_high);
                for (int32_t i = 0; i < n; ++i) L.audio_pos.push_back(row + i);
                L.audio_update.insert(L.audio_update.end(), (size_t)n, 0);
                row += n;
            }
            cursor += (double)blk.ref_audio_t;
        } else {
            // kVideo / kVideoAudio: ref_audio immediately before ref_img at same cursor.
            auto fg = frame_grid(blk.latent_h, blk.latent_w);
            if (blk.ref_audio_t > 0) {
                int32_t na = blk.ref_audio_t * 2;
                specs.push_back({"ref_audio", na});
                append_audio_grid(pos, cursor, blk.ref_audio_t, fg.w_grid.front(), fg.w_grid.back());
                for (int32_t i = 0; i < na; ++i) L.audio_pos.push_back(row + i);
                L.audio_update.insert(L.audio_update.end(), (size_t)na, 0);
                row += na;
            }
            int32_t nv = blk.latent_t * (int32_t)fg.frame.size();
            specs.push_back({"ref_img", nv});
            append_video_grid(pos, blk.latent_t, fg, cursor);
            for (int32_t i = 0; i < nv; ++i) L.img_pos.push_back(row + i);
            L.img_update.insert(L.img_update.end(), (size_t)nv, 0);
            row += nv;
            double vspan = 0.0;
            for (double v : video_t_spans(blk.latent_t)) vspan += v;
            cursor += std::max((double)blk.ref_audio_t, vspan);
        }
    }

    if (audio_t > 0) {
        int32_t na = audio_t * 2;
        specs.push_back({"audio", na});
        append_audio_grid(pos, cursor, audio_t, target_w_low, target_w_high);
        for (int32_t i = 0; i < na; ++i) L.audio_pos.push_back(row + i);
        L.audio_update.insert(L.audio_update.end(), (size_t)na, 1);
        row += na;
    }

    int32_t n_video = latent_t * frame_rows;
    specs.push_back({"video", n_video});
    append_video_grid(pos, latent_t, frame, cursor);
    for (int32_t i = 0; i < n_video; ++i) L.img_pos.push_back(row + i);
    L.img_update.insert(L.img_update.end(), (size_t)n_video, 1);
    row += n_video;

    L.seq_len = row;
    L.position_ids = std::move(pos);
    int32_t off = 0;
    for (const auto& sp : specs) {
        Segment s;
        s.start = off;
        s.stop = off + sp.n;
        s.kind = sp.kind;
        s.kind_tag = seg_tag_of(sp.kind);
        L.segments.push_back(s);
        off += sp.n;
    }
    return L;
}

// Persistent 2-die worker pool: eliminates per-block std::thread spawn/join overhead
// across all 50 DiT layers and parallelizes weight/LoRA H2D uploads across both dies.
class DieWorkerPool {
public:
    DieWorkerPool() = default;
    ~DieWorkerPool() { stop(); }

    DieWorkerPool(const DieWorkerPool&) = delete;
    DieWorkerPool& operator=(const DieWorkerPool&) = delete;

    void start() {
        std::lock_guard<std::mutex> lk(mu_);
        if (started_) return;
        stop_ = false;
        started_ = true;
        for (int i = 0; i < 2; ++i) {
            workers_[i] = std::thread([this, i]() { loop(i); });
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!started_) return;
            stop_ = true;
            gen_++;
        }
        cv_start_.notify_all();
        for (int i = 0; i < 2; ++i) {
            if (workers_[i].joinable()) workers_[i].join();
        }
        std::lock_guard<std::mutex> lk(mu_);
        started_ = false;
        stop_ = false;
    }

    void run_both(const std::function<void()>& fn0, const std::function<void()>& fn1) {
        if (!started_) start();
        {
            std::lock_guard<std::mutex> lk(mu_);
            tasks_[0] = &fn0;
            tasks_[1] = &fn1;
            errs_[0] = nullptr;
            errs_[1] = nullptr;
            done_count_ = 0;
            gen_++;
        }
        cv_start_.notify_all();
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this]() { return done_count_ == 2; });
            tasks_[0] = nullptr;
            tasks_[1] = nullptr;
        }
        if (errs_[0]) std::rethrow_exception(errs_[0]);
        if (errs_[1]) std::rethrow_exception(errs_[1]);
    }

private:
    void loop(int idx) {
        uint64_t my_gen = 0;
        for (;;) {
            const std::function<void()>* fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [this, my_gen]() { return gen_ != my_gen; });
                if (stop_) return;
                my_gen = gen_;
                fn = tasks_[idx];
            }
            std::exception_ptr ep = nullptr;
            try {
                if (fn) (*fn)();
            } catch (...) {
                ep = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                errs_[idx] = ep;
                if (++done_count_ == 2) cv_done_.notify_one();
            }
        }
    }

    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::thread workers_[2];
    const std::function<void()>* tasks_[2] = {nullptr, nullptr};
    std::exception_ptr errs_[2] = {nullptr, nullptr};
    uint64_t gen_ = 0;
    int done_count_ = 0;
    bool started_ = false;
    bool stop_ = false;
};

struct SparseAttnConfig {
    bool enabled = false;
    int32_t window_t = 4;      // local temporal radius (latent frames)
    int32_t stride_t = 4;      // strided global anchor frame period
    int32_t dense_head = 3;    // first N blocks stay 100% dense
    int32_t dense_tail = 2;    // last N blocks stay 100% dense
};

SparseAttnConfig read_sparse_config() {
    SparseAttnConfig c;
    auto parse_int = [](const char* k, int32_t def) -> int32_t {
        const char* v = std::getenv(k);
        if (!v || !*v) return def;
        return std::atoi(v);
    };
    c.enabled = (parse_int("H3_SPARSE_ATTN", 0) != 0);
    c.window_t = std::max<int32_t>(0, parse_int("H3_SPARSE_WINDOW_T", 3));
    c.stride_t = std::max<int32_t>(1, parse_int("H3_SPARSE_STRIDE_T", 8));
    c.dense_head = std::max<int32_t>(0, parse_int("H3_SPARSE_DENSE_HEAD", 3));
    c.dense_tail = std::max<int32_t>(0, parse_int("H3_SPARSE_DENSE_TAIL", 2));
    return c;
}

int32_t read_taylor_mode() {
    const char* v = std::getenv("H3_TAYLOR_MODE");
    if (!v || !*v) return 0;
    return std::atoi(v);
}

// Build 3D Spatio-Temporal Block-Sparse attention mask [H, nQ_local, nK_full] uint8
// for H3FlashAttn2 (BQ=64, BK=128). Always keeps text, ref, audio, and boundary frames
// 100% dense, plus video local temporal window + strided global frames + spatial colocation.
void build_3d_sparse_block_mask(
    const PackedLayout& layout,
    int32_t q_offset, int32_t Sq, int32_t Skv, int32_t H,
    const SparseAttnConfig& cfg,
    std::vector<uint8_t>& out_mask,
    double* keep_ratio_out = nullptr)
{
    constexpr int32_t BQ = 64;
    constexpr int32_t BK = 128;
    const int32_t nQ = (Sq + BQ - 1) / BQ;
    const int32_t nK = (Skv + BK - 1) / BK;
    const int32_t S = layout.seq_len;
    const int32_t h_p = layout.latent_h / 2;
    const int32_t w_p = layout.latent_w / 2;
    const int32_t frame_rows = h_p * w_p;
    const int32_t T = layout.latent_t;

    std::vector<uint8_t> tok_global((size_t)S, 1);
    std::vector<int32_t> tok_t((size_t)S, -1);
    std::vector<int32_t> tok_h((size_t)S, -1);
    std::vector<int32_t> tok_w((size_t)S, -1);

    for (const auto& seg : layout.segments) {
        if (seg.kind == "video" && frame_rows > 0) {
            for (int32_t i = seg.start; i < seg.stop; ++i) {
                int32_t loc = i - seg.start;
                int32_t t = loc / frame_rows;
                int32_t rem = loc % frame_rows;
                int32_t ph = rem / w_p;
                int32_t pw = rem % w_p;
                tok_t[i] = t;
                tok_h[i] = ph;
                tok_w[i] = pw;
                // Anchor boundary frames (t==0 and t==T-1) stay global.
                tok_global[i] = (t == 0 || t == T - 1) ? 1 : 0;
            }
        }
    }

    struct TileBox {
        bool has_global = false;
        bool has_strided = false;
        int32_t t_min = 1e9, t_max = -1;
        int32_t h_min = 1e9, h_max = -1;
        int32_t w_min = 1e9, w_max = -1;
    };

    auto build_boxes = [&](int32_t base_off, int32_t len, int32_t B) {
        int32_t nB = (len + B - 1) / B;
        std::vector<TileBox> boxes((size_t)nB);
        for (int32_t bi = 0; bi < nB; ++bi) {
            int32_t st = base_off + bi * B;
            int32_t en = std::min<int32_t>(base_off + len, st + B);
            auto& bx = boxes[bi];
            for (int32_t i = st; i < en; ++i) {
                if (tok_global[i]) {
                    bx.has_global = true;
                } else {
                    int32_t t = tok_t[i];
                    if ((t % cfg.stride_t) == 0) bx.has_strided = true;
                    if (t < bx.t_min) bx.t_min = t;
                    if (t > bx.t_max) bx.t_max = t;
                    if (tok_h[i] < bx.h_min) bx.h_min = tok_h[i];
                    if (tok_h[i] > bx.h_max) bx.h_max = tok_h[i];
                    if (tok_w[i] < bx.w_min) bx.w_min = tok_w[i];
                    if (tok_w[i] > bx.w_max) bx.w_max = tok_w[i];
                }
            }
        }
        return boxes;
    };

    auto q_boxes = build_boxes(q_offset, Sq, BQ);
    auto k_boxes = build_boxes(0, Skv, BK);

    const size_t plane = (size_t)nQ * (size_t)nK;
    std::vector<uint8_t> base_mask(plane, 0);
    size_t kept = 0;
    for (int32_t qt = 0; qt < nQ; ++qt) {
        const auto& qb = q_boxes[qt];
        for (int32_t kt = 0; kt < nK; ++kt) {
            const auto& kb = k_boxes[kt];
            bool keep = qb.has_global || kb.has_global || kb.has_strided;
            if (!keep && qb.t_min <= qb.t_max && kb.t_min <= kb.t_max) {
                // Local temporal window (text/ref/audio/boundary frames stay 100% global)
                if (qb.t_max + cfg.window_t >= kb.t_min &&
                    kb.t_max + cfg.window_t >= qb.t_min) {
                    keep = true;
                }
            }
            if (keep) {
                base_mask[(size_t)qt * nK + kt] = 1;
                kept++;
            }
        }
    }
    if (keep_ratio_out) {
        *keep_ratio_out = (plane > 0) ? ((double)kept / (double)plane) : 1.0;
    }

    out_mask.resize((size_t)H * plane);
    for (int32_t h = 0; h < H; ++h) {
        std::memcpy(out_mask.data() + (size_t)h * plane, base_mask.data(), plane);
    }
}

// ============================ Engine Impl ============================
struct H3DiTEngine::Impl {
    WeightLoader loader;
    AclEnv env;
    OpCache cache{2048};
    std::unique_ptr<P2PComm> p2p;
    std::unique_ptr<LinearRunner> lin;
    std::unique_ptr<AttentionRunner> attn;
    DieWorkerPool pool;
    bool sp2 = false;
    bool env_ready = false;
    size_t weight_bytes_die0 = 0;

    struct WHandle {
        void* w_nz = nullptr;      // INT8 NZ-B device
        void* w_scale = nullptr;   // FP32 [N] device
        void* w_f16 = nullptr;     // FP16 [N, K] row-major device
        int64_t N = 0;
        int64_t K = 0;
    };

    // Indexed [die][name]
    std::vector<std::map<std::string, WHandle>> dies;
    // All device pointers owned by weights (for clean teardown).
    std::vector<std::vector<void*>> weight_allocs;

    // Online LoRA weights (Regular Hadamard H4^4 W8A8 A_rot + FP16 B_T).
    struct LoraPair {
        void* a_nz_i8 = nullptr;     // [R, K] INT8 FRACTAL_NZ_B
        void* a_scale_f32 = nullptr; // [R] FP32 (already pre-multiplied by alpha/R)
        void* b_t_f16 = nullptr;     // [R, N] FP16 (pre-transposed)
        int64_t R = 0;
        int64_t K = 0;
        int64_t N = 0;
    };
    bool lora_loaded = false;
    size_t lora_bytes_die0 = 0;
    std::vector<std::map<std::string, LoraPair>> lora_dies;
    std::vector<std::vector<void*>> lora_allocs;
    std::vector<void*> lora_gate_one_3584;
    std::vector<void*> lora_gate_inv_res_5376;
    std::vector<void*> lora_gate_outproj_5376;

    // Reusable per-step scratch buffers per die (avoids malloc churn across 8 steps).
    struct DieScratch {
        int32_t cap_M = 0;
        int32_t cap_S = 0;
        int32_t cap_Nt = 0;
        int32_t mod_slots = 0;
        size_t sparse_mask_bytes = 0;
        void *x = nullptr, *h = nullptr, *scratch = nullptr;
        void *q = nullptr, *scale = nullptr;
        void *qb = nullptr, *kb = nullptr, *vb = nullptr, *ob = nullptr;
        void *k_full = nullptr, *v_full = nullptr;
        void *mod_table = nullptr, *ridx = nullptr, *cs = nullptr;
        void *lora_mid = nullptr, *lora_delta = nullptr;
        void *sparse_mask = nullptr;
        bool has_lora_scratch = false;
    };
    std::vector<DieScratch> step_bufs;

    // Optional TaylorSeer trunk-delta cache (host-resident -> ZERO extra NPU HBM!).
    struct TaylorState {
        int32_t mode = 0;
        int32_t step_idx = -1;
        int32_t total_steps = 0;
        int32_t captured_count = 0;
        float sigma_prev = 0.0f;
        float sigma_last = 0.0f;
        std::vector<std::vector<float>> delta_prev; // [die][M * kHidden]
        std::vector<std::vector<float>> delta_last; // [die][M * kHidden]
        void reset(int32_t m, int32_t steps, int ndies) {
            mode = m;
            step_idx = -1;
            total_steps = steps;
            captured_count = 0;
            sigma_prev = 0.0f;
            sigma_last = 0.0f;
            delta_prev.assign((size_t)ndies, {});
            delta_last.assign((size_t)ndies, {});
        }
    } taylor;
    bool sparse_logged = false;

    // Die-0 tiny constant tables for TokenRefiner (identity norm & gate=1 residual).
    void* norm_id_table_d0 = nullptr;  // [1, 2, 5376] zeros FP16
    void* gate_one_table_d0 = nullptr; // [1, 1, 5376] ones FP16

    // Host FP32 copies of small tables and biases.
    std::map<std::string, std::vector<float>> host_f32;
    // Direct mmap pointers to host FP16 AdaLN weights & biases (zero copy, zero HBM).
    struct HostAdaln {
        const uint16_t* w_f16 = nullptr;
        const uint16_t* b_f16 = nullptr;
        int32_t N = 0;
    };
    std::array<HostAdaln, kNumLayers> blk_adaln;
    HostAdaln final_adaln;

    ~Impl() {
        pool.stop();
        release_device_resources();
    }

    void free_step_bufs() {
        if (!env_ready) return;
        for (size_t d = 0; d < step_bufs.size(); ++d) {
            auto& b = step_bufs[d];
            for (void* p : {b.x, b.h, b.scratch, b.q, b.scale, b.qb, b.kb, b.vb, b.ob,
                            b.k_full, b.v_full, b.mod_table, b.ridx, b.cs,
                            b.lora_mid, b.lora_delta, b.sparse_mask}) {
                if (p) env.free_device((int)d, p);
            }
            b = DieScratch{};
        }
    }

    // Pinned host-staged async H2D copy (2-3.5x faster than pageable sync H2D for large weights).
    void memcpy_h2d_staged(int die, void* dst_dev, const void* src_host, size_t bytes,
                           void* pinned_buf, size_t pinned_cap) {
        if (bytes == 0) return;
        if (!pinned_buf || pinned_cap == 0 || bytes <= 65536) {
            env.memcpy_h2d(die, dst_dev, src_host, bytes);
            return;
        }
        auto& dc = env.die(die);
        dc.set_current();
        const uint8_t* src = static_cast<const uint8_t*>(src_host);
        uint8_t* dst = static_cast<uint8_t*>(dst_dev);
        size_t off = 0;
        while (off < bytes) {
            size_t chunk = std::min(pinned_cap, bytes - off);
            std::memcpy(pinned_buf, src + off, chunk);
            aclError e = aclrtMemcpyAsync(
                dst + off, chunk, pinned_buf, chunk,
                ACL_MEMCPY_HOST_TO_DEVICE, dc.compute_stream);
            if (e != ACL_SUCCESS) {
                throw std::runtime_error("memcpy_h2d_staged failed: " + std::to_string(e));
            }
            dc.sync_compute();
            off += chunk;
        }
    }

    void clear_lora() {
        if (!env_ready) {
            lora_loaded = false;
            lora_bytes_die0 = 0;
            lora_dies.clear();
            lora_allocs.clear();
            lora_gate_one_3584.clear();
            lora_gate_inv_res_5376.clear();
            lora_gate_outproj_5376.clear();
            return;
        }
        for (int d = 0; d < env.num_dies(); ++d) {
            env.die(d).sync_compute();
        }
        for (size_t d = 0; d < lora_allocs.size(); ++d) {
            for (void* p : lora_allocs[d]) {
                if (p) env.free_device((int)d, p);
            }
            lora_allocs[d].clear();
        }
        for (size_t d = 0; d < lora_gate_one_3584.size(); ++d) {
            if (lora_gate_one_3584[d]) { env.free_device((int)d, lora_gate_one_3584[d]); lora_gate_one_3584[d] = nullptr; }
        }
        for (size_t d = 0; d < lora_gate_inv_res_5376.size(); ++d) {
            if (lora_gate_inv_res_5376[d]) { env.free_device((int)d, lora_gate_inv_res_5376[d]); lora_gate_inv_res_5376[d] = nullptr; }
        }
        for (size_t d = 0; d < lora_gate_outproj_5376.size(); ++d) {
            if (lora_gate_outproj_5376[d]) { env.free_device((int)d, lora_gate_outproj_5376[d]); lora_gate_outproj_5376[d] = nullptr; }
        }
        for (auto& m : lora_dies) m.clear();
        lora_loaded = false;
        lora_bytes_die0 = 0;
    }

    void load_lora(const std::string& h3lora_path) {
        if (!env_ready) throw std::runtime_error("H3DiTEngine::load_lora called before init()");
        clear_lora();
        WeightLoader ll;
        if (!ll.open(h3lora_path)) throw std::runtime_error("failed to open LoRA: " + ll.last_error());

        const int ndies = env.num_dies();
        lora_dies.assign(ndies, {});
        lora_allocs.assign(ndies, {});
        lora_gate_one_3584.assign(ndies, nullptr);
        lora_gate_inv_res_5376.assign(ndies, nullptr);
        lora_gate_outproj_5376.assign(ndies, nullptr);

        const std::string suf = ".lora_A_rot.weight";
        std::vector<std::string> mods;
        for (const auto& tv : ll.tensors()) {
            const auto& name = tv.name;
            if (name.size() > suf.size() &&
                name.compare(name.size() - suf.size(), suf.size(), suf) == 0) {
                mods.push_back(name.substr(0, name.size() - suf.size()));
            }
        }
        if (mods.empty()) {
            throw std::runtime_error("no *.lora_A_rot.weight tensors found in " + h3lora_path);
        }

        std::vector<uint16_t> ones_3584(3584, f32_to_f16_bits(1.0f));
        std::vector<uint16_t> inv_res_5376(kHidden, f32_to_f16_bits(kInvResidualScale));
        std::vector<uint16_t> outproj_5376(kHidden, f32_to_f16_bits(kOutProjScale));

        auto upload_lora_die = [&](int d) {
            constexpr size_t kPinBytes = 32ULL << 20;
            void* pinned = nullptr;
            if (aclrtMallocHost(&pinned, kPinBytes) != ACL_SUCCESS) pinned = nullptr;
            struct PinGuard { void* p; ~PinGuard() { if (p) aclrtFreeHost(p); } } pg{pinned};

            lora_gate_one_3584[d] = env.alloc_device(d, ones_3584.size() * 2);
            env.memcpy_h2d(d, lora_gate_one_3584[d], ones_3584.data(), ones_3584.size() * 2);
            lora_gate_inv_res_5376[d] = env.alloc_device(d, inv_res_5376.size() * 2);
            env.memcpy_h2d(d, lora_gate_inv_res_5376[d], inv_res_5376.data(), inv_res_5376.size() * 2);
            lora_gate_outproj_5376[d] = env.alloc_device(d, outproj_5376.size() * 2);
            env.memcpy_h2d(d, lora_gate_outproj_5376[d], outproj_5376.data(), outproj_5376.size() * 2);

            auto alloc_l = [&](size_t bytes) -> void* {
                void* p = env.alloc_device(d, bytes);
                lora_allocs[d].push_back(p);
                if (d == 0) lora_bytes_die0 += bytes;
                return p;
            };

            for (const auto& mod : mods) {
                const auto* ta = ll.find(mod + ".lora_A_rot.weight");
                const auto* ts = ll.find(mod + ".lora_A_rot.weight_scale");
                const auto* tb = ll.find(mod + ".lora_B_T.weight");
                if (!ta || !ts || !tb) {
                    throw std::runtime_error("incomplete LoRA triplet for " + mod);
                }
                if (ta->dtype != H3DType::I8 || ta->format != H3Format::FRACTAL_NZ_B ||
                    ts->dtype != H3DType::F32 || tb->dtype != H3DType::F16) {
                    throw std::runtime_error("unexpected LoRA tensor dtype/fmt for " + mod);
                }
                LoraPair lp;
                lp.R = ta->shape[0];
                lp.K = ta->shape[1];
                lp.N = tb->shape[1];
                if (tb->shape[0] != lp.R) {
                    throw std::runtime_error("LoRA rank mismatch for " + mod);
                }
                lp.a_nz_i8 = alloc_l(ta->data_bytes);
                memcpy_h2d_staged(d, lp.a_nz_i8, ta->data, ta->data_bytes, pinned, kPinBytes);
                lp.a_scale_f32 = alloc_l(ts->data_bytes);
                env.memcpy_h2d(d, lp.a_scale_f32, ts->data, ts->data_bytes);
                lp.b_t_f16 = alloc_l(tb->data_bytes);
                const std::string qkv_suf = ".attn.qkv_proj";
                if (mod.size() > qkv_suf.size() &&
                    mod.compare(mod.size() - qkv_suf.size(), qkv_suf.size(), qkv_suf) == 0 &&
                    lp.N == 3 * kNumHeads * kHeadDim) {
                    const int64_t hd_total = (int64_t)kNumHeads * kHeadDim;
                    const uint16_t* src = static_cast<const uint16_t*>(tb->data);
                    const float* lut = f16_lut();
                    std::vector<uint16_t> scaled_b(src, src + (size_t)lp.R * (size_t)lp.N);
                    for (int64_t r = 0; r < lp.R; ++r) {
                        uint16_t* row = scaled_b.data() + (size_t)r * (size_t)lp.N;
                        for (int64_t n = 2 * hd_total; n < 3 * hd_total; ++n) {
                            row[n] = f32_to_f16_bits(lut[row[n]] * kInvVScale);
                        }
                    }
                    memcpy_h2d_staged(d, lp.b_t_f16, scaled_b.data(), tb->data_bytes, pinned, kPinBytes);
                } else {
                    memcpy_h2d_staged(d, lp.b_t_f16, tb->data, tb->data_bytes, pinned, kPinBytes);
                }
                lora_dies[d][mod] = lp;
            }
        };

        if (ndies == 2) {
            pool.run_both([&]() { upload_lora_die(0); }, [&]() { upload_lora_die(1); });
        } else {
            upload_lora_die(0);
        }
        lora_loaded = true;
    }

    void release_device_resources() {
        if (!env_ready) return;
        clear_lora();
        free_step_bufs();
        if (norm_id_table_d0) {
            env.free_device(0, norm_id_table_d0);
            norm_id_table_d0 = nullptr;
        }
        if (gate_one_table_d0) {
            env.free_device(0, gate_one_table_d0);
            gate_one_table_d0 = nullptr;
        }
        for (size_t d = 0; d < weight_allocs.size(); ++d) {
            for (void* p : weight_allocs[d]) {
                if (p) env.free_device((int)d, p);
            }
            weight_allocs[d].clear();
        }
        dies.clear();
        cache.clear();
        attn.reset();
        lin.reset();
        p2p.reset();
        env_ready = false;
    }

    void* alloc_weight(int die, size_t bytes) {
        void* p = env.alloc_device(die, bytes);
        weight_allocs[die].push_back(p);
        if (die == 0) weight_bytes_die0 += bytes;
        return p;
    }

    void* upload_tensor_as_f16(int die, const std::string& name, int64_t* N_out = nullptr,
                               int64_t* K_out = nullptr, float scale_mul = 1.0f) {
        const auto* tv = loader.find(name);
        if (!tv) throw std::runtime_error("missing tensor: " + name);
        if (N_out) *N_out = (tv->ndim >= 1) ? tv->shape[0] : 0;
        if (K_out) *K_out = (tv->ndim >= 2) ? tv->shape[1] : 0;
        size_t n_elems = 1;
        for (uint32_t i = 0; i < tv->ndim; ++i) n_elems *= (size_t)tv->shape[i];
        void* dev = alloc_weight(die, n_elems * 2);
        if (tv->dtype == H3DType::F16) {
            if (scale_mul == 1.0f) {
                env.memcpy_h2d(die, dev, tv->data, n_elems * 2);
            } else {
                const uint16_t* src = static_cast<const uint16_t*>(tv->data);
                const float* lut = f16_lut();
                std::vector<uint16_t> buf(n_elems);
                for (size_t i = 0; i < n_elems; ++i) buf[i] = f32_to_f16_bits(lut[src[i]] * scale_mul);
                env.memcpy_h2d(die, dev, buf.data(), n_elems * 2);
            }
        } else if (tv->dtype == H3DType::F32) {
            std::vector<uint16_t> buf(n_elems);
            const float* src = static_cast<const float*>(tv->data);
            for (size_t i = 0; i < n_elems; ++i) buf[i] = f32_to_f16_bits(src[i] * scale_mul);
            env.memcpy_h2d(die, dev, buf.data(), n_elems * 2);
        } else {
            throw std::runtime_error("unsupported dtype for FP16 upload: " + name);
        }
        return dev;
    }

    void load_host_f32(const std::string& name) {
        const auto* tv = loader.find(name);
        if (!tv) throw std::runtime_error("missing tensor: " + name);
        size_t n_elems = 1;
        for (uint32_t i = 0; i < tv->ndim; ++i) n_elems *= (size_t)tv->shape[i];
        auto& dst = host_f32[name];
        dst.resize(n_elems);
        if (tv->dtype == H3DType::F32) {
            std::memcpy(dst.data(), tv->data, n_elems * 4);
        } else if (tv->dtype == H3DType::F16) {
            const uint16_t* src = static_cast<const uint16_t*>(tv->data);
            const float* lut = f16_lut();
            for (size_t i = 0; i < n_elems; ++i) dst[i] = lut[src[i]];
        } else {
            throw std::runtime_error("unsupported dtype for host FP32 load: " + name);
        }
    }

    void upload_all() {
        const int ndies = sp2 ? 2 : 1;
        dies.assign(ndies, {});
        weight_allocs.assign(ndies, {});
        step_bufs.assign(ndies, {});
        weight_bytes_die0 = 0;

        // 1) Host-only tables & biases (FP32) + mmap FP16 AdaLN weights (0 HBM).
        for (const char* n : {"adaln_t_table", "rope.inv_freq",
                              "video_patch_proj.bias", "audio_patch_proj.bias",
                              "condition_proj.bias",
                              "final_layer.video_out.bias", "final_layer.audio_out.bias"}) {
            load_host_f32(n);
        }
        auto bind_adaln = [&](const std::string& prefix, HostAdaln& out) {
            const auto* tw = loader.find(prefix + ".weight");
            const auto* tb = loader.find(prefix + ".bias");
            if (!tw || !tb) throw std::runtime_error("missing adaln tensor: " + prefix);
            if (tw->dtype != H3DType::F16 || tb->dtype != H3DType::F16) {
                throw std::runtime_error("expected F16 adaln tensor: " + prefix);
            }
            out.w_f16 = static_cast<const uint16_t*>(tw->data);
            out.b_f16 = static_cast<const uint16_t*>(tb->data);
            out.N = (int32_t)tw->shape[0];
        };
        for (int b = 0; b < kNumLayers; ++b) {
            bind_adaln("blocks." + std::to_string(b) + ".adaln_proj.linear", blk_adaln[b]);
        }
        bind_adaln("final_layer.adaln_proj.linear", final_adaln);

        // 2) Die-0-only modules: patch projections, condition_proj, TokenRefiner, final_layer.
        {
            auto& m0 = dies[0];
            for (const char* nm : {"video_patch_proj", "audio_patch_proj", "condition_proj",
                                   "final_layer.video_out", "final_layer.audio_out"}) {
                WHandle h;
                h.w_f16 = upload_tensor_as_f16(0, std::string(nm) + ".weight", &h.N, &h.K);
                m0[nm] = h;
            }
            for (int r = 0; r < kRefinerLayers; ++r) {
                std::string p = "token_refiner.blocks." + std::to_string(r);
                for (const char* f : {"attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"}) {
                    std::string nm = p + "." + f;
                    WHandle h;
                    h.w_f16 = upload_tensor_as_f16(0, nm + ".weight", &h.N, &h.K);
                    m0[nm] = h;
                }
                for (const char* f : {"norm1.weight", "norm2.weight",
                                      "attn.q_norm.weight", "attn.k_norm.weight"}) {
                    std::string nm = p + "." + f;
                    WHandle h;
                    h.w_f16 = upload_tensor_as_f16(0, nm, &h.N, &h.K);
                    m0[nm] = h;
                }
            }
            for (const char* nm : {"token_refiner.final_norm.weight", "final_layer.norm.weight"}) {
                WHandle h;
                h.w_f16 = upload_tensor_as_f16(0, nm, &h.N, &h.K);
                m0[nm] = h;
            }
            // Constant identity tables for TokenRefiner K2 calls.
            norm_id_table_d0 = env.alloc_device(0, 2 * (size_t)kHidden * 2);
            std::vector<uint16_t> zeros(2 * (size_t)kHidden, 0);
            env.memcpy_h2d(0, norm_id_table_d0, zeros.data(), zeros.size() * 2);

            gate_one_table_d0 = env.alloc_device(0, (size_t)kHidden * 2);
            std::vector<uint16_t> ones((size_t)kHidden, f32_to_f16_bits(1.0f));
            env.memcpy_h2d(0, gate_one_table_d0, ones.data(), ones.size() * 2);
        }

        // 3) 50 DiT blocks replicated to every active die in parallel with pinned host staging.
        //    Scale attn.out_proj and mlp.fc2 weight_scale by kInvResidualScale so
        //    QMM_V4 outputs op/256 and fc2/256 directly in FP16 (zero overflow!).
        auto upload_blocks_die = [&](int die) {
            constexpr size_t kPinBytes = 32ULL << 20;
            void* pinned = nullptr;
            if (aclrtMallocHost(&pinned, kPinBytes) != ACL_SUCCESS) pinned = nullptr;
            struct PinGuard { void* p; ~PinGuard() { if (p) aclrtFreeHost(p); } } pg{pinned};

            auto& md = dies[die];
            for (int b = 0; b < kNumLayers; ++b) {
                std::string p = "blocks." + std::to_string(b);
                struct QField { const char* name; float scale_mul; };
                const QField qfields[4] = {
                    {"attn.qkv_proj", 1.0f},
                    {"attn.out_proj", kOutProjScale},
                    {"mlp.fc1",       1.0f},
                    {"mlp.fc2",       kInvResidualScale},
                };
                for (const auto& qf : qfields) {
                    std::string nm = p + "." + qf.name;
                    const auto* tw = loader.find(nm + ".weight");
                    const auto* ts = loader.find(nm + ".weight_scale");
                    if (!tw || !ts) throw std::runtime_error("missing quant weight: " + nm);
                    if (tw->dtype != H3DType::I8 || tw->format != H3Format::FRACTAL_NZ_B) {
                        throw std::runtime_error("expected INT8 NZ-B weight: " + nm);
                    }
                    WHandle h;
                    h.N = tw->shape[0];
                    h.K = tw->shape[1];
                    h.w_nz = alloc_weight(die, tw->data_bytes);
                    memcpy_h2d_staged(die, h.w_nz, tw->data, tw->data_bytes, pinned, kPinBytes);

                    h.w_scale = alloc_weight(die, ts->data_bytes);
                    const bool is_qkv = (std::strcmp(qf.name, "attn.qkv_proj") == 0);
                    if (qf.scale_mul == 1.0f && !is_qkv) {
                        env.memcpy_h2d(die, h.w_scale, ts->data, ts->data_bytes);
                    } else {
                        size_t n_sc = ts->data_bytes / 4;
                        std::vector<float> scaled(n_sc);
                        const float* src = static_cast<const float*>(ts->data);
                        if (is_qkv && n_sc == (size_t)(3 * kNumHeads * kHeadDim)) {
                            const size_t hd_total = (size_t)kNumHeads * kHeadDim;
                            for (size_t i = 0; i < 2 * hd_total; ++i) scaled[i] = src[i];
                            for (size_t i = 2 * hd_total; i < 3 * hd_total; ++i) scaled[i] = src[i] * kInvVScale;
                        } else {
                            for (size_t i = 0; i < n_sc; ++i) scaled[i] = src[i] * qf.scale_mul;
                        }
                        env.memcpy_h2d(die, h.w_scale, scaled.data(), ts->data_bytes);
                    }
                    md[nm] = h;
                }
                for (const char* f : {"norm1.weight", "norm2.weight",
                                      "attn.q_norm.weight", "attn.k_norm.weight"}) {
                    std::string nm = p + "." + f;
                    float sm = (std::strcmp(f, "attn.q_norm.weight") == 0 ||
                                std::strcmp(f, "attn.k_norm.weight") == 0) ? kQKPreScale : 1.0f;
                    WHandle h;
                    h.w_f16 = upload_tensor_as_f16(die, nm, &h.N, &h.K, sm);
                    md[nm] = h;
                }
            }
        };

        if (ndies == 2) {
            pool.run_both([&]() { upload_blocks_die(0); }, [&]() { upload_blocks_die(1); });
        } else {
            upload_blocks_die(0);
        }
    }

    void ensure_step_bufs(int die, int32_t M, int32_t S, int32_t Nt, bool use_sp2,
                          size_t need_sparse_bytes = 0) {
        auto& b = step_bufs[die];
        const int32_t want_slots = (Nt <= 16) ? kNumLayers : 2;
        if (M <= b.cap_M && (!use_sp2 || S <= b.cap_S) && Nt <= b.cap_Nt &&
            want_slots <= b.mod_slots &&
            (!use_sp2 || b.k_full != nullptr) && (!lora_loaded || b.has_lora_scratch) &&
            need_sparse_bytes <= b.sparse_mask_bytes) {
            return;
        }
        // Free existing scratch for this die and reallocate.
        env.die(die).sync_compute();
        for (void* p : {b.x, b.h, b.scratch, b.q, b.scale, b.qb, b.kb, b.vb, b.ob,
                        b.k_full, b.v_full, b.mod_table, b.ridx, b.cs,
                        b.lora_mid, b.lora_delta, b.sparse_mask}) {
            if (p) env.free_device(die, p);
        }
        b = DieScratch{};
        b.cap_M = M;
        b.cap_S = use_sp2 ? S : 0;
        b.cap_Nt = std::max<int32_t>(Nt, 4);
        b.mod_slots = want_slots;

        b.x = env.alloc_device(die, (size_t)M * kHidden * 2);
        b.h = env.alloc_device(die, (size_t)M * kHidden * 2);
        b.scratch = env.alloc_device(die, (size_t)M * (2 * kFFN) * 2);
        b.q = env.alloc_device(die, (size_t)M * kFFN);
        b.scale = env.alloc_device(die, (size_t)M * 4);
        b.qb = env.alloc_device(die, (size_t)kNumHeads * M * kHeadDim * 2);
        b.kb = env.alloc_device(die, (size_t)kNumHeads * M * kHeadDim * 2);
        b.vb = env.alloc_device(die, (size_t)kNumHeads * M * kHeadDim * 2);
        b.ob = env.alloc_device(die, (size_t)kNumHeads * M * kHeadDim * 2);
        b.mod_table = env.alloc_device(die, (size_t)b.mod_slots * (size_t)b.cap_Nt * 3 * 6 * kHidden * 2);
        b.ridx = env.alloc_device(die, (size_t)M * 4);
        b.cs = env.alloc_device(die, (size_t)M * 2 * kRotHalf * 4);
        if (use_sp2) {
            b.k_full = env.alloc_device(die, (size_t)kNumHeads * S * kHeadDim * 2);
            b.v_full = env.alloc_device(die, (size_t)kNumHeads * S * kHeadDim * 2);
        }
        if (lora_loaded) {
            constexpr int64_t kMaxLoraRank = 384;
            b.lora_mid = env.alloc_device(die, (size_t)M * kMaxLoraRank * 2);
            b.lora_delta = env.alloc_device(die, (size_t)M * (2 * kFFN) * 2);
            b.has_lora_scratch = true;
        }
        if (need_sparse_bytes > 0) {
            b.sparse_mask = env.alloc_device(die, need_sparse_bytes);
            b.sparse_mask_bytes = need_sparse_bytes;
        }
    }

    QuantLinearWeight qlw(const std::string& name, int die) const {
        const auto& h = dies[die].at(name);
        return QuantLinearWeight{h.w_nz, h.w_scale, nullptr, h.N, h.K};
    }

    void quant_linear(int die, const void* x_f16, void* q_scratch, void* s_scratch,
                      const std::string& name, void* out, int64_t M) {
        lin->convrot_linear_nz_b(die, x_f16, q_scratch, s_scratch, qlw(name, die), out, M);
    }


    void apply_lora_if_present(int die, const std::string& name,
                               const void* q_i8, const void* scale_f32,
                               void* base_out, int32_t M, bool is_residual_out) {
        if (!lora_loaded) return;
        auto it = lora_dies[die].find(name);
        if (it == lora_dies[die].end()) return;
        const auto& lp = it->second;
        auto& b = step_bufs[die];
        auto& dc = env.die(die);

        QuantLinearWeight a_qw{};
        a_qw.w_nz_i8 = lp.a_nz_i8;
        a_qw.w_scale_f32 = lp.a_scale_f32;
        a_qw.N = lp.R;
        a_qw.K = lp.K;
        lin->quant_matmul_nz_b(die, q_i8, scale_f32, a_qw, b.lora_mid, M);
        lin->mm_fp16(die, b.lora_mid, lp.b_t_f16, b.lora_delta, M, lp.R, lp.N,
                     /*trans_b=*/false, /*out_fp32=*/false);

        if (is_residual_out) {
            const std::string op_suf = ".attn.out_proj";
            bool is_out_proj = (name.size() > op_suf.size() &&
                                name.compare(name.size() - op_suf.size(), op_suf.size(), op_suf) == 0);
            void* gate_ptr = is_out_proj ? lora_gate_outproj_5376[die] : lora_gate_inv_res_5376[die];
            h3_gated_residual(dc.compute_stream, base_out, b.lora_delta,
                              gate_ptr, nullptr, base_out,
                              (uint32_t)M, (uint32_t)lp.N, 1, 0);
        } else {
            constexpr uint32_t kChunkD = 3584;
            uint32_t chunks = (uint32_t)(lp.N / kChunkD);
            h3_gated_residual(dc.compute_stream, base_out, b.lora_delta,
                              lora_gate_one_3584[die], nullptr, base_out,
                              (uint32_t)M * chunks, kChunkD, 1, 0);
        }
    }

    void norm_only_d0(const void* x, const std::string& wname, void* out, int64_t M) {
        h3_adaln_modulate(env.die(0).compute_stream, x, dies[0].at(wname).w_f16,
                          norm_id_table_d0, nullptr, out, (uint32_t)M, kHidden, 2, 0, 1, kNormEps);
    }

    void add_residual_inplace_d0(void* x, const void* y, int64_t M) {
        h3_gated_residual(env.die(0).compute_stream, x, y, gate_one_table_d0,
                          nullptr, x, (uint32_t)M, kHidden, 1, 0);
    }

    // Run condition_proj + 2L TokenRefiner + final_norm on Die 0.
    // Returns FP16 bits [text_len * 5376].
    std::vector<uint16_t> run_token_refiner_f16(const std::vector<float>& text_embeds_5120,
                                                int32_t text_len) {
        if ((int64_t)text_embeds_5120.size() != (int64_t)text_len * kTextDim) {
            throw std::runtime_error("run_token_refiner: text_embeds size mismatch");
        }
        env.die(0).set_current();

        void* d_cond = env.alloc_device(0, (size_t)text_len * kTextDim * 2);
        void* d_x    = env.alloc_device(0, (size_t)text_len * kHidden * 2);
        // d_h holds norm outputs [L, 5376], bnsd_to_bsnd [L, 7168], SwiGLU act [L, 14336].
        void* d_h    = env.alloc_device(0, (size_t)text_len * kFFN * 2);
        // d_out holds out_proj/fc2 [L, 5376], qkv_proj [L, 21504], fc1 [L, 28672].
        void* d_out  = env.alloc_device(0, (size_t)text_len * (2 * kFFN) * 2);
        void* qq     = env.alloc_device(0, (size_t)kNumHeads * text_len * kHeadDim * 2);
        void* kk     = env.alloc_device(0, (size_t)kNumHeads * text_len * kHeadDim * 2);
        void* vv     = env.alloc_device(0, (size_t)kNumHeads * text_len * kHeadDim * 2);
        void* oo     = env.alloc_device(0, (size_t)kNumHeads * text_len * kHeadDim * 2);

        auto cleanup = [&] {
            for (void* p : {d_cond, d_x, d_h, d_out, qq, kk, vv, oo}) {
                if (p) env.free_device(0, p);
            }
        };

        try {
            const float* lut = f16_lut();
            std::vector<uint16_t> cond_f16((size_t)text_len * kTextDim);
            for (size_t i = 0; i < cond_f16.size(); ++i) {
                cond_f16[i] = f32_to_f16_bits(text_embeds_5120[i]);
            }
            env.memcpy_h2d(0, d_cond, cond_f16.data(), cond_f16.size() * 2);

            // 1) condition_proj (FP16 mm + host FP32 bias add)
            {
                const auto& w = dies[0].at("condition_proj");
                lin->mm_fp16(0, d_cond, w.w_f16, d_x, text_len, w.K, w.N, /*trans_b=*/true);
                env.die(0).sync_compute();
                std::vector<uint16_t> hx((size_t)text_len * kHidden);
                env.memcpy_d2h(0, hx.data(), d_x, hx.size() * 2);
                const auto& bias = host_f32.at("condition_proj.bias");
                for (int32_t m = 0; m < text_len; ++m) {
                    uint16_t* row = hx.data() + (size_t)m * kHidden;
                    for (int32_t n = 0; n < kHidden; ++n) {
                        row[n] = f32_to_f16_bits(lut[row[n]] + bias[n]);
                    }
                }
                env.memcpy_h2d(0, d_x, hx.data(), hx.size() * 2);
            }

            // 2) 2-layer TokenRefiner (no AdaLN, no RoPE, bidirectional attention)
            std::vector<uint16_t> fc1_host((size_t)text_len * 2 * kFFN);
            std::vector<uint16_t> act_host((size_t)text_len * kFFN);
            for (int r = 0; r < kRefinerLayers; ++r) {
                std::string p = "token_refiner.blocks." + std::to_string(r);
                norm_only_d0(d_x, p + ".norm1.weight", d_h, text_len);
                {
                    const auto& w = dies[0].at(p + ".attn.qkv_proj");
                    lin->mm_fp16(0, d_h, w.w_f16, d_out, text_len, w.K, w.N, /*trans_b=*/true);
                }
                h3_qknorm_mrope_bnsd(env.die(0).compute_stream, d_out,
                                     dies[0].at(p + ".attn.q_norm.weight").w_f16,
                                     dies[0].at(p + ".attn.k_norm.weight").w_f16,
                                     nullptr, qq, kk, vv,
                                     (uint32_t)text_len, kNumHeads, kHeadDim, 0, kNormEps);
                attn->flash_attn_bnsd(0, qq, kk, vv, oo, kNumHeads, text_len, text_len, kHeadDim);
                h3_bnsd_to_bsnd(env.die(0).compute_stream, oo, d_h,
                                (uint32_t)text_len, kNumHeads, kHeadDim);
                {
                    const auto& w = dies[0].at(p + ".attn.out_proj");
                    lin->mm_fp16(0, d_h, w.w_f16, d_out, text_len, w.K, w.N, /*trans_b=*/true);
                }
                add_residual_inplace_d0(d_x, d_out, text_len);

                norm_only_d0(d_x, p + ".norm2.weight", d_h, text_len);
                {
                    const auto& w = dies[0].at(p + ".mlp.fc1");
                    lin->mm_fp16(0, d_h, w.w_f16, d_out, text_len, w.K, w.N, /*trans_b=*/true);
                }
                env.die(0).sync_compute();
                env.memcpy_d2h(0, fc1_host.data(), d_out, fc1_host.size() * 2);
                for (int32_t m = 0; m < text_len; ++m) {
                    const uint16_t* row = fc1_host.data() + (size_t)m * 2 * kFFN;
                    uint16_t* dst = act_host.data() + (size_t)m * kFFN;
                    for (int32_t f = 0; f < kFFN; ++f) {
                        float g = lut[row[f]];
                        float u = lut[row[kFFN + f]];
                        float sg = (g >= -80.0f) ? (g / (1.0f + std::exp(-g))) : 0.0f;
                        dst[f] = f32_to_f16_bits(sg * u);
                    }
                }
                env.memcpy_h2d(0, d_h, act_host.data(), act_host.size() * 2);
                {
                    const auto& w = dies[0].at(p + ".mlp.fc2");
                    lin->mm_fp16(0, d_h, w.w_f16, d_out, text_len, w.K, w.N, /*trans_b=*/true);
                }
                add_residual_inplace_d0(d_x, d_out, text_len);
                // Sync before next layer reuses OpCache repeatable executor addresses.
                env.die(0).sync_compute();
            }

            // 3) final_norm
            norm_only_d0(d_x, "token_refiner.final_norm.weight", d_h, text_len);
            env.die(0).sync_compute();
            std::vector<uint16_t> out_f16((size_t)text_len * kHidden);
            env.memcpy_d2h(0, out_f16.data(), d_h, out_f16.size() * 2);
            cleanup();
            return out_f16;
        } catch (...) {
            cleanup();
            throw;
        }
    }

    // Single-die DiT block on Die 0 (fully asynchronous across all 50 blocks when mod_table is pre-uploaded).
    void dit_block_1die(int blk, int32_t M, const void* mod_ptr,
                        const void* block_mask_u8, bool sync_after) {
        auto& dc = env.die(0);
        auto& b = step_bufs[0];
        dc.set_current();
        std::string p = "blocks." + std::to_string(blk);

        h3_adaln_modulate(dc.compute_stream, b.x, dies[0].at(p + ".norm1.weight").w_f16,
                          mod_ptr, b.ridx, b.h, (uint32_t)M, kHidden, 6, 0, 1, kScaledNormEps);
        quant_linear(0, b.h, b.q, b.scale, p + ".attn.qkv_proj", b.scratch, M);
        apply_lora_if_present(0, p + ".attn.qkv_proj", b.q, b.scale, b.scratch, M, false);
        h3_qknorm_mrope_bnsd(dc.compute_stream, b.scratch,
                             dies[0].at(p + ".attn.q_norm.weight").w_f16,
                             dies[0].at(p + ".attn.k_norm.weight").w_f16,
                             b.cs, b.qb, b.kb, b.vb,
                             (uint32_t)M, kNumHeads, kHeadDim, kRotHalf, kNormEps);
        attn->flash_attn_bnsd(0, b.qb, b.kb, b.vb, b.ob, kNumHeads, M, M, kHeadDim, kNumHeads,
                              kAttnScaleScaled, false, block_mask_u8);
        h3_bnsd_to_bsnd(dc.compute_stream, b.ob, b.scratch, (uint32_t)M, kNumHeads, kHeadDim);
        quant_linear(0, b.scratch, b.q, b.scale, p + ".attn.out_proj", b.h, M);
        apply_lora_if_present(0, p + ".attn.out_proj", b.q, b.scale, b.h, M, true);
        h3_gated_residual(dc.compute_stream, b.x, b.h, mod_ptr, b.ridx, b.x,
                          (uint32_t)M, kHidden, 6, 2);

        h3_adaln_modulate(dc.compute_stream, b.x, dies[0].at(p + ".norm2.weight").w_f16,
                          mod_ptr, b.ridx, b.h, (uint32_t)M, kHidden, 6, 3, 4, kScaledNormEps);
        quant_linear(0, b.h, b.q, b.scale, p + ".mlp.fc1", b.scratch, M);
        apply_lora_if_present(0, p + ".mlp.fc1", b.q, b.scale, b.scratch, M, false);
        h3_swiglu_convrot256_quant(dc.compute_stream, b.scratch, b.q, b.scale, (uint32_t)M, kFFN);
        lin->quant_matmul_nz_b(0, b.q, b.scale, qlw(p + ".mlp.fc2", 0), b.h, M);
        apply_lora_if_present(0, p + ".mlp.fc2", b.q, b.scale, b.h, M, true);
        h3_gated_residual(dc.compute_stream, b.x, b.h, mod_ptr, b.ridx, b.x,
                          (uint32_t)M, kHidden, 6, 5);
        if (sync_after) dc.sync_compute();
    }

    // 2-die SP-2 DiT block using persistent DieWorkerPool:
    //   - 0 std::thread spawns per block
    //   - 1 compute sync per block (right before SDMA AllGather) instead of 3
    //   - Attention + K4..MLP + next block's K1..K3 pipeline seamlessly on compute_stream
    void dit_block_sp2(int blk, int32_t S0, int32_t S1,
                       const void* mod_ptr0, const void* mod_ptr1,
                       const void* mask0_u8, const void* mask1_u8,
                       bool sync_after) {
        std::string p = "blocks." + std::to_string(blk);
        const int64_t S_total = (int64_t)S0 + (int64_t)S1;

        auto run_k13 = [&](int die, int32_t M, const void* mod_ptr) {
            auto& dc = env.die(die);
            auto& b = step_bufs[die];
            dc.set_current();
            h3_adaln_modulate(dc.compute_stream, b.x, dies[die].at(p + ".norm1.weight").w_f16,
                              mod_ptr, b.ridx, b.h,
                              (uint32_t)M, kHidden, 6, 0, 1, kScaledNormEps);
            quant_linear(die, b.h, b.q, b.scale, p + ".attn.qkv_proj", b.scratch, M);
            apply_lora_if_present(die, p + ".attn.qkv_proj", b.q, b.scale, b.scratch, M, false);
            h3_qknorm_mrope_bnsd(dc.compute_stream, b.scratch,
                                 dies[die].at(p + ".attn.q_norm.weight").w_f16,
                                 dies[die].at(p + ".attn.k_norm.weight").w_f16,
                                 b.cs, b.qb, b.kb, b.vb,
                                 (uint32_t)M, kNumHeads, kHeadDim, kRotHalf, kNormEps);
            // Single sync point per block so SDMA comm_stream reads fresh K/V.
            dc.sync_compute();
        };
        pool.run_both([&]() { run_k13(0, S0, mod_ptr0); },
                      [&]() { run_k13(1, S1, mod_ptr1); });

        // P2PComm::all_gather_bnsd_sp2 handles Ascend 310P >6 MiB pitch fallback natively (H11).
        p2p->all_gather_bnsd_sp2(step_bufs[0].kb, S0, step_bufs[1].kb, S1,
                                 step_bufs[0].k_full, step_bufs[1].k_full,
                                 kNumHeads, kHeadDim, 2, false);
        p2p->all_gather_bnsd_sp2(step_bufs[0].vb, S0, step_bufs[1].vb, S1,
                                 step_bufs[0].v_full, step_bufs[1].v_full,
                                 kNumHeads, kHeadDim, 2, true);

        auto run_attn_mlp = [&](int die, int32_t M, const void* mod_ptr, const void* mask_u8) {
            auto& dc = env.die(die);
            auto& b = step_bufs[die];
            dc.set_current();
            attn->flash_attn_bnsd(die, b.qb, b.k_full, b.v_full, b.ob,
                                  kNumHeads, M, S_total, kHeadDim, kNumHeads,
                                  kAttnScaleScaled, false, mask_u8);
            h3_bnsd_to_bsnd(dc.compute_stream, b.ob, b.scratch,
                            (uint32_t)M, kNumHeads, kHeadDim);
            quant_linear(die, b.scratch, b.q, b.scale, p + ".attn.out_proj", b.h, M);
            apply_lora_if_present(die, p + ".attn.out_proj", b.q, b.scale, b.h, M, true);
            h3_gated_residual(dc.compute_stream, b.x, b.h, mod_ptr, b.ridx, b.x,
                              (uint32_t)M, kHidden, 6, 2);

            h3_adaln_modulate(dc.compute_stream, b.x, dies[die].at(p + ".norm2.weight").w_f16,
                              mod_ptr, b.ridx, b.h,
                              (uint32_t)M, kHidden, 6, 3, 4, kScaledNormEps);
            quant_linear(die, b.h, b.q, b.scale, p + ".mlp.fc1", b.scratch, M);
            apply_lora_if_present(die, p + ".mlp.fc1", b.q, b.scale, b.scratch, M, false);
            h3_swiglu_convrot256_quant(dc.compute_stream, b.scratch, b.q, b.scale,
                                       (uint32_t)M, kFFN);
            lin->quant_matmul_nz_b(die, b.q, b.scale, qlw(p + ".mlp.fc2", die), b.h, M);
            apply_lora_if_present(die, p + ".mlp.fc2", b.q, b.scale, b.h, M, true);
            h3_gated_residual(dc.compute_stream, b.x, b.h, mod_ptr, b.ridx, b.x,
                              (uint32_t)M, kHidden, 6, 5);
            if (sync_after) dc.sync_compute();
        };
        pool.run_both([&]() { run_attn_mlp(0, S0, mod_ptr0, mask0_u8); },
                      [&]() { run_attn_mlp(1, S1, mod_ptr1, mask1_u8); });
    }
};

H3DiTEngine::~H3DiTEngine() {
    delete impl_;
    impl_ = nullptr;
}

void H3DiTEngine::unload() {
    if (impl_) {
        impl_->release_device_resources();
    }
}

void H3DiTEngine::load_lora(const std::string& h3lora_path) {
    if (!impl_) throw std::runtime_error("H3DiTEngine::load_lora called before init()");
    impl_->load_lora(h3lora_path);
}

void H3DiTEngine::clear_lora() {
    if (impl_) impl_->clear_lora();
}

bool H3DiTEngine::has_lora() const {
    return impl_ && impl_->lora_loaded;
}

size_t H3DiTEngine::lora_bytes_per_die() const {
    return impl_ ? impl_->lora_bytes_die0 : 0;
}

size_t H3DiTEngine::weight_bytes_per_die() const {
    return impl_ ? impl_->weight_bytes_die0 : 0;
}

void H3DiTEngine::init(const std::string& h3bin_path, bool enable_sp2) {
    delete impl_;
    impl_ = new Impl();
    impl_->sp2 = enable_sp2;
    sp2_ = enable_sp2;
    if (!impl_->loader.open(h3bin_path)) {
        last_err_ = impl_->loader.last_error();
        throw std::runtime_error(last_err_);
    }
    // Pre-allocate 512 MiB workspace so DieContext::ensure_workspace never frees workspace_ptr mid-stream
    // (aclnnMm trans_b=true on TokenRefiner fc1 [5376x28672] needs 296 MiB > default 64 MiB).
    if (!impl_->env.init(enable_sp2 ? 2 : 1, 512ULL << 20)) {
        last_err_ = impl_->env.last_error();
        throw std::runtime_error(last_err_);
    }
    impl_->env_ready = true;
    if (enable_sp2) {
        impl_->p2p = std::make_unique<P2PComm>(impl_->env);
    }
    impl_->lin = std::make_unique<LinearRunner>(impl_->env, impl_->cache);
    impl_->attn = std::make_unique<AttentionRunner>(impl_->env, impl_->cache, impl_->p2p.get());
    impl_->upload_all();
}

std::vector<float> H3DiTEngine::run_token_refiner(const std::vector<float>& text_embeds_5120,
                                                  int32_t text_len) {
    if (!impl_ || !impl_->env_ready) throw std::runtime_error("H3DiTEngine::init not called");
    auto out_f16 = impl_->run_token_refiner_f16(text_embeds_5120, text_len);
    const float* lut = f16_lut();
    std::vector<float> out(out_f16.size());
    for (size_t i = 0; i < out_f16.size(); ++i) out[i] = lut[out_f16[i]];
    return out;
}

DitOutput H3DiTEngine::forward_step(const DitInput& in, const DebugDump* dump) {
    if (!impl_ || !impl_->env_ready) throw std::runtime_error("H3DiTEngine::init not called");
    auto t_start = std::chrono::steady_clock::now();
    auto& E = *impl_;
    const float* lut = f16_lut();

    const int32_t text_dim_in = in.text_embeds_refined ? kHidden : kTextDim;
    if (in.text_embeds.empty() || (in.text_embeds.size() % (size_t)text_dim_in) != 0) {
        throw std::runtime_error("forward_step: invalid text_embeds size");
    }
    const int32_t text_len = (int32_t)(in.text_embeds.size() / (size_t)text_dim_in);
    const int32_t T = in.latent_t;
    const int32_t Hh = in.latent_h;
    const int32_t Ww = in.latent_w;
    const int32_t AT = in.audio_t;
    if (T <= 0 || Hh <= 0 || Ww <= 0 || (Hh % 2) != 0 || (Ww % 2) != 0 || AT < 0) {
        throw std::runtime_error("forward_step: invalid latent dims (require T>0, even Hh/Ww>0, AT>=0)");
    }

    PackedLayout layout = PackedLayout::build(text_len, T, Hh, Ww, AT, in.refs);
    const int32_t S = layout.seq_len;
    if (S <= 0) {
        throw std::runtime_error("forward_step: empty packed sequence (S<=0)");
    }
    const double sigma_v = std::max(1e-6, (double)in.sigma);
    const double t_v = 1.0 - sigma_v;
    const double t_a = 1.0 - time_shift_sigma(sigma_v, (double)in.shift_v, (double)in.shift_a);

    std::map<std::string, double> seg_t = {
        {"text", t_v},
        {"video", t_v},
        {"audio", t_a},
        {"cond", std::max(t_v, (double)kVisualCondTimestep)},
        {"ref_img", std::max(t_v, (double)kVisualCondTimestep)},
        {"cond_audio", std::max(t_a, (double)kAudioCondTimestep)},
        {"ref_audio", std::max(t_a, (double)kAudioCondTimestep)},
    };
    std::set<double> uniq;
    uniq.insert(t_v);
    uniq.insert(t_a);
    for (const auto& s : layout.segments) uniq.insert(seg_t.at(s.kind));
    std::vector<double> unique_t(uniq.begin(), uniq.end());
    std::sort(unique_t.begin(), unique_t.end());
    std::map<double, int32_t> t_row;
    for (size_t k = 0; k < unique_t.size(); ++k) t_row[unique_t[k]] = (int32_t)k;
    const int32_t Nt = (int32_t)unique_t.size();

    // Per-token modulation row index into [Nt * 3, 6, 5376].
    std::vector<int32_t> row_idx((size_t)S);
    for (const auto& s : layout.segments) {
        int32_t row_base = t_row.at(seg_t.at(s.kind)) * 3;
        if (s.kind == "text" && (int32_t)in.token_tags.size() >= text_len) {
            for (int32_t i = s.start; i < s.stop; ++i) {
                row_idx[i] = row_base + (int32_t)in.token_tags[i - s.start];
            }
        } else {
            for (int32_t i = s.start; i < s.stop; ++i) {
                row_idx[i] = row_base + s.kind_tag;
            }
        }
    }

    // 3D mRoPE cos/sin table [S, 96] FP32 (cos[48], sin[48] per token).
    std::vector<float> cos_sin((size_t)S * 2 * kRotHalf);
    {
        const float* inv_freq = E.host_f32.at("rope.inv_freq").data();
        for (int32_t i = 0; i < S; ++i) {
            float half[kRotHalf];
            for (int a = 0; a < 3; ++a) {
                float p = (float)layout.position_ids[(size_t)i * 3 + a];
                for (int j = 0; j < 16; ++j) half[a * 16 + j] = p * inv_freq[j];
            }
            float* dst = cos_sin.data() + (size_t)i * 2 * kRotHalf;
            for (int j = 0; j < kRotHalf; ++j) {
                dst[j] = std::cos(half[j]);
                dst[kRotHalf + j] = std::sin(half[j]);
            }
        }
    }

    // AdaLN time spline table lookup [Nt, 8] FP32.
    std::vector<float> t_emb((size_t)Nt * 8);
    {
        std::vector<float> tv(Nt);
        for (int32_t k = 0; k < Nt; ++k) tv[k] = (float)unique_t[k];
        h3_adaln_spline_lerp_f32(E.host_f32.at("adaln_t_table").data(),
                                 1025, 8, tv.data(), (uint32_t)Nt, t_emb.data());
    }

    // Determine SP-2 token split (safe for all S >= 2).
    const bool use_sp2 = E.sp2 && (S >= 2);
    const int32_t ndies = use_sp2 ? 2 : 1;
    int32_t S0 = S, S1 = 0;
    if (use_sp2) {
        if (S >= 64) {
            S0 = (((S + 1) / 2) + 15) & ~15;
            if (S0 >= S) S0 = S / 2;
        } else {
            S0 = S / 2;
        }
        S1 = S - S0;
    }
    auto die_M = [&](int d) -> int32_t { return d == 0 ? S0 : S1; };
    auto die_off = [&](int d) -> int32_t { return d == 0 ? 0 : S0; };

    const SparseAttnConfig sparse_cfg = read_sparse_config();
    std::vector<std::vector<uint8_t>> sparse_host((size_t)ndies);
    for (int d = 0; d < ndies; ++d) {
        size_t need_sparse = 0;
        if (sparse_cfg.enabled) {
            double keep_r = 1.0;
            build_3d_sparse_block_mask(layout, die_off(d), die_M(d), S, kNumHeads,
                                       sparse_cfg, sparse_host[d], &keep_r);
            need_sparse = sparse_host[d].size();
            if (d == 0 && !E.sparse_logged) {
                std::fprintf(stderr,
                    "[H3-Sparse] 3D block-sparse active: %.1f%% tiles kept (%.2fx attn skip) "
                    "window_t=%d stride_t=%d dense=[0..%d, %d..%d]\n",
                    keep_r * 100.0, (keep_r > 0.0 ? 1.0 / keep_r : 1.0),
                    sparse_cfg.window_t, sparse_cfg.stride_t,
                    sparse_cfg.dense_head - 1, kNumLayers - sparse_cfg.dense_tail, kNumLayers - 1);
                E.sparse_logged = true;
            }
        }
        E.ensure_step_bufs(d, die_M(d), S, Nt, use_sp2, need_sparse);
        E.env.memcpy_h2d(d, E.step_bufs[d].ridx,
                         row_idx.data() + die_off(d), (size_t)die_M(d) * 4);
        E.env.memcpy_h2d(d, E.step_bufs[d].cs,
                         cos_sin.data() + (size_t)die_off(d) * 2 * kRotHalf,
                         (size_t)die_M(d) * 2 * kRotHalf * 4);
        if (need_sparse > 0) {
            E.env.memcpy_h2d(d, E.step_bufs[d].sparse_mask,
                             sparse_host[d].data(), need_sparse);
        }
    }

    // ---- 1) TokenRefiner (Die 0) ----
    std::vector<uint16_t> text_f16((size_t)text_len * kHidden);
    if (in.text_embeds_refined) {
        for (size_t i = 0; i < text_f16.size(); ++i) {
            text_f16[i] = f32_to_f16_bits(in.text_embeds[i]);
        }
    } else {
        text_f16 = E.run_token_refiner_f16(in.text_embeds, text_len);
    }
    if (dump && !dump->dir.empty()) {
        std::vector<float> host(text_f16.size());
        for (size_t i = 0; i < host.size(); ++i) host[i] = lut[text_f16[i]];
        write_f32_file(dump->dir + "/token_refiner_out.bin", host.data(), host.size());
    }

    // ---- 2) Patchify + Embed video & audio + Pack initial sequence (scaled by inv_s) ----
    std::vector<float> video_rows = patchify_video(in.x_latent.data(), kVideoCh, T, Hh, Ww);
    std::vector<float> cond_video_rows;
    for (const auto& blk : in.refs) {
        if (blk.kind == RefKind::kImage || blk.kind == RefKind::kVideo ||
            blk.kind == RefKind::kVideoAudio) {
            std::vector<float> pr = patchify_video(
                blk.video_latent.data(), kVideoCh, blk.latent_t, blk.latent_h, blk.latent_w);
            if (in.visual_cond_noise_aug) {
                // ComfyUI model.py:576: each ref intentionally restarts the same RNG stream.
                std::mt19937_64 rng((uint64_t)in.seed);
                std::normal_distribution<float> gauss(0.0f, 1.0f);
                for (float& v : pr) {
                    v = kVisualCondTimestep * v + (1.0f - kVisualCondTimestep) * gauss(rng);
                }
            }
            cond_video_rows.insert(cond_video_rows.end(), pr.begin(), pr.end());
        }
    }
    const size_t n_img_rows = layout.img_pos.size();
    std::vector<uint16_t> all_video_f16(n_img_rows * kVideoCh * 4);
    {
        size_t vi = 0, ci = 0;
        for (size_t i = 0; i < n_img_rows; ++i) {
            const float* src = layout.img_update[i]
                ? (video_rows.data() + vi * kVideoCh * 4)
                : (cond_video_rows.data() + ci * kVideoCh * 4);
            uint16_t* dst = all_video_f16.data() + i * kVideoCh * 4;
            for (int32_t j = 0; j < kVideoCh * 4; ++j) dst[j] = f32_to_f16_bits(src[j]);
            if (layout.img_update[i]) vi++; else ci++;
        }
    }

    const size_t n_aud_rows = layout.audio_pos.size();
    std::vector<uint16_t> all_audio_f16(n_aud_rows * kAudioCh);
    if (n_aud_rows > 0) {
        std::vector<float> audio_rows = pack_audio_rows(in.audio_latent.data(), kAudioCh, AT);
        std::vector<float> cond_audio_rows;
        for (const auto& blk : in.refs) {
            if (blk.ref_audio_t > 0 && !blk.audio_latent.empty()) {
                auto pr = pack_audio_rows(blk.audio_latent.data(), kAudioCh, blk.ref_audio_t);
                cond_audio_rows.insert(cond_audio_rows.end(), pr.begin(), pr.end());
            }
        }
        size_t ti = 0, ci = 0;
        for (size_t i = 0; i < n_aud_rows; ++i) {
            const float* src = layout.audio_update[i]
                ? (audio_rows.data() + ti * kAudioCh)
                : (cond_audio_rows.data() + ci * kAudioCh);
            uint16_t* dst = all_audio_f16.data() + i * kAudioCh;
            for (int32_t j = 0; j < kAudioCh; ++j) dst[j] = f32_to_f16_bits(src[j]);
            if (layout.audio_update[i]) ti++; else ci++;
        }
    }

    std::vector<uint16_t> ve_f16(n_img_rows * kHidden);
    std::vector<uint16_t> ae_f16(n_aud_rows * kHidden);
    {
        E.env.die(0).set_current();
        if (n_img_rows > 0) {
            void* d_vr = E.env.alloc_device(0, all_video_f16.size() * 2);
            void* d_ve = E.env.alloc_device(0, ve_f16.size() * 2);
            E.env.memcpy_h2d(0, d_vr, all_video_f16.data(), all_video_f16.size() * 2);
            const auto& w = E.dies[0].at("video_patch_proj");
            E.lin->mm_fp16(0, d_vr, w.w_f16, d_ve, (int64_t)n_img_rows, w.K, w.N, /*trans_b=*/true);
            E.env.die(0).sync_compute();
            E.env.memcpy_d2h(0, ve_f16.data(), d_ve, ve_f16.size() * 2);
            E.env.free_device(0, d_vr);
            E.env.free_device(0, d_ve);
        }
        if (n_aud_rows > 0) {
            void* d_ar = E.env.alloc_device(0, all_audio_f16.size() * 2);
            void* d_ae = E.env.alloc_device(0, ae_f16.size() * 2);
            E.env.memcpy_h2d(0, d_ar, all_audio_f16.data(), all_audio_f16.size() * 2);
            const auto& w = E.dies[0].at("audio_patch_proj");
            E.lin->mm_fp16(0, d_ar, w.w_f16, d_ae, (int64_t)n_aud_rows, w.K, w.N, /*trans_b=*/true);
            E.env.die(0).sync_compute();
            E.env.memcpy_d2h(0, ae_f16.data(), d_ae, ae_f16.size() * 2);
            E.env.free_device(0, d_ar);
            E.env.free_device(0, d_ae);
        }
    }

    // Assemble packed h_scaled = h * kInvResidualScale [S, 5376] FP16.
    std::vector<uint16_t> h_scaled_f16((size_t)S * kHidden);
    {
        const auto& v_bias = E.host_f32.at("video_patch_proj.bias");
        const auto& a_bias = E.host_f32.at("audio_patch_proj.bias");
        size_t voff = 0, aoff = 0;
        for (const auto& s : layout.segments) {
            int32_t n = s.stop - s.start;
            if (s.kind == "text") {
                for (int32_t r = 0; r < n; ++r) {
                    const uint16_t* src = text_f16.data() + (size_t)r * kHidden;
                    uint16_t* dst = h_scaled_f16.data() + (size_t)(s.start + r) * kHidden;
                    for (int32_t c = 0; c < kHidden; ++c) {
                        dst[c] = f32_to_f16_bits(lut[src[c]] * kInvResidualScale);
                    }
                }
            } else if (s.kind == "cond" || s.kind == "ref_img" || s.kind == "video") {
                for (int32_t r = 0; r < n; ++r) {
                    const uint16_t* src = ve_f16.data() + (voff + r) * kHidden;
                    uint16_t* dst = h_scaled_f16.data() + (size_t)(s.start + r) * kHidden;
                    for (int32_t c = 0; c < kHidden; ++c) {
                        dst[c] = f32_to_f16_bits((lut[src[c]] + v_bias[c]) * kInvResidualScale);
                    }
                }
                voff += (size_t)n;
            } else {
                for (int32_t r = 0; r < n; ++r) {
                    const uint16_t* src = ae_f16.data() + (aoff + r) * kHidden;
                    uint16_t* dst = h_scaled_f16.data() + (size_t)(s.start + r) * kHidden;
                    for (int32_t c = 0; c < kHidden; ++c) {
                        dst[c] = f32_to_f16_bits((lut[src[c]] + a_bias[c]) * kInvResidualScale);
                    }
                }
                aoff += (size_t)n;
            }
        }
    }

    for (int d = 0; d < ndies; ++d) {
        E.env.memcpy_h2d(d, E.step_bufs[d].x,
                         h_scaled_f16.data() + (size_t)die_off(d) * kHidden,
                         (size_t)die_M(d) * kHidden * 2);
    }

    // ---- 3) 50 DiT Blocks ----
    // Pre-upload all 50 blocks' AdaLN modulation tables once when mod_slots == kNumLayers
    // (saves 50 per-block H2Ds and eliminates per-block host sync bubbles).
    const size_t mod_blk_elems = (size_t)Nt * 3 * 6 * kHidden;
    const size_t mod_blk_bytes = mod_blk_elems * 2;
    const bool preupload_all_mods = (E.step_bufs[0].mod_slots >= kNumLayers);
    std::vector<uint16_t> mod_host;
    if (preupload_all_mods) {
        mod_host.resize((size_t)kNumLayers * mod_blk_elems);
        for (int blk = 0; blk < kNumLayers; ++blk) {
            const auto& ad = E.blk_adaln[blk];
            compute_adaln_mod_f16(t_emb.data(), Nt, ad.w_f16, ad.b_f16, ad.N,
                                  mod_host.data() + (size_t)blk * mod_blk_elems);
        }
        for (int d = 0; d < ndies; ++d) {
            E.env.memcpy_h2d(d, E.step_bufs[d].mod_table, mod_host.data(),
                             (size_t)kNumLayers * mod_blk_bytes);
        }
    } else {
        mod_host.resize(mod_blk_elems);
    }

    // TaylorSeer trunk-delta skip check (modes 1 and 2, only active inside sample_euler).
    constexpr int kTaylorStart = 4;
    constexpr int kTaylorEnd = 46; // skips blocks [4..45] (42/50 = 84% of DiT compute)
    auto is_taylor_skip_step = [&]() -> bool {
        if (dump && !dump->dir.empty()) return false;
        if (E.taylor.mode != 1 && E.taylor.mode != 2) return false;
        if (E.taylor.step_idx < 0 || E.taylor.captured_count < 2) return false;
        int s = E.taylor.step_idx;
        int n = E.taylor.total_steps;
        if (s <= 1 || s >= n - 1) return false;
        if (E.taylor.mode == 1) return (s == 3 || s == 5);
        return (s == 3 || s == 5 || s == 6);
    };
    const bool taylor_trunk_active =
        ((E.taylor.mode == 1 || E.taylor.mode == 2) &&
         E.taylor.step_idx >= 0 && (!dump || dump->dir.empty()));
    const bool taylor_skip_this_step = is_taylor_skip_step();
    std::vector<std::vector<float>> taylor_h_before((size_t)ndies);

    for (int blk = 0; blk < kNumLayers; ++blk) {
        // TaylorSeer trunk-delta hook right before block kTaylorStart
        if (taylor_trunk_active && blk == kTaylorStart) {
            for (int d = 0; d < ndies; ++d) {
                int32_t M = die_M(d);
                E.env.die(d).sync_compute();
                std::vector<uint16_t> h_f16((size_t)M * kHidden);
                E.env.memcpy_d2h(d, h_f16.data(), E.step_bufs[d].x, h_f16.size() * 2);
                if (taylor_skip_this_step &&
                    E.taylor.delta_last[d].size() == h_f16.size() &&
                    E.taylor.delta_prev[d].size() == h_f16.size()) {
                    float denom = E.taylor.sigma_last - E.taylor.sigma_prev;
                    float ratio = (std::abs(denom) > 1e-6f)
                                  ? ((in.sigma - E.taylor.sigma_last) / denom) : 0.0f;
                    ratio = std::max(-0.5f, std::min(1.5f, ratio));
                    const auto& dl = E.taylor.delta_last[d];
                    const auto& dp = E.taylor.delta_prev[d];
                    for (size_t i = 0; i < h_f16.size(); ++i) {
                        float pred_delta = dl[i] + (dl[i] - dp[i]) * ratio;
                        h_f16[i] = f32_to_f16_bits(lut[h_f16[i]] + pred_delta);
                    }
                    E.env.memcpy_h2d(d, E.step_bufs[d].x, h_f16.data(), h_f16.size() * 2);
                } else {
                    taylor_h_before[d].resize(h_f16.size());
                    for (size_t i = 0; i < h_f16.size(); ++i) {
                        taylor_h_before[d][i] = lut[h_f16[i]];
                    }
                }
            }
            if (taylor_skip_this_step) {
                blk = kTaylorEnd - 1; // loop increment advances to kTaylorEnd
                continue;
            }
        }

        const void* mod_ptr0 = nullptr;
        const void* mod_ptr1 = nullptr;
        bool sync_blk = !preupload_all_mods;
        if (preupload_all_mods) {
            mod_ptr0 = static_cast<const uint8_t*>(E.step_bufs[0].mod_table) + (size_t)blk * mod_blk_bytes;
            if (use_sp2) {
                mod_ptr1 = static_cast<const uint8_t*>(E.step_bufs[1].mod_table) + (size_t)blk * mod_blk_bytes;
            }
        } else {
            const auto& ad = E.blk_adaln[blk];
            compute_adaln_mod_f16(t_emb.data(), Nt, ad.w_f16, ad.b_f16, ad.N, mod_host.data());
            size_t slot = (size_t)(blk & 1);
            for (int d = 0; d < ndies; ++d) {
                uint8_t* dst = static_cast<uint8_t*>(E.step_bufs[d].mod_table) + slot * mod_blk_bytes;
                E.env.memcpy_h2d(d, dst, mod_host.data(), (size_t)Nt * (size_t)ad.N * 2);
            }
            mod_ptr0 = static_cast<const uint8_t*>(E.step_bufs[0].mod_table) + slot * mod_blk_bytes;
            if (use_sp2) {
                mod_ptr1 = static_cast<const uint8_t*>(E.step_bufs[1].mod_table) + slot * mod_blk_bytes;
            }
        }

        const bool use_sparse_blk =
            sparse_cfg.enabled &&
            blk >= sparse_cfg.dense_head &&
            blk < (kNumLayers - sparse_cfg.dense_tail);
        const void* mask0 = use_sparse_blk ? E.step_bufs[0].sparse_mask : nullptr;
        const void* mask1 = (use_sparse_blk && use_sp2) ? E.step_bufs[1].sparse_mask : nullptr;

        if (!use_sp2) {
            E.dit_block_1die(blk, S0, mod_ptr0, mask0, sync_blk);
        } else {
            E.dit_block_sp2(blk, S0, S1, mod_ptr0, mod_ptr1, mask0, mask1, sync_blk);
        }

        // Capture full-step trunk delta right after block kTaylorEnd - 1
        if (taylor_trunk_active && !taylor_skip_this_step && blk == kTaylorEnd - 1) {
            for (int d = 0; d < ndies; ++d) {
                int32_t M = die_M(d);
                E.env.die(d).sync_compute();
                std::vector<uint16_t> h_f16((size_t)M * kHidden);
                E.env.memcpy_d2h(d, h_f16.data(), E.step_bufs[d].x, h_f16.size() * 2);
                E.taylor.delta_prev[d] = std::move(E.taylor.delta_last[d]);
                E.taylor.delta_last[d].resize(h_f16.size());
                const auto& hb = taylor_h_before[d];
                for (size_t i = 0; i < h_f16.size(); ++i) {
                    E.taylor.delta_last[d][i] = lut[h_f16[i]] - hb[i];
                }
            }
            E.taylor.sigma_prev = E.taylor.sigma_last;
            E.taylor.sigma_last = in.sigma;
            E.taylor.captured_count++;
        }

        if (dump && !dump->dir.empty() && (blk == 0 || blk == 24 || blk == 49)) {
            std::vector<float> host((size_t)S * kHidden);
            for (int d = 0; d < ndies; ++d) {
                int32_t M = die_M(d);
                std::vector<uint16_t> part((size_t)M * kHidden);
                E.env.die(d).sync_compute();
                E.env.memcpy_d2h(d, part.data(), E.step_bufs[d].x, part.size() * 2);
                float* dst = host.data() + (size_t)die_off(d) * kHidden;
                for (size_t i = 0; i < part.size(); ++i) {
                    dst[i] = lut[part[i]] * kResidualScale;
                }
            }
            write_f32_file(dump->dir + "/block_" + std::to_string(blk) + "_out.bin",
                           host.data(), host.size());
        }
    }
    // Ensure all 50 blocks have finished on every die before FinalLayer reads step_bufs[d].x.
    for (int d = 0; d < ndies; ++d) {
        E.env.die(d).sync_compute();
    }

    // ---- 4) FinalLayer (Die 0) ----
    // Gather x_49_scaled [S, 5376] FP16 from dies so any SP-2 split works seamlessly.
    std::vector<uint16_t> x_final_f16((size_t)S * kHidden);
    for (int d = 0; d < ndies; ++d) {
        int32_t M = die_M(d);
        E.env.die(d).sync_compute();
        E.env.memcpy_d2h(d, x_final_f16.data() + (size_t)die_off(d) * kHidden,
                         E.step_bufs[d].x, (size_t)M * kHidden * 2);
    }

    DitOutput out;
    {
        E.env.die(0).set_current();
        const auto& fad = E.final_adaln;
        std::vector<uint16_t> fmod_host((size_t)Nt * (size_t)fad.N);
        compute_adaln_mod_f16(t_emb.data(), Nt, fad.w_f16, fad.b_f16, fad.N, fmod_host.data());
        void* d_fmod = E.env.alloc_device(0, fmod_host.size() * 2);
        E.env.memcpy_h2d(0, d_fmod, fmod_host.data(), fmod_host.size() * 2);

        auto find_seg = [&](const std::string& kind) -> const Segment& {
            for (const auto& s : layout.segments) {
                if (s.kind == kind) return s;
            }
            throw std::runtime_error("missing segment: " + kind);
        };

        auto run_head = [&](const Segment& seg, int32_t t_row_val,
                            const std::string& wname, std::vector<float>& dst_rows) {
            int32_t M = seg.stop - seg.start;
            const auto& w = E.dies[0].at(wname);
            const auto& bias = E.host_f32.at(wname + ".bias");

            void* d_seg  = E.env.alloc_device(0, (size_t)M * kHidden * 2);
            void* d_ridx = E.env.alloc_device(0, (size_t)M * 4);
            void* d_h    = E.env.alloc_device(0, (size_t)M * kHidden * 2);
            void* d_out  = E.env.alloc_device(0, (size_t)M * (size_t)w.N * 2);

            E.env.memcpy_h2d(0, d_seg, x_final_f16.data() + (size_t)seg.start * kHidden,
                             (size_t)M * kHidden * 2);
            std::vector<int32_t> ridx((size_t)M, t_row_val);
            E.env.memcpy_h2d(0, d_ridx, ridx.data(), ridx.size() * 4);

            h3_adaln_modulate(E.env.die(0).compute_stream, d_seg,
                              E.dies[0].at("final_layer.norm.weight").w_f16,
                              d_fmod, d_ridx, d_h,
                              (uint32_t)M, kHidden, 2, 0, 1, kScaledNormEps);
            E.lin->mm_fp16(0, d_h, w.w_f16, d_out, M, w.K, w.N, /*trans_b=*/true, /*out_fp32=*/false);
            E.env.die(0).sync_compute();

            std::vector<uint16_t> out_f16((size_t)M * (size_t)w.N);
            E.env.memcpy_d2h(0, out_f16.data(), d_out, out_f16.size() * 2);
            E.env.free_device(0, d_seg);
            E.env.free_device(0, d_ridx);
            E.env.free_device(0, d_h);
            E.env.free_device(0, d_out);

            dst_rows.resize((size_t)M * (size_t)w.N);
            for (int32_t m = 0; m < M; ++m) {
                for (int32_t n = 0; n < w.N; ++n) {
                    dst_rows[(size_t)m * (size_t)w.N + n] = lut[out_f16[(size_t)m * (size_t)w.N + n]] + bias[n];
                }
            }
        };

        std::vector<float> v_rows, a_rows;
        run_head(find_seg("video"), t_row.at(seg_t.at("video")), "final_layer.video_out", v_rows);
        if (AT > 0) {
            run_head(find_seg("audio"), t_row.at(seg_t.at("audio")), "final_layer.audio_out", a_rows);
        }
        E.env.free_device(0, d_fmod);

        // Return ComfyUI negated velocity [-video_out, -audio_out].
        out.v_video.assign((size_t)kVideoCh * T * Hh * Ww, 0.0f);
        unpatchify_video(v_rows.data(), T, Hh / 2, Ww / 2, kVideoCh, out.v_video.data(), /*negate=*/true);

        if (AT > 0) {
            out.v_audio.assign((size_t)kAudioCh * 2 * AT, 0.0f);
            unpack_audio_rows(a_rows.data(), kAudioCh, AT, out.v_audio.data(), /*negate=*/true);
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    out.step_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    if (dump && !dump->dir.empty()) {
        if (dump->raw_head_sign) {
            std::vector<float> rv(out.v_video.size()), ra(out.v_audio.size());
            for (size_t i = 0; i < rv.size(); ++i) rv[i] = -out.v_video[i];
            for (size_t i = 0; i < ra.size(); ++i) ra[i] = -out.v_audio[i];
            write_f32_file(dump->dir + "/final_v_video.bin", rv.data(), rv.size());
            write_f32_file(dump->dir + "/final_v_audio.bin", ra.data(), ra.size());
        } else {
            write_f32_file(dump->dir + "/final_v_video.bin", out.v_video.data(), out.v_video.size());
            write_f32_file(dump->dir + "/final_v_audio.bin", out.v_audio.data(), out.v_audio.size());
        }
    }
    return out;
}

std::vector<double> H3DiTEngine::sample_euler(
    std::vector<float>& x_video,
    std::vector<float>& x_audio,
    const std::vector<float>& text_embeds,
    const std::vector<int64_t>& token_tags,
    const std::vector<RefBlock>& refs,
    int32_t latent_t, int32_t latent_h, int32_t latent_w, int32_t audio_t,
    const SampleConfig& cfg) {
    if (!impl_ || !impl_->env_ready) throw std::runtime_error("H3DiTEngine::init not called");
    const int32_t text_len = (int32_t)(text_embeds.size() / kTextDim);
    // Run TokenRefiner ONCE and reuse across all Euler steps.
    std::vector<float> refined_text = run_token_refiner(text_embeds, text_len);

    auto gv = build_shifted_sigmas(cfg.steps, (double)cfg.shift_v);
    auto ga = build_shifted_sigmas(cfg.steps, (double)cfg.shift_a);

    const int32_t taylor_mode = read_taylor_mode();
    const int ndies = impl_->env.num_dies();
    impl_->taylor.reset(taylor_mode, cfg.steps, ndies);
    if (taylor_mode > 0) {
        std::fprintf(stderr, "[H3-TaylorSeer] mode=%d enabled across %d steps\n",
                     taylor_mode, cfg.steps);
    }

    // Velocity-space history for H3_TAYLOR_MODE=3
    std::vector<float> v_vid_prev, v_vid_last, v_aud_prev, v_aud_last;
    float vel_sigma_prev = 0.0f, vel_sigma_last = 0.0f;
    int32_t vel_captured = 0;

    std::vector<double> times;
    times.reserve((size_t)cfg.steps);
    for (int32_t i = 0; i < cfg.steps; ++i) {
        impl_->taylor.step_idx = i;
        DitOutput out;

        bool vel_skip = (taylor_mode == 3 && vel_captured >= 2 &&
                         (i == 3 || i == 5 || i == 6) && i < cfg.steps - 1);
        if (vel_skip) {
            auto t0 = std::chrono::steady_clock::now();
            float denom = vel_sigma_last - vel_sigma_prev;
            float ratio = (std::abs(denom) > 1e-6f)
                          ? (((float)gv[i] - vel_sigma_last) / denom) : 0.0f;
            ratio = std::max(-0.5f, std::min(1.5f, ratio));
            out.v_video.resize(v_vid_last.size());
            for (size_t k = 0; k < out.v_video.size(); ++k) {
                out.v_video[k] = v_vid_last[k] + (v_vid_last[k] - v_vid_prev[k]) * ratio;
            }
            out.v_audio.resize(v_aud_last.size());
            for (size_t k = 0; k < out.v_audio.size(); ++k) {
                out.v_audio[k] = v_aud_last[k] + (v_aud_last[k] - v_aud_prev[k]) * ratio;
            }
            auto t1 = std::chrono::steady_clock::now();
            out.step_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        } else {
            DitInput in;
            in.x_latent = x_video;
            in.audio_latent = x_audio;
            in.text_embeds = refined_text;
            in.text_embeds_refined = true;
            in.token_tags = token_tags;
            in.refs = refs;
            in.latent_t = latent_t;
            in.latent_h = latent_h;
            in.latent_w = latent_w;
            in.audio_t = audio_t;
            in.sigma = (float)gv[i];
            in.shift_v = cfg.shift_v;
            in.shift_a = cfg.shift_a;
            in.seed = cfg.seed;
            in.visual_cond_noise_aug = cfg.visual_cond_noise_aug;

            out = forward_step(in);
            if (taylor_mode == 3) {
                v_vid_prev = std::move(v_vid_last);
                v_vid_last = out.v_video;
                v_aud_prev = std::move(v_aud_last);
                v_aud_last = out.v_audio;
                vel_sigma_prev = vel_sigma_last;
                vel_sigma_last = (float)gv[i];
                vel_captured++;
            }
        }
        times.push_back(out.step_ms);

        // out.v_video / out.v_audio are ComfyUI dx/dsigma = -head_out.
        const float dsv = (float)(gv[i + 1] - gv[i]);
        const float dsa = (float)(ga[i + 1] - ga[i]);
        for (size_t k = 0; k < x_video.size(); ++k) {
            x_video[k] += dsv * out.v_video[k];
        }
        for (size_t k = 0; k < x_audio.size(); ++k) {
            x_audio[k] += dsa * out.v_audio[k];
        }
    }
    impl_->taylor.reset(0, 0, ndies);
    return times;
}

std::vector<double> H3DiTEngine::sample_turbo_8step(
    std::vector<float>& x_video,
    std::vector<float>& x_audio,
    const std::vector<float>& text_embeds,
    const std::vector<int64_t>& token_tags,
    const std::vector<RefBlock>& refs,
    int32_t latent_t, int32_t latent_h, int32_t latent_w, int32_t audio_t,
    int64_t seed, float shift_v, float shift_a) {
    SampleConfig cfg;
    cfg.steps = 8;
    cfg.shift_v = shift_v;
    cfg.shift_a = shift_a;
    cfg.seed = seed;
    return sample_euler(x_video, x_audio, text_embeds, token_tags, refs,
                        latent_t, latent_h, latent_w, audio_t, cfg);
}

} // namespace h3
