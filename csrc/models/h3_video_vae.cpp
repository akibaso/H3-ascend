#include "h3_video_vae.h"

#include "attention.h"
#include "h3_kernels.h"
#include "h3_m2_common.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace h3 {
namespace {

constexpr float kImgMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kImgStd[3]  = {0.229f, 0.224f, 0.225f};
constexpr int64_t kClipLen = 17;
constexpr int64_t kTokenDrop = 3;
constexpr int64_t kVaeRatio = 16;
constexpr int64_t kVaeRatioT = 4;
constexpr int64_t kTileSize = 256;
constexpr int64_t kTileOverlapMin = 64;
constexpr int64_t kFramePrePad = 3;      // (-17) % 4
constexpr int64_t kTokensChunkSize = 5;  // ceil(17 / 4)
constexpr int64_t kTokenOverlap = 2;     // (-3) % 5
constexpr int64_t kFrameOverlap = 5;     // 2 * 4 - 3

struct TilePlan {
    std::vector<int64_t> starts;
    std::vector<int64_t> lengths;
    std::vector<int64_t> overlaps; // size = max(0, N - 1)
};

TilePlan split_tiles(int64_t input_len) {
    TilePlan p;
    if (kTileSize >= input_len) {
        p.starts = {0};
        p.lengths = {input_len};
        return p;
    }
    int64_t N = (input_len + kTileSize - 1) / kTileSize;
    int64_t remaining = 0;
    while (true) {
        p.overlaps.assign(static_cast<size_t>(N - 1), kTileOverlapMin);
        int64_t sum_ov = (N - 1) * kTileOverlapMin;
        remaining = kTileSize * N - sum_ov - input_len;
        if (remaining < 0) ++N;
        else break;
    }
    int64_t rem_units = remaining / kVaeRatio;
    for (int64_t i = 0; i < rem_units; ++i) {
        p.overlaps[static_cast<size_t>(i % (N - 1))] += kVaeRatio;
    }
    p.starts.push_back(0);
    for (int64_t i = 0; i < N - 1; ++i) {
        p.starts.push_back(p.starts.back() + kTileSize - p.overlaps[static_cast<size_t>(i)]);
    }
    p.lengths.assign(static_cast<size_t>(N), kTileSize);
    return p;
}

void compute_temporal_chunks(int64_t z_len, int64_t& pad_tokens, int64_t& num_chunks) {
    int64_t pseudo = z_len + kTokenDrop;
    pad_tokens = (((-pseudo) % kTokensChunkSize) + kTokensChunkSize) % kTokensChunkSize;
    pseudo += pad_tokens;
    num_chunks = pseudo / kTokensChunkSize - (kTokenDrop > 0 ? 1 : 0);
    if (num_chunks < 1) {
        pad_tokens += kTokensChunkSize;
        num_chunks += 1;
    }
}

int64_t compute_temporal_pad_frames(int64_t z_len_padded, int64_t pad_tokens) {
    if (pad_tokens <= 0) return 0;
    const int64_t intra_tail = kClipLen % kVaeRatioT; // 1
    if (intra_tail == 0) return pad_tokens * kVaeRatioT;
    const int64_t z_before = z_len_padded - pad_tokens;
    int64_t frames = 0;
    for (int64_t k = 0; k < pad_tokens; ++k) {
        frames += ((z_before + k) % kTokensChunkSize == 0) ? intra_tail : kVaeRatioT;
    }
    return frames;
}

// TemporalIsolatedGroupNorm(num_groups=32, eps=1e-6) + optional SiLU (non-destructive).
std::vector<float> gn_silu_host(const std::vector<float>& x, int64_t C, int64_t T, int64_t H, int64_t W,
                                const float* gamma, const float* beta, bool apply_silu) {
    constexpr int64_t G = 32;
    const int64_t cg = C / G;
    const int64_t HW = H * W;
    const int64_t group_n = cg * HW;
    std::vector<float> y(x.size());
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t g = 0; g < G; ++g) {
            double sum = 0.0;
            for (int64_t c = g * cg; c < (g + 1) * cg; ++c) {
                const size_t base = (static_cast<size_t>(c) * T + t) * HW;
                for (int64_t hw = 0; hw < HW; ++hw) sum += x[base + hw];
            }
            const double mean = sum / static_cast<double>(group_n);
            double vsum = 0.0;
            for (int64_t c = g * cg; c < (g + 1) * cg; ++c) {
                const size_t base = (static_cast<size_t>(c) * T + t) * HW;
                for (int64_t hw = 0; hw < HW; ++hw) {
                    const double d = static_cast<double>(x[base + hw]) - mean;
                    vsum += d * d;
                }
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(vsum / static_cast<double>(group_n) + 1e-6));
            const float mf = static_cast<float>(mean);
            for (int64_t c = g * cg; c < (g + 1) * cg; ++c) {
                const float gw = gamma[c];
                const float bw = beta[c];
                const size_t base = (static_cast<size_t>(c) * T + t) * HW;
                for (int64_t hw = 0; hw < HW; ++hw) {
                    float v = (x[base + hw] - mf) * inv * gw + bw;
                    if (apply_silu) v = v / (1.0f + std::exp(-v));
                    y[base + hw] = v;
                }
            }
        }
    }
    return y;
}

inline int64_t reflect_idx(int64_t i, int64_t n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * n - 2 - i;
    }
    return i;
}

// CausalConv3d on NPU (FP16 weights, FP16 compute, FP32 host boundary).
// spatial_pad = {left, right, top, bottom} (always reflect mode, matching ComfyUI vae.py:104).
// For T == 1 and kt > 1, uses cached last temporal tap w[:, :, kt-1:kt, :, :] and front=0.
std::vector<float> causal_conv3d(DieContext& dc,
                                 const std::vector<float>& x, int64_t Cin, int64_t T, int64_t H, int64_t W,
                                 const void* w_full, const void* w_t1, const void* bias_f16,
                                 int64_t Cout, int64_t kt, int64_t kh, int64_t kw,
                                 int64_t st_t, int64_t st_h, int64_t st_w,
                                 int64_t pad_t, int64_t pad_l, int64_t pad_r, int64_t pad_top, int64_t pad_bot,
                                 int64_t& To, int64_t& Ho, int64_t& Wo) {
    const bool t1_trunc = (T == 1 && kt > 1 && pad_t > 0);
    const int64_t front = (T == 1) ? 0 : (2 * pad_t);
    const int64_t kt_eff = t1_trunc ? 1 : kt;
    const void* w_use = t1_trunc ? w_t1 : w_full;

    const int64_t Tp = T + front;
    const int64_t Hp = H + pad_top + pad_bot;
    const int64_t Wp = W + pad_l + pad_r;
    To = (Tp - kt_eff) / st_t + 1;
    Ho = (Hp - kh) / st_h + 1;
    Wo = (Wp - kw) / st_w + 1;

    std::vector<uint16_t> xp(static_cast<size_t>(Cin * Tp * Hp * Wp), 0);
    for (int64_t c = 0; c < Cin; ++c) {
        for (int64_t t = 0; t < T; ++t) {
            const size_t src_t = (static_cast<size_t>(c) * T + t) * H * W;
            const size_t dst_t = (static_cast<size_t>(c) * Tp + (t + front)) * Hp * Wp;
            for (int64_t oy = 0; oy < Hp; ++oy) {
                const int64_t sy = reflect_idx(oy - pad_top, H);
                const size_t srow = src_t + static_cast<size_t>(sy) * W;
                const size_t drow = dst_t + static_cast<size_t>(oy) * Wp;
                for (int64_t ox = 0; ox < Wp; ++ox) {
                    const int64_t sx = reflect_idx(ox - pad_l, W);
                    xp[drow + ox] = h3m2::f32_to_f16(x[srow + sx]);
                }
            }
        }
    }

    h3m2::DevBuf dx = h3m2::alloc_dev(dc.device_id, xp.size() * sizeof(uint16_t));
    h3m2::h2d(dc.device_id, dx.ptr, xp.data(), xp.size() * sizeof(uint16_t));
    const size_t out_n = static_cast<size_t>(Cout * To * Ho * Wo);
    h3m2::DevBuf dy = h3m2::alloc_dev(dc.device_id, out_n * sizeof(uint16_t));

    h3m2::conv_nd(dc, dx.ptr, ACL_FLOAT16, {1, Cin, Tp, Hp, Wp},
                  w_use, ACL_FLOAT16, {Cout, Cin, kt_eff, kh, kw},
                  bias_f16, ACL_FLOAT16,
                  {st_t, st_h, st_w}, {0, 0, 0}, {1, 1, 1}, false, {0, 0, 0},
                  dy.ptr, ACL_FLOAT16, {1, Cout, To, Ho, Wo});
    dc.sync_compute();

    std::vector<uint16_t> out_h(out_n);
    h3m2::d2h(dc.device_id, out_h.data(), dy.ptr, out_n * sizeof(uint16_t));
    std::vector<float> out_f(out_n);
    for (size_t i = 0; i < out_n; ++i) out_f[i] = h3m2::f16_to_f32(out_h[i]);
    return out_f;
}

// Blend trailing `extent` rows of `a` with leading `extent` rows of `b` along H (height).
// Layout: [C, T, H, W]. Updates `b` in place at rows [0..extent-1].
void blend_top_4d(const std::vector<float>& a, int64_t Ha, int64_t Wa, int64_t a_x0,
                  std::vector<float>& b, int64_t Hb, int64_t Wb,
                  int64_t C, int64_t T, int64_t extent) {
    if (extent <= 0) return;
    const float inv_ext = 1.0f / static_cast<float>(extent);
    for (int64_t c = 0; c < C; ++c) {
        for (int64_t t = 0; t < T; ++t) {
            const size_t ba = (static_cast<size_t>(c) * T + t) * Ha * Wa;
            const size_t bb = (static_cast<size_t>(c) * T + t) * Hb * Wb;
            for (int64_t y = 0; y < extent; ++y) {
                const float wb = static_cast<float>(y) * inv_ext;
                const float wa = 1.0f - wb;
                const size_t ra = ba + static_cast<size_t>(Ha - extent + y) * Wa + a_x0;
                const size_t rb = bb + static_cast<size_t>(y) * Wb;
                for (int64_t x = 0; x < Wb; ++x) {
                    b[rb + x] = a[ra + x] * wa + b[rb + x] * wb;
                }
            }
        }
    }
}

// Blend trailing `extent` cols of `a` with leading `extent` cols of `b` along W (width).
// Layout: [C, T, H, W]. Updates `b` in place at cols [0..extent-1].
void blend_left_4d(const std::vector<float>& a, int64_t Ha, int64_t Wa,
                   std::vector<float>& b, int64_t Hb, int64_t Wb,
                   int64_t C, int64_t T, int64_t extent) {
    if (extent <= 0) return;
    const float inv_ext = 1.0f / static_cast<float>(extent);
    for (int64_t c = 0; c < C; ++c) {
        for (int64_t t = 0; t < T; ++t) {
            const size_t ba = (static_cast<size_t>(c) * T + t) * Ha * Wa;
            const size_t bb = (static_cast<size_t>(c) * T + t) * Hb * Wb;
            for (int64_t y = 0; y < Hb; ++y) {
                const size_t ra = ba + static_cast<size_t>(y) * Wa + (Wa - extent);
                const size_t rb = bb + static_cast<size_t>(y) * Wb;
                for (int64_t x = 0; x < extent; ++x) {
                    const float wb = static_cast<float>(x) * inv_ext;
                    const float wa = 1.0f - wb;
                    b[rb + x] = a[ra + x] * wa + b[rb + x] * wb;
                }
            }
        }
    }
}

} // namespace

VideoVae::~VideoVae() { unload(); }

void VideoVae::unload() {
    release_device();
    loader_.close();
}

void VideoVae::release_device() {
    for (auto& kv : dev_) if (kv.second) aclrtFree(kv.second);
    dev_.clear();
    for (auto& kv : dev_conv_t1_) if (kv.second) aclrtFree(kv.second);
    dev_conv_t1_.clear();
    blocks_.clear();
    op_cache_.clear();
    die_ = -1;
}

void* VideoVae::dev_ptr(const std::string& name) const {
    auto it = dev_.find(name);
    return (it == dev_.end()) ? nullptr : it->second;
}

void* VideoVae::dev_conv_t1_ptr(const std::string& name) {
    auto it = dev_conv_t1_.find(name);
    if (it != dev_conv_t1_.end()) return it->second;
    const H3TensorView* tv = loader_.find(name);
    if (!tv || tv->dtype != H3DType::F16 || tv->ndim < 4)
        throw std::runtime_error("dev_conv_t1_ptr invalid tensor: " + name);
    // Stored as [Cout*Cin, kt, kh, kw] in F16.
    const int64_t oc_ic = tv->shape[0];
    const int64_t kt = tv->shape[1];
    const int64_t kh = tv->shape[2];
    const int64_t kw = tv->shape[3];
    const int64_t khw = kh * kw;
    const uint16_t* src = static_cast<const uint16_t*>(tv->data);
    std::vector<uint16_t> slice(static_cast<size_t>(oc_ic * khw));
    for (int64_t i = 0; i < oc_ic; ++i) {
        const size_t s_off = (static_cast<size_t>(i) * kt + (kt - 1)) * khw;
        std::memcpy(slice.data() + static_cast<size_t>(i) * khw, src + s_off,
                    static_cast<size_t>(khw) * sizeof(uint16_t));
    }
    void* p = nullptr;
    const size_t bytes = slice.size() * sizeof(uint16_t);
    if (aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || !p)
        throw std::runtime_error("aclrtMalloc failed for t1 conv slice " + name);
    h3m2::h2d(die_, p, slice.data(), bytes);
    dev_conv_t1_.emplace(name, p);
    return p;
}

int64_t VideoVae::decode_output_frames(int64_t z_len) {
    if (z_len <= 0) return 0;
    if (z_len == 1) return 1;
    int64_t pad_tokens = 0, num_chunks = 0;
    compute_temporal_chunks(z_len, pad_tokens, num_chunks);
    const int64_t z_pad = z_len + pad_tokens;
    const int64_t chunk_dec = kTokensChunkSize * kVaeRatioT; // 20
    const int64_t split_count = (kTokenDrop > 0 ? 1 : 0) + 1; // 2
    int64_t total_frames = 0;
    int64_t final_overlap_frames = 0;
    for (int64_t i = 0; i < num_chunks; ++i) {
        const int64_t t_start = i * kTokensChunkSize;
        const int64_t t_end = t_start + kTokensChunkSize + kTokenOverlap;
        const int64_t clip_t = std::max<int64_t>(0, std::min(t_end, z_pad) - std::min(t_start, z_pad));
        const int64_t clip_f = clip_t * kVaeRatioT;
        for (int64_t j = 0; j < split_count; ++j) {
            const int64_t f_start = j * chunk_dec;
            const int64_t f_end = std::min(f_start + chunk_dec, clip_f);
            const int64_t cf = std::max<int64_t>(0, f_end - f_start - kFramePrePad);
            if (j == 0) total_frames += cf;
            else final_overlap_frames = cf;
        }
    }
    total_frames += final_overlap_frames;
    return total_frames - compute_temporal_pad_frames(z_pad, pad_tokens);
}

bool VideoVae::load(AclEnv& env, int die, const std::string& h3bin_path) {
    unload();
    if (!loader_.open(h3bin_path, /*verify_payloads=*/true)) {
        last_err_ = "VideoVae::load open failed: " + loader_.last_error();
        return false;
    }
    auto& dc = env.die(die);
    dc.set_current();
    die_ = die;

    for (const auto& tv : loader_.tensors()) {
        // Upload everything except host-only stats/embeddings (small tensors are uploaded too for simplicity).
        void* p = nullptr;
        if (aclrtMalloc(&p, tv.data_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || !p) {
            last_err_ = "aclrtMalloc failed for " + tv.name;
            release_device();
            return false;
        }
        if (aclrtMemcpy(p, tv.data_bytes, tv.data, tv.data_bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            aclrtFree(p);
            last_err_ = "H2D failed for " + tv.name;
            release_device();
            return false;
        }
        dev_.emplace(tv.name, p);
    }

    // Pre-create F16 bias copies for encoder convs (biases in h3bin are F32, conv weights are F16).
    for (const auto& tv : loader_.tensors()) {
        const bool is_enc_bias =
            (tv.name.rfind("encoder.", 0) == 0 && tv.name.find(".norm") == std::string::npos &&
             tv.name.size() > 5 && tv.name.substr(tv.name.size() - 5) == ".bias") ||
            (tv.name == "quant_conv.bias");
        if (is_enc_bias && tv.dtype == H3DType::F32) {
            const size_t n = tv.data_bytes / sizeof(float);
            const float* src = static_cast<const float*>(tv.data);
            std::vector<uint16_t> h16(n);
            for (size_t i = 0; i < n; ++i) h16[i] = h3m2::f32_to_f16(src[i]);
            void* p = nullptr;
            if (aclrtMalloc(&p, n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || !p) {
                last_err_ = "aclrtMalloc f16 bias failed for " + tv.name;
                release_device();
                return false;
            }
            h3m2::h2d(die, p, h16.data(), n * sizeof(uint16_t));
            dev_.emplace(tv.name + "__f16", p);
        }
    }

    // Pre-create F16 bias copies for ViT3D decoder to_qkv and ff.w1 (fed into FP16 K3/K5 kernels).
    auto make_f16_copy = [&](const std::string& name) -> bool {
        const H3TensorView* tv = loader_.find(name);
        if (!tv || tv->dtype != H3DType::F32) return false;
        const size_t n = tv->data_bytes / sizeof(float);
        const float* src = static_cast<const float*>(tv->data);
        std::vector<uint16_t> h16(n);
        for (size_t i = 0; i < n; ++i) h16[i] = h3m2::f32_to_f16(src[i]);
        void* p = nullptr;
        if (aclrtMalloc(&p, n * sizeof(uint16_t), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || !p) return false;
        h3m2::h2d(die, p, h16.data(), n * sizeof(uint16_t));
        dev_.emplace(name + "__f16", p);
        return true;
    };

    auto make_nz = [&](const std::string& base, int64_t N, int64_t K) -> QuantLinearWeight {
        QuantLinearWeight w;
        w.N = N;
        w.K = K;
        w.w_nz_i8 = dev_ptr(base + ".weight");
        w.w_scale_f32     = dev_ptr(base + ".weight_scale");
        if (!w.w_nz_i8 || !w.w_scale_f32)
            throw std::runtime_error("missing NZ weight/scale for " + base);
        return w;
    };

    blocks_.resize(36);
    try {
        for (int i = 0; i < 36; ++i) {
            const std::string p = "decoder.transformer_blocks." + std::to_string(i);
            DecBlock& b = blocks_[i];
            b.to_qkv = make_nz(p + ".attn.to_qkv", 6144, 2048);
            if (!make_f16_copy(p + ".attn.to_qkv.bias"))
                throw std::runtime_error("missing " + p + ".attn.to_qkv.bias");
            b.to_qkv_b = dev_ptr(p + ".attn.to_qkv.bias__f16");

            b.to_out = make_nz(p + ".attn.to_out", 2048, 2048);
            b.to_out_b = dev_ptr(p + ".attn.to_out.bias");

            b.ff_w1 = make_nz(p + ".ff.w1", 16384, 2048);
            if (!make_f16_copy(p + ".ff.w1.bias"))
                throw std::runtime_error("missing " + p + ".ff.w1.bias");
            b.ff_w1_b = dev_ptr(p + ".ff.w1.bias__f16");

            b.ff_w2 = make_nz(p + ".ff.w2", 2048, 8192);
            b.ff_w2_b = dev_ptr(p + ".ff.w2.bias");

            b.norm1_w = dev_ptr(p + ".norm1.weight");
            b.norm2_w = dev_ptr(p + ".norm2.weight");
            b.scale1  = dev_ptr(p + ".scale1");
            b.scale2  = dev_ptr(p + ".scale2");
            if (!b.to_out_b || !b.ff_w2_b || !b.norm1_w || !b.norm2_w || !b.scale1 || !b.scale2)
                throw std::runtime_error("missing decoder block tensor in " + p);
        }
    } catch (const std::exception& ex) {
        last_err_ = ex.what();
        release_device();
        return false;
    }
    return true;
}

std::vector<float> VideoVae::encode_tile_moments(DieContext& dc, const std::vector<float>& x_norm,
                                                 int64_t T, int64_t H, int64_t W, int64_t& T_lat_out) {
    auto get_f32_host = [&](const std::string& name) -> const float* {
        const H3TensorView* tv = loader_.find(name);
        if (!tv || tv->dtype != H3DType::F32) throw std::runtime_error("missing F32 host tensor " + name);
        return static_cast<const float*>(tv->data);
    };
    auto run_conv = [&](const std::string& p, const std::vector<float>& in,
                        int64_t Ci, int64_t Co, int64_t& t, int64_t& h, int64_t& w,
                        int64_t k, int64_t st_t, int64_t st_h, int64_t st_w,
                        int64_t pad_t, int64_t pl, int64_t pr, int64_t pt, int64_t pb) {
        const std::string wn = p + ".weight";
        const void* wf = dev_ptr(wn);
        const void* wt1 = (t == 1 && k > 1 && pad_t > 0) ? dev_conv_t1_ptr(wn) : wf;
        const void* bf = dev_ptr(p + ".bias__f16");
        if (!wf || !bf) throw std::runtime_error("missing conv tensor " + p);
        int64_t To, Ho, Wo;
        auto out = causal_conv3d(dc, in, Ci, t, h, w, wf, wt1, bf, Co, k, k, k,
                                 st_t, st_h, st_w, pad_t, pl, pr, pt, pb, To, Ho, Wo);
        t = To; h = Ho; w = Wo;
        return out;
    };

    int64_t t = T, h = H, w = W;
    std::vector<float> cur = run_conv("encoder.conv_in", x_norm, 3, 128, t, h, w,
                                      3, 1, 1, 1, 1, 1, 1, 1, 1);

    static const int64_t kCh[6] = {128, 256, 256, 512, 512, 1024};
    static const int64_t kSD[6] = {2, 2, 2, 2, 1, 1};
    static const int64_t kTD[6] = {1, 2, 2, 1, 1, 1};

    int64_t cur_c = 128;
    for (int lv = 0; lv < 6; ++lv) {
        const int64_t out_c = kCh[lv];
        for (int b = 0; b < 2; ++b) {
            const std::string bp = "encoder.down." + std::to_string(lv) + ".block." + std::to_string(b);
            const int64_t in_c = cur_c;
            auto h1_in = gn_silu_host(cur, in_c, t, h, w,
                                      get_f32_host(bp + ".norm1.weight"),
                                      get_f32_host(bp + ".norm1.bias"), true);
            int64_t t1 = t, h1 = h, w1 = w;
            auto f = run_conv(bp + ".conv1", h1_in, in_c, out_c, t1, h1, w1,
                              3, 1, 1, 1, 1, 1, 1, 1, 1);
            auto h2_in = gn_silu_host(f, out_c, t1, h1, w1,
                                      get_f32_host(bp + ".norm2.weight"),
                                      get_f32_host(bp + ".norm2.bias"), true);
            f = run_conv(bp + ".conv2", h2_in, out_c, out_c, t1, h1, w1,
                         3, 1, 1, 1, 1, 1, 1, 1, 1);
            std::vector<float> res;
            if (in_c != out_c) {
                int64_t ts = t, hs = h, ws = w;
                res = run_conv(bp + ".nin_shortcut", cur, in_c, out_c, ts, hs, ws,
                               1, 1, 1, 1, 0, 0, 0, 0, 0);
            } else {
                res = std::move(cur);
            }
            for (size_t i = 0; i < f.size(); ++i) f[i] += res[i];
            cur = std::move(f);
            cur_c = out_c;
        }
        if (kSD[lv] * kTD[lv] > 1) {
            const std::string dp = "encoder.down." + std::to_string(lv) + ".downsample.conv";
            const int64_t pl = 0;
            const int64_t pr = (kSD[lv] == 2) ? 1 : 0;
            const int64_t pt = 0;
            const int64_t pb = (kSD[lv] == 2) ? 1 : 0;
            cur = run_conv(dp, cur, cur_c, cur_c, t, h, w,
                           3, kTD[lv], kSD[lv], kSD[lv], 1, pl, pr, pt, pb);
        }
    }

    // encoder.norm_out (with SiLU!) -> encoder.conv_out -> quant_conv
    cur = gn_silu_host(cur, 1024, t, h, w,
                       get_f32_host("encoder.norm_out.weight"),
                       get_f32_host("encoder.norm_out.bias"), true);
    cur = run_conv("encoder.conv_out", cur, 1024, 48, t, h, w, 3, 1, 1, 1, 1, 1, 1, 1, 1);
    cur = run_conv("quant_conv", cur, 48, 48, t, h, w, 1, 1, 1, 1, 0, 0, 0, 0, 0);
    T_lat_out = t;
    return cur;
}

std::vector<float> VideoVae::encode_clip_tiled(DieContext& dc, const std::vector<float>& x_norm,
                                               int64_t T, int64_t H, int64_t W, int64_t& T_lat_out) {
    const TilePlan yp = split_tiles(H);
    const TilePlan xp = split_tiles(W);
    const int64_t ny = static_cast<int64_t>(yp.starts.size());
    const int64_t nx = static_cast<int64_t>(xp.starts.size());

    if (ny == 1 && nx == 1) {
        return encode_tile_moments(dc, x_norm, T, H, W, T_lat_out);
    }

    // Encode all spatial tiles (matches ComfyUI tiled_encode exactly).
    std::vector<std::vector<std::vector<float>>> rows(ny);
    std::vector<std::vector<int64_t>> tile_h_lat(ny, std::vector<int64_t>(nx, 0));
    std::vector<std::vector<int64_t>> tile_w_lat(ny, std::vector<int64_t>(nx, 0));
    T_lat_out = 0;

    for (int64_t i = 0; i < ny; ++i) {
        rows[i].resize(nx);
        const int64_t y0 = yp.starts[i], yl = yp.lengths[i];
        for (int64_t j = 0; j < nx; ++j) {
            const int64_t x0 = xp.starts[j], xl = xp.lengths[j];
            std::vector<float> tile_in(static_cast<size_t>(3 * T * yl * xl));
            for (int64_t c = 0; c < 3; ++c) {
                for (int64_t t = 0; t < T; ++t) {
                    const size_t sb = (static_cast<size_t>(c) * T + t) * H * W;
                    const size_t db = (static_cast<size_t>(c) * T + t) * yl * xl;
                    for (int64_t yy = 0; yy < yl; ++yy) {
                        std::memcpy(tile_in.data() + db + static_cast<size_t>(yy) * xl,
                                    x_norm.data() + sb + static_cast<size_t>(y0 + yy) * W + x0,
                                    static_cast<size_t>(xl) * sizeof(float));
                    }
                }
            }
            int64_t tl = 0;
            rows[i][j] = encode_tile_moments(dc, tile_in, T, yl, xl, tl);
            T_lat_out = tl;
            tile_h_lat[i][j] = yl / kVaeRatio;
            tile_w_lat[i][j] = xl / kVaeRatio;
        }
    }

    const int64_t H_lat = H / kVaeRatio;
    const int64_t W_lat = W / kVaeRatio;
    std::vector<float> out(static_cast<size_t>(48 * T_lat_out * H_lat * W_lat), 0.0f);

    int64_t dst_y = 0;
    for (int64_t i = 0; i < ny; ++i) {
        const int64_t y_ov_prev = (i > 0) ? (yp.overlaps[i - 1] / kVaeRatio) : 0;
        const int64_t y_ov_next = (i < ny - 1) ? (yp.overlaps[i] / kVaeRatio) : 0;
        int64_t dst_x = 0;
        int64_t row_keep_h = 0;
        for (int64_t j = 0; j < nx; ++j) {
            const int64_t x_ov_prev = (j > 0) ? (xp.overlaps[j - 1] / kVaeRatio) : 0;
            const int64_t x_ov_next = (j < nx - 1) ? (xp.overlaps[j] / kVaeRatio) : 0;
            const int64_t th = tile_h_lat[i][j];
            const int64_t tw = tile_w_lat[i][j];
            std::vector<float> tile = rows[i][j];
            if (i > 0) {
                blend_top_4d(rows[i - 1][j], tile_h_lat[i - 1][j], tile_w_lat[i - 1][j], 0,
                             tile, th, tw, 48, T_lat_out, y_ov_prev);
            }
            if (j > 0) {
                blend_left_4d(rows[i][j - 1], tile_h_lat[i][j - 1], tile_w_lat[i][j - 1],
                              tile, th, tw, 48, T_lat_out, x_ov_prev);
            }
            const int64_t keep_h = th - y_ov_next;
            const int64_t keep_w = tw - x_ov_next;
            row_keep_h = keep_h;
            for (int64_t c = 0; c < 48; ++c) {
                for (int64_t t = 0; t < T_lat_out; ++t) {
                    const size_t sb = (static_cast<size_t>(c) * T_lat_out + t) * th * tw;
                    const size_t db = (static_cast<size_t>(c) * T_lat_out + t) * H_lat * W_lat;
                    for (int64_t yy = 0; yy < keep_h; ++yy) {
                        std::memcpy(out.data() + db + static_cast<size_t>(dst_y + yy) * W_lat + dst_x,
                                    tile.data() + sb + static_cast<size_t>(yy) * tw,
                                    static_cast<size_t>(keep_w) * sizeof(float));
                    }
                }
            }
            dst_x += keep_w;
        }
        dst_y += row_keep_h;
    }
    return out;
}

bool VideoVae::encode(AclEnv& env, int die, const float* x_host,
                      int64_t B, int64_t T, int64_t H, int64_t W,
                      VideoVaeEncodeOut& out, double* elapsed_s) {
    auto t0 = std::chrono::steady_clock::now();
    out.ok = false;
    if (die_ != die || dev_.empty()) { last_err_ = "VideoVae not loaded"; return false; }
    if (B != 1 || T < 1 || H <= 0 || W <= 0 || (H % kVaeRatio) != 0 || (W % kVaeRatio) != 0 || !x_host) {
        last_err_ = "VideoVae::encode requires B==1, T>=1, H/W multiples of 16";
        return false;
    }
    try {
        auto& dc = env.die(die);
        dc.set_current();

        const H3TensorView* mv = loader_.find("latents_mean");
        const H3TensorView* sv = loader_.find("latents_std");
        if (!mv || !sv) { last_err_ = "latents_mean/std missing"; return false; }
        const float* lmean = static_cast<const float*>(mv->data);
        const float* lstd  = static_cast<const float*>(sv->data);

        const int64_t H_lat = H / kVaeRatio;
        const int64_t W_lat = W / kVaeRatio;

        auto norm_slice = [&](int64_t t_start, int64_t t_len, int64_t pad_to) -> std::vector<float> {
            const int64_t Tc = std::max(t_len, pad_to);
            std::vector<float> xn(static_cast<size_t>(3 * Tc * H * W));
            for (int64_t c = 0; c < 3; ++c) {
                const float inv_s = 1.0f / kImgStd[c];
                const float m = kImgMean[c];
                for (int64_t tt = 0; tt < Tc; ++tt) {
                    const int64_t src_t = t_start + std::min(tt, t_len - 1);
                    const size_t sb = (static_cast<size_t>(c) * T + src_t) * H * W;
                    const size_t db = (static_cast<size_t>(c) * Tc + tt) * H * W;
                    for (int64_t hw = 0; hw < H * W; ++hw) {
                        const float v01 = (x_host[sb + hw] + 1.0f) * 0.5f;
                        xn[db + hw] = (v01 - m) * inv_s;
                    }
                }
            }
            return xn;
        };

        std::vector<float> moments;
        int64_t T_lat = 0;
        if (T == 1) {
            auto xn = norm_slice(0, 1, 1);
            moments = encode_clip_tiled(dc, xn, 1, H, W, T_lat);
        } else {
            // Chunk into clip_length=17 clips (pad last clip to 17 if short), concat T_lat, drop last 3.
            std::vector<std::vector<float>> parts;
            std::vector<int64_t> part_t;
            int64_t total_tl = 0;
            for (int64_t ts = 0; ts < T; ts += kClipLen) {
                const int64_t cur_len = std::min(kClipLen, T - ts);
                auto xn = norm_slice(ts, cur_len, kClipLen);
                int64_t tl = 0;
                parts.push_back(encode_clip_tiled(dc, xn, kClipLen, H, W, tl));
                part_t.push_back(tl);
                total_tl += tl;
            }
            T_lat = std::max<int64_t>(1, total_tl - kTokenDrop);
            moments.assign(static_cast<size_t>(48 * T_lat * H_lat * W_lat), 0.0f);
            int64_t t_off = 0;
            for (size_t pi = 0; pi < parts.size() && t_off < T_lat; ++pi) {
                const int64_t ptl = part_t[pi];
                const int64_t take = std::min(ptl, T_lat - t_off);
                for (int64_t c = 0; c < 48; ++c) {
                    const size_t sb = static_cast<size_t>(c) * ptl * H_lat * W_lat;
                    const size_t db = (static_cast<size_t>(c) * T_lat + t_off) * H_lat * W_lat;
                    std::memcpy(moments.data() + db, parts[pi].data() + sb,
                                static_cast<size_t>(take * H_lat * W_lat) * sizeof(float));
                }
                t_off += take;
            }
        }

        // First 24 channels (mean) normalized by (mean - latents_mean) / latents_std.
        out.latents.assign(static_cast<size_t>(24 * T_lat * H_lat * W_lat), 0.0f);
        for (int64_t c = 0; c < 24; ++c) {
            const float m = lmean[c];
            const float inv_s = 1.0f / lstd[c];
            const size_t plane = static_cast<size_t>(T_lat * H_lat * W_lat);
            const size_t off = static_cast<size_t>(c) * plane;
            for (size_t i = 0; i < plane; ++i) {
                out.latents[off + i] = (moments[off + i] - m) * inv_s;
            }
        }
        out.B = 1; out.T = T_lat; out.H = H_lat; out.W = W_lat; out.ok = true;
        if (elapsed_s) *elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return true;
    } catch (const std::exception& ex) {
        last_err_ = std::string("VideoVae::encode exception: ") + ex.what();
        return false;
    }
}

std::vector<float> VideoVae::decode_tile_raw(AclEnv& env, DieContext& dc, const float* z_denorm,
                                             int64_t T_c, int64_t H_t, int64_t W_t) {
    LinearRunner lr(env, op_cache_);
    AttentionRunner ar(env, op_cache_);

    const int64_t S0 = T_c * H_t * W_t;
    const int64_t S  = S0 + 5; // 4 register tokens + 1 zero token
    constexpr int64_t D  = 2048;
    constexpr int64_t H  = 32;
    constexpr int64_t Dh = 64;
    constexpr int64_t FF = 8192;

    // 1. post_quant_conv (24->24, 1x1x1) + x_embedder (24->2048) on host FP32 -> upload once.
    const H3TensorView* pqw_v = loader_.find("post_quant_conv.weight");
    const H3TensorView* pqb_v = loader_.find("post_quant_conv.bias");
    const H3TensorView* xew_v = loader_.find("decoder.x_embedder.weight");
    const H3TensorView* xeb_v = loader_.find("decoder.x_embedder.bias");
    const H3TensorView* reg_v = loader_.find("decoder.register_tokens");
    if (!pqw_v || !pqb_v || !xew_v || !xeb_v || !reg_v)
        throw std::runtime_error("missing decoder input weights");

    std::vector<float> pqw(24 * 24);
    if (pqw_v->dtype == H3DType::F16) {
        const uint16_t* p = static_cast<const uint16_t*>(pqw_v->data);
        for (int i = 0; i < 24 * 24; ++i) pqw[i] = h3m2::f16_to_f32(p[i]);
    } else {
        std::memcpy(pqw.data(), pqw_v->data, 24 * 24 * sizeof(float));
    }
    const float* pqb = static_cast<const float*>(pqb_v->data);
    const float* xew = static_cast<const float*>(xew_v->data);
    const float* xeb = static_cast<const float*>(xeb_v->data);
    const float* reg = static_cast<const float*>(reg_v->data);

    std::vector<float> h_host(static_cast<size_t>(S * D), 0.0f);
    for (int64_t idx = 0; idx < S0; ++idx) {
        float pq[24];
        for (int64_t oc = 0; oc < 24; ++oc) {
            float acc = pqb[oc];
            for (int64_t ic = 0; ic < 24; ++ic) {
                acc += pqw[oc * 24 + ic] * z_denorm[static_cast<size_t>(ic) * S0 + idx];
            }
            pq[oc] = acc;
        }
        float* dst = h_host.data() + static_cast<size_t>(idx) * D;
        for (int64_t d = 0; d < D; ++d) {
            float acc = xeb[d];
            const float* wrow = xew + static_cast<size_t>(d) * 24;
            for (int64_t ic = 0; ic < 24; ++ic) acc += wrow[ic] * pq[ic];
            dst[d] = acc;
        }
    }
    // Append 4 register tokens (5th suffix token stays zeros, matching ComfyUI vae.py:412).
    std::memcpy(h_host.data() + static_cast<size_t>(S0) * D, reg, static_cast<size_t>(4 * D) * sizeof(float));

    // 2. Build 3D mRoPE cos_sin table [S, 48] FP32 (24 cos + 24 sin, angle_scale=2*pi, base=100.0).
    constexpr int64_t kRotHalf = 24;
    constexpr float kTwoPi = 6.28318530717958647692f;
    float inv_freq[8];
    for (int k = 0; k < 8; ++k) {
        inv_freq[k] = static_cast<float>(1.0 / std::pow(100.0, static_cast<double>(k) / 8.0));
    }
    std::vector<float> cs_host(static_cast<size_t>(S * 2 * kRotHalf), 0.0f);
    for (int64_t t = 0; t < T_c; ++t) {
        const float ct = 2.0f * (static_cast<float>(t) + 0.5f) / static_cast<float>(T_c) - 1.0f;
        for (int64_t y = 0; y < H_t; ++y) {
            const float cy = 2.0f * (static_cast<float>(y) + 0.5f) / static_cast<float>(H_t) - 1.0f;
            for (int64_t x = 0; x < W_t; ++x) {
                const float cx = 2.0f * (static_cast<float>(x) + 0.5f) / static_cast<float>(W_t) - 1.0f;
                const int64_t tok = (t * H_t + y) * W_t + x;
                float* c_ptr = cs_host.data() + static_cast<size_t>(tok) * (2 * kRotHalf);
                float* s_ptr = c_ptr + kRotHalf;
                const float coords[3] = {ct, cy, cx};
                for (int ax = 0; ax < 3; ++ax) {
                    for (int k = 0; k < 8; ++k) {
                        const float ang = kTwoPi * coords[ax] * inv_freq[k];
                        c_ptr[ax * 8 + k] = std::cos(ang);
                        s_ptr[ax * 8 + k] = std::sin(ang);
                    }
                }
            }
        }
    }
    // Suffix tokens (5 tokens) have coords = (0,0,0) -> cos = 1, sin = 0.
    for (int64_t tok = S0; tok < S; ++tok) {
        float* c_ptr = cs_host.data() + static_cast<size_t>(tok) * (2 * kRotHalf);
        for (int k = 0; k < kRotHalf; ++k) c_ptr[k] = 1.0f;
    }

    // 3. Allocate all device scratch buffers once and run all 36 blocks 100% on NPU.
    h3m2::DevBuf d_h        = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * D) * sizeof(float));
    h3m2::DevBuf d_cs       = h3m2::alloc_dev(dc.device_id, cs_host.size() * sizeof(float));
    h3m2::DevBuf d_norm_f32 = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * D) * sizeof(float));
    h3m2::DevBuf d_rstd     = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S) * sizeof(float));
    h3m2::DevBuf d_mean     = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S) * sizeof(float));
    h3m2::DevBuf d_norm_f16 = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * D) * sizeof(uint16_t));
    h3m2::DevBuf d_qi8_d    = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * D));
    h3m2::DevBuf d_qsc      = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S) * sizeof(float));
    h3m2::DevBuf d_qkv_raw  = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * 3 * D) * sizeof(uint16_t));
    h3m2::DevBuf d_qkv_perm = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * 3 * D) * sizeof(uint16_t));
    h3m2::DevBuf d_q        = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(H * S * Dh) * sizeof(uint16_t));
    h3m2::DevBuf d_k        = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(H * S * Dh) * sizeof(uint16_t));
    h3m2::DevBuf d_v        = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(H * S * Dh) * sizeof(uint16_t));
    h3m2::DevBuf d_attn_bn  = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(H * S * Dh) * sizeof(uint16_t));
    h3m2::DevBuf d_attn_bs  = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * D) * sizeof(uint16_t));
    h3m2::DevBuf d_out_f16  = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * D) * sizeof(uint16_t));
    h3m2::DevBuf d_out_f32  = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * D) * sizeof(float));
    h3m2::DevBuf d_ff1_f16  = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * 2 * FF) * sizeof(uint16_t));
    h3m2::DevBuf d_qi8_ff   = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * FF));

    h3m2::h2d(dc.device_id, d_h.ptr, h_host.data(), h_host.size() * sizeof(float));
    h3m2::h2d(dc.device_id, d_cs.ptr, cs_host.data(), cs_host.size() * sizeof(float));

    for (int i = 0; i < 36; ++i) {
        const DecBlock& b = blocks_[i];
        // Attention sub-block: norm1 -> to_qkv -> bias -> permute -> K3(QKNorm+mRoPE) -> FA -> K4 -> to_out -> bias -> addcmul
        h3m2::rms_norm_2d(dc, d_h.ptr, b.norm1_w, 1e-5, d_norm_f32.ptr, d_rstd.ptr, ACL_FLOAT, S, D);
        h3m2::cast_op(dc, d_norm_f32.ptr, ACL_FLOAT, d_norm_f16.ptr, ACL_FLOAT16, {S, D});
        lr.convrot_linear_nz_b(dc.device_id, d_norm_f16.ptr, d_qi8_d.ptr, d_qsc.ptr,
                                          b.to_qkv, d_qkv_raw.ptr, S);
        h3m2::add_broadcast_op(dc, d_qkv_raw.ptr, {S, 6144}, b.to_qkv_b, {1, 6144},
                               d_qkv_raw.ptr, {S, 6144}, ACL_FLOAT16);
        // ComfyUI to_qkv is [S, H=32, 3, Dh=64]; permute to [S, 3, H=32, Dh=64] for K3.
        h3m2::permute_4d(dc, d_qkv_raw.ptr, d_qkv_perm.ptr, ACL_FLOAT16,
                         {S, H, 3, Dh}, {0, 2, 1, 3}, {S, 3, H, Dh});
        h3_qknorm_mrope_bnsd(dc.compute_stream, d_qkv_perm.ptr, nullptr, nullptr, d_cs.ptr,
                             d_q.ptr, d_k.ptr, d_v.ptr,
                             static_cast<uint32_t>(S), static_cast<uint32_t>(H),
                             static_cast<uint32_t>(Dh), static_cast<uint32_t>(kRotHalf), 1e-5f);
        ar.flash_attn_bnsd(dc.device_id, d_q.ptr, d_k.ptr, d_v.ptr, d_attn_bn.ptr, H, S, S, Dh);
        h3_bnsd_to_bsnd(dc.compute_stream, d_attn_bn.ptr, d_attn_bs.ptr,
                        static_cast<uint32_t>(S), static_cast<uint32_t>(H), static_cast<uint32_t>(Dh));
        lr.convrot_linear_nz_b(dc.device_id, d_attn_bs.ptr, d_qi8_d.ptr, d_qsc.ptr,
                                          b.to_out, d_out_f16.ptr, S);
        h3m2::cast_op(dc, d_out_f16.ptr, ACL_FLOAT16, d_out_f32.ptr, ACL_FLOAT, {S, D});
        h3m2::add_broadcast_op(dc, d_out_f32.ptr, {S, D}, b.to_out_b, {1, D},
                               d_out_f32.ptr, {S, D}, ACL_FLOAT);
        // residual + out * scale1
        h3m2::addcmul_op(dc, d_h.ptr, {S, D}, d_out_f32.ptr, {S, D}, b.scale1, {1, D},
                         d_h.ptr, {S, D}, ACL_FLOAT);

        // FFN sub-block: norm2 -> ff.w1 -> bias -> K5(SwiGLU+ConvRot256+Quant) -> ff.w2 -> bias -> addcmul
        h3m2::rms_norm_2d(dc, d_h.ptr, b.norm2_w, 1e-5, d_norm_f32.ptr, d_rstd.ptr, ACL_FLOAT, S, D);
        h3m2::cast_op(dc, d_norm_f32.ptr, ACL_FLOAT, d_norm_f16.ptr, ACL_FLOAT16, {S, D});
        lr.convrot_linear_nz_b(dc.device_id, d_norm_f16.ptr, d_qi8_d.ptr, d_qsc.ptr,
                                          b.ff_w1, d_ff1_f16.ptr, S);
        h3m2::add_broadcast_op(dc, d_ff1_f16.ptr, {S, 2 * FF}, b.ff_w1_b, {1, 2 * FF},
                               d_ff1_f16.ptr, {S, 2 * FF}, ACL_FLOAT16);
        h3_swiglu_convrot256_quant(dc.compute_stream, d_ff1_f16.ptr, d_qi8_ff.ptr, d_qsc.ptr,
                                   static_cast<uint32_t>(S), static_cast<uint32_t>(FF));
        lr.quant_matmul_nz_b(dc.device_id, d_qi8_ff.ptr, d_qsc.ptr, b.ff_w2, d_out_f16.ptr, S);
        h3m2::cast_op(dc, d_out_f16.ptr, ACL_FLOAT16, d_out_f32.ptr, ACL_FLOAT, {S, D});
        h3m2::add_broadcast_op(dc, d_out_f32.ptr, {S, D}, b.ff_w2_b, {1, D},
                               d_out_f32.ptr, {S, D}, ACL_FLOAT);
        h3m2::addcmul_op(dc, d_h.ptr, {S, D}, d_out_f32.ptr, {S, D}, b.scale2, {1, D},
                         d_h.ptr, {S, D}, ACL_FLOAT);
    }

    // 4. norm_out (LayerNorm eps=1e-5) + proj_out (FP32 [3072, 2048]) on first S0 tokens.
    const void* no_w = dev_ptr("decoder.norm_out.weight");
    const void* no_b = dev_ptr("decoder.norm_out.bias");
    const void* po_w = dev_ptr("decoder.proj_out.weight");
    const void* po_b = dev_ptr("decoder.proj_out.bias");
    if (!no_w || !no_b || !po_w || !po_b) throw std::runtime_error("missing decoder head weights");

    h3m2::layer_norm_2d(dc, d_h.ptr, no_w, no_b, 1e-5, d_norm_f32.ptr, d_mean.ptr, d_rstd.ptr,
                        ACL_FLOAT, S0, D);
    h3m2::DevBuf d_y = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S0 * 3072) * sizeof(float));
    h3m2::mm_op(dc, d_norm_f32.ptr, ACL_FLOAT, {S0, D}, po_w, ACL_FLOAT, {3072, D},
                d_y.ptr, ACL_FLOAT, {S0, 3072}, /*trans_b=*/true);
    h3m2::add_broadcast_op(dc, d_y.ptr, {S0, 3072}, po_b, {1, 3072},
                           d_y.ptr, {S0, 3072}, ACL_FLOAT);
    dc.sync_compute();

    std::vector<float> y_host(static_cast<size_t>(S0 * 3072));
    h3m2::d2h(dc.device_id, y_host.data(), d_y.ptr, y_host.size() * sizeof(float));

    // 5. Unpatchify [T_c, H_t, W_t, 3, 4, 16, 16] -> [3, T_c*4, H_t*16, W_t*16] (PRE-FINALIZED).
    const int64_t Fo = T_c * 4;
    const int64_t Ho = H_t * 16;
    const int64_t Wo = W_t * 16;
    std::vector<float> raw(static_cast<size_t>(3 * Fo * Ho * Wo));
    for (int64_t t = 0; t < T_c; ++t) {
        for (int64_t y = 0; y < H_t; ++y) {
            for (int64_t x = 0; x < W_t; ++x) {
                const float* patch = y_host.data() + static_cast<size_t>((t * H_t + y) * W_t + x) * 3072;
                for (int64_t c = 0; c < 3; ++c) {
                    for (int64_t pt = 0; pt < 4; ++pt) {
                        const size_t dst_ft = (static_cast<size_t>(c) * Fo + (t * 4 + pt)) * Ho * Wo;
                        const size_t p_ct = (static_cast<size_t>(c) * 4 + pt) * 256;
                        for (int64_t ph = 0; ph < 16; ++ph) {
                            const size_t drow = dst_ft + static_cast<size_t>(y * 16 + ph) * Wo + x * 16;
                            std::memcpy(raw.data() + drow, patch + p_ct + static_cast<size_t>(ph) * 16,
                                        16 * sizeof(float));
                        }
                    }
                }
            }
        }
    }
    return raw;
}

std::vector<float> VideoVae::decode_clip_tiled(AclEnv& env, DieContext& dc, const float* z_denorm,
                                               int64_t T_c, int64_t H, int64_t W,
                                               int64_t f_lo, int64_t f_hi) {
    const int64_t Ho = H * kVaeRatio;
    const int64_t Wo = W * kVaeRatio;
    const int64_t Fo_full = T_c * kVaeRatioT;
    f_lo = std::max<int64_t>(0, std::min(f_lo, Fo_full));
    f_hi = std::max<int64_t>(f_lo, std::min(f_hi, Fo_full));
    const int64_t F_keep = f_hi - f_lo;

    auto slice_frames = [&](const std::vector<float>& full, int64_t th, int64_t tw) -> std::vector<float> {
        if (f_lo == 0 && f_hi == Fo_full) return full;
        std::vector<float> out(static_cast<size_t>(3 * F_keep * th * tw));
        const size_t frame_elems = static_cast<size_t>(th * tw);
        for (int64_t c = 0; c < 3; ++c) {
            const size_t sb = (static_cast<size_t>(c) * Fo_full + f_lo) * frame_elems;
            const size_t db = static_cast<size_t>(c) * F_keep * frame_elems;
            std::memcpy(out.data() + db, full.data() + sb,
                        static_cast<size_t>(F_keep) * frame_elems * sizeof(float));
        }
        return out;
    };

    const TilePlan yp = split_tiles(Ho);
    const TilePlan xp = split_tiles(Wo);
    const int64_t ny = static_cast<int64_t>(yp.starts.size());
    const int64_t nx = static_cast<int64_t>(xp.starts.size());

    if (ny == 1 && nx == 1) {
        return slice_frames(decode_tile_raw(env, dc, z_denorm, T_c, H, W), Ho, Wo);
    }

    // Exact ComfyUI tiled_decode (vae.py:780-818) in PRE-FINALIZED pixel space.
    std::vector<float> canvas(static_cast<size_t>(3 * F_keep * Ho * Wo), 0.0f);
    std::vector<float> strip; // [3, F_keep, prev_y_ov, Wo]
    int64_t prev_y_ov = 0;
    int64_t dst_y = 0;

    for (int64_t i = 0; i < ny; ++i) {
        const int64_t y_pos = yp.starts[i];
        const int64_t y_len = yp.lengths[i];
        const int64_t zi = y_pos / kVaeRatio;
        const int64_t zyl = y_len / kVaeRatio;
        const int64_t next_y_ov = (i < ny - 1) ? yp.overlaps[i] : 0;

        std::vector<float> new_strip;
        if (next_y_ov > 0) {
            new_strip.assign(static_cast<size_t>(3 * F_keep * next_y_ov * Wo), 0.0f);
        }
        std::vector<float> left_tail;
        int64_t prev_x_ov = 0;
        int64_t dst_x = 0;
        const int64_t keep_h = y_len - next_y_ov;

        for (int64_t j = 0; j < nx; ++j) {
            const int64_t x_pos = xp.starts[j];
            const int64_t x_len = xp.lengths[j];
            const int64_t zj = x_pos / kVaeRatio;
            const int64_t zxl = x_len / kVaeRatio;
            const int64_t next_x_ov = (j < nx - 1) ? xp.overlaps[j] : 0;

            // Gather tile latent [24, T_c, zyl, zxl].
            std::vector<float> z_tile(static_cast<size_t>(24 * T_c * zyl * zxl));
            for (int64_t c = 0; c < 24; ++c) {
                for (int64_t t = 0; t < T_c; ++t) {
                    const size_t sb = (static_cast<size_t>(c) * T_c + t) * H * W;
                    const size_t db = (static_cast<size_t>(c) * T_c + t) * zyl * zxl;
                    for (int64_t yy = 0; yy < zyl; ++yy) {
                        std::memcpy(z_tile.data() + db + static_cast<size_t>(yy) * zxl,
                                    z_denorm + sb + static_cast<size_t>(zi + yy) * W + zj,
                                    static_cast<size_t>(zxl) * sizeof(float));
                    }
                }
            }

            std::vector<float> tile = slice_frames(decode_tile_raw(env, dc, z_tile.data(), T_c, zyl, zxl),
                                                   y_len, x_len);

            if (i > 0 && prev_y_ov > 0) {
                blend_top_4d(strip, prev_y_ov, Wo, x_pos, tile, y_len, x_len, 3, F_keep, prev_y_ov);
            }
            if (j > 0 && prev_x_ov > 0) {
                blend_left_4d(left_tail, y_len, prev_x_ov, tile, y_len, x_len, 3, F_keep, prev_x_ov);
            }

            // Save left_tail for next tile in row before trimming right overlap.
            if (next_x_ov > 0) {
                left_tail.assign(static_cast<size_t>(3 * F_keep * y_len * next_x_ov), 0.0f);
                for (int64_t c = 0; c < 3; ++c) {
                    for (int64_t f = 0; f < F_keep; ++f) {
                        const size_t sb = (static_cast<size_t>(c) * F_keep + f) * y_len * x_len;
                        const size_t db = (static_cast<size_t>(c) * F_keep + f) * y_len * next_x_ov;
                        for (int64_t yy = 0; yy < y_len; ++yy) {
                            std::memcpy(left_tail.data() + db + static_cast<size_t>(yy) * next_x_ov,
                                        tile.data() + sb + static_cast<size_t>(yy) * x_len + (x_len - next_x_ov),
                                        static_cast<size_t>(next_x_ov) * sizeof(float));
                        }
                    }
                }
            }

            const int64_t keep_w = x_len - next_x_ov;
            if (next_y_ov > 0) {
                for (int64_t c = 0; c < 3; ++c) {
                    for (int64_t f = 0; f < F_keep; ++f) {
                        const size_t sb = (static_cast<size_t>(c) * F_keep + f) * y_len * x_len;
                        const size_t db = (static_cast<size_t>(c) * F_keep + f) * next_y_ov * Wo;
                        for (int64_t yy = 0; yy < next_y_ov; ++yy) {
                            std::memcpy(new_strip.data() + db + static_cast<size_t>(yy) * Wo + dst_x,
                                        tile.data() + sb + static_cast<size_t>(keep_h + yy) * x_len,
                                        static_cast<size_t>(keep_w) * sizeof(float));
                        }
                    }
                }
            }

            // Copy non-overlapping portion into canvas.
            for (int64_t c = 0; c < 3; ++c) {
                for (int64_t f = 0; f < F_keep; ++f) {
                    const size_t sb = (static_cast<size_t>(c) * F_keep + f) * y_len * x_len;
                    const size_t db = (static_cast<size_t>(c) * F_keep + f) * Ho * Wo;
                    for (int64_t yy = 0; yy < keep_h; ++yy) {
                        std::memcpy(canvas.data() + db + static_cast<size_t>(dst_y + yy) * Wo + dst_x,
                                    tile.data() + sb + static_cast<size_t>(yy) * x_len,
                                    static_cast<size_t>(keep_w) * sizeof(float));
                    }
                }
            }
            dst_x += keep_w;
            prev_x_ov = next_x_ov;
        }
        strip = std::move(new_strip);
        prev_y_ov = next_y_ov;
        dst_y += keep_h;
    }
    return canvas;
}

bool VideoVae::decode(AclEnv& env, int die, const float* z_host,
                      int64_t B, int64_t T, int64_t H, int64_t W,
                      VideoVaeDecodeOut& out, double* elapsed_s) {
    auto t0 = std::chrono::steady_clock::now();
    out.ok = false;
    if (die_ != die || blocks_.size() != 36) { last_err_ = "VideoVae not loaded"; return false; }
    if (B != 1 || T < 1 || H <= 0 || W <= 0 || !z_host) {
        last_err_ = "VideoVae::decode invalid args";
        return false;
    }
    try {
        auto& dc = env.die(die);
        dc.set_current();

        const H3TensorView* mv = loader_.find("latents_mean");
        const H3TensorView* sv = loader_.find("latents_std");
        if (!mv || !sv) { last_err_ = "latents_mean/std missing"; return false; }
        const float* lmean = static_cast<const float*>(mv->data);
        const float* lstd  = static_cast<const float*>(sv->data);

        const int64_t Ho = H * kVaeRatio;
        const int64_t Wo = W * kVaeRatio;
        const int64_t out_frames = decode_output_frames(T);

        // Denormalize z [24, T, H, W] -> z_denorm.
        std::vector<float> z_denorm(static_cast<size_t>(24 * T * H * W));
        const size_t plane = static_cast<size_t>(T * H * W);
        for (int64_t c = 0; c < 24; ++c) {
            const float sc = lstd[c];
            const float mc = lmean[c];
            const size_t off = static_cast<size_t>(c) * plane;
            for (size_t i = 0; i < plane; ++i) z_denorm[off + i] = z_host[off + i] * sc + mc;
        }

        out.rgb.assign(static_cast<size_t>(3 * out_frames * Ho * Wo), 0.0f);
        int64_t write_pos = 0;
        auto write_finalized = [&](const std::vector<float>& raw_part, int64_t part_frames) {
            if (part_frames <= 0) return;
            const int64_t copy_f = std::min(part_frames, std::max<int64_t>(0, out_frames - write_pos));
            if (copy_f <= 0) return;
            const size_t hw = static_cast<size_t>(Ho * Wo);
            for (int64_t c = 0; c < 3; ++c) {
                const float sc = kImgStd[c];
                const float mc = kImgMean[c];
                for (int64_t f = 0; f < copy_f; ++f) {
                    const size_t sb = (static_cast<size_t>(c) * part_frames + f) * hw;
                    const size_t db = (static_cast<size_t>(c) * out_frames + (write_pos + f)) * hw;
                    for (size_t i = 0; i < hw; ++i) {
                        float v = raw_part[sb + i] * sc + mc;
                        if (v < 0.0f) v = 0.0f;
                        else if (v > 1.0f) v = 1.0f;
                        out.rgb[db + i] = v;
                    }
                }
            }
            write_pos += copy_f;
        };

        if (T == 1) {
            // Replicate along T to [24, 5, H, W], decode frames [3..4).
            std::vector<float> z5(static_cast<size_t>(24 * 5 * H * W));
            for (int64_t c = 0; c < 24; ++c) {
                const float* src = z_denorm.data() + static_cast<size_t>(c * H * W);
                for (int64_t t = 0; t < 5; ++t) {
                    std::memcpy(z5.data() + (static_cast<size_t>(c) * 5 + t) * H * W,
                                src, static_cast<size_t>(H * W) * sizeof(float));
                }
            }
            auto raw1 = decode_clip_tiled(env, dc, z5.data(), 5, H, W, 3, 4);
            write_finalized(raw1, 1);
        } else {
            int64_t pad_tokens = 0, num_chunks = 0;
            compute_temporal_chunks(T, pad_tokens, num_chunks);
            const int64_t Tpad = T + pad_tokens;

            std::vector<float> z_pad(static_cast<size_t>(24 * Tpad * H * W));
            for (int64_t c = 0; c < 24; ++c) {
                for (int64_t t = 0; t < Tpad; ++t) {
                    const int64_t st = std::min(t, T - 1);
                    std::memcpy(z_pad.data() + (static_cast<size_t>(c) * Tpad + t) * H * W,
                                z_denorm.data() + (static_cast<size_t>(c) * T + st) * H * W,
                                static_cast<size_t>(H * W) * sizeof(float));
                }
            }

            std::vector<float> dec_overlap;
            int64_t ov_frames = 0;
            const int64_t chunk_dec = kTokensChunkSize * kVaeRatioT; // 20
            const size_t hw = static_cast<size_t>(Ho * Wo);

            for (int64_t ci = 0; ci < num_chunks; ++ci) {
                const int64_t t_start = ci * kTokensChunkSize;
                const int64_t t_end = std::min(t_start + kTokensChunkSize + kTokenOverlap, Tpad);
                const int64_t clip_t = t_end - t_start;
                if (clip_t <= 0) continue;

                std::vector<float> z_clip(static_cast<size_t>(24 * clip_t * H * W));
                for (int64_t c = 0; c < 24; ++c) {
                    std::memcpy(z_clip.data() + static_cast<size_t>(c) * clip_t * H * W,
                                z_pad.data() + (static_cast<size_t>(c) * Tpad + t_start) * H * W,
                                static_cast<size_t>(clip_t * H * W) * sizeof(float));
                }

                // Decode whole clip in PRE-FINALIZED space (spatial tiling inside).
                const int64_t clip_f = clip_t * kVaeRatioT;
                auto clip_raw = decode_clip_tiled(env, dc, z_clip.data(), clip_t, H, W, 0, clip_f);

                for (int j = 0; j < 2; ++j) {
                    const int64_t f_start = j * chunk_dec + kFramePrePad;
                    const int64_t f_end = std::min((j + 1) * chunk_dec, clip_f);
                    const int64_t cf = f_end - f_start;
                    if (cf <= 0) continue;

                    std::vector<float> chunk(static_cast<size_t>(3 * cf * hw));
                    for (int64_t c = 0; c < 3; ++c) {
                        std::memcpy(chunk.data() + static_cast<size_t>(c) * cf * hw,
                                    clip_raw.data() + (static_cast<size_t>(c) * clip_f + f_start) * hw,
                                    static_cast<size_t>(cf) * hw * sizeof(float));
                    }

                    if (j == 0) {
                        if (ov_frames > 0) {
                            const int64_t blend_f = std::min<int64_t>({kFrameOverlap, ov_frames, cf});
                            const float inv_bf = 1.0f / static_cast<float>(blend_f);
                            for (int64_t c = 0; c < 3; ++c) {
                                for (int64_t f = 0; f < blend_f; ++f) {
                                    const float wb = static_cast<float>(f) * inv_bf;
                                    const float wa = 1.0f - wb;
                                    const size_t oa = (static_cast<size_t>(c) * ov_frames + (ov_frames - blend_f + f)) * hw;
                                    const size_t ob = (static_cast<size_t>(c) * cf + f) * hw;
                                    for (size_t p = 0; p < hw; ++p) {
                                        chunk[ob + p] = dec_overlap[oa + p] * wa + chunk[ob + p] * wb;
                                    }
                                }
                            }
                            dec_overlap.clear();
                            ov_frames = 0;
                        }
                        write_finalized(chunk, cf);
                    } else {
                        dec_overlap = std::move(chunk);
                        ov_frames = cf;
                    }
                }
            }
            if (ov_frames > 0) {
                write_finalized(dec_overlap, ov_frames);
            }
        }

        out.B = 1; out.T = out_frames; out.F = out_frames; out.H = Ho; out.W = Wo; out.ok = true;
        if (elapsed_s) *elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return true;
    } catch (const std::exception& ex) {
        last_err_ = std::string("VideoVae::decode exception: ") + ex.what();
        return false;
    }
}

} // namespace h3
