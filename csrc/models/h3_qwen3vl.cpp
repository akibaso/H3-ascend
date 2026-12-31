#include "h3_qwen3vl.h"

#include "h3_kernels.h"
#include "h3_m2_common.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

namespace h3 {
namespace {

using Sha256 = h3m2::Sha256;

// Unified H3CND003 header (88 bytes, little-endian, no padding).
// Trailing 32 bytes of the file are SHA-256 over [0 .. file_size - 32).
struct H3CondV3Header {
    char magic[8];                // "H3CND003"
    uint32_t version;             // 3
    uint32_t hidden_dim;          // 5120
    uint32_t latent_c;            // 24
    uint32_t dtype;               // 0 = FP32
    uint32_t text_len;
    uint32_t n_refs;
    uint32_t ref_image_mode;
    uint8_t weight_fingerprint[16];
    uint8_t prompt_sha256[32];
    uint32_t reserved;            // 0
};
static_assert(sizeof(H3CondV3Header) == 88, "H3CondV3Header size mismatch");

// Bilinear resize [H, W, 3] -> [out_h, out_w, 3], matching torch F.interpolate(mode=bilinear, align_corners=False).
std::vector<float> bilinear_resize_hwc(const float* src, int64_t in_h, int64_t in_w,
                                       int64_t out_h, int64_t out_w) {
    std::vector<float> dst(static_cast<size_t>(out_h * out_w * 3));
    const double sy_scale = static_cast<double>(in_h) / static_cast<double>(out_h);
    const double sx_scale = static_cast<double>(in_w) / static_cast<double>(out_w);
    for (int64_t y = 0; y < out_h; ++y) {
        double fy = (static_cast<double>(y) + 0.5) * sy_scale - 0.5;
        if (fy < 0.0) fy = 0.0;
        if (fy > static_cast<double>(in_h - 1)) fy = static_cast<double>(in_h - 1);
        int64_t y0 = static_cast<int64_t>(std::floor(fy));
        int64_t y1 = std::min(y0 + 1, in_h - 1);
        double wy = fy - static_cast<double>(y0);
        for (int64_t x = 0; x < out_w; ++x) {
            double fx = (static_cast<double>(x) + 0.5) * sx_scale - 0.5;
            if (fx < 0.0) fx = 0.0;
            if (fx > static_cast<double>(in_w - 1)) fx = static_cast<double>(in_w - 1);
            int64_t x0 = static_cast<int64_t>(std::floor(fx));
            int64_t x1 = std::min(x0 + 1, in_w - 1);
            double wx = fx - static_cast<double>(x0);
            const float* p00 = src + static_cast<size_t>(y0 * in_w + x0) * 3;
            const float* p01 = src + static_cast<size_t>(y0 * in_w + x1) * 3;
            const float* p10 = src + static_cast<size_t>(y1 * in_w + x0) * 3;
            const float* p11 = src + static_cast<size_t>(y1 * in_w + x1) * 3;
            float* out = dst.data() + static_cast<size_t>(y * out_w + x) * 3;
            for (int c = 0; c < 3; ++c) {
                double top = p00[c] * (1.0 - wx) + p01[c] * wx;
                double bot = p10[c] * (1.0 - wx) + p11[c] * wx;
                out[c] = static_cast<float>(top * (1.0 - wy) + bot * wy);
            }
        }
    }
    return dst;
}

// Helper: linear FP16 [M, K] @ [N, K]^T + bias [N] -> [M, N] FP16 on NPU.
void linear_f16_bias(DieContext& dc, const void* x, const void* w, const void* b,
                     void* y, int64_t M, int64_t K, int64_t N) {
    h3m2::mm_op(dc, x, ACL_FLOAT16, {M, K}, w, ACL_FLOAT16, {N, K},
                y, ACL_FLOAT16, {M, N}, /*trans_b=*/true);
    if (b) {
        h3m2::add_broadcast_op(dc, y, {M, N}, b, {1, N}, y, {M, N}, ACL_FLOAT16);
    }
}

} // namespace

Qwen3VL::~Qwen3VL() { unload(); }

void Qwen3VL::unload() {
    auto alive = env_alive_.lock();
    if (alive && alive->load(std::memory_order_acquire) &&
        env_ && env_->is_initialized() && die_ >= 0 && die_ < env_->num_dies()) {
        h3m2::clear_m2_op_cache(env_->die(die_));
    }
    release_device();
    embed_tokens_host_ = nullptr;
    pos_embed_host_ = nullptr;
    loader_.close();
    env_ = nullptr;
    env_alive_.reset();
}

void Qwen3VL::release_device() {
    for (auto& kv : dev_) if (kv.second) aclrtFree(kv.second);
    dev_.clear();
    vis_blocks_.clear();
    lm_layers_.clear();
    patch_embed_w_ = nullptr;
    patch_embed_b_ = nullptr;
    op_cache_.clear();
    die_ = -1;
}

void* Qwen3VL::dev_ptr(const std::string& name) const {
    auto it = dev_.find(name);
    return (it == dev_.end()) ? nullptr : it->second;
}

void Qwen3VL::smart_resize(int64_t h, int64_t w, int64_t& out_h, int64_t& out_w,
                           int64_t factor, int64_t min_pixels, int64_t max_pixels) {
    int64_t h_bar = std::max(factor, static_cast<int64_t>(std::llround(static_cast<double>(h) / factor)) * factor);
    int64_t w_bar = std::max(factor, static_cast<int64_t>(std::llround(static_cast<double>(w) / factor)) * factor);
    if (h_bar * w_bar > max_pixels) {
        double beta = std::sqrt(static_cast<double>(h * w) / static_cast<double>(max_pixels));
        h_bar = std::max(factor, static_cast<int64_t>(std::floor(static_cast<double>(h) / beta / factor)) * factor);
        w_bar = std::max(factor, static_cast<int64_t>(std::floor(static_cast<double>(w) / beta / factor)) * factor);
    } else if (h_bar * w_bar < min_pixels) {
        double beta = std::sqrt(static_cast<double>(min_pixels) / static_cast<double>(h * w));
        h_bar = static_cast<int64_t>(std::ceil(static_cast<double>(h) * beta / factor)) * factor;
        w_bar = static_cast<int64_t>(std::ceil(static_cast<double>(w) * beta / factor)) * factor;
    }
    out_h = h_bar;
    out_w = w_bar;
}

std::array<uint8_t, 32> Qwen3VL::compute_key_sha256(const std::vector<int64_t>& token_ids,
                                                    const std::vector<Qwen3VLImage>& images,
                                                    const std::array<uint8_t, 16>& weight_fingerprint,
                                                    uint32_t ref_image_mode) {
    Sha256 s;
    const char tag[] = "H3COND_QWEN3VL_V3";
    s.update(tag, sizeof(tag) - 1);
    s.update(weight_fingerprint.data(), weight_fingerprint.size());
    s.update(&ref_image_mode, sizeof(ref_image_mode));
    uint64_t nt = token_ids.size();
    s.update(&nt, sizeof(nt));
    if (!token_ids.empty()) s.update(token_ids.data(), token_ids.size() * sizeof(int64_t));
    uint64_t ni = images.size();
    s.update(&ni, sizeof(ni));
    for (const auto& img : images) {
        s.update(&img.height, sizeof(img.height));
        s.update(&img.width, sizeof(img.width));
        if (!img.rgb.empty()) s.update(img.rgb.data(), img.rgb.size() * sizeof(float));
    }
    return s.final_bytes();
}

std::array<uint8_t, 32> Qwen3VL::compute_key_sha256(const std::vector<int64_t>& token_ids,
                                                    const std::vector<Qwen3VLImage>& images) {
    std::array<uint8_t, 16> zero_fp{};
    return compute_key_sha256(token_ids, images, zero_fp, 0u);
}

std::string Qwen3VL::sha256_hex(const std::array<uint8_t, 32>& digest) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (uint8_t b : digest) oss << std::setw(2) << static_cast<int>(b);
    return oss.str();
}

bool Qwen3VL::save_h3cond(const std::string& path, const Qwen3VLOut& cond) {
    if (!cond.ok || cond.seq_len <= 0 || cond.hidden_dim != 5120) return false;
    if (cond.text_embeds.size() != static_cast<size_t>(cond.seq_len) * 5120u) return false;
    if (cond.token_tags.size() != static_cast<size_t>(cond.seq_len)) return false;
    H3CondCache cache;
    cache.text_len = cond.seq_len;
    cache.text_embeds = cond.text_embeds;
    cache.token_tags = cond.token_tags;
    cache.sha256 = cond.sha256;
    return h3::save_h3cond(path, cache);
}

bool Qwen3VL::load_h3cond(const std::string& path, QwenConditioning& cond,
                          const std::array<uint8_t, 32>* expected_sha256) {
    cond.ok = false;
    H3CondCache cache;
    if (!h3::load_h3cond(path, cache)) return false;
    if (expected_sha256 && cache.sha256 != *expected_sha256) return false;
    cond.seq_len = cache.text_len;
    cond.hidden_dim = 5120;
    cond.sha256 = cache.sha256;
    cond.text_embeds = std::move(cache.text_embeds);
    cond.token_tags = std::move(cache.token_tags);
    cond.ok = true;
    return true;
}

bool Qwen3VL::load(AclEnv& env, int die, const std::string& h3bin_path) {
    unload();
    // Skip full-file CRC32 verify on 26 GB file if fast load preferred? Keep verify_payloads=false for fast 26GB open
    // (header CRC is still verified by WeightLoader::open).
    if (!loader_.open(h3bin_path, /*verify_payloads=*/false)) {
        last_err_ = "Qwen3VL::load open failed: " + loader_.last_error();
        return false;
    }
    auto& dc = env.die(die);
    dc.set_current();
    die_ = die;
    env_ = &env;
    env_alive_ = env.alive_token();
    op_cache_.set_evict_sync([&env](int d) { env.die(d).sync_compute(); });

    for (const auto& tv : loader_.tensors()) {
        if (tv.name == "model.embed_tokens.weight") {
            embed_tokens_host_ = static_cast<const uint16_t*>(tv.data);
            continue; // keep on host mmap (saves 1.56 GiB HBM)
        }
        if (tv.name == "visual.pos_embed.weight") {
            pos_embed_host_ = static_cast<const uint16_t*>(tv.data);
            continue; // bilinear interp runs on host (only 5.3 MB)
        }
        // Pre-cast LM layernorm weights to F32 on device for FP32 residual stability across 50 layers.
        const bool is_lm_ln =
            tv.name.rfind("model.layers.", 0) == 0 &&
            (tv.name.find(".input_layernorm.weight") != std::string::npos ||
             tv.name.find(".post_attention_layernorm.weight") != std::string::npos);
        if (is_lm_ln && tv.dtype == H3DType::F16) {
            const size_t n = tv.data_bytes / sizeof(uint16_t);
            const uint16_t* src = static_cast<const uint16_t*>(tv.data);
            std::vector<float> f32(n);
            for (size_t i = 0; i < n; ++i) f32[i] = h3m2::f16_to_f32(src[i]);
            void* p = nullptr;
            if (aclrtMalloc(&p, n * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || !p) {
                last_err_ = "aclrtMalloc F32 ln failed for " + tv.name;
                release_device();
                return false;
            }
            h3m2::h2d(die, p, f32.data(), n * sizeof(float));
            dev_.emplace(tv.name, p);
            continue;
        }
        void* p = nullptr;
        if (aclrtMalloc(&p, tv.data_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || !p) {
            last_err_ = "aclrtMalloc failed for " + tv.name + " (" + std::to_string(tv.data_bytes) + " B)";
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

    if (!embed_tokens_host_ || !pos_embed_host_) {
        last_err_ = "missing embed_tokens or visual.pos_embed";
        release_device();
        return false;
    }

    auto req = [&](const std::string& name) -> void* {
        void* p = dev_ptr(name);
        if (!p) throw std::runtime_error("Qwen3VL missing tensor: " + name);
        return p;
    };
    auto make_nz = [&](const std::string& base, int64_t N, int64_t K) -> QuantLinearWeight {
        QuantLinearWeight w;
        w.N = N; w.K = K;
        w.w_nz_i8 = req(base + ".weight");
        w.w_scale_f32     = req(base + ".weight_scale");
        return w;
    };

    try {
        patch_embed_w_ = req("visual.patch_embed.proj.weight");
        patch_embed_b_ = req("visual.patch_embed.proj.bias");

        vis_blocks_.resize(27);
        for (int i = 0; i < 27; ++i) {
            const std::string p = "visual.blocks." + std::to_string(i);
            VisionBlock& b = vis_blocks_[i];
            b.norm1_w = req(p + ".norm1.weight");       b.norm1_b = req(p + ".norm1.bias");
            b.norm2_w = req(p + ".norm2.weight");       b.norm2_b = req(p + ".norm2.bias");
            b.qkv_w   = req(p + ".attn.qkv.weight");    b.qkv_b   = req(p + ".attn.qkv.bias");
            b.proj_w  = req(p + ".attn.proj.weight");   b.proj_b  = req(p + ".attn.proj.bias");
            b.fc1_w   = req(p + ".mlp.linear_fc1.weight"); b.fc1_b = req(p + ".mlp.linear_fc1.bias");
            b.fc2_w   = req(p + ".mlp.linear_fc2.weight"); b.fc2_b = req(p + ".mlp.linear_fc2.bias");
        }

        main_merger_.norm_w = req("visual.merger.norm.weight");
        main_merger_.norm_b = req("visual.merger.norm.bias");
        main_merger_.fc1_w  = req("visual.merger.linear_fc1.weight");
        main_merger_.fc1_b  = req("visual.merger.linear_fc1.bias");
        main_merger_.fc2_w  = req("visual.merger.linear_fc2.weight");
        main_merger_.fc2_b  = req("visual.merger.linear_fc2.bias");
        main_merger_.postshuffle = false;

        for (int d = 0; d < 3; ++d) {
            const std::string p = "visual.deepstack_merger_list." + std::to_string(d);
            ds_mergers_[d].norm_w = req(p + ".norm.weight");
            ds_mergers_[d].norm_b = req(p + ".norm.bias");
            ds_mergers_[d].fc1_w  = req(p + ".linear_fc1.weight");
            ds_mergers_[d].fc1_b  = req(p + ".linear_fc1.bias");
            ds_mergers_[d].fc2_w  = req(p + ".linear_fc2.weight");
            ds_mergers_[d].fc2_b  = req(p + ".linear_fc2.bias");
            ds_mergers_[d].postshuffle = true;
        }

        lm_layers_.resize(50);
        for (int i = 0; i < 50; ++i) {
            const std::string p = "model.layers." + std::to_string(i);
            LmLayer& l = lm_layers_[i];
            l.in_ln_w   = req(p + ".input_layernorm.weight");
            l.post_ln_w = req(p + ".post_attention_layernorm.weight");
            l.q_norm_w  = req(p + ".self_attn.q_norm.weight");
            l.k_norm_w  = req(p + ".self_attn.k_norm.weight");
            l.q_proj    = make_nz(p + ".self_attn.q_proj", 8192, 5120);
            l.k_proj    = make_nz(p + ".self_attn.k_proj", 1024, 5120);
            l.v_proj    = make_nz(p + ".self_attn.v_proj", 1024, 5120);
            l.o_proj    = make_nz(p + ".self_attn.o_proj", 5120, 8192);
            l.gate_proj = make_nz(p + ".mlp.gate_proj", 25600, 5120);
            l.up_proj   = make_nz(p + ".mlp.up_proj",   25600, 5120);
            l.down_proj = make_nz(p + ".mlp.down_proj", 5120, 25600);
        }
    } catch (const std::exception& ex) {
        last_err_ = ex.what();
        release_device();
        return false;
    }
    return true;
}

void Qwen3VL::run_merger(DieContext& dc, const VisionMerger& m, const void* x_f16,
                         int64_t seq_v, std::vector<float>& out_f32) {
    constexpr int64_t Dv = 1152;
    constexpr int64_t Dm = 4608;
    constexpr int64_t Dlm = 5120;
    const int64_t n_vis = seq_v / 4;

    h3m2::DevBuf d_norm = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(seq_v * Dv) * sizeof(uint16_t));
    h3m2::DevBuf d_mean = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(seq_v) * sizeof(float));
    h3m2::DevBuf d_rstd = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(seq_v) * sizeof(float));
    h3m2::DevBuf d_fc1  = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(n_vis * Dm) * sizeof(uint16_t));
    h3m2::DevBuf d_fc2  = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(n_vis * Dlm) * sizeof(uint16_t));

    if (m.postshuffle) {
        // DeepStack: LN(4608) applied AFTER merging 4 patches -> [n_vis, 4608].
        h3m2::layer_norm_2d(dc, x_f16, m.norm_w, m.norm_b, 1e-6, d_norm.ptr, d_mean.ptr, d_rstd.ptr,
                            ACL_FLOAT16, n_vis, Dm);
    } else {
        // Main merger: LN(1152) applied BEFORE merging 4 patches -> [seq_v, 1152], viewed as [n_vis, 4608].
        h3m2::layer_norm_2d(dc, x_f16, m.norm_w, m.norm_b, 1e-6, d_norm.ptr, d_mean.ptr, d_rstd.ptr,
                            ACL_FLOAT16, seq_v, Dv);
    }
    linear_f16_bias(dc, d_norm.ptr, m.fc1_w, m.fc1_b, d_fc1.ptr, n_vis, Dm, Dm);
    h3m2::gelu_exact(dc, d_fc1.ptr, d_fc1.ptr, ACL_FLOAT16, {n_vis, Dm});
    linear_f16_bias(dc, d_fc1.ptr, m.fc2_w, m.fc2_b, d_fc2.ptr, n_vis, Dm, Dlm);
    dc.sync_compute();

    std::vector<uint16_t> h16(static_cast<size_t>(n_vis * Dlm));
    h3m2::d2h(dc.device_id, h16.data(), d_fc2.ptr, h16.size() * sizeof(uint16_t));
    out_f32.resize(h16.size());
    for (size_t i = 0; i < h16.size(); ++i) out_f32[i] = h3m2::f16_to_f32(h16[i]);
}

Qwen3VL::VisionEncoded Qwen3VL::run_vision_single(DieContext& dc, const Qwen3VLImage& img) {
    constexpr int64_t Dv = 1152;
    constexpr int64_t Hv = 16;
    constexpr int64_t Dh = 72;
    constexpr int64_t Dh_pad = 128; // padded for Ascend 310P3 PFAV3 alignment
    constexpr int64_t MLP = 4304;
    constexpr int64_t kGridSide = 48; // sqrt(2304)

    int64_t rh = 0, rw = 0;
    smart_resize(img.height, img.width, rh, rw, 32, 3136, 12845056);
    std::vector<float> resized = (rh == img.height && rw == img.width)
        ? img.rgb
        : bilinear_resize_hwc(img.rgb.data(), img.height, img.width, rh, rw);

    const int64_t gh = rh / 16;
    const int64_t gw = rw / 16;
    const int64_t mh = gh / 2;
    const int64_t mw = gw / 2;
    const int64_t S_v = gh * gw;

    // 1. Patchify in 2x2 merge-block order: [S_v, 3*2*16*16=1536] FP16, normalized (v - 0.5) / 0.5.
    std::vector<uint16_t> patches(static_cast<size_t>(S_v * 1536));
    for (int64_t bh = 0; bh < mh; ++bh) {
        for (int64_t bw = 0; bw < mw; ++bw) {
            for (int64_t ih = 0; ih < 2; ++ih) {
                for (int64_t iw = 0; iw < 2; ++iw) {
                    const int64_t tok = ((bh * mw + bw) * 2 + ih) * 2 + iw;
                    const int64_t y0 = (bh * 2 + ih) * 16;
                    const int64_t x0 = (bw * 2 + iw) * 16;
                    uint16_t* dst = patches.data() + static_cast<size_t>(tok) * 1536;
                    for (int64_t c = 0; c < 3; ++c) {
                        for (int64_t ph = 0; ph < 16; ++ph) {
                            for (int64_t pw = 0; pw < 16; ++pw) {
                                const float v = resized[static_cast<size_t>((y0 + ph) * rw + (x0 + pw)) * 3 + c];
                                const uint16_t vn = h3m2::f32_to_f16(v * 2.0f - 1.0f);
                                // Duplicate across temporal_patch_size=2: pt=0 and pt=1.
                                dst[((c * 2 + 0) * 16 + ph) * 16 + pw] = vn;
                                dst[((c * 2 + 1) * 16 + ph) * 16 + pw] = vn;
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. fast_pos_embed_interpolate on host -> [S_v, 1152] FP16 in merge-block order.
    std::vector<uint16_t> pos_f16(static_cast<size_t>(S_v * Dv));
    for (int64_t bh = 0; bh < mh; ++bh) {
        for (int64_t bw = 0; bw < mw; ++bw) {
            for (int64_t ih = 0; ih < 2; ++ih) {
                for (int64_t iw = 0; iw < 2; ++iw) {
                    const int64_t r = bh * 2 + ih;
                    const int64_t c = bw * 2 + iw;
                    const double hr = (gh > 1) ? static_cast<double>(r) * (kGridSide - 1) / (gh - 1) : 0.0;
                    const double wc = (gw > 1) ? static_cast<double>(c) * (kGridSide - 1) / (gw - 1) : 0.0;
                    const int64_t hf = static_cast<int64_t>(std::floor(hr));
                    const int64_t wf = static_cast<int64_t>(std::floor(wc));
                    const int64_t hc = std::min<int64_t>(hf + 1, kGridSide - 1);
                    const int64_t wc_i = std::min<int64_t>(wf + 1, kGridSide - 1);
                    const float dh = static_cast<float>(hr - hf);
                    const float dw = static_cast<float>(wc - wf);
                    const float w00 = (1.0f - dh) * (1.0f - dw);
                    const float w01 = (1.0f - dh) * dw;
                    const float w10 = dh * (1.0f - dw);
                    const float w11 = dh * dw;
                    const uint16_t* p00 = pos_embed_host_ + static_cast<size_t>(hf * kGridSide + wf) * Dv;
                    const uint16_t* p01 = pos_embed_host_ + static_cast<size_t>(hf * kGridSide + wc_i) * Dv;
                    const uint16_t* p10 = pos_embed_host_ + static_cast<size_t>(hc * kGridSide + wf) * Dv;
                    const uint16_t* p11 = pos_embed_host_ + static_cast<size_t>(hc * kGridSide + wc_i) * Dv;
                    const int64_t tok = ((bh * mw + bw) * 2 + ih) * 2 + iw;
                    uint16_t* dst = pos_f16.data() + static_cast<size_t>(tok) * Dv;
                    for (int64_t d = 0; d < Dv; ++d) {
                        float val = h3m2::f16_to_f32(p00[d]) * w00 + h3m2::f16_to_f32(p01[d]) * w01 +
                                    h3m2::f16_to_f32(p10[d]) * w10 + h3m2::f16_to_f32(p11[d]) * w11;
                        dst[d] = h3m2::f32_to_f16(val);
                    }
                }
            }
        }
    }

    // 3. Vision 2D RoPE cos/sin [S_v, 36] FP32 (theta=10000, dim=36 -> 18 freqs row + 18 freqs col).
    float inv_freq[18];
    for (int k = 0; k < 18; ++k) {
        inv_freq[k] = static_cast<float>(1.0 / std::pow(10000.0, static_cast<double>(2 * k) / 36.0));
    }
    std::vector<float> vis_cos(static_cast<size_t>(S_v * 36));
    std::vector<float> vis_sin(static_cast<size_t>(S_v * 36));
    for (int64_t bh = 0; bh < mh; ++bh) {
        for (int64_t bw = 0; bw < mw; ++bw) {
            for (int64_t ih = 0; ih < 2; ++ih) {
                for (int64_t iw = 0; iw < 2; ++iw) {
                    const int64_t r = bh * 2 + ih;
                    const int64_t c = bw * 2 + iw;
                    const int64_t tok = ((bh * mw + bw) * 2 + ih) * 2 + iw;
                    float* cp = vis_cos.data() + static_cast<size_t>(tok) * 36;
                    float* sp = vis_sin.data() + static_cast<size_t>(tok) * 36;
                    for (int k = 0; k < 18; ++k) {
                        const float ar = static_cast<float>(r) * inv_freq[k];
                        const float ac = static_cast<float>(c) * inv_freq[k];
                        cp[k]      = std::cos(ar); sp[k]      = std::sin(ar);
                        cp[18 + k] = std::cos(ac); sp[18 + k] = std::sin(ac);
                    }
                }
            }
        }
    }

    // 4. Patch embed + pos_embed + on-chip RoPE tables (L1-4: 0 syncs across 27 vision layers).
    // Ascend 310P aclnnRotaryPositionEmbedding supports d in {32, 64, 96, 128}, not Dh=72.
    // Pad each 36-elem half to 64 -> [x_lo(36), 0(28), x_hi(36), 0(28)] (128 elems) with matching
    // [cos36, 0(28), cos36, 0(28)] / [sin36, 0(28), sin36, 0(28)]. mode=0 produces
    // [y_lo(36), 0(28), y_hi(36), 0(28)] directly in Dh_pad=128, whose Q@K^T dot product is
    // algebraically identical to Dh=72 while using the native d=128 hardware RoPE kernel.
    std::vector<uint16_t> vis_cos_f16(static_cast<size_t>(S_v * Dh_pad), 0);
    std::vector<uint16_t> vis_sin_f16(static_cast<size_t>(S_v * Dh_pad), 0);
    for (int64_t s = 0; s < S_v; ++s) {
        const float* cp = vis_cos.data() + static_cast<size_t>(s) * 36;
        const float* sp = vis_sin.data() + static_cast<size_t>(s) * 36;
        uint16_t* cdst = vis_cos_f16.data() + static_cast<size_t>(s) * Dh_pad;
        uint16_t* sdst = vis_sin_f16.data() + static_cast<size_t>(s) * Dh_pad;
        for (int d = 0; d < 36; ++d) {
            const uint16_t ch = h3m2::f32_to_f16(cp[d]);
            const uint16_t sh = h3m2::f32_to_f16(sp[d]);
            cdst[d] = ch; cdst[64 + d] = ch;
            sdst[d] = sh; sdst[64 + d] = sh;
        }
    }

    h3m2::DevBuf d_patch    = h3m2::alloc_dev(dc.device_id, patches.size() * sizeof(uint16_t));
    h3m2::DevBuf d_pos      = h3m2::alloc_dev(dc.device_id, pos_f16.size() * sizeof(uint16_t));
    h3m2::DevBuf d_vis_cos  = h3m2::alloc_dev(dc.device_id, vis_cos_f16.size() * sizeof(uint16_t));
    h3m2::DevBuf d_vis_sin  = h3m2::alloc_dev(dc.device_id, vis_sin_f16.size() * sizeof(uint16_t));
    h3m2::DevBuf d_x        = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S_v * Dv) * sizeof(uint16_t));
    h3m2::DevBuf d_norm     = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S_v * Dv) * sizeof(uint16_t));
    h3m2::DevBuf d_mean     = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S_v) * sizeof(float));
    h3m2::DevBuf d_rstd     = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S_v) * sizeof(float));
    h3m2::DevBuf d_qkv      = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S_v * 3 * Dv) * sizeof(uint16_t));
    h3m2::DevBuf d_qkv_bn   = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(3 * Hv * S_v * Dh) * sizeof(uint16_t));
    h3m2::DevBuf d_qk_pad   = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(Hv * S_v * Dh_pad) * sizeof(uint16_t));
    h3m2::DevBuf d_q        = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(Hv * S_v * Dh_pad) * sizeof(uint16_t));
    h3m2::DevBuf d_k        = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(Hv * S_v * Dh_pad) * sizeof(uint16_t));
    h3m2::DevBuf d_v        = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(Hv * S_v * Dh_pad) * sizeof(uint16_t));
    h3m2::DevBuf d_ao       = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(Hv * S_v * Dh_pad) * sizeof(uint16_t));
    h3m2::DevBuf d_ao_unpad = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(Hv * S_v * Dh) * sizeof(uint16_t));
    h3m2::DevBuf d_ao_bs    = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S_v * Dv) * sizeof(uint16_t));
    h3m2::DevBuf d_out      = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S_v * Dv) * sizeof(uint16_t));
    h3m2::DevBuf d_mlp      = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S_v * MLP) * sizeof(uint16_t));

    h3m2::h2d(dc.device_id, d_patch.ptr, patches.data(), patches.size() * sizeof(uint16_t));
    h3m2::h2d(dc.device_id, d_pos.ptr, pos_f16.data(), pos_f16.size() * sizeof(uint16_t));
    h3m2::h2d(dc.device_id, d_vis_cos.ptr, vis_cos_f16.data(), vis_cos_f16.size() * sizeof(uint16_t));
    h3m2::h2d(dc.device_id, d_vis_sin.ptr, vis_sin_f16.data(), vis_sin_f16.size() * sizeof(uint16_t));
    linear_f16_bias(dc, d_patch.ptr, patch_embed_w_, patch_embed_b_, d_x.ptr, S_v, 1536, Dv);
    h3m2::add_op(dc, d_x.ptr, d_pos.ptr, d_x.ptr, ACL_FLOAT16, {S_v, Dv});

    VisionEncoded enc;
    enc.grid_t = 1;
    enc.grid_h = gh;
    enc.grid_w = gw;
    enc.n_vis  = (gh / 2) * (gw / 2);

    const size_t qkv_plane_bytes = static_cast<size_t>(Hv * S_v * Dh) * sizeof(uint16_t);
    void* d_q_raw = d_qkv_bn.ptr;
    void* d_k_raw = static_cast<uint8_t*>(d_qkv_bn.ptr) + qkv_plane_bytes;
    void* d_v_raw = static_cast<uint8_t*>(d_qkv_bn.ptr) + 2u * qkv_plane_bytes;

    const double vis_scale = 1.0 / std::sqrt(static_cast<double>(Dh));
    for (int i = 0; i < 27; ++i) {
        const VisionBlock& b = vis_blocks_[i];
        h3m2::layer_norm_2d(dc, d_x.ptr, b.norm1_w, b.norm1_b, 1e-6, d_norm.ptr, d_mean.ptr, d_rstd.ptr,
                            ACL_FLOAT16, S_v, Dv);
        linear_f16_bias(dc, d_norm.ptr, b.qkv_w, b.qkv_b, d_qkv.ptr, S_v, Dv, 3 * Dv);

        // On-chip [S_v, 3, Hv, Dh] -> [3, Hv, S_v, Dh] + split-half pad {2,36}->{2,64} + native d=128 RoPE.
        h3m2::permute_4d(dc, d_qkv.ptr, d_qkv_bn.ptr, ACL_FLOAT16,
                         {S_v, 3, Hv, Dh}, {1, 2, 0, 3}, {3, Hv, S_v, Dh});
        h3m2::constant_pad_nd(dc, d_q_raw, {Hv, S_v, 2, 36}, {0, 28}, 0.0f,
                              d_qk_pad.ptr, {Hv, S_v, 2, 64}, ACL_FLOAT16);
        h3m2::rotary_pos_emb(dc, d_qk_pad.ptr, d_vis_cos.ptr, d_vis_sin.ptr, d_q.ptr,
                             {1, Hv, S_v, Dh_pad}, {1, 1, S_v, Dh_pad}, ACL_FLOAT16, 0);
        h3m2::constant_pad_nd(dc, d_k_raw, {Hv, S_v, 2, 36}, {0, 28}, 0.0f,
                              d_qk_pad.ptr, {Hv, S_v, 2, 64}, ACL_FLOAT16);
        h3m2::rotary_pos_emb(dc, d_qk_pad.ptr, d_vis_cos.ptr, d_vis_sin.ptr, d_k.ptr,
                             {1, Hv, S_v, Dh_pad}, {1, 1, S_v, Dh_pad}, ACL_FLOAT16, 0);
        h3m2::constant_pad_nd(dc, d_v_raw, {1, Hv, S_v, Dh}, {0, Dh_pad - Dh}, 0.0f,
                              d_v.ptr, {1, Hv, S_v, Dh_pad}, ACL_FLOAT16);

        h3m2::pfa_bnsd(dc, d_q.ptr, d_k.ptr, d_v.ptr, nullptr, d_ao.ptr,
                       Hv, S_v, S_v, Dh_pad, Hv, vis_scale, /*causal=*/false);

        // On-chip unpad [1, Hv, S_v, 128] -> [1, Hv, S_v, 72] -> [1, S_v, Hv, 72].
        h3m2::slice_dim(dc, d_ao.ptr, {1, Hv, S_v, Dh_pad}, 3, 0, Dh,
                        d_ao_unpad.ptr, {1, Hv, S_v, Dh}, ACL_FLOAT16);
        h3m2::permute_4d(dc, d_ao_unpad.ptr, d_ao_bs.ptr, ACL_FLOAT16,
                         {1, Hv, S_v, Dh}, {0, 2, 1, 3}, {1, S_v, Hv, Dh});
        linear_f16_bias(dc, d_ao_bs.ptr, b.proj_w, b.proj_b, d_out.ptr, S_v, Dv, Dv);
        h3m2::add_op(dc, d_x.ptr, d_out.ptr, d_x.ptr, ACL_FLOAT16, {S_v, Dv});

        // MLP: norm2 -> fc1 -> gelu_tanh -> fc2 -> residual
        h3m2::layer_norm_2d(dc, d_x.ptr, b.norm2_w, b.norm2_b, 1e-6, d_norm.ptr, d_mean.ptr, d_rstd.ptr,
                            ACL_FLOAT16, S_v, Dv);
        linear_f16_bias(dc, d_norm.ptr, b.fc1_w, b.fc1_b, d_mlp.ptr, S_v, Dv, MLP);
        h3m2::gelu_tanh(dc, d_mlp.ptr, d_mlp.ptr, ACL_FLOAT16, {S_v, MLP});
        linear_f16_bias(dc, d_mlp.ptr, b.fc2_w, b.fc2_b, d_out.ptr, S_v, MLP, Dv);
        h3m2::add_op(dc, d_x.ptr, d_out.ptr, d_x.ptr, ACL_FLOAT16, {S_v, Dv});

        // DeepStack mergers at layers 8, 16, 24.
        if (i == 8)       run_merger(dc, ds_mergers_[0], d_x.ptr, S_v, enc.deepstack[0]);
        else if (i == 16) run_merger(dc, ds_mergers_[1], d_x.ptr, S_v, enc.deepstack[1]);
        else if (i == 24) run_merger(dc, ds_mergers_[2], d_x.ptr, S_v, enc.deepstack[2]);
    }

    run_merger(dc, main_merger_, d_x.ptr, S_v, enc.merged);
    return enc;
}

bool Qwen3VL::encode_tokens(AclEnv& env, int die,
                            const std::vector<int64_t>& token_ids,
                            const std::vector<Qwen3VLImage>& images,
                            Qwen3VLOut& out, double* elapsed_s) {
    auto t0 = std::chrono::steady_clock::now();
    out.ok = false;
    if (die_ != die || lm_layers_.size() != 50) {
        last_err_ = "Qwen3VL not loaded on this die";
        return false;
    }
    if (token_ids.empty()) {
        last_err_ = "Qwen3VL::encode_tokens empty token_ids";
        return false;
    }
    try {
        auto& dc = env.die(die);
        dc.set_current();
        LinearRunner lr(env, op_cache_);

        constexpr int64_t D = 5120;
        constexpr int64_t H = 64;
        constexpr int64_t H_kv = 8;
        constexpr int64_t Dh = 128;
        constexpr int64_t FF = 25600;

        // 1. Run Vision Encoder for each provided image.
        std::vector<VisionEncoded> vis_list;
        vis_list.reserve(images.size());
        for (const auto& img : images) {
            if (img.height <= 0 || img.width <= 0 || img.rgb.size() != static_cast<size_t>(img.height * img.width * 3)) {
                last_err_ = "Qwen3VL invalid image buffer";
                return false;
            }
            vis_list.push_back(run_vision_single(dc, img));
        }

        // 2. Expand kImagePadId placeholders, build token_tags, mRoPE position_ids [3, S], and h_host [S, 5120].
        struct ImageSpan {
            int64_t start;
            int64_t n_vis;
            size_t vis_idx;
        };
        std::vector<ImageSpan> img_spans;
        std::vector<float> h_host;
        std::vector<int64_t> tags;
        std::vector<int64_t> pos_t, pos_h, pos_w;

        size_t next_img = 0;
        int64_t cur_pos = 0;
        // First pass: expand sequence & record spans.
        for (size_t ti = 0; ti < token_ids.size(); ++ti) {
            const int64_t tok = token_ids[ti];
            if (tok == kImagePadId && next_img < vis_list.size()) {
                const VisionEncoded& ve = vis_list[next_img];
                const int64_t start = static_cast<int64_t>(tags.size());
                img_spans.push_back({start, ve.n_vis, next_img});
                h_host.insert(h_host.end(), ve.merged.begin(), ve.merged.end());
                tags.insert(tags.end(), static_cast<size_t>(ve.n_vis), 0);

                const int64_t mh = ve.grid_h / 2;
                const int64_t mw = ve.grid_w / 2;
                for (int64_t r = 0; r < mh; ++r) {
                    for (int64_t c = 0; c < mw; ++c) {
                        pos_t.push_back(cur_pos);
                        pos_h.push_back(cur_pos + r);
                        pos_w.push_back(cur_pos + c);
                    }
                }
                cur_pos += std::max<int64_t>({1, mh, mw});
                ++next_img;
            } else {
                if (tok < 0 || tok >= 151936) {
                    last_err_ = "token_id out of vocab range: " + std::to_string(tok);
                    return false;
                }
                const uint16_t* row = embed_tokens_host_ + static_cast<size_t>(tok) * D;
                const size_t old_sz = h_host.size();
                h_host.resize(old_sz + D);
                for (int64_t d = 0; d < D; ++d) h_host[old_sz + d] = h3m2::f16_to_f32(row[d]);
                tags.push_back(1);
                pos_t.push_back(cur_pos);
                pos_h.push_back(cur_pos);
                pos_w.push_back(cur_pos);
                ++cur_pos;
            }
        }

        // Tag immediately flanking VISION_START (151652) and VISION_END (151653) with 0 (minimax.py:130-152).
        // Track original token ids at expanded indices for boundary check.
        {
            std::vector<int64_t> expanded_ids;
            expanded_ids.reserve(tags.size());
            size_t ni = 0;
            for (int64_t tok : token_ids) {
                if (tok == kImagePadId && ni < vis_list.size()) {
                    expanded_ids.insert(expanded_ids.end(), static_cast<size_t>(vis_list[ni].n_vis), kImagePadId);
                    ++ni;
                } else {
                    expanded_ids.push_back(tok);
                }
            }
            for (const auto& sp : img_spans) {
                if (sp.start > 0 && expanded_ids[static_cast<size_t>(sp.start - 1)] == kVisionStartId) {
                    tags[static_cast<size_t>(sp.start - 1)] = 0;
                }
                const int64_t end = sp.start + sp.n_vis;
                if (end < static_cast<int64_t>(expanded_ids.size()) &&
                    expanded_ids[static_cast<size_t>(end)] == kVisionEndId) {
                    tags[static_cast<size_t>(end)] = 0;
                }
            }
        }

        const int64_t S = static_cast<int64_t>(tags.size());

        // 3. Build interleaved 3D mRoPE cos/sin [S, 64] (theta=5e6, sections=[24, 20, 20]).
        // Exact match to comfy/text_encoders/llama.py:apply_interleaved_mrope:
        //   freqs[k] = T*inv[k] default; idx = 1+3*j (j=0..19) uses H; idx = 2+3*j (j=0..19) uses W.
        double inv_freq[64];
        for (int k = 0; k < 64; ++k) {
            inv_freq[k] = 1.0 / std::pow(5000000.0, static_cast<double>(2 * k) / 128.0);
        }
        std::vector<float> lm_cos(static_cast<size_t>(S * 64));
        std::vector<float> lm_sin(static_cast<size_t>(S * 64));
        for (int64_t s = 0; s < S; ++s) {
            float* cp = lm_cos.data() + static_cast<size_t>(s) * 64;
            float* sp = lm_sin.data() + static_cast<size_t>(s) * 64;
            const double pt = static_cast<double>(pos_t[s]);
            const double ph = static_cast<double>(pos_h[s]);
            const double pw = static_cast<double>(pos_w[s]);
            for (int k = 0; k < 64; ++k) {
                double p = pt;
                if (k < 60 && (k % 3) == 1) p = ph;
                else if (k < 60 && (k % 3) == 2) p = pw;
                const double ang = p * inv_freq[k];
                cp[k] = static_cast<float>(std::cos(ang));
                sp[k] = static_cast<float>(std::sin(ang));
            }
        }

        // 4. Upload residual h (FP32), causal mask (bool: 1=masked, 0=attend), and DeepStack buffers.
        // Ascend 310P PFAV3 requires Qs==Kvs aligned (multiple of 128) when attenMask is non-null.
        const int64_t S_pad = ((S + 127) / 128) * 128;
        h3m2::DevBuf d_h        = h3m2::alloc_dev(dc.device_id, h_host.size() * sizeof(float));
        h3m2::DevBuf d_norm_f32 = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * D) * sizeof(float));
        h3m2::DevBuf d_rstd     = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * H) * sizeof(float));
        h3m2::DevBuf d_norm_f16 = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * D) * sizeof(uint16_t));
        h3m2::DevBuf d_qi8_d    = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * D));
        h3m2::DevBuf d_qi8_q    = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * H * Dh));
        h3m2::DevBuf d_qi8_ff   = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * FF));
        h3m2::DevBuf d_qsc      = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S) * sizeof(float));
        h3m2::DevBuf d_q_bs     = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * H * Dh) * sizeof(uint16_t));
        h3m2::DevBuf d_k_bs     = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * H_kv * Dh) * sizeof(uint16_t));
        h3m2::DevBuf d_v_bs     = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * H_kv * Dh) * sizeof(uint16_t));
        h3m2::DevBuf d_q_bn     = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(H * S_pad * Dh) * sizeof(uint16_t));
        h3m2::DevBuf d_k_bn     = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(H_kv * S_pad * Dh) * sizeof(uint16_t));
        h3m2::DevBuf d_v_bn     = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(H_kv * S_pad * Dh) * sizeof(uint16_t));
        h3m2::DevBuf d_attn_bn  = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(H * S_pad * Dh) * sizeof(uint16_t));
        h3m2::DevBuf d_attn_bs  = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S_pad * H * Dh) * sizeof(uint16_t));
        h3m2::DevBuf d_out_f16  = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * D) * sizeof(uint16_t));
        h3m2::DevBuf d_out_f32  = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * D) * sizeof(float));
        h3m2::DevBuf d_gate     = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * FF) * sizeof(uint16_t));
        h3m2::DevBuf d_up       = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * FF) * sizeof(uint16_t));

        std::vector<uint8_t> causal_mask(static_cast<size_t>(S_pad * S_pad), 0);
        for (int64_t q = 0; q < S_pad; ++q) {
            for (int64_t k = q + 1; k < S_pad; ++k) causal_mask[static_cast<size_t>(q * S_pad + k)] = 1;
        }
        h3m2::DevBuf d_mask = h3m2::alloc_dev(dc.device_id, causal_mask.size());
        h3m2::h2d(dc.device_id, d_mask.ptr, causal_mask.data(), causal_mask.size());
        h3m2::h2d(dc.device_id, d_h.ptr, h_host.data(), h_host.size() * sizeof(float));

        // Pre-upload DeepStack features for layers 0, 1, 2 (contiguous per image span).
        std::array<std::vector<h3m2::DevBuf>, 3> d_ds;
        for (int di = 0; di < 3; ++di) {
            for (const auto& sp : img_spans) {
                const auto& vec = vis_list[sp.vis_idx].deepstack[di];
                h3m2::DevBuf buf = h3m2::alloc_dev(dc.device_id, vec.size() * sizeof(float));
                h3m2::h2d(dc.device_id, buf.ptr, vec.data(), vec.size() * sizeof(float));
                d_ds[di].push_back(std::move(buf));
            }
        }

        // On-chip 3D mRoPE tables + transpose/pad buffers (L1-4: 0 syncs across 50 LM layers).
        std::vector<uint16_t> lm_cos_f16(static_cast<size_t>(S * Dh));
        std::vector<uint16_t> lm_sin_f16(static_cast<size_t>(S * Dh));
        for (int64_t s = 0; s < S; ++s) {
            const float* cp = lm_cos.data() + static_cast<size_t>(s) * 64;
            const float* sp = lm_sin.data() + static_cast<size_t>(s) * 64;
            uint16_t* cdst = lm_cos_f16.data() + static_cast<size_t>(s) * Dh;
            uint16_t* sdst = lm_sin_f16.data() + static_cast<size_t>(s) * Dh;
            for (int d = 0; d < 64; ++d) {
                const uint16_t ch = h3m2::f32_to_f16(cp[d]);
                const uint16_t sh = h3m2::f32_to_f16(sp[d]);
                cdst[d] = ch; cdst[64 + d] = ch;
                sdst[d] = sh; sdst[64 + d] = sh;
            }
        }
        h3m2::DevBuf d_lm_cos = h3m2::alloc_dev(dc.device_id, lm_cos_f16.size() * sizeof(uint16_t));
        h3m2::DevBuf d_lm_sin = h3m2::alloc_dev(dc.device_id, lm_sin_f16.size() * sizeof(uint16_t));
        h3m2::h2d(dc.device_id, d_lm_cos.ptr, lm_cos_f16.data(), lm_cos_f16.size() * sizeof(uint16_t));
        h3m2::h2d(dc.device_id, d_lm_sin.ptr, lm_sin_f16.data(), lm_sin_f16.size() * sizeof(uint16_t));

        h3m2::DevBuf d_q_rot = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * H * Dh) * sizeof(uint16_t));
        h3m2::DevBuf d_k_rot = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S * H_kv * Dh) * sizeof(uint16_t));
        h3m2::DevBuf d_q_bn_unpad;
        h3m2::DevBuf d_k_bn_unpad;
        h3m2::DevBuf d_v_bn_unpad;
        if (S_pad > S) {
            d_q_bn_unpad = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(H * S * Dh) * sizeof(uint16_t));
            d_k_bn_unpad = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(H_kv * S * Dh) * sizeof(uint16_t));
            d_v_bn_unpad = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(H_kv * S * Dh) * sizeof(uint16_t));
        }

        // 5. Run 50 LM layers (extract layer-50 output directly, NO final norm).
        for (int i = 0; i < 50; ++i) {
            const LmLayer& l = lm_layers_[i];

            // Input RMSNorm (FP32) -> FP16 -> ConvRot256 quant ONCE -> Q, K, V projections.
            h3m2::rms_norm_2d(dc, d_h.ptr, l.in_ln_w, 1e-6, d_norm_f32.ptr, d_rstd.ptr, ACL_FLOAT, S, D);
            h3m2::cast_op(dc, d_norm_f32.ptr, ACL_FLOAT, d_norm_f16.ptr, ACL_FLOAT16, {S, D});
            h3_convrot256_dynamic_quant(dc.compute_stream, d_norm_f16.ptr, d_qi8_d.ptr, d_qsc.ptr,
                                        static_cast<uint32_t>(S), static_cast<uint32_t>(D));
            lr.quant_matmul_nz_b(dc.device_id, d_qi8_d.ptr, d_qsc.ptr, l.q_proj, d_q_bs.ptr, S);
            lr.quant_matmul_nz_b(dc.device_id, d_qi8_d.ptr, d_qsc.ptr, l.k_proj, d_k_bs.ptr, S);
            lr.quant_matmul_nz_b(dc.device_id, d_qi8_d.ptr, d_qsc.ptr, l.v_proj, d_v_bs.ptr, S);

            // Q/K per-head RMSNorm (eps=1e-6) + on-chip 3D mRoPE + BSND->BNSD transpose (+ S->S_pad pad).
            h3m2::rms_norm_2d(dc, d_q_bs.ptr, l.q_norm_w, 1e-6, d_q_bs.ptr, d_rstd.ptr, ACL_FLOAT16, S * H, Dh);
            h3m2::rms_norm_2d(dc, d_k_bs.ptr, l.k_norm_w, 1e-6, d_k_bs.ptr, d_rstd.ptr, ACL_FLOAT16, S * H_kv, Dh);

            h3m2::rotary_pos_emb(dc, d_q_bs.ptr, d_lm_cos.ptr, d_lm_sin.ptr, d_q_rot.ptr,
                                 {1, S, H, Dh}, {1, S, 1, Dh}, ACL_FLOAT16, 0);
            h3m2::rotary_pos_emb(dc, d_k_bs.ptr, d_lm_cos.ptr, d_lm_sin.ptr, d_k_rot.ptr,
                                 {1, S, H_kv, Dh}, {1, S, 1, Dh}, ACL_FLOAT16, 0);

            if (S_pad == S) {
                h3m2::permute_4d(dc, d_q_rot.ptr, d_q_bn.ptr, ACL_FLOAT16,
                                 {1, S, H, Dh}, {0, 2, 1, 3}, {1, H, S, Dh});
                h3m2::permute_4d(dc, d_k_rot.ptr, d_k_bn.ptr, ACL_FLOAT16,
                                 {1, S, H_kv, Dh}, {0, 2, 1, 3}, {1, H_kv, S, Dh});
                h3m2::permute_4d(dc, d_v_bs.ptr, d_v_bn.ptr, ACL_FLOAT16,
                                 {1, S, H_kv, Dh}, {0, 2, 1, 3}, {1, H_kv, S, Dh});
            } else {
                h3m2::permute_4d(dc, d_q_rot.ptr, d_q_bn_unpad.ptr, ACL_FLOAT16,
                                 {1, S, H, Dh}, {0, 2, 1, 3}, {1, H, S, Dh});
                h3m2::permute_4d(dc, d_k_rot.ptr, d_k_bn_unpad.ptr, ACL_FLOAT16,
                                 {1, S, H_kv, Dh}, {0, 2, 1, 3}, {1, H_kv, S, Dh});
                h3m2::permute_4d(dc, d_v_bs.ptr, d_v_bn_unpad.ptr, ACL_FLOAT16,
                                 {1, S, H_kv, Dh}, {0, 2, 1, 3}, {1, H_kv, S, Dh});
                h3m2::constant_pad_nd(dc, d_q_bn_unpad.ptr, {1, H, S, Dh}, {0, 0, 0, S_pad - S}, 0.0f,
                                      d_q_bn.ptr, {1, H, S_pad, Dh}, ACL_FLOAT16);
                h3m2::constant_pad_nd(dc, d_k_bn_unpad.ptr, {1, H_kv, S, Dh}, {0, 0, 0, S_pad - S}, 0.0f,
                                      d_k_bn.ptr, {1, H_kv, S_pad, Dh}, ACL_FLOAT16);
                h3m2::constant_pad_nd(dc, d_v_bn_unpad.ptr, {1, H_kv, S, Dh}, {0, 0, 0, S_pad - S}, 0.0f,
                                      d_v_bn.ptr, {1, H_kv, S_pad, Dh}, ACL_FLOAT16);
            }

            // Causal GQA FlashAttention (H=64, H_kv=8, Dh=128) -> K4 BNSD->BSND -> o_proj -> residual.
            h3m2::pfa_bnsd(dc, d_q_bn.ptr, d_k_bn.ptr, d_v_bn.ptr, d_mask.ptr, d_attn_bn.ptr,
                           H, S_pad, S_pad, Dh, H_kv, 0.0, /*causal=*/true);
            h3_bnsd_to_bsnd(dc.compute_stream, d_attn_bn.ptr, d_attn_bs.ptr,
                            static_cast<uint32_t>(S_pad), static_cast<uint32_t>(H), static_cast<uint32_t>(Dh));
            lr.convrot_linear_nz_b(dc.device_id, d_attn_bs.ptr, d_qi8_q.ptr, d_qsc.ptr,
                                              l.o_proj, d_out_f16.ptr, S);
            h3m2::cast_op(dc, d_out_f16.ptr, ACL_FLOAT16, d_out_f32.ptr, ACL_FLOAT, {S, D});
            h3m2::add_op(dc, d_h.ptr, d_out_f32.ptr, d_h.ptr, ACL_FLOAT, {S, D});

            // Post-attention RMSNorm -> ConvRot256 quant ONCE -> gate_proj + up_proj -> SiLU*up -> down_proj -> residual.
            h3m2::rms_norm_2d(dc, d_h.ptr, l.post_ln_w, 1e-6, d_norm_f32.ptr, d_rstd.ptr, ACL_FLOAT, S, D);
            h3m2::cast_op(dc, d_norm_f32.ptr, ACL_FLOAT, d_norm_f16.ptr, ACL_FLOAT16, {S, D});
            h3_convrot256_dynamic_quant(dc.compute_stream, d_norm_f16.ptr, d_qi8_d.ptr, d_qsc.ptr,
                                        static_cast<uint32_t>(S), static_cast<uint32_t>(D));
            lr.quant_matmul_nz_b(dc.device_id, d_qi8_d.ptr, d_qsc.ptr, l.gate_proj, d_gate.ptr, S);
            lr.quant_matmul_nz_b(dc.device_id, d_qi8_d.ptr, d_qsc.ptr, l.up_proj, d_up.ptr, S);
            h3m2::silu_op(dc, d_gate.ptr, d_gate.ptr, ACL_FLOAT16, {S, FF});
            h3m2::mul_op(dc, d_gate.ptr, d_up.ptr, d_gate.ptr, ACL_FLOAT16, {S, FF});
            lr.convrot_linear_nz_b(dc.device_id, d_gate.ptr, d_qi8_ff.ptr, d_qsc.ptr,
                                              l.down_proj, d_out_f16.ptr, S);
            h3m2::cast_op(dc, d_out_f16.ptr, ACL_FLOAT16, d_out_f32.ptr, ACL_FLOAT, {S, D});
            h3m2::add_op(dc, d_h.ptr, d_out_f32.ptr, d_h.ptr, ACL_FLOAT, {S, D});

            // DeepStack injection after LM layers 0, 1, 2 at visual token spans.
            if (i < 3 && !img_spans.empty()) {
                for (size_t si = 0; si < img_spans.size(); ++si) {
                    const auto& sp = img_spans[si];
                    float* dst_span = static_cast<float*>(d_h.ptr) + static_cast<size_t>(sp.start) * D;
                    h3m2::add_op(dc, dst_span, d_ds[i][si].ptr, dst_span, ACL_FLOAT, {sp.n_vis, D});
                }
            }
            dc.sync_compute();
        }

        dc.sync_compute();
        out.text_embeds.resize(static_cast<size_t>(S * D));
        h3m2::d2h(dc.device_id, out.text_embeds.data(), d_h.ptr, out.text_embeds.size() * sizeof(float));
        out.token_tags = std::move(tags);
        out.seq_len = static_cast<int32_t>(S);
        out.hidden_dim = static_cast<int32_t>(D);
        out.sha256 = compute_key_sha256(token_ids, images);
        out.ok = true;
        if (elapsed_s) *elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return true;
    } catch (const std::exception& ex) {
        last_err_ = std::string("Qwen3VL::encode_tokens exception: ") + ex.what();
        return false;
    }
}


bool Qwen3VL::encode_tokens(AclEnv& env, int die,
                            const std::vector<int32_t>& token_ids,
                            const std::vector<Qwen3VLImage>& images,
                            Qwen3VLOut& out, double* elapsed_s) {
    std::vector<int64_t> ids64(token_ids.begin(), token_ids.end());
    return encode_tokens(env, die, ids64, images, out, elapsed_s);
}

bool save_h3cond(const std::string& path, const H3CondCache& cond) {
    if (cond.text_len <= 0 || cond.text_len > 100000 ||
        cond.text_embeds.size() != static_cast<size_t>(cond.text_len) * 5120u ||
        cond.token_tags.size() != static_cast<size_t>(cond.text_len) ||
        cond.ref_latents.size() > 32u) {
        return false;
    }
    const std::string tmp_path = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    {
        std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        Sha256 h;
        auto write_h = [&](const void* data, size_t n) {
            h.update(data, n);
            f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n));
        };
        H3CondV3Header hdr{};
        std::memcpy(hdr.magic, "H3CND003", 8);
        hdr.version = 3u;
        hdr.hidden_dim = 5120u;
        hdr.latent_c = 24u;
        hdr.dtype = 0u;
        hdr.text_len = static_cast<uint32_t>(cond.text_len);
        hdr.n_refs = static_cast<uint32_t>(cond.ref_latents.size());
        hdr.ref_image_mode = cond.ref_image_mode;
        std::memcpy(hdr.weight_fingerprint, cond.weight_fingerprint.data(), 16);
        std::memcpy(hdr.prompt_sha256, cond.sha256.data(), 32);
        hdr.reserved = 0u;
        write_h(&hdr, sizeof(hdr));
        write_h(cond.text_embeds.data(), cond.text_embeds.size() * sizeof(float));
        write_h(cond.token_tags.data(), cond.token_tags.size() * sizeof(int64_t));
        for (const auto& rl : cond.ref_latents) {
            if (rl.t <= 0 || rl.t > 1024 || rl.h <= 0 || rl.h > 4096 || rl.w <= 0 || rl.w > 4096) {
                std::remove(tmp_path.c_str());
                return false;
            }
            const uint64_t expected = 24ULL * static_cast<uint64_t>(rl.t) *
                                      static_cast<uint64_t>(rl.h) * static_cast<uint64_t>(rl.w);
            if (expected > (256ULL * 1024ULL * 1024ULL) || rl.latent.size() != static_cast<size_t>(expected)) {
                std::remove(tmp_path.c_str());
                return false;
            }
            write_h(&rl.t, 4);
            write_h(&rl.h, 4);
            write_h(&rl.w, 4);
            write_h(rl.latent.data(), rl.latent.size() * sizeof(float));
        }
        auto digest = h.final_bytes();
        f.write(reinterpret_cast<const char*>(digest.data()), 32);
        f.flush();
        if (!f.good()) {
            std::remove(tmp_path.c_str());
            return false;
        }
    }
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    return true;
}

bool load_h3cond(const std::string& path, H3CondCache& cond) {
    // H5 pre-allocation hardening: check file size, validate header bounds, and verify
    // streaming SHA-256 over [0 .. file_size - 32) BEFORE allocating any payload buffers.
    constexpr uint64_t kMaxCondFileBytes = 4ULL * 1024ULL * 1024ULL * 1024ULL; // 4 GiB hard cap
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamoff raw_sz = f.tellg();
    if (raw_sz < static_cast<std::streamoff>(sizeof(H3CondV3Header) + 32u)) return false;
    const uint64_t file_size = static_cast<uint64_t>(raw_sz);
    if (file_size > kMaxCondFileBytes) return false;
    const uint64_t payload_end = file_size - 32ULL;

    f.seekg(0, std::ios::beg);
    H3CondV3Header hdr{};
    if (!f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;
    if (std::memcmp(hdr.magic, "H3CND003", 8) != 0) return false;
    if (hdr.version != 3u || hdr.hidden_dim != 5120u || hdr.latent_c != 24u || hdr.dtype != 0u) return false;
    if (hdr.text_len == 0u || hdr.text_len > 100000u || hdr.n_refs > 32u) return false;

    const uint64_t embeds_bytes = static_cast<uint64_t>(hdr.text_len) * 5120ULL * sizeof(float);
    const uint64_t tags_bytes   = static_cast<uint64_t>(hdr.text_len) * sizeof(int64_t);
    const uint64_t min_refs_hdr = static_cast<uint64_t>(hdr.n_refs) * 12ULL;
    const uint64_t min_needed   = static_cast<uint64_t>(sizeof(H3CondV3Header)) + embeds_bytes + tags_bytes + min_refs_hdr;
    if (min_needed > payload_end) return false;

    // Stream-verify full-file SHA-256 over [0 .. payload_end) with fixed 64 KiB buffer (0 payload alloc).
    f.seekg(0, std::ios::beg);
    Sha256 h;
    std::array<char, 65536> io_buf{};
    uint64_t rem = payload_end;
    while (rem > 0) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, io_buf.size()));
        if (!f.read(io_buf.data(), static_cast<std::streamsize>(chunk))) return false;
        h.update(io_buf.data(), chunk);
        rem -= chunk;
    }
    std::array<uint8_t, 32> stored_file_sha{};
    if (!f.read(reinterpret_cast<char*>(stored_file_sha.data()), 32)) return false;
    if (h.final_bytes() != stored_file_sha) return false;

    // Authenticated! Now validate per-ref bounds against remaining file size and materialize.
    f.seekg(static_cast<std::streamoff>(sizeof(H3CondV3Header)), std::ios::beg);
    uint64_t pos = sizeof(H3CondV3Header);
    H3CondCache tmp;
    tmp.text_len = static_cast<int32_t>(hdr.text_len);
    tmp.ref_image_mode = hdr.ref_image_mode;
    std::memcpy(tmp.weight_fingerprint.data(), hdr.weight_fingerprint, 16);
    std::memcpy(tmp.sha256.data(), hdr.prompt_sha256, 32);
    tmp.text_embeds.resize(static_cast<size_t>(hdr.text_len) * 5120u);
    tmp.token_tags.resize(static_cast<size_t>(hdr.text_len));
    if (!f.read(reinterpret_cast<char*>(tmp.text_embeds.data()), static_cast<std::streamsize>(embeds_bytes))) return false;
    pos += embeds_bytes;
    if (!f.read(reinterpret_cast<char*>(tmp.token_tags.data()), static_cast<std::streamsize>(tags_bytes))) return false;
    pos += tags_bytes;

    tmp.ref_latents.resize(hdr.n_refs);
    for (uint32_t i = 0; i < hdr.n_refs; ++i) {
        if (pos + 12ULL > payload_end) return false;
        auto& rl = tmp.ref_latents[i];
        if (!f.read(reinterpret_cast<char*>(&rl.t), 4) ||
            !f.read(reinterpret_cast<char*>(&rl.h), 4) ||
            !f.read(reinterpret_cast<char*>(&rl.w), 4)) {
            return false;
        }
        pos += 12ULL;
        if (rl.t <= 0 || rl.t > 1024 || rl.h <= 0 || rl.h > 4096 || rl.w <= 0 || rl.w > 4096) return false;
        const uint64_t elems = 24ULL * static_cast<uint64_t>(rl.t) *
                               static_cast<uint64_t>(rl.h) * static_cast<uint64_t>(rl.w);
        if (elems > (256ULL * 1024ULL * 1024ULL)) return false;
        const uint64_t lat_bytes = elems * sizeof(float);
        if (pos + lat_bytes > payload_end) return false;
        rl.latent.resize(static_cast<size_t>(elems));
        if (!f.read(reinterpret_cast<char*>(rl.latent.data()), static_cast<std::streamsize>(lat_bytes))) return false;
        pos += lat_bytes;
    }
    if (pos != payload_end) return false;
    cond = std::move(tmp);
    return true;
}

} // namespace h3
