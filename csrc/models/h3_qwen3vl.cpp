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

// Self-contained FIPS 180-4 SHA-256 (zero external deps).
class Sha256 {
public:
    Sha256() {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
    }
    void update(const void* data, size_t len) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total_bits_ += static_cast<uint64_t>(len) * 8ULL;
        while (len > 0) {
            size_t take = std::min(len, 64 - buf_len_);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take; p += take; len -= take;
            if (buf_len_ == 64) { transform(buf_); buf_len_ = 0; }
        }
    }
    std::array<uint8_t, 32> finalize() {
        buf_[buf_len_++] = 0x80;
        if (buf_len_ > 56) {
            std::memset(buf_ + buf_len_, 0, 64 - buf_len_);
            transform(buf_);
            buf_len_ = 0;
        }
        std::memset(buf_ + buf_len_, 0, 56 - buf_len_);
        for (int i = 0; i < 8; ++i) {
            buf_[56 + i] = static_cast<uint8_t>((total_bits_ >> (56 - 8 * i)) & 0xFFu);
        }
        transform(buf_);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = static_cast<uint8_t>((h_[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = static_cast<uint8_t>((h_[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = static_cast<uint8_t>((h_[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = static_cast<uint8_t>(h_[i] & 0xFFu);
        }
        return out;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }
    void transform(const uint8_t block[64]) {
        static const uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }
    uint32_t h_[8]{};
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;
    uint64_t total_bits_ = 0;
};

struct H3CondHeader {
    char magic[8];
    uint32_t version;
    uint32_t seq_len;
    uint32_t hidden_dim;
    uint32_t reserved;
    uint8_t sha256[32];
};
static_assert(sizeof(H3CondHeader) == 56, "H3CondHeader size mismatch");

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
    release_device();
    embed_tokens_host_ = nullptr;
    pos_embed_host_ = nullptr;
    loader_.close();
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
                                                    const std::vector<Qwen3VLImage>& images) {
    Sha256 s;
    const char tag[] = "H3COND_QWEN3VL_V1";
    s.update(tag, sizeof(tag) - 1);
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
    return s.finalize();
}

std::string Qwen3VL::sha256_hex(const std::array<uint8_t, 32>& digest) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (uint8_t b : digest) oss << std::setw(2) << static_cast<int>(b);
    return oss.str();
}

bool Qwen3VL::save_h3cond(const std::string& path, const Qwen3VLOut& cond) {
    if (!cond.ok || cond.seq_len <= 0 || cond.hidden_dim <= 0) return false;
    if (cond.text_embeds.size() != static_cast<size_t>(cond.seq_len * cond.hidden_dim)) return false;
    if (cond.token_tags.size() != static_cast<size_t>(cond.seq_len)) return false;
    const std::string tmp_path = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
    {
        std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        H3CondHeader hdr{};
        std::memcpy(hdr.magic, "H3COND01", 8);
        hdr.version = 1;
        hdr.seq_len = static_cast<uint32_t>(cond.seq_len);
        hdr.hidden_dim = static_cast<uint32_t>(cond.hidden_dim);
        hdr.reserved = 0;
        std::memcpy(hdr.sha256, cond.sha256.data(), 32);
        f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char*>(cond.text_embeds.data()),
                static_cast<std::streamsize>(cond.text_embeds.size() * sizeof(float)));
        f.write(reinterpret_cast<const char*>(cond.token_tags.data()),
                static_cast<std::streamsize>(cond.token_tags.size() * sizeof(int64_t)));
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

bool Qwen3VL::load_h3cond(const std::string& path, QwenConditioning& cond,
                          const std::array<uint8_t, 32>* expected_sha256) {
    cond.ok = false;
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    H3CondHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!f || std::memcmp(hdr.magic, "H3COND01", 8) != 0 || hdr.version != 1 ||
        hdr.seq_len == 0 || hdr.hidden_dim == 0) {
        return false;
    }
    if (expected_sha256 && std::memcmp(hdr.sha256, expected_sha256->data(), 32) != 0) {
        return false;
    }
    cond.seq_len = hdr.seq_len;
    cond.hidden_dim = hdr.hidden_dim;
    std::memcpy(cond.sha256.data(), hdr.sha256, 32);
    cond.text_embeds.resize(static_cast<size_t>(cond.seq_len * cond.hidden_dim));
    cond.token_tags.resize(static_cast<size_t>(cond.seq_len));
    f.read(reinterpret_cast<char*>(cond.text_embeds.data()),
           static_cast<std::streamsize>(cond.text_embeds.size() * sizeof(float)));
    f.read(reinterpret_cast<char*>(cond.token_tags.data()),
           static_cast<std::streamsize>(cond.token_tags.size() * sizeof(int64_t)));
    if (!f) return false;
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

    // 4. Patch embed + pos_embed on NPU.
    h3m2::DevBuf d_patch  = h3m2::alloc_dev(dc.device_id, patches.size() * sizeof(uint16_t));
    h3m2::DevBuf d_pos    = h3m2::alloc_dev(dc.device_id, pos_f16.size() * sizeof(uint16_t));
    h3m2::DevBuf d_x      = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S_v * Dv) * sizeof(uint16_t));
    h3m2::DevBuf d_norm   = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S_v * Dv) * sizeof(uint16_t));
    h3m2::DevBuf d_mean   = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S_v) * sizeof(float));
    h3m2::DevBuf d_rstd   = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S_v) * sizeof(float));
    h3m2::DevBuf d_qkv    = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S_v * 3 * Dv) * sizeof(uint16_t));
    h3m2::DevBuf d_q      = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(Hv * S_v * Dh_pad) * sizeof(uint16_t));
    h3m2::DevBuf d_k      = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(Hv * S_v * Dh_pad) * sizeof(uint16_t));
    h3m2::DevBuf d_v      = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(Hv * S_v * Dh_pad) * sizeof(uint16_t));
    h3m2::DevBuf d_ao     = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(Hv * S_v * Dh_pad) * sizeof(uint16_t));
    h3m2::DevBuf d_ao_bs  = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S_v * Dv) * sizeof(uint16_t));
    h3m2::DevBuf d_out    = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S_v * Dv) * sizeof(uint16_t));
    h3m2::DevBuf d_mlp    = h3m2::alloc_dev(dc.device_id, static_cast<size_t>(S_v * MLP) * sizeof(uint16_t));

    h3m2::h2d(dc.device_id, d_patch.ptr, patches.data(), patches.size() * sizeof(uint16_t));
    h3m2::h2d(dc.device_id, d_pos.ptr, pos_f16.data(), pos_f16.size() * sizeof(uint16_t));
    linear_f16_bias(dc, d_patch.ptr, patch_embed_w_, patch_embed_b_, d_x.ptr, S_v, 1536, Dv);
    h3m2::add_op(dc, d_x.ptr, d_pos.ptr, d_x.ptr, ACL_FLOAT16, {S_v, Dv});

    std::vector<uint16_t> qkv_h(static_cast<size_t>(S_v * 3 * Dv));
    std::vector<uint16_t> q_bn(static_cast<size_t>(Hv * S_v * Dh_pad), 0);
    std::vector<uint16_t> k_bn(static_cast<size_t>(Hv * S_v * Dh_pad), 0);
    std::vector<uint16_t> v_bn(static_cast<size_t>(Hv * S_v * Dh_pad), 0);
    std::vector<uint16_t> ao_bn(static_cast<size_t>(Hv * S_v * Dh_pad));
    std::vector<uint16_t> ao_bs(static_cast<size_t>(S_v * Dv));

    VisionEncoded enc;
    enc.grid_t = 1;
    enc.grid_h = gh;
    enc.grid_w = gw;
    enc.n_vis  = (gh / 2) * (gw / 2);

    const double vis_scale = 1.0 / std::sqrt(static_cast<double>(Dh));
    for (int i = 0; i < 27; ++i) {
        const VisionBlock& b = vis_blocks_[i];
        h3m2::layer_norm_2d(dc, d_x.ptr, b.norm1_w, b.norm1_b, 1e-6, d_norm.ptr, d_mean.ptr, d_rstd.ptr,
                            ACL_FLOAT16, S_v, Dv);
        linear_f16_bias(dc, d_norm.ptr, b.qkv_w, b.qkv_b, d_qkv.ptr, S_v, Dv, 3 * Dv);
        dc.sync_compute();
        h3m2::d2h(dc.device_id, qkv_h.data(), d_qkv.ptr, qkv_h.size() * sizeof(uint16_t));

        // qkv is [S_v, 3, Hv=16, Dh=72]. Apply split-half 2D RoPE to Q/K and pack BNSD [16, S_v, 128] (zero-padded).
        for (int64_t s = 0; s < S_v; ++s) {
            const float* cp = vis_cos.data() + static_cast<size_t>(s) * 36;
            const float* sp = vis_sin.data() + static_cast<size_t>(s) * 36;
            const uint16_t* row = qkv_h.data() + static_cast<size_t>(s) * (3 * Dv);
            for (int64_t h = 0; h < Hv; ++h) {
                const uint16_t* q_src = row + static_cast<size_t>(0 * Dv + h * Dh);
                const uint16_t* k_src = row + static_cast<size_t>(1 * Dv + h * Dh);
                const uint16_t* v_src = row + static_cast<size_t>(2 * Dv + h * Dh);
                uint16_t* q_dst = q_bn.data() + (static_cast<size_t>(h) * S_v + s) * Dh_pad;
                uint16_t* k_dst = k_bn.data() + (static_cast<size_t>(h) * S_v + s) * Dh_pad;
                uint16_t* v_dst = v_bn.data() + (static_cast<size_t>(h) * S_v + s) * Dh_pad;
                for (int d = 0; d < 36; ++d) {
                    const float c = cp[d], sn = sp[d];
                    const float qa = h3m2::f16_to_f32(q_src[d]);
                    const float qb = h3m2::f16_to_f32(q_src[36 + d]);
                    q_dst[d]      = h3m2::f32_to_f16(qa * c - qb * sn);
                    q_dst[36 + d] = h3m2::f32_to_f16(qb * c + qa * sn);
                    const float ka = h3m2::f16_to_f32(k_src[d]);
                    const float kb = h3m2::f16_to_f32(k_src[36 + d]);
                    k_dst[d]      = h3m2::f32_to_f16(ka * c - kb * sn);
                    k_dst[36 + d] = h3m2::f32_to_f16(kb * c + ka * sn);
                }
                std::memcpy(v_dst, v_src, Dh * sizeof(uint16_t));
            }
        }
        h3m2::h2d(dc.device_id, d_q.ptr, q_bn.data(), q_bn.size() * sizeof(uint16_t));
        h3m2::h2d(dc.device_id, d_k.ptr, k_bn.data(), k_bn.size() * sizeof(uint16_t));
        h3m2::h2d(dc.device_id, d_v.ptr, v_bn.data(), v_bn.size() * sizeof(uint16_t));
        h3m2::pfa_bnsd(dc, d_q.ptr, d_k.ptr, d_v.ptr, nullptr, d_ao.ptr,
                       Hv, S_v, S_v, Dh_pad, Hv, vis_scale, /*causal=*/false);
        dc.sync_compute();
        h3m2::d2h(dc.device_id, ao_bn.data(), d_ao.ptr, ao_bn.size() * sizeof(uint16_t));

        // Unpad [Hv, S_v, 128] -> [S_v, Hv*72=1152].
        for (int64_t s = 0; s < S_v; ++s) {
            uint16_t* dst = ao_bs.data() + static_cast<size_t>(s) * Dv;
            for (int64_t h = 0; h < Hv; ++h) {
                const uint16_t* src = ao_bn.data() + (static_cast<size_t>(h) * S_v + s) * Dh_pad;
                std::memcpy(dst + h * Dh, src, Dh * sizeof(uint16_t));
            }
        }
        h3m2::h2d(dc.device_id, d_ao_bs.ptr, ao_bs.data(), ao_bs.size() * sizeof(uint16_t));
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

        std::vector<uint16_t> q_h(static_cast<size_t>(S * H * Dh));
        std::vector<uint16_t> k_h(static_cast<size_t>(S * H_kv * Dh));
        std::vector<uint16_t> v_h(static_cast<size_t>(S * H_kv * Dh));
        std::vector<uint16_t> q_bn_h(static_cast<size_t>(H * S_pad * Dh), 0);
        std::vector<uint16_t> k_bn_h(static_cast<size_t>(H_kv * S_pad * Dh), 0);
        std::vector<uint16_t> v_bn_h(static_cast<size_t>(H_kv * S_pad * Dh), 0);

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

            // Q/K per-head RMSNorm (eps=1e-6) on device.
            h3m2::rms_norm_2d(dc, d_q_bs.ptr, l.q_norm_w, 1e-6, d_q_bs.ptr, d_rstd.ptr, ACL_FLOAT16, S * H, Dh);
            h3m2::rms_norm_2d(dc, d_k_bs.ptr, l.k_norm_w, 1e-6, d_k_bs.ptr, d_rstd.ptr, ACL_FLOAT16, S * H_kv, Dh);
            dc.sync_compute();

            // Interleaved split-half 3D mRoPE + BSND->BNSD transpose in FP32.
            h3m2::d2h(dc.device_id, q_h.data(), d_q_bs.ptr, q_h.size() * sizeof(uint16_t));
            h3m2::d2h(dc.device_id, k_h.data(), d_k_bs.ptr, k_h.size() * sizeof(uint16_t));
            h3m2::d2h(dc.device_id, v_h.data(), d_v_bs.ptr, v_h.size() * sizeof(uint16_t));

            for (int64_t s = 0; s < S; ++s) {
                const float* cp = lm_cos.data() + static_cast<size_t>(s) * 64;
                const float* sp = lm_sin.data() + static_cast<size_t>(s) * 64;
                for (int64_t h = 0; h < H; ++h) {
                    const uint16_t* src = q_h.data() + (static_cast<size_t>(s) * H + h) * Dh;
                    uint16_t* dst = q_bn_h.data() + (static_cast<size_t>(h) * S_pad + s) * Dh;
                    for (int d = 0; d < 64; ++d) {
                        const float a = h3m2::f16_to_f32(src[d]);
                        const float b = h3m2::f16_to_f32(src[64 + d]);
                        dst[d]      = h3m2::f32_to_f16(a * cp[d] - b * sp[d]);
                        dst[64 + d] = h3m2::f32_to_f16(b * cp[d] + a * sp[d]);
                    }
                }
                for (int64_t h = 0; h < H_kv; ++h) {
                    const uint16_t* ksrc = k_h.data() + (static_cast<size_t>(s) * H_kv + h) * Dh;
                    uint16_t* kdst = k_bn_h.data() + (static_cast<size_t>(h) * S_pad + s) * Dh;
                    for (int d = 0; d < 64; ++d) {
                        const float a = h3m2::f16_to_f32(ksrc[d]);
                        const float b = h3m2::f16_to_f32(ksrc[64 + d]);
                        kdst[d]      = h3m2::f32_to_f16(a * cp[d] - b * sp[d]);
                        kdst[64 + d] = h3m2::f32_to_f16(b * cp[d] + a * sp[d]);
                    }
                    const uint16_t* vsrc = v_h.data() + (static_cast<size_t>(s) * H_kv + h) * Dh;
                    uint16_t* vdst = v_bn_h.data() + (static_cast<size_t>(h) * S_pad + s) * Dh;
                    std::memcpy(vdst, vsrc, Dh * sizeof(uint16_t));
                }
            }
            h3m2::h2d(dc.device_id, d_q_bn.ptr, q_bn_h.data(), q_bn_h.size() * sizeof(uint16_t));
            h3m2::h2d(dc.device_id, d_k_bn.ptr, k_bn_h.data(), k_bn_h.size() * sizeof(uint16_t));
            h3m2::h2d(dc.device_id, d_v_bn.ptr, v_bn_h.data(), v_bn_h.size() * sizeof(uint16_t));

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
    if (cond.text_len <= 0 ||
        cond.text_embeds.size() != static_cast<size_t>(cond.text_len) * 5120 ||
        cond.token_tags.size() != static_cast<size_t>(cond.text_len)) {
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
        const char magic[8] = {'H','3','C','N','D','0','0','2'};
        const uint32_t version = 2;
        const uint32_t n_refs = static_cast<uint32_t>(cond.ref_latents.size());
        write_h(magic, 8);
        write_h(&version, 4);
        write_h(&cond.text_len, 4);
        write_h(&n_refs, 4);
        write_h(cond.text_embeds.data(), cond.text_embeds.size() * sizeof(float));
        write_h(cond.token_tags.data(), cond.token_tags.size() * sizeof(int64_t));
        for (const auto& rl : cond.ref_latents) {
            if (rl.t <= 0 || rl.h <= 0 || rl.w <= 0) {
                std::remove(tmp_path.c_str());
                return false;
            }
            const size_t expected = static_cast<size_t>(24) * static_cast<size_t>(rl.t) *
                                    static_cast<size_t>(rl.h) * static_cast<size_t>(rl.w);
            if (rl.latent.size() != expected) {
                std::remove(tmp_path.c_str());
                return false;
            }
            write_h(&rl.t, 4);
            write_h(&rl.h, 4);
            write_h(&rl.w, 4);
            write_h(rl.latent.data(), rl.latent.size() * sizeof(float));
        }
        auto digest = h.finalize();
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
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    Sha256 h;
    auto read_h = [&](void* data, size_t n) -> bool {
        if (!f.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(n))) return false;
        h.update(data, n);
        return true;
    };
    char magic[8] = {};
    uint32_t version = 0, n_refs = 0;
    int32_t text_len = 0;
    if (!read_h(magic, 8) || std::memcmp(magic, "H3CND002", 8) != 0) return false;
    if (!read_h(&version, 4) || version != 2) return false;
    if (!read_h(&text_len, 4) || text_len <= 0 || text_len > 100000) return false;
    if (!read_h(&n_refs, 4) || n_refs > 32) return false;

    H3CondCache tmp;
    tmp.text_len = text_len;
    tmp.text_embeds.resize(static_cast<size_t>(text_len) * 5120);
    tmp.token_tags.resize(static_cast<size_t>(text_len));
    if (!read_h(tmp.text_embeds.data(), tmp.text_embeds.size() * sizeof(float))) return false;
    if (!read_h(tmp.token_tags.data(), tmp.token_tags.size() * sizeof(int64_t))) return false;
    tmp.ref_latents.resize(n_refs);
    for (uint32_t i = 0; i < n_refs; ++i) {
        auto& rl = tmp.ref_latents[i];
        if (!read_h(&rl.t, 4) || !read_h(&rl.h, 4) || !read_h(&rl.w, 4)) return false;
        if (rl.t <= 0 || rl.t > 1024 || rl.h <= 0 || rl.h > 4096 || rl.w <= 0 || rl.w > 4096) return false;
        const uint64_t elems = 24ULL * static_cast<uint64_t>(rl.t) *
                               static_cast<uint64_t>(rl.h) * static_cast<uint64_t>(rl.w);
        if (elems > (256ULL * 1024ULL * 1024ULL)) return false; // 1 GiB cap per ref latent
        rl.latent.resize(static_cast<size_t>(elems));
        if (!read_h(rl.latent.data(), rl.latent.size() * sizeof(float))) return false;
    }
    std::array<uint8_t, 32> stored{};
    if (!f.read(reinterpret_cast<char*>(stored.data()), 32)) return false;
    auto computed = h.finalize();
    if (stored != computed) return false;
    tmp.sha256 = stored;
    cond = std::move(tmp);
    return true;
}

} // namespace h3
