#include "h3_audio_vae.h"

#include "h3_kernels.h"
#include "h3_m2_common.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace h3 {
namespace {

void conv1d(h3m2::DevBuf& out, DieContext& dc,
            const void* x, const std::vector<int64_t>& xs,
            const void* w, const std::vector<int64_t>& ws,
            const void* bias, int64_t L_out,
            const std::vector<int64_t>& stride, const std::vector<int64_t>& pad,
            const std::vector<int64_t>& dil, bool transposed,
            const std::vector<int64_t>& out_pad) {
    int64_t out_c = transposed ? ws[1] : ws[0];
    std::vector<int64_t> os{xs[0], out_c, L_out};
    h3m2::conv_nd(dc, x, ACL_FLOAT, xs, w, ACL_FLOAT, ws, bias, ACL_FLOAT,
                  stride, pad, dil, transposed, out_pad, out.ptr, ACL_FLOAT, os);
}

void activation1d(aclrtStream stream, const AudioVae& vae,
                  const std::string& act_prefix, const void* x,
                  void* y, int64_t B, int64_t C, int64_t L) {
    const void* alpha = vae.dev_ptr(act_prefix + ".act.alpha");
    const void* beta  = vae.dev_ptr(act_prefix + ".act.beta");
    const void* up    = vae.dev_ptr(act_prefix + ".upsample.filter");
    const void* down  = vae.dev_ptr(act_prefix + ".downsample.lowpass.filter");
    if (!alpha || !beta || !up || !down)
        throw std::runtime_error("missing Activation1d tensors for " + act_prefix);
    h3::h3_audio_snakebeta_act1d(stream, x, alpha, beta, up, down, y,
                                 static_cast<uint32_t>(B), static_cast<uint32_t>(C),
                                 static_cast<uint32_t>(L));
}

// AMPBlock1: kernel size k is fixed per resblock (3, 7, or 11);
// dilations are (1, 3, 5) across d=0,1,2.
// For each d: xt = act[2d](x); xt = conv1[d](xt); xt = act[2d+1](xt); xt = conv2[d](xt); x += xt.
void amp_block(DieContext& dc, const AudioVae& vae,
               const std::string& prefix, int64_t k, h3m2::DevBuf& x,
               int64_t B, int64_t C, int64_t L,
               h3m2::DevBuf& scratch_a, h3m2::DevBuf& scratch_b,
               h3m2::DevBuf& scratch_c) {
    static const int64_t kDilations[3] = {1, 3, 5};
    std::vector<int64_t> xs{B, C, L};
    for (int d = 0; d < 3; ++d) {
        const std::string a1 = prefix + ".activations." + std::to_string(2 * d);
        const std::string a2 = prefix + ".activations." + std::to_string(2 * d + 1);
        const std::string c1 = prefix + ".convs1." + std::to_string(d);
        const std::string c2 = prefix + ".convs2." + std::to_string(d);
        const void* w1 = vae.dev_ptr(c1 + ".weight");
        const void* b1 = vae.dev_ptr(c1 + ".bias");
        const void* w2 = vae.dev_ptr(c2 + ".weight");
        const void* b2 = vae.dev_ptr(c2 + ".bias");
        if (!w1 || !b1 || !w2 || !b2)
            throw std::runtime_error("missing AMPBlock conv for " + prefix);
        const int64_t dil = kDilations[d];
        const int64_t pad1 = (k * dil - dil) / 2;
        const int64_t pad2 = (k - 1) / 2;

        activation1d(dc.compute_stream, vae, a1, x.ptr, scratch_a.ptr, B, C, L);
        conv1d(scratch_b, dc, scratch_a.ptr, xs, w1, {C, C, k}, b1, L,
               {1}, {pad1}, {dil}, false, {0});
        activation1d(dc.compute_stream, vae, a2, scratch_b.ptr, scratch_c.ptr, B, C, L);
        conv1d(scratch_a, dc, scratch_c.ptr, xs, w2, {C, C, k}, b2, L,
               {1}, {pad2}, {1}, false, {0});
        h3m2::add_op(dc, x.ptr, scratch_a.ptr, x.ptr, ACL_FLOAT, xs);
    }
}

} // namespace

AudioVae::~AudioVae() { unload(); }

void AudioVae::unload() {
    auto alive = env_alive_.lock();
    if (alive && alive->load(std::memory_order_acquire) &&
        env_ && env_->is_initialized() && die_ >= 0 && die_ < env_->num_dies()) {
        h3m2::clear_m2_op_cache(env_->die(die_));
    }
    release_device();
    loader_.close();
    env_ = nullptr;
    env_alive_.reset();
}

void AudioVae::release_device() {
    for (auto& kv : dev_) {
        if (kv.second) aclrtFree(kv.second);
    }
    dev_.clear();
    die_ = -1;
}

void* AudioVae::dev_ptr(const std::string& name) const {
    auto it = dev_.find(name);
    return (it == dev_.end()) ? nullptr : it->second;
}

bool AudioVae::load(AclEnv& env, int die, const std::string& h3bin_path) {
    unload();
    if (!loader_.open(h3bin_path, /*verify_payloads=*/false)) {
        last_err_ = "AudioVae::load open failed: " + loader_.last_error();
        return false;
    }
    auto& dc = env.die(die);
    dc.set_current();
    for (const auto& tv : loader_.tensors()) {
        void* p = nullptr;
        aclError e = aclrtMalloc(&p, tv.data_bytes, ACL_MEM_MALLOC_HUGE_FIRST);
        if (e != ACL_SUCCESS || !p) {
            last_err_ = "aclrtMalloc failed for " + tv.name;
            release_device();
            return false;
        }
        aclError e2 = aclrtMemcpy(p, tv.data_bytes, tv.data, tv.data_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        if (e2 != ACL_SUCCESS) {
            last_err_ = "H2D failed for " + tv.name;
            aclrtFree(p);
            release_device();
            return false;
        }
        dev_.emplace(tv.name, p);
    }
    die_ = die;
    env_ = &env;
    env_alive_ = env.alive_token();
    return true;
}

bool AudioVae::decode(AclEnv& env, int die, const float* z_host, int64_t B, int64_t T,
                      AudioVaeOutput& out, double* elapsed_s) {
    auto t0 = std::chrono::steady_clock::now();
    out.ok = false;
    if (die_ != die || dev_.empty()) {
        last_err_ = "AudioVae not loaded on this die";
        return false;
    }
    if (B <= 0 || T <= 0 || !z_host) {
        last_err_ = "AudioVae::decode invalid shape";
        return false;
    }
    try {
        auto& dc = env.die(die);
        dc.set_current();
        aclrtStream stream = dc.compute_stream;

        const int64_t BS = B * 2;
        const int64_t L0 = T;

        const H3TensorView* mv = loader_.find("latents_mean");
        const H3TensorView* sv = loader_.find("latents_std");
        if (!mv || !sv) { last_err_ = "latents_mean/std missing"; return false; }
        const float* mean_p = static_cast<const float*>(mv->data);
        const float* std_p  = static_cast<const float*>(sv->data);

        // Permute z_host [B, 32, 2, T] -> [B*2, 32, T] and denormalize z * std + mean on host.
        h3m2::DevBuf zperm = h3m2::alloc_dev(die, static_cast<size_t>(BS * 32 * L0) * sizeof(float));
        {
            std::vector<float> host(static_cast<size_t>(BS * 32 * L0));
            for (int64_t b = 0; b < B; ++b)
                for (int64_t s = 0; s < 2; ++s)
                    for (int64_t c = 0; c < 32; ++c) {
                        const float sc = std_p[c];
                        const float mc = mean_p[c];
                        for (int64_t t = 0; t < L0; ++t) {
                            size_t src = ((static_cast<size_t>(b) * 32 + c) * 2 + s) * L0 + t;
                            size_t dst = ((static_cast<size_t>(b) * 2 + s) * 32 + c) * L0 + t;
                            host[dst] = z_host[src] * sc + mc;
                        }
                    }
            h3m2::h2d(die, zperm.ptr, host.data(), host.size() * sizeof(float));
        }

        const void* w_in = dev_ptr("dec_in_proj.weight");
        const void* b_in = dev_ptr("dec_in_proj.bias");
        if (!w_in || !b_in) { last_err_ = "dec_in_proj missing"; return false; }
        h3m2::DevBuf x = h3m2::alloc_dev(die, static_cast<size_t>(BS * 2048 * L0) * sizeof(float));
        conv1d(x, dc, zperm.ptr, {BS, 32, L0}, w_in, {2048, 32, 1}, b_in, L0,
               {1}, {0}, {1}, false, {0});

        const void* w_pre = dev_ptr("decoder.conv_pre.weight");
        const void* b_pre = dev_ptr("decoder.conv_pre.bias");
        if (!w_pre || !b_pre) { last_err_ = "decoder.conv_pre missing"; return false; }
        // Peak stage tensor is 256 * 25 * L0 = 6400 * L0 per stereo channel (constant for stages 1..6).
        const size_t peak_stage_bytes = static_cast<size_t>(BS) * 6400ULL * static_cast<size_t>(L0) * sizeof(float);
        h3m2::DevBuf cur = h3m2::alloc_dev(die, peak_stage_bytes);
        conv1d(cur, dc, x.ptr, {BS, 2048, L0}, w_pre, {1024, 2048, 7}, b_pre, L0,
               {1}, {3}, {1}, false, {0});
        x.reset();
        zperm.reset();
        h3m2::DevBuf sc_a = h3m2::alloc_dev(die, peak_stage_bytes);
        h3m2::DevBuf sc_b = h3m2::alloc_dev(die, peak_stage_bytes);
        h3m2::DevBuf sc_c = h3m2::alloc_dev(die, peak_stage_bytes);
        h3m2::DevBuf up   = h3m2::alloc_dev(die, peak_stage_bytes);
        h3m2::DevBuf acc  = h3m2::alloc_dev(die, peak_stage_bytes);
        h3m2::DevBuf blk  = h3m2::alloc_dev(die, peak_stage_bytes);

        static const int64_t kRates[7]   = {5, 5, 2, 2, 2, 2, 2};
        static const int64_t kKernels[7] = {9, 9, 4, 4, 4, 4, 4};
        static const int64_t kResK[3]    = {3, 7, 11};
        int64_t cur_L = L0;
        for (int stage = 0; stage < 7; ++stage) {
            const int64_t u = kRates[stage];
            const int64_t k = kKernels[stage];
            const int64_t in_C  = 1024 >> stage;
            const int64_t out_C = 1024 >> (stage + 1);
            const int64_t pad = (k - u) / 2;
            const int64_t next_L = cur_L * u;
            const size_t stage_bytes = static_cast<size_t>(BS * out_C * next_L) * sizeof(float);

            const std::string uw = "decoder.ups." + std::to_string(stage) + ".0.weight";
            const std::string ub = "decoder.ups." + std::to_string(stage) + ".0.bias";
            const void* wu = dev_ptr(uw);
            const void* bu = dev_ptr(ub);
            if (!wu || !bu) { last_err_ = "missing " + uw; return false; }

            conv1d(up, dc, cur.ptr, {BS, in_C, cur_L}, wu, {in_C, out_C, k}, bu, next_L,
                   {u}, {pad}, {1}, /*transposed=*/true, {0});

            // 3 AMPBlock1 resblocks (kernels 3, 7, 11), averaged: xs = (b0 + b1 + b2) / 3.
            for (int j = 0; j < 3; ++j) {
                const std::string prefix = "decoder.resblocks." + std::to_string(stage * 3 + j);
                h3m2::copy_d2d_async(stream, blk.ptr, up.ptr, stage_bytes);
                amp_block(dc, *this, prefix, kResK[j], blk, BS, out_C, next_L, sc_a, sc_b, sc_c);
                if (j == 0) {
                    h3m2::copy_d2d_async(stream, acc.ptr, blk.ptr, stage_bytes);
                } else {
                    h3m2::add_op(dc, acc.ptr, blk.ptr, acc.ptr, ACL_FLOAT, {BS, out_C, next_L});
                }
            }
            h3m2::muls_op(dc, acc.ptr, 1.0f / 3.0f, acc.ptr, ACL_FLOAT, {BS, out_C, next_L});
            std::swap(cur, acc);
            cur_L = next_L;
        }

        // activation_post at final channel width (8), then conv_post(8->1, k=7, p=3).
        h3m2::DevBuf post = h3m2::alloc_dev(die, static_cast<size_t>(BS * 8 * cur_L) * sizeof(float));
        activation1d(stream, *this, "decoder.activation_post", cur.ptr, post.ptr, BS, 8, cur_L);

        const void* w_post = dev_ptr("decoder.conv_post.weight");
        if (!w_post) { last_err_ = "decoder.conv_post.weight missing"; return false; }
        h3m2::DevBuf wave = h3m2::alloc_dev(die, static_cast<size_t>(BS * cur_L) * sizeof(float));
        conv1d(wave, dc, post.ptr, {BS, 8, cur_L}, w_post, {1, 8, 7}, nullptr, cur_L,
               {1}, {3}, {1}, false, {0});
        dc.sync_compute();

        out.samples.assign(static_cast<size_t>(BS * cur_L), 0.0f);
        h3m2::d2h(die, out.samples.data(), wave.ptr, out.samples.size() * sizeof(float));
        for (float& v : out.samples) {
            if (v < -1.0f) v = -1.0f;
            else if (v > 1.0f) v = 1.0f;
        }
        out.batch = B;
        out.length = cur_L;
        out.ok = true;
        if (elapsed_s) *elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return true;
    } catch (const std::exception& ex) {
        last_err_ = std::string("AudioVae::decode exception: ") + ex.what();
        return false;
    }
}

bool AudioVae::write_wav_stereo_32k(const std::string& path, const float* samples_lr,
                                    int64_t num_frames) {
    if (!samples_lr || num_frames <= 0) return false;
    constexpr int64_t kMaxWavFrames = (static_cast<int64_t>(0xFFFFFFFFu) - 36LL) / 4LL;
    if (num_frames > kMaxWavFrames) return false;

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    auto wr_u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    auto wr_u16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
    auto wr_tag = [&](const char* s) { f.write(s, 4); };
    const uint32_t data_bytes = static_cast<uint32_t>(num_frames * 4LL);
    wr_tag("RIFF"); wr_u32(36u + data_bytes); wr_tag("WAVE");
    wr_tag("fmt "); wr_u32(16u); wr_u16(1u); wr_u16(2u);
    wr_u32(32000u); wr_u32(32000u * 4u); wr_u16(4u); wr_u16(16u);
    wr_tag("data"); wr_u32(data_bytes);

    constexpr int64_t kChunkFrames = 65536;
    std::vector<int16_t> pcm(static_cast<size_t>(std::min(num_frames, kChunkFrames) * 2));
    const float* ch0 = samples_lr;
    const float* ch1 = samples_lr + static_cast<size_t>(num_frames);
    for (int64_t off = 0; off < num_frames; off += kChunkFrames) {
        const int64_t n = std::min(kChunkFrames, num_frames - off);
        for (int64_t i = 0; i < n; ++i) {
            auto quant = [](float v) -> int16_t {
                if (!std::isfinite(v)) v = 0.0f;
                v = std::max(-1.0f, std::min(1.0f, v));
                int32_t s = static_cast<int32_t>(std::lround(v * 32767.0f));
                if (s < -32768) s = -32768;
                if (s > 32767) s = 32767;
                return static_cast<int16_t>(s);
            };
            pcm[static_cast<size_t>(2 * i)]     = quant(ch0[off + i]);
            pcm[static_cast<size_t>(2 * i + 1)] = quant(ch1[off + i]);
        }
        f.write(reinterpret_cast<const char*>(pcm.data()),
                static_cast<std::streamsize>(n * 4));
        if (!f) return false;
    }
    f.flush();
    return static_cast<bool>(f);
}

} // namespace h3
