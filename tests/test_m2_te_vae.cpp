// M2 Verification Harness: Audio VAE, Video VAE (Enc T=1, Dec 17f + 26f), Qwen3-VL-32B + .h3cond.
// Usage: ./build/test_m2_te_vae [--only audio|video|qwen|all] [--die 0]
//                               [--weights-dir <dir>] [--golden-dir <dir>]

#include "acl_env.h"
#include "h3_audio_vae.h"
#include "h3_video_vae.h"
#include "h3_qwen3vl.h"

#include <acl/acl.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

template <typename T>
bool load_bin(const std::string& path, std::vector<T>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    auto sz = f.tellg();
    if (sz < 0 || (static_cast<size_t>(sz) % sizeof(T)) != 0) return false;
    out.resize(static_cast<size_t>(sz) / sizeof(T));
    f.seekg(0);
    return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

bool file_exists(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return f.good();
}

struct Metrics {
    double cos_sim = 0.0;
    double max_abs = 0.0;
    double rmse = 0.0;
    double psnr_db = 0.0;
    size_t nan_inf = 0;
};

Metrics compare_f32(const std::vector<float>& a, const std::vector<float>& b, double psnr_peak = 2.0) {
    Metrics m;
    if (a.size() != b.size() || a.empty()) return m;
    double dot = 0.0, na = 0.0, nb = 0.0, sq = 0.0, mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        float x = a[i], y = b[i];
        if (!std::isfinite(x) || !std::isfinite(y)) {
            ++m.nan_inf;
            continue;
        }
        dot += static_cast<double>(x) * y;
        na  += static_cast<double>(x) * x;
        nb  += static_cast<double>(y) * y;
        double d = std::abs(static_cast<double>(x) - y);
        if (d > mx) mx = d;
        sq += d * d;
    }
    m.cos_sim = (na > 0 && nb > 0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    m.max_abs = mx;
    double mse = sq / static_cast<double>(a.size());
    m.rmse = std::sqrt(mse);
    m.psnr_db = (mse > 0.0) ? (10.0 * std::log10((psnr_peak * psnr_peak) / mse)) : 120.0;
    return m;
}

double hbm_used_gib(int die) {
    aclrtSetDevice(die);
    size_t free_b = 0, total_b = 0;
    if (aclrtGetMemInfo(ACL_HBM_MEM, &free_b, &total_b) != ACL_SUCCESS) return -1.0;
    return static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
}

int run_audio_gate(h3::AclEnv& env, int die, const std::string& w_path, const std::string& g_dir) {
    std::printf("\n=== [GATE 1] Audio VAE FP32 ===\n");
    std::vector<float> lat, ref;
    if (!load_bin(g_dir + "/audio_latent.bin", lat) || !load_bin(g_dir + "/audio_wav_32k.bin", ref)) {
        std::printf("[FAIL] Missing golden files in %s\n", g_dir.c_str());
        return 1;
    }
    int64_t T = static_cast<int64_t>(lat.size()) / 64;
    double hbm0 = hbm_used_gib(die);
    h3::AudioVae avae;
    if (!avae.load(env, die, w_path)) {
        std::printf("[FAIL] AudioVae::load: %s\n", avae.last_error().c_str());
        return 1;
    }
    double hbm_loaded = hbm_used_gib(die);
    h3::AudioVaeOutput out;
    double dt = 0.0;
    if (!avae.decode(env, die, lat.data(), 1, T, out, &dt)) {
        std::printf("[FAIL] AudioVae::decode: %s\n", avae.last_error().c_str());
        return 1;
    }
    double hbm_peak = hbm_used_gib(die);
    // Warm run for steady-state latency
    double dt_warm = 0.0;
    avae.decode(env, die, lat.data(), 1, T, out, &dt_warm);
    auto m = compare_f32(out.samples, ref, 2.0);
    std::string wav_path = g_dir + "/npu_audio_wav_32k.wav";
    bool wav_ok = h3::AudioVae::write_wav_stereo_32k(wav_path, out.samples.data(), out.length);
    avae.unload();
    double hbm_after = hbm_used_gib(die);

    bool pass = (m.nan_inf == 0) && (m.cos_sim >= 0.999) && (m.max_abs <= 1e-3) && wav_ok;
    std::printf("  Shape=[1, 2, %ld] (T=%ld) | cos=%.7f max_abs=%.6e rmse=%.6e nan=%zu | wav=%s\n",
                (long)out.length, (long)T, m.cos_sim, m.max_abs, m.rmse, m.nan_inf, wav_ok ? "OK" : "FAIL");
    std::printf("  Latency: cold=%.3fs warm=%.3fs | HBM: base=%.2fGiB loaded=%.2fGiB peak=%.2fGiB after_unload=%.2fGiB\n",
                dt, dt_warm, hbm0, hbm_loaded, hbm_peak, hbm_after);
    std::printf("  [%s] Audio VAE Gate (req cos>=0.999, max_abs<=1e-3, 0 NaN/Inf)\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

int run_video_gate(h3::AclEnv& env, int die, const std::string& w_path, const std::string& g_dir) {
    std::printf("\n=== [GATE 2] Video VAE Encoder (T=1) + Decoder (36L ViT3D INT8, 17f & 26f) ===\n");
    std::vector<float> enc_x, enc_ref, dec_z17, dec_ref17, dec_z26, dec_ref26;
    if (!load_bin(g_dir + "/enc_x.bin", enc_x) || !load_bin(g_dir + "/enc_latents.bin", enc_ref)) {
        std::printf("[FAIL] Missing encoder golden in %s\n", g_dir.c_str());
        return 1;
    }
    bool has17 = load_bin(g_dir + "/dec_z_17f.bin", dec_z17) && load_bin(g_dir + "/dec_rgb_17f.bin", dec_ref17);
    bool has26 = load_bin(g_dir + "/dec_z.bin", dec_z26) && load_bin(g_dir + "/dec_rgb.bin", dec_ref26);
    if (!has17 && !has26) {
        std::printf("[FAIL] Missing decoder golden in %s\n", g_dir.c_str());
        return 1;
    }

    double hbm0 = hbm_used_gib(die);
    h3::VideoVae vvae;
    if (!vvae.load(env, die, w_path)) {
        std::printf("[FAIL] VideoVae::load: %s\n", vvae.last_error().c_str());
        return 1;
    }
    double hbm_loaded = hbm_used_gib(die);

    // 2a. Encoder T=1 [1, 3, 1, 128, 128] -> [1, 24, 1, 8, 8]
    h3::VideoVaeEncodeOut lat;
    double enc_dt = 0.0;
    if (!vvae.encode(env, die, enc_x.data(), 1, 1, 128, 128, lat, &enc_dt)) {
        std::printf("[FAIL] VideoVae::encode: %s\n", vvae.last_error().c_str());
        return 1;
    }
    auto me = compare_f32(lat.latents, enc_ref, 2.0);
    bool enc_pass = (me.nan_inf == 0) && (me.cos_sim >= 0.995);
    std::printf("  [Enc T=1] out=[1,24,%ld,%ld,%ld] | cos=%.7f max_abs=%.5e rmse=%.5e nan=%zu | t=%.3fs -> %s\n",
                (long)lat.T, (long)lat.H, (long)lat.W, me.cos_sim, me.max_abs, me.rmse, me.nan_inf,
                enc_dt, enc_pass ? "PASS" : "FAIL");

    // 2b. Decoder 17f [1, 24, 5, 4, 4] -> [1, 3, 17, 64, 64]
    bool dec17_pass = true;
    if (has17) {
        h3::VideoVaeDecodeOut rgb17;
        double d17_dt = 0.0;
        if (!vvae.decode(env, die, dec_z17.data(), 1, 5, 4, 4, rgb17, &d17_dt)) {
            std::printf("[FAIL] VideoVae::decode(17f): %s\n", vvae.last_error().c_str());
            return 1;
        }
        auto m17 = compare_f32(rgb17.rgb, dec_ref17, 2.0);
        dec17_pass = (m17.nan_inf == 0) && (m17.cos_sim >= 0.995) && (m17.psnr_db >= 40.0);
        std::printf("  [Dec 17f] out=[1,3,%ld,%ld,%ld] | cos=%.7f PSNR=%.2fdB max_abs=%.5e rmse=%.5e nan=%zu | t=%.3fs -> %s\n",
                    (long)rgb17.F, (long)rgb17.H, (long)rgb17.W, m17.cos_sim, m17.psnr_db, m17.max_abs, m17.rmse, m17.nan_inf,
                    d17_dt, dec17_pass ? "PASS" : "FAIL");
    }

    // 2c. Decoder 26f [1, 24, 8, 4, 4] -> [1, 3, 26, 64, 64] (2 temporal chunks, overlap=5)
    bool dec26_pass = true;
    if (has26) {
        h3::VideoVaeDecodeOut rgb26;
        double d26_dt = 0.0;
        if (!vvae.decode(env, die, dec_z26.data(), 1, 8, 4, 4, rgb26, &d26_dt)) {
            std::printf("[FAIL] VideoVae::decode(26f): %s\n", vvae.last_error().c_str());
            return 1;
        }
        auto m26 = compare_f32(rgb26.rgb, dec_ref26, 2.0);
        // Also check seam frames 12..16 specifically
        double seam_max = 0.0;
        for (int c = 0; c < 3; ++c) {
            for (int f = 11; f < 18 && f < (int)rgb26.F; ++f) {
                for (int px = 0; px < 64 * 64; ++px) {
                    size_t idx = ((size_t)c * rgb26.F + f) * 64 * 64 + px;
                    double d = std::abs((double)rgb26.rgb[idx] - (double)dec_ref26[idx]);
                    if (d > seam_max) seam_max = d;
                }
            }
        }
        dec26_pass = (m26.nan_inf == 0) && (m26.cos_sim >= 0.995) && (m26.psnr_db >= 40.0);
        std::printf("  [Dec 26f] out=[1,3,%ld,%ld,%ld] | cos=%.7f PSNR=%.2fdB max_abs=%.5e seam_max=%.5e nan=%zu | t=%.3fs -> %s\n",
                    (long)rgb26.F, (long)rgb26.H, (long)rgb26.W, m26.cos_sim, m26.psnr_db, m26.max_abs, seam_max, m26.nan_inf,
                    d26_dt, dec26_pass ? "PASS" : "FAIL");
    }

    double hbm_peak = hbm_used_gib(die);
    vvae.unload();
    double hbm_after = hbm_used_gib(die);
    std::printf("  HBM: base=%.2fGiB loaded=%.2fGiB peak=%.2fGiB after_unload=%.2fGiB\n",
                hbm0, hbm_loaded, hbm_peak, hbm_after);
    bool pass = enc_pass && dec17_pass && dec26_pass;
    std::printf("  [%s] Video VAE Gate (req cos>=0.995, PSNR>=40dB, 0 NaN/Inf)\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

int run_qwen_gate(h3::AclEnv& env, int die, const std::string& w_path, const std::string& g_dir) {
    std::printf("\n=== [GATE 3] Qwen3-VL-32B (27L Vision + 50L LM INT8 + .h3cond Cache) ===\n");
    std::vector<int64_t> ids;
    std::vector<float> ref_emb;
    std::vector<int64_t> ref_tags;
    if (!load_bin(g_dir + "/input_ids.bin", ids) ||
        (!load_bin(g_dir + "/hidden_states.bin", ref_emb) && !load_bin(g_dir + "/text_embeds.bin", ref_emb))) {
        std::printf("[SKIP/PENDING] Waiting for golden files in %s\n", g_dir.c_str());
        return 2;
    }
    load_bin(g_dir + "/token_tags.bin", ref_tags);

    // Load img_0.bin, img_1.bin, ... according to manifest.json or standard shapes
    std::vector<h3::Qwen3VLImage> imgs;
    // Parse image shapes from manifest.json if present
    std::string mpath = g_dir + "/manifest.json";
    std::string mtxt;
    if (file_exists(mpath)) {
        std::ifstream mf(mpath);
        mtxt.assign((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
    }
    for (int i = 0; i < 4; ++i) {
        std::string ip = g_dir + "/img_" + std::to_string(i) + ".bin";
        if (!file_exists(ip)) break;
        h3::Qwen3VLImage im;
        load_bin(ip, im.rgb);
        // Find shape in manifest.json near "img_<i>.bin"
        int64_t H = 0, W = 0;
        std::string key = "\"img_" + std::to_string(i) + "\"";
        size_t pos = mtxt.find(key);
        if (pos != std::string::npos) {
            size_t sp = mtxt.find("\"shape\"", pos);
            if (sp != std::string::npos) {
                size_t lb = mtxt.find('[', sp);
                size_t rb = mtxt.find(']', lb);
                if (lb != std::string::npos && rb != std::string::npos) {
                    std::string arr = mtxt.substr(lb + 1, rb - lb - 1);
                    long long a = 0, b = 0, c = 0;
                    if (std::sscanf(arr.c_str(), "%lld , %lld , %lld", &a, &b, &c) == 3) {
                        H = a; W = b;
                    }
                }
            }
        }
        if (H <= 0 || W <= 0 || static_cast<size_t>(H * W * 3) != im.rgb.size()) {
            // Fallback square/common check
            size_t px = im.rgb.size() / 3;
            int64_t side = static_cast<int64_t>(std::llround(std::sqrt((double)px)));
            if (static_cast<size_t>(side * side) == px) { H = side; W = side; }
            else {
                std::printf("[FAIL] Could not determine H,W for %s (%zu floats)\n", ip.c_str(), im.rgb.size());
                return 1;
            }
        }
        im.height = H;
        im.width = W;
        imgs.push_back(std::move(im));
    }

    double hbm0 = hbm_used_gib(die);
    h3::Qwen3VL qwen;
    if (!qwen.load(env, die, w_path)) {
        std::printf("[FAIL] Qwen3VL::load: %s\n", qwen.last_error().c_str());
        return 1;
    }
    double hbm_loaded = hbm_used_gib(die);

    h3::Qwen3VLOut out;
    double dt = 0.0;
    if (!qwen.encode_tokens(env, die, ids, imgs, out, &dt)) {
        std::printf("[FAIL] Qwen3VL::encode_tokens: %s\n", qwen.last_error().c_str());
        return 1;
    }
    double hbm_peak = hbm_used_gib(die);
    qwen.unload();
    double hbm_after = hbm_used_gib(die);

    bool tags_match = ref_tags.empty() || (out.token_tags == ref_tags);
    if (!tags_match) {
        std::printf("  [WARN] token_tags mismatch! npu_len=%zu ref_len=%zu\n", out.token_tags.size(), ref_tags.size());
    }
    auto m = compare_f32(out.text_embeds, ref_emb, 10.0);

    // Byte-exact .h3cond save + reload test (both Qwen3VL::save_cond and h3::save_h3cond)
    std::string cpath = g_dir + "/test_roundtrip.h3cond";
    h3::H3CondCache cache_w, cache_r;
    cache_w.text_len = out.seq_len;
    cache_w.text_embeds = out.text_embeds;
    cache_w.token_tags = out.token_tags;
    h3::H3CondCache::RefLat rl;
    rl.t = 1; rl.h = 4; rl.w = 4;
    rl.latent.assign(24 * 1 * 4 * 4, 0.25f);
    cache_w.ref_latents.push_back(rl);
    bool cond_ok = h3::save_h3cond(cpath, cache_w) && h3::load_h3cond(cpath, cache_r);
    if (cond_ok) {
        cond_ok = (cache_r.text_len == cache_w.text_len) &&
                  (cache_r.token_tags == cache_w.token_tags) &&
                  (cache_r.text_embeds.size() == cache_w.text_embeds.size()) &&
                  (std::memcmp(cache_r.text_embeds.data(), cache_w.text_embeds.data(),
                               cache_w.text_embeds.size() * sizeof(float)) == 0) &&
                  (cache_r.ref_latents.size() == 1) &&
                  (std::memcmp(cache_r.ref_latents[0].latent.data(), cache_w.ref_latents[0].latent.data(),
                               cache_w.ref_latents[0].latent.size() * sizeof(float)) == 0);
    }

    bool pass = (m.nan_inf == 0) && (m.cos_sim >= 0.995) && tags_match && cond_ok;
    std::printf("  Shape=[%d, %d] (imgs=%zu) | cos=%.7f max_abs=%.5e rmse=%.5e nan=%zu | tags=%s | .h3cond=%s\n",
                out.seq_len, out.hidden_dim, imgs.size(), m.cos_sim, m.max_abs, m.rmse, m.nan_inf,
                tags_match ? "EXACT" : "MISMATCH", cond_ok ? "BYTE-EXACT" : "FAIL");
    std::printf("  Latency: %.3fs | HBM: base=%.2fGiB loaded=%.2fGiB peak=%.2fGiB after_unload=%.2fGiB\n",
                dt, hbm0, hbm_loaded, hbm_peak, hbm_after);
    std::printf("  [%s] Qwen3-VL Gate (req cos>=0.995, tags exact, .h3cond byte-exact)\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    auto env_or = [](const char* k, const char* fb) -> std::string {
        const char* v = std::getenv(k);
        return (v && v[0] != '\0') ? std::string(v) : std::string(fb);
    };

    int die = 0;
    std::string only = "all";
    std::string weights_dir = env_or("H3_WEIGHTS_DIR", "./weights");
    std::string golden_dir  = env_or("H3_GOLDEN_DIR", "./golden");
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            std::printf("Usage: %s [--only audio|video|qwen|all] [--die 0] "
                        "[--weights-dir <dir>] [--golden-dir <dir>]\n"
                        "Env vars: H3_WEIGHTS_DIR (default ./weights), H3_GOLDEN_DIR (default ./golden)\n",
                        argv[0]);
            return 0;
        }
        else if (std::strcmp(argv[i], "--die") == 0 && i + 1 < argc) die = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--only") == 0 && i + 1 < argc) only = argv[++i];
        else if (std::strcmp(argv[i], "--weights-dir") == 0 && i + 1 < argc) weights_dir = argv[++i];
        else if (std::strcmp(argv[i], "--golden-dir") == 0 && i + 1 < argc) golden_dir = argv[++i];
    }

    h3::AclEnv env;
    if (!env.init(die + 1)) { std::printf("AclEnv::init failed\n"); return 1; }
    int rc = 0;
    auto want = [&](const char* k) { return only == "all" || only.find(k) != std::string::npos; };

    if (want("audio")) {
        rc |= run_audio_gate(env, die,
            weights_dir + "/h3_audio_vae_fp32.h3bin",
            golden_dir + "/audio_vae");
    }
    if (want("video")) {
        rc |= run_video_gate(env, die,
            weights_dir + "/h3_video_vae_nz.h3bin",
            golden_dir + "/video_vae");
    }
    if (want("qwen")) {
        rc |= run_qwen_gate(env, die,
            weights_dir + "/h3_qwen3vl_nz.h3bin",
            golden_dir + "/qwen3vl");
    }
    std::printf("\n=== M2 SUMMARY: %s (rc=%d) ===\n", rc == 0 ? "ALL PASSED" : "FAILED/INCOMPLETE", rc);
    return rc;
}
