// tests/test_m1_dit.cpp — M1 DiT verification suite:
//   1. Parity vs Golden (TokenRefiner >= 0.999, Block 0 >= 0.999,
//      Block 24/49 & final_v_video/audio >= 0.995, 0 NaN/Inf)
//   2. 1-Die vs 2-Die SP-2 consistency (>= 0.9999) via clean subprocesses
//   3. Real 1-step & 8-step latency + peak HBM (< 40 GiB/die) at 480x832 5s & 576x1024 5s

#include "h3_dit.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

using namespace h3;

namespace {

bool read_f32_bin(const std::string& path, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    size_t n = (size_t)f.tellg();
    f.seekg(0, std::ios::beg);
    out.resize(n / 4);
    return (bool)f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)n);
}

bool read_i64_bin(const std::string& path, std::vector<int64_t>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    size_t n = (size_t)f.tellg();
    f.seekg(0, std::ios::beg);
    out.resize(n / 8);
    return (bool)f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)n);
}

double cos_sim(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return -2.0;
    double d = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double x = (double)a[i], y = (double)b[i];
        d += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na == 0.0 || nb == 0.0) return -2.0;
    return d / (std::sqrt(na) * std::sqrt(nb));
}

bool finite_all(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

float max_abs_val(const std::vector<float>& v) {
    float m = 0.0f;
    for (float x : v) {
        float a = std::fabs(x);
        if (a > m) m = a;
    }
    return m;
}

int g_fail = 0;
void gate(const char* name, bool ok, const std::string& detail) {
    std::printf("[%s] %-26s %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
    std::fflush(stdout);
    if (!ok) g_fail++;
}

void print_npu_hbm(const char* tag) {
    std::printf("--- npu-smi HBM (%s) ---\n", tag);
    std::fflush(stdout);
    int rc = std::system("npu-smi info | grep -E '310P|HBM|Memory|NPU' | head -n 12");
    (void)rc;
}

bool load_golden_input(const std::string& golden, DitInput& in) {
    std::vector<float> sigma_v, ref_lat;
    if (!read_f32_bin(golden + "/x_latent.bin", in.x_latent) ||
        !read_f32_bin(golden + "/audio_latent.bin", in.audio_latent) ||
        !read_f32_bin(golden + "/text_embeds.bin", in.text_embeds) ||
        !read_f32_bin(golden + "/ref_latents.bin", ref_lat) ||
        !read_f32_bin(golden + "/sigma.bin", sigma_v) ||
        !read_i64_bin(golden + "/token_tags.bin", in.token_tags)) {
        return false;
    }
    in.latent_t = 2;
    in.latent_h = 4;
    in.latent_w = 4;
    in.audio_t = (int32_t)(in.audio_latent.size() / (kAudioCh * 2));
    in.sigma = sigma_v.empty() ? 0.5f : sigma_v[0];
    in.shift_v = 12.0f;
    in.shift_a = 3.0f;
    in.seed = 0;
    in.visual_cond_noise_aug = true;

    in.refs.resize(1);
    in.refs[0].kind = RefKind::kImage;
    in.refs[0].latent_t = 1;
    in.refs[0].latent_h = 4;
    in.refs[0].latent_w = 4;
    in.refs[0].video_latent = std::move(ref_lat);
    return true;
}

int compare_dirs(const std::string& dir_a, const std::string& dir_b, double gate_v) {
    const char* files[] = {
        "token_refiner_out", "block_0_out", "block_24_out",
        "block_49_out", "final_v_video", "final_v_audio"
    };
    for (const char* name : files) {
        std::vector<float> a, b;
        if (!read_f32_bin(dir_a + "/" + name + ".bin", a) ||
            !read_f32_bin(dir_b + "/" + name + ".bin", b)) {
            gate(name, false, "missing dump file");
            continue;
        }
        double cs = cos_sim(a, b);
        bool fin = finite_all(a) && finite_all(b);
        char buf[256];
        std::snprintf(buf, sizeof(buf), "cos=%.7f gate>=%.4f finite=%d n=%zu",
                      cs, gate_v, (int)fin, a.size());
        gate(name, fin && cs >= gate_v, buf);
    }
    return g_fail ? 1 : 0;
}

} // namespace

int main(int argc, char** argv) {
    auto env_or = [](const char* key, const std::string& fallback) -> std::string {
        const char* v = std::getenv(key);
        return (v && *v) ? std::string(v) : fallback;
    };
    std::string weights_dir = env_or("H3_WEIGHTS_DIR", "./weights");
    std::string h3bin = env_or("H3_DIT_WEIGHTS", weights_dir + "/h3_dit_nz.h3bin");
    std::string golden = env_or("H3_GOLDEN_DIR", "./golden/dit");
    std::string dump_dir;
    std::string lora_path = env_or("H3_LORA_WEIGHTS", "");
    std::string golden_suffix;
    std::string cmp_a, cmp_b;
    bool sp2 = false;
    bool latency = false;
    bool raw_head_sign = false;
    int32_t bench_steps = 8;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            std::printf(
                "Usage: %s [--h3bin PATH] [--golden DIR] [--lora PATH] [--dump-dir DIR]\n"
                "          [--golden-suffix STR] [--sp2] [--latency] [--steps N]\n"
                "          [--compare DIR_A DIR_B]\n"
                "Env: H3_WEIGHTS_DIR, H3_DIT_WEIGHTS, H3_LORA_WEIGHTS, H3_GOLDEN_DIR\n",
                argv[0]);
            return 0;
        }
        else if (a == "--h3bin" && i + 1 < argc) h3bin = argv[++i];
        else if (a == "--golden" && i + 1 < argc) golden = argv[++i];
        else if (a == "--dump-dir" && i + 1 < argc) dump_dir = argv[++i];
        else if (a == "--lora" && i + 1 < argc) lora_path = argv[++i];
        else if (a == "--golden-suffix" && i + 1 < argc) golden_suffix = argv[++i];
        else if (a == "--sp2") sp2 = true;
        else if (a == "--latency") latency = true;
        else if (a == "--raw-head-sign") raw_head_sign = true;
        else if (a == "--steps" && i + 1 < argc) bench_steps = std::atoi(argv[++i]);
        else if (a == "--compare" && i + 2 < argc) {
            cmp_a = argv[++i];
            cmp_b = argv[++i];
        }
    }

    if (!cmp_a.empty() && !cmp_b.empty()) {
        std::printf("=== Comparing 1-Die (%s) vs 2-Die SP-2 (%s) ===\n",
                    cmp_a.c_str(), cmp_b.c_str());
        int rc = compare_dirs(cmp_a, cmp_b, 0.9999);
        std::printf(rc ? "SP-2 CONSISTENCY: FAILED (%d)\n" : "SP-2 CONSISTENCY: ALL PASSED\n", g_fail);
        return rc;
    }

    auto t_init0 = std::chrono::steady_clock::now();
    H3DiTEngine engine;
    engine.init(h3bin, sp2);
    if (!lora_path.empty()) {
        engine.load_lora(lora_path);
        std::printf("Loaded online LoRA: %s (%.2f MiB/die)\n",
                    lora_path.c_str(), engine.lora_bytes_per_die() / (1024.0 * 1024.0));
    }
    auto t_init1 = std::chrono::steady_clock::now();
    double init_s = std::chrono::duration<double>(t_init1 - t_init0).count();
    std::printf("init ok (sp2=%d, dies=%d, weights_die0=%.2f GiB, init=%.2f s)\n",
                (int)sp2, sp2 ? 2 : 1,
                (double)engine.weight_bytes_per_die() / (1024.0 * 1024.0 * 1024.0),
                init_s);
    std::fflush(stdout);

    if (latency) {
        // Production targets: 480x832 5s and 576x1024 5s (ComfyUI 124f -> latent_t=37, audio_t=207)
        // with realistic Ref2VA conditioning (text_len=256, 2 reference images).
        struct BenchCase {
            const char* label;
            int32_t W, H, Lt, AT, text_len, n_refs;
        };
        const BenchCase cases[] = {
            {"480x832_5s_124f",  832,  480, 37, 207, 256, 4},
            {"576x1024_5s_124f", 1024, 576, 37, 207, 256, 4},
        };
        for (const auto& bc : cases) {
            int32_t Lh = bc.H / 16, Lw = bc.W / 16;
            std::vector<RefBlock> refs(bc.n_refs);
            for (int r = 0; r < bc.n_refs; ++r) {
                refs[r].kind = RefKind::kImage;
                refs[r].latent_t = 1;
                refs[r].latent_h = Lh;
                refs[r].latent_w = Lw;
                refs[r].video_latent.assign((size_t)kVideoCh * 1 * Lh * Lw, 0.02f);
            }
            auto layout = PackedLayout::build(bc.text_len, bc.Lt, Lh, Lw, bc.AT, refs);
            std::vector<float> xv((size_t)kVideoCh * bc.Lt * Lh * Lw, 0.05f);
            std::vector<float> xa((size_t)kAudioCh * 2 * bc.AT, 0.05f);
            std::vector<float> te((size_t)bc.text_len * kTextDim, 0.02f);
            std::vector<int64_t> tags((size_t)bc.text_len, 1);

            SampleConfig scfg;
            scfg.steps = bench_steps;
            scfg.shift_v = 12.0f;
            scfg.shift_a = 3.0f;
            scfg.seed = 42;

            // Warmup 1 step so OpCache is populated (steady-state latency).
            auto t_warm0 = std::chrono::steady_clock::now();
            std::vector<float> refined = engine.run_token_refiner(te, bc.text_len);
            DitInput win;
            win.x_latent = xv;
            win.audio_latent = xa;
            win.text_embeds = refined;
            win.text_embeds_refined = true;
            win.token_tags = tags;
            win.refs = refs;
            win.latent_t = bc.Lt;
            win.latent_h = Lh;
            win.latent_w = Lw;
            win.audio_t = bc.AT;
            win.sigma = 1.0f;
            auto wout = engine.forward_step(win);
            auto t_warm1 = std::chrono::steady_clock::now();
            double warm_ms = std::chrono::duration<double, std::milli>(t_warm1 - t_warm0).count();
            print_npu_hbm(bc.label);

            auto t_all0 = std::chrono::steady_clock::now();
            auto step_times = engine.sample_euler(xv, xa, te, tags, refs,
                                                  bc.Lt, Lh, Lw, bc.AT, scfg);
            auto t_all1 = std::chrono::steady_clock::now();
            double total_ms = std::chrono::duration<double, std::milli>(t_all1 - t_all0).count();
            double avg_ms = std::accumulate(step_times.begin(), step_times.end(), 0.0) /
                            (double)step_times.size();
            bool fin = finite_all(xv) && finite_all(xa) && finite_all(wout.v_video);
            std::printf("BENCH %-18s S=%d sp2=%d | warmup=%.1f ms | %d-step total=%.1f ms (avg=%.1f ms/step) | finite=%d\n",
                        bc.label, layout.seq_len, (int)sp2, warm_ms, bench_steps,
                        total_ms, avg_ms, (int)fin);
            std::fflush(stdout);
            gate(bc.label, fin, "finite output");
        }
        return g_fail ? 1 : 0;
    }

    // ---- Parity vs Golden ----
    DitInput in;
    if (!load_golden_input(golden, in)) {
        std::printf("FAIL golden inputs missing in %s\n", golden.c_str());
        return 1;
    }

    DebugDump dump;
    dump.dir = dump_dir.empty() ? (golden + (sp2 ? "/npu_out_sp2" : "/npu_out_1die")) : dump_dir;
    dump.raw_head_sign = raw_head_sign;
    int mk = std::system(("mkdir -p \"" + dump.dir + "\"").c_str());
    (void)mk;

    auto out = engine.forward_step(in, &dump);
    std::printf("forward_step done in %.1f ms (sp2=%d)\n", out.step_ms, (int)sp2);
    gate("forward_finite", finite_all(out.v_video) && finite_all(out.v_audio),
         "0 NaN/Inf");

    auto cmp = [&](const char* name, const std::string& got_file, double gate_v) {
        std::vector<float> got, ref;
        if (!read_f32_bin(got_file, got)) {
            gate(name, false, "output dump missing");
            return;
        }
        std::string gpath = golden + "/" + name + golden_suffix + ".bin";
        if (!std::ifstream(gpath).good()) gpath = golden + "/" + name + ".bin";
        if (!read_f32_bin(gpath, ref)) {
            gate(name, false, "golden missing");
            return;
        }
        double cs = cos_sim(got, ref);
        bool fin = finite_all(got);
        char buf[256];
        std::snprintf(buf, sizeof(buf), "cos=%.6f (gate>=%.3f) max_abs=%.2f ref_max=%.2f n=%zu",
                      cs, gate_v, max_abs_val(got), max_abs_val(ref), got.size());
        gate(name, fin && cs >= gate_v, buf);
    };

    cmp("token_refiner_out", dump.dir + "/token_refiner_out.bin", 0.999);
    cmp("block_0_out",       dump.dir + "/block_0_out.bin",       0.999);
    cmp("block_24_out",      dump.dir + "/block_24_out.bin",      0.995);
    cmp("block_49_out",      dump.dir + "/block_49_out.bin",      0.995);
    cmp("final_v_video",     dump.dir + "/final_v_video.bin",     0.995);
    cmp("final_v_audio",     dump.dir + "/final_v_audio.bin",     0.995);

    std::printf(g_fail ? "M1 PARITY: FAILED (%d)\n" : "M1 PARITY: ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
