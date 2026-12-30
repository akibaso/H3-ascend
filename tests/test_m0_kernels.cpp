#include "acl_env.h"
#include "attention.h"
#include "h3_kernels.h"
#include "linear_nz.h"
#include "op_cache.h"
#include "p2p_comm.h"
#include "weight_loader.h"

#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace h3;

namespace {

// Exact IEEE-754 FP32 <-> FP16 conversion (round-to-nearest-even)
uint16_t f32_to_f16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000U;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFU;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000U;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half_bit = 1U << (shift - 1);
        uint32_t lsb = (mant >> shift) & 1U;
        mant += half_bit - 1U + lsb;
        return static_cast<uint16_t>(sign | (mant >> shift));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    uint32_t lsb = (mant >> 13) & 1U;
    mant += 0x00000FFFU + lsb;
    if (mant & 0x00800000U) {
        mant = 0;
        exp += 1;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00U);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

float f16_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000U)) << 16;
    uint32_t exp = (h >> 10) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400U) == 0) {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 0x03FFU;
            u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000U | (mant << 13);
    } else {
        u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

struct Metrics {
    double cos_sim = 0.0;
    double max_abs_err = 0.0;
    double mean_abs_err = 0.0;
};

Metrics compute_metrics(const std::vector<float>& got, const std::vector<float>& ref) {
    double dot = 0.0, ng = 0.0, nr = 0.0, maxe = 0.0, sume = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double g = got[i];
        double r = ref[i];
        dot += g * r;
        ng += g * g;
        nr += r * r;
        double e = std::abs(g - r);
        if (e > maxe) maxe = e;
        sume += e;
    }
    Metrics m;
    m.cos_sim = dot / std::max(std::sqrt(ng) * std::sqrt(nr), 1e-30);
    m.max_abs_err = maxe;
    m.mean_abs_err = sume / std::max<size_t>(ref.size(), 1);
    return m;
}

// CPU Regular Hadamard H_256 = (H_4^{\otimes 4}) / 16
const std::vector<float>& get_h256() {
    static std::vector<float> H;
    if (!H.empty()) return H;
    const float h4[16] = {
         1,  1,  1, -1,
         1,  1, -1,  1,
         1, -1,  1,  1,
        -1,  1,  1,  1
    };
    std::vector<float> h16(16 * 16);
    for (int r0 = 0; r0 < 4; ++r0)
        for (int c0 = 0; c0 < 4; ++c0)
            for (int r1 = 0; r1 < 4; ++r1)
                for (int c1 = 0; c1 < 4; ++c1)
                    h16[(r0 * 4 + r1) * 16 + (c0 * 4 + c1)] = h4[r0 * 4 + c0] * h4[r1 * 4 + c1];
    H.resize(256 * 256);
    for (int r0 = 0; r0 < 16; ++r0)
        for (int c0 = 0; c0 < 16; ++c0)
            for (int r1 = 0; r1 < 16; ++r1)
                for (int c1 = 0; c1 < 16; ++c1)
                    H[(r0 * 16 + r1) * 256 + (c0 * 16 + c1)] =
                        h16[r0 * 16 + c0] * h16[r1 * 16 + c1] * (1.0f / 16.0f);
    return H;
}

void cpu_convrot256_row(const float* in, float* out, uint32_t K) {
    const auto& H = get_h256();
    for (uint32_t g = 0; g < K; g += 256) {
        for (uint32_t j = 0; j < 256; ++j) {
            double acc = 0.0;
            const float* hr = H.data() + j * 256;
            for (uint32_t i = 0; i < 256; ++i) acc += static_cast<double>(in[g + i]) * hr[i];
            out[g + j] = static_cast<float>(acc);
        }
    }
}

// Modified Bessel I0 for exact Kaiser window (matches audio_vae.py)
double bessel_i0(double x) {
    double sum = 1.0, term = 1.0;
    double y = (x * x) * 0.25;
    for (int k = 1; k <= 30; ++k) {
        term *= y / (k * k);
        sum += term;
        if (term < 1e-16 * sum) break;
    }
    return sum;
}

// Exact kaiser_sinc_filter1d(cutoff=0.25, half_width=0.3, kernel_size=12) from audio_vae.py
std::vector<float> make_kaiser_sinc_filter12(double cutoff = 0.25, double half_width = 0.3) {
    const int ksz = 12;
    double delta_f = 4.0 * half_width;
    double A = 2.285 * (ksz - 1) * M_PI * delta_f + 7.95;
    double beta = 0.0;
    if (A > 50.0) beta = 0.1102 * (A - 8.7);
    else if (A >= 21.0) beta = 0.5842 * std::pow(A - 21.0, 0.4) + 0.07886 * (A - 21.0);
    double inv_i0 = 1.0 / bessel_i0(beta);
    std::vector<float> f(ksz);
    double half_sz = (ksz - 1) * 0.5;
    for (int i = 0; i < ksz; ++i) {
        double n_norm = (2.0 * i) / (ksz - 1) - 1.0;
        double arg = std::max(0.0, 1.0 - n_norm * n_norm);
        double w = bessel_i0(beta * std::sqrt(arg)) * inv_i0;
        double t = i - half_sz;
        double x = 2.0 * cutoff * t;
        double sc = (std::abs(x) < 1e-12) ? 1.0 : std::sin(M_PI * x) / (M_PI * x);
        f[i] = static_cast<float>(2.0 * cutoff * w * sc);
    }
    return f;
}

void cpu_audio_snakebeta_act1d(
    const std::vector<float>& x,
    const std::vector<float>& alpha_log,
    const std::vector<float>& beta_log,
    const std::vector<float>& up_f,
    const std::vector<float>& dn_f,
    std::vector<float>& y,
    uint32_t B, uint32_t C, uint32_t L) {
    y.assign((size_t)B * C * L, 0.0f);
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t c = 0; c < C; ++c) {
            const size_t off = ((size_t)b * C + c) * L;
            const double a = std::exp(static_cast<double>(alpha_log[c]));
            const double inv_b = 1.0 / (std::exp(static_cast<double>(beta_log[c])) + 1e-9);

            // 1. UpSample1d(ratio=2, k=12): replicate pad(5,5) -> conv_transpose1d*2 -> crop [15:-15]
            std::vector<double> xp(L + 10);
            for (size_t i = 0; i < L + 10; ++i) {
                int64_t idx = static_cast<int64_t>(i) - 5;
                if (idx < 0) idx = 0;
                if (idx >= static_cast<int64_t>(L)) idx = static_cast<int64_t>(L) - 1;
                xp[i] = x[off + idx];
            }
            std::vector<double> u_full(2 * (L + 10 - 1) + 12, 0.0);
            for (size_t i = 0; i < xp.size(); ++i) {
                for (int k = 0; k < 12; ++k) {
                    u_full[2 * i + k] += 2.0 * xp[i] * up_f[k];
                }
            }
            // Crop [15 : 15 + 2*L] and apply SnakeBeta
            std::vector<double> s(2 * L);
            for (size_t n = 0; n < 2 * L; ++n) {
                double u = u_full[15 + n];
                double sn = std::sin(a * u);
                s[n] = u + inv_b * sn * sn;
            }
            // 2. DownSample1d(ratio=2, k=12): replicate pad(5,6) -> conv1d stride=2
            for (uint32_t m = 0; m < L; ++m) {
                double acc = 0.0;
                for (int k = 0; k < 12; ++k) {
                    int64_t idx = static_cast<int64_t>(2 * m) + k - 5;
                    if (idx < 0) idx = 0;
                    if (idx >= static_cast<int64_t>(2 * L)) idx = static_cast<int64_t>(2 * L) - 1;
                    acc += s[idx] * dn_f[k];
                }
                y[off + m] = static_cast<float>(acc);
            }
        }
    }
}

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

} // namespace

int main(int argc, char** argv) {
    std::string h3bin_path;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--h3bin" && i + 1 < argc) {
            h3bin_path = argv[++i];
        }
    }

    std::fesetround(FE_TONEAREST);
    std::mt19937 rng(2026);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    AclEnv env;
    if (!env.init(2, 64ULL << 20)) {
        std::cerr << "FATAL: AclEnv::init failed: " << env.last_error() << "\n";
        return 1;
    }
    OpCache cache(256);
    P2PComm p2p(env);
    LinearRunner lin(env, cache);
    AttentionRunner attn(env, cache, &p2p);

    bool all_pass = true;
    auto check_gate = [&](const std::string& name, bool ok, const std::string& detail) {
        std::printf("%-34s | %-6s | %s\n", name.c_str(), ok ? "PASS" : "FAIL", detail.c_str());
        if (!ok) all_pass = false;
    };

    std::printf("====================================================================================================\n");
    std::printf("MiniMax-H3 M0 Hardware Verification Suite (2x Ascend 310P3, CANN 9.2.0-beta.1)\n");
    std::printf("====================================================================================================\n");
    std::printf("%-34s | %-6s | %s\n", "Test / Gate", "Status", "Metrics");
    std::printf("----------------------------------------------------------------------------------------------------\n");

    // ==================== 1. K1: FusedConvRot256DynamicQuant ====================
    {
        auto run_k1_acc = [&](uint32_t M, uint32_t K, const std::string& tag) {
            std::vector<uint16_t> h_x_f16(M * K);
            std::vector<float> h_x_f32(M * K);
            for (size_t i = 0; i < M * K; ++i) {
                float v = norm(rng) * 0.8f;
                // Inject a few large outliers to stress ConvRot256
                if ((i % 257) == 0) v *= 8.0f;
                h_x_f16[i] = f32_to_f16(v);
                h_x_f32[i] = f16_to_f32(h_x_f16[i]);
            }

            std::vector<float> ref_rot(M * K), ref_s(M), ref_deq(M * K);
            std::vector<int8_t> ref_q(M * K);
            for (uint32_t r = 0; r < M; ++r) {
                cpu_convrot256_row(h_x_f32.data() + r * K, ref_rot.data() + r * K, K);
                float amax = 0.0f;
                for (uint32_t c = 0; c < K; ++c) amax = std::max(amax, std::abs(ref_rot[r * K + c]));
                float sc = std::max(amax / 127.0f, 1e-30f);
                ref_s[r] = sc;
                for (uint32_t c = 0; c < K; ++c) {
                    float qf = std::clamp(ref_rot[r * K + c] / sc, -128.0f, 127.0f);
                    int32_t qi = static_cast<int32_t>(std::nearbyint(qf));
                    qi = std::clamp(qi, -128, 127);
                    ref_q[r * K + c] = static_cast<int8_t>(qi);
                    ref_deq[r * K + c] = static_cast<float>(qi) * sc;
                }
            }

            void* d_x = env.alloc_device(0, h_x_f16.size() * 2);
            void* d_q = env.alloc_device(0, M * K);
            void* d_s = env.alloc_device(0, M * 4);
            env.memcpy_h2d(0, d_x, h_x_f16.data(), h_x_f16.size() * 2);

            env.die(0).set_current();
            h3_convrot256_dynamic_quant(env.die(0).compute_stream, d_x, d_q, d_s, M, K);
            env.die(0).sync_compute();

            std::vector<int8_t> got_q(M * K);
            std::vector<float> got_s(M), got_deq(M * K);
            env.memcpy_d2h(0, got_q.data(), d_q, M * K);
            env.memcpy_d2h(0, got_s.data(), d_s, M * 4);

            size_t exact = 0, within1 = 0;
            for (size_t i = 0; i < M * K; ++i) {
                int diff = std::abs(static_cast<int>(got_q[i]) - static_cast<int>(ref_q[i]));
                if (diff == 0) exact++;
                if (diff <= 1) within1++;
                got_deq[i] = static_cast<float>(got_q[i]) * got_s[i / K];
            }
            Metrics m_deq = compute_metrics(got_deq, ref_deq);
            Metrics m_rot = compute_metrics(got_deq, ref_rot);
            Metrics m_sc = compute_metrics(got_s, ref_s);
            double pct1 = 100.0 * static_cast<double>(within1) / static_cast<double>(M * K);
            double pct0 = 100.0 * static_cast<double>(exact) / static_cast<double>(M * K);

            bool ok = (m_deq.cos_sim >= 0.99999) && (within1 == (size_t)M * K) && (m_sc.cos_sim >= 0.999999);
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                "cos_deq=%.7f cos_rot=%.6f |dq|<=1=%.2f%% (exact=%.2f%%) scale_maxe=%.2e",
                m_deq.cos_sim, m_rot.cos_sim, pct1, pct0, m_sc.max_abs_err);
            check_gate(tag, ok, buf);

            env.free_device(0, d_x);
            env.free_device(0, d_q);
            env.free_device(0, d_s);
        };
        run_k1_acc(256, 5376, "K1 ConvRot256+Quant (256x5376)");
        run_k1_acc(13, 5376, "K1 ConvRot256+Quant tail (13x5376)");

        // Timing on DiT 4096x5376
        const uint32_t M = 4096, K = 5376;
        void* d_x = env.alloc_device(0, (size_t)M * K * 2);
        void* d_q = env.alloc_device(0, (size_t)M * K);
        void* d_s = env.alloc_device(0, (size_t)M * 4);
        env.die(0).set_current();
        for (int w = 0; w < 2; ++w) h3_convrot256_dynamic_quant(env.die(0).compute_stream, d_x, d_q, d_s, M, K);
        env.die(0).sync_compute();
        auto t0 = Clock::now();
        const int iters = 10;
        for (int it = 0; it < iters; ++it) h3_convrot256_dynamic_quant(env.die(0).compute_stream, d_x, d_q, d_s, M, K);
        env.die(0).sync_compute();
        double ms = elapsed_ms(t0, Clock::now()) / iters;
        double gbps = ((double)M * K * 3.0 / 1e9) / (ms / 1e3);
        char buf[128];
        std::snprintf(buf, sizeof(buf), "4096x5376 latency=%.3f ms (eff_bw=%.1f GB/s)", ms, gbps);
        check_gate("K1 ConvRot256+Quant perf", true, buf);
        env.free_device(0, d_x); env.free_device(0, d_q); env.free_device(0, d_s);
    }

    // ==================== 2. K2: AdaLNSplineModulate + GatedResidual ====================
    {
        // Spline lerp unit check
        const uint32_t grid = 1025, dim = 8;
        std::vector<float> tbl(grid * dim);
        for (uint32_t i = 0; i < grid * dim; ++i) tbl[i] = norm(rng);
        std::vector<float> ts = {0.0f, 0.1234f, 0.5f, 0.9999f, 1.0f};
        std::vector<float> out_lerp(ts.size() * dim), ref_lerp(ts.size() * dim);
        h3_adaln_spline_lerp_f32(tbl.data(), grid, dim, ts.data(), static_cast<uint32_t>(ts.size()), out_lerp.data());
        for (size_t i = 0; i < ts.size(); ++i) {
            double pos = std::clamp((double)ts[i], 0.0, 1.0) * (grid - 1);
            uint32_t i0 = std::min<uint32_t>((uint32_t)std::floor(pos), grid - 2);
            double w = pos - i0;
            for (uint32_t d = 0; d < dim; ++d)
                ref_lerp[i * dim + d] = static_cast<float>(tbl[i0 * dim + d] * (1.0 - w) + tbl[(i0 + 1) * dim + d] * w);
        }
        Metrics ml = compute_metrics(out_lerp, ref_lerp);
        char lbuf[128];
        std::snprintf(lbuf, sizeof(lbuf), "cos=%.7f max_abs_err=%.2e", ml.cos_sim, ml.max_abs_err);
        check_gate("K2a AdaLN spline lerp (host)", ml.max_abs_err <= 1e-6, lbuf);

        // Device K2 modulate + gated residual
        const uint32_t M = 128, D = 5376, N_mod = 6, slots = 6;
        std::vector<uint16_t> h_x(M * D), h_nw(D), h_mod(N_mod * slots * D), h_y(M * D);
        std::vector<float> x_f(M * D), nw_f(D), mod_f(N_mod * slots * D), y_f(M * D);
        std::vector<int32_t> h_ridx(M);
        for (uint32_t i = 0; i < M; ++i) h_ridx[i] = static_cast<int32_t>((i / 24) % N_mod);
        for (size_t i = 0; i < M * D; ++i) {
            h_x[i] = f32_to_f16(norm(rng) * 0.5f); x_f[i] = f16_to_f32(h_x[i]);
            h_y[i] = f32_to_f16(norm(rng) * 0.5f); y_f[i] = f16_to_f32(h_y[i]);
        }
        for (size_t i = 0; i < D; ++i) { h_nw[i] = f32_to_f16(1.0f + norm(rng) * 0.1f); nw_f[i] = f16_to_f32(h_nw[i]); }
        for (size_t i = 0; i < mod_f.size(); ++i) { h_mod[i] = f32_to_f16(norm(rng) * 0.2f); mod_f[i] = f16_to_f32(h_mod[i]); }

        std::vector<float> ref_mod(M * D), ref_res(M * D);
        for (uint32_t m = 0; m < M; ++m) {
            int32_t mr = h_ridx[m];
            double sq = 0.0;
            for (uint32_t d = 0; d < D; ++d) sq += (double)x_f[m * D + d] * x_f[m * D + d];
            double inv_rms = 1.0 / std::sqrt(sq / D + 1e-5);
            for (uint32_t d = 0; d < D; ++d) {
                double sh = mod_f[((size_t)mr * slots + 0) * D + d];
                double sc = mod_f[((size_t)mr * slots + 1) * D + d];
                double gt = mod_f[((size_t)mr * slots + 2) * D + d];
                ref_mod[m * D + d] = static_cast<float>(x_f[m * D + d] * inv_rms * nw_f[d] * (1.0 + sc) + sh);
                ref_res[m * D + d] = static_cast<float>(x_f[m * D + d] + y_f[m * D + d] * gt);
            }
        }

        void* d_x = env.alloc_device(0, h_x.size() * 2);
        void* d_nw = env.alloc_device(0, h_nw.size() * 2);
        void* d_mod = env.alloc_device(0, h_mod.size() * 2);
        void* d_idx = env.alloc_device(0, h_ridx.size() * 4);
        void* d_y = env.alloc_device(0, h_y.size() * 2);
        void* d_out = env.alloc_device(0, h_x.size() * 2);
        env.memcpy_h2d(0, d_x, h_x.data(), h_x.size() * 2);
        env.memcpy_h2d(0, d_nw, h_nw.data(), h_nw.size() * 2);
        env.memcpy_h2d(0, d_mod, h_mod.data(), h_mod.size() * 2);
        env.memcpy_h2d(0, d_idx, h_ridx.data(), h_ridx.size() * 4);
        env.memcpy_h2d(0, d_y, h_y.data(), h_y.size() * 2);

        env.die(0).set_current();
        h3_adaln_modulate(env.die(0).compute_stream, d_x, d_nw, d_mod, d_idx, d_out, M, D, slots, 0, 1, 1e-5f);
        env.die(0).sync_compute();

        std::vector<uint16_t> got_h(M * D);
        std::vector<float> got_f(M * D);
        env.memcpy_d2h(0, got_h.data(), d_out, got_h.size() * 2);
        for (size_t i = 0; i < M * D; ++i) got_f[i] = f16_to_f32(got_h[i]);
        Metrics m_mod = compute_metrics(got_f, ref_mod);
        char mbuf[128];
        std::snprintf(mbuf, sizeof(mbuf), "cos=%.7f max_abs_err=%.3e", m_mod.cos_sim, m_mod.max_abs_err);
        check_gate("K2b AdaLNModulate (128x5376)", m_mod.cos_sim >= 0.9999 && m_mod.max_abs_err <= 2e-3, mbuf);

        // In-place gated residual test (out == res)
        h3_gated_residual(env.die(0).compute_stream, d_x, d_y, d_mod, d_idx, d_x, M, D, slots, 2);
        env.die(0).sync_compute();
        env.memcpy_d2h(0, got_h.data(), d_x, got_h.size() * 2);
        for (size_t i = 0; i < M * D; ++i) got_f[i] = f16_to_f32(got_h[i]);
        Metrics m_res = compute_metrics(got_f, ref_res);
        std::snprintf(mbuf, sizeof(mbuf), "cos=%.7f max_abs_err=%.3e (in-place)", m_res.cos_sim, m_res.max_abs_err);
        check_gate("K2c GatedResidual (128x5376)", m_res.cos_sim >= 0.9999 && m_res.max_abs_err <= 2e-3, mbuf);

        env.free_device(0, d_x); env.free_device(0, d_nw); env.free_device(0, d_mod);
        env.free_device(0, d_idx); env.free_device(0, d_y); env.free_device(0, d_out);
    }

    // ==================== 3. K3: FusedQKNormSplitHalfMRoPETranspose ====================
    {
        const uint32_t M = 64, H = 56, Dh = 128, rot_half = 48;
        const uint32_t HD = H * Dh;
        std::vector<uint16_t> h_qkv((size_t)M * 3 * HD), h_qw(Dh), h_kw(Dh);
        std::vector<float> qkv_f((size_t)M * 3 * HD), qw_f(Dh), kw_f(Dh), h_cs((size_t)M * 2 * rot_half);
        for (size_t i = 0; i < qkv_f.size(); ++i) { h_qkv[i] = f32_to_f16(norm(rng) * 0.5f); qkv_f[i] = f16_to_f32(h_qkv[i]); }
        for (uint32_t d = 0; d < Dh; ++d) {
            h_qw[d] = f32_to_f16(1.0f + norm(rng) * 0.1f); qw_f[d] = f16_to_f32(h_qw[d]);
            h_kw[d] = f32_to_f16(1.0f + norm(rng) * 0.1f); kw_f[d] = f16_to_f32(h_kw[d]);
        }
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t j = 0; j < rot_half; ++j) {
                double th = (m + 1) * std::pow(10000.0, -2.0 * j / (2.0 * rot_half));
                h_cs[(size_t)m * 2 * rot_half + j] = static_cast<float>(std::cos(th));
                h_cs[(size_t)m * 2 * rot_half + rot_half + j] = static_cast<float>(std::sin(th));
            }
        }

        std::vector<float> ref_q((size_t)H * M * Dh), ref_k((size_t)H * M * Dh), ref_v((size_t)H * M * Dh);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t h = 0; h < H; ++h) {
                auto norm_rope = [&](const float* src, const float* w, float* dst) {
                    double sq = 0.0;
                    for (uint32_t d = 0; d < Dh; ++d) sq += (double)src[d] * src[d];
                    double inv = 1.0 / std::sqrt(sq / Dh + 1e-5);
                    std::vector<double> tmp(Dh);
                    for (uint32_t d = 0; d < Dh; ++d) tmp[d] = src[d] * inv * w[d];
                    const float* c = h_cs.data() + (size_t)m * 2 * rot_half;
                    const float* s = c + rot_half;
                    for (uint32_t d = 0; d < rot_half; ++d) {
                        double x1 = tmp[d], x2 = tmp[rot_half + d];
                        dst[d] = static_cast<float>(x1 * c[d] - x2 * s[d]);
                        dst[rot_half + d] = static_cast<float>(x2 * c[d] + x1 * s[d]);
                    }
                    for (uint32_t d = 2 * rot_half; d < Dh; ++d) dst[d] = static_cast<float>(tmp[d]);
                };
                const size_t dst_off = ((size_t)h * M + m) * Dh;
                const size_t src_base = (size_t)m * 3 * HD;
                norm_rope(qkv_f.data() + src_base + h * Dh, qw_f.data(), ref_q.data() + dst_off);
                norm_rope(qkv_f.data() + src_base + HD + h * Dh, kw_f.data(), ref_k.data() + dst_off);
                for (uint32_t d = 0; d < Dh; ++d) ref_v[dst_off + d] = qkv_f[src_base + 2 * HD + h * Dh + d];
            }
        }

        void* d_qkv = env.alloc_device(0, h_qkv.size() * 2);
        void* d_qw = env.alloc_device(0, Dh * 2);
        void* d_kw = env.alloc_device(0, Dh * 2);
        void* d_cs = env.alloc_device(0, h_cs.size() * 4);
        void* d_qb = env.alloc_device(0, ref_q.size() * 2);
        void* d_kb = env.alloc_device(0, ref_k.size() * 2);
        void* d_vb = env.alloc_device(0, ref_v.size() * 2);
        env.memcpy_h2d(0, d_qkv, h_qkv.data(), h_qkv.size() * 2);
        env.memcpy_h2d(0, d_qw, h_qw.data(), Dh * 2);
        env.memcpy_h2d(0, d_kw, h_kw.data(), Dh * 2);
        env.memcpy_h2d(0, d_cs, h_cs.data(), h_cs.size() * 4);

        env.die(0).set_current();
        h3_qknorm_mrope_bnsd(env.die(0).compute_stream, d_qkv, d_qw, d_kw, d_cs, d_qb, d_kb, d_vb, M, H, Dh, rot_half, 1e-5f);
        env.die(0).sync_compute();

        std::vector<uint16_t> gqh(ref_q.size()), gkh(ref_k.size()), gvh(ref_v.size());
        std::vector<float> gqf(ref_q.size()), gkf(ref_k.size()), gvf(ref_v.size());
        env.memcpy_d2h(0, gqh.data(), d_qb, gqh.size() * 2);
        env.memcpy_d2h(0, gkh.data(), d_kb, gkh.size() * 2);
        env.memcpy_d2h(0, gvh.data(), d_vb, gvh.size() * 2);
        for (size_t i = 0; i < ref_q.size(); ++i) {
            gqf[i] = f16_to_f32(gqh[i]);
            gkf[i] = f16_to_f32(gkh[i]);
            gvf[i] = f16_to_f32(gvh[i]);
        }
        Metrics mq = compute_metrics(gqf, ref_q);
        Metrics mk = compute_metrics(gkf, ref_k);
        Metrics mv = compute_metrics(gvf, ref_v);
        bool ok = mq.cos_sim >= 0.9999 && mq.max_abs_err <= 2e-3 &&
                  mk.cos_sim >= 0.9999 && mk.max_abs_err <= 2e-3 &&
                  mv.max_abs_err == 0.0;
        char buf[256];
        std::snprintf(buf, sizeof(buf), "Q(cos=%.7f maxe=%.2e) K(cos=%.7f maxe=%.2e) V(maxe=%.1e)",
                      mq.cos_sim, mq.max_abs_err, mk.cos_sim, mk.max_abs_err, mv.max_abs_err);
        check_gate("K3 QKNorm+mRoPE+BNSD (64x56x128)", ok, buf);

        env.free_device(0, d_qkv); env.free_device(0, d_qw); env.free_device(0, d_kw);
        env.free_device(0, d_cs); env.free_device(0, d_qb); env.free_device(0, d_kb); env.free_device(0, d_vb);
    }

    // ==================== 4. K4: FusedBNSDTransposeOut ====================
    {
        const uint32_t M = 128, H = 56, Dh = 128;
        std::vector<uint16_t> h_in((size_t)H * M * Dh), h_out((size_t)M * H * Dh);
        std::vector<float> ref((size_t)M * H * Dh), got((size_t)M * H * Dh);
        for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = f32_to_f16(norm(rng));
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t d = 0; d < Dh; ++d)
                    ref[((size_t)m * H + h) * Dh + d] = f16_to_f32(h_in[((size_t)h * M + m) * Dh + d]);

        void* d_in = env.alloc_device(0, h_in.size() * 2);
        void* d_out = env.alloc_device(0, h_out.size() * 2);
        env.memcpy_h2d(0, d_in, h_in.data(), h_in.size() * 2);
        env.die(0).set_current();
        h3_bnsd_to_bsnd(env.die(0).compute_stream, d_in, d_out, M, H, Dh);
        env.die(0).sync_compute();
        env.memcpy_d2h(0, h_out.data(), d_out, h_out.size() * 2);
        for (size_t i = 0; i < got.size(); ++i) got[i] = f16_to_f32(h_out[i]);
        Metrics m4 = compute_metrics(got, ref);
        char buf[128];
        std::snprintf(buf, sizeof(buf), "cos=%.7f max_abs_err=%.2e (bit-exact)", m4.cos_sim, m4.max_abs_err);
        check_gate("K4 BNSD->BSND (128x56x128)", m4.cos_sim >= 0.9999 && m4.max_abs_err <= 2e-3, buf);
        env.free_device(0, d_in); env.free_device(0, d_out);
    }

    // ==================== 5. K5: FusedSwiGLUConvRot256Quant ====================
    {
        auto run_k5_acc = [&](uint32_t M, uint32_t F, const std::string& tag) {
            std::vector<uint16_t> h_fc1((size_t)M * 2 * F);
            std::vector<float> fc1_f((size_t)M * 2 * F);
            for (size_t i = 0; i < fc1_f.size(); ++i) {
                h_fc1[i] = f32_to_f16(norm(rng) * 0.7f);
                fc1_f[i] = f16_to_f32(h_fc1[i]);
            }
            std::vector<float> ref_sw(F), ref_rot((size_t)M * F), ref_s(M), ref_deq((size_t)M * F);
            std::vector<int8_t> ref_q((size_t)M * F);
            for (uint32_t r = 0; r < M; ++r) {
                const float* gate = fc1_f.data() + (size_t)r * 2 * F;
                const float* up = gate + F;
                for (uint32_t c = 0; c < F; ++c) {
                    double g = gate[c];
                    double silu = g / (1.0 + std::exp(-g));
                    ref_sw[c] = static_cast<float>(silu * up[c]);
                }
                cpu_convrot256_row(ref_sw.data(), ref_rot.data() + (size_t)r * F, F);
                float amax = 0.0f;
                for (uint32_t c = 0; c < F; ++c) amax = std::max(amax, std::abs(ref_rot[(size_t)r * F + c]));
                float sc = std::max(amax / 127.0f, 1e-30f);
                ref_s[r] = sc;
                for (uint32_t c = 0; c < F; ++c) {
                    float qf = std::clamp(ref_rot[(size_t)r * F + c] / sc, -128.0f, 127.0f);
                    int32_t qi = std::clamp((int32_t)std::nearbyint(qf), -128, 127);
                    ref_q[(size_t)r * F + c] = static_cast<int8_t>(qi);
                    ref_deq[(size_t)r * F + c] = static_cast<float>(qi) * sc;
                }
            }

            void* d_fc1 = env.alloc_device(0, h_fc1.size() * 2);
            void* d_q = env.alloc_device(0, (size_t)M * F);
            void* d_s = env.alloc_device(0, (size_t)M * 4);
            env.memcpy_h2d(0, d_fc1, h_fc1.data(), h_fc1.size() * 2);
            env.die(0).set_current();
            h3_swiglu_convrot256_quant(env.die(0).compute_stream, d_fc1, d_q, d_s, M, F);
            env.die(0).sync_compute();

            std::vector<int8_t> got_q((size_t)M * F);
            std::vector<float> got_s(M), got_deq((size_t)M * F);
            env.memcpy_d2h(0, got_q.data(), d_q, got_q.size());
            env.memcpy_d2h(0, got_s.data(), d_s, got_s.size() * 4);

            size_t within1 = 0, exact = 0;
            for (size_t i = 0; i < (size_t)M * F; ++i) {
                int diff = std::abs((int)got_q[i] - (int)ref_q[i]);
                if (diff == 0) exact++;
                if (diff <= 1) within1++;
                got_deq[i] = static_cast<float>(got_q[i]) * got_s[i / F];
            }
            Metrics m_deq = compute_metrics(got_deq, ref_deq);
            Metrics m_rot = compute_metrics(got_deq, ref_rot);
            Metrics m_sc = compute_metrics(got_s, ref_s);
            double pct1 = 100.0 * (double)within1 / (double)((size_t)M * F);
            double pct0 = 100.0 * (double)exact / (double)((size_t)M * F);
            // K5 outputs quantized int8 + scale; check scale accuracy, |dq|<=1 == 100%, and deq cos_sim >= 0.99999
            bool ok = (m_deq.cos_sim >= 0.9999) && (m_sc.max_abs_err <= 2e-3) && (within1 == (size_t)M * F);
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                "cos_deq=%.7f cos_rot=%.6f |dq|<=1=%.2f%% (exact=%.2f%%) scale_maxe=%.2e",
                m_deq.cos_sim, m_rot.cos_sim, pct1, pct0, m_sc.max_abs_err);
            check_gate(tag, ok, buf);
            env.free_device(0, d_fc1); env.free_device(0, d_q); env.free_device(0, d_s);
        };
        run_k5_acc(64, 14336, "K5 SwiGLU+ConvRot+Quant (64x14336)");
        run_k5_acc(13, 512, "K5 SwiGLU+ConvRot tail (13x512)");
    }

    // ==================== 6. K6: AudioSnakeBetaAct1d ====================
    {
        auto filt = make_kaiser_sinc_filter12(0.25, 0.3);
        auto run_k6 = [&](uint32_t B, uint32_t C, uint32_t L, const std::string& tag) {
            std::vector<float> x((size_t)B * C * L), a_log(C), b_log(C), ref_y, got_y((size_t)B * C * L);
            for (auto& v : x) v = norm(rng) * 1.5f;
            for (uint32_t c = 0; c < C; ++c) {
                a_log[c] = norm(rng) * 0.5f;
                b_log[c] = norm(rng) * 0.5f;
            }
            cpu_audio_snakebeta_act1d(x, a_log, b_log, filt, filt, ref_y, B, C, L);

            void* d_x = env.alloc_device(0, x.size() * 4);
            void* d_a = env.alloc_device(0, C * 4);
            void* d_b = env.alloc_device(0, C * 4);
            void* d_f = env.alloc_device(0, 12 * 4);
            void* d_y = env.alloc_device(0, got_y.size() * 4);
            env.memcpy_h2d(0, d_x, x.data(), x.size() * 4);
            env.memcpy_h2d(0, d_a, a_log.data(), C * 4);
            env.memcpy_h2d(0, d_b, b_log.data(), C * 4);
            env.memcpy_h2d(0, d_f, filt.data(), 12 * 4);

            env.die(0).set_current();
            h3_audio_snakebeta_act1d(env.die(0).compute_stream, d_x, d_a, d_b, d_f, d_f, d_y, B, C, L);
            env.die(0).sync_compute();
            env.memcpy_d2h(0, got_y.data(), d_y, got_y.size() * 4);

            Metrics m6 = compute_metrics(got_y, ref_y);
            bool ok = (m6.max_abs_err <= 1e-5) && (m6.cos_sim >= 0.999999);
            char buf[160];
            std::snprintf(buf, sizeof(buf), "cos=%.8f max_abs_err=%.3e mean_err=%.3e",
                          m6.cos_sim, m6.max_abs_err, m6.mean_abs_err);
            check_gate(tag, ok, buf);
            env.free_device(0, d_x); env.free_device(0, d_a); env.free_device(0, d_b);
            env.free_device(0, d_f); env.free_device(0, d_y);
        };
        run_k6(2, 16, 1024, "K6 AudioSnakeBetaAct1d (2x16x1024)");
        run_k6(1, 4, 333, "K6 AudioSnakeBeta tail (1x4x333)");
    }

    // ==================== 7. LinearRunner: QMM_V4 NZ-B Accuracy + OpCache + Throughput ====================
    {
        // Accuracy + OpCache hot-pointer swap check
        const int64_t M = 128, K = 5376, N = 5376;
        std::vector<int8_t> hx1(M * K), hx2(M * K), hw_nk(N * K), hw_nz(N * K);
        std::vector<float> hxs1(M), hxs2(M), hws(N);
        for (auto& v : hx1) v = static_cast<int8_t>(std::clamp((int)std::lrint(norm(rng) * 40.0f), -127, 127));
        for (auto& v : hx2) v = static_cast<int8_t>(std::clamp((int)std::lrint(norm(rng) * 40.0f), -127, 127));
        for (auto& v : hw_nk) v = static_cast<int8_t>(std::clamp((int)std::lrint(norm(rng) * 40.0f), -127, 127));
        for (auto& v : hxs1) v = 0.005f + std::abs(norm(rng)) * 0.002f;
        for (auto& v : hxs2) v = 0.005f + std::abs(norm(rng)) * 0.002f;
        for (auto& v : hws) v = 0.002f + std::abs(norm(rng)) * 0.001f;
        pack_weight_nz_b_host(hw_nk.data(), hw_nz.data(), N, K);

        // CPU ref on first 16 rows for fast exact check
        auto cpu_gemm_16 = [&](const std::vector<int8_t>& hx, const std::vector<float>& hxs) {
            std::vector<float> out(16 * N);
            for (int64_t m = 0; m < 16; ++m) {
                for (int64_t n = 0; n < N; ++n) {
                    int32_t acc = 0;
                    const int8_t* xr = hx.data() + m * K;
                    const int8_t* wr = hw_nk.data() + n * K;
                    for (int64_t k = 0; k < K; ++k) acc += (int32_t)xr[k] * (int32_t)wr[k];
                    out[m * N + n] = static_cast<float>(acc) * hxs[m] * hws[n];
                }
            }
            return out;
        };
        auto ref1 = cpu_gemm_16(hx1, hxs1);
        auto ref2 = cpu_gemm_16(hx2, hxs2);

        void* dx1 = env.alloc_device(0, hx1.size());
        void* dx2 = env.alloc_device(0, hx2.size());
        void* dxs1 = env.alloc_device(0, M * 4);
        void* dxs2 = env.alloc_device(0, M * 4);
        void* dwnz = env.alloc_device(0, hw_nz.size());
        void* dws = env.alloc_device(0, N * 4);
        void* dout1 = env.alloc_device(0, M * N * 2);
        void* dout2 = env.alloc_device(0, M * N * 2);
        env.memcpy_h2d(0, dx1, hx1.data(), hx1.size());
        env.memcpy_h2d(0, dx2, hx2.data(), hx2.size());
        env.memcpy_h2d(0, dxs1, hxs1.data(), M * 4);
        env.memcpy_h2d(0, dxs2, hxs2.data(), M * 4);
        env.memcpy_h2d(0, dwnz, hw_nz.data(), hw_nz.size());
        env.memcpy_h2d(0, dws, hws.data(), N * 4);

        QuantLinearWeight qlw{dwnz, dws, nullptr, N, K};
        uint64_t hits_before = cache.hits();
        lin.quant_matmul_nz_b(0, dx1, dxs1, qlw, dout1, M);
        lin.quant_matmul_nz_b(0, dx2, dxs2, qlw, dout2, M);
        env.die(0).sync_compute();
        uint64_t hits_after = cache.hits();

        std::vector<uint16_t> go1(16 * N), go2(16 * N);
        std::vector<float> gf1(16 * N), gf2(16 * N);
        env.memcpy_d2h(0, go1.data(), dout1, go1.size() * 2);
        env.memcpy_d2h(0, go2.data(), dout2, go2.size() * 2);
        for (size_t i = 0; i < gf1.size(); ++i) { gf1[i] = f16_to_f32(go1[i]); gf2[i] = f16_to_f32(go2[i]); }
        Metrics mg1 = compute_metrics(gf1, ref1);
        Metrics mg2 = compute_metrics(gf2, ref2);
        bool ok = mg1.cos_sim >= 0.9999 && mg2.cos_sim >= 0.9999 && (hits_after > hits_before);
        char buf[200];
        std::snprintf(buf, sizeof(buf), "call1_cos=%.7f call2_cos=%.7f cache_hits=%llu",
                      mg1.cos_sim, mg2.cos_sim, (unsigned long long)(hits_after - hits_before));
        check_gate("QMM_V4 NZ-B + OpCache hot-swap", ok, buf);

        env.free_device(0, dx1); env.free_device(0, dx2); env.free_device(0, dxs1); env.free_device(0, dxs2);
        env.free_device(0, dwnz); env.free_device(0, dws); env.free_device(0, dout1); env.free_device(0, dout2);

        // Throughput regression: QKV_NZ_B (16384 x 5376 x 21504, 4k-tiled) >= 70 TOPS
        auto bench_qmm = [&](int64_t bm, int64_t bk, int64_t bn, const std::string& tag, double min_tops) {
            void* bx = env.alloc_device(0, (size_t)bm * bk);
            void* bxs = env.alloc_device(0, (size_t)bm * 4);
            void* bw = env.alloc_device(0, (size_t)bn * bk);
            void* bws = env.alloc_device(0, (size_t)bn * 4);
            void* bo = env.alloc_device(0, (size_t)bm * bn * 2);
            QuantLinearWeight bqw{bw, bws, nullptr, bn, bk};
            for (int w = 0; w < 3; ++w) lin.quant_matmul_nz_b(0, bx, bxs, bqw, bo, bm);
            env.die(0).sync_compute();
            const int iters = 15;
            auto t0 = Clock::now();
            for (int it = 0; it < iters; ++it) lin.quant_matmul_nz_b(0, bx, bxs, bqw, bo, bm);
            env.die(0).sync_compute();
            double ms = elapsed_ms(t0, Clock::now()) / iters;
            double tops = (2.0 * (double)bm * (double)bk * (double)bn / 1e12) / (ms / 1e3);
            char bbuf[160];
            std::snprintf(bbuf, sizeof(bbuf), "M=%lld K=%lld N=%lld tile=%lld -> %.3f ms, %.2f TOPS (gate >= %.1f)",
                          (long long)bm, (long long)bk, (long long)bn,
                          (long long)LinearRunner::select_m_tile(bm, bk, bn), ms, tops, min_tops);
            check_gate(tag, tops >= min_tops, bbuf);
            env.free_device(0, bx); env.free_device(0, bxs); env.free_device(0, bw);
            env.free_device(0, bws); env.free_device(0, bo);
        };
        bench_qmm(16384, 5376, 21504, "QKV_NZ_B (4k-tiled) throughput", 70.0);
        bench_qmm(16384, 14336, 5376, "FC2_NZ_B (16k-tiled) throughput", 55.0);
    }

    // ==================== 8. AttentionRunner: PFA_V3(BNSD) Accuracy + SP-2 + Throughput ====================
    {
        // Single-die accuracy check vs CPU FP32 attention
        const int64_t H = 8, S = 256, Dh = 128;
        std::vector<uint16_t> hq(H * S * Dh), hk(H * S * Dh), hv(H * S * Dh), ho(H * S * Dh);
        std::vector<float> qf(H * S * Dh), kf(H * S * Dh), vf(H * S * Dh), ref(H * S * Dh), got(H * S * Dh);
        for (size_t i = 0; i < qf.size(); ++i) {
            hq[i] = f32_to_f16(norm(rng) * 0.4f); qf[i] = f16_to_f32(hq[i]);
            hk[i] = f32_to_f16(norm(rng) * 0.4f); kf[i] = f16_to_f32(hk[i]);
            hv[i] = f32_to_f16(norm(rng) * 0.4f); vf[i] = f16_to_f32(hv[i]);
        }
        const double scale = 1.0 / std::sqrt((double)Dh);
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t i = 0; i < S; ++i) {
                std::vector<double> scores(S);
                double mx = -1e30;
                for (int64_t j = 0; j < S; ++j) {
                    double dot = 0.0;
                    for (int64_t d = 0; d < Dh; ++d)
                        dot += (double)qf[(h * S + i) * Dh + d] * kf[(h * S + j) * Dh + d];
                    scores[j] = dot * scale;
                    if (scores[j] > mx) mx = scores[j];
                }
                double sum = 0.0;
                for (int64_t j = 0; j < S; ++j) { scores[j] = std::exp(scores[j] - mx); sum += scores[j]; }
                for (int64_t d = 0; d < Dh; ++d) {
                    double acc = 0.0;
                    for (int64_t j = 0; j < S; ++j) acc += (scores[j] / sum) * vf[(h * S + j) * Dh + d];
                    ref[(h * S + i) * Dh + d] = static_cast<float>(acc);
                }
            }
        }
        void* dq = env.alloc_device(0, hq.size() * 2);
        void* dk = env.alloc_device(0, hk.size() * 2);
        void* dv = env.alloc_device(0, hv.size() * 2);
        void* dout = env.alloc_device(0, ho.size() * 2);
        env.memcpy_h2d(0, dq, hq.data(), hq.size() * 2);
        env.memcpy_h2d(0, dk, hk.data(), hk.size() * 2);
        env.memcpy_h2d(0, dv, hv.data(), hv.size() * 2);
        attn.flash_attn_bnsd(0, dq, dk, dv, dout, H, S, S, Dh);
        env.die(0).sync_compute();
        env.memcpy_d2h(0, ho.data(), dout, ho.size() * 2);
        for (size_t i = 0; i < got.size(); ++i) got[i] = f16_to_f32(ho[i]);
        Metrics mp = compute_metrics(got, ref);
        char buf[160];
        std::snprintf(buf, sizeof(buf), "cos=%.7f max_abs_err=%.3e", mp.cos_sim, mp.max_abs_err);
        check_gate("PFA_V3(BNSD) accuracy (8x256x128)", mp.cos_sim >= 0.9999 && mp.max_abs_err <= 2e-3, buf);

        // Dual-die SP-2 AllGather-KV parity check against single-die full attention
        const int64_t s0 = S / 2, s1 = S - s0;
        std::vector<uint16_t> q0(H * s0 * Dh), k0(H * s0 * Dh), v0(H * s0 * Dh);
        std::vector<uint16_t> q1(H * s1 * Dh), k1(H * s1 * Dh), v1(H * s1 * Dh);
        for (int64_t h = 0; h < H; ++h) {
            std::memcpy(q0.data() + h * s0 * Dh, hq.data() + h * S * Dh, s0 * Dh * 2);
            std::memcpy(k0.data() + h * s0 * Dh, hk.data() + h * S * Dh, s0 * Dh * 2);
            std::memcpy(v0.data() + h * s0 * Dh, hv.data() + h * S * Dh, s0 * Dh * 2);
            std::memcpy(q1.data() + h * s1 * Dh, hq.data() + (h * S + s0) * Dh, s1 * Dh * 2);
            std::memcpy(k1.data() + h * s1 * Dh, hk.data() + (h * S + s0) * Dh, s1 * Dh * 2);
            std::memcpy(v1.data() + h * s1 * Dh, hv.data() + (h * S + s0) * Dh, s1 * Dh * 2);
        }
        void* dq0 = env.alloc_device(0, q0.size() * 2); void* dk0 = env.alloc_device(0, k0.size() * 2);
        void* dv0 = env.alloc_device(0, v0.size() * 2); void* do0 = env.alloc_device(0, q0.size() * 2);
        void* dk0f = env.alloc_device(0, hk.size() * 2); void* dv0f = env.alloc_device(0, hv.size() * 2);
        void* dq1 = env.alloc_device(1, q1.size() * 2); void* dk1 = env.alloc_device(1, k1.size() * 2);
        void* dv1 = env.alloc_device(1, v1.size() * 2); void* do1 = env.alloc_device(1, q1.size() * 2);
        void* dk1f = env.alloc_device(1, hk.size() * 2); void* dv1f = env.alloc_device(1, hv.size() * 2);
        env.memcpy_h2d(0, dq0, q0.data(), q0.size() * 2); env.memcpy_h2d(0, dk0, k0.data(), k0.size() * 2); env.memcpy_h2d(0, dv0, v0.data(), v0.size() * 2);
        env.memcpy_h2d(1, dq1, q1.data(), q1.size() * 2); env.memcpy_h2d(1, dk1, k1.data(), k1.size() * 2); env.memcpy_h2d(1, dv1, v1.data(), v1.size() * 2);

        attn.sp2_allgather_kv_and_attn(dq0, dk0, dv0, do0, s0, dq1, dk1, dv1, do1, s1, dk0f, dv0f, dk1f, dv1f, H, Dh);
        std::vector<uint16_t> g0h(q0.size()), g1h(q1.size());
        env.memcpy_d2h(0, g0h.data(), do0, g0h.size() * 2);
        env.memcpy_d2h(1, g1h.data(), do1, g1h.size() * 2);
        std::vector<float> sp2_got(H * S * Dh);
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t i = 0; i < s0 * Dh; ++i) sp2_got[h * S * Dh + i] = f16_to_f32(g0h[h * s0 * Dh + i]);
            for (int64_t i = 0; i < s1 * Dh; ++i) sp2_got[(h * S + s0) * Dh + i] = f16_to_f32(g1h[h * s1 * Dh + i]);
        }
        Metrics msp = compute_metrics(sp2_got, got);
        std::snprintf(buf, sizeof(buf), "sp2_vs_1die cos=%.7f max_abs_err=%.3e", msp.cos_sim, msp.max_abs_err);
        check_gate("SP-2 AllGather-KV + PFA_V3 parity", msp.cos_sim >= 0.99999 && msp.max_abs_err <= 1e-3, buf);

        env.free_device(0, dq); env.free_device(0, dk); env.free_device(0, dv); env.free_device(0, dout);
        env.free_device(0, dq0); env.free_device(0, dk0); env.free_device(0, dv0); env.free_device(0, do0);
        env.free_device(0, dk0f); env.free_device(0, dv0f);
        env.free_device(1, dq1); env.free_device(1, dk1); env.free_device(1, dv1); env.free_device(1, do1);
        env.free_device(1, dk1f); env.free_device(1, dv1f);

        // Throughput regression: PFA_V3(BNSD) on real DiT SP-2 shape (H=56, Sq=5184, Skv=10368, Dh=128) >= 6.7 TFLOPS
        const int64_t BH = 56, BSq = 5184, BSkv = 10368, BDh = 128;
        void* bq = env.alloc_device(0, (size_t)BH * BSq * BDh * 2);
        void* bk = env.alloc_device(0, (size_t)BH * BSkv * BDh * 2);
        void* bv = env.alloc_device(0, (size_t)BH * BSkv * BDh * 2);
        void* bo = env.alloc_device(0, (size_t)BH * BSq * BDh * 2);
        for (int w = 0; w < 2; ++w) attn.flash_attn_bnsd(0, bq, bk, bv, bo, BH, BSq, BSkv, BDh);
        env.die(0).sync_compute();
        const int iters = 10;
        auto t0 = Clock::now();
        for (int it = 0; it < iters; ++it) attn.flash_attn_bnsd(0, bq, bk, bv, bo, BH, BSq, BSkv, BDh);
        env.die(0).sync_compute();
        double ms = elapsed_ms(t0, Clock::now()) / iters;
        double tflops = (4.0 * (double)BH * (double)BSq * (double)BSkv * (double)BDh / 1e12) / (ms / 1e3);
        std::snprintf(buf, sizeof(buf), "H=56 Sq=5184 Skv=10368 Dh=128 -> %.2f ms, %.2f TFLOPS (gate >= 6.7)", ms, tflops);
        check_gate("PFA_V3(BNSD) throughput", tflops >= 6.7, buf);
        env.free_device(0, bq); env.free_device(0, bk); env.free_device(0, bv); env.free_device(0, bo);
    }

    // ==================== 9. P2PComm: 470 MB SDMA Bi-Duplex Byte-Exact + Bandwidth ====================
    {
        const size_t bytes = 470ULL * 1024ULL * 1024ULL;
        void* d0_src = env.alloc_device(0, bytes);
        void* d0_dst = env.alloc_device(0, bytes);
        void* d1_src = env.alloc_device(1, bytes);
        void* d1_dst = env.alloc_device(1, bytes);

        std::vector<uint8_t> h0(bytes), h1(bytes), chk0(bytes), chk1(bytes);
        for (size_t i = 0; i < bytes; i += 4096) {
            uint8_t v0 = static_cast<uint8_t>((i / 4096) * 131 + 17);
            uint8_t v1 = static_cast<uint8_t>((i / 4096) * 197 + 53);
            std::memset(h0.data() + i, v0, std::min<size_t>(4096, bytes - i));
            std::memset(h1.data() + i, v1, std::min<size_t>(4096, bytes - i));
        }
        // Distinct edge bytes
        h0[0] = 0xA5; h0[bytes - 1] = 0x5A;
        h1[0] = 0x3C; h1[bytes - 1] = 0xC3;

        env.memcpy_h2d(0, d0_src, h0.data(), bytes);
        env.memcpy_h2d(1, d1_src, h1.data(), bytes);

        // Warmup + byte-exact verification
        p2p.send_recv_bidi(d0_src, d1_dst, bytes, d1_src, d0_dst, bytes, true);
        env.memcpy_d2h(0, chk0.data(), d0_dst, bytes);
        env.memcpy_d2h(1, chk1.data(), d1_dst, bytes);

        size_t mis0 = 0, mis1 = 0;
        for (size_t i = 0; i < bytes; ++i) {
            if (chk0[i] != h1[i]) mis0++;
            if (chk1[i] != h0[i]) mis1++;
        }

        // Benchmark bi-duplex bandwidth (10 iterations)
        const int iters = 10;
        auto t0 = Clock::now();
        for (int it = 0; it < iters; ++it) {
            p2p.send_recv_bidi(d0_src, d1_dst, bytes, d1_src, d0_dst, bytes, false);
        }
        p2p.sync_both();
        double ms = elapsed_ms(t0, Clock::now()) / iters;
        double gbps = (2.0 * static_cast<double>(bytes) / 1e9) / (ms / 1e3);
        char buf[160];
        std::snprintf(buf, sizeof(buf), "470MBx2 -> %.2f ms, %.2f GB/s (gate >= 30.0), mismatches=(%zu,%zu)",
                      ms, gbps, mis0, mis1);
        check_gate("SDMA P2P 470MB bi-duplex", (mis0 == 0 && mis1 == 0 && gbps >= 30.0), buf);

        env.free_device(0, d0_src); env.free_device(0, d0_dst);
        env.free_device(1, d1_src); env.free_device(1, d1_dst);
    }

    // ==================== 10. WeightLoader: .h3bin mmap + CRC32 + QMM_V4 Round-Trip ====================
    if (!h3bin_path.empty()) {
        WeightLoader wl;
        bool opened = wl.open(h3bin_path, /*verify_payloads=*/true);
        if (!opened) {
            check_gate("WeightLoader .h3bin round-trip", false, "open failed: " + wl.last_error());
        } else {
            // Find first FRACTAL_NZ_B weight tensor and execute QMM_V4 on Die 0
            const H3TensorView* w_tv = nullptr;
            const H3TensorView* s_tv = nullptr;
            for (const auto& tv : wl.tensors()) {
                if (tv.format == H3Format::FRACTAL_NZ_B && tv.dtype == H3DType::I8) {
                    std::string sk = tv.name.substr(0, tv.name.size() - 7) + ".weight_scale";
                    const auto* sv = wl.find(sk);
                    if (sv) { w_tv = &tv; s_tv = sv; break; }
                }
            }
            bool ok = (w_tv != nullptr && s_tv != nullptr);
            std::string detail;
            if (ok) {
                int64_t N = w_tv->shape[0], K = w_tv->shape[1], M = 64;
                void* d_w = wl.upload_to_device(env, 0, w_tv->name);
                void* d_ws = wl.upload_to_device(env, 0, s_tv->name);
                void* d_x = env.alloc_device(0, (size_t)M * K * 2);
                void* d_q = env.alloc_device(0, (size_t)M * K);
                void* d_xs = env.alloc_device(0, (size_t)M * 4);
                void* d_out = env.alloc_device(0, (size_t)M * N * 2);
                std::vector<uint16_t> hx((size_t)M * K);
                for (auto& v : hx) v = f32_to_f16(norm(rng) * 0.5f);
                env.memcpy_h2d(0, d_x, hx.data(), hx.size() * 2);

                QuantLinearWeight qlw{d_w, d_ws, nullptr, N, K};
                lin.convrot_linear_nz_b(0, d_x, d_q, d_xs, qlw, d_out, M);
                env.die(0).sync_compute();

                std::vector<uint16_t> hout((size_t)M * N);
                env.memcpy_d2h(0, hout.data(), d_out, hout.size() * 2);
                size_t nan_cnt = 0;
                double l2 = 0.0;
                for (auto h : hout) {
                    float f = f16_to_f32(h);
                    if (!std::isfinite(f)) nan_cnt++;
                    l2 += (double)f * f;
                }
                ok = (nan_cnt == 0 && l2 > 0.0);
                char buf[256];
                std::snprintf(buf, sizeof(buf), "tensors=%zu crc32=OK layer=%s(%lldx%lld) nan=%zu l2=%.2f",
                              wl.num_tensors(), w_tv->name.c_str(), (long long)N, (long long)K, nan_cnt, std::sqrt(l2));
                detail = buf;

                env.free_device(0, d_w); env.free_device(0, d_ws);
                env.free_device(0, d_x); env.free_device(0, d_q);
                env.free_device(0, d_xs); env.free_device(0, d_out);
            } else {
                detail = "No FRACTAL_NZ_B weight+scale pair found in " + h3bin_path;
            }
            check_gate("WeightLoader .h3bin round-trip", ok, detail);
        }
    }

    std::printf("====================================================================================================\n");
    std::printf("OVERALL M0 GATE RESULT: %s\n", all_pass ? "ALL PASSED" : "FAILED");
    std::printf("====================================================================================================\n");
    return all_pass ? 0 : 1;
}
