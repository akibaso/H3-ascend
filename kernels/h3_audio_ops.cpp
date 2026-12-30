#include "h3_kernel_common.h"
#include "h3_kernels.h"

using namespace AscendC;
using namespace h3_dev;

// Vectorized SnakeBeta in FP32: dst = u + inv_b * sin^2(a * u).
// Uses 3-part Cody-Waite reduction mod pi (no sign flip needed because sin^2(-x)=sin^2(x))
// and degree-11 Taylor polynomial on [-pi/2, pi/2] (max error < 6e-8).
__aicore__ inline void snakebeta_vec_f32(
    LocalTensor<float> dst, LocalTensor<float> u,
    float a, float inv_b, uint32_t n,
    LocalTensor<float> z, LocalTensor<float> kF,
    LocalTensor<float> r, LocalTensor<float> r2,
    LocalTensor<float> poly, LocalTensor<int32_t> kI32) {
    constexpr float INV_PI = 0.31830988618379067154f;
    constexpr float PI_1   = 3.140625f;
    constexpr float PI_2   = 9.67502593994140625e-4f;
    constexpr float PI_3   = 1.509957990978376432e-7f;

    Muls(z, u, a, n);
    PipeBarrier<PIPE_V>();
    Muls(kF, z, INV_PI, n);
    PipeBarrier<PIPE_V>();
    Maxs(kF, kF, -1.0e8f, n);
    PipeBarrier<PIPE_V>();
    Mins(kF, kF, 1.0e8f, n);
    PipeBarrier<PIPE_V>();
    Cast(kI32, kF, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_V>();
    Cast(kF, kI32, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();

    // r = ((z - k*PI_1) - k*PI_2) - k*PI_3  in [-pi/2, pi/2]
    Muls(poly, kF, -PI_1, n);
    PipeBarrier<PIPE_V>();
    Add(r, z, poly, n);
    PipeBarrier<PIPE_V>();
    Muls(poly, kF, -PI_2, n);
    PipeBarrier<PIPE_V>();
    Add(r, r, poly, n);
    PipeBarrier<PIPE_V>();
    Muls(poly, kF, -PI_3, n);
    PipeBarrier<PIPE_V>();
    Add(r, r, poly, n);
    PipeBarrier<PIPE_V>();

    Mul(r2, r, r, n);
    PipeBarrier<PIPE_V>();

    // Horner: p = ((((c5*r2 + c4)*r2 + c3)*r2 + c2)*r2 + c1)*r2 + 1
    Muls(poly, r2, -2.5052106798102614e-8f, n);
    PipeBarrier<PIPE_V>();
    Adds(poly, poly, 2.7557318844628753e-6f, n);
    PipeBarrier<PIPE_V>();
    Mul(poly, poly, r2, n);
    PipeBarrier<PIPE_V>();
    Adds(poly, poly, -1.9841270113829523e-4f, n);
    PipeBarrier<PIPE_V>();
    Mul(poly, poly, r2, n);
    PipeBarrier<PIPE_V>();
    Adds(poly, poly, 8.333333767950535e-3f, n);
    PipeBarrier<PIPE_V>();
    Mul(poly, poly, r2, n);
    PipeBarrier<PIPE_V>();
    Adds(poly, poly, -1.666666716337204e-1f, n);
    PipeBarrier<PIPE_V>();
    Mul(poly, poly, r2, n);
    PipeBarrier<PIPE_V>();
    Adds(poly, poly, 1.0f, n);
    PipeBarrier<PIPE_V>();

    Mul(poly, poly, r, n);      // sin(r)
    PipeBarrier<PIPE_V>();
    Mul(poly, poly, poly, n);   // sin^2(r)
    PipeBarrier<PIPE_V>();
    Muls(poly, poly, inv_b, n); // inv_b * sin^2(r)
    PipeBarrier<PIPE_V>();
    Add(dst, u, poly, n);       // u + inv_b * sin^2(a * u)
    PipeBarrier<PIPE_V>();
}

extern "C" __global__ __aicore__ void h3_audio_snakebeta_act1d_kernel(
    GM_ADDR x_gm, GM_ADDR alpha_gm, GM_ADDR beta_gm,
    GM_ADDR up_filt_gm, GM_ADDR dn_filt_gm, GM_ADDR y_gm,
    uint32_t B, uint32_t C, uint32_t L) {
    uint32_t cid = GetBlockIdx();
    uint32_t ncores = GetBlockNum();
    uint32_t total_ch = B * C;
    if (total_ch == 0 || L == 0) return;

    GlobalTensor<float> xG, alphaG, betaG, upG, dnG, yG;
    xG.SetGlobalBuffer((__gm__ float*)x_gm, (uint64_t)total_ch * L);
    alphaG.SetGlobalBuffer((__gm__ float*)alpha_gm, C);
    betaG.SetGlobalBuffer((__gm__ float*)beta_gm, C);
    upG.SetGlobalBuffer((__gm__ float*)up_filt_gm, 12U);
    dnG.SetGlobalBuffer((__gm__ float*)dn_filt_gm, 12U);
    yG.SetGlobalBuffer((__gm__ float*)y_gm, (uint64_t)total_ch * L);

    constexpr uint32_t TILE = 512U;
    constexpr uint32_t X_LEN = 528U;  // 8 left halo + 512 + 8 right halo
    constexpr uint32_t U_LEN = 520U;  // 4 left + 512 + 4 right (65 * 8)

    TPipe pipe;
    TBuf<TPosition::VECCALC> bX, bUPair, bSPair, bSFull, bY, bTap, bTmp;
    TBuf<TPosition::VECCALC> bZ, bKF, bR, bR2, bPoly, bKI32;
    TBuf<TPosition::VECCALC> bLinIdx, bStr2Idx, bInterIdx, bV8, bR8;

    pipe.InitBuffer(bX, X_LEN * sizeof(float));
    pipe.InitBuffer(bUPair, 2U * U_LEN * sizeof(float));
    pipe.InitBuffer(bSPair, 2U * U_LEN * sizeof(float));
    pipe.InitBuffer(bSFull, 2U * U_LEN * sizeof(float));
    pipe.InitBuffer(bY, TILE * sizeof(float));
    pipe.InitBuffer(bTap, U_LEN * sizeof(float));
    pipe.InitBuffer(bTmp, U_LEN * sizeof(float));
    pipe.InitBuffer(bZ, U_LEN * sizeof(float));
    pipe.InitBuffer(bKF, U_LEN * sizeof(float));
    pipe.InitBuffer(bR, U_LEN * sizeof(float));
    pipe.InitBuffer(bR2, U_LEN * sizeof(float));
    pipe.InitBuffer(bPoly, U_LEN * sizeof(float));
    pipe.InitBuffer(bKI32, U_LEN * sizeof(int32_t));
    pipe.InitBuffer(bLinIdx, U_LEN * sizeof(uint32_t));
    pipe.InitBuffer(bStr2Idx, TILE * sizeof(uint32_t));
    pipe.InitBuffer(bInterIdx, 2U * U_LEN * sizeof(uint32_t));
    pipe.InitBuffer(bV8, 8U * sizeof(float));
    pipe.InitBuffer(bR8, 8U * sizeof(float));

    LocalTensor<float> xBuf = bX.Get<float>();
    LocalTensor<float> uPair = bUPair.Get<float>();
    LocalTensor<float> sPair = bSPair.Get<float>();
    LocalTensor<float> sFull = bSFull.Get<float>();
    LocalTensor<float> yBuf = bY.Get<float>();
    LocalTensor<float> tap = bTap.Get<float>();
    LocalTensor<float> tmp = bTmp.Get<float>();
    LocalTensor<float> zBuf = bZ.Get<float>();
    LocalTensor<float> kFBuf = bKF.Get<float>();
    LocalTensor<float> rBuf = bR.Get<float>();
    LocalTensor<float> r2Buf = bR2.Get<float>();
    LocalTensor<float> polyBuf = bPoly.Get<float>();
    LocalTensor<int32_t> kI32Buf = bKI32.Get<int32_t>();
    LocalTensor<uint32_t> linIdx = bLinIdx.Get<uint32_t>();
    LocalTensor<uint32_t> str2Idx = bStr2Idx.Get<uint32_t>();
    LocalTensor<uint32_t> interIdx = bInterIdx.Get<uint32_t>();
    LocalTensor<float> v8 = bV8.Get<float>();
    LocalTensor<float> r8 = bR8.Get<float>();

    LocalTensor<float> uEven = uPair[0];
    LocalTensor<float> uOdd  = uPair[U_LEN];
    LocalTensor<float> sEven = sPair[0];
    LocalTensor<float> sOdd  = sPair[U_LEN];

    // Precompute Gather byte offset tables once per core
    for (uint32_t i = 0; i < U_LEN; ++i) {
        linIdx.SetValue(i, i * 4U);
        interIdx.SetValue(2U * i, i * 4U);
        interIdx.SetValue(2U * i + 1U, (U_LEN + i) * 4U);
    }
    for (uint32_t i = 0; i < TILE; ++i) {
        str2Idx.SetValue(i, (2U * i) * 4U);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);

    // Load 12-tap filters into scalar registers
    float w_even[6];
    float w_odd[6];
    float dn_f[12];
    for (uint32_t j = 0; j < 6U; ++j) {
        w_even[j] = 2.0f * upG.GetValue(2U * j + 1U);
        w_odd[j]  = 2.0f * upG.GetValue(2U * j);
    }
    for (uint32_t k = 0; k < 12U; ++k) {
        dn_f[k] = dnG.GetValue(k);
    }

    for (uint32_t bc = cid; bc < total_ch; bc += ncores) {
        uint32_t c = bc % C;
        float a = exp_scalar_f32(alphaG.GetValue(c), v8, r8);
        float b = exp_scalar_f32(betaG.GetValue(c), v8, r8);
        float inv_b = 1.0f / (b + 1.0e-9f);
        uint64_t ch_off = (uint64_t)bc * L;

        for (uint32_t m0 = 0; m0 < L; m0 += TILE) {
            uint32_t cnt = L - m0;
            if (cnt > TILE) cnt = TILE;

            // Load xBuf[0..527] representing x[clamp(m0 - 8 + i, 0, L - 1)]
            if (m0 >= 8U && (m0 + TILE + 8U) <= L && ((ch_off + m0 - 8U) % 8U == 0U)) {
                DataCopy(xBuf, xG[ch_off + m0 - 8U], X_LEN);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            } else {
                for (uint32_t i = 0; i < X_LEN; ++i) {
                    int64_t gidx = (int64_t)m0 - 8 + (int64_t)i;
                    if (gidx < 0) gidx = 0;
                    if (gidx >= (int64_t)L) gidx = (int64_t)L - 1;
                    xBuf.SetValue(i, xG.GetValue(ch_off + (uint64_t)gidx));
                }
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
            }

            // UpSample1d polyphase 6-tap FIR for uEven and uOdd (U_LEN = 520)
            Duplicate(uEven, 0.0f, U_LEN);
            Duplicate(uOdd, 0.0f, U_LEN);
            PipeBarrier<PIPE_V>();

            for (uint32_t j = 0; j < 6U; ++j) {
                uint32_t sh_even = (6U - j) * 4U;
                Gather(tap, xBuf, linIdx, sh_even, U_LEN);
                PipeBarrier<PIPE_V>();
                Muls(tmp, tap, w_even[j], U_LEN);
                PipeBarrier<PIPE_V>();
                Add(uEven, uEven, tmp, U_LEN);
                PipeBarrier<PIPE_V>();

                uint32_t sh_odd = (7U - j) * 4U;
                Gather(tap, xBuf, linIdx, sh_odd, U_LEN);
                PipeBarrier<PIPE_V>();
                Muls(tmp, tap, w_odd[j], U_LEN);
                PipeBarrier<PIPE_V>();
                Add(uOdd, uOdd, tmp, U_LEN);
                PipeBarrier<PIPE_V>();
            }

            // SnakeBeta on uEven and uOdd
            snakebeta_vec_f32(sEven, uEven, a, inv_b, U_LEN, zBuf, kFBuf, rBuf, r2Buf, polyBuf, kI32Buf);
            snakebeta_vec_f32(sOdd,  uOdd,  a, inv_b, U_LEN, zBuf, kFBuf, rBuf, r2Buf, polyBuf, kI32Buf);

            // Interleave [sEven, sOdd] -> sFull[0..1039], where sFull[k] = s[2*(m0 - 4) + k]
            Gather(sFull, sPair, interIdx, 0, 2U * U_LEN);
            PipeBarrier<PIPE_V>();

            // Exact replicate boundary padding in s-space for DownSample1d
            if (m0 == 0U || (m0 + cnt) == L) {
                SetFlag<HardEvent::V_S>(EVENT_ID4);
                WaitFlag<HardEvent::V_S>(EVENT_ID4);
                if (m0 == 0U) {
                    float s0 = sFull.GetValue(8U);
                    for (uint32_t k = 0; k < 8U; ++k) sFull.SetValue(k, s0);
                }
                if ((m0 + cnt) == L) {
                    uint32_t k_last = 8U + 2U * cnt - 1U;
                    float sL = sFull.GetValue(k_last);
                    for (uint32_t k = 1U; k <= 8U && (k_last + k) < 2U * U_LEN; ++k) {
                        sFull.SetValue(k_last + k, sL);
                    }
                }
                SetFlag<HardEvent::S_V>(EVENT_ID4);
                WaitFlag<HardEvent::S_V>(EVENT_ID4);
            }

            // DownSample1d 12-tap FIR: y[m_rel] = sum_{k=0..11} dn_f[k] * sFull[2*m_rel + 3 + k]
            Duplicate(yBuf, 0.0f, TILE);
            PipeBarrier<PIPE_V>();
            for (uint32_t k = 0; k < 12U; ++k) {
                Gather(tap, sFull, str2Idx, (3U + k) * 4U, TILE);
                PipeBarrier<PIPE_V>();
                Muls(tmp, tap, dn_f[k], TILE);
                PipeBarrier<PIPE_V>();
                Add(yBuf, yBuf, tmp, TILE);
                PipeBarrier<PIPE_V>();
            }

            // Write yBuf[0..cnt-1] to yG[ch_off + m0]
            uint32_t aligned_cnt = (cnt / 8U) * 8U;
            if (((ch_off + m0) % 8U == 0U) && aligned_cnt > 0U) {
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                DataCopy(yG[ch_off + m0], yBuf, aligned_cnt);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
                if (aligned_cnt < cnt) {
                    SetFlag<HardEvent::V_S>(EVENT_ID5);
                    WaitFlag<HardEvent::V_S>(EVENT_ID5);
                    for (uint32_t i = aligned_cnt; i < cnt; ++i) {
                        yG.SetValue(ch_off + m0 + i, yBuf.GetValue(i));
                    }
                    DataCacheCleanAndInvalid<float, CacheLine::ENTIRE_DATA_CACHE>(yG);
                }
            } else {
                SetFlag<HardEvent::V_S>(EVENT_ID5);
                WaitFlag<HardEvent::V_S>(EVENT_ID5);
                for (uint32_t i = 0; i < cnt; ++i) {
                    yG.SetValue(ch_off + m0 + i, yBuf.GetValue(i));
                }
                DataCacheCleanAndInvalid<float, CacheLine::ENTIRE_DATA_CACHE>(yG);
            }
        }
    }
}

#ifndef ASCENDC_CPU_DEBUG
namespace h3 {
void h3_audio_snakebeta_act1d(
    void* stream,
    const void* x_f32,
    const void* alpha_log_f32,
    const void* beta_log_f32,
    const void* up_filt_f32,
    const void* down_filt_f32,
    void* y_f32,
    uint32_t B,
    uint32_t C,
    uint32_t L,
    uint32_t block_dim) {
    if (B == 0 || C == 0 || L == 0) return;
    // If L is not 8-float aligned, use 1 core to prevent cross-channel GM cache-line sharing.
    uint32_t launch_dim = (L % 8U == 0U) ? block_dim : 1U;
    h3_audio_snakebeta_act1d_kernel<<<launch_dim, nullptr, stream>>>(
        (GM_ADDR)x_f32, (GM_ADDR)alpha_log_f32, (GM_ADDR)beta_log_f32,
        (GM_ADDR)up_filt_f32, (GM_ADDR)down_filt_f32, (GM_ADDR)y_f32,
        B, C, L);
}
} // namespace h3
#endif
