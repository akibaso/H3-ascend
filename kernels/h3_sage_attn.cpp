// K8: Custom Ascend C Cube SageAttention (INT8 Q@K^T @ 138.94 TOPS/die + FP16 P@V @ 69.47 TFLOPS/die)
// Target: Ascend 310P3 (dav-m200, 8 AI Cores/die, 256 KiB UB, 1 MiB L1, 64 KiB L0A/L0B, 256 KiB L0C)
//
// Features:
// - Stage 1 (h3_sage_quant_qk_bnsd): Smooth-K (K - mean(K) per head, softmax-invariant!) +
//   per-token symmetric INT8 quantization of Q and K -> (Q_i8, Q_scale*attn_scale), (K_i8, K_scale).
// - Stage 2 (h3_sage_attn_core_bnsd): Double-buffered async INT8 Cube Mmad (Q_i8 @ K_i8^T -> int32 L0C,
//   16x16x32 = 2x Cube peak + 2x less K HBM traffic) + exact per-row/per-col FP32 dequant +
//   FP32 online softmax (with P*4096 FP16 FTZ guard) + FP16 Cube Mmad (P @ V -> FP32 L0C).
// - 64-bit GM addressing (uint64_t): ZERO 65,536 sequence-length cap (unlocks 1080p/2K/15s!).
// - Optional block-sparse mask [H, ceil(Sq/64), ceil(Skv/128)] uint8 + causal + MHA/GQA.
// - Fixed head_dim = 128, BQ = 64, BK = 128.

#include "kernel_operator.h"
#include <cstdint>

using namespace AscendC;

namespace {

constexpr uint32_t SA_BQ   = 64;
constexpr uint32_t SA_BK   = 128;
constexpr uint32_t SA_D    = 128;
constexpr uint32_t SA_MB   = SA_BQ / 16;  // 4
constexpr uint32_t SA_NB   = SA_BK / 16;  // 8
constexpr uint32_t SA_DB   = SA_D / 16;   // 8  (FP16 32B blocks)
constexpr uint32_t SA_DB8  = SA_D / 32;   // 4  (INT8 32B blocks)
constexpr float    SA_LOG2E       = 1.4426950408889634f;
constexpr float    SA_LN2         = 0.6931471805599453f;
constexpr float    SA_LOG2_P_SCALE = 5.0f;  // 2^5 = 32.0
constexpr float    SA_LAZY_SLACK  = 3.5f;   // 32*2^3.5 = 362.0, 128*362 = 46340 < 65504 FP16 max

__aicore__ inline uint32_t sa_find_next_active_tile(
    __gm__ const uint8_t* mask_ptr, uint64_t mask_row_off,
    uint32_t start_kt, uint32_t max_kt, bool has_mask)
{
    if (!has_mask) return start_kt;
    for (uint32_t kt = start_kt; kt < max_kt; ++kt) {
        if (mask_ptr[mask_row_off + kt] != 0) return kt;
    }
    return max_kt;
}

__aicore__ inline void sa_zero_l1_i8(
    const LocalTensor<int8_t>& l1_dst,
    const LocalTensor<int8_t>& zeros_ub_4k,
    uint32_t n_chunks_4k)
{
    for (uint32_t c = 0; c < n_chunks_4k; ++c) {
        DataCopy(l1_dst[c * 4096U], zeros_ub_4k, 4096U);
    }
}

__aicore__ inline void sa_zero_l1_f16(
    const LocalTensor<half>& l1_dst,
    const LocalTensor<half>& zeros_ub_2k,
    uint32_t n_chunks_2k)
{
    for (uint32_t c = 0; c < n_chunks_2k; ++c) {
        DataCopy(l1_dst[c * 2048U], zeros_ub_2k, 2048U);
    }
}

// Direct GM -> L1 NZ [SA_DB8=4, SA_BK=128, 32] for INT8 K tile [cnt, 128]
__aicore__ inline void sa_load_k_i8_gm_to_l1(
    const LocalTensor<int8_t>& l1_dst,
    const GlobalTensor<int8_t>& srcG,
    uint64_t head_off, uint32_t b_start, uint32_t cnt)
{
    DataCopyParams cp((uint16_t)cnt, 1, (uint16_t)(SA_DB8 - 1), 0);
    const uint64_t base = head_off + (uint64_t)b_start * SA_D;
    for (uint32_t db = 0; db < SA_DB8; ++db) {
        DataCopy(l1_dst[db * SA_BK * 32U], srcG[base + db * 32U], cp);
    }
}

// Direct GM -> L1 NZ [SA_DB=8, SA_BK=128, 16] for FP16 V tile [cnt, 128]
__aicore__ inline void sa_load_v_f16_gm_to_l1(
    const LocalTensor<half>& l1_dst,
    const GlobalTensor<half>& srcG,
    uint64_t head_off, uint32_t b_start, uint32_t cnt)
{
    DataCopyParams cp((uint16_t)cnt, 1, (uint16_t)(SA_DB - 1), 0);
    const uint64_t base = head_off + (uint64_t)b_start * SA_D;
    for (uint32_t db = 0; db < SA_DB; ++db) {
        DataCopy(l1_dst[db * SA_BK * 16U], srcG[base + db * 16U], cp);
    }
}

// Quantize ub_f32 [64, 128] -> ub_i8 [64, 128] + ub_sc [64] (multiplied by extra_mul).
// Uses pure BlockReduceMax (safe on dav-m200, avoids WholeReduceMax 2-word packing).
__aicore__ inline void sa_quantize_64x128(
    const LocalTensor<float>& ub_f32,
    const LocalTensor<float>& ub_abs,
    const LocalTensor<float>& ub_red1,   // 512 floats
    const LocalTensor<float>& ub_red2,   // 64 floats
    const LocalTensor<float>& ub_sc,     // 64 floats
    const LocalTensor<half>&  ub_f16,    // 64*128 halfs
    const LocalTensor<int8_t>& ub_i8,    // 64*128 int8s
    uint32_t cnt, float extra_mul)
{
    const uint32_t elems = cnt * SA_D;
    if (cnt < 64U) {
        Duplicate(ub_f32[elems], 0.0f, (64U - cnt) * SA_D);
        PipeBarrier<PIPE_V>();
    }
    Abs(ub_abs, ub_f32, 64U * SA_D);
    PipeBarrier<PIPE_V>();
    // Fold [64, 128] -> [64, 64] (cols 0..63 vs cols 64..127, row stride = 16 blocks)
    Max(ub_abs[0], ub_abs[0], ub_abs[64], 64, 64, BinaryRepeatParams(1, 1, 1, 16, 16, 16));
    PipeBarrier<PIPE_V>();
    // 64 rows x 64 floats -> 64 rows x 8 floats = 512 floats
    BlockReduceMax<float>(ub_red1, ub_abs, 64, 64, 1, 1, 16);
    PipeBarrier<PIPE_V>();
    // 512 floats (8 repeats of 64) -> 64 floats (1 per row)
    BlockReduceMax<float>(ub_red2, ub_red1, 8, 64, 1, 1, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    for (uint32_t r = 0; r < cnt; ++r) {
        float amax = ub_red2.GetValue(r);
        if (amax < 1e-6f) amax = 1e-6f;
        ub_sc.SetValue(r, amax * (1.0f / 127.0f) * extra_mul);
        float inv = 127.0f / amax;
        Muls(ub_f32[r * SA_D], ub_f32[r * SA_D], inv, SA_D);
    }
    PipeBarrier<PIPE_V>();
    Cast(ub_f16, ub_f32, RoundMode::CAST_NONE, elems);
    PipeBarrier<PIPE_V>();
    Cast(ub_i8, ub_f16, RoundMode::CAST_ROUND, elems);
}

__aicore__ inline void sa_store_scales(
    GlobalTensor<float>& scG, uint64_t off,
    const LocalTensor<float>& ub_sc, uint32_t cnt)
{
    // Caller guarantees `off` is 8-float (32B) aligned and scG head stride is 8-float aligned.
    uint32_t aligned_up = (cnt + 7U) & ~7U;
    for (uint32_t i = cnt; i < aligned_up; ++i) {
        ub_sc.SetValue(i, 0.0f);
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
    DataCopy(scG[off], ub_sc, aligned_up);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
}

} // namespace

// ============================================================================
// Kernel 8A: Smooth-K + Per-Token Symmetric INT8 Quantization for Q and K
// ============================================================================
extern "C" __global__ __aicore__ void h3_sage_quant_qk_bnsd_kernel(
    GM_ADDR q_gm, GM_ADDR k_gm,
    GM_ADDR q_i8_gm, GM_ADDR q_sc_gm,
    GM_ADDR k_i8_gm, GM_ADDR k_sc_gm,
    uint32_t H, uint32_t H_kv, uint32_t Sq, uint32_t Skv,
    float attn_scale, uint32_t do_smooth_k)
{
    const uint32_t cid = GetBlockIdx();
    const uint32_t ncores = GetBlockNum();

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_f32, b_abs, b_f16, b_i8, b_misc;
    pipe.InitBuffer(b_f32,  64U * SA_D * sizeof(float)); // 32 KiB
    pipe.InitBuffer(b_abs,  64U * SA_D * sizeof(float)); // 32 KiB
    pipe.InitBuffer(b_f16,  64U * SA_D * sizeof(half));  // 16 KiB
    pipe.InitBuffer(b_i8,   64U * SA_D * sizeof(int8_t));//  8 KiB
    pipe.InitBuffer(b_misc, 1024U * sizeof(float));      //  4 KiB

    LocalTensor<float>  ub_f32  = b_f32.Get<float>();
    LocalTensor<float>  ub_abs  = b_abs.Get<float>();
    LocalTensor<half>   ub_f16  = b_f16.Get<half>();
    LocalTensor<int8_t> ub_i8   = b_i8.Get<int8_t>();
    LocalTensor<float>  ub_misc = b_misc.Get<float>();

    LocalTensor<float> ub_red1 = ub_misc[0];    // 512 floats
    LocalTensor<float> ub_red2 = ub_misc[512];  // 64 floats
    LocalTensor<float> ub_sc   = ub_misc[576];  // 64 floats
    LocalTensor<float> ub_mean = ub_misc[640];  // 128 floats

    const uint32_t Sq_sc_stride  = (Sq  + 7U) & ~7U;
    const uint32_t Skv_sc_stride = (Skv + 7U) & ~7U;
    GlobalTensor<half>   qG, kG;
    GlobalTensor<int8_t> qiG, kiG;
    GlobalTensor<float>  qscG, kscG;
    qG.SetGlobalBuffer((__gm__ half*)q_gm,       (uint64_t)H    * Sq  * SA_D);
    kG.SetGlobalBuffer((__gm__ half*)k_gm,       (uint64_t)H_kv * Skv * SA_D);
    qiG.SetGlobalBuffer((__gm__ int8_t*)q_i8_gm, (uint64_t)H    * Sq  * SA_D);
    kiG.SetGlobalBuffer((__gm__ int8_t*)k_i8_gm, (uint64_t)H_kv * Skv * SA_D);
    qscG.SetGlobalBuffer((__gm__ float*)q_sc_gm, (uint64_t)H    * Sq_sc_stride);
    kscG.SetGlobalBuffer((__gm__ float*)k_sc_gm, (uint64_t)H_kv * Skv_sc_stride);

    // ---- Phase 1: Smooth-K + Quantize K [H_kv, Skv, 128] ----
    for (uint32_t hk = cid; hk < H_kv; hk += ncores) {
        const uint64_t h_off = (uint64_t)hk * Skv * SA_D;
        const uint64_t s_off = (uint64_t)hk * Skv_sc_stride;

        if (do_smooth_k && Skv > 0U) {
            Duplicate(ub_mean, 0.0f, SA_D);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t r0 = 0; r0 < Skv; r0 += 64U) {
                uint32_t cnt = (r0 + 64U <= Skv) ? 64U : (Skv - r0);
                DataCopy(ub_f16, kG[h_off + (uint64_t)r0 * SA_D], cnt * SA_D);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                Cast(ub_f32, ub_f16, RoundMode::CAST_NONE, cnt * SA_D);
                PipeBarrier<PIPE_V>();
                if (cnt == 64U) {
                    Add(ub_f32[0], ub_f32[0], ub_f32[32U * SA_D], 32U * SA_D);
                    PipeBarrier<PIPE_V>();
                    Add(ub_f32[0], ub_f32[0], ub_f32[16U * SA_D], 16U * SA_D);
                    PipeBarrier<PIPE_V>();
                    Add(ub_f32[0], ub_f32[0], ub_f32[8U * SA_D],  8U * SA_D);
                    PipeBarrier<PIPE_V>();
                    Add(ub_f32[0], ub_f32[0], ub_f32[4U * SA_D],  4U * SA_D);
                    PipeBarrier<PIPE_V>();
                    Add(ub_f32[0], ub_f32[0], ub_f32[2U * SA_D],  2U * SA_D);
                    PipeBarrier<PIPE_V>();
                    Add(ub_f32[0], ub_f32[0], ub_f32[1U * SA_D],  1U * SA_D);
                    PipeBarrier<PIPE_V>();
                    Add(ub_mean, ub_mean, ub_f32[0], SA_D);
                } else {
                    for (uint32_t r = 0; r < cnt; ++r) {
                        Add(ub_mean, ub_mean, ub_f32[r * SA_D], SA_D);
                        PipeBarrier<PIPE_V>();
                    }
                }
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
            PipeBarrier<PIPE_V>();
            Muls(ub_mean, ub_mean, 1.0f / (float)(int32_t)Skv, SA_D);
            PipeBarrier<PIPE_V>();
        }

        for (uint32_t r0 = 0; r0 < Skv; r0 += 64U) {
            uint32_t cnt = (r0 + 64U <= Skv) ? 64U : (Skv - r0);
            DataCopy(ub_f16, kG[h_off + (uint64_t)r0 * SA_D], cnt * SA_D);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast(ub_f32, ub_f16, RoundMode::CAST_NONE, cnt * SA_D);
            PipeBarrier<PIPE_V>();
            if (do_smooth_k) {
                Sub(ub_f32[0],  ub_f32[0],  ub_mean[0],  64, (uint8_t)cnt, BinaryRepeatParams(1, 1, 1, 16, 16, 0));
                Sub(ub_f32[64], ub_f32[64], ub_mean[64], 64, (uint8_t)cnt, BinaryRepeatParams(1, 1, 1, 16, 16, 0));
                PipeBarrier<PIPE_V>();
            }
            sa_quantize_64x128(ub_f32, ub_abs, ub_red1, ub_red2, ub_sc, ub_f16, ub_i8, cnt, 1.0f);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(kiG[h_off + (uint64_t)r0 * SA_D], ub_i8, cnt * SA_D);
            sa_store_scales(kscG, s_off + r0, ub_sc, cnt);
            PipeBarrier<PIPE_ALL>();
        }
    }

    // ---- Phase 2: Quantize Q [H, Sq, 128] (absorbs attn_scale * log2(e) into q_scale) ----
    const float attn_scale_log2 = attn_scale * SA_LOG2E;
    for (uint32_t h = cid; h < H; h += ncores) {
        const uint64_t h_off = (uint64_t)h * Sq * SA_D;
        const uint64_t s_off = (uint64_t)h * Sq_sc_stride;
        for (uint32_t r0 = 0; r0 < Sq; r0 += 64U) {
            uint32_t cnt = (r0 + 64U <= Sq) ? 64U : (Sq - r0);
            DataCopy(ub_f16, qG[h_off + (uint64_t)r0 * SA_D], cnt * SA_D);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast(ub_f32, ub_f16, RoundMode::CAST_NONE, cnt * SA_D);
            PipeBarrier<PIPE_V>();
            sa_quantize_64x128(ub_f32, ub_abs, ub_red1, ub_red2, ub_sc, ub_f16, ub_i8, cnt, attn_scale_log2);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(qiG[h_off + (uint64_t)r0 * SA_D], ub_i8, cnt * SA_D);
            sa_store_scales(qscG, s_off + r0, ub_sc, cnt);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// ============================================================================
// Kernel 8B: INT8 Cube Q@K^T + FP16 Cube P@V FlashAttention Core
// ============================================================================
extern "C" __global__ __aicore__ void h3_sage_attn_core_bnsd_kernel(
    GM_ADDR q_i8_gm, GM_ADDR q_sc_gm,
    GM_ADDR k_i8_gm, GM_ADDR k_sc_gm,
    GM_ADDR v_gm, GM_ADDR block_mask_gm, GM_ADDR out_gm,
    uint32_t H, uint32_t H_kv, uint32_t Sq, uint32_t Skv,
    uint32_t causal, uint32_t has_mask_u32)
{
    const uint32_t cid = GetBlockIdx();
    const uint32_t ncores = GetBlockNum();
    const uint32_t n_q_tiles = (Sq  + SA_BQ - 1U) / SA_BQ;
    const uint32_t n_k_tiles = (Skv + SA_BK - 1U) / SA_BK;
    const uint32_t total_tasks = H * n_q_tiles;
    const uint32_t gqa_group = (H_kv > 0U && H >= H_kv) ? (H / H_kv) : 1U;
    const bool is_causal = (causal != 0U);
    const bool has_mask  = (has_mask_u32 != 0U);
    __gm__ const uint8_t* mask_ptr = reinterpret_cast<__gm__ const uint8_t*>(block_mask_gm);

    TPipe pipe;

    // L1 buffers (~120 KiB / 1 MiB)
    TBuf<TPosition::A1> l1_q_buf, l1_p_buf;
    TBuf<TPosition::B1> l1_k_buf0, l1_k_buf1, l1_v_buf0, l1_v_buf1;
    pipe.InitBuffer(l1_q_buf,  SA_BQ * SA_D * sizeof(int8_t));   //  8 KiB
    pipe.InitBuffer(l1_p_buf,  SA_BQ * SA_D * sizeof(half));     // 16 KiB
    pipe.InitBuffer(l1_k_buf0, SA_BK * SA_D * sizeof(int8_t));   // 16 KiB
    pipe.InitBuffer(l1_k_buf1, SA_BK * SA_D * sizeof(int8_t));   // 16 KiB
    pipe.InitBuffer(l1_v_buf0, SA_BK * SA_D * sizeof(half));     // 32 KiB
    pipe.InitBuffer(l1_v_buf1, SA_BK * SA_D * sizeof(half));     // 32 KiB

    // L0A (24 KiB / 64 KiB), L0B (48 KiB / 64 KiB), L0C (64 KiB / 256 KiB)
    TBuf<TPosition::A2> l0a_q_buf, l0a_p_buf;
    TBuf<TPosition::B2> l0b_k_buf, l0b_v_buf;
    TBuf<TPosition::CO1> l0c_s_buf, l0c_o_buf;
    pipe.InitBuffer(l0a_q_buf, SA_BQ * SA_D * sizeof(int8_t));   //  8 KiB
    pipe.InitBuffer(l0a_p_buf, SA_BQ * SA_D * sizeof(half));     // 16 KiB
    pipe.InitBuffer(l0b_k_buf, SA_BK * SA_D * sizeof(int8_t));   // 16 KiB
    pipe.InitBuffer(l0b_v_buf, SA_BK * SA_D * sizeof(half));     // 32 KiB
    pipe.InitBuffer(l0c_s_buf, SA_BQ * SA_BK * sizeof(int32_t)); // 32 KiB
    pipe.InitBuffer(l0c_o_buf, SA_BQ * SA_D  * sizeof(float));   // 32 KiB

    // UB buffers (~136 KiB / 256 KiB)
    TBuf<TPosition::VECCALC> ub_s_buf, ub_si32_buf, ub_oacc_buf, ub_pf16_buf, ub_tmp_buf;
    pipe.InitBuffer(ub_s_buf,    SA_BQ * SA_BK * sizeof(float));   // 32 KiB
    pipe.InitBuffer(ub_si32_buf, SA_BQ * SA_BK * sizeof(int32_t)); // 32 KiB (also reused for pv_f32!)
    pipe.InitBuffer(ub_oacc_buf, SA_BQ * SA_D  * sizeof(float));   // 32 KiB
    pipe.InitBuffer(ub_pf16_buf, SA_BQ * SA_D  * sizeof(half));    // 16 KiB
    pipe.InitBuffer(ub_tmp_buf,  6144U * sizeof(float));           // 24 KiB

    LocalTensor<int8_t>  l1_q    = l1_q_buf.Get<int8_t>();
    LocalTensor<half>    l1_p    = l1_p_buf.Get<half>();
    LocalTensor<int8_t>  l1_k[2] = {l1_k_buf0.Get<int8_t>(), l1_k_buf1.Get<int8_t>()};
    LocalTensor<half>    l1_v[2] = {l1_v_buf0.Get<half>(),   l1_v_buf1.Get<half>()};
    LocalTensor<int8_t>  l0a_q   = l0a_q_buf.Get<int8_t>();
    LocalTensor<half>    l0a_p   = l0a_p_buf.Get<half>();
    LocalTensor<int8_t>  l0b_k   = l0b_k_buf.Get<int8_t>();
    LocalTensor<half>    l0b_v   = l0b_v_buf.Get<half>();
    LocalTensor<int32_t> l0c_s   = l0c_s_buf.Get<int32_t>();
    LocalTensor<float>   l0c_o   = l0c_o_buf.Get<float>();

    LocalTensor<float>   ub_s      = ub_s_buf.Get<float>();
    LocalTensor<int16_t> ub_n_i16  = ub_s_buf.Get<int16_t>();          // [0..8191] alias after Cast->ub_p_f16
    LocalTensor<half>    ub_f_f16  = ub_s_buf.Get<half>()[SA_BQ * SA_BK]; // [8192..16383] alias
    LocalTensor<int32_t> ub_s_i32  = ub_si32_buf.Get<int32_t>();
    LocalTensor<float>   ub_pv_f32 = ub_si32_buf.Get<float>(); // safe alias: dead before P@V
    LocalTensor<float>   ub_o_acc  = ub_oacc_buf.Get<float>();
    LocalTensor<half>    ub_p_f16  = ub_pf16_buf.Get<half>();
    LocalTensor<float>   tmp_all   = ub_tmp_buf.Get<float>();

    LocalTensor<float>   tmp1024     = tmp_all[0];     // 1024 floats
    LocalTensor<half>    tmp1024_f16 = tmp_all.ReinterpretCast<half>()[0];
    LocalTensor<float>   row64_16    = tmp_all[1024];  // 1024 floats
    LocalTensor<half>    row64_16_h  = tmp_all.ReinterpretCast<half>()[2048];
    LocalTensor<float>   q_sc_64x16  = tmp_all[2048];  // 1024 floats
    LocalTensor<float>   m_old       = tmp_all[3072];  // 64
    LocalTensor<float>   l_old       = tmp_all[3136];  // 64
    LocalTensor<float>   m_blk       = tmp_all[3200];  // 64
    LocalTensor<float>   m_new       = tmp_all[3264];  // 64
    LocalTensor<float>   m_diff      = tmp_all[3328];  // 64
    LocalTensor<float>   alpha       = tmp_all[3392];  // 64
    LocalTensor<float>   l_blk       = tmp_all[3456];  // 64
    LocalTensor<float>   inv_l       = tmp_all[3520];  // 64
    LocalTensor<float>   ub_q_sc     = tmp_all[3584];  // 64
    LocalTensor<float>   ub_k_sc     = tmp_all[3648];  // 128
    LocalTensor<float>   m_shift     = tmp_all[3776];  // 64
    LocalTensor<half>    l_blk_h     = tmp_all.ReinterpretCast<half>()[3840 * 2U]; // 64 halfs
    LocalTensor<half>    zeros_f16   = tmp_all[4096].ReinterpretCast<half>();   // 2048 halfs (4 KiB)
    LocalTensor<int8_t>  zeros_i8    = tmp_all[4096].ReinterpretCast<int8_t>(); // 4096 int8s (4 KiB)

    Duplicate(zeros_f16, (half)0.0f, 2048U);
    PipeBarrier<PIPE_ALL>();

    const uint32_t Sq_sc_stride  = (Sq  + 7U) & ~7U;
    const uint32_t Skv_sc_stride = (Skv + 7U) & ~7U;
    GlobalTensor<int8_t> qiG, kiG;
    GlobalTensor<float>  qscG, kscG;
    GlobalTensor<half>   vG, oG;
    qiG.SetGlobalBuffer((__gm__ int8_t*)q_i8_gm, (uint64_t)H    * Sq  * SA_D);
    qscG.SetGlobalBuffer((__gm__ float*)q_sc_gm, (uint64_t)H    * Sq_sc_stride);
    kiG.SetGlobalBuffer((__gm__ int8_t*)k_i8_gm, (uint64_t)H_kv * Skv * SA_D);
    kscG.SetGlobalBuffer((__gm__ float*)k_sc_gm, (uint64_t)H_kv * Skv_sc_stride);
    vG.SetGlobalBuffer((__gm__ half*)v_gm,       (uint64_t)H_kv * Skv * SA_D);
    oG.SetGlobalBuffer((__gm__ half*)out_gm,     (uint64_t)H    * Sq  * SA_D);

    MmadParams mm_qk;
    mm_qk.m = SA_BQ; mm_qk.n = SA_BK; mm_qk.k = SA_D;
    mm_qk.isBias = false; mm_qk.cmatrixInitVal = true;

    MmadParams mm_pv_init;
    mm_pv_init.m = SA_BQ; mm_pv_init.n = SA_D; mm_pv_init.k = SA_BK;
    mm_pv_init.isBias = false; mm_pv_init.cmatrixInitVal = true;

    MmadParams mm_pv_acc;
    mm_pv_acc.m = SA_BQ; mm_pv_acc.n = SA_D; mm_pv_acc.k = SA_BK;
    mm_pv_acc.isBias = false; mm_pv_acc.cmatrixInitVal = false;

    DataCopyParams cp_l0c_to_ub(1, 32, 0, 0); // 32 fractals (16x16x4B = 1 KiB each = 32 KiB)
    DataCopyEnhancedParams enh_mat;
    enh_mat.blockMode = BlockMode::BLOCK_MODE_MATRIX;

    for (uint32_t task = cid; task < total_tasks; task += ncores) {
        const uint32_t h  = task / n_q_tiles;
        const uint32_t qt = task % n_q_tiles;
        const uint32_t h_kv = h / gqa_group;
        const uint32_t q_start = qt * SA_BQ;
        const uint32_t q_cnt = (q_start + SA_BQ <= Sq) ? SA_BQ : (Sq - q_start);
        const uint64_t head_off_q = (uint64_t)h * Sq * SA_D;
        const uint64_t head_off_k = (uint64_t)h_kv * Skv * SA_D;
        const uint64_t sc_off_q = (uint64_t)h * Sq_sc_stride + q_start;

        uint32_t max_kt = n_k_tiles;
        if (is_causal) {
            const uint32_t max_k_pos = q_start + q_cnt;
            uint32_t c_kt = (max_k_pos + SA_BK - 1U) / SA_BK;
            if (c_kt < max_kt) max_kt = c_kt;
        }

        const uint64_t mask_row_off = has_mask
            ? ((uint64_t)h * n_q_tiles + qt) * n_k_tiles
            : 0ULL;

        uint32_t cur_kt = sa_find_next_active_tile(mask_ptr, mask_row_off, 0, max_kt, has_mask);
        if (cur_kt >= max_kt) {
            Duplicate(ub_p_f16, (half)0.0f, SA_BQ * SA_D);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyParams cp_out((uint16_t)q_cnt, 1, 0, (uint16_t)(SA_DB - 1));
            const uint64_t obase = head_off_q + (uint64_t)q_start * SA_D;
            for (uint32_t db = 0; db < SA_DB; ++db) {
                DataCopy(oG[obase + db * 16U], ub_p_f16[db * SA_BQ * 16U], cp_out);
            }
            PipeBarrier<PIPE_ALL>();
            continue;
        }

        // Load q_scale[q_start .. q_start + q_cnt - 1] via 32B-aligned DataCopy (zero scalar GM hazard!)
        {
            uint32_t q_al = (q_cnt + 7U) & ~7U;
            if (q_al < SA_BQ) {
                Duplicate(ub_q_sc, 0.0f, SA_BQ);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }
            DataCopy(ub_q_sc, qscG[sc_off_q], q_al);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        Brcb(q_sc_64x16[0], ub_q_sc, 8, BrcbRepeatParams(2, 16));
        Brcb(q_sc_64x16[8], ub_q_sc, 8, BrcbRepeatParams(2, 16));
        PipeBarrier<PIPE_V>();

        // Load Q_i8 tile [q_cnt, 128] GM -> L1 NZ [4, 64, 32] -> L0A zZ [4, 4, 16, 32]
        if (q_cnt < SA_BQ) {
            sa_zero_l1_i8(l1_q, zeros_i8, 2);
            PipeBarrier<PIPE_ALL>();
        }
        {
            DataCopyParams cp_q((uint16_t)q_cnt, 1, (uint16_t)(SA_DB8 - 1), 0);
            const uint64_t qbase = head_off_q + (uint64_t)q_start * SA_D;
            for (uint32_t db = 0; db < SA_DB8; ++db) {
                DataCopy(l1_q[db * SA_BQ * 32U], qiG[qbase + db * 32U], cp_q);
            }
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
        for (uint32_t mb = 0; mb < SA_MB; ++mb) {
            LoadData(l0a_q[mb * SA_DB8 * 512U], l1_q[mb * 512U],
                     LoadData2DParams(0, SA_DB8, SA_MB, 0, 0, false, 0));
        }

        // Initialize online softmax state
        Duplicate(m_old, -30000.0f, SA_BQ);
        Duplicate(l_old, 0.0f,      SA_BQ);
        Duplicate(ub_o_acc, 0.0f,   SA_BQ * SA_D);
        bool l0c_o_dirty = false;

        // Pre-zero L1 K/V if last tile is partial
        if ((Skv % SA_BK) != 0U) {
            sa_zero_l1_i8(l1_k[0], zeros_i8, 4);
            sa_zero_l1_i8(l1_k[1], zeros_i8, 4);
            sa_zero_l1_f16(l1_v[0], zeros_f16, 8);
            sa_zero_l1_f16(l1_v[1], zeros_f16, 8);
            PipeBarrier<PIPE_ALL>();
        }

        // Prefetch K_i8[cur_kt] and V_f16[cur_kt] into slot 0
        {
            const uint32_t b0 = cur_kt * SA_BK;
            const uint32_t cnt0 = (b0 + SA_BK <= Skv) ? SA_BK : (Skv - b0);
            sa_load_k_i8_gm_to_l1(l1_k[0], kiG, head_off_k, b0, cnt0);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            sa_load_v_f16_gm_to_l1(l1_v[0], vG, head_off_k, b0, cnt0);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        }

        uint32_t nxt_kt = sa_find_next_active_tile(mask_ptr, mask_row_off, cur_kt + 1U, max_kt, has_mask);
        uint32_t ti = 0;

        while (cur_kt < max_kt) {
            const uint32_t sl = ti & 1U;
            const uint32_t nx = sl ^ 1U;
            const event_t ev_k_sl = (sl == 0U) ? EVENT_ID0 : EVENT_ID1;
            const event_t ev_v_sl = (sl == 0U) ? EVENT_ID2 : EVENT_ID3;
            const event_t ev_k_nx = (nx == 0U) ? EVENT_ID0 : EVENT_ID1;
            const event_t ev_v_nx = (nx == 0U) ? EVENT_ID2 : EVENT_ID3;

            const bool has_next  = (nxt_kt < max_kt);
            const uint32_t nxt2_kt = has_next
                ? sa_find_next_active_tile(mask_ptr, mask_row_off, nxt_kt + 1U, max_kt, has_mask)
                : max_kt;
            const bool has_next2 = (nxt2_kt < max_kt);

            const uint32_t b_start = cur_kt * SA_BK;
            const uint32_t cnt = (b_start + SA_BK <= Skv) ? SA_BK : (Skv - b_start);

            // 1. Load K_i8[cur] L1 -> L0B_K (16 KiB, 32 fractals) and launch INT8 Cube Q_i8 @ K_i8^T -> L0C_S (int32)
            WaitFlag<HardEvent::MTE2_MTE1>(ev_k_sl);
            if (ti > 0) {
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            }
            LoadData(l0b_k, l1_k[sl], LoadData2DParams(0, 32, 1, 0, 0, false, 0));
            if (has_next2) {
                SetFlag<HardEvent::MTE1_MTE2>(ev_k_sl);
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            if (ti > 0) {
                WaitFlag<HardEvent::V_M>(EVENT_ID0);
            }
            Mmad(l0c_s, l0a_q, l0b_k, mm_qk);
            if (has_next) {
                SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            }
            SetFlag<HardEvent::M_V>(EVENT_ID0);

            // 2. Prefetch K_i8[nxt] -> L1[nx] on MTE2 while Cube computes INT8 Q@K^T
            if (has_next) {
                if (ti >= 1) {
                    WaitFlag<HardEvent::MTE1_MTE2>(ev_k_nx);
                }
                const uint32_t nb_start = nxt_kt * SA_BK;
                const uint32_t ncnt = (nb_start + SA_BK <= Skv) ? SA_BK : (Skv - nb_start);
                sa_load_k_i8_gm_to_l1(l1_k[nx], kiG, head_off_k, nb_start, ncnt);
                SetFlag<HardEvent::MTE2_MTE1>(ev_k_nx);
            }

            // 3. Load V_f16[cur] L1 -> L0B_V (transposed fractals, overlaps with Cube Q@K^T!)
            WaitFlag<HardEvent::MTE2_MTE1>(ev_v_sl);
            if (ti > 0) {
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
            }
            for (uint32_t kb = 0; kb < SA_NB; ++kb) {
                LoadData(l0b_v[kb * SA_DB * 256U], l1_v[sl][kb * 256U],
                         LoadData2DParams(0, SA_DB, SA_NB, 0, 0, true, 0));
            }
            if (has_next2) {
                SetFlag<HardEvent::MTE1_MTE2>(ev_v_sl);
            }

            // 4. Prefetch V_f16[nxt] -> L1[nx] on MTE2
            if (has_next) {
                if (ti >= 1) {
                    WaitFlag<HardEvent::MTE1_MTE2>(ev_v_nx);
                }
                const uint32_t nb_start = nxt_kt * SA_BK;
                const uint32_t ncnt = (nb_start + SA_BK <= Skv) ? SA_BK : (Skv - nb_start);
                sa_load_v_f16_gm_to_l1(l1_v[nx], vG, head_off_k, nb_start, ncnt);
                SetFlag<HardEvent::MTE2_MTE1>(ev_v_nx);
            }

            // 5. Load k_scale[b_start .. b_start + cnt - 1] via 32B-aligned DataCopy (zero scalar GM hazard!)
            const uint64_t sc_off_k = (uint64_t)h_kv * Skv_sc_stride + b_start;
            {
                uint32_t k_al = (cnt + 7U) & ~7U;
                if (k_al < SA_BK) {
                    Duplicate(ub_k_sc, 0.0f, SA_BK);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                }
                DataCopy(ub_k_sc, kscG[sc_off_k], k_al);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }

            // 6. Copy S_i32 from L0C -> UB, cast to FP32, dequantize by (q_scale*attn_scale) * k_scale
            WaitFlag<HardEvent::M_V>(EVENT_ID0);
            DataCopy(ub_s_i32, l0c_s, cp_l0c_to_ub, enh_mat);
            if (has_next) {
                SetFlag<HardEvent::V_M>(EVENT_ID0);
            }
            PipeBarrier<PIPE_V>();
            Cast(ub_s, ub_s_i32, RoundMode::CAST_NONE, SA_BQ * SA_BK);
            PipeBarrier<PIPE_V>();

            for (uint32_t nb = 0; nb < SA_NB; ++nb) {
                Mul(ub_s[nb * 1024U], ub_s[nb * 1024U], q_sc_64x16, 1024U);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t nb = 0; nb < SA_NB; ++nb) {
                Mul(ub_s[nb * 1024U], ub_s[nb * 1024U], ub_k_sc[nb * 16U],
                    16, SA_BQ, BinaryRepeatParams(1, 1, 1, 2, 2, 0));
            }
            PipeBarrier<PIPE_V>();

            // Tail and causal masking
            const bool need_tail = (cnt < SA_BK);
            const bool need_causal_tile = is_causal && (b_start + SA_BK > q_start);
            if (need_tail || need_causal_tile) {
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                for (uint32_t nb = 0; nb < SA_NB; ++nb) {
                    const uint32_t c_base = nb * 16U;
                    if (!need_causal_tile && c_base + 16U <= cnt) continue;
                    for (uint32_t r = 0; r < SA_BQ; ++r) {
                        const uint32_t q_pos = q_start + r;
                        for (uint32_t c0 = 0; c0 < 16U; ++c0) {
                            const uint32_t c = c_base + c0;
                            if (c >= cnt || (need_causal_tile && (b_start + c > q_pos))) {
                                ub_s.SetValue(nb * 1024U + r * 16U + c0, -32000.0f);
                            }
                        }
                    }
                }
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
            }

            // 7. Cast S -> FP16, 128-wide FP16 Max + Lazy L0C softmax + ZERO-vexp fast 2^y
            Cast(ub_p_f16, ub_s, RoundMode::CAST_NONE, SA_BQ * SA_BK);
            PipeBarrier<PIPE_V>();

            Max(tmp1024_f16, ub_p_f16[0 * 1024U], ub_p_f16[1 * 1024U], 1024U);
            Max(row64_16_h,  ub_p_f16[2 * 1024U], ub_p_f16[3 * 1024U], 1024U);
            PipeBarrier<PIPE_V>();
            Max(tmp1024_f16, tmp1024_f16,         row64_16_h,          1024U);
            Max(row64_16_h,  ub_p_f16[4 * 1024U], ub_p_f16[5 * 1024U], 1024U);
            PipeBarrier<PIPE_V>();
            Max(tmp1024_f16, tmp1024_f16,         row64_16_h,          1024U);
            Max(row64_16_h,  ub_p_f16[6 * 1024U], ub_p_f16[7 * 1024U], 1024U);
            PipeBarrier<PIPE_V>();
            Max(tmp1024_f16, tmp1024_f16,         row64_16_h,          1024U);
            PipeBarrier<PIPE_V>();
            BlockReduceMax<half>(l_blk_h, tmp1024_f16, 8, 128, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Cast(m_blk, l_blk_h, RoundMode::CAST_NONE, SA_BQ);
            PipeBarrier<PIPE_V>();

            bool need_update = false;
            if (ti == 0U) {
                Max(m_old, m_old, m_blk, SA_BQ);
                PipeBarrier<PIPE_V>();
                Adds(m_shift, m_old, -SA_LOG2_P_SCALE, SA_BQ);
                PipeBarrier<PIPE_V>();
            } else {
                Sub(m_diff, m_blk, m_old, SA_BQ);
                PipeBarrier<PIPE_V>();
                BlockReduceMax<float>(l_blk, m_diff, 1, 64, 1, 1, 8);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                float max_excess = -1e30f;
                for (uint32_t i = 0; i < 8U; ++i) {
                    float v = l_blk.GetValue(i);
                    if (v > max_excess) max_excess = v;
                }
                need_update = (max_excess > SA_LAZY_SLACK);
                if (need_update) {
                    Max(m_new, m_old, m_blk, SA_BQ);
                    PipeBarrier<PIPE_V>();
                    Sub(m_diff, m_old, m_new, SA_BQ);
                    Adds(m_shift, m_new, -SA_LOG2_P_SCALE, SA_BQ);
                    PipeBarrier<PIPE_V>();
                    Muls(m_diff, m_diff, SA_LN2, SA_BQ);
                    PipeBarrier<PIPE_V>();
                    Exp(alpha, m_diff, SA_BQ);
                    DataCopy(m_old, m_new, SA_BQ);
                    PipeBarrier<PIPE_V>();
                    Mul(l_old, l_old, alpha, SA_BQ);
                } else {
                    Adds(m_shift, m_old, -SA_LOG2_P_SCALE, SA_BQ);
                    PipeBarrier<PIPE_V>();
                }
            }

            Brcb(row64_16[0], m_shift, 8, BrcbRepeatParams(2, 16));
            Brcb(row64_16[8], m_shift, 8, BrcbRepeatParams(2, 16));
            PipeBarrier<PIPE_V>();
            Cast(row64_16_h, row64_16, RoundMode::CAST_NONE, 1024U);
            PipeBarrier<PIPE_V>();

            for (uint32_t nb = 0; nb < SA_NB; ++nb) {
                Sub(ub_p_f16[nb * 1024U], ub_p_f16[nb * 1024U], row64_16_h, 1024U);
            }
            PipeBarrier<PIPE_V>();

            // ZERO-vexp pure 128-wide ALU IEEE-754 FP16 2^y (uses free ub_s alias!)
            Maxs(ub_p_f16, ub_p_f16, (half)-15.0f, SA_BQ * SA_BK);
            PipeBarrier<PIPE_V>();
            Cast(ub_n_i16, ub_p_f16, RoundMode::CAST_RINT, SA_BQ * SA_BK);
            PipeBarrier<PIPE_V>();
            Cast(ub_f_f16, ub_n_i16, RoundMode::CAST_NONE, SA_BQ * SA_BK);
            Adds(ub_n_i16, ub_n_i16, (int16_t)15, SA_BQ * SA_BK);
            PipeBarrier<PIPE_V>();
            Sub(ub_f_f16, ub_p_f16, ub_f_f16, SA_BQ * SA_BK);
            Muls(ub_n_i16, ub_n_i16, (int16_t)1024, SA_BQ * SA_BK);
            PipeBarrier<PIPE_V>();
            Muls(ub_p_f16, ub_f_f16, (half)0.05580f, SA_BQ * SA_BK);
            PipeBarrier<PIPE_V>();
            Adds(ub_p_f16, ub_p_f16, (half)0.24023f, SA_BQ * SA_BK);
            PipeBarrier<PIPE_V>();
            Mul(ub_p_f16, ub_p_f16, ub_f_f16, SA_BQ * SA_BK);
            PipeBarrier<PIPE_V>();
            Adds(ub_p_f16, ub_p_f16, (half)0.69315f, SA_BQ * SA_BK);
            PipeBarrier<PIPE_V>();
            Mul(ub_p_f16, ub_p_f16, ub_f_f16, SA_BQ * SA_BK);
            PipeBarrier<PIPE_V>();
            Adds(ub_p_f16, ub_p_f16, (half)1.0f, SA_BQ * SA_BK);
            PipeBarrier<PIPE_V>();
            Mul(ub_p_f16, ub_p_f16, ub_n_i16.ReinterpretCast<half>(), SA_BQ * SA_BK);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            PipeBarrier<PIPE_V>();

            // Overlap MTE3 ub_p_f16 -> l1_p with Vector FP16 row sum!
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(l1_p, ub_p_f16, SA_BQ * SA_BK);
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);

            Add(tmp1024_f16, ub_p_f16[0 * 1024U], ub_p_f16[1 * 1024U], 1024U);
            Add(row64_16_h,  ub_p_f16[2 * 1024U], ub_p_f16[3 * 1024U], 1024U);
            PipeBarrier<PIPE_V>();
            Add(tmp1024_f16, tmp1024_f16,         row64_16_h,          1024U);
            Add(row64_16_h,  ub_p_f16[4 * 1024U], ub_p_f16[5 * 1024U], 1024U);
            PipeBarrier<PIPE_V>();
            Add(tmp1024_f16, tmp1024_f16,         row64_16_h,          1024U);
            Add(row64_16_h,  ub_p_f16[6 * 1024U], ub_p_f16[7 * 1024U], 1024U);
            PipeBarrier<PIPE_V>();
            Add(tmp1024_f16, tmp1024_f16,         row64_16_h,          1024U);
            PipeBarrier<PIPE_V>();
            BlockReduceSum<half>(l_blk_h, tmp1024_f16, 8, 128, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Cast(l_blk, l_blk_h, RoundMode::CAST_NONE, SA_BQ);
            PipeBarrier<PIPE_V>();
            Add(l_old, l_old, l_blk, SA_BQ);

            // Rare flush path (only when m_blk exceeded m_old + 3.5):
            // drain l0c_o -> ub_o_acc and rescale by alpha BEFORE overwriting l0c_o.
            if (need_update) {
                if (l0c_o_dirty) {
                    SetFlag<HardEvent::M_V>(EVENT_ID1);
                    WaitFlag<HardEvent::M_V>(EVENT_ID1);
                    DataCopy(ub_pv_f32, l0c_o, cp_l0c_to_ub, enh_mat);
                    SetFlag<HardEvent::V_M>(EVENT_ID1);
                    PipeBarrier<PIPE_V>();
                    Add(ub_o_acc, ub_o_acc, ub_pv_f32, SA_BQ * SA_D);
                    PipeBarrier<PIPE_V>();
                }
                Brcb(row64_16[0], alpha, 8, BrcbRepeatParams(2, 16));
                Brcb(row64_16[8], alpha, 8, BrcbRepeatParams(2, 16));
                PipeBarrier<PIPE_V>();
                for (uint32_t db = 0; db < SA_DB; ++db) {
                    Mul(ub_o_acc[db * 1024U], ub_o_acc[db * 1024U], row64_16, 1024U);
                }
                PipeBarrier<PIPE_V>();
            }

            // 8. Load L1_P -> L0A_P and launch FP16 Cube P @ V -> L0C_O (direct L0C accumulate when !need_update!)
            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
            for (uint32_t mb = 0; mb < SA_MB; ++mb) {
                LoadData(l0a_p[mb * SA_NB * 256U], l1_p[mb * 256U],
                         LoadData2DParams(0, SA_NB, SA_MB, 0, 0, false, 0));
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID1);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID1);
            if (need_update && l0c_o_dirty) {
                WaitFlag<HardEvent::V_M>(EVENT_ID1);
                l0c_o_dirty = false;
            }
            if (l0c_o_dirty) {
                Mmad(l0c_o, l0a_p, l0b_v, mm_pv_acc);
            } else {
                Mmad(l0c_o, l0a_p, l0b_v, mm_pv_init);
                l0c_o_dirty = true;
            }
            if (has_next) {
                SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
            }

            cur_kt = nxt_kt;
            nxt_kt = nxt2_kt;
            ++ti;
        }

        // Epilogue: flush final l0c_o -> ub_o_acc, divide by l_old, cast FP16, store to GM
        if (l0c_o_dirty) {
            SetFlag<HardEvent::M_V>(EVENT_ID1);
            WaitFlag<HardEvent::M_V>(EVENT_ID1);
            DataCopy(ub_pv_f32, l0c_o, cp_l0c_to_ub, enh_mat);
            PipeBarrier<PIPE_V>();
            Add(ub_o_acc, ub_o_acc, ub_pv_f32, SA_BQ * SA_D);
            PipeBarrier<PIPE_V>();
        }
        Maxs(l_old, l_old, 1.0e-30f, SA_BQ);
        PipeBarrier<PIPE_V>();
        Duplicate(inv_l, 1.0f, SA_BQ);
        PipeBarrier<PIPE_V>();
        Div(inv_l, inv_l, l_old, SA_BQ);
        PipeBarrier<PIPE_V>();

        Brcb(row64_16[0], inv_l, 8, BrcbRepeatParams(2, 16));
        Brcb(row64_16[8], inv_l, 8, BrcbRepeatParams(2, 16));
        PipeBarrier<PIPE_V>();
        for (uint32_t db = 0; db < SA_DB; ++db) {
            Mul(ub_o_acc[db * 1024U], ub_o_acc[db * 1024U], row64_16, 1024U);
        }
        PipeBarrier<PIPE_V>();
        Cast(ub_p_f16, ub_o_acc, RoundMode::CAST_NONE, SA_BQ * SA_D);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

        DataCopyParams cp_out((uint16_t)q_cnt, 1, 0, (uint16_t)(SA_DB - 1));
        const uint64_t obase = head_off_q + (uint64_t)q_start * SA_D;
        for (uint32_t db = 0; db < SA_DB; ++db) {
            DataCopy(oG[obase + db * 16U], ub_p_f16[db * SA_BQ * 16U], cp_out);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

#ifndef ASCENDC_CPU_DEBUG
namespace h3 {

uint64_t h3_sage_attn_workspace_bytes(uint32_t H, uint32_t H_kv, uint32_t Sq, uint32_t Skv) {
    auto align64 = [](uint64_t n) -> uint64_t { return (n + 63ULL) & ~63ULL; };
    uint64_t Sq_sc  = (Sq  + 7ULL) & ~7ULL;
    uint64_t Skv_sc = (Skv + 7ULL) & ~7ULL;
    return align64((uint64_t)H    * Sq  * 128ULL) +
           align64((uint64_t)H_kv * Skv * 128ULL) +
           align64((uint64_t)H    * Sq_sc  * 4ULL) +
           align64((uint64_t)H_kv * Skv_sc * 4ULL);
}

void h3_sage_attn_bnsd(
    void* stream,
    const void* q_bnsd_f16,
    const void* k_bnsd_f16,
    const void* v_bnsd_f16,
    void* o_bnsd_f16,
    void* workspace,
    uint32_t H,
    uint32_t H_kv,
    uint32_t Sq,
    uint32_t Skv,
    uint32_t Dh,
    float scale,
    bool is_causal,
    const void* block_mask_u8,
    bool do_smooth_k,
    uint32_t block_dim)
{
    if (H == 0 || H_kv == 0 || Sq == 0 || Skv == 0 || Dh != 128U || !workspace) return;
    auto align64 = [](uint64_t n) -> uint64_t { return (n + 63ULL) & ~63ULL; };
    uint64_t Sq_sc = (Sq + 7ULL) & ~7ULL;
    uint8_t* base = static_cast<uint8_t*>(workspace);
    uint64_t off = 0;
    void* q_i8 = base + off; off += align64((uint64_t)H    * Sq  * 128ULL);
    void* k_i8 = base + off; off += align64((uint64_t)H_kv * Skv * 128ULL);
    void* q_sc = base + off; off += align64((uint64_t)H    * Sq_sc * 4ULL);
    void* k_sc = base + off;

    uint32_t q_blocks = (H > H_kv ? H : H_kv);
    if (q_blocks > block_dim) q_blocks = block_dim;
    h3_sage_quant_qk_bnsd_kernel<<<q_blocks, nullptr, stream>>>(
        (GM_ADDR)q_bnsd_f16, (GM_ADDR)k_bnsd_f16,
        (GM_ADDR)q_i8, (GM_ADDR)q_sc,
        (GM_ADDR)k_i8, (GM_ADDR)k_sc,
        H, H_kv, Sq, Skv, scale, do_smooth_k ? 1U : 0U);

    uint32_t total_tasks = H * ((Sq + SA_BQ - 1U) / SA_BQ);
    uint32_t blocks = (total_tasks < block_dim) ? total_tasks : block_dim;
    uint32_t has_mask_u32 = (block_mask_u8 != nullptr) ? 1U : 0U;
    h3_sage_attn_core_bnsd_kernel<<<blocks, nullptr, stream>>>(
        (GM_ADDR)q_i8, (GM_ADDR)q_sc,
        (GM_ADDR)k_i8, (GM_ADDR)k_sc,
        (GM_ADDR)v_bnsd_f16, (GM_ADDR)block_mask_u8, (GM_ADDR)o_bnsd_f16,
        H, H_kv, Sq, Skv, is_causal ? 1U : 0U, has_mask_u32);
}

} // namespace h3
#endif
