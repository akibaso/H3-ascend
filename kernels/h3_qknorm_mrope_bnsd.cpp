#include "h3_kernel_common.h"
#include "h3_kernels.h"

using namespace AscendC;
using namespace h3_dev;

__aicore__ inline void k3_process_qk_tile(
    LocalTensor<half>& bufH, uint32_t cnt, uint32_t H, uint32_t Dh, uint32_t HD,
    uint32_t rot_half, uint32_t use_w, uint32_t has_rope, float eps, float inv_Dh,
    uint32_t h_pad64, uint8_t dh_rep_f32, uint8_t rot_rep_f32,
    LocalTensor<float>& wF, LocalTensor<float>& csBuf,
    LocalTensor<float>& qF, LocalTensor<float>& sqF,
    LocalTensor<float>& t1, LocalTensor<float>& t2,
    LocalTensor<float>& msBuf, LocalTensor<float>& invBuf, LocalTensor<float>& tmpH) {
    for (uint32_t i = 0; i < cnt; ++i) {
        LocalTensor<half> tokH = bufH[i * HD];
        Cast(qF, tokH, RoundMode::CAST_NONE, HD);
        PipeBarrier<PIPE_V>();

        // 1. 100% VECTORIZED ALL-HEADS RMSNorm (ZERO V_S, ZERO S_V, ZERO SCALAR LOOP!)
        Mul(sqF, qF, qF, HD);
        PipeBarrier<PIPE_V>();

        if (Dh == 128U && H <= 64U) {
            // Sum [0..63] + [64..127] across ALL H heads in 1 instruction!
            BinaryRepeatParams p128(1, 1, 1, 16, 16, 16);
            Add(sqF[0], sqF[0], sqF[64], 64, (uint8_t)H, p128);
            PipeBarrier<PIPE_V>();
            // WholeReduceSum 64 floats per head with srcRepStride=16 -> msBuf[0..H-1] in 1 instruction!
            WholeReduceSum<float>(msBuf, sqF[0], 64, H, 1, 1, 16);
            PipeBarrier<PIPE_V>();
            Muls(msBuf, msBuf, inv_Dh, h_pad64);
            PipeBarrier<PIPE_V>();
            Adds(msBuf, msBuf, eps, h_pad64);
            PipeBarrier<PIPE_V>();
            rsqrt_refined(invBuf, msBuf, tmpH, h_pad64);
            // Brcb: broadcast invBuf[h] -> 8 floats at sqF[h*8 .. h*8+7] in 1 instruction!
            Brcb(sqF, invBuf, (uint8_t)(h_pad64 / 8U), BrcbRepeatParams(1, 8));
            PipeBarrier<PIPE_V>();
            // Scale ALL H heads (both halves d0=0 and d0=64) in 2 instructions (src1BlkStride=0, src1RepStride=1)!
            BinaryRepeatParams sp(1, 1, 0, 16, 16, 1);
            Mul(qF[0],  qF[0],  sqF, 64, (uint8_t)H, sp);
            Mul(qF[64], qF[64], sqF, 64, (uint8_t)H, sp);
            PipeBarrier<PIPE_V>();
        } else {
            // Generic Dh fallback
            uint32_t vph = Dh / 64U;
            WholeReduceSum<float>(sqF, sqF, 64, HD / 64U, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (uint32_t h = 0; h < H; ++h) {
                float s = 0.0f;
                for (uint32_t v = 0; v < vph; ++v) s += sqF.GetValue(h * vph + v);
                msBuf.SetValue(h, s);
            }
            for (uint32_t h = H; h < h_pad64; ++h) msBuf.SetValue(h, 1.0f);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            Muls(msBuf, msBuf, inv_Dh, h_pad64);
            PipeBarrier<PIPE_V>();
            Adds(msBuf, msBuf, eps, h_pad64);
            PipeBarrier<PIPE_V>();
            rsqrt_refined(invBuf, msBuf, tmpH, h_pad64);
            Brcb(sqF, invBuf, (uint8_t)(h_pad64 / 8U), BrcbRepeatParams(1, 8));
            PipeBarrier<PIPE_V>();
            BinaryRepeatParams sp(1, 1, 0, dh_rep_f32, dh_rep_f32, 1);
            for (uint32_t d0 = 0; d0 < Dh; d0 += 64U) {
                Mul(qF[d0], qF[d0], sqF, 64, (uint8_t)H, sp);
            }
            PipeBarrier<PIPE_V>();
        }

        // 2. Per-head RMSNorm weight across ALL H heads in Dh/64 instructions!
        if (use_w) {
            BinaryRepeatParams wp(1, 1, 1, dh_rep_f32, dh_rep_f32, 0);
            for (uint32_t d0 = 0; d0 < Dh; d0 += 64U) {
                Mul(qF[d0], qF[d0], wF[d0], 64, (uint8_t)H, wp);
            }
            PipeBarrier<PIPE_V>();
        }

        // 3. Split-Half 3D mRoPE across ALL H heads in 6 instructions!
        if (has_rope) {
            LocalTensor<float> c = csBuf[i * 2U * rot_half];
            LocalTensor<float> s = csBuf[i * 2U * rot_half + rot_half];
            if (rot_half <= 64U && H <= 255U) {
                LocalTensor<float> t3 = sqF[0];
                LocalTensor<float> t4 = sqF[H * rot_half];
                BinaryRepeatParams mrp(1, 1, 1, rot_rep_f32, dh_rep_f32, 0);
                BinaryRepeatParams wbp(1, 1, 1, dh_rep_f32, rot_rep_f32, rot_rep_f32);
                Mul(t1, qF[0],        c, (uint8_t)rot_half, (uint8_t)H, mrp);
                Mul(t2, qF[rot_half], s, (uint8_t)rot_half, (uint8_t)H, mrp);
                Mul(t3, qF[rot_half], c, (uint8_t)rot_half, (uint8_t)H, mrp);
                Mul(t4, qF[0],        s, (uint8_t)rot_half, (uint8_t)H, mrp);
                PipeBarrier<PIPE_V>();
                Sub(qF[0],        t1, t2, (uint8_t)rot_half, (uint8_t)H, wbp);
                Add(qF[rot_half], t3, t4, (uint8_t)rot_half, (uint8_t)H, wbp);
                PipeBarrier<PIPE_V>();
            }
        }

        Cast(tokH, qF, RoundMode::CAST_NONE, HD);
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void k3_store_bnsd(
    GlobalTensor<half>& outG, LocalTensor<half>& bufH,
    uint32_t M, uint32_t H, uint32_t Dh, uint32_t t0, uint32_t cnt,
    uint16_t dh_blks_f16, uint16_t out_src_stride) {
    DataCopyParams p_out((uint16_t)cnt, dh_blks_f16, out_src_stride, 0);
    for (uint32_t h = 0; h < H; ++h) {
        DataCopy(outG[((uint64_t)h * M + t0) * Dh], bufH[h * Dh], p_out);
    }
}

extern "C" __global__ __aicore__ void h3_qknorm_mrope_bnsd_kernel(
    GM_ADDR qkv_gm, GM_ADDR qw_gm, GM_ADDR kw_gm, GM_ADDR cos_sin_gm,
    GM_ADDR q_out_gm, GM_ADDR k_out_gm, GM_ADDR v_out_gm,
    uint32_t M, uint32_t H, uint32_t Dh, uint32_t rot_half,
    uint32_t has_qw, uint32_t has_kw, uint32_t has_rope, float eps) {
    uint32_t cid = GetBlockIdx();
    uint32_t ncores = GetBlockNum();
    if (M == 0 || H == 0 || Dh == 0) return;

    uint32_t per = (M + ncores - 1U) / ncores;
    uint32_t t_start = cid * per;
    if (t_start >= M) return;
    uint32_t t_end = t_start + per;
    if (t_end > M) t_end = M;

    uint32_t HD = H * Dh;
    // Larger T_blk (6 for HD=7168 -> 2*86KB=172KB + 78KB work = 250KB; 8 for HD=5376 -> 2*86KB + 61KB = 233KB!)
    // Safe UB budget: 2*T_blk*HD*2B (tile0+tile1) + 2*HD*4B (qF+sqF) + 2*H*rot_half*4B (t1+t2) + 8KB misc <= 240KB
    uint32_t work_bytes = HD * 8U + H * rot_half * 8U + 8192U;
    uint32_t avail_io = (240U * 1024U > work_bytes) ? (240U * 1024U - work_bytes) : (HD * 4U);
    uint32_t T_blk = avail_io / (HD * 4U);
    if (T_blk > 8U) T_blk = 8U;
    if (T_blk < 1U) T_blk = 1U;

    GlobalTensor<half> qkvG, qwG, kwG, qOutG, kOutG, vOutG;
    GlobalTensor<float> csG;
    qkvG.SetGlobalBuffer((__gm__ half*)qkv_gm, (uint64_t)M * 3U * HD);
    if (has_qw) qwG.SetGlobalBuffer((__gm__ half*)qw_gm, Dh);
    if (has_kw) kwG.SetGlobalBuffer((__gm__ half*)kw_gm, Dh);
    if (has_rope) csG.SetGlobalBuffer((__gm__ float*)cos_sin_gm, (uint64_t)M * 2U * rot_half);
    qOutG.SetGlobalBuffer((__gm__ half*)q_out_gm, (uint64_t)H * M * Dh);
    kOutG.SetGlobalBuffer((__gm__ half*)k_out_gm, (uint64_t)H * M * Dh);
    vOutG.SetGlobalBuffer((__gm__ half*)v_out_gm, (uint64_t)H * M * Dh);

    TPipe pipe;
    uint32_t cs_elems = has_rope ? (T_blk * 2U * rot_half) : 16U;
    uint32_t rot_buf = (rot_half > 0U) ? (H * rot_half) : 8U;
    uint32_t h_pad64 = ((H + 63U) / 64U) * 64U;

    TBuf<TPosition::VECCALC> bTile0, bTile1, bQF, bSqF, bT1, bT2, bQwF, bKwF, bCs, bMs, bInv, bTmpH;
    pipe.InitBuffer(bTile0, T_blk * HD * sizeof(half));
    pipe.InitBuffer(bTile1, T_blk * HD * sizeof(half));
    pipe.InitBuffer(bQF,    HD * sizeof(float));
    pipe.InitBuffer(bSqF,   HD * sizeof(float));
    pipe.InitBuffer(bT1,    rot_buf * sizeof(float));
    pipe.InitBuffer(bT2,    rot_buf * sizeof(float));
    pipe.InitBuffer(bQwF,   Dh * sizeof(float));
    pipe.InitBuffer(bKwF,   Dh * sizeof(float));
    pipe.InitBuffer(bCs,    cs_elems * sizeof(float));
    pipe.InitBuffer(bMs,    h_pad64 * sizeof(float));
    pipe.InitBuffer(bInv,   h_pad64 * sizeof(float));
    pipe.InitBuffer(bTmpH,  h_pad64 * sizeof(float));

    LocalTensor<half>  tile[2] = {bTile0.Get<half>(), bTile1.Get<half>()};
    LocalTensor<float> qF      = bQF.Get<float>();
    LocalTensor<float> sqF     = bSqF.Get<float>();
    LocalTensor<float> t1      = bT1.Get<float>();
    LocalTensor<float> t2      = bT2.Get<float>();
    LocalTensor<float> qwF     = bQwF.Get<float>();
    LocalTensor<float> kwF     = bKwF.Get<float>();
    LocalTensor<float> csBuf   = bCs.Get<float>();
    LocalTensor<float> msBuf   = bMs.Get<float>();
    LocalTensor<float> invBuf  = bInv.Get<float>();
    LocalTensor<float> tmpH    = bTmpH.Get<float>();

    // Pre-fill padded tail of msBuf so rsqrt_refined never sees 0 in unused lanes
    Duplicate(msBuf, 1.0f, h_pad64);
    PipeBarrier<PIPE_V>();

    if (has_qw) {
        DataCopy(tile[0], qwG, Dh);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(qwF, tile[0], RoundMode::CAST_NONE, Dh);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    }
    if (has_kw) {
        DataCopy(tile[0], kwG, Dh);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(kwF, tile[0], RoundMode::CAST_NONE, Dh);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    }

    float inv_Dh = 1.0f / (float)(int32_t)Dh;
    uint16_t dh_blks_f16 = (uint16_t)(Dh / 16U);
    uint16_t hd_blks_f16 = (uint16_t)(HD / 16U);
    uint16_t qkv_stride_f16 = (uint16_t)(2U * HD / 16U);
    uint16_t out_src_stride = (uint16_t)((H - 1U) * dh_blks_f16);
    uint8_t  dh_rep_f32  = (uint8_t)(Dh / 8U);
    uint8_t  rot_rep_f32 = (uint8_t)(rot_half / 8U);

    bool mte3_active[2] = {false, false};

    for (uint32_t t0 = t_start; t0 < t_end; t0 += T_blk) {
        uint32_t cnt = t_end - t0;
        if (cnt > T_blk) cnt = T_blk;
        DataCopyParams p_in((uint16_t)cnt, hd_blks_f16, qkv_stride_f16, 0);

        if (has_rope) {
            DataCopy(csBuf, csG[(uint64_t)t0 * 2U * rot_half], cnt * 2U * rot_half);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
        }

        if (mte3_active[0]) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); mte3_active[0] = false; }
        DataCopy(tile[0], qkvG[(uint64_t)t0 * 3U * HD], p_in);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        if (mte3_active[1]) { WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1); mte3_active[1] = false; }
        DataCopy(tile[1], qkvG[(uint64_t)t0 * 3U * HD + HD], p_in);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        if (has_rope) WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        k3_process_qk_tile(tile[0], cnt, H, Dh, HD, rot_half, has_qw, has_rope, eps, inv_Dh,
                           h_pad64, dh_rep_f32, rot_rep_f32,
                           qwF, csBuf, qF, sqF, t1, t2, msBuf, invBuf, tmpH);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        k3_store_bnsd(qOutG, tile[0], M, H, Dh, t0, cnt, dh_blks_f16, out_src_stride);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        mte3_active[0] = true;

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        k3_process_qk_tile(tile[1], cnt, H, Dh, HD, rot_half, has_kw, has_rope, eps, inv_Dh,
                           h_pad64, dh_rep_f32, rot_rep_f32,
                           kwF, csBuf, qF, sqF, t1, t2, msBuf, invBuf, tmpH);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        k3_store_bnsd(kOutG, tile[1], M, H, Dh, t0, cnt, dh_blks_f16, out_src_stride);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        mte3_active[1] = true;

        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        mte3_active[0] = false;
        DataCopy(tile[0], qkvG[(uint64_t)t0 * 3U * HD + 2U * HD], p_in);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID2);
        k3_store_bnsd(vOutG, tile[0], M, H, Dh, t0, cnt, dh_blks_f16, out_src_stride);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        mte3_active[0] = true;
    }

    if (mte3_active[0]) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    if (mte3_active[1]) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

#ifndef ASCENDC_CPU_DEBUG
namespace h3 {
void h3_qknorm_mrope_bnsd(
    void* stream, const void* qkv_f16, const void* q_norm_w_f16,
    const void* k_norm_w_f16, const void* cos_sin_f32,
    void* q_bnsd_f16, void* k_bnsd_f16, void* v_bnsd_f16,
    uint32_t M, uint32_t H, uint32_t Dh, uint32_t rot_half,
    float eps, uint32_t block_dim) {
    if (M == 0 || H == 0 || Dh == 0) return;
    uint32_t has_rope = (cos_sin_f32 != nullptr && rot_half > 0) ? 1U : 0U;
    h3_qknorm_mrope_bnsd_kernel<<<block_dim, nullptr, stream>>>(
        (GM_ADDR)qkv_f16, (GM_ADDR)q_norm_w_f16, (GM_ADDR)k_norm_w_f16, (GM_ADDR)cos_sin_f32,
        (GM_ADDR)q_bnsd_f16, (GM_ADDR)k_bnsd_f16, (GM_ADDR)v_bnsd_f16,
        M, H, Dh, rot_half,
        q_norm_w_f16 != nullptr ? 1U : 0U,
        k_norm_w_f16 != nullptr ? 1U : 0U,
        has_rope, eps);
}
} // namespace h3
#endif
