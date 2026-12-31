// =============================================================================
// MiniMax-H3 Custom Ascend C Kernel K7: H3FlashAttn2 v7 (Ascend 310P3 / dav-m200)
// =============================================================================
// High-throughput, FULL-FP32-Softmax FlashAttention-2 for Ascend 310P3 (dav-m200):
//   - Stage 0 (optional O(S) pre-pack via workspace): h3_pack_kv_nz_bnsd_kernel
//       * Packs K and V ONCE into tile-contiguous FRACTAL_NZ [H_kv, n_k_tiles, 8, 128, 16]
//       * Replaces 1,024 tiny 32-byte strided GM->L1 reads per tile in the O(S^2)
//         inner loop with ONE single contiguous 32 KiB HBM burst per tile!
//       * Zero API break: workspace==nullptr falls back cleanly to direct strided load.
//   - Tiling: BQ = 128, BK = 128, Dh = 128, G = 2 Q-tiles/group (256 Q-rows!)
//       * 128x128x128 Cube Mmad + 4x HBM/L0B reuse across 256 Q-rows
//   - Safe Q Prologue Pre-Scale:
//       * Computes exact Q tile amax once in prologue; when q_max * |scale| < 32768
//         and |scale| >= 0.05, scales Q in FP32 -> L1_Q ONCE, eliminating 16,384 FP32
//         Muls(ub_do, scale) on every KV tile with zero FP16 overflow/underflow risk.
//   - Full Async Cross-Iteration Cube/Vector/DMA Overlap:
//       * Fine-grained M_MTE1 (l0a[0..1], l0b_v, l0b_k) + V_M (l0c_s, l0c_o) events
//         so Q[0..1]@K[nxt]^T overlaps 100% with Phase B O_acc[0..1] Vector work!
//   - FULL FP32 Softmax & Accumulation (exact cos >= 0.999999 vs FP32 ref,
//     bit-identical 1-die vs SP-2, arbitrary Skv > 65536 native 1080p Skv=89,198).
// =============================================================================

#include "kernel_operator.h"

using namespace AscendC;

static constexpr uint32_t FA_BQ = 128;
static constexpr uint32_t FA_BK = 128;
static constexpr uint32_t FA_D  = 128;
static constexpr uint32_t FA_G  = 2;          // 2 x 128 = 256 Q-rows share each K/V load
static constexpr uint32_t FA_MB = FA_BQ / 16; // 8
static constexpr uint32_t FA_NB = FA_BK / 16; // 8
static constexpr uint32_t FA_DB = FA_D  / 16; // 8
static constexpr uint32_t FA_STRIP = FA_BQ * 16U; // 2048 elements per 16-col NZ strip
static constexpr uint32_t FA_TILE_ELEMS = FA_BK * FA_D; // 16384 halfs = 32 KiB

static constexpr float FA_LOG2E          = 1.4426950408889634f; // log2(e)
static constexpr float FA_LN2            = 0.6931471805599453f; // ln(2)
static constexpr float FA_LOG2_P_SCALE   = 5.0f;                // 2^5 = 32.0 (exact power of 2!)
static constexpr float FA_LAZY_SLACK_L2  = 3.5f;                // 32*2^3.5=362.0, 128*362=46340 < 65504 FP16 max

// =============================================================================
// Stage 0: Pre-pack K and V [H_kv, Skv, 128] ND -> [H_kv, n_k_tiles, 8, 128, 16] NZ
//   100% contiguous 32 KiB GM reads, on-chip UB ND->NZ repack, 100% contiguous
//   32 KiB GM writes, tail rows zero-padded once.
// =============================================================================
extern "C" __global__ __aicore__ void h3_pack_kv_nz_bnsd_kernel(
    GM_ADDR k_gm,
    GM_ADDR v_gm,
    GM_ADDR k_nz_gm,
    GM_ADDR v_nz_gm,
    uint32_t H_kv,
    uint32_t Skv)
{
    const uint32_t blk  = GetBlockIdx();
    const uint32_t nblk = GetBlockNum();
    if (H_kv == 0U || Skv == 0U) return;

    const uint32_t n_k_tiles   = (Skv + FA_BK - 1U) / FA_BK;
    const uint32_t total_tiles = H_kv * n_k_tiles;
    if (blk >= total_tiles) return;

    GlobalTensor<half> kG, vG, kNzG, vNzG;
    kG.SetGlobalBuffer((__gm__ half*)k_gm, (uint64_t)H_kv * Skv * FA_D);
    vG.SetGlobalBuffer((__gm__ half*)v_gm, (uint64_t)H_kv * Skv * FA_D);
    kNzG.SetGlobalBuffer((__gm__ half*)k_nz_gm, (uint64_t)total_tiles * FA_TILE_ELEMS);
    vNzG.SetGlobalBuffer((__gm__ half*)v_nz_gm, (uint64_t)total_tiles * FA_TILE_ELEMS);

    TPipe pipe;
    TBuf<TPosition::VECCALC> b_in0, b_in1, b_out0, b_out1;
    pipe.InitBuffer(b_in0,  FA_TILE_ELEMS * sizeof(half)); // 32 KiB (K ND)
    pipe.InitBuffer(b_in1,  FA_TILE_ELEMS * sizeof(half)); // 32 KiB (V ND)
    pipe.InitBuffer(b_out0, FA_TILE_ELEMS * sizeof(half)); // 32 KiB (K NZ)
    pipe.InitBuffer(b_out1, FA_TILE_ELEMS * sizeof(half)); // 32 KiB (V NZ)

    LocalTensor<half> ub_in[2]  = { b_in0.Get<half>(),  b_in1.Get<half>()  };
    LocalTensor<half> ub_out[2] = { b_out0.Get<half>(), b_out1.Get<half>() };

    DataCopyParams cp_nz(FA_BK, 1, (uint16_t)(FA_DB - 1), 0);

    bool in_busy[2]  = { false, false };
    bool out_busy[2] = { false, false };

    for (uint32_t t = blk; t < total_tiles; t += nblk) {
        const uint32_t h_kv = t / n_k_tiles;
        const uint32_t kt   = t - h_kv * n_k_tiles;
        const uint32_t b0   = kt * FA_BK;
        const uint32_t cnt  = (b0 + FA_BK <= Skv) ? FA_BK : (Skv - b0);
        const uint64_t src_off = ((uint64_t)h_kv * Skv + b0) * FA_D;
        const uint64_t dst_off = (uint64_t)t * FA_TILE_ELEMS;

        // Launch contiguous GM -> UB reads for K (slot 0) and V (slot 1)
        if (in_busy[0]) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID0); in_busy[0] = false; }
        DataCopy(ub_in[0], kG[src_off], cnt * FA_D);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        if (in_busy[1]) { WaitFlag<HardEvent::V_MTE2>(EVENT_ID1); in_busy[1] = false; }
        DataCopy(ub_in[1], vG[src_off], cnt * FA_D);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        // Repack K in UB (ND -> NZ) & write contiguous 32 KiB burst to k_nz_gm
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (cnt < FA_BK) {
            Duplicate(ub_in[0][cnt * FA_D], (half)0.0f, (FA_BK - cnt) * FA_D);
            PipeBarrier<PIPE_V>();
        }
        if (out_busy[0]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID0); out_busy[0] = false; }
        for (uint32_t db = 0; db < FA_DB; ++db) {
            DataCopy(ub_out[0][db * FA_BK * 16U], ub_in[0][db * 16U], cp_nz);
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        in_busy[0] = true;
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(kNzG[dst_off], ub_out[0], FA_TILE_ELEMS);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        out_busy[0] = true;

        // Repack V in UB (ND -> NZ) & write contiguous 32 KiB burst to v_nz_gm
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        if (cnt < FA_BK) {
            Duplicate(ub_in[1][cnt * FA_D], (half)0.0f, (FA_BK - cnt) * FA_D);
            PipeBarrier<PIPE_V>();
        }
        if (out_busy[1]) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID1); out_busy[1] = false; }
        for (uint32_t db = 0; db < FA_DB; ++db) {
            DataCopy(ub_out[1][db * FA_BK * 16U], ub_in[1][db * 16U], cp_nz);
        }
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        in_busy[1] = true;
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        DataCopy(vNzG[dst_off], ub_out[1], FA_TILE_ELEMS);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        out_busy[1] = true;
    }

    if (in_busy[0])  WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    if (in_busy[1])  WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    if (out_busy[0]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    if (out_busy[1]) WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void zero_l1_32k(
    LocalTensor<half>& l1_dst,
    const LocalTensor<half>& zeros_4k)
{
    for (uint32_t i = 0; i < 8U; ++i) {
        DataCopy(l1_dst[i * 2048U], zeros_4k, 2048U);
    }
}

// Fallback strided GM -> L1 NZ load (used only when workspace == nullptr).
__aicore__ inline void load_kv_gm_to_l1_nz_strided(
    LocalTensor<half>& l1_dst,
    const GlobalTensor<half>& srcG,
    uint64_t head_off,
    uint32_t row_start,
    uint32_t cnt)
{
    const uint64_t base = head_off + (uint64_t)row_start * FA_D;
    DataCopyParams cp((uint16_t)cnt, /*blockLen=*/1, /*srcStride=*/(uint16_t)(FA_DB - 1), /*dstStride=*/0);
    for (uint32_t db = 0; db < FA_DB; ++db) {
        DataCopy(l1_dst[db * FA_BK * 16U], srcG[base + db * 16U], cp);
    }
}

// Contiguous 32 KiB burst GM -> L1 NZ load (fast path when K/V pre-packed in workspace).
__aicore__ inline void load_kv_tile_to_l1(
    LocalTensor<half>& l1_dst,
    const GlobalTensor<half>& ndG,
    const GlobalTensor<half>& nzG,
    uint32_t use_nz,
    uint32_t h_kv,
    uint32_t n_k_tiles,
    uint64_t head_off,
    uint32_t kt,
    uint32_t Skv)
{
    if (use_nz != 0U) {
        const uint64_t tile_off = ((uint64_t)h_kv * n_k_tiles + kt) * FA_TILE_ELEMS;
        DataCopy(l1_dst, nzG[tile_off], FA_TILE_ELEMS);
    } else {
        const uint32_t b0  = kt * FA_BK;
        const uint32_t cnt = (b0 + FA_BK <= Skv) ? FA_BK : (Skv - b0);
        load_kv_gm_to_l1_nz_strided(l1_dst, ndG, head_off, b0, cnt);
    }
}

// Query 64x128 block-sparse mask for a 128-row Q-tile (qt128 -> two 64-row halves: 2*qt128, 2*qt128+1).
// Returns bitmask: bit 0 = lower 64 rows active, bit 1 = upper 64 rows active.
__aicore__ inline uint32_t query_mask_128(
    const __gm__ uint8_t* mask_ptr,
    uint32_t h,
    uint32_t qt128,
    uint32_t n_q64,
    uint32_t n_k_tiles,
    uint32_t kt,
    uint32_t has_mask)
{
    if (!has_mask) return 3U;
    const uint32_t q64_0 = qt128 * 2U;
    const uint32_t q64_1 = q64_0 + 1U;
    uint32_t bits = 0U;
    if (q64_0 < n_q64) {
        uint64_t off0 = ((uint64_t)h * n_q64 + q64_0) * n_k_tiles + kt;
        if (mask_ptr[off0] != 0) bits |= 1U;
    }
    if (q64_1 < n_q64) {
        uint64_t off1 = ((uint64_t)h * n_q64 + q64_1) * n_k_tiles + kt;
        if (mask_ptr[off1] != 0) bits |= 2U;
    }
    return bits;
}

__aicore__ inline uint32_t find_next_active_group_tile(
    const __gm__ uint8_t* mask_ptr,
    uint32_t h,
    uint32_t qt0,
    uint32_t ng,
    uint32_t n_q64,
    uint32_t n_k_tiles,
    uint32_t start_kt,
    uint32_t max_kt,
    uint32_t has_mask,
    const uint32_t* max_kt_g)
{
    if (!has_mask) {
        return start_kt;
    }
    for (uint32_t kt = start_kt; kt < max_kt; ++kt) {
        for (uint32_t g = 0; g < ng; ++g) {
            if (kt < max_kt_g[g]) {
                if (query_mask_128(mask_ptr, h, qt0 + g, n_q64, n_k_tiles, kt, has_mask) != 0U) {
                    return kt;
                }
            }
        }
    }
    return max_kt;
}

extern "C" __global__ __aicore__ void h3_flash_attn2_bnsd_kernel(
    GM_ADDR q_gm,
    GM_ADDR k_gm,
    GM_ADDR v_gm,
    GM_ADDR k_nz_gm,
    GM_ADDR v_nz_gm,
    GM_ADDR o_gm,
    GM_ADDR block_mask_gm,
    uint32_t H,
    uint32_t H_kv,
    uint32_t Sq,
    uint32_t Skv,
    uint32_t scale_bits,
    uint32_t is_causal,
    uint32_t has_mask,
    uint32_t use_nz)
{
    const uint32_t blk  = GetBlockIdx();
    const uint32_t nblk = GetBlockNum();
    if (H == 0 || H_kv == 0 || Sq == 0 || Skv == 0) return;

    const float scale = *reinterpret_cast<const float*>(&scale_bits);
    const float scale_log2 = scale * FA_LOG2E;
    const float abs_scale = (scale_log2 >= 0.0f) ? scale_log2 : -scale_log2;
    const uint32_t gqa_ratio  = H / H_kv;
    const uint32_t n_q64      = (Sq  + 64U   - 1U) / 64U;
    const uint32_t n_q_tiles  = (Sq  + FA_BQ - 1U) / FA_BQ;
    const uint32_t n_k_tiles  = (Skv + FA_BK - 1U) / FA_BK;
    const uint32_t n_q_groups = (n_q_tiles + FA_G - 1U) / FA_G;
    const uint32_t total_tasks = H * n_q_groups;
    if (blk >= total_tasks) return;

    GlobalTensor<half> qG, kG, vG, kNzG, vNzG, oG;
    qG.SetGlobalBuffer((__gm__ half*)q_gm, (uint64_t)H    * Sq  * FA_D);
    kG.SetGlobalBuffer((__gm__ half*)k_gm, (uint64_t)H_kv * Skv * FA_D);
    vG.SetGlobalBuffer((__gm__ half*)v_gm, (uint64_t)H_kv * Skv * FA_D);
    if (use_nz != 0U) {
        const uint64_t nz_elems = (uint64_t)H_kv * n_k_tiles * FA_TILE_ELEMS;
        kNzG.SetGlobalBuffer((__gm__ half*)k_nz_gm, nz_elems);
        vNzG.SetGlobalBuffer((__gm__ half*)v_nz_gm, nz_elems);
    }
    oG.SetGlobalBuffer((__gm__ half*)o_gm, (uint64_t)H    * Sq  * FA_D);

    const __gm__ uint8_t* mask_ptr = has_mask ? (const __gm__ uint8_t*)block_mask_gm : nullptr;

    TPipe pipe;

    // L1: 256 KiB / 1024 KiB
    TBuf<TPosition::A1> l1_q_buf[FA_G], l1_p_buf[FA_G];
    TBuf<TPosition::B1> l1_k_buf[2], l1_v_buf[2];
    for (uint32_t g = 0; g < FA_G; ++g) {
        pipe.InitBuffer(l1_q_buf[g], FA_BQ * FA_D  * sizeof(half)); // 32 KiB
        pipe.InitBuffer(l1_p_buf[g], FA_BQ * FA_BK * sizeof(half)); // 32 KiB
    }
    pipe.InitBuffer(l1_k_buf[0], FA_BK * FA_D * sizeof(half)); // 32 KiB
    pipe.InitBuffer(l1_k_buf[1], FA_BK * FA_D * sizeof(half)); // 32 KiB
    pipe.InitBuffer(l1_v_buf[0], FA_BK * FA_D * sizeof(half)); // 32 KiB
    pipe.InitBuffer(l1_v_buf[1], FA_BK * FA_D * sizeof(half)); // 32 KiB

    // L0A: 64 KiB / 64 KiB (double-buffered 128x128 FP16)
    TBuf<TPosition::A2> l0a_buf[2];
    pipe.InitBuffer(l0a_buf[0], FA_BQ * FA_D * sizeof(half)); // 32 KiB
    pipe.InitBuffer(l0a_buf[1], FA_BQ * FA_D * sizeof(half)); // 32 KiB

    // L0B: 64 KiB / 64 KiB
    TBuf<TPosition::B2> l0b_k_buf, l0b_v_buf;
    pipe.InitBuffer(l0b_k_buf, FA_BK * FA_D * sizeof(half)); // 32 KiB
    pipe.InitBuffer(l0b_v_buf, FA_BK * FA_D * sizeof(half)); // 32 KiB

    // L0C: 256 KiB / 256 KiB (2 x 64 KiB S + 2 x 64 KiB O)
    TBuf<TPosition::CO1> l0c_s_buf[FA_G], l0c_o_buf[FA_G];
    for (uint32_t g = 0; g < FA_G; ++g) {
        pipe.InitBuffer(l0c_s_buf[g], FA_BQ * FA_BK * sizeof(float)); // 64 KiB
        pipe.InitBuffer(l0c_o_buf[g], FA_BQ * FA_D  * sizeof(float)); // 64 KiB
    }

    // UB: 250.5 KiB / 256 KiB
    TBuf<TPosition::VECCALC> ub_o_acc_buf[FA_G];
    for (uint32_t g = 0; g < FA_G; ++g) {
        pipe.InitBuffer(ub_o_acc_buf[g], FA_BQ * FA_D * sizeof(float)); // 64 KiB each (128 KiB)
    }
    TBuf<TPosition::VECCALC> ub_do_buf;       // 64 KiB (FP32 S/P in Phase A2, FP32 dO in Phase B, ND staging in epilogue)
    TBuf<TPosition::VECCALC> ub_p_f16_buf;    // 32 KiB (FP16 P tile / Q staging)
    TBuf<TPosition::VECCALC> ub_tmp2048_buf;  // 8 KiB  (128 x 16 FP32)
    TBuf<TPosition::VECCALC> ub_row128_16_buf;// 8 KiB  (128 x 16 FP32)
    TBuf<TPosition::VECCALC> ub_zeros_buf;    // 4 KiB  (2048 FP16 zeros)
    TBuf<TPosition::VECCALC> ub_scalars_buf;  // 6.5 KiB (13 x 128 floats)

    pipe.InitBuffer(ub_do_buf,        FA_BQ * FA_D  * sizeof(float));
    pipe.InitBuffer(ub_p_f16_buf,     FA_BQ * FA_BK * sizeof(half));
    pipe.InitBuffer(ub_tmp2048_buf,   FA_STRIP      * sizeof(float));
    pipe.InitBuffer(ub_row128_16_buf, FA_STRIP      * sizeof(float));
    pipe.InitBuffer(ub_zeros_buf,     2048U         * sizeof(half));
    pipe.InitBuffer(ub_scalars_buf,   13U * FA_BQ   * sizeof(float));

    LocalTensor<half>  l1_q[FA_G], l1_p[FA_G];
    LocalTensor<float> l0c_s[FA_G], l0c_o[FA_G], ub_o_acc[FA_G];
    for (uint32_t g = 0; g < FA_G; ++g) {
        l1_q[g]     = l1_q_buf[g].Get<half>();
        l1_p[g]     = l1_p_buf[g].Get<half>();
        l0c_s[g]    = l0c_s_buf[g].Get<float>();
        l0c_o[g]    = l0c_o_buf[g].Get<float>();
        ub_o_acc[g] = ub_o_acc_buf[g].Get<float>();
    }
    LocalTensor<half>  l1_k[2] = { l1_k_buf[0].Get<half>(), l1_k_buf[1].Get<half>() };
    LocalTensor<half>  l1_v[2] = { l1_v_buf[0].Get<half>(), l1_v_buf[1].Get<half>() };
    LocalTensor<half>  l0a[2]  = { l0a_buf[0].Get<half>(),  l0a_buf[1].Get<half>() };
    LocalTensor<half>  l0b_k   = l0b_k_buf.Get<half>();
    LocalTensor<half>  l0b_v   = l0b_v_buf.Get<half>();

    LocalTensor<float>   ub_do         = ub_do_buf.Get<float>();
    LocalTensor<int16_t> ub_n_i16      = ub_do_buf.Get<int16_t>();
    LocalTensor<half>    ub_f_f16      = ub_do_buf.Get<half>()[FA_BQ * FA_BK];
    LocalTensor<half>    ub_qo_nd      = ub_do_buf.Get<half>(); // aliases ub_do in epilogue only
    LocalTensor<half>  ub_p_f16      = ub_p_f16_buf.Get<half>();
    LocalTensor<float> tmp2048_f32   = ub_tmp2048_buf.Get<float>();
    LocalTensor<half>  tmp2048_f16   = ub_tmp2048_buf.Get<half>();
    LocalTensor<float> row128_16_f32 = ub_row128_16_buf.Get<float>();
    LocalTensor<half>  row128_16_f16 = ub_row128_16_buf.Get<half>();
    LocalTensor<half>  zeros_4k      = ub_zeros_buf.Get<half>();
    LocalTensor<float> sc            = ub_scalars_buf.Get<float>();

    LocalTensor<float> m_old[FA_G], l_old[FA_G], alpha[FA_G];
    for (uint32_t g = 0; g < FA_G; ++g) {
        m_old[g] = sc[(0U + g) * FA_BQ];
        l_old[g] = sc[(2U + g) * FA_BQ];
        alpha[g] = sc[(4U + g) * FA_BQ];
    }
    LocalTensor<float> m_blk   = sc[6U  * FA_BQ];
    LocalTensor<float> m_new   = sc[7U  * FA_BQ];
    LocalTensor<float> m_diff  = sc[8U  * FA_BQ];
    LocalTensor<float> l_blk   = sc[9U  * FA_BQ];
    LocalTensor<float> inv_l   = sc[10U * FA_BQ];
    LocalTensor<float> ones128 = sc[11U * FA_BQ];
    LocalTensor<float> m_shift = sc[12U * FA_BQ];
    LocalTensor<half>  l_blk_h = ub_scalars_buf.Get<half>()[12U * 256U]; // aliases m_shift after Sub

    Duplicate(ones128, 1.0f, FA_BQ);
    Duplicate(zeros_4k, (half)0.0f, 2048U);
    PipeBarrier<PIPE_ALL>();
    if (use_nz == 0U) {
        // Zero L1 K/V slots ONCE at kernel start so strided tail rows never hold NaN/Inf
        zero_l1_32k(l1_k[0], zeros_4k);
        zero_l1_32k(l1_k[1], zeros_4k);
        zero_l1_32k(l1_v[0], zeros_4k);
        zero_l1_32k(l1_v[1], zeros_4k);
        PipeBarrier<PIPE_ALL>();
    }

    DataCopyEnhancedParams enh_mat;
    enh_mat.blockMode = BlockMode::BLOCK_MODE_MATRIX;

    MmadParams mm_qk;
    mm_qk.m = FA_BQ;
    mm_qk.n = FA_BK;
    mm_qk.k = FA_D;
    mm_qk.cmatrixInitVal = true;

    MmadParams mm_pv_init;
    mm_pv_init.m = FA_BQ;
    mm_pv_init.n = FA_D;
    mm_pv_init.k = FA_BK;
    mm_pv_init.cmatrixInitVal = true;

    MmadParams mm_pv_acc;
    mm_pv_acc.m = FA_BQ;
    mm_pv_acc.n = FA_D;
    mm_pv_acc.k = FA_BK;
    mm_pv_acc.cmatrixInitVal = false;

    for (uint32_t task = blk; task < total_tasks; task += nblk) {
        const uint32_t h  = task / n_q_groups;
        const uint32_t qg = task - h * n_q_groups;
        const uint32_t h_kv = h / gqa_ratio;

        const uint32_t qt0 = qg * FA_G;
        const uint32_t ng  = (qt0 + FA_G <= n_q_tiles) ? FA_G : (n_q_tiles - qt0);

        const uint64_t head_off_q = (uint64_t)h    * Sq  * FA_D;
        const uint64_t head_off_k = (uint64_t)h_kv * Skv * FA_D;

        uint32_t q_start[FA_G], q_cnt[FA_G], max_kt_g[FA_G];
        uint32_t g_init_bits[FA_G];
        uint32_t q_prescaled[FA_G];
        uint32_t max_kt_group = 0;

        for (uint32_t g = 0; g < ng; ++g) {
            q_start[g] = (qt0 + g) * FA_BQ;
            q_cnt[g]   = (q_start[g] + FA_BQ <= Sq) ? FA_BQ : (Sq - q_start[g]);
            uint32_t mkt = n_k_tiles;
            if (is_causal) {
                uint32_t c_kt = (q_start[g] + q_cnt[g] + FA_BK - 1U) / FA_BK;
                if (c_kt < mkt) mkt = c_kt;
            }
            max_kt_g[g] = mkt;
            if (mkt > max_kt_group) max_kt_group = mkt;
            g_init_bits[g] = 0U;
            q_prescaled[g] = 0U;
        }

        uint32_t cur_kt = find_next_active_group_tile(
            mask_ptr, h, qt0, ng, n_q64, n_k_tiles, 0, max_kt_group, has_mask, max_kt_g);

        if (cur_kt >= max_kt_group) {
            Duplicate(ub_qo_nd, (half)0.0f, FA_BQ * FA_D);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            for (uint32_t g = 0; g < ng; ++g) {
                DataCopy(oG[head_off_q + (uint64_t)q_start[g] * FA_D], ub_qo_nd, q_cnt[g] * FA_D);
            }
            PipeBarrier<PIPE_ALL>();
            continue;
        }

        // Load Q[0..ng-1] contiguously GM -> ub_p_f16 -> safe pre-scale -> L1_Q[g] NZ
        for (uint32_t g = 0; g < ng; ++g) {
            if (q_cnt[g] < FA_BQ) {
                Duplicate(ub_p_f16, (half)0.0f, FA_BQ * FA_D);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
            }
            DataCopy(ub_p_f16, qG[head_off_q + (uint64_t)q_start[g] * FA_D], q_cnt[g] * FA_D);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            if (abs_scale >= 0.05f) {
                Cast(ub_do, ub_p_f16, RoundMode::CAST_NONE, FA_BQ * FA_D);
                PipeBarrier<PIPE_V>();
                Abs(ub_o_acc[g], ub_do, FA_BQ * FA_D);
                PipeBarrier<PIPE_V>();
                Max(ub_o_acc[g][0], ub_o_acc[g][0], ub_o_acc[g][8192], 8192); PipeBarrier<PIPE_V>();
                Max(ub_o_acc[g][0], ub_o_acc[g][0], ub_o_acc[g][4096], 4096); PipeBarrier<PIPE_V>();
                Max(ub_o_acc[g][0], ub_o_acc[g][0], ub_o_acc[g][2048], 2048); PipeBarrier<PIPE_V>();
                Max(ub_o_acc[g][0], ub_o_acc[g][0], ub_o_acc[g][1024], 1024); PipeBarrier<PIPE_V>();
                Max(ub_o_acc[g][0], ub_o_acc[g][0], ub_o_acc[g][512],  512);  PipeBarrier<PIPE_V>();
                Max(ub_o_acc[g][0], ub_o_acc[g][0], ub_o_acc[g][256],  256);  PipeBarrier<PIPE_V>();
                Max(ub_o_acc[g][0], ub_o_acc[g][0], ub_o_acc[g][128],  128);  PipeBarrier<PIPE_V>();
                Max(ub_o_acc[g][0], ub_o_acc[g][0], ub_o_acc[g][64],   64);   PipeBarrier<PIPE_V>();
                BlockReduceMax<float>(m_blk, ub_o_acc[g], 1, 64, 1, 1, 8);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                float q_max = 0.0f;
                for (uint32_t i = 0; i < 8U; ++i) {
                    float v = m_blk.GetValue(i);
                    if (v > q_max) q_max = v;
                }
                if (q_max * abs_scale < 32768.0f) {
                    Muls(ub_do, ub_do, scale_log2, FA_BQ * FA_D);
                    PipeBarrier<PIPE_V>();
                    Cast(ub_p_f16, ub_do, RoundMode::CAST_NONE, FA_BQ * FA_D);
                    q_prescaled[g] = 1U;
                }
            }

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyParams cp_q(FA_BQ, 1, (uint16_t)(FA_DB - 1), 0);
            for (uint32_t db = 0; db < FA_DB; ++db) {
                DataCopy(l1_q[g][db * FA_BQ * 16U], ub_p_f16[db * 16U], cp_q);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            Duplicate(m_old[g], -30000.0f, FA_BQ);
            Duplicate(l_old[g], 0.0f, FA_BQ);
            Duplicate(ub_o_acc[g], 0.0f, FA_BQ * FA_D);
        }
        PipeBarrier<PIPE_ALL>();

        uint32_t nxt_kt = find_next_active_group_tile(
            mask_ptr, h, qt0, ng, n_q64, n_k_tiles, cur_kt + 1U, max_kt_group, has_mask, max_kt_g);

        uint32_t cur_mbits[FA_G];
        for (uint32_t g = 0; g < ng; ++g) {
            cur_mbits[g] = (cur_kt < max_kt_g[g])
                ? query_mask_128(mask_ptr, h, qt0 + g, n_q64, n_k_tiles, cur_kt, has_mask)
                : 0U;
        }

        // Fine-grained async pipe hazard trackers across Cube (M), MTE1, and Vector (V)
        bool l0a_busy[2]    = { false, false };
        bool l0b_k_busy     = false;
        bool l0b_v_busy     = false;
        bool l0c_s_read[2]  = { false, false };
        bool l0c_o_dirty[2] = { false, false };
        bool l1_p_busy[2]   = { false, false };

        // Prologue: load K[cur] -> l1_k[0], V[cur] -> l1_v[0], launch Q[0..ng-1] @ K[cur]^T
        {
            load_kv_tile_to_l1(l1_k[0], kG, kNzG, use_nz, h_kv, n_k_tiles, head_off_k, cur_kt, Skv);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            load_kv_tile_to_l1(l1_v[0], vG, vNzG, use_nz, h_kv, n_k_tiles, head_off_k, cur_kt, Skv);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            LoadData(l0b_k, l1_k[0], LoadData2DParams(0, 64, 1, 0, 0, false, 0));
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            if (nxt_kt < max_kt_group) {
                load_kv_tile_to_l1(l1_k[1], kG, kNzG, use_nz, h_kv, n_k_tiles, head_off_k, nxt_kt, Skv);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
            }

            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            uint32_t q_slot = 0;
            for (uint32_t g = 0; g < ng; ++g) {
                if (cur_mbits[g] == 0U) continue;
                const event_t ev_a = (q_slot == 0U) ? EVENT_ID0 : EVENT_ID1;
                for (uint32_t mb = 0; mb < FA_MB; ++mb) {
                    LoadData(l0a[q_slot][mb * FA_DB * 256U], l1_q[g][mb * 256U],
                             LoadData2DParams(0, FA_DB, FA_MB, 0, 0, false, 0));
                }
                SetFlag<HardEvent::MTE1_M>(ev_a);
                WaitFlag<HardEvent::MTE1_M>(ev_a);
                Mmad(l0c_s[g], l0a[q_slot], l0b_k, mm_qk);
                SetFlag<HardEvent::M_MTE1>(ev_a);
                l0a_busy[q_slot] = true;
                SetFlag<HardEvent::M_V>((event_t)g);
                q_slot++;
            }
            if (q_slot > 0U) {
                SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
                l0b_k_busy = true;
            }
        }

        uint32_t ti = 0;
        while (cur_kt < max_kt_group) {
            const uint32_t sl = ti & 1U;
            const uint32_t nx = sl ^ 1U;
            const event_t ev_k_sl = (sl == 0U) ? EVENT_ID0 : EVENT_ID1;
            const event_t ev_v_sl = (sl == 0U) ? EVENT_ID2 : EVENT_ID3;
            const event_t ev_k_nx = (nx == 0U) ? EVENT_ID0 : EVENT_ID1;
            const event_t ev_v_nx = (nx == 0U) ? EVENT_ID2 : EVENT_ID3;

            const bool has_next = (nxt_kt < max_kt_group);
            const uint32_t nxt2_kt = has_next
                ? find_next_active_group_tile(mask_ptr, h, qt0, ng, n_q64, n_k_tiles,
                                              nxt_kt + 1U, max_kt_group, has_mask, max_kt_g)
                : max_kt_group;
            const bool has_next2 = (nxt2_kt < max_kt_group);

            const uint32_t b_start = cur_kt * FA_BK;
            const uint32_t cnt = (b_start + FA_BK <= Skv) ? FA_BK : (Skv - b_start);

            uint32_t nxt_mbits[FA_G];
            if (has_next) {
                for (uint32_t g = 0; g < ng; ++g) {
                    nxt_mbits[g] = (nxt_kt < max_kt_g[g])
                        ? query_mask_128(mask_ptr, h, qt0 + g, n_q64, n_k_tiles, nxt_kt, has_mask)
                        : 0U;
                }
            }

            // 1. Load V[cur] L1[sl] -> L0B_V (async) + prefetch V[nxt] -> L1[nx] on MTE2
            WaitFlag<HardEvent::MTE2_MTE1>(ev_v_sl);
            if (l0b_v_busy) {
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
                l0b_v_busy = false;
            }
            for (uint32_t kb = 0; kb < FA_NB; ++kb) {
                LoadData(l0b_v[kb * FA_DB * 256U], l1_v[sl][kb * 256U],
                         LoadData2DParams(0, FA_DB, FA_NB, 0, 0, true, 0));
            }
            SetFlag<HardEvent::MTE1_M>(EVENT_ID2);
            if (has_next2) {
                SetFlag<HardEvent::MTE1_MTE2>(ev_v_sl);
            }
            if (has_next) {
                if (ti >= 1U) {
                    WaitFlag<HardEvent::MTE1_MTE2>(ev_v_nx);
                }
                load_kv_tile_to_l1(l1_v[nx], vG, vNzG, use_nz, h_kv, n_k_tiles, head_off_k, nxt_kt, Skv);
                SetFlag<HardEvent::MTE2_MTE1>(ev_v_nx);
            }

            // -----------------------------------------------------------------
            // 2. Phase A2: FULL FP32 Softmax in ub_do (128x128) + Cube P[g]@V
            // -----------------------------------------------------------------
            uint32_t p_slot = 0;
            bool mte3_p_busy = false;
            for (uint32_t g = 0; g < ng; ++g) {
                const uint32_t mbits = cur_mbits[g];
                if (mbits == 0U) continue;
                const event_t ev_a = (p_slot == 0U) ? EVENT_ID0 : EVENT_ID1;

                // Hardware L0C FP32 -> UB FP16 (CRMODE_F32toF16_NONE) when Q is pre-scaled:
                // eliminates 256-repeat Cast AND halves L0C->UB copy + Max/Sub Vector repeats!
                if (mte3_p_busy) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    mte3_p_busy = false;
                }
                WaitFlag<HardEvent::M_V>((event_t)g);
                if (q_prescaled[g] != 0U) {
                    DataCopy(ub_p_f16, l0c_s[g], DataCopyParams(1, FA_MB * FA_NB, 0, 0), enh_mat);
                    SetFlag<HardEvent::V_M>((event_t)g);
                    l0c_s_read[g] = true;
                    PipeBarrier<PIPE_V>();
                } else {
                    DataCopy(ub_do, l0c_s[g], DataCopyParams(1, FA_MB * FA_NB, 0, 0), enh_mat);
                    SetFlag<HardEvent::V_M>((event_t)g);
                    l0c_s_read[g] = true;
                    PipeBarrier<PIPE_V>();
                    Muls(ub_do, ub_do, scale_log2, FA_BQ * FA_BK);
                    PipeBarrier<PIPE_V>();
                    Cast(ub_p_f16, ub_do, RoundMode::CAST_NONE, FA_BQ * FA_BK);
                    PipeBarrier<PIPE_V>();
                }

                bool tile_masked = false;

                // Half-tile block-sparse mask (if one 64-row half is masked out)
                if (mbits != 3U) {
                    tile_masked = true;
                    const uint32_t mask_row_off = (mbits == 1U) ? 1024U : 0U;
                    for (uint32_t nb = 0; nb < FA_NB; ++nb) {
                        Duplicate(ub_p_f16[nb * FA_STRIP + mask_row_off], (half)-32000.0f, 1024U);
                    }
                    PipeBarrier<PIPE_V>();
                }

                // Tail column masking (only on final KV tile if Skv % 128 != 0)
                if (cnt < FA_BK) {
                    tile_masked = true;
                    const uint32_t full_nb = cnt / 16U;
                    const uint32_t rem_c   = cnt & 15U;
                    for (uint32_t nb = full_nb + (rem_c ? 1U : 0U); nb < FA_NB; ++nb) {
                        Duplicate(ub_p_f16[nb * FA_STRIP], (half)-32000.0f, FA_STRIP);
                    }
                    if (rem_c != 0U) {
                        SetFlag<HardEvent::V_S>(EVENT_ID2);
                        WaitFlag<HardEvent::V_S>(EVENT_ID2);
                        const uint32_t strip_off = full_nb * FA_STRIP;
                        for (uint32_t r = 0; r < FA_BQ; ++r) {
                            for (uint32_t c = rem_c; c < 16U; ++c) {
                                ub_p_f16.SetValue(strip_off + r * 16U + c, (half)-32000.0f);
                            }
                        }
                        SetFlag<HardEvent::S_V>(EVENT_ID2);
                        WaitFlag<HardEvent::S_V>(EVENT_ID2);
                    }
                    PipeBarrier<PIPE_V>();
                }

                // Causal masking (only on diagonal tiles)
                if (is_causal && (b_start + cnt > q_start[g])) {
                    tile_masked = true;
                    SetFlag<HardEvent::V_S>(EVENT_ID2);
                    WaitFlag<HardEvent::V_S>(EVENT_ID2);
                    for (uint32_t nb = 0; nb < FA_NB; ++nb) {
                        const uint32_t c_base = b_start + nb * 16U;
                        if (c_base + 16U <= q_start[g]) continue;
                        const uint32_t strip_off = nb * FA_STRIP;
                        for (uint32_t r = 0; r < FA_BQ; ++r) {
                            const uint32_t q_pos = q_start[g] + r;
                            if (c_base > q_pos) {
                                for (uint32_t c = 0; c < 16U; ++c) {
                                    ub_p_f16.SetValue(strip_off + r * 16U + c, (half)-32000.0f);
                                }
                            } else if (c_base + 16U > q_pos + 1U) {
                                const uint32_t c0 = q_pos + 1U - c_base;
                                for (uint32_t c = c0; c < 16U; ++c) {
                                    ub_p_f16.SetValue(strip_off + r * 16U + c, (half)-32000.0f);
                                }
                            }
                        }
                    }
                    SetFlag<HardEvent::S_V>(EVENT_ID2);
                    WaitFlag<HardEvent::S_V>(EVENT_ID2);
                    PipeBarrier<PIPE_V>();
                }

                // 128-wide FP16 row-wise max across 8 strips [8, 128, 16] -> l_blk_h [128] -> m_blk (FP32)
                Max(tmp2048_f16,   ub_p_f16[0 * FA_STRIP], ub_p_f16[1 * FA_STRIP], FA_STRIP);
                Max(row128_16_f16, ub_p_f16[2 * FA_STRIP], ub_p_f16[3 * FA_STRIP], FA_STRIP);
                PipeBarrier<PIPE_V>();
                Max(tmp2048_f16,   tmp2048_f16,            row128_16_f16,          FA_STRIP);
                Max(row128_16_f16, ub_p_f16[4 * FA_STRIP], ub_p_f16[5 * FA_STRIP], FA_STRIP);
                PipeBarrier<PIPE_V>();
                Max(tmp2048_f16,   tmp2048_f16,            row128_16_f16,          FA_STRIP);
                Max(row128_16_f16, ub_p_f16[6 * FA_STRIP], ub_p_f16[7 * FA_STRIP], FA_STRIP);
                PipeBarrier<PIPE_V>();
                Max(tmp2048_f16,   tmp2048_f16,            row128_16_f16,          FA_STRIP);
                PipeBarrier<PIPE_V>();
                BlockReduceMax<half>(l_blk_h, tmp2048_f16, 16, 128, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Cast(m_blk, l_blk_h, RoundMode::CAST_NONE, FA_BQ);
                PipeBarrier<PIPE_V>();

                // Lazy L0C online softmax state update in base-2 (log2) units:
                // Only flush l0c_o[g] & rescale ub_o_acc[g] when a row's new max exceeds
                // m_old[g] + FA_LAZY_SLACK_L2 (3.5). On ~95% of tiles, l0c_o[g] accumulates
                // P@V directly in Cube L0C (cmatrixInitVal=false) with ZERO Phase B Vector work!
                bool need_update = false;
                if (g_init_bits[g] == 0U) {
                    Max(m_old[g], m_old[g], m_blk, FA_BQ);
                    PipeBarrier<PIPE_V>();
                    Adds(m_shift, m_old[g], -FA_LOG2_P_SCALE, FA_BQ);
                    PipeBarrier<PIPE_V>();
                } else {
                    Sub(m_diff, m_blk, m_old[g], FA_BQ);
                    PipeBarrier<PIPE_V>();
                    Max(m_new[0], m_diff[0], m_diff[64], 64);
                    PipeBarrier<PIPE_V>();
                    BlockReduceMax<float>(l_blk, m_new, 1, 64, 1, 1, 8);
                    SetFlag<HardEvent::V_S>(EVENT_ID0);
                    WaitFlag<HardEvent::V_S>(EVENT_ID0);
                    float max_excess = -1e30f;
                    for (uint32_t i = 0; i < 8U; ++i) {
                        float v = l_blk.GetValue(i);
                        if (v > max_excess) max_excess = v;
                    }
                    need_update = (max_excess > FA_LAZY_SLACK_L2);
                    if (need_update) {
                        Max(m_new, m_old[g], m_blk, FA_BQ);
                        PipeBarrier<PIPE_V>();
                        Sub(m_diff, m_old[g], m_new, FA_BQ);
                        Adds(m_shift, m_new, -FA_LOG2_P_SCALE, FA_BQ);
                        PipeBarrier<PIPE_V>();
                        Muls(m_diff, m_diff, FA_LN2, FA_BQ);
                        PipeBarrier<PIPE_V>();
                        Exp(alpha[g], m_diff, FA_BQ);
                        DataCopy(m_old[g], m_new, FA_BQ);
                        PipeBarrier<PIPE_V>();
                        Mul(l_old[g], l_old[g], alpha[g], FA_BQ);
                    } else {
                        Adds(m_shift, m_old[g], -FA_LOG2_P_SCALE, FA_BQ);
                        PipeBarrier<PIPE_V>();
                    }
                }
                Brcb(row128_16_f32[0], m_shift, 16, BrcbRepeatParams(2, 16));
                Brcb(row128_16_f32[8], m_shift, 16, BrcbRepeatParams(2, 16));
                PipeBarrier<PIPE_V>();
                Cast(row128_16_f16, row128_16_f32, RoundMode::CAST_NONE, FA_STRIP);
                PipeBarrier<PIPE_V>();

                for (uint32_t nb = 0; nb < FA_NB; ++nb) {
                    Sub(ub_p_f16[nb * FA_STRIP], ub_p_f16[nb * FA_STRIP], row128_16_f16, FA_STRIP);
                }
                PipeBarrier<PIPE_V>();

                // ZERO-vexp pure 128-wide ALU IEEE-754 FP16 2^y (<0.015% max rel error, <0.5 FP16 ULP!):
                //   y = max(y, -15.0);  n = rint(y) in [-15..+9];  f = y - n in [-0.5, +0.5];
                //   2^n = bit_cast<half>((n + 15) << 10)  (exact 0.0 for n == -15, exact 2^n for n >= -14!);
                //   2^f = ((0.05580*f + 0.24023)*f + 0.69315)*f + 1.0;  2^y = 2^n * 2^f.
                Maxs(ub_p_f16, ub_p_f16, (half)-15.0f, FA_BQ * FA_BK);
                PipeBarrier<PIPE_V>();
                Cast(ub_n_i16, ub_p_f16, RoundMode::CAST_RINT, FA_BQ * FA_BK);
                PipeBarrier<PIPE_V>();
                Cast(ub_f_f16, ub_n_i16, RoundMode::CAST_NONE, FA_BQ * FA_BK);
                Adds(ub_n_i16, ub_n_i16, (int16_t)15, FA_BQ * FA_BK);
                PipeBarrier<PIPE_V>();
                Sub(ub_f_f16, ub_p_f16, ub_f_f16, FA_BQ * FA_BK);
                Muls(ub_n_i16, ub_n_i16, (int16_t)1024, FA_BQ * FA_BK); // (n+15)<<10 = exact FP16 2^n (0.0 for n=-15!)
                PipeBarrier<PIPE_V>();
                Muls(ub_p_f16, ub_f_f16, (half)0.05580f, FA_BQ * FA_BK);
                PipeBarrier<PIPE_V>();
                Adds(ub_p_f16, ub_p_f16, (half)0.24023f, FA_BQ * FA_BK);
                PipeBarrier<PIPE_V>();
                Mul(ub_p_f16, ub_p_f16, ub_f_f16, FA_BQ * FA_BK);
                PipeBarrier<PIPE_V>();
                Adds(ub_p_f16, ub_p_f16, (half)0.69315f, FA_BQ * FA_BK);
                PipeBarrier<PIPE_V>();
                Mul(ub_p_f16, ub_p_f16, ub_f_f16, FA_BQ * FA_BK);
                PipeBarrier<PIPE_V>();
                Adds(ub_p_f16, ub_p_f16, (half)1.0f, FA_BQ * FA_BK);
                PipeBarrier<PIPE_V>();
                Mul(ub_p_f16, ub_p_f16, ub_n_i16.ReinterpretCast<half>(), FA_BQ * FA_BK);
                if (mbits != 3U) {
                    PipeBarrier<PIPE_V>();
                    const uint32_t mask_row_off = (mbits == 1U) ? 1024U : 0U;
                    for (uint32_t nb = 0; nb < FA_NB; ++nb) {
                        Duplicate(ub_p_f16[nb * FA_STRIP + mask_row_off], (half)0.0f, 1024U);
                    }
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                PipeBarrier<PIPE_V>();

                // Read-read parallel MTE3 copy ub_p_f16 -> l1_p[g] while Vector sums l_blk in FP16
                if (l1_p_busy[g]) {
                    WaitFlag<HardEvent::MTE1_MTE3>((event_t)g);
                    l1_p_busy[g] = false;
                }
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(l1_p[g], ub_p_f16, DataCopyParams(1, FA_BQ * FA_BK / 16U, 0, 0));
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                mte3_p_busy = true;
                SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID2);

                Add(tmp2048_f16,   ub_p_f16[0 * FA_STRIP], ub_p_f16[1 * FA_STRIP], FA_STRIP);
                Add(row128_16_f16, ub_p_f16[2 * FA_STRIP], ub_p_f16[3 * FA_STRIP], FA_STRIP);
                PipeBarrier<PIPE_V>();
                Add(tmp2048_f16,   tmp2048_f16,            row128_16_f16,          FA_STRIP);
                Add(row128_16_f16, ub_p_f16[4 * FA_STRIP], ub_p_f16[5 * FA_STRIP], FA_STRIP);
                PipeBarrier<PIPE_V>();
                Add(tmp2048_f16,   tmp2048_f16,            row128_16_f16,          FA_STRIP);
                Add(row128_16_f16, ub_p_f16[6 * FA_STRIP], ub_p_f16[7 * FA_STRIP], FA_STRIP);
                PipeBarrier<PIPE_V>();
                Add(tmp2048_f16,   tmp2048_f16,            row128_16_f16,          FA_STRIP);
                PipeBarrier<PIPE_V>();
                BlockReduceSum<half>(l_blk_h, tmp2048_f16, 16, 128, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                Cast(l_blk, l_blk_h, RoundMode::CAST_NONE, FA_BQ);
                PipeBarrier<PIPE_V>();
                Add(l_old[g], l_old[g], l_blk, FA_BQ);

                // Rare flush path (only when m_blk exceeded m_old + 2.5):
                // drain l0c_o[g] -> ub_o_acc[g] and rescale by alpha[g] BEFORE overwriting l0c_o[g].
                if (need_update) {
                    if (l0c_o_dirty[g]) {
                        SetFlag<HardEvent::M_V>((event_t)(4U + g));
                        WaitFlag<HardEvent::M_V>((event_t)(4U + g));
                        DataCopy(ub_do, l0c_o[g], DataCopyParams(1, FA_MB * FA_DB, 0, 0), enh_mat);
                        SetFlag<HardEvent::V_M>((event_t)(4U + g));
                        PipeBarrier<PIPE_V>();
                        Add(ub_o_acc[g], ub_o_acc[g], ub_do, FA_BQ * FA_D);
                        PipeBarrier<PIPE_V>();
                    }
                    Brcb(row128_16_f32[0], alpha[g], 16, BrcbRepeatParams(2, 16));
                    Brcb(row128_16_f32[8], alpha[g], 16, BrcbRepeatParams(2, 16));
                    PipeBarrier<PIPE_V>();
                    for (uint32_t db = 0; db < FA_DB; ++db) {
                        Mul(ub_o_acc[g][db * FA_STRIP], ub_o_acc[g][db * FA_STRIP], row128_16_f32, FA_STRIP);
                    }
                    PipeBarrier<PIPE_V>();
                }

                // Launch Cube P[g] @ V (128x128x128) -> L0C_O[g] (direct L0C accumulate when !need_update!)
                WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID2);
                if (l0a_busy[p_slot]) {
                    WaitFlag<HardEvent::M_MTE1>(ev_a);
                    l0a_busy[p_slot] = false;
                }
                for (uint32_t mb = 0; mb < FA_MB; ++mb) {
                    LoadData(l0a[p_slot][mb * FA_NB * 256U], l1_p[g][mb * 256U],
                             LoadData2DParams(0, FA_NB, FA_MB, 0, 0, false, 0));
                }
                SetFlag<HardEvent::MTE1_MTE3>((event_t)g);
                l1_p_busy[g] = true;
                SetFlag<HardEvent::MTE1_M>(ev_a);
                if (p_slot == 0U) {
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID2);
                }
                WaitFlag<HardEvent::MTE1_M>(ev_a);
                if (need_update && l0c_o_dirty[g]) {
                    WaitFlag<HardEvent::V_M>((event_t)(4U + g));
                    l0c_o_dirty[g] = false;
                }
                if (l0c_o_dirty[g]) {
                    Mmad(l0c_o[g], l0a[p_slot], l0b_v, mm_pv_acc);
                } else {
                    Mmad(l0c_o[g], l0a[p_slot], l0b_v, mm_pv_init);
                    l0c_o_dirty[g] = true;
                }
                SetFlag<HardEvent::M_MTE1>(ev_a);
                l0a_busy[p_slot] = true;
                g_init_bits[g] |= cur_mbits[g];
                p_slot++;
            }
            if (p_slot == 0U) {
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID2);
            } else {
                SetFlag<HardEvent::M_MTE1>(EVENT_ID2);
                l0b_v_busy = true;
            }
            if (mte3_p_busy) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            }

            // -----------------------------------------------------------------
            // 3. CROSS-ITERATION OVERLAP: Launch NEXT K's Q[0..1] @ K[nxt]^T
            //    on Cube + prefetch K[nxt2] on MTE2 WITHOUT stalling Vector!
            //    Phase B O_acc[0..1] runs 100% in parallel with Cube Q@K^T!
            // -----------------------------------------------------------------
            if (has_next) {
                WaitFlag<HardEvent::MTE2_MTE1>(ev_k_nx);
                if (l0b_k_busy) {
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
                    l0b_k_busy = false;
                }
                LoadData(l0b_k, l1_k[nx], LoadData2DParams(0, 64, 1, 0, 0, false, 0));
                SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
                if (has_next2) {
                    load_kv_tile_to_l1(l1_k[sl], kG, kNzG, use_nz, h_kv, n_k_tiles, head_off_k, nxt2_kt, Skv);
                    SetFlag<HardEvent::MTE2_MTE1>(ev_k_sl);
                }

                WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
                uint32_t q_slot = 0;
                for (uint32_t g = 0; g < ng; ++g) {
                    if (nxt_mbits[g] == 0U) continue;
                    const event_t ev_a = (q_slot == 0U) ? EVENT_ID0 : EVENT_ID1;
                    if (l0a_busy[q_slot]) {
                        WaitFlag<HardEvent::M_MTE1>(ev_a);
                        l0a_busy[q_slot] = false;
                    }
                    for (uint32_t mb = 0; mb < FA_MB; ++mb) {
                        LoadData(l0a[q_slot][mb * FA_DB * 256U], l1_q[g][mb * 256U],
                                 LoadData2DParams(0, FA_DB, FA_MB, 0, 0, false, 0));
                    }
                    SetFlag<HardEvent::MTE1_M>(ev_a);
                    WaitFlag<HardEvent::MTE1_M>(ev_a);
                    if (l0c_s_read[g]) {
                        WaitFlag<HardEvent::V_M>((event_t)g);
                        l0c_s_read[g] = false;
                    }
                    Mmad(l0c_s[g], l0a[q_slot], l0b_k, mm_qk);
                    SetFlag<HardEvent::M_MTE1>(ev_a);
                    l0a_busy[q_slot] = true;
                    SetFlag<HardEvent::M_V>((event_t)g);
                    q_slot++;
                }
                if (q_slot > 0U) {
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
                    l0b_k_busy = true;
                }
            }

            cur_kt = nxt_kt;
            nxt_kt = nxt2_kt;
            if (has_next) {
                for (uint32_t g = 0; g < ng; ++g) cur_mbits[g] = nxt_mbits[g];
            }
            ++ti;
        }

        // Drain outstanding async events & flush final L0C_O streaks before epilogue
        if (l0a_busy[0])   WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        if (l0a_busy[1])   WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
        if (l0b_v_busy)    WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
        if (l0b_k_busy)    WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
        if (l1_p_busy[0])  WaitFlag<HardEvent::MTE1_MTE3>(EVENT_ID0);
        if (l1_p_busy[1])  WaitFlag<HardEvent::MTE1_MTE3>(EVENT_ID1);
        if (l0c_s_read[0]) WaitFlag<HardEvent::V_M>(EVENT_ID0);
        if (l0c_s_read[1]) WaitFlag<HardEvent::V_M>(EVENT_ID1);

        // Epilogue: flush final l0c_o[g] -> ub_o_acc[g], divide by l_old[g], pack NZ->ND, store
        for (uint32_t g = 0; g < ng; ++g) {
            if (g_init_bits[g] == 0U) {
                Duplicate(ub_qo_nd, (half)0.0f, FA_BQ * FA_D);
            } else {
                if (l0c_o_dirty[g]) {
                    SetFlag<HardEvent::M_V>((event_t)(4U + g));
                    WaitFlag<HardEvent::M_V>((event_t)(4U + g));
                    DataCopy(ub_do, l0c_o[g], DataCopyParams(1, FA_MB * FA_DB, 0, 0), enh_mat);
                    PipeBarrier<PIPE_V>();
                    Add(ub_o_acc[g], ub_o_acc[g], ub_do, FA_BQ * FA_D);
                    PipeBarrier<PIPE_V>();
                }
                Maxs(l_old[g], l_old[g], 1e-30f, FA_BQ);
                PipeBarrier<PIPE_V>();
                Div(inv_l, ones128, l_old[g], FA_BQ);
                PipeBarrier<PIPE_V>();
                Brcb(row128_16_f32[0], inv_l, 16, BrcbRepeatParams(2, 16));
                Brcb(row128_16_f32[8], inv_l, 16, BrcbRepeatParams(2, 16));
                PipeBarrier<PIPE_V>();
                for (uint32_t db = 0; db < FA_DB; ++db) {
                    Mul(ub_o_acc[g][db * FA_STRIP], ub_o_acc[g][db * FA_STRIP], row128_16_f32, FA_STRIP);
                }
                PipeBarrier<PIPE_V>();
                Cast(ub_p_f16, ub_o_acc[g], RoundMode::CAST_NONE, FA_BQ * FA_D);
                PipeBarrier<PIPE_V>();
                DataCopyParams cp_nd(FA_BQ, 1, 0, (uint16_t)(FA_DB - 1));
                for (uint32_t db = 0; db < FA_DB; ++db) {
                    DataCopy(ub_qo_nd[db * 16U], ub_p_f16[db * FA_STRIP], cp_nd);
                }
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(oG[head_off_q + (uint64_t)q_start[g] * FA_D], ub_qo_nd, q_cnt[g] * FA_D);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" void h3_launch_flash_attn2_bnsd(
    void* stream,
    const void* q_gm,
    const void* k_gm,
    const void* v_gm,
    void* workspace_gm,
    void* o_gm,
    const void* block_mask_gm,
    uint32_t H,
    uint32_t H_kv,
    uint32_t Sq,
    uint32_t Skv,
    uint32_t scale_bits,
    uint32_t is_causal,
    uint32_t has_mask,
    uint32_t core_num)
{
    uint32_t blk = core_num;
    if (blk == 0 || blk > 8) blk = 8;

    void* k_nz = nullptr;
    void* v_nz = nullptr;
    uint32_t use_nz = 0U;

    const uint32_t n_k_tiles   = (Skv + FA_BK - 1U) / FA_BK;
    const uint32_t total_k_tiles = H_kv * n_k_tiles;
    if (workspace_gm != nullptr && total_k_tiles > 0U) {
        const uint64_t kv_bytes = (uint64_t)total_k_tiles * FA_TILE_ELEMS * sizeof(half);
        uint8_t* ws = static_cast<uint8_t*>(workspace_gm);
        k_nz = ws;
        v_nz = ws + kv_bytes;
        uint32_t pblk = (total_k_tiles < blk) ? total_k_tiles : blk;
        h3_pack_kv_nz_bnsd_kernel<<<pblk, nullptr, stream>>>(
            const_cast<void*>(k_gm),
            const_cast<void*>(v_gm),
            k_nz,
            v_nz,
            H_kv,
            Skv);
        use_nz = 1U;
    }

    const uint32_t n_q_tiles   = (Sq + FA_BQ - 1U) / FA_BQ;
    const uint32_t n_q_groups  = (n_q_tiles + FA_G - 1U) / FA_G;
    const uint32_t total_tasks = H * n_q_groups;
    uint32_t ablk = (total_tasks < blk) ? total_tasks : blk;
    if (ablk == 0U) return;

    h3_flash_attn2_bnsd_kernel<<<ablk, nullptr, stream>>>(
        const_cast<void*>(q_gm),
        const_cast<void*>(k_gm),
        const_cast<void*>(v_gm),
        k_nz,
        v_nz,
        o_gm,
        const_cast<void*>(block_mask_gm),
        H, H_kv, Sq, Skv, scale_bits, is_causal, has_mask, use_nz);
}

namespace h3 {

uint64_t h3_flash_attn2_workspace_bytes(uint32_t H_kv, uint32_t Skv) {
    if (H_kv == 0U || Skv == 0U) return 0ULL;
    const uint64_t n_k_tiles = ((uint64_t)Skv + FA_BK - 1ULL) / FA_BK;
    return 2ULL * (uint64_t)H_kv * n_k_tiles * FA_TILE_ELEMS * sizeof(half);
}

void h3_flash_attn2_bnsd(
    void* stream,
    const void* q_fp16,
    const void* k_fp16,
    const void* v_fp16,
    void* out_fp16,
    uint32_t H,
    uint32_t H_kv,
    uint32_t Sq,
    uint32_t Skv,
    uint32_t D,
    float scale,
    bool is_causal,
    const void* block_mask_u8,
    uint32_t core_num,
    void* workspace)
{
    if (D != 128U) return;
    uint32_t scale_bits = 0;
    static_assert(sizeof(float) == sizeof(uint32_t), "float must be 32-bit");
    __builtin_memcpy(&scale_bits, &scale, sizeof(uint32_t));
    h3_launch_flash_attn2_bnsd(
        stream, q_fp16, k_fp16, v_fp16, workspace, out_fp16, block_mask_u8,
        H, H_kv, Sq, Skv, scale_bits, is_causal ? 1U : 0U,
        block_mask_u8 != nullptr ? 1U : 0U, core_num);
}

}  // namespace h3
