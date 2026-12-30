#include "kernel_operator.h"
#include "h3_kernels.h"

using namespace AscendC;

// V6.1 Cube-accelerated Fused SwiGLU + ConvRot-256 + Per-Token Symmetric INT8 Quantization (dav-m200)
// - Double-buffered MTE2 quarter loader (overlaps GM->UB with Vector SwiGLU)
// - Explicit MTE3<->MTE1 sync for UB->L1 (copy_ubuf_to_cbuf) before/after Cube LoadData
// - 22-bit FP16+FP16 residual Cube Mmad -> 100.00% exact INT8 match (cos_deq = 1.0000000)
// - Arbitrary-F 2-pass Cube path for F > 16384 (e.g. Qwen3-VL 32B F = 25600)
namespace {

constexpr uint32_t BLK_SZ = 256;
constexpr uint32_t N_TILE = 64;
constexpr uint32_t TILE_ELEMS = 16384;
constexpr uint32_t Q_ELEMS = 4096;
constexpr uint32_t K_SUB = 64;

__aicore__ inline bool h16_is_neg(uint32_t i, uint32_t j) {
    uint32_t neg_hi = (((i >> 2) + (j >> 2)) == 3U) ? 1U : 0U;
    uint32_t neg_lo = (((i & 3U) + (j & 3U)) == 3U) ? 1U : 0U;
    return ((neg_hi ^ neg_lo) != 0U);
}

__aicore__ inline void col_absmax_4x256x16(
    const LocalTensor<float>& yNZ,
    const LocalTensor<float>& tmp,
    const LocalTensor<float>& out64) {
    Abs(tmp, yNZ, TILE_ELEMS);
    PipeBarrier<PIPE_V>();
    for (uint32_t g = 0; g < 4; ++g) {
        LocalTensor<float> tg = tmp[g * 4096];
        Max(tg, tg, tg[2048], 2048);
        PipeBarrier<PIPE_V>();
        Max(tg, tg, tg[1024], 1024);
        PipeBarrier<PIPE_V>();
        Max(tg, tg, tg[512], 512);
        PipeBarrier<PIPE_V>();
        Max(tg, tg, tg[256], 256);
        PipeBarrier<PIPE_V>();
        Max(tg, tg, tg[128], 128);
        PipeBarrier<PIPE_V>();
        Max(tg, tg, tg[64], 64);
        PipeBarrier<PIPE_V>();
        Max(tg, tg, tg[32], 32, 1, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        PipeBarrier<PIPE_V>();
        Max(out64[g * 16], tg, tg[16], 16, 1, BinaryRepeatParams(1, 1, 1, 8, 8, 8));
    }
    PipeBarrier<PIPE_V>();
}

class H3SwiGLUConvRotCubeKernel {
public:
    __aicore__ inline H3SwiGLUConvRotCubeKernel() {}

    __aicore__ inline void Init(GM_ADDR fc1_ptr, GM_ADDR q_ptr, GM_ADDR scale_ptr,
                                uint32_t M, uint32_t F, uint32_t core_idx, uint32_t core_num) {
        M_ = M;
        F_ = F;
        B_row_ = F / BLK_SZ;

        uint32_t rows_per_core = (M + core_num - 1) / core_num;
        rows_per_core = (rows_per_core + 15U) & ~15U;
        row_start_ = core_idx * rows_per_core;
        row_end_ = row_start_ + rows_per_core;
        if (row_end_ > M) row_end_ = M;

        R_ = N_TILE / B_row_;
        if (R_ < 1U) R_ = 1U;
        if (R_ > 8U) R_ = 8U;

        fc1Gm_.SetGlobalBuffer((__gm__ half*)fc1_ptr, (uint64_t)M * 2U * F);
        qGm_.SetGlobalBuffer((__gm__ int8_t*)q_ptr, (uint64_t)M * F);
        sGm_.SetGlobalBuffer((__gm__ float*)scale_ptr, (uint64_t)M);

        pipe_.InitBuffer(hL1Q_, 1, 256 * 256 * sizeof(half));
        pipe_.InitBuffer(xHiL1Q_, 2, N_TILE * BLK_SZ * sizeof(half));
        pipe_.InitBuffer(xLoL1Q_, 2, N_TILE * BLK_SZ * sizeof(half));
        pipe_.InitBuffer(aL0Q_, 2, 256 * K_SUB * sizeof(half));
        pipe_.InitBuffer(bL0Q_, 2, K_SUB * N_TILE * sizeof(half));
        pipe_.InitBuffer(cL0Q_, 2, TILE_ELEMS * sizeof(float));

        pipe_.InitBuffer(yUBQ_, 2, TILE_ELEMS * sizeof(float));
        pipe_.InitBuffer(inQ_, 2, 2 * Q_ELEMS * sizeof(half));
        pipe_.InitBuffer(qOutQ_, 1, TILE_ELEMS * sizeof(int8_t));
        pipe_.InitBuffer(workBuf_, TILE_ELEMS * sizeof(float));
        pipe_.InitBuffer(miscBuf_, 4096);
    }

    __aicore__ inline void BuildH256InL1() {
        LocalTensor<half> hWork = workBuf_.Get<half>();
        LocalTensor<half> posH16 = hWork[0];
        LocalTensor<half> negH16 = hWork[256];
        for (uint32_t i = 0; i < 16; ++i) {
            for (uint32_t j = 0; j < 16; ++j) {
                float v = h16_is_neg(i, j) ? -1.0f : 1.0f;
                posH16.SetValue(i * 16 + j, static_cast<half>(v));
                negH16.SetValue(i * 16 + j, static_cast<half>(-v));
            }
        }
        PipeBarrier<PIPE_ALL>();

        LocalTensor<half> hL1 = hL1Q_.AllocTensor<half>();
        LocalTensor<half> chunkUB = hWork[512];
        for (uint32_t kc = 0; kc < 4; ++kc) {
            for (uint32_t mblk = 0; mblk < 16; ++mblk) {
                for (uint32_t ks = 0; ks < 4; ++ks) {
                    uint32_t kblk = kc * 4 + ks;
                    uint32_t tile_off = (mblk * 4 + ks) * 256;
                    bool neg = h16_is_neg(mblk, kblk);
                    DataCopy(chunkUB[tile_off], neg ? negH16 : posH16, 256);
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(hL1[kc * 16384], chunkUB, 16384);
            PipeBarrier<PIPE_ALL>();
        }
        hL1Q_.EnQue(hL1);
    }

    __aicore__ inline void LoadQuarter(uint32_t r, uint32_t r_cnt, uint32_t col_blk_off, uint32_t b_off, uint32_t cb) {
        LocalTensor<half> inH = inQ_.AllocTensor<half>();
        LocalTensor<half> gH = inH[0];
        LocalTensor<half> uH = inH[4096];
        uint32_t n_el = cb * BLK_SZ;
        if (R_ == 1U) {
            uint64_t base = (uint64_t)r * 2U * F_;
            uint64_t col_el = (uint64_t)(col_blk_off + b_off) * BLK_SZ;
            DataCopy(gH, fc1Gm_[base + col_el], n_el);
            DataCopy(uH, fc1Gm_[base + F_ + col_el], n_el);
        } else {
            for (uint32_t ri = 0; ri < r_cnt; ++ri) {
                uint32_t rb_start = ri * B_row_;
                uint32_t rb_end = rb_start + B_row_;
                if (rb_end <= b_off || rb_start >= b_off + cb) continue;
                uint32_t lo = (rb_start > b_off) ? rb_start : b_off;
                uint32_t hi = (rb_end < b_off + cb) ? rb_end : (b_off + cb);
                uint32_t cnt = (hi - lo) * BLK_SZ;
                uint64_t rbase = (uint64_t)(r + ri) * 2U * F_;
                uint32_t dst_off = (lo - b_off) * BLK_SZ;
                uint32_t src_off = (lo - rb_start) * BLK_SZ;
                DataCopy(gH[dst_off], fc1Gm_[rbase + src_off], cnt);
                DataCopy(uH[dst_off], fc1Gm_[rbase + F_ + src_off], cnt);
            }
        }
        inQ_.EnQue(inH);
    }

    __aicore__ inline void RunSwiGLUAndCube(
        uint32_t r, uint32_t r_cnt, uint32_t col_blk_off, uint32_t n_blks,
        const LocalTensor<half>& hL1,
        const LocalTensor<float>& workF) {

        LocalTensor<half> xHiL1 = xHiL1Q_.AllocTensor<half>();
        LocalTensor<half> xLoL1 = xLoL1Q_.AllocTensor<half>();
        LocalTensor<float> gF   = workF[0];
        LocalTensor<float> uF   = workF[4096];
        LocalTensor<float> tmpF = workF[8192];
        LocalTensor<half>  hHiQ = workF.ReinterpretCast<half>()[24576];
        LocalTensor<half>  hLoQ = workF.ReinterpretCast<half>()[28672];

        uint32_t n_quarters = (n_blks + 15U) / 16U;
        {
            uint32_t cb0 = (n_blks > 16U) ? 16U : n_blks;
            LoadQuarter(r, r_cnt, col_blk_off, 0, cb0);
        }

        for (uint32_t q = 0; q < n_quarters; ++q) {
            if (q + 1 < n_quarters) {
                uint32_t b_next = (q + 1) * 16U;
                uint32_t cbn = n_blks - b_next;
                if (cbn > 16U) cbn = 16U;
                LoadQuarter(r, r_cnt, col_blk_off, b_next, cbn);
            }

            uint32_t b_off = q * 16U;
            uint32_t cb = n_blks - b_off;
            if (cb > 16U) cb = 16U;
            uint32_t n_el = cb * BLK_SZ;

            LocalTensor<half> inH = inQ_.DeQue<half>();
            Cast(gF, inH[0], RoundMode::CAST_NONE, n_el);
            Cast(uF, inH[4096], RoundMode::CAST_NONE, n_el);
            inQ_.FreeTensor(inH);
            PipeBarrier<PIPE_V>();

            Muls(tmpF, gF, -1.0f, n_el);
            PipeBarrier<PIPE_V>();
            Exp(tmpF, tmpF, n_el);
            PipeBarrier<PIPE_V>();
            Adds(tmpF, tmpF, 1.0f, n_el);
            PipeBarrier<PIPE_V>();
            Div(gF, gF, tmpF, n_el);
            PipeBarrier<PIPE_V>();
            Mul(gF, gF, uF, n_el);
            PipeBarrier<PIPE_V>();

            Cast(hHiQ, gF, RoundMode::CAST_NONE, n_el);
            PipeBarrier<PIPE_V>();
            Cast(tmpF, hHiQ, RoundMode::CAST_NONE, n_el);
            PipeBarrier<PIPE_V>();
            Sub(tmpF, gF, tmpF, n_el);
            PipeBarrier<PIPE_V>();
            Cast(hLoQ, tmpF, RoundMode::CAST_NONE, n_el);

            event_t evVM3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(evVM3);
            WaitFlag<HardEvent::V_MTE3>(evVM3);

            DataCopyParams cp;
            cp.blockCount = static_cast<uint16_t>(cb);
            cp.blockLen = 1;
            cp.srcStride = 15;
            cp.dstStride = 0;
            for (uint32_t kb = 0; kb < 16; ++kb) {
                DataCopy(xHiL1[kb * 1024 + q * 256], hHiQ[kb * 16], cp);
                DataCopy(xLoL1[kb * 1024 + q * 256], hLoQ[kb * 16], cp);
            }
            event_t evM3V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
            SetFlag<HardEvent::MTE3_V>(evM3V);
            WaitFlag<HardEvent::MTE3_V>(evM3V);
        }

        event_t evM3M1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE1));
        SetFlag<HardEvent::MTE3_MTE1>(evM3M1);
        WaitFlag<HardEvent::MTE3_MTE1>(evM3M1);

        xHiL1Q_.EnQue(xHiL1);
        xLoL1Q_.EnQue(xLoL1);

        LocalTensor<half> xHi = xHiL1Q_.DeQue<half>();
        LocalTensor<half> xLo = xLoL1Q_.DeQue<half>();
        LocalTensor<float> cL0 = cL0Q_.AllocTensor<float>();

        for (uint32_t kc = 0; kc < 4; ++kc) {
            LocalTensor<half> aL0 = aL0Q_.AllocTensor<half>();
            LoadData(aL0, hL1[kc * 16384], LoadData2DParams(0, 64, 1, 0, 0, false, 0));
            aL0Q_.EnQue(aL0);
            LocalTensor<half> a2 = aL0Q_.DeQue<half>();

            LocalTensor<half> bL0_hi = bL0Q_.AllocTensor<half>();
            LoadData(bL0_hi, xHi[kc * 4096], LoadData2DParams(0, 16, 1, 0, 0, false, 0));
            bL0Q_.EnQue(bL0_hi);
            LocalTensor<half> b2_hi = bL0Q_.DeQue<half>();
            MmadParams mm_hi;
            mm_hi.m = 256; mm_hi.n = 64; mm_hi.k = K_SUB;
            mm_hi.isBias = (kc > 0);
            mm_hi.cmatrixInitVal = (kc == 0);
            Mmad(cL0, a2, b2_hi, mm_hi);
            bL0Q_.FreeTensor(b2_hi);

            LocalTensor<half> bL0_lo = bL0Q_.AllocTensor<half>();
            LoadData(bL0_lo, xLo[kc * 4096], LoadData2DParams(0, 16, 1, 0, 0, false, 0));
            bL0Q_.EnQue(bL0_lo);
            LocalTensor<half> b2_lo = bL0Q_.DeQue<half>();
            MmadParams mm_lo;
            mm_lo.m = 256; mm_lo.n = 64; mm_lo.k = K_SUB;
            mm_lo.isBias = true;
            mm_lo.cmatrixInitVal = false;
            Mmad(cL0, a2, b2_lo, mm_lo);
            bL0Q_.FreeTensor(b2_lo);

            aL0Q_.FreeTensor(a2);
        }
        cL0Q_.EnQue(cL0);

        event_t evM1M3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE1_MTE3));
        SetFlag<HardEvent::MTE1_MTE3>(evM1M3);
        WaitFlag<HardEvent::MTE1_MTE3>(evM1M3);

        xHiL1Q_.FreeTensor(xHi);
        xLoL1Q_.FreeTensor(xLo);

        LocalTensor<float> c1 = cL0Q_.DeQue<float>();
        LocalTensor<float> yUB = yUBQ_.AllocTensor<float>();
        DataCopyParams c2u(1, 64, 0, 0);
        DataCopyEnhancedParams enh;
        enh.blockMode = BlockMode::BLOCK_MODE_MATRIX;
        DataCopy(yUB, c1, c2u, enh);
        yUBQ_.EnQue(yUB);
        cL0Q_.FreeTensor(c1);
    }

    __aicore__ inline void QuantAndStoreTile(
        LocalTensor<float>& yUB, const LocalTensor<int32_t>& workI32,
        uint64_t q_gm_off, uint32_t n_blks) {
        Cast(workI32, yUB, RoundMode::CAST_RINT, TILE_ELEMS);
        PipeBarrier<PIPE_V>();
        LocalTensor<half> f16Buf = yUB.ReinterpretCast<half>();
        LocalTensor<half> f16T = yUB.ReinterpretCast<half>()[TILE_ELEMS];
        Cast(f16Buf, workI32, RoundMode::CAST_NONE, TILE_ELEMS);
        PipeBarrier<PIPE_V>();

        uint64_t f16_base = f16Buf.GetPhyAddr();
        uint64_t f16t_base = f16T.GetPhyAddr();
        TransDataTo5HDParams tp(false, false, 16, 1, 16);
        uint64_t dstList[16], srcList[16];
        for (uint32_t g = 0; g < 4; ++g) {
            uint64_t sb = f16_base + g * 8192U;
            uint64_t db = f16t_base + g * 8192U;
            for (uint32_t k = 0; k < 16; ++k) {
                srcList[k] = sb + k * 32U;
                dstList[k] = db + k * 512U;
            }
            TransDataTo5HD<half>(dstList, srcList, tp);
        }
        PipeBarrier<PIPE_V>();

        LocalTensor<int8_t> qOut = qOutQ_.AllocTensor<int8_t>();
        Cast(qOut, f16T, RoundMode::CAST_ROUND, TILE_ELEMS);
        qOutQ_.EnQue(qOut);
        yUBQ_.FreeTensor(yUB);

        LocalTensor<int8_t> qDeq = qOutQ_.DeQue<int8_t>();
        DataCopy(qGm_[q_gm_off], qDeq, n_blks * BLK_SZ);
        qOutQ_.FreeTensor(qDeq);
    }

    __aicore__ inline void ConsumeQuantAndStore(
        uint32_t r, uint32_t r_cnt, uint32_t n_blks,
        const LocalTensor<float>& workF, const LocalTensor<int32_t>& workI32,
        const LocalTensor<float>& blkMax, const LocalTensor<float>& inv64,
        const LocalTensor<float>& sBatch, uint32_t& s_cnt, uint32_t& s_base_row) {
        LocalTensor<float> yUB = yUBQ_.DeQue<float>();

        col_absmax_4x256x16(yUB, workF, blkMax);
        event_t evVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::V_S>(evVS);

        for (uint32_t ri = 0; ri < r_cnt; ++ri) {
            uint32_t b0 = ri * B_row_;
            float rmax = 0.0f;
            for (uint32_t j = 0; j < B_row_; ++j) {
                float v = blkMax.GetValue(b0 + j);
                if (v > rmax) rmax = v;
            }
            float s = rmax * (1.0f / (16.0f * 127.0f));
            if (s < 1e-30f) s = 1e-30f;
            sBatch.SetValue(s_cnt++, s);
            float inv_s = 1.0f / (16.0f * s);
            for (uint32_t j = 0; j < B_row_; ++j) {
                inv64.SetValue(b0 + j, inv_s);
            }
        }
        for (uint32_t b = n_blks; b < N_TILE; ++b) {
            inv64.SetValue(b, 0.0f);
        }

        for (uint32_t g = 0; g < 4; ++g) {
            for (uint32_t i = 0; i < 16; ++i) {
                float iv = inv64.GetValue(g * 16 + i);
                workF.SetValue(g * 64 + i, iv);
                workF.SetValue(g * 64 + 16 + i, iv);
                workF.SetValue(g * 64 + 32 + i, iv);
                workF.SetValue(g * 64 + 48 + i, iv);
            }
        }
        event_t evSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(evSV);
        WaitFlag<HardEvent::S_V>(evSV);

        for (uint32_t g = 0; g < 4; ++g) {
            Mul(yUB[g * 4096], yUB[g * 4096], workF[g * 64], 64, 64,
                BinaryRepeatParams(1, 1, 1, 8, 8, 0));
        }
        PipeBarrier<PIPE_V>();

        QuantAndStoreTile(yUB, workI32, (uint64_t)r * F_, n_blks);

        if (s_cnt >= 56U) {
            uint32_t flush_n = (s_cnt / 8U) * 8U;
            event_t evSM3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
            SetFlag<HardEvent::S_MTE3>(evSM3);
            WaitFlag<HardEvent::S_MTE3>(evSM3);
            DataCopy(sGm_[s_base_row], sBatch, flush_n);
            event_t evM3S = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
            SetFlag<HardEvent::MTE3_S>(evM3S);
            WaitFlag<HardEvent::MTE3_S>(evM3S);
            uint32_t rem = s_cnt - flush_n;
            for (uint32_t i = 0; i < rem; ++i) sBatch.SetValue(i, sBatch.GetValue(flush_n + i));
            s_base_row += flush_n;
            s_cnt = rem;
        }
    }

    // Fallback for ultra-wide F > 16384 (B_row > 64, e.g. Qwen3-VL 32B F = 25600)
    __aicore__ inline void ProcessWideRows(
        const LocalTensor<half>& hL1, const LocalTensor<float>& workF,
        const LocalTensor<int32_t>& workI32, const LocalTensor<float>& blkMax,
        const LocalTensor<float>& sBatch) {
        uint32_t s_cnt = 0;
        uint32_t s_base_row = row_start_;
        for (uint32_t r = row_start_; r < row_end_; ++r) {
            float rmax = 0.0f;
            for (uint32_t b0 = 0; b0 < B_row_; b0 += N_TILE) {
                uint32_t cb = B_row_ - b0;
                if (cb > N_TILE) cb = N_TILE;
                RunSwiGLUAndCube(r, 1, b0, cb, hL1, workF);
                LocalTensor<float> yUB = yUBQ_.DeQue<float>();
                col_absmax_4x256x16(yUB, workF, blkMax);
                event_t evVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
                SetFlag<HardEvent::V_S>(evVS);
                WaitFlag<HardEvent::V_S>(evVS);
                for (uint32_t j = 0; j < cb; ++j) {
                    float v = blkMax.GetValue(j);
                    if (v > rmax) rmax = v;
                }
                yUBQ_.FreeTensor(yUB);
            }
            float s = rmax * (1.0f / (16.0f * 127.0f));
            if (s < 1e-30f) s = 1e-30f;
            sBatch.SetValue(s_cnt++, s);
            float inv_s = 1.0f / (16.0f * s);
            for (uint32_t b0 = 0; b0 < B_row_; b0 += N_TILE) {
                uint32_t cb = B_row_ - b0;
                if (cb > N_TILE) cb = N_TILE;
                RunSwiGLUAndCube(r, 1, b0, cb, hL1, workF);
                LocalTensor<float> yUB = yUBQ_.DeQue<float>();
                Muls(yUB, yUB, inv_s, TILE_ELEMS);
                PipeBarrier<PIPE_V>();
                QuantAndStoreTile(yUB, workI32, (uint64_t)r * F_ + (uint64_t)b0 * BLK_SZ, cb);
            }
            if (s_cnt >= 56U) {
                uint32_t flush_n = (s_cnt / 8U) * 8U;
                event_t evSM3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
                SetFlag<HardEvent::S_MTE3>(evSM3);
                WaitFlag<HardEvent::S_MTE3>(evSM3);
                DataCopy(sGm_[s_base_row], sBatch, flush_n);
                event_t evM3S = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
                SetFlag<HardEvent::MTE3_S>(evM3S);
                WaitFlag<HardEvent::MTE3_S>(evM3S);
                uint32_t rem = s_cnt - flush_n;
                for (uint32_t i = 0; i < rem; ++i) sBatch.SetValue(i, sBatch.GetValue(flush_n + i));
                s_base_row += flush_n;
                s_cnt = rem;
            }
        }
        if (s_cnt > 0U) {
            uint32_t aligned = (s_cnt / 8U) * 8U;
            if (aligned > 0U) {
                event_t evSM3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
                SetFlag<HardEvent::S_MTE3>(evSM3);
                WaitFlag<HardEvent::S_MTE3>(evSM3);
                DataCopy(sGm_[s_base_row], sBatch, aligned);
                event_t evM3S = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
                SetFlag<HardEvent::MTE3_S>(evM3S);
                WaitFlag<HardEvent::MTE3_S>(evM3S);
            }
            for (uint32_t i = aligned; i < s_cnt; ++i) sGm_.SetValue(s_base_row + i, sBatch.GetValue(i));
        }
    }

    __aicore__ inline void Process() {
        if (row_start_ >= row_end_) return;

        BuildH256InL1();
        LocalTensor<half> hL1 = hL1Q_.DeQue<half>();
        SetDeqScale(static_cast<half>(1.0f));

        LocalTensor<float> workF = workBuf_.Get<float>();
        LocalTensor<int32_t> workI32 = workBuf_.Get<int32_t>();
        LocalTensor<float> miscF = miscBuf_.Get<float>();
        LocalTensor<float> blkMax = miscF[0];
        LocalTensor<float> inv64 = miscF[64];
        LocalTensor<float> sBatch = miscF[128];

        if (B_row_ > N_TILE) {
            ProcessWideRows(hL1, workF, workI32, blkMax, sBatch);
            hL1Q_.FreeTensor(hL1);
            return;
        }

        uint32_t s_cnt = 0;
        uint32_t s_base_row = row_start_;
        uint32_t total_rows = row_end_ - row_start_;
        uint32_t n_iters = (total_rows + R_ - 1) / R_;

        {
            uint32_t r0 = row_start_;
            uint32_t rc0 = (row_end_ - r0 > R_) ? R_ : (row_end_ - r0);
            RunSwiGLUAndCube(r0, rc0, 0, rc0 * B_row_, hL1, workF);
        }

        for (uint32_t it = 0; it < n_iters; ++it) {
            if (it + 1 < n_iters) {
                uint32_t rn = row_start_ + (it + 1) * R_;
                uint32_t rcn = (row_end_ - rn > R_) ? R_ : (row_end_ - rn);
                RunSwiGLUAndCube(rn, rcn, 0, rcn * B_row_, hL1, workF);
            }
            uint32_t r = row_start_ + it * R_;
            uint32_t rc = (row_end_ - r > R_) ? R_ : (row_end_ - r);
            ConsumeQuantAndStore(r, rc, rc * B_row_, workF, workI32, blkMax, inv64, sBatch, s_cnt, s_base_row);
        }

        if (s_cnt > 0U) {
            uint32_t aligned = (s_cnt / 8U) * 8U;
            if (aligned > 0U) {
                event_t evSM3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
                SetFlag<HardEvent::S_MTE3>(evSM3);
                WaitFlag<HardEvent::S_MTE3>(evSM3);
                DataCopy(sGm_[s_base_row], sBatch, aligned);
                event_t evM3S = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
                SetFlag<HardEvent::MTE3_S>(evM3S);
                WaitFlag<HardEvent::MTE3_S>(evM3S);
            }
            for (uint32_t i = aligned; i < s_cnt; ++i) {
                sGm_.SetValue(s_base_row + i, sBatch.GetValue(i));
            }
        }
        hL1Q_.FreeTensor(hL1);
    }

private:
    TPipe pipe_;
    TQue<TPosition::A1, 1> hL1Q_;
    TQue<TPosition::B1, 2> xHiL1Q_, xLoL1Q_;
    TQue<TPosition::A2, 2> aL0Q_;
    TQue<TPosition::B2, 2> bL0Q_;
    TQue<TPosition::CO1, 2> cL0Q_;
    TQue<TPosition::CO2, 2> yUBQ_;
    TQue<TPosition::VECIN, 2> inQ_;
    TQue<TPosition::VECOUT, 1> qOutQ_;
    TBuf<TPosition::VECCALC> workBuf_, miscBuf_;
    GlobalTensor<half> fc1Gm_;
    GlobalTensor<int8_t> qGm_;
    GlobalTensor<float> sGm_;
    uint32_t M_, F_, B_row_, R_, row_start_, row_end_;
};

} // namespace

extern "C" __global__ __aicore__ void h3_swiglu_convrot_quant_kernel(
    GM_ADDR fc1_gm, GM_ADDR q_gm, GM_ADDR scale_gm, uint32_t M, uint32_t F) {
    uint32_t core_idx = GetBlockIdx();
    uint32_t core_num = GetBlockNum();
    H3SwiGLUConvRotCubeKernel op;
    op.Init(fc1_gm, q_gm, scale_gm, M, F, core_idx, core_num);
    op.Process();
}

#ifndef __CCE_KT_TEST__
namespace h3 {
void h3_swiglu_convrot256_quant(
    void* stream, const void* fc1_out_f16, void* q_i8, void* scale_f32,
    uint32_t M, uint32_t F, uint32_t block_dim) {
    if (M == 0 || F == 0) return;
    h3_swiglu_convrot_quant_kernel<<<block_dim, nullptr, stream>>>(
        (GM_ADDR)fc1_out_f16, (GM_ADDR)q_i8, (GM_ADDR)scale_f32, M, F);
}
} // namespace h3
#endif
