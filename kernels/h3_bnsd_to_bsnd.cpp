#include "h3_kernel_common.h"
#include "h3_kernels.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void h3_bnsd_to_bsnd_kernel(
    GM_ADDR in_gm, GM_ADDR out_gm, uint32_t M, uint32_t H, uint32_t Dh) {
    uint32_t cid = GetBlockIdx();
    uint32_t ncores = GetBlockNum();
    if (M == 0 || H == 0 || Dh == 0) return;

    uint32_t per = (M + ncores - 1U) / ncores;
    uint32_t t_start = cid * per;
    if (t_start >= M) return;
    uint32_t t_end = t_start + per;
    if (t_end > M) t_end = M;
    uint32_t my_tokens = t_end - t_start;

    uint32_t HD = H * Dh;
    uint32_t T_blk = 57344U / HD;
    if (T_blk > 16U) T_blk = 16U;
    if (T_blk < 1U) T_blk = 1U;

    GlobalTensor<half> inG, outG;
    inG.SetGlobalBuffer((__gm__ half*)in_gm, (uint64_t)H * M * Dh);
    outG.SetGlobalBuffer((__gm__ half*)out_gm, (uint64_t)M * HD);

    TPipe pipe;
    TBuf<TPosition::VECCALC> bTile0, bTile1;
    pipe.InitBuffer(bTile0, T_blk * HD * sizeof(half));
    pipe.InitBuffer(bTile1, T_blk * HD * sizeof(half));
    LocalTensor<half> tile[2] = {bTile0.Get<half>(), bTile1.Get<half>()};

    uint16_t dh_blks = (uint16_t)(Dh / 16U);
    uint16_t dst_stride = (uint16_t)((H - 1U) * dh_blks);
    uint32_t num_iters = (my_tokens + T_blk - 1U) / T_blk;

    for (uint32_t it = 0; it < num_iters; ++it) {
        uint32_t slot = it & 1U;
        uint32_t t0 = t_start + it * T_blk;
        uint32_t cnt = t_end - t0;
        if (cnt > T_blk) cnt = T_blk;

        if (it >= 2U) {
            if (slot == 0U) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
            else            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
        }

        DataCopyParams p_in((uint16_t)cnt, dh_blks, 0, dst_stride);
        for (uint32_t h = 0; h < H; ++h) {
            DataCopy(tile[slot][h * Dh], inG[((uint64_t)h * M + t0) * Dh], p_in);
        }

        if (slot == 0U) {
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        } else {
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
        }

        DataCopy(outG[(uint64_t)t0 * HD], tile[slot], cnt * HD);

        if (slot == 0U) SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        else            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    }

    if (num_iters >= 1U) {
        if (((num_iters - 1U) & 1U) == 0U) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        else                               WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    }
    if (num_iters >= 2U) {
        if (((num_iters - 2U) & 1U) == 0U) WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
        else                               WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    }
}

#ifndef ASCENDC_CPU_DEBUG
namespace h3 {
void h3_bnsd_to_bsnd(
    void* stream, const void* attn_bnsd_f16, void* out_bsnd_f16,
    uint32_t M, uint32_t H, uint32_t Dh, uint32_t block_dim) {
    if (M == 0 || H == 0 || Dh == 0) return;
    h3_bnsd_to_bsnd_kernel<<<block_dim, nullptr, stream>>>(
        (GM_ADDR)attn_bnsd_f16, (GM_ADDR)out_bsnd_f16, M, H, Dh);
}
} // namespace h3
#endif
