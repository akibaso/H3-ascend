#include "h3_kernel_common.h"
#include "h3_kernels.h"

using namespace AscendC;
using namespace h3_dev;

__aicore__ inline void adaln_load_mod_row(
    GlobalTensor<half>& modG,
    LocalTensor<half>& modH0, LocalTensor<half>& modH1,
    LocalTensor<float>& shiftF, LocalTensor<float>& effF,
    LocalTensor<float>& auxF,
    int32_t mr, uint64_t mod_stride, uint32_t slot0, uint32_t slot1,
    uint32_t D, uint32_t has_aux) {
    uint64_t base = (uint64_t)mr * mod_stride;
    DataCopy(modH0, modG[base + (uint64_t)slot0 * D], D);
    DataCopy(modH1, modG[base + (uint64_t)slot1 * D], D);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
    Cast(shiftF, modH0, RoundMode::CAST_NONE, D);
    Cast(effF,   modH1, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();
    Adds(effF, effF, 1.0f, D);
    PipeBarrier<PIPE_V>();
    if (has_aux) {
        Mul(effF, effF, auxF, D);
        PipeBarrier<PIPE_V>();
    }
    SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
}

__aicore__ inline void adaln_load_gate_row(
    GlobalTensor<half>& modG, LocalTensor<half>& modH, LocalTensor<float>& gateF,
    int32_t mr, uint64_t mod_stride, uint32_t slot0, uint32_t D) {
    DataCopy(modH, modG[(uint64_t)mr * mod_stride + (uint64_t)slot0 * D], D);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
    Cast(gateF, modH, RoundMode::CAST_NONE, D);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
}

extern "C" __global__ __aicore__ void h3_adaln_modulate_kernel(
    GM_ADDR x_gm, GM_ADDR aux_gm, GM_ADDR mod_gm, GM_ADDR row_idx_gm, GM_ADDR out_gm,
    uint32_t M, uint32_t D, uint32_t mode, uint32_t has_aux, uint32_t has_row_idx,
    uint32_t mod_slots, uint32_t slot0, uint32_t slot1, float eps) {
    uint32_t cid = GetBlockIdx();
    uint32_t ncores = GetBlockNum();
    if (M == 0 || D == 0) return;

    uint32_t per = (M + ncores - 1U) / ncores;
    uint32_t r0 = cid * per;
    if (r0 >= M) return;
    uint32_t r1 = r0 + per;
    if (r1 > M) r1 = M;
    uint32_t my_rows = r1 - r0;

    GlobalTensor<half> xG, auxG, modG, outG;
    GlobalTensor<int32_t> idxG;
    xG.SetGlobalBuffer((__gm__ half*)x_gm, (uint64_t)M * D);
    outG.SetGlobalBuffer((__gm__ half*)out_gm, (uint64_t)M * D);
    modG.SetGlobalBuffer((__gm__ half*)mod_gm, (uint64_t)1024U * mod_slots * D);
    if (has_aux) {
        auxG.SetGlobalBuffer((__gm__ half*)aux_gm, (mode == 0U) ? (uint64_t)D : (uint64_t)M * D);
    }
    if (has_row_idx) {
        idxG.SetGlobalBuffer((__gm__ int32_t*)row_idx_gm, M);
    }

    TPipe pipe;
    uint64_t mod_stride = (uint64_t)mod_slots * D;
    int32_t last_row = -1;

    if (mode == 0U) {
        TBuf<TPosition::VECCALC> bXH0, bXH1, bOH0, bOH1, bModH0, bModH1, bXF, bSqF, bAuxF, bShiftF, bEffF;
        TBuf<TPosition::VECCALC> bRed, bV8, bR8, bT8;
        pipe.InitBuffer(bXH0,    D * sizeof(half));
        pipe.InitBuffer(bXH1,    D * sizeof(half));
        pipe.InitBuffer(bOH0,    D * sizeof(half));
        pipe.InitBuffer(bOH1,    D * sizeof(half));
        pipe.InitBuffer(bModH0,  D * sizeof(half));
        pipe.InitBuffer(bModH1,  D * sizeof(half));
        pipe.InitBuffer(bXF,     D * sizeof(float));
        pipe.InitBuffer(bSqF,    D * sizeof(float));
        pipe.InitBuffer(bAuxF,   D * sizeof(float));
        pipe.InitBuffer(bShiftF, D * sizeof(float));
        pipe.InitBuffer(bEffF,   D * sizeof(float));
        pipe.InitBuffer(bRed,    256U * sizeof(float));
        pipe.InitBuffer(bV8,     8U * sizeof(float));
        pipe.InitBuffer(bR8,     8U * sizeof(float));
        pipe.InitBuffer(bT8,     8U * sizeof(float));

        LocalTensor<half>  xH[2]  = {bXH0.Get<half>(), bXH1.Get<half>()};
        LocalTensor<half>  oH[2]  = {bOH0.Get<half>(), bOH1.Get<half>()};
        LocalTensor<half>  modH0  = bModH0.Get<half>();
        LocalTensor<half>  modH1  = bModH1.Get<half>();
        LocalTensor<float> xF     = bXF.Get<float>();
        LocalTensor<float> sqF    = bSqF.Get<float>();
        LocalTensor<float> auxF   = bAuxF.Get<float>();
        LocalTensor<float> shiftF = bShiftF.Get<float>();
        LocalTensor<float> effF   = bEffF.Get<float>();
        LocalTensor<float> redA   = bRed.Get<float>();
        LocalTensor<float> v8     = bV8.Get<float>();
        LocalTensor<float> r8     = bR8.Get<float>();
        LocalTensor<float> t8     = bT8.Get<float>();

        if (has_aux) {
            DataCopy(modH0, auxG, D);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
            Cast(auxF, modH0, RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
        }

        int32_t mr0 = has_row_idx ? idxG.GetValue(r0) : 0;
        adaln_load_mod_row(modG, modH0, modH1, shiftF, effF, auxF, mr0, mod_stride, slot0, slot1, D, has_aux);
        last_row = mr0;
        float inv_D = 1.0f / (float)(int32_t)D;

        DataCopy(xH[0], xG[(uint64_t)r0 * D], D);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        for (uint32_t it = 0; it < my_rows; ++it) {
            uint32_t m = r0 + it;
            uint32_t slot = it & 1U;
            uint32_t nslot = slot ^ 1U;

            int32_t mr = has_row_idx ? idxG.GetValue(m) : 0;
            if (mr != last_row) {
                adaln_load_mod_row(modG, modH0, modH1, shiftF, effF, auxF, mr, mod_stride, slot0, slot1, D, has_aux);
                last_row = mr;
            }

            if (it + 1U < my_rows) {
                if (it >= 1U) {
                    if (nslot == 0U) WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                    else             WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                }
                DataCopy(xH[nslot], xG[(uint64_t)(m + 1U) * D], D);
                if (nslot == 0U) SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                else             SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }

            if (slot == 0U) WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            else            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

            Cast(xF, xH[slot], RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            if (slot == 0U) SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            else            SetFlag<HardEvent::V_MTE2>(EVENT_ID3);

            Mul(sqF, xF, xF, D);
            PipeBarrier<PIPE_V>();
            float mean_sq = reduce_sum_f32(sqF, redA, D) * inv_D;
            float inv_rms = rsqrt_scalar_f32(mean_sq + eps, v8, r8, t8);

            Muls(xF, xF, inv_rms, D);
            PipeBarrier<PIPE_V>();
            Mul(xF, xF, effF, D);
            PipeBarrier<PIPE_V>();
            Add(xF, xF, shiftF, D);
            PipeBarrier<PIPE_V>();

            if (slot == 0U) {
                if (it >= 2U) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                Cast(oH[0], xF, RoundMode::CAST_NONE, D);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(outG[(uint64_t)m * D], oH[0], D);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
            } else {
                if (it >= 2U) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
                Cast(oH[1], xF, RoundMode::CAST_NONE, D);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                DataCopy(outG[(uint64_t)m * D], oH[1], D);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
            }
        }
        if (my_rows >= 1U) {
            uint32_t s = (my_rows - 1U) & 1U;
            if (s == 0U) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); WaitFlag<HardEvent::V_MTE2>(EVENT_ID2); }
            else         { WaitFlag<HardEvent::MTE3_V>(EVENT_ID3); WaitFlag<HardEvent::V_MTE2>(EVENT_ID3); }
        }
        if (my_rows >= 2U) {
            uint32_t s = (my_rows - 2U) & 1U;
            if (s == 0U) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); WaitFlag<HardEvent::V_MTE2>(EVENT_ID2); }
            else         { WaitFlag<HardEvent::MTE3_V>(EVENT_ID3); WaitFlag<HardEvent::V_MTE2>(EVENT_ID3); }
        }
    } else {
        TBuf<TPosition::VECCALC> bXH0, bXH1, bYH0, bYH1, bOH0, bOH1, bModH, bXF, bYF, bGateF;
        pipe.InitBuffer(bXH0,   D * sizeof(half));
        pipe.InitBuffer(bXH1,   D * sizeof(half));
        pipe.InitBuffer(bYH0,   D * sizeof(half));
        pipe.InitBuffer(bYH1,   D * sizeof(half));
        pipe.InitBuffer(bOH0,   D * sizeof(half));
        pipe.InitBuffer(bOH1,   D * sizeof(half));
        pipe.InitBuffer(bModH,  D * sizeof(half));
        pipe.InitBuffer(bXF,    D * sizeof(float));
        pipe.InitBuffer(bYF,    D * sizeof(float));
        pipe.InitBuffer(bGateF, D * sizeof(float));

        LocalTensor<half>  xH[2] = {bXH0.Get<half>(), bXH1.Get<half>()};
        LocalTensor<half>  yH[2] = {bYH0.Get<half>(), bYH1.Get<half>()};
        LocalTensor<half>  oH[2] = {bOH0.Get<half>(), bOH1.Get<half>()};
        LocalTensor<half>  modH  = bModH.Get<half>();
        LocalTensor<float> xF    = bXF.Get<float>();
        LocalTensor<float> yF    = bYF.Get<float>();
        LocalTensor<float> gateF = bGateF.Get<float>();

        int32_t mr0 = has_row_idx ? idxG.GetValue(r0) : 0;
        adaln_load_gate_row(modG, modH, gateF, mr0, mod_stride, slot0, D);
        last_row = mr0;

        DataCopy(xH[0], xG[(uint64_t)r0 * D], D);
        DataCopy(yH[0], auxG[(uint64_t)r0 * D], D);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        for (uint32_t it = 0; it < my_rows; ++it) {
            uint32_t m = r0 + it;
            uint32_t slot = it & 1U;
            uint32_t nslot = slot ^ 1U;

            int32_t mr = has_row_idx ? idxG.GetValue(m) : 0;
            if (mr != last_row) {
                adaln_load_gate_row(modG, modH, gateF, mr, mod_stride, slot0, D);
                last_row = mr;
            }

            if (it + 1U < my_rows) {
                if (it >= 1U) {
                    if (nslot == 0U) WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                    else             WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
                }
                DataCopy(xH[nslot], xG[(uint64_t)(m + 1U) * D], D);
                DataCopy(yH[nslot], auxG[(uint64_t)(m + 1U) * D], D);
                if (nslot == 0U) SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                else             SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }

            if (slot == 0U) WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            else            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

            Cast(xF, xH[slot], RoundMode::CAST_NONE, D);
            Cast(yF, yH[slot], RoundMode::CAST_NONE, D);
            PipeBarrier<PIPE_V>();
            if (slot == 0U) SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
            else            SetFlag<HardEvent::V_MTE2>(EVENT_ID3);

            Mul(yF, yF, gateF, D);
            PipeBarrier<PIPE_V>();
            Add(xF, xF, yF, D);
            PipeBarrier<PIPE_V>();

            if (slot == 0U) {
                if (it >= 2U) WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
                Cast(oH[0], xF, RoundMode::CAST_NONE, D);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(outG[(uint64_t)m * D], oH[0], D);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
            } else {
                if (it >= 2U) WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
                Cast(oH[1], xF, RoundMode::CAST_NONE, D);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                DataCopy(outG[(uint64_t)m * D], oH[1], D);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
            }
        }
        if (my_rows >= 1U) {
            uint32_t s = (my_rows - 1U) & 1U;
            if (s == 0U) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); WaitFlag<HardEvent::V_MTE2>(EVENT_ID2); }
            else         { WaitFlag<HardEvent::MTE3_V>(EVENT_ID3); WaitFlag<HardEvent::V_MTE2>(EVENT_ID3); }
        }
        if (my_rows >= 2U) {
            uint32_t s = (my_rows - 2U) & 1U;
            if (s == 0U) { WaitFlag<HardEvent::MTE3_V>(EVENT_ID2); WaitFlag<HardEvent::V_MTE2>(EVENT_ID2); }
            else         { WaitFlag<HardEvent::MTE3_V>(EVENT_ID3); WaitFlag<HardEvent::V_MTE2>(EVENT_ID3); }
        }
    }
}

#ifndef ASCENDC_CPU_DEBUG
namespace h3 {
void h3_adaln_modulate(
    void* stream, const void* x_f16, const void* norm_w_f16,
    const void* mod_table_f16, const void* row_idx_i32, void* out_f16,
    uint32_t M, uint32_t D, uint32_t mod_slots, uint32_t shift_slot,
    uint32_t scale_slot, float eps, uint32_t block_dim) {
    if (M == 0 || D == 0) return;
    h3_adaln_modulate_kernel<<<block_dim, nullptr, stream>>>(
        (GM_ADDR)x_f16, (GM_ADDR)norm_w_f16, (GM_ADDR)mod_table_f16,
        (GM_ADDR)row_idx_i32, (GM_ADDR)out_f16,
        M, D, 0U, norm_w_f16 != nullptr ? 1U : 0U, row_idx_i32 != nullptr ? 1U : 0U,
        mod_slots, shift_slot, scale_slot, eps);
}

void h3_gated_residual(
    void* stream, const void* res_f16, const void* y_f16,
    const void* mod_table_f16, const void* row_idx_i32, void* out_f16,
    uint32_t M, uint32_t D, uint32_t mod_slots, uint32_t gate_slot,
    uint32_t block_dim) {
    if (M == 0 || D == 0) return;
    h3_adaln_modulate_kernel<<<block_dim, nullptr, stream>>>(
        (GM_ADDR)res_f16, (GM_ADDR)y_f16, (GM_ADDR)mod_table_f16,
        (GM_ADDR)row_idx_i32, (GM_ADDR)out_f16,
        M, D, 1U, 1U, row_idx_i32 != nullptr ? 1U : 0U,
        mod_slots, gate_slot, 0U, 0.0f);
}
} // namespace h3
#endif
