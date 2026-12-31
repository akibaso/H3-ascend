#pragma once

#include "acl_env.h"
#include "op_cache.h"
#include "p2p_comm.h"
#include <cstdint>

namespace h3 {

class H3_API AttentionRunner {
public:
    AttentionRunner(AclEnv& env, OpCache& cache, P2PComm* p2p = nullptr);

    // Single-die FlashAttention in BNSD layout ([1, H, S, Dh] FP16).
    // Uses custom Ascend C H3FlashAttn2 when Dh == 128 (unlocks Skv > 65536 and
    // ~5x faster than CANN PFA_V3 on Ascend 310P3); falls back to PFA_V3 when
    // Dh != 128 or H3_USE_PFA_V3=1 (for Sq, Skv <= 65536).
    // If H_kv <= 0, defaults to H (MHA). If scale <= 0, defaults to 1 / sqrt(Dh).
    // Optional block_mask_u8: [H, ceil(Sq/64), ceil(Skv/128)] uint8 device buffer (nullptr = dense).
    void flash_attn_bnsd(
        int die_id,
        const void* q_bnsd_f16,
        const void* k_bnsd_f16,
        const void* v_bnsd_f16,
        void* out_bnsd_f16,
        int64_t H,
        int64_t Sq,
        int64_t Skv,
        int64_t Dh,
        int64_t H_kv = 0,
        double scale = 0.0,
        bool is_causal = false,
        const void* block_mask_u8 = nullptr);

    // Dual-die SP-2 AllGather-KV + parallel BNSD FlashAttention scheduler:
    //   1) Exchanges K_local and V_local across Die 0 and Die 1 into K_full, V_full [H, S0+S1, Dh].
    //   2) Dispatches FlashAttention(BNSD) on Die 0 (Q_0 vs K_full, V_full) and Die 1 (Q_1 vs K_full, V_full) concurrently.
    void sp2_allgather_kv_and_attn(
        const void* q0_bnsd, const void* k0_local, const void* v0_local, void* out0_bnsd, int64_t s0,
        const void* q1_bnsd, const void* k1_local, const void* v1_local, void* out1_bnsd, int64_t s1,
        void* k0_full, void* v0_full,
        void* k1_full, void* v1_full,
        int64_t H, int64_t Dh,
        double scale = 0.0,
        const void* block_mask0_u8 = nullptr,
        const void* block_mask1_u8 = nullptr);

private:
    AclEnv& env_;
    OpCache& cache_;
    P2PComm* p2p_;
};

} // namespace h3
