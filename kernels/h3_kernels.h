#pragma once

#include <cstdint>

#define H3_API __attribute__((visibility("default")))

namespace h3 {

// K1: Fused ConvRot-256 (Regular Hadamard H4^otimes4 / 16) + per-token symmetric INT8 quant.
//   x_f16:     [M, K] FP16 (K % 256 == 0)
//   q_i8:      [M, K] INT8
//   scale_f32: [M] FP32, s_i = max(max_j |x_rot[i,j]| / 127.0f, 1e-30f)
H3_API void h3_convrot256_dynamic_quant(
    void* stream,
    const void* x_f16,
    void* q_i8,
    void* scale_f32,
    uint32_t M,
    uint32_t K,
    uint32_t block_dim = 8);

// K2 Mode A: Fused RMSNorm + AdaLN modulation (norm(x) * norm_w * (1 + scale) + shift).
//   x_f16:         [M, D] FP16 (D % 64 == 0, D <= 8192)
//   norm_w_f16:    [D] FP16 or nullptr (if nullptr, weight = 1.0)
//   mod_table_f16: [N_mod, mod_slots, D] FP16 (row stride = mod_slots * D)
//   row_idx_i32:   [M] INT32 or nullptr (if nullptr, every token uses row 0)
//   out_f16:       [M, D] FP16
H3_API void h3_adaln_modulate(
    void* stream,
    const void* x_f16,
    const void* norm_w_f16,
    const void* mod_table_f16,
    const void* row_idx_i32,
    void* out_f16,
    uint32_t M,
    uint32_t D,
    uint32_t mod_slots,
    uint32_t shift_slot,
    uint32_t scale_slot,
    float eps = 1e-5f,
    uint32_t block_dim = 8);

// K2 Mode B: Fused gated residual (out = res + y * gate).
//   res_f16:       [M, D] FP16 (may alias out_f16)
//   y_f16:         [M, D] FP16
//   mod_table_f16: [N_mod, mod_slots, D] FP16
//   row_idx_i32:   [M] INT32 or nullptr (if nullptr, every token uses row 0)
//   out_f16:       [M, D] FP16
H3_API void h3_gated_residual(
    void* stream,
    const void* res_f16,
    const void* y_f16,
    const void* mod_table_f16,
    const void* row_idx_i32,
    void* out_f16,
    uint32_t M,
    uint32_t D,
    uint32_t mod_slots,
    uint32_t gate_slot,
    uint32_t block_dim = 8);

// K3: Fused QK RMSNorm + Split-Half 3D mRoPE + BSND->BNSD transpose for Q, K, V.
//   qkv_f16:      [M, 3 * H * Dh] FP16 (Q = [0..HD-1], K = [HD..2HD-1], V = [2HD..3HD-1])
//   q_norm_w_f16: [Dh] FP16 or nullptr (if nullptr, weight = 1.0)
//   k_norm_w_f16: [Dh] FP16 or nullptr (if nullptr, weight = 1.0)
//   cos_sin_f32:  [M, 2 * rot_half] FP32 (per token: cos[rot_half], sin[rot_half]) or nullptr
//   q_bnsd_f16:   [H, M, Dh] FP16
//   k_bnsd_f16:   [H, M, Dh] FP16
//   v_bnsd_f16:   [H, M, Dh] FP16
//   Constraints:  Dh % 64 == 0, rot_half % 8 == 0, 2 * rot_half <= Dh
H3_API void h3_qknorm_mrope_bnsd(
    void* stream,
    const void* qkv_f16,
    const void* q_norm_w_f16,
    const void* k_norm_w_f16,
    const void* cos_sin_f32,
    void* q_bnsd_f16,
    void* k_bnsd_f16,
    void* v_bnsd_f16,
    uint32_t M,
    uint32_t H,
    uint32_t Dh,
    uint32_t rot_half,
    float eps = 1e-5f,
    uint32_t block_dim = 8);

// K4: Bit-exact FP16 BNSD -> BSND transpose ([H, M, Dh] -> [M, H * Dh]).
H3_API void h3_bnsd_to_bsnd(
    void* stream,
    const void* attn_bnsd_f16,
    void* out_bsnd_f16,
    uint32_t M,
    uint32_t H,
    uint32_t Dh,
    uint32_t block_dim = 8);

// K5: Fused SwiGLU(fc1_out) + ConvRot-256 (H4^otimes4/16) + per-token symmetric INT8 quant.
//   fc1_out_f16: [M, 2 * F] FP16 ([0..F-1] = gate, [F..2F-1] = up; F % 256 == 0)
//   q_i8:        [M, F] INT8
//   scale_f32:   [M] FP32
H3_API void h3_swiglu_convrot256_quant(
    void* stream,
    const void* fc1_out_f16,
    void* q_i8,
    void* scale_f32,
    uint32_t M,
    uint32_t F,
    uint32_t block_dim = 8);

// K6: Audio VAE Activation1d(SnakeBeta) in FP32 (2x Kaiser-Sinc Up -> SnakeBeta -> 2x Down).
//   x_f32:         [B, C, L] FP32
//   alpha_log_f32: [C] FP32  (a = exp(alpha_log[c]))
//   beta_log_f32:  [C] FP32  (inv_b = 1 / (exp(beta_log[c]) + 1e-9))
//   up_filt_f32:   [12] FP32 (Kaiser-Sinc 12-tap upsample filter)
//   down_filt_f32: [12] FP32 (Kaiser-Sinc 12-tap downsample filter)
//   y_f32:         [B, C, L] FP32
H3_API void h3_audio_snakebeta_act1d(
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
    uint32_t block_dim = 8);

// K7: H3FlashAttn2 — Ascend 310P3 Cube-pipelined FlashAttention-2 (BNSD FP16, Dh=128).
//   Removes CANN 310P PFA_V3 65536 seqlen ceiling (uint64_t GM offsets), supports MHA & GQA,
//   optional causal mask, optional block-sparse mask [H, ceil(Sq/64), ceil(Skv/128)] uint8,
//   and optional workspace for tile-contiguous FRACTAL_NZ K/V pre-packing.
H3_API uint64_t h3_flash_attn2_workspace_bytes(uint32_t H_kv, uint32_t Skv);

H3_API void h3_flash_attn2_bnsd(
    void* stream,
    const void* q_bnsd_f16,
    const void* k_bnsd_f16,
    const void* v_bnsd_f16,
    void* o_bnsd_f16,
    uint32_t H,
    uint32_t H_kv,
    uint32_t Sq,
    uint32_t Skv,
    uint32_t Dh,
    float scale,
    bool is_causal = false,
    const void* block_mask_u8 = nullptr,
    uint32_t block_dim = 8,
    void* workspace = nullptr);

// K8: H3SageAttn — Ascend 310P3 Smooth-K + INT8 Q@K^T (138.94 TOPS/die) + FP16 P@V SageAttention.
H3_API uint64_t h3_sage_attn_workspace_bytes(uint32_t H, uint32_t H_kv, uint32_t Sq, uint32_t Skv);

H3_API void h3_sage_attn_bnsd(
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
    bool is_causal = false,
    const void* block_mask_u8 = nullptr,
    bool do_smooth_k = true,
    uint32_t block_dim = 8);

} // namespace h3
