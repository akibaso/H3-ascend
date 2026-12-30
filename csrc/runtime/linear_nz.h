#pragma once

#include "acl_env.h"
#include "op_cache.h"
#include <cstdint>

namespace h3 {

// CPU reference packer: [N, K] row-major INT8 -> FRACTAL_NZ (NZ-B) storage {K/32, N/16, 16, 32}.
// Requires N % 16 == 0 and K % 32 == 0.
H3_API void pack_weight_nz_b_host(
    const int8_t* w_nk, int8_t* w_nz, int64_t N, int64_t K);

// Device descriptor for an INT8 FRACTAL_NZ (NZ-B) weight matrix.
struct QuantLinearWeight {
    const void* w_nz_i8 = nullptr;     // [N, K] in FRACTAL_NZ storage {K/32, N/16, 16, 32}
    const void* w_scale_f32 = nullptr; // [N] FP32 per-out-channel weight scale
    const void* bias_f16 = nullptr;    // Optional [N] FP16 or nullptr (note: QMM_V4 bias is INT32/BF16/FP32 depending on CANN; if set, applied externally or via aclnn)
    int64_t N = 0;
    int64_t K = 0;
};

class H3_API LinearRunner {
public:
    LinearRunner(AclEnv& env, OpCache& cache);

    // Hybrid M-Tiling heuristic proven on 310P3:
    //   K >= 10240 (e.g. FC2 K=14336, N=5376) -> 16384 (avoid 4k split)
    //   otherwise (QKV/OUT/FC1)               -> 4096  (70.4-74.9 TOPS)
    static int64_t select_m_tile(int64_t M, int64_t K, int64_t N);

    // INT8 W8A8 GEMM using aclnnQuantMatmulV4 + FRACTAL_NZ (NZ-B, transposeX2=true) + hybrid M-Tiling.
    //   x_i8:        [M, K] INT8 (ND)
    //   x_scale_f32: [M] FP32 per-token scale
    //   w:           NZ-B packed weight [N, K] + w_scale [N]
    //   out_f16:     [M, N] FP16 (ND)
    void quant_matmul_nz_b(
        int die_id,
        const void* x_i8,
        const void* x_scale_f32,
        const QuantLinearWeight& w,
        void* out_f16,
        int64_t M,
        int64_t m_tile_override = 0);

    // Convenience: K1 (ConvRot-256 + dynamic INT8 quant) + quant_matmul_nz_b.
    void convrot_linear_nz_b(
        int die_id,
        const void* x_f16,
        void* scratch_q_i8,
        void* scratch_scale_f32,
        const QuantLinearWeight& w,
        void* out_f16,
        int64_t M,
        int64_t m_tile_override = 0);

    // FP16 GEMM wrapper via aclnnMm: C[M, N] = A[M, K] @ (trans_b ? B[N, K]^T : B[K, N]).
    void mm_fp16(
        int die_id,
        const void* a_f16,
        const void* b_f16,
        void* c_f16,
        int64_t M,
        int64_t K,
        int64_t N,
        bool trans_b = false,
        bool out_fp32 = false);

private:
    AclEnv& env_;
    OpCache& cache_;
};

} // namespace h3
