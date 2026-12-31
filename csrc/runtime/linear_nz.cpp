#include "linear_nz.h"
#include "h3_kernels.h"

#include <aclnnop/aclnn_mm.h>
#include <aclnnop/aclnn_quant_matmul_v4.h>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace h3 {

void pack_weight_nz_b_host(const int8_t* w_nk, int8_t* w_nz, int64_t N, int64_t K) {
    if ((N % 16) != 0 || (K % 32) != 0) {
        throw std::runtime_error("pack_weight_nz_b_host requires N%16==0 and K%32==0");
    }
    const int64_t n16 = N / 16;
    const int64_t k32 = K / 32;
    for (int64_t kb = 0; kb < k32; ++kb) {
        for (int64_t nb = 0; nb < n16; ++nb) {
            int8_t* dst_blk = w_nz + (kb * n16 + nb) * 512;
            const int64_t n_base = nb * 16;
            const int64_t k_base = kb * 32;
            for (int64_t ni = 0; ni < 16; ++ni) {
                const int8_t* src_row = w_nk + (n_base + ni) * K + k_base;
                int8_t* dst_row = dst_blk + ni * 32;
                std::copy_n(src_row, 32, dst_row);
            }
        }
    }
}

static aclTensor* make_nd_2d(void* ptr, aclDataType dt, int64_t d0, int64_t d1) {
    int64_t dims[2] = {d0, d1};
    int64_t strides[2] = {d1, 1};
    return aclCreateTensor(dims, 2, dt, strides, 0, ACL_FORMAT_ND, dims, 2, ptr);
}

static aclTensor* make_nd_2d_trans(void* ptr, aclDataType dt, int64_t rows_orig, int64_t cols_orig) {
    // Logical view [cols_orig, rows_orig], physical [rows_orig, cols_orig] row-major
    int64_t view[2] = {cols_orig, rows_orig};
    int64_t strides[2] = {1, cols_orig};
    int64_t storage[2] = {rows_orig, cols_orig};
    return aclCreateTensor(view, 2, dt, strides, 0, ACL_FORMAT_ND, storage, 2, ptr);
}

static aclTensor* make_nd_1d(void* ptr, aclDataType dt, int64_t d0) {
    int64_t dims[1] = {d0};
    int64_t strides[1] = {1};
    return aclCreateTensor(dims, 1, dt, strides, 0, ACL_FORMAT_ND, dims, 1, ptr);
}

static aclTensor* make_nz_b_int8(void* ptr, int64_t N, int64_t K) {
    // Proven 310P3 NZ-B descriptor: view={N, K}, storage={K/32, N/16, 16, 32}, transposeX2=true
    int64_t view[2] = {N, K};
    int64_t strides[2] = {K, 1};
    int64_t storage[4] = {K / 32, N / 16, 16, 32};
    return aclCreateTensor(view, 2, ACL_INT8, strides, 0, ACL_FORMAT_FRACTAL_NZ, storage, 4, ptr);
}

LinearRunner::LinearRunner(AclEnv& env, OpCache& cache) : env_(env), cache_(cache) {
    auto tok = env_.alive_token();
    cache_.set_evict_sync([&env = env_, tok](int32_t die_id) {
        auto sp = tok.lock();
        if (sp && sp->load(std::memory_order_acquire) &&
            env.is_initialized() && die_id >= 0 && die_id < env.num_dies()) {
            env.die(die_id).sync_compute();
        }
    });
}

int64_t LinearRunner::select_m_tile(int64_t M, int64_t K, int64_t /*N*/) {
    if (K >= 10240) {
        return std::min<int64_t>(M, 16384);
    }
    return std::min<int64_t>(M, 4096);
}

void LinearRunner::quant_matmul_nz_b(
    int die_id,
    const void* x_i8,
    const void* x_scale_f32,
    const QuantLinearWeight& w,
    void* out_f16,
    int64_t M,
    int64_t m_tile_override) {
    if (M <= 0 || w.K <= 0 || w.N <= 0) return;
    if ((w.N % 16) != 0 || (w.K % 32) != 0) {
        throw std::runtime_error("quant_matmul_nz_b requires N%16==0 and K%32==0");
    }

    auto& dc = env_.die(die_id);
    dc.set_current();

    const int64_t m_tile = (m_tile_override > 0) ? m_tile_override : select_m_tile(M, w.K, w.N);

    for (int64_t m0 = 0; m0 < M; m0 += m_tile) {
        const int64_t mt = std::min<int64_t>(m_tile, M - m0);
        const auto* xi_sl = static_cast<const uint8_t*>(x_i8) + static_cast<size_t>(m0) * static_cast<size_t>(w.K);
        const auto* xs_sl = static_cast<const uint8_t*>(x_scale_f32) + static_cast<size_t>(m0) * sizeof(float);
        auto* out_sl = static_cast<uint8_t*>(out_f16) + static_cast<size_t>(m0) * static_cast<size_t>(w.N) * 2ULL;

        std::lock_guard<std::mutex> dlk(g_die_opapi_mutex(die_id));
        dc.set_current();

        OpCacheKey key{die_id, static_cast<uint32_t>(OpKind::QMM_V4_NZ_B), 0, mt, w.K, w.N, 0};
        auto entry = cache_.get(key);
        if (entry) {
            dc.ensure_workspace(entry->workspace_size);
            entry->set_input_addr(0, xi_sl);
            entry->set_input_addr(1, w.w_nz_i8);
            entry->set_input_addr(2, w.w_scale_f32);
            entry->set_input_addr(3, xs_sl);
            entry->set_output_addr(0, out_sl);
            aclnnStatus st = aclnnQuantMatmulV4(
                entry->workspace_size ? dc.workspace_ptr : nullptr,
                entry->workspace_size, entry->executor, dc.compute_stream);
            if (st != 0) {
                throw std::runtime_error("aclnnQuantMatmulV4 (cached) failed: " + std::to_string(st));
            }
            continue;
        }

        std::lock_guard<std::mutex> glk(g_opapi_mutex());
        dc.set_current();
        auto ne = std::make_shared<OpCacheEntry>();
        ne->inputs.push_back(make_nd_2d(const_cast<uint8_t*>(xi_sl), ACL_INT8, mt, w.K));
        ne->inputs.push_back(make_nz_b_int8(const_cast<void*>(w.w_nz_i8), w.N, w.K));
        ne->inputs.push_back(make_nd_1d(const_cast<void*>(w.w_scale_f32), ACL_FLOAT, w.N));
        ne->inputs.push_back(make_nd_1d(const_cast<uint8_t*>(xs_sl), ACL_FLOAT, mt));
        ne->outputs.push_back(make_nd_2d(out_sl, ACL_FLOAT16, mt, w.N));

        aclnnStatus st = aclnnQuantMatmulV4GetWorkspaceSize(
            ne->inputs[0], ne->inputs[1], ne->inputs[2], nullptr, ne->inputs[3], nullptr,
            /*transposeX1=*/false, /*transposeX2=*/true, ne->outputs[0],
            &ne->workspace_size, &ne->executor);
        if (st != 0) {
            throw std::runtime_error("aclnnQuantMatmulV4GetWorkspaceSize failed: " + std::to_string(st));
        }

        dc.ensure_workspace(ne->workspace_size);
        ne->repeatable = (aclSetAclOpExecutorRepeatable(ne->executor) == 0);
        st = aclnnQuantMatmulV4(
            ne->workspace_size ? dc.workspace_ptr : nullptr,
            ne->workspace_size, ne->executor, dc.compute_stream);
        if (st != 0) {
            if (!ne->repeatable) ne->executor = nullptr;
            throw std::runtime_error("aclnnQuantMatmulV4 failed: " + std::to_string(st));
        }
        if (ne->repeatable) {
            cache_.put(key, std::move(ne));
        } else {
            ne->executor = nullptr;
        }
    }
}

void LinearRunner::convrot_linear_nz_b(
    int die_id,
    const void* x_f16,
    void* scratch_q_i8,
    void* scratch_scale_f32,
    const QuantLinearWeight& w,
    void* out_f16,
    int64_t M,
    int64_t m_tile_override) {
    if (M <= 0) return;
    auto& dc = env_.die(die_id);
    dc.set_current();
    h3_convrot256_dynamic_quant(
        dc.compute_stream, x_f16, scratch_q_i8, scratch_scale_f32,
        static_cast<uint32_t>(M), static_cast<uint32_t>(w.K));
    quant_matmul_nz_b(die_id, scratch_q_i8, scratch_scale_f32, w, out_f16, M, m_tile_override);
}

void LinearRunner::mm_fp16(
    int die_id,
    const void* a_f16,
    const void* b_f16,
    void* c_f16,
    int64_t M,
    int64_t K,
    int64_t N,
    bool trans_b,
    bool out_fp32) {
    if (M <= 0 || K <= 0 || N <= 0) return;
    auto& dc = env_.die(die_id);
    std::lock_guard<std::mutex> dlk(g_die_opapi_mutex(die_id));
    dc.set_current();

    const uint32_t flags = (trans_b ? 1U : 0U) | (out_fp32 ? 2U : 0U);
    const aclDataType out_dt = out_fp32 ? ACL_FLOAT : ACL_FLOAT16;
    OpCacheKey key{die_id, static_cast<uint32_t>(OpKind::MM_FP16), flags, M, K, N, 0};
    auto entry = cache_.get(key);
    if (entry) {
        dc.ensure_workspace(entry->workspace_size);
        entry->set_input_addr(0, a_f16);
        entry->set_input_addr(1, b_f16);
        entry->set_output_addr(0, c_f16);
        aclnnStatus st = aclnnMm(
            entry->workspace_size ? dc.workspace_ptr : nullptr,
            entry->workspace_size, entry->executor, dc.compute_stream);
        if (st != 0) throw std::runtime_error("aclnnMm (cached) failed: " + std::to_string(st));
        return;
    }

    std::lock_guard<std::mutex> glk(g_opapi_mutex());
    dc.set_current();
    auto ne = std::make_shared<OpCacheEntry>();
    ne->inputs.push_back(make_nd_2d(const_cast<void*>(a_f16), ACL_FLOAT16, M, K));
    ne->inputs.push_back(trans_b
        ? make_nd_2d_trans(const_cast<void*>(b_f16), ACL_FLOAT16, N, K)
        : make_nd_2d(const_cast<void*>(b_f16), ACL_FLOAT16, K, N));
    ne->outputs.push_back(make_nd_2d(c_f16, out_dt, M, N));

    aclnnStatus st = aclnnMmGetWorkspaceSize(
        ne->inputs[0], ne->inputs[1], ne->outputs[0], /*cubeMathType=*/1,
        &ne->workspace_size, &ne->executor);
    if (st != 0) throw std::runtime_error("aclnnMmGetWorkspaceSize failed: " + std::to_string(st));

    dc.ensure_workspace(ne->workspace_size);
    ne->repeatable = (aclSetAclOpExecutorRepeatable(ne->executor) == 0);
    st = aclnnMm(
        ne->workspace_size ? dc.workspace_ptr : nullptr,
        ne->workspace_size, ne->executor, dc.compute_stream);
    if (st != 0) {
        if (!ne->repeatable) ne->executor = nullptr;
        throw std::runtime_error("aclnnMm failed: " + std::to_string(st));
    }
    if (ne->repeatable) {
        cache_.put(key, std::move(ne));
    } else {
        ne->executor = nullptr;
    }
}

} // namespace h3
