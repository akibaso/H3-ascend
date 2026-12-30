#include "attention.h"

#include <aclnnop/aclnn_prompt_flash_attention_v3.h>
#include <cmath>
#include <stdexcept>
#include <string>
#include <thread>

namespace h3 {

static aclTensor* make_bnsd_f16(void* ptr, int64_t H, int64_t S, int64_t Dh) {
    int64_t dims[4] = {1, H, S, Dh};
    int64_t strides[4] = {H * S * Dh, S * Dh, Dh, 1};
    return aclCreateTensor(dims, 4, ACL_FLOAT16, strides, 0, ACL_FORMAT_ND, dims, 4, ptr);
}

AttentionRunner::AttentionRunner(AclEnv& env, OpCache& cache, P2PComm* p2p)
    : env_(env), cache_(cache), p2p_(p2p) {}

void AttentionRunner::flash_attn_bnsd(
    int die_id,
    const void* q_bnsd_f16,
    const void* k_bnsd_f16,
    const void* v_bnsd_f16,
    void* out_bnsd_f16,
    int64_t H,
    int64_t Sq,
    int64_t Skv,
    int64_t Dh,
    int64_t H_kv,
    double scale) {
    if (H <= 0 || Sq <= 0 || Skv <= 0 || Dh <= 0) return;
    if (H_kv <= 0) H_kv = H;
    const double sc = (scale > 0.0) ? scale : (1.0 / std::sqrt(static_cast<double>(Dh)));

    auto& dc = env_.die(die_id);
    std::lock_guard<std::mutex> lk(g_opapi_mutex());
    dc.set_current();

    OpCacheKey key{die_id, static_cast<uint32_t>(OpKind::PFA_V3_BNSD),
                   static_cast<uint32_t>(H_kv), H, Sq, Skv, Dh};
    auto entry = cache_.get(key);
    if (entry) {
        dc.ensure_workspace(entry->workspace_size);
        entry->set_input_addr(0, q_bnsd_f16);
        entry->set_input_addr(1, k_bnsd_f16);
        entry->set_input_addr(2, v_bnsd_f16);
        entry->set_output_addr(0, out_bnsd_f16);
        aclnnStatus st = aclnnPromptFlashAttentionV3(
            entry->workspace_size ? dc.workspace_ptr : nullptr,
            entry->workspace_size, entry->executor, dc.compute_stream);
        if (st != 0) {
            throw std::runtime_error("aclnnPromptFlashAttentionV3 (cached) failed: " + std::to_string(st));
        }
        return;
    }

    auto ne = std::make_shared<OpCacheEntry>();
    ne->inputs.push_back(make_bnsd_f16(const_cast<void*>(q_bnsd_f16), H, Sq, Dh));
    ne->inputs.push_back(make_bnsd_f16(const_cast<void*>(k_bnsd_f16), H_kv, Skv, Dh));
    ne->inputs.push_back(make_bnsd_f16(const_cast<void*>(v_bnsd_f16), H_kv, Skv, Dh));
    ne->outputs.push_back(make_bnsd_f16(out_bnsd_f16, H, Sq, Dh));

    char layout[] = "BNSD";
    aclnnStatus st = aclnnPromptFlashAttentionV3GetWorkspaceSize(
        ne->inputs[0], ne->inputs[1], ne->inputs[2],
        nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr,
        H, sc, 2147483647, 2147483647, layout, H_kv,
        /*sparseMode=*/0, /*innerPrecise=*/1,
        ne->outputs[0], &ne->workspace_size, &ne->executor);
    if (st != 0) {
        throw std::runtime_error("aclnnPromptFlashAttentionV3GetWorkspaceSize failed: " + std::to_string(st));
    }

    dc.ensure_workspace(ne->workspace_size);
    ne->repeatable = (aclSetAclOpExecutorRepeatable(ne->executor) == 0);
    st = aclnnPromptFlashAttentionV3(
        ne->workspace_size ? dc.workspace_ptr : nullptr,
        ne->workspace_size, ne->executor, dc.compute_stream);
    if (st != 0) {
        if (!ne->repeatable) ne->executor = nullptr;
        throw std::runtime_error("aclnnPromptFlashAttentionV3 failed: " + std::to_string(st));
    }
    if (ne->repeatable) {
        cache_.put(key, std::move(ne));
    } else {
        ne->executor = nullptr;
    }
}

void AttentionRunner::sp2_allgather_kv_and_attn(
    const void* q0_bnsd, const void* k0_local, const void* v0_local, void* out0_bnsd, int64_t s0,
    const void* q1_bnsd, const void* k1_local, const void* v1_local, void* out1_bnsd, int64_t s1,
    void* k0_full, void* v0_full,
    void* k1_full, void* v1_full,
    int64_t H, int64_t Dh,
    double scale) {
    if (!p2p_) {
        throw std::runtime_error("AttentionRunner::sp2_allgather_kv_and_attn requires P2PComm");
    }
    // Wait for compute streams to finish producing Q/K/V before SDMA AllGather
    env_.die(0).sync_compute();
    env_.die(1).sync_compute();

    p2p_->all_gather_bnsd_sp2(k0_local, s0, k1_local, s1, k0_full, k1_full, H, Dh, 2, false);
    p2p_->all_gather_bnsd_sp2(v0_local, s0, v1_local, s1, v0_full, v1_full, H, Dh, 2, true);

    const int64_t s_total = s0 + s1;
    std::exception_ptr ep0, ep1;
    std::thread t0([&]() {
        try {
            flash_attn_bnsd(0, q0_bnsd, k0_full, v0_full, out0_bnsd, H, s0, s_total, Dh, H, scale);
            env_.die(0).sync_compute();
        } catch (...) { ep0 = std::current_exception(); }
    });
    std::thread t1([&]() {
        try {
            flash_attn_bnsd(1, q1_bnsd, k1_full, v1_full, out1_bnsd, H, s1, s_total, Dh, H, scale);
            env_.die(1).sync_compute();
        } catch (...) { ep1 = std::current_exception(); }
    });
    t0.join();
    t1.join();
    if (ep0) std::rethrow_exception(ep0);
    if (ep1) std::rethrow_exception(ep1);
}

} // namespace h3
