#include "acl_env.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace h3 {

std::mutex& g_opapi_mutex() {
    static std::mutex mu;
    return mu;
}

std::mutex& g_die_opapi_mutex(int die_id) {
    static std::array<std::mutex, 8> die_mus;
    size_t idx = static_cast<size_t>(die_id >= 0 ? die_id : 0) % die_mus.size();
    return die_mus[idx];
}

void DieContext::set_current() const {
    if (ctx) {
        aclrtSetCurrentContext(ctx);
    }
}

void DieContext::ensure_workspace(size_t needed_bytes) {
    if (needed_bytes <= workspace_bytes) return;
    set_current();
    if (workspace_ptr) {
        // Synchronize compute stream before freeing workspace to prevent async stream UAF (H2).
        sync_compute();
        aclrtFree(workspace_ptr);
        workspace_ptr = nullptr;
        workspace_bytes = 0;
    }
    size_t alloc_sz = std::max(needed_bytes, static_cast<size_t>(16ULL << 20));
    // Round up to 2 MB boundary
    alloc_sz = (alloc_sz + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
    aclError err = aclrtMalloc(&workspace_ptr, alloc_sz, ACL_MEM_MALLOC_HUGE_FIRST);
    if (err != ACL_SUCCESS) {
        throw std::runtime_error("DieContext::ensure_workspace aclrtMalloc failed: " + std::to_string(err));
    }
    workspace_bytes = alloc_sz;
}

void DieContext::sync_compute() const {
    set_current();
    if (compute_stream) aclrtSynchronizeStream(compute_stream);
}

void DieContext::sync_comm() const {
    set_current();
    if (comm_stream) aclrtSynchronizeStream(comm_stream);
}

void DieContext::sync_all() const {
    sync_compute();
    sync_comm();
}

AclEnv::~AclEnv() {
    shutdown();
}

bool AclEnv::init(int num_dies, size_t init_workspace_bytes) {
    if (initialized_) return true;
    aclError err = aclInit(nullptr);
    if (err != ACL_SUCCESS && err != 100002 /* already initialized */) {
        last_err_ = "aclInit failed: " + std::to_string(err);
        return false;
    }
    uint32_t dev_cnt = 0;
    err = aclrtGetDeviceCount(&dev_cnt);
    if (err != ACL_SUCCESS || static_cast<int>(dev_cnt) < num_dies) {
        last_err_ = "aclrtGetDeviceCount failed or insufficient devices: count=" + std::to_string(dev_cnt);
        return false;
    }

    dies_.resize(num_dies);
    for (int d = 0; d < num_dies; ++d) {
        auto& dc = dies_[d];
        dc.device_id = d;
        err = aclrtSetDevice(d);
        if (err != ACL_SUCCESS) {
            last_err_ = "aclrtSetDevice(" + std::to_string(d) + ") failed: " + std::to_string(err);
            shutdown();
            return false;
        }
        err = aclrtCreateContext(&dc.ctx, d);
        if (err != ACL_SUCCESS) {
            last_err_ = "aclrtCreateContext(" + std::to_string(d) + ") failed: " + std::to_string(err);
            shutdown();
            return false;
        }
        aclrtSetCurrentContext(dc.ctx);
        err = aclrtCreateStream(&dc.compute_stream);
        if (err != ACL_SUCCESS) {
            last_err_ = "aclrtCreateStream(compute) failed: " + std::to_string(err);
            shutdown();
            return false;
        }
        err = aclrtCreateStream(&dc.comm_stream);
        if (err != ACL_SUCCESS) {
            last_err_ = "aclrtCreateStream(comm) failed: " + std::to_string(err);
            shutdown();
            return false;
        }
        if (init_workspace_bytes > 0) {
            dc.ensure_workspace(init_workspace_bytes);
        }
    }
    dies_[0].set_current();
    initialized_ = true;
    if (!alive_token_) alive_token_ = std::make_shared<std::atomic<bool>>(true);
    else alive_token_->store(true, std::memory_order_release);
    return true;
}

void AclEnv::shutdown() {
    if (alive_token_) alive_token_->store(false, std::memory_order_release);
    for (auto& dc : dies_) {
        if (dc.ctx) {
            aclrtSetCurrentContext(dc.ctx);
            if (dc.compute_stream) {
                aclrtSynchronizeStream(dc.compute_stream);
                aclrtDestroyStream(dc.compute_stream);
                dc.compute_stream = nullptr;
            }
            if (dc.comm_stream) {
                aclrtSynchronizeStream(dc.comm_stream);
                aclrtDestroyStream(dc.comm_stream);
                dc.comm_stream = nullptr;
            }
            if (dc.workspace_ptr) {
                aclrtFree(dc.workspace_ptr);
                dc.workspace_ptr = nullptr;
                dc.workspace_bytes = 0;
            }
            aclrtDestroyContext(dc.ctx);
            dc.ctx = nullptr;
            aclrtResetDevice(dc.device_id);
        }
    }
    dies_.clear();
    if (initialized_) {
        aclFinalize();
        initialized_ = false;
    }
}

DieContext& AclEnv::die(int die_id) {
    return dies_.at(static_cast<size_t>(die_id));
}

const DieContext& AclEnv::die(int die_id) const {
    return dies_.at(static_cast<size_t>(die_id));
}

void* AclEnv::alloc_device(int die_id, size_t bytes) {
    die(die_id).set_current();
    void* ptr = nullptr;
    size_t sz = bytes > 0 ? bytes : 64;
    aclError err = aclrtMalloc(&ptr, sz, ACL_MEM_MALLOC_HUGE_FIRST);
    if (err != ACL_SUCCESS) {
        throw std::runtime_error("alloc_device failed die=" + std::to_string(die_id) +
                                 " bytes=" + std::to_string(bytes) + " err=" + std::to_string(err));
    }
    return ptr;
}

void AclEnv::free_device(int die_id, void* ptr) {
    if (!ptr) return;
    die(die_id).set_current();
    aclrtFree(ptr);
}

void* AclEnv::alloc_host(size_t bytes) {
    void* ptr = nullptr;
    size_t sz = bytes > 0 ? bytes : 64;
    aclError err = aclrtMallocHost(&ptr, sz);
    if (err != ACL_SUCCESS) {
        throw std::runtime_error("alloc_host failed bytes=" + std::to_string(bytes) + " err=" + std::to_string(err));
    }
    return ptr;
}

void AclEnv::free_host(void* ptr) {
    if (ptr) aclrtFreeHost(ptr);
}

void AclEnv::memcpy_h2d(int die_id, void* dst_dev, const void* src_host, size_t bytes) {
    if (bytes == 0) return;
    die(die_id).set_current();
    aclError err = aclrtMemcpy(dst_dev, bytes, src_host, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (err != ACL_SUCCESS) {
        throw std::runtime_error("memcpy_h2d failed: " + std::to_string(err));
    }
}

void AclEnv::memcpy_d2h(int die_id, void* dst_host, const void* src_dev, size_t bytes) {
    if (bytes == 0) return;
    die(die_id).set_current();
    aclError err = aclrtMemcpy(dst_host, bytes, src_dev, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (err != ACL_SUCCESS) {
        throw std::runtime_error("memcpy_d2h failed: " + std::to_string(err));
    }
}

void AclEnv::memcpy_d2d_async(int die_id, void* dst_dev, const void* src_dev, size_t bytes, aclrtStream stream) {
    if (bytes == 0) return;
    die(die_id).set_current();
    aclError err = aclrtMemcpyAsync(dst_dev, bytes, src_dev, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
    if (err != ACL_SUCCESS) {
        throw std::runtime_error("memcpy_d2d_async failed: " + std::to_string(err));
    }
}

void h3_adaln_spline_lerp_f32(
    const float* table_f32,
    uint32_t grid_size,
    uint32_t dim,
    const float* t_values,
    uint32_t num_t,
    float* out_f32) {
    if (!table_f32 || !t_values || !out_f32 || grid_size < 2 || dim == 0) return;
    const float max_pos = static_cast<float>(grid_size - 1U);
    for (uint32_t i = 0; i < num_t; ++i) {
        float t = std::clamp(t_values[i], 0.0f, 1.0f);
        float pos = t * max_pos;
        uint32_t i0 = static_cast<uint32_t>(std::floor(pos));
        if (i0 > grid_size - 2U) i0 = grid_size - 2U;
        uint32_t i1 = i0 + 1U;
        float w = pos - static_cast<float>(i0);
        const float* r0 = table_f32 + static_cast<size_t>(i0) * dim;
        const float* r1 = table_f32 + static_cast<size_t>(i1) * dim;
        float* dst = out_f32 + static_cast<size_t>(i) * dim;
        for (uint32_t d = 0; d < dim; ++d) {
            dst[d] = r0[d] + w * (r1[d] - r0[d]);
        }
    }
}

} // namespace h3
