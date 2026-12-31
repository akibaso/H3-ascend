#pragma once

#include <acl/acl.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#ifndef H3_API
#define H3_API __attribute__((visibility("default")))
#endif

namespace h3 {

// Global mutex protecting CANN opapi executor creation (cache miss) across threads.
H3_API std::mutex& g_opapi_mutex();

// Per-die mutex protecting repeatable executor pointer hot-swap and stream submission (cache hit).
// Lock ordering rule: always acquire g_die_opapi_mutex(die_id) BEFORE g_opapi_mutex().
H3_API std::mutex& g_die_opapi_mutex(int die_id);

struct H3_API DieContext {
    int device_id = 0;
    aclrtContext ctx = nullptr;
    aclrtStream compute_stream = nullptr;
    aclrtStream comm_stream = nullptr;
    void* workspace_ptr = nullptr;
    size_t workspace_bytes = 0;

    void set_current() const;
    void ensure_workspace(size_t needed_bytes);
    void sync_compute() const;
    void sync_comm() const;
    void sync_all() const;
};

class H3_API AclEnv {
public:
    AclEnv() = default;
    ~AclEnv();

    AclEnv(const AclEnv&) = delete;
    AclEnv& operator=(const AclEnv&) = delete;

    // Initialize ACL runtime and 1 or 2 Ascend 310P3 dies.
    bool init(int num_dies = 2, size_t init_workspace_bytes = 64ULL << 20);
    void shutdown();

    bool is_initialized() const { return initialized_; }
    int num_dies() const { return static_cast<int>(dies_.size()); }
    DieContext& die(int die_id);
    const DieContext& die(int die_id) const;

    void* alloc_device(int die_id, size_t bytes);
    void free_device(int die_id, void* ptr);

    void* alloc_host(size_t bytes);
    void free_host(void* ptr);

    void memcpy_h2d(int die_id, void* dst_dev, const void* src_host, size_t bytes);
    void memcpy_d2h(int die_id, void* dst_host, const void* src_dev, size_t bytes);
    void memcpy_d2d_async(int die_id, void* dst_dev, const void* src_dev, size_t bytes, aclrtStream stream);

    const std::string& last_error() const { return last_err_; }
    std::weak_ptr<std::atomic<bool>> alive_token() const { return alive_token_; }

private:
    bool initialized_ = false;
    std::vector<DieContext> dies_;
    std::string last_err_;
    std::shared_ptr<std::atomic<bool>> alive_token_ = std::make_shared<std::atomic<bool>>(false);
};

// Host helper: exact AdaLN spline table linear interpolation (matches ComfyUI pruned H3).
//   table_f32: [grid_size, dim] FP32 (e.g. [1025, 8])
//   t_values:  [N_t] FP32 in [0, 1]
//   out_f32:   [N_t, dim] FP32
H3_API void h3_adaln_spline_lerp_f32(
    const float* table_f32,
    uint32_t grid_size,
    uint32_t dim,
    const float* t_values,
    uint32_t num_t,
    float* out_f32);

} // namespace h3
