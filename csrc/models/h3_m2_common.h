#pragma once
// Shared host-side aclnn helpers for M2 models (Audio VAE, Video VAE, Qwen3-VL).
// All hot-loop ops use per-die h3::g_die_opapi_mutex(dc.device_id) + repeatable
// OpCache (acquiring global h3::g_opapi_mutex() only on cache miss in strict
// lock order: per-die mutex first, global mutex second) and reuse dc.workspace_ptr
// (syncing before workspace growth for async safety).

#include "acl_env.h"
#include "op_cache.h"

#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <aclnn/aclnn_base.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3m2 {

// IEEE-754 FP32 <-> FP16 (round-to-nearest-even).
inline uint16_t fp32_to_fp16_bits(float v) {
    uint32_t u;
    __builtin_memcpy(&u, &v, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x7F800000u) {
        // Inf or NaN
        uint32_t mant = u & 0x7FFFFFu;
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
    }
    int32_t exp = static_cast<int32_t>((abs_u >> 23) & 0xFFu) - 112;
    uint32_t mant = abs_u & 0x7FFFFFu;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (m & 1u))) ++m;
        return static_cast<uint16_t>(sign | m);
    }
    uint32_t round_bit = mant & 0x1000u;
    uint32_t sticky = mant & 0x0FFFu;
    uint32_t m = mant >> 13;
    if (round_bit && (sticky || (m & 1u))) {
        ++m;
        if (m == 0x0400u) {
            m = 0;
            ++exp;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | m);
}

inline float fp16_bits_to_fp32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            u = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_f16(float v) { return fp32_to_fp16_bits(v); }
inline float f16_to_f32(uint16_t h) { return fp16_bits_to_fp32(h); }

inline std::vector<float> fp16_to_fp32_host(const uint16_t* p, size_t n) {
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = fp16_bits_to_fp32(p[i]);
    return out;
}

inline std::vector<uint16_t> fp32_to_fp16_host(const float* p, size_t n) {
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = fp32_to_fp16_bits(p[i]);
    return out;
}

// Streaming FIPS-180-4 SHA-256 (shared across Qwen3-VL cache & CLI fingerprinting).
struct Sha256 {
    uint32_t st[8];
    uint64_t total_len = 0;
    uint8_t buf[64];
    size_t buf_len = 0;

    Sha256();
    void update(const void* data, size_t len);
    std::array<uint8_t, 32> final_bytes();
    std::string final_hex();
};

// Fast O(1) 16-byte SHA-256 fingerprint of a weight file (file size + first 64 KiB + last 4 KiB).
// Returns all-zero array if the file cannot be opened.
std::array<uint8_t, 16> file_header_fingerprint16(const std::string& path);

// Combine two 16-byte weight fingerprints (e.g. Qwen3-VL + Video VAE) into one 16-byte digest.
std::array<uint8_t, 16> combine_weight_fingerprints(const std::array<uint8_t, 16>& a,
                                                    const std::array<uint8_t, 16>& b);

// RAII device buffer.
struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    int die = -1;
    DevBuf() = default;
    DevBuf(int d, size_t b, void* p) : ptr(p), bytes(b), die(d) {}
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes), die(o.die) {
        o.ptr = nullptr; o.bytes = 0; o.die = -1;
    }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr; bytes = o.bytes; die = o.die;
            o.ptr = nullptr; o.bytes = 0; o.die = -1;
        }
        return *this;
    }
    void reset() {
        if (ptr) { aclrtFree(ptr); ptr = nullptr; bytes = 0; }
    }
    bool ok() const { return ptr != nullptr; }
};

inline DevBuf alloc_dev(int die, size_t bytes) {
    if (bytes == 0) bytes = 64;
    void* p = nullptr;
    aclError e = aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (e != ACL_SUCCESS || !p)
        throw std::runtime_error("aclrtMalloc failed die=" + std::to_string(die) +
                                 " bytes=" + std::to_string(bytes) + " err=" + std::to_string(e));
    return DevBuf(die, bytes, p);
}

inline void ensure_dev(DevBuf& buf, int die, size_t bytes) {
    if (buf.ptr && buf.bytes >= bytes && buf.die == die) return;
    buf = alloc_dev(die, bytes);
}

inline void h2d(int /*die*/, void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return;
    aclError e = aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (e != ACL_SUCCESS) throw std::runtime_error("H2D memcpy failed: " + std::to_string(e));
}

inline void d2h(int /*die*/, void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return;
    aclError e = aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (e != ACL_SUCCESS) throw std::runtime_error("D2H memcpy failed: " + std::to_string(e));
}

inline void copy_d2d_async(aclrtStream stream, void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return;
    aclError e = aclrtMemcpyAsync(dst, bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
    if (e != ACL_SUCCESS) throw std::runtime_error("D2D memcpy async failed: " + std::to_string(e));
}

inline void memset_zero_async(aclrtStream stream, void* dst, size_t bytes) {
    if (bytes == 0) return;
    aclError e = aclrtMemsetAsync(dst, bytes, 0, bytes, stream);
    if (e != ACL_SUCCESS) throw std::runtime_error("aclrtMemsetAsync failed: " + std::to_string(e));
}

inline aclTensor* nd(void* ptr, aclDataType dt, const std::vector<int64_t>& shape, aclFormat fmt = ACL_FORMAT_ND) {
    std::vector<int64_t> strides(shape.size());
    int64_t acc = 1;
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
        strides[i] = acc;
        acc *= shape[i];
    }
    return aclCreateTensor(shape.data(), static_cast<uint32_t>(shape.size()), dt,
                           strides.data(), 0, fmt, shape.data(),
                           static_cast<uint32_t>(shape.size()), ptr);
}

struct IntArray {
    std::vector<int64_t> vals;
    aclIntArray* arr = nullptr;
    explicit IntArray(std::vector<int64_t> v) : vals(std::move(v)) {
        arr = aclCreateIntArray(vals.data(), static_cast<uint32_t>(vals.size()));
        if (!arr) throw std::runtime_error("aclCreateIntArray failed");
    }
    ~IntArray() { if (arr) aclDestroyIntArray(arr); }
    IntArray(const IntArray&) = delete;
    IntArray& operator=(const IntArray&) = delete;
};

struct Scalar {
    aclScalar* s = nullptr;
    float f_ = 0.0f;
    double d_ = 0.0;
    explicit Scalar(float v) : f_(v) {
        s = aclCreateScalar(&f_, ACL_FLOAT);
        if (!s) throw std::runtime_error("aclCreateScalar(float) failed");
    }
    explicit Scalar(double v) : d_(v) {
        s = aclCreateScalar(&d_, ACL_DOUBLE);
        if (!s) throw std::runtime_error("aclCreateScalar(double) failed");
    }
    ~Scalar() { if (s) aclDestroyScalar(s); }
    Scalar(const Scalar&) = delete;
    Scalar& operator=(const Scalar&) = delete;
};

struct TensorRAII {
    aclTensor* t = nullptr;
    explicit TensorRAII(aclTensor* p) : t(p) {}
    ~TensorRAII() { if (t) aclDestroyTensor(t); }
    TensorRAII(const TensorRAII&) = delete;
    TensorRAII& operator=(const TensorRAII&) = delete;
    operator aclTensor*() const { return t; }
};

inline void check_status(aclnnStatus st, const char* what) {
    if (st != 0) throw std::runtime_error(std::string(what) + " failed: " + std::to_string(st));
}

// Async-safe two-phase aclnn runner reusing dc.workspace_ptr.
// Caller must already hold h3::g_die_opapi_mutex(dc.device_id) (and g_opapi_mutex on miss).
template <typename GetSize, typename Execute>
inline void run_op_locked(h3::DieContext& dc, const char* what, GetSize&& get_size, Execute&& execute) {
    dc.set_current();
    uint64_t ws = 0;
    aclOpExecutor* exec = nullptr;
    check_status(get_size(&ws, &exec), what);
    if (ws > 0) {
        if (ws > dc.workspace_bytes) {
            dc.sync_compute();
            dc.ensure_workspace(ws);
        }
    }
    check_status(execute(ws ? dc.workspace_ptr : nullptr, ws, exec, dc.compute_stream), what);
}

// Clear cached M2 repeatable aclOpExecutors for a given die (syncing dc.compute_stream first).
// Call during model unload() or before AclEnv shutdown to guarantee zero async stream UAF.
void clear_m2_op_cache(h3::DieContext& dc);
void clear_all_m2_op_caches();

// ---- aclnn op wrappers (per-die mutex + repeatable OpCache internally) ----

void conv_nd(h3::DieContext& dc,
             const void* x, aclDataType xdt, const std::vector<int64_t>& xshape,
             const void* w, aclDataType wdt, const std::vector<int64_t>& wshape,
             const void* bias, aclDataType bias_dt,
             const std::vector<int64_t>& stride, const std::vector<int64_t>& pad,
             const std::vector<int64_t>& dil, bool transposed,
             const std::vector<int64_t>& out_pad,
             void* out, aclDataType out_dt, const std::vector<int64_t>& oshape);

void rms_norm_2d(h3::DieContext& dc,
                 const void* x, const void* gamma, double eps,
                 void* y, void* rstd, aclDataType dt, int64_t rows, int64_t cols);

void layer_norm_2d(h3::DieContext& dc,
                   const void* x, const void* w, const void* b, double eps,
                   void* y, void* mean_buf, void* rstd_buf,
                   aclDataType dt, int64_t rows, int64_t cols);

void group_norm_4d(h3::DieContext& dc,
                   const void* x, const void* gamma, const void* beta,
                   int64_t N, int64_t C, int64_t HxW, int64_t groups, double eps,
                   void* out, void* mean_buf, void* rstd_buf, aclDataType dt);

void reflection_pad2d(h3::DieContext& dc,
                      const void* x, const std::vector<int64_t>& xshape,
                      const std::vector<int64_t>& pad_lrtb,
                      void* out, const std::vector<int64_t>& oshape, aclDataType dt);

void constant_pad_nd(h3::DieContext& dc,
                     const void* x, const std::vector<int64_t>& xshape,
                     const std::vector<int64_t>& pads, float value,
                     void* out, const std::vector<int64_t>& oshape, aclDataType dt);

void rotary_pos_emb(h3::DieContext& dc,
                    const void* x, const void* cos, const void* sin, void* out,
                    const std::vector<int64_t>& xshape,
                    const std::vector<int64_t>& cs_shape,
                    aclDataType dt, int64_t mode = 0);

void slice_dim(h3::DieContext& dc,
               const void* x, const std::vector<int64_t>& xshape,
               int64_t dim, int64_t start, int64_t end,
               void* out, const std::vector<int64_t>& oshape, aclDataType dt);

void gelu_tanh(h3::DieContext& dc, const void* x, void* y, aclDataType dt, const std::vector<int64_t>& shape);
void gelu_exact(h3::DieContext& dc, const void* x, void* y, aclDataType dt, const std::vector<int64_t>& shape);
void silu_op(h3::DieContext& dc, const void* x, void* y, aclDataType dt, const std::vector<int64_t>& shape);
void add_op(h3::DieContext& dc, const void* a, const void* b, void* y, aclDataType dt, const std::vector<int64_t>& shape);
void add_broadcast_op(h3::DieContext& dc,
                      const void* a, const std::vector<int64_t>& ashape,
                      const void* b, const std::vector<int64_t>& bshape,
                      void* y, const std::vector<int64_t>& yshape, aclDataType dt);
void mul_op(h3::DieContext& dc, const void* a, const void* b, void* y, aclDataType dt, const std::vector<int64_t>& shape);
void muls_op(h3::DieContext& dc, const void* a, float scalar, void* y, aclDataType dt, const std::vector<int64_t>& shape);
void addcmul_op(h3::DieContext& dc,
                const void* res, const std::vector<int64_t>& rshape,
                const void* t1, const std::vector<int64_t>& s1,
                const void* t2, const std::vector<int64_t>& s2,
                void* out, const std::vector<int64_t>& oshape, aclDataType dt);
void cast_op(h3::DieContext& dc, const void* src, aclDataType sdt,
             void* dst, aclDataType ddt, const std::vector<int64_t>& shape);
void mm_op(h3::DieContext& dc,
           const void* a, aclDataType adt, const std::vector<int64_t>& ashape,
           const void* b, aclDataType bdt, const std::vector<int64_t>& bshape,
           void* c, aclDataType cdt, const std::vector<int64_t>& cshape, bool trans_b);

// Causal (or non-causal if mask_u8 == nullptr) GQA FlashAttention in BNSD FP16.
// mask_u8: [Sq, Skv] ACL_BOOL (1 = masked out, 0 = kept), or nullptr.
void pfa_bnsd(h3::DieContext& dc,
              const void* q_bnsd_f16, const void* k_bnsd_f16, const void* v_bnsd_f16,
              const void* mask_u8, void* out_bnsd_f16,
              int64_t H, int64_t Sq, int64_t Skv, int64_t Dh,
              int64_t H_kv, double scale, bool causal);

// Query free/total HBM on current die (in GiB).
inline void query_hbm_gib(double& used_gib, double& total_gib) {
    size_t free_b = 0, total_b = 0;
    if (aclrtGetMemInfo(ACL_HBM_MEM, &free_b, &total_b) == ACL_SUCCESS) {
        total_gib = static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0);
        used_gib = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
    } else {
        used_gib = total_gib = 0.0;
    }
}

void permute_4d(h3::DieContext& dc, const void* x, void* y, aclDataType dt,
                const std::vector<int64_t>& in_shape,
                const std::vector<int64_t>& dims,
                const std::vector<int64_t>& out_shape);

} // namespace h3m2
