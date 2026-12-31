#include "h3_m2_common.h"

#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_addcmul.h>
#include <aclnnop/aclnn_cast.h>
#include <aclnnop/aclnn_constant_pad_nd.h>
#include <aclnnop/aclnn_convolution.h>
#include <aclnnop/aclnn_gelu.h>
#include <aclnnop/aclnn_gelu_v2.h>
#include <aclnnop/aclnn_group_norm.h>
#include <aclnnop/aclnn_layer_norm.h>
#include <aclnnop/aclnn_mm.h>
#include <aclnnop/aclnn_mul.h>
#include <aclnnop/aclnn_permute.h>
#include <aclnnop/aclnn_prompt_flash_attention_v3.h>
#include <aclnnop/aclnn_reflection_pad2d.h>
#include <aclnnop/aclnn_rms_norm.h>
#include <aclnnop/aclnn_rotary_position_embedding.h>
#include <aclnnop/aclnn_silu.h>
#include <aclnnop/aclnn_slice.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace h3m2 {

// ============================================================================
// Streaming FIPS-180-4 SHA-256 & Weight File Fingerprinting
// ============================================================================
namespace {

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

void sha256_transform(uint32_t st[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t(blk[4 * i]) << 24) | (uint32_t(blk[4 * i + 1]) << 16) |
               (uint32_t(blk[4 * i + 2]) << 8) | uint32_t(blk[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + kSha256K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

} // namespace

Sha256::Sha256() {
    st[0] = 0x6a09e667u; st[1] = 0xbb67ae85u; st[2] = 0x3c6ef372u; st[3] = 0xa54ff53au;
    st[4] = 0x510e527fu; st[5] = 0x9b05688cu; st[6] = 0x1f83d9abu; st[7] = 0x5be0cd19u;
}

void Sha256::update(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    total_len += len;
    if (buf_len > 0) {
        size_t take = std::min(64 - buf_len, len);
        std::memcpy(buf + buf_len, p, take);
        buf_len += take;
        p += take;
        len -= take;
        if (buf_len == 64) {
            sha256_transform(st, buf);
            buf_len = 0;
        }
    }
    while (len >= 64) {
        sha256_transform(st, p);
        p += 64;
        len -= 64;
    }
    if (len > 0) {
        std::memcpy(buf, p, len);
        buf_len = len;
    }
}

std::array<uint8_t, 32> Sha256::final_bytes() {
    uint64_t bit_len = total_len * 8ULL;
    uint8_t pad = 0x80u;
    update(&pad, 1);
    uint8_t zero = 0;
    while (buf_len != 56) update(&zero, 1);
    uint8_t len_be[8];
    for (int i = 0; i < 8; ++i) len_be[i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);
    update(len_be, 8);
    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
        out[4 * i]     = static_cast<uint8_t>((st[i] >> 24) & 0xFFu);
        out[4 * i + 1] = static_cast<uint8_t>((st[i] >> 16) & 0xFFu);
        out[4 * i + 2] = static_cast<uint8_t>((st[i] >> 8) & 0xFFu);
        out[4 * i + 3] = static_cast<uint8_t>(st[i] & 0xFFu);
    }
    return out;
}

std::string Sha256::final_hex() {
    auto d = final_bytes();
    char hex[65];
    for (int i = 0; i < 32; ++i) std::snprintf(hex + 2 * i, 3, "%02x", d[i]);
    hex[64] = '\0';
    return std::string(hex);
}

std::array<uint8_t, 16> file_header_fingerprint16(const std::string& path) {
    std::array<uint8_t, 16> fp{};
    if (path.empty()) return fp;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return fp;
    const auto end_pos = f.tellg();
    if (end_pos <= 0) return fp;
    const uint64_t fsize = static_cast<uint64_t>(end_pos);

    Sha256 h;
    h.update("H3WFP001", 8);
    h.update(&fsize, sizeof(fsize));

    const size_t head_n = static_cast<size_t>(std::min<uint64_t>(fsize, 65536ULL));
    std::vector<uint8_t> buf(head_n);
    f.seekg(0, std::ios::beg);
    if (f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(head_n))) {
        h.update(buf.data(), head_n);
    }
    if (fsize > head_n) {
        const size_t tail_n = static_cast<size_t>(std::min<uint64_t>(fsize - head_n, 4096ULL));
        buf.resize(tail_n);
        f.seekg(static_cast<std::streamoff>(fsize - tail_n), std::ios::beg);
        if (f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(tail_n))) {
            h.update(buf.data(), tail_n);
        }
    }
    auto d = h.final_bytes();
    std::memcpy(fp.data(), d.data(), 16);
    return fp;
}

std::array<uint8_t, 16> combine_weight_fingerprints(const std::array<uint8_t, 16>& a,
                                                    const std::array<uint8_t, 16>& b) {
    Sha256 h;
    h.update("H3WFPC01", 8);
    h.update(a.data(), a.size());
    h.update(b.data(), b.size());
    auto d = h.final_bytes();
    std::array<uint8_t, 16> out{};
    std::memcpy(out.data(), d.data(), 16);
    return out;
}

// ============================================================================
// Per-Die Repeatable OpCache for M2 Ops (H12 + L1-3/L1-4/L1-5/L1-6)
// ============================================================================
namespace {

enum M2OpKind : uint32_t {
    M2_CONV_ND        = 1,
    M2_RMS_NORM       = 2,
    M2_LAYER_NORM     = 3,
    M2_GROUP_NORM     = 4,
    M2_REFLECT_PAD2D  = 5,
    M2_CONST_PAD_ND   = 6,
    M2_ROPE           = 7,
    M2_SLICE_DIM      = 8,
    M2_GELU_TANH      = 9,
    M2_GELU_EXACT     = 10,
    M2_SILU           = 11,
    M2_ADD            = 12,
    M2_ADD_BCAST      = 13,
    M2_MUL            = 14,
    M2_MULS           = 15,
    M2_ADDCMUL        = 16,
    M2_CAST           = 17,
    M2_PERMUTE        = 18,
};

struct M2OpKey {
    uint32_t kind = 0;
    uint32_t flags = 0;
    std::vector<int64_t> params;

    bool operator==(const M2OpKey& o) const noexcept {
        return kind == o.kind && flags == o.flags && params == o.params;
    }
};

struct M2OpKeyHash {
    size_t operator()(const M2OpKey& k) const noexcept {
        uint64_t h = 0xCBF29CE484222325ULL;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 0x100000001B3ULL;
        };
        mix(k.kind);
        mix(k.flags);
        mix(k.params.size());
        for (int64_t p : k.params) mix(static_cast<uint64_t>(p));
        return static_cast<size_t>(h);
    }
};

struct M2CachedOp {
    aclOpExecutor* executor = nullptr;
    uint64_t workspace_size = 0;
    bool repeatable = false;
    std::vector<aclTensor*> inputs;
    std::vector<aclTensor*> outputs;
    std::vector<aclIntArray*> int_arrays;
    std::vector<aclScalar*> scalars;

    ~M2CachedOp() {
        if (executor && repeatable) {
            aclDestroyAclOpExecutor(executor);
            executor = nullptr;
        }
        for (auto* t : inputs)     { if (t) aclDestroyTensor(t); }
        for (auto* t : outputs)    { if (t) aclDestroyTensor(t); }
        for (auto* a : int_arrays) { if (a) aclDestroyIntArray(a); }
        for (auto* s : scalars)    { if (s) aclDestroyScalar(s); }
    }

    bool bind_addrs(const std::vector<const void*>& in_ptrs, const std::vector<void*>& out_ptrs) const {
        if (!executor || in_ptrs.size() != inputs.size() || out_ptrs.size() != outputs.size()) return false;
        for (size_t i = 0; i < in_ptrs.size(); ++i) {
            if (!inputs[i]) continue;
            if (aclSetInputTensorAddr(executor, i, inputs[i], const_cast<void*>(in_ptrs[i])) != 0) return false;
        }
        for (size_t i = 0; i < out_ptrs.size(); ++i) {
            if (!outputs[i]) continue;
            if (aclSetOutputTensorAddr(executor, i, outputs[i], out_ptrs[i]) != 0) return false;
        }
        return true;
    }
};

struct PerDieM2Cache {
    static constexpr size_t kMaxEntries = 512;
    using ListItem = std::pair<M2OpKey, std::shared_ptr<M2CachedOp>>;
    std::list<ListItem> lru;
    std::unordered_map<M2OpKey, std::list<ListItem>::iterator, M2OpKeyHash> map;
    // Standard h3::OpCache for core matrix/attention ops (mm_op & unmasked pfa_bnsd).
    h3::OpCache core_cache{256};

    std::shared_ptr<M2CachedOp> get(const M2OpKey& key) {
        auto it = map.find(key);
        if (it == map.end()) return nullptr;
        lru.splice(lru.begin(), lru, it->second);
        return it->second->second;
    }

    // Must be called while holding g_die_opapi_mutex(dc.device_id).
    void put(h3::DieContext& dc, const M2OpKey& key, std::shared_ptr<M2CachedOp> entry) {
        std::vector<ListItem> evicted;
        auto it = map.find(key);
        if (it != map.end()) {
            evicted.emplace_back(it->second->first, std::move(it->second->second));
            it->second->second = std::move(entry);
            lru.splice(lru.begin(), lru, it->second);
        } else {
            while (map.size() >= kMaxEntries && !lru.empty()) {
                auto last_key = lru.back().first;
                evicted.emplace_back(std::move(lru.back()));
                map.erase(last_key);
                lru.pop_back();
            }
            lru.emplace_front(key, std::move(entry));
            map[key] = lru.begin();
        }
        if (!evicted.empty()) {
            dc.sync_compute();
        }
        // Evicted entries destroyed here strictly after stream sync.
    }

    void clear_synced(h3::DieContext* dc) {
        std::list<ListItem> old_items;
        map.clear();
        old_items.swap(lru);
        if (dc && (!old_items.empty() || core_cache.size() > 0)) {
            dc->sync_compute();
        }
        core_cache.set_evict_sync(nullptr);
        core_cache.clear();
    }
};

struct M2CacheBank {
    static constexpr int kMaxDies = 16;
    PerDieM2Cache dies[kMaxDies];
};

// Intentionally heap-allocated so process exit after aclFinalize() never runs
// aclDestroyAclOpExecutor on stale CANN state; callers clear explicitly on unload().
M2CacheBank& m2_cache_bank() {
    static M2CacheBank* bank = new M2CacheBank();
    return *bank;
}

PerDieM2Cache& die_cache(int die_id) {
    int idx = (die_id >= 0 && die_id < M2CacheBank::kMaxDies) ? die_id : 0;
    return m2_cache_bank().dies[idx];
}

inline uint32_t float_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline uint64_t double_bits(double v) {
    uint64_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline void ensure_ws_synced(h3::DieContext& dc, uint64_t ws) {
    if (ws > 0 && ws > dc.workspace_bytes) {
        dc.sync_compute();
        dc.ensure_workspace(ws);
    }
}

// Generic cached runner:
// 1. Locks g_die_opapi_mutex(dc.device_id) ONLY on hit -> true dual-die parallelism!
// 2. On miss, acquires g_opapi_mutex() (strict lock order: per-die then global),
//    compiles executor, marks repeatable, executes, and inserts into per-die LRU.
// 3. If pointer hot-swap fails or op is non-repeatable, seamlessly runs one-shot.
template <typename BuildFn, typename ExecFn>
void run_m2_cached(h3::DieContext& dc,
                   const char* what,
                   const M2OpKey& key,
                   const std::vector<const void*>& in_ptrs,
                   const std::vector<void*>& out_ptrs,
                   BuildFn&& build_entry,
                   ExecFn&& exec_fn) {
    std::lock_guard<std::mutex> dlk(h3::g_die_opapi_mutex(dc.device_id));
    dc.set_current();
    auto& cache = die_cache(dc.device_id);

    if (auto hit = cache.get(key)) {
        if (hit->bind_addrs(in_ptrs, out_ptrs)) {
            ensure_ws_synced(dc, hit->workspace_size);
            aclnnStatus st = exec_fn(hit->workspace_size ? dc.workspace_ptr : nullptr,
                                     hit->workspace_size, hit->executor, dc.compute_stream);
            if (st == 0) return;
            throw std::runtime_error(std::string(what) + " (cached) failed: " + std::to_string(st));
        }
        // Hot-swap unsupported for this op/shape: fall through to one-shot build.
    }

    std::lock_guard<std::mutex> glk(h3::g_opapi_mutex());
    dc.set_current();
    auto ne = std::make_shared<M2CachedOp>();
    aclnnStatus st = build_entry(*ne);
    check_status(st, what);
    ne->repeatable = (ne->executor != nullptr && aclSetAclOpExecutorRepeatable(ne->executor) == 0);
    ensure_ws_synced(dc, ne->workspace_size);
    st = exec_fn(ne->workspace_size ? dc.workspace_ptr : nullptr,
                 ne->workspace_size, ne->executor, dc.compute_stream);
    if (st != 0) {
        if (!ne->repeatable) ne->executor = nullptr;
        check_status(st, what);
    }
    if (ne->repeatable) {
        cache.put(dc, key, std::move(ne));
    } else {
        ne->executor = nullptr;
    }
}

inline void append_shape(std::vector<int64_t>& dst, const std::vector<int64_t>& s) {
    dst.push_back(static_cast<int64_t>(s.size()));
    dst.insert(dst.end(), s.begin(), s.end());
}

inline aclScalar* make_scalar_f32(float v) {
    aclScalar* s = aclCreateScalar(&v, ACL_FLOAT);
    if (!s) throw std::runtime_error("aclCreateScalar(float) failed");
    return s;
}

inline aclIntArray* make_iarr(const std::vector<int64_t>& v) {
    aclIntArray* a = aclCreateIntArray(v.data(), static_cast<uint32_t>(v.size()));
    if (!a) throw std::runtime_error("aclCreateIntArray failed");
    return a;
}

} // namespace

void clear_m2_op_cache(h3::DieContext& dc) {
    std::lock_guard<std::mutex> dlk(h3::g_die_opapi_mutex(dc.device_id));
    dc.set_current();
    die_cache(dc.device_id).clear_synced(&dc);
}

void clear_all_m2_op_caches() {
    auto& bank = m2_cache_bank();
    for (int d = 0; d < M2CacheBank::kMaxDies; ++d) {
        std::lock_guard<std::mutex> dlk(h3::g_die_opapi_mutex(d));
        bank.dies[d].clear_synced(nullptr);
    }
}

// ============================================================================
// Cached aclnn Op Wrappers
// ============================================================================

void conv_nd(h3::DieContext& dc,
             const void* x, aclDataType xdt, const std::vector<int64_t>& xshape,
             const void* w, aclDataType wdt, const std::vector<int64_t>& wshape,
             const void* bias, aclDataType bias_dt,
             const std::vector<int64_t>& stride, const std::vector<int64_t>& pad,
             const std::vector<int64_t>& dil, bool transposed,
             const std::vector<int64_t>& out_pad,
             void* out, aclDataType out_dt, const std::vector<int64_t>& oshape) {
    aclFormat fmt = ACL_FORMAT_ND;
    if (xshape.size() == 3) fmt = ACL_FORMAT_NCL;
    else if (xshape.size() == 4) fmt = ACL_FORMAT_NCHW;
    else if (xshape.size() == 5) fmt = ACL_FORMAT_NCDHW;

    M2OpKey key;
    key.kind = M2_CONV_ND;
    key.flags = (static_cast<uint32_t>(xdt) & 0xFFu) |
                ((static_cast<uint32_t>(wdt) & 0xFFu) << 8) |
                ((static_cast<uint32_t>(out_dt) & 0xFFu) << 16) |
                (transposed ? (1u << 24) : 0u) |
                (bias ? (1u << 25) : 0u) |
                ((static_cast<uint32_t>(bias_dt) & 0x1Fu) << 26);
    append_shape(key.params, xshape);
    append_shape(key.params, wshape);
    append_shape(key.params, oshape);
    append_shape(key.params, stride);
    append_shape(key.params, pad);
    append_shape(key.params, dil);
    append_shape(key.params, out_pad);

    std::vector<const void*> in_ptrs = {x, w};
    if (bias) in_ptrs.push_back(bias);
    std::vector<void*> out_ptrs = {out};

    run_m2_cached(dc, "aclnnConvolution", key, in_ptrs, out_ptrs,
        [&](M2CachedOp& ne) {
            ne.inputs.push_back(nd(const_cast<void*>(x), xdt, xshape, fmt));
            ne.inputs.push_back(nd(const_cast<void*>(w), wdt, wshape, fmt));
            aclTensor* bt = nullptr;
            if (bias) {
                bt = nd(const_cast<void*>(bias), bias_dt, {transposed ? wshape[1] : wshape[0]});
                ne.inputs.push_back(bt);
            }
            ne.outputs.push_back(nd(out, out_dt, oshape, fmt));
            aclIntArray* st_a = make_iarr(stride); ne.int_arrays.push_back(st_a);
            aclIntArray* pd_a = make_iarr(pad);    ne.int_arrays.push_back(pd_a);
            aclIntArray* dl_a = make_iarr(dil);    ne.int_arrays.push_back(dl_a);
            aclIntArray* op_a = make_iarr(out_pad); ne.int_arrays.push_back(op_a);
            return aclnnConvolutionGetWorkspaceSize(
                ne.inputs[0], ne.inputs[1], bt,
                st_a, pd_a, dl_a, transposed, op_a,
                /*groups=*/1, ne.outputs[0], /*cubeMathType=*/1,
                &ne.workspace_size, &ne.executor);
        },
        [](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnConvolution(ws, wss, ex, s);
        });
}

void rms_norm_2d(h3::DieContext& dc,
                 const void* x, const void* gamma, double eps,
                 void* y, void* rstd, aclDataType dt, int64_t rows, int64_t cols) {
    M2OpKey key;
    key.kind = M2_RMS_NORM;
    key.flags = (static_cast<uint32_t>(dt) & 0xFFu) | ((x == y) ? (1u << 8) : 0u);
    key.params = {rows, cols, static_cast<int64_t>(double_bits(eps))};

    run_m2_cached(dc, "aclnnRmsNorm", key, {x, gamma}, {y, rstd},
        [&](M2CachedOp& ne) {
            ne.inputs.push_back(nd(const_cast<void*>(x), dt, {rows, cols}));
            ne.inputs.push_back(nd(const_cast<void*>(gamma), dt, {cols}));
            ne.outputs.push_back(nd(y, dt, {rows, cols}));
            ne.outputs.push_back(nd(rstd, ACL_FLOAT, {rows, 1}));
            return aclnnRmsNormGetWorkspaceSize(
                ne.inputs[0], ne.inputs[1], eps, ne.outputs[0], ne.outputs[1],
                &ne.workspace_size, &ne.executor);
        },
        [](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnRmsNorm(ws, wss, ex, s);
        });
}

void layer_norm_2d(h3::DieContext& dc,
                   const void* x, const void* w, const void* b, double eps,
                   void* y, void* mean_buf, void* rstd_buf,
                   aclDataType dt, int64_t rows, int64_t cols) {
    if (w && b) {
        M2OpKey key;
        key.kind = M2_LAYER_NORM;
        key.flags = (static_cast<uint32_t>(dt) & 0xFFu) | ((x == y) ? (1u << 8) : 0u);
        key.params = {rows, cols, static_cast<int64_t>(double_bits(eps))};
        run_m2_cached(dc, "aclnnLayerNorm", key, {x, w, b}, {y, mean_buf, rstd_buf},
            [&](M2CachedOp& ne) {
                ne.inputs.push_back(nd(const_cast<void*>(x), dt, {rows, cols}));
                ne.inputs.push_back(nd(const_cast<void*>(w), dt, {cols}));
                ne.inputs.push_back(nd(const_cast<void*>(b), dt, {cols}));
                ne.outputs.push_back(nd(y, dt, {rows, cols}));
                ne.outputs.push_back(nd(mean_buf, ACL_FLOAT, {rows, 1}));
                ne.outputs.push_back(nd(rstd_buf, ACL_FLOAT, {rows, 1}));
                aclIntArray* norm_shape = make_iarr({cols});
                ne.int_arrays.push_back(norm_shape);
                return aclnnLayerNormGetWorkspaceSize(
                    ne.inputs[0], norm_shape, ne.inputs[1], ne.inputs[2], eps,
                    ne.outputs[0], ne.outputs[1], ne.outputs[2],
                    &ne.workspace_size, &ne.executor);
            },
            [](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
                return aclnnLayerNorm(ws, wss, ex, s);
            });
        return;
    }

    // Optional null weight/bias path: one-shot under strict lock order.
    std::lock_guard<std::mutex> dlk(h3::g_die_opapi_mutex(dc.device_id));
    std::lock_guard<std::mutex> glk(h3::g_opapi_mutex());
    TensorRAII xt(nd(const_cast<void*>(x), dt, {rows, cols}));
    TensorRAII wt(w ? nd(const_cast<void*>(w), dt, {cols}) : nullptr);
    TensorRAII bt(b ? nd(const_cast<void*>(b), dt, {cols}) : nullptr);
    TensorRAII yt(nd(y, dt, {rows, cols}));
    TensorRAII mt(nd(mean_buf, ACL_FLOAT, {rows, 1}));
    TensorRAII rt(nd(rstd_buf, ACL_FLOAT, {rows, 1}));
    IntArray norm_shape({cols});
    run_op_locked(dc, "aclnnLayerNorm",
        [&](uint64_t* ws, aclOpExecutor** ex) {
            return aclnnLayerNormGetWorkspaceSize(
                xt, norm_shape.arr, wt ? wt.t : nullptr, bt ? bt.t : nullptr,
                eps, yt, mt, rt, ws, ex);
        },
        [](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnLayerNorm(ws, wss, ex, s);
        });
}

void group_norm_4d(h3::DieContext& dc,
                   const void* x, const void* gamma, const void* beta,
                   int64_t N, int64_t C, int64_t HxW, int64_t groups, double eps,
                   void* out, void* mean_buf, void* rstd_buf, aclDataType dt) {
    M2OpKey key;
    key.kind = M2_GROUP_NORM;
    key.flags = (static_cast<uint32_t>(dt) & 0xFFu) | ((x == out) ? (1u << 8) : 0u);
    key.params = {N, C, HxW, groups, static_cast<int64_t>(double_bits(eps))};

    run_m2_cached(dc, "aclnnGroupNorm", key, {x, gamma, beta}, {out, mean_buf, rstd_buf},
        [&](M2CachedOp& ne) {
            ne.inputs.push_back(nd(const_cast<void*>(x), dt, {N, C, HxW}));
            ne.inputs.push_back(nd(const_cast<void*>(gamma), dt, {C}));
            ne.inputs.push_back(nd(const_cast<void*>(beta), dt, {C}));
            ne.outputs.push_back(nd(out, dt, {N, C, HxW}));
            ne.outputs.push_back(nd(mean_buf, dt, {N, groups}));
            ne.outputs.push_back(nd(rstd_buf, dt, {N, groups}));
            return aclnnGroupNormGetWorkspaceSize(
                ne.inputs[0], ne.inputs[1], ne.inputs[2],
                N, C, HxW, groups, eps,
                ne.outputs[0], ne.outputs[1], ne.outputs[2],
                &ne.workspace_size, &ne.executor);
        },
        [](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnGroupNorm(ws, wss, ex, s);
        });
}

void reflection_pad2d(h3::DieContext& dc,
                      const void* x, const std::vector<int64_t>& xshape,
                      const std::vector<int64_t>& pad_lrtb,
                      void* out, const std::vector<int64_t>& oshape, aclDataType dt) {
    M2OpKey key;
    key.kind = M2_REFLECT_PAD2D;
    key.flags = static_cast<uint32_t>(dt);
    append_shape(key.params, xshape);
    append_shape(key.params, pad_lrtb);
    append_shape(key.params, oshape);

    run_m2_cached(dc, "aclnnReflectionPad2d", key, {x}, {out},
        [&](M2CachedOp& ne) {
            ne.inputs.push_back(nd(const_cast<void*>(x), dt, xshape));
            ne.outputs.push_back(nd(out, dt, oshape));
            aclIntArray* p_arr = make_iarr(pad_lrtb);
            ne.int_arrays.push_back(p_arr);
            return aclnnReflectionPad2dGetWorkspaceSize(
                ne.inputs[0], p_arr, ne.outputs[0], &ne.workspace_size, &ne.executor);
        },
        [](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnReflectionPad2d(ws, wss, ex, s);
        });
}

void constant_pad_nd(h3::DieContext& dc,
                     const void* x, const std::vector<int64_t>& xshape,
                     const std::vector<int64_t>& pads, float value,
                     void* out, const std::vector<int64_t>& oshape, aclDataType dt) {
    M2OpKey key;
    key.kind = M2_CONST_PAD_ND;
    key.flags = static_cast<uint32_t>(dt);
    key.params.push_back(static_cast<int64_t>(float_bits(value)));
    append_shape(key.params, xshape);
    append_shape(key.params, pads);
    append_shape(key.params, oshape);

    run_m2_cached(dc, "aclnnConstantPadNd", key, {x}, {out},
        [&](M2CachedOp& ne) {
            ne.inputs.push_back(nd(const_cast<void*>(x), dt, xshape));
            ne.outputs.push_back(nd(out, dt, oshape));
            aclIntArray* p_arr = make_iarr(pads);
            ne.int_arrays.push_back(p_arr);
            aclScalar* val_s = make_scalar_f32(value);
            ne.scalars.push_back(val_s);
            return aclnnConstantPadNdGetWorkspaceSize(
                ne.inputs[0], p_arr, val_s, ne.outputs[0], &ne.workspace_size, &ne.executor);
        },
        [](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnConstantPadNd(ws, wss, ex, s);
        });
}

void rotary_pos_emb(h3::DieContext& dc,
                    const void* x, const void* cos, const void* sin, void* out,
                    const std::vector<int64_t>& xshape,
                    const std::vector<int64_t>& cs_shape,
                    aclDataType dt, int64_t mode) {
    M2OpKey key;
    key.kind = M2_ROPE;
    key.flags = (static_cast<uint32_t>(dt) & 0xFFu) |
                ((static_cast<uint32_t>(mode) & 0xFu) << 8) |
                ((x == out) ? (1u << 12) : 0u);
    append_shape(key.params, xshape);
    append_shape(key.params, cs_shape);

    run_m2_cached(dc, "aclnnRotaryPositionEmbedding", key, {x, cos, sin}, {out},
        [&](M2CachedOp& ne) {
            ne.inputs.push_back(nd(const_cast<void*>(x), dt, xshape));
            ne.inputs.push_back(nd(const_cast<void*>(cos), dt, cs_shape));
            ne.inputs.push_back(nd(const_cast<void*>(sin), dt, cs_shape));
            ne.outputs.push_back(nd(out, dt, xshape));
            return aclnnRotaryPositionEmbeddingGetWorkspaceSize(
                ne.inputs[0], ne.inputs[1], ne.inputs[2], mode, ne.outputs[0],
                &ne.workspace_size, &ne.executor);
        },
        [](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnRotaryPositionEmbedding(ws, wss, ex, s);
        });
}

void slice_dim(h3::DieContext& dc,
               const void* x, const std::vector<int64_t>& xshape,
               int64_t dim, int64_t start, int64_t end,
               void* out, const std::vector<int64_t>& oshape, aclDataType dt) {
    M2OpKey key;
    key.kind = M2_SLICE_DIM;
    key.flags = static_cast<uint32_t>(dt);
    key.params = {dim, start, end};
    append_shape(key.params, xshape);
    append_shape(key.params, oshape);

    run_m2_cached(dc, "aclnnSlice", key, {x}, {out},
        [&](M2CachedOp& ne) {
            ne.inputs.push_back(nd(const_cast<void*>(x), dt, xshape));
            ne.outputs.push_back(nd(out, dt, oshape));
            return aclnnSliceGetWorkspaceSize(
                ne.inputs[0], dim, start, end, /*step=*/1, ne.outputs[0],
                &ne.workspace_size, &ne.executor);
        },
        [](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnSlice(ws, wss, ex, s);
        });
}

void gelu_tanh(h3::DieContext& dc, const void* x, void* y, aclDataType dt, const std::vector<int64_t>& shape) {
    M2OpKey key;
    key.kind = M2_GELU_TANH;
    key.flags = (static_cast<uint32_t>(dt) & 0xFFu) | ((x == y) ? (1u << 8) : 0u);
    key.params = shape;

    run_m2_cached(dc, "aclnnGeluV2", key, {x}, {y},
        [&](M2CachedOp& ne) {
            ne.inputs.push_back(nd(const_cast<void*>(x), dt, shape));
            ne.outputs.push_back(nd(y, dt, shape));
            return aclnnGeluV2GetWorkspaceSize(
                ne.inputs[0], /*approximate=*/1, ne.outputs[0], &ne.workspace_size, &ne.executor);
        },
        [](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnGeluV2(ws, wss, ex, s);
        });
}

void gelu_exact(h3::DieContext& dc, const void* x, void* y, aclDataType dt, const std::vector<int64_t>& shape) {
    M2OpKey key;
    key.kind = M2_GELU_EXACT;
    key.flags = (static_cast<uint32_t>(dt) & 0xFFu) | ((x == y) ? (1u << 8) : 0u);
    key.params = shape;

    run_m2_cached(dc, "aclnnGelu", key, {x}, {y},
        [&](M2CachedOp& ne) {
            ne.inputs.push_back(nd(const_cast<void*>(x), dt, shape));
            ne.outputs.push_back(nd(y, dt, shape));
            return aclnnGeluGetWorkspaceSize(
                ne.inputs[0], ne.outputs[0], &ne.workspace_size, &ne.executor);
        },
        [](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnGelu(ws, wss, ex, s);
        });
}

void silu_op(h3::DieContext& dc, const void* x, void* y, aclDataType dt, const std::vector<int64_t>& shape) {
    M2OpKey key;
    key.kind = M2_SILU;
    key.flags = (static_cast<uint32_t>(dt) & 0xFFu) | ((x == y) ? (1u << 8) : 0u);
    key.params = shape;

    run_m2_cached(dc, "aclnnSilu", key, {x}, {y},
        [&](M2CachedOp& ne) {
            ne.inputs.push_back(nd(const_cast<void*>(x), dt, shape));
            ne.outputs.push_back(nd(y, dt, shape));
            return aclnnSiluGetWorkspaceSize(
                ne.inputs[0], ne.outputs[0], &ne.workspace_size, &ne.executor);
        },
        [](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnSilu(ws, wss, ex, s);
        });
}

void add_op(h3::DieContext& dc, const void* a, const void* b, void* y, aclDataType dt, const std::vector<int64_t>& shape) {
    M2OpKey key;
    key.kind = M2_ADD;
    key.flags = (static_cast<uint32_t>(dt) & 0xFFu) |
                ((a == y) ? (1u << 8) : 0u) |
                ((b == y) ? (1u << 9) : 0u);
    key.params = shape;

    run_m2_cached(dc, "aclnnAdd", key, {a, b}, {y},
        [&](M2CachedOp& ne) {
            ne.inputs.push_back(nd(const_cast<void*>(a), dt, shape));
            ne.inputs.push_back(nd(const_cast<void*>(b), dt, shape));
            ne.outputs.push_back(nd(y, dt, shape));
            aclScalar* one = make_scalar_f32(1.0f);
            ne.scalars.push_back(one);
            return aclnnAddGetWorkspaceSize(
                ne.inputs[0], ne.inputs[1], one, ne.outputs[0], &ne.workspace_size, &ne.executor);
        },
        [](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnAdd(ws, wss, ex, s);
        });
}

void add_broadcast_op(h3::DieContext& dc,
                      const void* a, const std::vector<int64_t>& ashape,
                      const void* b, const std::vector<int64_t>& bshape,
                      void* y, const std::vector<int64_t>& yshape, aclDataType dt) {
    M2OpKey key;
    key.kind = M2_ADD_BCAST;
    key.flags = (static_cast<uint32_t>(dt) & 0xFFu) | ((a == y) ? (1u << 8) : 0u);
    append_shape(key.params, ashape);
    append_shape(key.params, bshape);
    append_shape(key.params, yshape);

    run_m2_cached(dc, "aclnnAdd(bcast)", key, {a, b}, {y},
        [&](M2CachedOp& ne) {
            ne.inputs.push_back(nd(const_cast<void*>(a), dt, ashape));
            ne.inputs.push_back(nd(const_cast<void*>(b), dt, bshape));
            ne.outputs.push_back(nd(y, dt, yshape));
            aclScalar* one = make_scalar_f32(1.0f);
            ne.scalars.push_back(one);
            return aclnnAddGetWorkspaceSize(
                ne.inputs[0], ne.inputs[1], one, ne.outputs[0], &ne.workspace_size, &ne.executor);
        },
        [](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnAdd(ws, wss, ex, s);
        });
}

void mul_op(h3::DieContext& dc, const void* a, const void* b, void* y, aclDataType dt, const std::vector<int64_t>& shape) {
    M2OpKey key;
    key.kind = M2_MUL;
    key.flags = (static_cast<uint32_t>(dt) & 0xFFu) |
                ((a == y) ? (1u << 8) : 0u) |
                ((b == y) ? (1u << 9) : 0u);
    key.params = shape;

    run_m2_cached(dc, "aclnnMul", key, {a, b}, {y},
        [&](M2CachedOp& ne) {
            ne.inputs.push_back(nd(const_cast<void*>(a), dt, shape));
            ne.inputs.push_back(nd(const_cast<void*>(b), dt, shape));
            ne.outputs.push_back(nd(y, dt, shape));
            return aclnnMulGetWorkspaceSize(
                ne.inputs[0], ne.inputs[1], ne.outputs[0], &ne.workspace_size, &ne.executor);
        },
        [](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnMul(ws, wss, ex, s);
        });
}

void muls_op(h3::DieContext& dc, const void* a, float scalar, void* y, aclDataType dt, const std::vector<int64_t>& shape) {
    M2OpKey key;
    key.kind = M2_MULS;
    key.flags = (static_cast<uint32_t>(dt) & 0xFFu) | ((a == y) ? (1u << 8) : 0u);
    key.params.push_back(static_cast<int64_t>(float_bits(scalar)));
    append_shape(key.params, shape);

    run_m2_cached(dc, "aclnnMuls", key, {a}, {y},
        [&](M2CachedOp& ne) {
            ne.inputs.push_back(nd(const_cast<void*>(a), dt, shape));
            ne.outputs.push_back(nd(y, dt, shape));
            aclScalar* s = make_scalar_f32(scalar);
            ne.scalars.push_back(s);
            return aclnnMulsGetWorkspaceSize(
                ne.inputs[0], s, ne.outputs[0], &ne.workspace_size, &ne.executor);
        },
        [](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnMuls(ws, wss, ex, s);
        });
}

void addcmul_op(h3::DieContext& dc,
                const void* res, const std::vector<int64_t>& rshape,
                const void* t1, const std::vector<int64_t>& s1,
                const void* t2, const std::vector<int64_t>& s2,
                void* out, const std::vector<int64_t>& oshape, aclDataType dt) {
    M2OpKey key;
    key.kind = M2_ADDCMUL;
    key.flags = (static_cast<uint32_t>(dt) & 0xFFu) | ((res == out) ? (1u << 8) : 0u);
    append_shape(key.params, rshape);
    append_shape(key.params, s1);
    append_shape(key.params, s2);
    append_shape(key.params, oshape);

    run_m2_cached(dc, "aclnnAddcmul", key, {res, t1, t2}, {out},
        [&](M2CachedOp& ne) {
            ne.inputs.push_back(nd(const_cast<void*>(res), dt, rshape));
            ne.inputs.push_back(nd(const_cast<void*>(t1), dt, s1));
            ne.inputs.push_back(nd(const_cast<void*>(t2), dt, s2));
            ne.outputs.push_back(nd(out, dt, oshape));
            aclScalar* one = make_scalar_f32(1.0f);
            ne.scalars.push_back(one);
            return aclnnAddcmulGetWorkspaceSize(
                ne.inputs[0], ne.inputs[1], ne.inputs[2], one, ne.outputs[0],
                &ne.workspace_size, &ne.executor);
        },
        [](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnAddcmul(ws, wss, ex, s);
        });
}

void cast_op(h3::DieContext& dc, const void* src, aclDataType sdt,
             void* dst, aclDataType ddt, const std::vector<int64_t>& shape) {
    M2OpKey key;
    key.kind = M2_CAST;
    key.flags = (static_cast<uint32_t>(sdt) & 0xFFu) | ((static_cast<uint32_t>(ddt) & 0xFFu) << 8);
    key.params = shape;

    run_m2_cached(dc, "aclnnCast", key, {src}, {dst},
        [&](M2CachedOp& ne) {
            ne.inputs.push_back(nd(const_cast<void*>(src), sdt, shape));
            ne.outputs.push_back(nd(dst, ddt, shape));
            return aclnnCastGetWorkspaceSize(
                ne.inputs[0], ddt, ne.outputs[0], &ne.workspace_size, &ne.executor);
        },
        [](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnCast(ws, wss, ex, s);
        });
}

void mm_op(h3::DieContext& dc,
           const void* a, aclDataType adt, const std::vector<int64_t>& ashape,
           const void* b, aclDataType bdt, const std::vector<int64_t>& bshape,
           void* c, aclDataType cdt, const std::vector<int64_t>& cshape, bool trans_b) {
    // Route matrix multiply through h3::OpCache under per-die mutex (H12).
    const int64_t M = ashape[0];
    const int64_t K = ashape[1];
    const int64_t N = cshape[1];
    const uint32_t flags = (static_cast<uint32_t>(adt) & 0xFFu) |
                           ((static_cast<uint32_t>(bdt) & 0xFFu) << 8) |
                           ((static_cast<uint32_t>(cdt) & 0xFFu) << 16) |
                           (trans_b ? (1u << 24) : 0u);
    h3::OpCacheKey key{dc.device_id, static_cast<uint32_t>(h3::OpKind::MM_FP16),
                       flags, M, K, N, 0, 0};

    std::lock_guard<std::mutex> dlk(h3::g_die_opapi_mutex(dc.device_id));
    dc.set_current();
    auto& core = die_cache(dc.device_id).core_cache;
    if (auto hit = core.get(key)) {
        if (hit->set_input_addr(0, a) && hit->set_input_addr(1, b) && hit->set_output_addr(0, c)) {
            ensure_ws_synced(dc, hit->workspace_size);
            aclnnStatus st = aclnnMm(hit->workspace_size ? dc.workspace_ptr : nullptr,
                                     hit->workspace_size, hit->executor, dc.compute_stream);
            check_status(st, "aclnnMm(cached)");
            return;
        }
    }

    std::lock_guard<std::mutex> glk(h3::g_opapi_mutex());
    dc.set_current();
    auto ne = std::make_shared<h3::OpCacheEntry>();
    aclTensor* bt = nullptr;
    if (trans_b) {
        int64_t view[2] = {bshape[1], bshape[0]};
        int64_t strides[2] = {1, bshape[1]};
        bt = aclCreateTensor(view, 2, bdt, strides, 0, ACL_FORMAT_ND, bshape.data(), 2,
                             const_cast<void*>(b));
    } else {
        bt = nd(const_cast<void*>(b), bdt, bshape);
    }
    ne->inputs.push_back(nd(const_cast<void*>(a), adt, ashape));
    ne->inputs.push_back(bt);
    ne->outputs.push_back(nd(c, cdt, cshape));

    int8_t cube_math = 1;
    check_status(aclnnMmGetWorkspaceSize(
        ne->inputs[0], ne->inputs[1], ne->outputs[0], cube_math,
        &ne->workspace_size, &ne->executor), "aclnnMmGetWorkspaceSize");
    ne->repeatable = (aclSetAclOpExecutorRepeatable(ne->executor) == 0);
    ensure_ws_synced(dc, ne->workspace_size);
    aclnnStatus st = aclnnMm(ne->workspace_size ? dc.workspace_ptr : nullptr,
                             ne->workspace_size, ne->executor, dc.compute_stream);
    if (st != 0) {
        if (!ne->repeatable) ne->executor = nullptr;
        check_status(st, "aclnnMm");
    }
    if (ne->repeatable) {
        core.set_evict_sync([&dc](int32_t) { dc.sync_compute(); });
        core.put(key, std::move(ne));
        core.set_evict_sync(nullptr);
    } else {
        ne->executor = nullptr;
    }
}

void pfa_bnsd(h3::DieContext& dc,
              const void* q_bnsd_f16, const void* k_bnsd_f16, const void* v_bnsd_f16,
              const void* mask_u8, void* out_bnsd_f16,
              int64_t H, int64_t Sq, int64_t Skv, int64_t Dh,
              int64_t H_kv, double scale, bool causal) {
    if (H <= 0 || Sq <= 0 || Skv <= 0 || Dh <= 0) return;
    if (H_kv <= 0) H_kv = H;
    const double sc = (scale > 0.0) ? scale : (1.0 / std::sqrt(static_cast<double>(Dh)));
    const int64_t next_tokens = causal ? 0 : 2147483647;
    char layout[] = "BNSD";

    // Unmasked fast path (Video VAE Decoder 36L & Qwen3-VL Vision 27L): cached in h3::OpCache (H1/H12).
    if (!mask_u8) {
        const uint32_t sc_bits = float_bits(static_cast<float>(sc));
        const uint32_t flags = (static_cast<uint32_t>(H_kv) & 0xFFFFu) | (causal ? (1u << 16) : 0u);
        h3::OpCacheKey key{dc.device_id, static_cast<uint32_t>(h3::OpKind::PFA_V3_BNSD),
                           flags, H, Sq, Skv, Dh, sc_bits};

        std::lock_guard<std::mutex> dlk(h3::g_die_opapi_mutex(dc.device_id));
        dc.set_current();
        auto& core = die_cache(dc.device_id).core_cache;
        if (auto hit = core.get(key)) {
            if (hit->set_input_addr(0, q_bnsd_f16) &&
                hit->set_input_addr(1, k_bnsd_f16) &&
                hit->set_input_addr(2, v_bnsd_f16) &&
                hit->set_output_addr(0, out_bnsd_f16)) {
                ensure_ws_synced(dc, hit->workspace_size);
                aclnnStatus st = aclnnPromptFlashAttentionV3(
                    hit->workspace_size ? dc.workspace_ptr : nullptr,
                    hit->workspace_size, hit->executor, dc.compute_stream);
                check_status(st, "aclnnPromptFlashAttentionV3(cached)");
                return;
            }
        }

        std::lock_guard<std::mutex> glk(h3::g_opapi_mutex());
        dc.set_current();
        auto ne = std::make_shared<h3::OpCacheEntry>();
        ne->inputs.push_back(nd(const_cast<void*>(q_bnsd_f16), ACL_FLOAT16, {1, H, Sq, Dh}));
        ne->inputs.push_back(nd(const_cast<void*>(k_bnsd_f16), ACL_FLOAT16, {1, H_kv, Skv, Dh}));
        ne->inputs.push_back(nd(const_cast<void*>(v_bnsd_f16), ACL_FLOAT16, {1, H_kv, Skv, Dh}));
        ne->outputs.push_back(nd(out_bnsd_f16, ACL_FLOAT16, {1, H, Sq, Dh}));

        check_status(aclnnPromptFlashAttentionV3GetWorkspaceSize(
            ne->inputs[0], ne->inputs[1], ne->inputs[2],
            nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            H, sc, 2147483647, next_tokens, layout, H_kv,
            /*sparseMode=*/0, /*innerPrecise=*/1,
            ne->outputs[0], &ne->workspace_size, &ne->executor),
            "aclnnPromptFlashAttentionV3GetWorkspaceSize");
        ne->repeatable = (aclSetAclOpExecutorRepeatable(ne->executor) == 0);
        ensure_ws_synced(dc, ne->workspace_size);
        aclnnStatus st = aclnnPromptFlashAttentionV3(
            ne->workspace_size ? dc.workspace_ptr : nullptr,
            ne->workspace_size, ne->executor, dc.compute_stream);
        if (st != 0) {
            if (!ne->repeatable) ne->executor = nullptr;
            check_status(st, "aclnnPromptFlashAttentionV3");
        }
        if (ne->repeatable) {
            core.set_evict_sync([&dc](int32_t) { dc.sync_compute(); });
            core.put(key, std::move(ne));
            core.set_evict_sync(nullptr);
        } else {
            ne->executor = nullptr;
        }
        return;
    }

    // Masked path (Qwen3-VL LM causal mask): one-shot under strict lock order.
    std::lock_guard<std::mutex> dlk(h3::g_die_opapi_mutex(dc.device_id));
    std::lock_guard<std::mutex> glk(h3::g_opapi_mutex());
    TensorRAII qt(nd(const_cast<void*>(q_bnsd_f16), ACL_FLOAT16, {1, H, Sq, Dh}));
    TensorRAII kt(nd(const_cast<void*>(k_bnsd_f16), ACL_FLOAT16, {1, H_kv, Skv, Dh}));
    TensorRAII vt(nd(const_cast<void*>(v_bnsd_f16), ACL_FLOAT16, {1, H_kv, Skv, Dh}));
    TensorRAII ot(nd(out_bnsd_f16, ACL_FLOAT16, {1, H, Sq, Dh}));
    TensorRAII mt(nd(const_cast<void*>(mask_u8), ACL_BOOL, {Sq, Skv}));
    run_op_locked(dc, "aclnnPromptFlashAttentionV3",
        [&](uint64_t* ws, aclOpExecutor** ex) {
            return aclnnPromptFlashAttentionV3GetWorkspaceSize(
                qt, kt, vt,
                nullptr, mt.t, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                H, sc, 2147483647, next_tokens, layout, H_kv,
                /*sparseMode=*/0, /*innerPrecise=*/1,
                ot, ws, ex);
        },
        [](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnPromptFlashAttentionV3(ws, wss, ex, s);
        });
}

void permute_4d(h3::DieContext& dc, const void* x, void* y, aclDataType dt,
                const std::vector<int64_t>& in_shape,
                const std::vector<int64_t>& dims,
                const std::vector<int64_t>& out_shape) {
    M2OpKey key;
    key.kind = M2_PERMUTE;
    key.flags = static_cast<uint32_t>(dt);
    append_shape(key.params, in_shape);
    append_shape(key.params, dims);
    append_shape(key.params, out_shape);

    run_m2_cached(dc, "aclnnPermute", key, {x}, {y},
        [&](M2CachedOp& ne) {
            ne.inputs.push_back(nd(const_cast<void*>(x), dt, in_shape));
            ne.outputs.push_back(nd(y, dt, out_shape));
            aclIntArray* d_arr = make_iarr(dims);
            ne.int_arrays.push_back(d_arr);
            return aclnnPermuteGetWorkspaceSize(
                ne.inputs[0], d_arr, ne.outputs[0], &ne.workspace_size, &ne.executor);
        },
        [](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnPermute(ws, wss, ex, s);
        });
}

} // namespace h3m2
