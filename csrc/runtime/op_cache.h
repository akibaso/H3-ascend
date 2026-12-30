#pragma once

#include <aclnn/acl_meta.h>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#ifndef H3_API
#define H3_API __attribute__((visibility("default")))
#endif

namespace h3 {

enum class OpKind : uint32_t {
    QMM_V4_NZ_B = 1,
    MM_FP16     = 2,
    PFA_V3_BNSD = 3,
};

struct OpCacheKey {
    int32_t die_id = 0;
    uint32_t kind = 0;
    uint32_t flags = 0;
    int64_t d0 = 0;
    int64_t d1 = 0;
    int64_t d2 = 0;
    int64_t d3 = 0;

    bool operator==(const OpCacheKey& o) const noexcept {
        return die_id == o.die_id && kind == o.kind && flags == o.flags &&
               d0 == o.d0 && d1 == o.d1 && d2 == o.d2 && d3 == o.d3;
    }
};

struct OpCacheKeyHash {
    size_t operator()(const OpCacheKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.die_id) * 0x9E3779B97F4A7C15ULL;
        auto mix = [&](uint64_t v) {
            h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        };
        mix(k.kind);
        mix(k.flags);
        mix(static_cast<uint64_t>(k.d0));
        mix(static_cast<uint64_t>(k.d1));
        mix(static_cast<uint64_t>(k.d2));
        mix(static_cast<uint64_t>(k.d3));
        return static_cast<size_t>(h);
    }
};

struct H3_API OpCacheEntry {
    aclOpExecutor* executor = nullptr;
    uint64_t workspace_size = 0;
    bool repeatable = false;
    std::vector<aclTensor*> inputs;
    std::vector<aclTensor*> outputs;
    std::vector<aclIntArray*> int_arrays;

    OpCacheEntry() = default;
    ~OpCacheEntry();

    OpCacheEntry(const OpCacheEntry&) = delete;
    OpCacheEntry& operator=(const OpCacheEntry&) = delete;

    // Hot-update device pointers before re-executing a repeatable executor.
    bool set_input_addr(size_t index, const void* addr);
    bool set_output_addr(size_t index, void* addr);
};

// Thread-safe LRU cache for repeatable aclOpExecutor instances.
class H3_API OpCache {
public:
    explicit OpCache(size_t max_entries = 256);
    ~OpCache();

    // Lookup and promote to MRU. Caller should hold g_opapi_mutex() across lookup + set_*_addr + launch.
    std::shared_ptr<OpCacheEntry> get(const OpCacheKey& key);

    // Insert or replace entry (evicts LRU if over capacity).
    void put(const OpCacheKey& key, std::shared_ptr<OpCacheEntry> entry);

    void clear();
    size_t size() const;
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }

private:
    using ListItem = std::pair<OpCacheKey, std::shared_ptr<OpCacheEntry>>;
    size_t max_entries_;
    std::list<ListItem> lru_;
    std::unordered_map<OpCacheKey, std::list<ListItem>::iterator, OpCacheKeyHash> map_;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    mutable std::mutex mu_;
};

} // namespace h3
