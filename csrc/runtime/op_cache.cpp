#include "op_cache.h"

#include <unordered_set>

namespace h3 {

OpCacheEntry::~OpCacheEntry() {
    if (executor && repeatable) {
        aclDestroyAclOpExecutor(executor);
        executor = nullptr;
    }
    for (auto* t : inputs) {
        if (t) aclDestroyTensor(t);
    }
    for (auto* t : outputs) {
        if (t) aclDestroyTensor(t);
    }
    for (auto* a : int_arrays) {
        if (a) aclDestroyIntArray(a);
    }
}

bool OpCacheEntry::set_input_addr(size_t index, const void* addr) {
    if (!executor || index >= inputs.size() || !inputs[index]) return false;
    return aclSetInputTensorAddr(executor, index, inputs[index], const_cast<void*>(addr)) == 0;
}

bool OpCacheEntry::set_output_addr(size_t index, void* addr) {
    if (!executor || index >= outputs.size() || !outputs[index]) return false;
    return aclSetOutputTensorAddr(executor, index, outputs[index], addr) == 0;
}

OpCache::OpCache(size_t max_entries) : max_entries_(max_entries > 0 ? max_entries : 1) {}

OpCache::~OpCache() {
    clear();
}

void OpCache::set_evict_sync(EvictSyncFn fn) {
    std::lock_guard<std::mutex> lk(mu_);
    evict_sync_ = std::move(fn);
}

std::shared_ptr<OpCacheEntry> OpCache::get(const OpCacheKey& key) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(key);
    if (it == map_.end()) {
        misses_++;
        return nullptr;
    }
    hits_++;
    lru_.splice(lru_.begin(), lru_, it->second);
    return it->second->second;
}

void OpCache::put(const OpCacheKey& key, std::shared_ptr<OpCacheEntry> entry) {
    std::vector<ListItem> evicted;
    EvictSyncFn sync_fn;
    {
        std::lock_guard<std::mutex> lk(mu_);
        sync_fn = evict_sync_;
        auto it = map_.find(key);
        if (it != map_.end()) {
            evicted.emplace_back(it->second->first, std::move(it->second->second));
            it->second->second = std::move(entry);
            lru_.splice(lru_.begin(), lru_, it->second);
        } else {
            while (map_.size() >= max_entries_ && !lru_.empty()) {
                auto last_key = lru_.back().first;
                evicted.emplace_back(std::move(lru_.back()));
                map_.erase(last_key);
                lru_.pop_back();
            }
            lru_.emplace_front(key, std::move(entry));
            map_[key] = lru_.begin();
        }
    }
    if (!evicted.empty() && sync_fn) {
        std::unordered_set<int32_t> synced_dies;
        for (const auto& item : evicted) {
            if (synced_dies.insert(item.first.die_id).second) {
                sync_fn(item.first.die_id);
            }
        }
    }
    // Evicted entries are destroyed here after compute stream synchronization.
}

void OpCache::clear() {
    std::list<ListItem> old_items;
    EvictSyncFn sync_fn;
    {
        std::lock_guard<std::mutex> lk(mu_);
        sync_fn = evict_sync_;
        map_.clear();
        old_items.swap(lru_);
    }
    if (!old_items.empty() && sync_fn) {
        std::unordered_set<int32_t> synced_dies;
        for (const auto& item : old_items) {
            if (synced_dies.insert(item.first.die_id).second) {
                sync_fn(item.first.die_id);
            }
        }
    }
}

size_t OpCache::size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return map_.size();
}

} // namespace h3
