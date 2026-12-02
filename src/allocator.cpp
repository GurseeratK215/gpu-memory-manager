#include "gpumem/allocator.hpp"

#include <algorithm>

namespace gpumem {

CachingAllocator::CachingAllocator(Backing& backing, AllocatorConfig config)
    : backing_(backing), config_(std::move(config)) {
    std::sort(config_.size_classes.begin(), config_.size_classes.end());
    for (std::size_t sc : config_.size_classes)
        pools_.push_back(std::make_unique<SizeClassPool>(backing_, sc, config_.slab_bytes));
}

CachingAllocator::~CachingAllocator() {
    pools_.clear();  // pools release their own slabs
    for (auto& a : arenas_) backing_.release(a->base(), a->size());
}

int CachingAllocator::size_class(std::size_t bytes) const {
    auto it = std::lower_bound(config_.size_classes.begin(), config_.size_classes.end(), bytes);
    return it == config_.size_classes.end() ? -1 : static_cast<int>(it - config_.size_classes.begin());
}

void* CachingAllocator::allocate_locked(std::size_t bytes, Record& rec) {
    int sc = size_class(bytes);
    if (sc >= 0) {
        void* p = pools_[sc]->allocate();
        if (p) rec = {Source::Pool, static_cast<std::uint32_t>(sc), bytes, pools_[sc]->block_size()};
        return p;
    }
    std::size_t need = align_up(bytes);
    for (std::uint32_t i = 0; i < arenas_.size(); ++i) {
        if (arenas_[i]->largest_free_block() < need) continue;
        if (void* p = arenas_[i]->allocate(need)) {
            rec = {Source::Arena, i, bytes, need};
            return p;
        }
    }
    std::size_t arena_size = std::max(config_.arena_bytes, need);
    void* base = backing_.reserve(arena_size);
    if (!base) return nullptr;
    arenas_.push_back(std::make_unique<Arena>(base, arena_size));
    void* p = arenas_.back()->allocate(need);
    rec = {Source::Arena, static_cast<std::uint32_t>(arenas_.size() - 1), bytes, need};
    return p;
}

void* CachingAllocator::allocate(std::size_t bytes) {
    std::lock_guard<std::mutex> lock(mu_);
    Record rec{};
    void* p = allocate_locked(bytes, rec);
    if (!p && empty_cache_locked() > 0) p = allocate_locked(bytes, rec);  // retry after freeing cache
    if (!p) {
        ++stats_.failed;
        return nullptr;
    }
    live_.emplace(p, rec);
    ++stats_.allocations;
    stats_.requested_bytes += rec.requested;
    stats_.allocated_bytes += rec.allocated;
    stats_.peak_allocated = std::max(stats_.peak_allocated, stats_.allocated_bytes);
    stats_.peak_reserved = std::max(stats_.peak_reserved, reserved_locked());
    return p;
}

bool CachingAllocator::deallocate(void* ptr) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = live_.find(ptr);
    if (it == live_.end()) return false;
    const Record rec = it->second;
    live_.erase(it);
    if (rec.source == Source::Pool) pools_[rec.index]->deallocate(ptr);
    else arenas_[rec.index]->deallocate(ptr);
    ++stats_.deallocations;
    stats_.requested_bytes -= rec.requested;
    stats_.allocated_bytes -= rec.allocated;
    return true;
}

std::size_t CachingAllocator::empty_cache_locked() {
    std::size_t freed = 0;
    for (auto& p : pools_) {
        std::size_t r = p->reserved_bytes();
        if (p->release_if_idle()) freed += r;
    }
    // Only release trailing empty arenas so the indices stored in live records stay valid.
    while (!arenas_.empty() && arenas_.back()->empty()) {
        freed += arenas_.back()->size();
        backing_.release(arenas_.back()->base(), arenas_.back()->size());
        arenas_.pop_back();
    }
    return freed;
}

std::size_t CachingAllocator::empty_cache() {
    std::lock_guard<std::mutex> lock(mu_);
    return empty_cache_locked();
}

std::size_t CachingAllocator::reserved_locked() const {
    std::size_t r = 0;
    for (auto& p : pools_) r += p->reserved_bytes();
    for (auto& a : arenas_) r += a->size();
    return r;
}

AllocatorStats CachingAllocator::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    AllocatorStats s = stats_;
    std::size_t reserved = 0, free_total = 0, largest = 0;
    for (auto& p : pools_) reserved += p->reserved_bytes();
    for (auto& a : arenas_) {
        reserved += a->size();
        free_total += a->free_bytes();
        largest = std::max(largest, a->largest_free_block());
    }
    s.reserved_bytes = reserved;
    s.arena_fragmentation = free_total ? 1.0 - static_cast<double>(largest) / free_total : 0.0;
    return s;
}

}  // namespace gpumem
