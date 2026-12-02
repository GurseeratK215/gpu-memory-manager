#pragma once
// Caching allocator: small requests go to size-class pools, large ones to best-fit arenas.
// Memory is reserved from the backing store in large chunks and reused, so steady-state
// training loops make few or no cudaMalloc/cudaFree calls.
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "gpumem/arena.hpp"
#include "gpumem/backing.hpp"
#include "gpumem/pool.hpp"

namespace gpumem {

struct AllocatorConfig {
    // Requests up to the largest size class are served by pools.
    std::vector<std::size_t> size_classes{256, 1 << 10, 4 << 10, 16 << 10, 64 << 10, 256 << 10, 1 << 20};
    std::size_t slab_bytes = 2 << 20;    // pool growth unit
    std::size_t arena_bytes = 64 << 20;  // minimum arena reservation
};

struct AllocatorStats {
    std::uint64_t allocations = 0;
    std::uint64_t deallocations = 0;
    std::uint64_t failed = 0;
    std::size_t requested_bytes = 0;   // currently live, as requested
    std::size_t allocated_bytes = 0;   // currently live, after rounding
    std::size_t reserved_bytes = 0;    // held from the backing store
    std::size_t peak_allocated = 0;
    std::size_t peak_reserved = 0;
    // 1 - largest free arena block / total free arena bytes. 0 means free space is contiguous.
    double arena_fragmentation = 0.0;
};

class CachingAllocator {
public:
    explicit CachingAllocator(Backing& backing, AllocatorConfig config = {});
    ~CachingAllocator();
    CachingAllocator(const CachingAllocator&) = delete;
    CachingAllocator& operator=(const CachingAllocator&) = delete;

    void* allocate(std::size_t bytes);
    // Returns false for pointers this allocator does not own (including double frees).
    bool deallocate(void* ptr);
    // Returns idle pools and arenas to the backing store. Called automatically on OOM.
    std::size_t empty_cache();

    AllocatorStats stats() const;

private:
    enum class Source : std::uint8_t { Pool, Arena };
    struct Record {
        Source source;
        std::uint32_t index;
        std::size_t requested;
        std::size_t allocated;
    };

    void* allocate_locked(std::size_t bytes, Record& rec);
    std::size_t empty_cache_locked();
    int size_class(std::size_t bytes) const;
    std::size_t reserved_locked() const;

    Backing& backing_;
    AllocatorConfig config_;
    mutable std::mutex mu_;
    std::vector<std::unique_ptr<SizeClassPool>> pools_;
    std::vector<std::unique_ptr<Arena>> arenas_;
    std::unordered_map<void*, Record> live_;
    AllocatorStats stats_;
};

}  // namespace gpumem
