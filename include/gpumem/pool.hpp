#pragma once
// Fixed-size block pool for one size class. Grows in slabs taken from the backing store.
#include <cstddef>
#include <vector>

#include "gpumem/backing.hpp"

namespace gpumem {

class SizeClassPool {
public:
    SizeClassPool(Backing& backing, std::size_t block_size, std::size_t slab_bytes);
    ~SizeClassPool();
    SizeClassPool(const SizeClassPool&) = delete;
    SizeClassPool& operator=(const SizeClassPool&) = delete;

    void* allocate();  // nullptr when the backing store is exhausted
    void deallocate(void* ptr);

    std::size_t block_size() const { return block_size_; }
    std::size_t reserved_bytes() const { return slabs_.size() * slab_bytes_; }
    std::size_t live_blocks() const { return live_; }
    // Returns all slabs to the backing store if no block is live.
    bool release_if_idle();

private:
    bool grow();

    Backing& backing_;
    std::size_t block_size_;
    std::size_t slab_bytes_;
    std::vector<void*> slabs_;
    std::vector<void*> free_;
    std::size_t live_ = 0;
};

}  // namespace gpumem
