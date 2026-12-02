#include "gpumem/pool.hpp"

#include <algorithm>

namespace gpumem {

SizeClassPool::SizeClassPool(Backing& backing, std::size_t block_size, std::size_t slab_bytes)
    : backing_(backing),
      block_size_(align_up(block_size)),
      // A slab always holds at least one block, even for block sizes above the default slab size.
      slab_bytes_(std::max(align_up(slab_bytes), align_up(block_size))) {}

SizeClassPool::~SizeClassPool() {
    for (void* s : slabs_) backing_.release(s, slab_bytes_);
}

bool SizeClassPool::grow() {
    void* slab = backing_.reserve(slab_bytes_);
    if (!slab) return false;
    slabs_.push_back(slab);
    std::size_t n = slab_bytes_ / block_size_;
    // Push in reverse so blocks are handed out in address order.
    for (std::size_t i = n; i-- > 0;) free_.push_back(static_cast<char*>(slab) + i * block_size_);
    return true;
}

void* SizeClassPool::allocate() {
    if (free_.empty() && !grow()) return nullptr;
    void* p = free_.back();
    free_.pop_back();
    ++live_;
    return p;
}

void SizeClassPool::deallocate(void* ptr) {
    free_.push_back(ptr);
    --live_;
}

bool SizeClassPool::release_if_idle() {
    if (live_ != 0 || slabs_.empty()) return false;
    for (void* s : slabs_) backing_.release(s, slab_bytes_);
    slabs_.clear();
    free_.clear();
    return true;
}

}  // namespace gpumem
