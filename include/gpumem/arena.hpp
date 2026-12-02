#pragma once
// A contiguous region carved into variable-size blocks.
// Free blocks are kept in an ordered map keyed by offset so freeing coalesces with both
// neighbours in O(log n), and a size-ordered index gives best-fit lookup in O(log n).
#include <cstddef>
#include <map>
#include <set>
#include <utility>

namespace gpumem {

class Arena {
public:
    Arena(void* base, std::size_t size);

    // Returns nullptr if no free block is large enough. `size` is rounded up to kAlignment.
    void* allocate(std::size_t size);
    // Returns the size that was freed, or 0 if `ptr` is not a live block of this arena.
    std::size_t deallocate(void* ptr);

    bool owns(const void* ptr) const;
    void* base() const { return base_; }
    std::size_t size() const { return size_; }
    std::size_t used() const { return used_; }
    std::size_t free_bytes() const { return size_ - used_; }
    std::size_t largest_free_block() const;
    std::size_t free_block_count() const { return free_by_offset_.size(); }
    bool empty() const { return used_ == 0; }

private:
    void insert_free(std::size_t offset, std::size_t size);
    void erase_free(std::size_t offset, std::size_t size);

    char* base_;
    std::size_t size_;
    std::size_t used_ = 0;
    std::map<std::size_t, std::size_t> free_by_offset_;          // offset -> size
    std::set<std::pair<std::size_t, std::size_t>> free_by_size_;  // (size, offset)
    std::map<std::size_t, std::size_t> live_;                    // offset -> size
};

}  // namespace gpumem
