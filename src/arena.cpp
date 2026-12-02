#include "gpumem/arena.hpp"

#include "gpumem/backing.hpp"

namespace gpumem {

Arena::Arena(void* base, std::size_t size) : base_(static_cast<char*>(base)), size_(size) {
    insert_free(0, size);
}

void Arena::insert_free(std::size_t offset, std::size_t size) {
    free_by_offset_.emplace(offset, size);
    free_by_size_.emplace(size, offset);
}

void Arena::erase_free(std::size_t offset, std::size_t size) {
    free_by_offset_.erase(offset);
    free_by_size_.erase({size, offset});
}

void* Arena::allocate(std::size_t size) {
    size = align_up(size == 0 ? 1 : size);
    // Best fit: smallest free block that is large enough (lowest offset on ties).
    auto it = free_by_size_.lower_bound({size, 0});
    if (it == free_by_size_.end()) return nullptr;
    auto [block_size, offset] = *it;
    erase_free(offset, block_size);
    if (block_size > size) insert_free(offset + size, block_size - size);
    live_.emplace(offset, size);
    used_ += size;
    return base_ + offset;
}

std::size_t Arena::deallocate(void* ptr) {
    if (!owns(ptr)) return 0;
    std::size_t offset = static_cast<std::size_t>(static_cast<char*>(ptr) - base_);
    auto live = live_.find(offset);
    if (live == live_.end()) return 0;  // double free or interior pointer
    std::size_t size = live->second;
    live_.erase(live);
    used_ -= size;

    std::size_t start = offset, len = size;
    auto next = free_by_offset_.lower_bound(offset);
    if (next != free_by_offset_.end() && next->first == offset + size) {
        len += next->second;
        erase_free(next->first, next->second);
    }
    auto after = free_by_offset_.lower_bound(offset);
    if (after != free_by_offset_.begin()) {
        auto prev = std::prev(after);
        if (prev->first + prev->second == offset) {
            start = prev->first;
            len += prev->second;
            erase_free(prev->first, prev->second);
        }
    }
    insert_free(start, len);
    return size;
}

bool Arena::owns(const void* ptr) const {
    auto p = static_cast<const char*>(ptr);
    return p >= base_ && p < base_ + size_;
}

std::size_t Arena::largest_free_block() const {
    return free_by_size_.empty() ? 0 : free_by_size_.rbegin()->first;
}

}  // namespace gpumem
