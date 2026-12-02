#pragma once
// Backing memory source for the allocator. The CUDA build uses cudaMalloc/cudaFree;
// the host build uses aligned heap memory so the allocation logic can be tested without a GPU.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>

namespace gpumem {

// cudaMalloc returns at least 256-byte-aligned pointers; we keep the same guarantee everywhere.
inline constexpr std::size_t kAlignment = 256;

inline constexpr std::size_t align_up(std::size_t n, std::size_t a = kAlignment) {
    return (n + a - 1) / a * a;
}

class Backing {
public:
    virtual ~Backing() = default;
    // Returns nullptr when the device (or host) is out of memory.
    virtual void* reserve(std::size_t bytes) = 0;
    virtual void release(void* ptr, std::size_t bytes) = 0;

    std::uint64_t reserve_calls = 0;
    std::uint64_t release_calls = 0;
};

class HostBacking final : public Backing {
public:
    // Optional cap to simulate a fixed-size device.
    explicit HostBacking(std::size_t capacity = SIZE_MAX) : capacity_(capacity) {}

    void* reserve(std::size_t bytes) override {
        ++reserve_calls;
        if (bytes > capacity_ - in_use_) return nullptr;
        void* p = std::aligned_alloc(kAlignment, align_up(bytes));
        if (p) in_use_ += bytes;
        return p;
    }
    void release(void* ptr, std::size_t bytes) override {
        ++release_calls;
        in_use_ -= bytes;
        std::free(ptr);
    }
    std::size_t in_use() const { return in_use_; }

private:
    std::size_t capacity_;
    std::size_t in_use_ = 0;
};

}  // namespace gpumem
