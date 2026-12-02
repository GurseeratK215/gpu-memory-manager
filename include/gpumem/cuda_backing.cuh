#pragma once
#include <cuda_runtime.h>

#include "gpumem/backing.hpp"

namespace gpumem {

// Device memory via cudaMalloc. cudaMalloc failures return nullptr so the allocator can
// empty its cache and retry; the sticky error is cleared with cudaGetLastError.
class CudaBacking final : public Backing {
public:
    void* reserve(std::size_t bytes) override {
        ++reserve_calls;
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        return p;
    }
    void release(void* ptr, std::size_t) override {
        ++release_calls;
        cudaFree(ptr);
    }
};

}  // namespace gpumem
