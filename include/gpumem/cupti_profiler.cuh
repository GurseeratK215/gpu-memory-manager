#pragma once
// Counts and times CUDA runtime memory API calls (cudaMalloc/cudaFree) through CUPTI callbacks,
// so benchmarks can show how many driver-level allocations a workload actually triggers.
#include <cupti.h>

#include <chrono>
#include <cstdint>
#include <mutex>

namespace gpumem {

struct MemApiStats {
    std::uint64_t malloc_calls = 0;
    std::uint64_t free_calls = 0;
    double malloc_us = 0;  // total host time inside cudaMalloc
    double free_us = 0;
};

class CuptiMemProfiler {
public:
    CuptiMemProfiler();
    ~CuptiMemProfiler();
    CuptiMemProfiler(const CuptiMemProfiler&) = delete;
    CuptiMemProfiler& operator=(const CuptiMemProfiler&) = delete;

    void start();
    void stop();
    void reset();
    MemApiStats stats() const;

private:
    static void CUPTIAPI on_callback(void* self, CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const void* data);

    CUpti_SubscriberHandle subscriber_{};
    mutable std::mutex mu_;
    MemApiStats stats_;
    std::chrono::steady_clock::time_point enter_;
};

}  // namespace gpumem
