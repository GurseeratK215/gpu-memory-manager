// GPU benchmark: replays the training-like trace with raw cudaMalloc/cudaFree, then with
// CachingAllocator over CudaBacking. Each allocation is touched with a small kernel so the
// memory is really used. CUPTI counts the cudaMalloc/cudaFree calls each strategy makes.
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <unordered_map>

#include "gpumem/allocator.hpp"
#include "gpumem/cuda_backing.cuh"
#include "gpumem/cupti_profiler.cuh"
#include "gpumem/trace.hpp"

using namespace gpumem;

__global__ void touch(unsigned char* p, std::size_t n) {
    std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    if (i < n) p[i] = static_cast<unsigned char>(i);
}

template <class Alloc, class Free>
static double replay(const std::vector<TraceOp>& trace, Alloc alloc, Free release) {
    std::unordered_map<std::uint32_t, void*> live;
    cudaDeviceSynchronize();
    auto t0 = std::chrono::steady_clock::now();
    for (auto& op : trace) {
        if (op.alloc) {
            void* p = alloc(op.bytes);
            if (!p) {
                std::fprintf(stderr, "allocation of %zu bytes failed\n", op.bytes);
                std::exit(1);
            }
            std::size_t n = op.bytes < 4096 ? op.bytes : 4096;
            touch<<<(unsigned)((n + 255) / 256), 256>>>(static_cast<unsigned char*>(p), n);
            live[op.id] = p;
        } else {
            release(live[op.id]);
            live.erase(op.id);
        }
    }
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char** argv) {
    int steps = argc > 1 ? std::atoi(argv[1]) : 50;
    auto trace = training_like_trace(steps);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("device: %s (sm_%d%d), %zu ops\n", prop.name, prop.major, prop.minor, trace.size());
    cudaFree(nullptr);  // create the context before timing

    CuptiMemProfiler prof;
    prof.start();
    double direct_ms = replay(
        trace,
        [](std::size_t b) {
            void* p = nullptr;
            return cudaMalloc(&p, b) == cudaSuccess ? p : nullptr;
        },
        [](void* p) { cudaFree(p); });
    auto direct = prof.stats();

    prof.reset();
    CudaBacking backing;
    double caching_ms;
    AllocatorStats st;
    {
        CachingAllocator alloc(backing);
        caching_ms = replay(trace, [&](std::size_t b) { return alloc.allocate(b); }, [&](void* p) { alloc.deallocate(p); });
        st = alloc.stats();
    }
    auto caching = prof.stats();
    prof.stop();

    std::printf("direct : %.1f ms total, cudaMalloc=%llu cudaFree=%llu\n", direct_ms,
                (unsigned long long)direct.malloc_calls, (unsigned long long)direct.free_calls);
    std::printf("caching: %.1f ms total, cudaMalloc=%llu cudaFree=%llu, peak reserved %.1f MiB\n", caching_ms,
                (unsigned long long)caching.malloc_calls, (unsigned long long)caching.free_calls, st.peak_reserved / 1048576.0);
    return 0;
}
