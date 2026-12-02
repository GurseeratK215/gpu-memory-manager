// Replays a synthetic training-like trace two ways on the host:
//   direct  - every request goes to the backing store (like raw cudaMalloc/cudaFree)
//   caching - requests go through CachingAllocator
// Reports backing-store calls, peak memory, and host-side time per operation.
// Host timings say nothing about GPU performance; use bench_cuda on real hardware for that.
#include <chrono>
#include <cstdio>
#include <unordered_map>

#include "gpumem/allocator.hpp"
#include "gpumem/trace.hpp"

using namespace gpumem;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    int steps = argc > 1 ? std::atoi(argv[1]) : 50;
    auto trace = training_like_trace(steps);

    {
        HostBacking backing;
        std::unordered_map<std::uint32_t, std::pair<void*, std::size_t>> live;
        std::size_t peak = 0;
        auto t0 = Clock::now();
        for (auto& op : trace) {
            if (op.alloc) {
                live[op.id] = {backing.reserve(op.bytes), op.bytes};
                peak = std::max(peak, backing.in_use());
            } else {
                auto [p, b] = live[op.id];
                backing.release(p, b);
                live.erase(op.id);
            }
        }
        double ns = std::chrono::duration<double, std::nano>(Clock::now() - t0).count() / trace.size();
        std::printf("direct : ops=%zu backing_calls=%llu peak_reserved=%.1f MiB host_ns/op=%.0f\n", trace.size(),
                    (unsigned long long)(backing.reserve_calls + backing.release_calls), peak / 1048576.0, ns);
    }
    {
        HostBacking backing;
        CachingAllocator alloc(backing);
        std::unordered_map<std::uint32_t, void*> live;
        auto t0 = Clock::now();
        for (auto& op : trace) {
            if (op.alloc) live[op.id] = alloc.allocate(op.bytes);
            else {
                alloc.deallocate(live[op.id]);
                live.erase(op.id);
            }
        }
        double ns = std::chrono::duration<double, std::nano>(Clock::now() - t0).count() / trace.size();
        auto s = alloc.stats();
        std::printf("caching: ops=%zu backing_calls=%llu peak_reserved=%.1f MiB peak_allocated=%.1f MiB host_ns/op=%.0f\n",
                    trace.size(), (unsigned long long)(backing.reserve_calls + backing.release_calls),
                    s.peak_reserved / 1048576.0, s.peak_allocated / 1048576.0, ns);
    }
    return 0;
}
