// Host-only tests: the allocation logic is identical for the CUDA backing.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <unordered_map>
#include <vector>

#include "gpumem/allocator.hpp"
#include "gpumem/arena.hpp"
#include "gpumem/trace.hpp"

using namespace gpumem;

static int failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

static void arena_coalesces_both_neighbours() {
    std::vector<char> buf(4096 + kAlignment);
    Arena a(buf.data(), 4096);
    void* x = a.allocate(1000);  // rounds to 1024
    void* y = a.allocate(1024);
    void* z = a.allocate(1024);
    CHECK(x && y && z);
    CHECK(reinterpret_cast<std::uintptr_t>(y) - reinterpret_cast<std::uintptr_t>(x) == 1024);
    CHECK(a.used() == 3072);
    a.deallocate(x);
    a.deallocate(z);
    CHECK(a.free_block_count() == 2);  // [x] and [z + tail]
    a.deallocate(y);
    CHECK(a.free_block_count() == 1);
    CHECK(a.largest_free_block() == 4096);
    CHECK(a.deallocate(y) == 0);  // double free is rejected
}

static void arena_best_fit_and_exhaustion() {
    std::vector<char> buf(8192);
    Arena a(buf.data(), 8192);
    void* p[8];
    for (auto& q : p) q = a.allocate(1024);
    CHECK(a.allocate(1) == nullptr);
    a.deallocate(p[1]);                     // 1 KiB hole
    a.deallocate(p[4]);
    a.deallocate(p[5]);                     // 2 KiB hole
    void* small = a.allocate(1024);
    CHECK(small == p[1]);                   // best fit picks the 1 KiB hole
    void* big = a.allocate(2048);
    CHECK(big == p[4]);
}

static void allocator_routes_and_reuses() {
    HostBacking backing;
    CachingAllocator alloc(backing);
    void* s = alloc.allocate(100);          // pool (256 B class)
    void* l = alloc.allocate(3 << 20);      // arena
    CHECK(s && l);
    CHECK(reinterpret_cast<std::uintptr_t>(s) % kAlignment == 0);
    CHECK(reinterpret_cast<std::uintptr_t>(l) % kAlignment == 0);
    std::memset(l, 0xAB, 3 << 20);          // memory is really usable
    auto calls = backing.reserve_calls;
    CHECK(alloc.deallocate(l));
    void* l2 = alloc.allocate(3 << 20);
    CHECK(l2 == l);                         // reused, no new reservation
    CHECK(backing.reserve_calls == calls);
    CHECK(!alloc.deallocate(reinterpret_cast<void*>(0x1234)));
    CHECK(alloc.deallocate(s));
    CHECK(!alloc.deallocate(s));            // double free
    CHECK(alloc.deallocate(l2));
    auto st = alloc.stats();
    CHECK(st.allocated_bytes == 0 && st.requested_bytes == 0);
    CHECK(alloc.empty_cache() > 0);
    CHECK(alloc.stats().reserved_bytes == 0);
}

static void allocator_recovers_from_oom_by_emptying_cache() {
    HostBacking backing(96 << 20);  // a "device" with 96 MiB
    AllocatorConfig cfg;
    cfg.arena_bytes = 64 << 20;
    CachingAllocator alloc(backing, cfg);
    void* a = alloc.allocate(60 << 20);
    CHECK(a);
    alloc.deallocate(a);                     // arena stays cached
    void* b = alloc.allocate(80 << 20);      // needs the cache released first
    CHECK(b != nullptr);
    void* c = alloc.allocate(80 << 20);      // genuinely does not fit
    CHECK(c == nullptr);
    CHECK(alloc.stats().failed == 1);
    alloc.deallocate(b);
}

static void trace_replay_matches_bookkeeping() {
    HostBacking backing;
    CachingAllocator alloc(backing);
    std::unordered_map<std::uint32_t, std::pair<void*, std::size_t>> live;
    std::size_t live_bytes = 0;
    for (const auto& op : training_like_trace(10, 12)) {
        if (op.alloc) {
            void* p = alloc.allocate(op.bytes);
            CHECK(p != nullptr);
            std::memset(p, static_cast<int>(op.id & 0xff), op.bytes < 64 ? op.bytes : 64);
            live[op.id] = {p, op.bytes};
            live_bytes += op.bytes;
        } else {
            auto [p, b] = live.at(op.id);
            CHECK((static_cast<unsigned char*>(p)[0]) == (op.id & 0xff));  // no overlap clobbered it
            CHECK(alloc.deallocate(p));
            live.erase(op.id);
            live_bytes -= b;
        }
        CHECK(alloc.stats().requested_bytes == live_bytes);
    }
    // Steady state: far fewer backing reservations than allocations.
    CHECK(backing.reserve_calls * 20 < alloc.stats().allocations);
}

static void concurrent_use_is_safe() {
    HostBacking backing;
    CachingAllocator alloc(backing);
    auto worker = [&](unsigned seed) {
        std::mt19937 rng(seed);
        std::uniform_int_distribution<std::size_t> size(1, 2 << 20);
        std::vector<void*> mine;
        for (int i = 0; i < 2000; ++i) {
            if (mine.size() < 16 && (rng() & 1)) {
                if (void* p = alloc.allocate(size(rng))) mine.push_back(p);
            } else if (!mine.empty()) {
                alloc.deallocate(mine.back());
                mine.pop_back();
            }
        }
        for (void* p : mine) alloc.deallocate(p);
    };
    std::vector<std::thread> ts;
    for (unsigned i = 0; i < 4; ++i) ts.emplace_back(worker, i + 1);
    for (auto& t : ts) t.join();
    auto st = alloc.stats();
    CHECK(st.allocations == st.deallocations);
    CHECK(st.allocated_bytes == 0);
}

int main() {
    arena_coalesces_both_neighbours();
    arena_best_fit_and_exhaustion();
    allocator_routes_and_reuses();
    allocator_recovers_from_oom_by_emptying_cache();
    trace_replay_matches_bookkeeping();
    concurrent_use_is_safe();
    if (failures) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::puts("all allocator tests passed");
    return 0;
}
