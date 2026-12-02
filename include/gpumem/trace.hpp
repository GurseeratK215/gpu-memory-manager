#pragma once
// Synthetic, deterministic allocation traces shaped like a training loop:
// long-lived weights, per-step activations freed in reverse order, and short-lived temporaries.
// These are illustrative workloads, not recordings of any real model.
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace gpumem {

struct TraceOp {
    bool alloc;
    std::uint32_t id;
    std::size_t bytes;  // only for alloc
};

inline std::vector<TraceOp> training_like_trace(int steps = 50, int layers = 24, std::uint32_t seed = 7) {
    std::mt19937 rng(seed);
    std::vector<TraceOp> ops;
    std::uint32_t next = 0;
    auto alloc = [&](std::size_t b) {
        ops.push_back({true, next, b});
        return next++;
    };
    auto free_ = [&](std::uint32_t id) { ops.push_back({false, id, 0}); };

    std::uniform_int_distribution<int> wjit(-16, 16);
    for (int l = 0; l < layers; ++l) alloc(static_cast<std::size_t>((4 << 20) + wjit(rng) * 4096));  // weights

    std::uniform_int_distribution<std::size_t> act(512 << 10, 6 << 20);
    std::uniform_int_distribution<std::size_t> tmp(64, 200 << 10);
    for (int s = 0; s < steps; ++s) {
        std::vector<std::uint32_t> acts;
        for (int l = 0; l < layers; ++l) {
            acts.push_back(alloc(act(rng)));                      // forward activation
            std::uint32_t t1 = alloc(tmp(rng)), t2 = alloc(tmp(rng));
            free_(t2);
            free_(t1);
        }
        for (int l = layers; l-- > 0;) {                          // backward frees in reverse
            std::uint32_t g = alloc(act(rng) / 2);
            free_(acts[l]);
            free_(g);
        }
    }
    return ops;
}

}  // namespace gpumem
