# GPU Memory Manager

A caching GPU memory allocator for training-style workloads, with a CUPTI profiler that counts the `cudaMalloc` and `cudaFree` calls a workload actually makes.

## Design

- **Size-class pools** for requests up to 1 MiB, in classes of 256 B, 1, 4, 16, 64 and 256 KiB, and 1 MiB. Pools grow in 2 MiB slabs, and alloc and free are O(1).
- **Best-fit arenas** for larger requests. Each arena is at least 64 MiB.
  - Free blocks are indexed by offset and by size, so finding a block and merging it with both neighbours on free are O(log n).
  - Allocations are rounded to 256 bytes, the alignment `cudaMalloc` guarantees.
- **Caching.** Freed memory stays reserved and is reused, so a steady training loop stops calling `cudaMalloc`. If a reservation fails, `empty_cache()` returns idle pools and arenas to the device, then retries.
- **Safety.** Every live pointer is tracked: double frees and foreign pointers are rejected, and the allocator is thread-safe behind a mutex.
- **Backing abstraction.** `CudaBacking` uses `cudaMalloc`/`cudaFree`; `HostBacking` uses aligned host memory. The allocation logic is the same either way, so it is tested without a GPU.
- **CUPTI profiler.** `CuptiMemProfiler` subscribes to runtime API callbacks and counts and times `cudaMalloc` and `cudaFree`.

## Build and test

```bash
cmake -S . -B build && cmake --build build -j
ctest --test-dir build --output-on-failure   # host tests (also clean under ASan, UBSan and TSan)
./build/bench_trace                          # host replay of a synthetic training-like trace
./build/bench_cuda                           # built only when a CUDA toolkit is found
```

## Results so far

The host trace replay (`bench_trace`, 50 steps, 24 layers, 9,624 operations) gives these numbers:

| strategy | backing-store calls | peak reserved |
|---|---|---|
| direct (one reservation per request) | 9,624 | 190.7 MiB |
| caching allocator | 14 | 276.0 MiB (191.2 MiB live at peak) |

This is the expected trade-off: far fewer driver calls in exchange for some cached headroom. These are host measurements on a synthetic trace, not GPU timings.
