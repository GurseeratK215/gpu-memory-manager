cmake_minimum_required(VERSION 3.18)
project(BlackwellAllocator LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90)  # Turing through Blackwell

# Find CUDA
find_package(CUDAToolkit REQUIRED)

# Include directories
include_directories(
    ${CMAKE_SOURCE_DIR}/include
    ${CUDAToolkit_INCLUDE_DIRS}
)

# Compiler flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -lineinfo")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall -Wextra")

# Core allocator library
add_library(blackwell_allocator STATIC
    src/blackwell_allocator.cu
    src/memory_pool.cu
    src/memory_arena.cu
)

target_link_libraries(blackwell_allocator
    CUDA::cudart
    CUDA::cuda_driver
)

# CUPTI profiling library
add_library(blackwell_profiler STATIC
    src/cupti_profiler.cu
)

target_link_libraries(blackwell_profiler
    CUDA::cudart
    CUDA::cupti
    blackwell_allocator
)

# Benchmark executables
add_executable(benchmark_throughput
    benchmarks/benchmark_throughput.cu
)

target_link_libraries(benchmark_throughput
    blackwell_allocator
    blackwell_profiler
    CUDA::cudart
)

add_executable(benchmark_fragmentation
    benchmarks/benchmark_fragmentation.cu
)

target_link_libraries(benchmark_fragmentation
    blackwell_allocator
    blackwell_profiler
    CUDA::cudart
)

add_executable(benchmark_fp4_fp6
    benchmarks/benchmark_fp4_fp6.cu
)

target_link_libraries(benchmark_fp4_fp6
    blackwell_allocator
    blackwell_profiler
    CUDA::cudart
)

# Test executables
add_executable(test_allocator
    tests/test_allocator.cu
)

target_link_libraries(test_allocator
    blackwell_allocator
    CUDA::cudart
)

# Python bindings (optional - requires pybind11)
find_package(Python3 COMPONENTS Interpreter Development)
if(Python3_FOUND)
    add_subdirectory(python)
endif()

# Installation
install(TARGETS blackwell_allocator blackwell_profiler
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

install(DIRECTORY include/
    DESTINATION include
)

install(TARGETS benchmark_throughput benchmark_fragmentation benchmark_fp4_fp6
    RUNTIME DESTINATION bin
)

# Print configuration
message(STATUS "CUDA Version: ${CUDAToolkit_VERSION}")
message(STATUS "CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")

