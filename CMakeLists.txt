cmake_minimum_required(VERSION 3.18)
project(gpu_memory_manager LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Core allocator: plain C++ so it builds and tests without a GPU.
add_library(gpumem STATIC src/arena.cpp src/pool.cpp src/allocator.cpp)
target_include_directories(gpumem PUBLIC include)
target_compile_options(gpumem PRIVATE -Wall -Wextra)
find_package(Threads REQUIRED)
target_link_libraries(gpumem PUBLIC Threads::Threads)

enable_testing()
add_executable(test_allocator tests/test_allocator.cpp)
target_link_libraries(test_allocator gpumem)
add_test(NAME allocator COMMAND test_allocator)

add_executable(bench_trace bench/bench_trace.cpp)
target_link_libraries(bench_trace gpumem)

# CUDA backend, CUPTI profiler and GPU benchmark, when a CUDA toolkit is available.
include(CheckLanguage)
check_language(CUDA)
option(GPUMEM_ENABLE_CUDA "Build the CUDA backend and GPU benchmark" ON)
if(GPUMEM_ENABLE_CUDA AND CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)  # build for the GPU in this machine
  endif()
  find_package(CUDAToolkit REQUIRED)

  add_library(gpumem_cupti STATIC src/cupti_profiler.cu)
  target_include_directories(gpumem_cupti PUBLIC include)
  target_link_libraries(gpumem_cupti PUBLIC CUDA::cudart CUDA::cupti)

  add_executable(bench_cuda bench/bench_cuda.cu)
  target_compile_options(bench_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  target_link_libraries(bench_cuda gpumem gpumem_cupti CUDA::cudart)
  message(STATUS "CUDA ${CUDAToolkit_VERSION}, architectures: ${CMAKE_CUDA_ARCHITECTURES}")
else()
  message(STATUS "CUDA not found: building the host allocator, tests and trace benchmark only")
endif()
