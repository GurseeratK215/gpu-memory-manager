#include "blackwell_allocator.cuh"
#include <iostream>
#include <algorithm>
#include <cstring>

namespace blackwell {

// MemoryArena implementation
MemoryArena::MemoryArena(size_t size, int arena_id) 
    : total_size(size), used_size(0), id(arena_id) {
    cudaMalloc(&base_ptr, size);
    blocks.push_back(new MemoryBlock(base_ptr, size, arena_id));
}

MemoryArena::~MemoryArena() {
    for (auto* block : blocks) {
        delete block;
    }
    cudaFree(base_ptr);
}

void* MemoryArena::allocate(size_t size) {
    // First-fit allocation strategy
    for (auto* block : blocks) {
        if (block->is_free && block->size >= size) {
            block->is_free = false;
            
            // Split block if remainder is significant
            if (block->size > size + GDDR7_CACHE_LINE_SIZE) {
                size_t remainder = block->size - size;
                void* new_ptr = static_cast<char*>(block->ptr) + size;
                MemoryBlock* new_block = new MemoryBlock(new_ptr, remainder, id);
                new_block->next = block->next;
                new_block->prev = block;
                if (block->next) block->next->prev = new_block;
                block->next = new_block;
                block->size = size;
                blocks.push_back(new_block);
            }
            
            used_size += block->size;
            return block->ptr;
        }
    }
    return nullptr;
}

void MemoryArena::deallocate(void* ptr) {
    for (auto* block : blocks) {
        if (block->ptr == ptr) {
            block->is_free = true;
            used_size -= block->size;
            coalesce();
            return;
        }
    }
}

void MemoryArena::coalesce() {
    // Merge adjacent free blocks
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (blocks[i]->is_free && blocks[i]->next && blocks[i]->next->is_free) {
            MemoryBlock* current = blocks[i];
            MemoryBlock* next = current->next;
            current->size += next->size;
            current->next = next->next;
            if (next->next) next->next->prev = current;
            
            auto it = std::find(blocks.begin(), blocks.end(), next);
            if (it != blocks.end()) blocks.erase(it);
            delete next;
        }
    }
}

// MemoryPool implementation
MemoryPool::MemoryPool(size_t block_size) : block_size_(block_size) {
    expand();
}

MemoryPool::~MemoryPool() {
    for (void* chunk : allocated_chunks_) {
        cudaFree(chunk);
    }
}

void MemoryPool::expand() {
    const size_t chunk_size = 64 * 1024 * 1024;  // 64MB chunks
    const size_t num_blocks = chunk_size / block_size_;
    
    void* chunk;
    cudaMalloc(&chunk, chunk_size);
    allocated_chunks_.push_back(chunk);
    
    for (size_t i = 0; i < num_blocks; ++i) {
        void* block = static_cast<char*>(chunk) + (i * block_size_);
        free_blocks_.push_back(block);
    }
}

void* MemoryPool::allocate() {
    std::lock_guard<std::mutex> lock(mutex_);
    
    if (free_blocks_.empty()) {
        expand();
    }
    
    void* ptr = free_blocks_.back();
    free_blocks_.pop_back();
    return ptr;
}

void MemoryPool::deallocate(void* ptr) {
    std::lock_guard<std::mutex> lock(mutex_);
    free_blocks_.push_back(ptr);
}

// BlackwellAllocator implementation
BlackwellAllocator::BlackwellAllocator() 
    : total_allocated_(0), total_freed_(0), num_allocations_(0), 
      num_deallocations_(0), peak_memory_usage_(0) {
    
    // Initialize memory pools for common sizes
    for (size_t i = 0; i < NUM_POOL_SIZES; ++i) {
        pools_.push_back(std::make_unique<MemoryPool>(POOL_BLOCK_SIZES[i]));
    }
}

BlackwellAllocator::~BlackwellAllocator() {
    pools_.clear();
    arenas_.clear();
}

void BlackwellAllocator::align_to_cache_line(void** ptr, size_t* size) {
    // Align to GDDR7 cache line for optimal performance
    *size = ((*size + GDDR7_CACHE_LINE_SIZE - 1) / GDDR7_CACHE_LINE_SIZE) * GDDR7_CACHE_LINE_SIZE;
}

size_t BlackwellAllocator::get_pool_index(size_t size) {
    for (size_t i = 0; i < NUM_POOL_SIZES; ++i) {
        if (size <= POOL_BLOCK_SIZES[i]) {
            return i;
        }
    }
    return NUM_POOL_SIZES;  // Too large for pools
}

void* BlackwellAllocator::allocate(size_t size) {
    std::lock_guard<std::mutex> lock(allocator_mutex_);
    
    size_t pool_idx = get_pool_index(size);
    void* ptr = nullptr;
    
    if (pool_idx < NUM_POOL_SIZES) {
        // Use memory pool for small allocations
        ptr = pools_[pool_idx]->allocate();
    } else {
        // Use arena for large allocations
        size_t aligned_size = size;
        align_to_cache_line(&ptr, &aligned_size);

