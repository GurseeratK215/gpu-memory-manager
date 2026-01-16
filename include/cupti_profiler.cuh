#ifndef CUPTI_PROFILER_CUH
#define CUPTI_PROFILER_CUH

#include <cupti.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace blackwell {

// Profiling event types
enum class ProfileEvent {
    ALLOCATION,
    DEALLOCATION,
    COHERENT_ALLOCATION
};

// Profiling data point
struct ProfileData {
    ProfileEvent event;
    size_t size;
    void* ptr;
    double timestamp_us;
    double duration_us;
};

// CUPTI-based profiler
class CUPTIProfiler {
private:
    CUpti_SubscriberHandle subscriber_;
    ProfileData* events_;
    size_t event_count_;
    size_t event_capacity_;
    bool is_profiling_;
    
    double start_time_us_;
    
    static void CUPTIAPI callback_handler(
        void* userdata,
        CUpti_CallbackDomain domain,
        CUpti_CallbackId cbid,
        const void* cbdata
    );
    
public:
    CUPTIProfiler();
    ~CUPTIProfiler();
    
    void start_profiling();
    void stop_profiling();
    
    void record_event(ProfileEvent event, size_t size, void* ptr, double duration_us);
    
    // Analysis functions
    double get_avg_allocation_time() const;
    double get_avg_deallocation_time() const;
    double get_throughput_ops_per_sec() const;
    size_t get_total_events() const { return event_count_; }
    
    // Export results
    void export_to_csv(const char* filename) const;
    void print_summary() const;
    
    // Singleton
    static CUPTIProfiler& instance();
};

// Helper macros for profiling
#define PROFILE_ALLOCATION(size, ptr, duration) \
    CUPTIProfiler::instance().record_event(ProfileEvent::ALLOCATION, size, ptr, duration)

#define PROFILE_DEALLOCATION(ptr, duration) \
    CUPTIProfiler::instance().record_event(ProfileEvent::DEALLOCATION, 0, ptr, duration)

#define PROFILE_COHERENT_ALLOCATION(size, ptr, duration) \
    CUPTIProfiler::instance().record_event(ProfileEvent::COHERENT_ALLOCATION, size, ptr, duration)

} // namespace blackwell

#endif // CUPTI_PROFILER_CUH

