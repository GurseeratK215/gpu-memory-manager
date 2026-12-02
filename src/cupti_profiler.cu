#include <cstdio>
#include <cstdlib>

#include "gpumem/cupti_profiler.cuh"

#define CUPTI_CHECK(call)                                                          \
    do {                                                                           \
        CUptiResult _r = (call);                                                   \
        if (_r != CUPTI_SUCCESS) {                                                 \
            const char* msg;                                                       \
            cuptiGetResultString(_r, &msg);                                        \
            std::fprintf(stderr, "CUPTI error %s at %s:%d\n", msg, __FILE__, __LINE__); \
            std::abort();                                                          \
        }                                                                          \
    } while (0)

namespace gpumem {

CuptiMemProfiler::CuptiMemProfiler() {
    CUPTI_CHECK(cuptiSubscribe(&subscriber_, reinterpret_cast<CUpti_CallbackFunc>(&CuptiMemProfiler::on_callback), this));
}

CuptiMemProfiler::~CuptiMemProfiler() { cuptiUnsubscribe(subscriber_); }

void CuptiMemProfiler::start() {
    CUPTI_CHECK(cuptiEnableCallback(1, subscriber_, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaMalloc_v3020));
    CUPTI_CHECK(cuptiEnableCallback(1, subscriber_, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaFree_v3020));
}

void CuptiMemProfiler::stop() {
    CUPTI_CHECK(cuptiEnableCallback(0, subscriber_, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaMalloc_v3020));
    CUPTI_CHECK(cuptiEnableCallback(0, subscriber_, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaFree_v3020));
}

void CuptiMemProfiler::reset() {
    std::lock_guard<std::mutex> lock(mu_);
    stats_ = {};
}

MemApiStats CuptiMemProfiler::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    return stats_;
}

void CUPTIAPI CuptiMemProfiler::on_callback(void* self_ptr, CUpti_CallbackDomain, CUpti_CallbackId cbid, const void* data) {
    auto* self = static_cast<CuptiMemProfiler*>(self_ptr);
    auto* info = static_cast<const CUpti_CallbackData*>(data);
    std::lock_guard<std::mutex> lock(self->mu_);
    if (info->callbackSite == CUPTI_API_ENTER) {
        self->enter_ = std::chrono::steady_clock::now();
        return;
    }
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - self->enter_).count();
    if (cbid == CUPTI_RUNTIME_TRACE_CBID_cudaMalloc_v3020) {
        ++self->stats_.malloc_calls;
        self->stats_.malloc_us += us;
    } else if (cbid == CUPTI_RUNTIME_TRACE_CBID_cudaFree_v3020) {
        ++self->stats_.free_calls;
        self->stats_.free_us += us;
    }
}

}  // namespace gpumem
