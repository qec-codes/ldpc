// device_view.cuh
//
// Checks the device, context and stream of device memory that a caller lends to a decoder.
#pragma once
#include "device_view.hpp"
#include "runtime.hpp"
#include <cuda.h>

namespace ldpc::gpu {
// Resolve only when the resident boundary is used. A CUDA-enabled wheel can
// still import on a machine without an installed GPU driver.
struct DeviceBorrowDriver {
    template<class F> static F load(const char* name) {
        void* function{}; cudaDriverEntryPointQueryResult status{};
        // Pin the pre-green-context two-argument cuStreamGetCtx ABI; asking for
        // the latest version would select its incompatible three-argument v2.
        check(cudaGetDriverEntryPointByVersion(name, &function, 12000,
                  cudaEnableDefault, &status), "resolve CUDA device array driver API");
        if (status != cudaDriverEntryPointSuccess || !function)
            throw std::runtime_error(std::string("CUDA device array driver API unavailable: ") + name);
        return reinterpret_cast<F>(function);
    }
    decltype(&cuCtxGetCurrent) current = load<decltype(current)>("cuCtxGetCurrent");
    decltype(&cuStreamGetCtx) stream_context = load<decltype(stream_context)>("cuStreamGetCtx");
    decltype(&cuPointerGetAttribute) attribute = load<decltype(attribute)>("cuPointerGetAttribute");
    decltype(&cuMemGetAddressRange) address_range = load<decltype(address_range)>("cuMemGetAddressRange");
    decltype(&cuGetErrorString) error_string = load<decltype(error_string)>("cuGetErrorString");
};
inline const DeviceBorrowDriver& device_borrow_driver() {
    static const DeviceBorrowDriver api;
    return api;
}
inline void check_driver(CUresult status, const char* what) {
    if (status != CUDA_SUCCESS) {
        const char* reason = nullptr;
        (void)device_borrow_driver().error_string(status, &reason);
        throw std::invalid_argument(std::string(what) + ": " + (reason ? reason : "CUDA driver error"));
    }
}
inline CUcontext device_stream_context(cudaStream_t stream) {
    CUcontext context{};
    check_driver(device_borrow_driver().stream_context(reinterpret_cast<CUstream>(stream), &context),
                 "CUDA device array stream context");
    return context;
}
inline void validate_device_view(DeviceByteView view, int device, CUcontext context) {
    if (view.bytes) {
        if (!view.address || view.bytes > std::numeric_limits<std::uintptr_t>::max() - view.address)
            throw std::invalid_argument("CUDA device array pointer/extent is invalid");
        cudaPointerAttributes attributes{};
        check(cudaPointerGetAttributes(&attributes, reinterpret_cast<const void*>(view.address)),
              "CUDA device array pointer");
        if (attributes.type != cudaMemoryTypeDevice || attributes.device != device)
            throw std::invalid_argument("CUDA device array must use decoder device memory");
        CUcontext allocation{};
        check_driver(device_borrow_driver().attribute(&allocation, CU_POINTER_ATTRIBUTE_CONTEXT,
                                           static_cast<CUdeviceptr>(view.address)),
                     "CUDA device array allocation context");
        if (allocation != context)
            throw std::invalid_argument("CUDA device array must use decoder context");
        CUdeviceptr base{}; std::size_t bytes{};
        check_driver(device_borrow_driver().address_range(&base, &bytes, static_cast<CUdeviceptr>(view.address)),
                     "CUDA device array allocation extent");
        if (view.address < base || view.address - base > bytes ||
            view.bytes > bytes - (view.address - base))
            throw std::invalid_argument("CUDA device array exceeds its allocation");
    }
    if (view.ready_stream) {
        const auto stream = reinterpret_cast<cudaStream_t>(view.ready_stream);
        if (device_stream_context(stream) != context)
            throw std::invalid_argument("CUDA device array stream must use decoder context");
        cudaStreamCaptureStatus capturing{};
        check(cudaStreamIsCapturing(stream, &capturing), "CUDA device array producer capture");
        if (capturing != cudaStreamCaptureStatusNone)
            throw std::invalid_argument("CUDA device array producer stream is being captured");
    }
}
inline void reject_device_overlap(DeviceByteView a, DeviceByteView b) {
    if (a.bytes && b.bytes && ((a.address <= b.address && b.address - a.address < a.bytes)
                           || (b.address < a.address && a.address - b.address < b.bytes)))
        throw std::invalid_argument("CUDA device syndrome and output buffers must not overlap");
}
inline void wait_device_view(DeviceByteView view, Event& event, cudaStream_t stream) {
    if (!view.ready_stream) return;
    event.record(reinterpret_cast<cudaStream_t>(view.ready_stream));
    event.wait(stream);
}
} // namespace ldpc::gpu
