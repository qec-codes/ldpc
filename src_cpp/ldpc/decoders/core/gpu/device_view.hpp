// device_view.hpp
//
// A borrowed span of device bytes, without CUDA headers. Neither the view nor a
// graph owns the data.
//
// The binding checks the shape, the type and the strides of an array. A native
// caller passes the exact contiguous extent.
#pragma once
#include <cstddef>
#include <cstdint>

namespace ldpc::gpu {
struct DeviceByteView {
    std::uintptr_t address = 0;
    std::size_t bytes = 0;
    // CUDA Array Interface v3: zero here represents Python None (already ready),
    // one/two mean legacy/per-thread default; other values are stream handles.
    std::uintptr_t ready_stream = 0;
};
} // namespace ldpc::gpu
