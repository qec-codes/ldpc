// gpu/osd_decoder.hpp
//
// OsdDecoderGpu, the OSD-0 repair on CUDA by itself, with the pivot rule of the
// CPU decoder (SyndromeRowPriority). There is no fallback to the CPU. The
// kernels stay in osd_decoder.cu, so that host code can include this header.

#pragma once
#include "../../core/gpu/repair_decoder.hpp"
namespace ldpc {
template <class T> class OsdDecoderGpu final : public gpu::RepairDecoder<T, false> {
  public:
    using gpu::RepairDecoder<T, false>::RepairDecoder;
};
} // namespace ldpc
