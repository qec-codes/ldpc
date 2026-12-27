// gpu/lsd_decoder.hpp
//
// LsdDecoderGpu, the LSD-0 repair on CUDA by itself. Each cluster keeps a basis
// of columns in the coordinates of the whole matrix. The kernels stay in
// lsd_decoder.cu, so that host code can include this header.

#pragma once
#include "../../core/gpu/repair_decoder.hpp"
namespace ldpc {
template <class T> class LsdDecoderGpu final : public gpu::RepairDecoder<T, true> {
  public:
    using gpu::RepairDecoder<T, true>::RepairDecoder;
};
} // namespace ldpc
