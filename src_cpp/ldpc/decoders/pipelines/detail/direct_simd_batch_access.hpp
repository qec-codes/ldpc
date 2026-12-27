// detail/direct_simd_batch_access.hpp
//
// DirectSimdBatchAccess gives the bindings the parts of the one-shot-a-lane
// decoders that are not public: batch entries that return each shot's
// convergence or satisfaction byte, and the counters of the last batch.
//
// The entries check the rows themselves unless the caller lends them as checked
// through FlatBatchAccess (core/detail/flat_rows.hpp), as the bindings do.

#ifndef LDPC_DECODERS_PIPELINES_DETAIL_DIRECT_SIMD_BATCH_ACCESS_HPP
#define LDPC_DECODERS_PIPELINES_DETAIL_DIRECT_SIMD_BATCH_ACCESS_HPP

#include "../../bp/cpu/simd/bp_simd_decoder.hpp"
#include "../bp_simd_lsd_decoder.hpp"
#include "../bp_simd_osd_decoder.hpp"

namespace ldpc {
namespace detail {

struct DirectSimdBatchAccess {
private:
    template <typename T>
    static const BpSimdDecoder<T>& bp_stage(
        const BpSimdDecoder<T>& decoder) noexcept {
        return decoder;
    }

    // BpSimdLsdDecoder<T> and BpSimdOsdDecoder<T>, through their one surface.
    template <typename T, typename Policy>
    static const BpSimdDecoder<T>& bp_stage(
        const BpSimdRepairSurface<T, Policy>& decoder) noexcept {
        return decoder.bp();
    }

public:
    template <typename Decoder>
    static std::size_t last_batch_nontrivial_shots(
        const Decoder& decoder) noexcept {
        return bp_stage(decoder).last_batch_nontrivial_shots_;
    }

    template <typename Decoder>
    static std::size_t last_batch_native_vector_bytes(
        const Decoder& decoder) noexcept {
        return bp_stage(decoder).last_batch_native_vector_bytes_;
    }

    template <typename Decoder>
    static const char* last_batch_native_backend(
        const Decoder& decoder) noexcept {
        const auto& bp = bp_stage(decoder);
        if (bp.last_batch_nontrivial_shots_ == 0) {
            return "no-work";
        }
        if (bp.last_batch_native_vector_bytes_ >= std::size_t{64}) {
            return "avx512";
        }
        if (bp.last_batch_native_vector_bytes_ >= std::size_t{32}) {
            return "avx2";
        }
        if (bp.last_batch_native_vector_bytes_ >= std::size_t{16}) {
            return "neon";
        }
        return "scalar";
    }

    // A batch of rows that hold a byte or, `packed`, a bit a check, `stride` bytes apart. `converged` (optional): each
    // shot's BP convergence byte.
    template <typename T>
    static void decode(BpSimdDecoder<T>& decoder,
                       const uint8_t* syndromes,
                       std::size_t stride,
                       bool packed,
                       std::size_t shots,
                       uint8_t* out,
                       int* iters,
                       int num_threads,
                       bool logical,
                       uint8_t* converged) {
        const int width = logical ? decoder.logical_observable_count() : decoder.get_bit_count();
        decoder.run_batch(syndromes, stride, packed, shots, out, static_cast<std::size_t>(width), iters, nullptr, false,
                          num_threads, logical, nullptr, converged);
    }

    // The same of a repair lane, through the per-shot satisfaction seam: a shot the repair cannot satisfy is a row with
    // `satisfied` 0. The public C++ batches keep the throwing default.
    template <typename T, typename Policy>
    static void decode(BpSimdRepairSurface<T, Policy>& decoder,
                       const uint8_t* syndromes,
                       std::size_t stride,
                       bool packed,
                       std::size_t shots,
                       uint8_t* out,
                       int* iters,
                       int num_threads,
                       bool logical,
                       uint8_t* satisfied,
                       std::uint64_t* repair_invocations = nullptr) {
        decoder.run_batch_any(syndromes, stride, packed, shots, out, decoder.output_columns(logical), iters, num_threads,
                              logical, BatchSatisfaction{satisfied, true}, repair_invocations);
    }
};

}  // namespace detail
}  // namespace ldpc

#endif  // LDPC_DECODERS_PIPELINES_DETAIL_DIRECT_SIMD_BATCH_ACCESS_HPP
