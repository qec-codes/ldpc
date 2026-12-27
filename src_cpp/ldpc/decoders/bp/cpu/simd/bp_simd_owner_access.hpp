// bp_simd_owner_access.hpp
//
// Private access to a BpSimdDecoder<T> for an ensemble that uses it as its one
// integer member (serial_ensemble_integer_lane.hpp). Not public API:
//
// - install_update_order gives the engine the member's order of checks or bits,
//   over the canonical matrix. Never install the identity: an empty order means
//   the canonical one and keeps the kernels for one shot available.
// - posterior_codes reads the raw posterior of the last single shot without
//   allocating.
// - run_batch decodes rows that the ensemble has already checked, and two
//   read-backs tell the widest vector used and the shots that reached BP.
// - decode_with_plane decodes one shot and returns its round-minimum plane.
//
// Nothing here may change what the decoder computes for a given order.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_BP_SIMD_OWNER_ACCESS_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_BP_SIMD_OWNER_ACCESS_HPP

#include "bp_simd_decoder.hpp"
#include "../../shared/bp_serial_order.hpp"

#include <vector>

namespace ldpc {
namespace detail {

struct BpSimdOwnerAccess {
    template <typename T>
    static void install_update_order(BpSimdDecoder<T>& bp,
                                    const std::vector<int>& order) {
        const bp_detail::BpPlan& plan = bp.executor_.plan();
        if (plan.uses_flooding_recurrence()) {
            LDPC_THROW("an update order needs a serial schedule");
        }
        const int extent =
            plan.is_vertical() ? plan.bit_count() : plan.check_count();
        bp::validate_serial_order(
            order, extent, plan.is_vertical() ? "bit_order" : "check_order");
        bool identity = true;
        for (int step = 0; step < extent && identity; ++step) {
            identity = order[static_cast<std::size_t>(step)] == step;
        }
        bp.update_order_.clear();
        bp.column_visit_.reset();
        if (identity) {
            return;
        }
        if (plan.is_vertical()) {
            bp.column_visit_ = std::make_shared<const bpsimd::ColumnVisitPlan>(
                order, plan.csc_ptr(), plan.csc_ind());
        } else {
            bp.update_order_ = order;
        }
    }

    template <typename T>
    static const std::vector<T>& posterior_codes(
        const BpSimdDecoder<T>& bp) noexcept {
        return bp.posterior_q_;
    }

    // `out` rows are `out_width` apart; `iters` takes the signed convention
    // (+rounds converged, -rounds not).
    template <typename T>
    static void run_batch(BpSimdDecoder<T>& bp, const uint8_t* syndromes,
                          std::size_t syndrome_stride, std::size_t shots,
                          uint8_t* out, std::size_t out_width, int* iters,
                          int num_threads, bool logical) {
        bp.run_batch(syndromes, syndrome_stride, false, shots, out, out_width,
                     iters, nullptr, false, num_threads, logical);
    }

    template <typename T>
    static const std::vector<uint8_t>& decode_with_plane(
        BpSimdDecoder<T>& bp, const std::vector<uint8_t>& syndrome,
        bool logical, T* plane, std::uint8_t* written) {
        if (logical && !bp.executor_.plan().has_logical_projection()) {
            LDPC_THROW("logical observables not set");
        }
        return logical ? bp.decode_impl(syndrome, bp.logical_output_, true,
                                        false, nullptr, plane, written)
                       : bp.decode_impl(syndrome, bp.decoding_, false, false,
                                        nullptr, plane, written);
    }

    template <typename T>
    static std::size_t last_batch_native_vector_bytes(
        const BpSimdDecoder<T>& bp) noexcept {
        return bp.last_batch_native_vector_bytes_;
    }
    template <typename T>
    static std::size_t last_batch_nontrivial_shots(
        const BpSimdDecoder<T>& bp) noexcept {
        return bp.last_batch_nontrivial_shots_;
    }
};

}  // namespace detail
}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SIMD_BP_SIMD_OWNER_ACCESS_HPP
