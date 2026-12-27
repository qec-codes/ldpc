// serial_ensemble_integer_lane.hpp
//
// An ensemble of one int16 or int8 member decodes through the direct integer
// decoder, BpSimdDecoder<int16_t> or <int8_t>, instead of the ensemble's own
// member store. serial_ensemble_integer_lane_applies
// (serial_ensemble_options.hpp) says when. The repair pipelines build the store
// and never use this.
//
// - The lane takes everything from the ensemble's options: the member's check
//   order, the fractional bits, the min-sum constants, the iteration budget,
//   the int8 freeze and the backend cap. A shot that BP solves therefore gets
//   the store's correction, iterations and posterior, bit for bit.
// - A shot that BP does not solve differs by design. It publishes the lane's
//   own posterior, or its round-minimum plane under llr_history = RoundMinimum
//   (the default), and not the store's normalised aggregate, as the shortcut
//   for one float member does.
// - There is one lane an object. A batch is the lane's own batch with its own
//   workers, so the ensemble makes no clones.
//
// A new lane type is a template argument of IntegerLane, configured through
// configure_integer_lane().

#ifndef LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_INTEGER_LANE_HPP
#define LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_INTEGER_LANE_HPP

#include "../bp/cpu/simd/bp_simd_decoder.hpp"
#include "../bp/cpu/simd/bp_simd_owner_access.hpp"
#include "../../runtime/backend_registry.hpp"
#include "serial_ensemble_counters.hpp"
#include "serial_ensemble_options.hpp"

#include <cstdint>
#include <cstring>
#include <memory>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace ldpc {
namespace ensemble_detail {

// The Auto-mode statistics sentence of a delegated batch.
inline constexpr const char* kIntegerLaneReason =
    "the one-member integer lane delegate is active";

// One owned lane at one of the two integer widths.
template <template <typename> class Lane>
class IntegerLane {
public:
    using I16 = Lane<std::int16_t>;
    using I8 = Lane<std::int8_t>;

    // `make(tag)` is called with a value-initialised std::int16_t or
    // std::int8_t and returns the lane at that width.
    template <typename Make>
    static std::unique_ptr<IntegerLane> build(bool int8, Make&& make) {
        auto out = std::unique_ptr<IntegerLane>(new IntegerLane());
        if (int8) {
            out->lane_ = make(std::int8_t{});
        } else {
            out->lane_ = make(std::int16_t{});
        }
        return out;
    }

    template <typename F>
    decltype(auto) visit(F&& f) {
        return std::visit([&](auto& lane) -> decltype(auto) { return f(*lane); },
                          lane_);
    }
    template <typename F>
    decltype(auto) visit(F&& f) const {
        return std::visit(
            [&](const auto& lane) -> decltype(auto) { return f(std::as_const(*lane)); },
            lane_);
    }
    bool int8() const noexcept { return lane_.index() == 1; }

private:
    IntegerLane() = default;
    std::variant<std::unique_ptr<I16>, std::unique_ptr<I8>> lane_;
};

// The lane's constructor arguments, read off the ensemble's options.
struct IntegerLaneParameters {
    bool int8 = false;
    int max_iterations = 0;
    // The store's count, or kMessageFracBitsFromSchedule (-1), which is the
    // lane's own per-schedule sentinel.
    int frac_bits = 0;
    double min_sum_offset = 0.0;
    double min_sum_normalization = 1.0;
};

template <typename T>
inline IntegerLaneParameters integer_lane_parameters(
    const SerialEnsembleOptions<T>& options) noexcept {
    IntegerLaneParameters out;
    out.int8 =
        options.message_precision == SerialEnsembleMessagePrecision::Int8;
    out.max_iterations = options.bp.max_iterations;
    out.frac_bits = options.message_frac_bits;
    out.min_sum_offset = static_cast<double>(options.bp.min_sum_offset);
    out.min_sum_normalization =
        static_cast<double>(options.bp.min_sum_normalization);
    return out;
}

// The channel the lane quantises: the ensemble's own LLRs at T, widened.
template <typename T>
inline std::vector<double> integer_lane_channel(const std::vector<T>& llrs) {
    return std::vector<double>(llrs.begin(), llrs.end());
}

// The configuration a constructor cannot take: the member's update order and
// the int8 freeze. `bp` is the lane's BP stage.
template <typename L, typename T>
inline void configure_integer_lane(BpSimdDecoder<L>& bp,
                                   const SerialEnsembleOptions<T>& options,
                                   const SerialEnsembleMember& member) {
    detail::BpSimdOwnerAccess::install_update_order(bp, member.order);
    if constexpr (std::is_same_v<L, std::int8_t>) {
        bp.set_sticky_posterior(options.sticky_posterior);
    }
}

// The ensemble's `backend=` cap, carried to the lane.
template <typename Lane, typename T>
inline void apply_integer_lane_cap(Lane& lane,
                                   const SerialEnsembleOptions<T>& options) {
    if (options.backend_forced) {
        lane.set_backend_request(runtime::backend_name(options.backend_cap));
    }
}

// A dequantised posterior at the ensemble's T: exact, since every lane code
// times a power of two is representable in binary32.
template <typename L, typename T>
inline void integer_lane_posterior(const BpSimdDecoder<L>& bp,
                                   std::vector<T>& out) {
    const std::vector<L>& codes = detail::BpSimdOwnerAccess::posterior_codes(bp);
    out.resize(codes.size());
    for (std::size_t bit = 0; bit < codes.size(); ++bit) {
        out[bit] = static_cast<T>(bp.dequantize(codes[bit]));
    }
}

// The within-shot object a lane's single-shot decode runs, as the ensemble
// counters name it: the lane's own intra-frame object and width, Scalar/W1
// where its scalar body runs.
template <typename L>
inline void publish_integer_lane_single_shot_backend(
    SerialEnsembleCounters& counters, const BpSimdDecoder<L>& bp) {
    const char* const backend = bp.single_shot_backend();
    SerialEnsembleBackend kind = SerialEnsembleBackend::Scalar;
    if (std::strcmp(backend, "avx512") == 0) {
        kind = SerialEnsembleBackend::Avx512;
    } else if (std::strcmp(backend, "avx2") == 0) {
        kind = SerialEnsembleBackend::Avx2;
    } else if (std::strcmp(backend, "neon") == 0) {
        kind = SerialEnsembleBackend::Neon;
    }
    counters.selected_backend = kind;
    counters.selected_vector_width =
        kind == SerialEnsembleBackend::Scalar ? 1 : bp.single_shot_width();
}

// The object a lane's last batch ran, as the ensemble counters name it. A
// batch whose nonzero shots stayed below the lane's per-shot crossover ran
// them on the single-shot object (runtime/call_shape.hpp), whose register
// bytes do not give its lane count; any other batch names the widest
// cross-shot object it entered. A call that reached no BP stays Scalar/W1.
template <typename L>
inline void publish_integer_lane_batch_backend(SerialEnsembleCounters& counters,
                                               const BpSimdDecoder<L>& bp) {
    const std::size_t nontrivial =
        detail::BpSimdOwnerAccess::last_batch_nontrivial_shots(bp);
    if (nontrivial != 0 && bp.prepared_per_shot_route(nontrivial)) {
        publish_integer_lane_single_shot_backend(counters, bp);
        return;
    }
    const std::size_t bytes =
        detail::BpSimdOwnerAccess::last_batch_native_vector_bytes(bp);
    publish_maintained_flat_batch_backend(counters, bytes != 0, bytes,
                                          sizeof(L));
}

// The prepared route read-back of a delegated object
// (SerialScheduleEnsemble<T>::PreparedWithinShotRoute). The delegate
// never asks the ensemble's node lane or vertical wave. A single
// shot, and a one-shot batch below the lane's per-shot crossover,
// name the lane's own single-shot object; any other batch is the
// lane's own banded batch, whose object the call decides.
template <typename Route, typename L>
inline Route integer_lane_route(const BpSimdDecoder<L>& bp, std::size_t shots,
                                bool batch_entry) {
    Route out;
    out.maintained_bypass = true;
    out.cross_shot = shots > 1;
    out.executor_reason = kIntegerLaneReason;
    if (shots != 1 || (batch_entry && !bp.prepared_per_shot_route(shots))) {
        return out;
    }
    SerialEnsembleCounters witness;
    publish_integer_lane_single_shot_backend(witness, bp);
    out.object_prepared = true;
    out.backend = witness.selected_backend;
    out.width = witness.selected_vector_width;
    return out;
}

}  // namespace ensemble_detail
}  // namespace ldpc

#endif  // LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_INTEGER_LANE_HPP
