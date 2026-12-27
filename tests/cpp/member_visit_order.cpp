// member_visit_order.cpp: the order in which a kernel visits the members of a shot changes its work, never its answer.
//
// The kernels that take a shot's members in turn stop each at the best round so far, so another order runs other rounds
// beyond the cutoff. The round, the proven members, the selected one, its codes and the failure aggregate depend on the
// set of members alone. The seam below reverses the order.

#define LDPC_MEMBER_VISIT_ORDER_TESTING 1

#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#include "support/pcm_fixtures.hpp"

#include "ldpc/decoders/ensemble/serial_schedule_ensemble.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace ldpc {
struct SerialEnsembleVisitOrderTestAccess {
    template <typename T>
    static void reverse(SerialScheduleEnsemble<T>& decoder) {
        auto& order = decoder.horizontal_member_processing_order_;
        order.resize(decoder.members_.size());
        std::iota(order.rbegin(), order.rend(), 0);
    }
};
}  // namespace ldpc

namespace {

using namespace ldpc;
using Precision = SerialEnsembleMessagePrecision;
using Rows = std::vector<std::vector<std::uint8_t>>;

const bool kVector =
    ensemble_simd::horizontal_selected_backend_kind() != ensemble_simd::HorizontalBackendKind::Scalar;
std::uint64_t moved = 0;

template <typename T>
void check(const PCM& pcm, Precision precision, SerialEnsembleAxis axis, bool layered) {
    using Ensemble = SerialScheduleEnsemble<T>;
    SerialEnsembleOptions<T> options;
    options.bp.max_iterations = 8;
    options.bp.min_sum_normalization = T(0.75);
    options.correction_limit = 2;
    options.message_precision = precision;
    options.collect_statistics = true;
    options.execution_policy = SerialEnsembleExecutionPolicy::ShotParallel;
    if (precision == Precision::Int16 || (kVector && precision == Precision::Float)) {
        options.simd_mode = SerialEnsembleSimdMode::Force;
    }
    const auto members = layered ? Ensemble::generate_layered_members(pcm, 3, 7, axis)
                                 : Ensemble::generate_members(pcm, 6, 7, {axis});
    const Rows shots = ldpc_test::make_syndromes(pcm, 64, 0.04, 5U);
    const auto run = [&](bool reversed) {
        Ensemble decoder(pcm, std::vector<T>(static_cast<std::size_t>(pcm.bit_count), T(0.05)), members, options);
        if (reversed) SerialEnsembleVisitOrderTestAccess::reverse(decoder);
        std::uint64_t work = 0;
        const auto count = [&] {
            work += decoder.counters().total_member_rounds + decoder.counters().active_lane_iterations;
        };
        std::vector<std::tuple<std::vector<std::uint8_t>, int, int, std::uint64_t, std::vector<T>, std::vector<T>>> single;
        for (const auto& shot : shots) {
            const std::vector<std::uint8_t> row = decoder.decode(shot);
            single.emplace_back(row, decoder.last_iters(), decoder.last_selected_member(),
                                decoder.last_converged_member_mask(), decoder.last_posterior_llrs(),
                                decoder.last_aggregate_llrs());
            count();
        }
        Rows rows;
        std::vector<int> iterations, selected;
        std::vector<std::uint8_t> converged;
        decoder.batch_decode(shots, rows, &iterations, &converged, &selected, 2);
        count();
        return std::pair(std::tuple(single, rows, iterations, converged, selected), work);
    };
    const auto forward = run(false), backward = run(true);
    ldpc_test::expect(forward.first == backward.first,
                      "store " + std::to_string(static_cast<int>(precision)) + " of " + std::to_string(sizeof(T)) +
                          " bytes, axis " + std::to_string(static_cast<int>(axis)) + (layered ? ", layered" : ""));
    moved += forward.second != backward.second;
}

}  // namespace

int main() {
    if (!kVector) return 77;
    const PCM pcm = ldpc_test::weight_three_pcm(48, 96, 20261102U);
    for (const auto axis : {SerialEnsembleAxis::HorizontalChecks, SerialEnsembleAxis::VerticalBits}) {
        for (const bool layered : {false, true}) {
            check<float>(pcm, Precision::Float, axis, layered);
            check<double>(pcm, Precision::Float, axis, layered);
            check<float>(pcm, Precision::Int16, axis, layered);
            check<float>(pcm, Precision::Int8, axis, layered);
        }
    }
    ldpc_test::expect_ran({{"another order of the work", moved}});
    return ldpc_test::finish();
}
