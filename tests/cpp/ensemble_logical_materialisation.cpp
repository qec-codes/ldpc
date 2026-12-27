// A call for logical rows projects them from the packed decisions of the chosen member and writes no correction.
//
// The rows that hold a result between its stages are poisoned before a call: what a call must not write keeps the poison.
// `physical_output_rows_materialised` counts the corrections written on every route. The finaliser is checked alone, then
// one member after another, the member team, the vector lanes across shots, the lanes of one shot and both repairs.
#define LDPC_LOGICAL_MATERIALISATION_TESTING 1
#include "ldpc/decoders/ensemble/serial_schedule_ensemble.hpp"
#include "ldpc/decoders/pipelines/ensemble_lsd_decoder.hpp"
#include "ldpc/decoders/pipelines/ensemble_osd_decoder.hpp"
#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#include "support/parity_support.hpp"
#include "support/pcm_fixtures.hpp"
#undef LDPC_LOGICAL_MATERIALISATION_TESTING

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace ldpc_test;
using Bytes = std::vector<std::uint8_t>;
using Rows = std::vector<Bytes>;
constexpr std::uint8_t kPoison = 0xA5;

namespace ldpc {

struct SerialEnsembleLogicalMaterialisationTestAccess {
    template <typename T>
    using Ensemble = SerialScheduleEnsemble<T>;

    // Every row between the stages: the correction and the logical rows.
    template <typename T, typename Visit>
    static void staging(Ensemble<T>& d, Visit&& visit) {
        visit(d.output_, kPoison);
        visit(d.logical_output_, kPoison);
        visit(d.team_scores_.logical, kPoison);
    }
    template <typename T>
    static void poison(Ensemble<T>& d) {
        staging(d, [](auto& row, auto value) { std::fill(row.begin(), row.end(), value); });
    }
    template <typename T>
    static bool poisoned(Ensemble<T>& d) {
        bool kept = true;
        staging(d, [&](const auto& row, auto value) {
            kept = kept && std::all_of(row.begin(), row.end(), [&](auto item) { return item == value; });
        });
        return kept;
    }
    template <typename T>
    static auto& output(Ensemble<T>& d) { return d.output_; }
    template <typename T>
    static auto finalisers(Ensemble<T>& d) { return d.finaliser_pool_.slots(); }
    template <typename T>
    static const auto* plan(const Ensemble<T>& d) { return d.logical_projection_plan_.get(); }
    template <typename T>
    static std::size_t pack_bytes(const Ensemble<T>& d) { return d.logical_pack_scratch_.size(); }

    // The logical row of a decision row, given packed, or as bytes through the last member's scratch.
    template <typename T>
    static Bytes project(Ensemble<T>& d, const Bytes& row, bool packed) {
        Bytes logicals(static_cast<std::size_t>(d.logical_pcm_.check_count), 0);
        typename Ensemble<T>::MemberHardView view{packed ? nullptr : row.data(), packed ? row.data() : nullptr, nullptr};
        if (packed) d.project_member_hard(view, detail::MutableRowView(logicals));
        else d.project_member_hard(view, detail::MutableRowView(logicals), d.logical_pack_row(d.members_.size() - 1));
        return logicals;
    }
    template <typename T>
    static Bytes selected_logicals(Ensemble<T>& d) {
        Bytes logicals(static_cast<std::size_t>(d.logical_pcm_.check_count));
        d.publish_selected_logical(static_cast<std::size_t>(std::max(d.last_selected_member_, 0)),
                                   detail::MutableRowView(logicals));
        return logicals;
    }
    // The finaliser on the states of the members; with `to` it publishes there.
    template <typename T>
    static void finalise(Ensemble<T>& d, detail::SyndromeView syndrome, const T* posteriors, const std::vector<int>& iterations,
                         const Bytes& converged, ensemble_detail::PhysicalOutputMaterialisation policy, bool zero, Bytes* to = nullptr,
                         bool logical = false, bool publish_failed = true) {
        d.counters_ = {};
        const auto state = zero ? ensemble_detail::ShotSyndromeState::Zero : ensemble_detail::ShotSyndromeState::Nonzero;
        if (to == nullptr) {
            d.finalise_dense_member_states(syndrome, posteriors, iterations.data(), converged.data(), policy, state);
            return;
        }
        d.finalise_dense_member_states(
            syndrome, posteriors, iterations.data(), converged.data(), policy, state, 1, nullptr, nullptr, 0,
            ensemble_detail::SelectedOutputPublication{logical ? ensemble_detail::SelectedOutputKind::Logical
                                                               : ensemble_detail::SelectedOutputKind::Physical,
                                                       detail::MutableRowView(*to), publish_failed});
    }
};

}  // namespace ldpc

namespace {

using Access = ldpc::SerialEnsembleLogicalMaterialisationTestAccess;
using Axis = ldpc::SerialEnsembleAxis;
using Simd = ldpc::SerialEnsembleSimdMode;

ldpc::PCM test_pcm(int checks = 5, int bits = 20) {
    return pcm_where(checks, bits, [&](int row, int bit) { return ((bit * 7 + row * 3) % 5) < 2 || bit % checks == row; });
}
ldpc::PCM logical_pcm(int bits) {
    return pcm_where(3, bits, [&](int row, int bit) { return (bit + row) % 3 == 0; });
}

// Members of one axis, or of both in turn.
enum class Cohort { Horizontal, Vertical, Mixed };
constexpr Cohort kCohorts[] = {Cohort::Horizontal, Cohort::Vertical, Cohort::Mixed};
template <typename T = float>
std::vector<ldpc::SerialEnsembleMember> members_for(const ldpc::PCM& pcm, Cohort cohort, int count) {
    std::vector<Axis> axes;
    for (int member = 0; member < count; ++member)
        axes.push_back(cohort == Cohort::Vertical || (cohort == Cohort::Mixed && member % 2 == 1) ? Axis::VerticalBits : Axis::HorizontalChecks);
    return ldpc::SerialScheduleEnsemble<T>::generate_members(pcm, count, 0xC001D00DU + static_cast<unsigned>(count), axes);
}
template <typename T = float>
ldpc::SerialEnsembleOptions<T> options_for(int iterations, Simd simd) {
    ldpc::SerialEnsembleOptions<T> options;
    options.bp.max_iterations = iterations;
    options.correction_limit = 1;
    options.collect_statistics = true;
    options.simd_mode = simd;
    options.node_lane_mode = ldpc::SerialEnsembleNodeLaneMode::Off;
    return options;
}
std::vector<float> priors(const ldpc::PCM& pcm, float p = 0.05F) { return std::vector<float>(static_cast<std::size_t>(pcm.bit_count), p); }

// The zero syndrome first, and then rows of one or two ones.
Rows syndromes_for(const ldpc::PCM& pcm, std::size_t shots) {
    const auto checks = static_cast<std::size_t>(pcm.check_count);
    Rows rows(shots, Bytes(checks, 0));
    for (std::size_t shot = 1; shot < shots; ++shot) {
        rows[shot][shot % checks] = 1;
        if (shot % 3 == 0) rows[shot][(shot + 2) % checks] ^= 1;
    }
    return rows;
}

// The finaliser writes the correction where the policy asks for it, publishes a row straight to its destination, and leaves
// the row of a failed shot to the repair.
void finaliser() {
    using Policy = ldpc::ensemble_detail::PhysicalOutputMaterialisation;
    const ldpc::PCM pcm = test_pcm(), logicals = logical_pcm(pcm.bit_count);
    for (const int members : {4, 16}) {
        for (const Cohort cohort : kCohorts) {
            auto options = options_for(3, Simd::Off);
            options.correction_limit = 2;
            ldpc::SerialScheduleEnsemble<float> decoder(pcm, priors(pcm), members_for(pcm, cohort, members), options);
            decoder.set_logical_observables(logicals, true);
            const auto count = static_cast<std::size_t>(members), bits = static_cast<std::size_t>(pcm.bit_count);
            std::vector<float> posteriors(count * bits, 1.0F);
            // One bit a member, of the four whose column has a one in rows 0 and 2.
            for (std::size_t member = 0; member < count; ++member) posteriors[member * bits + member % 4 * 5] = -1.0F;
            for (const std::string outcome : {"zero", "success", "failed"}) {
                const bool zero = outcome == "zero", failed = outcome == "failed";
                Bytes syndrome(static_cast<std::size_t>(pcm.check_count), 0);
                syndrome[0] = syndrome[2] = !zero;
                const auto finalise = [&](Policy policy, auto... to) {
                    Access::finalise(decoder, syndrome, zero ? nullptr : posteriors.data(), std::vector<int>(count, zero ? 0 : failed ? 3 : 2),
                                     Bytes(count, !failed), policy, zero, to...);
                };
                const auto check = [&](bool ok, std::uint64_t written, const char* what) {
                    expect(ok && decoder.counters().physical_output_rows_materialised == written, outcome + ": " + what);
                };
                finalise(Policy::All);
                const Bytes physical = Access::output(decoder), logical = syndrome_of(logicals, physical), untouched(bits, 0x3C);
                check(true, 1, "a correction is written once");
                Access::poison(decoder);
                Bytes row(bits, 0x3C), flips(3, 0x3C);
                finalise(Policy::All, &row);
                check(row == physical && Access::poisoned(decoder), 1, "a correction takes another way to its destination");
                finalise(Policy::None, &flips, true);
                check(flips == logical && Access::poisoned(decoder), 0, "a logical row takes another way to its destination");
                finalise(Policy::None);
                check(Access::output(decoder) == Bytes(bits, kPoison) && Access::selected_logicals(decoder) == logical, 0,
                      "a call for logical rows writes a correction or projects another");
                Access::poison(decoder);
                finalise(Policy::ConvergedOnly);
                check(Access::output(decoder) == (failed ? Bytes(bits, kPoison) : physical), !failed, "the correction of a proved shot alone");
                if (!failed) continue;
                row = untouched;
                finalise(Policy::ConvergedOnly, &row);
                check(row == untouched, 0, "the correction of a failed shot is left to the repair");
                flips.assign(3, 0x3C);
                finalise(Policy::None, &flips, true, false);
                check(flips == Bytes(3, 0x3C), 0, "the logical row of a failed shot is left to the repair");
            }
        }
    }
}

// Each form of the plan (dense rows, a sparse column walk for light rows, single entries, a few words) projects packed rows
// with set padding bits, and byte rows, about the end of a word.
template <typename T>
void projections() {
    using Mode = ldpc::detail::PackedLogicalProjectionMode;
    for (const int bits : {63, 64, 65}) {
        const auto width = static_cast<std::size_t>(bits), words = static_cast<std::size_t>(ldpc::gf2_words(bits));
        const ldpc::PCM pcm = test_pcm(7, bits);
        const ldpc::PCM dense = pcm_where(12, bits, [](int row, int bit) { return (bit * 5 + row * 3) % 7 != 0; });
        const ldpc::PCM single(1, bits, {0, 1}, {bits - 1});
        const ldpc::PCM short_row = pcm_where(1, bits, [](int, int bit) { return bit < 16; });
        Bytes heavy(width), light(width, 0);
        for (int bit = 0; bit < bits; ++bit) at(heavy, bit) = (bit * 11 + bits * 3) % 17 < 8;
        light.front() = light.back() = 1;
        for (const int members : {4, 16}) {
            ldpc::SerialScheduleEnsemble<T> decoder(pcm, std::vector<T>(width, T(0.05)), members_for<T>(pcm, Cohort::Mixed, members),
                                                    options_for<T>(1, Simd::Off));
            const auto check = [&](const ldpc::PCM& logicals, Mode mode, std::size_t scratch, const std::string& what) {
                decoder.set_logical_observables(logicals, true);
                expect(Access::plan(decoder) != nullptr && Access::plan(decoder)->mode() == mode, what + ": another plan");
                expect_equal(Access::pack_bytes(decoder), scratch, what + ": bytes that pack a member's row");
                for (const Bytes* row : {&heavy, &light}) {
                    Bytes packed((width + 7) / 8, 0);
                    for (std::size_t bit = 0; bit < packed.size() * 8; ++bit)
                        if (bit >= width || (*row)[bit]) packed[bit / 8] |= static_cast<std::uint8_t>(1U << (bit % 8));
                    const Bytes expected = syndrome_of(logicals, *row);
                    expect(Access::project(decoder, packed, true) == expected, what + ": a packed row has another projection");
                    expect(Access::project(decoder, *row, false) == expected, what + ": a byte row has another projection");
                }
            };
            const std::string where = "N=" + std::to_string(bits) + ", M=" + std::to_string(members);
            const std::size_t scratch = static_cast<std::size_t>(members) * words * 8;
            check(dense, Mode::Dense, scratch, "dense rows, " + where);
            // The rows, and for each bit one word of the twelve observables it flips.
            expect_equal(Access::plan(decoder)->payload_bytes(), (12 * words + width) * 8, "bytes of the dense plan, " + where);
            expect(Access::plan(decoder)->sparse_limit() >= 2, "a row of two ones takes the column walk, " + where);
            check(single, Mode::Csr, 0, "one entry, " + where);
            if (bits == 65) check(short_row, Mode::SparseWords, scratch, "a row in one of two words, " + where);
        }
    }
}

// A decoder for corrections and one for logical rows of the same shots: the logical row is the correction's projection, and
// that decoder writes no correction. `extra` checks the pair afterwards.
template <typename Extra>
void one_route(const std::string& what, const ldpc::PCM& pcm, const std::vector<ldpc::SerialEnsembleMember>& members,
               const ldpc::SerialEnsembleOptions<float>& options, const Rows& input, int threads, Extra&& extra) {
    const ldpc::PCM logicals = logical_pcm(pcm.bit_count);
    ldpc::SerialScheduleEnsemble<float> physical(pcm, priors(pcm), members, options), logical(pcm, priors(pcm), members, options);
    logical.set_logical_observables(logicals, true);
    for (int repeat = 0; repeat < 2; ++repeat) {  // the second call meets the first one's rows, poisoned
        Rows corrections, flips;
        for (auto* decoder : {&physical, &logical}) {
            std::fill(Access::output(*decoder).begin(), Access::output(*decoder).end(), kPoison);
            for (auto& finaliser : Access::finalisers(*decoder)) Access::poison(*finaliser);
        }
        physical.batch_decode(input, corrections, nullptr, nullptr, nullptr, threads);
        logical.batch_decode_logical(input, flips, nullptr, nullptr, nullptr, threads);
        expect(physical.counters().physical_output_rows_materialised == input.size() &&
                   logical.counters().physical_output_rows_materialised == 0, what + ": another number of corrections is written");
        const Bytes& row = Access::output(logical);
        expect(row == Bytes(row.size(), kPoison), what + ": a call for logical rows wrote a correction");
        for (std::size_t shot = 0; shot < input.size(); ++shot)
            expect(flips[shot] == syndrome_of(logicals, corrections[shot]), what + ": a logical row is not the projection");
        extra(physical, logical, repeat);
    }
}

int across_shots = 0, inside_a_shot = 0;

void routes() {
    const ldpc::PCM pcm = test_pcm();
    const auto nothing = [](auto&, auto&, int) {};
    one_route("one member after another", pcm, members_for(pcm, Cohort::Mixed, 4), options_for(2, Simd::Off), syndromes_for(pcm, 7), 4, nothing);
#ifdef _OPENMP
    auto team = options_for(2, Simd::Off);
    team.execution_policy = ldpc::SerialEnsembleExecutionPolicy::PathParallelLatency;
    one_route("a member team", pcm, members_for(pcm, Cohort::Mixed, 4), team, {syndromes_for(pcm, 2)[1]}, 4, nothing);
#endif
    for (const int members : {4, 16}) {
        for (const Cohort cohort : kCohorts) {
            auto options = options_for(1, Simd::Force);
            const std::string refused = refusal([&] {
                one_route("lanes across shots", pcm, members_for(pcm, cohort, members), options, syndromes_for(pcm, 19), 4,
                          [](auto& physical, auto& logical, int repeat) {
                    expect(physical.counters().selected_backend != ldpc::SerialEnsembleBackend::Scalar, "forced lanes did not run");
                    const auto finalisers = Access::finalisers(logical);
                    expect(!finalisers.empty() && std::all_of(finalisers.begin(), finalisers.end(), [&](const auto& finaliser) {
                        return Access::plan(*finaliser) != nullptr && Access::plan(*finaliser) == Access::plan(logical);
                    }), "the finalisers do not share the plan of the projection");
                    for (auto* decoder : {&physical, &logical})
                        for (auto& finaliser : Access::finalisers(*decoder))
                            expect(repeat == 0 || Access::poisoned(*finaliser), "a finaliser keeps a row on its way to the caller");
                });
            });
            if (refused.empty()) ++across_shots;
            else expect(is_unavailable_isa_refusal(refused), "lanes across shots: " + refused);
        }
    }
#ifdef _OPENMP
    namespace simd = ldpc::ensemble_simd;
    if (!simd::horizontal_node_lane_compiled() || !simd::horizontal_node_lane_runtime_available()) return;
    using Backend = ldpc::SerialEnsembleBackend;
    const bool neon = simd::horizontal_node_lane_backend() == ldpc::runtime::CpuSimdBackend::Neon;
    const Backend expected = neon ? Backend::NeonNodeLane : simd::horizontal_node_lane_uses_avx2(true) ? Backend::Avx2NodeLane : Backend::Avx512NodeLane;
    const ldpc::PCM layered = layered_pcm(4, 48, 4);
    for (const int members : {4, 16}) {
        auto options = options_for(2, Simd::Off);
        options.node_lane_mode = ldpc::SerialEnsembleNodeLaneMode::Auto;
        options.execution_policy = ldpc::SerialEnsembleExecutionPolicy::PathParallelLatency;
        if (neon) {  // which is taken by name alone
            options.backend_forced = true;
            options.backend_cap = ldpc::runtime::CpuSimdBackend::Neon;
        }
        one_route("lanes of one shot", layered, ldpc::SerialScheduleEnsemble<float>::generate_layered_members(layered, members, 24301),
                  options, {syndromes_for(layered, 2)[1]}, members, [&](auto& physical, auto& logical, int) {
            expect(physical.counters().selected_backend == expected && logical.counters().selected_backend == expected,
                   "the lanes of one shot did not run");
            ++inside_a_shot;
        });
    }
#endif
}

// A repaired shot's logical row is the projection of its correction too. The pool of OSD holds a correction row for each
// worker only where corrections are asked for. LSD grows its clusters in that row, so its pool keeps it.
template <typename Decoder, typename SolverOptions>
void repairs(const std::string& name, const SolverOptions& solver, bool gives_rows_back) {
    const ldpc::PCM pcm = test_pcm(8, 32), logicals = logical_pcm(pcm.bit_count);
    const Rows input = syndromes_for(pcm, 9);
    int ran = 0;
    for (const int members : {4, 16}) {
        for (const Cohort cohort : kCohorts) {
            for (const Simd simd : {Simd::Off, Simd::Force}) {
                auto options = options_for(1, simd);
                // The default aggregate compares two corrections, which would keep rows of its own.
                options.failure_aggregate = ldpc::SerialEnsembleFailureAggregate::FirstTwo;
                std::unique_ptr<Decoder> pair[2];
                const std::string refused = refusal([&] {
                    for (auto& decoder : pair)
                        decoder = std::make_unique<Decoder>(pcm, priors(pcm, 0.2F), members_for(pcm, cohort, members), options, solver);
                });
                if (!refused.empty()) {
                    expect(is_unavailable_isa_refusal(refused), name + ": " + refused);
                    continue;
                }
                Decoder &physical = *pair[0], &logical = *pair[1];
                logical.set_logical_observables(logicals, true);
                Rows corrections, flips;
                Bytes proved, logical_proved, repaired, logical_repaired;
                physical.batch_decode(input, corrections, nullptr, &proved, nullptr, &repaired, 4);
                logical.batch_decode_logical(input, flips, nullptr, &logical_proved, nullptr, &logical_repaired, 4);
                expect(proved == logical_proved && repaired == logical_repaired && std::count(repaired.begin(), repaired.end(), 1) > 0,
                       name + ": a call for logical rows repairs other shots");
                expect(physical.ensemble_counters().physical_output_rows_materialised ==
                               static_cast<std::uint64_t>(std::count(proved.begin(), proved.end(), 1)) &&
                           logical.ensemble_counters().physical_output_rows_materialised == 0,
                       name + ": the ensemble wrote the correction of a repaired shot");
                for (std::size_t shot = 0; shot < input.size(); ++shot)
                    expect(flips[shot] == syndrome_of(logicals, corrections[shot]), name + ": a logical row is not the projection");
                // Per solver, the owner's among them: a correction row of 32 bytes less, a logical row and a little more.
                const auto workers = static_cast<std::uint64_t>(logical.postprocess_active_workers());
                const std::uint64_t more = (workers + 1) * (3 + 8), rows = gives_rows_back ? (workers + 1) * 32 : 0;
                expect(workers > 0 && physical.postprocess_active_workers() == logical.postprocess_active_workers() &&
                           logical.postprocess_retained_bytes() + rows <= physical.postprocess_retained_bytes() + more,
                       name + ": the pool for logical rows holds corrections");
                ++ran;
            }
        }
    }
    expect_ran({{name.c_str(), ran}});
}

}  // namespace

int main() {
    finaliser();
    projections<float>();
    projections<double>();
    routes();
    repairs<ldpc::EnsembleLsdDecoder<float>>("LSD", ldpc::LsdOptions<float>{}, false);
    repairs<ldpc::EnsembleOsdDecoder<float>>("OSD", ldpc::OsdOptions<float>{}, true);
    std::cout << across_shots << " cases of lanes across shots, " << inside_a_shot << " of lanes of one shot\n";
    return finish();
}
