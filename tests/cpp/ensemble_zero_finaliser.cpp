// Classified algebraic-zero batches need one finaliser, no decoding team.
// The private seam checks ownership and last-shot state; public calls check
// physical/logical results, signed-prior exclusions, reuse and repair reset.
#define LDPC_PCM_GRAPH_TESTING 1
#include "ldpc/decoders/pipelines/ensemble_lsd_decoder.hpp"
#include "ldpc/decoders/pipelines/ensemble_osd_decoder.hpp"
#include "support/check.hpp"
#include "support/allocation_probe.hpp"
#include "support/csr_syndrome.hpp"
#include "support/parity_support.hpp"

#include <algorithm>
#include <atomic>
#include <iostream>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

// The macOS AddressSanitizer runtime interposes operator new for every image,
// so an allocation made inside the C++ library never reaches the replacement
// in this executable and the controlled failure cannot be armed there.
#if defined(__APPLE__) && defined(__has_feature)
#if __has_feature(address_sanitizer)
#define LDPC_ZERO_FINALISER_NEW_INTERPOSED 1
#endif
#endif

using ldpc_test::require;

namespace {
std::atomic<bool> fail_next_allocation{false};
}

void allocation_probe::admit(std::size_t, bool) {
    if (fail_next_allocation.exchange(false)) throw std::bad_alloc();
}

namespace ldpc {
struct PcmGraphOwnershipTestAccess {
    template<class T> static SerialScheduleEnsemble<T>& owner(EnsembleLsdDecoder<T>& d) {
        return *d.ensemble_;
    }
    template<class T> static SerialScheduleEnsemble<T>& owner(EnsembleOsdDecoder<T>& d) {
        return *d.ensemble_;
    }
    template<class T> static auto state(const SerialScheduleEnsemble<T>& d) {
        // An integer store holds one null slot per member.
        std::vector<std::vector<T>> posteriors;
        for (const auto& member : d.member_decoders_)
            posteriors.push_back(member ? member->decoding_llrs : std::vector<T>{});
        return std::make_tuple(d.output_, d.logical_output_, d.aggregate_llrs_,
            d.member_iterations_, d.member_converged_,
            d.int8_posteriors_, d.int8_messages_, posteriors,
            d.last_converged_, d.last_iterations_, d.last_selected_member_,
            d.last_selected_axis_, d.last_candidate_count_,
            d.last_converged_member_mask_, d.team_scores_.logical_ready);
    }
    template<class T> static int full_count(const SerialScheduleEnsemble<T>& d) {
        return d.tls_pool_.constructed();
    }
    template<class T> static int finaliser_count(const SerialScheduleEnsemble<T>& d) {
        return d.finaliser_pool_.constructed();
    }
    template<class T> static void clean(const SerialScheduleEnsemble<T>& d) {
        for (const auto& p : d.finaliser_pool_.slots()) {
            require(!p->accumulate_counters_ &&
                    !p->dense_view_active_ && !p->compact_dense_view_active_ &&
                    !p->dense_posterior_llrs_ && !p->dense_posterior_i16_ &&
                    (!p->dense_posterior_i8_ ||
                     p->dense_posterior_i8_ == p->int8_shot_rows_.data()),
                    "finaliser kept a call flag or borrowed view");
            require(p->member_decoders_.empty() && p->int8_member_graphs_.empty() &&
                    p->int8_messages_.empty() && p->int8_posteriors_.empty(),
                    "zero finaliser owns a decoding engine");
        }
    }
    // A composed stage one answers an all-zero batch without activating a
    // worker or a finaliser; constructed workers stay retained.
    template<class T> static void zero_stage_one(const SerialScheduleEnsemble<T>& d, int full) {
        require(d.tls_pool_.constructed() == full && d.tls_pool_.active() == 0 &&
                    d.finaliser_pool_.active() == 0,
                "zero stage-one batch activated a worker");
    }
    template<class T> static void zero_pool(const SerialScheduleEnsemble<T>& d, int full) {
        require(d.tls_pool_.constructed() == full, "zero batch constructed full TLS");
        require(d.tls_pool_.active() == 0, "zero batch left full TLS active");
        require(d.finaliser_pool_.active() == 1, "zero batch did not use one finaliser");
        require(d.counters_.effective_workers == 0 && d.counters_.effective_workers_min == 0,
                "zero batch fabricated BP workers");
        clean(d);
    }
    // Force an allocation after the helper has pinned the finaliser. This
    // existing decline string is normally retained; dropping its capacity
    // makes recording the batch-shape reason the next parent-side allocation.
    template<class T> static void fail_pinned(SerialScheduleEnsemble<T>& d) {
        d.prepare_simd_finalisers(1);
        std::string().swap(d.finaliser_pool_[0].counters_.node_lane_decline_reason);
        std::vector<uint8_t> zeros(12), out(18);
        const detail::SyndromeRowsView input{zeros.data(), 6, 2, 6};
        d.validate_and_classify_batch(input);
        bool caught = false;
        fail_next_allocation = true;
        try {
            d.finalise_zero_batch(input, {out.data(), 9, 2, 9},
                                  nullptr, nullptr, nullptr, 4, false);
        } catch (const std::bad_alloc&) { caught = true; }
        const bool consumed = !fail_next_allocation.exchange(false);
        require(caught && consumed, "controlled finaliser allocation did not fail");
        clean(d);
    }
};
}

namespace {
using namespace ldpc;
using Access = PcmGraphOwnershipTestAccess;
using Rows = std::vector<std::vector<uint8_t>>;
struct Result {
    Rows rows;
    std::vector<int> iterations, selected;
    std::vector<uint8_t> converged, used;
    bool operator==(const Result&) const = default;
};
template<class T> Result run(SerialScheduleEnsemble<T>& d, const Rows& rows,
                             int threads, bool logical = false) {
    Result r;
    if (logical) d.batch_decode_logical(rows, r.rows, &r.iterations, &r.converged,
                                       &r.selected, threads);
    else d.batch_decode(rows, r.rows, &r.iterations, &r.converged, &r.selected, threads);
    return r;
}
template<class Pipeline> Result pipeline_run(Pipeline& d, const Rows& rows, bool logical = false) {
    Result r;
    if (logical) d.batch_decode_logical(rows, r.rows, &r.iterations, &r.converged,
                                       &r.selected, &r.used, 4);
    else d.batch_decode(rows, r.rows, &r.iterations, &r.converged, &r.selected, &r.used, 4);
    return r;
}
void zero_result(const Result& r, size_t shots, size_t width) {
    require(r.rows.size() == shots, "wrong zero shot count");
    for (size_t i = 0; i < shots; ++i) {
        require(r.rows[i] == std::vector<uint8_t>(width, 0) && r.iterations[i] == 0 &&
                r.selected[i] == 0 && r.converged[i] == 1, "wrong algebraic-zero result");
        if (!r.used.empty()) require(r.used[i] == 0, "zero shot entered repair");
    }
}
std::vector<SerialEnsembleMember> members(int count, bool vertical) {
    std::vector<SerialEnsembleMember> result(static_cast<size_t>(count));
    for (size_t i = 0; i < result.size(); ++i) {
        auto& m = result[i];
        m.axis = vertical ? SerialEnsembleAxis::VerticalBits : SerialEnsembleAxis::HorizontalChecks;
        m.order.resize(vertical ? 9 : 6);
        std::iota(m.order.begin(), m.order.end(), 0);
        std::rotate(m.order.begin(), m.order.begin() + static_cast<std::ptrdiff_t>(i % m.order.size()),
                    m.order.end());
    }
    return result;
}
Rows nonzero_rows(const PCM& pcm, size_t shots) {
    Rows result;
    for (size_t s = 0; s < shots; ++s) {
        // A single flipped bit is always a nonzero, satisfiable target.
        std::vector<uint8_t> error(9, 0U);
        error[s % 9] = 1U;
        result.push_back(ldpc_test::syndrome_of(pcm, error));
    }
    return result;
}
template<class T> void cell(const PCM& pcm, const PCM& logical,
                            SerialEnsembleMessagePrecision precision, bool vertical,
                            bool statistics, int count, int threads) {
    SerialEnsembleOptions<T> o;
    o.bp.max_iterations = 2;
    o.correction_limit = 2;
    o.message_precision = precision;
    o.message_frac_bits = precision == SerialEnsembleMessagePrecision::Int8 ? 3 : 6;
    o.simd_mode = precision == SerialEnsembleMessagePrecision::Int16
        ? SerialEnsembleSimdMode::Force : SerialEnsembleSimdMode::Auto;
#ifdef _OPENMP
    o.execution_policy = SerialEnsembleExecutionPolicy::AsyncMemberCohort;
#endif
    o.collect_statistics = statistics;
    // Where this build or CPU has no int16 object, the int16 cells run on the
    // scalar oracle the refusal names: the finaliser is under test here.
    if (precision == SerialEnsembleMessagePrecision::Int16) {
        try {
            SerialScheduleEnsemble<T>(pcm, std::vector<T>(9, T(.1)), members(count, vertical), o);
        } catch (const std::exception& error) {
            if (!ldpc_test::is_unavailable_isa_refusal(error.what())) throw;
            std::cout << "int16 cell on the scalar oracle: " << error.what() << '\n';
            o.backend_forced = true;
            o.backend_cap = runtime::CpuSimdBackend::Scalar;
        }
    }
    SerialScheduleEnsemble<T> d(pcm, std::vector<T>(9, T(.1)), members(count, vertical), o);
    d.set_logical_observables(logical);
    const Rows zeros(threads == 1 ? 2U : 128U, std::vector<uint8_t>(6));
    // The negative parent witness fails here before the later state checks.
    zero_result(run(d, zeros, threads), zeros.size(), 9);
    Access::zero_pool(d, 0);
    require(d.counters().physical_output_rows_materialised == (statistics ? 1U : 0U),
            "physical zero batch did not count its single materialisation");
    require(d.counters().zero_syndrome_fastpath_shots == (statistics ? zeros.size() : 0) &&
            d.counters().bp_success_shots == (statistics ? zeros.size() : 0),
            "zero/success counters disagree with statistics mode");
    const auto live = nonzero_rows(pcm, 128);
    d.decode(live.front());
    const auto before = Access::state(d);
    zero_result(run(d, zeros, threads, true), zeros.size(), 2);
    require(Access::state(d) == before, "zero batch changed owner last-shot state");
    require(d.counters().physical_output_rows_materialised == 0,
            "logical zero batch materialised physical output");
    Access::zero_pool(d, 0);
    const auto expected = run(d, live, threads);
    const int full = Access::full_count(d);
    const int retained_finalisers = Access::finaliser_count(d);
    zero_result(run(d, zeros, threads), zeros.size(), 9);
    Access::zero_pool(d, full);
    require(Access::finaliser_count(d) == retained_finalisers,
            "zero batch evicted retained finalisers");
    require(run(d, live, threads) == expected, "nonzero batch changed after zero reuse");
    // Thin calls may choose a tile or full workers, depending on the store.
    // A guaranteed per-shot control below separately requires full workers.
    const Rows thin{live[0], live[1]};
    const auto thin_expected = run(d, thin, threads);
    const int thin_full = Access::full_count(d);
    zero_result(run(d, zeros, threads), zeros.size(), 9);
    Access::zero_pool(d, thin_full);
    require(run(d, thin, threads) == thin_expected, "thin fallback reuse changed payload");
    auto bad = zeros;
    bad.back().pop_back();
    const auto bad_before = bad;
    bool caught = false;
    try { (void)run(d, bad, threads); } catch (const std::exception&) { caught = true; }
    require(caught && bad == bad_before, "invalid later width bypassed validation");
    require(run(d, {}, threads).rows.empty(), "empty call has output rows");
    zero_result(run(d, zeros, threads), zeros.size(), 9);
    Access::zero_pool(d, thin_full);
    // A byte above one is refused on every route, before any output, and the
    // refused call leaves the input and the owner as they were.
    for (const uint8_t value : {uint8_t{2}, uint8_t{3}}) {
        auto high = zeros;
        high.back().back() = value;
        const auto input_before = high;
        for (const bool logical_output : {false, true}) {
            bool refused = false;
            try {
                (void)run(d, high, threads, logical_output);
            } catch (const std::exception& error) {
                refused = std::string(error.what()).find(
                              "syndrome entries must be binary") !=
                          std::string::npos;
            }
            require(refused && high == input_before,
                    "a byte above one was accepted or the input changed");
        }
    }
    zero_result(run(d, zeros, threads), zeros.size(), 9);
}
template<class Pipeline> void repair_reuse(Pipeline& p, const PCM& pcm, const PCM& logical) {
    p.set_logical_observables(logical, false);
    Rows live;
    for (unsigned shot = 0; shot < 128; ++shot) {
        std::vector<uint8_t> error(9);
        for (unsigned bit = 0; bit < 9; ++bit) error[bit] = static_cast<uint8_t>(((shot + 1) >> bit) & 1U);
        live.push_back(ldpc_test::syndrome_of(pcm, error));
    }
    const Rows zeros(128, std::vector<uint8_t>(6));
    zero_result(pipeline_run(p, zeros), 128, 9);
    Access::zero_stage_one(Access::owner(p), 0);
    const auto expected = pipeline_run(p, live);
    require(std::count(expected.used.begin(), expected.used.end(), uint8_t{1}) > 0,
            "repair reuse control had no actual failures");
    const int full = Access::full_count(Access::owner(p));
    zero_result(pipeline_run(p, zeros, true), 128, 2);
    Access::zero_stage_one(Access::owner(p), full);
    require(pipeline_run(p, live) == expected, "repair failure pair survived a zero call");
}
}

int main() {
    try {
        const PCM pcm(6, 9, {0, 3, 6, 9, 12, 15, 18},
            {0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 3, 6, 1, 4, 7, 2, 5, 8});
        const PCM logical(2, 9, {0, 3, 6}, {0, 4, 8, 1, 3, 6});
        int cells = 0;
        for (auto precision : {SerialEnsembleMessagePrecision::Float,
                               SerialEnsembleMessagePrecision::Int16,
                               SerialEnsembleMessagePrecision::Int8}) {
            for (bool vertical : {false, true}) for (bool statistics : {false, true}) {
                const int count = cells % 3 == 0 ? 2 : cells % 3 == 1 ? 32 : 64;
                cell<float>(pcm, logical, precision, vertical, statistics,
                            count, statistics ? 4 : 1);
                ++cells;
            }
        }
        cell<double>(pcm, logical, SerialEnsembleMessagePrecision::Float, false, true, 32, 4);
        cell<double>(pcm, logical, SerialEnsembleMessagePrecision::Float, true, false, 2, 1);
        // Negative priors keep real decoding; exactly-zero LLRs remain
        // eligible under the existing numeric predicate and tie contract.
        for (auto precision : {SerialEnsembleMessagePrecision::Float,
                               SerialEnsembleMessagePrecision::Int16,
                               SerialEnsembleMessagePrecision::Int8}) {
            for (bool signed_prior : {false, true}) {
                SerialEnsembleOptions<float> o;
                o.bp.max_iterations = 2;
                o.message_precision = precision;
                o.message_frac_bits = precision == SerialEnsembleMessagePrecision::Int8 ? 3 : 6;
                o.simd_mode = precision == SerialEnsembleMessagePrecision::Int16
                    ? SerialEnsembleSimdMode::Force : SerialEnsembleSimdMode::Off;
                o.collect_statistics = true;
                o.backend_forced = true;
                o.backend_cap = runtime::CpuSimdBackend::Scalar;
                const auto priors = signed_prior ? std::vector<float>{-2,-2,3,-2,-2,3,3,3,3}
                                                : std::vector<float>(9, 0);
                SerialScheduleEnsemble<float> d(pcm, BpChannelInput<float>::from_llrs(priors),
                                                 members(2, false), o);
                const auto expected = d.decode(std::vector<uint8_t>(6));
                const auto result = run(d, Rows(2, std::vector<uint8_t>(6)), 1);
                require(result.rows[0] == expected && result.rows[1] == expected,
                        "signed-prior zero differs from real single-shot decode");
                if (signed_prior) {
                    require(Access::full_count(d) > 0 && Access::finaliser_count(d) == 0 &&
                            d.counters().zero_syndrome_fastpath_shots == 0,
                            "negative priors entered algebraic shortcut");
                } else {
                    Access::zero_pool(d, 0);
                    require(d.counters().zero_syndrome_fastpath_shots == 2,
                            "neutral priors lost the established zero shortcut");
                }
            }
        }
        SerialEnsembleOptions<float> o;
        o.bp.max_iterations = 1;
        o.collect_statistics = true;
        o.simd_mode = SerialEnsembleSimdMode::Off;
        EnsembleLsdDecoder<float> lsd(pcm, std::vector<float>(9, .1f), members(4, false), o);
        repair_reuse(lsd, pcm, logical);
        EnsembleOsdDecoder<float> osd(pcm, std::vector<float>(9, .1f), members(4, true), o);
        repair_reuse(osd, pcm, logical);
        SerialScheduleEnsemble<float> d(pcm, std::vector<float>(9, .1f), members(4, false), o);
#if defined(LDPC_ZERO_FINALISER_NEW_INTERPOSED)
        std::cout << "ensemble zero finaliser: controlled allocation failure not run "
                     "(operator new is interposed by the macOS AddressSanitizer runtime)\n";
#else
        Access::fail_pinned(d);
#endif
        zero_result(run(d, Rows(2, std::vector<uint8_t>(6)), 4), 2, 9);
        Access::zero_pool(d, 0);
        const auto thin = nonzero_rows(pcm, 2);
        const auto thin_result = run(d, thin, 4);
        const int retained = Access::full_count(d);
        require(retained > 0, "per-shot live control did not create full workers");
        zero_result(run(d, Rows(128, std::vector<uint8_t>(6)), 4), 128, 9);
        Access::zero_pool(d, retained);
        require(run(d, thin, 4) == thin_result, "retained full workers failed reuse");
        std::cout << "ensemble zero finaliser: PASS cells=14 priors=6 pipelines=2 affine=2\n";
        return 0;
    } catch (const std::exception& e) {
        fail_next_allocation = false;
        std::cerr << e.what() << '\n';
        return 1;
    }
}
