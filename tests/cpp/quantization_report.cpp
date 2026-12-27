// quantization_report.cpp
//
// The configuration-time quantisation report (bp/shared/quantization_report.hpp)
// against hand-computed references on adversarial priors, through the owners
// that hold it and the free paths that recompute it:
//   1. the integer lane (BpSimdDecoder<int8_t>/<int16_t>): exact zeros inside
//      and outside identical-column groups, sub-half-step priors kept apart
//      and above zero ([0.3, 0.35, 0.4] at f0 and [0.1, 0.2, 0.3] at f1 ->
//      [1, 2, 3]; no zero, no sign flip), priors beyond the ceiling (clipped)
//      and one exactly at it (not clipped), half-step ties (round half to
//      even), mixed signs, the merge count, the route kind and the two setters;
//   2. the rank-preserving quantiser's refusal: 300 distinct priors in one
//      group of identical columns cannot fit int8's 255 codes, through the
//      owner and through the free prior path alike;
//   3. the count-independent inputs: degrees, the column-degree histogram,
//      the largest distinct-prior count in a group and the first-iteration bound;
//   4. the sector local state: alpha0 on singleton projection groups is the
//      capped channel LLR, so llr_cap below the i8 storage ceiling clips
//      nothing, above it clips, and above 60 takes the wide exact route; the
//      owner's report equals the free report for every interface rule, both
//      caps and both interface precisions.
// Exit 0 with "quantization report: PASS" on success; any failure exits 1.
#include "support/check.hpp"
#include "support/pcm_fixtures.hpp"

#include "ldpc/decoders/bp/cpu/simd/bp_simd_decoder.hpp"
#include "ldpc/decoders/bp/shared/quantization_report.hpp"
#include "ldpc/decoders/sector/sector_decoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using ldpc_test::expect, ldpc_test::finish, ldpc_test::failures, ldpc_test::pcm_from_columns;

namespace {

namespace qr = ldpc::quantization;

bool near(double lhs, double rhs) { return std::fabs(lhs - rhs) <= 1e-12; }

template <typename T>
ldpc::BpSimdDecoder<T> lane(const ldpc::PCM& pcm, const std::vector<double>& llrs, int frac_bits,
                            ldpc::BpSchedule schedule = ldpc::BpSchedule::SerialHorizontalCheckwise) {
    return ldpc::BpSimdDecoder<T>(pcm, llrs, true, 4, frac_bits, 0.0, 1, 0, 1.0, schedule);
}

// ---------------------------------------------------------------------------
// 1. the lane's report on adversarial priors
// ---------------------------------------------------------------------------
void test_rank_keeps_signs() {
    // Columns 0-2 identical (row 0 only); column 3 alone (row 1). Every
    // prior of the group is below half a step: the split keeps them above
    // zero.
    const ldpc::PCM pcm = pcm_from_columns(2, {{0}, {0}, {0}, {1}});
    {
        auto decoder = lane<std::int16_t>(pcm, {0.3, 0.35, 0.4, 5.0}, 0);
        const std::vector<std::int16_t> expected{1, 2, 3, 5};
        expect(decoder.quantised_priors() == expected, "i16 f0 [0.3, 0.35, 0.4] -> [1, 2, 3]");
        const qr::QuantizationReport* r = decoder.quantization_report();
        expect(r != nullptr, "an integer lane holds a report");
        if (r) {
            expect(r->sign_flipped == 0 && r->zeroed == 0, "i16 f0: no sign flip and no zero");
            expect(near(r->zeroed_max_steps, 0.0), "i16 f0: no zeroed depth");
            expect(r->clipped == 0 && r->exact_zero == 0, "i16 f0: nothing clipped, no exact zero");
            expect(r->distinct_codes == 4 && r->merged_priors == 0, "i16 f0: four codes, no merge");
            expect(near(r->max_abs_error, 2.6), "i16 f0: largest error |3 - 0.4|");
            expect(r->rank_preserving && r->rank.ranked_groups == 1 && r->rank.adjusted_bits == 2,
                   "i16 f0: the split moved two bits of one group");
            expect(r->inputs.max_group_distinct == 3, "i16 f0: three distinct priors in the group");
            expect(r->route_kind == qr::QuantizationRouteKind::BpInPlace, "i16 SHC runs in place");
        }
    }
    {
        auto decoder = lane<std::int8_t>(pcm, {0.1, 0.2, 0.3, 5.0}, 1);
        const std::vector<std::int8_t> expected{1, 2, 3, 10};
        expect(decoder.quantised_priors() == expected, "i8 f1 [0.1, 0.2, 0.3] -> [1, 2, 3]");
        const qr::QuantizationReport* r = decoder.quantization_report();
        if (r) {
            expect(r->sign_flipped == 0 && r->zeroed == 0, "i8 f1: no sign flip and no zero");
            expect(near(r->zeroed_max_steps, 0.0), "i8 f1: no zeroed depth");
            expect(r->route_kind == qr::QuantizationRouteKind::BpFrozen, "i8 SHC is frozen by default");
            expect(r->total_bits == 8 && r->magnitude_codes == 127 && r->fractional_bits == 1,
                   "i8 f1 format");
        }
    }
}

void test_adversarial_priors() {
    // Columns 0/1 identical (rows 0, 1) with a zero and a sub-step prior; 2
    // alone with an exact zero; the rest distinct columns.
    const ldpc::PCM pcm = pcm_from_columns(4, {{0, 1}, {0, 1}, {2}, {3}, {1, 2}, {0, 3}, {2, 3}, {1},
                                           {0, 2}, {1, 3}, {0, 1, 2}});
    // i8 at f2: step 0.25, ceiling 31.75.
    const std::vector<double> llrs{0.0, 0.2, 0.0, 0.05, 40.0, -50.0, 31.75, 0.375, 0.625, -2.3, 0.2};
    auto decoder = lane<std::int8_t>(pcm, llrs, 2, ldpc::BpSchedule::Flooding);
    // Nearest codes: 0, 0.8->1, 0, 0.2->1 (a nonzero prior keeps one step),
    // 160->127, -200->-127, 127, 1.5->2 (half to even), 2.5->2 (half to
    // even), -9.2->-9, 0.8->1. Group {0, 1} is already strictly increasing,
    // so nothing moves.
    const std::vector<std::int8_t> expected{0, 1, 0, 1, 127, -127, 127, 2, 2, -9, 1};
    expect(decoder.quantised_priors() == expected, "adversarial nearest codes");
    const qr::QuantizationReport* r = decoder.quantization_report();
    if (!r) {
        expect(false, "adversarial report exists");
        return;
    }
    expect(r->exact_zero == 2, "two exact zeros, inside and outside a group");
    expect(r->zeroed == 0 && near(r->zeroed_max_steps, 0.0), "no nonzero prior zeroed");
    expect(r->clipped == 2, "40 and -50 clip; 31.75 sits exactly at the ceiling");
    expect(r->sign_flipped == 0, "nearest codes flip no sign");
    // Codes {0, 1, 2, 127, -127, -9}: six; 0.05 and 0.2 share 1, 0.2 and 0.2
    // are one value, 0.375 and 0.625 share 2, 40 and 31.75 share 127.
    expect(r->distinct_codes == 6, "six distinct codes");
    expect(r->merged_priors == 6, "0.05/0.2, 0.375/0.625 and 31.75/40 merge");
    expect(near(r->max_abs_error, 0.2), "largest non-clipped error is the lifted 0.05 prior");
    expect(r->route_kind == qr::QuantizationRouteKind::BpRecomputed, "flooding recomputes");
    expect(near(r->ceiling, 31.75) && near(r->step, 0.25), "i8 f2 ceiling and step");
    expect(r->inputs.distinct_priors == 9 && near(r->inputs.max_abs, 50.0) &&
               near(r->inputs.min_abs_nonzero, 0.05),
           "input statistics over signed distinct priors");
    expect(r->transform.degree_one == 127, "degree-one magnitude saturates at the ceiling");
}

void test_setters_follow() {
    const ldpc::PCM pcm = pcm_from_columns(2, {{0}, {0, 1}, {1}});
    auto i8 = lane<std::int8_t>(pcm, {1.0, 2.0, 3.0}, 1);
    i8.set_sticky_posterior(false);
    expect(i8.quantization_report()->route_kind == qr::QuantizationRouteKind::BpInPlace,
           "sticky off reads in place");
    i8.set_sticky_posterior(true);
    expect(i8.quantization_report()->route_kind == qr::QuantizationRouteKind::BpFrozen,
           "sticky on reads frozen");
    auto i16 = lane<std::int16_t>(pcm, {1.0, 2.0, 3.0}, 6);
    i16.set_posterior_mag_max(32767);
    expect(i16.quantization_report()->posterior_codes == 32767, "posterior ceiling code follows");
    auto narrow = ldpc::BpSimdDecoder<std::int16_t>(pcm, {1.0, 2.0, 3.0}, true, 4, 1, 0.0, 1, 8, 1.0,
                                                    ldpc::BpSchedule::SerialHorizontalCheckwise);
    narrow.set_posterior_mag_max(1016);
    const qr::QuantizationReport* r = narrow.quantization_report();
    expect(r->total_bits == 8 && r->magnitude_codes == 127, "quant_mag_bits 8 is an 8-bit format");
    expect(r->posterior_codes == 1016 && near(r->posterior_ceiling, 508.0), "wide accumulator ceiling");
    i16.set_channel_llrs({0.0, 0.0, 0.0});
    expect(i16.quantization_report()->exact_zero == 3 &&
               i16.quantization_report()->posterior_codes == 32767,
           "set_channel recomputes the facts and keeps the configured posterior ceiling");
}

// ---------------------------------------------------------------------------
// 2. the quantiser's refusal
// ---------------------------------------------------------------------------
void test_group_refusal() {
    std::vector<std::vector<int>> columns(300, std::vector<int>{0, 1});
    columns.push_back({2});
    const ldpc::PCM pcm = pcm_from_columns(3, columns);
    std::vector<double> llrs(301, 0.0);
    for (int bit = 0; bit < 300; ++bit) llrs[static_cast<std::size_t>(bit)] = 0.001 * (bit + 1);
    llrs.back() = 1.0;
    bool owner_threw = false, free_threw = false;
    std::string owner_message, free_message;
    try {
        (void)lane<std::int8_t>(pcm, llrs, 2);
    } catch (const std::exception& e) {
        owner_threw = true;
        owner_message = e.what();
    }
    try {
        std::vector<std::int8_t> codes;
        (void)ldpc::BpSimdDecoder<std::int8_t>::quantise_channel_priors(pcm, llrs, 2, 127, 0, 0, codes);
    } catch (const std::exception& e) {
        free_threw = true;
        free_message = e.what();
    }
    expect(owner_threw && free_threw && owner_message == free_message,
           "300 distinct priors in one group are refused at int8, by the owner and the free path alike");
    // The same group fits int16's 65535 codes.
    auto wide = lane<std::int16_t>(pcm, llrs, 6);
    expect(wide.quantization_report()->inputs.max_group_distinct == 300, "the group has 300 priors");
}

// A refused channel row leaves the owner as the last accepted row left it:
// master priors, codes, report and the decode they give.
void test_refused_update_keeps_the_owner() {
    const ldpc::PCM pcm = pcm_from_columns(1, std::vector<std::vector<int>>(128, std::vector<int>{0}));
    auto i8 = lane<std::int8_t>(pcm, std::vector<double>(128, 1.0), 2);
    const std::vector<std::uint8_t> zero{0};
    const std::vector<std::uint8_t> bits = i8.decode(zero);
    const std::vector<double> master = i8.channel_llrs_master();
    const std::vector<std::int8_t> codes = i8.quantised_priors();
    const auto distinct = i8.quantization_report()->inputs.distinct_priors;
    std::vector<double> crowded(128);
    for (int bit = 0; bit < 128; ++bit) crowded[static_cast<std::size_t>(bit)] = -0.001 * (bit + 1);
    bool refused = false;
    try {
        i8.set_channel_llrs(crowded);
    } catch (const std::exception&) {
        refused = true;
    }
    expect(refused, "128 distinct priors in one group are refused at int8");
    expect(i8.channel_llrs_master() == master && i8.quantised_priors() == codes &&
               i8.quantization_report()->inputs.distinct_priors == distinct,
           "a refused int8 row keeps the master priors, codes and report");
    expect(i8.decode(zero) == bits, "a refused int8 row keeps the decode");
    i8.set_channel_llrs(std::vector<double>(128, -1.0));
    expect(i8.channel_llrs_master() == std::vector<double>(128, -1.0),
           "the next accepted int8 row installs");

    auto i16 = lane<std::int16_t>(pcm_from_columns(2, {{0}, {0, 1}, {1}}), {1.0, 2.0, 3.0}, 5);
    refused = false;
    try {
        i16.set_channel_llrs({-1.0, -2.0, std::numeric_limits<double>::quiet_NaN()});
    } catch (const std::exception&) {
        refused = true;
    }
    expect(refused && i16.channel_llrs_master() == std::vector<double>{1.0, 2.0, 3.0} &&
               i16.quantised_priors() == std::vector<std::int16_t>{32, 64, 96},
           "a late non-finite entry leaves every int16 prior");
}

// ---------------------------------------------------------------------------
// 3. the count-independent inputs
// ---------------------------------------------------------------------------
void test_inputs() {
    // Rows: 0 = {0, 1, 2}, 1 = {0, 1, 3}, 2 = {3}. Columns 0 and 1 identical.
    const ldpc::PCM pcm = pcm_from_columns(3, {{0, 1}, {0, 1}, {0}, {1, 2}, {}});
    const std::vector<double> llrs{1.0, -2.0, 4.0, 0.5, 0.0};
    const qr::QuantizationInputs in =
        qr::make_quantization_inputs(pcm.check_count, pcm.bit_count, pcm.csr_ptr, pcm.csr_ind, llrs);
    expect(in.prior_count == 5 && in.exact_zero == 1 && in.distinct_priors == 5, "input counts");
    expect(in.max_col_degree == 2 && in.max_row_degree == 3, "degrees");
    expect((in.col_degree_histogram == std::vector<std::uint64_t>{1, 1, 3}), "column-degree histogram");
    expect(in.max_group_distinct == 2, "the identical pair carries two distinct priors");
    // Column 0: 1 + min(2, 4) [row 0] + min(2, 0.5) [row 1] = 3.5.
    // Column 1: 2 + 1 + 0.5 = 3.5. Column 2: 4 + 1 = 5. Column 3: 0.5 + 1 (row
    // 1) + nothing (row 2 has no other column) = 1.5. Column 4: 0.
    expect(near(in.first_iteration_bound, 5.0), "first-iteration bound");
    // A second graph: rows {0, 1} and {1}.
    const std::vector<double> second{1.0, 7.0};
    const qr::QuantizationInputs other = qr::make_quantization_inputs(
        2, 2, std::vector<int>{0, 2, 3}, std::vector<int>{0, 1, 1}, second);
    const std::vector<double> both{1.0, -2.0, 4.0, 0.5, 0.0, 1.0, 7.0};
    const qr::QuantizationInputs joined = qr::combine_quantization_inputs(in, other, both);
    expect(joined.prior_count == 7 && joined.distinct_priors == 6 && near(joined.max_abs, 7.0),
           "combined population");
    expect(joined.col_degree_histogram.size() == 3 &&
               joined.col_degree_histogram[2] == in.col_degree_histogram[2] + other.col_degree_histogram[2],
           "combined histogram adds");
}

// ---------------------------------------------------------------------------
// 4. the sector local state
// ---------------------------------------------------------------------------
std::shared_ptr<const ldpc::SectorModel> singleton_model() {
    // Sector 0 = detectors {0, 1}, sector 1 = {2, 3}. Every parent's
    // projection is its own group, so MinSum alpha0 is the capped LLR.
    ldpc::SectorModelInput in;
    in.detector_count = 4;
    in.observable_count = 1;
    in.detector_sector = {0, 0, 1, 1};
    const std::vector<std::pair<double, std::vector<int>>> faults{
        {1e-30, {0}}, {0.1, {0, 1}}, {1e-12, {2}}, {0.2, {3}}, {0.3, {2, 3}}};
    in.parent_det_ptr.push_back(0);
    in.parent_obs_ptr.push_back(0);
    for (const auto& [p, dets] : faults) {
        in.parent_det_ind.insert(in.parent_det_ind.end(), dets.begin(), dets.end());
        in.parent_det_ptr.push_back(static_cast<int>(in.parent_det_ind.size()));
        in.parent_obs_ptr.push_back(static_cast<int>(in.parent_obs_ind.size()));
        in.probabilities.push_back(p);
    }
    return std::make_shared<const ldpc::SectorModel>(in);
}

template <typename T>
void test_sector_reports() {
    const auto model = singleton_model();
    const double big = std::log((1.0 - 1e-30) / 1e-30);   // 69.08
    const double mid = std::log((1.0 - 1e-12) / 1e-12);   // 27.63
    for (const auto rule : {ldpc::SectorInterfaceRule::MinSum, ldpc::SectorInterfaceRule::Exact}) {
        for (const double cap : {20.0, 40.0, 80.0}) {
            ldpc::SectorOptions<T> o;
            o.message_precision = ldpc::SerialEnsembleMessagePrecision::Int8;
            o.message_frac_bits = 2;
            o.interface_rule = rule;
            o.llr_cap = static_cast<T>(cap);
            o.repair = ldpc::SectorRepair::None;
            ldpc::SectorDecoder<T> decoder(model, o);
            const qr::SectorQuantizationReport* owner = decoder.quantization_report();
            const qr::SectorQuantizationReport free = ldpc::sector_detail::make_sector_quantization_report<T>(*model, o);
            const std::string label = std::string("sector rule ") + std::to_string(static_cast<int>(rule)) +
                                      " cap " + std::to_string(cap);
            expect(owner != nullptr, label + ": integer local state holds a report");
            if (!owner) continue;
            // The free path equals the owner, record for record.
            for (int s = 0; s < 3; ++s) {
                const qr::QuantizationReport& a = s < 2 ? owner->sectors[static_cast<std::size_t>(s)] : owner->combined;
                const qr::QuantizationReport& b = s < 2 ? free.sectors[static_cast<std::size_t>(s)] : free.combined;
                expect(a.clipped == b.clipped && a.zeroed == b.zeroed && a.distinct_codes == b.distinct_codes &&
                           a.merged_priors == b.merged_priors && a.max_abs_error == b.max_abs_error &&
                           a.inputs.max_abs == b.inputs.max_abs && a.inputs.first_iteration_bound == b.inputs.first_iteration_bound &&
                           a.transform.cap == b.transform.cap && a.wide_route == b.wide_route &&
                           a.interface_rule == b.interface_rule,
                       label + ": free report equals the owner's");
            }
            const qr::QuantizationReport& c = owner->combined;
            const double top = std::min(big, cap);
            // Hand reference on the capped priors: 69.08 and 27.63 against
            // the i8 f2 ceiling 31.75.
            const std::uint64_t clipped = (top > 31.75 ? 1U : 0U) + (std::min(mid, cap) > 31.75 ? 1U : 0U);
            expect(c.clipped == clipped, label + ": clipped priors are the capped ones above 31.75");
            expect(std::fabs(c.inputs.max_abs - top) <= 1e-4 * top, label + ": max |alpha0| is the capped LLR");
            expect(c.route_kind == qr::QuantizationRouteKind::SectorLocal && c.magnitude_codes == 127 &&
                       near(c.ceiling, 31.75),
                   label + ": format and kind");
            expect(c.transform.cap == std::min<long long>(127, std::llround(cap * 4.0)), label + ": cap code");
            const bool wide = rule == ldpc::SectorInterfaceRule::Exact && cap > 60.0;
            expect(c.wide_route == wide, label + ": the wide route is exact above 60 only");
            expect(owner->sectors[0].inputs.prior_count + owner->sectors[1].inputs.prior_count ==
                       c.inputs.prior_count,
                   label + ": the combined view holds both sectors");
            expect(!c.rank_preserving && c.rank.ranked_groups == 0, label + ": nearest-value local state");
        }
    }
    ldpc::SectorOptions<T> flt;
    ldpc::SectorDecoder<T> float_decoder(model, flt);
    expect(float_decoder.quantization_report() == nullptr, "float local state holds no report");
}

}  // namespace

int main() {
    try {
        test_rank_keeps_signs();
        test_adversarial_priors();
        test_setters_follow();
        test_group_refusal();
        test_refused_update_keeps_the_owner();
        test_inputs();
        test_sector_reports<float>();
        test_sector_reports<double>();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: unexpected exception: %s\n", e.what());
        ++failures;
    }
    return finish();
}
