// sector_code_interface.cpp: the interface of the sectors on integer codes (sector_phi_table.hpp) and the kernels that
// visit all groups of a path at once.
//
// The tables phi and its inverse against references written from their formulas; every kernel that reads them against the
// scalar body and those references; the decoders at the largest settings.

#define LDPC_PERSISTENT_TEAM_TESTING 1
#define LDPC_SECTOR_SPLIT_TESTING 1

#include "support/check.hpp"
#include "support/sector_model_input.hpp"

#include "ldpc/decoders/sector/sector_decoder.hpp"
#include "ldpc/decoders/sector/shared/sector_phi.hpp"
#include "ldpc/decoders/sector/shared/sector_projection.hpp"
#include "ldpc/decoders/sector/simd/sector_lanes.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using ldpc::SectorDecoder, ldpc::SectorInterfaceRule, ldpc::SectorModel, ldpc::SectorOptions;
using ldpc_test::expect, ldpc_test::Fault, ldpc_test::batch, ldpc_test::make_input, ldpc_test::random_model;
using ldpc_test::sample, ldpc_test::syndrome_of, ldpc_test::same_bits;

// Check the strict inequality on every evidence code, including equality, the
// jump at a rounded inverse and the case where no code exceeds half the prior.
template <typename Q>
void check_half_prior_limits(const ldpc::SectorModel& model, const ldpc::sector_detail::BasicCodeInterface<Q>& code) {
    for (int s = 0; s < 2; ++s) {
        const auto& g = model.sector(s);
        for (std::size_t a = 0; a < static_cast<std::size_t>(g.columns); ++a) {
            int least = std::numeric_limits<Q>::max();
            for (int k = g.group_parent_ptr[a]; k < g.group_parent_ptr[a + 1]; ++k) {
                const auto j = static_cast<std::size_t>(g.group_parent_ind[static_cast<std::size_t>(k)]);
                least = std::min(least, std::abs(int(code.lambda[j])));
            }
            for (int e = 0; e <= code.table.C; ++e) {
                const bool passes = 2 * code.message_bound[static_cast<std::size_t>(e)] > least;
                if ((-e < code.half_prior_limit[s][a]) != passes)
                    expect(false, "the group screen must equal the strict half-prior test");
            }
        }
    }
}

// The member order the initial threshold reads: each member's own prior and group in the other sector, and in a group
// of positive priors ascending priors. Returns the neighbours whose priors differ under equal rounded exclusions.
template <typename Q>
int check_initial_order(const ldpc::SectorModel& model, const ldpc::sector_detail::BasicCodeInterface<Q>& code) {
    int ties = 0;
    for (int s = 0; s < 2; ++s) {
        const auto& g = model.sector(s);
        for (std::size_t a = 0; a < static_cast<std::size_t>(g.columns); ++a) {
            const auto first = static_cast<std::size_t>(g.group_parent_ptr[a]), last = static_cast<std::size_t>(g.group_parent_ptr[a + 1]);
            bool positive = true, ascending = true;
            for (std::size_t k = first; k < last; ++k) {
                const auto j = static_cast<std::size_t>(code.initial_order[s][k]);
                const int other = model.group_of(1 - s)[j];
                expect(code.initial_prior[s][k] == code.lambda[j] &&
                            code.initial_other[s][k] == (other < 0 ? model.sector(1 - s).columns : other),
                        "the member order holds each member's own prior and other group");
                positive = positive && code.lambda[j] > 0;
                if (k == first) continue;
                ascending = ascending && code.initial_prior[s][k - 1] <= code.initial_prior[s][k];
                ties += code.initial_prior[s][k - 1] != code.initial_prior[s][k] &&
                        code.excl_phi[s][static_cast<std::size_t>(code.initial_order[s][k - 1])] == code.excl_phi[s][j];
            }
            expect(!positive || ascending, "positive priors ascend within a group");
        }
    }
    return ties;
}

// The int16 code interface (SectorPhiTable16). F is the largest scale with (max_group + 1) Phi[1] < 2^31. Phi equals
// phi_ref everywhere; Inv equals inv_ref at both ends of every bucket and on 2.5 million sums (all with
// SECTOR_PROBE_INV16_FULL=1). The tables do not depend on the rounding mode, and fractions outside [5, 8] are refused.
// Every int16 table reads both, and its aggregate and publication follow the rule.
void test_code16_interface() {
    using namespace ldpc;
    using runtime::CpuSimdBackend;
    namespace sd = sector_detail;
    std::mt19937_64 rng(4614);
    const bool full = std::getenv("SECTOR_PROBE_INV16_FULL") != nullptr;
    std::vector<sector_simd::Kernels<std::int16_t>> tables;
    for (const auto cap : {CpuSimdBackend::Scalar, CpuSimdBackend::Avx2, CpuSimdBackend::Avx512, CpuSimdBackend::Neon})
        for (const bool single : {false, true}) {
            const auto fk = single ? sector_simd::select_sector_single_kernels_f32(cap) : sector_simd::select_sector_kernels_f32(cap, 0);
            const auto k = single ? sector_simd::select_sector_single_kernels_i16(fk.isa) : sector_simd::select_sector_kernels_i16(fk.isa);
            if (std::none_of(tables.begin(), tables.end(), [&](const auto& t) { return std::string(t.name) == k.name && t.width == k.width; }))
                tables.push_back(k);
        }
    std::uint64_t scanned = 0, lane_sums = 0;
    for (int f = 5; f <= 8; ++f) for (const double llr_cap : {1.0, 30.0, 60.0}) for (const int group : {2, 31}) {
        const auto q = sd::make_quantization<std::int16_t>(f, llr_cap, 0.0, 1.0, 0.0);
        const auto t = sd::make_sector_phi_table16(f, q.cap, group);
        const std::string at = " f" + std::to_string(f) + " C" + std::to_string(q.cap) + " group" + std::to_string(group);
        const std::int64_t limit = std::int64_t{1} << 31;
        const auto phi1 = [&](int F) {
            return static_cast<std::int64_t>(std::nearbyint(std::ldexp(sd::phi_of<double>(std::ldexp(1.0, -f)), F)));
        };
        expect((group + 1) * phi1(t.F) < limit && (group + 1) * phi1(t.F + 1) >= limit && t.B == f &&
                t.domain == group * static_cast<std::int64_t>(t.phi[1]), "the int16 Phi scale is the largest that fits" + at);
        int phi_wrong = 0;
        for (int k = 0; k <= q.cap; ++k) phi_wrong += t.phi[static_cast<std::size_t>(k)] != (k ? sd::SectorPhiTable::phi_ref(k, f, t.F) : 0U);
        expect(phi_wrong == 0, "the int16 Phi equals phi_ref" + at);
        int reach_wrong = 0;
        for (int m = 1; m <= q.cap; ++m) {
            const std::int32_t sum = t.reach[static_cast<std::size_t>(m)];
            reach_wrong += t.inv(sum) < m || (sum < t.domain && t.inv(sum + 1) >= m);
        }
        expect(reach_wrong == 0, "the int16 reach is the largest sum with that Inv" + at);
        // the sums: both ends of every bucket, its step and the step - 1, and random sums
        std::vector<std::int32_t> sums;
        for (std::size_t b = 0; b < t.inv_entry.size() / 2U; ++b) {
            std::int64_t lo = static_cast<std::int64_t>(b), hi = lo;
            if (lo >= (1 << f)) {
                const int e = static_cast<int>(lo >> f) + f - 1;
                lo = static_cast<std::int64_t>((1 << f) + (static_cast<int>(b) & ((1 << f) - 1))) << (e - f);
                hi = lo + (std::int64_t{1} << (e - f)) - 1;
            }
            for (const std::int64_t x : {lo, std::min<std::int64_t>(hi, t.domain), std::int64_t{t.inv_entry[2U * b + 1U]}, std::int64_t{t.inv_entry[2U * b + 1U]} - 1})
                if (x >= 0 && x <= t.domain) sums.push_back(static_cast<std::int32_t>(x));
        }
        std::uniform_int_distribution<std::int32_t> any(0, t.domain);
        const int random = llr_cap == 30.0 && group == 31 ? 2'500'000 : 50'000;
        for (int i = 0; i < random; ++i) sums.push_back(any(rng));
        int inv_wrong = 0, above_cap = 0;
        for (const std::int32_t x : sums) {
            const auto s = static_cast<std::uint32_t>(x);
            const auto word = t.inv_word.at(static_cast<std::size_t>(t.bucket(s)));
            const int shift = std::max(0, 31 - std::countl_zero(s) - f);
            const int expected = t.inv_ref(x);
            inv_wrong += t.inv(x) != expected || word < s || ((word - s) >> shift) != static_cast<std::uint32_t>(expected);
            above_cap += t.inv(x) > q.cap;
        }
        expect(above_cap == 0 && t.phi.size() == static_cast<std::size_t>(q.cap) + 1U,
                "the int16 Inv never exceeds the cap code and Phi covers every code up to it" + at);
        if (full && llr_cap == 30.0 && group == 31)
            for (std::int64_t x = 0; x <= t.domain; ++x, ++scanned)
                inv_wrong += t.inv(static_cast<std::int32_t>(x)) != t.inv_ref(static_cast<std::int32_t>(x));
        expect(inv_wrong == 0, "both int16 inverse tables equal inv_ref on every bucket end and sampled sum" + at);
        // Every int16 table's reads: Inv through the cycle-0 publication of groups of two, Phi through the extrinsic's
        // prefix rows.
        const std::int32_t phi_cap = static_cast<std::int32_t>(t.phi[1]);
        for (const auto& k : tables) {
            const auto W = static_cast<std::size_t>(k.width);
            const int groups = 256;
            std::vector<int> ptr(groups + 1), ind(2 * groups);
            for (int g = 0; g <= groups; ++g) ptr[static_cast<std::size_t>(g)] = 2 * g;
            for (int j = 0; j < 2 * groups; ++j) ind[static_cast<std::size_t>(j)] = j;
            std::vector<std::int32_t> excl(2 * groups), prefix(2 * W), cavity_phi(2 * W);
            std::vector<std::uint8_t> negative(2 * groups, 0U);
            std::vector<std::int16_t> evidence(groups * W), out(2 * groups * W), cavity(2 * W), lambda(2, 0), other(2 * W), alpha(W);
            for (std::size_t i = 0; i < evidence.size(); ++i) evidence[i] = static_cast<std::int16_t>(i % W % 2U ? 1 : q.cap);
            sector_simd::GroupArgs<std::int16_t> a;
            a.columns = groups; a.group_parent_ptr = ptr.data(); a.group_parent_ind = ind.data(); a.evidence = evidence.data();
            a.out = out.data(); a.cap = static_cast<std::int16_t>(q.cap); a.table = &t; a.excl_phi = excl.data();
            a.excl_neg = negative.data(); a.cavity = cavity.data(); a.prefix = prefix.data(); a.cavity_phi = cavity_phi.data();
            a.lambda = lambda.data(); a.other = other.data(); a.alpha = alpha.data();
            int wrong = 0;
            for (std::size_t first = 0; first < sums.size(); first += excl.size()) {
                for (std::size_t j = 0; j < excl.size(); ++j)
                    excl[j] = std::min(sums[std::min(first + j, sums.size() - 1)], t.domain - phi_cap);
                k.code_extrinsic_initial(a);
                for (std::size_t i = 0; i < out.size(); ++i)
                    wrong += out[i] != t.inv_ref(excl[i / W] + static_cast<std::int32_t>(t.phi[i % W % 2U ? 1U : static_cast<std::size_t>(q.cap)]));
                lane_sums += out.size();
            }
            // Repeated exclusions keep each member's sign and zero flag, through every shot width.
            for (int g = 0; g < groups; ++g) {
                const auto j = 2U * static_cast<std::size_t>(g);
                excl[j] = std::min(sums[(17U * static_cast<std::size_t>(g)) % sums.size()], t.domain - phi_cap);
                excl[j + 1U] = excl[j];
                negative[j + 1U] = static_cast<std::uint8_t>(1 + g % 3);
            }
            for (std::size_t i = 0; i < evidence.size(); i += 5U) evidence[i] = 0;
            k.code_extrinsic_initial(a);
            for (std::size_t i = 0; i < out.size(); ++i) {
                const auto j = i / W;
                const int e = evidence[(j / 2U) * W + i % W];
                int expected = t.inv_ref(excl[j] + static_cast<std::int32_t>(t.phi[static_cast<std::size_t>(e)]));
                if (negative[j] & 1U) expected = -expected;
                if (e == 0 || (negative[j] & 2U)) expected = 0;
                wrong += out[i] != expected;
            }
            a.columns = 1;
            for (int first = -q.cap; first <= q.cap; first += k.width) {
                for (std::size_t l = 0; l < W; ++l) other[l] = static_cast<std::int16_t>(std::min<int>(first + static_cast<int>(l), q.cap));
                k.code_aggregate(a);
                k.code_extrinsic(a);
                for (std::size_t l = 0; l < W; ++l) wrong += prefix[W + l] != static_cast<std::int32_t>(t.phi[static_cast<std::size_t>(std::abs(cavity[l]))]);
            }
            expect(wrong == 0, "the " + std::string(k.name) + " w" + std::to_string(W) + " int16 Phi and Inv equal their definitions" + at);
        }
    }
    for (const int mode : {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
        const auto near = sd::make_sector_phi_table16(6, 1920, 31);
        std::fesetround(mode);
        const auto t = sd::make_sector_phi_table16(6, 1920, 31);
        const bool restored = std::fegetround() == mode;
        std::fesetround(FE_TONEAREST);
        expect(restored && t.F == near.F && t.phi == near.phi && t.inv_entry == near.inv_entry && t.inv_word == near.inv_word,
                "the int16 tables are the nearest-even tables under every rounding mode");
    }
    for (const int f : {4, 9}) {
        bool refused = false;
        try { (void)sd::make_sector_phi_table16(f, 100, 2); } catch (const std::exception&) { refused = true; }
        expect(refused, "the int16 interface table refuses message_frac_bits " + std::to_string(f));
    }
    // an int16 code aggregate and publication against the rule on phi_ref / inv_ref
    const auto input = random_model(rng, 10, 34, 2, false);
    const SectorModel model(input);
    const SectorGraph& g = model.sector(0);
    const int N = model.parent_count();
    for (int f = 5; f <= 8; ++f) {
        const auto q = sd::make_quantization<std::int16_t>(f, 30.0, 0.0, 1.0, 0.0);
        const auto code = sd::make_sector_code_interface(model, q, false);
        check_half_prior_limits(model, code);
        check_initial_order(model, code);
        const auto& t = code.table;
        const int C = q.cap;
        for (const auto& kk : tables) {
            const auto W = static_cast<std::size_t>(kk.width);
            const auto draw = [&] { const int r = static_cast<int>(rng() % 7U); return r < 2 ? 0 : static_cast<int>(rng() % static_cast<unsigned>(2 * C + 1)) - C; };
            std::vector<std::int16_t> other(static_cast<std::size_t>(N) * W), cavity(other.size()), out(other.size()),
                evidence(static_cast<std::size_t>(g.columns) * W), alpha(evidence.size());
            std::vector<std::int32_t> prefix(static_cast<std::size_t>(model.census().max_group_size) * W), cavity_phi(other.size());
            for (auto& value : other) value = static_cast<std::int16_t>(draw());
            for (auto& value : evidence) value = static_cast<std::int16_t>(draw());
            sector_simd::GroupArgs<std::int16_t> a;
            a.columns = g.columns; a.group_parent_ptr = g.group_parent_ptr.data(); a.group_parent_ind = g.group_parent_ind.data();
            a.cavity = cavity.data(); a.lambda = code.lambda.data(); a.other = other.data(); a.alpha = alpha.data();
            a.evidence = evidence.data(); a.out = out.data(); a.cap = static_cast<std::int16_t>(C); a.table = &t; a.prefix = prefix.data();
            a.cavity_phi = cavity_phi.data();
            kk.code_aggregate(a);
            kk.code_extrinsic(a);
            bool ok = true;
            for (int c = 0; c < g.columns; ++c) for (std::size_t l = 0; l < W; ++l) {
                const int k0 = g.group_parent_ptr[static_cast<std::size_t>(c)], k1 = g.group_parent_ptr[static_cast<std::size_t>(c) + 1];
                const auto m = [&](int i) { const auto j = static_cast<std::size_t>(g.group_parent_ind[static_cast<std::size_t>(i)]);
                    return std::clamp(code.lambda[j] + other[j * W + l], -C, C); };
                const int E = evidence[static_cast<std::size_t>(c) * W + l];
                const auto rule = [&](int skip, bool with_e) {
                    std::int64_t sum = with_e && E != 0 ? sd::SectorPhiTable::phi_ref(std::abs(E), f, t.F) : 0;
                    bool strict = with_e && E < 0, zero = with_e && E == 0;
                    int zeros = 0;
                    for (int i = k0; i < k1; ++i) if (i != skip) {
                        sum += m(i) ? sd::SectorPhiTable::phi_ref(std::abs(m(i)), f, t.F) : 0; zeros += m(i) == 0; strict ^= m(i) < 0;
                    }
                    return zeros || zero ? 0 : strict ? -t.inv_ref(static_cast<std::int32_t>(sum)) : t.inv_ref(static_cast<std::int32_t>(sum));
                };
                ok &= alpha[static_cast<std::size_t>(c) * W + l] == (k1 - k0 == 1 ? m(k0) : rule(-1, false));
                for (int i = k0; i < k1; ++i)
                    ok &= out[static_cast<std::size_t>(g.group_parent_ind[static_cast<std::size_t>(i)]) * W + l] == (k1 - k0 == 1 ? E : rule(i, true));
            }
            expect(ok, "the " + std::string(kk.name) + " int16 code aggregate and publication equal the rule on phi_ref / inv_ref f" + std::to_string(f));
        }
    }
    std::cout << "  int16 code tables: " << tables.size() << " int16 tables, " << lane_sums << " lane sums"
              << (full ? ", full Inv scans " + std::to_string(scanned) + " sums" : std::string()) << "\n";
}

// The int8 code interface (sector_phi_table.hpp). F is the largest scale with Phi[1] <= 65535; Phi is rounded from a
// long-double phi, Inv follows its definition on every reachable sum, and four fraction bits are refused. Every int8
// table against references written from the formulas. Decoders at the extreme settings keep the scalar payload and
// prove every valid shot.
void test_code_interface() {
    using namespace ldpc;
    const auto phi_ld = [](long double x) {
        if (x < 1.0L) return -std::log(std::tanh(x / 2.0L));
        const long double e = std::exp(-x);
        return std::log1p(e) - std::log1p(-e);
    };
    for (int f = 0; f <= 3; ++f) for (const double cap : {1.0, 30.0, 60.0}) for (const int group : {2, 31}) {
        const auto q = sector_detail::make_quantization<std::int8_t>(f, cap, 0.0, 1.0, 0.0);
        const auto t = sector_detail::make_sector_phi_table(f, q.cap, group);
        const std::string at = " f" + std::to_string(f) + " cap" + std::to_string(cap) + " group" + std::to_string(group);
        expect(sector_detail::SectorPhiTable::phi_ref(1, f, t.F) <= 65535U &&
                sector_detail::SectorPhiTable::phi_ref(1, f, t.F + 1) > 65535U && t.F == (f ? (f == 1 ? 15 : 14) : 16) &&
                t.domain == group * t.phi[1], "the Phi scale F is the largest with Phi[1] <= 65535" + at);
        int phi_wrong = 0, inv_wrong = 0;
        for (int k = 1; k < 128; ++k)
            phi_wrong += t.phi[k] != std::nearbyint(std::ldexp(phi_ld(std::ldexp(static_cast<long double>(k), -f)), t.F));
        for (std::int32_t sum = 0; sum <= t.domain; ++sum) inv_wrong += t.inv(sum) != t.inv_ref(sum);
        expect(phi_wrong == 0 && inv_wrong == 0, "Phi and Inv equal their definitions on every reachable sum" + at);
    }
    // The builder runs in round-to-nearest-even whatever the caller's rounding mode, and restores the mode.
    for (int f = 0; f <= 3; ++f) for (const int cap_code : {1, 127}) for (const int group : {31, 512}) {
        const auto near = sector_detail::make_sector_phi_table(f, cap_code, group);
        bool same = true;
        for (const int mode : {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
            std::fesetround(mode);
            const auto t = sector_detail::make_sector_phi_table(f, cap_code, group);
            same &= std::fegetround() == mode;
            std::fesetround(FE_TONEAREST);
            same &= t.F == near.F && t.C == near.C && t.domain == near.domain && t.packed == near.packed &&
                    std::memcmp(t.phi, near.phi, sizeof t.phi) == 0 && std::memcmp(t.inv_base, near.inv_base, sizeof t.inv_base) == 0 &&
                    std::memcmp(t.inv_step, near.inv_step, sizeof t.inv_step) == 0 &&
                    std::memcmp(t.inv_packed, near.inv_packed, sizeof t.inv_packed) == 0;
        }
        expect(same, "the i8 interface tables are the nearest-even tables under every rounding mode f" + std::to_string(f) +
                " cap" + std::to_string(cap_code) + " group" + std::to_string(group));
    }
    bool refused = false;
    try { (void)sector_detail::make_sector_phi_table(4, 127, 2); } catch (const std::exception&) { refused = true; }
    expect(refused, "the i8 interface table refuses message_frac_bits = 4");
    // The group bound: the publication's suffix of the evidence and every member, (group + 1) Phi[1], fits int32.
    for (int f = 0; f <= 3; ++f) {
        const int phi1 = sector_detail::make_sector_phi_table(f, 127, 2).phi[1];
        const int widest = std::numeric_limits<std::int32_t>::max() / phi1 - 1;
        bool admitted = true, beyond = false;
        try { (void)sector_detail::make_sector_phi_table(f, 127, widest); } catch (const std::exception&) { admitted = false; }
        try { (void)sector_detail::make_sector_phi_table(f, 127, widest + 1); } catch (const std::exception&) { beyond = true; }
        expect(admitted && beyond, "the i8 interface table admits exactly the groups whose suffix fits int32 f" + std::to_string(f));
    }
    // Phi and Inv of every int8 table: Phi on every magnitude through the prefix of a group of two, Inv on every sum
    // through the cycle-0 publication. A table is packed where its domain is below 2^24 - 1; group 512 is past that
    // bound and reads the two arrays.
    {
        std::vector<sector_simd::Kernels<std::int8_t>> tables;
        for (const auto cap : {runtime::CpuSimdBackend::Avx2, runtime::CpuSimdBackend::Avx512}) {
            const auto kk = sector_simd::select_sector_kernels_i8(sector_simd::select_sector_kernels_f32(cap, 0).isa);
            if (tables.empty() || std::string(tables.back().name) != kk.name) tables.push_back(kk);
        }
        constexpr int groups = 1 << 15;
        std::vector<int> ptr(groups + 1), ind(2 * groups);
        for (int g = 0; g <= groups; ++g) ptr[static_cast<std::size_t>(g)] = 2 * g;
        for (int j = 0; j < 2 * groups; ++j) ind[static_cast<std::size_t>(j)] = j;
        std::vector<std::int32_t> excl(2 * groups);
        std::vector<std::uint8_t> negative(2 * groups, 0U);
        for (int f = 0; f <= 3; ++f) {
            const auto t127 = sector_detail::make_sector_phi_table(f, 127, 2);
            const bool wide = tables.back().width > 1;
            std::vector<std::uint8_t> ref(static_cast<std::size_t>((wide ? 512 : 31) * t127.phi[1]) + 1);
            for (std::size_t s = 0; s < ref.size(); ++s) ref[s] = static_cast<std::uint8_t>(t127.inv_ref(static_cast<std::int32_t>(s)));
            for (const auto& k : tables) {
                const auto W = static_cast<std::size_t>(k.width);
                std::vector<std::int8_t> evidence(groups * W, 127), out(2 * groups * W), cavity(2 * W), lambda(2, 0), other(2 * W), alpha(W);
                std::vector<std::int32_t> prefix(2 * W), cavity_phi(2 * W);
                sector_simd::GroupArgs<std::int8_t> a;
                a.columns = 1; a.group_parent_ptr = ptr.data(); a.group_parent_ind = ind.data(); a.cavity = cavity.data();
                a.evidence = evidence.data(); a.out = out.data(); a.cap = 127; a.table = &t127; a.prefix = prefix.data();
                a.cavity_phi = cavity_phi.data(); a.lambda = lambda.data(); a.other = other.data(); a.alpha = alpha.data();
                int phi_wrong = 0;
                for (int first = -127; first <= 127; first += k.width) {
                    for (std::size_t l = 0; l < W; ++l) other[l] = static_cast<std::int8_t>(std::min(first + static_cast<int>(l), 127));
                    k.code_aggregate(a);
                    k.code_extrinsic(a);
                    for (std::size_t l = 0; l < W; ++l) phi_wrong += prefix[W + l] != t127.phi[std::abs(cavity[l])];
                }
                expect(phi_wrong == 0, "the " + std::string(k.name) + " Phi equals the table on every magnitude f" + std::to_string(f));
                for (const double cap : {1.0, 30.0, 60.0}) {
                    const auto q = sector_detail::make_quantization<std::int8_t>(f, cap, 0.0, 1.0, 0.0);
                    for (const int group : {2, 31, 256, (0xFFFFFF - 1) / t127.phi[1], 512}) {
                        const auto t = sector_detail::make_sector_phi_table(f, q.cap, group);
                        const std::string at = " f" + std::to_string(f) + " cap" + std::to_string(cap) + " group" + std::to_string(group);
                        int words_wrong = 0;
                        for (int b = 0; t.packed && b < sector_detail::SectorPhiTable::kBuckets; ++b) {
                            const auto step = t.inv_step[b] == std::numeric_limits<std::int32_t>::max() ? 0xFFFFFFU : static_cast<std::uint32_t>(t.inv_step[b]);
                            words_wrong += t.inv_packed[b] != (step << 8 | std::uint32_t{t.inv_base[b]});
                        }
                        expect(t.packed == (t.domain < 0xFFFFFF) && t.packed == (group < 512) && words_wrong == 0,
                                "the i8 Inv table packs below 2^24 - 1 and every packed word is step << 8 | base" + at);
                        if (group > 31 && W == 1) continue;
                        a.columns = groups; a.cap = q.cap; a.table = &t; a.excl_phi = excl.data(); a.excl_neg = negative.data();
                        // exclusions in [lo, hi]; with `lanes`, lane l's evidence is 1 + l, so its sum is the
                        // exclusion plus Phi[1 + l] and neighbouring lanes read different sums
                        const auto iteration = [&](std::int32_t lo, std::int32_t hi, bool lanes) {
                            for (std::size_t i = 0; i < evidence.size(); ++i)
                                evidence[i] = static_cast<std::int8_t>(lanes ? 1 + static_cast<int>(i % W) : 127);
                            int wrong = 0;
                            for (std::int32_t first = lo; first <= hi; first += 2 * groups) {
                                for (int j = 0; j < 2 * groups; ++j) excl[static_cast<std::size_t>(j)] = std::min(first + j, hi);
                                k.code_extrinsic_initial(a);
                                for (std::size_t i = 0; i < out.size(); ++i) {
                                    const int offset = lanes ? t.phi[1 + i % W] : 0;
                                    wrong += out[i] != std::min<int>(ref[static_cast<std::size_t>(excl[i / W] + offset)], q.cap);
                                }
                            }
                            return wrong;
                        };
                        // every lane reads every sum in [0, domain]: [Phi[1 + l], domain - Phi[1] + Phi[1 + l]] with
                        // distinct lanes, the two ends of width Phi[1] with uniform lanes
                        std::feclearexcept(FE_INEXACT);
                        const int wrong = iteration(0, t.domain - t.phi[1], true) + iteration(0, t.phi[1] - 1, false) +
                                          iteration(t.domain - t.phi[1] + 1, t.domain, false);
                        expect(t.phi[127] == 0 && wrong == 0, "the " + std::string(k.name) + " Inv equals its definition on every reachable sum" + at);
                        expect(!std::fetestexcept(FE_INEXACT), "the " + std::string(k.name) + " Inv raises no inexact flag" + at);
                    }
                }
            }
        }
    }

    std::mt19937_64 rng(4242);
    const auto input = random_model(rng, 10, 34, 2, false);
    const SectorModel model(input);
    const SectorGraph& g = model.sector(0);
    const int N = model.parent_count();
    // One group whose priors are so large that their Phi rounds alike, listed from the largest prior down.
    const SectorModel flat(make_input({{1e-9, {0, 1}, {}}, {1e-8, {0, 3}, {}}, {1e-7, {0, 1, 3}, {0}}, {1e-6, {0}, {}}},
                                      {0, 1, 0, 1}, 1));
    int ties = 0;
    for (int f = 0; f <= 3; ++f) for (const bool minsum : {false, true}) {
        const auto q = sector_detail::make_quantization<std::int8_t>(f, f == 3 ? 60.0 : 30.0, 0.0, 1.0, 0.0);
        const auto code = sector_detail::make_sector_code_interface(model, q, minsum);
        if (!minsum) check_half_prior_limits(model, code);
        if (!minsum) check_initial_order(model, code);
        if (!minsum) ties += check_initial_order(flat, sector_detail::make_sector_code_interface(flat, q, false));
        const auto& t = code.table;
        const int C = q.cap;
        for (const auto cap : {runtime::CpuSimdBackend::Scalar, runtime::CpuSimdBackend::Avx2, runtime::CpuSimdBackend::Avx512}) {
            const auto kk = sector_simd::select_sector_kernels_i8(sector_simd::select_sector_kernels_f32(cap, 0).isa);
            const auto W = static_cast<std::size_t>(kk.width);
            const std::string at = " w" + std::to_string(W) + " f" + std::to_string(f) + (minsum ? " minsum" : " exact");
            const auto draw = [&] { const int r = static_cast<int>(rng() % 7U); return r < 2 ? 0 : static_cast<int>(rng() % static_cast<unsigned>(2 * C + 1)) - C; };
            std::vector<std::int8_t> other(static_cast<std::size_t>(N) * W), cavity(other.size()), out(other.size()),
                evidence(static_cast<std::size_t>(g.columns) * W), alpha(evidence.size()), zero(other.size(), 0);
            std::vector<std::int32_t> prefix(static_cast<std::size_t>(model.census().max_group_size) * W), cavity_phi(other.size());
            for (auto& value : other) value = static_cast<std::int8_t>(draw());
            for (auto& value : evidence) value = static_cast<std::int8_t>(draw());
            sector_simd::GroupArgs<std::int8_t> a;
            a.columns = g.columns; a.group_parent_ptr = g.group_parent_ptr.data(); a.group_parent_ind = g.group_parent_ind.data();
            a.cavity = cavity.data(); a.lambda = code.lambda.data(); a.other = other.data(); a.alpha = alpha.data();
            a.evidence = evidence.data(); a.out = out.data(); a.cap = q.cap; a.table = &t; a.prefix = prefix.data();
            a.cavity_phi = cavity_phi.data(); a.excl_mag = code.excl_mag[0].data(); a.excl_phi = code.excl_phi[0].data(); a.excl_neg = code.negative[0].data();
            (minsum ? kk.minsum_aggregate : kk.code_aggregate)(a);
            (minsum ? kk.minsum_extrinsic : kk.code_extrinsic)(a);
            bool aggregate_ok = true, publish_ok = true;
            for (int c = 0; c < g.columns; ++c) for (std::size_t l = 0; l < W; ++l) {
                const int k0 = g.group_parent_ptr[static_cast<std::size_t>(c)], k1 = g.group_parent_ptr[static_cast<std::size_t>(c) + 1];
                const auto m = [&](int i) { const auto j = static_cast<std::size_t>(g.group_parent_ind[static_cast<std::size_t>(i)]);
                    return std::clamp(code.lambda[j] + other[j * W + l], -C, C); };
                const int E = evidence[static_cast<std::size_t>(c) * W + l];
                // the aggregate over every member, the publication of j over the others and E
                const auto rule = [&](int skip, int extra, bool with_extra) {
                    int sum = with_extra ? t.phi[std::abs(extra)] : 0, low = with_extra ? std::abs(extra) : 127, zeros = 0;
                    bool strict = with_extra && extra < 0, nonpos = with_extra && extra <= 0;
                    for (int i = k0; i < k1; ++i) if (i != skip) {
                        sum += t.phi[std::abs(m(i))]; low = std::min(low, std::abs(m(i))); zeros += m(i) == 0;
                        strict ^= m(i) < 0; nonpos ^= m(i) <= 0;
                    }
                    if (minsum) return nonpos ? -std::min(low, C) : std::min(low, C);
                    return zeros || (with_extra && extra == 0) ? 0 : strict ? -t.inv_ref(sum) : t.inv_ref(sum);
                };
                for (int i = k0; i < k1; ++i)
                    aggregate_ok &= cavity[static_cast<std::size_t>(g.group_parent_ind[static_cast<std::size_t>(i)]) * W + l] == m(i);
                aggregate_ok &= alpha[static_cast<std::size_t>(c) * W + l] == (k1 - k0 == 1 && !minsum ? m(k0) : rule(-1, 0, false));
                for (int i = k0; i < k1; ++i)
                    publish_ok &= out[static_cast<std::size_t>(g.group_parent_ind[static_cast<std::size_t>(i)]) * W + l] ==
                        (k1 - k0 == 1 && !minsum ? E : rule(i, E, true));
            }
            expect(aggregate_ok, "i8 interface aggregate equals the rule's reference" + at);
            expect(publish_ok, "i8 interface publication equals the rule's reference" + at);
            // cycle 0: the construction tables equal the general rule on lambda_q
            const auto general = out;
            a.other = zero.data();
            (minsum ? kk.minsum_aggregate : kk.code_aggregate)(a);
            (minsum ? kk.minsum_extrinsic : kk.code_extrinsic)(a);
            const auto expected = out;
            (minsum ? kk.minsum_extrinsic_initial : kk.code_extrinsic_initial)(a);
            const bool initial_ok = out == expected;
            expect(initial_ok && general != expected, "i8 interface cycle-0 tables equal the rule on lambda_q" + at);
            // evidence codes and beliefs
            const auto& lg = model.local_graph(0);
            std::vector<std::int8_t> messages(static_cast<std::size_t>(lg.edge_count) * W);
            for (auto& value : messages) value = static_cast<std::int8_t>(draw());
            sector_simd::CodeEvidenceArgs<std::int8_t> ea;
            ea.columns = g.columns; ea.messages = messages.data(); ea.csc_ptr = lg.csc_ptr.data(); ea.csc_edge = lg.csc_edge.data();
            ea.evidence = evidence.data(); ea.cap = q.cap;
            kk.export_codes(ea);
            std::vector<std::uint16_t> mask(static_cast<std::size_t>(N));
            sector_simd::ParentArgs<std::int8_t> pa;
            pa.parents = N; pa.lambda = code.lambda.data(); pa.n_x = other.data(); pa.n_z = general.data(); pa.mask = mask.data();
            kk.belief_hard(pa);
            bool export_ok = true;
            for (int c = 0; c < g.columns; ++c) for (std::size_t l = 0; l < W; ++l) {
                int sum = 0;
                for (int e = lg.csc_ptr[static_cast<std::size_t>(c)]; e < lg.csc_ptr[static_cast<std::size_t>(c) + 1]; ++e)
                    sum += messages[static_cast<std::size_t>(lg.csc_edge[static_cast<std::size_t>(e)]) * W + l];
                export_ok &= evidence[static_cast<std::size_t>(c) * W + l] == std::clamp(sum, -C, C);
            }
            for (int j = 0; j < N; ++j) for (std::size_t l = 0; l < W; ++l) {
                const std::size_t o = static_cast<std::size_t>(j) * W + l;
                export_ok &= ((mask[static_cast<std::size_t>(j)] >> l) & 1U) == (code.lambda[static_cast<std::size_t>(j)] + other[o] + general[o] < 0 ? 1U : 0U);
            }
            expect(export_ok, "i8 interface evidence codes and beliefs equal their sums" + at);
        }
    }
    expect(ties > 0, "unequal priors share a rounded exclusion in some group");

    for (const double p : {0.4999999, 0.5, 1e-12, 0.9}) for (const double cap : {1.0, 30.0, 60.0})
    for (int f = 0; f <= 3; ++f) for (const auto rule : {SectorInterfaceRule::Exact, SectorInterfaceRule::MinSum}) {
        std::vector<Fault> faults{{p, {0, 1}, {0}}, {p, {0, 2}, {}}, {p, {1, 3}, {}}, {p, {2, 3}, {0}}, {p, {0}, {}}, {p, {3}, {}},
                                  {p, {0, 1, 2}, {}}, {p, {1}, {}}};
        const auto in = make_input(faults, {0, 1, 0, 1}, 1);
        const auto extreme = std::make_shared<const SectorModel>(in);
        SectorOptions<float> o;
        o.message_precision = SerialEnsembleMessagePrecision::Int8; o.message_frac_bits = f; o.llr_cap = static_cast<float>(cap);
        o.interface_rule = rule; o.paths = 2; o.passes = 5; o.backend_cap = runtime::CpuSimdBackend::Scalar;
        SectorDecoder<float> oracle(extreme, o);
        o.backend_cap = runtime::CpuSimdBackend::Avx512;
        SectorDecoder<float> lanes(extreme, o);
        std::vector<std::vector<std::uint8_t>> shots;
        for (unsigned target = 0; target < 16; ++target)
            shots.push_back({static_cast<std::uint8_t>(target & 1U), static_cast<std::uint8_t>((target >> 1) & 1U),
                             static_cast<std::uint8_t>((target >> 2) & 1U), static_cast<std::uint8_t>((target >> 3) & 1U)});
        std::vector<std::uint8_t> routes, lane_routes;
        const auto expected = batch(oracle, shots, 1, &routes, false);
        expect(batch(lanes, shots, 3, &lane_routes, false) == expected && lane_routes == routes,
                "i8 interface extremes keep the scalar payload on the lanes");
        for (const auto& shot : shots) {
            const auto bits = lanes.decode(shot);
            if (lanes.last_result().valid) expect(syndrome_of(in, bits) == shot, "i8 interface extremes prove every valid shot");
        }
    }
}

// The width-1 entries over all groups against the scalar body, flushed and unflushed: parents, alpha and cached phi
// bit for bit. Full chunks of 16 lanes, partial ones of 1 to 15, groups of one, and class counts that differ inside a
// chunk; also the least cavity and the extrinsic of listed chunks.
void test_exact_group_lanes() {
    using ldpc::runtime::CpuSimdBackend;
    namespace ss = ldpc::sector_simd;
    namespace sd = ldpc::sector_detail;
    const float cap = 30.0f, inf = std::numeric_limits<float>::infinity(), sentinel = -7.5f;
    const ss::Kernels<float> scalar = ss::select_sector_kernels_f32(CpuSimdBackend::Scalar, 1);
    std::mt19937_64 rng(4608);
    std::uniform_real_distribution<float> any(-40.0f, 40.0f), coefficient(1e-3f, 6.0f);
    const auto draw = [&]() -> float {
        switch (rng() % 12) {
            case 0: return 0.0f;
            case 1: return -0.0f;
            case 2: return (rng() & 1) ? 1e-40f : -1e-40f;
            case 3: return (rng() & 1) ? cap : -cap;
            case 4: return (rng() & 1) ? 41.0f : -41.0f;
            case 5: return (rng() & 1) ? 1e-6f : -1e-6f;
            default: return any(rng);
        }
    };
    const auto same = [](const std::vector<float>& x, const std::vector<float>& y) {
        if (x.size() != y.size()) return false;
        for (std::size_t i = 0; i < x.size(); ++i)
            if (!same_bits(x[i], y[i])) return false;
        return true;
    };
    int tables = 0;
    std::uint64_t compared = 0;
    for (const auto isa : {CpuSimdBackend::Avx2, CpuSimdBackend::Avx512}) {
        const ss::Kernels<float> k = ss::select_sector_single_kernels_f32(isa);
        if (k.group_bucket_lanes == 0 || (tables && k.isa == CpuSimdBackend::Avx2)) continue;
        ++tables;
        for (int rep = 0; rep < 16; ++rep) {
            // groups of degrees 1..9, 13, 17 and 31: 48 or 49 of one degree now and then (full chunks and a
            // remainder of one), otherwise 1..40 (partial chunks of every size); parents shuffled
            std::vector<int> degrees;
            for (int d : {1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 17, 31}) {
                const int n = rep % 4 == 0 && d == 2 + rep % 7 ? 48 + rep % 2 : 1 + static_cast<int>(rng() % 40);
                for (int i = 0; i < n; ++i) degrees.push_back(d);
            }
            std::shuffle(degrees.begin(), degrees.end(), rng);
            const int G = static_cast<int>(degrees.size());
            std::vector<int> ptr{0}, ind;
            for (int d : degrees) {
                for (int i = 0; i < d; ++i) ind.push_back(static_cast<int>(ind.size()));
                ptr.push_back(static_cast<int>(ind.size()));
            }
            std::shuffle(ind.begin(), ind.end(), rng);
            const std::size_t N = ind.size();
            std::vector<float> phi(N), cavity(N), evidence(static_cast<std::size_t>(G));
            std::vector<std::uint8_t> neg(N);
            std::vector<double> lambda(N);
            for (int g = 0; g < G; ++g) {
                const float base = coefficient(rng), other = coefficient(rng);
                const int pattern = static_cast<int>(rng() % 6);
                for (int q = ptr[static_cast<std::size_t>(g)]; q < ptr[static_cast<std::size_t>(g) + 1]; ++q) {
                    const int i = q - ptr[static_cast<std::size_t>(g)];
                    float c = base;
                    switch (pattern) {
                        case 0: break;                                                       // one class
                        case 1: c = i % 3 == 1 ? other : base; break;                        // two classes
                        case 2: c = i % 2 ? std::nextafter(base, inf) : base; break;         // one ulp apart
                        case 3: c = i == 0 ? inf : i % 2 ? base : 0.0f; break;               // +inf, zero
                        case 4: c = i % 2 ? 1e-40f : base; break;                            // subnormal
                        default: c = coefficient(rng); break;                                // all unique
                    }
                    const std::size_t j = static_cast<std::size_t>(ind[static_cast<std::size_t>(q)]);
                    phi[j] = c;
                    neg[j] = static_cast<std::uint8_t>(rng() & 1U);
                }
            }
            for (auto& x : cavity) x = draw();
            for (auto& x : evidence) x = draw();
            for (auto& x : lambda) x = static_cast<double>(any(rng));
            sd::ExclusionClasses<float> classes;
            sd::prepare_exclusion_classes(G, ptr.data(), ind.data(), phi.data(), classes);
            const auto x = sd::prepare_exact_group_lanes<float>(G, ptr.data(), ind.data(), lambda.data(), phi.data(),
                                                               neg.data(), classes);
            const auto& b = x.lanes;
            std::vector<float> scratch(31U * 16U, 0.0f);
            for (std::uint32_t active : {1U, 0U}) {
                for (int flush = 0; flush < 2; ++flush) {
                    const auto initial = [&](const ss::Kernels<float>& kt, bool lanes) {
                        std::vector<float> out(N, sentinel);
                        ss::ExactInitialArgs<float> a;
                        a.columns = G; a.group_parent_ptr = ptr.data(); a.group_parent_ind = ind.data();
                        a.evidence = evidence.data(); a.excl_phi = phi.data(); a.excl_neg = neg.data(); a.cap = cap;
                        a.active_mask = active; a.out = out.data(); a.flush_subnormals = flush != 0;
                        a.class_count = classes.count.data(); a.class_member = classes.member.data();
                        a.class_end = classes.end.data(); a.class_phi = classes.phi.data();
                        if (lanes) {
                            a.bucket_chunks = b.chunks(); a.bucket_chunk = b.chunk.data(); a.bucket_group = b.group.data();
                            a.bucket_parent = b.parent.data(); a.lane_class_chunk = x.chunk.data();
                            a.lane_class_slot = x.slot.data(); a.lane_class_negative = x.negative.data();
                            a.lane_class_phi = x.phi.data(); a.lane_scratch = scratch.data();
                        }
                        kt.exact_extrinsic_initial(a);
                        return out;
                    };
                    expect(same(initial(scalar, false), initial(k, true)),
                            std::string(k.name) + ": all-groups cycle-0 publication == per-group body");
                }
                // the all-groups route reads the cavity the decoder's parent pass forms, clip(0 + x); the
                // per-group body forms it itself and keeps its phis in member order, mapped back here
                std::vector<float> zero_lambda(N, 0.0f), clipped(N);
                for (std::size_t j = 0; j < N; ++j) clipped[j] = std::min(std::max(0.0f + cavity[j], -cap), cap);
                const auto lane = [&](const ss::Kernels<float>& kt, bool lanes) {
                    std::vector<float> cphi(std::max(N, b.parent.size()), sentinel), member(N, sentinel),
                        alpha(static_cast<std::size_t>(G), sentinel), out(N, sentinel);
                    std::vector<float> prefix(31U * 16U, 0.0f);
                    std::vector<std::uint32_t> masks(N, 0U);
                    ss::ExactLaneArgs<float> a;
                    a.columns = G; a.group_parent_ptr = ptr.data(); a.group_parent_ind = ind.data();
                    a.lambda = zero_lambda.data(); a.other = cavity.data(); a.member_phi = member.data();
                    a.member_mask = masks.data();
                    a.cavity = clipped.data(); a.cavity_phi = cphi.data(); a.evidence = evidence.data();
                    a.alpha = alpha.data(); a.prefix = prefix.data(); a.out = out.data(); a.cap = cap;
                    a.active_mask = active;
                    if (lanes) {
                        a.bucket_chunks = b.chunks(); a.bucket_chunk = b.chunk.data(); a.bucket_group = b.group.data();
                        a.bucket_parent = b.parent.data();
                    }
                    kt.exact_aggregate(a);
                    kt.exact_extrinsic(a);
                    std::vector<float> parent_phi(N, sentinel);
                    if (!lanes || active != 1U) {  // an inactive lane uses the per-group body
                        for (int g = 0; g < G; ++g)
                            if (ptr[static_cast<std::size_t>(g) + 1] - ptr[static_cast<std::size_t>(g)] > 1)
                                for (int q = ptr[static_cast<std::size_t>(g)]; q < ptr[static_cast<std::size_t>(g) + 1]; ++q)
                                    parent_phi[static_cast<std::size_t>(ind[static_cast<std::size_t>(q)])] = member[static_cast<std::size_t>(q)];
                    } else {
                        for (int c = 0; c < b.chunks(); ++c) {
                            const int d = b.chunk[3U * static_cast<std::size_t>(c)], live = b.chunk[3U * static_cast<std::size_t>(c) + 1U],
                                      base = b.chunk[3U * static_cast<std::size_t>(c) + 2U];
                            if (d == 1) continue;
                            for (int q = 0; q < d; ++q) for (int l = 0; l < live; ++l) {
                                const auto m = static_cast<std::size_t>(base + q * 16 + l);
                                parent_phi[static_cast<std::size_t>(b.parent[m])] = cphi[m];
                            }
                        }
                    }
                    return std::array<std::vector<float>, 3>{parent_phi, alpha, out};
                };
                const auto want = lane(scalar, false), got = lane(k, true);
                expect(same(want[0], got[0]) && same(want[1], got[1]),
                        std::string(k.name) + ": all-groups lane aggregate == per-group body (phi cache, alpha)");
                expect(same(want[2], got[2]), std::string(k.name) + ": all-groups lane extrinsic == per-group body");
                if (active == 1U) {
                    // A deferred publication's threshold (publish_float_threshold): the aggregate keeps each group
                    // lane's least cavity, and the extrinsic of listed chunks publishes their parents only.
                    std::vector<float> least(static_cast<std::size_t>(b.chunks()) * 16U, sentinel),
                        cphi(std::max(N, b.parent.size()), sentinel),
                        alpha(static_cast<std::size_t>(G), sentinel), out(N, sentinel), prefix(31U * 16U, 0.0f);
                    std::vector<int> listed;
                    for (int c = 0; c < b.chunks(); ++c)
                        if (c == 0 || rng() % 3U == 0U) listed.push_back(c);
                    ss::ExactLaneArgs<float> a;
                    a.columns = G; a.group_parent_ptr = ptr.data(); a.group_parent_ind = ind.data();
                    a.cavity = clipped.data(); a.cavity_phi = cphi.data(); a.evidence = evidence.data();
                    a.alpha = alpha.data(); a.prefix = prefix.data(); a.out = out.data(); a.cap = cap; a.active_mask = 1U;
                    a.bucket_chunks = b.chunks(); a.bucket_chunk = b.chunk.data(); a.bucket_group = b.group.data();
                    a.bucket_parent = b.parent.data(); a.bucket_cavity_min = least.data();
                    k.exact_aggregate(a);
                    a.bucket_list = listed.data();
                    a.bucket_list_count = static_cast<int>(listed.size());
                    k.exact_extrinsic(a);
                    bool least_ok = true, listed_ok = true;
                    std::vector<std::uint8_t> published(N, 0U);
                    for (int c = 0; c < b.chunks(); ++c) {
                        const int d = b.chunk[3U * static_cast<std::size_t>(c)], live = b.chunk[3U * static_cast<std::size_t>(c) + 1U],
                                  base = b.chunk[3U * static_cast<std::size_t>(c) + 2U];
                        const bool on = std::find(listed.begin(), listed.end(), c) != listed.end();
                        for (int l = 0; l < live; ++l) {
                            float m = cap;
                            for (int q = 0; q < d; ++q) {
                                const auto j = static_cast<std::size_t>(b.parent[static_cast<std::size_t>(base + q * 16 + l)]);
                                m = std::min(m, clipped[j]);
                                published[j] = on ? 1U : 0U;
                            }
                            least_ok &= least[static_cast<std::size_t>(c) * 16U + static_cast<std::size_t>(l)] == m;
                        }
                    }
                    for (std::size_t j = 0; j < N; ++j) listed_ok &= same_bits(out[j], published[j] ? got[2][j] : sentinel);
                    expect(least_ok, std::string(k.name) + ": the all-groups aggregate keeps each group lane's least cavity");
                    expect(listed_ok, std::string(k.name) + ": the listed chunks' lane extrinsic publishes their parents only");
                }
                compared += 3U * N;
            }
        }
    }
    std::cout << "  exact all-groups width-1 entries: " << tables << " tables, " << compared << " parent values compared\n";
}

// The exact code rule with groups in the lanes (CodeGroupLanes) against the scalar body, for int8 (f 0 to 3) and int16
// (f 5 to 8) at caps 1, 30 and 60 and past the packed bound: publication, aggregate and extrinsic, on groups of 1 to
// 31 with many zeros. Returns the codes compared.
template <typename Q>
std::uint64_t check_code_group_lanes() {
    using namespace ldpc;
    using runtime::CpuSimdBackend;
    namespace ss = sector_simd;
    namespace sd = sector_detail;
    constexpr bool i8 = std::is_same_v<Q, std::int8_t>;
    const auto select = [](CpuSimdBackend isa, bool single) {
        if constexpr (i8) return single ? ss::select_sector_single_kernels_i8(isa) : ss::select_sector_kernels_i8(isa);
        else return single ? ss::select_sector_single_kernels_i16(isa) : ss::select_sector_kernels_i16(isa);
    };
    const auto scalar = select(CpuSimdBackend::Scalar, false);
    std::vector<ss::Kernels<Q>> tables;
    for (const auto cap : {CpuSimdBackend::Avx2, CpuSimdBackend::Avx512}) {
        const auto k = select(ss::select_sector_single_kernels_f32(cap).isa, true);
        if (k.group_bucket_lanes == sd::kGroupBucketLanes &&
            std::none_of(tables.begin(), tables.end(), [&](const auto& t) { return std::string(t.name) == k.name; }))
            tables.push_back(k);
    }
    std::mt19937_64 rng(4609);
    std::uint64_t compared = 0, constant_rows = 0;
    int class_inverses = 0, stored_inverses = 0;
    for (const auto& k : tables) {
        for (int rep = 0; rep < 24; ++rep) {
            const int f = (i8 ? 0 : 5) + rep % 4;
            const double llr_cap = rep % 3 == 0 ? 1.0 : rep % 3 == 1 ? 30.0 : 60.0;
            const auto q = sd::make_quantization<Q>(f, llr_cap, 0.0, 1.0, 0.0);
            const int C = q.cap;
            const auto t = sd::make_code_table(q, i8 && rep % 5 == 4 ? 512 : 31);
            std::vector<int> degrees;
            for (int d : {1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 17, 31}) {
                const int n = rep % 4 == 0 && d == 2 + rep % 7 ? 48 + rep % 2 : 1 + static_cast<int>(rng() % 40);
                for (int i = 0; i < n; ++i) degrees.push_back(d);
            }
            std::shuffle(degrees.begin(), degrees.end(), rng);
            const int G = static_cast<int>(degrees.size());
            std::vector<int> ptr{0}, ind;
            for (int d : degrees) {
                for (int i = 0; i < d; ++i) ind.push_back(static_cast<int>(ind.size()));
                ptr.push_back(static_cast<int>(ind.size()));
            }
            const int N = static_cast<int>(ind.size()) + 23;  // 23 parents outside every group
            std::vector<int> relabel(static_cast<std::size_t>(N));
            std::iota(relabel.begin(), relabel.end(), 0);
            std::shuffle(relabel.begin(), relabel.end(), rng);
            for (int& j : ind) j = relabel[static_cast<std::size_t>(j)];
            const auto draw = [&](int zero_in) {
                return static_cast<Q>(rng() % static_cast<unsigned>(zero_in) == 0
                    ? 0 : static_cast<int>(rng() % static_cast<unsigned>(2 * C + 1)) - C);
            };
            // lambda_q and its cycle-0 exclusions, as make_sector_code_interface forms them
            std::vector<Q> lambda(static_cast<std::size_t>(N)), other(lambda.size()), evidence(static_cast<std::size_t>(G));
            std::vector<std::int32_t> excl(lambda.size(), 0);
            std::vector<std::uint8_t> negative(lambda.size(), 0U);
            for (auto& x : lambda) x = draw(5);
            // Equal consecutive magnitudes give equal exclusions with independent signs. Every other
            // repeated-input fixture also includes zero pairs; equal-degree chunks include partial halves.
            if (rep % 4 == 0) {
                for (int g = 0; g < G; ++g) {
                    const int first = ptr[static_cast<std::size_t>(g)], last = ptr[static_cast<std::size_t>(g) + 1U];
                    for (int i = first; i < last; ++i) {
                        const int member = i - first;
                        const int magnitude = rep % 8 == 0 && member % 6 >= 4 ? 0
                            : (member / 2) % 2 ? std::max(1, C / 2) : C;
                        lambda[static_cast<std::size_t>(ind[static_cast<std::size_t>(i)])] =
                            static_cast<Q>((member & 1) ? -magnitude : magnitude);
                    }
                }
            }
            for (int g = 0; g < G; ++g) {
                int sum = 0, parity = 0, zeros = 0;
                for (int i = ptr[static_cast<std::size_t>(g)]; i < ptr[static_cast<std::size_t>(g) + 1]; ++i) {
                    const int m = lambda[static_cast<std::size_t>(ind[static_cast<std::size_t>(i)])];
                    sum += static_cast<int>(t.phi[static_cast<std::size_t>(std::abs(m))]); parity ^= m < 0; zeros += m == 0;
                }
                for (int i = ptr[static_cast<std::size_t>(g)]; i < ptr[static_cast<std::size_t>(g) + 1]; ++i) {
                    const auto j = static_cast<std::size_t>(ind[static_cast<std::size_t>(i)]);
                    const int m = lambda[j];
                    excl[j] = sum - static_cast<int>(t.phi[static_cast<std::size_t>(std::abs(m))]);
                    negative[j] = static_cast<std::uint8_t>((parity ^ (m < 0)) | ((zeros - (m == 0)) ? 2 : 0));
                }
            }
            for (auto& x : other) x = draw(rep % 2 ? 3 : 9);
            for (auto& x : evidence) x = draw(4);
            // Parents with no group in the other sector hold no message from it: one member of every group, a
            // random third of the parents (the lanes of a chunk then differ in their count), or none flagged.
            std::vector<std::uint8_t> lone(lambda.size(), 0U);
            if (rep % 3 == 0) {
                for (int g = 0; g < G; ++g) {
                    const int first = ptr[static_cast<std::size_t>(g)], d = ptr[static_cast<std::size_t>(g) + 1U] - first;
                    lone[static_cast<std::size_t>(ind[static_cast<std::size_t>(first + static_cast<int>(rng() % static_cast<unsigned>(d)))])] = 1U;
                }
            } else if (rep % 3 == 1) {
                for (auto& flag : lone) flag = rng() % 3U == 0;
            }
            for (std::size_t j = 0; j < lone.size(); ++j)
                if (lone[j]) other[j] = 0;
            const auto x = sd::prepare_code_group_lanes(G, ptr.data(), ind.data(), N, lambda.data(), excl.data(), negative.data(),
                                                        t, rep % 3 == 2 ? nullptr : lone.data());
            // The layout lists a group's members class by class, flagged ones first, so that equal rows need one
            // inverse. A constant row holds a flagged member on every lane.
            constexpr int L = sd::kGroupBucketLanes;
            const int vector_lanes = std::string(k.name).find("avx2") == 0 ? 8 : L;  // AVX2 runs a chunk as two halves
            const auto inverses = [&](const std::vector<int>& chunk, const std::vector<int>& parent) {
                const auto exclusion = [&](int member) { return excl[static_cast<std::size_t>(parent[static_cast<std::size_t>(member)])]; };
                int rows = 0;
                for (std::size_t c = 0; c < chunk.size(); c += 3U) {
                    const int d = chunk[c], live = chunk[c + 1U], base = chunk[c + 2U];
                    for (int first = 0; d > 1 && first < live; first += vector_lanes)
                        for (int row = 0; row < d; ++row) {
                            bool repeats = row > 0;
                            for (int l = first; repeats && l < std::min(live, first + vector_lanes); ++l)
                                repeats = exclusion(base + row * L + l) == exclusion(base + (row - 1) * L + l);
                            rows += !repeats;
                        }
                }
                return rows;
            };
            for (int c = 0; c < x.lanes.chunks(); ++c) {
                const int d = x.lanes.chunk[static_cast<std::size_t>(3 * c)], live = x.lanes.chunk[static_cast<std::size_t>(3 * c + 1)];
                const int base = x.lanes.chunk[static_cast<std::size_t>(3 * c + 2)];
                const int constant = x.constant[static_cast<std::size_t>(c) + 1U] - x.constant[static_cast<std::size_t>(c)];
                int least = d;
                for (int l = 0; l < live; ++l) {
                    const auto g = static_cast<std::size_t>(x.lanes.group[static_cast<std::size_t>(c * L + l)]);
                    std::vector<int> listed, closed;
                    for (int row = 0; row < d; ++row) listed.push_back(x.lanes.parent[static_cast<std::size_t>(base + row * L + l)]);
                    int flagged = 0;
                    while (rep % 3 != 2 && flagged < d && lone[static_cast<std::size_t>(listed[static_cast<std::size_t>(flagged)])]) ++flagged;
                    least = std::min(least, flagged);
                    for (int row = flagged; row < d; ++row) {
                        expect(rep % 3 == 2 || !lone[static_cast<std::size_t>(listed[static_cast<std::size_t>(row)])],
                                "a code lane lists its flagged members first");
                        const int e = excl[static_cast<std::size_t>(listed[static_cast<std::size_t>(row)])];
                        if (row > flagged && e == excl[static_cast<std::size_t>(listed[static_cast<std::size_t>(row) - 1U])]) continue;
                        expect(std::find(closed.begin(), closed.end(), e) == closed.end(), "a code lane lists each exclusion in one run");
                        closed.push_back(e);
                    }
                    std::vector<int> want(ind.begin() + ptr[g], ind.begin() + ptr[g + 1U]);
                    std::sort(listed.begin(), listed.end());
                    std::sort(want.begin(), want.end());
                    expect(listed == want, "a code lane lists its group's members");
                }
                expect(constant == least, "a chunk's constant rows are the flagged members every live lane holds");
                for (int row = 0; row < constant; ++row)
                    for (int l = 0; l < L; ++l) {
                        const int m = lambda[static_cast<std::size_t>(x.lanes.parent[static_cast<std::size_t>(base + row * L + l)])];
                        expect(x.constant_phi[static_cast<std::size_t>((x.constant[static_cast<std::size_t>(c)] + row) * L + l)] ==
                                    static_cast<std::int32_t>(t.phi[static_cast<std::size_t>(std::abs(m))]),
                                "a constant row holds Phi of its members' priors");
                    }
                constant_rows += static_cast<std::uint64_t>(constant);
            }
            expect(rep % 3 != 0 || x.constant.back() == x.lanes.chunks(), "one flagged member a group gives one constant row a chunk");
            if (rep % 3 == 0) {  // one flagged member a group
                const std::vector<double> prior(lambda.begin(), lambda.end());
                const auto stored = sd::prepare_group_lanes<Q>(G, ptr.data(), ind.data(), prior.data());
                class_inverses += inverses(x.lanes.chunk, x.lanes.parent);
                stored_inverses += inverses(stored.chunk, stored.parent);
            }
            std::size_t members = x.lanes.parent.size();
            std::vector<std::int32_t> lane_cavity(members), lane_phi(members), stage(static_cast<std::size_t>(std::max(N, G)));
            const auto run = [&](const ss::Kernels<Q>& kt, bool lanes) {
                std::vector<Q> cavity(lambda.size(), 0), alpha(evidence.size(), 99), out(lambda.size(), 99),
                    initial(lambda.size(), 99);
                std::vector<std::int32_t> prefix(31U * (lanes ? 16U : 1U)), cavity_phi(lambda.size());
                ss::GroupArgs<Q> a;
                a.columns = G; a.group_parent_ptr = ptr.data(); a.group_parent_ind = ind.data();
                a.cavity = cavity.data(); a.lambda = lambda.data(); a.other = other.data(); a.alpha = alpha.data();
                a.evidence = evidence.data(); a.cap = static_cast<Q>(C); a.table = &t; a.prefix = prefix.data();
                a.excl_phi = excl.data(); a.excl_neg = negative.data(); a.parents = N; a.cavity_phi = cavity_phi.data();
                if (lanes) {
                    a.bucket_chunks = x.lanes.chunks(); a.bucket_chunk = x.lanes.chunk.data();
                    a.bucket_group = x.lanes.group.data(); a.bucket_parent = x.lanes.parent.data();
                    a.bucket_lambda = x.lanes.lambda.data(); a.bucket_excl_neg = x.parity.data();
                    a.bucket_excl_zero = x.zero.data(); a.bucket_excl_phi = x.excl_phi.data();
                    a.bucket_cavity = lane_cavity.data(); a.bucket_cavity_phi = lane_phi.data(); a.bucket_stage = stage.data();
                    a.bucket_constant = x.constant.data(); a.bucket_constant_phi = x.constant_phi.data();
                }
                a.out = initial.data();
                kt.code_extrinsic_initial(a);
                kt.code_aggregate(a);
                a.out = out.data();
                kt.code_extrinsic(a);
                return std::array<std::vector<Q>, 3>{initial, alpha, out};
            };
            const auto want = run(scalar, false), got = run(k, true);
            const std::string at = std::string(k.name) + (i8 ? " i8" : " i16") + " f" + std::to_string(f) + " C" +
                                   std::to_string(C) + (t.packed ? " packed" : " unpacked");
            expect(got[0] == want[0], at + ": all-groups code cycle-0 publication == per-group body");
            expect(got[1] == want[1], at + ": all-groups code aggregate == per-group body");
            expect(got[2] == want[2], at + ": all-groups code extrinsic == per-group body");
            compared += 2U * lambda.size() + evidence.size();
        }
    }
    expect(tables.empty() || class_inverses < stored_inverses,
            "the class-ordered code lanes evaluate fewer inverses than the stored member order");
    expect(tables.empty() || constant_rows > 0, "the code lanes' constant rows are exercised");
    return compared;
}

// The class form of the publication (CodeClassLanes) and the aggregate that reads it, against the scalar body: a
// publishing and a consuming grouping over one set of parents, few or any prior magnitudes, many zeros. Parents
// outside the publisher keep their value. Returns the codes compared.
template <typename Q>
std::uint64_t check_code_class_lanes() {
    using namespace ldpc;
    using runtime::CpuSimdBackend;
    namespace ss = sector_simd;
    namespace sd = sector_detail;
    constexpr bool i8 = std::is_same_v<Q, std::int8_t>;
    constexpr int L = sd::kGroupBucketLanes;
    const auto select = [](CpuSimdBackend isa, bool single) {
        if constexpr (i8) return single ? ss::select_sector_single_kernels_i8(isa) : ss::select_sector_kernels_i8(isa);
        else return single ? ss::select_sector_single_kernels_i16(isa) : ss::select_sector_kernels_i16(isa);
    };
    const auto scalar = select(CpuSimdBackend::Scalar, false);
    std::vector<ss::Kernels<Q>> tables;
    for (const auto cap : {CpuSimdBackend::Avx2, CpuSimdBackend::Avx512}) {
        const auto k = select(ss::select_sector_single_kernels_f32(cap).isa, true);
        if (k.code_class_initial && k.code_class_expand &&
            std::none_of(tables.begin(), tables.end(), [&](const auto& t) { return std::string(t.name) == k.name; }))
            tables.push_back(k);
    }
    std::mt19937_64 rng(4611);
    std::uint64_t compared = 0, shared_classes = 0, blocked = 0, negative_messages = 0, lone_pulls = 0, outside_fires = 0;
    for (const auto& k : tables) {
        for (int rep = 0; rep < 24; ++rep) {
            const int f = (i8 ? 0 : 5) + rep % 4;
            const double llr_cap = rep % 3 == 0 ? 1.0 : rep % 3 == 1 ? 30.0 : 60.0;
            const auto q = sd::make_quantization<Q>(f, llr_cap, 0.0, 1.0, 0.0);
            const int C = q.cap;
            const auto t = sd::make_code_table(q, 31);
            const int N = 400 + static_cast<int>(rng() % 200U);
            struct Grouping {
                std::vector<int> ptr{0}, ind;
                std::vector<std::uint8_t> member;
                std::vector<std::int32_t> excl;
                std::vector<std::uint8_t> negative;
                int groups() const { return static_cast<int>(ptr.size()) - 1; }
            };
            std::vector<Q> lambda(static_cast<std::size_t>(N));
            for (auto& x : lambda) {
                const int magnitude = rep % 2 == 0
                    ? std::array<int, 4>{C, std::max(1, C / 2), 1, 0}[rng() % 4U]
                    : static_cast<int>(rng() % static_cast<unsigned>(C + 1));
                x = static_cast<Q>(rng() % 3U == 0 ? -magnitude : magnitude);
            }
            const auto grouping = [&] {
                Grouping g;
                g.member.assign(static_cast<std::size_t>(N), 0U);
                std::vector<int> parents(static_cast<std::size_t>(N));
                std::iota(parents.begin(), parents.end(), 0);
                std::shuffle(parents.begin(), parents.end(), rng);
                parents.resize(static_cast<std::size_t>(3 * N / 4));
                for (std::size_t at = 0; at < parents.size();) {
                    const int d = std::array<int, 14>{1, 1, 2, 3, 4, 5, 6, 6, 7, 8, 9, 13, 17, 31}[rng() % 14U];
                    const std::size_t end = std::min(parents.size(), at + static_cast<std::size_t>(d));
                    for (; at < end; ++at) {
                        g.ind.push_back(parents[at]);
                        g.member[static_cast<std::size_t>(parents[at])] = 1U;
                    }
                    g.ptr.push_back(static_cast<int>(g.ind.size()));
                }
                g.excl.assign(lambda.size(), 0);
                g.negative.assign(lambda.size(), 0U);
                for (int a = 0; a < g.groups(); ++a) {
                    int sum = 0, parity = 0, zeros = 0;
                    for (int i = g.ptr[static_cast<std::size_t>(a)]; i < g.ptr[static_cast<std::size_t>(a) + 1U]; ++i) {
                        const int m = lambda[static_cast<std::size_t>(g.ind[static_cast<std::size_t>(i)])];
                        sum += static_cast<int>(t.phi[static_cast<std::size_t>(std::abs(m))]); parity ^= m < 0; zeros += m == 0;
                    }
                    for (int i = g.ptr[static_cast<std::size_t>(a)]; i < g.ptr[static_cast<std::size_t>(a) + 1U]; ++i) {
                        const auto j = static_cast<std::size_t>(g.ind[static_cast<std::size_t>(i)]);
                        const int m = lambda[j];
                        g.excl[j] = sum - static_cast<int>(t.phi[static_cast<std::size_t>(std::abs(m))]);
                        g.negative[j] = static_cast<std::uint8_t>((parity ^ (m < 0)) | ((zeros - (m == 0)) ? 2 : 0));
                    }
                }
                return g;
            };
            const Grouping pub = grouping(), con = grouping();
            const auto draw = [&](int zero_in) {
                return static_cast<Q>(rng() % static_cast<unsigned>(zero_in) == 0
                    ? 0 : static_cast<int>(rng() % static_cast<unsigned>(2 * C + 1)) - C);
            };
            std::vector<Q> pub_evidence(static_cast<std::size_t>(pub.groups())), con_evidence(static_cast<std::size_t>(con.groups()));
            for (auto& x : pub_evidence) x = draw(rep % 5 == 0 ? 2 : 6);
            for (auto& x : con_evidence) x = draw(4);
            const auto args = [&](const Grouping& g) {
                ss::GroupArgs<Q> a;
                a.columns = g.groups(); a.group_parent_ptr = g.ptr.data(); a.group_parent_ind = g.ind.data();
                a.lambda = lambda.data(); a.cap = static_cast<Q>(C); a.table = &t; a.parents = N;
                a.excl_phi = g.excl.data(); a.excl_neg = g.negative.data();
                return a;
            };
            // the scalar body: the publisher's full cycle-0 publication (every parent outside it stays zero, as the
            // decoder's row), then the consumer's aggregate over that row and its extrinsic
            std::vector<Q> row(lambda.size(), 0), cavity(lambda.size(), 0), alpha(con_evidence.size(), 99), out(lambda.size(), 99);
            std::vector<std::int32_t> prefix(31U), cavity_phi(lambda.size());
            {
                auto a = args(pub);
                a.evidence = pub_evidence.data(); a.out = row.data(); a.prefix = prefix.data();
                scalar.code_extrinsic_initial(a);
                auto b = args(con);
                b.cavity = cavity.data(); b.cavity_phi = cavity_phi.data(); b.other = row.data(); b.alpha = alpha.data();
                b.evidence = con_evidence.data(); b.out = out.data(); b.prefix = prefix.data();
                scalar.code_aggregate(b);
                scalar.code_extrinsic(b);
            }
            // the class form
            std::vector<std::uint8_t> pub_lone(lambda.size()), con_lone(lambda.size());
            for (std::size_t j = 0; j < lambda.size(); ++j) { pub_lone[j] = !con.member[j]; con_lone[j] = !pub.member[j]; }
            const auto xb = sd::prepare_code_group_lanes(con.groups(), con.ptr.data(), con.ind.data(), N, lambda.data(),
                                                         con.excl.data(), con.negative.data(), t, con_lone.data());
            const auto classes = sd::prepare_code_class_lanes(pub.groups(), pub.ptr.data(), pub.ind.data(), N, lambda.data(),
                                                        pub.excl.data(), pub.negative.data(), xb.lanes);
            std::vector<std::int32_t> class_row(static_cast<std::size_t>(classes.slots + L), 77);
            std::vector<std::int32_t> stage(static_cast<std::size_t>(std::max(pub.groups(), con.groups())));
            const std::string at = std::string(k.name) + (i8 ? " i8" : " i16") + " f" + std::to_string(f) + " C" + std::to_string(C);
            expect(classes.slots % L == 0 && classes.inverses % L == 0 && classes.member_count == static_cast<int>(pub.ind.size()),
                    at + ": the class slots fill whole rows and the expansion lists every member");
            {
                auto a = args(pub);
                a.evidence = pub_evidence.data(); a.bucket_stage = stage.data();
                a.class_slots = classes.slots; a.class_inverses = classes.inverses; a.class_group = classes.group.data();
                a.class_chunks = classes.chunks(); a.class_chunk = classes.chunk.data(); a.class_single = classes.single.data();
                a.class_excl_phi = classes.excl_phi.data(); a.class_parity = classes.parity.data();
                a.class_zero = classes.zero.data(); a.class_members = classes.members.data(); a.class_row = class_row.data();
                k.code_class_initial(a);
                expect(class_row[static_cast<std::size_t>(classes.slots)] == 0, at + ": the slot behind the classes reads zero");
                std::vector<Q> expanded(lambda.size(), 0);
                a.out = expanded.data(); a.class_member_count = classes.member_count;
                a.class_parent = classes.parent.data(); a.class_slot = classes.slot.data();
                k.code_class_expand(a);
                expect(expanded == row, at + ": the class pass and its expansion == the per-group body's publication");
                bool by_parent = true;
                for (std::size_t j = 0; j < row.size(); ++j)
                    by_parent = by_parent && class_row[static_cast<std::size_t>(classes.parent_slot[j])] == row[j];
                expect(by_parent, at + ": every parent's class slot holds its published code, the zero slot outside the publisher");
                // the parents outside the consumer: each listed once, under its class slot, and the least prior of a
                // slot fires wherever one of its parents does
                std::vector<int> listed(lambda.size(), 0);
                bool slots_agree = classes.outside_ptr.size() == classes.outside_row.size() * static_cast<std::size_t>(L) + 1U;
                for (std::size_t r = 0; slots_agree && r < classes.outside_row.size(); ++r) {
                    const std::int32_t* message = class_row.data() + classes.outside_row[r];
                    const unsigned fires = sd::negative_sums(message, classes.outside_least.data() + r * L);
                    for (int l = 0; l < L; ++l) {
                        bool fires_one = false;
                        for (int i = classes.outside_ptr[r * L + static_cast<std::size_t>(l)];
                             i < classes.outside_ptr[r * L + static_cast<std::size_t>(l) + 1U]; ++i) {
                            const auto j = static_cast<std::size_t>(classes.outside_parent[static_cast<std::size_t>(i)]);
                            ++listed[j];
                            slots_agree = slots_agree && classes.parent_slot[j] == classes.outside_row[r] + l;
                            fires_one = fires_one || lambda[j] + row[j] < 0;
                        }
                        slots_agree = slots_agree && fires_one == (((fires >> l) & 1U) != 0U);
                        outside_fires += fires_one;
                    }
                }
                for (std::size_t j = 0; j < lambda.size(); ++j)
                    slots_agree = slots_agree && listed[j] == (pub.member[j] && !con.member[j]);
                expect(slots_agree, at + ": the outside rows fire the parents the plain test fires");
            }
            // the chunks hold their groups' classes k-major, the group with the most classes first
            for (int c = 0; c < classes.chunks(); ++c) {
                const int rows = classes.chunk[static_cast<std::size_t>(2 * c)], first = classes.chunk[static_cast<std::size_t>(2 * c + 1)];
                expect(first % L == 0 && first + rows * L <= classes.inverses && (c == 0 || rows <= classes.chunk[static_cast<std::size_t>(2 * c - 2)]),
                        at + ": a class chunk's rows lie in the inverse slots, by falling class count");
            }
            // what the fixture covers: classes of several members, blocked and negative class messages, members of
            // the consumer that pull the zero slot
            std::vector<int> per_slot(static_cast<std::size_t>(classes.slots), 0);
            for (int i = 0; i < classes.member_count; ++i) ++per_slot[static_cast<std::size_t>(classes.slot[static_cast<std::size_t>(i)])];
            for (int slot = 0; slot < classes.inverses; ++slot) {
                shared_classes += per_slot[static_cast<std::size_t>(slot)] > 1;
                blocked += per_slot[static_cast<std::size_t>(slot)] > 0 && class_row[static_cast<std::size_t>(slot)] == 0;
                negative_messages += per_slot[static_cast<std::size_t>(slot)] > 0 && class_row[static_cast<std::size_t>(slot)] < 0;
            }
            for (int c = 0; c < xb.lanes.chunks(); ++c)
                for (int row_at = 0; row_at < xb.lanes.chunk[static_cast<std::size_t>(3 * c)]; ++row_at)
                    for (int l = 0; l < xb.lanes.chunk[static_cast<std::size_t>(3 * c + 1)]; ++l) {
                        const auto o = static_cast<std::size_t>(xb.lanes.chunk[static_cast<std::size_t>(3 * c + 2)] + row_at * L + l);
                        const auto j = static_cast<std::size_t>(xb.lanes.parent[o]);
                        expect(pub.member[j] ? class_row[static_cast<std::size_t>(classes.pull[o])] == row[j]
                                              : classes.pull[o] == classes.slots,
                                at + ": a member pulls its parent's class message, or the zero slot");
                        lone_pulls += !pub.member[j];
                    }
            {
                std::vector<Q> got_alpha(con_evidence.size(), 99), got_out(lambda.size(), 99);
                std::vector<std::int32_t> lane_cavity(xb.lanes.parent.size()), lane_phi(xb.lanes.parent.size());
                std::vector<std::int32_t> lanes_prefix(31U * static_cast<std::size_t>(L));
                auto b = args(con);
                b.alpha = got_alpha.data(); b.evidence = con_evidence.data(); b.out = got_out.data(); b.prefix = lanes_prefix.data();
                b.bucket_chunks = xb.lanes.chunks(); b.bucket_chunk = xb.lanes.chunk.data(); b.bucket_group = xb.lanes.group.data();
                b.bucket_parent = xb.lanes.parent.data(); b.bucket_lambda = xb.lanes.lambda.data();
                b.bucket_excl_neg = xb.parity.data(); b.bucket_excl_zero = xb.zero.data(); b.bucket_excl_phi = xb.excl_phi.data();
                b.bucket_cavity = lane_cavity.data(); b.bucket_cavity_phi = lane_phi.data(); b.bucket_stage = stage.data();
                b.bucket_constant = xb.constant.data(); b.bucket_constant_phi = xb.constant_phi.data();
                b.pull_row = class_row.data(); b.bucket_pull = classes.pull.data();  // (`other` stays null: never read)
                k.code_aggregate(b);
                k.code_extrinsic(b);
                expect(got_alpha == alpha, at + ": the aggregate over the class row == the per-group body over the published row");
                expect(got_out == out, at + ": the extrinsic after the pull aggregate == the per-group body's");
            }
            compared += 2U * lambda.size() + con_evidence.size();
        }
    }
    expect(tables.empty() || (shared_classes > 0 && blocked > 0 && negative_messages > 0 && lone_pulls > 0 && outside_fires > 0),
            "the class fixture holds classes of several members, blocked and negative messages, zero-slot pulls and outside parents that fire");
    return compared;
}

void test_code_group_lanes() {
    using namespace ldpc;
    using runtime::CpuSimdBackend;
    std::uint64_t compared = check_code_group_lanes<std::int8_t>() + check_code_group_lanes<std::int16_t>();
    compared += check_code_class_lanes<std::int8_t>() + check_code_class_lanes<std::int16_t>();
    int tables = 0;
    for (const auto cap : {CpuSimdBackend::Avx2, CpuSimdBackend::Avx512})
        tables += sector_simd::select_sector_single_kernels_i8(sector_simd::select_sector_single_kernels_f32(cap).isa)
                      .group_bucket_lanes != 0;
    // the decoder's batch-one route on the lane tables decodes every shot as the scalar table
    // (trials 0-2: int8 at f = 0..2; trials 3-4: int16 on codes at f = 5, 6)
    int decoders = 0;
    for (int trial = 0; trial < 5; ++trial) {
        std::mt19937_64 mrng(4610 + static_cast<unsigned>(trial));
        const auto in = random_model(mrng, 12, 60, 2, trial == 2);
        const auto model = std::make_shared<const SectorModel>(in);
        SectorOptions<float> o;
        o.message_precision = trial < 3 ? SerialEnsembleMessagePrecision::Int8 : SerialEnsembleMessagePrecision::Int16;
        o.message_frac_bits = trial < 3 ? trial : trial + 2;
        o.paths = 3; o.passes = 4;
        o.backend_cap = CpuSimdBackend::Scalar;
        SectorDecoder<float> oracle(model, o);
        std::vector<std::vector<std::uint8_t>> shots;
        for (int i = 0; i < 48; ++i) shots.push_back(sample(in, mrng));
        for (const auto cap : {CpuSimdBackend::Avx2, CpuSimdBackend::Avx512}) {
            o.backend_cap = cap;
            SectorDecoder<float> lanes(model, o);
            for (const auto& shot : shots) {
                const auto want = oracle.decode(shot);
                const auto wr = oracle.last_result();
                const auto got = lanes.decode(shot);
                const auto gr = lanes.last_result();
                expect(got == want && gr.route == wr.route && gr.valid == wr.valid && gr.cost == wr.cost,
                        "the batch-one exact code route decodes as the scalar table (trial " + std::to_string(trial) + ")");
            }
            ++decoders;
        }
    }
    std::cout << "  exact code all-groups width-1 entries (i8, i16): " << tables << " tables, " << compared
              << " codes compared, " << decoders << " decoders\n";
}

}  // namespace

int main() {
    test_code_interface();
    test_exact_group_lanes();
    test_code_group_lanes();
    test_code16_interface();
    expect(ldpc::sector_split_seam::threshold_mismatches.load() == 0,
           "every threshold in member order is the dense pass over the two rows");
    return ldpc_test::finish();
}
