// sector_lane_kernels.cpp: the lane kernels of the sector decoder.
//
// The messages of the exact rule against an enumeration of the probabilities, and against an evaluation of the rule in
// double. The local visits against a reference that takes each output from the explicit minimum over the other edges of
// its row. Every table that this host runs against the scalar one, entry by entry: visits, installs, exports, screens,
// belief and mask scans, at float64, float32, int16 and int8, over all lanes and one.

#include "support/check.hpp"
#include "support/sector_model_input.hpp"

#include "ldpc/decoders/sector/sector_decoder.hpp"
#include "ldpc/decoders/sector/shared/sector_phi.hpp"
#include "ldpc/decoders/sector/shared/sector_projection.hpp"
#include "ldpc/decoders/sector/simd/sector_lanes.hpp"

#include <algorithm>
#include <array>
#include <bit>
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
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using ldpc_test::expect, ldpc_test::same_bits;

constexpr bool final_edge_block(int width) {
    constexpr int end = std::numeric_limits<int>::max();
    ldpc::sector_simd::EdgeCursor cursor = end - 1;
    cursor += width;
    return cursor > end;
}
static_assert(final_edge_block(4) && final_edge_block(8) && final_edge_block(16));
static_assert(ldpc::sector_detail::csr_end_matches(0, 0));
static_assert(!ldpc::sector_detail::csr_end_matches(-1, std::numeric_limits<std::size_t>::max()));
#if SIZE_MAX > UINT32_MAX
static_assert(!ldpc::sector_detail::csr_end_matches(0, 1ULL << 32));
#endif

void test_boxplus() {
    std::mt19937_64 rng(11);
    std::uniform_real_distribution<double> real(-4.0, 4.0);
    const auto p1 = [](double x) { return 1.0 / (1.0 + std::exp(x)); };
    for (int d = 1; d <= 6; ++d) {
        for (int rep = 0; rep < 40; ++rep) {
            std::vector<double> m(static_cast<std::size_t>(d));
            for (double& x : m) x = real(rng);
            double acc = std::numeric_limits<double>::infinity();
            for (double x : m) acc = ldpc::sector_detail::soft_xor(acc, x);
            double mass[2] = {0.0, 0.0};
            for (unsigned bits = 0; bits < (1U << d); ++bits) {
                double w = 1.0;
                unsigned parity = 0;
                for (int j = 0; j < d; ++j) {
                    const unsigned b = (bits >> j) & 1U;
                    parity ^= b;
                    w *= b ? p1(m[static_cast<std::size_t>(j)]) : 1.0 - p1(m[static_cast<std::size_t>(j)]);
                }
                mass[parity] += w;
            }
            const double wanted = std::log(mass[0] / mass[1]);
            expect(std::fabs(acc - wanted) < 1e-9 * (1.0 + std::fabs(wanted)), "boxplus enumeration");
        }
    }
    expect(ldpc::sector_detail::soft_xor(0.0, 3.0) == 0.0, "boxplus zero");
    expect(ldpc::sector_detail::soft_xor(std::numeric_limits<double>::infinity(), -2.0) == -2.0, "boxplus identity");
    expect(ldpc::sector_detail::soft_xor(-2.0f, -3.0f) > 0.0f, "boxplus sign product");
    const double inf = std::numeric_limits<double>::infinity();
    expect(ldpc::sector_detail::soft_xor(-inf, -2.0) == 2.0, "negative deterministic parity reverses sign");
    expect(ldpc::sector_detail::soft_xor(2.0, -inf) == -2.0, "right negative deterministic parity reverses sign");
    expect(ldpc::sector_detail::soft_xor(-inf, -inf) == inf, "two deterministic ones have even parity");
    expect(ldpc::sector_detail::soft_xor(-inf, 0.0) == 0.0, "zero parity information absorbs deterministic sign");
    const double tiny = ldpc::sector_detail::soft_xor(1e-18, 1e-18);
    expect(std::fabs(tiny / 5e-37 - 1.0) < 2e-14, "two tiny inputs retain their representable parity information");
    expect(std::isfinite(ldpc::sector_detail::phi_of(std::numeric_limits<double>::denorm_min())),
            "phi stays finite for a positive subnormal without halving underflow");
    expect(std::fabs(ldpc::sector_detail::soft_xor(1000.0, 1000.0) -
                      (1000.0 - std::log(2.0))) < 1e-12,
            "two strong finite inputs avoid phi underflow to an infinite message");
}

// Independent oracle: use tanh directly where the product is far from one,
// and the log-domain two-input identity for strong messages. Neither arm
// computes a phi or subtracts one input from a group total.
long double reference_xor(long double a, long double b) {
    if (a == 0 || b == 0) return 0;
    if (std::isinf(a)) return a < 0 ? -b : b;
    if (std::isinf(b)) return b < 0 ? -a : a;
    const long double x = std::fabs(a), y = std::fabs(b);
    const long double magnitude = std::min(x, y) < 1
        ? 2 * std::atanh(std::tanh(x / 2) * std::tanh(y / 2))
        : std::min(x, y) + std::log1p(std::exp(-(x + y))) - std::log1p(std::exp(-std::fabs(x - y)));
    return (a < 0) != (b < 0) ? -magnitude : magnitude;
}

// Retain the pre-specialisation literal fold as an execution oracle, and
// independently enumerate weak-factor probabilities below for mathematical proof.
template <typename T>
void test_tiny_factor_specialisations() {
    using namespace ldpc::sector_detail;
    const int parents[2] = {3, 1};
    const std::vector<T> values{T(-80), T(-3), T(-0.0), T(0), T(1e-18), T(.5), T(80)};
    for (int width : {1, 4, 8, 16}) for (int degree : {1, 2})
    for (T first : values) for (T second : values) for (T evidence : values)
    for (T cap : {T(1), T(30), T(80), T(1000)}) {
        std::vector<T> cavity(static_cast<std::size_t>(4 * width), T(0));
        std::vector<double> phis(cavity.size());
        std::vector<T> actual(cavity.size()), expected(cavity.size());
        double scratch[3];
        for (int lane = 0; lane < width; ++lane) {
            const auto offset = [&](int i) { return static_cast<std::size_t>(parents[i] * width + lane); };
            cavity[offset(0)] = first; cavity[offset(1)] = second;
            unsigned parity = 0; int zeros = 0, zero_parent = -1;
            double prefix[3]{0};
            for (int i = 0; i < degree; ++i) {
                const T x = cavity[offset(i)];
                phis[offset(i)] = phi_of(std::fabs(double(x)));
                parity ^= unsigned(x < 0);
                if (x == 0 && ++zeros == 1) zero_parent = parents[i];
                prefix[i + 1] = prefix[i] + (x == 0 ? 0.0 : phis[offset(i)]);
            }
            const T ev = std::clamp(evidence, -cap, cap);
            double suffix = phi_of(std::fabs(double(ev)));
            for (int i = degree; i-- > 0;) {
                const T x = cavity[offset(i)];
                const double rest = prefix[i] + suffix;
                if (x != 0) suffix += phis[offset(i)];
                T value = std::min(T(phi_of(rest)), cap);
                if ((parity ^ unsigned(ev < 0)) != unsigned(x < 0)) value = -value;
                expected[offset(i)] = ev == 0 || zeros - (parents[i] == zero_parent) ? T(0) : value;
            }
            parity_extrinsic(degree, parents, cavity.data(), phis.data(), width, lane, evidence,
                cap, static_cast<std::uint8_t>(parity), zeros, zero_parent, scratch, actual.data());
            for (int i = 0; i < degree; ++i)
                expect(std::memcmp(&actual[offset(i)], &expected[offset(i)], sizeof(T)) == 0,
                        "tiny phi factors preserve every reference output bit, including signed zeros");
            if (degree == 2 && std::fabs(double(first)) <= 3 && std::fabs(double(second)) <= 3 &&
                std::fabs(double(evidence)) <= 3) {
                for (int i = 0; i < degree; ++i) {
                    // Direct probability enumeration of the other physical bit
                    // and the local parity observation, independent of phi.
                    const long double odd = 1 / (1 + std::exp(static_cast<long double>(cavity[offset(1 - i)])));
                    const long double parity_odd = 1 / (1 + std::exp(static_cast<long double>(ev)));
                    long double mass[2]{};
                    for (int receiving = 0; receiving < 2; ++receiving)
                        for (int other = 0; other < 2; ++other)
                            mass[receiving] += (other ? odd : 1 - odd) *
                                ((receiving ^ other) ? parity_odd : 1 - parity_odd);
                    const long double value = std::clamp(std::log(mass[0] / mass[1]),
                        -static_cast<long double>(cap), static_cast<long double>(cap));
                    const long double tolerance = std::is_same_v<T, float> ? 2e-6L : 4e-14L;
                    expect(std::fabs(static_cast<long double>(actual[offset(i)]) - value) < tolerance,
                            "every tiny-factor assignment agrees with probability enumeration");
                }
            }
            double wide_prefix[3]{std::numeric_limits<double>::infinity()};
            for (int i = 0; i < degree; ++i)
                wide_prefix[i + 1] = soft_xor(wide_prefix[i], double(cavity[offset(i)]));
            suffix = double(ev);
            for (int i = degree; i-- > 0;) {
                expected[offset(i)] = T(std::clamp(soft_xor(wide_prefix[i], suffix), -double(cap), double(cap)));
                suffix = soft_xor(double(cavity[offset(i)]), suffix);
            }
            parity_extrinsic_boxplus(degree, parents, cavity.data(), width, lane, evidence, cap,
                                      scratch, actual.data());
            for (int i = 0; i < degree; ++i)
                expect(std::memcmp(&actual[offset(i)], &expected[offset(i)], sizeof(T)) == 0,
                        "tiny wide-cap factors preserve the ordered boxplus reference exactly");
        }
    }
}

template <typename T>
void test_exact_exclusions() {
    std::vector<std::vector<T>> cases{
        {T(1e-7), T(80), T(80)}, {T(80), T(1e-7), T(80)}, {T(80), T(80), T(1e-7)},
        {T(0), T(80), T(-80)}, {T(0), T(0), T(80)},
        {T(-3), T(.05), T(30)}, {T(1e-18), T(1e-18), T(80)}, {T(-80)},
    };
    for (T a : {T(-3), T(0), T(.5), T(3)})
        for (T b : {T(-3), T(0), T(.5), T(3)}) cases.push_back({a, b});
    const int indices[3] = {4, 0, 2};  // non-contiguous, non-monotonic parent ids
    for (int width : {1, 4, 8, 16}) for (const auto& inputs : cases)
    for (T evidence : {T(-80), T(-.1), T(0), T(.1), T(80)}) {
        const int degree = static_cast<int>(inputs.size());
        std::vector<T> cavity(static_cast<std::size_t>(5 * width), T(0));
        std::vector<double> phis(cavity.size(), 0);
        std::vector<T> output(cavity.size(), T(123));
        std::vector<double> prefix(static_cast<std::size_t>(degree) + 1, 0);
        for (int lane = 0; lane < width; ++lane) {
            std::uint8_t parity = 0;
            int zeros = 0, zero_parent = -1;
            for (int i = 0; i < degree; ++i) {
                const T input = lane & 1 ? -inputs[static_cast<std::size_t>(i)] : inputs[static_cast<std::size_t>(i)];
                const std::size_t offset = static_cast<std::size_t>(indices[i] * width + lane);
                cavity[offset] = input;
                phis[offset] = ldpc::sector_detail::phi_of(std::fabs(static_cast<double>(input)));
                parity ^= input < T(0) ? 1U : 0U;
                if (input == T(0) && ++zeros == 1) zero_parent = indices[i];
            }
            ldpc::sector_detail::parity_extrinsic(degree, indices, cavity.data(), phis.data(),
                width, lane, evidence, T(80), parity, zeros, zero_parent, prefix.data(), output.data());
            for (int target = 0; target < degree; ++target) {
                long double expected = static_cast<long double>(evidence);
                for (int i = 0; i < degree; ++i) if (i != target) {
                    expected = reference_xor(expected, static_cast<long double>(cavity[static_cast<std::size_t>(indices[i] * width + lane)]));
                }
                const long double actual = output[static_cast<std::size_t>(indices[target] * width + lane)];
                const long double tolerance = std::is_same_v<T, float> ? 2e-6L : 4e-14L;
                expect(std::fabs(actual - expected) <= tolerance * std::fabs(expected) + 1e-44L,
                        "exact excluded message matches independent oracle through cap 80 and tiny/zero inputs");
            }
        }
        for (int lane = 0; lane < width; ++lane) {
            expect(output[static_cast<std::size_t>(width + lane)] == T(123) &&
                    output[static_cast<std::size_t>(3 * width + lane)] == T(123),
                    "sparse parity publication never touches parents outside the factor");
        }
    }
    // The construction-bound wide-cap route remains finite even after a
    // double phi would underflow. A weak member's exclusion is also tested.
    for (const std::vector<T>& inputs : {std::vector<T>{T(1000), T(1000), T(1000)},
                                        std::vector<T>{T(1e-7), T(1000), T(1000)}}) {
        std::vector<T> cavity{inputs[1], T(0), inputs[2], T(0), inputs[0]};
        std::vector<T> output(5, T(0));
        double prefix[4];
        ldpc::sector_detail::parity_extrinsic_boxplus(3, indices, cavity.data(), 1, 0,
                                                     T(1000), T(1000), prefix, output.data());
        for (int target = 0; target < 3; ++target) {
            long double expected = 1000;
            for (int i = 0; i < 3; ++i) if (i != target) expected = reference_xor(expected, inputs[static_cast<std::size_t>(i)]);
            const long double actual = output[static_cast<std::size_t>(indices[target])];
            const long double tolerance = std::is_same_v<T, float> ? 2e-6L : 4e-14L;
            expect(std::isfinite(actual) && std::fabs(actual - expected) <= tolerance * std::fabs(expected),
                    "wide-cap direct exclusions avoid double-phi underflow");
        }
    }
}

void test_kernel_references() {
    std::mt19937_64 rng(5);
    using ldpc::sector_simd::Geometry;
    using ldpc::sector_simd::LocalVisitArgs;
    using ldpc::sector_simd::SectorTile;
    ldpc::sector_simd::Kernels<float> k =
        ldpc::sector_simd::select_sector_kernels_f32(ldpc::runtime::CpuSimdBackend::Avx512, 1);
    expect(k.width == 1, "scalar kernel selected");
    for (int rep = 0; rep < 30; ++rep) {
        const int rows = 6 + static_cast<int>(rng() % 6);
        const int cols = 8 + static_cast<int>(rng() % 10);
        std::vector<std::vector<int>> row_cols(static_cast<std::size_t>(rows));
        for (int r = 0; r < rows; ++r) {
            const int deg = 1 + static_cast<int>(rng() % 5);
            std::vector<std::uint8_t> used(static_cast<std::size_t>(cols), 0U);
            for (int e = 0; e < deg; ++e) {
                const int c = static_cast<int>(rng() % static_cast<std::uint64_t>(cols));
                if (!used[static_cast<std::size_t>(c)]) { used[static_cast<std::size_t>(c)] = 1U; row_cols[static_cast<std::size_t>(r)].push_back(c); }
            }
        }
        std::vector<int> csr_ptr{0}, csr_ind;
        for (int r = 0; r < rows; ++r) {
            csr_ind.insert(csr_ind.end(), row_cols[static_cast<std::size_t>(r)].begin(), row_cols[static_cast<std::size_t>(r)].end());
            csr_ptr.push_back(static_cast<int>(csr_ind.size()));
        }
        const int edges = static_cast<int>(csr_ind.size());
        std::vector<int> csc_ptr(static_cast<std::size_t>(cols) + 1, 0), csc_row(static_cast<std::size_t>(edges)), csc_edge(static_cast<std::size_t>(edges));
        for (int c : csr_ind) ++csc_ptr[static_cast<std::size_t>(c) + 1];
        int max_col = 0;
        for (int c = 0; c < cols; ++c) { csc_ptr[static_cast<std::size_t>(c) + 1] += csc_ptr[static_cast<std::size_t>(c)]; max_col = std::max(max_col, csc_ptr[static_cast<std::size_t>(c) + 1] - csc_ptr[static_cast<std::size_t>(c)]); }
        std::vector<int> fill(csc_ptr.begin(), csc_ptr.end() - 1);
        for (int r = 0; r < rows; ++r) for (int e = csr_ptr[static_cast<std::size_t>(r)]; e < csr_ptr[static_cast<std::size_t>(r) + 1]; ++e) {
            const int c = csr_ind[static_cast<std::size_t>(e)];
            csc_row[static_cast<std::size_t>(fill[static_cast<std::size_t>(c)])] = r;
            csc_edge[static_cast<std::size_t>(fill[static_cast<std::size_t>(c)]++)] = e;
        }
        std::uniform_real_distribution<float> real(-6.0f, 6.0f);
        std::vector<float> prior(static_cast<std::size_t>(cols));
        // priors include exact zeros, the cap and near-zero magnitudes
        const float special[] = {0.0f, 30.0f, -30.0f, 1e-6f, -1e-6f, 30.0f};
        for (float& x : prior) x = (rng() % 4 == 0) ? special[rng() % 6] : real(rng);
        std::vector<std::uint16_t> syn(static_cast<std::size_t>(rows));
        for (auto& x : syn) x = static_cast<std::uint16_t>(rng() & 1U);
        const float cap = 30.0f;
        const auto transform = [cap](float m) { return std::min(m, cap); };
        // one iteration and four iterations of each body
        for (int body = 0; body < 4; ++body) {
            const bool vertical = (body & 1) != 0;
            const int niterations = (body & 2) ? 1 : 4;
            // kernel
            std::vector<float> P(prior), R(static_cast<std::size_t>(edges), 0.0f), pr(prior);
            std::vector<float> scratch(static_cast<std::size_t>(rows + edges));
            LocalVisitArgs<float> a;
            a.geo = Geometry{rows, cols, edges, max_col, csr_ptr.data(), csr_ind.data(), csc_ptr.data(), csc_row.data(), csc_edge.data()};
            a.tile = SectorTile<float>{P.data(), R.data(), syn.data()};
            a.scratch = scratch.data();
            a.tf.cap = cap;
            a.iterations = niterations;
            a.check_interval = 0;
            a.active_mask = 1U;
            (vertical ? k.local_visit_v_minsum : k.local_visit_h_minsum)(a);
            // reference
            std::vector<float> Pr(prior), Rr(static_cast<std::size_t>(edges), 0.0f);
            const auto sign = [](float q) { return q <= 0.0f; };
            // magnitude of the message to edge e from the others' q
            const auto magnitude = [](const std::vector<float>& others) {
                float mag = std::numeric_limits<float>::max();
                for (float q : others) mag = std::min(mag, std::fabs(q));
                return mag;
            };
            for (int iteration = 0; iteration < niterations; ++iteration) {
                if (!vertical) {
                    for (int r = 0; r < rows; ++r) {
                        const int e0 = csr_ptr[static_cast<std::size_t>(r)], e1 = csr_ptr[static_cast<std::size_t>(r) + 1];
                        std::vector<float> q(static_cast<std::size_t>(e1 - e0));
                        for (int e = e0; e < e1; ++e) q[static_cast<std::size_t>(e - e0)] = Pr[static_cast<std::size_t>(csr_ind[static_cast<std::size_t>(e)])] - Rr[static_cast<std::size_t>(e)];
                        for (int e = e0; e < e1; ++e) {
                            std::vector<float> others;
                            bool neg = syn[static_cast<std::size_t>(r)] != 0;
                            for (int f = e0; f < e1; ++f) {
                                if (f == e) continue;
                                others.push_back(q[static_cast<std::size_t>(f - e0)]);
                                neg ^= sign(q[static_cast<std::size_t>(f - e0)]);
                            }
                            float msg = transform(magnitude(others));
                            if (neg) msg = -msg;
                            const int c = csr_ind[static_cast<std::size_t>(e)];
                            Pr[static_cast<std::size_t>(c)] = Pr[static_cast<std::size_t>(c)] + (msg - Rr[static_cast<std::size_t>(e)]);
                            Rr[static_cast<std::size_t>(e)] = msg;
                        }
                    }
                } else {
                    for (int c = 0; c < cols; ++c) {
                        const float p_start = Pr[static_cast<std::size_t>(c)];
                        for (int kk = csc_ptr[static_cast<std::size_t>(c)]; kk < csc_ptr[static_cast<std::size_t>(c) + 1]; ++kk) {
                            const int r = csc_row[static_cast<std::size_t>(kk)];
                            const int e = csc_edge[static_cast<std::size_t>(kk)];
                            // exclude-self over the row's q values as they were
                            // at the start of this column visit (other columns
                            // are unchanged during it)
                            std::vector<float> others;
                            bool neg = syn[static_cast<std::size_t>(r)] != 0;
                            for (int f = csr_ptr[static_cast<std::size_t>(r)]; f < csr_ptr[static_cast<std::size_t>(r) + 1]; ++f) {
                                if (f == e) continue;
                                const int cc = csr_ind[static_cast<std::size_t>(f)];
                                const float q = (cc == c ? p_start : Pr[static_cast<std::size_t>(cc)]) - Rr[static_cast<std::size_t>(f)];
                                others.push_back(q);
                                neg ^= sign(q);
                            }
                            float msg = transform(magnitude(others));
                            if (neg) msg = -msg;
                            Pr[static_cast<std::size_t>(c)] = Pr[static_cast<std::size_t>(c)] + (msg - Rr[static_cast<std::size_t>(e)]);
                            Rr[static_cast<std::size_t>(e)] = msg;
                        }
                    }
                }
            }
            const char* name = vertical ? "vertical min-sum" : "horizontal min-sum";
            expect(P == Pr, std::string(name) + " kernel == reference posteriors");
            expect(R == Rr, std::string(name) + " kernel == reference messages");
        }
    }
}

// The interface must recover messages which a strong rounded belief erases.
// Warm prior replacement must not retain the old prior's rounding residue.
void test_directed_evidence() {
    for (int requested : {1, 0}) {
        const auto k = ldpc::sector_simd::select_sector_kernels_f32(
            ldpc::runtime::CpuSimdBackend::Avx512, requested);
        const std::size_t w = static_cast<std::size_t>(k.width);
        const int ptr[] = {0, 1, 3, 3}, edges[] = {0, 1, 2};
        std::vector<float> messages(3 * w), prior(3 * w, 0), posterior(3 * w, 30), evidence(3 * w), state(4 * w, 1);
        for (std::size_t lane = 0; lane < w; ++lane) {
            messages[lane] = 1e-7f;
            messages[w + lane] = 4;
            messages[2 * w + lane] = -3;
        }
        expect(30.0f + messages[0] == 30.0f, "small evidence regression is non-vacuous");
        ldpc::sector_simd::EvidenceArgs<float> ea;
        ea.columns = 3; ea.messages = messages.data(); ea.csc_ptr = ptr; ea.csc_edge = edges;
        ea.evidence = evidence.data();
        // the same pass flags a non-finite posterior in an active lane only,
        // over every local column (the fourth is past the evidence columns)
        const std::uint32_t all = static_cast<std::uint32_t>((1ULL << w) - 1U), last = 1U << (w - 1);
        ea.posterior = state.data(); ea.posterior_columns = 4;
        for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity()}) {
            for (const std::size_t column : {std::size_t{1}, std::size_t{3}}) {
                std::fill(state.begin(), state.end(), 1.0f);
                state[column * w + w - 1] = bad;
                ea.active_mask = all; k.export_evidence(ea);
                expect(ea.nonfinite == last, "export_evidence flags a non-finite posterior in an active lane");
                ea.active_mask = all & ~last; k.export_evidence(ea);
                expect(ea.nonfinite == 0U, "export_evidence ignores a non-finite posterior in an inactive lane");
            }
        }
        ldpc::sector_simd::InstallArgs<float> ia;
        ia.columns = 3; ia.edges = 3; ia.posterior = posterior.data(); ia.new_prior = prior.data();
        ia.messages = messages.data(); ia.csc_ptr = ptr; ia.csc_edge = edges; ia.warm = true;
        k.install_prior(ia);
        for (std::size_t lane = 0; lane < w; ++lane) {
            expect(evidence[lane] == 1e-7f && posterior[lane] == 1e-7f,
                    "directed evidence and warm rebuild preserve weak messages");
            expect(evidence[w + lane] == 1 && posterior[w + lane] == 1,
                    "signed check messages reduce in CSC order");
            expect(evidence[2 * w + lane] == 0 && posterior[2 * w + lane] == 0,
                    "empty column has no extrinsic evidence");
        }
    }
}

template <typename Q>
void test_quantized_local_kernel() {
    using namespace ldpc;
    const int max = std::numeric_limits<Q>::max();
    const auto q = sector_detail::make_quantization<Q>(std::is_same_v<Q, std::int8_t> ? 1 : 6,
        30.0, 0.5, 0.75, 20.0);
    expect(q.quantize(0.0) == 0 && q.quantize(-0.0) == 0, "quantised neutral priors are exactly zero");
    expect(q.quantize(2.5 * ensemble_simd::fixed_point_step(q.frac_bits)) == 2 &&
        q.quantize(1.5 * ensemble_simd::fixed_point_step(q.frac_bits)) == 2, "quantisation ties to even");
    expect(q.quantize(0.5 * ensemble_simd::fixed_point_step(q.frac_bits)) == 1 &&
        q.quantize(-0.25 * ensemble_simd::fixed_point_step(q.frac_bits)) == -1 &&
        q.quantize_magnitude(0.5 * ensemble_simd::fixed_point_step(q.frac_bits)) == 0,
        "a nonzero prior below half a step keeps its sign; a transform magnitude does not");
    expect(q.update_posterior(static_cast<Q>(max), static_cast<Q>(max), static_cast<Q>(max)) == max,
        "quantised replacement keeps widened cancellation");
    expect(q.add_message(q.add_message(static_cast<Q>(max), static_cast<Q>(max)), static_cast<Q>(-max)) == 0,
        "warm CSC recurrence saturates each stored addition");
    auto clamp = [=](int value) { return std::clamp(value, -max, max); };
    // A degree-one row, repeated saturated minima, cycles, a zero-degree
    // column, and a partial lane mask all appear in this fixed geometry.
    const int rp[] = {0, 1, 4, 7, 10}, ci[] = {0, 0, 1, 2, 1, 2, 3, 0, 2, 3};
    const int cp[] = {0, 3, 5, 8, 10, 10}, cr[] = {0, 1, 3, 1, 2, 1, 2, 3, 2, 3};
    const int ce[] = {0, 1, 7, 2, 4, 3, 5, 8, 6, 9};
    std::mt19937 rng(713);
    // every runnable integer table: the lane tables and the width-1 tables
    // paired with the single-shot float table
    for (const auto cap : {runtime::CpuSimdBackend::Scalar, runtime::CpuSimdBackend::Avx2,
                           runtime::CpuSimdBackend::Avx512}) for (const bool single : {false, true}) {
        const auto fk = single ? sector_simd::select_sector_single_kernels_f32(cap)
                               : sector_simd::select_sector_kernels_f32(cap, 0);
        const auto k = [&] {
            if constexpr (std::is_same_v<Q, std::int8_t>)
                return single ? sector_simd::select_sector_single_kernels_i8(fk.isa) : sector_simd::select_sector_kernels_i8(fk.isa);
            else return single ? sector_simd::select_sector_single_kernels_i16(fk.isa) : sector_simd::select_sector_kernels_i16(fk.isa);
        }();
        expect(k.width == fk.width, "integer and interface lane widths agree");
        const auto w = static_cast<std::size_t>(k.width);
        for (bool vertical : {false, true}) for (unsigned trial = 0; trial < 24; ++trial) {
            std::vector<Q> p(5U*w), r(10U*w), scratch(14U*w);
            std::vector<std::uint16_t> target(4);
            for (auto& value : p) value = static_cast<Q>(static_cast<int>(rng() % static_cast<unsigned>(2*max+1)) - max);
            for (auto& value : r) value = static_cast<Q>(static_cast<int>(rng() % static_cast<unsigned>(2*max+1)) - max);
            for (auto& value : target) value = static_cast<std::uint16_t>(rng() & ((1U << k.width)-1U));
            if (trial == 0) { std::fill(p.begin(), p.end(), Q(0)); std::fill(r.begin(), r.end(), Q(0)); }
            auto expected_p = p, expected_r = r;
            const auto active = static_cast<std::uint32_t>(trial % 2 ? 0x5555U : 0xFFFFU) & ((1U << k.width)-1U);
            auto message = [&](int row, int excluded, std::size_t lane, int old_p) {
                int magnitude = max;
                bool negative = ((static_cast<unsigned>(target[static_cast<std::size_t>(row)]) >> lane) & 1U) != 0;
                for (int edge = rp[row]; edge < rp[row+1]; ++edge) if (edge != excluded) {
                    const auto index = static_cast<std::size_t>(ci[edge])*w + lane;
                    const int posterior = vertical && ci[edge] == ci[excluded] ? old_p : expected_p[index];
                    const int incoming = clamp(posterior - expected_r[static_cast<std::size_t>(edge)*w+lane]);
                    magnitude = std::min(magnitude, std::abs(incoming)); negative ^= incoming <= 0;
                }
                if (rp[row+1]-rp[row] != 1) {
                    magnitude = std::max(0, magnitude-static_cast<int>(q.offset));
                    if (q.normalization_q15 != 0) magnitude = (magnitude*q.normalization_q15 + 16384) >> 15;
                }
                if (q.clamp > 0) magnitude = std::min(magnitude, static_cast<int>(q.clamp));
                magnitude = std::min(magnitude, static_cast<int>(q.cap));
                return negative ? -magnitude : magnitude;
            };
            for (std::size_t lane=0; lane<w; ++lane) if ((active >> lane) & 1U) {
                if (!vertical) {
                    for (int row=0; row<4; ++row) {
                        std::array<int,3> proposed{};
                        for (int e=rp[row]; e<rp[row+1]; ++e) proposed[static_cast<std::size_t>(e-rp[row])] = message(row,e,lane,0);
                        for (int e=rp[row]; e<rp[row+1]; ++e) {
                            const auto bit=static_cast<std::size_t>(ci[e])*w+lane, edge=static_cast<std::size_t>(e)*w+lane;
                            const int value=proposed[static_cast<std::size_t>(e-rp[row])];
                            expected_p[bit]=static_cast<Q>(clamp(expected_p[bit]+value-expected_r[edge])); expected_r[edge]=static_cast<Q>(value);
                        }
                    }
                } else {
                    for (int col=0; col<5; ++col) {
                        const auto bit=static_cast<std::size_t>(col)*w+lane;
                        const int old_p=expected_p[bit];
                        for (int j=cp[col]; j<cp[col+1]; ++j) {
                            const auto edge=static_cast<std::size_t>(ce[j])*w+lane;
                            const int value=message(cr[j],ce[j],lane,old_p);
                            expected_p[bit]=static_cast<Q>(clamp(expected_p[bit]+value-expected_r[edge])); expected_r[edge]=static_cast<Q>(value);
                        }
                    }
                }
            }
            sector_simd::LocalVisitArgs<Q> a;
            a.geo={4,5,10,3,rp,ci,cp,cr,ce};
            a.tile.posterior=p.data(); a.tile.messages=r.data(); a.tile.syndrome=target.data();
            a.scratch=scratch.data();
            a.tf.cap=q.cap; a.tf.offset=q.offset; a.tf.clamp=q.clamp;
            a.tf.normalization_q15=q.normalization_q15; a.tf.storage_cap=q.storage_cap; a.tf.default_transform=false;
            a.active_mask=active; a.iterations=1; a.check_interval=0;
            (vertical?k.local_visit_v_minsum:k.local_visit_h_minsum)(a);
            expect(p==expected_p && r==expected_r, "quantised H/V SIMD body matches independent saturated integer recurrence q"+std::to_string(sizeof(Q))+" "+k.name+" w"+std::to_string(w)+" v"+std::to_string(vertical)+" trial"+std::to_string(trial));
        }
    }
}

// The x86 width-1 integer tables: a row's edges in vector lanes on an int32 posterior (sector_row_lanes.inc) against
// the scalar body. Rows of degree 1 to 65, ties, saturated codes, two transforms, a permuted order, one and three
// iterations, and every period of the local check. The buffer shows that the row lanes ran.
// The quantised install from integer priors against the scalar body: columns of degree 0 to 9, codes at the rails,
// every edge order, and the array's last codes, which a dword read would pass.
template <typename Q>
void test_code_install_columns() {
    using namespace ldpc;
    using runtime::CpuSimdBackend;
    const auto select = [](bool single, CpuSimdBackend isa) {
        if constexpr (std::is_same_v<Q, std::int8_t>)
            return single ? sector_simd::select_sector_single_kernels_i8(isa) : sector_simd::select_sector_kernels_i8(isa);
        else return single ? sector_simd::select_sector_single_kernels_i16(isa) : sector_simd::select_sector_kernels_i16(isa);
    };
    const auto ref = select(false, CpuSimdBackend::Scalar);
    std::vector<sector_simd::Kernels<Q>> tables;
    // (the Neon cap reaches the NEON object's tables on AArch64 and no vector table elsewhere)
    for (const auto cap : {CpuSimdBackend::Avx2, CpuSimdBackend::Avx512, CpuSimdBackend::Neon}) {
        const auto isa = sector_simd::select_sector_single_kernels_f32(cap).isa;
        if (isa != CpuSimdBackend::Avx2 && isa != CpuSimdBackend::Avx512 && isa != CpuSimdBackend::Neon) continue;
        const auto k = select(true, isa);
        if (std::none_of(tables.begin(), tables.end(), [&](const auto& t) { return std::string(t.name) == k.name; }))
            tables.push_back(k);
    }
    std::mt19937 rng(9311 + static_cast<unsigned>(sizeof(Q)));
    const int rail = std::numeric_limits<Q>::max();
    // The quantised install from integer priors, cold and warm, initial codes and code-interface codes, at the
    // rails (the per-addition saturation decides the posterior), against the scalar body.
    int installs = 0;
    for (const int columns : {1, 8, 9, 16, 17, 40}) for (int trial = 0; trial < 24; ++trial) {
        std::vector<int> ptr{0}, edge;
        for (int c = 0; c < columns; ++c) {
            const int degree = static_cast<int>(rng() % 10U);
            for (int k = 0; k < degree; ++k) edge.push_back(0);
            ptr.push_back(static_cast<int>(edge.size()));
        }
        const int edges = static_cast<int>(edge.size()) + static_cast<int>(rng() % 3U);
        std::vector<int> ids(static_cast<std::size_t>(edges));
        std::iota(ids.begin(), ids.end(), 0);
        std::shuffle(ids.begin(), ids.end(), rng);
        for (std::size_t i = 0; i < edge.size(); ++i) edge[i] = ids[i];
        const auto code = [&] { return static_cast<Q>(rng() % 4U == 0 ? (rng() & 1U ? rail : -rail)
                                                      : static_cast<int>(rng() % static_cast<unsigned>(2 * rail + 1)) - rail); };
        std::vector<Q> messages(static_cast<std::size_t>(edges)), prior(static_cast<std::size_t>(columns));
        for (auto& m : messages) m = code();
        for (auto& x : prior) x = code();
        auto q = sector_detail::make_quantization<Q>(std::is_same_v<Q, std::int8_t> ? 1 : 6, 30.0, 0.0, 1.0, 0.0);
        if (trial % 3 == 0) q.storage_cap = static_cast<Q>(rail / 2);
        const bool warm = trial % 2 == 0, initial = trial % 4 < 2;
        std::vector<Q> previous(prior.size());
        for (auto& x : previous) x = code();
        const auto run = [&](const sector_simd::Kernels<Q>& k, bool delta) {
            std::vector<Q> post(static_cast<std::size_t>(columns), Q(0x33)), msg = messages;
            sector_simd::QuantizedInstallArgs<Q, float> ia;
            ia.columns = columns; ia.edges = edges; ia.posterior = post.data(); ia.messages = msg.data();
            (initial ? ia.initial_prior : ia.code_prior) = prior.data();
            ia.csc_ptr = ptr.data(); ia.csc_edge = edge.data(); ia.quantization = &q; ia.warm = warm;
            ia.previous_prior = delta ? previous.data() : nullptr;
            k.install_quantized_f32(ia);
            post.insert(post.end(), msg.begin(), msg.end());
            return post;
        };
        for (const bool delta : {false, true}) {
            const auto wanted = run(ref, delta);
            for (const auto& k : tables) {
                expect(run(k, delta) == wanted, "integer install columns and prior deltas equal the scalar body " +
                                               std::string(k.name) + " trial " + std::to_string(trial));
                ++installs;
            }
        }
    }
    std::cout << "  integer install columns q" << sizeof(Q) << ": " << installs << " installs == scalar body\n";
}

template <typename Q>
void test_integer_row_lanes() {
    using namespace ldpc;
    using runtime::CpuSimdBackend;
    const auto select = [](bool single, CpuSimdBackend isa) {
        if constexpr (std::is_same_v<Q, std::int8_t>)
            return single ? sector_simd::select_sector_single_kernels_i8(isa) : sector_simd::select_sector_kernels_i8(isa);
        else return single ? sector_simd::select_sector_single_kernels_i16(isa) : sector_simd::select_sector_kernels_i16(isa);
    };
    const auto ref = select(false, CpuSimdBackend::Scalar);
    expect(std::string(ref.name) == "scalar" && ref.width == 1, "the integer reference is the scalar body");
    std::vector<sector_simd::Kernels<Q>> tables;
    // (the Neon cap reaches the NEON object's tables on AArch64 and no vector table elsewhere)
    for (const auto cap : {CpuSimdBackend::Avx2, CpuSimdBackend::Avx512, CpuSimdBackend::Neon}) {
        const auto isa = sector_simd::select_sector_single_kernels_f32(cap).isa;
        if (isa != CpuSimdBackend::Avx2 && isa != CpuSimdBackend::Avx512 && isa != CpuSimdBackend::Neon) continue;
        const auto k = select(true, isa);
        if (std::none_of(tables.begin(), tables.end(), [&](const auto& t) { return std::string(t.name) == k.name; }))
            tables.push_back(k);
    }
    if (tables.empty()) {
        std::cout << "  integer row lanes q" << sizeof(Q) << ": no x86 width-1 table on this host\n";
        return;
    }
    // Both sides of every register-block boundary, including the switch to row scratch.
    constexpr int degrees[] = {1, 2, 3, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 47, 48, 49, 63, 64, 65};
    constexpr int rows = static_cast<int>(std::size(degrees)), columns = 80;
    std::mt19937 rng(9137 + static_cast<unsigned>(sizeof(Q)));
    std::vector<int> fracs = std::is_same_v<Q, std::int8_t> ? std::vector<int>{1, 3} : std::vector<int>{6};
    int visits = 0;
    int outcomes[2] = {};  // final states that pass and fail the gathered check
    for (const int frac : fracs) for (const bool plain : {true, false}) {
        const auto q = plain ? sector_detail::make_quantization<Q>(frac, 30.0, 0.0, 1.0, 0.0)
                             : sector_detail::make_quantization<Q>(frac, 30.0, 0.5, 0.75, 20.0);
        const int max = q.storage_cap;
        for (int trial = 0; trial < 16; ++trial) {
            std::vector<int> order_of_degrees(degrees, degrees + rows);
            std::shuffle(order_of_degrees.begin(), order_of_degrees.end(), rng);
            std::vector<int> rp{0}, ci, all(columns);
            std::iota(all.begin(), all.end(), 0);
            for (const int d : order_of_degrees) {
                std::shuffle(all.begin(), all.end(), rng);
                ci.insert(ci.end(), all.begin(), all.begin() + d);
                rp.push_back(static_cast<int>(ci.size()));
            }
            const int edges = rp.back();
            std::vector<int> cp(columns + 1, 0), cr(static_cast<std::size_t>(edges));
            for (const int c : ci) ++cp[static_cast<std::size_t>(c) + 1];
            for (int c = 0; c < columns; ++c) cp[static_cast<std::size_t>(c) + 1] += cp[static_cast<std::size_t>(c)];
            {
                std::vector<int> fill(cp.begin(), cp.end() - 1);
                for (int row = 0; row < rows; ++row)
                    for (int e = rp[static_cast<std::size_t>(row)]; e < rp[static_cast<std::size_t>(row) + 1]; ++e)
                        cr[static_cast<std::size_t>(fill[static_cast<std::size_t>(ci[static_cast<std::size_t>(e)])]++)] = row;
            }
            const auto value = [&]() {
                const unsigned pick = rng() % 4U;
                if (pick == 0) return (rng() & 1U) ? max : -max;
                if (pick == 1) return static_cast<int>(rng() % 5U) - 2;
                return static_cast<int>(rng() % static_cast<unsigned>(2 * max + 1)) - max;
            };
            std::vector<Q> p(columns), r(static_cast<std::size_t>(edges));
            for (auto& x : p) x = static_cast<Q>(value());
            for (auto& x : r) x = static_cast<Q>(value());
            std::vector<std::uint16_t> syndrome(rows);
            for (auto& x : syndrome) x = static_cast<std::uint16_t>(rng() & 1U);
            std::vector<std::uint8_t> bytes(syndrome.begin(), syndrome.end());
            std::vector<int> order(rows);
            std::iota(order.begin(), order.end(), 0);
            std::shuffle(order.begin(), order.end(), rng);
            const int iterations = trial % 2 ? 3 : 1, interval = trial % 3;
            const bool permuted = (trial / 4) % 2 != 0;
            const auto args = [&](std::vector<Q>& post, std::vector<Q>& msg) {
                sector_simd::LocalVisitArgs<Q> a;
                a.geo = {rows, columns, edges, 0, rp.data(), ci.data(), cp.data(), cr.data(), nullptr};
                a.tile.posterior = post.data(); a.tile.messages = msg.data(); a.tile.syndrome = syndrome.data();
                a.tf.cap = q.cap; a.tf.offset = q.offset; a.tf.clamp = q.clamp;
                a.tf.normalization_q15 = q.normalization_q15; a.tf.storage_cap = q.storage_cap;
                a.tf.default_transform = q.offset == 0 && q.clamp == 0 && q.normalization_q15 == 0;
                a.order = permuted ? order.data() : nullptr;
                a.iterations = iterations; a.check_interval = interval; a.active_mask = 1U;
                return a;
            };
            auto pr = p, rr = r;
            auto ar = args(pr, rr);
            std::vector<Q> history(columns);
            if (trial % 3) ar.history = history.data();
            ref.local_visit_h_minsum(ar);
            {
                bool open = false;
                for (int row = 0; row < rows && !open; ++row) {
                    unsigned parity = bytes[static_cast<std::size_t>(row)];
                    for (int e = rp[static_cast<std::size_t>(row)]; e < rp[static_cast<std::size_t>(row) + 1]; ++e)
                        parity ^= pr[static_cast<std::size_t>(ci[static_cast<std::size_t>(e)])] <= 0 ? 1U : 0U;
                    open = parity != 0;
                }
                ++outcomes[open];
            }
            for (const auto& k : tables) for (const bool staged : {true, false}) {
                auto pk = p, rk = r;
                std::vector<std::int32_t> p32(columns, 0x5A5A5A5A), stash(columns, 0x5A5A5A5A);
                auto ak = args(pk, rk);
                std::vector<Q> observed(columns);
                if (ar.history) ak.history = observed.data();
                if (staged) { ak.tile.posterior32 = p32.data(); ak.tile.row_stash = stash.data(); }
                ak.tile.syndrome_bytes = bytes.data();
                k.local_visit_h_minsum(ak);
                const std::string label = std::string(k.name) + " q" + std::to_string(sizeof(Q)) + " f" +
                    std::to_string(frac) + (plain ? " plain" : " transform") + " staged" + std::to_string(staged) +
                    " trial" + std::to_string(trial);
                expect(pk == pr && rk == rr && observed == history && ak.satisfied_mask == ar.satisfied_mask &&
                        ak.iterations_executed == ar.iterations_executed && ak.active_lane_iterations == ar.active_lane_iterations,
                        "integer row lanes equal the scalar body " + label);
                // (the NEON int16 edge table updates the narrow posterior: it stages nothing)
                if (staged && std::string(k.name) != "neon-w1-edge")
                    expect(std::equal(pk.begin(), pk.end(), p32.begin(), [](Q a, std::int32_t b) { return a == b; }),
                            "the row lanes ran on the staged posterior " + label);
                ++visits;
            }
        }
    }
    expect(outcomes[1] > 0, "the row-lanes visits end unsatisfied");
    for (const auto& k : tables) {
        if (k.isa == CpuSimdBackend::Neon) {
            // The largest row the NEON edge table caches, its partial register, and the per-edge fallback.
            for (const int degree : {255, 256, 257}) {
                std::vector<int> ind(static_cast<std::size_t>(degree));
                std::iota(ind.begin(), ind.end(), 0);
                std::shuffle(ind.begin(), ind.end(), rng);
                const int ptr[] = {0, degree};
                const std::uint16_t target[] = {1};
                std::vector<Q> post(ind.size()), msg(ind.size()), history(ind.size());
                for (std::size_t j = 0; j < ind.size(); ++j) {
                    post[j] = static_cast<Q>(static_cast<int>(j % 97U) - 48);
                    msg[j] = static_cast<Q>(static_cast<int>(j % 83U) - 41);
                }
                auto expected_post = post, expected_msg = msg, expected_history = history;
                sector_simd::LocalVisitArgs<Q> a;
                a.geo = {1, degree, degree, 0, ptr, ind.data(), nullptr, nullptr, nullptr};
                a.tile.syndrome = target;
                a.active_mask = 1; a.iterations = 2; a.check_interval = 0;
                a.tile.posterior = expected_post.data(); a.tile.messages = expected_msg.data(); a.history = expected_history.data();
                ref.local_visit_h_minsum(a);
                a.tile.posterior = post.data(); a.tile.messages = msg.data(); a.history = history.data();
                k.local_visit_h_minsum(a);
                expect(post == expected_post && msg == expected_msg && history == expected_history,
                        "NEON row-cache boundary equals scalar at degree " + std::to_string(degree));
            }
        }
        // an inactive lane is never touched
        std::vector<Q> post{1, -2}, msg{3};
        const int rp[] = {0, 1}, ci[] = {1};
        std::vector<std::uint16_t> syndrome{1};
        const std::uint8_t bytes[] = {1};
        std::vector<std::int32_t> p32(2), stash(16);
        sector_simd::LocalVisitArgs<Q> a;
        a.geo = {1, 2, 1, 0, rp, ci, nullptr, nullptr, nullptr};
        a.tile.posterior = post.data(); a.tile.messages = msg.data(); a.tile.syndrome = syndrome.data();
        a.tile.posterior32 = p32.data(); a.tile.row_stash = stash.data(); a.tile.syndrome_bytes = bytes;
        a.tf.cap = 10; a.tf.storage_cap = 20; a.tf.default_transform = true;
        a.iterations = 2; a.check_interval = 1; a.active_mask = 0U;
        k.local_visit_h_minsum(a);
        expect(post == std::vector<Q>{1, -2} && msg == std::vector<Q>{3} && a.iterations_executed == 0 &&
                a.satisfied_mask == 0, "integer row lanes skip an inactive lane " + std::string(k.name));
    }
    std::cout << "  integer row lanes q" << sizeof(Q) << ": " << tables.size() << " table(s) == scalar body over "
              << visits << " visits; final states pass " << outcomes[0] << ", fail " << outcomes[1] << "\n";
}

// The width-1 local check against its definition: every row's parity of v <= 0 is its target. Each form of the columns,
// widths on both sides of 64 columns and of the block of 1024, values at zero, one and the limits, targets that hold and
// that miss in one row.
template <typename Q>
void test_local_satisfied() {
    using namespace ldpc;
    using runtime::CpuSimdBackend;
    const auto select = [](CpuSimdBackend isa) {
        if constexpr (std::is_same_v<Q, std::int8_t>) return sector_simd::select_sector_single_kernels_i8(isa);
        else return sector_simd::select_sector_single_kernels_i16(isa);
    };
    std::mt19937 rng(4021);
    std::set<std::string> names;
    int held = 0, failed = 0;
    const auto check = [&](const auto& satisfied, const std::string& label, auto word) {
        using P = decltype(word);
        for (const int columns : {1, 15, 16, 63, 64, 65, 127, 128, 200, 263, 1500}) for (const unsigned ones : {0U, 3U, 30U}) {
            const int rows = std::min(columns, 300) / 3 + 1;
            std::vector<int> ptr{0}, ind;
            for (int c = 0; c < columns; ++c) {
                std::set<int> entries;
                for (int k = 0; k < 3; ++k) entries.insert(static_cast<int>(rng() % static_cast<unsigned>(rows)));
                ind.insert(ind.end(), entries.begin(), entries.end());
                ptr.push_back(static_cast<int>(ind.size()));
            }
            std::vector<P> posterior(static_cast<std::size_t>(columns));
            std::vector<std::uint8_t> parity(static_cast<std::size_t>(rows));
            for (int c = 0; c < columns; ++c) {
                const bool one = rng() % 100U < ones;
                const P set[] = {P(0), P(-1), std::numeric_limits<P>::min()}, clear[] = {P(1), P(2), std::numeric_limits<P>::max()};
                posterior[static_cast<std::size_t>(c)] = (one ? set : clear)[rng() % 3U];
                for (int k = ptr[static_cast<std::size_t>(c)]; one && k < ptr[static_cast<std::size_t>(c) + 1]; ++k)
                    parity[static_cast<std::size_t>(ind[static_cast<std::size_t>(k)])] ^= 1U;
            }
            sector_simd::Geometry g{rows, columns, static_cast<int>(ind.size()), 3, nullptr, nullptr, ptr.data(), ind.data(), nullptr};
            std::vector<std::uint64_t> packed(static_cast<std::size_t>(columns));
            for (const bool words : {false, true}) {  // the scatter over the columns' rows, then the packed columns
                if (words && rows > 64) continue;
                if (words) {
                    for (int c = 0; c < columns; ++c)
                        for (int k = ptr[static_cast<std::size_t>(c)]; k < ptr[static_cast<std::size_t>(c) + 1]; ++k)
                            packed[static_cast<std::size_t>(c)] |= std::uint64_t{1} << ind[static_cast<std::size_t>(k)];
                    g.packed_columns = packed.data();
                }
                for (int row = -1; row < rows; ++row) {  // -1: the decisions' own parity
                    auto target = parity;
                    if (row >= 0) target[static_cast<std::size_t>(row)] ^= 1U;
                    g.packed_syndrome = 0;
                    for (int r = 0; words && r < rows; ++r)
                        g.packed_syndrome |= std::uint64_t{target[static_cast<std::size_t>(r)]} << r;
                    expect(satisfied(g, posterior.data(), target.data()) == (row < 0),
                            label + (row < 0 ? ": the decisions' own parity holds" : ": one open row fails"));
                    ++(row < 0 ? held : failed);
                }
            }
        }
    };
    for (const auto cap : {CpuSimdBackend::Scalar, CpuSimdBackend::Avx2, CpuSimdBackend::Avx512, CpuSimdBackend::Neon}) {
        const auto k = select(sector_simd::select_sector_single_kernels_f32(cap).isa);  // what this host runs under the cap
        if (!names.insert(k.name).second) continue;
        check(k.local_satisfied_i16, std::string(k.name) + " i16", std::int16_t(0));
        check(k.local_satisfied_i32, std::string(k.name) + " i32", std::int32_t(0));
    }
    std::cout << "  width-1 local check q" << sizeof(Q) << ": " << names.size() << " table(s), " << held << " satisfied and "
              << failed << " open states == the row parities\n";
}

// The first checkpoint's screens against their definitions. code_threshold_groups lists the groups whose evidence is
// below their limit; code_threshold_initial marks a group and its parent's other group where a lane has negative
// evidence and a parent below its bounds. Lengths about the block widths, ties, extremes, empty and large groups.
template <typename Q>
void test_threshold_screens() {
    using namespace ldpc;
    using runtime::CpuSimdBackend;
    constexpr int low = std::numeric_limits<Q>::min(), cap_code = std::numeric_limits<Q>::max();
    std::mt19937 rng(6133);
    const auto draw = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<unsigned>(hi - lo + 1)); };
    std::set<std::string> single_names, wide_names;
    long listed = 0, passed = 0, alone = 0, paired = 0, unmarked = 0;

    const auto check_groups = [&](const sector_simd::Kernels<Q>& k) {
        for (int columns = 0; columns <= 263; columns = columns < 140 ? columns + 1 : columns + 41) for (int kind = 0; kind < 4; ++kind) {
            std::vector<Q> evidence(static_cast<std::size_t>(columns)), limit(evidence.size());
            std::vector<int> want, groups(evidence.size());
            const int span = kind == 0 ? 1 : kind == 1 ? 20 : cap_code;
            const auto value = [&] { return static_cast<Q>(kind == 3 ? (rng() % 2U ? low : cap_code) : draw(-span, span)); };
            for (std::size_t c = 0; c < evidence.size(); ++c) {
                evidence[c] = value();
                limit[c] = rng() % 4U ? value() : evidence[c];
                if (evidence[c] < limit[c]) want.push_back(static_cast<int>(c));
            }
            const int count = k.code_threshold_groups(evidence.data(), limit.data(), columns, groups.data());
            expect(count == static_cast<int>(want.size()) && std::equal(want.begin(), want.end(), groups.begin()),
                    std::string(k.name) + ": the groups below their limit, " + std::to_string(columns) + " columns");
            listed += count;
            passed += columns - count;
        }
    };

    const auto check_initial = [&](const sector_simd::Kernels<Q>& k) {
        const std::size_t W = static_cast<std::size_t>(k.width);
        const int sizes[][2] = {{1, 1}, {1, 5}, {5, 1}, {2, 2}, {3, 9}, {16, 17}, {33, 20}};
        for (int trial = 0; trial < 140; ++trial) {
            const int* columns = sizes[trial % 7];
            const int parents = trial % 5 == 4 ? 400 : draw(1, 6 * columns[0]), cap = trial % 3 ? draw(2, 40) : cap_code;
            std::vector<std::int32_t> bound(static_cast<std::size_t>(cap) + 1U);
            for (auto& b : bound) b = draw(0, cap);
            if (trial % 3 == 1) bound[0] = 0;
            std::vector<int> group[2], ptr[2], ind[2], list[2];
            std::vector<Q> evidence[2], lambda(static_cast<std::size_t>(parents));
            std::vector<std::int32_t> scratch[2];
            std::vector<std::uint8_t> marked[2], want_marked[2];
            std::vector<int> want[2];
            const unsigned negatives = trial % 4 == 0 ? 3U : 40U, rare = trial % 2 ? 40U : 4U;  // percent of the lanes, parents a mark
            for (int s = 0; s < 2; ++s) {
                const std::size_t n = static_cast<std::size_t>(columns[s]);
                for (int j = 0; j < parents; ++j)
                    group[s].push_back(rng() % 5U == 0 ? -1 : trial % 5 == 4 && rng() % 2U ? 0 : draw(0, columns[s] - 1));
                ptr[s].push_back(0);
                for (int g = 0; g < columns[s]; ++g) {
                    for (int j = 0; j < parents; ++j) if (group[s][static_cast<std::size_t>(j)] == g) ind[s].push_back(j);
                    ptr[s].push_back(static_cast<int>(ind[s].size()));
                }
                evidence[s].resize(n * W);
                for (auto& e : evidence[s]) e = static_cast<Q>(rng() % 100U < negatives ? -draw(1, cap) : draw(0, cap));
                scratch[s].resize(n * W);
                marked[s].resize(n);
                want_marked[s].resize(n);
                list[s].resize(n);
            }
            // One lane's sum of the bounds for parent j of sector s, or a value below every prior where its evidence is not negative.
            const auto sum = [&](int s, int j, std::size_t l) {
                const auto at = [&](int t, int g) { return static_cast<int>(evidence[t][static_cast<std::size_t>(g) * W + l]); };
                const int a = group[s][static_cast<std::size_t>(j)], b = group[1 - s][static_cast<std::size_t>(j)];
                if (a < 0 || at(s, a) >= 0) return low - 1;
                return bound[static_cast<std::size_t>(-at(s, a))] + (b < 0 ? 0 : bound[static_cast<std::size_t>(std::max(-at(1 - s, b), 0))]);
            };
            for (int j = 0; j < parents; ++j) {
                int most = 0;
                for (std::size_t l = 0; l < W; ++l) most = std::max({most, sum(0, j, l), sum(1, j, l)});
                const int prior = rng() % rare ? most + draw(0, 1) : rng() % 8U ? most - 1 : low;  // no lane below it, or one
                lambda[static_cast<std::size_t>(j)] = static_cast<Q>(std::min(prior, cap_code));
            }
            const auto mark = [&](int s, int g) {
                if (std::exchange(want_marked[s][static_cast<std::size_t>(g)], std::uint8_t{1}) == 0U) want[s].push_back(g);
            };
            for (int s = 0; s < 2; ++s) for (const int j : ind[s]) {
                bool hit = false;
                for (std::size_t l = 0; l < W; ++l) hit = hit || lambda[static_cast<std::size_t>(j)] < sum(s, j, l);
                if (!hit) continue;
                const int b = group[1 - s][static_cast<std::size_t>(j)];
                mark(s, group[s][static_cast<std::size_t>(j)]);
                if (b >= 0) mark(1 - s, b);
                ++(b >= 0 ? paired : alone);
            }
            sector_simd::ThresholdArgs<Q> a;
            for (int s = 0; s < 2; ++s) {
                a.columns[s] = columns[s];
                a.evidence[s] = evidence[s].data();
                a.group_parent_ptr[s] = ptr[s].data();
                a.group_parent_ind[s] = ind[s].data();
                a.other_group[s] = group[1 - s].data();
                a.scratch[s] = scratch[s].data();
                a.marked[s] = marked[s].data();
                a.list[s] = list[s].data();
            }
            a.lambda = lambda.data();
            a.bound = bound.data();
            k.code_threshold_initial(a);
            for (int s = 0; s < 2; ++s) {
                expect(marked[s] == want_marked[s] && a.count[s] == static_cast<int>(want[s].size()) &&
                            std::equal(want[s].begin(), want[s].end(), list[s].begin()),
                        std::string(k.name) + ": the first threshold's marks, trial " + std::to_string(trial));
                unmarked += columns[s] - static_cast<long>(want[s].size());
            }
        }
    };

    for (const auto cap : {CpuSimdBackend::Scalar, CpuSimdBackend::Avx2, CpuSimdBackend::Avx512, CpuSimdBackend::Neon}) {
        // what this host runs under the cap
        const auto single_isa = sector_simd::select_sector_single_kernels_f32(cap).isa, wide_isa = sector_simd::select_sector_kernels_f32(cap, 0).isa;
        sector_simd::Kernels<Q> single, wide;
        if constexpr (std::is_same_v<Q, std::int8_t>) {
            single = sector_simd::select_sector_single_kernels_i8(single_isa);
            wide = sector_simd::select_sector_kernels_i8(wide_isa);
        } else {
            single = sector_simd::select_sector_single_kernels_i16(single_isa);
            wide = sector_simd::select_sector_kernels_i16(wide_isa);
        }
        expect((single.code_threshold_groups != nullptr) == (single.isa != CpuSimdBackend::Scalar), "every vector width-1 table lists groups");
        expect((wide.code_threshold_initial != nullptr) == (wide.width > 1), "every table of several lanes marks the first threshold");
        if (single.code_threshold_groups && single_names.insert(single.name).second) check_groups(single);
        if (wide.code_threshold_initial && wide_names.insert(std::string(wide.name) + " of " + std::to_string(wide.width)).second) check_initial(wide);
    }
    expect(single_names.empty() || (listed > 0 && passed > 0), "threshold screens: groups on both sides of the limit");
    expect(wide_names.empty() || (alone > 0 && paired > 0 && unmarked > 0), "threshold screens: every kind of mark");
    std::cout << "  first-checkpoint screens q" << sizeof(Q) << ":";
    for (const auto& names : {single_names, wide_names}) for (const auto& name : names) std::cout << " " << name;
    std::cout << "; " << listed << " groups listed, " << passed << " not; marks from " << alone << " parents of one sector and "
              << paired << " of both, " << unmarked << " groups unmarked == the definitions\n";
}

// The integer install and evidence entries of every table against the plain loops, bit for bit: float and double
// sources, cold, warm and cycle-0 installs, the warm prior delta; signed zeros, rounding ties, saturation, infinities
// and subnormals.
template <typename Q, typename P>
void check_quantized_install_export(const ldpc::sector_simd::Kernels<Q>& k,
                                    const ldpc::sector_detail::Quantization<Q>& q, std::mt19937& rng) {
    using namespace ldpc;
    const int max = q.storage_cap;
    const std::size_t w = static_cast<std::size_t>(k.width);
    // columns 0..5; column 5 has no edge; edge order is not CSC order
    const int cp[] = {0, 2, 3, 6, 7, 9, 9}, ce[] = {4, 0, 8, 1, 5, 2, 7, 3, 6};
    constexpr int columns = 6, edges = 9;
    const double step = std::ldexp(1.0, -q.frac_bits);
    const double specials[] = {0.0, -0.0, 0.5 * step, -0.5 * step, 1.5 * step, -2.5 * step, 3.5 * step,
        (max + 0.5) * step, -(max + 0.5) * step, (max - 0.5) * step, -(max - 0.5) * step, max * step,
        1e30, -1e30, 1e-40, -1e-40, std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(), 7.0e5, -3.25};
    std::uniform_real_distribution<double> uniform(-1.5 * max * step, 1.5 * max * step);
    for (int trial = 0; trial < 12; ++trial) {
        std::vector<P> prior(static_cast<std::size_t>(columns) * w);
        for (std::size_t i = 0; i < prior.size(); ++i) {
            const std::size_t s = (i + static_cast<std::size_t>(trial) * 5U) % (2U * std::size(specials));
            prior[i] = static_cast<P>(s < std::size(specials) ? specials[s] : uniform(rng));
        }
        std::vector<Q> initial(columns), messages(static_cast<std::size_t>(edges) * w);
        for (auto& value : initial) value = static_cast<Q>(static_cast<int>(rng() % static_cast<unsigned>(2 * max + 1)) - max);
        for (auto& value : messages) value = static_cast<Q>(static_cast<int>(rng() % static_cast<unsigned>(2 * max + 1)) - max);
        if (trial == 1) std::fill(messages.begin(), messages.end(), static_cast<Q>(max));
        if (trial == 2) std::fill(messages.begin(), messages.end(), static_cast<Q>(-max));
        for (const bool warm : {false, true}) for (const bool cycle0 : {false, true}) {
            std::vector<Q> expected_post(static_cast<std::size_t>(columns) * w), expected_msg = messages;
            if (!warm) std::fill(expected_msg.begin(), expected_msg.end(), Q(0));
            for (int c = 0; c < columns; ++c) for (std::size_t l = 0; l < w; ++l) {
                const std::size_t index = static_cast<std::size_t>(c) * w + l;
                Q value = cycle0 ? initial[static_cast<std::size_t>(c)] : q.quantize(static_cast<double>(prior[index]));
                if (warm) for (int j = cp[c]; j < cp[c + 1]; ++j)
                    value = q.add_message(value, expected_msg[static_cast<std::size_t>(ce[j]) * w + l]);
                expected_post[index] = value;
            }
            std::vector<Q> post(static_cast<std::size_t>(columns) * w, Q(99)), msg = messages;
            sector_simd::QuantizedInstallArgs<Q, P> ia;
            ia.columns = columns; ia.edges = edges; ia.posterior = post.data(); ia.messages = msg.data();
            ia.new_prior = cycle0 ? nullptr : prior.data(); ia.initial_prior = cycle0 ? initial.data() : nullptr;
            ia.csc_ptr = cp; ia.csc_edge = ce; ia.quantization = &q; ia.warm = warm;
            if constexpr (std::is_same_v<P, float>) k.install_quantized_f32(ia); else k.install_quantized_f64(ia);
            expect(post == expected_post && msg == expected_msg,
                    "integer install matches the element loop " + std::string(k.name) + " q" + std::to_string(sizeof(Q)) + " p" +
                    std::to_string(sizeof(P)) + " w" + std::to_string(w) + " warm" + std::to_string(warm) +
                    " cycle0" + std::to_string(cycle0) + " trial" + std::to_string(trial));
        }
        {
            // The prior delta: a posterior that is the previous codes plus the messages, with headroom (|code| and
            // |message| within max / 8 at column degree <= 3), installs the new codes as the CSC refold does.
            const int bound = max / 8;
            const auto draw = [&] { return static_cast<Q>(static_cast<int>(rng() % static_cast<unsigned>(2 * bound + 1)) - bound); };
            std::vector<Q> previous(columns), codes(static_cast<std::size_t>(columns) * w), small(messages.size());
            for (auto& value : previous) value = draw();
            for (auto& value : codes) value = draw();
            for (auto& value : small) value = draw();
            std::vector<Q> post(codes.size()), refold(codes.size());
            for (int c = 0; c < columns; ++c) for (std::size_t l = 0; l < w; ++l) {
                Q from = previous[static_cast<std::size_t>(c)], to = codes[static_cast<std::size_t>(c) * w + l];
                for (int j = cp[c]; j < cp[c + 1]; ++j) {
                    from = q.add_message(from, small[static_cast<std::size_t>(ce[j]) * w + l]);
                    to = q.add_message(to, small[static_cast<std::size_t>(ce[j]) * w + l]);
                }
                post[static_cast<std::size_t>(c) * w + l] = from;
                refold[static_cast<std::size_t>(c) * w + l] = to;
            }
            const auto before = post, stored = small;
            sector_simd::QuantizedInstallArgs<Q, P> ia;
            ia.columns = columns; ia.edges = edges; ia.posterior = post.data(); ia.messages = small.data();
            ia.code_prior = codes.data(); ia.previous_prior = previous.data();
            ia.csc_ptr = cp; ia.csc_edge = ce; ia.quantization = &q; ia.warm = true;
            if constexpr (std::is_same_v<P, float>) k.install_quantized_f32(ia); else k.install_quantized_f64(ia);
            expect(post == refold && small == stored && before != refold,
                    "integer install's prior delta equals the CSC refold " + std::string(k.name) + " q" +
                    std::to_string(sizeof(Q)) + " w" + std::to_string(w) + " trial" + std::to_string(trial));
        }
        const P scale = static_cast<P>(q.dequant_scale);
        std::vector<P> expected_ev(static_cast<std::size_t>(columns) * w), ev(expected_ev.size(), P(-7));
        for (int c = 0; c < columns; ++c) for (std::size_t l = 0; l < w; ++l) {
            P value = P(0);
            for (int j = cp[c]; j < cp[c + 1]; ++j)
                value += q.template dequantize<P>(messages[static_cast<std::size_t>(ce[j]) * w + l]);
            expected_ev[static_cast<std::size_t>(c) * w + l] = value;
        }
        sector_simd::DequantizedEvidenceArgs<Q, P> ea;
        ea.columns = columns; ea.messages = messages.data(); ea.csc_ptr = cp; ea.csc_edge = ce;
        ea.scale = scale; ea.evidence = ev.data();
        for (const bool integer_sum : {false, sector_simd::integer_evidence_exact(3, q.storage_cap)}) {
            ea.integer_sum = integer_sum;
            if constexpr (std::is_same_v<P, float>) k.export_dequantized_f32(ea); else k.export_dequantized_f64(ea);
            expect(std::memcmp(ev.data(), expected_ev.data(), ev.size() * sizeof(P)) == 0,
                    "integer evidence export matches the dequantised CSC sum bit for bit q" + std::to_string(sizeof(Q)) +
                    " p" + std::to_string(sizeof(P)) + " w" + std::to_string(w) + " trial" + std::to_string(trial) +
                    " integer sum" + std::to_string(integer_sum));
        }
    }
    if constexpr (std::is_same_v<Q, std::int16_t> && std::is_same_v<P, float>) {
        // Past the exact bound (600 saturated codes, 2^24 steps exceeded) the
        // export keeps the per-edge float sum, which rounds differently from
        // the exact code sum.
        constexpr int degree = 600;
        std::vector<int> ptr{0, degree}, edge(degree);
        for (int e = 0; e < degree; ++e) edge[static_cast<std::size_t>(e)] = e;
        std::vector<Q> codes(static_cast<std::size_t>(degree) * w, static_cast<Q>(max));
        std::vector<float> ev(w);
        float expected = 0.0f;
        for (int e = 0; e < degree; ++e) expected += q.template dequantize<float>(static_cast<Q>(max));
        expect(expected != static_cast<float>(degree * max) * static_cast<float>(q.dequant_scale),
                "the fallback cell rounds (non-vacuous)");
        sector_simd::DequantizedEvidenceArgs<Q, float> ea;
        ea.columns = 1; ea.messages = codes.data(); ea.csc_ptr = ptr.data(); ea.csc_edge = edge.data();
        ea.scale = static_cast<float>(q.dequant_scale); ea.evidence = ev.data();
        ea.integer_sum = sector_simd::integer_evidence_exact(degree, q.storage_cap);
        k.export_dequantized_f32(ea);
        expect(std::all_of(ev.begin(), ev.end(), [&](float x) { return x == expected; }),
                "integer evidence past the exact bound keeps the per-edge float sum");
    }
}

// The x86 width-1 float tables: a row's edges in vector lanes against the body without the buffer and against the
// scalar table. Signed zeros, denormals, ties, the cap, two transforms, a permuted order, every period of the local
// check, and the round-minimum plane.
void test_float_row_lanes() {
    using namespace ldpc;
    using runtime::CpuSimdBackend;
    const auto ref = sector_simd::select_sector_single_kernels_f32(CpuSimdBackend::Scalar);
    std::vector<sector_simd::Kernels<float>> tables;
    for (const auto cap : {CpuSimdBackend::Avx2, CpuSimdBackend::Avx512, CpuSimdBackend::Neon}) {
        const auto k = sector_simd::select_sector_single_kernels_f32(cap);
        if ((k.isa == CpuSimdBackend::Avx2 || k.isa == CpuSimdBackend::Avx512 || k.isa == CpuSimdBackend::Neon) &&
            std::none_of(tables.begin(), tables.end(), [&](const auto& t) { return std::string(t.name) == k.name; }))
            tables.push_back(k);
    }
    if (tables.empty()) {
        std::cout << "  float row lanes: no x86 width-1 table on this host\n";
        return;
    }
    const auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };
    const int degrees[] = {1, 2, 3, 7, 8, 9, 15, 16, 17, 24, 31, 33};
    constexpr int rows = 12, columns = 48;
    constexpr float cap = 30.0F;
    std::mt19937 rng(9173);
    int visits = 0;
    for (const bool plain : {true, false}) for (int trial = 0; trial < 48; ++trial) {
        std::vector<int> order_of_degrees(degrees, degrees + rows);
        std::shuffle(order_of_degrees.begin(), order_of_degrees.end(), rng);
        std::vector<int> rp{0}, ci, all(columns);
        std::iota(all.begin(), all.end(), 0);
        for (const int d : order_of_degrees) {
            std::shuffle(all.begin(), all.end(), rng);
            ci.insert(ci.end(), all.begin(), all.begin() + d);
            rp.push_back(static_cast<int>(ci.size()));
        }
        const int edges = rp.back();
        std::vector<int> cp(columns + 1, 0), cr(static_cast<std::size_t>(edges));
        for (const int c : ci) ++cp[static_cast<std::size_t>(c) + 1];
        for (int c = 0; c < columns; ++c) cp[static_cast<std::size_t>(c) + 1] += cp[static_cast<std::size_t>(c)];
        {
            std::vector<int> fill(cp.begin(), cp.end() - 1);
            for (int row = 0; row < rows; ++row)
                for (int e = rp[static_cast<std::size_t>(row)]; e < rp[static_cast<std::size_t>(row) + 1]; ++e)
                    cr[static_cast<std::size_t>(fill[static_cast<std::size_t>(ci[static_cast<std::size_t>(e)])]++)] = row;
        }
        const auto value = [&]() {
            const float sign = (rng() & 1U) ? -1.0F : 1.0F;
            switch (rng() % 6U) {
                case 0: return sign * 0.0F;
                case 1: return sign * cap;
                case 2: return sign * 1e-42F;
                case 3: return sign * 0.5F * static_cast<float>(rng() % 4U);
                default: return sign * cap * static_cast<float>(rng() % 4096U) / 4096.0F;
            }
        };
        std::vector<float> p(columns), r(static_cast<std::size_t>(edges));
        for (auto& x : p) x = value();
        for (auto& x : r) x = value();
        std::vector<std::uint16_t> syndrome(rows);
        for (auto& x : syndrome) x = static_cast<std::uint16_t>(rng() & 1U);
        std::vector<std::uint8_t> bytes(syndrome.begin(), syndrome.end());
        std::vector<int> order(rows);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        const int iterations = trial % 2 ? 3 : 1, interval = trial % 3;
        const bool permuted = (trial / 4) % 2 != 0, history = (trial / 8) % 2 != 0;
        const auto args = [&](std::vector<float>& post, std::vector<float>& msg, std::vector<float>& plane) {
            sector_simd::LocalVisitArgs<float> a;
            a.geo = {rows, columns, edges, 0, rp.data(), ci.data(), cp.data(), cr.data(), nullptr};
            a.tile.posterior = post.data(); a.tile.messages = msg.data(); a.tile.syndrome = syndrome.data();
            a.tf.cap = cap; a.tf.offset = plain ? 0.0F : 0.5F; a.tf.clamp = plain ? 0.0F : 20.0F;
            a.tf.normalization = plain ? 1.0F : 0.75F; a.tf.default_transform = plain;
            a.order = permuted ? order.data() : nullptr;
            a.history = history ? plane.data() : nullptr;
            a.iterations = iterations; a.check_interval = interval; a.active_mask = 1U;
            return a;
        };
        auto pr = p, rr = r;
        std::vector<float> hr(columns, 0.0F);
        auto ar = args(pr, rr, hr);
        ref.local_visit_h_minsum(ar);
        for (const auto& k : tables) for (const bool buffered : {true, false}) {
            auto pk = p, rk = r;
            std::vector<float> hk(columns, 0.0F);
            std::vector<std::int32_t> stash(48, 0x5A5A5A5A);
            auto ak = args(pk, rk, hk);
            if (buffered) ak.tile.row_stash = stash.data();
            ak.tile.syndrome_bytes = bytes.data();
            k.local_visit_h_minsum(ak);
            expect(same(pk, pr) && same(rk, rr) && same(hk, hr) && ak.satisfied_mask == ar.satisfied_mask &&
                    ak.iterations_executed == ar.iterations_executed && ak.active_lane_iterations == ar.active_lane_iterations,
                    "float row lanes equal the scalar body " + std::string(k.name) + (plain ? " plain" : " transform") +
                    " buffered" + std::to_string(buffered) + " trial" + std::to_string(trial));
            if (buffered) expect(stash[0] != 0x5A5A5A5A, "the float row lanes ran " + std::string(k.name));
            ++visits;
        }
    }
    std::cout << "  float row lanes: " << tables.size() << " table(s) == scalar body over " << visits << " visits\n";
}

// The width-1 int8 publication and aggregate against the scalar body: groups of 1 to 21, codes at the limits, every
// cap, both visits and the fused warm install. A parent outside the sector reads 0 afterwards.
void test_dense_code_interface() {
    using namespace ldpc;
    using runtime::CpuSimdBackend;
    const auto ref = sector_simd::select_sector_kernels_i8(CpuSimdBackend::Scalar);
    std::vector<sector_simd::Kernels<std::int8_t>> tables;
    for (const auto cap : {CpuSimdBackend::Avx2, CpuSimdBackend::Avx512, CpuSimdBackend::Neon}) {
        const auto isa = sector_simd::select_sector_single_kernels_f32(cap).isa;
        if (isa != CpuSimdBackend::Avx2 && isa != CpuSimdBackend::Avx512 && isa != CpuSimdBackend::Neon) continue;
        const auto k = sector_simd::select_sector_single_kernels_i8(isa);
        if (std::none_of(tables.begin(), tables.end(), [&](const auto& t) { return std::string(t.name) == k.name; }))
            tables.push_back(k);
    }
    if (tables.empty()) {
        std::cout << "  dense code interface: no x86 width-1 table on this host\n";
        return;
    }
    std::mt19937 rng(4417);
    const auto code = [&](int lo, int hi) { return static_cast<std::int8_t>(std::uniform_int_distribution<int>(lo, hi)(rng)); };
    int cases = 0, wrong = 0;
    for (int trial = 0; trial < 40; ++trial) {
        const int parents = 37 + trial * 13;
        std::vector<int> order(static_cast<std::size_t>(parents));
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        const int members = parents * 4 / 5;
        std::vector<int> ptr{0}, ind;
        for (int k = 0; k < members;) {
            const int size = std::min(members - k, trial % 3 == 0 ? 1 : std::uniform_int_distribution<int>(1, 21)(rng));
            for (int i = 0; i < size; ++i, ++k) ind.push_back(order[static_cast<std::size_t>(k)]);
            ptr.push_back(k);
        }
        const int groups = static_cast<int>(ptr.size()) - 1;
        // the group columns' CSC over a random message array (the fused warm install)
        const int edges = 3 * groups;
        std::vector<int> csc_ptr{0}, csc_edge;
        for (int g = 0; g < groups; ++g) {
            for (int d = std::uniform_int_distribution<int>(0, 5)(rng); d > 0; --d)
                csc_edge.push_back(std::uniform_int_distribution<int>(0, edges - 1)(rng));
            csc_ptr.push_back(static_cast<int>(csc_edge.size()));
        }
        std::vector<std::int8_t> lambda(static_cast<std::size_t>(parents)), other(lambda.size()), excl_mag(lambda.size()),
            evidence(static_cast<std::size_t>(groups)), messages(static_cast<std::size_t>(edges));
        std::vector<std::uint8_t> excl_neg(lambda.size());
        for (auto& x : lambda) x = code(-128, 127);
        for (auto& x : other) x = code(-128, 127);
        for (auto& x : excl_mag) x = code(0, 127);
        for (auto& x : excl_neg) x = static_cast<std::uint8_t>(code(0, 1));
        for (auto& x : messages) x = code(-127, 127);
        for (const int cap : {1, 60, 127}) {
            for (auto& x : evidence) x = code(-cap, cap);
            evidence[0] = 0;
            // the sector's per-parent word array: zero, and written at its members only
            std::vector<std::int32_t> word(static_cast<std::size_t>(parents), 0);
            struct Out { std::vector<std::int8_t> cavity, alpha, posterior, initial, extrinsic; };
            const auto run = [&](const sector_simd::Kernels<std::int8_t>& k, bool dense) {
                Out o{std::vector<std::int8_t>(lambda.size()), std::vector<std::int8_t>(evidence.size()),
                      std::vector<std::int8_t>(evidence.size()), std::vector<std::int8_t>(lambda.size()),
                      std::vector<std::int8_t>(lambda.size())};
                sector_simd::InstallArgs<std::int8_t> ia;
                ia.columns = groups; ia.edges = edges; ia.posterior = o.posterior.data(); ia.messages = messages.data();
                ia.csc_ptr = csc_ptr.data(); ia.csc_edge = csc_edge.data(); ia.warm = true; ia.storage_cap = 127;
                sector_simd::GroupArgs<std::int8_t> a;
                a.columns = groups; a.group_parent_ptr = ptr.data(); a.group_parent_ind = ind.data();
                a.cavity = o.cavity.data(); a.lambda = lambda.data(); a.other = other.data(); a.alpha = o.alpha.data();
                a.install = &ia; a.evidence = evidence.data(); a.excl_mag = excl_mag.data(); a.excl_neg = excl_neg.data();
                a.cap = static_cast<std::int8_t>(cap);
                if (dense) { a.parents = parents; a.group_word = word.data(); }
                k.minsum_aggregate(a);
                a.out = o.extrinsic.data();
                k.minsum_extrinsic(a);
                a.out = o.initial.data();
                k.minsum_extrinsic_initial(a);
                return o;
            };
            const Out want = run(ref, false);
            for (const auto& k : tables) {
                const Out got = run(k, true);
                bool same = got.alpha == want.alpha && got.posterior == want.posterior &&
                            got.initial == want.initial && got.extrinsic == want.extrinsic;
                // the dense cavity is the code |m| | (m <= 0) << 7
                for (int j : ind) {
                    const int m = want.cavity[static_cast<std::size_t>(j)];
                    same &= static_cast<std::uint8_t>(got.cavity[static_cast<std::size_t>(j)]) ==
                            static_cast<std::uint8_t>((m < 0 ? -m : m) | (m <= 0 ? 0x80 : 0));
                }
                wrong += !same;
                ++cases;
            }
        }
    }
    expect(wrong == 0, "the dense int8 publication and aggregate equal the integer body (" + std::to_string(wrong) +
            " of " + std::to_string(cases) + " cases differ)");
}

template <typename Q>
void test_quantized_install_export() {
    using namespace ldpc;
    std::mt19937 rng(4711);
    const int lowest = std::is_same_v<Q, std::int16_t> ? 5 : 0;
    const int highest = std::is_same_v<Q, std::int16_t> ? 8 : 6;
    for (int frac = lowest; frac <= highest; ++frac) {
        const auto q = sector_detail::make_quantization<Q>(frac, 30.0, 0.0, 1.0, 0.0);
        for (const auto cap : {runtime::CpuSimdBackend::Scalar, runtime::CpuSimdBackend::Avx2,
                               runtime::CpuSimdBackend::Avx512}) for (const bool single : {false, true}) {
            const auto fk = single ? sector_simd::select_sector_single_kernels_f32(cap)
                                   : sector_simd::select_sector_kernels_f32(cap, 0);
            const auto k = [&] {
                if constexpr (std::is_same_v<Q, std::int8_t>)
                    return single ? sector_simd::select_sector_single_kernels_i8(fk.isa) : sector_simd::select_sector_kernels_i8(fk.isa);
                else return single ? sector_simd::select_sector_single_kernels_i16(fk.isa) : sector_simd::select_sector_kernels_i16(fk.isa);
            }();
            expect(k.width == fk.width, "an integer table pairs with its float table's width");
            expect(k.install_quantized_f32 && k.install_quantized_f64 && k.export_dequantized_f32 &&
                    k.export_dequantized_f64, "integer tables carry the install and export entries");
            check_quantized_install_export<Q, float>(k, q, rng);
            check_quantized_install_export<Q, double>(k, q, rng);
        }
    }
}

// Reference: the polynomial phi of sector_phi.inc, without flush-to-zero.
struct ProbePhiOps {
    using v = float;
    using mask = std::uint32_t;
    static v set(float x) noexcept { return x; }
    static v mul(v a, v b) noexcept { return a * b; }
    static v add(v a, v b) noexcept { return a + b; }
    static v sub(v a, v b) noexcept { return a - b; }
    static v div(v a, v b) noexcept { return a / b; }
    static v fma(v a, v b, v c) noexcept { return std::fma(a, b, c); }
    static v vmin(v a, v b) noexcept { return a < b ? a : b; }
    static v vmax(v a, v b) noexcept { return a < b ? b : a; }
    static v nearest(v a) noexcept { return std::nearbyint(a); }
    static v pow2(v n) noexcept {
        const std::int32_t i = static_cast<std::int32_t>(n);
        return std::bit_cast<float>(static_cast<std::uint32_t>(i + 127) << 23);
    }
    static v exponent(v y) noexcept {
        const std::uint32_t b = std::bit_cast<std::uint32_t>(y);
        return static_cast<float>(static_cast<std::int32_t>((b >> 23) & 0xFFU) - 126);
    }
    static v mantissa(v y) noexcept {
        const std::uint32_t b = std::bit_cast<std::uint32_t>(y);
        return std::bit_cast<float>((b & 0x807FFFFFU) | 0x3F000000U);
    }
    static mask lt(v a, v b) noexcept { return a < b ? 1U : 0U; }
    static v blend(mask m, v a, v b) noexcept { return m ? b : a; }
};

using ProbePhi = ldpc::sector_detail::Phi<ProbePhiOps>;

// phi cuts its tail off above 87, and takes a cavity at +infinity.
void check_phi_tail() {
    for (const float x : {std::numeric_limits<float>::infinity(), 1e30f, 104.0f, 87.5f})
        expect(ProbePhi::phi(x) == 0.0f, "phi(" + std::to_string(x) + ") is 0");
    expect(ProbePhi::phi(87.0f) > 0.0f && ProbePhi::phi(30.0f) > 0.0f, "phi at 87 and 30 is positive");
}

float lane_min(float a, float b) { return a < b ? a : b; }
float lane_max(float a, float b) { return a < b ? b : a; }

// The lane rule of one group, one lane, in the kernels' operation order.
struct LaneGroup {
    float alpha = 0.0f;
    std::vector<float> phi, out;
};

LaneGroup lane_reference(const std::vector<float>& m, float evidence, float cap) {
    const std::size_t d = m.size();
    LaneGroup r;
    r.phi.assign(d, 0.0f);
    r.out.assign(d, 0.0f);
    const float ev = lane_min(lane_max(evidence, -cap), cap);
    if (d == 1) {
        r.alpha = m[0];
        r.out[0] = ev;
        return r;
    }
    float sum = 0.0f;
    bool parity = false, one = false, two = false;
    for (std::size_t i = 0; i < d; ++i) {
        const bool zero = m[i] == 0.0f;
        r.phi[i] = zero ? 0.0f : ProbePhi::phi(std::fabs(m[i]));
        sum += r.phi[i];
        parity ^= m[i] < 0.0f;
        two = two || (one && zero);
        one = one || zero;
    }
    const float mag = lane_min(ProbePhi::phi(sum), cap);
    r.alpha = one ? 0.0f : parity ? -mag : mag;
    std::vector<float> prefix(d, 0.0f);
    float run = 0.0f;
    for (std::size_t i = 0; i < d; ++i) {
        prefix[i] = run;
        run += r.phi[i];
    }
    float suffix = ProbePhi::phi(std::fabs(ev));
    const bool eneg = ev < 0.0f;
    for (std::size_t i = d; i-- > 0;) {
        const float rest = prefix[i] + suffix;
        suffix += r.phi[i];
        const bool blocked = ev == 0.0f || two || (one && m[i] != 0.0f);
        const float out = lane_min(ProbePhi::phi(rest), cap);
        const bool neg = (parity != eneg) != (m[i] < 0.0f);
        r.out[i] = blocked ? 0.0f : neg ? -out : out;
    }
    return r;
}

// The double route of one group, one lane (sector_decoder.tpp's
// exact_aggregate and sector_interface.hpp's parity_extrinsic).
LaneGroup double_reference(const std::vector<float>& m, float evidence, float cap) {
    const int d = static_cast<int>(m.size());
    LaneGroup r;
    r.out.assign(m.size(), 0.0f);
    if (d == 1) {
        r.alpha = m[0];
        r.out[0] = std::clamp(evidence, -cap, cap);
        return r;
    }
    std::vector<double> mphi(m.size(), 0.0);
    double sum = 0.0;
    std::uint8_t parity = 0;
    int zeros = 0, zero_parent = -1;
    for (int i = 0; i < d; ++i) {
        if (m[static_cast<std::size_t>(i)] == 0.0f) {
            if (++zeros == 1) zero_parent = i;
            mphi[static_cast<std::size_t>(i)] = std::numeric_limits<double>::infinity();
        } else {
            mphi[static_cast<std::size_t>(i)] = ldpc::sector_detail::phi_of<double>(std::fabs(static_cast<double>(m[static_cast<std::size_t>(i)])));
            sum += mphi[static_cast<std::size_t>(i)];
            if (m[static_cast<std::size_t>(i)] < 0.0f) parity = static_cast<std::uint8_t>(parity ^ 1U);
        }
    }
    const float mag = std::min(static_cast<float>(ldpc::sector_detail::phi_of<double>(sum)), cap);
    r.alpha = zeros ? 0.0f : parity ? -mag : mag;
    std::vector<int> parents(m.size());
    for (int i = 0; i < d; ++i) parents[static_cast<std::size_t>(i)] = i;
    std::vector<double> prefix(m.size() + 1U, 0.0);
    ldpc::sector_detail::parity_extrinsic<float>(d, parents.data(), m.data(), mphi.data(), 1, 0, evidence, cap,
                                                 parity, zeros, zero_parent, prefix.data(), r.out.data());
    return r;
}

// The float tables this host can run: the width-1 body and every vector
// object admitted under the cap (NEON, AVX2, AVX-512).
std::vector<ldpc::sector_simd::Kernels<float>> runnable_float_tables() {
    std::vector<ldpc::sector_simd::Kernels<float>> tables;
    for (int width : {1, 4, 8, 16}) {
        try {
            tables.push_back(ldpc::sector_simd::select_sector_kernels_f32(ldpc::runtime::CpuSimdBackend::Avx512, width));
        } catch (const std::exception&) {
        }
    }
    // the width-1 FMA table of the widest admitted flagged object, when any
    const auto single = ldpc::sector_simd::select_sector_single_kernels_f32(ldpc::runtime::CpuSimdBackend::Avx512);
    if (std::string(single.name) != "scalar") tables.push_back(single);
    return tables;
}

// The float64 tables this host runs: the scalar body and the widest
// admitted lane table (AVX2 four lanes, NEON two), when any.
std::vector<ldpc::sector_simd::Kernels<double>> runnable_double_tables() {
    std::vector<ldpc::sector_simd::Kernels<double>> tables{
        ldpc::sector_simd::select_sector_kernels_f64(ldpc::runtime::CpuSimdBackend::Avx512, 1)};
    const auto widest = ldpc::sector_simd::select_sector_kernels_f64(ldpc::runtime::CpuSimdBackend::Avx512, 0);
    if (widest.width > 1) tables.push_back(widest);
    return tables;
}

// The evidence export reports the active lanes with an infinite or NaN posterior in any local column, auxiliaries
// included, and no other lane. The mask is set on each call.
template <typename T>
void require_evidence_nonfinite_lanes(const ldpc::sector_simd::Kernels<T>& k) {
    const int w = k.width;
    const std::size_t W = static_cast<std::size_t>(w);
    const T big = std::numeric_limits<T>::max(), inf = std::numeric_limits<T>::infinity(),
            nan = std::numeric_limits<T>::quiet_NaN();
    const int ptr[] = {0, 1, 3, 3}, edges[] = {0, 1, 2};  // columns of one, two and no edges
    // Posteriors of the three evidence columns and one auxiliary: the first
    // row is finite, max(T) included; each other row plants one non-finite
    // value, the last two in the auxiliary.
    const T rows[][4] = {{T(1), big, T(-1), T(0)}, {inf, big, T(-1), T(0)}, {T(1), -inf, T(-1), T(0)},
                         {T(1), big, nan, T(0)}, {T(1), big, T(-1), inf}, {T(1), big, T(-1), nan}};
    const std::uint32_t all = w >= 32 ? ~0U : (1U << w) - 1U;
    for (std::size_t row = 0; row < std::size(rows); ++row) {
        for (int planted = 0; planted <= w; ++planted) {  // planted == w: every lane
            std::vector<T> messages(3 * W, T(1)), evidence(3 * W, T(7)), posterior(4 * W);
            for (std::size_t l = 0; l < W; ++l)
                for (std::size_t c = 0; c < 4; ++c)
                    posterior[c * W + l] = (planted == w || l == static_cast<std::size_t>(planted)) ? rows[row][c] : rows[0][c];
            ldpc::sector_simd::EvidenceArgs<T> ea;
            ea.columns = 3; ea.messages = messages.data(); ea.csc_ptr = ptr; ea.csc_edge = edges;
            ea.evidence = evidence.data(); ea.posterior = posterior.data(); ea.posterior_columns = 4;
            ea.active_mask = all; ea.nonfinite = all;
            k.export_evidence(ea);
            const std::uint32_t want = row == 0 ? 0U : planted == w ? all : 1U << planted;
            expect(ea.nonfinite == want,
                    std::string(k.name) + ": the evidence export reports exactly its non-finite lanes");
            ea.active_mask = all & ~want; ea.nonfinite = all;
            k.export_evidence(ea);
            expect(ea.nonfinite == 0U,
                    std::string(k.name) + ": the evidence export ignores a non-finite inactive lane");
        }
    }
}

void test_evidence_nonfinite_lanes() {
    for (const auto& k : runnable_float_tables()) require_evidence_nonfinite_lanes(k);
    for (const auto& k : runnable_double_tables()) require_evidence_nonfinite_lanes(k);
}

void test_exact_lane_kernels() {
    using ldpc::sector_simd::ExactLaneArgs;
    const float cap = 30.0f;
    std::mt19937_64 rng(4606);
    // The value alphabet: zeros of both signs, 1e-6 magnitudes, weak, unit,
    // strong and capped messages, and uniformly drawn values.
    std::uniform_real_distribution<float> any(-30.0f, 30.0f), weak(0.0f, 1.0f);
    const auto draw = [&]() -> float {
        switch (rng() % 12) {
            case 0: return 0.0f;
            case 1: return -0.0f;
            case 2: return (rng() & 1) ? 1e-6f : -1e-6f;
            case 3: return (rng() & 1) ? cap : -cap;
            case 4: return (rng() & 1) ? 1.0f : -1.0f;
            case 5: return weak(rng) * ((rng() & 1) ? 1.0f : -1.0f);
            case 6: return (rng() & 1) ? 29.99f : -17.25f;
            default: return any(rng);
        }
    };
    // One layout per case: groups of degrees 1..8, 13 and 21 over distinct
    // parents (the d5 surface circuit's largest group has 21 members).
    std::vector<int> degrees{1, 2, 3, 4, 5, 6, 7, 8, 13, 21, 2, 1, 5};
    std::vector<int> ptr{0}, ind;
    for (int d : degrees) {
        for (int k = 0; k < d; ++k) ind.push_back(static_cast<int>(ind.size()));
        ptr.push_back(static_cast<int>(ind.size()));
    }
    std::shuffle(ind.begin(), ind.end(), rng);  // members are not contiguous parents
    const int G = static_cast<int>(degrees.size());
    const int N = static_cast<int>(ind.size());
    // Against the double route: equal signs, and equal zeros above 1e-30. The error is relative to max(|reference|,
    // 1), because a float holds no sub-LLR message to 1e-6 once its sum is large.
    double worst_scaled = 0.0, worst_relative = 0.0;
    std::uint64_t compared = 0, sign_or_zero_mismatch = 0;
    const auto compare = [&](float got, double want) {
        const double tiny = 1e-30;
        const bool zero_differs = (want == 0.0) != (got == 0.0f) &&
            std::max(std::fabs(want), std::fabs(static_cast<double>(got))) > tiny;
        const bool sign_differs = want != 0.0 && got != 0.0f && (want < 0.0) != (got < 0.0f);
        if (zero_differs || sign_differs) ++sign_or_zero_mismatch;
        const double diff = std::fabs(static_cast<double>(got) - want);
        worst_scaled = std::max(worst_scaled, diff / std::max(std::fabs(want), 1.0));
        if (std::fabs(want) >= 1e-6) worst_relative = std::max(worst_relative, diff / std::fabs(want));
        ++compared;
    };
    for (const auto& k : runnable_float_tables()) {
        const int W = k.width;
        const std::size_t Wz = static_cast<std::size_t>(W);
        for (int rep = 0; rep < 400; ++rep) {
            std::vector<float> cav(static_cast<std::size_t>(N) * Wz), ev(static_cast<std::size_t>(G) * Wz);
            for (auto& x : cav) x = draw();
            for (auto& x : ev) x = draw();
            // a whole group of zeros, and a group with exactly one zero, now and then
            if (rep % 7 == 0) for (int q = ptr[3]; q < ptr[4]; ++q) cav[static_cast<std::size_t>(ind[static_cast<std::size_t>(q)]) * Wz] = 0.0f;
            // a cavity is lambda + other, so a zero is +0 (the aggregate forms it from lambda 0 here)
            for (auto& x : cav) x = 0.0f + x;
            const std::uint32_t active = rep % 3 == 0 ? 0xFFFFU : static_cast<std::uint32_t>(rng()) | 1U;
            // now and then a group whose evidence is zero on exactly the active lanes (the extrinsic skips it)
            if (rep % 5 == 1)
                for (int l = 0; l < W; ++l)
                    ev[4U * Wz + static_cast<std::size_t>(l)] = ((active >> l) & 1U) ? ((rng() & 1) ? 0.0f : -0.0f) : 3.25f;
            const float sentinel = -7.5f;
            std::vector<float> cphi(cav.size(), sentinel), alpha(ev.size(), sentinel), out(cav.size(), sentinel);
            std::vector<float> prefix(21U * Wz, 0.0f), zero_lambda(static_cast<std::size_t>(N), 0.0f);
            std::vector<std::uint32_t> masks(static_cast<std::size_t>(N), 0U);
            // the per-group bodies form the cavity clip(lambda + other) themselves (lambda 0 here, the draws
            // within the cap) and keep the phis in member order
            ExactLaneArgs<float> a;
            a.columns = G; a.group_parent_ptr = ptr.data(); a.group_parent_ind = ind.data();
            a.lambda = zero_lambda.data(); a.other = cav.data(); a.member_phi = cphi.data(); a.member_mask = masks.data();
            a.evidence = ev.data(); a.alpha = alpha.data();
            a.prefix = prefix.data(); a.out = out.data(); a.cap = cap; a.active_mask = active;
            k.exact_aggregate(a);
            k.exact_extrinsic(a);
            for (int g = 0; g < G; ++g) {
                const int d = ptr[static_cast<std::size_t>(g) + 1] - ptr[static_cast<std::size_t>(g)];
                for (int l = 0; l < W; ++l) {
                    const std::size_t lz = static_cast<std::size_t>(l);
                    std::vector<float> m(static_cast<std::size_t>(d));
                    for (int i = 0; i < d; ++i)
                        m[static_cast<std::size_t>(i)] = cav[static_cast<std::size_t>(ind[static_cast<std::size_t>(ptr[static_cast<std::size_t>(g)] + i)]) * Wz + lz];
                    const float e = ev[static_cast<std::size_t>(g) * Wz + lz];
                    const bool on = d == 1 || ((active >> l) & 1U);
                    const LaneGroup lane = lane_reference(m, e, cap);
                    const LaneGroup ref = double_reference(m, e, cap);
                    const float got_alpha = alpha[static_cast<std::size_t>(g) * Wz + lz];
                    if (!on) {
                        expect(same_bits(got_alpha, sentinel), "lane aggregate leaves an inactive lane untouched");
                    } else {
                        expect(same_bits(got_alpha, lane.alpha), std::string("lane aggregate == unflushed lane rule, object ") + k.name);
                    }
                    for (int i = 0; i < d; ++i) {
                        const std::size_t o = static_cast<std::size_t>(ind[static_cast<std::size_t>(ptr[static_cast<std::size_t>(g)] + i)]) * Wz + lz;
                        const float got = out[o];
                        if (!on) {
                            expect(same_bits(got, sentinel), "lane extrinsic leaves an inactive lane untouched");
                            continue;
                        }
                        expect(same_bits(got, lane.out[static_cast<std::size_t>(i)]),
                                std::string("lane extrinsic == unflushed lane rule, object ") + k.name);
                        const std::size_t member = static_cast<std::size_t>(ptr[static_cast<std::size_t>(g)] + i) * Wz + lz;
                        if (d > 1) expect(same_bits(cphi[member], lane.phi[static_cast<std::size_t>(i)]), "lane phi cache == unflushed polynomial");
                        // against the double route: exact zeros and signs,
                        // magnitudes within 1e-6 of max(|reference|, 1)
                        compare(got, ref.out[static_cast<std::size_t>(i)]);
                    }
                    if (on) {
                        compare(got_alpha, ref.alpha);
                    }
                }
            }
        }
    }
    expect(sign_or_zero_mismatch == 0, "lane route: zeros and signs equal the double route");
    expect(worst_scaled <= 1e-6, "lane route within 1e-6 of the double route, relative to max(|reference|, 1)");
    std::cout << "  lane exact math vs double route: " << compared << " messages, worst error relative to max(|ref|,1) "
              << worst_scaled << ", worst relative where |ref| >= 1e-6 " << worst_relative << "\n";
}

// The kernels' phi, under flush-to-zero, against the polynomial over a stride of all non-negative floats (all of them
// with LDPC_SECTOR_PHI_EXHAUSTIVE=1).
void test_lane_phi_flush_invariance() {
    using ldpc::sector_simd::ExactLaneArgs;
    const char* env = std::getenv("LDPC_SECTOR_PHI_EXHAUSTIVE");
    const bool exhaustive = env && std::string(env) == "1";
    const std::uint32_t stride = exhaustive ? 1U : 1021U;
    const std::uint32_t last = 0x7F800000U;  // +inf
    for (const auto& k : runnable_float_tables()) {
        const int W = k.width;
        const std::size_t Wz = static_cast<std::size_t>(W);
        const int pairs = 4096;
        std::vector<int> ptr(static_cast<std::size_t>(pairs) + 1U), ind(2U * static_cast<std::size_t>(pairs));
        for (int g = 0; g <= pairs; ++g) ptr[static_cast<std::size_t>(g)] = 2 * g;
        for (int j = 0; j < 2 * pairs; ++j) ind[static_cast<std::size_t>(j)] = j;
        std::vector<float> cav(ind.size() * Wz), cphi(cav.size()), alpha(static_cast<std::size_t>(pairs) * Wz);
        std::vector<float> zero_lambda(ind.size(), 0.0f);
        std::vector<std::uint32_t> masks(ind.size(), 0U);
        // the aggregate forms each cavity as clip(0 + x): an infinite cap passes every finite x and +inf
        // unchanged, and members are parents in order, so the member-order phis are the inputs' phis
        ExactLaneArgs<float> a;
        a.columns = pairs; a.group_parent_ptr = ptr.data(); a.group_parent_ind = ind.data();
        a.lambda = zero_lambda.data(); a.other = cav.data(); a.member_phi = cphi.data(); a.member_mask = masks.data();
        a.alpha = alpha.data(); a.cap = std::numeric_limits<float>::infinity(); a.active_mask = 0xFFFFU;
        std::uint64_t checked = 0, mismatched = 0;
        std::uint64_t next = 1;  // bit pattern 0 is the zero member (phi cached as 0)
        while (next <= last) {
            std::size_t filled = 0;
            for (; filled < cav.size() && next <= last; ++filled, next += stride)
                cav[filled] = std::bit_cast<float>(static_cast<std::uint32_t>(next));
            for (std::size_t i = filled; i < cav.size(); ++i) cav[i] = 1.0f;
            k.exact_aggregate(a);
            for (std::size_t i = 0; i < filled; ++i) {
                ++checked;
                if (!same_bits(cphi[i], ProbePhi::phi(cav[i]))) ++mismatched;
            }
        }
        expect(mismatched == 0, std::string("lane phi under flush-to-zero == unflushed polynomial, object ") + k.name);
        std::cout << "  lane phi flush invariance, object '" << k.name << "': " << checked << " inputs"
                  << (exhaustive ? " (every non-negative float)" : " (stride 1021)") << ", " << mismatched << " mismatches\n";
    }
}

// The bound that a deferred publication relies on: for every float e in [0, 60] and s >= phi(e), 0 <= min(phi(s), 60)
// <= e (1 + 2^-11) + 2^-15. phi need not be monotone, so the largest phi seen on the way down from 87 is kept.
void test_deferred_message_bound() {
    const char* env = std::getenv("LDPC_SECTOR_PHI_EXHAUSTIVE");
    const bool exhaustive = env && std::string(env) == "1";
    const std::uint32_t stride = exhaustive ? 1U : 1021U;
    const std::uint32_t last = std::bit_cast<std::uint32_t>(60.0f);
    std::uint32_t pointer = std::bit_cast<std::uint32_t>(87.0f);
    float largest = ProbePhi::phi(87.0f);
    double worst = 0.0;  // the largest message magnitude less e
    std::uint64_t checked = 0, negative = 0, violations = 0;
    for (std::uint64_t bits = 0; bits <= last; bits += stride) {
        const float e = std::bit_cast<float>(static_cast<std::uint32_t>(bits));
        const float y = ProbePhi::phi(e);
        while (std::bit_cast<float>(pointer) > y) {
            pointer = pointer > stride ? pointer - stride : 0U;
            if (std::bit_cast<float>(pointer) < y) pointer = std::bit_cast<std::uint32_t>(y);
            const float f = ProbePhi::phi(std::bit_cast<float>(pointer));
            negative += !(f >= 0.0f);
            largest = std::max(largest, f);
        }
        const float magnitude = std::min(largest, 60.0f);
        violations += !(magnitude <= e * (1.0f + 1.0f / 2048.0f) + 1.0f / 32768.0f);
        worst = std::max(worst, static_cast<double>(magnitude) - static_cast<double>(e));
        ++checked;
    }
    expect(negative == 0, "the lane phi is never negative");
    expect(violations == 0, "a message never exceeds e (1 + 2^-11) + 2^-15");
    std::cout << "  deferred message bound: " << checked << " evidence magnitudes"
              << (exhaustive ? " (every float in [0, 60])" : " (stride 1021)") << ", largest message less e " << worst
              << "\n";
}

// The cycle-0 classes of equal coefficients and the skip of zero evidence, on every float object: with and without
// them every active lane has the unflushed rule's bits, an inactive lane keeps its mark, and a single member receives
// its clipped evidence. Groups of 2 to 31 hold equal coefficients, some one ulp apart, infinities, zeros and
// subnormals.
void test_exact_initial_classes() {
    using ldpc::sector_simd::ExactInitialArgs;
    const float cap = 30.0f;
    const float inf = std::numeric_limits<float>::infinity();
    std::mt19937_64 rng(4607);
    std::uniform_real_distribution<float> any(-40.0f, 40.0f), coefficient(1e-3f, 6.0f);
    const std::vector<int> degrees{2, 3, 4, 7, 8, 9, 1, 15, 16, 17, 31, 5, 6, 12};
    std::vector<int> ptr{0}, ind;
    for (int d : degrees) {
        for (int k = 0; k < d; ++k) ind.push_back(static_cast<int>(ind.size()));
        ptr.push_back(static_cast<int>(ind.size()));
    }
    std::shuffle(ind.begin(), ind.end(), rng);  // members are not contiguous parents
    const int G = static_cast<int>(degrees.size());
    const std::size_t N = ind.size();
    // the coefficients, one pattern per group
    std::vector<float> phi(N);
    std::vector<std::uint8_t> neg(N);
    bool ulp_pair_separates = false;
    for (int g = 0; g < G; ++g) {
        const float base = coefficient(rng), other = coefficient(rng);
        for (int k = ptr[static_cast<std::size_t>(g)]; k < ptr[static_cast<std::size_t>(g) + 1]; ++k) {
            const int i = k - ptr[static_cast<std::size_t>(g)];
            float c = base;
            switch (g % 7) {
                case 0: break;                                           // one class
                case 1: c = i % 2 ? other : base; break;                 // two alternating classes
                case 2: c = i % 3 == 1 ? std::nextafter(base, inf) : base; break;  // one ulp apart
                case 3: c = i == 0 ? inf : i % 2 ? base : 0.0f; break;   // +inf and zero beside a class
                case 4: c = i % 2 ? 1e-40f : base; break;                // a subnormal class
                case 5: c = coefficient(rng); break;                     // all unique: the member body
                default: c = i % 4 == 3 ? other : base; break;
            }
            phi[static_cast<std::size_t>(ind[static_cast<std::size_t>(k)])] = c;
            neg[static_cast<std::size_t>(ind[static_cast<std::size_t>(k)])] = static_cast<std::uint8_t>(rng() & 1U);
        }
    }
    ldpc::sector_detail::ExclusionClasses<float> classes;
    ldpc::sector_detail::prepare_exclusion_classes(G, ptr.data(), ind.data(), phi.data(), classes);
    // structure: a classed group's classes partition its members within its
    // own range, each class bit-equal, distinct classes distinct, classes in
    // order of first member and members in group order
    int classed = 0;
    for (int g = 0; g < G; ++g) {
        const int k0 = ptr[static_cast<std::size_t>(g)], k1 = ptr[static_cast<std::size_t>(g) + 1];
        const int count = classes.count[static_cast<std::size_t>(g)];
        std::vector<std::uint32_t> bits;
        for (int q = k0; q < k1; ++q) bits.push_back(std::bit_cast<std::uint32_t>(phi[static_cast<std::size_t>(ind[static_cast<std::size_t>(q)])]));
        std::sort(bits.begin(), bits.end());
        const int distinct = static_cast<int>(std::unique(bits.begin(), bits.end()) - bits.begin());
        expect(count == (k1 - k0 > 1 && 4 * (k1 - k0 - distinct) >= k1 - k0 ? distinct : 0),
                "a group is classed, one class per distinct coefficient, exactly when its duplicates are a quarter of its members");
        if (count == 0) continue;
        ++classed;
        const auto pos = [&](int parent) { return std::find(ind.begin() + k0, ind.begin() + k1, parent) - ind.begin(); };
        int m = k0;
        std::ptrdiff_t previous_first = -1;
        for (int c = k0; c < k0 + count; ++c) {
            const int stop = classes.end[static_cast<std::size_t>(c)];
            expect(stop > m && stop <= k1, "exclusion classes: each class is a non-empty slice of its group's range");
            expect(pos(classes.member[static_cast<std::size_t>(m)]) > previous_first, "exclusion classes: in order of first member");
            previous_first = pos(classes.member[static_cast<std::size_t>(m)]);
            for (int e = k0; e < c; ++e)
                expect(!same_bits(classes.phi[static_cast<std::size_t>(e)], classes.phi[static_cast<std::size_t>(c)]),
                        "exclusion classes: distinct classes hold distinct bits");
            for (int first = m; m < stop; ++m) {
                const int j = classes.member[static_cast<std::size_t>(m)];
                expect(same_bits(phi[static_cast<std::size_t>(j)], classes.phi[static_cast<std::size_t>(c)]),
                        "exclusion classes: every member carries its class's coefficient bits");
                if (m > first) expect(pos(classes.member[static_cast<std::size_t>(m) - 1U]) < pos(j), "exclusion classes: members in group order");
            }
        }
        expect(m == k1, "exclusion classes cover the group's range");
        std::vector<int> seen(classes.member.begin() + k0, classes.member.begin() + k1);
        std::vector<int> members(ind.begin() + k0, ind.begin() + k1);
        std::sort(seen.begin(), seen.end());
        std::sort(members.begin(), members.end());
        expect(seen == members, "exclusion classes partition the group's members");
    }
    expect(classed >= 6, "the fixture exercises the class route");
    expect(classes.count[5] == 0 && classes.count[6] == 0, "all-unique and singleton groups keep the member body");
    // a prior patch: re-classifying the changed groups in place equals a fresh build
    {
        std::vector<float> patched = phi;
        for (int g : {7, 5})
            for (int q = ptr[static_cast<std::size_t>(g)]; q < ptr[static_cast<std::size_t>(g)] + 5; ++q)
                patched[static_cast<std::size_t>(ind[static_cast<std::size_t>(q)])] = g == 7
                    ? std::nextafter(phi[static_cast<std::size_t>(ind[static_cast<std::size_t>(q)])], 0.0f) : 0.25f;
        auto inplace = classes;
        ldpc::sector_detail::ExclusionClasses<float> fresh;
        for (int g : {7, 5})
            ldpc::sector_detail::classify_exclusion_group(g, ptr[static_cast<std::size_t>(g)], ptr[static_cast<std::size_t>(g) + 1],
                                                          ind.data(), patched.data(), inplace);
        ldpc::sector_detail::prepare_exclusion_classes(G, ptr.data(), ind.data(), patched.data(), fresh);
        bool same = inplace.count == fresh.count;
        for (int g = 0; g < G && same; ++g) {
            const int k0 = ptr[static_cast<std::size_t>(g)];
            const int count = fresh.count[static_cast<std::size_t>(g)];
            for (int c = k0; c < k0 + count; ++c)
                same = same && inplace.end[static_cast<std::size_t>(c)] == fresh.end[static_cast<std::size_t>(c)] &&
                       same_bits(inplace.phi[static_cast<std::size_t>(c)], fresh.phi[static_cast<std::size_t>(c)]);
            for (int q = k0; count && q < ptr[static_cast<std::size_t>(g) + 1]; ++q)
                same = same && inplace.member[static_cast<std::size_t>(q)] == fresh.member[static_cast<std::size_t>(q)];
        }
        expect(same && fresh.count[7] == 2 && fresh.count[5] != 0, "a group re-classified in place equals a fresh build");
    }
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
    std::uint64_t compared = 0;
    for (const auto& k : runnable_float_tables()) {
        const int W = k.width;
        const std::size_t Wz = static_cast<std::size_t>(W);
        for (int rep = 0; rep < 200; ++rep) {
            std::vector<float> ev(static_cast<std::size_t>(G) * Wz);
            for (auto& x : ev) x = draw();
            const std::uint32_t active = rep % 3 == 0 ? 0xFFFFU : static_cast<std::uint32_t>(rng()) | 1U;
            // groups with zero evidence on exactly the active lanes: the skip
            for (int g = 0; g < G; ++g)
                if ((g + rep) % 4 == 0)
                    for (int l = 0; l < W; ++l)
                        ev[static_cast<std::size_t>(g) * Wz + static_cast<std::size_t>(l)] =
                            ((active >> l) & 1U) ? ((rng() & 1) ? 0.0f : -0.0f) : 3.25f;
            for (int flush = 0; flush < 2; ++flush) for (int with_classes = 0; with_classes < 2; ++with_classes) {
                const float sentinel = -7.5f;
                std::vector<float> out(N * Wz, sentinel);
                ExactInitialArgs<float> a;
                a.columns = G; a.group_parent_ptr = ptr.data(); a.group_parent_ind = ind.data();
                a.evidence = ev.data(); a.excl_phi = phi.data(); a.excl_neg = neg.data(); a.cap = cap;
                a.active_mask = active; a.out = out.data(); a.flush_subnormals = flush != 0;
                if (with_classes) {
                    a.class_count = classes.count.data(); a.class_member = classes.member.data();
                    a.class_end = classes.end.data(); a.class_phi = classes.phi.data();
                }
                k.exact_extrinsic_initial(a);
                for (int g = 0; g < G; ++g) {
                    const int k0 = ptr[static_cast<std::size_t>(g)], k1 = ptr[static_cast<std::size_t>(g) + 1];
                    for (int l = 0; l < W; ++l) {
                        const float e = lane_min(lane_max(ev[static_cast<std::size_t>(g) * Wz + static_cast<std::size_t>(l)], -cap), cap);
                        for (int q = k0; q < k1; ++q) {
                            const std::size_t j = static_cast<std::size_t>(ind[static_cast<std::size_t>(q)]);
                            const float got = out[j * Wz + static_cast<std::size_t>(l)];
                            if (k1 - k0 == 1) {
                                expect(same_bits(got, e), "cycle-0 publication: a singleton receives its clipped evidence");
                                continue;
                            }
                            if (!((active >> l) & 1U)) {
                                expect(same_bits(got, sentinel), "cycle-0 publication leaves an inactive lane untouched");
                                continue;
                            }
                            const float mag = lane_min(ProbePhi::phi(ProbePhi::phi(std::fabs(e)) + phi[j]), cap);
                            const float want = e == 0.0f ? 0.0f : ((e < 0.0f) != (neg[j] != 0)) ? -mag : mag;
                            expect(same_bits(got, want), std::string("cycle-0 publication == unflushed member rule") +
                                    (with_classes ? " through the classes" : "") + ", object " + k.name);
                            ++compared;
                        }
                    }
                }
            }
        }
        // the one-ulp pair separates on this fixture, so a tolerance key could not pass
        for (float e : {cap, 17.0f, 3.0f})
            for (int g = 2; g < G; g += 7)
                for (int q = ptr[static_cast<std::size_t>(g)]; q + 1 < ptr[static_cast<std::size_t>(g) + 1]; ++q) {
                    const float x = phi[static_cast<std::size_t>(ind[static_cast<std::size_t>(q)])];
                    const float y = phi[static_cast<std::size_t>(ind[static_cast<std::size_t>(q) + 1U])];
                    if (!same_bits(x, y) && !same_bits(ProbePhi::phi(ProbePhi::phi(e) + x), ProbePhi::phi(ProbePhi::phi(e) + y)))
                        ulp_pair_separates = true;
                }
    }
    expect(ulp_pair_separates, "coefficients one ulp apart publish different bits");
    std::cout << "  cycle-0 coefficient classes: " << classed << " of " << G << " groups classed, " << compared
              << " member lanes equal the member rule on every object\n";
}

// A random local graph and a random group layout over it.
struct ProbeTile {
    int rows = 0, cols = 0, edges = 0, max_col = 0, max_row = 0;
    std::vector<int> csr_ptr{0}, csr_ind, csc_ptr, csc_row, csc_edge, order_rows, order_cols;
    std::vector<int> group_ptr{0}, group_ind;  // cols groups over `parents` parents
    int parents = 0, max_group = 0;
};

ProbeTile make_probe_tile(std::mt19937_64& rng) {
    ProbeTile t;
    t.rows = 4 + static_cast<int>(rng() % 9);
    t.cols = 6 + static_cast<int>(rng() % 12);
    for (int r = 0; r < t.rows; ++r) {
        const int deg = 1 + static_cast<int>(rng() % 6);
        std::vector<std::uint8_t> used(static_cast<std::size_t>(t.cols), 0U);
        for (int e = 0; e < deg; ++e) {
            const int c = static_cast<int>(rng() % static_cast<std::uint64_t>(t.cols));
            if (!used[static_cast<std::size_t>(c)]) { used[static_cast<std::size_t>(c)] = 1U; t.csr_ind.push_back(c); }
        }
        t.csr_ptr.push_back(static_cast<int>(t.csr_ind.size()));
        t.max_row = std::max(t.max_row, t.csr_ptr.back() - t.csr_ptr[t.csr_ptr.size() - 2]);
    }
    t.edges = static_cast<int>(t.csr_ind.size());
    t.csc_ptr.assign(static_cast<std::size_t>(t.cols) + 1U, 0);
    t.csc_row.assign(static_cast<std::size_t>(t.edges), 0);
    t.csc_edge.assign(static_cast<std::size_t>(t.edges), 0);
    for (int c : t.csr_ind) ++t.csc_ptr[static_cast<std::size_t>(c) + 1];
    for (int c = 0; c < t.cols; ++c) {
        t.csc_ptr[static_cast<std::size_t>(c) + 1] += t.csc_ptr[static_cast<std::size_t>(c)];
        t.max_col = std::max(t.max_col, t.csc_ptr[static_cast<std::size_t>(c) + 1] - t.csc_ptr[static_cast<std::size_t>(c)]);
    }
    std::vector<int> fill(t.csc_ptr.begin(), t.csc_ptr.end() - 1);
    for (int r = 0; r < t.rows; ++r) for (int e = t.csr_ptr[static_cast<std::size_t>(r)]; e < t.csr_ptr[static_cast<std::size_t>(r) + 1]; ++e) {
        const int c = t.csr_ind[static_cast<std::size_t>(e)];
        t.csc_row[static_cast<std::size_t>(fill[static_cast<std::size_t>(c)])] = r;
        t.csc_edge[static_cast<std::size_t>(fill[static_cast<std::size_t>(c)]++)] = e;
    }
    t.order_rows.resize(static_cast<std::size_t>(t.rows));
    t.order_cols.resize(static_cast<std::size_t>(t.cols));
    for (int r = 0; r < t.rows; ++r) t.order_rows[static_cast<std::size_t>(r)] = r;
    for (int c = 0; c < t.cols; ++c) t.order_cols[static_cast<std::size_t>(c)] = c;
    std::shuffle(t.order_rows.begin(), t.order_rows.end(), rng);
    std::shuffle(t.order_cols.begin(), t.order_cols.end(), rng);
    for (int g = 0; g < t.cols; ++g) {
        const int d = 1 + static_cast<int>(rng() % 4);
        for (int q = 0; q < d; ++q) t.group_ind.push_back(t.parents++);
        t.group_ptr.push_back(static_cast<int>(t.group_ind.size()));
        t.max_group = std::max(t.max_group, d);
    }
    std::shuffle(t.group_ind.begin(), t.group_ind.end(), rng);
    return t;
}

// Reals: zeros of both signs, 1e-6 magnitudes, the cap, subnormals, weak values, unit magnitudes (exact ties) and the
// uniform bulk. Codes: zeros, units, the cap, the type's last two codes and the bulk up to the cap or the last code.
template <typename T>
T probe_value(std::mt19937_64& rng, T cap) {
    if constexpr (std::is_integral_v<T>) {
        constexpr int last = std::numeric_limits<T>::max();
        const int sign = (rng() & 1) ? 1 : -1, span = (rng() & 1) ? cap : last;
        switch (rng() % 10) {
            case 0: case 1: return T(0);
            case 2: return static_cast<T>(sign);
            case 3: return static_cast<T>(sign * cap);
            case 4: return static_cast<T>(sign * last);
            case 5: return static_cast<T>(sign * (last - 1));
            default: return static_cast<T>(static_cast<int>(rng() % static_cast<std::uint64_t>(2 * span + 1)) - span);
        }
    } else {
        std::uniform_real_distribution<T> any(-cap, cap), weak(T(-1), T(1));
        switch (rng() % 14) {
            case 0: return T(0);
            case 1: return -T(0);
            case 2: return (rng() & 1) ? T(1e-6) : T(-1e-6);
            case 3: return (rng() & 1) ? cap : -cap;
            case 4: return std::numeric_limits<T>::denorm_min() * ((rng() & 1) ? T(1) : T(-1));
            case 5: return weak(rng);
            case 6: return (rng() & 1) ? T(1) : T(-1);
            default: return any(rng);
        }
    }
}

// Lane `lane` of a [slots][W] block as a [slots][1] vector.
template <typename T>
std::vector<T> lane_slice(const std::vector<T>& wide, std::size_t width, int lane) {
    std::vector<T> out(wide.size() / width);
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = wide[i * width + static_cast<std::size_t>(lane)];
    return out;
}

// Lane `lane` of a syndrome of lane words, as one-lane words.
std::vector<std::uint16_t> lane_syndrome(const std::vector<std::uint16_t>& wide, int lane) {
    std::vector<std::uint16_t> out(wide);
    for (auto& word : out) word = static_cast<std::uint16_t>((word >> lane) & 1U);
    return out;
}

// The entries of a lane table (`vec`, W lanes) that read and write a real sector's tile, against the scalar table run on
// each lane alone, byte for byte: the local visit bodies (default and non-default transforms, local checks, partial
// budgets, orders, partial active masks), the prior install, the evidence export and the cycle-0 exact publication, on
// zeros of both signs, exact ties, subnormals, the cap and degree-one rows.
template <typename T>
void lane_visit_parity(const ldpc::sector_simd::Kernels<T>& ref, const ldpc::sector_simd::Kernels<T>& vec,
                       const std::string& at) {
    using namespace ldpc::sector_simd;
    const int VW = vec.width;
    const std::size_t Wz = static_cast<std::size_t>(VW);
    const std::uint32_t all_lanes = (1U << VW) - 1U;
    std::mt19937_64 rng(4804);
    const T cap = T(30);
    for (int rep = 0; rep < 500; ++rep) {
        const ProbeTile t = make_probe_tile(rng);
        const std::size_t C = static_cast<std::size_t>(t.cols), E = static_cast<std::size_t>(t.edges);
        const std::size_t R = static_cast<std::size_t>(t.rows), N = static_cast<std::size_t>(t.parents);
        const bool zero_heavy = rep % 4 == 3;  // half the values of a quarter of the tiles are zeros
        const auto value = [&](T c) { return zero_heavy && (rng() & 1) ? ((rng() & 1) ? T(0) : -T(0)) : probe_value(rng, c); };
        std::vector<T> prior(C * Wz), P0(C * Wz), R0(E * Wz);
        for (auto& x : prior) x = value(cap);
        for (auto& x : R0) x = value(cap);
        for (auto& x : P0) x = value(cap);
        // the same tile in every lane on some repetitions: exact cross-lane ties
        if (rep % 5 == 0) {
            for (std::size_t i = 0; i < C; ++i) for (std::size_t l = 1; l < Wz; ++l) { P0[i * Wz + l] = P0[i * Wz]; prior[i * Wz + l] = prior[i * Wz]; }
            for (std::size_t i = 0; i < E; ++i) for (std::size_t l = 1; l < Wz; ++l) R0[i * Wz + l] = R0[i * Wz];
        }
        std::vector<std::uint16_t> syn(R);
        for (auto& x : syn) x = static_cast<std::uint16_t>(rng() & all_lanes);
        // ---- local visits: two independent draws per axis
        for (int body = 0; body < 4; ++body) {
            const bool vertical = (body & 1) != 0;
            struct State {
                std::vector<T> P, Rm, scratch;
                std::vector<std::uint16_t> syn;
                LocalVisitArgs<T> a;
            };
            const int iterations = 1 + static_cast<int>(rng() % 5);
            const int interval = static_cast<int>(rng() % 3);
            const bool order = (rng() & 1) != 0;
            const std::uint32_t active = rep % 3 == 0 ? all_lanes : static_cast<std::uint32_t>(rng() & all_lanes);
            Transform<T> tf;
            tf.cap = cap;
            if (rng() & 1) {
                tf.offset = T(0.25); tf.normalization = T(0.75); tf.clamp = (rng() & 1) ? T(6) : T(0);
                tf.default_transform = false;
            }
            const auto run = [&](const Kernels<T>& k, int lane) {
                const std::size_t W = static_cast<std::size_t>(k.width);
                State st;
                st.P = lane < 0 ? P0 : lane_slice(P0, Wz, lane);
                st.Rm = lane < 0 ? R0 : lane_slice(R0, Wz, lane);
                st.syn = lane < 0 ? syn : lane_syndrome(syn, lane);
                st.scratch.assign((R + static_cast<std::size_t>(t.edges)) * W, T(0));
                LocalVisitArgs<T>& a = st.a;
                a.geo = Geometry{t.rows, t.cols, t.edges, t.max_col, t.csr_ptr.data(), t.csr_ind.data(),
                                 t.csc_ptr.data(), t.csc_row.data(), t.csc_edge.data()};
                a.tile = SectorTile<T>{st.P.data(), st.Rm.data(), st.syn.data()};
                a.scratch = st.scratch.data();
                a.tf = tf;
                a.order = order ? (vertical ? t.order_cols.data() : t.order_rows.data()) : nullptr;
                a.iterations = iterations;
                a.check_interval = interval;
                a.active_mask = lane < 0 ? active : ((active >> lane) & 1U);
                (vertical ? k.local_visit_v_minsum : k.local_visit_h_minsum)(a);
                return st;
            };
            const State y = run(vec, -1);
            std::uint64_t lane_iterations = 0;
            int max_iterations = 0;
            for (int lane = 0; lane < VW; ++lane) {
                const State x = run(ref, lane);
                const bool on = ((active >> lane) & 1U) != 0;
                expect(same_bits(x.P, lane_slice(y.P, Wz, lane)) && same_bits(x.Rm, lane_slice(y.Rm, Wz, lane)),
                       at + "local visit " + (vertical ? "v" : "h") + " min-sum");
                expect(((y.a.satisfied_mask >> lane) & 1U) == (x.a.satisfied_mask & 1U),
                        at + "locally satisfied lanes");
                lane_iterations += x.a.active_lane_iterations;
                if (on) max_iterations = std::max(max_iterations, x.a.iterations_executed);
            }
            expect(y.a.active_lane_iterations == lane_iterations && y.a.iterations_executed == max_iterations,
                    at + "active lane iterations sum and the tile runs its longest lane");
        }
        // ---- prior install, evidence export and the cycle-0 exact publication
        for (int warm = 0; warm < 2; ++warm) {
            std::vector<T> Py(C * Wz, T(7)), Ry(R0);
            InstallArgs<T> ia;
            ia.columns = t.cols; ia.edges = t.edges; ia.csc_ptr = t.csc_ptr.data(); ia.csc_edge = t.csc_edge.data();
            ia.warm = warm != 0;
            ia.new_prior = prior.data(); ia.posterior = Py.data(); ia.messages = Ry.data(); vec.install_prior(ia);
            for (int lane = 0; lane < VW; ++lane) {
                std::vector<T> Px(C, T(7)), Rx = lane_slice(R0, Wz, lane), pr = lane_slice(prior, Wz, lane);
                ia.new_prior = pr.data(); ia.posterior = Px.data(); ia.messages = Rx.data(); ref.install_prior(ia);
                expect(same_bits(Px, lane_slice(Py, Wz, lane)) && same_bits(Rx, lane_slice(Ry, Wz, lane)),
                        at + "install_prior");
            }
        }
        {
            std::vector<T> ey(C * Wz, T(7));
            EvidenceArgs<T> ea;
            ea.columns = t.cols; ea.csc_ptr = t.csc_ptr.data(); ea.csc_edge = t.csc_edge.data();
            ea.posterior = P0.data(); ea.posterior_columns = t.cols; ea.active_mask = all_lanes;
            ea.messages = R0.data(); ea.evidence = ey.data(); vec.export_evidence(ea);
            for (int lane = 0; lane < VW; ++lane) {
                std::vector<T> ex(C, T(7)), rl = lane_slice(R0, Wz, lane), pl = lane_slice(P0, Wz, lane);
                ea.posterior = pl.data(); ea.active_mask = 1U;
                ea.messages = rl.data(); ea.evidence = ex.data(); ref.export_evidence(ea);
                expect(same_bits(ex, lane_slice(ey, Wz, lane)), at + "export_evidence");
            }
        }
        {
            std::vector<T> ev(C * Wz), excl_phi(N), xi_y(N * Wz, T(7));
            for (auto& x : ev) x = value(cap);
            for (auto& x : excl_phi) x = std::fabs(probe_value(rng, T(3)));
            std::vector<std::uint8_t> excl_neg(N);
            for (auto& x : excl_neg) x = static_cast<std::uint8_t>(rng() & 1U);
            const std::uint32_t active = rep % 3 == 0 ? all_lanes : static_cast<std::uint32_t>(rng() & all_lanes);
            ExactInitialArgs<T> xa;
            xa.columns = t.cols; xa.group_parent_ptr = t.group_ptr.data(); xa.group_parent_ind = t.group_ind.data();
            xa.excl_phi = excl_phi.data(); xa.excl_neg = excl_neg.data(); xa.cap = cap;
            xa.evidence = ev.data(); xa.active_mask = active; xa.out = xi_y.data(); vec.exact_extrinsic_initial(xa);
            for (int lane = 0; lane < VW; ++lane) {
                const std::vector<T> el = lane_slice(ev, Wz, lane);
                std::vector<T> xi_x(N, T(7));
                xa.evidence = el.data(); xa.active_mask = (active >> lane) & 1U; xa.out = xi_x.data(); ref.exact_extrinsic_initial(xa);
                expect(same_bits(xi_x, lane_slice(xi_y, Wz, lane)), at + "exact_extrinsic_initial");
            }
        }
    }
}

// The entries that every element type shares, against the scalar table on each lane: hard check, decision export,
// min-sum group rules, beliefs, cavities and evidence. Rows of one to six columns, groups of one to four parents,
// codes up to both rails.
template <typename T>
void lane_entry_parity(const ldpc::sector_simd::Kernels<T>& ref, const ldpc::sector_simd::Kernels<T>& vec,
                       const std::string& at) {
    using namespace ldpc::sector_simd;
    constexpr bool codes = std::is_integral_v<T>;
    const int VW = vec.width;
    const std::size_t Wz = static_cast<std::size_t>(VW);
    std::mt19937_64 rng(4806);
    std::uint64_t satisfied = 0, unsatisfied = 0;
    for (int rep = 0; rep < 500; ++rep) {
        const ProbeTile t = make_probe_tile(rng);
        const std::size_t C = static_cast<std::size_t>(t.cols), E = static_cast<std::size_t>(t.edges);
        const std::size_t R = static_cast<std::size_t>(t.rows), N = static_cast<std::size_t>(t.parents);
        const T last = codes ? std::numeric_limits<T>::max() : T(30);
        const T cap = !codes || rep % 3 == 2 ? last : rep % 3 == 1 ? T(60) : T(1);
        const bool zero_heavy = rep % 4 == 3;  // half the values of a quarter of the tiles are zeros
        const auto values = [&](std::size_t count, T limit) {
            std::vector<T> out(count);
            for (auto& x : out)
                x = zero_heavy && (rng() & 1) ? static_cast<T>((rng() & 1) ? T(0) : -T(0)) : probe_value(rng, limit);
            return out;
        };
        const auto lane_equal = [&](const auto& one, const auto& wide, int lane) {
            return same_bits(one, lane_slice(wide, Wz, lane));
        };
        const std::vector<T> messages = values(E * Wz, cap), posterior = values(C * Wz, cap);
        // ---- hard check and decision export: random syndromes, and the posterior's own with one row of one lane flipped
        {
            std::vector<std::uint16_t> syn(R, 0U);
            for (std::size_t r = 0; r < R; ++r) for (std::size_t l = 0; l < Wz; ++l) {
                std::uint32_t odd = rep & 1 ? 0U : static_cast<std::uint32_t>(rng() & 1U);
                if (rep & 1) for (int e = t.csr_ptr[r]; e < t.csr_ptr[r + 1]; ++e)
                    odd ^= posterior[static_cast<std::size_t>(t.csr_ind[static_cast<std::size_t>(e)]) * Wz + l] <= T(0) ? 1U : 0U;
                syn[r] = static_cast<std::uint16_t>(syn[r] | (odd << l));
            }
            if (rep % 4 == 1) syn[rng() % R] ^= static_cast<std::uint16_t>(1U << (rng() % Wz));
            std::vector<std::uint8_t> hy(C * Wz, 9U), hz(C * Wz, 9U);
            HardCheckArgs<T> ha;
            ha.geo = Geometry{t.rows, t.cols, t.edges, t.max_col, t.csr_ptr.data(), t.csr_ind.data(),
                              t.csc_ptr.data(), t.csc_row.data(), t.csc_edge.data()};
            ha.posterior = posterior.data(); ha.syndrome = syn.data(); ha.hard = hy.data(); vec.hard_check(ha);
            const std::uint32_t sy = ha.satisfied_mask;
            ha.hard = hz.data(); ha.satisfied_mask = 0xABCDU; vec.export_hard(ha);
            expect(same_bits(hy, hz) && ha.satisfied_mask == 0xABCDU,
                    at + "export_hard == hard_check's decision bytes and leaves the mask");
            for (int lane = 0; lane < VW; ++lane) {
                const std::vector<T> pl = lane_slice(posterior, Wz, lane);
                const std::vector<std::uint16_t> sl = lane_syndrome(syn, lane);
                std::vector<std::uint8_t> hx(C, 9U);
                ha.posterior = pl.data(); ha.syndrome = sl.data(); ha.hard = hx.data(); ref.hard_check(ha);
                expect(lane_equal(hx, hy, lane) && ((sy >> lane) & 1U) == (ha.satisfied_mask & 1U), at + "hard_check");
                ++((ha.satisfied_mask & 1U) ? satisfied : unsatisfied);
            }
        }
        // ---- min-sum group rules
        {
            const std::vector<T> other = values(N * Wz, last), lambda = values(N, codes ? last : T(12));
            const std::vector<T> evidence = values(C * Wz, codes ? last : T(60));  // past the cap, as a sum of messages is
            std::vector<T> excl_mag(N);
            std::vector<std::uint8_t> excl_neg(N);
            for (std::size_t j = 0; j < N; ++j) {
                excl_mag[j] = static_cast<T>(std::abs(probe_value(rng, last)));
                if (rng() % 5 == 0) excl_mag[j] = codes ? std::numeric_limits<T>::max() : std::numeric_limits<T>::infinity();
                excl_neg[j] = static_cast<std::uint8_t>(rng() & 1U);
            }
            struct Out { std::vector<T> cavity, alpha, installed, extrinsic, initial; };
            const auto run = [&](const Kernels<T>& k, const std::vector<T>& n, const std::vector<T>& ev, const std::vector<T>& stored) {
                const std::size_t W = static_cast<std::size_t>(k.width);
                Out o{std::vector<T>(N * W, T(7)), std::vector<T>(C * W, T(7)), std::vector<T>(C * W, T(7)),
                      std::vector<T>(N * W, T(7)), std::vector<T>(N * W, T(7))};
                InstallArgs<T> ia;
                ia.columns = t.cols; ia.edges = t.edges; ia.posterior = o.installed.data(); ia.csc_ptr = t.csc_ptr.data();
                ia.csc_edge = t.csc_edge.data(); ia.warm = true; ia.storage_cap = rep & 4 ? last : cap;
                std::vector<T> copy(stored);
                ia.messages = copy.data();
                GroupArgs<T> ga;
                ga.columns = t.cols; ga.group_parent_ptr = t.group_ptr.data(); ga.group_parent_ind = t.group_ind.data();
                ga.excl_mag = excl_mag.data(); ga.excl_neg = excl_neg.data(); ga.cap = cap; ga.lambda = lambda.data();
                ga.other = n.data(); ga.cavity = o.cavity.data(); ga.evidence = ev.data(); ga.alpha = o.alpha.data();
                if (rep & 2) ga.install = &ia;
                k.minsum_aggregate(ga);
                ga.out = o.extrinsic.data(); k.minsum_extrinsic(ga);
                ga.out = o.initial.data(); k.minsum_extrinsic_initial(ga);
                return o;
            };
            const Out y = run(vec, other, evidence, messages);
            for (int lane = 0; lane < VW; ++lane) {
                const Out x = run(ref, lane_slice(other, Wz, lane), lane_slice(evidence, Wz, lane), lane_slice(messages, Wz, lane));
                expect(lane_equal(x.alpha, y.alpha, lane) && lane_equal(x.cavity, y.cavity, lane), at + "minsum_aggregate");
                expect(lane_equal(x.installed, y.installed, lane), at + "minsum_aggregate's warm install");
                expect(lane_equal(x.extrinsic, y.extrinsic, lane), at + "minsum_extrinsic");
                expect(lane_equal(x.initial, y.initial, lane), at + "minsum_extrinsic_initial");
            }
        }
        // ---- parent beliefs, and the parent cavity of a real table
        {
            const std::vector<T> lambda = values(N, codes ? last : T(12)), nx = values(N * Wz, last);
            std::vector<T> nz = values(N * Wz, last);
            // beliefs of exactly zero, and one step to either side on codes
            for (std::size_t i = 0; i < nz.size(); ++i) if (rng() % 3 == 0) {
                if constexpr (codes)
                    nz[i] = static_cast<T>(std::clamp(-lambda[i / Wz] - nx[i] + static_cast<int>(rng() % 3) - 1, -int{last}, int{last}));
                else nz[i] = -(lambda[i / Wz] + nx[i]);
            }
            std::vector<int> index;
            for (int j = 0; j < t.parents; ++j) if (rng() & 1) index.push_back(j);
            for (int indexed = 0; indexed < 2; ++indexed) {
                const auto run = [&](const Kernels<T>& k, const std::vector<T>& x, const std::vector<T>& z) {
                    std::pair<std::vector<T>, std::vector<std::uint16_t>> o{std::vector<T>(x.size(), T(7)), std::vector<std::uint16_t>(N, 0xFFFFU)};
                    ParentArgs<T> pa;
                    pa.parents = t.parents; pa.lambda = lambda.data(); pa.cap = cap; pa.other = x.data(); pa.n_x = x.data(); pa.n_z = z.data();
                    if (indexed) { pa.index = index.data(); pa.index_count = static_cast<int>(index.size()); }
                    pa.out = o.first.data(); pa.mask = o.second.data();
                    if constexpr (!codes) k.parent_cavity(pa);
                    k.belief_hard(pa);
                    return o;
                };
                const auto y = run(vec, nx, nz);
                for (int lane = 0; lane < VW; ++lane) {
                    const auto x = run(ref, lane_slice(nx, Wz, lane), lane_slice(nz, Wz, lane));
                    expect(lane_equal(x.first, y.first, lane), at + "parent_cavity");
                    bool ok = true;
                    for (std::size_t j = 0; j < N; ++j) ok = ok && ((y.second[j] >> lane) & 1U) == (x.second[j] & 1U);
                    expect(ok, at + "belief_hard");
                }
            }
        }
        // ---- the evidence codes: the messages' sum, the posterior less a prior per lane, less a prior per column
        if constexpr (codes) {
            const std::vector<T> lane_prior = values(C * Wz, last), column_prior = values(C, last), whole = values(C * Wz, last);
            const char* const forms[] = {"export_codes from the messages", "export_codes less a prior per lane",
                                         "export_codes less a prior per column"};
            for (int form = 0; form < 3; ++form) {
                const auto run = [&](const Kernels<T>& k, const std::vector<T>& m, const std::vector<T>& p, const std::vector<T>& prior) {
                    std::vector<T> o(p.size(), T(7));
                    CodeEvidenceArgs<T> ea;
                    ea.columns = t.cols; ea.messages = m.data(); ea.csc_ptr = t.csc_ptr.data(); ea.csc_edge = t.csc_edge.data();
                    ea.evidence = o.data(); ea.cap = cap;
                    if (form > 0) { ea.posterior = p.data(); ea.prior = form == 1 ? prior.data() : column_prior.data(); ea.prior_lanes = form == 1; }
                    k.export_codes(ea);
                    return o;
                };
                const std::vector<T> y = run(vec, messages, whole, lane_prior);
                for (int lane = 0; lane < VW; ++lane)
                    expect(lane_equal(run(ref, lane_slice(messages, Wz, lane), lane_slice(whole, Wz, lane),
                                           lane_slice(lane_prior, Wz, lane)), y, lane), at + forms[form]);
            }
        }
    }
    expect(satisfied > 100 && unsatisfied > 100, at + "the hard check meets satisfied and unsatisfied lanes");
}

// The integer lane tables this host runs, tiles and one-lane.
template <typename Q>
std::vector<ldpc::sector_simd::Kernels<Q>> runnable_code_tables() {
    using namespace ldpc::sector_simd;
    using ldpc::runtime::CpuSimdBackend;
    std::vector<Kernels<Q>> tables;
    for (const auto cap : {CpuSimdBackend::Avx2, CpuSimdBackend::Avx512}) for (const bool single : {false, true}) {
        const auto isa = single ? select_sector_single_kernels_f32(cap).isa : select_sector_kernels_f32(cap, 0).isa;
        const Kernels<Q> k = [&] {
            if constexpr (std::is_same_v<Q, std::int8_t>) return single ? select_sector_single_kernels_i8(isa) : select_sector_kernels_i8(isa);
            else return single ? select_sector_single_kernels_i16(isa) : select_sector_kernels_i16(isa);
        }();
        if (std::string(k.name) != "scalar" &&
            std::none_of(tables.begin(), tables.end(), [&](const auto& t) { return std::string(t.name) == k.name; }))
            tables.push_back(k);
    }
    return tables;
}

// Every lane table this host runs against its element type's scalar table: float64 (AVX2 four lanes, NEON two), float32
// tiles (NEON four, AVX2 eight, AVX-512 sixteen) and the int16 and int8 tables, tiles and one-lane. The float32 one-lane
// table is test_w1_fma_table_parity's.
void test_lane_table_parity() {
    using namespace ldpc::sector_simd;
    using ldpc::runtime::CpuSimdBackend;
    const Kernels<double> ref = select_sector_kernels_f64(CpuSimdBackend::Avx512, 1);
    expect(std::string(ref.name) == "scalar" && ref.width == 1, "the forced width-1 float64 table is the scalar body");
    expect(select_sector_kernels_f64(CpuSimdBackend::Scalar, 0).width == 1,
            "a scalar cap selects the scalar float64 body");
    for (int width : {2, 8, 16}) {
        bool threw = false;
        try { (void)select_sector_kernels_f64(CpuSimdBackend::Avx512, width); } catch (const std::exception&) { threw = true; }
        expect(threw, "a float64 lane width other than 1 and 4 is refused: " + std::to_string(width));
    }
    const auto widest = select_sector_kernels_f32(CpuSimdBackend::Avx512, 0);
    const Kernels<double> vec = select_sector_kernels_f64(CpuSimdBackend::Avx512, 0);
    expect((vec.width > 1) == (widest.width > 1), "a host with a float32 lane table has a float64 one");
    std::string tables;
    const auto check = [&]<typename T>(const Kernels<T>& scalar, const Kernels<T>& lanes, const char* type) {
        const std::string at = std::string(type) + " table '" + lanes.name + "', " + std::to_string(lanes.width) +
                               " lanes == the scalar table per lane: ";
        if constexpr (!std::is_integral_v<T>) lane_visit_parity(scalar, lanes, at);
        lane_entry_parity(scalar, lanes, at);
        tables += std::string(tables.empty() ? "" : ", ") + type + " " + lanes.name + " x" + std::to_string(lanes.width);
    };
    if (vec.width > 1) {
        expect((vec.width == 4 && std::string(vec.name) == "avx2" && vec.isa == CpuSimdBackend::Avx2) ||
                    (vec.width == 2 && std::string(vec.name) == "neon" && vec.isa == CpuSimdBackend::Neon),
                "the float64 lane table is the AVX2 four-lane or the NEON two-lane table");
        bool threw = false;
        try { (void)select_sector_kernels_f64(CpuSimdBackend::Neon, 4); } catch (const std::exception&) { threw = true; }
        expect(threw, "a cap below AVX2 refuses the forced float64 width 4");
        check(ref, vec, "float64");
    } else {
        expect(std::string(vec.name) == "scalar",
                "without a runnable vector object the float64 selection is the scalar body");
    }
    for (const auto& k : runnable_float_tables())
        if (k.width > 1) check(select_sector_kernels_f32(CpuSimdBackend::Avx512, 1), k, "float32");
    const auto codes = [&]<typename Q>(const Kernels<Q>& scalar, const char* type) {
        const auto runnable = runnable_code_tables<Q>();
        expect(runnable.size() >= (widest.width > 1 ? 2U : 0U),
                std::string("a host with a float32 lane table has a tile and a one-lane table: ") + type);
        for (const auto& k : runnable) check(scalar, k, type);
    };
    codes(select_sector_kernels_i16(CpuSimdBackend::Scalar), "int16");
    codes(select_sector_kernels_i8(CpuSimdBackend::Scalar), "int8");
    std::cout << "  lane tables == the scalar table per lane: " << (tables.empty() ? "none runnable here" : tables) << "\n";
}

// A dense cavity may fill parents outside the consuming sector. Every selected
// parent keeps the scalar indexed result, including clipping and signed zeros.
void test_w1_dense_cavity() {
    using namespace ldpc::sector_simd;
    using ldpc::runtime::CpuSimdBackend;
    const auto scalar = select_sector_single_kernels_f32(CpuSimdBackend::Scalar);
    int cases = 0;
    for (const auto cap : {CpuSimdBackend::Avx2, CpuSimdBackend::Avx512}) {
        const auto table = select_sector_single_kernels_f32(cap);
        for (const int parents : {0, 1, 7, 8, 9, 15, 16, 17, 35}) {
            const float values[] = {-0.0F, 0.0F, 1.0F, -1.0F, 30.0F, -30.0F, 0x1p24F, -0x1p24F};
            std::vector<float> prior(static_cast<std::size_t>(parents)), other(prior.size());
            std::vector<float> expected(prior.size(), 9.0F), got = expected;
            std::vector<int> index;
            for (int j = 0; j < parents; ++j) {
                prior[static_cast<std::size_t>(j)] = values[j % 8];
                other[static_cast<std::size_t>(j)] = values[(j / 2) % 8];
                if (j % 3 != 1) index.push_back(j);
            }
            ParentArgs<float> a;
            a.parents = parents; a.lambda = prior.data(); a.other = other.data(); a.cap = 30.0F;
            a.index = index.data(); a.index_count = static_cast<int>(index.size()); a.out = expected.data();
            scalar.parent_cavity(a);
            a.index = nullptr; a.out = got.data(); table.parent_cavity(a);
            for (const int j : index)
                expect(std::memcmp(&expected[static_cast<std::size_t>(j)], &got[static_cast<std::size_t>(j)], sizeof(float)) == 0,
                        "dense cavity keeps indexed scalar bits: " + std::string(table.name));
            ++cases;
        }
    }
    std::cout << "  width-1 dense cavity: " << cases << " selected-parent and tail cases\n";
}

// Every entry of the width-1 FMA table against the scalar body: visits, install, export, hard check, group rules and
// beliefs.
void test_w1_fma_table_parity() {
    using namespace ldpc::sector_simd;
    const Kernels<float> ref = select_sector_kernels_f32(ldpc::runtime::CpuSimdBackend::Avx512, 1);
    const Kernels<float> fma = select_sector_single_kernels_f32(ldpc::runtime::CpuSimdBackend::Avx512);
    const Kernels<float> capped = select_sector_single_kernels_f32(ldpc::runtime::CpuSimdBackend::Scalar);
    expect(std::string(ref.name) == "scalar" && ref.width == 1, "the forced width-1 table is the baseline scalar body");
    expect(std::string(capped.name) == "scalar", "a scalar cap selects the baseline width-1 body for single shots");
    expect(fma.width == 1, "the single-shot table has width 1");
    if (select_sector_kernels_f32(ldpc::runtime::CpuSimdBackend::Avx512, 0).width > 1) {
        const std::string name = fma.name;
        expect(name == "avx2-w1-fma" || name == "avx512-w1-fma" || name == "neon-w1-fma",
                "an admitted vector object also serves the single-shot width-1 FMA table");
    }
    if (std::string(fma.name) == "scalar") {
        std::cout << "  width-1 FMA table: none admitted here (single shots run the scalar body)\n";
        return;
    }
    std::mt19937_64 rng(4801);
    const float cap = 30.0f;
    std::uint64_t compared = 0;
    for (int rep = 0; rep < 600; ++rep) {
        const ProbeTile t = make_probe_tile(rng);
        const std::size_t C = static_cast<std::size_t>(t.cols), E = static_cast<std::size_t>(t.edges);
        const std::size_t R = static_cast<std::size_t>(t.rows), N = static_cast<std::size_t>(t.parents);
        std::vector<float> prior(C), P0(C), R0(E);
        for (auto& x : prior) x = probe_value(rng, cap);
        for (auto& x : R0) x = probe_value(rng, cap);
        for (auto& x : P0) x = probe_value(rng, cap);
        std::vector<std::uint16_t> syn(R);
        for (auto& x : syn) x = static_cast<std::uint16_t>(rng() & 1U);
        // ---- local visits: two independent draws per axis
        for (int body = 0; body < 4; ++body) {
            const bool vertical = (body & 1) != 0;
            struct State {
                std::vector<float> P, Rm, scratch;
                LocalVisitArgs<float> a;
            };
            const int iterations = 1 + static_cast<int>(rng() % 5);
            const int interval = static_cast<int>(rng() % 3);
            const bool order = (rng() & 1) != 0;
            const std::uint32_t active = (rng() % 5) == 0 ? 0U : 1U;
            Transform<float> tf;
            tf.cap = cap;
            if (rng() & 1) {
                tf.offset = 0.25f; tf.normalization = 0.75f; tf.clamp = (rng() & 1) ? 6.0f : 0.0f;
                tf.default_transform = false;
            }
            const auto run = [&](const Kernels<float>& k) {
                State st;
                st.P = P0; st.Rm = R0;
                st.scratch.assign(R + static_cast<std::size_t>(t.edges), 0.0f);
                LocalVisitArgs<float>& a = st.a;
                a.geo = Geometry{t.rows, t.cols, t.edges, t.max_col, t.csr_ptr.data(), t.csr_ind.data(),
                                 t.csc_ptr.data(), t.csc_row.data(), t.csc_edge.data()};
                a.tile = SectorTile<float>{st.P.data(), st.Rm.data(), syn.data()};
                a.scratch = st.scratch.data();
                a.tf = tf;
                a.order = order ? (vertical ? t.order_cols.data() : t.order_rows.data()) : nullptr;
                a.iterations = iterations;
                a.check_interval = interval;
                a.active_mask = active;
                (vertical ? k.local_visit_v_minsum : k.local_visit_h_minsum)(a);
                return st;
            };
            const State x = run(ref), y = run(fma);
            expect(same_bits(x.P, y.P) && same_bits(x.Rm, y.Rm),
                    std::string("w1 FMA table == scalar body: local visit ") + (vertical ? "v" : "h") + " min-sum");
            expect(x.a.satisfied_mask == y.a.satisfied_mask && x.a.iterations_executed == y.a.iterations_executed &&
                    x.a.active_lane_iterations == y.a.active_lane_iterations,
                    "w1 FMA table == scalar body: local visit outputs and work counters");
            ++compared;
        }
        // ---- prior install, evidence export, hard check and decision export
        for (int warm = 0; warm < 2; ++warm) {
            std::vector<float> Px(C, 7.0f), Py(C, 7.0f), Rx(R0), Ry(R0);
            InstallArgs<float> ia;
            ia.columns = t.cols; ia.edges = t.edges; ia.new_prior = prior.data();
            ia.csc_ptr = t.csc_ptr.data(); ia.csc_edge = t.csc_edge.data(); ia.warm = warm != 0;
            ia.posterior = Px.data(); ia.messages = Rx.data(); ref.install_prior(ia);
            ia.posterior = Py.data(); ia.messages = Ry.data(); fma.install_prior(ia);
            expect(same_bits(Px, Py) && same_bits(Rx, Ry), "w1 FMA table == scalar body: install_prior");
        }
        {
            std::vector<float> ex(C, 7.0f), ey(C, 7.0f);
            EvidenceArgs<float> ea;
            ea.columns = t.cols; ea.messages = R0.data(); ea.csc_ptr = t.csc_ptr.data(); ea.csc_edge = t.csc_edge.data();
            ea.posterior = P0.data(); ea.posterior_columns = t.cols; ea.active_mask = 1U;
            ea.evidence = ex.data(); ref.export_evidence(ea);
            ea.evidence = ey.data(); fma.export_evidence(ea);
            expect(same_bits(ex, ey), "w1 FMA table == scalar body: export_evidence");
            std::vector<std::uint8_t> hx(C, 9U), hy(C, 9U), hz(C, 9U);
            HardCheckArgs<float> ha;
            ha.geo = Geometry{t.rows, t.cols, t.edges, t.max_col, t.csr_ptr.data(), t.csr_ind.data(),
                              t.csc_ptr.data(), t.csc_row.data(), t.csc_edge.data()};
            ha.posterior = P0.data(); ha.syndrome = syn.data();
            ha.hard = hx.data(); ref.hard_check(ha);
            const std::uint32_t sx = ha.satisfied_mask;
            ha.hard = hy.data(); fma.hard_check(ha);
            expect(same_bits(hx, hy) && sx == ha.satisfied_mask, "w1 FMA table == scalar body: hard_check");
            ha.hard = hz.data(); ha.satisfied_mask = 0xABCDU; fma.export_hard(ha);
            expect(same_bits(hx, hz) && ha.satisfied_mask == 0xABCDU, "export_hard == hard_check's decision bytes and leaves the mask");
        }
        // ---- group rules
        {
            std::vector<float> cav(N), ev(C), alpha_x(C, 7.0f), alpha_y(C, 7.0f), out_x(N, 7.0f), out_y(N, 7.0f);
            for (auto& x : cav) x = probe_value(rng, cap);
            for (auto& x : ev) x = probe_value(rng, cap);
            std::vector<float> excl_mag(N), excl_phi(N);
            std::vector<std::uint8_t> excl_neg(N);
            for (std::size_t j = 0; j < N; ++j) {
                excl_mag[j] = (rng() % 5) == 0 ? std::numeric_limits<float>::infinity() : std::fabs(probe_value(rng, cap));
                excl_phi[j] = std::fabs(probe_value(rng, 3.0f));
                excl_neg[j] = static_cast<std::uint8_t>(rng() & 1U);
            }
            std::vector<float> lam(N), cav_x(N, 7.0f), cav_y(N, 7.0f);
            for (auto& x : lam) x = probe_value(rng, 12.0f);
            GroupArgs<float> ga;
            ga.columns = t.cols; ga.group_parent_ptr = t.group_ptr.data(); ga.group_parent_ind = t.group_ind.data();
            ga.lambda = lam.data(); ga.other = cav.data(); ga.evidence = ev.data(); ga.excl_mag = excl_mag.data();
            ga.excl_neg = excl_neg.data(); ga.cap = cap;
            ga.cavity = cav_y.data(); ga.alpha = alpha_y.data(); fma.minsum_aggregate(ga);
            ga.cavity = cav_x.data(); ga.alpha = alpha_x.data(); ref.minsum_aggregate(ga);
            expect(same_bits(alpha_x, alpha_y) && same_bits(cav_x, cav_y), "w1 FMA table == scalar body: minsum_aggregate");
            for (int initial = 0; initial < 2; ++initial) {
                std::fill(out_x.begin(), out_x.end(), 7.0f); std::fill(out_y.begin(), out_y.end(), 7.0f);
                const auto rule = [&](const Kernels<float>& k) { return initial ? k.minsum_extrinsic_initial : k.minsum_extrinsic; };
                ga.out = out_x.data(); rule(ref)(ga);
                ga.out = out_y.data(); rule(fma)(ga);
                expect(same_bits(out_x, out_y), "w1 FMA table == scalar body: minsum extrinsic (cycle 0 and later)");
            }
            for (int flush = 0; flush < 2; ++flush) {
                std::fill(out_x.begin(), out_x.end(), 7.0f); std::fill(out_y.begin(), out_y.end(), 7.0f);
                ExactInitialArgs<float> xa;
                xa.columns = t.cols; xa.group_parent_ptr = t.group_ptr.data(); xa.group_parent_ind = t.group_ind.data();
                xa.evidence = ev.data(); xa.excl_phi = excl_phi.data(); xa.excl_neg = excl_neg.data(); xa.cap = cap;
                xa.active_mask = (rng() & 1) ? 1U : 0U; xa.flush_subnormals = flush != 0;
                xa.out = out_x.data(); ref.exact_extrinsic_initial(xa);
                xa.out = out_y.data(); fma.exact_extrinsic_initial(xa);
                expect(same_bits(out_x, out_y), "w1 FMA table == scalar body: exact_extrinsic_initial");
            }
            {
                std::vector<float> phi_x(N, 7.0f), phi_y(N, 7.0f), pre_x(static_cast<std::size_t>(t.max_group), 0.0f), pre_y(pre_x);
                std::fill(alpha_x.begin(), alpha_x.end(), 7.0f); std::fill(alpha_y.begin(), alpha_y.end(), 7.0f);
                std::fill(out_x.begin(), out_x.end(), 7.0f); std::fill(out_y.begin(), out_y.end(), 7.0f);
                std::vector<std::uint32_t> mask_x(N, 0U), mask_y(N, 0U);
                ExactLaneArgs<float> la;
                la.columns = t.cols; la.group_parent_ptr = t.group_ptr.data(); la.group_parent_ind = t.group_ind.data();
                la.lambda = lam.data(); la.other = cav.data();
                la.evidence = ev.data(); la.cap = cap; la.active_mask = (rng() % 4) ? 1U : 0U;
                la.member_phi = phi_x.data(); la.member_mask = mask_x.data(); la.alpha = alpha_x.data(); la.prefix = pre_x.data(); la.out = out_x.data();
                ref.exact_aggregate(la); ref.exact_extrinsic(la);
                la.member_phi = phi_y.data(); la.member_mask = mask_y.data(); la.alpha = alpha_y.data(); la.prefix = pre_y.data(); la.out = out_y.data();
                fma.exact_aggregate(la); fma.exact_extrinsic(la);
                expect(same_bits(phi_x, phi_y) && mask_x == mask_y && same_bits(alpha_x, alpha_y) && same_bits(out_x, out_y),
                        "w1 FMA table == scalar body: exact_aggregate / exact_extrinsic (lane exact math)");
            }
            // ---- parent-level ops
            {
                std::vector<float> lambda(N);
                for (auto& x : lambda) x = probe_value(rng, 12.0f);
                std::vector<float> nx(N), nz(N);
                for (auto& x : nx) x = probe_value(rng, cap);
                for (auto& x : nz) x = probe_value(rng, cap);
                std::vector<int> index;
                for (int j = 0; j < t.parents; ++j) if (rng() & 1) index.push_back(j);
                for (int indexed = 0; indexed < 2; ++indexed) {
                    ParentArgs<float> pa;
                    pa.parents = t.parents; pa.lambda = lambda.data(); pa.other = nx.data(); pa.n_x = nx.data();
                    pa.n_z = nz.data(); pa.cap = cap;
                    if (indexed) { pa.index = index.data(); pa.index_count = static_cast<int>(index.size()); }
                    std::vector<float> ox(N, 7.0f), oy(N, 7.0f);
                    pa.out = ox.data(); ref.parent_cavity(pa);
                    pa.out = oy.data(); fma.parent_cavity(pa);
                    expect(same_bits(ox, oy), "w1 FMA table == scalar body: parent_cavity");
                    std::vector<std::uint16_t> mx(N, 0xFFFFU), my(N, 0xFFFFU);
                    pa.mask = mx.data(); ref.belief_hard(pa);
                    pa.mask = my.data(); fma.belief_hard(pa);
                    expect(same_bits(mx, my), "w1 FMA table == scalar body: belief_hard");
                }
            }
        }
    }
    std::cout << "  width-1 FMA table '" << fma.name << "' == scalar body on every entry: " << compared
              << " local visits and their install/export/check/group/parent companions\n";
}

// The scans of every float and double table against their definition: the nonzero lane masks, and the nonzero bytes of a
// row of zeros and ones, for lengths around 16, 32 and 64 and for sparse, dense and empty rows.
template <typename T>
void check_mask_scans(const ldpc::sector_simd::Kernels<T>& k, const std::string& label,
                      std::uint64_t& compared) {
    std::mt19937_64 rng(4802);
    const auto check = [&](const auto& scan, const char* name, auto zero, const auto& nonzero) {
        for (int n : {0, 1, 7, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 127, 128, 129, 257, 512, 1949, 5000}) {
            for (int density : {0, 1, 8, 64, 1000}) {
                std::vector<decltype(zero)> row(static_cast<std::size_t>(n), zero);
                std::vector<int> wanted, got(static_cast<std::size_t>(n) + 1, -1);
                for (int i = 0; i < n; ++i)
                    if (static_cast<int>(rng() % 1000) < density) row[static_cast<std::size_t>(i)] = nonzero(), wanted.push_back(i);
                expect(scan != nullptr, label + ": the table carries " + name);
                if (!scan) return;
                got.resize(static_cast<std::size_t>(scan(row.data(), n, got.data())));
                expect(got == wanted, label + ": " + name + " n=" + std::to_string(n) + " density=" + std::to_string(density));
                ++compared;
            }
        }
    };
    check(k.nonzero_masks, "nonzero_masks", std::uint16_t{0},
          [&] { return static_cast<std::uint16_t>(rng() % 3 == 0 ? 0x8000U : 1U + rng() % 0xFFFFU); });
    check(k.set_bytes, "set_bytes", std::uint8_t{0}, [] { return std::uint8_t{1}; });
}

void test_candidate_mask_scans() {
    using namespace ldpc::sector_simd;
    using ldpc::runtime::CpuSimdBackend;
    std::uint64_t compared = 0;
    check_mask_scans(select_sector_kernels_f32(CpuSimdBackend::Avx512, 1), "f32 scalar", compared);
    check_mask_scans(select_sector_kernels_f64(CpuSimdBackend::Avx512, 1), "f64 scalar", compared);
    const Kernels<float> single = select_sector_single_kernels_f32(CpuSimdBackend::Avx512);
    check_mask_scans(single, std::string("f32 single ") + single.name, compared);
    const Kernels<float> lanes = select_sector_kernels_f32(CpuSimdBackend::Avx512, 0);
    check_mask_scans(lanes, std::string("f32 lanes ") + lanes.name, compared);
    const Kernels<double> lanes64 = select_sector_kernels_f64(CpuSimdBackend::Avx512, 0);
    check_mask_scans(lanes64, std::string("f64 lanes ") + lanes64.name, compared);
    const Kernels<float> lanes8 = select_sector_kernels_f32(CpuSimdBackend::Avx2, 0);
    check_mask_scans(lanes8, std::string("f32 lanes ") + lanes8.name, compared);
    std::cout << "  candidate mask scans: " << compared << " cases (single " << single.name
              << ", lanes " << lanes.name << ", f64 lanes " << lanes64.name << ")\n";
}

// The decision bytes of every table (every width this host runs) equal the
// per-lane `posterior <= 0` rule, signed zeros, subnormals and NaN included.
void test_hard_decision_export() {
    using namespace ldpc::sector_simd;
    std::mt19937_64 rng(4802);
    for (const auto& k : runnable_double_tables()) {
        const std::size_t Wz = static_cast<std::size_t>(k.width);
        for (int rep = 0; rep < 200; ++rep) {
            const ProbeTile t = make_probe_tile(rng);
            const std::size_t C = static_cast<std::size_t>(t.cols);
            std::vector<double> P(C * Wz);
            for (auto& x : P) x = (rng() % 9) == 0 ? std::numeric_limits<double>::quiet_NaN() : probe_value(rng, 30.0);
            std::vector<std::uint16_t> syn(static_cast<std::size_t>(t.rows), 0U);
            std::vector<std::uint8_t> hard(C * Wz, 9U);
            HardCheckArgs<double> ha;
            ha.geo = Geometry{t.rows, t.cols, t.edges, t.max_col, t.csr_ptr.data(), t.csr_ind.data(),
                              t.csc_ptr.data(), t.csc_row.data(), t.csc_edge.data()};
            ha.posterior = P.data(); ha.syndrome = syn.data(); ha.hard = hard.data();
            k.export_hard(ha);
            bool ok = true;
            for (std::size_t i = 0; i < P.size(); ++i) ok = ok && hard[i] == (P[i] <= 0.0 ? 1U : 0U);
            expect(ok, std::string("export_hard == posterior <= 0 per lane, float64 object ") + k.name);
        }
    }
    for (const auto& k : runnable_float_tables()) {
        const int W = k.width;
        for (int rep = 0; rep < 200; ++rep) {
            const ProbeTile t = make_probe_tile(rng);
            const std::size_t C = static_cast<std::size_t>(t.cols), Wz = static_cast<std::size_t>(W);
            std::vector<float> P(C * Wz);
            for (auto& x : P) x = (rng() % 9) == 0 ? std::numeric_limits<float>::quiet_NaN() : probe_value(rng, 30.0f);
            std::vector<std::uint16_t> syn(static_cast<std::size_t>(t.rows), 0U);
            std::vector<std::uint8_t> hard(C * Wz, 9U);
            HardCheckArgs<float> ha;
            ha.geo = Geometry{t.rows, t.cols, t.edges, t.max_col, t.csr_ptr.data(), t.csr_ind.data(),
                              t.csc_ptr.data(), t.csc_row.data(), t.csc_edge.data()};
            ha.posterior = P.data(); ha.syndrome = syn.data(); ha.hard = hard.data();
            k.export_hard(ha);
            bool ok = true;
            for (std::size_t i = 0; i < P.size(); ++i) ok = ok && hard[i] == (P[i] <= 0.0f ? 1U : 0U);
            expect(ok, std::string("export_hard == posterior <= 0 per lane, object ") + k.name);
        }
    }
}

}  // namespace

int main() {
    check_phi_tail();
    test_w1_fma_table_parity();
    test_w1_dense_cavity();
    test_candidate_mask_scans();
    test_hard_decision_export();
    test_quantized_local_kernel<std::int8_t>();
    test_quantized_local_kernel<std::int16_t>();
    test_integer_row_lanes<std::int16_t>();
    test_local_satisfied<std::int8_t>();
    test_local_satisfied<std::int16_t>();
    test_threshold_screens<std::int8_t>();
    test_threshold_screens<std::int16_t>();
    test_integer_row_lanes<std::int8_t>();
    test_code_install_columns<std::int16_t>();
    test_code_install_columns<std::int8_t>();
    test_float_row_lanes();
    test_dense_code_interface();
    test_quantized_install_export<std::int16_t>();
    test_quantized_install_export<std::int8_t>();
    test_directed_evidence();
    test_evidence_nonfinite_lanes();
    test_boxplus();
    test_tiny_factor_specialisations<float>();
    test_tiny_factor_specialisations<double>();
    test_exact_exclusions<float>();
    test_exact_exclusions<double>();
    test_kernel_references();
    test_exact_lane_kernels();
    test_lane_phi_flush_invariance();
    test_deferred_message_bound();
    test_exact_initial_classes();
    test_lane_table_parity();
    return ldpc_test::finish();
}
