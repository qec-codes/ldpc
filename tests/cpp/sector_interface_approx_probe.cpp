// Native probe of the sector family's min-sum interface rule layout
// (shared/sector_group_lanes.hpp, shared/sector_interface_approx.hpp): the
// rule-neutral lane layout's invariants and the all-groups width-1 entries of
// the gather objects' float tables against the per-group scalar body.
#include "support/check.hpp"

#include "ldpc/decoders/sector/sector_decoder.hpp"
#include "ldpc/decoders/sector/shared/sector_interface_approx.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using ldpc_test::expect, ldpc_test::finish, ldpc_test::same_bits;

namespace {

namespace sd = ldpc::sector_detail;
namespace ss = ldpc::sector_simd;

struct GroupLayout {
    int columns = 0, parents = 0;
    std::vector<int> ptr, ind;
};

// Groups of every degree 1..31 (3..6 and the plateau edges several times),
// over a shuffled parent order with parents outside the sector.
GroupLayout make_layout(std::mt19937_64& rng) {
    std::vector<int> degrees;
    for (int d = 1; d <= 31; ++d) degrees.push_back(d);
    for (int d : {2, 3, 4, 5, 6, 3, 4, 5, 6, 10, 11, 15, 16, 1, 1}) degrees.push_back(d);
    std::shuffle(degrees.begin(), degrees.end(), rng);
    GroupLayout g;
    g.columns = static_cast<int>(degrees.size());
    int incidences = 0;
    for (int d : degrees) incidences += d;
    g.parents = incidences + 7;
    std::vector<int> parent(static_cast<std::size_t>(g.parents));
    for (int j = 0; j < g.parents; ++j) parent[static_cast<std::size_t>(j)] = j;
    std::shuffle(parent.begin(), parent.end(), rng);
    g.ptr.push_back(0);
    int next = 0;
    for (int d : degrees) {
        for (int k = 0; k < d; ++k) g.ind.push_back(parent[static_cast<std::size_t>(next++)]);
        g.ptr.push_back(static_cast<int>(g.ind.size()));
    }
    return g;
}

// Values with ties, signed zeros, negatives and magnitudes above the cap.
float probe_value(std::mt19937_64& rng) {
    static const float mags[] = {0.0f, 0.25f, 0.5f, 1.0f, 1.0f, 2.0f, 3.5f, 7.0f, 7.0f, 7.0f, 12.0f, 29.5f, 30.0f,
                                 31.0f, 45.0f};
    const float m = mags[rng() % (sizeof(mags) / sizeof(mags[0]))];
    const float jitter = (rng() % 4) == 0 ? static_cast<float>(rng() % 1000) * 1e-3f : 0.0f;
    return (rng() & 1) ? -(m + jitter) : (m + jitter);
}


// ---------------------------------------------------------------------------
// 1. the rule-neutral lane layout (shared/sector_group_lanes.hpp)
// ---------------------------------------------------------------------------
// Every group in exactly one live lane, chunks of one degree in ascending
// degree, member k of lane l at offset + k * 16 + l with its prior, padding
// lanes repeating lane 0, and a per-parent flag's row bits zero on padding.
void test_group_lanes() {
    std::mt19937_64 rng(6506);
    for (int rep = 0; rep < 50; ++rep) {
        const GroupLayout g = make_layout(rng);
        std::vector<double> lambda(static_cast<std::size_t>(g.parents));
        std::vector<std::uint8_t> flag(static_cast<std::size_t>(g.parents));
        for (std::size_t j = 0; j < lambda.size(); ++j) {
            lambda[j] = static_cast<double>(probe_value(rng));
            flag[j] = static_cast<std::uint8_t>(rng() & 1U);
        }
        const auto b = sd::prepare_group_lanes<float>(g.columns, g.ptr.data(), g.ind.data(), lambda.data());
        const auto rows = b.member_row_bits(flag.data());
        std::vector<int> seen(static_cast<std::size_t>(g.columns), 0);
        bool ok = true;
        int previous = 0;
        std::size_t row = 0;
        const auto at = [](const std::vector<int>& v, int i) { return v[static_cast<std::size_t>(i)]; };
        for (int c = 0; c < b.chunks(); ++c) {
            const int d = at(b.chunk, 3 * c), live = at(b.chunk, 3 * c + 1), offset = at(b.chunk, 3 * c + 2);
            ok &= live >= 1 && live <= sd::kGroupBucketLanes && d >= previous;
            previous = d;
            for (int l = 0; l < sd::kGroupBucketLanes; ++l) {
                const int grp = at(b.group, c * sd::kGroupBucketLanes + l);
                ok &= at(g.ptr, grp + 1) - at(g.ptr, grp) == d;
                ok &= l < live || grp == at(b.group, c * sd::kGroupBucketLanes);
                if (l < live) ++seen[static_cast<std::size_t>(grp)];
            }
            for (int k = 0; k < d; ++k, ++row) {
                for (int l = 0; l < sd::kGroupBucketLanes; ++l) {
                    const int lane = l < live ? l : 0;
                    const int grp = at(b.group, c * sd::kGroupBucketLanes + lane);
                    const int i = offset + k * sd::kGroupBucketLanes + l;
                    const int p = at(b.parent, i);
                    ok &= p == at(g.ind, at(g.ptr, grp) + k);
                    ok &= same_bits(b.lambda[static_cast<std::size_t>(i)], static_cast<float>(lambda[static_cast<std::size_t>(p)]));
                    const bool bit = (rows[row] >> l) & 1U;
                    ok &= bit == (l < live && flag[static_cast<std::size_t>(p)] != 0);
                }
            }
        }
        ok &= row == rows.size() && b.parent.size() == b.lambda.size();
        for (const int count : seen) ok &= count == 1;
        expect(ok, "the lane layout's invariants, rep " + std::to_string(rep));
    }
}

// ---------------------------------------------------------------------------
// 2. the all-groups width-1 entries against the per-group scalar body
// ---------------------------------------------------------------------------
// Every width-1 table that runs the all-groups layout (group_bucket_lanes)
// stores the scalar per-group body's bits: cavity, alpha, the fused install,
// the extrinsic and the cycle-0 extrinsic, on layouts of every degree 1..31
// (partial chunks, both AVX2 halves) and on one with full chunks of one
// degree.
void test_bucket_route() {
    using ldpc::runtime::CpuSimdBackend;
    const ss::Kernels<float> scalar = ss::select_sector_kernels_f32(CpuSimdBackend::Scalar, 1);
    expect(scalar.group_bucket_lanes == 0, "the baseline scalar table runs the per-group bodies");
    std::mt19937_64 rng(6505);
    std::uint64_t compared = 0;
    int tables = 0;
    for (const auto cap_isa : {CpuSimdBackend::Avx2, CpuSimdBackend::Avx512, CpuSimdBackend::Neon}) {
        const ss::Kernels<float> k = ss::select_sector_single_kernels_f32(cap_isa);
        if (k.isa != cap_isa || k.group_bucket_lanes == 0) continue;  // the cap is an upper bound
        expect(k.group_bucket_lanes == sd::kGroupBucketLanes, "the all-groups chunk width");
        ++tables;
        for (int rep = 0; rep < 60; ++rep) {
            GroupLayout g = make_layout(rng);
            if (rep % 5 == 0) {  // full chunks of one degree, then a partial one
                g = GroupLayout{};
                const int d = 2 + static_cast<int>(rng() % 9), groups = 16 * 3 + 1 + static_cast<int>(rng() % 15);
                g.columns = groups;
                g.parents = groups * d + 3;
                g.ptr.push_back(0);
                for (int a = 0; a < groups; ++a) {
                    for (int i = 0; i < d; ++i) g.ind.push_back(a + i * groups);
                    g.ptr.push_back(static_cast<int>(g.ind.size()));
                }
            }
            const std::size_t N = static_cast<std::size_t>(g.parents), C = static_cast<std::size_t>(g.columns);
            std::vector<double> lambda_d(N);
            for (auto& x : lambda_d) x = static_cast<double>(probe_value(rng)) + ((rng() & 3) == 0 ? 1e-9 : 0.0);
            std::vector<float> lambda(N), other(N), evidence(C), alpha0(C), excl_mag(N, std::numeric_limits<float>::infinity());
            std::vector<std::uint8_t> excl_neg(N, 0U);
            for (std::size_t j = 0; j < N; ++j) lambda[j] = static_cast<float>(lambda_d[j]);
            for (auto& x : other) x = probe_value(rng);
            for (auto& x : evidence) x = probe_value(rng);
            sd::prepare_minsum_initial_priors<float>(g.columns, g.ptr.data(), g.ind.data(), lambda_d.data(), 30.0f,
                                                     alpha0.data(), excl_mag.data(), excl_neg.data());
            const auto b = sd::prepare_minsum_group_lanes<float>(g.columns, g.ptr.data(), g.ind.data(), lambda_d.data(),
                                                                g.parents, 30.0f);
            std::vector<int> csc_ptr{0}, csc_edge;
            for (std::size_t a = 0; a < C; ++a) {
                const int n = static_cast<int>(rng() % 4);
                for (int i = 0; i < n; ++i) csc_edge.push_back(static_cast<int>(csc_edge.size()));
                csc_ptr.push_back(static_cast<int>(csc_edge.size()));
            }
            std::vector<float> messages(csc_edge.size());
            for (auto& x : messages) x = probe_value(rng);
            {
                struct Out {
                    std::vector<float> cavity, alpha, posterior, out, out0;
                };
                const auto run = [&](const ss::Kernels<float>& kt, bool buckets) {
                    Out o{std::vector<float>(N, -5.0f), std::vector<float>(C, -5.0f), std::vector<float>(C, -5.0f),
                          std::vector<float>(N, -5.0f), std::vector<float>(N, -5.0f)};
                    ss::InstallArgs<float> ia;
                    ia.columns = g.columns;
                    ia.posterior = o.posterior.data();
                    ia.messages = messages.data();
                    ia.csc_ptr = csc_ptr.data();
                    ia.csc_edge = csc_edge.data();
                    ia.warm = true;
                    ss::GroupArgs<float> ga;
                    ga.columns = g.columns;
                    ga.group_parent_ptr = g.ptr.data();
                    ga.group_parent_ind = g.ind.data();
                    ga.cavity = o.cavity.data();
                    ga.lambda = lambda.data();
                    ga.other = other.data();
                    ga.alpha = o.alpha.data();
                    ga.install = &ia;
                    ga.evidence = evidence.data();
                    ga.excl_mag = excl_mag.data();
                    ga.excl_neg = excl_neg.data();
                    ga.cap = 30.0f;
                    if (buckets) {
                        ga.bucket_chunks = b.lanes.chunks();
                        ga.bucket_chunk = b.lanes.chunk.data();
                        ga.bucket_group = b.lanes.group.data();
                        ga.bucket_parent = b.lanes.parent.data();
                        ga.bucket_lambda = b.lanes.lambda.data();
                        ga.bucket_excl_mag = b.excl_mag.data();
                        ga.bucket_excl_neg = b.excl_neg.data();
                    }
                    kt.minsum_aggregate(ga);
                    ga.out = o.out.data();
                    kt.minsum_extrinsic(ga);
                    ga.out = o.out0.data();
                    kt.minsum_extrinsic_initial(ga);
                    return o;
                };
                const Out want = run(scalar, false), got = run(k, true), fallback = run(k, false);
                const auto same = [](const std::vector<float>& x, const std::vector<float>& y) {
                    if (x.size() != y.size()) return false;
                    for (std::size_t i = 0; i < x.size(); ++i)
                        if (!same_bits(x[i], y[i])) return false;
                    return true;
                };
                const std::string at = std::string(k.name) + " rep" + std::to_string(rep);
                expect(same(want.cavity, got.cavity) && same(want.alpha, got.alpha) &&
                            same(want.posterior, got.posterior),
                        at + ": all-groups aggregate == per-group body (cavity, alpha, install)");
                expect(same(want.out, got.out), at + ": all-groups extrinsic == per-group body");
                expect(same(want.out0, got.out0), at + ": all-groups cycle-0 extrinsic == per-group body");
                expect(same(want.out, fallback.out) && same(want.alpha, fallback.alpha) && same(want.out0, fallback.out0) &&
                            same(want.cavity, fallback.cavity) && same(want.posterior, fallback.posterior),
                        at + ": without the layout the table runs the per-group body");
                compared += N;
            }
        }
    }
    std::cout << "  all-groups width-1 entries: " << tables << " tables, " << compared << " parents per entry\n";
}

}  // namespace

int main() {
    test_group_lanes();
    test_bucket_route();
    return finish();
}
