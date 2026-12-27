// sector_pair_iteration_probe.cpp
//
// The int16 tile's pair iteration (sector_kernels.inc, horizontal_iteration_pairs: 16-bit lanes, two edges of a row a
// register), bound in place of the AVX2 or AVX-512 int16 table's horizontal visit under the decoder's admission:
//   1. the kernel: after every iteration its posteriors and messages equal the widened body's on sector-like graphs
//      (row degrees 0..40, odd and even), with full, partial and staggered tiles, the presets' transform, an offset
//      with a clamp and the cap alone, random and saturating priors; every message it writes lies within the cap
//      code; stored messages up to C_max above the visit's own cap code (a path whose cap is below the largest)
//      still give the widened body's bytes; forced onto a row naming a column twice it differs, which is why the
//      admission refuses such a graph;
//   2. the admission: each admitted table binds the pair body at the presets' numerics (the witness), keeps the
//      widened body when 2 C_max > 32767 over the int16 paths (one path's cap alone above the bound), and refuses
//      a graph with a repeated column, adjacent or apart; the scalar tables have no pair body, and the AVX2
//      width-1 table's is its own row-lane word iteration;
//   3. the decoder: each vector batch matches the scalar int16 table on cold and warm (feedback) paths,
//      hard-reweight paths, per-path numerics and a second call on the same owner, with the debug assertion that
//      every stored message lies within C_max live at each visit.
// Exit 77 when neither x86 vector object can run.
#include "support/check.hpp"
#include "support/sector_model_input.hpp"

#include "ldpc/decoders/sector/sector_decoder.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ldpc::sector_detail {
// The decoder's one test-access friend, defined here for this probe.
struct HardReweightAccess {
    template <typename T> static auto& workspace(SectorDecoder<T>& d) { return d.workspace(0); }
    template <typename T> static bool admitted(const SectorDecoder<T>& d, const SectorGraph& g) {
        return d.pair_iteration_admitted(g);
    }
    template <typename T> static int bound(const SectorDecoder<T>& d) { return d.i16_message_bound(); }
};
}  // namespace ldpc::sector_detail

using ldpc_test::expect, ldpc_test::finish, ldpc_test::failures;
using ldpc_test::batch, ldpc_test::random_model;

namespace {
using namespace ldpc;
using Access = sector_detail::HardReweightAccess;
using Q = std::int16_t;
struct Graph {
    int rows = 0, columns = 0;
    std::vector<int> ptr{0}, ind, order;
};
// Rows of degree 0..40 (odd and even, degree one included) over distinct columns, in a shuffled row order.
Graph sector_like(std::mt19937_64& rng) {
    Graph g;
    g.rows = 64;
    g.columns = 600;
    for (int r = 0; r < g.rows; ++r) {
        const int degree = r == 3 ? 0 : r == 5 ? 1 : static_cast<int>(rng() % 41);
        std::vector<int> cols(static_cast<std::size_t>(g.columns));
        for (int c = 0; c < g.columns; ++c) cols[static_cast<std::size_t>(c)] = c;
        std::shuffle(cols.begin(), cols.end(), rng);
        g.ind.insert(g.ind.end(), cols.begin(), cols.begin() + degree);
        g.ptr.push_back(static_cast<int>(g.ind.size()));
    }
    for (int r = 0; r < g.rows; ++r) g.order.push_back(r);
    std::shuffle(g.order.begin(), g.order.end(), rng);
    return g;
}

struct Tile {
    std::vector<Q> P, R;
    std::vector<std::uint16_t> S;
};
sector_simd::LocalVisitArgs<Q> args_of(const Graph& g, Tile& t, const sector_simd::Transform<Q>& tf, std::uint32_t active) {
    sector_simd::LocalVisitArgs<Q> a;
    a.geo.rows = g.rows;
    a.geo.columns = g.columns;
    a.geo.edges = static_cast<int>(g.ind.size());
    a.geo.csr_ptr = g.ptr.data();
    a.geo.csr_ind = g.ind.data();
    a.tile.posterior = t.P.data();
    a.tile.messages = t.R.data();
    a.tile.syndrome = t.S.data();
    a.tf = tf;
    a.order = g.order.data();
    a.iterations = 1;
    a.active_mask = active;
    return a;
}
sector_simd::Transform<Q> transform(Q cap, Q offset, Q clamp, std::int16_t q15) {
    sector_simd::Transform<Q> tf;
    tf.cap = cap;
    tf.offset = offset;
    tf.clamp = clamp;
    tf.normalization_q15 = q15;
    tf.storage_cap = 32767;
    tf.default_transform = offset == 0 && clamp == 0 && q15 == 0;
    return tf;
}

// Seven iterations of the widened body and the pair body from one start; true when every iteration left equal bytes.
// `live` lanes carry shots (the rest hold arbitrary codes); `stagger` drops lane l after iteration 1 + (l + seed) % 7.
bool run_case(const sector_simd::Kernels<Q>& table, sector_simd::LocalVisitBody<Q> pairs, const Graph& g,
              const sector_simd::Transform<Q>& tf, std::mt19937_64& rng, int priors, int live, bool stagger,
              Q message_bound, bool check_bound) {
    const auto W = static_cast<std::size_t>(table.width);
    const std::size_t E = g.ind.size();
    Tile shipped;
    shipped.P.resize(static_cast<std::size_t>(g.columns) * W);
    shipped.R.assign(E * W, 0);
    shipped.S.assign(static_cast<std::size_t>(g.rows), 0);
    for (auto& p : shipped.P) {
        const int v = static_cast<int>(rng() % 6001) - 3000;
        p = static_cast<Q>(priors == 1 ? (v > 0 ? 32767 : -32767) : v);
    }
    for (std::size_t i = 0; i < shipped.R.size(); ++i) {
        if (static_cast<int>(i % W) >= live)
            shipped.R[i] = static_cast<Q>(static_cast<int>(rng() % 65535) - 32767);
        else if (message_bound > 0)
            shipped.R[i] = static_cast<Q>(static_cast<int>(rng() % static_cast<std::uint64_t>(2 * message_bound + 1)) - message_bound);
    }
    for (auto& s : shipped.S) s = static_cast<std::uint16_t>(rng() & ((1U << live) - 1U));
    Tile paired = shipped;
    std::uint32_t active = (1U << live) - 1U;
    const int seed = static_cast<int>(rng() % 7);
    for (int iteration = 1; iteration <= 7 && active; ++iteration) {
        auto a = args_of(g, shipped, tf, active);
        auto b = args_of(g, paired, tf, active);
        table.local_visit_h_minsum(a);
        pairs(b);
        if (shipped.P != paired.P || shipped.R != paired.R) return false;
        if (check_bound) {
            bool within = true;
            for (std::size_t i = 0; i < E * W; ++i)
                if ((active >> (i % W)) & 1U) within = within && paired.R[i] >= -tf.cap && paired.R[i] <= tf.cap;
            expect(within, "every message the iteration writes lies within the cap code");
        }
        if (stagger)
            for (int l = 0; l < table.width; ++l)
                if (iteration >= 1 + (l + seed) % 7) active &= ~(1U << l);
    }
    return true;
}

void check_kernel(const sector_simd::Kernels<Q>& table, sector_simd::LocalVisitBody<Q> pairs) {
    std::mt19937_64 rng(20261112);
    const auto preset = transform(1920, 0, 0, 28672);
    const auto offset_clamp = transform(1920, 16, 1600, 28672);
    const auto cap_only = transform(1920, 0, 0, 0);
    for (int graph = 0; graph < 4; ++graph) {
        const Graph g = sector_like(rng);
        for (const auto* tf : {&preset, &offset_clamp, &cap_only})
            for (int priors = 0; priors < 2; ++priors)
                for (int tile = 0; tile < 3; ++tile)
                    for (int rep = 0; rep < 4; ++rep)
                        expect(run_case(table, pairs, g, *tf, rng, priors, tile == 1 ? table.width - 3 : table.width, tile == 2, 0, true),
                                "the pair body equals the widened body after every iteration (graph " + std::to_string(graph) +
                                ", priors " + std::to_string(priors) + ", tile " + std::to_string(tile) + ")");
        // stored messages up to C_max = 1920 on a visit whose own cap code is 1000
        const auto smaller = transform(1000, 0, 0, 28672);
        for (int rep = 0; rep < 8; ++rep)
            expect(run_case(table, pairs, g, smaller, rng, rep & 1, table.width, rep >= 4, 1920, false),
                    "messages within C_max above the path's own cap give the widened body's bytes");
    }
    // forced onto a row naming a column twice in one register, the pair body differs
    Graph g = sector_like(rng);
    int r = 0;
    while (g.ptr[static_cast<std::size_t>(r) + 1] - g.ptr[static_cast<std::size_t>(r)] < 4) ++r;
    g.ind[static_cast<std::size_t>(g.ptr[static_cast<std::size_t>(r)]) + 1] = g.ind[static_cast<std::size_t>(g.ptr[static_cast<std::size_t>(r)])];
    bool differs = false;
    for (int rep = 0; rep < 4 && !differs; ++rep) differs = !run_case(table, pairs, g, preset, rng, 0, table.width, false, 0, false);
    expect(differs, "the pair body forced onto a repeated column differs from the widened body");
}

SectorOptions<float> int16_options(runtime::CpuSimdBackend cap) {
    SectorOptions<float> o;
    o.message_precision = SerialEnsembleMessagePrecision::Int16;
    o.paths = 4;
    o.passes = 3;
    o.iterations_per_pass = {1, 2, 4};
    o.min_sum_normalization = 0.875f;
    o.backend_cap = cap;
    o.force_lane_width = cap == runtime::CpuSimdBackend::Avx2 ? 8 : 16;
    return o;
}

bool pair_bound(SectorDecoder<float>& d) {
    auto& ws = Access::workspace(d);
    bool bound = true;
    for (int s = 0; s < 2; ++s) {
        const auto& k = ws.sector[s].i16.kernels;
        bound = bound && k.local_visit_h_minsum == sector_simd::select_sector_pair_visit_i16(k);
    }
    return bound;
}

// The vector int16 batch (pair body where admitted) against the scalar int16 table on two calls of one owner.
void check_decoder(const std::string& label, SectorOptions<float> o, bool expect_pairs, std::mt19937_64& rng) {
    const auto in = random_model(rng, 40, 220, 0.1);
    const auto model = std::make_shared<const SectorModel>(in);
    SectorOptions<float> s = o;
    s.backend_cap = runtime::CpuSimdBackend::Scalar;
    s.force_lane_width = 0;
    SectorDecoder<float> vector(model, o), scalar(model, s);
    for (int call = 0; call < 2; ++call) {
        const std::size_t shots = 37;
        std::vector<std::vector<std::uint8_t>> syndromes(
            shots, std::vector<std::uint8_t>(static_cast<std::size_t>(in.detector_count)));
        for (auto& syndrome : syndromes)
            for (auto& bit : syndrome) bit = static_cast<std::uint8_t>(rng() % 9 == 0);
        expect(batch(vector, syndromes, 1) == batch(scalar, syndromes, 1), label + ": vector and scalar batches agree");
    }
    expect(pair_bound(vector) == expect_pairs, label + ": the pair body is " + (expect_pairs ? "" : "not ") + "bound");
}

void check_admission_and_decoder(runtime::CpuSimdBackend cap) {
    std::mt19937_64 rng(77);
    check_decoder("presets' numerics, cold", int16_options(cap), true, rng);
    auto warm = int16_options(cap);
    warm.warm = true;
    check_decoder("warm feedback installs", warm, true, rng);
    auto hard = int16_options(cap);
    for (int path = 0; path < 4; ++path)
        hard.path_exchanges.push_back({path & 1 ? SectorPriorPolicy::HardReweight : SectorPriorPolicy::Feedback,
                                       SectorInterfaceRule::Exact, true, 0.75});
    check_decoder("hard-reweight paths", hard, true, rng);
    auto mixed = int16_options(cap);
    mixed.path_message_frac_bits = {6, 8, 6, 7};  // cap codes 1920, 7680, 1920, 3840: C_max 7680
    check_decoder("per-path numerics within the bound", mixed, true, rng);
    auto wide = int16_options(cap);
    wide.llr_cap = 64.0f;
    wide.path_message_frac_bits = {6, 8, 6, 6};  // one path's cap code 16384: 2 C_max > 32767
    check_decoder("one path above the bound", wide, false, rng);

    // the admission on graphs with a repeated column, adjacent and apart, and the bound
    const auto model = std::make_shared<const SectorModel>(random_model(rng, 40, 220, 0.1));
    SectorDecoder<float> d(model, int16_options(cap));
    expect(Access::bound(d) == 1920, "C_max at the presets' numerics is 1920");
    SectorGraph g = model->local_graph(0);
    expect(Access::admitted(d, g), "the model's own graph is admitted");
    int r = 0;
    while (g.csr_ptr[static_cast<std::size_t>(r) + 1] - g.csr_ptr[static_cast<std::size_t>(r)] < 3) ++r;
    const auto e0 = static_cast<std::size_t>(g.csr_ptr[static_cast<std::size_t>(r)]);
    SectorGraph adjacent = g, apart = g;
    adjacent.csr_ind[e0 + 1] = adjacent.csr_ind[e0];
    apart.csr_ind[e0 + 2] = apart.csr_ind[e0];
    expect(!Access::admitted(d, adjacent), "a repeated column, edges adjacent, is refused");
    expect(!Access::admitted(d, apart), "a repeated column, edges apart, is refused");
}
}  // namespace

int main() {
    using namespace ldpc;
    using Backend = runtime::CpuSimdBackend;
    const auto scalar = sector_simd::select_sector_kernels_i16(Backend::Scalar);
    expect(!sector_simd::select_sector_pair_visit_i16(scalar), "scalar retains the widened iteration");
    int tested = 0;
    for (const auto isa : {Backend::Avx2, Backend::Avx512}) {
        const int width = isa == Backend::Avx2 ? 8 : 16;
        try {
            (void)sector_simd::select_sector_kernels_f32(isa, width);
        } catch (const std::exception&) {
            continue;
        }
        const auto table = sector_simd::select_sector_kernels_i16(isa);
        const auto pairs = sector_simd::select_sector_pair_visit_i16(table);
        expect(table.isa == isa && table.width == width && pairs, "runnable vector table offers the pair iteration");
        if (!pairs) continue;
        // The AVX2 width-1 table binds its row-lane word iteration (sector_row_lanes.inc, iteration_words)
        // under the same admission: neither its widened visit nor the 8-lane table's pair body.
        const auto single = sector_simd::select_sector_single_kernels_i16(isa);
        const auto words = sector_simd::select_sector_pair_visit_i16(single);
        expect(isa == Backend::Avx2
                    ? single.width == 1 && words && words != single.local_visit_h_minsum && words != pairs
                    : !words,
                "the width-1 int16 table has the expected pair body");
        check_kernel(table, pairs);
        check_admission_and_decoder(isa);
        std::cout << "int16 pair iteration width " << width << '\n';
        ++tested;
    }
    if (tested == 0 && failures == 0) {
        std::cout << "sector pair iteration probe: SKIP (no runnable AVX2 or AVX-512 object)\n";
        return 77;
    }
    return finish();
}
