// sector_round_minimum_history_probe.cpp
//
// The sector round-minimum history (SectorOptions::llr_history = RoundMinimum):
//   1. the kernel fold: on small random tiles carrying signed zeros, every
//      local body (horizontal and vertical min-sum; the selected width and
//      the width-1 table) leaves in `history` the fold of its posteriors after iterations
//      1..S (the posterior after k iterations is a k-iteration visit from the same
//      start): the first copied, then `posterior < held ? posterior : held`,
//      bit for bit, so a signed-zero tie keeps the held zero; the visit with
//      a plane runs the posterior and messages of the visit without one;
//      signed-zero ties are reached;
//   2. the decoder: history on and off run the same posteriors and messages;
//      a visit's plane is the fold over that visit's iterations alone (a second
//      install resets the first) and history_rounds is its executed iterations;
//      repair reads the plane; the tiled batch on 1 and 4 workers, single
//      shots and the path team publish the same bytes; history changes some
//      decodes;
//   3. the integer formats: every int16 and int8 table (the scalar body, the
//      lane tables and the width-1 row lanes on their int32 staging) folds
//      its codes by the same rule, and the decoder's integer paths hold the
//      checks of 2 with repair reading the dequantised plane; width-1 row
//      degrees 1..33 cover full chunks and every partial store against scalar;
//   4. refusals by name.
#include "support/check.hpp"
#include "support/sector_model_input.hpp"

#include "ldpc/decoders/sector/sector_decoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ldpc::sector_detail {
// The decoder's one test-access friend, defined here for this probe: workspace 0 of the tiled route, one visit
// at a chosen iteration limit, and the repair input.
struct HardReweightAccess {
    template <typename T> using Decoder = SectorDecoder<T>;
    template <typename T> static typename Decoder<T>::Workspace& workspace(Decoder<T>& d) { return d.workspace(0); }
    template <typename T> static typename Decoder<T>::Workspace& single(Decoder<T>& d) {
        d.prepare_single_workspaces(1);
        return d.single_workspace(0);
    }
    template <typename T>
    static void load(Decoder<T>& d, typename Decoder<T>::Workspace& ws, const std::uint8_t* const* rows, int lanes) {
        d.load_tile(ws, rows, lanes);
    }
    template <typename T> static void bind(Decoder<T>& d, typename Decoder<T>::Workspace& ws, int path) {
        d.bind_path(ws, path);
    }
    // Visit `index` of `path`'s plan, cold, for `iterations` iterations (0: the plan's), with `source` in place of the
    // publication a consuming visit reads; returns the visited sector.
    template <typename T>
    static int visit(Decoder<T>& d, typename Decoder<T>::Workspace& ws, int path, int index, const T* source,
                     std::uint32_t lanes, int iterations = 0, bool warm = false) {
        const auto& v = d.pass_plan_->visits(path)[static_cast<std::size_t>(index)];
        d.run_sector_visit(ws, path, v.sector, v.marginal ? nullptr : source, warm && !v.initial,
                           v.marginal, iterations ? iterations : v.iterations, lanes);
        return v.sector;
    }
    static bool row_linked(const Decoder<float>& d, int sector) {
        return !d.row_links_.empty() && !d.row_links_[static_cast<std::size_t>(sector)].empty();
    }
    // Whether eight links from the last edge, and eight updates stored there, stay inside their arrays.
    static bool row_links_padded(Decoder<float>& d, int sector) {
        const auto& links = d.row_links_[static_cast<std::size_t>(sector)];
        const auto& g = d.model_->local_graph(sector);
        return links.size() >= static_cast<std::size_t>(g.edge_count) + 7U &&
               single(d).posterior32.size() >= static_cast<std::size_t>(g.columns + g.edge_count) + 7U &&
               std::all_of(links.end() - 7, links.end(), [](std::uint16_t link) { return link == 0; });
    }
    // Whether a node iteration stores whole int16 updates (NodeLaneLayout::reads).
    static bool linked(const Decoder<float>& d, int layout) {
        if (layout < 0) return false;
        const auto& tiles = d.node_layouts_[static_cast<std::size_t>(layout)];
        return !tiles.reads.kinds.empty();
    }
    template <typename T> static int planned_iterations(const Decoder<T>& d, int path, int index) {
        return d.pass_plan_->visits(path)[static_cast<std::size_t>(index)].iterations;
    }
    template <typename T> static const T* prior(const Decoder<T>& d, int s) { return d.alpha0_[s].data(); }
    template <typename T>
    static T repair_input(const Decoder<T>& d, typename Decoder<T>::Workspace& ws, int s, int c, int lane) {
        return d.repair_input(ws, s, c, lane);
    }
};
}  // namespace ldpc::sector_detail

using ldpc_test::expect, ldpc_test::finish, ldpc_test::expect_refusal;
using ldpc_test::batch, ldpc_test::random_model, ldpc_test::same_bits, ldpc_test::samples;

namespace {

static_assert([] {
    constexpr int budget = std::numeric_limits<int>::max();
    int number = budget - 1;
    return ldpc::sector_simd::next_iteration(number, budget) && number == budget &&
           !ldpc::sector_simd::next_iteration(number, budget) && number == budget;
}());

using namespace ldpc;
using Access = sector_detail::HardReweightAccess;

// The header's rule, applied in the oracle: the first round copies, a later one keeps posterior < held ? p : held.
template <typename T, typename P> void oracle_fold(std::vector<T>& held, const P& posterior, bool first, int& ties) {
    for (std::size_t i = 0; i < held.size(); ++i) {
        if (!first && posterior[i] == held[i] && std::signbit(posterior[i]) != std::signbit(held[i])) ++ties;
        held[i] = first ? posterior[i] : (posterior[i] < held[i] ? posterior[i] : held[i]);
    }
}

// ---- 1: the kernel fold -----------------------------------------------------

template <typename T>
struct Tile {
    sector_simd::Geometry geo;
    std::vector<int> csr_ptr, csr_ind, csc_ptr, csc_row, csc_edge;
    std::vector<std::uint16_t> syndrome;
    std::vector<T> posterior, messages, history, scratch;
};

template <typename T>
Tile<T> random_tile(std::mt19937_64& rng, int W, int fixed_degree = 0) {
    Tile<T> t;
    const int rows = 2 + static_cast<int>(rng() % 3);
    const int columns = fixed_degree ? fixed_degree + 3 : 3 + static_cast<int>(rng() % 4);
    std::vector<std::vector<int>> row_cols(static_cast<std::size_t>(rows));
    for (auto& r : row_cols) {
        const int degree = fixed_degree ? fixed_degree : 2 + static_cast<int>(rng() % 2);
        while (static_cast<int>(r.size()) < degree) {
            const int c = static_cast<int>(rng() % static_cast<std::uint64_t>(columns));
            if (std::find(r.begin(), r.end(), c) == r.end()) r.push_back(c);
        }
        std::sort(r.begin(), r.end());
    }
    t.csr_ptr = {0};
    for (const auto& r : row_cols) {
        t.csr_ind.insert(t.csr_ind.end(), r.begin(), r.end());
        t.csr_ptr.push_back(static_cast<int>(t.csr_ind.size()));
    }
    const int edges = static_cast<int>(t.csr_ind.size());
    std::vector<int> degree(static_cast<std::size_t>(columns), 0);
    for (int c : t.csr_ind) ++degree[static_cast<std::size_t>(c)];
    t.csc_ptr.assign(static_cast<std::size_t>(columns) + 1, 0);
    for (int c = 0; c < columns; ++c) t.csc_ptr[static_cast<std::size_t>(c) + 1] = t.csc_ptr[static_cast<std::size_t>(c)] + degree[static_cast<std::size_t>(c)];
    t.csc_row.assign(static_cast<std::size_t>(edges), 0);
    t.csc_edge.assign(static_cast<std::size_t>(edges), 0);
    std::vector<int> fill(t.csc_ptr.begin(), t.csc_ptr.end() - 1);
    for (int r = 0; r < rows; ++r)
        for (int e = t.csr_ptr[static_cast<std::size_t>(r)]; e < t.csr_ptr[static_cast<std::size_t>(r) + 1]; ++e) {
            const int at = fill[static_cast<std::size_t>(t.csr_ind[static_cast<std::size_t>(e)])]++;
            t.csc_row[static_cast<std::size_t>(at)] = r;
            t.csc_edge[static_cast<std::size_t>(at)] = e;
        }
    const int max_degree = *std::max_element(degree.begin(), degree.end());
    t.geo.rows = rows;
    t.geo.columns = columns;
    t.geo.edges = edges;
    t.geo.max_col_degree = max_degree;
    t.geo.csr_ptr = t.csr_ptr.data();
    t.geo.csr_ind = t.csr_ind.data();
    t.geo.csc_ptr = t.csc_ptr.data();
    t.geo.csc_row = t.csc_row.data();
    t.geo.csc_edge = t.csc_edge.data();
    const auto Wz = static_cast<std::size_t>(W);
    const std::vector<T> pick = {T(+0.0), T(-0.0), T(0.5), T(-0.5), T(1), T(-1), T(+0.0), T(-0.0)};
    const auto draw = [&] { return pick[static_cast<std::size_t>(rng() % pick.size())]; };
    t.posterior.resize(static_cast<std::size_t>(columns) * Wz);
    for (auto& value : t.posterior) value = draw();
    t.messages.resize(static_cast<std::size_t>(edges) * Wz);
    for (auto& value : t.messages) value = draw();
    t.syndrome.resize(static_cast<std::size_t>(rows));
    for (auto& mask : t.syndrome) mask = static_cast<std::uint16_t>(rng() & ((1U << W) - 1U));
    t.history.assign(static_cast<std::size_t>(columns) * Wz, std::numeric_limits<T>::quiet_NaN());
    t.scratch.assign(static_cast<std::size_t>(rows + edges) * Wz, T(0));
    return t;
}

template <typename T>
std::vector<int> natural_order(const Tile<T>& t) {
    std::vector<int> order(static_cast<std::size_t>(std::max(t.geo.rows, t.geo.columns)));
    std::iota(order.begin(), order.end(), 0);
    return order;
}

template <typename T>
sector_simd::LocalVisitArgs<T> visit_args(Tile<T>& t, const std::vector<int>& order, int iterations, int interval,
                                          bool with_history) {
    sector_simd::LocalVisitArgs<T> a;
    a.geo = t.geo;
    a.tile.posterior = t.posterior.data();
    a.tile.messages = t.messages.data();
    a.tile.syndrome = t.syndrome.data();
    a.scratch = t.scratch.data();
    a.order = order.data();
    a.iterations = iterations;
    a.check_interval = interval;
    a.active_mask = 0xFFFFU;
    a.history = with_history ? t.history.data() : nullptr;
    return a;
}

template <typename T>
void run_kernel(void (*kernel)(sector_simd::LocalVisitArgs<T>&) noexcept, Tile<T>& t, int iterations, int interval,
                bool with_history) {
    const auto order = natural_order(t);
    auto a = visit_args(t, order, iterations, interval, with_history);
    a.tf.normalization = T(0.875);
    a.tf.default_transform = false;
    kernel(a);
}

template <typename T>
void check_kernel_table(const sector_simd::Kernels<T>& k, std::mt19937_64& rng, int& ties, const std::string& tag) {
    using Kernel = void (*)(sector_simd::LocalVisitArgs<T>&) noexcept;
    const Kernel bodies[2] = {k.local_visit_h_minsum, k.local_visit_v_minsum};
    for (int body = 0; body < 2; ++body) {
        for (int trial = 0; trial < 60; ++trial) {
            Tile<T> start = random_tile<T>(rng, k.width);
            const int iterations = 2 + static_cast<int>(rng() % 3);
            const int interval = trial % 3 == 0 ? 1 : 0;
            // The posterior after k iterations: a k-iteration visit from the same start.
            std::vector<T> held;
            int body_ties = 0;
            std::vector<T> last_posterior, last_messages;
            for (int s = 1; s <= iterations; ++s) {
                Tile<T> t = start;
                run_kernel(bodies[body], t, s, interval, false);
                if (s == 1) held.assign(t.posterior.size(), T(0));
                oracle_fold(held, t.posterior, s == 1, body_ties);
                last_posterior = t.posterior;
                last_messages = t.messages;
            }
            Tile<T> t = start;
            run_kernel(bodies[body], t, iterations, interval, true);
            expect(same_bits(t.history, held), tag + " body " + std::to_string(body) +
                                                    ": the plane is the fold of the iterations' posteriors");
            expect(same_bits(t.posterior, last_posterior) && same_bits(t.messages, last_messages),
                    tag + " body " + std::to_string(body) + ": a plane changes no posterior or message");
            ties += body_ties;
        }
    }
}

// ---- 3a: the integer kernel fold ---------------------------------------------------------

// A random tile of codes in [-storage_cap, storage_cap], with fixed-degree rows or degree 2-3, lanes `W`.
template <typename Q>
Tile<Q> random_code_tile(std::mt19937_64& rng, int W, int storage_cap, int fixed_degree = 0) {
    Tile<Q> t = random_tile<Q>(rng, W, fixed_degree);
    const auto draw = [&] { return static_cast<Q>(static_cast<int>(rng() % static_cast<std::uint64_t>(2 * storage_cap + 1)) - storage_cap); };
    for (auto& v : t.posterior) v = draw();
    for (auto& v : t.messages) v = draw();
    t.history.assign(t.posterior.size(), Q(0));
    return t;
}

template <typename Q>
void run_code_kernel(void (*kernel)(sector_simd::LocalVisitArgs<Q>&) noexcept, Tile<Q>& t, int iterations, int interval,
                     bool with_history, bool staged, int storage_cap) {
    const auto order = natural_order(t);
    auto a = visit_args(t, order, iterations, interval, with_history);
    int max_row_degree = 0;
    for (int r = 0; r < t.geo.rows; ++r)
        max_row_degree = std::max(max_row_degree, t.geo.csr_ptr[r + 1] - t.geo.csr_ptr[r]);
    std::vector<std::int32_t> p32(static_cast<std::size_t>(t.geo.columns));
    std::vector<std::int32_t> stash(static_cast<std::size_t>((max_row_degree + 15) / 16) * 16U);
    std::vector<std::uint8_t> bytes(t.syndrome.size());
    for (std::size_t r = 0; r < bytes.size(); ++r) bytes[r] = static_cast<std::uint8_t>(t.syndrome[r] & 1U);
    if (staged) {
        a.tile.posterior32 = p32.data();
        a.tile.row_stash = stash.data();
        a.tile.syndrome_bytes = bytes.data();
    }
    a.tf.cap = static_cast<Q>(storage_cap / 2);
    a.tf.storage_cap = static_cast<Q>(storage_cap);
    a.tf.default_transform = true;
    kernel(a);
}

template <typename Q>
void check_code_table(const sector_simd::Kernels<Q>& k, bool staged, std::mt19937_64& rng, const std::string& tag) {
    using Kernel = void (*)(sector_simd::LocalVisitArgs<Q>&) noexcept;
    const int storage_cap = std::is_same_v<Q, std::int8_t> ? 127 : 2000;
    const Kernel bodies[2] = {k.local_visit_h_minsum, k.local_visit_v_minsum};
    for (int body = 0; body < (staged ? 1 : 2); ++body) {  // the row lanes are the horizontal visit
        for (int trial = 0; trial < 60; ++trial) {
            Tile<Q> start = random_code_tile<Q>(rng, k.width, storage_cap);
            const int iterations = 2 + static_cast<int>(rng() % 3);
            const int interval = trial % 3 == 0 ? 1 : 0;
            std::vector<Q> held, last_posterior, last_messages;
            int unused = 0;
            for (int s = 1; s <= iterations; ++s) {
                Tile<Q> t = start;
                run_code_kernel(bodies[body], t, s, interval, false, staged, storage_cap);
                if (s == 1) held.assign(t.posterior.size(), Q(0));
                oracle_fold(held, t.posterior, s == 1, unused);
                last_posterior = t.posterior;
                last_messages = t.messages;
            }
            Tile<Q> t = start;
            run_code_kernel(bodies[body], t, iterations, interval, true, staged, storage_cap);
            expect(t.history == held, tag + " body " + std::to_string(body) + ": the code plane is the fold of the iterations' codes");
            expect(t.posterior == last_posterior && t.messages == last_messages,
                    tag + " body " + std::to_string(body) + ": a code plane changes no posterior or message");
        }
    }
}

template <typename Q>
void check_code_row_tails(const sector_simd::Kernels<Q>& scalar, const sector_simd::Kernels<Q>& staged,
                          std::mt19937_64& rng, const std::string& tag) {
    const int cap = std::numeric_limits<Q>::max();
    std::cout << tag << " row degrees 1..33: " << staged.name << '\n';
    for (int degree = 1; degree <= 33; ++degree) {
        for (int trial = 0; trial < 4; ++trial) {
            Tile<Q> start = random_code_tile<Q>(rng, 1, cap, degree);
            // Inject zero and a storage-rail value; compare every resulting code with scalar.
            start.posterior[static_cast<std::size_t>(start.csr_ind[0])] = Q(0);
            start.messages[0] = Q(0);
            start.posterior.back() = static_cast<Q>(trial & 1 ? cap : -cap);
            const int iterations = trial & 1 ? 4 : 1;
            Tile<Q> expected = start, actual = start;
            run_code_kernel(scalar.local_visit_h_minsum, expected, iterations, 0, true, false, cap);
            run_code_kernel(staged.local_visit_h_minsum, actual, iterations, 0, true, true, cap);
            expect(same_bits(expected.posterior, actual.posterior), tag + ": row-tail posterior matches scalar");
            expect(same_bits(expected.messages, actual.messages), tag + ": row-tail messages match scalar");
            expect(same_bits(expected.history, actual.history), tag + ": row-tail history matches scalar");
        }
    }
}

void check_code_kernels() {
    std::mt19937_64 rng(10111);
    const auto isa = sector_simd::select_sector_single_kernels_f32(runtime::CpuSimdBackend::Avx512).isa;
    check_code_table(sector_simd::select_sector_kernels_i16(runtime::CpuSimdBackend::Scalar), false, rng, "i16 scalar");
    check_code_table(sector_simd::select_sector_kernels_i8(runtime::CpuSimdBackend::Scalar), false, rng, "i8 scalar");
    check_code_table(sector_simd::select_sector_kernels_i16(isa), false, rng, "i16 lanes");
    check_code_table(sector_simd::select_sector_kernels_i8(isa), false, rng, "i8 lanes");
    check_code_table(sector_simd::select_sector_single_kernels_i16(isa), true, rng, "i16 width 1 staged");
    check_code_table(sector_simd::select_sector_single_kernels_i8(isa), true, rng, "i8 width 1 staged");
    check_code_row_tails(sector_simd::select_sector_kernels_i16(runtime::CpuSimdBackend::Scalar),
                         sector_simd::select_sector_single_kernels_i16(isa), rng, "i16");
    check_code_row_tails(sector_simd::select_sector_kernels_i8(runtime::CpuSimdBackend::Scalar),
                         sector_simd::select_sector_single_kernels_i8(isa), rng, "i8");
}

void check_kernels(int& ties) {
    std::mt19937_64 rng(10101);
    const auto cap = runtime::CpuSimdBackend::Avx512;
    check_kernel_table(sector_simd::select_sector_kernels_f32(cap, 0), rng, ties, "f32 tiled");
    check_kernel_table(sector_simd::select_sector_single_kernels_f32(cap), rng, ties, "f32 width 1");
    check_kernel_table(sector_simd::select_sector_kernels_f64(cap, 0), rng, ties, "f64 tiled");
}

// ---- 2: the decoder ---------------------------------------------------------

template <typename T>
SectorOptions<T> history_options(int paths, bool on) {
    SectorOptions<T> o;
    o.passes = 4;
    o.iterations_per_pass = {2, 3, 4, 3};
    o.paths = paths;
    o.warm = false;
    o.stop_at_first_valid_path = false;
    o.local_check_interval = 0;
    o.min_sum_normalization = static_cast<T>(0.875);
    o.llr_history = on ? LlrHistoryMode::RoundMinimum : LlrHistoryMode::Final;
    return o;
}

template <typename T>
void check_decoder(bool vertical, int& reset_checked, int& changed) {
    std::mt19937_64 rng(vertical ? 10202 : 10201);
    for (int trial = 0; trial < 6; ++trial) {
        const auto in = random_model(rng, 14 + 2 * trial, 36 + 5 * trial);
        const auto model = std::make_shared<const SectorModel>(in);
        auto o_on = history_options<T>(2, true), o_off = history_options<T>(2, false);
        if (vertical) o_on.axis = o_off.axis = SectorAxis::Vertical;
        SectorDecoder<T> on(model, o_on), off(model, o_off);
        auto& a = Access::workspace(on);
        auto& b = Access::workspace(off);
        const int W = a.width;
        const auto syn = samples(in, rng, W, 2.0);
        std::vector<const std::uint8_t*> rows;
        for (const auto& s : syn) rows.push_back(s.data());
        std::vector<T> source(static_cast<std::size_t>(model->parent_count()) * static_cast<std::size_t>(W));
        std::uniform_real_distribution<double> value(-4.0, 4.0);
        for (auto& v : source) v = static_cast<T>(value(rng));
        const std::uint32_t all = W >= 32 ? ~0U : (1U << W) - 1U;
        for (int path = 0; path < 2; ++path) {
            Access::load(on, a, rows.data(), W);
            Access::load(off, b, rows.data(), W);
            Access::bind(on, a, path);
            Access::bind(off, b, path);
            for (int index = 0; index < 4; ++index) {
                const auto before0 = a.sector[0], before1 = a.sector[1];
                const int s = Access::visit(on, a, path, index, source.data(), all);
                Access::visit(off, b, path, index, source.data(), all);
                expect(same_bits(a.sector[s].posterior, b.sector[s].posterior) &&
                            same_bits(a.sector[s].messages, b.sector[s].messages),
                        "history on and off run the same posteriors and messages");
                // The plane is the fold over this visit's iterations: a k-iteration visit from the same start.
                const int iterations = Access::planned_iterations(on, path, index);
                std::vector<T> held;
                int ties = 0;
                for (int k = 1; k <= iterations; ++k) {
                    a.sector[0] = before0;
                    a.sector[1] = before1;
                    Access::visit(on, a, path, index, source.data(), all, k);
                    if (k == 1) held.assign(a.sector[s].posterior.size(), T(0));
                    oracle_fold(held, a.sector[s].posterior, k == 1, ties);
                }
                // The full visit again: its plane and the rounds; an earlier install's values never leak in.
                a.sector[0] = before0;
                a.sector[1] = before1;
                Access::visit(on, a, path, index, source.data(), all);
                expect(same_bits(a.sector[s].history, held) && a.sector[s].history_rounds == iterations,
                        std::string("visit ") + std::to_string(index) + ": the plane folds this visit's iterations only");
                reset_checked += index >= 2;  // the sector's second install in the path
                bool reads = true;
                for (int c = 0; c < model->local_graph(s).columns; ++c)
                    for (int l = 0; l < W; ++l) {
                        const T input = Access::repair_input(on, a, s, c, l);
                        reads &= std::memcmp(&input, &a.sector[s].history[static_cast<std::size_t>(c) * static_cast<std::size_t>(W) +
                                                                          static_cast<std::size_t>(l)], sizeof(T)) == 0;
                    }
                expect(reads, "repair reads the plane");
            }
        }
        // Decodes: every route the same bytes; history changes some decodes.
        const auto shots = samples(in, rng, 60, 2.0);
        auto o_rep = o_on;
        o_rep.repair = SectorRepair::SectorLsd;
        SectorDecoder<T> d(model, o_rep);
        const auto x = batch(d, shots, 1);
        expect(batch(d, shots, 4) == x, "the tiled batch on 4 workers publishes the 1-worker bytes");
        const std::size_t N = static_cast<std::size_t>(model->input_parent_count());
        bool single = true, team = true;
        for (std::size_t i = 0; i < shots.size(); ++i) {
            const std::vector<std::uint8_t> expect(x.begin() + static_cast<std::ptrdiff_t>(i * N),
                                                   x.begin() + static_cast<std::ptrdiff_t>((i + 1) * N));
            single &= d.decode(detail::SyndromeView(shots[i].data(), shots[i].size()), 1) == expect;
            team &= d.decode(detail::SyndromeView(shots[i].data(), shots[i].size()), 4) == expect;
        }
        expect(single && team, "single shots and the path team publish the batch bytes");
        auto o_plain = o_rep;
        o_plain.llr_history = LlrHistoryMode::Final;
        SectorDecoder<T> plain(model, o_plain);
        changed += batch(plain, shots, 1) != x;
    }
}

// ---- 3b: the decoder's integer paths ------------------------------------------------------

// The checks of check_decoder on int16 or int8 local state: history on and off run the same codes, the code
// plane is the fold over the visit's own iterations, repair reads its dequantised value, and every route publishes
// the same bytes (the tiled lane tables and the width-1 row lanes of single shots among them).
template <typename T, typename Q>
void check_decoder_codes(SerialEnsembleMessagePrecision precision, int& changed, bool mixed = false) {
    std::mt19937_64 rng(precision == SerialEnsembleMessagePrecision::Int16 ? 10216 : 10208);
    const auto state = [](auto& sector) -> auto& {
        if constexpr (std::is_same_v<Q, std::int16_t>) return sector.i16; else return sector.i8;
    };
    int different = 0, residuals = 0;
    for (int trial = 0; trial < 6; ++trial) {
        const auto in = random_model(rng, 14 + 2 * trial, 36 + 5 * trial);
        const auto model = std::make_shared<const SectorModel>(in);
        auto o_on = history_options<T>(2, true), o_off = history_options<T>(2, false);
        o_on.message_precision = o_off.message_precision = precision;
        o_on.repair_prior_residual = o_off.repair_prior_residual = std::is_same_v<Q, std::int16_t> && trial % 2 != 0;
        o_on.force_lane_width = o_off.force_lane_width = trial % 3 == 0 ? 1 : 0;
        if (mixed) {
            o_on.paths = o_off.paths = 8;
            o_on.passes = o_off.passes = 3;
            o_on.iterations_per_pass = o_off.iterations_per_pass = {1, 2, 4};
            o_on.warm = o_off.warm = true;
            o_on.layered = o_off.layered = true;
            for (int path = 0; path < 8; ++path) {
                const SectorPathExchange exchange{path % 2 ? SectorPriorPolicy::HardReweight : SectorPriorPolicy::Feedback,
                                                  SectorInterfaceRule::Exact, true, 0.75};
                o_on.path_exchanges.push_back(exchange);
                o_off.path_exchanges.push_back(exchange);
            }
        } else if (trial >= 4) {
            o_on.axis = o_off.axis = SectorAxis::Vertical;
        }
        SectorDecoder<T> on(model, o_on), off(model, o_off);
        auto& a = Access::workspace(on);
        auto& b = Access::workspace(off);
        const int W = a.width;
        const auto syn = samples(in, rng, W, 2.0);
        std::vector<const std::uint8_t*> rows;
        for (const auto& x : syn) rows.push_back(x.data());
        std::vector<T> source(static_cast<std::size_t>(model->parent_count()) * static_cast<std::size_t>(W));
        std::uniform_real_distribution<double> value(-4.0, 4.0);
        for (auto& v : source) v = static_cast<T>(value(rng));
        const std::uint32_t all = W >= 32 ? ~0U : (1U << W) - 1U;
        for (int path = 0; path < o_on.paths; ++path) {
            Access::load(on, a, rows.data(), W);
            Access::load(off, b, rows.data(), W);
            Access::bind(on, a, path);
            Access::bind(off, b, path);
            for (int index = 0; index < o_on.passes; ++index) {
                const int s = Access::visit(on, a, path, index, source.data(), all, 0, o_on.warm);
                Access::visit(off, b, path, index, source.data(), all, 0, o_on.warm);
                // A hard consuming visit may read an auxiliary repair that history changes.
                if (!mixed || index < 2) expect(state(a.sector[s]).posterior == state(b.sector[s]).posterior &&
                            state(a.sector[s]).messages == state(b.sector[s]).messages,
                        "integer history on and off run the same codes");
                // The posterior after k iterations: a fresh decoder runs the path's earlier visits, then this one for
                // k iterations (an integer visit's deferred publication lives in the workspace, so no sector copy
                // restores it).
                const int iterations = Access::planned_iterations(on, path, index);
                std::vector<T> held;
                int unused = 0;
                for (int k = 1; k <= iterations; ++k) {
                    SectorDecoder<T> replay(model, o_on);
                    auto& r = Access::workspace(replay);
                    Access::load(replay, r, rows.data(), W);
                    Access::bind(replay, r, path);
                    for (int earlier = 0; earlier < index; ++earlier) Access::visit(replay, r, path, earlier, source.data(), all, 0, o_on.warm);
                    Access::visit(replay, r, path, index, source.data(), all, k, o_on.warm);
                    const auto& sector = r.sector[s];
                    const auto& codes = state(sector);
                    const auto& q = codes.quantization;
                    std::vector<T> physical(codes.posterior.size());
                    for (std::size_t i = 0; i < physical.size(); ++i) {
                        double residual = 0;
                        if (o_on.repair_prior_residual) {
                            const double prior = sector.prior_marginal
                                ? static_cast<double>(Access::prior(replay, s)[i / static_cast<std::size_t>(W)])
                                : static_cast<double>(sector.new_prior[i]);
                            residual = prior - q.template dequantize<double>(q.quantize(prior));
                            residuals += residual != 0;
                        }
                        physical[i] = static_cast<T>(q.template dequantize<double>(codes.posterior[i]) + residual);
                    }
                    if (k == 1) held.assign(physical.size(), T(0));
                    oracle_fold(held, physical, k == 1, unused);
                }
                const auto& code = state(a.sector[s]);
                expect(a.sector[s].history_rounds == iterations, "the integer plane counts this visit's iterations only");
                different += code.history != code.posterior;
                bool reads = true;
                for (int c = 0; c < model->local_graph(s).columns; ++c)
                    for (int l = 0; l < W; ++l) {
                        const auto i = static_cast<std::size_t>(c) * static_cast<std::size_t>(W) + static_cast<std::size_t>(l);
                        reads &= Access::repair_input(on, a, s, c, l) == held[i];
                    }
                expect(reads, "repair reads the floating oracle minimum, including this prior generation's residual");
            }
        }
        const auto shots = samples(in, rng, 60, 2.0);
        auto o_rep = o_on;
        o_rep.repair = SectorRepair::SectorLsd;
        SectorDecoder<T> d(model, o_rep);
        const auto x = batch(d, shots, 1);
        expect(batch(d, shots, 4) == x, "integer history: the tiled batch on 4 workers publishes the 1-worker bytes");
        const std::size_t N = static_cast<std::size_t>(model->input_parent_count());
        bool single = true, team = true;
        for (std::size_t i = 0; i < shots.size(); ++i) {
            const std::vector<std::uint8_t> expect(x.begin() + static_cast<std::ptrdiff_t>(i * N),
                                                   x.begin() + static_cast<std::ptrdiff_t>((i + 1) * N));
            single &= d.decode(detail::SyndromeView(shots[i].data(), shots[i].size()), 1) == expect;
            team &= d.decode(detail::SyndromeView(shots[i].data(), shots[i].size()), 4) == expect;
        }
        expect(single && team, "integer history: single shots (row lanes) and the path team publish the batch bytes");
        auto o_plain = o_rep;
        o_plain.llr_history = LlrHistoryMode::Final;
        SectorDecoder<T> plain(model, o_plain);
        changed += batch(plain, shots, 1) != x;
    }
    expect(different > 0, "integer history differs from the final row");
    if constexpr (std::is_same_v<Q, std::int16_t>)
        expect(residuals > 0, "the floating oracle restores nonzero prior residuals");
}

// ---- 4: refusals ------------------------------------------------------------

// The set bits of each column are its support on both sectors. The rows
// overlap, so the node policy declines. The row sizes span one to four blocks,
// and the smallest sectors have fewer columns than a vector has links.
void check_linked_rows() {
    std::mt19937_64 rng(10265);
    for (const int columns : {3, 6, 29, 53, 79, 111}) {
        SectorModelInput in;
        int rows = 1;
        while ((1 << rows) <= columns) ++rows;
        in.detector_count = 2 * rows;
        in.parent_det_ptr = {0};
        in.parent_obs_ptr = {0};
        for (int r = 0; r < 2 * rows; ++r) in.detector_sector.push_back(static_cast<std::uint8_t>(r & 1));
        for (int c = 1; c <= columns; ++c) {
            for (int r = 0; r < rows; ++r) {
                if (!(c & (1 << r))) continue;
                in.parent_det_ind.push_back(2 * r);
                in.parent_det_ind.push_back(2 * r + 1);
            }
            in.parent_det_ptr.push_back(static_cast<int>(in.parent_det_ind.size()));
            in.parent_obs_ptr.push_back(0);
            in.probabilities.push_back(0.01 + 0.001 * (c % 11));
        }
        const auto model = std::make_shared<const SectorModel>(in);
        auto options = history_options<float>(1, true);
        options.message_precision = SerialEnsembleMessagePrecision::Int16;
        options.message_frac_bits = 6;
        options.llr_cap = 30.0f;
        options.min_sum_offset = columns == 53 ? 0.25f : 0.0f;
        SectorDecoder<float> decoder(model, options);
        options.backend_cap = runtime::CpuSimdBackend::Scalar;
        SectorDecoder<float> oracle(model, options);
        const auto shots = samples(in, rng, 1, 2.0);
        const auto* row = shots[0].data();
        const auto visit = [&](auto& d) {
            auto& ws = Access::single(d);
            Access::load(d, ws, &row, 1);
            Access::bind(d, ws, 0);
            return Access::visit(d, ws, 0, 0, static_cast<const float*>(nullptr), 1U, 4);
        };
        const int sector = visit(decoder);
        visit(oracle);
        const auto& actual = Access::single(decoder).sector[sector].i16;
        const auto& expected = Access::single(oracle).sector[sector].i16;
        const bool enabled = (actual.kernels.isa == runtime::CpuSimdBackend::Avx512 &&
                              ensemble_simd::horizontal_node_lane_i16_avx512_usable()) ||
                             (actual.kernels.isa == runtime::CpuSimdBackend::Avx2 &&
                              ensemble_simd::horizontal_node_lane_i16_avx2_usable());
        expect(actual.message_layout < 0 && Access::row_linked(decoder, sector) == enabled,
                "the x86 integer row iteration stages its CSR updates");
        expect(!enabled || Access::row_links_padded(decoder, sector), "a vector of links ends inside its array");
        expect(actual.posterior == expected.posterior && actual.history == expected.history &&
                    actual.messages == expected.messages,
                "the linked CSR rows have the scalar posterior, history and messages");
    }
}

// A ring's two colour waves fill the int16 node table. Its repair input equals
// the floating minimum of independently replayed iteration posteriors.
void check_node_history(int& node_visits) {
    SectorModelInput in;
    constexpr int rows = 64;
    in.detector_count = 2 * (rows + 3);
    in.parent_det_ptr = {0};
    in.parent_obs_ptr = {0};
    for (int r = 0; r < in.detector_count; ++r) in.detector_sector.push_back(static_cast<std::uint8_t>(r & 1));
    for (int c = 0; c < rows; ++c) {
        for (int sector = 0; sector < 2; ++sector) {
            in.parent_det_ind.push_back(2 * c + sector);
            in.parent_det_ind.push_back(2 * ((c + 1) % rows) + sector);
        }
        in.parent_det_ptr.push_back(static_cast<int>(in.parent_det_ind.size()));
        in.parent_obs_ptr.push_back(0);
        in.probabilities.push_back(0.01 + 0.001 * (c % 11));
    }
    // Singleton columns give ragged slots and a final partial register, and behind the ring two empty rows and one of a
    // single entry.
    for (int c = 0; c < rows + 3; c += 3) {
        for (int sector = 0; sector < 2; ++sector) in.parent_det_ind.push_back(2 * c + sector);
        in.parent_det_ptr.push_back(static_cast<int>(in.parent_det_ind.size()));
        in.parent_obs_ptr.push_back(0);
        in.probabilities.push_back(0.02);
    }
    const auto model = std::make_shared<const SectorModel>(in);
    auto options = history_options<float>(1, true);
    options.message_precision = SerialEnsembleMessagePrecision::Int16;
    options.layered = true;
    std::mt19937_64 rng(10264);
    const auto shots = samples(in, rng, 1, 2.0);
    const auto* row = shots[0].data();
    SectorDecoder<float> decoder(model, options);
    auto& ws = Access::single(decoder);
    Access::load(decoder, ws, &row, 1);
    Access::bind(decoder, ws, 0);
    const int sector = Access::visit(decoder, ws, 0, 0, static_cast<const float*>(nullptr), 1U, 4);
    node_visits += ws.sector[sector].i16.message_layout >= 0;
    // The integer selectors take an admitted ISA, which the f32 selector answers under the cap; naming Avx512
    // there would run the AVX-512 table's own code on a host without it.
    const auto isa = sector_simd::select_sector_single_kernels_f32(runtime::CpuSimdBackend::Avx512).isa;
    if ((isa == runtime::CpuSimdBackend::Avx512 || isa == runtime::CpuSimdBackend::Avx2) &&
        ensemble_simd::horizontal_node_lane_i16_compiled() && ensemble_simd::horizontal_node_lane_i16_runtime_available())
        expect(node_visits > 0, "the ring executes the int16 node bridge");
    if (ws.sector[sector].i16.message_layout >= 0) {
        // An arrival cutoff without correction_limit is inert: a visit that polls a stop test keeps the node lane.
        // Under K the arrival team's tickets can cut the visit, which then keeps the row lanes.
        for (const int limit : {0, 1}) {
            auto arrival = options;
            arrival.arrival_cutoff = true;
            arrival.correction_limit = limit;
            arrival.stop_at_first_valid = true;
            SectorDecoder<float> cut(model, arrival);
            auto& w = Access::single(cut);
            Access::load(cut, w, &row, 1);
            Access::bind(cut, w, 0);
            w.visit_stop = +[](const void*) noexcept { return false; };
            Access::visit(cut, w, 0, 0, static_cast<const float*>(nullptr), 1U, 4);
            expect((w.sector[sector].i16.message_layout >= 0) == (limit == 0),
                    limit == 0 ? "an arrival cutoff without correction_limit keeps the int16 node lane"
                               : "an arrival cutoff under correction_limit keeps the row lanes");
        }
    }
    const bool forwards = isa == runtime::CpuSimdBackend::Neon ||
                          (isa == runtime::CpuSimdBackend::Avx2 &&
                           ensemble_simd::horizontal_node_lane_i16_avx2_usable()) ||
                          (isa == runtime::CpuSimdBackend::Avx512 &&
                           ensemble_simd::horizontal_node_lane_i16_avx512_usable());
    auto& actual = ws.sector[sector].i16;
    expect(Access::linked(decoder, actual.message_layout) == forwards,
           "the node iterations of a vector object read the last update of a column");
    auto scalar = options;
    scalar.backend_cap = runtime::CpuSimdBackend::Scalar;
    SectorDecoder<float> oracle(model, scalar);
    auto& base = Access::single(oracle);
    Access::load(oracle, base, &row, 1);
    Access::bind(oracle, base, 0);
    Access::visit(oracle, base, 0, 0, static_cast<const float*>(nullptr), 1U, 4);
    const auto& expected = base.sector[sector].i16;
    actual.history_codes();
    expect(actual.posterior == expected.posterior && actual.history == expected.history,
            "the ragged node iteration has the scalar posteriors and history");
    auto narrow = options;
    narrow.message_frac_bits = 8;
    narrow.llr_cap = 60.0f;
    SectorDecoder<float> clipped(model, narrow);
    auto& full = Access::single(clipped);
    Access::load(clipped, full, &row, 1);
    Access::bind(clipped, full, 0);
    Access::visit(clipped, full, 0, 0, static_cast<const float*>(nullptr), 1U, 4);
    const auto& codes = full.sector[sector].i16;
    expect(!codes.prior_headroom && !Access::linked(clipped, codes.message_layout),
            "a quantisation without headroom keeps the widened update");
    std::vector<float> held(static_cast<std::size_t>(model->local_graph(sector).columns));
    int unused = 0;
    options.llr_history = LlrHistoryMode::Final;
    for (int iterations = 1; iterations <= 4; ++iterations) {
        SectorDecoder<float> replay(model, options);
        auto& r = Access::single(replay);
        Access::load(replay, r, &row, 1);
        Access::bind(replay, r, 0);
        Access::visit(replay, r, 0, 0, static_cast<const float*>(nullptr), 1U, iterations);
        std::vector<float> physical(held.size());
        for (std::size_t c = 0; c < held.size(); ++c)
            physical[c] = Access::repair_input(replay, r, sector, static_cast<int>(c), 0);
        oracle_fold(held, physical, iterations == 1, unused);
    }
    bool same = true;
    for (std::size_t c = 0; c < held.size(); ++c)
        same &= Access::repair_input(decoder, ws, sector, static_cast<int>(c), 0) == held[c];
    expect(same, "the int16 node history equals the dequantised floating oracle plane");
}

void check_refusals() {
    std::mt19937_64 rng(10301);
    const auto in = random_model(rng, 10, 24);
    const auto model = std::make_shared<const SectorModel>(in);
    const auto make = [&](const SectorOptions<float>& o) { SectorDecoder<float> d(model, o); };
    const auto o = history_options<float>(2, true);
    make(o);
    expect(true, "history admitted");
    { auto x = o; x.repair = SectorRepair::None; expect_refusal([&] { make(x); }, "has no effect without a sector repair"); }
    { auto x = o; x.fallback = SectorFallback::FullLsd; expect_refusal([&] { make(x); }, "llr_history='round_minimum' does not combine with fallback"); }
    { auto x = o; x.message_precision = SerialEnsembleMessagePrecision::Int16; make(x); expect(true, "int16 history admitted"); }
    { auto x = o; x.path_message_precisions = {SerialEnsembleMessagePrecision::Float, SerialEnsembleMessagePrecision::Int8};
      make(x); expect(true, "a mixed-format cohort's history admitted"); }
    // node_lane_mode is a CUDA lever the CPU decoder never reads (the device's node waves fold the plane after each
    // iteration as well): accepted, and on the CPU it decodes exactly as Off.
    {
        auto x = o; x.node_lane_mode = SectorNodeLaneMode::Force;
        SectorDecoder<float> forced(model, x), off(model, o);
        const auto shots = samples(in, rng, 60, 2.0);
        expect(batch(forced, shots, 1) == batch(off, shots, 1) && batch(forced, shots, 4) == batch(off, shots, 4),
                "node_lane_mode = Force under the history decodes as Off on the CPU");
    }
}

}  // namespace

int main() {
    int ties = 0, reset_checked = 0, changed = 0, node_visits = 0;
    check_kernels(ties);
    check_code_kernels();
    check_decoder<float>(false, reset_checked, changed);
    check_decoder<float>(true, reset_checked, changed);
    check_decoder<double>(false, reset_checked, changed);
    int code_changed = 0;
    check_decoder_codes<float, std::int16_t>(SerialEnsembleMessagePrecision::Int16, code_changed);
    check_decoder_codes<float, std::int8_t>(SerialEnsembleMessagePrecision::Int8, code_changed);
    check_decoder_codes<float, std::int16_t>(SerialEnsembleMessagePrecision::Int16, code_changed, true);
    check_decoder_codes<float, std::int8_t>(SerialEnsembleMessagePrecision::Int8, code_changed, true);
    expect(code_changed > 0, "integer history changes some decodes");
    check_node_history(node_visits);
    check_linked_rows();
    check_refusals();
    expect(ties > 0, "signed-zero ties reach the fold");
    expect(reset_checked > 0 && changed > 0, "second installs are checked and history changes some decodes");
    std::cout << "signed-zero ties=" << ties
              << " second installs=" << reset_checked << " changed=" << changed << " node visits=" << node_visits << '\n';
    return finish();
}
