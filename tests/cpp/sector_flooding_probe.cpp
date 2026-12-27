// The flooding visit of a sector (SectorAxis::Flooding) against iterations written out apart from its kernels.
//
// Every kernel table that this build and CPU carry runs random tiles of lanes, with ties, exact zeros, codes at their rails,
// an empty row, a row of one edge and one that names a column twice. Whole decodes of one path follow the independent
// recurrence of sector_multipass_reference.hpp, for every store, repair, proof and history, alone and in batches, and a
// trace holds each of their iterations and the rows they hand to a repair to its own literal iteration. The scalar bodies
// give the rows of the vector ones, the rows differ from those of the horizontal axis, and what flooding cannot run is
// refused by name.
//
// The hooks of the trace (LDPC_SECTOR_TRACE_TESTING, set in CMakeLists.txt) exist in the trace probes alone.
#include "sector_trace.hpp"
#include "sector_multipass_reference.hpp"
#include "ldpc/decoders/sector/simd/sector_simd.hpp"
#include "support/check.hpp"
#include "support/sector_model_input.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using namespace ldpc_test;
using ldpc::LlrHistoryMode;
using ldpc::SectorAxis;
using ldpc::SectorDecoder;
using ldpc::SectorDirection;
using ldpc::SectorInterfaceRule;
using ldpc::SectorModel;
using ldpc::SectorOptions;
using ldpc::SectorPriorPolicy;
using ldpc::SectorProof;
using ldpc::SectorRepair;
using Backend = ldpc::runtime::CpuSimdBackend;
using Bytes = std::vector<std::uint8_t>;
using Precision = ldpc::SerialEnsembleMessagePrecision;
namespace simd = ldpc::sector_simd;

struct Graph {
    int rows = 0, columns = 0, max_col_degree = 0;
    std::vector<int> csr_ptr{0}, csr_ind, csc_ptr{0}, csc_row, csc_edge;
};

// Row 0 is empty and row 1 has one edge; with `duplicate`, row 2 names a column twice.
Graph random_graph(std::mt19937_64& rng, bool duplicate) {
    Graph g;
    g.rows = 4 + static_cast<int>(rng() % 9U);
    g.columns = 5 + static_cast<int>(rng() % 12U);
    for (int r = 0; r < g.rows; ++r) {
        std::vector<int> row(static_cast<std::size_t>(g.columns));
        std::iota(row.begin(), row.end(), 0);
        std::shuffle(row.begin(), row.end(), rng);
        row.resize(r < 2 ? static_cast<std::size_t>(r) : std::min<std::size_t>(2 + rng() % 5U, row.size()));
        if (duplicate && r == 2) row.push_back(row.front());
        g.csr_ind.insert(g.csr_ind.end(), row.begin(), row.end());
        g.csr_ptr.push_back(static_cast<int>(g.csr_ind.size()));
    }
    for (int c = 0; c < g.columns; ++c) {
        for (int r = 0; r < g.rows; ++r)
            for (int e = at(g.csr_ptr, r); e < at(g.csr_ptr, r + 1); ++e)
                if (at(g.csr_ind, e) == c) {
                    g.csc_row.push_back(r);
                    g.csc_edge.push_back(e);
                }
        g.csc_ptr.push_back(static_cast<int>(g.csc_row.size()));
        g.max_col_degree = std::max(g.max_col_degree, at(g.csc_ptr, c + 1) - at(g.csc_ptr, c));
    }
    return g;
}

// The numeric rules of one literal lane: float state with a transform, or integer codes with their quantisation.
template <typename T>
struct LiteralRules {
    T offset = T(0), normalization = T(1), clamp = T(0), cap = T(30);
    T incoming(T p, T m) const { return p - m; }
    T update(T p, T m, T old) const { return p + (m - old); }
    T finish(T magnitude, bool negative, bool) const {
        if (offset > T(0)) magnitude = std::max(magnitude - offset, T(0));
        if (normalization != T(1)) magnitude *= normalization;
        if (clamp > T(0)) magnitude = std::min(magnitude, clamp);
        magnitude = std::min(magnitude, cap);
        return negative ? -magnitude : magnitude;
    }
};
template <typename Q>
struct LiteralCodes {
    ldpc::sector_detail::Quantization<Q> q;
    Q incoming(Q p, Q m) const { return q.incoming(p, m); }
    Q update(Q p, Q m, Q old) const { return q.update_posterior(p, m, old); }
    Q finish(Q magnitude, bool negative, bool degree_one) const { return q.finish_min_sum(magnitude, negative, degree_one); }
};

// One lane: its posteriors and its messages. In an iteration every edge of a row gets the least magnitude of the row's other
// edges and the parity of their signs with the target, from the posteriors at the start of the iteration. The changes enter
// the posteriors row by row, in the order of the edges.
template <typename C>
struct Lane {
    std::vector<C> posterior, messages;
    bool operator==(const Lane&) const = default;
};
template <typename C, typename Rules>
void iterate(const Graph& g, const Bytes& target, const Rules& rules, Lane<C>& lane) {
    const std::vector<C> start = lane.posterior;
    for (int r = 0; r < g.rows; ++r) {
        const int begin = at(g.csr_ptr, r), end = at(g.csr_ptr, r + 1);
        std::vector<C> next;
        for (int e = begin; e < end; ++e) {
            bool negative = at(target, r) != 0;
            C magnitude = std::numeric_limits<C>::max();
            for (int other = begin; other < end; ++other) {
                if (other == e) continue;
                const C q = rules.incoming(at(start, at(g.csr_ind, other)), at(lane.messages, other));
                magnitude = std::min<C>(magnitude, q < 0 ? static_cast<C>(-q) : q);
                negative ^= q <= 0;
            }
            next.push_back(rules.finish(magnitude, negative, end - begin == 1));
        }
        for (int e = begin; e < end; ++e) {
            C& posterior = at(lane.posterior, at(g.csr_ind, e));
            posterior = rules.update(posterior, at(next, e - begin), at(lane.messages, e));
            at(lane.messages, e) = at(next, e - begin);
        }
    }
}
template <typename C>
bool satisfied(const Graph& g, const Bytes& target, const std::vector<C>& posterior) {
    for (int r = 0; r < g.rows; ++r) {
        bool odd = at(target, r) != 0;
        for (int e = at(g.csr_ptr, r); e < at(g.csr_ptr, r + 1); ++e) odd ^= at(posterior, at(g.csr_ind, e)) <= 0;
        if (odd) return false;
    }
    return true;
}

std::uint64_t kernel_lane_iterations = 0;

// The flooding entry of a table on random tiles, lane by lane: some lanes inactive, the check after every iteration, every
// second one or none, and a lane that meets it is left alone. Tables of one lane take their target as bytes too.
template <typename C, typename MakeRules, typename Draw>
void check_table(const simd::Kernels<C>& k, const std::string& kind, std::mt19937_64& rng, MakeRules make_rules, Draw draw) {
    const std::string name = kind + " " + k.name;
    if (!k.local_visit_f_minsum) return fail(name + ": no flooding entry");
    const int width = k.width;
    const std::uint32_t all = (1U << width) - 1U;
    for (int rep = 0; rep < 60; ++rep) {
        const Graph g = random_graph(rng, rep % 3 == 0);
        auto [transform, rules] = make_rules(rep % 6);
        const int edges = static_cast<int>(g.csr_ind.size()), interval = rep % 3;
        std::vector<C> posteriors(static_cast<std::size_t>(g.columns * width)), messages(static_cast<std::size_t>(edges * width)), scratch(posteriors.size());
        for (auto& x : posteriors) x = draw(rules, true);
        for (auto& x : messages) x = draw(rules, false);
        std::vector<std::uint16_t> syndrome(static_cast<std::size_t>(g.rows));
        for (auto& word : syndrome) word = static_cast<std::uint16_t>(rng() & all);
        const std::uint32_t active = rep % 4 == 0 ? all : static_cast<std::uint32_t>(rng() & all) | 1U;
        std::vector<Bytes> targets(static_cast<std::size_t>(width));
        for (int lane = 0; lane < width; ++lane)
            for (const auto word : syndrome) at(targets, lane).push_back((word >> lane) & 1U);
        const auto lane_of = [&](const std::vector<C>& p, const std::vector<C>& m, int lane) {
            Lane<C> out;
            for (int c = 0; c < g.columns; ++c) out.posterior.push_back(at(p, c * width + lane));
            for (int e = 0; e < edges; ++e) out.messages.push_back(at(m, e * width + lane));
            return out;
        };
        for (const int iterations : {1, 2, 3, 5}) {
            if (interval > iterations) continue;
            std::vector<C> p = posteriors, m = messages;
            simd::LocalVisitArgs<C> a;
            a.geo = {g.rows, g.columns, edges, g.max_col_degree, g.csr_ptr.data(), g.csr_ind.data(), g.csc_ptr.data(), g.csc_row.data(), g.csc_edge.data()};
            a.tile.posterior = p.data();
            a.tile.messages = m.data();
            a.tile.syndrome = syndrome.data();
            if (width == 1 && rep % 2 == 1) a.tile.syndrome_bytes = targets.front().data();
            a.tf = transform;
            a.iterations = iterations;
            a.check_interval = interval;
            a.active_mask = active;
            a.scratch = scratch.data();
            k.local_visit_f_minsum(a);
            std::uint32_t met = 0;
            int executed = 0;
            std::uint64_t lane_iterations = 0;
            for (int l = 0; l < width; ++l) {
                Lane<C> lane = lane_of(posteriors, messages, l);
                for (int iteration = 1; ((active >> l) & 1U) && iteration <= iterations && !((met >> l) & 1U); ++iteration) {
                    iterate(g, at(targets, l), rules, lane);
                    ++lane_iterations;
                    executed = std::max(executed, iteration);
                    if (interval > 0 && iteration % interval == 0 && satisfied(g, at(targets, l), lane.posterior)) met |= 1U << l;
                }
                expect(lane_of(p, m, l) == lane, name + ": lane " + std::to_string(l) + " after " + std::to_string(iterations) + " iterations, checked every " + std::to_string(interval));
            }
            expect(a.satisfied_mask == met && a.iterations_executed == executed && a.active_lane_iterations == lane_iterations && !a.stopped, name + ": the record of a visit");
            kernel_lane_iterations += lane_iterations;
        }
    }
}

template <typename T>
std::pair<simd::Transform<T>, LiteralRules<T>> float_rules(int variant) {
    simd::Transform<T> tf;
    LiteralRules<T> rules;
    const T caps[6] = {T(30), T(30), T(6), T(30), T(4.5), T(30)};
    tf.cap = rules.cap = caps[variant];
    if (variant == 1 || variant == 5) tf.offset = rules.offset = T(0.5);
    if (variant == 2 || variant == 5) tf.normalization = rules.normalization = T(0.875);
    if (variant == 3 || variant == 5) tf.clamp = rules.clamp = T(3.25);
    tf.default_transform = tf.offset == T(0) && tf.normalization == T(1) && tf.clamp == T(0);
    return {tf, rules};
}

template <typename Q>
std::pair<simd::Transform<Q>, LiteralCodes<Q>> code_rules(int variant) {
    const bool i8 = std::is_same_v<Q, std::int8_t>;
    const int frac = i8 ? (variant % 3) : 4 + variant % 4;
    const double cap = variant == 2 ? 6.0 : variant == 4 ? 4.5 : 30.0;
    const double offset = variant == 1 || variant == 5 ? 0.5 : 0.0;
    const double alpha = variant == 2 || variant == 5 ? 0.875 : 1.0;
    const double clamp = variant == 3 || variant == 5 ? 3.5 : 0.0;
    LiteralCodes<Q> rules{ldpc::sector_detail::make_quantization<Q>(frac, cap, offset, alpha, clamp)};
    simd::Transform<Q> tf;
    tf.cap = rules.q.cap;
    tf.offset = rules.q.offset;
    tf.clamp = rules.q.clamp;
    tf.normalization_q15 = rules.q.normalization_q15;
    tf.storage_cap = rules.q.storage_cap;
    tf.default_transform = rules.q.offset == 0 && rules.q.clamp == 0 && rules.q.normalization_q15 == 0;
    return {tf, rules};
}

void kernel_tables() {
    std::mt19937_64 rng(0xF100D);
    // Floating values on a grid of halves, with ties, exact zeros and both signs. Codes lie within the cap, some at the rails.
    const auto draw_float = [&](const auto& rules, bool posterior) {
        using T = std::decay_t<decltype(rules.cap)>;
        const int span = posterior ? 40 : static_cast<int>(2 * rules.cap);
        return T(static_cast<int>(rng() % static_cast<std::uint64_t>(2 * span + 1)) - span) * T(0.5);
    };
    const auto draw_code = [&](const auto& rules, bool posterior) {
        using Q = std::decay_t<decltype(rules.q.cap)>;
        const int rail = rules.q.storage_cap, span = std::min((posterior ? 6 : 1) * static_cast<int>(rules.q.cap), rail);
        if (posterior && rng() % 11U == 0) return static_cast<Q>(rng() & 1U ? rail : -rail);
        return static_cast<Q>(static_cast<int>(rng() % static_cast<std::uint64_t>(2 * span + 1)) - span);
    };
    for (const Backend cap : {Backend::Scalar, Backend::Avx2, Backend::Avx512, Backend::Neon}) {
        const auto f32 = simd::select_sector_kernels_f32(cap, 0);
        if (f32.isa != cap) continue;
        const auto one = simd::select_sector_single_kernels_f32(cap);
        check_table(f32, "float", rng, float_rules<float>, draw_float);
        check_table(one, "float, one lane", rng, float_rules<float>, draw_float);
        check_table(simd::select_sector_kernels_f64(cap, 0), "double", rng, float_rules<double>, draw_float);
        check_table(simd::select_sector_kernels_i16(f32.isa), "int16", rng, code_rules<std::int16_t>, draw_code);
        check_table(simd::select_sector_single_kernels_i16(one.isa), "int16, one lane", rng, code_rules<std::int16_t>, draw_code);
        check_table(simd::select_sector_kernels_i8(f32.isa), "int8", rng, code_rules<std::int8_t>, draw_code);
        check_table(simd::select_sector_single_kernels_i8(one.isa), "int8, one lane", rng, code_rules<std::int8_t>, draw_code);
    }
}

// Every store at several fractions with both first sectors, the interface rules it runs, warm and cold, seven plans of
// visits, every repair, both prior policies, both proofs and both histories.
template <typename T>
std::vector<SectorOptions<T>> configurations() {
    std::vector<std::pair<Precision, int>> formats{{Precision::Float, 6}};
    if constexpr (std::is_same_v<T, float>)
        formats.insert(formats.end(), {{Precision::Int16, 5}, {Precision::Int16, 6}, {Precision::Int16, 8}, {Precision::Int8, 0}, {Precision::Int8, 1}, {Precision::Int8, 2}, {Precision::Int8, 3}});
    std::vector<SectorOptions<T>> result;
    for (const auto& [precision, fraction] : formats)
        for (int plan = 0; plan < 7; ++plan)
            for (const bool warm : {false, true}) {
                SectorOptions<T> o;
                o.axis = SectorAxis::Flooding;
                o.message_precision = precision;
                o.message_frac_bits = fraction;
                o.direction = plan % 2 ? SectorDirection::ZFirst : SectorDirection::XFirst;
                o.interface_rule = precision != Precision::Float && plan % 2 ? SectorInterfaceRule::Exact : SectorInterfaceRule::MinSum;
                o.repair = std::array{SectorRepair::None, SectorRepair::SectorLsd, SectorRepair::SectorOsd}[static_cast<std::size_t>(plan % 3)];
                o.warm = warm || plan == 0 || plan == 2;  // two passes exchange nothing, and fixed marginals are warm
                o.passes = std::array{2, 3, 5, 6, 3, 4, 5}[static_cast<std::size_t>(plan)];
                o.iterations_per_sector = std::array{4, 5, 5, 3, 1, 6, 1}[static_cast<std::size_t>(plan)];
                o.local_check_interval = plan == 6 ? 2 : plan % 2;
                if (plan == 2) o.prior_policy = SectorPriorPolicy::FixedMarginals;
                if (plan == 4) o.iterations_per_pass = {1, 2, 4};
                if (plan == 6) o.iterations_per_pass = {2, 3, 1, 4, 2};
                if (plan == 4 || plan == 5) {
                    o.stop_at_first_valid = true;
                    o.llr_history = LlrHistoryMode::RoundMinimum;
                }
                if (plan == 5) {
                    o.proof = SectorProof::LogicalSector;
                    o.min_feedback_visits = 1;
                }
                if (warm && plan % 3 == 2) o.min_sum_normalization = static_cast<T>(0.875);
                result.push_back(o);
            }
    // What a decoder of one path runs under enable_correlations=True, on the int16 and the float store.
    for (const int iterations : {1, 3})
        for (const auto precision : {Precision::Int16, Precision::Float}) {
            if (precision == Precision::Int16 && !std::is_same_v<T, float>) continue;
            SectorOptions<T> o;
            o.axis = SectorAxis::Flooding;
            o.message_precision = precision;
            o.message_frac_bits = 6;
            o.min_sum_normalization = static_cast<T>(0.875);
            o.llr_history = LlrHistoryMode::RoundMinimum;
            o.proof = SectorProof::LogicalSector;
            o.stop_at_first_valid = true;
            o.passes = 3;
            o.iterations_per_pass = {iterations, iterations, iterations};
            o.repair = SectorRepair::SectorLsd;
            o.direction = SectorDirection::XFirst;
            result.push_back(o);
        }
    return result;
}

struct Seen {
    std::uint64_t shots = 0, logical = 0, repairs = 0, other_than_horizontal = 0;
};

template <typename T>
void follow_the_recurrence(const std::shared_ptr<const SectorModel>& model, const std::vector<Bytes>& targets, const SectorOptions<T>& options, Seen& seen, bool trace) {
    // The proof of the logical sector decides the logical calls and refuses a model without such a sector.
    const bool logical = options.proof == SectorProof::LogicalSector;
    std::unique_ptr<SectorDecoder<T>> decoder;
    const std::string refused = refusal([&] { decoder = std::make_unique<SectorDecoder<T>>(model, options); });
    if (!refused.empty()) return expect(logical, "a flooding decoder: " + refused);
    expect(decoder->path_order(0, 0).empty() && decoder->path_order(0, 1).empty(), "a flooding path has an order");
    auto horizontal = options;
    horizontal.axis = SectorAxis::Horizontal;
    SectorDecoder<T> serial(model, horizontal);
    Bytes rows, routes;
    for (std::size_t shot = 0; shot < targets.size(); ++shot) {
        const auto& target = targets[shot];
        const auto want = sector_multipass_reference::run(*model, options, target);
        const Bytes& row = logical ? want.logical : want.bits;
        rows.insert(rows.end(), row.begin(), row.end());
        routes.push_back(static_cast<std::uint8_t>(want.route));
        if (trace) sector_trace::state.begin(shot, false);
        Bytes got;
        const std::string raised = refusal([&] { got = logical ? decoder->decode_logical(target, 1) : decoder->decode(target, 1); });
        sector_trace::state.enabled = false;
        expect(raised.empty(), "a traced decode: " + raised);
        const auto& r = decoder->last_result();
        expect(got == row && r.valid == want.valid && r.route == want.route && r.cost == want.cost && r.path == want.path && r.cycle == want.checkpoint &&
                   decoder->counters().sector_repairs == static_cast<unsigned>(want.repairs), "a decode is not the recurrence");
        if (!logical) expect(decoder->decode_logical(target) == want.logical, "a logical row is not the recurrence's");
        seen.other_than_horizontal += (logical ? serial.decode_logical(target) : serial.decode(target)) != got;
        seen.repairs += static_cast<unsigned>(want.repairs);
        seen.logical += logical;
        ++seen.shots;
    }
    for (const int threads : {1, 3}) {
        Bytes got;
        expect(batch(*decoder, targets, threads, &got, logical) == rows && got == routes, "a batch is not the recurrence");
    }
}

void recurrence() {
    std::mt19937_64 rng(0xF1D0);
    Seen seen;
    const auto run = [&](const std::shared_ptr<const SectorModel>& model, const std::vector<Bytes>& further) {
        std::vector<Bytes> targets(19, model->syndrome_shift());
        for (std::size_t shot = 1; shot < targets.size(); ++shot)
            for (std::size_t d = 0; d < targets[shot].size(); ++d) targets[shot][d] ^= static_cast<std::uint8_t>(((37U * shot + 13U) >> d) & 1U);
        targets.insert(targets.end(), further.begin(), further.end());
        int index = 0;
        for (const auto& options : configurations<float>()) follow_the_recurrence(model, targets, options, seen, index++ % 3 == 0);
        for (const auto& options : configurations<double>()) follow_the_recurrence(model, targets, options, seen, false);  // a trace holds float values
    };
    const auto traced = sector_trace::state.flooding_checks;
    for (const auto& model : sector_multipass_reference::models()) run(model, {});
    for (int rep = 0; rep < 8; ++rep) {
        const auto input = rep % 2 == 1 ? factored_model(rng, 12, 30, {1}) : random_model(rng, 12, 30, 1, false);
        run(std::make_shared<const SectorModel>(input), samples(input, rng, 24, 1.0));
    }
    expect_ran({{"a shot of the recurrence", seen.shots > 1000}, {"a repair", seen.repairs}, {"a traced iteration", sector_trace::state.flooding_checks > traced},
                {"a row other than the horizontal axis gives", seen.other_than_horizontal}, {"the proof of the logical sector", seen.logical},
                {"a lane of a kernel", kernel_lane_iterations}});
}

void scalar_bodies() {
    std::mt19937_64 rng(0xF1D1);
    for (int rep = 0; rep < 4; ++rep) {
        const auto input = random_model(rng, 16, 40, 1, false);
        const auto model = std::make_shared<const SectorModel>(input);
        const auto shots = samples(input, rng, 75, 1.0);
        for (const auto precision : {Precision::Float, Precision::Int16, Precision::Int8}) {
            SectorOptions<float> o;
            o.axis = SectorAxis::Flooding;
            o.message_precision = precision;
            o.passes = 3;
            o.iterations_per_pass = {2, 3, 4};
            o.llr_history = rep % 2 ? LlrHistoryMode::RoundMinimum : LlrHistoryMode::Final;
            auto forced = o;
            forced.backend_cap = Backend::Scalar;
            forced.backend_forced = true;
            SectorDecoder<float> widest(model, o), scalar(model, forced);
            Bytes routes, expected_routes, alone;
            const Bytes expected = batch(scalar, shots, 1, &expected_routes);
            for (const auto& shot : shots) {
                const auto row = widest.decode(shot, 1);
                alone.insert(alone.end(), row.begin(), row.end());
            }
            expect(alone == expected, "single shots differ from the scalar bodies");
            for (const int threads : {1, 4}) expect(batch(widest, shots, threads, &routes) == expected && routes == expected_routes, "a batch differs from the scalar bodies");
        }
    }
}

void refusals() {
    const auto model = sector_multipass_reference::models().front();
    const auto order = [&](int sector) {
        std::vector<int> rows(static_cast<std::size_t>(model->local_graph(sector).rows));
        std::iota(rows.begin(), rows.end(), 0);
        return rows;
    };
    const auto refused = [&](const std::function<void(SectorOptions<float>&)>& edit, const std::string& sentence) {
        SectorOptions<float> o;
        o.axis = SectorAxis::Flooding;
        edit(o);
        expect_refusal([&] { SectorDecoder<float> decoder(model, o); }, sentence);
    };
    refused([](auto& o) { o.paths = 2; o.stop_at_first_valid_path = true; }, "axis = flooding runs one path");
    refused([](auto& o) { o.layered = true; }, "axis = flooding has no order to layer");
    refused([&](auto& o) { o.explicit_orders = {order(0), order(1)}; }, "axis = flooding takes no explicit_orders");
    refused([](auto& o) { o.path_visit_options = {{3, 5, 0}}; }, "axis = flooding takes no explicit_orders");
    refused([](auto& o) {
        o.axis = SectorAxis::Horizontal;
        o.paths = 2;
        o.stop_at_first_valid_path = true;
        o.path_axes = {SectorAxis::Horizontal, SectorAxis::Flooding};
    }, "path_axes entries must be horizontal or vertical");
    refused([&](auto& o) {
        o.axis = SectorAxis::Horizontal;
        o.explicit_axes = {SectorAxis::Flooding, SectorAxis::Horizontal};
        o.explicit_orders = {order(0), order(1)};
    }, "invalid explicit axis");
    refused([](auto& o) { o.axis = static_cast<SectorAxis>(3); }, "sector: invalid axis");
}

}  // namespace

int main() {
    kernel_tables();
    recurrence();
    scalar_bodies();
    refusals();
    return finish();
}
