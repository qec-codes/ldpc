// Test-only replay of each sector visit with a float history oracle, independent of the production history fold and of
// the repair-row readers. The probes that include this header define the macro, and production owners hold no trace
// state.
#ifndef LDPC_TESTS_SECTOR_TRACE_HPP
#define LDPC_TESTS_SECTOR_TRACE_HPP

#ifndef LDPC_SECTOR_TRACE_TESTING
#error "sector_trace.hpp belongs to the dedicated test target"
#endif

namespace ldpc::sector_detail {
struct HardReweightAccess {
    template <class D, class W> static void begin_visit(const D&, W&, int, int, bool, bool);
    template <class D, class W, class A, class F> static void visit(const D&, W&, int, int, A&, F);
    template <class D, class W> static void complete_visit(const D&, W&, int, int);
    template <class D, class W, class T> static T repair_value(const D&, const W&, int, int, int, T);
    template <class D, class W> static void repair_row(const D&, W&, int, int, int, bool);
    template <class D, class W> static void snapshot(const D&, W&, int, int, int);
    template <class D, class W> static void solve(const D&, W&, int);
    template <class D, class W, class V> static void certificate(const D&, W&, int, const V&, bool);
    template <class D, class W> static void source_certificate(const D&, W&, int, int);
    template <class D, class W, class R> static void candidate(const D&, W&, int, int, R, double, bool);
};
}

#include "ldpc/decoders/sector/sector_decoder.hpp"
#include <array>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace sector_trace {
struct Frame {
    // `residual`: per column, the float prior an integer visit installed (its path's own marginal or `new_prior`)
    // less its dequantised code in the visit's format, which repair_prior_residual adds back to the handoff.
    std::vector<float> history, final;
    std::vector<double> residual;
    int generation = 0, rounds = 0, visit = -1;
};
struct State {
    bool enabled = false, corrupt = false, initial = true, warm = false, auxiliary = false, in_visit = false;
    std::size_t shot = 0, visits = 0, iterations = 0, history_checks = 0, repair_checks = 0, flooding_checks = 0;
    std::size_t solves = 0, auxiliary_solves = 0, first_stage_solves = 0;
    int path = -1, sector = -1, iteration = 0;
    std::array<int, 8> visit_indices{};
    std::array<std::array<Frame, 2>, 8> frames{}, saved{};
    void begin(std::size_t index, bool poison) {
        enabled = true; shot = index; corrupt = poison;
        visit_indices.fill(-1);
        frames = {}; saved = {}; path = sector = -1; iteration = 0; in_visit = auxiliary = false;
    }
    [[noreturn]] void fail(const std::string& site, int column) const {
        std::ostringstream message;
        message << "shot=" << shot << " path=" << path << " sector=" << sector
                << " generation=" << (path >= 0 && sector >= 0 ? frames[static_cast<std::size_t>(path)][static_cast<std::size_t>(sector)].generation : -1)
                << " iteration=" << iteration << " column=" << column << " site=" << site;
        throw std::runtime_error(message.str());
    }
};
inline State state;

// Literal horizontal integer iteration. Its pre-clamp values are diagnostic only;
// every completed iteration is checked against the actual selected native kernel.
template <class A, class Q, class V>
void literal_iteration(const A& a, const Q& q, V& posterior, V& messages) {
    for (int index = 0; index < a.geo.rows; ++index) {
        const int row = a.order ? a.order[index] : index;
        const int start = a.geo.csr_ptr[static_cast<std::size_t>(row)], end = a.geo.csr_ptr[row + 1];
        int m1 = Q::magnitude_max, m2 = Q::magnitude_max;
        bool parity = (a.tile.syndrome[static_cast<std::size_t>(row)] & 1U) != 0;
        for (int edge = start; edge < end; ++edge) {
            const int col = a.geo.csr_ind[static_cast<std::size_t>(edge)];
            const int value = q.incoming(posterior[static_cast<std::size_t>(col)], messages[static_cast<std::size_t>(edge)]);
            const int mag = std::abs(value);
            m2 = std::min(std::max(mag, m1), m2); m1 = std::min(mag, m1);
            parity ^= value <= 0;
        }
        for (int edge = start; edge < end; ++edge) {
            const int col = a.geo.csr_ind[static_cast<std::size_t>(edge)];
            const int value = q.incoming(posterior[static_cast<std::size_t>(col)], messages[static_cast<std::size_t>(edge)]);
            const auto message = q.finish_min_sum(std::abs(value) == m1 ? m2 : m1,
                                                  parity ^ (value <= 0), end - start == 1);
            posterior[static_cast<std::size_t>(col)] = q.update_posterior(posterior[static_cast<std::size_t>(col)], message, messages[static_cast<std::size_t>(edge)]);
            messages[static_cast<std::size_t>(edge)] = message;
        }
    }
}

// Literal flooding iteration (SectorAxis::Flooding), written apart from the kernel template: every row reads a copy of
// the posteriors taken at the iteration's start, each edge's message is the explicit exclude-self minimum and sign of
// the row's other edges, and new - old enters the live posterior, rows in natural order and a row's edges in CSR
// order. Integer codes take the shared quantisation rules; float state the transform of the visit's arguments.
template <class A, class Q, class V>
void literal_flooding_iteration(const A& a, const Q& q, V& posterior, V& messages) {
    using Code = typename V::value_type;
    const V start = posterior;
    for (int row = 0; row < a.geo.rows; ++row) {
        const int begin = a.geo.csr_ptr[static_cast<std::size_t>(row)], end = a.geo.csr_ptr[row + 1];
        std::vector<Code> next;
        for (int edge = begin; edge < end; ++edge) {
            bool negative = (a.tile.syndrome[static_cast<std::size_t>(row)] & 1U) != 0;
            Code magnitude = std::numeric_limits<Code>::max();
            for (int other = begin; other < end; ++other) {
                if (other == edge) continue;
                const auto col = static_cast<std::size_t>(a.geo.csr_ind[static_cast<std::size_t>(other)]);
                Code value;
                if constexpr (std::is_integral_v<Code>) value = q.incoming(start[col], messages[static_cast<std::size_t>(other)]);
                else value = start[col] - messages[static_cast<std::size_t>(other)];
                magnitude = std::min<Code>(magnitude, value < 0 ? static_cast<Code>(-value) : value);
                negative ^= value <= 0;
            }
            if constexpr (std::is_integral_v<Code>) {
                next.push_back(q.finish_min_sum(magnitude, negative, end - begin == 1));
            } else {
                const auto& tf = a.tf;
                if (tf.offset > 0) magnitude = std::max<Code>(magnitude - tf.offset, Code(0));
                if (tf.normalization != Code(1)) magnitude *= tf.normalization;
                if (tf.clamp > 0) magnitude = std::min<Code>(magnitude, tf.clamp);
                magnitude = std::min<Code>(magnitude, tf.cap);
                next.push_back(negative ? -magnitude : magnitude);
            }
        }
        for (int edge = begin; edge < end; ++edge) {
            const auto e = static_cast<std::size_t>(edge);
            const auto col = static_cast<std::size_t>(a.geo.csr_ind[e]);
            const Code message = next[e - static_cast<std::size_t>(begin)];
            if constexpr (std::is_integral_v<Code>) posterior[col] = q.update_posterior(posterior[col], message, messages[e]);
            else posterior[col] = posterior[col] + (message - messages[e]);
            messages[e] = message;
        }
    }
}
} // namespace sector_trace

namespace ldpc::sector_detail {
template <class D, class W>
void HardReweightAccess::begin_visit(const D&, W& ws, int path, int s, bool warm, bool initial) {
    auto& t = sector_trace::state;
    if (!t.enabled) return;
    if (ws.width != 1) t.fail("trace requires a single-shot call with num_threads=1", -1);
    t.path = path; t.sector = s; t.iteration = 0; t.initial = initial; t.warm = warm;
    t.in_visit = true;
    ++t.visit_indices[static_cast<std::size_t>(path)];
    auto& frame = t.frames[static_cast<std::size_t>(path)][static_cast<std::size_t>(s)];
    ++frame.generation; frame.visit = t.visit_indices[static_cast<std::size_t>(path)]; frame.history.clear(); frame.final.clear(); frame.residual.clear(); frame.rounds = 0;
}

template <class D, class W, class A, class F>
void HardReweightAccess::visit(const D& d, W& ws, int path, int s, A& args, F kernel) {
    auto& t = sector_trace::state;
    if (!t.enabled) { kernel(args); return; }
    using Q = std::remove_pointer_t<decltype(args.tile.posterior)>;
    const auto before = ws.sector[static_cast<std::size_t>(s)];
    const auto wide_before = ws.posterior32;
    const auto stash_before = ws.row_stash;
    const auto node_before = ws.node_c2b;
    const auto pass_before = ws.node_pass_one;
    const auto syndrome_before = ws.node_tile_syndrome;
    const auto original = args;
    auto& frame = t.frames[static_cast<std::size_t>(path)][static_cast<std::size_t>(s)];
    t.path = path; t.sector = s; t.iteration = 0;
    const auto values = [&](const auto& st) -> const auto& {
        if constexpr (std::is_same_v<Q, std::int8_t>) return st.i8;
        else if constexpr (std::is_same_v<Q, std::int16_t>) return st.i16;
        else return st;
    };
    const auto physical = [&](Q value) {
        if constexpr (std::is_integral_v<Q>) return values(before).quantization.template dequantize<float>(value);
        else return static_cast<float>(value);
    };
    const auto& input = values(before);
    // A soft visit on a code interface (int8; int16 under sector_int16_codes) installs its code prior; a hard
    // visit, a floating one and an int16 visit on the floating interface install new_prior.
    const bool codes = !ws.hard && (std::is_same_v<Q, std::int8_t> || (std::is_integral_v<Q> && ws.code16 != nullptr));
    std::vector<float> physical_prior(static_cast<std::size_t>(args.geo.columns));
    for (int c = 0; c < args.geo.columns; ++c) {
        auto& prior = physical_prior[static_cast<std::size_t>(c)];
        if (t.initial) prior = static_cast<float>(d.path_alpha0(path, s)[c]);
        else if (codes) {
            if constexpr (std::is_integral_v<Q>) {
                if (input.code_alpha.empty()) t.fail("visit without an installed code prior", c);
                else prior = physical(input.code_alpha[static_cast<std::size_t>(c)]);
            }
        } else if (before.new_prior.empty()) t.fail("visit without an installed prior", c);
        else prior = static_cast<float>(before.new_prior[static_cast<std::size_t>(c)]);
    }
    if constexpr (std::is_integral_v<Q>) {
        const auto& q = input.quantization;
        for (float prior : physical_prior)
            frame.residual.push_back(static_cast<double>(prior) - q.template dequantize<double>(q.quantize(static_cast<double>(prior))));
        const auto& graph = d.model_->local_graph(s);
        const int* edges = args.geo.csc_edge;
        if constexpr (std::is_same_v<Q, std::int16_t>) edges = d.message_csc(input.message_layout, graph);
        std::vector<Q> priors(static_cast<std::size_t>(args.geo.columns));
        for (int c = 0; c < args.geo.columns; ++c) {
            priors[static_cast<std::size_t>(c)] = t.initial ? input.initial_prior[static_cast<std::size_t>(c)] : codes ? input.code_alpha[static_cast<std::size_t>(c)] : q.quantize(before.new_prior[static_cast<std::size_t>(c)]);
            Q folded = priors[static_cast<std::size_t>(c)];
            if (t.warm) for (int k = args.geo.csc_ptr[static_cast<std::size_t>(c)]; k < args.geo.csc_ptr[c + 1]; ++k) {
                const auto message = input.messages[static_cast<std::size_t>(edges[k])];
                folded = q.add_message(folded, message);
            }
            // int16 node layouts use a prepared slot map; int8 uses the CSR.
            if constexpr (std::is_same_v<Q, std::int8_t>)
                if (folded != input.posterior[static_cast<std::size_t>(c)]) t.fail("installed prior/CSC fold", c);
        }
        // A marginal visit installs Q_f(alpha0) of the path's floating marginal, int8 and int16 alike; every other
        // visit's traced prior quantises to the code it installs.
        for (int c = 0; c < args.geo.columns; ++c)
            if (priors[static_cast<std::size_t>(c)] != q.quantize(static_cast<double>(physical_prior[static_cast<std::size_t>(c)])))
                t.fail(t.initial ? "marginal install of Q_f(alpha0)" : "traced prior against installed code", c);
    }
    kernel(args);
    const auto after = ws.sector[static_cast<std::size_t>(s)];
    const auto wide_after = ws.posterior32;
    const auto stash_after = ws.row_stash;
    const auto node_after = ws.node_c2b;
    const auto pass_after = ws.node_pass_one;
    const auto syndrome_after = ws.node_tile_syndrome;
    const auto completed = args;
    ++t.visits; t.iterations += static_cast<std::size_t>(completed.iterations_executed);
    frame.rounds = completed.iterations_executed;
    auto literal_p = input.posterior, literal_r = input.messages;
    const SectorAxis visit_axis = sector_path_axis(d.options_, path, s);
    const auto rules = [&] {
        if constexpr (std::is_integral_v<Q>) return input.quantization;
        else return 0;
    }();
    for (int k = 1; k <= completed.iterations_executed; ++k) {
        ws.sector[static_cast<std::size_t>(s)] = before;
        ws.posterior32 = wide_before; ws.row_stash = stash_before; ws.node_c2b = node_before;
        ws.node_pass_one = pass_before; ws.node_tile_syndrome = syndrome_before;
        auto replay = original; replay.iterations = k;
        kernel(replay);
        t.path = path; t.sector = s; t.iteration = k;
        const auto& current = values(ws.sector[static_cast<std::size_t>(s)]);
        if (visit_axis == SectorAxis::Flooding) {
            sector_trace::literal_flooding_iteration(original, rules, literal_p, literal_r);
            ++t.flooding_checks;
            if (literal_p != current.posterior)
                t.fail("literal flooding iteration/native posterior", static_cast<int>(std::mismatch(literal_p.begin(), literal_p.end(), current.posterior.begin()).first - literal_p.begin()));
            if (literal_r != current.messages)
                t.fail("literal flooding iteration/native message", static_cast<int>(std::mismatch(literal_r.begin(), literal_r.end(), current.messages.begin()).first - literal_r.begin()));
        } else if constexpr (std::is_same_v<Q, std::int8_t>) {
            sector_trace::literal_iteration(original, input.quantization, literal_p, literal_r);
            if (literal_p != current.posterior)
                t.fail("literal iteration/native posterior", static_cast<int>(std::mismatch(literal_p.begin(), literal_p.end(), current.posterior.begin()).first - literal_p.begin()));
            if (literal_r != current.messages)
                t.fail("literal iteration/native message", static_cast<int>(std::mismatch(literal_r.begin(), literal_r.end(), current.messages.begin()).first - literal_r.begin()));
        }
        for (std::size_t c = 0; c < current.posterior.size(); ++c) {
            const float value = physical(current.posterior[static_cast<std::size_t>(c)]);
            if (k == 1) frame.history.push_back(value);
            else if (value < frame.history[static_cast<std::size_t>(c)]) frame.history[static_cast<std::size_t>(c)] = value;
        }
    }
    ws.sector[static_cast<std::size_t>(s)] = after;
    ws.posterior32 = wide_after; ws.row_stash = stash_after; ws.node_c2b = node_after;
    ws.node_pass_one = pass_after; ws.node_tile_syndrome = syndrome_after;
    args = completed;
    const auto& final = values(ws.sector[static_cast<std::size_t>(s)]);
    for (Q code : final.posterior) frame.final.push_back(physical(code));
    if (t.corrupt && !frame.history.empty()) { frame.history[0] += 0.5f; t.corrupt = false; }
    if (args.history && frame.rounds > 0) {
        // A visit of one completed iteration may leave its first copy undone (LocalVisitArgs::defer_history_copy): the
        // plane is then the posterior itself, which every reader reads in its place. Only after one iteration. A longer
        // node-lane visit may leave the iterations before its last in its layout's numbers (history_number).
        if (args.history_on_posterior && frame.rounds != 1) t.fail("history plane left on the posterior", -1);
        if (args.history_number && frame.rounds < 2) t.fail("numbered history of one iteration", -1);
        for (std::size_t c = 0; c < frame.history.size(); ++c) {
            ++t.history_checks;
            const Q code = args.history_on_posterior ? final.posterior[c]
                : args.history_number ? std::min(final.posterior[c], final.history[args.history_number[c]]) : final.history[c];
            if (physical(code) != frame.history[c]) t.fail("history fold", static_cast<int>(c));
        }
    }
}

template <class D, class W>
void HardReweightAccess::complete_visit(const D& d, W& ws, int path, int s) {
    auto& t = sector_trace::state;
    if (!t.enabled) return;
    t.path = path; t.sector = s;
    t.in_visit = false;
    const auto& frame = t.frames[static_cast<std::size_t>(path)][static_cast<std::size_t>(s)];
    if (d.options_.llr_history == LlrHistoryMode::RoundMinimum && ws.sector[static_cast<std::size_t>(s)].history_rounds != frame.rounds)
        t.fail("completed iteration limit", -1);
    for (int c = 0; c < d.model_->local_graph(s).columns; ++c) (void)d.repair_input(ws, s, c, 0);
}

template <class D, class W, class T>
T HardReweightAccess::repair_value(const D& d, const W& ws, int s, int column, int lane, T actual) {
    auto& t = sector_trace::state;
    if (!t.enabled) return actual;
    if (lane != 0) t.fail("repair lane", column);
    const auto& f = t.frames[static_cast<std::size_t>(t.path)][static_cast<std::size_t>(s)];
    const auto& row = d.options_.llr_history == LlrHistoryMode::RoundMinimum && f.rounds > 0 ? f.history : f.final;
    if (column >= static_cast<int>(row.size())) t.fail("missing visit frame", column);
    ++t.repair_checks;
    T expected = static_cast<T>(row[static_cast<std::size_t>(column)]);
    if (d.options_.repair_prior_residual && ws.precision != SerialEnsembleMessagePrecision::Float) {
        // The integer handoff adds back the installed float prior less its dequantised code, in double.
        if (column >= static_cast<int>(f.residual.size())) t.fail("missing visit residual", column);
        expected = static_cast<T>(static_cast<double>(row[static_cast<std::size_t>(column)]) +
                                  f.residual[static_cast<std::size_t>(column)]);
    }
    if (actual != expected) t.fail("repair handoff", column);
    return expected;
}

template <class D, class W>
void HardReweightAccess::snapshot(const D&, W&, int path, int s, int) {
    auto& t = sector_trace::state;
    if (!t.enabled) return;
    t.saved[static_cast<std::size_t>(path)][static_cast<std::size_t>(s)] = t.frames[static_cast<std::size_t>(path)][static_cast<std::size_t>(s)];
}

template <class D, class W>
void HardReweightAccess::repair_row(const D& d, W& ws, int path, int s, int lane, bool first) {
    auto& t = sector_trace::state;
    if (!t.enabled) return;
    if (path >= 0) t.path = path;
    t.sector = s;
    t.auxiliary = !first && ws.hard && t.in_visit;
    if (first) ++t.first_stage_solves;
    const auto& frame = first ? t.saved[static_cast<std::size_t>(t.path)][static_cast<std::size_t>(s)] : t.frames[static_cast<std::size_t>(t.path)][static_cast<std::size_t>(s)];
    const auto& oracle = d.options_.llr_history == LlrHistoryMode::RoundMinimum && frame.rounds > 0 ? frame.history : frame.final;
    auto& row = ws.terminal->local_llrs[static_cast<std::size_t>(s)];
    if (row.size() != oracle.size() || lane != 0) t.fail("repair frame shape", -1);
    // As repair_value: under repair_prior_residual an integer handoff adds back the installed prior's residual.
    const bool residual = d.options_.repair_prior_residual && ws.precision != SerialEnsembleMessagePrecision::Float;
    if (residual && frame.residual.size() != oracle.size()) t.fail("missing visit residual", -1);
    using R = typename std::decay_t<decltype(row)>::value_type;
    for (std::size_t c = 0; c < row.size(); ++c) {
        ++t.repair_checks;
        const R expected = residual ? static_cast<R>(static_cast<double>(oracle[c]) + frame.residual[c]) : static_cast<R>(oracle[c]);
        if (row[static_cast<std::size_t>(c)] != expected) t.fail(first ? "checkpoint0 handoff" : "local handoff", static_cast<int>(c));
        row[static_cast<std::size_t>(c)] = expected;
    }
}

template <class D, class W>
void HardReweightAccess::solve(const D&, W&, int) {
    auto& t = sector_trace::state;
    if (!t.enabled) return;
    ++t.solves;
    if (t.auxiliary) ++t.auxiliary_solves;
}

template <class D, class W, class V>
void HardReweightAccess::certificate(const D& d, W& ws, int s, const V& bits, bool satisfied) {
    auto& t = sector_trace::state;
    if (!t.enabled) return;
    if (satisfied) {
        const auto& g = d.model_->local_graph(s);
        for (int r = 0; r < g.rows; ++r) {
            int parity = 0;
            for (int e = g.csr_ptr[static_cast<std::size_t>(r)]; e < g.csr_ptr[static_cast<std::size_t>(r + 1)]; ++e)
                parity ^= bits[static_cast<std::size_t>(g.csr_ind[static_cast<std::size_t>(e)])];
            if (parity != ws.terminal->local_syndrome[static_cast<std::size_t>(s)][static_cast<std::size_t>(r)]) t.fail("auxiliary/repair certificate", r);
        }
    }
}

template <class D, class W, class R>
void HardReweightAccess::candidate(const D&, W&, int, int, R, double, bool) {}

template <class D, class W>
void HardReweightAccess::source_certificate(const D& d, W& ws, int path, int s) {
    auto& t = sector_trace::state;
    if (!t.enabled) return;
    t.path = path; t.sector = s;
    const auto& source = ws.sector[s];
    if (source.satisfied & 1U) {
        const auto& graph = d.model_->local_graph(s);
        for (int row = 0; row < graph.rows; ++row) {
            int parity = 0;
            for (int e = graph.csr_ptr[static_cast<std::size_t>(row)];
                 e < graph.csr_ptr[static_cast<std::size_t>(row + 1)]; ++e)
                parity ^= source.hard[static_cast<std::size_t>(graph.csr_ind[static_cast<std::size_t>(e)])];
            if (parity != source.syndrome_bytes[static_cast<std::size_t>(row)]) t.fail("hard source certificate", row);
        }
    }
}
} // namespace ldpc::sector_detail
#endif
