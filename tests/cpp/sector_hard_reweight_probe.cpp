// sector_hard_reweight_probe.cpp
//
// Stand-alone verification of the sector decoder's per-path exchange records
// (SectorOptions::path_exchanges) and of prior_policy = hard_reweight:
//   1. refusals, each by its own sentence: the options (integer
//      state, per-path visit records, intervisit repair, two passes, a
//      hard path's rule, exact_math, records and their fields) and the decoder
//      (signed priors, deterministic parents, observables that factor through
//      neither sector); window models decode under syndrome proof;
//   2. the seam is inert: records equal to the scalar fields decode the same
//      bytes as no records, soft and hard, both precisions;
//   3. per-rule cycle-0 tables: an exact-configured decoder whose records run
//      min-sum decodes what a min-sum-configured one does, and a min-sum-
//      configured decoder whose records run hard_reweight decodes what an
//      exact-configured hard one does;
//   4. mixed cohorts: each path of a [soft exact, soft min-sum, hard] cohort
//      under cost selection is the single-path decoder with that path's orders
//      and exchange, so a hard path reads nothing a soft path before it left;
//   5. one consuming visit, through HardReweightAccess: the installed prior is
//      the minimum of the prepared targets of the source's certified row on
//      certified lanes and alpha0 bit for bit on every other lane; poisoned publications change no
//      byte; the sparse install refolds exactly the changed columns with the
//      dense fold's bits and leaves every other posterior untouched;
//   6. route identity: tiles, single shots, the path team and every lane width
//      give the same bytes on hard and mixed cohorts; counters: auxiliary
//      repairs are reached, a hard cohort publishes nothing, every valid answer
//      proves the original syndrome, and hard and soft decoders differ;
//   7. proof = logical_sector on a hard cohort;
//   8. the publication flags: a hard initial visit clears only a written
//      publication, and two threads that share the initial visits of soft,
//      hard, hard paths keep every zero-marked publication zero;
//   9. the unchanged-candidate skip: a hard path's checkpoints evaluated in
//      a row decide, count and offer what the same checkpoints decide with
//      the path's memory cleared before each, in both visit orders, so a
//      lane whose decisions changed in either sector is lifted again;
//  10. window-models reads local parent records from the Python window compiler:
//      sparse and dense floating installs agree on physical/logical rows and routes;
//  11. the int16 delta install: a hard path's warm consuming visit after an
//      install of its initial codes under their headroom leaves the dense
//      install's posterior, messages and prior after every visit of a five-pass
//      plan, whose last visit follows a consuming install and folds densely, at
//      width one and on a tile with an empty lane, on both axes, and on the
//      width-one node-lane body.
#include "ldpc/decoders/sector/sector_decoder.hpp"
#include "support/check.hpp"
#include "support/sector_model_input.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace ldpc::sector_detail {
// The probe's view of one decoder's tiled workspace 0 and of one visit.
struct HardReweightAccess {
    template <typename T> using Decoder = SectorDecoder<T>;
    template <typename T> static typename Decoder<T>::Workspace& workspace(Decoder<T>& d) { return d.workspace(0); }
    template <typename T>
    static void load(Decoder<T>& d, typename Decoder<T>::Workspace& ws, const std::uint8_t* const* rows, int lanes) {
        d.load_tile(ws, rows, lanes);
    }
    template <typename T> static void bind(Decoder<T>& d, typename Decoder<T>::Workspace& ws, int path) {
        d.bind_path(ws, path);
    }
    // Visit `index` of `path`'s plan, with `source` in place of the publication a consuming visit reads.
    template <typename T>
    static void visit(Decoder<T>& d, typename Decoder<T>::Workspace& ws, int path, int index, const T* source,
                      bool warm, std::uint32_t lanes) {
        const auto& v = d.pass_plan_->visits(path)[static_cast<std::size_t>(index)];
        d.run_sector_visit(ws, path, v.sector, v.marginal ? nullptr : source, warm && !v.initial,
                           v.marginal, v.iterations, lanes);
    }
    template <typename T>
    static void prior(Decoder<T>& d, typename Decoder<T>::Workspace& ws, int path, int s, std::uint32_t lanes,
                      bool sparse) {
        d.hard_reweight_prior(ws, path, s, lanes, sparse);
    }
    template <typename T>
    static void dense_install(Decoder<T>& d, typename Decoder<T>::Workspace& ws, int s) {
        const auto& local = d.model_->local_graph(s);
        auto& st = ws.sector[s];
        sector_simd::InstallArgs<T> ia;
        ia.columns = local.columns;
        ia.edges = local.edge_count;
        ia.posterior = st.posterior.data();
        ia.new_prior = st.new_prior.data();
        ia.messages = st.messages.data();
        ia.csc_ptr = local.csc_ptr.data();
        ia.csc_edge = local.csc_edge.data();
        ia.warm = true;
        ws.kernels->install_prior(ia);
    }
    template <typename T> static const HardReweightPlan& plan(const Decoder<T>& d) { return *d.reweight_; }
    template <typename T> static bool finite_by_construction(const Decoder<T>& d) { return d.posterior_finite_; }
    template <typename T> static const T* targets(const Decoder<T>& d, int path, int source) {
        return d.hard_targets_[static_cast<std::size_t>(d.path_targets_[static_cast<std::size_t>(path)])]
            .source[source].data();
    }
    template <typename T> static const T* alpha0(const Decoder<T>& d, int path, int s) { return d.path_alpha0(path, s); }
    template <typename T> static const SectorPassPlan& passes(const Decoder<T>& d) { return *d.pass_plan_; }
    // A path's two initial visits on two threads: the single-shot workspace of a path team's member, and a whole path
    // whose parts the second member may take.
    template <typename T> static typename Decoder<T>::Workspace& single(Decoder<T>& d, int member = 0) {
        d.prepare_single_workspaces(member + 1);
        return d.single_workspace(member);
    }
    template <typename T> static auto parts(const Decoder<T>&) { return std::array<typename Decoder<T>::PathParts, 3>{}; }
    template <typename T>
    static void shared_path(Decoder<T>& d, typename Decoder<T>::Workspace& ws, int path, typename Decoder<T>::PathParts* parts) {
        const typename Decoder<T>::TeamShare share{parts, path, 0, 3};
        ws.share = &share;
        d.run_path(ws, path, 1U);
        ws.share = nullptr;
    }
    template <typename T>
    static std::uint32_t evaluate(Decoder<T>& d, typename Decoder<T>::Workspace& ws, int path, int cycle,
                                  std::uint32_t lanes) {
        return d.evaluate_candidates(ws, path, cycle, lanes);
    }
};
}  // namespace ldpc::sector_detail

using ldpc_test::expect, ldpc_test::finish, ldpc_test::expect_refusal;
using ldpc_test::random_model, ldpc_test::samples, ldpc_test::syndrome_of;

namespace {

using namespace ldpc;
using Access = sector_detail::HardReweightAccess;
using ldpc_test::Fault;
using ldpc_test::make_input;

struct Batch { std::vector<std::uint8_t> bits, routes; };

template <typename T>
Batch batch(SectorDecoder<T>& dec, const std::vector<std::vector<std::uint8_t>>& syn, int threads, bool logical = false) {
    Batch out;
    out.bits = ldpc_test::batch(dec, syn, threads, &out.routes, logical);
    return out;
}

template <typename T>
SectorOptions<T> hard_options(int paths) {
    SectorOptions<T> o;
    o.passes = 3;
    o.iterations_per_pass = {2, 6, 6};
    o.paths = paths;
    o.prior_policy = SectorPriorPolicy::HardReweight;
    o.stop_at_first_valid_path = false;
    o.failure_aggregate = SerialEnsembleFailureAggregate::Both;
    return o;
}

template <typename T>
std::shared_ptr<const SectorModel> compile(const SectorModelInput& in) {
    return std::make_shared<const SectorModel>(in);
}

// ---- 1: refusals ----------------------------------------------------------

void check_refusals() {
    std::mt19937_64 rng(7101);
    const auto in = random_model(rng, 10, 24);
    const auto model = compile<float>(in);
    const auto make = [&](const SectorOptions<float>& o) { SectorDecoder<float> d(model, o); };
    auto o = hard_options<float>(2);
    { auto x = o; x.path_exchanges.assign(2, {SectorPriorPolicy::Feedback, SectorInterfaceRule::Exact, false, 0.75});
      x.prior_policy = SectorPriorPolicy::Feedback; x.message_precision = SerialEnsembleMessagePrecision::Int16;
      expect_refusal([&] { make(x); }, "a soft path with integer local state keeps the scalar"); }
    { auto x = o; x.iterations_per_pass.clear(); x.path_visit_options = {{3, 6, 0}, {3, 6, 1}};
      expect_refusal([&] { make(x); }, "hard_reweight refuses path_visit_options"); }
    { auto x = o; x.intervisit_repair = SectorIntervisitRepair::EveryVisit;
      expect_refusal([&] { make(x); }, "refuses intervisit_repair"); }
    { auto x = o; x.passes = 2; x.iterations_per_pass = {2, 6}; expect_refusal([&] { make(x); }, "requires passes > 2"); }
    { auto x = o; x.interface_rule = SectorInterfaceRule::MinSum; expect_refusal([&] { make(x); }, "reads no interface rule"); }
    { auto x = o; x.exact_math = SectorExactMath::Lane; expect_refusal([&] { make(x); }, "no effect under prior_policy = hard_reweight"); }
    { auto x = o; x.hard_reweight_weight = 0.0; expect_refusal([&] { make(x); }, "hard_reweight_weight must be in (0, 1]"); }
    { auto x = o; x.warm = false; x.hard_reweight_dense_install = true;
      expect_refusal([&] { make(x); }, "hard_reweight_dense_install has no effect without a warm hard_reweight path"); }
    { auto x = SectorOptions<float>{}; x.hard_reweight_weight = 0.5;
      expect_refusal([&] { make(x); }, "require prior_policy = hard_reweight"); }
    { auto x = SectorOptions<float>{}; x.hard_reweight_dense_install = true;
      expect_refusal([&] { make(x); }, "require prior_policy = hard_reweight"); }
    // Records.
    SectorOptions<float> s;
    s.paths = 2;
    s.stop_at_first_valid_path = false;
    { auto x = s; x.path_exchanges.resize(1); expect_refusal([&] { make(x); }, "one record per path"); }
    { auto x = s; x.path_exchanges.resize(2); x.path_exchanges[1].policy = SectorPriorPolicy::FixedMarginals;
      expect_refusal([&] { make(x); }, "policy must be feedback or hard_reweight"); }
    { auto x = s; x.path_exchanges.resize(2); x.prior_policy = SectorPriorPolicy::FixedMarginals;
      expect_refusal([&] { make(x); }, "do not combine with prior_policy = fixed_marginals"); }
    { auto x = s; x.path_exchanges.resize(2); x.path_exchanges[0].hard_reweight_weight = 0.5;
      expect_refusal([&] { make(x); }, "a feedback path reads no hard_reweight_weight"); }
    { auto x = s; x.interface_rule = SectorInterfaceRule::MinSum; x.path_exchanges.resize(2);
      x.path_exchanges[1].rule = SectorInterfaceRule::MinSum;
      expect_refusal([&] { make(x); }, "an exact feedback path needs interface_rule = exact"); }
    { auto x = s; x.path_message_precisions = {SerialEnsembleMessagePrecision::Float, SerialEnsembleMessagePrecision::Int16};
      x.path_exchanges.resize(2); x.path_exchanges[1].rule = SectorInterfaceRule::MinSum;
      expect_refusal([&] { make(x); }, "integer local state keeps the scalar"); }
    { auto x = s; x.path_exchanges.resize(2); x.passes = 2; x.path_exchanges[1].warm = false;
      expect_refusal([&] { make(x); }, "warm = False has no effect in the no-exchange mode"); }
    { auto x = s; x.path_exchanges.resize(2); x.path_exchanges[1].policy = SectorPriorPolicy::HardReweight;
      x.path_exchanges[1].rule = SectorInterfaceRule::MinSum;
      expect_refusal([&] { make(x); }, "reads no interface rule"); }
    // The same model refusals hold for whole-shot and window owners.
    for (const bool window : {false, true}) {
        auto signed_prior = in;
        signed_prior.logical_sector = window ? 0 : -1;
        signed_prior.probabilities[3] = 0.7;
        expect_refusal([&] { SectorDecoder<float> d(compile<float>(signed_prior), o); }, "refuses signed priors");
        auto fixed = in;
        fixed.logical_sector = window ? 0 : -1;
        fixed.probabilities[3] = 1.0;
        expect_refusal([&] { SectorDecoder<float> d(compile<float>(fixed), o); }, "refuses deterministic");
        auto split = make_input({{.1, {0, 1}, {0}}, {.1, {0}, {}}, {.1, {1}, {}}}, {0, 1}, 1);
        split.logical_sector = window ? -2 : -1;
        expect_refusal([&] { SectorDecoder<float> d(compile<float>(split), o); }, "factor through one");
        expect_refusal([&] { SectorDecoder<float>::validate_preparation(compile<float>(signed_prior), o); },
                "refuses signed priors");
    }
}

void check_window_model() {
    auto in = make_input({{.1, {0}, {0}}, {.1, {1}, {}}, {.02, {0, 1}, {0}}}, {0, 1}, 1);
    in.logical_sector = 0;
    auto o = hard_options<float>(2);
    const auto model = compile<float>(in);
    SectorDecoder<float> decoder(model, o);
    const std::vector<std::vector<std::uint8_t>> syn{{0, 0}, {1, 0}, {0, 1}, {1, 1}};
    const auto physical = batch(decoder, syn, 1), logical = batch(decoder, syn, 1, true);
    expect(physical.routes == logical.routes, "a window model keeps its routes on logical calls");
    for (std::size_t shot = 0; shot < syn.size(); ++shot) {
        const auto first = physical.bits.begin() + static_cast<std::ptrdiff_t>(shot * 3);
        const std::vector<std::uint8_t> row(first, first + 3);
        expect(syndrome_of(in, row) == syn[shot], "a window model proves its syndrome");
        expect(static_cast<SectorRoute>(physical.routes[shot]) != SectorRoute::Unresolved,
                "a window model publishes a proving route");
        expect(logical.bits[shot] == (row[0] ^ row[2]), "a window model projects its physical row");
    }
    o.proof = SectorProof::LogicalSector;
    expect_refusal([&] { SectorDecoder<float> d(model, o); }, "window");
}

// Python supplies counted parent records from its window compiler for each local model, including
// the enclosing logical-support hint. The native owner prepares its own groups, alpha0 and targets.
template <typename T>
void check_window_install(const SectorModelInput& in) {
    std::mt19937_64 rng(7319);
    const auto model = compile<T>(in);
    const auto syn = samples(in, rng, 65, 2.0);
    for (const bool mixed : {false, true}) {
        auto sparse = hard_options<T>(2);
        sparse.layered = true;
        if (mixed)
            sparse.path_exchanges = {{SectorPriorPolicy::Feedback, SectorInterfaceRule::Exact, true, .75},
                                     {SectorPriorPolicy::HardReweight, SectorInterfaceRule::Exact, true, .75}};
        auto dense = sparse;
        dense.hard_reweight_dense_install = true;
        SectorDecoder<T> a(model, sparse), b(model, dense);
        const auto physical = batch(a, syn, 1), oracle = batch(b, syn, 1);
        expect(physical.bits == oracle.bits && physical.routes == oracle.routes, "window sparse/dense physical rows and routes");
        expect(a.counters().feedback_visits > 0, "window install reaches consuming visits");
        const auto logical = batch(a, syn, 1, true), logical_oracle = batch(b, syn, 1, true);
        expect(logical.bits == logical_oracle.bits && logical.routes == logical_oracle.routes &&
                    logical.routes == physical.routes, "window sparse/dense logical rows and routes");
        for (std::size_t shot = 0; shot < syn.size(); ++shot) {
            const auto first = physical.bits.begin() + static_cast<std::ptrdiff_t>(shot * in.probabilities.size());
            const std::vector<std::uint8_t> row(first, first + static_cast<std::ptrdiff_t>(in.probabilities.size()));
            if (static_cast<SectorRoute>(physical.routes[shot]) != SectorRoute::Unresolved)
                expect(syndrome_of(in, row) == syn[shot], "window install proves the local syndrome");
            std::vector<std::uint8_t> projected(static_cast<std::size_t>(in.observable_count));
            for (std::size_t j = 0; j < row.size(); ++j)
                for (int k = in.parent_obs_ptr[j]; k < in.parent_obs_ptr[j + 1]; ++k)
                    projected[static_cast<std::size_t>(in.parent_obs_ind[static_cast<std::size_t>(k)])] ^= row[j];
            expect(std::equal(projected.begin(), projected.end(),
                               logical.bits.begin() + static_cast<std::ptrdiff_t>(shot * projected.size())),
                    "window install logical row projects its physical correction");
        }
    }
}

void check_window_inputs() {
    int count = 0;
    std::cin >> count;
    expect(count > 0, "window install receives local models");
    for (int index = 0; index < count; ++index) {
        int detectors = 0, observables = 0, support = -1, parents = 0;
        std::cin >> detectors >> observables >> support >> parents;
        std::vector<std::uint8_t> labels(static_cast<std::size_t>(detectors));
        for (auto& label : labels) { int value = 0; std::cin >> value; label = static_cast<std::uint8_t>(value); }
        std::vector<Fault> faults(static_cast<std::size_t>(parents));
        for (auto& fault : faults) {
            int size = 0;
            std::cin >> fault.p >> size;
            fault.dets.resize(static_cast<std::size_t>(size));
            for (auto& row : fault.dets) std::cin >> row;
            std::cin >> size;
            fault.obs.resize(static_cast<std::size_t>(size));
            for (auto& row : fault.obs) std::cin >> row;
        }
        if (!std::cin) throw std::runtime_error("incomplete window parent records");
        auto in = make_input(faults, labels, observables);
        in.logical_sector = support;
        check_window_install<float>(in);
        check_window_install<double>(in);
    }
    std::cout << "window install models=" << count << '\n';
}

// ---- 2, 3: inert seam and per-rule tables ---------------------------------

template <typename T>
void check_same(const std::shared_ptr<const SectorModel>& model, const SectorOptions<T>& a, const SectorOptions<T>& b,
                const std::vector<std::vector<std::uint8_t>>& syn, const std::string& tag) {
    SectorDecoder<T> da(model, a), db(model, b);
    const auto x = batch(da, syn, 1), y = batch(db, syn, 1);
    expect(x.bits == y.bits && x.routes == y.routes, tag);
}

template <typename T>
void check_seam() {
    std::mt19937_64 rng(7202);
    int weights_differ = 0;
    for (int trial = 0; trial < 6; ++trial) {
        const auto in = random_model(rng, 12 + 2 * trial, 30 + 6 * trial);
        const auto model = compile<T>(in);
        const auto syn = samples(in, rng, 40, 2.0);
        for (const auto rule : {SectorInterfaceRule::Exact, SectorInterfaceRule::MinSum})
            for (const bool warm : {true, false})
                for (const int paths : {1, 3}) {
                    SectorOptions<T> o;
                    o.interface_rule = rule;
                    o.warm = warm;
                    o.paths = paths;
                    o.stop_at_first_valid_path = false;
                    auto r = o;
                    r.path_exchanges.assign(static_cast<std::size_t>(paths), {o.prior_policy, rule, warm, 0.75});
                    check_same(model, o, r, syn, "records equal to the scalar fields are inert");
                    // Per-rule tables: exact-configured, every record min-sum.
                    if (rule == SectorInterfaceRule::MinSum) {
                        auto e = r;
                        e.interface_rule = SectorInterfaceRule::Exact;
                        check_same(model, o, e, syn, "an exact-configured decoder runs min-sum records");
                    }
                }
        // A record's warm and weight are the path's: records against the scalar fields they replace.
        SectorOptions<T> cold;
        cold.paths = 3;
        cold.stop_at_first_valid_path = false;
        cold.warm = false;
        auto cold_records = cold;
        cold_records.warm = true;
        cold_records.path_exchanges.assign(3, {SectorPriorPolicy::Feedback, SectorInterfaceRule::Exact, false, 0.75});
        check_same(model, cold, cold_records, syn, "a record's warm = False is the path's");
        auto h = hard_options<T>(3);
        auto hr = h;
        hr.path_exchanges.assign(3, {SectorPriorPolicy::HardReweight, SectorInterfaceRule::Exact, true, 0.75});
        check_same(model, h, hr, syn, "hard records equal to the scalar fields are inert");
        auto half = h;
        half.hard_reweight_weight = 0.5;
        auto half_records = hr;
        for (auto& e : half_records.path_exchanges) e.hard_reweight_weight = 0.5;
        check_same(model, half, half_records, syn, "a record's weight is the path's");
        auto full = h;
        full.hard_reweight_weight = 1.0;
        SectorDecoder<T> d75(model, h), d100(model, full);
        weights_differ += batch(d75, syn, 1).bits != batch(d100, syn, 1).bits;
        auto hm = hr;
        hm.interface_rule = SectorInterfaceRule::MinSum;
        hm.prior_policy = SectorPriorPolicy::Feedback;
        check_same(model, h, hm, syn, "a min-sum-configured decoder's hard records read the exact cycle-0 alpha0");
    }
    expect(weights_differ > 0, "the hard-reweight weight changes decodes");
}

// ---- 4: mixed cohorts path by path ----------------------------------------

template <typename T>
void check_mixed() {
    std::mt19937_64 rng(7303);
    int total = 0;
    for (int trial = 0; trial < 5; ++trial) {
        const auto in = random_model(rng, 14 + 2 * trial, 36 + 4 * trial);
        const auto model = compile<T>(in);
        const auto syn = samples(in, rng, 60, 2.0);
        SectorOptions<T> o = hard_options<T>(3);
        o.prior_policy = SectorPriorPolicy::Feedback;
        o.path_exchanges = {{SectorPriorPolicy::Feedback, SectorInterfaceRule::Exact, true, 0.75},
                            {SectorPriorPolicy::Feedback, SectorInterfaceRule::MinSum, false, 0.75},
                            {SectorPriorPolicy::HardReweight, SectorInterfaceRule::Exact, trial % 2 == 0,
                             trial % 3 == 0 ? 1.0 : 0.75}};
        SectorDecoder<T> mixed(model, o);
        std::vector<std::unique_ptr<SectorDecoder<T>>> single;
        for (int path = 0; path < 3; ++path) {
            SectorOptions<T> p = o;
            p.paths = 1;
            p.path_exchanges = {o.path_exchanges[static_cast<std::size_t>(path)]};
            p.explicit_orders = {mixed.path_order(path, 0), mixed.path_order(path, 1)};
            single.push_back(std::make_unique<SectorDecoder<T>>(model, p));
        }
        int compared = 0;
        for (const auto& s : syn) {
            if (std::find(s.begin(), s.end(), 1U) == s.end()) continue;  // no path answers a shot without a defect
            const std::vector<std::uint8_t> got = mixed.decode(s);
            const auto result = mixed.last_result();
            int best = -1;
            bool proved = false;
            std::vector<std::uint8_t> best_bits;
            double best_cost = 0.0;
            for (int path = 0; path < 3; ++path) {
                const std::vector<std::uint8_t> bits = single[static_cast<std::size_t>(path)]->decode(s);
                const auto r = single[static_cast<std::size_t>(path)]->last_result();
                if (!r.valid) continue;
                proved |= r.route != SectorRoute::SectorRepair;
                if (best < 0 || r.cost < best_cost || (r.cost == best_cost && bits < best_bits)) {
                    best = path;
                    best_bits = bits;
                    best_cost = r.cost;
                }
            }
            // A shot no path proved also competes each path's repaired checkpoint-0 state (the first-stage
            // repair), which only adds candidates: its answer is its paths' best repair or a cheaper first-stage one.
            const bool first_stage = !proved && result.valid && result.route == SectorRoute::SectorRepair && result.cycle == 0;
            if (best < 0) {
                expect(!result.valid || first_stage, "a mixed cohort proves nothing its paths do not");
                continue;
            }
            if (first_stage) {
                expect(result.cost <= best_cost, "a first-stage repair wins only on cost");
                continue;
            }
            ++compared;
            expect(result.valid && got == best_bits && result.path == best && result.cost == best_cost,
                    "the mixed cohort selects its paths' own candidates (trial " + std::to_string(trial) + ")");
        }
        total += compared;
    }
    expect(total >= 100, "mixed cohorts prove candidates (" + std::to_string(total) + ")");
}

// ---- 5: one consuming visit ------------------------------------------------

// Both sector states and both publications of a workspace (C arrays), saved and restored by value.
template <class WS> struct Saved {
    std::remove_reference_t<decltype(std::declval<WS&>().sector[0])> sector[2];
    std::remove_reference_t<decltype(std::declval<WS&>().n[0])> n[2];
    bool n_zero[2];
    explicit Saved(const WS& ws) : sector{ws.sector[0], ws.sector[1]}, n{ws.n[0], ws.n[1]},
                                   n_zero{ws.n_zero[0], ws.n_zero[1]} {}
    void restore(WS& ws) const {
        for (int s = 0; s < 2; ++s) { ws.sector[s] = sector[s]; ws.n[s] = n[s]; ws.n_zero[s] = n_zero[s]; }
    }
};

template <typename T>
void check_visit() {
    std::mt19937_64 rng(7404);
    int certified = 0, uncertified = 0, sparse_changed = 0, aux_certified = 0, reset = 0;
    for (int trial = 0; trial < 24; ++trial) {
        const auto in = random_model(rng, 16, 44);
        const auto model = compile<T>(in);
        auto o = hard_options<T>(1);
        o.passes = 5;
        o.iterations_per_pass = {1, 1, 4, 1, 4};  // one iteration leaves source rows for the auxiliary repair
        o.repair = trial % 2 ? SectorRepair::SectorLsd : SectorRepair::None;
        SectorDecoder<T> d(model, o);
        auto& ws = Access::workspace(d);
        using WS = std::remove_reference_t<decltype(ws)>;
        const int W = ws.width;
        const std::size_t Wz = static_cast<std::size_t>(W);
        const auto syn = samples(in, rng, W, 2.0);
        std::vector<const std::uint8_t*> rows;
        for (const auto& s : syn) rows.push_back(s.data());
        const std::uint32_t lanes = W >= 32 ? ~0U : (1U << W) - 1U;
        Access::load(d, ws, rows.data(), W);
        Access::bind(d, ws, 0);
        Access::visit(d, ws, 0, 0, static_cast<const T*>(nullptr), true, lanes);
        Access::visit(d, ws, 0, 1, static_cast<const T*>(nullptr), true, lanes);
        const int s = Access::passes(d).visits(0)[2].sector, source = 1 - s;
        const auto& local = model->local_graph(s);
        const auto& plan = Access::plan(d);
        const T* a0 = Access::alpha0(d, 0, s);
        // The consuming visit of sector s about to run, from the current state (restored afterwards).
        const auto check_consuming = [&](int index) {
            const Saved<WS> copy(ws);
            const std::uint64_t aux_before = ws.counters.auxiliary_repair_valid;
            Access::prior(d, ws, 0, s, lanes, false);
            const auto& from = ws.sector[source];
            // A certifying auxiliary solve stands as the source's certified row.
            const auto repaired = static_cast<std::uint64_t>(std::popcount(from.repair_attempted & from.satisfied & lanes));
            expect(ws.counters.auxiliary_repair_valid - aux_before == repaired, "auxiliary solves certify their lanes");
            aux_certified += static_cast<int>(repaired);
            for (int l = 0; l < W; ++l) {
                const bool ok = (from.satisfied >> l) & 1U;
                (ok ? certified : uncertified) += 1;
                std::vector<std::uint8_t> row(static_cast<std::size_t>(model->sector(source).columns));
                for (std::size_t a = 0; a < row.size(); ++a) row[a] = from.hard[a * Wz + static_cast<std::size_t>(l)];
                // From alpha0.
                std::vector<T> wanted(a0, a0 + local.columns);
                if (ok) {
                    const T* t = Access::targets(d, 0, source);
                    for (std::size_t a = 0; a < row.size(); ++a)
                        if (row[a])
                            for (int k = plan.rule_ptr(source)[a]; k < plan.rule_ptr(source)[a + 1]; ++k) {
                                const auto b = static_cast<std::size_t>(plan.rule_target(source)[static_cast<std::size_t>(k)]);
                                wanted[b] = std::min(wanted[b], t[k]);
                            }
                }
                bool same = true;
                for (int c = 0; c < local.columns; ++c) {
                    const auto k = static_cast<std::size_t>(c) * Wz + static_cast<std::size_t>(l);
                    same &= std::memcmp(&ws.sector[s].new_prior[k], &wanted[static_cast<std::size_t>(c)], sizeof(T)) == 0;
                    reset += index == 4 && copy.sector[s].new_prior[k] != a0[c] && wanted[static_cast<std::size_t>(c)] == a0[c];
                }
                expect(same, std::string("installed prior at visit ") + std::to_string(index) + ": " +
                              (ok ? "the certified row's update" : "alpha0 bit for bit"));
            }
            // The visit ignores the publications: poison them and the source pointer.
            copy.restore(ws);
            for (auto& n : ws.n) std::fill(n.begin(), n.end(), T(1e9));
            ws.n_zero[0] = ws.n_zero[1] = false;
            std::vector<T> poison(copy.n[0].size(), T(-7));
            Access::visit(d, ws, 0, index, poison.data(), true, lanes);
            const auto after_poison = ws.sector[s].posterior;
            const auto after_poison_messages = ws.sector[s].messages;
            copy.restore(ws);
            Access::visit(d, ws, 0, index, copy.n[source].data(), true, lanes);
            expect(after_poison == ws.sector[s].posterior && after_poison_messages == ws.sector[s].messages,
                    "a hard visit reads no publication");
            // Sparse against dense: the same prior; the changed columns' posteriors take the dense fold's bits.
            copy.restore(ws);
            const auto before = ws.sector[s].posterior;
            const auto old_prior = ws.sector[s].new_prior;
            Access::prior(d, ws, 0, s, lanes, true);
            const auto sparse_post = ws.sector[s].posterior, sparse_prior = ws.sector[s].new_prior;
            copy.restore(ws);
            Access::prior(d, ws, 0, s, lanes, false);
            Access::dense_install(d, ws, s);
            expect(sparse_prior == ws.sector[s].new_prior, "sparse and dense install the same prior");
            bool sparse_ok = true;
            for (std::size_t k = 0; k < before.size(); ++k) {
                const bool changed = std::memcmp(&old_prior[k], &sparse_prior[k], sizeof(T)) != 0;
                sparse_changed += changed;
                sparse_ok &= changed ? std::memcmp(&sparse_post[k], &ws.sector[s].posterior[k], sizeof(T)) == 0
                                     : std::memcmp(&sparse_post[k], &before[k], sizeof(T)) == 0;
            }
            expect(sparse_ok, "the sparse install refolds exactly the changed columns");
            copy.restore(ws);
        };
        check_consuming(2);
        Access::visit(d, ws, 0, 2, ws.n[source].data(), true, lanes);
        Access::visit(d, ws, 0, 3, ws.n[s].data(), true, lanes);
        check_consuming(4);
    }
    expect(certified > 0 && uncertified > 0 && sparse_changed > 0 && aux_certified > 0 && reset > 0,
            "visits see certified (some by an auxiliary solve), uncertified, changed and reset lanes (" +
                std::to_string(certified) + ", " + std::to_string(aux_certified) + ", " + std::to_string(uncertified) +
                ", " + std::to_string(sparse_changed) + ", " + std::to_string(reset) + ")");
}

// ---- 6: routes and counters --------------------------------------------------

// The batch of a hard cohort on one worker, returned: four workers, lane width one, and single shots in turn and on the
// path team give the same, and a valid answer proves the original syndrome. One path alone publishes no interface.
template <typename T>
auto check_one_answer(const SectorModelInput& in, const auto& model, const SectorOptions<T>& o, SectorDecoder<T>& tiled,
                      const auto& syn, const std::string& tag) {
    const auto ref = batch(tiled, syn, 1);
    if (o.paths == 1) expect(tiled.counters().interface_group_publications == 0, "a hard cohort publishes nothing" + tag);
    const auto threads = batch(tiled, syn, 4);
    expect(ref.bits == threads.bits && ref.routes == threads.routes, "tiles: one worker and four" + tag);
    auto narrow = o;
    narrow.force_lane_width = 1;
    SectorDecoder<T> scalar(model, narrow);
    const auto one = batch(scalar, syn, 1);
    expect(ref.bits == one.bits && ref.routes == one.routes, "lane width one and the selected width" + tag);
    SectorDecoder<T> shot(model, o);
    const std::size_t width = static_cast<std::size_t>(model->input_parent_count());
    for (std::size_t i = 0; i < syn.size(); ++i) {
        const std::vector<std::uint8_t> a = shot.decode(syn[i], 1);
        const std::vector<std::uint8_t> b = shot.decode(syn[i], 4);
        const std::vector<std::uint8_t> r(ref.bits.begin() + static_cast<std::ptrdiff_t>(i * width),
                                          ref.bits.begin() + static_cast<std::ptrdiff_t>((i + 1) * width));
        expect(a == r && b == r, "single shot, sequential and path team, equals the batch" + tag);
        if (static_cast<SectorRoute>(ref.routes[i]) != SectorRoute::Unresolved)
            expect(syndrome_of(in, r) == syn[i], "a valid answer proves the original syndrome" + tag);
    }
    return ref;
}

template <typename T>
void check_routes() {
    std::mt19937_64 rng(7505);
    std::uint64_t aux = 0, aux_valid = 0;
    int differ = 0;
    for (int trial = 0; trial < 4; ++trial) {
        const auto in = random_model(rng, 18 + 2 * trial, 48 + 6 * trial);
        const auto model = compile<T>(in);
        const auto syn = samples(in, rng, 70, 2.0);
        for (const int paths : {1, 8}) {
            auto o = hard_options<T>(paths);
            o.stop_at_first_valid_path = paths > 1 && trial % 2 == 0;  // row repair on the path team too
            o.warm = trial % 2 == 0;
            if (paths > 1)
                for (int path = 0; path < paths; ++path)
                    o.path_exchanges.push_back(path % 2 ? SectorPathExchange{SectorPriorPolicy::Feedback,
                                                                             SectorInterfaceRule::Exact, true, 0.75}
                                                        : SectorPathExchange{SectorPriorPolicy::HardReweight,
                                                                             SectorInterfaceRule::Exact, path % 4 == 0,
                                                                             path == 2 ? 0.5 : 0.75});
            SectorDecoder<T> tiled(model, o);
            const auto ref = check_one_answer(in, model, o, tiled, syn, "");
            aux += tiled.counters().auxiliary_repairs;
            aux_valid += tiled.counters().auxiliary_repair_valid;
            SectorOptions<T> soft = o;
            soft.prior_policy = SectorPriorPolicy::Feedback;
            soft.path_exchanges.clear();
            SectorDecoder<T> sd(model, soft);
            differ += batch(sd, syn, 1).bits != ref.bits;
        }
    }
    expect(aux > 0 && aux_valid > 0 && aux_valid <= aux, "auxiliary repairs are reached and counted");
    expect(differ > 0, "hard and soft decoders differ");
}

// Integer local state on hard paths: each format alone and under a soft integer path of the same format. The
// reweighted prior is quantised by the install; a hard path reads no code interface, so a soft path's code
// publication left in the workspace is never read. Tiles, lane widths, workers and single shots agree, and a
// valid answer proves the original syndrome.
template <typename T>
void check_integer_hard() {
    std::mt19937_64 rng(7531);
    std::ptrdiff_t decoded = 0;
    for (const auto precision : {SerialEnsembleMessagePrecision::Int16, SerialEnsembleMessagePrecision::Int8}) {
        for (int trial = 0; trial < 4; ++trial) {
            const auto in = random_model(rng, 18 + 2 * trial, 48 + 6 * trial);
            const auto model = compile<T>(in);
            const auto syn = samples(in, rng, 70, 2.0);
            for (const int paths : {1, 8}) {
                auto o = hard_options<T>(paths);
                o.message_precision = precision;
                o.warm = trial % 2 == 0;
                o.hard_reweight_dense_install = false;
                if (paths > 1) {
                    o.prior_policy = SectorPriorPolicy::Feedback;
                    for (int path = 0; path < paths; ++path)
                        o.path_exchanges.push_back(path % 2
                            ? SectorPathExchange{SectorPriorPolicy::Feedback, SectorInterfaceRule::Exact, o.warm, 0.75}
                            : SectorPathExchange{SectorPriorPolicy::HardReweight, SectorInterfaceRule::Exact,
                                                 path % 4 == 0, path == 2 ? 0.5 : 0.75});
                }
                const std::string tag = std::string(precision == SerialEnsembleMessagePrecision::Int16 ? "i16" : "i8") +
                    " paths " + std::to_string(paths) + " trial " + std::to_string(trial);
                SectorDecoder<T> tiled(model, o);
                {
                    auto& ws = Access::workspace(tiled);
                    Access::bind(tiled, ws, 0);
                    expect(ws.hard && ws.code == nullptr && ws.code16 == nullptr,
                            "an integer hard path reads no code interface " + tag);
                }
                const auto ref = check_one_answer(in, model, o, tiled, syn, " " + tag);
                decoded += std::count_if(ref.routes.begin(), ref.routes.end(), [](auto route) {
                    return static_cast<SectorRoute>(route) != SectorRoute::Unresolved;
                });
            }
        }
    }
    expect(decoded > 0, "integer hard paths resolve shots");
}

// ---- 11: the int16 delta install ---------------------------------------------

// A ring of mixed parents (two detectors in each sector, rows of degree two) whose colour waves fill the int16
// node table, so a horizontal width-one visit runs the node-lane body.
SectorModelInput ring_model(int rows) {
    std::vector<Fault> faults;
    std::vector<std::uint8_t> sector;
    for (int r = 0; r < 2 * rows; ++r) sector.push_back(static_cast<std::uint8_t>(r & 1));
    for (int c = 0; c < rows; ++c)
        faults.push_back({0.01 + 0.001 * (c % 11), {2 * c, 2 * ((c + 1) % rows), 2 * c + 1, 2 * ((c + 1) % rows) + 1}, {}});
    return make_input(faults, sector, 0);
}

struct DeltaCounts { int delta_visits = 0, lowered = 0, tiles = 0, node_visits = 0; };

// Delta and dense decoders of the same options run the same visits of a five-pass plan on the same tile (the
// tiled workspace, or the single-shot one that runs node lanes) and must leave the same state after each.
template <typename T>
void delta_arm(const SectorModelInput& in, SectorOptions<T> o, bool single, std::mt19937_64& rng, DeltaCounts& n,
               const std::string& name) {
    const auto model = compile<T>(in);
    o.message_precision = SerialEnsembleMessagePrecision::Int16;
    o.passes = 5;
    o.iterations_per_pass = {1, 1, 4, 1, 4};  // one iteration leaves some source rows unproven
    auto dense_options = o;
    dense_options.hard_reweight_dense_install = true;
    SectorDecoder<T> sparse(model, o), dense(model, dense_options);
    auto& a = single ? Access::single(sparse) : Access::workspace(sparse);
    auto& b = single ? Access::single(dense) : Access::workspace(dense);
    const std::string tag = " " + name + " width " + std::to_string(a.width);
    // A tile leaves its last lane empty (inactive in every iteration, installed by every install).
    const int shots = a.width > 1 ? a.width - 1 : 1;
    const std::uint32_t lanes = (1U << shots) - 1U;
    const auto W = static_cast<std::size_t>(a.width);
    for (int tile = 0; tile < 24; ++tile) {
        const auto syn = samples(in, rng, shots, 2.0);
        std::vector<const std::uint8_t*> rows;
        for (const auto& shot : syn) rows.push_back(shot.data());
        Access::load(sparse, a, rows.data(), shots);
        Access::load(dense, b, rows.data(), shots);
        Access::bind(sparse, a, 0);
        Access::bind(dense, b, 0);
        expect(a.sector[0].i16.prior_headroom && a.sector[1].i16.prior_headroom, "the initial codes leave headroom" + tag);
        for (int index = 0; index < 5; ++index) {
            const auto& v = Access::passes(sparse).visits(0)[static_cast<std::size_t>(index)];
            const auto& state = a.sector[v.sector].i16;
            n.delta_visits += !v.marginal && state.installed_prior == state.initial_prior;
            Access::visit(sparse, a, 0, index, static_cast<const T*>(nullptr), true, lanes);
            Access::visit(dense, b, 0, index, static_cast<const T*>(nullptr), true, lanes);
            const auto& x = a.sector[v.sector];
            const auto& y = b.sector[v.sector];
            expect(x.i16.posterior == y.i16.posterior && x.i16.messages == y.i16.messages &&
                        x.i16.message_layout == y.i16.message_layout && x.new_prior == y.new_prior,
                    "delta and dense installs leave the same state at visit " + std::to_string(index) + tag);
            n.tiles += W > 1;
            n.node_visits += !v.marginal && x.i16.message_layout >= 0;
            const T* a0 = Access::alpha0(sparse, 0, v.sector);
            if (!v.marginal)
                for (int c = 0; c < model->local_graph(v.sector).columns; ++c)
                    for (std::size_t l = 0; l < W; ++l)
                        n.lowered += x.new_prior[static_cast<std::size_t>(c) * W + l] != a0[c];
        }
    }
}

template <typename T>
void check_integer_delta() {
    std::mt19937_64 rng(7621);
    DeltaCounts n;
    for (int trial = 0; trial < 4; ++trial) {
        const auto in = random_model(rng, 18 + 2 * trial, 48 + 6 * trial);
        auto o = hard_options<T>(1);
        o.force_lane_width = trial % 2 ? 1 : 0;  // width one and the selected tile width
        const std::string tag = "trial " + std::to_string(trial);
        delta_arm(in, o, false, rng, n, tag);
        o.axis = SectorAxis::Vertical;
        delta_arm(in, o, false, rng, n, tag + " vertical");
    }
    // The node-lane body: a horizontal layered int16 path at width one on the single-shot workspace.
    auto o = hard_options<T>(1);
    o.layered = true;
    if constexpr (std::is_same_v<T, float>) o.node_lane_mode = SectorNodeLaneMode::Force;
    DeltaCounts node;
    delta_arm(ring_model(64), o, true, rng, node, "ring node lanes");
    const auto isa = sector_simd::select_sector_single_kernels_f32(runtime::CpuSimdBackend::Avx512).isa;
    if (std::is_same_v<T, float> && (isa == runtime::CpuSimdBackend::Avx512 || isa == runtime::CpuSimdBackend::Avx2) &&
        ensemble_simd::horizontal_node_lane_i16_compiled() && ensemble_simd::horizontal_node_lane_i16_runtime_available())
        expect(node.node_visits > 0 && node.delta_visits > 0 && node.lowered > 0,
                "the ring's consuming visits take the delta on node lanes (" + std::to_string(node.node_visits) + ", " +
                    std::to_string(node.delta_visits) + ", " + std::to_string(node.lowered) + ")");
    // Tiles run wherever the build and the cap select a width above one (none under the scalar cap).
    expect(n.delta_visits > 0 && n.lowered > 0,
            "consuming visits take the delta and lower priors (" + std::to_string(n.delta_visits) + ", " +
                std::to_string(n.lowered) + "; tile visits " + std::to_string(n.tiles) + ")");
}

// ---- 7: logical-sector proof ------------------------------------------------

// A hard path's initial visit marks the sector's publication zero whatever a soft path left in the buffer: every
// reader honours the mark, so the buffer needs no clear.
template <typename T>
void check_publication_clear() {
    std::mt19937_64 rng(7411);
    const auto in = random_model(rng, 16, 44);
    const auto model = compile<T>(in);
    SectorOptions<T> o = hard_options<T>(2);
    o.warm = false;
    o.prior_policy = SectorPriorPolicy::Feedback;
    o.path_exchanges = {{SectorPriorPolicy::Feedback, SectorInterfaceRule::Exact, false, 0.75},
                        {SectorPriorPolicy::HardReweight, SectorInterfaceRule::Exact, false, 0.75}};
    SectorDecoder<T> d(model, o);
    auto& ws = Access::workspace(d);
    const int W = ws.width;
    const auto syn = samples(in, rng, W, 2.0);
    std::vector<const std::uint8_t*> rows;
    for (const auto& s : syn) rows.push_back(s.data());
    const std::uint32_t lanes = W >= 32 ? ~0U : (1U << W) - 1U;
    Access::load(d, ws, rows.data(), W);
    const int s = Access::passes(d).visits(0)[0].sector;
    Access::bind(d, ws, 0);
    Access::visit(d, ws, 0, 0, static_cast<const T*>(nullptr), false, lanes);
    const bool published = std::any_of(ws.n[s].begin(), ws.n[s].end(), [](T v) { return v != T(0); });
    expect(published && !ws.n_zero[s], "a soft initial visit publishes and marks the publication written");
    Access::bind(d, ws, 1);
    Access::visit(d, ws, 1, 0, static_cast<const T*>(nullptr), false, lanes);
    expect(ws.n_zero[s], "a hard initial visit marks the soft publication zero");
}

// Two threads running a soft, then a hard, then a hard path, each path's initial visits side by side: a visit of the
// second thread hands its publication over with its written flag, so a hard path ends with both sectors marked zero.
template <typename T>
void check_split_flags() {
    std::mt19937_64 rng(7412);
    const auto in = random_model(rng, 16, 44);
    const auto model = compile<T>(in);
    SectorOptions<T> o = hard_options<T>(3);
    o.warm = false;
    o.prior_policy = SectorPriorPolicy::Feedback;
    const SectorPathExchange soft{SectorPriorPolicy::Feedback, SectorInterfaceRule::Exact, false, 0.75},
        hard{SectorPriorPolicy::HardReweight, SectorInterfaceRule::Exact, false, 0.75};
    o.path_exchanges = {soft, hard, hard};
    SectorDecoder<T> d(model, o);
    auto& ws = Access::single(d);
    auto& hs = Access::single(d, 1);
    auto parts = Access::parts(d);
    bool held = true, published = false;
    std::atomic<bool> stop{false};
    std::thread helper([&] {
        while (!stop.load(std::memory_order_relaxed))
            if (std::none_of(parts.begin(), parts.end(), [](auto& p) { return p.visits.help(1); })) std::this_thread::yield();
    });
    for (const auto& syndrome : samples(in, rng, 8, 2.0)) {
        const std::uint8_t* row = syndrome.data();
        Access::load(d, ws, &row, 1);
        Access::load(d, hs, &row, 1);
        for (int path = 0; path < 3; ++path) {
            Access::shared_path(d, ws, path, parts.data());
            held &= path == 0 || (ws.n_zero[0] && ws.n_zero[1]);
            for (int s = 0; s < 2 && path == 0; ++s) published |= !ws.n_zero[s];
        }
    }
    stop.store(true, std::memory_order_relaxed);
    helper.join();
    expect(published, "the soft path's pair publishes");
    expect(held, "after every hard path run as a pair, both sectors are marked zero on the first thread");
}

// A hard visit publishes nothing and so exports no evidence: the plane keeps its bytes. Capped state is finite by
// construction and runs no check; under a cap the certificate cannot clear, a non-finite posterior still refuses.
template <typename T>
void check_hard_evidence() {
    std::mt19937_64 rng(7409);
    const auto in = random_model(rng, 16, 44);
    const auto model = compile<T>(in);
    auto o = hard_options<T>(1);
    o.warm = true;
    SectorDecoder<T> d(model, o);
    auto& ws = Access::workspace(d);
    const int W = ws.width;
    const auto syn = samples(in, rng, W, 2.0);
    std::vector<const std::uint8_t*> rows;
    for (const auto& s : syn) rows.push_back(s.data());
    const std::uint32_t lanes = W >= 32 ? ~0U : (1U << W) - 1U;
    Access::load(d, ws, rows.data(), W);
    Access::bind(d, ws, 0);
    bool kept = true;
    for (int index = 0; index < 3; ++index) {
        const int s = Access::passes(d).visits(0)[static_cast<std::size_t>(index)].sector;
        std::fill(ws.sector[s].evidence.begin(), ws.sector[s].evidence.end(), T(-123));
        Access::visit(d, ws, 0, index, static_cast<const T*>(nullptr), true, lanes);
        kept &= std::all_of(ws.sector[s].evidence.begin(), ws.sector[s].evidence.end(), [](T v) { return v == T(-123); });
    }
    expect(kept, "a hard visit leaves the evidence plane untouched");
    expect(Access::finite_by_construction(d), "a capped float state is finite by construction");
    // A warm consuming visit folds its stored messages into the prior: a NaN message makes the posterior NaN.
    auto wide = o;
    wide.llr_cap = std::numeric_limits<T>::max() / T(8);
    SectorDecoder<T> u(model, wide);
    expect(!Access::finite_by_construction(u), "a cap near the type's largest value is not certified");
    auto& wu = Access::workspace(u);
    Access::load(u, wu, rows.data(), W);
    Access::bind(u, wu, 0);
    for (int index = 0; index < 2; ++index) Access::visit(u, wu, 0, index, static_cast<const T*>(nullptr), true, lanes);
    const int s = Access::passes(u).visits(0)[2].sector;
    wu.sector[s].messages[0] = std::numeric_limits<T>::quiet_NaN();
    expect_refusal([&] { Access::visit(u, wu, 0, 2, static_cast<const T*>(nullptr), true, lanes); }, "non-finite posterior");
}

void check_logical_sector() {
    std::mt19937_64 rng(7606);
    int decoded = 0, valid = 0;
    for (int trial = 0; trial < 4; ++trial) {
        auto in = random_model(rng, 16, 40);
        // One observable on every parent sharing parent 0's X projection: it factors through X.
        const auto probe = compile<float>(in);
        const int group = probe->group_of(0)[0];
        if (group < 0) continue;
        in.observable_count = 1;
        in.parent_obs_ind.clear();
        in.parent_obs_ptr.assign(1, 0);
        for (int j = 0; j < static_cast<int>(in.probabilities.size()); ++j) {
            if (probe->group_of(0)[static_cast<std::size_t>(j)] == group) in.parent_obs_ind.push_back(0);
            in.parent_obs_ptr.push_back(static_cast<int>(in.parent_obs_ind.size()));
        }
        const auto model = compile<float>(in);
        auto o = hard_options<float>(4);
        o.proof = SectorProof::LogicalSector;
        if (SectorPassPlan::algebraic_support(*model).inferred() < 0) continue;  // the draw factors through both
        SectorDecoder<float> d(model, o), team(model, o);
        const auto syn = samples(in, rng, 40, 2.0);
        const auto ref = batch(d, syn, 1, true);
        expect(ref.bits == batch(d, syn, 4, true).bits, "logical batches, one worker and four");
        for (std::size_t i = 0; i < syn.size(); ++i) {
            const std::vector<std::uint8_t> a = team.decode_logical(syn[i], 4);
            expect(a.size() == 1 && a[0] == ref.bits[i], "logical single shot on the path team equals the batch");
            ++decoded;
            valid += static_cast<SectorRoute>(ref.routes[i]) != SectorRoute::Unresolved;
        }
    }
    expect(decoded > 0 && valid > 0, "logical-sector hard cohorts decode");
}

// ---- 9: the unchanged-candidate skip ------------------------------------------

// One hard path run checkpoint by checkpoint twice on the same tile: once as run_path runs it (each checkpoint
// remembers the one before), once with bind_path clearing that memory before every checkpoint, which evaluates
// every candidate afresh. Both orders put the change between checkpoints in a different sector (X first: X; Z
// first: Z), so a lane whose decisions changed only in the X sector and one whose decisions changed only in the
// Z sector both occur; each must be lifted again, while a lane unchanged in both is not.
template <typename T>
void check_unchanged_candidates() {
    std::mt19937_64 rng(7613);
    int only[2] = {0, 0}, unchanged = 0;
    for (int trial = 0; trial < 6; ++trial) {
        const auto in = random_model(rng, 18 + 2 * trial, 46 + 6 * trial);
        const auto model = compile<T>(in);
        for (const SectorDirection direction : {SectorDirection::XFirst, SectorDirection::ZFirst}) {
            auto o = hard_options<T>(1);
            o.direction = direction;
            o.passes = 5;
            o.iterations_per_pass = {1, 3, 3, 3, 3};
            o.stop_at_first_valid = false;
            o.warm = false;
            SectorDecoder<T> d(model, o);
            auto& ws = Access::workspace(d);
            const int W = ws.width;
            const std::uint32_t lanes = W >= 32 ? ~0U : (1U << W) - 1U;
            const auto& visits = Access::passes(d).visits(0);
            for (int tile = 0; tile < 12; ++tile) {
                const auto syn = samples(in, rng, W, 2.0);
                std::vector<const std::uint8_t*> rows;
                for (const auto& r : syn) rows.push_back(r.data());
                struct Run {
                    std::vector<std::uint32_t> newly;
                    std::vector<std::vector<int>> parents;
                    std::vector<std::uint8_t> valid, route;
                    std::vector<double> cost;
                    std::vector<int> cycle;
                    std::uint64_t proven = 0, repaired = 0;
                };
                const auto run = [&](bool fresh) {
                    Run out;
                    Access::load(d, ws, rows.data(), W);
                    Access::bind(d, ws, 0);
                    ws.counters.reset();
                    for (std::size_t v = 0; v < visits.size(); ++v) {
                        const int s = visits[v].sector;
                        Access::visit(d, ws, 0, static_cast<int>(v), ws.n[1 - s].data(), false, lanes);
                        if (visits[v].checkpoint < 0) continue;
                        if (fresh) Access::bind(d, ws, 0);
                        const auto before = std::to_array(ws.memo_hard);
                        const bool remembered = ws.memo_valid;
                        const std::uint32_t lifted = ws.memo_lifted;
                        out.newly.push_back(Access::evaluate(d, ws, 0, visits[v].checkpoint, lanes));
                        if (fresh || !remembered || !lifted || !ws.sector[0].hard_valid || !ws.sector[1].hard_valid)
                            continue;
                        // Which sectors' decisions moved, per lane the previous checkpoint lifted.
                        for (int l = 0; l < W; ++l) {
                            if (!((lifted >> l) & 1U)) continue;
                            bool same[2] = {true, true};
                            for (int t = 0; t < 2; ++t)
                                for (int a = 0; a < model->sector(t).columns; ++a) {
                                    const std::size_t i = static_cast<std::size_t>(a) * static_cast<std::size_t>(W) +
                                                          static_cast<std::size_t>(l);
                                    same[t] &= i >= before[t].size() || ws.sector[t].hard[i] == before[t][i];
                                }
                            if (same[0] && same[1]) ++unchanged;
                            else if (same[0] != same[1]) ++only[same[0] ? 1 : 0];
                        }
                    }
                    for (int l = 0; l < W; ++l) {
                        const auto parents = ws.best_support[static_cast<std::size_t>(l)].parents();
                        out.parents.emplace_back(parents.begin(), parents.end());
                    }
                    out.valid.assign(ws.best_valid.begin(), ws.best_valid.begin() + W);
                    out.route.assign(ws.best_route.begin(), ws.best_route.begin() + W);
                    out.cost.assign(ws.best_cost.begin(), ws.best_cost.begin() + W);
                    out.cycle.assign(ws.best_cycle.begin(), ws.best_cycle.begin() + W);
                    out.proven = ws.counters.candidates_proven;
                    out.repaired = ws.counters.sector_repair_valid;
                    return out;
                };
                const Run kept = run(false), fresh = run(true);
                expect(kept.newly == fresh.newly && kept.parents == fresh.parents && kept.valid == fresh.valid &&
                            kept.route == fresh.route && kept.cost == fresh.cost && kept.cycle == fresh.cycle &&
                            kept.proven == fresh.proven && kept.repaired == fresh.repaired,
                        "a hard path's checkpoints in a row decide, count and offer what fresh checkpoints do");
            }
        }
    }
    expect(only[0] > 0 && only[1] > 0 && unchanged > 0,
            "the skip is exercised: lanes changed only in X (" + std::to_string(only[0]) + "), only in Z (" +
                std::to_string(only[1]) + ") and in neither (" + std::to_string(unchanged) + ")");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "window-models") {
        check_window_inputs();
    } else {
        if (argc != 1) throw std::runtime_error("expected no argument or window-models");
        check_refusals();
        check_window_model();
        check_seam<float>();
        check_seam<double>();
        check_mixed<float>();
        check_mixed<double>();
        check_visit<float>();
        check_visit<double>();
        check_routes<float>();
        check_routes<double>();
        check_integer_hard<float>();
        check_integer_hard<double>();
        check_integer_delta<float>();
        check_integer_delta<double>();
        check_logical_sector();
        check_hard_evidence<float>();
        check_hard_evidence<double>();
        check_publication_clear<float>();
        check_publication_clear<double>();
        check_split_flags<float>();
        check_split_flags<double>();
        check_unchanged_candidates<float>();
        check_unchanged_candidates<double>();
    }
    return finish();
}
