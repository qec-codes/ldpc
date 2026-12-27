// The group price of a repair, on random models whose observable follows from sector 0, and the team of workers that runs the
// paths of one shot.
//
// Reference: a shot that no path's BP proves publishes the candidate of least price, which is worked out here from the
// marginal visits of the soft paths. Whatever the width of the team, the worker of each path, the OpenMP environment, the
// affinity or a failure before it, a call publishes the bytes, the record and the number of repairs of one worker.
#define LDPC_SECTOR_SPLIT_TESTING 1
#define LDPC_PERSISTENT_TEAM_TESTING 1
#include "support/check.hpp"
#include "support/sector_model_input.hpp"

#include "ldpc/runtime/cpu_topology.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__linux__)
#include <sched.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace ldpc::sector_detail {
// The decoder's friend for tests: its one-shot workspace, the marginal visits of a path and the workers of its team.
struct HardReweightAccess {
    template <typename T> using Decoder = SectorDecoder<T>;
    template <typename T> static typename Decoder<T>::Workspace& single(Decoder<T>& d) { return d.single_workspace(0); }
    template <typename T> static bool stage_ownership(const Decoder<T>& d) {
        const auto* shared = d.single_workspaces_.front()->stages.get();
        if (!shared) return false;
        for (const auto& w : d.single_workspaces_) if (w->stages.get() != shared) return false;
        for (const auto* pool : {&d.workspaces_, &d.narrow_workspaces_, &d.whole_workspaces_}) {
            for (const auto& w : *pool)
                if (!w->stages || w->stages.use_count() != 1) return false;
        }
        return true;
    }
    template <typename T>
    static bool stored_input(Decoder<T>& d, typename Decoder<T>::Workspace& ref,
                             const typename Decoder<T>::Workspace& ws, std::size_t path) {
        if (ws.stage0_satisfied[0][path]) return true;
        const auto columns = static_cast<std::size_t>(d.model().local_graph(0).columns);
        if (ws.stages->input16[0].size() < (path + 1) * columns) return false;
        for (std::size_t c = 0; c < columns; ++c) {
            const auto code = ws.stages->input16[0][path * columns + c];
            if (ref.sector[0].i16.quantization.template dequantize<T>(code) !=
                d.repair_input(ref, 0, static_cast<int>(c), 0)) return false;
        }
        return true;
    }
    // The messages that the saved row of `path` gives the prices of sector 0, by edge.
    template <typename T>
    static std::vector<double> price_messages(const Decoder<T>& d, const typename Decoder<T>::Workspace& ws, std::size_t path) {
        const auto& first = d.model().sector(0).group_parent_ptr;
        std::vector<double> messages(static_cast<std::size_t>(first.back()), 0.0);
        for (std::size_t group = 0; group + 1 < first.size(); ++group)
            d.add_price_messages(*ws.stages, path, ws.stages->price_offset[path], group, messages.data() + first[group]);
        return messages;
    }
    // The worker each path of the last path-team call ran on (first-stage repair keeps the map).
    template <typename T> static std::vector<int> path_workers(const Decoder<T>& d) {
        std::vector<int> workers;
        for (const auto& record : d.path_records_) workers.push_back(record.worker);
        return workers;
    }
    // A narrower team can belong to an earlier call on this thread.
    static bool persistent(int width) {
        const auto& teams = detail::calling_thread_teams();
        return std::any_of(teams.begin(), teams.end(), [width](const auto& team) { return team->width() >= width; });
    }
    // The two marginal visits of `path` on the shot `row`, and then its publication of sector `s`, by parent.
    template <typename T>
    static std::vector<double> marginal_publication(Decoder<T>& d, const std::uint8_t* row, int path, int s) {
        auto& ws = single(d);
        d.load_tile(ws, &row, 1);
        d.bind_path(ws, path);
        for (int index = 0; index < 2; ++index) {
            const auto& v = d.pass_plan_->visits(path)[static_cast<std::size_t>(index)];
            d.run_sector_visit(ws, path, v.sector, nullptr, false, true, v.iterations, 1U);
        }
        d.publish_pending(ws, s);
        d.ensure_code_rows(ws);  // a class-form publication, in parent order
        std::vector<double> out(static_cast<std::size_t>(d.model().parent_count()));
        for (std::size_t j = 0; j < out.size(); ++j) {
            const auto& st = ws.sector[s];
            out[j] = ws.code16 ? static_cast<double>(st.i16.quantization.template dequantize<T>(st.i16.code_n[j]))
                : ws.code ? static_cast<double>(st.i8.quantization.template dequantize<T>(st.i8.code_n[j]))
                : static_cast<double>(ws.n[s][j]);
        }
        return out;
    }
};
}  // namespace ldpc::sector_detail

namespace {

using namespace ldpc;
using namespace ldpc_test;
namespace seam = sector_split_seam;
using Access = sector_detail::HardReweightAccess;
using Decoder = SectorDecoder<float>;
using Bytes = std::vector<std::uint8_t>;
using Precision = SerialEnsembleMessagePrecision;

// A test hook that holds `value` until the end of its block.
template <typename T>
struct Hold {
    Hold(std::atomic<T>& hook, T value) : hook_(hook), before_(hook.exchange(value)) {}
    ~Hold() { hook_ = before_; }
    Hold(const Hold&) = delete;
    std::atomic<T>& hook_;
    T before_;
};

struct Case {
    std::shared_ptr<const SectorModel> model;
    std::vector<Bytes> shots;
};
// `negative`: some priors are above one half, and the last four shots are those that the zero correction proves.
Case random_case(std::uint64_t seed, int detectors, int parents, int shots, bool negative = false) {
    std::mt19937_64 rng(seed);
    auto in = factored_model(rng, detectors, parents, {1});
    for (std::size_t j = 5; negative && j < in.probabilities.size(); j += 23) in.probabilities[j] = 0.7;
    Case c{std::make_shared<const SectorModel>(in), samples(in, rng, shots, 1.5)};
    const auto& shift = c.model->syndrome_shift();
    if (negative) c.shots.resize(c.shots.size() + 4, Bytes(shift.begin(), shift.end()));
    return c;
}

// Formats: 0 float with hard paths between the soft ones, 1 int16, 2 int8, 3 int16 with hard paths, a fraction of its own for
// each path and the round-minimum history.
SectorOptions<float> price_options(int format, bool price = true, int paths = 4) {
    SectorOptions<float> o;
    o.paths = paths;
    o.passes = 3;
    o.iterations_per_pass = {1, 1, 2};
    o.local_check_interval = 0;
    o.stop_at_first_valid = true;
    o.stop_at_first_valid_path = false;
    o.proof = SectorProof::LogicalSector;
    o.min_sum_normalization = 0.875F;
    o.interface_rule = format % 3 == 0 ? SectorInterfaceRule::Exact : SectorInterfaceRule::MinSum;
    if (format % 3 == 0) {
        o.path_exchanges.assign(static_cast<std::size_t>(paths), SectorPathExchange{});
        for (int p = 1; p < paths; p += 2) at(o.path_exchanges, p).policy = SectorPriorPolicy::HardReweight;
    }
    if (format != 0) o.message_precision = format == 2 ? Precision::Int8 : Precision::Int16;
    if (format == 3) {
        o.path_message_frac_bits = {6, 5, 8, 7};
        o.llr_history = LlrHistoryMode::RoundMinimum;
    }
    o.ensemble_b_price = price;
    o.joint_repair = false;  // the price chooses among the repairs of the logical sector alone
    return o;
}

// What a call publishes for one shot: its logical row, or its correction, and its record. The repairs are compared apart,
// because hard paths can repair again on a team.
struct Published {
    Bytes row;
    std::tuple<SectorRoute, bool, double, int, int> record;
    std::uint64_t repairs = 0;
    bool operator==(const Published& other) const { return row == other.row && record == other.record; }
};
Published one_shot(Decoder& decoder, const Bytes& syndrome, int threads, bool logical = true) {
    const detail::SyndromeView view(syndrome.data(), syndrome.size());
    Published out{logical ? decoder.decode_logical(view, threads) : decoder.decode(view, threads), {}, 0};
    const auto& r = decoder.last_result();
    out.record = {r.route, r.valid, r.cost, r.path, r.cycle};
    out.repairs = decoder.counters().sector_repairs;
    return out;
}
Bytes rows_of(Decoder& decoder, const std::vector<Bytes>& shots, int threads, bool logical = true) {
    Bytes routes;
    return batch(decoder, shots, threads, &routes, logical);
}
Bytes row_at(const Bytes& rows, std::size_t shot, std::size_t width) {
    return Bytes(rows.begin() + static_cast<std::ptrdiff_t>(shot * width), rows.begin() + static_cast<std::ptrdiff_t>((shot + 1) * width));
}
bool any(const Bytes& row) { return std::any_of(row.begin(), row.end(), [](std::uint8_t bit) { return bit != 0; }); }

// Whether the process has `cores` physical cores, or says that the case is left out.
bool has_cores(int cores, const char* what) {
#ifdef _OPENMP
    if (runtime::hardware_worker_budget() >= cores && runtime::physical_core_budget() >= cores) return true;
    std::cout << "  " << what << ": needs " << cores << " physical cores\n";
#else
    (void)cores, (void)what;
#endif
    return false;
}

// Whether OpenMP would grant eight threads unbound, or on the eight places of a close binding: the calling thread's own
// workers run the team then.
bool plain_openmp() {
#ifdef _OPENMP
    const omp_proc_bind_t bind = omp_get_proc_bind();
    return (bind == omp_proc_bind_false ||
            ((bind == omp_proc_bind_close || bind == omp_proc_bind_true) && !runtime::TeamCorePlacement::spreads(8) &&
             runtime::bound_team_cpus().size() >= 8U)) && !omp_get_dynamic() && omp_get_thread_limit() >= 8;
#else
    return false;
#endif
}

#if defined(__linux__)
cpu_set_t affinity() {
    cpu_set_t set;
    CPU_ZERO(&set);
    sched_getaffinity(0, sizeof(set), &set);
    return set;
}
// The caller on the last `count` of the cores it has, until the end of the block. A direct reading of the budget takes the
// new mask at once, where a call uses the thread's last reading for a millisecond.
struct Narrowed {
    explicit Narrowed(std::size_t count) : before(affinity()) {
        const auto cores = runtime::team_cpus().cpus;  // the caller's own core comes first
        CPU_ZERO(&now);
        for (std::size_t k = cores.size() - std::min(count, cores.size()); k < cores.size(); ++k)
            CPU_SET(static_cast<std::size_t>(cores[k]), &now);
        set(now);
    }
    ~Narrowed() { set(before); }
    static void set(const cpu_set_t& cpus) {
        expect(sched_setaffinity(0, sizeof(cpus), &cpus) == 0, "the affinity is refused");
        (void)runtime::cpu_budget();
    }
    cpu_set_t before, now;
};
#endif

// The price of every group of sector 0, from the mean of the soft paths' publications of sector 1, which are the rows that
// each path saved.
template <typename Workspace>
std::vector<double> reference_prices(Decoder& reference, const Decoder& decoder, const Workspace& ws, const Bytes& syndrome, int format) {
    const auto options = price_options(format);
    const auto& model = reference.model();
    const auto& g = model.sector(0);
    const std::size_t edges = g.group_parent_ind.size();
    auto& own = Access::single(reference);
    std::vector<double> mean(edges, 0.0);
    int count = 0;
    for (int path = 0; path < options.paths; ++path) {
        if (!options.path_exchanges.empty() && at(options.path_exchanges, path).policy == SectorPriorPolicy::HardReweight) continue;
        if (!at(ws.stage0_saved, path)) continue;
        const auto publication = Access::marginal_publication(reference, syndrome.data(), path, 1);
        expect(format != 3 || (ws.stages->price_evidence.size() == 2 * static_cast<std::size_t>(model.sector(1).columns) && ws.stages->price_source.empty()),
               "only the two soft paths hold a price row, the evidence of the other sector's groups");
        expect(format != 3 || Access::stored_input(reference, own, ws, static_cast<std::size_t>(path)),
               "the saved codes are not the path's repair inputs");
        const auto messages = Access::price_messages(decoder, ws, static_cast<std::size_t>(path));
        bool same = true;
        for (std::size_t t = 0; t < edges; ++t) {
            const double value = at(publication, g.group_parent_ind[t]);
            same &= value == messages[t];
            mean[t] += value;
        }
        expect(same, "a soft path saved another publication");
        ++count;
    }
    std::vector<double> prices;
    for (int group = 0; group < g.columns; ++group) {
        double sum = 0.0;
        bool negative = false;
        for (int t = at(g.group_parent_ptr, group); t < at(g.group_parent_ptr, group + 1); ++t) {
            const double m = std::clamp(at(model.llr(), at(g.group_parent_ind, t)) + at(mean, t) / std::max(count, 1), -30.0, 30.0);
            negative ^= m < 0.0;
            sum += sector_detail::phi_of(std::fabs(m));
        }
        prices.push_back(negative ? -sector_detail::phi_of(sum) : sector_detail::phi_of(sum));
    }
    return prices;
}

// A shot that some path's BP proves publishes the selection without the price. Any other publishes its candidate of least
// price: the last repairs in path order, then the first ones, the first of equal prices.
void least_price(int format, Tally& seen) {
    for (int trial = 0; trial < 4; ++trial) {
        const Case c = random_case(20261106U + static_cast<unsigned>(16 * format + trial), 24 + 4 * trial, 60 + 10 * trial, 80);
        Decoder on(c.model, price_options(format)), off(c.model, price_options(format, false)), reference(c.model, price_options(format));
        const auto& g = c.model->sector(0);
        Bytes expected;
        for (const Bytes& syndrome : c.shots) {
            const Bytes row = one_shot(on, syndrome, 1).row, plain = one_shot(off, syndrome, 1).row;
            expected.insert(expected.end(), row.begin(), row.end());
            const auto& ws = Access::single(on);
            const auto as_row = [&](const auto& support) { return row_of(support.parents(), c.model->parent_count()); };
            const Bytes chosen = as_row(ws.best_support[0]), unpriced = as_row(Access::single(off).best_support[0]);
            if (ws.lanes_proved & 1U) {
                expect(row == plain && chosen == unpriced, "the price moved a shot that some path proves");
                continue;
            }
            if (!any(syndrome)) continue;
            one_shot(reference, syndrome, 1);
            const auto prices = reference_prices(reference, on, ws, syndrome, format);
            Bytes best;
            double least = 0.0;
            for (const bool first : {false, true})
                for (std::size_t path = 0; path < 4; ++path) {
                    if (first ? !ws.stage0_saved[path] || !ws.stage0_ok[path] : !ws.kept_valid[path]) continue;
                    Bytes candidate = as_row((first ? ws.stages->first : ws.stages->terminal)[path]);
                    double price = 0.0;
                    for (int group = 0; group < g.columns; ++group) {
                        int parity = 0;
                        for (int t = at(g.group_parent_ptr, group); t < at(g.group_parent_ptr, group + 1); ++t)
                            parity ^= at(candidate, at(g.group_parent_ind, t));
                        if (parity) price += at(prices, group);
                    }
                    if (best.empty() || price < least) best = std::move(candidate), least = price;
                }
            if (best.empty()) continue;
            seen("a shot without a proof");
            seen("another selection by the price", chosen != unpriced);
            seen("another logical row by the price", row != plain);
            Bytes want(static_cast<std::size_t>(c.model->observable_count()));
            c.model->project_logicals(best.data(), want.data());
            expect(best == chosen && row == want, "a candidate of higher price is published");
        }
        expect(rows_of(on, c.shots, 1) == expected && rows_of(on, c.shots, 4) == expected, "a batch has other rows");
        for (std::size_t i = 0; i < c.shots.size(); ++i)
            expect(one_shot(on, c.shots[i], 4).row == row_at(expected, i, expected.size() / c.shots.size()), "a team has another row");
        expect(Access::stage_ownership(on), "workers on different shots share saved repair rows");
    }
}

// The price changes nothing where the whole syndrome is proved. A decoder that stands for CUDA prices like the CPU's. Paths
// of int16 and int8 codes share one workspace, and each saves the row of its own format, on the vector table as on the
// scalar one.
void price_elsewhere() {
    const auto compare = [](const Case& c, const SectorOptions<float>& a, const SectorOptions<float>& b, const std::vector<int>& threads,
                            const std::string& what) {
        Decoder left(c.model, a), right(c.model, b);
        const bool logical = a.proof == SectorProof::LogicalSector;
        std::uint64_t repairs = 0;
        for (const Bytes& shot : c.shots) {
            const Published expected = one_shot(right, shot, 1, logical);
            for (const int t : threads) expect(one_shot(left, shot, t, logical) == expected, what);
            repairs += expected.repairs;
        }
        expect_ran({{"a repair in one of these cases", repairs}});
    };
    auto on = price_options(0), off = price_options(0, false);
    on.proof = off.proof = SectorProof::Syndrome;
    compare(random_case(7, 24, 60, 200), on, off, {1}, "the price acts under the proof of the whole syndrome");
    auto twin = price_options(0);
    twin.cuda_twin = true;
    compare(random_case(8, 24, 60, 200), twin, price_options(0), {1}, "a decoder that stands for CUDA prices in another way");
    auto mixed = price_options(1);
    mixed.interface_rule = SectorInterfaceRule::Exact;
    mixed.message_precision = Precision::Float;
    mixed.path_message_precisions = {Precision::Int16, Precision::Int8, Precision::Int8, Precision::Int16};
    auto scalar = mixed;
    scalar.backend_cap = runtime::CpuSimdBackend::Scalar;
    compare(random_case(9, 24, 90, 300), mixed, scalar, {1, 4}, "a cohort of two formats differs from the scalar table");
}

// A call that raises after a repair can leave the marks of its refinement: the next call counts its own shot only.
void marks_of_a_failed_call() {
    const Case c = random_case(465722, 24, 60, 1);
    auto options = price_options(1);
    options.lsd.lsd_refine = 32;
    Decoder decoder(c.model, options);
    Bytes shot(24, 0);
    shot.front() = 1;
    one_shot(decoder, shot, 1);
    const auto used = decoder.counters().lsd_refine_shots;
    for (const bool zero : {true, false}) {
        auto& ws = Access::single(decoder);
        ws.refine_lanes = ws.refine_full_lanes = 1U;
        one_shot(decoder, zero ? Bytes(24, 0) : shot, 1);
        expect(decoder.counters().lsd_refine_shots == (zero ? 0 : used) && decoder.counters().lsd_refine_arena_full_shots == 0,
               "a call counts the refinement of a failed one");
    }
}

// The team at every width, with one worker held out of the job, and after failures. The lowest of two failing workspaces is
// named, a failure of a path comes before one of the first repairs, and one inside BP frees the workers that wait for it.
void widths_and_failures(int format) {
    if (!has_cores(4, "the widths of the team")) return;
#if defined(__linux__)
    const cpu_set_t before = affinity();
#endif
    int first_repairs = 0;
    for (int trial = 0; trial < 3; ++trial) {
        const Case c = random_case(20261108U + static_cast<unsigned>(16 * format + trial), 24 + 4 * trial, 60 + 10 * trial, 80);
        Decoder decoder(c.model, price_options(format));
        std::vector<Published> expected;
        std::size_t chosen = c.shots.size();  // a shot whose first repair wins
        for (const Bytes& shot : c.shots) {
            expected.push_back(one_shot(decoder, shot, 1));
            if (std::get<0>(expected.back().record) != SectorRoute::SectorRepair || std::get<4>(expected.back().record) != 0) continue;
            ++first_repairs;
            chosen = std::min(chosen, expected.size() - 1);
        }
        for (const Bytes& shot : c.shots) one_shot(decoder, shot, 4);  // the workspaces hold earlier shots from here on
        const auto check = [&](const std::string& what) {
            for (std::size_t i = 0; i < c.shots.size(); ++i) {
                const Published found = one_shot(decoder, c.shots[i], 4);
                expect(found == expected[i], what + " publishes another result");
                expect(format == 0 || found.repairs == expected[i].repairs, what + " counts other repairs");
            }
        };
        for (const int width : {1, 2, 4}) {
            const Hold region(seam::path_region_width, width);
            check("a team of width " + std::to_string(width));
        }
        for (int held = 1; plain_openmp() && held < 4; ++held) {
            const Hold out(detail::team_testing_held_member, held);
            check("a team without worker " + std::to_string(held));
        }
        if (chosen == c.shots.size()) continue;
        const auto fails = [&](int width, unsigned first, int bp, int terminal, const std::string& text) {
            const Hold region(seam::path_region_width, width);
            {
                const Hold a(seam::first_stage_throw, first);
                const Hold b(seam::bp_throw, bp);
                const Hold d(seam::cut_loser, terminal);
                expect_refusal([&] { one_shot(decoder, c.shots[chosen], 4); }, text, "a failure in the team");
            }
            expect(one_shot(decoder, c.shots[chosen], 4) == expected[chosen], "the call after a failure publishes another result");
        };
        fails(4, 0b101U, -1, -1, "first-stage seam, workspace 0");
        fails(2, 0b11U, -1, -1, "first-stage seam, workspace 0");
        fails(1, 0b11U, -1, -1, "first-stage seam, workspace 0");
        for (const int width : {1, 2, 4})
            for (const int path : {0, 3}) fails(width, 0U, path, -1, "BP seam, path " + std::to_string(path));
        fails(4, 0b1111U, -1, 3, "cut seam");
    }
    expect_ran({{"a shot whose first repair wins", first_repairs}});
#if defined(__linux__)
    const cpu_set_t after = affinity();
    expect(CPU_EQUAL(&before, &after), "the team moved the caller's affinity");
#endif
}

// Eight paths at eight threads start once each and run at the same time, one on each worker: each waits until all have come.
void all_paths_at_once() {
#ifdef _OPENMP
    const int team = std::min(8, omp_get_thread_limit());
    if (team < 2 || !has_cores(8, "the paths at once")) return;
    const Case c = random_case(88, 32, 80, 64);
    Decoder decoder(c.model, price_options(1, true, 8));
    int met = 0, late = 0;
    for (const Bytes& shot : c.shots) {
        seam::member_arrived = seam::member_rendezvous_missed = 0;
        {
            const Hold together(seam::member_rendezvous, team);
            one_shot(decoder, shot, 8);
        }
        if (decoder.counters().workers_used == 1) continue;  // a shot that needs no path
        auto workers = Access::path_workers(decoder);
        std::sort(workers.begin(), workers.end());
        expect(decoder.counters().workers_used == team && decoder.counters().paths_started == 8 && workers.size() == 8 &&
                   workers.front() >= 0 && workers.back() < team, "a path did not start once on the team");
        if (seam::member_rendezvous_missed > 0) {  // the wait has a limit, which a busy machine reaches
            ++late;
            continue;
        }
        ++met;
        const auto distinct = std::unique(workers.begin(), workers.end()) - workers.begin();
        expect(seam::member_arrived == 8 && distinct == team, "a worker of the team ran no path");
    }
    expect_ran({{"a shot on the team of eight", met + late}});
    if (met == 0) std::cout << "  the paths at once: every wait reached its limit\n";
    expect(Access::persistent(8) == plain_openmp(), "the calling thread's own workers run the team where OpenMP is plain, and only there");
#endif
}

// Two decoders called in turn on one thread share its one team, a call from inside a running job stays on one worker, and
// another thread has a team of its own. A narrower affinity replaces the workers.
void one_team_a_thread() {
    if (!has_cores(2, "one team a thread") || !plain_openmp()) return;
    const Case c = random_case(92, 32, 80, 48);
    const auto options = price_options(1, true, 8);
    Decoder a(c.model, options), b(c.model, options), reference(c.model, options);
    const int width = std::min(8, runtime::physical_core_budget());
    const auto& teams = detail::calling_thread_teams();
    const detail::PersistentTeam* first = nullptr;
    Bytes busy;
    for (const Bytes& shot : c.shots) {
        const Published expected = one_shot(reference, shot, 1);
        for (Decoder* decoder : {&a, &b}) {
            expect(one_shot(*decoder, shot, width) == expected, "a shared team publishes another result");
            if (decoder->counters().workers_used == 1) continue;
            if (first == nullptr) first = teams.front().get(), busy = shot;
            expect(teams.size() == 1 && teams.front().get() == first, "a decoder opened a team of its own");
        }
    }
    require(first != nullptr, "some shot runs the team");
    teams.front()->run(1, [&](int, int) {
        expect(one_shot(b, busy, width) == one_shot(reference, busy, 1), "a call inside a job publishes another result");
    });
    expect(teams.size() == 1 && teams.front().get() == first, "a call inside a job opened a team");
    std::thread([&] {
        for (const Bytes& shot : c.shots) one_shot(a, shot, width);
        const auto& own = detail::calling_thread_teams();
        expect(!own.empty() && own.front().get() != first, "another thread used this thread's team");
    }).join();
#if defined(__linux__)
    const Narrowed half(runtime::team_cpus().cpus.size() / 2);
    const int narrow = std::min(8, runtime::physical_core_budget());
    bool ran = false;
    for (const Bytes& shot : c.shots) {
        expect(one_shot(b, shot, narrow) == one_shot(reference, shot, 1), "a narrower affinity publishes another result");
        ran = ran || b.counters().workers_used > 1;
    }
    if (!ran || narrow < 2) return;
    expect(teams.size() == 1, "the old workers stayed");
    for (const int cpu : teams.back()->placed_for())
        expect(CPU_ISSET(static_cast<std::size_t>(cpu), &half.now), "a worker is outside the narrower affinity");
#endif
}

// The route that a query names is the one that the next batch takes, under the affinity of that moment.
void queries_follow_the_affinity() {
#if defined(__linux__) && defined(_OPENMP)
    if (!has_cores(2, "the queries")) return;
    const Case c = random_case(89, 32, 80, 64);
    Decoder decoder(c.model, price_options(1));
    std::vector<Bytes> two;
    std::copy_if(c.shots.begin(), c.shots.end(), std::back_inserter(two), any);
    two.resize(2);
    const Bytes rows = rows_of(decoder, two, 0);
    const Published expected = one_shot(decoder, two.front(), 1);
    const auto wide = [&](int workers) {
        expect(one_shot(decoder, two.front(), 2) == expected && decoder.counters().workers_used == workers,
               "a request for two workers ran another number");
    };
    wide(2);
    {
        const Narrowed one(1);
        wide(1);
        expect(!decoder.batch_uses_single_route(2), "one CPU has a team");
        const int lanes = decoder.prepared_batch_lane_width(2);
        const std::string kernel = decoder.prepared_batch_kernel_name(2);
        expect(rows_of(decoder, two, 0) == rows && decoder.counters().workers_used == 1 && decoder.counters().lane_width == lanes &&
                   decoder.counters().kernel == kernel, "a batch took another route than the query names");
    }
    expect(decoder.batch_uses_single_route(2) == (omp_get_max_threads() > 1), "the team is lost after a narrower affinity");
    wide(2);
#endif
}

// A decoder's reading of the CPUs across a fork, in a process that has run no team: the child reads its own.
int fork_budget() {
#if defined(__linux__) && defined(_OPENMP)
    if (!has_cores(2, "the fork")) return 77;
    const Case c = random_case(91, 32, 80, 1);
    Decoder decoder(c.model, price_options(1));
    expect(decoder.batch_uses_single_route(2) == (omp_get_max_threads() > 1), "two shots run on the team");
    const pid_t child = fork();
    if (child == 0) {
        const Narrowed one(1);
        _exit(decoder.batch_uses_single_route(2) ? 3 : 0);
    }
    int status = -1;
    expect(waitpid(child, &status, 0) == child && status == 0, "the child kept its parent's reading");
    expect(decoder.batch_uses_single_route(2) == (omp_get_max_threads() > 1), "the parent took its child's reading");
    return finish();
#else
    return 77;
#endif
}

// The team under OMP_THREAD_LIMIT, where an OpenMP region runs it at that width, and under a close binding, where the
// thread's own workers run it with a place for each.
int under_openmp_environment() {
#ifdef _OPENMP
    const bool bound = detail::openmp_binds_threads();
    const int limit = omp_get_thread_limit(), team = std::min(8, runtime::physical_core_budget());
    if ((!bound && limit >= 8) || team < 2 || (bound && omp_get_num_places() < team)) {
        std::cout << "SKIP: neither a binding nor a thread limit, or fewer than two cores or places\n";
        return 77;
    }
#if defined(__linux__)
    const cpu_set_t before = affinity();
#endif
    const Case c = random_case(88, 32, 80, 64);
    Decoder decoder(c.model, price_options(1, true, 8));
    int ran = 0;
    for (const Bytes& shot : c.shots) {
        const Published expected = one_shot(decoder, shot, 1);
        for (auto& place : seam::member_place) place = -2;
        const Published found = one_shot(decoder, shot, team);
        expect(found == expected && found.repairs == expected.repairs, "the team publishes another result");
        const int used = decoder.counters().workers_used;
        if (used == 1) continue;
        ++ran;
        expect(used <= limit, "the team is wider than the thread limit");
        if (!bound) continue;
        std::vector<int> places;  // of the workers that came before the job was done
        for (int member = 0; member < used; ++member)
            if (const int place = seam::member_place[member]; place != -2) places.push_back(place);
        std::sort(places.begin(), places.end());
        expect(!places.empty() && places.front() >= 0 && std::unique(places.begin(), places.end()) == places.end(),
               "two workers share an OpenMP place");
    }
    expect_ran({{"a shot on the team", ran}});
    const bool close = omp_get_proc_bind() == omp_proc_bind_close || omp_get_proc_bind() == omp_proc_bind_true;
    const bool own = !bound || (close && !runtime::TeamCorePlacement::spreads(team) &&
                                static_cast<int>(runtime::bound_team_cpus().size()) >= team);
    expect(Access::persistent(team) == (limit >= team && own), "the environment decides who runs the team");
    const Bytes expected = rows_of(decoder, c.shots, 1);
    expect(rows_of(decoder, c.shots, team) == expected && decoder.counters().workers_used <= limit, "a batch differs or is too wide");
#if defined(__linux__)
    const cpu_set_t after = affinity();
    expect(CPU_EQUAL(&before, &after), "the team moved the caller's affinity");
#endif
    return finish();
#else
    return 77;
#endif
}

// The ways that the paths of a shot can fall on workers. Schedule 1 leaves them to the caller, the last path first, and
// schedule 2 gives every worker two paths that are not its own.
struct Route {
    const char* name;
    int threads, schedule, region;
};
const std::vector<Route> kRoutes{
    {"one thread", 1, 0, 0},   {"two threads", 2, 0, 0},     {"four threads", 4, 0, 0}, {"eight threads", 8, 0, 0},
    {"last path first", 4, 1, 0}, {"no path of its own", 4, 2, 0}, {"in path order", 4, 0, 1}};

// The corrections do not depend on the route, for every store, history and mix of soft and hard paths.
void corrections_of_every_route() {
    if (!has_cores(4, "the routes")) return;
    const Case c = random_case(20261108U, 28, 70, 48);
    const auto width = static_cast<std::size_t>(c.model->input_parent_count());
    for (const Precision store : {Precision::Float, Precision::Int16, Precision::Int8})
        for (const auto history : {LlrHistoryMode::Final, LlrHistoryMode::RoundMinimum})
            for (int hard = 0; hard < 3; ++hard) {  // no path, every path, every other path
                auto o = price_options(1, false, 8);
                o.interface_rule = SectorOptions<float>{}.interface_rule;
                o.proof = SectorProof::Syndrome;
                o.message_precision = store;
                o.llr_history = history;
                if (hard > 0) o.path_exchanges.assign(8, SectorPathExchange{});
                for (int p = hard - 1; hard > 0 && p < 8; p += hard) at(o.path_exchanges, p).policy = SectorPriorPolicy::HardReweight;
                Decoder decoder(c.model, o);
                const Bytes expected = rows_of(decoder, c.shots, 1, false);
                for (const Route& route : kRoutes) {
                    const Hold a(seam::path_schedule, route.schedule), b(seam::path_region_width, route.region);
                    for (std::size_t i = 0; i < c.shots.size(); ++i)
                        expect(one_shot(decoder, c.shots[i], route.threads, false).row == row_at(expected, i, width),
                               std::string(route.name) + " publishes another correction");
                }
            }
}

// A path below which the shot has a proof already is not repaired, or its repair is not counted where it ran first. So every
// route counts the repairs of the batch, and every team the same work.
void repairs_of_every_route() {
    if (!has_cores(4, "the repairs of every route")) return;
    Tally seen;
    for (const auto& [format, negative] : std::vector<std::pair<int, bool>>{{0, false}, {1, false}, {1, true}, {2, false}, {2, true}}) {
        const Case c = random_case(20261117U + static_cast<unsigned>(4 * format + negative), 28, 70, 96, negative);
        Decoder decoder(c.model, price_options(format, !negative, 8));
        const Bytes expected = rows_of(decoder, c.shots, 1);
        const auto width = static_cast<std::size_t>(c.model->observable_count());
        const auto tiles = decoder.counters();
        std::vector<std::uint64_t> team;
        for (const Route& route : kRoutes) {
            const Hold a(seam::path_schedule, route.schedule), b(seam::path_region_width, route.region);
            const std::string what = std::string(route.name) + ", format " + std::to_string(format) + (negative ? ", negative priors" : "");
            seam::repairs_outranked[0] = seam::repairs_outranked[1] = 0;
            Decoder::Counters n;
            for (std::size_t i = 0; i < c.shots.size(); ++i) {
                expect(one_shot(decoder, c.shots[i], route.threads).row == row_at(expected, i, width), what + ": another logical row");
                n.accumulate(decoder.counters());
            }
            // The repairs of a hard path's own rows count as well, and a path that is run again repeats them.
            expect(n.sector_repairs - n.auxiliary_repairs == tiles.sector_repairs - tiles.auxiliary_repairs &&
                       (format == 0 || n.sector_repair_valid == tiles.sector_repair_valid), what + ": another number of repairs");
            const std::vector<std::uint64_t> work{
                n.shots, n.zero_syndrome, n.threshold_valid, n.lift_valid, n.sector_repairs, n.sector_repair_valid, n.auxiliary_repairs,
                n.auxiliary_repair_valid, n.sector_repair_routes, n.unresolved, n.paths_started, n.paths_rederived, n.checkpoints_run,
                n.passes_run, n.feedback_visits, n.iterations_executed, n.interface_group_publications, n.hard_checks,
                n.candidates_proven, n.tiles};
            if (route.threads > 1 && team.empty()) team = work;
            expect(route.threads == 1 || work == team, what + ": another team counts other work");
            const long unsolved = seam::repairs_outranked[0], uncounted = seam::repairs_outranked[1];
            if (route.schedule == 1) {
                expect(negative || unsolved == 0, what + ": no lower path has ended, yet a repair was left out");
                seen("a repair that ran and is not counted", static_cast<std::uint64_t>(uncounted));
            }
            if (route.region == 1) {
                expect(uncounted == 0, what + ": a repair ran for nothing");
                seen("a repair that is left out", static_cast<std::uint64_t>(unsolved));
            }
        }
    }
    seen.expect_met({"a repair that ran and is not counted", "a repair that is left out"});
}

// Reference: a decoder that repairs every path without a proof. Leaving repairs out changes no row, route or record, and
// under a limit of two corrections none is left out.
void repairs_of_every_path() {
    std::uint64_t spared = 0;
    for (int format = 0; format < 3; ++format)
        for (int limit = 0; limit < 3; ++limit) {  // none, two by the complete round, two by arrival
            const bool negative = format == 2;
            const Case c = random_case(20261123U + static_cast<unsigned>(3 * format + limit), 28, 70, 96, negative);
            auto o = price_options(format, limit == 0 && !negative, 8);
            if (limit > 0) o.correction_limit = 2;
            o.arrival_cutoff = limit == 2;
            Decoder decoder(c.model, o);
            const auto run = [&](bool every) {
                const Hold hold(seam::repair_every_path, every);
                Bytes routes, rows = batch(decoder, c.shots, 1, &routes, true);
                rows.insert(rows.end(), routes.begin(), routes.end());
                return std::pair{rows, decoder.counters().sector_repairs};
            };
            const auto [every, all] = run(true);
            const auto [rows, some] = run(false);
            expect(rows == every, "leaving repairs out moved a row or a route");
            expect(limit == 0 ? some <= all : some == all, "a limit of corrections leaves repairs out");
            spared += all - some;
            for (const Bytes& shot : c.shots) {
                Published expected;
                {
                    const Hold hold(seam::repair_every_path, true);
                    expected = one_shot(decoder, shot, 1);
                }
                expect(one_shot(decoder, shot, 1) == expected && (limit > 0 || one_shot(decoder, shot, 4) == expected),
                       "leaving repairs out moved a one-shot result");
            }
        }
    expect_ran({{"a repair that is left out of a batch", spared}});
}

}  // namespace

int main(int argc, char** argv) {
    seam::whole_team = true;  // the cases name the widths of their teams
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "--fork-budget") return fork_budget();
    if (mode == "--omp-env") return under_openmp_environment();
    Tally seen;
    for (int format = 0; format < 4; ++format) least_price(format, seen);
    seen.expect_met({"a shot without a proof", "another selection by the price", "another logical row by the price"});
    price_elsewhere();
    marks_of_a_failed_call();
    for (int format = 0; format < 3; ++format) widths_and_failures(format);
    all_paths_at_once();
    one_team_a_thread();
    queries_follow_the_affinity();
    corrections_of_every_route();
    repairs_of_every_route();
    repairs_of_every_path();
    return finish();
}
