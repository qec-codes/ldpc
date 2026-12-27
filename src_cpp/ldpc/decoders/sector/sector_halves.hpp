// sector_halves.hpp
//
// SectorHalves<T>: one answer from two sector decoders, for a problem whose observables sit on both sectors while each
// observable factors through one. A half is a whole SectorDecoder on the model with only its own sector's observables,
// under proof = logical_sector. It predicts 0 for an observable it does not hold, so the two rows XOR to the answer,
// and a shot converged where both halves proved.
//
// - A single shot runs the paths of both halves as one job (Joint below) where the team has a worker for each of them.
//   Otherwise the halves run in turn, each on its own route.
// - A batch runs one half after the other on all workers, except the small automatic batch whose shots the team takes
//   in turn (batch_uses_single_route).
// - The halves are borrowed for every call and share no state, so a caller that locks one must lock both.
// - A physical call decodes the same way and joins the halves' two corrections (join): one lift through the model gives
//   a correction with the first one's groups of sector 0 and the second one's of sector 1, whose flips are the answer's.
//   Where no correction has both (a component of the lift without the boundary) the shot is Unresolved.
//
// A new entry of SectorDecoder that reads both halves is added here and combined in `gather`.

#ifndef LDPC_DECODERS_SECTOR_SECTOR_HALVES_HPP
#define LDPC_DECODERS_SECTOR_SECTOR_HALVES_HPP

#include "sector_decoder.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ldpc {

template <typename T>
class SectorHalves {
public:
    using Half = SectorDecoder<T>;
    using Counters = typename Half::Counters;
    using ShotResult = typename Half::ShotResult;

    // half[h] proves sector h. Both hold the same parents and share no observable.
    SectorHalves(std::shared_ptr<Half> first, std::shared_ptr<Half> second) : half_{std::move(first), std::move(second)} {
        for (int h = 0; h < 2; ++h)
            if (!half_[h] || half_[h]->pass_plan().proof_sector() != h)
                LDPC_THROW("sector halves: half " + std::to_string(h) + " must prove sector " + std::to_string(h) +
                           " (proof = logical_sector on the model of that sector's observables)");
        const SectorModel &a = half_[0]->model(), &b = half_[1]->model();
        if (a.detector_sector() != b.detector_sector() || a.observable_count() != b.observable_count() ||
            a.syndrome_shift() != b.syndrome_shift() || a.parent_det_ptr() != b.parent_det_ptr() ||
            a.parent_det_ind() != b.parent_det_ind() || a.llr() != b.llr())
            LDPC_THROW("sector halves: the halves must hold the same detectors, partition and parents");
        const auto holds = [](const SectorModel& m, int o) {
            const auto at = static_cast<std::size_t>(o);
            return m.obs_parent_ptr()[at] != m.obs_parent_ptr()[at + 1] || m.logical_shift()[at] != 0U;
        };
        for (int o = 0; o < a.observable_count(); ++o)
            if (holds(a, o) && holds(b, o))
                LDPC_THROW("sector halves: observable " + std::to_string(o) + " is in both halves");
        row_.assign(static_cast<std::size_t>(a.observable_count()), 0U);
    }
    SectorHalves(const SectorHalves&) = delete;
    SectorHalves& operator=(const SectorHalves&) = delete;

    const Half& half(int h) const noexcept { return *half_[h]; }
    int paths() const noexcept { return half_[0]->options().paths + half_[1]->options().paths; }
    const Counters& counters() const noexcept { return counters_; }
    void reset_call_witness() noexcept {
        counters_.reset();
        for (const auto& half : half_) half->reset_call_witness();
    }
    // One shot's paths against the workers that can run them at once (SectorDecoder::path_capacity).
    PathCapacity path_capacity() const noexcept {
        const PathCapacity one = half_[0]->path_capacity();  // a configuration's capacity does not depend on its paths
        return make_path_capacity(paths(), paths(), one.available);
    }
    // Whether the batch runs each shot on the one-shot route, in order: SectorDecoder's rule on the paths of both.
    bool batch_uses_single_route(std::size_t shots, int num_threads = 0) const noexcept {
        return half_[0]->batch_uses_single_route(shots, num_threads, static_cast<std::size_t>(-1), paths());
    }

    // Other priors for both halves (SectorDecoder::update_llrs).
    template <typename Real>
    void update_llrs(std::span<const Real> llrs) {
        counters_.reset();
        for (const auto& half : half_) half->update_llrs(llrs);
    }

    // The predictions of one shot, in a row this object owns until its next call. Each half's result is its own
    // last_result().
    const std::vector<std::uint8_t>& decode_logical(detail::SyndromeView syndrome, int num_threads = 1) {
        counters_.reset();
        if (!prevalidated_row_.matches(syndrome)) syndrome_detail::validate(syndrome, half_[0]->model().detector_count());
        const runtime::CallBudgetScope budget_scope;
        decode_shot(syndrome, num_threads);
        return row_;
    }
    // The correction of one shot, in the input parents' index space, held as decode_logical's row.
    const std::vector<std::uint8_t>& decode(detail::SyndromeView syndrome, int num_threads = 1) {
        decode_logical(syndrome, num_threads);
        join_shot();
        return bits_;
    }

    // `out` rows are observable_count() wide. `route_out`, when given, receives one SectorRoute byte a shot: the later
    // of the halves' routes in the enum's order, so Unresolved where either half is. `packed`: as
    // SectorDecoder::batch_decode's.
    void batch_decode_logical(detail::SyndromeRowsView syndromes, detail::MutableRowsView out, std::uint8_t* route_out,
                              int num_threads, bool packed = false) {
        batch_rows<true>(syndromes, out, route_out, num_threads, packed);
    }
    // The corrections, in rows input_parent_count() wide.
    void batch_decode(detail::SyndromeRowsView syndromes, detail::MutableRowsView out, std::uint8_t* route_out,
                      int num_threads, bool packed = false) {
        batch_rows<false>(syndromes, out, route_out, num_threads, packed);
    }

private:
    template <bool Logical>
    void batch_rows(detail::SyndromeRowsView syndromes, detail::MutableRowsView out, std::uint8_t* route_out,
                    int num_threads, bool packed) {
        reset_call_witness();
        Half::reject_batch_overlap(syndromes, out, route_out, packed);
        if constexpr (!Logical) bits_.resize(static_cast<std::size_t>(half_[0]->model().input_parent_count()));
        const std::vector<std::uint8_t>& row = Logical ? row_ : bits_;
        const std::size_t shots = syndromes.shots, width = row.size();
        if (out.shots != shots || out.width != width)
            LDPC_THROW("sector halves: batch output block shape does not match the model");
        const int detectors = half_[0]->model().detector_count();
        if (packed) syndrome_detail::validate_batch_shape(syndromes, detectors);
        const bool binary = prevalidated_batch_.binary(syndromes);
        if (batch_uses_single_route(shots, num_threads)) {
            if (!packed) syndrome_detail::validate_batch(syndromes, detectors, nullptr, binary);
            else unpacked_row_.resize(syndromes.checks);
            const runtime::CallBudgetScope budget_scope;
            for (std::size_t shot = 0; shot < shots; ++shot) {
                if (packed) {
                    detail::expand_packed_row(syndromes.row(shot).data(), unpacked_row_.data(), syndromes.checks);
                    decode_shot({unpacked_row_.data(), syndromes.checks}, num_threads);
                    if constexpr (!Logical) join_shot();
                    detail::pack_binary_row(row.data(), out.row(shot).data(), width);
                } else {
                    decode_shot(syndromes.row(shot), num_threads);
                    if constexpr (!Logical) join_shot();
                    std::copy(row.begin(), row.end(), out.row(shot).begin());
                }
                if (route_out)
                    route_out[shot] = std::max(static_cast<std::uint8_t>(half_[0]->last_result().route),
                                               static_cast<std::uint8_t>(half_[1]->last_result().route));
            }
            return;
        }
        const detail::ScopeExit publish([&]() noexcept { gather(false); });
        const std::size_t row_bytes = packed ? (width + 7) / 8 : width;
        batch_rows_.resize(shots * row_bytes);
        batch_routes_.resize(shots);
        const detail::MutableRowsView other{shots && width ? batch_rows_.data() : nullptr, row_bytes, shots, width};
        detail::FlatBatchAccess::with_binary_rows(*half_[0], syndromes, binary, [&] {
            half_[0]->batch_decode_rows(syndromes, out, route_out, num_threads, Logical, !Logical, packed);
        });
        // The first half has read every byte, so the second one only classifies them.
        detail::FlatBatchAccess::with_binary_rows(*half_[1], syndromes, true, [&] {
            half_[1]->batch_decode_rows(syndromes, other, batch_routes_.data(), num_threads, Logical, !Logical, packed);
        });
        if constexpr (!Logical) return join_rows(out, other, route_out, num_threads, packed);
        for (std::size_t shot = 0; shot < shots; ++shot) {
            const auto row = out.row(shot);
            for (std::size_t o = 0; o < row_bytes; ++o) row.data()[o] ^= batch_rows_[shot * row_bytes + o];
            if (route_out) route_out[shot] = std::max(route_out[shot], batch_routes_[shot]);
        }
    }

    // What one worker joins two corrections in: the parents of each, the groups to keep, and the lift's.
    struct Join {
        std::vector<std::uint8_t> parents[2], groups, lifted, residual;
        std::vector<int> joined[2];
        Counters counters;
    };
    Join& joining(int worker) {
        const SectorModel& model = half_[0]->model();
        while (joins_.size() <= static_cast<std::size_t>(worker)) {
            Join& at = joins_.emplace_back();
            for (auto* bytes : {&at.parents[0], &at.parents[1], &at.lifted}) bytes->resize(static_cast<std::size_t>(model.parent_count()));
            at.groups.resize(static_cast<std::size_t>(model.group_count()));
            for (auto& list : at.joined) list.reserve(at.lifted.size());  // so that no worker allocates
            at.residual.resize(model.lift().scratch_size());
        }
        return joins_[static_cast<std::size_t>(worker)];
    }
    // The correction with half h's groups of sector h, for both h. The lift starts from either half's own parents, and the
    // cheaper result is the row. A component of the lift without the boundary takes groups of even weight alone, so two
    // solutions can have no common correction: the row is then the first half's, and its flips can differ from the logical call's.
    bool join(Join& at, std::uint8_t* row, bool packed) const {
        const SectorModel& model = half_[0]->model();
        const std::size_t parents = at.lifted.size();
        std::fill(at.groups.begin(), at.groups.end(), std::uint8_t{0});
        for (int h = 0, first = 0; h < 2; first += model.sector(h).columns, ++h)
            for (std::size_t j = 0; j < parents; ++j)
                if (const int a = model.group_of(h)[j]; at.parents[h][j] && a >= 0) at.groups[static_cast<std::size_t>(first + a)] ^= 1U;
        bool whole = true;
        double cost[2] = {0.0, 0.0};
        for (int h = 0; h < 2 && whole; ++h) {
            whole = model.lift().lift(at.groups.data(), at.parents[h].data(), at.lifted.data(), at.residual.data());
            const std::vector<std::uint8_t>& from = whole ? at.lifted : at.parents[h];
            at.joined[h].clear();
            for (std::size_t j = 0; j < parents; ++j)
                if (from[j]) at.joined[h].push_back(static_cast<int>(j)), cost[h] += model.llr()[j];
        }
        half_[0]->template publish_row<false>(at.joined[whole && cost[1] < cost[0]], row, packed);
        return whole;
    }
    // The last shot's correction into bits_. Without one the second half's record becomes Unresolved.
    void join_shot() {
        Join& at = joining(0);
        for (int h = 0; h < 2; ++h) {
            std::fill(at.parents[h].begin(), at.parents[h].end(), std::uint8_t{0});
            if (half_[h]->last_result_.route == SectorRoute::ZeroSyndrome) continue;  // f = 0, with no workspace loaded
            for (const int j : half_[h]->single_workspace(0).best_support[0].parents()) at.parents[h][static_cast<std::size_t>(j)] = 1U;
        }
        bits_.resize(static_cast<std::size_t>(half_[0]->model().input_parent_count()));
        if (join(at, bits_.data(), false)) return;
        Half::count_unjoined(counters_, half_[1]->last_result_.route);
        half_[1]->last_result_.route = SectorRoute::Unresolved;
        half_[1]->last_result_.valid = false;
    }
    // A batch's corrections: the first half's rows in `out`, the second one's in `other`, their routes likewise.
    void join_rows(detail::MutableRowsView out, detail::MutableRowsView other, std::uint8_t* route_out, int num_threads,
                   bool packed) {
        const int shots = static_cast<int>(out.shots);
        const int workers = std::min(std::max(1, shots), half_[0]->batch_team(
            out.shots, batch_detail::resolve_thread_count<batch_detail::SerialThreadFallback::ForceSingle>(num_threads)));
        joining(workers - 1);
        const std::vector<int>& index = half_[0]->model().original_index();
        batch_detail::run_static_shots(shots, workers, [&](int at, int worker) {
            const auto shot = static_cast<std::size_t>(at);
            Join& scratch = joins_[static_cast<std::size_t>(worker)];
            const std::uint8_t* const rows[2] = {out.row(shot).data(), other.row(shot).data()};
            for (int h = 0; h < 2; ++h)
                for (std::size_t j = 0; j < index.size(); ++j) {
                    const auto i = static_cast<std::size_t>(index[j]);
                    scratch.parents[h][j] = packed ? (static_cast<unsigned>(rows[h][i >> 3]) >> (i & 7U)) & 1U : rows[h][i];
                }
            const bool whole = join(scratch, out.row(shot).data(), packed);
            if (!whole) Half::count_unjoined(scratch.counters, static_cast<SectorRoute>(batch_routes_[shot]));
            if (route_out) route_out[shot] = whole ? std::max(route_out[shot], batch_routes_[shot])
                                                   : static_cast<std::uint8_t>(SectorRoute::Unresolved);
        });
        for (Join& at : joins_) counters_.accumulate(std::exchange(at.counters, {}));
    }

    // The two path jobs as one. Each half's run_single prepares its shot and hands its path job to its host here; the
    // first half's job waits while the second half prepares, and the second one's opens the joint job. Members below
    // the first half's share run the first half's paths. The others take the second half's member indices from one
    // counter, so whoever enters first leads it (index 0: its path 0 and workspace 0). The job is open: where nobody
    // has entered the second half when the caller has run out of the first half's paths, the caller leads it, and no
    // member is waited for that has not entered. An OpenMP team may be granted fewer threads than it asks for: they are
    // shared between the halves, and a single thread runs both. The first-stage repairs run inside it. A second job of a
    // half, the starts of its joint repair, comes after the joint one and runs alone.
    //
    // The joint job runs on the calling thread's team, or on one OpenMP team where a binding spreads the threads or the
    // places list SMT siblings. Where the calling thread's team declines (calling_thread_team.hpp) the halves run in
    // turn.
    class Joint {
    public:
        Joint(SectorHalves& owner, detail::PersistentTeam* team, detail::SyndromeView syndrome, int num_threads)
            : owner_(owner), team_(team), syndrome_(syndrome), num_threads_(num_threads) {}
        // Whether one job ran the paths of both halves.
        bool decode() {
            owner_.half_[0]->decode_shot(syndrome_, num_threads_, true, true, &hosts_[0]);
            // The first half asked for no job: a zero syndrome, or a repair budget that admits one worker.
            if (!second_ran_) owner_.half_[1]->decode_shot(syndrome_, num_threads_, true, true);
            return joint_width_ > 1;
        }

    private:
        using Job = sector_detail::PathJobHost::Job;
        struct Host final : sector_detail::PathJobHost {
            Host(Joint& j, int h) noexcept : joint(j), half(h) {}
            void take(const Job& job) override { joint.take(half, job); }
            Joint& joint;
            const int half;
        };
        void take(int half, const Job& job) {
            if (half == 0 ? second_ran_ : joint_width_ != 0) return run(job.width, job, job.mode);
            if (half == 1) return run_both(*first_, job);
            second_ran_ = true;
            first_ = &job;
            owner_.half_[1]->decode_shot(syndrome_, num_threads_, true, true, &hosts_[1]);
            if (!joint_width_) run(job.width, job, job.mode);
        }
        template <class Body>
        void run(int width, const Body& body, detail::TeamJob mode) {
            const runtime::LeaderPlaceGuard leader(width, !team_);
            if (team_) return team_->run(width, body, mode);
#ifdef _OPENMP
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(width)) proc_bind(spread)
            body(omp_get_thread_num(), omp_get_num_threads());
#endif
        }
        void run_both(const Job& a, const Job& b) {
            std::atomic<int> entered{0};
            const bool every = a.mode == detail::TeamJob::EveryMember || b.mode == detail::TeamJob::EveryMember;
            run(a.width + b.width, [&](int member, int width) {
                if (member == 0) joint_width_ = width;
                // Neither half gets more threads than it asked for, and every thread has a half.
                const int left = std::clamp((width + 1) / 2, width - b.width, a.width);
                const int right = std::max(1, width - left);
                if (member >= left) {
                    if (const int index = entered.fetch_add(1, std::memory_order_relaxed); index < right) b(index, right);
                    return;
                }
                a(member, left);
                int nobody = 0;
                if (member == 0 && entered.compare_exchange_strong(nobody, 1, std::memory_order_relaxed)) b(0, right);
            }, every ? detail::TeamJob::EveryMember : detail::TeamJob::Open);
        }

        SectorHalves& owner_;
        detail::PersistentTeam* const team_;  // null: an OpenMP team
        const detail::SyndromeView syndrome_;
        const int num_threads_;
        const Job* first_ = nullptr;
        bool second_ran_ = false;
        int joint_width_ = 0;  // the threads of the joint job, 0 before it opens
        Host hosts_[2] = {{*this, 0}, {*this, 1}};
    };

    // One validated shot into row_, its work added to the counters.
    void decode_shot(detail::SyndromeView syndrome, int num_threads) {
        for (const auto& half : half_) half->reset_call_witness();
        const int width = paths();
        const bool full = half_[0]->path_team(num_threads, width) >= width;
#ifdef _OPENMP
        const bool spread_bound = omp_get_proc_bind() == omp_proc_bind_spread && detail::openmp_binds_threads();
        const bool spread = full && (spread_bound || runtime::TeamCorePlacement::spreads(width));
#else
        constexpr bool spread = false;
#endif
        auto* team = full && !spread ? detail::calling_thread_team(width) : nullptr;
        bool together = false;
        const detail::ScopeExit publish([&]() noexcept { gather(together); });
        if (team || spread) {
            together = Joint(*this, team, syndrome, num_threads).decode();
        } else {
            for (const auto& half : half_) half->decode_shot(syndrome, num_threads, true, true);
        }
        for (std::size_t o = 0; o < row_.size(); ++o)
            row_[o] = half_[0]->last_logicals_[o] ^ half_[1]->last_logicals_[o];
    }

    // Add the halves' last calls to this call's counters: the sum of their work, with every shot counted once.
    // `together`: the halves' workers ran at the same time.
    void gather(bool together) noexcept {
        const Counters &a = half_[0]->counters(), &b = half_[1]->counters();
        counters_.accumulate(a);
        counters_.accumulate(b);
        counters_.shots -= b.shots;
        counters_.zero_syndrome -= b.zero_syndrome;
        const auto both = [together](int x, int y) { return together ? x + y : std::max(x, y); };
        counters_.workers_used = std::max(counters_.workers_used, both(a.workers_used, b.workers_used));
        counters_.lane_width = a.lane_width;
        counters_.kernel = a.kernel;
        counters_.path_capacity = make_path_capacity(paths(), paths(), std::max(counters_.path_capacity.available,
            both(a.path_capacity.available, b.path_capacity.available)));
        if (a.team_narrowing.reason || b.team_narrowing.reason)
            counters_.team_narrowing = a.team_narrowing.reason ? a.team_narrowing : b.team_narrowing;
    }

    std::shared_ptr<Half> half_[2];
    std::vector<std::uint8_t> row_, bits_, batch_rows_, batch_routes_, unpacked_row_;
    std::vector<Join> joins_;  // [worker]
    Counters counters_;
    // A binding's borrow of rows it has already checked, as SectorDecoder's.
    syndrome_detail::ValidatedRowMarker prevalidated_row_;
    syndrome_detail::ValidatedBatchMarker prevalidated_batch_;
    friend struct detail::FlatBatchAccess;
};

}  // namespace ldpc

#endif  // LDPC_DECODERS_SECTOR_SECTOR_HALVES_HPP
