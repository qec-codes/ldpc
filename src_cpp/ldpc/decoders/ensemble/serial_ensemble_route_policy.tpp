// serial_ensemble_route_policy.tpp
//
// Which executor of SerialScheduleEnsemble<T> serves a call: the number of
// workers, whether SIMD applies, the size of a chunk, the choice under Auto,
// the shots below which an integer store decodes one by one, the node lane with
// the reasons it is declined, and the route of a single shot. Included only by
// serial_schedule_ensemble.hpp, whose symbols it uses. The sizes of chunks are
// in serial_ensemble_chunk_memory.inc.
//
// - Within one message precision, a route must not change an output.
// - The prices that Auto compares and the execution read the same helpers
//   (serial_schedule_ensemble.tpp), so they cannot disagree about a call.
//
// A new executor adds its condition here and its body in
// serial_ensemble_float_executors.tpp.

#ifndef LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_ROUTE_POLICY_TPP
#define LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_ROUTE_POLICY_TPP

#include "../../runtime/call_shape.hpp"

#include <string_view>

namespace ldpc {

template <typename T>
int SerialScheduleEnsemble<T>::resolve_thread_count(int requested) const {
#ifdef _OPENMP
    // The nesting rule, applied to the whole call: a configured
    // AsyncMemberCohort arriving at any non-zero OpenMP nesting level resolves
    // to one worker for every region of that call; the cohort declines (one
    // top-level team by construction) and the shot-parallel fallback runs
    // single-worker rather than under the runtime's nesting policy (with
    // OMP_MAX_ACTIVE_LEVELS >= 2 an inner `num_threads(n > 1)` would really
    // nest). The other policies resolve as below.
    if (options_.execution_policy ==
            SerialEnsembleExecutionPolicy::AsyncMemberCohort &&
        omp_get_level() > 0) {
        return 1;
    }
#endif
    // The shared resolver; the fallback names what a
    // build without OpenMP does with an explicit request.
    return batch_detail::resolve_thread_count<
        batch_detail::SerialThreadFallback::ForceSingle>(requested);
}

// The batch-one member team's width is the resolved request bounded by the
// machine's worker budget with SMT included (the pool rule's cap, which the
// sector's path team obeys too): one worker per member by default, and never a
// thread per member past the cores the process may run on, whether the width
// was named or resolved through the OpenMP runtime. Callers clamp the answer
// to the member count.
template <typename T>
int SerialScheduleEnsemble<T>::resolve_member_team_threads(
    int requested) const {
    const int threads = resolve_thread_count(requested);
    return threads <= 1 ? 1 : std::min(threads, runtime::hardware_worker_budget());
}

namespace ensemble_detail {
// The layer split's decline reasons, published on `auto_fallback_reason`
// when an explicit `num_threads` of at least twice the member count was
// offered and the gate refused it.
inline constexpr const char kMemberSplitStoreReason[] =
    "the layer split runs the floating member team only";
inline constexpr const char kMemberSplitShapeReason[] =
    "the layer split runs horizontal members checked at the round";
inline constexpr const char kMemberSplitEdgeObjectReason[] =
    "the layer split runs the edge-row object, which a member does not run";
inline constexpr const char kMemberSplitWorkReason[] =
    "the members' commuting waves are below the layer split's work floor";
inline constexpr const char kMemberSplitLayeredReason[] =
    "a member's order does not run its commuting waves contiguously";
// Published on `node_lane_decline_reason` when the split runs the call.
inline constexpr const char kNodeLaneMemberSplitReason[] =
    "the layer split runs each member on several threads with the edge-row "
    "object";
inline constexpr const char kMemberSplitCeilingReason[] =
    "the member count leaves the layer split no width under the edge-row "
    "team ceiling";
inline constexpr const char kMemberSplitCoresReason[] =
    "the process's physical cores, or one L3 domain, hold fewer than two "
    "threads a member";
// The split's work floor, in edges: a member's commuting waves
// must carry kMemberSplitWaveEdges on average, and each sub-thread
// at least kMemberSplitThreadEdges of a mean wave.
//
// This declines the 834-edge waves of the surface d5 circuit and
// gives the 1,098-edge waves of the superdense d5 circuit at
// most four threads, beyond which the split gains nothing.
inline constexpr double kMemberSplitWaveEdges = 1024.0;
inline constexpr double kMemberSplitThreadEdges = 256.0;
// The widest split `members` members' waves carry, the two floors above and
// the edge-row team ceiling; 1 where the waves decline it.
inline int member_split_ceiling(std::size_t edges, int waves, int members) noexcept {
    const double wave_edges = static_cast<double>(edges) / static_cast<double>(std::max(waves, 1));
    const int width = std::min(bp_simd::kHorizontalEdgeMaxConcurrentMembers / members,
                               static_cast<int>(wave_edges / kMemberSplitThreadEdges));
    return wave_edges < kMemberSplitWaveEdges || width < 2 ? 1 : width;
}

// A member order's maximal contiguous runs of pairwise column-disjoint rows,
// as the order positions where each run ends. `stamp` is caller scratch of
// bit_count entries. A layered order walks whole layers, so its runs are its
// commuting waves: as many runs as the level pass has waves
// (axis_layer_plan.hpp), which is how the split recognises one.
inline void contiguous_wave_ends(const PCM& pcm, std::span<const int> order,
                                 std::vector<int>& stamp,
                                 std::vector<int>& ends) {
    stamp.assign(static_cast<std::size_t>(pcm.bit_count), -1);
    ends.clear();
    int run = 0;
    for (std::size_t position = 0; position < order.size(); ++position) {
        const auto row = static_cast<std::size_t>(order[position]);
        const int begin = pcm.csr_ptr[row];
        const int end = pcm.csr_ptr[row + 1U];
        for (int edge = begin; edge < end; ++edge) {
            if (stamp[static_cast<std::size_t>(pcm.csr_ind[static_cast<std::size_t>(edge)])] == run) {
                ends.push_back(static_cast<int>(position));
                ++run;
                break;
            }
        }
        for (int edge = begin; edge < end; ++edge) {
            stamp[static_cast<std::size_t>(pcm.csr_ind[static_cast<std::size_t>(edge)])] = run;
        }
    }
    ends.push_back(static_cast<int>(order.size()));
}
}  // namespace ensemble_detail

// The layer-split gate. Offered only to an explicit request whose member-team
// width is at least two threads a member at batch one (an unspecified width
// keeps the one thread a member it resolves to). Adopts when the store is
// floating, every member is horizontal with
// round-boundary convergence and runs the edge-row object, every member's
// order is layered (it runs its commuting waves contiguously), and the waves
// clear the work floor. Those clauses are configuration: they are decided
// once (member_split_shape(), again after set_backend_request()), so a call
// they decline reads one cached answer. The width is min(W / M, the edge-row
// team ceiling / M, mean wave edges / kMemberSplitThreadEdges, the process's
// physical cores / M, the CPUs of one L3 domain), W the member team's width
// for the request (resolve_member_team_threads(), within the machine's worker
// budget): the groups never share a CPU of the process, and never put two
// spinning threads on one core's SMT siblings (the extra logical threads of
// a wider request stay idle). Each width's deal is built on first use and
// retained.
template <typename T>
typename SerialScheduleEnsemble<T>::MemberSplitWidth
SerialScheduleEnsemble<T>::member_split_width(int num_threads) {
    const int members = static_cast<int>(members_.size());
#ifdef _OPENMP
    const bool top_level = omp_get_level() == 0;
#else
    const bool top_level = false;  // no team to split
#endif
    if (num_threads < 2 * members || members == 0 || direct_decoder_ ||
        integer_lane_ || !top_level) {
        return {};
    }
    if (!member_split_shape_.resolved) {
        resolve_member_split_shape();
    }
    if (member_split_shape_.decline[0] != '\0') {
        return {1, member_split_shape_.decline};
    }
    // The member team's width, within the machine's worker budget (the cap
    // resolve_member_team_threads applies): M x T' never exceeds it.
    const int team = resolve_member_team_threads(num_threads);
    if (team < 2 * members) {
        return {};
    }
    // The same width on different CPUs can span fewer cores or more L3 domains.
    int width = std::min(team / members, member_split_shape_.max_width);
    const int cores = runtime::physical_core_budget();
    if (cores > 0) width = std::min(width, cores / members);
    if (width > 1) {
        width = static_cast<int>(runtime::workers_per_l3_domain(static_cast<std::size_t>(width)));
    }
    if (width < 2) {
        return {1, ensemble_detail::kMemberSplitCoresReason};
    }
    if (static_cast<std::size_t>(width) >= member_splits_.size()) {
        member_splits_.resize(static_cast<std::size_t>(width) + 1U);
    }
    if (!member_splits_[static_cast<std::size_t>(width)]) {
        build_member_split(width);
    }
    return {width, ""};
}

// The configuration clauses of the gate, decided once.
template <typename T>
void SerialScheduleEnsemble<T>::resolve_member_split_shape() {
    MemberSplitShape shape;
    shape.resolved = true;
    const int members = static_cast<int>(members_.size());
    if (int16_messages() || int8_messages()) {
        shape.decline = ensemble_detail::kMemberSplitStoreReason;
    } else if (opt_in_scheduling_policy_requested() ||
               std::any_of(members_.begin(), members_.end(),
                           [](const SerialEnsembleMember& member) {
                               return member.axis !=
                                      SerialEnsembleAxis::HorizontalChecks;
                           })) {
        shape.decline = ensemble_detail::kMemberSplitShapeReason;
    } else if (!std::all_of(member_decoders_.begin(), member_decoders_.end(),
                            [](const auto& decoder) {
                                return decoder &&
                                       decoder
                                           ->serial_horizontal_edge_simd_active();
                            })) {
        shape.decline = ensemble_detail::kMemberSplitEdgeObjectReason;
    } else {
        // Per member order, the level pass's wave count against its
        // contiguous runs: equal on a layered order. Then the mean wave of
        // the member with the most waves.
        int most_waves = 1;
        bool layered = true;
        std::vector<int> stamp;
        std::vector<int> ends;
        for (const auto& member : members_) {
            const int waves =
                bp_simd::horizontal_wave_count(*pcm_, member.order.data());
            ensemble_detail::contiguous_wave_ends(*pcm_, member.order, stamp,
                                                  ends);
            layered = layered && static_cast<int>(ends.size()) == waves;
            most_waves = std::max(most_waves, waves);
        }
        shape.max_width = ensemble_detail::member_split_ceiling(
            static_cast<std::size_t>(pcm_->edge_count), most_waves, members);
        if (!layered) {
            shape.decline = ensemble_detail::kMemberSplitLayeredReason;
        } else if (bp_simd::kHorizontalEdgeMaxConcurrentMembers / members < 2) {
            shape.decline = ensemble_detail::kMemberSplitCeilingReason;
        } else if (shape.max_width < 2) {
            shape.decline = ensemble_detail::kMemberSplitWorkReason;
        }
    }
    member_split_shape_ = shape;
}

// One width's deal. Per member, the rows of each commuting wave of its order
// (a contiguous run; the gate admitted only layered orders) are dealt to
// `width` sub-threads by locality (a row
// goes to the thread whose edge-balanced contiguous column block holds its
// median column, so a thread's posterior lines stay mostly its own) unless
// that deal's busiest-thread load exceeds the degree-balanced (LPT) deal's by
// more than half, where LPT is kept. A thread's rows keep the order's order.
// The deal decides only who runs a row: rows of one wave share no column.
template <typename T>
void SerialScheduleEnsemble<T>::build_member_split(int width) {
    const PCM& pcm = *pcm_;
    const int checks = pcm.check_count;
    const int bits = pcm.bit_count;
    const auto degree = [&](int row) {
        return pcm.csr_ptr[static_cast<std::size_t>(row) + 1U] -
               pcm.csr_ptr[static_cast<std::size_t>(row)];
    };
    // Edge-balanced contiguous column blocks in 16-column granules.
    std::vector<int> block_of(static_cast<std::size_t>(bits), 0);
    {
        long long seen = 0;
        const long long edges = std::max(1, pcm.edge_count);
        for (int column = 0; column < bits; column += 16) {
            const int owner = static_cast<int>(std::min<long long>(
                width - 1, seen * width / edges));
            for (int bit = column; bit < std::min(bits, column + 16); ++bit) {
                block_of[static_cast<std::size_t>(bit)] = owner;
                seen += pcm.csc_ptr[static_cast<std::size_t>(bit) + 1U] -
                        pcm.csc_ptr[static_cast<std::size_t>(bit)];
            }
        }
    }
    auto split = std::make_unique<MemberSplit>();
    split->width = width;
    split->rows.reserve(members_.size() * static_cast<std::size_t>(checks));
    split->ptr.push_back(0);
    split->member_base.push_back(0);
    std::vector<int> stamp;
    std::vector<int> ends;
    std::vector<int> locality;
    std::vector<int> balanced;
    std::vector<int> by_degree;
    std::vector<long long> load(static_cast<std::size_t>(width));
    const auto busiest = [&](const std::vector<int>& owner,
                             std::span<const int> rows) {
        std::fill(load.begin(), load.end(), 0);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            load[static_cast<std::size_t>(owner[i])] += degree(rows[i]);
        }
        return *std::max_element(load.begin(), load.end());
    };
    for (const auto& member : members_) {
        ensemble_detail::contiguous_wave_ends(pcm, member.order, stamp, ends);
        // Both deals of every wave, then one choice for the member.
        std::vector<int> local_owner;
        std::vector<int> balanced_owner;
        long long local_peak = 0;
        long long balanced_peak = 0;
        for (std::size_t wave = 0; wave < ends.size(); ++wave) {
            const int first = wave == 0 ? 0 : ends[wave - 1U];
            const std::span<const int> rows(
                member.order.data() + first,
                static_cast<std::size_t>(ends[wave] - first));
            locality.assign(rows.size(), 0);
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const int start = pcm.csr_ptr[static_cast<std::size_t>(rows[i])];
                const int d = degree(rows[i]);
                locality[i] = d > 0 ? block_of[static_cast<std::size_t>(
                                          pcm.csr_ind[static_cast<std::size_t>(
                                              start + d / 2)])]
                                    : 0;
            }
            by_degree.resize(rows.size());
            std::iota(by_degree.begin(), by_degree.end(), 0);
            std::stable_sort(by_degree.begin(), by_degree.end(),
                             [&](int a, int b) {
                                 return degree(rows[static_cast<std::size_t>(a)]) >
                                        degree(rows[static_cast<std::size_t>(b)]);
                             });
            balanced.assign(rows.size(), 0);
            std::fill(load.begin(), load.end(), 0);
            for (const int i : by_degree) {
                const auto least = static_cast<std::size_t>(
                    std::min_element(load.begin(), load.end()) - load.begin());
                balanced[static_cast<std::size_t>(i)] = static_cast<int>(least);
                load[least] += degree(rows[static_cast<std::size_t>(i)]);
            }
            local_peak += busiest(locality, rows);
            balanced_peak += busiest(balanced, rows);
            local_owner.insert(local_owner.end(), locality.begin(),
                               locality.end());
            balanced_owner.insert(balanced_owner.end(), balanced.begin(),
                                  balanced.end());
        }
        const std::vector<int>& owner =
            2 * local_peak > 3 * balanced_peak ? balanced_owner : local_owner;
        for (std::size_t wave = 0; wave < ends.size(); ++wave) {
            const int begin = wave == 0 ? 0 : ends[wave - 1U];
            const int end = ends[wave];
            for (int thread = 0; thread < width; ++thread) {
                for (int i = begin; i < end; ++i) {
                    if (owner[static_cast<std::size_t>(i)] == thread) {
                        split->rows.push_back(
                            member.order[static_cast<std::size_t>(i)]);
                    }
                }
                split->ptr.push_back(static_cast<int>(split->rows.size()));
            }
        }
        split->member_base.push_back(static_cast<int>(split->ptr.size()) - 1);
    }
    // One pass-1 posterior cache and one parity row per team thread, each
    // padded to whole cache lines, and the sub-threads' bit ranges, cut on
    // 64-bit boundaries so no two share a line of the hard decision.
    int max_degree = 1;
    for (int row = 0; row < checks; ++row) {
        max_degree = std::max(max_degree, degree(row));
    }
    const std::size_t threads =
        members_.size() * static_cast<std::size_t>(width);
    const std::size_t line = 64U / sizeof(T);
    split->scratch_stride =
        (static_cast<std::size_t>(max_degree) + line - 1U) / line * line;
    split->scratch.assign(split->scratch_stride * threads, T{0});
    split->parity_stride = (static_cast<std::size_t>(checks) + 63U) / 64U * 64U;
    split->parity.assign(split->parity_stride * threads, 0);
    for (int thread = 0; thread < width; ++thread) {
        split->bits.push_back(static_cast<int>(
            static_cast<long long>(bits) * thread / width / 64 * 64));
    }
    split->bits.push_back(bits);
    split->barriers =
        std::make_unique<detail::SpinBarrier[]>(members_.size());
    for (std::size_t member = 0; member < members_.size(); ++member) {
        split->barriers[member].count = width;
    }
    member_splits_[static_cast<std::size_t>(width)] = std::move(split);
}

template <typename T>
bool SerialScheduleEnsemble<T>::horizontal_simd_eligible() const noexcept {
    // The cross-shot route is templated over the scalar type: f32 runs the
    // w8/w16 objects, f64 the w4/w8 ones. An f64 process without a usable f64
    // object has no cross-shot route at all and answers false here, exactly as
    // an f32 process without a vector object does.
    if constexpr (std::is_same_v<T, double>) {
        if (!ensemble_simd::horizontal_f64_available()) {
            return false;
        }
    }
    // The int8 member store has no float cross-shot route. Its own
    // cross-shot object is the direct family's inter-frame int8 engine, run
    // member-major and selected before this screen; a call that reaches here
    // must run the store's per-shot member loop, never a float tile, because
    // a float tile answers `precision='i8'` with a float ensemble's bytes.
    // This is the structural backstop: the dispatch sites decline by name
    // above it, and with them and this in place the batch driver's own
    // `cross_shot_simd_eligible()` guard turns any
    // surviving int8 entry into a refusal.
    if (int8_messages()) {
        return false;
    }
    // The member set is what a tile reads. A one-member object that took the
    // maintained-decoder bypass has none, so it has no cross-shot route at
    // any batch shape; a one-member object that did not (see
    // serial_ensemble_one_member_bypass_applies) owns exactly the member set
    // two members own, and is screened on the same terms they are. The
    // integer delegate has no member set either.
    if (direct_decoder_ || integer_lane_) {
        return false;
    }
    // The decoder's own `backend=` cap. Every cross-shot object is a vector
    // object, so a decoder capped at scalar has no cross-shot route at all:
    // the same answer a build without a vector object gives, and the
    // one that makes `backend='scalar'` mean what it says at execution time
    // rather than only at construction.
    // Some vector object must be admitted: the 256-bit x86 one or the
    // 128-bit NEON one. A `scalar` cap admits neither; a named `neon` cap
    // admits the NEON objects and nothing wider, so on a CPU without NEON
    // it admits none.
    if ((!backend_allows(runtime::CpuSimdBackend::Avx2) &&
         !backend_allows(runtime::CpuSimdBackend::Neon)) ||
        serial_ensemble_neon_cap_without_neon(options_.backend_forced,
                                              options_.backend_cap)) {
        return false;
    }
    // The cross-shot kernels implement neither opt-in policy. `Force`
    // has already thrown at option validation and `Auto` declines with its own
    // accurate reason above; this is the structural backstop that keeps every
    // remaining dispatch site (including the batch loop's own guard) from
    // routing a policy-on call into a kernel that would answer with the
    // default semantics.
    if (opt_in_scheduling_policy_requested()) {
        return false;
    }
    return std::all_of(
        members_.begin(), members_.end(),
        [](const SerialEnsembleMember& member) {
            return member.axis ==
                   SerialEnsembleAxis::HorizontalChecks;
        });
}

template <typename T>
bool SerialScheduleEnsemble<T>::any_axis_simd_eligible() const noexcept {
    // Both floating lanes. The vertical (bit-column) kernels carry a float64
    // twin at each ISA (AVX2 W4, AVX-512 W8, NEON W2), so an f64 member set
    // containing a vertical member is answered on this route. The integer lanes
    // are not this route's: the int16 store has its own single-axis objects and
    // its own checks.
    if (direct_decoder_ || integer_lane_) {
        return false;
    }
    if (opt_in_scheduling_policy_requested()) {
        return false;
    }
    // The decoder's own `backend=` cap. Every cross-shot object is a vector
    // object, so a decoder capped at scalar has no cross-shot route at all:
    // the same answer a build without a vector object gives, and the
    // one that makes `backend='scalar'` mean what it says at execution time
    // rather than only at construction.
    // Some vector object must be admitted: the 256-bit x86 one or the
    // 128-bit NEON one; a `scalar` cap admits neither, and nor does a named
    // `neon` cap on a CPU without NEON.
    if ((!backend_allows(runtime::CpuSimdBackend::Avx2) &&
         !backend_allows(runtime::CpuSimdBackend::Neon)) ||
        serial_ensemble_neon_cap_without_neon(options_.backend_forced,
                                              options_.backend_cap)) {
        return false;
    }
    // The vertical kernels are separately compiled AVX2 W8, AVX-512 W16 and
    // NEON W4 objects. Any one is a complete any-axis capability; a build or
    // CPU with none answers false, so Force rejects with the capability
    // message and Auto declines with its own reason.
    if (!ensemble_simd::any_axis_vertical_compiled() ||
        !ensemble_simd::any_axis_vertical_runtime_available()) {
        return false;
    }
    bool has_vertical = false;
    for (const SerialEnsembleMember& member : members_) {
        if (member.axis == SerialEnsembleAxis::VerticalBits) {
            has_vertical = true;
        } else if (member.axis != SerialEnsembleAxis::HorizontalChecks) {
            return false;
        }
    }
    return has_vertical;
}

template <typename T>
bool SerialScheduleEnsemble<T>::horizontal_force_below_active_lane_floor(
    const syndrome_detail::ZeroSyndromeClassification& classification,
    int workers) const noexcept {
    const size_t active = active_shot_count(classification);
    if (int16_messages()) {
        // Under a scalar cap every call takes the per-shot route, whatever
        // its lane count: no vector object may run, and each shot decodes on
        // the int16 scalar oracle (int16_scalar_oracle()) in the message
        // format. Every surface's batch route reads this one answer.
        //
        // Outside it the floor is the store's measured crossover
        // (runtime/call_shape.hpp): below it each shot runs the store's
        // per-shot executor (the integer member kernel on the horizontal
        // axis) at the configured message precision, T workers over shots,
        // where a sixteen-lane tile would be partly filled.
        return int16_scalar_oracle() ||
               active < integer_per_shot_crossover(workers);
    }
    if (int8_messages()) {
        // The int8 store's floor is its measured crossover too, the one
        // int8_batch_route() applies: a call below it runs the store's
        // per-shot route, and one at or above it never reaches this question
        // unanswered (its engine takes the call first).
        return active < integer_per_shot_crossover(workers);
    }
    // The eight-wide kernel and its dense export are priced per tile, so a call
    // that cannot fill a documented fraction of one tile loses to the scalar
    // backend outright. A latency policy: Force
    // still rejects an unavailable backend. The active-lane count is the
    // boundary classification's own, so nothing is scanned here.
    return active < ensemble_simd::kForcedActiveLaneFloor;
}

// The integer stores' per-shot crossover, read from the one table
// (runtime/call_shape.hpp) at this store's precision and member axis.
template <typename T>
size_t SerialScheduleEnsemble<T>::integer_per_shot_crossover(
    int workers) const noexcept {
    const bool vertical = int16_messages() ? vertical_int16_route()
                          : int8_messages() ? int8_vertical_
                                            : false;
    return runtime::integer_ensemble_per_shot_crossover(
        int16_messages()  ? runtime::KernelPrecision::I16
        : int8_messages() ? runtime::KernelPrecision::I8
                          : runtime::KernelPrecision::F32,
        vertical ? runtime::KernelSchedule::Vertical
                 : runtime::KernelSchedule::Horizontal,
        workers);
}

template <typename T>
bool SerialScheduleEnsemble<T>::integer_crossover_declines(
    size_t active_shots, int workers) const noexcept {
    // The store's cross-shot engine must be reachable for the crossover to be
    // the cause: the int16 tiles outside a scalar cap (the vertical one where
    // this build and CPU have it), the int8 engine where its kernel band is a
    // vector object and simd_mode is not Off.
    const bool reachable =
        int16_messages()
            ? !int16_scalar_oracle() &&
                  (!vertical_int16_route() ||
                   ensemble_simd::vertical_cross_shot_i16_available())
            : int8_messages() &&
                  int8_cross_shot_kernel_ != runtime::SimdKernel::Scalar &&
                  options_.simd_mode != SerialEnsembleSimdMode::Off;
    return reachable && active_shots < integer_per_shot_crossover(workers);
}

// The one async-cohort gate. Four refusals, in this order because each makes
// the next question meaningless: (1) already inside an OpenMP region (the
// cohort is one top-level team, never nested); (2) a single member (two
// workers suffice for a cohort of two or more: below one worker per member a
// stream owns a contiguous block of members); (3) a mixed-axis set with no
// more members than workers; (4) the cohort's extra state
// above the cache its streams
// share, from the shared backend decision (the per-stream state is what the
// member-major route's own gates admit; rule (a) on the enumerator). A refusal returns
// the shot partition and a stable reason. Whether the call reaches the
// cross-shot backend at all is the caller's question.
template <typename T>
typename SerialScheduleEnsemble<T>::AsyncCohortGate
SerialScheduleEnsemble<T>::async_cohort_gate(
    int thread_count, size_t shot_count,
    size_t vector_width, size_t call_active_shots,
    bool resolved) const noexcept {
    AsyncCohortGate gate;
    if (options_.execution_policy !=
        SerialEnsembleExecutionPolicy::AsyncMemberCohort) {
        return gate;
    }
#ifndef _OPENMP
    (void)thread_count;
    (void)shot_count;
    (void)vector_width;
    (void)call_active_shots;
    (void)resolved;
    gate.decline_reason = ensemble_simd::kAsyncCohortThreadFloorReason;
    return gate;
#else
    if (omp_get_level() > 0) {
        gate.decline_reason = ensemble_simd::kAsyncCohortNestedReason;
        return gate;
    }
    // The pool's activated width is still a request to the cross-shot
    // executor. Apply its runtime cap before deciding the worker floor and
    // residency, exactly as the backend does.
    // An eight-worker request under OMP_NUM_THREADS=4 must therefore price
    // the same four-stream member blocks that the backend actually runs.
    if (!resolved) {
        thread_count = ensemble_simd::horizontal_resolve_available_threads(
            thread_count,
            cross_shot_worker_hot_bytes(thread_count, call_active_shots));
    }
    // The T = 1 delegate publishes nothing: a one-worker call decodes the
    // default route's bytes at the cohort's width rule (above two members the work
    // counters may differ), and `auto_fallback_reason` is an exposed counter.
    // The read-back says ShotParallel. This precedes the floor test, which would speak first.
    if (thread_count <= 1) {
        return gate;
    }
    const size_t members = members_.size();
    if (members < 2) {
        gate.decline_reason = ensemble_simd::kAsyncCohortThreadFloorReason;
        return gate;
    }
    const bool any_axis = any_axis_simd_eligible();
    // A mixed set (both axes) with no more members than workers runs the
    // default shot partition, which keeps every worker on both axes;
    // member streams would split the axes across workers. Above that the
    // cohort keeps its blocks of members per worker.
    if (any_axis && static_cast<size_t>(thread_count) >= members &&
        std::any_of(members_.begin(), members_.end(), [](const auto& member) {
            return member.axis == SerialEnsembleAxis::HorizontalChecks;
        })) {
        gate.decline_reason = ensemble_simd::kAsyncCohortMixedSetReason;
        return gate;
    }
    ensemble_simd::HorizontalAsyncCohortShape shape;
    shape.bit_count = static_cast<size_t>(pcm_->bit_count);
    shape.check_count = static_cast<size_t>(pcm_->check_count);
    shape.edge_count = pcm_->csr_ind.size();
    shape.member_count = members;
    shape.correction_limit =
        static_cast<size_t>(options_.correction_limit);
    // The width this call runs at, resolved by the caller and handed in, so
    // the cohort's extra state is priced at the tile the driver will really
    // execute: an any-axis call runs at its resolved W8/W16 width, and an
    // all-horizontal one likewise uses the width the call-shape policy
    // resolved for this batch.
    shape.vector_width = vector_width;
    const bool int16 = int16_messages();
    // Message storage: an f64 decoder
    // configured for int16 messages still retains two-byte lane state.
    shape.scalar_bytes = int16 ? sizeof(std::int16_t) : sizeof(T);
    // Every worker of the team is a stream (the tile clamp can only lower
    // it), so the extra state is priced at the widest partition the call can
    // resolve to.
    shape.stream_count = static_cast<size_t>(thread_count);
    // The member-major team for this call, against which the extra-state model
    // counts the state that team does not hold. Same resolved
    // count the member-major partition would run and the Auto policy prices
    // its aggregate cache gate at.
    shape.thread_count = static_cast<size_t>(std::max(thread_count, 0));
    shape.shot_count = shot_count;
    // The chunk this call materialises. The gate is handed the chunk capacity
    // (bounded by the batch), which is what the engine really allocates output
    // rows and syndrome mirrors for, so the gate and the driver price the same
    // resident set.
    shape.chunk_shots = shot_count;
    // The vertical axis, charged only when this call really runs it. A mixed
    // or all-vertical member set grows eighteen further arrays per stream, and
    // they are the largest thing such a worker owns.
    // any_axis_simd_eligible() is true only for a member set that contains a
    // vertical member, so this is the same predicate.
    shape.vertical_members = any_axis;
    shape.max_column_degree = any_axis ? max_column_degree() : size_t{0};
    // `member_cutoff='arrival'` adds the table's tickets and admission words.
    shape.arrival = options_.arrival_cutoff;
    // `llr_history='round_minimum'` adds each stream's history tile.
    shape.history_plane = first_two_history();
    const auto decision =
        ensemble_simd::horizontal_async_cohort_decision(shape);
    gate.adopt = decision.adopt;
    gate.decline_reason = decision.decline_reason;
    return gate;
#endif
}

template <typename T>
void SerialScheduleEnsemble<T>::publish_non_cross_shot_executor(
    int thread_count,
    size_t shot_count,
    std::string& fallback_reason) {
    if (int16_scalar_oracle()) {
        // The one cause of every int16 per-shot call under a scalar cap,
        // named in place of the lane floor the routing read it through. The
        // per-shot loop is this store's only multi-shot shape under the cap,
        // and the fixed-point configuration counters are set, so no
        // reducer carries them up from a clone: the owner
        // publishes them here, for the bare ensemble and both pipelines.
        if (options_.collect_statistics) {
            fallback_reason = ensemble_detail::kInt16ScalarOracleReason;
            publish_fixed_point_configuration_counters();
        }
        return;
    }
    if (options_.collect_statistics &&
        integer_crossover_declines(active_shot_count(shot_class_), thread_count)) {
        // The integer stores' call-shape cause, named in place of the lane
        // floor or the Auto decline the routing read it through: the engine
        // was reachable and the call was too thin for it.
        fallback_reason = ensemble_detail::kIntegerPerShotCrossoverReason;
    }
    if (options_.execution_policy !=
        SerialEnsembleExecutionPolicy::AsyncMemberCohort) {
        return;
    }
    // This function never names an executor: it is reached only from routes
    // that did not run the cohort, and `selected_execution_policy` is the
    // executor that ran. Only the cross-shot decode's own per-chunk answer
    // promotes it. What this publishes is the reason, behind the statistics
    // flag like every other reason, so the gate is priced only behind it.
    if (!options_.collect_statistics || !fallback_reason.empty()) {
        return;
    }
    // The T = 1 delegate publishes nothing here either (the same rule as the
    // gate): a configured Async under `simd_mode = Off` would otherwise name
    // the route gate at T = 1 while the same call without the option names
    // nothing. This also settles the two silent routes (an empty batch and a
    // single `decode()` resolve to one worker or none).
    if (thread_count <= 1) {
        return;
    }
    // This route did not execute the cross-shot backend, so there is no
    // executed width to agree with: the gate is priced at the width this call
    // shape would have resolved, from the same two numbers every other site
    // resolves one from.
    const AsyncCohortGate gate = async_cohort_gate(
        thread_count, shot_count,
        any_axis_simd_eligible()
            ? resolve_any_axis_width(shot_count, thread_count)
            : resolve_cross_shot_width(shot_count, thread_count),
        active_shot_count(shot_class_));
    // A route that never reached the cross-shot backend answers with its own
    // reason first (an Auto decline, the lane floor) because that reason is the
    // cause and the cohort's absence is the consequence; this fills in only
    // when nothing else has spoken.
    fallback_reason = gate.decline_reason[0] != '\0'
                          ? gate.decline_reason
                          : ensemble_simd::kAsyncCohortRouteReason;
}

template <typename T>
ensemble_simd::HorizontalAutoPolicyDecision
SerialScheduleEnsemble<T>::horizontal_auto_decision(
    detail::SyndromeRowsView syndromes,
    int num_threads,
    const syndrome_detail::ZeroSyndromeClassification& classification)
    const {
    ensemble_simd::HorizontalAutoPolicyDecision decision;
    if (syndromes.empty()) {
        decision.fallback_reason = "the batch is empty";
        return decision;
    }
    if constexpr (std::is_same_v<T, double>) {
        if (!ensemble_simd::horizontal_f64_available()) {
            decision.fallback_reason =
                ensemble_simd::kHorizontalF64NoObjectReason;
            return decision;
        }
    }
    if (direct_decoder_) {
        decision.fallback_reason =
            "a one-member ensemble runs its plain decoder";
        return decision;
    }
    if (integer_lane_) {
        decision.fallback_reason = ensemble_detail::kIntegerLaneReason;
        return decision;
    }
    if (int16_scalar_oracle()) {
        // A scalar cap leaves the int16 store its scalar oracle only.
        decision.fallback_reason = ensemble_detail::kInt16ScalarOracleReason;
        return decision;
    }
    if (int8_messages()) {
        // The int8 member store's own cross-shot route (the direct family's
        // int8 inter-frame engine run member-major) is decided
        // before this pricing runs, so a call that reaches here had no
        // reachable engine, one shot, or vertical members: the batch runs the
        // int8 member loop per shot, and Auto must never answer the store's
        // shots through a float tile.
        decision.fallback_reason =
            ensemble_simd::kInt8StoreNoCrossShotReason;
        return decision;
    }
    // Checked before the eligibility screen so the reported reason is
    // the accurate one. `Auto` is a latency policy that must never change an
    // answer, and the cross-shot kernels answer with the default semantics, so
    // an opt-in policy is a decline.
    if (opt_in_scheduling_policy_requested()) {
        decision.fallback_reason =
            "automatic SIMD does not implement the opt-in checkpoint policy";
        return decision;
    }
    const bool any_axis = any_axis_simd_eligible();
    if (!horizontal_simd_eligible() && !any_axis) {
        decision.fallback_reason =
            "automatic SIMD requires a horizontal or vertical member set with "
            "a usable SIMD object";
        return decision;
    }

    // The width the selected backend tiles at: the
    // complete-tile-per-worker rejection below and the Auto policy's
    // occupancy/hot-state pricing must both speak about real tiles. An
    // any-axis call asks its own width rule: vertical state is never routed
    // through the horizontal traits at either width, and the vertical hot
    // state the cache half prices is not the horizontal one.
    // The executed chunk partition is sized for the finaliser pool's target,
    // as prepare_simd_finalisers() resolves it; the team that runs it is that
    // target narrowed to what the OpenMP runtime gives, as the backend
    // narrows it. The per-worker tile and work terms price the team.
    const int requested_workers = std::max(1, std::min(
        resolve_thread_count(num_threads), static_cast<int>(syndromes.shots)));
    const size_t call_active_shots = active_shot_count(classification);
    const int partition_workers = std::max(
        1, finaliser_pool_.target(static_cast<size_t>(requested_workers),
                                  requested_workers));
    const size_t worker_count = static_cast<size_t>(
        ensemble_simd::horizontal_resolve_available_threads(
            partition_workers,
            cross_shot_worker_hot_bytes(partition_workers,
                                        call_active_shots)));
    const size_t kWidth =
        any_axis ? resolve_any_axis_width(call_active_shots,
                                          resolve_thread_count(num_threads))
                 : resolve_cross_shot_width(call_active_shots,
                                            resolve_thread_count(num_threads));
    // Even an all-nonzero batch cannot give every requested worker one tile.
    // Reject this dominant latency shape before the CPUID/cache-policy work
    // an eligible dense call needs.
    if (syndromes.shots / kWidth < worker_count) {
        decision.fallback_reason =
            "an active chunk has no complete SIMD tile per worker";
        return decision;
    }

    const auto capabilities =
        ensemble_simd::horizontal_backend_capabilities();
    // The narrow object of this build: the 256-bit one on x86, the 128-bit
    // NEON one on AArch64.
    if (!capabilities.avx2_compiled && !capabilities.neon_compiled) {
        decision.fallback_reason =
            "no horizontal SIMD object was compiled for this architecture";
        return decision;
    }
    if (!capabilities.avx2_runtime && !capabilities.neon_runtime) {
        decision.fallback_reason =
            capabilities.neon_compiled
                ? "NEON is unavailable to the serial-ensemble backend in this "
                  "process (LDPC_SIMD_BACKEND caps it)"
                : "AVX2 with OS YMM state is unavailable to the serial-ensemble "
                  "backend in this process (the CPU lacks it or "
                  "LDPC_SIMD_BACKEND caps it)";
        return decision;
    }
    // A 128-bit register holds two or four shots. The columns of one shot fill
    // it as well, and so do its rows from about forty entries on. A team keeps
    // the float64 lanes, where a hard shot shares its thread with others.
    if (capabilities.neon_compiled && !int16_messages() &&
        (sizeof(T) == sizeof(float) || worker_count == 1) &&
        (any_axis || pcm_->csr_ind.size() >=
                         size_t{40} * static_cast<size_t>(pcm_->check_count))) {
        decision.fallback_reason =
            "one shot fills the 128-bit registers of this backend";
        return decision;
    }

    ensemble_simd::HorizontalAutoPolicyInput policy;
    policy.worker_count = worker_count;
    policy.vector_width = kWidth;
    // This instance's lane size: an f64 lane is eight bytes, so its hot state
    // is priced at the bytes it really occupies.
    policy.scalar_bytes = sizeof(T);
    // Every cross-shot call refills its lanes, so the deep-iteration band,
    // whose premise is a non-refilling tile's occupancy decay, is not read.
    policy.lane_refill = true;
    // The executor this call would run, for the thin long-row clause.
    policy.member_streams =
        async_cohort_gate(static_cast<int>(worker_count),
                          call_active_shots, kWidth,
                          call_active_shots)
            .adopt;
    policy.member_count = members_.size();
    // `llr_history='round_minimum'` adds each worker's history tile.
    policy.history_plane = first_two_history();
    policy.check_count =
        static_cast<size_t>(pcm_->check_count);
    policy.bit_count =
        static_cast<size_t>(pcm_->bit_count);
    policy.edge_count = pcm_->csr_ind.size();
    if (logical_enabled_) {
        policy.logical_count =
            static_cast<size_t>(logical_pcm_.check_count);
        policy.logical_edge_count =
            logical_pcm_.csr_ind.size();
    }
    // The finaliser below opts into consumed posterior rows plus full-member
    // hard/finite metadata. Int16 remains Force-only and does not reach this
    // float Auto model; it keeps its own conservative chunk sizing.
    policy.compact_retirement_payload = true;
    policy.compact_posterior_members = compact_posterior_member_count();
    policy.max_iterations =
        static_cast<size_t>(options_.bp.max_iterations);
    if (any_axis) {
        size_t vertical_members = 0;
        for (const SerialEnsembleMember& member : members_) {
            if (member.axis == SerialEnsembleAxis::VerticalBits) {
                ++vertical_members;
            }
        }
        policy.vertical_member_count = vertical_members;
        policy.max_column_degree = max_column_degree();
    }
    policy.reported_l2_bytes =
        ensemble_simd::horizontal_reported_l2_cache_bytes();
    policy.reported_l3_bytes =
        ensemble_simd::horizontal_reported_l3_cache_bytes();

    // The call's classification, produced once by the validation pass. The
    // per-chunk terms below are re-derived at every rung of the span ladder, so
    // even one O(batch x checks) scan here would make the mirror's cost grow
    // with the ladder; this route performs none.
    policy.nonzero_shots = call_active_shots;

    // Mirror the execution path exactly: same function, same arguments,
    // including the span the adopted decode will execute at.
    const auto describe_chunk = [&](size_t chunk_capacity,
                                    ensemble_simd::HorizontalAutoPolicyInput& rung) {
            rung.min_complete_tiles_per_worker =
                std::numeric_limits<size_t>::max();
            for (size_t chunk_begin = 0;
                 chunk_begin < syndromes.shots;
                 chunk_begin += chunk_capacity) {
                const size_t chunk_size = std::min(
                    chunk_capacity, syndromes.shots - chunk_begin);
                rung.max_chunk_shots =
                    std::max(rung.max_chunk_shots, chunk_size);
                const size_t chunk_nonzero = active_shot_count(
                    classification, chunk_begin, chunk_size);
                if (chunk_nonzero == 0) {
                    continue;
                }
                ++rung.active_chunks;
                rung.dense_tiles +=
                    (chunk_nonzero + kWidth - 1U) / kWidth;
                // The tail is not the call's shape. A batch that does not
                // divide by the chunk capacity ends in one short chunk; the
                // gate this feeds asks whether the team starves, and a tail
                // narrower than the team costs at most that tail. Judged
                // only when it is the whole call (one chunk).
                const bool ragged_tail =
                    chunk_size < chunk_capacity && chunk_begin != 0;
                if (ragged_tail) {
                    continue;
                }
                const size_t complete_per_worker =
                    (chunk_nonzero / kWidth) / rung.worker_count;
                rung.min_complete_tiles_per_worker = std::min(
                    rung.min_complete_tiles_per_worker,
                    complete_per_worker);
            }
            // No chunk was judged: either nothing is active at all, or the
            // only active chunk was the tail this rung set aside. Both read
            // zero: the gate must not see the sentinel.
            if (rung.active_chunks == 0 ||
                rung.min_complete_tiles_per_worker ==
                    std::numeric_limits<size_t>::max()) {
                rung.min_complete_tiles_per_worker = 0;
            }
            if (simd_output_) {
                rung.compact_output_growth_bytes =
                    ensemble_simd::horizontal_compact_output_growth_bytes(
                        *simd_output_, rung.max_chunk_shots, members_.size(),
                        static_cast<size_t>(pcm_->bit_count),
                        options_.collect_statistics,
                        compact_posterior_member_count());
            }
    };
    const size_t cohort_limit =
        call_memory_.known
            ? cohort_chunk_limit(partition_workers,
                                 call_active_shots)
            : std::numeric_limits<size_t>::max();
    return ensemble_simd::horizontal_auto_policy_over_span_ladder(
        policy, [&](size_t span_target_tiles,
                    ensemble_simd::HorizontalAutoPolicyInput& rung) {
            const size_t chunk_capacity =
                ensemble_simd::horizontal_chunk_capacity(
                    static_cast<size_t>(partition_workers),
                    members_.size(),
                    static_cast<size_t>(pcm_->bit_count),
                    static_cast<size_t>(pcm_->check_count),
                    static_cast<size_t>(options_.correction_limit),
                    // The store's span and lane bytes, as the executed chunk
                    // selects them. The int16 store is Force-only outside a
                    // scalar cap, so it never reaches this price; the
                    // selectors keep the two partitions equal if it does.
                    ensemble_simd::horizontal_store_span_target_tiles(
                        int16_messages(), span_target_tiles),
                    // Auto prices (and below, executes) the BudgetLast clamp
                    // order; see batch_decode_horizontal_simd()'s contract.
                    ensemble_simd::HorizontalChunkFloorPolicy::BudgetLast,
                    int16_messages() ? sizeof(std::int16_t) : sizeof(T),
                    chunk_budget_bytes(),
                    0,
                    compact_posterior_member_count());
            // The call's one memory reading, the same at every rung: a chunk
            // sized from a known allowance is capped at the call's whole
            // share, cap_bytes + flush_bytes.
            // Tiles at the call's width, so a degraded chunk still holds one
            // complete tile per worker.
            const auto resolved = resolve_chunk(
                chunk_capacity, syndromes.shots, kWidth,
                static_cast<size_t>(partition_workers), cohort_limit);
            rung.call_byte_cap =
                resolved.known
                    ? std::max(ensemble_simd::kForcedChunkByteCeiling,
                               ensemble_simd::chunk_sizing_detail::saturating_add(
                                   resolved.cap_bytes, resolved.flush_bytes))
                    : size_t{0};
            // Such a chunk prices every shot failing (chunk_staging_price());
            // the estimate charges the same staging, so estimate and price
            // agree and the team terms get the flush bound's headroom.
            if (resolved.known) {
                rung.extra_bytes_per_shot =
                    ensemble_simd::chunk_sizing_detail::saturating_add(
                        rung.extra_bytes_per_shot, chunk_staging_price());
            }
            describe_chunk(resolved.shots, rung);
        });
}

#include "serial_ensemble_chunk_memory.inc"

template <typename T>
void SerialScheduleEnsemble<T>::prepare_horizontal_simd() {
    ++preparations_;
    const bool any_axis = any_axis_simd_eligible();
    // The int16 scalar oracle reads the same orders, quantised prior and
    // output block as the tile, so a scalar cap prepares them too.
    if (!horizontal_simd_eligible() && !any_axis && !int16_scalar_oracle()) {
        LDPC_THROW(
            "ensemble preparation requires an eligible horizontal or any-axis SIMD route or the int16 scalar oracle");
    }
    const size_t checks = static_cast<size_t>(pcm_->check_count);
    const size_t bits = static_cast<size_t>(pcm_->bit_count);
    // One uniform stride serves both axes, so one member_schedule() resolves
    // both: a horizontal member's order is a check permutation, a vertical
    // member's a bit permutation, and the block is laid out at the wider of
    // the two. The slack past a member's own dimension is never read (every
    // backend bounds its scans by the member's axis) and is zero-filled.
    any_axis_order_stride_ = any_axis ? std::max(checks, bits) : checks;
    const size_t stride = any_axis_order_stride_;
    if (stride != 0 &&
        members_.size() >
            std::numeric_limits<size_t>::max() / stride) {
        LDPC_THROW("horizontal SIMD order allocation size overflow");
    }
    horizontal_member_orders_.assign(members_.size() * stride, 0);
    any_axis_member_axes_.clear();
    if (any_axis) {
        any_axis_member_axes_.resize(members_.size());
    }
    if (stride != 0) {
        for (size_t member = 0; member < members_.size(); ++member) {
            const std::vector<int>& order = members_[member].order;
            std::copy(
                order.begin(),
                order.end(),
                horizontal_member_orders_.begin() +
                    static_cast<std::ptrdiff_t>(member * stride));
            if (any_axis) {
                any_axis_member_axes_[member] = static_cast<uint8_t>(
                    members_[member].axis == SerialEnsembleAxis::VerticalBits
                        ? ensemble_simd::BatchMemberAxis::VerticalBits
                        : ensemble_simd::BatchMemberAxis::HorizontalChecks);
            }
        }
    }

    // Pair plans for the backend ABI. Built here, once per prepared batch
    // shape, from the same orders the block above ships: it is the
    // compiled form of that order. Horizontal-only: a commuting pair is a
    // pair of check rows.
    horizontal_member_pair_plan_.clear();
    horizontal_member_pair_steps_.clear();
    horizontal_member_pair_stride_ = 0;
    if (!any_axis && checks != 0) {
        if (members_.size() > std::numeric_limits<size_t>::max() /
                                  (checks * 2U)) {
            LDPC_THROW("horizontal SIMD pair plan allocation size overflow");
        }
        horizontal_member_pair_stride_ = checks * 2U;
        horizontal_member_pair_plan_.assign(
            members_.size() * horizontal_member_pair_stride_, -1);
        horizontal_member_pair_steps_.assign(members_.size(), 0);
        std::vector<int> stamp_scratch;
        std::vector<int> member_plan;
        uint64_t total_pairs = 0;
        for (size_t member = 0; member < members_.size(); ++member) {
            total_pairs += static_cast<uint64_t>(
                bp::build_serial_row_pair_plan(
                    pcm_->csr_ptr.data(),
                    pcm_->csr_ind.empty() ? nullptr : pcm_->csr_ind.data(),
                    members_[member].order,
                    pcm_->bit_count,
                    stamp_scratch,
                    member_plan));
            // A member whose plan was declined ships a step count of zero,
            // which the ABI reads as "no plan for this member": it keeps the
            // plain row loop while its cohort siblings run the fused body. One
            // generated cohort routinely contains both: member 0 walks the
            // identity order and the rest walk near-random permutations.
            horizontal_member_pair_steps_[member] =
                static_cast<int>(member_plan.size() / 2U);
            std::copy(
                member_plan.begin(),
                member_plan.end(),
                horizontal_member_pair_plan_.begin() +
                    static_cast<std::ptrdiff_t>(
                        member * horizontal_member_pair_stride_));
        }
        if (total_pairs == 0U) {
            // Nothing anywhere in the set fuses; drop the arrays entirely so
            // the backends take the plain loop with no plan indirection.
            horizontal_member_pair_plan_.clear();
            horizontal_member_pair_plan_.shrink_to_fit();
            horizontal_member_pair_steps_.clear();
            horizontal_member_pair_stride_ = 0;
        }
    }

    if (any_axis) {
        any_axis_scratch_ =
            std::make_unique<AnyAxisScratch>();
    } else {
        simd_scratch_ =
            std::make_unique<ensemble_simd::HorizontalBatchScratch<T>>();
    }
    simd_output_ =
        std::make_unique<ensemble_simd::HorizontalBatchOutput<T>>();
    chunk_block_shots_ = 0;
    if (int16_messages()) {
        // The int16 route runs the same driver through a sibling view at the
        // message type, so it needs its own scratch and its own dense output
        // block. Both are allocated only when the format is configured.
        build_fixed_point_state();
        simd_scratch_i16_ =
            std::make_unique<ensemble_simd::HorizontalBatchScratchI16>();
        simd_output_i16_ =
            std::make_unique<ensemble_simd::HorizontalBatchOutputI16>();
    }
}

template <typename T>
void SerialScheduleEnsemble<T>::ensure_selected_cross_shot_simd_prepared() {
    if (vertical_int16_route()) {
        // Force prepares this route eagerly at
        // construction. The check stands here because
        // both repair pipelines enter through a separate
        // batch driver and must name this storage.
        if (!vertical_i16_scratch_ || !simd_output_i16_) {
            LDPC_THROW("the vertical int16 route was not prepared");
        }
        return;
    }
    if (!simd_scratch_ && !any_axis_scratch_) {
        // Auto reaches this allocation only after the complete call shape
        // passed the conservative policy. Force is normally already prepared.
        prepare_horizontal_simd();
    }
}

// The quantisation happens once, here. `nearbyint`
// plus a symmetric saturate is the rule for a prior that stands alone; a
// prior that shares its column with another bit goes through the
// rank-preserving quantiser instead (bp_prior_rank.hpp), which
// keeps unequal priors unequal and in order on structurally identical
// columns. That is unconditional for every integer message precision (an
// alphabet that silently ties two distinguishable variables is a
// defect of the quantiser) and it never runs at a float
// precision, so the float instruction stream and its bytes are untouched.
// The saturations are recorded from the final codes because a prior that
// clipped is the first thing to look at when an integer run loses accuracy,
// and the count is free at this point.
template <typename T>
void SerialScheduleEnsemble<T>::build_fixed_point_state() {
    fixed_point_plan_ = ensemble_simd::FixedPointPlan{};
    fixed_point_plan_.degree_one_magnitude =
        ensemble_simd::fixed_point_degree_one_magnitude(
            options_.message_frac_bits);
    fixed_point_plan_.normalization_q15 =
        ensemble_simd::fixed_point_normalization_q15(
            static_cast<double>(options_.bp.min_sum_normalization));
    quantised_min_sum_offset_ = ensemble_simd::fixed_point_quantize_offset(
        static_cast<double>(options_.bp.min_sum_offset),
        options_.message_frac_bits);
    quantised_min_sum_clamp_ = ensemble_simd::fixed_point_quantize_clamp(
        static_cast<double>(options_.bp.min_sum_clamp),
        options_.message_frac_bits);

    // A clone holds its source's codes.
    if (channel_llrs_i16_.empty()) store_priors(quantise_priors<std::int16_t>(channel_llrs_));
}

// The columns are grouped once for a matrix, and every channel is ranked in
// them.
template <typename T>
template <typename Code>
typename SerialScheduleEnsemble<T>::template QuantisedPriors<Code>
SerialScheduleEnsemble<T>::quantise_priors(const std::vector<T>& llrs) {
    constexpr bool kInt16 = std::is_same_v<Code, std::int16_t>;
    const int frac_bits = kInt16 ? options_.message_frac_bits : int8_frac_bits_;
    const Code mag_max = kInt16 ? static_cast<Code>(ensemble_simd::kFixedPointMagnitudeMax)
                                : static_cast<Code>(int8_mag_max_);
    QuantisedPriors<Code> priors;
    priors.codes.resize(llrs.size());
    for (size_t bit = 0; bit < llrs.size(); ++bit) {
        priors.codes[bit] = ensemble_simd::detail::prior_rank_nearest<Code>(
            static_cast<double>(llrs[bit]), frac_bits, mag_max);
    }
    if (pcm_->bit_count > 1 && pcm_->check_count > 0) {
        if (!prior_columns_) {
            prior_columns_ = std::make_shared<const ensemble_simd::detail::IdenticalColumnGroups>(
                ensemble_simd::detail::identical_column_groups(
                    pcm_->check_count, pcm_->bit_count, pcm_->csr_ptr, pcm_->csr_ind));
        }
        ensemble_simd::PriorRankScratch scratch;
        scratch.prepare(*prior_columns_);
        priors.rank = ensemble_simd::detail::prior_rank_split_prepared(
            *prior_columns_, std::span<const T>(llrs), frac_bits, mag_max,
            std::span<Code>(priors.codes), scratch);
    }
    for (const Code code : priors.codes) {
        priors.saturations += code == mag_max || code == -mag_max;
    }
    return priors;
}

template <typename T>
template <typename Code>
void SerialScheduleEnsemble<T>::store_priors(const QuantisedPriors<Code>& priors) {
    if constexpr (std::is_same_v<Code, std::int16_t>) {
        channel_llrs_i16_.resize(priors.codes.size());
        std::copy(priors.codes.begin(), priors.codes.end(), channel_llrs_i16_.begin());
        if (vertical_i16_scratch_) vertical_i16_scratch_->priors_changed();
    } else {
        int8_geometry_->prior.resize(priors.codes.size());
        std::copy(priors.codes.begin(), priors.codes.end(), int8_geometry_->prior.begin());
        if (!int8_vertical_workspaces_.empty()) {
            place_int8_vertical_priors();
        }
    }
    prior_rank_report_ = priors.rank;
    quantised_prior_saturations_ = priors.saturations;
}

// The `quantization` readback of the store's codes: the serial store at the
// configured (Int16) or resolved (Int8) count, in place at Int16, which has no
// sentinel, and at Int8 without the sticky posterior.
template <typename T>
void SerialScheduleEnsemble<T>::build_quantization_report() const {
    const std::vector<double> priors(channel_llrs_.begin(), channel_llrs_.end());
    quantization::QuantizationFormat format;
    quantization::QuantizationTransform transform;
    if (int8_messages()) {
        format.precision = quantization::QuantizationPrecision::Int8;
        format.total_bits = 8;
        format.fractional_bits = int8_frac_bits_;
        format.magnitude = int8_mag_max_;
        transform.offset = int8_offset_q_;
        transform.degree_one =
            bpsimd::LaneTraits<std::int8_t>::degree_one_mag(int8_mag_max_, int8_frac_bits_);
        transform.normalization_q15 = static_cast<int>(int8_norm_q15_);
        quantization_report_ = quantization::make_rank_preserving_report<std::int8_t>(
            pcm_->check_count, pcm_->csr_ptr, pcm_->csr_ind, priors, channel_llrs_i8_, format,
            options_.sticky_posterior ? quantization::QuantizationRouteKind::BpFrozen
                                      : quantization::QuantizationRouteKind::BpInPlace,
            transform, prior_rank_report_);
        return;
    }
    format.precision = quantization::QuantizationPrecision::Int16;
    format.total_bits = 16;
    format.fractional_bits = options_.message_frac_bits;
    format.magnitude = ensemble_simd::kFixedPointMagnitudeMax;
    transform.offset = quantised_min_sum_offset_;
    transform.clamp = quantised_min_sum_clamp_;
    transform.degree_one = fixed_point_plan_.degree_one_magnitude;
    transform.normalization_q15 = fixed_point_plan_.normalization_q15;
    quantization_report_ = quantization::make_rank_preserving_report<std::int16_t>(
        pcm_->check_count, pcm_->csr_ptr, pcm_->csr_ind, priors,
        std::span<const std::int16_t>(channel_llrs_i16_), format,
        quantization::QuantizationRouteKind::BpInPlace, transform, prior_rank_report_);
}

// Every field of the sibling view is the float view's, except the four the
// message format owns.
template <typename T>
ensemble_simd::HorizontalBatchInputI16
SerialScheduleEnsemble<T>::make_int16_input(
    const ensemble_simd::HorizontalBatchInput<T>& source) const {
    ensemble_simd::HorizontalBatchInputI16 result;
    result.check_count = source.check_count;
    result.bit_count = source.bit_count;
    result.edge_count = source.edge_count;
    result.csr_ptr = source.csr_ptr;
    result.csr_ind = source.csr_ind;
    result.csc_ptr = source.csc_ptr;
    result.csc_ind = source.csc_ind;
    result.allow_zero_syndrome_shortcut = allow_zero_syndrome_shortcut_;
    result.channel_llrs =
        channel_llrs_i16_.empty() ? nullptr : channel_llrs_i16_.data();
    result.syndromes = source.syndromes;
    result.shot_count = source.shot_count;
    result.syndrome_stride = source.syndrome_stride;
    result.syndromes_packed = source.syndromes_packed;
    result.syndrome_packed_stride = source.syndrome_packed_stride;
    result.shot_is_nonzero = source.shot_is_nonzero;
    result.member_orders = source.member_orders;
    result.member_count = source.member_count;
    result.member_order_stride = source.member_order_stride;
    result.member_pair_plan = source.member_pair_plan;
    result.member_pair_steps = source.member_pair_steps;
    result.member_pair_plan_stride = source.member_pair_plan_stride;
    result.member_processing_order = source.member_processing_order;
    result.correction_limit = source.correction_limit;
    result.max_iterations = source.max_iterations;
    result.vector_width = source.vector_width;
    // The transform in the message format: quantised steps for the offset and
    // the clamp, the Q0.15 scale in the plan. `min_sum_normalization` stays at
    // one: it has no int16 spelling.
    result.min_sum_offset = quantised_min_sum_offset_;
    result.min_sum_normalization = 1;
    result.min_sum_clamp = quantised_min_sum_clamp_;
    result.fixed_point = fixed_point_plan_;
    result.collect_statistics = source.collect_statistics;
    result.thread_count = source.thread_count;
    result.worker_hot_bytes = source.worker_hot_bytes;
    result.schedule_flags = source.schedule_flags;
    return result;
}

// ---------------------------------------------------------------------------
// Batch-one node-as-lane adoption and execution
// ---------------------------------------------------------------------------

template <typename T>
const ensemble_simd::HorizontalNodeLanePolicyDecision&
SerialScheduleEnsemble<T>::node_lane_decision() {
    if (node_lane_resolved_) {
        return node_lane_decision_;
    }
    node_lane_resolved_ = true;
    node_lane_decision_ = {};
    ++preparations_;

    // Only per-object constants may enter the cached decision. The call-shape
    // confinement (`node_lane_allowed_`) flips on the same object between a
    // batch-of-one call and a multi-shot batch, so it is a
    // use-time check in run_multi_member_node_lane().
    const bool enabled =
        options_.node_lane_mode == SerialEnsembleNodeLaneMode::Auto;
    if (int8_messages()) {
        // The int8 store has its own node lane, and its own
        // decision, taken at preparation by select_int8_node_lane().
        // What is published here is that decision; a float
        // route has its own pricing, which the store must
        // never answer through: `adopt` is reported as the
        // empty reason, and a decline carries the sentence
        // the lane's own gate produced.
        node_lane_decision_.adopt = int8_node_lane_;
        node_lane_decision_.decline_reason =
            int8_node_lane_ ? "" : int8_node_lane_reason_;
        return node_lane_decision_;
    }
    if (options_.member_repair_rows) {
        // The node lane folds members 0 and 1's planes only.
        node_lane_decision_.decline_reason =
            "repair_each_member keeps every member's plane on the member loop";
        return node_lane_decision_;
    }
    if constexpr (std::is_same_v<T, double>) {
        // The Int16 store's node-lane objects exist on the f32 lane only; an
        // Int16-on-f64 decoder keeps the route it has (the integer member
        // team) and this decision says why by name.
        if (int16_messages()) {
            node_lane_decision_.decline_reason =
                ensemble_simd::kNodeLaneF64Reason;
            return node_lane_decision_;
        }
    }
    ensemble_simd::HorizontalNodeLanePolicyInput policy;
    policy.enabled = enabled;
    // The capability half is asked at the precision that will run. The
    // geometry and layout below are precision-independent: they are
    // functions of the graph, member orders and width, so every message
    // precision tiles identically and shares
    // horizontal_node_lane_policy(). The policy parameters are
    // precision-keyed below because the alternative kernel being priced is
    // different. The objects differ too (the int16 twin's zmm object needs
    // AVX512BW/VL on top of F+DQ), so a machine can carry one and not another.
    if constexpr (std::is_same_v<T, double>) {
        policy.compiled = ensemble_simd::horizontal_node_lane_f64_compiled();
        policy.runtime_available =
            ensemble_simd::horizontal_node_lane_f64_runtime_available();
    } else {
        policy.compiled =
            int16_messages()
                ? ensemble_simd::horizontal_node_lane_i16_compiled()
                : ensemble_simd::horizontal_node_lane_compiled();
        policy.runtime_available =
            int16_messages()
                ? ensemble_simd::horizontal_node_lane_i16_runtime_available()
                : ensemble_simd::horizontal_node_lane_runtime_available();
    }
    policy.shot_count = 1;
    policy.member_count = members_.size();
    policy.check_count = static_cast<size_t>(pcm_->check_count);
    // The lane count is the width the layout tiles at: sixteen f32 nodes or
    // eight f64 ones per zmm on x86, four or two per NEON register. The
    // adoption clauses below scale with it.
    policy.vector_width =
        std::is_same_v<T, double>
            ? ensemble_simd::horizontal_node_lane_f64_vector_width()
        : int16_messages()
            ? ensemble_simd::horizontal_node_lane_i16_vector_width()
            : ensemble_simd::horizontal_node_lane_vector_width();
    // The adoption rule is asked at the precision that will run, because the
    // rule prices this geometry against the alternative kernel and the two
    // precisions do not have the same alternative. At float32 it is the scalar
    // member kernel; at Int16 it is the integer member kernel, which costs more
    // instructions, so the same geometry is worth adopting further out. The
    // int16 pair waives the mean-wave clause and carries one padding
    // ceiling; the layouts, the shape and the policy function are shared.
    // Both x86 f32 objects carry the row-length ceiling
    // (kNodeLaneAvx2MeanRowDegreeCeiling): the zmm object keeps sixteen rows'
    // posterior lines live through a tile as the two-halves AVX2 object keeps
    // eight per half. The NEON object does not.
    if (std::is_same_v<T, float> && !int16_messages() &&
        (ensemble_simd::horizontal_node_lane_avx512_usable() ||
         ensemble_simd::horizontal_node_lane_avx2_usable())) {
        policy.mean_row_degree_ceiling =
            ensemble_simd::kNodeLaneAvx2MeanRowDegreeCeiling;
    }
    if (int16_messages()) {
        policy.mean_wave_denominator = 0;
        policy.padding_ceiling_numerator =
            ensemble_simd::kNodeLaneI16PaddingCeilingNumerator;
        policy.padding_ceiling_denominator =
            ensemble_simd::kNodeLaneI16PaddingCeilingDenominator;
        // Where the member team runs its wide rows on the word-lane edge-row
        // object, the row-length ceiling applies (kNodeLaneI16MeanRowDegree
        // Ceiling): past it that object is the faster int16 kernel.
        if (ensemble_simd::edge_row_i16_tier(
                ensemble_detail::int16_member_edge_lanes(
                    options_.node_lane_mode,
                    options_.backend_forced &&
                        options_.backend_cap == runtime::CpuSimdBackend::Avx512,
                    backend_allows(runtime::CpuSimdBackend::Avx2),
                    backend_allows(runtime::CpuSimdBackend::Neon))) !=
            runtime::CpuSimdBackend::Scalar) {
            policy.mean_row_degree_ceiling =
                ensemble_simd::kNodeLaneI16MeanRowDegreeCeiling;
        }
    }

    // Cheap screens first: never build a layout for a shape that cannot adopt.
    // horizontal_simd_eligible() is the store (float or int16), member-set and
    // all-horizontal requirement the cross-shot backends have; the node-lane
    // kernel has no vertical form.
    if (!enabled || !policy.compiled || !policy.runtime_available) {
        node_lane_decision_ =
            ensemble_simd::horizontal_node_lane_policy(policy);
        // The two capability sentences name the object that is missing, and at
        // this precision that is the int16 twin with its wider ISA
        // requirement. A reader told "no AVX-512" on a machine that has
        // AVX-512 would look in the wrong place.
        if (int16_messages()) {
            // By content: the decision was built in another translation
            // unit, and equal literals need not share an address.
            const std::string_view reason = node_lane_decision_.decline_reason;
            if (reason == ensemble_simd::kNodeLaneNotCompiledReason) {
                node_lane_decision_.decline_reason =
                    ensemble_simd::kNodeLaneI16NotCompiledReason;
            } else if (reason == ensemble_simd::kNodeLaneNoRuntimeReason) {
                node_lane_decision_.decline_reason =
                    ensemble_simd::kNodeLaneI16NoRuntimeReason;
            }
        }
        return node_lane_decision_;
    }
    // The node-lane kernel implements neither opt-in policy.
    if (opt_in_scheduling_policy_requested()) {
        node_lane_decision_.decline_reason =
            ensemble_simd::kNodeLaneCheckpointPolicyReason;
        return node_lane_decision_;
    }
    if (!horizontal_simd_eligible() || pcm_->check_count == 0 ||
        pcm_->bit_count == 0 || pcm_->csr_ind.empty() ||
        pcm_->csr_ind.size() >
            static_cast<size_t>(std::numeric_limits<int>::max())) {
        node_lane_decision_.decline_reason =
            ensemble_simd::kNodeLaneShapeReason;
        return node_lane_decision_;
    }

    // Measuring the two structural clauses means building the layouts, so
    // build them, then keep them if the policy adopts.
    //
    // The catch below is ineligibility only. Everything the layout builders
    // reject (a vector width outside [1, 32], any other structural refusal)
    // arrives as the `std::runtime_error` that `LDPC_THROW` (core/error.hpp)
    // raises, and the right answer to all of those is the same: decline the
    // route and decode on the scalar one. A failure is a different thing and is
    // no decline: `std::bad_alloc` from the resizes and the two `make_unique`s,
    // `std::length_error` from a size computation, and any logic error from a
    // broken invariant all propagate to the caller: a swallow-all handler would
    // turn an out-of-memory batch into a silent scalar decode.
    try {
        const size_t checks = static_cast<size_t>(pcm_->check_count);
        node_lane_member_orders_.resize(members_.size() * checks);
        for (size_t member = 0; member < members_.size(); ++member) {
            std::copy(members_[member].order.begin(),
                      members_[member].order.end(),
                      node_lane_member_orders_.begin() +
                          static_cast<std::ptrdiff_t>(member * checks));
        }
        ensemble_simd::HorizontalBatchInput<T> shape_input;
        shape_input.check_count = pcm_->check_count;
        shape_input.bit_count = pcm_->bit_count;
        shape_input.edge_count =
            static_cast<int>(pcm_->csr_ind.size());
        shape_input.csr_ptr = pcm_->csr_ptr.data();
        shape_input.csr_ind = pcm_->csr_ind.data();
        shape_input.allow_zero_syndrome_shortcut = allow_zero_syndrome_shortcut_;
        shape_input.channel_llrs = channel_llrs_.data();
        shape_input.syndromes = nullptr;
        shape_input.shot_count = 0;
        shape_input.syndrome_stride = checks;
        shape_input.member_orders = node_lane_member_orders_.data();
        shape_input.member_count = static_cast<int>(members_.size());
        shape_input.member_order_stride = checks;
        shape_input.correction_limit = options_.correction_limit;
        shape_input.max_iterations = options_.bp.max_iterations;
        shape_input.min_sum_offset = options_.bp.min_sum_offset;
        shape_input.min_sum_normalization =
            options_.bp.min_sum_normalization;
        shape_input.min_sum_clamp = options_.bp.min_sum_clamp;
        // The shape is the same either way (the tiler reads the graph, the
        // orders and the width and nothing else), so the two arms differ only
        // in which storage they build and which capability they were gated on
        // above. `make_int16_input` is the same one function the batch route
        // uses, so the prepared view and the executed one cannot describe
        // different calls.
        std::unique_ptr<ensemble_simd::HorizontalNodeLaneScratchF32> scratch;
        std::unique_ptr<ensemble_simd::HorizontalNodeLaneScratchF64>
            scratch_f64;
        std::unique_ptr<ensemble_simd::HorizontalNodeLaneScratchI16>
            scratch_i16;
        if constexpr (std::is_same_v<T, double>) {
            scratch_f64 = std::make_unique<
                ensemble_simd::HorizontalNodeLaneScratchF64>();
            policy.shape = ensemble_simd::horizontal_node_lane_prepare_f64(
                shape_input, policy.vector_width, *scratch_f64);
        } else if (int16_messages()) {
            scratch_i16 = std::make_unique<
                ensemble_simd::HorizontalNodeLaneScratchI16>();
            const ensemble_simd::HorizontalBatchInputI16 shape_input_i16 =
                make_int16_input(shape_input);
            policy.shape = ensemble_simd::horizontal_node_lane_prepare_i16(
                shape_input_i16, policy.vector_width, *scratch_i16);
        } else {
            scratch = std::make_unique<
                ensemble_simd::HorizontalNodeLaneScratchF32>();
            policy.shape = ensemble_simd::horizontal_node_lane_prepare_f32(
                shape_input, policy.vector_width, *scratch);
        }
        // The table is asked first, with the real layer geometry.
        //
        // The tiler above measured this cohort (how many commuting waves,
        // how big the smallest one is, what the median one is) and measuring
        // is not deciding. The route table decides: it selects the node-lane
        // family for this request or it does not, and the decoder's `backend=`
        // cap is inside that answer. Only where the table has selected the
        // family does the adoption cost model run, as the sub-rule that prices
        // this particular geometry against the alternative kernel. It can
        // decline what the table admitted; it can never adopt what the table
        // refused, and nothing narrows the table's answer after this block.
        runtime::KernelRequest request =
            kernel_request(1U, runtime::KernelSchedule::Horizontal);
        // The node lane is the batch-one latency device whatever the execution
        // policy is called: at one shot the cross-shot schedule names nothing
        // that ran.
        request.objective = runtime::KernelObjective::Latency;
        request.layered = true;
        request.layer_count = policy.shape.total_waves;
        // The true distribution: the median over
        // every member's every wave pooled. An arithmetic mean would hide
        // exactly the shape this input exists to see.
        request.median_layer_size = policy.shape.median_units;
        runtime::SimdKernelAvailability built;
        // The two node-lane objects need different feature sets (F+DQ for
        // the f32 one, plus BW and VL for the int16 twin) and
        // `policy.runtime_available` above is the probe that asked for the
        // right one, process cap included. So the shape is offered
        // exactly when that probe said so; the generic AVX-512 predicate
        // would decline the f32 object on an F+DQ
        // machine without BW.
        //
        // The AVX2 row. Both 256-bit objects keep all sixteen layout lanes. The
        // int16 one is offered exactly when its own probe says this process may
        // run it: under a cap it is what the route has instead of the integer
        // member team. The f32 one is offered exactly where it is the object a
        // width-16 layout runs under this decoder's cap: the zmm object may
        // not run here (an AVX2-only CPU or an `avx2` process cap), or the
        // decoder's own `backend=` withholds it. It is priced natively
        // against the edge-as-lane round under its own row-length ceiling, set
        // above.
        built.avx2_256 =
            std::is_same_v<T, float> &&
            (int16_messages()
                 ? ensemble_simd::horizontal_node_lane_i16_avx2_usable()
                 : ensemble_simd::horizontal_node_lane_uses_avx2(
                       backend_allows(runtime::CpuSimdBackend::Avx512)));
        built.avx512vl_256 =
            std::is_same_v<T, float> && int16_messages() &&
            ensemble_simd::horizontal_node_lane_i16_avx512_usable();
        // At f64 the one object is the width-8 zmm twin, offered exactly
        // when its own probe admitted the shape above; at f32 the zmm object
        // answers wherever the int16 store is not configured and its own
        // probe says it may run. On AArch64 the
        // same two float objects are the 128-bit NEON ones, so the shape is
        // offered on the row that names the register this build has.
        const bool float_object =
            std::is_same_v<T, double> || !int16_messages();
        built.avx512_512 =
            float_object &&
            ensemble_simd::horizontal_node_lane_backend() ==
                runtime::CpuSimdBackend::Avx512 &&
            (std::is_same_v<T, double> ||
             ensemble_simd::horizontal_node_lane_avx512_usable());
        built.neon_128 =
            float_object
                ? ensemble_simd::horizontal_node_lane_backend() ==
                      runtime::CpuSimdBackend::Neon
                : ensemble_simd::horizontal_node_lane_i16_neon_usable();
        const runtime::SimdKernelPlan selected =
            runtime::select_simd_kernel(request, built);
        if (selected.family != runtime::SimdKernelFamily::NodeLane) {
            // The table did not select the node-lane family, and that refusal
            // is binding. A fallback row can still answer non-Scalar here
            // (its kernel names an object of a different family) and acting
            // on "non-Scalar" would let the cost model adopt what the table's
            // median clause refused. Which clause refused is the difference
            // between a geometry answer and a capability one, and the reason
            // string says which so a reader is not sent to the wrong place.
            node_lane_decision_ = {};
            // The 128-bit object is refused by name before any clause
            // is priced (backend_registry.hpp, the predicate's banner), so
            // that refusal is named first; the two remaining sentences are
            // the table's clause and the cap. The refusal holds
            // wherever the cap admits the object but does not name `neon`.
            const bool neon_unforced =
                ensemble_simd::horizontal_node_lane_backend() ==
                    runtime::CpuSimdBackend::Neon &&
                !(options_.backend_forced &&
                  options_.backend_cap == runtime::CpuSimdBackend::Neon) &&
                backend_allows(runtime::CpuSimdBackend::Neon) &&
                !runtime::simd_kernel_node_lane_adopts_unforced(
                    runtime::SimdKernel::Neon_128,
                    int16_messages() ? runtime::KernelPrecision::I16
                                     : runtime::KernelPrecision::F32);
            node_lane_decision_.decline_reason =
                neon_unforced ? ensemble_simd::kNodeLaneNeonMeasuredReason
                : selected.kernel != runtime::SimdKernel::Scalar ||
                        backend_allows(
                            ensemble_simd::horizontal_node_lane_backend())
                    ? ensemble_simd::kNodeLaneMeanWaveReason
                    : ensemble_simd::kNodeLaneDisabledReason;
        } else {
            // The table admitted the family; the cost model runs as
            // its sub-rule. It can decline what the table admitted; it can
            // never adopt what the table refused, because this branch is the
            // only one that reaches it.
            node_lane_decision_ =
                ensemble_simd::horizontal_node_lane_policy(policy);
            // By content, as above: the int16 store names its own ceiling.
            if (int16_messages() &&
                std::string_view(node_lane_decision_.decline_reason) ==
                    ensemble_simd::kNodeLaneRowDegreeReason) {
                node_lane_decision_.decline_reason =
                    ensemble_simd::kNodeLaneI16RowDegreeReason;
            }
        }
        if (node_lane_decision_.adopt) {
            if constexpr (std::is_same_v<T, double>) {
                node_lane_scratch_f64_ = std::move(scratch_f64);
                node_lane_output_f64_ = std::make_unique<
                    ensemble_simd::HorizontalBatchOutputF64>();
            } else if (int16_messages()) {
                node_lane_scratch_i16_ = std::move(scratch_i16);
                node_lane_output_i16_ = std::make_unique<
                    ensemble_simd::HorizontalBatchOutputI16>();
            } else {
                node_lane_scratch_ = std::move(scratch);
                node_lane_output_ = std::make_unique<
                    ensemble_simd::HorizontalBatchOutput<T>>();
            }
            node_lane_selected_posterior_.assign(
                static_cast<size_t>(pcm_->bit_count),
                static_cast<T>(0));
        } else {
            node_lane_member_orders_.clear();
            node_lane_member_orders_.shrink_to_fit();
        }
    } catch (const std::runtime_error&) {
        // A layout that cannot be built is a decline.
        node_lane_decision_ = {};
        node_lane_decision_.decline_reason =
            ensemble_simd::kNodeLaneShapeReason;
        node_lane_scratch_.reset();
        node_lane_output_.reset();
        node_lane_scratch_f64_.reset();
        node_lane_output_f64_.reset();
        node_lane_scratch_i16_.reset();
        node_lane_output_i16_.reset();
        node_lane_member_orders_.clear();
        node_lane_member_orders_.shrink_to_fit();
    }
    return node_lane_decision_;
}

// The reason a call did not take the node-lane route, as a stable string:
// the call shape first (a worker clone inside a multi-shot batch; not cached),
// then the cached policy decision (`Off` and every structural decline;
// configuration wins over call shape). Empty when there is nothing to report.
template <typename T>
const char*
SerialScheduleEnsemble<T>::node_lane_call_decline_reason() const noexcept {
    if (!node_lane_allowed_) {
        return options_.node_lane_mode ==
                       SerialEnsembleNodeLaneMode::Auto
                   ? ensemble_simd::kNodeLaneNotBatchOneReason
                   : ensemble_simd::kNodeLaneDisabledReason;
    }
    return node_lane_resolved_ ? node_lane_decision_.decline_reason : "";
}

// Prepared within-shot route readback (the header states the contract). The
// branches mirror the dispatch in its order: the one-member bypass (its
// maintained flat batch on a batch entry, its maintained single-shot decode
// otherwise), a multi-shot call (the cross-shot route, or the per-shot loop,
// which an integer store below its crossover runs), then the single-shot
// devices (the int8 store, the int16 vertical executors, the node lane, the
// int16 member kernel and the float store's member kernels). Each witness is
// computed by the helper its publisher calls, and the node-lane decision is
// read through the cache the decode reads (construction and
// set_backend_request resolve it).
template <typename T>
typename SerialScheduleEnsemble<T>::PreparedWithinShotRoute
SerialScheduleEnsemble<T>::prepared_within_shot_route(std::size_t shots,
                                                      bool batch_entry,
                                                      int num_threads) {
    if (direct_decoder_) {
        // The bypass decodes on the maintained decoder and never asks the
        // ensemble's node lane or vertical wave; its counters carry neither
        // sentence. batch_decode_m1_flat() names the maintained flat batch's
        // native executor at the one-shot band; decode_prevalidated()'s
        // bypass, a flat batch outside the native subset, and a sub-width
        // flat batch (runtime/call_shape.hpp) name the maintained
        // single-shot route.
        return ensemble_detail::maintained_bypass_route<
            PreparedWithinShotRoute>(direct_decoder_.get(), members_,
                                     options_.simd_mode, shots, batch_entry);
    }
    if (integer_lane_) {
        PreparedWithinShotRoute out;
        integer_lane_->visit([&](const auto& lane) {
            out = ensemble_detail::integer_lane_route<PreparedWithinShotRoute>(
                lane, shots, batch_entry);
        });
        return out;
    }
    PreparedWithinShotRoute out;
    // The vertical wave's answer on the per-shot route: the int16 vertical
    // executors' adoption, prepared at construction. A single shot and the
    // per-shot loop of a multi-shot batch read the same answer: the loop's
    // worker clones run the same members. No other store has a wave.
    const auto per_shot_vertical_wave = [this, &out]() {
        out.vertical_wave_consulted = true;
        out.vertical_wave_adopted = vertical_i16_shape_.adopted_members > 0;
        out.vertical_wave_reason = vertical_i16_shape_.decline_reason;
    };
    if (shots != 1) {
        // A multi-shot call never asks the node lane: its worker clones are
        // confined from that batch-one device. The vertical wave runs wherever
        // the batch takes the per-shot loop, and a cross-shot route never asks
        // it: the sentence publish_cross_shot_within_shot_declines()
        // publishes. Which of the two the batch takes is run_batch_flat()'s
        // own choice, read through StageOneBatchAccess's mirror of it:
        // every shot active, priced at this readback's thread request
        // (`num_threads`).
        out.cross_shot = !integer_crossover_declines(shots, resolve_thread_count(num_threads));
        if (!out.cross_shot) {
            out.executor_reason =
                ensemble_detail::kIntegerPerShotCrossoverReason;
        }
        out.node_lane_reason =
            options_.node_lane_mode == SerialEnsembleNodeLaneMode::Off
                ? ensemble_simd::kNodeLaneDisabledReason
                : ensemble_simd::kNodeLaneNotBatchOneReason;
        if (vertical_int16_route()) {
            if (shots == 0 ||
                ensemble_detail::StageOneBatchAccess::failure_stage_takes(
                    *this, shots, 0)) {
                out.vertical_wave_reason =
                    ensemble_simd::kVerticalWaveNotBatchOneReason;
            } else {
                per_shot_vertical_wave();
            }
        }
        if (int16_scalar_oracle()) {
            // Under a scalar cap the call is the
            // per-shot loop on the scalar oracle.
            out.cross_shot = false;
            out.executor_reason = ensemble_detail::kInt16ScalarOracleReason;
        }
        return out;
    }
    if (int8_messages()) {
        // The int8 store's routes are all decided at preparation.
        out.node_lane_consulted = !int8_vertical_;
        out.node_lane_adopted = int8_node_lane_;
        out.node_lane_reason = int8_node_lane_ ? "" : int8_node_lane_reason_;
        const ensemble_detail::BackendWitness witness =
            int8_prepared_witness();
        out.object_prepared = true;
        out.backend = witness.backend;
        out.width = witness.width;
        return out;
    }
    if (vertical_int16_route()) {
        // The node lane is horizontal and is never asked here. A call the
        // owner decodes (a single-shot decode, or a member team) carries
        // the owner's cached decision sentence on its counters; a one-shot
        // batch outside the member team decodes its row on a worker clone
        // that never resolves the horizontal decision, so it carries none.
        // The int16 vertical executors' wave adoption is prepared per
        // member at construction; an adopting set names its object per
        // call.
        out.node_lane_reason =
            batch_entry && !member_team_serves(1)
                ? ""
                : node_lane_decision().decline_reason;
        per_shot_vertical_wave();
        if (!out.vertical_wave_adopted) {
            out.object_prepared = true;
        }
        if (int16_scalar_oracle()) {
            out.executor_reason = ensemble_detail::kInt16ScalarOracleReason;
        }
        return out;
    }
    out.node_lane_consulted = true;
    const auto& decision = node_lane_decision();
    out.node_lane_adopted = decision.adopt;
    out.node_lane_reason = decision.adopt ? "" : decision.decline_reason;
    if (decision.adopt) {
        // The object the node-lane run reports, named through the mapping
        // its publisher applies: the NEON object, the capped int16 AVX2
        // object, or the AVX-512 object.
        using Kind = ensemble_simd::HorizontalBackendKind;
        const bool neon = ensemble_simd::horizontal_node_lane_backend() ==
                          runtime::CpuSimdBackend::Neon;
        const bool avx2 =
            int16_messages()
                ? ensemble_simd::horizontal_node_lane_i16_uses_avx2(
                      backend_allows(runtime::CpuSimdBackend::Avx512))
                : std::is_same_v<T, float> &&
                      ensemble_simd::horizontal_node_lane_uses_avx2(
                          backend_allows(runtime::CpuSimdBackend::Avx512));
        out.object_prepared = true;
        out.backend = ensemble_detail::node_lane_witness_backend(
            neon ? Kind::NeonNodeLane
                 : avx2 ? Kind::Avx2NodeLane : Kind::Avx512NodeLane);
        out.width = static_cast<int>(
            int16_messages()
                ? ensemble_simd::horizontal_node_lane_i16_vector_width()
            : std::is_same_v<T, double>
                ? ensemble_simd::horizontal_node_lane_f64_vector_width()
                : ensemble_simd::horizontal_node_lane_vector_width());
        return out;
    }
    if (int16_messages()) {
        // One shot runs the integer member kernel (at one worker, or as
        // the member team where it serves), whose row object is fixed by
        // preparation; under a scalar cap the single worker runs the
        // scalar oracle and the team the kernel's scalar rows.
        out.object_prepared = true;
        if (int16_scalar_oracle()) {
            out.executor_reason = ensemble_detail::kInt16ScalarOracleReason;
            return out;
        }
        const ensemble_detail::BackendWitness witness =
            ensemble_detail::int16_member_kernel_witness(
                ensemble_detail::int16_member_edge_lanes(
                    options_.node_lane_mode,
                    options_.backend_forced &&
                        options_.backend_cap ==
                            runtime::CpuSimdBackend::Avx512,
                    backend_allows(runtime::CpuSimdBackend::Avx2),
                    backend_allows(runtime::CpuSimdBackend::Neon)),
                pcm_->csr_ptr);
        out.backend = witness.backend;
        out.width = witness.width;
        return out;
    }
    // The float store's member kernels, fixed at configuration: the
    // maintained edge object on horizontal members (f32 and f64, at
    // every member team width and in every node-lane mode, since Off
    // disables only the node lane) and the scalar round on vertical
    // members. Both checkpoint policies run their horizontal rows on the
    // edge object and are read back like the default.
    bool edge = false;
    for (std::size_t member = 0; member < member_decoders_.size();
         ++member) {
        edge = edge ||
               (members_[member].axis == SerialEnsembleAxis::HorizontalChecks &&
                member_decoders_[member]
                    ->serial_horizontal_edge_simd_active());
    }
    out.object_prepared = true;
    if (edge) {
        const ensemble_detail::BackendWitness witness =
            maintained_member_witness();
        out.backend = witness.backend;
        out.width = witness.width;
    }
    return out;
}

// The two within-shot devices, answered by a cross-shot call. The node lane
// and the vertical wave both run one shot at a time, so a call that took a
// cross-shot route never asked either of them to run, and each field's own
// contract says an empty value means something else. `node_lane_decline_reason`
// promises the call-shape reason for a batch of two or more shots;
// `vertical_wave_decline_reason` promises to be empty exactly when a wave ran
// or when no vertical member had one to ask. Leaving them at "" would make
// a declined device indistinguishable from one that was never built, which is
// the one thing an engagement witness has to be able to tell apart. Called at
// the top of each cross-shot route, before anything the route itself decides,
// so a route that later resolves a real reason overwrites this one.
template <typename T>
void SerialScheduleEnsemble<T>::publish_cross_shot_within_shot_declines() {
    if (!options_.collect_statistics) {
        return;
    }
    counters_.node_lane_decline_reason =
        options_.node_lane_mode == SerialEnsembleNodeLaneMode::Off
            ? ensemble_simd::kNodeLaneDisabledReason
            : ensemble_simd::kNodeLaneNotBatchOneReason;
    if (vertical_int16_route()) {
        counters_.vertical_wave_decline_reason =
            ensemble_simd::kVerticalWaveNotBatchOneReason;
    }
}

// The reason comes from the helper: a worker inside a multi-shot
// batch declines on the call shape and may not have
// resolved (or may not agree with) the cached decision at all.
template <typename T>
void SerialScheduleEnsemble<T>::record_node_lane_decline_reason() {
    if (!options_.collect_statistics) {
        return;
    }
    const char* const reason = node_lane_call_decline_reason();
    if (reason[0] != '\0') {
        counters_.node_lane_decline_reason = reason;
    }
}

// The executed-route predicate: does the member team run a call of this shape
// on this object? It is not a policy comparison, and callers must not
// substitute one: two different requests reach the member team (a
// PathParallelLatency request at any shape, and an AsyncMemberCohort request
// whose one shot is delegated whole to `run_path_parallel_shot`), so a
// `execution_policy == PathParallelLatency` test answers a different question
// and silently excludes the delegate.
//
// It is the pipelines' question too: both route their batch on this answer, and
// their can_share_rows asks it before a shot's repair rows go to the same team.
// The member team joins before that repair runs, so the answer cannot have
// changed since the call's entry, and the level test keeps the repair from
// opening a team inside one.
//
// PathParallelLatency: the node-lane object is composed under the member team
// when the gate admits, so each worker runs its members with the
// node-lane kernel (at f32 through the f32 kernel, at Int16 through the int16
// twin) on the member pace (core/detail/spin_wait.hpp). Where the gate
// declines, the same member team runs with the per-member kernel the message
// store has: the maintained Float member decoders (which may independently
// adopt horizontal edge SIMD), or the integer member kernel
// at Int16. A decline decides the kernel alone: no cross-shot tile
// is on this route at any precision; ShotParallel runs the
// same integer member kernel at one worker.
template <typename T>
bool SerialScheduleEnsemble<T>::member_team_serves(
    size_t shots) const noexcept {
    switch (options_.execution_policy) {
        case SerialEnsembleExecutionPolicy::PathParallelLatency:
            // One shot on an object that may run batch-one devices: a
            // multi-shot call, and the worker clones that decode its shots
            // (node_lane_allowed_ false), run the ShotParallel
            // routes, byte-identically, as the cohort's multi-shot calls do.
            return shots == 1 && node_lane_allowed_;
        case SerialEnsembleExecutionPolicy::AsyncMemberCohort:
            // The batch-one delegate: one shot has no shot axis to partition,
            // so it runs on the member team. Outside
            // any OpenMP region only (the nesting rule resolves a call inside
            // a region to one worker and the default route), and on an object that
            // may run batch-one devices only, as PathParallelLatency: the
            // worker clones of a multi-shot call (node_lane_allowed_ false)
            // run that route even where the call runs them on one worker
            // with no region.
#ifdef _OPENMP
            return shots == 1 && node_lane_allowed_ && omp_get_level() == 0;
#else
            return false;
#endif
        default:
            return false;
    }
}

// The in-turn bound: a batch of at most the team's width of rows (the
// smaller of the member count and resolve_member_team_threads(0),
// decided before a team forms), at the automatic count, runs each
// shot on the member team, in turn; each row exactly as `decode()`
// runs it, so the bytes are the batch-one route's. The bound is the
// team's width: the team runs a shot's members in parallel, so it is
// the faster route while the shots fit the members: at two members
// two shots run in turn, and three take the batch route. An explicit
// count keeps the batch routes, as on the sector route, and a call
// inside an OpenMP region never opens a team. Under the arrival
// cutoff a multi-shot call keeps its serial executor: the team races
// there, and the bound only ever moves a schedule, never which
// member wins. Under forced SIMD a call at or above the forced lane
// floor keeps the cross-shot route, whose cohort also runs members
// in parallel; at four or more members the bound stops below the
// floor in any case. The integer message stores keep their routes
// too, because their cross-shot shapes start at their own per-shot
// crossovers (two shots for the vertical int16 tile).
template <typename T>
bool SerialScheduleEnsemble<T>::member_team_in_turn(size_t shots,
                                                    int num_threads) const {
    if (shots <= 1) {
        return member_team_serves(shots);
    }
    if (num_threads != 0 || options_.arrival_cutoff || int16_messages() ||
        int8_messages() || !member_team_serves(1)) {
        return false;
    }
#ifdef _OPENMP
    if (omp_get_level() > 0) {
        return false;
    }
#endif
    if (options_.simd_mode == SerialEnsembleSimdMode::Force &&
        shots >= ensemble_simd::kForcedActiveLaneFloor) {
        return false;
    }
    const int team =
        std::min(resolve_member_team_threads(0), member_count());
    return team > 1 && shots <= static_cast<size_t>(team);
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_ROUTE_POLICY_TPP
