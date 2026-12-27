// gpu/kernels/sector_mixed_history_entries.inc
//
// The kernel entry points of ensembles whose paths store different message types and keep a round-minimum history. The
// wrappers here pick the code slots of each path's type and its iteration counts; all arithmetic is in the shared
// trajectory and repair bodies.
//
// The history never lives in the prefix scratch. Integer exchanges and mixed checkpoint banks are refused when the
// decoder is prepared.

#ifdef LDPC_SECTOR_MIXED_HISTORY_BODY
template <class Group, SectorInterfaceRule Interface, bool OrderedPrefix, bool NodeWaves, bool CaptureWork, typename Code, bool Resumable = false, typename Real>
__device__ __forceinline__ void history_mixed_trajectory(
        const Plan<Real> &p, const MixedStorage<Real> &mixed, MixedVisitHistoryView<Real> history, const std::uint8_t *syndromes,
        std::size_t slot, std::size_t common_scratch_slot, int type, int *error, SegmentState segments = {}) {
    const std::size_t shot = slot / p.paths;
    const int path = int(slot % p.paths);
    const auto compact_slot = shot * std::size_t(mixed.paths_per_type[type]) +
        std::size_t(mixed.path_type_indices[path]);
    const auto code_scratch_slot = OrderedPrefix ? std::size_t(0) : compact_slot;
    Storage<Real> storage = mixed.common;
    for (int sector = 0; sector < 2; ++sector) {
        storage.posterior[sector] = mixed.typed[type].posterior[sector];
        if constexpr (OrderedPrefix)
            storage.messages[sector] = advance_bytes(
                mixed.typed[type].messages[sector], mixed.messages_stride[sector], shot);
        else
            storage.messages[sector] = mixed.typed[type].messages[sector];
    }
    if constexpr (OrderedPrefix) {
        storage.row_cache = advance_bytes(
            mixed.typed[type].row_cache, mixed.row_cache_stride, shot);
        storage.saved_messages = advance_bytes(
            mixed.typed[type].saved_messages, mixed.saved_stride, shot);
    } else {
        storage.row_cache = mixed.typed[type].row_cache;
        storage.saved_messages = mixed.typed[type].saved_messages;
    }
    history_trajectory_body<Group, Interface, NodeWaves, CaptureWork, Code, true, Resumable>(
        p, storage, syndromes, slot, common_scratch_slot, compact_slot,
        code_scratch_slot, error, segments, {}, history.template view<Code>());
}
template <class Group, SectorInterfaceRule Interface, bool OrderedPrefix, bool NodeWaves, bool CaptureWork, typename Real>
__device__ __forceinline__ void dispatch_history_mixed_trajectory(
        const Plan<Real> &p, const MixedStorage<Real> &storage, MixedVisitHistoryView<Real> history, const std::uint8_t *syndromes,
        std::size_t slot, std::size_t common_scratch_slot, int *error) {
    const int path = int(slot % p.paths);
    const int type = storage.path_types[path];
    // A complete task group owns one path, so this switch is warp-uniform for
    // 32-thread tasks and CTA-uniform for 64/128-thread tasks.
    if (type == 0)
        history_mixed_trajectory<Group, Interface, OrderedPrefix, NodeWaves, CaptureWork, Real>(
            p, storage, history, syndromes, slot, common_scratch_slot, type, error);
    else if (type == 1)
        history_mixed_trajectory<Group, Interface, OrderedPrefix, NodeWaves, CaptureWork, std::int16_t>(
            p, storage, history, syndromes, slot, common_scratch_slot, type, error);
    else
        history_mixed_trajectory<Group, Interface, OrderedPrefix, NodeWaves, CaptureWork, std::int8_t>(
            p, storage, history, syndromes, slot, common_scratch_slot, type, error);
}
#endif
template <typename Real, SectorInterfaceRule Interface, bool OrderedPrefix, bool NodeWaves,
          int TaskThreads = 32, bool CaptureWork = false>
__global__ void history_mixed_trajectories(Plan<Real> p, MixedStorage<Real> storage, MixedVisitHistoryView<Real> history,
                                   const std::uint8_t *syndromes,
                                   std::size_t shots, int *error)
#ifdef LDPC_SECTOR_MIXED_HISTORY_BODY
{
    static_assert(listed_kernel<history_mixed_trajectories<Real, Interface,
        OrderedPrefix, NodeWaves, TaskThreads, CaptureWork>>, "Update the sector kernel census");
    using Group = SectorTaskGroup<TaskThreads>;
    static_assert(!CaptureWork || NodeWaves);
    const std::size_t index = blockIdx.x;
    const std::size_t shot = OrderedPrefix ? index : index / p.paths;
    const int lane = Group::rank();
    if (shot >= shots)
        return;
    if constexpr (OrderedPrefix) {
        for (int path = lane; path < p.paths; path += Group::width) {
            storage.common.results[shot * p.paths + path] = SectorResult{};
            history.floating.completed_x[shot * p.paths + path] = 0;
            history.floating.completed_z[shot * p.paths + path] = 0;
            if (p.correction_limit) storage.common.path_conv[shot * p.paths + path] = INT_MAX;
        }
        if (lane == 0)
            storage.common.repair_count[shot] = 0;
        Group::sync();
        for (int path = 0; path < p.paths; ++path) {
            const auto slot = shot * p.paths + path;
            dispatch_history_mixed_trajectory<Group, Interface, OrderedPrefix, NodeWaves, CaptureWork>(
                p, storage, history, syndromes, slot, shot, error);
            Group::sync();
            int valid = 0;
            if (lane == 0) {
                storage.common.results[slot].paths_started = 1;
                valid = p.arrival ? storage.common.conv_count[shot * p.checkpoints] >= p.correction_limit ||
                                        (!p.negative && storage.common.results[slot].route == SectorRoute::ZeroSyndrome)
                                  : storage.common.results[slot].valid;
            }
            if (Group::broadcast(valid))
                break;
        }
    } else {
        if (index % p.paths == 0 && lane == 0)
            storage.common.repair_count[shot] = 0;
        dispatch_history_mixed_trajectory<Group, Interface, OrderedPrefix, NodeWaves, CaptureWork>(
            p, storage, history, syndromes, index, index, error);
        if (lane == 0)
            storage.common.results[index].paths_started = 1;
    }
}
#else
;
#endif

template <typename Real, SectorInterfaceRule Interface, bool NodeWaves,
          int TaskThreads = 32, bool CaptureWork = false>
__global__ void history_mixed_segmented_trajectories(Plan<Real> p, MixedStorage<Real> mixed, SegmentState segments, MixedVisitHistoryView<Real> history,
        const std::uint8_t *input, std::size_t shots, int *error)
#ifdef LDPC_SECTOR_MIXED_HISTORY_BODY
{
    static_assert(listed_kernel<history_mixed_segmented_trajectories<Real, Interface,
        NodeWaves, TaskThreads, CaptureWork>>, "Update the sector kernel census");
    using Group = SectorTaskGroup<TaskThreads>;
    static_assert(!CaptureWork || NodeWaves);
    const std::size_t slot = blockIdx.x;
    const std::size_t shot = slot / p.paths;
    if (shot >= shots) return;
    if (slot % p.paths == 0 && Group::rank() == 0 && !(segments.flags[slot] & SegmentState::Initialized))
        mixed.common.repair_count[shot] = 0;
    const int type = mixed.path_types[slot % p.paths];
    if (type == 0)
        history_mixed_trajectory<Group, Interface, false, NodeWaves, CaptureWork, Real, true>(
            p, mixed, history, input, slot, slot, type, error, segments);
    else if (type == 1)
        history_mixed_trajectory<Group, Interface, false, NodeWaves, CaptureWork, std::int16_t, true>(
            p, mixed, history, input, slot, slot, type, error, segments);
    else
        history_mixed_trajectory<Group, Interface, false, NodeWaves, CaptureWork, std::int8_t, true>(
            p, mixed, history, input, slot, slot, type, error, segments);
}
#else
;
#endif

#ifndef LDPC_SECTOR_THREADS
template <typename Real>
__global__ void prepare_history_mixed_repair(
        Plan<Real> p, MixedStorage<Real> mixed, MixedVisitHistoryView<Real> history, const std::uint8_t *input, int sector,
        std::uint8_t *target, Real *llrs, std::uint8_t *correction, std::uint8_t *satisfied,
        std::uint8_t *active, const std::uint8_t *previous, bool solver_exists)
#ifdef LDPC_SECTOR_MIXED_HISTORY_BODY
{
    const std::size_t problem = blockIdx.x, shot = problem / std::size_t(p.paths);
    const int path = int(problem % std::size_t(p.paths)), type = mixed.path_types[path];
    Storage<Real> typed = mixed.common;
    for (int s = 0; s < 2; ++s)
        typed.posterior[s] = mixed.typed[type].posterior[s];
    const std::size_t slot = shot * std::size_t(mixed.paths_per_type[type]) +
        std::size_t(mixed.path_type_indices[path]);
    if (type == 0)
        history_prepare_repair_body<Real, true>(p, typed, input, shot, problem, slot, path, sector, target, llrs,
                                        correction, satisfied, active, previous, solver_exists, history.template view<Real>());
    else if (type == 1)
        history_prepare_repair_body<std::int16_t, true>(p, typed, input, shot, problem, slot, path, sector, target,
                                                llrs, correction, satisfied, active, previous, solver_exists, history.template view<std::int16_t>());
    else
        history_prepare_repair_body<std::int8_t, true>(p, typed, input, shot, problem, slot, path, sector, target,
                                               llrs, correction, satisfied, active, previous, solver_exists, history.template view<std::int8_t>());
}
#else
;
#endif

template <typename Real, bool Selected>
__global__ void prepare_history_mixed_segmented_repair(Plan<Real> p, MixedStorage<Real> mixed, SegmentState segments, MixedVisitHistoryView<Real> history,
        const std::uint8_t *input, int first, int count, int sector, std::uint8_t *target,
        Real *llrs, std::uint8_t *correction, std::uint8_t *satisfied, std::uint8_t *active,
        const std::uint8_t *previous, bool solver_exists, const int *error)
#ifdef LDPC_SECTOR_MIXED_HISTORY_BODY
{
    const std::size_t problem = blockIdx.x, shot = problem / std::size_t(count);
    const int path = first + int(problem % std::size_t(count)), type = mixed.path_types[path];
    Storage<Real> typed = mixed.common;
    for (int s = 0; s < 2; ++s) typed.posterior[s] = mixed.typed[type].posterior[s];
    const std::size_t slot = shot * std::size_t(mixed.paths_per_type[type]) + std::size_t(mixed.path_type_indices[path]);
    if (type == 0)
        history_prepare_segmented_repair_body<Real, true, Selected>(p, typed, segments, input, shot, problem, slot,
            path, sector, target, llrs, correction, satisfied, active, previous, solver_exists, error, history.template view<Real>());
    else if (type == 1)
        history_prepare_segmented_repair_body<std::int16_t, true, Selected>(p, typed, segments, input, shot, problem, slot,
            path, sector, target, llrs, correction, satisfied, active, previous, solver_exists, error, history.template view<std::int16_t>());
    else
        history_prepare_segmented_repair_body<std::int8_t, true, Selected>(p, typed, segments, input, shot, problem, slot,
            path, sector, target, llrs, correction, satisfied, active, previous, solver_exists, error, history.template view<std::int8_t>());
}
#else
;
#endif

template <typename Real, typename Code, bool PerPath>
__global__ void gather_history_rows(Plan<Real> p, Storage<Real> state, VisitHistoryView<Code> history, const std::uint8_t *input, std::size_t shots,
                            int sector, bool first_two, std::uint8_t *target, Real *llrs,
                            std::uint8_t *correction, std::uint8_t *satisfied, std::uint8_t *active,
                            const std::uint8_t *previous, bool solver_exists)
#ifdef LDPC_SECTOR_MIXED_HISTORY_BODY
{
    const std::size_t problem = blockIdx.x, shot = problem % shots;
    const int row = int(problem / shots);
    const Graph<Real> g = p.sector[sector];
    const auto *post = static_cast<const Code *>(state.posterior[sector]);
    gather_row_body(p, state, input, shot, problem, sector, row == 0 && first_two,
        sector == max(p.proof_sector, 0) && row == 0,
        [&](int path, int column) {
            const auto slot = shot * p.paths + path;
            const auto *read = repair_codes(history, sector, slot, slot, g.columns, post + slot * g.columns);
            return physical_value(p, local_numerics<Code, PerPath>(p, path), read[column]);
        }, target, llrs, correction, satisfied, active, previous, solver_exists);
}
#else
;
#endif

template <typename Real>
__global__ void gather_history_mixed_rows(Plan<Real> p, MixedStorage<Real> mixed, MixedVisitHistoryView<Real> history, const std::uint8_t *input,
                                  std::size_t shots, int sector, bool first_two, std::uint8_t *target,
                                  Real *llrs, std::uint8_t *correction, std::uint8_t *satisfied,
                                  std::uint8_t *active, const std::uint8_t *previous, bool solver_exists)
#ifdef LDPC_SECTOR_MIXED_HISTORY_BODY
{
    const std::size_t problem = blockIdx.x, shot = problem % shots;
    const int row = int(problem / shots);
    const Graph<Real> g = p.sector[sector];
    gather_row_body(p, mixed.common, input, shot, problem, sector, row == 0 && first_two,
        sector == max(p.proof_sector, 0) && row == 0, [&](int path, int column) -> Real {
            const int type = mixed.path_types[path];
            const std::size_t slot = shot * std::size_t(mixed.paths_per_type[type]) +
                std::size_t(mixed.path_type_indices[path]);
            const void *base = mixed.typed[type].posterior[sector];
            const auto read = [&]<typename Code>() {
                const auto *post = static_cast<const Code *>(base) + slot * g.columns;
                const auto *selected = repair_codes(history.template view<Code>(), sector, slot,
                    shot * p.paths + path, g.columns, post);
                return physical_value(p, local_numerics<Code, true>(p, path), selected[column]);
            };
            if (type == 0) return read.template operator()<Real>();
            if (type == 1) return read.template operator()<std::int16_t>();
            return read.template operator()<std::int8_t>();
        }, target, llrs, correction, satisfied, active, previous, solver_exists);
}
#else
;
#endif

#endif
