// gpu/kernels/sector_history_entries.inc
//
// The kernel entry points of paths that keep a round-minimum history and all store one message type. Only these entries
// take the history plane as an argument; the arithmetic of a trajectory and the choice of what is repaired stay in the
// shared bodies.
//
// Paths of mixed message types have their own entries (sector_mixed_history_entries.inc), beside the row repair of
// every integer cohort. Floating paths keep their plane in Storage::history and run the entries without one.

template <typename Real, SectorInterfaceRule Interface, bool OrderedPrefix,
          bool NodeWaves, typename Code, int TaskThreads, bool PerPath, bool CaptureWork>
__global__ void history_trajectories(Plan<Real> p, Storage<Real> storage,
        VisitHistoryView<Code> history, const std::uint8_t *input, std::size_t shots, int *error)
#ifdef LDPC_SECTOR_HISTORY_BODY
 {
    static_assert(listed_kernel<history_trajectories<Real, Interface, OrderedPrefix,
        NodeWaves, Code, TaskThreads, PerPath, CaptureWork>>, "Update the sector kernel census");
    using Group = SectorTaskGroup<TaskThreads>;
    static_assert(!CaptureWork || NodeWaves);
    const std::size_t index = blockIdx.x;
    const std::size_t shot = OrderedPrefix ? index : index / p.paths;
    if (shot >= shots) return;
    const int lane = Group::rank();
    if constexpr (OrderedPrefix) {
        for (int path = lane; path < p.paths; path += Group::width) {
            const auto slot = shot * p.paths + path;
            storage.results[slot] = SectorResult{};
            history.completed_x[slot] = history.completed_z[slot] = 0;
            if (p.correction_limit) storage.path_conv[slot] = INT_MAX;
        }
        if (lane == 0) storage.repair_count[shot] = 0;
        Group::sync();
        for (int path = 0; path < p.paths; ++path) {
            const auto slot = shot * p.paths + path;
            history_trajectory_body<Group, Interface, NodeWaves, CaptureWork, Code, PerPath>(
                p, storage, input, slot, shot, slot, shot, error, {}, {}, history);
            Group::sync();
            int valid = 0;
            if (lane == 0) {
                storage.results[slot].paths_started = 1;
                valid = p.arrival ? storage.conv_count[shot * p.checkpoints] >= p.correction_limit ||
                                        (!p.negative && storage.results[slot].route == SectorRoute::ZeroSyndrome)
                                  : storage.results[slot].valid;
            }
            if (Group::broadcast(valid)) break;
        }
    } else {
        if (index % p.paths == 0 && lane == 0) storage.repair_count[shot] = 0;
        history_trajectory_body<Group, Interface, NodeWaves, CaptureWork, Code, PerPath>(
            p, storage, input, index, index, index, index, error, {}, {}, history);
        if (lane == 0) storage.results[index].paths_started = 1;
    }
}
#else
;
#endif

// The int16 exact task on node waves is held to 128 registers: one 512-thread block a multiprocessor, or four of 128
// threads. A (0, 0) pair emits no directive.
template <typename Real, SectorInterfaceRule Interface, bool NodeWaves,
          typename Code, int TaskThreads, bool PerPath, bool CaptureWork>
inline constexpr int history_segmented_min_blocks = std::is_same_v<Real, float> && Interface != SectorInterfaceRule::MinSum &&
    NodeWaves && std::is_same_v<Code, std::int16_t> && !PerPath && !CaptureWork ? (TaskThreads == 512 ? 1 : TaskThreads == 128 ? 4 : 0) : 0;
template <typename Real, SectorInterfaceRule Interface, bool NodeWaves,
          typename Code, int TaskThreads, bool PerPath, bool CaptureWork>
__global__ void __launch_bounds__(history_segmented_min_blocks<Real, Interface, NodeWaves, Code, TaskThreads, PerPath, CaptureWork> ? TaskThreads : 0,
                                  history_segmented_min_blocks<Real, Interface, NodeWaves, Code, TaskThreads, PerPath, CaptureWork>)
history_segmented_trajectories(Plan<Real> p, Storage<Real> storage,
        SegmentState segments, VisitHistoryView<Code> history,
        const std::uint8_t *input, std::size_t shots, int *error)
#ifdef LDPC_SECTOR_HISTORY_BODY
 {
    static_assert(listed_kernel<history_segmented_trajectories<Real, Interface,
        NodeWaves, Code, TaskThreads, PerPath, CaptureWork>>, "Update the sector kernel census");
    using Group = SectorTaskGroup<TaskThreads>;
    static_assert(!CaptureWork || NodeWaves);
    const std::size_t slot = blockIdx.x, shot = slot / p.paths;
    if (shot >= shots) return;
    if (slot % p.paths == 0 && Group::rank() == 0 && !(segments.flags[slot] & SegmentState::Initialized))
        storage.repair_count[shot] = 0;
    history_trajectory_body<Group, Interface, NodeWaves, CaptureWork, Code, PerPath, true>(
        p, storage, input, slot, slot, slot, slot, error, segments, {}, history);
}
#else
;
#endif

#ifndef LDPC_SECTOR_THREADS
template <typename Real, typename Code, bool PerPath>
__global__ void prepare_history_repair(Plan<Real> p, Storage<Real> state,
        VisitHistoryView<Code> history, const std::uint8_t *input, int first,
        int count, int sector, std::uint8_t *target, Real *llrs,
        std::uint8_t *correction, std::uint8_t *satisfied, std::uint8_t *active,
        const std::uint8_t *previous, bool solver_exists)
#ifdef LDPC_SECTOR_HISTORY_BODY
 {
    const std::size_t problem = blockIdx.x, shot = problem / std::size_t(count);
    const int path = first + int(problem % std::size_t(count));
    history_prepare_repair_body<Code, PerPath>(p, state, input, shot, problem, shot * p.paths + path,
        path, sector, target, llrs, correction, satisfied, active, previous, solver_exists, history);
}
#else
;
#endif

template <typename Real, typename Code, bool PerPath, bool Selected>
__global__ void prepare_history_segmented_repair(Plan<Real> p, Storage<Real> state,
        SegmentState segments, VisitHistoryView<Code> history, const std::uint8_t *input,
        int first, int count, int sector, std::uint8_t *target, Real *llrs,
        std::uint8_t *correction, std::uint8_t *satisfied, std::uint8_t *active,
        const std::uint8_t *previous, bool solver_exists, const int *error)
#ifdef LDPC_SECTOR_HISTORY_BODY
 {
    const std::size_t problem = blockIdx.x, shot = problem / std::size_t(count);
    const int path = first + int(problem % std::size_t(count));
    history_prepare_segmented_repair_body<Code, PerPath, Selected>(p, state, segments, input,
        shot, problem, shot * p.paths + path, path, sector, target, llrs, correction,
        satisfied, active, previous, solver_exists, error, history);
}
#else
;
#endif
#endif
