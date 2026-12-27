// gpu/kernels/sector_prepare_segmented_repair_body.inc
//
// sector_prepare_repair_body.inc for the segmented launch. It is included twice by sector_kernels.cuh too, once for the
// final posteriors and once, under its own function name, for the round-minimum plane.
//
// Include it only through sector_kernels.cuh, and keep both forms in this one source.

#ifdef LDPC_SECTOR_HISTORY_INSTANTIATION
template <typename Code, bool PerPath, bool Selected, typename Real, bool Source = false, class History = NoVisitHistory>
__device__ __forceinline__ void history_prepare_segmented_repair_body(
#else
template <typename Code, bool PerPath, bool Selected, typename Real, bool Source = false>
__device__ __forceinline__ void prepare_segmented_repair_body(
#endif
        const Plan<Real> &p, RepairStorage<Code, Real> state, SegmentState segments,
        const std::uint8_t *input, std::size_t shot, std::size_t problem,
        std::size_t posterior_slot, int path, int sector, std::uint8_t *target,
        Real *llrs, std::uint8_t *correction, std::uint8_t *satisfied,
        std::uint8_t *active, const std::uint8_t *previous, bool solver_exists,
#ifdef LDPC_SECTOR_HISTORY_INSTANTIATION
        const int *error, History history = {}) {
#else
        const int *error) {
#endif
    const int lane = lane_index();
    const std::size_t slot = shot * p.paths + path;
    const Graph<Real> g = p.sector[sector];
    unsigned flags = segments.flags[slot];
    if (lane == 0) { active[problem] = 0; satisfied[problem] = 0; }
    // A whole-CTA block reads the error word once, on one lane: a branched launch's side stream may set it while
    // this kernel runs, and every lane must take the same exit.
    if (blockDim.x == 32 ? *error != 0 : SectorTaskGroup<512>::broadcast(lane == 0 ? *error : 0) != 0) return;
    bool needed;
    if constexpr (Selected) {
        needed = (flags & SegmentState::Pending) && !(flags & SegmentState::Done);
        if (needed) needed = (p.schedule[segments.cursor[slot]].sector == sector) != Source;
    } else {
        needed = !state.results[slot].proved && repair_open(p, state, shot, slot);
        if (sector == 1 && p.proof_sector < 0) needed &= previous[problem] != 0;
    }
    if (!needed) return;
    const auto *hard = sector_pointer<Code>(segments.hard, sector) + slot * g.columns;
    if (flags & (SegmentState::Satisfied0 << sector)) {
        for (int column = lane; column < g.columns; column += int(blockDim.x))
            correction[problem * g.columns + column] = hard[column];
        if (lane == 0) satisfied[problem] = 1;
        return;
    }
    if ((flags & (SegmentState::Attempted0 << sector)) || !solver_exists) return;
#ifdef LDPC_SECTOR_HISTORY_INSTANTIATION
    history_gather_repair_input<Code, PerPath, true>(p, state, input, shot, problem, posterior_slot, path, sector,
                                            target, llrs, correction, hard, history);
#else
    gather_repair_input<Code, PerPath, true>(p, state, input, shot, problem, posterior_slot, path, sector,
                                            target, llrs, correction, hard);
#endif
    if (lane == 0) {
        segments.flags[slot] = flags | (SegmentState::Attempted0 << sector);
        active[problem] = 1;
        atomicAdd(state.repair_count + shot, 1);
    }
}
