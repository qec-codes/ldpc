// gpu/kernels/sector_prepare_repair_body.inc
//
// One kernel body, included twice by sector_kernels.cuh: it prepares the repair of a sector, one problem for each
// (shot, path). The plain inclusion reads the final posteriors. The history inclusion reads the round-minimum plane
// through an extra argument and has a function name of its own.
//
// Include it only through sector_kernels.cuh, and keep both forms in this one source.

#ifdef LDPC_SECTOR_HISTORY_INSTANTIATION
template <typename Code, bool PerPath, typename Real, class History = NoVisitHistory>
__device__ __forceinline__ void history_prepare_repair_body(
#else
template <typename Code, bool PerPath, typename Real>
__device__ __forceinline__ void prepare_repair_body(
#endif
        const Plan<Real> &p, RepairStorage<Code, Real> state, const std::uint8_t *input, std::size_t shot,
        std::size_t problem, std::size_t posterior_slot, int path, int sector, std::uint8_t *target,
        Real *llrs, std::uint8_t *correction, std::uint8_t *satisfied,
#ifdef LDPC_SECTOR_HISTORY_INSTANTIATION
        std::uint8_t *active, const std::uint8_t *previous, bool solver_exists, History history = {}) {
#else
        std::uint8_t *active, const std::uint8_t *previous, bool solver_exists) {
#endif
    const int lane = lane_index();
    const Graph<Real> g = p.sector[sector];
    bool needed;
    // The first-stage batch (stage0_select): a saved checkpoint-0 state of a shot no path's BP proved.
    if (state.stage0_select) {
        needed = state.stage0_select[shot * p.paths + path] && !limit_decided(p, state, shot);
        for (int k = 0; needed && k < p.paths; ++k) needed = !state.results[shot * p.paths + k].proved;
    } else
        needed = !state.results[shot * p.paths + path].proved && repair_open(p, state, shot, shot * p.paths + path);
    if (sector == 1 && p.proof_sector < 0)
        needed &= previous[problem] != 0;
    if (lane == 0) {
        active[problem] = 0;
        satisfied[problem] = 0;
    }
    if (!needed)
        return;
    const auto *post = static_cast<const Code *>(sector_pointer<Code>(state.posterior, sector)) + posterior_slot * g.columns;
#ifdef LDPC_SECTOR_HISTORY_INSTANTIATION
    history_gather_repair_input<Code, PerPath>(p, state, input, shot, problem, posterior_slot, path, sector,
                                      target, llrs, correction, nullptr, history);
#else
    gather_repair_input<Code, PerPath>(p, state, input, shot, problem, posterior_slot, path, sector,
                                      target, llrs, correction);
#endif
    auto *parity = state.residual + (shot * p.paths + path) * residual_bytes(p) + group_bytes(p.groups);
    const bool ok = blockDim.x == 32 ? local_proof(g, post, target + problem * g.rows, parity)
                                     : local_proof<SectorTaskGroup<512>>(g, post, target + problem * g.rows, parity);
    if (lane == 0) {
        satisfied[problem] = ok;
        active[problem] = !ok && solver_exists;
        // A shot's paths may count their solves concurrently.
        if (!ok && solver_exists)
            atomicAdd(state.repair_count + shot, 1);
    }
}
