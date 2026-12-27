// gpu/kernels/sector_gather_repair_body.inc
//
// One kernel body, included twice by sector_kernels.cuh: it collects what one repair solves, the target syndrome, the
// LLRs and the hard decisions of one problem. The plain inclusion reads the final posteriors. The history inclusion
// reads the round-minimum plane through an extra argument and has a function name of its own.
//
// Include it only through sector_kernels.cuh, and keep both forms in this one source.

#ifdef LDPC_SECTOR_HISTORY_INSTANTIATION
template <typename Code, bool PerPath, bool Cached = false, typename Real, class History = NoVisitHistory>
__device__ __forceinline__ void history_gather_repair_input(
#else
template <typename Code, bool PerPath, bool Cached = false, typename Real>
__device__ __forceinline__ void gather_repair_input(
#endif
        const Plan<Real> &p, RepairStorage<Code, Real> state, const std::uint8_t *input, std::size_t shot,
        std::size_t problem, std::size_t posterior_slot, int path, int sector,
        std::uint8_t *target, Real *llrs, std::uint8_t *correction,
#ifdef LDPC_SECTOR_HISTORY_INSTANTIATION
        const std::uint8_t *hard = nullptr, History history = {}) {
#else
        const std::uint8_t *hard = nullptr) {
#endif
    const auto numeric = local_numerics<Code, PerPath>(p, path);
    const Graph<Real> g = p.sector[sector];
    const auto *original = p.detectors ? input + shot * p.detectors : input;
    const auto *post = static_cast<const Code *>(sector_pointer<Code>(state.posterior, sector)) + posterior_slot * g.columns;
    // llr_history = round_minimum: every repair reads the latest visit's history plane.
    const Code *read = post;
#ifdef LDPC_SECTOR_HISTORY_INSTANTIATION
    if constexpr (History::enabled)
        read = state.stage0_select
            ? static_cast<const Code *>(state.stage0_post) + posterior_slot * g.columns
            : repair_codes<Code>(history, sector, posterior_slot, shot * p.paths + path, g.columns, post);
    else if constexpr (std::is_same_v<Code, Real>)
#else
    if constexpr (std::is_same_v<Code, Real>)
#endif
        if (state.history[sector]) read = state.history[sector] + posterior_slot * g.columns;
    // The problem's block: one warp, or the 512-thread CTA of a launch of fewer problems than multiprocessors
    // (the owner's launch shape). Every element is one lane's, so the width moves no byte.
    const int width = int(blockDim.x);
    if (width == 32) prepare_local_target(p, g, original, target + problem * g.rows);
    else prepare_local_target<SectorTaskGroup<512>>(p, g, original, target + problem * g.rows);
    for (int column = lane_index(); column < g.columns; column += width) {
        llrs[problem * g.columns + column] = bp::sanitize_handoff_llr(physical_value(p, numeric, read[column]));
        correction[problem * g.columns + column] = Cached ? hard[column] : post[column] <= 0;
    }
}
// Under correction_limit a shot that its K convergences decided repairs no path (limit_decided in
// sector_device.inc), since its repaired candidates never compete; on any other shot every path ran to its end.
