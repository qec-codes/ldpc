// gpu/kernels/sector_mixed_history_instantiations.inc
//
// The list of the mixed-type history kernels and of the row repairs over an integer history, all for the float32 decoder.
// The sector_mixed_history_*.cu files define them, the trajectories one task width each, and the decoder sees external
// stubs. The other kernels of a single message type have their own list (sector_history_instantiations.inc).

#if defined(LDPC_SECTOR_MIXED_HISTORY_BODY) && defined(LDPC_SECTOR_THREADS)
#define LDPC_MH_INSTANTIATE template
#else
#define LDPC_MH_INSTANTIATE extern template
#endif
#define LDPC_MH_LIST(...) template <> inline constexpr bool listed_kernel<__VA_ARGS__> = true;
#define LDPC_MH_PREFIX(R, T, I, N, S, P) \
    LDPC_MH_LIST(history_mixed_trajectories<R, I, P, N, T, S>) \
    LDPC_MH_INSTANTIATE __global__ void history_mixed_trajectories<R, I, P, N, T, S>( \
        Plan<R>, MixedStorage<R>, MixedVisitHistoryView<R>, const std::uint8_t*, std::size_t, int*);
#define LDPC_MH_WORK(R, T, I, N, S) \
    LDPC_MH_PREFIX(R, T, I, N, S, false) \
    LDPC_MH_PREFIX(R, T, I, N, S, true) \
    LDPC_MH_LIST(history_mixed_segmented_trajectories<R, I, N, T, S>) \
    LDPC_MH_INSTANTIATE __global__ void history_mixed_segmented_trajectories<R, I, N, T, S>( \
        Plan<R>, MixedStorage<R>, SegmentState, MixedVisitHistoryView<R>, const std::uint8_t*, std::size_t, int*);
#define LDPC_MH_INTERFACE(R, T, I) \
    LDPC_MH_WORK(R, T, I, false, false) \
    LDPC_MH_WORK(R, T, I, true, false) \
    LDPC_MH_WORK(R, T, I, true, true)
#define LDPC_MH_SHAPE(T) \
    LDPC_MH_INTERFACE(float, T, SectorInterfaceRule::MinSum) \
    LDPC_MH_INTERFACE(float, T, SectorInterfaceRule::Exact) \
    LDPC_MH_INTERFACE(float, T, ExactLaneInterface)
#ifdef LDPC_SECTOR_THREADS
LDPC_MH_SHAPE(LDPC_SECTOR_THREADS)
#else
LDPC_MH_SHAPE(32)
LDPC_MH_SHAPE(64)
LDPC_MH_SHAPE(128)
#endif
#undef LDPC_MH_SHAPE
#undef LDPC_MH_INTERFACE
#undef LDPC_MH_WORK
#undef LDPC_MH_PREFIX
#undef LDPC_MH_LIST
#undef LDPC_MH_INSTANTIATE

#ifndef LDPC_SECTOR_THREADS
#ifdef LDPC_SECTOR_MIXED_HISTORY_BODY
#define LDPC_MH_REPAIR template
#else
#define LDPC_MH_REPAIR extern template
#endif
#define LDPC_MH_ROWS(R, C, P) \
    LDPC_MH_REPAIR __global__ void gather_history_rows<R, C, P>( \
        Plan<R>, Storage<R>, VisitHistoryView<C>, const std::uint8_t*, std::size_t, int, bool, \
        std::uint8_t*, R*, std::uint8_t*, std::uint8_t*, std::uint8_t*, const std::uint8_t*, bool);
#define LDPC_MH_SEGMENTED(R, S) \
    LDPC_MH_REPAIR __global__ void prepare_history_mixed_segmented_repair<R, S>( \
        Plan<R>, MixedStorage<R>, SegmentState, MixedVisitHistoryView<R>, const std::uint8_t*, int, int, int, \
        std::uint8_t*, R*, std::uint8_t*, std::uint8_t*, std::uint8_t*, const std::uint8_t*, bool, const int*);
#define LDPC_MH_REAL(R) \
    LDPC_MH_ROWS(R, std::int8_t, false) \
    LDPC_MH_ROWS(R, std::int8_t, true) \
    LDPC_MH_ROWS(R, std::int16_t, false) \
    LDPC_MH_ROWS(R, std::int16_t, true) \
    LDPC_MH_SEGMENTED(R, false) \
    LDPC_MH_SEGMENTED(R, true) \
    LDPC_MH_REPAIR __global__ void prepare_history_mixed_repair<R>( \
        Plan<R>, MixedStorage<R>, MixedVisitHistoryView<R>, const std::uint8_t*, int, \
        std::uint8_t*, R*, std::uint8_t*, std::uint8_t*, std::uint8_t*, const std::uint8_t*, bool); \
    LDPC_MH_REPAIR __global__ void gather_history_mixed_rows<R>( \
        Plan<R>, MixedStorage<R>, MixedVisitHistoryView<R>, const std::uint8_t*, std::size_t, int, bool, \
        std::uint8_t*, R*, std::uint8_t*, std::uint8_t*, std::uint8_t*, const std::uint8_t*, bool);
LDPC_MH_REAL(float)
#undef LDPC_MH_REAL
#undef LDPC_MH_SEGMENTED
#undef LDPC_MH_ROWS
#undef LDPC_MH_REPAIR
#endif
