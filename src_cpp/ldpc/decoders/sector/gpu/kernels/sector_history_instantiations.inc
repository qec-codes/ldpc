// gpu/kernels/sector_history_instantiations.inc
//
// The list of history kernels that are compiled: the trajectories and the repairs of the float32 decoder's integer
// stores. A float store keeps its history in the posterior's own form and runs the plain kernels.
//
// The decoder includes the list as declarations and launches through external stubs. The sector_history_*.cu files
// define the kernels, apart from the plain trajectories, so that adding one does not change the code of the others. A
// probe instantiates only its own.

#if defined(LDPC_SECTOR_HISTORY_BODY) && defined(LDPC_SECTOR_THREADS) && !defined(LDPC_HISTORY_PROBE_DEFINITIONS) && !defined(LDPC_SECTOR_MIXED_HISTORY_BODY)
#define LDPC_HISTORY_INSTANTIATE template
#else
#define LDPC_HISTORY_INSTANTIATE extern template
#endif
#define LDPC_HISTORY_LIST(...) \
    template <> inline constexpr bool listed_kernel<__VA_ARGS__> = true;
#define LDPC_HISTORY_TYPED(R, T, I, C, N, S, P) \
    LDPC_HISTORY_LIST(history_trajectories<R, I, false, N, C, T, P, S>) \
    LDPC_HISTORY_INSTANTIATE __global__ void history_trajectories<R, I, false, N, C, T, P, S>( \
        Plan<R>, Storage<R>, VisitHistoryView<C>, const std::uint8_t*, std::size_t, int*); \
    LDPC_HISTORY_LIST(history_trajectories<R, I, true, N, C, T, P, S>) \
    LDPC_HISTORY_INSTANTIATE __global__ void history_trajectories<R, I, true, N, C, T, P, S>( \
        Plan<R>, Storage<R>, VisitHistoryView<C>, const std::uint8_t*, std::size_t, int*); \
    LDPC_HISTORY_LIST(history_segmented_trajectories<R, I, N, C, T, P, S>) \
    LDPC_HISTORY_INSTANTIATE __global__ void history_segmented_trajectories<R, I, N, C, T, P, S>( \
        Plan<R>, Storage<R>, SegmentState, VisitHistoryView<C>, const std::uint8_t*, std::size_t, int*);
#define LDPC_HISTORY_WORK(R, T, I, N, S) \
    LDPC_HISTORY_TYPED(R, T, I, std::int16_t, N, S, false) \
    LDPC_HISTORY_TYPED(R, T, I, std::int16_t, N, S, true)  \
    LDPC_HISTORY_TYPED(R, T, I, std::int8_t, N, S, false)  \
    LDPC_HISTORY_TYPED(R, T, I, std::int8_t, N, S, true)
#define LDPC_HISTORY_INTERFACE(R, T, I) \
    LDPC_HISTORY_WORK(R, T, I, false, false) \
    LDPC_HISTORY_WORK(R, T, I, true, false) \
    LDPC_HISTORY_WORK(R, T, I, true, true)
#define LDPC_HISTORY_SHAPE(T) \
    LDPC_HISTORY_INTERFACE(float, T, SectorInterfaceRule::MinSum) \
    LDPC_HISTORY_INTERFACE(float, T, SectorInterfaceRule::Exact) \
    LDPC_HISTORY_INTERFACE(float, T, ExactLaneInterface)
// The 512-thread batch-one shape (b1_launch): whole and segmented trajectories of each integer store on node waves,
// each interface and numeric policy, with and without work capture.
#define LDPC_HISTORY_B1_TYPED(I, C, S, P) \
    LDPC_HISTORY_LIST(history_trajectories<float, I, false, true, C, 512, P, S>) \
    LDPC_HISTORY_INSTANTIATE __global__ void history_trajectories<float, I, false, true, C, 512, P, S>( \
        Plan<float>, Storage<float>, VisitHistoryView<C>, const std::uint8_t*, std::size_t, int*); \
    LDPC_HISTORY_LIST(history_segmented_trajectories<float, I, true, C, 512, P, S>) \
    LDPC_HISTORY_INSTANTIATE __global__ void history_segmented_trajectories<float, I, true, C, 512, P, S>( \
        Plan<float>, Storage<float>, SegmentState, VisitHistoryView<C>, const std::uint8_t*, std::size_t, int*);
#define LDPC_HISTORY_B1_POLICY(I, S, P) \
    LDPC_HISTORY_B1_TYPED(I, std::int16_t, S, P) \
    LDPC_HISTORY_B1_TYPED(I, std::int8_t, S, P)
#define LDPC_HISTORY_B1_INTERFACE(I) \
    LDPC_HISTORY_B1_POLICY(I, false, false) \
    LDPC_HISTORY_B1_POLICY(I, false, true)  \
    LDPC_HISTORY_B1_POLICY(I, true, false)  \
    LDPC_HISTORY_B1_POLICY(I, true, true)
#define LDPC_HISTORY_B1 \
    LDPC_HISTORY_B1_INTERFACE(SectorInterfaceRule::MinSum) \
    LDPC_HISTORY_B1_INTERFACE(SectorInterfaceRule::Exact) \
    LDPC_HISTORY_B1_INTERFACE(ExactLaneInterface)
#if defined(LDPC_SECTOR_THREADS) && !defined(LDPC_HISTORY_PROBE_DEFINITIONS)
#if LDPC_SECTOR_THREADS == 512
LDPC_HISTORY_B1
#else
LDPC_HISTORY_SHAPE(LDPC_SECTOR_THREADS)
#endif
#else
LDPC_HISTORY_SHAPE(32)
LDPC_HISTORY_SHAPE(64)
LDPC_HISTORY_SHAPE(128)
LDPC_HISTORY_B1
#endif
#undef LDPC_HISTORY_B1
#undef LDPC_HISTORY_B1_INTERFACE
#undef LDPC_HISTORY_B1_POLICY
#undef LDPC_HISTORY_B1_TYPED
#undef LDPC_HISTORY_SHAPE
#undef LDPC_HISTORY_INTERFACE
#undef LDPC_HISTORY_WORK
#undef LDPC_HISTORY_TYPED
#undef LDPC_HISTORY_LIST
#undef LDPC_HISTORY_INSTANTIATE

#ifndef LDPC_SECTOR_THREADS
#ifdef LDPC_SECTOR_HISTORY_REPAIR
#define LDPC_HISTORY_REPAIR_INSTANTIATE template
#else
#define LDPC_HISTORY_REPAIR_INSTANTIATE extern template
#endif
#define LDPC_HISTORY_REPAIR_TYPED(R, C, P) \
    LDPC_HISTORY_REPAIR_INSTANTIATE __global__ void prepare_history_repair<R, C, P>(  \
        Plan<R>, Storage<R>, VisitHistoryView<C>, const std::uint8_t*, int, int, int, \
        std::uint8_t*, R*, std::uint8_t*, std::uint8_t*, std::uint8_t*, const std::uint8_t*, bool); \
    LDPC_HISTORY_REPAIR_INSTANTIATE __global__ void prepare_history_segmented_repair<R, C, P, false>( \
        Plan<R>, Storage<R>, SegmentState, VisitHistoryView<C>, const std::uint8_t*, int, int, int, \
        std::uint8_t*, R*, std::uint8_t*, std::uint8_t*, std::uint8_t*, const std::uint8_t*, bool, const int*); \
    LDPC_HISTORY_REPAIR_INSTANTIATE __global__ void prepare_history_segmented_repair<R, C, P, true>( \
        Plan<R>, Storage<R>, SegmentState, VisitHistoryView<C>, const std::uint8_t*, int, int, int, \
        std::uint8_t*, R*, std::uint8_t*, std::uint8_t*, std::uint8_t*, const std::uint8_t*, bool, const int*);
#define LDPC_HISTORY_REPAIR_CODE(R, C) \
    LDPC_HISTORY_REPAIR_TYPED(R, C, false) \
    LDPC_HISTORY_REPAIR_TYPED(R, C, true)
LDPC_HISTORY_REPAIR_CODE(float, std::int16_t)
LDPC_HISTORY_REPAIR_CODE(float, std::int8_t)
#undef LDPC_HISTORY_REPAIR_CODE
#undef LDPC_HISTORY_REPAIR_TYPED
#undef LDPC_HISTORY_REPAIR_INSTANTIATE
#endif
