// The heavy kernel census, shared by extern declarations in the owner and
// definitions in the task-shape units. It follows the host dispatch:
// a float32 owner with three local stores (and mixed cohorts of them) and a
// float64 owner with the float store, two interfaces (plus the float32 owner's
// exact_math = lane Exact), both prefix/path policies, the three admitted
// node-wave/work-counter pairs, the per-path exchange entry (floating local state),
// and the float32 128-thread bounded segmented and bounded exchange entries (the
// register variants). No runtime dispatch here.
#ifdef LDPC_SECTOR_THREADS
#define LDPC_SECTOR_INSTANTIATE template
#else
#define LDPC_SECTOR_INSTANTIATE extern template
#endif

#define LDPC_SECTOR_LIST(...) \
    template <> inline constexpr bool listed_kernel<__VA_ARGS__> = true;

#define LDPC_SECTOR_TYPED(R, T, I, C, N, S, P) \
    LDPC_SECTOR_LIST(trajectories<R, I, false, N, C, T, P, S>) \
    LDPC_SECTOR_INSTANTIATE __global__ void trajectories<R, I, false, N, C, T, P, S>( \
        Plan<R>, Storage<R>, const std::uint8_t*, std::size_t, int*); \
    LDPC_SECTOR_LIST(trajectories<R, I, true, N, C, T, P, S>) \
    LDPC_SECTOR_INSTANTIATE __global__ void trajectories<R, I, true, N, C, T, P, S>( \
        Plan<R>, Storage<R>, const std::uint8_t*, std::size_t, int*); \
    LDPC_SECTOR_LIST(segmented_trajectories<R, I, N, C, T, P, S>) \
    LDPC_SECTOR_INSTANTIATE __global__ void segmented_trajectories<R, I, N, C, T, P, S>( \
        Plan<R>, Storage<R>, SegmentState, const std::uint8_t*, std::size_t, int*);

#define LDPC_SECTOR_MIXED(R, T, I, N, S, P) \
    LDPC_SECTOR_LIST(mixed_trajectories<R, I, P, N, T, S>) \
    LDPC_SECTOR_INSTANTIATE __global__ void mixed_trajectories<R, I, P, N, T, S>( \
        Plan<R>, MixedStorage<R>, const std::uint8_t*, std::size_t, int*);

// The float32 per-path exchange entry also has its vertical-preemption instance (Preempt: a cohort with a vertical
// path under path-order arrival).
#define LDPC_SECTOR_REWEIGHT_PREEMPT_float(T, I, N, S, P) \
    LDPC_SECTOR_LIST(reweight_trajectories<float, I, N, T, P, S, true>) \
    LDPC_SECTOR_INSTANTIATE __global__ void reweight_trajectories<float, I, N, T, P, S, true>( \
        Plan<float>, Storage<float>, SegmentState, PathExchanges<float>, const std::uint8_t*, std::size_t, int*);
#define LDPC_SECTOR_REWEIGHT_PREEMPT_double(T, I, N, S, P)

#define LDPC_SECTOR_REWEIGHT(R, T, I, N, S, P) \
    LDPC_SECTOR_LIST(reweight_trajectories<R, I, N, T, P, S>) \
    LDPC_SECTOR_INSTANTIATE __global__ void reweight_trajectories<R, I, N, T, P, S>( \
        Plan<R>, Storage<R>, SegmentState, PathExchanges<R>, const std::uint8_t*, std::size_t, int*); \
    LDPC_SECTOR_REWEIGHT_PREEMPT_##R(T, I, N, S, P)

// The integer and mixed local stores belong to the float32 owner alone.
#define LDPC_SECTOR_INTEGER_float(T, I, N, S) \
    LDPC_SECTOR_TYPED(float, T, I, std::int16_t, N, S, false) \
    LDPC_SECTOR_TYPED(float, T, I, std::int16_t, N, S, true)  \
    LDPC_SECTOR_TYPED(float, T, I, std::int8_t, N, S, false)  \
    LDPC_SECTOR_TYPED(float, T, I, std::int8_t, N, S, true) \
    LDPC_SECTOR_MIXED(float, T, I, N, S, false) \
    LDPC_SECTOR_MIXED(float, T, I, N, S, true) \
    LDPC_SECTOR_LIST(mixed_segmented_trajectories<float, I, N, T, S>) \
    LDPC_SECTOR_INSTANTIATE __global__ void mixed_segmented_trajectories<float, I, N, T, S>( \
        Plan<float>, MixedStorage<float>, SegmentState, const std::uint8_t*, std::size_t, int*);
#define LDPC_SECTOR_INTEGER_double(T, I, N, S)

#define LDPC_SECTOR_WORK(R, T, I, N, S) \
    LDPC_SECTOR_TYPED(R, T, I, R, N, S, false) \
    LDPC_SECTOR_TYPED(R, T, I, R, N, S, true) \
    LDPC_SECTOR_INTEGER_##R(T, I, N, S) \
    LDPC_SECTOR_REWEIGHT(R, T, I, N, S, false) \
    LDPC_SECTOR_REWEIGHT(R, T, I, N, S, true)

#define LDPC_SECTOR_INTERFACE(R, T, I) \
    LDPC_SECTOR_WORK(R, T, I, false, false) \
    LDPC_SECTOR_WORK(R, T, I, true, false) \
    LDPC_SECTOR_WORK(R, T, I, true, true)

#define LDPC_SECTOR_REAL(R, T) \
    LDPC_SECTOR_INTERFACE(R, T, SectorInterfaceRule::MinSum) \
    LDPC_SECTOR_INTERFACE(R, T, SectorInterfaceRule::Exact)

#define LDPC_SECTOR_SHAPE(T) \
    LDPC_SECTOR_REAL(float, T) \
    LDPC_SECTOR_INTERFACE(float, T, ExactLaneInterface) \
    LDPC_SECTOR_REAL(double, T)

// The 512-thread batch-one census: homogeneous float32, int16 or int8 local
// state on a float32 owner, node waves, each interface and numeric policy,
// with and without work capture. Integer entries cover whole trajectories
// and segmented visits; per-path exchanges keep floating local state.
#define LDPC_SECTOR_B1_INTEGER(I, S, P, C) \
    LDPC_SECTOR_LIST(trajectories<float, I, false, true, C, 512, P, S>) \
    LDPC_SECTOR_INSTANTIATE __global__ void trajectories<float, I, false, true, C, 512, P, S>( \
        Plan<float>, Storage<float>, const std::uint8_t*, std::size_t, int*); \
    LDPC_SECTOR_LIST(segmented_trajectories<float, I, true, C, 512, P, S>) \
    LDPC_SECTOR_INSTANTIATE __global__ void segmented_trajectories<float, I, true, C, 512, P, S>( \
        Plan<float>, Storage<float>, SegmentState, const std::uint8_t*, std::size_t, int*);

#define LDPC_SECTOR_B1_POLICY(I, S, P) \
    LDPC_SECTOR_B1_INTEGER(I, S, P, std::int16_t) \
    LDPC_SECTOR_B1_INTEGER(I, S, P, std::int8_t) \
    LDPC_SECTOR_LIST(trajectories<float, I, false, true, float, 512, P, S>) \
    LDPC_SECTOR_INSTANTIATE __global__ void trajectories<float, I, false, true, float, 512, P, S>( \
        Plan<float>, Storage<float>, const std::uint8_t*, std::size_t, int*); \
    LDPC_SECTOR_LIST(segmented_trajectories<float, I, true, float, 512, P, S>) \
    LDPC_SECTOR_INSTANTIATE __global__ void segmented_trajectories<float, I, true, float, 512, P, S>( \
        Plan<float>, Storage<float>, SegmentState, const std::uint8_t*, std::size_t, int*); \
    LDPC_SECTOR_LIST(reweight_trajectories<float, I, true, 512, P, S>) \
    LDPC_SECTOR_INSTANTIATE __global__ void reweight_trajectories<float, I, true, 512, P, S>( \
        Plan<float>, Storage<float>, SegmentState, PathExchanges<float>, const std::uint8_t*, std::size_t, int*); \
    LDPC_SECTOR_REWEIGHT_PREEMPT_float(512, I, true, S, P)

#define LDPC_SECTOR_B1_INTERFACE(I) \
    LDPC_SECTOR_B1_POLICY(I, false, false) \
    LDPC_SECTOR_B1_POLICY(I, false, true)  \
    LDPC_SECTOR_B1_POLICY(I, true, false)  \
    LDPC_SECTOR_B1_POLICY(I, true, true)

// The branch entries of a branched batch-one launch (soft paths, hard paths), each numeric policy, with and without
// work capture: the 512-thread form here and the cluster form in its own census.
#define LDPC_SECTOR_BRANCH(K, P, S) \
    LDPC_SECTOR_LIST(K<false, P, S>) \
    LDPC_SECTOR_INSTANTIATE __global__ void K<false, P, S>( \
        Plan<float>, Storage<float>, SegmentState, PathExchanges<float>, const std::uint8_t*, std::size_t, int*); \
    LDPC_SECTOR_LIST(K<true, P, S>) \
    LDPC_SECTOR_INSTANTIATE __global__ void K<true, P, S>( \
        Plan<float>, Storage<float>, SegmentState, PathExchanges<float>, const std::uint8_t*, std::size_t, int*);
#define LDPC_SECTOR_BRANCHES(K) \
    LDPC_SECTOR_BRANCH(K, false, false) LDPC_SECTOR_BRANCH(K, false, true) \
    LDPC_SECTOR_BRANCH(K, true, false) LDPC_SECTOR_BRANCH(K, true, true)

#define LDPC_SECTOR_B1 \
    LDPC_SECTOR_B1_INTERFACE(SectorInterfaceRule::MinSum) \
    LDPC_SECTOR_B1_INTERFACE(SectorInterfaceRule::Exact) \
    LDPC_SECTOR_B1_INTERFACE(ExactLaneInterface) \
    LDPC_SECTOR_BRANCHES(branch_reweight_trajectories)

// The cluster batch-one census (2048 lanes, four 512-thread CTAs): the float32 per-path exchange entry of the
// lane Exact interface on node waves, the presets' CUDA shape, each numeric policy, with and without work capture.
#define LDPC_SECTOR_C4(P, S) \
    LDPC_SECTOR_LIST(cluster_reweight_trajectories<float, ExactLaneInterface, P, S>) \
    LDPC_SECTOR_INSTANTIATE __global__ void cluster_reweight_trajectories<float, ExactLaneInterface, P, S>( \
        Plan<float>, Storage<float>, SegmentState, PathExchanges<float>, const std::uint8_t*, std::size_t, int*);
#define LDPC_SECTOR_CLUSTER \
    LDPC_SECTOR_C4(false, false) LDPC_SECTOR_C4(false, true) LDPC_SECTOR_C4(true, false) LDPC_SECTOR_C4(true, true) \
    LDPC_SECTOR_BRANCHES(cluster_branch_reweight_trajectories)

#ifdef LDPC_SECTOR_THREADS
#if LDPC_SECTOR_THREADS == 512
LDPC_SECTOR_B1
#elif LDPC_SECTOR_THREADS == 2048
LDPC_SECTOR_CLUSTER
#else
LDPC_SECTOR_SHAPE(LDPC_SECTOR_THREADS)
#endif
#else
LDPC_SECTOR_SHAPE(32)
LDPC_SECTOR_SHAPE(64)
LDPC_SECTOR_SHAPE(128)
LDPC_SECTOR_B1
LDPC_SECTOR_CLUSTER
#endif

#if !defined(LDPC_SECTOR_THREADS) || LDPC_SECTOR_THREADS == 128
LDPC_SECTOR_LIST(bounded_segmented_trajectories<float>)
LDPC_SECTOR_INSTANTIATE __global__ void bounded_segmented_trajectories<float>(
    Plan<float>, Storage<float>, SegmentState, const std::uint8_t*, std::size_t, int*);
#define LDPC_SECTOR_BOUNDED(E) \
    LDPC_SECTOR_LIST(bounded_reweight_trajectories<float, E<float>>) \
    LDPC_SECTOR_INSTANTIATE __global__ void bounded_reweight_trajectories<float, E<float>>( \
        Plan<float>, Storage<float>, SegmentState, E<float>, const std::uint8_t*, int*); \
    LDPC_SECTOR_LIST(listed_reweight_trajectories<float, E<float>>) \
    LDPC_SECTOR_INSTANTIATE __global__ void listed_reweight_trajectories<float, E<float>>( \
        Plan<float>, Storage<float>, SegmentState, E<float>, const std::uint8_t*, SlotList, int*);
LDPC_SECTOR_BOUNDED(PathExchanges)
LDPC_SECTOR_BOUNDED(ThreeVisitExchanges)
LDPC_SECTOR_BOUNDED(PlainPathExchanges)
#undef LDPC_SECTOR_BOUNDED
#endif

#undef LDPC_SECTOR_CLUSTER
#undef LDPC_SECTOR_BRANCHES
#undef LDPC_SECTOR_BRANCH
#undef LDPC_SECTOR_C4
#undef LDPC_SECTOR_B1
#undef LDPC_SECTOR_B1_INTERFACE
#undef LDPC_SECTOR_B1_POLICY
#undef LDPC_SECTOR_B1_INTEGER
#undef LDPC_SECTOR_SHAPE
#undef LDPC_SECTOR_REAL
#undef LDPC_SECTOR_INTERFACE
#undef LDPC_SECTOR_WORK
#undef LDPC_SECTOR_INTEGER_float
#undef LDPC_SECTOR_INTEGER_double
#undef LDPC_SECTOR_REWEIGHT
#undef LDPC_SECTOR_REWEIGHT_PREEMPT_float
#undef LDPC_SECTOR_REWEIGHT_PREEMPT_double
#undef LDPC_SECTOR_MIXED
#undef LDPC_SECTOR_TYPED
#undef LDPC_SECTOR_LIST
#undef LDPC_SECTOR_INSTANTIATE
