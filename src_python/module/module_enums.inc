// module/module_enums.inc
//
// This file binds BpSchedule, BpCheckUpdate, LlrHistoryMode and the
// SerialEnsemble* enumerations.
//
// It is included in the module initialisation function of ldpc_bindings.cpp,
// where `m` is the module. It is not a self-contained header.

    nb::enum_<ldpc::BpSchedule>(m, "BpSchedule",
                                "BP update schedule. SerialVerticalBitwise and "
                                "SerialHorizontalCheckwise support min-sum and "
                                "product-sum.")
        .value("Flooding", ldpc::BpSchedule::Flooding, "Run all updates at once in two sweeps.")
        .value("SingleScanFlooding", ldpc::BpSchedule::SingleScanFlooding, "Run all updates at once in one sweep.")
        .value("SerialVerticalBitwise", ldpc::BpSchedule::SerialVerticalBitwise, "Update bit by bit from the newest messages.")
        .value("SerialHorizontalCheckwise", ldpc::BpSchedule::SerialHorizontalCheckwise, "Update check by check from the newest messages. This is the default.");

    nb::enum_<ldpc::BpCheckUpdate>(m, "BpCheckUpdate",
                                   "Check node update rule.")
        .value("MinSum", ldpc::BpCheckUpdate::MinSum, "Keep the smallest incoming magnitude. This is the default.")
        .value("ProductSum", ldpc::BpCheckUpdate::ProductSum, "Use the exact rule on floats.")
        .value("ProductSumProbabilityRatios", ldpc::BpCheckUpdate::ProductSumProbabilityRatios, "Use the exact rule on probability ratios, for floats and flooding schedules.");

    nb::enum_<ldpc::LlrHistoryMode>(m, "LlrHistoryMode",
                                    "Select which BP posterior row goes to order-0 repair when BP fails.")
        .value("Final", ldpc::LlrHistoryMode::Final)
        .value("RoundMinimum", ldpc::LlrHistoryMode::RoundMinimum);

    nb::enum_<ldpc::SerialEnsembleAxis>(
        m, "SerialEnsembleAxis",
        "Axis whose indices are permuted by one serial ensemble member.")
        .value("HorizontalChecks",
               ldpc::SerialEnsembleAxis::HorizontalChecks,
               "Permute the serial horizontal check-row iteration.")
        .value("VerticalBits",
               ldpc::SerialEnsembleAxis::VerticalBits,
               "Permute the serial vertical variable-bit iteration.");

    nb::enum_<ldpc::SerialEnsembleColouring>(
        m, "SerialEnsembleColouring",
        "Conflict-graph colouring used by the opt-in layered member family.")
        .value("WeightAscending", ldpc::SerialEnsembleColouring::WeightAscending,
               "Colour first-fit by ascending incidence weight (column weight "
               "when vertical). Classes keep creation order. Layer balance is "
               "rejected.")
        .value("Auto", ldpc::SerialEnsembleColouring::Auto,
               "Use DSATUR, except for one vertical member, which uses WeightAscending.")
        .value("Dsatur", ldpc::SerialEnsembleColouring::Dsatur,
               "Apply DSATUR to the implicit conflict graph.");

    nb::enum_<ldpc::SerialEnsembleMemberFamily>(
        m, "SerialEnsembleMemberFamily",
        "Choose how to generate the members. Random permutes individual units. "
        "Layered permutes a shared set of layers and requires a uniform axis. "
        "On the CPU the central classes use random members unless layered=True "
        "is given. "
        "Measure other shapes on the target problem. Pass explicit members "
        "to set the orders.")
        .value("Random", ldpc::SerialEnsembleMemberFamily::Random,
               "Use generate_members to draw the orders. This is the native default.")
        .value("Layered", ldpc::SerialEnsembleMemberFamily::Layered,
               "Use generate_layered_members. With L layers, at most L! orders exist.");

    nb::enum_<ldpc::SerialEnsembleSimdMode>(
        m, "SerialEnsembleSimdMode",
        "Runtime SIMD selection policy.")
        .value("Off", ldpc::SerialEnsembleSimdMode::Off,
               "Disable the cross-shot route. Per-shot edge or wave SIMD and "
               "the independent node-lane mode remain eligible.")
        .value("Force", ldpc::SerialEnsembleSimdMode::Force,
               "Require an eligible cross-shot route and compiled SIMD "
               "support for this build, CPU and backend cap (AVX2 or AVX-512 "
               "on x86-64, or NEON on AArch64). Under a scalar cap, an int16 "
               "configuration uses its scalar oracle. Supported routes are "
               "Float horizontal f32/f64, Float f32 or f64 vertical or mixed, "
               "single-axis Int16, and the Int8 member store's member-major "
               "route.")
        .value("Auto", ldpc::SerialEnsembleSimdMode::Auto,
               "Conservatively select an eligible cross-shot SIMD route and "
               "otherwise use the ordinary per-shot route.");

    nb::enum_<ldpc::SerialEnsembleExecutionPolicy>(
        m, "SerialEnsembleExecutionPolicy",
        "Choose how a CPU ensemble shares work among threads. With automatic "
        "thread selection, a floating-point message store and the complete-round "
        "cutoff, either member policy can run a small batch one shot at a time "
        "on the member team. The batch must fit the smaller of the granted thread "
        "count and ensemble_size. With simd_mode=Force it must also contain fewer "
        "than four shots. See counters['selected_execution_policy'] for the last call.")
        .value("ShotParallel",
               ldpc::SerialEnsembleExecutionPolicy::ShotParallel,
               "Distribute independent shots across workers.")
        .value("PathParallelLatency",
               ldpc::SerialEnsembleExecutionPolicy::PathParallelLatency,
               "Run one shot's members concurrently. Larger batches use ShotParallel. "
               "Each member uses the kernel selected for its message format.")
        .value("AsyncMemberCohort",
               ldpc::SerialEnsembleExecutionPolicy::AsyncMemberCohort,
               "Stream members across shot blocks. Members share a cutoff per shot. "
               "With complete_round, worker timing can change work counters while "
               "preserving the selected correction. With arrival, the first K proofs "
               "can differ between calls. A single shot outside an OpenMP region uses "
               "the PathParallelLatency team. Other calls that cannot form a cohort "
               "use ShotParallel. Read counters['auto_fallback_reason'] for the reason.");

    nb::enum_<ldpc::SerialEnsembleNodeLaneMode>(
        m, "SerialEnsembleNodeLaneMode",
        "Control SIMD across independent check rows in one shot. "
        "The available kernels depend on precision and instruction set.")
        .value("Auto", ldpc::SerialEnsembleNodeLaneMode::Auto,
               "Select by message precision. Float kernels exist for f32 and "
               "f64. The int16 policy has a 37/20 padding ceiling. Int8 uses "
               "calibration at construction.")
        .value("Off", ldpc::SerialEnsembleNodeLaneMode::Off,
               "Disable SIMD across check rows. SIMD within a row remains available.");

    nb::enum_<ldpc::SerialEnsembleVerticalWaveMode>(
        m, "SerialEnsembleVerticalWaveMode",
        "Control whether a single-shot decode of int16 members can use the "
        "within-shot vertical wave backend, where a lane is one bit column in "
        "a commuting wave of a member's permutation. Both modes produce the "
        "same bytes as scalar column iteration, so this changes only latency "
        "and the reported backend.")
        .value("Auto", ldpc::SerialEnsembleVerticalWaveMode::Auto,
               "Use the backend when the mean commuting wave has at least "
               "twice the kernel's lane count and, after sorting by degree, "
               "uses at most 1.3 lanes per edge.")
        .value("Off", ldpc::SerialEnsembleVerticalWaveMode::Off,
               "Disable the backend. Members run scalar column iteration and "
               "produce the same bytes.");

    nb::enum_<ldpc::SerialEnsembleConvergenceCheck>(
        m, "SerialEnsembleConvergenceCheck",
        "Choose when a serial member checks whether its hard decision "
        "satisfies the syndrome. Changing this option changes the state that "
        "a converged member publishes and which correction can be selected, "
        "so treat it as an inference setting when comparing outputs. "
        "Non-default values run only on member-kernel routes. Force rejects "
        "them, Auto falls back to member kernels, and both the batch-one "
        "node-lane backend and the member layer split fall back.")
        .value("RoundBoundary",
               ldpc::SerialEnsembleConvergenceCheck::RoundBoundary,
               "Publish and test once per complete round, after visiting "
               "every unit. This is the default.")
        .value("EveryLayer",
               ldpc::SerialEnsembleConvergenceCheck::EveryLayer,
               "Run a member's order wave by wave with incrementally patched "
               "check parities, testing after each dependency wave. A member "
               "satisfying the syndrome at a wave boundary of round r stops, "
               "publishes that posterior and counts as round r. It runs on "
               "the CPU for floating members of either axis, and on CUDA for "
               "two or more floating horizontal members.");

    nb::enum_<ldpc::SerialEnsembleChunkByteBudget>(
        m, "SerialEnsembleChunkByteBudget",
        "Set the per-chunk byte budget for horizontal cross-shot chunk "
        "sizing. This option changes only chunk boundaries and "
        "partition-dependent counters (dense_tiles, tile_iterations and the "
        "executed-chunk record), so both values produce identical decoded "
        "outputs and can be mixed in one process. Neither value changes the "
        "256 MiB Force-only ceiling, which bounds both.")
        .value("Default", ldpc::SerialEnsembleChunkByteBudget::Default,
               "Use a fixed 64 MiB budget (SERIAL_ENSEMBLE_MAX_CHUNK_BYTES) "
               "for a smaller transient chunk. Throughput is the default.")
        .value("Throughput", ldpc::SerialEnsembleChunkByteBudget::Throughput,
               "Size chunks from available memory. This is the default. The "
               "base capacity c0 uses SERIAL_ENSEMBLE_THROUGHPUT_CHUNK_BYTES "
               "(192 MiB), and batches up to c0 shots run as one chunk. "
               "Larger batches read the process memory share A once and use "
               "chunks up to min(A - F, G) bytes, with F = min(256 MiB, "
               "A / 4) and G = 8 GiB. Wider chunks change worker staffing, "
               "refill and chunk count.");

    nb::enum_<ldpc::SerialEnsembleMessagePrecision>(
        m, "SerialEnsembleMessagePrecision",
        "Select the format used to store and update BP messages and "
        "per-member posteriors in the cross-shot backend. The decoder keeps "
        "its scalar type, and Float is the default. With Int16, the channel "
        "prior is quantised once, messages and posteriors use signed 16-bit "
        "Q-format saturating arithmetic, and each member's posterior row is "
        "dequantised, so aggregation, prior-NLL arbitration, selection and "
        "LSD/OSD repair run in floating point as for Float. Nothing is "
        "accumulated across members in integers. Quantisation changes decoded "
        "bits, so compare Int16 with Float by failure rate on the same shots. "
        "Within Int16, the scalar oracle, vector lanes, batch shapes and "
        "thread counts are byte-identical. All-vertical sets and one-member "
        "sets under simd_mode=force are supported. Routes without an int16 "
        "kernel for the shape are rejected by name.")
        .value("Float", ldpc::SerialEnsembleMessagePrecision::Float,
               "Store messages and posteriors in the decoder's scalar type "
               "(default).")
        .value("Int16", ldpc::SerialEnsembleMessagePrecision::Int16,
               "Use signed 16-bit messages with message_frac_bits fractional "
               "bits (Q10.5 by default), saturating adds and subtracts with a "
               "symmetric clamp, a quantised offset, and normalisation via a "
               "rounding Q0.15 multiply. With collect_statistics, "
               "quantised_prior_saturations and saturated_member_posteriors "
               "report saturations at the format limit.")
        .value("Int8", ldpc::SerialEnsembleMessagePrecision::Int8,
               "Use the int8 member store, where each member runs the direct "
               "family's int8 lane with saturating 8-bit messages and "
               "posteriors at message_frac_bits fractional bits (Q6.1 by "
               "default when horizontal, Q4.3 in a horizontal cohort of 16 or "
               "more, Q5.2 when vertical), rank-preserving priors, and sticky "
               "posterior saturation by default. Members keep their schedule "
               "order and dequantise at the member-posterior boundary. "
               "Multi-shot batches use the member-major cross-shot route "
               "(PathParallelLatency runs it as ShotParallel). Single shots "
               "run the member loop with identical bytes. simd_mode=force "
               "selects that route and is rejected only when no engine is "
               "available.");

    nb::enum_<ldpc::SerialEnsembleTailSolver>(
        m, "SerialEnsembleTailSolver",
        "Control how the ensemble pipeline executes each repair solve. "
        "LSD-0 can share a cluster growth phase across workers. OSD-0 runs serially.")
        .value("Auto", ldpc::SerialEnsembleTailSolver::Auto,
               "Run each solve on one worker. The member team shares a shot's solves.")
        .value("Serial", ldpc::SerialEnsembleTailSolver::Serial,
               "Run each order-zero solve on one worker.")
        .value("Parallel", ldpc::SerialEnsembleTailSolver::Parallel,
               "Offer parallel repair on every route. See _tail_solver_decline_reason "
               "when the solver requires serial execution.");

    nb::enum_<ldpc::SerialEnsembleScoreArithmetic>(
        m, "SerialEnsembleScoreArithmetic",
        "Arithmetic used to compare candidate prior-NLL scores.")
        .value("Double", ldpc::SerialEnsembleScoreArithmetic::Double,
               "Sum double-precision costs in bit order.")
        .value("Integer", ldpc::SerialEnsembleScoreArithmetic::Integer,
               "Sum the per-bit costs as int64 at a fixed binary scale chosen "
               "at construction. Addition is exact, so the sum does not "
               "depend on summation order. Equal scores report a tie and the "
               "lowest member ID wins, as under Double.");

    nb::enum_<ldpc::SerialEnsembleBackend>(
        m, "SerialEnsembleBackend",
        "Backend selected for the most recent ensemble call. This includes "
        "cross-shot kernels and within-shot fallbacks. A mixed "
        "call reports the widest executor that ran.")
        .value("Scalar", ldpc::SerialEnsembleBackend::Scalar,
               "Portable scalar execution.")
        .value("Avx2", ldpc::SerialEnsembleBackend::Avx2,
               "AVX2 execution. Cross-shot widths are eight at float32, four "
               "at float64, sixteen at int16 and thirty-two at the int8 "
               "store. Float32 horizontal edge width is eight.")
        .value("Neon", ldpc::SerialEnsembleBackend::Neon,
               "AArch64 NEON execution. This is reported by the direct "
               "inter-frame BP executor (width four at float32, two at "
               "float64, eight at int16, sixteen at int8) on one-member "
               "ensembles and the int8 member store's cross-shot route, and "
               "by the NEON ensemble cross-shot and vertical-wave kernels. "
               "NEON node-lane kernels report NeonNodeLane.")
        .value("Avx512", ldpc::SerialEnsembleBackend::Avx512,
               "AVX-512 execution. Cross-shot widths are sixteen at float32, "
               "eight at float64, thirty-two at int16 and sixty-four at the "
               "int8 store, and int16 vertical-wave width is sixteen. "
               "Choosing between Avx2 and Avx512 at runtime changes only the "
               "vector width, with identical bytes within a given message "
               "precision. Set LDPC_SIMD_BACKEND=avx2 before importing ldpc "
               "to cap selection at Avx2.")
        .value("Avx512NodeLane",
               ldpc::SerialEnsembleBackend::Avx512NodeLane,
               "AVX-512 SIMD over check rows of one member. The width is eight "
               "at float64 and sixteen at float32, int16 or int8.")
        .value("Avx2NodeLane",
               ldpc::SerialEnsembleBackend::Avx2NodeLane,
               "AVX2 SIMD over check rows of one member. Available at float32, "
               "int16 and int8. Int8 uses calibration at construction.")
        .value("NeonNodeLane", ldpc::SerialEnsembleBackend::NeonNodeLane,
               "AArch64 NEON SIMD over check rows of one member, with four "
               "f32 or two f64 lanes per 128-bit NEON register, "
               "byte-identical to the scalar oracle. This is reported "
               "separately from Neon to record which kernel ran.");
