// module/plan_owner_specs.inc
//
// Define the keyword table for native owners that DecodingPlan compiles to
// (PlanKeyword, PlanOwnerSpec, kPlan*Keywords and kPlanOwnerSpecs) and a
// helper to split comma-separated lists.
//
// ldpc_bindings.cpp includes this file inside namespace ldpc_py. It is not a
// self-contained header.

// The table also covers owners outside DecoderSpec (sector and window). Each
// row lists the keywords routed to that owner, where each keyword belongs, and
// the accepted backends. `DecodingPlan.validate` rejects any execution key or
// backend absent from the row, and `ExecutionProfile` and `DecodingPlan` take
// their option sets from the union of all rows. Native inference keywords are
// omitted here because the native constructors validate them.
// `tests/interface/test_decoder_capability_registry.py` checks every CPU
// execution entry against the bound constructor signatures.
//
// Extend a row when a native owner gains an ExecutionProfile control. Add a
// row when the plan layer gains an owner. `devices` gives the device class
// that accepts the keyword (`kPlanCpu`, `kPlanCuda` or both). `precisions`
// lists the allowed plan precisions, or is empty when every precision of the
// owner accepts it.
enum PlanKeywordDevice : std::uint8_t {
    kPlanCpu = 1,
    kPlanCuda = 2,
    kPlanAnyDevice = kPlanCpu | kPlanCuda,
};

struct PlanKeyword final {
    const char* name;
    // "execution": an ExecutionProfile control; "inference": a DecodingPlan
    // choice; "problem": supplied by the compile() call.
    const char* scope;
    // True for dedicated DecodingPlan/ExecutionProfile fields and compile()
    // arguments, which are rejected in options mappings.
    bool field;
    std::uint8_t devices;
    const char* precisions;
};

struct PlanOwnerSpec final {
    const char* family;
    const char* owner;
    const char* backends;  // comma list; 'auto' and the CPU caps, then 'cuda'
    std::span<const PlanKeyword> keywords;
};

// Every row includes the plan and profile fields and compile() arguments.
#define LDPC_PLAN_FIELDS                                                       \
    PlanKeyword{"precision", "inference", true, kPlanAnyDevice, ""},           \
    PlanKeyword{"backend", "execution", true, kPlanAnyDevice, ""},             \
    PlanKeyword{"num_threads", "execution", true, kPlanAnyDevice, ""},         \
    PlanKeyword{"pcm", "problem", true, kPlanAnyDevice, ""},                   \
    PlanKeyword{"channel_probs", "problem", true, kPlanAnyDevice, ""},         \
    PlanKeyword{"channel_llrs", "problem", true, kPlanAnyDevice, ""},          \
    PlanKeyword{"logical_observables", "problem", true, kPlanAnyDevice, ""}

#define LDPC_PLAN_EXEC(name_, devices_)                                        \
    PlanKeyword{name_, "execution", false, devices_, ""}

// List an inference keyword only when a backend restricts it.
// `DecodingPlan.validate` rejects it on any owner or device that omits it, and
// the native constructors validate its value.
#define LDPC_PLAN_INFER(name_, devices_)                                       \
    PlanKeyword{name_, "inference", false, devices_, ""}

// `member_cutoff` applies on both backends to ensembles and to the sector
// decoder's paths.
#define LDPC_PLAN_ENSEMBLE_INFERENCE                                           \
    LDPC_PLAN_INFER("member_cutoff", kPlanAnyDevice)

// The central CUDA pipelines' launch and staging controls
// (src_python/gpu/cuda_bindings.hpp).
#define LDPC_PLAN_CUDA_CENTRAL                                                 \
    LDPC_PLAN_EXEC("device_id", kPlanCuda),                                    \
    LDPC_PLAN_EXEC("chunk_shots", kPlanCuda),                                  \
    LDPC_PLAN_EXEC("cooperative_threads", kPlanCuda),                          \
    LDPC_PLAN_EXEC("use_cuda_graph", kPlanCuda),                               \
    LDPC_PLAN_EXEC("stream_chunks", kPlanCuda),                                \
    LDPC_PLAN_EXEC("collect_posteriors", kPlanCuda),                           \
    LDPC_PLAN_EXEC("repair_workspace_budget_bytes", kPlanCuda),                \
    LDPC_PLAN_EXEC("repair_device_headroom_bytes", kPlanCuda)

// The CUDA LSD repair owners' local arena controls.
#define LDPC_PLAN_CUDA_LSD                                                     \
    LDPC_PLAN_EXEC("lsd_local_columns", kPlanCuda),                            \
    LDPC_PLAN_EXEC("lsd_local_rows", kPlanCuda),                               \
    LDPC_PLAN_EXEC("lsd_overflow_slots", kPlanCuda)

// The CPU serial-schedule ensemble executor controls.
#define LDPC_PLAN_ENSEMBLE_CPU                                                 \
    LDPC_PLAN_EXEC("_simd_mode", kPlanCpu),                                    \
    LDPC_PLAN_EXEC("_execution_policy", kPlanCpu),                             \
    LDPC_PLAN_EXEC("_node_lane_mode", kPlanCpu),                               \
    LDPC_PLAN_EXEC("_vertical_wave_mode", kPlanCpu),                           \
    LDPC_PLAN_EXEC("_chunk_byte_budget", kPlanCpu),                            \
    LDPC_PLAN_EXEC("collect_statistics", kPlanCpu)

#define LDPC_PLAN_REPAIR_POOL LDPC_PLAN_EXEC("repair_pool_budget_bytes", kPlanCpu)

inline constexpr PlanKeyword kPlanBpKeywords[] = {
    LDPC_PLAN_FIELDS, LDPC_PLAN_CUDA_CENTRAL};
// Integer BP+LSD and BP+OSD lanes do not accept repair_pool_budget_bytes.
// Only LSD owners accept the CUDA LSD arena keys.
inline constexpr PlanKeyword kPlanBpRepairKeywords[] = {
    LDPC_PLAN_FIELDS, LDPC_PLAN_CUDA_CENTRAL, LDPC_PLAN_CUDA_LSD,
    PlanKeyword{"repair_pool_budget_bytes", "execution", false, kPlanCpu, "f32,f64"}};
inline constexpr PlanKeyword kPlanBpOsdKeywords[] = {
    LDPC_PLAN_FIELDS, LDPC_PLAN_CUDA_CENTRAL,
    PlanKeyword{"repair_pool_budget_bytes", "execution", false, kPlanCpu, "f32,f64"}};
inline constexpr PlanKeyword kPlanSolverKeywords[] = {
    LDPC_PLAN_FIELDS, LDPC_PLAN_CUDA_CENTRAL, LDPC_PLAN_CUDA_LSD, LDPC_PLAN_REPAIR_POOL};
inline constexpr PlanKeyword kPlanOsdSolverKeywords[] = {
    LDPC_PLAN_FIELDS, LDPC_PLAN_CUDA_CENTRAL, LDPC_PLAN_REPAIR_POOL};
inline constexpr PlanKeyword kPlanEnsembleKeywords[] = {
    LDPC_PLAN_FIELDS, LDPC_PLAN_ENSEMBLE_CPU, LDPC_PLAN_CUDA_CENTRAL,
    LDPC_PLAN_ENSEMBLE_INFERENCE};
inline constexpr PlanKeyword kPlanEnsembleRepairKeywords[] = {
    LDPC_PLAN_FIELDS, LDPC_PLAN_ENSEMBLE_CPU, LDPC_PLAN_REPAIR_POOL,
    LDPC_PLAN_CUDA_CENTRAL, LDPC_PLAN_CUDA_LSD, LDPC_PLAN_ENSEMBLE_INFERENCE};
inline constexpr PlanKeyword kPlanEnsembleOsdKeywords[] = {
    LDPC_PLAN_FIELDS, LDPC_PLAN_ENSEMBLE_CPU, LDPC_PLAN_REPAIR_POOL,
    LDPC_PLAN_CUDA_CENTRAL, LDPC_PLAN_ENSEMBLE_INFERENCE};
// SectorDecoder (src_python/ldpc_sector_bindings.cpp) takes _force_lane_width
// (a private hook) and path_refill on CPU, and other execution keys on CUDA.
inline constexpr PlanKeyword kPlanSectorKeywords[] = {
    LDPC_PLAN_FIELDS,
    LDPC_PLAN_EXEC("_force_lane_width", kPlanCpu),
    LDPC_PLAN_EXEC("node_lane_mode", kPlanCuda),
    LDPC_PLAN_EXEC("path_refill", kPlanCpu),
    LDPC_PLAN_EXEC("device_id", kPlanCuda),
    LDPC_PLAN_EXEC("chunk_shots", kPlanCuda),
    LDPC_PLAN_EXEC("use_cuda_graph", kPlanCuda),
    LDPC_PLAN_EXEC("cooperative_threads", kPlanCuda),
    LDPC_PLAN_EXEC("stream_chunks", kPlanCuda),
    LDPC_PLAN_EXEC("collect_statistics", kPlanCuda),
    LDPC_PLAN_EXEC("repair_workspace_budget_bytes", kPlanCuda),
    LDPC_PLAN_EXEC("memory_budget", kPlanCuda),
    LDPC_PLAN_ENSEMBLE_INFERENCE,
    LDPC_PLAN_INFER("proof", kPlanAnyDevice)};
// Window and stream owners wrap an inner owner. A key is accepted if the inner
// or wrapper row lists it, and the wrappers add no extra keys.
inline constexpr PlanKeyword kPlanWrapperKeywords[] = {LDPC_PLAN_FIELDS};

#undef LDPC_PLAN_FIELDS
#undef LDPC_PLAN_CUDA_LSD
#undef LDPC_PLAN_EXEC
#undef LDPC_PLAN_INFER
#undef LDPC_PLAN_ENSEMBLE_INFERENCE
#undef LDPC_PLAN_CUDA_CENTRAL
#undef LDPC_PLAN_ENSEMBLE_CPU
#undef LDPC_PLAN_REPAIR_POOL

inline constexpr const char* kPlanAllBackends = "auto,scalar,neon,avx2,avx512,cuda";

inline constexpr PlanOwnerSpec kPlanOwnerSpecs[] = {
    {"bp", "BpDecoder", kPlanAllBackends, kPlanBpKeywords},
    {"bp_lsd", "BpLsdDecoder", kPlanAllBackends, kPlanBpRepairKeywords},
    {"bp_osd", "BpOsdDecoder", kPlanAllBackends, kPlanBpOsdKeywords},
    {"lsd", "LsdDecoder", kPlanAllBackends, kPlanSolverKeywords},
    {"osd", "OsdDecoder", kPlanAllBackends, kPlanOsdSolverKeywords},
    {"ensemble_bp", "EnsembleBpDecoder", kPlanAllBackends, kPlanEnsembleKeywords},
    {"ensemble_bp_lsd", "EnsembleBpLsdDecoder", kPlanAllBackends,
     kPlanEnsembleRepairKeywords},
    {"ensemble_bp_osd", "EnsembleBpOsdDecoder", kPlanAllBackends,
     kPlanEnsembleOsdKeywords},
    {"sector", "SectorDecoder", kPlanAllBackends, kPlanSectorKeywords},
    {"window", "SlidingWindowDecoder", kPlanAllBackends, kPlanWrapperKeywords},
};

static nb::tuple plan_comma_list(const char* text) {
    nb::list items;
    std::string_view rest(text);
    while (!rest.empty()) {
        const auto comma = rest.find(',');
        items.append(std::string(rest.substr(0, comma)));
        if (comma == std::string_view::npos) break;
        rest.remove_prefix(comma + 1);
    }
    return nb::tuple(items);
}
