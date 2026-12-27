// backend_registry.hpp
//
// What the CPU supports and which SIMD kernel a decoder may run: the discovery of CPU and operating system, the backend
// of the direct BP decoders, the kernel policy of each route, and one exported row for every object compiled with
// instruction-set flags (whether it was built, and whether it may run here).
//
// Code outside the SIMD objects asks here and never tests the CPU itself.

#ifndef LDPC_RUNTIME_BACKEND_REGISTRY_HPP
#define LDPC_RUNTIME_BACKEND_REGISTRY_HPP

#include <cstddef>
#include <cstdint>

namespace ldpc::runtime {

// The ISA vocabulary is ordered by width, which is what a cap ranks: Scalar
// (nothing), Neon (128-bit, the AArch64 baseline; appended last so the
// x86 enumerators keep their recorded values), Avx2 (256-bit), Avx512
// (512-bit). backend_cap_allows() below is the one place that order is read.
enum class CpuSimdBackend {
    Scalar,
    Avx2,
    Avx512,
    Neon,
};

struct CpuSimdCapabilities {
    bool popcnt = false;
    bool avx2 = false;
    bool fma = false;
    bool bmi2 = false;
    bool avx512f = false;
    bool avx512bw = false;
    bool avx512dq = false;
    bool avx512vl = false;
    bool avx512cd = false;  // read by the sector object alone (its code tables' leading-zero count)
    // AArch64 Advanced SIMD. Mandatory on every AArch64 core, so this is
    // a fact of the target; it is false on every x86 build.
    bool neon = false;
};

// One process-wide upper bound for every CPU SIMD route.  The same enum is
// useful here because Avx512 means "up to AVX-512", Avx2 means "up to AVX2",
// and Scalar forbids all vector objects.  A NEON object is narrower than
// either x86 width, so both x86 caps admit it and only Scalar withholds it:
// the LDPC_SIMD_BACKEND vocabulary is unchanged, and on an AArch64 build
// `avx2` / `avx512` (the default) run NEON while `scalar` / `off` run the
// scalar reference.  LDPC_SIMD_BACKEND is parsed once;
// an invalid value resolves to Scalar for noexcept capability queries and is
// rejected by validate_process_simd_backend_cap().
CpuSimdBackend process_simd_backend_cap() noexcept;
bool process_simd_backend_allows(CpuSimdBackend backend) noexcept;
void validate_process_simd_backend_cap();

// Does an upper bound admit an ISA? One rule, used by the process cap above
// and by every per-decoder `backend=` cap, so "a cap narrows" means the same
// thing wherever a cap is written down.
bool backend_cap_allows(CpuSimdBackend cap, CpuSimdBackend wanted) noexcept;

// Process-wide, immutable CPU plus operating-system SIMD capability snapshot.
// The implementation is compiled at the package baseline ISA.
const CpuSimdCapabilities& cpu_simd_capabilities() noexcept;

const char* backend_name(CpuSimdBackend backend) noexcept;
std::size_t backend_vector_bytes(CpuSimdBackend backend) noexcept;

// ---------------------------------------------------------------------------
// Route-aware kernel selection
//
// CpuSimdBackend answers "which ISA may this process enter" and nothing more.
// It cannot say which kernel a route should run, because one ISA ships two
// very different shapes: the 512-bit cross-shot objects put sixteen shots in a
// zmm register, while AVX-512VL encodes the same masked arithmetic on ymm,
// which is the width sixteen int16 node lanes occupy. A route that wants the
// second and is told "avx512" gets the first. SimdKernel names the executed
// vector width, so a policy row can say which one it meant.
enum class SimdKernel : std::uint8_t {
    Scalar,
    Avx2_256,
    Avx512Vl_256,
    Avx512_512,
    // The 128-bit AArch64 NEON cross-shot object. Appended so the recorded
    // values above (which a batch witness stores as bit positions) stand.
    Neon_128,
};

// The message store a route carries. Selection never
// changes it: this is an input to the policy.
enum class KernelPrecision : std::uint8_t { F32, F64, I16, I8 };

enum class KernelSchedule : std::uint8_t {
    Horizontal,
    Vertical,
    Flooding,
    SingleScan,
};

enum class KernelObjective : std::uint8_t { Throughput, Latency };

// The call shape a route asks the policy about. Every field is
// a fact about the call or the graph; the policy is the only
// place a preference is written down.
struct KernelRequest {
    KernelPrecision precision = KernelPrecision::F32;
    KernelSchedule schedule = KernelSchedule::Horizontal;
    KernelObjective objective = KernelObjective::Throughput;
    // Shots this call puts through the route. Zero means the caller states no
    // call shape at all (a raw-ABI entry point, or a process-level default
    // resolved before any call exists) and the policy
    // answers with the process default.
    std::size_t shots = 0;
    std::size_t members = 1;
    std::size_t max_check_degree = 0;
    // Layer geometry. `layered` says the route visits a colouring's
    // layers; the layer count and the median layer
    // size let the policy price lane packing for the intra-layer node-parallel
    // routes without re-tiling the graph here.
    bool layered = false;
    std::size_t layer_count = 0;
    std::size_t median_layer_size = 0;
    // A decoder's explicit `backend=` (`forced`: a backend
    // was named) narrows availability to `forced_backend`, as
    // LDPC_SIMD_BACKEND narrows the process, and the rows
    // answer from what is left. Naming `neon` also admits the
    // f32 and f64 NEON node lanes, which no other call takes.
    bool forced = false;
    CpuSimdBackend forced_backend = CpuSimdBackend::Avx512;
};

// Which of the four kernel shapes exist for one route. Route-local by
// construction: the one-shot edge rows have no AVX-512 form and the int16
// node lane has no 512-bit one, so "what this build compiled for
// this route" is the input.
struct SimdKernelAvailability {
    bool avx2_256 = false;
    bool avx512vl_256 = false;
    bool avx512_512 = false;
    bool neon_128 = false;
    // A hardware fact beside the shapes: this CPU executes AVX-512F/BW/DQ/VL,
    // whatever the build or a cap leaves of the shapes above. Set by
    // resolve_kernel_availability() from the CPU snapshot and kept by every
    // cap, so a row that reads it answers alike under LDPC_SIMD_BACKEND and
    // a named `backend=`.
    bool cpu_avx512 = false;
};

// Widest runtime-available register shape, before route policy narrows it.
SimdKernel widest_available(const SimdKernelAvailability&) noexcept;

// Which kernel family the answering row names. The kernel enum says which
// register shape runs; it cannot say which object family the caller should
// enter, and the node lane is a different physical object from the cross-shot
// and one-shot kernels at the same ISA. A family-specific caller (the node
// lane's) acts on this field: a fallback row's answer
// routes to the fallback family, and the node-lane row's refusal is binding.
// The integer engine enters the flooding row object by its family alone.
enum class SimdKernelFamily : std::uint8_t { General, NodeLane, FloodingRow };

struct SimdKernelPlan {
    SimdKernel kernel = SimdKernel::Scalar;
    // The name of the row that chose it, as explain() and the tests give it.
    const char* evidence = "";
    SimdKernelFamily family = SimdKernelFamily::General;
};

// One decoder's resolved plan.
//
// Every input the table reads is known at construction (graph shape, max
// degrees, precision, schedule, logical output, layer geometry, and the
// decoder's own backend cap) except the shot count, and the table reads that
// only through three bands: no shape stated, one shot, two or more. So a
// decoder resolves the table once and stores these three answers; call time is
// then a band branch and no policy work at all, per shot or otherwise.
//
// This is also how the per-decoder cap reaches every route: it is baked into
// the stored plan, so a route that consults the plan cannot miss it.
struct RouteKernelPlan {
    SimdKernelPlan unstated;    // shots == 0
    SimdKernelPlan batch_one;   // shots == 1
    SimdKernelPlan cross_shot;  // shots >= 2

    // The whole of call time. Two comparisons, no table.
    const SimdKernelPlan& for_shots(std::size_t shots) const noexcept {
        if (shots == 0) {
            return unstated;
        }
        return shots == 1 ? batch_one : cross_shot;
    }
};

// Remove from a route's compiled set everything this CPU cannot execute and
// everything LDPC_SIMD_BACKEND caps away. Calling this is what makes "auto
// never selects an unavailable or capability-capped
// kernel" true in one place.
SimdKernelAvailability resolve_kernel_availability(
    SimdKernelAvailability built) noexcept;

// The policy. One function, one table of named rows, pure: no CPUID, no
// environment, no allocation, no ordering. `available` must already have been
// through resolve_kernel_availability().
SimdKernelPlan select_simd_kernel(
    const KernelRequest& request,
    const SimdKernelAvailability& available) noexcept;

// Resolve the table's three shot bands for one decoder, once.
// `request.shots` is ignored: this function supplies the band representatives
// itself, which is what makes the stored plan exactly equal to asking the
// table with any shot count in that band.
RouteKernelPlan plan_simd_kernels(
    const KernelRequest& request,
    const SimdKernelAvailability& available) noexcept;

// The `backend=` vocabulary, parsed once in the one place that owns it.
// Returns false for anything outside {"auto","scalar","neon","avx2","avx512"};
// "auto" yields `forced == false`.
bool parse_backend_request(const char* text, bool& forced,
                           CpuSimdBackend& backend) noexcept;
const char* simd_kernel_name(SimdKernel kernel) noexcept;
std::size_t simd_kernel_vector_bytes(SimdKernel kernel) noexcept;
// How many messages of one precision fit in one of this kernel's registers.
// (register bytes / message bytes), so f32 gives 16/8/4 at 512/256/128 bits,
// int16 gives 32/16/8 and int8 gives 64/32/16. Zero for Scalar, which has no
// register shape. This is packed storage capacity. The i8 node
// iterations stage int32 rows: 16 on AVX-512 and four on NEON.
// Use a route's executed layout width for row/column occupancy.
std::size_t simd_kernel_lane_count(SimdKernel kernel,
                                   KernelPrecision precision) noexcept;

// Whether a node-lane object is adopted without being forced. The zmm and ymm
// objects are; the 128-bit NEON f32 object is not: at four f32 lanes it is
// byte-identical to the edge-as-lane round it would replace and no faster.
//
// Sixteen lanes amortise the per-slot mask, ladder and repack
// work over four times as many nodes; four lanes cannot.
// A decoder that names `backend='neon'` runs it.
bool simd_kernel_node_lane_adopts_unforced(
    SimdKernel kernel,
    KernelPrecision precision = KernelPrecision::F32) noexcept;
// The ISA a kernel needs: the bridge back to the CpuSimdBackend vocabulary
// the process cap and the reporting entry points speak.
CpuSimdBackend simd_kernel_isa(SimdKernel kernel) noexcept;

// ---------------------------------------------------------------------------
// The route capability export
//
// One row per ISA-flagged object a CPU route can enter: which family owns the
// route, at which message precision, on which axis, at which ISA and lane
// width, and whether this build compiled it and this process may run it.
// The scalar reference bodies are always compiled and are not rows.
//
// The rows live here because this translation unit is compiled inside the
// ISA-kernel library, so it sees the same per-object LDPC_HAVE_* build
// definitions the dispatchers are compiled under; nothing above the library
// can. `runtime_available` asks the same CPU/OS feature set and the same
// LDPC_SIMD_BACKEND cap each object's own dispatch probe asks (the feature
// set is named per row below). A binding-side drift guard compares the two.
//
// `lane_width` is the width the object's route witness reports (the executed
// lane count, which is the packed message count for the cross-shot tiles and
// the node count for the within-shot devices). `used_by` names every family
// that enters the object, so a family-specific table (the ensemble parity
// grid, for one) can be derived.
struct RouteCapability {
    const char* family = "";
    const char* used_by = "";   // comma-separated family names
    KernelPrecision precision = KernelPrecision::F32;
    const char* route = "";     // cross_shot | intra_frame | edge | node_lane
                                // | vertical_wave | sector_lanes
                                // | sector_single_shot | repair
    const char* axis = "";      // horizontal | vertical | any
    CpuSimdBackend isa = CpuSimdBackend::Scalar;
    const char* object = "";    // translation-unit stem
    std::size_t lane_width = 0;
    bool compiled = false;
    bool runtime_available = false;
};

// Every row this source tree defines, in a stable order, whether or not this
// build compiled it. Cheap (a static table and the cached CPU snapshot).
std::size_t route_capability_count() noexcept;
RouteCapability route_capability(std::size_t index) noexcept;

const char* kernel_precision_name(KernelPrecision precision) noexcept;

}  // namespace ldpc::runtime

#endif  // LDPC_RUNTIME_BACKEND_REGISTRY_HPP
