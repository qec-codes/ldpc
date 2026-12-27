// backend_registry.cpp
//
// Detects what the CPU and the operating system support, chooses the kernel of
// each route, and exports the capabilities of every route.
//
// Compiled for the baseline instruction set inside the library of the SIMD
// kernels, so the export sees which objects this build holds.

#include "backend_registry.hpp"

#include "../core/error.hpp"

#include <cstdlib>
#include <cstring>

namespace ldpc::runtime {
namespace {

struct ProcessBackendConfig {
    CpuSimdBackend cap = CpuSimdBackend::Avx512;
    bool valid = true;
};

CpuSimdCapabilities detect_cpu_simd_capabilities() noexcept {
    CpuSimdCapabilities capabilities;
#if !defined(LDPC_DISABLE_SIMD) && \
    (defined(__x86_64__) || defined(_M_X64)) && \
    (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    // Not under an MSVC-style front end (clang-cl): it builds no vector object,
    // and the builtins need the compiler runtime's __cpu_model, which an
    // MSVC-style link does not supply.
    // These builtins include the operating system's XSAVE/XCR0 enablement in
    // addition to CPUID feature bits, so a disabled vector state never passes.
    capabilities.popcnt = __builtin_cpu_supports("popcnt");
    capabilities.avx2 = __builtin_cpu_supports("avx2");
    capabilities.fma = __builtin_cpu_supports("fma");
    capabilities.bmi2 = __builtin_cpu_supports("bmi2");
    capabilities.avx512f = __builtin_cpu_supports("avx512f");
    capabilities.avx512bw = __builtin_cpu_supports("avx512bw");
    capabilities.avx512dq = __builtin_cpu_supports("avx512dq");
    capabilities.avx512vl = __builtin_cpu_supports("avx512vl");
    capabilities.avx512cd = __builtin_cpu_supports("avx512cd");
    // GCC and clang enable POPCNT with -mavx2 and -mavx512f and the vector
    // objects execute it, so neither width is reported without it.
    capabilities.avx2 = capabilities.avx2 && capabilities.popcnt;
    capabilities.avx512f = capabilities.avx512f && capabilities.popcnt;
#endif
#if !defined(LDPC_DISABLE_SIMD) && \
    (defined(__aarch64__) || defined(_M_ARM64)) && defined(__ARM_NEON)
    // Advanced SIMD is architecturally mandatory on AArch64: no CPUID or
    // OS-enablement question exists, so the target macro is the answer.
    capabilities.neon = true;
#endif
    return capabilities;
}

const ProcessBackendConfig& process_backend_config() noexcept {
    static const ProcessBackendConfig config = []() noexcept {
        const char* value = std::getenv("LDPC_SIMD_BACKEND");
        if (value == nullptr || *value == '\0' ||
            std::strcmp(value, "avx512") == 0) {
            return ProcessBackendConfig{CpuSimdBackend::Avx512, true};
        }
        if (std::strcmp(value, "avx2") == 0) {
            return ProcessBackendConfig{CpuSimdBackend::Avx2, true};
        }
        if (std::strcmp(value, "scalar") == 0 ||
            std::strcmp(value, "off") == 0) {
            return ProcessBackendConfig{CpuSimdBackend::Scalar, true};
        }
        // No noexcept capability query may accidentally enter a vector
        // object after malformed process configuration.  The validating
        // entry below turns this closed state into the public diagnostic.
        return ProcessBackendConfig{CpuSimdBackend::Scalar, false};
    }();
    return config;
}

}  // namespace

CpuSimdBackend process_simd_backend_cap() noexcept {
    return process_backend_config().cap;
}

bool backend_cap_allows(CpuSimdBackend cap,
                        CpuSimdBackend wanted) noexcept {
    switch (wanted) {
        case CpuSimdBackend::Scalar:
            return true;
        case CpuSimdBackend::Neon:
            // The narrowest vector width: every vector cap admits it.
            return cap != CpuSimdBackend::Scalar;
        case CpuSimdBackend::Avx2:
            return cap == CpuSimdBackend::Avx2 || cap == CpuSimdBackend::Avx512;
        case CpuSimdBackend::Avx512:
            return cap == CpuSimdBackend::Avx512;
    }
    return false;
}

bool process_simd_backend_allows(CpuSimdBackend backend) noexcept {
    return backend_cap_allows(process_simd_backend_cap(), backend);
}

void validate_process_simd_backend_cap() {
    if (!process_backend_config().valid) {
        LDPC_THROW(
            "LDPC_SIMD_BACKEND must be one of: avx512, avx2, scalar, off");
    }
}

const CpuSimdCapabilities& cpu_simd_capabilities() noexcept {
    static const CpuSimdCapabilities capabilities =
        detect_cpu_simd_capabilities();
    return capabilities;
}

SimdKernel widest_available(
    const SimdKernelAvailability& available) noexcept {
    if (available.avx512_512) {
        return SimdKernel::Avx512_512;
    }
    if (available.avx512vl_256) {
        return SimdKernel::Avx512Vl_256;
    }
    if (available.avx2_256) {
        return SimdKernel::Avx2_256;
    }
    if (available.neon_128) {
        return SimdKernel::Neon_128;
    }
    return SimdKernel::Scalar;
}

const char* backend_name(CpuSimdBackend backend) noexcept {
    switch (backend) {
        case CpuSimdBackend::Avx512:
            return "avx512";
        case CpuSimdBackend::Avx2:
            return "avx2";
        case CpuSimdBackend::Neon:
            return "neon";
        case CpuSimdBackend::Scalar:
            return "scalar";
    }
    return "scalar";
}

std::size_t backend_vector_bytes(CpuSimdBackend backend) noexcept {
    switch (backend) {
        case CpuSimdBackend::Avx512:
            return 64;
        case CpuSimdBackend::Avx2:
            return 32;
        case CpuSimdBackend::Neon:
            return 16;
        case CpuSimdBackend::Scalar:
            return 0;
    }
    return 0;
}

// Route-aware ISA and width policy. Geometry admission remains with each
// family. A stable tag that names the rule accompanies every answer.

namespace {

// A node wave must fill two tiles at the chosen object's lane width.
constexpr std::size_t kNodeLaneWaveWidthMultiple = 2;

// Above this check-row degree the packed vertical record cannot encode a
// row, so the wide vertical object is not the shape to prefer on that graph.
constexpr std::size_t kVerticalWideMaxCheckDegree = 510;

// Stable tags. Text, so the tag survives out through a
// diagnostic without a second table to translate it.
// The tag of an object admitted only because the decoder named its
// backend.
constexpr const char* kEvidenceForced = "forced-test-control";
constexpr const char* kEvidenceNoVector = "no-vector-kernel-available";
constexpr const char* kEvidenceVerticalBatchOne =
    "vertical-batch-one-single-path-scalar";
constexpr const char* kEvidenceNodeLane = "layered-latency-node-lane";
constexpr const char* kEvidenceIntraFrame =
    "horizontal-batch-one-within-shot";
// Int8: the round of an int8 member of an ensemble, sixteen edges of one row
// per vector. One shot of the direct decoder runs the edge rows of row 3 where
// this row names a vector kernel.
constexpr const char* kEvidenceI8IntraFrame =
    "horizontal-i8-batch-one-intra-frame";
// Node lanes, int8, the 256-bit rung: the width-8 AVX2 sibling of the
// kernel above, for processes whose widest register is a ymm.
//
// Its bytes are those of the scalar route it replaces, and the
// tag is its own, so the witness names the rung that ran.
constexpr const char* kEvidenceI8IntraFrameAvx2 =
    "horizontal-i8-batch-one-intra-frame-avx2";
// Node lanes, int8, the 128-bit rung: the AArch64 object
// (layered_single_i8_neon.hpp), sixteen edges per register with underfilled
// final blocks. The only vector object an AArch64 build has, so the
// row resolves to it there; its own tag so the witness
// names the rung.
constexpr const char* kEvidenceI8IntraFrameNeon =
    "horizontal-i8-batch-one-intra-frame-neon";
// The narrow object for one shot, chosen by arithmetic: one shot occupies
// one lane whatever the width of the register, so a wider one gains nothing.
// The row serves the shapes that no row above or below covers, such as an f64
// lane or a flooding schedule, and its tag tells it apart from the rows that
// rest on a timing.
constexpr const char* kEvidenceBatchOneNarrow = "batch-one-narrow-seeded";
// The scalar body in place of the narrow object, where a timing favours it.
constexpr const char* kEvidenceBatchOneScalar =
    "batch-one-per-shot-scalar";
// The flooding row object, in place of the scalar kernel at every
// precision it serves.
constexpr const char* kEvidenceFloodingWithinShot =
    "flooding-batch-one-within-shot";
// The NEON flooding row object (four f32, two f64, eight
// int16 or int8 edges per register) in place of the scalar kernel on AArch64,
// byte-identical to it.
constexpr const char* kEvidenceFloodingWithinShotNeon =
    "flooding-batch-one-within-shot-neon";
constexpr const char* kEvidenceVerticalDegree =
    "vertical-cross-shot-degree-bound";
constexpr const char* kEvidenceCrossShotWide = "cross-shot-large-batch";
constexpr const char* kEvidenceProcessDefault = "cross-shot-process-default";

bool kernel_is_available(SimdKernel kernel,
                         const SimdKernelAvailability& available) noexcept {
    switch (kernel) {
        case SimdKernel::Scalar:
            return true;
        case SimdKernel::Avx2_256:
            return available.avx2_256;
        case SimdKernel::Avx512Vl_256:
            return available.avx512vl_256;
        case SimdKernel::Avx512_512:
            return available.avx512_512;
        case SimdKernel::Neon_128:
            return available.neon_128;
    }
    return false;
}

// The nearest available kernel to the one a row named: the same executed width
// first (a 256-bit row is answered by either 256-bit object), then the other
// widths, then Scalar. It never falls to Scalar while a vector object this
// process may enter exists: an AVX-512-only build declining to Scalar
// would be a capability decline, and the capping above has
// already removed everything this process may not run.
SimdKernel nearest_available(
    SimdKernel preferred,
    const SimdKernelAvailability& available) noexcept {
    if (kernel_is_available(preferred, available)) {
        return preferred;
    }
    // Rows are indexed by the preferred kernel's enumerator (Scalar,
    // Avx2_256, Avx512Vl_256, Avx512_512, Neon_128) and each already answers
    // a 256-bit row with the other 256-bit object first. That is what the
    // int16 node lane's answer takes: `Avx512Vl_256` withheld by a cap
    // resolves to `Avx2_256`, which the 256-bit int16 node-lane object serves,
    // with no new row and no change here. The 128-bit NEON object is the last
    // vector rung of every row: it is the only vector object an AArch64 build
    // has, so every row of an x86 object
    // resolves to it there.
    static constexpr SimdKernel kFallback[5][4] = {
        {SimdKernel::Scalar, SimdKernel::Scalar, SimdKernel::Scalar,
         SimdKernel::Scalar},
        {SimdKernel::Avx512Vl_256, SimdKernel::Avx512_512,
         SimdKernel::Neon_128, SimdKernel::Scalar},
        {SimdKernel::Avx2_256, SimdKernel::Avx512_512, SimdKernel::Neon_128,
         SimdKernel::Scalar},
        {SimdKernel::Avx512Vl_256, SimdKernel::Avx2_256, SimdKernel::Neon_128,
         SimdKernel::Scalar},
        {SimdKernel::Scalar, SimdKernel::Scalar, SimdKernel::Scalar,
         SimdKernel::Scalar},
    };
    for (const SimdKernel candidate :
         kFallback[static_cast<std::size_t>(preferred)]) {
        if (kernel_is_available(candidate, available)) {
            return candidate;
        }
    }
    return SimdKernel::Scalar;
}

SimdKernelAvailability narrow_to_isa(const SimdKernelAvailability& available,
                                     CpuSimdBackend cap) noexcept {
    SimdKernelAvailability narrowed;
    // A cap narrows the shapes alone.
    narrowed.cpu_avx512 = available.cpu_avx512;
    if (cap == CpuSimdBackend::Scalar) {
        return narrowed;
    }
    // Every vector cap admits the 128-bit object; the one rule is
    // backend_cap_allows(), read here through the same predicate.
    narrowed.neon_128 = available.neon_128 &&
                        backend_cap_allows(cap, CpuSimdBackend::Neon);
    narrowed.avx2_256 = available.avx2_256 &&
                        backend_cap_allows(cap, CpuSimdBackend::Avx2);
    if (cap == CpuSimdBackend::Avx512) {
        narrowed.avx512vl_256 = available.avx512vl_256;
        narrowed.avx512_512 = available.avx512_512;
    }
    return narrowed;
}

}  // namespace

SimdKernelAvailability resolve_kernel_availability(
    SimdKernelAvailability built) noexcept {
    const CpuSimdCapabilities& cpu = cpu_simd_capabilities();
    SimdKernelAvailability resolved;
    resolved.avx2_256 = built.avx2_256 && cpu.avx2 && cpu.fma && cpu.bmi2 &&
                        process_simd_backend_allows(CpuSimdBackend::Avx2);
    resolved.cpu_avx512 =
        cpu.avx512f && cpu.avx512bw && cpu.avx512dq && cpu.avx512vl;
    const bool avx512_core =
        resolved.cpu_avx512 &&
        process_simd_backend_allows(CpuSimdBackend::Avx512);
    resolved.avx512_512 = built.avx512_512 && avx512_core;
    resolved.avx512vl_256 = built.avx512vl_256 && avx512_core;
    resolved.neon_128 = built.neon_128 && cpu.neon &&
                        process_simd_backend_allows(CpuSimdBackend::Neon);
    return resolved;
}

bool simd_kernel_node_lane_adopts_unforced(SimdKernel kernel,
                                           KernelPrecision precision) noexcept {
    // The decline is the float objects': four f32 lanes lose to the
    // edge-as-lane round. The int16 object's alternative is the integer
    // member kernel, which its eight lanes beat byte-identically, so it
    // adopts on the shared clause as its x86 twins do.
    return kernel != SimdKernel::Neon_128 || precision == KernelPrecision::I16;
}

SimdKernelPlan select_simd_kernel(
    const KernelRequest& request,
    const SimdKernelAvailability& available) noexcept {
    // A named backend narrows, exactly as LDPC_SIMD_BACKEND narrows the
    // process: the rows below answer from what the cap leaves. Naming `neon`
    // also admits the 128-bit node lanes no unnamed cap takes (row 2).
    const SimdKernelAvailability usable =
        request.forced ? narrow_to_isa(available, request.forced_backend)
                       : available;
    const bool neon_named =
        request.forced && request.forced_backend == CpuSimdBackend::Neon;

    // Which family a request structurally names: the node lane is the one
    // batch-one layered horizontal latency device.
    const bool node_lane_shape =
        request.shots == 1 && request.layered && request.layer_count != 0 &&
        request.objective == KernelObjective::Latency &&
        request.schedule == KernelSchedule::Horizontal;

    if (widest_available(usable) == SimdKernel::Scalar) {
        return {SimdKernel::Scalar, kEvidenceNoVector};
    }

    const bool batch_one = request.shots == 1;

    // Row 1. An unlayered single vertical path uses its scalar round.
    if (batch_one && request.schedule == KernelSchedule::Vertical &&
        request.members <= 1 && !request.layered) {
        return {SimdKernel::Scalar, kEvidenceVerticalBatchOne};
    }

    // Row 2. Layered horizontal latency uses sufficiently wide waves;
    // int16 retains its measured mean-wave waiver.
    const bool mean_wave_clause_applies =
        request.precision != KernelPrecision::I16;
    // The preferred x86 object fixes the lane count used to price each precision.
    const SimdKernel node_lane_object =
        request.precision == KernelPrecision::I16 ? SimdKernel::Avx512Vl_256
                                                  : SimdKernel::Avx512_512;
    // Use the available ISA, with the NEON object's own width on AArch64.
    const SimdKernel node_lane_kernel =
        nearest_available(node_lane_object, usable);
    const std::size_t node_lane_lanes = simd_kernel_lane_count(
        node_lane_kernel == SimdKernel::Neon_128 ? node_lane_kernel
                                                 : node_lane_object,
        request.precision);
    // The objects an unnamed cap takes enter this row; the others only under
    // a named `neon`, and their tag says so.
    const bool node_lane_measured = simd_kernel_node_lane_adopts_unforced(
        node_lane_kernel, request.precision);
    if (node_lane_shape && node_lane_lanes != 0 &&
        (node_lane_measured || neon_named) &&
        (!mean_wave_clause_applies ||
         request.median_layer_size >=
             kNodeLaneWaveWidthMultiple * node_lane_lanes)) {
        return {node_lane_kernel,
                node_lane_measured ? kEvidenceNodeLane : kEvidenceForced,
                node_lane_kernel != SimdKernel::Scalar
                    ? SimdKernelFamily::NodeLane
                    : SimdKernelFamily::General};
    }

    // Row 2b. Int8 horizontal names the object of an ensemble's int8 member.
    if (batch_one && request.precision == KernelPrecision::I8 &&
        request.schedule == KernelSchedule::Horizontal) {
        if (kernel_is_available(SimdKernel::Avx512_512, usable)) {
            return {SimdKernel::Avx512_512, kEvidenceI8IntraFrame,
                    SimdKernelFamily::NodeLane};
        }
        if (kernel_is_available(SimdKernel::Avx2_256, usable)) {
            return {SimdKernel::Avx2_256, kEvidenceI8IntraFrameAvx2,
                    SimdKernelFamily::NodeLane};
        }
        if (kernel_is_available(SimdKernel::Neon_128, usable)) {
            return {SimdKernel::Neon_128, kEvidenceI8IntraFrameNeon,
                    SimdKernelFamily::NodeLane};
        }
        return {SimdKernel::Scalar, kEvidenceI8IntraFrame,
                SimdKernelFamily::General};
    }

    // Row 3. One horizontal shot runs the edge rows
    // (bp/cpu/simd/horizontal_edge.hpp), a 256-bit object on x86, which an
    // AVX-512 process runs too, and the NEON one on AArch64.
    if (batch_one && request.schedule == KernelSchedule::Horizontal) {
        return {nearest_available(SimdKernel::Avx2_256, usable),
                kEvidenceIntraFrame};
    }

    // Row 3b. Batch-one flooding, either spelling, of one path: the
    // flooding row object (bp/cpu/simd/horizontal_edge.hpp, the flooding
    // iteration), whose lanes are edges of one row (eight f32, four f64,
    // sixteen int16 or int8 words per 256-bit register). On x86 it is an AVX2
    // object, which an AVX-512 process runs too. A NEON process runs the NEON
    // flooding row object (four f32, two f64, eight int16 or int8 edges per
    // register) at every precision, and a process with neither falls to row
    // 4. Member cohorts and layered requests keep row 4's seeded answer, as
    // they do on the other schedules.
    const bool flooding_schedule =
        request.schedule == KernelSchedule::SingleScan ||
        request.schedule == KernelSchedule::Flooding;
    if (batch_one && request.members <= 1 && !request.layered &&
        flooding_schedule && kernel_is_available(SimdKernel::Avx2_256, usable)) {
        return {SimdKernel::Avx2_256, kEvidenceFloodingWithinShot, SimdKernelFamily::FloodingRow};
    }
    if (batch_one && request.members <= 1 && !request.layered &&
        flooding_schedule && kernel_is_available(SimdKernel::Neon_128, usable)) {
        return {SimdKernel::Neon_128, kEvidenceFloodingWithinShotNeon, SimdKernelFamily::FloodingRow};
    }

    // Row 4. Other unlayered single paths prefer scalar at one shot;
    // member cohorts and layered calls retain their narrow vector choice.
    if (batch_one) {
        if (request.members > 1 || request.layered) {
            return {nearest_available(SimdKernel::Avx2_256, usable),
                    kEvidenceBatchOneNarrow};
        }
        return {SimdKernel::Scalar, kEvidenceBatchOneScalar};
    }

    // Row 5. Long vertical rows prefer the narrow record shape.
    if (request.schedule == KernelSchedule::Vertical &&
        request.max_check_degree > kVerticalWideMaxCheckDegree) {
        return {nearest_available(SimdKernel::Avx2_256, usable),
                kEvidenceVerticalDegree};
    }

    // Row 6. Multi-shot calls use the widest admitted object.
    if (request.shots >= 2) {
        return {nearest_available(SimdKernel::Avx512_512, usable),
                kEvidenceCrossShotWide};
    }

    // Row 7. `shots == 0`: no call shape was stated at all, which is the
    // question a raw-ABI entry point and a process-level default ask. The
    // answer is the narrow width, because a wider one costs the calls that are
    // too small to fill it.
    return {nearest_available(SimdKernel::Avx2_256, usable),
            kEvidenceProcessDefault};
}

RouteKernelPlan plan_simd_kernels(
    const KernelRequest& request,
    const SimdKernelAvailability& available) noexcept {
    // The band representatives. `shots` is the only table input a decoder
    // cannot know at construction, and the table reads it only through these
    // three cases, so resolving them here
    // evaluates the table once per band.
    KernelRequest banded = request;
    RouteKernelPlan plan;
    banded.shots = 0;
    plan.unstated = select_simd_kernel(banded, available);
    banded.shots = 1;
    plan.batch_one = select_simd_kernel(banded, available);
    banded.shots = 2;
    plan.cross_shot = select_simd_kernel(banded, available);
    return plan;
}

bool parse_backend_request(const char* text, bool& forced,
                           CpuSimdBackend& backend) noexcept {
    forced = false;
    backend = CpuSimdBackend::Avx512;
    if (text == nullptr) {
        return false;
    }
    if (std::strcmp(text, "auto") == 0) {
        return true;
    }
    if (std::strcmp(text, "scalar") == 0) {
        forced = true;
        backend = CpuSimdBackend::Scalar;
        return true;
    }
    if (std::strcmp(text, "avx2") == 0) {
        forced = true;
        backend = CpuSimdBackend::Avx2;
        return true;
    }
    if (std::strcmp(text, "avx512") == 0) {
        forced = true;
        backend = CpuSimdBackend::Avx512;
        return true;
    }
    if (std::strcmp(text, "neon") == 0) {
        // The 128-bit cap. Like 'scalar' and 'avx2' it always constructs: a
        // process can always run narrower than its hardware, and on x86 the
        // shapes it admits are simply none but Scalar.
        forced = true;
        backend = CpuSimdBackend::Neon;
        return true;
    }
    return false;
}

const char* simd_kernel_name(SimdKernel kernel) noexcept {
    switch (kernel) {
        case SimdKernel::Avx512_512:
            return "avx512_512";
        case SimdKernel::Avx512Vl_256:
            return "avx512vl_256";
        case SimdKernel::Avx2_256:
            return "avx2_256";
        case SimdKernel::Neon_128:
            return "neon_128";
        case SimdKernel::Scalar:
            return "scalar";
    }
    return "scalar";
}

std::size_t simd_kernel_vector_bytes(SimdKernel kernel) noexcept {
    switch (kernel) {
        case SimdKernel::Avx512_512:
            return 64;
        case SimdKernel::Avx512Vl_256:
        case SimdKernel::Avx2_256:
            return 32;
        case SimdKernel::Neon_128:
            return 16;
        case SimdKernel::Scalar:
            return 0;
    }
    return 0;
}

std::size_t simd_kernel_lane_count(SimdKernel kernel,
                                   KernelPrecision precision) noexcept {
    const std::size_t bytes = simd_kernel_vector_bytes(kernel);
    if (bytes == 0) {
        return 0;
    }
    std::size_t message_bytes = 4;
    switch (precision) {
        case KernelPrecision::F64:
            message_bytes = 8;
            break;
        case KernelPrecision::F32:
            message_bytes = 4;
            break;
        case KernelPrecision::I16:
            message_bytes = 2;
            break;
        case KernelPrecision::I8:
            message_bytes = 1;
            break;
    }
    return bytes / message_bytes;
}

CpuSimdBackend simd_kernel_isa(SimdKernel kernel) noexcept {
    switch (kernel) {
        case SimdKernel::Avx512_512:
        case SimdKernel::Avx512Vl_256:
            return CpuSimdBackend::Avx512;
        case SimdKernel::Avx2_256:
            return CpuSimdBackend::Avx2;
        case SimdKernel::Neon_128:
            return CpuSimdBackend::Neon;
        case SimdKernel::Scalar:
            break;
    }
    return CpuSimdBackend::Scalar;
}

// ---------------------------------------------------------------------------
// The route capability export (see the header). Each `kBuilt*` constant below
// is the same LDPC_HAVE_* / LDPC_BP_SIMD_* definition the object's
// dispatcher is compiled under; each row's `Needs` is the feature set that
// dispatcher's own probe asks. Adding an ISA object means adding its row
// here, or the route table (and every table derived from it) will not list it.
// ---------------------------------------------------------------------------

namespace {

#if defined(LDPC_DISABLE_SIMD)
#define LDPC_ROUTE_ROW_BUILT(flag) false
#else
#define LDPC_ROUTE_ROW_BUILT(flag) flag
#endif

#if defined(LDPC_BP_SIMD_AVX2)
constexpr bool kBuiltBpAvx2 = true;
#else
constexpr bool kBuiltBpAvx2 = false;
#endif
#if defined(LDPC_BP_SIMD_AVX512)
constexpr bool kBuiltBpAvx512 = true;
#else
constexpr bool kBuiltBpAvx512 = false;
#endif
#if defined(LDPC_BP_SIMD_NEON)
constexpr bool kBuiltBpNeon = true;
#else
constexpr bool kBuiltBpNeon = false;
#endif
#if defined(LDPC_HAVE_BP_HORIZONTAL_EDGE_AVX2)
constexpr bool kBuiltEdgeAvx2 = true;
#else
constexpr bool kBuiltEdgeAvx2 = false;
#endif
#if defined(LDPC_HAVE_BP_HORIZONTAL_EDGE_NEON)
constexpr bool kBuiltEdgeNeon = true;
#else
constexpr bool kBuiltEdgeNeon = false;
#endif
#if defined(LDPC_HAVE_BP_VERTICAL_WAVE_I16_AVX512)
constexpr bool kBuiltWaveI16Avx512 = true;
#else
constexpr bool kBuiltWaveI16Avx512 = false;
#endif
#if defined(LDPC_HAVE_BP_VERTICAL_WAVE_I16_AVX2)
constexpr bool kBuiltWaveI16Avx2 = true;
#else
constexpr bool kBuiltWaveI16Avx2 = false;
#endif
#if defined(LDPC_HAVE_BP_VERTICAL_WAVE_I16_NEON)
constexpr bool kBuiltWaveI16Neon = true;
#else
constexpr bool kBuiltWaveI16Neon = false;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX2)
constexpr bool kBuiltEnsAvx2 = true;
#else
constexpr bool kBuiltEnsAvx2 = false;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_AVX512)
constexpr bool kBuiltEnsAvx512 = true;
#else
constexpr bool kBuiltEnsAvx512 = false;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NEON)
constexpr bool kBuiltEnsNeon = true;
#else
constexpr bool kBuiltEnsNeon = false;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_I16_AVX512)
constexpr bool kBuiltEnsI16Avx512 = true;
#else
constexpr bool kBuiltEnsI16Avx512 = false;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_I16_NEON)
constexpr bool kBuiltEnsI16Neon = true;
#else
constexpr bool kBuiltEnsI16Neon = false;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_AVX2)
constexpr bool kBuiltEnsVertAvx2 = true;
#else
constexpr bool kBuiltEnsVertAvx2 = false;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_AVX512)
constexpr bool kBuiltEnsVertAvx512 = true;
#else
constexpr bool kBuiltEnsVertAvx512 = false;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_NEON)
constexpr bool kBuiltEnsVertNeon = true;
#else
constexpr bool kBuiltEnsVertNeon = false;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16)
constexpr bool kBuiltEnsVertI16Avx2 = true;
#else
constexpr bool kBuiltEnsVertI16Avx2 = false;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16_AVX512)
constexpr bool kBuiltEnsVertI16Avx512 = true;
#else
constexpr bool kBuiltEnsVertI16Avx512 = false;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16_NEON)
constexpr bool kBuiltEnsVertI16Neon = true;
#else
constexpr bool kBuiltEnsVertI16Neon = false;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX512)
constexpr bool kBuiltNodeAvx512 = true;
#else
constexpr bool kBuiltNodeAvx512 = false;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX2)
constexpr bool kBuiltNodeAvx2 = true;
#else
constexpr bool kBuiltNodeAvx2 = false;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_NEON)
constexpr bool kBuiltNodeNeon = true;
#else
constexpr bool kBuiltNodeNeon = false;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX512)
constexpr bool kBuiltNodeI16Avx512 = true;
#else
constexpr bool kBuiltNodeI16Avx512 = false;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX2)
constexpr bool kBuiltNodeI16Avx2 = true;
#else
constexpr bool kBuiltNodeI16Avx2 = false;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_NEON)
constexpr bool kBuiltNodeI16Neon = true;
#else
constexpr bool kBuiltNodeI16Neon = false;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_AVX512)
constexpr bool kBuiltNodeI8Avx512 = true;
#else
constexpr bool kBuiltNodeI8Avx512 = false;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_AVX2)
constexpr bool kBuiltNodeI8Avx2 = true;
#else
constexpr bool kBuiltNodeI8Avx2 = false;
#endif
#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_NEON)
constexpr bool kBuiltNodeI8Neon = true;
#else
constexpr bool kBuiltNodeI8Neon = false;
#endif
#if defined(LDPC_HAVE_SECTOR_AVX2)
constexpr bool kBuiltSectorAvx2 = true;
#else
constexpr bool kBuiltSectorAvx2 = false;
#endif
#if defined(LDPC_HAVE_SECTOR_AVX512)
constexpr bool kBuiltSectorAvx512 = true;
#else
constexpr bool kBuiltSectorAvx512 = false;
#endif
#if defined(LDPC_HAVE_SECTOR_NEON)
constexpr bool kBuiltSectorNeon = true;
#else
constexpr bool kBuiltSectorNeon = false;
#endif

// The CPU/OS feature set an object's dispatch probe asks, cap included.
enum class Needs : std::uint8_t {
    Avx2,           // ensemble objects, edge, AVX2 wave
    Avx2FmaBmi2,    // direct BP executor and sector lanes
    Avx512FDq,      // float cross-shot and node lane objects
    Avx512FDqBw,    // int16 cross-shot tiles
    Avx512FDqBwVl,  // int16/int8 node lane, int16 vertical wave,
                    // direct BP executor and sector lanes
    Neon,
};

bool needs_met(Needs needs) noexcept {
    const CpuSimdCapabilities& cpu = cpu_simd_capabilities();
    switch (needs) {
        case Needs::Avx2:
            return process_simd_backend_allows(CpuSimdBackend::Avx2) &&
                   cpu.avx2;
        case Needs::Avx2FmaBmi2:
            return process_simd_backend_allows(CpuSimdBackend::Avx2) &&
                   cpu.avx2 && cpu.fma && cpu.bmi2;
        case Needs::Avx512FDq:
            return process_simd_backend_allows(CpuSimdBackend::Avx512) &&
                   cpu.avx512f && cpu.avx512dq;
        case Needs::Avx512FDqBw:
            return process_simd_backend_allows(CpuSimdBackend::Avx512) &&
                   cpu.avx512f && cpu.avx512dq && cpu.avx512bw;
        case Needs::Avx512FDqBwVl:
            return process_simd_backend_allows(CpuSimdBackend::Avx512) &&
                   cpu.avx512f && cpu.avx512dq && cpu.avx512bw &&
                   cpu.avx512vl;
        case Needs::Neon:
            return process_simd_backend_allows(CpuSimdBackend::Neon) &&
                   cpu.neon;
    }
    return false;
}

struct RouteRow {
    const char* family;
    const char* used_by;
    KernelPrecision precision;
    const char* route;
    const char* axis;
    CpuSimdBackend isa;
    const char* object;
    std::size_t lane_width;
    bool built;
    Needs needs;
};

using P = KernelPrecision;
using B = CpuSimdBackend;

constexpr RouteRow kRouteRows[] = {
    // Direct BP executor: the cross-shot tiles (a lane is a shot). The int8
    // tile is also the ensemble int8 member store's cross-shot route; on the
    // vertical schedule it keys its row cache on int8 edge indices up to 128
    // edges per row and on int16 ones past that.
    {"bp", "bp", P::F32, "cross_shot", "any", B::Avx2, "simd_executor_avx2", 8, LDPC_ROUTE_ROW_BUILT(kBuiltBpAvx2), Needs::Avx2FmaBmi2},
    {"bp", "bp", P::F64, "cross_shot", "any", B::Avx2, "simd_executor_avx2", 4, LDPC_ROUTE_ROW_BUILT(kBuiltBpAvx2), Needs::Avx2FmaBmi2},
    {"bp", "bp", P::I16, "cross_shot", "any", B::Avx2, "simd_executor_avx2", 16, LDPC_ROUTE_ROW_BUILT(kBuiltBpAvx2), Needs::Avx2FmaBmi2},
    {"bp", "bp,ensemble", P::I8, "cross_shot", "any", B::Avx2, "simd_executor_avx2", 32, LDPC_ROUTE_ROW_BUILT(kBuiltBpAvx2), Needs::Avx2FmaBmi2},
    {"bp", "bp", P::F32, "cross_shot", "any", B::Avx512, "simd_executor_avx512", 16, LDPC_ROUTE_ROW_BUILT(kBuiltBpAvx512), Needs::Avx512FDqBwVl},
    {"bp", "bp", P::F64, "cross_shot", "any", B::Avx512, "simd_executor_avx512", 8, LDPC_ROUTE_ROW_BUILT(kBuiltBpAvx512), Needs::Avx512FDqBwVl},
    {"bp", "bp", P::I16, "cross_shot", "any", B::Avx512, "simd_executor_avx512", 32, LDPC_ROUTE_ROW_BUILT(kBuiltBpAvx512), Needs::Avx512FDqBwVl},
    {"bp", "bp,ensemble", P::I8, "cross_shot", "any", B::Avx512, "simd_executor_avx512", 64, LDPC_ROUTE_ROW_BUILT(kBuiltBpAvx512), Needs::Avx512FDqBwVl},
    {"bp", "bp", P::F32, "cross_shot", "any", B::Neon, "simd_executor_neon", 4, LDPC_ROUTE_ROW_BUILT(kBuiltBpNeon), Needs::Neon},
    {"bp", "bp", P::F64, "cross_shot", "any", B::Neon, "simd_executor_neon", 2, LDPC_ROUTE_ROW_BUILT(kBuiltBpNeon), Needs::Neon},
    {"bp", "bp", P::I16, "cross_shot", "any", B::Neon, "simd_executor_neon", 8, LDPC_ROUTE_ROW_BUILT(kBuiltBpNeon), Needs::Neon},
    {"bp", "bp,ensemble", P::I8, "cross_shot", "any", B::Neon, "simd_executor_neon", 16, LDPC_ROUTE_ROW_BUILT(kBuiltBpNeon), Needs::Neon},
    // The round of an int8 member of an ensemble (a lane is an edge of one row),
    // carried by the executor objects.
    {"bp", "ensemble", P::I8, "intra_frame", "horizontal", B::Avx2, "simd_executor_avx2", 8, LDPC_ROUTE_ROW_BUILT(kBuiltBpAvx2), Needs::Avx2FmaBmi2},
    {"bp", "ensemble", P::I8, "intra_frame", "horizontal", B::Avx512, "simd_executor_avx512", 16, LDPC_ROUTE_ROW_BUILT(kBuiltBpAvx512), Needs::Avx512FDqBwVl},
    {"bp", "ensemble", P::I8, "intra_frame", "horizontal", B::Neon, "simd_executor_neon", 16, LDPC_ROUTE_ROW_BUILT(kBuiltBpNeon), Needs::Neon},
    // The rows of BP for one shot (a lane is an edge of one row): the horizontal
    // round, which is also every float ensemble member's kernel where the node
    // lane declines, and the flooding round of both flooding schedules. int8
    // values run in int16 lanes.
    {"bp", "bp,ensemble", P::F32, "edge", "horizontal", B::Avx2, "horizontal_edge_avx2", 8, LDPC_ROUTE_ROW_BUILT(kBuiltEdgeAvx2), Needs::Avx2},
    {"bp", "bp,ensemble", P::F64, "edge", "horizontal", B::Avx2, "horizontal_edge_avx2", 4, LDPC_ROUTE_ROW_BUILT(kBuiltEdgeAvx2), Needs::Avx2},
    {"bp", "bp", P::I16, "edge", "horizontal", B::Avx2, "horizontal_edge_avx2", 16, LDPC_ROUTE_ROW_BUILT(kBuiltEdgeAvx2), Needs::Avx2},
    {"bp", "bp", P::I8, "edge", "horizontal", B::Avx2, "horizontal_edge_avx2", 16, LDPC_ROUTE_ROW_BUILT(kBuiltEdgeAvx2), Needs::Avx2},
    {"bp", "bp", P::F32, "edge", "flooding", B::Avx2, "horizontal_edge_avx2", 8, LDPC_ROUTE_ROW_BUILT(kBuiltEdgeAvx2), Needs::Avx2},
    {"bp", "bp", P::F64, "edge", "flooding", B::Avx2, "horizontal_edge_avx2", 4, LDPC_ROUTE_ROW_BUILT(kBuiltEdgeAvx2), Needs::Avx2},
    {"bp", "bp", P::I16, "edge", "flooding", B::Avx2, "horizontal_edge_avx2", 16, LDPC_ROUTE_ROW_BUILT(kBuiltEdgeAvx2), Needs::Avx2},
    {"bp", "bp", P::I8, "edge", "flooding", B::Avx2, "horizontal_edge_avx2", 16, LDPC_ROUTE_ROW_BUILT(kBuiltEdgeAvx2), Needs::Avx2},
    {"bp", "bp,ensemble", P::F32, "edge", "horizontal", B::Neon, "horizontal_edge_neon", 4, LDPC_ROUTE_ROW_BUILT(kBuiltEdgeNeon), Needs::Neon},
    {"bp", "bp,ensemble", P::F64, "edge", "horizontal", B::Neon, "horizontal_edge_neon", 2, LDPC_ROUTE_ROW_BUILT(kBuiltEdgeNeon), Needs::Neon},
    {"bp", "bp", P::I16, "edge", "horizontal", B::Neon, "horizontal_edge_neon", 8, LDPC_ROUTE_ROW_BUILT(kBuiltEdgeNeon), Needs::Neon},
    {"bp", "bp", P::I8, "edge", "horizontal", B::Neon, "horizontal_edge_neon", 8, LDPC_ROUTE_ROW_BUILT(kBuiltEdgeNeon), Needs::Neon},
    {"bp", "bp", P::F32, "edge", "flooding", B::Neon, "horizontal_edge_neon", 4, LDPC_ROUTE_ROW_BUILT(kBuiltEdgeNeon), Needs::Neon},
    {"bp", "bp", P::F64, "edge", "flooding", B::Neon, "horizontal_edge_neon", 2, LDPC_ROUTE_ROW_BUILT(kBuiltEdgeNeon), Needs::Neon},
    {"bp", "bp", P::I16, "edge", "flooding", B::Neon, "horizontal_edge_neon", 8, LDPC_ROUTE_ROW_BUILT(kBuiltEdgeNeon), Needs::Neon},
    {"bp", "bp", P::I8, "edge", "flooding", B::Neon, "horizontal_edge_neon", 8, LDPC_ROUTE_ROW_BUILT(kBuiltEdgeNeon), Needs::Neon},
    // Batch-one vertical waves (a lane is a bit column of one commuting
    // wave) of the ensemble's int16 message store. Every other vertical
    // decode runs the scalar round at batch one.
    {"bp", "ensemble", P::I16, "vertical_wave", "vertical", B::Avx512, "vertical_wave_i16_avx512", 16, LDPC_ROUTE_ROW_BUILT(kBuiltWaveI16Avx512), Needs::Avx512FDqBwVl},
    {"bp", "ensemble", P::I16, "vertical_wave", "vertical", B::Avx2, "vertical_wave_i16_avx2", 16, LDPC_ROUTE_ROW_BUILT(kBuiltWaveI16Avx2), Needs::Avx2},
    {"bp", "ensemble", P::I16, "vertical_wave", "vertical", B::Neon, "vertical_wave_i16_neon", 8, LDPC_ROUTE_ROW_BUILT(kBuiltWaveI16Neon), Needs::Neon},
    // Ensemble cross-shot tiles, horizontal members.
    {"ensemble", "ensemble", P::F32, "cross_shot", "horizontal", B::Avx2, "serial_ensemble_avx2", 8, LDPC_ROUTE_ROW_BUILT(kBuiltEnsAvx2), Needs::Avx2},
    {"ensemble", "ensemble", P::F64, "cross_shot", "horizontal", B::Avx2, "serial_ensemble_avx2_f64", 4, LDPC_ROUTE_ROW_BUILT(kBuiltEnsAvx2), Needs::Avx2},
    {"ensemble", "ensemble", P::I16, "cross_shot", "horizontal", B::Avx2, "serial_ensemble_avx2_i16", 16, LDPC_ROUTE_ROW_BUILT(kBuiltEnsAvx2), Needs::Avx2},
    {"ensemble", "ensemble", P::F32, "cross_shot", "horizontal", B::Avx512, "serial_ensemble_avx512", 16, LDPC_ROUTE_ROW_BUILT(kBuiltEnsAvx512), Needs::Avx512FDq},
    {"ensemble", "ensemble", P::F64, "cross_shot", "horizontal", B::Avx512, "serial_ensemble_avx512_f64", 8, LDPC_ROUTE_ROW_BUILT(kBuiltEnsAvx512), Needs::Avx512FDq},
    {"ensemble", "ensemble", P::I16, "cross_shot", "horizontal", B::Avx512, "serial_ensemble_avx512_i16", 32, LDPC_ROUTE_ROW_BUILT(kBuiltEnsI16Avx512), Needs::Avx512FDqBw},
    {"ensemble", "ensemble", P::F32, "cross_shot", "horizontal", B::Neon, "serial_ensemble_neon", 4, LDPC_ROUTE_ROW_BUILT(kBuiltEnsNeon), Needs::Neon},
    {"ensemble", "ensemble", P::F64, "cross_shot", "horizontal", B::Neon, "serial_ensemble_neon", 2, LDPC_ROUTE_ROW_BUILT(kBuiltEnsNeon), Needs::Neon},
    {"ensemble", "ensemble", P::I16, "cross_shot", "horizontal", B::Neon, "serial_ensemble_neon_i16", 8, LDPC_ROUTE_ROW_BUILT(kBuiltEnsI16Neon), Needs::Neon},
    // Ensemble cross-shot tiles, vertical members.
    {"ensemble", "ensemble", P::F32, "cross_shot", "vertical", B::Avx2, "serial_ensemble_vertical_avx2", 8, LDPC_ROUTE_ROW_BUILT(kBuiltEnsVertAvx2), Needs::Avx2},
    {"ensemble", "ensemble", P::F64, "cross_shot", "vertical", B::Avx2, "serial_ensemble_vertical_avx2", 4, LDPC_ROUTE_ROW_BUILT(kBuiltEnsVertAvx2), Needs::Avx2},
    {"ensemble", "ensemble", P::I16, "cross_shot", "vertical", B::Avx2, "serial_ensemble_vertical_crossshot_i16", 16, LDPC_ROUTE_ROW_BUILT(kBuiltEnsVertI16Avx2), Needs::Avx2},
    {"ensemble", "ensemble", P::F32, "cross_shot", "vertical", B::Avx512, "serial_ensemble_vertical_avx512", 16, LDPC_ROUTE_ROW_BUILT(kBuiltEnsVertAvx512), Needs::Avx512FDq},
    {"ensemble", "ensemble", P::F64, "cross_shot", "vertical", B::Avx512, "serial_ensemble_vertical_avx512", 8, LDPC_ROUTE_ROW_BUILT(kBuiltEnsVertAvx512), Needs::Avx512FDq},
    {"ensemble", "ensemble", P::I16, "cross_shot", "vertical", B::Avx512, "serial_ensemble_vertical_crossshot_avx512_i16", 32, LDPC_ROUTE_ROW_BUILT(kBuiltEnsVertI16Avx512), Needs::Avx512FDqBw},
    {"ensemble", "ensemble", P::F32, "cross_shot", "vertical", B::Neon, "serial_ensemble_vertical_neon", 4, LDPC_ROUTE_ROW_BUILT(kBuiltEnsVertNeon), Needs::Neon},
    {"ensemble", "ensemble", P::F64, "cross_shot", "vertical", B::Neon, "serial_ensemble_vertical_neon", 2, LDPC_ROUTE_ROW_BUILT(kBuiltEnsVertNeon), Needs::Neon},
    {"ensemble", "ensemble", P::I16, "cross_shot", "vertical", B::Neon, "serial_ensemble_vertical_crossshot_neon_i16", 8, LDPC_ROUTE_ROW_BUILT(kBuiltEnsVertI16Neon), Needs::Neon},
    // Batch-one node lanes (a lane is a check row of one commuting wave).
    // The AVX2 f32 object runs the sixteen-lane layout as two ymm halves; it
    // is selected where the zmm object may not run, under its own measured
    // row-length ceiling (the node-lane tags of select_simd_kernel).
    {"ensemble", "ensemble,bp", P::F32, "node_lane", "horizontal", B::Avx512, "serial_ensemble_nodelane_avx512", 16, LDPC_ROUTE_ROW_BUILT(kBuiltNodeAvx512), Needs::Avx512FDq},
    {"ensemble", "ensemble,bp", P::F32, "node_lane", "horizontal", B::Avx2, "serial_ensemble_nodelane_avx2", 16, LDPC_ROUTE_ROW_BUILT(kBuiltNodeAvx2), Needs::Avx2},
    {"ensemble", "ensemble", P::F64, "node_lane", "horizontal", B::Avx512, "serial_ensemble_nodelane_avx512_f64", 8, LDPC_ROUTE_ROW_BUILT(kBuiltNodeAvx512), Needs::Avx512FDq},
    {"ensemble", "ensemble,bp", P::F32, "node_lane", "horizontal", B::Neon, "serial_ensemble_nodelane_neon", 4, LDPC_ROUTE_ROW_BUILT(kBuiltNodeNeon), Needs::Neon},
    {"ensemble", "ensemble", P::F64, "node_lane", "horizontal", B::Neon, "serial_ensemble_nodelane_neon", 2, LDPC_ROUTE_ROW_BUILT(kBuiltNodeNeon), Needs::Neon},
    {"ensemble", "ensemble", P::I16, "node_lane", "horizontal", B::Avx512, "serial_ensemble_nodelane_i16_avx512", 16, LDPC_ROUTE_ROW_BUILT(kBuiltNodeI16Avx512), Needs::Avx512FDqBwVl},
    {"ensemble", "ensemble", P::I16, "node_lane", "horizontal", B::Avx2, "serial_ensemble_nodelane_i16_avx2", 16, LDPC_ROUTE_ROW_BUILT(kBuiltNodeI16Avx2), Needs::Avx2},
    // The int16 member team's edge-as-lane row objects (a lane is an edge of
    // one row, every word lane of the register), built beside the int16 node
    // lanes, reached where the node lane declines. The AVX2 object is the one
    // an unnamed x86 cap runs (the faster one on Zen 5); the AVX-512 object
    // runs under a named `avx512` backend.
    {"ensemble", "ensemble", P::I16, "edge", "horizontal", B::Avx2, "serial_ensemble_edge_i16_avx2", 16, LDPC_ROUTE_ROW_BUILT(kBuiltNodeI16Avx2), Needs::Avx2},
    {"ensemble", "ensemble", P::I16, "edge", "horizontal", B::Avx512, "serial_ensemble_edge_i16_avx512", 32, LDPC_ROUTE_ROW_BUILT(kBuiltNodeI16Avx512), Needs::Avx512FDqBwVl},
    // The NEON edge-row object (node_lane_rounds), entered
    // under every cap that admits NEON.
    {"ensemble", "ensemble", P::I16, "edge", "horizontal", B::Neon, "serial_ensemble_edge_i16_neon", 8, LDPC_ROUTE_ROW_BUILT(kBuiltNodeI16Neon), Needs::Neon},
    {"ensemble", "ensemble", P::I16, "node_lane", "horizontal", B::Neon, "serial_ensemble_nodelane_i16_neon", 8, LDPC_ROUTE_ROW_BUILT(kBuiltNodeI16Neon), Needs::Neon},
    {"ensemble", "ensemble", P::I8, "node_lane", "horizontal", B::Avx512, "serial_ensemble_nodelane_i8_avx512", 16, LDPC_ROUTE_ROW_BUILT(kBuiltNodeI8Avx512), Needs::Avx512FDqBwVl},
    {"ensemble", "ensemble", P::I8, "node_lane", "horizontal", B::Avx2, "serial_ensemble_nodelane_i8_avx2", 16, LDPC_ROUTE_ROW_BUILT(kBuiltNodeI8Avx2), Needs::Avx2},
    {"ensemble", "ensemble", P::I8, "node_lane", "horizontal", B::Neon, "serial_ensemble_nodelane_i8_neon", 4, LDPC_ROUTE_ROW_BUILT(kBuiltNodeI8Neon), Needs::Neon},
    // Sector lanes (a lane is a shot) and the width-1 single-shot tables.
    {"sector", "sector", P::F32, "sector_lanes", "any", B::Avx2, "sector_simd_avx2", 8, LDPC_ROUTE_ROW_BUILT(kBuiltSectorAvx2), Needs::Avx2FmaBmi2},
    {"sector", "sector", P::F64, "sector_lanes", "any", B::Avx2, "sector_simd_avx2", 4, LDPC_ROUTE_ROW_BUILT(kBuiltSectorAvx2), Needs::Avx2FmaBmi2},
    {"sector", "sector", P::I16, "sector_lanes", "any", B::Avx2, "sector_simd_avx2", 8, LDPC_ROUTE_ROW_BUILT(kBuiltSectorAvx2), Needs::Avx2FmaBmi2},
    {"sector", "sector", P::I8, "sector_lanes", "any", B::Avx2, "sector_simd_avx2", 8, LDPC_ROUTE_ROW_BUILT(kBuiltSectorAvx2), Needs::Avx2FmaBmi2},
    {"sector", "sector", P::F32, "sector_single_shot", "any", B::Avx2, "sector_simd_avx2", 1, LDPC_ROUTE_ROW_BUILT(kBuiltSectorAvx2), Needs::Avx2FmaBmi2},
    {"sector", "sector", P::I16, "sector_single_shot", "any", B::Avx2, "sector_simd_avx2", 1, LDPC_ROUTE_ROW_BUILT(kBuiltSectorAvx2), Needs::Avx2FmaBmi2},
    {"sector", "sector", P::I8, "sector_single_shot", "any", B::Avx2, "sector_simd_avx2", 1, LDPC_ROUTE_ROW_BUILT(kBuiltSectorAvx2), Needs::Avx2FmaBmi2},
    {"sector", "sector", P::F32, "sector_lanes", "any", B::Avx512, "sector_simd_avx512", 16, LDPC_ROUTE_ROW_BUILT(kBuiltSectorAvx512), Needs::Avx512FDqBwVl},
    {"sector", "sector", P::I16, "sector_lanes", "any", B::Avx512, "sector_simd_avx512", 16, LDPC_ROUTE_ROW_BUILT(kBuiltSectorAvx512), Needs::Avx512FDqBwVl},
    {"sector", "sector", P::I8, "sector_lanes", "any", B::Avx512, "sector_simd_avx512", 16, LDPC_ROUTE_ROW_BUILT(kBuiltSectorAvx512), Needs::Avx512FDqBwVl},
    {"sector", "sector", P::F32, "sector_single_shot", "any", B::Avx512, "sector_simd_avx512", 1, LDPC_ROUTE_ROW_BUILT(kBuiltSectorAvx512), Needs::Avx512FDqBwVl},
    {"sector", "sector", P::I16, "sector_single_shot", "any", B::Avx512, "sector_simd_avx512", 1, LDPC_ROUTE_ROW_BUILT(kBuiltSectorAvx512), Needs::Avx512FDqBwVl},
    {"sector", "sector", P::I8, "sector_single_shot", "any", B::Avx512, "sector_simd_avx512", 1, LDPC_ROUTE_ROW_BUILT(kBuiltSectorAvx512), Needs::Avx512FDqBwVl},
    {"sector", "sector", P::F32, "sector_lanes", "any", B::Neon, "sector_simd_neon", 4, LDPC_ROUTE_ROW_BUILT(kBuiltSectorNeon), Needs::Neon},
    // The single-shot tables with NEON, selected on AArch64;
    // sector_lane_kernels holds them to the scalar tables.
    {"sector", "sector", P::F32, "sector_single_shot", "any", B::Neon, "sector_simd_neon", 1, LDPC_ROUTE_ROW_BUILT(kBuiltSectorNeon), Needs::Neon},
    {"sector", "sector", P::I16, "sector_single_shot", "any", B::Neon, "sector_simd_neon", 1, LDPC_ROUTE_ROW_BUILT(kBuiltSectorNeon), Needs::Neon},
    {"sector", "sector", P::I8, "sector_single_shot", "any", B::Neon, "sector_simd_neon", 1, LDPC_ROUTE_ROW_BUILT(kBuiltSectorNeon), Needs::Neon},
    // The float64 and integer lanes with NEON, selected on AArch64;
    // sector_lane_kernels holds them to the scalar tables.
    {"sector", "sector", P::F64, "sector_lanes", "any", B::Neon, "sector_simd_neon", 2, LDPC_ROUTE_ROW_BUILT(kBuiltSectorNeon), Needs::Neon},
    {"sector", "sector", P::I16, "sector_lanes", "any", B::Neon, "sector_simd_neon", 4, LDPC_ROUTE_ROW_BUILT(kBuiltSectorNeon), Needs::Neon},
    {"sector", "sector", P::I8, "sector_lanes", "any", B::Neon, "sector_simd_neon", 4, LDPC_ROUTE_ROW_BUILT(kBuiltSectorNeon), Needs::Neon},
};

#undef LDPC_ROUTE_ROW_BUILT

}  // namespace

std::size_t route_capability_count() noexcept {
    return sizeof(kRouteRows) / sizeof(kRouteRows[0]);
}

RouteCapability route_capability(std::size_t index) noexcept {
    RouteCapability out;
    if (index >= route_capability_count()) {
        return out;
    }
    const RouteRow& row = kRouteRows[index];
    out.family = row.family;
    out.used_by = row.used_by;
    out.precision = row.precision;
    out.route = row.route;
    out.axis = row.axis;
    out.isa = row.isa;
    out.object = row.object;
    out.lane_width = row.lane_width;
    out.compiled = row.built;
    out.runtime_available = row.built && needs_met(row.needs);
    return out;
}

const char* kernel_precision_name(KernelPrecision precision) noexcept {
    switch (precision) {
        case KernelPrecision::F32:
            return "f32";
        case KernelPrecision::F64:
            return "f64";
        case KernelPrecision::I16:
            return "i16";
        case KernelPrecision::I8:
            return "i8";
    }
    return "f32";
}

}  // namespace ldpc::runtime
