// simd_kernel_policy.cpp
//
// The route-aware kernel policy, held to its own table.
//
// select_simd_kernel() is a pure function of a request and an availability
// set, which is the whole reason it can be gated here: no CPUID, no
// environment, no allocation. Every row of the table gets a case, both
// directions of every clause that has a boundary, and so do two properties:
// that `auto` never selects an unavailable or capability-capped kernel, and
// that a named backend narrows availability and the table still answers.
//
// The capability half (LDPC_SIMD_BACKEND parsing, the CPUID snapshot, and
// what a malformed value does) is a process question and is gated where a
// process can be started with one: tests/bp/test_direct_backend_registry.py.
//
// The per-shot crossover table (runtime/call_shape.hpp) is held here too:
// every row pinned to its measured value and evidence tag, so a value moved
// without its measurement fails (the drift test), plus the lookup's rules.

#include "support/check.hpp"

#include "ldpc/runtime/backend_registry.hpp"
#include "ldpc/runtime/call_shape.hpp"
#include "ldpc/decoders/bp/cpu/simd/bp_simd_engine.hpp"

#include <cstdio>
#include <string>

using ldpc_test::expect, ldpc_test::finish, ldpc_test::failures;

namespace {

using ldpc::runtime::CpuSimdBackend;
using ldpc::runtime::KernelObjective;
using ldpc::runtime::KernelPrecision;
using ldpc::runtime::KernelRequest;
using ldpc::runtime::KernelSchedule;
using ldpc::runtime::select_simd_kernel;
using ldpc::runtime::SimdKernel;
using ldpc::runtime::SimdKernelAvailability;


void expect_kernel(const KernelRequest& request,
                   const SimdKernelAvailability& available,
                   SimdKernel wanted,
                   const std::string& what) {
    const auto plan = select_simd_kernel(request, available);
    if (plan.kernel != wanted) {
        ++failures;
        std::printf("FAIL: %s: wanted %s, got %s (tag %s)\n", what.c_str(),
                    ldpc::runtime::simd_kernel_name(wanted),
                    ldpc::runtime::simd_kernel_name(plan.kernel),
                    plan.evidence);
    }
}

void expect_tag(const KernelRequest& request,
                const SimdKernelAvailability& available,
                const std::string& wanted,
                const std::string& what) {
    const auto plan = select_simd_kernel(request, available);
    if (std::string(plan.evidence) != wanted) {
        ++failures;
        std::printf("FAIL: %s: wanted tag %s, got %s\n", what.c_str(),
                    wanted.c_str(), plan.evidence);
    }
}

const char* family_name(ldpc::runtime::SimdKernelFamily family) {
    return family == ldpc::runtime::SimdKernelFamily::NodeLane ? "NodeLane"
           : family == ldpc::runtime::SimdKernelFamily::FloodingRow ? "FloodingRow"
                                                                    : "General";
}

void expect_family(const KernelRequest& request,
                   const SimdKernelAvailability& available,
                   ldpc::runtime::SimdKernelFamily wanted,
                   const std::string& what) {
    const auto plan = select_simd_kernel(request, available);
    if (plan.family != wanted) {
        ++failures;
        std::printf("FAIL: %s: wanted family %s, got %s (kernel %s, tag %s)\n",
                    what.c_str(), family_name(wanted), family_name(plan.family),
                    ldpc::runtime::simd_kernel_name(plan.kernel),
                    plan.evidence);
    }
}

// Everything this library ships, all four shapes present, on a CPU with
// AVX-512. Rows are read against this so a row's own clause decides.
constexpr SimdKernelAvailability kAll{true, true, true, false, true};
// The shipped direct-BP and ensemble shape: a 512-bit AVX-512 object and a
// 256-bit AVX2 one, and no 256-bit AVX-512 object at all.
constexpr SimdKernelAvailability kWideAndNarrow{true, false, true, false, true};
// A CPU without AVX-512.
constexpr SimdKernelAvailability kAvx2Only{true, false, false};
constexpr SimdKernelAvailability kAvx512Only{false, false, true, false, true};
constexpr SimdKernelAvailability kNone{false, false, false};
// An AArch64 build: the 128-bit NEON object and nothing else.
constexpr SimdKernelAvailability kNeonOnly{false, false, false, true};

KernelRequest batch(std::size_t shots, KernelSchedule schedule) {
    KernelRequest request;
    request.schedule = schedule;
    request.shots = shots;
    request.max_check_degree = 6;
    return request;
}

// ---------------------------------------------------------------------------
// The table, row by row
// ---------------------------------------------------------------------------

void table_rows() {
    // A named backend narrows and the rows still answer: the batch-one
    // horizontal request keeps row 3's 256-bit answer under `avx512`, the
    // batch-one flooding request row 3b's flooding row object under `avx2`.
    KernelRequest forced = batch(1, KernelSchedule::Horizontal);
    forced.forced = true;
    forced.forced_backend = CpuSimdBackend::Avx512;
    expect_kernel(forced, kAll, SimdKernel::Avx2_256,
                  "a named avx512 keeps row 3's answer at batch one");
    expect_tag(forced, kAll, "horizontal-batch-one-within-shot",
               "a named backend's answer names the row that gave it");
    KernelRequest named_flood = batch(1, KernelSchedule::Flooding);
    named_flood.forced = true;
    named_flood.forced_backend = CpuSimdBackend::Avx2;
    expect_kernel(named_flood, kAll, SimdKernel::Avx2_256,
                  "a named avx2 keeps row 3b's flooding row object at batch one");
    forced.forced_backend = CpuSimdBackend::Avx2;
    expect_kernel(forced, kAll, SimdKernel::Avx2_256,
                  "a named avx2 stops at the AVX2 object");
    forced.forced_backend = CpuSimdBackend::Scalar;
    expect_kernel(forced, kAll, SimdKernel::Scalar,
                  "a named scalar forbids every vector object");

    // A named backend does not escape the capability check: an ISA this build
    // or CPU cannot enter stays unavailable, and the answer narrows.
    forced.forced_backend = CpuSimdBackend::Avx512;
    expect_kernel(forced, kAvx2Only, SimdKernel::Avx2_256,
                  "a named avx512 on an AVX2-only build narrows to AVX2");
    expect_kernel(forced, kNone, SimdKernel::Scalar,
                  "a named avx512 with no vector object is scalar");
    forced.forced_backend = CpuSimdBackend::Avx2;
    expect_kernel(forced, kAvx512Only, SimdKernel::Scalar,
                  "a named avx2 does not reach an AVX-512-only build's object");

    // No vector object at all, unforced: one answer, one tag.
    expect_kernel(batch(4096, KernelSchedule::Horizontal), kNone,
                  SimdKernel::Scalar, "no vector object leaves only scalar");
    expect_tag(batch(4096, KernelSchedule::Horizontal), kNone,
               "no-vector-kernel-available",
               "an empty availability names the capability, not a row");

    // Row 1. One shot, one path, no colouring, vertical axis.
    KernelRequest vertical_one = batch(1, KernelSchedule::Vertical);
    expect_kernel(vertical_one, kAll, SimdKernel::Scalar,
                  "vertical batch-one single path keeps the scalar authority");
    expect_tag(vertical_one, kAll,
               "vertical-batch-one-single-path-scalar",
               "the vertical batch-one row names its rule");
    // Both clauses of the row have a live boundary: a cohort or a colouring
    // takes the request out of it.
    KernelRequest vertical_cohort = vertical_one;
    vertical_cohort.members = 4;
    expect_kernel(vertical_cohort, kAll, SimdKernel::Avx2_256,
                  "a vertical batch-one cohort is not the single-path row");
    KernelRequest vertical_layered = vertical_one;
    vertical_layered.layered = true;
    vertical_layered.layer_count = 8;
    vertical_layered.median_layer_size = 4;
    expect_kernel(vertical_layered, kAll, SimdKernel::Avx2_256,
                  "a layered vertical batch-one call is not the row either");
    // Two shots is not one shot.
    expect_kernel(batch(2, KernelSchedule::Vertical), kAll,
                  SimdKernel::Avx512_512,
                  "the vertical row is batch-one, not small-batch");

    // Row 2. Batch-one layered latency: the node lane.
    KernelRequest node_lane = batch(1, KernelSchedule::Horizontal);
    node_lane.objective = KernelObjective::Latency;
    node_lane.layered = true;
    node_lane.layer_count = 12;
    node_lane.median_layer_size = 32;  // exactly 2 x 16 lanes: adopts
    expect_kernel(node_lane, kAll, SimdKernel::Avx512_512,
                  "the f32 node lane is sixteen 32-bit lanes: 512 bits");
    expect_tag(node_lane, kAll, "layered-latency-node-lane",
               "the node-lane row names its rule");
    node_lane.precision = KernelPrecision::I16;
    expect_kernel(node_lane, kAll, SimdKernel::Avx512Vl_256,
                  "the int16 node lane is sixteen 16-bit lanes: 256 bits, "
                  "which is the shape only AVX-512VL encodes");
    // The mean-wave clause is an exact integer boundary in both directions.
    node_lane.precision = KernelPrecision::F32;
    node_lane.median_layer_size = 31;
    expect_kernel(node_lane, kAll, SimdKernel::Avx2_256,
                  "one node short of two full tiles declines the node lane");
    // A colouring with no layers is not a layered request.
    node_lane.median_layer_size = 64;
    node_lane.layer_count = 0;
    expect_kernel(node_lane, kAll, SimdKernel::Avx2_256,
                  "zero layers is not a layer geometry");

    // The row is narrower than "layered", and both narrowing clauses are
    // checked in the direction that matters: a request the row must not
    // answer. The node-lane object exists only for the latency objective on
    // the horizontal axis, so a layered throughput call and a layered
    // vertical one fall through to the rows below.
    KernelRequest layered_throughput = node_lane;
    layered_throughput.layer_count = 12;
    layered_throughput.precision = KernelPrecision::F32;
    layered_throughput.median_layer_size = 64;
    layered_throughput.objective = KernelObjective::Throughput;
    expect_kernel(layered_throughput, kAll, SimdKernel::Avx2_256,
                  "a layered throughput call is not the node-lane row");
    expect_tag(layered_throughput, kAll,
               "horizontal-batch-one-within-shot",
               "it falls through to the intra-frame row, which is the route "
               "a batch-one horizontal f32 call really has");
    KernelRequest layered_vertical = node_lane;
    layered_vertical.layer_count = 12;
    layered_vertical.precision = KernelPrecision::F32;
    layered_vertical.median_layer_size = 64;
    layered_vertical.schedule = KernelSchedule::Vertical;
    expect_kernel(layered_vertical, kAll, SimdKernel::Avx2_256,
                  "a layered vertical call is not the node-lane row either");
    KernelRequest layered_flooding = node_lane;
    layered_flooding.layer_count = 12;
    layered_flooding.precision = KernelPrecision::F32;
    layered_flooding.median_layer_size = 64;
    layered_flooding.schedule = KernelSchedule::Flooding;
    expect_tag(layered_flooding, kAll, "batch-one-narrow-seeded",
               "and a layered flooding call reaches the seeded batch-one row: "
               "the measured scalar row is the free-permutation one");

    // The row reads the median. A cohort with one enormous wave
    // and many tiny ones has a comfortable arithmetic mean and a hopeless
    // median; the clause is about the wave a tile actually has to fill, so the
    // distribution is what it must read. This pins the difference: a request
    // whose median is below the threshold declines even though a mean over the
    // same totals would sail past it.
    KernelRequest skewed = node_lane;
    skewed.layer_count = 12;
    skewed.precision = KernelPrecision::F32;
    skewed.median_layer_size = 3;   // eleven tiny waves and one enormous one
    expect_kernel(skewed, kAll, SimdKernel::Avx2_256,
                  "a skewed cohort declines on its median, whatever its mean "
                  "would have said");
    skewed.median_layer_size = 32;
    expect_kernel(skewed, kAll, SimdKernel::Avx512_512,
                  "and adopts when the median clears the threshold");

    // The mean-wave clause is waived at int16, exactly as the measured rule
    // waives it: the alternative kernel there is the integer member kernel,
    // so the same geometry is worth adopting further out.
    KernelRequest narrow_wave_i16 = node_lane;
    narrow_wave_i16.layer_count = 12;
    narrow_wave_i16.precision = KernelPrecision::I16;
    narrow_wave_i16.median_layer_size = 4;
    expect_kernel(narrow_wave_i16, kAll, SimdKernel::Avx512Vl_256,
                  "the int16 node lane keeps a wave the f32 clause refuses");
    KernelRequest narrow_wave_f32 = node_lane;
    narrow_wave_f32.layer_count = 12;
    narrow_wave_f32.precision = KernelPrecision::F32;
    narrow_wave_f32.median_layer_size = 4;
    expect_kernel(narrow_wave_f32, kAll, SimdKernel::Avx2_256,
                  "and the f32 one does not: the clause is waived at int16 "
                  "alone");

    // Row 2b, int8. Batch-one int8 horizontal: the zmm intra-frame
    // kernel uncapped, and under a 256-bit cap the width-8 AVX2 sibling
    // (a different object with its own tag, not a narrowed zmm).
    KernelRequest i8_intra = batch(1, KernelSchedule::Horizontal);
    i8_intra.precision = KernelPrecision::I8;
    expect_kernel(i8_intra, kAll, SimdKernel::Avx512_512,
                  "the int8 intra-frame kernel is the 512-bit one: its dword "
                  "gather feeds sixteen int8 edges, so width pays here");
    expect_tag(i8_intra, kAll, "horizontal-i8-batch-one-intra-frame",
               "the int8 intra-frame row cites its own evidence tag");
    expect_kernel(i8_intra, kAvx2Only, SimdKernel::Avx2_256,
                  "capped to 256-bit registers the int8 lane falls to its "
                  "AVX2 sibling rather than to the scalar reference");
    expect_tag(i8_intra, kAvx2Only,
               "horizontal-i8-batch-one-intra-frame-avx2",
               "and the rung carries its own tag so the witness names "
               "which object answered");
    expect_kernel(i8_intra, kNone, SimdKernel::Scalar,
                  "with no vector object at all the answer is scalar");

    // Row 3. One horizontal shot at every other precision: the edge rows,
    // the 256-bit kernel wherever AVX2 is available, also beside the 512-bit one,
    // and the NEON one on AArch64.
    for (const KernelPrecision precision :
         {KernelPrecision::F32, KernelPrecision::F64, KernelPrecision::I16}) {
        KernelRequest edge_rows = batch(1, KernelSchedule::Horizontal);
        edge_rows.precision = precision;
        for (const auto& available : {kAll, kWideAndNarrow, kAvx2Only}) {
            expect_kernel(edge_rows, available, SimdKernel::Avx2_256,
                          "the edge rows are the 256-bit object");
        }
        expect_kernel(edge_rows, kNeonOnly, SimdKernel::Neon_128,
                      "an AArch64 process runs the NEON object");
        expect_tag(edge_rows, kAll, "horizontal-batch-one-within-shot",
                   "the row of the edge rows cites its own tag");
        edge_rows.forced = true;
        edge_rows.forced_backend = CpuSimdBackend::Scalar;
        expect_kernel(edge_rows, kNeonOnly, SimdKernel::Scalar,
                      "a scalar cap keeps the scalar oracle");
        edge_rows.forced_backend = CpuSimdBackend::Neon;
        expect_kernel(edge_rows, kNeonOnly, SimdKernel::Neon_128,
                      "a named neon runs the same object");
    }

    // Row 3b. A one-shot flooding call (either spelling) names the
    // flooding row object: the 256-bit kernel wherever AVX2 is available (an
    // AVX-512 process runs the AVX2 object), the NEON object on AArch64, and
    // row 4's answer without either.
    for (const KernelSchedule schedule :
         {KernelSchedule::SingleScan, KernelSchedule::Flooding}) {
        for (const KernelPrecision precision :
             {KernelPrecision::F32, KernelPrecision::F64, KernelPrecision::I16,
              KernelPrecision::I8}) {
            KernelRequest one_flooding = batch(1, schedule);
            one_flooding.precision = precision;
            expect_tag(one_flooding, kAll, "flooding-batch-one-within-shot",
                       "a one-shot flooding call names the flooding row "
                       "object");
            expect_kernel(one_flooding, kAll, SimdKernel::Avx2_256,
                          "the flooding row object is the 256-bit one");
            expect_kernel(one_flooding, kWideAndNarrow, SimdKernel::Avx2_256,
                          "beside the 512-bit object it is still the AVX2 one");
            expect_kernel(one_flooding, kAvx512Only, SimdKernel::Scalar,
                          "without an AVX2 object row 4 answers scalar");
            expect_tag(one_flooding, kNeonOnly, "flooding-batch-one-within-shot-neon",
                       "an AArch64 process runs the NEON flooding row object");
            expect_kernel(one_flooding, kNeonOnly, SimdKernel::Neon_128,
                          "at 128 bits");
            // The integer engine enters the object by this field alone, and a
            // shot that misses it has the same rows from the scalar body.
            for (const auto& available : {kAll, kWideAndNarrow, kNeonOnly}) {
                expect_family(one_flooding, available,
                              ldpc::runtime::SimdKernelFamily::FloodingRow,
                              "a one-shot flooding call enters the flooding row object");
            }
            KernelRequest scalar_flooding = one_flooding;
            scalar_flooding.forced = true;
            scalar_flooding.forced_backend = CpuSimdBackend::Scalar;
            expect_kernel(scalar_flooding, kAll, SimdKernel::Scalar,
                          "a named scalar backend runs the scalar body");
            expect_family(scalar_flooding, kAll,
                          ldpc::runtime::SimdKernelFamily::General,
                          "and enters no flooding row object");
        }
    }
    KernelRequest named_i16_flooding = batch(1, KernelSchedule::Flooding);
    named_i16_flooding.precision = KernelPrecision::I16;
    named_i16_flooding.forced = true;
    named_i16_flooding.forced_backend = CpuSimdBackend::Avx2;
    expect_kernel(named_i16_flooding, kAll, SimdKernel::Avx2_256,
                  "a named avx2 keeps the 256-bit object for an int16 shot");
    expect_tag(named_i16_flooding, kAll, "flooding-batch-one-within-shot",
               "and it is the flooding row object");
    KernelRequest one_f64_flooding_cohort = batch(1, KernelSchedule::SingleScan);
    one_f64_flooding_cohort.precision = KernelPrecision::F64;
    one_f64_flooding_cohort.members = 4;
    expect_tag(one_f64_flooding_cohort, kAll, "batch-one-narrow-seeded",
               "a flooding member cohort keeps the seeded row");
    KernelRequest one_i16_layered = batch(1, KernelSchedule::SingleScan);
    one_i16_layered.precision = KernelPrecision::I16;
    one_i16_layered.layered = true;
    expect_tag(one_i16_layered, kAll, "batch-one-narrow-seeded",
               "a layered int16 one shot keeps the seeded row");
    KernelRequest one_f64_cohort = batch(1, KernelSchedule::Vertical);
    one_f64_cohort.precision = KernelPrecision::F64;
    one_f64_cohort.members = 4;
    expect_tag(one_f64_cohort, kAll, "batch-one-narrow-seeded",
               "a member cohort fills lanes with members and keeps the "
               "seeded row");

    // Row 5. Vertical cross-shot past the packed record's degree bound.
    KernelRequest dense = batch(4096, KernelSchedule::Vertical);
    dense.max_check_degree = 511;
    expect_kernel(dense, kAll, SimdKernel::Avx2_256,
                  "a check row past 510 keeps the narrow vertical object");
    expect_tag(dense, kAll, "vertical-cross-shot-degree-bound",
               "the vertical degree row names its rule");
    dense.max_check_degree = 510;
    expect_kernel(dense, kAll, SimdKernel::Avx512_512,
                  "510 is inside the bound: the wide object stands");

    // Row 6. A stated multi-shot call.
    expect_kernel(batch(2, KernelSchedule::Horizontal), kAll,
                  SimdKernel::Avx512_512,
                  "two shots are a cross-shot call and take the wide object");
    expect_tag(batch(10000, KernelSchedule::Horizontal), kAll,
               "cross-shot-large-batch",
               "the cross-shot row names its rule");
    expect_kernel(batch(10000, KernelSchedule::Vertical), kAll,
                  SimdKernel::Avx512_512,
                  "the vertical axis reaches the wide object too");
    expect_kernel(batch(10000, KernelSchedule::Flooding), kAll,
                  SimdKernel::Avx512_512, "so does flooding");

    // Row 7. No call shape stated: the recorded process default.
    KernelRequest unstated;
    expect_kernel(unstated, kAll, SimdKernel::Avx2_256,
                  "a caller that states no shape gets the narrow width");
    expect_tag(unstated, kAll, "cross-shot-process-default",
               "the process-default row names its rule");
    expect_kernel(unstated, kWideAndNarrow, SimdKernel::Avx2_256,
                  "the shipped shape's process default is the narrow object");
}

// ---------------------------------------------------------------------------
// Resolution: an answer is always a kernel that exists
// ---------------------------------------------------------------------------

void nearest_available_resolution() {
    // An AVX-512-only build runs AVX-512 even where a row asked for the
    // narrow object: declining to scalar there is a capability decline, and a
    // policy row is not entitled to make one.
    expect_kernel(batch(1, KernelSchedule::Horizontal), kAvx512Only,
                  SimdKernel::Avx512_512,
                  "an AVX-512-only build keeps its object at batch one");
    expect_kernel(KernelRequest{}, kAvx512Only, SimdKernel::Avx512_512,
                  "and at the process default");

    // An AVX2-only build answers a wide row with what it has.
    expect_kernel(batch(10000, KernelSchedule::Horizontal), kAvx2Only,
                  SimdKernel::Avx2_256,
                  "an AVX2-only build answers the wide row narrowly");

    // A 256-bit row prefers the other 256-bit object over the 512-bit one:
    // the width a row names is the thing it measured.
    KernelRequest node_lane = batch(1, KernelSchedule::Horizontal);
    node_lane.precision = KernelPrecision::I16;
    node_lane.layered = true;
    node_lane.layer_count = 4;
    node_lane.median_layer_size = 64;
    const SimdKernelAvailability no_vl{true, false, true};
    expect_kernel(node_lane, no_vl, SimdKernel::Avx2_256,
                  "without the 256-bit AVX-512 object the 256-bit AVX2 one "
                  "answers before the 512-bit one");
    const SimdKernelAvailability vl_only{false, true, false};
    expect_kernel(node_lane, vl_only, SimdKernel::Avx512Vl_256,
                  "and with only that object it is chosen directly");

    // An AArch64 build has one vector object, and every x86-measured row
    // resolves to it: declining to Scalar there would be a capability decline
    // dressed as a policy one.
    expect_kernel(batch(10000, KernelSchedule::Horizontal), kNeonOnly,
                  SimdKernel::Neon_128,
                  "a NEON-only build answers the wide cross-shot row with "
                  "its 128-bit object");
    expect_kernel(batch(1, KernelSchedule::Horizontal), kNeonOnly,
                  SimdKernel::Neon_128,
                  "and the batch-one horizontal row (the executor maps it to "
                  "the scalar intra-frame route itself)");
    expect_kernel(KernelRequest{}, kNeonOnly, SimdKernel::Neon_128,
                  "and the process default");
    expect_kernel(batch(4096, KernelSchedule::Vertical), kNeonOnly,
                  SimdKernel::Neon_128,
                  "and the vertical cross-shot row");
    KernelRequest neon_forced = batch(64, KernelSchedule::Horizontal);
    neon_forced.forced = true;
    neon_forced.forced_backend = CpuSimdBackend::Avx2;
    expect_kernel(neon_forced, kNeonOnly, SimdKernel::Neon_128,
                  "an `avx2` cap admits the narrower NEON object");
    neon_forced.forced_backend = CpuSimdBackend::Scalar;
    expect_kernel(neon_forced, kNeonOnly, SimdKernel::Scalar,
                  "and a `scalar` cap withholds it");

    // The acceptance property: over the whole cross product of request shapes
    // and availabilities, an unforced answer is never a kernel the
    // availability withholds.
    const SimdKernelAvailability sets[] = {kAll, kWideAndNarrow, kAvx2Only,
                                           kAvx512Only, kNone, no_vl, vl_only,
                                           kNeonOnly};
    const KernelSchedule schedules[] = {
        KernelSchedule::Horizontal, KernelSchedule::Vertical,
        KernelSchedule::Flooding, KernelSchedule::SingleScan};
    const KernelPrecision precisions[] = {
        KernelPrecision::F32, KernelPrecision::F64, KernelPrecision::I16,
        KernelPrecision::I8};
    const std::size_t shot_counts[] = {0, 1, 2, 7, 4096, 1000000};
    for (const auto& available : sets) {
        for (const auto schedule : schedules) {
            for (const auto precision : precisions) {
                for (const auto shots : shot_counts) {
                    for (int layered = 0; layered < 2; ++layered) {
                        KernelRequest request = batch(shots, schedule);
                        request.precision = precision;
                        request.layered = layered != 0;
                        request.layer_count = layered != 0 ? 8 : 0;
                        request.median_layer_size = layered != 0 ? 64 : 0;
                        const auto plan =
                            select_simd_kernel(request, available);
                        bool exists = plan.kernel == SimdKernel::Scalar;
                        exists = exists ||
                                 (plan.kernel == SimdKernel::Avx2_256 &&
                                  available.avx2_256);
                        exists = exists ||
                                 (plan.kernel == SimdKernel::Avx512Vl_256 &&
                                  available.avx512vl_256);
                        exists = exists ||
                                 (plan.kernel == SimdKernel::Avx512_512 &&
                                  available.avx512_512);
                        exists = exists ||
                                 (plan.kernel == SimdKernel::Neon_128 &&
                                  available.neon_128);
                        expect(exists,
                               "auto never names an unavailable kernel");
                        expect(plan.evidence != nullptr &&
                                   plan.evidence[0] != '\0',
                               "every answer carries an evidence tag");
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The capability half: what resolve_kernel_availability() removes
// ---------------------------------------------------------------------------

void capability_capping() {
    const SimdKernelAvailability resolved =
        ldpc::runtime::resolve_kernel_availability(kAll);
    const auto& cpu = ldpc::runtime::cpu_simd_capabilities();
    const bool avx2_ok = cpu.avx2 && cpu.fma && cpu.bmi2 &&
                         ldpc::runtime::process_simd_backend_allows(
                             CpuSimdBackend::Avx2);
    const bool avx512_ok = cpu.avx512f && cpu.avx512bw && cpu.avx512dq &&
                           cpu.avx512vl &&
                           ldpc::runtime::process_simd_backend_allows(
                               CpuSimdBackend::Avx512);
    expect(resolved.avx2_256 == avx2_ok,
           "the AVX2 shape survives exactly its CPU and cap conditions");
    expect(resolved.avx512_512 == avx512_ok,
           "so does the 512-bit shape");
    expect(resolved.avx512vl_256 == avx512_ok,
           "and the 256-bit AVX-512 shape, which needs the same four bits");
    expect(resolved.cpu_avx512 == (cpu.avx512f && cpu.avx512bw &&
                                   cpu.avx512dq && cpu.avx512vl) &&
               ldpc::runtime::resolve_kernel_availability(kNone).cpu_avx512 ==
                   resolved.cpu_avx512,
           "the CPU's AVX-512 flag is the CPU's alone: no build or cap moves "
           "it");
    const bool neon_ok = cpu.neon &&
                         ldpc::runtime::process_simd_backend_allows(
                             CpuSimdBackend::Neon);
    const SimdKernelAvailability resolved_neon =
        ldpc::runtime::resolve_kernel_availability(kNeonOnly);
    expect(resolved_neon.neon_128 == neon_ok,
           "the 128-bit NEON shape survives exactly the target and cap "
           "conditions");

    // A route that compiled nothing gains nothing from the resolution.
    const SimdKernelAvailability empty =
        ldpc::runtime::resolve_kernel_availability(kNone);
    expect(!empty.avx2_256 && !empty.avx512vl_256 && !empty.avx512_512 &&
               !empty.neon_128,
           "capping never adds a kernel shape a route did not build");

    // A scalar process cap removes every vector shape, whatever the CPU has.
    if (!ldpc::runtime::process_simd_backend_allows(CpuSimdBackend::Avx2)) {
        expect(!resolved.avx2_256 && !resolved.avx512_512,
               "a scalar process cap leaves no vector shape at all");
    }
}

void kernel_vocabulary() {
    expect(std::string(ldpc::runtime::simd_kernel_name(
               SimdKernel::Avx512Vl_256)) == "avx512vl_256" &&
               std::string(ldpc::runtime::simd_kernel_name(
                   SimdKernel::Avx512_512)) == "avx512_512",
           "the two AVX-512 shapes have two names");
    expect(ldpc::runtime::simd_kernel_vector_bytes(SimdKernel::Avx512_512) ==
                   64 &&
               ldpc::runtime::simd_kernel_vector_bytes(
                   SimdKernel::Avx512Vl_256) == 32 &&
               ldpc::runtime::simd_kernel_vector_bytes(
                   SimdKernel::Avx2_256) == 32 &&
               ldpc::runtime::simd_kernel_vector_bytes(
                   SimdKernel::Neon_128) == 16 &&
               ldpc::runtime::simd_kernel_vector_bytes(SimdKernel::Scalar) ==
                   0,
           "a kernel's byte width is the register it executes in");
    expect(ldpc::runtime::simd_kernel_isa(SimdKernel::Avx512Vl_256) ==
                   CpuSimdBackend::Avx512 &&
               ldpc::runtime::simd_kernel_isa(SimdKernel::Avx2_256) ==
                   CpuSimdBackend::Avx2 &&
               ldpc::runtime::simd_kernel_isa(SimdKernel::Neon_128) ==
                   CpuSimdBackend::Neon &&
               ldpc::runtime::simd_kernel_isa(SimdKernel::Scalar) ==
                   CpuSimdBackend::Scalar,
           "every shape names the ISA that encodes it");
    expect(std::string(ldpc::runtime::simd_kernel_name(
               SimdKernel::Neon_128)) == "neon_128" &&
               std::string(ldpc::runtime::backend_name(
                   CpuSimdBackend::Neon)) == "neon" &&
               ldpc::runtime::backend_vector_bytes(CpuSimdBackend::Neon) ==
                   16 &&
               ldpc::runtime::simd_kernel_lane_count(
                   SimdKernel::Neon_128, KernelPrecision::F32) == 4 &&
               ldpc::runtime::simd_kernel_lane_count(
                   SimdKernel::Neon_128, KernelPrecision::I8) == 16,
           "the NEON shape has its name, its 16 bytes and its lane counts");
}

// ---------------------------------------------------------------------------
// The stored plan is the table
// ---------------------------------------------------------------------------

void stored_plan_equals_the_table() {
    const SimdKernelAvailability sets[] = {kAll, kWideAndNarrow, kAvx2Only,
                                           kAvx512Only, kNone};
    const KernelSchedule schedules[] = {
        KernelSchedule::Horizontal, KernelSchedule::Vertical,
        KernelSchedule::Flooding, KernelSchedule::SingleScan};
    const KernelPrecision precisions[] = {
        KernelPrecision::F32, KernelPrecision::F64, KernelPrecision::I16,
        KernelPrecision::I8};
    // Shot counts spanning every band, including numbers no decoder would
    // ever plan for individually: the point of the band is that it does not
    // have to.
    const std::size_t shot_counts[] = {0, 1, 2, 3, 17, 512, 100000};
    for (const auto& available : sets) {
        for (const auto schedule : schedules) {
            for (const auto precision : precisions) {
                for (int layered = 0; layered < 2; ++layered) {
                    for (int forced = 0; forced < 4; ++forced) {
                        KernelRequest request = batch(0, schedule);
                        request.precision = precision;
                        request.objective = layered != 0
                                                ? KernelObjective::Latency
                                                : KernelObjective::Throughput;
                        request.layered = layered != 0;
                        request.layer_count = layered != 0 ? 8 : 0;
                        request.median_layer_size = layered != 0 ? 64 : 0;
                        request.forced = forced != 0;
                        request.forced_backend =
                            forced == 1   ? CpuSimdBackend::Scalar
                            : forced == 2 ? CpuSimdBackend::Avx2
                                          : CpuSimdBackend::Avx512;
                        const auto plan =
                            ldpc::runtime::plan_simd_kernels(request,
                                                             available);
                        // What LDPC_SIMD_BACKEND would leave of `available`
                        // under the same cap.
                        SimdKernelAvailability narrowed = available;
                        if (forced == 1) {
                            narrowed = kNone;
                        } else if (forced == 2) {
                            narrowed.avx512vl_256 = false;
                            narrowed.avx512_512 = false;
                        }
                        for (const auto shots : shot_counts) {
                            KernelRequest asked = request;
                            asked.shots = shots;
                            const auto direct =
                                select_simd_kernel(asked, available);
                            const auto& banded = plan.for_shots(shots);
                            expect(banded.kernel == direct.kernel &&
                                       std::string(banded.evidence) ==
                                           std::string(direct.evidence),
                                   "a stored band answers exactly what the "
                                   "table answers for that shot count");
                            KernelRequest unnamed = asked;
                            unnamed.forced = false;
                            const auto capped =
                                select_simd_kernel(unnamed, narrowed);
                            expect(capped.kernel == direct.kernel &&
                                       capped.family == direct.family &&
                                       std::string(capped.evidence) ==
                                           std::string(direct.evidence),
                                   "a named backend answers what the table "
                                   "answers on the availability its cap "
                                   "leaves");
                        }
                    }
                }
            }
        }
    }
    // The plan ignores whatever `shots` the caller happened to leave in the
    // request: it supplies the band representatives itself. A decoder that
    // planned from a request carrying a stale shot count must not get a
    // different plan because of it.
    KernelRequest stale = batch(4096, KernelSchedule::Horizontal);
    const auto from_stale = ldpc::runtime::plan_simd_kernels(stale, kAll);
    stale.shots = 1;
    const auto from_one = ldpc::runtime::plan_simd_kernels(stale, kAll);
    expect(from_stale.batch_one.kernel == from_one.batch_one.kernel &&
               from_stale.cross_shot.kernel == from_one.cross_shot.kernel &&
               from_stale.unstated.kernel == from_one.unstated.kernel,
           "plan_simd_kernels ignores the request's own shot count");
}

void backend_request_vocabulary() {
    bool forced = true;
    CpuSimdBackend backend = CpuSimdBackend::Scalar;
    expect(ldpc::runtime::parse_backend_request("auto", forced, backend) &&
               !forced,
           "'auto' parses and caps nothing");
    expect(ldpc::runtime::parse_backend_request("scalar", forced, backend) &&
               forced && backend == CpuSimdBackend::Scalar,
           "'scalar' parses as a cap");
    expect(ldpc::runtime::parse_backend_request("avx2", forced, backend) &&
               forced && backend == CpuSimdBackend::Avx2,
           "'avx2' parses as a cap");
    expect(ldpc::runtime::parse_backend_request("avx512", forced, backend) &&
               forced && backend == CpuSimdBackend::Avx512,
           "'avx512' parses as a cap");
    expect(ldpc::runtime::parse_backend_request("neon", forced, backend) &&
               forced && backend == CpuSimdBackend::Neon,
           "'neon' parses as the 128-bit cap");
    for (const char* bad : {"AVX2", "NEON", "sve", "", "sse"}) {
        expect(!ldpc::runtime::parse_backend_request(bad, forced, backend),
               std::string("'") + bad + "' is not the vocabulary");
    }
    expect(!ldpc::runtime::parse_backend_request(nullptr, forced, backend),
           "and neither is nothing at all");

    // A cap narrows, and it means the same thing wherever it is written.
    expect(ldpc::runtime::backend_cap_allows(CpuSimdBackend::Avx512,
                                             CpuSimdBackend::Avx2) &&
               ldpc::runtime::backend_cap_allows(CpuSimdBackend::Avx2,
                                                 CpuSimdBackend::Avx2) &&
               !ldpc::runtime::backend_cap_allows(CpuSimdBackend::Avx2,
                                                  CpuSimdBackend::Avx512) &&
               !ldpc::runtime::backend_cap_allows(CpuSimdBackend::Scalar,
                                                  CpuSimdBackend::Avx2) &&
               ldpc::runtime::backend_cap_allows(CpuSimdBackend::Scalar,
                                                 CpuSimdBackend::Scalar),
           "one cap rule: narrower always admitted, wider never");
    // NEON is the narrowest vector width: both x86 caps admit it, Scalar
    // withholds it, and a NEON cap admits nothing wider than itself.
    expect(ldpc::runtime::backend_cap_allows(CpuSimdBackend::Avx512,
                                             CpuSimdBackend::Neon) &&
               ldpc::runtime::backend_cap_allows(CpuSimdBackend::Avx2,
                                                 CpuSimdBackend::Neon) &&
               ldpc::runtime::backend_cap_allows(CpuSimdBackend::Neon,
                                                 CpuSimdBackend::Neon) &&
               !ldpc::runtime::backend_cap_allows(CpuSimdBackend::Scalar,
                                                  CpuSimdBackend::Neon) &&
               !ldpc::runtime::backend_cap_allows(CpuSimdBackend::Neon,
                                                  CpuSimdBackend::Avx2) &&
               !ldpc::runtime::backend_cap_allows(CpuSimdBackend::Neon,
                                                  CpuSimdBackend::Avx512),
           "the same rule places NEON below both x86 widths");
}

}  // namespace

// ---------------------------------------------------------------------------
// The family field: which object the answering row names
// ---------------------------------------------------------------------------

void family_rows() {
    // The kernel names a register shape; the family names the object the
    // answering row selected. The node-lane caller acts on the family, never
    // on "non-Scalar": a fallback row's answer routes to the fallback kernel,
    // and the node-lane row's refusal is binding on the cost model.
    KernelRequest node_lane = batch(1, KernelSchedule::Horizontal);
    node_lane.layered = true;
    node_lane.objective = KernelObjective::Latency;
    node_lane.layer_count = 12;
    node_lane.precision = KernelPrecision::F32;
    node_lane.median_layer_size = 64;
    expect_family(node_lane, kAll,
                  ldpc::runtime::SimdKernelFamily::NodeLane,
                  "the node-lane row's admission names the node-lane family");

    // The case: a refused median falls through to the batch-one row, whose
    // answer is non-Scalar, and General. Acting on non-Scalar here would let
    // the mean-based cost model adopt a cohort the table refuses.
    node_lane.median_layer_size = 3;
    expect_family(node_lane, kAll,
                  ldpc::runtime::SimdKernelFamily::General,
                  "a refused median's fallback answer is not the node-lane "
                  "family, whatever its kernel");

    // A named backend narrows and waives nothing: the refused median still
    // binds under it, and a non-layered named call is not a node-lane call.
    KernelRequest forced = node_lane;
    forced.forced = true;
    forced.forced_backend = CpuSimdBackend::Avx512;
    expect_family(forced, kAll,
                  ldpc::runtime::SimdKernelFamily::General,
                  "a named backend keeps the median clause");
    forced.forced_backend = CpuSimdBackend::Scalar;
    expect_family(forced, kAll,
                  ldpc::runtime::SimdKernelFamily::General,
                  "a Scalar answer is never the node-lane family");
    KernelRequest forced_plain = batch(1, KernelSchedule::Horizontal);
    forced_plain.forced = true;
    forced_plain.forced_backend = CpuSimdBackend::Avx512;
    expect_family(forced_plain, kAll,
                  ldpc::runtime::SimdKernelFamily::General,
                  "a named non-layered call is not a node-lane call");

    // The single-object i16 build, the cap-escape reproducer: an AVX-512-only
    // availability under an avx2 cap has no reachable object. The resolver
    // must say Scalar (so construction can refuse the unimplementable cap),
    // never a W16 kernel whose dispatch would fall through to the W32 object
    // and exceed the cap.
    KernelRequest i16_capped = batch(4096, KernelSchedule::Horizontal);
    i16_capped.precision = KernelPrecision::I16;
    i16_capped.forced = true;
    i16_capped.forced_backend = CpuSimdBackend::Avx2;
    expect_kernel(i16_capped, kAvx512Only, SimdKernel::Scalar,
                  "an avx2 cap on an AVX-512-only i16 build reaches no "
                  "object and resolves Scalar, never a wider substitute");
    // And uncapped on the same build, the wide object is the answer.
    KernelRequest i16_auto = batch(4096, KernelSchedule::Horizontal);
    i16_auto.precision = KernelPrecision::I16;
    expect_kernel(i16_auto, kAvx512Only, SimdKernel::Avx512_512,
                  "the same single-object build uncapped runs its one object");
}

// ---------------------------------------------------------------------------
// The per-shot crossover table
// ---------------------------------------------------------------------------

void per_shot_crossover_table() {
    using ldpc::runtime::PerShotCase;
    using ldpc::runtime::PerShotObject;
    using ldpc::runtime::per_shot_crossover;
    using ldpc::runtime::per_shot_crossover_row;
    struct Pinned {
        KernelSchedule schedule;
        KernelPrecision precision;
        PerShotCase per_shot;
        std::size_t crossover;
        const char* evidence;
    };
    const Pinned pinned[] = {
        {KernelSchedule::Horizontal, KernelPrecision::F32,
         PerShotCase::WithinShotVector, 6, "h-f32-edge-row"},
        {KernelSchedule::Horizontal, KernelPrecision::F64,
         PerShotCase::WithinShotVector, 7, "h-f64-edge-row"},
        {KernelSchedule::Horizontal, KernelPrecision::I16,
         PerShotCase::WithinShotVector, 7, "h-i16-edge-row"},
        {KernelSchedule::Horizontal, KernelPrecision::I8,
         PerShotCase::WithinShotVector, 7, "h-i8-edge-row"},
        {KernelSchedule::Horizontal, KernelPrecision::F32,
         PerShotCase::ScalarBodyVectorBand, 2, "h-scalar-body"},
        {KernelSchedule::Horizontal, KernelPrecision::F64,
         PerShotCase::ScalarBodyVectorBand, 2, "h-scalar-body"},
        {KernelSchedule::Horizontal, KernelPrecision::I16,
         PerShotCase::ScalarBodyVectorBand, 2, "h-scalar-body"},
        {KernelSchedule::Horizontal, KernelPrecision::I8,
         PerShotCase::ScalarBodyVectorBand, 2, "h-scalar-body"},
        {KernelSchedule::Vertical, KernelPrecision::F32,
         PerShotCase::ScalarBodyVectorBand, 2,
         "v-layered-scalar-body"},
        {KernelSchedule::Vertical, KernelPrecision::F64,
         PerShotCase::ScalarBodyVectorBand, 2,
         "v-layered-scalar-body"},
        {KernelSchedule::Vertical, KernelPrecision::F32,
         PerShotCase::ScalarBodyScalarBand, 2,
         "v-natural-scalar-body"},
        {KernelSchedule::Vertical, KernelPrecision::F64,
         PerShotCase::ScalarBodyScalarBand, 2,
         "v-natural-scalar-body"},
        {KernelSchedule::Vertical, KernelPrecision::I16,
         PerShotCase::ScalarBodyScalarBand, 2,
         "v-natural-scalar-body"},
        {KernelSchedule::SingleScan, KernelPrecision::F32,
         PerShotCase::WithinShotVector, 5, "flooding-row-object"},
        {KernelSchedule::SingleScan, KernelPrecision::F64,
         PerShotCase::WithinShotVector, 4, "flooding-row-object"},
        {KernelSchedule::SingleScan, KernelPrecision::I16,
         PerShotCase::WithinShotVector, 5, "flooding-row-object"},
        {KernelSchedule::SingleScan, KernelPrecision::I8,
         PerShotCase::WithinShotVector, 4, "flooding-row-object"},
    };
    for (const Pinned& expected : pinned) {
        for (const CpuSimdBackend isa :
             {CpuSimdBackend::Avx2, CpuSimdBackend::Avx512,
              CpuSimdBackend::Neon}) {
            if (isa == CpuSimdBackend::Avx512 &&
                expected.schedule == KernelSchedule::Horizontal &&
                expected.precision != KernelPrecision::F64 &&
                expected.per_shot == PerShotCase::WithinShotVector) {
                continue;  // the 512-bit row, pinned below
            }
#if defined(__aarch64__)
            if (isa == CpuSimdBackend::Neon &&
                expected.schedule == KernelSchedule::SingleScan &&
                expected.precision == KernelPrecision::F32 &&
                expected.per_shot == PerShotCase::WithinShotVector) {
                continue;  // the NEON f32 flooding row, pinned below
            }
#endif
            const auto* row = per_shot_crossover_row(
                expected.schedule, expected.precision, expected.per_shot, isa);
            expect(row != nullptr && row->crossover == expected.crossover &&
                       std::string(row->evidence) == expected.evidence,
                   std::string("crossover row ") + expected.evidence +
                       " holds its measured value on every ISA (the AVX2 "
                       "row serves the unmeasured ones)");
        }
    }
    std::size_t rows = std::size(pinned);
    for (const KernelPrecision precision :
         {KernelPrecision::F32, KernelPrecision::I16, KernelPrecision::I8}) {
        const auto* row = per_shot_crossover_row(
            KernelSchedule::Horizontal, precision,
            PerShotCase::WithinShotVector, CpuSimdBackend::Avx512);
        expect(row != nullptr && row->isa == CpuSimdBackend::Avx512 &&
                   row->crossover == 11 &&
                   std::string(row->evidence) == "h-within-shot-512",
               "the 512-bit horizontal rows hold their measured value");
        ++rows;
    }
#if defined(__aarch64__)
    ++rows;  // the NEON f32 flooding row, pinned below
#endif
    expect(std::size(ldpc::runtime::kPerShotCrossoverTable) == rows,
           "every row of the crossover table is pinned here");
    // Every row is measured, tagged and an actual crossover.
    for (const auto& row : ldpc::runtime::kPerShotCrossoverTable) {
        expect(row.crossover >= 2 && row.evidence != nullptr &&
                   row.evidence[0] != '\0' &&
                   (row.isa == CpuSimdBackend::Avx2 ||
                    row.isa == CpuSimdBackend::Avx512
#if defined(__aarch64__)
                    || row.isa == CpuSimdBackend::Neon
#endif
                    ),
               "every crossover row names its ISA, is at least two "
               "shots with an evidence tag");
    }
#if defined(__aarch64__)
    // The NEON f32 flooding row object takes one shot only: its own row, read
    // by both flooding spellings, where the NEON f64 and integer claims read
    // the AVX2 rows.
    {
        const auto* row = per_shot_crossover_row(
            KernelSchedule::SingleScan, KernelPrecision::F32,
            PerShotCase::WithinShotVector, CpuSimdBackend::Neon);
        expect(row != nullptr && row->isa == CpuSimdBackend::Neon &&
                   row->crossover == 2 &&
                   std::string(row->evidence) == "flooding-row-object-neon-f32",
               "the NEON f32 flooding row is its own, at one shot");
        expect(per_shot_crossover(KernelSchedule::Flooding, KernelPrecision::F32,
                                  SimdKernel::Neon_128, SimdKernel::Neon_128,
                                  PerShotObject::WithinShotVector) == 2 &&
                   per_shot_crossover(KernelSchedule::SingleScan,
                                      KernelPrecision::F64, SimdKernel::Neon_128,
                                      SimdKernel::Neon_128,
                                      PerShotObject::WithinShotVector) == 4 &&
                   per_shot_crossover(KernelSchedule::SingleScan,
                                      KernelPrecision::I16, SimdKernel::Neon_128,
                                      SimdKernel::Neon_128,
                                      PerShotObject::WithinShotVector) == 5,
               "NEON f32 flooding crosses at two; f64 and int16 read the AVX2 rows");
    }
#endif
    // Classic flooding reads the single-scan row; a missing row and a scalar
    // cross-shot object keep the engine.
    expect(per_shot_crossover(KernelSchedule::Flooding, KernelPrecision::I8,
                              SimdKernel::Avx2_256, SimdKernel::Avx2_256,
                              PerShotObject::WithinShotVector) == 4,
           "classic flooding reads the flooding row");
    expect(per_shot_crossover(KernelSchedule::SingleScan, KernelPrecision::F32,
                              SimdKernel::Scalar, SimdKernel::Avx2_256,
                              PerShotObject::Scalar) == 0,
           "a flooding claim without a within-shot object keeps the engine");
    expect(per_shot_crossover(KernelSchedule::SingleScan, KernelPrecision::F64,
                              SimdKernel::Avx2_256, SimdKernel::Scalar,
                              PerShotObject::WithinShotVector) == 0,
           "a scalar cross-shot object has nothing idle to win back");
    expect(per_shot_crossover(KernelSchedule::Horizontal, KernelPrecision::F32,
                              SimdKernel::Scalar, SimdKernel::Avx512_512,
                              PerShotObject::Scalar) == 0,
           "a horizontal scalar body under a scalar band keeps the engine");
    expect(per_shot_crossover(KernelSchedule::Horizontal, KernelPrecision::F64,
                              SimdKernel::Avx2_256, SimdKernel::Neon_128,
                              PerShotObject::Scalar) == 2,
           "a horizontal scalar body under a vector band wins one shot");
    expect(per_shot_crossover(KernelSchedule::Horizontal, KernelPrecision::I8,
                              SimdKernel::Avx512_512, SimdKernel::Avx512_512,
                              PerShotObject::WithinShotVector) == 11 &&
               per_shot_crossover(KernelSchedule::Horizontal, KernelPrecision::F32,
                                  SimdKernel::Avx2_256, SimdKernel::Avx2_256,
                                  PerShotObject::WithinShotVector) == 6,
           "the 512-bit horizontal rows cross later than the AVX2 ones");
    expect(per_shot_crossover(KernelSchedule::Vertical, KernelPrecision::I8,
                              SimdKernel::Scalar, SimdKernel::Avx2_256,
                              PerShotObject::Scalar) == 0,
           "int8's natural vertical order has no crossover");
}

int main() {
    table_rows();
    per_shot_crossover_table();
    nearest_available_resolution();
    stored_plan_equals_the_table();
    backend_request_vocabulary();
    capability_capping();
    kernel_vocabulary();
    family_rows();
    return finish();
}
