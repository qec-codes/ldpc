// call_shape.hpp
//
// Decides, for a small batch, between the cross-shot SIMD engine and one decode
// per shot. The engine costs about the same however many of its lanes are in
// use; a per-shot decoder costs one decode a shot. The
// crossover is therefore a number of shots.
//
// - per_shot_crossover() reads the table below for the BP decoders,
//   integer_ensemble_per_shot_crossover() gives the counts of the int16 and
//   int8 ensemble stores, and per_shot_route() is the comparison that a call
//   makes.
// - select_simd_kernel answers another question: which register shape a band of
//   shots runs. It does not know which per-shot decoder the owner holds, or how
//   many shots are left once the all-zero rows are answered.
// - The choice is about speed alone. A per-shot route must return what the
//   engine returns.
// - A row belongs to one schedule, precision, per-shot decoder and
//   instruction set.
//
// Header-only and pure: it reads no CPU state and no environment, and it
// allocates nothing.

#ifndef LDPC_RUNTIME_CALL_SHAPE_HPP
#define LDPC_RUNTIME_CALL_SHAPE_HPP

#include "backend_registry.hpp"

#include <cstddef>
#include <cstdint>

namespace ldpc::runtime {

// The per-shot object an owner would run one shot on.
enum class PerShotObject : std::uint8_t {
    // A scalar body (the maintained schedule or the direct scalar engine).
    Scalar,
    // A within-shot vector object: the edge rows of a horizontal or a flooding
    // shot, or the node-lane device.
    WithinShotVector,
};

// Claims with fewer active shots than this take the within-shot object.
inline constexpr std::size_t kWithinShotPerShotCrossover = 6;
// The int16 and int8 edge rows against the sixteen-lane int16 and
// thirty-two-lane int8 tiles.
inline constexpr std::size_t kIntraFramePerShotCrossoverInt = 7;
// The same claims against the 512-bit cross-shot objects, which run each call
// to its slowest lane: the crossover moves with a graph's cost tail and the
// error rate alone, so f32, int16 and int8 share a row. Rows
// cross later than this at p = 1e-3 (near 24 on the wide graphs); this is where
// the worst measured graph crosses at p = 3e-3.
inline constexpr std::size_t kWithinShotPerShotCrossoverAvx512 = 11;
// A multi-worker BP call spreads per-shot claims over its workers while their
// shares stay below this. A share's time grows with its shots and one engine
// call's does not; the worst measured graph ties near eight at T = 4 and T = 8.
inline constexpr std::size_t kWorkerSharePerShotCrossover = 8;
// The f64 within-shot object (the maintained edge row at four lanes) against
// the four-lane f64 cross-shot engine.
inline constexpr std::size_t kWithinShotPerShotCrossoverF64 = 7;
// A scalar per-shot body runs at one shot only: the horizontal scalar body and
// the vertical round of a natural or a layered order.
inline constexpr std::size_t kScalarPerShotCrossover = 2;
// The flooding row objects (both spellings) against the flooding cross-shot
// engine (surface d7 binds every precision).
inline constexpr std::size_t kFloodingPerShotCrossover = 5;
inline constexpr std::size_t kFloodingPerShotCrossoverF64 = 4;
inline constexpr std::size_t kFloodingPerShotCrossoverI16 = 5;
inline constexpr std::size_t kFloodingPerShotCrossoverI8 = 4;
#if defined(__aarch64__)
// The NEON f32 flooding row object takes one shot only: from two active shots
// a claim keeps the flooding cross-shot engine.
inline constexpr std::size_t kFloodingPerShotCrossoverNeonF32 = 2;
#endif

// Which per-shot body a claim would run, as the table keys it.
enum class PerShotCase : std::uint8_t {
    // The owner's within-shot vector object.
    WithinShotVector,
    // A scalar per-shot body where the one-shot band names a vector kernel.
    ScalarBodyVectorBand,
    // A scalar per-shot body where the one-shot band is the scalar kernel.
    ScalarBodyScalarBand,
};

// The calibrated table. A claim of fewer active
// shots than its row's crossover runs per shot; a missing row (zero) keeps the
// engine. `schedule` is Horizontal, Vertical or SingleScan, which both
// flooding spellings read (one recurrence, one engine, one row object).
// `isa` names the cross-shot object the row was measured against, and an ISA
// without its own row reads the AVX2 one. The AVX-512 rows are Ryzen 9 9950X
// measurements at p = 1e-3 and 3e-3; the AVX2 rows are Core Ultra 7 265KF, one
// thread.
// NEON has one row of its own, the f32 flooding row object's (AArch64 only);
// its other claims read the AVX2 rows. `evidence` is the row's name in the
// tests, which are tests/cpp/simd_kernel_policy.cpp (every row) and
// tests/bp/test_small_batch_routes.py (the routes a decoder takes either side of
// its crossover).
struct PerShotCrossoverRow {
    KernelSchedule schedule;
    KernelPrecision precision;
    PerShotCase per_shot;
    CpuSimdBackend isa;
    std::size_t crossover;
    const char* evidence;
};

inline constexpr PerShotCrossoverRow kPerShotCrossoverTable[] = {
    {KernelSchedule::Horizontal, KernelPrecision::F32,
     PerShotCase::WithinShotVector, CpuSimdBackend::Avx2,
     kWithinShotPerShotCrossover, "h-f32-edge-row"},
    {KernelSchedule::Horizontal, KernelPrecision::F32,
     PerShotCase::WithinShotVector, CpuSimdBackend::Avx512,
     kWithinShotPerShotCrossoverAvx512, "h-within-shot-512"},
    {KernelSchedule::Horizontal, KernelPrecision::F64,
     PerShotCase::WithinShotVector, CpuSimdBackend::Avx2,
     kWithinShotPerShotCrossoverF64, "h-f64-edge-row"},
    {KernelSchedule::Horizontal, KernelPrecision::I16,
     PerShotCase::WithinShotVector, CpuSimdBackend::Avx2,
     kIntraFramePerShotCrossoverInt, "h-i16-edge-row"},
    {KernelSchedule::Horizontal, KernelPrecision::I16,
     PerShotCase::WithinShotVector, CpuSimdBackend::Avx512,
     kWithinShotPerShotCrossoverAvx512, "h-within-shot-512"},
    {KernelSchedule::Horizontal, KernelPrecision::I8,
     PerShotCase::WithinShotVector, CpuSimdBackend::Avx2,
     kIntraFramePerShotCrossoverInt, "h-i8-edge-row"},
    {KernelSchedule::Horizontal, KernelPrecision::I8,
     PerShotCase::WithinShotVector, CpuSimdBackend::Avx512,
     kWithinShotPerShotCrossoverAvx512, "h-within-shot-512"},
    {KernelSchedule::Horizontal, KernelPrecision::F32,
     PerShotCase::ScalarBodyVectorBand, CpuSimdBackend::Avx2,
     kScalarPerShotCrossover, "h-scalar-body"},
    {KernelSchedule::Horizontal, KernelPrecision::F64,
     PerShotCase::ScalarBodyVectorBand, CpuSimdBackend::Avx2,
     kScalarPerShotCrossover, "h-scalar-body"},
    {KernelSchedule::Horizontal, KernelPrecision::I16,
     PerShotCase::ScalarBodyVectorBand, CpuSimdBackend::Avx2,
     kScalarPerShotCrossover, "h-scalar-body"},
    {KernelSchedule::Horizontal, KernelPrecision::I8,
     PerShotCase::ScalarBodyVectorBand, CpuSimdBackend::Avx2,
     kScalarPerShotCrossover, "h-scalar-body"},
    {KernelSchedule::Vertical, KernelPrecision::F32,
     PerShotCase::ScalarBodyVectorBand, CpuSimdBackend::Avx2,
     kScalarPerShotCrossover, "v-layered-scalar-body"},
    {KernelSchedule::Vertical, KernelPrecision::F64,
     PerShotCase::ScalarBodyVectorBand, CpuSimdBackend::Avx2,
     kScalarPerShotCrossover, "v-layered-scalar-body"},
    {KernelSchedule::Vertical, KernelPrecision::F32,
     PerShotCase::ScalarBodyScalarBand, CpuSimdBackend::Avx2,
     kScalarPerShotCrossover, "v-natural-scalar-body"},
    {KernelSchedule::Vertical, KernelPrecision::F64,
     PerShotCase::ScalarBodyScalarBand, CpuSimdBackend::Avx2,
     kScalarPerShotCrossover, "v-natural-scalar-body"},
    {KernelSchedule::Vertical, KernelPrecision::I16,
     PerShotCase::ScalarBodyScalarBand, CpuSimdBackend::Avx2,
     kScalarPerShotCrossover, "v-natural-scalar-body"},
    {KernelSchedule::SingleScan, KernelPrecision::F32,
     PerShotCase::WithinShotVector, CpuSimdBackend::Avx2,
     kFloodingPerShotCrossover, "flooding-row-object"},
    {KernelSchedule::SingleScan, KernelPrecision::F64,
     PerShotCase::WithinShotVector, CpuSimdBackend::Avx2,
     kFloodingPerShotCrossoverF64, "flooding-row-object"},
    {KernelSchedule::SingleScan, KernelPrecision::I16,
     PerShotCase::WithinShotVector, CpuSimdBackend::Avx2,
     kFloodingPerShotCrossoverI16, "flooding-row-object"},
    {KernelSchedule::SingleScan, KernelPrecision::I8,
     PerShotCase::WithinShotVector, CpuSimdBackend::Avx2,
     kFloodingPerShotCrossoverI8, "flooding-row-object"},
#if defined(__aarch64__)
    {KernelSchedule::SingleScan, KernelPrecision::F32,
     PerShotCase::WithinShotVector, CpuSimdBackend::Neon,
     kFloodingPerShotCrossoverNeonF32, "flooding-row-object-neon-f32"},
#endif
};

// The row a claim reads: its own ISA's row, else the AVX2 one; null when
// the table has none (the claim keeps the engine).
constexpr const PerShotCrossoverRow* per_shot_crossover_row(
    KernelSchedule schedule,
    KernelPrecision precision,
    PerShotCase per_shot,
    CpuSimdBackend isa) noexcept {
    const KernelSchedule key = schedule == KernelSchedule::Flooding
                                   ? KernelSchedule::SingleScan
                                   : schedule;
    const PerShotCrossoverRow* measured = nullptr;
    for (const PerShotCrossoverRow& row : kPerShotCrossoverTable) {
        if (row.schedule != key || row.precision != precision ||
            row.per_shot != per_shot) {
            continue;
        }
        if (row.isa == isa) {
            return &row;
        }
        if (row.isa == CpuSimdBackend::Avx2) {
            measured = &row;
        }
    }
    return measured;
}

// The exclusive active-shot bound below which a claim takes the per-shot
// object; zero means the claim always keeps the cross-shot engine.
// `batch_one_kernel` and `cross_shot_kernel` are the owner's stored
// RouteKernelPlan bands for one shot and for two or more. A claim whose
// cross-shot object is itself the scalar kernel has nothing idle to win
// back and keeps the engine.
inline std::size_t per_shot_crossover(KernelSchedule schedule,
                                      KernelPrecision precision,
                                      SimdKernel batch_one_kernel,
                                      SimdKernel cross_shot_kernel,
                                      PerShotObject object) noexcept {
    if (cross_shot_kernel == SimdKernel::Scalar) {
        return 0;
    }
    const PerShotCase per_shot =
        object == PerShotObject::WithinShotVector
            ? PerShotCase::WithinShotVector
        : batch_one_kernel == SimdKernel::Scalar
            ? PerShotCase::ScalarBodyScalarBand
            : PerShotCase::ScalarBodyVectorBand;
    const PerShotCrossoverRow* row = per_shot_crossover_row(
        schedule, precision, per_shot, simd_kernel_isa(cross_shot_kernel));
    return row != nullptr ? row->crossover : 0;
}

// Integer ensemble crossovers count a call's active shots, per precision and
// axis, and are shared across ISAs. The per-shot route spreads shots over the
// workers while one cross-shot tile does not, so on the horizontal axis each
// worker beyond the first, up to kEnsembleCrossoverWorkers, moves the crossover
// by its Worker constant.
// A zero means no per-shot escape.
inline constexpr int kEnsembleCrossoverWorkers = 8;
inline constexpr std::size_t kEnsembleI16HorizontalPerShotCrossover = 11;
inline constexpr std::size_t kEnsembleI16HorizontalPerWorker = 4;
inline constexpr std::size_t kEnsembleI16VerticalPerShotCrossover = 2;
inline constexpr std::size_t kEnsembleI8HorizontalPerShotCrossover = 8;
inline constexpr std::size_t kEnsembleI8HorizontalPerWorker = 2;
inline constexpr std::size_t kEnsembleI8VerticalPerShotCrossover = 21;

constexpr std::size_t integer_ensemble_per_shot_crossover(
    KernelPrecision precision, KernelSchedule schedule, int workers) noexcept {
    const bool vertical = schedule == KernelSchedule::Vertical;
    const std::size_t extra =
        workers > 1 ? static_cast<std::size_t>(workers < kEnsembleCrossoverWorkers
                                                   ? workers
                                                   : kEnsembleCrossoverWorkers) - 1
                    : 0;
    switch (precision) {
        case KernelPrecision::I16:
            return vertical ? kEnsembleI16VerticalPerShotCrossover
                            : kEnsembleI16HorizontalPerShotCrossover +
                                  extra * kEnsembleI16HorizontalPerWorker;
        case KernelPrecision::I8:
            return vertical ? kEnsembleI8VerticalPerShotCrossover
                            : kEnsembleI8HorizontalPerShotCrossover +
                                  extra * kEnsembleI8HorizontalPerWorker;
        default:
            return 0;
    }
}

// The comparison of a call. An empty claim never takes a route.
constexpr bool per_shot_route(std::size_t active_shots,
                              std::size_t crossover) noexcept {
    return active_shots != 0 && active_shots < crossover;
}

}  // namespace ldpc::runtime

#endif  // LDPC_RUNTIME_CALL_SHAPE_HPP
