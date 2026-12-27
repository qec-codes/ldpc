// lsd_options.hpp
//
// The options of LSD-0 and the constants of its refinement, shared by the CPU
// decoder, the CUDA kernels and the sector decoder.
//
// - The struct is 24 bytes, held by a static_assert: other structs embed it,
//   and CUDA takes it by value.
// - lsd_order and lsd_refine are 16-bit. Narrow a refinement count through
//   checked_lsd_refine before storing it.
// - lsd_order must be 0 here; higher orders are the decoder in
//   ../higher_order/.
//
// Check a new option in validate_lsd_options. The bounds of the refinement are
// kLsdRefineMax, kSectorLsdRefineMax and the refine_*_constants.

#ifndef LDPC_DECODERS_LSD_LSD_OPTIONS_HPP
#define LDPC_DECODERS_LSD_LSD_OPTIONS_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include "../../core/error.hpp"

namespace ldpc {

// Set fields by name; positional initialisation is not part of this
// struct's contract. The 16-bit fields (lsd_order, lsd_refine) take an int
// only through checked_lsd_refine or as a value already in range: a plain
// assignment narrows before validate_lsd_options runs.
template <typename T>
struct LsdOptions {
    // Only order 0 is supported; the constructor rejects every other value.
    // It and lsd_refine (below) are 16-bit so the struct keeps its 24 bytes,
    // the CUDA kernels' by-value parameter included.
    std::int16_t lsd_order = 0;
    // The refinement after LSD-0: the nullspace witnesses a cluster keeps.
    // 0 (the default) is LSD-0 alone, bit-identical, decision trace included,
    // with no refinement state allocated. A positive count runs the second
    // stage of refinement: a cluster whose order-0
    // solution is heavy in prior weight keeps growing until it holds this
    // many witnesses, and the correction is then lowered in prior weight by
    // toggling witnesses; H x = s holds throughout and the result never
    // weighs more than order 0. The prior weights come from the owner at
    // construction. Values outside the owner's bound are rejected (below:
    // kLsdRefineMax, or kSectorLsdRefineMax on the CPU sector-passing
    // decoder's own solvers), and so is a positive value with
    // small_cluster_enum_max_bits above 0. 16-bit: a
    // caller passes an int through checked_lsd_refine, never a direct
    // assignment that could wrap.
    std::int16_t lsd_refine = 0;
    // Maximum number of signed-LLR frontier bits snapshotted per cluster and
    // wavefront round. Values below one are rejected.
    int bits_per_step = 1;
    // Cyclic rank applied only when reliability keys tie. Zero gives ascending
    // global bit index, the maintained default.
    int candidate_tie_shift = 0;
    // Per-cluster maximum likelihood on tiny clusters. Off by default, and
    // output-changing when on: read this whole comment before setting it.
    //
    // While a cluster fits the window (bits <= this value and checks <= 64),
    // its validity is decided by a single-word Gaussian elimination over
    // cluster-local check indices, where the default is the incremental
    // global-coordinate solver, and the correction it emits is the
    // minimum total-LLR member of the
    // cluster's whole solution coset. LSD-0 otherwise emits whichever valid
    // member its elimination lands on, so this is a per-cluster
    // maximum-likelihood refinement. A cluster that
    // outgrows the window replays its columns into the incremental solver once
    // and continues on the default path, so the
    // window bounds the enumeration alone.
    //
    // What does not change: cluster growth, the order bits are
    // admitted in, every validity verdict, and therefore which
    // shots are satisfied. The enumeration decides the same span
    // question the incremental solver decides, over the same column
    // map; only the choice within a valid cluster's coset moves.
    // So H*x = s holds exactly as before and the satisfaction
    // flag is unchanged shot for shot: what moves is the logical
    // error rate, which is why it is off by default.
    //
    // 0 (the default) disables the path entirely: plain LSD-0, bit-identical,
    // decision trace included.
    // Values outside [0, 30] are rejected; the coset enumeration is itself
    // capped, so a cluster with a large nullspace keeps a
    // valid particular solution (see enum_validate).
    int small_cluster_enum_max_bits = 0;
    // Retained-memory budget, in bytes, for this decoder's additional
    // solver clone pool. Zero (the default) takes the scaled default
    // described at `runtime::resolved_expensive_worker_pool_budget`:
    // what the requested width would price in worst-case per-clone
    // bytes, floored at 256 MiB and capped at the ceiling beside
    // it. A non-zero value is used as given, and bounds the pool
    // in both directions: a small figure admits fewer clones than
    // the call asked for and the owner publishes the reason. Output
    // is unaffected however many clones are admitted.
    std::size_t repair_pool_budget_bytes = 0;
};

// The layout every embedding struct and CUDA by-value parameter relies on
// (64-bit size_t): 24 bytes, the two 16-bit fields in one word.
static_assert(sizeof(std::size_t) != 8 ||
                  (sizeof(LsdOptions<float>) == 24 && sizeof(LsdOptions<double>) == 24 &&
                   offsetof(LsdOptions<float>, lsd_refine) == 2 &&
                   offsetof(LsdOptions<float>, bits_per_step) == 4 &&
                   offsetof(LsdOptions<float>, repair_pool_budget_bytes) == 16 &&
                   offsetof(LsdOptions<double>, repair_pool_budget_bytes) == 16),
              "LsdOptions keeps 24 bytes with repair_pool_budget_bytes at offset 16");

namespace lsd_detail {

// The refinement after LSD-0 (off unless
// LsdOptions::lsd_refine > 0). What an owner hands a solver at construction
// beside the fixed-point prior weights (channel_detail::fixed_prior_weight):
// the gate in the same fixed-point units (2^20 a weight unit), the
// witnesses a collecting cluster keeps, the second-stage admissions it may
// spend, the arena's capacity in captures, and the frontier bits a collecting
// cluster may admit a round. Shared by the CPU and CUDA solvers.
struct RefineConstants {
    std::int64_t gate = 0;
    int witnesses = 0;
    int growth_steps = 0;
    int arena = 0;
    int bucket = 1;
};

// The constants of the two kinds of owner, for `witnesses` = lsd_refine (W),
// and the one place each is written. The BP+LSD-0 and ensemble+LSD-0
// pipelines (and a standalone solver): gate 40 units, W witnesses and growth
// steps, an arena of 2W captures, one-bit buckets. The sector repair's solves:
// gate 30 units and an arena of 4W captures, the rest as the pipelines'; their
// larger clusters fill a 2W arena too often.
inline RefineConstants refine_pipeline_constants(int witnesses) noexcept {
    return {std::int64_t{40} << 20, witnesses, witnesses, 2 * witnesses, 1};
}
// The refinement's counts an owner publishes for a call (the lsd_refine_*
// keys): solves with a collecting cluster and the shots with one, second-stage
// admissions, captured witnesses, descent moves, and the solves (and shots)
// whose arena filled.
struct RefineTotals {
    std::uint64_t solves = 0, shots = 0, admissions = 0, witnesses = 0, moves = 0;
    std::uint64_t arena_full = 0, arena_full_shots = 0;
    void add(const RefineTotals& o) noexcept {
        solves += o.solves; shots += o.shots; admissions += o.admissions; witnesses += o.witnesses;
        moves += o.moves; arena_full += o.arena_full; arena_full_shots += o.arena_full_shots;
    }
    // A shot's solves ran since `before`: count the shot once for each kind it saw.
    void close_shot(const RefineTotals& before) noexcept {
        shots += solves > before.solves;
        arena_full_shots += arena_full > before.arena_full;
    }
    // The seven device counter words, in this order (what the CUDA owners download).
    static RefineTotals from_words(const unsigned long long (&words)[7]) noexcept {
        return {words[0], words[1], words[2], words[3], words[4], words[5], words[6]};
    }
};

inline RefineConstants refine_sector_constants(int witnesses) noexcept {
    return {std::int64_t{30} << 20, witnesses, witnesses, 4 * witnesses, 1};
}

}  // namespace lsd_detail

// The refinement's widest witness counts: every owner's, and the CPU
// sector-passing decoder's own solvers', whose large sector clusters keep
// fixing shots past 1024
// witnesses. The bound belongs to the owner, never to LsdOptions: the
// CPU sector-passing decoder alone builds its LSD solvers with the wider one.
inline constexpr int kLsdRefineMax = 1024;
inline constexpr int kSectorLsdRefineMax = 4096;

// The one narrowing of a caller's lsd_refine into LsdOptions::lsd_refine:
// a value outside [0, max] is refused before it is stored.
inline std::int16_t checked_lsd_refine(long long value, int max = kLsdRefineMax) {
    if (value < 0 || value > max)
        LDPC_THROW("LsdDecoder refinement must be in [0, " + std::to_string(max) + "]");
    return static_cast<std::int16_t>(value);
}

// Geometry-independent: compositions validate even when an empty private
// sector needs no solver instance.
template <typename T>
void validate_lsd_options(const LsdOptions<T>& options, int refine_max = kLsdRefineMax) {
    if (options.bits_per_step < 1)
        LDPC_THROW("LsdDecoder bits_per_step must be at least 1");
    if (options.lsd_order != 0)
        LDPC_THROW("LsdDecoder only supports lsd_order = 0");
    if (options.small_cluster_enum_max_bits < 0 || options.small_cluster_enum_max_bits > 30)
        LDPC_THROW("LsdDecoder small_cluster_enum_max_bits must be in [0, 30]");
    if (options.lsd_refine < 0 || options.lsd_refine > refine_max)
        LDPC_THROW("LsdDecoder refinement must be in [0, " + std::to_string(refine_max) + "]");
    if (options.lsd_refine > 0 && options.small_cluster_enum_max_bits > 0)
        LDPC_THROW("LsdDecoder refinement does not combine with _small_cluster_enum_max_bits");
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_LSD_LSD_OPTIONS_HPP
