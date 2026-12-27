// gpu_options.hpp
//
// The execution options of the CUDA decoders. No CUDA type enters a public
// decoder header.
#pragma once
#include "../../bp/shared/bp_fixed_point.hpp"
#include <cstddef>
#include <limits>
namespace ldpc {
// Direct BP staging. Auto stages a whole integer horizontal state or the
// vertical row summaries when they fit 48 KiB of shared memory and runs the
// floating horizontal entry from device memory; Global runs every launch from
// device memory (the arithmetic oracle). Native-only.
enum class GpuBpStaging { Auto, Global };
struct GpuOptions {
    int device_id = 0;
    // 0 on a pipeline: automatic (Pipeline, gpu::kAutomaticChunkFloor).
    std::size_t chunk_shots = 256;
    // The direct BP owner's width (an M = 1 ensemble's too), and the batch
    // member block of an EveryLayer cohort (128 or 256). Every other
    // member-loop and member-refill block takes the width the ensemble resolves
    // per launch. A single-shot LSD/OSD repair
    // launches at the widest block its kernel holds; batch repairs of a directly
    // constructed owner use this width. A pipeline's one-bit LSD owner,
    // standalone or behind BP, uses at least 512, and the one-shot width for
    // launches of at most four rows per SM.
    int cooperative_threads = 128;
    // Calls capture and replay CUDA graphs (the Python bindings' default too).
    bool use_cuda_graph = true;
    // Opt-in actual BP work; off allocates and transfers no counter storage.
    bool collect_statistics = false;
    // Native test seam, set by no binding: 0 leaves member refill to the plan; a
    // positive value caps the refill groups at that many resident slots and sends
    // every call of more member tasks than it to member refill, for a cohort of
    // two or more members of one storage format. It lets a test fixture reach the
    // shipped member-refill route and its exact group caps without a large code.
    std::size_t member_refill_slots = 0;
    // Native test seam: 0 lets the ensemble resolve its member width per launch
    // (the wave width and the residency clause); a power of two in [32, 256]
    // pins every member-loop and member-refill block of a growth-All
    // RoundBoundary ensemble, with no widening (not a one-shot member cluster),
    // capped at the widest block the instance holds.
    int member_threads = 0;
    // Native test seam: false runs an f32 horizontal cohort's one-shot member
    // loop on its plain instances instead of the paired ones (gpu::bp_horizontal_paired_wave).
    bool paired_rows = true;
    int message_bits = 0;
    // Omitted, the owner resolves it per format, schedule and cohort size
    // (gpu::capability::default_fraction); read only at an integer width.
    int fractional_bits = ensemble_simd::kFractionalBitsFromContext;
    // Sign-exclusive integer bits of an integer message (ceiling 2^(I+F) - 1);
    // omitted fills the width. Omitted posterior bits keep the message ceiling.
    int integer_bits = ensemble_simd::kIntegerBitsFillWidth;
    int posterior_integer_bits = ensemble_simd::kPosteriorBitsFromMessages;
    // Whether a count is named: an int8 ensemble then needs a named fraction
    // (gpu::validate_ensemble_configuration).
    bool integer_counts_named() const noexcept {
        return integer_bits != ensemble_simd::kIntegerBitsFillWidth ||
               posterior_integer_bits != ensemble_simd::kPosteriorBitsFromMessages;
    }
    bool sticky_posterior = true;
    bool allow_approximate_math = false;
    bool stream_chunks = false;
    GpuBpStaging bp_staging = GpuBpStaging::Auto;
    // Per repair owner: retained LSD/OSD solver scratch plus admission cursor.
    // Separate from graph/I/O/staging and allocator overhead; it
    // reserves no free VRAM across independent owners.
    // The largest value, the default, asks the device (gpu::kRepairBudgetFromDevice
    // in repair_workspace.hpp): a quarter of the card, at least 512 MiB, each
    // growth priced against the memory then free (RepairGrowthPlan::device_allowance).
    std::size_t repair_workspace_budget_bytes = std::numeric_limits<std::size_t>::max();
    // Explicit LSD coefficient-arena control. Zero keeps global columns.
    // A positive cap retains global check pivots, maps admitted columns locally,
    // and restarts overflow shots in one separately budgeted dense solver slot.
    std::size_t lsd_local_columns = 0;
    // Optional local check coordinates for the same bounded LSD arena.
    // Requires local columns; pivots still compare original global check IDs.
    std::size_t lsd_local_rows = 0;
    // Explicit compact LSD overflow pool cap. Each dense worker refills
    // original overflow IDs; all slots and the shared queue are byte-budgeted.
    std::size_t lsd_overflow_slots = 1;
    // Opt-in growth-time free-memory floor. Prices temporary replacement
    // allocations after other live payloads; never queries memory on a warm
    // replay. A snapshot is not a reservation against unrelated owners.
    std::size_t repair_device_headroom_bytes = 0;
};
}
