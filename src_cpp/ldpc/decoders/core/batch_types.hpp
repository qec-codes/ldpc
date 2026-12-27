// batch_types.hpp
//
// The three things every shipped batch entry point shares: the aliasing
// guards, the thread-count resolution, and the caller-supplied bit-packed
// syndrome mirror.
//
// The guards reject C++ callers that pass one input container back as mutable
// output, because output sizing would otherwise erase syndromes before the
// decoder can read them. They are used by the BP, LSD, OSD, ensemble and
// pipeline batch paths.

#ifndef LDPC_DECODERS_CORE_BATCH_TYPES_HPP
#define LDPC_DECODERS_CORE_BATCH_TYPES_HPP

#include "../../core/error.hpp"
#include "../../runtime/cpu_topology.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ldpc {

namespace batch_detail {

// Shared resolution of explicit and unspecified thread counts. The caller
// chooses its no-OpenMP fallback explicitly; every resolved count is positive.
enum class SerialThreadFallback {
    // A build without OpenMP runs one worker regardless of the request.
    ForceSingle,
    // A build without OpenMP still honours an explicit positive request; only
    // an unspecified (0) request becomes one.
    HonourRequest,
};

template <SerialThreadFallback kFallback>
inline int resolve_thread_count(int requested) noexcept {
#ifdef _OPENMP
    // Any lexical OpenMP region, including a serialised one-worker region,
    // owns the caller's parallelism.  `omp_in_parallel()` cannot see that
    // serialised shape; `omp_get_level()` can.  Returning one here is paired
    // with an explicit serial call-site path, so the decoder does not merely
    // open another inactive `num_threads(1)` region at nesting level two.
    if (omp_get_level() > 0) {
        return 1;
    }
    const int resolved =
        requested > 0 ? requested : omp_get_max_threads();
    return resolved < 1 ? 1 : resolved;
#else
    if constexpr (kFallback == SerialThreadFallback::HonourRequest) {
        return requested > 0 ? requested : 1;
    } else {
        (void)requested;
        return 1;
    }
#endif
}

// The batch scheduling rule, written once for the two loops that use it.
//
// The BP-fronted batch loops (`BpDecoder`, `BpOsdDecoder`) deal their shots
// with `schedule(dynamic, 16)`; every other family's loop is `schedule(static)`
// and stays that way. A BP shot stops the moment its syndrome clears, so
// per-shot cost is heavy-tailed and which shots are expensive is not knowable
// before decoding: a contiguous static block therefore waits on whichever
// block drew the stragglers, and the finished workers spin at the region
// barrier. Re-dealing in 16-shot chunks removes that wait.
//
// The rule is conditional, because re-dealing has a price and is not always
// possible: the cursor is shared, so it costs one contended update per chunk,
// and a batch smaller than `16 * workers` has fewer chunks than workers and
// leaves workers with nothing. The clause is therefore taken only once a
// worker has `kMinChunksPerWorker` = 8 chunks to be re-dealt;
// below it the loop keeps the
// `static` clause. One worker is never imbalanced against itself, so it is
// excluded too.
inline constexpr int kBatchDynamicChunk = 16;
inline constexpr int kMinChunksPerWorker = 8;

inline bool deal_shots_dynamically(std::size_t shots, int workers) noexcept {
    if (workers < 2) {
        return false;
    }
    const std::size_t floor_shots =
        static_cast<std::size_t>(workers) *
        static_cast<std::size_t>(kBatchDynamicChunk) *
        static_cast<std::size_t>(kMinChunksPerWorker);
    return shots >= floor_shots;
}

// Open a worker team only when there is actual parallel work to expose.  An
// OpenMP `parallel num_threads(1)` construct still increments
// omp_get_level(); inside an outer team that is a nested region even though
// its width is one.  The shared resolver above returns one in
// that situation, and these execution helpers complete the contract by
// calling the body directly at the caller's existing nesting level. A real
// team keeps the leader on its OpenMP place (runtime::LeaderPlaceGuard).
//
// The team's places. Where the OpenMP places list SMT siblings side by side
// and the team fits on distinct cores (runtime::TeamCorePlacement::spreads),
// a team opens with `proc_bind(spread)`, as the batch-one member teams do: a
// close-bound team of half the places would run on half the cores. Elsewhere
// it opens with the bind-var. Placement only: `team_body` runs on every team
// thread, and its orphaned worksharing constructs keep their schedules.
#ifdef _OPENMP
template <typename TeamBody>
inline void open_worker_team(int workers, TeamBody&& team_body) {
    const bool spread = runtime::TeamCorePlacement::spreads(workers);
    const runtime::LeaderPlaceGuard leader(workers, spread);
    if (spread) {
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(workers)) proc_bind(spread)
        team_body();
    } else {
#pragma omp parallel num_threads(::ldpc::runtime::openmp_team(workers))
        team_body();
    }
}
#endif

template <typename Body>
inline void run_worker_team(int workers, Body&& body) {
#ifdef _OPENMP
    if (workers > 1) {
        open_worker_team(workers, [&] { body(omp_get_thread_num()); });
        return;
    }
#else
    (void) workers;
#endif
    body(0);
}

template <typename Body>
inline void run_static_shots(int shots, int workers, Body&& body) {
#ifdef _OPENMP
    if (workers > 1) {
        open_worker_team(workers, [&] {
#pragma omp for schedule(static)
            for (int shot = 0; shot < shots; ++shot) {
                body(shot, omp_get_thread_num());
            }
        });
        return;
    }
#else
    (void) workers;
#endif
    for (int shot = 0; shot < shots; ++shot) {
        body(shot, 0);
    }
}

// The BP-fronted twin preserves the established dynamic-vs-static selection
// above when a real team is opened, and uses the same direct serial path for a
// one-worker call.
template <typename Body>
inline void run_bp_shots(int shots,
                         std::size_t shot_count,
                         int workers,
                         Body&& body) {
#ifdef _OPENMP
    if (workers > 1) {
        const bool dynamic = deal_shots_dynamically(shot_count, workers);
        open_worker_team(workers, [&] {
            if (dynamic) {
#pragma omp for schedule(dynamic, kBatchDynamicChunk)
                for (int shot = 0; shot < shots; ++shot) {
                    body(shot, omp_get_thread_num());
                }
            } else {
#pragma omp for schedule(static)
                for (int shot = 0; shot < shots; ++shot) {
                    body(shot, omp_get_thread_num());
                }
            }
        });
        return;
    }
#else
    (void) shot_count;
    (void) workers;
#endif
    for (int shot = 0; shot < shots; ++shot) {
        body(shot, 0);
    }
}

inline void reject_outer_alias(
    const std::vector<std::vector<uint8_t>>& syndromes,
    const std::vector<std::vector<uint8_t>>& output) {
    if (&syndromes == &output) {
        LDPC_THROW("batch input and output must not alias");
    }
}

inline void reject_row_alias(
    const std::vector<std::vector<uint8_t>>& rows,
    const std::vector<uint8_t>* output) {
    if (output == nullptr || rows.empty()) {
        return;
    }
    const auto* begin = rows.data();
    const auto* end = begin + rows.size();
    const std::less<const std::vector<uint8_t>*> less;
    if (!less(output, begin) && less(output, end)) {
        LDPC_THROW("batch containers must not alias");
    }
}

template <typename T>
inline void reject_same_output_alias(const std::vector<T>* first,
                                     const std::vector<T>* second) {
    if (first != nullptr && first == second) {
        LDPC_THROW("batch output containers must not alias");
    }
}

}  // namespace batch_detail

// The caller's bit-packed mirror of a batch's syndrome rows.
//
// This is the transport for `HorizontalBatchInputF32::syndromes_packed`,
// carried from a public batch entry point down to the cross-shot
// driver. The packed-mirror convention: row r of shot s is bit
// (r & 7) of byte (r >> 3), little-endian within the byte
// (numpy.packbits(bitorder="little") applied per shot), and `stride` is in
// bytes between shots and must be at least ceil(check_count / 8). Bits above
// check_count in the final byte, and any bytes between ceil(check_count / 8)
// and the stride, are unspecified and are read by nothing.
//
// It is a mirror. Every batch entry point still takes the
// unpacked rows and they stay authoritative: the scalar oracle reads
// them, so every parity run cross-checks the packed form.
// A caller that supplies both promises they describe the same syndromes;
// nothing in the library derives one from the other:
// the callers this exists for (Sinter's b8 shot buffers) already hold the
// packed bits and would otherwise pay a pack.
//
// `rows == nullptr` means "not supplied" and is the normal case: the byte path
// then runs.
struct PackedSyndromeRows {
    const uint8_t* rows = nullptr;
    size_t stride = 0;
};

}  // namespace ldpc

#endif  // LDPC_DECODERS_CORE_BATCH_TYPES_HPP
