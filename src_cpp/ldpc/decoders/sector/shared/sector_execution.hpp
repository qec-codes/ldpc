// sector_execution.hpp
//
// How a batch of sector passing is laid out: whether it runs as tiles, vectors with one shot a lane, or as whole shots,
// when a tile gives its shots up, and how many tasks a chunk holds. The CPU and the CUDA decoders both ask here.
//
// - A rule here may change the time of a call, never its output: every layout decodes each shot alone.
// - Every product of sizes is checked for overflow.
// - The constants come from measurements, which the comments beside them name. Change one only with a new measurement.
//
// Add a new rule about layout or admission here.

#ifndef LDPC_DECODERS_SECTOR_SHARED_SECTOR_EXECUTION_HPP
#define LDPC_DECODERS_SECTOR_SHARED_SECTOR_EXECUTION_HPP
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ldpc::sector_detail {
inline bool sector_uses_ordered_prefix(int paths, bool stop_at_first_valid_path) noexcept {
    return stop_at_first_valid_path && paths > 1;
}
// The largest shots in [lo, hi] a monotone fits() admits (true up to some bound, false
// above it), or lo when even lo does not fit: the caller's floor wins over the price.
template <class Fits>
std::size_t largest_fitting(std::size_t lo, std::size_t hi, Fits&& fits) {
    if (hi <= lo || !fits(lo)) return lo;
    while (lo < hi) {
        const auto middle = hi - (hi - lo) / 2;
        if (fits(middle)) lo = middle;
        else hi = middle - 1;
    }
    return lo;
}
// A positive lane width covers the final partial tile. The loop index and BatchShotFailure
// both use signed 64-bit positions, independently of the int number of workers.
inline std::int64_t sector_tile_count(std::size_t shots, std::size_t width) {
    if (!width) throw std::invalid_argument("sector: a tile needs a positive width");
    const auto tiles = shots / width + (shots % width != 0);
    if (tiles > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
        throw std::invalid_argument("sector: batch tile count exceeds the signed 64-bit index range");
    return static_cast<std::int64_t>(tiles);
}

// The tile rule of a CPU batch, fixed per call (SectorDecoder::batch_lanes): a tile set runs while its bytes are at most
// `share` of the cache its worker can count on (runtime::worker_cache_bytes). Past it the workers stream the state from
// slower memory, and fewer lanes or whole shots run faster. The bytes are the whole workspace (priced_workspace_bytes),
// whose rounds touch part of it, so somewhat more than the cache still runs from it, and more in int8. No cache (0) is no
// bound. Which set runs changes no output: every set decodes each shot alone.
inline constexpr double kWorkspaceShare = 2.4, kInt8WorkspaceShare = 6.5;
inline bool tiles_fit(std::size_t workspace_bytes, std::size_t cache_bytes, double share) noexcept {
    return cache_bytes == 0 || static_cast<double>(workspace_bytes) <= share * static_cast<double>(cache_bytes);
}
// The same rule in layered int16, where a whole shot fills the vectors with rows of its own (SectorDecoder::node_visits)
// and the paths of a batch differ in what they save: the bytes one round of a tile touches (round_bytes) fit in the
// core's L2 and kRoundL3Share of the worker's part of the L3, which also holds the shots, the model and the saved rows.
// `cache_bytes` counts the L2 twice beside that part.
inline constexpr double kRoundL3Share = 0.62;
inline bool rounds_fit(std::size_t round_bytes, std::size_t l2_bytes, std::size_t cache_bytes) noexcept {
    const double l2 = static_cast<double>(l2_bytes), l3 = static_cast<double>(cache_bytes) - 2.0 * l2;
    return cache_bytes == 0 || static_cast<double>(round_bytes) <= l2 + kRoundL3Share * l3;
}
// The part of its detectors a shot fires (SectorModel::fired_fraction) below which a tile that fills half of each vector,
// eight int16 lanes on AVX2, has to fit in its core's own L2 (SectorDecoder::whole_shots_lead). A whole shot fills those
// vectors with rows of its own. Where shots fire more, their paths run longer and the tiles keep the bound above. Measured
// on superdense, surface and bivariate bicycle circuits at 1 to 20 threads: on a Core Ultra 7 265KF whole
// shots are 1.14 times faster on average with the default options (1.01 to 1.28), and more with other options. The cost
// is on a Ryzen 9 9950X held to AVX2: surface batches at 1e-3 gain there too, some of the others are 3 to 8 % slower.
// Wider tiles have to fit there at any noise, and hosts that deal whole int16 shots never read it.
inline constexpr double kSparseFiredFraction = 0.07;
// Whether `shots` fill the tiles of a team of `workers`, `lanes` shots a tile: `tiles` of them for each worker, or three
// quarters of a tile for one worker alone. A tile costs as much with empty lanes as with full ones, and a team with
// fewer tiles waits for the longest while its other workers stand idle. One tile each is enough where whole shots leave
// the lanes empty (SectorDecoder::column_batch).
inline bool tiles_staffed(std::size_t shots, int lanes, int workers, int tiles = 2) noexcept {
    const auto quarters = static_cast<std::size_t>(lanes) * static_cast<std::size_t>(workers < 2 ? 3 : 4 * tiles * workers);
    return shots >= quarters / 4U;
}
// Whether a batch of `tiles`, `lanes` shots each, runs the two rounds of the unique-optimum exit: six tiles for each worker. A
// team waits for its longest tile once a round, and the second round holds about half the shots or fewer.
inline bool tiles_run_twice(std::int64_t tiles, int lanes, int workers) noexcept {
    return lanes > 1 && tiles >= 6 * static_cast<std::int64_t>(workers);
}
// Whether the `live` lanes the unique-optimum exit leaves in a tile of `lanes` at a checkpoint of its first path leave the
// tile there, to fill tiles with the lanes of other tiles: with an eighth of the lanes idle. The part of the path they ran
// is run again, less than one path of the several each idle lane costs.
inline bool tile_leaves(int live, int lanes) noexcept { return 8 * live <= 7 * lanes; }
// Whether `shots` that left their tiles fill enough lanes of new ones: three quarters of a tile a worker.
inline bool tiles_refilled(std::size_t shots, int lanes, int workers) noexcept {
    return 4U * shots >= 3U * static_cast<std::size_t>(lanes) * static_cast<std::size_t>(workers);
}
// Whether the `live` lanes a path's first checkpoint leaves in a tile of `lanes` run that path again as whole shots: up to a
// quarter of the lanes. The visits after that checkpoint cost the tile about as much for one lane as for all of them.
inline bool lanes_finish_whole(int live, int lanes) noexcept { return 4 * live <= lanes; }
struct SectorExecutionShape {
    std::size_t shots = 0, chunk_capacity = 0, full_chunks = 0, tail_shots = 0;
    std::size_t tasks_per_shot = 0, full_chunk_tasks = 0, tail_tasks = 0;
};
// Prices the final partial chunk literally. These are admission task
// counts: early convergence and repairs remain data dependent.
inline SectorExecutionShape resolve_sector_execution(std::size_t shots, std::size_t capacity, int paths,
                                                     bool ordered_prefix) {
    if (paths < 1) throw std::invalid_argument("sector: paths must be positive");
    const auto tasks = ordered_prefix ? std::size_t{1} : std::size_t(paths);
    if (!capacity) capacity = shots ? shots : 1;
    if (capacity > std::numeric_limits<std::size_t>::max() / tasks)
        throw std::invalid_argument("sector: execution task count overflows");
    const auto full = shots / capacity, tail = shots % capacity;
    return {shots, capacity, full, tail, tasks, full ? capacity * tasks : 0, tail * tasks};
}
} // namespace ldpc::sector_detail

#endif  // LDPC_DECODERS_SECTOR_SHARED_SECTOR_EXECUTION_HPP
