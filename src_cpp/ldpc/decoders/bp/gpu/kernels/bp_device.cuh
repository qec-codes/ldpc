// gpu/kernels/bp_device.cuh
//
// The device side of floating-point BP: barriers and votes of a shot, the row
// summaries, the updates of rows and columns, and the rounds of the schedules.
// The BP and ensemble kernels are built from these. bp_fixed_device.cuh holds
// the integer rounds.
//
// The vertical min-sum rounds here and in bp_fixed_device.cuh, which keep a
// summary a row and rescan a row whose minimum has gone, serve the vertical
// members of the ensembles alone. A BP decoder's vertical and flooding min-sum
// rounds are those of bp_vertical_device.cuh and bp_flooding_device.cuh.
//
// A wave holds complete node updates that commute. The order of dependent
// waves, and the order of the floating-point operations of one node, must stay
// as they are.
//
// Two host-side pieces are here as well: the admission of the vertical rescan
// queue (bp_resident_blocks, bp_queue_admission) and the launch shape of
// clustered shots (ClusterLaunch, widest_block).

#pragma once
#include <cooperative_groups.h>
#include <cuda/atomic>
#include <cuda_runtime.h>

#include <algorithm>
#include <type_traits>

#include "../../shared/bp_enums.hpp"
#include "../../shared/bp_numerics.hpp"
#include "../../shared/bp_row_cache.hpp"
#include "../../../core/gpu/cluster.cuh"
#include "../../../core/gpu/device_types.hpp"
#include "../../../core/gpu/runtime.hpp"
namespace ldpc::gpu {
__device__ inline void bp_barrier(int width) {
    if (width == 32)
        __syncwarp();
    else if (width == int(blockDim.x))
        __syncthreads();
    else if (width >= 1024)
        // A block holds at most 1,024 threads, so a wider join, or one as wide
        // that is not the block's own, is a thread-block cluster's: one shot on
        // several blocks (decode_shot). Its release/acquire orders a wave's
        // global writes before the next wave's reads in every block.
        shot_cluster().sync();
    else {
        // Independent ensemble groups may traverse different wave counts.
        // Unaligned named barriers isolate each group; CTA joins use ID zero.
        const int barrier = int(threadIdx.x) / width + 1;
        asm volatile("barrier.sync %0, %1;" :: "r"(barrier), "r"(width) : "memory");
    }
}
// A shot on a thread-block cluster (Clustered: a cluster a shot, one block otherwise):
// this block's rank among the shot's blocks and their count. The blocks share
// the shot's lanes (lane rank * blockDim.x + threadIdx.x of blocks * blockDim.x)
// and a join that wide spans the cluster (bp_barrier).
template <bool Clustered>
__device__ __forceinline__ void bp_cluster_shape(int& rank, int& blocks) {
    rank = 0;
    blocks = 1;
    if constexpr (Clustered) {
        rank = int(shot_cluster().block_rank());
        blocks = int(shot_cluster().num_blocks());
    }
}
// Whether any thread of the shot holds `value`. A clustered shot's blocks
// exchange their blocks' answers through shared memory. At least one cluster
// barrier (every round ends on one) separates a check's reads from the next
// check's writes; the caller joins the cluster (bp_shot_leave) before any
// block exits.
template <bool Clustered>
__device__ __forceinline__ bool bp_shot_any(bool value) {
    const bool block = __syncthreads_or(value) != 0;
    if constexpr (Clustered) {
        __shared__ int any;
        const auto cluster = shot_cluster();
        if (threadIdx.x == 0) any = block;
        cluster.sync();
        const int rank = int(threadIdx.x & 31);
        return __any_sync(0xffffffffu, rank < int(cluster.num_blocks()) &&
                                            *cluster.map_shared_rank(&any, rank)) != 0;
    }
    return block;
}
// No block of a clustered shot exits while another may still read its shared
// answer (bp_shot_any).
template <bool Clustered>
__device__ __forceinline__ void bp_shot_leave() {
    if constexpr (Clustered) shot_cluster().sync();
}
// Check parity words in shared memory, one bit a check: column c flips the bits
// of every check on it, twice for a repeated entry, which cancels as it does
// in the full parity walk. Columns updated together may share a check, so the
// flips are atomic.
template <class T>
__device__ __forceinline__ void bp_flip_checks(const BpDevicePlan<T>& p, unsigned* words, int c) {
    for (int idx = p.csc_ptr[c]; idx < p.csc_ptr[c + 1]; ++idx)
        atomicXor(words + (p.csc_ind[idx] >> 5), 1u << (p.csc_ind[idx] & 31));
}
// The folded check (Fold: an ensemble member's round, update_member): words
// seeded with the target before the round, into which its hard scan flips the
// checks of every column whose strict hard bit is 1, so after the scan's
// barrier a word is nonzero iff the hard bits miss the target; no row is
// walked. They are the CTA's static array, which holds kBpFoldWords x 32
// checks; its address is a constant, so no register carries it through the round.
inline constexpr int kBpFoldWords = 64;
__device__ __forceinline__ unsigned* bp_fold_words() {
    __shared__ unsigned words[kBpFoldWords];
    return words;
}
// The LLR bounds (bp/shared/bp_numerics.hpp) on the floating rounds: a prior
// clips at bp::prior_bound where a round or a publisher (the zero-syndrome
// route, the SECS row) reads it, and a row's two minima at
// the message bound (in a serial-vertical column, the row-summary magnitude
// each message is formed from), so the configured clamp stays the kernel's own
// operand; posteriors and bit-to-check values stay unclipped. The GPU rounds
// take the column-degree bound d = INT_MAX, which every plan meets, so the
// message bound is a compile-time constant, an immediate operand of each clip
// (about 2e28 at f32: above the messages of an ordinary decode, and the point
// at which huge priors clip). An integer state saturates in its fixed-point
// rounds instead.
template <class T>
__device__ __forceinline__ T bp_prior(const BpDevicePlan<T>& p, int c) {
    if constexpr (std::is_floating_point_v<T>)
        return bp::saturate_llr(p.prior[c], bp::prior_bound<T>());
    else
        return p.prior[c];
}
template <class T>
__device__ __forceinline__ T bp_clip_minimum(T magnitude) {
    constexpr T bound = bp::message_bound<T>(std::numeric_limits<int>::max());
    return bp::clip_minimum(magnitude, bound);
}
// A tracked iteration (the direct f32 horizontal min-sum entry on a busy order)
// keeps the words across the round: a posterior write that moves the strict
// sign (`v <= 0`) flips its column's checks.
template <bool Tracked, class T>
__device__ void bp_add_posterior(const BpDevicePlan<T>& p, T* posterior, int c, T delta, unsigned* words) {
    if constexpr (Tracked) {
        const T before = posterior[c], after = before + delta;
        posterior[c] = after;
        if (words && bp::negative_sign(before) != bp::negative_sign(after)) bp_flip_checks(p, words, c);
    } else
        posterior[c] += delta;
}
// A warp's XOR of `value`, every lane of the warp calling: one REDUX.
__device__ __forceinline__ unsigned bp_warp_xor(unsigned value) {
    return __reduce_xor_sync(0xffffffffu, value);
}
// Graphs averaging more than 32 edges a check rebuild row caches a warp a row:
// their in-thread rescans walk long rows one load at a time. Sparser codes
// keep the in-thread build and rescan.
LDPC_HOST_DEVICE constexpr bool bp_refresh_deferred(long long e, long long m) { return e > 32LL * m; }
// The wave context a vertical member of an ensemble carries through
// its rounds (null: the plain round). `rows` and the three `counts` are the
// shared queue of rows whose cache a wave's updates could not repair in place;
// the wave's pushes take counts[clock % 3] (bp_update_summary) and a warp a row
// rebuilds them after the wave's join (bp_wave_close). `bound` is the shot's
// device-scoped round bound (null: none) and `seen` its two shared slots, a
// clustered member's rank 0's. `clock` (waves since the run began), `round`
// (the shot round under way) and `left` are per-thread copies every lane
// advances alike; `loaded` is lane 0's bound read, from the wave's open to its
// join. A context of capacity 0 queues nothing and carries the bound check
// alone.
struct BpWaveContext {
    int* rows{};
    int* counts{};
    int capacity{};
    int clock{};
    int* bound{};
    int* seen{};
    int round{};
    int loaded{};
    bool left{};
};
// A queue of `capacity` rows and its three counters, 16-byte aligned (0: none).
LDPC_HOST_DEVICE constexpr std::size_t bp_queue_bytes(int capacity) {
    return capacity > 0 ? (static_cast<std::size_t>(capacity + 3) * sizeof(int) + 15) / 16 * 16 : 0;
}
// The queue's admission (host, cold). bp_resident_blocks: blocks per
// multiprocessor of `kernel` at `width` threads with `bytes` of dynamic shared
// memory, or 0 when it cannot launch (above its thread or dynamic limit) or a
// query fails. It raises the kernel's dynamic limit to the device's opt-in
// bound `optin` when `bytes` needs it, so a launch the query admits can run.
// bp_queue_admission: the largest capacity, at most `rows`, whose queue bytes
// `fits` accepts (-1: not even none); `fits` accepts fewer bytes whenever it
// accepts more.
inline int bp_resident_blocks(const void* kernel, int width, std::size_t bytes, int optin) {
    cudaFuncAttributes attributes{};
    int blocks = 0;
    if (cudaFuncGetAttributes(&attributes, kernel) != cudaSuccess || width > attributes.maxThreadsPerBlock ||
        attributes.sharedSizeBytes + bytes > static_cast<std::size_t>(optin) ||
        (needs_dynamic_shared_optin(bytes, attributes) &&
         cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              optin - static_cast<int>(attributes.sharedSizeBytes)) != cudaSuccess) ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, width, bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return blocks;
}
template <class Fits>
int bp_queue_admission(int rows, Fits&& fits) {
    if (!fits(std::size_t(0))) return -1;
    int capacity = 0;
    for (int step = 1 << 30; step; step >>= 1)
        if (rows - capacity >= step && fits(bp_queue_bytes(capacity + step))) capacity += step;
    return capacity;
}
// A clustered shot's blocks are this wide: two or more make every join at
// least 1,024 threads wide, which bp_barrier takes for the cluster's.
inline constexpr int kBpClusterBlockThreads = 512;
static_assert(2 * kBpClusterBlockThreads >= 1024);
// `groups` clusters (a shot or a member each) of `blocks` blocks of
// kBpClusterBlockThreads.
struct ClusterLaunch {
    cudaLaunchAttribute attribute{};
    cudaLaunchConfig_t config{};
    ClusterLaunch(int blocks, std::size_t groups, cudaStream_t stream) {
        attribute.id = cudaLaunchAttributeClusterDimension;
        attribute.val.clusterDim = {unsigned(blocks), 1, 1};
        config.gridDim = dim3(unsigned(groups * std::size_t(blocks)));
        config.blockDim = dim3(unsigned(kBpClusterBlockThreads));
        config.stream = stream;
        config.attrs = &attribute;
        config.numAttrs = 1;
    }
    ClusterLaunch(const ClusterLaunch&) = delete;  // config points at attribute
};
// The widest power-of-two block, at most 1,024 threads, a kernel of these
// attributes holds.
inline int widest_block(const cudaFuncAttributes& attributes) {
    int threads = 32;
    while (threads * 2 <= std::min(attributes.maxThreadsPerBlock, 1024)) threads *= 2;
    return threads;
}
// The integer row-cache update: update_row_summary_min3's steps, in its order,
// on the same numbers in 32-bit registers (an emptied slot keeps the format's
// maximum), so the summary's fields are read and stored once. Its caller has
// excluded an unchanged value and a nonzero sign reversal.
template <class T>
LDPC_HOST_DEVICE bool bp_update_minima(bp::RowSummary<T>& summary, int edge, int old_value, int new_value) {
    if ((old_value <= 0) != (new_value <= 0)) summary.sign_parity = !summary.sign_parity;
    const int known = summary.known;
    if (known < 2) return true;
    constexpr int empty = std::numeric_limits<T>::max();
    const int abs_new = new_value < 0 ? -new_value : new_value;
    int a0 = summary.min1_abs, a1 = summary.min2_abs, a2 = summary.min3_abs;
    int e0 = summary.min1_edge, e1 = summary.min2_edge, e2 = summary.min3_edge;
    const bool at_three = known == 3;
    const bool fits = at_three ? bp::row_cache_key_less(abs_new, edge, a2, e2)
                               : bp::row_cache_key_less(abs_new, edge, a1, e1);
    int length = known;
    if (edge == e0) {
        a0 = a1; e0 = e1; a1 = a2; e1 = e2; a2 = empty; e2 = -1; --length;
    } else if (edge == e1) {
        a1 = a2; e1 = e2; a2 = empty; e2 = -1; --length;
    } else if (at_three && edge == e2) {
        a2 = empty; e2 = -1; --length;
    } else if (!fits) {
        return false;
    }
    if (fits) {
        if (bp::row_cache_key_less(abs_new, edge, a0, e0)) {
            a2 = a1; e2 = e1; a1 = a0; e1 = e0; a0 = abs_new; e0 = edge;
        } else if (bp::row_cache_key_less(abs_new, edge, a1, e1)) {
            a2 = a1; e2 = e1; a1 = abs_new; e1 = edge;
        } else {
            a2 = abs_new; e2 = edge;
        }
        length = length < 3 ? length + 1 : 3;
    } else if (length < 2) {
        return true;
    }
    summary.min1_abs = static_cast<T>(a0);
    summary.min2_abs = static_cast<T>(a1);
    summary.min3_abs = static_cast<T>(a2);
    summary.min1_edge = e0;
    summary.min2_edge = e1;
    summary.min3_edge = e2;
    summary.known = length;
    return false;
}
template <class T, class P>
__device__ void bp_update_summary(const BpDevicePlan<P>& p, T* messages, bp::RowSummary<T>& summary,
                                  int r, int edge, T value, BpWaveContext* ctx = nullptr) {
    const T old = messages[edge];
    bool refresh = false;
    if (old == value) {
        if constexpr (std::is_floating_point_v<T>) {
            refresh = std::signbit(old) != std::signbit(value);
            // Equal numeric zeros can still change the cached magnitude payload.
            if (refresh) messages[edge] = value;
        }
    } else {
        messages[edge] = value;
        // A nonzero sign reversal preserves every magnitude/edge key, even
        // when only a shortened minima prefix is known. Zeros stay above.
        if (old == -value)
            summary.sign_parity = !summary.sign_parity;
        else if constexpr (std::is_integral_v<T>)
            refresh = bp_update_minima(summary, edge, old, value);
        else
            refresh = bp::update_row_summary_min3(summary, edge, old, value);
    }
    if (!refresh) return;
    // A wave updates a row once (its columns share no check), so a rescan queued
    // for the join and one made here read the same messages: one summary. A push
    // past the queue's capacity rescans here, reading an untagged row's
    // contiguous messages: shot slots (a tagged `r`, strided messages) never
    // reach it, their queue holding every push of a wave by admission.
    const int q = ctx && ctx->capacity ? atomicAdd(ctx->counts + ctx->clock % 3, 1) : 0;
    if (ctx && q < ctx->capacity)
        ctx->rows[q] = r;
    else
        bp::refresh_row_summary_minima_min3(summary, messages + p.csr_ptr[r],
                                            p.csr_ptr[r + 1] - p.csr_ptr[r], p.csr_ptr[r]);
}

// Merge minima under the shared magnitude/latest-edge order without changing
// the selected magnitude payload, including the sign of zero.
template <class T>
__device__ void bp_top3_insert(T* values, int* edges, T value, int edge) {
    if (edge < 0) return;
    for (int i = 0; i < 3; ++i) {
        if (bp::row_cache_key_less(value, edge, values[i], edges[i])) {
            const T old_value = values[i];
            const int old_edge = edges[i];
            values[i] = value;
            edges[i] = edge;
            value = old_value;
            edge = old_edge;
        }
    }
}
// Both inputs are sorted, sentinel-padded prefixes over disjoint edge sets.
// Selecting the next head three times needs three
// comparisons. Keep static indices so the
// compiler can retain the minima in registers, including signed-zero payloads.
template <class T>
__device__ void bp_top3_merge(T* values, int* edges, const T* other, const int* other_edges) {
    const bool other_first = bp::row_cache_key_less(other[0], other_edges[0], values[0], edges[0]);
    const T lead1 = other_first ? other[1] : values[1];
    const T lead2 = other_first ? other[2] : values[2];
    const T next0 = other_first ? values[0] : other[0];
    const T next1 = other_first ? values[1] : other[1];
    const int lead1_edge = other_first ? other_edges[1] : edges[1];
    const int lead2_edge = other_first ? other_edges[2] : edges[2];
    const int next0_edge = other_first ? edges[0] : other_edges[0];
    const int next1_edge = other_first ? edges[1] : other_edges[1];
    values[0] = other_first ? other[0] : values[0];
    edges[0] = other_first ? other_edges[0] : edges[0];
    const bool next_second = bp::row_cache_key_less(next0, next0_edge, lead1, lead1_edge);
    values[1] = next_second ? next0 : lead1;
    edges[1] = next_second ? next0_edge : lead1_edge;
    const T a = next_second ? lead1 : lead2, b = next_second ? next1 : next0;
    const int a_edge = next_second ? lead1_edge : lead2_edge;
    const int b_edge = next_second ? next1_edge : next0_edge;
    const bool b_third = bp::row_cache_key_less(b, b_edge, a, a_edge);
    values[2] = b_third ? b : a;
    edges[2] = b_third ? b_edge : a_edge;
}
// The warp's merge of its lanes' sorted top-three prefixes, every lane calling;
// lane 0 leaves with the row's three under the cache's key order.
template <class T>
__device__ void bp_warp_merge(T (&values)[3], int (&edges)[3], int edge_lane) {
    #pragma unroll 1
    for (int delta = 16; delta; delta /= 2) {
        T other_values[3];
        int other_edges[3];
        for (int i = 0; i < 3; ++i) {
            if constexpr (std::is_floating_point_v<T>)
                other_values[i] = __shfl_down_sync(0xffffffffu, values[i], delta);
            else
                other_values[i] = T(__shfl_down_sync(0xffffffffu, int(values[i]), delta));
            other_edges[i] = __shfl_down_sync(0xffffffffu, edges[i], delta);
        }
        if (edge_lane + delta < 32)
            bp_top3_merge(values, edges, other_values, other_edges);
    }
}
// The rebuilds rank an integer row's magnitudes as 32-bit keys: the same
// numbers (stored codes are symmetric, so |code| fits the format, and the empty
// sentinel stays the format's maximum), compared without narrowing; a summary
// stores them in its own type.
template <class T>
using BpMinimaKey = std::conditional_t<std::is_integral_v<T>, int, T>;
template <class T>
__device__ __forceinline__ BpMinimaKey<T> bp_minima_abs(T value) {
    if constexpr (std::is_integral_v<T>) return value < 0 ? -int(value) : int(value);
    else return bp::row_cache_abs(value);
}
// A row's minima prefix as build_row_summary_min3 sets it.
template <class T, class K>
__device__ void bp_store_minima(bp::RowSummary<T>& summary, const K (&values)[3], const int (&edges)[3]) {
    summary.min1_abs = static_cast<T>(values[0]);
    summary.min2_abs = static_cast<T>(values[1]);
    summary.min3_abs = static_cast<T>(values[2]);
    summary.min1_edge = edges[0];
    summary.min2_edge = edges[1];
    summary.min3_edge = edges[2];
    summary.known = edges[0] < 0 ? 0 : edges[1] < 0 ? 1 : edges[2] < 0 ? 2 : 3;
}
// The initial row caches. Above the gate a warp builds a row as its rescan
// does, the strict signs folded into sign_parity by one warp XOR; below it a
// thread a row. Both store what build_row_summary_min3(..., false) returns.
// Slots > 1 (shot slots): `slot`'s messages and rows interleave at
// x * Slots + slot and its cached edge ids are k * Slots + slot (same order
// within a slot); always a warp a row.
template <int Slots = 1, class T, class P>
__device__ void bp_build_summaries(const BpDevicePlan<P>& p, const T* messages,
                                   bp::RowSummary<T>* summaries, int lane, int width, int slot = 0) {
    if (Slots > 1 || bp_refresh_deferred(p.e, p.m)) {
        const int edge_lane = lane & 31;
        for (int r = lane / 32; r < p.m; r += width / 32) {
            const int first = p.csr_ptr[r], last = p.csr_ptr[r + 1];
            BpMinimaKey<T> values[3] = {std::numeric_limits<T>::max(), std::numeric_limits<T>::max(),
                                        std::numeric_limits<T>::max()};
            int edges[3] = {-1, -1, -1};
            unsigned negative = 0;
            for (int k = first + edge_lane; k < last; k += 32) {
                const int at = Slots == 1 ? k : k * Slots + slot;
                bp_top3_insert(values, edges, bp_minima_abs(messages[at]), at);
                negative ^= unsigned(bp::negative_sign(messages[at]));
            }
            bp_warp_merge(values, edges, edge_lane);
            negative = bp_warp_xor(negative);
            if (edge_lane == 0) {
                bp::RowSummary<T> summary;
                summary.sign_parity = negative != 0;
                summary.degree = last - first;
                bp_store_minima(summary, values, edges);
                summaries[Slots == 1 ? r : r * Slots + slot] = summary;
            }
        }
        return;
    }
    if constexpr (Slots == 1)
        for (int r = lane; r < p.m; r += width) {
            const int start = p.csr_ptr[r];
            auto summary =
                bp::build_row_summary_min3(messages + start, nullptr, p.csr_ptr[r + 1] - start, false);
            if (summary.min1_edge >= 0) summary.min1_edge += start;
            if (summary.min2_edge >= 0) summary.min2_edge += start;
            if (summary.min3_edge >= 0) summary.min3_edge += start;
            summaries[r] = summary;
        }
}
// Rebuilds the minima prefix of `count` queued rows, a warp a row; sign parity
// and degree stay with the update, which keeps them exact. The caller joins
// the queue's writers before and every reader of the rows after. Slots > 1:
// a queued tag is row * Slots + slot, read as bp_build_summaries strides.
template <int Slots = 1, class T, class P>
__device__ void bp_refresh_rows(const BpDevicePlan<P>& p, const T* messages, bp::RowSummary<T>* summaries,
                                const int* rows, int count, int lane, int width) {
    const int edge_lane = lane & 31;
    for (int q = lane / 32; q < count; q += width / 32) {
        const int tag = rows[q], row = tag / Slots, slot = tag % Slots;
        BpMinimaKey<T> values[3] = {std::numeric_limits<T>::max(), std::numeric_limits<T>::max(),
                                    std::numeric_limits<T>::max()};
        int edges[3] = {-1, -1, -1};
        for (int edge = p.csr_ptr[row] + edge_lane; edge < p.csr_ptr[row + 1]; edge += 32)
            bp_top3_insert(values, edges, bp_minima_abs(messages[edge * Slots + slot]), edge * Slots + slot);
        bp_warp_merge(values, edges, edge_lane);
        if (edge_lane == 0) bp_store_minima(summaries[tag], values, edges);
    }
}
// A round run with a context joins its waves here. bp_wave_open starts the next
// wave: the clock advances and lane 0 issues its read of the shot's bound, which
// bp_wave_join stores into the wave's slot just before the join, so the wave's
// work hides the read. After the join, bp_wave_close rebuilds the rows the wave
// queued and joins again when it queued any (every lane reads one count: no push
// follows the join), zeroes the counter the wave after next takes (its last
// reader passed this join), and reports whether the member leaves: the round
// under way lies beyond the bound read at the wave's start. Two slots, by the
// clock's parity: lane 0 rewrites one only after the next wave's join, which
// every reader of it has passed; with one, the next wave's write would race a
// slow warp's read. A clustered member's lane 0 is rank 0's thread 0 and its
// joins span the cluster, so every block reads the same slot. A member that
// leaves skips the round's hard scan, so its caller tests and records nothing
// for the round.
__device__ __forceinline__ void bp_wave_open(BpWaveContext* ctx, int lane) {
    if (!ctx) return;
    ++ctx->clock;
    if (ctx->bound && lane == 0)
        ctx->loaded =
            cuda::atomic_ref<int, cuda::thread_scope_device>(*ctx->bound).load(cuda::memory_order_relaxed);
}
__device__ __forceinline__ void bp_wave_join(BpWaveContext* ctx, int lane, int width) {
    if (ctx && ctx->bound && lane == 0) ctx->seen[ctx->clock & 1] = ctx->loaded;
    bp_barrier(width);
}
__device__ __forceinline__ bool bp_wave_left(BpWaveContext* ctx) {
    if (ctx && ctx->bound && ctx->round > ctx->seen[ctx->clock & 1]) ctx->left = true;
    return ctx && ctx->left;
}
template <int Slots = 1, class T, class P>
__device__ __forceinline__ bool bp_wave_close(const BpDevicePlan<P>& p, const T* messages,
                                              bp::RowSummary<T>* summaries, BpWaveContext* ctx, int lane,
                                              int width) {
    if (ctx && ctx->capacity) {
        const int pending = min(ctx->counts[ctx->clock % 3], ctx->capacity);
        if (lane == 0) ctx->counts[(ctx->clock + 2) % 3] = 0;
        if (pending) {
            bp_refresh_rows<Slots>(p, messages, summaries, ctx->rows, pending, lane, width);
            bp_barrier(width);
        }
    }
    return bp_wave_left(ctx);
}
// Which horizontal waves cooperate a warp (bp_row_lanes) on one row. On a graph
// averaging more than eight edges per check, every wave: a thread walking such
// a row alone reads its edges one uncoalesced load at a time, and a layered
// order's waves are whole colour classes of long rows (detector error models
// carry 40-240 edges a row), so a wide wave gains most. On a sparser graph,
// any wave the block's width/32 warps cover in at most rounds passes, so the
// warp route never walks a wave row by row where the thread route would have
// taken it in one. Both routes update a row with the same arithmetic and tie
// rule, so the route decides speed alone. The owner asks the same rule
// of its order's waves on the host (bp_horizontal_warp_rows).
constexpr int bp_horizontal_warp_rounds = 1;
LDPC_HOST_DEVICE constexpr bool bp_horizontal_warp_rows(long long e, long long m, int rows, int width) {
    return e > 8LL * m || rows <= bp_horizontal_warp_rounds * (width / 32);
}
template <class P>
__device__ bool bp_horizontal_warp_route(const BpDevicePlan<P>& p, int wave, int width) {
    return bp_horizontal_warp_rows(p.e, p.m, p.wave_begin[wave + 1] - p.wave_begin[wave], width);
}
// A busy order at `width`: every wave on the warp route (widest_rows bounds the
// widest wave) and the waves averaging a row a warp, so more warps take more
// rows. The launch-shape rules share it: the direct f32 entry's compressed store
// and check-parity words, the widest block for a small direct launch, and the
// ensembles' one-shot member block. The route rule never demotes a wave as a
// block widens, so an order busy at the configured width stays warp-routed.
LDPC_HOST_DEVICE constexpr bool bp_busy_order(long long e, long long m, int waves, int widest_rows, int width) {
    return bp_horizontal_warp_rows(e, m, widest_rows, width) && m >= static_cast<long long>(waves) * (width / 32);
}
constexpr int kBpColumnWindow = 9;
}  // namespace ldpc::gpu
#include "bp_fixed_device.cuh"
namespace ldpc::gpu {
// Floating: a direct entry compiled for the floating format alone; otherwise
// the plan's format is read at run time (the ensembles' mixed members).
// Compressed: the direct f32 horizontal min-sum entry's message store, still
// filled (+0 records and signs). No min-sum or product-sum per-edge message is
// filled: a call's first round reads each as +0 without loading it (bp_round's
// first_round); the ratio route sets its own to 1 (decode_shot).
template <class T, BpCheckUpdate Update, bool Floating = false, bool Compressed = false>
__device__ void bp_initialize(const BpDevicePlan<T>& p, BpDeviceState<T> s, int lane, int width,
                              BpCheckStore<T> store = {}) {
    if constexpr (Update == BpCheckUpdate::MinSum && !Floating) {
        if (p.message_bits != 0) {
            bp_fixed_initialize(p, s, lane, width);
            return;
        }
    }
    for (int c = lane; c < p.n; c += width) {
        s.posterior[c] = bp_prior(p, c);
        s.hard[c] = bp::hard_decision_from_llr(p.prior[c]);
    }
    if constexpr (Compressed) {
        // Every message starts at +0: both magnitudes +0, no argmin, no sign.
        for (int r = lane; r < p.m; r += width) store.rows[r] = {T(0), T(0), -1};
        const int words = static_cast<int>(bp_message_sign_words(p.m, p.e));
        for (int w = lane; w < words; w += width) store.signs[w] = 0u;
    } else {
        for (int k = lane; k < p.e; k += width) {
            if constexpr (Update == BpCheckUpdate::MinSum) {
                // Horizontal-only ensembles retain just posterior and c2b.
                if (s.b2c) s.b2c[k] = bp_prior(p, p.csr_ind[k]);
            } else {
                s.b2c[k] = bp_prior(p, p.csr_ind[k]);
            }
        }
    }
    bp_barrier(width);
    if constexpr (Update == BpCheckUpdate::MinSum) {
        if (s.row_summaries) bp_build_summaries(p, s.b2c, s.row_summaries, lane, width);
    }
    if constexpr (Update == BpCheckUpdate::ProductSum) {
        for (int r = lane; r < p.m; r += width) {
            T sum = 0;
            bool sign = false;
            for (int k = p.csr_ptr[r]; k < p.csr_ptr[r + 1]; ++k) {
                T phi = bp::product_sum_phi(std::fabs(s.b2c[k]));
                s.edge_phi[k] = phi;
                s.signs[k] = bp::negative_sign(s.b2c[k]);
                sum += phi;
                sign ^= s.signs[k] != 0;
            }
            s.phi_sums[r] = sum;
            s.row_signs[r] = sign;
        }
    }
    bp_barrier(width);
}
// The message a compressed row sent on edge k last time: its magnitude by the
// argmin rule, negated when the edge's sign bit is set. finish_signed_message
// negates an offset, normalised magnitude and clamps symmetrically, so this is
// the value that call returned, bit for bit, signed zeros and NaNs included.
template <class T>
__device__ T bp_held_message(const BpCheckMessages<T>& held, int k, bool negative) {
    const T magnitude = k == held.argmin ? held.argmin_magnitude : held.magnitude;
    return negative ? -magnitude : magnitude;
}
template <class T>
__device__ BpCheckMessages<T> bp_check_messages(const BpDevicePlan<T>& p, T min1, T argmin_magnitude,
                                                int argmin) {
    return {bp::finish_signed_message(min1, false, p.offset, p.normalization, p.clamp),
            bp::finish_signed_message(argmin_magnitude, false, p.offset, p.normalization, p.clamp),
            argmin};
}
// First: the call's first round, whose old messages are +0 and unread.
template <class T, BpSchedule Schedule, BpCheckUpdate Update, bool First = false>
__device__ void bp_row(const BpDevicePlan<T>& p, BpDeviceState<T> s, const unsigned char* syndrome,
                       int r) {
    constexpr bool serial = Schedule == BpSchedule::SerialHorizontalCheckwise;
    const int start = p.csr_ptr[r], end = p.csr_ptr[r + 1];
    T min1 = std::numeric_limits<T>::max(), min2 = min1, prefix = 1;
    int argmin = -1;
    bool parity = syndrome[r] != 0;
    for (int k = start; k < end; ++k) {
        const T value = serial ? s.posterior[p.csr_ind[k]] - (First ? T(0) : s.c2b[k]) : s.b2c[k];
        const T magnitude = std::fabs(value);
        const bool sign = serial ? bp::negative_sign(value) : bp::llr_is_nonpositive(value);
        s.signs[k] = sign;
        parity ^= sign;
        if constexpr (Update == BpCheckUpdate::MinSum) {
            if (magnitude <= min1) {
                min2 = min1;
                min1 = magnitude;
                argmin = k;
            } else if (magnitude <= min2)
                min2 = magnitude;
        } else {
            const T t = std::tanh(magnitude * T(0.5));
            s.temporary[k] = t;
            s.prefix[k] = prefix;
            prefix *= t;
        }
    }
    if constexpr (Update == BpCheckUpdate::MinSum) {
        min1 = bp_clip_minimum(min1);
        min2 = bp_clip_minimum(min2);
    }
    T suffix = 1;
    for (int i = 0; i < end - start; ++i) {
        const int k = Update == BpCheckUpdate::MinSum ? start + i : end - 1 - i;
        T mag;
        if constexpr (Update == BpCheckUpdate::MinSum)
            mag = k == argmin ? (end - start <= 1 ? bp::degree_one_min_sum_magnitude<T>() : min2)
                              : min1;
        else {
            mag = T(2) * std::atanh(bp::clamp_tanh_arg(s.prefix[k] * suffix));
            suffix *= s.temporary[k];
        }
        const T message = bp::finish_signed_message(mag, parity != (s.signs[k] != 0), p.offset,
                                                    p.normalization, p.clamp);
        if constexpr (serial) s.posterior[p.csr_ind[k]] += message - (First ? T(0) : s.c2b[k]);
        s.c2b[k] = message;
    }
}
// A min-sum column visits its edges twice: forward, each edge's message from its
// row summary, with the running posterior before it parked; backward, each
// edge's new b2c from its parked value and the suffix of the messages after it.
// A column of at most kBpColumnWindow edges holds its edges, rows, parked values
// and messages in registers between the two passes; a longer one parks them in
// device memory (temporary, c2b). Both run the same operations in the same
// order, so the window decides only the traffic: a column's edges are scattered
// across the per-edge arrays, and each parked access is a sector of its own.
// Admitted native-f32 all-vertical ensemble round, loop and refill entries
// select Window, and so do a mixed-axis cohort's loop and round entries at one
// correction candidate, whose horizontal members run their own round there;
// every other mixed-axis entry keeps the generic update so horizontal members
// do not pay its register cost. Admission requires every column to fit this
// window. The integer rounds carry their own window
// (bp_integer_vertical_column_window, bp_fixed_device.cuh) only in the ensemble
// instances an integer vertical cohort launches, so floating and
// horizontal-only entries keep their registers. BpDecoderGpu's vertical shots
// run bp_vertical_device.cuh's round.
// Other types and routes need separate resource and completed-call cost gates.
template <class T>
__device__ bool bp_vertical_column_window(const BpDevicePlan<T>& p, BpDeviceState<T> s,
                                          const unsigned char* syndrome, int c, BpWaveContext* ctx) {
    const int start = p.csc_ptr[c], degree = p.csc_ptr[c + 1] - start;
    if (degree > kBpColumnWindow) return false;
    int edge[kBpColumnWindow], row[kBpColumnWindow];
    T parked[kBpColumnWindow], message[kBpColumnWindow];
    T posterior = bp_prior(p, c);
#pragma unroll
    for (int i = 0; i < kBpColumnWindow; ++i) {
        if (i < degree) {
            const int k = p.csc_edge[start + i], r = p.csc_ind[start + i];
            edge[i] = k;
            row[i] = r;
            const auto summary = s.row_summaries[r];
            T magnitude = k == summary.min1_edge ? summary.min2_abs : summary.min1_abs;
            if (summary.degree <= 1) magnitude = bp::degree_one_min_sum_magnitude<T>();
            magnitude = bp_clip_minimum(magnitude);
            const T incoming = s.b2c[k];
            const bool negative = (summary.sign_parity != bp::negative_sign(incoming)) != (syndrome[r] != 0);
            parked[i] = posterior == incoming ? incoming : posterior;
            message[i] = bp::finish_signed_message(magnitude, negative, p.offset, p.normalization, p.clamp);
            posterior += message[i];
        }
    }
    s.posterior[c] = posterior;
    T suffix = 0;
#pragma unroll
    for (int i = kBpColumnWindow - 1; i >= 0; --i) {
        if (i < degree) {
            const T v = parked[i] + suffix;
            bp_update_summary(p, s.b2c, s.row_summaries[row[i]], row[i], edge[i], v == parked[i] ? parked[i] : v,
                              ctx);
            suffix += message[i];
        }
    }
    return true;
}
template <class T, BpCheckUpdate Update, bool Window = false>
__device__ void bp_vertical_column(const BpDevicePlan<T>& p, BpDeviceState<T> s,
                                   const unsigned char* syndrome, int c, BpWaveContext* ctx = nullptr) {
    if constexpr (Window && Update == BpCheckUpdate::MinSum)
        if (bp_vertical_column_window(p, s, syndrome, c, ctx)) return;
    const int start = p.csc_ptr[c], end = p.csc_ptr[c + 1];
    T posterior = bp_prior(p, c);
    for (int idx = start; idx < end; ++idx) {
        const int k = p.csc_edge[idx], r = p.csc_ind[idx];
        T magnitude;
        bool negative;
        if constexpr (Update == BpCheckUpdate::MinSum) {
            const auto summary = s.row_summaries[r];
            magnitude = k == summary.min1_edge ? summary.min2_abs : summary.min1_abs;
            if (summary.degree <= 1) magnitude = bp::degree_one_min_sum_magnitude<T>();
            magnitude = bp_clip_minimum(magnitude);
            negative = (summary.sign_parity != bp::negative_sign(s.b2c[k])) != (syndrome[r] != 0);
            s.temporary[k] = posterior == s.b2c[k] ? s.b2c[k] : posterior;
        } else {
            T rest = s.phi_sums[r] - s.edge_phi[k];
            if (rest < T(0)) rest = T(0);
            const bool sign = (s.row_signs[r] != 0) != (s.signs[k] != 0);
            magnitude = bp::product_sum_phi_inverse(rest);
            negative = sign != (syndrome[r] != 0);
            const T phi = bp::product_sum_phi(std::fabs(posterior));
            s.edge_phi[k] = phi;
            s.signs[k] = bp::negative_sign(posterior);
            s.phi_sums[r] = rest + phi;
            s.row_signs[r] = sign != (s.signs[k] != 0);
            s.b2c[k] = posterior;
        }
        const T message =
            bp::finish_signed_message(magnitude, negative, p.offset, p.normalization, p.clamp);
        s.c2b[k] = message;
        posterior += message;
    }
    s.posterior[c] = posterior;
    T suffix = 0;
    for (int idx = end - 1; idx >= start; --idx) {
        const int k = p.csc_edge[idx];
        if constexpr (Update == BpCheckUpdate::MinSum) {
            const T parked = s.temporary[k], v = parked + suffix;
            const int r = p.csc_ind[idx];
            bp_update_summary(p, s.b2c, s.row_summaries[r], r, k, v == parked ? parked : v, ctx);
        } else {
            const int r = p.csc_ind[idx];
            T rest = s.phi_sums[r] - s.edge_phi[k];
            if (rest < T(0)) rest = T(0);
            const bool sign = (s.row_signs[r] != 0) != (s.signs[k] != 0);
            const T v = s.b2c[k] + suffix, phi = bp::product_sum_phi(std::fabs(v));
            s.edge_phi[k] = phi;
            s.signs[k] = bp::negative_sign(v);
            s.phi_sums[r] = rest + phi;
            s.row_signs[r] = sign != (s.signs[k] != 0);
            s.b2c[k] = v;
        }
        suffix += s.c2b[k];
    }
}
// A compressed row (the direct f32 entry) on its warp: it reads its previous
// messages off its record and sign words and publishes its new sign bits by
// warp ballot; the arithmetic is the per-edge row's below.
template <class T, bool Tracked = false>
__device__ void bp_compressed_warp_row(const BpDevicePlan<T>& p, BpDeviceState<T> s, BpCheckStore<T> store,
                                       const unsigned char* syndrome, int r, int edge_lane,
                                       unsigned* words = nullptr) {
    static_assert(std::is_same_v<T, float>);
    const int first = p.csr_ptr[r], last = p.csr_ptr[r + 1];
    // Pass t of a lane reads bit edge_lane of the row's sign word t.
    const auto held = store.rows[r];
    unsigned* held_signs = store.signs + (first >> 5) + r;
    const auto previous = [&](int k, int t) {
        return bp_held_message(held, k, (held_signs[t] >> edge_lane) & 1u);
    };
    T min1 = std::numeric_limits<T>::max(), min2 = min1;
    int argmin = -1, parity = 0;
    for (int k = first + edge_lane, t = 0; k < last; k += 32, ++t) {
        const T incoming = s.posterior[p.csr_ind[k]] - previous(k, t);
        const T magnitude = std::fabs(incoming);
        parity ^= bp::negative_sign(incoming);
        if (magnitude <= min1) {
            min2 = min1;
            min1 = magnitude;
            argmin = k;
        } else if (magnitude <= min2)
            min2 = magnitude;
    }
    // The fold admits only nonnegative finite magnitudes, whose float bits have
    // the same signed-integer order: the row's reduction is the integer one.
    int first_bits = __float_as_int(min1), second_bits = __float_as_int(min2);
    bp_integer_warp_reduce(first_bits, second_bits, argmin, parity);
    min1 = bp_clip_minimum(__int_as_float(first_bits));
    min2 = bp_clip_minimum(__int_as_float(second_bits));
    parity ^= syndrome[r] != 0;
    const T argmin_magnitude = last - first <= 1 ? bp::degree_one_min_sum_magnitude<T>() : min2;
    // Every lane walks the same number of passes, so a pass's new sign bits are
    // one ballot, stored after every lane has read the old word.
    for (int base = first, t = 0; base < last; base += 32, ++t) {
        const int k = base + edge_lane;
        bool negative = false;
        if (k < last) {
            const int c = p.csr_ind[k];
            const T old = previous(k, t), incoming = s.posterior[c] - old;
            negative = bool(parity) != bp::negative_sign(incoming);
            const T message = bp::finish_signed_message(k == argmin ? argmin_magnitude : min1, negative,
                                                        p.offset, p.normalization, p.clamp);
            bp_add_posterior<Tracked>(p, s.posterior, c, message - old, words);
        }
        const unsigned word = __ballot_sync(0xffffffffu, negative);
        if (edge_lane == 0) held_signs[t] = word;
    }
    if (edge_lane == 0) store.rows[r] = bp_check_messages(p, min1, argmin_magnitude, argmin);
}
// Edges cooperate inside a row when a wave has too few rows to fill a block.
// Minima/sign reductions reorder no additions: each posterior's single delta
// keeps the maintained arithmetic, including latest-edge minimum tie-break.
// A row's lanes: a whole warp, or half of one (two rows a warp) where the
// wave outnumbers the block's warps on a graph of at most 16 edges a check.
LDPC_HOST_DEVICE constexpr int bp_row_lanes(long long e, long long m, int rows, int width) {
    return rows > width / 32 && e <= 16LL * m ? 16 : 32;
}
template <class T, bool Tracked, bool First, int G>
__device__ void bp_horizontal_lane_rows(const BpDevicePlan<T>& p, BpDeviceState<T> s,
                                        const unsigned char* syndrome, int begin, int end, int lane,
                                        int width, unsigned* words) {
    const int edge_lane = lane & (G - 1), group = lane / G, groups = width / G;
    const unsigned mask = G == 32 ? 0xffffffffu : 0xffffu << (lane & 16);
    for (int j = begin + group; j < end; j += groups) {
        const int r = p.order[j], first = p.csr_ptr[r], last = p.csr_ptr[r + 1];
        T min1 = std::numeric_limits<T>::max(), min2 = min1;
        int argmin = -1, parity = 0;
        for (int k = first + edge_lane; k < last; k += G) {
            const T incoming = s.posterior[p.csr_ind[k]] - (First ? T(0) : s.c2b[k]);
            const T magnitude = std::fabs(incoming);
            parity ^= bp::negative_sign(incoming);
            if (magnitude <= min1) {
                min2 = min1;
                min1 = magnitude;
                argmin = k;
            } else if (magnitude <= min2)
                min2 = magnitude;
        }
        if constexpr (std::is_same_v<T, float>) {
            // The local fabs/comparison fold admits only nonnegative finite
            // magnitudes, whose float bits have the same signed-integer order.
            int first_bits = __float_as_int(min1), second_bits = __float_as_int(min2);
            bp_integer_warp_reduce(first_bits, second_bits, argmin, parity, mask);
            min1 = __int_as_float(first_bits);
            min2 = __int_as_float(second_bits);
        } else {
            for (int offset = G / 2; offset > 0; offset /= 2) {
                const T other1 = __shfl_down_sync(mask, min1, offset, G);
                const T other2 = __shfl_down_sync(mask, min2, offset, G);
                const int other_arg = __shfl_down_sync(mask, argmin, offset, G);
                const int other_parity = __shfl_down_sync(mask, parity, offset, G);
                if (edge_lane + offset < G) {
                    if (other1 < min1 || (other1 == min1 && other_arg > argmin)) {
                        min2 = min1 < other2 ? min1 : other2;
                        min1 = other1;
                        argmin = other_arg;
                    } else if (other1 < min2)
                        min2 = other1;
                    parity ^= other_parity;
                }
            }
            min1 = __shfl_sync(mask, min1, 0, G);
            min2 = __shfl_sync(mask, min2, 0, G);
            argmin = __shfl_sync(mask, argmin, 0, G);
            parity = __shfl_sync(mask, parity, 0, G);
        }
        parity ^= syndrome[r] != 0;
        min1 = bp_clip_minimum(min1);
        min2 = bp_clip_minimum(min2);
        for (int k = first + edge_lane; k < last; k += G) {
            const int c = p.csr_ind[k];
            const T old = First ? T(0) : s.c2b[k], incoming = s.posterior[c] - old;
            const T magnitude =
                k == argmin ? (last - first <= 1 ? bp::degree_one_min_sum_magnitude<T>() : min2)
                            : min1;
            const T message =
                bp::finish_signed_message(magnitude, bool(parity) != bp::negative_sign(incoming),
                                          p.offset, p.normalization, p.clamp);
            s.c2b[k] = message;
            bp_add_posterior<Tracked>(p, s.posterior, c, message - old, words);
        }
    }
}
template <class T, bool Tracked = false, bool First = false>
__device__ void bp_horizontal_warp_wave(const BpDevicePlan<T>& p, BpDeviceState<T> s,
                                        const unsigned char* syndrome, int begin, int end, int lane,
                                        int width, unsigned* words = nullptr) {
    // f32 only: a second inlined row body moves the f64 member kernels'
    // register allocation off their residency.
    if constexpr (std::is_same_v<T, float>)
        if (bp_row_lanes(p.e, p.m, end - begin, width) == 16) {
            bp_horizontal_lane_rows<T, Tracked, First, 16>(p, s, syndrome, begin, end, lane, width, words);
            return;
        }
    bp_horizontal_lane_rows<T, Tracked, First, 32>(p, s, syndrome, begin, end, lane, width, words);
}
// The paired wave (the ensembles' one-shot f32 member loop, Paired): a wave of
// fewer rows than the block has warps gives its heaviest rows a warp pair. Of
// R rows on W warps, S = min(R, W - R) rows (the first S of the wave in the
// paired order, p.order[m ...], which the owner appends to a horizontal min-sum
// order with each wave's rows heaviest first) take warps 2s and 2s + 1, each
// folding its half of the row's edges; the rest take a warp each. A row's
// minima, latest-edge argmin and sign parity are one function of its edges'
// (magnitude, edge) multiset, so the pair joins its two warp summaries by the
// warp reduction's own rule (bp_integer_warp_reduce) and then clips, as the
// one-warp row does; each posterior keeps its single delta. Pair s exchanges
// through its two shared slots and named barrier 1 + s (64 threads); the
// wave's join orders a slot's next write after both reads. So a block of at most 32 * kBpPairSlots threads
// (16 warps) is the bound: the ensemble owner takes the Paired instances only there.
inline constexpr int kBpPairSlots = 16;
template <bool First>
__device__ void bp_horizontal_paired_wave(const BpDevicePlan<float>& p, BpDeviceState<float> s,
                                          const unsigned char* syndrome, int begin, int end, int lane,
                                          int width) {
    __shared__ int4 partial[kBpPairSlots];
    const int edge_lane = lane & 31, warp = lane / 32, rows = end - begin, pairs = min(rows, width / 32 - rows);
    const int pair = warp < 2 * pairs ? warp / 2 : -1, half = warp & 1;
    const int j = pair >= 0 ? begin + pair : begin + warp - pairs;
    if (j >= end) return;
    const int r = p.order[p.m + j], row_first = p.csr_ptr[r], row_last = p.csr_ptr[r + 1];
    const int mid = row_first + (row_last - row_first + 1) / 2;
    const int first = pair >= 0 && half ? mid : row_first, last = pair >= 0 && !half ? mid : row_last;
    float min1 = std::numeric_limits<float>::max(), min2 = min1;
    int argmin = -1, parity = 0;
    for (int k = first + edge_lane; k < last; k += 32) {
        const float incoming = s.posterior[p.csr_ind[k]] - (First ? 0.0f : s.c2b[k]);
        const float magnitude = std::fabs(incoming);
        parity ^= bp::negative_sign(incoming);
        if (magnitude <= min1) {
            min2 = min1;
            min1 = magnitude;
            argmin = k;
        } else if (magnitude <= min2)
            min2 = magnitude;
    }
    // Nonnegative finite magnitudes order as their float bits (bp_horizontal_lane_rows).
    int first_bits = __float_as_int(min1), second_bits = __float_as_int(min2);
    bp_integer_warp_reduce(first_bits, second_bits, argmin, parity);
    if (pair >= 0) {
        if (edge_lane == 0) partial[2 * pair + half] = make_int4(first_bits, second_bits, argmin, parity);
        asm volatile("barrier.sync %0, 64;" ::"r"(1 + pair) : "memory");
        const int4 other = partial[2 * pair + (half ^ 1)];
        const int row_min1 = min(first_bits, other.x);
        const int row_argmin = max(first_bits == row_min1 ? argmin : -1, other.x == row_min1 ? other.z : -1);
        second_bits = min(argmin == row_argmin ? second_bits : first_bits, other.z == row_argmin ? other.y : other.x);
        first_bits = row_min1;
        argmin = row_argmin;
        parity ^= other.w;
    }
    parity ^= syndrome[r] != 0;
    min1 = bp_clip_minimum(__int_as_float(first_bits));
    min2 = bp_clip_minimum(__int_as_float(second_bits));
    // Pass 2 loads an edge's column, old message and posterior one edge ahead of
    // the stores, and writes the posterior from the value it loaded: a row's
    // columns are distinct (PCM refuses a repeated column) and its wave's rows
    // share none, so no store of the row aliases a later load, and the loaded
    // posterior is the one bp_add_posterior would reload.
    int k = first + edge_lane;
    if (k >= last) return;
    int c = p.csr_ind[k];
    float old = First ? 0.0f : s.c2b[k], posterior = s.posterior[c];
    for (;;) {
        const int next = k + 32;
        int next_c = 0;
        float next_old = 0.0f, next_posterior = 0.0f;
        if (next < last) {
            next_c = p.csr_ind[next];
            next_old = First ? 0.0f : s.c2b[next];
            next_posterior = s.posterior[next_c];
        }
        const float incoming = posterior - old;
        const float magnitude =
            k == argmin ? (row_last - row_first <= 1 ? bp::degree_one_min_sum_magnitude<float>() : min2) : min1;
        const float message = bp::finish_signed_message(magnitude, bool(parity) != bp::negative_sign(incoming),
                                                        p.offset, p.normalization, p.clamp);
        s.c2b[k] = message;
        s.posterior[c] = posterior + (message - old);
        if (next >= last) return;
        k = next;
        c = next_c;
        old = next_old;
        posterior = next_posterior;
    }
}
// Floating as for bp_initialize: a direct floating entry compiles no integer
// rounds; the integer entries call their rounds themselves (decode_shot).
// Compressed: the f32 horizontal min-sum rows keep their messages in store,
// every wave on the warp route (the owner compresses only an order the route
// rule sends there whole, bp_horizontal_warp_rows).
// Tracked: the direct f32 horizontal min-sum entry's busy-order form. Its
// warp-routed rows flip the check-parity words (bp_add_posterior; null: the
// owner holds none) and its caller publishes the hard bits, so the round
// refreshes none. The form runs only on an order every wave of which takes
// the warp route (prepare), so a thread-route row never has a word to flip.
// Window: a vertical min-sum column of at most kBpColumnWindow edges stays in
// registers between its passes: bp_vertical_column_window for a Floating entry,
// the integer rounds' own window otherwise.
// first_round: the call's first round, which reads every check-to-bit message
// as +0 without loading it (no initialisation fills them).
// ctx: the serial rounds' wave context (BpWaveContext; null: none). A round that
// leaves at a wave join returns before its hard scan.
// Fold, fold: the hard scan folds the check parity (bp_fold_words) where
// `fold` holds.
// Paired: a warp-routed wave of fewer rows than warps runs as a paired wave
// (bp_horizontal_paired_wave); f32 horizontal min-sum only (the ensembles'
// one-shot member loop). PairedCodes: the integer rounds' paired form, the same rule.
// A flooding round here is product-sum's; min-sum's is bp_flooding_device.cuh's.
template <class T, BpSchedule Schedule, BpCheckUpdate Update, bool Floating = false,
          bool Compressed = false, bool Tracked = false, bool Window = false, bool Fold = false,
          bool Paired = false, bool PairedCodes = false>
__device__ void bp_round(const BpDevicePlan<T>& p, BpDeviceState<T> s,
                         const unsigned char* syndrome, int lane, int width, bool first_round,
                         bool last = false, BpCheckStore<T> store = {}, unsigned* words = nullptr,
                         BpWaveContext* ctx = nullptr, bool fold = false) {
    static_assert(!Tracked || (std::is_same_v<T, float> && Floating &&
                               Schedule == BpSchedule::SerialHorizontalCheckwise &&
                               Update == BpCheckUpdate::MinSum));
    static_assert(!Fold || (!Tracked && !Compressed));
    static_assert(!Paired || (std::is_same_v<T, float> && !Tracked && !Compressed &&
                              Schedule == BpSchedule::SerialHorizontalCheckwise && Update == BpCheckUpdate::MinSum));
    // The integer rounds here read the plan's ceilings (their Narrow default):
    // one instance serves every member's integer_bits.
    if constexpr (Update == BpCheckUpdate::MinSum && !Floating &&
                  (Schedule == BpSchedule::SerialHorizontalCheckwise ||
                   Schedule == BpSchedule::SerialVerticalBitwise)) {
        if (p.message_bits == 16) {
            bp_fixed_round<T, Schedule, Window, true, Fold, PairedCodes>(p, s, syndrome, lane, width, first_round, last,
                                                                         ctx, -1, fold);
            return;
        }
    }
    if constexpr (Update == BpCheckUpdate::MinSum && !Floating &&
                  (Schedule == BpSchedule::SerialHorizontalCheckwise ||
                   Schedule == BpSchedule::SerialVerticalBitwise)) {
        if (p.message_bits == 8) {
            if constexpr (Schedule == BpSchedule::SerialHorizontalCheckwise)
                bp_i8_horizontal_round<T, true, Fold, PairedCodes>(p, s, syndrome, lane, width, first_round, last, ctx,
                                                                   -1, fold);
            else
                bp_i8_vertical_round<T, Window>(p, s, syndrome, lane, width, last, ctx);
            return;
        }
    }
    constexpr bool serial = Schedule == BpSchedule::SerialHorizontalCheckwise ||
                            Schedule == BpSchedule::SerialVerticalBitwise;
    if constexpr (Compressed) {
        const int warp = lane / 32, warps = width / 32;
        for (int w = 1; w <= p.waves; ++w) {
            for (int j = p.wave_begin[w] + warp; j < p.wave_begin[w + 1]; j += warps)
                bp_compressed_warp_row<T, Tracked>(p, s, store, syndrome, p.order[j], lane & 31, words);
            bp_barrier(width);
        }
    } else if constexpr (serial) {
        for (int w = 1; w <= p.waves; ++w) {
            bp_wave_open(ctx, lane);
            if constexpr (Schedule == BpSchedule::SerialHorizontalCheckwise &&
                          Update == BpCheckUpdate::MinSum) {
                if (bp_horizontal_warp_route(p, w, width)) {
                    if constexpr (Paired)
                        if (p.wave_begin[w + 1] - p.wave_begin[w] < width / 32) {
                            if (first_round)
                                bp_horizontal_paired_wave<true>(p, s, syndrome, p.wave_begin[w], p.wave_begin[w + 1],
                                                                lane, width);
                            else
                                bp_horizontal_paired_wave<false>(p, s, syndrome, p.wave_begin[w], p.wave_begin[w + 1],
                                                                 lane, width);
                            bp_wave_join(ctx, lane, width);
                            if (bp_wave_left(ctx)) return;
                            continue;
                        }
                    if (first_round)
                        bp_horizontal_warp_wave<T, Tracked, true>(p, s, syndrome, p.wave_begin[w],
                                                                  p.wave_begin[w + 1], lane, width, words);
                    else
                        bp_horizontal_warp_wave<T, Tracked>(p, s, syndrome, p.wave_begin[w], p.wave_begin[w + 1],
                                                            lane, width, words);
                    bp_wave_join(ctx, lane, width);
                    if (bp_wave_left(ctx)) return;
                    continue;
                }
            }
            for (int j = p.wave_begin[w] + lane; j < p.wave_begin[w + 1]; j += width) {
                if constexpr (Schedule == BpSchedule::SerialHorizontalCheckwise) {
                    if (first_round) bp_row<T, Schedule, Update, true>(p, s, syndrome, p.order[j]);
                    else bp_row<T, Schedule, Update>(p, s, syndrome, p.order[j]);
                } else
                    bp_vertical_column<T, Update, Window && Floating>(p, s, syndrome, p.order[j], ctx);
            }
            bp_wave_join(ctx, lane, width);
            if constexpr (Schedule == BpSchedule::SerialVerticalBitwise && Update == BpCheckUpdate::MinSum) {
                if (bp_wave_close(p, s.b2c, s.row_summaries, ctx, lane, width)) return;
            } else if (bp_wave_left(ctx)) return;
        }
    } else {
        static_assert(Update != BpCheckUpdate::MinSum);
        for (int r = lane; r < p.m; r += width) bp_row<T, Schedule, Update>(p, s, syndrome, r);
        bp_barrier(width);
        for (int c = lane; c < p.n; c += width) {
            T sum = bp_prior(p, c);
            for (int j = p.csc_ptr[c]; j < p.csc_ptr[c + 1]; ++j) sum += s.c2b[p.csc_edge[j]];
            s.posterior[c] = sum;
            for (int j = p.csc_ptr[c]; j < p.csc_ptr[c + 1]; ++j)
                s.b2c[p.csc_edge[j]] = sum - s.c2b[p.csc_edge[j]];
        }
        bp_barrier(width);
    }
    if constexpr (!Tracked) {
        for (int c = lane; c < p.n; c += width) {
            const int hard =
                serial ? bp::negative_sign(s.posterior[c]) : bp::hard_decision_from_llr(s.posterior[c]);
            s.hard[c] = hard;
            if constexpr (Fold)
                if (hard && fold) bp_flip_checks(p, bp_fold_words(), c);
        }
        bp_barrier(width);
    }
}
// Ratio-domain flooding retains its two different recurrences:
// classic uses prefix/suffix extrinsics, single-scan divides the old posterior;
// both clamp after each product accumulation.
template <class T, BpSchedule Schedule>
__device__ void bp_ratio_round(const BpDevicePlan<T>& p, BpDeviceState<T> s,
                               const unsigned char* syndrome, int lane, int width) {
    for (int r = lane; r < p.m; r += width) {
        T prefix = 1;
        const int start = p.csr_ptr[r], end = p.csr_ptr[r + 1];
        for (int k = start; k < end; ++k) {
            T incoming;
            if constexpr (Schedule == BpSchedule::SingleScanFlooding)
                incoming = bp::clamp_ratio(bp::clamp_ratio(s.posterior[p.csr_ind[k]]) /
                                           bp::clamp_ratio(s.c2b[k]));
            else
                incoming = bp::clamp_ratio(s.b2c[k]);
            const T value = bp::ratio_to_E(incoming);
            s.temporary[k] = value;
            s.prefix[k] = prefix;
            prefix *= value;
        }
        T suffix = 1;
        for (int k = end - 1; k >= start; --k) {
            T excluded = s.prefix[k] * suffix;
            if (syndrome[r]) excluded = -excluded;
            T ratio = bp::E_to_ratio(excluded);
            if (p.offset > T(0) || p.normalization != T(1) || p.clamp > T(0)) {
                const T llr = std::log(ratio);
                ratio = bp::llr_to_ratio(
                    bp::finish_signed_message(std::fabs(llr), bp::llr_is_nonpositive(llr), p.offset,
                                              p.normalization, p.clamp));
            }
            s.c2b[k] = ratio;
            suffix *= s.temporary[k];
        }
    }
    bp_barrier(width);
    for (int c = lane; c < p.n; c += width) {
        const int start = p.csc_ptr[c], end = p.csc_ptr[c + 1];
        if constexpr (Schedule == BpSchedule::SingleScanFlooding) {
            T posterior = p.ratios[c];
            for (int j = start; j < end; ++j)
                posterior = bp::clamp_ratio(posterior * s.c2b[p.csc_edge[j]]);
            s.posterior[c] = bp::clamp_ratio(posterior);
        } else {
            T prefix = 1;
            for (int j = start; j < end; ++j) {
                const int k = p.csc_edge[j];
                s.prefix[k] = prefix;
                prefix = bp::clamp_ratio(prefix * bp::clamp_ratio(s.c2b[k]));
            }
            s.posterior[c] = bp::clamp_ratio(p.ratios[c] * prefix);
            T suffix = 1;
            for (int j = end - 1; j >= start; --j) {
                const int k = p.csc_edge[j];
                s.b2c[k] = bp::clamp_ratio(p.ratios[c] * s.prefix[k] * suffix);
                suffix = bp::clamp_ratio(suffix * bp::clamp_ratio(s.c2b[k]));
            }
        }
        s.hard[c] = bp::hard_decision_from_ratio(s.posterior[c]);
    }
    bp_barrier(width);
}
// Whether the convergence check walks a row a warp: on a graph averaging more
// than sixteen edges a check (the half-warp row boundary, bp_row_lanes), whose
// rows fill a warp. A sparser graph (one averaging 9-11 edges a check) walks
// a row a thread, its rows covered in one pass where a warp a row would fold
// them in sequence.
LDPC_HOST_DEVICE constexpr bool bp_mismatch_warp_rows(long long e, long long m) {
    return e > 16LL * m;
}
// Whether a check this lane walks is unsatisfied by the hard bits. Where
// bp_mismatch_warp_rows holds a warp takes a row: its lanes stride the row's
// edges and one warp XOR folds the parity, which is order-free, so every lane
// of the warp holds the row's answer and the callers' votes are unchanged.
// Every caller's lanes are whole warps in launch order (a block's or a
// cluster's threads) at a width that is a multiple of 32, every lane calling.
template <class T>
__device__ bool bp_mismatch(const BpDevicePlan<T>& p, BpDeviceState<T> s,
                            const unsigned char* syndrome, int lane, int width) {
    bool mismatch = false;
    if (bp_mismatch_warp_rows(p.e, p.m)) {
        for (int r = lane / 32; r < p.m; r += width / 32) {
            unsigned parity = 0;
            for (int k = p.csr_ptr[r] + (lane & 31); k < p.csr_ptr[r + 1]; k += 32) parity ^= s.hard[p.csr_ind[k]];
            mismatch |= (bp_warp_xor(parity) ^ syndrome[r]) != 0;
        }
        return mismatch;
    }
    for (int r = lane; r < p.m; r += width) {
        unsigned char parity = syndrome[r];
        for (int k = p.csr_ptr[r]; k < p.csr_ptr[r + 1]; ++k) parity ^= s.hard[p.csr_ind[k]];
        mismatch |= parity != 0;
    }
    return mismatch;
}
}  // namespace ldpc::gpu
