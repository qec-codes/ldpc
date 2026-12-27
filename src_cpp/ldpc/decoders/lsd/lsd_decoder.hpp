// lsd_decoder.hpp
//
// LsdDecoder<T>, localised-statistics decoding of order 0 (LSD-0) on the CPU.
// Given a parity-check matrix H, a syndrome s and one LLR for each bit, it
// returns a correction x with H x = s. The repair pipelines, the sector decoder
// and the higher orders use it.
//
// A cluster starts on each unsatisfied check. In every round each cluster that
// cannot yet explain its checks adds the cheapest bit at its boundary, and
// clusters that touch merge. A cluster keeps an elimination basis over GF(2) in
// the coordinates of the whole matrix (Gf2ColumnEchelonSolver,
// core/gf2_solver.hpp). The corrections of the clusters are XORed.
//
// - A cluster finds its cheapest bit by scanning its boundary, and changes once
//   to a heap when that is cheaper. Both return the same bit, so the change
//   cannot alter a result.
// - Worker clones share the graph and the plan of the logical projection,
//   without locks. Clusters, bases and outputs belong to
//   each clone.
// - A clone keeps its cluster storage between shots. Under bound_retention() it
//   trims it at the end of every solve to the caps of
//   lsd_detail::retention_caps, at which a pool prices it.
//
// The definitions are in lsd_decoder.tpp, included at the bottom. The options
// are in lsd_options.hpp.

#ifndef LDPC_DECODERS_LSD_LSD_DECODER_HPP
#define LDPC_DECODERS_LSD_LSD_DECODER_HPP

#include <cmath>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <type_traits>
#include <vector>

#include "../../core/error.hpp"
#include "../../core/pcm.hpp"
#include "../../runtime/backend_registry.hpp"
#include "../core/batch_types.hpp"
#include "../core/channel_llr.hpp"
#include "../core/decode_request.hpp"
#include "../core/decode_result.hpp"
#include "../core/decoder_concepts.hpp"
#include "../core/detail/calling_thread_team.hpp"
#include "../core/detail/flat_rows.hpp"
#include "../core/detail/pool_rule.hpp"
#include "../core/detail/scope_exit.hpp"
#include "../core/detail/standalone_repair_batch.hpp"
#include "../core/gf2_dense.hpp"
#include "../core/logical_projection_plan.hpp"
#include "../../runtime/worker_pool.hpp"
#include "../core/gf2_solver.hpp"
#include "lsd_options.hpp"
#include "shared/lsd_key_order.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ldpc {

namespace detail { struct WindowMatrixAccess; struct HigherOrderAccess; }

template <typename T>
class BpLsdDecoder;

namespace detail {
template <class Family>
class MaintainedPipelineCore;
template <typename T>
struct BpLsdFamily;
template <typename T>
class LsdSolverAdapter;
template <class Solver>
class Order0Policy;
}  // namespace detail

namespace lsd_detail {

struct StaticData {
    int check_count = 0;
    int bit_count = 0;
    int bit_words = 1;
    std::vector<int> row_ptr;
    std::vector<int> row_ind;
    // One canonical CSR/CSC pair serves cluster growth, GF(2) residual
    // arithmetic, and every elimination basis.
    std::vector<int> col_ptr;
    std::vector<int> col_ind;
};

// lsd_detail::key_cheaper, the one growth-key order, comes from
// shared/lsd_key_order.hpp, which the CUDA kernels include too.

// The growth key of a column that a cluster owns: above every free column's.
template <typename T>
inline constexpr KeyBits<T> kOwnedKey = ~KeyBits<T>(0);
// The growth key of a free column: key_bits in the operations that a vector
// unit has, a NaN one just below kOwnedKey.
template <typename T>
inline KeyBits<T> growth_key(T llr) noexcept {
    using U = KeyBits<T>;
    constexpr int top = 8 * sizeof(U) - 1;
    const T value = llr + T(0);  // either zero is +0
    U bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const U image = bits ^ (static_cast<U>(static_cast<std::make_signed_t<U>>(bits) >> top) | U(1) << top);
    const U nan = llr != llr ? ~U(0) : U(0);
    return (image | nan) + nan;
}

// One boundary row's kept minimum this shot (find_best_candidate): `bit` is -1
// for a row with no candidate left, and a `stamp` other than the shot's epoch is
// a row this shot has not scanned.
template <typename T>
struct RowBest {
    CandidateImage<T> image;
    int bit = -1;
    std::uint32_t stamp = 0U;
};
static_assert(sizeof(RowBest<float>) == 16 && sizeof(RowBest<double>) == 24,
              "the order-0 row record carries no runner-up (RefineState::row_next does)");

// One boundary row's runner-up, written only by the refinement's growth scan
// (find_best_candidate<true>) together with the row's RowBest: `bit` is the
// row's second cheapest candidate at that scan (-1: none, or already promoted),
// live when `stamp` equals the shot's epoch. `at` is the row's place in its
// cluster's boundary_checks and RowMinima.
struct RowNext {
    int bit = -1;
    std::uint32_t stamp = 0U;
    int at = 0;
};

// The images of a cluster's row minima for the refinement's growth scan, side
// by side in the order of its boundary_checks, with the least of every kBlock
// of them: a changed image costs its block, the least of all one image a block.
// A 32-bit key's image is one integer, its key bits above the rank. A row
// without candidates holds none(), which follows every candidate's image.
template <typename T>
struct RowMinima {
    static constexpr bool kWord = sizeof(T) == 4;
    static constexpr size_t kBlock = 16;
    using Image = std::conditional_t<kWord, std::uint64_t, CandidateImage<T>>;
    std::vector<Image> images, blocks;

    static Image image(const CandidateImage<T>& row) noexcept {
        if constexpr (kWord) return (std::uint64_t(row.key) << 32) | static_cast<std::uint32_t>(row.rank);
        else return row;
    }
    static Image none() noexcept { return image({}); }
    static int rank(const Image& image) noexcept {
        if constexpr (kWord) return static_cast<int>(static_cast<std::uint32_t>(image));
        else return image.rank;
    }
    static bool before(const Image& lhs, const Image& rhs) noexcept {
        if constexpr (kWord) return lhs < rhs;
        else return image_cheaper(lhs, rhs);
    }
    static Image least_of(const Image* from, size_t count) noexcept {
        Image least = none();
        for (size_t at = 0; at < count; ++at) least = before(from[at], least) ? from[at] : least;
        return least;
    }
    Image least() const noexcept { return least_of(blocks.data(), blocks.size()); }
    void push(const Image& image) {
        if (images.size() % kBlock == 0U) blocks.push_back(image);
        else if (before(image, blocks.back())) blocks.back() = image;
        images.push_back(image);
    }
    void set(size_t at, const Image& image) noexcept {
        images[at] = image;
        const size_t begin = at - at % kBlock;
        blocks[at / kBlock] = least_of(images.data() + begin, std::min(kBlock, images.size() - begin));
    }
    void clear() noexcept {
        images.clear();
        blocks.clear();
    }
};

// One row's kLowRowKept cheapest marked bits of the shot
// (LsdDecoder::sample_low_key), cheapest first, whoever owns them: a `bit` of -1
// is a place the row has no marked bit for.
inline constexpr int kLowRowKept = 6;
template <typename T>
struct RowLow {
    CandidateImage<T> image[kLowRowKept];
    int bit[kLowRowKept];
    RowLow() noexcept {
        for (int& kept : bit) {
            kept = -1;
        }
    }
};

// One frontier candidate: a bit reachable from a cluster's boundary, ranked by
// (key, rank, bit) (the same strict total order the boundary rescan applies,
// so the heap's pop sequence is a function of the candidate multiset alone).
// Keys are static within a shot (a bit's LLR never changes), which is what
// makes queue-once-invalidate-lazily correct. `key` is the bit's growth key,
// a 32-bit one above its rank (entry_key), so that few comparisons go past it.
struct CandidateEntry {
    std::uint64_t key;
    int rank;
    int bit;
};

template <typename Key>
constexpr std::uint64_t entry_key(Key key, int rank) noexcept {
    if constexpr (sizeof(Key) == 4) return std::uint64_t(key) << 32 | static_cast<std::uint32_t>(rank);
    else return key;
}

inline bool candidate_cheaper(const CandidateEntry& lhs,
                              const CandidateEntry& rhs) noexcept {
    if (lhs.key != rhs.key) return lhs.key < rhs.key;
    if (lhs.rank != rhs.rank) return lhs.rank < rhs.rank;
    return lhs.bit < rhs.bit;
}

// The 4-ary candidate heap.
//
// Why it cannot move a decoding. A heap is a structure whose only observable is
// its minimum, and repeated extraction enumerates the multiset in ascending
// order of the comparison. `(key, rank, bit)` is a strict total order on the
// entries this decoder queues: ties occur only between entries whose three
// fields all agree, i.e. between copies of the same tuple (a bit is queued
// twice for one cluster only after another cluster claimed the epoch slot in
// between, and its key and rank are functions of the bit alone), so the pop
// sequence is a function of the multiset and the order alone, independent of
// heap arity and array layout. Trace-parity suites verify every selection event
// against a heap-free scan/sort oracle (tests/cpp/lsd_solver_parity.cpp, including
// all-equal keys, mixed signed zeros and NaN keys) and against the
// cluster-parallel twin.
//
// Why four. The repair is sift-down bound (Floyd build plus pops). A 4-ary
// sift-down walks log4(n) levels and reads four children from one 64-byte cache
// line, trading two extra sibling compares per level for half as many cache
// misses; sift-up halves levels as well.
//
// Why it is written here. std::*_heap is binary only; writing the sift here
// keeps `candidate_cheaper` inlined directly across heap, boundary rescan,
// bucket sort and fallback without indirect functor overhead.
inline constexpr size_t kCandidateHeapArity = 4;

// Walk the entry at `index` toward the root while it is cheaper than its
// parent. Ancestors of `index` are all below it, so this is exactly what a
// push onto the prefix [0, index] does, and the tail beyond it is untouched.
inline void candidate_sift_up(CandidateEntry* heap, size_t index) noexcept {
    if (index == 0U) {
        return;
    }
    const CandidateEntry entry = heap[index];
    while (index != 0U) {
        const size_t parent = (index - 1U) / kCandidateHeapArity;
        if (!candidate_cheaper(entry, heap[parent])) {
            break;
        }
        heap[index] = heap[parent];
        index = parent;
    }
    heap[index] = entry;
}

// Push the entry at `index` down through the cheapest of its (up to four)
// children while one of them is cheaper than it. Hole-carrying: the displaced
// entry is written once, at the end.
inline void candidate_sift_down(CandidateEntry* heap, size_t size,
                                size_t index) noexcept {
    const CandidateEntry entry = heap[index];
    for (;;) {
        const size_t first = index * kCandidateHeapArity + 1U;
        if (first >= size) {
            break;
        }
        const size_t stop =
            (first + kCandidateHeapArity < size) ? first + kCandidateHeapArity
                                                 : size;
        size_t best = first;
        CandidateEntry least = heap[first];
        for (size_t child = first + 1U; child < stop; ++child) {
            const CandidateEntry next = heap[child];
            const bool cheaper = candidate_cheaper(next, least);
            best = cheaper ? child : best;
            least = cheaper ? next : least;
        }
        if (!candidate_cheaper(least, entry)) {
            break;
        }
        heap[index] = least;
        index = best;
    }
    heap[index] = entry;
}

// The three operations the selection paths ask for, in std::*_heap's own
// contract. `size` is the length of the range after the push, and before the pop.
inline void candidate_heap_push(CandidateEntry* heap, size_t size) noexcept {
    candidate_sift_up(heap, size - 1U);
}

// pop_heap's contract: the minimum ends up at the back and the first size-1
// entries are a heap again; the caller pops_back.
inline void candidate_heap_pop(CandidateEntry* heap, size_t size) noexcept {
    const CandidateEntry top = heap[0];
    const size_t last = size - 1U;
    if (last != 0U) {
        heap[0] = heap[last];
        candidate_sift_down(heap, last, 0U);
    }
    heap[last] = top;
}

// Floyd's build: sift down every internal node, deepest first. O(n), and the
// reason a tail-dominated repair takes this branch rather than n pushes.
inline void candidate_heap_make(CandidateEntry* heap, size_t size) noexcept {
    if (size < 2U) {
        return;
    }
    size_t index = (size - 2U) / kCandidateHeapArity + 1U;
    while (index != 0U) {
        --index;
        candidate_sift_down(heap, size, index);
    }
}

// Epoch-stamped "already queued" marker for candidate pushes: one slot per
// bit, live iff stamp matches the decoder's shot epoch. Fused stamp+owner
// (every probe reads both) so a probe costs one cache line.
struct QueuedSlot {
    uint32_t stamp;
    int32_t owner;
};

struct Cluster {
    int id = -1;
    bool active = false;
    bool valid = false;
    std::vector<int> bits;
    std::vector<int> checks;
    std::vector<int> boundary_checks;
    // Lazy min-heap of frontier candidates. A cluster starts in scan mode
    // (for a small boundary a rescan is cheaper than queueing every bit its
    // checks can reach) and promotes once its boundary crosses
    // kHeapPromoteRows (kHeapPromoteBoundary for a bucket), after which each
    // adopted check contributes its candidates exactly once and entries are
    // invalidated lazily at pop.
    // Selection returns the identical (key, rank, bit)-minimum from either
    // structure, so promotion timing cannot change a decoding.
    bool heap_active = false;
    std::vector<CandidateEntry> candidates;
    // Length of the prefix of `candidates` known to satisfy the heap property.
    // Pushes are append-only; the tail is repaired in one batch at the next
    // selection (see heapify_candidates).
    size_t heap_clean = 0;
    // Incrementally maintained GF(2) elimination core: the basis of pivoted
    // columns plus the reduced residual (the cluster-restricted syndrome XOR
    // the rows of every generator already applied). solver.valid() is true
    // exactly when that residual is all-zero. Kept current by solver.reduce()
    // after every mutation.
    Gf2ColumnEchelonSolver solver;
    // Sharded selection (cluster-parallel solves only). When this cluster is
    // the one whose selection sets a round's makespan (and on a hard shot one
    // merged giant cluster usually is) its candidate multiset is split into
    // one lazy min-heap per worker and the round's team peeks all of them at
    // once. `shards` empty means single-heap mode, which is where every
    // cluster starts and where every serial solve stays outright. Different
    // rounds can split different clusters; those descriptors coexist until exit.
    //
    // These two members sit after the solver so that every member above keeps
    // its offset: a serial solve never shards, and it reads `solver` and
    // `heap_clean` in its hottest loops.
    //
    // Why sharding cannot change a decoding. It partitions the same multiset
    // by bit; it does not approximate the order. Every shard is ordered by the
    // same candidate_cheaper (so NaN keys still rank after every ordered
    // one, -0.0 still ties with +0.0, and (key, rank, bit) is still the whole
    // tiebreak) and the reduction takes the minimum of the shards' cleaned
    // tops under that same order. A cleaned top is the minimum over its
    // shard's live entries, so the minimum over the shards is the minimum over
    // all live entries, which is exactly what the single heap's cleaned top
    // is. Stale entries are never selectable, so dropping them at a shard's
    // top rather than at the single heap's top is unobservable.
    std::vector<std::vector<CandidateEntry>> shards;
    std::vector<size_t> shard_clean;
    // Small-cluster enumeration state, and last for the same reason the shards
    // are: every member above keeps its offset, and a default decoder
    // (small_cluster_enum_max_bits = 0) never reads any of these.
    //
    // While enum_mode holds, no columns have been fed to `solver` (defects
    // still accumulate in its residual so merges and absorbs stay uniform)
    // and both the validity verdict and the emitted correction come from
    // LsdDecoder::enum_validate. enum_solution is a subset mask over `bits`:
    // bit j of it means bits[j] is in this cluster's correction.
    bool enum_mode = false;
    // The low-key queue (LsdDecoder::sample_low_key), read only while
    // heap_active. False: the heap holds every marked candidate of this
    // cluster's rows (a key before the queue threshold), and the unmarked ones
    // of its boundary_checks rows are not queued yet; heap_best_candidate
    // queues them once, when the cleaned top is unmarked or missing, and sets
    // this. A cluster that promotes without the queue starts true. It sits in
    // the padding after enum_mode, so every other member keeps its offset.
    bool spilled = false;
    std::vector<int> defects;
    uint64_t enum_solution = 0;
    bool sharded() const noexcept { return !shards.empty(); }
    // The candidate count the work gates are specified on, whichever structure
    // is holding them.
    size_t candidate_count() const noexcept {
        if (shards.empty()) {
            return candidates.size();
        }
        size_t total = 0;
        for (const std::vector<CandidateEntry>& shard : shards) {
            total += shard.size();
        }
        return total;
    }
};

// One shard's answer for the sharded selection, cache-line separated so two
// workers writing their results never share a line.
struct alignas(64) ShardResult {
    CandidateEntry entry{};
    bool have = false;
};

// Selection scratch. The selection routines that need a temporary buffer
// (the scan bucket's K cheapest candidates and the heap bucket's
// pop-and-restore buffer) take the buffers as an argument, because a
// cluster-parallel selection round cannot share decoder members: the serial
// path hands them the decoder's own, a team worker hands them its own slot's.
struct SelectionScratch {
    std::vector<CandidateEntry> entries;
    std::vector<CandidateEntry> popped;
};

// One worker's private state inside a cluster-parallel team, cache-line
// separated so two workers' candidate pushes never share a line. level_seen is
// the largest omp_get_level() the worker observed; the solve reduces it after
// the join and the parity suite asserts it is exactly one,
// which is the no-nested-OpenMP guarantee.
struct alignas(64) WorkerSlot {
    SelectionScratch scratch;
    int level_seen = 0;
};

// Bounded retention (LsdDecoder::bound_retention, an additional worker's
// clone). At every solve exit such a clone holds the summed capacity of each
// member-list family (bits, checks, boundary checks) and of the basis
// descriptors, over its cluster slots, its spares and its fallback solver, to
// these caps, in elements. `keep` is the reserve a slot or solver keeps across
// shots (LsdDecoder::kListKeep, the solver's kSpareKeep: 16 each), so a cap
// admits every slot's reserve (at most `checks` slots: one a defect) plus four
// times one shot's live members: clusters own disjoint bits and checks, and
// their ranks sum to at most min(checks, bits). An ordinary history stays
// under them and the trim releases nothing.
//
// The byte allowance (`bytes`) bounds everything a clone's slots hold between
// shots, which the element caps alone do not: every materialised slot keeps
// its solver's words (a `checks`-word pivot map, the residual and the defect
// and solution rows), and a shot materialises one slot a defect, so the words
// a history can leave grow with the checks squared. At every exit the clone
// holds the bytes of its slots (their lists, candidates and solver state), its
// spares, its basis pool, its fallback solver's basis and the refinement's
// arena to this allowance, releasing whole slots from the
// last down: kRetainedSlots slots' words, kRetainedGenerators generators'
// words, the element caps' lists and descriptors, kRetainedSlots x 1,024
// candidates and the refinement's runner-up row with 4 MiB of witnesses. That
// is linear in the graph's shape; a history that needs more keeps it during
// its solve only, and the next shot regrows the released slots.
inline constexpr size_t kRetainedSlots = 1024;
inline constexpr size_t kRetainedGenerators = 2048;

struct RetentionCaps {
    size_t bits = 0, checks = 0, boundary = 0, descriptors = 0;
    size_t bytes = 0;
    bool bounded() const noexcept { return descriptors != 0; }
};

inline RetentionCaps retention_caps(size_t checks, size_t bits, size_t keep) noexcept {
    const auto add = detail::retained_ceiling_add;
    const auto mul = detail::retained_ceiling_mul;
    const size_t reserve = mul(keep, std::max<size_t>(checks, 1U));
    const size_t lists = mul(4U, add(checks, reserve));
    RetentionCaps caps{mul(4U, add(bits, reserve)), lists, lists,
                       mul(4U, add(std::min(checks, bits), mul(keep, add(checks, 1U))))};
    const size_t rows = std::max<size_t>(1U, add(checks / 64U, static_cast<size_t>(checks % 64U != 0U)));
    const size_t coeff = std::max<size_t>(1U, add(bits / 64U, static_cast<size_t>(bits % 64U != 0U)));
    const size_t slot_words = add(checks, mul(2U, add(rows, coeff)));
    size_t bytes = mul(mul(kRetainedSlots, slot_words), sizeof(uint64_t));
    bytes = add(bytes, mul(mul(kRetainedGenerators, add(rows, coeff)), sizeof(uint64_t)));
    // The member lists (bits, checks, boundary checks and an enumeration's defects).
    bytes = add(bytes, mul(add(caps.bits, mul(3U, caps.checks)), sizeof(int)));
    bytes = add(bytes, mul(add(caps.descriptors, kRetainedGenerators), sizeof(Gf2BasisVector)));
    bytes = add(bytes, mul(mul(kRetainedSlots, size_t{1024}), sizeof(CandidateEntry)));
    bytes = add(bytes, add(mul(checks, sizeof(RowNext)), size_t{4} << 20));
    caps.bytes = bytes;
    return caps;
}

// Post-exit requested heap for a fixed graph and an arbitrary solve history.
// Uncapped vectors use four times their size/reserve maxima under the verified
// standard-library growth rule; explicitly trimmed buffers use their capacity
// caps. Shared graph/logical plans, allocator metadata, stacks and in-solve
// frontier growth are separate. Every dimension-dependent operation saturates.
// The pure shape function is also exercised without allocating a large graph.
// With `caps` (bounded retention) every term the slots' history sets (member
// lists, basis descriptors, candidates, the slot solvers' and the generators'
// words) is the trim's byte allowance (`caps->bytes`, linear in the shape),
// and the fallback solver's own words are priced exactly: its four word
// buffers are only ever assign()ed, from empty, to the problem's fixed widths,
// and an assign from empty requests exactly its size. (The owner,
// LsdDecoder::retained_byte_ceiling_for, takes the smaller of this and the
// complete history price, which a trim, freeing only, never exceeds either.)
template <typename T>
inline size_t retained_heap_ceiling(size_t checks, size_t bits, size_t logicals,
                                    size_t workers, size_t candidate_cap,
                                    bool enumerates,
                                    const RetentionCaps* caps = nullptr) noexcept {
    const auto add = detail::retained_ceiling_add;
    const auto mul = detail::retained_ceiling_mul;
    const size_t rows = std::max<size_t>(
        1U, add(checks / 64U, static_cast<size_t>(checks % 64U != 0U)));
    const size_t coeff = std::max<size_t>(
        1U, add(bits / 64U, static_cast<size_t>(bits % 64U != 0U)));
    const size_t solvers = add(checks, 1U);
    const size_t rank = std::min(checks, bits);
    // A solve's clusters record rank<=min(C,N) columns, its fallback as many
    // again, and the pool's row is one more. The growth factor covers the two
    // words of windows a record begins with.
    const size_t generators = add(mul(2U, rank), 1U);
    workers = std::max<size_t>(1U, workers);
    const size_t selections = add(workers, 1U);
    const size_t selection_cap = std::max(candidate_cap, add(bits, checks));
    size_t value = 0;
    const auto vector = [&](size_t count, size_t element) noexcept {
        value = add(value, mul(4U, mul(count, element)));
    };

    // Historical capacities of every cluster slot: disjoint live lists do
    // not bound lists that grew in different slots on earlier shots.
    vector(checks, sizeof(Cluster));
    const size_t fixed_solver_words = add(checks, mul(2U, add(rows, coeff)));
    if (caps == nullptr) {
        size_t lists = add(std::max<size_t>(bits, 16U),
                           mul(2U, std::max<size_t>(checks, 16U)));
        if (enumerates) lists = add(lists, checks);
        vector(mul(checks, lists), sizeof(int));

        // Every solver's historical rank; the pool's records are priced below.
        vector(mul(solvers, rank), sizeof(Gf2BasisVector));
        vector(mul(solvers, fixed_solver_words), sizeof(uint64_t));
    } else {
        // The slots, spares, pool, fallback basis and refinement arena are
        // held to the byte allowance; the fallback solver's words remain.
        value = add(value, caps->bytes);
        value = add(value, mul(fixed_solver_words, sizeof(uint64_t)));
    }
    if (caps == nullptr) vector(mul(generators, add(rows, coeff)), sizeof(uint64_t));

    // Fixed owner arrays, including storage kept after logical clear/set.
    vector(bits, 2U * sizeof(T));                 // channel/request LLRs
    vector(bits, sizeof(QueuedSlot));
    vector(bits, sizeof(KeyBits<T>));            // growth_keys
    vector(bits, sizeof(uint8_t));               // decoding
    vector(coeff, sizeof(uint64_t));             // correction words
    vector(checks, sizeof(int));                 // check_owner
    vector(checks, sizeof(uint32_t));            // check_stamp
    vector(checks, sizeof(RowBest<T>));          // row_best
    vector(checks, 2U * sizeof(uint8_t));         // boundary/residual
    vector(checks, sizeof(int));                 // selected_bits
    vector(std::max<size_t>(8U, add(checks, 2U)), sizeof(int)); // merge_ids
    vector(checks, sizeof(int));                 // frozen_ids
    vector(checks, 2U * sizeof(int));             // round ids, merge survivors
    vector(checks, sizeof(RowLow<T>));           // low-key index
    vector(bits, sizeof(int));                   // fallback_order
    vector(checks, sizeof(int));                 // fallback_bits reserve
    vector(logicals, sizeof(uint8_t));
    if (enumerates) {
        vector(checks, sizeof(uint32_t) + sizeof(int)); // enum stamp/position
        vector(bits, sizeof(int));                    // enum_replay
    }

    // Solve-exit trimming includes inactive slots. Shard heaps/descriptors
    // are released; candidate capacities (slots and spares together) and each
    // selected bucket are capped. The spares never outnumber the slots.
    vector(checks, sizeof(std::vector<int>));
    vector(checks, sizeof(std::vector<CandidateEntry>));
    // The basis descriptor and member-list spares: at most one a slot each,
    // their storage priced with the slots' history above.
    vector(checks, sizeof(std::vector<Gf2BasisVector>) + 3U * sizeof(std::vector<int>));
    // Candidates (inside the byte allowance when bounded) and the selected
    // buckets, each capped at candidate_cap.
    value = add(value, mul(mul(checks, candidate_cap),
                           (caps == nullptr ? sizeof(CandidateEntry) : 0U) + sizeof(int)));
    value = add(value, mul(mul(2U, mul(selections, selection_cap)),
                           sizeof(CandidateEntry)));
    vector(mul(selections, coeff), sizeof(uint64_t));
    vector(workers, sizeof(WorkerSlot) + sizeof(ShardResult));
    return value;
}

// What the serial round-boundary step (LsdDecoder::wavefront_step) tells the
// round loop to do next. Identical for the serial and the cluster-parallel
// loop: they share the step, which is what makes their decisions the same
// decisions.
enum class RoundPhase {
    Select,    // the frozen snapshot is non-empty: run the selection phase
    Done,      // no invalid cluster is left; the wavefront ends satisfied
    Fallback,  // no candidate, or no progress: the whole-matrix fallback owns it
    Abort,     // a worker (or the serial step) parked an exception
};

// Shape of one solve, for verification and measurement. No output depends on
// it.
//
// It holds two widths. `workers` is the
// budget after resolution (what an unspecified request became on this
// machine, or an explicit one after the machine cap), so it is the number a
// route test must read when it wants to know what the dispatch really handed
// over. `team_size` is what the runtime actually gave the wavefront region,
// which can be narrower (the region is requested at the resolved budget, and a
// runtime may contract that). Reporting only the first would let a solve claim
// eight workers while running on one.
//
// `rounds` and `max_frozen` are diagnostic-build only: a build with NDEBUG
// keeps them at zero, because no decision reads them.
struct ParallelSolveStats {
    long long rounds = 0;           // wavefront rounds executed (debug builds)
    long long parallel_rounds = 0;  // rounds whose selection ran on the team
    long long max_frozen = 0;       // largest round's frozen snapshot (debug builds)
    long long sharded_rounds = 0;   // rounds whose dominant cluster was sharded
    int workers = 0;                // resolved worker budget of this solve
    int team_size = 0;              // omp_get_num_threads() inside the team
    int max_nesting_level = 0;      // largest omp_get_level() any worker saw
    bool team_opened = false;       // the work gate passed at least once
};

// Immutable cost summary of one frozen wavefront round. Heap occupancy is
// kept in `total` because a large heap can be split across the team, but only
// scan work is intrinsically linear when no heap is shardable: selecting from
// an ordinary lazy heap cleans and
// peeks its top.
struct ParallelRoundWork {
    size_t clusters = 0;
    double total = 0.0;
    double scan = 0.0;
    double largest_heap = 0.0;
    bool has_heap = false;
};

// The production admission predicate, kept as a pure internal seam so the
// exact policy boundaries can be tested without manufacturing a particular
// transient cluster layout. A zero work gate is the verification override:
// it forces every snapshot with enough independent clusters onto the team.
inline bool parallel_round_admissible(const ParallelRoundWork& work,
                                      size_t minimum_clusters,
                                      double work_gate,
                                      double shard_gate,
                                      bool heap_sharding_available) noexcept {
    if (work.clusters < minimum_clusters) {
        return false;
    }
    if (work_gate <= 0.0) {
        return true;
    }
    if (work.total < work_gate) {
        return false;
    }
    return work.scan >= work_gate ||
           (heap_sharding_available && work.has_heap &&
            work.largest_heap >= shard_gate);
}

// The cluster-parallel solve has no directly callable public entry. This is
// the verification/measurement key to its private seam; the public
// single-shot entries always run the serial solve.
struct ClusterParallelAccess;

// Verification-only decision trace. LDPC_LSD_TRACE is defined only by test
// translation units: the LSD parity suites compare decisions with
// tests/cpp/support/lsd_reference_order0.hpp, and sector_trace.hpp records
// the sector repair's column choices beside its handoff and certificate.
// With the macro undefined every hook compiles away and the decoder carries
// no sink pointer, branch or trace state.
#ifdef LDPC_LSD_TRACE
enum : long long {
    kTraceSelect = 1,     // round, cluster id, selected bit
    kTraceBucket = 2,     // round, cluster id, count, bits...
    kTraceAdmit = 3,      // cluster id, bit, fresh pivot, rank after, pivot
    kTraceMerge = 4,      // base id, absorbed id, base rank after, pivots...
    kTraceValid = 5,      // cluster id, validity, rank
    kTraceSolution = 6,   // cluster id, count, solution bits...
    kTraceFallback = 7,   // rank, count, solution bits...
    kTraceRepair = 8,     // -1: the correction satisfies the syndrome
};

// Verification-only path counters, so the parity gate can assert it actually
// drove the lazy frontier.
// Two of the three are incremented from selection routines, which a
// cluster-parallel round runs on several workers at once, so the bump is
// atomic under OpenMP, in a trace build only; the shipped decoder carries
// neither the counters nor the bump.
inline void trace_bump(long long& counter) noexcept {
#ifdef _OPENMP
#pragma omp atomic
    ++counter;
#else
    ++counter;
#endif
}
inline long long& trace_promotions() {
    static long long value = 0;
    return value;
}
inline long long& trace_heap_selections() {
    static long long value = 0;
    return value;
}
inline long long& trace_heap_buckets() {
    static long long value = 0;
    return value;
}
// The low-key index's path counters, for the same non-vacuity purpose:
// thresholds sampled (usable or not), row rescans answered by a marked
// candidate (a selection routine, so the bump is the atomic one), and low-key
// queues that queued their deferred rows.
inline long long& trace_low_marks() {
    static long long value = 0;
    return value;
}
inline long long& trace_low_row_hits() {
    static long long value = 0;
    return value;
}
inline long long& trace_low_spills() {
    static long long value = 0;
    return value;
}
// Verification-only scan gate for decoders built while it is set (a NaN leaves
// the shipped gate): the parity suites run their corpora a second time with a
// negative gate, which marks every shot, so their small matrices drive the
// index against the same oracles.
inline double& trace_low_index_gate() {
    static double value = std::numeric_limits<double>::quiet_NaN();
    return value;
}

// Verification-only fault injection, and why the decoder carries a hook for
// it. A worker's throw is a real path with real obligations: the exception
// is parked under a critical section, the round loop turns into an Abort at
// the next single, the team joins, and only then is it rethrown, with the
// solve's witnesses still standing so an adapter's scope-guarded readback has
// something true to read. Nothing a caller can pass makes a selection throw:
// the routine reads shared immutable graph data and writes its own cluster,
// so there is no input that reaches it and no allocation a test can fail on
// demand. Arming a counter is the only deterministic way to drive that path,
// and it lives under the same test-only macro as the trace itself, which no
// library build, CMake option or public setting ever defines: with the macro
// undefined the hook, the counter and the call site all compile away.
//
// Set the countdown to N to make the (N+1)-th selection of the next solve
// throw; -1 (the default) arms nothing. The decrement is atomic because the
// selections it counts run on a team.
inline long long& trace_fault_countdown() {
    static long long value = -1;
    return value;
}
inline void trace_maybe_fault() {
    long long& countdown = trace_fault_countdown();
    long long taken = -1;
#ifdef _OPENMP
    // Disarmed is the case that matters for cost: nothing writes the counter
    // then, so one relaxed load per selection ends it and the team never
    // contends on a shared line.
#pragma omp atomic read
    taken = countdown;
    if (taken < 0) {
        return;
    }
#pragma omp atomic capture
    {
        taken = countdown;
        countdown = countdown - 1;
    }
#else
    if (countdown < 0) {
        return;
    }
    taken = countdown;
    countdown = countdown - 1;
#endif
    if (taken == 0) {
        LDPC_THROW("injected cluster-selection fault");
    }
}
#endif

// The refinement's whole state, behind one pointer that is null when the
// keyword is off: the shared weights, the constants, and the solve's arena
// of witnesses as index runs in capture order, with the per-cluster flags.
// Every buffer is grow-only and bounded by the arena's captures times the
// largest cluster, or by the check count (row_next); it is released with the
// decoder.
struct RefineState {
    std::shared_ptr<const std::vector<std::int64_t>> weights;
    RefineConstants constants;
    std::vector<int> run_bits;   // the columns of every witness, concatenated
    std::vector<size_t> run_end; // witness i is run_bits[run_end[i - 1], run_end[i])
    std::vector<int> run_owner;  // the cluster holding witness i; -1 when dead
    std::vector<uint8_t> gated;  // a cluster slot passed the gate
    std::vector<int> held;       // live witnesses a cluster slot holds
    std::vector<int> grown;      // second-stage admissions a cluster slot spent
    std::vector<int> round;      // the collecting cluster ids of the current round
    std::vector<RowNext> row_next;  // per check, the growth scan's runner-up
    int captures = 0;            // witnesses captured this solve, never decremented
    bool full = false;           // a capture would exceed the arena
    bool growing = false;        // inside the second-stage growth
    int bucket_limit = 0;        // the bucket width a growth selection takes (0: bits_per_step)
    // Statistics of the last solve (read by the owners' counters).
    int collecting = 0;
    long long admissions = 0;
    long long moves = 0;

    // A solve starts with an empty arena and zero statistics.
    void clear_solve() noexcept {
        run_bits.clear();
        run_end.clear();
        run_owner.clear();
        captures = 0;
        full = false;
        collecting = 0;
        admissions = 0;
        moves = 0;
    }

    std::size_t retained_bytes() const noexcept {
        return gf2_retained_bytes(run_bits) + gf2_retained_bytes(run_end) +
               gf2_retained_bytes(run_owner) + gf2_retained_bytes(gated) +
               gf2_retained_bytes(held) + gf2_retained_bytes(grown) +
               gf2_retained_bytes(round) + gf2_retained_bytes(row_next);
    }
};

}  // namespace lsd_detail

#ifdef LDPC_LSD_TRACE
#define LDPC_LSD_TRACE_PUSH(...) trace_push({__VA_ARGS__})
#else
#define LDPC_LSD_TRACE_PUSH(...)  \
    do {                          \
    } while (false)
#endif

template <typename T>
class LsdDecoder {
    friend struct detail::WindowMatrixAccess;
    friend struct detail::HigherOrderAccess;  // higher_order/higher_order_decoder.hpp: reads the clusters before the trim
public:
    struct CloneTag {};

    explicit LsdDecoder(const PCM& pcm, LsdOptions<T> options = {})
        : LsdDecoder(pcm, options, kLsdRefineMax) {}
    LsdDecoder(const LsdDecoder& src, CloneTag);

    void set_channel_probs(const std::vector<T>& channel_probs);
    void set_channel_llrs(const std::vector<T>& llrs);
    // As BpDecoder::update_llrs(), with the greatest finite value for a bound.
    void update_llrs(std::span<const float> llrs) { load_llrs(llrs); }
    void update_llrs(std::span<const double> llrs) { load_llrs(llrs); }
    // The refinement's prior weights (fixed point, one per column, shared
    // with every worker clone) and the owner's constants. Inert, and nothing
    // is allocated, while options().lsd_refine is 0.
    void set_refine_priors(std::shared_ptr<const std::vector<std::int64_t>> weights,
                           lsd_detail::RefineConstants constants);
    // Whether the solves from now on refine (options().lsd_refine > 0) or end at order 0.
    void set_refine(bool on) noexcept {
        refines_ = on;
        ++config_version_;
    }
    // The last solve's refinement statistics; null if off or after a request-only state.
    const lsd_detail::RefineState* refine_state() const noexcept { return refine_.get(); }

    const std::vector<uint8_t>& solve(const std::vector<uint8_t>& syndrome,
                                      const std::vector<T>& llrs);
    const std::vector<uint8_t>& decode(const std::vector<uint8_t>& syndrome);
    DecodeResult decode(const DecodeRequest<T>& request);

    void set_logical_observables(const PCM& logical_pcm, bool enable_logical_only = true) {
        detail::StandaloneRepairBatch::set_logical_observables(*this, logical_pcm, enable_logical_only);
    }
    void clear_logical_observables();
    bool has_logical_observables() const noexcept { return logical_enabled_; }
    int logical_observable_count() const noexcept { return logical_enabled_ ? num_logicals_ : 0; }
    bool get_logical_only() const noexcept { return logical_only_; }
    void set_logical_only(bool enabled) {
        logical_only_ = enabled;
        ++config_version_;
    }
    const std::vector<uint8_t>& solve_logical(const std::vector<uint8_t>& syndrome,
                                              const std::vector<T>& llrs);
    const std::vector<uint8_t>& decode_logical(
        const std::vector<uint8_t>& syndrome);

    // Batch decode entry points (core/detail/standalone_repair_batch.hpp).
    void batch_decode(const std::vector<std::vector<uint8_t>>& syndromes,
                      std::vector<std::vector<uint8_t>>& out_decodings,
                      int num_threads = 0) {
        detail::StandaloneRepairBatch::nested(*this, syndromes, out_decodings, num_threads, false);
    }
    void batch_decode_logical(const std::vector<std::vector<uint8_t>>& syndromes,
                              std::vector<std::vector<uint8_t>>& out_logicals,
                              int num_threads = 0) {
        detail::StandaloneRepairBatch::nested(*this, syndromes, out_logicals, num_threads, true);
    }
#ifdef LDPC_LSD_TRACE
    // Install (or clear, with nullptr) the verification trace sink.
    void set_trace_sink(std::vector<long long>* sink) { trace_sink_ = sink; }
#endif

    bool last_satisfied() const noexcept { return last_satisfied_; }
    int bit_count() const noexcept { return data_->bit_count; }
    int check_count() const noexcept { return data_->check_count; }
    const LsdOptions<T>& options() const noexcept { return options_; }

    int batch_worker_pool_size() const noexcept {
        return tls_pool_.constructed();
    }
    int batch_worker_active_workers() const noexcept {
        return tls_pool_.active();
    }
    uint64_t batch_worker_pool_growth_count() const noexcept {
        return tls_pool_.growth_events();
    }
    int batch_worker_pool_cap() const noexcept { return tls_pool_.cap(); }
    // The configured clone-pool byte budget, as
    // given: 0 is the scaled default.
    size_t repair_pool_budget_bytes() const noexcept {
        return options_.repair_pool_budget_bytes;
    }
    // The sentence the last admission declined by when its retained-memory
    // budget priced fewer clones than the call asked for; empty when it did
    // not. `repair_pool_budget_bytes` is what a caller changes to move it.
    const char* batch_worker_budget_decline_reason() const noexcept {
        return batch_worker_budget_decline_reason_;
    }
    // The narrowing record of the last batch (runtime::TeamNarrowing): set
    // when the pool's byte budget admitted fewer workers than the call asked
    // for (zero clones: the owner alone), empty otherwise and before any batch.
    const runtime::TeamNarrowing& last_batch_team_narrowing() const noexcept {
        return last_batch_team_narrowing_;
    }

private:
    // The prevalidated seam. Public `solve` / `solve_logical` validate the
    // syndrome contract (`syndrome_detail::validate`: length and binary entries)
    // and soft inputs (`check_soft_input`: their number and an O(N) LLR
    // finiteness scan), then call `run_solve_prevalidated`. Callers that
    // already validated inputs once (BP+LSD pipelines, the ensemble LSD-0
    // adapter, and StandaloneRepairBatch) enter `run_solve_prevalidated`
    // directly, avoiding a redundant per-shot finiteness scan.
    //
    // The prevalidated entries take borrowed spans for both inputs: a batch
    // caller hands out one syndrome row and one compact aggregate-LLR row and
    // has no vector object for either. Vectors convert to those views
    // implicitly, so the public/owner callers read the same bytes through the
    // same indices. Every solve is synchronous; neither span is retained.
    void check_soft_input(std::span<const T> llrs, std::size_t shots = 1) const;

    // The BP+LSD-0 body calls the prevalidated and cluster-parallel solves;
    // its public class reads the cluster-team witnesses.
    friend class detail::MaintainedPipelineCore<detail::BpLsdFamily<T>>;
    friend class BpLsdDecoder<T>;
    // The direct inter-frame pipelines reach these entries only through their
    // private double-precision policy in pipelines/order0_policy.hpp.
    friend class detail::Order0Policy<LsdDecoder<double>>;
    // The serial-ensemble pipelines reach this decoder only through the narrow
    // adapter in pipelines/detail/ensemble_postprocess_driver.hpp, which
    // exposes solve / solve_logical / last_satisfied / clone / name and
    // nothing else. Sector composition prices its one shared terminal pool with
    // this solver's complete retained-byte ceiling through the same adapter
    // (`retained_byte_ceiling()`).
    friend class detail::LsdSolverAdapter<T>;
    // The verification key to the private cluster-parallel entry below. It is
    // a detail type in an internal header; only the ensemble pipelines'
    // tail_solver selects the same private entry, never as a separately
    // callable solve mode.
    friend struct lsd_detail::ClusterParallelAccess;

    bool run_solve_prevalidated(detail::SyndromeView syndrome,
                                std::span<const T> llrs);
    // Publish the correction. `satisfied` is the exact certificate of the
    // wavefront's clusters or the global fallback, which debug and trace
    // builds prove.
    bool finish_solve(detail::SyndromeView syndrome, bool satisfied);
    const std::vector<uint8_t>& solve_prevalidated(
        detail::SyndromeView syndrome,
        std::span<const T> llrs);
    const std::vector<uint8_t>& solve_logical_prevalidated(
        detail::SyndromeView syndrome,
        std::span<const T> llrs);

    // The cluster-parallel entries.
    //
    // Same decoder, same decisions, one round phase moved onto a team: per
    // round the serial step applies the previous round's selections in
    // ascending cluster id and freezes the next snapshot, and the workers only
    // choose, each into its own cluster's slot and its own scratch. Merges,
    // ownership mutation and every GF(2) basis mutation stay serial, so the
    // decision trace is the serial decision trace, byte for byte, which is
    // what tests/cpp/lsd_solver_parity.cpp asserts.
    // `thread_budget` is an upper bound: the entry falls back
    // to the serial solve when the budget is one, when OpenMP is absent, when
    // it is already inside a parallel region (this decoder never nests), or
    // when no round reaches the work gate.
    //
    // The three budgets a caller can state.
    //   1: one worker: the serial solve, said explicitly.
    //   >1: an explicit maximum, independent of OMP_NUM_THREADS.
    //   <=0: the OpenMP runtime's default.
    // The last two are bounded by the process worker budget and by the available
    // physical cores where known. A spinning SMT sibling competes with the
    // wavefront's dependent selection chain on the same core.
    static constexpr int kUnspecifiedThreadBudget = 0;
    bool run_solve_prevalidated_parallel(detail::SyndromeView syndrome,
                                         std::span<const T> llrs,
                                         int thread_budget);
    const std::vector<uint8_t>& solve_prevalidated_parallel(
        detail::SyndromeView syndrome,
        std::span<const T> llrs,
        int thread_budget);
    const std::vector<uint8_t>& solve_logical_prevalidated_parallel(
        detail::SyndromeView syndrome,
        std::span<const T> llrs,
        int thread_budget);
    bool run_wavefront_parallel(detail::SyndromeView syndrome,
                                std::span<const T> llrs,
                                int workers, int thread_budget);
    int resolve_parallel_workers(int thread_budget) const noexcept;
    // Work gate summary. Scan work is the boundary checks weighted by the
    // matrix's mean row degree. Heap occupancy is tracked separately because
    // it is useful work only when the largest heap earns an exact shard split;
    // an unsharded lazy heap merely cleans and peeks its top.
    lsd_detail::ParallelRoundWork frozen_work_estimate() const noexcept;
    void prepare_worker_slots(int workers);
    // Work-gate threshold in candidate visits. A round must have enough total
    // work and either real boundary scans or a shardable large heap.
    // Recheck after each serial round; admission changes execution only.
    // The threshold rests on timings and changes no output.
    static constexpr double kClusterParallelWorkGate = 6000.0;
    static constexpr size_t kMinParallelClusters = 2;
    const lsd_detail::ParallelSolveStats& parallel_stats() const noexcept {
        return parallel_stats_;
    }
    // The dispatch witness, and why it has to exist. The parallel solve
    // publishes the serial solve's bytes by construction, so an output
    // comparison cannot tell a budget that was spent from one that was
    // silently burned: wrapping this entry in a serialised OpenMP region would
    // trip the nesting guard below, run the ordinary serial solve, publish the
    // same bytes and pass every byte test ever written for it. Shared batch
    // drivers avoid opening such one-worker regions; these witnesses say what
    // the last solve actually did and are what a route test must assert:
    //
    //   granted: the budget survived resolve_parallel_workers(): OpenMP is
    //     built in, the call arrived at nesting level zero and the machine has
    //     more than one processor, so the cluster-parallel wavefront ran. This
    //     is the dispatch property, and it does not depend on the shot.
    //   team: some round's frozen snapshot reached the work gate and a
    //     team was really opened. This is the work property: it depends on the
    //     shot, and small shots correctly never open one.
    //
    // Both describe the last solve and are cleared with the rest of the shape
    // in seed_wavefront(), so they read false after a serial solve and cannot
    // carry a previous shot's answer. The pipelines' adapter (a friend, see
    // decoders/pipelines/detail/ensemble_postprocess_driver.hpp) accumulates
    // them into its own per-call counters; nothing here decides anything on
    // them.
    bool last_parallel_budget_granted() const noexcept {
        return parallel_stats_.workers > 1;
    }
    bool last_parallel_team_opened() const noexcept {
        return parallel_stats_.team_opened;
    }
    // The resolved width, which is the third thing a route test needs and the
    // one neither flag above can carry: an unspecified budget has no width
    // until this decoder gives it one, and a granted budget that resolved to
    // the SMT-logical count is a regression that reads exactly like a granted
    // budget that resolved to the core count. Recorded for the last solve,
    // cleared with the rest of the shape, and recorded before the clean-
    // syndrome early return, so a zero-target solve
    // reports the budget it was really handed.
    int last_parallel_worker_width() const noexcept {
        return parallel_stats_.workers;
    }
    // Unlike the resolved request above, this is the width OpenMP actually
    // admitted inside the cluster region. Runtimes may contract a requested
    // team, so a latency route must read this value before claiming that more
    // than one worker ran. Zero means that no cluster team opened.
    int last_parallel_actual_worker_width() const noexcept {
        return parallel_stats_.team_opened ? parallel_stats_.team_size : 0;
    }
    void set_cluster_parallel_gate(double gate) noexcept {
        cluster_parallel_gate_ = gate;
    }

    bool run_wavefront(detail::SyndromeView syndrome,
                       std::span<const T> llrs);
    // The three pieces of a wavefront, split out so the serial loop and the
    // cluster-parallel loop run the same code.
    bool seed_wavefront(detail::SyndromeView syndrome,
                        std::span<const T> llrs);
    // One serial round boundary. With `apply_previous`, it first emits the
    // previous round's selection trace and applies those selections in
    // ascending cluster id; then it resets the selection slots, performs the
    // scan-to-heap promotions (the only selection-side writer of the shared
    // queued stamps, which is why it is here and not in the workers), and
    // freezes this round's invalid-cluster snapshot into frozen_ids_.
    lsd_detail::RoundPhase wavefront_step(detail::SyndromeView syndrome,
                                          std::span<const T> llrs,
                                          bool apply_previous);
    // Choose one frozen cluster's candidate or candidate bucket. Reads shared
    // immutable data plus growth_keys_; writes only this cluster's own state and
    // its own selection slot, so two workers on two frozen clusters cannot
    // observe each other.
    void select_for_cluster(int cluster_id, lsd_detail::SelectionScratch& scratch);
    // ---- sharded selection of the round's dominant cluster ----------------
    //
    // Why it is here. With the comparator inlined, one
    // cluster's selection is what a round costs, and on hard shots the frozen
    // snapshot holds few clusters with the candidate mass in one merged giant
    // cluster, so the round's makespan is that cluster's heap peek while the
    // rest of the team waits. Splitting that heap
    // is what widens the critical path.
    //
    // Restore one heap per shard, peek all of them on the team, take the
    // minimum of the tops. Each worker owns its shard outright (it is the
    // only reader and the only writer), so there is nothing to synchronise
    // inside the round beyond the barrier the selection phase already had.
    void split_cluster_into_shards(lsd_detail::Cluster& cluster, int shards);
    // Clean one shard's stale top and peek it: 1 and `out` written when the
    // shard still holds a live candidate, 0 when it is empty.
    int peek_shard(lsd_detail::Cluster& cluster, size_t shard,
                   lsd_detail::CandidateEntry& out);
    void select_heap_shard(int cluster_id, int shard);
    // Fold the shards' tops into the target's selection slot. Runs in the
    // serial round step, before it applies anything.
    void reduce_shard_selection();
    // This round's dominant cluster, split on first use. Serial: it is called
    // from the round step, which is the only place the snapshot is complete.
    void choose_shard_target();
    double cluster_work(const lsd_detail::Cluster& cluster) const noexcept;
    // How much a cluster's selection has to be worth before its heap is split.
    // In candidate visits, the same unit as the team's own work gate.
    //
    // Below it the shards hold a few entries each, so a round would
    // pay one task a shard and save less than that on the peek it
    // divides. A shot hard enough to open a team has a dominant cluster
    // of tens of thousands of entries, far above the gate, so the
    // split serves that cluster and leaves every small heap whole.
    // The gate moves the time of a solve and none of its decisions,
    // since the shards' tops reduce to the heap's top.
    static constexpr double kShardWorkGate = 8192.0;
    double shard_gate_ = kShardWorkGate;
    // This round's sharded cluster, or -1. Written by the serial round step,
    // read by every worker after that step's barrier.
    int shard_target_ = -1;
    // The shard count of this solve: the width the team was opened at, fixed
    // for the solve because the team is.
    int shard_width_ = 0;
    std::vector<lsd_detail::ShardResult> shard_results_;
    bool finish_wavefront(detail::SyndromeView syndrome,
                          std::span<const T> llrs);
    bool run_global_fallback(detail::SyndromeView syndrome,
                             std::span<const T> llrs);
    // The second stage on the scattered order-0 correction: the gate, the
    // extra growth with witness capture, and the descent (see RefineState).
    void refine_after_order0(detail::SyndromeView syndrome, std::span<const T> llrs);
    // Its three steps, which a higher order takes after its search
    // (HigherOrderAccess): the gate on what decoding_ holds, the growth of the
    // clusters that pass it, and the descent over their witnesses.
    bool refine_gate();
    void refine_descend();
    // The second-stage growth: ordinary LSD-0 rounds over the collecting
    // clusters, capturing the witnesses their admissions produce.
    void refine_grow(detail::SyndromeView syndrome, std::span<const T> llrs);
    // A merge inside the growth: the absorbed cluster's witnesses follow a
    // collecting survivor and die under a quiet one.
    void refine_merge(int base_id, int absorbed_id) noexcept;
    // add_column with the refinement's capture (see refine_grow).
    bool admit_column(lsd_detail::Cluster& cluster, int cluster_id, int bit);
    // The correction, in bytes and in the words the logical projection reads:
    // every change is made to both.
    void clear_correction() noexcept {
        std::fill(decoding_.begin(), decoding_.end(), 0U);
        std::fill(correction_words_.begin(), correction_words_.end(), 0ULL);
    }
    void toggle_correction(int bit) noexcept {
        decoding_[static_cast<size_t>(bit)] ^= 1U;
        gf2_toggle_bit(correction_words_.data(), bit);
    }
    // H x = s, as debug and trace builds prove it.
    bool correction_satisfies(detail::SyndromeView syndrome) const;

    // Per-shot bookkeeping. begin_shot() fills growth_keys_ and bumps epoch_,
    // which is what makes check_owner_/check_stamp_ and queued_ live again
    // without a fill of their own; in_boundary_ is cleared per check at
    // adoption, which is the only way a check enters a boundary list.
    void begin_shot(std::span<const T> llrs);
    int check_owner(int check) const noexcept;
    // Whether a cluster owns `bit`, and which one (-1: none), by its checks.
    bool owned(int bit) const noexcept {
        return growth_keys_[static_cast<size_t>(bit)] == lsd_detail::kOwnedKey<T>;
    }
    int bit_owner(int bit) const noexcept {
        return owned(bit) ? check_owner(data_->col_ind[static_cast<size_t>(data_->col_ptr[static_cast<size_t>(bit)])]) : -1;
    }
    // Ask for the checks of a column that may join next.
    void expect_column(int bit) const noexcept {
        LDPC_PREFETCH(data_->col_ind.data() + data_->col_ptr[static_cast<size_t>(bit)]);
    }
    // Take ownership of a previously unowned check. The caller has already
    // established check_owner(check) < 0.
    void adopt_check(int check, int id) noexcept;
    // Reassign a check already live this epoch to a new owner (the merge path:
    // the check's stamp is already current, only the owner field changes),
    // without touching in_boundary_.
    void set_check_owner(int check, int id) noexcept;

    // The packed-GF(2) word primitives are gf2_xor_row / gf2_set_bit /
    // gf2_get_bit from the gf2_dense.hpp this header includes, so the OSD
    // path and this one index one definition of the bit layout.
    void reserve_cluster(lsd_detail::Cluster& cluster);
    // Adopt `check` into `cluster` for the first time this shot: the caller
    // has verified check_owner(check) < 0 and called adopt_check, so there is
    // nothing left to deduplicate. Folds the check's defect into the cluster's
    // elimination residual and, for a heap-active cluster, queues the
    // candidates its row reaches.
    void add_check_to_cluster(lsd_detail::Cluster& cluster,
                              int check,
                              bool boundary,
                              const detail::SyndromeView* syndrome);
    // kRunnerUp: the refinement's growth scan (refine_grow only), which picks
    // from the cluster's RowMinima, keeps each rescanned row's runner-up in
    // RefineState::row_next and leaves boundary_checks whole.
    template <bool kRunnerUp = false>
    int find_best_candidate(lsd_detail::Cluster& cluster);
    static void validate_options(const LsdOptions<T>& options, int refine_max);
    // The owner's refinement bound (lsd_options.hpp): kLsdRefineMax through the public constructor; the CPU
    // sector-passing decoder builds its own solvers at kSectorLsdRefineMax through LsdSolverAdapter.
    LsdDecoder(const PCM& pcm, LsdOptions<T> options, int refine_max);
    // Scan-path bucket selection: the bits_per_step cheapest distinct
    // candidates by insertion in (key, rank, bit) order, exactly the sequence
    // the heap bucket pops for the same candidate multiset.
    void collect_candidate_bucket(lsd_detail::Cluster& cluster,
                                  std::vector<int>& selected_bits,
                                  lsd_detail::SelectionScratch& scratch);
    // Heap-path selection. heap_best_candidate cleans stale entries off the
    // top and peeks, so an admission frustrated by a merge elsewhere in the
    // round loses nothing. heap_collect_bucket pops its distinct candidates
    // and pushes every live one straight back, so the heap is never left
    // missing a candidate the apply phase declined to consume.
    int heap_best_candidate(lsd_detail::Cluster& cluster);
    void heap_collect_bucket(lsd_detail::Cluster& cluster,
                             std::vector<int>& selected_bits,
                             lsd_detail::SelectionScratch& scratch);
    // The low-key index. sample_low_key takes a threshold, an order statistic
    // of a sample of the row; a bit with a key before it is marked. A shot past
    // the scan gate (low_scan_pays) takes the scan threshold at seeding and
    // keeps every row's cheapest marked bits (mark_low_rows), which its row
    // rescans try before they walk the row. A serial single-bit solve takes
    // the queue threshold at its first heap promotion, and its heaps queue
    // marked candidates only until queue_deferred_rows queues the rest.
    // Selection returns the same bit either way (the argument is on
    // sample_low_key).
    bool sample_low_key(std::span<const T> llrs, size_t per_defect, T& tau) const;
    void mark_low_rows(std::span<const T> llrs);
    bool low_scan_pays() const noexcept;
    bool marked_minimum(int check, lsd_detail::RowBest<T>& row) const noexcept;
    bool marked_pair(int check, lsd_detail::RowBest<T>& row,
                     int& next_bit) const noexcept;
    void queue_deferred_rows(lsd_detail::Cluster& cluster);
    // The scan gate: rows of at least kLowIndexRowWeight bits on average, and
    // defects x mean row weight of at least this share of the keys the index
    // reads, a sampled key counted kLowIndexSampleCost times.
    static constexpr double kLowIndexGate = 0.1;
    static constexpr double kLowIndexRowWeight = 128.0;
    static constexpr double kLowIndexSampleCost = 4.0;
    // The evenly spaced keys the thresholds are order statistics of, and the
    // highest order statistic a threshold takes.
    static constexpr size_t kLowIndexSamples = 512;
    static constexpr size_t kLowIndexMaxRank = 64;
    // The marked bits a defect each threshold aims at: the scans keep the
    // cheapest few a row, the heaps queue every one.
    static constexpr size_t kLowKeysPerDefect = 2;
    static constexpr size_t kLowQueueKeysPerDefect = 8;
    // The keys the marking pass tests at once for "none marked".
    static constexpr size_t kLowIndexBlock = 64;
    void heapify_candidates(lsd_detail::Cluster& cluster);
    static void heapify_range(std::vector<lsd_detail::CandidateEntry>& heap,
                              size_t& clean_slot);
    // One final boundary scan that queues every current candidate, with the
    // same pruning side effects the scan selection would have had, then marks
    // the cluster heap_active.
    void promote_cluster_to_heap(lsd_detail::Cluster& cluster,
                                 std::span<const T> llrs);
    // Queue every candidate reachable from `check` (heap-mode clusters only).
    void push_row_candidates(lsd_detail::Cluster& cluster, int check);
    static constexpr size_t kHeapPromoteBoundary = 16;
    // The single-bit scan's threshold. It keeps one minimum per boundary row, so
    // a pick costs one pass over the rows, and promoting pushes every edge of
    // them. A heap earns that back only on clusters that go on growing.
    static constexpr size_t kHeapPromoteRows = 64;
    // Largest bits_per_step whose small clusters keep the insertion scan up to
    // kHeapPromoteBoundary; a wider bucket promotes at its first selection,
    // where K heap pops beat an O(candidates x K) insertion.
    static constexpr int kBucketScanMaxStep = 8;
    // Candidate capacity allowance per check, pooled across all cluster slots
    // of this decoder. Solve-exit trimming preserves slot buffers up to this
    // size first, then parks the larger ones as candidate spares and keeps the
    // spares within the remaining allowance: this exit's in slot order, then
    // the earlier ones (merge losers', older exits'). This bounds total
    // retained candidate storage while letting a recurring large cluster reuse
    // the capacity whatever slot it forms in.
    static constexpr size_t kCandidateRetainCapacity = 1024;
    bool apply_growth_step(int cluster_id,
                           int chosen_bit,
                           detail::SyndromeView syndrome,
                           std::span<const T> llrs);
    bool apply_candidate_bucket(int cluster_id,
                                const std::vector<int>& selected_bits,
                                detail::SyndromeView syndrome,
                                std::span<const T> llrs);
    void scatter_cluster_solution(const lsd_detail::Cluster& cluster);
    // --- small-cluster enumeration (small_cluster_enum_max_bits > 0 only) ---
    // Decide an enumerable cluster's validity by a dense single-word Gaussian
    // elimination over cluster-local check indices, and on validity choose the
    // minimum total-LLR member of its solution coset into cluster.enum_solution.
    bool enum_validate(lsd_detail::Cluster& cluster, std::span<const T> llrs);
    // Leave enumeration for this cluster: replay every member column into the
    // incremental solver once, after which it is an ordinary cluster.
    void promote_enum_to_solver(lsd_detail::Cluster& cluster);
    int tie_rank(int bit) const noexcept;

    void reset_cluster(lsd_detail::Cluster& cluster, int id);
    // Per-clone workspace allocation, shared by the two constructors.
    void allocate_shot_state();

#ifdef LDPC_LSD_TRACE
    void trace_push(std::initializer_list<long long> values) {
        if (trace_sink_ == nullptr) {
            return;
        }
        for (long long value : values) {
            trace_sink_->push_back(value);
        }
    }
    void trace_push_pivots(const Gf2ColumnEchelonSolver& solver) {
        if (trace_sink_ == nullptr) {
            return;
        }
        for (int index = 0; index < solver.basis_size(); ++index) {
            trace_sink_->push_back(solver.pivot_at(index));
        }
    }
    void trace_push_bits(const std::vector<int>& bits) {
        if (trace_sink_ == nullptr) {
            return;
        }
        for (int bit : bits) {
            trace_sink_->push_back(bit);
        }
    }
    std::vector<long long>* trace_sink_ = nullptr;
    int trace_round_ = 0;
#endif
    int prepare_tls(int thread_count, size_t shots);

    // The flat batch entry point. Private, like every other flat entry in this
    // tree: the language binding reaches it through detail::FlatBatchAccess,
    // so the shipped nested signatures gain no flat overload. Its contract is
    // the standalone families' one (core/detail/standalone_repair_batch.hpp);
    // `satisfied` takes the solve's own `last_satisfied()` (the solve's
    // certificate held), the flag the binding publishes as the shot's proof.
    void batch_decode_flat(detail::SyndromeRowsView syndromes,
                           detail::MutableRowsView out,
                           int num_threads,
                           bool logical_output,
                           bool binary_validated = false,
                           std::uint8_t* satisfied = nullptr,
                           std::span<const T> llrs = {}) {
        detail::StandaloneRepairBatch::flat(*this, syndromes, out, num_threads, logical_output,
                                            binary_validated, satisfied, llrs);
    }
    friend struct detail::FlatBatchAccess;
    friend struct detail::StandaloneRepairBatch;
    // Counted retained payload, a lower bound: every cluster
    // slot's member lists, candidate buffer and
    // elimination core, the shared basis pool, the global fallback solver,
    // merge/shard scratch and optional enumeration buffers, counted at
    // capacity even when cleared. The admission ceiling is separate. Shared
    // immutable data is charged by the owner once.
    size_t retained_bytes() const noexcept {
        size_t bytes = gf2_retained_bytes(channel_llrs_) +
                       gf2_retained_bytes(request_llrs_scratch_) +
                       clusters_.capacity() * sizeof(lsd_detail::Cluster) +
                       gf2_retained_bytes(basis_pool_) +
                       gf2_retained_bytes(check_owner_) +
                       gf2_retained_bytes(check_stamp_) +
                       gf2_retained_bytes(row_best_) +
                       gf2_retained_bytes(in_boundary_) +
                       gf2_retained_bytes(queued_) +
                       gf2_retained_bytes(growth_keys_) +
                       gf2_retained_bytes(selected_bits_) +
                       gf2_retained_bytes(correction_words_) +
                       gf2_retained_bytes(decoding_) +
                       gf2_retained_bytes(logical_decoding_) +
                       fallback_solver_.retained_bytes() +
                       gf2_retained_bytes(fallback_order_) +
                       gf2_retained_bytes(fallback_bits_) +
                       gf2_retained_bytes(merge_ids_) +
                       gf2_retained_bytes(shard_results_) +
                       gf2_retained_bytes(enum_stamp_) +
                       gf2_retained_bytes(enum_pos_) +
                       gf2_retained_bytes(enum_replay_) +
                       gf2_retained_bytes(frozen_ids_) +
                       gf2_retained_bytes(round_ids_) +
                       gf2_retained_bytes(round_merged_) +
                       gf2_retained_bytes(low_rows_) +
                       gf2_retained_bytes(scratch_.entries) +
                       gf2_retained_bytes(scratch_.popped) +
                       selected_buckets_.capacity() *
                           sizeof(std::vector<int>) +
                       candidate_spares_.capacity() *
                           sizeof(std::vector<lsd_detail::CandidateEntry>);
        for (const std::vector<lsd_detail::CandidateEntry>& spare : candidate_spares_) {
            bytes += gf2_retained_bytes(spare);
        }
        bytes += basis_spares_.capacity() * sizeof(std::vector<Gf2BasisVector>);
        for (const std::vector<Gf2BasisVector>& spare : basis_spares_) {
            bytes += gf2_retained_bytes(spare);
        }
        for (const auto* spares : {&bits_spares_, &checks_spares_, &boundary_spares_}) {
            bytes += spares->capacity() * sizeof(std::vector<int>);
            for (const std::vector<int>& spare : *spares) {
                bytes += gf2_retained_bytes(spare);
            }
        }
        if (refine_) bytes += sizeof(lsd_detail::RefineState) + refine_->retained_bytes() + minima_bytes();
        for (const lsd_detail::Cluster& cluster : clusters_) {
            bytes += gf2_retained_bytes(cluster.bits) +
                     gf2_retained_bytes(cluster.checks) +
                     gf2_retained_bytes(cluster.boundary_checks) +
                     gf2_retained_bytes(cluster.defects) +
                     gf2_retained_bytes(cluster.candidates) +
                     cluster.shards.capacity() *
                         sizeof(std::vector<lsd_detail::CandidateEntry>) +
                     gf2_retained_bytes(cluster.shard_clean) +
                     cluster.solver.retained_bytes();
            for (const std::vector<lsd_detail::CandidateEntry>& shard :
                 cluster.shards) {
                bytes += gf2_retained_bytes(shard);
            }
        }
        for (const std::vector<int>& bucket : selected_buckets_) {
            bytes += gf2_retained_bytes(bucket);
        }
        bytes += worker_slots_.capacity() * sizeof(lsd_detail::WorkerSlot);
        for (const lsd_detail::WorkerSlot& slot : worker_slots_) {
            bytes += gf2_retained_bytes(slot.scratch.entries) +
                     gf2_retained_bytes(slot.scratch.popped);
        }
        return bytes;
    }

    // Complete post-exit mutable requested heap for one fixed-graph clone.
    // Lists/basis descriptors are charged across arbitrary solve histories;
    // a solve's basis records replace the last one's. This is distinct
    // from in-solve frontier growth and from shared/process/allocator owners.
    // Retained worker/logical capacities remain charged after smaller calls.
    // A clone under bounded retention is charged its trim's caps instead.
    size_t retained_byte_ceiling() const noexcept {
        return retention_caps_.bounded() ? retained_byte_ceiling_for(&retention_caps_)
                                         : retained_byte_ceiling_for(nullptr);
    }
    // The same ceiling for a clone of this decoder put under bounded
    // retention, which is what an additional worker's slot is priced at.
    size_t bounded_retained_byte_ceiling() const noexcept {
        const auto caps = lsd_detail::retention_caps(
            static_cast<size_t>(data_->check_count), static_cast<size_t>(data_->bit_count), kListKeep);
        return retained_byte_ceiling_for(&caps);
    }
    // Bounded retention, for an additional worker's clone (the configured
    // owner keeps the history-aware retention above): from here on every
    // solve exit trims the summed capacity of the slots' member lists and
    // basis descriptors to lsd_detail::retention_caps, so the clone's
    // post-exit heap is retained_byte_ceiling()'s bounded form. The trim
    // frees storage and never allocates; it changes no decision, since no
    // later read uses a slot's state after its solve exits.
    void bound_retention() noexcept {
        retention_caps_ = lsd_detail::retention_caps(
            static_cast<size_t>(data_->check_count), static_cast<size_t>(data_->bit_count), kListKeep);
        trim_to_retention_caps();
    }
    // The complete history price, or with `caps` the smaller of it and the
    // byte allowance's price: a trimmed clone frees only, so either bounds it.
    size_t retained_byte_ceiling_for(const lsd_detail::RetentionCaps* caps) const noexcept {
        if (caps != nullptr) return std::min(price_for(caps), price_for(nullptr));
        return price_for(nullptr);
    }
    size_t price_for(const lsd_detail::RetentionCaps* caps) const noexcept {
        const size_t checks = static_cast<size_t>(data_->check_count);
        const size_t bits = static_cast<size_t>(data_->bit_count);
        const size_t logicals = std::max(
            logical_decoding_.capacity(),
            static_cast<size_t>(std::max(0, num_logicals_)));
        const size_t workers = std::max(
            std::max(worker_slots_.capacity(), shard_results_.capacity()),
            static_cast<size_t>(std::max(tls_pool_.cap(),
                                        runtime::hardware_worker_budget())));
        const size_t order0 = lsd_detail::retained_heap_ceiling<T>(
            checks, bits, logicals, workers, kCandidateRetainCapacity,
            enum_x_ > 0, caps);
        // A bounded clone's refinement arena is inside the byte allowance.
        if (caps != nullptr) return refine_ ? detail::retained_ceiling_add(order0, sizeof(lsd_detail::RefineState)) : order0;
        if (!refine_) return order0;
        // The refinement's arena under the same 4x growth rule: at most
        // `arena` captures of at most `bits` columns each, three
        // per-cluster-slot arrays, the per-check runner-ups and a slot's
        // row minima, which hold at most every check.
        const auto add = detail::retained_ceiling_add;
        const auto mul = detail::retained_ceiling_mul;
        const size_t arena = static_cast<size_t>(std::max(0, refine_->constants.arena)) + 1U;
        size_t refine = sizeof(lsd_detail::RefineState);
        refine = add(refine, mul(4U, mul(mul(arena, bits), sizeof(int))));
        refine = add(refine, mul(4U, mul(arena, sizeof(size_t) + sizeof(int))));
        refine = add(refine, mul(4U, mul(checks, 3U * sizeof(int) + sizeof(uint8_t) +
                                                 sizeof(lsd_detail::RowNext))));
        using Minima = lsd_detail::RowMinima<T>;
        const size_t images = add(checks, checks / Minima::kBlock + 1U);
        refine = add(refine, mul(4U, mul(checks, add(sizeof(Minima), mul(images, sizeof(typename Minima::Image))))));
        return add(order0, refine);
    }

    void trim_transient_retention() noexcept;
    // Bounded retention's solve-exit step (bound_retention above): release
    // spares, then slot buffers above the per-slot reserve from the last slot
    // down, then (only under caps below the reserves) any buffer, until each
    // family's summed capacity is within its cap.
    void trim_to_retention_caps() noexcept;
    // What the byte allowance holds (RetentionCaps::bytes): every cluster
    // slot's lists, candidates, shards and solver state, the spares, the basis
    // pool, the fallback solver's basis, the refinement's arena and the row
    // minima.
    size_t releasable_bytes() const noexcept;
    size_t minima_bytes() const noexcept {
        size_t bytes = gf2_retained_bytes(row_minima_);
        for (const auto& minima : row_minima_) bytes += gf2_retained_bytes(minima.images) + gf2_retained_bytes(minima.blocks);
        return bytes;
    }
    static size_t slot_bytes(const lsd_detail::Cluster& cluster) noexcept;
    // All-zero (unbounded) unless bound_retention() was called.
    lsd_detail::RetentionCaps retention_caps_{};

    std::shared_ptr<const lsd_detail::StaticData> data_;
    LsdOptions<T> options_;
    std::vector<T> channel_llrs_;
    template <typename Source>
    void load_llrs(std::span<const Source> llrs) {
        channel_detail::load_bounded_llrs(llrs, std::span<T>(channel_llrs_), std::numeric_limits<T>::max());
        weigh_channel_llrs();
        ++config_version_;
    }
    // The refinement's prior weights of channel_llrs_, where one runs.
    void weigh_channel_llrs();
    // Per-shot BSC -> LLR conversion storage for DecodeRequest. Kept separate
    // so a request cannot overwrite the configured standalone channel.
    std::vector<T> request_llrs_scratch_;

    std::shared_ptr<const detail::PackedLogicalProjectionPlan>
        logical_projection_plan_;
    int num_logicals_ = 0;
    bool logical_enabled_ = false;
    bool logical_only_ = false;

    // Cluster slots and their list/descriptor capacities stay warm: seeding
    // reuses the current prefix, and every use reconfigures the borrowed pool,
    // including after decoder move.
    //
    // History-aware retention (one clone). All C possible cluster slots are
    // charged independently for list capacities and basis descriptors; a
    // one-shot disjointness or merge-copy argument cannot price their combined
    // historical high-water marks. A merge loser's large buffers circulate as
    // spares (basis_spares_, the list spares), at most one a slot each, so the
    // same history bound covers slots and spares together. The reduced columns
    // lie in one shared pool, at most 2*min(C,N) of them a solve; descriptors
    // are separately charged.
    // Candidate capacity is pooled across slots rather than held per slot:
    // every buffer above kCandidateRetainCapacity parks as a candidate spare
    // when its cluster loses a merge or the solve exits, a growing heap takes
    // the best-fitting spare, and slots and spares share one cap after every
    // solve exit. Buckets and selection scratch have their own exit caps, and
    // every shard heap is released. Several clusters can be sharded across
    // different rounds, so the in-solve frontier bound must cover all possible
    // shard owners.
    //
    // retained_byte_ceiling() predicts post-exit mutable requested heap under
    // the verified standard-library growth rule; retained_bytes() measures the
    // actual capacities. Neither includes shared immutable plans, allocator
    // metadata, thread stacks or transient in-solve frontier storage. Repair
    // pool admission uses the ceiling and publishes a budget decline when the
    // additional-clone budget cannot admit the requested active prefix. Keep
    // repair_pool_budget_bytes and complete owner/process pricing separate.
    // Worker slots can remain after a wider cluster team; price their actual
    // capacity and the live hardware/frozen pool budget on later narrow calls.
    std::vector<lsd_detail::Cluster> clusters_;
    int live_clusters_ = 0;
    // Candidate spares: cleared heap buffers, shared by every cluster slot of
    // this clone. A buffer parks only while the spares' size is below their
    // reserved capacity (park_as_spare's guard), and that capacity is the slot
    // count, so the spares never outnumber the slots; a buffer that finds no
    // room is released. The trim may reserve, inside its exception guard.
    std::vector<std::vector<lsd_detail::CandidateEntry>> candidate_spares_;
    // The reduced columns of this clone's solvers, for one solve at a time.
    // Declared after clusters_, so it is destroyed before the solvers that
    // hold a raw pointer to it. That is safe only because no solver touches
    // pool_ from its destructor and every use path reconfigures first, which
    // rebinds the pointer. A solver that touched it there would need this
    // member above clusters_.
    Gf2BasisPool basis_pool_;
    // Spares of the slots' basis descriptors and member lists, with the same
    // lifetime rule as basis_pool_ (no solver touches its spares pointer from
    // its destructor, and every use reconfigures first). Lists and bases stay
    // with their slots across shots; a merge loser's, above kListKeep entries of capacity
    // (a basis: the solver's kSpareKeep generators), parks as a spare, and a
    // list or basis that outgrows its own buffer takes the best fit, so the
    // storage a merge frees is reused at once whatever slot grows next. Each
    // parks only below its reserved capacity, the slot count that seeding
    // reserves, so it never outnumbers the slots.
    static constexpr size_t kListKeep = 16;
    Gf2BasisSpares basis_spares_;
    std::vector<std::vector<int>> bits_spares_;
    std::vector<std::vector<int>> checks_spares_;
    std::vector<std::vector<int>> boundary_spares_;
    // Epoch-stamped check ownership: a check is live iff check_stamp_ equals
    // epoch_, so a shot reset costs O(defects).
    std::vector<int> check_owner_;
    std::vector<uint32_t> check_stamp_;
    // Per check, its boundary row's kept minimum this shot (find_best_candidate),
    // live when its stamp equals epoch_.
    std::vector<lsd_detail::RowBest<T>> row_best_;
    int tie_shift_ = 0;  // candidate_tie_shift, reduced to 0 <= shift < bit_count
    // Membership flag for the owning cluster's boundary_checks list, so
    // re-listing a check an earlier scan pruned is O(1). Cleared at
    // adoption, which bounds it to the live epoch.
    std::vector<uint8_t> in_boundary_;
    // Push dedup for the candidate heaps: queued_[bit] is live iff its stamp
    // equals epoch_, and then names the cluster that already queued the bit.
    std::vector<lsd_detail::QueuedSlot> queued_;
    uint32_t epoch_ = 0;
    // Per column, the bits its key orders by this shot, or kOwnedKey once a
    // cluster owns it. A column joins with every check it holds, so a row of a
    // cluster holds free columns and the cluster's own alone.
    std::vector<lsd_detail::KeyBits<T>> growth_keys_;
    std::vector<int> selected_bits_;
    std::vector<std::vector<int>> selected_buckets_;
    std::vector<uint64_t> correction_words_;
    std::vector<uint8_t> decoding_;
    std::vector<uint8_t> logical_decoding_;
    // Decoder-member elimination core used by run_global_fallback (no
    // per-call Cluster construction) plus the parallel list of bits that
    // contributed a fresh pivot, in insertion order.
    Gf2ColumnEchelonSolver fallback_solver_;
    std::vector<int> fallback_order_;
    std::vector<int> fallback_bits_;
    bool last_satisfied_ = false;

    // Growth scratch, decoder members so a growth round makes no allocations.
    // merge_ids_ cannot be a fixed-size array: LSD columns have unbounded
    // degree, so the number of distinct clusters one admitted bit meets is
    // not bounded.
    std::vector<int> merge_ids_;
    // Bucket scratch of the serial selection path: the scan path's sort/unique
    // buffer and the heap path's popped-and-restored entries.
    lsd_detail::SelectionScratch scratch_;
    // One slot per worker of the cluster-parallel team; grown to the widest
    // team this decoder has opened and then reused. Empty on a decoder that
    // never ran a parallel solve, which is every decoder on the default routes.
    std::vector<lsd_detail::WorkerSlot> worker_slots_;
    // This round's frozen snapshot: the ids of the clusters that were active
    // and invalid when the round opened, ascending. The serial wavefront uses
    // the same snapshot as the cluster-parallel executor.
    std::vector<int> frozen_ids_;
    // The round step's scratch: the ids its walk looks at (every seeded slot
    // in the first round, then the previous snapshot and the merge survivors),
    // and the survivors of the merges applied since the last step.
    std::vector<int> round_ids_;
    std::vector<int> round_merged_;
    // Cross-phase state of the round loop. Written only by the serial step,
    // read by every worker after that step's barrier; parked worker exceptions
    // are rethrown after the team joins.
    lsd_detail::RoundPhase phase_ = lsd_detail::RoundPhase::Done;
    std::exception_ptr worker_error_;
    lsd_detail::ParallelSolveStats parallel_stats_;
    // Selection shape of the current shot: more than one bit per step.
    // Constant per decoder, kept as a member so the round step and the
    // workers read one value.
    bool bucket_mode_ = false;
    // Mean row degree of H, the scan-mode cost weight of the cluster-parallel
    // admission gate.
    double mean_row_degree_ = 0.0;
    // The live work gate. It is kClusterParallelWorkGate on every decoder the
    // library builds; the verification and measurement drivers move it through
    // lsd_detail::ClusterParallelAccess: to zero, so that the exhaustive small-PCM
    // cases open a team, and across a sweep. No public surface reaches it.
    double cluster_parallel_gate_ = kClusterParallelWorkGate;
    // kHeapPromoteRows; the parity suites lower it so small matrices reach the
    // heap, which a threshold cannot change the answer of.
    size_t heap_promote_rows_ = kHeapPromoteRows;

    runtime::WorkerPool<LsdDecoder, detail::PoolRule> tls_pool_;
    uint64_t config_version_ = 0;
    uint64_t last_config_version_ = 0;
    // Written once per prepare_tls and read only by the property beside it;
    // placed after hot solve-loop members. A static string or empty: a clone
    // copies a pointer and owns nothing.
    const char* batch_worker_budget_decline_reason_ = "";
    runtime::TeamNarrowing last_batch_team_narrowing_{};
    // Small-cluster enumeration scratch, placed after hot solve-loop members:
    // a default decoder never reads it, and a caller that does is off the
    // default path.
    //
    // enum_x_ is the validated small_cluster_enum_max_bits (0 = the whole path
    // is off). enum_stamp_/enum_pos_ index a cluster's checks 0..c-1 for one
    // enum_validate call and are live iff their stamp equals enum_epoch_, so a
    // call costs O(cluster) and never a check_count-wide fill. enum_replay_
    // collects the bits a merge has to feed into the surviving solver when the
    // union stops being enumerable. All of it is written only from the round's
    // serial step (growth application and merges, which wavefront_step
    // performs for every cluster in ascending id whether the round's selection
    // ran on a team or not), never from a worker, so the cluster-parallel
    // dispatch shares none of it.
    int enum_x_ = 0;
    uint32_t enum_epoch_ = 0;
    std::vector<uint32_t> enum_stamp_;
    std::vector<int> enum_pos_;
    std::vector<int> enum_replay_;
    // The refinement's state, placed after hot solve-loop members: null
    // while lsd_refine is 0, so an order-0 decoder carries one null pointer.
    std::unique_ptr<lsd_detail::RefineState> refine_;
    bool refines_ = true;  // set_refine
    std::vector<lsd_detail::RowMinima<T>> row_minima_;  // a cluster slot's, while the refinement grows
    // The low-key index (sample_low_key), appended for the same layout reason.
    // low_tau_ and low_queue_tau_ are the shot's two thresholds
    // (low_queue_tried_ keeps a shot to one queue sample). low_rows_ holds, a
    // check, the cheapest bits
    // of its row with a key before low_tau_, written by mark_low_rows and
    // read-only from then to the next shot. low_scan_: this shot's row scans
    // read them. low_queue_: its heaps queue the candidates before
    // low_queue_tau_ first, which run_wavefront allows and the
    // cluster-parallel wavefront does not.
    // low_index_gate_ is kLowIndexGate; the parity suites set it negative so
    // small matrices use the index, which a gate cannot change the answer of.
    std::vector<lsd_detail::RowLow<T>> low_rows_;
    T low_tau_ = T(0);
    T low_queue_tau_ = T(0);
    bool low_queue_tried_ = false;
    bool low_scan_ = false;
    bool low_queue_ = false;
    bool low_queue_allowed_ = false;
#ifdef LDPC_LSD_TRACE
    double low_index_gate_ = std::isnan(lsd_detail::trace_low_index_gate())
                                 ? kLowIndexGate : lsd_detail::trace_low_index_gate();
#else
    double low_index_gate_ = kLowIndexGate;
#endif
};

}  // namespace ldpc

#include "lsd_decoder.tpp"

// The hook is an implementation detail of this header plus the .tpp above, and
// this is a public header: drop it again so it cannot leak into a translation
// unit that includes the decoder.
#undef LDPC_LSD_TRACE_PUSH

namespace ldpc {
static_assert(SyndromeDecoder<LsdDecoder<float>, float>,
              "LsdDecoder<float> must satisfy SyndromeDecoder");
static_assert(SyndromeDecoder<LsdDecoder<double>, double>,
              "LsdDecoder<double> must satisfy SyndromeDecoder");
}  // namespace ldpc

#endif  // LDPC_DECODERS_LSD_LSD_DECODER_HPP
