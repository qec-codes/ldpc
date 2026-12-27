// serial_ensemble_auto_policy_probe.cpp: the horizontal Auto policy and the chunk sizes, called directly with a stated
// L2, so no case depends on the CPU.
//
// M members, K correction_limit, T workers, B shots, N bits, C checks, E edges, nnz shots with a nonzero syndrome, L2
// bytes a core; w4, w8, w16 the shots a register holds.

#include "ldpc/decoders/ensemble/simd/serial_ensemble_backend.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using namespace ldpc::ensemble_simd;
using In = HorizontalAutoPolicyInput;
using Width = HorizontalWidthPolicyInput;
using Floor = HorizontalChunkFloorPolicy;

constexpr size_t kMiB = size_t{1} << 20U;
constexpr size_t kMax = std::numeric_limits<size_t>::max();
constexpr size_t kTile = kHorizontalChunkTileWidth;
constexpr size_t kSpan = kHorizontalSpanTargetTiles;

// The reasons in full, so that a changed text fails here.
constexpr std::string_view kNoTile = "an active chunk has no complete SIMD tile per worker";
constexpr std::string_view kThinCall =
    "a thin call gives each worker fewer member-shots than the iteration budget needs on a long-row graph";
constexpr std::string_view kOccupancy = "compacted SIMD lane occupancy is below 75 percent";
constexpr std::string_view kLittleWork = "the member, graph, and iteration work is too small";
constexpr std::string_view kNoL2 = "reliable L2 cache capacity is unavailable";
constexpr std::string_view kWorkerCache = "per-worker SIMD state exceeds the measured cache adoption bound";
constexpr std::string_view kSharedCache =
    "aggregate SIMD worker state exceeds the measured last-level cache adoption bound";
constexpr std::string_view kOverCap = "the projected automatic SIMD allocation exceeds 256 MiB";
constexpr std::string_view kOverShare = "the projected automatic SIMD allocation exceeds the call's memory share";
constexpr std::string_view kDeepBand = "the iteration and worker budget exceeds the measured adoption band";

// `input` with other values in the named fields: with(input, &In::worker_count, 4, &In::max_iterations, 20).
template <typename Input>
Input with(Input input, auto field, auto value, auto... rest) {
    input.*field = static_cast<std::remove_reference_t<decltype(input.*field)>>(value);
    if constexpr (sizeof...(rest) != 0) return with(input, rest...);
    else return input;
}

// Why the policy declines; empty where it adopts.
std::string_view reason(const HorizontalAutoPolicyDecision& decision) {
    assert(decision.adopt == std::string_view(decision.fallback_reason).empty());
    return decision.fallback_reason;
}
std::string_view reason(const In& input) { return reason(horizontal_auto_policy(input)); }
bool adopts(const In& input) { return reason(input).empty(); }

// A call that every rule accepts.
In eligible_policy() {
    return {.nonzero_shots = 64, .dense_tiles = 8, .active_chunks = 1, .min_complete_tiles_per_worker = 1,
            .worker_count = 1, .vector_width = 8, .member_count = 4, .check_count = 256, .bit_count = 256,
            .edge_count = 1024, .max_iterations = 4, .max_chunk_shots = 64, .reported_l2_bytes = kMiB};
}

// The same for a team: eight tiles a worker and a 32 MiB L3.
In team_policy(size_t workers) {
    return with(eligible_policy(), &In::worker_count, workers, &In::nonzero_shots, 64 * workers, &In::dense_tiles,
                8 * workers, &In::max_chunk_shots, 64 * workers, &In::min_complete_tiles_per_worker, 8,
                &In::reported_l3_bytes, 32 * kMiB);
}

// A code and its members, priced as the ensemble prices them at K = 1.
struct Shape {
    size_t checks, bits, members;
};
size_t shot_bytes(const Shape& s) { return horizontal_chunk_per_shot_bytes(s.members, s.bits, s.checks, 1); }
size_t bytes(size_t shots, const Shape& s) {
    return horizontal_chunk_projected_bytes(shots, s.members, s.bits, s.checks, 1);
}
size_t chunk(size_t threads, const Shape& s, size_t span = kSpan, Floor floor = Floor::WorkerFloor,
             size_t scalar = sizeof(float), size_t budget = kMaximumForcedChunkBytes) {
    return horizontal_chunk_capacity(threads, s.members, s.bits, s.checks, 1, span, floor, scalar, budget);
}
// The whole tiles that `limit` bytes hold.
size_t tiles_in(size_t limit, const Shape& s) { return limit / shot_bytes(s) / kTile * kTile; }

// The least work, occupancy and tiles of a call, each at its limit.
void check_least_work() {
    const In base = eligible_policy();
    const auto accepted = horizontal_auto_policy(base);
    assert(adopts(base));
    assert(accepted.guaranteed_edge_work == (uint64_t{1} << 18U));
    assert(accepted.budget_edge_work == (uint64_t{1} << 20U));

    const In occupied = with(base, &In::nonzero_shots, 48, &In::member_count, 8);
    assert(adopts(occupied));
    assert(reason(with(occupied, &In::nonzero_shots, 47)) == kOccupancy);
    assert(reason(with(base, &In::edge_count, 1023, &In::max_iterations, 8)) == kLittleWork);
    assert(reason(with(base, &In::max_iterations, 3)) == kLittleWork);
    assert(reason(with(base, &In::active_chunks, 2, &In::min_complete_tiles_per_worker, 0)) == kNoTile);
    assert(reason(with(base, &In::reported_l2_bytes, 0)) == kNoL2);
}

// The bytes of a call, above 64 members as up to them.
void check_member_bytes() {
    const In base = eligible_policy();
    for (size_t members : {63U, 64U, 65U, 127U, 128U}) {
        const In shape = with(base, &In::member_count, members);
        const auto got = horizontal_auto_policy(shape);
        const size_t b = shape.max_chunk_shots, n = shape.bit_count, t = shape.worker_count, c = shape.check_count;
        const size_t scalar = shape.scalar_bytes;
        const size_t finaliser =
            n * (sizeof(double) + sizeof(uint8_t) + 2U * scalar) +
            members * (3U * sizeof(size_t) + 3U * sizeof(int) + sizeof(uint8_t)) +
            sizeof(int);  // empty logical CSR's one row pointer
        const size_t expected = b * members * (n * scalar + sizeof(int) + sizeof(uint8_t)) + b * c +
                                members * c * sizeof(int) + t * got.estimated_hot_worker_bytes + b * n * scalar +
                                t * (2U * sizeof(uint64_t) + finaliser);
        assert(got.adopt && got.estimated_call_bytes == expected);
        // The members' rows belong to the chunk, not to what a call retains.
        assert(got.estimated_retained_bytes == horizontal_auto_policy(base).estimated_retained_bytes);
        const In overflow = with(shape, &In::max_chunk_shots, kMax);
        assert(reason(overflow) == kOverCap && horizontal_auto_policy(overflow).estimated_call_bytes == kMax);
    }
}

// The chunk's size depends on (thread_count, M, N, C, K, span, floor policy) alone, and the decoder and Auto both read
// it here. The shapes are a surface d5 circuit (C=120), bb72 in one sector (C=252) and whole (C=432, N=16164), and
// bb144 (C=1728). `budget_last` is what the 64 MiB budget gives; `expected`, of WorkerFloor, is higher exactly where
// that is less than one tile a worker, up to the ceiling. `span4` is WorkerFloor at four tiles a worker.
struct ChunkRow {
    Shape shape;
    size_t expected[4], budget_last[4], span4[4];
};

constexpr size_t kChunkThreads[4] = {1, 4, 16, 32};

constexpr ChunkRow kChunkRows[] = {
    //  C       N     M    WorkerFloor                  BudgetLast                   WorkerFloor, span 4
    {{ 120,   1679,   8}, {   256,  1024,  1072,  1072}, {   256,  1024,  1072,  1072}, {    32,   128,   512,  1024}},
    {{ 120,   1679,  16}, {   256,   568,   568,   568}, {   256,   568,   568,   568}, {    32,   128,   512,   568}},
    {{ 120,   1679,  32}, {   256,   288,   288,   288}, {   256,   288,   288,   288}, {    32,   128,   288,   288}},
    {{ 120,   1679,  64}, {   144,   144,   144,   592}, {   144,   144,   144,   144}, {    32,   128,   144,   592}},
    {{ 252,   2592,   8}, {   256,   696,   696,   696}, {   256,   696,   696,   696}, {    32,   128,   512,   696}},
    {{ 252,   2592,  16}, {   256,   368,   368,   368}, {   256,   368,   368,   368}, {    32,   128,   368,   368}},
    {{ 252,   2592,  32}, {   184,   184,   184,   760}, {   184,   184,   184,   184}, {    32,   128,   184,   760}},
    {{ 252,   2592,  64}, {    96,    96,   384,   384}, {    96,    96,    96,    96}, {    32,    96,   384,   384}},
    {{ 432,  16164,   4}, {   200,   200,   200,   808}, {   200,   200,   200,   200}, {    32,   128,   200,   808}},
    {{ 432,  16164,   8}, {   112,   112,   448,   448}, {   112,   112,   112,   112}, {    32,   112,   448,   448}},
    {{ 432,  16164,  16}, {    56,    56,   232,   232}, {    56,    56,    56,    56}, {    32,    56,   232,   232}},
    {{ 432,  16164,  32}, {    24,   120,   120,   120}, {    24,    24,    24,    24}, {    24,   120,   120,   120}},
    {{1728,  72576,   8}, {    24,    96,    96,    96}, {    24,    24,    24,    24}, {    24,    96,    96,    96}},
    {{1728,  72576,  16}, {     8,    48,    48,    48}, {     8,     8,     8,     8}, {     8,    48,    48,    48}},
    {{1728,  72576,  32}, {     8,    24,    24,    24}, {     8,     8,     8,     8}, {     8,    24,    24,    24}},
    {{1728,  72576,  64}, {     8,     8,     8,     8}, {     8,     8,     8,     8}, {     8,     8,     8,     8}},
};

void check_chunk_capacity_table() {
    for (const auto& [shape, expected, budget_last, span4] : kChunkRows) {
        for (size_t index = 0; index < 4; ++index) {
            const size_t threads = kChunkThreads[index];
            const size_t shots = chunk(threads, shape);
            assert(shots == expected[index]);
            // What a call gives when it names neither the span nor the floor policy.
            assert(shots == horizontal_chunk_capacity(threads, shape.members, shape.bits, shape.checks, 1));
            assert(chunk(threads, shape, 4) == span4[index]);
            assert(chunk(threads, shape, kSpan, Floor::BudgetLast) == budget_last[index]);
            assert(span4[index] <= shots && budget_last[index] <= shots && shots >= kTile);
            // Less than the span only where the span would pass the budget.
            const size_t unlimited = threads * kTile * kSpan;
            assert(shots <= unlimited);
            assert(shots == unlimited || bytes(unlimited, shape) > kMaximumForcedChunkBytes);
            // A floor may pass the 64 MiB budget, and never the ceiling of Force.
            assert(bytes(shots, shape) <= kForcedChunkByteCeiling);
            assert(bytes(budget_last[index], shape) <= std::max(kMaximumForcedChunkBytes, kTile * shot_bytes(shape)));
        }
    }
    // Empty and enormous shapes never give less than one tile.
    assert(chunk(0, {0, 0, 1}) == kTile * kSpan);
    assert(chunk(2, {0, 0, 2}) == 2 * kTile * kSpan);
    assert(chunk(kMax, {1728, 72576, 64}) == kTile);
    assert(shot_bytes({0, kMax, kMax}) == kMax);
}

// The int16 store: kHorizontalSpanTargetTilesI16 with the same tile, budget and ceiling. Threads 1, 4, 16, 32.
struct Int16ChunkRow {
    Shape shape;
    size_t expected[4], float_span[4];  // at the int16 span, and at the float span with values of two bytes
};

constexpr Int16ChunkRow kInt16ChunkRows[] = {
    {{ 120,   1679,   8}, {   512,  2048,  2088,  2088}, {   256,  1024,  2088,  2088}},
    {{ 120,   1679,  16}, {   512,  1104,  1104,  1104}, {   256,  1024,  1104,  1104}},
    {{ 252,   2592,   8}, {   512,  1352,  1352,  1352}, {   256,  1024,  1352,  1352}},
    {{ 432,  16164,   8}, {   216,   216,   216,   872}, {   216,   216,   216,   872}},
    {{ 432,  16164,  16}, {   112,   112,   456,   456}, {   112,   112,   456,   456}},
    {{1728,  72576,  16}, {    24,    96,    96,    96}, {    24,    96,    96,    96}},
};

void check_int16_span_target() {
    static_assert(kHorizontalSpanTargetTilesI16 * kTile == kSpan * 16,
                  "the int16 span is the float span in sixteen-lane tiles");
    static_assert(kTile == 8, "chunk rounding stays ISA-independent");
    assert(horizontal_store_span_target_tiles(true, 4) == kHorizontalSpanTargetTilesI16);
    for (const size_t span : kHorizontalAutoSpanLadder) assert(horizontal_store_span_target_tiles(false, span) == span);
    for (const auto& [shape, expected, float_span] : kInt16ChunkRows) {
        for (size_t index = 0; index < 4; ++index) {
            const auto shots = [&, &s = shape](size_t span) {
                return chunk(kChunkThreads[index], s, span, Floor::WorkerFloor, sizeof(std::int16_t));
            };
            const size_t wide = shots(horizontal_store_span_target_tiles(true, kSpan));
            assert(wide == expected[index] && shots(kSpan) == float_span[index]);
            assert(wide >= float_span[index] && wide % kTile == 0);
            assert(wide * horizontal_chunk_per_shot_bytes(shape.members, shape.bits, shape.checks, 1,
                                                          sizeof(std::int16_t)) <= kForcedChunkByteCeiling);
        }
    }
}

// The throughput budget of 192 MiB beside the 64 MiB one, at sixteen workers. Only a starved chunk is raised to the
// ceiling, so a shape that starves at 64 MiB may get a smaller chunk at the wider budget, with more than one tile a
// worker. Under BudgetLast, which Auto uses, the chunk only grows.
void check_throughput_budget() {
    constexpr Shape kBb72{432, 16164, 16}, kBb144{1728, 67824, 16}, kSurface{120, 1949, 16};
    const auto routed = [](const Shape& s, Floor floor = Floor::WorkerFloor) {
        return chunk(16, s, kSpan, floor, sizeof(float), kThroughputChunkBytes);
    };
    assert(shot_bytes(kBb72) == 1132029 && shot_bytes(kSurface) == 136665);
    assert(chunk(16, kBb72) == 232 && routed(kBb72) == 176);
    assert(chunk(16, kBb72, kSpan, Floor::BudgetLast) == 56 && routed(kBb72, Floor::BudgetLast) == 176);
    assert(chunk(16, kSurface) == 488 && routed(kSurface) == 1472);  // the budget decides at both values
    assert(chunk(16, kBb144) == 56 && routed(kBb144) == 56);         // and here the ceiling
}

// Everywhere, the floor only raises, up to the span target and the ceiling, and gives one tile a worker or the ceiling.
void check_chunk_bounds() {
    for (size_t members : {1U, 2U, 4U, 8U, 16U, 32U, 64U}) {
        for (size_t bits : {64U, 1679U, 2592U, 16164U, 67824U, 131000U}) {
            const Shape shape{432, bits, members};
            const size_t most_bytes = std::max(kForcedChunkByteCeiling, kTile * shot_bytes(shape));
            for (size_t threads : {1U, 2U, 3U, 4U, 8U, 16U, 32U, 64U, 256U}) {
                const size_t floor_shots =
                    std::max(kTile, std::min(threads * kTile, tiles_in(kForcedChunkByteCeiling, shape)));
                const size_t shots = chunk(threads, shape);
                const size_t budget_last = chunk(threads, shape, kSpan, Floor::BudgetLast);
                assert(shots >= budget_last && shots >= floor_shots && shots % kTile == 0);
                assert(shots <= threads * kTile * kSpan && bytes(shots, shape) <= most_bytes);
                const auto routed = [&](Floor floor) {
                    return chunk(threads, shape, kSpan, floor, sizeof(float), kThroughputChunkBytes);
                };
                const size_t wider = routed(Floor::WorkerFloor);
                assert(wider >= floor_shots && bytes(wider, shape) <= most_bytes);
                assert(routed(Floor::BudgetLast) >= budget_last);
            }
        }
    }
}

// One worker's hot state against its L2, at every worker count, exactly at the multiple.
void check_per_worker_l2_budget() {
    constexpr size_t kMultiple = kAutoHotStateCacheMultipleHorizontal;
    const size_t hot = horizontal_auto_policy(eligible_policy()).estimated_hot_worker_bytes;
    for (size_t workers : {1U, 4U, 8U, 16U, 32U}) {
        // Few iterations, so that only the cache rules can refuse.
        const In input = with(team_policy(workers), &In::max_iterations,
                              std::min(size_t{4}, kAutoIterationWorkerBudget / workers));
        assert(adopts(input) && horizontal_auto_policy(input).estimated_hot_worker_bytes == hot);
        assert(adopts(with(input, &In::reported_l2_bytes, (hot + kMultiple - 1U) / kMultiple)));
        assert(reason(with(input, &In::reported_l2_bytes, (hot - 1U) / kMultiple)) == kWorkerCache);
    }
}

// Two circuits against a 1 MiB L2 and a 32 MiB L3: superdense d9 (4.1 MiB a worker) is adopted; bb144 (14.7 MiB) is
// adopted with horizontal members and declined with one vertical member.
void check_cache_multiple_anchors() {
    const In base = with(eligible_policy(), &In::member_count, 2, &In::reported_l3_bytes, 32 * kMiB);
    const In superdense_d9 = with(base, &In::check_count, 540, &In::bit_count, 23994, &In::edge_count, 110098);
    const In bb144 = with(base, &In::check_count, 1728, &In::bit_count, 72576, &In::edge_count, 410472);
    assert(adopts(superdense_d9) && horizontal_auto_policy(superdense_d9).estimated_hot_worker_bytes > 4 * kMiB);
    assert(adopts(bb144) && horizontal_auto_policy(bb144).estimated_hot_worker_bytes > 8 * kMiB);
    assert(reason(with(bb144, &In::vertical_member_count, 1, &In::max_column_degree, 9)) == kWorkerCache);
}

// The thin long-row clause (kAutoLongRowMeanCheckDegree), every boundary on both sides at literal values, so a moved
// threshold fails here.
void check_thin_long_row_call() {
    // Mean check degree exactly 128; 4 x 64 shots x 5 members = 1280 = 5 x 256 iterations x 1 worker.
    const In level = with(eligible_policy(), &In::edge_count, 128 * 256, &In::lane_refill, true, &In::member_count, 5,
                          &In::max_iterations, 256);
    const In thin = with(level, &In::max_iterations, 257);
    assert(adopts(level) && reason(thin) == kThinCall);
    assert(adopts(with(thin, &In::edge_count, 128 * 256 - 1)));  // mean degree 127.99...
    assert(adopts(with(thin, &In::edge_count, 127 * 256)));
    assert(adopts(with(thin, &In::vertical_member_count, 1, &In::max_column_degree, 4)));
    assert(adopts(with(thin, &In::member_streams, true)));  // the asynchronous member cohort is exempt
}

// The state of all workers against the reported L3, or against their own L2s where no L3 is reported.
void check_aggregate_last_level_bound() {
    const In input = team_policy(16);
    const size_t all = 16 * horizontal_auto_policy(input).estimated_hot_worker_bytes;
    constexpr size_t kMultiple = kAutoHotStateCacheMultipleHorizontal;
    const In exact_l3 = with(input, &In::reported_l3_bytes, all / kMultiple);
    assert(adopts(exact_l3));
    assert(reason(with(input, &In::reported_l3_bytes, (all - 1U) / kMultiple)) == kSharedCache);
    assert(adopts(with(input, &In::reported_l3_bytes, 0)));
    assert(reason(with(exact_l3, &In::reported_l2_bytes, 0)) == kNoL2);
}

// The deep-iteration band: T x I at most 80, and at most 30 iterations with more than one worker.
void check_deep_iteration_band() {
    struct BandRow {
        size_t max_iterations, worker_count;
        bool adopt;
    };
    constexpr BandRow kBandRows[] = {
        {5, 1, true},    {5, 4, true},    {5, 8, true},   {5, 16, true},   {10, 8, true},   {20, 4, true},
        {30, 2, true},   {40, 1, true},   {80, 1, true},  {10, 16, false}, {20, 8, false},  {30, 4, false},
        {30, 8, false},  {30, 16, false}, {40, 2, false}, {81, 1, false},  {6, 16, false},  {31, 2, false},
        {31, 1, true},   {kMax, 2, false}, {kMax, 1, false},
    };
    static_assert(kAutoIterationWorkerBudget == 80 && kAutoMultiWorkerIterationLimit == 30);
    for (const auto& row : kBandRows) {
        const In input = with(team_policy(row.worker_count), &In::max_iterations, row.max_iterations);
        assert(reason(input) == (row.adopt ? std::string_view() : kDeepBand));
        // The band holds without refill only, and moves no estimate.
        const In refilling = with(input, &In::lane_refill, true);
        const auto decision = horizontal_auto_policy(input), refilled = horizontal_auto_policy(refilling);
        assert(adopts(refilling) && refilled.estimated_call_bytes == decision.estimated_call_bytes);
        assert(refilled.estimated_hot_worker_bytes == decision.estimated_hot_worker_bytes);
    }
}

// Force uses the span target. Auto walks down kHorizontalAutoSpanLadder and runs the first span that the policy accepts,
// with that span's own decision; where none is accepted it reports the first span's.
void check_auto_span_ladder() {
    // Halving from the span target to one tile.
    assert(kHorizontalAutoSpanLadder.size() == 6);
    for (size_t rung = 0; rung < 6; ++rung) assert(kHorizontalAutoSpanLadder[rung] == kSpan >> rung);

    // The chunk holds `span` tiles a worker, each shot with `extra` further bytes, of a call of 2048 shots.
    const auto walk = [](In input, size_t extra) {
        std::vector<size_t> visited;
        input.nonzero_shots = 2048;
        const auto chunks = [&](size_t span, In& priced) {
            visited.push_back(span);
            priced.max_chunk_shots = priced.worker_count * kTile * span;
            priced.active_chunks = 2048 / priced.max_chunk_shots;
            priced.dense_tiles = 2048 / kTile;
            priced.min_complete_tiles_per_worker = span;
            priced.extra_bytes_per_shot = extra;
        };
        const auto chosen = horizontal_auto_policy_over_span_ladder(input, chunks);
        assert(visited.size() == (chosen.adopt ? size_t(std::countr_zero(kSpan / chosen.span_target_tiles)) + 1 : 6));
        assert(std::equal(visited.begin(), visited.end(), kHorizontalAutoSpanLadder.begin()));
        In priced = input;
        chunks(chosen.span_target_tiles, priced);
        const auto direct = horizontal_auto_policy(priced);
        assert(reason(direct) == reason(chosen) && direct.estimated_call_bytes == chosen.estimated_call_bytes);
        return chosen;
    };
    const In base = team_policy(4);
    for (size_t rung = 0; rung < 6; ++rung) {
        // The cap holds a chunk of this span and not one of twice as many shots.
        const auto chosen = walk(base, kForcedChunkByteCeiling / (4 * kTile * (kSpan >> rung)) * 3 / 4);
        assert(chosen.adopt && chosen.span_target_tiles == kSpan >> rung);
    }
    for (const auto& [input, extra, why] : std::vector<std::tuple<In, size_t, std::string_view>>{
             {base, kForcedChunkByteCeiling, kOverCap},
             {with(base, &In::reported_l2_bytes, 0), 0, kNoL2},
             {with(base, &In::max_iterations, kAutoMultiWorkerIterationLimit + 1), 0, kDeepBand}}) {
        const auto refused = walk(input, extra);
        assert(reason(refused) == why && refused.span_target_tiles == kSpan);
    }
}

// The bytes a worker needs for vertical members: none for a horizontal call, else lanes * 4 * (8*C + 2*D) for the row
// summaries and column temporaries and 8*C*4 for the summary's template. They move both cache limits and the 256 MiB
// cap.
void check_vertical_worker_byte_model() {
    constexpr size_t kMultiple = kAutoHotStateCacheMultiple;
    const In horizontal = eligible_policy();
    const auto base = horizontal_auto_policy(horizontal);
    // Without vertical members a column degree changes nothing.
    const auto with_degree = horizontal_auto_policy(with(horizontal, &In::max_column_degree, 64));
    assert(with_degree.estimated_hot_worker_bytes == base.estimated_hot_worker_bytes);
    assert(with_degree.estimated_call_bytes == base.estimated_call_bytes);

    for (const size_t degree : {1U, 16U, 64U}) {
        for (const size_t members : {1U, 4U}) {
            const In vertical = with(horizontal, &In::vertical_member_count, members, &In::max_column_degree, degree);
            const size_t c = vertical.check_count, summary = 8U * c * sizeof(float);
            const size_t expected = base.estimated_hot_worker_bytes +
                                    vertical.vector_width * sizeof(float) * (8U * c + 2U * degree) + summary;
            assert(horizontal_auto_policy(vertical).estimated_hot_worker_bytes == expected);
            // The L2 rule reads exactly these bytes, the summary's template among them.
            const auto at = [&](size_t l2) { return reason(with(vertical, &In::reported_l2_bytes, l2)); };
            assert(at((expected + kMultiple - 1U) / kMultiple).empty());
            assert(at((expected - 1U) / kMultiple) == kWorkerCache);
            assert(at((expected - summary) / kMultiple) == kWorkerCache);
        }
    }
    // The L3 rule and the bytes of the call read them too.
    const In team = with(team_policy(8), &In::vertical_member_count, 2, &In::max_column_degree, 32,
                         &In::reported_l2_bytes, 2 * kMiB);
    const size_t all = 8 * horizontal_auto_policy(team).estimated_hot_worker_bytes;
    const In exact_l3 = with(team, &In::reported_l3_bytes, all / kMultiple);
    assert(adopts(exact_l3));
    assert(reason(with(team, &In::reported_l3_bytes, (all - 1U) / kMultiple)) == kSharedCache);
    assert(horizontal_auto_policy(exact_l3).estimated_call_bytes > base.estimated_call_bytes);
}

// The width of a call: both rules at their exact limits, the two answers without evidence, and overflow.
void check_width_policy() {
    constexpr size_t kNarrow = kHorizontalVectorWidthAvx2, kWide = kHorizontalVectorWidthAvx512;
    // Exactly the complete wide lane groups a worker that the rule asks for, a lane state of exactly one L2, and two
    // members, the most that widen, over chunks of eight complete wide tiles for each of the four workers.
    const Width widenable = [] {
        Width input;
        input.worker_count = 4;
        input.narrow_width = kNarrow;
        input.widest_width = kWide;
        input.scalar_bytes = sizeof(float);
        input.nonzero_shots = kWide * 4U * kWidenLaneGroupsPerWorker;
        input.bit_count = 1024;
        input.edge_count = 3072;
        input.reported_l2_bytes = kWide * sizeof(float) * (1024U + 3072U);
        input.member_count = 2;
        input.min_chunk_nonzero_shots = 16U * 4U * 8U;
        return input;
    }();
    const auto widens = [](const Width& input) {
        const size_t width = horizontal_resolve_vector_width(input);
        assert(width == input.widest_width || width == input.narrow_width);
        return width != input.narrow_width;
    };
    const size_t shots = widenable.nonzero_shots, hot = widenable.reported_l2_bytes;
    assert(widens(widenable));
    // One shot short, one worker more, one member more, one shot short in the thinnest chunk.
    assert(!widens(with(widenable, &Width::nonzero_shots, shots - 1U)));
    assert(!widens(with(widenable, &Width::worker_count, 5)));
    assert(!widens(with(widenable, &Width::member_count, 3)));
    assert(!widens(with(widenable, &Width::min_chunk_nonzero_shots, 16U * 4U * 8U - 1U)));
    // The asynchronous cohort is free of the members' rule, and not of the other two.
    const Width cohort = with(widenable, &Width::member_clause, false, &Width::member_count, 64,
                              &Width::min_chunk_nonzero_shots, 0);
    assert(widens(cohort));
    assert(!widens(with(cohort, &Width::nonzero_shots, shots - 1U)));
    assert(!widens(with(cohort, &Width::bit_count, 5U * 1024U, &Width::edge_count, 5U * 3072U)));

    // Lane state of exactly kWidenCacheL2Multiple L2s takes the wide tile, one byte more the narrow one, unless the
    // workers of one L3 domain fit in half of it.
    assert(hot % kWidenCacheL2Multiple == 0U);
    assert(widens(with(widenable, &Width::reported_l2_bytes, hot / kWidenCacheL2Multiple)));
    const Width over = with(widenable, &Width::reported_l2_bytes, hot / kWidenCacheL2Multiple - 1U);
    assert(!widens(over));
    assert(widens(with(over, &Width::cache_worker_count, 3, &Width::reported_l3_bytes, 6U * hot)));
    assert(!widens(with(over, &Width::cache_worker_count, 3, &Width::reported_l3_bytes, 6U * hot - 2U)));
    // Zero domain workers stands for the whole team (four here).
    assert(!widens(with(over, &Width::cache_worker_count, 0, &Width::reported_l3_bytes, 6U * hot)));
    assert(widens(with(over, &Width::cache_worker_count, 0, &Width::reported_l3_bytes, 8U * hot)));
    // Auto's multiple is wider: eight L2s do not widen.
    assert(!widens(with(widenable, &Width::bit_count, 8U * 1024U, &Width::edge_count, 8U * 3072U)));

    // An unknown L2, no worker, and a CPU without a wider register keep the narrow tile.
    assert(!widens(with(widenable, &Width::reported_l2_bytes, 0)));
    assert(!widens(with(widenable, &Width::worker_count, 0)));
    assert(horizontal_resolve_vector_width(with(widenable, &Width::widest_width, kNarrow)) == kNarrow);
    // Neither product wraps.
    assert(!widens(with(widenable, &Width::worker_count, kMax)));
    assert(!widens(with(widenable, &Width::bit_count, kMax, &Width::edge_count, kMax)));

    // float64: half the lanes and twice the bytes.
    const size_t wide_f64 = kHorizontalVectorWidthAvx512F64;
    const size_t hot_f64 = wide_f64 * sizeof(double) * (1024U + 3072U);
    const Width f64 = with(widenable, &Width::narrow_width, kHorizontalVectorWidthAvx2F64, &Width::widest_width,
                           wide_f64, &Width::scalar_bytes, sizeof(double), &Width::nonzero_shots,
                           wide_f64 * 4U * kWidenLaneGroupsPerWorker, &Width::reported_l2_bytes, hot_f64);
    assert(widens(f64));
    assert(!widens(with(f64, &Width::reported_l2_bytes, hot_f64 / kWidenCacheL2Multiple - 1U)));

    // A call with vertical members takes the bound on the members alone, and the same cache rule.
    using Any = AnyAxisWidthPolicyInput;
    Any any;
    any.nonzero_shots = shots;
    any.worker_count = 4;
    any.bit_count = 1024;
    any.edge_count = 3072;
    any.narrow_width = kNarrow;
    any.widest_width = kWide;
    any.reported_l2_bytes = hot;
    any.member_count = 2;
    assert(any_axis_resolve_vector_width(any) == kWide);
    assert(any_axis_resolve_vector_width(with(any, &Any::member_count, 3)) == kNarrow);
    const Any streams = with(any, &Any::member_count, 3, &Any::member_clause, false);
    assert(any_axis_resolve_vector_width(streams) == kWide);
    const size_t least_l2 = hot / kWidenCacheL2Multiple;
    assert(any_axis_resolve_vector_width(with(streams, &Any::reported_l2_bytes, least_l2)) == kWide);
    const Any any_over = with(streams, &Any::reported_l2_bytes, least_l2 - 1U);
    assert(any_axis_resolve_vector_width(any_over) == kNarrow);
    assert(any_axis_resolve_vector_width(with(any_over, &Any::reported_l3_bytes, 8U * hot)) == kWide);
}

// The compact payload keeps `compact_posterior_members` posterior rows a shot, and for each member one bit a column, a
// byte and, a shot, one word.
void check_compact_payload() {
    for (const size_t scalar : {sizeof(float), sizeof(double)}) {
        for (const size_t members : {2U, 32U, 63U, 64U, 65U, 127U, 128U}) {
            const In raw = with(eligible_policy(), &In::member_count, members, &In::edge_count, 2048, &In::scalar_bytes, scalar);
            const In compact = with(raw, &In::compact_retirement_payload, true, &In::compact_posterior_members, 2);
            const auto r = horizontal_auto_policy(raw), c = horizontal_auto_policy(compact);
            const size_t removed = raw.max_chunk_shots * (members - 2U) * raw.bit_count * scalar;
            const size_t added = raw.max_chunk_shots * members * ((raw.bit_count + 7U) / 8U + 1U);
            assert(c.estimated_call_bytes + removed == r.estimated_call_bytes + added);
            assert(c.estimated_hot_worker_bytes == r.estimated_hot_worker_bytes);
            assert(c.estimated_retained_bytes == r.estimated_retained_bytes);
            const auto grown = horizontal_auto_policy(with(compact, &In::compact_output_growth_bytes, 12345));
            assert(grown.estimated_call_bytes == c.estimated_call_bytes + 12345);
            const auto overflow = horizontal_auto_policy(with(compact, &In::compact_output_growth_bytes, kMax));
            assert(overflow.estimated_call_bytes == kMax && reason(overflow) == kOverCap);
        }
    }
}

// The bytes by which the output of a call grows over what it retains, plane by plane, with a high-water mark that earlier
// calls of other shapes left in each plane: what the policy is told, and enough for what the vectors then take.
template <typename Scalar>
void check_output_growth() {
    constexpr size_t shots = 3, members = 128, bits = 17, states = shots * members;
    HorizontalBatchOutput<Scalar> output;
    output.resize(31, members, bits, false);
    output.resize(53, 2, bits, true, true, 2);
    output.resize(shots, members, bits, true, false, 2);
    output.posterior_finite.resize(211);
    output.posterior_finite.shrink_to_fit();
    const auto planes = [&](auto&& visit) {
        visit(output.posterior_llrs, shots * 2U * bits);
        visit(output.iterations, states);
        visit(output.converged, states);
        visit(output.hard_decisions, states * 3U);
        visit(output.posterior_finite, states);
        visit(output.posterior_saturations, size_t{0});
    };
    size_t extra = 0, held = 0, taken = 0;
    planes([&](const auto& plane, size_t required) {
        const size_t item = sizeof(plane[0]);
        // Growth takes twice the size at least; a plane within its capacity allocates nothing.
        if (required > plane.capacity()) extra += (std::max(required, plane.size() * 2U) - required) * item;
        held += std::max(plane.capacity(), required) * item;
    });
    const size_t told = horizontal_compact_output_growth_bytes(output, shots, members, bits, false, 2);
    assert(told == extra && output.posterior_llrs.capacity() > shots * 2U * bits);
    output.resize(shots, members, bits, true, false, 2);
    planes([&](const auto& plane, size_t) { taken += plane.capacity() * sizeof(plane[0]); });
    assert(taken <= held + told);

    using chunk_sizing_detail::resize_growth_extra_bytes;
    assert(resize_growth_extra_bytes(7, 12, 12, 4) == 0 && resize_growth_extra_bytes(13, 12, 12, 4) == 44);
    assert(resize_growth_extra_bytes(kMax / 2 + 1, 0, 0, 4) == kMax && resize_growth_extra_bytes(kMax, kMax - 1, kMax - 1, 1) == kMax);
}

// The chunk of a call under the throughput budget: `price` bytes a shot, `c0` shots of the cache rule, tiles of `width`
// and the memory the call may take, or kUnknown. Of a known allowance the flush takes a quarter, at most 256 MiB, and
// the chunk the rest, at most the ceiling. The memory is read once, and a reading that binds nothing is not published.
void check_call_chunk_resolver() {
    constexpr size_t kUnknown = kMax, kGiB = 1024 * kMiB, kBig = 64 * kMiB, kSmall = 389 * 1024, kFlush = 256 * kMiB;
    struct Allowance {
        size_t bytes;
        bool known;
    };
    const auto run = [](size_t price, size_t c0, size_t batch, size_t width, size_t threads, size_t allowance, size_t limit = kMax) {
        int reads = 0;
        const auto got = resolve_call_chunk(price, c0, batch, width, threads, kChunkStateCeilingBytes, limit, [&] {
            ++reads;
            return Allowance{allowance == kUnknown ? 0 : allowance, allowance != kUnknown};
        });
        assert(got.probed && reads == 1 && got.shots >= 1 && got.shots <= batch);
        const size_t flush = std::min(256 * kMiB, allowance / 4);
        assert(got.flush_bytes == (got.known ? flush : kForcedChunkByteCeiling));
        assert(got.cap_bytes == (got.known ? std::min(allowance - flush, kChunkStateCeilingBytes) : 0));
        assert(!got.known || got.shots * price <= std::max(got.cap_bytes, price));  // one shot is the least
        return got;
    };
    struct Row {
        size_t price, c0, batch, width, threads, allowance, limit, shots;
        bool known;
    };
    constexpr size_t kPlenty = 64 * kGiB, kMany = size_t{1} << 30U;
    const std::vector<Row> rows{
        // The batch is within c0: the batch, unless the cap cannot hold it.
        {kSmall, 512, 512, 8, 8, kPlenty, kMax, 512, false},
        {kSmall, 512, 100, 8, 8, 512 * kMiB, kMax, 100, false},
        {kSmall, 512, 100, 8, 8, kUnknown, kMax, 100, false},
        {kSmall, 512, 100, 8, 8, 40 * kMiB, kMax, 72, true},
        {kSmall, 512, 512, 8, 8, 40 * kMiB, kMax, 72, true},
        // Unknown memory gives c0, plenty the whole batch, and between them the cap decides, in whole tiles.
        {kSmall, 512, 4096, 8, 8, kUnknown, kMax, 512, false},
        {kSmall, 512, 4096, 8, 8, kPlenty, kMax, 4096, true},
        {kSmall, 512, kMany, 8, 8, kGiB, kMax, 768 * kMiB / kSmall / 8 * 8, true},
        {kSmall, 512, kMany, 8, 8, 400 * kMiB, kMax, 300 * kMiB / kSmall / 8 * 8, true},
        {kSmall, 512, kMany, 8, 8, 1024 * kGiB, kMax, kChunkStateCeilingBytes / kSmall / 8 * 8, true},
        // Nothing to give: one shot.
        {kSmall, 512, 4096, 8, 8, 0, kMax, 1, true},
        {kSmall, 512, 4, 8, 8, 0, kMax, 1, true},
        // Below c0 the chunk is what the cap holds, whatever c0 has grown to, also where c0 is under a tile a worker.
        {kSmall, 640, 4096, 8, 8, 200 * kMiB, kMax, 150 * kMiB / kSmall / 8 * 8, true},
        {kSmall, 40, 4096, 8, 16, 16 * kMiB, kMax, 24, true},
        {kBig, 40, 1024, 16, 4, 40 * kBig + kFlush, kMax, 40, true},
        // The limit of the cohort's table holds a grown chunk, never below c0.
        {kSmall, 512, 4096, 8, 8, kPlenty, 1000, 1000, true},
        {kSmall, 512, 4096, 8, 8, kPlenty, 100, 512, true},
        // int8 tiles of 64 shots: one group of lanes, where it fits.
        {7010, kThroughputChunkBytes / 7010, 16384, 64, 1, kPlenty, kMax, 16384, false},
        {3505, 13990, 16384, 64, 1, kPlenty, kMax, 16384, true},
        {2 * kMiB, 96, 4096, 64, 1, 100 * kMiB, kMax, 37, true},
        {2 * kMiB, 96, 4096, 64, 1, 200 * kMiB, kMax, 64, true},
    };
    for (const Row& row : rows) {
        const auto got = run(row.price, row.c0, row.batch, row.width, row.threads, row.allowance, row.limit);
        assert(got.shots == row.shots && got.known == row.known);
    }
    // A byte below one tile and below a tile for each of four workers, and exactly those.
    for (const size_t threads : {1U, 4U, 64U}) {
        for (const auto& [cap, shots] : std::vector<std::pair<size_t, size_t>>{
                 {16 * kBig - 1, 15}, {16 * kBig, 16}, {64 * kBig - 1, 48}, {64 * kBig, 64}}) {
            assert(run(kBig, 128, 1024, 16, threads, cap + kFlush).shots == shots);
        }
    }
    // More memory never gives a smaller chunk, nor less than c0 where the cap holds that.
    size_t previous = 0;
    for (size_t allowance = 64 * kMiB; allowance <= 16 * kGiB; allowance *= 2U) {
        const auto got = run(kSmall, 512, kMany, 8, 8, allowance);
        assert(got.shots >= previous && (got.cap_bytes < 512 * kSmall || got.shots >= 512));
        previous = got.shots;
    }
}

// The cap on a call's bytes: 256 MiB, or the call's share of the memory where that is more.
void check_call_cap() {
    const In base = eligible_policy();
    const auto accepted = horizontal_auto_policy(base);
    In policy = base;
    while (adopts(policy)) policy.max_chunk_shots *= 2U;
    const size_t call_bytes = horizontal_auto_policy(policy).estimated_call_bytes;
    assert(reason(policy) == kOverCap && call_bytes > kForcedChunkByteCeiling);
    assert(adopts(with(policy, &In::call_byte_cap, call_bytes)));
    assert(reason(with(policy, &In::call_byte_cap, call_bytes - 1U)) == kOverShare);
    assert(reason(with(policy, &In::call_byte_cap, kForcedChunkByteCeiling / 2U)) == kOverCap);  // never below 256 MiB
    // A further term a shot (the SECS row) is charged at the chunk.
    assert(horizontal_auto_policy(with(base, &In::extra_bytes_per_shot, 4096)).estimated_call_bytes ==
           accepted.estimated_call_bytes + base.max_chunk_shots * 4096);

    // A chunk at the sizer's own limit of 64 MiB passes the cap, which also counts sixteen workers. With the compact
    // payload Auto's bytes a shot are the sizer's.
    const Shape shape{base.check_count, base.bit_count, 2};
    const size_t shots = kMaximumForcedChunkBytes / shot_bytes(shape);
    const In sized = with(base, &In::compact_retirement_payload, true, &In::member_count, 2, &In::max_chunk_shots,
                          shots, &In::nonzero_shots, shots, &In::dense_tiles, (shots + 7U) / 8U, &In::worker_count, 16);
    assert(adopts(sized) && horizontal_auto_policy(sized).estimated_call_bytes > kMaximumForcedChunkBytes);

    // What a call retains grows with the batch, is reported, and decides nothing, not even at overflow. A chunk that
    // overflows declines for the cap.
    const auto batch = [&](size_t shots, size_t tiles) {
        return with(base, &In::nonzero_shots, shots, &In::dense_tiles, tiles);
    };
    assert(adopts(batch(6400, 800)) && adopts(batch(kMax, kMax)));
    assert(horizontal_auto_policy(batch(6400, 800)).estimated_retained_bytes > accepted.estimated_retained_bytes);
    assert(horizontal_auto_policy(batch(kMax, kMax)).estimated_retained_bytes == kMax);
    assert(horizontal_auto_policy(batch(kMax, kMax)).estimated_call_bytes < kMax);
}

}  // namespace

int main() {
    check_least_work();
    check_member_bytes();
    check_per_worker_l2_budget();
    check_cache_multiple_anchors();
    check_thin_long_row_call();
    check_aggregate_last_level_bound();
    check_deep_iteration_band();
    check_chunk_capacity_table();
    check_int16_span_target();
    check_throughput_budget();
    check_chunk_bounds();
    check_auto_span_ladder();
    check_vertical_worker_byte_model();
    check_width_policy();
    check_compact_payload();
    check_output_growth<float>();
    check_output_growth<double>();
    check_output_growth<std::int16_t>();
    check_call_chunk_resolver();
    check_call_cap();
    std::cout << "serial ensemble Auto policy boundaries: PASS\n";
}
