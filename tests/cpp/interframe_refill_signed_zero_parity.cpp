// interframe_refill_signed_zero_parity.cpp: the engine that decodes W shots in W lanes and gives a free lane the next
// shot (bp/cpu/simd/bp_simd_kernels.inc: run_row_stream, run_vertical_stream).
//
// The messages of a lane's last shot must count as +0 when it takes the next one. Were one read as -0, a posterior of
// -0.0 would become +0.0.
//
// Held for every vector object that runs here (AVX2, AVX-512, NEON), in every message format:
//   1. A batch gives the bytes of its shots decoded alone, untouched output included.
//   2. It gives the bytes of the scalar reference (layered_minsum_scalar, single_scan_flooding_scalar,
//      serial_vertical_minsum_scalar), signed zeros included.
//   3. In a stream that keeps a record of its messages (row_stream_keeps_messages), every pair of int16 and int8 has
//      first >= second >= 0, on which the AVX2 selection rests.
//   4. A shot decoded alone leaves the scalar reference's bit-to-check messages. A wrong sign of a zero shows only
//      there.
//   5. `publish_hard = false` leaves the hard bytes alone and changes nothing else.
//
// The dispatchers are held to rule 2, and so is BpSimdDecoder's batch (int16 and int8) at 1, 3 and 4 threads. The
// priors have many signed zeros and ties. A run without refilled shots or without -0.0 in the reference fails.
//
// Exit 77 where no vector object runs, after the dispatcher and decoder parts have passed.

#include "support/bp_vector_streams.hpp"
#include "support/check.hpp"
#include "support/parity_support.hpp"

#include "ldpc/decoders/bp/cpu/simd/bp_simd_decoder.hpp"
#include "ldpc/decoders/bp/cpu/simd/bp_simd_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

namespace bps = ldpc::bpsimd;
using ldpc_test::at, ldpc_test::expect, ldpc_test::lane_name, ldpc_test::same_bits, ldpc_test::SplitMix64;
using Bytes = std::vector<std::uint8_t>;

ldpc_test::Tally tally;

constexpr const char* kSchedules[] = {"layered", "flooding", "vertical"};
enum Schedule : int { kLayered, kFlooding, kVertical };
// Named, because GCC 11 at -O2 loses an unnamed list that is read inside a loop over records.
constexpr Schedule kEvery[] = {kLayered, kFlooding, kVertical};

// ---------------------------------------------------------------------------
// Graphs, syndromes and priors
// ---------------------------------------------------------------------------

constexpr std::size_t kPool = 97;  // The syndromes of a graph, and the largest batch.

struct Graph {
    std::string label;
    ldpc::PCM pcm;
    // A row of `syndromes` ends in a byte that no engine may read; `packed` holds the same rows, a byte wider than
    // needed.
    std::size_t stride, packed_stride;
    Bytes syndromes, packed;
    std::vector<int> reversed_rows;
    std::shared_ptr<const bps::ColumnVisitPlan> reversed_columns;
    // More messages than a stream in vectors of 32 or 64 bytes keeps. It is dear, so it takes a few of the cases.
    bool large = false;

    std::size_t bits() const { return static_cast<std::size_t>(pcm.bit_count); }
    std::size_t checks() const { return static_cast<std::size_t>(pcm.check_count); }
    std::size_t edges() const { return pcm.csr_ind.size(); }
    bool is_zero(std::size_t shot) const {
        const std::uint8_t* const row = syndromes.data() + shot * stride;
        return std::all_of(row, row + checks(), [](std::uint8_t value) { return value == 0U; });
    }
};

// Of six syndromes four come from few errors, one is random and one is zero, so that a batch has shots that end at
// once, late and never.
Graph make_graph(const char* label, int bits, const std::vector<std::vector<int>>& rows, std::uint64_t seed) {
    std::vector<int> ptr{0}, ind, reversed_rows, reversed_columns;
    for (const std::vector<int>& row : rows) {
        ind.insert(ind.end(), row.begin(), row.end());
        ptr.push_back(static_cast<int>(ind.size()));
    }
    const std::size_t checks = rows.size();
    for (std::size_t row = checks; row > 0; --row) reversed_rows.push_back(static_cast<int>(row) - 1);
    for (int bit = bits; bit > 0; --bit) reversed_columns.push_back(bit - 1);
    ldpc::PCM pcm(static_cast<int>(checks), bits, ptr, ind);
    pcm.ensure_csc();
    Graph graph{label, pcm, checks + 1U, (checks + 7U) / 8U + 1U, {}, {}, reversed_rows, nullptr,
                pcm.edge_count > (1 << 17)};
    graph.reversed_columns =
        std::make_shared<const bps::ColumnVisitPlan>(reversed_columns, pcm.csc_ptr.data(), pcm.csc_ind.data());
    graph.syndromes.assign(kPool * graph.stride, 0xA5U);
    graph.packed.assign(kPool * graph.packed_stride, 0U);
    SplitMix64 random(seed);
    for (std::size_t shot = 0; shot < kPool; ++shot) {
        const std::size_t kind = shot % 6U;
        Bytes error(graph.bits(), 0U);
        for (std::size_t left = kind < 4U ? 1U + random.bounded(kind + 1U) : 0U; left > 0; --left) {
            error[random.bounded(graph.bits())] ^= 1U;
        }
        for (std::size_t check = 0; check < checks; ++check) {
            std::uint8_t parity = kind == 4U ? random.next() & 1U : 0U;
            for (const int bit : rows[check]) parity ^= at(error, bit);
            graph.syndromes[shot * graph.stride + check] = parity;
            graph.packed[shot * graph.packed_stride + check / 8U] |= static_cast<std::uint8_t>(parity << (check % 8U));
        }
    }
    return graph;
}

std::vector<Graph> graphs() {
    // `count` different numbers below `limit`.
    const auto distinct = [](SplitMix64& random, std::size_t count, std::size_t limit) {
        std::vector<int> chosen;
        while (chosen.size() < count) {
            const int value = static_cast<int>(random.bounded(limit));
            if (std::find(chosen.begin(), chosen.end(), value) == chosen.end()) chosen.push_back(value);
        }
        return chosen;
    };
    using Rows = std::vector<std::vector<int>>;
    Rows band, sparse, columns(48), ladder;
    for (int row = 0; row < 12; ++row) band.push_back({row, (row + 1) % 12, (row + 2) % 12});
    SplitMix64 first(0x54), second(0x57);
    for (int row = 0; row < 24; ++row) sparse.push_back(distinct(first, first.bounded(7U), 40));
    for (int bit = 0; bit < 400; ++bit) {
        for (const int check : distinct(second, 2U + second.bounded(2U), 48)) at(columns, check).push_back(bit);
    }
    // Rows on both sides of int8's 127 edges and of the 256 edges of the row buffer; column 0 is in nearly every one.
    for (const int degree : {1, 2, 3, 4, 5, 8, 13, 21, 34, 55, 89, 126, 127, 128, 129, 200, 255, 256, 257, 300}) {
        std::vector<int> row;
        for (int bit = 0; bit < degree; ++bit) row.push_back((bit * 7 + degree) % 300);
        std::sort(row.begin(), row.end());
        ladder.push_back(row);
    }
    Rows large(512);
    for (int row = 0; row < 512; ++row) {
        for (int each = 0; each < 260; ++each) at(large, row).push_back(each * 10 + (row + each * 7) % 10);
    }
    std::vector<int> wide(280);
    for (int bit = 0; bit < 280; ++bit) at(wide, bit) = bit;
    return {
        // A row without edges, a row with one, and bit 6 in no row.
        make_graph("small", 7, {{0, 1}, {1, 2, 3}, {}, {4}, {0, 3, 5}, {5, 4, 2}}, 0x51),
        // Two and three bits of prior zero share rows: both minima of a row can be zero.
        make_graph("zero-pair", 6, {{0, 1, 2}, {1, 2}, {3, 4, 5}, {0, 5}, {2, 3}}, 0x52),
        make_graph("band", 12, band, 0x53),
        make_graph("random", 40, sparse, 0x55),
        make_graph("wide-row", 300, {wide, {280, 281, 282}, {290, 0, 299}}, 0x56),
        make_graph("columns-of-2-3", 400, columns, 0x58),
        make_graph("degree-ladder", 300, ladder, 0x59),
        make_graph("large", 2600, large, 0x5a),
    };
}

// The fractional bits of the integer codes: the smallest prior is one code.
constexpr int kFracBits = 3;

// 0: half of the priors zeros of either sign; 1: all -0.0; 2: a zero at some strides; 3: ties of +-1 and zeros.
constexpr int kAlphabets = 4;

template <typename T>
std::vector<T> make_priors(int bits, int alphabet, std::uint64_t seed, T ceiling = std::numeric_limits<T>::max()) {
    static constexpr double kDyadic[] = {-4.0, -2.0, -1.0, -0.5, -0.25, -0.125, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0};
    SplitMix64 random(0x5052 ^ (seed * 0x94d049bb133111ebULL));
    const auto dyadic = [&] { return kDyadic[random.bounded(std::size(kDyadic))]; };
    std::vector<T> priors;
    for (int bit = 0; bit < bits; ++bit) {
        double value = -0.0;
        if (alphabet == 0) {
            const std::size_t draw = random.bounded(8);
            value = draw < 2U ? 0.0 : draw < 4U ? -0.0 : dyadic();
        } else if (alphabet == 2) {
            value = bit % 11 == 0 ? 0.0 : bit == 1 || bit % 13 == 0 ? -0.0 : dyadic();
        } else if (alphabet == 3) {
            value = bit % 5 == 0 ? -0.0 : bit % 7 == 0 ? 0.0 : (random.next() & 1U) != 0U ? 1.0 : -1.0;
        }
        if constexpr (std::is_integral_v<T>) {
            const long limit = ceiling;
            priors.push_back(static_cast<T>(std::clamp(std::lround(std::ldexp(value, kFracBits)), -limit, limit)));
        } else {
            priors.push_back(static_cast<T>(value));
        }
    }
    return priors;
}

struct Rule {
    double offset, factor;
};
constexpr Rule kRules[] = {{0, 1},      {0.125, 1},   {0.25, 1},    {0.5, 1},        {1, 1},          {0, 0.5},
                           {0, 0.75},   {0, 0.875},   {0.25, 0.75}, {0.5, 0.875},    {0.125, 0.625}};

// ---------------------------------------------------------------------------
// One call and its outputs
// ---------------------------------------------------------------------------

// The outputs of all shots of the pool by shot number, over values that no engine writes.
template <typename T>
struct Outputs {
    std::size_t bits;
    Bytes hard = Bytes(kPool * bits, 0xEEU);
    std::vector<int> iterations = std::vector<int>(kPool, std::numeric_limits<int>::min());
    Bytes converged = Bytes(kPool, 0xEEU), exceptional = Bytes(kPool, 0U);
    std::vector<T> posterior = std::vector<T>(
        kPool * bits, std::is_integral_v<T> ? std::numeric_limits<T>::min() : std::numeric_limits<T>::quiet_NaN());

    // The -0.0 among a shot's posteriors.
    std::uint64_t negative_zeros(std::size_t shot) const {
        if constexpr (std::is_integral_v<T>) return 0;
        else {
            return static_cast<std::uint64_t>(std::count_if(
                posterior.data() + shot * bits, posterior.data() + (shot + 1U) * bits,
                [](T value) { return value == T(0) && std::signbit(value); }));
        }
    }
};

// Shot `shot` of `found` and shot `reference` of `expected` agree byte for byte; else the first difference.
template <typename T>
std::string difference(const Outputs<T>& found, std::size_t shot, const Outputs<T>& expected, std::size_t reference) {
    std::ostringstream text;
    if (found.iterations[shot] != expected.iterations[reference]) {
        text << "rounds " << found.iterations[shot] << " instead of " << expected.iterations[reference];
    } else if (found.converged[shot] != expected.converged[reference]) {
        text << "converged";
    } else if (found.exceptional[shot] != expected.exceptional[reference]) {
        text << "exceptional";
    } else {
        for (std::size_t bit = 0; bit < found.bits; ++bit) {
            const std::size_t left = shot * found.bits + bit, right = reference * found.bits + bit;
            const T value = found.posterior[left], want = expected.posterior[right];
            if (found.hard[left] == expected.hard[right] && same_bits(value, want)) continue;
            text << std::showpos << "bit " << bit << ": hard " << +found.hard[left] << ", posterior " << +value
                 << " instead of hard " << +expected.hard[right] << ", posterior " << +want;
            break;
        }
    }
    return text.str();
}

template <typename T>
void expect_same(const std::string& where, const Outputs<T>& found, const Outputs<T>& expected) {
    std::string first;
    for (std::size_t shot = 0; shot < kPool && first.empty(); ++shot) {
        first = difference(found, shot, expected, shot);
        if (!first.empty()) first = "shot " + std::to_string(shot) + " " + first;
    }
    expect(first.empty(), where + ": " + first);
}

template <typename T>
struct Case {
    const Graph& graph;
    Schedule schedule;
    Rule rule;
    int max_iterations, check_interval;
    bool reversed, packed;  // The rows or columns from the last to the first; packed syndromes.
    // Integers only: int8 at 7, int16 at 127 with posteriors to 1016 on layers; and int8's sticky posteriors.
    bool narrow, sticky;
    std::vector<T> priors{};

    T ceiling() const {
        if (!narrow) return bps::LaneTraits<T>::type_mag_max();
        return static_cast<T>(sizeof(T) == 1U ? 7 : 127);
    }
};

template <typename T, typename Kernel>
void run(const Case<T>& spec, const std::vector<int>& shots, const Kernel& kernel, Outputs<T>& out,
         bps::InterframeWorkspace* workspace = nullptr, bool publish_hard = true) {
    const ldpc::PCM& pcm = spec.graph.pcm;
    bps::EngineArgs<T> args;
    args.csr_ptr = pcm.csr_ptr.data();
    args.csr_ind = pcm.csr_ind.data();
    args.check_count = pcm.check_count;
    args.bit_count = pcm.bit_count;
    args.edge_count = pcm.edge_count;
    args.llr_q = spec.priors.data();
    args.syndromes = spec.packed ? spec.graph.packed.data() : spec.graph.syndromes.data();
    args.syndrome_stride = spec.packed ? spec.graph.packed_stride : spec.graph.stride;
    args.syndromes_packed = spec.packed;
    args.shot_ids = shots.data();
    args.shot_count = static_cast<int>(shots.size());
    args.max_iterations = spec.max_iterations;
    args.check_interval = spec.check_interval;
    args.mag_max = spec.ceiling();
    args.norm_f = spec.rule.factor;
    if constexpr (std::is_integral_v<T>) {
        args.offset_q = static_cast<T>(std::lround(std::ldexp(spec.rule.offset, kFracBits)));
        args.norm_q15 = spec.rule.factor == 1 ? 0 : static_cast<std::int32_t>(std::ldexp(spec.rule.factor, 15));
        args.frac_bits = kFracBits;
        args.sticky_posterior = spec.sticky && spec.schedule != kFlooding;
        if (sizeof(T) == 2U && spec.schedule == kLayered && spec.narrow) args.posterior_mag_max = T(1016);
    } else {
        args.offset_q = static_cast<T>(spec.rule.offset);
        args.norm_q15 = 0;
        args.frac_bits = 0;
    }
    args.interframe_workspace = workspace;
    if (spec.schedule == kLayered && spec.reversed) args.row_order = spec.graph.reversed_rows.data();
    args.csc_ptr = pcm.csc_ptr.data();
    args.csc_ind = pcm.csc_ind.data();
    if (spec.schedule == kVertical && spec.reversed) args.col_visit = spec.graph.reversed_columns.get();
    args.out = out.hard.data();
    args.out_stride = args.posterior_stride = spec.graph.bits();
    args.publish_hard = publish_hard;
    args.iters_out = out.iterations.data();
    args.converged_out = out.converged.data();
    args.exceptional_out = out.exceptional.data();
    args.posteriors_out = out.posterior.data();
    kernel(args);
}

// The scalar reference and the dispatcher of a schedule.
template <typename T>
void scalar(int schedule, const bps::EngineArgs<T>& args, bps::VerticalWorkspace<T>* workspace = nullptr) {
    if (schedule == kLayered) bps::layered_minsum_scalar(args);
    else if (schedule == kFlooding) bps::single_scan_flooding_scalar(args);
    else bps::serial_vertical_minsum_scalar(args, workspace);
}
template <typename T>
void dispatched(int schedule, const bps::EngineArgs<T>& args) {
    if (schedule == kLayered) bps::layered_minsum(args);
    else if (schedule == kFlooding) bps::single_scan_flooding(args);
    else bps::serial_vertical_minsum(args);
}

// ---------------------------------------------------------------------------
// What a call leaves in the workspace of a vector object
// ---------------------------------------------------------------------------

// Rule 3 after a batch on rows. Returns the pairs, none where the stream keeps its messages.
template <typename T>
std::uint64_t check_ordered_pairs(const std::string& where, const Case<T>& spec, std::size_t width,
                                  const bps::InterframeWorkspace& workspace) {
    const ldpc::PCM& pcm = spec.graph.pcm;
    const std::size_t vector = width * sizeof(T), pairs = spec.graph.checks() * width;
    if (bps::row_stream_keeps_messages(spec.schedule == kFlooding, pcm.edge_count, vector)) return 0;
    int widest = 0;
    for (int row = 0; row < pcm.check_count; ++row) {
        widest = std::max(widest, at(pcm.csr_ptr, row + 1) - at(pcm.csr_ptr, row));
    }
    std::size_t offsets[bps::kRowStreamCount]{};
    bps::row_stream_layout<T>(pcm.check_count, pcm.bit_count, pcm.edge_count, widest,
                              spec.schedule == kFlooding, vector, offsets);
    const T* const larger = reinterpret_cast<const T*>(workspace.data() + offsets[bps::kRowOnLeast]);
    const T* const smaller = reinterpret_cast<const T*>(workspace.data() + offsets[bps::kRowOtherwise]);
    std::size_t ordered = 0;
    while (ordered < pairs && larger[ordered] >= smaller[ordered] && smaller[ordered] >= T(0)) ++ordered;
    expect(ordered == pairs, where + ": the pair of row " + std::to_string(ordered / width) + " is out of order");
    return pairs;
}

// Rule 4 after a vertical batch.
template <typename T, typename Kernel>
void check_vertical_state(const std::string& where, const std::string& object, const Case<T>& spec,
                          const std::vector<int>& shots, std::size_t width, const Kernel& kernel,
                          bps::InterframeWorkspace& workspace) {
    const Graph& graph = spec.graph;
    const ldpc::PCM& pcm = graph.pcm;
    int columns = 0;
    for (int bit = 0; bit < pcm.bit_count; ++bit) {
        columns = std::max(columns, at(pcm.csc_ptr, bit + 1) - at(pcm.csc_ptr, bit));
    }
    std::size_t offsets[bps::kVerticalInterframeStreamCount]{};
    bps::vertical_interframe_stream_layout<T>(pcm.check_count, pcm.bit_count, pcm.edge_count, columns,
                                              width * sizeof(T), std::max<std::size_t>(1U, width / 8U), offsets);
    bps::VerticalWorkspace<T> reference;
    Outputs<T> unread{graph.bits()};
    for (const int shot : shots) {
        if (graph.is_zero(static_cast<std::size_t>(shot))) continue;
        run(spec, {shot}, [&](const auto& args) { scalar(kVertical, args, &reference); }, unread);
        run(spec, {shot}, kernel, unread, &workspace);
        const T* const slots = reinterpret_cast<const T*>(workspace.data() + offsets[bps::kVerticalSlots]);
        std::size_t slot = 0;
        while (slot < graph.edges() && same_bits(slots[slot * width], reference.slots[slot])) ++slot;
        expect(slot == graph.edges(),
               where + ": the message of slot " + std::to_string(slot) + ", shot " + std::to_string(shot));
        tally(object + "shots whose messages were compared");
    }
}

// ---------------------------------------------------------------------------
// The engine
// ---------------------------------------------------------------------------

template <typename T>
void check_engine(const std::vector<Graph>& all_graphs) {
    constexpr bool kInteger = std::is_integral_v<T>;
    const auto objects = ldpc_test::vector_streams<T>();
    std::vector<bps::InterframeWorkspace> used(objects.size() + 1U);
    for (const Schedule schedule : kEvery) {
        std::size_t index = 0;
        for (const Graph& graph : all_graphs) {
            for (std::size_t kind = 0; kind < kAlphabets * std::size(kRules); ++kind, ++index) {
                if (graph.large && (schedule == kVertical || kind % 8U != 1U)) continue;
                const int alphabet = static_cast<int>(kind / std::size(kRules));
                static constexpr std::size_t kBatches[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 31, 33, 64, 97};
                static constexpr int kRounds[] = {1, 2, 3, 5, 8, 12};
                Case<T> spec{graph,
                             schedule,
                             kRules[kind % std::size(kRules)],
                             kRounds[index % (graph.large ? 3U : std::size(kRounds))],
                             index % 4U == 3U ? 3 : 1,
                             index % 5U == 4U,
                             index % 7U == 6U,
                             kInteger && index % 4U == 1U,
                             sizeof(T) == 1U && (index / 3U) % 2U == 0U};
                spec.priors = make_priors<T>(graph.pcm.bit_count, alphabet, (index + 1U) * 0x9e37ULL, spec.ceiling());
                // The shots from the first, from the last, or scattered over the pool.
                std::vector<int> shots;
                const std::size_t batch = kBatches[index % std::size(kBatches)], order = (index / 2U) % 3U;
                for (std::size_t shot = 0; shot < batch; ++shot) {
                    shots.push_back(static_cast<int>(order == 0U ? shot : order == 1U ? batch - 1U - shot
                                                                                      : shot * 7U % kPool));
                }
                const bool reuse = index % 3U == 1U;  // of the workspace of earlier calls
                const std::string name = std::string(lane_name<T>()) + ", " + kSchedules[schedule] + ", " +
                                         graph.label + ", case " + std::to_string(index) + ", ";

                Outputs<T> reference{graph.bits()};
                run(spec, shots, [&](const auto& args) { scalar(schedule, args); }, reference);
                for (std::size_t each = 0; each < objects.size(); ++each) {
                    const auto& streams = objects[each];
                    const auto kernel = schedule == kLayered    ? streams.layered
                                        : schedule == kFlooding ? streams.flooding
                                                                : streams.vertical;
                    const auto width = static_cast<std::size_t>(streams.width);
                    const std::string object = std::string(streams.name) + ", " + lane_name<T>() + ": ";
                    const std::string where = name + streams.name;
                    bps::InterframeWorkspace* const workspace = reuse ? &used[each] : nullptr;
                    Outputs<T> batched{graph.bits()}, silent = batched, alone = batched;
                    run(spec, shots, kernel, batched, workspace);
                    if (reuse && schedule == kVertical) {
                        check_vertical_state(where, object, spec, shots, width, kernel, *workspace);
                    } else if (reuse && kInteger) {
                        tally(object + "ordered pairs", check_ordered_pairs(where, spec, width, *workspace));
                    }
                    run(spec, shots, kernel, silent, workspace, false);
                    expect(silent.hard == Bytes(silent.hard.size(), 0xEEU), where + ": hard bytes that are not asked");
                    silent.hard = batched.hard;
                    expect_same(where + " without hard output", silent, batched);
                    for (const int shot : shots) run(spec, {shot}, kernel, alone, workspace);
                    expect_same(where + " against its shots alone", batched, alone);
                    expect_same(where + " against the scalar reference", batched, reference);

                    // A shot after the first W starts in a used lane.
                    for (std::size_t place = 0; place < shots.size(); ++place) {
                        const std::uint64_t zeros = reference.negative_zeros(static_cast<std::size_t>(shots[place]));
                        const bool refilled = place >= width, offset = spec.rule.offset > 0;
                        if (refilled) tally(object + "refilled shots");
                        if (refilled && offset && schedule == kLayered) tally(object + "-0.0 refilled, offset", zeros);
                        if (!offset) tally(object + "-0.0 without offset", zeros);
                        if (schedule == kVertical) tally(object + "-0.0 on bits", zeros);
                    }
                }
                Outputs<T> chosen{graph.bits()};
                run(spec, shots, [&](const auto& args) { dispatched(schedule, args); }, chosen,
                    reuse ? &used.back() : nullptr);
                expect_same(name + "dispatcher", chosen, reference);
            }
        }
    }
    for (const auto& streams : objects) {
        const std::string object = std::string(streams.name) + ", " + lane_name<T>() + ": ";
        std::vector<const char*> met{"refilled shots", "shots whose messages were compared"};
        if (kInteger && static_cast<std::size_t>(streams.width) * sizeof(T) > 16U) met.push_back("ordered pairs");
        if (!kInteger) met.insert(met.end(), {"-0.0 refilled, offset", "-0.0 without offset", "-0.0 on bits"});
        for (const char* what : met) expect(tally.of(object + what) > 0U, object + what + " never came");
    }
}

// ---------------------------------------------------------------------------
// The decoder's batch
// ---------------------------------------------------------------------------

// The pool 22 times over. The block of a worker depends on the thread count, so each count cuts the batch in another
// way, and every copy of a shot must have the scalar reference's bytes. A zero syndrome is answered without the engine:
// its copies agree with the first one.
template <typename T>
void check_decoder(const Graph& graph, int alphabet, Rule rule, Schedule schedule) {
    constexpr std::size_t kShots = 22U * kPool;
    constexpr ldpc::BpSchedule kNames[] = {ldpc::BpSchedule::SerialHorizontalCheckwise,
                                           ldpc::BpSchedule::SingleScanFlooding,
                                           ldpc::BpSchedule::SerialVerticalBitwise};
    const std::string where = std::string(lane_name<T>()) + " decoder, " + kSchedules[schedule] + ", " + graph.label +
                              ", priors " + std::to_string(alphabet) + ", offset " + std::to_string(rule.offset);
    const std::size_t bits = graph.bits(), checks = graph.checks();
    const auto priors = make_priors<double>(graph.pcm.bit_count, alphabet, 0xdecU + checks);
    ldpc::BpSimdDecoder<T> decoder(graph.pcm, priors, true, 8, kFracBits, rule.offset, 1, 0, rule.factor,
                                   kNames[schedule]);
    Bytes syndromes;
    for (std::size_t shot = 0; shot < kShots; ++shot) {
        const auto row = graph.syndromes.begin() + static_cast<std::ptrdiff_t>(shot % kPool * graph.stride);
        syndromes.insert(syndromes.end(), row, row + static_cast<std::ptrdiff_t>(checks));
    }
    Outputs<T> expected{bits};
    bps::EngineArgs<T> args = decoder.engine_args();
    args.syndromes = graph.syndromes.data();
    args.syndrome_stride = graph.stride;
    args.syndromes_packed = args.logical_output = false;
    args.out = expected.hard.data();
    args.out_stride = args.posterior_stride = bits;
    args.iters_out = expected.iterations.data();
    args.converged_out = expected.converged.data();
    args.posteriors_out = expected.posterior.data();
    args.shot_count = 1;
    for (int shot = 0; shot < static_cast<int>(kPool); ++shot) {
        if (graph.is_zero(static_cast<std::size_t>(shot))) continue;
        args.shot_ids = &shot;
        scalar(schedule, args);
    }
    bool first = true;
    for (const int threads : {1, 3, 4}) {
        Bytes hard(kShots * bits, 0xEEU);
        std::vector<int> iterations(kShots, -1);
        std::vector<T> posterior(kShots * bits, std::numeric_limits<T>::min());
        decoder.batch_decode_with_posteriors(syndromes.data(), kShots, hard.data(), posterior.data(),
                                             iterations.data(), threads);
        std::string wrong;
        for (std::size_t shot = 0; shot < kShots; ++shot) {
            const std::size_t copy = shot % kPool;
            if (first && shot < kPool && graph.is_zero(shot)) {
                expected.iterations[copy] = iterations[shot];
                std::copy_n(hard.data() + shot * bits, bits, expected.hard.data() + copy * bits);
                std::copy_n(posterior.data() + shot * bits, bits, expected.posterior.data() + copy * bits);
            }
            const bool same =
                iterations[shot] == expected.iterations[copy] &&
                std::equal(hard.data() + shot * bits, hard.data() + (shot + 1U) * bits,
                           expected.hard.data() + copy * bits) &&
                std::memcmp(posterior.data() + shot * bits, expected.posterior.data() + copy * bits,
                            bits * sizeof(T)) == 0;
            if (!same && wrong.empty()) wrong = "shot " + std::to_string(shot);
        }
        expect(wrong.empty(), where + ", " + std::to_string(threads) + " threads: " + wrong);
        first = false;
    }
}

template <typename T>
void check_decoders(const std::vector<Graph>& all_graphs) {
    for (const Graph& graph : all_graphs) {
        if (graph.label != "random" && graph.label != "columns-of-2-3" && graph.label != "zero-pair") continue;
        for (const int alphabet : {0, 1, 2}) {
            for (const Rule rule : {Rule{0, 1}, Rule{0.25, 1}, Rule{0.5, 0.875}}) {
                for (const Schedule schedule : kEvery) {
                    check_decoder<T>(graph, alphabet, rule, schedule);
                }
            }
        }
    }
}

}  // namespace

int main() {
    const std::vector<Graph> all_graphs = graphs();
    check_engine<float>(all_graphs);
    check_engine<double>(all_graphs);
    check_engine<std::int16_t>(all_graphs);
    check_engine<std::int8_t>(all_graphs);
    check_decoders<std::int16_t>(all_graphs);
    check_decoders<std::int8_t>(all_graphs);
    tally.print();
    const int status = ldpc_test::finish();
    if (status != 0 || !ldpc_test::vector_streams<float>().empty()) return status;
    std::cout << "SKIP: no vector object runs here\n";
    return 77;
}
