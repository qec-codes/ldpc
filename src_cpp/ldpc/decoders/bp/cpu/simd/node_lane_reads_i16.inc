// node_lane_reads_i16.inc
//
// One iteration of the int16 node lane on NodeLaneReads (node_lane_layout.hpp), for its four units:
// serial_ensemble_nodelane_i16_avx512.cpp, _avx512_w32.cpp, _avx2.cpp and _neon.cpp. Each includes this file once, in
// its unnamed namespace, behind
//
// - `NodeLanes`, its row vocabulary (I16RowLanes) with the number of lanes, load and store; `min` and `max` of unsigned
//   words; `lanes_of`, all bits of the lanes that a tile's bits name; `signs`, all bits of the lanes with a sign;
//   `signed_by`, the value negated where another one is negative; and `pick`, the first of two values in the lanes
//   of a mask, of which `prepare` makes the first and the second ready once a row;
// - planned_words<kClass>, the next register of the reads, which moves the sources and the places on;
// - staged_words, a register of single words by their positions.

// `visit`, once for each of a tile's registers, class by class. A class names fewer registers than there are lanes, or
// its own words.
template <typename Visit>
inline void each_planned(const std::uint32_t* kinds, const Visit& visit) noexcept {
    const auto each = [&]<std::size_t kClass>() noexcept {
        // Not unrolled: a tile has few registers of a class.
#pragma GCC unroll 1
        for (auto n = kinds[kClass]; n != 0; --n) visit.template operator()<kClass>();
    };
    each.template operator()<0U>();
    each.template operator()<1U>();
    each.template operator()<2U>();
    each.template operator()<3U>();
    if constexpr (NodeLanes::kLanes > 8U) each.template operator()<4U>();
    if constexpr (NodeLanes::kLanes > 16U) each.template operator()<5U>();
}

// to[i] = from[at[i]], or `ceiling`[i] where that is smaller.
template <typename Link>
void gather_words(std::int16_t* to, const std::int16_t* from, const Link* at, std::size_t count,
                  const std::int16_t* ceiling = nullptr) noexcept {
    std::size_t i = 0;
    for (; i + NodeLanes::kLanes <= count; i += NodeLanes::kLanes) {
        const auto words = staged_words(from, at + i);
        NodeLanes::store(to + i, ceiling ? i16v_min(words, NodeLanes::load(ceiling + i)) : words);
    }
    for (; i < count; ++i) to[i] = ceiling && ceiling[i] < from[at[i]] ? ceiling[i] : from[at[i]];
}

// The prior plus every capped message of a column fits an int16, so every difference and every new posterior is exact,
// and the lanes need no mask: an idle lane reads the largest word, whose difference has a magnitude no smaller than any
// other's. In a row of one edge it is the second minimum.
//
// The first pass takes and keeps the difference negated, old message - posterior. Its sign says that the edge's value
// is positive, so the exclusive or over a tile's slots and their number give the parity of the values that are not. An
// idle lane's magnitude may be 32768: magnitudes are unsigned.
//
// A slot reads the update that came before for each column and writes its own
// updates in slot order.
template <bool kInitialRound, typename Link>
void node_lane_iteration_reads_i16(const HorizontalBatchInputI16& input,
                                   const NodeLaneLayout& layout,
                                   const std::vector<Link>& sources,
                                   const uint32_t* tile_syndrome,
                                   std::int16_t* words,
                                   std::int16_t* c2b,
                                   std::int16_t* pass_one,
                                   std::int16_t* posterior) {
    using V = NodeLanes;
    const auto sentinel = i16v_set1(kFixedPointMagnitudeMax);
    const auto transform = row_transform_of<V>(input);
    const NodeLaneReads& reads = layout.reads;
    const Link* source = sources.data();
    const std::uint16_t* index = reads.index.data();
    const std::uint32_t* kinds = reads.kinds.data();
    std::int16_t* message = c2b;
    std::int16_t* update = words + reads.base;
    for (int tile = 0; tile < layout.tile_count; ++tile, kinds += NodeLaneReads::kinds_of(V::kLanes)) {
        if (input.cutoff && input.cutoff->load(std::memory_order_relaxed) < input.cutoff_path) return;
        auto min1 = sentinel, min2 = sentinel;
        const int slots = layout.tile_slot_begin[tile + 1] - layout.tile_slot_begin[tile];
        auto sign = V::lanes_of(tile_syndrome[tile] ^ (slots % 2 ? 0U : ~0U));
        const std::int16_t* old = message;
        std::int16_t* save = pass_one;
        each_planned(kinds, [&]<std::size_t kClass>() {
            const auto word = planned_words<kClass>(words, source, index);
            const auto negated = i16v_subs(kInitialRound ? V::zero() : V::load(old), word);
            old += V::kLanes;
            V::store(save, negated);
            save += V::kLanes;
            bp::lanes::min_sum_row_fold<V>(min1, min2, i16v_abs(negated));
            sign = i16v_xor(sign, negated);
        });
        // The messages to an edge whose value is not positive; the others take them negated.
        sign = V::signs(sign);
        auto on_min1 = i16v_sub(i16v_xor(bp::lanes::min_sum_row_magnitude<V>(min2, transform), sign), sign);
        auto otherwise = i16v_sub(i16v_xor(bp::lanes::min_sum_row_magnitude<V>(min1, transform), sign), sign);
        V::prepare(on_min1, otherwise);
#pragma GCC unroll 1
        for (const std::int16_t* saved = pass_one; saved != save;
             saved += V::kLanes, message += V::kLanes, update += V::kLanes) {
            const auto negated = V::load(saved);
            const auto sent = V::signed_by(V::pick(V::eq(i16v_abs(negated), min1), on_min1, otherwise), negated);
            V::store(message, sent);
            V::store(update, i16v_sub(sent, negated));
        }
    }
    if (posterior)
        return gather_words(posterior, words, sources.data() + sources.size() - reads.columns, reads.columns);
    const std::uint16_t* to = reads.final_at.data();
    each_planned(kinds, [&]<std::size_t kClass>() {
        V::store(words + *to++, planned_words<kClass>(words, source, index));
    });
}

inline void run_node_lane_reads(const HorizontalBatchInputI16& input,
                                const NodeLaneLayout& layout,
                                const uint32_t* tile_syndrome,
                                std::int16_t* words,
                                std::int16_t* c2b,
                                std::int16_t* pass_one,
                                bool initial_round,
                                std::int16_t* posterior) {
    const auto run = [&](const auto& sources) {
        if (initial_round)
            node_lane_iteration_reads_i16<true>(input, layout, sources, tile_syndrome, words, c2b, pass_one, posterior);
        else
            node_lane_iteration_reads_i16<false>(input, layout, sources, tile_syndrome, words, c2b, pass_one, posterior);
    };
    if (layout.reads.wide_source.empty()) run(layout.reads.source);
    else run(layout.reads.wide_source);
}
