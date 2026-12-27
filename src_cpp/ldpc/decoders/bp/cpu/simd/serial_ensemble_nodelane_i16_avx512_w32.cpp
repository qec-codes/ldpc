// serial_ensemble_nodelane_i16_avx512_w32.cpp
//
// The int16 node lane with AVX-512 on tiles of thirty-two check rows, one 512-bit register of words a slot. It runs on
// layouts with NodeLaneReads alone. The iteration, its bounds and its terms are those of
// serial_ensemble_nodelane_i16_avx512.cpp, whose build guard and CPU check it shares.

#include "node_lane_backend_internal.hpp"

#if defined(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX512)

#define LDPC_ENSEMBLE_I16_AVX512_W32 1
#include "../../shared/bp_fixed_point.hpp"
#include "i16_lane_vector.hpp"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

namespace ldpc::ensemble_simd::detail {

namespace {

struct NodeLanes : I16RowLanes {
    static constexpr std::size_t kLanes = kHorizontalVectorWidthAvx512I16;
    static v load(const std::int16_t* p) { return _mm512_loadu_si512(p); }
    static void store(std::int16_t* p, v a) { _mm512_storeu_si512(p, a); }
    static v min(v a, v b) { return _mm512_min_epu16(a, b); }
    static v max(v a, v b) { return _mm512_max_epu16(a, b); }
    static v lanes_of(std::uint32_t bits) { return _mm512_movm_epi16(bits); }
    static v signs(v a) { return _mm512_srai_epi16(a, 15); }
    static v signed_by(v a, v s) { return _mm512_mask_sub_epi16(a, _mm512_movepi16_mask(s), zero(), a); }
    static v pick(mask m, v t, v f) { return select(m, t, f); }
    static void prepare(v&, v&) {}
};

// The thirty-two words of one register of NodeLaneReads: a load, permutations of two registers each, or the words. Bits
// six to eight of a place say which of the permutations holds the word.
template <std::size_t kClass, typename Link>
inline __m512i planned_words(const std::int16_t* words, const Link*& source, const std::uint16_t*& index) noexcept {
    const Link* const s = source;
    source += std::size_t{1} << kClass;
    if constexpr (kClass == 0U) return NodeLanes::load(words + s[0]);
    if constexpr (kClass == 5U) return staged_words(words, s);
    const __m512i place = _mm512_load_si512(index);
    index += NodeLanes::kLanes;
    const auto named = [&](int bit) { return _mm512_test_epi16_mask(place, _mm512_set1_epi16(static_cast<short>(1 << bit))); };
    const auto two = [&](std::size_t i) {
        return _mm512_permutex2var_epi16(NodeLanes::load(words + s[i]), place, NodeLanes::load(words + s[i + 1U]));
    };
    if constexpr (kClass == 1U) return two(0);
    const __mmask32 sixth = named(6);
    const auto four = [&](std::size_t i) { return _mm512_mask_blend_epi16(sixth, two(i), two(i + 2U)); };
    if constexpr (kClass == 2U) return four(0);
    const __mmask32 seventh = named(7);
    const auto eight = [&](std::size_t i) { return _mm512_mask_blend_epi16(seventh, four(i), four(i + 4U)); };
    if constexpr (kClass == 3U) return eight(0);
    return _mm512_mask_blend_epi16(named(8), eight(0), eight(8));
}
#include "node_lane_reads_i16.inc"

}  // namespace

void node_lane_iteration_linked_avx512_i16_w32(const HorizontalBatchInputI16& input,
                                               const NodeLaneLayout& layout,
                                               const uint32_t* tile_syndrome,
                                               std::int16_t* words,
                                               std::int16_t* c2b,
                                               std::int16_t* pass_one,
                                               bool initial_round,
                                               std::int16_t* posterior) {
    run_node_lane_reads(input, layout, tile_syndrome, words, c2b, pass_one, initial_round, posterior);
}

}  // namespace ldpc::ensemble_simd::detail

#endif  // LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX512
