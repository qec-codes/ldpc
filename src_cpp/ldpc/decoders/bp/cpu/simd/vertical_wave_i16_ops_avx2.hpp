// vertical_wave_i16_ops_avx2.hpp
//
// The AVX2 part of vertical_wave_i16_ops.hpp, which includes it inside its namespace.

#ifndef LDPC_BP_CPU_SIMD_VERTICAL_WAVE_I16_OPS_AVX2_HPP
#define LDPC_BP_CPU_SIMD_VERTICAL_WAVE_I16_OPS_AVX2_HPP
inline LaneMask mask_and(LaneMask a, LaneMask b) { return static_cast<LaneMask>(a & b); }
inline LaneMask mask_andnot(LaneMask a, LaneMask b) { return static_cast<LaneMask>(~a & b); }
inline LaneMask mask_or(LaneMask a, LaneMask b) { return static_cast<LaneMask>(a | b); }
inline LaneMask mask_xor(LaneMask a, LaneMask b) { return static_cast<LaneMask>(a ^ b); }
inline LaneMask mask_not(LaneMask a) { return static_cast<LaneMask>(~a); }
struct RecordVector { __m256i low, high; };
inline __m256i record_mask8(unsigned bits) {
    const auto selectors = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    return _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(static_cast<int>(bits)), selectors), selectors);
}
inline __m256i word_mask(LaneMask bits) {
    const auto selectors = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128,
                                            256, 512, 1024, 2048, 4096, 8192, 16384, -32768);
    return _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16(static_cast<short>(bits)), selectors), selectors);
}
inline RecordVector record_zero() { return {_mm256_setzero_si256(), _mm256_setzero_si256()}; }
inline RecordVector record_set(int x) { return {_mm256_set1_epi32(x), _mm256_set1_epi32(x)}; }
inline RecordVector record_load(const void* p) {
    const auto* words = static_cast<const __m256i*>(p);
    return {_mm256_load_si256(words), _mm256_load_si256(words + 1)};
}
inline RecordVector record_load_unaligned(const void* p) {
    const auto* words = static_cast<const __m256i*>(p);
    return {_mm256_loadu_si256(words), _mm256_loadu_si256(words + 1)};
}
inline void record_store(void* p, RecordVector a) {
    auto* words = static_cast<__m256i*>(p);
    _mm256_store_si256(words, a.low); _mm256_store_si256(words + 1, a.high);
}
inline RecordVector record_widen(__m256i a) {
    return {_mm256_cvtepi16_epi32(_mm256_castsi256_si128(a)),
            _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a, 1))};
}
inline __m256i record_narrow(RecordVector a) {
    // Every narrowed record magnitude/posterior is already inside int16.
    return _mm256_permute4x64_epi64(_mm256_packs_epi32(a.low, a.high), 0xD8);
}
inline RecordVector record_add(RecordVector a, RecordVector b) { return {_mm256_add_epi32(a.low,b.low), _mm256_add_epi32(a.high,b.high)}; }
inline RecordVector record_and(RecordVector a, RecordVector b) { return {_mm256_and_si256(a.low,b.low), _mm256_and_si256(a.high,b.high)}; }
inline RecordVector record_or(RecordVector a, RecordVector b) { return {_mm256_or_si256(a.low,b.low), _mm256_or_si256(a.high,b.high)}; }
inline RecordVector record_min(RecordVector a, RecordVector b) { return {_mm256_min_epi32(a.low,b.low), _mm256_min_epi32(a.high,b.high)}; }
inline LaneMask record_equal(RecordVector a, RecordVector b) {
    const auto low = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a.low,b.low))));
    const auto high = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a.high,b.high))));
    return static_cast<LaneMask>(low | (high << 8U));
}
inline LaneMask record_greater(RecordVector a, RecordVector b) {
    const auto low = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(a.low,b.low))));
    const auto high = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(a.high,b.high))));
    return static_cast<LaneMask>(low | (high << 8U));
}
inline LaneMask record_less(RecordVector a, RecordVector b) {
    const auto low = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(b.low,a.low))));
    const auto high = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(b.high,a.high))));
    return static_cast<LaneMask>(low | (high << 8U));
}
inline LaneMask record_test(RecordVector a, RecordVector b) { return mask_not(record_equal(record_and(a,b),record_zero())); }
inline RecordVector record_blend(LaneMask mask, RecordVector a, RecordVector b) {
    return {_mm256_blendv_epi8(a.low,b.low,record_mask8(mask)),
            _mm256_blendv_epi8(a.high,b.high,record_mask8(static_cast<unsigned>(mask) >> 8U))};
}
inline RecordVector record_shift_left(RecordVector a, int count) {
    return {_mm256_slli_epi32(a.low,count),_mm256_slli_epi32(a.high,count)};
}
inline RecordVector record_shift_right(RecordVector a, int count) {
    return {_mm256_srli_epi32(a.low,count),_mm256_srli_epi32(a.high,count)};
}
inline RecordVector record_gather(RecordVector source, LaneMask mask, RecordVector index,
                                  const std::int32_t* base) {
    return {_mm256_mask_i32gather_epi32(source.low,base,index.low,record_mask8(mask),4),
            _mm256_mask_i32gather_epi32(source.high,base,index.high,record_mask8(static_cast<unsigned>(mask) >> 8U),4)};
}
inline void record_scatter(std::int32_t* base, LaneMask mask, RecordVector index, RecordVector value) {
    alignas(32) std::int32_t indices[16], values[16];
    record_store(indices,index);record_store(values,value);
    unsigned remaining = mask;
    while (remaining != 0U) {
        const auto lane = static_cast<unsigned>(std::countr_zero(remaining));
        remaining &= remaining - 1U;
        base[indices[lane]] = values[lane];
    }
}
inline __m256i word_blend(LaneMask mask, __m256i a, __m256i b) { return _mm256_blendv_epi8(a,b,word_mask(mask)); }
inline void word_store(std::int16_t* p, LaneMask mask, __m256i value) {
    const auto old = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p),word_blend(mask,old,value));
}
inline LaneMask word_compare(__m256i a, __m256i b, int predicate) {
    const auto equal_or_greater = predicate == _MM_CMPINT_LE ? _mm256_cmpgt_epi16(a,b) : _mm256_cmpeq_epi16(a,b);
    const auto mask = _mm256_xor_si256(equal_or_greater,_mm256_set1_epi16(-1));
    const auto packed = _mm256_permute4x64_epi64(_mm256_packs_epi16(mask,_mm256_setzero_si256()),0xD8);
    return static_cast<LaneMask>(_mm_movemask_epi8(_mm256_castsi256_si128(packed)));
}
inline RecordVector record_mask_sub(RecordVector source, LaneMask mask, RecordVector a, RecordVector b) {
    return record_blend(mask,source,{_mm256_sub_epi32(a.low,b.low),_mm256_sub_epi32(a.high,b.high)});
}
inline RecordVector record_mask_or(RecordVector source, LaneMask mask, RecordVector a, RecordVector b) {
    return record_blend(mask,source,record_or(a,b));
}
inline __m256i word_mask_sub(__m256i source, LaneMask mask, __m256i a, __m256i b) {
    return word_blend(mask,source,_mm256_subs_epi16(a,b));
}
#endif  // LDPC_BP_CPU_SIMD_VERTICAL_WAVE_I16_OPS_AVX2_HPP
