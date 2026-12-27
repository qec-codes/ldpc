// vertical_wave_i16_ops_avx512.hpp
//
// The AVX-512 part of vertical_wave_i16_ops.hpp, which includes it inside its namespace.

#ifndef LDPC_BP_CPU_SIMD_VERTICAL_WAVE_I16_OPS_AVX512_HPP
#define LDPC_BP_CPU_SIMD_VERTICAL_WAVE_I16_OPS_AVX512_HPP
inline LaneMask mask_and(LaneMask a, LaneMask b) { return _kand_mask16(a,b); }
inline LaneMask mask_andnot(LaneMask a, LaneMask b) { return _kandn_mask16(a,b); }
inline LaneMask mask_or(LaneMask a, LaneMask b) { return _kor_mask16(a,b); }
inline LaneMask mask_xor(LaneMask a, LaneMask b) { return _kxor_mask16(a,b); }
inline LaneMask mask_not(LaneMask a) { return _knot_mask16(a); }
using RecordVector = __m512i;
inline RecordVector record_zero() { return _mm512_setzero_si512(); }
inline RecordVector record_set(int x) { return _mm512_set1_epi32(x); }
inline RecordVector record_load(const void* p) { return _mm512_load_si512(p); }
inline RecordVector record_load_unaligned(const void* p) { return _mm512_loadu_si512(p); }
inline void record_store(void* p, RecordVector a) { _mm512_store_si512(p,a); }
inline RecordVector record_widen(__m256i a) { return _mm512_cvtepi16_epi32(a); }
inline __m256i record_narrow(RecordVector a) { return _mm512_cvtepi32_epi16(a); }
inline RecordVector record_add(RecordVector a, RecordVector b) { return _mm512_add_epi32(a,b); }
inline RecordVector record_and(RecordVector a, RecordVector b) { return _mm512_and_si512(a,b); }
inline RecordVector record_or(RecordVector a, RecordVector b) { return _mm512_or_si512(a,b); }
inline RecordVector record_min(RecordVector a, RecordVector b) { return _mm512_min_epi32(a,b); }
inline LaneMask record_equal(RecordVector a, RecordVector b) { return _mm512_cmpeq_epi32_mask(a,b); }
inline LaneMask record_greater(RecordVector a, RecordVector b) { return _mm512_cmpgt_epi32_mask(a,b); }
inline LaneMask record_less(RecordVector a, RecordVector b) { return _mm512_cmplt_epi32_mask(a,b); }
inline LaneMask record_test(RecordVector a, RecordVector b) { return _mm512_test_epi32_mask(a,b); }
inline RecordVector record_blend(LaneMask mask, RecordVector a, RecordVector b) { return _mm512_mask_blend_epi32(mask,a,b); }
inline RecordVector record_shift_left(RecordVector a, int count) { return _mm512_slli_epi32(a,static_cast<unsigned>(count)); }
inline RecordVector record_shift_right(RecordVector a, int count) { return _mm512_srli_epi32(a,static_cast<unsigned>(count)); }
// GCC's non-optimised intrinsic bodies diagnose their own unsigned mask to
// signed builtin conversion. Scope suppression to these two intrinsic calls.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
inline RecordVector record_gather(RecordVector source, LaneMask mask, RecordVector index,
                                  const std::int32_t* base) {
    return _mm512_mask_i32gather_epi32(source,mask,index,base,4);
}
inline void record_scatter(std::int32_t* base, LaneMask mask, RecordVector index, RecordVector value) {
    _mm512_mask_i32scatter_epi32(base,mask,index,value,4);
}
#pragma GCC diagnostic pop
inline __m256i word_blend(LaneMask mask, __m256i a, __m256i b) { return _mm256_mask_blend_epi16(mask,a,b); }
inline void word_store(std::int16_t* p, LaneMask mask, __m256i value) { _mm256_mask_storeu_epi16(p,mask,value); }
inline LaneMask word_compare(__m256i a, __m256i b, int predicate) {
    return predicate == _MM_CMPINT_LE ? _mm256_cmp_epi16_mask(a,b,_MM_CMPINT_LE)
                                    : _mm256_cmp_epi16_mask(a,b,_MM_CMPINT_NE);
}
inline RecordVector record_mask_sub(RecordVector source, LaneMask mask, RecordVector a, RecordVector b) {
    return _mm512_mask_sub_epi32(source,mask,a,b);
}
inline RecordVector record_mask_or(RecordVector source, LaneMask mask, RecordVector a, RecordVector b) {
    return _mm512_mask_or_epi32(source,mask,a,b);
}
inline __m256i word_mask_sub(__m256i source, LaneMask mask, __m256i a, __m256i b) {
    return _mm256_mask_subs_epi16(source,mask,a,b);
}
#endif  // LDPC_BP_CPU_SIMD_VERTICAL_WAVE_I16_OPS_AVX512_HPP
