// vertical_wave_i16_avx512.cpp
//
// The int16 vertical wave (vertical_wave_i16.hpp) with AVX-512, sixteen columns
// in the lanes. The round is vertical_wave_i16_kernel.inc; only the operations
// of vertical_wave_i16_ops.hpp differ from AVX2.

#include "vertical_wave_i16_internal.hpp"
#if defined(LDPC_HAVE_BP_VERTICAL_WAVE_I16_AVX512)
#include "vertical_wave_i16_ops.hpp"
#include <bit>
#include <cstddef>
#include <cstdint>
#define LDPC_VERTICAL_I16_ROUND vertical_wave_round_avx512_i16
#include "vertical_wave_i16_kernel.inc"
#undef LDPC_VERTICAL_I16_ROUND
#endif
