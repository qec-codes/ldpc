// simd_executor_avx2.cpp
//
// The AVX2 build of the BP kernels in cpu/simd/bp_simd_kernels.inc. CMake
// compiles it with -mavx2 -mfma -mbmi2 where the compiler has them.
//
// isa_neutral_std.hpp must be included first; that header says why.

#include "ldpc/decoders/isa_neutral_std.hpp"

// The round of the ensemble's int8 members (layered_single_i8_avx2.hpp) is in
// this unit alone, as its symbol is external, and has the unit's code generation
// flags.

#if defined(LDPC_BP_SIMD_AVX2)
#define LDPC_SIMD_ISA_AVX2 1
#include "cpu/simd/bp_simd_kernels.inc"
#include "cpu/simd/layered_single_i8_avx2.hpp"
#endif
