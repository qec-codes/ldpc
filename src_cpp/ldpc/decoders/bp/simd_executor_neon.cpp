// simd_executor_neon.cpp
//
// The NEON build of the BP kernels in cpu/simd/bp_simd_kernels.inc. NEON
// belongs to the AArch64 baseline, so CMake builds this file with the library's
// ordinary flags wherever the compiler targets AArch64 with Advanced SIMD.
//
// The cross-shot kernels put independent shots into lanes: 4 for float, 2 for
// double, 8 for int16 and 16 for int8. The round of the ensemble's int8 members
// (layered_single_i8_neon.hpp) puts sixteen edges of one row into lanes.
//
// isa_neutral_std.hpp comes first, as in the x86 files. One vector instruction
// set cannot cause the duplicate symbols it guards against, but the
// standard-library templates are then instantiated in the same place
// everywhere.

#include "ldpc/decoders/isa_neutral_std.hpp"

#if defined(LDPC_BP_SIMD_NEON)
#define LDPC_SIMD_ISA_NEON 1
#include "cpu/simd/bp_simd_kernels.inc"
#include "cpu/simd/layered_single_i8_neon.hpp"
#endif
