// node_lane_isa_probes.hpp
//
// What the CPU can run, asked once and kept: the CPUID bits, the registers that
// the operating system saves, and the LDPC_SIMD_BACKEND cap together. The node
// lane, BP's waves and the ensemble's kernels are entered only after these
// checks. A check is false in a build that has no kernel for it.
//
// A part of node_lane_backend_internal.hpp; the ensemble's
// serial_ensemble_backend_internal.hpp includes it directly. The definitions
// are in serial_ensemble_dispatch.cpp, which is compiled for the baseline, so
// that no other instruction runs before the answer is known.
//
// A new set of features gets a check of its own. Never widen an existing one,
// which would move the routes that use it.

#ifndef LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_ISA_PROBES_HPP
#define LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_ISA_PROBES_HPP


namespace ldpc::ensemble_simd::detail {

bool runtime_has_avx2() noexcept;

// AVX512F + AVX512DQ with OS-enabled opmask and ZMM state. Kept in the
// serial ensemble's baseline-ISA dispatch unit beside runtime_has_avx2() so
// no AVX-512 instruction is ever executed before this returns true.
bool runtime_has_avx512() noexcept;

// Full-register word arithmetic: AVX512F + DQ + BW and OS-enabled ZMM state.
// VL is deliberately absent; the width-32 cross-shot objects issue no
// 128/256-bit masked word operation.
bool runtime_has_avx512bw() noexcept;

// The above plus AVX512BW and AVX512VL: the word-granular saturating forms and
// their 256-bit encodings, which the integer node lanes, the integer vertical
// waves and the int16 edge row need. The other objects run without them.
bool runtime_has_avx512bw_vl() noexcept;

}  // namespace ldpc::ensemble_simd::detail

#endif  // LDPC_DECODERS_BP_CPU_SIMD_NODE_LANE_ISA_PROBES_HPP
