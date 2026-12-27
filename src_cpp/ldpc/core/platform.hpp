// platform.hpp
//
// Compiler and backend portability macros for the C++ tree: LDPC_HOST_DEVICE,
// LDPC_RESTRICT, LDPC_ALWAYS_INLINE, LDPC_COLD, LDPC_NOINLINE,
// LDPC_ALIGN_FUNCTION, LDPC_FLATTEN and LDPC_PREFETCH. With the compiler conditionals here,
// the algorithm code needs none.

#ifndef LDPC_CORE_PLATFORM_HPP
#define LDPC_CORE_PLATFORM_HPP

// LDPC_HOST_DEVICE marks a function as compilable for both host (CPU) and
// device (GPU) targets. On pure host compilers it disappears entirely, so it
// never affects CPU code generation or overload resolution.
#ifndef LDPC_HOST_DEVICE
#if defined(__CUDACC__) || defined(__HIPCC__)
#define LDPC_HOST_DEVICE __host__ __device__
#else
#define LDPC_HOST_DEVICE
#endif
#endif

// LDPC_RESTRICT expresses the standard C++ implementation extension for
// non-aliasing pointers. CUDA/HIP use the GNU-style spelling even when their
// host toolchain differs; plain MSVC uses its single-underscore spelling.
// Unknown compilers receive an empty, correctness-preserving fallback.
#ifndef LDPC_RESTRICT
#if defined(__CUDACC__) || defined(__HIPCC__)
#define LDPC_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define LDPC_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define LDPC_RESTRICT __restrict__
#else
#define LDPC_RESTRICT
#endif
#endif

// LDPC_ALWAYS_INLINE pins a small helper into its caller. Use it where losing
// the inline is a measured loss of speed, or where a shared header helper that
// per-ISA objects call must not be emitted there as an ISA-flagged COMDAT body
// (decoders/isa_neutral_std.hpp).
#ifndef LDPC_ALWAYS_INLINE
#if defined(_MSC_VER) && !defined(__clang__)
#define LDPC_ALWAYS_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define LDPC_ALWAYS_INLINE inline __attribute__((always_inline))
#else
#define LDPC_ALWAYS_INLINE inline
#endif
#endif

// LDPC_COLD marks a function that a default build never executes, so the
// toolchain emits it into the cold text section instead of between the kernels
// that do run. `noinline` alone does not do this: it keeps the body out of the
// caller but still places it in the hot section, where it moves the layout of
// the kernels around it.
#ifndef LDPC_COLD
#if defined(__GNUC__) || defined(__clang__)
#define LDPC_COLD __attribute__((cold, noinline))
#else
#define LDPC_COLD
#endif
#endif

// LDPC_NOINLINE keeps a body out of its callers without LDPC_COLD's
// cold-section placement, which also optimises the body for size: the
// checkpointed serial iterations are opt-in but carry the whole BP round of a
// member that runs them, so they are compiled for speed.
#ifndef LDPC_NOINLINE
#if defined(__GNUC__) || defined(__clang__)
#define LDPC_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define LDPC_NOINLINE __declspec(noinline)
#else
#define LDPC_NOINLINE
#endif
#endif

// LDPC_ALIGN_FUNCTION(n) starts a function's code on an n-byte boundary, so
// the placement of its loops stays independent of the size of unrelated code
// linked before it. Use it only on a hot loop whose speed is measured to
// depend on that placement.
#ifndef LDPC_ALIGN_FUNCTION
#if defined(__GNUC__) || defined(__clang__)
#define LDPC_ALIGN_FUNCTION(n) __attribute__((aligned(n)))
#else
#define LDPC_ALIGN_FUNCTION(n)
#endif
#endif

// LDPC_FLATTEN inlines a function's whole call tree into it. Like
// LDPC_ALWAYS_INLINE, use it only where the inliner's own choice is
// slower: the scalar ensemble member's round
// (serial_ensemble_scalar.cpp), where the heuristics outlined a row or edge
// step of the narrow int16 loop.
#ifndef LDPC_FLATTEN
#if defined(__GNUC__) || defined(__clang__)
#define LDPC_FLATTEN __attribute__((flatten))
#else
#define LDPC_FLATTEN
#endif
#endif

// LDPC_PREFETCH asks for the cache line of an address some work before it is
// read, where a table is read at places the processor cannot foresee.
#ifndef LDPC_PREFETCH
#if defined(__GNUC__) || defined(__clang__)
#define LDPC_PREFETCH(address) __builtin_prefetch(address)
#else
#define LDPC_PREFETCH(address) static_cast<void>(address)
#endif
#endif

#endif  // LDPC_CORE_PLATFORM_HPP
