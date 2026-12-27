// isa_neutral_std.hpp
//
// Keeps standard-library code out of the units compiled for AVX2 and AVX-512.
// Every such unit must include this header first.
//
// The problem: a unit compiled with -mavx512* emits each std:: template it
// uses, such as a constructor of std::vector<float>, as a weak symbol whose
// name does not mention the instruction set. The linker keeps one copy of each
// name. If it keeps the AVX-512 one, ordinary code runs it on every host and
// crashes where AVX-512 is missing, whatever the run-time dispatch decides.
//
// The remedy: the `extern template` lines below stop a unit from emitting these
// templates, and isa_neutral_std.cpp, compiled without flags, holds the only
// copies. A copy that the compiler inlines is harmless, because it is part of a
// function that only the dispatch enters.
//
// When tools/lint/run_isa_comdat_gate.sh reports a new std:: symbol, add it
// here and in isa_neutral_std.cpp. Do not silence the check.

#ifndef LDPC_DECODERS_ISA_NEUTRAL_STD_HPP
#define LDPC_DECODERS_ISA_NEUTRAL_STD_HPP

#if defined(__x86_64__) && defined(__AVX__)
#include <version>
#if defined(_LIBCPP_VERSION)
// libc++ keeps its inline members out of `extern template`, so a unit would still emit them as shared AVX code. Here
// they get internal linkage: each flagged unit calls copies of its own, and the linker has none to choose from.
#undef _LIBCPP_HIDE_FROM_ABI
#define _LIBCPP_HIDE_FROM_ABI \
    _LIBCPP_HIDDEN _LIBCPP_EXCLUDE_FROM_EXPLICIT_INSTANTIATION __attribute__((__internal_linkage__))
#endif
#endif

#include <algorithm>
#include <exception>
#include <string>
#include <vector>

// The types that the units use: the message types (float, double, int8, int16,
// int32), the VLanes<T>::mask types (uint8 to uint64 with AVX2; __mmask8 to
// __mmask64, which are unsigned char to unsigned long long, with AVX-512) and
// index or bit buffers (int, uint64_t). Both unsigned long and unsigned long
// long are listed, because uint64_t is the first and __mmask64 the second, and
// the two have different symbol names.
//
// `extern template` cannot stop everything. The compiler may inline the body
// that it sees, and the inlined body instantiates whatever it calls; that is
// why std::__lower_bound is named below as well as std::lower_bound. Three
// shapes are out of its reach: functions that are not templates (the
// exception_ptr members), specialisations that the library reaches through a
// helper not named here, and the inline members of this library. Give such a
// function one baseline definition (ScalarWorkspace<float>::ensure in
// scalar_executor.cpp, the constructor of AsyncCohortStreamRecord in
// serial_ensemble_scalar.cpp), or mark a small hot one LDPC_ALWAYS_INLINE, so
// that no copy is emitted (SectorPhiTable16::bucket and ::inv). A weak copy
// with no instruction beyond baseline x86-64 is harmless; the check fails only
// on one that leaves the baseline and lists the rest.
//
// The check reads the objects of the units, compiled at -O1 with the
// sanitisers. It cannot read a linked _core library, where each symbol has one
// copy already, and at -O3 most of these members are inlined, so silence there
// proves little. AVX-512VL instructions on xmm and ymm registers print like
// their AVX2 forms and differ only in the 0x62 prefix byte, so a text search of
// a disassembly finds nothing.
extern template class std::vector<float>;
extern template class std::vector<double>;
extern template class std::vector<signed char>;
extern template class std::vector<unsigned char>;
extern template class std::vector<short>;
extern template class std::vector<unsigned short>;
extern template class std::vector<int>;
extern template class std::vector<unsigned int>;
extern template class std::vector<long>;
extern template class std::vector<unsigned long>;
extern template class std::vector<long long>;
extern template class std::vector<unsigned long long>;
// The worker-error slots of the cross-shot teams; their sized constructor
// zero-fills in vector registers under the ISA flags.
extern template class std::vector<std::exception_ptr>;

// The cross-shot ensemble objects build decline sentences, so they instantiate
// the string too. libstdc++ stops declaring its own extern template for
// basic_string past C++14, so the shield has to name it here.
extern template class std::basic_string<char>;

// Specialisations that `extern template class` cannot reach, observed
// in the cross-shot objects' gate output: a member template (reached through
// push_back on the compacted-shot vector) and a free function template
// (reached through lower_bound over the same vector). Access checking does
// not apply to an explicit instantiation directive, which is why the private
// member can be named from here.
//
// These helpers are libstdc++'s, so they sit under the same guard: another
// standard library spells its reallocation helper differently, and
// naming a member it does not have is a compile error.
#ifdef __GLIBCXX__
namespace ldpc::isa_neutral_detail {
// libstdc++ 16 changed __lower_bound from an iterator/value comparator to a
// value/value comparator. Shield the specialisation its public lower_bound
// actually calls in each release; both the declaration and baseline
// definition use this alias, so neither form can leak into an ISA object.
#if _GLIBCXX_RELEASE >= 16
using LowerBoundCompare = std::less<void>;
#else
using LowerBoundCompare = __gnu_cxx::__ops::_Iter_less_val;
#endif
}  // namespace ldpc::isa_neutral_detail

extern template void std::vector<unsigned long>::_M_realloc_insert<
    unsigned long const&>(std::vector<unsigned long>::iterator,
                          unsigned long const&);
// From libstdc++ 14, push_back reallocates through _M_realloc_append instead.
#if _GLIBCXX_RELEASE >= 14
extern template void std::vector<unsigned long>::_M_realloc_append<
    unsigned long const&>(unsigned long const&);
#endif
// The public lower_bound is not enough: an explicit instantiation declaration
// suppresses out-of-line emission but still lets the compiler inline the body,
// and the inlined body instantiates the __lower_bound it calls. So the shield
// has to name that one, comparator type included. The name is libstdc++'s, and
// so is the gate.
extern template std::vector<unsigned long>::iterator
std::__lower_bound<std::vector<unsigned long>::iterator, unsigned long,
                   ldpc::isa_neutral_detail::LowerBoundCompare>(
    std::vector<unsigned long>::iterator, std::vector<unsigned long>::iterator,
    unsigned long const&, ldpc::isa_neutral_detail::LowerBoundCompare);

// libstdc++ 16 exposes these copies out of line under Clang's sanitiser
// build. Deduce the iterator arguments so the declarations also match older
// releases, before __copy_move_a2 gained a separate sentinel parameter.
extern template float* std::__copy_move_a2<false>(
    const float*, const float*, float*);
extern template float* std::__copy_move_a2<false>(float*, float*, float*);
extern template double* std::__copy_move_a2<false>(
    const double*, const double*, double*);
#endif

#endif  // LDPC_DECODERS_ISA_NEUTRAL_STD_HPP
