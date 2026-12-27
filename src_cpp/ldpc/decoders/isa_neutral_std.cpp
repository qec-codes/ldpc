// isa_neutral_std.cpp
//
// The one copy of the standard-library templates that the AVX2, AVX-512 and
// NEON units use. isa_neutral_std.hpp declares them and says why they must
// exist once.
//
// Compile this file without instruction-set flags.
// tools/lint/check_isa_comdat.py checks the result.

#include "isa_neutral_std.hpp"

template class std::vector<float>;
template class std::vector<double>;
template class std::vector<signed char>;
template class std::vector<unsigned char>;
template class std::vector<short>;
template class std::vector<unsigned short>;
template class std::vector<int>;
template class std::vector<unsigned int>;
template class std::vector<long>;
template class std::vector<unsigned long>;
template class std::vector<long long>;
template class std::vector<unsigned long long>;
template class std::vector<std::exception_ptr>;

template class std::basic_string<char>;

#ifdef __GLIBCXX__
template void std::vector<unsigned long>::_M_realloc_insert<
    unsigned long const&>(std::vector<unsigned long>::iterator,
                          unsigned long const&);
#if _GLIBCXX_RELEASE >= 14
template void std::vector<unsigned long>::_M_realloc_append<
    unsigned long const&>(unsigned long const&);
#endif
template std::vector<unsigned long>::iterator
std::__lower_bound<std::vector<unsigned long>::iterator, unsigned long,
                   ldpc::isa_neutral_detail::LowerBoundCompare>(
    std::vector<unsigned long>::iterator, std::vector<unsigned long>::iterator,
    unsigned long const&, ldpc::isa_neutral_detail::LowerBoundCompare);
template float* std::__copy_move_a2<false>(const float*, const float*, float*);
template float* std::__copy_move_a2<false>(float*, float*, float*);
template double* std::__copy_move_a2<false>(const double*, const double*, double*);
#endif
