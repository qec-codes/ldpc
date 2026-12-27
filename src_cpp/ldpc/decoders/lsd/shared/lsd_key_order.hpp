// shared/lsd_key_order.hpp
//
// The order in which LSD takes bits: by reliability key, NaN last, with ties
// broken by a cyclic rank. The CPU decoder and the CUDA kernels
// (gpu/key_order.cuh) both use it.
//
// It is a template in the key's own type. The CPU compares double keys and the
// device its stored LLR type, without converting. Going from float to double
// keeps the order exactly, so both rank any two float keys alike.
//
// Change the order here only. A second version of the NaN rule would let the
// two backends drift apart.

#ifndef LDPC_DECODERS_LSD_SHARED_LSD_KEY_ORDER_HPP
#define LDPC_DECODERS_LSD_SHARED_LSD_KEY_ORDER_HPP

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "../../../core/platform.hpp"

namespace ldpc::lsd_detail {

// Both the bit and the reduced shift are in [0, n). Their sum fits unsigned
// even on a matrix with more than INT_MAX / 2 columns.
LDPC_HOST_DEVICE constexpr int cyclic_rank(int bit, int n, int shift) noexcept {
    const auto sum = static_cast<unsigned>(bit) + static_cast<unsigned>(shift);
    const auto count = static_cast<unsigned>(n);
    return static_cast<int>(sum >= count ? sum - count : sum);
}

// Growth-key order, total over every value a key can hold.
//
// Raw `<` is not enough: a NaN key compares false against everything, so 1 and
// NaN look equivalent, and NaN and 2, although 1 < 2. That is not a strict weak
// ordering, which puts std::sort and the std::*_heap family outside their
// contract and makes a linear scan's winner depend on the order in which the
// boundary happens to be walked.
// Ranking unordered (NaN) keys after every ordered one restores totality
// without changing a single comparison between ordered keys: for those this
// is exactly `lhs < rhs`, infinities included. -0.0 and +0.0 stay equivalent
// and fall through to the (rank, bit) tiebreak, as do two NaNs.
//
// solve()/decode() reject non-finite LLRs; the prevalidated pipeline entry
// point takes BP's posteriors unvalidated. Every BP posterior is finite
// (bounded priors and minima, alpha <= 1), so a non-finite key is containment
// no input reaches. With this order such a shot decodes
// deterministically, and identically whichever selection structure the
// cluster happens to be using: a NaN-keyed bit is simply the last one any
// cluster grows into, after one whose key is +infinity. Every key
// comparison of the LSD family (the CPU heap, boundary rescan, equal-cost
// bucket, single-column repair and whole-matrix fallback, and the CUDA
// frontier minima and merge sorts) goes through this one function, so all of
// them agree. The CUDA radix runs (gpu/radix_runs.cuh) cannot take a
// comparator: they sort key_bits (below), this same order as integers, and
// the merge that joins them compares through this function. The CPU single-bit
// rescan compares CandidateImage (below), the same order again.
template <class T>
LDPC_HOST_DEVICE inline bool key_cheaper(T lhs, T rhs) noexcept {
    if (lhs < rhs) {
        return true;
    }
    if (rhs < lhs) {
        return false;
    }
    return !std::isnan(lhs) && std::isnan(rhs);
}

// The same order as unsigned integers. key_bits is strictly increasing over
// the ordered keys, gives -0.0 and +0.0 one image, and gives every NaN the
// all-ones image, above +infinity: key_cheaper(x, y) exactly when
// key_bits(x) < key_bits(y). The CUDA radix runs sort these bits.
template <class T>
using KeyBits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;

template <class T>
LDPC_HOST_DEVICE inline KeyBits<T> key_bits(T key) noexcept {
    using U = KeyBits<T>;
    constexpr U sign = U(1) << (8 * sizeof(U) - 1);
    U bits;
    if constexpr (std::is_integral_v<T>) bits = static_cast<U>(key);
    else std::memcpy(&bits, &key, sizeof(bits));
    const U image = (bits & sign) ? ~bits : (bits | sign);
    if constexpr (std::is_integral_v<T>) return image;

    // IEEE magnitudes above infinity are NaNs. Classify in integers
    // to keep signalling NaNs out of floating-point comparisons.
    const T infinity = std::numeric_limits<T>::infinity();
    U inf;
    std::memcpy(&inf, &infinity, sizeof(inf));
    const U magnitude = bits & ~sign;
    return magnitude > inf ? ~U(0) : (magnitude == 0 ? sign : image);
}

// A candidate's place in the (key, rank, bit) order, as integers: key_bits is
// key_cheaper's order and the cyclic rank is a bijection of the bit, so two
// distinct bits never tie and the bit tiebreak cannot fire. Any key type: a
// double key has no room for its rank in one word, so the pair compares key
// bits first and reads the rank on an exact tie. The worst image is the start of
// a minimum: every candidate, a NaN-keyed one included, comes before it.
template <class T>
struct CandidateImage {
    KeyBits<T> key = ~KeyBits<T>(0);
    std::int32_t rank = std::numeric_limits<std::int32_t>::max();
};

template <class T>
LDPC_HOST_DEVICE inline bool image_cheaper(const CandidateImage<T>& lhs,
                                           const CandidateImage<T>& rhs) noexcept {
    return lhs.key < rhs.key || (lhs.key == rhs.key && lhs.rank < rhs.rank);
}

// A float key's image above a 32-bit cyclic rank: for bits of one matrix,
// key_image(a) < key_image(b) exactly when a comes first under key_cheaper
// then the rank, and equal images are the same bit, so a minimum or a sort
// compares one integer. A double key has no 64-bit image; its selections
// compare a CandidateImage or keep the comparator.
LDPC_HOST_DEVICE inline std::uint64_t key_image(float key, std::uint32_t rank) noexcept {
    return (std::uint64_t(key_bits(key)) << 32) | rank;
}

}  // namespace ldpc::lsd_detail

#endif  // LDPC_DECODERS_LSD_SHARED_LSD_KEY_ORDER_HPP
