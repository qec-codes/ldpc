// fixed_point_codes.cpp: the integer stores' step from a code to a value, and the int8 store's sign pack.
//
// dequantize_llr is std::ldexp in every admitted format. The vector forms of both steps are their scalar expressions.

#include "support/check.hpp"
#include "support/parity_support.hpp"

#include "ldpc/decoders/bp/cpu/simd/bp_simd_engine.hpp"
#include "ldpc/decoders/ensemble/simd/serial_ensemble_backend.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace ldpc::ensemble_simd;
using ldpc_test::expect, ldpc_test::SplitMix64;

// The repair's hand-off is std::ldexp bit for bit: every int8 and int16 code, and random int32 ones with the extremes.
template <typename T>
void check_dequantise(int frac_bits, const std::vector<T>& codes) {
    std::size_t equal = 0;
    for (const T code : codes) {
        const double found = ldpc::bpsimd::dequantize_llr<T>(code, frac_bits);
        equal += std::bit_cast<std::uint64_t>(found) ==
                         std::bit_cast<std::uint64_t>(std::ldexp(static_cast<double>(code), -frac_bits))
                     ? 1U
                     : 0U;
    }
    expect(equal == codes.size(), "dequantize_llr, " + std::to_string(sizeof(T)) + " bytes, " +
                                      std::to_string(frac_bits) + " fraction bits");
}

template <typename T>
std::vector<T> all_codes() {
    std::vector<T> codes;
    for (int code = std::numeric_limits<T>::min(); code <= std::numeric_limits<T>::max(); ++code) {
        codes.push_back(static_cast<T>(code));
    }
    return codes;
}

void check_dequantised_codes() {
    for (int frac_bits = 0; frac_bits <= 6; ++frac_bits) check_dequantise(frac_bits, all_codes<std::int8_t>());
    for (int frac_bits = 0; frac_bits <= 14; ++frac_bits) check_dequantise(frac_bits, all_codes<std::int16_t>());
    constexpr std::int32_t kLeast = std::numeric_limits<std::int32_t>::min();
    constexpr std::int32_t kMost = std::numeric_limits<std::int32_t>::max(), kFloat = 1 << 24;
    std::vector<std::int32_t> codes{kLeast, kLeast + 1, -kFloat - 1, -kFloat, -1, 0, 1, kFloat, kFloat + 1, kMost - 1,
                                    kMost};
    SplitMix64 random(0x6465717561ULL);
    while (codes.size() < 100000U) codes.push_back(static_cast<std::int32_t>(random.next()));
    for (int frac_bits = 0; frac_bits <= 30; ++frac_bits) check_dequantise(frac_bits, codes);
}

// The int8 store's dequantisation and sign pack, on every code and at every length through the vector bodies and their
// tails, for the widest object and for the scalar cap. Neither writes past its count.
void check_int8_store() {
    std::vector<std::int8_t> codes = all_codes<std::int8_t>();
    SplitMix64 random(0x6938626f756eULL);
    while (codes.size() < 4096U + 77U) codes.push_back(static_cast<std::int8_t>(random.next()));
    for (const bool capped : {false, true}) {
        const auto cap = capped ? ldpc::runtime::CpuSimdBackend::Scalar : ldpc::runtime::CpuSimdBackend::Avx512;
        for (std::size_t count = 0; count <= codes.size(); count += count < 96U ? 1U : 997U) {
            const std::string where = "int8, " + std::to_string(count) + " codes: ";
            const auto check_values = [&]<typename Real>(Real, int frac_bits) {
                const Real step = std::ldexp(Real(1), -frac_bits);
                std::vector<Real> found(count + 1U, Real(-7)), expected;
                for (std::size_t index = 0; index < count; ++index) {
                    expected.push_back(static_cast<Real>(codes[index]) * step);
                }
                expected.push_back(Real(-7));
                fixed_point_dequantise(codes.data(), found.data(), count, step, capped, cap);
                expect(found == expected, where + "dequantisation");
            };
            for (int frac_bits = 0; frac_bits <= 3; ++frac_bits) {
                check_values(0.0F, frac_bits);
                check_values(0.0, frac_bits);
            }
            const std::size_t bytes = (count + 7U) / 8U;
            std::vector<std::uint8_t> packed(bytes + 1U, 0xA5U), signs(bytes, 0U);
            for (std::size_t index = 0; index < count; ++index) {
                signs[index / 8U] |= static_cast<std::uint8_t>((codes[index] <= 0 ? 1U : 0U) << (index % 8U));
            }
            signs.push_back(0xA5U);
            pack_nonpositive(codes.data(), count, packed.data(), capped, cap);
            expect(packed == signs, where + "sign pack");
        }
    }
}

}  // namespace

int main() {
    check_dequantised_codes();
    check_int8_store();
    return ldpc_test::finish();
}
