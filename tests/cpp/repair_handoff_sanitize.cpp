// repair_handoff_sanitize.cpp
//
// The one repair hand-off sanitise (bp/shared/bp_numerics.hpp) and the CPU
// hand-offs that apply it:
//   1. the element rule, float and double: NaN (either sign) becomes +0,
//      +-inf becomes +-bound, and every finite value (-0.0, the smallest
//      subnormal, the extremes, random values) passes bit for bit; the
//      integer-store bound is the dequantised saturation (Q10.5 -> 32767/32);
//   2. the direct pipelines' private repair entry, reached through the
//      LDPC_REPAIR_HANDOFF_TESTING friend: BP+OSD and BP+LSD, float and double, each handed a
//      posterior row holding +-inf and NaN of both signs. Each repair is
//      satisfied (a feasible target), counts one invocation, leaves the row
//      equal to the sanitised one where it sanitises in place, and equals an
//      independent public solve of the sanitised row;
//   3. the row of the inter-frame lanes (add_prior_residual): an int16 lane's
//      row gets back what its prior lost in the store.
// Exit codes: 0 pass, 1 fail.

#include "ldpc/decoders/bp/shared/bp_numerics.hpp"
#include "ldpc/decoders/lsd/lsd_decoder.hpp"
#include "ldpc/decoders/osd/osd_decoder.hpp"
#include "ldpc/decoders/pipelines/bp_lsd_decoder.hpp"
#include "ldpc/decoders/pipelines/bp_osd_decoder.hpp"
#include "ldpc/decoders/pipelines/bp_repair_pipeline.hpp"
#include "ldpc/decoders/pipelines/order0_policy.hpp"
#include "support/check.hpp"
#include "support/csr_syndrome.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <vector>

using ldpc_test::expect, ldpc_test::finish;

namespace ldpc {

// The test-only seam the pipelines befriend under LDPC_REPAIR_HANDOFF_TESTING.
struct RepairHandoffTestAccess {
    template <class Decoder, typename T>
    static bool repair(Decoder& decoder, const std::vector<uint8_t>& syndrome,
                       std::vector<T>& llrs, std::vector<uint8_t>& out,
                       uint64_t& invocations) {
        decoder.repair_failed_bp_shot(detail::SyndromeView(syndrome.data(), syndrome.size()),
                                      std::span<T>(llrs.data(), llrs.size()),
                                      detail::MutableRowView(out.data(), out.size()),
                                      false, 1, &invocations);
        return decoder.last_converged_;
    }
};

}  // namespace ldpc

namespace {

using ldpc::PCM;
using ldpc_test::low_bit_syndrome, ldpc_test::same_bits;

// The documented rule, spelled independently of the library's.
template <typename T>
T expected_value(T value, T bound) {
    if (value != value) return T(0);
    if (value == std::numeric_limits<T>::infinity()) return bound;
    if (value == -std::numeric_limits<T>::infinity()) return -bound;
    return value;
}

template <typename T>
void check_element_rule(const std::string& tag) {
    const T inf = std::numeric_limits<T>::infinity();
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const T max = std::numeric_limits<T>::max();
    expect(ldpc::bp::handoff_llr_bound<T>() == max, tag + ": the float bound is the largest finite value");
    const std::vector<T> hostile{nan, -nan, inf, -inf};
    for (const T value : hostile) {
        const T out = ldpc::bp::sanitize_handoff_llr(value);
        expect(std::isfinite(out), tag + ": a non-finite value leaves finite");
        expect(same_bits(out, expected_value(value, max)), tag + ": NaN to +0, +-inf to +-max");
    }
    std::vector<T> finite{T(0), T(-0.0), std::numeric_limits<T>::denorm_min(),
                          -std::numeric_limits<T>::denorm_min(), max, std::numeric_limits<T>::lowest(),
                          std::numeric_limits<T>::min(), T(1), T(-1)};
    std::mt19937_64 rng(0x5a17u);
    std::uniform_real_distribution<double> draw(-1e6, 1e6);
    for (int i = 0; i < 2000; ++i) finite.push_back(static_cast<T>(draw(rng)));
    for (const T value : finite) {
        expect(same_bits(ldpc::bp::sanitize_handoff_llr(value), value), tag + ": a finite value passes bit for bit");
        expect(same_bits(ldpc::bp::sanitize_handoff_llr(value, T(2)), value),
               tag + ": a finite value passes under any bound");
    }
    // The integer-store bound: the dequantised saturation of the store's
    // fraction (Q10.5: 32767 / 32), and infinities map onto it.
    const T q10_5 = ldpc::bp::handoff_llr_bound<T>(T(1) / T(32), 32767);
    expect(q10_5 == T(32767) / T(32), tag + ": Q10.5 saturation is 32767/32");
    expect(ldpc::bp::sanitize_handoff_llr(inf, q10_5) == q10_5 &&
               ldpc::bp::sanitize_handoff_llr(-inf, q10_5) == -q10_5 &&
               same_bits(ldpc::bp::sanitize_handoff_llr(nan, q10_5), T(0)),
           tag + ": an integer store maps onto its saturation");
    std::vector<T> row = hostile;
    row.insert(row.end(), finite.begin(), finite.begin() + 9);
    std::vector<T> want(row.size());
    for (std::size_t i = 0; i < row.size(); ++i) want[i] = expected_value(row[i], max);
    ldpc::bp::sanitize_handoff_llrs(row.data(), row.size());
    bool equal = true;
    for (std::size_t i = 0; i < row.size(); ++i) equal &= same_bits(row[i], want[i]);
    expect(equal, tag + ": the in-place row form equals the element rule");
    // The row form's finite scan: an all-finite row passes bit for bit, and a
    // lone non-finite value is caught at every position of an odd-length row
    // (the vector body and its scalar tail alike).
    std::vector<T> clean(finite.begin(), finite.begin() + 37);
    const std::vector<T> before = clean;
    ldpc::bp::sanitize_handoff_llrs(clean.data(), clean.size());
    equal = true;
    for (std::size_t i = 0; i < clean.size(); ++i) equal &= same_bits(clean[i], before[i]);
    expect(equal, tag + ": an all-finite row passes bit for bit");
    for (const T value : hostile) {
        bool caught = true;
        for (std::size_t at = 0; at < before.size(); ++at) {
            std::vector<T> one = before;
            one[at] = value;
            ldpc::bp::sanitize_handoff_llrs(one.data(), one.size());
            caught &= same_bits(one[at], expected_value(value, max));
            for (std::size_t i = 0; i < one.size(); ++i) caught &= i == at || same_bits(one[i], before[i]);
        }
        expect(caught, tag + ": a lone non-finite value is sanitised at every row position");
    }
}

// A random parity-check matrix of the given column weight (two is graphlike).
PCM random_pcm(std::mt19937_64& rng, int checks_, int bits, int weight = 3) {
    std::vector<std::vector<uint8_t>> dense(static_cast<std::size_t>(checks_),
                                            std::vector<uint8_t>(static_cast<std::size_t>(bits), 0));
    for (int bit = 0; bit < bits; ++bit) {
        int placed = 0;
        while (placed < weight) {
            const auto row = static_cast<std::size_t>(rng() % static_cast<std::uint64_t>(checks_));
            if (dense[row][static_cast<std::size_t>(bit)] == 0) {
                dense[row][static_cast<std::size_t>(bit)] = 1;
                ++placed;
            }
        }
    }
    std::vector<int> ptr{0}, ind;
    for (const auto& row : dense) {
        for (int bit = 0; bit < bits; ++bit)
            if (row[static_cast<std::size_t>(bit)]) ind.push_back(bit);
        ptr.push_back(static_cast<int>(ind.size()));
    }
    return PCM(checks_, bits, ptr, ind);
}

// A posterior row with both NaN signs and both infinities among finite values.
template <typename T>
std::vector<T> hostile_row(std::mt19937_64& rng, int bits) {
    std::uniform_real_distribution<double> draw(-4.0, 6.0);
    std::vector<T> row(static_cast<std::size_t>(bits));
    for (auto& v : row) v = static_cast<T>(draw(rng));
    const T inf = std::numeric_limits<T>::infinity(), nan = std::numeric_limits<T>::quiet_NaN();
    const T specials[] = {nan, inf, -inf, -nan};
    for (int bit = 0; bit < bits; bit += 3) row[static_cast<std::size_t>(bit)] = specials[(bit / 3) % 4];
    return row;
}

template <typename T>
std::vector<T> sanitised(const std::vector<T>& row) {
    std::vector<T> out(row.size());
    for (std::size_t i = 0; i < row.size(); ++i) out[i] = expected_value(row[i], std::numeric_limits<T>::max());
    return out;
}

template <typename T>
bool rows_equal(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!same_bits(a[i], b[i])) return false;
    return true;
}

template <typename T, class Decoder, class Solver>
void check_maintained(std::mt19937_64& rng, const std::string& tag) {
    const PCM pcm = random_pcm(rng, 12, 24);
    ldpc::BpOptions<T> bp_options;
    bp_options.max_iterations = 5;
    bp_options.schedule = ldpc::BpSchedule::Flooding;
    bp_options.check_update = ldpc::BpCheckUpdate::MinSum;
    Decoder decoder(pcm, std::vector<T>(24, T(0.05)), bp_options);
    for (int trial = 0; trial < 20; ++trial) {
        std::vector<uint8_t> error(24);
        for (auto& v : error) v = static_cast<uint8_t>(rng() % 5 == 0);
        const auto s = low_bit_syndrome(pcm, error);
        auto llrs = hostile_row<T>(rng, 24);
        const auto clean = sanitised(llrs);
        std::vector<uint8_t> out(24, 0);
        uint64_t invocations = 0;
        const bool converged = ldpc::RepairHandoffTestAccess::repair(decoder, s, llrs, out, invocations);
        expect(converged && invocations == 1, tag + ": one satisfied repair");
        expect(low_bit_syndrome(pcm, out) == s, tag + ": the repair satisfies the shot");
        Solver reference(pcm);
        expect(rows_equal(llrs, clean), tag + ": the posterior row is sanitised in place");
        expect(out == reference.solve(s, clean), tag + ": equals the public solve of the sanitised row");
    }
}

struct Lane : ldpc::detail::BpRepairPipeline<std::int16_t, ldpc::detail::Osd0Policy> {
    using Base = ldpc::detail::BpRepairPipeline<std::int16_t, ldpc::detail::Osd0Policy>;
    explicit Lane(const PCM& pcm)
        : Base(pcm, {0.05, 0.1, 0.2}, false, 5, ldpc::BpSimdDecoder<std::int16_t>::kFracBitsFromSchedule, 0.0, 1, 0,
               1.0, ldpc::OsdOptions<double>{}, ldpc::BpSchedule::SerialHorizontalCheckwise) {}
    using Base::bp, Base::add_prior_residual;
};

void check_prior_residual() {
    const Lane lane(PCM(2, 3, {0, 2, 4}, {0, 1, 1, 2}));
    std::vector<double> row(3);
    const auto& prior = lane.bp().channel_llrs_master();
    for (std::size_t bit = 0; bit < 3; ++bit) row[bit] = lane.bp().dequantize(lane.bp().channel_llrs_quantized()[bit]);
    expect(row != prior, "int16 lane: the store rounds the prior");
    lane.add_prior_residual(row.data());
    for (std::size_t bit = 0; bit < 3; ++bit) {
        expect(std::abs(row[bit] - prior[bit]) < 1e-12, "int16 lane: the row of the prior's codes becomes the prior");
    }
}

}  // namespace

int main() {
    check_element_rule<float>("f32");
    check_element_rule<double>("f64");
    std::mt19937_64 rng(0x11c1a3bu);
    check_maintained<float, ldpc::BpOsdDecoder<float>, ldpc::OsdDecoder<float>>(rng, "BP+OSD f32");
    check_maintained<double, ldpc::BpOsdDecoder<double>, ldpc::OsdDecoder<double>>(rng, "BP+OSD f64");
    check_maintained<float, ldpc::BpLsdDecoder<float>, ldpc::LsdDecoder<float>>(rng, "BP+LSD f32");
    check_maintained<double, ldpc::BpLsdDecoder<double>, ldpc::LsdDecoder<double>>(rng, "BP+LSD f64");
    check_prior_residual();
    return finish();
}
