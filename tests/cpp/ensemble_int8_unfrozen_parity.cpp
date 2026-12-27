// ensemble_int8_unfrozen_parity.cpp: the int8 store of the ensembles with `sticky_posterior = false`.
//
// Reference: BpSimdDecoder<int8_t> after set_sticky_posterior(false), member by member. A horizontal member with check
// order pi decodes the matrix pcm[pi, :], a vertical one with bit order pi the matrix pcm[:, pi]. Codes and rounds must
// be the reference's, and on some shots of each axis the frozen decoder must differ from it.

#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#include "support/pcm_fixtures.hpp"

#include "ldpc/ldpc.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

using ldpc_test::at, ldpc_test::expect;

namespace {

using namespace ldpc;
using Axis = SerialEnsembleAxis;
using Bytes = std::vector<std::uint8_t>;
using Ensemble = SerialScheduleEnsemble<float>;

constexpr int kMembers = 3, kRounds = 6;

ldpc_test::Tally tally;

struct Lane {
    std::vector<int> codes;  // in the order of the original bits
    int rounds;
    bool operator==(const Lane&) const = default;
};

Lane reference(const PCM& pcm, const std::vector<float>& probs, const SerialEnsembleMember& member, const Bytes& syndrome,
               const SerialEnsembleOptions<float>& options, int frac_bits, bool sticky) {
    const bool horizontal = member.axis == Axis::HorizontalChecks;
    std::vector<int> rows(static_cast<std::size_t>(pcm.check_count)), bits(static_cast<std::size_t>(pcm.bit_count));
    std::iota(rows.begin(), rows.end(), 0);
    std::iota(bits.begin(), bits.end(), 0);
    (horizontal ? rows : bits) = member.order;
    std::vector<int> position(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) at(position, bits[i]) = static_cast<int>(i);
    std::vector<std::vector<int>> lists;
    Bytes target;
    for (const int row : rows) {
        lists.emplace_back();
        for (int edge = at(pcm.csr_ptr, row); edge < at(pcm.csr_ptr, row + 1); ++edge) {
            lists.back().push_back(at(position, at(pcm.csr_ind, edge)));
        }
        std::sort(lists.back().begin(), lists.back().end());
        target.push_back(at(syndrome, row));
    }
    std::vector<double> priors;
    for (const int bit : bits) priors.push_back(static_cast<double>(at(probs, bit)));
    BpSimdDecoder<std::int8_t> lane(
        ldpc_test::pcm_from_rows(pcm.bit_count, lists), priors, false, kRounds, frac_bits,
        static_cast<double>(options.bp.min_sum_offset), 1, 0, static_cast<double>(options.bp.min_sum_normalization),
        horizontal ? BpSchedule::SerialHorizontalCheckwise : BpSchedule::SerialVerticalBitwise);
    lane.set_sticky_posterior(sticky);
    lane.decode(target);
    Lane out{std::vector<int>(bits.size()), lane.last_iters()};
    const std::vector<double> llrs = lane.decoding_llrs();
    for (std::size_t i = 0; i < bits.size(); ++i) {
        at(out.codes, bits[i]) = static_cast<int>(std::lround(std::ldexp(llrs[i], frac_bits)));
    }
    return out;
}

// `fraction` of -1 is the store's own format for the axis.
void check(const PCM& pcm, Axis axis, bool layered, bool transform, int fraction) {
    std::vector<float> probs(static_cast<std::size_t>(pcm.bit_count));
    for (std::size_t bit = 0; bit < probs.size(); ++bit) probs[bit] = 0.002F + 0.011F * static_cast<float>(bit % 8);
    const auto members = layered ? Ensemble::generate_layered_members(pcm, kMembers, 9, axis)
                                 : Ensemble::generate_members(pcm, kMembers, 9, {axis});
    SerialEnsembleOptions<float> options;
    options.bp.max_iterations = kRounds;
    options.bp.min_sum_offset = transform ? 0.5F : 0.0F;
    options.bp.min_sum_normalization = transform ? 0.75F : 1.0F;
    options.correction_limit = kMembers;
    options.message_precision = SerialEnsembleMessagePrecision::Int8;
    if (fraction >= 0) options.message_frac_bits = fraction;
    options.sticky_posterior = false;
    Ensemble store(pcm, BpChannelInput<float>::from_probabilities(probs), members, options);
    expect(!store.sticky_posterior(), "the store reads its option back");
    const std::string name = axis == Axis::HorizontalChecks ? "horizontal" : "vertical";
    for (const Bytes& syndrome : ldpc_test::nonzero_syndromes(pcm, 30, 0.03, 3U)) {
        store.decode(syndrome);
        const auto& codes = store.int8_member_posteriors();
        for (std::size_t member = 0; member < members.size(); ++member) {
            const auto lane = [&](bool sticky) {
                return reference(pcm, probs, members[member], syndrome, options, store.int8_frac_bits(), sticky);
            };
            const auto begin = codes.begin() + static_cast<std::ptrdiff_t>(member * probs.size());
            const Lane got{{begin, begin + pcm.bit_count}, store.int8_member_iterations().at(member)};
            expect(got == lane(false), name + " member " + std::to_string(member) + (transform ? ", transform" : "") +
                                           (layered ? ", layered" : "") + ", fraction " + std::to_string(fraction));
            if (got != lane(true)) tally(name + ": the freeze binds");
        }
    }
}

}  // namespace

int main() {
    const PCM pcm = ldpc_test::weight_three_pcm(48, 160, 5U);
    for (const bool transform : {false, true}) {
        for (const Axis axis : {Axis::HorizontalChecks, Axis::VerticalBits}) {
            check(pcm, axis, false, transform, -1);
            check(pcm, axis, false, transform, axis == Axis::HorizontalChecks ? 3 : 4);
        }
        check(pcm, Axis::VerticalBits, true, transform, -1);
    }
    tally.expect_met({"horizontal: the freeze binds", "vertical: the freeze binds"});
    return ldpc_test::finish();
}
