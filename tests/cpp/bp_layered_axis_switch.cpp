// bp_layered_axis_switch.cpp: BpDecoder::set_schedule on a layered decoder, an entry that C++ alone has.
//
// A decoder that found its layers by colouring finds those of the new axis, and is then the decoder built on that axis.
// Layers given by the caller hold for one axis, and flooding has no order to layer: both changes are refused and leave
// the decoder as it was.

#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#include "support/pcm_fixtures.hpp"

#include "ldpc/ldpc.hpp"

#include <cstdint>
#include <exception>
#include <string>
#include <tuple>
#include <vector>

using namespace ldpc;
using ldpc_test::expect;
using Decoder = BpDecoder<float>;
using Layers = std::vector<std::vector<int>>;

namespace {

const PCM kPcm = ldpc_test::weight_three_pcm(24, 48, 5U);
const BpSchedule kRows = BpSchedule::SerialHorizontalCheckwise, kBits = BpSchedule::SerialVerticalBitwise;

Decoder layered(BpSchedule schedule, const Layers* layers = nullptr) {
    std::vector<float> priors;
    for (int bit = 0; bit < kPcm.bit_count; ++bit) priors.push_back(0.03F + 0.0017F * static_cast<float>(bit));
    return Decoder(kPcm, Decoder::ChannelInput::from_probabilities(priors), 12, true, 1, 0.0F, 1.0F, 0.0F, 0.0F, 1.0F,
                   0.0F, nullptr, nullptr, schedule, BpCheckUpdate::MinSum, true, layers);
}

auto state(const Decoder& decoder) {
    return std::tuple(decoder.get_schedule(), decoder.layered(), decoder.layer_count(), decoder.check_order(),
                      decoder.bit_order(), decoder.serial_check_row_pair_steps());
}

void expect_equal(Decoder& decoder, Decoder& reference, const std::string& what) {
    expect(state(decoder) == state(reference), what + ": the order and its layers");
    for (const auto& syndrome : ldpc_test::make_syndromes(kPcm, 16, 0.06, 3U)) {
        const std::vector<std::uint8_t> row = decoder.decode(syndrome);
        expect(row == reference.decode(syndrome), what + ": a row");
    }
}

void expect_refusal(Decoder& decoder, BpSchedule schedule, const std::string& text) {
    ldpc_test::expect_refusal([&] { decoder.set_schedule(schedule); }, text);
}

}  // namespace

int main() {
    Layers one_row_each;
    for (int row = 0; row < kPcm.check_count; ++row) one_row_each.push_back({row});
    Decoder given = layered(kRows, &one_row_each), same = layered(kRows, &one_row_each);
    expect_refusal(given, kBits, "do not cover the axis");
    expect_equal(given, same, "refused bits");

    Decoder found = layered(kRows), rows = layered(kRows), bits = layered(kBits);
    expect_refusal(found, BpSchedule::Flooding, "needs a serial schedule");
    expect_refusal(found, BpSchedule::SingleScanFlooding, "needs a serial schedule");
    expect_equal(found, rows, "refused flooding");
    found.set_schedule(kBits);
    expect_equal(found, bits, "bits after rows");
    return ldpc_test::finish();
}
