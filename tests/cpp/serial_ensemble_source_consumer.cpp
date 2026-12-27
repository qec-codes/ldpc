// The library as another CMake project uses it: the umbrella header and ldpc::core, without Python. tests/cpp/source_consumer
// builds this program a second time, against the source tree.
//
// It holds the contracts that C++ callers alone can reach: constant syndromes, requests that stay as they were, outputs that
// must not alias, refusals that leave a decoder and its outputs as they were, and the setters of a BP decoder.

#include "ldpc/ldpc.hpp"
#include "support/allocation_probe.hpp"
#include "support/check.hpp"

#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

std::atomic<std::size_t> allocations{0};

void allocation_probe::admit(std::size_t, bool) { ++allocations; }

namespace {

using namespace ldpc_test;
using Bytes = std::vector<std::uint8_t>;
using Rows = std::vector<Bytes>;
using Schedule = ldpc::BpSchedule;
using Update = ldpc::BpCheckUpdate;

// Both single-shot entries take a constant syndrome. A BP decoder returns its own row to be changed, the others a constant.
template <typename Decoder>
constexpr bool takes_constant_syndromes = [] {
    using Result = std::conditional_t<std::is_same_v<Decoder, ldpc::BpDecoder<float>> || std::is_same_v<Decoder, ldpc::BpDecoder<double>>, Bytes&, const Bytes&>;
    return requires {
        static_cast<Result (Decoder::*)(const Bytes&)>(&Decoder::decode);
        static_cast<Result (Decoder::*)(const Bytes&)>(&Decoder::decode_logical);
    };
}();
template <template <typename> class... Decoders>
constexpr bool all_take_constant_syndromes = ((takes_constant_syndromes<Decoders<float>> && takes_constant_syndromes<Decoders<double>>) && ...);
static_assert(all_take_constant_syndromes<ldpc::BpDecoder, ldpc::OsdDecoder, ldpc::LsdDecoder, ldpc::BpOsdDecoder, ldpc::BpLsdDecoder,
                                          ldpc::SerialScheduleEnsemble, ldpc::EnsembleLsdDecoder>);

const ldpc::PCM kPcm(2, 3, {0, 2, 4}, {0, 1, 1, 2});
const Bytes kSyndrome{1, 1};
const std::vector<float> kPriors(3, 0.1F);

template <typename Decoder>
Decoder ensemble(int members) {
    ldpc::SerialEnsembleOptions<float> options;
    options.bp.max_iterations = 2;
    options.correction_limit = 1;
    return Decoder(kPcm, kPriors, ldpc::SerialScheduleEnsemble<float>::generate_members(kPcm, members, 17), options);
}

// No output may be the input, a row of it, or another output.
void aliases() {
    auto decoder = ensemble<ldpc::SerialScheduleEnsemble<float>>(2);
    auto pipeline = ensemble<ldpc::EnsembleLsdDecoder<float>>(2);
    expect(decoder.decode(kSyndrome).size() == 3 && kSyndrome == Bytes{1, 1}, "one shot");
    const Rows input{kSyndrome};
    Rows output;
    decoder.batch_decode(input, output, nullptr, nullptr, nullptr, 1);
    expect(output.size() == 1 && output.front().size() == 3, "a batch");
    const auto refused = [](auto& held, const char* text, auto&& call) {
        const auto before = held;
        expect_refusal(call, text);
        expect(held == before, "a refused call wrote into its output");
    };
    Rows rows = input;
    refused(rows, "input and output must not alias", [&] { decoder.batch_decode(rows, rows, nullptr, nullptr, nullptr, 1); });
    refused(rows, "must not alias", [&] { decoder.batch_decode(rows, output, nullptr, &rows.front(), nullptr, 1); });
    output = {{0, 0, 0}};
    refused(output, "must not alias", [&] { decoder.batch_decode(input, output, nullptr, &output.front(), nullptr, 1); });
    std::vector<int> numbers{7};
    refused(numbers, "must not alias", [&] { decoder.batch_decode(input, output, &numbers, nullptr, &numbers, 1); });
    Bytes flags{9};
    refused(flags, "must not alias", [&] { pipeline.batch_decode(input, output, nullptr, &flags, nullptr, &flags, 1); });
}

// A request stays as it was, for LLRs and probabilities. It returns the observables, beside the correction where that is
// asked for too. The channel is checked before the syndrome.
void requests() {
    const ldpc::PCM ends(1, 3, {0, 2}, {0, 2}), middle(1, 3, {0, 1}, {1});
    Bytes flips{1};
    ldpc::compute_logical_observables_into(ends, Bytes{1, 0, 1}, flips);
    expect(flips == Bytes{0}, "the observables of a correction");
    using Channel = ldpc::ChannelModel<float>;
    const std::vector<float> llrs{2.0F, -2.0F, 2.0F};
    const auto check = [&](auto decoder) {
        for (const bool alone : {true, false}) {
            decoder.set_logical_observables(alone ? ends : middle);
            for (const bool probabilities : {false, true}) {
                ldpc::DecodeRequest<float> request;
                request.syndrome = kSyndrome;
                request.logical_only = alone;
                request.channel = probabilities ? Channel(ldpc::BinarySymmetricChannel<float>{kPriors}) : Channel(ldpc::LlrChannel<float>{llrs});
                const auto got = decoder.decode(request);
                expect(got.converged && got.has_logicals && got.output == (alone ? Bytes{} : Bytes{0, 1, 0}) && got.logicals == Bytes{!alone}, "a request's answer");
                expect(request.syndrome == kSyndrome && (probabilities ? std::get<ldpc::BinarySymmetricChannel<float>>(*request.channel).probabilities == kPriors
                                                                       : std::get<ldpc::LlrChannel<float>>(*request.channel).llrs == llrs), "a request changed");
            }
        }
    };
    check(ldpc::OsdDecoder<float>(kPcm));
    check(ldpc::LsdDecoder<float>(kPcm));
    ldpc::OsdDecoder<float> osd(kPcm);
    for (const float middle_llr : {std::numeric_limits<float>::quiet_NaN(), 1.0F}) {
        ldpc::DecodeRequest<float> bad;
        bad.syndrome = {2, 0};
        bad.channel = Channel(ldpc::LlrChannel<float>{{1.0F, middle_llr, 1.0F}});
        expect(refusal([&] { osd.decode(bad); }) == (middle_llr == 1.0F ? "syndrome entries must be binary" : "channel LLR values must be finite"),
               "a request with a bad channel, a bad syndrome or both");
    }
}

// A byte above 1 leaves the last shot's record and the batch's output, with one member as well. A repair that raises is
// counted, and the one after it did not run.
void refused_calls() {
    auto decoder = ensemble<ldpc::SerialScheduleEnsemble<float>>(1);
    auto pipeline = ensemble<ldpc::EnsembleLsdDecoder<float>>(1);
    decoder.decode(kSyndrome);
    const auto record = [&] { return std::tuple{decoder.last_converged(), decoder.last_iters(), decoder.last_selected_member()}; };
    const auto before = record();
    const Rows bad{{1, 1}, {2, 0}}, untouched{{7, 7, 7}};
    Rows output = untouched;
    expect_refusal([&] { decoder.decode(bad.back()); }, "binary");
    expect_refusal([&] { decoder.batch_decode(bad, output, nullptr, nullptr, nullptr, 1); }, "binary");
    expect_refusal([&] { pipeline.batch_decode(bad, output, nullptr, nullptr, nullptr, nullptr, 1); }, "binary");
    expect(record() == before && output == untouched, "a refused syndrome changed a record or an output");

    ldpc::SerialEnsembleOptions<float> options;
    options.bp.max_iterations = options.correction_limit = 1;
    ldpc::EnsembleLsdDecoder<float> no_column(ldpc::PCM(1, 0, {0, 0}, {}), {}, {{ldpc::SerialEnsembleAxis::HorizontalChecks, {0}}, {ldpc::SerialEnsembleAxis::HorizontalChecks, {0}}}, options);
    expect(!refusal([&] { no_column.batch_decode({{1}, {1}}, output, nullptr, nullptr, nullptr, nullptr, 1); }).empty() && no_column.lsd_invocations() == 1,
           "the repairs of a batch without a solution");
}

ldpc::BpDecoder<float> bp(Schedule schedule, Update update, int iterations = 4) {
    return ldpc::BpDecoder<float>(kPcm, {0.1F, 0.2F, 0.3F}, iterations, true, 0.0F, 1.0F, 0.0F, 0.0F, 1.0F, 0.0F, nullptr, nullptr, schedule,
                                  update);
}

// The setters check before they change anything. A rule outside the enumeration, which Python cannot name, is refused on
// every schedule, and the ratio rule on the serial ones.
void setters() {
    const auto unknown = static_cast<Update>(-1);
    const auto stays = [](auto& decoder, const char* text, auto&& call) {
        const auto state = [&] { return std::tuple{decoder.get_schedule(), decoder.get_check_update(), Bytes(decoder.decode(kSyndrome))}; };
        const auto before = state();
        expect_refusal(call, text);
        expect(state() == before, "a refused setter changed the decoder");
    };
    for (const auto schedule : {Schedule::Flooding, Schedule::SingleScanFlooding, Schedule::SerialVerticalBitwise, Schedule::SerialHorizontalCheckwise}) {
        expect_refusal([&] { bp(schedule, unknown); }, "unsupported BP check update");
        auto decoder = bp(schedule, Update::MinSum);
        stays(decoder, "unsupported BP check update", [&] { decoder.set_check_update(unknown); });
        if (schedule == Schedule::Flooding || schedule == Schedule::SingleScanFlooding) continue;
        for (const auto start : {Schedule::Flooding, Schedule::SingleScanFlooding}) {
            auto ratios = bp(start, Update::ProductSumProbabilityRatios);
            stays(ratios, "", [&] { ratios.set_schedule(schedule); });
            ratios.set_check_update(Update::MinSum);
            ratios.set_schedule(schedule);
            expect(ratios.get_schedule() == schedule && ratios.decode(kSyndrome).size() == 3, "a change of the schedule after a refused one");
        }
    }
    // Priors may come from the decoder's own arrays.
    const auto reference = bp(Schedule::Flooding, Update::MinSum);
    const std::vector<float> priors{0.1F, 0.2F, 0.3F};
    auto from_llrs = bp(Schedule::Flooding, Update::MinSum), from_ratios = bp(Schedule::Flooding, Update::MinSum);
    from_llrs.update_llrs(priors);
    from_llrs.update_channels(from_llrs.get_channel_llrs());
    from_ratios.channel_ratios = priors;
    from_ratios.update_channels(from_ratios.channel_ratios);
    for (const auto* decoder : {&from_llrs, &from_ratios})
        expect(decoder->get_channel_llrs() == reference.get_channel_llrs() && decoder->channel_ratios == reference.channel_ratios, "priors from the decoder's own array");
}

// Without iterations a decoder answers with the signs of its priors, from the call after the change on, and so do the
// workers of its batches. A negative count is refused and the former one stays.
void budgets() {
    auto decoder = bp(Schedule::SerialHorizontalCheckwise, Update::ProductSum, 1);
    const auto batch = [&] {
        Rows rows;
        std::vector<int> iterations;
        decoder.batch_decode({kSyndrome}, rows, &iterations, 1);
        return std::pair{rows.front(), iterations.front()};
    };
    for (const auto& [llrs, signs] : std::vector<std::pair<std::vector<float>, Bytes>>{{{2, -3, 4}, {0, 1, 0}}, {{-2, 3, -4}, {1, 0, 1}}}) {
        decoder.set_max_iterations(1);
        decoder.decode(kSyndrome);
        expect(decoder.last_iters() == 1 && batch().second == 1, "one iteration");
        decoder.update_llrs(llrs);
        decoder.set_max_iterations(0);
        expect(decoder.decode(kSyndrome) == signs && decoder.decoding_llrs == llrs && decoder.last_iters() == 0 && !decoder.last_converged(), "no iteration");
        expect(batch() == std::pair{signs, 0}, "no iteration in a batch");
    }
    expect(!refusal([&] { decoder.set_max_iterations(-1); }).empty() && decoder.get_max_iterations() == 0, "a negative count of iterations");
}

// A shot that ran no iteration, for a zero syndrome or without a budget, did not stop within one, whatever the shot before
// it did. The ensembles count these stops.
void stops() {
    const ldpc::PCM pcm(4, 6, {0, 1, 4, 7, 11}, {5, 0, 2, 4, 0, 4, 5, 0, 3, 4, 5});
    ldpc::BpDecoder<float> decoder(pcm, std::vector<float>(6, 0.08F), 8, true, 0.0F, 1.0F, 0.0F, 0.0F, 1.0F, 0.0F, nullptr, nullptr,
                                   Schedule::SerialHorizontalCheckwise, Update::MinSum);
    decoder.set_serial_layer_checkpoints(true);
    const Bytes early{0, 1, 0, 0}, zero(4, 0);
    const auto stops_within = [&](const Bytes& syndrome) {
        decoder.decode(syndrome);
        return decoder.last_stopped_mid_iteration();
    };
    expect(stops_within(early), "the shot no longer stops within an iteration");
    for (int shot = 0; shot < 3; ++shot) expect(!stops_within(zero) && decoder.last_iters() == 0, "a zero syndrome keeps the last shot's stop");
    expect(stops_within(early), "the shot no longer stops within an iteration");
    decoder.set_max_iterations(0);
    expect(!stops_within(early) && decoder.last_iters() == 0, "a shot without a budget keeps the last shot's stop");
}

// Without observables both logical entries say so before they look at the syndrome, and keep the last shot's record.
void logical_entries_without_observables() {
    ldpc::BpDecoder<float> decoder(ldpc::PCM(3, 4, {0, 2, 4, 6}, {0, 1, 1, 2, 2, 3}), std::vector<float>(4, 0.1F), 5);
    decoder.decode({1, 0, 0});
    const auto record = [&] { return std::pair{decoder.last_iters(), decoder.last_converged()}; };
    const auto before = record();
    expect(before.first >= 1, "the shot ran no iteration");
    Bytes flips;
    for (const Bytes& syndrome : Rows{{1, 0, 0}, {1, 0, 0, 0}}) {
        expect(refusal([&] { decoder.decode_logical_into(syndrome, flips); }) == "logical observables not set", "an entry without observables");
        expect(refusal([&] { decoder.decode_logical(syndrome); }) == "logical observables not set", "an entry without observables");
        expect(record() == before, "a refused call changed the record");
    }
}

// The least reliable column of the first check answers.
template <typename Decoder>
bool updates_llrs(Decoder decoder) {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double infinity = std::numeric_limits<double>::infinity();
    const Bytes odd{1, 0};
    const auto answers = [&](const auto& llrs, std::size_t column) {
        const std::size_t before = allocations;
        decoder.update_llrs(std::span(llrs));
        if (allocations != before) return false;
        Bytes want(4, 0);
        want[column] = 1;
        const Rows shots(5, odd), wanted(5, want);
        Rows rows = wanted;
        if constexpr (requires { decoder.batch_decode(shots, rows, nullptr, nullptr, nullptr, 3); }) {
            decoder.batch_decode(shots, rows, nullptr, nullptr, nullptr, 3);
        } else if constexpr (requires { decoder.batch_decode(shots, rows, nullptr, nullptr, nullptr, nullptr, 3); }) {
            decoder.batch_decode(shots, rows, nullptr, nullptr, nullptr, nullptr, 3);
        }
        if (rows != wanted) return false;
        return decoder.decode(odd) == want;
    };
    return answers(std::vector<float>{3, 2, 1, 5}, 2) && answers(std::vector<double>{1, 2, 3, 5}, 0) &&
           answers(std::vector<double>{4}, 1) &&  // the first value alone: 4, 2, 3
           answers(std::vector<double>{}, 1) && answers(std::vector<float>{2, 1, 3, 5, 0, 0, 0, 0}, 1) &&
           answers(std::vector<double>{2, nan, infinity, 5}, 0) &&
           answers(std::vector<double>{infinity, 1e300, 5, nan}, 2);
}

// `copy_channel` hands over the priors and drops what was made of the former
// ones: the start of a serial shot, the signs its layers are checked from, the
// answer to a shot without detections, and the workers' copies. On a ring all
// columns together flip no check.
bool a_copied_channel_decodes_like_its_source() {
    const ldpc::PCM ring(4, 4, {0, 2, 4, 6, 8}, {0, 1, 1, 2, 2, 3, 0, 3});
    const Rows shots{{0, 0, 0, 0}, {1, 0, 1, 0}, {0, 1, 1, 0}, {1, 1, 0, 0}, {0, 0, 0, 0}};
    for (const auto schedule : {ldpc::BpSchedule::SerialHorizontalCheckwise, ldpc::BpSchedule::SerialVerticalBitwise}) {
        for (const bool every_layer : {false, true}) {
            const auto made = [&] {
                ldpc::BpDecoder<float> decoder(ring, std::vector<float>(4, 0.1F), 4, true, 0, 1, 0, 0, 1, 0, nullptr,
                                               nullptr, schedule);
                decoder.set_serial_layer_checkpoints(every_layer);
                return decoder;
            };
            const auto rows = [&](auto& decoder) {
                Rows out(shots.size(), Bytes(4));
                decoder.batch_decode(shots, out, nullptr, 3);
                for (const auto& shot : shots) out.push_back(decoder.decode(shot));
                return out;
            };
            auto source = made(), target = made();
            const auto first = rows(source);
            if (rows(target) != first || first[0] != Bytes(4, 0)) return false;
            source.update_llrs(std::span<const float>(std::vector<float>{-2, -3, -1, -4}));
            target.copy_channel(source);
            const auto next = rows(source);
            if (rows(target) != next || next[0] != Bytes(4, 1)) return false;
        }
    }
    return true;
}

bool every_decoder_updates_llrs() {
    const ldpc::PCM pcm(2, 4, {0, 3, 4}, {0, 1, 2, 3});
    const std::vector<float> probs(4, 0.1F);
    const std::vector<double> wide(4, 0.1);
    const auto members = ldpc::SerialScheduleEnsemble<float>::generate_members(pcm, 2, 5);
    ldpc::BpOptions<float> bp;
    bp.max_iterations = 2;
    ldpc::SerialEnsembleOptions<float> options;
    options.bp = bp;
    // The rule that reads ratios finds those of the last LLRs, set before it or after.
    const std::vector<float> llrs{1.0F, -2.0F, 3.0F, 4.0F};
    ldpc::BpDecoder<float> before(pcm, probs, 2), after(pcm, probs, 2);
    before.set_check_update(ldpc::BpCheckUpdate::ProductSumProbabilityRatios);
    before.update_llrs(llrs);
    after.update_llrs(llrs);
    after.set_check_update(ldpc::BpCheckUpdate::ProductSumProbabilityRatios);
    return before.channel_ratios == after.channel_ratios && after.channel_ratios[1] < 0.2F &&
           updates_llrs(ldpc::BpDecoder<float>(pcm, probs, 2)) &&
           updates_llrs(ldpc::BpDecoder<double>(pcm, wide, 2)) &&
           updates_llrs(ldpc::BpOsdDecoder<float>(pcm, probs, bp)) &&
           updates_llrs(ldpc::BpLsdDecoder<float>(pcm, probs, bp)) &&
           updates_llrs(ldpc::OsdDecoder<float>(pcm)) && updates_llrs(ldpc::LsdDecoder<double>(pcm)) &&
           updates_llrs(ldpc::SerialScheduleEnsemble<float>(pcm, probs, members, options)) &&
           updates_llrs(ldpc::EnsembleLsdDecoder<float>(pcm, probs, members, options)) &&
           updates_llrs(ldpc::EnsembleOsdDecoder<float>(pcm, probs, members, options));
}

}  // namespace

int main() {
    aliases();
    requests();
    refused_calls();
    setters();
    budgets();
    stops();
    logical_entries_without_observables();
    expect(every_decoder_updates_llrs(), "a decoder does not decode with its last LLRs");
    expect(a_copied_channel_decodes_like_its_source(), "a decoder does not decode with copied priors");
    return finish();
}
