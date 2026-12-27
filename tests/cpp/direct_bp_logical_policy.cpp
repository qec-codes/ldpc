// direct_bp_logical_policy.cpp
//
// Focused policy gate for native direct-BP logical retirement. A zero-row
// logical PCM must clear every direct/composed stage, and the logical batch
// block policy floors a one-worker claim at 512 shots and cuts a multi-worker
// call into whole waves of claims no larger than the lane-drain floor, one
// per worker per wave and below 128 shots only in a single wave whose share
// per worker is at least half a tile. A one-worker int8 call on a wide
// register decodes as one whole claim.

#include "support/check.hpp"

#include "ldpc/decoders/bp/cpu/bp_decoder.hpp"
#include "ldpc/decoders/bp/cpu/simd/bp_simd_decoder.hpp"
#include "ldpc/decoders/pipelines/bp_simd_lsd_decoder.hpp"
#include "ldpc/decoders/pipelines/bp_simd_osd_decoder.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <exception>
#include <string>
#include <type_traits>
#include <vector>

namespace ldpc::detail {

// The class already grants this test seam friendship. Keep the production
// policy private while checking its pure boundaries without a Python-only
// diagnostic property.
struct DirectSimdBatchAccess {
    // The shared claim cut at an owner's per-shot crossover (the direct lane
    // passes none): the cut the maintained owners and their readback share.
    template <typename T>
    static std::size_t physical_block_at_crossover(
        const BpSimdDecoder<T>& decoder, std::size_t shots, int threads,
        std::size_t crossover) {
        return bp_detail::native_batch_block_size<T>(
            decoder.executor_.plan(), shots, threads, false, crossover);
    }

    template <typename T>
    static std::size_t runtime_block(const BpSimdDecoder<T>& decoder,
                                     std::size_t shots,
                                     int threads,
                                     bool logical) {
        return decoder.batch_block_size(shots, threads, logical);
    }
};

}  // namespace ldpc::detail

using ldpc_test::expect, ldpc_test::finish;

namespace {


ldpc::PCM repetition_pcm() {
    return ldpc::PCM(2, 3, std::vector<int>{0, 2, 4},
                     std::vector<int>{0, 1, 1, 2});
}

ldpc::PCM one_logical() {
    return ldpc::PCM(1, 3, std::vector<int>{0, 2},
                     std::vector<int>{0, 2});
}

ldpc::PCM empty_logical() {
    return ldpc::PCM(0, 3, std::vector<int>{0}, std::vector<int>{});
}

template <typename Decoder>
void expect_logical_decode_rejects(Decoder& decoder,
                                   const std::string& name) {
    bool rejected = false;
    try {
        (void)decoder.decode_logical(std::vector<std::uint8_t>{0, 0});
    } catch (const std::exception& error) {
        rejected =
            std::string(error.what()).find("logical observables not set") !=
            std::string::npos;
    }
    expect(rejected, name + ": empty logical PCM did not disable decoding");
}

template <typename T>
void expect_empty_logical_clears_lane(const std::string& lane) {
    const ldpc::PCM pcm = repetition_pcm();
    const ldpc::PCM logical = one_logical();
    const ldpc::PCM empty = empty_logical();
    const std::vector<double> probabilities(3, 0.1);

    ldpc::BpSimdDecoder<T> bp(pcm, probabilities, false, 3);
    bp.set_logical_observables(logical);
    expect(bp.has_logical_observables(), lane + "/BP: setup failed");
    bp.set_logical_observables(empty);
    expect(!bp.has_logical_observables() &&
               bp.logical_observable_count() == 0,
           lane + "/BP: zero-row PCM did not clear state");
    expect_logical_decode_rejects(bp, lane + "/BP");

    ldpc::BpSimdLsdDecoder<T> lsd(pcm, probabilities, false, 3);
    lsd.set_logical_observables(logical);
    lsd.set_logical_observables(empty);
    expect(!lsd.has_logical_observables() &&
               !lsd.bp().has_logical_observables() &&
               lsd.logical_observable_count() == 0,
           lane + "/BP+LSD: owner and BP logical state disagree");
    expect_logical_decode_rejects(lsd, lane + "/BP+LSD");

    ldpc::BpSimdOsdDecoder<T> osd(pcm, probabilities, false, 3);
    osd.set_logical_observables(logical);
    osd.set_logical_observables(empty);
    expect(!osd.has_logical_observables() &&
               !osd.bp().has_logical_observables() &&
               osd.logical_observable_count() == 0,
           lane + "/BP+OSD: owner and BP logical state disagree");
    expect_logical_decode_rejects(osd, lane + "/BP+OSD");
}

void expect_block_boundaries() {
    const ldpc::PCM pcm = repetition_pcm();
    const std::vector<double> probabilities(3, 0.1);
    ldpc::BpSimdDecoder<std::int16_t> decoder(pcm, probabilities, false, 3);
    decoder.set_logical_observables(one_logical());

    const auto block = [&](std::size_t shots, int threads) {
        return ldpc::detail::DirectSimdBatchAccess::runtime_block(
            decoder, shots, threads, true);
    };
    const std::size_t single_worker_129 = block(129, 1);
    const std::size_t single_worker_512 = block(512, 1);
    expect(single_worker_129 >= 129,
           "logical 129-shot single-worker call fragmented");
    expect(single_worker_512 == 512,
           "logical 512-shot single-worker call fragmented");

    // The physical floor of 512 shots per block never leaves a worker idle:
    // below 512 shots per worker the call splits one block per worker.
    const auto physical = [&](std::size_t shots, int threads) {
        return ldpc::detail::DirectSimdBatchAccess::runtime_block(
            decoder, shots, threads, false);
    };
    expect(physical(512, 1) == 512, "physical one-worker block moved");
    expect(physical(512, 4) == 128, "physical 512-shot call left workers idle");
    expect(physical(1024, 6) == 171,
           "physical 1,024-shot call did not reach six workers");
    expect(physical(4096, 4) == 512, "physical large-call block moved");
    // At the within-shot crossover a share below it is the claim (shot by shot);
    // a share at it rounds up to one whole tile.
    const auto cut = [&](std::size_t shots, int threads) {
        return ldpc::detail::DirectSimdBatchAccess::
            physical_block_at_crossover(
                decoder, shots, threads,
                ldpc::runtime::kWithinShotPerShotCrossover);
    };
    const std::size_t bytes = ldpc::bpsimd::active_vector_bytes();
    const std::size_t width = bytes == 0 ? 1 : bytes / sizeof(std::int16_t);
    expect(cut(12, 3) == 4, "a share below the crossover is not the claim");
    expect(cut(36, 6) == std::max<std::size_t>(6, width),
           "a share at the crossover did not round up to a whole tile");

    expect(block(8192, 1) == 2049,
           "no-scratch logical capacity did not exceed 1024 shots");
}

// One worker decodes the int8 lane of at least sixteen register lanes as one
// whole claim (up to the scratch ceiling) on the horizontal and flooding
// recurrences; the vertical recurrence, the other lanes and several workers
// keep the balance blocks, a multi-worker logical claim no smaller than 128
// shots and cut into whole waves of claims no larger than the lane-drain
// floor.
template <typename T>
void expect_one_worker_block(const std::string& lane,
                             ldpc::BpSchedule schedule) {
    const ldpc::PCM pcm = repetition_pcm();
    const std::vector<double> probabilities(3, 0.1);
    ldpc::BpSimdDecoder<T> decoder(
        pcm, probabilities, false, 3,
        ldpc::BpSimdDecoder<T>::kFracBitsFromSchedule, 0.0, 1, 0, 1.0,
        schedule);
    decoder.set_logical_observables(one_logical());
    const auto block = [&](std::size_t shots, int threads, bool logical) {
        return ldpc::detail::DirectSimdBatchAccess::runtime_block(
            decoder, shots, threads, logical);
    };
    const bool whole =
        std::is_same_v<T, std::int8_t> &&
        schedule != ldpc::BpSchedule::SerialVerticalBitwise &&
        ldpc::bpsimd::active_vector_bytes() / sizeof(T) >= 16;
    for (const bool logical : {false, true}) {
        const std::string mode = lane + (logical ? "/logical" : "/physical");
        expect(block(4096, 1, logical) == (whole ? 4096 : 1025),
               mode + ": one-worker 4096-shot block");
        expect(block(2048, 1, logical) == (whole ? 2048 : 513),
               mode + ": one-worker 2048-shot block");
        expect(block(9000, 1, logical) == (whole ? 4096 : 2251),
               mode + ": one-worker block exceeded the scratch ceiling");
        // One block either way: a physical block never exceeds one
        // worker's share, a logical one keeps its 512-shot floor.
        expect(block(300, 1, logical) == (whole || !logical ? 300 : 512),
               mode + ": one-worker small block");
    }
    expect(block(4096, 3, false) == 512,
           lane + "/physical: three-worker block changed");
    const std::size_t bytes = ldpc::bpsimd::active_vector_bytes();
    const std::size_t tile = bytes == 0 ? 1 : bytes / sizeof(T);
    // Below the balance block a one-wave claim is one worker's share rounded
    // up to whole tiles, or the 128-shot floor while that share is under half
    // a tile: a 129-shot call on four workers has a share of 33.
    expect(block(129, 4, true) ==
               (66 < tile ? 128 : (33 + tile - 1) / tile * tile),
           lane + "/logical: four-worker 129-shot block");
    expect(block(512, 4, true) == 128,
           lane + "/logical: four-worker 512-shot block is not 128");
    // A share below the per-shot crossover is that share, one shot at a time on
    // the worker's own workspace; the serial-vertical body keeps one claim.
    const bool shares = schedule != ldpc::BpSchedule::SerialVerticalBitwise &&
                        decoder.per_shot_crossover() > 2;
    expect(block(64, 32, true) ==
               (shares ? 2 : 4 < tile ? 128 : std::max<std::size_t>(2, tile)),
           lane + "/logical: a share under half a tile keeps the 128-shot floor");
    // Four workers cut a call into whole waves of claims no larger than the
    // lane-drain floor F = max(128, 16 x width): 4F shots are one wave of F,
    // 6F shots two waves of 3F/4. A single wave is one claim per worker,
    // rounded up to whole tiles: 3F shots are claims of 3F/4, and a share of
    // eight tiles and a shot takes nine tiles.
    const std::size_t lane_floor = std::max<std::size_t>(128, 16 * tile);
    expect(block(4 * lane_floor, 4, true) == lane_floor,
           lane + "/logical: one wave of lane-drain claims");
    expect(block(6 * lane_floor, 4, true) ==
               std::max<std::size_t>(128, 3 * lane_floor / 4),
           lane + "/logical: two whole waves of lane-drain claims");
    expect(block(3 * lane_floor, 4, true) == 3 * lane_floor / 4,
           lane + "/logical: one wave below the lane-drain floor");
    expect(block(4 * (8 * tile + 1), 4, true) == 9 * tile,
           lane + "/logical: a one-wave claim rounds up to whole tiles");
}

template <typename T>
void expect_one_worker_blocks(const std::string& lane) {
    using ldpc::BpSchedule;
    expect_one_worker_block<T>(lane + "/SH",
                               BpSchedule::SerialHorizontalCheckwise);
    expect_one_worker_block<T>(lane + "/flooding", BpSchedule::Flooding);
    expect_one_worker_block<T>(lane + "/single-scan",
                               BpSchedule::SingleScanFlooding);
    expect_one_worker_block<T>(lane + "/SV",
                               BpSchedule::SerialVerticalBitwise);
}

void expect_outer_alias_rejected_without_mutation() {
    const ldpc::PCM pcm = repetition_pcm();
    const std::vector<double> probabilities(3, 0.1);
    ldpc::BpSimdDecoder<std::int16_t> decoder(pcm, probabilities, false, 3);
    std::vector<std::vector<std::uint8_t>> rows{{0, 0}, {1, 0}};
    const auto before = rows;
    bool rejected = false;
    try {
        decoder.batch_decode(rows, rows, nullptr, 1);
    } catch (const std::exception& error) {
        rejected = std::string(error.what()).find("alias") != std::string::npos;
    }
    expect(rejected, "direct BP accepted aliased nested batch containers");
    expect(rows == before,
           "direct BP resized aliased output before rejecting the call");
}

void expect_zero_width_batch_is_defined() {
    const ldpc::PCM pcm(0, 0, std::vector<int>{0}, std::vector<int>{});
    ldpc::BpSimdDecoder<std::int16_t> decoder(
        pcm, std::vector<double>{}, false, 3);
    const auto& single = decoder.decode(std::vector<std::uint8_t>{});
    expect(single.empty() && decoder.last_converged() &&
               decoder.last_iters() == 0,
           "zero-width direct single-shot did not retire safely");
    const std::vector<std::vector<std::uint8_t>> syndromes(3);
    std::vector<std::vector<std::uint8_t>> outputs;
    std::vector<int> iterations;
    decoder.batch_decode(syndromes, outputs, &iterations, 2);
    expect(outputs.size() == syndromes.size(),
           "zero-width direct batch changed the shot count");
    expect(std::all_of(outputs.begin(), outputs.end(),
                       [](const auto& row) { return row.empty(); }),
           "zero-width direct batch published non-empty corrections");
    expect(iterations.size() == syndromes.size(),
           "zero-width direct batch omitted iteration records");
    expect(std::all_of(iterations.begin(), iterations.end(),
                       [](int value) { return value == 0; }),
           "zero-width direct batch changed zero-syndrome iterations");

    std::vector<int> lsd_iterations(syndromes.size(), -99);
    ldpc::BpSimdLsdDecoder<std::int16_t> lsd(
        pcm, std::vector<double>{}, false, 3);
    const auto& lsd_single = lsd.decode(std::vector<std::uint8_t>{});
    expect(lsd_single.empty() && lsd.last_bp_converged() &&
               lsd.last_converged() && lsd.last_iters() == 0,
           "zero-width BP+LSD single-shot did not retire safely");
    lsd.batch_decode_flat(nullptr, syndromes.size(), nullptr,
                          lsd_iterations.data(), 2);
    expect(std::all_of(lsd_iterations.begin(), lsd_iterations.end(),
                       [](int value) { return value == 0; }),
           "zero-width BP+LSD batch did not retire as satisfied");

    std::vector<int> osd_iterations(syndromes.size(), -99);
    ldpc::BpSimdOsdDecoder<std::int16_t> osd(
        pcm, std::vector<double>{}, false, 3);
    const auto& osd_single = osd.decode(std::vector<std::uint8_t>{});
    expect(osd_single.empty() && osd.last_bp_converged() &&
               osd.last_converged() && osd.last_iters() == 0,
           "zero-width BP+OSD single-shot did not retire safely");
    osd.batch_decode_flat(nullptr, syndromes.size(), nullptr,
                          osd_iterations.data(), 2);
    expect(std::all_of(osd_iterations.begin(), osd_iterations.end(),
                       [](int value) { return value == 0; }),
           "zero-width BP+OSD batch did not retire as satisfied");
}

void expect_zero_edge_and_zero_target_boundaries() {
    {
        const ldpc::PCM pcm(1, 2, std::vector<int>{0, 2},
                            std::vector<int>{0, 1});
        ldpc::BpSimdDecoder<std::int16_t> decoder(
            pcm, std::vector<double>{-1.0, -1.0}, true, 3);
        const std::vector<std::vector<std::uint8_t>> syndromes{{0}, {1}, {0}};
        std::vector<std::vector<std::uint8_t>> outputs;
        std::vector<int> iterations;
        decoder.batch_decode(syndromes, outputs, &iterations, 2);
        expect(outputs.size() == 3 && outputs[0] == std::vector<std::uint8_t>({1, 1}) &&
                   outputs[2] == std::vector<std::uint8_t>({1, 1}),
               "mixed direct batch discarded negative-prior codewords");
        expect(iterations.size() == 3 && iterations[0] == 1 &&
                   iterations[2] == 1,
               "mixed direct batch changed all-zero-target iterations");
    }

    {
        const ldpc::PCM pcm(2, 2, std::vector<int>{0, 0, 0},
                            std::vector<int>{});
        ldpc::BpSimdDecoder<std::int16_t> decoder(
            pcm, std::vector<double>{-1.0, 1.0}, true, 3);
        const std::vector<std::vector<std::uint8_t>> syndromes{{0, 0}, {1, 0}};
        std::vector<std::vector<std::uint8_t>> outputs;
        std::vector<int> iterations;
        decoder.batch_decode(syndromes, outputs, &iterations, 2);
        expect(outputs == std::vector<std::vector<std::uint8_t>>(
                              {{1, 0}, {1, 0}}),
               "degree-zero direct batch changed prior decisions");
        expect(iterations == std::vector<int>({1, -3}),
               "degree-zero direct batch changed satisfaction status");
    }

    {
        const ldpc::PCM pcm(2, 0, std::vector<int>{0, 0, 0},
                            std::vector<int>{});
        const std::vector<std::uint8_t> impossible{1, 0};
        ldpc::BpSimdDecoder<std::int16_t> bp(
            pcm, std::vector<double>{}, true, 3);
        expect(bp.decode(impossible).empty() && !bp.last_converged() &&
                   bp.last_iters() == 3,
               "zero-bit direct shot did not report an unsatisfied target");

        ldpc::BpSimdLsdDecoder<std::int16_t> lsd(
            pcm, std::vector<double>{}, true, 3);
        expect(lsd.decode(impossible).empty() && !lsd.last_bp_converged() &&
                   !lsd.last_converged() && lsd.last_iters() == 3,
               "zero-bit BP+LSD shot did not preserve failure status");

        ldpc::BpSimdOsdDecoder<std::int16_t> osd(
            pcm, std::vector<double>{}, true, 3);
        expect(osd.decode(impossible).empty() && !osd.last_bp_converged() &&
                   !osd.last_converged() && osd.last_iters() == 3,
               "zero-bit BP+OSD shot did not preserve failure status");
    }
}

template <typename T>
void expect_signed_zero_targets(const std::string& lane) {
    using ldpc::BpSchedule;
    const ldpc::PCM logical(1, 3, {0, 1}, {2});
    for (auto schedule : {BpSchedule::Flooding, BpSchedule::SingleScanFlooding,
                          BpSchedule::SerialHorizontalCheckwise,
                          BpSchedule::SerialVerticalBitwise}) {
        for (const bool edgeless : {false, true}) {
            const ldpc::PCM pcm(1, 3, edgeless ? std::vector<int>{0, 0} :
                std::vector<int>{0, 2}, edgeless ? std::vector<int>{} : std::vector<int>{0, 1});
            for (int budget : {0, 4}) {
                for (const char* backend : {"scalar", "auto"}) {
                    ldpc::BpSimdDecoder<T> decoder(pcm, {-4., 1., -2.}, true,
                        budget, -1, 0., 1, 0, 1., schedule);
                    decoder.set_backend_request(backend);
                    decoder.set_logical_observables(logical);
                    const std::vector<std::uint8_t> expected = budget == 0 || edgeless ?
                        std::vector<std::uint8_t>{1, 0, 1} : std::vector<std::uint8_t>{1, 1, 1};
                    expect(decoder.decode({0}) == expected &&
                               decoder.last_converged() == (budget != 0) &&
                               decoder.last_iters() == (budget == 0 ? 0 : 1),
                           lane + "/negative zero-target single-shot contract");
                    constexpr std::size_t shots = 257;
                    std::vector<std::uint8_t> input(shots, 0), physical(3 * shots, 0xA5),
                        projected(shots, 0xA5), packed(3 * shots, 0xA5);
                    std::vector<int> iterations(shots, -99);
                    for (int threads : {1, 4}) {
                        decoder.batch_decode_flat(input.data(), shots, physical.data(),
                                                  iterations.data(), threads);
                        decoder.batch_decode_logical_flat(input.data(), shots, projected.data(),
                                                          nullptr, threads);
                        decoder.batch_decode_flat_packed(input.data(), 1, shots, packed.data(),
                                                         nullptr, threads);
                        expect(physical == packed, lane + "/negative zero-target packed parity");
                        for (std::size_t shot = 0; shot < shots; ++shot) {
                            expect(std::equal(expected.begin(), expected.end(), physical.begin() +
                                       static_cast<std::ptrdiff_t>(3 * shot)) && projected[shot] == 1 &&
                                       iterations[shot] == (budget == 0 ? 0 : 1),
                                   lane + "/negative zero-target batch, tail or reuse contract");
                        }
                    }
                }
            }
        }
    }
    ldpc::BpSimdDecoder<T> detectorless(ldpc::PCM(0, 3, {0}, {}),
                                       {-4., 1., -2.}, true, 3);
    detectorless.set_logical_observables(logical);
    expect(detectorless.decode({}) == std::vector<std::uint8_t>({1, 0, 1}) &&
               detectorless.last_converged() && detectorless.last_iters() == 1,
           lane + "/detectorless-only original prior correction was lost");
    std::vector<std::uint8_t> detectorless_output(17, 0xA5);
    detectorless.batch_decode_logical_flat(nullptr, 17, detectorless_output.data(), nullptr, 4);
    expect(std::all_of(detectorless_output.begin(), detectorless_output.end(),
                       [](auto value) { return value == 1; }),
           lane + "/zero-width syndrome batch lost detectorless logical parity");
    // A negative prior can quantise to zero. The owner must still disable
    // algebraic zero publication using the original accepted channel sign.
    ldpc::BpSimdDecoder<T> weak(ldpc::PCM(1, 3, {0, 2}, {0, 1}),
                                {2., 3., -1e-12}, true, 0);
    expect(weak.decode({0})[2] == 1 && !weak.last_converged(),
           lane + "/weak negative prior lost its pre-quantisation guard");
}

// The channel LLRs are private: only the channel setters write them, which is
// what lets the batch path read the facts they cache.
template <typename D>
concept ExposesChannelLlrs = requires(D& decoder) { decoder.channel_llrs; };
static_assert(!ExposesChannelLlrs<ldpc::BpDecoder<float>> &&
              !ExposesChannelLlrs<ldpc::BpDecoder<double>>);

template <typename T>
void expect_maintained_signed_zero_targets() {
    using ldpc::BpSchedule;
    using ldpc::BpCheckUpdate;
    const ldpc::PCM pcm(1, 3, {0, 2}, {0, 1});
    for (auto schedule : {BpSchedule::Flooding, BpSchedule::SingleScanFlooding,
                          BpSchedule::SerialHorizontalCheckwise,
                          BpSchedule::SerialVerticalBitwise}) {
        for (auto update : {BpCheckUpdate::MinSum, BpCheckUpdate::ProductSum,
                            BpCheckUpdate::ProductSumProbabilityRatios}) {
            if (update == BpCheckUpdate::ProductSumProbabilityRatios &&
                schedule != BpSchedule::Flooding && schedule != BpSchedule::SingleScanFlooding) continue;
            for (int budget : {0, 4}) {
                const std::vector<T> priors{T(-4), T(1), T(-2)};
                ldpc::BpDecoder<T> decoder(pcm, ldpc::BpChannelInput<T>::from_llrs(priors),
                    budget, true, 1, T(0), T(1), T(0), T(0), T(1), T(0),
                    nullptr, nullptr, schedule, update);
                expect(decoder.decode({0}) == (budget == 0 ?
                           std::vector<std::uint8_t>{1, 0, 1} : std::vector<std::uint8_t>{1, 1, 1}) &&
                           decoder.last_converged() == (budget != 0),
                       "maintained negative zero-target schedule/update contract");
                // A channel update must not leave a stale cached eligibility
                // flag (the channel setters refresh it), on the decoder or on
                // its retained batch clones, which take it with the channel:
                // a non-native batch (every update but min-sum) decodes its
                // zero rows on a clone.
                const std::vector<std::uint8_t> zero_rows(4, 0);
                std::vector<std::uint8_t> rows(12);
                const auto clone_bit2 = [&] {
                    ldpc::detail::FlatBatchAccess::decode(decoder,
                        ldpc::detail::make_syndrome_rows(zero_rows.data(), 1, 4, 1),
                        ldpc::detail::make_mutable_rows(rows.data(), 3, 4, 3), nullptr, 1, false);
                    return std::vector<std::uint8_t>{rows[2], rows[5], rows[8], rows[11]};
                };
                decoder.update_llrs(std::vector<T>{T(2), T(3), T(-0.0)});
                expect(decoder.decode({0}) == std::vector<std::uint8_t>({0, 0, 0}) &&
                           decoder.last_converged() && decoder.last_iters() == 0 &&
                           clone_bit2() == std::vector<std::uint8_t>(4, 0),
                       "maintained signed-zero compatibility shortcut changed");
                decoder.update_llrs(std::vector<T>{T(2), T(3), T(-2)});
                expect(decoder.decode({0})[2] == 1 && decoder.last_converged() == (budget != 0) &&
                           clone_bit2() == std::vector<std::uint8_t>(4, 1),
                       "maintained channel update left stale zero shortcut");
            }
        }
    }
    // The BSC-to-LLR conversion clamps p>.5, while ratio schedules keep that
    // evidence in their independent ratio channel.
    const std::vector<T> probabilities{T(.1), T(.1), T(.8)};
    ldpc::BpDecoder<T> ratio(pcm, ldpc::BpChannelInput<T>::from_probabilities(probabilities), 3, true, 1, T(0), T(1), T(0),
                             T(0), T(1), T(0), nullptr, nullptr, BpSchedule::Flooding,
                             BpCheckUpdate::ProductSumProbabilityRatios);
    expect(ratio.decode({0})[2] == 1 && ratio.last_converged() && ratio.last_iters() == 1,
           "ratio-domain negative evidence used the LLR-only zero shortcut");
}

// The flooding kernels write the scalar body's payloads, over disjoint worker
// partitions, full and tail tiles and native projection. Their budget is
// positive: the batch runner answers a call without iterations itself.
int flooding_cases = 0;

template <typename T>
void expect_flooding_payloads(const std::string& lane) {
    using namespace ldpc::bpsimd;
    using Kernel = void (*)(const EngineArgs<T>&);
    const int ptr[] = {0, 2, 4};
    const int ind[] = {0, 1, 1, 2};
    const int column_ptr[] = {0, 1, 3, 4};
    const int column_ind[] = {0, 0, 1, 1};
    const int logical_ptr[] = {0, 2};
    const int logical_ind[] = {0, 2};
    const T priors[] = {T(-2), T(3), T(0)};
    const auto check_kernel = [&](Kernel kernel, int width, const char* backend) {
        for (const int shots : {1, width, width + 1}) {
            std::vector<int> ids(static_cast<std::size_t>(shots));
            std::iota(ids.begin(), ids.end(), 0);
            std::vector<std::uint8_t> syndromes(static_cast<std::size_t>(shots) * 2);
            for (int shot = 0; shot < shots; ++shot) {
                syndromes[static_cast<std::size_t>(shot) * 2] =
                    static_cast<std::uint8_t>(shot % 3 != 0);
                syndromes[static_cast<std::size_t>(shot) * 2 + 1] =
                    static_cast<std::uint8_t>(shot % 3 == 1);
            }
            for (const int budget : {1, 3}) {
                for (const bool logical : {false, true}) {
                    for (const int workers : {1, 4}) {
                        const std::size_t stride = logical ? 1U : 3U;
                        std::vector<std::uint8_t> expected(static_cast<std::size_t>(shots) * stride, 199);
                        auto actual = expected;
                        std::vector<std::uint8_t> converged(static_cast<std::size_t>(shots), 199);
                        auto actual_converged = converged;
                        std::vector<int> iterations(static_cast<std::size_t>(shots), -91);
                        auto actual_iterations = iterations;
                        std::vector<T> posterior(static_cast<std::size_t>(shots) * 3, T(53));
                        auto actual_posterior = posterior;
                        EngineArgs<T> a;
                        a.csr_ptr = ptr; a.csr_ind = ind;
                        a.csc_ptr = column_ptr; a.csc_ind = column_ind;
                        a.check_count = 2; a.bit_count = 3; a.edge_count = 4;
                        a.llr_q = priors; a.syndromes = syndromes.data();
                        a.syndrome_stride = 2; a.shot_ids = ids.data();
                        a.shot_count = shots; a.max_iterations = budget;
                        a.logical_output = logical; a.logical_count = 1;
                        a.logical_csr_ptr = logical_ptr; a.logical_csr_ind = logical_ind;
                        a.out = expected.data(); a.out_stride = stride;
                        a.iters_out = iterations.data(); a.converged_out = converged.data();
                        a.posteriors_out = posterior.data(); a.posterior_stride = 3;
                        single_scan_flooding_scalar(a);
                        a.out = actual.data(); a.iters_out = actual_iterations.data();
                        a.converged_out = actual_converged.data();
                        a.posteriors_out = actual_posterior.data();
#ifdef _OPENMP
#pragma omp parallel for num_threads(workers) schedule(static)
#endif
                        for (int worker = 0; worker < workers; ++worker) {
                            auto part = a;
                            const int begin = shots * worker / workers;
                            const int end = shots * (worker + 1) / workers;
                            part.shot_ids = ids.data() + begin;
                            part.shot_count = end - begin;
                            kernel(part);
                        }
                        const std::string context = lane + "/" + backend +
                            "/B=" + std::to_string(shots) + "/I=" + std::to_string(budget) +
                            "/T=" + std::to_string(workers) + (logical ? "/logical" : "/physical");
                        expect(actual == expected && actual_iterations == iterations &&
                                   actual_converged == converged &&
                                   std::memcmp(actual_posterior.data(), posterior.data(),
                                               posterior.size() * sizeof(T)) == 0,
                               context + " flooding kernel/scalar payload mismatch");
                        ++flooding_cases;
                    }
                }
            }
        }
    };
    check_kernel([](const EngineArgs<T>& a) { single_scan_flooding_scalar(a); }, 1, "scalar");
#if defined(LDPC_BP_SIMD_AVX2)
    if (avx2_runtime_available()) {
        check_kernel(static_cast<Kernel>(single_scan_flooding_avx2),
                     static_cast<int>(32 / sizeof(T)), "avx2");
    }
#endif
#if defined(LDPC_BP_SIMD_AVX512)
    if (avx512_runtime_available()) {
        check_kernel(static_cast<Kernel>(single_scan_flooding_avx512),
                     static_cast<int>(64 / sizeof(T)), "avx512");
    }
#endif
#if defined(LDPC_BP_SIMD_NEON)
    if (neon_runtime_available()) {
        check_kernel(static_cast<Kernel>(single_scan_flooding_neon),
                     static_cast<int>(16 / sizeof(T)), "neon");
    }
#endif
}

}  // namespace

int main() {
    expect_flooding_payloads<std::int16_t>("I16");
    expect_flooding_payloads<std::int8_t>("I8");
    std::printf("flooding parity: cases=%d\n", flooding_cases);
    expect_empty_logical_clears_lane<std::int16_t>("I16");
    expect_empty_logical_clears_lane<std::int8_t>("I8");
    expect_signed_zero_targets<std::int16_t>("I16");
    expect_signed_zero_targets<std::int8_t>("I8");
    expect_maintained_signed_zero_targets<float>();
    expect_maintained_signed_zero_targets<double>();
    expect_block_boundaries();
    expect_one_worker_blocks<std::int16_t>("I16");
    expect_one_worker_blocks<std::int8_t>("I8");
    expect_outer_alias_rejected_without_mutation();
    expect_zero_width_batch_is_defined();
    expect_zero_edge_and_zero_target_boundaries();
    return finish();
}
