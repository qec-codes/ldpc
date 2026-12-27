// ensemble_pipeline_regressions.cpp
//
// Single-shot contracts of the ensemble repair pipelines on small fixed
// problems: a syndrome that is the owner's own published row decodes as its
// copy does; a logical-only owner answers an explicit physical call;
// candidates are scored against the original channel; a batch releases its
// per-failure flags; and a backend cap releases the stage-one clones.

#define LDPC_PCM_GRAPH_TESTING 1
#include "ldpc/decoders/pipelines/ensemble_lsd_decoder.hpp"
#include "ldpc/decoders/pipelines/ensemble_osd_decoder.hpp"
#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#undef LDPC_PCM_GRAPH_TESTING

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using ldpc_test::fail, ldpc_test::require, ldpc_test::finish;

namespace ldpc {
// The test-only access seam: the per-failure flags a batch call stages.
struct PcmGraphOwnershipTestAccess {
    template <class T> static std::size_t repair_flag_bytes(const EnsembleOsdDecoder<T>& d) {
        return d.batch_repair_invoked_.capacity();
    }
    template <class T> static int stage_one_clones(const EnsembleOsdDecoder<T>& d) {
        return d.tls_pool_.constructed();
    }
};
}  // namespace ldpc

namespace {

using ldpc::PCM;
using ldpc::SerialEnsembleAxis;
using ldpc::SerialEnsembleMember;
using ldpc_test::syndrome_of;

// H = [[0, 1], [1, 0]]: BP fails both nonzero targets in one clamped round, and
// the two-row repair writes its first correction before its second solve.
void published_row_as_the_syndrome() {
    const PCM pcm(2, 2, {0, 1, 2}, {1, 0});
    ldpc::SerialEnsembleOptions<float> options;
    options.bp.max_iterations = 1;
    options.bp.min_sum_clamp = 0.001f;
    options.failure_aggregate = ldpc::SerialEnsembleFailureAggregate::Both;
    options.simd_mode = ldpc::SerialEnsembleSimdMode::Off;
    const std::vector<SerialEnsembleMember> members{{SerialEnsembleAxis::HorizontalChecks, {0, 1}},
                                                    {SerialEnsembleAxis::HorizontalChecks, {1, 0}},
                                                    {SerialEnsembleAxis::VerticalBits, {0, 1}}};
    ldpc::EnsembleOsdDecoder<float> decoder(pcm, {0.01f, 0.2f}, members, options);
    const std::vector<uint8_t>& published = decoder.decode({1, 0});
    const std::vector<uint8_t> target = published;
    const std::vector<uint8_t> expected = ldpc::EnsembleOsdDecoder<float>(pcm, {0.01f, 0.2f}, members, options)
                                              .decode(target);
    const std::vector<uint8_t> got = decoder.decode(published);
    require(got == expected, "a published row passed back as the syndrome decodes differently from its copy");
    require(syndrome_of(pcm, got) == target, "the correction does not satisfy the published row it was given");
}

// H = [[1, 1]]: an offset of 10 leaves both members' posteriors positive, so
// OSD takes the first tied column. A logical-only owner retires its solver's
// byte row; an explicit physical call still answers.
void physical_call_on_a_logical_only_owner() {
    const PCM pcm(1, 2, {0, 2}, {0, 1});
    ldpc::SerialEnsembleOptions<float> options;
    options.bp.max_iterations = 1;
    options.bp.min_sum_offset = 10.0f;
    options.failure_aggregate = ldpc::SerialEnsembleFailureAggregate::Combined;
    options.simd_mode = ldpc::SerialEnsembleSimdMode::Off;
    const std::vector<SerialEnsembleMember> members{{SerialEnsembleAxis::HorizontalChecks, {0}},
                                                    {SerialEnsembleAxis::HorizontalChecks, {0}}};
    ldpc::EnsembleOsdDecoder<float> decoder(pcm, {0.1f, 0.1f}, members, options);
    const std::vector<uint8_t> before = decoder.decode({1});
    decoder.set_logical_observables(PCM(1, 2, {0, 1}, {0}), true);
    require(decoder.decode({1}) == before && before == std::vector<uint8_t>{1, 0},
            "a physical call on a logical-only owner does not return the correction it returns without observables");
    std::vector<std::vector<uint8_t>> rows;
    decoder.batch_decode({{1}, {1}}, rows, nullptr, nullptr, nullptr, nullptr, 1);
    require(rows == std::vector<std::vector<uint8_t>>{before, before},
            "a physical batch on a logical-only owner does not return the single-shot correction");
    require(decoder.decode_logical({1}) == std::vector<uint8_t>{1}, "the logical call changed");
}

// Two float32 LLRs above the members' prior bound (FLT_MAX / 8): the members
// start from equal saturated priors, yet flipping 2^126 costs less than 2^127.
void scores_against_the_original_channel() {
    const PCM pcm(1, 2, {0, 2}, {0, 1});
    ldpc::SerialEnsembleOptions<float> options;
    options.bp.max_iterations = 1;
    options.score_arithmetic = ldpc::SerialEnsembleScoreArithmetic::Double;
    const std::vector<SerialEnsembleMember> members{{SerialEnsembleAxis::HorizontalChecks, {0}},
                                                    {SerialEnsembleAxis::HorizontalChecks, {0}}};
    const std::vector<float> llrs{std::ldexp(1.0f, 127), std::ldexp(1.0f, 126)};
    const ldpc::SerialScheduleEnsemble<float> ensemble(pcm, ldpc::BpChannelInput<float>::from_llrs(llrs), members,
                                                       options);
    const std::vector<uint8_t> cheaper{0, 1}, dearer{1, 0};
    require(ensemble.prior_cost_less(cheaper, dearer) && !ensemble.prior_cost_less(dearer, cheaper),
            "candidate costs read the saturated working priors, not the channel");
}

// Every shot of a scalar batch fails BP (an offset of 10): its per-failure flags are released with the call.
void per_failure_flags_are_released() {
    const PCM pcm(1, 2, {0, 2}, {0, 1});
    ldpc::SerialEnsembleOptions<float> options;
    options.bp.max_iterations = 1;
    options.bp.min_sum_offset = 10.0f;
    options.failure_aggregate = ldpc::SerialEnsembleFailureAggregate::Combined;
    options.simd_mode = ldpc::SerialEnsembleSimdMode::Off;
    const std::vector<SerialEnsembleMember> members{{SerialEnsembleAxis::HorizontalChecks, {0}},
                                                    {SerialEnsembleAxis::HorizontalChecks, {0}}};
    ldpc::EnsembleOsdDecoder<float> decoder(pcm, {0.1f, 0.1f}, members, options);
    std::vector<std::vector<uint8_t>> rows;
    decoder.batch_decode(std::vector<std::vector<uint8_t>>(4096, std::vector<uint8_t>{1}), rows, nullptr, nullptr,
                         nullptr, nullptr, 1);
    require(decoder.osd_invocations() == 4096, "the fixture must repair every shot");
    require(ldpc::PcmGraphOwnershipTestAccess::repair_flag_bytes(decoder) == 0,
            "the per-failure flags stay resident after the batch returns");
}

// A two-worker batch retains stage-one clones, which carry the ensemble options they were cloned with: a backend
// cap releases them, so the next batch clones the capped ensemble.
void a_backend_cap_releases_the_stage_one_clones() {
    const PCM pcm(2, 4, {0, 2, 4}, {0, 1, 2, 3});
    ldpc::SerialEnsembleOptions<float> options;
    options.bp.max_iterations = 2;
    options.simd_mode = ldpc::SerialEnsembleSimdMode::Off;
    const std::vector<SerialEnsembleMember> members{{SerialEnsembleAxis::HorizontalChecks, {0, 1}},
                                                    {SerialEnsembleAxis::HorizontalChecks, {1, 0}}};
    ldpc::EnsembleOsdDecoder<float> decoder(pcm, std::vector<float>(4, 0.1f), members, options);
    std::vector<std::vector<uint8_t>> rows;
    decoder.batch_decode(std::vector<std::vector<uint8_t>>(64, std::vector<uint8_t>{1, 0}), rows, nullptr, nullptr,
                         nullptr, nullptr, 2);
    require(ldpc::PcmGraphOwnershipTestAccess::stage_one_clones(decoder) > 0,
            "the batch built no stage-one clone");
    decoder.set_backend_request("scalar");
    require(ldpc::PcmGraphOwnershipTestAccess::stage_one_clones(decoder) == 0,
            "a backend cap leaves stage-one clones that carry the previous cap");
}

}  // namespace

int main() {
    for (const auto& [name, test] : {std::pair{"published_row_as_the_syndrome", &published_row_as_the_syndrome},
                                     std::pair{"physical_call_on_a_logical_only_owner",
                                               &physical_call_on_a_logical_only_owner},
                                     std::pair{"scores_against_the_original_channel",
                                               &scores_against_the_original_channel},
                                     std::pair{"per_failure_flags_are_released", &per_failure_flags_are_released},
                                     std::pair{"a_backend_cap_releases_the_stage_one_clones",
                                               &a_backend_cap_releases_the_stage_one_clones}}) {
        try {
            test();
        } catch (const std::exception& error) {
            fail(std::string(name) + ": " + error.what());
        }
    }
    return finish();
}
