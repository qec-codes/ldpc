// logical_reconfigure_fault.cpp
//
// Strong exception safety of set_logical_observables on the direct integer BP owner (int16,
// int8), the maintained float BpDecoder, standalone OSD-0 and LSD-0 and the
// maintained BP+OSD-0 / BP+LSD-0 pipelines, the serial ensemble and its
// BP+OSD-0 pipeline, a one-row logical matrix widened
// to 65 rows, the refused owner reused through decode_logical after every
// refusal.
//
// Output mode: a logical-only ensemble BP+OSD-0 pipeline, whose repair solver
// stages no byte row, is switched back to physical output under the same
// iteration. A refused switch leaves the owner logical-only with its answer; the
// completed switch decodes the physical row a fresh physical owner does.
//
// Allocation faults are local to the calling thread.

#include "ldpc/ldpc.hpp"
#include "ldpc/decoders/bp/cpu/simd/bp_simd_decoder.hpp"
#include "support/check.hpp"
#include "support/allocation_fault.hpp"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <new>
#include <string>
#include <vector>

// Only throwing requests are fault points. std::stable_sort can fall back
// to an in-place sort when it cannot obtain a nothrow temporary buffer.
void allocation_probe::admit(std::size_t, bool throwing) {
    if (throwing) allocation_fault::admission();
}

using ldpc_test::expect, ldpc_test::finish;

namespace {


constexpr int kBits = 70;

// A repetition code with a doubled column 0, so merging builds a group layer.
ldpc::PCM code() {
    std::vector<int> ptr{0};
    std::vector<int> ind;
    for (int row = 0; row < kBits - 1; ++row) {
        if (row == 0) ind.push_back(kBits);
        ind.push_back(row);
        ind.push_back(row + 1);
        ptr.push_back(static_cast<int>(ind.size()));
    }
    return ldpc::PCM(kBits - 1, kBits + 1, ptr, ind);
}

// Logical i is column first + i, for `count` columns. Column 0 and its double
// (column kBits) merge into one group unless a logical holds column 0.
ldpc::PCM logicals(int count, int first = 0) {
    std::vector<int> ptr{0};
    std::vector<int> ind;
    for (int observable = 0; observable < count; ++observable) {
        ind.push_back(first + observable);
        ptr.push_back(static_cast<int>(ind.size()));
    }
    return ldpc::PCM(count, kBits + 1, ptr, ind);
}

// The BP iteration: a 65-row logical matrix replaces a one-row one.
template <typename Make>
void owner_iteration(const char* lane, Make make) {
    std::vector<uint8_t> syndrome(kBits - 1, 0U);
    syndrome[3] = syndrome[40] = 1U;
    auto narrow_owner = make();
    auto& narrow = *narrow_owner;
    narrow.set_logical_observables(logicals(1, 5), true);
    const auto narrow_answer = narrow.decode_logical(syndrome);
    auto wide_owner = make();
    auto& wide = *wide_owner;
    wide.set_logical_observables(logicals(65), true);
    const auto wide_answer = wide.decode_logical(syndrome);

    auto subject_owner = make();
    auto& subject = *subject_owner;
    subject.set_logical_observables(logicals(1, 5), true);
    const auto target = logicals(65);
    bool installed = false;
    int refused = 0;
    for (long after = 0; !installed && after < 10000; ++after) {
        try {
            const allocation_fault::Arm fault(after);
            subject.set_logical_observables(target, true);
            installed = !allocation_fault::fired;
        } catch (const std::bad_alloc&) {
            ++refused;
        }
        if (!installed) {
            expect(subject.logical_observable_count() == 1,
                   std::string(lane) + ": a refused reconfiguration changed the logical count (fault " +
                       std::to_string(after) + ")");
            expect(subject.decode_logical(syndrome) == narrow_answer,
                   std::string(lane) + ": a refused reconfiguration changed the logical answer (fault " +
                       std::to_string(after) + ")");
        }
    }
    expect(installed && refused > 0, std::string(lane) + ": the reconfiguration was never refused and completed");
    expect(subject.logical_observable_count() == 65, std::string(lane) + ": the completed call has the wrong count");
    expect(subject.decode_logical(syndrome) == wide_answer,
           std::string(lane) + ": the completed call decodes unlike a fresh decoder");
}

// The mode iteration: physical output restored on a logical-only owner whose BP
// budget of one round leaves the shot to the repair solver.
template <typename Make>
void mode_iteration(const char* lane, Make make) {
    std::vector<uint8_t> syndrome(kBits - 1, 0U);
    syndrome[3] = syndrome[40] = 1U;
    auto logical_owner = make();
    logical_owner->set_logical_observables(logicals(1, 5), true);
    const auto logical_answer = logical_owner->decode_logical(syndrome);
    auto physical_owner = make();
    physical_owner->set_logical_observables(logicals(1, 5), false);
    const auto physical_answer = physical_owner->decode(syndrome);
    expect(physical_owner->osd_invocations() > 0,
           std::string(lane) + ": the fixture's shot never reaches the repair solver");

    auto subject = make();
    subject->set_logical_observables(logicals(1, 5), true);
    bool switched = false;
    int refused = 0;
    for (long after = 0; !switched && after < 10000; ++after) {
        try {
            const allocation_fault::Arm fault(after);
            subject->set_logical_only(false);
            switched = !allocation_fault::fired;
        } catch (const std::bad_alloc&) {
            ++refused;
        }
        if (!switched) {
            expect(subject->get_logical_only(),
                   std::string(lane) + ": a refused mode switch left the owner physical (fault " +
                       std::to_string(after) + ")");
            expect(subject->decode_logical(syndrome) == logical_answer,
                   std::string(lane) + ": a refused mode switch changed the logical answer (fault " +
                       std::to_string(after) + ")");
        }
    }
    expect(switched && refused > 0, std::string(lane) + ": the mode switch was never refused and completed");
    expect(!subject->get_logical_only(), std::string(lane) + ": the completed switch is still logical-only");
    expect(subject->decode(syndrome) == physical_answer,
           std::string(lane) + ": the completed switch decodes unlike a fresh physical owner");
}

}  // namespace

int main() {
    const ldpc::PCM pcm = code();
    const std::vector<double> channel(kBits + 1, 0.05);
    owner_iteration("int16", [&]() { return std::make_unique<ldpc::BpSimdDecoder<std::int16_t>>(pcm, channel, false, 8); });
    owner_iteration("int8", [&]() { return std::make_unique<ldpc::BpSimdDecoder<std::int8_t>>(pcm, channel, false, 8); });
    owner_iteration("BpDecoder f64", [&]() { return std::make_unique<ldpc::BpDecoder<double>>(pcm, channel, 8); });
    owner_iteration("OSD-0", [&]() {
        auto owner = std::make_unique<ldpc::OsdDecoder<double>>(pcm);
        owner->set_channel_probs(channel);
        return owner;
    });
    owner_iteration("LSD-0", [&]() {
        auto owner = std::make_unique<ldpc::LsdDecoder<double>>(pcm);
        owner->set_channel_probs(channel);
        return owner;
    });
    ldpc::BpOptions<double> bp_options;
    bp_options.max_iterations = 8;
    owner_iteration("BP+OSD-0", [&]() { return std::make_unique<ldpc::BpOsdDecoder<double>>(pcm, channel, bp_options); });
    owner_iteration("BP+LSD-0", [&]() { return std::make_unique<ldpc::BpLsdDecoder<double>>(pcm, channel, bp_options); });
    // Two horizontal members: the bare ensemble and its BP+OSD-0 pipeline.
    std::vector<int> forward(kBits - 1), backward(kBits - 1);
    for (int row = 0; row < kBits - 1; ++row) {
        forward[static_cast<std::size_t>(row)] = row;
        backward[static_cast<std::size_t>(row)] = kBits - 2 - row;
    }
    const std::vector<ldpc::SerialEnsembleMember> members{
        {ldpc::SerialEnsembleAxis::HorizontalChecks, forward},
        {ldpc::SerialEnsembleAxis::HorizontalChecks, backward},
    };
    ldpc::SerialEnsembleOptions<double> options;
    options.bp.max_iterations = 8;
    options.correction_limit = 1;
    options.simd_mode = ldpc::SerialEnsembleSimdMode::Off;
    owner_iteration("ensemble", [&]() {
        return std::make_unique<ldpc::SerialScheduleEnsemble<double>>(pcm, channel, members, options);
    });
    owner_iteration("ensemble+OSD-0", [&]() {
        return std::make_unique<ldpc::EnsembleOsdDecoder<double>>(pcm, channel, members, options);
    });
    ldpc::SerialEnsembleOptions<double> one_round = options;
    one_round.bp.max_iterations = 1;
    mode_iteration("ensemble+OSD-0 output mode", [&]() {
        return std::make_unique<ldpc::EnsembleOsdDecoder<double>>(pcm, channel, members, one_round);
    });

    return finish();
}
