// bp_execution_plan.cpp: which kernels a BP decoder may use.
//
// The scalar decoder runs every check update that its schedule has. The vector engine runs min-sum alone, and takes the
// work of a scalar decoder only where it can do the same: a finite clamp that is no less than zero, and no test of the
// syndrome between the steps of a serial iteration. Its arguments must repeat the decoder's settings.
//
// A kernel takes two rows of the serial order at once where a plan pairs them: long rows without a common column, and
// enough of them. A batch runs as many shots side by side as its block has cache for.

#include "support/check.hpp"

#include "ldpc/decoders/bp/bp_executor.hpp"
#include "ldpc/decoders/bp/cpu/bp_row_pair_plan.hpp"
#include "ldpc/runtime/cpu_topology.hpp"

#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using ldpc_test::expect, ldpc_test::refusal;
using namespace ldpc;
using namespace ldpc::bp_detail;

namespace {

const PCM kPcm(1, 2, {0, 2}, {0, 1});

BpExecutor<float> scalar(BpSchedule schedule, BpCheckUpdate update = BpCheckUpdate::MinSum) {
    return BpExecutor<float>(BpPlan(kPcm, schedule, update), BpExecutorRole::MaintainedScalar);
}

void check_updates() {
    for (const auto schedule : {BpSchedule::Flooding, BpSchedule::SingleScanFlooding, BpSchedule::SerialVerticalBitwise,
                                BpSchedule::SerialHorizontalCheckwise}) {
        const bool serial =
            schedule == BpSchedule::SerialVerticalBitwise || schedule == BpSchedule::SerialHorizontalCheckwise;
        for (const auto update :
             {BpCheckUpdate::MinSum, BpCheckUpdate::ProductSum, BpCheckUpdate::ProductSumProbabilityRatios}) {
            const bool ratios = update == BpCheckUpdate::ProductSumProbabilityRatios;
            const bool runs = refusal([&] { scalar(schedule, update).validate_maintained_admission(); }).empty();
            const bool vector = refusal([&] { BpExecutor<float>(BpPlan(kPcm, schedule, update)); }).empty();
            expect(runs == !(serial && ratios), "the scalar decoder's schedules and check updates");
            expect(vector == (update == BpCheckUpdate::MinSum), "the vector engine runs min-sum alone");
        }
    }
}

void check_adoption() {
    BpNativeAdoptionPolicy<float> policy;
    policy.max_iterations = 3;
    const auto flooding = scalar(BpSchedule::SingleScanFlooding);
    const auto layered = scalar(BpSchedule::SerialHorizontalCheckwise);
    expect(flooding.admits_native_adoption(policy), "plain min-sum");
    constexpr float kInfinity = std::numeric_limits<float>::infinity();
    for (const auto& [clamp, taken] : {std::pair{1.0F, true}, {-1.0F, false}, {kInfinity, false}}) {
        auto changed = policy;
        changed.min_sum_clamp = clamp;
        expect(flooding.admits_native_adoption(changed) == taken, "the clamp " + std::to_string(clamp));
    }
    for (const bool check_syndrome : {true, false}) {
        for (const bool checkpoints : {true, false}) {
            auto changed = policy;
            changed.check_syndrome = check_syndrome;
            changed.serial_step_checkpoints = checkpoints;
            expect(layered.admits_native_adoption(changed) == !(check_syndrome && checkpoints),
                   "a syndrome test between the steps of an iteration");
        }
    }
    expect(!scalar(BpSchedule::SingleScanFlooding, BpCheckUpdate::ProductSum).admits_native_adoption(policy),
           "product-sum has no vector engine");
    expect(!BpExecutor<float>(BpPlan(kPcm, BpSchedule::SingleScanFlooding)).admits_native_adoption(policy),
           "only a scalar decoder's work is taken over");

    const bpsimd::EngineArgs<float> others{};
    expect(refusal([&] { flooding.run(others); }).find("direct native") != std::string::npos,
           "a scalar decoder enters the engine by its own entry only");
    const std::string text = refusal([&] { flooding.run_native_adopted(others, policy); });
    expect(text.find("do not match policy") != std::string::npos, "arguments that do not repeat the settings");
}

// The pairs among `rows` rows of `degree` columns, each `stride` columns after the last. `shared` rows after row 0 hold
// its first column too.
int pairs(int rows, int degree, int stride, int shared = 0) {
    std::vector<int> ptr{0}, ind, order, stamp, plan, taken;
    for (int row = 0; row < rows; ++row) {
        order.push_back(row);
        for (int slot = 0; slot < degree; ++slot) {
            ind.push_back(slot == 0 && row != 0 && row <= shared ? 0 : row * stride + slot);
        }
        ptr.push_back(static_cast<int>(ind.size()));
    }
    const int count = bp::build_serial_row_pair_plan(ptr.data(), ind.data(), order, rows * stride + degree, stamp, plan);
    for (const int row : plan) {
        if (row >= 0) taken.push_back(row);
    }
    expect(count == 0 ? plan.empty() : taken == order, "the steps of a plan make up the order");
    return count;
}

void check_row_pairs() {
    expect(pairs(8, bp::kMinFusedRowDegree, 40) == 4, "disjoint rows of the least degree");
    expect(pairs(8, bp::kMinFusedRowDegree - 1, 40) == 0, "rows below the least degree");
    expect(pairs(8, 40, 1) == 0, "rows that share columns");
    expect(pairs(20, 40, 40, 1) > 0, "one conflict among twenty rows");
    expect(pairs(20, 40, 40, 13) == 0, "three pairs in sixteen steps");
    expect(pairs(0, 40, 40) == 0, "no row");
}

// How many shots a batch decodes side by side. Each row is a batch of BP with LSD-0 in float32 on a whole circuit and its
// faster choice on eight cores that share 32 MiB of L3 cache: the sixteen lanes of AVX-512 (wide) or the eight of AVX2.
// The rule names it from the block that the engine prices and the round-minimum history of the block's lanes.
void check_batch_lanes() {
    using runtime::SimdKernel;
    using runtime::wide_lanes_fit;
    constexpr std::size_t kMost = std::numeric_limits<std::size_t>::max();
    constexpr struct {
        const char* name;
        int checks, bits, edges;
        std::size_t threads;
        bool wide;
    } kTimed[] = {
        {"superdense d7", 252, 9941, 44676, 8, true},      {"superdense d9", 540, 22713, 105730, 8, true},
        {"superdense d11", 990, 43298, 206054, 8, false},  {"superdense d11", 990, 43298, 206054, 4, true},
        {"superdense d13", 1638, 73550, 355368, 8, false}, {"surface d9", 720, 12705, 40860, 8, true},
        {"surface d15", 3360, 66087, 219684, 8, false},    {"BB72", 432, 16164, 91116, 8, true},
        {"BB90", 900, 35010, 201105, 8, false},            {"BB144", 1728, 67824, 391464, 8, false},
        {"BB144", 1728, 67824, 391464, 6, false},          {"BB144", 1728, 67824, 391464, 4, false},
        {"BB144", 1728, 67824, 391464, 3, true},           {"BB144", 1728, 67824, 391464, 2, true},
        {"BB144", 1728, 67824, 391464, 1, true},
    };
    for (const auto& batch : kTimed) {
        const std::size_t block =
            bpsimd::row_stream_layout<float>(batch.checks, batch.bits, batch.edges, 0, false, 64) +
            64U * static_cast<std::size_t>(batch.bits);
        expect(wide_lanes_fit(block, (std::size_t{32} << 20U) / batch.threads) == batch.wide,
               std::string("the faster lanes of ") + batch.name + " on " + std::to_string(batch.threads) + " threads");
    }
    expect(wide_lanes_fit(kMost, 0), "an unknown cache keeps the lanes");

    BpExecutor<float> executor(BpPlan(kPcm, BpSchedule::SerialHorizontalCheckwise, BpCheckUpdate::MinSum));
    const auto& own = executor.kernel_plan();
    const auto& beyond = executor.batch_plan(kMost, 2);
    const bool halves = own.cross_shot.kernel == SimdKernel::Avx512_512 && runtime::worker_l3_bytes(2) != 0;
    expect(&executor.batch_plan(1, 2) == &own, "a block within the cache has the decoder's plan");
    expect(beyond.cross_shot.kernel == (halves ? SimdKernel::Avx2_256 : own.cross_shot.kernel),
           "a block beyond the cache runs half of AVX-512's lanes");
    expect(beyond.batch_one.kernel == own.batch_one.kernel, "the size of a batch does not move the kernel of one shot");
    executor.set_backend_cap(true, runtime::CpuSimdBackend::Avx512);
    expect(&executor.batch_plan(kMost, 2) == &executor.kernel_plan(), "a named backend keeps its lanes");
}

}  // namespace

int main() {
    check_updates();
    check_adoption();
    check_row_pairs();
    check_batch_lanes();
    return ldpc_test::finish();
}
