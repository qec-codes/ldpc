// Two or more members run the member loop, or its refill, at each budget on both axes: a call publishes what the scalar CPU
// members do, and a repeated one allocates nothing.
#include "cpu_twin.hpp"

#include "ldpc/decoders/core/gpu/allocation_audit.hpp"

using namespace ldpc;
using namespace ldpc_test;

namespace {

// Decodes each number of shots on one cohort of the small code; the first is the most.
template <class T>
void expect_cohort(gpu::PipelineOptions<T> o, const std::vector<size_t>& calls, const std::vector<bool>& logical, const std::string& tag) {
  const SmallCode<T> f;
  const size_t count = o.members.size();
  const bool vertical = o.members[0].axis == kVertical;
  o.bp.min_sum_normalization = T(.5);
  o.gpu.chunk_shots = 129;
  o.gpu.use_cuda_graph = o.gpu.collect_statistics = true;
  // An integer decoder of one member publishes a failed shot's raw row, whose unit row two equal members of the CPU give.
  const bool unit = count == 1 && o.gpu.message_bits;
  if (unit) o.members.push_back(o.members[0]);
  Twin<T> twin(f.h, f.prior, o, &f.logical);
  twin.unit = unit;
  o.members.resize(count);
  gpu::Pipeline<T> device(f.h, f.prior, o, &f.logical);
  if (count > 1)
    expect(SerialScheduleEnsembleGpu<T>(f.h, f.prior, o.members, o.bp, o.correction_limit, o.gpu, o.score_arithmetic).workspace_plan().member_slots > 0, tag + ": slots");
  for (size_t call = 0; call < calls.size(); ++call) for (const bool want_logical : logical) for (size_t replay : {0, 1}) {
    const auto name = text(tag, ", ", calls[call], " shots, logical ", want_logical, ", replay ", replay), way = route(device, calls[call]);
    expect((way == "independent-members" || way == "member-refill") == (count > 1), name + ": route " + way);
    const Row input = cycled(f.targets, calls[call], replay);
    gpu::AllocationAudit audit;
    twin.decode(device, input, want_logical, name);
    if (replay || (vertical && call)) expect_equal(audit.allocations, size_t{0}, name + ": allocations");
    const auto& rounds = device.iterations();
    expect_equal((*device.work_counters())[gpu::PublishedShotRounds], size_t(std::accumulate(rounds.begin(), rounds.end(), 0)), name + ": published rounds");
  }
}

template <class T> void run(int bits, bool quick) {
  const std::vector<size_t> calls = quick ? std::vector<size_t>{129, 1, 1} : std::vector<size_t>{129, 1, 32, 33, 64, 128, 7, 16, 17, 257, 1};
  for (int members : {1, 2, 4, 8, 15, 16, 17, 32}) for (int budget : {5, 6, 32, 33, 65}) for (int k : {1, 2, members})
    for (int threads : {128, 256}) for (auto repair : {gpu::Repair::None, gpu::Repair::Lsd, gpu::Repair::Osd}) {
      if (k > members || (quick && (members != 4 || budget != 33 || k != 2 || threads != 128 || repair == gpu::Repair::Osd))) continue;
      auto o = cohort<T>({}, budget, k, bits, bits == 8 ? 2 : 6);
      for (int m = 0; m < members; ++m) o.members.push_back(member(SmallCode<T>{}.h, false, m));
      o.gpu.cooperative_threads = threads;
      o.gpu.stream_chunks = true;
      o.repair = repair;
      expect_cohort(o, calls, {false, true}, text("bits ", bits, " members ", members, " budget ", budget, " K ", k, " threads ", threads, " repair ", int(repair)));
    }
}

// A vertical cohort reserves the rounds of first convergence before its first call, so that no smaller call allocates.
template <class T> void run_vertical() {
  for (int members : {2, 4, 15}) for (int k : {1, 2, members}) {
    auto o = cohort<T>({}, 5, k);
    for (int m = 0; m < members; ++m) o.members.push_back(member(SmallCode<T>{}.h, true, m));
    expect_cohort(o, {129, 16, 2, 32, 1, 16}, {false}, text("vertical members ", members, " K ", k));
  }
}

constexpr Run runs[] = {
    {"f32", [](bool bounded) { run<float>(0, bounded); }},
    {"i8", [](bool bounded) { run<float>(8, bounded); }},
    {"i16-f64", [](bool bounded) { run<float>(16, bounded), run<double>(0, bounded); }},
    {"vertical-band", [](bool) { run_vertical<float>(), run_vertical<double>(); }},
};

}  // namespace

int main(int argc, char** argv) { return make_run(runs, argc, argv); }
