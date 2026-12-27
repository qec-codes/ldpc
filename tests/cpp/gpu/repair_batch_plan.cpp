// The host's plans for a repair on the device: the solver slots that the free memory and the budget admit, and the queue of the
// failed shots with its sizes, its order and its refusals.
#include "ldpc/decoders/core/gpu/repair_batch.hpp"
#include "ldpc/decoders/core/gpu/repair_workspace.hpp"
#include "../support/check.hpp"

#include <algorithm>
#include <array>
#include <deque>
#include <limits>
#include <span>
#include <vector>

using namespace ldpc::gpu;
using namespace ldpc_test;

namespace {

constexpr size_t kMost = std::numeric_limits<size_t>::max(), GiB = size_t{1} << 30, MiB = size_t{1} << 20;

// What is live at most, beyond what was live before, while planes are replaced one after another: a larger plane is taken before
// the one that it replaces is given back, and a smaller one keeps the old plane.
size_t replacement_peak(std::span<const size_t> wanted, std::span<const size_t> retained) {
  size_t live = 0, high = 0;
  for (const size_t size : retained) live += size;
  const size_t before = live;
  for (size_t i = 0; i < wanted.size(); ++i)
    if (wanted[i] > retained[i]) high = std::max(high, live += wanted[i]), live -= retained[i];
  return high ? high - before : 0;
}

void growth_of_the_queue() {
  using Planes = std::array<size_t, 10>;
  const Planes wanted{144, 18, 72, 8, 24, 0, 3, 72, 3, 16};
  for (const Planes& retained : {Planes{}, Planes{144, 18, 72}, Planes{80, 9, 32, 8, 12, 4, 1, 32, 1, 8}, Planes{256, 32, 128, 8, 32, 4, 4, 128, 4, 16}})
    expect_equal(RepairGrowthPlan::peak(wanted, retained), replacement_peak(wanted, retained), "the peak of a queue that grows");
  const std::array<size_t, 2> huge{kMost, 1}, none{};
  expect_refusal([&] { (void)RepairGrowthPlan::peak(huge, none); }, "growth peak overflow");
  expect_refusal([&] { (void)RepairGrowthPlan::peak(wanted, none); }, "growth component mismatch");
}

// The most slots whose growth fits what is free beyond the headroom, over every number of them.
void growth_of_the_slots() {
  for (size_t words : {0, 1, 7}) for (size_t ints : {0, 3, 11}) for (size_t held : {0, 1, 5}) for (size_t shots : {1, 3, 7})
    for (size_t queue : {0, 12, 28}) for (size_t old_queue : {0, 12}) for (size_t cursor : {0, 4}) {
      const size_t slot[3]{words * 8, ints * 4, words}, old[5]{held * slot[0], held * slot[1], held * slot[2], cursor, old_queue};
      std::vector<size_t> peaks{0};
      for (size_t slots = 1; slots <= shots; ++slots) {
        const size_t wanted[5]{slots * slot[0], slots * slot[1], slots * slot[2], shots > slots ? sizeof(unsigned) : 0, queue};
        peaks.push_back(replacement_peak(wanted, old));
        expect_equal(RepairGrowthPlan::peak(slot, old, slots, shots, queue), peaks.back(), "the peak of slots that grow");
      }
      for (size_t free = 0; free <= 256; ++free) {
        size_t most = shots;
        while (most && peaks[most] > free) --most;
        const auto make = [&] { return RepairGrowthPlan::make(slot, old, shots, shots, free + 19, 19, queue); };
        if (!most) { expect_refusal([&] { (void)make(); }, "cannot fit one solver slot"); continue; }
        const auto plan = make();
        expect(plan.slots == most && plan.headroom_limited == (most < shots), "the most slots that fit");
      }
    }
  const size_t slot[3]{kMost, 0, 0}, none[5]{};
  expect_refusal([&] { (void)RepairGrowthPlan::peak(slot, none, 2, 2); }, "growth size overflow");
}

// An omitted budget is a quarter of the card and 512 MiB at least. A growth takes what is free but for a reserve, 256 MiB or a
// twentieth of the card, or half of it where that is more: owners that grow one after another never take the last of the card.
void budget_of_a_card() {
  const std::pair<DeviceFacts, size_t> cards[] = {{{30, 8 * GiB}, 2 * GiB}, {{170, 32 * GiB}, 8 * GiB}, {{148, 192 * GiB}, 48 * GiB}, {{8, GiB}, 512 * MiB}};
  for (const auto& [card, budget] : cards) expect_equal(RepairWorkspacePlan::device_budget(card), budget, "the budget of a card");
  const auto allowance = RepairGrowthPlan::device_allowance;
  expect_equal(allowance(30 * GiB, 32 * GiB), 30 * GiB - 32 * GiB / 20, "all but the reserve of a large card");
  expect_equal(allowance(GiB, 4 * GiB), GiB - 256 * MiB, "all but the reserve of a small card");
  expect_equal(allowance(300 * MiB, 4 * GiB), 150 * MiB, "half of what a full card has");
  expect_equal(allowance(3 * GiB, 32 * GiB), 3 * GiB / 2, "half, where the reserve leaves less");
  for (size_t total : {4 * GiB, 32 * GiB}) for (size_t start : {256 * MiB, GiB, 3 * GiB, 30 * GiB}) for (size_t want : {MiB, 600 * MiB, 3 * GiB, 10 * GiB}) {
    size_t free = std::min(start, total);
    for (int owner = 0; owner < 12; ++owner) {
      const size_t allowed = allowance(free, total), reserve = std::max(256 * MiB, total / 20);
      expect(allowed <= free && free - allowed >= std::min(free - free / 2, reserve), "the last of the card stays free");
      free -= std::min(want, allowed);
    }
  }
}

// The queue at its worst: every submitted chunk has gathered before the host reads its count, and the rows of a launch stay live
// until the next launch or the end. The numbers of the shots, beyond 32 bits, show a row that is lost, moved or written too early.
// Without the overlap the ring holds no batch more, which is enough for calls of at most `batch` failures.
void trace(size_t batch, size_t depth, const std::vector<unsigned>& failures, bool overlap = true) {
  const auto plan = RepairBatchPlan::make(batch, 2, depth, 5, 16, 2, 8, false, overlap);
  constexpr std::uint64_t first = std::uint64_t{1} << 32;
  std::vector<std::uint64_t> ring(plan.rows);  // 0: free
  std::deque<unsigned> jobs;
  size_t produced = 0, solved = 0, pending = 0, launched = 0;  // the launched rows end at `solved`
  const auto collect = [&] {
    for (; launched; --launched) ring[(solved - launched) % plan.rows] = 0;
  };
  const auto flush = [&](bool last) {
    while (pending >= batch || (last && pending)) {
      const size_t count = std::min(pending, batch);
      expect(solved % plan.rows + count <= plan.rows, "the rows of a launch lie together");
      for (size_t i = 0; i < count; ++i) expect(ring[(solved + i) % plan.rows] == first + solved + i, "a failed shot in its order");
      collect();
      launched = count, solved += count, pending -= count;
    }
    if (last) collect();
  };
  const auto publish = [&] { pending += jobs.front(), jobs.pop_front(), flush(false); };
  for (const unsigned count : failures) {
    if (jobs.size() == depth) publish();
    for (unsigned i = 0; i < count; ++i, ++produced) {
      expect(!ring[produced % plan.rows], "a row that is live is not written");
      ring[produced % plan.rows] = first + produced;
    }
    jobs.push_back(count);
  }
  while (!jobs.empty()) publish();
  flush(true);
  expect(solved == produced && !pending, "every failed shot is solved");
}

void sizes_of_the_queue() {
  // Two batches and two chunks are ten rows, in whole batches twelve, of 8 + 5 + 16 * 8 bytes; 8 bytes of a tail and three results
  // of 16 + 2 + 1. Without the overlap seven rows, in whole batches nine.
  const auto plan = RepairBatchPlan::make(3, 2, 2, 5, 16, 2, 8), single = RepairBatchPlan::make(3, 2, 2, 5, 16, 2, 8, false, false);
  expect(plan.overlap && plan.rows == 12 && plan.device_bytes == 1757 && plan.pinned_bytes == 75, "the sizes of a queue");
  expect(!single.overlap && single.rows == 9 && single.device_bytes == 1334 && single.pinned_bytes == 75, "the sizes of a queue without overlap");
  for (size_t depth : {1, 2}) {
    const auto plain = RepairBatchPlan::make(3, 2, depth, 5, 16, 2, 8), graph = RepairBatchPlan::make(3, 2, depth, 5, 16, 2, 8, true);
    expect(graph.rows == plain.rows && graph.device_bytes == plain.device_bytes + 8 * depth && graph.pinned_bytes == plain.pinned_bytes + 8 * depth,
           "a graph keeps one number a slot more");
  }
  expect(RepairBatchPlan::make(65535, 65535, 2, 0, 0, 0, 4).rows == 262140 && RepairBatchPlan::make(65535, 65535, 2, 0, 0, 0, 4, false, false).rows == 196605,
         "the rows of the largest queue");
  expect_refusal([] { (void)RepairBatchPlan::make(3, 2, 2, 5, kMost, 2, 8); }, "size overflow");
  for (size_t batch : {0, 65536}) expect_refusal([&] { (void)RepairBatchPlan::make(batch, 2, 2, 5, 16, 2, 4); }, "invalid CUDA repair batch geometry");
  // A planned batch is two chunks and at least 4,096 rows, and none where that passes what a launch takes.
  const std::pair<size_t, size_t> batches[] = {{1, 4096}, {2048, 4096}, {2049, 4098}, {32767, 65534}, {32768, 0}, {65535, 0}};
  for (const auto& [chunk, batch] : batches) {
    expect_equal(RepairBatchPlan::planned_batch(chunk), batch, "the planned batch");
    if (batch) (void)RepairBatchPlan::make(batch, chunk, 2, 5, 16, 2, 8);
  }
}

}  // namespace

int main() {
  growth_of_the_queue();
  growth_of_the_slots();
  budget_of_a_card();
  sizes_of_the_queue();
  for (size_t depth : {1, 2}) for (size_t batch : {1, 3, 5})
    for (const std::vector<unsigned>& failures : std::vector<std::vector<unsigned>>{{}, {0, 0, 0, 0, 0, 1}, {2, 1}, {1, 0, 2}, {1, 0, 2, 0, 1, 1}, {2, 2, 1}, {2, 2, 2, 2, 2, 1}}) {
      trace(batch, depth, failures);
      size_t all = 0;
      for (const unsigned count : failures) all += count;
      if (all <= batch) trace(batch, depth, failures, false);
    }
  return finish();
}
