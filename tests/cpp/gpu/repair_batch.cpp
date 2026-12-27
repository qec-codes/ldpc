// A repair that gathers the failed shots of several chunks in a queue publishes what the repair of each chunk does. The bytes,
// flushes, allocations and graphs of the queue, how it is planned and stepped down to the memory that the device has free, and
// the hand-off of a queue's decoder to calls of one chunk.
#include "cpu_twin.hpp"

#include "ldpc/decoders/core/gpu/allocation_audit.hpp"
#include "ldpc/decoders/core/gpu/repair_batch.hpp"
#include "ldpc/decoders/core/gpu/repair_workspace.hpp"
#include "ldpc/decoders/core/gpu/runtime.hpp"
#include "ldpc/decoders/ensemble/serial_schedule_ensemble.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <utility>
#include <vector>

using namespace ldpc;
using namespace ldpc_test;
using gpu::RepairBatchPlan;

namespace {

constexpr size_t kReal = std::numeric_limits<size_t>::max();
// Counts the questions for free memory while it lives, and answers them: with the device's own numbers, with `free` bytes, or
// with what the audited allocations leave of a card of `card` bytes.
class Queries {
 public:
  explicit Queries(size_t free = kReal, size_t card = kReal) : free_(free), card_(card) { current = this; }
  Queries(const Queries&) = delete;
  ~Queries() { current = nullptr; }
  static inline Queries* current = nullptr;
  size_t calls = 0, live[8]{}, allocations[8]{};  // the audited bytes and allocations at each question
  bool answer(size_t* free, size_t* total) {
    const auto* audit = gpu::active_allocation_audit;
    const size_t used = audit ? audit->live_bytes : 0;
    if (calls < 8 && audit) live[calls] = used, allocations[calls] = audit->allocations;
    ++calls;
    if (free_ != kReal) *free = *total = free_;
    else if (card_ != kReal) *free = card_ > used ? card_ - used : 0, *total = card_;
    return free_ != kReal || card_ != kReal;
  }

 private:
  size_t free_, card_;
};

}  // namespace
extern "C" cudaError_t __real_cudaMemGetInfo(size_t*, size_t*);
extern "C" cudaError_t __wrap_cudaMemGetInfo(size_t* free, size_t* total) {
  return Queries::current && Queries::current->answer(free, total) ? cudaSuccess : __real_cudaMemGetInfo(free, total);
}
namespace {

template <class T> size_t record(const gpu::Pipeline<T>& decoder, size_t shots, const char* key, bool logical = false) {
  return std::stoull(route(decoder, shots, key, logical));
}
// The allocations and frees of `work` on the device.
template <class Work> std::pair<size_t, size_t> allocations_of(Work&& work) {
  gpu::AllocationAudit audit;
  work();
  return {audit.allocations, audit.frees};
}
constexpr std::pair<size_t, size_t> kNone{0, 0};
// The bytes of a decoder's queue are those of the plan.
template <class T> void expect_planned(const gpu::Pipeline<T>& queue, const RepairBatchPlan& plan, const std::string& tag) {
  expect_equal(queue.repair_batch_bytes(), plan.device_bytes + plan.pinned_bytes, tag + ": bytes of the queue");
}
// A call on a decoder that has made one as large, which allocates nothing; the reference makes it twice for that.
template <class T> void expect_warm_call(gpu::Pipeline<T>& reference, gpu::Pipeline<T>& queue, const Row& input, size_t shots, bool logical, const std::string& tag) {
  Row output(shots * size_t(logical ? reference.logical_count() : reference.bit_count()));
  reference.batch_decode_flat(input, shots, output, logical, false);
  expect(allocations_of([&] { expect_same_call(reference, {&queue}, input, shots, logical, tag); }) == kNone, tag + ": a warm call allocates");
}

template <class T> struct Code {
  PCM h, logical;
  std::vector<T> prior = std::vector<T>(size_t(h.bit_count), T(1));
};
// Four rows of four bits, which have even parity in every hard decision, so that a syndrome with one of them set fails; and a
// fifth without bits, which no correction satisfies.
template <class T> Code<T> four_rows() {
  std::vector<int> bits(16);
  std::iota(bits.begin(), bits.end(), 0);
  return {PCM(5, 16, {0, 4, 8, 12, 16, 16}, bits), PCM(2, 16, {0, 2, 4}, {0, 4, 1, 8})};
}
// Shot s sets the rows of the binary number s % 15 + 1, so every one fails.
Row all_fail(size_t shots) {
  Row out(shots * 5);
  for (size_t shot = 0; shot < shots; ++shot) for (size_t row = 0; row < 4; ++row) out[shot * 5 + row] = (shot % 15 + 1) >> row & 1;
  return out;
}
// 64 rows of four bits each. Shot s sets one row less than the one before it, so that rows of two shots that are mixed up show.
Code<float> many_rows() {
  return {pcm_where(64, 256, [](int check, int bit) { return bit % 64 == check; }), PCM(2, 256, {0, 2, 4}, {0, 64, 1, 128})};
}
Row falling(size_t shots) {
  Row out(shots * 64);
  for (size_t shot = 0; shot < shots; ++shot) std::fill_n(out.begin() + std::ptrdiff_t(shot * 64), 64 - shot, 1);
  return out;
}
// Shot s sets check s % 2 of two.
Row alternating(size_t shots) {
  Row out(shots * 2);
  for (size_t shot = 0; shot < shots; ++shot) out[shot * 2 + shot % 2] = 1;
  return out;
}

template <class T> gpu::PipelineOptions<T> options(gpu::Repair repair, int rounds, size_t chunk, size_t batch = gpu::kRepairBatchFromPlan) {
  auto o = cohort<T>({}, rounds);
  o.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
  o.repair = repair;
  o.gpu.chunk_shots = chunk;
  o.repair_batch_shots = batch;
  return o;
}
template <class T> void add_members(gpu::PipelineOptions<T>& o, const PCM& h, int count, SerialEnsembleAxis axis) {
  o.members = SerialScheduleEnsemble<T>::generate_members(h, count, 69, {axis});
  if (count == 3) o.member_min_sum_normalizations = {T(1), T(.5), T(.75)};  // so that the rows of a failed shot differ
}
// A cohort of three on the 64 rows, which hands four rows of a failed shot to the repair, three of them distinct.
gpu::PipelineOptions<float> four_row_options(const PCM& h, size_t chunk) {
  auto o = options<float>(gpu::Repair::Lsd, 1, chunk);
  add_members(o, h, 3, kHorizontal);
  o.gpu.stream_chunks = true;
  o.collect_posteriors = false;
  return o;
}
// The same decoder with a repair of each chunk.
template <class T> gpu::Pipeline<T> by_chunk(const Code<T>& code, gpu::PipelineOptions<T> o) {
  o.repair_batch_shots = 0;
  return gpu::Pipeline<T>(code.h, code.prior, o, &code.logical);
}

// A queue of three shots over chunks of two: calls without a failure, with all, one at the end and three apart; one that raises,
// after it has published its shots; logical and packed rows; one shot before the queue exists and after. `graph`: the captured
// calls, which are replayed and never shared between a call of one chunk and a queue. `mixed`: a vertical cohort of three.
template <class T> void run_queue(gpu::Repair repair, bool stream, bool mixed, bool graph) {
  const auto code = four_rows<T>();
  auto o = options<T>(repair, 1, 2, 3);
  if (mixed) {
    o.bp.schedule = BpSchedule::SerialVerticalBitwise;
    add_members(o, code.h, 3, kVertical);
    o.failure_aggregate = SerialEnsembleFailureAggregate::FirstTwo;  // one row of a failed shot
  }
  o.gpu.stream_chunks = stream;
  o.collect_posteriors = !stream || mixed;
  if (repair == gpu::Repair::Lsd) o.gpu.lsd_local_columns = o.gpu.lsd_local_rows = 1;  // its overflow takes a shot with every row set
  auto reference = by_chunk(code, o);
  o.gpu.use_cuda_graph = graph;
  gpu::Pipeline<T> queue(code.h, code.prior, o, &code.logical);
  const auto tag = text("queue, repair ", int(repair), ", stream ", stream, ", mixed ", mixed, ", graph ", graph);
  const Row one{1, 0, 0, 0, 0};
  {
    gpu::Pipeline<T> fresh(code.h, code.prior, o, &code.logical);
    auto& first = graph ? queue : fresh;
    expect_same_call(reference, {&first}, one, 1, false, tag + ", one shot");
    expect_equal(first.repair_batch_bytes(), size_t{0}, tag + ": one shot has no queue");
  }
  if (graph) expect(queue.graph_captures() == 1 && queue.cached_graph_count() == 1, tag + ": the graph of one shot");
  expect(reference.inference_record().fields == queue.inference_record().fields, tag + ": the queue is no part of the inference");
  constexpr size_t shots = 11;
  queue.warm(shots);
  // The queue drops the graph of one shot, and the last chunk of a call, of one shot, is captured.
  if (graph) expect(queue.graph_captures() == 2 && queue.cached_graph_count() == 1, tag + ": the graph of a last chunk");
  expect_planned(queue, RepairBatchPlan::make(3, 2, stream ? 2 : 1, 5, 16, 2, sizeof(T), graph), tag);

  const auto expect_flushes = [&](size_t failures, size_t flushes, const std::string& what) {
    expect_equal(queue.repair_invocations(), failures, what + ": failures");
    expect_equal(queue.repair_batch_flushes(), flushes, what + ": flushes");
  };
  Rows none(shots, Row(5)), last = none, all = none, apart = none;
  last[10][2] = 1;
  for (Row& target : all) target = {1, 1, 1, 1, 0};
  apart[1][1] = apart[4][0] = apart[4][4] = apart[9][1] = 1;
  const size_t captures = queue.graph_captures();
  for (const auto& [targets, failures] : {std::pair{none, size_t{0}}, std::pair{all, shots}, std::pair{last, size_t{1}}, std::pair{apart, size_t{3}}}) {
    const auto what = text(tag, ", ", failures, " failures");
    const size_t launches = queue.graph_launches();
    expect_warm_call(reference, queue, joined(targets), shots, false, what);
    expect_flushes(failures, (failures + 2) / 3, what);
    expect(queue.repair_batch_peak_acknowledged_pending() <= 4, what + ": more shots wait than a queue less one and a chunk");
    expect_equal(reference.repair_batch_bytes(), size_t{0}, what + ": the repair of a chunk has no queue");
    if (graph) expect(queue.graph_captures() == captures && queue.graph_launches() > launches, what + ": replays");
  }
  {
    Row want(shots * 16), output(shots * 16);
    reference.batch_decode_flat(joined(apart), shots, want, false, false);
    expect(!refusal([&] { queue.batch_decode_flat(joined(apart), shots, output, false, true); }).empty(), tag + ": a shot without a correction raises");
    expect(output == want && queue.satisfied() == reference.satisfied() && !queue.satisfied()[4], tag + ": what a call that raises publishes");
    expect_flushes(3, 1, tag + ", raised");
  }
  apart[4][4] = 0;
  const Row logical = expect_same_call(reference, {&queue}, joined(apart), shots, true, tag + ", logical");
  const size_t logical_captures = queue.graph_captures();
  // Packed rows three bytes apart: a repaired row goes to the place of its shot, not to its place in the queue.
  Row packed(shots * 3, 0xA5), found(shots), want(shots);
  for (size_t shot = 0; shot < shots; ++shot) {
    packed[shot * 3] = 0;
    for (size_t bit = 0; bit < 5; ++bit) packed[shot * 3] |= std::uint8_t(apart[shot][bit] << bit);
    for (size_t bit = 0; bit < 2; ++bit) want[shot] |= std::uint8_t(logical[shot * 2 + bit] << bit);
  }
  queue.batch_decode_packed(std::span<const std::uint8_t>(packed).first((shots - 1) * 3 + 1), 3, shots, found, true);
  expect(found == want && queue.satisfied() == reference.satisfied(), tag + ": packed rows");
  if (graph) expect_equal(queue.graph_captures(), logical_captures, tag + ": packed rows replay the logical call");
  expect_same_call(reference, {&queue}, one, 1, false, tag + ", one shot after the queue");
  expect_flushes(1, 0, tag + ", one shot after the queue");
  if (graph) {
    // One chunk is repaired at once, though a chunk of the queue has the same shape.
    expect_same_call(reference, {&queue}, {1, 0, 0, 0, 0, 0, 1, 0, 0, 0}, 2, false, tag + ", one chunk");
    expect_flushes(2, 0, tag + ", one chunk");
    for (size_t count : {8, 7, 7}) {
      Rows targets(count, Row(5));
      for (size_t shot = 0; shot < count; ++shot) targets[shot][(shot + count) % 4] = 1;
      expect_same_call(reference, {&queue}, joined(targets), count, false, text(tag, ", ", count, " shots"));
      expect_flushes(count, (count + 2) / 3, text(tag, ", ", count, " shots"));
    }
    const size_t stable = queue.graph_captures(), launches = queue.graph_launches();
    expect_warm_call(reference, queue, Row(7 * 5), 7, false, tag + ", replay without a failure");
    expect_flushes(0, 0, tag + ", replay without a failure");
    expect(queue.graph_captures() == stable && queue.graph_launches() > launches, tag + ": replay without a failure");
  }
  expect_same_call(reference, {&queue}, {}, 0, false, tag + ", empty");
  expect_flushes(0, 0, tag + ", empty");
}

// An omitted size is planned: 4,096 shots, or two chunks, for a repair after BP, sized for the call, and none elsewhere.
template <class T> void run_planned(gpu::Repair repair) {
  const auto code = four_rows<T>();
  const auto o = options<T>(repair, 1, 2);
  constexpr size_t shots = 11;
  gpu::Pipeline<T> planned(code.h, code.prior, o, &code.logical);
  auto reference = by_chunk(code, o);
  const auto expect_record = [](const auto& decoder, const char* key, size_t value, size_t calls = 11) { expect_equal(record(decoder, calls, key), value, text("a planned queue: ", key, " of ", calls)); };
  expect_record(planned, "repair_batch_shots", 4096);
  expect_record(planned, "repair_batch_planned", 1);
  expect_record(planned, "repair_owner_chunk_shots", 4096);
  expect_record(planned, "host_repair_accumulation", 1);
  expect_record(planned, "host_repair_accumulation", 0, 2);
  expect_record(reference, "repair_batch_shots", 0);
  expect_record(reference, "repair_batch_planned", 0);
  Rows targets(shots, Row(5));
  for (size_t shot = 0; shot < shots; ++shot) targets[shot][shot % 4] = shot % 3 != 0;
  auto twelve = o;
  twelve.repair_batch_shots = 12;
  gpu::Pipeline<T> sized(code.h, code.prior, twelve, &code.logical);
  expect_same_call(reference, {&planned, &sized}, joined(targets), shots, false, "a planned queue");
  expect(planned.repair_invocations() > 0 && planned.repair_batch_flushes() == 1 && planned.repair_batch_bytes() > 0, "a planned queue gathers the call");
  // 11 shots in chunks of two take the queue of 12.
  expect_equal(planned.repair_batch_bytes(), sized.repair_batch_bytes(), "a planned queue: bytes for its call");
  expect_record(planned, "host_repair_queue_capacity_rows", record(sized, shots, "host_repair_queue_capacity_rows"));
  auto bare = o, alone = o;
  bare.repair = gpu::Repair::None;
  alone.standalone = true;
  expect_record(gpu::Pipeline<T>(code.h, code.prior, bare), "repair_batch_shots", 0);
  const gpu::Pipeline<T> standalone(code.h, code.prior, alone);
  expect_record(standalone, "repair_batch_shots", 0);
  expect_record(standalone, "repair_batch_planned", 1);
}

// A flush runs beside the next chunks and is collected when the next one launches or the call ends. Every shot fails.
template <class T> void run_overlap(gpu::Repair repair, size_t shots, size_t chunk, const std::vector<size_t>& batches, bool graphs = true) {
  const auto code = four_rows<T>();
  auto o = options<T>(repair, 1, chunk);
  o.collect_posteriors = true;
  auto reference = by_chunk(code, o);
  const Row input = all_fail(shots);
  for (size_t batch : batches) for (bool stream : {false, true}) for (bool graph : graphs ? std::vector<bool>{false, true} : std::vector<bool>{false}) {
    o.repair_batch_shots = batch;
    o.gpu.stream_chunks = stream;
    o.gpu.use_cuda_graph = graph;
    gpu::Pipeline<T> queue(code.h, code.prior, o, &code.logical);
    queue.warm(shots);
    const auto tag = text("overlap of ", shots, " shots, batch ", batch, ", stream ", stream, ", graph ", graph);
    for (int turn = 0; turn < 2; ++turn) {
      expect_warm_call(reference, queue, input, shots, false, tag);
      expect_equal(queue.repair_invocations(), shots, tag + ": failures");
      expect_equal(queue.repair_batch_flushes(), (shots + batch - 1) / batch, tag + ": flushes");
      expect(queue.repair_batch_peak_acknowledged_pending() <= batch + chunk - 1, tag + ": shots that wait");
    }
    expect_same_call(reference, {&queue}, input, shots, true, tag + ", logical");
  }
}

// A call of at most a batch launches its one full flush after its last chunk, so it needs no room for a further batch; a longer
// one does, and keeps it, so that a shorter call after it captures nothing.
template <class T> void run_ring(gpu::Repair repair) {
  const auto code = four_rows<T>();
  auto o = options<T>(repair, 1, 2, 12);
  auto reference = by_chunk(code, o);
  o.gpu.use_cuda_graph = true;
  gpu::Pipeline<T> queue(code.h, code.prior, o, &code.logical);
  const std::pair<size_t, size_t> calls[] = {{11, 24}, {12, 24}, {13, 36}, {11, 36}};
  for (const auto& [shots, rows] : calls) {
    const auto tag = text("a ring for ", shots, " shots");
    const size_t captures = queue.graph_captures();
    expect_same_call(reference, {&queue}, all_fail(shots), shots, false, tag);
    expect_equal(queue.repair_invocations(), shots, tag + ": failures");
    expect_equal(record(queue, shots, "host_repair_queue_capacity_rows"), rows, tag + ": rows");
    expect_planned(queue, RepairBatchPlan::make(12, 2, 1, 5, 16, 2, sizeof(T), true, rows == 36), tag);
    if (rows == 36 && shots != 13) expect_equal(queue.graph_captures(), captures, tag + ": captures");
  }
}

// Shots that fail with a budget of no rounds are solved, the one of the last chunk too, where a batch is smaller than a chunk.
void run_tail(bool graph) {
  const PCM h(1, 2, {0, 2}, {0, 1});
  for (auto repair : {gpu::Repair::Lsd, gpu::Repair::Osd}) {
    auto o = options<float>(repair, 0, 3, 2);
    o.gpu.use_cuda_graph = graph;
    gpu::Pipeline<float> queue(h, {-1, 1}, o);
    Row output(14);
    for (int call = 0; call < (graph ? 2 : 1); ++call) queue.batch_decode_flat(Row(7, 1), 7, output);
    expect(output == repeated({1, 0}, 7) && queue.satisfied() == Row(7, 1), "a last chunk of one shot: corrections");
    expect(queue.repair_invocations() == 7 && queue.repair_batch_flushes() == 4, "a last chunk of one shot: solves");
    if (graph) expect(queue.graph_captures() == 1 && queue.graph_launches() > 0, "a last chunk of one shot: replays");
  }
}
// Soft inputs near the largest number.
void run_large_priors(bool graph) {
  const Code<float> code{PCM(3, 2, {0, 2, 4, 6}, {0, 1, 0, 1, 0, 1}), PCM(1, 2, {0, 1}, {0}), {1e38F, 1e38F}};
  for (auto repair : {gpu::Repair::Lsd, gpu::Repair::Osd}) {
    auto o = options<float>(repair, 1, 2, 3);
    o.gpu.stream_chunks = true;
    auto eager = o;
    eager.gpu.use_cuda_graph = false;
    auto reference = by_chunk(code, eager);
    o.gpu.use_cuda_graph = graph;
    gpu::Pipeline<float> queue(code.h, code.prior, o, &code.logical);
    for (int call = 0; call < 4; ++call) expect_same_call(reference, {&queue}, {1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0}, 5, false, "large priors");
    if (graph) expect(queue.graph_launches() > 0, "large priors: replays");
  }
}

// Four rows of a failed shot, of which three are solved, never part: a batch is rounded up to whole fours, below, at and above
// the 192 rows of this call, and down to them at the most that a repair takes.
void run_four_rows() {
  constexpr size_t shots = 48;
  const auto code = many_rows();
  const Row input = falling(shots);
  const auto expect_batch = [&](const gpu::Pipeline<float>& queue, size_t rows, const std::string& tag) {
    expect(queue.options().failure_aggregate == SerialEnsembleFailureAggregate::Both, tag + ": the rows of a failed shot");
    expect_equal(record(queue, shots, "repair_batch_shots"), rows, tag + ": batch");
  };
  for (bool stream : {false, true}) for (bool graph : {false, true}) {
    auto o = four_row_options(code.h, 3);
    o.gpu.stream_chunks = stream;
    o.gpu.use_cuda_graph = graph;
    auto reference = by_chunk(code, o);
    gpu::Pipeline<float> planned(code.h, code.prior, o, &code.logical);
    expect_batch(planned, 4096, "four rows, planned");
    for (size_t batch : {5, 41, 96, 97, 4096, 4097}) {
      const size_t rows = (batch + 3) / 4 * 4;
      const auto tag = text("four rows, batch ", batch, ", stream ", stream, ", graph ", graph);
      o.repair_batch_shots = batch;
      gpu::Pipeline<float> queue(code.h, code.prior, o, &code.logical);
      expect_batch(queue, rows, tag);
      expect_equal(record(queue, shots, "repair_batch_planned"), size_t{0}, tag + ": planned");
      expect_equal(record(queue, shots, "repair_owner_chunk_shots"), std::max(size_t{12}, rows), tag + ": chunk of the repair");
      for (bool logical : {false, true}) {
        expect_same_call(reference, {&queue, &planned}, input, shots, logical, tag);
        expect_equal(queue.repair_invocations(), 3 * shots, tag + ": solves");
        expect_equal(queue.repair_batch_flushes(), (4 * shots + rows - 1) / rows, tag + ": flushes");
      }
    }
  }
  auto o = four_row_options(code.h, 3);
  auto reference = by_chunk(code, o);
  for (size_t batch : {65534, 65535}) {
    o.repair_batch_shots = batch;
    gpu::Pipeline<float> queue(code.h, code.prior, o, &code.logical);
    expect_batch(queue, 65532, "four rows, the largest batch");
    expect_equal(queue.options().repair_batch_shots, size_t{65532}, "four rows, the largest batch");
    expect_same_call(reference, {&queue}, input, shots, false, "four rows, the largest batch");
  }
}

// Integer messages: the repair of one chunk reads a row of soft inputs that a queue does not need. A decoder that a queue has
// warmed allocates it at the first such call, once for each larger chunk, keeps it, and keeps the queue.
struct Storage {
  const Code<float> code{PCM(2, 2, {0, 1, 2}, {0, 1}), PCM(1, 2, {0, 1}, {0})};
  static constexpr size_t shots = 5, row = 2 * sizeof(float);
  const Row input = alternating(shots), one{1, 0};
  gpu::PipelineOptions<float> o;
  gpu::Pipeline<float> reference;
  std::unique_ptr<gpu::Pipeline<float>> decoder;
  size_t base, generation;
  Storage(gpu::Repair repair, bool graph) : o(made(repair, graph)), reference(by_chunk(code, made(repair, false))), decoder(std::make_unique<gpu::Pipeline<float>>(code.h, code.prior, o, &code.logical)) {
    decoder->warm(shots);
    base = decoder->device_workspace_bytes(), generation = decoder->workspace_generation();
    expect(decoder->repair_batch_bytes() > 0, "storage: a queue");
  }
  static gpu::PipelineOptions<float> made(gpu::Repair repair, bool graph) {
    auto out = options<float>(repair, 0, 2, 3);
    out.gpu.use_cuda_graph = graph;
    out.gpu.message_bits = 16;
    out.gpu.fractional_bits = 6;
    out.collect_posteriors = false;
    return out;
  }
  Row expected() {
    Row out(2);
    reference.decode(one, out);
    return out;
  }
  // A call of more than one chunk needs nothing new.
  void expect_queued(const std::string& tag) { expect_warm_call(reference, *decoder, input, shots, false, tag); }
};
void run_storage_calls(gpu::Repair repair, bool graph) {
  Storage s(repair, graph);
  auto& decoder = *s.decoder;
  s.expect_queued("storage, first");
  const size_t captures = decoder.graph_captures();
  if (graph) expect(captures && decoder.cached_graph_count(), "storage: the graphs of a queue");
  const auto expect_growth = [&](size_t shots, const std::string& tag) {
    const Row input = alternating(shots);
    Row output(shots * 2);
    s.reference.batch_decode_flat(input, shots, output);
    expect(allocations_of([&] { expect_same_call(s.reference, {&decoder}, input, shots, false, tag); }) == std::pair{size_t{1}, size_t{0}}, tag + ": one allocation");
    expect_equal(decoder.device_workspace_bytes(), s.base + shots * s.row, tag + ": bytes");
  };
  expect_growth(1, "storage, one shot");
  if (graph) expect(decoder.graph_captures() > captures && decoder.cached_graph_count() == 1, "storage: one shot drops the graphs of the queue");
  s.expect_queued("storage, after one shot");
  const size_t stable = decoder.graph_captures(), launches = decoder.graph_launches();
  s.expect_queued("storage, replayed");
  if (graph) expect(decoder.graph_captures() == stable && decoder.graph_launches() > launches, "storage: replays");
  expect_equal(decoder.device_workspace_bytes(), s.base + s.row, "storage: bytes after one shot");
  expect_growth(2, "storage, one chunk");
  s.expect_queued("storage, after one chunk");
  expect_equal(decoder.device_workspace_bytes(), s.base + 2 * s.row, "storage: bytes after one chunk");
}
// The same first call through the entries that take device memory.
void run_storage_device(gpu::Repair repair, bool graph, bool views) {
  Storage s(repair, graph);
  auto& decoder = *s.decoder;
  const Row want = s.expected();
  gpu::Stream stream;
  gpu::Buffer<std::uint8_t> input, output, status;
  input.upload(s.one.data(), 2, stream);
  output.reserve(2), status.reserve(1);
  stream.synchronize();
  const auto call = [&] {
    const auto view = [](gpu::Buffer<std::uint8_t>& buffer) { return gpu::DeviceByteView{reinterpret_cast<std::uintptr_t>(buffer.data()), 2, 0}; };
    if (views) decoder.batch_decode_device_into(view(input), view(output), 1);
    else decoder.decode_device(input.data(), output.data(), status.data(), 1, static_cast<cudaStream_t>(stream));
  };
  const auto [allocations, frees] = allocations_of(call);
  Row found(2);
  std::uint8_t satisfied = 0;
  output.download(found.data(), 2, stream);
  if (!views) status.download(&satisfied, 1, stream);
  stream.synchronize();
  if (views) satisfied = decoder.satisfied()[0];
  const size_t bytes = decoder.device_workspace_bytes(), generation = decoder.workspace_generation();
  expect(found == want && satisfied && !frees, "storage, on the device: a correction");
  if (views) expect(allocations >= 1 && generation > s.generation && bytes >= s.base + s.row, "storage, views: growth");
  else expect(allocations == 1 && generation == s.generation + 1 && bytes == s.base + s.row, "storage, pointers: growth");
  if (views) {
    const size_t captures = decoder.graph_captures(), launches = decoder.graph_launches();
    expect(allocations_of(call) == kNone, "storage, views: a warm call allocates");
    if (graph) expect(decoder.graph_captures() == captures && decoder.graph_launches() > launches, "storage, views: replays");
  }
  s.expect_queued("storage, after a call on the device");
}
// The allocation fails: the call raises and leaves the decoder as it was but for its graphs, and the next one succeeds.
void run_storage_failure(gpu::Repair repair) {
  Storage s(repair, true);
  const Row want = s.expected();
  Row found(2);
  gpu::AllocationAudit audit(0);
  bool raised = false;
  try {
    s.decoder->decode(s.one, found);
  } catch (const std::bad_alloc&) {
    raised = true;
  }
  expect(raised && !s.decoder->cached_graph_count() && s.decoder->workspace_generation() > s.generation, "storage: a failed allocation");
  expect(!audit.allocations && !audit.frees && !audit.live_bytes && s.decoder->device_workspace_bytes() == s.base, "storage: a failed allocation keeps nothing");
  for (int turn = 0; turn < 2; ++turn) {
    s.decoder->decode(s.one, found);
    expect(found == want && audit.allocations == 1 && !audit.frees && s.decoder->device_workspace_bytes() == s.base + s.row, "storage: after a failed allocation");
  }
  expect(s.decoder->workspace_generation() >= s.generation + 2, "storage: the generation after a failed allocation");
  s.decoder.reset();
  expect(audit.allocations == audit.frees && !audit.live_bytes && !audit.free_errors, "storage: all is freed");
}

// Decoders on two rows of four bits whose budgets are given, so that the queue and the solver ask for their headroom apart.
template <class T> Code<T> two_rows() { return {PCM(2, 8, {0, 4, 8}, {0, 1, 2, 3, 4, 5, 6, 7}), PCM(1, 8, {0, 1}, {0})}; }
template <class T> gpu::PipelineOptions<T> headroom_options(gpu::Repair repair, int members, bool graph, size_t chunk = 2, size_t batch = 3) {
  const auto code = two_rows<T>();
  auto o = options<T>(repair, members ? 1 : 0, chunk, batch);
  o.collect_posteriors = false;
  o.gpu.use_cuda_graph = graph;
  o.gpu.stream_chunks = true;
  o.gpu.repair_workspace_budget_bytes = gpu::kRepairBudgetFloor;
  o.gpu.repair_device_headroom_bytes = size_t{64} << 20;
  if (members) add_members(o, code.h, members, members == 3 ? kVertical : kHorizontal);
  if (members == 3) {
    o.bp.schedule = BpSchedule::SerialVerticalBitwise;
    o.failure_aggregate = SerialEnsembleFailureAggregate::FirstTwo;
    o.gpu.lsd_local_columns = o.gpu.lsd_local_rows = 1;
  }
  return o;
}
template <class T> gpu::Pipeline<T> without_headroom(const Code<T>& code, gpu::PipelineOptions<T> o) {
  o.gpu.repair_device_headroom_bytes = 0;
  return by_chunk(code, o);
}
// What a solver of a whole batch allocates, its dense form too where it has a compact one.
template <class T> size_t solver_bytes(const PCM& h, const gpu::PipelineOptions<T>& o) {
  auto execution = o.gpu;
  const size_t count = o.repair_batch_shots;
  execution.repair_device_headroom_bytes = 0;
  execution.chunk_shots = std::max(execution.chunk_shots, count);
  gpu::Stream stream;
  gpu::Buffer<std::uint8_t> input, output, flags;
  gpu::Buffer<T> llrs;
  const Row target(count * 2, 1);
  const std::vector<T> prior(8, T(1));
  input.upload(target.data(), target.size(), stream);
  llrs.upload(prior.data(), prior.size(), stream);
  output.reserve(count * 8), flags.reserve(count);
  stream.synchronize();
  const auto measure = [&](auto solver) {
    const size_t before = solver.device_workspace_bytes();
    solver.solve_device(input.data(), llrs.data(), output.data(), flags.data(), count, 0, static_cast<cudaStream_t>(stream));
    stream.synchronize();
    return solver.device_workspace_bytes() - before;
  };
  return o.repair == gpu::Repair::Lsd ? measure(LsdDecoderGpu<T>(h, o.lsd, execution)) : measure(OsdDecoderGpu<T>(h, o.osd, execution));
}
// A first call asks for the queue and then for the solver, each of which takes what it has asked for; a warm one asks nothing.
template <class T> void run_headroom(gpu::Repair repair, int members, bool graph, size_t chunk = 2, size_t batch = 3) {
  const auto code = two_rows<T>();
  const auto o = headroom_options<T>(repair, members, graph, chunk, batch);
  const size_t shots = 2 * chunk + 1;
  const auto tag = text("headroom, repair ", int(repair), ", ", members, " members");
  gpu::Pipeline<T> queue(code.h, code.prior, o, &code.logical);
  auto reference = without_headroom(code, o);
  const size_t solver = solver_bytes(code.h, o);
  {
    const Queries queries;
    const gpu::AllocationAudit audit;
    queue.warm(shots);
    expect(queries.calls >= 2 && queries.calls <= 3, text(tag, ": ", queries.calls, " questions"));
    expect_equal(queries.live[1] - queries.live[0], RepairBatchPlan::make(batch, chunk, 2, 2, 8, 1, sizeof(T), graph).device_bytes, tag + ": bytes of the queue");
    expect_equal(audit.live_bytes - queries.live[1], solver, tag + ": bytes of the solver");
  }
  const size_t captures = queue.graph_captures(), launches = queue.graph_launches();
  const Queries queries;
  expect_warm_call(reference, queue, alternating(shots), shots, false, tag);
  expect_equal(queries.calls, size_t{0}, tag + ": questions of a warm call");
  expect(queue.repair_invocations() > 0, tag + ": failures");
  if (graph) expect(queue.graph_captures() == captures && queue.graph_launches() > launches, tag + ": replays");
}
// A solver that is warm asks nothing, and the queue asks for itself: a byte too few refuses the call before it writes a row, and
// the exact number admits it.
void run_headroom_of_queue() {
  const auto code = two_rows<float>();
  const auto o = headroom_options<float>(gpu::Repair::Osd, 0, true, 3, 2);
  gpu::Pipeline<float> queue(code.h, code.prior, o, &code.logical);
  auto reference = without_headroom(code, o);
  queue.warm(3);
  const size_t generation = queue.workspace_generation(), shots = 7;
  const auto plan = RepairBatchPlan::make(2, 3, 2, 2, 8, 1, sizeof(float), true);
  const size_t enough = o.gpu.repair_device_headroom_bytes + plan.device_bytes;
  const Row input = alternating(shots);
  Row output(shots * 8, 0xee), want(shots * 8);
  reference.batch_decode_flat(input, shots, want);
  {
    const Queries queries(enough - 1);
    expect_refusal([&] { queue.batch_decode_flat(input, shots, output); }, "repair_device_headroom_bytes");
    expect(queries.calls == 1 && output == Row(shots * 8, 0xee) && !queue.repair_invocations(), "a queue without room: the call");
    expect(queue.repair_batch_bytes() == plan.pinned_bytes && !queue.cached_graph_count() && queue.workspace_generation() > generation, "a queue without room: the decoder");
  }
  {
    const Queries queries(enough);
    const gpu::AllocationAudit audit;
    queue.batch_decode_flat(input, shots, output);
    expect(queries.calls == 1 && audit.live_bytes == plan.device_bytes && output == want, "a queue that fits");
  }
  const Queries queries(0);
  expect_warm_call(reference, queue, input, shots, false, "a queue that is warm");
  expect_equal(queries.calls, size_t{0}, "a queue that is warm: questions");
}
// A failure in the stage, in the queue or in the solver of a larger call: the call goes on with a smaller chunk or raises, no
// graph of before is left, and the next call finds a decoder in order.
void run_headroom_failures() {
  const auto code = two_rows<float>();
  const auto o = headroom_options<float>(gpu::Repair::Lsd, 0, true);
  constexpr size_t shots = 5;
  const auto made = [&] {
    auto out = std::make_unique<gpu::Pipeline<float>>(code.h, code.prior, o, &code.logical);
    out->warm(1);
    return out;
  };
  std::vector<size_t> points{0};
  {
    auto probe = made();
    const Queries queries;
    const gpu::AllocationAudit audit;
    probe->warm(shots);
    require(queries.calls == 2, "a larger call asks for the queue and for the solver");
    points.insert(points.end(), {queries.allocations[0], queries.allocations[1]});
  }
  auto reference = without_headroom(code, o);
  const Row input = alternating(shots);
  Row want(shots * 8), output(shots * 8);
  reference.batch_decode_flat(input, shots, want);
  for (size_t point : points) {
    const auto tag = text("allocation ", point, " fails");
    auto queue = made();
    const size_t generation = queue->workspace_generation(), captures = queue->graph_captures();
    gpu::AllocationAudit audit(point);
    bool raised = false;
    try {
      queue->warm(shots);
    } catch (const std::bad_alloc&) {
      raised = true;
    }
    const size_t fresh = queue->graph_captures() - captures;
    expect(raised || record(*queue, shots, "admitted_chunk_shots") < o.gpu.chunk_shots, tag + ": a smaller chunk, or an exception");
    expect(queue->workspace_generation() > generation && (raised ? !queue->cached_graph_count() : fresh > 0 && queue->cached_graph_count() <= fresh), tag + ": graphs");
    queue->warm(shots);
    const size_t allocations = audit.allocations;
    const Queries queries;
    queue->batch_decode_flat(input, shots, output);
    expect(output == want && queue->satisfied() == reference.satisfied() && !queries.calls && audit.allocations == allocations, tag + ": the next call");
    queue.reset();
    expect(!audit.live_bytes && audit.allocations == audit.frees && !audit.free_errors, tag + ": all is freed");
  }
}

// Without a budget the whole decoder, its solver included, asks once, stays within what it is given, and takes a smaller chunk
// where that is little. `four_rows`: the solver takes four rows of a shot, more than a call of few shots has.
void run_admission(bool four_rows) {
  constexpr size_t shots = 128, little = 200000, ample = size_t{64} << 20;
  const auto code = many_rows();
  auto o = four_rows ? four_row_options(code.h, 64) : options<float>(gpu::Repair::Lsd, 0, 64);
  if (four_rows) o.failure_aggregate = SerialEnsembleFailureAggregate::Both;
  o.gpu.stream_chunks = o.gpu.use_cuda_graph = true;
  o.collect_posteriors = false;
  auto budgeted = o;
  budgeted.gpu.repair_workspace_budget_bytes = gpu::kRepairBudgetFloor;
  gpu::Pipeline<float> reference(code.h, code.prior, budgeted, &code.logical);
  Row input(shots * 64);
  for (size_t shot = 0; shot < shots; ++shot) input[shot * 64 + shot % 64] = 1;
  for (const auto& [free, count] : {std::pair{little, shots}, std::pair{ample, four_rows ? size_t{16} : shots}}) {
    const auto tag = text("admission of ", count, " shots into ", free, " bytes, four rows ", four_rows);
    const Row target(input.begin(), input.begin() + std::ptrdiff_t(count * 64));
    Row want(count * 256), output(count * 256);
    reference.batch_decode_flat(target, count, want, false, false);
    if (four_rows) expect_equal(reference.repair_invocations(), 3 * count, tag + ": solves");
    gpu::Pipeline<float> decoder(code.h, code.prior, o, &code.logical);
    const Queries queries(free);
    const gpu::AllocationAudit audit;
    decoder.batch_decode_flat(target, count, output, false, false);
    const auto admission = decoder.memory_admission();
    expect(queries.calls == 1 && admission.queries == 1, tag + ": one question");
    expect(admission.peak_bytes <= admission.allowance_bytes && audit.peak_bytes <= (four_rows ? admission.peak_bytes : admission.allowance_bytes), tag + ": the peak");
    expect(output == want && decoder.satisfied() == reference.satisfied() && decoder.repair_invocations() == reference.repair_invocations(), tag + ": the payload");
    if (free == little) expect(record(decoder, count, "admitted_chunk_shots") < 64, tag + ": a smaller chunk");
    if (four_rows) continue;
    const size_t allocations = audit.allocations;
    decoder.batch_decode_flat(target, count, output, false, false);
    expect(output == want && queries.calls == 1 && audit.allocations == allocations, tag + ": a warm call");
  }
}

// A planned queue that has to halve keeps the four rows of a shot together: 84 rows for 21 shots, whose half is no multiple of
// four, with one byte less than they need, over two calls, the longer of which wraps around.
void run_halved_queue() {
  constexpr size_t shots = 21, longer = 48;
  const auto code = many_rows();
  const auto o = four_row_options(code.h, 3);
  const auto admitted = [&](size_t free) {
    gpu::Pipeline<float> queue(code.h, code.prior, o, &code.logical);
    const Queries queries(free);
    return refusal([&] { queue.warm(shots); }).empty() ? record(queue, shots, "repair_batch_shots") : 0;
  };
  constexpr size_t ample = size_t{64} << 20;
  const size_t planned = admitted(ample), little = least_that(ample, [&](size_t free) { return admitted(free) == planned; }) - 1;
  auto reference = by_chunk(code, o);
  gpu::Pipeline<float> queue(code.h, code.prior, o, &code.logical);
  const Queries queries(little);
  for (size_t count : {shots, longer}) for (bool logical : {false, true}) {
    expect_same_call(reference, {&queue}, falling(count), count, logical, "a halved queue");
    expect_equal(queue.repair_invocations(), 3 * count, "a halved queue: solves");
  }
  const size_t batch = record(queue, shots, "repair_batch_shots");
  expect(batch > 0 && batch < 4 * shots && batch % 4 == 0 && queue.repair_batch_flushes() > 0, text("a halved queue: ", batch, " rows of ", planned));
}
// Chunks of one shot: where no queue of two of them fits, the repair is of each chunk, on later calls too.
void run_released_queue() {
  constexpr size_t shots = 21;
  const auto code = many_rows();
  auto o = four_row_options(code.h, 1);
  o.gpu.use_cuda_graph = false;
  o.gpu.repair_workspace_budget_bytes = gpu::kRepairBudgetFloor;  // the queue asks for itself
  auto reference = by_chunk(code, o);
  gpu::Pipeline<float> queue(code.h, code.prior, o, &code.logical);
  expect_equal(record(queue, shots, "repair_batch_shots"), size_t{4096}, "chunks of one shot: the plan");
  for (int turn = 0; turn < 2; ++turn) {
    // No room for a queue of four rows, so none for one of eight.
    const Queries queries(turn ? kReal : 2 * RepairBatchPlan::make(4, 4, 2, 64, 256, 2, sizeof(float)).device_bytes - 1);
    expect_same_call(reference, {&queue}, falling(shots), shots, false, "a released queue");
    expect(turn || queries.calls >= 1, "a released queue: questions");
    expect_equal(queue.repair_invocations(), 3 * shots, "a released queue: solves");
    expect(record(queue, shots, "repair_batch_shots") == 0 && !queue.repair_batch_bytes() && !queue.repair_batch_flushes(), "a released queue: its rows");
  }
}
// A planned queue takes half of the memory that is free at its first growth, and halves until it fits, or goes.
void run_stepped_queue() {
  constexpr size_t shots = 4096;  // a queue is sized for its call
  const auto code = two_rows<float>();
  auto o = options<float>(gpu::Repair::Osd, 0, 2);
  o.gpu.repair_workspace_budget_bytes = gpu::kRepairBudgetFloor;
  o.collect_posteriors = o.gpu.use_cuda_graph = false;
  auto reference = by_chunk(code, o);
  const auto bytes = [](size_t batch) { return RepairBatchPlan::make(batch, 2, 1, 2, 8, 1, sizeof(float)).device_bytes; };
  for (const auto& [free, batch] : {std::pair{2 * bytes(1024), size_t{1024}}, std::pair{2 * bytes(4) - 1, size_t{0}}}) {
    gpu::Pipeline<float> queue(code.h, code.prior, o, &code.logical);
    for (int turn = 0; turn < 2; ++turn) {
      const Queries queries(turn ? kReal : free);
      expect_same_call(reference, {&queue}, alternating(shots), shots, false, "a stepped queue");
      expect(turn || queries.calls >= 1, "a stepped queue: questions");
      expect_equal(record(queue, shots, "repair_batch_shots"), batch, "a stepped queue: batch");
      expect((queue.repair_batch_bytes() > 0) == (batch > 0), "a stepped queue: bytes");
    }
  }
}

// A repair without BP admits its solver with the rest of a call. On the smallest card on which a call completes, a slot does not
// fit beside the stage of a whole chunk: the chunk is stepped down within the one question.
template <class T> void run_standalone(gpu::Repair repair) {
  constexpr int n = 2048;
  constexpr size_t shots = 64;
  const Code<T> code{pcm_where(n, n, [](int check, int bit) { return check == bit; }), PCM(1, n, {0, 1}, {0})};
  auto o = options<T>(repair, 1, shots);
  o.standalone = true;
  Row input(shots * size_t(n)), output(input.size());
  for (size_t i = 0; i < input.size(); ++i) input[i] = (i * 2654435761U >> 9) % 5 == 0;
  const size_t card = least_that(size_t{1} << 30, [&](size_t bytes) {
    gpu::Pipeline<T> decoder(code.h, code.prior, o, &code.logical);
    const Queries queries(kReal, bytes);
    const gpu::AllocationAudit audit;
    return refusal([&] { decoder.batch_decode_flat(input, shots, output); }).empty();
  });
  gpu::Pipeline<T> decoder(code.h, code.prior, o, &code.logical);
  {
    const Queries queries(kReal, card);
    const gpu::AllocationAudit audit;
    decoder.batch_decode_flat(input, shots, output);
    const auto admission = decoder.memory_admission();
    expect(queries.calls == 1 && admission.queries == 1 && audit.peak_bytes <= admission.allowance_bytes, "a repair alone: one question");
    const size_t allocations = audit.allocations;
    decoder.batch_decode_flat(input, shots, output);
    expect(queries.calls == 1 && audit.allocations == allocations, "a repair alone: a warm call");
  }
  o.gpu.chunk_shots = record(decoder, shots, "admitted_chunk_shots");
  expect(o.gpu.chunk_shots < shots, "a repair alone: a smaller chunk");
  gpu::Pipeline<T> reference(code.h, code.prior, o, &code.logical);
  expect_same_call(reference, {&decoder}, input, shots, false, "a repair alone");
}

// An omitted chunk of a cohort is the floor where half of the free memory holds the rows of those shots and the state of one, else
// the first half of it that does; a chunk that is named and does not fit is refused.
void run_automatic_chunk(int n) {
  constexpr size_t shots = 9, floor = gpu::kAutomaticChunkFloor;
  std::vector<std::vector<int>> rows;
  for (int r = 0; r < n; ++r) std::ranges::sort(rows.emplace_back(std::vector<int>{r, (r + 1) % n, (r + 7) % n}));
  const PCM h = pcm_from_rows(n, rows);
  const std::vector<float> prior(size_t(n), 2.F);
  auto o = options<float>(gpu::Repair::None, 4, 0);
  add_members(o, h, 2, kHorizontal);
  const auto plan = SerialScheduleEnsembleGpu<float>(h, prior, o.members, o.bp, 1).workspace_plan();
  const size_t io = plan.shot_io_bytes, need = floor * io + plan.shot_state_bytes;
  Row input(shots * size_t(n));
  for (size_t i = 0; i < input.size(); ++i) input[i] = (i * 2654435761U >> 9) % 13 == 0;
  auto one = o, named = o;
  one.gpu.chunk_shots = 1;
  named.gpu.chunk_shots = floor;
  gpu::Pipeline<float> reference(h, prior, one);
  for (const auto& [free, chunk] : {std::pair{2 * need, floor}, std::pair{2 * need - 1, floor / 2}, std::pair{floor * io, floor / 4}}) {
    const auto made = [&, free = free] {
      const Queries queries(free);
      return gpu::Pipeline<float>(h, prior, o);
    };
    auto decoder = made();
    const auto tag = text("an automatic chunk of ", n, " bits in ", free, " bytes");
    expect_equal(record(decoder, shots, "chunk_shots"), chunk, tag);
    expect_same_call(reference, {&decoder}, input, shots, false, tag);
  }
  const Queries queries(floor * io);
  expect_refusal([&] { gpu::Pipeline<float> decoder(h, prior, named); }, "CUDA ensemble workspace");
}
// A call for logical rows alone composes its omitted chunk from the free memory: a smaller one in little memory, and once the
// memory is back the whole one again, at a call above the smaller chunk though no larger than the call before.
void run_regrown_chunk() {
  const auto code = two_rows<float>();
  auto o = options<float>(gpu::Repair::None, 1, 0);
  o.collect_posteriors = false;
  gpu::Pipeline<float> decoder(code.h, code.prior, o, &code.logical);
  const size_t limit = o.gpu.chunk_shots = record(decoder, 1, "chunk_shots");
  gpu::Pipeline<float> reference(code.h, code.prior, o, &code.logical);
  const auto admitted = [&](size_t free, size_t shots) {
    const Queries queries(free);
    const auto tag = text("an omitted chunk, ", shots, " shots into ", free, " bytes");
    expect_same_call(reference, {&decoder}, alternating(shots), shots, true, tag);
    return record(decoder, limit, "admitted_chunk_shots", true);
  };
  expect(admitted(size_t{4} << 20, 2 * limit) < limit, "an omitted chunk in little memory");
  expect_equal(admitted(size_t{1} << 30, limit), limit, "an omitted chunk once the memory is back");
}

void run_refusals(bool) {
  const auto refused = [](gpu::PipelineOptions<float> o, const std::string& reason) {
    expect_equal(refusal([&] { gpu::Pipeline<float> decoder(PCM(1, 2, {0, 2}, {0, 1}), {1, 1}, o); }), reason, "a refusal");
  };
  refused(options<float>(gpu::Repair::None, 1, 2, 3), "repair_batch_shots requires a BP+LSD/OSD pipeline");
  refused(options<float>(gpu::Repair::Lsd, 1, 2, 65536), "repair_batch_shots must be in [0,65535]");
  auto o = options<float>(gpu::Repair::Lsd, 1, 40000);
  o.members.assign(4, {kHorizontal, {0}});
  refused(o, "CUDA chunk_shots must be in [1,16383] for three or more members with a repair, which solves four rows for a failed shot");
}
void run_queues(bool) {
  for (auto repair : {gpu::Repair::Lsd, gpu::Repair::Osd}) for (bool stream : {false, true}) run_queue<float>(repair, stream, false, false), run_queue<double>(repair, stream, true, false);
  run_tail(false), run_large_priors(false);
  run_planned<float>(gpu::Repair::Lsd), run_planned<double>(gpu::Repair::Osd);
  run_four_rows();
  for (auto repair : {gpu::Repair::Lsd, gpu::Repair::Osd}) {
    run_overlap<float>(repair, 41, 2, {1, 3, 5}), run_overlap<double>(repair, 41, 2, {1, 3, 5});
    run_ring<float>(repair), run_ring<double>(repair);
  }
  // Flushes of four rows a multiprocessor, and of one more, on both sides of where a solve takes the width of one shot.
  int processors = 0;
  require(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, 0) == cudaSuccess, "the number of multiprocessors");
  const size_t wide = 4 * size_t(processors);
  run_overlap<float>(gpu::Repair::Lsd, 2 * wide + 5, 64, {wide, wide + 1}, false);
}
void run_headrooms(bool) {
  run_headroom<float>(gpu::Repair::Osd, 0, false, 3, 1), run_headroom<double>(gpu::Repair::Lsd, 1, true), run_headroom<float>(gpu::Repair::Lsd, 3, true);
  run_headroom_of_queue(), run_headroom_failures();
  run_stepped_queue(), run_halved_queue(), run_released_queue();
  run_admission(false), run_admission(true);
  run_standalone<float>(gpu::Repair::Osd), run_standalone<double>(gpu::Repair::Lsd);
}
void run_storage(bool) {
  run_storage_calls(gpu::Repair::Lsd, true), run_storage_calls(gpu::Repair::Osd, false);
  run_storage_device(gpu::Repair::Osd, false, false), run_storage_device(gpu::Repair::Lsd, true, true);
  run_storage_failure(gpu::Repair::Osd);
}
void run_graphs(bool) {
  run_queue<float>(gpu::Repair::Lsd, true, false, true), run_queue<double>(gpu::Repair::Osd, false, true, true);
  run_tail(true), run_large_priors(true);
}

constexpr Run runs[] = {
    {"refusals", run_refusals},
    {"queues", run_queues},
    {"headroom", run_headrooms},
    {"storage", run_storage},
    {"graphs", run_graphs},
    {"automatic-cohort", [](bool) { run_automatic_chunk(4096), run_automatic_chunk(100000), run_regrown_chunk(); }},
};

}  // namespace

int main(int argc, char** argv) { return make_run(runs, argc, argv); }
