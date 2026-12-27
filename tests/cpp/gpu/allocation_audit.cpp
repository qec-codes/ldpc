// Failed device allocations: a growth is rolled back, or the call takes a smaller step, and the rows stay the same.
#include "cpu_twin.hpp"
#include "simulated_card.hpp"

#include "ldpc/decoders/core/gpu/buffer_plan.hpp"
#include "ldpc/decoders/core/gpu/buffer_watch.hpp"
#include "ldpc/decoders/sector/gpu/sector_decoder.hpp"
#include "ldpc/decoders/window/gpu/window_decoder.hpp"

#include <array>
#include <memory>
#include <optional>
#include <thread>

#include <sys/wait.h>
#include <unistd.h>

using namespace ldpc;
using namespace ldpc_test;

namespace {

constexpr size_t kNever = std::numeric_limits<size_t>::max();

// While it lives, the device allocation `at` asks for twice the memory of the card. `drain` clears the thread's last error after
// it, as a caller may; `other` returns another status, with the true one left as the last error.
class NativeFailure {
 public:
  explicit NativeFailure(size_t at = kNever, bool drain = false, bool other = false) : at_(at), drain_(drain), other_(other) { current = this; }
  NativeFailure(const NativeFailure&) = delete;
  ~NativeFailure() { current = nullptr; }
  static inline NativeFailure* current = nullptr;
  size_t calls = 0;
  bool take() { return calls++ == at_; }
  cudaError_t fail(void** pointer) {
    size_t free = 0, total = 0;
    gpu::check(__real_cudaMemGetInfo(&free, &total), "the size of the card");
    status_ = __real_cudaMalloc(pointer, 2 * total);
    before_ = cudaPeekAtLastError();
    if (drain_) (void)cudaGetLastError();
    after_ = cudaPeekAtLastError();
    return other_ ? cudaErrorInvalidValue : status_;
  }
  // The allocator itself has refused, once, and has left its status.
  bool met() const {
    return status_ == cudaErrorMemoryAllocation && before_ == cudaErrorMemoryAllocation && after_ == (drain_ ? cudaSuccess : cudaErrorMemoryAllocation);
  }

 private:
  size_t at_;
  bool drain_, other_;
  cudaError_t status_ = cudaSuccess, before_ = cudaSuccess, after_ = cudaSuccess;
};

}  // namespace
extern "C" cudaError_t __wrap_cudaFree(void* pointer) { return simulated_card::release(pointer); }
extern "C" cudaError_t __wrap_cudaMemGetInfo(size_t* free, size_t* total) { return simulated_card::memory(free, total); }
extern "C" cudaError_t __wrap_cudaMalloc(void** pointer, size_t bytes) {
  auto* failure = NativeFailure::current;
  return failure && failure->take() ? failure->fail(pointer) : simulated_card::allocate(pointer, bytes);
}
namespace {

void expect_all_freed(const gpu::AllocationAudit& audit, const std::string& tag) {
  expect(!audit.live_bytes && audit.allocations == audit.frees && !audit.free_errors, tag + ": all is freed");
}
// The exception of a failed allocation that leaves `call`: std::bad_alloc from an audit, CudaError from the device.
template <class Call> bool runs_out(Call&& call) {
  try {
    call();
  } catch (const std::bad_alloc&) {
    return true;
  } catch (const gpu::CudaError& error) {
    if (error.code() != cudaErrorMemoryAllocation) throw;
    return true;
  }
  return false;
}

// A plan reserves its growths once, at the largest size asked for, and prices them beside what they replace.
void run_buffer_plan() {
  for (bool fail : {false, true}) {
    gpu::AllocationAudit audit(fail ? 3 : kNever);  // the fourth allocation, of b's replacement
    {
      gpu::Buffer<std::uint8_t> a, b;
      a.reserve(16), b.reserve(32);
      gpu::BufferPlan plan;
      plan(a, 64), plan(b, 128), plan(a, 96), plan(a, 80);
      expect(plan.increment_bytes() == 176 && plan.peak_bytes() == 208, "a plan: its price");
      expect_equal(runs_out([&] { plan.reserve(), plan.commit(); }), fail, "a plan: a failure");
      if (fail) plan.rollback();
      expect(a.capacity() == (fail ? 0 : 96) && b.capacity() == (fail ? 32 : 128), "a plan: what it leaves");
      expect(fail ? audit.live_bytes == 32 : audit.peak_bytes == 256, "a plan: bytes");
    }
    expect_all_freed(audit, "a plan");
  }
}
// A watch sees each buffer once, before it grows, and releases those that have grown unless it is committed.
void run_buffer_watch() {
  gpu::AllocationAudit audit;
  {
    gpu::Buffer<std::uint8_t> grown, untouched, empty, extra;
    grown.reserve(16), untouched.reserve(32);
    const auto* place = untouched.data();
    {
      std::array<gpu::BufferWatch::Entry, 4> entries;
      entries[3] = {&extra, 17, nullptr};
      gpu::BufferWatch watch{std::span(entries).first(3)};
      watch.watch_unique(grown), watch.watch_unique(untouched), watch.watch_unique(empty);
      const size_t attempts = audit.attempts;
      expect(!refusal([&] { watch.watch_unique(extra); }).empty(), "a watch: one buffer too many");
      expect(watch.size() == 3 && entries[3].object == &extra && entries[3].retained == 17 && !entries[3].release && audit.attempts == attempts, "a watch: the entries after its own");
      expect(grown.capacity() == 16 && untouched.capacity() == 32 && !empty.capacity(), "a watch: nothing has grown");
      grown.reserve(64), grown.reserve(96), empty.reserve(8);
      watch.rollback();
      expect(!watch.size() && !grown.capacity() && !empty.capacity() && untouched.data() == place && audit.live_bytes == 32, "a watch: rollback");
      const size_t frees = audit.frees;
      watch.rollback();
      expect_equal(audit.frees, frees, "a watch: rollback again");
    }
    for (bool commit : {true, false}) {
      const size_t bytes = commit ? 24 : 48;
      {
        std::array<gpu::BufferWatch::Entry, 1> entries;
        gpu::BufferWatch watch(entries);
        watch.watch_unique(grown);
        grown.reserve(bytes);
        if (commit) watch.commit();
        expect_equal(watch.size(), size_t(!commit), "a watch: its entries");
      }
      expect_equal(grown.capacity(), commit ? bytes : 0, "a watch: at its end");
    }
    expect(untouched.data() == place, "a watch: another buffer");
    std::array<gpu::BufferWatch::Entry, 0> entries;
    gpu::BufferWatch watch(entries);
    expect(!refusal([&] { watch.watch_unique(extra); }).empty() && !watch.size() && !extra.capacity(), "a watch without room");
    watch.rollback(), watch.commit();
  }
  expect_all_freed(audit, "a watch");
}

// A pipeline on two checks that share a bit, which most of the shots fail; what one of the same options publishes, and one of
// `reference` options where they are given.
class Recipe {
  const PCM h_{2, 3, {0, 2, 4}, {0, 1, 1, 2}}, observables_{1, 3, {0, 2}, {0, 2}};
  const std::vector<float> prior_{1, 2, 3};

 public:
  const gpu::PipelineOptions<float> o;
  const size_t shots;
  const bool logical;
  Recipe(gpu::PipelineOptions<float> options, size_t count, bool logical_output = false, std::optional<gpu::PipelineOptions<float>> other = {})
      : o(std::move(options)), shots(count), logical(logical_output), reference(h_, prior_, other.value_or(o), &observables_),
        input_(cycled({{1, 0}, {0, 1}, {1, 1}, {0, 0}, {1, 1}, {1, 0}, {0, 1}, {1, 1}}, count)), want_(count * (logical ? 1 : 3)) {
    reference.batch_decode_flat(input_, shots, want_, logical);
    expect((reference.repair_invocations() > 0) == (o.repair != gpu::Repair::None), "a recipe: shots that fail");
  }
  gpu::Pipeline<float> reference;
  // A decoder, which has decoded one shot where it is `warm`.
  std::unique_ptr<gpu::Pipeline<float>> made(bool warm) const {
    auto out = std::make_unique<gpu::Pipeline<float>>(h_, prior_, o, &observables_);
    if (warm) one(*out);
    return out;
  }
  void one(gpu::Pipeline<float>& decoder) const {
    Row output(logical ? 1 : 3);
    decoder.batch_decode_flat(std::span(input_).first(2), 1, output, logical);
  }
  void call(gpu::Pipeline<float>& decoder, const std::string& tag) const {
    Row output(want_.size());
    decoder.batch_decode_flat(input_, shots, output, logical);
    expect(output == want_, tag + ": output");
    expect_same_state(decoder, reference, tag);
  }
  // A call that allocates nothing.
  void warm_call(gpu::Pipeline<float>& decoder, const gpu::AllocationAudit& audit, const std::string& tag) const {
    const size_t attempts = audit.attempts;
    call(decoder, tag);
    expect_equal(audit.attempts, attempts, tag + ": a warm call allocates");
  }
  size_t executed(const gpu::Pipeline<float>& decoder, const char* field) const { return std::stoull(route(decoder, shots, field)); }
  size_t chunk(const gpu::Pipeline<float>& decoder) const { return executed(decoder, "admitted_chunk_shots"); }
  // A call that goes on after a failure has taken a smaller chunk, or has let its queue go.
  bool stepped(const gpu::Pipeline<float>& decoder) const { return chunk(decoder) < o.gpu.chunk_shots || !executed(decoder, "repair_batch_shots"); }

 private:
  Row input_, want_;
};
gpu::PipelineOptions<float> options(gpu::Repair repair, bool vertical, size_t chunk) {
  auto o = cohort<float>({}, 1);
  o.bp.schedule = schedule_of(vertical);
  o.bp.min_sum_normalization = .001F;
  o.repair = repair;
  o.gpu.chunk_shots = chunk;
  o.gpu.use_cuda_graph = true;
  return o;
}
const PCM kTwoChecks(2, 3, {0, 2, 4}, {0, 1, 1, 2});
Members both_orders(bool vertical) {
  auto last = member(kTwoChecks, vertical);
  std::ranges::reverse(last.order);
  return {member(kTwoChecks, vertical), last};
}
// Which of `count` allocations fail: a bounded run takes the first, the middle one and the last.
std::vector<size_t> failures_of(size_t count, bool bounded) {
  std::vector<size_t> out(count);
  std::iota(out.begin(), out.end(), size_t{0});
  if (bounded && count > 3) out = {0, count / 2, count - 1};
  return out;
}

// Each allocation of a decoder's construction and first call fails in turn, and each of the call that follows one shot. The call
// raises, or goes on in smaller steps with the same rows; the next one is right, a further one allocates nothing, and no graph of
// before a failure is left. Two decoders share nothing.
void run_pipelines(bool bounded) {
  for (size_t headroom : {size_t{0}, size_t{64} << 20}) for (size_t refill : {0, 1}) for (int form = 0; form < 6; ++form) {
    // The repairs: OSD, LSD, LSD with refinement and statistics, and three compact arenas.
    const int arena = std::max(form - 2, 0);
    auto o = options(form ? gpu::Repair::Lsd : gpu::Repair::Osd, false, 7);
    o.members = both_orders(false);
    o.gpu.repair_device_headroom_bytes = headroom, o.gpu.member_refill_slots = refill, o.gpu.stream_chunks = true;
    o.gpu.lsd_local_columns = arena ? 2 : 0, o.gpu.lsd_local_rows = arena >= 2, o.gpu.lsd_overflow_slots = arena == 3 ? 3 : 1;
    if (form == 2) o.lsd.lsd_refine = 4, o.gpu.collect_statistics = true;
    const Recipe recipe(o, 8);
    const auto tag = text("failures, headroom ", headroom, ", refill ", refill, ", form ", form);
    {
      gpu::AllocationAudit audit;
      {
        const auto first = recipe.made(false), second = recipe.made(false);
        recipe.call(*first, tag), recipe.call(*second, tag);
        expect(audit.live_bytes >= first->device_workspace_bytes() + second->device_workspace_bytes(), tag + ": the bytes of two decoders");
        for (int turn = 0; turn < 3; ++turn) recipe.warm_call(*first, audit, tag);
      }
      expect_all_freed(audit, tag + ", two decoders");
    }
    for (bool warm : {false, true}) {
      size_t attempts = 0;
      {
        std::unique_ptr<gpu::Pipeline<float>> decoder;
        if (warm) decoder = recipe.made(true);
        const gpu::AllocationAudit audit;
        if (!warm) decoder = recipe.made(false);
        recipe.call(*decoder, tag);
        attempts = audit.attempts;
      }
      for (size_t point : failures_of(attempts, bounded)) {
        const auto what = text(tag, ", warm ", warm, ", allocation ", point);
        std::unique_ptr<gpu::Pipeline<float>> decoder;
        if (warm) decoder = recipe.made(true);
        const size_t generation = warm ? decoder->workspace_generation() : 0;
        gpu::AllocationAudit audit(point);
        const bool raised = runs_out([&] {
          if (!warm) decoder = recipe.made(false);
          recipe.call(*decoder, what);
        });
        expect(raised || recipe.stepped(*decoder), what + ": raises, or goes on in smaller steps");
        if (warm) expect(decoder->workspace_generation() > generation && !(raised && decoder->cached_graph_count()), what + ": graphs of before");
        if (decoder) recipe.call(*decoder, what + ", the next call"), recipe.warm_call(*decoder, audit, what);
        decoder.reset();
        if (warm) expect(!audit.live_bytes && !audit.free_errors, what + ": all is freed");
        else expect_all_freed(audit, what);
      }
    }
  }
  // A card that does not hold the chunk: the call halves it, and later ones keep the half.
  for (auto repair : {gpu::Repair::Lsd, gpu::Repair::Osd}) for (bool members : {false, true}) {
    auto o = options(repair, false, 8);
    if (members) o.members = both_orders(false);
    const Recipe recipe(o, 8);
    const auto decoder = recipe.made(false);
    gpu::AllocationAudit audit(0);
    recipe.call(*decoder, "a halved chunk");
    recipe.warm_call(*decoder, audit, "a halved chunk");
    expect(recipe.chunk(*decoder) == 4 && !audit.allocation_errors && recipe.chunk(recipe.reference) == 8, "a halved chunk: its shots");
  }
}

// The stage of a larger chunk fails after some of its buffers have grown: they go, and the call goes on with a chunk of four and
// the memory of a decoder of that chunk.
void run_stage_rollback(bool) {
  for (int form = 0; form < 4; ++form) for (bool warm : {false, true}) {
    auto o = options(form == 1 ? gpu::Repair::None : gpu::Repair::Lsd, true, 8);
    o.bp.layered = true;
    o.repair_batch_shots = 0;
    o.gpu.repair_workspace_budget_bytes = size_t{512} << 20;
    o.gpu.stream_chunks = true;
    if (form == 2) o.gpu.message_bits = 16, o.gpu.fractional_bits = 6;
    if (form == 3) {
      o.members = {both_orders(false)[0], both_orders(true)[1]};
      o.gpu.message_bits = 8;
      o.gpu.cooperative_threads = 64;
    }
    auto smaller = o;
    smaller.gpu.chunk_shots = 4;
    const Recipe recipe(o, 16, false, smaller);
    const auto tag = text("a stage that fails, form ", form, ", warm ", warm);
    const auto decoder = recipe.made(warm);
    const size_t generation = decoder->workspace_generation(), captures = decoder->graph_captures();
    // The buffers of the call and of its transport come first, one less where the repair of one shot stands; of those of the
    // decoder one at least has grown, but on a warm float decoder, which has one alone.
    const size_t before = (form == 1 ? 10 : form == 3 ? 13 : 12) - (warm && form != 1), own = form == 2 ? (warm ? 1 : 6) : form == 3 ? 1 : warm ? 0 : 2;
    {
      const NativeFailure failure(before + own);
      recipe.call(*decoder, tag);
      expect(failure.met(), tag + ": the allocation");
    }
    expect(recipe.chunk(*decoder) == 4 && decoder->workspace_generation() > generation && decoder->cached_graph_count() <= decoder->graph_captures() - captures, tag + ": chunk and graphs");
    expect_equal(decoder->device_workspace_bytes(), recipe.reference.device_workspace_bytes(), tag + ": device memory");
    expect(!decoder->memory_admission().queries, tag + ": a given budget asks nothing");
    const auto state = [&] { return std::array{decoder->workspace_generation(), decoder->graph_captures(), decoder->device_workspace_bytes(), decoder->pinned_workspace_bytes()}; };
    const auto ready = state();
    const gpu::AllocationAudit audit;
    for (int turn = 0; turn < 2; ++turn) recipe.warm_call(*decoder, audit, tag);
    expect(state() == ready && !decoder->memory_admission().queries && !audit.free_errors, tag + ": a warm call changes nothing");
  }
}

// The allocator itself refuses each allocation of a call in turn, with its status left as the thread's last error or cleared.
void run_native_failures() {
  size_t recovered = 0;
  for (int form = 0; form < 4; ++form) {
    const bool vertical = form % 2;
    auto o = options(vertical ? gpu::Repair::Osd : gpu::Repair::Lsd, vertical, 4);
    o.bp.layered = true;
    o.gpu.use_cuda_graph = form != 0, o.gpu.stream_chunks = form >= 2;
    o.gpu.message_bits = form == 1 ? 8 : form == 2 ? 16 : 0, o.gpu.fractional_bits = form == 1 ? 2 : 6;
    o.repair_batch_shots = form < 2 ? 0 : form == 2 ? gpu::kRepairBatchFromPlan : 8;
    if (form >= 2) o.members = both_orders(vertical);
    if (form == 3) o.member_min_sum_normalizations = {.001F, .002F};
    const Recipe recipe(o, 8, vertical);
    if (form == 2) expect(recipe.executed(recipe.reference, "repair_batch_shots") > 0, "a refused allocation: a planned queue");
    size_t cold = 0;
    for (bool warm : {false, true}) {
      size_t attempts = 0;
      {
        const auto decoder = recipe.made(warm);
        const NativeFailure count;
        recipe.call(*decoder, "no refused allocation");
        attempts = count.calls;
      }
      if (!warm) cold = attempts;
      require(attempts > 0, "a call allocates");
      for (bool drain : {false, true}) for (size_t point = 0; point < attempts; ++point) {
        const auto tag = text("a refused allocation, form ", form, ", warm ", warm, ", cleared ", drain, ", ", point);
        gpu::AllocationAudit audit;
        {
          const auto decoder = recipe.made(warm);
          const NativeFailure failure(point, drain);
          recovered += !runs_out([&] { recipe.call(*decoder, tag); });
          expect(failure.met() && audit.allocation_errors == 1, tag + ": the allocator's status");
          recipe.call(*decoder, tag + ", the next call");
          recipe.warm_call(*decoder, audit, tag);
        }
        expect_all_freed(audit, tag);
      }
    }
    // One shot has no smaller step: it raises, and the decoder goes on.
    for (bool drain : {false, true}) {
      const auto tag = text("one shot, form ", form, ", cleared ", drain);
      gpu::AllocationAudit audit;
      {
        const auto decoder = recipe.made(false);
        const NativeFailure failure(0, drain);
        expect(runs_out([&] { recipe.one(*decoder); }) && failure.met() && audit.allocation_errors == 1, tag + ": raises");
        recipe.call(*decoder, tag + ", the next call");
        recipe.warm_call(*decoder, audit, tag);
      }
      expect_all_freed(audit, tag);
    }
    // Another status is no lack of memory, whatever the last error says: it leaves the call, and the chunk stays.
    for (size_t point = 0; point < (form == 2 ? cold : 1); ++point) {
      const auto decoder = recipe.made(false);
      const NativeFailure failure(point, false, true);
      cudaError_t code = cudaSuccess;
      try {
        recipe.call(*decoder, "another status");
      } catch (const gpu::CudaError& error) {
        code = error.code();
      }
      expect(code == cudaErrorInvalidValue && failure.met() && recipe.chunk(*decoder) == 4, text("another status, form ", form, ", ", point));
      (void)cudaGetLastError();
    }
  }
  expect(recovered > 0, "refused allocations after which the call goes on");
}

// Two checks a round, of three bits of their own and one of the round before.
struct Rounds {
  std::vector<std::vector<int>> rows;
  std::vector<int> times;
  PCM h;
  explicit Rounds(int rounds) {
    for (int r = 0; r < 2 * rounds; ++r) {
      const int first = 6 * (r / 2) + r % 2;
      rows.push_back({first, first + 2, first + 4});
      if (r > 1) rows.back().push_back(first - 4);
      times.push_back(r / 2);
    }
    h = pcm_from_rows(6 * rounds, rows);
  }
};

// A window that lacks memory, when it is composed or between that and its growth, takes a smaller chunk, and its full one again at
// the next call once the memory is back. A stream that is refused leaves the next one clean.
void run_window_recovery() {
  constexpr size_t most = 65535 / 4;  // the largest chunk with four rows of a failed shot
  const Rounds rounds(6);
  const WindowPlan plan(rounds.h, rounds.times, 6, 3, 1);
  const auto checks = size_t(rounds.h.check_count), bits = size_t(rounds.h.bit_count);
  Row targets(most * checks), expected(most * bits), output(most * bits);
  for (size_t i = 0; i < targets.size(); ++i) targets[i] = (i * 2654435761U >> 9) % 5 == 0;
  std::vector<std::unique_ptr<gpu::Pipeline<float>>> owners;
  const auto made = [&] {
    std::vector<gpu::Pipeline<float>*> inners;
    for (const auto& slice : window_detail::slices(plan)) {
      auto o = cohort<float>({}, 3);
      o.gpu.chunk_shots = most, o.repair = gpu::Repair::Lsd;
      o.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
      const int rows = slice.pcm.check_count;
      for (int k = 0; k < 2 * rows; ++k) {
        o.members.push_back(member(slice.pcm, false, k));
        if (k >= rows) std::ranges::reverse(o.members.back().order);
      }
      std::vector<float> llrs;
      for (int column : slice.columns) llrs.push_back(1 + float(column % 7) * .25F);
      owners.push_back(std::make_unique<gpu::Pipeline<float>>(slice.pcm, llrs, o));
      inners.push_back(owners.back().get());
    }
    return std::make_unique<gpu::SlidingWindowDecoder<float>>(plan, inners);
  };
  const auto decode = [&](auto& window, size_t shots) { window.decode_batch(std::span(targets).first(shots * checks), shots, std::span(output).first(shots * bits), false, false); };
  const auto reference = made();
  reference->decode_batch(targets, most, expected, false, false);
  const size_t full = reference->composed_chunk_record().growth;
  expect_equal(reference->chunk_shots(), most, "a window with room");
  for (bool composed : {true, false}) {
    const auto tag = text("a window without room, composed so ", composed);
    const auto window = made();
    if (!composed) decode(*window, 1);
    {
      const simulated_card::Scope card(composed ? full : full / 2);
      decode(*window, most);
      expect(composed || simulated_card::refusals > 0, tag + ": a refused allocation");
    }
    expect(output == expected && window->chunk_shots() < most, tag);
    decode(*window, most);
    expect(output == expected && window->chunk_shots() == most, tag + ", with room again");
    if (composed) continue;
    {
      const NativeFailure failure(0);
      expect(runs_out([&] { window->start_stream(4); }), "a stream that is refused");
    }
    window->start_stream(4);
    window->stream_push_round(window->stream_next_round(), Row(4 * window->stream_next_rows().size()));
    window->stream_close();
  }
}

// Windows of three different sector decoders each, over one problem of rare faults and sparse syndromes, which launches windows
// ahead.
struct SectorWindows {
  static constexpr int rounds = 8;
  static constexpr size_t chunk = 512, windows = 3;
  const Rounds problem{rounds};
  const PCM& h = problem.h;
  const PCM logical = pcm_where(5, h.bit_count, [](int observable, int bit) { return bit % 5 == observable; });
  const std::shared_ptr<WindowPlan> plan = std::make_shared<WindowPlan>(h, problem.times, rounds, 4, 2);
  Row targets = Row((chunk + 3) * size_t(h.check_count));
  std::vector<std::unique_ptr<gpu::SectorDecoder>> owners;
  using Window = gpu::SlidingWindowDecoder<float>;
  using Inners = std::vector<gpu::SectorDecoder*>;
  SectorWindows() {
    for (size_t i = 0; i < targets.size(); ++i) targets[i] = (i * 2654435761U >> 9) % 23 == 0;
    // A window answers a shot of zeros without a launch.
    for (size_t shot = 0; shot < chunk + 3; ++shot) targets[shot * size_t(h.check_count) + shot % 2] = 1;
  }
  Inners inners() {
    Inners borrowed;
    for (const auto& slice : window_detail::slices(*plan)) {
      SectorModelInput input;
      input.detector_count = slice.pcm.check_count;
      input.parent_det_ptr = input.parent_obs_ptr = {0};
      for (int row : slice.rows) input.detector_sector.push_back(std::uint8_t(row & 1));
      for (int c = 0; c < slice.pcm.bit_count; ++c) {
        input.probabilities.push_back(.002 + .0005 * (c % 5));
        input.parent_det_ind.insert(input.parent_det_ind.end(), slice.pcm.csc_ind.begin() + slice.pcm.csc_ptr[size_t(c)], slice.pcm.csc_ind.begin() + slice.pcm.csc_ptr[size_t(c) + 1]);
        input.parent_det_ptr.push_back(int(input.parent_det_ind.size()));
        input.parent_obs_ptr.push_back(0);
      }
      SectorOptions<float> o;
      o.paths = 8;
      o.repair = SectorRepair::SectorLsd;
      o.path_exchanges.resize(8);
      for (size_t path = 1; path < 8; path += 2) o.path_exchanges[path].policy = SectorPriorPolicy::HardReweight;
      gpu::SectorExecution execution;
      execution.chunk_shots = chunk;
      owners.push_back(std::make_unique<gpu::SectorDecoder>(std::make_shared<SectorModel>(input), o, execution));
      borrowed.push_back(owners.back().get());
    }
    require(borrowed.size() == windows && borrowed[0] != borrowed[1] && borrowed[1] != borrowed[2], "three different sector decoders");
    return borrowed;
  }
  std::unique_ptr<Window> window(const Inners& borrowed) { return std::make_unique<Window>(plan, borrowed, &logical); }
  Row rows(Window& w, size_t shots, size_t first = 0, bool observables = true) {
    Row output(shots * size_t(observables ? logical.check_count : h.bit_count));
    w.decode_batch(std::span(targets).subspan(first * size_t(h.check_count), shots * size_t(h.check_count)), shots, output, observables, false);
    return output;
  }
  // The rows of an inner decoder that is used by itself, on its own part of the targets.
  Row alone(gpu::SectorDecoder& inner, size_t shots) {
    Row output(shots * size_t(inner.model().input_parent_count()));
    inner.decode_batch(std::span(targets).first(shots * size_t(inner.model().detector_count())), shots, output);
    return output;
  }
  // A stream of a whole chunk; `between` runs after each round.
  template <class Between> Row stream(Window& w, Between&& between) {
    const auto checks = size_t(h.check_count), bits = size_t(h.bit_count);
    Row corrections(chunk * bits);
    w.start_stream(chunk);
    while (w.stream_next_round() >= 0) {
      const int round = w.stream_next_round();
      const auto detectors = w.stream_next_rows();
      Row values;
      for (size_t shot = 0; shot < chunk; ++shot) for (int row : detectors) values.push_back(targets[shot * checks + size_t(row)]);
      w.stream_push_round(round, values);
      between(round);
      while (w.stream_decode_ready()) {
        const auto& commit = w.stream_pending();
        const size_t width = commit.columns.size();
        for (size_t shot = 0; shot < chunk; ++shot) for (size_t k = 0; k < width; ++k) corrections[shot * bits + size_t(commit.columns[k])] = commit.corrections[shot * width + k];
        w.stream_acknowledge();
      }
    }
    w.stream_close();
    return corrections;
  }
};
// A card whose allowance, half of its bytes, is two thirds of what a window and its inners take with scratch of their own: the
// inners take it from one region, one after another, and the chunk stays. Whoever else uses an inner has the region given back
// first. Every row is that of a window with room.
void run_sector_sharing(bool) {
  SectorWindows s;
  using Window = SectorWindows::Window;
  constexpr size_t chunk = SectorWindows::chunk;
  const auto expect_region = [](bool held, const char* when) { expect(!gpu::arena_detail::regions().empty() == held, text(when, held ? ": no region" : ": a region")); };
  const auto roomy = s.window(s.inners());
  const size_t full = roomy->composed_chunk_record().growth, card = 4 * full / 3;
  const Row expected = s.rows(*roomy, chunk + 3, 0, false), predicted = s.rows(*roomy, chunk + 3), streamed(expected.begin(), expected.begin() + std::ptrdiff_t(chunk * size_t(s.h.bit_count)));
  Rows single;
  for (const auto& owner : s.owners) single.push_back(s.alone(*owner, chunk));
  expect_equal(roomy->chunk_shots(), chunk, "a window with room");
  expect_region(false, "a window with room");
  const auto batch = [&](Window& w, const char* when) { expect(s.rows(w, chunk + 3) == predicted, text(when, ": a batch")); };
  const auto singles = [&](Window& w, const char* when) {
    const size_t before = w.graph_launches();
    for (size_t shot = 0; shot < 16; ++shot) expect(s.rows(w, 1, shot) == cut(predicted, shot, 5), text(when, ": shot ", shot, " alone"));
    expect(w.graph_launches() > before + 24, text(when, ": windows ahead of single shots"));
  };
  const auto held = [](const SectorWindows::Inners& inners) {
    size_t bytes = 0;
    for (const auto* inner : inners) bytes += inner->device_workspace_bytes();
    return bytes;
  };
  {
    const char* when = "a window alone";
    const auto inners = s.inners();
    const size_t empty = held(inners);
    {
      const simulated_card::Scope scope(card);
      const auto w = s.window(inners);
      for (int turn = 0; turn < 2; ++turn) {
        expect(s.rows(*w, chunk + 3, 0, false) == expected, text(when, ": corrections"));
        expect_region(true, when);
        expect(w->device_workspace_bytes() <= empty + 2 * full / 3, text(when, ": the region counts once"));
        batch(*w, when), singles(*w, when);
        expect_region(false, "windows ahead");
        expect(s.rows(*w, 5) == Row(predicted.begin(), predicted.begin() + 25), text(when, ": five shots"));
      }
      expect(s.stream(*w, [&](int) { expect_region(true, "a stream"); }) == streamed, text(when, ": a stream"));
      expect(!simulated_card::refusals && w->chunk_shots() == chunk, text(when, ": its chunk"));
    }
    expect_equal(held(inners), empty, "the inners of a window that has gone");
    expect_region(false, "a window that has gone");
  }
  {
    // Two windows over the same inners: each inner keeps scratch of its own, until the first window is alone again and trimmed.
    const char* when = "two windows";
    const auto inners = s.inners();
    const simulated_card::Scope scope(card);
    const auto first = s.window(inners);
    batch(*first, "before a second window");
    expect_region(true, "before a second window");
    auto second = s.window(inners);
    expect_region(false, "a second window");
    for (int turn = 0; turn < 3; ++turn) {
      singles(*second, when), batch(*first, when);
      expect_region(false, when);
      singles(*second, when), batch(*second, when), singles(*first, when);
    }
    second.reset();
    first->trim();
    batch(*first, "alone again");
    expect_region(true, "alone again");
    expect_equal(first->chunk_shots(), chunk, "alone again");
    first->trim();
    expect_region(false, "trimmed");
    batch(*first, "trimmed");
  }
  {
    // An inner used by itself, in turn, and two of them by two threads at once, off the simulated card, which is one thread's.
    const char* when = "an inner by itself";
    const auto inners = s.inners();
    std::unique_ptr<Window> w;
    {
      const simulated_card::Scope scope(card);
      w = s.window(inners);
      for (size_t i = 0; i < s.windows; ++i) {
        batch(*w, when);
        expect_region(true, when);
        expect(s.alone(*inners[i], chunk) == single[i], text(when, ": its rows"));
        expect_region(false, "after an inner by itself");
      }
      batch(*w, when);
      expect_region(true, when);
    }
    for (int turn = 0; turn < 8; ++turn) {
      Row got[2];
      std::string error[2];
      {
        std::vector<std::jthread> threads;
        for (size_t i : {0, 1}) threads.emplace_back([&, i] { error[i] = refusal([&] { for (int call = 0; call < 4; ++call) got[i] = s.alone(*inners[i], chunk); }); });
      }
      expect(got[0] == single[0] && got[1] == single[1], text("two inners at once: ", error[0], error[1]));
      batch(*w, "after two inners at once");
    }
  }
  {
    const char* when = "between the rounds of a stream";
    const auto inners = s.inners();
    const simulated_card::Scope scope(card);
    const auto w = s.window(inners);
    std::unique_ptr<Window> other;
    expect(s.stream(*w, [&](int round) {
      expect_region(true, when);
      simulated_card::limit = 2 * card;  // room for what the others take beside the region
      const size_t i = size_t(round) % s.windows;
      const Row few = s.alone(*inners[i], 64);
      expect(std::equal(few.begin(), few.end(), single[i].begin()), text(when, ": an inner"));
      if (round == 3) other = s.window(inners);
      if (other) singles(*other, when);
      if (round == 5) other.reset();
    }) == streamed, text(when, ": the stream"));
  }
  {
    const char* when = "a window that goes while another streams";
    const auto inners = s.inners();
    const simulated_card::Scope scope(card);
    auto w = s.window(inners);
    batch(*w, when);
    const auto other = s.window(inners);
    simulated_card::limit = 4 * card;  // the second window's own scratch beside the first one's buffers
    expect(s.stream(*other, [&](int round) { if (round == 4) w.reset(); }) == streamed, when);
    batch(*other, when);
  }
  {
    // The region is refused: a stream's start leaves nothing, and a batch takes a smaller chunk until the memory is back.
    const char* when = "a refused region";
    const auto inners = s.inners();
    const size_t empty = held(inners);
    const simulated_card::Scope scope(card);
    const auto w = s.window(inners);
    batch(*w, when), singles(*w, when);
    simulated_card::limit = simulated_card::used + full / 8;
    expect(runs_out([&] { w->start_stream(chunk); }) && simulated_card::refusals, text(when, ": a stream"));
    expect_region(false, when);
    expect_equal(held(inners), empty, when);
    batch(*w, when);
    expect(w->chunk_shots() < chunk, text(when, ": the chunk"));
    simulated_card::limit = card;
    w->trim();
    batch(*w, "a region again");
    expect_region(true, "a region again");
    expect_equal(w->chunk_shots(), chunk, "a region again");
    // A forked child has no device: its calls raise on every route that would touch the region, and the parent goes on.
    std::cout.flush();
    const pid_t child = fork();
    if (!child) {
      alarm(60);
      const int raised = !refusal([&] { s.rows(*w, chunk); }).empty() + !refusal([&] { s.rows(*w, 1); }).empty() + !refusal([&] { s.alone(*inners[1], chunk); }).empty();
      _exit(raised == 3 ? 0 : 10 + raised);
    }
    int status = -1;
    expect(child > 0 && waitpid(child, &status, 0) == child && WIFEXITED(status) && !WEXITSTATUS(status), text("the calls of a forked child, status ", status));
    batch(*w, "the parent of a child"), singles(*w, "the parent of a child");
  }
  expect_region(false, "after all windows");
}

constexpr Run runs[] = {
    {"buffers", [](bool) { run_buffer_plan(), run_buffer_watch(); }},
    {"pipelines", run_pipelines},
    {"stage-one-rollback", run_stage_rollback},
    {"sector-sharing", run_sector_sharing},
    {"oom", [](bool) { run_native_failures(), run_window_recovery(); }},
};

}  // namespace

int main(int argc, char** argv) { return make_run(runs, argc, argv); }
