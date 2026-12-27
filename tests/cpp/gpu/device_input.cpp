// Calls whose syndromes and output lie in device memory. They publish what the same calls from the host do, for direct decoders,
// cohorts and repairs, over buffers that grow; a syndrome entry above 1 is refused; a call that runs out of memory leaves a decoder
// that works; and a window that borrows the decoder captures its graph again when the decoder's memory has moved.
#include "cpu_twin.hpp"

#include "ldpc/decoders/core/gpu/allocation_audit.hpp"
#include "ldpc/decoders/window/gpu/window_decoder.hpp"

#include <memory>
#include <new>

using namespace ldpc;
using namespace ldpc_test;

namespace {

// The syndromes of a call, written on one stream, and its output, read on another.
struct Resident {
  gpu::Stream producer, consumer;
  gpu::Buffer<uint8_t> input, output;
  Row rows;
  size_t checks;
  Resident(const Row& syndromes, const PCM& h, size_t width) : rows(syndromes), checks(size_t(h.check_count)) {
    restore();
    output.reserve(rows.size() / checks * width);
  }
  void restore() { input.upload(rows.data(), rows.size(), producer); }
  // Pageable memory: the copy can still run when the call returns, so the producer's stream goes with the view.
  void poke(size_t entry, uint8_t value) {
    gpu::check(cudaMemcpyAsync(input.data() + entry, &value, 1, cudaMemcpyHostToDevice, producer), "an entry of the input");
    producer.synchronize();
  }
  static gpu::DeviceByteView view(const uint8_t* data, size_t bytes, cudaStream_t ready) {
    return {reinterpret_cast<uintptr_t>(data), bytes, reinterpret_cast<uintptr_t>(ready)};
  }
  gpu::DeviceByteView in(size_t shots) { return view(input.data(), shots * checks, producer); }
  gpu::DeviceByteView out(size_t bytes) { return view(output.data(), bytes, consumer); }
  template <class T> Row decode(gpu::Pipeline<T>& device, size_t shots, bool want_logical = false, bool deferred = false) {
    Row got(shots * size_t(want_logical ? device.logical_count() : device.bit_count()));
    device.batch_decode_device_into(in(shots), out(got.size()), shots, want_logical, deferred);
    output.download(got.data(), got.size(), consumer);
    consumer.synchronize();
    return got;
  }
};

template <class T> struct Code {
  const PCM h{3, 4, {0, 2, 4, 6}, {0, 1, 1, 2, 2, 3}}, logical{2, 4, {0, 2, 4}, {0, 2, 1, 3}};
  const std::vector<T> priors{T(-.2), T(1.1), T(2.3), T(.7)};
  static Row input(size_t shots) {
    Row out(shots * 3);
    for (size_t i = 0; i < out.size(); ++i) out[i] = ((i * 7) ^ (i / 3)) & 1;
    return out;
  }
};

// Calls that grow, shrink, change the output and come from the host between two from the device; the last of three waits with the
// check of its input. Graphs are captured for single shots alone, once.
template <class T> void run_calls(bool bounded) {
  const Code<T> code;
  Resident memory(code.input(33), code.h, 4);
  for (int bits : stores<T>()) for (bool graph : {false, true}) for (auto repair : {gpu::Repair::None, gpu::Repair::Lsd, gpu::Repair::Osd})
    for (int kind : {0, 1, 2}) for (bool posteriors : {false, true}) {  // a direct decoder, a cohort, a repair alone
      if ((kind == 2 && (repair == gpu::Repair::None || bits)) || (bounded && (posteriors || kind == 2))) continue;
      auto o = cohort<T>(kind == 1 ? Members{{kHorizontal, {0, 1, 2}}, {kHorizontal, {2, 1, 0}}} : Members{}, 2, 1, bits, bits == 8 ? 2 : 6);
      o.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
      o.gpu.use_cuda_graph = graph;
      o.gpu.chunk_shots = 33;
      o.repair = repair;
      o.collect_posteriors = posteriors;
      o.standalone = kind == 2;
      gpu::Pipeline<T> reference(code.h, code.priors, o, &code.logical), device(code.h, code.priors, o, &code.logical);
      const auto tag = text("device memory, bits ", bits, " graph ", graph, " repair ", int(repair), " kind ", kind, " posteriors ", posteriors);
      for (size_t shots : {1, 7, 33, 1, 7}) for (bool want_logical : {false, true}) {
        const Row input = first(memory.rows, shots * 3);
        Row want(shots * (want_logical ? 2 : 4));
        reference.batch_decode_flat(input, shots, want, want_logical, false);
        for (int turn = 0; turn < 3; ++turn) {
          if (turn == 1) expect_same_call(reference, {&device}, input, shots, want_logical, tag + ", from the host");
          const auto captures = device.graph_captures(), launches = device.graph_launches();
          expect(memory.decode(device, shots, want_logical, turn == 2) == want, text(tag, ": the output of ", shots, " shots"));
          expect_equal(device.graph_captures() - captures + device.graph_launches() - launches, size_t(graph && shots == 1), tag + ": captures and replays");
          expect_same_state(device, reference, tag);
        }
      }
      const auto bytes = device.device_workspace_bytes(), pinned = device.pinned_workspace_bytes();
      for (int value : {2, 255}) {
        memory.poke(0, uint8_t(value));
        for (bool deferred : {false, true}) expect_refusal([&] { memory.decode(device, 1, false, deferred); }, "binary", tag);
      }
      memory.restore();
      (void)memory.decode(device, 1);
      expect(device.device_workspace_bytes() == bytes && device.pinned_workspace_bytes() == pinned, tag + ": memory after a refusal");
      expect_refusal([&] { device.batch_decode_device_into(memory.in(1), memory.view(memory.input.data(), 4, nullptr), 1); }, "overlap", tag);
      expect_refusal([&] { device.batch_decode_device_into(memory.in(2), memory.out(4), 1); }, "shape", tag);
      expect_refusal([&] { device.batch_decode_device_into(memory.view(memory.rows.data(), 3, nullptr), memory.out(4), 1); }, "device", tag);
      device.batch_decode_device_into({}, {}, 0);
      expect(device.iterations().empty() && device.posteriors().empty() && !device.repair_invocations(), tag + ": a call without shots");
    }
}

// Numbers of shots about the ends of the staging memory, whose last entry is checked too.
void run_sizes(bool bounded) {
  const PCM h(1, 1, {0, 1}, {0});
  Row input(4097);
  for (size_t i = 0; i < input.size(); ++i) input[i] = i & 1;
  Resident memory(input, h, 1);
  for (bool graph : {false, true}) {
    auto o = cohort<float>({}, 1);
    o.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
    o.gpu.chunk_shots = 4097;
    o.gpu.use_cuda_graph = graph;
    o.collect_posteriors = false;
    gpu::Pipeline<float> device(h, {1.F}, o);
    for (size_t shots : bounded ? std::vector<size_t>{372, 4097} : std::vector<size_t>{371, 372, 4095, 4096, 4097, 1}) {
      for (int turn = 0; turn < 2; ++turn) expect(memory.decode(device, shots) == first(input, shots), text(shots, " shots of one bit"));
      memory.poke(shots - 1, 255);
      for (bool deferred : {false, true}) expect_refusal([&] { memory.decode(device, shots, false, deferred); }, "binary", text(shots, " shots of one bit"));
      memory.restore();
    }
  }
}

// Each allocation of a call that grows from one shot to 4,097 fails once: the call raises, the next one publishes the rows of the
// host's, a third allocates nothing, and all memory is given back.
void run_failed_growth(bool bounded) {
  const Code<float> code;
  Resident memory(code.input(4097), code.h, 4);
  for (auto repair : {gpu::Repair::Lsd, gpu::Repair::Osd}) {
    auto o = cohort<float>({}, 1);
    o.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
    o.gpu.chunk_shots = 4097;
    o.repair = repair;
    gpu::Pipeline<float> reference(code.h, code.priors, o);
    Row want(4097 * 4);
    reference.batch_decode_flat(memory.rows, 4097, want, false, false);
    const auto warm = [&] {
      auto device = std::make_unique<gpu::Pipeline<float>>(code.h, code.priors, o);
      (void)memory.decode(*device, 1);
      return device;
    };
    size_t attempts = 0;
    {
      const auto device = warm();
      const gpu::AllocationAudit audit;
      (void)memory.decode(*device, 4097);
      attempts = audit.attempts;
    }
    for (size_t failing = 0; failing < attempts; ++failing) {
      if (bounded && failing && failing != attempts / 2 && failing + 1 != attempts) continue;
      const auto tag = text("allocation ", failing, " of ", attempts, " fails, repair ", int(repair));
      auto device = warm();
      const gpu::AllocationAudit audit(failing);
      bool raised = false;
      try { (void)memory.decode(*device, 4097); } catch (const std::bad_alloc&) { raised = true; }
      expect(raised, tag);
      expect(memory.decode(*device, 4097) == want, tag + ": the next call");
      expect_same_state(*device, reference, tag);
      const auto allocations = audit.allocations;
      (void)memory.decode(*device, 4097);
      expect(audit.allocations == allocations, tag + ": a warm call");
      device.reset();
      expect(!audit.live_bytes && audit.allocations == audit.frees && !audit.free_errors, tag + ": memory given back");
    }
  }
}

// A window that borrows the decoder replays its captured graph until a call to the decoder itself moves memory that the graph
// names, also where that call fails half way. `Cohort`: 16 members, whose call of 32 shots takes the member loop and whose call of
// 128 takes member refill. The direct decoders keep a readiness of their own, which a reserve that fails late must not set.
void run_borrowed_decoders(bool) {
  const Code<float> code;
  Resident memory(code.input(128), code.h, 4);
  const WindowPlan plan(code.h, {0, 0, 0}, 1, 1, 1);
  enum { Cohort, FailingCohort, Direct, OneMember };
  for (int kind : {Cohort, FailingCohort, Direct, OneMember}) {
    const bool cohort_of_16 = kind <= FailingCohort;
    auto o = cohort<float>(Members(cohort_of_16 ? 16 : 1, member(code.h, false)), cohort_of_16 ? 33 : 2);
    o.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
    o.gpu.chunk_shots = 128;
    o.gpu.cooperative_threads = 128;
    o.gpu.member_refill_slots = cohort_of_16 ? 512 : 0;
    o.collect_posteriors = false;
    const auto tag = text("a borrowed decoder, kind ", kind);
    Twin<float> twin(code.h, code.priors, o, &code.logical);
    if (kind == Direct) o.members.clear();
    const size_t few = cohort_of_16 ? 32 : 1;
    const Row some = first(memory.rows, few * 3);
    auto device = std::make_unique<gpu::Pipeline<float>>(code.h, code.priors, o, &code.logical);
    if (cohort_of_16)
      require(route(*device, 32) == "independent-members" && route(*device, 128) == "member-refill", tag + ": the routes of 32 and 128 shots");
    const auto fail_at = [&](size_t allocation) {
      const gpu::AllocationAudit audit(allocation);
      bool raised = false;
      try { (void)memory.decode(*device, 128); } catch (const std::bad_alloc&) { raised = true; }
      expect(raised && audit.attempts == allocation + 1 && audit.allocations == allocation, text(tag, ": allocation ", allocation, " fails"));
    };
    if (!cohort_of_16) {
      size_t attempts = 0;
      {
        gpu::Pipeline<float> other(code.h, code.priors, o, &code.logical);
        const gpu::AllocationAudit audit;
        (void)memory.decode(other, 128);
        attempts = audit.attempts;
      }
      require(attempts > 1, tag + ": a call of 128 shots allocates more than once");
      fail_at(attempts - 1);
    }
    (void)memory.decode(*device, few);
    auto window = std::make_unique<gpu::SlidingWindowDecoder<float>>(plan, std::vector<gpu::Pipeline<float>*>{device.get()}, &code.logical, cohort_of_16 ? 32 : 128);
    Row observables(few * 2);
    window->batch_decode_flat(some, few, observables, true, false);
    if (cohort_of_16) expect_equal(window->graph_captures(), size_t{1}, tag + ": captures of the first call");
    const auto generation = device->workspace_generation(), bytes = device->device_workspace_bytes();
    if (kind == FailingCohort) {
      // The first of the planes has moved when the second fails.
      fail_at(1);
      expect(device->workspace_generation() > generation, tag + ": the generation after a failure");
    }
    const Row all = memory.decode(*device, 128);
    twin.compare(*device, memory.rows, all, false, tag);
    expect(device->workspace_generation() > generation, tag + ": the generation after a growth");
    // The failed call of a direct decoder keeps the memory that it had taken.
    if (cohort_of_16) expect(device->device_workspace_bytes() > bytes, tag + ": the memory after a growth");
    const Row want = syndromes_of(code.logical, all);
    const auto captures = window->graph_captures();
    window->batch_decode_flat(some, few, observables, true, false);
    if (cohort_of_16) expect_equal(window->graph_captures(), captures + 1, tag + ": captures after a growth");
    expect(observables == first(want, few * 2), tag + ": the output after a growth");
    (void)memory.decode(*device, 128);
    if (!cohort_of_16) {
      Row wide(256);
      window->batch_decode_flat(memory.rows, 128, wide, true, false);
      expect(wide == want, tag + ": a wide window");
      window->batch_decode_flat(some, few, observables, true, false);
    }
    const gpu::AllocationAudit audit;
    const auto before = window->graph_captures(), settled = device->workspace_generation();
    for (int turn = 0; turn < 2; ++turn) {
      expect(memory.decode(*device, 128) == all && memory.decode(*device, few) == first(all, few * 4), tag + ": warm calls");
      window->batch_decode_flat(some, few, observables, true, false);
      expect(observables == first(want, few * 2), tag + ": a warm window");
    }
    expect(!audit.allocations && window->graph_captures() == before && device->workspace_generation() == settled, tag + ": warm calls allocate and capture nothing");
    window.reset(), device.reset();
    expect(!audit.free_errors, tag + ": memory given back");
  }
}

}  // namespace

int main(int argc, char** argv) {
  static constexpr Run runs[] = {
      {"payloads", [](bool bounded) { run_calls<float>(bounded), run_calls<double>(bounded), run_sizes(bounded), run_failed_growth(bounded); }},
      {"borrowed", run_borrowed_decoders},
  };
  return make_run(runs, argc, argv);
}
