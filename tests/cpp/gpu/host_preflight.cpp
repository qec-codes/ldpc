// The host memory that a CUDA batch needs is priced before anything grows, here under a fixed headroom: the posteriors that a decoder
// publishes, and a pipeline's results, pinned transport and warm-up. One byte short, the call raises `std::bad_alloc`, names a batch
// that fits, and writes nothing; that batch, a call at its exact price and the next call publish what they do without a limit.
#include "cpu_twin.hpp"

#include "ldpc/runtime/memory_budget.hpp"

#include <new>

using namespace ldpc;
using namespace ldpc_test;

namespace {

struct Headroom {
  explicit Headroom(size_t bytes) { runtime::set_host_headroom_for_testing(bytes); }
  ~Headroom() { runtime::set_host_headroom_for_testing(runtime::kHostHeadroomFromSnapshot); }
};
template <class Call> void expect_short(Call&& call, const std::string& what, const std::string& tag) {
  std::string message = "accepted";
  try { call(); } catch (const std::bad_alloc& error) { message = error.what(); }
  expect(message.find(what) != std::string::npos, text(tag, ": \"", what, "\", but: ", message));
}

constexpr size_t kShots = 37, kChecks = 12, kBits = 20;
PCM drawn(std::mt19937& rng, int checks, int weight) {
  std::vector<std::vector<int>> columns(kBits);
  for (auto& column : columns)
    while (int(column.size()) < weight)
      if (const int check = int(rng() % unsigned(checks)); std::ranges::count(column, check) == 0) column.push_back(check);
  return pcm_from_columns(checks, columns);
}
struct Batch {
  std::mt19937 rng{7};
  const PCM h = drawn(rng, int(kChecks), 2), logical = drawn(rng, 2, 1);
  Row input;
  Batch() {
    Row errors(kShots * kBits);
    for (auto& bit : errors) bit = rng() % 7 == 0;
    input = syndromes_of(h, errors);
  }
};

// Decoders without a pipeline: `a_shot` bytes a shot.
template <class T, class Make> void run_native(const Batch& batch, Make&& make, size_t a_shot, const std::string& tag) {
  auto reference = make(), device = make();
  Row want(kShots * kBits);
  reference.batch_decode_flat(batch.input, kShots, want);
  const auto expect_batch = [&](size_t shots) {
    Row output(shots * kBits);
    device.batch_decode_flat(first(batch.input, shots * kChecks), shots, output);
    expect(output == first(want, shots * kBits) && device.batch_posteriors() == first(reference.batch_posteriors(), shots * kBits) &&
               device.batch_iterations() == first(reference.batch_iterations(), shots), text(tag, ": ", shots, " shots"));
  };
  const size_t price = kShots * a_shot;
  {
    const Headroom limit(price - 1);
    Row output(kShots * kBits, 77);
    const auto capacity = device.batch_posteriors().capacity();
    expect_short([&] { device.batch_decode_flat(batch.input, kShots, output); },
                 text("more bytes of host memory for 37 shots and the host allows ", price - 1,
                      " (its available memory less the preflight margin); nothing was allocated: decode at most 36 shots a call"), tag);
    expect(output == Row(kShots * kBits, 77) && device.batch_posteriors().capacity() == capacity, tag + ": a refused call writes nothing");
    expect_batch(kShots - 1);
  }
  const Headroom exact(price);
  expect_batch(kShots);
}

template <class T> void run() {
  const Batch batch;
  const std::vector<T> priors(kBits, T(2.2));
  auto o = cohort<T>({member(batch.h, false), member(batch.h, false, 5)}, 5);
  o.gpu.chunk_shots = 8;
  o.gpu.use_cuda_graph = false;
  run_native<T>(batch, [&] { return BpDecoderGpu<T>(batch.h, priors, o.bp, o.gpu); }, kBits * sizeof(T) + sizeof(int) + 1, "a direct decoder");
  run_native<T>(batch, [&] {
    return SerialScheduleEnsembleGpu<T>(batch.h, priors, o.members, o.bp, 1, o.gpu, o.score_arithmetic, {}, {}, o.convergence_check, 0, SerialEnsembleFailureAggregate::FirstTwo, o.member_cutoff);
  }, kBits * sizeof(T) + 1 + 2 * sizeof(int), "a cohort");

  o.members.clear();
  o.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
  o.gpu.stream_chunks = true;
  for (bool posteriors : {false, true}) {
    o.collect_posteriors = posteriors;
    const auto tag = text("a pipeline, posteriors ", posteriors);
    const auto make = [&] { return gpu::Pipeline<T>(batch.h, priors, o, &batch.logical); };
    auto reference = make();
    Row want(kShots * kBits);
    reference.batch_decode_flat(batch.input, kShots, want, false, false);
    const auto expect_whole = [&](gpu::Pipeline<T>& device, const char* what) {
      Row output(kShots * kBits);
      device.batch_decode_flat(batch.input, kShots, output, false, false);
      expect(output == want && device.posteriors() == reference.posteriors(), text(tag, ": ", what));
    };
    const size_t a_shot = (posteriors ? kBits * sizeof(T) : 0) + 2 + 2 * sizeof(int);
    {
      auto device = make();
      const size_t pinned = device.pinned_workspace_bytes();
      Row output(kShots * kBits, 77);
      {
        const Headroom limit(kShots * a_shot - 1);
        expect_short([&] { device.batch_decode_flat(batch.input, kShots, output, false, false); },
                     text("host publication (status, iterations, selected members and any posteriors) needs ", kShots * a_shot, " more bytes"), tag);
      }
      expect(output == Row(kShots * kBits, 77) && device.pinned_workspace_bytes() == pinned, tag + ": a refused call writes nothing");
      expect_whole(device, "after a refused publication");
    }
    if (posteriors) continue;
    {
      // The pinned transport of a chunk of eight is a byte too large: the call halves its chunk.
      const size_t pinned = reference.pinned_workspace_bytes();
      auto device = make();
      const Headroom limit(pinned - 1);
      expect_whole(device, "a chunk that is halved");
      expect(device.pinned_workspace_bytes() < pinned, tag + ": the pinned memory of a chunk that is halved");
    }
    {
      auto device = make();
      Row output(kBits);
      {
        const Headroom limit(a_shot);
        expect_short([&] { device.batch_decode_flat(first(batch.input, kChecks), 1, output, false, false); }, "this CUDA call's pinned transport needs", tag);
      }
      expect_whole(device, "after a refused transport");
    }
    {
      auto device = make();
      {
        const Headroom limit(kShots * (kChecks + kBits) - 1);
        expect_short([&] { device.warm(kShots, false); }, text("this CUDA warm-up's zero syndromes and outputs needs ", kShots * (kChecks + kBits)), tag);
      }
      device.warm(kShots, false);
      expect_whole(device, "after a refused warm-up");
    }
  }
}

}  // namespace

int main(int argc, char** argv) { return make_run([](bool) { run<float>(), run<double>(); }, argc, argv); }
