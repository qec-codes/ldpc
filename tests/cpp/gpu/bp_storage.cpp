// The memory of a direct decoder on CUDA: a call whose buffers are the caller's publishes what a host call does and allocates none of
// them; decoders that share one model; the bytes of a model and of the scratch; and zero syndromes under priors below zero, which
// need rounds.
#include "cpu_twin.hpp"

#include "ldpc/decoders/core/gpu/allocation_audit.hpp"

#include <memory>

using namespace ldpc;
using namespace ldpc_test;

namespace {

bool serial(BpSchedule schedule) { return schedule == BpSchedule::SerialHorizontalCheckwise || schedule == BpSchedule::SerialVerticalBitwise; }

// Seventeen shots in chunks of seven over the caller's buffers, launched and from a captured graph, before the decoder's first host
// call and after it. The decoder keeps one chunk of input and output less than one that has decoded from the host.
template <class T> void run_caller_memory(const PCM& h, const BpOptions<T>& o, GpuOptions g) {
  constexpr size_t shots = 17;
  const size_t m = size_t(h.check_count), n = size_t(h.bit_count);
  g.chunk_shots = 7;
  std::vector<T> priors(n, T(2));
  if (n) priors[0] = T(-3);
  if (n > 1) priors[1] = -T(0);
  Row input(shots * m), want(shots * n), output(shots * n);
  for (size_t i = 0; i < input.size(); ++i) input[i] = (i * 13 + i / 3) % 5 == 0;
  const auto tag = text("the caller's memory, ", m, " x ", n, ", schedule ", int(o.schedule), " update ", int(o.check_update), " budget ", o.max_iterations,
                        " layered ", o.layered, " bits ", g.message_bits, " F ", g.fractional_bits);
  const gpu::AllocationAudit audit;
  {
    gpu::Stream stream;
    gpu::Buffer<uint8_t> targets, corrections, converged;
    gpu::Buffer<int> iterations;
    gpu::Buffer<T> posteriors;
    targets.reserve(std::max(input.size(), size_t{1})), corrections.reserve(std::max(output.size(), size_t{1}));
    posteriors.reserve(std::max(output.size(), size_t{1})), converged.reserve(shots), iterations.reserve(shots);
    targets.upload(input.data(), input.size(), stream);
    stream.synchronize();
    BpDecoderGpu<T> reference(h, priors, o, g), device(h, priors, o, g);
    reference.batch_decode_flat(input, shots, want);
    const auto launch = [&](size_t count) {
      device.decode_device(targets.data(), corrections.data(), posteriors.data(), converged.data(), iterations.data(), count, static_cast<cudaStream_t>(stream));
    };
    const auto expect_rows = [&](size_t count) {
      Row bits(count * n), done(count);
      std::vector<T> soft(count * n);
      std::vector<int> rounds(count);
      corrections.download(bits.data(), bits.size(), stream), posteriors.download(soft.data(), soft.size(), stream);
      converged.download(done.data(), count, stream), iterations.download(rounds.data(), count, stream);
      stream.synchronize();
      expect(std::equal(bits.begin(), bits.end(), want.begin()) && std::equal(done.begin(), done.end(), reference.batch_converged().begin()) &&
                 std::equal(rounds.begin(), rounds.end(), reference.batch_iterations().begin()), tag + ": corrections, convergence, rounds");
      expect(same_bits(std::span<const T>(soft), std::span<const T>(reference.batch_posteriors()).first(soft.size())), tag + ": posteriors");
    };
    launch(0);
    for (size_t count : {size_t{1}, shots}) {
      launch(count);
      expect_rows(count);
      const auto allocations = audit.allocations;
      Capture capture(stream, [&] { launch(count); });
      for (int turn = 0; turn < 2; ++turn) capture.launch(), expect_rows(count);
      expect(audit.allocations == allocations, tag + ": a warm call allocates nothing");
      if (count != shots) continue;  // the graph of one shot is gone before the memory grows, the other is held over the host calls
      expect_equal(device.device_workspace_bytes() + g.chunk_shots * (n * (sizeof(T) + 1) + m + sizeof(int) + 1), reference.device_workspace_bytes(), tag + ": scratch");
      device.batch_decode_flat(input, shots, output);
      expect(output == want && device.batch_posteriors() == reference.batch_posteriors(), tag + ": the first host call");
      expect_equal(device.device_workspace_bytes(), reference.device_workspace_bytes(), tag + ": scratch after a host call");
      const auto settled = audit.allocations;
      device.batch_decode_flat(std::span(input).first(m), 1, std::span(output).first(n));
      launch(1), expect_rows(1);
      capture.launch(), expect_rows(shots);
      expect(audit.allocations == settled, tag + ": warm calls of both kinds allocate nothing");
    }
  }
  expect(!audit.live_bytes && audit.allocations == audit.frees && !audit.free_errors, tag + ": memory given back");
}
template <class T> void run_caller_memories(bool bounded) {
  const PCM code(5, 9, {0, 3, 6, 9, 12, 15}, {0, 1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 8, 0, 4, 8});
  std::vector<std::pair<int, int>> formats{{0, 0}};
  if (std::is_same_v<T, float>)
    for (const auto& format : bounded ? std::vector<std::pair<int, int>>{{8, 0}, {8, 6}, {16, 6}} : std::vector<std::pair<int, int>>{{8, 0}, {8, 1}, {8, 3}, {8, 6}, {16, 5}, {16, 6}, {16, 8}})
      formats.push_back(format);
  for (const auto& [bits, fraction] : formats)
    for (auto schedule : {BpSchedule::Flooding, BpSchedule::SingleScanFlooding, BpSchedule::SerialHorizontalCheckwise, BpSchedule::SerialVerticalBitwise})
      for (auto update : {BpCheckUpdate::MinSum, BpCheckUpdate::ProductSum, BpCheckUpdate::ProductSumProbabilityRatios}) for (bool layered : {false, true}) for (int budget : {0, 3}) {
        if (serial(schedule) ? update == BpCheckUpdate::ProductSumProbabilityRatios : bits || layered) continue;
        if (bits && update != BpCheckUpdate::MinSum) continue;
        BpOptions<T> o;
        o.schedule = schedule, o.check_update = update, o.layered = layered, o.max_iterations = budget;
        GpuOptions g;
        g.message_bits = bits, g.fractional_bits = fraction, g.allow_approximate_math = update == BpCheckUpdate::ProductSum;
        run_caller_memory(code, o, g);
        // Without rows, bits or both.
        if (layered || update != BpCheckUpdate::MinSum || (bits && fraction != 6)) continue;
        for (const PCM& empty : {PCM(0, 0, {0}, {}), PCM(3, 0, {0, 0, 0, 0}, {}), PCM(0, 4, {0}, {})}) run_caller_memory(empty, o, g);
      }
}

// The rows of a code of one check whose priors are below zero: a zero syndrome takes a round to decide them.
template <class T> struct Negative {
  PCM h{1, 3, {0, 2}, {0, 1}};
  const std::vector<T> priors{T(-2), T(-2), T(-3)};
  const Row zero{0}, ones{1, 1, 1};
  BpOptions<T> o;
  GpuOptions g;
  explicit Negative(int bits) {
    h.ensure_csc();
    o.schedule = BpSchedule::SerialHorizontalCheckwise, o.max_iterations = 3;
    g.message_bits = bits, g.fractional_bits = bits == 8 ? 2 : 6, g.chunk_shots = 3;
  }
};

// The bytes of a model, and what a decoder that shares it has of its own: its order and waves, and the numbers of its min-sum rule.
template <class T> void run_shared_models(int bits) {
  const Negative<T> code(bits);
  const PCM& h = code.h;
  const auto tag = text("a shared model, bits ", bits);
  auto owner = std::make_unique<BpDecoderGpu<T>>(h, code.priors, code.o, code.g);
  const auto model = owner->device_plan();
  expect(!model.allow_zero_syndrome_shortcut && !model.ratios, tag + ": no shortcut under priors below zero, no ratios of a min-sum");
  // The matrix, the priors with their codes, and in float32 and the integer stores a word with the parity of the priors.
  const size_t indices = h.csr_ptr.size() + h.csr_ind.size() + h.csc_ptr.size() + h.csc_ind.size() + h.csc_edge.size();
  expect_equal(owner->device_model_bytes(), indices * sizeof(int) + 3 * (sizeof(T) + size_t(bits / 8)) + (bits || std::is_same_v<T, float> ? sizeof(unsigned) : 0), tag + ": bytes");
  expect(owner->decode(code.zero) == code.ones && owner->last_syndrome_satisfied && owner->iterations_run == 1, tag + ": a zero syndrome");
  auto vertical = code.o;
  vertical.schedule = BpSchedule::SerialVerticalBitwise;
  auto member = owner->shared_member(vertical, {2, 1, 0}, code.g);
  const auto shared = member.device_plan();
  expect(shared.csr_ptr == model.csr_ptr && shared.csr_ind == model.csr_ind && shared.csc_ptr == model.csc_ptr && shared.csc_ind == model.csc_ind && shared.csc_edge == model.csc_edge &&
             shared.prior == model.prior && shared.quantized_prior == model.quantized_prior && shared.quantized_prior_i8 == model.quantized_prior_i8, tag + ": the matrix and the priors are one");
  expect(shared.order != model.order && shared.wave_begin != model.wave_begin && !member.device_workspace_bytes(), tag + ": the order is its own, and no scratch yet");
  auto scaled = vertical;
  scaled.min_sum_normalization = T(.5), scaled.min_sum_offset = T(.25);
  const auto own = BpDecoderGpu<T>(h, code.priors, scaled, code.g).device_plan(), borrowed = owner->shared_member(scaled, {0, 1, 2}, code.g).device_plan();
  expect(borrowed.normalization == own.normalization && borrowed.offset == own.offset && borrowed.quantized_offset == own.quantized_offset && borrowed.quantized_clamp == own.quantized_clamp &&
             borrowed.normalization_q15 == own.normalization_q15 && borrowed.quantized_prior == model.quantized_prior && borrowed.quantized_prior_i8 == model.quantized_prior_i8,
         tag + ": the numbers of a rule are those of a decoder alone");
  auto other = vertical;
  other.check_update = BpCheckUpdate::ProductSum;
  expect(!refusal([&] { (void)owner->shared_member(other, {0, 1, 2}, code.g); }).empty(), tag + ": another check update is refused");
  BpDecoderGpu<T> apart(h, code.priors, code.o, code.g);
  expect(apart.device_plan().csr_ptr != model.csr_ptr, tag + ": decoders made apart share nothing");
  owner.reset();
  expect(member.decode(code.zero) == code.ones && member.last_syndrome_satisfied && apart.decode(code.zero) == code.ones, tag + ": the model outlives its first decoder");

  // After a chunk: the input and output of a shot, its posteriors with their codes, and one message an edge.
  Row output(15);
  apart.batch_decode_flat(Row(5), 5, output);
  const size_t code_bytes = size_t(bits / 8), shot = 5 + 3 * (sizeof(T) + 1 + code_bytes) + 2 * (bits ? code_bytes : sizeof(T)) + 1;
  expect(output == Row(15, 1) && apart.device_workspace_bytes() == 3 * shot + 4 * sizeof(T) + 1, tag + ": scratch");
  if (bits || !std::is_same_v<T, float>) return;
  // Float32 with more than three shots a multiprocessor: a record and two words of signs a row at one warp, where a launch of fewer
  // shots has the messages; four warps keep one message an edge.
  int processors = 0;
  require(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, 0) == cudaSuccess, "the multiprocessors");
  const size_t few = 3 * size_t(processors), many = few + 7, fixed = 5 + 3 * (sizeof(T) + 1) + 1;
  for (int threads : {32, 128}) {
    auto wide = code.g;
    wide.chunk_shots = many, wide.cooperative_threads = threads;
    BpDecoderGpu<T> packed(h, code.priors, code.o, wide);
    Row rows(3 * many);
    packed.batch_decode_flat(Row(many), many, rows);
    const size_t messages = threads == 32 ? many * (sizeof(gpu::BpCheckMessages<T>) + 2 * sizeof(unsigned)) + few * 2 * sizeof(T) : many * 2 * sizeof(T);
    expect(rows == Row(3 * many, 1) && packed.device_workspace_bytes() == many * fixed + messages + 4 * sizeof(T) + 1, text(tag, ": the scratch of ", many, " shots at ", threads, " threads"));
  }
}

// The fraction that a store takes where none is named; a budget of zero, which publishes the priors as their codes say; and the
// shortcut of a zero syndrome, which priors of both zeros still take.
template <class T> void run_priors(int bits) {
  const Negative<T> code(bits);
  const auto tag = text("priors, bits ", bits);
  for (bool vertical : {false, true}) {
    auto g = code.g;
    g.fractional_bits = GpuOptions{}.fractional_bits;
    auto o = code.o;
    o.schedule = schedule_of(vertical);
    expect_equal(BpDecoderGpu<T>(code.h, code.priors, o, g).device_plan().fractional_bits, bits == 16 ? 5 : bits == 8 ? 1 + vertical : 0, tag + ": a fraction that is not named");
  }
  auto none = code.o;
  none.max_iterations = 0;
  BpDecoderGpu<T> idle(code.h, code.priors, none, code.g);
  for (uint8_t syndrome : {0, 1}) {
    expect(idle.decode({syndrome}) == code.ones && !idle.last_syndrome_satisfied && !idle.iterations_run, tag + ": a budget of zero");
    expect(idle.batch_posteriors() == code.priors, tag + ": the priors of a budget of zero");  // each is a code
  }
  BpDecoderGpu<T> zeros(code.h, std::vector<T>{T(0), -T(0), T(3)}, code.o, code.g);
  expect(zeros.device_plan().allow_zero_syndrome_shortcut && zeros.decode(code.zero) == Row(3) && zeros.last_syndrome_satisfied && !zeros.iterations_run, tag + ": the shortcut");
  if (!bits) expect(std::signbit(zeros.decoding_llrs[1]), tag + ": the shortcut keeps the sign of a zero");
}
template <class T> void run_other_priors() {
  BpOptions<T> o;
  o.schedule = BpSchedule::SerialHorizontalCheckwise, o.max_iterations = 2;
  BpDecoderGpu<T> loose(PCM(0, 2, {0}, {}), std::vector<T>{T(-2), T(3)}, o);
  expect(loose.decode({}) == Row{1, 0} && loose.last_syndrome_satisfied && loose.iterations_run == 1, "bits without checks");
  o.schedule = BpSchedule::Flooding, o.check_update = BpCheckUpdate::ProductSumProbabilityRatios;
  const std::vector<T> probabilities{T(.8), T(.8), T(.9)};
  BpDecoderGpu<T> ratios(Negative<T>(0).h, BpChannelInput<T>{&probabilities, nullptr}, o);
  expect(!ratios.device_plan().allow_zero_syndrome_shortcut && ratios.device_plan().ratios, "ratios above one take no shortcut");
  expect(ratios.decode({0}) == Row(3, 1) && ratios.last_syndrome_satisfied && ratios.iterations_run == 1, "a zero syndrome under ratios above one");
}

template <class T> void run(bool bounded) {
  for (int bits : stores<T>()) run_shared_models<T>(bits), run_priors<T>(bits);
  run_other_priors<T>();
  run_caller_memories<T>(bounded);
}

}  // namespace

int main(int argc, char** argv) { return make_run([](bool bounded) { run<float>(bounded), run<double>(bounded); }, argc, argv); }
