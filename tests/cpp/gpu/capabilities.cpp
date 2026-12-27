// What a CUDA decoder admits: each pair of a schedule and a check update as the capability table says, the fractions of the integer
// stores, the least compute capability; and refusals in the words of the shared validator, before any memory of the device is taken.
#include "cpu_twin.hpp"

#include "ldpc/decoders/core/gpu/allocation_audit.hpp"
#include "ldpc/decoders/core/gpu/capabilities.hpp"

#include <functional>

using namespace ldpc;
using namespace ldpc_test;
namespace cap = ldpc::gpu::capability;

static_assert(cap::precision_supported(cap::Family::Sector, true, 0) && cap::precision_supported(cap::Family::Sector, true, 8));
static_assert(cap::precision_supported(cap::Family::Sector, true, 16) && !cap::precision_supported(cap::Family::Sector, true, 4));
static_assert(GpuOptions{}.use_cuda_graph, "the default of the Python bindings");

// The linker sends every cudaDeviceGetAttribute here (cmake/cuda.cmake): `fake_major` reports the compute capability fake_major.9.
static int fake_major = 0;
extern "C" cudaError_t CUDARTAPI __real_cudaDeviceGetAttribute(int*, cudaDeviceAttr, int);
extern "C" cudaError_t CUDARTAPI __wrap_cudaDeviceGetAttribute(int* value, cudaDeviceAttr attribute, int device) {
  if (fake_major && attribute == cudaDevAttrComputeCapabilityMajor) return *value = fake_major, cudaSuccess;
  if (fake_major && attribute == cudaDevAttrComputeCapabilityMinor) return *value = 9, cudaSuccess;
  return __real_cudaDeviceGetAttribute(value, attribute, device);
}

namespace {

const PCM kCode(2, 3, {0, 2, 4}, {0, 1, 1, 2});
template <class T> const std::vector<T> kPriors{1, 2, 3};
GpuOptions store(int bits) {
  GpuOptions g;
  g.message_bits = bits, g.fractional_bits = bits == 8 ? 2 : 6, g.chunk_shots = 1;
  return g;
}
template <class T> BpOptions<T> one_round() {
  BpOptions<T> o;
  o.schedule = BpSchedule::SerialHorizontalCheckwise, o.max_iterations = 1;
  return o;
}

template <class T> void run_pairs() {
  for (int bits : stores<T>())
    for (auto schedule : {BpSchedule::Flooding, BpSchedule::SingleScanFlooding, BpSchedule::SerialHorizontalCheckwise, BpSchedule::SerialVerticalBitwise})
      for (auto update : {BpCheckUpdate::MinSum, BpCheckUpdate::ProductSum, BpCheckUpdate::ProductSumProbabilityRatios}) {
        auto o = one_round<T>();
        o.schedule = schedule, o.check_update = update;
        auto g = store(bits);
        g.allow_approximate_math = true, g.sticky_posterior = !bits || cap::serial(schedule);
        const auto message = refusal([&] { require(BpDecoderGpu<T>(kCode, kPriors<T>, o, g).decode({0, 0}) == Row(3), "a zero syndrome"); });
        expect(message.empty() == cap::pair_supported(cap::Family::Bp, bits, schedule, update),
               text("bits ", bits, " schedule ", int(schedule), " update ", int(update), ": ", message.empty() ? "accepted" : message));
      }
  if (!std::is_same_v<T, float>) return;
  for (int bits : {8, 16}) for (int fraction : {-2, -1, 0, 4, 5, 6, 7, 8, 9}) {
    auto g = store(bits);
    g.fractional_bits = fraction;
    int found = -1;
    const auto message = refusal([&] { found = BpDecoderGpu<T>(kCode, kPriors<T>, one_round<T>(), g).device_plan().fractional_bits; });
    // -1: a fraction that is not named.
    const bool admitted = fraction == -1 || (fraction >= cap::minimum_fraction(bits) && fraction <= cap::maximum_fraction(bits));
    expect(message.empty() == admitted && (!admitted || found == (fraction >= 0 ? fraction : bits == 8 ? 1 : 5)), text("int", bits, " with a fraction of ", fraction));
  }
}
void run_admission(bool) {
  run_pairs<float>(), run_pairs<double>();
  auto lsd = cohort<float>({}, 1), pair = cohort<float>(Members(2, member(kCode, false)), 1);
  lsd.repair = gpu::Repair::Lsd, lsd.standalone = true;
  fake_major = 7;
  const std::string refusals[] = {refusal([] { BpDecoderGpu<float>(kCode, kPriors<float>, {}, {}); }), refusal([&] { gpu::Pipeline<float>(kCode, kPriors<float>, lsd); }),
                                  refusal([&] { gpu::Pipeline<float>(kCode, kPriors<float>, pair); })};
  fake_major = 0;
  for (const auto& message : refusals) expect(message.find("compute capability 7.9, below 8.0") != std::string::npos, "a device below 8.0: " + message);
}

template <class T> void run_transforms() {
  using Change = std::function<void(BpOptions<T>&, GpuOptions&)>;
  const T nan = std::numeric_limits<T>::quiet_NaN(), inf = std::numeric_limits<T>::infinity(), most = std::numeric_limits<T>::max();
  const auto quiet = [](const gpu::AllocationAudit& audit, const std::string& tag) {
    expect(!audit.live_bytes && audit.allocations == audit.frees && !audit.allocation_errors && !audit.free_errors, tag + ": memory given back");
  };
  // Refused with the whole text `want`, before the first allocation.
  const auto refused = [&](const std::string& want, const Change& change, const std::vector<T>& priors = kPriors<T>, const std::vector<int>& order = {}) {
    auto o = one_round<T>();
    auto g = store(0);
    change(o, g);
    const gpu::AllocationAudit audit;
    const auto message = refusal([&] { BpDecoderGpu<T>(kCode, priors, o, g, order); });
    expect(message == want && !audit.attempts, "\"" + want + "\", but: " + message);
    quiet(audit, want);
  };

  // Offset, normalisation and clamp, in this order, in the words of the validator that the CPU uses; also for a shared member.
  std::vector<Change> wrong;
  for (const T value : {nan, inf, T(-1)}) wrong.push_back([=](auto& o, auto&) { o.min_sum_offset = value; }), wrong.push_back([=](auto& o, auto&) { o.min_sum_clamp = value; });
  for (const T value : {nan, inf, T(-1), T(0), T(2)}) wrong.push_back([=](auto& o, auto&) { o.min_sum_normalization = value; });
  wrong.push_back([=](auto& o, auto&) { o.min_sum_offset = -1, o.min_sum_normalization = 0, o.min_sum_clamp = nan; });
  wrong.push_back([=](auto& o, auto&) { o.min_sum_normalization = 0, o.min_sum_clamp = nan; });
  BpDecoderGpu<T> parent(kCode, kPriors<T>, one_round<T>(), store(0));
  expect(parent.decode({0, 0}) == Row(3), "a decoder that shares its model");
  for (const auto& change : wrong) {
    auto o = one_round<T>();
    auto g = store(0);
    change(o, g);
    const auto want = refusal([&] { (void)validated_min_sum_transforms(o); });
    require(!want.empty(), "a transform that the validator refuses");
    for (int bits : {0, 8, 16})
      if (!bits || std::is_same_v<T, float>) refused(want, [&](auto& to, auto& gpu) { change(to, gpu), gpu = store(bits); });
    const gpu::AllocationAudit audit;
    expect(refusal([&] { (void)parent.shared_member(o, {1, 0}, g); }) == want && !audit.attempts, "a shared member: " + want);
  }

  // What is refused before a transform, and what after it.
  const Change offset = [&](auto& o, auto&) { o.min_sum_offset = nan; };
  const auto with = [&](const Change& change) { return [&, change](BpOptions<T>& o, GpuOptions& g) { offset(o, g), change(o, g); }; };
  const std::string transform = "min_sum_offset must be finite and non-negative";
  refused("channel_llrs length must equal bit_count", offset, {1});
  refused("channel_llrs must be finite", offset, {nan, 2, 3});
  refused("max_iterations must be nonnegative", with([](auto& o, auto&) { o.max_iterations = -1; }));
  refused("unsupported CUDA BP check update", with([](auto& o, auto&) { o.check_update = static_cast<BpCheckUpdate>(-1); }));
  refused("CUDA BP message_bits must be 0, 8 or 16", with([](auto&, auto& g) { g.message_bits = 4; }));
  refused("chunk_shots must be in [1,65535]", with([](auto&, auto& g) { g.chunk_shots = 0; }));
  refused("cooperative_threads must be 32,64,128 or 256", with([](auto&, auto& g) { g.cooperative_threads = 1; }));
  refused("layers and serial_order require a serial schedule", with([](auto& o, auto&) { o.schedule = BpSchedule::Flooding, o.layered = true; }));
  if (std::is_same_v<T, double>) refused(cap::kF64IntegerRefusal, [](auto&, auto& g) { g = store(8); });
  else refused(transform, with([](auto&, auto& g) { g = store(8), g.fractional_bits = -2; }));
  refused(transform, with([](auto& o, auto&) { o.layered = true, o.layers = std::vector<std::vector<int>>{{99}}; }), kPriors<T>, {99});

  // What is admitted reads back as given, the largest numbers too; a ProductSum does not read the numbers of a min-sum.
  std::vector<Change> right{[](auto&, auto&) {}, [=](auto& o, auto&) { o.min_sum_offset = o.min_sum_clamp = most; },
                            [=](auto& o, auto& g) { o.check_update = BpCheckUpdate::ProductSum, o.min_sum_offset = nan, g.allow_approximate_math = true; }};
  for (int bits : stores<T>()) if (bits) right.push_back([=](auto& o, auto& g) { g = store(bits), o.min_sum_offset = 1, o.min_sum_normalization = T(.5), o.min_sum_clamp = 4; });
  for (const auto& change : right) {
    auto o = one_round<T>();
    auto g = store(0);
    change(o, g);
    const gpu::AllocationAudit audit;
    {
      BpDecoderGpu<T> device(kCode, kPriors<T>, o, g);
      expect(same_bits(device.options().min_sum_offset, o.min_sum_offset) && device.options().min_sum_normalization == o.min_sum_normalization && device.options().min_sum_clamp == o.min_sum_clamp, "the numbers read back");
      expect(device.decode({0, 0}) == Row(3), "a zero syndrome");
    }
    quiet(audit, "an admitted decoder");
  }
  const gpu::AllocationAudit audit;
  {
    auto o = one_round<T>();
    o.min_sum_normalization = T(.5);
    auto shared = parent.shared_member(o, {1, 0}, store(0));
    expect(shared.options().min_sum_normalization == T(.5) && parent.options().min_sum_normalization == T(1) && shared.decode({0, 0}) == Row(3) && parent.decode({0, 0}) == Row(3),
           "a shared member keeps its own normalisation");
  }
  quiet(audit, "a shared member");
}

}  // namespace

int main(int argc, char** argv) {
  static constexpr Run runs[] = {
      {"admission", run_admission},
      {"transforms", [](bool) { run_transforms<float>(), run_transforms<double>(); }},
  };
  return make_run(runs, argc, argv);
}
