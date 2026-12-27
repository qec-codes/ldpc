// Cohorts of serial members on CUDA, on each route that a launch takes (the member loop, a cluster of blocks a member, member
// refill, the packed slots), against members that the scalar CPU decoder runs one by one; what a constructor refuses, what a
// warm call allocates and asks of the runtime, and what the plan of the workspace holds.
#include "cpu_twin.hpp"

#include "ldpc/decoders/bp/shared/bp_prior_rank.hpp"
#include "ldpc/decoders/bp/shared/bp_row_cache.hpp"
#include "ldpc/decoders/core/gpu/allocation_audit.hpp"
#include "ldpc/decoders/core/gpu/runtime.hpp"
#include "ldpc/decoders/ensemble/layered_member_generation.hpp"
#include "ldpc/utils/axis_layer_plan.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

using namespace ldpc;
using namespace ldpc_test;
bool cluster_build();  // cluster_build.cu: the device and this build both take clusters of blocks
namespace ldpc { extern int secs_uncapped_resident_probe; }  // of builds with test probes

// Seams of the linker: calls of the device that are refused, and queries and settings of a function that are counted.
namespace {
bool refuse_device = false, count_attributes = false;
size_t device_calls = 0, attribute_queries = 0, cluster_size_writes = 0;
cudaError_t refused_call() { return ++device_calls, cudaErrorInvalidDevice; }
}  // namespace
extern "C" {
cudaError_t __real_cudaGetDevice(int*);
cudaError_t __real_cudaSetDevice(int);
cudaError_t __real_cudaStreamCreateWithFlags(cudaStream_t*, unsigned);
cudaError_t __real_cudaFuncGetAttributes(cudaFuncAttributes*, const void*);
cudaError_t __real_cudaFuncSetAttribute(const void*, cudaFuncAttribute, int);
cudaError_t __wrap_cudaGetDevice(int* device) { return refuse_device ? refused_call() : __real_cudaGetDevice(device); }
cudaError_t __wrap_cudaSetDevice(int device) { return refuse_device ? refused_call() : __real_cudaSetDevice(device); }
cudaError_t __wrap_cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned flags) {
  return refuse_device ? refused_call() : __real_cudaStreamCreateWithFlags(stream, flags);
}
cudaError_t __wrap_cudaFuncGetAttributes(cudaFuncAttributes* attributes, const void* kernel) {
  attribute_queries += count_attributes;
  return __real_cudaFuncGetAttributes(attributes, kernel);
}
cudaError_t __wrap_cudaFuncSetAttribute(const void* kernel, cudaFuncAttribute attribute, int value) {
  cluster_size_writes += count_attributes && attribute == cudaFuncAttributeNonPortableClusterSizeAllowed;
  return __real_cudaFuncSetAttribute(kernel, attribute, value);
}
}

namespace {

constexpr int kOmitted = ensemble_simd::kFractionalBitsFromContext;
constexpr size_t kBudget = size_t(4) << 30, kNoCap = std::numeric_limits<size_t>::max();
constexpr auto kLoop = GpuEnsembleRoute::IndependentMembers, kRefill = GpuEnsembleRoute::MemberRefill;
constexpr auto kGeneric = GpuEnsembleMemberKernel::Generic, kWindow = GpuEnsembleMemberKernel::NativeF32VerticalWindow;
constexpr auto kFirstTwo = SerialEnsembleFailureAggregate::FirstTwo;
constexpr auto kEveryLayer = SerialEnsembleConvergenceCheck::EveryLayer;

// The CUDA ensemble of a pipeline's options, with a workspace of `budget` bytes.
template <class T>
SerialScheduleEnsembleGpu<T> owner_of(const PCM& h, const std::vector<T>& prior, const gpu::PipelineOptions<T>& o, size_t budget = kBudget,
                                      SerialEnsembleFailureAggregate aggregate = kFirstTwo) {
  SerialScheduleEnsembleGpu<T> owner(h, prior, o.members, o.bp, o.correction_limit, o.gpu, o.score_arithmetic, o.member_min_sum_normalizations,
                                     o.member_min_sum_offsets, o.convergence_check, budget, aggregate, o.member_cutoff);
  if (o.llr_history == LlrHistoryMode::RoundMinimum) owner.prepare_history();
  return owner;
}

// Layers of rows that share no column, each column in one row a layer.
PCM layer_graph(int layers, int rows, int degree, unsigned seed) {
  std::mt19937 rng(seed);
  std::vector<std::vector<int>> out;
  std::vector<int> columns(size_t(rows * degree));
  for (int layer = 0; layer < layers; ++layer) {
    std::iota(columns.begin(), columns.end(), 0);
    std::shuffle(columns.begin(), columns.end(), rng);
    for (int row = 0; row < rows; ++row) {
      out.emplace_back(columns.begin() + row * degree, columns.begin() + (row + 1) * degree);
      std::sort(out.back().begin(), out.back().end());
    }
  }
  return pcm_from_rows(rows * degree, out);
}
// Member j walks the layers turned by j places, backwards for odd j / layers, and the rows of each turned by j.
Members layer_members(int layers, int rows, int count) {
  Members out;
  for (int j = 0; j < count; ++j) {
    std::vector<int> walk(static_cast<size_t>(layers));
    std::iota(walk.begin(), walk.end(), 0);
    std::rotate(walk.begin(), walk.begin() + j % layers, walk.end());
    if (j / layers % 2) std::reverse(walk.begin(), walk.end());
    out.push_back({kHorizontal, {}});
    for (int layer : walk)
      for (int row = 0; row < rows; ++row) out.back().order.push_back(layer * rows + (row + j) % rows);
  }
  return out;
}
// The syndrome of at most `weight` random errors.
Row error_syndrome(const PCM& h, std::mt19937& rng, size_t weight) {
  Row error(size_t(h.bit_count));
  for (size_t i = 0; i < weight; ++i) error[rng() % error.size()] = 1;
  return syndrome_of(h, error);
}

// A matrix, two observables, priors of 1/2 to 3 with one below zero, which closes the shortcut of a zero syndrome, and two
// that saturate a prefix of int8 messages; and targets: the zero syndrome, sparse errors, and one of random checks.
template <class T> struct Problem {
  PCM h, logical;
  std::vector<T> prior;
  Rows targets;
  explicit Problem(PCM graph)
      : h(std::move(graph)), logical(2, h.bit_count, {0, 3, 6}, {0, h.bit_count / 3, h.bit_count - 1, 1, h.bit_count / 2, h.bit_count - 2}) {
    std::mt19937 rng(69);
    prior = random_priors<T>(rng, h.bit_count, 40, -8, 16);
    prior[3] = T(12);
    at(prior, h.bit_count / 2) = T(14);
    at(prior, h.bit_count / 4) = T(-.5);
    targets.emplace_back(size_t(h.check_count));
    for (size_t weight : {1, 2, 2, 3, 4, 6, 3}) {
      targets.push_back(error_syndrome(h, rng, weight));
      if (weight != 4) continue;
      targets.emplace_back(size_t(h.check_count));
      for (auto& value : targets.back()) value = rng() % 4 == 0;
    }
  }
};
// The fixture of the cutoff with a check that no bit meets, so that some targets fail for certain, and the syndrome of each bit.
template <class T> Problem<T> cutoff_problem() {
  const CutoffFixture<T> fixture;
  Problem<T> f(with_empty_check(fixture.h));
  f.logical = PCM(2, 13, {0, 4, 8}, {0, 2, 7, 12, 1, 3, 8, 11});
  f.prior = fixture.priors;
  f.targets = {Row(8), fixture.target, fixture.late, fixture.target};
  for (auto& target : f.targets) target.resize(8);
  f.targets.back().back() = 1;
  for (size_t bit = 0; bit < 13; ++bit) {
    Row error(13);
    error[bit] = 1;
    f.targets.push_back(syndrome_of(f.h, error));
  }
  f.targets.push_back({0, 0, 0, 0, 1, 0, 0, 1});
  return f;
}

// Bit b takes degree(b) distinct checks of a seeded shuffle.
PCM degree_graph(int bits, int checks, int (*degree)(int)) {
  std::mt19937 rng(7);
  std::vector<std::vector<int>> rows(static_cast<size_t>(checks));
  std::vector<int> pick(static_cast<size_t>(checks));
  for (int bit = 0; bit < bits; ++bit) {
    std::iota(pick.begin(), pick.end(), 0);
    std::shuffle(pick.begin(), pick.end(), rng);
    for (int i = 0; i < degree(bit); ++i) at(rows, at(pick, i)).push_back(bit);
  }
  return pcm_from_rows(bits, rows);
}
int nine_edges(int) { return 9; }
// Three to seven edges a column, which makes rows of about a hundred on 30 checks.
int few_edges(int bit) { return 3 + bit % 5; }

Members layered(const PCM& h, int count, SerialEnsembleAxis axis, unsigned seed = 69) {
  return SerialScheduleEnsemble<float>::generate_layered_members(h, count, seed, axis);
}
// The number of columns of each wave that a vertical member's order falls into.
std::vector<int> wave_sizes(const PCM& h, const SerialEnsembleMember& one) {
  axis_layering::WaveDecomposition waves;
  std::vector<int> a, b, sizes;
  axis_layering::AxisLayerPlan::build(h, false)->wave_decomposition(one.order, waves, a, b);
  for (int w = 1; w <= waves.wave_count; ++w) sizes.push_back(at(waves.wave_begin, w + 1) - at(waves.wave_begin, w));
  return sizes;
}
int widest_wave(const PCM& h, const Members& members) {
  int widest = 0;
  for (const auto& one : members)
    if (one.axis == kVertical) widest = std::max(widest, std::ranges::max(wave_sizes(h, one)));
  return widest;
}
// Five rounds at scale 7/8 on 128 threads, an integer store with two (int8) or six (int16) fractional bits.
template <class T> gpu::PipelineOptions<T> recipe(Members members, int limit = 1, int bits = 0, size_t chunk = 64) {
  auto o = cohort<T>(std::move(members), 5, limit, bits, bits == 8 ? 2 : 6);
  o.bp.min_sum_normalization = T(.875);
  o.bp.schedule = schedule_of(std::ranges::any_of(o.members, [](const auto& one) { return one.axis == kVertical; }));
  o.gpu.chunk_shots = chunk;
  o.gpu.cooperative_threads = 128;
  return o;
}
struct Device { size_t sms = 0, l2 = 0; };
Device card() {
  int sms = 0, l2 = 0;
  require(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) == cudaSuccess &&
              cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0) == cudaSuccess && sms > 0 && l2 > 0, "the attributes of the device");
  return {size_t(sms), size_t(l2)};
}

// What the CPU gives for one shot of a cohort, with its repair, and the work up to the cutoff.
template <class T> struct Expected : Answer<T> {
  Match match = Match::Close;
  bool unit = false;  // the posterior is the L2 unit row of the one that the device publishes
  bool satisfied = false;
  size_t repairs = 0, candidates = 0, member_rounds = 0;
};
// Each member alone on the CPU; the cutoff, the choice and the failure row of the cohort are put together here. A pair of
// equal members stands for one: its failure row is the member's L2 unit row, or its row of round minima where the options
// ask for one. A single floating member is the direct decoder and publishes its last posterior.
template <class T> class CpuOracle {
 public:
  double peak = 0;  // the largest integer posterior so far

  CpuOracle(const PCM& h, const std::vector<T>& prior, const gpu::PipelineOptions<T>& options)
      : options_(options), osd_(h, options.osd), lsd_(h, options.lsd) {
    if (options.member_cutoff == GpuMemberCutoff::Arrival && size_t(options.correction_limit) < options.members.size())
      throw std::logic_error("the first arrivals of a cohort have no oracle");
    const int bits = options.gpu.message_bits;
    for (size_t m = 0; m < options.members.size(); ++m) {
      const auto& one = options.members[m];
      auto o = cpu_options(options);
      o.correction_limit = 1;
      o.failure_aggregate = kFirstTwo;
      o.llr_history = options.llr_history;
      o.bp.schedule = schedule_of(one.axis == kVertical);
      if (!options.member_min_sum_normalizations.empty()) o.bp.min_sum_normalization = options.member_min_sum_normalizations[m];
      if (!options.member_min_sum_offsets.empty()) o.bp.min_sum_offset = options.member_min_sum_offsets[m];
      if (bits == 8) {
        o.sticky_posterior = options.gpu.sticky_posterior;
        o.bp.min_sum_clamp = T(0);
      }
      if (bits && o.message_frac_bits == kOmitted) o.message_frac_bits = gpu::capability::default_fraction(bits, o.bp.schedule, options.members.size());
      members_.push_back(std::make_unique<SerialScheduleEnsemble<T>>(h, BpChannelInput<T>::from_llrs(prior), Members(options.members.size() == 1 && !bits ? 1 : 2, one), o));
      if (bits != 16) members_.back()->set_backend_request("scalar");
    }
    for (const T value : prior) {
      const double soft = std::log1p(std::exp(-std::abs(double(value))));
      cost_[0].push_back(std::max(-double(value), 0.0) + soft);
      cost_[1].push_back(std::max(double(value), 0.0) + soft);
    }
    fixed_ = build_serial_ensemble_score_fixed_point(cost_[0].data(), cost_[1].data(), h.bit_count);
  }

  Expected<T> decode(const Row& target, Tally& met) {
    const int bits = options_.gpu.message_bits;
    std::vector<Expected<T>> own;
    std::vector<int> proofs;
    for (auto& cpu : members_) {
      Expected<T> one{answer(*cpu, target)};
      if (bits == 8)
        for (const auto code : cpu->int8_member_posteriors()) peak = std::max(peak, std::ldexp(std::abs(double(code)), -cpu->int8_frac_bits()));
      if (bits && one.converged)
        for (const T value : one.posterior) peak = std::max(peak, double(std::abs(value)));
      if (one.converged) proofs.push_back(one.rounds);
      own.push_back(std::move(one));
    }
    std::sort(proofs.begin(), proofs.end());
    const auto limit = size_t(options_.correction_limit);
    const int cutoff = proofs.size() >= limit ? proofs[limit - 1] : options_.bp.max_iterations;
    const Expected<T>* best = nullptr;
    size_t candidates = 0, member_rounds = 0;
    for (const auto& one : own) {
      member_rounds += size_t(std::clamp(one.rounds, 0, cutoff));
      if (!one.converged || one.rounds > cutoff) continue;
      ++candidates;
      if (!best || cheaper(one.correction, best->correction)) best = &one;
    }
    Expected<T> out = best ? *best : own.front();  // a failed cohort without a repair gives the correction of its first member
    out.rounds = cutoff;
    out.candidates = candidates;
    out.member_rounds = member_rounds;
    out.selected = best ? int(best - own.data()) : -1;
    out.satisfied = best;
    if (best) {
      out.match = bits ? Match::Equal : Match::Close;
      met("a later member wins", out.selected > 0);
      met("a cutoff before the budget", cutoff > 0 && cutoff < options_.bp.max_iterations);
      if (std::find(target.begin(), target.end(), 1) != target.end())
        met(options_.members[size_t(out.selected)].axis == kVertical ? "a vertical int8 member wins" : "a horizontal int8 member wins", bits == 8);
      return out;
    }
    met("a failed shot");
    out.unit = own.size() == 1 && bits;
    out.match = out.unit ? Match::Equal : Match::Close;
    if (own.size() > 1) {
      met("two failure rows that differ", own[0].posterior != own[1].posterior);
      for (size_t b = 0; b < out.posterior.size(); ++b) out.posterior[b] = T((double(own[0].posterior[b]) + double(own[1].posterior[b])) * 0.5);
    }
    if (options_.repair == gpu::Repair::None) return out;
    const bool osd = options_.repair == gpu::Repair::Osd;
    out.correction = osd ? osd_.solve(target, out.posterior) : lsd_.solve(target, out.posterior);
    out.satisfied = osd ? osd_.last_satisfied() : lsd_.last_satisfied();
    out.repairs = 1;
    met("a repaired shot", out.satisfied);
    return out;
  }

 private:
  bool cheaper(const Row& a, const Row& b) const {
    long long fixed[]{0, 0};
    double real[]{0, 0};
    for (size_t bit = 0; bit < a.size(); ++bit)
      for (int side : {0, 1}) {
        const bool set = (side ? b : a)[bit];
        if (set) fixed[side] += fixed_.delta[bit];
        real[side] += cost_[set][bit];
      }
    return options_.score_arithmetic == SerialEnsembleScoreArithmetic::Integer ? fixed[0] < fixed[1] : real[0] < real[1];
  }

  gpu::PipelineOptions<T> options_;
  std::vector<std::unique_ptr<SerialScheduleEnsemble<T>>> members_;
  std::vector<double> cost_[2];
  SerialEnsembleScoreFixedPoint fixed_;
  OsdDecoder<T> osd_;
  LsdDecoder<T> lsd_;
};
template <class T>
std::vector<Expected<T>> rows_of(const PCM& h, const std::vector<T>& prior, const gpu::PipelineOptions<T>& o, const Rows& targets, Tally& met) {
  CpuOracle<T> oracle(h, prior, o);
  std::vector<Expected<T>> rows;
  for (const Row& target : targets) rows.push_back(oracle.decode(target, met));
  return rows;
}
template <class T> std::vector<Expected<T>> rows_of(const Problem<T>& f, const gpu::PipelineOptions<T>& o, Tally& met) {
  return rows_of(f.h, f.prior, o, f.targets, met);
}
// The largest posterior of the integer members, by which a fixture shows that it reaches a ceiling.
template <class T> double peak_of(const Problem<T>& f, const gpu::PipelineOptions<T>& o) {
  CpuOracle<T> oracle(f.h, f.prior, o);
  Tally unused;
  for (const Row& target : f.targets) oracle.decode(target, unused);
  return oracle.peak;
}
// rows[m][t]: member m alone on target t.
template <class T>
std::vector<std::vector<Expected<T>>> single_rows(const PCM& h, const std::vector<T>& prior, const gpu::PipelineOptions<T>& o, const Rows& targets) {
  std::vector<std::vector<Expected<T>>> rows;
  Tally unused;
  for (size_t m = 0; m < o.members.size(); ++m) {
    auto one = o;
    one.members = {o.members[m]};
    one.correction_limit = 1;
    for (auto* values : {&one.member_min_sum_normalizations, &one.member_min_sum_offsets})
      if (!values->empty()) *values = {(*values)[m]};
    rows.push_back(rows_of(h, prior, one, targets, unused));
  }
  return rows;
}
// `count` syndromes of random errors that `wanted` takes, by the rows of each member alone: wanted(row), row(m) of member m.
template <class Wanted>
Rows find_targets(const Problem<float>& f, const gpu::PipelineOptions<float>& o, unsigned seed, size_t least, size_t most, size_t count, Wanted&& wanted) {
  std::mt19937 rng(seed);
  Rows found;
  for (int block = 0; block < 64 && found.size() < count; ++block) {
    Rows tried;
    for (size_t i = 0; i < 64; ++i) tried.push_back(error_syndrome(f.h, rng, least + i % (most - least + 1)));
    const auto alone = single_rows(f.h, f.prior, o, tried);
    for (size_t t = 0; t < tried.size() && found.size() < count; ++t)
      if (wanted([&](size_t m) -> const Expected<float>& { return alone[m][t]; })) found.push_back(tried[t]);
  }
  require(found.size() == count, "the syndromes that a case asks for");
  return found;
}
// The rows of one CPU ensemble of the whole cohort.
template <class T>
std::vector<Expected<T>> cpu_rows(const PCM& h, const std::vector<T>& prior, const gpu::PipelineOptions<T>& o, const Rows& targets) {
  auto options = cpu_options(o);
  options.llr_history = o.llr_history;
  SerialScheduleEnsemble<T> cpu(h, BpChannelInput<T>::from_llrs(prior), o.members, options);
  cpu.set_backend_request("scalar");
  std::vector<Expected<T>> rows;
  for (const Row& target : targets) rows.push_back({answer(cpu, target)});
  return rows;
}

// What one call publishes.
template <class T> struct Call {
  Row output, converged;
  std::vector<T> posterior;
  std::vector<int> rounds, selected;
  bool operator==(const Call& other) const {
    return output == other.output && converged == other.converged && rounds == other.rounds && selected == other.selected && same_bits(posterior, other.posterior);
  }
};
template <class Device> auto call_of(Device& device, const Row& input, size_t shots, const PCM* logical = nullptr) {
  Row output(shots * size_t(logical ? logical->check_count : device.bit_count()));
  if constexpr (requires { device.repair_invocations(); }) device.batch_decode_flat(input, shots, output, logical != nullptr, false);
  else device.batch_decode_flat(input, shots, output);
  const auto got = published(device);
  using T = typename std::remove_cvref_t<decltype(got.posteriors)>::value_type;
  return Call<T>{std::move(output), got.converged, got.posteriors, got.iterations, got.selected ? *got.selected : std::vector<int>{}};
}
// Decodes the shots of `cycled` on the device and compares each with its row; returns the call.
template <class Device, class T>
Call<T> decode_rows(Device& device, const Rows& targets, const std::vector<Expected<T>>& rows, size_t shots, const std::string& tag,
                    const PCM* logical = nullptr, size_t first = 0) {
  const Call<T> call = call_of(device, cycled(targets, shots, first), shots, logical);
  const Published<T> got{call.posterior, call.converged, call.rounds, call.selected.empty() ? nullptr : &call.selected};
  const size_t width = call.output.size() / shots;
  size_t repairs = 0;
  for (size_t shot = 0; shot < shots; ++shot) {
    const Expected<T>& row = rows[(first + shot) % rows.size()];
    Answer<T> want = row;
    if (logical) want.correction = syndrome_of(*logical, row.correction);
    if (row.unit) {
      want.posterior = cut(call.posterior, shot, row.posterior.size());
      expect(l2_unit_row(want.posterior) == row.posterior, tag + ": unit row");
    }
    expect_shot(got, std::span(call.output).subspan(shot * width, width), shot, want, row.match, tag);
    if constexpr (requires { device.satisfied(); }) expect(bool(device.satisfied()[shot]) == row.satisfied, tag + ": satisfaction");
    repairs += row.repairs;
  }
  if constexpr (requires { device.repair_invocations(); }) expect_equal(device.repair_invocations(), repairs, tag + ": repairs");
  return call;
}
// The same call again: it allocates nothing on the device, captures no graph, and publishes the same.
template <class T> void expect_warm(gpu::Pipeline<T>& device, const Row& input, size_t shots, const PCM* logical, const Call<T>& first, const std::string& tag) {
  const size_t captures = device.graph_captures();
  gpu::AllocationAudit audit;
  const Call<T> again = call_of(device, input, shots, logical);
  expect(audit.allocations == 0, tag + ": a warm call allocates");
  expect(device.graph_captures() == captures, tag + ": a warm call captures");
  expect(again == first, tag + ": a warm call");
}

// The blocks that one shot gives each member: as many as let the members run at once. With one block a member the device
// holds at least one task a multiprocessor.
int configured_cluster_blocks(const PathCapacity& capacity) {
  const int sms = int(card().sms);
  require(capacity.available > 0, "the capacity of the device");
  if (capacity.available >= sms) return 1;
  for (const int blocks : {2, 4, 8, 16})
    if (capacity.available == sms / blocks && cluster_build()) return blocks;
  throw std::runtime_error("the capacity matches no size of a cluster");
}
template <class T> int expect_clusters(const SerialScheduleEnsembleGpu<T>& owner, size_t members) {
  const auto info = owner.execution_info(1);
  const int blocks = configured_cluster_blocks(owner.path_capacity());
  expect(info.route == kLoop && (blocks == 1 || info.threads_per_block == 512) && info.threads_per_member == blocks * info.threads_per_block &&
             info.blocks == members * size_t(blocks), "one shot runs on the configured clusters");
  return blocks;
}
// A cohort configured at 64 threads plans and runs what it does at 128: the device and the call decide the widths.
template <class T>
void configured_width_twin(const SerialScheduleEnsembleGpu<T>& at64, const SerialScheduleEnsembleGpu<T>& at128, std::initializer_list<size_t> calls, const std::string& what) {
  const auto plan = [](const auto& owner) {
    const auto p = owner.workspace_plan();
    return text(p.member_slots, '/', p.refill_slots, '/', p.whole_shots, '/', p.refill_shots);
  };
  expect_equal(plan(at64), plan(at128), what + " at 64 threads: plan");
  for (const size_t shots : calls) {
    const auto shape = [&](const auto& owner) {
      const auto i = owner.execution_info(shots);
      return text(gpu_ensemble_route_name(i.route), ' ', gpu_ensemble_member_kernel_name(i.member_kernel), " blocks ", i.blocks, " threads ", i.threads_per_member, '/',
                  i.threads_per_block, '/', i.finalizer_threads, " slots ", i.workspace_slots, " launch ", i.launch_shots);
    };
    expect_equal(shape(at64), shape(at128), what + " at 64 threads: launch");
  }
}

// A warm call queries no function, not even where parity words take dynamic shared memory after each layer, and writes no
// size of a cluster, whose permission the constructor asks for once.
void run_warm_attributes() {
  std::mt19937 rng(20260930);
  {
    const PCM h = pcm_where(8, 512, [](int check, int bit) { return bit / 64 == check; });
    auto o = cohort<float>(SerialScheduleEnsemble<float>::generate_members(h, 3, 69, {kHorizontal}), 3);
    o.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
    o.gpu.chunk_shots = 64;
    o.gpu.use_cuda_graph = false;
    o.repair = gpu::Repair::Osd;
    o.convergence_check = kEveryLayer;
    gpu::Pipeline<float> device(h, std::vector<float>(512, 1.F), o);
    const Row input = random_row(rng, 64 * 8);
    count_attributes = true;
    (void)call_of(device, input, 64);
    expect(std::exchange(attribute_queries, 0) > 0, "a first launch reads the ceilings of its function");
    (void)call_of(device, input, 64);
    expect_equal(attribute_queries, size_t(0), "queries of a warm launch");
    count_attributes = false;
  }
  const PCM h = layer_graph(4, 256, 48, 20260930);
  auto o = cohort<float>(layer_members(4, 256, 2), 6);
  o.member_cutoff = GpuMemberCutoff::Arrival;
  o.gpu.chunk_shots = 4;
  o.gpu.use_cuda_graph = false;
  auto owner = owner_of(h, std::vector<float>(size_t(h.bit_count), 2.F), o);
  expect_clusters(owner, 2);
  const Row target = error_syndrome(h, rng, 24);
  (void)call_of(owner, target, 1);
  count_attributes = true;
  (void)call_of(owner, target, 1);
  expect_equal(cluster_size_writes, size_t(0), "cluster sizes that a warm launch writes");
}

// A constructor refuses the numbers of a cohort before its first call of the device, for an ensemble and for a pipeline;
// what it admits ends at that call, which is refused here.
void run_admission() {
  const PCM h(3, 3, {0, 1, 2, 3}, {0, 1, 2});
  const std::vector<float> prior{.25F, 1, .5F};
  const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
  refuse_device = true;
  constexpr const char* admitted = nullptr;
  const auto check = [&](const char* refused, auto change, bool pipeline_only = false) {
    auto o = cohort<float>(Members(3, member(h, false)), 2, 1, 8, 0);
    o.member_min_sum_normalizations = {1, .5F, .75F};
    change(o);
    for (bool pipeline : {false, true}) {
      if (pipeline_only && !pipeline) continue;
      device_calls = 0;
      expect_refusal([&] {
        if (pipeline) gpu::Pipeline<float>(h, prior, o);
        else owner_of(h, prior, o);
      }, refused ? refused : "cudaGetDevice", "a constructor");
      expect_equal(device_calls, size_t(!refused), text("calls of the device, ", refused ? refused : "admitted"));
    }
  };
  for (size_t count : {1, 2, 4}) {
    check("must have ensemble_size entries", [&](auto& o) { o.member_min_sum_normalizations.resize(count, .5F); });
    check("must have ensemble_size entries", [&](auto& o) { o.member_min_sum_offsets.resize(count); });
  }
  for (float offset : {-1.F, inf, nan}) check("finite and non-negative", [&](auto& o) { o.member_min_sum_offsets = {0, 0, offset}; });
  check(admitted, [](auto& o) { o.member_min_sum_offsets = {1, 0, 0}; });
  check("min_sum_offset quantises to zero", [](auto& o) { o.member_min_sum_offsets = {0, .1F, 0}; });
  check("min_sum_offset quantises to zero", [](auto& o) { o.bp.min_sum_offset = .1F; });
  for (float scale : {0.F, -1.F, inf, nan}) check("finite and positive", [&](auto& o) { o.member_min_sum_normalizations[0] = scale; });
  for (size_t m : {1, 2})
    for (const auto& [refused, scale] : {std::pair{"quantises to zero", 1e-20F}, {"must not exceed 1", 1.25F}, {admitted, 1.F / 32768}, {admitted, 1.F}})
      check(refused, [&, value = scale](auto& o) { o.member_min_sum_normalizations[m] = value; });
  for (int bits : {8, 16})
    for (float scale : {1e-20F, 1.F})
      check(scale < 1 ? "quantises to zero" : admitted, [&](auto& o) {
        o.member_min_sum_normalizations.clear();
        o.gpu.message_bits = bits;
        o.gpu.fractional_bits = bits == 8 ? 0 : 8;
        o.bp.min_sum_normalization = scale;
      });
  check("int8 message precision runs no min_sum_clamp", [](auto& o) { o.bp.min_sum_clamp = 1; });
  check("min_sum_clamp quantises to zero", [](auto& o) { o.gpu.message_bits = 16, o.bp.min_sum_clamp = .1F; });
  for (int bits : {-1, 4, 32}) check("floating, i16 or i8 messages", [&](auto& o) { o.gpu.message_bits = bits; });
  check(admitted, [](auto& o) { o.members[2].axis = kVertical; });
  check(admitted, [](auto& o) { o.gpu.message_bits = 0, o.gpu.fractional_bits = kOmitted, o.member_min_sum_normalizations[1] = 1e-20F; });
  check("member numeric overrides require a CUDA ensemble", [](auto& o) { o.members.clear(); }, true);
  check("member numeric overrides require a CUDA ensemble", [](auto& o) { o.standalone = true, o.repair = gpu::Repair::Lsd; }, true);
}

// Member refill with one workspace, with three, or with as many as the device holds publishes what one workspace a task
// does, over calls that end inside a chunk, and a warm call allocates nothing. One check is empty and two rows are equal.
template <class T> void run_refill(int bits, bool quick) {
  const SmallCode<T> f;
  for (int members : {2, 4, 16, 17, 32}) for (int axes : {0, 1, 2})
    for (int k : members == 2 ? std::vector<int>{1, 2} : std::vector<int>{1, 2, members}) for (bool graph : {false, true})
      for (auto repair : {gpu::Repair::None, gpu::Repair::Lsd, gpu::Repair::Osd}) for (size_t slots : {0, 1, 3}) {
        if ((bits == 8 && axes == 2) || (quick && (members > 4 || k != 2 || axes != 0 || slots != 1 || repair == gpu::Repair::Osd))) continue;
        auto o = cohort<T>({}, 3, k, bits, bits == 8 ? 2 : 6);
        for (int m = 0; m < members; ++m) o.members.push_back(member(f.h, axes == 1 || (axes == 2 && m % 2), m));
        o.bp.min_sum_normalization = T(.5);
        o.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
        o.gpu.chunk_shots = 33;
        o.gpu.use_cuda_graph = o.gpu.stream_chunks = o.gpu.collect_statistics = graph;
        o.gpu.cooperative_threads = graph ? 256 : 128;
        o.gpu.sticky_posterior = slots != 3 || bits != 8;
        o.score_arithmetic = graph ? SerialEnsembleScoreArithmetic::Double : SerialEnsembleScoreArithmetic::Integer;
        o.repair = repair;
        o.failure_aggregate = kFirstTwo;
        gpu::Pipeline<T> whole(f.h, f.prior, o, &f.logical);
        o.gpu.member_refill_slots = slots ? slots : kNoCap;
        gpu::Pipeline<T> refill(f.h, f.prior, o, &f.logical);
        expect(whole.inference_record().fingerprint() == refill.inference_record().fingerprint(), "refill is no part of the inference");
        for (size_t shots : quick ? std::vector<size_t>{1, 7, 34, 1} : std::vector<size_t>{0, 1, 7, 33, 34, 129, 1}) for (bool want_logical : {false, true}) {
          const auto tag = text("refill of ", members, " axes ", axes, " K ", k, " bits ", bits, " graph ", graph, " repair ", int(repair), " slots ", slots, " shots ", shots);
          for (size_t replay : {0, 1, 2}) {
            const Row input = cycled(f.targets, shots, replay);
            expect_same_call(whole, {&refill}, input, shots, want_logical, tag);
            if (graph) {
              const auto &a = *whole.work_counters(), &b = *refill.work_counters();
              for (auto field : {gpu::PublishedMemberRounds, gpu::PublishedShotRounds, gpu::AdmittedCandidates}) expect(a[field] == b[field], tag + ": counters");
              expect(b[gpu::ExecutedMemberRounds] >= b[gpu::PublishedMemberRounds], tag + ": executed rounds");
            }
            if (replay == 2) expect_warm(refill, input, shots, want_logical ? &f.logical : nullptr, call_of(refill, input, shots, want_logical ? &f.logical : nullptr), tag);
          }
          if (shots >= 33 && slots == 1) expect(refill.device_workspace_bytes() < whole.device_workspace_bytes(), tag + ": device memory");
        }
      }
}

// Rows long enough for the queue of deferred rescans, one of which meets every column, so that each vertical wave is one
// column: each width, capacity and repair. Slots of -1 leave the refill to the plan, which takes it above its workspaces;
// a seam gives the workspaces that the device holds (0) or three.
template <class T> void run_dense(bool quick) {
  constexpr int n = 193, m = 5;
  constexpr int degrees[]{129, 160, 193, 192, 0};
  const PCM h = pcm_where(m, n, [&](int check, int bit) { return bit < degrees[check]; }), logical(2, n, {0, 2, 4}, {0, 3, 1, 4});
  const T values[]{T(0), T(-0.0), T(.125), T(-.125), T(1), T(-1), T(.5), T(-.5), std::numeric_limits<T>::denorm_min(), -std::numeric_limits<T>::denorm_min(),
                   std::is_same_v<T, double> ? T(1e100) : T(1e20)};
  std::vector<T> prior;
  for (int bit = 0; bit < n; ++bit) prior.push_back(values[bit % 11]);
  Rows targets(15, Row(m));
  for (size_t shot = 0; shot < 15; ++shot) {
    for (size_t row = 0; row < m - 1; ++row) targets[shot][row] = (shot + row) % 3 == 0;
    targets[shot][m - 1] = shot % 5 == 4;
  }
  Tally met;
  const size_t bulk = quick ? 2 : 1025;
  for (int width : {128, 256}) for (int k : quick ? std::vector<int>{2} : std::vector<int>{1, 2})
    for (int slots : quick ? std::vector<int>{-1, 3} : std::vector<int>{-1, 0, 3}) for (auto repair : {gpu::Repair::None, gpu::Repair::Lsd, gpu::Repair::Osd}) {
      if (quick && repair == gpu::Repair::Osd) continue;
      auto o = cohort<T>({member(h, true), member(h, true, 1)}, 3, k);
      o.bp.min_sum_offset = T(.125);
      o.bp.min_sum_normalization = T(.75);
      o.bp.schedule = BpSchedule::SerialVerticalBitwise;
      o.repair = repair;
      o.failure_aggregate = kFirstTwo;
      o.gpu.chunk_shots = bulk;
      o.gpu.stream_chunks = true;
      o.gpu.cooperative_threads = o.gpu.member_threads = width;
      o.gpu.member_refill_slots = slots > 0 ? size_t(slots) : slots == 0 ? kNoCap : 0;
      const auto rows = rows_of(h, prior, o, targets, met);
      gpu::Pipeline<T> device(h, prior, o, &logical);
      const size_t capacity = std::stoull(route(device, bulk, slots >= 0 ? "head.workspace_slots" : "ensemble_plan.refill_slots")), most = capacity / 2;
      std::vector<size_t> calls{bulk, 1, bulk + 1, bulk};
      if (!quick) calls.insert(calls.begin() + 1, 3);
      if (slots == 0) {
        expect(most > 1 && most < bulk, "the calls cross the capacity of the device");
        calls.insert(calls.begin() + 1, {most - 1, most, most + 1});
      }
      for (size_t shots : calls) for (const PCM* only : {static_cast<const PCM*>(nullptr), &logical}) {
        const auto tag = text("dense rows, width ", width, " K ", k, " slots ", slots, " repair ", int(repair), " shots ", shots);
        const size_t head = std::min(shots, bulk);
        expect_equal(route(device, shots), head > 1 && head * 2 > capacity ? "member-refill" : "independent-members", tag);
        expect_equal(route(device, shots, "head.threads_per_member"), std::to_string(width), tag);
        const auto call = decode_rows(device, targets, rows, shots, tag, only);
        expect_warm(device, cycled(targets, shots), shots, only, call, tag);
      }
    }
  met.expect_met({"a failed shot", "a repaired shot"});
}

// One shot, and four in one launch, with each member on a cluster of blocks: four wide waves a member. The failure row is
// that of the first two members, or the SECS row of all.
template <class T> void run_clusters(bool secs) {
  const Problem<T> f(layer_graph(4, 256, 48, 20260930));
  for (int limit : {1, 2, 3}) {
    auto o = cohort<T>(layer_members(4, 256, 3), 6, limit);
    o.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
    o.bp.min_sum_normalization = T(.75);
    o.gpu.chunk_shots = 4;
    o.failure_aggregate = secs ? SerialEnsembleFailureAggregate::Combined : kFirstTwo;
    o.llr_history = secs ? LlrHistoryMode::Final : LlrHistoryMode::RoundMinimum;
    auto owner = owner_of(f.h, f.prior, o, kBudget, o.failure_aggregate);
    const int blocks = expect_clusters(owner, 3);
    const auto batch = owner.execution_info(4);
    const int size = batch.threads_per_member / std::max(batch.threads_per_block, 1);
    expect(batch.route == kLoop && size >= 1 && size <= blocks && std::has_single_bit(unsigned(size)) && (size == 1 || batch.threads_per_block == 512) &&
               batch.threads_per_member == size * batch.threads_per_block && batch.blocks == 4 * 3 * size_t(size), "four shots run on clusters of the device's size");
    const auto rows = cpu_rows(f.h, f.prior, o, f.targets);
    expect(std::any_of(rows.begin(), rows.end(), [](const auto& row) { return !row.converged; }), "a shot of the clusters fails");
    for (size_t shots : {1, 4})
      for (size_t first = 0; first < f.targets.size(); first += shots) decode_rows(owner, f.targets, rows, shots, text("clusters, SECS ", secs, " K ", limit), nullptr, first);
  }
}

// A check after every wave of a member's order. Against a check at each round: what proves a shot there proves it here, no
// round later; a correction meets its syndrome; a shot that fails, and any shot of orders with one wave a round, publishes the
// same bytes; and so does a second call. The waves run on both routes of a row, for one shot, a batch and member refill.
template <class T> void run_every_layer() {
  std::mt19937 rng(20261001);
  bool inside = false;  // a member stopped inside a round
  for (const auto& [layers, rows, degree] : {std::tuple{4, 64, 48}, std::tuple{4, 32, 6}, std::tuple{1, 64, 4}}) {
    const PCM h = layer_graph(layers, rows, degree, 20261001);
    const auto n = size_t(h.bit_count), m = size_t(h.check_count);
    const auto priors = random_priors<T>(rng, h.bit_count, 300, -100, 100);
    auto o = cohort<T>(layer_members(layers, rows, 8), 6);
    o.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
    o.bp.min_sum_normalization = T(.75);
    const auto owner = [&](gpu::PipelineOptions<T> options, SerialEnsembleConvergenceCheck check) {
      options.convergence_check = check;
      return owner_of(h, priors, options);
    };
    for (size_t shots : {1, 64, 3000}) {
      Row input;
      for (size_t shot = 0; shot < shots; ++shot) {
        const Row target = error_syndrome(h, rng, shot % 9);
        input.insert(input.end(), target.begin(), target.end());
      }
      o.gpu.chunk_shots = shots;
      for (int limit : {1, 2}) {
        o.correction_limit = limit;
        auto every = owner(o, kEveryLayer), round = owner(o, SerialEnsembleConvergenceCheck::RoundBoundary);
        const auto tag = text("every layer of ", layers, " by ", rows, " shots ", shots, " K ", limit);
        const auto way = every.execution_info(shots).route;
        expect((way == kLoop || way == kRefill) && way == round.execution_info(shots).route, tag + ": route");
        const auto a = call_of(every, input, shots), b = call_of(round, input, shots);
        for (size_t shot = 0; shot < shots; ++shot) {
          const Row bits = cut(a.output, shot, n);
          const bool same_row = same_bits(cut(a.posterior, shot, n), cut(b.posterior, shot, n));
          if (b.converged[shot]) expect(a.converged[shot] && a.rounds[shot] <= b.rounds[shot], tag + ": a later stop");
          if (a.converged[shot]) {
            expect(syndrome_of(h, bits) == cut(input, shot, m), tag + ": syndrome");
            inside |= !b.converged[shot] || a.rounds[shot] < b.rounds[shot] || !same_row;
          } else {
            expect(same_row && bits == cut(b.output, shot, n), tag + ": a failed shot");
          }
        }
        if (layers == 1) expect(a == b, tag + ": one wave a round");
        expect(call_of(every, input, shots) == a, tag + ": a second call");
      }
    }
    if (layers == 1) continue;
    auto narrow = o, integer = o, vertical = o, alone = o;
    narrow.gpu.cooperative_threads = 64;
    integer.gpu.message_bits = 8;
    vertical.members[1] = member(h, true);
    alone.members.resize(1);
    alone.correction_limit = 1;
    for (const auto* options : {&narrow, &vertical, &alone, &integer})
      if (options != &integer || std::is_same_v<T, float>)
        expect_refusal([&] { owner(*options, kEveryLayer); }, "EveryLayer runs on the parallel member loop", "a check after every layer");
  }
  expect(inside, "no member stopped inside a round");
}
// Its parity words ask for more dynamic shared memory where they pass what an entry holds by default, 48 KiB less its static
// part: in a fresh process, words of just that size, one word less, and more.
void run_every_layer_optin() {
  cudaFuncAttributes attributes{};
  attributes.sharedSizeBytes = 16;
  for (const auto& [ceiling, bytes, asks] : {std::tuple{48, 48 * 1024, true}, {48, 48 * 1024 - 12, true}, {48, 48 * 1024 - 16, false}, {99, 48 * 1024, false}}) {
    attributes.maxDynamicSharedSizeBytes = ceiling * 1024 - 16;
    expect_equal(gpu::needs_dynamic_shared_optin(size_t(bytes), attributes), asks, text(bytes, " bytes under ", ceiling, " KiB"));
  }
  std::mt19937 rng(7);
  for (const int m : {393216, 393089, 393088, 393248}) {
    std::vector<std::vector<int>> rows;
    for (int row = 0; row < m; ++row) rows.push_back({row, row + m});
    const PCM h = pcm_from_rows(2 * m, rows);
    std::vector<float> priors;
    for (int bit = 0; bit < 2 * m; ++bit) priors.push_back(1.F + float(bit % 5) * .5F);
    auto o = cohort<float>(SerialScheduleEnsemble<float>::generate_members(h, 2, 7, {kHorizontal}), 3);
    o.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
    o.gpu.chunk_shots = 1;
    auto round = owner_of(h, priors, o);
    o.convergence_check = kEveryLayer;
    auto every = owner_of(h, priors, o);
    Row target(static_cast<size_t>(m));
    for (auto& value : target) value = rng() % 7 == 0;
    expect(call_of(every, target, 1) == call_of(round, target, 1), text("parity words of ", m, " checks"));
  }
}

// The SECS row that a failed shot hands on: member refill sums what the member loop does, and a launch of one shot spreads
// over the device what the join writes for that shot in a launch too wide to spread. An empty check fails every shot.
template <class T> void run_combined_row(bool quick) {
  constexpr size_t shots = 9, wide = 256;
  std::mt19937 rng(20261005);
  const PCM h = with_empty_check(weight_three_pcm(15, 40, 20261005));
  const auto priors = random_priors<T>(rng, 40, 700, -100, 200);
  Row input(shots * 16);
  for (size_t i = 0; i < input.size(); ++i) input[i] = i % 16 == 15 || rng() % 3 == 0;
  for (int members : quick ? std::vector<int>{4} : std::vector<int>{16, 64}) {
    auto o = cohort<T>(SerialScheduleEnsemble<T>::generate_members(h, members, 7, {kHorizontal}, int(gpu::kEnsembleMemberCap)), 4);
    o.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
    const auto owner = [&](size_t slots, size_t chunk) {
      o.gpu.member_refill_slots = slots;
      o.gpu.chunk_shots = chunk;
      return owner_of(h, priors, o, kBudget, SerialEnsembleFailureAggregate::Combined);
    };
    auto loop = owner(0, shots), refill = owner(8, shots), spread = owner(0, wide), joint = owner(0, wide);
    expect(refill.execution_info(shots).route == kRefill && loop.execution_info(shots).route != kRefill, "SECS row: routes");
    const auto a = call_of(loop, input, shots);
    expect(std::count(a.selected.begin(), a.selected.end(), -1) == int(shots), "SECS row: every shot fails");
    expect(call_of(refill, input, shots) == a, "SECS row: member refill");
    const Row target = cut(input, 0, 16);
    const auto one = call_of(spread, target, 1), all = call_of(joint, repeated(target, wide), wide);
    expect(same_bits(one.posterior, cut(all.posterior, 0, 40)) && same_bits(one.posterior, cut(a.posterior, 0, 40)), "SECS row: one shot");
  }
}

// Priors of a third of the largest number, which the bound of a prior cuts: a shot that fails for certain, since it asks two
// equal rows for opposite parities, raises nothing and publishes finite rows, before and after a shot that converges.
template <class T> void run_saturated() {
  const PCM base = weight_three_pcm(40, 100, 20261020);
  std::vector<std::vector<int>> rows;
  for (int row = 0; row <= 40; ++row) rows.emplace_back(base.csr_ind.begin() + at(base.csr_ptr, row % 40), base.csr_ind.begin() + at(base.csr_ptr, row % 40 + 1));
  const PCM h = pcm_from_rows(101, rows);  // bit 100 meets no check
  std::vector<T> prior(101, std::numeric_limits<T>::max() / T(3));
  prior[0] = T(1);
  prior[100] = T(1e-5);
  Row torn(41), bit0(101);
  torn[0] = bit0[0] = 1;
  const Row solvable = syndrome_of(h, bit0);
  for (size_t slots : {0, 1}) for (bool collect : {true, false}) {
    auto o = cohort<T>(Members(2, member(h, false)), 2);
    o.member_min_sum_normalizations = {T(.25), T(1)};
    o.collect_posteriors = collect;
    o.gpu.member_refill_slots = slots;
    gpu::Pipeline<T> device(h, prior, o);
    expect_equal(route(device, 2), slots ? "member-refill" : "independent-members", "saturated priors: route");
    for (const Row* target : std::vector<const Row*>{&torn, &solvable, &torn}) {
      const auto call = call_of(device, repeated(*target, 2), 2);
      expect(std::all_of(call.posterior.begin(), call.posterior.end(), [](T value) { return std::isfinite(value); }), "saturated priors: finite rows");
      expect((target == &solvable) == (call.output == repeated(bit0, 2)) && call.converged == Row(2, target == &solvable), "saturated priors: correction");
    }
  }
}

// Cohorts of more than 32 members, whose join strides its warps over them. One launch agrees with the CPU up to its 64
// members, and with itself above; one shot, refill with five workspaces, the refill and the whole launches that a small
// budget plans, and a captured sequence of launches publish the same.
template <class T> void run_large() {
  constexpr size_t shots = 23, n = 60;
  const PCM h = weight_three_pcm(24, int(n), 20260929);
  std::mt19937 rng(20260929);
  const auto priors = random_priors<T>(rng, int(n), 700, -100, 200);
  Rows targets;
  for (size_t shot = 0; shot < shots; ++shot) targets.push_back(error_syndrome(h, rng, shot % 5));
  const Row input = joined(targets);
  const auto options = [&](int members, unsigned seed, int limit) {
    auto o = cohort<T>(SerialScheduleEnsemble<T>::generate_members(h, members, seed, {kHorizontal}, int(gpu::kEnsembleMemberCap)), 4, limit);
    o.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
    o.bp.min_sum_normalization = T(.75);
    o.gpu.chunk_shots = shots;
    return o;
  };
  const auto owner = [&](gpu::PipelineOptions<T> o, size_t slots = 0, size_t budget = kBudget, int threads = 128) {
    o.gpu.member_refill_slots = slots;
    o.gpu.cooperative_threads = threads;
    return owner_of(h, priors, o, budget);
  };
  for (int members : {33, 48, 64, 96, 128}) for (int limit : {1, 2, members}) {
    auto o = options(members, 7, limit);
    o.llr_history = LlrHistoryMode::RoundMinimum;
    const auto tag = text("cohort of ", members, " K ", limit);
    const auto shape = [&](const auto& device, GpuEnsembleRoute way, size_t launch) {
      const auto info = device.execution_info(shots);
      return info.route == way && info.launch_shots == launch;
    };
    auto whole = owner(o);
    expect(shape(whole, kLoop, shots), tag + ": one launch");
    Call<T> want;
    if (members <= 64) {
      want = decode_rows(whole, targets, cpu_rows(h, priors, o, targets), shots, tag);
    } else {
      want = call_of(whole, input, shots);
      auto again = owner(o);
      expect(call_of(again, input, shots) == want, tag + ": a second decoder");
      for (size_t shot = 0; shot < shots; ++shot)
        if (want.converged[shot]) expect(syndrome_of(h, cut(want.output, shot, n)) == targets[shot], tag + ": syndrome");
    }
    auto single = owner(o);
    const auto one = call_of(single, targets[3], 1);
    expect(one.output == cut(want.output, 3, n) && one.selected[0] == want.selected[3] && one.rounds[0] == want.rounds[3], tag + ": one shot");
    auto few = owner(o, 5);
    expect(few.execution_info(shots).route == kRefill, tag + ": refill");
    expect(call_of(few, input, shots) == want, tag + ": refill with five workspaces");

    // A budget for the workspaces of the device and the last rows of three shots plans refill, unless the workspaces hold
    // every task of the call; one for two shots plans whole launches.
    const auto plan = owner(o, kNoCap).workspace_plan();
    const size_t count = size_t(members), planes = 2 * n * sizeof(T), last = count * n * (sizeof(T) + 1) + planes, io = shots * plan.shot_io_bytes;
    expect(plan.refill_slots > 0 && plan.shot_state_bytes > 0, tag + ": plan");
    auto budgeted = owner(o, 0, std::max(plan.refill_slots, count) * (plan.shot_state_bytes / count) + 3 * last + io);
    const auto three = budgeted.workspace_plan();
    if (plan.refill_slots < shots * count) expect(three.refill_shots == 3 && three.whole_shots < shots && shape(budgeted, kRefill, 3), tag + ": planned refill");
    else expect(three.refill_shots == 0 && three.whole_shots == shots && shape(budgeted, kLoop, shots), tag + ": a launch that fits");
    expect(call_of(budgeted, input, shots) == want, tag + ": planned refill's payload");
    auto two = owner(o, 0, 2 * (plan.shot_state_bytes + planes) + io + 1);
    expect(two.workspace_plan().whole_shots == 2 && two.workspace_plan().refill_shots == 0 && shape(two, kLoop, 2), tag + ": launches of two shots");
    expect(call_of(two, input, shots) == want, tag + ": payload of launches of two shots");

    gpu::Stream stream;
    gpu::Buffer<uint8_t> target, output, converged;
    gpu::Buffer<T> posterior;
    gpu::Buffer<int> rounds, selected;
    target.upload(input.data(), input.size(), stream);
    output.reserve(shots * n), posterior.reserve(shots * n), converged.reserve(shots), rounds.reserve(shots), selected.reserve(shots);
    const cudaStream_t raw = stream;
    const auto launch = [&] { budgeted.decode_device(target.data(), output.data(), posterior.data(), converged.data(), rounds.data(), selected.data(), shots, raw); };
    launch();
    stream.synchronize();
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    gpu::check(cudaStreamBeginCapture(raw, cudaStreamCaptureModeThreadLocal), "begin capture");
    launch();
    gpu::check(cudaStreamEndCapture(raw, &graph), "end capture");
    gpu::check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    gpu::check(cudaMemsetAsync(output.data(), 0, shots * n, raw), "clear");
    gpu::check(cudaGraphLaunch(exec, raw), "replay");
    Row replayed(shots * n);
    output.download(replayed.data(), replayed.size(), stream);
    stream.synchronize();
    cudaGraphExecDestroy(exec), cudaGraphDestroy(graph);
    expect(replayed == want.output, tag + ": captured launches");
  }

  // The budget covers what a call of the host keeps, and one that holds no shot is refused.
  const auto o = options(8, 3, 1);
  auto free = owner(o);
  const size_t state = free.workspace_plan().shot_state_bytes, io = shots * free.workspace_plan().shot_io_bytes;
  auto tight = owner(o, 0, 3 * state + io);
  expect(tight.execution_info(shots).route == kLoop && tight.execution_info(shots).launch_shots == 3, "launches of three shots");
  const size_t constructed = tight.device_workspace_bytes();
  expect(call_of(tight, input, shots) == call_of(free, input, shots), "payload of launches of three shots");
  expect(tight.device_workspace_bytes() - constructed <= tight.workspace_plan().budget_bytes, "device memory within the budget");
  expect_refusal([&] { owner(o, 0, state + io - 1); }, "CUDA ensemble workspace", "a budget below one shot");
  // The configured width moves nothing, on the member loop, with five workspaces, and in the refill that a budget plans.
  const auto same_widths = [&](const gpu::PipelineOptions<T>& at128, size_t slots, size_t budget, GpuEnsembleRoute way, const std::string& what) {
    auto wide = owner(at128, slots, budget), narrow = owner(at128, slots, budget, 64);
    configured_width_twin(narrow, wide, {1, shots}, what);
    expect(wide.execution_info(shots).route == way, what + ": route");
    expect(call_of(narrow, input, shots) == call_of(wide, input, shots), what + " at 64 threads: payload");
  };
  same_widths(options(33, 3, 1), 0, kBudget, kLoop, "33 members");
  same_widths(options(33, 3, 1), 5, kBudget, kRefill, "33 members with five workspaces");
  const auto many = options(128, 3, 1);
  const auto plan = owner(many, kNoCap).workspace_plan();
  same_widths(many, 0, plan.refill_slots * (plan.shot_state_bytes / 128) + 3 * 128 * n * (sizeof(T) + 1) + shots * plan.shot_io_bytes, kRefill, "128 members over their budget");
}

// An integer cohort of one member is the direct decoder: its payload, its widths and its refusal of others; with the
// failures repaired. 64 rows of two bits make wide waves, and six of ten bits waves of two rows, which 32 threads take by
// lane and 128 by warp; equal priors beyond the ceiling tie the minima and saturate; the last check is empty.
void run_one_integer_member() {
  constexpr size_t n = 148;
  std::vector<std::vector<int>> matrix;
  for (int row = 0; row < 64; ++row) matrix.push_back({2 * row, 2 * row + 1});
  for (int row = 0; row < 6; ++row) std::iota(matrix.emplace_back(10).begin(), matrix.back().end(), 128 + 10 * (row % 2));
  const PCM h = with_empty_check(pcm_from_rows(int(n), matrix)), logical(2, int(n), {0, 3, 6}, {0, 64, 147, 1, 65, 146});
  std::vector<float> prior;
  for (size_t bit = 0; bit < n; ++bit) prior.push_back(bit >= 128 ? 1000.F : bit % 2 ? 1.F : .25F);
  Rows targets(3, Row(71));
  targets[0][70] = targets[1][0] = 1;
  for (bool vertical : {false, true}) for (int bits : {8, 16}) for (bool repaired : {false, true}) {
    // At this scale a message of the neighbour rounds to zero, so that the second target fails.
    auto o = cohort<float>(SerialScheduleEnsemble<float>::generate_layered_members(h, 1, 69, vertical ? kVertical : kHorizontal), 3, 1, bits, bits == 8 ? 2 : 6);
    o.bp.schedule = schedule_of(vertical);
    o.bp.min_sum_normalization = .0625F;
    o.gpu.use_cuda_graph = bits == 8;
    o.gpu.collect_statistics = bits == 16;
    o.gpu.chunk_shots = 3;
    o.repair = !repaired ? gpu::Repair::None : bits == 8 ? gpu::Repair::Lsd : gpu::Repair::Osd;
    const auto tag = text("one member, bits ", bits, " vertical ", vertical, " repair ", int(o.repair));
    Tally met;
    const auto rows = rows_of(h, prior, o, targets, met);
    const float ceiling = std::ldexp(float((1 << (bits - 1)) - 1), -o.gpu.fractional_bits);
    expect(!rows[0].satisfied && !rows[1].converged && rows[1].satisfied == repaired && rows[2].converged && rows[2].rounds == 0, tag + ": the fixture");
    expect(rows[2].posterior[128] == ceiling && rows[2].posterior[n - 1] == ceiling, tag + ": the ceiling");
    for (int width : {repaired ? 256 : 128, 32}) {
      o.gpu.cooperative_threads = width;
      BpDecoderGpu<float> direct(h, prior, o.bp, o.gpu, o.members.front().order);
      auto ensemble = owner_of(h, prior, o);
      for (const Rows& input : {Rows{targets[0]}, Rows{targets[2]}, targets}) {
        auto call = call_of(ensemble, joined(input), input.size());
        call.selected.clear();
        expect(call == call_of(direct, joined(input), input.size()), tag + ": the direct decoder");
      }
      gpu::Pipeline<float> device(h, prior, o, &logical);
      for (const auto& [shots, first, only] : {std::tuple{size_t(1), size_t(0), false}, {size_t(3), size_t(0), true}, {size_t(1), size_t(1), false}}) {
        const auto threads = std::to_string(direct.staging_info().launch_threads(shots, width));
        expect_equal(route(device, shots), "direct-bp", tag);
        expect_equal(route(device, shots, "head.threads_per_member"), threads, tag);
        expect_equal(route(device, shots, "head.threads_per_block"), threads, tag);
        const auto call = decode_rows(device, targets, rows, shots, tag, only ? &logical : nullptr, first);
        expect_warm(device, cycled(targets, shots, first), shots, only ? &logical : nullptr, call, tag);
      }
      if (o.gpu.use_cuda_graph) expect(device.graph_launches() > 0, tag + ": graphs");
    }
    for (int width : {96, 512}) {
      o.gpu.cooperative_threads = width;
      expect_refusal([&] { gpu::Pipeline<float>(h, prior, o, &logical); }, "cooperative_threads must be 32,64,128 or 256", tag);
    }
  }
}
// Its own scale is the scalar one, down to the least that int16 holds.
void run_one_member_scale() {
  const PCM h(3, 3, {0, 1, 2, 3}, {0, 1, 2});
  const std::vector<float> prior{.25F, 1, .5F};
  const Rows targets{{0, 0, 0}, {1, 0, 1}, {1, 1, 1}, {0, 1, 0}, {1, 0, 1}};
  for (int bits : {0, 8, 16}) for (float scale : {1.F, 1.F / 32768, .75F}) {
    auto o = cohort<float>({member(h, false)}, 2, 1, bits, bits == 16 ? 8 : 0), scalar = o;
    o.member_min_sum_normalizations = {scale};
    scalar.bp.min_sum_normalization = scale;
    gpu::Pipeline<float> own(h, prior, o), plain(h, prior, scalar);
    Tally met;
    const auto rows = rows_of(h, prior, o, targets, met);
    for (size_t t = 0; t < targets.size(); ++t) {
      const auto tag = text("a member's scale ", scale, " bits ", bits);
      expect(decode_rows(own, targets, rows, 1, tag, nullptr, t) == call_of(plain, targets[t], 1), tag);
    }
  }
}

// A member keeps a byte of signs an edge only where it can write one, at a mean degree up to eight. Four matrices of n bits,
// each in one of m checks, stand on both sides of each threshold. Two plans differ in m alone, so by those bytes and the
// cache of the rows; and so does the memory that a decoder holds on to, where neither reaches the queue of the rescans.
template <class T> void run_sign_bytes() {
  constexpr int n = 512, members = 2, shots = 4;
  constexpr int checks[]{64, 32, 4, 2};
  std::mt19937 rng(20261004);
  const auto priors = random_priors<T>(rng, n, 120, -17, 34);
  for (int bits : stores<T>()) for (bool vertical : {false, true}) {
    const long long summary = !vertical ? 0 : bits == 8 ? sizeof(bp::RowSummary<std::int8_t>) : bits == 16 ? sizeof(bp::RowSummary<std::int16_t>) : sizeof(bp::RowSummary<T>);
    const auto tag = text("sign bytes, bits ", bits, " vertical ", vertical);
    long long plan[4], held[4];
    for (int g : {0, 1, 2, 3}) {
      const int m = checks[g], degree = n / m;
      const PCM h = pcm_where(m, n, [&](int check, int bit) { return bit / degree == check; });
      auto o = cohort<T>(SerialScheduleEnsemble<T>::generate_members(h, members, 5, {vertical ? kVertical : kHorizontal}), 4, 1, bits, bits == 8 ? 2 : 6);
      o.bp.min_sum_normalization = T(.75);
      o.gpu.chunk_shots = shots;
      Rows targets;
      for (size_t weight = 0; weight < shots; ++weight) targets.push_back(error_syndrome(h, rng, weight));
      Tally met;
      auto owner = owner_of(h, priors, o);
      decode_rows(owner, targets, rows_of(h, priors, o, targets, met), shots, tag);
      plan[g] = (long long)owner.workspace_plan().shot_state_bytes;
      held[g] = (long long)owner.device_workspace_bytes();
    }
    for (int g : {0, 1, 2, 3}) expect_equal(plan[g] - plan[1], members * (summary * (checks[g] - checks[1]) + (g == 0 ? n : 0)), text(tag, " plan of ", checks[g], " checks"));
    expect_equal(held[0] - held[1], shots * members * (summary * (checks[0] - checks[1]) + n) + shots * (checks[0] - checks[1]), tag + ": device memory");
  }
}

// A cohort on three arms: eager at 32 threads, captured, and refilled with one workspace a member while two chunks overlap.
// Each takes the route and width that it asks for, gives the CPU's rows and counts its work, publishes the same bytes as the
// first arm, and repeats a call without an allocation.
template <class T> void panel(const Problem<T>& f, gpu::PipelineOptions<T> o, Tally& met, const std::vector<size_t>& calls = {1, 34, 18, 1}) {
  o.failure_aggregate = kFirstTwo;
  o.gpu.collect_statistics = true;
  const auto rows = rows_of(f, o, met);
  const int width = o.gpu.cooperative_threads;
  std::vector<Call<T>> first_arm;
  for (int arm : {0, 1, 2}) {
    o.gpu.use_cuda_graph = arm > 0;
    o.gpu.stream_chunks = arm == 2;
    o.gpu.member_refill_slots = arm == 2;
    o.gpu.cooperative_threads = o.gpu.member_threads = arm ? width : 32;
    gpu::Pipeline<T> device(f.h, f.prior, o, &f.logical);
    size_t call = 0;
    for (size_t shots : calls) for (const PCM* logical : {static_cast<const PCM*>(nullptr), &f.logical}) {
      const auto tag = text("panel of ", o.members.size(), " bits ", o.gpu.message_bits, " F ", o.gpu.fractional_bits, " K ", o.correction_limit, " repair ", int(o.repair),
                            " arm ", arm, " shots ", shots);
      const auto shape = [&](const std::string& part, size_t count) {
        const auto field = [&](const char* name) { return route(device, shots, part + name); };
        const bool refill = arm == 2 && count > 1;
        expect_equal(field(".route"), refill ? "member-refill" : "independent-members", tag);
        expect_equal(field(".threads_per_member"), std::to_string(o.gpu.member_threads), tag);
        if (refill) expect_equal(field(".blocks") + field(".workspace_slots") + field(".workspace_slot_unit"), text(1, o.members.size(), "member"), tag);
      };
      shape("head", std::min(shots, o.gpu.chunk_shots));
      if (shots > o.gpu.chunk_shots && shots % o.gpu.chunk_shots) shape("tail", shots % o.gpu.chunk_shots);

      const size_t first = shots == 1 ? f.targets.size() - 1 : 0;
      const auto got = decode_rows(device, f.targets, rows, shots, tag, logical, first);
      size_t candidates = 0, member_rounds = 0, shot_rounds = 0;
      for (size_t shot = 0; shot < shots; ++shot) {
        const auto& row = rows[(first + shot) % rows.size()];
        candidates += row.candidates;
        member_rounds += row.member_rounds;
        shot_rounds += size_t(row.rounds);
        met("a repaired shot of a batch", shots > 1 && row.repairs && row.satisfied);
      }
      const auto& work = *device.work_counters();
      expect(work[gpu::AdmittedCandidates] == candidates && work[gpu::PublishedMemberRounds] == member_rounds && work[gpu::PublishedShotRounds] == shot_rounds &&
                 work[gpu::ExecutedMemberRounds] >= member_rounds, tag + ": counters");
      if (arm == 0) first_arm.push_back(got);
      else expect(got == first_arm[call], tag + ": the first arm");
      ++call;
      const Row input = cycled(f.targets, shots, first);
      (void)call_of(device, input, shots, logical);  // warms both slots of chunks that overlap
      expect_warm(device, input, shots, logical, got, tag);
    }
    if (arm) expect(device.graph_launches() > 0, "panel: graphs");
  }
}

// Three members, each with its own scale, and in the last format its own offset, on each axis and in every format.
template <class T> void run_scales(bool quick, Tally& met) {
  const auto f = cutoff_problem<T>();
  struct Format { int bits, fraction; bool mixed = false, offsets = false; };
  const std::vector<size_t> calls = quick ? std::vector<size_t>{1, 18, 1} : std::vector<size_t>{1, 34, 18, 1};
  for (const Format& format : std::vector<Format>{{0, kOmitted}, {16, 5}, {8, 3}, {16, 8}, {8, kOmitted}, {16, 6, true}, {8, 3, false, true}})
    for (bool vertical : {false, true}) {
      if ((format.bits && (quick || std::is_same_v<T, double>)) || (format.mixed && vertical)) continue;
      auto o = cohort<T>({}, 5, 1, format.bits, format.fraction);
      for (int m : {0, 1, 2}) o.members.push_back(member(f.h, format.mixed ? m == 1 : vertical, m));
      std::reverse(o.members[1].order.begin(), o.members[1].order.end());
      o.member_min_sum_normalizations = {T(.5), T(.75), T(1)};
      if (format.offsets) o.member_min_sum_offsets = {T(.125), T(.25), T(.5)};
      o.bp.schedule = schedule_of(vertical);
      o.gpu.chunk_shots = 17;
      o.gpu.cooperative_threads = 128;
      for (int k : quick ? std::vector<int>{1, 3} : std::vector<int>{1, 2, 3}) {
        o.correction_limit = k;
        o.score_arithmetic = k == 3 ? SerialEnsembleScoreArithmetic::Double : SerialEnsembleScoreArithmetic::Integer;
        panel(f, o, met, calls);
      }
      o.correction_limit = 2;
      for (auto repair : {gpu::Repair::Lsd, gpu::Repair::Osd}) {
        o.repair = repair;
        if (!format.bits) panel(f, o, met, calls);
      }
    }
}

// Four members of the named axes. Even recipes stop at the first candidate, odd ones at the last; a repaired one runs one
// round at small scales, so that shots fail and the repair has work.
struct Recipe {
  int bits, fraction;
  std::string axes;
  gpu::Repair repair = gpu::Repair::None;
  bool layered = false;
};
void run_axes(const std::vector<Recipe>& recipes, const std::vector<size_t>& calls, Tally& met) {
  const auto problem = cutoff_problem<float>();
  // A layered cohort of mixed axes takes each axis' members from the generator of that axis.
  const auto layers = [&](SerialEnsembleAxis axis) { return SerialScheduleEnsemble<float>::generate_layered_members(problem.h, 2, 69, axis); };
  const auto h = layers(kHorizontal), v = layers(kVertical);
  const auto layered = layered_detail::generate_members_for_axes<float>(problem.h, 4, 69, {kHorizontal, kVertical, kVertical, kHorizontal});
  const Members by_axis{h[0], v[0], v[1], h[1]};
  for (size_t m = 0; m < 4; ++m) expect(layered.at(m).axis == by_axis[m].axis && layered[m].order == by_axis[m].order, "layered members of each axis");
  for (size_t index = 0; index < recipes.size(); ++index) {
    const Recipe& recipe = recipes[index];
    const bool odd = index % 2, repaired = recipe.repair != gpu::Repair::None;
    auto o = cohort<float>({}, repaired ? 1 : 5, odd ? 4 : 1, recipe.bits, recipe.fraction);
    for (int m : {0, 1, 2, 3}) o.members.push_back(member(problem.h, at(recipe.axes, m) == 'V', m));
    std::reverse(o.members[1].order.begin(), o.members[1].order.end());
    if (recipe.layered) o.members = layered;
    o.member_min_sum_normalizations = repaired ? std::vector<float>{.125F, .25F, .75F, 1.F} : std::vector<float>{.5F, .75F, 1.F, .875F};
    o.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
    o.repair = recipe.repair;
    o.score_arithmetic = odd ? SerialEnsembleScoreArithmetic::Double : SerialEnsembleScoreArithmetic::Integer;
    o.gpu.chunk_shots = 17;
    o.gpu.cooperative_threads = odd ? 256 : 128;
    o.gpu.sticky_posterior = !odd;
    auto f = problem;
    if (repaired) f.prior[0] = -8;  // the failure row then has bits set
    panel(f, o, met, calls);
  }
}

#include "vertical_window.inc"
#include "deferred_rescan.inc"
#include "integer_bits.inc"
#include "launch_policy.inc"
#include "packed_shots.inc"
#include "member_cutoff.inc"
#include "secs.inc"

}  // namespace

int main(int argc, char** argv) {
  using gpu::Repair;
  static constexpr Run runs[] = {
      {"refill-f32", [](bool bounded) { run_refill<float>(0, bounded); }},
      {"refill-f64", [](bool bounded) { run_refill<double>(0, bounded); }},
      {"refill-integer", [](bool bounded) { run_refill<float>(8, bounded), run_refill<float>(16, bounded); }},
      {"large", [](bool) { run_large<float>(), run_large<double>(); }},
      {"failure-aggregate", [](bool bounded) { run_combined_row<float>(bounded), run_combined_row<double>(bounded); }},
      {"nonfinite", [](bool) { run_saturated<float>(), run_saturated<double>(); }},
      {"clusters", [](bool) { run_clusters<float>(false), run_clusters<double>(false); }},
      {"clusters-secs", [](bool) { run_clusters<float>(true), run_clusters<double>(true); }},
      {"every-layer", [](bool) { run_every_layer<float>(), run_every_layer<double>(); }},
      {"every-layer-optin", [](bool) { run_every_layer_optin(); }},
      {"sign-bytes", [](bool) { run_sign_bytes<float>(), run_sign_bytes<double>(); }},
      {"admission", [](bool) { run_admission(); }},
      {"warm-launch-attributes", [](bool) { run_warm_attributes(); }},
      {"vertical-window", [](bool) { run_vertical_window(); }},
      {"integer-vertical-window", [](bool bounded) { run_integer_vertical_window(bounded); }},
      {"m1-integer", [](bool) { run_one_integer_member(); }},
      {"layered-axes", [](bool) {
           Tally met;
           run_axes({{0, kOmitted, "HVVH", Repair::None, true}, {8, 4, "HVVH", Repair::None, true}, {16, 7, "HVVH", Repair::None, true}, {8, kOmitted, "HVVH", Repair::None, true},
                     {8, kOmitted, "HVVH", Repair::Lsd, true}, {8, kOmitted, "HVVH", Repair::Osd, true}}, {1, 3, 1}, met);
           met.expect_met({"a failed shot", "two failure rows that differ", "a cutoff before the budget", "a repaired shot of a batch"});
       }},
      {"mixed-axes", [](bool bounded) {
           Tally met;
           run_axes({{8, 0, "HVVH", Repair::None, true}, {8, 6, "VHVH"}, {8, 1, "VHVH", Repair::Lsd}, {8, 2, "VHVH", Repair::Osd}, {8, 3, "VHVH", Repair::Lsd},
                     {8, 4, "VHVH", Repair::Osd}, {8, 5, "VHVH"}, {8, 6, "VHVH"}, {8, 0, "HHHH"}, {8, 6, "VVVV"}},
                    bounded ? std::vector<size_t>{1, 18, 1} : std::vector<size_t>{1, 34, 18, 1}, met);
           met.expect_met({"a failed shot", "two failure rows that differ", "a cutoff before the budget", "a repaired shot", "a horizontal int8 member wins", "a vertical int8 member wins"});
       }},
      {"dense-f32", run_dense<float>},
      {"dense-f64", run_dense<double>},
      {"numerics", [](bool bounded) {
           Tally met;
           run_one_member_scale();
           run_scales<float>(bounded, met), run_scales<double>(bounded, met);
           met.expect_met({"a failed shot", "two failure rows that differ", "a cutoff before the budget", "a repaired shot"});
       }},
      {"deferred-rescan", run_deferred_rescan},
      {"integer-bits", [](bool) { run_integer_bits(); }},
      {"launch-policy", run_launch_policy},
      {"shot-slots", run_shot_slots},
      {"shot-words", [](bool) { run_shot_words(); }},
      {"member-cutoff", run_member_cutoff},
      {"secs", run_secs},
      {"secs-capped", run_secs_capped},
  };
  return make_run(runs, argc, argv);
}
