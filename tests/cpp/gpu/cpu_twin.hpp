// A cohort on both backends: its members, its options, the scalar CPU decoder with the same options, and the comparison
// of what a CUDA decoder publishes with it, shot by shot.
#pragma once

#include "runs.hpp"
#include "../support/csr_syndrome.hpp"
#include "../support/pcm_fixtures.hpp"

#include "ldpc/decoders/bp/gpu/bp_decoder.hpp"
#include "ldpc/decoders/core/gpu/runtime.hpp"
#include "ldpc/decoders/ensemble/gpu/ensemble_decoder.hpp"
#include "ldpc/decoders/pipelines/gpu/pipeline_decoder.hpp"
#include "ldpc/ldpc.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ldpc_test {

using Row = std::vector<std::uint8_t>;
using Rows = std::vector<Row>;
using Members = std::vector<ldpc::SerialEnsembleMember>;

template <class... Parts> std::string text(const Parts&... parts) {
  std::ostringstream out;
  (out << ... << parts);
  return out.str();
}

// Row `row` of rows of `width` entries, one after another.
template <class T> std::vector<T> cut(const std::vector<T>& rows, std::size_t row, std::size_t width) {
  const auto first = rows.begin() + static_cast<std::ptrdiff_t>(row * width);
  return {first, first + static_cast<std::ptrdiff_t>(width)};
}
template <class T> std::vector<T> first(const std::vector<T>& rows, std::size_t entries) { return cut(rows, 0, entries); }
inline Row joined(const Rows& rows) {
  Row out;
  for (const Row& row : rows) out.insert(out.end(), row.begin(), row.end());
  return out;
}
inline Row repeated(const Row& row, std::size_t shots) { return joined(Rows(shots, row)); }

// `shots` targets, one after another from `first` on.
inline Row cycled(const Rows& targets, std::size_t shots, std::size_t first = 0) {
  Row out;
  for (std::size_t shot = 0; shot < shots; ++shot) {
    const Row& target = targets[(first + shot) % targets.size()];
    out.insert(out.end(), target.begin(), target.end());
  }
  return out;
}

// The least number up to `most` that `holds`, as every larger one does.
template <class Holds> std::size_t least_that(std::size_t most, Holds&& holds) {
  std::size_t below = 0;
  require(holds(most), "the largest number of a search holds");
  while (most - below > 1) {
    const std::size_t middle = below + (most - below) / 2;
    (holds(middle) ? most : below) = middle;
  }
  return most;
}

// Each entry of a random matrix is set with probability a quarter.
inline ldpc::PCM random_matrix(std::mt19937& rng, int checks, int bits) {
  return pcm_where(checks, bits, [&](int, int) { return rng() % 4 == 0; });
}
// One more check without bits: a syndrome that sets it has no correction.
inline ldpc::PCM with_empty_check(const ldpc::PCM& h) {
  auto ptr = h.csr_ptr;
  ptr.push_back(ptr.back());
  return ldpc::PCM(h.check_count + 1, h.bit_count, ptr, h.csr_ind);
}
inline Row random_row(std::mt19937& rng, std::size_t size) {
  Row row(size);
  for (auto& bit : row) bit = rng() % 2;
  return row;
}
// The zero syndrome and 17 random ones.
inline Rows random_syndromes(const ldpc::PCM& h, std::mt19937& rng) {
  Rows rows{Row(std::size_t(h.check_count))};
  while (rows.size() < 18) rows.push_back(random_row(rng, std::size_t(h.check_count)));
  return rows;
}
// The 2^checks syndromes.
inline Rows all_syndromes(int checks) {
  Rows rows(std::size_t{1} << checks, Row(std::size_t(checks)));
  for (std::size_t id = 0; id < rows.size(); ++id)
    for (int check = 0; check < checks; ++check) rows[id][std::size_t(check)] = id >> check & 1;
  return rows;
}
// Priors k / unit, with k from -below to span - below - 1.
template <class T> std::vector<T> random_priors(std::mt19937& rng, int bits, unsigned span, int below, int unit) {
  std::vector<T> priors(static_cast<std::size_t>(bits));
  for (auto& prior : priors) prior = T(int(rng() % span) - below) / T(unit);
  return priors;
}

inline constexpr auto kHorizontal = ldpc::SerialEnsembleAxis::HorizontalChecks;
inline constexpr auto kVertical = ldpc::SerialEnsembleAxis::VerticalBits;
inline ldpc::BpSchedule schedule_of(bool vertical) {
  return vertical ? ldpc::BpSchedule::SerialVerticalBitwise : ldpc::BpSchedule::SerialHorizontalCheckwise;
}
// A member of the natural order, turned by `turn` places.
inline ldpc::SerialEnsembleMember member(const ldpc::PCM& h, bool vertical, int turn = 0) {
  ldpc::SerialEnsembleMember out{vertical ? kVertical : kHorizontal, std::vector<int>(std::size_t(vertical ? h.bit_count : h.check_count))};
  std::iota(out.order.begin(), out.order.end(), 0);
  if (!out.order.empty()) std::rotate(out.order.begin(), out.order.begin() + turn % int(out.order.size()), out.order.end());
  return out;
}
// Members of random orders; `vertical(m)` gives the axis of member m.
template <class Vertical> Members shuffled(const ldpc::PCM& h, int count, std::mt19937& rng, Vertical&& vertical) {
  Members out;
  for (int m = 0; m < count; ++m) {
    out.push_back(member(h, vertical(m)));
    std::shuffle(out.back().order.begin(), out.back().order.end(), rng);
  }
  return out;
}

// The message stores of T: the integer ones are of float32 alone.
template <class T> std::vector<int> stores() {
  return std::is_same_v<T, float> ? std::vector<int>{0, 8, 16} : std::vector<int>{0};
}

// The options of a cohort that stops at a complete round, as the CPU does.
template <class T>
ldpc::gpu::PipelineOptions<T> cohort(Members members, int budget, int limit = 1, int bits = 0, int fraction = 0) {
  ldpc::gpu::PipelineOptions<T> o;
  o.member_cutoff = ldpc::GpuMemberCutoff::CompleteRound;
  o.members = std::move(members);
  o.bp.max_iterations = budget;
  o.correction_limit = limit;
  o.gpu.message_bits = bits;
  if (bits) o.gpu.fractional_bits = fraction;
  return o;
}
// The same for the CPU. A cohort without a repair keeps the last posteriors for its failure row.
template <class T> ldpc::SerialEnsembleOptions<T> cpu_options(const ldpc::gpu::PipelineOptions<T>& o) {
  ldpc::SerialEnsembleOptions<T> cpu;
  cpu.bp = o.bp;
  cpu.correction_limit = o.correction_limit;
  cpu.score_arithmetic = o.score_arithmetic;
  cpu.failure_aggregate = o.failure_aggregate;
  if (o.gpu.message_bits) cpu.message_frac_bits = o.gpu.fractional_bits;
  if (o.gpu.message_bits == 8) cpu.message_precision = ldpc::SerialEnsembleMessagePrecision::Int8;
  if (o.gpu.message_bits == 16) {
    cpu.message_precision = ldpc::SerialEnsembleMessagePrecision::Int16;
    cpu.simd_mode = ldpc::SerialEnsembleSimdMode::Force;
  }
  if (o.repair == ldpc::gpu::Repair::None) cpu.llr_history = ldpc::LlrHistoryMode::Final;
  return cpu;
}

// Equal but for roundoff.
template <class T> bool close(const std::vector<T>& a, const std::vector<T>& b) {
  return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](T x, T y) {
    return std::abs(x - y) <= T(256) * std::numeric_limits<T>::epsilon() * std::max(T(1), std::abs(x));
  });
}

// The mean of the L2 unit rows of two posteriors, as a cohort hands it on for a failed shot: each term (P / d, or
// (P / scale) / -d where the norm leaves the normal range) summed in double from +0.
template <class T> std::vector<T> l2_unit_row(std::span<const T> a, std::span<const T> b) {
  std::vector<double> sum(a.size(), 0.0);
  for (const auto& row : {a, b}) {
    const double d = ldpc::serial_ensemble_l2_denominator(row.data(), int(row.size()));
    if (d == 0) continue;
    for (std::size_t bit = 0; bit < row.size(); ++bit)
      sum[bit] += d > 0 ? double(row[bit]) / d : double(row[bit]) * ldpc::ensemble_detail::l2_scaled_root_factor(d) / -d;
  }
  std::vector<T> out;
  for (const double total : sum) out.push_back(T(total * (1.0 / 2.0)));
  return out;
}
template <class T> std::vector<T> l2_unit_row(std::span<const T> row) { return l2_unit_row(row, row); }
template <class T> std::vector<T> l2_unit_row(const std::vector<T>& row) { return l2_unit_row(std::span<const T>(row)); }

// The scalar CPU decoder of a direct decoder's options.
template <class T> ldpc::BpDecoder<T> scalar_bp(const ldpc::PCM& h, ldpc::BpChannelInput<T> channel, const ldpc::BpOptions<T>& o) {
  ldpc::BpDecoder<T> cpu(h, std::move(channel), o.max_iterations, true, o.syndrome_check_interval, o.min_sum_offset, o.min_sum_normalization, o.min_sum_clamp,
                         0, 1, 0, nullptr, nullptr, o.schedule, o.check_update, o.layered);
  cpu.set_backend_request("scalar");
  return cpu;
}

// Work that a stream has captured.
class Capture {
 public:
  template <class Enqueue> Capture(cudaStream_t stream, Enqueue&& enqueue) : stream_(stream) {
    ldpc::gpu::capture_graph(stream, graph_, enqueue, "begin capture", "end capture", "instantiate");
  }
  void launch() { ldpc::gpu::check(cudaGraphLaunch(graph_.executable, stream_), "launch"); }
  int kernels() const {
    std::size_t count = 0;
    ldpc::gpu::check(cudaGraphGetNodes(graph_.graph, nullptr, &count), "count nodes");
    std::vector<cudaGraphNode_t> nodes(count);
    ldpc::gpu::check(cudaGraphGetNodes(graph_.graph, nodes.data(), &count), "nodes");
    return int(std::ranges::count_if(nodes, [](cudaGraphNode_t node) {
      cudaGraphNodeType type;
      ldpc::gpu::check(cudaGraphNodeGetType(node, &type), "node type");
      return type == cudaGraphNodeTypeKernel;
    }));
  }

 private:
  cudaStream_t stream_;
  ldpc::gpu::CudaGraph graph_;
};

// What a device decoder publishes for the shots of its last call; a direct one selects no member.
template <class T> struct Published {
  const std::vector<T>& posteriors;
  const Row& converged;
  const std::vector<int>& iterations;
  const std::vector<int>* selected;
};
template <class T> Published<T> published(const ldpc::gpu::Pipeline<T>& d) {
  return {d.posteriors(), d.converged(), d.iterations(), &d.selected_members()};
}
template <class T> Published<T> published(const ldpc::SerialScheduleEnsembleGpu<T>& d) {
  return {d.batch_posteriors(), d.batch_converged(), d.batch_iterations(), &d.batch_selected_members()};
}
template <class T> Published<T> published(const ldpc::BpDecoderGpu<T>& d) {
  return {d.batch_posteriors(), d.batch_converged(), d.batch_iterations(), nullptr};
}

// What the CPU gives for one shot.
template <class T> struct Answer {
  Row correction;
  std::vector<T> posterior;
  bool converged = false;
  int rounds = 0;
  int selected = -1;
};
template <class T> Answer<T> answer(ldpc::BpDecoder<T>& cpu, const Row& target) {
  Row correction = cpu.decode(target);
  return {std::move(correction), cpu.decoding_llrs, cpu.last_syndrome_satisfied, cpu.iterations_run};
}
// A failed shot's posterior is the row that a repair starts from.
template <class T> Answer<T> answer(ldpc::SerialScheduleEnsemble<T>& cpu, const Row& target) {
  Row correction = cpu.decode(target);
  return {std::move(correction), cpu.last_converged() ? cpu.last_posterior_llrs() : cpu.last_aggregate_llrs(), cpu.last_converged(), cpu.last_iters(),
          cpu.last_selected_member()};
}

// How the posteriors agree: but for roundoff, in value (0 is -0), or in every bit.
enum class Match { Close, Equal, Bits };
template <class T> bool matches(Match match, const std::vector<T>& a, const std::vector<T>& b) {
  return match == Match::Close ? close(a, b) : match == Match::Equal ? a == b : same_bits(a, b);
}

// Compares what the device publishes for one shot, and its row of the output, with the CPU.
template <class T>
void expect_shot(const Published<T>& got, std::span<const std::uint8_t> output, std::size_t shot, const Answer<T>& want,
                 Match match, const std::string& tag) {
  const auto check = [&](bool ok, const char* what) {
    ++checks_run;
    if (!ok) fail(text(tag, ", shot ", shot, ": ", what));
  };
  check(std::ranges::equal(output, want.correction), "output");
  check(bool(got.converged[shot]) == want.converged, "convergence");
  check(got.iterations[shot] == want.rounds, "rounds");
  if (got.selected) check((*got.selected)[shot] == want.selected, "selected member");
  if (!got.posteriors.empty()) check(matches(match, cut(got.posteriors, shot, want.posterior.size()), want.posterior), "posterior");
}

// The scalar CPU decoder of a pipeline's options (the int16 store has its vector route alone), and the repair of a failed
// shot, which solves the one row that the cohort hands on.
template <class T> class Twin {
 public:
  ldpc::SerialScheduleEnsemble<T> cpu;
  Match match = Match::Close;
  bool unit = false;        // the device publishes the raw row of a failed shot, whose L2 unit row the CPU keeps
  std::size_t repairs = 0;  // of the last call

  // Gives `o` the CPU's failure row and history. `history` keeps the CPU's default for a cohort without a repair too.
  Twin(const ldpc::PCM& h, const std::vector<T>& priors, ldpc::gpu::PipelineOptions<T>& o,
       const ldpc::PCM* logical = nullptr, bool history = false)
      : cpu(make(h, priors, o, history)), h_(h), logical_(logical), repair_(o.repair), osd_(h), lsd_(h) {
    o.llr_history = cpu.llr_history();
  }

  // The answer of the CPU for `target`, repaired where it fails.
  const Answer<T>& answer(const Row& target) {
    if (target == target_ && !answer_.correction.empty()) return answer_;
    target_ = target;
    answer_ = ldpc_test::answer(cpu, target);
    if (!answer_.converged && repair_ == ldpc::gpu::Repair::Osd) answer_.correction = osd_.solve(target, answer_.posterior);
    if (!answer_.converged && repair_ == ldpc::gpu::Repair::Lsd) answer_.correction = lsd_.solve(target, answer_.posterior);
    return answer_;
  }

  // Compares a call that the device has made with the CPU, shot by shot.
  template <class Device>
  void compare(const Device& device, const Row& input, const Row& output, bool want_logical, const std::string& tag) {
    const auto checks = std::size_t(h_.check_count);
    const std::size_t shots = input.size() / checks, width = output.size() / std::max(shots, std::size_t{1});
    const Published<T> got = published(device);
    repairs = 0;
    for (std::size_t shot = 0; shot < shots; ++shot) {
      const Row target = cut(input, shot, checks);
      const Answer<T>& found = answer(target);
      const bool failed = !found.converged && repair_ != ldpc::gpu::Repair::None;
      repairs += failed;
      const auto bits = std::span(output).subspan(shot * width, width);
      if (!want_logical && !unit) {
        expect_shot(got, bits, shot, found, match, tag);
      } else {
        Answer<T> want = found;
        if (want_logical) want.correction = syndrome_of(*logical_, found.correction);
        if (unit && !found.converged) {
          expect(matches(match, l2_unit_row(cut(got.posteriors, shot, found.posterior.size())), found.posterior), tag + ": unit row");
          want.posterior = cut(got.posteriors, shot, found.posterior.size());
        }
        expect_shot(got, bits, shot, want, match, tag);
      }
      if constexpr (requires { device.satisfied(); })
        expect(bool(device.satisfied()[shot]) == (syndrome_of(h_, found.correction) == target), tag + ": satisfaction");
    }
    if constexpr (requires { device.repair_invocations(); }) {
      expect_equal(device.repair_invocations(), repairs, tag + ": repairs");
      if (shots) expect(device.posteriors().empty() != device.options().collect_posteriors, tag + ": collected posteriors");
    }
  }

  // Decodes the shots of `input` on the device and compares them; returns the output.
  template <class Device> Row decode(Device& device, const Row& input, bool want_logical, const std::string& tag) {
    const std::size_t shots = input.size() / std::size_t(h_.check_count);
    Row output(shots * std::size_t(want_logical ? logical_->check_count : h_.bit_count));
    if constexpr (requires { device.repair_invocations(); }) device.batch_decode_flat(input, shots, output, want_logical, false);
    else device.batch_decode_flat(input, shots, output);
    compare(device, input, output, want_logical, tag);
    return output;
  }

 private:
  static ldpc::SerialScheduleEnsemble<T> make(const ldpc::PCM& h, const std::vector<T>& priors,
                                              ldpc::gpu::PipelineOptions<T>& o, bool history) {
    o.failure_aggregate = ldpc::SerialEnsembleFailureAggregate::FirstTwo;
    auto options = cpu_options(o);
    if (history) options.llr_history = ldpc::LlrHistoryMode::RoundMinimum;
    ldpc::SerialScheduleEnsemble<T> cpu(h, ldpc::BpChannelInput<T>::from_llrs(priors), o.members, options);
    if (o.gpu.message_bits != 16) cpu.set_backend_request("scalar");
    return cpu;
  }

  const ldpc::PCM& h_;
  const ldpc::PCM* logical_;
  ldpc::gpu::Repair repair_;
  ldpc::OsdDecoder<T> osd_;
  ldpc::LsdDecoder<T> lsd_;
  Row target_;
  Answer<T> answer_;
};

// Two pipelines publish the same for their last calls; one that collects no posteriors, none.
template <class T> void expect_same_state(const ldpc::gpu::Pipeline<T>& found, const ldpc::gpu::Pipeline<T>& want, const std::string& tag) {
  expect(found.converged() == want.converged() && found.satisfied() == want.satisfied(), tag + ": convergence, satisfaction");
  expect(found.iterations() == want.iterations(), tag + ": rounds");
  expect(found.selected_members() == want.selected_members() && found.candidate_scores() == want.candidate_scores(), tag + ": selected members, scores");
  expect(found.options().collect_posteriors ? found.posteriors() == want.posteriors() : found.posteriors().empty(), tag + ": posteriors");
  expect_equal(found.repair_invocations(), want.repair_invocations(), tag + ": repairs");
}
// Decodes a call on `first` and on each of the others, which publish the same. Returns the output.
template <class T>
Row expect_same_call(ldpc::gpu::Pipeline<T>& first, std::initializer_list<ldpc::gpu::Pipeline<T>*> others, const Row& input,
                     std::size_t shots, bool want_logical, const std::string& tag) {
  Row expected(shots * std::size_t(want_logical ? first.logical_count() : first.bit_count()));
  first.batch_decode_flat(input, shots, expected, want_logical, false);
  for (auto* other : others) {
    Row output(expected.size(), std::uint8_t(0xa5));
    other->batch_decode_flat(input, shots, output, want_logical, false);
    expect(output == expected, tag + ": output");
    expect_same_state(*other, first, tag);
  }
  return expected;
}

// Two equal checks and one without bits, so that some syndromes have no correction. The syndromes differ in what fails.
template <class T> struct SmallCode {
  const ldpc::PCM h{4, 5, {0, 2, 4, 6, 6}, {0, 1, 1, 2, 0, 1}}, logical{2, 5, {0, 2, 4}, {0, 3, 1, 4}};
  const std::vector<T> prior{0, 1, 2, -1, 3};
  const Rows targets{{0, 0, 0, 0}, {1, 0, 1, 0}, {1, 1, 1, 0}, {0, 1, 0, 0}, {0, 0, 0, 1}};
};

// Eight orders of one matrix. On `target` members 0 and 7 converge in round 3, the first, and 7 costs less. On `late` the
// members converge in rounds 2, 5, 1, never, 3, 2, 2 and 3, and member 1 costs less than member 2, the first.
template <class T> struct CutoffFixture {
  const ldpc::PCM h{7, 13, {0, 4, 8, 12, 16, 20, 24, 28}, {1, 2, 3, 4, 0, 1, 9, 12, 2, 5, 10, 11, 8, 9, 10, 11, 0, 2, 4, 8, 4, 5, 7, 9, 0, 7, 8, 12}};
  const std::vector<T> priors{T(1), T(.875), T(1), T(1.75), T(.5), T(1.25), T(1.25), T(.5), T(1.5), T(1.75), T(1.375), T(1.125), T(.125)};
  const Row target{1, 1, 0, 1, 1, 0, 1}, late{0, 0, 0, 0, 1, 0, 0};
  const std::vector<std::vector<int>> orders{{2, 6, 0, 5, 1, 3, 4}, {2, 4, 6, 3, 5, 1, 0}, {2, 0, 3, 4, 5, 1, 6}, {5, 2, 1, 4, 0, 3, 6},
                                             {6, 0, 4, 1, 2, 5, 3}, {2, 1, 3, 0, 6, 5, 4}, {6, 2, 3, 0, 5, 1, 4}, {3, 0, 6, 5, 4, 1, 2}};
  Members members(int count) const {
    Members out;
    for (int m = 0; m < count; ++m) out.push_back({kHorizontal, orders[std::size_t(m % 8)]});
    return out;
  }
};

// The route that a pipeline's ensemble takes for the first chunk of a call, or another field of the call's record.
template <class T> std::string route(const ldpc::gpu::Pipeline<T>& pipeline, std::size_t shots, const std::string& field = "head.route",
                                     bool logical = false) {
  for (const auto& [key, value] : pipeline.execution_record(shots, logical).fields)
    if (key == field) return value;
  return {};
}

}  // namespace ldpc_test
