// The history of a BP decoder with a repair on CUDA (`LlrHistoryMode::RoundMinimum`): the repair of a failed shot reads the least
// posterior of each bit over all rounds. The reference runs BP once at each budget up to the last and folds what it publishes; the
// integer stores are held to the CPU's decoders. Batches, single shots, and shots on clusters.
#include "cpu_twin.hpp"

#include "ldpc/decoders/core/channel_llr.hpp"
#include "ldpc/decoders/core/llr_history.hpp"
#include "ldpc/decoders/lsd/gpu/lsd_decoder.hpp"
#include "ldpc/decoders/osd/gpu/osd_decoder.hpp"
#include "ldpc/decoders/pipelines/bp_simd_lsd_decoder.hpp"
#include "ldpc/decoders/pipelines/bp_simd_osd_decoder.hpp"

using namespace ldpc;
using namespace ldpc_test;
bool cluster_build();  // cluster_build.cu: the device and this build's image both take clusters

namespace {

constexpr BpSchedule kSchedules[] = {BpSchedule::SerialHorizontalCheckwise, BpSchedule::Flooding, BpSchedule::SingleScanFlooding,
                                     BpSchedule::SerialVerticalBitwise};
Tally met;

// `waves` waves of `rows` rows of `weight` bits each, which share no bit within a wave.
PCM waves_of(std::mt19937& rng, int waves, int rows, int weight, int bits) {
  std::vector<std::vector<int>> out;
  std::vector<int> columns(static_cast<size_t>(bits));
  std::iota(columns.begin(), columns.end(), 0);
  for (int wave = 0; wave < waves; ++wave) {
    std::shuffle(columns.begin(), columns.end(), rng);
    for (auto row = columns.begin(); row != columns.begin() + rows * weight; row += weight) {
      std::sort(row, row + weight);
      out.emplace_back(row, row + weight);
    }
  }
  return pcm_from_rows(bits, out);
}

struct Problem {
  PCM h;
  std::vector<double> probabilities{};
  Row syndromes{};
  size_t shots;
  size_t bits() const { return size_t(h.bit_count); }
  Row target(size_t shot) const { return cut(syndromes, shot, size_t(h.check_count)); }
  template <class T> std::vector<T> llrs() const {
    std::vector<T> out;
    for (const double p : probabilities) out.push_back(channel_detail::bsc_prob_to_llr_prevalidated(T(p)));
    return out;
  }
};
Problem problem(std::mt19937& rng, PCM h, size_t shots, double rate) {
  Problem out{.h = std::move(h), .shots = shots};
  std::uniform_real_distribution<double> spread(.5, 1.5), draw(0, 1);
  for (size_t bit = 0; bit < out.bits(); ++bit) out.probabilities.push_back(rate * spread(rng));
  Row errors;
  for (size_t shot = 0; shot < shots; ++shot)
    for (const double p : out.probabilities) errors.push_back(draw(rng) < p);
  out.syndromes = syndromes_of(out.h, errors);
  return out;
}

// What BP publishes at its budget, and the fold of the posteriors of every budget up to it. A budget of zero has the priors.
template <class T> struct Rounds {
  Row corrections, converged;
  std::vector<T> last, least;
  Rounds(const Problem& p, const gpu::PipelineOptions<T>& o) : corrections(p.shots * p.bits()) {
    auto bp = o.bp;
    for (int budget = std::min(1, o.bp.max_iterations); budget <= o.bp.max_iterations; ++budget) {
      bp.max_iterations = budget;
      BpDecoderGpu<T> device(p.h, p.llrs<T>(), bp, o.gpu);
      device.batch_decode_flat(p.syndromes, p.shots, corrections);
      converged = device.batch_converged();
      last = device.batch_posteriors();
      if (least.empty()) least = last;
      for (size_t i = 0; i < last.size(); ++i) least[i] = history_min(least[i], last[i]);
    }
  }
};

// A decoder without the history and one with it: the corrections that `wanted(mode)` gives, one repair a failed shot, and the
// posteriors of the last round.
template <class T, class Wanted> void expect_modes(const Problem& p, gpu::PipelineOptions<T> o, Wanted&& wanted, const std::string& tag) {
  Row corrections[2];
  std::vector<T> posteriors;
  for (auto mode : {LlrHistoryMode::Final, LlrHistoryMode::RoundMinimum}) {
    const bool history = mode == LlrHistoryMode::RoundMinimum;
    const auto name = tag + (history ? ", history" : ", last round");
    const Row& want = corrections[history] = wanted(mode);
    o.llr_history = mode;
    gpu::Pipeline<T> device(p.h, p.llrs<T>(), o);
    Row output(want.size()), single(p.bits());
    device.batch_decode_flat(p.syndromes, p.shots, output, false, false);
    expect(output == want, name + ": corrections");
    expect_equal(device.repair_invocations(), size_t(std::ranges::count(device.converged(), 0)), name + ": repairs");
    if (history) expect(device.posteriors() == posteriors, name + ": the published posteriors");
    posteriors = device.posteriors();
    for (size_t shot = 0; shot < std::min(p.shots, size_t{6}); ++shot) {
      device.decode(p.target(shot), single);
      expect(single == cut(want, shot, p.bits()), text(name, ": shot ", shot, " alone"));
    }
  }
  for (size_t shot = 0; shot < p.shots; ++shot) met("a correction that the history changes", cut(corrections[0], shot, p.bits()) != cut(corrections[1], shot, p.bits()));
  expect(o.bp.max_iterations || corrections[0] == corrections[1], tag + ": a budget of zero hands over the priors");
}

// The floating stores: the repair of the folded rows on the device.
template <class T> void expect_floating(const Problem& p, const gpu::PipelineOptions<T>& o, const std::string& tag) {
  const Rounds<T> rounds(p, o);
  OsdDecoderGpu<T> osd(p.h);
  LsdDecoderGpu<T> lsd(p.h, o.lsd);
  expect_modes(p, o, [&](LlrHistoryMode mode) {
    Row out = rounds.corrections;
    for (size_t shot = 0; shot < p.shots; ++shot) {
      if (rounds.converged[shot]) continue;
      const auto soft = cut(mode == LlrHistoryMode::Final ? rounds.last : rounds.least, shot, p.bits());
      const Row fixed = o.repair == gpu::Repair::Osd ? osd.solve(p.target(shot), soft) : lsd.solve(p.target(shot), soft);
      std::copy(fixed.begin(), fixed.end(), out.begin() + std::ptrdiff_t(shot * p.bits()));
    }
    return out;
  }, tag);
}

// The integer stores: the CPU's decoder of the same format.
template <class Cpu> Row cpu_corrections(const Problem& p, const gpu::PipelineOptions<float>& o, LlrHistoryMode mode) {
  const auto llrs = p.llrs<float>();
  const int width = o.gpu.integer_bits == ensemble_simd::kIntegerBitsFillWidth ? 0 : o.gpu.integer_bits + 1 + o.gpu.fractional_bits;
  Cpu cpu(p.h, {llrs.begin(), llrs.end()}, true, o.bp.max_iterations, o.gpu.fractional_bits, 0., 1, width, double(o.bp.min_sum_normalization), {},
          o.bp.schedule, mode);
  Row out(p.shots * p.bits());
  std::vector<int> rounds(p.shots);
  cpu.batch_decode_flat(p.syndromes.data(), p.shots, out.data(), rounds.data(), 1);
  return out;
}
// The rows that BP itself keeps: the fold for a failed shot, and nothing written for one that converged.
void expect_kept_rows(const Problem& p, const gpu::PipelineOptions<float>& o, const std::string& tag) {
  const Rounds<float> rounds(p, o);
  BpDecoderGpu<float> device(p.h, p.llrs<float>(), o.bp, o.gpu);
  device.prepare_history();
  const size_t bits = p.shots * p.bits();
  gpu::Stream stream;
  gpu::Buffer<uint8_t> targets, corrections, converged;
  gpu::Buffer<float> posteriors, kept;
  gpu::Buffer<int> iterations;
  std::vector<float> rows(bits, std::numeric_limits<float>::quiet_NaN());
  Row done(p.shots);
  targets.upload(p.syndromes.data(), p.syndromes.size(), stream), kept.upload(rows.data(), bits, stream);
  corrections.reserve(bits), posteriors.reserve(bits), converged.reserve(p.shots), iterations.reserve(p.shots);
  device.decode_device(targets.data(), corrections.data(), posteriors.data(), converged.data(), iterations.data(), p.shots, static_cast<cudaStream_t>(stream), kept.data());
  kept.download(rows.data(), bits, stream), converged.download(done.data(), p.shots, stream);
  stream.synchronize();
  for (size_t shot = 0; shot < p.shots; ++shot) {
    const auto row = cut(rows, shot, p.bits());
    met(done[shot] ? "a converged shot beside a history" : "a failed shot beside a history");
    expect(done[shot] ? std::ranges::all_of(row, [](float v) { return std::isnan(v); }) : same_bits(row, cut(rounds.least, shot, p.bits())),
           text(tag, ": the row that shot ", shot, " keeps"));
  }
}
void expect_integer(const Problem& p, const gpu::PipelineOptions<float>& o, const std::string& tag) {
  const bool osd = o.repair == gpu::Repair::Osd;
  expect_modes(p, o, [&](LlrHistoryMode mode) {
    if (o.gpu.message_bits == 8) return osd ? cpu_corrections<BpSimdOsdDecoder<int8_t>>(p, o, mode) : cpu_corrections<BpSimdLsdDecoder<int8_t>>(p, o, mode);
    return osd ? cpu_corrections<BpSimdOsdDecoder<int16_t>>(p, o, mode) : cpu_corrections<BpSimdLsdDecoder<int16_t>>(p, o, mode);
  }, tag);
  if (o.bp.max_iterations) expect_kept_rows(p, o, tag);
}

// A shot alone and a call of four take clusters, with the history as without it; float32 the widest.
template <class T> void expect_clusters(const Problem& p, const gpu::PipelineOptions<T>& o, const std::string& tag) {
  BpDecoderGpu<T> device(p.h, p.llrs<T>(), o.bp, o.gpu);
  device.prepare_history();
  const auto plain = device.staging_info(), history = device.history_staging_info();
  if (!cluster_build()) {
    std::cout << "SKIP(cluster) round-minimum " << tag << '\n';
    expect(!plain.clustered(1) && !history.clustered(1), tag + ": one block without clusters");
  } else if (o.gpu.message_bits) {
    expect(plain.clustered(1) && history.clustered(1), tag + ": clusters");
  } else if constexpr (std::is_same_v<T, float>) {
    expect(plain.one_shot_cluster_blocks == 16 && history.one_shot_cluster_blocks == 16, tag + ": clusters of 16 blocks");
    expect(plain.clustered(4) && plain.cluster_blocks(4) == history.cluster_blocks(4), tag + ": clusters of a small call");
  }
}

template <class T> gpu::PipelineOptions<T> options(BpSchedule schedule, gpu::Repair repair, int budget, int bits = 0, double normalization = .875) {
  auto o = cohort<T>({}, budget, 1, bits, bits == 8 ? 2 : 6);
  o.bp.schedule = schedule;
  o.bp.min_sum_normalization = T(normalization);
  if (bits) o.gpu.sticky_posterior = schedule != BpSchedule::Flooding && schedule != BpSchedule::SingleScanFlooding;
  o.repair = repair;
  return o;
}

template <class T> void run_floating(bool bounded) {
  std::mt19937 rng(0x5eed + sizeof(T));
  const auto small = problem(rng, waves_of(rng, 48, 1, 9, 112), 40, .06);
  for (auto schedule : kSchedules) for (auto update : {BpCheckUpdate::MinSum, BpCheckUpdate::ProductSum}) for (auto repair : {gpu::Repair::Osd, gpu::Repair::Lsd})
    for (int budget : {0, 7}) {
      if (bounded && (update != BpCheckUpdate::MinSum || !budget)) continue;
      auto o = options<T>(schedule, repair, budget, 0, .75);
      o.bp.check_update = update;
      o.gpu.allow_approximate_math = update == BpCheckUpdate::ProductSum;
      o.gpu.chunk_shots = 16;
      expect_floating(small, o, text("schedule ", int(schedule), " update ", int(update), " repair ", int(repair), " budget ", budget));
    }
  // More than three shots a multiprocessor: float32 keeps one record a row in place of a message an edge.
  auto wide = options<T>(kSchedules[0], gpu::Repair::Osd, 7, 0, .75);
  wide.gpu.chunk_shots = 1024;
  expect_floating(problem(rng, waves_of(rng, 48, 1, 9, 112), 640, .06), wide, "a wide batch");
  const auto sparse = problem(rng, waves_of(rng, 9000, 1, 6, 9000), 4, .09), heavy = problem(rng, waves_of(rng, 4, 512, 12, 6144), 4, .04);
  for (int c = 0; c < 4; ++c) {
    const auto o = options<T>(c < 2 ? kSchedules[1 + c] : kSchedules[0], c == 2 ? gpu::Repair::Osd : gpu::Repair::Lsd, c < 2 ? 8 : 12);
    const auto tag = text("clusters, schedule ", int(o.bp.schedule), " repair ", int(o.repair));
    expect_clusters(c < 2 ? sparse : heavy, o, tag);
    expect_floating(c < 2 ? sparse : heavy, o, tag);
  }
  auto ratios = options<T>(BpSchedule::Flooding, gpu::Repair::Osd, 3);
  ratios.bp.check_update = BpCheckUpdate::ProductSumProbabilityRatios;
  ratios.llr_history = LlrHistoryMode::RoundMinimum;
  expect_refusal([&] { gpu::Pipeline<T>(small.h, small.llrs<T>(), ratios); }, "llr_history RoundMinimum needs");
}

// Every schedule at the whole width of the store, and each route of a launch at a narrower one too: a horizontal launch of many shots,
// the rows of vertical waves in device memory, and clusters.
void run_integer(bool bounded) {
  std::mt19937 rng(0x1a7e9);
  const auto small = problem(rng, waves_of(rng, 48, 1, 9, 112), 40, .06), batch = problem(rng, waves_of(rng, 48, 1, 9, 112), 640, .06);
  const auto heavy = problem(rng, waves_of(rng, 4, 512, 12, 6144), 4, .04);
  for (int bits : {8, 16}) for (bool narrow : {false, true}) {
    const auto made = [&](BpSchedule schedule, gpu::Repair repair, int budget) {
      auto o = options<float>(schedule, repair, budget, bits);
      if (narrow) o.gpu.integer_bits = bits == 8 ? 3 : 7;
      return o;
    };
    const auto tag = text("int", bits, narrow ? ", narrow" : "");
    for (auto schedule : kSchedules) for (auto repair : {gpu::Repair::Osd, gpu::Repair::Lsd}) for (int budget : {0, 7}) {
      if (narrow ? !budget || repair == gpu::Repair::Lsd : bounded && !budget) continue;
      auto o = made(schedule, repair, budget);
      o.gpu.chunk_shots = 16;
      expect_integer(small, o, text(tag, ", schedule ", int(schedule), " repair ", int(repair), " budget ", budget));
    }
    auto wide = made(BpSchedule::SerialHorizontalCheckwise, gpu::Repair::Osd, 7);
    wide.gpu.chunk_shots = 1024;
    expect_integer(batch, wide, tag + ", a wide batch");
    auto vertical = made(BpSchedule::SerialVerticalBitwise, gpu::Repair::Osd, 7);
    vertical.gpu.bp_staging = GpuBpStaging::Global;
    expect_integer(small, vertical, tag + ", vertical waves in device memory");
    for (auto repair : {gpu::Repair::Osd, gpu::Repair::Lsd}) {
      const auto o = made(BpSchedule::SerialHorizontalCheckwise, repair, 12);
      expect_clusters(heavy, o, tag + ", clusters");
      expect_integer(heavy, o, text(tag, ", clusters, repair ", int(repair)));
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  return make_run([](bool bounded) {
    run_floating<float>(bounded), run_floating<double>(bounded);
    met.expect_met({"a correction that the history changes"});
    met = {};
    run_integer(bounded);
    met.expect_met({"a correction that the history changes", "a failed shot beside a history", "a converged shot beside a history"});
  }, argc, argv);
}
