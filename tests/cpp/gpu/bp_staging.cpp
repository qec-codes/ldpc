// BP on the device publishes the same bytes from shared and from device memory, on thread blocks of every width and on clusters
// of them, in a batch, alone and replayed. Device memory is the reference, and the CPU that of the flooding and vertical records.
#include "cpu_twin.hpp"

#include <bit>
#include <memory>

using namespace ldpc;
using namespace ldpc_test;

bool cluster_build();  // cluster_build.cu: the device and this build's image both take clusters

namespace {

constexpr auto kRows = BpSchedule::SerialHorizontalCheckwise, kColumns = BpSchedule::SerialVerticalBitwise;

size_t multiprocessors() {
  int count = 0;
  gpu::check(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, 0), "the number of multiprocessors");
  return size_t(count);
}

PCM strided_matrix(int bits, int rows, int degree) {
  std::vector<std::vector<int>> out;
  for (int row = 0; row < rows; ++row) {
    out.emplace_back();
    for (int edge = 0; edge < degree; ++edge) out.back().push_back((row * 7 + edge * 13) % bits);
  }
  return pcm_from_rows(bits, out);
}
// Layers whose rows cover disjoint runs of columns, each layer half a run beside the last: the waves of a layered order.
PCM tiled(int layers, int rows, int degree) {
  std::vector<std::vector<int>> out(size_t(layers * rows), std::vector<int>(size_t(degree)));
  for (int row = 0; row < layers * rows; ++row)
    for (int edge = 0; edge < degree; ++edge) out[size_t(row)][size_t(edge)] = (row % rows * degree + edge + row / rows * (degree / 2)) % (rows * degree);
  return pcm_from_rows(rows * degree, out);
}
// Syndromes of sparse errors, of which every seventh is zero.
Row syndromes(const PCM& h, size_t shots) {
  const auto bits = size_t(h.bit_count);
  Row errors(shots * bits);
  for (size_t shot = 1; shot <= shots; ++shot) for (size_t bit = 0; bit < bits; ++bit) errors[(shot - 1) * bits + bit] = shot % 7 != 0 && (bit * 17 + shot * 11) % 101 < 4;
  return syndromes_of(h, errors);
}
// The first check of every shot.
Row first_check(const PCM& h, size_t shots) {
  Row one(size_t(h.check_count));
  one[0] = 1;
  return repeated(one, shots);
}
template <class T> std::vector<T> priors_of(const PCM& h, int step = 97) {
  std::vector<T> out(size_t(h.bit_count), T(2.5));
  for (size_t bit = 0; bit < out.size(); bit += size_t(step)) out[bit] = T(-0.5);
  return out;
}
template <class T> BpOptions<T> options(BpSchedule schedule, int budget, bool layered = false) {
  BpOptions<T> o;
  o.schedule = schedule, o.max_iterations = budget, o.layered = layered;
  return o;
}
GpuOptions execution(GpuBpStaging staging, int bits = 0, int fraction = 6, size_t chunk = 4, int threads = 128) {
  GpuOptions o;
  o.bp_staging = staging, o.message_bits = bits, o.fractional_bits = fraction, o.chunk_shots = chunk, o.cooperative_threads = threads;
  return o;
}

template <class T> struct Payload {
  Row output, converged;
  std::vector<int> rounds;
  std::vector<T> posterior;
  // `count` shots from `shot` on.
  Payload shots(size_t shot, size_t count = 1) const {
    const auto part = [&](const auto& all) {
      const size_t width = all.size() / converged.size();
      const auto first = all.begin() + std::ptrdiff_t(shot * width);
      return std::remove_cvref_t<decltype(all)>(first, first + std::ptrdiff_t(count * width));
    };
    return {part(output), part(converged), part(rounds), part(posterior)};
  }
};
Row shots_of(const Row& input, const PCM& h, size_t shot, size_t count = 1) {
  const auto first = input.begin() + std::ptrdiff_t(shot * size_t(h.check_count));
  return {first, first + std::ptrdiff_t(count * size_t(h.check_count))};
}
template <class T> void expect_same(const Payload<T>& a, const Payload<T>& b, const std::string& tag) {
  expect(a.output == b.output && a.converged == b.converged && a.rounds == b.rounds, tag + ": corrections, convergence, rounds");
  expect(same_bits(a.posterior, b.posterior), tag + ": posteriors");
}
template <class T> Payload<T> decode(BpDecoderGpu<T>& decoder, const Row& input) {
  const size_t shots = input.size() / size_t(decoder.check_count());
  Payload<T> out{Row(shots * size_t(decoder.bit_count())), {}, {}, {}};
  decoder.batch_decode_flat(input, shots, out.output);
  out.converged = decoder.batch_converged(), out.rounds = decoder.batch_iterations(), out.posterior = decoder.batch_posteriors();
  return out;
}
// A shot converges where its correction has its syndrome.
template <class T> Payload<T> decode_proved(const PCM& h, BpDecoderGpu<T>& decoder, const Row& input, const std::string& tag) {
  auto out = decode(decoder, input);
  const Row found = syndromes_of(h, out.output);
  for (size_t shot = 0; shot < out.converged.size(); ++shot) expect((shots_of(found, h, shot) == shots_of(input, h, shot)) == bool(out.converged[shot]), tag + ": proof");
  return out;
}
// A batch whose shots `alone` give the same without the others; returns it.
template <class T> Payload<T> decode_alone(const PCM& h, BpDecoderGpu<T>& decoder, const Row& input, const std::vector<size_t>& alone, const std::string& tag) {
  auto batch = decode(decoder, input);
  for (size_t shot : alone) expect_same(batch.shots(shot), decode(decoder, shots_of(input, h, shot)), text(tag, ", shot ", shot, " alone"));
  return batch;
}

// A captured call of `shots` shots on a decoder that has made one as large.
template <class T> class Replay {
 public:
  Replay(BpDecoderGpu<T>& decoder, size_t shots) : checks_(size_t(decoder.check_count())), bits_(size_t(decoder.bit_count())), shots_(shots) {
    input_.reserve(shots * checks_), output_.reserve(shots * bits_), posterior_.reserve(shots * bits_), converged_.reserve(shots), rounds_.reserve(shots);
    capture_ = std::make_unique<Capture>(stream_, [&] {
      decoder.decode_device(input_.data(), output_.data(), posterior_.data(), converged_.data(), rounds_.data(), shots, static_cast<cudaStream_t>(stream_));
    });
  }
  Payload<T> operator()(const Row& input) {
    Payload<T> out{Row(shots_ * bits_), Row(shots_), std::vector<int>(shots_), std::vector<T>(shots_ * bits_)};
    input_.upload(input.data(), input.size(), stream_);
    capture_->launch();
    output_.download(out.output.data(), out.output.size(), stream_);
    converged_.download(out.converged.data(), shots_, stream_);
    rounds_.download(out.rounds.data(), shots_, stream_);
    posterior_.download(out.posterior.data(), out.posterior.size(), stream_);
    stream_.synchronize();
    return out;
  }

 private:
  gpu::Stream stream_;
  gpu::Buffer<std::uint8_t> input_, output_, converged_;
  gpu::Buffer<T> posterior_;
  gpu::Buffer<int> rounds_;
  size_t checks_, bits_, shots_;
  std::unique_ptr<Capture> capture_;
};

// Horizontal orders in every message format, on blocks of three widths; and what is staged.
template <class T> void run_formats(bool quick) {
  const auto h = strided_matrix(83, 17, 8);
  std::vector<T> priors(83, T(2));
  priors[2] = T(-3), priors[3] = -T(0), priors[4] = T(0);
  const Row input = syndromes(h, 19);
  std::vector<std::pair<int, int>> formats{{0, 6}};
  if (std::is_same_v<T, float>) {
    for (int fraction = 5; fraction <= 8; ++fraction) if (!quick || fraction == 6) formats.emplace_back(16, fraction);
    for (int fraction = 0; fraction <= 6; ++fraction) if (!quick || fraction == 2) formats.emplace_back(8, fraction);
  }
  for (const auto& [bits, fraction] : formats) for (bool layered : {false, true}) {
    const auto o = options<T>(kRows, 4, layered);
    BpDecoderGpu<T> global(h, priors, o, execution(GpuBpStaging::Global, bits, fraction, 7, 32));
    const auto want = decode_proved(h, global, input, "device memory");
    for (int threads : {32, 64, 128}) {
      const auto tag = text("int", bits, " with ", fraction, " bits, layered ", layered, ", ", threads, " threads");
      BpDecoderGpu<T> automatic(h, priors, o, execution(GpuBpStaging::Auto, bits, fraction, 7, threads));
      const auto info = automatic.staging_info();
      // An integer state is staged whole. A float order stays in device memory, but for the parities of a busy float32 one.
      const size_t state = size_t(bits / 8) * size_t(h.bit_count + h.edge_count), parities = gpu::bp_parity_bytes(h.check_count);
      expect_equal(std::string(info.mode), std::string(bits ? "posterior_messages" : "global"), tag);
      expect(info.dynamic_shared_bytes == state || (!bits && std::is_same_v<T, float> && info.dynamic_shared_bytes == parities), tag + ": shared bytes");
      expect(info.registers_per_thread > 0 && info.resident_blocks_per_sm > 0, tag + ": resources");
      // The widest block, a power of two, serves a small launch only where it is wider than the given one.
      expect(info.wide_threads >= 32 && info.wide_threads <= 1024 && std::has_single_bit(unsigned(info.wide_threads)) && (!info.wide_shots || info.wide_threads > threads), tag + ": widest block");
      for (bool after_one : {false, false, true}) {
        if (after_one) decode(automatic, shots_of(input, h, 0));
        expect_same(want, decode(automatic, input), tag);
      }
      expect_equal(automatic.device_workspace_bytes(), global.device_workspace_bytes(), tag + ": device memory");
    }
  }
  BpDecoderGpu<T> global(h, priors, options<T>(kColumns, 3), execution(GpuBpStaging::Global)), automatic(h, priors, options<T>(kColumns, 3), execution(GpuBpStaging::Auto));
  expect_equal(std::string(automatic.staging_info().mode), std::string("rows"), "a vertical order");
  expect_same(decode(global, input), decode(automatic, input), "a vertical order");
}

// A busy order, of waves of 13 rows: a float32 decoder holds the parities of its checks. A member of a vertical decoder's model
// has none and walks the rows at every check, a float64 decoder too. An int8 state of 16 KiB is staged, and replays.
void run_busy_order() {
  const auto h = strided_matrix(4096, 512, 24);
  const std::vector<float> priors(4096, 2.F);
  const Row input = syndromes(h, 3);
  const auto o = options<float>(kRows, 3);
  const auto automatic = execution(GpuBpStaging::Auto);
  const auto expect_staged = [](const auto& decoder, const char* mode, size_t bytes) {
    expect(std::string(decoder.staging_info().mode) == mode && decoder.staging_info().dynamic_shared_bytes == bytes, text("a busy order, staged as ", mode, " in ", bytes, " bytes"));
  };
  BpDecoderGpu<float> floating(h, priors, o, automatic), vertical(h, priors, options<float>(kColumns, 3), automatic);
  auto member = vertical.shared_member(o, {}, automatic);
  expect_staged(floating, "global", gpu::bp_parity_bytes(512));
  expect_staged(member, "global", 0);
  expect_staged(BpDecoderGpu<double>(h, std::vector<double>(4096, 2), options<double>(kRows, 3), automatic), "global", 0);
  expect_same(decode(member, input), decode(floating, input), "a busy order without parities");
  BpDecoderGpu<float> global(h, priors, o, execution(GpuBpStaging::Global, 8, 2)), staged(h, priors, o, execution(GpuBpStaging::Auto, 8, 2));
  expect_staged(staged, "posterior_messages", 4096 + 512 * 24);
  const auto want = decode(global, input);
  expect_same(want, decode(staged, input), "a busy int8 order");
  Replay<float> replay(staged, 3);
  for (int turn = 0; turn < 2; ++turn) expect_same(want, replay(input), "a busy int8 order, replayed");
}

// A shot too wide for one block takes a cluster of them, in horizontal waves of each format and in a flooding round, and so does
// each shot of a small call. Without clusters every shot takes one block, and the same comparisons hold.
template <class T> void run_clusters(bool quick) {
  const bool clusters = cluster_build();
  if (!clusters) std::cout << "SKIP(cluster) bp-staging one-shot-cluster: the one-block route is checked instead\n";
  const auto h = quick ? tiled(4, 256, 32) : tiled(6, 512, 48);
  const auto priors = priors_of<T>(h);
  const size_t shots = quick ? 4 : 24, processors = multiprocessors();
  Row input = syndromes(h, shots);
  std::fill_n(input.begin(), h.check_count, 0);
  for (auto schedule : {kRows, BpSchedule::Flooding, BpSchedule::SingleScanFlooding}) for (int bits : schedule == kRows ? stores<T>() : std::vector<int>{0})
    for (const auto& [budget, interval] : {std::pair{6, 1}, std::pair{6, 3}, std::pair{0, 1}}) {
      const auto tag = text("clusters, schedule ", int(schedule), ", int", bits, ", ", budget, " rounds, checked every ", interval);
      auto o = options<T>(schedule, budget, schedule == kRows);
      o.syndrome_check_interval = interval;
      auto gpu = execution(GpuBpStaging::Global, bits, bits == 8 ? 2 : 6, GpuOptions{}.chunk_shots, GpuOptions{}.cooperative_threads);
      BpDecoderGpu<T> block(h, priors, o, gpu);
      gpu.bp_staging = GpuBpStaging::Auto;
      BpDecoderGpu<T> cluster(h, priors, o, gpu);
      const auto info = cluster.staging_info();
      expect_equal(block.staging_info().one_shot_cluster_blocks, 1, tag + ": device memory takes one block");
      expect(clusters ? info.one_shot_cluster_blocks > 1 && info.one_shot_cluster_threads > 0 : info.one_shot_cluster_blocks == 1, tag + ": a wide shot");
      const auto want = budget ? decode_proved(h, block, input, tag) : decode(block, input);
      for (size_t shot = 0; shot < shots; ++shot) {
        const Row one = shots_of(input, h, shot);
        expect_same(decode(block, one), decode(cluster, one), text(tag, ", shot ", shot));
      }
      expect_same(want, decode(cluster, input), tag + ", a batch");
      for (size_t few : {2, 8}) {
        const Row batch = syndromes(h, few);
        expect_equal(info.clustered(few), clusters && few <= info.cluster_shots[1], text(tag, ": clusters of ", few, " shots"));
        expect_same(decode(block, batch), decode(cluster, batch), text(tag, ", ", few, " shots"));
      }
      // Clusters of 2^k blocks take the shots that fill no more than the multiprocessors.
      for (int k = 1; k < 5; ++k) if (const size_t most = info.cluster_shots[k])
        expect(info.cluster_blocks(most) >= 1 << k && info.cluster_blocks(most + 1) < 1 << k && most << k <= processors, text(tag, ": the shots of clusters of 2^", k));
      const Row one = shots_of(input, h, 1);
      const auto alone = decode(block, one);
      Replay<T> replay(cluster, 1);
      for (int turn = 0; turn < 2; ++turn) expect_same(alone, replay(one), tag + ", replayed");
    }
  // A shot that one block walks in one pass, and vertical waves.
  const auto narrow = tiled(4, 16, 32);
  const std::vector<T> flat(size_t(narrow.bit_count), T(2));
  const auto expect_block = [](const BpDecoderGpu<T>& decoder, const char* what) { expect_equal(decoder.staging_info().one_shot_cluster_blocks, 1, what); };
  expect_block({narrow, flat, options<T>(kRows, 30, true), GpuOptions{}}, "a narrow shot, horizontal");
  expect_block({narrow, flat, options<T>(BpSchedule::Flooding, 30), GpuOptions{}}, "a narrow shot, flooding");
  expect_block({h, priors, options<T>(kColumns, 30, true), GpuOptions{}}, "a wide shot, vertical");
}

// The width of a launch by its number of shots, at 128 configured threads: shots of a batch equal the same shots alone.
template <class T> void run_widths(bool quick) {
  constexpr bool single = std::is_same_v<T, float>;
  const size_t processors = multiprocessors();
  const auto made = [](const PCM& h, const BpOptions<T>& o, const GpuOptions& gpu, int step = 97) { return BpDecoderGpu<T>(h, priors_of<T>(h, step), o, gpu); };
  // One shot a multiprocessor at most, at a wide block; one more at the configured width, which flooding chooses itself.
  const auto expect_widest = [&](const GpuBpStagingInfo& info, bool flooding, const std::string& tag) {
    expect(info.wide_shots == processors && info.wide_threads > 256, text(tag, ": a wide block, ", info.wide_threads, " threads for ", info.wide_shots, " shots"));
    expect(info.launch_threads(1, 128) == (info.clustered(1) ? info.one_shot_cluster_threads : info.wide_threads) && (flooding || info.launch_threads(processors + 1, 128) == 128), tag + ": the width of a launch");
  };
  {
    // Busy horizontal waves have a width for batches; vertical waves of thousands of columns have none.
    const auto rows = tiled(4, 256, 32), columns = tiled(2, 4096, 8);
    const size_t shots = processors + 5;
    for (int format : {0, 16, 8, -1}) {
      if (format > 0 && !single) continue;
      const auto tag = text("widths, ", format < 0 ? "vertical" : "horizontal", " int", format);
      const auto& h = format < 0 ? columns : rows;
      auto decoder = made(h, options<T>(format < 0 ? kColumns : kRows, 6, true), execution(GpuBpStaging::Auto, std::max(format, 0), format == 8 ? 2 : 6, shots));
      const auto info = decoder.staging_info();
      const int batch = info.batch_threads;
      if (single && format == 0) expect(batch == 512 || batch == 1024, text(tag, ": a batch of ", batch, " threads"));  // by the size of the L2 cache
      else expect_equal(batch, single && format > 0 ? (format == 8 ? 256 : 512) : 0, tag + ": the threads of a batch");
      expect(info.wide_shots == processors && info.wide_threads > 128 && info.launch_threads(processors, 128) == info.wide_threads && info.launch_threads(shots, 128) == (batch ? batch : 128), tag + ": the width of a launch");
      const Row input = syndromes(h, shots);
      const auto all = decode_alone(h, decoder, input, quick ? std::vector<size_t>{0} : std::vector<size_t>{0, 1, shots / 2, shots - 1}, tag);
      expect_same(all.shots(0, 2), decode(decoder, shots_of(input, h, 0, 2)), tag + ", two shots");
    }
  }
  if constexpr (single) {
    {
      // More than three shots a multiprocessor on a busy order take its compressed form, at the width of a batch.
      const auto h = tiled(4, 256, 160);
      const size_t shots = 3 * processors + 9;
      auto decoder = made(h, options<T>(kRows, 6, true), execution(GpuBpStaging::Auto, 0, 6, shots));
      expect(decoder.staging_info().batch_threads >= 512, "widths, compressed: a batch");
      decode_alone(h, decoder, syndromes(h, shots), {0, shots - 1}, "widths, compressed");
    }
    {
      // An order that is busy at 128 threads and not at 256 takes one width for one shot, whichever is configured.
      const auto h = tiled(6, 6, 40);
      const auto plan = axis_layering::AxisLayerPlan::build(h, true);
      axis_layering::WaveDecomposition waves;
      std::vector<int> a, b;
      plan->wave_decomposition(plan->layered_identity_order(), waves, a, b);
      require(h.check_count >= 4 * waves.wave_count && h.check_count < 8 * waves.wave_count, "an order that is busy at 128 threads alone");
      auto narrow = made(h, options<T>(kRows, 6, true), execution(GpuBpStaging::Auto, 0, 6, 1)), wide = made(h, options<T>(kRows, 6, true), execution(GpuBpStaging::Auto, 0, 6, 1, 256));
      const int width = narrow.staging_info().launch_threads(1, 128);
      expect(width > 256 && wide.staging_info().launch_threads(1, 256) == width, "widths, busy at 128 threads");
      expect_same(decode(narrow, syndromes(h, 1)), decode(wide, syndromes(h, 1)), "widths, busy at 128 threads");
    }
    const auto expect_wide = [&](const PCM& h, const BpOptions<T>& o, const GpuOptions& gpu, const std::string& tag) {
      auto decoder = made(h, o, gpu);
      expect_widest(decoder.staging_info(), o.schedule == BpSchedule::Flooding, tag);
      decode_alone(h, decoder, syndromes(h, processors + 1), {0, 1, 2, 3}, tag);
    };
    for (int format : {0, 16, 8, -1}) {
      auto gpu = execution(GpuBpStaging::Auto, std::max(format, 0), GpuOptions{}.fractional_bits, 256);
      gpu.sticky_posterior = format <= 0 && gpu.sticky_posterior;
      if (format >= 0) {
        // Not busy: 48 columns a wave take the widest block, four the least of one shot.
        const auto tag = text("widths, columns of a wave, int", format);
        expect_equal(made(tiled(4, 2, 8), options<T>(kRows, 6), gpu).staging_info().launch_threads(1, 128), 256, tag);
        const auto many = tiled(2, 64, 8);
        expect(!made(many, options<T>(kRows, 6), gpu).staging_info().clustered(1), tag + ": one block");
        expect_wide(many, options<T>(kRows, 6), gpu, tag);
      }
      // Flooding: neighbouring lanes share a check of few (64) and hold one each of many (512).
      auto o = options<T>(BpSchedule::Flooding, 6);
      gpu.bp_staging = GpuBpStaging::Global;
      if (format < 0) o.check_update = BpCheckUpdate::ProductSum, gpu.allow_approximate_math = true;
      expect_wide(format == 0 ? tiled(4, 16, 32) : tiled(2, 256, 32), o, gpu, text("widths, flooding, int", format));
    }
    {
      // Columns of 4 to 12 edges in one wave: a batch keeps the short ones in registers and the long ones in device memory.
      std::vector<std::vector<int>> rows(64);
      for (int column = 0; column < 256; ++column) for (int edge = 0; edge < 4 + column % 9; ++edge) {
        auto& row = rows[size_t(column * 7 + edge * 5) % 64];
        if (row.empty() || row.back() != column) row.push_back(column);
      }
      const auto h = pcm_from_rows(256, rows);
      const size_t shots = processors + 5;
      auto decoder = made(h, options<T>(kColumns, 6), execution(GpuBpStaging::Auto, 0, 6, shots, GpuOptions{}.cooperative_threads), 7);
      decode_alone(h, decoder, syndromes(h, shots), {0, shots / 3, shots - 1}, "widths, mixed columns");
    }
  }
}

// Flooding checks of several parts (34 and 70 edges) and of one (4), on 300 checks and on so many that the shared memory holds the
// records of a shot but not its posteriors, or neither. Calls of all sizes, both memories, and the CPU.
void run_flooding(bool quick) {
  const size_t processors = multiprocessors(), shots = processors + 5;
  int most = 0;
  gpu::check(cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0), "device attribute");
  const int held = (most / 48 - 1) / 2;  // checks of two records of 16 bytes, with the one of the shot: a third of the most, where two blocks are resident
  for (const auto& [degree, checks] : {std::pair{34, 300}, std::pair{70, 300}, std::pair{4, 300}, std::pair{34, held}, std::pair{34, held + 1}}) for (auto schedule : {BpSchedule::Flooding, BpSchedule::SingleScanFlooding}) for (int bits : {0, 16}) {
    const auto tag = text("flooding ", int(schedule), " of ", checks, " checks of ", degree, " edges, int", bits);
    const auto h = strided_matrix(2048, checks, degree);
    const auto priors = priors_of<float>(h);
    auto o = options<float>(schedule, 8);
    o.min_sum_normalization = .875F;
    auto gpu = execution(GpuBpStaging::Auto, bits, bits ? 6 : GpuOptions{}.fractional_bits, shots);
    if (bits) gpu.sticky_posterior = false;
    BpDecoderGpu<float> decoder(h, priors, o, gpu);
    gpu.bp_staging = GpuBpStaging::Global;
    BpDecoderGpu<float> global(h, priors, o, gpu);
    const size_t records = 16 * (size_t(checks) * size_t((degree + 31) / 32) + 1);
    expect_equal(decoder.staging_info().dynamic_shared_bytes, checks == 300 ? records + 4 * 2048 : checks == held ? records : 0, tag + ": shared memory");
    expect_equal(decoder.staging_info().wide_shots, processors, tag + ": the shots of a wide launch");
    const Row input = syndromes(h, shots);
    const std::vector<size_t> alone = quick ? std::vector<size_t>{0, 1} : std::vector<size_t>{0, 1, shots / 2, shots - 1};
    const auto batch = decode_alone(h, decoder, input, alone, tag);
    expect_same(batch, decode(global, input), tag + ", device memory");
    for (size_t count : {processors, size_t{2}}) expect_same(batch.shots(0, count), decode(decoder, shots_of(input, h, 0, count)), text(tag, ", ", count, " shots"));
    if (bits) continue;
    auto cpu = scalar_bp(h, BpChannelInput<float>::from_llrs(priors), o);
    for (size_t shot : alone) expect_shot({batch.posterior, batch.converged, batch.rounds, nullptr}, std::span(batch.output).subspan(shot * 2048, 2048), shot, answer(cpu, shots_of(input, h, shot)), Match::Close, tag);
  }
}
// Every syndrome of rows of one edge, columns without a check, equal and zero priors, against the CPU. The numbers are sums of few
// powers of two, so nothing rounds; a zero posterior may have either sign.
template <class T> void run_small_rows() {
  const PCM h(7, 9, {0, 1, 4, 7, 9, 10, 13, 14}, {0, 0, 1, 2, 1, 2, 3, 3, 4, 5, 2, 4, 6, 6});
  const std::vector<T> priors{T(2), T(2), T(0), T(1), T(1), T(-0.5), T(3), T(2), T(-1)};
  const Rows targets = all_syndromes(7);
  for (auto schedule : {kColumns, BpSchedule::SingleScanFlooding}) {
    auto o = options<T>(schedule, 4);
    o.min_sum_normalization = T(0.875);
    BpDecoderGpu<T> decoder(h, priors, o, execution(GpuBpStaging::Auto, 0, 6, 128, GpuOptions{}.cooperative_threads));
    const auto batch = decode(decoder, joined(targets));
    auto cpu = scalar_bp(h, BpChannelInput<T>::from_llrs(priors), o);
    for (size_t shot = 0; shot < targets.size(); ++shot)
      expect_shot({batch.posterior, batch.converged, batch.rounds, nullptr}, std::span(batch.output).subspan(shot * 9, 9), shot, answer(cpu, targets[shot]), Match::Equal, text("small rows, schedule ", int(schedule)));
  }
}

// 33 columns that share all checks, a wave each, on both sides of the nine edges that the registers hold; the first and every
// second one may have another number.
PCM shared_columns(int degree, bool mixed = false, int first = -1) {
  return pcm_where(10, 33, [&](int row, int column) { return row < (column == 0 && first >= 0 ? first : mixed && column % 2 == 0 ? 9 : degree); });
}
// A chunk and its last shot, a chunk, one shot and zero syndromes, in both memories; from matrices whose columns are not prepared,
// prepared and stale; and replays, one of zero syndromes between two others.
void run_columns() {
  constexpr GpuBpStaging kMemories[] = {GpuBpStaging::Global, GpuBpStaging::Auto};
  struct Case { int degree; bool mixed; int first; };
  for (const auto& [degree, mixed, first] : {Case{9, false, -1}, Case{10, false, -1}, Case{10, true, -1}, Case{10, false, 0}, Case{10, false, 1}}) {
    const auto h = shared_columns(degree, mixed, first);
    std::vector<float> priors(33, 2.F);
    priors[0] = -0.F, priors[1] = 0.F, priors[2] = -2.F;
    const Row input = first_check(h, 5), none(input.size());
    auto o = options<float>(kColumns, 3, true);
    o.min_sum_normalization = .875F;
    Payload<float> want;
    for (auto memory : kMemories) {
      const auto tag = text("columns of ", degree, ", mixed ", mixed, ", first ", first, ", memory ", int(memory));
      BpDecoderGpu<float> decoder(h, priors, o, execution(memory));
      expect_equal(std::string(decoder.staging_info().mode), std::string(memory == GpuBpStaging::Auto ? "rows" : "global"), tag);
      const auto all = decode_proved(h, decoder, input, tag);
      if (memory == GpuBpStaging::Global) want = all;
      expect_same(want, all, tag);
      const size_t bytes = decoder.device_workspace_bytes();
      expect_same(all.shots(0, 4), decode(decoder, shots_of(input, h, 0, 4)), tag + ", a chunk");
      expect_same(all.shots(0), decode(decoder, shots_of(input, h, 0)), tag + ", one shot");
      const auto zero = decode_proved(h, decoder, none, tag + ", zero");
      expect_same(all, decode(decoder, input), tag + ", after zero");
      expect_equal(decoder.device_workspace_bytes(), bytes, tag + ": device memory");
      if (first >= 0 || mixed) continue;
      Replay<float> replay(decoder, 4);
      for (bool empty : {false, true, false}) expect_same((empty ? zero : all).shots(0, 4), replay(shots_of(empty ? none : input, h, 0, 4)), tag + ", replayed");
    }
    for (int form = 0; form < 3 && first < 0; ++form) {
      auto given = h;
      if (form) given.ensure_csc(); else given.clear_csc();
      if (form == 2) std::ranges::fill(given.csc_ptr, 0);
      BpDecoderGpu<float> decoder(given, priors, o, execution(GpuBpStaging::Auto));
      expect_same(want, decode(decoder, input), text("columns of ", degree, ", given in form ", form));
    }
  }
  for (int degree : {9, 10}) {
    const auto h = tiled(degree, 128, 1);  // one wave of 128 columns without a check in common
    Payload<float> want;
    for (auto memory : kMemories) {
      const auto tag = text("one wave of columns of ", degree, ", memory ", int(memory));
      BpDecoderGpu<float> decoder(h, std::vector<float>(128, 2.F), options<float>(kColumns, 3, true), execution(memory, 0, 6, 4, GpuOptions{}.cooperative_threads));
      expect_equal(decoder.device_plan().waves, 1, tag);
      const auto one = decode_proved(h, decoder, first_check(h, 1), tag);
      if (memory == GpuBpStaging::Global) want = one;
      expect_same(want, one, tag);
      expect_same(one, decode(decoder, first_check(h, 4)).shots(0), tag + ", four shots");
    }
  }
  // Without a round the priors are published, before and after a call of zero syndromes.
  const auto h = shared_columns(10);
  for (auto memory : kMemories) {
    const auto tag = text("no round, memory ", int(memory));
    BpDecoderGpu<float> decoder(h, std::vector<float>(33, 2.F), options<float>(kColumns, 0), execution(memory));
    for (bool zero : {false, true, false}) {
      const auto all = decode_proved(h, decoder, zero ? Row(40) : first_check(h, 4), tag);
      expect(all.posterior == std::vector<float>(4 * 33, 2.F) && all.rounds == std::vector<int>(4) && all.converged == Row(4, zero), tag);
    }
  }
  // The other formats.
  const auto expect_format = [short_columns = shared_columns(9)]<class T>(T, int bits) {
    const auto tag = text("columns of 9, ", sizeof(T), " bytes, int", bits);
    const Row input = first_check(short_columns, 5);
    BpDecoderGpu<T> decoder(short_columns, std::vector<T>(33, T(2)), options<T>(kColumns, 3), execution(GpuBpStaging::Auto, bits, bits == 8 ? 2 : 6));
    const auto all = decode_proved(short_columns, decoder, input, tag);
    expect_same(all.shots(0), decode(decoder, shots_of(input, short_columns, 0)), tag + ", one shot");
    expect_same(all, decode(decoder, input), tag + ", again");
  };
  expect_format(0.F, 8), expect_format(0.F, 16), expect_format(0., 0);
}
// Integer vertical orders against a cohort of two equal members on the CPU, whose row of a failed shot is the unit row of the
// posterior. Three graphs of 320 edges: columns of ten, of at most nine, and both.
void run_integer_columns() {
  constexpr int bits = 64, checks = 40;
  constexpr size_t shots = 8;
  std::vector<float> priors(bits);
  for (int bit = 0; bit < bits; ++bit) priors[size_t(bit)] = float(8 + (bit * 37 + 11) % 41) / 16.F;
  priors[3] = 12.F, priors[20] = 14.F;  // they saturate int8
  for (int graph = 0; graph < 3; ++graph) {
    std::mt19937 rng(7);
    std::vector<std::vector<int>> columns(bits, std::vector<int>(checks));
    for (int bit = 0; bit < bits; ++bit) {
      auto& column = columns[size_t(bit)];
      std::iota(column.begin(), column.end(), 0);
      std::shuffle(column.begin(), column.end(), rng);
      column.resize(graph == 0 ? (bit < 32 ? 10 : 0) : graph == 1 ? (bit < 32 ? 9 : 1) : bit < 4 ? 10 : bit < 32 ? 9 : bit < 60 ? 1 : 0);
    }
    const auto h = pcm_from_columns(checks, columns);
    require(h.edge_count == 320, "graphs of one shape");
    Row input = syndromes(h, shots);
    for (int row : {0, 5, 11}) input[(shots - 1) * checks + size_t(row)] ^= 1;  // no syndrome of a sparse error
    for (int format : {8, 16}) {
      auto o = cohort<float>({member(h, true), member(h, true)}, 5, 1, format, format == 8 ? 2 : 6);
      o.bp.min_sum_normalization = .75F;
      Twin<float> twin(h, priors, o);
      twin.unit = true, twin.match = Match::Bits;
      auto direct = o.bp;
      direct.schedule = kColumns;
      for (auto memory : {GpuBpStaging::Global, GpuBpStaging::Auto}) {
        const auto tag = text("integer columns, graph ", graph, ", int", format, ", memory ", int(memory));
        BpDecoderGpu<float> decoder(h, priors, direct, execution(memory, format, format == 8 ? 2 : 6, 4, GpuOptions{}.cooperative_threads), member(h, true).order);
        twin.decode(decoder, input, false, tag);
        const auto converged = std::ranges::count(decoder.batch_converged(), 1);
        expect(converged > 0 && converged < std::ptrdiff_t(shots), tag + ": shots that converge and that fail");
        twin.decode(decoder, shots_of(input, h, 0), false, tag + ", one shot");
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  return make_run([](bool bounded) {
    run_formats<float>(bounded), run_formats<double>(bounded);
    run_busy_order();
    run_clusters<float>(bounded), run_clusters<double>(bounded);
    run_widths<float>(bounded), run_widths<double>(bounded);
    run_flooding(bounded);
    run_small_rows<float>(), run_small_rows<double>();
    run_columns();
    run_integer_columns();
  }, argc, argv);
}
