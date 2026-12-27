// The CUDA decoders against the CPU's: corrections, convergence, rounds, selected members and repairs are equal, floating
// posteriors but for roundoff, and integer ones in value.
#include "cpu_twin.hpp"

#include "ldpc/decoders/bp/cpu/simd/bp_simd_decoder.hpp"
#include "ldpc/decoders/lsd/gpu/lsd_decoder.hpp"
#include "ldpc/decoders/osd/gpu/osd_decoder.hpp"

#include <array>
#include <optional>

using namespace ldpc;
using namespace ldpc_test;

namespace {

bool bounded_fixtures = false;
int approximate_rows = 0, approximate_bit_differences = 0, approximate_convergence_differences = 0;

constexpr BpSchedule kSchedules[] = {BpSchedule::Flooding, BpSchedule::SingleScanFlooding, BpSchedule::SerialHorizontalCheckwise,
                                     BpSchedule::SerialVerticalBitwise};
constexpr BpCheckUpdate kUpdates[] = {BpCheckUpdate::MinSum, BpCheckUpdate::ProductSum, BpCheckUpdate::ProductSumProbabilityRatios};
constexpr auto kInteger = SerialEnsembleScoreArithmetic::Integer, kDouble = SerialEnsembleScoreArithmetic::Double;
bool serial(BpSchedule schedule) {
  return schedule == BpSchedule::SerialHorizontalCheckwise || schedule == BpSchedule::SerialVerticalBitwise;
}

// The ensemble without its pipeline.
template <class T> SerialScheduleEnsembleGpu<T> bare(const PCM& h, const std::vector<T>& llrs, const gpu::PipelineOptions<T>& o) {
  SerialScheduleEnsembleGpu<T> owner(h, llrs, o.members, o.bp, o.correction_limit, o.gpu, o.score_arithmetic, {}, {},
                                     o.convergence_check, 0, o.failure_aggregate, o.member_cutoff);
  if (o.llr_history == LlrHistoryMode::RoundMinimum) owner.prepare_history();
  return owner;
}
template <class T> void expect_single(BpDecoderGpu<T>& device, BpDecoder<T>& cpu, const Row& target, Match match, const std::string& tag) {
  const Answer<T> want = answer(cpu, target);
  expect(device.decode(target) == want.correction, tag + ": bits");
  expect(device.last_syndrome_satisfied == want.converged && device.iterations_run == want.rounds, tag + ": convergence, iterations");
  expect(matches(match, device.decoding_llrs, want.posterior), tag + ": posterior");
}
// One solve of each target on both backends, and the satisfaction that each reports.
template <class Cpu, class Device, class T>
void expect_solves(Cpu&& cpu, Device&& device, const Rows& targets, const std::vector<T>& llrs, const std::string& tag) {
  for (const Row& target : targets) {
    const Row want = cpu.solve(target, llrs);
    expect(device.solve(target, llrs) == want, tag + ": bits");
    expect(device.last_satisfied() == cpu.last_satisfied(), tag + ": satisfaction");
  }
}
template <class Code> Answer<float> lane_answer(BpSimdDecoder<Code>& lane, const Row& target) {
  Row correction = lane.decode(target);
  const auto posterior = lane.decoding_llrs();
  return {std::move(correction), {posterior.begin(), posterior.end()}, lane.last_converged(), lane.last_iters()};
}
// A direct integer decoder against the CPU's scalar integer lane of the same options, posteriors in value. With `master`
// the device takes the priors in double too.
template <class Code>
void expect_lane(const PCM& h, const std::vector<double>& prior, const Rows& targets, const BpOptions<float>& o, const GpuOptions& g,
                 const std::string& tag, bool master = false) {
  const int integer = g.integer_bits < 0 ? 8 * int(sizeof(Code)) - 1 - g.fractional_bits : g.integer_bits;
  BpSimdDecoder<Code> cpu(h, prior, true, o.max_iterations, g.fractional_bits, o.min_sum_offset, o.syndrome_check_interval, 1 + integer + g.fractional_bits,
                          o.min_sum_normalization, o.schedule);
  cpu.set_backend_request("scalar");
  if constexpr (sizeof(Code) == 1) cpu.set_sticky_posterior(g.sticky_posterior);
  if (g.posterior_integer_bits > integer) cpu.set_posterior_mag_max((1 << (g.posterior_integer_bits + g.fractional_bits)) - 1);
  BpDecoderGpu<float> device(h, std::vector<float>(prior.begin(), prior.end()), o, g, {}, master ? &prior : nullptr);
  Rows output;
  device.batch_decode(targets, output);
  for (size_t shot = 0; shot < targets.size(); ++shot)
    expect_shot(published(device), output[shot], shot, lane_answer(cpu, targets[shot]), Match::Equal, tag);
}

// Every schedule, check update and budget of a direct decoder. ProductSum is asked for by name; its rows are counted, and
// a convergence that it claims is exact.
template <class T> void run_bp(const PCM& h, const std::vector<T>& llrs, const Rows& targets, int fixture) {
  for (auto schedule : kSchedules)
    for (auto update : kUpdates)
      for (int budget : {0, 1, 5}) {
        if (serial(schedule) && update == BpCheckUpdate::ProductSumProbabilityRatios) continue;
        BpOptions<T> o;
        o.schedule = schedule;
        o.check_update = update;
        o.max_iterations = budget;
        o.layered = serial(schedule) && fixture % 2 == 1;
        if (budget == 5) {
          o.min_sum_offset = T(.125);
          o.min_sum_normalization = T(.75);
          o.min_sum_clamp = T(12);
          o.syndrome_check_interval = 1 + fixture / 2 % 2;
        }
        GpuOptions g;
        g.chunk_shots = 7;
        g.cooperative_threads = fixture % 2 ? 32 : 128;
        const auto tag = text("BP fixture ", fixture, " schedule ", int(schedule), " update ", int(update), " budget ", budget);
        const bool approximate = update == BpCheckUpdate::ProductSum;
        if (approximate) {
          expect_refusal([&] { BpDecoderGpu<T> refused(h, llrs, o, g); }, "allow_approximate_math=true", tag);
          g.allow_approximate_math = true;
        }
        auto cpu = scalar_bp(h, BpChannelInput<T>::from_llrs(llrs), o);
        BpDecoderGpu<T> device(h, llrs, o, g);
        Rows output;
        device.batch_decode(targets, output);
        for (size_t shot = 0; shot < targets.size(); ++shot) {
          const Answer<T> want = answer(cpu, targets[shot]);
          if (!approximate) {
            expect_shot(published(device), output[shot], shot, want, Match::Close, tag);
            continue;
          }
          const bool claimed = device.batch_converged()[shot];
          ++approximate_rows;
          approximate_bit_differences += output[shot] != want.correction;
          approximate_convergence_differences += claimed != want.converged;
          expect(!claimed || syndrome_of(h, output[shot]) == targets[shot], tag + ": a claimed convergence is exact");
          const auto posterior = cut(device.batch_posteriors(), shot, size_t(h.bit_count));
          expect(std::all_of(posterior.begin(), posterior.end(), [](T v) { return std::isfinite(v); }), tag + ": finite posterior");
        }
      }
}
template <class T> void run_repair(const PCM& h, const std::vector<T>& llrs, const Rows& targets, int fixture) {
  expect_solves(OsdDecoder<T>(h), OsdDecoderGpu<T>(h), targets, llrs, text("OSD fixture ", fixture));
  for (int step : {1, 2, 4})
    for (int shift : {0, 2, -3}) {
      LsdOptions<T> o;
      o.bits_per_step = step;
      o.candidate_tie_shift = shift;
      expect_solves(LsdDecoder<T>(h, o), LsdDecoderGpu<T>(h, o), targets, llrs, text("LSD fixture ", fixture, " step ", step, " shift ", shift));
    }
}
// The ensemble without a pipeline, in one batch and shot by shot, with members on one axis or on both.
template <class T> void run_ensemble(const PCM& h, const std::vector<T>& llrs, const Rows& targets, int fixture) {
  for (int axes : {0, 1, 2}) {
    Members members;
    for (int m = 0; m < 4; ++m) {
      members.push_back(member(h, axes == 1 || (axes == 2 && m % 2)));
      auto& order = members.back().order;
      if (m % 2) std::reverse(order.begin(), order.end());
      if (m >= 2 && !order.empty()) std::rotate(order.begin(), order.begin() + 1, order.end());
    }
    for (int limit : bounded_fixtures ? std::vector<int>{1} : std::vector<int>{1, 3, 4}) {
      auto o = cohort<T>(members, 3, limit);
      o.gpu.chunk_shots = 7;
      Twin<T> twin(h, llrs, o, nullptr, true);
      auto batch = bare(h, llrs, o), single = bare(h, llrs, o);
      const auto tag = text("ensemble fixture ", fixture, " axes ", axes, " K ", limit);
      twin.decode(batch, joined(targets), false, tag);
      for (const Row& target : targets) twin.decode(single, target, false, tag + " alone");
    }
  }
}
// Three fixtures of two targets each in the bounded panel.
template <class T> void run_fixtures() {
  std::mt19937 rng(692026);
  // A row of `degree` random bits, in order.
  const auto random_bits = [&](int bits, int degree) {
    std::vector<int> row(static_cast<size_t>(bits));
    std::iota(row.begin(), row.end(), 0);
    std::shuffle(row.begin(), row.end(), rng);
    row.resize(size_t(degree));
    std::sort(row.begin(), row.end());
    return row;
  };
  for (int fixture : bounded_fixtures ? std::vector<int>{0, 6, 8} : std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 9, 10}) {
    PCM h;
    Rows targets;
    if (fixture < 6) {
      h = random_matrix(rng, fixture + 3, fixture * 2 + 5);
    } else if (fixture < 9) {
      // Rows of a warp, a tile and one more or less, of one bit and of none.
      const int bits = fixture == 6 ? 96 : fixture == 7 ? 130 : 10000;
      std::vector<std::vector<int>> rows;
      for (int degree : {9, 31, 32, 33, 63, 65, 1, 0}) rows.push_back(random_bits(bits, degree));
      h = pcm_from_rows(bits, rows);
    } else if (fixture == 9) {
      // Columns of 4 to 12 edges: a vertical wave mixes columns that the device keeps in registers (at most nine edges)
      // with columns that it parks in device memory.
      std::vector<std::vector<int>> columns;
      for (int column = 0; column < 24; ++column) columns.push_back(random_bits(12, 4 + column % 9));
      h = pcm_from_columns(12, columns);
    } else {
      // More checks (2,112) than a member's folded words hold (2,048), on a graph whose state is small enough for the
      // fold: the members must walk their rows. Two bits a check; targets of one to three flipped bits.
      std::vector<std::vector<int>> rows;
      for (int row = 0; row < 2112; ++row) rows.push_back(random_bits(96, 2));
      h = pcm_from_rows(96, rows);
      targets.assign(18, Row(2112));
      for (size_t shot = 1; shot < targets.size(); ++shot) {
        Row error(96);
        for (size_t flip = 0; flip <= shot % 3; ++flip) error[rng() % 96] ^= 1;
        targets[shot] = syndrome_of(h, error);
      }
      run_ensemble(h, std::vector<T>(96, T(2)), targets, fixture);
      continue;
    }
    const auto llrs = fixture % 2 ? random_priors<T>(rng, h.bit_count, 9, 4, 1) : random_priors<T>(rng, h.bit_count, 31, 10, 8);
    targets = random_syndromes(h, rng);
    if (bounded_fixtures) targets.resize(2);
    run_bp(h, llrs, targets, fixture);
    run_repair(h, llrs, targets, fixture);
    run_ensemble(h, llrs, targets, fixture);
  }
}

// An int16 decoder against the CPU's cohort of two equal members, and cohorts of two that differ.
void run_int16() {
  std::mt19937 rng(696416);
  for (int fixture = 0; fixture < 4; ++fixture) {
    const PCM h = random_matrix(rng, fixture + 4, fixture * 3 + 7);
    const auto llrs = random_priors<float>(rng, h.bit_count, 100, 30, 32);
    const Row targets = joined(random_syndromes(h, rng));
    for (bool vertical : {false, true})
      for (int fraction : {5, 6, 8}) {
        const auto tag = text("int16 fixture ", fixture, " vertical ", vertical, " fraction ", fraction);
        Members members(2, member(h, vertical));
        if (fixture % 2)
          for (auto& m : members) std::reverse(m.order.begin(), m.order.end());
        auto o = cohort<float>(members, 5, 1, 16, fraction);
        o.bp.min_sum_offset = .125F;
        o.bp.min_sum_normalization = .75F;
        o.gpu.chunk_shots = 7;
        Twin<float> pair(h, llrs, o);
        pair.match = Match::Equal;
        pair.unit = true;
        auto bp = o.bp;
        bp.schedule = schedule_of(vertical);
        BpDecoderGpu<float> direct(h, llrs, bp, o.gpu, members[0].order);
        pair.decode(direct, targets, false, tag);
        std::reverse(o.members[1].order.begin(), o.members[1].order.end());
        for (int limit : {1, 2}) {
          o.correction_limit = limit;
          Twin<float> twin(h, llrs, o);
          twin.match = Match::Equal;
          auto device = bare(h, llrs, o);
          twin.decode(device, targets, false, text(tag, " K ", limit));
        }
      }
  }
}

// Matrices without rows or without columns: eager, captured and without posteriors.
template <class T> void run_zero_shapes() {
  const std::pair<int, int> shapes[] = {{0, 0}, {3, 0}, {0, 3}};
  for (const auto& [checks, bits] : shapes)
    for (auto repair : {gpu::Repair::Osd, gpu::Repair::Lsd})
      for (bool standalone : {false, true}) {
        const PCM h(checks, bits, std::vector<int>(size_t(checks) + 1, 0), {}), logical(0, bits, {0}, {});
        const std::vector<T> priors(size_t(bits), T(.5));
        auto o = cohort<T>({}, 1);
        o.repair = repair;
        o.standalone = standalone;
        o.gpu.chunk_shots = 3;
        o.gpu.use_cuda_graph = false;
        gpu::Pipeline<T> eager(h, priors, o, &logical);
        o.gpu.use_cuda_graph = true;
        gpu::Pipeline<T> graph(h, priors, o, &logical);
        o.collect_posteriors = false;
        gpu::Pipeline<T> lean(h, priors, o, &logical);
        for (bool want_logical : {false, true, false})
          for (size_t shots : {1, 1, 5, 0, 4, 4}) {
            Row input(shots * size_t(checks));
            for (size_t i = 0; i < input.size(); ++i) input[i] = i % 2;
            expect_same_call(eager, {&graph, &lean}, input, shots, want_logical, text("shape ", checks, " by ", bits));
          }
      }
}

// The logical output of a cohort is the projection of its correction and changes nothing else that the call publishes.
template <class T> void run_logical_outputs() {
  std::mt19937 rng(693003);
  const PCM h = random_matrix(rng, 5, 11);
  for (int observables : {0, 3}) {
    const PCM logical = random_matrix(rng, observables, 11);
    for (int count : {1, 2, 4, 16, 32})
      for (bool vertical : {false, true})
        for (int bits : stores<T>()) {
          auto o = cohort<T>(shuffled(h, count, rng, [&](int) { return vertical; }), 2, count, bits, bits == 8 ? 1 : 6);
          o.gpu.chunk_shots = 3;
          const std::vector<T> priors(11, T(.5));
          gpu::Pipeline<T> full(h, priors, o, &logical);
          o.collect_posteriors = false;
          gpu::Pipeline<T> lean(h, priors, o, &logical);
          for (size_t shots : {1, 1, 5, 0, 2}) {
            Row input = random_row(rng, shots * 5), physical(shots * 11);
            std::fill_n(input.begin(), std::min(input.size(), size_t(5)), 0);
            full.batch_decode_flat(input, shots, physical, false, false);
            const auto posteriors = full.posteriors();
            const auto tag = text("logical output of ", count, " members");
            expect(expect_same_call(full, {&lean}, input, shots, true, tag) == syndromes_of(logical, physical), tag + ": projection");
            expect(full.posteriors() == posteriors, tag + ": posteriors");
          }
        }
  }
}

// One floating member, alone or as a direct decoder, publishes and repairs its raw posterior, not the unit row of one.
template <class T> void run_one_member() {
  const PCM h(2, 2, {0, 2, 2}, {0, 1}), logical(1, 2, {0, 1}, {0});
  const std::vector<T> priors{T(.25), T(1)};
  for (bool vertical : {false, true})
    for (bool graph : {true, false})
      for (auto repair : {gpu::Repair::None, gpu::Repair::Osd, gpu::Repair::Lsd})
        for (bool direct : {false, true}) {
          auto o = cohort<T>({member(h, vertical, 1)}, 1);
          o.bp.schedule = schedule_of(vertical);
          o.repair = repair;
          o.gpu.use_cuda_graph = graph;
          Twin<T> twin(h, priors, o, &logical);
          twin.match = Match::Equal;
          if (direct) o.serial_order = std::exchange(o.members, {})[0].order;
          gpu::Pipeline<T> device(h, priors, o, &logical);
          for (const Row& target : Rows{{0, 0}, {1, 0}, {1, 1}, {0, 0}, {1, 1}})
            for (bool want_logical : {false, true, false}) twin.decode(device, target, want_logical, text("one member, direct ", direct));
        }
}
// One member of the whole ensemble takes the direct route in every store. A posterior whose square overflows is published as it is,
// and a normalisation above one is refused.
template <class T> void run_one_member_limits() {
  const PCM h(1, 1, {0, 1}, {0}), logical(2, 1, {0, 0, 1}, {0});
  constexpr T most = std::numeric_limits<T>::max();
  for (bool vertical : {false, true}) {
    for (int bits : stores<T>()) {
      auto o = cohort<T>({member(h, vertical)}, 1, 1, bits, bits == 8 ? 2 : 6);
      o.score_arithmetic = kInteger;
      auto owner = bare(h, {T(1)}, o);
      gpu::Pipeline<T> device(h, {T(1)}, o, &logical);
      const auto tag = text("one member alone, bits ", bits, " vertical ", vertical);
      expect(owner.execution_info(1).route == GpuEnsembleRoute::Direct, tag + ": route");
      Row one(1), observables(2);
      owner.batch_decode_flat(Row{1}, 1, one);
      device.batch_decode_flat(Row{1}, 1, observables, true, false);
      expect(one == Row{1} && observables == Row{0, 1} && owner.batch_converged() == Row{1} && device.converged() == Row{1}, tag + ": output");
      expect(device.iterations() == owner.batch_iterations() && device.posteriors() == owner.batch_posteriors(), tag + ": rounds, posteriors");
    }
    auto o = cohort<T>({member(h, vertical)}, 1);
    auto owner = bare(h, {-most / 8}, o);
    Row one(1);
    int error = -1;
    owner.batch_decode_flat(Row{1}, 1, one);
    gpu::check(cudaMemcpy(&error, owner.device_error(), sizeof(error), cudaMemcpyDeviceToHost), "the error word");
    expect(one == Row{1} && owner.batch_converged() == Row{1} && !error && owner.batch_posteriors()[0] == -most / 8 - T(100), "a posterior whose square overflows");
    o.bp.min_sum_normalization = most / 4;
    expect_refusal([&] { bare(h, {T(1)}, o); }, "min_sum_normalization must not exceed 1");
    expect_refusal([&] { gpu::Pipeline<T>(h, {T(1)}, o, &logical); }, "min_sum_normalization must not exceed 1");
  }
}
// Its captured graphs grow with the calls, and a logical call needs no more memory than a physical one of more shots.
template <class T> void run_one_member_growth() {
  const PCM h(2, 2, {0, 2, 2}, {0, 1}), logical(1, 2, {0, 1}, {0});
  const std::vector<T> priors{T(.25), T(1)};
  for (bool vertical : {false, true})
    for (bool collect : {false, true})
      for (bool graph : {false, true})
        for (bool start_logical : {false, true}) {
          auto o = cohort<T>({member(h, vertical, 1)}, 1);
          o.collect_posteriors = collect;
          o.gpu.use_cuda_graph = graph;
          o.gpu.chunk_shots = 8;
          Twin<T> twin(h, priors, o, &logical);
          gpu::Pipeline<T> device(h, priors, o, &logical);
          std::vector<std::pair<size_t, bool>> calls{{8, false}, {1, true}, {4, true}, {1, true}};
          if (start_logical) calls.insert(calls.begin(), {1, true});
          size_t workspace = 0, turn = 0;
          for (const auto& [shots, want_logical] : calls) {
            Row input;
            for (size_t shot = turn; shot < turn + shots; ++shot) input.insert(input.end(), {uint8_t(shot % 2), uint8_t(shot % 3 == 1)});
            // A zero row alone is answered from the last call without a launch.
            if (input == Row{0, 0}) input[0] = 1;
            twin.decode(device, input, want_logical, "growth of one member");
            if (want_logical && shots == 4) expect_equal(device.device_workspace_bytes(), workspace, "device memory of a logical call");
            workspace = device.device_workspace_bytes();
            ++turn;
          }
          expect((device.graph_launches() > 0) == graph, "growth of one member: graphs");
        }
}

// Cohorts of two to 32 members at every configured width, which sets no member width. Dense rows enter the warp reducer,
// and 32 members run past the short budgets.
void run_member_groups(bool dense) {
  const int bits = dense ? 96 : 23;
  std::mt19937 rng(693128);
  const PCM h = random_matrix(rng, 9, bits), logical = random_matrix(rng, 3, bits);
  const auto priors = random_priors<float>(rng, bits, 19, 8, 8);
  if (dense) expect(h.csr_ind.size() > size_t(8 * h.check_count), "dense rows");
  for (int count : dense ? std::vector<int>{2, 4, 16, 32} : std::vector<int>{2, 4})
    for (bool vertical : {false, true})
      for (int width : {32, 64, 128, 256})
        for (int limit : {1, count}) {
          auto o = cohort<float>(shuffled(h, count, rng, [&](int) { return vertical; }), dense && count == 32 ? 33 : 4, limit);
          o.gpu.cooperative_threads = width;
          o.gpu.chunk_shots = 3;
          Twin<float> twin(h, priors, o, &logical);
          if (dense) twin.match = Match::Bits;
          gpu::Pipeline<float> device(h, priors, o, &logical);
          for (size_t shots : {1, 4, 7, 7, 4, 1})
            for (bool want_logical : {false, true}) {
              Row input = random_row(rng, shots * 9);
              if (shots > 1) std::fill_n(input.begin(), 9, 0);
              twin.decode(device, input, want_logical, text("group of ", count, " K ", limit, " width ", width));
            }
        }
}

// Cohorts of two and four on the loop of independent members, at the numbers of shots about each of its bands: 32 shots
// for the floating and int16 stores, 33 for int8, the chunk, and 2,048 shots of four members. The second pass replays
// what the first captured. The int8 loop admits one candidate; its latency profile has two widths.
template <class T> void run_small_cohorts() {
  const CutoffFixture<T> f;
  const std::pair<int, int> formats[] = {{0, 128}, {16, 128}, {8, 128}, {8, 256}};
  for (int count : {2, 4})
    for (int limit : {1, 2})
      for (const auto& [bits, width] : formats) {
        if ((bits == 8 && limit != 1) || (bits && !std::is_same_v<T, float>)) continue;
        auto o = cohort<T>(f.members(count), 5, limit, bits, bits == 16 ? 6 : 2);
        o.gpu.cooperative_threads = width;
        o.gpu.chunk_shots = count == 4 ? 2048 : 257;
        Twin<T> twin(f.h, f.priors, o);
        gpu::Pipeline<T> device(f.h, f.priors, o);
        for (int pass = 0; pass < 2; ++pass)
          for (size_t shots : {1, 33, 128, 257, 2048})
            for (const Row& row : {f.target, f.late}) {
              if (shots == 2048 && count != 4) continue;
              const auto tag = text("small cohort of ", count, " K ", limit, " bits ", bits, " shots ", shots);
              twin.decode(device, repeated(row, shots), false, tag);
              expect_equal(route(device, shots), "independent-members", tag);
            }
        expect(device.graph_launches() > 0, "small cohort: graphs");
      }
}

// Of cohorts of 17 and 31, with as many candidates as the limit K asks for: a cheaper member that converges later is no
// candidate, one of the same round is, and fewer than K candidates decide at the full budget. The int8 store admits one.
template <class T> void run_candidate_limits() {
  const CutoffFixture<T> f;
  for (int count : {17, 31})
    for (int limit : {1, 2, 5, count / 2, count})
      for (const Row& row : {f.target, f.late})
        for (int bits : stores<T>()) {
          if (bits == 8 && limit != 1) continue;
          const bool late = row == f.late;
          auto o = cohort<T>(f.members(count), 5, limit, bits, bits == 16 ? 6 : 2);
          o.gpu.cooperative_threads = count == 31 ? 256 : 128;
          o.gpu.chunk_shots = 257;
          Twin<T> twin(f.h, f.priors, o);
          const Answer<T> want = twin.answer(row);
          if (!bits && limit == 1) expect(want.rounds == (late ? 1 : 3) && want.selected == (late ? 2 : 7), "the first round alone decides");
          if (!bits && limit == count && late) expect(want.converged && want.rounds == 5 && want.selected == 1, "fewer candidates than K");
          for (bool graph : {false, true}) {
            o.gpu.use_cuda_graph = graph;
            gpu::Pipeline<T> device(f.h, f.priors, o);
            // One chunk and one shot more crosses the admission of a single shot inside one captured graph.
            const bool wide = count == 31 && (limit == 1 || limit == 5) && late && graph;
            const auto tag = text("limit ", limit, " of ", count, " bits ", bits, " graph ", graph);
            for (size_t shots : {size_t(1), size_t(wide ? 258 : limit == 1 ? 33 : 3), size_t(1)}) twin.decode(device, repeated(row, shots), false, tag);
            twin.decode(device, Row(7), false, tag);
            expect((device.graph_launches() > 0) == graph, tag + ": graphs");
          }
        }
}
// The first round is complete before the choice: member 0 converges in round 3, and member 7, in the same round, costs less.
template <class T> void run_same_round(int budget) {
  const CutoffFixture<T> f;
  for (int count : budget > 32 ? std::vector<int>{8, 16, 17, 31, 32} : std::vector<int>{8, 16, 32}) {
    auto o = cohort<T>(f.members(count), budget), alone = cohort<T>(f.members(1), budget);
    Twin<T> twin(f.h, f.priors, o), first(f.h, f.priors, alone);
    expect(first.answer(f.target).converged && first.answer(f.target).rounds == 3, "member 0 converges in round 3");
    expect(twin.answer(f.target).rounds == 3 && twin.answer(f.target).selected == 7, "member 7 wins round 3");
    for (bool graph : {false, true}) {
      o.gpu.use_cuda_graph = graph;
      gpu::Pipeline<T> device(f.h, f.priors, o);
      for (int repeat = 0; repeat < 3; ++repeat) twin.decode(device, f.target, false, text("same round of ", count, " budget ", budget));
    }
  }
}

// Large cohorts over graph growth, odd tails, zero syndromes and ones that no correction has. The last member repeats the
// first, for ties of the score. The integer stores have no CPU cohort on both axes.
template <class T> void run_large_cohorts(bool quick) {
  std::mt19937 rng(6941632);
  bool uneven = false;
  const PCM h = with_empty_check(random_matrix(rng, 7, 17));
  const PCM logical = random_matrix(rng, 3, 17);
  const auto priors = random_priors<T>(rng, 17, 29, 7, 8);
  for (int count : quick ? std::vector<int>{16, 32} : std::vector<int>{8, 16, 32})
    for (int axes : {0, 1, 2})
      for (int bits : stores<T>()) {
        if (bits && axes == 2) continue;
        auto members = shuffled(h, count, rng, [&](int) { return axes == 1 || (axes == 2 && rng() % 2); });
        members.back() = members.front();
        const int size = count == 8 ? 0 : count == 16 ? 1 : 2, fraction = bits == 8 ? std::array{0, 1, 6}[size_t(size)] : std::array{5, 6, 8}[size_t(size)];
        for (int limit : {1, 2, count})
          for (bool repaired : quick ? std::vector<bool>{true} : std::vector<bool>{false, true}) {
            auto o = cohort<T>(members, 5, limit, bits, fraction), one = cohort<T>({members[0], members[0]}, 1, 1, bits, fraction);
            const bool boundary = axes == 0 && limit == 1 && ((count == 32 && !bits) || bits == 16), wide = count == 32 || boundary;
            o.gpu.chunk_shots = wide ? 33 : 3;
            o.repair = repaired ? gpu::Repair::Lsd : gpu::Repair::None;
            // Repair by chunk: the full chunk of the 34-shot call replays the graph of the 33-shot one.
            o.repair_batch_shots = 0;
            Twin<T> twin(h, priors, o, &logical), first(h, priors, one);
            gpu::Pipeline<T> device(h, priors, o, &logical);
            const auto tag = text("large cohort of ", count, " K ", limit, " axes ", axes, " bits ", bits);
            bool begun = false;
            for (size_t shots : quick ? (boundary ? std::vector<size_t>{1, 33, 34, 1, 1} : std::vector<size_t>{1, 4, 1, 1})
                                      : (wide ? std::vector<size_t>{1, 3, 7, 33, 34, 1} : std::vector<size_t>{1, 3, 7, 7, 1, 1})) {
              Row input = random_row(rng, shots * 8);
              if (!std::exchange(begun, true) || shots > 1) std::fill_n(input.begin(), 8, 0);
              else input[7] = 0;
              if (shots > 1) input[(shots - 1) * 8 + 7] = 1;
              for (bool want_logical : {false, true}) twin.decode(device, input, want_logical, tag);
              for (size_t shot = 0; limit == 1 && !uneven && shot < shots; ++shot) {
                const Row target = cut(input, shot, size_t(8));
                const Answer<T>& want = twin.answer(target);
                uneven = want.converged && want.rounds == 1 && !first.answer(target).converged;
              }
            }
            expect(device.graph_launches() > 0, tag + ": graphs");
          }
      }
  if (!quick) expect(uneven, "a large cohort whose members converge in different rounds");
}

// Single shots, batches and tails of 16 and 32 members on the member loop, with a repair: eager, captured and without
// posteriors.
template <class T> void run_repaired_cohorts(int budget) {
  std::mt19937 rng(6912832);
  const PCM h = with_empty_check(random_matrix(rng, 6, 13));
  const PCM logical = random_matrix(rng, 2, 13);
  const auto priors = random_priors<T>(rng, 13, 21, 5, 8);
  for (int count : {16, 32})
    for (int axes : {0, 1, 2})
      for (int bits : stores<T>()) {
        if (axes == 2 && bits) continue;
        auto members = shuffled(h, count, rng, [&](int m) { return axes == 1 || (axes == 2 && m % 2); });
        members.back() = members.front();
        for (int limit : {1, 2, count}) {
          auto o = cohort<T>(members, budget, limit, bits, bits == 8 ? 1 : 6);
          o.gpu.chunk_shots = 3;
          o.gpu.use_cuda_graph = false;
          o.repair = gpu::Repair::Lsd;
          Twin<T> twin(h, priors, o, &logical);
          gpu::Pipeline<T> eager(h, priors, o, &logical);
          o.gpu.use_cuda_graph = true;
          gpu::Pipeline<T> graph(h, priors, o, &logical);
          o.collect_posteriors = false;
          gpu::Pipeline<T> lean(h, priors, o, &logical);
          const auto tag = text("repaired cohort of ", count, " K ", limit, " axes ", axes, " bits ", bits, " budget ", budget);
          int call = 0;
          for (size_t shots : {1, 3, 4, 1, 1}) {
            Row input(shots * 7);
            if (call++) {
              input = random_row(rng, shots * 7);
              if (shots > 1) std::fill_n(input.begin(), 7, 0);
              input[shots * 7 - 1] = uint8_t(call % 2);
              // A zero row alone is answered from the first call without a launch.
              if (input == Row(7)) input[0] = 1;
            }
            for (bool want_logical : {false, true}) {
              const Row output = expect_same_call(eager, {&graph, &lean}, input, shots, want_logical, tag);
              twin.compare(eager, input, output, want_logical, tag);
            }
          }
          expect(graph.graph_launches() > 0 && lean.graph_launches() > 0, tag + ": graphs");
        }
      }
}

// The thresholds of the routes change the execution alone, also in the cached graphs of tails: chunks of 256 against
// eager ones of 32 and the CPU. Cohorts of 17 and 31 give the finaliser odd blocks and ballots.
template <class T> void run_admission_boundaries() {
  const PCM h(3, 5, {0, 3, 6, 6}, {0, 1, 3, 1, 2, 4});
  const std::vector<T> priors{T(.25), T(.75), T(1.5), T(.5), T(1.25)};
  int cell = 0;
  for (int width : {32, 64, 128, 256})
    for (int budget : {32, 33}) {
      const bool every = width >= 128 && budget == 32;
      for (int bits : every ? std::vector<int>{0, 8, 16} : std::vector<int>{cell % 3 * 8})
        for (bool vertical : every ? std::vector<bool>{false, true} : std::vector<bool>{cell++ % 2 == 1}) {
          if (bits && !std::is_same_v<T, float>) continue;
          Members members;
          for (int m = 0; m < (width == 128 ? 17 : width == 256 ? 31 : 16); ++m) members.push_back(member(h, vertical, m));
          auto o = cohort<T>(members, budget, 2, bits, bits == 8 ? 1 : 6);
          o.gpu.cooperative_threads = width;
          Twin<T> twin(h, priors, o);
          for (bool graph : {false, true}) {
            o.gpu.chunk_shots = 256;
            o.gpu.use_cuda_graph = graph;
            gpu::Pipeline<T> device(h, priors, o);
            o.gpu.chunk_shots = 32;
            o.gpu.use_cuda_graph = false;
            gpu::Pipeline<T> small(h, priors, o);
            const auto tag = text("boundary width ", width, " budget ", budget, " bits ", bits, " graph ", graph);
            int call = 0;
            // The largest shape allocates the state, then a small one is captured. A syndrome without a correction and one
            // with alternate, so that a repeated shape cannot keep a stale flag.
            for (size_t shots : {256, 1, 33, 1, 65, 1, 128, 257, 1, 1}) {
              Row input(shots * 3);
              input[shots * 3 - 3] = 1;
              input[shots * 3 - 1] = call++ % 2 == 0;
              const Row output = expect_same_call(device, {&small}, input, shots, false, tag);
              twin.compare(device, input, output, false, tag);
            }
            expect((device.graph_launches() > 0) == graph, tag + ": graphs");
          }
        }
    }
}

// The failure row has the first two members alone: a cohort of 2 that grows to 4 and 16 keeps it, to the bit, where a
// check that no correction meets spends every budget. The last shot is a zero syndrome.
template <class T> void run_failure_row(int bits_of_code, bool vertical) {
  std::mt19937 rng(617298);
  const PCM h = with_empty_check(random_matrix(rng, 8, bits_of_code));
  const auto priors = random_priors<T>(rng, bits_of_code, 29, 11, 8);
  const auto members = shuffled(h, 16, rng, [&](int) { return vertical; });
  Row input(34 * 9);
  for (size_t shot = 0; shot < 33; ++shot) {
    for (size_t check = 0; check < 8; ++check) input[shot * 9 + check] = (shot + check) % 3 == 0;
    input[shot * 9 + 8] = 1;
  }
  const size_t failed = 33 * size_t(bits_of_code);
  for (int bits : stores<T>()) {
    std::vector<T> pair_posteriors;
    Row pair_output;
    for (int count : {2, 4, 16}) {
      auto o = cohort<T>({members.begin(), members.begin() + count}, 4, 1, bits, bits == 8 ? 1 : 6);
      o.gpu.chunk_shots = 33;
      Twin<T> twin(h, priors, o);
      gpu::Pipeline<T> device(h, priors, o);
      const auto tag = text("failure row of ", count, " members, bits ", bits);
      for (int repeat = 0; repeat < 2; ++repeat) {
        const Row output = twin.decode(device, input, false, tag);
        for (size_t shot = 0; shot < 33; ++shot)
          expect(!device.converged()[shot] && device.iterations()[shot] == 4 && device.selected_members()[shot] == -1, tag + ": a full budget");
        if (count == 2) {
          pair_posteriors = device.posteriors();
          pair_output = output;
        }
        expect(cut(device.posteriors(), 0, failed) == cut(pair_posteriors, 0, failed), tag + ": posteriors of the pair");
        expect(cut(output, 0, failed) == cut(pair_output, 0, failed), tag + ": output of the pair");
      }
    }
  }
}

// The device's L2 denominator on the host: its tree of a fixed order, in double, lane by lane.
template <class T> double l2_tree(const std::vector<T>& row) {
  const int n = int(row.size());
  const auto squares = [&](double scale) {
    double lanes[32];
    for (int lane = 0; lane < 32; ++lane) {
      double s[4] = {};
      int b = lane;
      for (; b + 96 < n; b += 128)
        for (int k = 0; k < 4; ++k) {
          const double v = double(row[size_t(b + 32 * k)]) / scale;
          s[k] += v * v;
        }
      for (; b < n; b += 32) {
        const double v = double(row[size_t(b)]) / scale;
        s[0] += v * v;
      }
      lanes[lane] = (s[0] + s[1]) + (s[2] + s[3]);
    }
    for (int offset = 16; offset; offset /= 2) {
      double next[32];
      for (int lane = 0; lane < 32; ++lane) next[lane] = lanes[lane] + lanes[lane ^ offset];
      std::copy(next, next + 32, lanes);
    }
    return lanes[0];
  };
  const double sum = squares(1.0);
  return std::isfinite(sum) ? std::sqrt(sum) : -std::sqrt(squares(ensemble_detail::kL2OverflowScale));
}
// The L2 failure row. A lit check without edges fails both members with their priors as posteriors, so that the two equal
// rows publish prior / d, the denominator itself: of one shot, two and 256, whose launches differ. Floating rows have the
// bytes of the tree above and the CPU's row to rounding, integer rows and a zero syndrome the CPU's bytes. The squares of
// huge rows overflow and take the tree over the row divided by kL2OverflowScale; none raises.
template <class T> void run_l2_failure_tree(bool quick) {
  std::mt19937_64 rng(20261007);
  for (int n : quick ? std::vector<int>{33, 1000, 0} : std::vector<int>{1, 33, 129, 1000, 0})
    for (int bits : stores<T>())
      for (int pattern : {0, 1, 2}) {
        const PCM h(1, n, {0, 0}, {});
        std::vector<T> priors(static_cast<size_t>(n));
        // Signed zeros; magnitudes in [2^-4, 2^5) with full mantissas, whose double squares round, so that the bytes of a
        // double row show the order of the tree; huge ones.
        for (int b = 0; b < n; ++b)
          at(priors, b) = pattern == 0   ? (b % 2 ? -T(0) : T(0))
                          : pattern == 1 ? T(std::ldexp(1.0 + double(rng() >> 11) * 0x1p-53, int(rng() % 9) - 4) * (b % 3 ? 1.0 : -1.0))
                                         : (b % 2 ? -T(1) : T(1)) * (std::numeric_limits<T>::max() / T(16));
        auto o = cohort<T>(Members(2, member(h, false)), 1, 1, bits, bits == 8 ? 1 : 6);
        o.gpu.use_cuda_graph = pattern != 1;
        o.repair = pattern == 2 ? gpu::Repair::Lsd : gpu::Repair::None;
        std::optional<Twin<T>> twin;
        if (n) twin.emplace(h, priors, o);
        gpu::Pipeline<T> device(h, priors, o);
        const double d = l2_tree(priors);
        std::vector<T> tree(priors.size());
        for (size_t b = 0; b < tree.size(); ++b) {
          const double term = d == 0 ? 0.0 : d > 0 ? double(priors[b]) / d : double(priors[b]) / ensemble_detail::kL2OverflowScale / -d;
          tree[b] = T((0.0 + term + term) * (1.0 / 2.0));
        }
        for (bool failing : {true, false}) {
          const std::vector<T> want = n ? twin->answer({failing}).posterior : std::vector<T>{};
          for (size_t shots : {1, 2, 256}) {
            const auto tag = text("L2 row of ", n, " bits ", bits, " pattern ", pattern, " failing ", failing, " shots ", shots);
            Row output(shots * size_t(n));
            device.batch_decode_flat(Row(shots, failing), shots, output, false, false);
            expect(device.repair_invocations() == (failing && pattern == 2 ? shots : 0) && device.selected_members()[0] == (failing ? -1 : 0), tag);
            for (size_t shot = 0; shot < shots; ++shot) {
              const auto row = cut(device.posteriors(), shot, size_t(n));
              if (bits || !failing) {
                expect(same_bits(row, want), tag + ": the CPU's bytes");
                continue;
              }
              expect(same_bits(row, tree), tag + ": the bytes of the tree");
              expect(std::equal(row.begin(), row.end(), want.begin(), [&](T a, T b) {
                return std::abs(a - b) <= T(4 * (n + 1)) * std::numeric_limits<T>::epsilon() * std::abs(b);
              }), tag + ": the CPU's row to rounding");
            }
          }
        }
      }
  // A vertical floating cohort without columns has no terminal rows to export: it constructs, refills and decides as above.
  const PCM h(1, 0, {0, 0}, {});
  for (size_t slots : {0, 2}) {
    auto o = cohort<T>(Members(2, member(h, true)), 1);
    o.gpu.member_refill_slots = slots;
    gpu::Pipeline<T> device(h, {}, o);
    for (bool failing : {true, false})
      for (size_t shots : {1, 256}) {
        Row output;
        device.batch_decode_flat(Row(shots, failing), shots, output, false, false);
        for (size_t shot = 0; shot < shots; ++shot)
          expect(device.selected_members()[shot] == (failing ? -1 : 0) && device.converged()[shot] == !failing, "a vertical cohort without columns");
      }
  }
}

// The sum of a score keeps its order over the tails of the prefetch, and the lowest member of a tie wins.
template <class T> void run_score_tails() {
  const CutoffFixture<T> f;
  for (int n : {31, 32, 33, 65}) {
    auto indices = f.h.csr_ind;
    for (auto& bit : indices) bit = n - 1 - bit;
    const PCM h(7, n, f.h.csr_ptr, indices);
    std::vector<T> priors(size_t(n), T(.75));
    std::copy(f.priors.begin(), f.priors.end(), priors.rbegin());
    for (int count : {2, 4, 16, 32})
      for (int budget : {5, 128}) {
        Members members;
        for (int m = 0; m < count; ++m) members.push_back({kHorizontal, f.orders[m % 2 ? 7 : 0]});
        auto o = cohort<T>(members, budget);
        Twin<T> twin(h, priors, o);
        expect(twin.answer(f.target).selected == 1 && twin.answer(f.target).rounds == 3, "the first of the cheaper members wins");
        for (bool graph : {false, true}) {
          o.gpu.use_cuda_graph = graph;
          gpu::Pipeline<T> device(h, priors, o);
          for (int repeat = 0; repeat < 3; ++repeat) twin.decode(device, f.target, false, text("score tail of ", n, " bits"));
        }
      }
  }
}

// The choice among two or more candidates, with their costs summed again here, outside every decoder: in double in the
// order of the bits, whose last place can decide, or in the fixed point of the Integer rule. Each member's round and bits
// are those of the member alone, since members do not act on one another. The published scores have these sums' bits, the
// largest value or infinity for a member that is no candidate, and 0 where the kernel needs none: for a single candidate
// and for round 0. The second family of priors has two magnitudes, so that different corrections cost the same in exact
// arithmetic, and only the rounding of the ordered sum parts them.
template <class T> void run_candidate_scores() {
  std::mt19937 rng(4093171);
  constexpr int budget = 5;
  {
    const PCM h(2, 3, {0, 2, 4}, {0, 1, 1, 2});
    BpOptions<T> bp;
    bp.max_iterations = budget;
    for (int count : {1, 2})
      for (auto arithmetic : {kInteger, kDouble}) {
        const auto members = SerialScheduleEnsemble<T>::generate_members(h, count, 19, {kHorizontal});
        const SerialScheduleEnsembleGpu<T> owner(h, {T(1), T(-1), T(0)}, members, bp, 1, {}, arithmetic);
        expect_equal(owner.device_score_table_bytes(), count == 1 ? 0 : arithmetic == kInteger ? 4 * sizeof(long long) : 6 * sizeof(double), "bytes of the score tables");
      }
  }
  const auto bits_of = [](double value) {
    long long pattern = 0;
    std::memcpy(&pattern, &value, sizeof pattern);
    return pattern;
  };
  int decided = 0, hairline = 0, retied = 0;
  for (int n : {31, 64, 76})
    for (bool two_costs : {false, true}) {
      const PCM h = random_matrix(rng, 11, n);
      auto priors = random_priors<T>(rng, two_costs ? 0 : n, 41, 16, 8);
      while (int(priors.size()) < n) {
        const T sign = rng() % 2 ? T(1) : T(-1);
        priors.push_back(sign * T(1 + int(rng() % 2)) / T(2));
      }
      std::vector<double> zero, one;
      for (const double x : priors) {
        const double soft = std::log1p(std::exp(-std::abs(x)));
        zero.push_back(std::max(-x, 0.0) + soft);
        one.push_back(std::max(x, 0.0) + soft);
      }
      const auto fixed = build_serial_ensemble_score_fixed_point(zero.data(), one.data(), n);
      const auto members = shuffled(h, 32, rng, [](int) { return false; });
      const auto targets = random_syndromes(h, rng);
      for (int bits : stores<T>()) {
        const int fraction = bits == 8 ? 1 : 6;
        std::vector<std::vector<Answer<T>>> alone;
        for (const auto& one_member : members) {
          auto o = cohort<T>({one_member}, budget, 1, bits, fraction);
          Twin<T> twin(h, priors, o);
          auto& answers = alone.emplace_back();
          for (const Row& target : targets) answers.push_back(twin.answer(target));
        }
        for (int count : {2, 4, 16, 32})
          for (int limit : {1, 2})
            for (int width : {128, 64})
              for (bool graph : {false, true})
                for (auto arithmetic : {kDouble, kInteger}) {
                  const bool integer = arithmetic == kInteger;
                  auto o = cohort<T>({members.begin(), members.begin() + count}, budget, limit, bits, fraction);
                  o.score_arithmetic = arithmetic;
                  o.gpu.cooperative_threads = width;
                  o.gpu.use_cuda_graph = graph;
                  Twin<T> twin(h, priors, o);
                  gpu::Pipeline<T> batch(h, priors, o), single(h, priors, o);
                  batch.capture_candidate_scores(targets.size());
                  single.capture_candidate_scores(1);
                  const auto tag = text("scores of ", n, " bits ", bits, " M ", count, " K ", limit, " width ", width, " graph ", graph, " integer ", integer);
                  twin.decode(batch, joined(targets), false, tag);
                  for (size_t shot = 0; shot < targets.size(); ++shot) {
                    std::vector<int> rounds;
                    for (int m = 0; m < count; ++m)
                      if (at(alone, m)[shot].converged) rounds.push_back(at(alone, m)[shot].rounds);
                    std::sort(rounds.begin(), rounds.end());
                    const int cutoff = int(rounds.size()) >= limit ? rounds[size_t(limit - 1)] : budget;
                    std::vector<int> candidates;
                    std::vector<double> sum(size_t(count), 0.0);
                    std::vector<long long> score(size_t(count), fixed.base);
                    for (int m = 0; m < count; ++m) {
                      const auto& own = at(alone, m)[shot];
                      if (!own.converged || own.rounds > cutoff) continue;
                      candidates.push_back(m);
                      for (int b = 0; b < n; ++b) {
                        if (own.rounds) at(sum, m) += at(at(own.correction, b) ? one : zero, b);
                        if (at(own.correction, b)) at(score, m) += at(fixed.delta, b);
                      }
                    }
                    const auto cheapest = [&](const auto& costs, int but) {
                      int best = -1;
                      for (const int m : candidates)
                        if (m != but && (best < 0 || at(costs, m) < at(costs, best))) best = m;
                      return best;
                    };
                    const int by_sum = cheapest(sum, -1), by_score = cheapest(score, -1), chosen = integer ? by_score : by_sum;
                    std::vector<long long> want(size_t(count), integer ? std::numeric_limits<long long>::max() : bits_of(std::numeric_limits<double>::infinity()));
                    for (const int m : candidates)
                      at(want, m) = candidates.size() == 1 || at(alone, m)[shot].rounds == 0 ? 0 : integer ? at(score, m) : bits_of(at(sum, m));
                    if (candidates.size() > 1) {
                      const int second = cheapest(sum, by_sum);
                      decided += !integer;
                      hairline += !integer && at(sum, second) - at(sum, by_sum) < 1e-9 && at(alone, second)[shot].correction != at(alone, by_sum)[shot].correction;
                      retied += !integer && by_sum != by_score;
                      expect(by_sum == by_score || at(score, by_sum) == at(score, by_score), tag + ": the rules differ on a tie alone");
                    }
                    const auto& cpu = twin.answer(targets[shot]);
                    expect(cpu.selected == chosen && cpu.rounds == cutoff, tag + ": the choice of the sums");
                    expect(cut(batch.candidate_scores(), shot, size_t(count)) == want, tag + ": scores of a batch");
                    twin.decode(single, targets[shot], false, tag + " alone");
                    expect(cut(single.candidate_scores(), 0, size_t(count)) == want, tag + ": scores of a shot");
                  }
                }
      }
    }
  expect(decided >= 300, "shots with two or more candidates");
  expect(hairline > 0, "a winner that the order of the sum alone decides");
  expect(retied > 0, "a tie of the Integer rule that the sum in double breaks");
}

// Priors at and beyond the ends of every int8 format, to the bit, with the integer width named.
void run_int8_formats() {
  const PCM h(2, 9, {0, 9, 9}, {0, 1, 2, 3, 4, 5, 6, 7, 8});
  const std::vector<float> priors{-100.f, -12.f, -2.f, -.25f, 0.f, .25f, 2.f, 12.f, 100.f};
  for (bool vertical : {false, true})
    for (int fraction : {0, 1, 2, 6})
      for (bool graph : {false, true}) {
        Members members(2, member(h, vertical));
        std::reverse(members[1].order.begin(), members[1].order.end());
        auto o = cohort<float>(members, 2, 1, 8, fraction);
        o.gpu.integer_bits = 7 - fraction;
        o.gpu.chunk_shots = 3;
        o.gpu.use_cuda_graph = graph;
        Twin<float> twin(h, priors, o);
        twin.match = Match::Equal;
        gpu::Pipeline<float> device(h, priors, o);
        expect_equal(device.options().gpu.integer_bits, 7 - fraction, "integer bits of an ensemble");
        for (int shots : {1, 4, 1, 4}) {
          Row input;
          for (int shot = 0; shot < shots; ++shot) input.insert(input.end(), {uint8_t(shot % 2), uint8_t(shot % 3 != 1)});
          twin.decode(device, input, false, text("int8 cohort with ", fraction, " fractional bits"));
        }
        expect((device.graph_launches() > 0) == graph, "int8 cohort: graphs");
      }
}
// The direct int8 decoder at every split of its byte, and with a posterior wider than the messages, which the horizontal
// schedule has alone.
void run_int8() {
  const std::pair<int, int> formats[] = {{0, 3}, {0, 7}, {1, 2}, {1, 6}, {3, 0}, {3, 4}, {6, 0}, {6, 1}};
  std::mt19937 rng(690008);
  for (int fixture = 0; fixture < 4; ++fixture) {
    const PCM h = random_matrix(rng, fixture + 4, fixture * 3 + 8);
    const auto llrs = fixture % 2 ? random_priors<double>(rng, h.bit_count, 255, 127, 1) : random_priors<double>(rng, h.bit_count, 30, 8, 4);
    const Rows targets = random_syndromes(h, rng);
    for (bool vertical : {false, true})
      for (const auto& [fraction, integer] : formats)
        for (int posterior : integer < 7 - fraction && !vertical ? std::vector<int>{integer, 7 - fraction} : std::vector<int>{integer})
          for (bool sticky : {false, true}) {
            BpOptions<float> o;
            o.max_iterations = 5;
            o.schedule = schedule_of(vertical);
            o.min_sum_offset = 1;
            o.min_sum_normalization = .75F;
            GpuOptions g;
            g.chunk_shots = 7;
            g.message_bits = 8;
            g.fractional_bits = fraction;
            g.integer_bits = integer;
            g.posterior_integer_bits = posterior;
            g.sticky_posterior = sticky;
            expect_lane<int8_t>(h, llrs, targets, o, g,
                                text("int8 fixture ", fixture, " vertical ", vertical, " F ", fraction, " I ", integer, " J ", posterior, " sticky ", sticky));
          }
  }
}
// The ends of the int8 range: a row of one bit sends its code whole at normalisation 1, beside priors at and beyond every
// ceiling, so that the largest codes of messages and posteriors are reached.
void run_int8_ends() {
  const PCM h(4, 5, {0, 1, 4, 6, 9}, {0, 0, 1, 2, 2, 3, 1, 3, 4});
  for (bool vertical : {false, true})
    for (int fraction : {0, 1, 2, 6})
      for (bool sticky : {false, true}) {
        BpOptions<float> o;
        o.max_iterations = 5;
        o.schedule = schedule_of(vertical);
        GpuOptions g;
        g.message_bits = 8;
        g.fractional_bits = fraction;
        g.sticky_posterior = sticky;
        expect_lane<int8_t>(h, {1000, -1000, 63.5, -127, .5}, all_syndromes(4), o, g, text("int8 ends, vertical ", vertical, " F ", fraction, " sticky ", sticky));
      }
}
// Priors that only double tells apart keep their order through the double master, as LLRs and as probabilities; native
// probabilities without a master are clamped as the CPU clamps them.
void run_int8_master() {
  const PCM h(2, 2, {0, 2, 4}, {0, 1, 0, 1});
  GpuOptions g;
  g.message_bits = 8;
  g.fractional_bits = 1;
  const auto compare = [](BpDecoderGpu<float>&& device, BpSimdDecoder<int8_t>&& cpu, const char* what) {
    for (const Row& target : Rows{{0, 0}, {1, 1}, {1, 0}}) {
      expect(device.decode(target) == cpu.decode(target), text(what, ": bits"));
      const auto posterior = cpu.decoding_llrs();
      expect(std::equal(posterior.begin(), posterior.end(), device.decoding_llrs.begin()), text(what, ": posterior"));
    }
  };
  for (int budget : {0, 1, 5}) {
    BpOptions<float> o;
    o.schedule = BpSchedule::SerialHorizontalCheckwise;
    o.max_iterations = budget;
    for (bool probability : {false, true}) {
      const auto raw = probability ? std::vector<double>{.6, .6000000001} : std::vector<double>{.2, .2000000001};
      auto master = raw;
      if (probability)
        for (auto& v : master) v = bsc_prob_to_llr<double>(v);
      compare({h, std::vector<float>(master.begin(), master.end()), o, g, {}, &master}, {h, raw, !probability, budget, 1}, "double master");
    }
    const std::vector<float> native{.6F, .6000000001F};
    compare({h, BpChannelInput<float>::from_probabilities(native), o, g}, {h, std::vector<double>(native.begin(), native.end()), false, budget, 1}, "native probabilities");
  }
}
// The parity of the checks that the horizontal integer kernels track against the CPU's walk of the rows: a zero syndrome
// starts from the parity of the priors' codes, or takes the shortcut where they are positive, and a budget of zero
// publishes the priors; with the state in shared memory or not.
template <class Code> void run_tracked_parity() {
  constexpr int bits = 8 * int(sizeof(Code));
  BpOptions<float> o;
  o.schedule = BpSchedule::SerialHorizontalCheckwise;
  o.min_sum_normalization = .75F;
  GpuOptions g;
  g.message_bits = bits;
  g.fractional_bits = bits == 8 ? 2 : 6;
  const PCM small(4, 6, {0, 3, 6, 8, 11}, {0, 1, 2, 2, 3, 4, 4, 5, 0, 3, 5});
  // Rows of four or five bits whose waves have more of them than a block has warps: one thread takes a row.
  std::mt19937 rng(20261009 + sizeof(Code));
  std::vector<std::vector<int>> rows(400);
  for (size_t r = 0; r < rows.size(); ++r) {
    while (rows[r].size() < 4 + r % 2) {
      const int bit = int(rng() % 640);
      if (std::find(rows[r].begin(), rows[r].end(), bit) == rows[r].end()) rows[r].push_back(bit);
    }
    std::sort(rows[r].begin(), rows[r].end());
  }
  const PCM sparse = pcm_from_rows(640, rows);
  const auto prior = random_priors<double>(rng, 640, 41, 6, 4);
  Rows targets{Row(400)};
  while (targets.size() < 40) {
    Row error(640);
    for (auto& bit : error) bit = rng() % 100 < 2;
    targets.push_back(syndrome_of(sparse, error));
  }
  for (auto staging : {GpuBpStaging::Auto, GpuBpStaging::Global}) {
    g.bp_staging = staging;
    const auto tag = text("tracked parity, bits ", bits, " staging ", int(staging));
    for (int budget : {0, 1, 5}) {
      o.max_iterations = budget;
      expect_lane<Code>(small, {2, -.5, 1.5, -3, .25, 4}, all_syndromes(4), o, g, tag);
      expect_lane<Code>(small, {1, 2, .5, 3, 1.5, .75}, all_syndromes(4), o, g, tag);
    }
    o.max_iterations = 8;
    expect_lane<Code>(sparse, prior, targets, o, g, tag + " threads");
  }
}
// A horizontal integer decoder keeps its state in shared memory for one shot and in device memory, with the parity words,
// for more shots than the card has multiprocessors: each call says which, and both publish the same.
void run_launch_staging() {
  std::mt19937 rng(20261009);
  const PCM h = random_matrix(rng, 24, 60), logical(0, 60, {0}, {});
  const auto priors = random_priors<float>(rng, 60, 41, 10, 4);
  for (int bits : {8, 16}) {
    auto o = cohort<float>({}, 5, 1, bits, ensemble_simd::kFractionalBitsFromContext);
    o.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
    o.gpu.chunk_shots = 2048;
    gpu::Pipeline<float> owner(h, priors, o, &logical);
    o.gpu.bp_staging = GpuBpStaging::Global;
    gpu::Pipeline<float> global(h, priors, o, &logical);
    const auto tag = text("staging of a launch, bits ", bits);
    expect_equal(route(owner, 1, "head.staging"), "posterior_messages", tag);
    expect_equal(route(owner, 2048, "head.staging"), "global", tag);
    expect_equal(route(owner, 1, "head.dynamic_shared_bytes"), std::to_string(bits / 8 * (h.bit_count + h.edge_count)), tag);
    expect_equal(route(owner, 2048, "head.dynamic_shared_bytes"), std::to_string(gpu::bp_parity_bytes(h.check_count)), tag);
    for (size_t shots : {1, 64, 2048}) expect_same_call(global, {&owner}, random_row(rng, shots * 24), shots, false, tag);
  }
}
// The repair of a quantised decoder reads the posterior and each column's remainder of the quantised prior.
template <class Code> void run_quantised_repairs() {
  constexpr int bits = 8 * int(sizeof(Code)), fraction = bits == 8 ? 1 : 6;
  std::mt19937 rng(690816);
  for (int fixture = 0; fixture < 4; ++fixture) {
    const PCM h = random_matrix(rng, 5 + fixture, 9 + 2 * fixture);
    const auto llrs = random_priors<float>(rng, h.bit_count, 31, 8, 8);
    for (auto schedule : kSchedules)
      for (auto repair : {gpu::Repair::Osd, gpu::Repair::Lsd}) {
        auto o = cohort<float>({}, 1, 1, bits, fraction);
        o.bp.schedule = schedule;
        o.gpu.sticky_posterior = serial(schedule);
        o.gpu.use_cuda_graph = fixture % 2;
        o.gpu.chunk_shots = 7;
        o.repair = repair;
        gpu::Pipeline<float> device(h, llrs, o);
        BpSimdDecoder<Code> lane(h, {llrs.begin(), llrs.end()}, true, 1, fraction, 0., 1, 0, 1., schedule);
        lane.set_backend_request("scalar");
        OsdDecoder<float> osd(h);
        LsdDecoder<float> lsd(h);
        const auto tag = text("quantised repair, fixture ", fixture, " bits ", bits, " schedule ", int(schedule));
        const Rows targets = random_syndromes(h, rng);
        std::vector<Answer<float>> wants;
        size_t repairs = 0;
        for (const Row& target : targets) {
          Answer<float> want = lane_answer(lane, target);
          want.selected = want.converged ? 0 : -1;
          repairs += !want.converged;
          if (!want.converged) {
            auto soft = want.posterior;
            for (size_t b = 0; b < soft.size(); ++b)
              soft[b] = float(double(soft[b]) + (lane.channel_llrs_master()[b] - lane.dequantize(lane.channel_llrs_quantized()[b])));
            want.correction = repair == gpu::Repair::Osd ? osd.solve(target, soft) : lsd.solve(target, soft);
          }
          Row output(size_t(h.bit_count));
          device.batch_decode_flat(target, 1, output, false, false);
          expect_shot(published(device), output, 0, want, Match::Close, tag);
          expect_equal(device.repair_invocations(), size_t(!want.converged), tag);
          wants.push_back(std::move(want));
        }
        Row output(targets.size() * size_t(h.bit_count));
        device.batch_decode_flat(joined(targets), targets.size(), output, false, false);
        for (size_t shot = 0; shot < targets.size(); ++shot)
          expect_shot(published(device), cut(output, shot, size_t(h.bit_count)), shot, wants[shot], Match::Close, tag + ", a batch");
        expect_equal(device.repair_invocations(), repairs, tag + ", a batch");
      }
  }
}
// Both flooding schedules are one saturating sum of a column's messages, in the order of its rows: bit 0 takes the largest message
// twice and then its negative. Row 4 has no bits, so that half of the targets spend the budget; the other rows have one to three.
// The state of a shot lies in the shared memory of its block, and it keeps nothing an edge.
template <class Code> void run_integer_flooding() {
  const PCM h(7, 5, {0, 1, 2, 3, 4, 4, 7, 9}, {0, 0, 0, 1, 2, 3, 4, 2, 3});
  const std::vector<double> prior{2000, 0, -1, 1, 2};
  constexpr int bits = 8 * int(sizeof(Code)), most = bits == 8 ? 6 : 8;
  for (int fraction = bits == 8 ? 0 : 5; fraction <= most; ++fraction)
    for (auto schedule : {BpSchedule::Flooding, BpSchedule::SingleScanFlooding})
      for (bool scaled : {false, true}) {
        BpOptions<float> o;
        o.schedule = schedule;
        o.max_iterations = scaled ? 3 : 1;
        o.syndrome_check_interval = scaled ? 2 : 1;
        o.min_sum_offset = scaled ? 1.F : 0.F;
        o.min_sum_normalization = scaled ? .75F : 1.F;
        GpuOptions g;
        g.message_bits = bits;
        g.fractional_bits = fraction;
        g.sticky_posterior = false;
        g.chunk_shots = 3;
        g.cooperative_threads = fraction % 2 ? 32 : 128;
        const auto tag = text("integer flooding, bits ", bits, " F ", fraction, " schedule ", int(schedule), " scaled ", scaled);
        expect_lane<Code>(h, prior, all_syndromes(7), o, g, tag);
        BpDecoderGpu<float> device(h, std::vector<float>(prior.begin(), prior.end()), o, g);
        Rows output;
        device.batch_decode(Rows(5, {0, 0, 1, 1, 1, 0, 0}), output);
        const int top = std::numeric_limits<Code>::max(), message = std::min(top, 100 << fraction);
        if (!scaled) expect_equal(device.batch_posteriors()[0], std::ldexp(float(top - message), -fraction), tag + ": the order of a saturating sum");
        const size_t shot = size_t(h.bit_count) * (sizeof(float) + 1) + size_t(h.check_count) + sizeof(int) + 1;
        expect(std::string(device.staging_info().mode) == "rows" && device.device_workspace_bytes() == 3 * shot + 4 * sizeof(float) + 1, tag + ": scratch");
      }
}
// An int8 cohort of three against its members, decoded one by one on the CPU's direct lane, each on the matrix whose rows
// stand in its order, at budgets that grow to the round of the cutoff: the choice in fixed point, the failure row of the
// first two members, and its repair.
void run_int8_members() {
  std::mt19937 rng(690081);
  for (int fixture = 0; fixture < 4; ++fixture) {
    const PCM h = random_matrix(rng, 5 + fixture, 11 + fixture * 2);
    const auto llrs = random_priors<float>(rng, h.bit_count, 21, 6, 4);
    const std::vector<double> prior(llrs.begin(), llrs.end());
    const auto members = shuffled(h, 3, rng, [](int) { return false; });
    std::vector<PCM> permuted;
    for (const auto& one : members) {
      std::vector<std::vector<int>> rows;
      for (const int r : one.order) rows.emplace_back(h.csr_ind.begin() + at(h.csr_ptr, r), h.csr_ind.begin() + at(h.csr_ptr, r + 1));
      permuted.push_back(pcm_from_rows(h.bit_count, rows));
    }
    std::vector<double> zero_cost, one_cost;
    for (const double x : prior) {
      const double soft = std::log1p(std::exp(-std::abs(x)));
      zero_cost.push_back(std::max(-x, 0.) + soft);
      one_cost.push_back(std::max(x, 0.) + soft);
    }
    const auto fixed = build_serial_ensemble_score_fixed_point(zero_cost.data(), one_cost.data(), h.bit_count);
    for (int limit : {1, 2, 3}) {
      auto o = cohort<float>(members, 5, limit, 8, 1);
      o.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
      o.gpu.sticky_posterior = fixture % 2;
      o.failure_aggregate = SerialEnsembleFailureAggregate::FirstTwo;
      auto owner = bare(h, llrs, o);
      o.gpu.use_cuda_graph = fixture % 2;
      o.repair = gpu::Repair::Osd;
      gpu::Pipeline<float> with_osd(h, llrs, o);
      o.repair = gpu::Repair::Lsd;
      gpu::Pipeline<float> with_lsd(h, llrs, o);
      OsdDecoder<float> osd(h);
      LsdDecoder<float> lsd(h);
      for (const Row& target : random_syndromes(h, rng)) {
        std::vector<Answer<float>> own(3);
        int cutoff = 0, candidates = 0;
        for (int budget = 1; budget <= 5 && candidates < limit; ++budget) {
          candidates = 0;
          for (size_t m = 0; m < 3; ++m) {
            BpSimdDecoder<int8_t> lane(permuted[m], prior, true, budget, 1, 0., 1, 0, 1., BpSchedule::SerialHorizontalCheckwise);
            lane.set_backend_request("scalar");
            lane.set_sticky_posterior(o.gpu.sticky_posterior);
            Row turned;
            for (const int r : members[m].order) turned.push_back(at(target, r));
            own[m] = lane_answer(lane, turned);
            candidates += own[m].converged;
            cutoff = std::max(cutoff, own[m].rounds);
          }
        }
        int selected = -1;
        long long best = 0;
        for (int m = 0; m < 3; ++m) {
          long long cost = fixed.base;
          for (size_t b = 0; b < prior.size(); ++b)
            if (at(own, m).correction[b]) cost += fixed.delta[b];
          if (!at(own, m).converged || (selected >= 0 && cost >= best)) continue;
          best = cost;
          selected = m;
        }
        Answer<float> want = own[size_t(std::max(selected, 0))];
        want.rounds = cutoff;
        want.selected = selected;
        if (selected < 0) want.posterior = l2_unit_row(std::span<const float>(own[0].posterior), std::span<const float>(own[1].posterior));
        const auto tag = text("int8 members, fixture ", fixture, " K ", limit);
        Row output(size_t(h.bit_count));
        owner.batch_decode_flat(target, 1, output);
        expect_shot(published(owner), output, 0, want, Match::Close, tag);
        for (auto* device : {&with_osd, &with_lsd}) {
          if (selected < 0) want.correction = device == &with_osd ? osd.solve(target, want.posterior) : lsd.solve(target, want.posterior);
          device->batch_decode_flat(target, 1, output, false, false);
          expect_shot(published(*device), output, 0, want, Match::Close, tag + " repaired");
          expect_equal(device->repair_invocations(), size_t(selected < 0), tag);
        }
      }
    }
  }
}

// A budget of zero publishes the priors: signed zeros and the least numbers keep the rule of the hard decision.
template <class T> void run_signs() {
  const PCM h(1, 6, {0, 6}, {0, 1, 2, 3, 4, 5});
  const std::vector<T> llrs{T(0), -T(0), std::numeric_limits<T>::denorm_min(), T(1e-8), -T(1e-8), std::numeric_limits<T>::epsilon()};
  for (auto schedule : kSchedules)
    for (auto update : kUpdates) {
      if (serial(schedule) && update == BpCheckUpdate::ProductSumProbabilityRatios) continue;
      BpOptions<T> o;
      o.schedule = schedule;
      o.check_update = update;
      GpuOptions g;
      g.allow_approximate_math = true;
      auto cpu = scalar_bp(h, BpChannelInput<T>::from_llrs(llrs), o);
      BpDecoderGpu<T> device(h, llrs, o, g);
      for (const Row& target : Rows{{1}, {0}, {1}}) expect_single(device, cpu, target, Match::Close, text("signs, schedule ", int(schedule), " update ", int(update)));
    }
}
template <class T> void run_probability_ratios() {
  const PCM h(2, 3, {0, 2, 4}, {0, 1, 1, 2});
  for (auto schedule : {BpSchedule::Flooding, BpSchedule::SingleScanFlooding})
    for (int budget : {0, 1, 5})
      for (const auto& probabilities : {std::vector<T>{T(.6), T(.9), T(.05)}, std::vector<T>{T(0), T(1), T(.5)}, std::vector<T>{T(.01), T(.2), T(.49)}}) {
        BpOptions<T> o;
        o.schedule = schedule;
        o.max_iterations = budget;
        o.check_update = BpCheckUpdate::ProductSumProbabilityRatios;
        const auto channel = BpChannelInput<T>::from_probabilities(probabilities);
        auto cpu = scalar_bp(h, channel, o);
        BpDecoderGpu<T> device(h, channel, o);
        for (const Row& target : all_syndromes(2)) expect_single(device, cpu, target, Match::Close, text("probability ratios, schedule ", int(schedule), " budget ", budget));
      }
}

// What a constructor refuses: a member without an order, and integer formats, each in its own words on a direct decoder
// and on a cohort. The formats without a text are the ends of what is admitted.
void run_refusals() {
  const PCM h(1, 2, {0, 2}, {0, 1});
  const std::vector<float> llrs{1.f, 1.f};
  for (auto axis : {kHorizontal, kVertical})
    expect(!refusal([&] { SerialScheduleEnsembleGpu<float>(h, llrs, {{axis, {}}, {axis, {}}}, BpOptions<float>{}, 1, GpuOptions{}); }).empty(), "a member without an order");
  struct Format { int bits, fraction, integer, posterior; const char* refusal; };
  const Format formats[] = {
      {8, 1, -2, -1, "integer_bits must be non-negative"},
      {8, 0, 0, -1, "integer_bits + fractional_bits must be at least 1"},
      {8, 1, 7, -1, "1 sign + integer_bits + fractional_bits must fit message_bits"},
      {16, 6, 10, -1, "1 sign + integer_bits + fractional_bits must fit message_bits"},
      {8, 1, 5, 4, "posterior_integer_bits must be at least integer_bits"},
      {8, 1, 5, 7, "1 sign + posterior_integer_bits + fractional_bits must fit message_bits"},
      {16, 6, -1, 10, "1 sign + posterior_integer_bits + fractional_bits must fit message_bits"},
      {0, 0, 3, -1, "integer_bits and posterior_integer_bits require integer messages"},
      {0, 0, -1, 3, "integer_bits and posterior_integer_bits require integer messages"},
      {8, 7, -1, -1, "fractional_bits must be in [0,6]"},
      {16, 15, -1, -1, "[0,14]"},
      {8, -2, -1, -1, "fractional_bits must be in [0,6]"},
      {8, 0, -1, -1, nullptr}, {8, 6, -1, -1, nullptr}, {8, 2, 0, 5, nullptr},
      {16, 0, -1, -1, nullptr}, {16, 4, -1, -1, nullptr}, {16, 9, -1, -1, nullptr},
      {16, 14, -1, -1, nullptr}, {16, 6, 1, 9, nullptr}};
  for (const auto& f : formats)
    for (bool ensemble : {false, true}) {
      GpuOptions g;
      g.message_bits = f.bits;
      if (f.bits) g.fractional_bits = f.fraction;
      g.integer_bits = f.integer;
      g.posterior_integer_bits = f.posterior;
      BpOptions<float> o;
      o.max_iterations = 1;
      const auto message = refusal([&] {
        if (ensemble) SerialScheduleEnsembleGpu<float>(h, llrs, Members(2, member(h, false)), o, 1, g);
        else BpDecoderGpu<float>(h, llrs, o, g);
      });
      expect(f.refusal ? message.find(f.refusal) != std::string::npos : message.empty(),
             text("format bits ", f.bits, " F ", f.fraction, " I ", f.integer, " J ", f.posterior, " ensemble ", ensemble, ": ", message));
    }
  // An omitted fraction follows the axis and the size of the cohort: Q4.3 for a horizontal member of 16.
  GpuOptions g;
  g.message_bits = 8;
  expect(gpu::resolved_member_fraction(g, member(h, false), 15) == 1 && gpu::resolved_member_fraction(g, member(h, false), 16) == 3 &&
             gpu::resolved_member_fraction(g, member(h, true), 16) == 2, "an omitted int8 fraction");
}
// Bit 0 meets two rows whose other bits have the largest float; row 2 holds bit 3 alone against its prior, so that the
// shot fails. The posterior of the two largest messages stays finite, the repair satisfies the shot, and the next call is
// as good as the first.
void run_largest_priors(int members, int budget) {
  const PCM h(3, 4, {0, 2, 4, 5}, {0, 1, 0, 2, 3});
  const float big = std::numeric_limits<float>::max();
  for (auto repair : {gpu::Repair::Osd, gpu::Repair::Lsd})
    for (bool graph : {false, true})
      for (bool collect : {false, true}) {
        auto o = cohort<float>(Members(size_t(members), member(h, false)), budget);
        o.failure_aggregate = SerialEnsembleFailureAggregate::Both;
        o.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
        o.repair = repair;
        o.gpu.use_cuda_graph = graph;
        o.collect_posteriors = collect;
        gpu::Pipeline<float> device(h, {1.f, big, big, big}, o);
        size_t repairs = 0;
        for (int call = 0; call < 2; ++call) {
          Row output(4);
          device.batch_decode_flat(Row{1, 1, 1}, 1, output, false, false);
          if (!call) repairs = device.repair_invocations();
          expect(repairs > 0 && device.repair_invocations() == repairs, "largest priors: a repair");
          expect(device.satisfied() == Row{1} && (output[0] ^ output[1]) == 1 && (output[0] ^ output[2]) == 1 && output[3] == 1, "largest priors: satisfied");
          device.batch_decode_flat(Row{0, 0, 0}, 1, output, false, false);
          expect(output == Row(4) && device.satisfied() == Row{1}, "largest priors: the next call");
        }
      }
}

// Many clusters that grow at once, apart or joined in a ring, and OSD over the bounds of its parallel row choice.
template <class T> void run_parallel_repairs() {
  for (int checks : {8, 65})
    for (bool ring : {false, true}) {
      std::vector<std::vector<int>> rows;
      for (int r = 0; r < checks; ++r) {
        rows.push_back({2 * r, 2 * r + 1});
        if (ring) rows.back().push_back(2 * ((r + 1) % checks));
        std::sort(rows.back().begin(), rows.back().end());
      }
      const PCM h = pcm_from_rows(2 * checks, rows);
      std::vector<T> llrs;
      for (int b = 0; b < 2 * checks; ++b) llrs.push_back(T(b % 5 - 2) / T(2));
      Rows targets(4, Row(size_t(checks), 1));
      targets[2].assign(size_t(checks), 0);
      for (size_t r = 0; r < size_t(checks); ++r) targets[1][r] = r % 2;
      for (int threads : {32, 128, 1024})
        for (int step : {1, 3}) {
          LsdOptions<T> o;
          o.bits_per_step = step;
          o.candidate_tie_shift = -3;
          GpuOptions g;
          g.cooperative_threads = threads;
          expect_solves(LsdDecoder<T>(h, o), LsdDecoderGpu<T>(h, o, g), targets, llrs, text("LSD of ", checks, " clusters, ring ", ring, " threads ", threads));
        }
    }
  std::mt19937 rng(690057);
  std::vector<PCM> fixtures{PCM(0, 0, {0}, {}), PCM(3, 0, {0, 0, 0, 0}, {}), PCM(0, 3, {0}, {})};
  for (const auto& [checks, bits] : {std::pair{8, 96}, std::pair{513, 97}, std::pair{8, 10000}}) fixtures.push_back(random_matrix(rng, checks, bits));
  for (const PCM& h : fixtures) {
    const auto llrs = random_priors<T>(rng, h.bit_count, 9, 4, 4);
    Rows targets = random_syndromes(h, rng);
    targets.resize(6);
    for (int threads : {32, 128, 1024}) {
      GpuOptions g;
      g.cooperative_threads = threads;
      expect_solves(OsdDecoder<T>(h), OsdDecoderGpu<T>(h, {}, g), targets, llrs, text("OSD of ", h.check_count, " by ", h.bit_count, " threads ", threads));
    }
  }
}

// Integer messages on dense horizontal rows, which share one bit within a component, so that a wave has two at most. The
// mean degree is above eight, which enters the path of a warp a row; odd degrees cross its tiles, a row of one bit covers
// the sentinels of the minima, and the empty row fails for certain.
void run_dense_horizontal(bool quick) {
  const int degrees[]{9, 31, 32, 33, 63, 65, 1, 0};
  const double values[]{0.0, -0.0, .2, .2000000001, -200., 200., -1., 1., .03125, -.03125};
  for (bool apart : {false, true}) {
    const int n = apart ? 192 : 96;
    std::vector<std::vector<int>> rows, logical_rows;
    Rows targets(4, Row(8));
    for (int r = 0; r < 8; ++r) {
      std::iota(rows.emplace_back(size_t(degrees[r])).begin(), rows.back().end(), apart ? r % 2 * 96 : 0);
      at(targets[1], r) = degrees[r] > 0;  // an error on the shared bit of each component
      at(targets[2], r) = r % 2 || r == 7;
      at(targets[3], r) = r % 2 == 0 || r == 7;
    }
    for (int degree : {0, 33, 65, 65}) {
      logical_rows.emplace_back();
      for (int e = 0; e < degree; ++e) logical_rows.back().push_back(e * 17 % n);
    }
    const PCM h = pcm_from_rows(n, rows), logical = pcm_from_rows(n, logical_rows);
    std::vector<double> master, ends;
    for (int b = 0; b < n; ++b) {
      master.push_back(values[b % 10]);
      ends.push_back(b % 2 ? -200. : 200.);  // a code of two bits has three values, and could not rank the master
    }
    for (int width : quick ? std::vector<int>{32, 128} : std::vector<int>{32, 64, 128, 256})
      for (int fraction : quick ? std::vector<int>{1, 6} : std::vector<int>{0, 1, 3, 6})
        for (int magnitude : quick ? std::vector<int>{8} : std::vector<int>{2, 4, 8})
          for (bool sticky : {false, true}) {
            if (magnitude - 1 - fraction < 0) continue;
            BpOptions<float> o;
            o.schedule = BpSchedule::SerialHorizontalCheckwise;
            o.max_iterations = 5;
            o.min_sum_offset = 1;
            o.min_sum_normalization = .75F;
            GpuOptions g;
            g.message_bits = 8;
            g.fractional_bits = fraction;
            g.integer_bits = magnitude - 1 - fraction;
            g.sticky_posterior = sticky;
            g.cooperative_threads = width;
            g.chunk_shots = 3;
            expect_lane<int8_t>(h, magnitude == 2 ? ends : master, targets, o, g,
                                text("dense int8, width ", width, " F ", fraction, " bits ", magnitude, " sticky ", sticky), true);
          }
    const std::vector<float> priors(master.begin(), master.end());
    std::map<std::pair<bool, int>, size_t> int8_bytes;
    for (int bits : {8, 16})
      for (int fraction : bits == 8 ? (quick ? std::vector<int>{1} : std::vector<int>{0, 1, 3, 6}) : (quick ? std::vector<int>{6} : std::vector<int>{5, 6, 8}))
        for (int count : quick ? std::vector<int>{16} : std::vector<int>{2, 16, 17, 32}) {
          Members members;
          for (int m = 0; m < count; ++m) members.push_back(member(h, false, m));
          members.back() = members.front();  // ties of the score
          for (int limit : {1, count}) {
            const auto tag = text("dense cohort of ", count, " K ", limit, " bits ", bits, " F ", fraction);
            auto o = cohort<float>(members, 5, limit, bits, fraction);
            o.bp.min_sum_offset = bits == 8 ? 1.F : .125F;
            o.bp.min_sum_normalization = .75F;
            o.gpu.cooperative_threads = count == 17 ? 256 : 128;
            o.gpu.chunk_shots = 3;
            if (bits == 16 && count == (quick ? 16 : 2) && limit == 1) {
              auto two = o;
              two.members.assign(2, members.front());
              Twin<float> pair(h, priors, two);
              pair.match = Match::Equal;
              pair.unit = true;
              auto bp = o.bp;
              bp.schedule = BpSchedule::SerialHorizontalCheckwise;
              BpDecoderGpu<float> direct(h, priors, bp, o.gpu, members.front().order);
              pair.decode(direct, joined(targets), false, tag + " direct");
            }
            Twin<float> twin(h, priors, o, &logical);
            twin.match = Match::Equal;
            gpu::Pipeline<float> device(h, priors, o, &logical);
            size_t call = 0;
            for (size_t shots : {1, 4, 1, 1, 1, 1}) {
              Rows input;
              for (size_t shot = call; shot < call + shots; ++shot) input.push_back(targets[shot % 4]);
              twin.decode(device, joined(input), call++ % 2 == 1, tag);
            }
            expect(device.graph_launches() > 0, tag + ": graphs");
            // Neither store can enter the execution of independent members at this budget and chunk, and the wider codes
            // are all that parts their memory.
            auto& bytes = int8_bytes[{limit == 1, count}];
            if (bits == 8) bytes = device.device_workspace_bytes();
            else expect_equal(device.device_workspace_bytes(), bytes + 3 * size_t(count) * size_t(n + h.edge_count), tag + ": device memory");
          }
        }
  }
}
// Dense vertical rows of float64 enter the deferred refresh; float32 and a width of 32 are the controls. At a prior of -0
// a posterior of zero may have either sign, and a failed row of a cohort agrees to rounding.
template <class T> void run_dense_vertical(bool quick) {
  const T values[]{T(0), -T(0), T(.125), T(-.125), T(1), T(-1), T(.5), T(-.5), std::numeric_limits<T>::denorm_min(), -std::numeric_limits<T>::denorm_min(),
                   std::is_same_v<T, double> ? T(1e100) : T(1e10)};
  for (int components : quick ? std::vector<int>{1} : std::vector<int>{1, 2}) {
    std::vector<std::vector<int>> rows;
    for (int component = 0; component < components; ++component)
      for (int degree : {129, 160, 193, 192}) std::iota(rows.emplace_back(size_t(degree)).begin(), rows.back().end(), component * 193);
    const PCM h = pcm_from_rows(193 * components, rows);
    const auto checks = size_t(h.check_count), bits = size_t(h.bit_count);
    std::vector<T> priors;
    for (size_t b = 0; b < bits; ++b) priors.push_back(values[b % 11]);
    Rows targets(4, Row(checks));
    for (size_t r = 0; r < checks; ++r) {
      targets[1][r] = 1;
      targets[2][r] = r % 2;
      targets[3][r] = (r + 1) % 2;
    }
    for (int width : quick ? std::vector<int>{128} : std::vector<int>{32, 128, 256}) {
      BpOptions<T> bp;
      bp.schedule = BpSchedule::SerialVerticalBitwise;
      bp.max_iterations = 5;
      bp.min_sum_offset = T(.125);
      bp.min_sum_normalization = T(.75);
      GpuOptions g;
      g.cooperative_threads = width;
      g.chunk_shots = 3;
      BpDecoderGpu<T> direct(h, priors, bp, g);
      auto cpu = scalar_bp(h, BpChannelInput<T>::from_llrs(priors), bp);
      for (const Row& target : targets) expect_single(direct, cpu, target, Match::Equal, text("dense vertical, width ", width));
      for (int count : quick ? std::vector<int>{16} : std::vector<int>{16, 17, 32}) {
        Members members;
        for (int m = 0; m < count; ++m) members.push_back(member(h, true, m));
        members.back() = members.front();
        for (int limit : {1, count}) {
          auto o = cohort<T>(members, count == 32 ? 128 : 5, limit);
          bp.max_iterations = o.bp.max_iterations;
          o.bp = bp;
          o.gpu = g;
          Twin<T> twin(h, priors, o);
          gpu::Pipeline<T> device(h, priors, o);
          const auto tag = text("dense vertical cohort of ", count, " K ", limit, " width ", width);
          size_t call = 0;
          for (size_t shots : {1, 4, 1, 1}) {
            Rows input;
            for (size_t shot = call; shot < call + shots; ++shot) input.push_back(targets[shot % 4]);
            ++call;
            twin.decode(device, joined(input), false, tag);
            for (size_t shot = 0; shot < shots; ++shot)
              if (device.converged()[shot]) expect(same_bits(cut(device.posteriors(), shot, bits), twin.answer(input[shot]).posterior), tag + ": posterior bits");
          }
          expect(device.graph_launches() > 0, tag + ": graphs");
        }
      }
    }
  }
}

// A repair alone, behind a direct decoder and behind a cohort: captured graphs against eager calls over growth, replay,
// empty calls and tails of several chunks, with one solve a failed shot. With `stream` the chunks overlap, which takes
// both slots of the transport.
template <class T> void run_graphs(bool quick, bool stream) {
  const auto calls = stream  ? std::vector<size_t>{22, 22, 1, 0}
                     : quick ? std::vector<size_t>{1, 1, 7, 7, 0, 8, 1}
                             : std::vector<size_t>{7, 7, 2, 5, 5, 0, 8, 15, 22, 22, 14, 8, 1, 1};
  std::mt19937 rng(690099);
  const PCM h = random_matrix(rng, 5, 11), logical = random_matrix(rng, 3, 11);
  std::vector<T> llrs(11, T(.75));
  for (auto repair : {gpu::Repair::Osd, gpu::Repair::Lsd})
    for (int route : {0, 1, 2})
      for (bool graph : stream ? std::vector<bool>{false, true} : std::vector<bool>{true}) {
        const bool vertical = stream && repair == gpu::Repair::Lsd;
        auto o = cohort<T>({}, 1);
        if (route == 2) {
          o.members.assign(2, member(h, vertical));
          std::reverse(o.members[1].order.begin(), o.members[1].order.end());
          if (stream && std::is_same_v<T, float>) {
            o.gpu.message_bits = vertical ? 16 : 8;
            o.gpu.fractional_bits = vertical ? 6 : 2;
          }
        }
        o.bp.schedule = schedule_of(vertical);
        o.repair = repair;
        o.standalone = route == 0;
        o.gpu.chunk_shots = 7;
        o.repair_batch_shots = 0;  // the slots of a repair by chunk; repair_batch.cpp has the gathered queue
        o.gpu.use_cuda_graph = stream && graph;
        gpu::Pipeline<T> ordinary(h, llrs, o, &logical);
        o.gpu.use_cuda_graph = graph;
        o.gpu.stream_chunks = stream;
        gpu::Pipeline<T> captured(h, llrs, o, &logical);
        o.collect_posteriors = false;
        gpu::Pipeline<T> lean(h, llrs, o, &logical);
        const auto tag = text("graphs, stream ", stream, " graph ", graph, " route ", route, " repair ", int(repair));
        for (int turn = 0; turn < (quick ? 2 : 4); ++turn) {
          if (route == 0) {
            llrs = random_priors<T>(rng, 11, 13, 6, 4);
            for (auto* device : {&ordinary, &captured, &lean}) device->set_standalone_channel(llrs);
          }
          for (size_t shots : calls) {
            expect_same_call(ordinary, {&captured, &lean}, random_row(rng, shots * 5), shots, turn % 2 == 1, tag);
            const auto& converged = captured.converged();
            expect_equal(captured.repair_invocations(), route == 0 ? shots : size_t(std::count(converged.begin(), converged.end(), 0)), tag + ": solves");
            if (stream && shots > 7) expect_equal(captured.pinned_workspace_bytes(), 2 * ordinary.pinned_workspace_bytes(), tag + ": both slots");
          }
        }
        expect((captured.graph_launches() > 0) == graph, tag + ": graphs");
      }
}

// A call after warm() replays what it captured, also for several chunks and one that they do not divide.
template <class T> void run_warm() {
  std::mt19937 rng(4262026);
  for (int fixture = 0; fixture < 3; ++fixture) {
    const PCM h = random_matrix(rng, 3 + fixture * 2, 7 + fixture * 3), logical(0, h.bit_count, {0}, {});
    const std::vector<T> priors(size_t(h.bit_count), T(.4));
    for (auto repair : {gpu::Repair::None, gpu::Repair::Osd, gpu::Repair::Lsd})
      for (size_t shots : {1, 12, 9}) {
        auto o = cohort<T>({}, 4);
        o.repair = repair;
        o.gpu.chunk_shots = 4;
        gpu::Pipeline<T> cold(h, priors, o, &logical), warmed(h, priors, o, &logical);
        const auto tag = text("warm, fixture ", fixture, " repair ", int(repair), " shots ", shots);
        expect(warmed.graph_captures() == 0 && warmed.cached_graph_count() == 0, tag + ": the constructor captures");
        warmed.warm(shots);
        const size_t captured = warmed.graph_captures();
        if (shots == 1) expect(captured != 0 && warmed.cached_graph_count() != 0, tag + ": captures");
        Row input(shots * size_t(h.check_count));
        for (size_t i = 0; i < input.size(); ++i) input[i] = (i + 1) % 2;
        expect_same_call(cold, {&warmed}, input, shots, false, tag);
        expect_equal(warmed.graph_captures(), captured, tag + ": captures of the call");
        if (shots == 1) expect(cold.graph_captures() != 0, tag + ": captures of a cold call");
      }
  }
}

// Members of each balance of the layers, on both axes and at every fraction, on member refill.
template <class T> void run_layer_balance(bool quick) {
  using axis_layering::LayerBalance;
  std::mt19937 rng(41019);
  const PCM h = with_empty_check(random_matrix(rng, 12, 29));
  const auto priors = random_priors<T>(rng, 29, 29, 7, 8);
  for (bool vertical : {false, true}) {
    std::vector<int> ptr, ind;
    const auto axis = axis_layering::axis_incidence(h, !vertical, ptr, ind);
    for (auto balance : quick ? std::vector{LayerBalance::None, LayerBalance::Degree} : std::vector{LayerBalance::None, LayerBalance::Nodes, LayerBalance::Degree}) {
      const auto colours = axis_layering::build_colouring(axis, balance, SerialEnsembleColouringSpec{SerialEnsembleColouring::Dsatur});
      const auto members = SerialScheduleEnsemble<T>::generate_layered_members(h, 2, 69, vertical ? kVertical : kHorizontal, {}, nullptr, &colours.layers);
      for (int bits : stores<T>())
        for (int fraction = bits == 16 ? 5 : 0; fraction <= (bits == 16 ? 8 : bits == 8 ? 6 : 0); ++fraction) {
          if (quick && bits && fraction != (bits == 16 ? 6 : 2)) continue;
          auto o = cohort<T>(members, 5, balance == LayerBalance::Degree ? 2 : 1, bits, fraction);
          o.bp.schedule = schedule_of(vertical);
          o.score_arithmetic = balance == LayerBalance::Nodes ? kDouble : kInteger;
          o.gpu.chunk_shots = 17;
          o.gpu.stream_chunks = true;
          o.gpu.member_refill_slots = 3;
          Twin<T> twin(h, priors, o);
          gpu::Pipeline<T> device(h, priors, o);
          for (size_t shots : {1, 34, 1}) {
            Row input(shots * 13);
            for (size_t shot = 1; shot < shots; ++shot)
              for (size_t row = 0; row < 13; ++row) input[shot * 13 + row] = (shot + row) % 3 == 0;
            twin.decode(device, input, false, text("layers of balance ", int(balance), " vertical ", vertical, " bits ", bits, " F ", fraction));
          }
        }
    }
  }
}

// The repair of a cohort at the least width of a block against 128 threads: a whole solver or a compact one, streamed or not. The
// odd target has no correction, and the small updates leave the third to the repair.
template <class T> void run_repair_widths(int bits, bool compact) {
  const PCM h(3, 3, {0, 2, 4, 6}, {0, 1, 1, 2, 0, 2}), logical(1, 3, {0, 2}, {0, 2});
  const Row zero{0, 0, 0}, odd{1, 1, 1}, even{1, 1, 0};
  for (auto repair : {gpu::Repair::Lsd, gpu::Repair::Osd})
    for (bool stream : {false, true}) {
      auto o = cohort<T>({member(h, false), member(h, false, 1)}, 1, 1, bits, bits == 8 ? 2 : 6);
      o.bp.min_sum_normalization = T(.001);
      o.repair = repair;
      o.gpu.stream_chunks = stream;
      o.gpu.chunk_shots = 3;
      if (compact && repair == gpu::Repair::Lsd) o.gpu.lsd_local_columns = o.gpu.lsd_local_rows = 2, o.gpu.lsd_overflow_slots = 3;
      gpu::Pipeline<T> wide(h, {0, 1, 2}, o, &logical);
      o.gpu.cooperative_threads = 32;
      gpu::Pipeline<T> narrow(h, {0, 1, 2}, o, &logical);
      for (size_t shots : {1, 3, 7, 4, 0, 1})
        for (bool want_logical : {false, true})
          for (const Rows& targets : {Rows{zero}, Rows{odd}, Rows{zero, odd}, Rows{even}, Rows{odd}, Rows{zero}}) {
            const auto tag = text("repair at one warp, bits ", bits, " compact ", compact, " shots ", shots);
            expect_same_call(wide, {&narrow}, cycled(targets, shots), shots, want_logical, tag);
            const size_t failed = targets.size() == 2 ? shots / 2 : targets[0] == zero ? 0 : shots;
            expect_equal(narrow.repair_invocations(), failed, tag + ": repairs");
            const auto& met = narrow.satisfied();
            expect_equal(size_t(std::count(met.begin(), met.end(), 1)), targets[0] == even ? shots : shots - failed, tag + ": satisfied shots");
          }
      expect(narrow.graph_launches() > 0, "repair at one warp: graphs");
    }
}

// The work counters: a check that stands twice makes {1, 0} spend the budget of three rounds in every member, and a zero syndrome
// needs none. With and without them the decoder publishes the same, under one fingerprint. A call that is refused and one without
// shots leave no counts.
template <class T> void run_work_counters() {
  const PCM h(2, 3, {0, 2, 4}, {0, 1, 0, 1}), logical(1, 3, {0, 2}, {0, 2});
  const Row input{1, 0, 0, 0, 1, 0, 0, 0, 1, 0};
  for (bool vertical : {false, true}) for (int bits : stores<T>()) for (int count : {1, 2, 4, 16, 17, 32}) for (bool graph : {false, true}) for (size_t chunk : {1, 3}) {
    Members members;
    for (int m = 0; m < count; ++m) members.push_back(member(h, vertical));
    auto o = cohort<T>(members, 3, 1, bits, bits == 8 ? 2 : 6);
    if (bits == 8) for (int m = 0; m < count; ++m) o.member_min_sum_normalizations.push_back(m % 2 ? T(.75) : T(.625));
    o.bp.layered = vertical;
    o.collect_posteriors = graph;
    o.gpu.use_cuda_graph = graph;
    o.gpu.chunk_shots = chunk;
    o.gpu.stream_chunks = true;
    gpu::Pipeline<T> plain(h, {1, 2, 3}, o, &logical);
    o.gpu.collect_statistics = true;
    gpu::Pipeline<T> counted(h, {1, 2, 3}, o, &logical);
    const auto tag = text("work counters of ", count, " members, bits ", bits, " vertical ", vertical);
    expect(counted.inference_record().fingerprint() == plain.inference_record().fingerprint(), tag + ": fingerprint");
    const auto of = [&](gpu::WorkField field) { return size_t((*counted.work_counters())[field]); };
    for (bool want_logical : {false, true, false}) {
      expect_same_call(plain, {&counted}, input, 5, want_logical, tag);
      require(!plain.work_counters() && counted.work_counters(), tag + ": one of the two counts");
      expect(of(gpu::ExecutedMemberRounds) == size_t(9 * count) && of(gpu::PublishedMemberRounds) == size_t(9 * count) &&
                 of(gpu::AdmittedCandidates) == size_t(2 * count) && of(gpu::PublishedShotRounds) == 9, tag);
    }
    Row output(15), none;
    expect_refusal([&] { counted.batch_decode_flat(input, 4, output); }, "shape", tag);
    expect(*counted.work_counters() == gpu::WorkCounters{}, tag + ": a refused call");
    counted.batch_decode_flat(input, 5, output);
    counted.batch_decode_flat(none, 0, none);
    expect(*counted.work_counters() == gpu::WorkCounters{}, tag + ": a call without shots");
  }
}
// The counts follow a record of any length, whose padding is written too (`--initcheck` reads it), and leave the kernels that keep
// two members in more than 48 KiB of shared memory their size.
template <class T> void run_counted_records() {
  const auto compare = [](int bits_of_code, int members, int budget, int bits, bool graph, bool collect, const Row& input) {
    const PCM h(2, bits_of_code, {0, 2, 4}, {0, 1, 1, 2});
    Members both{member(h, false), member(h, false, 1)};
    both.resize(size_t(members));
    auto o = cohort<T>(both, budget, 1, bits, bits == 8 ? 2 : 6);
    o.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
    o.collect_posteriors = collect;
    o.gpu.use_cuda_graph = graph;
    o.gpu.chunk_shots = members ? 1 : 3;
    const std::vector<T> priors(size_t(bits_of_code), T(1));
    gpu::Pipeline<T> plain(h, priors, o);
    o.gpu.collect_statistics = true;
    gpu::Pipeline<T> counted(h, priors, o);
    expect_same_call(plain, {&counted}, input, input.size() / 2, false, text("counted records of ", bits_of_code, " bits, bits ", bits));
  };
  for (int n = 8; n < 16; ++n) for (bool collect : {false, true}) for (bool graph : {false, true}) compare(n, 0, 3, 0, graph, collect, {1, 0, 0, 0, 0, 1, 1, 1});
  int limit = 0;
  require(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0) == cudaSuccess, "the shared memory of a block");
  if (limit <= 50 * 1024) return;
  for (int bits : stores<T>()) compare(std::min(64 * 1024, limit - 2048) / (2 * (bits ? bits / 8 : int(sizeof(T)))) - 4, 2, 33, bits, true, true, {1, 0, 0, 0, 0, 1});
}

}  // namespace

int main(int argc, char** argv) {
  static constexpr Run runs[] = {
      {"fixtures", [](bool bounded) { bounded_fixtures = bounded; run_fixtures<float>(); run_fixtures<double>(); }},
      {"members", [](bool) { run_refusals(); run_member_groups(false); run_member_groups(true); }},
      {"m1", [](bool) { run_one_member<float>(); run_one_member<double>(); run_one_member_limits<float>(); run_one_member_limits<double>(); }},
      {"layering", [](bool bounded) { run_layer_balance<float>(bounded); run_layer_balance<double>(bounded); }},
      {"cutoff", [](bool) {
           run_failure_row<float>(23, false); run_failure_row<double>(23, false);
           run_failure_row<float>(65, true); run_failure_row<double>(65, true);
           run_candidate_limits<float>(); run_candidate_limits<double>();
           run_small_cohorts<float>(); run_small_cohorts<double>();
       }},
      {"warm", [](bool) { run_warm<float>(); run_warm<double>(); }},
      {"i8", [](bool) { run_int8(); run_int8_ends(); run_int8_master(); run_int8_members(); run_int8_formats(); }},
      {"quantised", [](bool) {
           run_quantised_repairs<int8_t>(); run_quantised_repairs<int16_t>(); run_int16();
           run_integer_flooding<int8_t>(); run_integer_flooding<int16_t>();
       }},
      {"handoff", [](bool) {
           run_largest_priors(0, 1);
           for (int budget : {1, 5, 128}) run_largest_priors(16, budget);
       }},
      {"graph", [](bool bounded) {
           run_one_member_growth<float>(); run_one_member_growth<double>();
           run_zero_shapes<float>(); run_zero_shapes<double>();
           if (!bounded) { run_logical_outputs<float>(); run_logical_outputs<double>(); }
           for (bool stream : {false, true}) { run_graphs<float>(bounded || stream, stream); run_graphs<double>(bounded || stream, stream); }
       }},
      {"vertical-dense", [](bool bounded) { run_dense_vertical<float>(bounded); run_dense_vertical<double>(bounded); }},
      {"integer-horizontal", [](bool bounded) {
           run_dense_horizontal(bounded);
           if (bounded) return;
           run_tracked_parity<int8_t>(); run_tracked_parity<int16_t>();
           run_launch_staging();
       }},
      {"l2", [](bool bounded) { run_l2_failure_tree<float>(bounded); run_l2_failure_tree<double>(bounded); }},
      {"scores", [](bool) {
           run_score_tails<float>(); run_score_tails<double>();
           run_candidate_scores<float>(); run_candidate_scores<double>();
       }},
      {"cohorts", [](bool bounded) {
           run_same_round<float>(5); run_same_round<double>(5);
           run_large_cohorts<float>(bounded); run_large_cohorts<double>(bounded);
           if (bounded) return;
           run_same_round<float>(128); run_same_round<double>(128);
           for (int budget : {1, 5, 128}) { run_repaired_cohorts<float>(budget); run_repaired_cohorts<double>(budget); }
           run_admission_boundaries<float>(); run_admission_boundaries<double>();
       }},
      {"one-warp-repair", [](bool bounded) {
           for (bool compact : {false, true}) {
             run_repair_widths<float>(0, compact);
             if (!bounded) { run_repair_widths<double>(0, compact); run_repair_widths<float>(8, compact); run_repair_widths<float>(16, compact); }
           }
       }},
      {"work-counters", [](bool bounded) {
           if (!bounded) { run_work_counters<float>(); run_work_counters<double>(); }
           run_counted_records<float>(); run_counted_records<double>();
       }},
      {"parallel-repair", [](bool) { run_parallel_repairs<float>(); run_parallel_repairs<double>(); }},
      {"signs", [](bool) {
           run_probability_ratios<float>(); run_probability_ratios<double>();
           run_signs<float>(); run_signs<double>();
       }},
  };
  if (const int code = make_run(runs, argc, argv)) return code;
  expect(approximate_bit_differences * 50 <= approximate_rows && approximate_convergence_differences * 50 <= approximate_rows,
         "49 of 50 rows of the approximate ProductSum are the CPU's");
  std::cout << "approximate ProductSum: " << approximate_rows << " rows, " << approximate_bit_differences << " of other bits, "
            << approximate_convergence_differences << " of another convergence\n";
  return finish();
}
