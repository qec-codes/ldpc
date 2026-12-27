// Independent host orchestration oracle: recompute every residual from the
// original CSR after each commit, and compare device-resident window sequences.
#include "ldpc/decoders/window/gpu/window_decoder.hpp"
#include "ldpc/decoders/osd/osd_decoder.hpp"
#include "ldpc/decoders/sector/sector_decoder.hpp"
#include "ldpc/decoders/sector/gpu/sector_decoder.hpp"
#include "ldpc/decoders/core/gpu/runtime.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>

#include "runs.hpp"
#include "../support/check.hpp"
#include "../support/csr_syndrome.hpp"

// Guard one real pinned allocation, then fail its attempted growth. Extra
// backing keeps an overrun inside this test's allocation; the canary
// detects writes beyond the size the owner was actually granted.
namespace pinned_retry {
bool guard_next = false, fail_next = false;
uint8_t* guarded = nullptr;
size_t payload = 0, allocation = 0;
constexpr uint8_t canary = 0xa5;
}
extern "C" cudaError_t __real_cudaMallocHost(void**, size_t);
extern "C" cudaError_t __wrap_cudaMallocHost(void** pointer, size_t bytes) {
  if (pinned_retry::fail_next) {
    pinned_retry::fail_next = false;
    return cudaErrorMemoryAllocation;
  }
  if (!pinned_retry::guard_next) return __real_cudaMallocHost(pointer, bytes);
  pinned_retry::guard_next = false;
  const size_t allocation = ldpc::gpu::checked_product(bytes, size_t{8});
  const auto result = __real_cudaMallocHost(pointer, allocation);
  if (result == cudaSuccess) {
    pinned_retry::guarded = static_cast<uint8_t*>(*pointer);
    pinned_retry::payload = bytes;
    pinned_retry::allocation = allocation;
    std::fill_n(pinned_retry::guarded + bytes, allocation - bytes, pinned_retry::canary);
  }
  return result;
}

using namespace ldpc;
using namespace ldpc::gpu;
using ldpc_test::require;
PCM fixture(int rounds) {
  std::vector<int> ptr{0}, ind;
  for (int r = 0; r < 2 * rounds; ++r) {
    const int t = r / 2, axis = r % 2;
    ind.push_back(6 * t + axis);
    ind.push_back(6 * t + 2 + axis);
    ind.push_back(6 * t + 4 + axis);
    if (t) ind.push_back(6 * (t - 1) + 2 + axis);
    ptr.push_back(int(ind.size()));
  }
  return PCM(2 * rounds, 6 * rounds, ptr, ind);
}
std::vector<uint8_t> residual(const PCM &h, const std::vector<uint8_t> &target,
                              const std::vector<uint8_t> &correction, size_t shots) {
  auto result = ldpc_test::syndromes_of(h, std::span(correction).first(shots * h.bit_count));
  for (size_t i = 0; i < result.size(); ++i) result[i] ^= target[i];
  return result;
}
template <class DecodeLocal>
std::vector<uint8_t> window_oracle(const WindowPlan &plan,
    const std::vector<uint8_t> &target, size_t shots, DecodeLocal decode) {
  const auto &h = plan.materialise_pcm();
  std::vector<uint8_t> correction(shots * h.bit_count), rem = target;
  for (size_t w = 0; w < plan.window_count(); ++w) {
    const auto &slice = plan.materialise(w);
    std::vector<uint8_t> local(shots * slice.rows.size()), out(shots * slice.columns.size());
    for (size_t s = 0; s < shots; ++s)
      for (size_t r = 0; r < slice.rows.size(); ++r)
        local[s * slice.rows.size() + r] = rem[s * h.check_count + slice.rows[r]];
    decode(w, slice, local, out);
    for (size_t s = 0; s < shots; ++s)
      for (int c : slice.commit_local_columns)
        correction[s * h.bit_count + slice.columns[c]] = out[s * slice.columns.size() + c];
    rem = residual(h, target, correction, shots);
  }
  return correction;
}
template <class T>
std::vector<uint8_t> oracle(const WindowPlan &plan,
    const std::vector<std::unique_ptr<Pipeline<T>>> &engines,
    const std::vector<uint8_t> &target, size_t shots, size_t* positive_repairs = nullptr) {
  return window_oracle(plan, target, shots, [&](size_t w, const auto& slice,
      const auto& local, auto& out) {
    engines[w]->batch_decode_flat(local, shots, out, false, false);
    if (positive_repairs) {
      // Only joined host calls publish these counters. Borrowed device calls
      // in the candidate window owner do not refresh them.
      const auto proof = residual(slice.pcm, local, out, shots);
      const auto& engine = *engines[w];
      const bool repair = engine.options().repair != Repair::None;
      size_t failures = 0;
      for (size_t s = 0; s < shots; ++s) {
        const bool proven = std::all_of(proof.begin() + s * slice.rows.size(),
            proof.begin() + (s + 1) * slice.rows.size(), [](uint8_t v) { return v == 0; });
        require(bool(engine.satisfied()[s]) == proven, "local window oracle proof mismatch");
        if (!engine.converged()[s]) {
          ++failures;
          require(engine.iterations()[s] > 0, "integer window repair used a zero BP budget");
          if (repair && proven) ++*positive_repairs;
        }
      }
      require(engine.repair_invocations() == (repair ? failures : 0),
              "integer window reference repair count differs from BP failures");
    }
  });
}
template <class T> void run(bool quick, int message_bits = 0, bool stream = false,
                           std::optional<BpSchedule> flooding = {}) {
  constexpr int rounds = 7;
  const auto h = fixture(rounds);
  PCM logical(2, h.bit_count, {0, 3, 6}, {0, 3, 6, 1, 13, 37});
  std::vector<int> times(h.check_count);
  for (int r = 0; r < h.check_count; ++r) times[r] = r / 2;
  std::mt19937 rng(823472);
  size_t cases = 0, positive_repairs = 0;
  for (int family = 0; family < 9; ++family) {
    if (flooding && family != 0 && family != 3 && family != 4) continue;
    if (!flooding && stream && (message_bits == 8 ? family != 6 : message_bits == 16 ? family != 7
                  : family != 3 && family != 5)) continue;
    // Integer messages belong to BP/ensembles; standalone repair is floating.
    if (message_bits && (family == 1 || family == 2)) continue;
    for (bool graph : {false, true})
      for (int window : {3, rounds}) {
        WindowPlan plan(h, times, rounds, window, 2);
        std::vector<std::unique_ptr<Pipeline<T>>> engines, reference;
        std::vector<Pipeline<T> *> borrowed;
        for (const auto &slice : ldpc::window_detail::slices(plan)) {
          PipelineOptions<T> opts;
          opts.member_cutoff = GpuMemberCutoff::CompleteRound;
          opts.gpu.chunk_shots = 5;
          opts.gpu.use_cuda_graph = graph;
          opts.gpu.message_bits = message_bits;
          opts.gpu.fractional_bits = message_bits == 8 ? 1 : 6;
          opts.bp.max_iterations = family == 3 || family == 4 ? 0 : stream ? 2 : 7;
          opts.bp.schedule = family % 2 ? BpSchedule::SerialVerticalBitwise
                                        : BpSchedule::SerialHorizontalCheckwise;
          opts.repair = family == 1 || family == 3 || family == 6 ? Repair::Osd
                      : family == 2 || family == 4 || family == 7 ? Repair::Lsd : Repair::None;
          opts.standalone = family == 1 || family == 2;
          if (flooding) {
            opts.gpu.fractional_bits = message_bits == 8 ? 2 : 6;
            opts.gpu.sticky_posterior = false;
            opts.bp.schedule = *flooding;
            opts.bp.max_iterations = 1;
            opts.bp.min_sum_offset = T(2);
          }
          if (family >= 5) {
            // Family 8 carries four members: a cohort the member-block routes
            // admit at one shot under either one-shot floor, two or four, so
            // its repetition loop witnesses the reservation independently of
            // that floor. A route only a one-shot call takes must leave the
            // workspace a larger call established alone.
            opts.members.resize(family == 8 ? 4 : 2);
            for (int k = 0; k < int(opts.members.size()); ++k) {
              const bool vertical = stream ? message_bits == 16 : k % 2 && !message_bits;
              opts.members[k].axis = vertical ? SerialEnsembleAxis::VerticalBits : SerialEnsembleAxis::HorizontalChecks;
              const int count = vertical ? slice.pcm.bit_count : slice.pcm.check_count;
              opts.members[k].order.resize(count);
              std::iota(opts.members[k].order.begin(), opts.members[k].order.end(), 0);
            }
          }
          std::vector<T> llrs;
          for (int c : slice.columns) llrs.push_back(T(1 + (c % 7) * 0.125));
          const PCM *local_logical = nullptr;
          reference.push_back(std::make_unique<Pipeline<T>>(slice.pcm, llrs, opts, local_logical));
          opts.gpu.stream_chunks = stream;
          engines.push_back(std::make_unique<Pipeline<T>>(slice.pcm, llrs, opts, local_logical));
          borrowed.push_back(engines.back().get());
        }
        std::optional<SlidingWindowDecoder<T>> owner(std::in_place, plan, borrowed, &logical);
        auto& decoder = *owner;
        if (graph && plan.full_window()) {
          std::vector<uint8_t> target(h.check_count), prediction(logical.check_count);
          for (auto &v : target) v = rng() % 4 == 0;
          decoder.batch_decode_flat(target, 1, prediction, true, false);
          const auto expected = prediction;
          std::vector<uint8_t> larger(3 * h.check_count), physical(3 * h.bit_count);
          for (int shot = 0; shot < 3; ++shot)
            std::copy(target.begin(), target.end(), larger.begin() + shot * h.check_count);
          decoder.batch_decode_flat(larger, 3, physical, false, false);
          const size_t captured = decoder.graph_captures();
          decoder.batch_decode_flat(target, 1, prediction, true, false);
          require(prediction == expected, "full logical graph changed after physical growth");
          require(decoder.graph_captures() > captured, "physical growth retained a stale outer graph");
        }
        if (graph) {
          std::vector<uint8_t> target(h.check_count), prediction(logical.check_count);
          for (auto &v : target) v = rng() % 4 == 0;
          decoder.batch_decode_flat(target, 1, prediction, true, false);
          const auto expected = prediction;
          const size_t captured = decoder.graph_captures();
          const auto &local = plan.materialise(0).pcm;
          std::vector<uint8_t> separate(5 * local.check_count, 1), physical(5 * local.bit_count);
          engines.front()->batch_decode_flat(separate, 5, physical, false, false);
          decoder.batch_decode_flat(target, 1, prediction, true, false);
          require(prediction == expected, "borrowed inner reuse changed the window correction");
          require(decoder.graph_captures() > captured, "borrowed inner reuse retained a stale graph");
        }
        size_t retained = 0, cell_repairs = 0;
        for (int rep = 0; rep < (quick ? 3 : 5); ++rep) {
          // Three full chunks and an odd tail exercise both transport slots
          // repeatedly; the final singleton restores the ordinary transport.
          const size_t shots = rep == 2 ? 1 : stream ? 16 : 13;
          std::vector<uint8_t> target(shots * h.check_count), out(shots * h.bit_count);
          for (auto &v : target) v = rng() % 4 == 0;
          auto expected = oracle(plan, reference, target, shots, flooding ? &cell_repairs : nullptr);
          decoder.batch_decode_flat(target, shots, out, false, false);
          require(out == expected, "device window correction differs from host orchestration");
          const auto rem = residual(h, target, out, shots);
          for (size_t s = 0; s < shots; ++s) {
            const bool proven = std::all_of(rem.begin() + s * h.check_count,
                rem.begin() + (s + 1) * h.check_count, [](uint8_t v) { return v == 0; });
            require(bool(decoder.satisfied()[s]) == proven, "window final proof mismatch");
          }
          std::vector<uint8_t> prediction(shots * logical.check_count);
          decoder.batch_decode_flat(target, shots, prediction, true, false);
          require(prediction == ldpc_test::syndromes_of(logical, out), "window logical mismatch");
          if (rep == 0) retained = decoder.device_workspace_bytes();
          else require(retained == decoder.device_workspace_bytes(), "window scratch grew with total shots");
          ++cases;
        }
        if (graph && !plan.full_window()) {
          require(decoder.graph_captures() >= 2, "window graph was not captured");
          require(decoder.graph_launches() >= 2, "window graph was not replayed");
        }
        if (flooding) {
          require(family == 0 ? cell_repairs == 0 : cell_repairs > 0,
                  "integer window repair witness is vacuous for this family/shape/graph cell");
          positive_repairs += cell_repairs;
        }
        std::vector<uint8_t> empty;
        decoder.batch_decode_flat(empty, 0, empty);
        require(decoder.satisfied().empty(), "empty call retained stale satisfaction");
        // A destroyed window takes its inners' shared scratch with it: no arena region outlives
        // it, and each inner then decodes alone exactly as its never-shared twin.
        owner.reset();
        require(arena_detail::regions().empty(), "a destroyed window left its inners' arena blocks live");
        for (size_t w = 0; w < engines.size(); ++w) {
          const auto& local = plan.materialise(w).pcm;
          std::vector<uint8_t> target(3 * local.check_count), alone(3 * local.bit_count), twin(alone.size());
          for (auto& v : target) v = rng() % 4 == 0;
          engines[w]->batch_decode_flat(target, 3, alone, false, false);
          reference[w]->batch_decode_flat(target, 3, twin, false, false);
          require(alone == twin, "an inner released by its window differs from its unshared twin");
        }
      }
  }
  std::cout << "CUDA window parity precision=" << sizeof(T) * 8
            << " message_bits=" << message_bits << " stream=" << stream
            << " cases=" << cases;
  if (flooding) std::cout << " flooding=" << int(*flooding)
                         << " positive_repairs=" << positive_repairs;
  std::cout << '\n';
}
template <class T> void live_windows(int message_bits, bool graph,
                                    std::optional<BpSchedule> flooding = {},
                                    Repair flooding_repair = Repair::None) {
  // Temporal order differs from CSR order. Three overlapping
  // windows reuse six resident rows while original column IDs remain stable.
  const auto source = fixture(7);
  std::vector<int> ptr{0}, ind, times;
  for (int r = 0; r < source.check_count; ++r) {
    const int original = (5 * r + 3) % source.check_count;
    ind.insert(ind.end(), source.csr_ind.begin() + source.csr_ptr[original],
               source.csr_ind.begin() + source.csr_ptr[original + 1]);
    ptr.push_back(int(ind.size()));
    times.push_back(original / 2);
  }
  PCM h(source.check_count, source.bit_count, ptr, ind);
  // Native PCM requires canonical rows: 0 XOR 0 XOR 3 XOR 6 is {3, 6}.
  // The second observable combines commitments from all three windows.
  PCM logical(2, h.bit_count, {0, 2, 5}, {3, 6, 1, 13, 37});
  WindowPlan plan(h, times, 7, 3, 2);
  require(plan.window_count() == 3, "live fixture must have three windows");
  const bool disabled = message_bits == 0;
  std::vector<std::unique_ptr<Pipeline<T>>> owned, reference;
  std::vector<Pipeline<T> *> inner, reference_inner;
  for (const auto& slice : ldpc::window_detail::slices(plan)) {
    PipelineOptions<T> opts;
    opts.member_cutoff = GpuMemberCutoff::CompleteRound;
    opts.gpu.chunk_shots = 3;
    opts.gpu.use_cuda_graph = graph;
    opts.gpu.message_bits = message_bits;
    opts.gpu.fractional_bits = message_bits == 8 ? 2 : 6;
    opts.bp.max_iterations = disabled ? 0 : 2;
    // Nonzero targets exercise the real quantised failure-to-repair handoff;
    // the all-zero replay still exercises the BP/ensemble fast path.
    opts.bp.min_sum_offset = T(2);
    const bool vertical = message_bits == 16;
    opts.bp.schedule = vertical ? BpSchedule::SerialVerticalBitwise
                                : BpSchedule::SerialHorizontalCheckwise;
    opts.repair = disabled ? Repair::None : vertical ? Repair::Lsd : Repair::Osd;
    // One solve a failed shot.
    opts.failure_aggregate = SerialEnsembleFailureAggregate::FirstTwo;
    if (flooding) {
      opts.gpu.sticky_posterior = false;
      opts.bp.schedule = *flooding;
      opts.bp.max_iterations = 1;
      opts.repair = flooding_repair;
    }
    if (!disabled && !flooding) {
      opts.members.resize(3);
      for (size_t k = 0; k < opts.members.size(); ++k) {
        auto& member = opts.members[k];
        member.axis = vertical ? SerialEnsembleAxis::VerticalBits : SerialEnsembleAxis::HorizontalChecks;
        member.order.resize(vertical ? slice.pcm.bit_count : slice.pcm.check_count);
        std::iota(member.order.begin(), member.order.end(), 0);
        std::rotate(member.order.begin(), member.order.begin() + k, member.order.end());
      }
    }
    std::vector<T> llrs(slice.columns.size(), T(1));
    reference.push_back(std::make_unique<Pipeline<T>>(slice.pcm, llrs, opts));
    reference_inner.push_back(reference.back().get());
    owned.push_back(std::make_unique<Pipeline<T>>(slice.pcm, llrs, opts));
    inner.push_back(owned.back().get());
  }
  SlidingWindowDecoder<T> batch(plan, reference_inner, &logical), live(plan, inner, &logical);
  auto refuses = [](auto call) {
    bool rejected = false;
    try { call(); } catch (const std::exception&) { rejected = true; }
    require(rejected, "invalid live operation was accepted");
  };
  refuses([&] { live.start_stream(0); });
  refuses([&] { live.start_stream(4); });
  pinned_retry::guard_next = true;
  live.start_stream(1);
  live.stream_close(); // An abandoned session may be restarted without output.
  require(!pinned_retry::guard_next && pinned_retry::guarded && pinned_retry::payload > 0,
          "live input staging did not reach the guarded pinned allocation");
  pinned_retry::fail_next = true;
  refuses([&] { live.start_stream(3); });
  require(!pinned_retry::fail_next, "live growth did not reach pinned allocation failure");
  size_t retained = 0, repairs = 0, positive_repairs = 0;
  for (int repeat = 0; repeat < 4; ++repeat) {
    const size_t shots = repeat == 0 || repeat == 3 ? 1 : 3;
    std::vector<uint8_t> target(shots * h.check_count), expected(shots * h.bit_count),
        prediction(shots * logical.check_count), correction(expected.size()), delta(prediction.size()),
        sticky(shots, 1), committed(h.bit_count);
    for (size_t s = 0; s < shots; ++s)
      for (int r = 0; r < h.check_count; ++r)
        target[s * h.check_count + r] = repeat == 1 ? 0 : disabled ? times[r] == 0
                                                     : (r + 3 * s + repeat) % 4 == 0;
    batch.batch_decode_flat(target, shots, expected, false, false);
    require(expected == oracle(plan, reference, target, shots, flooding ? &positive_repairs : nullptr),
            "live batch reference differs from residual oracle");
    for (const auto& engine : reference) repairs += engine->repair_invocations();
    const auto expected_status = batch.satisfied();
    batch.batch_decode_flat(target, shots, prediction, true, false);
    const size_t captures = live.graph_captures(), launches = live.graph_launches();
    live.start_stream(shots);
    require(live.stream_shots() == shots && live.stream_logical_count() == 2 &&
            live.stream_row_capacity() == 6, "live shape or bounded row capacity differs");
    refuses([&] { live.start_stream(shots); });
    refuses([&] { live.batch_decode_flat(target, shots, correction, false, false); });
    for (size_t w = 0; w < plan.window_count(); ++w) {
      const auto& slice = plan.materialise(w);
      while (live.stream_next_round() >= 0 && live.stream_next_round() < slice.end) {
        require(!live.stream_decode_ready(), "live window decoded before all its rounds arrived");
        const int round = live.stream_next_round();
        const auto rows = live.stream_next_rows();
        std::vector<int> expected_rows;
        for (int r = 0; r < h.check_count; ++r) if (times[r] == round) expected_rows.push_back(r);
        require(rows == expected_rows, "live input rows lost original CSR identity");
        std::vector<uint8_t> values(shots * rows.size());
        for (size_t s = 0; s < shots; ++s)
          for (size_t r = 0; r < rows.size(); ++r) values[s * rows.size() + r] = target[s * h.check_count + rows[r]];
        refuses([&] { live.stream_push_round(round + 1, values); });
        refuses([&] { live.stream_push_round(round, std::span<const uint8_t>(values).first(values.size() - 1)); });
        auto invalid = values;
        invalid.back() = 2;
        refuses([&] { live.stream_push_round(round, invalid); });
        require(live.stream_next_round() == round && live.stream_next_rows() == rows,
                "invalid live input advanced the stream");
        live.stream_push_round(round, values);
      }
      if (live.stream_next_round() >= 0) {
        std::vector<uint8_t> next(shots * live.stream_next_rows().size());
        refuses([&] { live.stream_push_round(live.stream_next_round(), next); });
      }
      refuses([&] { live.stream_finish(delta, sticky); });
      require(live.stream_decode_ready(), "complete live window was not ready");
      const auto publication = live.stream_pending();
      refuses([&] { (void)live.stream_decode_ready(); });
      refuses([&] { live.stream_push_round(live.stream_next_round(), {}); });
      const auto& retry = live.stream_pending();
      require(retry.corrections == publication.corrections && retry.logical_delta == publication.logical_delta &&
              retry.satisfied == publication.satisfied, "pending retry changed a live commitment");
      require(publication.window == w && publication.final == (w + 1 == plan.window_count()) &&
              publication.columns.size() == slice.commit_local_columns.size(), "live commitment identity differs");
      for (size_t c = 0; c < publication.columns.size(); ++c) {
        const int column = publication.columns[c];
        require(column == slice.columns[slice.commit_local_columns[c]] && !committed[column]++,
                "live column mapping or unique commitment differs");
        for (size_t s = 0; s < shots; ++s)
          correction[s * h.bit_count + column] = publication.corrections[s * publication.columns.size() + c];
      }
      for (size_t b = 0; b < delta.size(); ++b) delta[b] ^= publication.logical_delta[b];
      const auto rem = residual(h, target, correction, shots);
      for (size_t s = 0; s < shots; ++s)
        for (int r : slice.retire_local_rows) sticky[s] &= rem[s * h.check_count + slice.rows[r]] == 0;
      require(delta == ldpc_test::syndromes_of(logical, correction), "live logical deltas differ from committed columns");
      require(publication.satisfied == sticky, "live retired-row proof is not sticky");
      live.stream_acknowledge();
      refuses([&] { (void)live.stream_pending(); });
    }
    require(live.stream_next_round() == -1 && live.stream_next_rows().empty() &&
            !live.stream_decode_ready(), "completed live session retained work");
    std::vector<uint8_t> finished(delta.size()), status(shots);
    refuses([&] { live.stream_finish({}, status); });
    for (int retry = 0; retry < 2; ++retry) {
      live.stream_finish(finished, status);
      require(correction == expected && delta == prediction && finished == prediction &&
              status == expected_status && status == sticky, "live publication differs from batch output or proof");
    }
    require(std::all_of(committed.begin(), committed.end(), [](uint8_t v) { return v == 1; }),
            "live session omitted a physical column");
    if (disabled) require(status == std::vector<uint8_t>(shots, repeat == 1), "live failure/reset witness missed its boundary");
    require(live.graph_launches() - launches + live.graph_captures() - captures == (graph ? 3 : 0),
            "a live commitment is neither one capture nor one launch");
    if (repeat == 2) require(live.graph_captures() == captures, "warm live graphs were recaptured");
    if (repeat == 1) retained = live.stream_workspace_bytes();
    if (repeat >= 2) require(live.stream_workspace_bytes() == retained, "live workspace grew without cohort growth");
    live.stream_close();
    live.stream_close();
    refuses([&] { (void)live.stream_next_round(); });
    if (repeat == 0) {
      // Seven nonempty rounds have used both slots after the failed growth;
      // all ordinary physical, logical and original-H proofs above still run.
      require(std::all_of(pinned_retry::guarded + pinned_retry::payload,
                          pinned_retry::guarded + pinned_retry::allocation,
                          [](uint8_t value) { return value == pinned_retry::canary; }),
              "failed live growth changed the stride and overran retained pinned staging");
      pinned_retry::guarded = nullptr;
    }
  }
  require(disabled || (flooding && flooding_repair == Repair::None) || repairs > 0,
          "live quantized fixture did not exercise repair");
  if (flooding) require(flooding_repair == Repair::None ? positive_repairs == 0 : positive_repairs > 0,
                        "integer live window repair witness is vacuous for this cell");
  std::cout << "CUDA live window parity precision=" << sizeof(T) * 8
            << " message_bits=" << message_bits << " graph=" << graph;
  if (flooding) std::cout << " flooding=" << int(*flooding) << " repair=" << int(flooding_repair)
                         << " positive_repairs=" << positive_repairs;
  std::cout << '\n';
}
void correction_reuse() {
  // Every output of this identity matrix is fixed by its target. Poison the
  // retained correction with ones, then require zero/alternating outputs while
  // chunk shapes and graph entries change; no allocator initialisation helps.
  PCM h(7, 7, {0, 1, 2, 3, 4, 5, 6, 7}, {0, 1, 2, 3, 4, 5, 6});
  PCM logical(1, 7, {0, 3}, {0, 3, 6});
  WindowPlan plan(h, {0, 1, 2, 3, 4, 5, 6}, 7, 2, 1);
  for (bool graph : {false, true}) {
    PipelineOptions<float> opts;
    opts.member_cutoff = GpuMemberCutoff::CompleteRound;
    opts.standalone = true;
    opts.repair = Repair::Osd;
    opts.gpu.use_cuda_graph = graph;
    opts.gpu.chunk_shots = 3;
    std::vector<std::unique_ptr<Pipeline<float>>> engines;
    std::vector<Pipeline<float> *> borrowed;
    for (const auto &slice : ldpc::window_detail::slices(plan)) {
      engines.push_back(std::make_unique<Pipeline<float>>(slice.pcm,
          std::vector<float>(slice.columns.size(), 1), opts));
      borrowed.push_back(engines.back().get());
    }
    SlidingWindowDecoder<float> decoder(plan, borrowed, &logical);
    const size_t counts[] = {7, 2, 7, 1};
    for (int repeat = 0; repeat < 4; ++repeat) {
      const size_t shots = counts[repeat];
      std::vector<uint8_t> target(shots * 7), output(shots * 7, 0xff), prediction(shots);
      for (size_t b = 0; b < target.size(); ++b)
        target[b] = repeat == 0 ? 1 : repeat == 2 ? b % 2 : 0;
      decoder.batch_decode_flat(target, shots, output);
      require(output == target, "stale correction survived complete unique commits");
      decoder.batch_decode_flat(target, shots, prediction, true);
      for (size_t shot = 0; shot < shots; ++shot)
        require(prediction[shot] == (target[shot * 7] ^ target[shot * 7 + 3] ^ target[shot * 7 + 6]),
                "stale correction survived final commit projection");
    }
  }
}
template <class T> void device_status() {
  // The last target is inconsistent. An omitted inner status must preserve
  // both best-effort corrections and diagnostics; a supplied one still writes.
  PCM h(2, 1, {0, 1, 2}, {0, 0});
  const std::vector<uint8_t> target{0, 0, 1, 1, 1, 0};
  // Unit priors leave every posterior finite, so the diagnostics stay clear on
  // every call.
  constexpr size_t shots = 3;
  for (auto repair : {Repair::None, Repair::Osd, Repair::Lsd})
    for (bool ensemble : {false, true}) {
          const PCM& graph = h;
          PipelineOptions<T> options;
          options.member_cutoff = GpuMemberCutoff::CompleteRound;
          options.bp.max_iterations = 1;
          options.bp.schedule = BpSchedule::SerialHorizontalCheckwise;
          options.repair = repair;
          options.gpu.chunk_shots = shots;
          if (ensemble) options.members.assign(2, SerialEnsembleMember{SerialEnsembleAxis::HorizontalChecks,
              std::vector<int>{0, 1}});
          Pipeline<T> decoder(graph, std::vector<T>{T(1)}, options);
          std::vector<uint8_t> expected(shots), expected_status;
          decoder.batch_decode_flat(target, shots, expected, false, false);
          expected_status = decoder.satisfied();
          Stream stream;
          Buffer<uint8_t> input, output, status;
          const auto& rows = target;
          input.upload(rows.data(), rows.size(), stream);
          output.reserve(shots * size_t(graph.bit_count));
          status.reserve(shots);
          decoder.decode_device(nullptr, nullptr, nullptr, 0, static_cast<cudaStream_t>(stream));
          int first_error = 0;
          for (int repeat = 0; repeat < 3; ++repeat) {
            const bool supplied = repeat != 1;
            check(cudaMemsetAsync(status.data(), 0xff, shots, stream), "poison device status");
            decoder.decode_device(input.data(), output.data(), supplied ? status.data() : nullptr,
                                  shots, static_cast<cudaStream_t>(stream));
            std::vector<uint8_t> actual(shots), flags(shots);
            output.download(actual.data(), shots, stream);
            status.download(flags.data(), shots, stream);
            int error = 0;
            if (const int *diagnostic = decoder.device_error())
              check(cudaMemcpyAsync(&error, diagnostic, sizeof(int),
                  cudaMemcpyDeviceToHost, stream), "read device diagnostics");
            stream.synchronize();
            if (!repeat) first_error = error;
            require(error == first_error, "omitting status changed numerical diagnostics");
            require(!error, "device status raised a numerical diagnostic");
            require(actual == expected, "omitting status changed the correction");
            if (supplied) require(flags == expected_status, "supplied status was not published");
            if (!supplied) require(flags == std::vector<uint8_t>(shots, 0xff),
                                   "omitted status wrote an unrequested buffer");
          }
        }
}
// Inconsistent original rows distinguish an exact false repair proof from a
// BP convergence decline. Compare output independently with original H and
// sparse logical projection, including pool growth.
template<class T> void exact_repair_proofs() {
  PCM h(2, 1, {0, 1, 2}, {0, 0});
  WindowPlan plan(h, {0, 1}, 2, 2, 1);
  const std::vector<uint8_t> targets{0, 0, 1, 1, 1, 0, 0, 1};
  const std::vector<uint8_t> expected_status{1, 1, 0, 0};
  for (bool graph : {false, true})
    for (auto repair : {Repair::Lsd, Repair::Osd})
        for (int observables : {0, 1}) {
          PipelineOptions<T> options;
          options.member_cutoff = GpuMemberCutoff::CompleteRound;
          options.bp.max_iterations = 0;
          options.repair = repair;
          options.gpu.use_cuda_graph = graph;
          options.gpu.chunk_shots = 5;
          Pipeline<T> inner(h, {T(-1)}, options), reference(h, {T(-1)}, options);
          PCM logical(observables, 1, observables ? std::vector<int>{0, 1}
                                                  : std::vector<int>{0},
                      observables ? std::vector<int>{0} : std::vector<int>{});
          SlidingWindowDecoder<T> decoder(plan, {&inner}, &logical);
          std::vector<uint8_t> physical(4), actual_physical(4);
          std::vector<uint8_t> expected(4 * observables), actual(expected.size());
          reference.batch_decode_flat(targets, 4, physical, false, false);
          require(reference.satisfied() == expected_status, "inconsistent repair fixture missed failure");
          const auto rem = residual(h, targets, physical, 4);
          for (size_t shot = 0; shot < 4; ++shot) {
            const auto begin = rem.begin() + shot * h.check_count;
            const bool proven = std::all_of(begin, begin + h.check_count, [](uint8_t v) { return v == 0; });
            require(proven == bool(expected_status[shot]), "repair flag differs from original-H proof");
            if (observables) expected[shot] = physical[shot];
          }
          for (int repeat = 0; repeat < 3; ++repeat) {
            decoder.batch_decode_flat(targets, 4, actual_physical, false, false);
            require(actual_physical == physical && decoder.satisfied() == expected_status,
                    "exact repair physical publication changed correction or proof");
            decoder.batch_decode_flat(targets, 4, actual, true, false);
            require(actual == expected && decoder.satisfied() == expected_status,
                    "exact repair logical publication changed physical projection or proof");
            if (repeat == 0) {
              std::vector<uint8_t> larger(10, 1), output(5);
              decoder.batch_decode_flat(larger, 5, output, false, false);
              require(output == std::vector<uint8_t>(5, 1), "intervening physical growth changed repair");
            }
          }
          for (bool logical_output : {false, true}) {
            auto& output = logical_output ? actual : actual_physical;
            bool raised = false;
            try { decoder.batch_decode_flat(targets, 4, output, logical_output); }
            catch (const std::runtime_error& error) {
              raised = std::string(error.what()) == "sliding window failed to satisfy one or more batch syndromes";
            }
            require(raised && output == (logical_output ? expected : physical) &&
                        decoder.satisfied() == expected_status,
                    "exact false repair proof did not preserve publication before unsatisfied raise");
          }
        }
  // Unit priors leave every inner posterior finite, so this fixture does not
  // reach the exact mode's numerical-error packet.
}

void edge_cases() {
  PCM h(2, 2, {0, 1, 2}, {0, 1});
  WindowPlan plan(h, {0, 1}, 2, 1, 1);
  PipelineOptions<float> opts;
  opts.member_cutoff = GpuMemberCutoff::CompleteRound;
  opts.bp.max_iterations = 0;
  std::vector<std::unique_ptr<Pipeline<float>>> owned;
  std::vector<Pipeline<float> *> inner;
  for (const auto &slice : ldpc::window_detail::slices(plan)) {
    owned.push_back(std::make_unique<Pipeline<float>>(slice.pcm, std::vector<float>{1}, opts));
    inner.push_back(owned.back().get());
  }
  SlidingWindowDecoder<float> decoder(plan, inner);
  std::vector<uint8_t> target{1, 1}, out(2);
  decoder.batch_decode_flat(target, 1, out, false, false);
  require(out == std::vector<uint8_t>({0, 0}) && decoder.satisfied() == std::vector<uint8_t>({0}),
          "unsatisfied window published an incorrect proof");
  auto refuses = [&](auto fn) {
    bool rejected = false;
    try { fn(); } catch (const std::exception &) { rejected = true; }
    require(rejected, "invalid window call was accepted");
  };
  refuses([&] { decoder.batch_decode_flat(target, 1, out); });
  require(decoder.satisfied() == std::vector<uint8_t>({0}), "failure hid satisfaction metadata");
  refuses([&] { decoder.batch_decode_flat(target, 1, target, false, false); });
  require(target == std::vector<uint8_t>({1, 1}), "alias rejection modified input");
  refuses([&] { decoder.batch_decode_flat(target, 2, out, false, false); });
  target[0] = 2;
  refuses([&] { decoder.batch_decode_flat(target, 1, out, false, false); });
  refuses([&] { SlidingWindowDecoder<float> invalid(plan, {}); });
  for (bool checked : {false, true}) {
    WindowPlan full(h, {0, 1}, 2, 2, 1);
    auto unchecked = opts;
    unchecked.bp.max_iterations = 1;
    unchecked.bp.check_syndrome = checked;
    Pipeline<float> direct(h, {1, 1}, unchecked);
    PCM observable(1, 2, {0, 1}, {0});
    SlidingWindowDecoder<float> full_decoder(full, {&direct}, &observable);
    target = {1, 1};
    full_decoder.batch_decode_flat(target, 1, out);
    require(direct.satisfied() == std::vector<uint8_t>({uint8_t(checked)}),
            "checked/unchecked BP fixture reported the wrong convergence");
    require(full_decoder.satisfied() == std::vector<uint8_t>({1}), "full window copied unchecked BP convergence as proof");
    std::vector<uint8_t> prediction(1);
    full_decoder.batch_decode_flat(target, 1, prediction, true);
    require(prediction == std::vector<uint8_t>({1}) && full_decoder.satisfied() == std::vector<uint8_t>({1}),
            "full-window outer logical proof with unchecked BP");
    // The proof reads the bits of packed rows: syndromes two bytes apart with every unused bit set, and corrections.
    const std::vector<uint8_t> rows{1, 0, 0, 0, 1, 1}, packed{0xFD, 0xFF, 0xFC, 0xFF, 0xFF};
    std::vector<uint8_t> bits(6), bytes(3);
    full_decoder.batch_decode_flat(rows, 3, bits, false, false);
    require(full_decoder.satisfied() == std::vector<uint8_t>({1, 1, 1}), "full window left a solved row unproved");
    full_decoder.batch_decode_packed(packed, 2, 3, bytes, false, false);
    require(full_decoder.satisfied() == std::vector<uint8_t>({1, 1, 1}), "full-window proof misread packed rows");
    for (size_t shot = 0; shot < 3; ++shot)
      require(bytes[shot] == (bits[2 * shot] | bits[2 * shot + 1] << 1), "full window changed a packed correction");
    require(bytes[0] != 0, "the packed proof read no correction");
  }
  {
    WindowPlan full(h, {0, 1}, 2, 2, 1);
    Pipeline<float> disabled(h, {1, 1}, opts);
    PCM observable(1, 2, {0, 1}, {0});
    SlidingWindowDecoder<float> full_decoder(full, {&disabled}, &observable);
    std::vector<uint8_t> targets{0, 0, 1, 1}, prediction(2);
    full_decoder.batch_decode_flat(targets, 2, prediction, true, false);
    require(prediction == std::vector<uint8_t>({0, 0}) &&
            full_decoder.satisfied() == std::vector<uint8_t>({1, 0}),
            "full logical negative status did not preserve unresolved proof");
  }
  // Full-window logical output borrows the exact inner proof, including a
  // zero-width observable result. Disabled BP checks exercise the negative
  // convergence rescue; zero-budget repair exercises positive solver status.
  for (bool graph : {false, true})
    for (Repair repair : {Repair::None, Repair::Osd, Repair::Lsd})
      for (int observables : {0, 1}) {
        auto options = opts;
        options.bp.max_iterations = repair == Repair::None ? 1 : 0;
        options.bp.check_syndrome = false;
        options.repair = repair;
        options.gpu.use_cuda_graph = graph;
        options.gpu.chunk_shots = 5;
        Pipeline<float> direct(h, {1, 1}, options);
        WindowPlan full(h, {0, 1}, 2, 2, 1);
        PCM observable(observables, 2, observables ? std::vector<int>{0, 1}
                                                  : std::vector<int>{0},
                       observables ? std::vector<int>{1} : std::vector<int>{});
        SlidingWindowDecoder<float> full_decoder(full, {&direct}, &observable);
        const std::vector<uint8_t> targets{0, 0, 1, 1, 1, 0};
        std::vector<uint8_t> prediction(3 * observables);
        const std::vector<uint8_t> expected = observables
            ? std::vector<uint8_t>{0, 1, 0} : std::vector<uint8_t>{};
        for (int repeat = 0; repeat < 3; ++repeat) {
          full_decoder.batch_decode_flat(targets, 3, prediction, true);
          require(prediction == expected, "full logical borrowed proof changed projection");
          require(full_decoder.satisfied() == std::vector<uint8_t>({1, 1, 1}),
                  "full logical borrowed proof lost satisfaction");
          if (repeat == 0) {
            std::vector<uint8_t> larger(10, 1), physical(10);
            full_decoder.batch_decode_flat(larger, 5, physical);
            require(physical == larger, "full physical growth changed identity correction");
            // The physical bypass: unchecked bare BP is rescued by the host
            // proof, a repair inner's status is its exact verdict.
            require(full_decoder.satisfied() == std::vector<uint8_t>(5, 1),
                    "full physical bypass lost satisfaction");
          }
        }
      }
  // Empty temporal slices and detector-free columns must not form invalid
  // device addresses, including a zero-width logical result.
  for (int columns : {0, 3}) {
    PCM empty(0, columns, {0}, {}), logical(0, columns, {0}, {});
    WindowPlan empty_plan(empty, {}, 3, 2, 1);
    std::vector<std::unique_ptr<Pipeline<float>>> empty_owned;
    std::vector<Pipeline<float> *> empty_inner;
    opts.standalone = true;
    opts.repair = Repair::Osd;
    opts.gpu.use_cuda_graph = true;
    opts.gpu.chunk_shots = 2;
    for (const auto &slice : ldpc::window_detail::slices(empty_plan)) {
      empty_owned.push_back(std::make_unique<Pipeline<float>>(slice.pcm,
          std::vector<float>(slice.columns.size(), 1), opts));
      empty_inner.push_back(empty_owned.back().get());
    }
    SlidingWindowDecoder<float> empty_decoder(empty_plan, empty_inner, &logical);
    std::vector<uint8_t> empty_input, empty_output, physical(3 * columns, 1);
    for (int repeat = 0; repeat < 2; ++repeat) {
      empty_decoder.batch_decode_flat(empty_input, 3, empty_output, true);
      require(empty_decoder.satisfied() == std::vector<uint8_t>({1, 1, 1}), "empty logical proof");
      empty_decoder.batch_decode_flat(empty_input, 3, physical);
      require(std::all_of(physical.begin(), physical.end(), [](uint8_t v) { return v == 0; }),
              "detector-free correction initialization");
    }
  }
}
template <class T> void host_api_cases() {
  // Identity fixes the physical correction uniquely, independently of solver
  // tie rules. Both full delegation and partial-window orchestration are used.
  PCM h(4, 4, {0, 1, 2, 3, 4}, {0, 1, 2, 3});
  PCM logical(2, 4, {0, 2, 4}, {0, 2, 1, 3});
  const std::vector<uint8_t> targets{1,0,1,0, 0,0,0,0, 0,1,0,1, 1,1,1,1, 1,0,0,1};
  size_t cells = 0, single_rows = 0, batch_rows = 0, refusals = 0, raised = 0;
  for (int width : {2, 4}) {
    WindowPlan plan(h, {0, 1, 2, 3}, 4, width, 1);
    PipelineOptions<T> options;
    options.member_cutoff = GpuMemberCutoff::CompleteRound;
    options.standalone = true;
    options.repair = Repair::Osd;
    options.gpu.chunk_shots = 2;
    options.gpu.use_cuda_graph = true;
    std::vector<std::unique_ptr<Pipeline<T>>> owners;
    std::vector<Pipeline<T>*> borrowed;
    for (const auto& slice : ldpc::window_detail::slices(plan)) {
      owners.push_back(std::make_unique<Pipeline<T>>(slice.pcm,
          std::vector<T>(slice.columns.size(), T(1)), options));
      borrowed.push_back(owners.back().get());
    }
    SlidingWindowDecoder<T> decoder(plan, borrowed, &logical);
    for (bool projected : {false, true}) {
      const size_t columns = projected ? 2 : 4;
      const std::vector<uint8_t> expected = projected ? ldpc_test::syndromes_of(logical, targets) : targets;
      std::vector<uint8_t> single(columns), batch(5*columns), flat(batch.size());
      for (size_t replay = 0; replay < 2; ++replay) {
        const size_t shot = replay ? 4 : 0;
        const auto target = std::span<const uint8_t>(targets).subspan(shot*4, 4);
        decoder.decode(target, single, projected);
        require(std::equal(single.begin(), single.end(), expected.begin()+shot*columns) &&
                    decoder.satisfied() == std::vector<uint8_t>{1},
                "window single API changed literal correction or proof");
        ++single_rows;
        const auto retained = single;
        decoder.decode_batch(targets, 5, batch, projected);
        require(batch == expected && single == retained &&
                    decoder.satisfied() == std::vector<uint8_t>(5, 1),
                "window batch API changed proof or caller-owned output");
        decoder.batch_decode_flat(targets, 5, flat, projected);
        require(batch == flat && decoder.satisfied() == std::vector<uint8_t>(5, 1),
                "window public API differs from the flat boundary");
        batch_rows += 5;
      }
    }
    const auto captured = decoder.graph_captures();
    const auto generation = owners.front()->workspace_generation();
    const auto& first = plan.materialise(0);
    std::vector<uint8_t> local_target(first.rows.size()), local_output(first.columns.size());
    owners.front()->decode(local_target, local_output);
    // The window recaptures exactly when the borrowed inner's own call moved its
    // workspace: the inner's first host call (width 2), not one after the full
    // window's physical bypasses already grew it (width 4).
    const bool grew = owners.front()->workspace_generation() != generation;
    std::vector<uint8_t> prediction(2, 0xff), output(4, 0xff);
    const auto target = std::span<const uint8_t>(targets).first(4);
    decoder.decode(target, prediction, true);
    require(prediction == std::vector<uint8_t>({0, 0}) &&
                (decoder.graph_captures() > captured) == grew && decoder.satisfied() == std::vector<uint8_t>{1},
            "window single API retained a stale borrowed-inner graph or recaptured an unchanged one");
    ++single_rows;
    const auto captures = decoder.graph_captures(), launches = decoder.graph_launches();
    auto refuses_shape = [&](auto call) {
      bool rejected = false;
      try { call(); } catch (const std::invalid_argument&) { rejected = true; }
      require(rejected && decoder.graph_captures() == captures && decoder.graph_launches() == launches &&
                  decoder.satisfied() == std::vector<uint8_t>{1},
              "window single API admitted invalid shape/data or changed execution state");
      ++refusals;
    };
    refuses_shape([&] { decoder.decode(target.first(3), output); });
    refuses_shape([&] { decoder.decode(targets, output); });
    refuses_shape([&] { decoder.decode(target, std::span<uint8_t>(output).first(3)); });
    refuses_shape([&] { decoder.decode(target, std::span<uint8_t>(prediction).first(1), true); });
    std::vector<uint8_t> alias(target.begin(), target.end()), invalid = alias;
    invalid[0] = 2;
    refuses_shape([&] { decoder.decode(alias, alias); });
    refuses_shape([&] { decoder.decode(invalid, output); });
    require(std::equal(alias.begin(), alias.end(), target.begin()), "window alias refusal changed input");
    decoder.start_stream(1);
    const auto next_round = decoder.stream_next_round();
    auto refuses_live = [&](auto call) {
      bool rejected = false;
      try { call(); } catch (const std::logic_error& error) {
        rejected = std::string(error.what()) == "close the active CUDA window stream before batch decoding";
      }
      require(rejected && decoder.stream_next_round() == next_round && decoder.stream_shots() == 1,
              "window public API overlapped an active borrowed stream");
      ++refusals;
    };
    refuses_live([&] { decoder.decode(target, output); });
    refuses_live([&] { decoder.decode_batch(target, 1, output); });
    decoder.stream_close();
    decoder.decode_batch({}, 0, {});
    require(decoder.satisfied().empty(), "window empty batch retained satisfaction rows");
    decoder.decode(target, output);
    require(std::equal(output.begin(), output.end(), target.begin()) &&
                decoder.satisfied() == std::vector<uint8_t>{1},
            "window single API failed recovery after stream close and empty batch");

    // Zero-budget bare BP publishes zero corrections and fresh proof. Explicit
    // raises must occur after all output/status rows are visible to the caller.
    options.standalone = false;
    options.repair = Repair::None;
    options.bp.max_iterations = 0;
    std::vector<std::unique_ptr<Pipeline<T>>> failed_owners;
    std::vector<Pipeline<T>*> failed_borrowed;
    for (const auto& slice : ldpc::window_detail::slices(plan)) {
      failed_owners.push_back(std::make_unique<Pipeline<T>>(slice.pcm,
          std::vector<T>(slice.columns.size(), T(1)), options));
      failed_borrowed.push_back(failed_owners.back().get());
    }
    SlidingWindowDecoder<T> failing(plan, failed_borrowed, &logical);
    for (bool projected : {false, true}) {
      const size_t columns = projected ? 2 : 4;
      std::vector<uint8_t> single(columns, 0xff), batch(3*columns, 0xff);
      failing.decode(target, single, projected);
      require(single == std::vector<uint8_t>(columns, 0) && failing.satisfied() == std::vector<uint8_t>{0},
              "window single failure did not publish best-effort output/status");
      auto raises = [&](auto call) {
        bool rejected = false;
        try { call(); } catch (const std::runtime_error& error) {
          rejected = std::string(error.what()) == "sliding window failed to satisfy one or more batch syndromes";
        }
        require(rejected, "window raise_unsatisfied contract changed");
        ++raised;
      };
      std::fill(single.begin(), single.end(), 0xff);
      raises([&] { failing.decode(target, single, projected, true); });
      require(single == std::vector<uint8_t>(columns, 0) && failing.satisfied() == std::vector<uint8_t>{0},
              "window single raise hid output/status");
      const auto batch_target = std::span<const uint8_t>(targets).first(12);
      failing.decode_batch(batch_target, 3, batch, projected, false);
      const std::vector<uint8_t> expected_status{0, 1, 0};
      require(batch == std::vector<uint8_t>(3*columns, 0) && failing.satisfied() == expected_status,
              "window nonraising batch lost per-shot proof");
      std::fill(batch.begin(), batch.end(), 0xff);
      raises([&] { failing.decode_batch(batch_target, 3, batch, projected); });
      require(batch == std::vector<uint8_t>(3*columns, 0) && failing.satisfied() == expected_status,
              "window batch raise hid output/status");
    }
    ++cells;
  }
  require(cells == 2 && single_rows == 10 && batch_rows == 40 && refusals == 16 && raised == 8,
          "window host API witnesses incomplete");
  std::cout << "CUDA window host APIs passed: precision=" << sizeof(T)*8
            << " cells=2 single literal/flat rows=10 batch rows=40 refusals=16 unsatisfied raises=8\n";
}

// Compact models keep the window's original input-column basis. The outer
// owner alone projects logicals.
// The float64 owner runs the float-store recipe; the mixed-store recipes run on
// the float32 owner, which alone holds integer local stores.
template <class Real> void sector_windows(bool intervisit = false) {
  constexpr int rounds = 7;
  const auto h = fixture(rounds);
  PCM logical(2, h.bit_count, {0, 3, 6}, {0, 3, 6, 1, 13, 37});
  std::vector<int> times(h.check_count);
  for (int r = 0; r < h.check_count; ++r) times[r] = r / 2;
  auto plan = std::make_shared<WindowPlan>(h, times, rounds, 3, 2);
  // Preserve the original H-float/LSD and all-V mixed/OSD recipes; add
  // one mixed H/V recipe per repair family with the same numeric policies.
  // Recipe 4 is the soft (MinSum) every-visit repair, intervisit run only.
  for (int recipe : {0, 1, 2, 3, 4}) {
    if (intervisit ? recipe < 2 : recipe == 4) continue;
    const bool mixed = recipe != 0, mixed_axes = recipe >= 2;
    if (mixed == std::is_same_v<Real, double>) continue;
    SectorOptions<Real> opts;
    opts.interface_rule = SectorInterfaceRule::MinSum;
    opts.passes = 2; opts.iterations_per_sector = 1; opts.local_check_interval = 0;
    opts.min_sum_offset = 3;
    opts.axis = mixed ? SectorAxis::Vertical : SectorAxis::Horizontal;
    opts.repair = (recipe & 1) ? SectorRepair::SectorOsd : SectorRepair::SectorLsd;
    opts.node_lane_mode = SectorNodeLaneMode::Off;
    if (mixed) {
      opts.paths = 3; opts.stop_at_first_valid_path = false;
      opts.path_message_precisions = {SerialEnsembleMessagePrecision::Float,
          SerialEnsembleMessagePrecision::Int8, SerialEnsembleMessagePrecision::Int16};
      opts.path_message_frac_bits = {0, 2, 6};
      opts.path_min_sum_normalizations = {1, .5, .75};
    }
    if (intervisit) {
      opts.interface_rule = recipe == 4 ? SectorInterfaceRule::MinSum : SectorInterfaceRule::Exact;
      opts.intervisit_repair = SectorIntervisitRepair::EveryVisit;
      opts.passes = 4; opts.iterations_per_sector = 2; opts.warm = true;
    }
    SectorExecution execution;
    execution.chunk_shots = 4; execution.stream_chunks = true;
    execution.use_cuda_graph = true;
    std::vector<std::unique_ptr<gpu::SectorDecoderT<Real>>> engines, references;
    std::vector<std::unique_ptr<ldpc::SectorDecoder<Real>>> cpus;
    std::vector<gpu::SectorDecoderT<Real>*> borrowed;
    for (const auto& slice : ldpc::window_detail::slices(*plan)) {
      SectorModelInput input;
      input.detector_count = slice.pcm.check_count;
      input.parent_det_ptr = input.parent_obs_ptr = {0};
      for (int r : slice.rows) input.detector_sector.push_back(uint8_t(r & 1));
      for (int c = 0; c < slice.pcm.bit_count; ++c) {
        input.probabilities.push_back(.125 + (slice.columns[c] % 3) * 0x1p-35);
        for (int r = 0; r < slice.pcm.check_count; ++r)
          for (int e = slice.pcm.csr_ptr[r]; e < slice.pcm.csr_ptr[r + 1]; ++e)
            if (slice.pcm.csr_ind[e] == c) input.parent_det_ind.push_back(r);
        input.parent_det_ptr.push_back(int(input.parent_det_ind.size()));
        input.parent_obs_ptr.push_back(0);
      }
      auto model = std::make_shared<SectorModel>(input);
      auto local_options = opts;
      if (mixed_axes) {
        // Orders belong to this window/height's actual local sector matrices.
        auto generation = opts;
        generation.path_message_precisions.clear();
        generation.path_message_frac_bits.clear();
        generation.path_min_sum_normalizations.clear();
        generation.layered = true;
        generation.axis = SectorAxis::Horizontal;
        const auto horizontal = prepare_sector_orders(*model, generation);
        generation.axis = SectorAxis::Vertical;
        const auto vertical = prepare_sector_orders(*model, generation);
        for (int path = 0; path < opts.paths; ++path)
          for (int sector = 0; sector < 2; ++sector) {
            const bool use_vertical = ((path + sector) & 1) != 0;
            local_options.explicit_axes.push_back(
                use_vertical ? SectorAxis::Vertical : SectorAxis::Horizontal);
            local_options.explicit_orders.push_back((use_vertical ? vertical : horizontal)
                [static_cast<size_t>(path) * 2U + static_cast<size_t>(sector)]);
          }
      }
      auto cpu_options = local_options;
      cpu_options.backend_cap = runtime::CpuSimdBackend::Scalar;
      cpu_options.cuda_twin = true;  // the CPU twin runs the CUDA owner's repair rules
      cpu_options.force_lane_width = 1;
      if (intervisit) gpu::SectorDecoderT<Real>::validate_preparation(model, local_options, execution);
      engines.push_back(std::make_unique<gpu::SectorDecoderT<Real>>(model, local_options, execution));
      references.push_back(std::make_unique<gpu::SectorDecoderT<Real>>(model, local_options, execution));
      cpus.push_back(std::make_unique<ldpc::SectorDecoder<Real>>(model, cpu_options));
      borrowed.push_back(engines.back().get());
    }
    gpu::SlidingWindowDecoder<Real> decoder(plan, borrowed, &logical, 4);
    std::mt19937 rng(823472);
    std::vector<uint8_t> target(7 * h.check_count);
    for (auto& bit : target) bit = uint8_t(rng() & 1U);
    std::fill_n(target.begin(), h.check_count, uint8_t(0));
    std::fill_n(target.begin() + h.check_count, h.check_count, uint8_t(1));
    size_t comparisons = 0, repairs = 0, early_repairs = 0, retained = 0;
    for (int rep = 0; rep < 3; ++rep) {
      const size_t shots = rep == 0 ? 1 : 7;
      if (rep == 2)
        for (size_t s = 0; s < shots / 2; ++s)
          for (int r = 0; r < h.check_count; ++r)
            std::swap(target[s * h.check_count + r], target[(shots - 1 - s) * h.check_count + r]);
      const std::vector<uint8_t> input(target.begin(), target.begin() + shots * h.check_count);
      auto expected = window_oracle(*plan, input, shots, [&](size_t w, const auto& slice,
          const auto& local, auto& output) {
        // Joined independent owners publish fresh metadata; the borrowed owners
        // intentionally do not refresh host results during resident execution.
        references[w]->batch_decode_flat(local, shots, output);
        const auto proof = residual(slice.pcm, local, output, shots);
        for (size_t s = 0; s < shots; ++s) {
          const auto& cpu_bits = cpus[w]->decode({local.data() + s * slice.rows.size(), slice.rows.size()});
          const auto& cpu = cpus[w]->last_result();
          const auto& actual = references[w]->results()[s];
          require(std::equal(cpu_bits.begin(), cpu_bits.end(), output.begin() + s * slice.columns.size()) &&
              actual.valid == cpu.valid && actual.route == cpu.route && actual.path == cpu.path &&
              actual.checkpoint == cpu.cycle && actual.cost == cpu.cost &&
              actual.repairs == int(cpus[w]->counters().sector_repairs),
              "sector window local CPU payload/metadata mismatch");
          // CUDA counts prior-only launched paths; CPU bypasses them entirely.
          if (cpu.route != SectorRoute::ZeroSyndrome)
            require(actual.paths_started == cpus[w]->counters().paths_started,
                    "sector window path admission mismatch");
          const bool proven = std::all_of(proof.begin() + s * slice.rows.size(),
              proof.begin() + (s + 1) * slice.rows.size(), [](uint8_t v) { return v == 0; });
          require(actual.valid == proven, "sector local original-H proof mismatch");
          repairs += actual.valid && actual.repairs > 0 && actual.route == SectorRoute::SectorRepair;
          // A terminal solve is stamped at the last checkpoint. An earlier
          // winning repaired candidate proves actual intervisit influence.
          if (intervisit && actual.valid && actual.route == SectorRoute::SectorRepair)
            early_repairs += actual.checkpoint < references[w]->pass_plan().checkpoint_count(actual.path) - 1;
          ++comparisons;
        }
      });
      std::vector<uint8_t> output(shots * h.bit_count), prediction(shots * logical.check_count);
      decoder.batch_decode_flat(input, shots, output, false, false);
      require(output == expected, "sector finite-window CPU correction mismatch");
      const auto proof = residual(h, input, output, shots);
      const auto satisfied = decoder.satisfied();
      decoder.batch_decode_flat(input, shots, prediction, true, false);
      require(decoder.satisfied() == satisfied, "sector logical/physical proofs differ");
      for (size_t s = 0; s < shots; ++s) {
        const bool proven = std::all_of(proof.begin() + s * h.check_count,
            proof.begin() + (s + 1) * h.check_count, [](uint8_t v) { return v == 0; });
        require(bool(satisfied[s]) == proven && proven, "sector finite original-H proof mismatch");
      }
      require(prediction == ldpc_test::syndromes_of(logical, output), "sector finite logical mismatch");
      const size_t bytes = decoder.device_workspace_bytes() + decoder.pinned_workspace_bytes();
      if (rep == 1) retained = bytes;
      if (rep == 2) require(bytes == retained, "sector window workspace grew on replay");
    }
    std::cout << "CUDA sector windows: precision=" << sizeof(Real) * 8 << " mixed=" << mixed << " mixed_axes=" << mixed_axes << " repair=" << int(opts.repair)
              << " intervisit=" << int(opts.intervisit_repair) << " early_repaired_candidates=" << early_repairs
              << " local_CPU_comparisons="
              << comparisons << " fresh_reference_repaired_shots=" << repairs << '\n';
    require(comparisons == 15 * plan->window_count(), "sector window comparison count changed");
    require(repairs > 0, "sector finite-window repair witness is vacuous");
    if (intervisit) require(early_repairs > 0, "finite-window intervisit success witness is vacuous");
    require(decoder.graph_captures() >= 2 && decoder.graph_launches() >= 2,
            "sector finite-window graph replay witness is vacuous");
  }
}

// A sector window's one-shot logical call launches ahead the windows whose frontier the syndrome leaves zero. Every
// such call is held to the same shot inside a two-shot batch, which runs in series, and to the physical call's
// projection. The launch counts show the three forms: the serial call (one executable), a call with windows taken
// ahead (several), and a call whose taken window found a row changed and ran again in series. The last is built by
// priors: a likely fault across a commit boundary beside a likely fault of the next round leaves the boundary's
// later row zero in the syndrome, and the commitment sets it. Its twin has the same zero frontiers and no such
// commitment, so the twin counts its launches ahead and the built call counts the serial call's one executable. `shots` bounds a sanitiser run. `integer` runs the
// inners' soft cohort on the int16 store: eight feedback paths with the round-minimum history. There the
// built commitment may leave the row as it was: the call then counts its twin's launches ahead.
template <class Real> void sector_ahead(size_t shots = 96, bool integer = false) {
  constexpr int rounds = 8;
  const auto h = fixture(rounds);
  PCM logical(2, h.bit_count, {0, 3, 6}, {0, 3, 6, 1, 13, 37});
  std::vector<int> times(h.check_count);
  for (int r = 0; r < h.check_count; ++r) times[r] = r / 2;
  auto plan = std::make_shared<WindowPlan>(h, times, rounds, 3, 1);
  // Column 6t + 2 + axis crosses from round t to round t + 1; every other column stays in its round.
  const auto probability = [](int column) {
    const int kind = column % 6, t = column / 6;
    if (kind == 2 && t == 1) return 0.2;      // the likely crossing fault (axis 0, rounds 1 to 2)
    if (kind < 2 && t == 1) return 1e-5;      // round 1's own faults: unlikely
    if (kind == 4 && t == 1) return 1e-5;
    return 0.02;
  };
  SectorOptions<Real> opts;
  opts.interface_rule = SectorInterfaceRule::MinSum;
  opts.passes = 2; opts.iterations_per_sector = 2; opts.local_check_interval = 0;
  opts.repair = SectorRepair::SectorLsd;
  opts.node_lane_mode = SectorNodeLaneMode::Off;
  if (integer) {
    opts.paths = 8;
    opts.stop_at_first_valid_path = false;
    opts.message_precision = SerialEnsembleMessagePrecision::Int16;
    opts.llr_history = LlrHistoryMode::RoundMinimum;
  }
  SectorExecution execution;
  execution.chunk_shots = 16;
  execution.use_cuda_graph = true;
  std::vector<std::unique_ptr<gpu::SectorDecoderT<Real>>> engines;
  std::vector<gpu::SectorDecoderT<Real>*> borrowed;
  for (const auto& slice : ldpc::window_detail::slices(*plan)) {
    SectorModelInput input;
    input.detector_count = slice.pcm.check_count;
    input.parent_det_ptr = input.parent_obs_ptr = {0};
    for (int r : slice.rows) input.detector_sector.push_back(uint8_t(r & 1));
    for (int c = 0; c < slice.pcm.bit_count; ++c) {
      input.probabilities.push_back(probability(slice.columns[c]));
      for (int r = 0; r < slice.pcm.check_count; ++r)
        for (int e = slice.pcm.csr_ptr[r]; e < slice.pcm.csr_ptr[r + 1]; ++e)
          if (slice.pcm.csr_ind[e] == c) input.parent_det_ind.push_back(r);
      input.parent_det_ptr.push_back(int(input.parent_det_ind.size()));
      input.parent_obs_ptr.push_back(0);
    }
    engines.push_back(std::make_unique<gpu::SectorDecoderT<Real>>(std::make_shared<SectorModel>(input), opts, execution));
    borrowed.push_back(engines.back().get());
  }
  gpu::SlidingWindowDecoder<Real> decoder(plan, borrowed, &logical, 16);
  std::mt19937 rng(90317);
  // Sparse shots leave most frontiers zero; dense ones leave few, and some none.
  std::bernoulli_distribution sparse(0.02), dense(0.3);
  std::vector<uint8_t> errors(shots * h.bit_count, 0);
  for (size_t s = 3; s < shots; ++s)
    for (int c = 0; c < h.bit_count; ++c) errors[s * h.bit_count + c] = s % 2 ? sparse(rng) : dense(rng);
  // Shot 0 is all zero. Shot 1: the crossing fault and round 2's first fault on its axis. Shot 2, its twin: round
  // 1's own fault on the other axis.
  errors[h.bit_count + 6 * 1 + 2] = 1;
  errors[h.bit_count + 6 * 2 + 0] = 1;
  errors[2 * h.bit_count + 6 * 1 + 5] = 1;
  const auto syndromes = residual(h, std::vector<uint8_t>(shots * h.check_count, 0), errors, shots);
  size_t serial = 0, ahead = 0, again = 0, twin = 0, retained = 0;
  for (int rep = 0; rep < 2; ++rep)
    for (size_t s = 0; s < shots; ++s) {
      const std::vector<uint8_t> row(syndromes.begin() + s * h.check_count, syndromes.begin() + (s + 1) * h.check_count);
      std::vector<uint8_t> pair(row);
      pair.insert(pair.end(), row.begin(), row.end());
      std::vector<uint8_t> two(2 * logical.check_count), one(logical.check_count), bits(h.bit_count);
      // The one-shot call goes first: the window's first call launches ahead on inners no call has warmed.
      const size_t before = decoder.graph_launches() + decoder.graph_captures();
      decoder.batch_decode_flat(row, 1, one, true, false);
      const size_t launched = decoder.graph_launches() + decoder.graph_captures() - before;
      const uint8_t flag = decoder.satisfied()[0];
      decoder.batch_decode_flat(pair, 2, two, true, false);
      const auto proof = decoder.satisfied();
      require(std::equal(one.begin(), one.end(), two.begin()) && std::equal(one.begin(), one.end(), two.begin() + one.size()) &&
              flag == proof[0] && proof[0] == proof[1], "sector window one-shot and batch calls differ");
      decoder.batch_decode_flat(row, 1, bits, false, false);
      require(ldpc_test::syndrome_of(logical, bits) == one, "sector window one-shot logical and physical calls differ");
      // The held all-zero row takes no launch; a serial call is one executable; a call ahead is several; the
      // built shot's launches ahead publish nothing and it counts as a serial call.
      if (rep == 1 && s == 1) again = launched;
      else if (rep == 1 && s == 2) twin = launched;
      else if (rep == 1 && launched == 1) ++serial;
      else if (rep == 1 && launched > 1) ++ahead;
      const size_t bytes = decoder.device_workspace_bytes() + decoder.pinned_workspace_bytes();
      if (rep == 1 && s == 0) retained = bytes;
      if (rep == 1) require(bytes == retained, "sector window workspace grew on replay");
    }
  require(ahead && (serial || shots < 96), "sector window launches ahead were not exercised beside serial calls");
  // The built commitment is the floating recipe's; an int16 cohort that decodes the shot otherwise takes it ahead.
  require(twin > 1 && (again == 1 || (integer && again == twin)),
          "sector window call with a changed row did not run again in series");
  std::cout << "CUDA sector windows ahead: precision=" << sizeof(Real) * 8 << " int16=" << integer << " serial=" << serial
            << " ahead=" << ahead
            << " taken_launches=" << twin << " rerun_launches=" << again << '\n';
}
int main(int argc, char** argv) {
  static constexpr Run runs[] = {
      {"edge", [](bool) {
           edge_cases();
           exact_repair_proofs<float>(); exact_repair_proofs<double>();
           correction_reuse();
           device_status<float>(); device_status<double>();
       }},
      {"payloads", [](bool bounded) {
           run<float>(bounded); run<double>(bounded);
           run<float>(true, 8); run<float>(true, 16);
       }},
      {"stream", [](bool) { for (int bits : {0, 8, 16}) run<float>(true, bits, true); }},
      {"live", [](bool) {
           for (bool graph : {false, true}) for (int bits : {0, 8, 16}) live_windows<float>(bits, graph);
       }},
      {"integer-flooding", [](bool) {
           for (auto schedule : {BpSchedule::Flooding, BpSchedule::SingleScanFlooding}) for (int bits : {8, 16}) {
             run<float>(true, bits, true, schedule);
             for (auto repair : {Repair::None, Repair::Lsd, Repair::Osd})
               live_windows<float>(bits, true, schedule, repair);
           }
       }},
      {"host-api", [](bool) { host_api_cases<float>(); host_api_cases<double>(); }},
      {"sector", [](bool) { sector_windows<double>(); sector_windows<float>(); }},
      {"sector-intervisit", [](bool) { sector_windows<float>(true); }},
      {"sector-ahead", [](bool bounded) {
           sector_ahead<float>(bounded ? 8 : 96);
           if (!bounded) sector_ahead<double>();
       }},
      {"sector-ahead-i16", [](bool bounded) { sector_ahead<float>(bounded ? 8 : 96, true); }},
  };
  return make_run(runs, argc, argv);
}
