// Included only in the private window-owner test instantiation. An identity
// chain gives independent correction/projection oracles across ring wraps and
// terminal packets; graph selection inspects at most two cached entries a
// commit, every commitment is one capture (a miss, run eagerly) or one launch
// (a hit), two alternating cohorts stay resident, and finish answers without a
// device call. A capture failure after an eager commitment fails the session,
// which reopens cleanly.
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
#include <string_view>

#include "runs.hpp"

namespace {
using namespace ldpc;
using namespace ldpc::gpu;
void lookup_require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
bool lookup_horizon(int rounds, bool graphs, bool quick) {
  std::vector<int> ptr(size_t(rounds) + 1), ind(rounds), labels(rounds);
  std::iota(ptr.begin(), ptr.end(), 0);
  std::iota(ind.begin(), ind.end(), 0);
  std::iota(labels.begin(), labels.end(), 0);
  PCM h(rounds, rounds, ptr, ind), logical(1, rounds, {0, rounds}, ind);
  WindowPlan plan(h, labels, rounds, 3, 1);
  PipelineOptions<float> options;
  options.bp.max_iterations = 2;
  options.gpu.chunk_shots = 5;
  options.gpu.use_cuda_graph = graphs;
  Pipeline<float> inner(plan.materialise(0).pcm,
                        std::vector<float>(plan.materialise(0).columns.size(), 1), options);
  ldpc::gpu::window_detail::DeviceInner<float> borrowed(&inner);
  SlidingWindowDecoder<float> decoder(plan,
      std::vector<Pipeline<float>*>(plan.window_count(), &inner), &logical);
  bool bounded = true;
  // Repeat, grow, shrink, and change a borrowed owner's workspace generation.
  const size_t cohorts[] = {1, 1, 3, 3, 1, 1, 1, 1};
  for (size_t pass = 0; pass < (quick ? 2 : std::size(cohorts)); ++pass) {
    if (pass == 6) borrowed.release_workspace();
    const size_t shots = cohorts[pass];
    const auto captures = decoder.graph_captures(), launches = decoder.graph_launches();
    decoder.start_stream(shots);
    std::mt19937 random(unsigned(31 + pass));
    std::vector<uint8_t> target(shots * size_t(rounds));
    for (auto& bit : target) bit = uint8_t(random() & 1);
    std::vector<uint8_t> parity(shots), observed(shots);
    size_t total = 0, maximum = 0, commits = 0;
    for (const auto& window : ldpc::window_detail::slices(plan)) {
      while (decoder.stream_next_round() >= 0 && decoder.stream_next_round() < window.end) {
        const int round = decoder.stream_next_round();
        std::vector<uint8_t> values(shots);
        for (size_t shot = 0; shot < shots; ++shot) {
          values[shot] = target[shot * size_t(rounds) + size_t(round)];
          parity[shot] ^= values[shot];
        }
        decoder.stream_push_round(round, values);
      }
      live_graph_lookup_work = 0;
      lookup_require(decoder.stream_decode_ready(), "long live window is not ready");
      total += live_graph_lookup_work;
      maximum = std::max(maximum, live_graph_lookup_work);
      bounded &= graphs ? live_graph_lookup_work >= 1 && live_graph_lookup_work <= 2 : live_graph_lookup_work == 0;
      const auto& packet = decoder.stream_pending();
      lookup_require(packet.window == commits && packet.final == (commits + 1 == plan.window_count()),
                     "long live window publishes the wrong position");
      lookup_require(packet.satisfied == std::vector<uint8_t>(shots, 1), "identity chain loses proof");
      for (size_t shot = 0; shot < shots; ++shot) {
        uint8_t delta = 0;
        for (size_t c = 0; c < packet.columns.size(); ++c) {
          const auto expected = target[shot * size_t(rounds) + size_t(packet.columns[c])];
          lookup_require(packet.corrections[shot * packet.columns.size() + c] == expected,
                         "long live window changes the identity correction");
          delta ^= expected;
        }
        lookup_require(packet.logical_delta[shot] == delta, "long live delta loses its original columns");
        observed[shot] ^= delta;
      }
      decoder.stream_acknowledge();
      ++commits;
    }
    std::vector<uint8_t> finished(shots), satisfied(shots);
    // Finishing reads the published packets only: no joined device call, the same bytes every time.
    const size_t device_calls = live_device_calls;
    for (int repeat = 0; repeat < 2; ++repeat) {
      decoder.stream_finish(finished, satisfied);
      lookup_require(finished == parity && observed == parity && satisfied == std::vector<uint8_t>(shots, 1),
                     "long live finish differs from the independent identity oracle");
    }
    lookup_require(live_device_calls == device_calls, "live finish makes a device call");
    decoder.stream_close();
    lookup_require(decoder.graph_launches() - launches + decoder.graph_captures() - captures == (graphs ? commits : 0),
                   "a live commitment is neither one capture nor one launch");
    if (pass % 2)
      lookup_require(decoder.graph_captures() == captures, "same-size live session recaptures a graph");
    else if (graphs && pass != 4)
      lookup_require(decoder.graph_captures() > captures, "changed live shape or generation replays a stale graph");
    std::cout << "rounds=" << rounds << " windows=" << commits << " graphs=" << graphs
              << " pass=" << pass << " shots=" << shots << " lookup_total=" << total
              << " lookup_mean=" << double(total) / double(commits) << " lookup_max=" << maximum
              << " captures=" << decoder.graph_captures() - captures << '\n';
  }
  return bounded;
}

// finish answers from the published packets. In every lifecycle state it equals
// the XOR of the published deltas and the device's sticky proof (snapshotted by
// the test owner), or refuses as before. Row 4 has no column, so its retirement fails
// whenever its bit is set; column 4 has no detector, so the terminal window
// commits it.
bool lookup_refuses(const std::function<void()>& call) {
  try { call(); } catch (const std::exception&) { return true; }
  return false;
}
void finish_lifecycle(bool graphs) {
  constexpr int rounds = 9, observables = 1;
  std::vector<int> ptr{0}, ind, labels(rounds), lind(rounds);
  std::iota(labels.begin(), labels.end(), 0);
  std::iota(lind.begin(), lind.end(), 0);
  for (int row = 0; row < rounds; ++row) {
    if (row != 4) ind.push_back(row);
    ptr.push_back(int(ind.size()));
  }
  PCM h(rounds, rounds, ptr, ind), logical(observables, rounds, {0, rounds}, lind);
  WindowPlan plan(h, labels, rounds, 3, 1);
  PipelineOptions<float> options;
  options.bp.max_iterations = 2;
  options.gpu.chunk_shots = 5;
  options.gpu.use_cuda_graph = graphs;
  std::vector<std::unique_ptr<Pipeline<float>>> owners;
  std::vector<Pipeline<float>*> inners;
  for (size_t w = 0; w < plan.window_count(); ++w) {
    const auto slice = plan.materialise(w);
    Pipeline<float>* found = nullptr;
    for (const auto& owner : owners)
      if (owner->pcm().csr_ptr == slice.pcm.csr_ptr && owner->pcm().csr_ind == slice.pcm.csr_ind &&
          owner->bit_count() == slice.pcm.bit_count) found = owner.get();
    if (!found) {
      owners.push_back(std::make_unique<Pipeline<float>>(slice.pcm, std::vector<float>(slice.columns.size(), 1), options));
      found = owners.back().get();
    }
    inners.push_back(found);
  }
  SlidingWindowDecoder<float> decoder(plan, inners, &logical);
  const size_t shots = 3;
  // One session; `stop` leaves the window `stop` popped but unacknowledged, `poison` fails that commitment.
  auto session = [&](unsigned seed, bool publish, long stop, long poison) {
    decoder.start_stream(shots, publish);
    std::mt19937 random(seed);
    std::vector<uint8_t> parity(shots * observables), last(shots, 1), target(shots * size_t(rounds));
    long window = 0;
    bool detectorless = false;
    while (window < long(plan.window_count())) {
      live_poison_window = poison;
      bool ready = false;
      const bool failed = lookup_refuses([&] { ready = decoder.stream_decode_ready(); });
      live_poison_window = -1;
      if (failed) {
        lookup_require(window == poison, "only the poisoned commitment fails");
        std::vector<uint8_t> logical_out(shots * observables), satisfied(shots);
        lookup_require(lookup_refuses([&] { decoder.stream_finish(logical_out, satisfied); }),
                       "a failed live session finishes");
        decoder.stream_close();
        return;
      }
      if (!ready) {
        lookup_require(decoder.stream_next_round() >= 0, "a live window waits for no round");
        std::vector<uint8_t> values(shots * decoder.stream_next_rows().size());
        for (auto& bit : values) bit = uint8_t(random() & 1);
        const auto& rows = decoder.stream_next_rows();
        for (size_t shot = 0; shot < shots; ++shot)
          for (size_t i = 0; i < rows.size(); ++i)
            target[shot * size_t(rounds) + size_t(rows[i])] = values[shot * rows.size() + i];
        decoder.stream_push_round(decoder.stream_next_round(), values);
        continue;
      }
      const auto& packet = decoder.stream_pending();
      for (size_t b = 0; b < parity.size(); ++b) parity[b] ^= packet.logical_delta[b];
      last = packet.satisfied;
      detectorless |= packet.final && std::find(packet.columns.begin(), packet.columns.end(), 4) != packet.columns.end();
      lookup_require(packet.corrections.size() == (publish ? shots * packet.columns.size() : 0),
                     "live publication ignores publish_corrections");
      if (window == stop) {
        std::vector<uint8_t> logical_out(shots * observables), satisfied(shots);
        lookup_require(lookup_refuses([&] { decoder.stream_finish(logical_out, satisfied); }),
                       "live finish runs with a pending publication");
      }
      decoder.stream_acknowledge();
      ++window;
    }
    lookup_require(poison < 0, "the poisoned window did not fail");
    lookup_require(detectorless, "the terminal window does not commit the detectorless column");
    std::vector<uint8_t> logical_out(shots * observables), satisfied(shots);
    for (int repeat = 0; repeat < 2; ++repeat) {
      decoder.stream_finish(logical_out, satisfied);
      lookup_require(logical_out == parity && satisfied == last, "live finish differs from the published packets");
      lookup_require(satisfied == live_device_valid, "live finish differs from the device's sticky proof");
    }
    decoder.stream_close();
    // The finite logical call on the same shots answers what the live finish did.
    std::vector<uint8_t> finite(shots * observables);
    decoder.batch_decode_flat(target, shots, finite, true, false);
    lookup_require(finite == logical_out && decoder.satisfied() == satisfied,
                   "live finish differs from the finite logical call on the same shots");
  };
  // Zero commitments: finish refuses, and the session still runs.
  decoder.start_stream(shots);
  {
    std::vector<uint8_t> logical_out(shots * observables), satisfied(shots);
    lookup_require(lookup_refuses([&] { decoder.stream_finish(logical_out, satisfied); }),
                   "live finish runs before any commitment");
  }
  decoder.stream_close();
  session(5, true, -1, -1);          // published corrections, detectorless terminal commitment
  session(6, false, -1, -1);         // publish_corrections=False
  session(7, true, 2, -1);           // a pending publication refuses finish
  session(8, true, -1, 1);           // a failed session refuses finish
  session(9, true, -1, -1);          // close and reopen after the failure
  session(10, false, 0, -1);         // reopen again, withheld corrections, a pending first publication
  std::cout << "finish lifecycle graphs=" << graphs << " passed\n";
}
// A capture that fails after the eager commitment of window 1: the commitment is not published, the session is
// failed and refuses further work, and a reopened session publishes the oracle's bytes and replays.
void capture_failure() {
  constexpr int rounds = 12;
  std::vector<int> ptr(size_t(rounds) + 1), ind(rounds), labels(rounds);
  std::iota(ptr.begin(), ptr.end(), 0);
  std::iota(ind.begin(), ind.end(), 0);
  std::iota(labels.begin(), labels.end(), 0);
  PCM h(rounds, rounds, ptr, ind), logical(1, rounds, {0, rounds}, ind);
  WindowPlan plan(h, labels, rounds, 3, 1);
  PipelineOptions<float> options;
  options.bp.max_iterations = 2;
  options.gpu.chunk_shots = 4;
  options.gpu.use_cuda_graph = true;
  Pipeline<float> inner(plan.materialise(0).pcm, std::vector<float>(plan.materialise(0).columns.size(), 1), options);
  SlidingWindowDecoder<float> decoder(plan, std::vector<Pipeline<float>*>(plan.window_count(), &inner), &logical);
  std::vector<uint8_t> target(2 * size_t(rounds));
  for (size_t i = 0; i < target.size(); ++i) target[i] = uint8_t((i * 7) % 3 == 0);
  // One session of `shots`; `fail` fails the capture of that window. Returns false when the session failed.
  auto session = [&](long fail, size_t shots = 2) {
    decoder.start_stream(shots);
    std::vector<uint8_t> parity(shots);
    for (const auto& window : ldpc::window_detail::slices(plan)) {
      while (decoder.stream_next_round() >= 0 && decoder.stream_next_round() < window.end) {
        const int round = decoder.stream_next_round();
        std::vector<uint8_t> values(shots);
        for (size_t shot = 0; shot < shots; ++shot) values[shot] = target[shot * size_t(rounds) + size_t(round)];
        decoder.stream_push_round(round, values);
      }
      live_fail_capture_window = fail;
      const bool failed = lookup_refuses([&] { (void)decoder.stream_decode_ready(); });
      live_fail_capture_window = -1;
      if (failed) {
        lookup_require(lookup_refuses([&] { (void)decoder.stream_pending(); }) &&
                       lookup_refuses([&] { (void)decoder.stream_decode_ready(); }),
                       "a session whose capture failed keeps working");
        decoder.stream_close();
        return false;
      }
      for (size_t shot = 0; shot < shots; ++shot) parity[shot] ^= decoder.stream_pending().logical_delta[shot];
      decoder.stream_acknowledge();
    }
    std::vector<uint8_t> finished(shots), satisfied(shots), expected(shots);
    decoder.stream_finish(finished, satisfied);
    for (size_t shot = 0; shot < shots; ++shot)
      for (int row = 0; row < rounds; ++row) expected[shot] ^= target[shot * size_t(rounds) + size_t(row)];
    lookup_require(finished == expected && parity == expected && satisfied == std::vector<uint8_t>(shots, 1),
                   "a live session after a capture failure differs from the identity oracle");
    decoder.stream_close();
    return true;
  };
  lookup_require(!session(1), "the injected live capture failure was not reached");
  lookup_require(session(-1), "a reopened live session fails");
  const auto captures = decoder.graph_captures(), launches = decoder.graph_launches();
  lookup_require(session(-1) && decoder.graph_captures() == captures &&
                 decoder.graph_launches() - launches == plan.window_count(),
                 "a warm live session after a capture failure does not replay every commitment");
  // Two alternating cohorts below the reserved capacity both stay resident (no recapture on the return).
  lookup_require(session(-1, 1), "a one-shot live session fails");
  const auto resident = decoder.graph_captures();
  lookup_require(session(-1, 2) && session(-1, 1) && decoder.graph_captures() == resident,
                 "alternating live cohorts recapture");
  // A physical call after live close, one owner repeated over every window: the identity correction, in order.
  std::vector<uint8_t> physical(target.size());
  decoder.batch_decode_flat(target, 2, physical, false, false);
  lookup_require(physical == target && decoder.satisfied() == std::vector<uint8_t>(2, 1),
                 "a physical call after live close differs from the identity oracle");
  std::cout << "capture failure, alternating cohorts and physical after close passed\n";
}
} // namespace

int main(int argc, char** argv) {
  return make_run([](bool quick) {
    bool bounded = true;
    for (int rounds : {1, 4, 6, 20, 50, 100})
      for (bool graphs : {false, true}) bounded &= lookup_horizon(rounds, graphs, quick);
    for (bool graphs : {false, true}) finish_lifecycle(graphs);
    capture_failure();
    lookup_require(bounded, "live graph lookup work exceeds two entries per commit");
    std::cout << "CUDA live graph lookup bound passed\n";
  }, argc, argv);
}
