// Logical calls of the window decoder without a stream, included at the end of the copy of window_decoder.cu that this program compiles
// (cmake/cuda.cmake), for its private counters and faults. With identity columns the target is its own correction, so every output is
// known without a second decoder, and a row without a column stays unsatisfied. Nothing is held or scanned for the whole horizon, and a
// warm call launches one executable a segment, counted from the public plan (window_segments_oracle.hpp).
#include "../support/check.hpp"
#include "../support/csr_syndrome.hpp"
#include "../support/pcm_fixtures.hpp"
#include "runs.hpp"
#include "window_segments_oracle.hpp"

#include <random>
#include <string>
#include <tuple>

namespace {
using namespace ldpc;
using namespace ldpc::gpu;
using ldpc_test::expect, ldpc_test::require, ldpc_test::syndromes_of;
using Bytes = std::vector<uint8_t>;

const auto same = [](int row, int column) { return row == column; };
const auto every = [](int, int) { return true; };
Bytes ones(size_t shots) { return Bytes(shots, 1); }

// Windows of `size` rounds that commit `commit`, over rounds of `width` detectors and as many columns; `entry` and `observes` say which
// entries the matrix and the observables have.
struct Windows {
  PCM h, logical;
  WindowPlan plan;
  static std::vector<int> labels(int rounds, int width) {
    std::vector<int> labels(size_t(rounds) * size_t(width));
    for (size_t row = 0; row < labels.size(); ++row) labels[row] = int(row) / width;
    return labels;
  }
  template <class Entry, class Observes>
  Windows(int rounds, int width, int size, int commit, int observables, Entry entry, Observes observes)
      : h(ldpc_test::pcm_where(rounds * width, rounds * width, entry)), logical(ldpc_test::pcm_where(observables, rounds * width, observes)),
        plan(h, labels(rounds, width), rounds, size, commit) {}
  Bytes draw(size_t shots, unsigned seed) const {
    std::mt19937 random(seed);
    Bytes target(shots * size_t(h.check_count));
    for (auto& bit : target) bit = uint8_t(random() & 1);
    return target;
  }
};

struct Setup {
  size_t chunk = 0;  // 0: automatic
  bool graphs = true, streaming = false;
  int iterations = 2;       // 0: OSD-0 repairs every shot whose target in a window is not zero, and is counted
  bool standalone = false;  // OSD-0 alone
  bool one_a_window = false;  // a decoder a window, where windows of one matrix share it otherwise
  size_t segment = 0;         // windows a segment; 0: the decoder's own number
};
struct Owner {
  std::vector<std::unique_ptr<Pipeline<float>>> owners;
  std::vector<Pipeline<float>*> inners;
  std::unique_ptr<SlidingWindowDecoder<float>> decoder;

  Owner(const Windows& w, const Setup& setup) {
    PipelineOptions<float> options;
    options.bp.max_iterations = setup.iterations, options.standalone = setup.standalone;
    if (!setup.iterations || setup.standalone) options.repair = Repair::Osd;
    if (setup.chunk) options.gpu.chunk_shots = setup.chunk;
    options.gpu.use_cuda_graph = setup.graphs, options.gpu.stream_chunks = setup.streaming;
    for (const auto& window : ldpc::window_detail::slices(w.plan)) {
      Pipeline<float>* found = nullptr;
      for (const auto& owner : owners)
        if (!setup.one_a_window && owner->check_count() == window.pcm.check_count && owner->bit_count() == window.pcm.bit_count) found = owner.get();
      if (!found) owners.push_back(std::make_unique<Pipeline<float>>(window.pcm, std::vector<float>(window.columns.size(), 1), options)), found = owners.back().get();
      inners.push_back(found);
    }
    finite_segment_windows = setup.segment;
    decoder = std::make_unique<SlidingWindowDecoder<float>>(w.plan, inners, &w.logical);
    finite_segment_windows = 0;
  }
  std::vector<const void*> addresses() const { return {inners.begin(), inners.end()}; }
  size_t segments(const Windows& w, size_t g, bool crossing = true) const { return ldpc_test::window_segments(w.plan, addresses(), w.logical, g, nullptr, crossing); }
  size_t solves() const {
    size_t count = 0;
    for (const auto& owner : owners) count += owner->repair_invocations();
    return count;
  }
  // The rows of a call are those of `corrections`, and its proof is `valid`.
  void expect_call(const Windows& w, const Bytes& target, const Bytes& corrections, const Bytes& valid, const std::string& what) {
    const size_t shots = valid.size();
    Bytes output(shots * size_t(w.logical.check_count), 0xa5);
    const Bytes before = target;
    decoder->batch_decode_flat(target, shots, output, true, false);
    require(output == syndromes_of(w.logical, corrections) && decoder->satisfied() == valid && target == before, what);
  }
};

// Horizons of 20 to 400 rounds hold the same memory beyond their inputs; each row is read, proved and published once.
void run_horizons(bool bounded) {
  FiniteTables shared{};
  size_t outer[2][2]{};
  for (int rounds : {20, 50, 100, 400}) if (!bounded || rounds == 20 || rounds == 100) for (bool graphs : {false, true}) for (bool streaming : {false, true}) {
    constexpr size_t chunk = 7;
    const std::string tag = std::to_string(rounds) + " rounds, graphs " + std::to_string(graphs) + ", streaming " + std::to_string(streaming) + ": ";
    const Windows w(rounds, 1, 5, 2, 2, same, [](int o, int column) { return column % 2 == o; });
    Owner owner(w, {.chunk = chunk, .graphs = graphs, .streaming = streaming});
    auto& decoder = *owner.decoder;
    const size_t segments = owner.segments(w, 8);
    const auto t = finite_tables;
    expect(t.templates == w.plan.template_count() && t.runs >= w.plan.runs().size() && t.logical_variants <= t.templates && t.proof_variants <= t.templates && t.bytes > 0,
           tag + "the tables follow the plan's templates");
    expect(t.crossing && t.patterns == ldpc_test::window_patterns(owner.addresses(), 8), tag + "one executable a pattern of a chunk's segments");
    if (rounds >= 50) {
      if (!shared.bytes) shared = t;
      expect(std::tie(t.templates, t.runs, t.cache_entries, t.bytes, t.patterns) == std::tie(shared.templates, shared.runs, shared.cache_entries, shared.bytes, shared.patterns),
             tag + "the tables do not grow with the horizon");
    }
    const size_t cohorts[] = {10, 10, 1, 7, 3, 10};
    Bytes previous;  // held, so that a warm call reads its input from another address
    for (size_t pass = 0; pass < (bounded ? 2 : std::size(cohorts)); ++pass) {
      const size_t shots = cohorts[pass], chunks = (shots + chunk - 1) / chunk;
      Bytes target = w.draw(shots, unsigned(791 + pass));
      for (size_t shot = 0; shot < shots; ++shot) target[shot * size_t(rounds)] = 1;  // no call is answered without the device
      FiniteLogicalWork work{};
      check(cudaMemcpyToSymbol(finite_logical_work, &work, sizeof(work)), "reset the counts of rows");
      // The copy of pageable memory may be in flight when it returns, and the decoder's stream does not wait for it.
      check(cudaDeviceSynchronize(), "join the reset");
      const auto captures = decoder.graph_captures(), launches = decoder.graph_launches();
      const size_t host_nodes = finite_host_nodes, joins = finite_half_joins;
      owner.expect_call(w, target, target, ones(shots), tag + "the target is the correction");
      check(cudaMemcpyFromSymbol(&work, finite_logical_work, sizeof(work)), "read the counts of rows");
      expect(work.input_rows == shots * size_t(rounds) && work.retirement_rows == shots * size_t(rounds), tag + "each row is read once and proved once, when it leaves");
      expect(work.terminal_proof_rows <= shots * 5 && work.terminal_projection_edges <= shots * 5, tag + "the end of a call scans its last window alone");
      expect(finite_half_joins - joins == chunks * segments && finite_host_nodes == host_nodes, tag + "a lease of a pinned half a segment, and no host node in a graph");
      if (pass == 1 || !graphs)
        expect(decoder.graph_captures() == captures && decoder.graph_launches() - launches == (graphs ? chunks * segments : 0), tag + "a warm call launches one executable a segment");
      // Eight windows' entering rows, at most five each, in two pinned halves and on the device; a result of three bytes a shot.
      const auto& held = finite_logical_reservation;
      expect(!held.physical && !held.device_input && !held.pinned_input && held.device_stage == 8 * chunk * 5 && held.pinned_stage == 2 * 8 * chunk * 5 &&
                 held.device_result <= chunk * 3 + 1 && held.pinned_result <= chunk * 3 + 1, tag + "no memory for the whole horizon");
      previous = std::move(target);
    }
    if (!outer[graphs][streaming]) outer[graphs][streaming] = decoder.window_workspace_bytes();
    expect(outer[graphs][streaming] == decoder.window_workspace_bytes(), tag + "the workspace does not grow with the horizon");
  }
}

// A window as long as the horizon holds its correction, and a result as wide as the observables.
void run_full_window(bool graphs) {
  constexpr size_t rounds = 100, shots = 3;
  const Windows w(rounds, 1, rounds, 1, 2, same, [](int o, int column) { return column % 2 == o; });
  Owner owner(w, {.chunk = shots, .graphs = graphs});
  const Bytes target = w.draw(shots, 5);
  owner.expect_call(w, target, target, ones(shots), "one window");
  const auto& held = finite_logical_reservation;
  expect(held.physical == shots * rounds && held.device_result <= shots * 3 + 1 && held.pinned_result <= shots * 3 + 1, "the memory of one window");
}

// A row without a column, in the first window or the last: its shots stay unsatisfied, over slots used again, and every other bit is
// published, also when the call raises.
void run_failed_row(int failed, bool graphs) {
  constexpr size_t rounds = 20;
  const Windows w(rounds, 1, 5, 2, 1, [&](int row, int column) { return row == column && row != failed; }, every);
  Owner owner(w, {.chunk = 3, .graphs = graphs, .one_a_window = true});
  Bytes target = w.draw(4, 6), corrections = target;
  const Bytes valid{1, 0, 1, 0};
  for (size_t shot = 0; shot < 4; ++shot) target[shot * rounds + size_t(failed)] = !valid[shot], corrections[shot * rounds + size_t(failed)] = 0;
  for (int repeat = 0; repeat < 2; ++repeat) owner.expect_call(w, target, corrections, valid, "an unsatisfied row");
  Bytes output(4);
  const auto message = ldpc_test::refusal([&] { owner.decoder->batch_decode_flat(target, 4, output, true, true); });
  expect(!message.empty() && output == syndromes_of(w.logical, corrections) && owner.decoder->satisfied() == valid, "a call that raises publishes its rows");
}

// Two observables are read from mapped memory, 1,025 downloaded. A numerical error publishes no row but every count of repairs, and the next
// call launches the same graphs.
void run_publication(int observables, bool graphs, bool poison) {
  constexpr size_t rounds = 20, shots = 7;
  const Windows w(rounds, 1, 5, 2, observables, same, [](int o, int column) { return o % int(rounds) == column; });
  Owner owner(w, {.chunk = shots, .graphs = graphs, .standalone = true, .one_a_window = true});
  const Bytes target(shots * rounds, 1), untouched(shots * size_t(observables), 0xa5);
  const auto inject = [](int value) { check(cudaMemcpyToSymbol(finite_logical_poison, &value, sizeof(value)), "set the numerical error"); };
  if (poison) {
    Bytes output = untouched;
    inject(1);
    ldpc_test::expect_refusal([&] { owner.decoder->batch_decode_flat(target, shots, output, true, false); }, "CUDA window inner decoder produced non-finite posterior state");
    expect(output == untouched && owner.decoder->satisfied() == Bytes(shots, 0), "a numerical error publishes no row");
    inject(0);
  } else {
    owner.expect_call(w, target, target, ones(shots), "a first call");
  }
  expect(owner.solves() == shots * w.plan.window_count(), "a repair a shot and window is counted");
  const auto captures = owner.decoder->graph_captures();
  owner.expect_call(w, target, target, ones(shots), "the next call");
  expect(owner.solves() == shots * w.plan.window_count() && owner.decoder->graph_captures() == captures, "the next call captures nothing");
}

// The projection runs from the last warp down only where the commit's rows and 32 threads an observable fit in the block: 8 detectors a
// round at one shot (16 + 384 of 512 threads). With 80 a round the 160 rows to commit exceed a cohort's 128 threads, and the two share
// warps. Twelve observables take the path of a thread a row (at most 32 columns each) or, at two thirds of the columns, of a warp a row.
void run_shared_warps(int width, size_t shots, bool wide) {
  constexpr int observables = 12;
  const Windows w(12, width, 5, 2, observables, same,
                  [&](int o, int column) { return wide ? (column * 7 + o) % 3 != 0 : column % observables == o && column < 32 * observables; });
  const Bytes target = w.draw(shots, unsigned(width * 7 + int(shots)));
  Owner(w, {.one_a_window = true}).expect_call(w, target, target, ones(shots), "a projection beside the commit's rows");
}

// 61 rounds, windows of 3 that commit 1, and an observable that stops at column 10: the plan has ends of runs, remainders and odd counts at
// eight and three windows a segment. The rows do not depend on that number. Segments cross runs; with one pattern an inner decoder allowed
// they do not, and their count is that of the runs.
void run_segments(bool streaming) {
  constexpr size_t chunk = 4, shots = 9;
  const Windows w(61, 1, 3, 1, 2, same, [](int o, int column) { return !o || column < 10; });
  const Bytes target = w.draw(shots, 4242);
  for (const auto [g, crossing] : std::initializer_list<std::pair<size_t, bool>>{{8, true}, {1, true}, {3, true}, {8, false}, {3, false}}) {
    finite_sequence_cap = crossing ? 0 : 1;
    Owner owner(w, {.chunk = chunk, .streaming = streaming, .segment = g});
    finite_sequence_cap = 0;
    const std::string tag = std::to_string(g) + " windows a segment, crossing runs " + std::to_string(crossing);
    expect(finite_tables.crossing == crossing, tag);
    owner.expect_call(w, target, target, ones(shots), tag);
    const auto launches = owner.decoder->graph_launches(), captures = owner.decoder->graph_captures();
    owner.expect_call(w, target, target, ones(shots), tag);
    expect(owner.decoder->graph_captures() == captures && owner.decoder->graph_launches() - launches == 3 * owner.segments(w, g, crossing), tag + ": the launches of a warm call");
  }
}

// Room for two graphs under five numbers of shots: each segment of a call is one capture or one launch, and the first number captures again.
void run_eviction(bool streaming) {
  const Windows w(30, 1, 3, 1, 1, same, every);
  finite_cache_entries = 2;
  Owner owner(w, {.chunk = 6, .streaming = streaming});
  finite_cache_entries = 0;
  size_t captured = 0;
  for (size_t shots : {7, 8, 9, 10, 11, 7}) {
    const Bytes target = w.draw(shots, 9);
    const auto captures = owner.decoder->graph_captures(), launches = owner.decoder->graph_launches();
    owner.expect_call(w, target, target, ones(shots), "a full cache of graphs");
    captured = owner.decoder->graph_captures() - captures;
    expect(captured + owner.decoder->graph_launches() - launches == 2 * owner.segments(w, 8), "a segment is captured or launched");
  }
  expect(captured > 0, "a graph that was evicted is captured again");
}

// Each column also reaches the next row, which a later window loads: the published proof is H c = s, and a logical call is the projection of
// the physical one.
void run_chain(bool graphs) {
  constexpr size_t shots = 6;
  const Windows w(12, 1, 3, 1, 1, [](int row, int column) { return row == column || row == column + 1; }, every);
  Owner owner(w, {.chunk = 4, .graphs = graphs, .iterations = 0});
  Bytes target(shots * 12), physical(target.size()), valid = ones(shots);
  for (size_t i = 0; i < target.size(); ++i) target[i] = uint8_t((i * 5) % 7 < 2);
  owner.decoder->batch_decode_flat(target, shots, physical, false, false);
  const Bytes found = syndromes_of(w.h, physical);
  for (size_t i = 0; i < target.size(); ++i) valid[i / 12] &= found[i] == target[i];
  expect(owner.decoder->satisfied() == valid && std::ranges::count(valid, 1) > 0, "the proof of a physical call");
  owner.expect_call(w, target, physical, valid, "the projection of the physical call");
}

// A failure on the way: the decoder decodes as before in the next call.
void run_failures(bool streaming) {
  constexpr size_t chunk = 6, shots = 12, rounds = 40;
  const Windows w(rounds, 1, 5, 2, 1, same, every);
  const Bytes target = w.draw(shots, 11);
  const auto clean = [&](Owner& owner, const std::string& what) { owner.expect_call(w, target, target, ones(shots), what); };
  const Setup setup{.chunk = chunk, .streaming = streaming}, counted{.chunk = chunk, .streaming = streaming, .iterations = 0};
  Bytes output(shots);
  // Copies 2 and 3 use the two pinned halves of the first chunk, copy 6 falls in the second chunk (the other slot when streaming).
  for (size_t at : {2, 3, 6}) {
    Owner owner(w, setup);
    finite_copies = 0, finite_fail_copy_at = at;
    bool raised = false;
    try { owner.decoder->batch_decode_flat(target, shots, output, true, false); } catch (const CudaError& error) { raised = error.code() == cudaErrorUnknown; }
    finite_fail_copy_at = 0;
    expect(raised, "a failed copy raises");
    clean(owner, "a call after a failed copy");
  }
  // A capture that fails at its begin (1), in its body (2) or at its instantiation (3), after one that succeeded: the call starts again
  // without graphs. Every solve is counted, those of the attempt that ended too.
  Owner whole(w, counted);
  clean(whole, "a call that counts its solves");
  expect(whole.solves() > 0, "a call that counts its solves");
  for (int stage : {1, 2, 3}) {
    Owner owner(w, counted);
    finite_capture_attempts = 0, finite_fail_capture = stage, finite_fail_capture_at = 2;
    clean(owner, "a call whose capture fails");
    finite_fail_capture = 0;
    expect(finite_capture_attempts >= 2 && owner.solves() > whole.solves(), "a call whose capture fails counts the solves of both attempts");
    clean(owner, "a call after a failed capture");  // each slot's first chunk may still capture
    const auto captures = owner.decoder->graph_captures(), launches = owner.decoder->graph_launches();
    clean(owner, "a warm call after a failed capture");
    expect(owner.decoder->graph_launches() > launches && owner.decoder->graph_captures() == captures, "a warm call after a failed capture launches graphs");
  }
  // Pinned memory that is refused: the call runs at half the chunk, with the memory of three shots.
  {
    size_t entering = 0;
    for (size_t t = 0; t < w.plan.template_count(); ++t) entering = std::max(entering, w.plan.window_template(t).entering_local_rows.size());
    Owner owner(w, setup);
    finite_fail_stage_reserve = 1;
    clean(owner, "a call after a refusal of pinned memory");
    expect(!finite_fail_stage_reserve && finite_logical_reservation.pinned_stage == 2 * 8 * (chunk / 2) * entering &&
               finite_logical_reservation.device_stage == 8 * (chunk / 2) * entering, "a call after a refusal holds half the chunk");
  }
  // One shot has no smaller chunk: the call is refused and holds nothing.
  Owner owner(w, setup);
  const auto cold = owner.decoder->device_workspace_bytes();
  finite_fail_stage_reserve = 1;
  const auto message = ldpc_test::refusal([&] { owner.decoder->batch_decode_flat(std::span(target).first(rounds), 1, std::span(output).first(1), true, false); });
  expect(message == "CUDA window: cannot fit one shot in free device memory" && !finite_fail_stage_reserve, "one shot without pinned memory: " + message);
  expect(owner.decoder->device_workspace_bytes() == cold && !owner.decoder->pinned_workspace_bytes(), "a refused call holds nothing");
  clean(owner, "a call after a refused one");
}
}  // namespace

int main(int argc, char** argv) {
  return make_run([](bool bounded) {
    run_horizons(bounded);
    for (bool on : {false, true}) {
      run_full_window(on), run_failed_row(0, on), run_failed_row(19, on), run_publication(2, on, true), run_publication(1025, on, false);
      run_segments(on), run_eviction(on), run_failures(on), run_chain(on);
      for (int width : {80, 8}) for (size_t shots : {7, 1}) run_shared_warps(width, shots, on);
    }
  }, argc, argv);
}
