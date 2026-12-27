// The repair decoders on CUDA against the CPU's on the same syndromes and soft inputs: the corrections, whether each meets its
// syndrome, and for a refining LSD the counts of its second stage. A shot alone runs at the width of one shot; a call of more
// runs at the configured width, on fewer solver slots than shots where its budget says so.
#include "cpu_twin.hpp"

#include "ldpc/decoders/core/channel_llr.hpp"
#include "ldpc/decoders/core/gpu/allocation_audit.hpp"
#include "ldpc/decoders/core/gpu/repair_workspace.hpp"
#include "ldpc/decoders/core/gpu/runtime.hpp"
#include "ldpc/decoders/lsd/gpu/lsd_decoder.hpp"
#include "ldpc/decoders/lsd/lsd_decoder.hpp"
#include "ldpc/decoders/osd/gpu/osd_decoder.hpp"
#include "ldpc/decoders/osd/osd_decoder.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace ldpc;
using namespace ldpc_test;

// The kernel that a solve of `rows` rows launches, by the name that the records of its owners give it.
namespace ldpc::gpu {
struct RefineLaunchProbe;
template <> class Pipeline<RefineLaunchProbe> {
 public:
  template <class T> static std::string variant(const LsdDecoderGpu<T>& d, size_t rows) {
    return static_cast<const RepairDecoder<T, true>&>(d).kernel_variant(rows);
  }
};
}  // namespace ldpc::gpu

namespace {

template <class T, bool Local> struct Family {
  using Cpu = std::conditional_t<Local, LsdDecoder<T>, OsdDecoder<T>>;
  using Gpu = std::conditional_t<Local, LsdDecoderGpu<T>, OsdDecoderGpu<T>>;
  using Options = std::conditional_t<Local, LsdOptions<T>, OsdOptions<T>>;
  static constexpr const char* name = Local ? "LSD" : "OSD";
};

// The shots of a call: a syndrome each, and a row of soft inputs each or one row for all.
template <class T> struct Shots {
  int checks, bits;
  size_t count = 0;
  Row syndromes{};
  std::vector<T> llrs{};
  void add(const Row& syndrome, const std::vector<T>& soft) {
    syndromes.insert(syndromes.end(), syndrome.begin(), syndrome.end());
    llrs.insert(llrs.end(), soft.begin(), soft.end());
    ++count;
  }
  bool shared() const { return llrs.size() == size_t(bits); }
  Row syndrome(size_t shot) const { return cut(syndromes, shot, size_t(checks)); }
  std::vector<T> soft(size_t shot) const { return cut(llrs, shared() ? 0 : shot, size_t(bits)); }
};

struct Solved {
  Row corrections, satisfied;
};
template <class Decoder, class T> void solve_one(Decoder& decoder, const Shots<T>& shots, size_t shot, Solved& out) {
  const Row& row = decoder.solve(shots.syndrome(shot), shots.soft(shot));
  out.corrections.insert(out.corrections.end(), row.begin(), row.end());
  out.satisfied.push_back(decoder.last_satisfied());
}
template <class Decoder, class T> Solved solve_each(Decoder& decoder, const Shots<T>& shots) {
  Solved out;
  for (size_t shot = 0; shot < shots.count; ++shot) solve_one(decoder, shots, shot, out);
  return out;
}
void expect_same(const Solved& found, const Solved& want, const std::string& tag) {
  const size_t shots = want.satisfied.size(), bits = want.corrections.size() / std::max(shots, size_t{1});
  require(found.corrections.size() == want.corrections.size() && found.satisfied.size() == shots, tag + ": size");
  for (size_t shot = 0; shot < shots; ++shot) {
    ++checks_run;
    const auto row = std::span(want.corrections).subspan(shot * bits, bits);
    if (found.satisfied[shot] != want.satisfied[shot] || !std::ranges::equal(row, std::span(found.corrections).subspan(shot * bits, bits)))
      fail(text(tag, ", shot ", shot, " of ", shots, ", satisfied ", int(found.satisfied[shot]), " and ", int(want.satisfied[shot])));
  }
}

// A call on the device. The output holds 7 and the flags 9 before it, which a shot that is not active keeps.
template <class T> class DeviceCall {
 public:
  gpu::Stream stream;

  // `queued`: the active shots as a list, from the last to the first, so that no place in it is the number of its shot.
  void load(const Shots<T>& shots, const Row& active = {}, bool queued = false) {
    count_ = shots.count, bits_ = size_t(shots.bits), stride_ = shots.shared() ? 0 : bits_;
    masked_ = !active.empty(), queued_ = queued;
    const Row sevens(count_ * bits_, 7), nines(count_, 9);
    syndromes_.upload(shots.syndromes.data(), shots.syndromes.size(), stream);
    llrs_.upload(shots.llrs.data(), shots.llrs.size(), stream);
    output_.upload(sevens.data(), sevens.size(), stream);
    flags_.upload(nines.data(), nines.size(), stream);
    if (masked_) active_.upload(active.data(), active.size(), stream);
    std::vector<unsigned> ids;
    for (size_t shot = count_; queued && shot-- > 0;)
      if (active[shot]) ids.push_back(unsigned(shot));
    const unsigned length = unsigned(ids.size());
    if (queued) {
      ids_.reserve(count_), cursor_.reserve(1);
      ids_.upload(ids.data(), ids.size(), stream);
      length_.upload(&length, 1, stream);
    }
    stream.synchronize();
  }
  template <class Gpu> void enqueue(Gpu& decoder, size_t count) {
    decoder.solve_device(syndromes_.data(), llrs_.data(), output_.data(), flags_.data(), count, stride_, static_cast<cudaStream_t>(stream),
                         masked_ ? active_.data() : nullptr,
                         queued_ && count == count_ ? gpu::ActiveShots{ids_.data(), length_.data(), cursor_.data()} : gpu::ActiveShots{});
  }
  Solved read() {
    Solved out{Row(count_ * bits_), Row(count_)};
    output_.download(out.corrections.data(), out.corrections.size(), stream);
    flags_.download(out.satisfied.data(), out.satisfied.size(), stream);
    stream.synchronize();
    return out;
  }
  template <class Gpu> Solved operator()(Gpu& decoder, const Shots<T>& shots, const Row& active = {}) {
    load(shots, active);
    enqueue(decoder, shots.count);
    return read();
  }

 private:
  gpu::Buffer<std::uint8_t> syndromes_, output_, flags_, active_;
  gpu::Buffer<T> llrs_;
  gpu::Buffer<unsigned> ids_, length_, cursor_;
  size_t count_ = 0, bits_ = 0, stride_ = 0;
  bool masked_ = false, queued_ = false;
};
// The CPU's answers for the active shots, and what the others keep.
template <class T, class Cpu> Solved solve_active(Cpu& cpu, const Shots<T>& shots, const Row& active) {
  Solved out;
  for (size_t shot = 0; shot < shots.count; ++shot) {
    if (active[shot]) {
      solve_one(cpu, shots, shot, out);
    } else {
      out.corrections.insert(out.corrections.end(), size_t(shots.bits), 7);
      out.satisfied.push_back(9);
    }
  }
  return out;
}

// Each shot alone and all in one call give what the CPU does, which is returned.
template <class T, class Cpu, class Gpu> Solved expect_solves(Cpu& cpu, Gpu& device, const Shots<T>& shots, const std::string& tag) {
  Solved want = solve_each(cpu, shots);
  expect_same(solve_each(device, shots), want, tag + " alone");
  expect_same(DeviceCall<T>()(device, shots), want, tag + " in a call");
  return want;
}
template <class T> Solved expect_lsd(const PCM& h, const LsdOptions<T>& options, const GpuOptions& execution, const Shots<T>& shots, const std::string& tag) {
  LsdDecoder<T> cpu(h, options);
  LsdDecoderGpu<T> device(h, options, execution);
  return expect_solves(cpu, device, shots, tag);
}
GpuOptions threads_of(int threads, size_t chunk = 0) {
  GpuOptions out;
  out.cooperative_threads = threads;
  if (chunk) out.chunk_shots = chunk;
  return out;
}
// The budget of `slots` solver slots, which share a counter.
template <class Gpu> size_t budget_of(const Gpu& decoder, size_t slots) { return slots * decoder.worker_slot_bytes() + sizeof(unsigned); }

// Each entry is set with a probability of `percent`.
PCM drawn_matrix(std::mt19937& rng, int checks, int bits, unsigned percent) {
  return pcm_where(checks, bits, [&](int, int) { return rng() % 100 < percent; });
}
// Column b holds the checks b and b + 1 of a ring of `ring`; further checks are empty.
PCM ring_matrix(int checks, int bits, int ring) {
  return pcm_where(checks, bits, [&](int check, int bit) { return bit % ring == check || (bit + 1) % ring == check; });
}
// Small whole soft inputs from `low` on, which tie, and syndromes of errors on one bit in `rare`.
template <class T> Shots<T> tied_shots(std::mt19937& rng, const PCM& h, size_t count, unsigned rare, int low = -4) {
  Shots<T> out{h.check_count, h.bit_count};
  for (size_t shot = 0; shot < count; ++shot) {
    std::vector<T> soft(size_t(h.bit_count));
    Row error(soft.size());
    for (size_t bit = 0; bit < soft.size(); ++bit) {
      soft[bit] = T(int(rng() % 9) + low);
      error[bit] = rng() % rare == 0;
    }
    out.add(syndrome_of(h, error), soft);
  }
  return out;
}
// Prior weights of random probabilities, thousandths up to `most`.
template <class T> std::vector<T> drawn_probabilities(std::mt19937& rng, int bits, unsigned most) {
  std::vector<T> out(static_cast<size_t>(bits));
  for (auto& p : out) p = T(0.001 * double(1 + rng() % most));
  return out;
}
using Weights = std::vector<std::int64_t>;
template <class T> std::shared_ptr<const Weights> weights_of(const std::vector<T>& probabilities) {
  return std::make_shared<const Weights>(channel_detail::fixed_prior_weights_from_probs(std::span<const T>(probabilities)));
}

// Random matrices, some without checks or bits: each growth step and turn of LSD's ties, and OSD.
template <class T> void run_payloads() {
  std::mt19937 rng(82972);
  for (int fixture = 0; fixture < 45; ++fixture) {
    const int m = fixture < 10 ? fixture % 5 : 1 + int(rng() % 70), n = fixture < 10 ? fixture % 7 : 1 + int(rng() % 110);
    const PCM h = drawn_matrix(rng, m, n, fixture % 3 ? 8 : 45);
    OsdDecoder<T> cpu(h);
    OsdDecoderGpu<T> device(h);
    for (int budget : {1, 2, 5}) for (int shift : {0, -3, 7}) {
      LsdOptions<T> options;
      options.bits_per_step = budget;
      options.candidate_tie_shift = shift;
      auto shots = tied_shots<T>(rng, h, 8, 5);
      std::fill_n(shots.syndromes.begin(), m, 0);
      for (int check = 0; check < m; ++check) at(shots.syndromes, 7 * m + check) = rng() % 2;
      const auto tag = text("fixture ", fixture, ", ", m, " x ", n);
      expect_lsd(h, options, {}, shots, text(tag, ", budget ", budget, ", shift ", shift, ": LSD"));
      expect_solves(cpu, device, shots, tag + ": OSD");
    }
  }
}

// Every entry of a decoder with a channel: batches in chunks, logical rows over matrices that grow, shrink and fit again, and
// a call with a mask.
template <class T, bool Local> void run_routes() {
  using F = Family<T, Local>;
  const PCM h(4, 7, {0, 3, 6, 9, 12}, {0, 1, 3, 1, 2, 4, 2, 3, 5, 0, 4, 6});
  typename F::Cpu cpu(h);
  typename F::Gpu device(h, {}, threads_of(GpuOptions{}.cooperative_threads, 3));
  std::vector<T> llrs;
  for (int bit = 0; bit < 7; ++bit) llrs.push_back(T(bit % 4 - 2));
  cpu.set_channel_llrs(llrs), device.set_channel_llrs(llrs);
  Shots<T> shots{4, 7};
  Rows syndromes;
  Row active;
  for (int shot = 0; shot < 19; ++shot) {
    Row error(7);
    std::vector<T> soft(7);
    for (int bit = 0; bit < 7; ++bit) at(error, bit) = (bit + shot) % 5 == 0, at(soft, bit) = T((bit + shot) % 7 - 3);
    syndromes.push_back(syndrome_of(h, error));
    shots.add(syndromes.back(), soft);
    active.push_back(shot % 3 != 0);
  }
  const auto each = [&](auto&& decode) {
    Rows out;
    for (const Row& syndrome : syndromes) out.push_back(decode(syndrome));
    return out;
  };
  const std::string name = F::name;
  Rows batch;
  device.batch_decode(syndromes, batch);
  expect(batch == each([&](const Row& s) { return cpu.decode(s); }), name + ": batch");
  const PCM logical(3, 7, {0, 2, 4, 6}, {0, 2, 1, 4, 3, 6});
  for (const PCM& next : {logical, PCM(4, 7, {0, 3, 5, 7, 9}, {0, 1, 2, 1, 4, 3, 6, 0, 5}), PCM(1, 7, {0, 1}, {2}), logical}) {
    cpu.set_logical_observables(next), device.set_logical_observables(next);
    const Rows want = each([&](const Row& s) { return cpu.decode_logical(s); });
    expect(each([&](const Row& s) { return device.decode_logical(s); }) == want, text(name, ": ", next.check_count, " logical rows"));
    device.batch_decode_logical(syndromes, batch);
    expect(batch == want, text(name, ": batch of ", next.check_count, " logical rows"));
  }
  expect_same(DeviceCall<T>()(device, shots, active), solve_active(cpu, shots, active), name + ": masked call");
  device.batch_decode({}, batch);
  expect(batch.empty(), name + ": empty batch");
}

// LSD's frontiers over chains whose last warp is partly filled, of columns that many seeds share: a bucket can end inside a
// ballot, and growth keeps the whole frontier. The CPU's search of a small cluster's coset is refused by name.
template <class T> void run_frontiers(bool quick) {
  for (int window : {-1, 1, 30, 31}) {
    LsdOptions<T> options;
    options.small_cluster_enum_max_bits = window;
    expect_refusal([&] { LsdDecoderGpu<T> decoder(PCM(1, 1, {0, 1}, {0}), options); }, "small_cluster_enum_max_bits");
  }
  std::mt19937 rng(41072);
  for (int n : quick ? std::vector<int>{33, 65, 257} : std::vector<int>{31, 33, 65, 129, 257, 1025}) {
    constexpr int m = 17;
    const PCM h = pcm_where(m, n, [&](int check, int bit) { return bit % m == check || (bit + 1) % m == check || rng() % 13 == 0; });
    for (int threads : quick ? std::vector<int>{32, 96} : std::vector<int>{32, 64, 96, 128, 256})
      for (int budget : quick ? std::vector<int>{1, 5, 33} : std::vector<int>{1, 2, 5, 33}) {
        LsdOptions<T> options;
        options.bits_per_step = budget;
        options.candidate_tie_shift = -7;
        Shots<T> shots{m, n};
        for (int bit = 0; bit < n; ++bit) shots.llrs.push_back(T((bit * 13) % 7 - 3));
        // One owner meets the empty target, then sparser and sparser ones.
        for (unsigned shot = 0; shot < (quick ? 3U : 5U); ++shot, ++shots.count) {
          Row error(static_cast<size_t>(n));
          for (auto& bit : error) bit = shot && rng() % (shot + 1) == 0;
          const Row syndrome = syndrome_of(h, error);
          shots.syndromes.insert(shots.syndromes.end(), syndrome.begin(), syndrome.end());
        }
        expect_lsd(h, options, threads_of(threads, 3), shots, text("frontiers of ", n, " bits, ", threads, " threads, budget ", budget));
      }
  }
}

// Column 0 joins 257 clusters, over more rows than a block has threads; so does the compact form of a small neighbourhood.
template <class T> void run_wide_growth(bool bounded) {
  constexpr int m = 257, n = 67;
  std::vector<std::vector<int>> rows;
  for (int r = 0; r < m; ++r) rows.push_back({0, 1 + r % (n - 1)});
  LsdOptions<T> options;
  options.bits_per_step = 2;
  Shots<T> shots{m, n, 2, Row(2 * m, 1), std::vector<T>(n, T(1))};
  shots.llrs[0] = T(-1);
  shots.syndromes.back() = 0;
  for (int columns : {0, n}) for (int threads : columns || bounded ? std::vector<int>{128} : std::vector<int>{32, 96, 128, 256}) {
    auto execution = threads_of(threads);
    execution.lsd_local_columns = columns;
    expect_lsd(pcm_from_rows(n, rows), options, execution, shots, text("257 clusters, ", threads, " threads, compact ", columns));
  }
}

// The orders of a sort of one tile, and of one entry more or less.
template <class T> void run_small_sorts() {
  for (int n : {1, 7, 31, 32, 33, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025}) {
    const PCM h = ring_matrix(7, n, 7);
    Shots<T> shots{7, n};
    for (int shot = 0; shot < 4; ++shot) {
      Row error;
      std::vector<T> soft;
      for (int bit = 0; bit < n; ++bit) error.push_back((bit + shot) % 11 == 0), soft.push_back(shot ? T((bit + shot) % 9 - 4) : T(0));
      shots.add(syndrome_of(h, error), soft);
    }
    for (int growth : {2, 5}) for (int shift : {0, -3}) {
      LsdOptions<T> options;
      options.bits_per_step = growth;
      options.candidate_tie_shift = shift;
      expect_lsd(h, options, threads_of(128), shots, text("sort of ", n, ", growth ", growth, ", shift ", shift));
    }
  }
}

// 20,000 columns, beyond the largest tile of the sort, at each block width: scratch in global memory, growth by several bits,
// and a solve without a correction, which scans every column (`bounded`: fewer).
template <class T> void run_large(bool bounded) {
  const auto matrix = [](int bits, bool empty_check) {
    const PCM h(2, bits, {0, 2, 4}, {0, bits - 1, 1, bits - 1});
    return empty_check ? with_empty_check(h) : h;
  };
  const PCM h = matrix(20000, false), impossible = matrix(bounded ? 2049 : 20000, true);
  const auto twice = [](const PCM& pcm, const Row& syndrome) {
    Shots<T> out{pcm.check_count, pcm.bit_count, 2, repeated(syndrome, 2), std::vector<T>(size_t(pcm.bit_count), T(1))};
    out.llrs[0] = T(-2);
    return out;
  };
  const auto shots = twice(h, {1, 0}), never = twice(impossible, {1, 0, 1});
  OsdDecoder<T> osd(h);
  LsdOptions<T> sorted;
  sorted.bits_per_step = 2;
  for (int threads : {32, 96, 128, 1024}) {
    const auto execution = threads_of(threads);
    const auto tag = text("20,000 columns, ", threads, " threads: ");
    OsdDecoderGpu<T> device(h, {}, execution);
    expect_solves(osd, device, shots, tag + "OSD");
    expect_lsd<T>(h, {}, execution, shots, tag + "LSD");
    expect_lsd(h, sorted, execution, shots, tag + "sorted LSD");
    expect(expect_lsd<T>(impossible, {}, execution, never, tag + "no correction").satisfied == Row(2), tag + "satisfied without a correction");
  }
}

// A solve launches one kernel at each size of the sort, and the compact form a second for the shots that overflow it.
template <class T> void run_dispatch() {
  const std::pair<int, int> shapes[] = {{17, 511}, {17, 512}, {17, 513}, {17, 3456}, {17, 3712}, {17, 4096}, {17, 5120}, {17, 5504},
                                        {17, 6144}, {7, 1025}, {129, 2049}, {900, 2049}, {1500, 2049}, {65, 8193}};
  for (const auto& [m, n] : shapes) for (bool local : {false, true}) {
    if (local && (m != 17 || n != 513)) continue;
    const PCM h(m, n, std::vector<int>(size_t(m) + 1, 0), {});
    LsdOptions<T> options;
    options.bits_per_step = 2;
    auto execution = threads_of(128, 2);
    if (local) execution.lsd_local_columns = execution.lsd_local_rows = 1, execution.lsd_overflow_slots = 1;
    else execution.repair_workspace_budget_bytes = budget_of(LsdDecoderGpu<T>(h, options, execution), 1);
    LsdDecoderGpu<T> device(h, options, execution);
    Shots<T> shots{m, n, 2, Row(size_t(m) * 2), std::vector<T>(size_t(n), T(1))};
    if (local) at(shots.syndromes, 0) = at(shots.syndromes, 1) = at(shots.syndromes, m) = at(shots.syndromes, m + 1) = 1;
    DeviceCall<T> call;
    call.load(shots);
    for (size_t count : {1, 2}) {
      call.enqueue(device, count);
      call.stream.synchronize();
      const Capture capture(call.stream, [&] { call.enqueue(device, count); });
      expect_equal(capture.kernels(), local && count > 1 ? 2 : 1, text(m, " x ", n, ", ", count, " shots, compact ", local, ": kernels"));
    }
  }
}

// More shots than solver slots, as many as the device holds or `cap`, over one captured call whose masks and shots change:
// a slot that is used again keeps the shots' numbers and leaves the masked rows, also where every first shot is masked. The
// scratch stays within its budget. `queued`: the active shots come as a list. `solvable`: every syndrome has a correction.
template <class T, bool Local> void run_resident(int bits, size_t cap = 0, bool queued = false, int growth = 1, bool solvable = false) {
  using F = Family<T, Local>;
  constexpr int m = 17;
  const PCM h = ring_matrix(m, bits, 16);
  typename F::Options options;
  if constexpr (Local) options.bits_per_step = growth, options.candidate_tie_shift = growth == 1 ? 0 : -7;
  auto execution = threads_of(128, 65535);
  const auto tag = text(F::name, " of ", bits, " bits, ", cap, " slots, queued ", queued);
  if (cap) {
    const typename F::Gpu probe(h, options, execution);
    execution.repair_workspace_budget_bytes = budget_of(probe, 1) - 1;
    expect_refusal([&] { typename F::Gpu decoder(h, options, execution); }, "repair_workspace_budget_bytes", tag);
    execution.repair_workspace_budget_bytes = budget_of(probe, cap);
  }
  typename F::Gpu device(h, options, execution);
  typename F::Cpu cpu(h, options);
  const size_t slots = device.worker_slot_limit(), count = slots + (solvable ? 3 : 19);
  require(slots && count <= execution.chunk_shots, tag + ": the slots are no fewer than the shots");
  if (cap) expect(slots == cap && std::string(device.worker_limit_reason()) == "workspace_budget", tag + ": slot limit");
  DeviceCall<T> call;
  const auto load = [&](int turn) {
    Shots<T> shots{m, bits};
    Row active;
    for (size_t shot = 0; shot < count; ++shot) {
      const size_t s = shot + size_t(turn);
      active.push_back(turn == 0 ? shot % 3 != 0 : turn == 1 ? shot >= slots && shot % 2 : turn == 2 ? true : turn == 3 ? false : shot == count - 1);
      Row syndrome(m);
      std::vector<T> soft;
      for (size_t r = 0; r < m && s % 5; ++r) syndrome[r] = solvable ? r == s % 16 || r == (s % 16 + 1) % 16 : (shot * 13 + r * 7 + size_t(turn)) % 11 < 3;
      for (size_t bit = 0; bit < size_t(bits); ++bit) soft.push_back(T(int((s + bit * 13) % 9) - 4));
      shots.add(syndrome, soft);
    }
    call.load(shots, active, queued);
    return solve_active(cpu, shots, active);
  };
  (void)load(0);
  call.enqueue(device, 1);
  call.stream.synchronize();
  const size_t slot = device.device_workspace_bytes(), whole = slot * slots + sizeof(unsigned);
  call.enqueue(device, count);
  call.stream.synchronize();
  expect_equal(device.device_workspace_bytes(), whole, tag + ": scratch");
  if constexpr (Local) {
    // Coefficients by pivot with one map of the columns; float32 at one bit a step keeps a cache of four keys and a short sort.
    const size_t n = size_t(bits), words = (m + 63) / 64, cache = std::is_same_v<T, float> && growth == 1 ? 8 * (4 * m + 2048) : 0;
    const size_t shared = 8 * (4 * m * words) + 4 * (2 * n + m * size_t(growth) + m) + m + cache, global = shared + 8 * (3 * words) + 4 * (8 * m + n);
    expect(slot == shared || (bits > 513 && slot == global), text(tag, ": a slot of ", slot, " bytes, not ", shared, " or ", global));
  }
  Capture replay(call.stream, [&] { call.enqueue(device, count); });
  for (int turn = 0; turn < 5; ++turn) {
    const Solved want = load(turn);
    replay.launch();
    expect_same(call.read(), want, text(tag, ", turn ", turn));
    call.enqueue(device, 1);
    call.stream.synchronize();
    expect(device.device_workspace_bytes() == whole && whole <= device.workspace_budget_bytes(), tag + ": scratch after a replay");
  }
}

// LSD in compact form: two slots that hold the coefficients of a few rows and columns, and dense ones for the shots that need more.
// One captured call replays other shots and masks within its budget; at a slot a shot and one warp a call takes no counter.
// `queued`: the active shots come as a list, and two lit checks without bits overflow an arena of one row. `wide`: that many bits.
template <class T> void run_compact(bool bounded, bool queued = false, int wide = 0) {
  constexpr size_t count = 19;
  std::mt19937 rng(61329);
  int turn = 0;
  for (int m : bounded ? std::vector<int>{7} : std::vector<int>{2, 3, 7, 31, 65}) for (int shape : {0, 1, 2, 3}) {
    if (queued ? shape != 2 : shape == 3 && m != 65) continue;
    const int n = wide ? wide : shape == 3 ? 12001 : shape == 0 ? m + 1 : 2 * m + 3;
    const PCM h = pcm_where(m, n, [&](int r, int b) {
      return shape == 0 ? b == r || b == (r + 1) % m : shape == 1 ? rng() % 100 < 12 : shape == 2 ? r > 1 && r % 7 && rng() % 100 < 40 : b == r || b == r + m;
    });
    for (int rows : {0, 1, std::min(64, m), m}) for (int columns : {1, 3, std::min(64, n), n}) for (size_t overflow : {1, 3}) {
      if (queued && rows * columns != 1) continue;
      LsdOptions<T> options;
      options.bits_per_step = std::array{1, 2, 5}[size_t(turn % 3)], options.candidate_tie_shift = std::array{0, -3, 7}[size_t(turn / 3 % 3)];
      const auto tag = text("compact LSD of ", m, " x ", n, ", shape ", shape, ", ", rows, " rows, ", columns, " columns, overflow ", overflow, ", turn ", turn);
      auto execution = threads_of(turn++ % 2 || queued ? 128 : 32, count);
      const size_t dense = LsdDecoderGpu<T>(h, options, execution).worker_slot_bytes();
      execution.lsd_local_rows = size_t(rows), execution.lsd_local_columns = size_t(columns), execution.lsd_overflow_slots = overflow;
      LsdDecoderGpu<T> roomy(h, options, execution);
      execution.repair_workspace_budget_bytes = 2 * roomy.worker_slot_bytes() + overflow * dense + (count + 4) * sizeof(unsigned);
      LsdDecoderGpu<T> device(h, options, execution);
      LsdDecoder<T> cpu(h, options);
      expect(device.worker_slot_limit() == 2 && roomy.worker_slot_limit() >= count, tag + ": slots");
      DeviceCall<T> call;
      Shots<T> shots{m, n};
      const auto load = [&](int replay) {
        shots = {m, n};
        Row active;
        for (size_t shot = 0; shot < count; ++shot) {
          active.push_back(replay == 0 ? 0 : replay == 1 ? 1 : (shot + size_t(replay)) % 3 != 0);
          Row syndrome = replay == 2 ? Row(size_t(m)) : random_row(rng, size_t(m));
          if (queued && replay != 2) syndrome[0] = syndrome[1] = 1;
          shots.add(syndrome, random_priors<T>(rng, n, 5, 2, 1));
        }
        call.load(shots, active, queued);
        return solve_active(cpu, shots, active);
      };
      (void)load(1);
      call.enqueue(device, count);
      call.stream.synchronize();
      Capture capture(call.stream, [&] { call.enqueue(device, count); });
      for (int replay = 0; replay < 5; ++replay) {
        const Solved want = load(replay);
        capture.launch();
        expect_same(call.read(), want, text(tag, ", replay ", replay));
        if (replay == 1) {
          call.load(shots);
          call.enqueue(roomy, count);
          expect_same(call.read(), want, tag + ", a slot a shot");
        }
      }
      expect(device.device_workspace_bytes() <= execution.repair_workspace_budget_bytes, tag + ": scratch");
      Solved alone, want;
      solve_one(device, shots, 0, alone), solve_one(cpu, shots, 0, want);
      expect_same(alone, want, tag + ", alone");
    }
  }
}

// Slots that grow within the free memory of the card. `from_card`: the budget is a quarter of the card, and else 512 MiB, beside a
// headroom that leaves a few MiB, so that fewer slots come than the budget holds. A warm call and a capture neither ask for the
// free memory nor allocate, and a budget that is named asks for it never.
template <class T, bool Local> void run_growth(bool bounded, bool from_card, bool compact = false) {
  using F = Family<T, Local>;
  const int m = from_card ? 1024 : 512, n = from_card ? 4096 : 1024;
  const PCM h = pcm_where(m, n, [&](int check, int bit) { return bit % m == check && bit < 3 * m; });
  Shots<T> shots{m, n};
  shots.llrs.assign(size_t(n), T(1));
  for (; shots.count < size_t(bounded ? 257 : m + 1); ++shots.count) {
    Row syndrome(size_t(m), 0);
    syndrome[shots.count % size_t(m)] = shots.count % 3 != 0;
    shots.syndromes.insert(shots.syndromes.end(), syndrome.begin(), syndrome.end());
  }
  typename F::Cpu cpu(h);
  const Solved want = solve_each(cpu, shots);
  const auto tag = text(F::name, from_card ? " at the budget of the card" : " beside a headroom", ", compact ", compact);
  DeviceCall<T> call;
  const auto run = [&](typename F::Gpu& device, size_t count) {
    call.load(shots);
    call.enqueue(device, count);
    Solved first = want;
    std::fill(first.corrections.begin() + std::ptrdiff_t(count * size_t(n)), first.corrections.end(), 7);
    std::fill(first.satisfied.begin() + std::ptrdiff_t(count), first.satisfied.end(), 9);
    expect_same(call.read(), first, text(tag, ", ", count, " shots"));
  };
  auto execution = threads_of(128, 1025);
  if (compact) execution.lsd_local_columns = execution.lsd_local_rows = 32, execution.lsd_overflow_slots = 2;
  execution.repair_workspace_budget_bytes = gpu::kRepairBudgetFloor;
  typename F::Gpu named(h, {}, execution);
  run(named, 1);
  size_t free = 0, total = 0;
  gpu::check(cudaMemGetInfo(&free, &total), "free memory");
  if (from_card) execution.repair_workspace_budget_bytes = gpu::kRepairBudgetFromDevice;
  else execution.repair_device_headroom_bytes = free - size_t(compact ? 3 : 8) * 1024 * 1024;
  typename F::Gpu device(h, {}, execution);
  for (size_t count : {size_t(1), shots.count, size_t(7), shots.count}) run(device, count);
  const auto queries = device.headroom_query_count();
  expect(queries >= 1 && named.headroom_query_count() == 0, tag + ": questions for the free memory");
  if (from_card) {
    expect(named.workspace_budget_bytes() == gpu::kRepairBudgetFloor && device.workspace_budget_bytes() == std::max(gpu::kRepairBudgetFloor, total / 4), tag);
    expect(device.worker_slot_limit() >= named.worker_slot_limit(), tag + ": slots");
    run(named, shots.count);
  } else {
    expect(device.worker_slot_limit() < named.worker_slot_limit() && std::string(device.worker_limit_reason()) == "device_headroom", tag + ": slots");
    expect(device.last_growth_peak_bytes() + execution.repair_device_headroom_bytes <= device.last_admission_free_bytes(), tag + ": the growth stays below the headroom");
  }
  {
    const gpu::AllocationAudit audit;
    run(device, shots.count);
    expect_equal(audit.allocations, decltype(audit.allocations){}, tag + ": allocations of a warm call");
  }
  Capture capture(call.stream, [&] { call.enqueue(device, shots.count); });
  call.load(shots);
  capture.launch();
  expect_same(call.read(), want, tag + ", captured");
  expect_equal(device.headroom_query_count(), queries, tag + ": questions of warm calls");
  if (from_card) return;
  execution.repair_device_headroom_bytes = std::numeric_limits<size_t>::max();
  typename F::Gpu starved(h, {}, execution);
  expect_refusal([&] { call.enqueue(starved, shots.count); }, "repair_device_headroom_bytes", tag);
}

// A matrix without checks or without bits, all shots but the last masked, over a captured call.
template <class T, bool Local> void run_empty() {
  const std::pair<int, int> shapes[] = {{0, 0}, {0, 3}, {3, 0}};
  for (const auto& [m, n] : shapes) {
    typename Family<T, Local>::Gpu device(PCM(m, n, std::vector<int>(size_t(m) + 1, 0), {}), {}, threads_of(GpuOptions{}.cooperative_threads, 65535));
    const auto tag = text(Family<T, Local>::name, " of ", m, " x ", n);
    if (Local && !m && !n) expect_equal(device.worker_slot_bytes(), size_t{0}, tag + ": slot");
    const size_t count = device.worker_slot_limit() + 3;
    Shots<T> shots{m, n, count, Row(count * size_t(m)), std::vector<T>(size_t(n), T(1))};
    if (m) shots.syndromes.back() = 1;
    Row active(count);
    active.back() = 1;
    Solved want{Row(count * size_t(n), 7), Row(count, 9)};
    std::fill(want.corrections.end() - n, want.corrections.end(), 0);
    want.satisfied.back() = m == 0;
    DeviceCall<T> call;
    expect_same(call(device, shots, active), want, tag);
    Capture replay(call.stream, [&] { call.enqueue(device, count); });
    for (int turn = 0; turn < 2; ++turn) {
      call.load(shots, active);
      replay.launch();
      expect_same(call.read(), want, tag + ", replayed");
    }
  }
}

// A matrix of no observables gives no logical output, as on the CPU.
template <class T, bool Local> void run_no_observables() {
  typename Family<T, Local>::Gpu decoder(PCM(1, 1, {0, 1}, {0}));
  decoder.set_channel_llrs({T(1)});
  decoder.set_logical_observables(PCM(0, 1, {0}, {}));
  expect(!decoder.has_logical_observables() && !refusal([&] { (void)decoder.decode_logical({1}); }).empty(), "no observables");
}

// The plan of the slots: one a shot needs no counter, fewer share one, and sizes that overflow are refused.
void run_workspace_plan() {
  using gpu::RepairWorkspacePlan;
  const auto exact = RepairWorkspacePlan::make(1, 1, 1, 3, 3, 39), fewer = RepairWorkspacePlan::make(1, 1, 1, 3, 3, 38), empty = RepairWorkspacePlan::make(0, 0, 0, 1, 1, 0);
  expect(exact.slots == 3 && exact.slot_bytes == 13 && !exact.byte_limited, "a slot a shot");
  expect(fewer.slots == 2 && fewer.byte_limited, "a budget of one byte less");
  expect(empty.slots == 1 && empty.slot_bytes == 0, "an empty slot");
  constexpr size_t most = std::numeric_limits<size_t>::max();
  for (int field = 0; field < 3; ++field) {
    const auto size = [&](int which) { return field == which ? most : size_t{1}; };
    bool refused = false;
    try {
      (void)RepairWorkspacePlan::make(size(0), size(1), size(2), 1, 1, most);
    } catch (const std::overflow_error&) {
      refused = true;
    }
    expect(refused, text("size ", field, " overflows"));
  }
}

// The keys of the radix sort order numbers as the CPU's comparison does, infinities, zeros, NaNs and subnormals too, and
// break ties by rank.
template <class T> void run_key_order() {
  using namespace lsd_detail;
  using Limits = std::numeric_limits<T>;
  std::vector<T> values{T(0), -T(0), T(1), T(-1), Limits::infinity(), -Limits::infinity(), Limits::quiet_NaN(), Limits::signaling_NaN(), Limits::denorm_min(), -Limits::denorm_min()};
  std::mt19937_64 random(67119);
  for (int i = 0; i < 256; ++i) {
    const auto bits = static_cast<KeyBits<T>>(random());
    std::memcpy(&values.emplace_back(), &bits, sizeof(T));
  }
  const std::pair<unsigned, unsigned> ranks[] = {{0U, 0U}, {0U, 31U}, {31U, 0U}, {~0U, 31U}};
  for (T a : values) for (T b : values) {
    const bool before = key_cheaper(a, b);
    expect((key_bits(a) < key_bits(b)) == before, "the order of two keys");
    if constexpr (std::is_same_v<T, float>)
      for (const auto& [x, y] : ranks) expect((key_image(a, x) < key_image(b, y)) == (before || (!key_cheaper(b, a) && x < y)), "the order of two keys with ranks");
  }
}

// OSD of matrices whose rows span a few words of a wide row, with rows that repeat or add up, rows over the whole width, and an
// empty one, so that an elimination widens a row's window or empties the row.
struct Shape {
  int m, n, band, weight;  // `weight` bits of a row in a band of `band`, or, where that is 0, a row of `weight` per cent
  size_t shots;
  std::vector<int> refinements{};
};
PCM banded_matrix(std::mt19937& rng, const Shape& shape, bool empty_row) {
  if (!shape.band) return drawn_matrix(rng, shape.m, shape.n, unsigned(shape.weight));
  std::vector<std::vector<int>> rows(size_t(shape.m));
  for (int r = 0; r < shape.m; ++r) {
    auto& row = at(rows, r);
    const int kind = r % 16;
    if (empty_row && r == 3) continue;
    if (kind == 7) {
      row = at(rows, r - 1);
    } else if (kind == 11) {
      std::ranges::set_symmetric_difference(at(rows, r - 1), at(rows, r - 2), std::back_inserter(row));
    } else {
      const int first = kind == 13 ? 0 : int(std::int64_t(r) * (shape.n - shape.band) / (shape.m - 1)), span = kind == 13 ? shape.n : shape.band;
      while (int(row.size()) < shape.weight) {
        const int bit = first + int(rng() % unsigned(span));
        if (std::ranges::find(row, bit) == row.end()) row.push_back(bit);
      }
      std::ranges::sort(row);
    }
  }
  return pcm_from_rows(shape.n, rows);
}
// Soft inputs that tie on odd shots, with zeros of both signs. A shot asks for nothing (every eighth), for the syndrome of one
// to six bits, or, where `arbitrary` says so, for a random syndrome of its first 400 checks.
template <class T, class Arbitrary> Shots<T> banded_shots(std::mt19937& rng, const PCM& h, size_t count, Arbitrary&& arbitrary) {
  Shots<T> out{h.check_count, h.bit_count};
  for (size_t shot = 0; shot < count; ++shot) {
    std::vector<T> soft(static_cast<size_t>(h.bit_count));
    for (size_t bit = 0; bit < soft.size(); ++bit) {
      soft[bit] = shot % 2 ? T(int(rng() % 9) - 4) : T(int(rng() % 2001) - 1000) / T(16);
      if (bit % 2 && soft[bit] == T(0)) soft[bit] = -T(0);
    }
    Row syndrome(size_t(h.check_count)), error(soft.size());
    if (arbitrary(shot)) {
      for (size_t r = 0; r < std::min(syndrome.size(), size_t{400}); ++r) syndrome[r] = rng() % 2;
    } else if (shot % 8) {
      for (unsigned flips = 1 + unsigned(rng() % 6); flips--;) error[rng() % error.size()] ^= 1;
      syndrome = syndrome_of(h, error);
    }
    out.add(syndrome, soft);
  }
  return out;
}
// Each shot alone, and two calls at each block width and number of slots, the second of which starts from the rows that the
// first has left. `weights`: of a refinement.
template <class T> Solved expect_osd(const PCM& h, const OsdOptions<T>& options, const Weights* weights, const Shots<T>& shots, const std::vector<size_t>& slots, bool bounded, const std::string& tag) {
  OsdDecoder<T> cpu(h, options);
  if (weights) cpu.set_osd_refine_priors(std::make_shared<const Weights>(*weights));
  const Solved want = solve_each(cpu, shots);
  const auto device_of = [&](const GpuOptions& execution) {
    OsdDecoderGpu<T> device(h, options, execution);
    if (weights) device.set_refine_priors(*weights, {});
    return device;
  };
  auto alone = device_of({});
  expect_same(solve_each(alone, shots), want, tag + ", alone");
  if (!weights) expect_equal(alone.worker_slot_bytes(), 8 * (size_t(h.check_count) + 1) * ((size_t(h.bit_count) + 63) / 64) + 18 * size_t(h.check_count), tag + ": slot");
  DeviceCall<T> call;
  for (int threads : bounded ? std::vector<int>{32, 256} : std::vector<int>{32, 96, 256, 1024}) for (size_t cap : slots) {
    auto execution = threads_of(threads, 65535);
    if (cap) execution.repair_workspace_budget_bytes = budget_of(OsdDecoderGpu<T>(h, options, execution), cap);
    auto device = device_of(execution);
    const auto name = text(tag, ", ", threads, " threads, ", cap, " slots");
    if (cap && !weights) expect_equal(device.worker_slot_limit(), cap, name + ": slot limit");
    for (int turn = 0; turn < 2; ++turn) expect_same(call(device, shots), want, name);
  }
  return want;
}
// The first shape keeps its matrix in shared memory; the second its soft inputs and control, or in float64 its control; the third
// its control alone; the fourth has more checks than that control holds. In the last each row spans the whole width.
template <class T> void run_osd_lazy(bool bounded) {
  const std::vector<Shape> shapes = bounded
      ? std::vector<Shape>{{24, 700, 96, 7, 6}, {160, 6400, 320, 9, 6}, {8200, 2048, 128, 3, 2}, {48, 6000, 6000, 7, 5}}
      : std::vector<Shape>{{24, 700, 96, 7, 40}, {160, 6400, 320, 9, 40}, {300, 16000, 640, 11, 24}, {8200, 2048, 128, 3, 6}, {96, 9000, 9000, 9, 24}};
  std::mt19937 rng(40961);
  for (const Shape& shape : shapes) {
    const PCM h = banded_matrix(rng, shape, true);
    const auto shots = banded_shots<T>(rng, h, shape.shots, [&](size_t shot) { return shot % 8 == 7 || (bounded && shot == 3); });
    expect_osd<T>(h, {}, nullptr, shots, bounded ? std::vector<size_t>{1} : std::vector<size_t>{1, 3, 0}, bounded, text("lazy OSD of ", shape.m, " x ", shape.n));
  }
}
template <class T> void run_osd_refine(bool bounded) {
  const PCM square(2, 3, {0, 2, 4}, {0, 1, 1, 2});
  const auto options = [](int refinement) {
    OsdOptions<T> out;
    out.osd_refine = static_cast<decltype(out.osd_refine)>(refinement);
    return out;
  };
  for (int refinement : {1025, -1}) expect_refusal([&] { OsdDecoderGpu<T> d(square, options(refinement)); }, "OsdDecoder refinement must be in [0, 1024]");
  expect_refusal([&] { OsdDecoderGpu<T> d(square, options(16)); d.solve({1, 0}, {T(1), T(1), T(1)}); }, "CUDA OSD: refinement needs its owner's prior weights");
  expect_refusal([&] { OsdDecoderGpu<T> d(square, options(16)); d.set_refine_priors({1, 2}, {}); }, "one weight per column");
  std::vector<Shape> shapes;
  std::mt19937 rng(77003);
  for (int fixture = 0; fixture < (bounded ? 2 : 16); ++fixture) {
    const int m = 1 + int(rng() % 60), n = 2 + int(rng() % 120);
    shapes.push_back({m, n, 0, fixture % 3 ? 7 : 30, bounded ? 4U : 10U, bounded ? std::vector<int>{3} : std::vector<int>{1, 2, 5, 64}});
  }
  // In the dense one of `bounded` a pivot of the closure is added to several rows.
  if (bounded) shapes.insert(shapes.end(), {{48, 1400, 192, 7, 3, {8}}, {40, 90, 0, 30, 4, {8}}});
  else shapes.insert(shapes.end(), {{24, 700, 96, 7, 12, {1, 16, 64, 512}}, {160, 6400, 320, 9, 10, {64, 512, 1024}}, {300, 16000, 640, 11, 6, {64, 512}}});
  Tally met;
  for (const Shape& shape : shapes) {
    const PCM h = banded_matrix(rng, shape, false);
    const auto weights = weights_of(drawn_probabilities<T>(rng, shape.n, 200));
    const auto shots = banded_shots<T>(rng, h, shape.shots, [](size_t shot) { return shot % 8 == 7; });
    OsdDecoder<T> plain(h);
    const Solved base = solve_each(plain, shots);
    for (int refinement : shape.refinements) {
      const Solved want = expect_osd(h, options(refinement), weights.get(), shots, bounded ? std::vector<size_t>{1} : std::vector<size_t>{1, 3}, bounded,
                                     text("OSD refinement ", refinement, " of ", shape.m, " x ", shape.n));
      met("a correction that the refinement changes", want.corrections != base.corrections);
    }
  }
  met.expect_met({"a correction that the refinement changes"});
}

// LSD's coefficients are by pivot, its corrections by column. The numbers of checks cross the words and the warps of the chain:
// one lane to 2,048 checks, four to 8,192 on the wide kernel, and eleven to 22,528 on the wider one. The cheap columns are the
// last ones, so none is its own pivot. `bounded` keeps two sizes on the wider kernel.
std::vector<std::vector<int>> coefficient_rows(int m, int n) {
  std::vector<std::vector<int>> rows;
  for (int r = 0; r < m; ++r) {
    auto& row = rows.emplace_back(n > m ? std::vector<int>{r, n - 1 - r} : std::vector<int>{r % n, (r + 1) % n});
    if (n > m) {
      // A cheap column that also meets the check a lane on: cycles of four checks whose last column eliminates in every lane.
      if (m == 8192) row.push_back(n - 1 - (r + m - 2048) % m);
      // Paths of checks a lane apart, whose chains of pivots cross every lane, the partly filled last one too.
      if (m > 8193 && r >= 2048) row.push_back(n - 1 - (r - 2048));
      // Check x < 1,024 is joined to its twin a lane on, whose own cheap column has one check; from 1,024 on in each lane,
      // cycles of four checks whose two cheapest columns share the last one in one batch.
      if (m == 4096 && r >= 1024) row.push_back(n - 1 - (r % 2048 < 1024 ? r - 2048 : r % 4 ? r - 1 : r + 3));
    }
    std::ranges::sort(row);
  }
  return rows;
}
template <class T> void run_coefficients(bool bounded) {
  for (int m : bounded ? std::vector<int>{10920, 18546} : std::vector<int>{63, 64, 65, 2048, 2049, 4096, 8192, 8193, 10920, 18546, 22528}) for (int n : {2 * m + 3, 33}) {
    if ((m == 4096 || m > 8193) && n < m) continue;
    const PCM h = pcm_from_rows(n, coefficient_rows(m, n));
    std::vector<T> llrs(size_t(n), T(1));
    std::fill(llrs.begin() + n / 2, llrs.end(), T(-1));
    // At 4,096 checks: check 5, whose twin's column of one check settles it; the last check of a cycle; and two checks whose
    // clusters reduce in one round. Else three bits, one in 31 (above 8,193 checks in 257, for the scans of one warp), none, one.
    Rows syndromes, expected;
    for (int shot = 0; shot < (m == 4096 ? 3 : 4); ++shot) {
      Row error(static_cast<size_t>(n));
      for (int bit = 0; bit < n; ++bit)
        at(error, bit) = m == 4096 ? (shot == 0 ? bit == 5 : shot == 1 ? bit == 3075 : bit == 1029 || bit == 3078)
                                   : shot == 0 ? bit == 0 || bit == n / 2 || bit == n - 1 : shot == 1 ? bit % (m > 8193 ? 257 : 31) == 0 : shot == 3 && bit == n - 1;
      syndromes.push_back(syndrome_of(h, error));
    }
    LsdDecoder<T> cpu(h);
    cpu.set_channel_llrs(llrs);
    for (const Row& syndrome : syndromes) {
      expected.push_back(cpu.decode(syndrome));
      expect(cpu.last_satisfied(), "coefficients: a syndrome without a correction");
    }
    // From 8,193 checks on, 1,024 threads keep the chain of one lane a block.
    for (int threads : bounded ? std::vector<int>{128} : m < 8193 ? std::vector<int>{32, 128} : std::vector<int>{32, 128, 1024}) {
      const auto tag = text("coefficients of ", m, " x ", n, ", ", threads, " threads");
      auto execution = threads_of(threads, 4);
      const LsdDecoderGpu<T> price(h, {}, execution);
      if (n < m) {
        // A tall matrix keeps its coefficients by column, without a map of the pivots.
        const size_t rows = size_t(m), columns = size_t(n), r = (rows + 63) / 64, c = (columns + 63) / 64;
        const size_t shared = 16 * rows * (r + c) + 4 * (2 * columns + rows) + rows, global = shared + 8 * (2 * r + c) + 4 * (8 * rows + columns);
        expect(price.worker_slot_bytes() == shared || price.worker_slot_bytes() == global, tag + ": slot");
      }
      execution.repair_workspace_budget_bytes = budget_of(price, 2);
      LsdDecoderGpu<T> device(h, {}, execution);
      device.set_channel_llrs(llrs);
      expect_equal(device.worker_slot_limit(), size_t{2}, tag + ": slot limit");
      for (int turn = 0; turn < (bounded ? 1 : 2); ++turn) {
        Rows batch;
        device.batch_decode(syndromes, batch);
        expect(batch == expected, tag + ": batch");
        for (size_t shot = 0; shot < syndromes.size(); ++shot) expect(device.decode(syndromes[shot]) == expected[shot], text(tag, ", shot ", shot));
        expect(device.device_workspace_bytes() <= execution.repair_workspace_budget_bytes, tag + ": scratch");
      }
    }
  }
}

// The second stage of LSD (lsd_refine): clusters collect the columns that their growth leaves over, and a descent exchanges them
// where that makes the correction lighter.
constexpr std::int64_t kEveryCluster = std::numeric_limits<std::int64_t>::min();  // the gate that each cluster passes
constexpr std::int64_t unit(std::int64_t weight) { return weight << 20; }
template <class T> LsdOptions<T> refining(int witnesses) {
  LsdOptions<T> out;
  out.lsd_refine = static_cast<std::int16_t>(witnesses);
  return out;
}
template <class T> std::string kernel_of(const LsdDecoderGpu<T>& decoder, size_t rows) { return gpu::Pipeline<gpu::RefineLaunchProbe>::variant(decoder, rows); }
// The names of the kernels for up to 2,048 checks, 8,192, and more.
std::string block_kernel(int checks) { return checks <= 2048 ? "lsd0+" : checks <= 8192 ? "lsd0-wide+" : "lsd0-wider+"; }
bool refines(const std::string& kernel, const std::string& name) { return kernel.starts_with(name) && kernel.find("+refine") != std::string::npos; }
// A shot alone runs on a block of threads, not on one warp.
template <class T> void expect_block(const LsdDecoderGpu<T>& decoder, const std::string& tag) {
  const auto kernel = kernel_of(decoder, 1);
  expect(decoder.one_shot_threads() > 32 && refines(kernel, block_kernel(decoder.check_count())), tag + ": a shot alone runs " + kernel);
}

// Solves with a cluster that collects, admissions, collected witnesses, exchanges, and arenas that fill.
using Counts = std::array<std::uint64_t, 5>;
template <class T> Counts counts_of(const LsdDecoderGpu<T>& decoder) {
  const auto t = decoder.refine_counts(nullptr);
  return {t.solves, t.admissions, t.witnesses, t.moves, t.arena_full};
}
Counts counts_of(const lsd_detail::RefineState& s) {
  return {std::uint64_t(s.collecting > 0), std::uint64_t(s.admissions), std::uint64_t(s.captures), std::uint64_t(s.moves), std::uint64_t(s.full)};
}
Counts operator+(Counts a, const Counts& b) {
  for (size_t i = 0; i < a.size(); ++i) a[i] += b[i];
  return a;
}

// A refining decoder on the device beside the CPU's. Each shot runs alone, on a block; the shots of a call run on one warp each,
// or, on a matrix of more than 2,048 checks, at `threads` on two slots, which take a further shot each time.
template <class T> class Refined {
 public:
  struct Met {
    int collecting, witnesses;
    long long moves;
    bool full, at_limit, changed;  // `at_limit`: a cluster has made every step of growth that it may
  };

  Refined(const PCM& h, std::shared_ptr<const Weights> weights, const lsd_detail::RefineConstants& constants, int threads = 512, bool alone = true)
      : cpu_(h, refining<T>(constants.witnesses)), plain_(h), weights_(std::move(weights)), steps_(constants.growth_steps), wide_(h.check_count > 2048) {
    cpu_.set_refine_priors(weights_, constants);
    const auto device = [&](const GpuOptions& execution) {
      auto out = std::make_unique<LsdDecoderGpu<T>>(h, refining<T>(constants.witnesses), execution);
      out->set_refine_priors(*weights_, constants);
      return out;
    };
    if (alone) {
      alone_ = device(threads_of(512));
      alone_->keep_refine_counts();
      expect_block(*alone_, "refinement");
    }
    auto execution = threads_of(wide_ ? threads : 32);
    if (wide_) execution.repair_workspace_budget_bytes = budget_ = budget_of(*device(execution), 2);
    call_ = device(execution);
    call_->keep_refine_counts();
  }

  size_t slot_bytes() const { return call_->worker_slot_bytes(); }
  Row solve(const Row& syndrome, const std::vector<T>& soft) { return cpu_.solve(syndrome, soft); }
  // After a solve of the CPU.
  bool at_limit() const {
    const auto& state = *cpu_.refine_state();
    return state.collecting > 0 && std::ranges::find(state.grown, steps_) != state.grown.end();
  }

  // The corrections and counts of the CPU, from the device alone and in a call; none weighs more than without the refinement.
  std::vector<Met> expect_shots(const Shots<T>& shots, const std::string& tag) {
    const auto weight = [&](const Row& row) {
      std::int64_t sum = 0;
      for (size_t bit = 0; bit < row.size(); ++bit) sum += row[bit] ? (*weights_)[bit] : 0;
      return sum;
    };
    std::vector<Met> out;
    Solved want;
    Counts total{};
    for (size_t shot = 0; shot < shots.count; ++shot) {
      const auto name = text(tag, ", shot ", shot);
      solve_one(cpu_, shots, shot, want);
      const auto& state = *cpu_.refine_state();
      const Counts counts = counts_of(state);
      const Row row = cut(want.corrections, shot, size_t(shots.bits)), base = plain_.solve(shots.syndrome(shot), shots.soft(shot));
      expect(weight(row) <= weight(base), name + ": heavier than without the refinement");
      out.push_back({state.collecting, state.captures, state.moves, state.full, at_limit(), row != base});
      total = total + counts;
      if (!alone_) continue;
      const Counts before = counts_of(*alone_);
      expect(alone_->solve(shots.syndrome(shot), shots.soft(shot)) == row && alone_->last_satisfied() == bool(want.satisfied[shot]), name + " alone");
      expect(counts_of(*alone_) == before + counts, name + ": counts alone");
    }
    const auto kernel = kernel_of(*call_, shots.count);
    expect(refines(kernel, wide_ ? block_kernel(shots.checks) : "one-warp") && (!wide_ || shots.count > call_->worker_slot_limit()), tag + ": a call runs " + kernel);
    const Counts before = counts_of(*call_);
    expect_same(DeviceCall<T>()(*call_, shots), want, tag + ", in a call");
    expect(counts_of(*call_) == before + total, tag + ": counts of a call");
    if (wide_) expect(call_->device_workspace_bytes() <= budget_, tag + ": scratch");
    return out;
  }

 private:
  LsdDecoder<T> cpu_, plain_;
  std::shared_ptr<const Weights> weights_;
  std::unique_ptr<LsdDecoderGpu<T>> alone_, call_;
  int steps_;
  bool wide_;
  size_t budget_ = 0;
};

// The checks of a small matrix strewn over `wide` checks, the first and the last among them, so that its pivots and witnesses
// lie in every lane of the chain. Each other check has a column of its own, which no cluster reaches. With 0, the matrix itself.
class Strewn {
 public:
  Strewn(const PCM& small, int wide, std::mt19937& rng) : place_(places(small.check_count, wide, rng)), h(matrix(small, wide, place_)) {}
  Row syndrome(const Row& small) const {
    Row out(static_cast<size_t>(h.check_count));
    for (size_t r = 0; r < place_.size(); ++r) at(out, place_[r]) = small[r];
    return out;
  }
  // A value a column, `rest` for the added ones.
  template <class V> std::vector<V> columns(std::vector<V> values, V rest) const {
    values.resize(size_t(h.bit_count), rest);
    return values;
  }

 private:
  static std::vector<int> places(int m, int wide, std::mt19937& rng) {
    std::vector<int> order(static_cast<size_t>(wide ? wide : m));
    std::iota(order.begin(), order.end(), 0);
    if (wide) {
      std::shuffle(order.begin() + 1, order.end() - 1, rng);
      std::swap(at(order, m - 1), order.back());
      std::shuffle(order.begin(), order.begin() + m, rng);
    }
    order.resize(size_t(m));
    return order;
  }
  static PCM matrix(const PCM& small, int wide, const std::vector<int>& place) {
    std::vector<std::vector<int>> rows(size_t(wide ? wide : small.check_count));
    for (int r = 0; r < small.check_count; ++r)
      at(rows, at(place, r)).assign(small.csr_ind.begin() + at(small.csr_ptr, r), small.csr_ind.begin() + at(small.csr_ptr, r + 1));
    std::vector<bool> taken(rows.size());
    for (const int r : place) taken[size_t(r)] = true;
    int bits = small.bit_count;
    for (size_t r = 0; r < rows.size(); ++r)
      if (!taken[r]) rows[r] = {bits++};
    return pcm_from_rows(bits, rows);
  }
  std::vector<int> place_;

 public:
  const PCM h;
};

// What a constructor refuses; and the refining kernels where nothing collects, since no cluster passes the gate or none may
// grow: the corrections of the CPU without a refinement, on a block and on one warp, in calls of more shots than slots.
template <class T> void run_order0(bool bounded) {
  const auto refused = [](const PCM& h, const LsdOptions<T>& options, const GpuOptions& execution, const std::string& what) {
    expect_refusal([&] { LsdDecoderGpu<T> decoder(h, options, execution); }, what);
  };
  const auto identity = [](int m) { return pcm_where(m, m, [](int check, int bit) { return check == bit; }); };
  const PCM square(2, 3, {0, 2, 4}, {0, 1, 1, 2});
  const std::string kernels = "CUDA LSD: refinement runs on the ordinary, wide and wider kernels only";
  auto two_bits = refining<T>(16);
  two_bits.bits_per_step = 2;
  GpuOptions compact;
  compact.lsd_local_columns = 2;
  refused(PCM(3, 2, {0, 1, 2, 2}, {0, 1}), refining<T>(16), {}, kernels);
  refused(square, refining<T>(1025), {}, "LsdDecoder refinement must be in [0, 1024]");
  refused(square, two_bits, {}, kernels);
  refused(square, refining<T>(16), compact, kernels);
  // One warp has no wide kernel, 1,024 threads no wider one, and 22,528 checks are the most.
  refused(identity(2049), refining<T>(16), threads_of(32), kernels);
  refused(identity(8193), refining<T>(16), threads_of(1024), kernels);
  refused(identity(22529), refining<T>(16), {}, kernels);
  expect_refusal([&] { LsdDecoderGpu<T> d(square, refining<T>(16)); d.solve({1, 0}, {T(1), T(1), T(1)}); }, "CUDA LSD: refinement needs its owner's prior weights");
  for (int m : {8193, 22528}) {
    LsdDecoderGpu<T> decoder(identity(m), refining<T>(16));
    decoder.set_refine_priors(Weights(size_t(m), unit(1)), lsd_detail::refine_pipeline_constants(16));
    expect_block(decoder, text(m, " checks"));
  }
  std::mt19937 rng(1153);
  for (int fixture = 0; fixture < (bounded ? 1 : 24); ++fixture) {
    const int m = 1 + int(rng() % 70), n = m + int(rng() % 60);
    const PCM h = drawn_matrix(rng, m, n, fixture % 3 ? 6 : 30);
    const auto weights = weights_of(drawn_probabilities<T>(rng, n, 200));
    LsdDecoder<T> cpu(h);
    for (int threads : {256, 32}) for (bool gated : {false, true}) {
      const lsd_detail::RefineConstants constants{gated ? kEveryCluster : std::numeric_limits<std::int64_t>::max(), 16, gated ? 0 : 16, 64, 1};
      auto execution = threads_of(threads);
      LsdDecoderGpu<T> probe(h, refining<T>(16), execution);
      probe.set_refine_priors(*weights, constants);
      execution.repair_workspace_budget_bytes = budget_of(probe, 2);
      LsdDecoderGpu<T> device(h, refining<T>(16), execution);
      device.set_refine_priors(*weights, constants);
      expect_equal(device.worker_slot_limit(), size_t{2}, "refinement: slots");
      expect_solves(cpu, device, tied_shots<T>(rng, h, 7, 6), text("idle refinement ", fixture, ", ", threads, " threads, gated ", gated));
    }
  }
}

// The least budget that admits a slot without its arena: the channel that brings the arena is refused, and again when it is
// tried again.
template <class T> void run_refine_budget() {
  const PCM one(1, 1, {0, 1}, {0});
  auto execution = threads_of(32, 1);
  execution.repair_device_headroom_bytes = 0;
  const auto admits = [&](size_t budget) {
    execution.repair_workspace_budget_bytes = budget;
    return refusal([&] { LsdDecoderGpu<T> decoder(one, refining<T>(16), execution); }).empty();
  };
  execution.repair_workspace_budget_bytes = least_that(size_t{1} << 24, admits);
  LsdDecoderGpu<T> decoder(one, refining<T>(16), execution);
  for (int turn = 0; turn < 2; ++turn) expect(!refusal([&] { decoder.set_channel_llrs({T(1)}); }).empty(), "an arena over the budget");
}

// Random matrices, or strewn over up to `wide` checks: 1, 4 and 16 witnesses a cluster, a gate that every cluster passes and the
// one of the sector decoder, and an arena of two rows, which fills, and of the owners' two and four a witness.
template <class T> void run_refine_parity(bool bounded, int wide) {
  std::mt19937 rng(1154), place(1155);
  Tally met;
  for (int fixture = 0; fixture < (bounded ? 1 : wide ? 12 : 30); ++fixture) {
    const int m = 2 + int(rng() % 90), n = m + 1 + int(rng() % 90), least = wide <= 8192 ? 2049 : 8193;
    const PCM small = drawn_matrix(rng, m, n, fixture % 3 ? 7 : 25);
    int checks = wide;
    if (wide && !bounded && fixture % 4 != 2) checks = fixture % 4 == 0 ? least : fixture % 4 == 1 ? (wide <= 8192 ? 4160 : 14336) : least + int(place() % unsigned(wide - least + 1));
    const Strewn strewn(small, checks, place);
    const auto weights = weights_of(strewn.columns(drawn_probabilities<T>(rng, n, 120), T(0.01)));
    for (int witnesses : bounded ? std::vector<int>{4} : std::vector<int>{1, 4, 16}) for (int arena : {2, 2 * witnesses, 4 * witnesses})
      for (std::int64_t gate : {kEveryCluster, unit(30)}) {
        if ((arena == 2 && witnesses == 1) || (bounded && wide && (gate > 0 || arena == 4 * witnesses))) continue;
        Refined<T> refined(strewn.h, weights, {gate, witnesses, witnesses, arena, 1});
        const auto drawn = tied_shots<T>(rng, small, bounded ? 3 : 6, 5, -3);
        Shots<T> shots{strewn.h.check_count, strewn.h.bit_count};
        for (size_t shot = 0; shot < drawn.count; ++shot) shots.add(strewn.syndrome(drawn.syndrome(shot)), strewn.columns(drawn.soft(shot), T(1)));
        for (const auto& shot : refined.expect_shots(shots, text("refinement ", fixture, " over ", checks, ", witnesses ", witnesses, ", arena ", arena, ", gate ", gate > 0))) {
          met("a changed correction", shot.changed);
          met("a full arena", shot.full);
          met("one cluster with several witnesses", shot.collecting == 1 && shot.witnesses > 1);
          met("an exchange beside a second cluster", shot.collecting > 1 && shot.moves > 0);
        }
      }
  }
  if (!bounded) met.expect_met({"a changed correction", "a full arena", "one cluster with several witnesses"});
  if (!bounded && wide) met.expect_met({"an exchange beside a second cluster"});
}

// Six blocks of two checks, each with four equal columns of 40 units and more, so that a lit block leaves one witness. As many
// lit blocks as the arena holds collect; one more fills it, and the correction is the one without the refinement.
template <class T> void run_refine_arena(const lsd_detail::RefineConstants& constants, int arena, bool bounded, int wide) {
  constexpr int blocks = 6, copies = 4;
  std::mt19937 place(1156);
  const Strewn strewn(pcm_where(2 * blocks, blocks * copies, [](int check, int bit) { return check / 2 == bit / copies; }), wide, place);
  std::vector<double> soft;
  for (int bit = 0; bit < blocks * copies; ++bit) soft.push_back(40.0 + bit % copies);
  soft = strewn.columns(std::move(soft), 40.0);
  const auto tag = text("arena of ", arena, " over ", wide);
  expect_equal(constants.arena, arena, tag + ": the constants of its owner");
  Refined<T> refined(strewn.h, std::make_shared<const Weights>(channel_detail::fixed_prior_weights(soft)), constants);
  if (wide) {
    const size_t m = size_t(wide), c = (m + 63) / 64, k = size_t(arena);
    expect_equal(refined.slot_bytes() - LsdDecoderGpu<T>(strewn.h, {}, threads_of(512)).worker_slot_bytes(), 8 * (2 * m + k * c) + 4 * (3 * k + 4 * m + 2), tag + ": bytes of a slot");
  }
  Shots<T> shots{strewn.h.check_count, strewn.h.bit_count};
  std::vector<int> lit;
  for (int count = 1; count <= blocks; ++count) {
    if (bounded && count != 1 && count != arena + 1 && count != blocks) continue;
    Row syndrome(2 * blocks);
    std::fill_n(syndrome.begin(), 2 * count, 1);
    shots.add(strewn.syndrome(syndrome), {soft.begin(), soft.end()});
    lit.push_back(count);
  }
  const auto met = refined.expect_shots(shots, tag);
  for (size_t shot = 0; shot < met.size(); ++shot)
    expect(lit[shot] <= arena ? !met[shot].full && met[shot].witnesses == lit[shot] : met[shot].full && !met[shot].changed, text(tag, ", ", lit[shot], " lit blocks"));
}
// The arenas of the sector decoder and of the pipelines.
template <class T> void run_refine_arenas(bool bounded, int wide) {
  run_refine_arena<T>(lsd_detail::refine_sector_constants(1), 4, bounded, wide);
  if (!bounded) run_refine_arena<T>(lsd_detail::refine_pipeline_constants(1), 2, bounded, wide);
}

// The X checks of the bicycle code [[144, 12, 12]] over noisy rounds: a column for each qubit and round, and one for each check
// between two rounds.
PCM bicycle_rounds(int rounds) {
  const auto cell = [](int i, int j) { return i % 12 * 6 + j % 6; };
  std::vector<std::vector<int>> rows;
  for (int t = 0; t < rounds; ++t) for (int i = 0; i < 12; ++i) for (int j = 0; j < 6; ++j) {
    auto& row = rows.emplace_back();
    for (int column : {cell(i + 3, j), cell(i, j + 1), cell(i, j + 2), 72 + cell(i, j + 3), 72 + cell(i + 1, j), 72 + cell(i + 2, j)}) row.push_back(t * 144 + column);
    if (t) row.push_back(rounds * 144 + (t - 1) * 72 + cell(i, j));
    if (t + 1 < rounds) row.push_back(rounds * 144 + t * 72 + cell(i, j));
    std::ranges::sort(row);
  }
  return pcm_from_rows(rounds * 144 + (rounds - 1) * 72, rows);
}
// Two clusters that collect and then merge: by hand, and on the bicycle code, whose errors at a low rate leave several clusters.
template <class T> void run_refine_merge(bool bounded, int wide) {
  {
    // Two lines of six checks; columns i and 5 + i join checks i and i + 1, and 10 and 11 close the ends. Errors on 0 and 4 seed
    // two clusters in a line, which collect 5 and 9 and then merge. Both are exchanged only where the merged cluster keeps the
    // witnesses of both, whether the second line is lit too or not.
    std::mt19937 place(1157);
    const Strewn strewn(pcm_where(12, 24, [](int check, int bit) {
      const int c = check % 6, b = bit % 12;
      return check / 6 == bit / 12 && (b < 10 ? c == b % 5 || c == b % 5 + 1 : c == (b - 10) * 5);
    }), wide, place);
    Weights weights(24, unit(20));
    std::vector<T> llrs;
    for (int line : {0, 12}) {
      for (const auto& [bit, weight] : {std::pair{0, 10}, {4, 12}, {5, 5}, {9, 4}}) weights[size_t(line + bit)] = unit(weight);
      llrs.insert(llrs.end(), {-4, -2, -1, -2, -4, -3, 3, 3, 3, -3, 2, 2});
    }
    Refined<T> refined(strewn.h, std::make_shared<const Weights>(strewn.columns(std::move(weights), unit(20))), {kEveryCluster, 16, 16, 32, 1}, 128);
    const auto soft = strewn.columns(std::move(llrs), T(3));
    Shots<T> shots{strewn.h.check_count, strewn.h.bit_count};
    for (int lit : {1, 2, 1}) {
      Row syndrome(12), want(size_t(strewn.h.bit_count));
      for (int line = 0; line < lit; ++line) {
        for (int check : {0, 1, 4, 5}) syndrome[size_t(6 * line + check)] = 1;
        want[size_t(12 * line + 5)] = want[size_t(12 * line + 9)] = 1;
      }
      shots.add(strewn.syndrome(syndrome), soft);
      expect(refined.solve(strewn.syndrome(syndrome), soft) == want, "a merge: the correction of the CPU");
    }
    const auto met = refined.expect_shots(shots, "a merge");
    for (size_t shot = 0; shot < met.size(); ++shot) {
      const int two = shot == 1 ? 4 : 2;  // of each line that is lit
      expect(met[shot].collecting == two && met[shot].moves == two, "a merge: two clusters that collect and two exchanges a line");
    }
  }
  // The wide kernel holds 113 rounds, the wider one 312; a tool takes the fewest that it runs.
  const int noisy = !wide ? 6 : bounded ? std::min(wide <= 8192 ? 113 : 312, (wide + 71) / 72) : wide <= 8192 ? 100 : 200;
  const unsigned per = !wide ? 1000 : wide <= 8192 ? 16000 : 32000;
  std::mt19937 rng(144);
  unsigned arm = 0;
  for (int rounds : wide ? std::vector<int>{noisy} : std::vector<int>{1, noisy}) {
    const PCM h = bicycle_rounds(rounds);
    const std::array<unsigned, 3> rates = rounds == 1 ? std::array<unsigned, 3>{15, 30, 60} : std::array<unsigned, 3>{3, 6, 10};
    Tally met;
    for (bool uniform : bounded ? std::vector<bool>{true} : std::vector<bool>{true, false}) {
      std::vector<T> probabilities(size_t(h.bit_count), T(0.04));
      if (!uniform) for (auto& p : probabilities) p = T(0.005 * double(1 + rng() % 16));
      const auto weights = weights_of(probabilities);
      for (std::int64_t gate : {kEveryCluster, unit(8)}) for (const auto& [witnesses, growth] : {std::pair{4, 4}, std::pair{16, 16}, std::pair{16, 2}}) {
        if (bounded && (witnesses != 16 || gate != kEveryCluster)) continue;
        std::mt19937 draw(145 + arm++);
        // Two steps of growth stop a cluster before it has its witnesses. On the wide kernel a tool runs one call of shots that
        // reach that limit, which the CPU finds.
        const bool limit_only = bounded && wide && growth < witnesses;
        Refined<T> refined(h, weights, {gate, witnesses, growth, (witnesses == 16 ? 4 : 2) * witnesses, 1}, 128, !limit_only);
        Shots<T> shots{h.check_count, h.bit_count};
        const size_t wanted = bounded ? 3 : wide ? 12 : 24;
        for (size_t drawn = 0; shots.count < wanted && drawn < 600; ++drawn) {
          Row error(probabilities.size());
          std::vector<T> soft(probabilities.size());
          for (size_t bit = 0; bit < soft.size(); ++bit) {
            error[bit] = draw() % per < rates[drawn % 3];
            // On even shots an error's column is cheap, so that the first stage closes each cluster at once and leaves them apart.
            const double p = double(probabilities[bit]), prior = error[bit] && drawn % 2 == 0 ? -1.0 : std::log((1.0 - p) / p);
            soft[bit] = T(prior + 0.25 * double(int(draw() % 9) - 4));
          }
          const Row syndrome = syndrome_of(h, error);
          if (limit_only && ((void)refined.solve(syndrome, soft), !refined.at_limit())) continue;
          shots.add(syndrome, soft);
        }
        require(shots.count == wanted, "too few shots reach the limit of growth");
        for (const auto& shot : refined.expect_shots(shots, text("bicycle code, ", rounds, " rounds, uniform ", uniform, ", gate ", gate > 0, ", witnesses ", witnesses, ", growth ", growth))) {
          met("a changed correction", shot.changed);
          met("two clusters that collect", shot.collecting > 1);
          met("more witnesses than clusters", shot.collecting > 0 && shot.witnesses > shot.collecting);
          met("a cluster at the limit of growth", growth < witnesses && shot.at_limit);
        }
      }
    }
    if (!bounded) met.expect_met({"a changed correction", "more witnesses than clusters", "a cluster at the limit of growth"});
    if (!bounded && rounds > 1) met.expect_met({"two clusters that collect"});
  }
}
template <class T> void run_refine(bool bounded, int wide) {
  run_refine_parity<T>(bounded, wide);
  run_refine_merge<T>(bounded, wide);
  run_refine_arenas<T>(bounded && wide, wide);
}

// Sizes below, inside and above the change of the radix sort's shared state.
void run_radix(bool) {
  for (bool queued : {false, true}) {
    for (int bits : {5120, 5504, 6144}) run_resident<float, true>(bits, 1, queued, 2, true);
    for (int bits : {3456, 3712, 4096}) run_resident<double, true>(bits, 1, queued, 2, true);
  }
}
void run_sorted(bool bounded) {
  for (bool queued : {false, true}) for (size_t cap : {1, 3}) {
    run_resident<float, true>(513, cap, queued, 2);
    run_resident<double, true>(513, cap, queued, 2);
  }
  run_large<float>(bounded), run_large<double>(bounded);
}
template <class T> void run_admission() {
  run_resident<T, true>(65), run_resident<T, false>(65);
  for (bool queued : {false, true}) for (size_t cap : {1, 3}) run_resident<T, true>(65, cap, queued), run_resident<T, false>(65, cap, queued);
}
void run_empties(bool) {
  run_workspace_plan();
  run_key_order<float>(), run_key_order<double>();
  run_empty<float, true>(), run_empty<double, true>(), run_empty<float, false>(), run_empty<double, false>();
  run_no_observables<float, true>(), run_no_observables<double, false>();
}
template <class T> void run_entries(bool bounded) {
  run_routes<T, true>(), run_routes<T, false>();
  run_frontiers<T>(bounded);
}

constexpr Run runs[] = {
    {"empty", run_empties},
    {"payloads", [](bool) { run_payloads<float>(), run_payloads<double>(); }},
    {"osd-lazy", [](bool bounded) { run_osd_lazy<float>(bounded), run_osd_lazy<double>(bounded); }},
    {"osd-refine", [](bool bounded) { run_osd_refine<float>(bounded), run_osd_refine<double>(bounded); }},
    {"refine", [](bool bounded) { run_order0<float>(bounded), run_order0<double>(bounded), run_refine_budget<float>(), run_refine_budget<double>(); }},
    {"refine-parity", [](bool bounded) { run_refine<float>(bounded, 0), run_refine<double>(bounded, 0); }},
    {"refine-wide", [](bool bounded) { run_refine<float>(bounded, bounded ? 2049 : 8192), run_refine<double>(bounded, bounded ? 2049 : 8192); }},
    // 8,193 to 22,528 checks, on the wider kernel.
    {"refine-wider-parity-f32", [](bool) { run_refine_parity<float>(false, 22528); }},
    {"refine-wider-parity-f64", [](bool) { run_refine_parity<double>(false, 22528); }},
    {"refine-wider-merge-f32", [](bool) { run_refine_merge<float>(false, 22528); }},
    {"refine-wider-merge-f64", [](bool) { run_refine_merge<double>(false, 22528); }},
    {"refine-wider-sectors-f32", [](bool) { run_refine_arenas<float>(false, 22528); }},
    {"refine-wider-sectors-f64", [](bool) { run_refine_arenas<double>(false, 22528); }},
    {"dense-coefficients", [](bool bounded) { run_coefficients<float>(bounded), run_coefficients<double>(bounded); }},
    {"wide-growth", [](bool bounded) { run_wide_growth<float>(bounded), run_wide_growth<double>(bounded); }},
    {"sorted", run_sorted},
    {"sorted-small", [](bool) { run_small_sorts<float>(), run_small_sorts<double>(); }},
    {"sort-dispatch", [](bool) { run_dispatch<float>(), run_dispatch<double>(); }},
    {"radix-resources", run_radix},
    {"resident", [](bool) { run_admission<float>(), run_admission<double>(); }},
    {"compact", [](bool bounded) {
         run_compact<float>(bounded), run_compact<double>(bounded);
         for (int wide : {0, 513}) run_compact<float>(bounded, true, wide), run_compact<double>(bounded, true, wide);
     }},
    {"headroom", [](bool bounded) {
         run_growth<float, true>(bounded, false), run_growth<float, false>(bounded, false);
         run_growth<double, true>(bounded, false), run_growth<double, false>(bounded, false);
         run_growth<float, true>(bounded, false, true), run_growth<double, true>(bounded, false, true);
         run_growth<float, true>(bounded, true), run_growth<float, false>(bounded, true), run_growth<double, true>(bounded, true);
     }},
    {"routes", [](bool bounded) { run_entries<float>(bounded), run_entries<double>(bounded); }},
};

}  // namespace

int main(int argc, char** argv) { return make_run(runs, argc, argv); }
