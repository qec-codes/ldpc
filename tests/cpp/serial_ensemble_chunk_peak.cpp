// The memory of a call that sizes its chunks by the free memory (`chunk_byte_budget = Throughput`).
//
// Such a batch reads its share A of the memory once and runs chunks of at most cap = min(A - F, G) bytes, with F = min(256
// MiB, A / 4) for the flush. RLIMIT_AS sets A, and counting `operator new`s measure. With R the block kept from the last
// call, the peak must stay within max(R, cap) + F and a fixed slack, for the floating and the int8 stores, their histories
// and a repair pipeline in which every shot fails. A decoder retains what `retained_chunk_bytes()` says, and every call has
// the output of a decoder with the fixed budget. A counting `fopen` shows when /proc/meminfo is read.
//
// Exit 77 off Linux, under a sanitizer, or without a float32 route across shots.

#include <cstdio>

#if !defined(__linux__) || defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
int main() {
    std::puts("SKIP: the address space of a Linux process without a sanitizer is needed");
    return 77;
}
#else

#define LDPC_CHUNK_PEAK_TESTING 1  // the friend declaration of the test access below
#include "ldpc/ldpc.hpp"
#include "ldpc/decoders/core/detail/flat_batch_boundary.hpp"
#include "ldpc/runtime/call_shape.hpp"
#include "ldpc/runtime/memory_budget.hpp"
#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#include "support/parity_support.hpp"
#include "support/pcm_fixtures.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <type_traits>
#include <vector>

#include <dlfcn.h>
#include <malloc.h>
#include <sys/resource.h>
#include <unistd.h>

namespace {

std::atomic<std::size_t> live_bytes{0};
std::atomic<std::size_t> peak_bytes{0};
std::atomic<std::size_t> allocated_bytes{0};
std::atomic<int> meminfo_opens{0};
std::atomic<int> page_aligned_news{0};

void note_allocation(void* memory) noexcept {
    const std::size_t bytes = malloc_usable_size(memory);
    allocated_bytes.fetch_add(bytes);
    const std::size_t now = live_bytes.fetch_add(bytes) + bytes;
    std::size_t peak = peak_bytes.load();
    while (now > peak && !peak_bytes.compare_exchange_weak(peak, now)) {
    }
}
void note_release(void* memory) noexcept {
    if (memory != nullptr) live_bytes.fetch_sub(malloc_usable_size(memory));
}

}  // namespace

// Out of line, so no caller sees the malloc/free pair behind a new/delete.
[[gnu::noinline]] void* operator new(std::size_t size) {
    void* const memory = std::malloc(size == 0 ? 1 : size);
    if (memory == nullptr) throw std::bad_alloc();
    note_allocation(memory);
    return memory;
}
[[gnu::noinline]] void* operator new(std::size_t size, std::align_val_t align) {
    const std::size_t a = static_cast<std::size_t>(align);
    if (a >= 4096) ++page_aligned_news;
    void* const memory = std::aligned_alloc(a, ((size == 0 ? 1 : size) + a - 1) / a * a);
    if (memory == nullptr) throw std::bad_alloc();
    note_allocation(memory);
    return memory;
}
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    try { return ::operator new(size); } catch (...) { return nullptr; }
}
void* operator new(std::size_t size, std::align_val_t align, const std::nothrow_t&) noexcept {
    try { return ::operator new(size, align); } catch (...) { return nullptr; }
}
[[gnu::noinline]] void operator delete(void* memory) noexcept {
    note_release(memory);
    std::free(memory);
}
void operator delete(void* memory, std::size_t) noexcept { ::operator delete(memory); }
void operator delete(void* memory, std::align_val_t) noexcept { ::operator delete(memory); }
void operator delete(void* memory, std::size_t, std::align_val_t) noexcept { ::operator delete(memory); }
void operator delete(void* memory, const std::nothrow_t&) noexcept { ::operator delete(memory); }
void operator delete(void* memory, std::align_val_t, const std::nothrow_t&) noexcept {
    ::operator delete(memory);
}

// Counts the memory snapshots: each opens /proc/meminfo once.
extern "C" std::FILE* fopen(const char* path, const char* mode) {
    using Open = std::FILE* (*)(const char*, const char*);
    static const auto next = reinterpret_cast<Open>(dlsym(RTLD_NEXT, "fopen"));
    if (path != nullptr && std::strstr(path, "/meminfo") != nullptr) ++meminfo_opens;
    return next(path, mode);
}

namespace ldpc {
struct SerialEnsembleChunkPeakTestAccess {
    static std::size_t retained(const SerialScheduleEnsemble<float>& decoder) { return decoder.retained_chunk_bytes(); }
    static void release(SerialScheduleEnsemble<float>& decoder) { decoder.release_chunk_block(); }
    static std::vector<std::size_t> workspaces(const SerialScheduleEnsemble<float>& decoder) {
        std::vector<std::size_t> bytes;
        for (const auto& worker : decoder.tls_pool_.slots()) bytes.push_back(worker->int8_engine_workspace_.retained_bytes());
        return bytes;
    }
};
}  // namespace ldpc

namespace {

using namespace ldpc_test;
using Access = ldpc::SerialEnsembleChunkPeakTestAccess;
using Aggregate = ldpc::SerialEnsembleFailureAggregate;
using Axis = ldpc::SerialEnsembleAxis;
using Budget = ldpc::SerialEnsembleChunkByteBudget;
using Bytes = std::vector<std::uint8_t>;
using Ensemble = ldpc::SerialScheduleEnsemble<float>;
using Repaired = ldpc::EnsembleOsdDecoder<float>;
using Options = ldpc::SerialEnsembleOptions<float>;
using Precision = ldpc::SerialEnsembleMessagePrecision;

constexpr std::size_t kMiB = std::size_t{1} << 20;
// What the bound does not hold: scratch of a call that does not grow with the chunk, as tiles, finalisers and kernels.
constexpr std::size_t kSlack = 32 * kMiB;
constexpr std::size_t kChecks = 120, kBits = 400;

ldpc::PCM graph(int checks, int bits) {
    SplitMix64 random(0x2545F4914F6CDD1DU);
    return weight_three_pcm(checks, bits, [&](int) { return random.bounded(static_cast<std::size_t>(checks)); });
}
const ldpc::PCM kPcm = graph(kChecks, kBits);

// The syndromes of errors that set each bit with probability `rate`, one after another.
Bytes make_rows(const ldpc::PCM& pcm, std::size_t shots, double rate, std::uint64_t seed) {
    SplitMix64 random(seed);
    Bytes errors(shots * static_cast<std::size_t>(pcm.bit_count));
    for (auto& bit : errors) bit = static_cast<double>(random.next() >> 11U) * 0x1.0p-53 < rate;
    return syndromes_of(pcm, errors);
}
Bytes first(const Bytes& rows, std::size_t shots) { return {rows.begin(), rows.begin() + static_cast<std::ptrdiff_t>(shots * kChecks)}; }

Options options(Budget budget, Precision precision = Precision::Float, Aggregate aggregate = Options{}.failure_aggregate) {
    Options o;
    o.bp.max_iterations = 3;
    o.simd_mode = ldpc::SerialEnsembleSimdMode::Force;
    // Statistics keep the row of every member, which makes the posterior block the largest part of a chunk.
    o.collect_statistics = precision == Precision::Float;
    o.message_precision = precision;
    o.failure_aggregate = aggregate;
    o.chunk_byte_budget = budget;
    return o;
}
template <typename Decoder = Ensemble>
Decoder make(const Options& o, int members = 32, const std::vector<Axis>& axes = {}) {
    return Decoder(kPcm, std::vector<float>(kBits, 0.01F), Ensemble::generate_members(kPcm, members, 7, axes), o);
}

template <typename Decoder>
void decode_into(Decoder& decoder, const Bytes& rows, Bytes& out, int threads = 2) {
    const auto checks = static_cast<std::size_t>(decoder.check_count()), bits = static_cast<std::size_t>(decoder.bit_count()), shots = rows.size() / checks;
    const ldpc::detail::SyndromeRowsView from{rows.data(), checks, shots, checks};
    const ldpc::detail::MutableRowsView to{out.data(), bits, shots, bits};
    std::vector<int>* const no_numbers = nullptr;
    Bytes* const no_flags = nullptr;
    const ldpc::PackedSyndromeRows* const not_packed = nullptr;
    if constexpr (std::is_same_v<Decoder, Ensemble>)
        ldpc::detail::FlatBatchAccess::decode(decoder, from, to, no_numbers, no_flags, no_numbers, threads, false, not_packed);
    else
        ldpc::detail::FlatBatchAccess::decode(decoder, from, to, no_numbers, no_flags, no_numbers, no_flags, threads, false, not_packed);
}
template <typename Decoder>
Bytes decode(Decoder& decoder, const Bytes& rows, int threads = 2) {
    Bytes out(rows.size() / static_cast<std::size_t>(decoder.check_count()) * static_cast<std::size_t>(decoder.bit_count()));
    decode_into(decoder, rows, out, threads);
    return out;
}

// Runs a case whose route this CPU or this build may not have.
template <typename Case>
bool where_available(const char* name, Case&& run) {
    try {
        run();
        return true;
    } catch (const std::exception& error) {
        if (!is_unavailable_isa_refusal(error.what())) throw;
        std::printf("%s: skipped (%s)\n", name, error.what());
        return false;
    }
}

// Limits the address space of the process, until the end of the scope, so that a decoder that holds `own` bytes has a share
// of `bytes`: A = (limit - size + own) / 2.
class Share {
public:
    Share(std::size_t bytes, std::size_t own) {
        getrlimit(RLIMIT_AS, &before_);
        std::FILE* const status = std::fopen("/proc/self/status", "r");
        char line[256];
        std::size_t kib = 0;
        while (status != nullptr && std::fgets(line, sizeof line, status) != nullptr)
            if (std::sscanf(line, "VmSize: %zu kB", &kib) == 1) break;
        if (status != nullptr) std::fclose(status);
        rlimit limit = before_;
        limit.rlim_cur = static_cast<rlim_t>(kib * 1024 + 2 * bytes - own);
        setrlimit(RLIMIT_AS, &limit);
    }
    Share(const Share&) = delete;
    Share& operator=(const Share&) = delete;
    ~Share() { setrlimit(RLIMIT_AS, &before_); }

private:
    rlimit before_{};
};

// One call under a share: the bytes it adds to what the decoder held against the bound, and its rows against the reference.
template <typename Decoder>
void measured(const std::string& name, Decoder& decoder, std::size_t share, const Bytes& rows, const Bytes& reference) {
    std::size_t own = 0;
    if constexpr (std::is_same_v<Decoder, Ensemble>) own = Access::retained(decoder);
    const Share limited(share, own);
    const auto allowance = ldpc::runtime::chunk_memory_allowance(own);
    expect(allowance.known, name + ": the share is unknown");
    const std::size_t flush = ldpc::ensemble_simd::chunk_flush_bytes(true, allowance.bytes);
    const std::size_t bound = std::max(own, std::min(allowance.bytes - flush, ldpc::ensemble_simd::kChunkStateCeilingBytes)) + flush;
    Bytes out(reference.size());
    const std::size_t before = live_bytes.load() - own;
    peak_bytes.store(live_bytes.load());
    decode_into(decoder, rows, out);
    const std::size_t added = peak_bytes.load() - before;
    std::printf("%s: share %zu MiB, retained %zu MiB, bound %zu MiB, peak %zu MiB\n", name.c_str(), allowance.bytes / kMiB, own / kMiB, bound / kMiB, added / kMiB);
    expect(added <= bound + kSlack, name + ": the peak is above the bound");
    expect(out == reference, name + ": other rows");
}

// A decoder's release frees what it says it retains, up to the rounding of the allocator, a page for a large block.
void accounted(const char* name, Ensemble& decoder) {
    const std::size_t retained = Access::retained(decoder), before = live_bytes.load();
    Access::release(decoder);
    const std::size_t freed = before - live_bytes.load();
    std::printf("%s: retained %zu bytes, released %zu bytes\n", name, retained, freed);
    expect(retained > 0 && retained <= freed && freed <= retained + 64 * 1024 + static_cast<std::size_t>(sysconf(_SC_PAGESIZE)) && Access::retained(decoder) == 0,
           std::string(name) + ": the retained bytes");
}

// The memory is read once by a call that grows its block, and by none that fits in it.
void readings() {
    const Bytes rows = make_rows(kPcm, 128, 0.002, 11);
    auto decoder = make(options(Budget::Throughput));
    const auto reads = [&](std::size_t shots) {
        const int before = meminfo_opens.load();
        decode(decoder, first(rows, shots));
        return meminfo_opens.load() - before;
    };
    reads(64);
    expect_equal(reads(64), 0, "readings of a call that fits in its block");
    expect_equal(reads(128), 1, "readings of a call that grows its block");
    expect_equal(reads(128) + reads(64), 0, "readings of calls that fit in the grown block");

    // An OSD pipeline without lanes, with three members on a wide matrix: a failed shot hands on four rows of 160,000 bytes.
    // Above 64 MiB of them, here at 256 shots, the first stage reads the memory, and so does a call above its cache rule.
    const ldpc::PCM wide = graph(4000, 40000);
    auto o = options(Budget::Throughput);
    o.simd_mode = ldpc::SerialEnsembleSimdMode::Off;
    o.collect_statistics = false;
    o.bp.max_iterations = 1;
    Repaired pipeline(wide, std::vector<float>(40000, 0.01F), Ensemble::generate_members(wide, 3, 7), o, ldpc::OsdOptions<float>{});
    const Bytes wide_rows = make_rows(wide, 600, 0.0005, 23);
    const auto pipeline_reads = [&](std::size_t shots, bool alone = false) {
        const Bytes input(wide_rows.begin(), wide_rows.begin() + static_cast<std::ptrdiff_t>(shots * 4000));
        const int before = meminfo_opens.load();
        if (alone) pipeline.decode(input);
        else decode(pipeline, input);
        return meminfo_opens.load() - before;
    };
    pipeline_reads(64);
    expect_equal(pipeline_reads(64) + pipeline_reads(1) + pipeline_reads(1, true), 0, "readings of a pipeline with little to hand on");
    expect_equal(pipeline_reads(256), 1, "readings of a pipeline with much to hand on");
    expect_equal(pipeline_reads(600), 1, "readings of a pipeline above its cache rule");
}

// Shares that grow and then shrink, each with a chunk larger or smaller than the block that the last call left.
void floating_stores() {
    const Bytes sparse = make_rows(kPcm, 20000, 0.002, 11), dense = make_rows(kPcm, 10000, 0.3, 13);
    auto reference = make(options(Budget::Default)), decoder = make(options(Budget::Throughput));
    auto repaired_reference = make<Repaired>(options(Budget::Default)), repaired = make<Repaired>(options(Budget::Throughput));
    const Bytes rows = decode(reference, sparse), repaired_rows = decode(repaired_reference, dense);
    decode(decoder, first(sparse, 64));  // the team, the arenas and the pools exist before a limit
    decode(repaired, first(sparse, 64));
    for (const std::size_t share : {640, 896, 1024, 512}) measured("ensemble at " + std::to_string(share) + " MiB", decoder, share * kMiB, sparse, rows);
    measured("repair of every shot", repaired, 1024 * kMiB, dense, repaired_rows);
    accounted("ensemble", decoder);
    // Without statistics the rows of failed shots are compact, with one more word a shot.
    auto quiet = options(Budget::Throughput);
    quiet.collect_statistics = false;
    auto compact = make(quiet);
    expect(decode(compact, sparse) == rows, "compact rows change a correction");
    accounted("compact rows", compact);
}

// The int8 store, whose combined failure row keeps further rows of a failed shot, taken by a later and smaller call.
void int8_stores() {
    const auto o = options(Budget::Throughput, Precision::Int8, Aggregate::Combined);
    auto store = make(o), reference = make(options(Budget::Default, Precision::Int8, Aggregate::Combined));
    const Bytes quiet = make_rows(kPcm, 82752, 0.0005, 17), hard = make_rows(kPcm, 80, 0.3, 19);
    Bytes failing(40960 * kChecks);
    for (std::size_t row = 0; row < 80; ++row)
        std::copy_n(hard.begin() + static_cast<std::ptrdiff_t>(row * kChecks), kChecks, failing.begin() + static_cast<std::ptrdiff_t>(row * 512 * kChecks));
    const Bytes quiet_rows = decode(reference, quiet), failing_rows = decode(reference, failing);
    decode(store, first(quiet, 64));
    const int news = page_aligned_news.load();
    for (int repeat = 0; repeat < 3; ++repeat) decode(store, first(quiet, 64));
    expect(page_aligned_news.load() == news, "a warm int8 call allocated a workspace");
    measured("int8", store, 3072 * kMiB, quiet, quiet_rows);
    measured("int8 with failures", store, Access::retained(store) + 272 * kMiB, failing, failing_rows);  // the cap holds the block and 16 MiB
    accounted("int8", store);
}

// Two int8 members that keep the round of least evidence hold both histories in the chunk's block. A share that shrinks
// releases them with it and leaves the demand of the second call alone.
void int8_histories() {
    auto o = options(Budget::Throughput, Precision::Int8), fixed = options(Budget::Default, Precision::Int8);
    o.llr_history = fixed.llr_history = ldpc::LlrHistoryMode::RoundMinimum;
    auto store = make(o, 2), reference = make(fixed, 2);
    expect(store.llr_history() == ldpc::LlrHistoryMode::RoundMinimum, "the history of two int8 members");
    const Bytes tile = make_rows(kPcm, 4096, 0.05, 29);
    Bytes large;
    for (int copy = 0; copy < 60; ++copy) large.insert(large.end(), tile.begin(), tile.end());
    const Bytes rows = decode(reference, large);
    decode(store, first(tile, 64));
    const auto chunk = [&] { return store.int8_batch_member_posteriors().size() / (2 * kBits); };
    measured("int8 history", store, 640 * kMiB, large, rows);
    const std::size_t before = chunk();
    measured("int8 history, smaller share", store, std::max(Access::retained(store), 256 * kMiB), large, rows);
    expect(chunk() > 0 && chunk() < before, "a smaller share keeps the chunk");
    // For each member the posterior row, the iterations and the flag, the history's row and its flag; and one number a shot.
    expect_equal(Access::retained(store), chunk() * (2 * (kBits + 5) + 2 * (kBits + 1) + 4), "bytes after the smaller share");
    accounted("int8 history", store);

    // With four members and both failure rows a warm call keeps the block, and a smaller call releases all of it.
    auto both = fixed;
    both.failure_aggregate = Aggregate::Both;
    both.multi_row_repair = true;
    auto group = make(both, 4);
    expect(group.llr_history() == ldpc::LlrHistoryMode::RoundMinimum, "the history of four int8 members");
    decode(group, first(tile, 128));
    const std::size_t held = Access::retained(group), allocated = allocated_bytes.load();
    const Bytes warm = decode(group, first(tile, 128));
    expect(allocated_bytes.load() - allocated < held / 2 + warm.size(), "a warm call allocates its block again");
    const Bytes smaller = decode(group, first(tile, 64));
    expect_equal(Access::retained(group), 64 * (4 * (kBits + 5) + 2 * (kBits + 1) + 8), "bytes after a smaller call");
    for (const Bytes* got : {&warm, &smaller}) {
        auto fresh = make(both, 4);
        expect(decode(fresh, first(tile, got->size() / kBits)) == *got, "a kept block changes a correction");
    }
}

// Two members and fewer nonzero shots than two groups of lanes make two tasks for four workers. The two workers without one
// size their workspaces too, so that a later call allocates none.
void int8_workspaces(Axis axis) {
    auto store = make(options(Budget::Default, Precision::Int8), 2, {axis});
    Bytes rows = make_rows(kPcm, 600, 0.01, 23), nonzero;
    for (auto row = rows.begin(); row != rows.end(); row += kChecks)
        if (std::find(row, row + kChecks, 1) != row + kChecks) nonzero.insert(nonzero.end(), row, row + kChecks);
    decode(store, first(nonzero, ldpc::runtime::integer_ensemble_per_shot_crossover(
                             ldpc::runtime::KernelPrecision::I8,
                             axis == Axis::VerticalBits ? ldpc::runtime::KernelSchedule::Vertical : ldpc::runtime::KernelSchedule::Horizontal, 4)), 4);
    const auto sizes = Access::workspaces(store);
    std::printf("int8 workspaces of %zu workers\n", sizes.size());
    if (sizes.size() < 3) return;  // the team has no worker without a task
    expect(sizes.front() > 0 && std::count(sizes.begin(), sizes.end(), sizes.front()) == static_cast<std::ptrdiff_t>(sizes.size()), "a worker without a task has no workspace");
    const int news = page_aligned_news.load();
    for (int repeat = 0; repeat < 4; ++repeat) decode(store, nonzero, 4);
    expect(page_aligned_news.load() == news, "a warm int8 call allocated a workspace");
}

}  // namespace

int main() {
    const char* const preload = std::getenv("LD_PRELOAD");
    if (preload != nullptr && (std::strstr(preload, "asan") != nullptr || std::strstr(preload, "tsan") != nullptr)) {
        std::puts("SKIP: a preloaded sanitizer");
        return 77;
    }
    if (!where_available("float32 across shots", [] { make(options(Budget::Throughput)); })) return 77;
    readings();
    floating_stores();
    where_available("int8", int8_stores);
    where_available("int8 history", int8_histories);
    for (const Axis axis : {Axis::HorizontalChecks, Axis::VerticalBits}) where_available("int8 workspaces", [&] { int8_workspaces(axis); });
    // The vertical int16 route keeps the sums of its failure row without a floating output.
    where_available("vertical int16", [] {
        auto o = options(Budget::Default, Precision::Int16, Aggregate::Combined);
        o.collect_statistics = true;
        auto vertical = make(o, 4, {Axis::VerticalBits});
        decode(vertical, make_rows(kPcm, 4096, 0.002, 11));
        accounted("vertical int16", vertical);
    });
    return finish();
}
#endif
