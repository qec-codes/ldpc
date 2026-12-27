// direct_worker_pool_rule.cpp: the workers of the direct engine's batches, for BP, BP+LSD and BP+OSD.
//
// The pool of workers itself; then what a decoder's batches do with it: how many workers a call gets, what they keep
// between calls and at which ceiling, the page-aligned workspace of each and its byte count, an exception in a worker,
// and the refusal of a byte above 1. The byte counts are formed here from the streams of the engine.

#define LDPC_DIRECT_SIMD_POOL_TESTING 1

#include "support/bp_vector_streams.hpp"
#include "support/check.hpp"
#include "support/pcm_fixtures.hpp"

#include "ldpc/decoders/bp/cpu/simd/bp_simd_decoder.hpp"
#include "ldpc/decoders/pipelines/bp_simd_lsd_decoder.hpp"
#include "ldpc/decoders/pipelines/bp_simd_osd_decoder.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using ldpc::BpSchedule;
using ldpc_test::expect, ldpc_test::lane_name, ldpc_test::refusal;
using Bytes = std::vector<std::uint8_t>;

template <typename Decoder>
constexpr bool kPipeline = requires(const Decoder& decoder) { decoder.batch_worker_budget_decline_reason(); };

std::size_t vector_bytes() { return ldpc::bpsimd::active_vector_bytes(); }

}  // namespace

namespace ldpc::detail {

// The direct decoders name this struct as a friend.
struct DirectSimdBatchAccess {
    template <typename Decoder>
    static const auto& bp(const Decoder& decoder) {
        if constexpr (kPipeline<Decoder>) return decoder.bp_;
        else return decoder;
    }
    // Of the last batch: the shots that are not zero, and the vector bytes of the engine.
    template <typename Decoder>
    static std::array<std::size_t, 2> route(const Decoder& decoder) {
        const auto& owner = bp(decoder);
        return {owner.last_batch_nontrivial_shots_, owner.last_batch_native_vector_bytes_};
    }
    static std::size_t classification_capacity(const BpSimdDecoder<std::int16_t>& decoder) {
        return decoder.batch_classification_.shot_is_nonzero.capacity();
    }
    template <typename Decoder>
    static std::size_t interframe_bytes(const Decoder& decoder) {
        return bp(decoder).interframe_workspace_bytes();
    }
    template <typename Decoder>
    static const bpsimd::InterframeWorkspace* first_interframe(const Decoder& decoder) {
        if constexpr (kPipeline<Decoder>) {
            return decoder.worker_pool_.constructed() > 0 ? &decoder.worker_pool_[0].scratch.interframe : nullptr;
        } else {
            return decoder.batch_workers_.constructed() > 0 ? &decoder.batch_workers_[0].interframe : nullptr;
        }
    }

    // Every worker's object with its shot numbers, stream workspace and scalar workspace.
    static std::size_t bp_ceiling(const BpSimdDecoder<std::int16_t>& decoder) {
        using Decoder = BpSimdDecoder<std::int16_t>;
        const auto& plan = decoder.executor_.plan();
        const std::size_t shots = Decoder::kBatchScratchBlockCeiling;
        const std::size_t scalar = bpsimd::ScalarWorkspace<std::int16_t>::retained_byte_ceiling(
            static_cast<std::size_t>(plan.bit_count()), static_cast<std::size_t>(plan.check_count()),
            static_cast<std::size_t>(plan.edge_count()), static_cast<std::size_t>(plan.max_row_degree()));
        const std::size_t slot = sizeof(typename Decoder::BatchScratch) + 2U * sizeof(int) * shots +
                                 decoder.interframe_workspace_bytes() + scalar;
        return decoder.batch_workers_.pointer_table_byte_ceiling() +
               static_cast<std::size_t>(decoder.batch_workers_.cap()) * slot;
    }

    // The bytes of the row that a pipeline's single shots hand to the repair, and the decoder's bytes and ceiling
    // without it.
    struct OwnerRow {
        std::size_t bytes, retained_without, ceiling_without;
    };
    template <typename Decoder>
    static OwnerRow owner_row(Decoder& decoder) {
        const std::size_t bytes = decoder.single_shot_llrs_.capacity() * sizeof(double);
        std::vector<double> row;
        decoder.single_shot_llrs_.swap(row);
        const OwnerRow without{bytes, decoder.batch_worker_retained_bytes(),
                               decoder.batch_worker_retained_byte_ceiling()};
        decoder.single_shot_llrs_.swap(row);
        return without;
    }

    // A pipeline's pool: the bytes at which it prices one worker, its budget, how many workers that admits, what it
    // holds, and what the largest worker holds.
    struct RepairPool {
        std::size_t heap_ceiling, worker, budget;
        int affordable;
        std::size_t retained, largest_worker;
    };
    template <typename Decoder>
    static RepairPool repair_pool(const Decoder& decoder) {
        using Slot = typename Decoder::WorkerSlot;
        RepairPool pool{};
        pool.heap_ceiling = decoder.worker_slot_heap_byte_ceiling(
            decoder.block_size(), static_cast<std::size_t>(decoder.pcm_->bit_count),
            static_cast<std::size_t>(decoder.pcm_->check_count), decoder.bp_.interframe_workspace_bytes());
        pool.worker = pool.heap_ceiling + sizeof(Slot) + sizeof(std::unique_ptr<Slot>);
        const int cap = decoder.worker_pool_.cap();
        pool.budget = runtime::resolved_expensive_worker_pool_budget(
            cap, decoder.repair_options().repair_pool_budget_bytes, pool.worker);
        pool.affordable = PoolRule::limit_by_retained_byte_ceiling(cap, pool.budget, pool.worker);
        pool.retained = decoder.worker_pool_.retained_bytes();
        for (int slot = 0; slot < decoder.batch_worker_pool_size(); ++slot) {
            const std::size_t held = decoder.worker_pool_[static_cast<std::size_t>(slot)].retained_bytes();
            pool.largest_worker = std::max(pool.largest_worker, held);
        }
        return pool;
    }

    template <typename Decoder>
    static auto repair_options(const Decoder& decoder) { return decoder.repair_options(); }

    // The shots of the next batch at which a worker throws.
    template <typename Decoder>
    static void fail_shots(Decoder& decoder, std::vector<std::int64_t> shots) {
        decoder.set_batch_test_failure_shots(std::move(shots));
    }
};

}  // namespace ldpc::detail

namespace {

using Access = ldpc::detail::DirectSimdBatchAccess;

// ---------------------------------------------------------------------------
// The pool
// ---------------------------------------------------------------------------

struct Slot {
    int value;
    std::size_t retained = 0;
    Slot(int number, std::size_t bytes) : value(number), retained(bytes) {}
    std::size_t retained_bytes() const noexcept { return retained; }
};
using Pool = ldpc::runtime::WorkerPool<Slot, ldpc::detail::PoolRule>;

// A builder of slots `first`, `first + 1`, ..., which throws at slot `failing`.
auto build_from(int first, int failing = -1, std::size_t bytes = 1) {
    return [=](int slot) {
        if (slot == failing) throw std::runtime_error("slot failure");
        return std::make_unique<Slot>(first + slot, bytes);
    };
}
const auto build_none = build_from(0, 0);

// Capacity, slots, active slots and events of growth.
std::array<std::uint64_t, 4> state(const Pool& pool) {
    return {static_cast<std::uint64_t>(pool.cap()), static_cast<std::uint64_t>(pool.constructed()),
            static_cast<std::uint64_t>(pool.active()), pool.growth_events()};
}
using State = std::array<std::uint64_t, 4>;

void check_pool() {
    const int host = Pool().target(3, 3);
    expect(host >= 1 && host <= 3, "a target is within the shots and the host's cap");

    Pool pool(4);
    expect(refusal([&] { (void)pool.activate(3, build_from(10, 1)); }) == "slot failure" &&
               state(pool) == State{4, 1, 0, 1},
           "a growth that fails keeps the complete slots and activates none");
    (void)pool.activate(3, build_from(10));
    expect(state(pool)[1] == 3U && pool.active() == 3 && pool[0].value == 10, "the next growth goes on from them");
    const std::uint64_t grown = pool.growth_events();
    (void)pool.activate(1, build_none);
    expect(state(pool) == State{4, 3, 1, grown}, "a smaller call reuses the slots");
    const Pool& view = pool;
    expect(pool.slots().size() == 3U && pool.active_slots().size() == 1U && pool.slots()[2]->value == 12 &&
               view.slots().size() == 3U && view.active_slots().size() == 1U && view.active_slots()[0]->value == 10,
           "the views of all slots and of the active ones");

    Pool copied(pool);
    expect(state(copied) == State{4, 0, 0, 0}, "a copy has the cap alone");
    copied = pool;
    expect(state(copied) == State{4, 0, 0, 0}, "an assigned copy has the cap alone");
    (void)pool.activate(3, build_none);
    Pool moved(std::move(pool));
    expect(state(moved) == State{4, 3, 3, grown} && moved[2].value == 12, "a move takes the slots");
    expect(state(pool) == State{4, 0, 0, 0} && pool.pointer_storage_bytes() == 0U, "a moved-from pool is empty");
    Pool target(2);
    (void)target.activate(2, build_from(30));
    target = std::move(moved);
    expect(state(target) == State{4, 3, 3, grown} && target[0].value == 10, "a move assignment replaces the slots");
    expect(state(moved) == State{4, 0, 0, 0} && moved.pointer_storage_bytes() == 0U,
           "the source of a move assignment is empty");
    target.clear();
    expect(state(target) == State{4, 0, 0, grown} && target.pointer_storage_bytes() == 0U,
           "clear releases the slots and their table and keeps the count of growths");
}

// A pool admits as many workers as its budget holds at the ceiling of each: heap, object and pointer.
void check_priced_pool() {
    constexpr std::size_t kHeap = 100;
    const std::size_t worker = sizeof(Slot) + sizeof(std::unique_ptr<Slot>) + kHeap, budget = 3U * worker - 1U;
    Pool pool(8);
    expect(pool.activate_with_resolved_budget(8, budget, kHeap, build_from(0)) == 2 &&
               state(pool) == State{8, 2, 2, 1} && pool[0].value == 0 && pool[1].value == 1,
           "a budget one byte short of three workers admits two");
    (void)pool.activate_with_resolved_budget(1, budget, kHeap, build_none);
    expect(state(pool) == State{8, 2, 1, 1}, "a smaller priced call reuses the slots");
    pool[0].retained = pool[1].retained = kHeap;
    expect(pool.retained_bytes() == 2U * worker, "the retained bytes count pointer, object and heap");
    expect(pool.activate_with_resolved_budget(2, budget, kHeap, build_none) == 2 && pool.constructed() == 2,
           "workers that grow to the ceiling stay within the budget");

    Pool dear(4);
    expect(dear.activate_with_resolved_budget(4, worker - 1U, kHeap, build_none) == 0 && dear.constructed() == 0,
           "a budget below one worker builds none");

    Pool failing(4);
    expect(refusal([&] {
               (void)failing.activate_with_resolved_budget(4, 4U * worker, kHeap, build_from(0, 2, 32));
           }) == "slot failure" &&
               state(failing) == State{4, 2, 0, 1},
           "a priced growth that fails keeps the complete slots");
    expect(failing.activate_with_resolved_budget(4, 4U * worker, kHeap, build_from(0, -1, 32)) == 4 &&
               failing.constructed() == 4,
           "the next priced growth goes on from them");
    failing.clear();
    expect(failing.constructed() == 0 && failing.active() == 0 && failing.pointer_storage_bytes() == 0U,
           "clear releases priced slots and their table");
}

// ---------------------------------------------------------------------------
// The engine's workspace and output
// ---------------------------------------------------------------------------

void check_workspace_owner() {
    ldpc::bpsimd::InterframeWorkspace workspace;
    workspace.ensure(12345);
    const void* const first = workspace.data();
    const auto kept = [&](const auto& owner) {
        return owner.data() == first && owner.retained_bytes() == 12345U && owner.growth_count() == 1U;
    };
    expect(first != nullptr && reinterpret_cast<std::uintptr_t>(first) % 4096U == 0U && kept(workspace),
           "a workspace is aligned to a page and has the size asked for");
    workspace.ensure(4096);
    expect(kept(workspace), "a smaller request reuses the workspace");
    bool threw = false;
    try {
        workspace.ensure(std::numeric_limits<std::size_t>::max());
    } catch (const std::bad_alloc&) {
        threw = true;
    }
    expect(threw && kept(workspace), "a request that fails keeps the workspace");
    const ldpc::bpsimd::InterframeWorkspace copied(workspace);
    expect(copied.data() == nullptr && copied.retained_bytes() == 0U, "a copied workspace is empty");
    const ldpc::bpsimd::InterframeWorkspace moved(std::move(workspace));
    expect(moved.data() == first && moved.retained_bytes() == 12345U && workspace.data() == nullptr &&
               workspace.retained_bytes() == 0U,
           "a move takes the workspace");
}

// A logical row over GF(2): row 0 names column 0 twice, so its answer is x1, and row 2 is empty.
void check_logical_rows() {
    const std::vector<int> ptr{0, 3, 5, 5}, ind{0, 0, 1, 2, 3};
    const Bytes decision{1, 0, 1, 1}, poison(12, 0xA5U);
    Bytes output = poison;
    ldpc::bpsimd::EngineArgs<float> args;
    args.bit_count = 4;
    args.out = output.data();
    args.out_stride = 5;
    args.logical_output = true;
    args.logical_count = 3;
    args.logical_csr_ptr = ptr.data();
    args.logical_csr_ind = ind.data();
    const auto bit_of = [&](int bit) { return ldpc_test::at(decision, bit); };
    ldpc::bpsimd::publish_decisions(args, 1, true, bit_of);
    Bytes expected = poison;
    expected[5] = expected[6] = expected[7] = 0U;
    expect(output == expected, "a logical row, and no byte beside it");
    output = poison;
    args.publish_output_only_converged = true;
    ldpc::bpsimd::publish_decisions(args, 1, false, bit_of);
    expect(output == poison, "a failed shot of a pipeline writes no logical row");
}

struct Shape {
    int checks, bits, edges, max_row_degree, max_column_degree;
};

// The bytes of the streams that a worker of the engine holds.
template <typename T>
void check_stream_bytes(const Shape& shape) {
    namespace bps = ldpc::bpsimd;
    const std::string name = lane_name<T>();
    const auto checks = static_cast<std::size_t>(shape.checks), bits = static_cast<std::size_t>(shape.bits);
    const auto edges = static_cast<std::size_t>(shape.edges);
    const auto mask_bytes = [](std::size_t vector) { return std::max<std::size_t>(1, (vector / sizeof(T) + 7U) / 8U); };

    // Serial-horizontal and flooding hold the messages or, where those are too many to stay close to a core, a record:
    // two magnitudes a row, two masks an edge, and what the edges of one row carry.
    for (const std::size_t vector : {std::size_t{16}, std::size_t{32}, std::size_t{64}}) {
        for (const bool flooding : {false, true}) {
            const std::size_t mask = mask_bytes(vector);
            const bool messages = bps::row_stream_keeps_messages(flooding, shape.edges, vector);
            const std::size_t record = messages ? 0U : vector;
            const std::size_t streams[bps::kRowStreamCount] = {
                bits * vector, flooding ? bits * vector : 0U, checks * record, checks * record,
                edges * (messages ? vector : 2U * mask), static_cast<std::size_t>(shape.max_row_degree) * record,
                checks * mask, checks * mask, bits * mask};
            expect(bps::row_stream_layout<T>(shape.checks, shape.bits, shape.edges, shape.max_row_degree, flooding,
                                             vector) ==
                       bps::interframe_stream_layout(streams, bps::kRowStreamCount, nullptr),
                   name + ": the streams of a worker on rows, " + std::to_string(vector) + " bytes");
        }
    }
    expect(bps::row_stream_layout<T>(shape.checks, shape.bits, shape.edges, shape.max_row_degree, false) ==
               (vector_bytes() == 0U ? 0U : bps::row_stream_layout<T>(shape.checks, shape.bits, shape.edges,
                                                                      shape.max_row_degree, false, vector_bytes())),
           name + ": a call without a width takes that of the process");

    constexpr std::size_t kWide = 64;
    const auto columns = static_cast<std::size_t>(shape.max_column_degree);
    const std::size_t wide_mask = mask_bytes(kWide);
    const std::size_t vertical[bps::kVerticalInterframeStreamCount] = {
        edges * kWide,   bits * kWide,    checks * kWide,              checks * wide_mask,
        columns * kWide, columns * kWide, bits * sizeof(std::uint64_t)};
    expect(bps::vertical_interframe_stream_layout<T>(shape.checks, shape.bits, shape.edges, shape.max_column_degree,
                                                     kWide, wide_mask, nullptr) ==
               bps::interframe_stream_layout(vertical, bps::kVerticalInterframeStreamCount, nullptr),
           name + ": the streams of a worker on bits");
}

// ---------------------------------------------------------------------------
// The decoders' batches
// ---------------------------------------------------------------------------

template <typename Decoder, typename... Options>
Decoder make(const ldpc::PCM& pcm, BpSchedule schedule = ldpc::kDefaultBpSchedule, int max_iterations = 4,
             Options... options) {
    const std::vector<double> probabilities(static_cast<std::size_t>(pcm.bit_count), 0.1);
    if constexpr (kPipeline<Decoder>) {
        return Decoder(pcm, probabilities, false, max_iterations, -1, 0.0, 1, 0, 1.0, {options...}, schedule);
    } else {
        return Decoder(pcm, probabilities, false, max_iterations, -1, 0.0, 1, 0, 1.0, schedule);
    }
}

ldpc::PCM repetition_pcm() { return ldpc_test::pcm_from_rows(3, {{0, 1}, {1, 2}}); }

// Every fourth shot is zero.
Bytes syndrome_block(std::size_t shots) {
    Bytes rows;
    for (std::size_t shot = 0; shot < shots; ++shot) {
        rows.push_back(shot & 1U);
        rows.push_back((shot >> 1U) & 1U);
    }
    return rows;
}

struct Batch {
    Bytes output;
    std::vector<int> iterations;
    bool operator==(const Batch&) const = default;
};

// Two checks and three bits a shot.
template <typename Decoder>
Batch decode(Decoder& decoder, const Bytes& syndromes, int threads, bool logical = false) {
    const std::size_t shots = syndromes.size() / 2U;
    Batch batch{Bytes(shots * (logical ? 1U : 3U), 0xA5U), std::vector<int>(shots, -99)};
    if (logical) {
        decoder.batch_decode_logical_flat(syndromes.data(), shots, batch.output.data(), batch.iterations.data(),
                                          threads);
    } else {
        decoder.batch_decode_flat(syndromes.data(), shots, batch.output.data(), batch.iterations.data(), threads);
    }
    return batch;
}

// The team of a call that asks for `requested` workers: one worker a core, and one in a build without OpenMP.
int team_of(int requested) {
#ifdef _OPENMP
    return ldpc::detail::one_worker_a_core(requested);
#else
    return std::min(requested, 1);
#endif
}

// A pipeline admits at most one worker for each full vector of shots, BP one a shot.
template <typename Decoder>
std::size_t shots_a_worker() {
    return kPipeline<Decoder> ? std::max<std::size_t>(1, vector_bytes() / sizeof(std::int16_t)) : 1U;
}

template <typename Decoder>
void check_team(const std::string& name) {
    constexpr std::size_t kShots = 77;
    const Bytes syndromes = syndrome_block(kShots);
    auto decoder = make<Decoder>(repetition_pcm());
    // Three failures in one claim of 512 shots: the lowest is published.
    Access::fail_shots(decoder, {19, 7, 23});
    const std::string text = refusal([&] { (void)decode(decoder, syndromes, 4); });
    expect(text.find("injected direct SIMD") != std::string::npos && text.ends_with("at shot 7"),
           name + ": an exception in a worker: " + text);
    Access::fail_shots(decoder, {});
    const Batch found = decode(decoder, syndromes, 4);
    auto fresh = make<Decoder>(repetition_pcm());
    expect(found == decode(fresh, syndromes, 1), name + ": the batch after an exception");
    const std::size_t width = shots_a_worker<Decoder>(), claims = (kShots + width - 1U) / width;
    expect(decoder.batch_worker_active_workers() ==
               std::min({team_of(4), decoder.batch_worker_pool_cap(), static_cast<int>(claims)}),
           name + ": the workers of a call");

    // The counters of a call: of 77 shots 20 are zero.
    const std::array<std::size_t, 2> ran{57U, vector_bytes()}, none{0U, 0U};
    expect(Access::route(decoder) == ran, name + ": the counters of a batch");
    (void)decode(decoder, Bytes(2U * kShots, 0U), 4);
    expect(Access::route(decoder) == none, name + ": the counters of a zero batch");
    (void)decode(decoder, syndromes, 4);
    expect(Access::route(decoder) == ran, name + ": the counters after a zero batch");

#ifdef _OPENMP
    // Inside an outer region, also one of a single thread, a batch has one worker.
    const int levels = omp_get_max_active_levels();
    omp_set_max_active_levels(std::max(2, levels));
    for (const int threads : {2, 1}) {
        int level = 0;
#pragma omp parallel num_threads(threads)
#pragma omp single
        {
            level = omp_get_level();
            (void)decode(decoder, syndromes, 16);
        }
        expect(level == 1 && decoder.batch_worker_active_workers() == 1, name + ": a batch inside a parallel region");
    }
    omp_set_max_active_levels(levels);
    // An explicit count holds under OMP_NUM_THREADS=1.
    const int threads = omp_get_max_threads();
    omp_set_num_threads(1);
    (void)decode(decoder, syndrome_block(16U * width), 4);
    omp_set_num_threads(threads);
    expect(decoder.batch_worker_active_workers() == std::min(team_of(4), decoder.batch_worker_pool_cap()),
           name + ": an explicit count of workers");
#endif
}

// Calls of any size leave the pool, its bytes and their ceiling in place.
template <typename Decoder>
void check_retention(const std::string& name) {
    auto decoder = make<Decoder>(repetition_pcm());
    const std::size_t width = std::max<std::size_t>(1, vector_bytes() / sizeof(std::int16_t));
    (void)decode(decoder, syndrome_block(16U * width), 1);
    const std::size_t ceiling = decoder.batch_worker_retained_byte_ceiling();
    int workers = decoder.batch_worker_pool_size();
    for (const std::size_t shots : {std::size_t{1}, 4U * width, std::size_t{1}, 16U * width, std::size_t{1}}) {
        (void)decode(decoder, syndrome_block(shots), 16);
        expect(decoder.batch_worker_pool_size() >= workers, name + ": a smaller call keeps the workers");
        workers = decoder.batch_worker_pool_size();
        expect(decoder.batch_worker_retained_bytes() <= ceiling &&
                   decoder.batch_worker_retained_byte_ceiling() == ceiling,
               name + ": the retained bytes and their ceiling");
    }
    expect(workers == std::min(team_of(16), decoder.batch_worker_pool_cap()), name + ": the pool of sixteen workers");

    // A logical batch keeps as much as a physical one: no block of whole rows.
    auto logical = make<Decoder>(repetition_pcm());
    logical.set_logical_observables(ldpc_test::pcm_from_rows(3, {{0, 2}}));
    (void)decode(logical, {0U, 0U}, 1, true);
    const std::size_t retained = logical.batch_worker_retained_bytes();
    (void)decode(logical, {0U, 0U}, 1);
    expect(logical.batch_worker_retained_bytes() == retained, name + ": the bytes that a logical batch keeps");
}

// The workspace of a worker, at every schedule, and its share of the ceiling: one a worker, and for a pipeline one more
// for the single worker that it falls back to.
template <typename Decoder>
void check_workspaces(const std::string& name) {
    const Bytes syndromes = syndrome_block(37);
    std::size_t layered_bytes = 0, layered_ceiling = 0;
    for (const BpSchedule schedule :
         {BpSchedule::SerialHorizontalCheckwise, BpSchedule::SingleScanFlooding, BpSchedule::SerialVerticalBitwise}) {
        const std::string label = name + ", schedule " + std::to_string(static_cast<int>(schedule));
        auto decoder = make<Decoder>(repetition_pcm(), schedule);
        (void)decode(decoder, syndromes, 1);
        const std::size_t bytes = Access::interframe_bytes(decoder);
        const auto* const workspace = Access::first_interframe(decoder);
        expect(workspace != nullptr && workspace->retained_bytes() == bytes, label + ": the workspace of a worker");
        if (workspace == nullptr) continue;
        const void* const data = workspace->data();
        expect((data != nullptr) == (bytes != 0U) && reinterpret_cast<std::uintptr_t>(data) % 4096U == 0U &&
                   workspace->growth_count() == (bytes != 0U ? 1U : 0U),
               label + ": one aligned allocation, or none for the scalar engine");
        (void)decode(decoder, syndromes, 1);
        const auto* const warm = Access::first_interframe(decoder);
        expect(warm != nullptr && warm->data() == data && warm->retained_bytes() == bytes &&
                   warm->growth_count() == (bytes != 0U ? 1U : 0U),
               label + ": the second batch reuses the workspace");

        const std::size_t ceiling = decoder.batch_worker_retained_byte_ceiling();
        if (schedule == BpSchedule::SerialHorizontalCheckwise) {
            layered_bytes = bytes;
            layered_ceiling = ceiling;
        }
        const std::size_t shares =
            static_cast<std::size_t>(decoder.batch_worker_pool_cap()) + (kPipeline<Decoder> ? 1U : 0U);
        expect(ceiling + shares * layered_bytes == layered_ceiling + shares * bytes,
               label + ": the workspaces in the ceiling");
    }
}

template <typename Decoder>
void check_repair_pool(const std::string& name) {
    const auto check = [&](const std::string& label, Decoder& decoder) {
        (void)decode(decoder, syndrome_block(77), 4);
        const auto pool = Access::repair_pool(decoder);
        expect(pool.retained <= pool.budget && pool.largest_worker <= pool.heap_ceiling &&
                   decoder.batch_worker_pool_size() <= pool.affordable,
               label + ": the pool after its repairs is within its budget");
        return pool;
    };
    auto decoder = make<Decoder>(repetition_pcm());
    const std::size_t worker = check(name, decoder).worker;
    auto options = Access::repair_options(decoder);
    options.repair_pool_budget_bytes = 2U * worker;
    auto narrow = make<Decoder>(repetition_pcm(), ldpc::kDefaultBpSchedule, 4, options);
    expect(check(name + ", budget of two workers", narrow).affordable < 4, name + ": two workers' budget admits four");
}

// Two equal rows with different targets have no solution. A batch counts the shots that BP fails and raises, and the
// single shot's row for the repair keeps the size it has from construction.
template <typename Decoder>
void check_unsolvable(const std::string& name) {
    auto decoder = make<Decoder>(ldpc_test::pcm_from_rows(3, {{0}, {0}}), ldpc::kDefaultBpSchedule, 1);
    decoder.set_logical_observables(ldpc_test::pcm_from_rows(3, {{0}}));
    for (const bool logical : {true, false}) {
        const std::string text = refusal([&] { (void)decode(decoder, {0U, 1U, 0U, 1U, 0U, 1U}, 1, logical); });
        expect(text.find("failed to satisfy") != std::string::npos && decoder.last_batch_bp_failed_shots() == 3U,
               name + ": a batch without a solution: " + text);
    }
    for (int call = 0; call < 3; ++call) {
        expect(decoder.single_shot_llr_scratch_capacity() == 3U, name + ": the row of a single shot");
        (void)decoder.decode(Bytes{0U, 1U});
    }
    const auto row = Access::owner_row(decoder);
    expect(row.bytes == 3U * sizeof(double) &&
               decoder.batch_worker_retained_bytes() == row.retained_without + row.bytes &&
               decoder.batch_worker_retained_byte_ceiling() == row.ceiling_without + row.bytes,
           name + ": the bytes of that row are counted once");
}

template <typename Decoder>
void check_decoder(const std::string& name) {
    check_team<Decoder>(name);
    check_retention<Decoder>(name);
    check_workspaces<Decoder>(name);
    if constexpr (kPipeline<Decoder>) {
        check_repair_pool<Decoder>(name);
        check_unsolvable<Decoder>(name);
    }
}

// ---------------------------------------------------------------------------
// BP alone
// ---------------------------------------------------------------------------

// A byte above 1 is refused before any output is written, and the decoder then answers as a new one. Between calls it
// keeps nothing that grows with the shots.
void check_refused_bytes() {
    using Decoder = ldpc::BpSimdDecoder<std::int16_t>;
    auto decoder = make<Decoder>(repetition_pcm()), reference = make<Decoder>(repetition_pcm());
    expect(refusal([&] { (void)decoder.decode(Bytes{3U, 2U}); }).find("binary") != std::string::npos,
           "a row with a byte above 1");
    expect(decoder.decode(Bytes{1U, 0U}) == reference.decode(Bytes{1U, 0U}), "the row after a refusal");
    constexpr std::size_t kShots = 97;
    const Bytes binary = syndrome_block(kShots);
    Bytes high = binary;
    high[kShots] |= 2U;
    const Bytes high_before = high, poison(kShots * 3U, 0xA5U);
    Bytes output = poison;
    std::vector<int> iterations(kShots);
    const std::string text = refusal(
        [&] { decoder.batch_decode_flat(high.data(), kShots, output.data(), iterations.data(), 4); });
    expect(text.find("binary") != std::string::npos && output == poison && high == high_before,
           "a batch with a byte above 1");
    expect(decode(decoder, binary, 4) == decode(reference, binary, 4), "the batch after a refusal");
    const std::size_t ceiling = decoder.batch_worker_retained_byte_ceiling();
    const auto bounded = [&] {
        return Access::classification_capacity(decoder) == 0U && ceiling == Access::bp_ceiling(decoder) &&
               decoder.batch_worker_retained_byte_ceiling() == ceiling &&
               decoder.batch_worker_retained_bytes() <= ceiling;
    };
    expect(bounded(), "the ceiling of BP's workers");
    for (const std::size_t shots : {kShots, std::size_t{1}, kShots, std::size_t{0}}) {
        (void)decode(decoder, syndrome_block(shots), 4);
        expect(bounded(), "the ceiling of BP's workers after " + std::to_string(shots) + " shots");
    }
    decoder.batch_decode_flat(nullptr, 0, nullptr, nullptr, 4);
    expect(decode(decoder, Bytes(binary.size(), 0U), 4) == Batch{Bytes(kShots * 3U, 0U), std::vector<int>(kShots, 0)} &&
               bounded(),
           "a zero batch");
}

// The bounds of a row and of a column that the decoder forms once.
void check_degree_bounds() {
    using Decoder = ldpc::BpSimdDecoder<std::int16_t>;
    const auto vertical = make<Decoder>(repetition_pcm(), BpSchedule::SerialVerticalBitwise);
    expect(vertical.configured_max_col_degree() == 2 && vertical.engine_args().max_col_degree == 2,
           "the largest column degree");
    const auto horizontal = make<Decoder>(
        ldpc_test::pcm_from_rows(15, {{0, 1, 2, 3, 4, 5, 6, 7}, {8, 9, 10, 11, 12, 13, 14}}));
    expect(horizontal.configured_max_row_degree() == 8, "the largest row degree");
}

}  // namespace

int main() {
    check_pool();
    check_priced_pool();
    check_workspace_owner();
    check_logical_rows();
    // One whose messages every width keeps, and one whose messages the wide ones do not.
    for (const Shape& shape : {Shape{40, 41, 80, 2, 2}, Shape{2000, 60000, 400000, 200, 12}}) {
        check_stream_bytes<float>(shape);
        check_stream_bytes<double>(shape);
        check_stream_bytes<std::int16_t>(shape);
        check_stream_bytes<std::int8_t>(shape);
    }
    using ldpc::bpsimd::row_stream_keeps_messages;
    expect(row_stream_keeps_messages(false, 1 << 15, 64) && !row_stream_keeps_messages(false, (1 << 15) + 1, 64) &&
               row_stream_keeps_messages(true, 1 << 13, 64) && !row_stream_keeps_messages(true, (1 << 13) + 1, 64),
           "in vectors of 64 bytes the horizontal order keeps up to 2 MiB of messages, flooding 512 KiB");
    for (const bool flooding : {false, true}) {
        expect(row_stream_keeps_messages(flooding, 1 << 17, 32) &&
                   !row_stream_keeps_messages(flooding, (1 << 17) + 1, 32) &&
                   row_stream_keeps_messages(flooding, std::numeric_limits<int>::max(), 16),
               "up to 4 MiB in vectors of 32 bytes, all in those of 16");
    }
    check_decoder<ldpc::BpSimdDecoder<std::int16_t>>("BP");
    check_decoder<ldpc::BpSimdLsdDecoder<std::int16_t>>("BP+LSD");
    check_decoder<ldpc::BpSimdOsdDecoder<std::int16_t>>("BP+OSD");
    check_refused_bytes();
    check_degree_bounds();
    return ldpc_test::finish();
}
