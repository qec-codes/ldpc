// maintained_native_batch_adoption.cpp: a flat batch of BpDecoder, and of a pipeline on it, runs on the inter-frame
// engine and answers as the single shots do.
//
// The single decodes of a decoder capped at the scalar kernels are the oracle of the corrections, rounds, flags and
// posteriors. Each case also states whether the engine takes the call, at which width and with how many reruns.

#include "support/bp_vector_streams.hpp"
#include "support/check.hpp"
#include "support/csr_syndrome.hpp"
#include "support/pcm_fixtures.hpp"

#include "ldpc/decoders/bp/cpu/bp_decoder.hpp"
#include "ldpc/decoders/bp/cpu/simd/vertical_sweeps.hpp"
#include "ldpc/decoders/core/detail/flat_rows.hpp"
#include "ldpc/decoders/ensemble/serial_schedule_ensemble.hpp"
#include "ldpc/decoders/pipelines/bp_lsd_decoder.hpp"
#include "ldpc/decoders/pipelines/bp_osd_decoder.hpp"
#include "ldpc/decoders/pipelines/ensemble_lsd_decoder.hpp"
#include "ldpc/decoders/pipelines/ensemble_osd_decoder.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace {

namespace bps = ldpc::bpsimd;
using ldpc::BpCheckUpdate, ldpc::BpSchedule;
using ldpc::detail::FlatBatchAccess;
using ldpc::runtime::CpuSimdBackend;
using ldpc_test::expect, ldpc_test::lane_name;
using Bytes = std::vector<std::uint8_t>;
using Rows = std::vector<Bytes>;

constexpr BpSchedule kSerial[] = {BpSchedule::SerialHorizontalCheckwise, BpSchedule::SerialVerticalBitwise};

// The backends of this process and their vector bytes.
std::vector<std::pair<CpuSimdBackend, std::size_t>> backends() {
    std::vector<std::pair<CpuSimdBackend, std::size_t>> found{{CpuSimdBackend::Scalar, 0U}};
    const auto bytes = static_cast<std::size_t>(bps::active_vector_bytes());
    if (bytes == 16U) found.emplace_back(CpuSimdBackend::Neon, 16U);
    if (bytes >= 32U) found.emplace_back(CpuSimdBackend::Avx2, 32U);
    if (bytes >= 64U) found.emplace_back(CpuSimdBackend::Avx512, 64U);
    return found;
}

// Row r of a syndrome is bit r of its number.
Bytes syndrome_row(std::size_t number, std::size_t checks = 3) {
    Bytes row;
    for (std::size_t check = 0; check < checks; ++check) row.push_back((number >> check) & 1U);
    return row;
}

// Every syndrome of the Hamming code, some twice.
Rows syndromes() {
    Rows rows;
    for (const unsigned number : {0U, 1U, 2U, 4U, 3U, 5U, 6U, 7U, 1U, 6U, 0U, 7U}) rows.push_back(syndrome_row(number));
    return rows;
}

Bytes flatten(const Rows& rows) {
    Bytes flat;
    for (const Bytes& row : rows) flat.insert(flat.end(), row.begin(), row.end());
    return flat;
}

Bytes repeated(const Bytes& row, std::size_t shots) { return flatten(Rows(shots, row)); }

// What a batch publishes. `converged` stays empty where the call has no such output.
struct Batch {
    Bytes output;
    std::vector<int> iterations;
    Bytes converged;
    bool operator==(const Batch&) const = default;
};

// A flat call over buffers that hold a poison.
template <typename Decoder>
Batch decode_flat(Decoder& decoder, const Bytes& input, std::size_t shots, std::size_t width, int threads,
                  bool logical = false) {
    const std::size_t checks = input.size() / shots;
    Batch batch{Bytes(shots * width, 0xA5U), {}, {}};
    const auto rows = ldpc::detail::make_syndrome_rows(input.data(), checks, shots, checks);
    const auto out = ldpc::detail::make_mutable_rows(batch.output.data(), width, shots, width);
    if constexpr (requires { decoder.last_flat_batch_used_native_for_test(); }) {
        FlatBatchAccess::decode(decoder, rows, out, &batch.iterations, threads, logical, &batch.converged);
    } else {
        FlatBatchAccess::decode(decoder, rows, out, &batch.iterations, threads, logical);
    }
    return batch;
}

struct BpSetting {
    int max_iterations = 5, check_interval = 1;
    double offset = 0, normalization = 1;
    const std::vector<int>* order = nullptr;  // of the schedule's own axis
    bool layered = false;
    const std::vector<std::vector<int>>* layers = nullptr;
};

template <typename T>
ldpc::BpDecoder<T> make_bp(const ldpc::PCM& pcm, const std::vector<T>& priors, BpSchedule schedule,
                           const BpSetting& set = {}) {
    const bool horizontal = schedule == BpSchedule::SerialHorizontalCheckwise;
    return ldpc::BpDecoder<T>(pcm, ldpc::BpChannelInput<T>::from_llrs(priors), set.max_iterations, true,
                              set.check_interval, static_cast<T>(set.offset), static_cast<T>(set.normalization), T(0),
                              T(0), T(1), T(0), horizontal ? nullptr : set.order, horizontal ? set.order : nullptr,
                              schedule, BpCheckUpdate::MinSum, set.layered, set.layers);
}

template <typename T = float>
std::vector<T> hamming_priors() {
    return {T(2.25), T(1.75), T(2.5), T(0.75), T(1.5), T(3), T(1.125)};
}

// Oracle: the single decodes of `decoder`, and their posteriors.
template <typename T>
Batch single_decodes(ldpc::BpDecoder<T>& decoder, const Rows& rows, std::vector<T>* posteriors = nullptr) {
    Batch batch;
    for (const Bytes& row : rows) {
        const Bytes& correction = decoder.decode(row);
        batch.output.insert(batch.output.end(), correction.begin(), correction.end());
        batch.iterations.push_back(decoder.iterations_run);
        batch.converged.push_back(decoder.last_converged() ? 1U : 0U);
        if (posteriors == nullptr) continue;
        posteriors->insert(posteriors->end(), decoder.decoding_llrs.begin(), decoder.decoding_llrs.end());
    }
    return batch;
}

// The engine itself on `shots` rows, with its posteriors, which no flat batch returns. The caller sets the rule.
template <typename T>
struct EngineCall {
    const ldpc::bp_detail::BpPlan& plan;
    ldpc::bp_detail::BpExecutor<T> executor;
    Batch batch;
    std::vector<T> posteriors;
    std::vector<int> ids;
    std::optional<bps::ColumnVisitPlan> visit;
    bps::EngineArgs<T> args;

    EngineCall(const ldpc::bp_detail::BpPlan& source, const ldpc::bp_detail::BpPlan& configured, const ldpc::PCM& pcm,
               const std::vector<T>& priors, const std::vector<int>& order, bool horizontal, const Bytes& input,
               std::size_t shots, std::size_t width)
        : plan(source), executor(configured), batch{Bytes(shots * width, 0xA5U), std::vector<int>(shots), Bytes(shots)},
          posteriors(shots * priors.size()), ids(shots) {
        std::iota(ids.begin(), ids.end(), 0);
        args.csr_ptr = plan.csr_ptr();
        args.csr_ind = plan.csr_ind();
        args.csc_ptr = plan.csc_ptr();
        args.csc_ind = plan.csc_ind();
        args.check_count = pcm.check_count;
        args.bit_count = pcm.bit_count;
        args.edge_count = pcm.edge_count;
        args.max_row_degree = plan.max_row_degree();
        args.max_col_degree = plan.max_col_degree();
        args.kernel_plan = &executor.kernel_plan();
        args.row_order = horizontal ? order.data() : nullptr;
        if (!horizontal) args.col_visit = &visit.emplace(order, plan.csc_ptr(), plan.csc_ind());
        args.llr_q = priors.data();
        args.allow_zero_syndrome_shortcut = ldpc::bp::allows_zero_syndrome_shortcut(priors.data(), pcm.bit_count);
        args.syndromes = input.data();
        args.syndrome_stride = input.size() / shots;
        args.shot_ids = ids.data();
        args.shot_count = static_cast<int>(shots);
        args.out = batch.output.data();
        args.out_stride = width;
        args.iters_out = batch.iterations.data();
        args.converged_out = batch.converged.data();
        args.posteriors_out = posteriors.data();
        args.posterior_stride = priors.size();
    }
    void run() {
        std::vector<int> active_ids;
        bps::EngineArgs<T> active;
        if (!ldpc::bp_detail::prepare_native_nontrivial_shots(plan, args, active, active_ids)) executor.run(active);
        finish();
    }
    // The engine writes the rounds of a shot that did not converge as a negative number.
    void finish() {
        for (std::size_t shot = 0; shot < batch.iterations.size(); ++shot) {
            expect((batch.iterations[shot] < 0) == (batch.converged[shot] == 0U), "the sign of a shot's rounds");
            batch.iterations[shot] = std::abs(batch.iterations[shot]);
        }
    }
};

// ---------------------------------------------------------------------------
// Orders of the serial schedules
// ---------------------------------------------------------------------------

// The order in which a serial round visits its rows or bits.
enum class Order { Rotated, Default, Layered, GivenLayers, Identity };

template <typename T>
void check_serial_orders() {
    // Rows of degree one and zero, and bit 16 in no row.
    const ldpc::PCM pcm = ldpc_test::pcm_from_rows(17, {{0, 2, 4, 6}, {1, 2, 5, 6}, {3, 4, 5, 6}, {0, 7, 9},
                                                        {2, 8, 10, 12}, {1, 7, 11, 13}, {3, 8, 12, 14}, {4, 9, 13},
                                                        {5, 10, 14}, {15}, {}});
    const ldpc::PCM observables = ldpc_test::pcm_from_rows(17, {{0, 4, 12, 16}, {1, 7, 13}, {3, 9, 15}});
    std::vector<T> priors;
    for (int bit = 0; bit < 17; ++bit) priors.push_back(bit == 6 ? -T(0) : static_cast<T>((bit % 9 - 2) * 0.375));
    constexpr std::size_t kShots = 257;  // more than a block, with a partial tile
    Rows rows;
    Bytes packed(kShots * 2U);
    for (std::size_t shot = 0; shot < kShots; ++shot) {
        const std::size_t number = shot % 13U == 0U ? 0U : (shot * 73U + 19U) & 0x3FFU;
        rows.push_back(syndrome_row(number, 11));
        packed[shot * 2U] = static_cast<std::uint8_t>(number & 0xFFU);
        packed[shot * 2U + 1U] = static_cast<std::uint8_t>(number >> 8U);
    }
    const Bytes input = flatten(rows);
    for (const BpSchedule schedule : kSerial) {
        const bool horizontal = schedule == BpSchedule::SerialHorizontalCheckwise;
        for (const Order kind : {Order::Rotated, Order::Default, Order::Layered, Order::GivenLayers, Order::Identity}) {
            std::vector<int> order(horizontal ? 11U : 17U);
            std::iota(order.begin(), order.end(), 0);
            if (kind == Order::Rotated) std::rotate(order.begin(), order.begin() + 3, order.end());
            std::vector<std::vector<int>> layers;
            for (auto unit = order.rbegin(); unit != order.rend(); ++unit) layers.push_back({*unit});
            for (const bool transform : {false, true}) {
                BpSetting set{6, transform ? 3 : 1, transform ? 0.125 : 0.0, transform ? 0.75 : 1.0};
                if (kind == Order::Rotated || kind == Order::Identity) set.order = &order;
                set.layered = kind == Order::Layered || kind == Order::GivenLayers;
                if (kind == Order::GivenLayers) set.layers = &layers;
                const auto make = [&] { return make_bp<T>(pcm, priors, schedule, set); };
                auto oracle = make();
                oracle.set_backend_request("scalar");
                const auto twin = make();
                expect(oracle.bit_order() == twin.bit_order() && oracle.check_order() == twin.check_order(),
                       "two decoders of one setting have different orders");
                const std::vector<int> visited = horizontal ? oracle.check_order() : oracle.bit_order();
                std::vector<T> posteriors;
                const Batch physical = single_decodes(oracle, rows, &posteriors);
                Batch logical = physical;
                logical.output = ldpc_test::syndromes_of(observables, physical.output);
                for (const auto& [backend, bytes] : backends()) {
                    const std::string name = ldpc::runtime::backend_name(backend);
                    const std::string label = std::string(lane_name<T>()) + (horizontal ? " rows" : " bits") +
                                              ", order " + std::to_string(static_cast<int>(kind)) +
                                              (transform ? ", transform, " : ", ") + name;
                    auto candidate = make();
                    candidate.set_backend_request(name.c_str());
                    candidate.set_logical_observables(observables);
                    for (const bool project : {false, true}) {
                        const Batch& expected = project ? logical : physical;
                        const std::size_t width = project ? 3 : 17;
                        for (const int threads : {1, 3}) {
                            expect(decode_flat(candidate, input, kShots, width, threads, project) == expected,
                                   label + ": the flat batch");
                            expect(candidate.last_flat_batch_used_native_for_test() &&
                                       candidate.last_flat_batch_native_vector_bytes_for_test() == bytes &&
                                       candidate.last_flat_batch_exceptional_reruns_for_test() == 0,
                                   label + ": the engine, its width and its reruns");
                        }
                        const ldpc::bp_detail::BpPlan plan(pcm, schedule);
                        const auto capped = plan.with_logical_projection(observables).with_backend_cap(true, backend);
                        for (const bool pack : {false, true}) {
                            EngineCall<T> call(plan, capped, pcm, priors, visited, horizontal, pack ? packed : input,
                                               kShots, width);
                            call.args.syndromes_packed = pack;
                            call.args.max_iterations = set.max_iterations;
                            call.args.check_interval = set.check_interval;
                            call.args.offset_q = static_cast<T>(set.offset);
                            call.args.norm_f = set.normalization;
                            call.args.logical_output = project;
                            call.args.logical_count = 3;
                            call.args.logical_csr_ptr = observables.csr_ptr.data();
                            call.args.logical_csr_ind = observables.csr_ind.data();
                            call.run();
                            expect(call.batch == expected && std::memcmp(call.posteriors.data(), posteriors.data(),
                                                                         posteriors.size() * sizeof(T)) == 0,
                                   label + ": the engine on " + (pack ? "packed rows" : "rows of bytes"));
                        }
                    }
                    expect((horizontal ? candidate.check_order() : candidate.bit_order()) == visited,
                           label + ": a decode changes the order");
                }
            }
        }
    }
}

// The integer engines under an order, each instruction set against the scalar recurrence. An int8 ceiling of 7 is that
// of a nibble.
template <typename T>
void check_integer_orders() {
    const ldpc::PCM pcm = ldpc_test::hamming_pcm();
    constexpr std::size_t kShots = 131;
    Bytes input;
    for (std::size_t shot = 0; shot < kShots; ++shot) {
        for (const std::uint8_t value : syndrome_row(shot)) input.push_back(value);
    }
    std::vector<T> ceilings{bps::LaneTraits<T>::type_mag_max()};
    if (sizeof(T) == 1U) ceilings.push_back(T(7));
    for (const BpSchedule schedule : kSerial) {
        const bool horizontal = schedule == BpSchedule::SerialHorizontalCheckwise;
        const std::vector<int> order = horizontal ? std::vector<int>{2, 0, 1} : std::vector<int>{3, 5, 1, 6, 2, 0, 4};
        const ldpc::bp_detail::BpPlan plan(pcm, schedule);
        for (const int frac_bits : {0, 3, 6}) {
            for (const bool transform : {false, true}) {
                for (const T ceiling : ceilings) {
                    std::vector<T> priors;
                    for (const double value : {2.25, -1.75, 0.0, 0.75, -1.5, 3.0, 1.125}) {
                        priors.push_back(bps::quantize_llr<T>(value, frac_bits, ceiling));
                    }
                    Batch reference;
                    std::vector<T> reference_posteriors;
                    for (const auto& [backend, bytes] : backends()) {
                        EngineCall<T> call(plan, plan.with_backend_cap(true, backend), pcm, priors, order, horizontal,
                                           input, kShots, 7);
                        call.args.mag_max = ceiling;
                        call.args.frac_bits = frac_bits;
                        call.args.offset_q = transform ? T(1) : T(0);
                        call.args.norm_q15 = transform ? 24576 : 0;
                        call.args.sticky_posterior = true;
                        call.args.max_iterations = 5;
                        call.args.check_interval = 2;
                        call.run();
                        if (bytes == 0U) {
                            reference = call.batch;
                            reference_posteriors = call.posteriors;
                            continue;
                        }
                        expect(call.batch == reference && call.posteriors == reference_posteriors,
                               std::string(lane_name<T>()) + (horizontal ? " rows, " : " bits, ") +
                                   std::to_string(frac_bits) + " fractional bits, ceiling " + std::to_string(ceiling) +
                                   (transform ? ", transform, " : ", ") + ldpc::runtime::backend_name(backend));
                    }
                }
            }
        }
    }
}

// A layered decoder that changes its schedule has the orders and the answers of a new one.
template <typename T>
void check_order_changes() {
    const ldpc::PCM pcm = ldpc_test::hamming_pcm();
    const std::vector<T> priors = hamming_priors<T>();
    const Rows rows = syndromes();
    BpSetting layered;
    layered.layered = true;
    auto candidate = make_bp<T>(pcm, priors, kSerial[0], layered);
    candidate.set_backend_request(ldpc::runtime::backend_name(backends()[backends().size() > 1U ? 1U : 0U].first));
    for (const BpSchedule schedule : {kSerial[0], kSerial[1], kSerial[0]}) {
        candidate.set_schedule(schedule);
        auto oracle = make_bp<T>(pcm, priors, schedule, layered);
        oracle.set_backend_request("scalar");
        expect(candidate.check_order() == oracle.check_order() && candidate.bit_order() == oracle.bit_order(),
               "the orders after a change of the schedule");
        for (const std::size_t shots : {12U, 1U}) {
            Rows part;
            for (std::size_t shot = 0; shot < shots; ++shot) part.push_back(rows[(shot + 1U) % rows.size()]);
            expect(decode_flat(candidate, flatten(part), shots, 7, 1) == single_decodes(oracle, part),
                   "the batch after a change of the schedule");
            // A batch below the engine's width runs shot by shot.
            expect(candidate.last_flat_batch_used_native_for_test() != candidate.prepared_per_shot_route(shots),
                   "the route after a change of the schedule");
        }
    }
    // The engine's single shot under an order.
    const std::vector<int> order{2, 0, 1};
    BpSetting ordered;
    ordered.order = &order;
    auto oracle = make_bp<T>(pcm, priors, kSerial[0], ordered);
    oracle.set_backend_request("scalar");
    std::vector<T> posteriors;
    const Batch expected = single_decodes(oracle, {syndrome_row(1)}, &posteriors);
    const ldpc::bp_detail::BpPlan plan(pcm, kSerial[0]);
    const Bytes input = syndrome_row(1);
    EngineCall<T> call(plan, plan, pcm, priors, order, true, input, 1, 7);
    call.args.max_iterations = 5;
    bps::ScalarWorkspace<T> scalar;
    bps::VerticalWorkspace<T> vertical;
    call.executor.run_single_shot(call.args, scalar, vertical);
    call.finish();
    expect(call.batch == expected && std::memcmp(call.posteriors.data(), posteriors.data(), 7U * sizeof(T)) == 0,
           "a single shot under an order");
}

// ---------------------------------------------------------------------------
// Which calls the engine takes
// ---------------------------------------------------------------------------

void check_admission() {
    const ldpc::PCM pcm = ldpc_test::hamming_pcm();
    const Rows rows = syndromes();
    const Bytes input = flatten(rows);
    // One worker makes the call one claim, whatever the host's count of processors.
    const auto check = [&](const std::string& label, BpSchedule schedule, bool native, auto&& configure) {
        const auto make = [&] {
            auto decoder = make_bp<float>(pcm, hamming_priors(), schedule);
            configure(decoder);
            return decoder;
        };
        auto single = make();
        const Batch expected = single_decodes(single, rows);
        auto nested = make();
        Rows corrections;
        std::vector<int> iterations;
        nested.batch_decode(rows, corrections, &iterations, 2);
        expect(flatten(corrections) == expected.output && iterations == expected.iterations, label + ": nested rows");
        auto candidate = make();
        expect(decode_flat(candidate, input, rows.size(), 7, 1) == expected, label + ": flat rows");
        expect(candidate.last_flat_batch_used_native_for_test() == native, label + ": whether the engine runs");
    };
    for (const BpSchedule schedule : {BpSchedule::Flooding, BpSchedule::SingleScanFlooding, kSerial[0], kSerial[1]}) {
        check("schedule " + std::to_string(static_cast<int>(schedule)), schedule, true, [](auto&) {});
    }
    check("product sum", BpSchedule::SingleScanFlooding, false,
          [](auto& decoder) { decoder.set_check_update(BpCheckUpdate::ProductSum); });
    check("no early end", BpSchedule::SingleScanFlooding, true, [](auto& decoder) { decoder.check_syndrome = false; });
    check("clamp", BpSchedule::SingleScanFlooding, true, [](auto& decoder) { decoder.set_min_sum_clamp(20.0F); });
    check("layer checkpoints", kSerial[0], false, [](auto& decoder) { decoder.set_serial_layer_checkpoints(true); });

    // The engine and the single shots use one pool of workers.
    auto pooled = make_bp<float>(pcm, hamming_priors(), BpSchedule::SingleScanFlooding);
    (void)decode_flat(pooled, input, rows.size(), 7, 2);
    const int workers = pooled.batch_worker_pool_size();
    const std::uint64_t growth = pooled.batch_worker_pool_growth_count();
    expect(workers > 0 && pooled.native_batch_scratch_capacity_for_test() > 0, "the engine's batch fills the pool");
    pooled.set_check_update(BpCheckUpdate::ProductSum);
    (void)decode_flat(pooled, input, rows.size(), 7, 2);
    expect(!pooled.last_flat_batch_used_native_for_test() && pooled.batch_worker_pool_size() == workers &&
               pooled.batch_worker_pool_growth_count() == growth,
           "a batch of product sum uses the same pool");

    // A call whose every claim is below the crossover runs shot by shot. The decoder predicts it.
    auto decoder = make_bp<float>(pcm, hamming_priors(), kSerial[0]);
    for (const std::size_t shots : {6U, 7U, 12U, 24U, 36U, 48U, 96U}) {
        Rows nonzero;
        for (std::size_t shot = 0; shot < shots; ++shot) nonzero.push_back(syndrome_row(1U + shot % 7U));
        for (const int threads : {1, 2, 3, 6}) {
            const std::string label = std::to_string(shots) + " shots, " + std::to_string(threads) + " threads";
            (void)decode_flat(decoder, flatten(nonzero), shots, 7, threads);
            const bool native = decoder.last_flat_batch_used_native_for_test();
            expect(native != decoder.prepared_batch_per_shot_route(shots, threads, false), label + ": the prediction");
            expect(native || threads != 1 || shots < decoder.per_shot_crossover(), label + ": one claim is admitted");
        }
    }
}

// ---------------------------------------------------------------------------
// Pipelines
// ---------------------------------------------------------------------------

const std::vector<float> kRepairProbabilities{0.09209409F, 0.27397278F, 0.24760133F, 0.09483250F,
                                              0.25210765F, 0.27233842F, 0.09242882F};

ldpc::PCM repair_observables() { return ldpc_test::pcm_from_rows(7, {{0, 2, 4, 6}, {1, 2, 5, 6}}); }

ldpc::BpOptions<float> repair_options(int max_iterations, BpCheckUpdate update = BpCheckUpdate::MinSum,
                                      BpSchedule schedule = BpSchedule::SingleScanFlooding) {
    ldpc::BpOptions<float> options;
    options.max_iterations = max_iterations;
    options.schedule = schedule;
    options.check_update = update;
    return options;
}

// The nested rows of a pipeline are the oracle of its flat ones.
template <typename Decoder>
Batch nested_rows(Decoder& decoder, const Rows& rows, bool logical) {
    Rows corrections;
    Batch batch;
    if (logical) decoder.batch_decode_logical(rows, corrections, &batch.iterations, 2);
    else decoder.batch_decode(rows, corrections, &batch.iterations, 2);
    batch.output = flatten(corrections);
    return batch;
}

template <typename Decoder>
void check_pipeline(const std::string& name) {
    const ldpc::PCM pcm = ldpc_test::hamming_pcm();
    const Rows rows = syndromes();
    struct Case {
        const char* name;
        int max_iterations;
        BpCheckUpdate update;
        bool native;
    };
    for (const Case& set : {Case{"min sum", 1, BpCheckUpdate::MinSum, true},
                            Case{"product sum", 1, BpCheckUpdate::ProductSum, false},
                            Case{"no round", 0, BpCheckUpdate::MinSum, false}}) {
        for (const bool logical : {false, true}) {
            const std::string label = name + ", " + set.name + (logical ? ", logical" : ", physical");
            const auto make = [&] {
                Decoder decoder(pcm, kRepairProbabilities, repair_options(set.max_iterations, set.update));
                if (logical) decoder.set_logical_observables(repair_observables());
                return decoder;
            };
            auto oracle = make();
            auto candidate = make();
            const Batch expected = nested_rows(oracle, rows, logical);
            expect(decode_flat(candidate, flatten(rows), rows.size(), logical ? 2 : 7, 2, logical) == expected,
                   label + ": rows");
            expect(oracle.last_batch_bp_failed_shots() != 0 &&
                       candidate.last_batch_bp_failed_shots() == oracle.last_batch_bp_failed_shots(),
                   label + ": repaired shots");
            expect(FlatBatchAccess::last_flat_batch_used_native(candidate) == set.native &&
                       FlatBatchAccess::last_flat_batch_exceptional_reruns(candidate) == 0,
                   label + ": the engine and its reruns");
        }
    }
    // A clone, and a clone of it, start from the priors of the first decoder.
    Decoder original(pcm, kRepairProbabilities, repair_options(1));
    Decoder child(original, typename Decoder::CloneTag{});
    Decoder grandchild(child, typename Decoder::CloneTag{});
    const Batch expected = nested_rows(original, rows, false);
    for (Decoder* clone : {&child, &grandchild}) {
        expect(nested_rows(*clone, rows, false) == expected &&
                   clone->last_batch_bp_failed_shots() == original.last_batch_bp_failed_shots(),
               name + ": a clone");
    }
}

// Shot 0 is zero and no other, so a claim that reads the flag of another claim's shot publishes a zero correction.
template <template <typename> class Decoder, typename T>
void check_claim_local_flags(const std::string& name) {
    constexpr std::size_t kShots = 16;
    Rows rows{syndrome_row(0)};
    for (std::size_t shot = 1; shot < kShots; ++shot) rows.push_back(syndrome_row(1U + (shot - 1U) % 7U));
    for (const BpSchedule schedule : {BpSchedule::Flooding, kSerial[0]}) {
        ldpc::BpOptions<T> options;
        options.max_iterations = 1;
        options.schedule = schedule;
        const auto make = [&] {
            return Decoder<T>(ldpc_test::hamming_pcm(), std::vector<T>(7, static_cast<T>(0.1)), options);
        };
        auto oracle = make();
        Batch expected;
        for (const Bytes& row : rows) {
            const Bytes& decoded = oracle.decode(row);
            expected.output.insert(expected.output.end(), decoded.begin(), decoded.end());
            expected.iterations.push_back(oracle.last_iters());
        }
        for (int threads = 1; threads <= 4; ++threads) {
            auto candidate = make();
            expect(decode_flat(candidate, flatten(rows), kShots, 7, threads) == expected,
                   name + ", " + lane_name<T>() + ", " + std::to_string(threads) + " threads: zero flags of a claim");
        }
    }
}

// An ensemble of one member with a repair is the pipeline of its order.
template <typename Pipeline, typename EnsemblePipeline, typename Invocations>
void check_one_member(const std::string& name, Invocations&& invocations) {
    const ldpc::PCM pcm = ldpc_test::hamming_pcm();
    const Rows rows = syndromes();
    const std::vector<int> order{0, 1, 2};
    Pipeline oracle(pcm, kRepairProbabilities, repair_options(1, BpCheckUpdate::MinSum, kSerial[0]), {}, nullptr,
                    &order);
    oracle.set_logical_observables(repair_observables());
    ldpc::SerialEnsembleMember member;
    member.axis = ldpc::SerialEnsembleAxis::HorizontalChecks;
    member.order = order;
    ldpc::SerialEnsembleOptions<float> options;
    options.bp = repair_options(1);
    EnsemblePipeline candidate(pcm, kRepairProbabilities, {member}, options);
    candidate.set_logical_observables(repair_observables());
    const Bytes input = flatten(rows);
    Bytes output(rows.size() * 2U, 0xA5U);
    FlatBatchAccess::decode(candidate, ldpc::detail::make_syndrome_rows(input.data(), 3, rows.size(), 3),
                            ldpc::detail::make_mutable_rows(output.data(), 2, rows.size(), 2), nullptr, nullptr,
                            nullptr, nullptr, 2, true, static_cast<const ldpc::PackedSyndromeRows*>(nullptr));
    expect(output == nested_rows(oracle, rows, true).output, name + ": one member, rows");
    expect(invocations(candidate) == oracle.last_batch_bp_failed_shots(), name + ": one member, repaired shots");
}

void check_repair_scratch() {
    using Scratch = ldpc::detail::MaintainedRepairBatchScratch<float>;
    constexpr std::size_t kInterframeBytes = 12345;
    Scratch scratch;
    scratch.ensure(ldpc::detail::kMaintainedRepairBatchBlockCeiling, 7, kInterframeBytes);
    expect(scratch.retained_bytes() == Scratch::retained_byte_ceiling(7, kInterframeBytes),
           "the ceiling of a repair's buffers");
}

// ---------------------------------------------------------------------------
// Values at the edge of the floating formats
// ---------------------------------------------------------------------------

// A run that overflows or forms a NaN marks the shots of its claim and no other. The caller's flags come back.
template <typename T>
void check_claim_probe() {
    const std::string label = std::string("claim probe, ") + lane_name<T>();
    std::array<std::uint8_t, 4> marks{0xEE, 0xEE, 0xEE, 0xEE};
    const int ids[2] = {1, 3};
    bps::EngineArgs<T> args;
    args.exceptional_out = marks.data();
    args.shot_ids = ids;
    args.shot_count = 2;
    const auto probe = [&](const std::string& what, int held, std::uint8_t mark, auto&& work) {
        std::feclearexcept(FE_INVALID | FE_OVERFLOW);
        std::feraiseexcept(held);
        ldpc::bp_detail::run_native_detecting_exceptional(args, [&] {
            marks[1] = marks[3] = 0U;
            work();
        });
        expect(marks == std::array<std::uint8_t, 4>{0xEE, mark, 0xEE, mark}, label + ", " + what + ": marks");
        expect(std::fetestexcept(FE_INVALID | FE_OVERFLOW) == held, label + ", " + what + ": flags");
        std::feclearexcept(FE_INVALID | FE_OVERFLOW);
    };
    probe("overflow", 0, 1U, [] {
        volatile T edge = std::numeric_limits<T>::max();
        edge = edge * T(2);
    });
    probe("not a number", 0, 1U, [] {
        volatile T infinite = std::numeric_limits<T>::infinity();
        infinite = infinite - infinite;
    });
    probe("finite", FE_INVALID, 0U, [] {});
}

// Priors at the prior bound and an offset above the message bound of seven checks (bp_numerics.hpp). Every message is
// zero, the posteriors are the loaded priors, and every route publishes that finite payload without a rerun. The
// pipelines repair from it.
void check_extreme_values() {
    const ldpc::PCM pcm = ldpc_test::pcm_from_rows(5, {{}, {1}, {0, 1}, {1, 4}, {1, 2}, {0, 2, 3}, {0, 1, 2, 4}});
    const ldpc::PCM observables = ldpc_test::pcm_from_rows(5, {{0, 2, 4}, {1, 3}});
    std::vector<float> priors;
    for (const std::uint32_t word : {0x7d000001U, 0x7f000000U, 0x7f000000U, 0xe0000000U, 0x3f800000U}) {
        priors.push_back(std::bit_cast<float>(word));
    }
    const std::vector<std::uint32_t> loaded{0x7d000001U, 0x7dffffffU, 0x7dffffffU, 0xe0000000U, 0x3f800000U};
    const Bytes syndrome{1, 0, 0, 0, 0, 1, 1}, bits{0, 0, 0, 1, 0};
    const double offset = static_cast<double>(1.0e37F);
    const auto words = [](const auto& posteriors) {
        std::vector<std::uint32_t> found;
        for (const auto value : posteriors) found.push_back(std::bit_cast<std::uint32_t>(static_cast<float>(value)));
        return found;
    };

    BpSetting set{4, 1, offset};
    auto maintained = make_bp<float>(pcm, priors, BpSchedule::SingleScanFlooding, set);
    expect(maintained.decode(syndrome) == bits && maintained.last_iters() == 4 && !maintained.last_converged() &&
               words(maintained.decoding_llrs) == loaded,
           "extreme values: BpDecoder");

    ldpc::BpOptions<float> options = repair_options(4);
    options.min_sum_offset = static_cast<float>(offset);
    const auto check_pipeline = [&](const std::string& name, auto&& pipeline) {
        pipeline.update_llrs(std::span<const float>(priors));
        pipeline.set_logical_observables(observables);
        struct Case {
            Bytes syndrome, bits, logical;
        };
        for (const Case& shot : {Case{{0, 1, 0, 0, 0, 0, 0}, {1, 1, 1, 0, 1}, {1, 1}},
                                 Case{{0, 0, 1, 1, 0, 0, 0}, {1, 0, 0, 1, 1}, {0, 1}}}) {
            const auto repaired = [&] {
                return pipeline.last_iters() == 4 && !pipeline.last_converged_bp() && pipeline.last_converged();
            };
            expect(pipeline.decode(shot.syndrome) == shot.bits && repaired(), name + ": bits");
            expect(pipeline.decode_logical(shot.syndrome) == shot.logical && repaired(), name + ": logical row");
            constexpr std::size_t kShots = 4;
            const Batch physical{repeated(shot.bits, kShots), std::vector<int>(kShots, 4), {}},
                projected{repeated(shot.logical, kShots), std::vector<int>(kShots, 4), {}};
            const Bytes block = repeated(shot.syndrome, kShots);
            expect(decode_flat(pipeline, block, kShots, 5, 2) == physical &&
                       pipeline.last_batch_bp_failed_shots() == kShots,
                   name + ": batch");
            expect(decode_flat(pipeline, block, kShots, 2, 2, true) == projected &&
                       pipeline.last_batch_bp_failed_shots() == kShots,
                   name + ": logical batch");
        }
    };
    const std::vector<float> placeholder(5, 0.1F);
    check_pipeline("extreme values, BP+LSD", ldpc::BpLsdDecoder<float>(pcm, placeholder, options));
    check_pipeline("extreme values, BP+OSD", ldpc::BpOsdDecoder<float>(pcm, placeholder, options));

    // One shot, and the fewest that the engine takes.
    for (const std::size_t shots : {std::size_t{1}, std::max<std::size_t>(1, maintained.per_shot_crossover())}) {
        const Batch expected{repeated(bits, shots), std::vector<int>(shots, 4), Bytes(shots, 0U)};
        expect(decode_flat(maintained, repeated(syndrome, shots), shots, 5, 1) == expected &&
                   maintained.last_flat_batch_used_native_for_test() != maintained.prepared_per_shot_route(shots) &&
                   maintained.last_flat_batch_exceptional_reruns_for_test() == 0,
               "extreme values: a flat batch of BpDecoder");
    }
    expect(maintained.last_flat_batch_used_native_for_test(), "extreme values: the engine takes its fewest shots");
}

}  // namespace

int main() {
    check_serial_orders<float>();
    check_serial_orders<double>();
    check_integer_orders<std::int8_t>();
    check_integer_orders<std::int16_t>();
    check_order_changes<float>();
    check_order_changes<double>();
    check_admission();
    check_pipeline<ldpc::BpLsdDecoder<float>>("BP+LSD");
    check_pipeline<ldpc::BpOsdDecoder<float>>("BP+OSD");
    check_claim_local_flags<ldpc::BpLsdDecoder, float>("BP+LSD");
    check_claim_local_flags<ldpc::BpLsdDecoder, double>("BP+LSD");
    check_claim_local_flags<ldpc::BpOsdDecoder, float>("BP+OSD");
    check_claim_local_flags<ldpc::BpOsdDecoder, double>("BP+OSD");
    check_one_member<ldpc::BpLsdDecoder<float>, ldpc::EnsembleLsdDecoder<float>>(
        "BP+LSD", [](const auto& decoder) { return decoder.lsd_invocations(); });
    check_one_member<ldpc::BpOsdDecoder<float>, ldpc::EnsembleOsdDecoder<float>>(
        "BP+OSD", [](const auto& decoder) { return decoder.osd_invocations(); });
    check_repair_scratch();
    check_claim_probe<float>();
    check_claim_probe<double>();
    check_extreme_values();
    return ldpc_test::finish();
}
