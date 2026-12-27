// A marked sector owner's pass plan retains its certified sector independently of
// the enclosing model. Real shared_ptr destruction and option reconstruction are
// checked before and after worker growth; decoding uses a certified outer window.
// Serial builds and processes skip only the named terminal-worker growth band.
#include "support/check.hpp"

#include "ldpc/decoders/sector/sector_decoder.hpp"
#include "ldpc/decoders/core/detail/smt_worker_rule.hpp"
#include "ldpc/decoders/window/window_inner.hpp"
#ifdef LDPC_TEST_SECTOR_CUDA
#include "ldpc/decoders/sector/gpu/sector_decoder.hpp"
#include "ldpc/decoders/window/gpu/window_decoder.hpp"
#include <cuda_runtime.h>
#endif
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ldpc;
using ldpc_test::expect, ldpc_test::finish;

namespace {
const std::string refusal =
    "sector: proof='logical_sector' needs window_proof_model (_window_proof_model in Python) for a window's model: "
    "its proof scope is certified at construction against the enclosing whole SectorModel; "
    "supply that model to construct or revalidate";
template <typename F> void refuses(F&& call) {
    try { call(); expect(false, "construction or validation accepts a consumed certificate"); }
    catch (const std::runtime_error& e) { expect(e.what() == refusal, "exact missing-certificate sentence"); }
}

#ifndef LDPC_TEST_SECTOR_CUDA
bool terminal_worker_growth_available() {
#ifdef _OPENMP
    // The pool's cap is the process budget, and a CPU window runs one worker a physical core
    // (window_decoder.hpp call_width): both must admit a second worker for the pool to grow.
    if (runtime::hardware_worker_budget() > 1 && omp_get_max_threads() > 1 && omp_get_thread_limit() > 1 &&
        ldpc::detail::one_worker_a_core(4) > 1)
        return true;
    std::cout << "sector proof scope: terminal-worker growth: SKIP (process, OpenMP or physical-core budget admits one worker)\n";
#else
    std::cout << "sector proof scope: terminal-worker growth: SKIP (build without OpenMP)\n";
#endif
    return false;
}
#endif

struct Fixture {
    SectorModelInput input;
    PCM pcm, logical;
    std::vector<std::uint8_t> shots;
    Fixture() {
        input.detector_count = 24;
        input.observable_count = 1;
        for (int row = 0; row < 24; ++row) input.detector_sector.push_back(static_cast<std::uint8_t>(row % 2));
        input.parent_det_ptr = input.parent_obs_ptr = {0};
        std::vector<std::vector<int>> rows(24);
        std::vector<int> obs;
        std::mt19937 rng(31237);
        for (int col = 0; col < 72; ++col) {
            for (int row = 0; row < 24; ++row) {
                if (row / 8 < col % 2 || row / 8 > col % 2 + 1 || rng() % 5 != 0) continue;
                input.parent_det_ind.push_back(row);
                rows[static_cast<std::size_t>(row)].push_back(col);
                if (row == 0) { input.parent_obs_ind.push_back(0); obs.push_back(col); }
            }
            input.parent_det_ptr.push_back(int(input.parent_det_ind.size()));
            input.parent_obs_ptr.push_back(int(input.parent_obs_ind.size()));
            input.probabilities.push_back(.01 + double(rng() % 190) / 1000.);
        }
        std::vector<int> ptr{0}, ind;
        for (const auto& row : rows) { ind.insert(ind.end(), row.begin(), row.end()); ptr.push_back(int(ind.size())); }
        pcm = PCM(24, 72, ptr, ind);
        logical = PCM(1, 72, {0, int(obs.size())}, obs);
        for (int shot = 0; shot < 128; ++shot)
            for (int row = 0; row < 24; ++row) shots.push_back(shot == 0 ? 0U : std::uint8_t(rng() % 2));
    }
};

template <typename Real> void check(SerialEnsembleMessagePrecision precision, bool warm,
                                   [[maybe_unused]] bool require_growth) {
    Fixture fixture;
    auto whole = std::make_shared<const SectorModel>(fixture.input);
    std::weak_ptr<const SectorModel> observer = whole;
    expect(!observer.expired(), "the observer starts alive");
    SectorOptions<Real> options;
    options.proof = SectorProof::LogicalSector;
    options.passes = 3;
    options.iterations_per_sector = 2;
    options.paths = 4;
    options.stop_at_first_valid_path = false;
    options.interface_rule = SectorInterfaceRule::MinSum;
    options.message_precision = precision;
    options.window_proof_model = whole;
    std::vector<int> rounds;
    for (int row = 0; row < 24; ++row) rounds.push_back(row / 8);
    auto plan = std::make_shared<WindowPlan>(fixture.pcm, rounds, 3, 2, 1);
#ifdef LDPC_TEST_SECTOR_CUDA
    using Decoder = gpu::SectorDecoderT<Real>;
    gpu::SectorExecution execution;
    execution.chunk_shots = 8;
#else
    using Decoder = SectorDecoder<Real>;
#endif
    std::vector<std::unique_ptr<Decoder>> owners;
    std::vector<std::shared_ptr<const SectorModel>> locals;
    for (const auto& slice : ldpc::window_detail::slices(*plan)) {
        SectorModelInput in;
        in.detector_count = int(slice.rows.size());
        in.observable_count = 1;
        in.logical_sector = 0;
        std::vector<int> row_map(24, -1);
        for (std::size_t row = 0; row < slice.rows.size(); ++row) {
            row_map[static_cast<std::size_t>(slice.rows[row])] = int(row);
            in.detector_sector.push_back(fixture.input.detector_sector[static_cast<std::size_t>(slice.rows[row])]);
        }
        in.parent_det_ptr = in.parent_obs_ptr = {0};
        for (int column : slice.columns) {
            const auto col = static_cast<std::size_t>(column);
            in.probabilities.push_back(fixture.input.probabilities[col]);
            for (int k = fixture.input.parent_det_ptr[col]; k < fixture.input.parent_det_ptr[col + 1]; ++k) {
                const int row = row_map[static_cast<std::size_t>(fixture.input.parent_det_ind[static_cast<std::size_t>(k)])];
                if (row >= 0) in.parent_det_ind.push_back(row);
            }
            for (int k = fixture.input.parent_obs_ptr[col]; k < fixture.input.parent_obs_ptr[col + 1]; ++k)
                in.parent_obs_ind.push_back(fixture.input.parent_obs_ind[static_cast<std::size_t>(k)]);
            in.parent_det_ptr.push_back(int(in.parent_det_ind.size()));
            in.parent_obs_ptr.push_back(int(in.parent_obs_ind.size()));
        }
        locals.push_back(std::make_shared<const SectorModel>(in));
#ifdef LDPC_TEST_SECTOR_CUDA
        owners.push_back(std::make_unique<Decoder>(locals.back(), options, execution));
#else
        owners.push_back(std::make_unique<Decoder>(locals.back(), options));
#endif
    }
    auto& inner = *owners.front();
    const auto& local = locals.front();
#ifdef LDPC_TEST_SECTOR_CUDA
    std::vector<Decoder*> inners;
    for (const auto& owner : owners) inners.push_back(owner.get());
    gpu::SlidingWindowDecoder<Real> outer(plan, inners, &fixture.logical, 8, whole.get());
    const auto validate = [&](const auto& opts) { Decoder::validate_preparation(local, opts, execution); };
    const auto construct = [&](const auto& opts) { Decoder fresh(local, opts, execution); };
#else
    if (precision == SerialEnsembleMessagePrecision::Int16) {
        // A second one-shot call uses exactly the same column projection,
        // after construction has released the enclosing proof model.
        const auto checks = static_cast<std::size_t>(local->detector_count());
        const auto bits = static_cast<std::size_t>(local->input_parent_count());
        std::vector<std::uint8_t> row(checks), out(bits);
        for (int k = 0; k < local->parent_det_ptr()[1]; ++k)
            row[static_cast<std::size_t>(local->parent_det_ind()[static_cast<std::size_t>(k)])] ^= 1U;
        for (int i = 0; i < 2; ++i)
            detail::SectorWindowAccess::decode(inner, {row.data(), checks, 1, checks},
                                               {out.data(), bits, 1, bits}, 1);
        expect(inner.counters().reused_iterations == 0, "a window inner bypasses the marginal table");
    }
    std::vector<std::unique_ptr<WindowInner>> inners;
    for (const auto& owner : owners) inners.push_back(make_window_inner(*owner));
    WindowDecoder outer(plan, std::move(inners), 128, &fixture.logical, whole.get());
    const auto validate = [&](const auto& opts) { Decoder::validate_preparation(local, opts); };
    const auto construct = [&](const auto& opts) { Decoder fresh(local, opts); };
#endif
    const auto decode = [&] {
        std::vector<std::uint8_t> result(128), status(128);
#ifdef LDPC_TEST_SECTOR_CUDA
        outer.batch_decode_flat(fixture.shots, 128, result, true, false);
        status = outer.satisfied();
#else
        outer.batch_decode({fixture.shots.data(), 24, 128, 24}, {result.data(), 1, 128, 1}, status.data(), 4, true);
        if (require_growth) expect(inner.terminal_pool_size() > 0, "the call grows terminal workers");
#endif
        std::size_t satisfied = 0;
        for (std::size_t shot = 0; shot < result.size(); ++shot)
            if (status[shot]) {
                expect(result[shot] == fixture.shots[24 * shot], "logical output obeys independent M s oracle");
                satisfied += shot > 0;
            }
        expect(status[0] && satisfied > 0, "the zero shot and one other at least are satisfied");
        return std::pair{result, status};
    };
    if (warm) (void)decode();
    auto readback = inner.options();
    expect(!readback.window_proof_model, "native options consume the certificate");
    expect(readback.proof == SectorProof::LogicalSector, "the proof enum stays logical_sector");
    refuses([&] { validate(readback); });
    refuses([&] { construct(readback); });
    readback.window_proof_model = whole;
    validate(readback);
    construct(readback);
    readback.window_proof_model.reset();
    options.window_proof_model.reset();
    whole.reset();
    expect(observer.expired(), "the enclosing native model is destroyed while the marked owner lives");
    auto first = decode();
    expect(first == decode(), "decoding and proof flags stay stable after release");
    expect(observer.expired(), "decoding never reacquires the enclosing model");
}
} // namespace

int main() {
#ifdef LDPC_TEST_SECTOR_CUDA
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    const bool require_growth = false;
#else
    const bool require_growth = terminal_worker_growth_available();
#endif
    for (bool warm : {false, true}) {
        for (auto precision : {SerialEnsembleMessagePrecision::Float, SerialEnsembleMessagePrecision::Int16,
                               SerialEnsembleMessagePrecision::Int8}) check<float>(precision, warm, require_growth);
        check<double>(SerialEnsembleMessagePrecision::Float, warm, require_growth);
    }
    return finish();
}
