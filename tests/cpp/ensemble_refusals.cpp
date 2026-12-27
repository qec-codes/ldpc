// ensemble_refusals.cpp: the options, members and priors that the constructors of an ensemble refuse.
//
// SerialScheduleEnsemble, EnsembleLsdDecoder and EnsembleOsdDecoder refuse each with one sentence, and of two faults
// they name the same. A build with CUDA holds the CUDA ensemble to the same sentences. The int8 stores of the ensemble
// and of the plain decoder admit the same normalisations. What the keywords of Python reach is in
// tests/ensembles/test_ensemble_refusals.py.

#include "support/check.hpp"
#include "support/pcm_fixtures.hpp"

#include "ldpc/decoders/bp/cpu/simd/bp_simd_decoder.hpp"
#include "ldpc/decoders/ensemble/serial_ensemble_validation.hpp"
#include "ldpc/decoders/ensemble/serial_schedule_ensemble.hpp"
#include "ldpc/decoders/pipelines/ensemble_lsd_decoder.hpp"
#include "ldpc/decoders/pipelines/ensemble_osd_decoder.hpp"
#ifdef LDPC_HAS_CUDA
#include "ldpc/decoders/ensemble/gpu/ensemble_decoder.hpp"

#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace ldpc;
using ldpc_test::expect, ldpc_test::refusal;

namespace {

const PCM kPcm = ldpc_test::hamming_pcm();

SerialEnsembleMember member(SerialEnsembleAxis axis, int count) {
    SerialEnsembleMember result;
    result.axis = axis;
    result.order.resize(static_cast<std::size_t>(count));
    std::iota(result.order.begin(), result.order.end(), 0);
    return result;
}

const SerialEnsembleMember kChecks = member(SerialEnsembleAxis::HorizontalChecks, kPcm.check_count);

// The refusal of all three classes, or "" where they take the options.
template <typename T>
std::string refusal_of(const SerialEnsembleOptions<T>& options, const std::vector<SerialEnsembleMember>& members) {
    const std::vector<T> priors(static_cast<std::size_t>(kPcm.bit_count), T(0.05));
    const std::string bare = refusal([&] { SerialScheduleEnsemble<T> decoder(kPcm, priors, members, options); });
    const std::string lsd = refusal([&] { EnsembleLsdDecoder<T> decoder(kPcm, priors, members, options); });
    const std::string osd = refusal([&] { EnsembleOsdDecoder<T> decoder(kPcm, priors, members, options); });
    expect(bare == lsd && bare == osd, "three classes, but: " + bare + " / " + lsd + " / " + osd);
    return bare;
}

bool cuda_device() {
    int devices = 0;
#ifdef LDPC_HAS_CUDA
    if (cudaGetDeviceCount(&devices) != cudaSuccess) devices = 0;
    if (devices == 0) std::cout << "the CUDA ensemble is left out: no device\n";
#endif
    return devices > 0;
}

template <typename Enum>
void set_invalid(Enum& field) {
    static_assert(std::is_enum_v<Enum>);
    field = static_cast<Enum>(99);
}

// One wrong setting, or two of which the message names the first. The CUDA ensemble has the settings marked `both`.
void check_options() {
    using Options = SerialEnsembleOptions<float>;
    using Members = std::vector<SerialEnsembleMember>;
    struct Case {
        std::function<void(Options&, Members&)> change;
        std::string sentence;
        bool both = true;
    };
    const std::string count = "serial ensemble: ensemble_size must be in [1, 128]";
    const std::string limit = "correction_limit must be in [1, ensemble_size]";
    const std::string steps = "serial ensemble requires full-iteration syndrome checkpoints";
    const std::vector<Case> cases{
        {[](Options&, Members&) {}, ""},
        {[](Options&, Members& m) { m.pop_back(); }, ""},
        {[](Options&, Members& m) { m.clear(); }, count},
        {[](Options& o, Members& m) { m.assign(129, kChecks); o.correction_limit = 199; }, count},
        {[](Options& o, Members&) { o.correction_limit = 0; }, limit},
        {[](Options& o, Members&) { o.correction_limit = 3; }, limit},
        {[](Options& o, Members&) { o.bp.max_iterations = 0; }, "serial ensemble max_iterations must be positive"},
        {[](Options& o, Members&) { o.bp.max_iterations = INT_MAX; },
         "serial ensemble max_iterations must be below INT_MAX"},
        {[](Options& o, Members&) { o.bp.check_syndrome = false; }, steps},
        {[](Options& o, Members&) { o.bp.syndrome_check_interval = 2; }, steps},
        {[](Options& o, Members&) { o.bp.check_update = BpCheckUpdate::ProductSum; }, "an ensemble takes min-sum only"},
        {[](Options& o, Members&) { set_invalid(o.score_arithmetic); },
         "serial ensemble has an invalid score arithmetic"},
        {[](Options&, Members& m) { set_invalid(m[1].axis); }, "serial ensemble member has an invalid schedule axis"},
        {[](Options&, Members& m) { m[1].order.pop_back(); }, "serial ensemble member order has the wrong dimension"},
        {[](Options&, Members& m) { m[1].order.back() = kPcm.check_count; },
         "serial ensemble member order contains an out-of-range index"},
        {[](Options&, Members& m) { m[1].order.back() = m[1].order.front(); },
         "serial ensemble member order contains a duplicate index"},
        {[](Options& o, Members&) { set_invalid(o.node_lane_mode); },
         "serial ensemble has an invalid node-lane mode", false},
        {[](Options& o, Members&) { set_invalid(o.chunk_byte_budget); },
         "serial ensemble has an invalid chunk byte budget", false},
        {[](Options& o, Members&) { set_invalid(o.simd_mode); }, "serial ensemble has an invalid SIMD mode", false},
        {[](Options& o, Members&) { set_invalid(o.execution_policy); },
         "serial ensemble has an invalid execution policy", false},
        {[](Options& o, Members&) { set_invalid(o.convergence_check); },
         "serial ensemble has an invalid convergence check policy", false},
        {[](Options& o, Members&) { o.simd_mode = SerialEnsembleSimdMode::Force;
                                    o.backend_forced = true;
                                    o.backend_cap = runtime::CpuSimdBackend::Scalar; },
         "forced serial-ensemble SIMD is unavailable in this build or CPU", false},
        {[](Options& o, Members&) { set_invalid(o.simd_mode); set_invalid(o.node_lane_mode); },
         "serial ensemble has an invalid SIMD mode", false},
        {[](Options& o, Members&) { o.bp.max_iterations = 0; set_invalid(o.node_lane_mode); },
         "serial ensemble max_iterations must be positive", false}};
    [[maybe_unused]] const bool device = cuda_device();
    for (const auto& [change, sentence, both] : cases) {
        Options options;
        options.bp.max_iterations = 4;
        Members members{kChecks, kChecks};
        change(options, members);
        const std::string message = refusal_of(options, members);
        expect(message == sentence, "the options are refused with: " + message + ", not: " + sentence);
#ifdef LDPC_HAS_CUDA
        if (!both || !device) continue;
        const std::vector<float> llrs(static_cast<std::size_t>(kPcm.bit_count), 1.0F);
        std::string cuda;
        try {
            SerialScheduleEnsembleGpu<float> decoder(kPcm, llrs, members, options.bp, options.correction_limit,
                                                     GpuOptions{}, options.score_arithmetic);
        } catch (const std::invalid_argument& error) {
            cuda = error.what();
        }
        expect(cuda == sentence, "the CUDA ensemble says: " + cuda + ", not: " + sentence);
#endif
    }
}

// The members start from one finite number for each bit, a probability or a log-likelihood ratio.
void check_channels() {
    using Channel = BpChannelInput<float>;
    SerialEnsembleOptions<float> options;
    options.bp.max_iterations = 4;
    for (const bool ratios : {false, true}) {
        const auto message = [&](float last, int more) {
            std::vector<float> values(static_cast<std::size_t>(kPcm.bit_count + more), 0.25F);
            values.back() = last;
            const Channel channel = ratios ? Channel::from_llrs(values) : Channel::from_probabilities(values);
            return refusal([&] { SerialScheduleEnsemble<float> decoder(kPcm, channel, {kChecks, kChecks}, options); });
        };
        const std::string name = ratios ? "channel LLR values" : "channel probabilities";
        expect(message(0.25F, 0).empty(), name + ": one finite number for each bit");
        for (const float last : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
            expect(message(last, 0) == name + " must be finite", name + ": a number that is not finite");
        }
        for (const int more : {-1, 1}) {
            expect(message(0.25F, more) == "channel input size does not match bit_count", name + ": the length");
        }
    }
}

// An order of more entries than two blocks of the check's bitmap. Its first fault is the one named.
void check_long_orders() {
    constexpr int kCount = 131073;
    const PCM pcm(kCount, 1, std::vector<int>(kCount + 1, 0), {});
    const SerialEnsembleMember identity = member(SerialEnsembleAxis::HorizontalChecks, kCount);
    const auto message = [&](const std::vector<SerialEnsembleMember>& members) {
        SerialEnsembleOptions<float> options;
        options.bp.max_iterations = 4;
        return refusal([&] { validate_serial_ensemble_configuration(options, members, pcm); });
    };
    SerialEnsembleMember reversed = identity, twice = identity, outside = identity;
    std::reverse(reversed.order.begin(), reversed.order.end());
    twice.order[70000] = outside.order[90000] = 0;
    twice.order[90000] = outside.order[70000] = kCount;
    expect(message({identity, reversed}).empty(), "two long orders");
    expect(message({twice}) == "serial ensemble member order contains a duplicate index", "a duplicate first");
    expect(message({outside}) == "serial ensemble member order contains an out-of-range index", "a wrong index first");
}

// 0 stands for the factor 1 in Q0.15, so a factor that rounds to 0 is refused, as is one above 1.
template <typename T>
void check_int8_normalisation() {
    const std::vector<double> priors(static_cast<std::size_t>(kPcm.bit_count), double(T(0.05)));
    const std::vector<std::pair<T, bool>> factors{
        {T(1.25), false}, {std::nextafter(T(1), T(2)), false}, {T(0), false}, {T(-1), false},
        {std::numeric_limits<T>::infinity(), false}, {std::numeric_limits<T>::quiet_NaN(), false},
        {T(1e-6), false}, {T(0x1p-16), false}, {std::nextafter(T(0x1p-16), T(1)), true}, {T(0x1p-15), true},
        {T(0.75), true}, {T(1 - 0x1p-16), true}, {T(1), true}};
    for (const auto& [factor, admitted] : factors) {
        const std::string where = "factor " + std::to_string(factor) + " at int8";
        for (const bool rows : {true, false}) {
            const std::string plain = refusal([&, factor = factor] {
                BpSimdDecoder<std::int8_t> decoder(kPcm, priors, false, 4, 3, 0, 1, 0, double(factor),
                                                   rows ? BpSchedule::SerialHorizontalCheckwise
                                                        : BpSchedule::SerialVerticalBitwise);
            });
            expect(plain.empty() == admitted, where + ", the plain decoder: " + plain);
            for (const std::size_t count : {1U, 2U}) {
                SerialEnsembleOptions<T> options;
                options.bp.max_iterations = 4;
                options.bp.min_sum_normalization = factor;
                options.message_precision = SerialEnsembleMessagePrecision::Int8;
                options.message_frac_bits = 3;
                options.backend_forced = true;
                options.backend_cap = runtime::CpuSimdBackend::Scalar;
                const std::string message = refusal_of(
                    options, std::vector<SerialEnsembleMember>(
                                 count, rows ? kChecks : member(SerialEnsembleAxis::VerticalBits, kPcm.bit_count)));
                expect(message.empty() == admitted, where + ", the ensemble: " + message);
            }
        }
        if (admitted) {
            const std::int32_t code = bpsimd::normalization_q15(double(factor));
            // 32767 at most: a greater code would raise the greatest message, 127, to 128.
            expect(code == ensemble_simd::fixed_point_normalization_q15(double(factor)) &&
                       (code == 0) == (factor == T(1)) && code >= 0 && code <= 32767,
                   where + ": the code");
        }
    }
}

}  // namespace

int main() {
    check_options();
    check_channels();
    check_long_orders();
    check_int8_normalisation<float>();
    check_int8_normalisation<double>();
    return ldpc_test::finish();
}
