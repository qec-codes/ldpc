// Guard: the integer tile clears stale float-member posteriors across shots.
// One degree-one check determines the exact posterior without a CUDA oracle.
#include "support/parity_support.hpp"

#include "ldpc/ldpc.hpp"
#include <iostream>
#include <stdexcept>
using namespace ldpc;
template <class T> bool exercise() {
  PCM h(1, 1, {0, 1}, {0});
  std::vector<T> prior{T(0.25)};
  for (auto axis : {SerialEnsembleAxis::HorizontalChecks,
                    SerialEnsembleAxis::VerticalBits}) {
    SerialEnsembleOptions<T> options;
    options.bp.max_iterations = 1;
    options.message_precision = SerialEnsembleMessagePrecision::Int16;
    options.message_frac_bits = 6;
    options.simd_mode = SerialEnsembleSimdMode::Force;
    options.node_lane_mode = SerialEnsembleNodeLaneMode::Off;
    options.vertical_wave_mode = SerialEnsembleVerticalWaveMode::Off;
    std::vector<SerialEnsembleMember> members(2, {axis, {0}});
    SerialScheduleEnsemble<T> decoder(h, BpChannelInput<T>::from_llrs(prior),
                                      members, options);
    for (uint8_t syndrome : {uint8_t(0), uint8_t(1), uint8_t(0)}) {
      const auto correction = decoder.decode({syndrome});
      const T expected = syndrome ? T(-99.75) : T(0.25);
      if (!decoder.last_converged() ||
          correction != std::vector<uint8_t>{syndrome} ||
          decoder.last_iters() != int(syndrome) ||
          decoder.last_posterior_llrs() != std::vector<T>{expected}) {
        std::cerr << "stale integer posterior: sizeof(T)=" << sizeof(T)
                  << " axis=" << int(axis) << " syndrome=" << int(syndrome)
                  << " expected=" << expected
                  << " actual=" << decoder.last_posterior_llrs().at(0) << '\n';
        return false;
      }
    }
  }
  return true;
}
// The selected integer member is the oracle; scalar member decoders never ran.
template <class T> bool exercise_int8() {
  PCM h(2, 2, {0, 2, 4}, {0, 1, 0, 1});
  for (int count : {1, 2}) {
    SerialEnsembleOptions<T> options;
    options.bp.max_iterations = 1;
    options.message_precision = SerialEnsembleMessagePrecision::Int8;
    options.message_frac_bits = 1;
    options.backend_forced = true;
    options.backend_cap = runtime::CpuSimdBackend::Scalar;
    options.node_lane_mode = SerialEnsembleNodeLaneMode::Off;
    std::vector<SerialEnsembleMember> members(
        static_cast<std::size_t>(count),
        {SerialEnsembleAxis::HorizontalChecks, {0, 1}});
    SerialScheduleEnsemble<T> decoder(
        h, BpChannelInput<T>::from_llrs({T(1), T(2)}), members, options);
    for (uint8_t bit : {uint8_t(0), uint8_t(1), uint8_t(0)}) {
      const auto correction = decoder.decode({bit, bit});
      std::vector<T> expected{T(1), T(2)};
      if (bit) {
        const auto &raw = decoder.int8_member_posteriors();
        const int selected = decoder.last_selected_member();
        if (selected < 0 || raw.size() != size_t(count * 2))
          return false;
        for (size_t b = 0; b < 2; ++b)
          expected[b] = T(raw[size_t(selected) * 2 + b]) * T(0.5);
      }
      if (!decoder.last_converged() || (correction[0] ^ correction[1]) != bit ||
          decoder.last_posterior_llrs() != expected) {
        std::cerr << "stale int8 selected posterior: members=" << count
                  << " syndrome=" << int(bit) << " expected=" << expected[0]
                  << ',' << expected[1]
                  << " actual=" << decoder.last_posterior_llrs()[0] << ','
                  << decoder.last_posterior_llrs()[1] << '\n';
        return false;
      }
    }
  }
  return true;
}
int main() {
  // Force needs an available native integer backend; scalar-only builds
  // intentionally skip this route-specific metadata regression.
  try {
    return exercise_int8<float>() && exercise_int8<double>() &&
                   exercise<float>() && exercise<double>()
               ? 0
               : 1;
  } catch (const std::exception &e) {
    const std::string message = e.what();
    if (ldpc_test::is_unavailable_isa_refusal(message)) {
      std::cout << "SKIP: " << message << '\n';
      return 77;
    }
    std::cerr << message << '\n';
    return 1;
  }
}
