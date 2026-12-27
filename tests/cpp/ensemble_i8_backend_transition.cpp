// A previously adopted int8 node lane must not survive a scalar backend cap.
#define LDPC_COMPACT_FINALISER_TESTING 1
#include "ldpc/decoders/ensemble/serial_schedule_ensemble.hpp"
#undef LDPC_COMPACT_FINALISER_TESTING
#include <algorithm>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace ldpc {
struct SerialEnsembleCompactFinaliserTestAccess {
  static bool adopt_node_lane(SerialScheduleEnsemble<float> &decoder) {
    // Replace timing only. The actual runtime/geometry gate still decides
    // whether this CPU can run the node-lane implementation.
    decoder.int8_node_lane_calibration_ = {1, 2, true, false};
    decoder.select_int8_member_backend(true);
    return decoder.int8_node_lane_;
  }
};
} // namespace ldpc
int main() {
  using namespace ldpc;
  const auto capabilities = ensemble_simd::horizontal_backend_capabilities();
  if (!capabilities.avx512_compiled || !capabilities.avx512_runtime) {
    std::cout << "int8 backend transition: SKIP AVX-512 unavailable\n";
    return 77;
  }
  try {
    std::vector<int> ptr{0}, ind;
    std::vector<float> priors;
    for (int row = 0; row < 32; ++row) {
      ind.push_back(2 * row);
      ind.push_back(2 * row + 1);
      ptr.push_back(static_cast<int>(ind.size()));
      priors.push_back(1.f);
      priors.push_back(2.f);
    }
    PCM pcm(32, 64, ptr, ind);
    SerialEnsembleMember member;
    member.order.resize(32);
    std::iota(member.order.begin(), member.order.end(), 0);
    std::vector<SerialEnsembleMember> members(2, member);
    std::reverse(members[1].order.begin(), members[1].order.end());
    SerialEnsembleOptions<float> options;
    options.bp.max_iterations = 3;
    options.message_precision = SerialEnsembleMessagePrecision::Int8;
    options.message_frac_bits = 0;
    options.correction_limit = 2;
    options.backend_forced = true;
    options.backend_cap = runtime::CpuSimdBackend::Avx512;
    SerialScheduleEnsemble<float> decoder(
        pcm, BpChannelInput<float>::from_llrs(priors), members, options);
    if (!SerialEnsembleCompactFinaliserTestAccess::adopt_node_lane(decoder)) {
      std::cout << "int8 backend transition: SKIP node lane unavailable\n";
      return 77;
    }
    // A cap that leaves a forced store no route is refused, and the store
    // keeps the cap and the kernels it had: the same batch, the same backend.
    {
      SerialEnsembleOptions<float> forced_options = options;
      forced_options.simd_mode = SerialEnsembleSimdMode::Force;
      SerialScheduleEnsemble<float> forced(
          pcm, BpChannelInput<float>::from_llrs(priors), members,
          forced_options);
      const std::vector<std::vector<uint8_t>> batch(
          64, std::vector<uint8_t>(32, 1));
      std::vector<std::vector<uint8_t>> before, after;
      forced.batch_decode(batch, before, nullptr, nullptr, nullptr, 2);
      const auto backend = forced.counters().selected_backend;
      bool refused = false;
      try {
        forced.set_backend_request("scalar");
      } catch (const std::exception &error) {
        refused = std::string(error.what()) ==
                  ensemble_simd::kInt8StoreForceUnavailableReason;
      }
      forced.batch_decode(batch, after, nullptr, nullptr, nullptr, 2);
      if (!refused ||
          std::string(forced.backend_request_name()) != "avx512" ||
          after != before || forced.counters().selected_backend != backend) {
        std::cerr << "int8 backend transition: FAIL a refused cap changed "
                     "the forced store\n";
        return 1;
      }
    }
    options.backend_cap = runtime::CpuSimdBackend::Scalar;
    options.node_lane_mode = SerialEnsembleNodeLaneMode::Off;
    SerialScheduleEnsemble<float> oracle(
        pcm, BpChannelInput<float>::from_llrs(priors), members, options);
    const std::vector<uint8_t> target(32, 1);
    const auto expected = oracle.decode(target);
    if (decoder.decode(target) != expected)
      return 1;
    // The node lane is a batch-one device and a zero shot runs no kernel: a
    // zero shot reads Scalar/W1, and the rows of a multi-shot batch run the
    // member iteration, with the same bytes.
    decoder.decode(std::vector<uint8_t>(32, 0));
    const auto zero_backend = decoder.counters().selected_backend;
    const int zero_width = decoder.counters().selected_vector_width;
    std::vector<std::vector<uint8_t>> rows;
    decoder.batch_decode(std::vector<std::vector<uint8_t>>(3, target), rows,
                         nullptr, nullptr, nullptr, 2);
    if (zero_backend != SerialEnsembleBackend::Scalar || zero_width != 1 ||
        decoder.counters().selected_backend != SerialEnsembleBackend::Avx512 ||
        rows != std::vector<std::vector<uint8_t>>(3, expected)) {
      std::cerr << "int8 backend transition: FAIL a zero shot or a batch "
                   "published the node lane\n";
      return 1;
    }
    decoder.set_backend_request("scalar");
    for (int repeat = 0; repeat < 3; ++repeat) {
      const auto actual = decoder.decode(target);
      if (actual != expected ||
          decoder.counters().selected_backend != SerialEnsembleBackend::Scalar ||
          decoder.counters().selected_vector_width != 1 ||
          decoder.last_converged() != oracle.last_converged() ||
          decoder.last_iters() != oracle.last_iters() ||
          decoder.last_selected_member() != oracle.last_selected_member() ||
          decoder.last_posterior_llrs() != oracle.last_posterior_llrs()) {
        std::cerr << "int8 backend transition: FAIL scalar cap retained stale "
                     "node state\n";
        return 1;
      }
    }
    std::cout << "int8 backend transition: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 2;
  }
}
