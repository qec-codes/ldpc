// bp_enums.hpp
//
// The enumerations that configure every BP decoder: BpSchedule (the order of
// the updates in one iteration), BpCheckUpdate (the formula of a check) and
// SerialEnsembleMessagePrecision (the message format of the ensembles and of
// the sector decoder). A backend refuses at construction a pair of schedule and
// update that it does not support.
//
// Add new values at the end, so that stored configurations stay valid. A new
// BpSchedule needs kernels and dispatch entries.

#ifndef LDPC_DECODERS_BP_SHARED_BP_ENUMS_HPP
#define LDPC_DECODERS_BP_SHARED_BP_ENUMS_HPP

#include <cstdint>

namespace ldpc {

// Global message-passing schedule: the order in which check and bit nodes
// are updated within one BP iteration.
enum class BpSchedule {
    // Every check of an iteration reads the messages that the last iteration
    // left. In min-sum and product-sum it runs the scan of SingleScanFlooding;
    // on probability ratios it is a pass over the rows and one over the columns
    // (decoders/bp/cpu/schedules/flooding.tpp).
    Flooding,
    // The same iteration in one scan of the rows: an old bit-to-check message
    // is the last posterior without the edge's check message, and the next
    // posterior adds up during the scan. On probability ratios it rounds
    // differently from Flooding.
    // Implementation: decoders/bp/cpu/schedules/single_scan_flooding.tpp.
    SingleScanFlooding,
    // Serial-vertical ("bitwise") iteration: bit nodes are visited one at a time
    // and each bit's outgoing messages are updated in place before the next
    // bit is processed, so later bits in the same iteration already see the
    // current bit's update (the defining serial property). Min-sum is backed
    // by a RowCache of per-row sufficient statistics; product-sum is backed by
    // per-row phi accumulators. Requires the full column (CSC) view including
    // csc_ind. Probability-ratios are not implemented for this schedule.
    // Implementation: decoders/bp/cpu/schedules/serial_vertical_bitwise.tpp.
    SerialVerticalBitwise,
    // Serial-horizontal ("checkwise"/layered) iteration: check nodes are visited
    // one at a time and the posterior is folded in place after each check, so
    // later checks see the updated posteriors within the same iteration. The
    // round reads the CSR alone, the convergence test the CSC too. Supports
    // min-sum and product-sum. This is the package default
    // (kDefaultBpSchedule below).
    // Implementation: decoders/bp/cpu/schedules/serial_horizontal_checkwise.tpp.
    SerialHorizontalCheckwise,
};

// The one package default schedule. Every BP-bearing owner that takes a
// schedule default (BpOptions, the BP+OSD/BP+LSD pipelines, the SIMD decoders,
// BpPlan, the nanobind signatures and the capability registry) reads this
// constant, so the default is decided in one place and never depends on the
// check update or the scope. The raw positional BpDecoder<T> constructors
// keep SingleScanFlooding.
inline constexpr BpSchedule kDefaultBpSchedule =
    BpSchedule::SerialHorizontalCheckwise;

// Local check-node combination rule. The kernels in decoders/bp/cpu/schedules/
// state the formulas: single_scan_flooding.tpp for MinSum and ProductSum,
// flooding.tpp for the ratios.
enum class BpCheckUpdate {
    // Min-sum approximation: outgoing magnitude is the minimum incoming
    // magnitude from the other edges. Cheapest rule; its systematic
    // overconfidence can be corrected with the offset/normalisation/clamp
    // controls on the decoder.
    MinSum,
    // Exact product-sum (sum-product) update in the LLR domain via the
    // tanh/atanh product rule. Most accurate, costs transcendental calls.
    ProductSum,
    // Exact product-sum expressed in the probability-ratio domain via the
    // E = tanh(llr/2) "soft parity" map. Same fixed points as ProductSum
    // while replacing tanh/atanh with cheap rational maps.
    ProductSumProbabilityRatios,
};

// The message-store format of an ensemble member or a sector path's local
// state: floating, int16 or int8 codes. One byte, so sector device structs keep
// their layout.
enum class SerialEnsembleMessagePrecision : std::uint8_t { Float, Int16, Int8 };

}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_SHARED_BP_ENUMS_HPP
