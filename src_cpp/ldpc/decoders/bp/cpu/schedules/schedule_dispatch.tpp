// schedule_dispatch.tpp
//
// Maps each pair of schedule and check update to a kernel of BpDecoder<T>.
// is_supported_schedule() serves the checks of the constructor;
// bind_decode_func() stores the kernel once, at configuration, so that a decode
// pays one indirect call and no branch on the schedule, the update or the
// round-minimum history.
//
// A new schedule needs its admission in bp_plan.hpp, its dispatch here, its
// declaration in bp_decoder.hpp and its kernel in a new .tpp.

#ifndef LDPC_DECODERS_BP_CPU_SCHEDULES_SCHEDULE_DISPATCH_TPP
#define LDPC_DECODERS_BP_CPU_SCHEDULES_SCHEDULE_DISPATCH_TPP

namespace ldpc {

// True for every schedule this CPU decoder can execute. Constructors and
// set_schedule() reject anything else, so kernels can assume the schedule is
// one of the values handled by bind_decode_func().
template <typename T>
bool BpDecoder<T>::is_supported_schedule(BpSchedule s) {
    return bp_detail::BpExecutorCapabilities::maintained_schedule(s);
}

// Resolve a (schedule, check_update) pair to its kernel, or throw.
//
// This is a pure lookup: it reads neither `schedule` nor
// `check_update` off the object and writes nothing. That is what lets the two
// setters find out whether a transition is legal before they mutate anything
// (see set_schedule() / set_check_update() in bp_decoder.tpp).
//
// `round_minimum_history` picks each min-sum/product-sum driver's kHistory
// instantiation (decoders/core/llr_history.hpp); without it the bound kernel
// is the default instantiation, the driver without the plane. The ratio-domain
// update keeps no LLR posterior per round and refuses the history by name.
template <typename T>
auto BpDecoder<T>::resolve_decode_func(BpSchedule schedule,
                                       BpCheckUpdate check_update,
                                       bool round_minimum_history)
    -> DecodeFunc {
    if (round_minimum_history &&
        check_update == BpCheckUpdate::ProductSumProbabilityRatios) {
        LDPC_THROW(
            "the round-minimum LLR history supports the MinSum and ProductSum "
            "check updates; ProductSumProbabilityRatios keeps its posterior in "
            "the ratio domain until the shot ends");
    }
    // The two instantiations of one driver, chosen by the history flag.
    const auto pick = [round_minimum_history](DecodeFunc plain,
                                              DecodeFunc history) {
        return round_minimum_history ? history : plain;
    };
    DecodeFunc decode_func = nullptr;
    switch (schedule) {
        case BpSchedule::Flooding:
        case BpSchedule::SingleScanFlooding:
            // One recurrence, bit for bit; on ratios the two round differently.
            if (check_update == BpCheckUpdate::MinSum) {
                decode_func = pick(
                    &BpDecoder<T>::template decode_single_scan_flooding_min_sum<false>,
                    &BpDecoder<T>::template decode_single_scan_flooding_min_sum<true>);
            } else if (check_update == BpCheckUpdate::ProductSum) {
                decode_func = pick(
                    &BpDecoder<T>::template decode_single_scan_flooding_product_sum<false>,
                    &BpDecoder<T>::template decode_single_scan_flooding_product_sum<true>);
            } else if (
                check_update ==
                BpCheckUpdate::ProductSumProbabilityRatios) {
                decode_func = schedule == BpSchedule::Flooding
                    ? &BpDecoder<T>::decode_flooding_probability_ratios
                    : &BpDecoder<T>::decode_single_scan_flooding_probability_ratios;
            } else {
                LDPC_THROW("unsupported BP check update");
            }
            break;
        case BpSchedule::SerialVerticalBitwise:
            // Bitwise supports min-sum through the two sweeps and product-sum
            // through per-row phi accumulators. Probability-ratios has no serial
            // kernel and is refused by name; it fires here,
            // at construction or reconfiguration.
            if (check_update == BpCheckUpdate::MinSum) {
                decode_func = pick(
                    &BpDecoder<T>::template decode_serial_vertical_bitwise_min_sum<false>,
                    &BpDecoder<T>::template decode_serial_vertical_bitwise_min_sum<true>);
            } else if (check_update == BpCheckUpdate::ProductSum) {
                decode_func = pick(
                    &BpDecoder<T>::template decode_serial_vertical_bitwise_product_sum<false>,
                    &BpDecoder<T>::template decode_serial_vertical_bitwise_product_sum<true>);
            } else if (
                check_update ==
                BpCheckUpdate::ProductSumProbabilityRatios) {
                LDPC_THROW(
                    "SerialVerticalBitwise supports MinSum and ProductSum; "
                    "check_update=ProductSumProbabilityRatios runs on the "
                    "flooding schedules only: name Flooding or SingleScanFlooding "
                    "(SerialHorizontalCheckwise is the default schedule)");
            } else {
                LDPC_THROW("unsupported BP check update");
            }
            break;
        case BpSchedule::SerialHorizontalCheckwise:
            // Checkwise is cacheless for every check update, so both MinSum and
            // ProductSum are supported. ProbabilityRatios has no serial kernel
            // and is refused by name. Because checkwise is
            // the package default (kDefaultBpSchedule), this is also the error
            // a caller sees for ProductSumProbabilityRatios with no schedule
            // named: the default never depends on the check update.
            if (check_update == BpCheckUpdate::MinSum) {
                decode_func = pick(
                    &BpDecoder<T>::template decode_serial_horizontal_checkwise_min_sum<false>,
                    &BpDecoder<T>::template decode_serial_horizontal_checkwise_min_sum<true>);
            } else if (check_update == BpCheckUpdate::ProductSum) {
                decode_func = pick(
                    &BpDecoder<T>::template decode_serial_horizontal_checkwise_product_sum<false>,
                    &BpDecoder<T>::template decode_serial_horizontal_checkwise_product_sum<true>);
            } else if (
                check_update ==
                BpCheckUpdate::ProductSumProbabilityRatios) {
                LDPC_THROW(
                    "SerialHorizontalCheckwise supports MinSum and ProductSum; "
                    "check_update=ProductSumProbabilityRatios runs on the "
                    "flooding schedules only: name Flooding or SingleScanFlooding "
                    "(SerialHorizontalCheckwise is the default schedule)");
            } else {
                LDPC_THROW("unsupported BP check update");
            }
            break;
        default:
            // Defensive: any enumerator added without a
            // dispatch entry fails loudly here.
            LDPC_THROW("unhandled BP schedule in bind_decode_func");
    }
    return decode_func;
}

// Bind `decode_func` to the kernel selected by the current schedule and
// check-update configuration. Called from the constructor and from the clone
// paths, where the configuration is already known-good; the two public setters
// resolve first and assign the result themselves, so they never reach a state
// where the fields and the bound kernel disagree.
template <typename T>
void BpDecoder<T>::bind_decode_func() {
    decode_func =
        resolve_decode_func(schedule, check_update, round_minimum_history_);
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_BP_CPU_SCHEDULES_SCHEDULE_DISPATCH_TPP
