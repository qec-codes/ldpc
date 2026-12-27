// bp_simd_osd_decoder.hpp
//
// BpSimdOsdDecoder<T>, BP with OSD-0 repair in which BP decodes one shot in
// each vector lane. bp_repair_pipeline.hpp runs it and gives its read-backs;
// Osd0Policy (order0_policy.hpp) solves the repair in double precision. This
// class adds its construction and the read-backs that name OSD.

#ifndef LDPC_DECODERS_PIPELINES_BP_SIMD_OSD_DECODER_HPP
#define LDPC_DECODERS_PIPELINES_BP_SIMD_OSD_DECODER_HPP

#include "bp_repair_pipeline.hpp"
#include "order0_policy.hpp"

namespace ldpc {

template <typename T>
class BpSimdOsdDecoder
    : public detail::BpSimdRepairSurface<T, detail::Osd0Policy> {
    using Surface = detail::BpSimdRepairSurface<T, detail::Osd0Policy>;

public:
    BpSimdOsdDecoder(
        const PCM& pcm, const std::vector<double>& channel,
        bool channel_is_llrs, int max_iterations,
        int frac_bits = BpSimdDecoder<T>::kFracBitsFromSchedule,
        double min_sum_offset = 0.0, int syndrome_check_interval = 1,
        int quant_mag_bits = 0, double min_sum_normalization = 1.0,
        OsdOptions<double> osd_options = OsdOptions<double>{},
        BpSchedule schedule = kDefaultBpSchedule,
        // The row a failed shot hands to repair: its final posterior (Final,
        // the default) or its round-minimum plane (RoundMinimum, kept on every
        // BP route). See bp_repair_pipeline.hpp.
        LlrHistoryMode llr_history = LlrHistoryMode::Final)
        : Surface(pcm, channel, channel_is_llrs, max_iterations, frac_bits,
                  min_sum_offset, syndrome_check_interval, quant_mag_bits,
                  min_sum_normalization, osd_options, schedule, llr_history) {}

    const OsdOptions<double>& osd_options() const noexcept {
        return Surface::repair_options();
    }
    // OSD-0 solves the most recent public call attempted.
    std::uint64_t osd_invocations() const noexcept {
        return Surface::last_repair_invocations();
    }
};

}  // namespace ldpc

#endif  // LDPC_DECODERS_PIPELINES_BP_SIMD_OSD_DECODER_HPP
