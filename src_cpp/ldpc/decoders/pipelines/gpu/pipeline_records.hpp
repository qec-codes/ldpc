// gpu/pipeline_records.hpp
//
// Builds the inference record of a CUDA pipeline: what it decodes. A choice of execution must never enter it. Input
// arrays appear as fingerprints over their type, their length and their bytes.

#pragma once
#include "pipeline_decoder.hpp"

namespace ldpc::gpu {
template<class T>
detail::ConfigurationRecord pipeline_inference_record(
    const PCM& pcm, const std::vector<T>& channel, const PipelineOptions<T>& o,
    const PCM* logical, const std::vector<T>* probabilities,
    const std::vector<double>* master, const std::vector<double>* refine_probabilities) {
    detail::ConfigurationRecord r;
    r.set("schema", "ldpc.pipeline.inference.v1");
    r.number("publication_bits", sizeof(T)*8);
    r.number("checks", pcm.check_count); r.number("bits", pcm.bit_count);
    r.array("csr_ptr", pcm.csr_ptr); r.array("csr_ind", pcm.csr_ind);
    r.array("channel_llrs", channel);
    r.number("probability_input", probabilities != nullptr);
    if (probabilities) r.array("channel_probs", *probabilities);
    r.number("double_master_input", master != nullptr);
    if (master) r.array("quantization_llrs", *master);
    // An integer direct lane's refinement weighs the caller's double probabilities, which the float32 channel_probs
    // and the clamped master above do not hold: recorded where given.
    if (refine_probabilities) r.array("refinement_probs", *refine_probabilities);
    r.number("logical_present", logical != nullptr);
    if (logical) {
        r.number("logicals", logical->check_count);
        r.array("logical_ptr", logical->csr_ptr); r.array("logical_ind", logical->csr_ind);
    }
    r.number("repair", o.repair); r.number("standalone", o.standalone);
    // Recorded where it moves a hand-off, so a Final record is unchanged.
    if (o.llr_history != LlrHistoryMode::Final) r.number("llr_history", int(o.llr_history));
    r.number("message_bits", o.gpu.message_bits);
    // What runs: an omitted fraction is recorded resolved (ensemble_decoder.hpp).
    const int scalar_fraction = resolved_scalar_fraction(o.gpu, o.members, o.bp.schedule);
    r.number("fractional_bits", scalar_fraction);
    const int scalar_integer = resolved_scalar_integer_bits(o.gpu, o.members, o.bp.schedule);
    r.number("integer_bits", scalar_integer);
    r.number("posterior_integer_bits",
             o.gpu.posterior_integer_bits == ensemble_simd::kPosteriorBitsFromMessages
                 ? scalar_integer : o.gpu.posterior_integer_bits);
    r.number("sticky_posterior", o.gpu.sticky_posterior);
    r.number("allow_approximate_math", o.gpu.allow_approximate_math);
    const auto& b = o.bp;
#define LDPC_RECORD_BP(field) r.number("bp." #field, b.field)
    LDPC_RECORD_BP(max_iterations); LDPC_RECORD_BP(check_syndrome);
    LDPC_RECORD_BP(syndrome_check_interval); LDPC_RECORD_BP(schedule);
    LDPC_RECORD_BP(check_update); LDPC_RECORD_BP(layered);
    LDPC_RECORD_BP(min_sum_offset); LDPC_RECORD_BP(min_sum_normalization);
    LDPC_RECORD_BP(min_sum_clamp); LDPC_RECORD_BP(product_sum_offset);
    LDPC_RECORD_BP(product_sum_normalization); LDPC_RECORD_BP(product_sum_clamp);
#undef LDPC_RECORD_BP
    r.number("layers_present", b.layers.has_value());
    if (b.layers) {
        r.number("layer_count", b.layers->size());
        for (size_t i = 0; i < b.layers->size(); ++i)
            r.array("layer." + std::to_string(i), (*b.layers)[i]);
    }
    r.number("serial_order_present", o.serial_order.has_value());
    if (o.serial_order) r.array("serial_order", *o.serial_order);
    r.number("member_count", o.members.size());
    const int bits = o.gpu.message_bits;
    const auto member_fraction = [&](size_t i) {
        return bits ? resolved_member_fraction(o.gpu, o.members[i], o.members.size()) : 0;
    };
    // Members an omitted fraction resolves apart (a mixed-axis int8 cohort)
    // are recorded one by one, as per-member alphas and offsets are.
    bool member_numerics = !o.member_min_sum_normalizations.empty() || !o.member_min_sum_offsets.empty();
    for (size_t i = 0; i < o.members.size(); ++i)
        member_numerics |= bits && member_fraction(i) != scalar_fraction;
    for (size_t i = 0; i < o.members.size(); ++i) {
        auto prefix = "member." + std::to_string(i);
        r.number(prefix + ".axis", o.members[i].axis);
        r.array(prefix + ".order", o.members[i].order);
        if (member_numerics) {
            const int fraction = member_fraction(i);
            r.number(prefix + ".min_sum_normalization", o.member_min_sum_normalizations.empty()
                ? b.min_sum_normalization : o.member_min_sum_normalizations[i]);
            // Recorded only where given, so a record without it carries no such key.
            if (!o.member_min_sum_offsets.empty())
                r.number(prefix + ".min_sum_offset", o.member_min_sum_offsets[i]);
            r.number(prefix + ".message_bits", bits);
            r.number(prefix + ".fractional_bits", fraction);
            r.number(prefix + ".integer_bits", resolved_member_integer_bits(o.gpu, fraction));
        }
    }
    r.number("correction_limit", o.correction_limit);
    r.number("score_arithmetic", o.score_arithmetic);
    // Only a non-default check enters the record, so a default record carries no such key.
    if (o.convergence_check != SerialEnsembleConvergenceCheck::RoundBoundary)
      r.number("convergence_check", o.convergence_check);
    // Only an arrival cutoff over two or more members, the one that races,
    // enters the record, as in the execution record; one member ignores it.
    if (o.members.size() > 1 && o.member_cutoff == GpuMemberCutoff::Arrival)
      r.number("member_cutoff", o.member_cutoff);
    // At M <= 2 every value is the first-two row with one solve; `o` carries
    // 'both' resolved (Pipeline's constructor). The record names the
    // computation: the SECS row under 'combined', the first-two, SECS, final
    // first-two and all-member rows under 'both'.
    const bool aggregated = !o.standalone && o.members.size() > 1;
    const auto aggregate = aggregated && o.members.size() > 2
        ? o.failure_aggregate : SerialEnsembleFailureAggregate::FirstTwo;
    const bool combined = aggregate == SerialEnsembleFailureAggregate::Combined;
    if (aggregate != SerialEnsembleFailureAggregate::FirstTwo)
      r.set("failure_aggregate", ensemble_detail::failure_aggregation_policy(o.members.size(), aggregate));
    r.number("lsd_order", o.lsd.lsd_order); r.number("osd_order", o.osd.osd_order);
    r.number("bits_per_step", o.lsd.bits_per_step);
    r.number("candidate_tie_shift", o.lsd.candidate_tie_shift);
    r.number("small_cluster_enum_max_bits", o.lsd.small_cluster_enum_max_bits);
    // The refinement after LSD-0 or OSD-0 changes outputs; it is named above
    // 0 only, so an order-0 record keeps its fields. One repair runs, so one count.
    if (o.lsd.lsd_refine > 0) r.number("refinement", o.lsd.lsd_refine);
    if (o.osd.osd_refine > 0) r.number("refinement", o.osd.osd_refine);
    // M1 bypasses aggregation through the direct BP owner in every format.
    // Standalone repair uses the prior.
    r.set("failure_members", o.standalone ? "none:channel-prior"
        : !aggregated ? "none:direct-bp"
        : aggregate == SerialEnsembleFailureAggregate::FirstTwo ? "configured:0,1"
        : combined ? "configured:secs" : "configured:0,1|secs|0,1-final|all-final");
    r.set("numeric_contract", "strict-serial-sign;canonical-csc;complete-round-k;prior-score-member-tie-v1");
    return r;
}
} // namespace ldpc::gpu
