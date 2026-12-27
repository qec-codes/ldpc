// shared/sector_quantization_report.hpp
//
// The initial priors of each sector and the report of what integer codes do to
// them. The CPU decoder, the CUDA decoder and the binding
// `_sector_quantization_report` share this code, so a report made without a
// decoder is the one the decoder holds.
//
// - initial_local_priors: the initial priors of one sector under the decoder's
//   interface rule, with the tables that build_initial_tables keeps.
// - make_sector_quantization_report: one QuantizationReport for each sector's
//   graph and a combined view, from those priors in the decoder's own codes.
// - sector_report_options: the store the report describes; paths that all
//   resolve to one format report that format.
// - sector_path_report_options: the store of one path.
//
// Codes here are nearest values, so the rank record stays empty. A decoder that
// quantises in another way reports through its own report.

#ifndef LDPC_DECODERS_SECTOR_SHARED_SECTOR_QUANTIZATION_REPORT_HPP
#define LDPC_DECODERS_SECTOR_SHARED_SECTOR_QUANTIZATION_REPORT_HPP

#include "../../bp/shared/quantization_report.hpp"
#include "../../../core/error.hpp"
#include "sector_initial_priors.hpp"
#include "sector_model.hpp"
#include "sector_options.hpp"
#include "sector_quantization.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace ldpc::sector_detail {

// The caller-owned tables initial_local_priors fills beside alpha0. Only the
// table of the configured rule is written; `prefix` is walk scratch.
template <typename T>
struct InitialPriorExclusions {
    std::vector<T>& magnitude;        // MinSum
    std::vector<T>& phi;              // Exact, llr_cap <= 60
    std::vector<double>& wide_llr;    // Exact, llr_cap > 60
    std::vector<std::uint8_t>& negative;
    std::vector<double>& prefix;
};

// alpha0 of sector `s`: one entry per local column, the original projection
// groups first, every rewrite auxiliary neutral (zero). Without `exclusions`
// it is all that is computed, and the tables beside it stay as they are.
template <typename T>
inline void initial_local_priors(const SectorModel& model, const SectorOptions<T>& options, int s,
                                 std::vector<T>& alpha0, const InitialPriorExclusions<T>& scratch,
                                 bool exclusions = true) {
    const std::vector<double>& lam = model.llr();
    const T cap = options.llr_cap;
    const SectorGraph& g = model.sector(s);
    // Original projection groups form the prefix; every rewrite auxiliary
    // has a neutral prior and contributes no additional physical cost.
    alpha0.assign(static_cast<std::size_t>(model.local_graph(s).columns), T(0));
    if (exclusions) scratch.negative.assign(lam.size(), 0U);
    std::uint8_t* const negative = exclusions ? scratch.negative.data() : nullptr;
    if (options.interface_rule != SectorInterfaceRule::MinSum) {
        const bool wide = options.llr_cap > T(60);
        if (exclusions && wide) scratch.wide_llr.assign(lam.size(), 0.0);
        else if (exclusions) scratch.phi.assign(lam.size(), T(0));
        prepare_exact_initial_priors<T>(g.columns,
            g.group_parent_ptr.data(), g.group_parent_ind.data(), lam.data(), cap,
            wide ? ExactExclusion::WideLlr : ExactExclusion::Phi,
            alpha0.data(),
            wide ? nullptr : scratch.phi.data(),
            wide ? scratch.wide_llr.data() : nullptr,
            negative, scratch.prefix);
        return;
    }
    // Min-sum: the same arithmetic the lane kernel applies to a cavity of
    // physical priors (T-rounded lambda, magnitudes and strict signs), so
    // cycle 0 through the table is bit-identical to cycle 0 through the
    // kernel.
    if (exclusions) scratch.magnitude.assign(lam.size(), std::numeric_limits<T>::infinity());
    prepare_minsum_initial_priors(g.columns,
        g.group_parent_ptr.data(), g.group_parent_ind.data(), lam.data(), cap,
        alpha0.data(), scratch.magnitude.data(), negative);
}

// The store one path runs: its precision, fraction and normalisation, and on an integer path its own interface
// rule, whose marginal its marginal visits install (a hard path's may differ from the scalar rule).
template <typename T>
inline SectorOptions<T> sector_path_report_options(const SectorOptions<T>& options, int path) {
    SectorOptions<T> resolved = options;
    resolved.message_precision = sector_path_message_precision(options, path);
    resolved.message_frac_bits = sector_path_message_frac_bits(options, path);
    if (!options.path_min_sum_normalizations.empty())
        resolved.min_sum_normalization = options.path_min_sum_normalizations[static_cast<std::size_t>(path)];
    if (resolved.message_precision != SerialEnsembleMessagePrecision::Float)
        resolved.interface_rule = sector_path_exchange(options, path).rule;
    return resolved;
}

// The scalar store or, when every path resolves to one precision, fraction and
// normalisation, that format under the owner's own interface
// rule, so a uniform per-path override reports the format that runs, and the
// record, built on the owner's alpha0, follows no path's rule
// (path_quantization keeps each path's). A mixed cohort keeps the scalar store.
template <typename T>
inline SectorOptions<T> sector_report_options(const SectorOptions<T>& options) {
    if (prepare_sector_path_numerics(options).size() != 1) return options;
    SectorOptions<T> resolved = sector_path_report_options(options, 0);
    resolved.interface_rule = options.interface_rule;
    return resolved;
}

namespace quantization_report_detail {

template <typename Code, typename T>
ldpc::quantization::SectorQuantizationReport sector_report(const SectorModel& model,
                                                           const SectorOptions<T>& options,
                                                           const std::vector<T> (&alpha0)[2]) {
    namespace qr = ldpc::quantization;
    using Wide = typename Quantization<Code>::Wide;
    const Quantization<Code> q = local_quantization<Code>(options);
    qr::QuantizationFormat format;
    format.precision = options.message_precision == SerialEnsembleMessagePrecision::Int16
        ? qr::QuantizationPrecision::Int16 : qr::QuantizationPrecision::Int8;
    format.total_bits = format.precision == qr::QuantizationPrecision::Int16 ? 16 : 8;
    format.fractional_bits = q.frac_bits;
    format.magnitude = q.storage_cap;
    qr::QuantizationTransform transform;
    transform.offset = q.offset;
    transform.clamp = q.clamp;
    transform.cap = q.cap;
    transform.degree_one = min_sum_degree_one_magnitude<Wide>(
        static_cast<Wide>(q.storage_cap), static_cast<Wide>(q.clamp), static_cast<Wide>(q.cap));
    transform.normalization_q15 = q.normalization_q15;
    const qr::QuantizationInterface rule = options.interface_rule == SectorInterfaceRule::MinSum
        ? qr::QuantizationInterface::MinSum : qr::QuantizationInterface::Exact;
    const bool wide = options.interface_rule == SectorInterfaceRule::Exact && options.llr_cap > T(60);

    qr::SectorQuantizationReport report;
    std::array<qr::QuantizationInputs, 2> inputs;
    std::vector<double> all_llrs;
    std::vector<Code> all_codes;
    for (int s = 0; s < 2; ++s) {
        const SectorGraph& g = model.local_graph(s);
        std::vector<double> llrs(alpha0[s].size());
        std::vector<Code> codes(alpha0[s].size());
        for (std::size_t column = 0; column < llrs.size(); ++column) {
            llrs[column] = static_cast<double>(alpha0[s][column]);
            codes[column] = q.quantize(llrs[column]);
        }
        inputs[static_cast<std::size_t>(s)] = qr::make_quantization_inputs(
            g.rows, g.columns, g.csr_ptr, g.csr_ind, llrs);
        qr::QuantizationReport& sector = report.sectors[static_cast<std::size_t>(s)];
        sector = qr::make_quantization_report<Code>(inputs[static_cast<std::size_t>(s)], llrs,
            std::span<const Code>(codes), format, qr::QuantizationRouteKind::SectorLocal, transform);
        sector.interface_rule = rule;
        sector.wide_route = wide;
        all_llrs.insert(all_llrs.end(), llrs.begin(), llrs.end());
        all_codes.insert(all_codes.end(), codes.begin(), codes.end());
    }
    report.combined = qr::make_quantization_report<Code>(
        qr::combine_quantization_inputs(inputs[0], inputs[1], all_llrs), all_llrs,
        std::span<const Code>(all_codes), format, qr::QuantizationRouteKind::SectorLocal, transform);
    report.combined.interface_rule = rule;
    report.combined.wide_route = wide;
    return report;
}

}  // namespace quantization_report_detail

// The report of an owner whose alpha0 is already built (the CPU owner).
// `options` must name an integer message precision.
template <typename T>
inline ldpc::quantization::SectorQuantizationReport make_sector_quantization_report(
    const SectorModel& model, const SectorOptions<T>& options, const std::vector<T> (&alpha0)[2]) {
    if (options.message_precision == SerialEnsembleMessagePrecision::Int16)
        return quantization_report_detail::sector_report<std::int16_t>(model, options, alpha0);
    if (options.message_precision == SerialEnsembleMessagePrecision::Int8)
        return quantization_report_detail::sector_report<std::int8_t>(model, options, alpha0);
    LDPC_THROW("sector: the quantisation report needs an integer message_precision");
}

// The same report computed from the model and the options alone: alpha0
// through initial_local_priors, exactly as the owner builds it.
template <typename T>
inline ldpc::quantization::SectorQuantizationReport make_sector_quantization_report(
    const SectorModel& model, const SectorOptions<T>& options) {
    std::vector<T> alpha0[2];
    std::vector<T> magnitude, phi;
    std::vector<double> wide_llr, prefix;
    std::vector<std::uint8_t> negative;
    for (int s = 0; s < 2; ++s)
        initial_local_priors<T>(model, options, s, alpha0[s],
            {magnitude, phi, wide_llr, negative, prefix});
    return make_sector_quantization_report<T>(model, options, alpha0);
}

}  // namespace ldpc::sector_detail

#endif  // LDPC_DECODERS_SECTOR_SHARED_SECTOR_QUANTIZATION_REPORT_HPP
