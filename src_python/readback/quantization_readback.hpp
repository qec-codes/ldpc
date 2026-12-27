// readback/quantization_readback.hpp
//
// Bind the read-only `quantization` property on integer native owners and
// build the dict returned by `_quantization_inputs`, `_quantization_report`
// and `_sector_quantization_report`. All of them share one schema built from
// ldpc::quantization::QuantizationReport (bp/shared/quantization_report.hpp).
// It records facts only: the resolved Q-format, how quantisation affected the
// priors, the rank record, the graph structure, the transform codes and the
// route kind. Python applies policy such as `auto` fractional-bit selection
// and warning levels on top of these dicts.
//
// The shared binders (direct lanes, direct repair pipelines and ensemble
// schedule properties) and the remaining integer-owner binders call this
// helper so each bound class gets the property automatically. Classes that
// support both floating-point and integer formats return None for
// floating-point formats.
#ifndef LDPC_PYTHON_QUANTIZATION_READBACK_HPP
#define LDPC_PYTHON_QUANTIZATION_READBACK_HPP

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <optional>
#include <string>
#include <type_traits>
#include <utility>

#include "../call/call_state.hpp"
#include "ldpc/decoders/bp/shared/quantization_report.hpp"

namespace ldpc_py::quantization_readback {

namespace nb = nanobind;
namespace qr = ldpc::quantization;

inline constexpr const char* kQuantizationDoc = R"doc(Return quantisation facts for the configured integer message state.

The report is computed once from the codes this owner holds and updated by
setters that change them (``update_channel_*``, ``_posterior_mag_max``). It
records facts only and does not choose a fractional-bit count or warn.

Returns
-------
dict or None
    ``None`` for floating-point formats. Otherwise a dict with ``precision``,
    ``total_bits``, ``magnitude_bits`` and ``fractional_bits`` (the resolved
    count in use), ``q_format`` (e.g. ``'Q5.2'``), ``token`` (e.g.
    ``'i8f2'``), ``magnitude_codes`` and ``posterior_codes`` (M and P),
    ``step``, ``ceiling`` and ``posterior_ceiling`` in LLR, ``route_kind``
    (``'SectorLocal'``, ``'BpInPlace'``, ``'BpFrozen'``, ``'BpRecomputed'`` or
    ``'Unmodelled'``), ``interface`` (the sector interface rule, or ``None``),
    ``wide_route``, and the sub-dicts ``priors`` (count, exact_zero, zeroed,
    zeroed_max_steps, sign_flipped, clipped, distinct, distinct_codes, merged,
    max_abs, min_abs_nonzero, max_abs_error), ``rank`` (the rank-preserving
    quantiser record), ``structure`` (max_col_degree, max_row_degree,
    col_degree_histogram, max_group_distinct, first_iteration_bound, graph)
    and ``transform`` (offset, clamp, degree_one and cap codes,
    normalization_q15). A sector owner adds ``sectors`` with one record per
    sector local graph, and its top level holds the combined view.

Notes
-----
``clipped`` counts priors above the ceiling stored at the ceiling code.
``zeroed`` counts nonzero priors stored as zero. ``sign_flipped`` counts
nonzero priors stored with the opposite sign. ``merged`` counts distinct
priors that share a code with another distinct prior. ``max_abs_error`` is
taken over priors that are not clipped. A prior above the ceiling that the
rank-preserving quantiser places below the ceiling to keep an identical-column
group's ranks distinct is not clipped, so such a group can dominate
``max_abs_error``.)doc";

inline const char* precision_name(qr::QuantizationPrecision precision) noexcept {
    switch (precision) {
        case qr::QuantizationPrecision::Int32: return "i32";
        case qr::QuantizationPrecision::Int16: return "i16";
        case qr::QuantizationPrecision::Int8: return "i8";
    }
    return "";
}

inline const char* route_kind_name(qr::QuantizationRouteKind kind) noexcept {
    switch (kind) {
        case qr::QuantizationRouteKind::SectorLocal: return "SectorLocal";
        case qr::QuantizationRouteKind::BpInPlace: return "BpInPlace";
        case qr::QuantizationRouteKind::BpFrozen: return "BpFrozen";
        case qr::QuantizationRouteKind::BpRecomputed: return "BpRecomputed";
        case qr::QuantizationRouteKind::Unmodelled: return "Unmodelled";
    }
    return "";
}

// Parse a route-kind name for the free functions.
inline qr::QuantizationRouteKind parse_route_kind(const std::string& name) {
    for (const auto kind : {qr::QuantizationRouteKind::SectorLocal, qr::QuantizationRouteKind::BpInPlace,
                            qr::QuantizationRouteKind::BpFrozen, qr::QuantizationRouteKind::BpRecomputed,
                            qr::QuantizationRouteKind::Unmodelled}) {
        if (name == route_kind_name(kind)) return kind;
    }
    throw nb::value_error(
        "route_kind must be 'SectorLocal', 'BpInPlace', 'BpFrozen', 'BpRecomputed' or 'Unmodelled'");
}

inline nb::object interface_name(qr::QuantizationInterface rule) {
    switch (rule) {
        case qr::QuantizationInterface::MinSum: return nb::str("minsum");
        case qr::QuantizationInterface::Exact: return nb::str("exact");
        case qr::QuantizationInterface::None: break;
    }
    return nb::none();
}

inline nb::dict inputs_dict(const qr::QuantizationInputs& inputs) {
    nb::dict d;
    d["count"] = inputs.prior_count;
    d["exact_zero"] = inputs.exact_zero;
    d["distinct"] = inputs.distinct_priors;
    d["max_abs"] = inputs.max_abs;
    d["min_abs_nonzero"] = inputs.min_abs_nonzero;
    d["max_col_degree"] = inputs.max_col_degree;
    d["max_row_degree"] = inputs.max_row_degree;
    nb::list histogram;
    for (const auto count : inputs.col_degree_histogram) histogram.append(count);
    d["col_degree_histogram"] = histogram;
    d["max_group_distinct"] = inputs.max_group_distinct;
    d["first_iteration_bound"] = inputs.first_iteration_bound;
    return d;
}

inline nb::dict report_dict(const qr::QuantizationReport& r) {
    nb::dict d;
    d["precision"] = precision_name(r.precision);
    d["total_bits"] = r.total_bits;
    const int magnitude_bits = r.total_bits - 1 - r.fractional_bits;
    d["magnitude_bits"] = magnitude_bits;
    d["fractional_bits"] = r.fractional_bits;
    d["q_format"] = "Q" + std::to_string(magnitude_bits) + "." + std::to_string(r.fractional_bits);
    d["token"] = "i" + std::to_string(r.total_bits) + "f" + std::to_string(r.fractional_bits);
    d["magnitude_codes"] = r.magnitude_codes;
    d["posterior_codes"] = r.posterior_codes;
    d["step"] = r.step;
    d["ceiling"] = r.ceiling;
    d["posterior_ceiling"] = r.posterior_ceiling;
    d["route_kind"] = route_kind_name(r.route_kind);
    d["interface"] = interface_name(r.interface_rule);
    d["wide_route"] = r.wide_route;

    const qr::QuantizationInputs& in = r.inputs;
    nb::dict priors;
    priors["count"] = in.prior_count;
    priors["exact_zero"] = r.exact_zero;
    priors["zeroed"] = r.zeroed;
    priors["zeroed_max_steps"] = r.zeroed_max_steps;
    priors["sign_flipped"] = r.sign_flipped;
    priors["clipped"] = r.clipped;
    priors["distinct"] = in.distinct_priors;
    priors["distinct_codes"] = r.distinct_codes;
    priors["merged"] = r.merged_priors;
    priors["max_abs"] = in.max_abs;
    priors["min_abs_nonzero"] = in.min_abs_nonzero;
    priors["max_abs_error"] = r.max_abs_error;
    d["priors"] = priors;

    nb::dict rank;
    rank["rank_preserving"] = r.rank_preserving;
    rank["ranked_groups"] = r.rank.ranked_groups;
    rank["rank_collisions"] = r.rank.rank_collisions;
    rank["adjusted_groups"] = r.rank.adjusted_groups;
    rank["adjusted_bits"] = r.rank.adjusted_bits;
    d["rank"] = rank;

    nb::dict structure;
    structure["max_col_degree"] = in.max_col_degree;
    structure["max_row_degree"] = in.max_row_degree;
    nb::list histogram;
    for (const auto count : in.col_degree_histogram) histogram.append(count);
    structure["col_degree_histogram"] = histogram;
    structure["max_group_distinct"] = in.max_group_distinct;
    structure["first_iteration_bound"] = in.first_iteration_bound;
    structure["graph"] = r.route_kind == qr::QuantizationRouteKind::SectorLocal ? "sector_local" : "parent";
    d["structure"] = structure;

    nb::dict transform;
    transform["offset"] = r.transform.offset;
    transform["clamp"] = r.transform.clamp;
    transform["degree_one"] = r.transform.degree_one;
    transform["cap"] = r.transform.cap;
    transform["normalization_q15"] = r.transform.normalization_q15;
    d["transform"] = transform;
    return d;
}

inline nb::dict report_dict(const qr::SectorQuantizationReport& r) {
    nb::dict d = report_dict(r.combined);
    nb::list sectors;
    for (const auto& sector : r.sectors) sectors.append(report_dict(sector));
    d["sectors"] = sectors;
    return d;
}

template <class Report>
nb::object report_object(const Report* report) {
    return report ? nb::object(report_dict(*report)) : nb::none();
}

// Call `use(report)` on the owner's report. Set `Locked` for CPU owners whose
// GIL-released calls or setters can replace the report, so it is copied under
// the owner's call lock (OwnerCall) before `use` runs.
template <bool Locked, class Owner, class Getter, class Use>
decltype(auto) with_report(const Owner& self, const Getter& getter, Use&& use) {
    if constexpr (Locked) {
        using Report = std::remove_cvref_t<decltype(*getter(self))>;
        const auto copy = OwnerCall(&self).released([&] {
            const auto* r = getter(self);
            return r ? std::optional<Report>(*r) : std::nullopt;
        });
        return use(copy ? &*copy : static_cast<const Report*>(nullptr));
    } else {
        return use(getter(self));
    }
}

// Bind `precision`, `fractional_bits` and `integer_bits` (the last one is output only).
// Integer formats read them from the report (`integer_bits` is I in the
// 2^(I + F) - 1 ceiling). Float formats return `float_name`, None and None.
// `getter` and `Locked` work as in bind_quantization_readback.
template <bool Locked = false, class Class, class Getter>
void bind_precision_readbacks(Class& cls, const char* float_name, Getter getter) {
    using Owner = typename Class::Type;
    cls.def_prop_ro("precision", [getter, float_name](const Owner& self) {
            return with_report<Locked>(self, getter, [&](const auto* r) {
                return std::string(r ? precision_name(r->precision) : float_name);
            });
        }, "Return the owner's precision: 'f32', 'f64', 'i16' or 'i8'.");
    cls.def_prop_ro("fractional_bits", [getter](const Owner& self) -> nb::object {
            return with_report<Locked>(self, getter, [](const auto* r) -> nb::object {
                return r ? nb::cast(r->fractional_bits) : nb::none();
            });
        }, nb::for_getter(nb::sig("def fractional_bits(self, /) -> int | None")),
        "Fractional bits per integer message, or None for float precisions.");
    cls.def_prop_ro("integer_bits", [getter](const Owner& self) -> nb::object {
            return with_report<Locked>(self, getter, [](const auto* r) -> nb::object {
                if (!r) return nb::none();
                int width = 0;
                while (width < 62 && (1LL << width) - 1 < r->magnitude_codes) ++width;
                return nb::cast(width - r->fractional_bits);
            });
        }, nb::for_getter(nb::sig("def integer_bits(self, /) -> int | None")),
        "Sign-exclusive integer bits of integer messages, or None for floats.");
}

// Bind the read-only `quantization` property. `getter(const Owner&)` returns
// a pointer to the owner's report, or null for float formats. `Locked` (see
// with_report) reads it under the owner's call lock.
template <bool Locked = false, class Class, class Getter>
void bind_quantization_readback(Class& cls, Getter getter) {
    using Owner = typename Class::Type;
    cls.def_prop_ro(
        "quantization",
        [getter](const Owner& self) {
            return with_report<Locked>(self, getter, [](const auto* r) { return report_object(r); });
        },
        nb::for_getter(nb::sig("def quantization(self, /) -> dict | None")),
        kQuantizationDoc);
}

}  // namespace ldpc_py::quantization_readback

#endif  // LDPC_PYTHON_QUANTIZATION_READBACK_HPP
