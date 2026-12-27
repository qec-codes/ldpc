// layered_member_generation.hpp
//
// Generates the members of a layered serial ensemble. The bindings call it
// once, at construction. It runs on the host only and is private: neither
// ldpc.hpp nor the CUDA owners include it.

#ifndef LDPC_DECODERS_ENSEMBLE_LAYERED_MEMBER_GENERATION_HPP
#define LDPC_DECODERS_ENSEMBLE_LAYERED_MEMBER_GENERATION_HPP

#include "serial_schedule_ensemble.hpp"

#include <algorithm>
#include <string>

namespace ldpc {

namespace layered_detail {

// Internal constructor resolver. Each
// axis owns its colouring and RNG stream; interleaving never consumes another
// axis's random draws or changes its uniqueness/capacity rule.
template <typename T>
std::vector<SerialEnsembleMember> generate_members_for_axes(
    const PCM& pcm,
    int member_count,
    uint64_t seed,
    const std::vector<SerialEnsembleAxis>& axes,
    SerialEnsembleColouringSpec colouring = {},
    const std::vector<std::vector<int>>* layers = nullptr,
    int member_cap = static_cast<int>(SerialEnsembleCpuVoice::kMemberCap)) {
    if (member_count < 1 || member_count > member_cap) {
        const std::string message =
            "serial ensemble: ensemble_size must be in [1, " +
            std::to_string(member_cap) + "]";
        LDPC_THROW(message.c_str());
    }
    if (!axes.empty() && axes.size() != 1 &&
        axes.size() != static_cast<std::size_t>(member_count)) {
        LDPC_THROW("axes must contain one entry or one entry per member");
    }
    for (const auto axis : axes) {
        if (axis != SerialEnsembleAxis::HorizontalChecks &&
            axis != SerialEnsembleAxis::VerticalBits) {
            LDPC_THROW("axes contains an invalid serial ensemble axis");
        }
    }
    const auto axis_for = [&](int member) {
        return axes.empty() ? SerialEnsembleAxis::HorizontalChecks
                            : axes[axes.size() == 1 ? 0 :
                                   static_cast<std::size_t>(member)];
    };
    int horizontal_count = 0;
    for (int member = 0; member < member_count; ++member) {
        horizontal_count += axis_for(member) == SerialEnsembleAxis::HorizontalChecks;
    }
    if (horizontal_count == 0 || horizontal_count == member_count) {
        // One axis: the homogeneous generator's RNG stream, output and supplied layers.
        return SerialScheduleEnsemble<T>::generate_layered_members(
            pcm, member_count, seed, axis_for(0), colouring, nullptr, layers,
            member_cap);
    }
    if (layers != nullptr) {
        LDPC_THROW("mixed-axis layered members cannot use one layers partition; "
                   "supply explicit members with independently prepared axis orders");
    }
    // A lone member of one axis is not a single path of the cohort.
    if (colouring.strategy == SerialEnsembleColouring::Auto)
        colouring.strategy = SerialEnsembleColouring::Dsatur;
    auto horizontal = SerialScheduleEnsemble<T>::generate_layered_members(
        pcm, horizontal_count, seed, SerialEnsembleAxis::HorizontalChecks,
        colouring, nullptr, nullptr, member_cap);
    auto vertical = SerialScheduleEnsemble<T>::generate_layered_members(
        pcm, member_count - horizontal_count, seed,
        SerialEnsembleAxis::VerticalBits, colouring, nullptr, nullptr,
        member_cap);
    std::vector<SerialEnsembleMember> generated;
    generated.reserve(static_cast<std::size_t>(member_count));
    std::size_t next_horizontal = 0, next_vertical = 0;
    for (int member = 0; member < member_count; ++member) {
        generated.push_back(axis_for(member) == SerialEnsembleAxis::HorizontalChecks
            ? std::move(horizontal[next_horizontal++])
            : std::move(vertical[next_vertical++]));
    }
    return generated;
}

// The layered family's capacity rule, decided once here for every constructor
// that draws a cohort. A layered cohort needs, on each axis it spans, as many
// distinct layer orders as it has members there (L! of that axis's colouring).
// A layered family the surface inferred (the caller named neither `layered`,
// nor a partition, nor a colouring) that cannot supply them resolves to the
// random family on the same count, seed and axes, and `family` says so. An
// explicit request refuses in the surface's own voice (`Voice::refuse`),
// naming L, L! and the `layered=False` opt-out. Every cohort the layered
// family holds keeps its members and RNG stream. The capacity check colours each axis once more than the draw
// does; that is construction-time work only.
template <typename Voice, typename T>
std::vector<SerialEnsembleMember> generate_cohort(
    const PCM& pcm,
    int member_count,
    uint64_t seed,
    const std::vector<SerialEnsembleAxis>& axes,
    bool layered,
    bool inferred,
    SerialEnsembleColouringSpec colouring,
    const std::vector<std::vector<int>>* layers,
    int member_cap,
    SerialEnsembleMemberFamily& family) {
    family = SerialEnsembleMemberFamily::Random;
    if (!layered) {
        return SerialScheduleEnsemble<T>::generate_members(
            pcm, member_count, seed, axes, member_cap);
    }
    // Malformed requests (count, axes, a partition beside mixed axes) keep the
    // generator's own refusals, in their own order.
    const bool well_formed = member_count >= 1 && member_count <= member_cap &&
        (axes.empty() || axes.size() == 1 ||
         axes.size() == static_cast<std::size_t>(member_count)) &&
        std::all_of(axes.begin(), axes.end(), [](SerialEnsembleAxis axis) {
            return axis == SerialEnsembleAxis::HorizontalChecks ||
                   axis == SerialEnsembleAxis::VerticalBits;
        });
    int horizontal = 0;
    for (int member = 0; well_formed && member < member_count; ++member) {
        horizontal += (axes.empty() ? SerialEnsembleAxis::HorizontalChecks
            : axes[axes.size() == 1 ? 0 : static_cast<std::size_t>(member)]) ==
            SerialEnsembleAxis::HorizontalChecks;
    }
    const bool mixed = horizontal != 0 && horizontal != member_count;
    if (well_formed && !(mixed && layers != nullptr)) {
        for (const auto axis : {SerialEnsembleAxis::HorizontalChecks,
                                SerialEnsembleAxis::VerticalBits}) {
            const int count = axis == SerialEnsembleAxis::HorizontalChecks
                ? horizontal : member_count - horizontal;
            if (count < 2) {
                continue;
            }
            const int layer_count = build_validated_plan(
                pcm, axis, colouring, nullptr, layers)->layer_count();
            const std::size_t orders = ensemble_detail::saturating_factorial(
                layer_count, static_cast<std::size_t>(count));
            if (orders >= static_cast<std::size_t>(count)) {
                continue;
            }
            if (inferred && layers == nullptr) {
                return SerialScheduleEnsemble<T>::generate_members(
                    pcm, member_count, seed, axes, member_cap);
            }
            Voice::refuse(
                "layered ensemble_size " + std::to_string(count) + " on the " +
                (axis == SerialEnsembleAxis::HorizontalChecks ? "horizontal"
                                                              : "vertical") +
                " axis exceeds the " + std::to_string(orders) +
                " distinct layer orders available from L = " +
                std::to_string(layer_count) + " layers (L! = " +
                std::to_string(orders) +
                "); layered=False draws the random family instead");
        }
    }
    auto members = generate_members_for_axes<T>(pcm, member_count, seed, axes,
                                                colouring, layers, member_cap);
    family = SerialEnsembleMemberFamily::Layered;
    return members;
}

}  // namespace layered_detail

}  // namespace ldpc

#endif
