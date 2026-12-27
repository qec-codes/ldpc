// colouring_options.hpp
//
// The colouring strategies that BP and the ensembles share, their validation, and the record of which one ran.
//
// Auto is resolved from the shape of the caller's paths. An explicit strategy keeps its meaning. To add one, extend the
// shared validator and the planner.
#ifndef LDPC_UTILS_COLOURING_OPTIONS_HPP
#define LDPC_UTILS_COLOURING_OPTIONS_HPP
#include "../core/error.hpp"
namespace ldpc {
// The values are fixed: provenance fingerprints and recorded schedules carry them.
enum class SerialEnsembleColouring { Dsatur = 0, WeightAscending = 4, Auto = 5 };
struct SerialEnsembleColouringSpec {
    SerialEnsembleColouring strategy = SerialEnsembleColouring::Auto;
    bool operator==(const SerialEnsembleColouringSpec&) const = default;
};
inline void validate_colouring_spec(SerialEnsembleColouringSpec spec) {
    switch (spec.strategy) {
    case SerialEnsembleColouring::Dsatur:
    case SerialEnsembleColouring::WeightAscending:
    case SerialEnsembleColouring::Auto: return;
    }
    LDPC_THROW("unsupported layered colouring strategy");
}
// Auto or an explicit Dsatur: beside `layers=`, explicit members, the random family or unlayered paths both pass, and
// WeightAscending is refused.
inline bool is_default_colouring(const SerialEnsembleColouringSpec& spec) {
    return spec.strategy == SerialEnsembleColouring::Auto || spec.strategy == SerialEnsembleColouring::Dsatur;
}
// Auto colours with DSATUR; a caller that runs one vertical path without a `layers=` cover of its own asks for WeightAscending here.
inline SerialEnsembleColouringSpec single_path_colouring(SerialEnsembleColouringSpec spec, bool horizontal, bool layers_supplied) {
    if (spec.strategy == SerialEnsembleColouring::Auto && !horizontal && !layers_supplied)
        spec.strategy = SerialEnsembleColouring::WeightAscending;
    return spec;
}
} // namespace ldpc
#endif
