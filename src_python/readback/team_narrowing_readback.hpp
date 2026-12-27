// readback/team_narrowing_readback.hpp
//
// Convert runtime::TeamNarrowing (runtime/worker_pool.hpp) into a Python dict with `requested`, `admitted`,
// `slot_bytes`, `budget_bytes` and `reason` when a byte budget admitted fewer workers than a call requested, or None
// when the call was not narrowed.
//
// Used for counters['team_narrowing'] on the sector-passing decoder and last_batch_team_narrowing on other decoders.

#ifndef LDPC_PYTHON_TEAM_NARROWING_READBACK_HPP
#define LDPC_PYTHON_TEAM_NARROWING_READBACK_HPP

#include "ldpc/runtime/worker_pool.hpp"

#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

namespace ldpc_py::team_narrowing_readback {
namespace nb = nanobind;

inline nb::object team_narrowing_dict(const ldpc::runtime::TeamNarrowing& record) {
    if (!record.reason) return nb::none();
    nb::dict out;
    out["requested"] = record.requested;
    out["admitted"] = record.admitted;
    out["slot_bytes"] = record.slot_bytes;
    out["budget_bytes"] = record.budget_bytes;
    out["reason"] = std::string(record.reason);
    return out;
}

// Define the docstring for every decoder's last_batch_team_narrowing property.
inline constexpr const char* kLastBatchTeamNarrowingDoc =
    "Return a dict when the repair-pool byte budget gave the last batch call fewer workers "
    "than requested, or None otherwise. Keys are ``requested`` and ``admitted`` (worker "
    "counts), ``slot_bytes`` (bytes per repair worker clone), ``budget_bytes`` (the "
    "repair-pool byte budget) and ``reason``. A narrowed call returns the same rows.";

}  // namespace ldpc_py::team_narrowing_readback

#endif  // LDPC_PYTHON_TEAM_NARROWING_READBACK_HPP
