// decoders/member_cutoff.hpp
//
// Parse and format `member_cutoff` in one place for every owner that runs members (the ensembles,
// their pipelines and the sector decoder).
#pragma once

#include <nanobind/nanobind.h>

#include <string>

namespace ldpc_py {

// 'arrival' sets the native arrival_cutoff.
inline bool parse_member_cutoff(const std::string& name) {
    if (name == "arrival") return true;
    if (name != "complete_round") throw nanobind::value_error("member_cutoff must be complete_round or arrival");
    return false;
}
inline const char* member_cutoff_name(bool arrival) noexcept {
    return arrival ? "arrival" : "complete_round";
}

}  // namespace ldpc_py
