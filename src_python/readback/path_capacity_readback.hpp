// readback/path_capacity_readback.hpp
//
// Convert ldpc::PathCapacity (decoders/core/path_capacity.hpp) into a dict with keys `paths`, `requested`,
// `available`, `rounds`, `unit` and `task_threads`. Every CPU and CUDA owner that exposes this record (the sector
// decoder, the serial ensembles and their pipelines) builds it here so the key names and unit strings come from one
// place. This binding only reports facts. Python emits PathOversubscriptionWarning from the configuration record.
#ifndef LDPC_PYTHON_PATH_CAPACITY_READBACK_HPP
#define LDPC_PYTHON_PATH_CAPACITY_READBACK_HPP

#include <nanobind/nanobind.h>

#include "ldpc/decoders/core/path_capacity.hpp"

namespace ldpc_py::path_capacity_readback {

namespace nb = nanobind;

inline constexpr const char* kPathCapacityDoc = R"doc(Report how one shot's paths fit the units that can run in parallel.

Returns
-------
dict
    ``paths`` (paths or ensemble members run per shot), ``requested`` (path
    work units requested at once for one shot), ``available`` (units that can
    run at once for one shot: physical cores in the process affinity on the
    CPU, or device tasks on CUDA), ``rounds`` (``ceil(requested / available)``,
    1 when all paths run at once), ``unit`` (``'threads'`` or
    ``'device tasks'``) and ``task_threads`` (threads per device task in
    ``available``: 512, 128 or the owner's width, or 0 for ``'threads'``).
    This record describes one shot as configured. Each call stores a record
    under ``counters``. The path count is never lowered to fit.
)doc";

inline nb::dict path_capacity_dict(const ldpc::PathCapacity& record) {
    nb::dict out;
    out["paths"] = record.paths;
    out["requested"] = record.requested;
    out["available"] = record.available;
    out["rounds"] = record.rounds;
    out["unit"] = ldpc::path_capacity_unit_name(record.unit);
    out["task_threads"] = record.task_threads;
    return out;
}

}  // namespace ldpc_py::path_capacity_readback

#endif  // LDPC_PYTHON_PATH_CAPACITY_READBACK_HPP
