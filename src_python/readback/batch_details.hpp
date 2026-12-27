// readback/batch_details.hpp
//
// Define `BatchDetails`, returned alongside the output rows by
// `batch_decode(..., details=True)` across every decoder family.
//
// Each field is a NumPy array with one entry per shot, or None when that
// decoder route does not report it. Bindings populate the record from the
// call's output arrays without storing it on the decoder. Python decoder
// classes (sector passing and windows) construct `BatchDetails` directly.

#ifndef LDPC_PYTHON_BATCH_DETAILS_HPP
#define LDPC_PYTHON_BATCH_DETAILS_HPP

#include <string>
#include <utility>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

namespace ldpc_py {
namespace nb = nanobind;

struct BatchDetails {
    nb::object iterations = nb::none();
    nb::object converged = nb::none();
    nb::object selected_member = nb::none();
    nb::object route = nb::none();
};

// Convert convergence flags to a NumPy bool array without copying native 0/1
// uint8 buffers. Return None and bool arrays unchanged, and view uint8 arrays
// over the same bytes as bool_.
inline nb::object converged_bool_flags(nb::object flags) {
    if (flags.is_none()) return flags;
    nb::module_ np = nb::module_::import_("numpy");
    nb::object bool_dtype = np.attr("bool_");
    nb::object array = np.attr("asarray")(std::move(flags));
    const std::string name = nb::cast<std::string>(array.attr("dtype").attr("name"));
    if (name == "bool") return array;
    if (name == "uint8") return array.attr("view")(bool_dtype);
    return np.attr("asarray")(std::move(array), bool_dtype);
}

// Return only `rows`, or `(rows, details)` when `details` is True.
template <typename Rows>
nb::object batch_result(Rows&& rows, bool details, BatchDetails&& record) {
    nb::object out = nb::cast(std::forward<Rows>(rows));
    if (!details) return out;
    record.converged = converged_bool_flags(std::move(record.converged));
    return nb::make_tuple(std::move(out), nb::cast(std::move(record)));
}

// Declare stub signatures for CPU batch methods, returning `rows` or
// `(rows, BatchDetails)` when `details=True` (matching `kCudaBatchType` in
// `src_python/gpu/cuda_bindings.hpp`).
#define LDPC_PY_BATCH_RETURN                                                                                         \
    "Annotated[NDArray[numpy.uint8], dict(shape=(None, None))] | "                                                  \
    "tuple[Annotated[NDArray[numpy.uint8], dict(shape=(None, None))], BatchDetails]"
inline constexpr const char* kBatchDecodeSig =
    "def batch_decode(self, syndromes: object, *, num_threads: int = 0, details: bool = False, "
    "bit_packed: bool = False) -> "
    LDPC_PY_BATCH_RETURN;
inline constexpr const char* kBatchDecodeCorrectionSig =
    "def batch_decode_correction(self, syndromes: object, *, num_threads: int = 0, details: bool = False) -> "
    LDPC_PY_BATCH_RETURN;
inline constexpr const char* kSolverBatchDecodeSig =
    "def batch_decode(self, syndromes: object, *, num_threads: int = 0, details: bool = False, llrs: object = None, "
    "bit_packed: bool = False) -> "
    LDPC_PY_BATCH_RETURN;
inline constexpr const char* kSolverBatchCorrectionSig =
    "def batch_decode_correction(self, syndromes: object, *, num_threads: int = 0, details: bool = False, llrs: object = None) -> "
    LDPC_PY_BATCH_RETURN;
#undef LDPC_PY_BATCH_RETURN

inline constexpr const char* kBatchDetailsDoc =
    "Record which shots ``batch_decode(..., details=True)`` solved and how.\n"
    "\n"
    ">>> rows, details = decoder.batch_decode(syndromes, details=True)\n"
    ">>> solved = rows[details.converged]\n"
    "\n"
    "Each attribute is a NumPy array with one entry per shot, or None when the\n"
    "decoder does not report it.\n"
    "\n"
    "Attributes\n"
    "----------\n"
    "converged : numpy.ndarray of bool, shape (shots,), or None\n"
    "    Whether the decoder verified that the shot's syndrome was satisfied,\n"
    "    after BP or repair. In sector passing with ``proof='logical_sector'``,\n"
    "    satisfying the sector that holds the observables is sufficient. Unsolved\n"
    "    shots still have an output row.\n"
    "iterations : numpy.ndarray of int32, shape (shots,), or None\n"
    "    BP iterations run for each shot.\n"
    "selected_member : numpy.ndarray of int32, shape (shots,), or None\n"
    "    Ensemble member whose correction was used, or -1 if no member solved the\n"
    "    shot.\n"
    "route : numpy.ndarray of uint8, shape (shots,), or None\n"
    "    In sector passing, index into ``ldpc.sector.SECTOR_ROUTES`` showing how\n"
    "    each shot was solved.\n";

inline void bind_batch_details(nb::module_& m) {
    nb::class_<BatchDetails>(m, "BatchDetails", kBatchDetailsDoc)
        .def("__init__",
             [](BatchDetails* self, nb::object iterations, nb::object converged, nb::object selected_member,
                nb::object route) {
                 new (self) BatchDetails{std::move(iterations), converged_bool_flags(std::move(converged)),
                                         std::move(selected_member), std::move(route)};
             },
             nb::kw_only(), nb::arg("iterations") = nb::none(), nb::arg("converged") = nb::none(),
             nb::arg("selected_member") = nb::none(),
             nb::arg("route") = nb::none(), kBatchDetailsDoc)
        .def_prop_ro("iterations", [](const BatchDetails& self) { return self.iterations; })
        .def_prop_ro("converged", [](const BatchDetails& self) { return self.converged; })
        .def_prop_ro("selected_member", [](const BatchDetails& self) { return self.selected_member; })
        .def_prop_ro("route", [](const BatchDetails& self) { return self.route; });
}

}  // namespace ldpc_py
#endif  // LDPC_PYTHON_BATCH_DETAILS_HPP
