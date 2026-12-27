// call/array_types.inc
//
// Define the `ValueError` helper, NumPy ndarray type aliases, output buffer
// imports from `array_output.hpp` and `int32` vector conversion.
//
// `decoder_bindings.inc` includes this file for CPU input and output
// conversion.
// Nothing here is public API.

[[noreturn]] static void throw_value_error(const std::string& message) {
    throw nb::value_error(message.c_str());
}

// ---------------------------------------------------------------------------
// Helpers for contiguous NumPy batch buffers.
//
// Inspect and convert Python objects (including empty row widths) while
// holding the GIL. Only the C++ decode call releases the GIL.
// Flat batch engines write directly into the NumPy-adopted BatchOutputBlock
// allocation.
// ---------------------------------------------------------------------------

using ByteMatrix = nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>>;
using ByteVector = nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>>;
using Int32Vector = nb::ndarray<nb::numpy, int32_t, nb::ndim<1>>;
template <typename T>
using FloatVector = nb::ndarray<nb::numpy, T, nb::ndim<1>>;

using ldpc_py::OutputBuf;
using ldpc_py::alloc_output;
using ldpc_py::adopt_output;
using ldpc_py::copy_output;

static Int32Vector ints_to_ndarray(const std::vector<int>& values) {
    return copy_output<int32_t, Int32Vector>(values);
}
