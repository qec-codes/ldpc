// call/numpy_rows.hpp
//
// Read inputs directly from a NumPy array and copy outputs into an array
// that NumPy allocates, with no intermediate object.
//
// Constraints: hold the GIL for Python objects. Once the module is imported,
// ready() may be called without the GIL. NumPy 1 and 2 share one binary
// interface for these PyArrayObject fields and C API slots, and load() checks
// them against a real array at import time. If they do not match, or before
// load() runs, ready() is false. In that case the input helpers return null,
// output() must not be called, and adopt_row() falls back to nanobind's
// array, as it does for long rows. A matrix decoder still copies each input
// into a vector (syndrome_rows.inc).
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include "array_output.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <numeric>
#include <type_traits>
#include <utility>

namespace ldpc_py {

class NumpyRows {
    struct Array {
        PyObject head;
        char* data;
        int dimensions;
        Py_ssize_t* shape;
        Py_ssize_t* strides;
        PyObject* base;
        PyObject* dtype;
    };
    template <typename T>
    static constexpr int kNumber = std::is_same_v<T, bool> ? 0 : std::is_same_v<T, std::uint8_t> ? 2 : 5;  // else int
    using New = PyObject* (*)(PyTypeObject*, int, const Py_ssize_t*, int, const Py_ssize_t*, void*, int, int, PyObject*);
    PyTypeObject* type_ = nullptr;  // null: not in use
    PyObject* dtypes_[3] = {};      // of each Kind
    New make_ = nullptr;

    static const Array& fields(PyObject* array) noexcept { return *reinterpret_cast<const Array*>(array); }

public:
    enum Kind { Bytes, Truths, Integers };  // uint8; bool, where any byte but 0 is true; int64
    // Describes a 1D (single-shot) or 2D array of one of these types, with row and column strides in bytes. `data` is
    // null for any other object. The caller keeps the array alive.
    struct Rows {
        const std::uint8_t* data = nullptr;
        std::size_t shots = 0, width = 0;
        std::ptrdiff_t row_stride = 0, column_stride = 0;
        Kind kind = Bytes;
    };
    Rows input_rows(PyObject* object, int dimensions) const noexcept {
        if (type_ == nullptr || Py_TYPE(object) != type_) return {};
        const Array& array = fields(object);
        const auto kind = std::find(dtypes_, dtypes_ + 3, array.dtype) - dtypes_;
        if (array.dimensions != dimensions || kind == 3) return {};
        const int last = dimensions - 1;
        return {reinterpret_cast<const std::uint8_t*>(array.data), last == 0 ? 1 : static_cast<std::size_t>(array.shape[0]),
                static_cast<std::size_t>(array.shape[last]), last == 0 ? 0 : array.strides[0], array.strides[last],
                static_cast<Kind>(kind)};
    }
    bool ready() const noexcept { return type_ != nullptr; }
    bool is_array(PyObject* object) const noexcept { return ready() && Py_TYPE(object) == type_; }
    // Return a new 1D or 2D NumPy array of T (bool, uint8 or int).
    template <typename T, typename Source>
    nanobind::object output(const Source* values, std::initializer_list<std::size_t> shape) const {
        Py_ssize_t sizes[2] = {1, 1};
        std::copy(shape.begin(), shape.end(), sizes);
        PyObject* const array =
            make_(type_, static_cast<int>(shape.size()), sizes, kNumber<T>, nullptr, nullptr, 0, 0, nullptr);
        if (array == nullptr) throw nanobind::python_error();
        std::transform(values, values + sizes[0] * sizes[1], reinterpret_cast<T*>(fields(array).data),
                       [](Source value) { return static_cast<T>(value); });
        return nanobind::steal(array);
    }

    void load() noexcept {
        namespace nb = nanobind;
        static constexpr const char* kKinds[] = {"uint8", "bool", "int64"};  // in the order of Kind
        try {
            const nb::module_ numpy = nb::module_::import_("numpy");
            const bool second = nb::hasattr(numpy, "_core");
            const nb::object capsule = nb::module_::import_(second ? "numpy._core._multiarray_umath"
                                                                   : "numpy.core._multiarray_umath").attr("_ARRAY_API");
            void** const api = static_cast<void**>(PyCapsule_GetPointer(capsule.ptr(), nullptr));
            if (api == nullptr) throw nb::python_error();
            NumpyRows found;
            found.type_ = static_cast<PyTypeObject*>(api[2]);
            for (int kind = 0; kind < 3; ++kind)  // each kept for the life of the process
                found.dtypes_[kind] = nb::object(numpy.attr("dtype")(kKinds[kind])).release().ptr();
            found.make_ = reinterpret_cast<New>(api[93]);
            if (reinterpret_cast<PyObject*>(found.type_) != numpy.attr("ndarray").ptr()) return;
            const nb::object probe = numpy.attr("array")(nb::make_tuple(3, 1, 4, 1, 5), nb::arg("dtype") = kKinds[Bytes]);
            const nb::object strided = probe[nb::slice(nb::none(), nb::none(), nb::int_(2))];
            const Rows row = found.input_rows(probe.ptr(), 1), other = found.input_rows(strided.ptr(), 1);
            if (row.width != 5 || row.column_stride != 1 || row.kind != Bytes || std::memcmp(row.data, "\3\1\4\1\5", 5) != 0) return;
            if (other.data != row.data || other.width != 3 || other.column_stride != 2) return;
            const auto holds = [&](const nb::object& copy, const char* kind) {
                return nb::cast<bool>(numpy.attr("array_equal")(copy, probe.attr("astype")(kind).attr("reshape")(1, 5))) &&
                       nb::cast<bool>(copy.attr("dtype").attr("__eq__")(numpy.attr("dtype")(kind)));
            };
            if (!holds(found.output<std::uint8_t>(row.data, {1, 5}), "uint8") ||
                !holds(found.output<int>(row.data, {1, 5}), "int32") ||
                !holds(found.output<bool>(row.data, {1, 5}), "bool")) return;
            for (const Kind kind : {Truths, Integers})
                if (found.input_rows(nb::object(probe.attr("astype")(kKinds[kind])).ptr(), 1).kind != kind) return;
            *this = found;
        } catch (const std::exception&) {  // fall back to nanobind
        }
    }
};

inline NumpyRows numpy_rows;

// Return `source`, or a wrapper when nanobind cannot read it directly. nanobind assumes that buffers have strides and
// sequences end. A ctypes array has no strides, whereas NumPy's view of it does. A ctypes pointer has no end, whereas a
// memoryview of it has no items.
inline nanobind::object readable(nanobind::handle source) noexcept {
    nanobind::object object = nanobind::borrow(source);
    Py_buffer buffer;
    if (numpy_rows.is_array(source.ptr()) || !PyObject_CheckBuffer(source.ptr())) return object;
    if (PyObject_GetBuffer(source.ptr(), &buffer, PyBUF_RECORDS_RO) == 0) {
        const bool strided = buffer.strides != nullptr;
        PyBuffer_Release(&buffer);
        if (!strided) {
            try {
                object = nanobind::module_::import_("numpy").attr("asarray")(source);
            } catch (const std::exception&) {
                object = nanobind::steal(PyMemoryView_FromObject(source.ptr()));
            }
        }
    }
    PyErr_Clear();
    return object.is_valid() ? object : nanobind::none();
}

// Return a new array of T from `values`, using NumpyRows::output() when ready.
template <typename T, typename Source>
nanobind::object new_array(const Source* values, std::initializer_list<std::size_t> shape) {
    if (numpy_rows.ready()) return numpy_rows.output<T>(values, shape);
    const std::size_t count = std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>{});
    auto storage = alloc_output<T>(count);
    std::copy(values, values + count, storage.get());
    return nanobind::cast(adopt_output<T, nanobind::ndarray<nanobind::numpy, T>>(std::move(storage), shape));
}

// Return a block of T, adopting larger blocks as an Array. Copying a short block costs less than handing over its
// buffer.
template <typename T, typename Array>
nanobind::object adopt_block(OutputBuf<T> storage, std::initializer_list<std::size_t> shape) {
    const std::size_t count = std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>{});
    if (count <= 256 && numpy_rows.ready()) return numpy_rows.output<T>(storage.get(), shape);
    return nanobind::cast(adopt_output<T, Array>(std::move(storage), shape));
}

// One returned row of uint8.
struct ByteRow {
    nanobind::object array;
};
using ByteRowArray = nanobind::ndarray<nanobind::numpy, std::uint8_t, nanobind::ndim<1>>;

inline ByteRow adopt_row(OutputBuf<std::uint8_t> storage, std::size_t count) {
    return {adopt_block<std::uint8_t, ByteRowArray>(std::move(storage), {count})};
}

}  // namespace ldpc_py

namespace nanobind::detail {
template <>
struct type_caster<ldpc_py::ByteRow> {
    NB_TYPE_CASTER(ldpc_py::ByteRow, make_caster<ldpc_py::ByteRowArray>::Name)
    static handle from_cpp(ldpc_py::ByteRow&& row, rv_policy, cleanup_list*) noexcept { return row.array.release(); }
};
}  // namespace nanobind::detail
