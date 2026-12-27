// call/syndrome_input.hpp
//
// Prepare syndromes as one 0/1 byte per detector, row by row. Matching contiguous arrays are read in place, and other
// inputs are converted once.
//
// Constraints: hold the GIL. The caller keeps the input object alive until the call returns. SyndromeInput retains any
// borrowed array view or NumPy conversion.
// Extension points: visit_syndrome_dtype selects supported dtypes, and SyndromeWords supplies error messages.
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include "array_output.hpp"
#include "numpy_rows.hpp"
#include "ldpc/decoders/core/detail/flat_rows.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace ldpc_py {

// Return whether any byte is outside {0, 1} in one branchless pass that vectorises.
inline bool has_non_binary_byte(const std::uint8_t* bytes, std::size_t count) noexcept {
    std::uint8_t high = 0;
    for (std::size_t i = 0; i < count; ++i) high |= static_cast<std::uint8_t>(bytes[i] & 0xFEU);
    return high != 0U;
}

// Copy `width` elements spaced `step` bytes apart into `out` as bytes, and return the bitwise OR of all bits above bit
// 0 (negative values set upper bits). That rejects values outside {0, 1} so 256 cannot truncate to 0. For bool inputs,
// any nonzero element becomes 1. Elements are read with memcpy because the input may be unaligned.
template <typename Source, bool Truth>
std::make_unsigned_t<Source> narrow_binary_row(const unsigned char* row, std::int64_t step, std::size_t width,
                                               std::uint8_t* out) {
    using Bits = std::make_unsigned_t<Source>;
    Bits high = 0;
    const auto narrow = [&](std::int64_t apart) {
        for (std::size_t i = 0; i < width; ++i) {
            Source value;
            std::memcpy(&value, row + static_cast<std::int64_t>(i) * apart, sizeof value);
            if constexpr (!Truth) high |= static_cast<Bits>(static_cast<Bits>(value) & ~Bits{1});
            out[i] = static_cast<std::uint8_t>(Truth ? value != 0 : value);
        }
    };
    // Specialise contiguous rows with a constant stride so the loop vectorises.
    if (step == static_cast<std::int64_t>(sizeof(Source))) narrow(sizeof(Source));
    else narrow(step);
    return high;
}

// Calls `fn.template operator()<Source, Truth>()` for bool and the eight integer types, and returns false for any other.
template <typename Fn>
bool visit_syndrome_dtype(nanobind::dlpack::dtype dtype, Fn&& fn) {
    using Code = nanobind::dlpack::dtype_code;
    const auto is = [&](Code code, int bits) { return dtype.code == static_cast<std::uint8_t>(code) && dtype.bits == bits; };
    if (is(Code::Bool, 8)) fn.template operator()<std::uint8_t, true>();
    else if (is(Code::UInt, 8)) fn.template operator()<std::uint8_t, false>();
    else if (is(Code::UInt, 16)) fn.template operator()<std::uint16_t, false>();
    else if (is(Code::UInt, 32)) fn.template operator()<std::uint32_t, false>();
    else if (is(Code::UInt, 64)) fn.template operator()<std::uint64_t, false>();
    else if (is(Code::Int, 8)) fn.template operator()<std::int8_t, false>();
    else if (is(Code::Int, 16)) fn.template operator()<std::int16_t, false>();
    else if (is(Code::Int, 32)) fn.template operator()<std::int32_t, false>();
    else if (is(Code::Int, 64)) fn.template operator()<std::int64_t, false>();
    else return false;
    return true;
}

// Holds error messages for wrong dimensions (null if the caller rejects them), an unsupported dtype, an object that
// NumPy cannot convert to a valid array, and a wrong detector count (null to accept any count).
struct SyndromeWords {
    const char* dimensions;
    const char* type;
    const char* object;
    const char* detectors;
};

struct SyndromeInput {
    static constexpr const char* kNotBinary = "syndrome entries must be binary";
    const std::uint8_t* data = nullptr;  // null when reading fails
    std::size_t shots = 0, detectors = 0;
    bool binary = false;            // true when all bytes are verified 0 or 1 (always true for one shot)
    const char* refusal = nullptr;  // error message on failure, or null if neither an array nor a sequence

    SyndromeInput() = default;
    // `dimensions` is 1 for one shot and 2 for a batch.
    SyndromeInput(nanobind::handle given, int dimensions, std::size_t expected, const SyndromeWords& words) {
        namespace nb = nanobind;
        if (read(given, dimensions, expected, words)) return;
        const SyndromeWords converted{words.object, words.type, words.object, words.detectors};
        try {
            const nb::module_ numpy = nb::module_::import_("numpy");
            converted_ = numpy.attr("asarray")(given);
            if (nb::cast<int>(converted_.attr("ndim")) == 0) return;
            // An empty list has no type.
            if (nb::cast<std::size_t>(converted_.attr("size")) == 0) converted_ = converted_.attr("astype")("uint8");
            if (read(converted_, dimensions, expected, converted)) return;
            // Remaining inputs are object arrays of ints and non-native-endian ints.
            const nb::object index = numpy.attr("frompyfunc")(nb::module_::import_("operator").attr("index"), 1, 1);
            converted_ = index(converted_).attr("astype")("int64");
            if (read(converted_, dimensions, expected, converted)) return;
        } catch (const nb::python_error& error) {
            if (!error.matches(PyExc_TypeError) && !error.matches(PyExc_ValueError) && !error.matches(PyExc_OverflowError))
                throw;
        }
        refusal = words.object;
    }

private:
    // Return true if `given` is read or rejected directly.
    bool read(nanobind::handle given, int dimensions, std::size_t expected, const SyndromeWords& words) {
        const NumpyRows::Rows rows = numpy_rows.input_rows(given.ptr(), dimensions);
        if (rows.data != nullptr) {
            shots = rows.shots;
            detectors = rows.width;
            if (words.detectors != nullptr && detectors != expected) refusal = words.detectors;
            else if (rows.kind == NumpyRows::Integers) take<std::int64_t, false>(rows.data, rows.row_stride, rows.column_stride);
            else if (rows.kind == NumpyRows::Truths) take<std::uint8_t, true>(rows.data, rows.row_stride, rows.column_stride);
            else take<std::uint8_t, false>(rows.data, rows.row_stride, rows.column_stride);
            return true;
        }
        if (PyList_CheckExact(given.ptr()) || PyTuple_CheckExact(given.ptr()))
            return walk(given.ptr(), dimensions, words.detectors != nullptr ? expected : 0);
        // Import once, since a DLPack producer may return new memory next time.
        if (!nanobind::try_cast(readable(given), lent_, false)) return false;
        const bool batch = dimensions == 2;
        if (static_cast<int>(lent_.ndim()) != dimensions) {
            refusal = words.dimensions;
        } else if (lent_.device_type() != nanobind::device::cpu::value) {
            refusal = "syndromes must be in CPU memory";
        } else {
            shots = batch ? lent_.shape(0) : 1;
            detectors = lent_.shape(batch);
            const bool known = visit_syndrome_dtype(lent_.dtype(), [&]<typename Source, bool Truth>() {
                constexpr auto size = static_cast<std::int64_t>(sizeof(Source));
                if (words.detectors != nullptr && detectors != expected) refusal = words.detectors;
                else take<Source, Truth>(static_cast<const unsigned char*>(lent_.data()), batch ? lent_.stride(0) * size : 0,
                                         lent_.stride(batch) * size);
            });
            if (!known) refusal = words.type;
        }
        return true;
    }

    // Read lists or tuples of 0 and 1 with `expected` entries per row (0 allows any width). NumPy handles other cases.
    bool walk(PyObject* given, int dimensions, std::size_t expected) {
        const auto size = [](PyObject* row) {
            return PyList_CheckExact(row) || PyTuple_CheckExact(row) ? static_cast<std::size_t>(PySequence_Fast_GET_SIZE(row)) : 0;
        };
        const std::size_t count = dimensions == 2 ? size(given) : 1;
        PyObject* const* const given_rows = dimensions == 2 ? PySequence_Fast_ITEMS(given) : &given;
        const std::size_t width = count == 0 ? 0 : size(given_rows[0]);
        if (width == 0 || (expected != 0 && width != expected)) return false;
        std::uint8_t* out = narrowed_.reset(count, width, false).data;
        for (std::size_t shot = 0; shot < count; ++shot) {
            if (size(given_rows[shot]) != width) return false;
            PyObject* const* const entries = PySequence_Fast_ITEMS(given_rows[shot]);
            for (std::size_t i = 0; i < width; ++i) {
                const long value = PyLong_Check(entries[i]) ? PyLong_AsLong(entries[i]) : -1;
                if (value != 0 && value != 1) {
                    PyErr_Clear();  // an integer beyond a long
                    return false;
                }
                *out++ = static_cast<std::uint8_t>(value);
            }
        }
        shots = count;
        detectors = width;
        data = narrowed_.data.get();
        binary = true;
        return true;
    }

    template <typename Source, bool Truth>
    void take(const unsigned char* first, std::int64_t row_step, std::int64_t column_step) {
        static constexpr std::uint8_t none = 0;
        data = &none;
        binary = true;
        if (shots == 0 || detectors == 0) return;
        if constexpr (sizeof(Source) == 1) {
            // The decoder checks the bytes of a larger batch while it reads them.
            const bool checked = Truth || shots == 1;
            if ((detectors == 1 || column_step == 1) && (shots == 1 || row_step == static_cast<std::int64_t>(detectors)) &&
                !(checked && has_non_binary_byte(first, shots * detectors))) {
                data = first;
                binary = checked;
                return;
            }
        }
        const ldpc::detail::MutableRowsView rows = narrowed_.reset(shots, detectors, false);
        std::make_unsigned_t<Source> high = 0;
        for (std::size_t shot = 0; shot < shots; ++shot)
            high |= narrow_binary_row<Source, Truth>(first + static_cast<std::int64_t>(shot) * row_step, column_step, detectors,
                                                     rows.data + shot * rows.stride);
        data = high == 0 ? rows.data : nullptr;
        if (high != 0) refusal = kNotBinary;
    }

    nanobind::ndarray<nanobind::ro> lent_;
    nanobind::object converted_;
    ldpc::detail::OwnedRows narrowed_;
};

// Read syndromes for a call, or throw ValueError.
inline SyndromeInput read_syndromes(nanobind::handle given, int dimensions, std::size_t expected, const SyndromeWords& words) {
    SyndromeInput rows(given, dimensions, expected, words);
    if (rows.data == nullptr) throw nanobind::value_error(rows.refusal != nullptr ? rows.refusal : words.object);
    return rows;
}

}  // namespace ldpc_py
