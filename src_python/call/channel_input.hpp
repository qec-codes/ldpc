// call/channel_input.hpp
//
// Convert Python channel priors for matrix-decoder constructors
// (`channel_vector`) and channel updates (`ChannelArg`, `LlrArg`), and format
// the error message for non-vector inputs. Public constructors expand scalar
// probabilities before calling these helpers.
//
// The decoder still converts the values and, except in `update_llrs()`, checks
// their length and range.

#pragma once

#include <cstddef>
#include <cstdint>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "numpy_rows.hpp"

namespace ldpc_py {

inline std::string channel_vector_error(std::string_view keyword) {
    std::string message(keyword);
    message += " must be ";
    if (keyword != "channel_llrs") message += "a probability or ";
    message += "a numeric vector of shape (bit_count,)";
    return message;
}

using ChannelArray = nanobind::ndarray<nanobind::ro, nanobind::ndim<1>, nanobind::device::cpu>;

// Return a contiguous, aligned 1D float32 or float64 CPU array, or an invalid
// array for any other object.
inline ChannelArray channel_array(nanobind::handle source) noexcept {
    ChannelArray array;
    if (nanobind::try_cast(source, array, false) &&
        (array.dtype() == nanobind::dtype<double>() || array.dtype() == nanobind::dtype<float>()) &&
        (array.shape(0) < 2 || array.stride(0) == 1) &&
        reinterpret_cast<std::uintptr_t>(array.data()) % (array.dtype().bits / 8U) == 0) {
        return array;
    }
    return {};
}

// Accept a float array in place or convert a numeric sequence element by
// element. Uses the sequence type in Python signatures.
template <typename T>
struct ChannelArg {
    ChannelArray array;
    mutable std::vector<T> converted;

    // Call `read` with the values as a `float` or `double` span.
    template <typename Read>
    void visit(Read&& read) const {
        if (!array.is_valid()) {
            read(std::span<const T>(converted));
        } else if (array.dtype() == nanobind::dtype<double>()) {
            read(std::span<const double>(static_cast<const double*>(array.data()), array.shape(0)));
        } else {
            read(std::span<const float>(static_cast<const float*>(array.data()), array.shape(0)));
        }
    }
    // Return the values as a vector once, moving a converted sequence out.
    std::vector<T> vector() const {
        if (!array.is_valid()) return std::move(converted);
        std::vector<T> copy;
        visit([&](auto values) { copy.assign(values.begin(), values.end()); });
        return copy;
    }
};

// Extend `ChannelArg` for `update_llrs()` to also accept a single scalar LLR.
template <typename T>
struct LlrArg : ChannelArg<T> {
    bool one = false;

    // Expand a single value to length `bits` and return `*this`.
    const ChannelArg<T>& over(std::size_t bits) const {
        if (one) this->converted.assign(bits, T{this->converted.front()});
        return *this;
    }
};

// A sequence can change between reads. Translate only the failed cast, without
// probing the sequence or converting it again to describe the error.
template <typename T>
std::vector<T> channel_vector(nanobind::handle given, const char* keyword) {
    const nanobind::object prior = readable(given);
    if (ChannelArg<T> stands{channel_array(prior), {}}; stands.array.is_valid()) return stands.vector();
    try {
        return nanobind::cast<std::vector<T>>(prior);
    } catch (const nanobind::cast_error&) {
        throw std::runtime_error(channel_vector_error(keyword));
    }
}

}  // namespace ldpc_py

namespace nanobind::detail {
template <typename T>
struct type_caster<ldpc_py::ChannelArg<T>> {
    using Sequence = make_caster<std::vector<T>>;
    NB_TYPE_CASTER(ldpc_py::ChannelArg<T>, Sequence::Name)

    bool from_python(handle given, uint8_t flags, cleanup_list* cleanup) noexcept {
        const object source = ldpc_py::readable(given);
        value.array = ldpc_py::channel_array(source);
        if (value.array.is_valid()) return true;
        Sequence sequence;
        if (!sequence.from_python(source, flags, cleanup)) return false;
        value.converted = std::move(sequence.value);
        return true;
    }
};

template <typename T>
struct type_caster<ldpc_py::LlrArg<T>> {
    using Many = make_caster<ldpc_py::ChannelArg<T>>;
    NB_TYPE_CASTER(ldpc_py::LlrArg<T>, Many::Name + const_name(" | float"))

    bool from_python(handle source, uint8_t flags, cleanup_list* cleanup) noexcept {
        Many many;
        if (many.from_python(source, flags, cleanup)) {
            static_cast<ldpc_py::ChannelArg<T>&>(value) = std::move(many.value);
            return true;
        }
        const double number = PyFloat_AsDouble(source.ptr());
        value.one = !PyErr_Occurred();
        if (!value.one) PyErr_Clear();
        else value.converted.assign(1, static_cast<T>(number));
        return value.one;
    }
};
}  // namespace nanobind::detail
