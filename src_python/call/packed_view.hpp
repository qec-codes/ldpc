// call/packed_view.hpp
//
// Borrow views of bit-packed rows for the CPU and CUDA bindings.
//
// Check metadata before reading any host memory. The caller keeps the array owners alive until the GIL-released call
// returns and its output is published.

#ifndef LDPC_PYTHON_PACKED_VIEW_HPP
#define LDPC_PYTHON_PACKED_VIEW_HPP

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include "numpy_rows.hpp"
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace ldpc_py {
namespace nb = nanobind;

// Holds syndromes for batch_decode(..., bit_packed=True) as `shots` rows of ceil(bits / 8) little-endian bytes,
// `stride` bytes apart. Any trailing bits past `bits` in a row are unused and ignored.
struct PackedRows {
    const std::uint8_t* data = nullptr;
    std::size_t stride = 0, shots = 0;
    nb::ndarray<nb::ro> keep;          // keeps a non-NumPy buffer alive (caller owns NumPy arrays)
    std::vector<std::uint8_t> copied;  // copy used when rows cannot be read in place
};

// Non-overlapping rows of contiguous bytes are read in place. Any other layout (strided columns, or a reversed or
// transposed array) is copied. Only uint8 arrays are accepted, because bool uses one byte per bit.
inline PackedRows read_packed_rows(nb::handle syndromes, std::size_t bits) {
    PackedRows rows;
    NumpyRows::Rows in = numpy_rows.input_rows(syndromes.ptr(), 2);
    if (in.data == nullptr || in.kind != NumpyRows::Bytes) {
        if (!nb::try_cast(readable(syndromes), rows.keep, false) || rows.keep.ndim() != 2 ||
            rows.keep.dtype() != nb::dtype<std::uint8_t>())
            throw nb::value_error("bit_packed=True needs a two-dimensional uint8 array, eight bits to a byte");
        if (rows.keep.device_type() != nb::device::cpu::value)
            throw nb::value_error("syndrome batch must be in CPU memory");
        in = {static_cast<const std::uint8_t*>(rows.keep.data()), rows.keep.shape(0), rows.keep.shape(1),
              rows.keep.stride(0), rows.keep.stride(1)};
    }
    const std::size_t width = (bits + 7) / 8;
    if (in.width != width)
        throw nb::value_error(("bit_packed syndromes of " + std::to_string(bits) + " bits have " + std::to_string(width) +
                               (width == 1 ? " byte" : " bytes") + " a shot, not " + std::to_string(in.width)).c_str());
    rows.shots = in.shots;
    if (rows.shots > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw nb::value_error("batch output size overflow");
    rows.stride = width;
    rows.data = in.data;
    if (!rows.shots || !width) return rows;
    const std::int64_t row = rows.shots > 1 ? in.row_stride : static_cast<std::int64_t>(width);
    const std::int64_t column = width > 1 ? in.column_stride : 1;
    if (column == 1 && row >= static_cast<std::int64_t>(width)) {
        rows.stride = static_cast<std::size_t>(row);
        return rows;
    }
    rows.copied.resize(rows.shots * width);
    for (std::size_t shot = 0; shot < rows.shots; ++shot)
        for (std::size_t byte = 0; byte < width; ++byte)
            rows.copied[shot * width + byte] =
                rows.data[static_cast<std::int64_t>(shot) * row + static_cast<std::int64_t>(byte) * column];
    rows.data = rows.copied.data();
    return rows;
}

} // namespace ldpc_py
#endif // LDPC_PYTHON_PACKED_VIEW_HPP
