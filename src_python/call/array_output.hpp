// call/array_output.hpp
//
// Manage NumPy output buffers shared across the central, sector, window and
// CUDA bindings. `OutputBuf` retains unique ownership until `adopt_output`
// builds its capsule. `alloc_output` checks for element-count overflow before
// allocating through `OutputAllocator`.
#ifndef LDPC_PYTHON_ARRAY_OUTPUT_HPP
#define LDPC_PYTHON_ARRAY_OUTPUT_HPP

#include <nanobind/nanobind.h>
#include "ldpc/runtime/output_allocator.hpp"
#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <utility>

namespace ldpc_py {

template <typename Element>
using OutputBuf = ldpc::runtime::OutputBuffer<Element>;

template <typename Element>
OutputBuf<Element> alloc_output(std::size_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(Element))
        throw nanobind::value_error("batch output size overflow");
    return ldpc::runtime::allocate_output_buffer<Element>(count);
}

template <typename Element, typename ArrayT>
ArrayT adopt_output(OutputBuf<Element> storage,
                    std::initializer_list<std::size_t> shape) {
    Element* const pointer = storage.get();
    auto owner = ldpc::runtime::transfer_output_ownership(storage, [](Element* data) {
        return nanobind::capsule(data, [](void* adopted) noexcept {
            ldpc::runtime::OutputAllocator::release_bytes(adopted);
        });
    });
    return ArrayT(pointer, shape, owner);
}

// Metadata is a snapshot, so copy it into the same single allocation used by
// native-written outputs. No separate heap vector object is needed. Empty
// arrays still have the non-null capsule payload provided by alloc_output.
template <typename Element, typename ArrayT, typename Values>
ArrayT copy_output(const Values& values) {
    const std::size_t count = values.size();
    auto storage = alloc_output<Element>(count);
    std::copy(values.begin(), values.end(), storage.get());
    return adopt_output<Element, ArrayT>(std::move(storage), {count});
}

}  // namespace ldpc_py
#endif  // LDPC_PYTHON_ARRAY_OUTPUT_HPP
