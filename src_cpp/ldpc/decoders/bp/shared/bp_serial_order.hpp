// bp_serial_order.hpp
//
// Builds and checks the visiting orders of the serial BP schedules, for CPU and CUDA construction alike. Add a new way
// of choosing an order here, so that both backends accept and refuse the same orders.

#ifndef LDPC_DECODERS_BP_SHARED_BP_SERIAL_ORDER_HPP
#define LDPC_DECODERS_BP_SHARED_BP_SERIAL_ORDER_HPP
#include <cstdint>
#include <string>
#include <vector>

#include "../../../core/error.hpp"
namespace ldpc::bp {
inline void validate_serial_order(const std::vector<int>& order, int n, const char* name) {
    if (static_cast<int>(order.size()) != n) {
        LDPC_THROW(std::string(name) + " size does not match the matrix dimension");
    }
    std::vector<uint8_t> seen(static_cast<size_t>(n), 0U);
    for (const int v : order) {
        if (v < 0 || v >= n) {
            LDPC_THROW(std::string(name) + " contains an out-of-range index");
        }
        if (seen[static_cast<size_t>(v)]) {
            LDPC_THROW(std::string(name) + " contains a duplicate index");
        }
        seen[static_cast<size_t>(v)] = 1U;
    }
}

inline void build_serial_order(std::vector<int>& order_out, const std::vector<int>* supplied, int n,
                               const char* name) {
    if (supplied) {
        validate_serial_order(*supplied, n, name);
        order_out = *supplied;
        return;
    }
    order_out.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        order_out[static_cast<size_t>(i)] = i;
    }
}
}  // namespace ldpc::bp

#endif  // LDPC_DECODERS_BP_SHARED_BP_SERIAL_ORDER_HPP
