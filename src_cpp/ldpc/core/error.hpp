// error.hpp
//
// The two ways the library refuses its input, for checks made before a decode
// loop starts. Device code cannot throw, so a CUDA owner checks on the host.
//
// - LDPC_THROW raises std::runtime_error, which Python sees as RuntimeError.
// - LDPC_REFUSE_SYNDROME raises std::invalid_argument, which Python sees as
//   ValueError. Use it for a syndrome of the caller's with an entry other than
//   0 or 1, or a width other than check_count. The CUDA decoders and the
//   bindings raise the same type.

#ifndef LDPC_CORE_ERROR_HPP
#define LDPC_CORE_ERROR_HPP

#include <stdexcept>

#define LDPC_THROW(msg) throw std::runtime_error(msg)
#define LDPC_REFUSE_SYNDROME(msg) throw std::invalid_argument(msg)

#endif  // LDPC_CORE_ERROR_HPP
