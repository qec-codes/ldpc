// osd_options.hpp
//
// The options of OSD-0 and of its refinement (osd_refine).
//
// The struct keeps 16 bytes: osd_refine fills the padding after osd_order.
// SectorOptions and the CUDA decoders embed it, so its size and offsets must
// stay as the asserts below state. Put an option that does not fit outside the
// struct, and check every new one in validate_osd_options.

#ifndef LDPC_DECODERS_OSD_OSD_OPTIONS_HPP
#define LDPC_DECODERS_OSD_OSD_OPTIONS_HPP

#include <cstddef>
#include "../../core/error.hpp"

namespace ldpc {

// Set fields by name; positional initialisation is not part of this struct's
// contract: osd_refine sits between osd_order and repair_pool_budget_bytes, so
// a positional {order, budget} sets osd_refine.
template <typename T>
struct OsdOptions {
    // Only order 0 is supported; the constructor rejects every other value.
    int osd_order = 0;
    // The refinement after OSD-0: the nullspace witnesses it collects. 0 (the
    // default) is OSD-0 alone, bit-identical, with no refinement state
    // allocated. A positive count W runs the greedy local descent
    // on every solve whose OSD-0 correction satisfies
    // its syndrome: the elimination closes up to W free columns past the fast
    // exit, each closed column and its back-substituted pivot bits is a
    // witness, and witnesses are toggled while each lowers the correction's
    // prior weight. The correction still satisfies the syndrome, never weighs
    // more than OSD-0's, and is OSD-0's bytes when nothing moves. The prior
    // weights come from the owner. Values outside [0, 1024] are rejected.
    int osd_refine = 0;
    // Retained-memory budget, in bytes, for this
    // decoder's additional solver clone pool. Spelled and
    // behaving exactly as `LsdOptions`' field of the same
    // name: zero takes the scaled default described at
    // `runtime::resolved_expensive_worker_pool_budget`, a non-zero
    // value is used as given, and the owner publishes a reason
    // when the budget prices fewer clones than the call asked
    // for. The output does not depend on the number of clones.
    std::size_t repair_pool_budget_bytes = 0;
};

template <typename T>
void validate_osd_options(const OsdOptions<T>& options) {
    if (options.osd_order != 0)
        LDPC_THROW("OsdDecoder only supports osd_order = 0");
    if (options.osd_refine < 0 || options.osd_refine > 1024)
        LDPC_THROW("OsdDecoder refinement must be in [0, 1024]");
}

// The layout every embedding struct and CUDA by-value parameter relies on
// (64-bit size_t): 16 bytes, osd_refine in osd_order's padding.
static_assert(sizeof(std::size_t) != 8 ||
                  (sizeof(OsdOptions<float>) == 16 && sizeof(OsdOptions<double>) == 16 &&
                   offsetof(OsdOptions<float>, osd_refine) == 4 &&
                   offsetof(OsdOptions<float>, repair_pool_budget_bytes) == 8 &&
                   offsetof(OsdOptions<double>, repair_pool_budget_bytes) == 8),
              "OsdOptions keeps 16 bytes with repair_pool_budget_bytes at offset 8");

}  // namespace ldpc

#endif  // LDPC_DECODERS_OSD_OSD_OPTIONS_HPP
