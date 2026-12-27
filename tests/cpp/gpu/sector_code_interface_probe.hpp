// Native int8 and int16 interface snapshots from production trajectory entries. The fixture
// changes only the visit prefix, the final iteration budget and, on request, the
// evidence route; the independent CPU recurrence owns expectations. Keep this
// seam out of the Python surface.
#pragma once
#include "ldpc/decoders/sector/gpu/sector_decoder.hpp"

namespace ldpc::gpu {
template <typename Real> struct SectorCodeSnapshot {
    int visit{};
    bool installed{};
    std::vector<std::int16_t> posterior;  // the store's codes, widened
    std::vector<Real> publication;
};
// `integer_evidence = false` runs the owner's ordered physical evidence fold (its large-degree route).
template <typename Real>
std::vector<SectorCodeSnapshot<Real>> sector_code_interface_snapshots(
    std::shared_ptr<const SectorModel>, const SectorOptions<Real>&,
    const std::vector<std::uint8_t>&, bool integer_evidence = true);
extern template std::vector<SectorCodeSnapshot<float>> sector_code_interface_snapshots(
    std::shared_ptr<const SectorModel>, const SectorOptions<float>&, const std::vector<std::uint8_t>&, bool);
} // namespace ldpc::gpu
