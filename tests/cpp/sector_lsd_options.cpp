// Construction-time sector LSD controls: admission and the typed LSD option defaults.
#include "support/check.hpp"

#include "ldpc/decoders/sector/shared/sector_options.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using namespace ldpc;

using ldpc_test::require;

namespace {
int accepted = 0, refused = 0;

template <class F>
void refusal(F&& call, const char* expected) {
    try { call(); }
    catch (const std::runtime_error& e) {
        if (std::string(e.what()) != expected)
            throw std::runtime_error(std::string("unexpected validation error or precedence: expected '") +
                                     expected + "', got '" + e.what() + "'");
        ++refused;
        return;
    }
    throw std::runtime_error("invalid options were accepted");
}

template <class T>
void accept(const SectorOptions<T>& options) {
    validate_sector_options(options);
    ++accepted;
}

template <class T>
void check() {
    SectorOptions<T> defaults;
    accept(defaults);
    const auto& initial = defaults.lsd;
    require(initial.bits_per_step == 1 &&
            initial.candidate_tie_shift == 0 && initial.lsd_order == 0 && initial.lsd_refine == 0 &&
            initial.small_cluster_enum_max_bits == 0 && initial.repair_pool_budget_bytes == 0,
            "the sector LSD options changed an LSD default");

    for (int stage = 0; stage < 3; ++stage) {
        auto o = defaults;
        o.repair = stage == 0 ? SectorRepair::SectorLsd
            : stage == 1 ? SectorRepair::None : SectorRepair::SectorOsd;
        o.fallback = stage == 0 ? SectorFallback::None : SectorFallback::FullLsd;
        o.lsd.bits_per_step = 5;
        for (int shift : {std::numeric_limits<int>::min(), -7, 0, 9}) {
            o.lsd.candidate_tie_shift = shift;
            accept(o);
        }
    }
    auto paths = defaults;
    paths.paths = 2;
    paths.path_visit_options = {{3, 5, 0}, {4, 6, 1}};
    paths.path_min_sum_normalizations = {T(0.5), T(0.75)};
    paths.path_message_precisions = {SerialEnsembleMessagePrecision::Float, SerialEnsembleMessagePrecision::Int8};
    paths.path_message_frac_bits = {0, 2};
    paths.lsd.bits_per_step = 2;
    paths.lsd.candidate_tie_shift = -7;
    accept(paths); // Recursive visit validation must retain the LSD stage.

    const char* inert = "sector: LSD options (bits_per_step, candidate_tie_shift, refinement) "
                        "require repair='lsd' or the full_lsd fallback";
    for (auto repair : {SectorRepair::None, SectorRepair::SectorOsd})
        for (auto fallback : {SectorFallback::None, SectorFallback::FullOsd}) {
            auto o = defaults;
            o.repair = repair;
            o.fallback = fallback;
            accept(o);
            for (int field = 0; field < 3; ++field) {
                auto changed = o;
                if (field == 0) changed.lsd.bits_per_step = 2;
                if (field == 1) changed.lsd.candidate_tie_shift = -1;
                if (field == 2) changed.lsd.lsd_refine = 8;
                refusal([&] { validate_sector_options(changed); }, inert);
            }
        }
    for (int bits : {0, -1}) {
        auto o = defaults;
        o.lsd.bits_per_step = bits;
        refusal([&] { validate_sector_options(o); }, "LsdDecoder bits_per_step must be at least 1");
    }
    auto o = defaults;
    o.passes = 1;
    o.lsd.bits_per_step = 0;
    refusal([&] { validate_sector_options(o); }, "sector: passes must be >= 2");
    o.passes = 3;
    o.force_lane_width = 3;
    // Typed solver validation precedes lane-width validation.
    refusal([&] { validate_sector_options(o); }, "LsdDecoder bits_per_step must be at least 1");
    o.lsd.bits_per_step = 1;
    refusal([&] { validate_sector_options(o); }, "sector: force_lane_width must be 0, 1, 4, 8 or 16");

    LsdOptions<T> invalid;
    invalid.bits_per_step = 0;
    invalid.lsd_order = 1;
    invalid.small_cluster_enum_max_bits = 31;
    refusal([&] { validate_lsd_options(invalid); }, "LsdDecoder bits_per_step must be at least 1");
    invalid.bits_per_step = 1;
    refusal([&] { validate_lsd_options(invalid); }, "LsdDecoder only supports lsd_order = 0");
    invalid.lsd_order = 0;
    refusal([&] { validate_lsd_options(invalid); }, "LsdDecoder small_cluster_enum_max_bits must be in [0, 30]");

    // The refinement's bound is the owner's: 1024 by default (LsdDecoder's public constructor), the
    // CPU sector-passing decoder's 4096 for the sector options its own solvers are built from.
    LsdOptions<T> wide;
    wide.lsd_refine = 2048;
    refusal([&] { validate_lsd_options(wide); }, "LsdDecoder refinement must be in [0, 1024]");
    validate_lsd_options(wide, kSectorLsdRefineMax);
    auto sector_wide = defaults;
    sector_wide.lsd.lsd_refine = 4096;
    accept(sector_wide);
    sector_wide.lsd.lsd_refine = 4097;
    refusal([&] { validate_sector_options(sector_wide); }, "LsdDecoder refinement must be in [0, 4096]");
}
} // namespace

int main() {
    check<float>();
    check<double>();
    std::cout << "sector LSD options: " << accepted << " acceptances, " << refused
              << " exact refusals; f32/f64 defaults preserved, signed shifts accepted\n";
    return 0;
}
