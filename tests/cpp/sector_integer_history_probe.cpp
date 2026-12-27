// The integer history of a sector visit against the float replay of sector_trace.hpp, on a small model with 64 random
// shots. --arm names the paths' formats and exchanges; --corrupt-shadow is the negative control.
#include "sector_trace.hpp"

#include <iostream>
#include <random>

namespace {
using namespace ldpc;

struct Fixture {
    SectorModelInput input;
    std::vector<std::vector<std::uint8_t>> shots;
};

Fixture fixture() {
    Fixture out;
    auto& in = out.input;
    in.detector_count = 16;
    in.observable_count = 1;
    in.parent_det_ptr = in.parent_obs_ptr = {0};
    for (int r = 0; r < in.detector_count; ++r) in.detector_sector.push_back(static_cast<std::uint8_t>(r & 1));
    std::mt19937_64 random(93200000);
    for (int j = 0; j < 60; ++j) {
        for (int s = 0; s < 2; ++s) {
            const int a = static_cast<int>(random() % 8), b = static_cast<int>(random() % 8);
            in.parent_det_ind.push_back(2 * a + s);
            if (a != b) in.parent_det_ind.push_back(2 * b + s);
        }
        in.parent_det_ptr.push_back(static_cast<int>(in.parent_det_ind.size()));
        const auto first = in.parent_det_ind.begin() + in.parent_det_ptr[in.parent_det_ptr.size() - 2];
        if (std::find(first, in.parent_det_ind.end(), 0) != in.parent_det_ind.end()) in.parent_obs_ind.push_back(0);
        in.parent_obs_ptr.push_back(static_cast<int>(in.parent_obs_ind.size()));
        in.probabilities.push_back(0.01 + 0.001 * (j % 11));
    }
    for (int i = 0; i < 64; ++i) {
        std::vector<std::uint8_t> row(16);
        for (int j = 0; j < 60; ++j) if (random() % 20 == 0)
            for (int k = in.parent_det_ptr[static_cast<std::size_t>(j)]; k < in.parent_det_ptr[static_cast<std::size_t>(j + 1)]; ++k)
                row[static_cast<std::size_t>(in.parent_det_ind[static_cast<std::size_t>(k)])] ^= 1;
        out.shots.push_back(std::move(row));
    }
    return out;
}

SectorOptions<float> options(const std::string& arm) {
    SectorOptions<float> out;
    out.paths = 8;
    out.layered = true;
    out.min_sum_normalization = 0.875f;
    out.iterations_per_pass = {1, 2, 4};
    out.proof = SectorProof::LogicalSector;
    out.stop_at_first_valid = true;
    out.stop_at_first_valid_path = false;
    out.llr_history = arm == "b8f" ? LlrHistoryMode::Final : LlrHistoryMode::RoundMinimum;
    out.message_precision = arm == "m8" ? SerialEnsembleMessagePrecision::Float
        : arm == "b16h" || arm == "b16h_mr" || arm == "b16h_mr_res" ? SerialEnsembleMessagePrecision::Int16
        : SerialEnsembleMessagePrecision::Int8;
    // b8h_mr / b16h_mr: soft paths on the min-sum interface beside hard ones on their own exact marginal;
    // b16h_mr_res also restores each installed prior's quantisation residual into the repairs.
    if (arm == "b8h_mr" || arm == "b16h_mr" || arm == "b16h_mr_res") out.interface_rule = SectorInterfaceRule::MinSum;
    out.repair_prior_residual = arm == "b16h_mr_res";
    for (int p = 0; p < 8; ++p) {
        out.path_exchanges.push_back({p % 2 ? SectorPriorPolicy::HardReweight : SectorPriorPolicy::Feedback,
                                      p % 2 ? SectorInterfaceRule::Exact : out.interface_rule, true, 0.75});
        if (arm == "b8h_f12") out.path_message_frac_bits.push_back(p % 2 ? 2 : 1);
        if (arm == "b8h_s8h32" || arm == "b8h_s32h8") {
            const bool integer = (p % 2 == 0) == (arm == "b8h_s8h32");
            out.path_message_precisions.push_back(integer ? SerialEnsembleMessagePrecision::Int8
                                                         : SerialEnsembleMessagePrecision::Float);
            out.path_message_frac_bits.push_back(integer ? 1 : 0);
        }
    }
    return out;
}
} // namespace

int main(int argc, char** argv) try {
    std::string arm = "b8h";
    bool corrupt = false;
    for (int i = 1; i < argc; ++i) {
        const std::string word = argv[i];
        if (word == "--corrupt-shadow") corrupt = true;
        else if (word == "--arm" && i + 1 < argc) arm = argv[++i];
        else throw std::runtime_error("unknown or incomplete argument: " + word);
    }
    if (arm != "m8" && arm != "b16h" && arm != "b8h" && arm != "b8f" && arm != "b8h_f12" && arm != "b8h_mr" &&
        arm != "b16h_mr" && arm != "b16h_mr_res" &&
        arm != "b8h_s8h32" && arm != "b8h_s32h8") throw std::runtime_error("unknown arm");
    const auto data = fixture();
    auto model = std::make_shared<const SectorModel>(data.input);
    SectorDecoder<float> baseline(model, options(arm)), shadow(model, options(arm));
    std::size_t outputs = 0;
    auto& state = sector_trace::state;
    for (std::size_t i = 0; i < data.shots.size(); ++i) {
        const auto& shot = data.shots[i];
        state.enabled = false;
        const auto expected = baseline.decode_logical(detail::SyndromeView(shot.data(), shot.size()), 1);
        const auto expected_result = baseline.last_result();
        const auto solves_before = state.solves, auxiliary_before = state.auxiliary_solves, visits_before = state.visits;
        state.begin(i, corrupt);
        const auto actual = shadow.decode_logical(detail::SyndromeView(shot.data(), shot.size()), 1);
        const auto result = shadow.last_result();
        if (state.solves - solves_before != shadow.counters().sector_repairs ||
            state.auxiliary_solves - auxiliary_before != shadow.counters().auxiliary_repairs ||
            state.visits - visits_before != shadow.counters().local_visits)
            state.fail("trace/native work coverage", -1);
        if (actual != expected || result.path != expected_result.path || result.cycle != expected_result.cycle ||
            result.route != expected_result.route || result.valid != expected_result.valid || result.cost != expected_result.cost)
            state.fail("output or selected candidate", -1);
        ++outputs;
    }
    if (outputs == 0 || state.visits == 0 ||
        (options(arm).llr_history == LlrHistoryMode::RoundMinimum && state.history_checks == 0))
        throw std::runtime_error("vacuous probe");
    std::cout << "sector integer history probe: PASS {\"shots\":" << outputs << ",\"visits\":" << state.visits
              << ",\"iterations\":" << state.iterations << ",\"history_values\":" << state.history_checks
              << ",\"repair_values\":" << state.repair_checks << ",\"solves\":" << state.solves
              << ",\"auxiliary_solves\":" << state.auxiliary_solves << ",\"first_stage_solves\":" << state.first_stage_solves
              << ",\"output_differences\":0,\"history_differences\":0}\n";
    return 0;
} catch (const std::exception& error) {
    // An uncaught fault would abort, which ctest counts as red whatever the program printed.
    std::cout << "sector integer history probe: FAIL: " << error.what() << '\n';
    return 1;
}
