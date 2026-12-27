// Independent one-path multipass recurrence for the native CPU/CUDA gates.
// Schedule generations, exclude-self messages and posterior installation are
// evaluated directly, without SectorPassPlan, sector kernels or visit helpers.
// Prepared graph/target geometry, quantisation and the separately checked lift
// and LSD/OSD solvers are reused: their algorithms are not under test here.
//
// Interface rules. MinSum is evaluated in the storage type and is compared
// byte for byte. Exact is the double-precision projection factor: its
// aggregate and every exclude-self extrinsic are folds of the
// enumeration-checked sector_detail::soft_xor (the probe's test_boxplus),
// with no phi tables, prefix/suffix caches or zero bookkeeping; a marginal
// visit reads the unrounded channel LLRs, a consuming visit the stored cavity.
// Values are rounded to the storage type where the decoder stores them (prior, cavity,
// publication), so only the evaluation order of the transcendental arithmetic
// differs from the double route and the lane route. Result::margin is the
// smallest nonzero magnitude any consumed hard decision was taken on and
// Result::zero_decisions counts decisions taken on an exact zero; a caller
// holds trajectories whose margin exceeds its rounding bound to exact
// agreement.
// Exact takes floating message storage, or integer codes: an Int8 path, and
// an Int16 path under sector_int16_codes, runs its interface on codes of its
// local format (cavity, aggregate, saturated evidence, publication and
// belief), each factor evaluated from the Phi table
// and the Inv definition (sector_phi_table.hpp) over the members it names.
// `cuda_rule` rounds each floating Exact sum/publication in the CUDA
// backend's specified type; an integer path runs on codes as on the CPU. Its factor walks remain
// independent of the device kernels; the float Phi polynomial is a shared
// numeric primitive. Optional records expose completed iterations and checkpoint
// hard/proof/reliability state without changing the recurrence.
// An intervisit solve replaces the visited sector's hard decisions until its
// next visit. They reach only the checkpoint lift, which alone is relabelled
// while a sector holds a solver output.
// The row repair (first-valid selection over several paths, or the complete-
// round limit) is folded here from each path's published terminal local
// posteriors and thresholds: the rows' sums, norms and SECS terms in path order,
// the public solvers, and the shared lift.
#ifndef LDPC_TESTS_SECTOR_MULTIPASS_REFERENCE_HPP
#define LDPC_TESTS_SECTOR_MULTIPASS_REFERENCE_HPP

#include "ldpc/decoders/sector/sector_decoder.hpp"
#include "ldpc/decoders/sector/shared/sector_quantization_report.hpp"
#include "ldpc/decoders/sector/shared/sector_phi.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace sector_multipass_reference {

// SectorModel::canonical_lift between rows of bytes.
inline std::vector<std::uint8_t> canonical_lift(const ldpc::SectorModel& model, int sector, const std::vector<std::uint8_t>& u) {
    std::vector<int> groups;
    for (int a = 0; a < model.sector(sector).columns; ++a)
        if (u[static_cast<std::size_t>(a)]) groups.push_back(a);
    std::vector<std::uint8_t> bits(static_cast<std::size_t>(model.parent_count()));
    model.canonical_lift(sector, groups, [&](int j) { bits[static_cast<std::size_t>(j)] ^= 1U; });
    return bits;
}

template <typename T> LDPC_HOST_DEVICE T rounded_add(T a, T b) { volatile T value = a + b; return value; }
template <typename T> LDPC_HOST_DEVICE T rounded_sub(T a, T b) { volatile T value = a - b; return value; }
template <typename T> LDPC_HOST_DEVICE T rounded_mul(T a, T b) { volatile T value = a * b; return value; }

// Scalar IEEE operations for the specified float Phi primitive. The
// reference evaluates factors by direct member walks, without device tables
// or production prefix/publication helpers.
struct ReferenceFloatOps {
    using v = float;
    using mask = bool;
    LDPC_HOST_DEVICE static v set(v x) { return x; }
    LDPC_HOST_DEVICE static v add(v a, v b) { return rounded_add(a, b); }
    LDPC_HOST_DEVICE static v sub(v a, v b) { return rounded_sub(a, b); }
    LDPC_HOST_DEVICE static v mul(v a, v b) { return rounded_mul(a, b); }
    LDPC_HOST_DEVICE static v div(v a, v b) { volatile v value = a / b; return value; }
    LDPC_HOST_DEVICE static v fma(v a, v b, v c) { return std::fma(a, b, c); }
    LDPC_HOST_DEVICE static v vmin(v a, v b) { return std::min(a, b); }
    LDPC_HOST_DEVICE static v vmax(v a, v b) { return std::max(a, b); }
    LDPC_HOST_DEVICE static v nearest(v x) { return std::nearbyint(x); }
    LDPC_HOST_DEVICE static v pow2(v x) { return std::ldexp(1.0f, static_cast<int>(x)); }
    LDPC_HOST_DEVICE static v exponent(v x) { return float(int((std::bit_cast<std::uint32_t>(x) >> 23) & 255U) - 126); }
    LDPC_HOST_DEVICE static v mantissa(v x) { return std::bit_cast<float>((std::bit_cast<std::uint32_t>(x) & 0x807fffffU) | 0x3f000000U); }
    LDPC_HOST_DEVICE static mask lt(v a, v b) { return a < b; }
    LDPC_HOST_DEVICE static v blend(mask m, v a, v b) { return m ? b : a; }
};
template <typename T> T cuda_phi(T x) {
    if constexpr (std::is_same_v<T, float>) return ldpc::sector_detail::Phi<ReferenceFloatOps>::phi(x);
    else return ldpc::sector_detail::phi_of(x);
}

struct LocalSnapshot {
    std::vector<double> posterior, reliability;
    std::vector<std::uint8_t> hard, target;
    int completed = 0;
    bool satisfied = false, history_satisfied = false;
};
struct CheckpointTrace {
    int checkpoint = -1;
    std::array<LocalSnapshot, 2> local;
    bool proved = false;
};
struct HistoryTrace {
    std::vector<std::vector<LocalSnapshot>> iterations;
    std::vector<CheckpointTrace> checkpoints;
    std::array<LocalSnapshot, 2> terminal;
    bool proved = false;
};

// Equal detector supports define the projection groups. An observable
// factors through a sector when its coefficient is constant on each support
// class and is zero on parents without a support in that sector.
inline int logical_proof_sector(const ldpc::SectorModel& model) {
    if (model.logical_sector() != -1) return model.logical_sector();
    std::array<bool, 2> supported{true, true};
    bool nonempty = false;
    for (int s = 0; s < 2; ++s) {
        std::vector<std::vector<int>> support(static_cast<std::size_t>(model.parent_count()));
        for (int parent = 0; parent < model.parent_count(); ++parent)
            for (int e = model.parent_det_ptr()[static_cast<std::size_t>(parent)];
                 e < model.parent_det_ptr()[static_cast<std::size_t>(parent + 1)]; ++e) {
                const int detector = model.parent_det_ind()[static_cast<std::size_t>(e)];
                if (model.detector_sector()[static_cast<std::size_t>(detector)] == s)
                    support[static_cast<std::size_t>(parent)].push_back(detector);
            }
        for (int observable = 0; observable < model.observable_count(); ++observable) {
            std::vector<std::uint8_t> coefficient(support.size());
            for (int e = model.obs_parent_ptr()[static_cast<std::size_t>(observable)];
                 e < model.obs_parent_ptr()[static_cast<std::size_t>(observable + 1)]; ++e)
                coefficient[static_cast<std::size_t>(model.obs_parent_ind()[static_cast<std::size_t>(e)])] = 1;
            for (std::size_t parent = 0; parent < support.size(); ++parent) {
                nonempty |= coefficient[parent] != 0;
                if (support[parent].empty() && coefficient[parent]) supported[static_cast<std::size_t>(s)] = false;
                for (std::size_t other = 0; other < parent; ++other)
                    if (support[parent] == support[other] && coefficient[parent] != coefficient[other])
                        supported[static_cast<std::size_t>(s)] = false;
            }
        }
    }
    return nonempty && supported[0] != supported[1] ? (supported[1] ? 1 : 0) : -1;
}

struct VisitTrace {
    int sector;
    std::vector<double> cavity, publication, posterior;
    std::vector<std::uint8_t> hard;
    bool repaired;
    // The factor sign at a zero-valued physical publication boundary.
    std::vector<std::uint8_t> publication_negative_zero;
};

struct Result {
    std::vector<std::uint8_t> bits, logical, parents;
    ldpc::SectorRoute route = ldpc::SectorRoute::Unresolved;
    bool valid = false, sector_only = false, proved = false;
    double cost = 0;
    int path = -1, checkpoint = -1, repairs = 0;
    // The path's last checkpoint and its terminal local posteriors (physical), for the row repair.
    int last_checkpoint = -1;
    std::array<std::vector<double>, 2> posterior, reliability;
    int intervisit_repairs = 0, intervisit_successes = 0;
    int fixed_marginal_warm_message_advances = 0;
    // Smallest nonzero |value| of a consumed decision: local proofs and the
    // parent threshold, plus any
    // nonzero double that rounds to a stored zero. Decisions on an exact zero
    // (a zero member or an exact cancellation) are counted instead: a route
    // storing the same rounded values reproduces them, one whose stored values
    // differ by rounding may not.
    double margin = std::numeric_limits<double>::infinity();
    int zero_decisions = 0;
};


// `first_stage`: stop after checkpoint 0 (visits 0 and 1) and repair there, as the first-stage repair does.
template <typename Code, typename Real = float>
Result run(const ldpc::SectorModel& model, const ldpc::SectorOptions<Real>& options,
           std::span<const std::uint8_t> syndrome, std::vector<VisitTrace>* trace = nullptr,
           bool cuda_rule = false, bool first_stage = false,
           HistoryTrace* history_trace = nullptr) {
    using namespace ldpc;
    const bool min_sum_interface = options.interface_rule == SectorInterfaceRule::MinSum;
    assert(options.paths == 1 && !options.layered);
    // An Int8 path, and an Int16 path under sector_int16_codes, run the interface on codes.
    const bool coded = std::is_same_v<Code, std::int8_t> ||
                       (std::is_same_v<Code, std::int16_t> && sector_int16_codes(options));
    assert(min_sum_interface || (options.interface_rule == SectorInterfaceRule::Exact &&
                                 (std::is_floating_point_v<Code> || coded)));
    assert(options.direction == SectorDirection::XFirst || options.direction == SectorDirection::ZFirst);
    assert(options.fallback == SectorFallback::None);
    struct Local {
        std::vector<Code> posterior, messages, history;
        int completed = 0;
        std::vector<std::uint8_t> target, hard;
        bool repair_attempted = false, repaired = false;
    };
    std::array<Local, 2> local;
    std::array<std::vector<Real>, 2> publication;
    std::array<std::vector<Real>, 2> marginal_priors;
    const int proof_sector = options.proof == SectorProof::LogicalSector ? logical_proof_sector(model) : -1;
    if (history_trace) {
        *history_trace = {};
        history_trace->iterations.resize(static_cast<std::size_t>(options.passes));
    }
    std::vector<Real> cavity(static_cast<std::size_t>(model.parent_count()));
    using Integer = std::conditional_t<std::is_integral_v<Code>, Code, std::int16_t>;
    const auto quantizer = [&] {
        if constexpr (std::is_integral_v<Code>)
            return sector_detail::make_quantization<Integer>(
                options.message_frac_bits, options.llr_cap, options.min_sum_offset,
                options.min_sum_normalization, options.min_sum_clamp);
        else return sector_detail::Quantization<Integer>{};
    }();
    const auto store = [&](Real value) -> Code {
        if constexpr (std::is_integral_v<Code>) return quantizer.quantize(static_cast<double>(value));
        else return value;
    };
    const auto physical = [&](Code value) -> Real {
        if constexpr (std::is_integral_v<Code>) return quantizer.template dequantize<Real>(value);
        else return value;
    };
    const auto add = [&](Code value, Code message) -> Code {
        if constexpr (std::is_integral_v<Code>) return quantizer.add_message(value, message);
        else return value + message;
    };
    const auto incoming = [&](Code value, Code message) -> Code {
        if constexpr (std::is_integral_v<Code>) return quantizer.incoming(value, message);
        else return value - message;
    };
    const auto replace = [&](Code value, Code message, Code previous) -> Code {
        if constexpr (std::is_integral_v<Code>) return quantizer.update_posterior(value, message, previous);
        else return value + (message - previous);
    };
    // The code interface: lambda_q, the cavity and both publications as codes.
    const int C = quantizer.cap;
    const auto table = [&] {
        if constexpr (std::is_same_v<Code, std::int16_t>)
            return coded ? sector_detail::make_code_table(quantizer, model.census().max_group_size)
                         : sector_detail::SectorPhiTable16{};
        else if constexpr (std::is_same_v<Code, std::int8_t>)
            return coded ? sector_detail::make_code_table(quantizer, model.census().max_group_size)
                         : sector_detail::SectorPhiTable{};
        else return sector_detail::SectorPhiTable{};
    }();
    std::vector<int> lambda_q, cavity_q(static_cast<std::size_t>(model.parent_count()));
    std::array<std::vector<int>, 2> publication_q;
    std::array<std::vector<std::uint8_t>, 2> publication_negative_zero;
    for (const double value : model.llr()) lambda_q.push_back(std::clamp<int>(quantizer.quantize(value), -C, C));
    // The code factor of `group` over every member but `skip`, and `extra` (the evidence) when `with_extra`.
    const auto code_factor = [&](const auto& original, int group, int skip, int extra, bool with_extra, bool* output_negative = nullptr) {
        int sum = with_extra ? static_cast<int>(table.phi[static_cast<std::size_t>(std::abs(extra))]) : 0;
        int low = with_extra ? std::abs(extra) : C;
        bool zero = with_extra && extra == 0, strict = with_extra && extra < 0, nonpos = with_extra && extra <= 0;
        for (int e = original.group_parent_ptr[static_cast<std::size_t>(group)];
             e < original.group_parent_ptr[static_cast<std::size_t>(group + 1)]; ++e) if (e != skip) {
            const int m = cavity_q[static_cast<std::size_t>(original.group_parent_ind[static_cast<std::size_t>(e)])];
            sum += static_cast<int>(table.phi[static_cast<std::size_t>(std::abs(m))]); low = std::min(low, std::abs(m));
            zero |= m == 0; strict ^= m < 0; nonpos ^= m <= 0;
        }
        if (output_negative) *output_negative = min_sum_interface ? nonpos : !zero && strict;
        if (min_sum_interface) return nonpos ? -std::min(low, C) : std::min(low, C);
        return zero ? 0 : strict ? -table.inv_ref(sum) : table.inv_ref(sum);
    };
    Result result;
    const auto decide = [&](double value) {
        if (value != 0) result.margin = std::min(result.margin, std::fabs(value));
        else ++result.zero_decisions;
    };
    // The exact projection factor of `group` without member `skip` (-1 keeps
    // every member), folded from the +inf identity in double.
    const double identity = std::numeric_limits<double>::infinity();
    const auto factor = [&](const auto& original, int group, int skip, bool channel) {
        double value = identity;
        if (cuda_rule && channel && skip >= 0) {
            for (int e = original.group_parent_ptr[static_cast<std::size_t>(group)]; e < skip; ++e)
                value = sector_detail::soft_xor(value, model.llr()[static_cast<std::size_t>(original.group_parent_ind[static_cast<std::size_t>(e)])]);
            double suffix = identity;
            for (int e = original.group_parent_ptr[static_cast<std::size_t>(group + 1)]; --e > skip;)
                suffix = sector_detail::soft_xor(model.llr()[static_cast<std::size_t>(original.group_parent_ind[static_cast<std::size_t>(e)])], suffix);
            return sector_detail::soft_xor(value, suffix);
        }
        for (int e = original.group_parent_ptr[static_cast<std::size_t>(group)];
             e < original.group_parent_ptr[static_cast<std::size_t>(group + 1)]; ++e) {
            if (e == skip) continue;
            const auto parent = static_cast<std::size_t>(original.group_parent_ind[static_cast<std::size_t>(e)]);
            value = sector_detail::soft_xor(value, channel ? model.llr()[parent] : static_cast<double>(cavity[parent]));
        }
        return value;
    };
    const auto capped = [&](double value) -> Real {
        const auto stored = static_cast<Real>(std::clamp(value, -static_cast<double>(options.llr_cap), static_cast<double>(options.llr_cap)));
        if (stored == 0 && value != 0) decide(value);
        return stored;
    };
    // Re-evaluate each consuming factor directly. Prefix members are added
    // forward and suffix members backward after the evidence, each addition
    // rounded in the interface's sum type. No device-produced value is read.
    const auto cuda_factor = [&](const auto& original, int group, int skip, Real evidence) -> Real {
        const auto evaluate = [&]<typename Sum>() -> Real {
            const int begin = original.group_parent_ptr[static_cast<std::size_t>(group)];
            const int end = original.group_parent_ptr[static_cast<std::size_t>(group + 1)];
            if (end - begin == 1)
                return skip >= 0 ? evidence : cavity[static_cast<std::size_t>(original.group_parent_ind[static_cast<std::size_t>(begin)])];
            if (skip >= 0 && evidence == 0) return 0;
            Sum prefix = 0, suffix = skip >= 0 ? cuda_phi(Sum(std::fabs(evidence))) : Sum(0);
            bool negative = skip >= 0 && evidence < 0, zero = false;
            for (int e = begin; e < end; ++e) if (e != skip) {
                const Real value = cavity[static_cast<std::size_t>(original.group_parent_ind[static_cast<std::size_t>(e)])];
                zero |= value == 0; negative ^= value < 0;
                if (value != 0 && (skip < 0 || e < skip)) prefix = rounded_add(prefix, cuda_phi(Sum(std::fabs(value))));
            }
            if (skip >= 0) for (int e = end; --e > skip;) {
                const Real value = cavity[static_cast<std::size_t>(original.group_parent_ind[static_cast<std::size_t>(e)])];
                if (value != 0) suffix = rounded_add(suffix, cuda_phi(Sum(std::fabs(value))));
            }
            const Real magnitude = std::min(Real(cuda_phi(skip < 0 ? prefix : rounded_add(prefix, suffix))), options.llr_cap);
            return zero ? Real(0) : negative ? -magnitude : magnitude;
        };
        return sector_exact_lane(options) ? evaluate.template operator()<float>() : evaluate.template operator()<double>();
    };
    std::vector<std::uint8_t> shifted(syndrome.size());
    bool zero = true;
    for (std::size_t r = 0; r < shifted.size(); ++r) {
        shifted[r] = syndrome[r] ^ model.syndrome_shift()[r];
        zero &= shifted[r] == 0;
    }
    for (int s = 0; s < 2; ++s) {
        const auto& graph = model.local_graph(s);
        auto& state = local[static_cast<std::size_t>(s)];
        state.posterior.resize(static_cast<std::size_t>(graph.columns));
        marginal_priors[static_cast<std::size_t>(s)].resize(static_cast<std::size_t>(graph.columns));
        state.messages.resize(static_cast<std::size_t>(graph.edge_count));
        state.target.resize(static_cast<std::size_t>(graph.rows));
        state.hard.resize(static_cast<std::size_t>(graph.columns));
        model.initialise_local_syndrome(s, shifted.data(), state.target.data());
        publication[static_cast<std::size_t>(s)].resize(cavity.size());
        publication_q[static_cast<std::size_t>(s)].resize(cavity.size());
        publication_negative_zero[static_cast<std::size_t>(s)].resize(cavity.size());
    }
    result.parents.resize(cavity.size());
    const auto consider = [&](const std::vector<std::uint8_t>& bits, SectorRoute route, int checkpoint) {
        if (!model.verify_syndrome(bits.data(), syndrome.data())) return false;
        const bool repaired = route == SectorRoute::Lift && (local[0].repaired || local[1].repaired);
        if (repaired && route != SectorRoute::ZeroSyndrome)
            route = SectorRoute::SectorRepair;
        double cost = 0;
        for (std::size_t p = 0; p < bits.size(); ++p) if (bits[p]) cost += model.llr()[p];
        if (!result.valid || result.sector_only || cost < result.cost || (cost == result.cost && bits < result.parents)) {
            result.parents = bits; result.cost = cost; result.route = route;
            result.checkpoint = checkpoint; result.path = route == SectorRoute::ZeroSyndrome ? -1 : 0;
            result.valid = true; result.sector_only = false;
        }
        return true;
    };
    if (zero) consider(result.parents, SectorRoute::ZeroSyndrome, -1);
    const auto local_proof = [&](int s) {
        auto& state = local[static_cast<std::size_t>(s)];
        if (state.repaired) return true;
        const auto& graph = model.local_graph(s);
        for (int c = 0; c < graph.columns; ++c) {
            state.hard[static_cast<std::size_t>(c)] = state.posterior[static_cast<std::size_t>(c)] <= 0;
            decide(static_cast<double>(physical(state.posterior[static_cast<std::size_t>(c)])));
        }
        bool valid = true;
        for (int r = 0; r < graph.rows; ++r) {
            auto parity = state.target[static_cast<std::size_t>(r)];
            for (int e = graph.csr_ptr[static_cast<std::size_t>(r)]; e < graph.csr_ptr[static_cast<std::size_t>(r + 1)]; ++e)
                parity ^= state.hard[static_cast<std::size_t>(graph.csr_ind[static_cast<std::size_t>(e)])];
            valid &= parity == 0;
        }
        return valid;
    };
    const auto snapshot = [&](int s) {
        LocalSnapshot row;
        const auto& state = local[static_cast<std::size_t>(s)];
        const auto& graph = model.local_graph(s);
        const auto& reliability = options.llr_history == LlrHistoryMode::RoundMinimum && state.completed
            ? state.history : state.posterior;
        row.target = state.target; row.completed = state.completed;
        for (Code value : state.posterior) { row.posterior.push_back(physical(value)); row.hard.push_back(value <= 0); }
        for (Code value : reliability) row.reliability.push_back(physical(value));
        row.satisfied = row.history_satisfied = true;
        for (int r = 0; r < graph.rows; ++r) {
            auto final = state.target[static_cast<std::size_t>(r)], minimum = final;
            for (int e = graph.csr_ptr[static_cast<std::size_t>(r)]; e < graph.csr_ptr[static_cast<std::size_t>(r + 1)]; ++e) {
                const auto c = static_cast<std::size_t>(graph.csr_ind[static_cast<std::size_t>(e)]);
                final ^= row.hard[c]; minimum ^= reliability[c] <= 0;
            }
            row.satisfied &= final == 0; row.history_satisfied &= minimum == 0;
        }
        return row;
    };
    const auto consider_sector = [&](const std::vector<std::uint8_t>& groups, SectorRoute route, int checkpoint) {
        std::vector<std::uint8_t> bits = canonical_lift(model, proof_sector, groups);
        double cost = 0;
        for (int c = 0; c < model.sector(proof_sector).columns; ++c)
            if (groups[static_cast<std::size_t>(c)]) cost += marginal_priors[static_cast<std::size_t>(proof_sector)][static_cast<std::size_t>(c)];
        if (!result.valid || (result.sector_only &&
            (cost < result.cost || (cost == result.cost && bits < result.parents)))) {
            result.parents = std::move(bits); result.cost = cost; result.route = route;
            result.checkpoint = checkpoint; result.path = 0; result.valid = result.sector_only = true;
        }
        return true;
    };
    const auto repair_local = [&](int s) {
        if (local_proof(s)) return true;
        auto& state = local[static_cast<std::size_t>(s)];
        if (state.repair_attempted) return false;
        const auto& graph = model.local_graph(s);
        if (!graph.rows || !graph.columns) return false;
        std::vector<Real> llrs;
        const auto& reliability = options.llr_history == LlrHistoryMode::RoundMinimum && state.completed
            ? state.history : state.posterior;
        for (Code value : reliability) llrs.push_back(physical(value));
        const PCM pcm(graph.rows, graph.columns, graph.csr_ptr, graph.csr_ind);
        ++result.repairs;
        state.repair_attempted = true;
        // Use public solvers directly, without the production sector adapter.
        std::vector<std::uint8_t> solution;
        if (options.repair == SectorRepair::SectorLsd) {
            LsdOptions<Real> lsd;
            lsd.bits_per_step = options.lsd.bits_per_step;
            lsd.candidate_tie_shift = options.lsd.candidate_tie_shift;
            LsdDecoder<Real> solver(pcm, lsd);
            solution = solver.solve(state.target, llrs);
            state.repaired = solver.last_satisfied();
        } else {
            assert(options.repair == SectorRepair::SectorOsd);
            OsdDecoder<Real> solver(pcm);
            solution = solver.solve(state.target, llrs);
            state.repaired = solver.last_satisfied();
        }
        if (state.repaired) state.hard = std::move(solution);
        return state.repaired;
    };
    std::vector<std::uint8_t> threshold(cavity.size()), groups(static_cast<std::size_t>(model.group_count()));
    std::vector<std::uint8_t> lifted(cavity.size()), residual(groups.size() + 1);
    const auto lift = [&](SectorRoute route, int checkpoint) {
        std::size_t offset = 0;
        for (int s = 0; s < 2; ++s) for (int c = 0; c < model.sector(s).columns; ++c)
            groups[offset++] = local[static_cast<std::size_t>(s)].hard[static_cast<std::size_t>(c)];
        return model.lift().lift(groups.data(), threshold.data(), lifted.data(), residual.data()) &&
               consider(lifted, route, checkpoint);
    };
    const int visits = options.passes;
    const int first = options.direction == SectorDirection::ZFirst ? 1 : 0;
    const int occurrences[2] = {(visits + 1) / 2, visits / 2};
    int feedback = 0, last_checkpoint = -1;
    std::array<bool, 2> consumed{};
    bool path_valid = false;
    for (int visit = 0; visit < visits && !(zero && !model.any_negative_llr()); ++visit) {
        const int relative = visit & 1, s = first ^ relative;
        local[static_cast<std::size_t>(s)].completed = 0;
        local[static_cast<std::size_t>(s)].repair_attempted = local[static_cast<std::size_t>(s)].repaired = false;
        const bool marginal = options.prior_policy == SectorPriorPolicy::FixedMarginals || visit < 2;
        consumed[static_cast<std::size_t>(s)] |= !marginal;
        const auto& source = publication[static_cast<std::size_t>(1 - s)];
        feedback += !marginal;
        for (std::size_t p = 0; p < cavity.size(); ++p) {
            cavity[p] = static_cast<Real>(model.llr()[p]);
            if (!marginal) cavity[p] = std::clamp(cuda_rule ? rounded_add(cavity[p], source[p]) : cavity[p] + source[p], -options.llr_cap, options.llr_cap);
            if (coded) {
                cavity_q[p] = marginal ? lambda_q[p] : std::clamp(lambda_q[p] + publication_q[static_cast<std::size_t>(1 - s)][p], -C, C);
                cavity[p] = physical(static_cast<Code>(cavity_q[p]));
            }
        }
        auto& state = local[static_cast<std::size_t>(s)];
        const auto& graph = model.local_graph(s);
        const auto& original = model.sector(s);
        const bool warm = options.warm && visit >= 2;
        const auto previous_messages = state.messages;
        if (!warm) std::fill(state.messages.begin(), state.messages.end(), Code(0));
        for (int c = 0; c < graph.columns; ++c) {
            Real alpha = 0;
            if (c < original.columns && !min_sum_interface) {
                alpha = cuda_rule && !coded && !marginal ? cuda_factor(original, c, -1, Real(0))
                    : capped(factor(original, c, -1, marginal));
            } else if (c < original.columns) {
                Real magnitude = std::numeric_limits<Real>::max();
                bool negative = false;
                for (int e = original.group_parent_ptr[static_cast<std::size_t>(c)]; e < original.group_parent_ptr[static_cast<std::size_t>(c + 1)]; ++e) {
                    const auto value = cavity[static_cast<std::size_t>(original.group_parent_ind[static_cast<std::size_t>(e)])];
                    magnitude = std::min(magnitude, std::fabs(value)); negative ^= value <= 0;
                }
                alpha = std::min(magnitude, options.llr_cap); if (negative) alpha = -alpha;
            }
            if (visit < 2) {
                Real prior = alpha;
                if (coded && min_sum_interface && c < original.columns) {
                    Real magnitude = options.llr_cap;
                    bool negative = false;
                    for (int e = original.group_parent_ptr[static_cast<std::size_t>(c)];
                         e < original.group_parent_ptr[static_cast<std::size_t>(c + 1)]; ++e) {
                        const auto parent = static_cast<std::size_t>(original.group_parent_ind[static_cast<std::size_t>(e)]);
                        const Real value = static_cast<Real>(model.llr()[parent]);
                        magnitude = std::min(magnitude, std::fabs(value)); negative ^= value <= 0;
                    }
                    prior = negative ? -magnitude : magnitude;
                }
                marginal_priors[static_cast<std::size_t>(s)][static_cast<std::size_t>(c)] = prior;
            }
            Code belief = store(alpha);
            // (an integer path's marginal visits install its own prepared marginal, as the decoder's)
            if (coded && !marginal) {
                const int members = c < original.columns ? original.group_parent_ptr[static_cast<std::size_t>(c + 1)] -
                    original.group_parent_ptr[static_cast<std::size_t>(c)] : 0;
                belief = static_cast<Code>(!members ? 0 : members == 1 && !min_sum_interface
                    ? cavity_q[static_cast<std::size_t>(original.group_parent_ind[static_cast<std::size_t>(
                          original.group_parent_ptr[static_cast<std::size_t>(c)])])]
                    : code_factor(original, c, -1, 0, false));
            }
            if (warm) for (int k = graph.csc_ptr[static_cast<std::size_t>(c)]; k < graph.csc_ptr[static_cast<std::size_t>(c + 1)]; ++k)
                belief = add(belief, state.messages[static_cast<std::size_t>(graph.csc_edge[static_cast<std::size_t>(k)])]);
            state.posterior[static_cast<std::size_t>(c)] = belief;
        }
        // The posterior a row's incoming values read: the live one, or a flooding iteration's copy of it at its start.
        const std::vector<Code>* reading = &state.posterior;
        const auto new_message = [&](int row, int edge) {
            bool negative = state.target[static_cast<std::size_t>(row)] != 0;
            Code magnitude = std::numeric_limits<Code>::max();
            const int begin = graph.csr_ptr[static_cast<std::size_t>(row)], end = graph.csr_ptr[static_cast<std::size_t>(row + 1)];
            for (int neighbour = begin; neighbour < end; ++neighbour) if (neighbour != edge) {
                const auto q = incoming((*reading)[static_cast<std::size_t>(graph.csr_ind[static_cast<std::size_t>(neighbour)])], state.messages[static_cast<std::size_t>(neighbour)]);
                magnitude = std::min(magnitude, static_cast<Code>(q < 0 ? -q : q)); negative ^= q <= 0;
            }
            if constexpr (std::is_integral_v<Code>) return quantizer.finish_min_sum(magnitude, negative, end - begin == 1);
            else {
                if (options.min_sum_offset > 0) magnitude = std::max(magnitude - options.min_sum_offset, Code(0));
                if (options.min_sum_normalization != 1) magnitude *= options.min_sum_normalization;
                if (options.min_sum_clamp > 0) magnitude = std::min(magnitude, options.min_sum_clamp);
                magnitude = std::min(magnitude, static_cast<Code>(options.llr_cap));
                return negative ? -magnitude : magnitude;
            }
        };
        const int budget = options.iterations_per_sector;
        const int iterations = !options.iterations_per_pass.empty() ? options.iterations_per_pass[static_cast<std::size_t>(visit)]
            : budget / occurrences[relative] + (visit / 2 < budget % occurrences[relative]);
        const auto& orders = options.explicit_orders;
        const auto& axes = options.explicit_axes;
        for (int iteration = 1; iteration <= iterations; ++iteration) {
            const auto selected_axis = axes.empty() ? options.axis : axes[static_cast<std::size_t>(s)];
            if (selected_axis == SectorAxis::Flooding) {
                // Every row reads the posteriors as they stood at the iteration's start (this copy); its deltas enter
                // the live posterior, rows in natural order and a row's edges in CSR order.
                const std::vector<Code> start = state.posterior;
                reading = &start;
                for (int row = 0; row < graph.rows; ++row) {
                    std::vector<Code> next;
                    const int begin = graph.csr_ptr[static_cast<std::size_t>(row)], end = graph.csr_ptr[static_cast<std::size_t>(row + 1)];
                    for (int edge = begin; edge < end; ++edge) next.push_back(new_message(row, edge));
                    for (int edge = begin; edge < end; ++edge) {
                        const auto e = static_cast<std::size_t>(edge), c = static_cast<std::size_t>(graph.csr_ind[e]);
                        state.posterior[c] = replace(state.posterior[c], next[e - static_cast<std::size_t>(begin)], state.messages[e]);
                        state.messages[e] = next[e - static_cast<std::size_t>(begin)];
                    }
                }
                reading = &state.posterior;
            } else if (selected_axis == SectorAxis::Horizontal) {
                for (int index = 0; index < graph.rows; ++index) {
                    const int row = orders.empty() ? index : orders[static_cast<std::size_t>(s)][static_cast<std::size_t>(index)];
                    std::vector<Code> next;
                    const int begin = graph.csr_ptr[static_cast<std::size_t>(row)], end = graph.csr_ptr[static_cast<std::size_t>(row + 1)];
                    for (int edge = begin; edge < end; ++edge) next.push_back(new_message(row, edge));
                    for (int edge = begin; edge < end; ++edge) {
                        const auto e = static_cast<std::size_t>(edge), c = static_cast<std::size_t>(graph.csr_ind[e]);
                        state.posterior[c] = replace(state.posterior[c], next[e - static_cast<std::size_t>(begin)], state.messages[e]);
                        state.messages[e] = next[e - static_cast<std::size_t>(begin)];
                    }
                }
            } else {
                for (int index = 0; index < graph.columns; ++index) {
                    const int col = orders.empty() ? index : orders[static_cast<std::size_t>(s)][static_cast<std::size_t>(index)];
                    Code value = state.posterior[static_cast<std::size_t>(col)];
                    for (int k = graph.csc_ptr[static_cast<std::size_t>(col)]; k < graph.csc_ptr[static_cast<std::size_t>(col + 1)]; ++k) {
                        const auto edge = static_cast<std::size_t>(graph.csc_edge[static_cast<std::size_t>(k)]);
                        const Code message = new_message(graph.csc_row[static_cast<std::size_t>(k)], static_cast<int>(edge));
                        value = replace(value, message, state.messages[edge]); state.messages[edge] = message;
                    }
                    state.posterior[static_cast<std::size_t>(col)] = value;
                }
            }
            if (options.llr_history == LlrHistoryMode::RoundMinimum) {
                if (!state.completed) state.history = state.posterior;
                else for (std::size_t c = 0; c < state.posterior.size(); ++c)
                    if (state.posterior[c] < state.history[c]) state.history[c] = state.posterior[c];
            }
            ++state.completed;
            if (history_trace) history_trace->iterations[static_cast<std::size_t>(visit)].push_back(snapshot(s));
            if (options.local_check_interval > 0 && iteration % options.local_check_interval == 0 && local_proof(s)) break;
        }
        if (warm && options.prior_policy == SectorPriorPolicy::FixedMarginals &&
            state.messages != previous_messages) ++result.fixed_marginal_warm_message_advances;
        if (options.intervisit_repair == SectorIntervisitRepair::EveryVisit) {
            const int before = result.repairs;
            (void)repair_local(s);
            result.intervisit_repairs += result.repairs - before;
            result.intervisit_successes += state.repaired;
        }
        for (int c = 0; c < original.columns; ++c) {
            Real evidence = 0;
            for (int k = graph.csc_ptr[static_cast<std::size_t>(c)]; k < graph.csc_ptr[static_cast<std::size_t>(c + 1)]; ++k)
                evidence += physical(state.messages[static_cast<std::size_t>(graph.csc_edge[static_cast<std::size_t>(k)])]);
            const int begin = original.group_parent_ptr[static_cast<std::size_t>(c)], end = original.group_parent_ptr[static_cast<std::size_t>(c + 1)];
            if (coded) {
                int sum = 0;
                for (int k = graph.csc_ptr[static_cast<std::size_t>(c)]; k < graph.csc_ptr[static_cast<std::size_t>(c + 1)]; ++k)
                    sum += state.messages[static_cast<std::size_t>(graph.csc_edge[static_cast<std::size_t>(k)])];
                const int E = std::clamp(sum, -C, C);
                for (int edge = begin; edge < end; ++edge) {
                    const auto parent = static_cast<std::size_t>(original.group_parent_ind[static_cast<std::size_t>(edge)]);
                    bool negative = false;
                    publication_q[static_cast<std::size_t>(s)][parent] = end - begin == 1 && !min_sum_interface ? E : code_factor(original, c, edge, E, true, &negative);
                    publication_negative_zero[static_cast<std::size_t>(s)][parent] =
                        negative && publication_q[static_cast<std::size_t>(s)][parent] == 0;
                    publication[static_cast<std::size_t>(s)][parent] = physical(static_cast<Code>(publication_q[static_cast<std::size_t>(s)][parent]));
                }
                continue;
            }
            for (int edge = begin; edge < end; ++edge) {
                Real proposal;
                if (options.interface_rule == SectorInterfaceRule::Exact) {
                    const double clipped = std::clamp(evidence, -options.llr_cap, options.llr_cap);
                    if (!cuda_rule) proposal = capped(sector_detail::soft_xor(clipped, factor(original, c, edge, marginal)));
                    else if (!marginal) proposal = cuda_factor(original, c, edge, Real(clipped));
                    else if (end - begin == 1) proposal = Real(clipped);
                    else if (clipped == 0) proposal = 0;
                    else {
                        const double excluded = factor(original, c, edge, true);
                        const Real coefficient = std::isinf(excluded) ? Real(0) : Real(sector_detail::phi_of(std::fabs(excluded)));
                        proposal = std::min(cuda_phi(rounded_add(cuda_phi(Real(std::fabs(clipped))), coefficient)), options.llr_cap);
                        if ((clipped < 0) != (excluded < 0)) proposal = -proposal;
                    }
                } else {
                    Real magnitude = std::min(std::fabs(evidence), options.llr_cap);
                    bool negative = evidence <= 0;
                    for (int other = begin; other < end; ++other) if (other != edge) {
                        const auto value = cavity[static_cast<std::size_t>(original.group_parent_ind[static_cast<std::size_t>(other)])];
                        magnitude = std::min(magnitude, std::fabs(value)); negative ^= value <= 0;
                    }
                    proposal = negative ? -magnitude : magnitude;
                }
                auto& previous = publication[static_cast<std::size_t>(s)][static_cast<std::size_t>(original.group_parent_ind[static_cast<std::size_t>(edge)])];
                previous = proposal;
            }
        }
        if (trace) {
            VisitTrace row{s, {}, {}, {}, state.hard, state.repaired, publication_negative_zero[static_cast<std::size_t>(s)]};
            for (Real value : cavity) row.cavity.push_back(value);
            for (Real value : publication[static_cast<std::size_t>(s)]) row.publication.push_back(value);
            for (Code value : state.posterior) row.posterior.push_back(physical(value));
            trace->push_back(std::move(row));
        }
        if (visit == 0) continue;
        last_checkpoint = visit - 1;
        for (std::size_t p = 0; p < threshold.size(); ++p) {
            const Real belief = (static_cast<Real>(model.llr()[p]) + publication[0][p]) + publication[1][p];
            threshold[p] = belief < 0;
            decide(static_cast<double>(belief));
            if (coded) threshold[p] = lambda_q[p] + publication_q[0][p] + publication_q[1][p] < 0;
        }
        bool checkpoint_valid = consider(threshold, SectorRoute::Threshold, last_checkpoint);
        const bool x_ok = local_proof(0), z_ok = local_proof(1);
        if (x_ok && z_ok) checkpoint_valid |= lift(SectorRoute::Lift, last_checkpoint);
        if (proof_sector >= 0 && !checkpoint_valid) {
            const auto& graph = model.sector(proof_sector);
            std::vector<std::uint8_t> group_bits(static_cast<std::size_t>(graph.columns));
            for (int c = 0; c < graph.columns; ++c)
                for (int e = graph.group_parent_ptr[static_cast<std::size_t>(c)]; e < graph.group_parent_ptr[static_cast<std::size_t>(c + 1)]; ++e)
                    group_bits[static_cast<std::size_t>(c)] ^= threshold[static_cast<std::size_t>(graph.group_parent_ind[static_cast<std::size_t>(e)])];
            bool ok = true;
            for (int r = 0; r < graph.rows; ++r) {
                auto parity = shifted[static_cast<std::size_t>(graph.detector_of_row[static_cast<std::size_t>(r)])];
                for (int e = graph.csr_ptr[static_cast<std::size_t>(r)]; e < graph.csr_ptr[static_cast<std::size_t>(r + 1)]; ++e)
                    parity ^= group_bits[static_cast<std::size_t>(graph.csr_ind[static_cast<std::size_t>(e)])];
                ok &= parity == 0;
            }
            if (ok) checkpoint_valid |= consider_sector(group_bits, SectorRoute::Threshold, last_checkpoint);
            if (consumed[static_cast<std::size_t>(proof_sector)] && (proof_sector ? z_ok : x_ok))
                checkpoint_valid |= consider_sector(local[static_cast<std::size_t>(proof_sector)].hard,
                    local[static_cast<std::size_t>(proof_sector)].repaired ? SectorRoute::SectorRepair : SectorRoute::Lift, last_checkpoint);
        }
        path_valid |= checkpoint_valid;
        if (history_trace) history_trace->checkpoints.push_back({last_checkpoint, {snapshot(0), snapshot(1)}, checkpoint_valid});
        if (path_valid && options.stop_at_first_valid && feedback >= options.min_feedback_visits) break;
        if (first_stage) break;
    }
    result.proved = path_valid || (zero && !model.any_negative_llr());
    if (history_trace) {
        history_trace->terminal = {snapshot(0), snapshot(1)};
        history_trace->proved = result.proved;
    }
    // A path whose own BP proved nothing is repaired: a seeded zero proof is not the path's, but a zero
    // target without negative priors is answered without BP.
    if (!path_valid && !(zero && !model.any_negative_llr()) && options.repair != SectorRepair::None) {
        if (proof_sector >= 0) {
            if (repair_local(proof_sector)) consider_sector(local[static_cast<std::size_t>(proof_sector)].hard, SectorRoute::SectorRepair, last_checkpoint);
        } else {
            bool repaired = true;
            for (int s = 0; s < 2 && repaired; ++s) repaired = repair_local(s);
            if (repaired) lift(SectorRoute::SectorRepair, last_checkpoint);
        }
    }
    if (!result.valid) result.parents = threshold;
    result.last_checkpoint = last_checkpoint;
    for (int s = 0; s < 2; ++s)
        for (Code value : local[static_cast<std::size_t>(s)].posterior) result.posterior[static_cast<std::size_t>(s)].push_back(static_cast<double>(physical(value)));
    for (int s = 0; s < 2; ++s) {
        const auto& state = local[static_cast<std::size_t>(s)];
        const auto& row = options.llr_history == LlrHistoryMode::RoundMinimum && state.completed
            ? state.history : state.posterior;
        for (Code value : row) result.reliability[static_cast<std::size_t>(s)].push_back(static_cast<double>(physical(value)));
    }
    result.bits.resize(static_cast<std::size_t>(model.input_parent_count()));
    result.logical.resize(static_cast<std::size_t>(model.observable_count()));
    model.expand_to_input(result.parents.data(), result.bits.data());
    model.project_logicals(result.parents.data(), result.logical.data());
    return result;
}

template <typename Real>
Result run(const ldpc::SectorModel& model, const ldpc::SectorOptions<Real>& options,
           std::span<const std::uint8_t> syndrome, std::vector<VisitTrace>* trace = nullptr,
           bool cuda_rule = false, bool first_stage = false,
           HistoryTrace* history_trace = nullptr) {
    using ldpc::SerialEnsembleMessagePrecision;
    const auto precision = ldpc::sector_path_message_precision(options, 0);
    if (precision == SerialEnsembleMessagePrecision::Int16)
        return run<std::int16_t>(model, options, syndrome, trace, cuda_rule, first_stage, history_trace);
    if (precision == SerialEnsembleMessagePrecision::Int8)
        return run<std::int8_t>(model, options, syndrome, trace, cuda_rule, first_stage, history_trace);
    return run<Real, Real>(model, options, syndrome, trace, cuda_rule, first_stage, history_trace);
}

// Independent composition: construct each literal path from its explicit
// record, then apply stable proof/cost/content selection and the repair it implies.
// No SectorPassPlan or production path scheduler is consulted. Given
// `staged_orders` ([path * 2 + sector], the prepared orders), every path reads
// its orders there and its axis from the options.
template <typename Real>
Result run_paths(const ldpc::SectorModel& model, const ldpc::SectorOptions<Real>& options,
                 std::span<const std::uint8_t> syndrome,
                 const std::vector<std::vector<int>>& staged_orders = {}, bool cuda_rule = false) {
    using namespace ldpc;
    if (options.intervisit_repair != SectorIntervisitRepair::Off)
        throw std::invalid_argument("literal path oracle: intervisit rederivation is not implemented");
    Result selected, terminal;
    int repairs = 0;
    const auto own_orders = [&](int path) {
        const auto index = static_cast<std::size_t>(path) * 2;
        return std::vector<std::vector<int>>{staged_orders[index], staged_orders[index + 1]};
    };
    const auto own_axes = [&](int path) {
        return std::vector<SectorAxis>{sector_path_axis(options, path, 0), sector_path_axis(options, path, 1)};
    };
    auto local_options = [&](int path, bool repair) {
        auto local = options;
        local.paths = 1;
        local.path_refill = false;
        if (!staged_orders.empty()) {
            local.layered = false;
            local.layered_colouring = {};
            local.explicit_orders = own_orders(path);
            local.explicit_axes = own_axes(path);
        }
        if (!options.path_min_sum_normalizations.empty())
            local.min_sum_normalization = options.path_min_sum_normalizations[static_cast<std::size_t>(path)];
        local.path_min_sum_normalizations.clear();
        if (!options.path_message_precisions.empty())
            local.message_precision = options.path_message_precisions[static_cast<std::size_t>(path)];
        local.path_message_precisions.clear();
        if (!options.path_message_frac_bits.empty())
            local.message_frac_bits = options.path_message_frac_bits[static_cast<std::size_t>(path)];
        local.path_message_frac_bits.clear();
        if (!options.path_visit_options.empty()) {
            const auto record = options.path_visit_options[static_cast<std::size_t>(path)];
            local.passes = record[0]; local.iterations_per_sector = record[1];
            local.direction = record[2] ? SectorDirection::ZFirst : SectorDirection::XFirst;
        } else if (local.direction == SectorDirection::Alternate) {
            local.direction = path & 1 ? SectorDirection::ZFirst : SectorDirection::XFirst;
        }
        local.path_visit_options.clear();
        if (!options.explicit_orders.empty())
            local.explicit_orders = {options.explicit_orders[static_cast<std::size_t>(path) * 2],
                                     options.explicit_orders[static_cast<std::size_t>(path) * 2 + 1]};
        if (!options.explicit_axes.empty())
            local.explicit_axes = {options.explicit_axes[static_cast<std::size_t>(path) * 2],
                                   options.explicit_axes[static_cast<std::size_t>(path) * 2 + 1]};
        if (!repair) {
            local.repair = SectorRepair::None;
            if (local.fallback != SectorFallback::FullLsd) {
                local.lsd.bits_per_step = 1;
                local.lsd.candidate_tie_shift = 0;
            }
        }
        return local;
    };
    auto admit = [&](Result candidate, int path) {
        if (candidate.path >= 0) candidate.path = path;
        if (candidate.valid && (!selected.valid || (selected.sector_only && !candidate.sector_only) ||
            (selected.sector_only == candidate.sector_only && (candidate.cost < selected.cost ||
             (candidate.cost == selected.cost && candidate.parents < selected.parents))))) selected = candidate;
    };
    // Cost selection repairs each path that proves nothing inside its run; the row repair runs after them.
    // The outranked terminal repair: under proof = logical_sector with cost selection and no correction_limit, a
    // path solves no terminal repair where the zero seed or a lower path holds a whole-syndrome proof (its own
    // thresholds or lift, not a sector-only proof or a repair), whose candidate outranks the repaired one.
    const bool rows = sector_detail::sector_row_repair(options);
    const bool outrank = options.proof == SectorProof::LogicalSector && logical_proof_sector(model) >= 0 &&
                         options.correction_limit == 0 && !options.stop_at_first_valid_path;
    bool whole = true;
    for (std::size_t r = 0; r < syndrome.size(); ++r) whole &= (syndrome[r] ^ model.syndrome_shift()[r]) == 0;
    // CUDA solves the terminal repairs after every path, so such a proof on any path spares them all.
    for (int path = 0; cuda_rule && outrank && !whole && path < options.paths; ++path) {
        const Result bare = run(model, local_options(path, false), syndrome, nullptr, true);
        whole = bare.valid && !bare.sector_only;
    }
    std::vector<Result> failed;
    bool proved = false;
    for (int path = 0; path < options.paths; ++path) {
        terminal = run(model, local_options(path, sector_detail::sector_per_path_repair(options) &&
                                                  !(outrank && whole)), syndrome, nullptr, cuda_rule);
        whole |= terminal.valid && !terminal.sector_only && terminal.route != SectorRoute::SectorRepair;
        repairs += terminal.repairs;
        proved |= cuda_rule ? terminal.proved : terminal.valid && terminal.route != SectorRoute::SectorRepair;
        admit(terminal, path);
        if (terminal.valid && options.stop_at_first_valid_path) break;
        failed.push_back(terminal);
    }
    // When every path's BP fails, checkpoint 0 can supply another candidate for each path
    // that reaches a later checkpoint. The terminal repair already covers a two-pass path.
    // CUDA admits these candidates under the logical-sector proof.
    const bool checkpoint_bank = (!cuda_rule && !options.cuda_twin) ||
        (options.proof == SectorProof::LogicalSector && logical_proof_sector(model) >= 0 &&
         !sector_uses_mixed_message_precision(options));
    if (checkpoint_bank && !proved && options.paths > 1 && !options.stop_at_first_valid_path &&
        sector_detail::sector_per_path_repair(options) &&
        options.intervisit_repair == SectorIntervisitRepair::Off) {
        for (int path = 0; path < options.paths; ++path) {
            if (failed[static_cast<std::size_t>(path)].last_checkpoint <= 0) continue;
            const Result first = run(model, local_options(path, true), syndrome, nullptr, cuda_rule, true);
            repairs += first.repairs;
            if (first.valid && first.route == SectorRoute::SectorRepair) admit(first, path);
        }
    }
    std::vector<std::uint8_t> seed(static_cast<std::size_t>(model.parent_count()));
    if (!selected.valid && rows) {
        for (std::size_t j = 0; j < seed.size(); ++j) {
            int votes = 0;
            for (const auto& path : failed) votes += path.parents[j];
            seed[j] = 2 * votes > static_cast<int>(failed.size());
        }
        std::vector<std::uint8_t> shifted(syndrome.size());
        for (std::size_t r = 0; r < shifted.size(); ++r) shifted[r] = syndrome[r] ^ model.syndrome_shift()[r];
        std::array<std::vector<Real>, 2> alpha0;
        std::vector<Real> magnitude, phi;
        std::vector<double> wide, prefix;
        std::vector<std::uint8_t> negative;
        for (int s = 0; s < 2; ++s)
            sector_detail::initial_local_priors<Real>(model, options, s, alpha0[static_cast<std::size_t>(s)],
                                                     {magnitude, phi, wide, negative, prefix});
        // One row: per sector its hard decisions when they satisfy the local target, else one solve; then the
        // lift from the paths' strict-majority thresholds, read back as path 0's last checkpoint.
        const auto row_repair = [&](bool first_two) {
            const int count = first_two ? std::min<int>(2, static_cast<int>(failed.size())) : static_cast<int>(failed.size());
            const bool secs = !first_two;
            const int proof_sector = options.proof == SectorProof::LogicalSector
                ? logical_proof_sector(model) : -1;
            std::vector<std::uint8_t> groups;
            double marginal_cost = 0;
            for (int s = 0; s < 2; ++s) {
                if (proof_sector >= 0 && s != proof_sector) continue;
                const auto& graph = model.local_graph(s);
                const auto columns = static_cast<std::size_t>(graph.columns);
                std::vector<Real> row(columns, Real(0));
                for (int k = 0; k < count; ++k) {
                    const auto& p = failed[static_cast<std::size_t>(k)].reliability[static_cast<std::size_t>(s)];
                    double squares = 0;
                    for (double value : p) squares += value * value;
                    const double inverse = squares > 0 ? 1 / std::sqrt(squares) : 1;
                    for (std::size_t c = 0; c < columns; ++c)
                        row[c] += secs ? std::clamp(static_cast<Real>(p[c]) - alpha0[static_cast<std::size_t>(s)][c], Real(-8), Real(8))
                                       : static_cast<Real>(p[c] * inverse);
                }
                for (std::size_t c = 0; c < columns; ++c)
                    row[c] = secs ? alpha0[static_cast<std::size_t>(s)][c] + Real(1.5) / Real(count) * row[c] : row[c] / Real(count);
                std::vector<std::uint8_t> target(static_cast<std::size_t>(graph.rows)), hard(columns);
                model.initialise_local_syndrome(s, shifted.data(), target.data());
                bool satisfied = true;
                for (std::size_t c = 0; c < columns; ++c) hard[c] = row[c] <= 0;
                for (int r = 0; r < graph.rows; ++r) {
                    auto parity = target[static_cast<std::size_t>(r)];
                    for (int e = graph.csr_ptr[static_cast<std::size_t>(r)]; e < graph.csr_ptr[static_cast<std::size_t>(r + 1)]; ++e)
                        parity ^= hard[static_cast<std::size_t>(graph.csr_ind[static_cast<std::size_t>(e)])];
                    satisfied &= parity == 0;
                }
                if (!satisfied) {
                    const PCM pcm(graph.rows, graph.columns, graph.csr_ptr, graph.csr_ind);
                    ++repairs;
                    if (options.repair == SectorRepair::SectorLsd) {
                        LsdOptions<Real> lsd;
                        lsd.bits_per_step = options.lsd.bits_per_step;
                        lsd.candidate_tie_shift = options.lsd.candidate_tie_shift;
                        LsdDecoder<Real> solver(pcm, lsd);
                        hard = solver.solve(target, row);
                        if (!solver.last_satisfied()) return;
                    } else {
                        assert(options.repair == SectorRepair::SectorOsd);
                        OsdDecoder<Real> solver(pcm);
                        hard = solver.solve(target, row);
                        if (!solver.last_satisfied()) return;
                    }
                }
                for (std::size_t c = 0; proof_sector >= 0 && c < static_cast<std::size_t>(model.sector(s).columns); ++c)
                    if (hard[c]) marginal_cost += double(alpha0[static_cast<std::size_t>(s)][c]);
                groups.insert(groups.end(), hard.begin(), hard.begin() + model.sector(s).columns);
            }
            std::vector<std::uint8_t> lifted(seed.size()), residual(groups.size() + 1);
            if (proof_sector >= 0) lifted = canonical_lift(model, proof_sector, groups);
            else if (!model.lift().lift(groups.data(), seed.data(), lifted.data(), residual.data()) ||
                     !model.verify_syndrome(lifted.data(), syndrome.data())) return;
            Result candidate;
            candidate.parents = lifted;
            candidate.valid = true;
            candidate.sector_only = proof_sector >= 0;
            candidate.cost = marginal_cost;
            candidate.route = SectorRoute::SectorRepair;
            candidate.checkpoint = failed.front().last_checkpoint;
            candidate.path = 0;
            for (std::size_t p = 0; proof_sector < 0 && p < lifted.size(); ++p) if (lifted[p]) candidate.cost += model.llr()[p];
            candidate.bits.resize(static_cast<std::size_t>(model.input_parent_count()));
            candidate.logical.resize(static_cast<std::size_t>(model.observable_count()));
            model.expand_to_input(lifted.data(), candidate.bits.data());
            model.project_logicals(lifted.data(), candidate.logical.data());
            admit(candidate, 0);
        };
        const auto kind = options.failure_aggregate;
        if (kind != SerialEnsembleFailureAggregate::Combined) row_repair(true);
        if (kind != SerialEnsembleFailureAggregate::FirstTwo) row_repair(false);
    }
    if (!selected.valid) {
        selected = terminal;
        if (rows) {
            // An unresolved shot publishes the paths' majority thresholds.
            selected.parents = seed;
            model.expand_to_input(seed.data(), selected.bits.data());
            model.project_logicals(seed.data(), selected.logical.data());
        }
    }
    selected.repairs = repairs;
    return selected;
}

inline std::vector<ldpc::SectorOptions<float>> explicit_configurations(const ldpc::SectorModel& model) {
    using namespace ldpc;
    std::vector<SectorOptions<float>> result;
    for (auto format : {SerialEnsembleMessagePrecision::Float, SerialEnsembleMessagePrecision::Int16,
                        SerialEnsembleMessagePrecision::Int8}) {
        for (bool prefix : {false, true}) for (bool repair : {false, true}) {
            SectorOptions<float> options;
            options.paths = 3; options.stop_at_first_valid_path = prefix;
            options.interface_rule = SectorInterfaceRule::MinSum;
            options.message_precision = format;
            options.message_frac_bits = format == SerialEnsembleMessagePrecision::Int8 ? 2 : 6;
            options.local_check_interval = 0;
            options.passes = 5; options.iterations_per_sector = 3;
            options.repair = repair ? SectorRepair::SectorLsd : SectorRepair::None;
            options.path_visit_options = {{5, 3, 0}, {2, 1, 1}, {4, 3, 0}};
            for (int path = 0; path < 3; ++path) for (int sector = 0; sector < 2; ++sector) {
                const bool vertical = ((path + sector) & 1) != 0;
                options.explicit_axes.push_back(vertical ? SectorAxis::Vertical : SectorAxis::Horizontal);
                const auto& graph = model.local_graph(sector);
                const int count = vertical ? graph.columns : graph.rows;
                std::vector<int> order;
                for (int index = 0; index < count; ++index)
                    order.push_back(path == 1 ? index : (count - 1 - index + path) % count);
                options.explicit_orders.push_back(std::move(order));
            }
            result.push_back(options);
            options.path_visit_options = {{5, 3, 0}, {6, 3, 1}, {4, 5, 0}};
            result.push_back(std::move(options));
        }
    }
    return result;
}

inline std::vector<std::shared_ptr<const ldpc::SectorModel>> models() {
    using namespace ldpc;
    SectorModelInput input;
    input.detector_count = 8; input.observable_count = 2;
    input.detector_sector = {0, 0, 0, 0, 1, 1, 1, 1};
    input.parent_det_ptr = input.parent_obs_ptr = {0};
    std::mt19937 random(0x31c094U);
    for (int p = 0; p < 29; ++p) {
        // Repeated three-row projections exercise active rewrite auxiliaries;
        // random private/shared projections and p=1/2 exercise exclusions.
        const unsigned mask = p < 4 ? 0x07U | (1U << (4 + p)) : p == 4 ? 0U : random() & 255U;
        input.probabilities.push_back(p == 0 ? 1 : p == 1 ? 0.5 : p == 4 ? .75 : .015 + double(random() % 170) / 700.0);
        for (int d = 0; d < 8; ++d) if (mask & (1U << d)) input.parent_det_ind.push_back(d);
        if (p % 3 == 0 || p == 4) input.parent_obs_ind.push_back(p & 1);
        input.parent_det_ptr.push_back(static_cast<int>(input.parent_det_ind.size()));
        input.parent_obs_ptr.push_back(static_cast<int>(input.parent_obs_ind.size()));
    }
    SectorRewriteOptions rewrites;
    rewrites.max_bicliques = 8;
    std::vector<std::shared_ptr<const SectorModel>> result;
    result.push_back(std::make_shared<SectorModel>(input));
    result.push_back(std::make_shared<SectorModel>(input, SectorDecomposition::Parent, rewrites));
    for (auto& probability : input.probabilities) if (probability > .5 && probability < 1) probability = 1 - probability;
    result.push_back(std::make_shared<SectorModel>(input, SectorDecomposition::Parent, rewrites));
    return result;
}

inline std::vector<ldpc::SectorOptions<float>> configurations(bool bounded = false) {
    using namespace ldpc;
    using Precision = SerialEnsembleMessagePrecision;
    constexpr std::pair<Precision, int> formats[] = {
        {Precision::Float, 6},
        {Precision::Int16, 5}, {Precision::Int16, 6}, {Precision::Int16, 7}, {Precision::Int16, 8},
        {Precision::Int8, 0}, {Precision::Int8, 1}, {Precision::Int8, 2}, {Precision::Int8, 3},
    };
    std::vector<SectorOptions<float>> result;
    for (auto [precision, fraction] : formats) {
        if (bounded && fraction != 6 && fraction != 2) continue;
        for (int axis = 0; axis < 2; ++axis)
        for (int recurrence = 0; recurrence < 4; ++recurrence) for (bool warm : {false, true}) {
            SectorOptions<float> o;
            o.message_precision = precision; o.message_frac_bits = fraction;
            o.axis = axis ? SectorAxis::Vertical : SectorAxis::Horizontal;
            o.direction = axis ? SectorDirection::ZFirst : SectorDirection::XFirst;
            // Int8 and Int16, which run on codes, run the exact code rule on half the recurrences.
            const bool int8 = precision == SerialEnsembleMessagePrecision::Int8;
            const bool coded = int8 || precision == SerialEnsembleMessagePrecision::Int16;
            o.interface_rule = coded && (axis + recurrence) % 2 ? SectorInterfaceRule::Exact : SectorInterfaceRule::MinSum;
            o.local_check_interval = 0; o.iterations_per_sector = 5; o.passes = 5;
            o.warm = warm;
            if (int8 && recurrence == 2) o.llr_cap = 2;  // a cap code below the priors' codes: lambda_q saturates at C
            o.stop_at_first_valid = recurrence == 1; o.min_feedback_visits = recurrence == 1 ? 2 : 0;
            o.repair = (axis + recurrence) % 3 == 0 ? SectorRepair::None :
                (axis + recurrence) % 3 == 1 ? SectorRepair::SectorLsd : SectorRepair::SectorOsd;
            if (recurrence == 0) o.prior_policy = SectorPriorPolicy::FixedMarginals;
            if (recurrence == 3) { o.passes = 6; o.iterations_per_sector = 3; }
            result.push_back(o);
        }
    }
    return result;
}

// Complete Exact trajectories: warm and cold, both axes, six visits (every consuming generation after the
// first), plus a five-visit schedule stopping at
// its first valid checkpoint. Float storage and no repair, so every consumed
// decision is covered by Result::margin.
inline std::vector<ldpc::SectorOptions<float>> exact_interface_configurations() {
    using namespace ldpc;
    std::vector<SectorOptions<float>> result;
    for (auto rule : {SectorInterfaceRule::Exact})
        for (int axis = 0; axis < 2; ++axis) {
            SectorOptions<float> o;
            o.interface_rule = rule;
            o.axis = axis ? SectorAxis::Vertical : SectorAxis::Horizontal;
            o.direction = axis ? SectorDirection::ZFirst : SectorDirection::XFirst;
            o.local_check_interval = 0;
            o.repair = SectorRepair::None;
            for (bool warm : {false, true}) {
                auto six = o;
                six.passes = 6; six.iterations_per_sector = 6;
                six.warm = warm;
                result.push_back(six);
            }
            auto serial = o;
            serial.passes = 5; serial.iterations_per_sector = 3; serial.warm = true;
            serial.stop_at_first_valid = true; serial.min_feedback_visits = 2;
            result.push_back(serial);
        }
    return result;
}

}  // namespace sector_multipass_reference

#endif
