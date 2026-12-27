// shared/sector_pass_plan.hpp
//
// The passes of one path, resolved once before any shot: the sector of each pass, the two initial passes that must both
// end before the first exchange, the checkpoints at which candidates are tested, and the iterations of each sector. A
// pass is one visit to one sector. All paths of an ensemble share the plans of the two directions.
//
// Construction also refuses an llr_cap that the model's float sums cannot hold and, under proof = logical_sector, a
// model whose observables are not certified to depend on one sector alone.

#ifndef LDPC_DECODERS_SECTOR_SHARED_SECTOR_PASS_PLAN_HPP
#define LDPC_DECODERS_SECTOR_SHARED_SECTOR_PASS_PLAN_HPP

#include "sector_model.hpp"
#include "sector_options.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <span>
#include <vector>

namespace ldpc {

namespace sector_detail {
// A float posterior sums its prior, the other sector's publication and its
// column's local messages, each within llr_cap: (max local degree + 3) x cap
// bounds it, and a cap for which that bound leaves T is refused.
template <typename T>
inline void validate_sector_llr_cap(const SectorModel& model, const SectorOptions<T>& options) {
    int degree = 0;
    for (int s = 0; s < 2; ++s) {
        const SectorGraph& g = model.local_graph(s);
        for (int c = 0; c < g.columns; ++c)
            degree = std::max(degree, g.csc_ptr[static_cast<std::size_t>(c) + 1] -
                                          g.csc_ptr[static_cast<std::size_t>(c)]);
    }
    if ((static_cast<double>(degree) + 3.0) * static_cast<double>(options.llr_cap) >
        static_cast<double>(std::numeric_limits<T>::max()))
        LDPC_THROW("sector: llr_cap is too large for this model: (max local degree + 3) x llr_cap "
                   "must stay finite");
}
}  // namespace sector_detail

class SectorPassPlan {
public:
    struct Visit {
        int sector = 0;
        int iterations = 0;
        int checkpoint = -1;  // candidate checkpoint, or -1 before both sectors ran
        bool initial = false;
        bool marginal = false;  // physical priors only, without a publication (or, hard_reweight, a certified row)
        int source_generation = 0;  // 0 is the physical-prior generation
        int feedback_visits = 0;    // cumulative consuming visits in this path
        bool can_stop = false;
        // Bit s: sector s's latest visit so far (this one included) consumed the other sector's publication
        // (under prior_policy = hard_reweight, its latest certified row).
        std::uint8_t consumed = 0;
    };

    template <typename T>
    SectorPassPlan(const SectorModel& model, const SectorOptions<T>& options) {
        validate_sector_options(options);
        sector_detail::validate_sector_llr_cap(model, options);
        intervisit_repair_ = options.intervisit_repair;
        if (!options.path_visit_options.empty()) {
            explicit_visits_.reserve(static_cast<std::size_t>(options.paths));
            explicit_budgets_.reserve(static_cast<std::size_t>(options.paths));
            first_sector_.reserve(static_cast<std::size_t>(options.paths));
            auto local = sector_detail::sector_single_path_options(options);
            for (const auto& record : options.path_visit_options) {
                local.passes = record[0];
                local.iterations_per_sector = record[1];
                local.direction = record[2] == 0 ? SectorDirection::XFirst : SectorDirection::ZFirst;
                const SectorPassPlan prepared(model, local);
                explicit_visits_.push_back(prepared.visits());
                explicit_budgets_.push_back({prepared.iterations_per_sector(0, 0), prepared.iterations_per_sector(0, 1)});
                first_sector_.push_back(prepared.first_sector());
                explicit_checkpoints_.push_back(prepared.checkpoint_count());
                inferred_sector_ = prepared.inferred_sector();
            }
            return;
        }
        const int count = options.passes;
        const int occurrences[2] = {count / 2 + count % 2, count / 2};
        const int budget = options.iterations_per_sector;
        if (budget < occurrences[0] && options.iterations_per_pass.empty()) {
            LDPC_THROW("sector: total per-sector iteration budget must cover every visit; increase iterations_per_sector");
        }
        inferred_sector_ = logical_support(model).inferred();
        if (options.proof == SectorProof::LogicalSector) {
            if (model.logical_sector() != -1) {
                // A window's model: its truncated rows cannot show the support, so the proof sector is the one the
                // algebraic test certifies on the enclosing whole model (window_proof_model), which the window's
                // marker must name; a window's model without that certificate refuses.
                const SectorModel* enclosing = options.window_proof_model.get();
                if (!enclosing)
                    LDPC_THROW("sector: proof='logical_sector' needs window_proof_model (_window_proof_model in Python) "
                               "for a window's model: its proof scope is certified at construction against the enclosing "
                               "whole SectorModel; supply that model to construct or revalidate");
                if (enclosing->logical_sector() != -1)
                    LDPC_THROW("sector: proof = logical_sector certifies a whole SectorModel only: a window's model "
                               "cannot show the logical support");
                const int certified = algebraic_support(*enclosing).inferred();
                if (certified < 0 || certified != model.logical_sector())
                    LDPC_THROW("sector: proof = logical_sector refuses a window's model whose enclosing whole model "
                               "certifies another sector");
                proof_sector_ = certified;
            } else {
                // The algebraic test on this model.
                if (options.window_proof_model)
                    LDPC_THROW("sector: window_proof_model certifies a window's model only");
                proof_sector_ = algebraic_support(model).inferred();
                if (proof_sector_ < 0)
                    LDPC_THROW("sector: proof = logical_sector requires the observables to factor through exactly "
                               "one sector");
            }
        }
        int first = 0;
        switch (options.direction) {
            case SectorDirection::XFirst: break;
            case SectorDirection::ZFirst: first = 1; break;
            case SectorDirection::Alternate: break;
            case SectorDirection::LogicalSupport:
                if (inferred_sector_ >= 0) {
                    // An even visit count starts on the opposite sector, so the last visit is the inferred one.
                    first = inferred_sector_ ^ ((count - 1) & 1);
                }
                break;
            default: LDPC_THROW("sector: invalid direction");
        }
        first_sector_.resize(static_cast<std::size_t>(options.paths));
        for (int path = 0; path < options.paths; ++path)
            first_sector_[static_cast<std::size_t>(path)] =
                options.direction == SectorDirection::Alternate ? path & 1 : first;
        checkpoints_ = count - 1;
        for (int start = 0; start < 2; ++start) {
            std::vector<Visit>& visits = variants_[static_cast<std::size_t>(start)];
            visits.reserve(static_cast<std::size_t>(count));
            int ordinal[2] = {0, 0};
            int feedback_visits = 0;
            std::uint8_t consumed = 0;
            for (int index = 0; index < count; ++index) {
                const int relative = index & 1;
                Visit visit;
                visit.sector = start ^ relative;
                visit.initial = index < 2;
                visit.marginal = options.prior_policy == SectorPriorPolicy::FixedMarginals || index < 2;
                visit.iterations = !options.iterations_per_pass.empty()
                    ? options.iterations_per_pass[static_cast<std::size_t>(index)]
                    : budget / occurrences[relative] +
                          (ordinal[relative] < budget % occurrences[relative] ? 1 : 0);
                ++ordinal[relative];
                visit.checkpoint = index >= 1 ? index - 1 : -1;
                visit.source_generation = visit.marginal ? 0 : ordinal[1 - relative];
                feedback_visits += !visit.marginal;
                visit.feedback_visits = feedback_visits;
                visit.can_stop = visit.checkpoint >= 0 && feedback_visits >= options.min_feedback_visits;
                const auto bit = static_cast<std::uint8_t>(1U << visit.sector);
                consumed = static_cast<std::uint8_t>(visit.marginal ? consumed & ~bit : consumed | bit);
                visit.consumed = consumed;
                budgets_[static_cast<std::size_t>(start)][static_cast<std::size_t>(visit.sector)] +=
                    static_cast<std::uint64_t>(visit.iterations);
                visits.push_back(visit);
            }
        }
    }

    // Whether visit `index` of `path` repairs a locally failed sector (every visit under EveryVisit).
    bool repair_visit(int path, int index) const {
        const auto& path_visits = visits(path);
        if (index < 0 || static_cast<std::size_t>(index) >= path_visits.size())
            LDPC_THROW("sector: repair visit index out of range");
        return intervisit_repair_ == SectorIntervisitRepair::EveryVisit;
    }

    const std::vector<Visit>& visits(int path = 0) const {
        const int first = first_sector(path);  // validates the path index
        if (!explicit_visits_.empty()) return explicit_visits_[static_cast<std::size_t>(path)];
        return variants_[static_cast<std::size_t>(first)];
    }
    int first_sector(int path = 0) const {
        if (path < 0 || static_cast<std::size_t>(path) >= first_sector_.size()) {
            LDPC_THROW("sector: pass-plan path index out of range");
        }
        return first_sector_[static_cast<std::size_t>(path)];
    }
    // -1 covers every ambiguous case, including a silent logical parent or
    // logical rows split between sectors.
    int inferred_sector() const noexcept { return inferred_sector_; }
    // proof = logical_sector: the sector the algebraic test certifies; -1 under proof = syndrome.
    int proof_sector() const noexcept { return proof_sector_; }
    int checkpoint_count(int path = 0) const {
        (void)first_sector(path);
        return explicit_checkpoints_.empty() ? checkpoints_ : explicit_checkpoints_[static_cast<std::size_t>(path)];
    }
    std::uint64_t iterations_per_sector(int path, int sector) const {
        if (sector < 0 || sector > 1) LDPC_THROW("sector: pass-plan sector index out of range");
        const int first = first_sector(path);
        if (!explicit_budgets_.empty()) return explicit_budgets_[static_cast<std::size_t>(path)][static_cast<std::size_t>(sector)];
        return budgets_[static_cast<std::size_t>(first)][static_cast<std::size_t>(sector)];
    }

private:
    SectorIntervisitRepair intervisit_repair_ = SectorIntervisitRepair::Off;

public:
    // O_o = L_o A_s precisely when its membership bit is constant throughout
    // every canonical equal-projection class and zero outside that sector.
    // Singleton execution columns must not make logical support tautological:
    // reconstruct these classes for Parent decomposition, without copying
    // detector supports, so changing decomposition cannot flip direction.
    // This algebraic test needs no circuit-specific interpretation of X/Z.
    // Sparse touched groups avoid an O(observables * groups) clear.
    struct LogicalSupport {
        bool nonempty = false;          // some observable has a parent
        bool sector[2] = {true, true};  // every observable factors through that sector
        // The one supporting sector, or -1 (none, both, or no logical parent).
        int inferred() const noexcept { return nonempty && sector[0] != sector[1] ? (sector[1] ? 1 : 0) : -1; }
    };
    static LogicalSupport logical_support(const SectorModel& model) {
        if (model.logical_sector() != -1) {  // a window takes its enclosing model's support
            LogicalSupport result;
            result.nonempty = true;
            if (model.logical_sector() >= 0) result.sector[1 - model.logical_sector()] = false;
            else result.sector[0] = result.sector[1] = false;  // -2: the enclosing model is split
            return result;
        }
        return algebraic_support(model);
    }
    // `only`: the support of that observable alone (-1: of every observable together).
    static LogicalSupport algebraic_support(const SectorModel& model, int only = -1) {
        LogicalSupport result;
        const int first = only < 0 ? 0 : only, last = only < 0 ? model.observable_count() : only + 1;
        bool* supported = result.sector;
        bool& nonempty = result.nonempty;
        for (int s = 0; s < 2; ++s) {
            const SectorGraph& graph = model.sector(s);
            std::vector<int> group_class(static_cast<std::size_t>(graph.columns));
            std::vector<int> class_size;
            class_size.reserve(static_cast<std::size_t>(graph.columns));
            if (model.decomposition() == SectorDecomposition::Compact) {
                for (int group = 0; group < graph.columns; ++group) {
                    const std::size_t g = static_cast<std::size_t>(group);
                    group_class[g] = group;
                    class_size.push_back(graph.group_parent_ptr[g + 1] - graph.group_parent_ptr[g]);
                }
            } else {
                struct SupportLess {
                    bool operator()(std::span<const int> lhs, std::span<const int> rhs) const noexcept {
                        return std::lexicographical_compare(lhs.begin(), lhs.end(), rhs.begin(), rhs.end());
                    }
                };
                std::map<std::span<const int>, int, SupportLess> classes;
                for (int group = 0; group < graph.columns; ++group) {
                    const std::size_t g = static_cast<std::size_t>(group);
                    const int begin = graph.csc_ptr[g], end = graph.csc_ptr[g + 1];
                    const std::span<const int> support(graph.csc_row.data() + begin,
                                                      static_cast<std::size_t>(end - begin));
                    const auto [it, inserted] = classes.try_emplace(support, static_cast<int>(class_size.size()));
                    if (inserted) class_size.push_back(0);
                    group_class[g] = it->second;
                    class_size[static_cast<std::size_t>(it->second)] +=
                        graph.group_parent_ptr[g + 1] - graph.group_parent_ptr[g];
                }
            }
            std::vector<int> counts(class_size.size(), 0);
            std::vector<int> touched;
            touched.reserve(class_size.size());
            const auto& groups = model.group_of(s);
            for (int observable = first; observable < last && supported[s]; ++observable) {
                const int begin = model.obs_parent_ptr()[static_cast<std::size_t>(observable)];
                const int end = model.obs_parent_ptr()[static_cast<std::size_t>(observable) + 1];
                nonempty |= begin != end;
                touched.clear();
                for (int edge = begin; edge < end; ++edge) {
                    const int parent = model.obs_parent_ind()[static_cast<std::size_t>(edge)];
                    const int execution_group = groups[static_cast<std::size_t>(parent)];
                    if (execution_group < 0) { supported[s] = false; break; }
                    const int group = group_class[static_cast<std::size_t>(execution_group)];
                    int& count = counts[static_cast<std::size_t>(group)];
                    if (count++ == 0) touched.push_back(group);
                }
                for (int group : touched) {
                    const std::size_t g = static_cast<std::size_t>(group);
                    if (counts[g] != class_size[g]) {
                        supported[s] = false;
                    }
                    counts[g] = 0;
                }
            }
        }
        return result;
    }
    // Each observable's sector: the first one it factors through, or -1 where it needs both.
    static std::vector<int> observable_sectors(const SectorModel& model) {
        std::vector<int> sectors;
        for (int o = 0; o < model.observable_count(); ++o) {
            const LogicalSupport support = algebraic_support(model, o);
            sectors.push_back(support.sector[0] ? 0 : support.sector[1] ? 1 : -1);
        }
        return sectors;
    }

private:

    std::vector<int> explicit_checkpoints_;
    std::vector<std::vector<Visit>> explicit_visits_;
    std::vector<std::array<std::uint64_t, 2>> explicit_budgets_;
    std::array<std::vector<Visit>, 2> variants_;
    std::array<std::array<std::uint64_t, 2>, 2> budgets_{};
    std::vector<int> first_sector_;
    int inferred_sector_ = -1;
    int proof_sector_ = -1;
    int checkpoints_ = 0;
};

}  // namespace ldpc

#endif  // LDPC_DECODERS_SECTOR_SHARED_SECTOR_PASS_PLAN_HPP
