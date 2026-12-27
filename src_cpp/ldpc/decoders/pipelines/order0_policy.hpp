// order0_policy.hpp
//
// The two repair policies of bp_repair_pipeline.hpp: Lsd0Policy over
// LsdDecoder<double> and Osd0Policy over OsdDecoder<double>, from one template.
// Each calls the prevalidated solve of its solver, one serial solve a failed
// shot: on the owner for a single shot, inside the workers for a batch.
//
// The LSD policy alone carries the bounded retention of worker clones, whose
// price the worker pool uses. The driver finds it by `requires`, so the OSD
// policy compiles without it.
//
// Another order-0 solver with the same entries is one more alias.

#ifndef LDPC_DECODERS_PIPELINES_ORDER0_POLICY_HPP
#define LDPC_DECODERS_PIPELINES_ORDER0_POLICY_HPP

#include "../lsd/lsd_decoder.hpp"
#include "../osd/osd_decoder.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <type_traits>
#include <vector>

namespace ldpc::detail {

template <class Solver>
class Order0Policy {
    static constexpr bool kLsd = std::is_same_v<Solver, LsdDecoder<double>>;

public:
    using Options = std::conditional_t<kLsd, LsdOptions<double>, OsdOptions<double>>;
    struct CloneTag {};

    Order0Policy(const PCM& pcm, Options options,
                 const std::vector<double>& channel, bool channel_is_llrs)
        : solver_(pcm, options) {
        // OSD's order-0 setup: the probability priors it is constructed
        // with.
        if constexpr (!kLsd) {
            if (!channel_is_llrs) {
                solver_.set_channel_probs(std::vector<double>(channel.begin(), channel.end()));
            }
        }
        install_refine(refine_weights(channel, channel_is_llrs));
    }
    Order0Policy(const Order0Policy& source, CloneTag)
        : solver_(source.solver_, typename Solver::CloneTag{}) {}

    static constexpr const char* name() noexcept { return kLsd ? "LSD" : "OSD"; }
    static constexpr const char* batch_failure_message() noexcept {
        return kLsd ? "BP+LSD failed to satisfy one or more batch syndromes"
                    : "BP+OSD failed to satisfy one or more batch syndromes";
    }
    const Options& options() const noexcept { return solver_.options(); }
    // The refinement's prior weights (refinement > 0) from the BP stage's
    // channel, as the float pipelines build theirs
    // (MaintainedPipelineCore::refine_weights); null while it is 0.
    // Weighed in double, the type of the integer lane's master prior, on every
    // lane type (BpSimd*Decoder<float> as <double>): never narrowed to the BP
    // stage's T, as an integer lane weighs the channel as given.
    // The driver builds them before BP takes a new channel and installs them
    // after, so a refused update changes neither.
    std::shared_ptr<const std::vector<std::int64_t>> refine_weights(
        const std::vector<double>& channel, bool is_llrs) const {
        if (refine_witnesses() == 0) return nullptr;
        return std::make_shared<const std::vector<std::int64_t>>(
            is_llrs ? channel_detail::fixed_prior_weights_from_llrs<double>(channel)
                    : channel_detail::fixed_prior_weights_from_probs<double>(channel));
    }
    void install_refine(std::shared_ptr<const std::vector<std::int64_t>> weights) {
        if (!weights) return;
        if constexpr (kLsd) {
            solver_.set_refine_priors(std::move(weights),
                                      lsd_detail::refine_pipeline_constants(options().lsd_refine));
        } else {
            solver_.set_osd_refine_priors(std::move(weights));
        }
    }

    void set_logical_observables(const PCM& logical_pcm) {
        solver_.set_logical_observables(logical_pcm, false);
    }
    void clear_logical_observables() { solver_.clear_logical_observables(); }
    bool has_logical_observables() const noexcept {
        return solver_.has_logical_observables();
    }
    int logical_observable_count() const noexcept {
        return solver_.logical_observable_count();
    }
    const std::vector<uint8_t>& solve(SyndromeView syndrome,
                                      std::span<const double> llrs,
                                      bool logical) {
        return logical ? solver_.solve_logical_prevalidated(syndrome, llrs)
                       : solver_.solve_prevalidated(syndrome, llrs);
    }
    bool last_satisfied() const noexcept { return solver_.last_satisfied(); }
    std::size_t retained_bytes() const noexcept { return solver_.retained_bytes(); }
    std::size_t retained_byte_ceiling() const noexcept {
        return solver_.retained_byte_ceiling();
    }

    // LSD only, LsdDecoder's bounded retention: the ceiling a worker clone is
    // priced at once bound, and the call that bounds one (the driver's pool
    // slots; the configured owner keeps its retention).
    std::size_t bounded_retained_byte_ceiling() const noexcept requires kLsd {
        return solver_.bounded_retained_byte_ceiling();
    }
    void bound_retention() noexcept requires kLsd { solver_.bound_retention(); }

private:
    int refine_witnesses() const noexcept {
        if constexpr (kLsd) return static_cast<int>(options().lsd_refine);
        else return options().osd_refine;
    }

    Solver solver_;
};

using Lsd0Policy = Order0Policy<LsdDecoder<double>>;
using Osd0Policy = Order0Policy<OsdDecoder<double>>;

// The driver's capability detection (two `requires` hooks) reaches the LSD
// policy alone.
template <class Policy>
inline constexpr int kLsdOnlyHooks =
    int(requires(Policy& p) { p.bound_retention(); }) +
    int(requires(const Policy& p) { p.bounded_retained_byte_ceiling(); });
static_assert(kLsdOnlyHooks<Lsd0Policy> == 2 && kLsdOnlyHooks<Osd0Policy> == 0);

}  // namespace ldpc::detail

#endif  // LDPC_DECODERS_PIPELINES_ORDER0_POLICY_HPP
