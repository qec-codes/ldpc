// serial_ensemble_members.tpp
//
// The members of SerialScheduleEnsemble<T>: the two families of orders (full
// permutations and layered), the fingerprints that count distinct ones, and the
// random draw. Included only by serial_schedule_ensemble.hpp, whose symbols it
// uses.
//
// A seed must name the same members on every platform. bounded_random() is
// therefore a rejection draw from mt19937_64 written out here; never replace it
// with a distribution of the standard library, whose output is not specified.
//
// A new family is a generator beside generate_layered_members(), selected by an
// option in serial_ensemble_options.hpp and validated there.

#ifndef LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_MEMBERS_TPP
#define LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_MEMBERS_TPP

namespace ldpc {

namespace ensemble_detail {

// n! saturated at `ceiling`, so a large n never overflows.
inline std::size_t saturating_factorial(int n, std::size_t ceiling) {
    std::size_t value = 1;
    for (int factor = 2; factor <= n; ++factor) {
        if (value > ceiling / static_cast<std::size_t>(factor)) {
            return ceiling;
        }
        value *= static_cast<std::size_t>(factor);
        if (value >= ceiling) {
            return ceiling;
        }
    }
    return value;
}

}  // namespace ensemble_detail

template <typename T>
SerialScheduleFingerprint SerialScheduleEnsemble<T>::fingerprint(
    const SerialEnsembleMember& member) {
    // Two folds of the FNV-1a form with initial values of their own, each ended
    // by a mixing step (shift, multiply, shift). Axis, length, position
    // and value all enter the report-only fingerprint. Duplicate decisions still compare exact descriptors.
    uint64_t low = 1469598103934665603ULL;
    uint64_t high = 1099511628211ULL ^ 0x9e3779b97f4a7c15ULL;
    const auto mix = [](uint64_t& state, uint64_t value, uint64_t prime) {
        for (int byte = 0; byte < 8; ++byte) {
            state ^= (value >> (byte * 8)) & 0xffULL;
            state *= prime;
        }
    };
    const uint64_t axis =
        member.axis == SerialEnsembleAxis::HorizontalChecks ? 0ULL : 1ULL;
    mix(low, axis, 1099511628211ULL);
    mix(high, axis, 0x100000001b3ULL);
    mix(low, member.order.size(), 1099511628211ULL);
    mix(high, member.order.size(), 0x100000001b3ULL);
    for (size_t position = 0; position < member.order.size(); ++position) {
        const uint64_t compiled =
            (static_cast<uint64_t>(position) << 32U) ^
            static_cast<uint32_t>(member.order[position]);
        mix(low, compiled, 1099511628211ULL);
        mix(high, compiled ^ 0xd6e8feb86659fd93ULL, 0x100000001b3ULL);
    }
    low ^= low >> 33U;
    low *= 0xff51afd7ed558ccdULL;
    low ^= low >> 33U;
    high ^= high >> 29U;
    high *= 0xc4ceb9fe1a85ec53ULL;
    high ^= high >> 32U;
    return SerialScheduleFingerprint{low, high};
}

// Member identity is the trace. A member's canonical wave decomposition
// assigns every unit the earliest wave respecting its conflicting
// predecessors; that index is the longest conflicting-predecessor chain,
// invariant under transposing adjacent non-conflicting units, i.e. a function
// of the Mazurkiewicz trace. Two orders with equal wave vectors have the same
// Foata normal form and decode bit-identically under the wave contract.
// Computed without a conflict graph: for a horizontal member the wave of check
// `r` is one past the largest wave on any column it touches (vertical is the
// transpose); O(edge_count) per member.
template <typename T>
uint64_t SerialScheduleEnsemble<T>::schedule_trace_fingerprint(
    const PCM& pcm,
    const SerialEnsembleMember& member,
    std::vector<int>& unit_wave_scratch,
    std::vector<int>& opposite_wave_scratch,
    const axis_layering::AxisLayerPlan* plan) {
    const bool horizontal =
        member.axis == SerialEnsembleAxis::HorizontalChecks;
    const int unit_count = horizontal ? pcm.check_count : pcm.bit_count;
    const int opposite_count = horizontal ? pcm.bit_count : pcm.check_count;

    // Horizontal walks CSR rows directly. Vertical needs the column view; the
    // ensemble's owned PCM keeps a CSC whenever a vertical member exists, and
    // the const generator path builds
    // a local transpose.
    std::vector<int> local_ptr;
    std::vector<int> local_ind;
    const int* ptr = nullptr;
    const int* ind = nullptr;
    const bool csc_usable =
        pcm.has_csc() &&
        pcm.csc_ptr.size() == static_cast<size_t>(pcm.bit_count) + 1 &&
        pcm.csc_ind.size() == static_cast<size_t>(pcm.edge_count);
    if (plan != nullptr && plan->horizontal() == horizontal &&
        plan->unit_count() == unit_count &&
        plan->opposite_count() == opposite_count) {
        // The shared layer plan's own incidence view for this axis. Same
        // arrays, same level pass, same answer: see the declaration.
        ptr = plan->incidence().unit_ptr;
        ind = plan->incidence().unit_ind;
    } else if (horizontal) {
        ptr = pcm.csr_ptr.data();
        ind = pcm.csr_ind.data();
    } else if (csc_usable) {
        // The sizes are checked beside the flag. has_csc() means
        // the complete view, so the two agree; this keeps working on any PCM
        // handed in from C++, whose derived state this function does not own.
        ptr = pcm.csc_ptr.data();
        ind = pcm.csc_ind.data();
    } else {
        axis_layering::build_transpose(pcm, local_ptr, local_ind);
        ptr = local_ptr.data();
        ind = local_ind.data();
    }

    // One level pass, the shared one (utils/axis_layering.hpp): the canonical
    // wave index per unit is exactly what the trace fingerprint hashes and
    // exactly what the node-lane re-linearisation
    // groups by, so it is computed in one place.
    axis_layering::build_schedule_levels(
        ptr, ind, member.order, unit_count, opposite_count,
        unit_wave_scratch, opposite_wave_scratch);

    // The same kind of fold over axis, dimension and the wave vector in unit
    // order, with the same final step.
    uint64_t state = 1469598103934665603ULL;
    const auto mix = [&state](uint64_t value) {
        for (int byte = 0; byte < 8; ++byte) {
            state ^= (value >> (byte * 8)) & 0xffULL;
            state *= 1099511628211ULL;
        }
    };
    mix(horizontal ? 0ULL : 1ULL);
    mix(static_cast<uint64_t>(unit_count));
    for (const int wave : unit_wave_scratch) {
        mix(static_cast<uint64_t>(static_cast<uint32_t>(wave)));
    }
    state ^= state >> 33U;
    state *= 0xff51afd7ed558ccdULL;
    state ^= state >> 33U;
    return state;
}

template <typename T>
void SerialScheduleEnsemble<T>::build_fingerprints() {
    fingerprints_.clear();
    fingerprints_.reserve(members_.size());
    effective_distinct_schedules_ = 0;
    distinct_member_orders_ = 0;
    explicit_duplicate_count_ = 0;
    std::vector<uint64_t> traces;
    traces.reserve(members_.size());
    std::vector<int> unit_wave_scratch;
    std::vector<int> opposite_wave_scratch;
    std::vector<int> prior_unit_wave_scratch;
    std::vector<int> prior_opposite_wave_scratch;
    for (size_t member_id = 0; member_id < members_.size(); ++member_id) {
        fingerprints_.push_back(fingerprint(members_[member_id]));
        bool duplicate = false;
        for (size_t prior = 0; prior < member_id; ++prior) {
            if (members_[prior] == members_[member_id]) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) {
            ++explicit_duplicate_count_;
        } else {
            ++distinct_member_orders_;
        }
        // Identity is the trace. Exact-descriptor duplicates are trace
        // duplicates too, so this subsumes the raw count and is never larger.
        // The axis's shared layer plan is built at most once here and reused
        // by every member on that axis (same view, same level pass).
        const bool horizontal =
            members_[member_id].axis == SerialEnsembleAxis::HorizontalChecks;
        const uint64_t trace = schedule_trace_fingerprint(
            *pcm_, members_[member_id], unit_wave_scratch,
            opposite_wave_scratch,
            layer_plans_.get(*pcm_, horizontal).get());
        // The 64-bit digest is a fast candidate filter. On a
        // digest match, rebuild only that prior member's
        // canonical wave and compare the exact vector plus axis. This keeps
        // the ordinary O(M) setup path and its compact report fingerprints,
        // while making the opt-in construction gate a genuine trace-identity
        // guarantee even under a hash collision.
        bool trace_duplicate = false;
        for (size_t prior = 0; prior < member_id; ++prior) {
            if (traces[prior] != trace ||
                members_[prior].axis != members_[member_id].axis) {
                continue;
            }
            (void)schedule_trace_fingerprint(
                *pcm_, members_[prior], prior_unit_wave_scratch,
                prior_opposite_wave_scratch,
                layer_plans_.get(*pcm_, horizontal).get());
            if (prior_unit_wave_scratch == unit_wave_scratch) {
                trace_duplicate = true;
                break;
            }
        }
        if (!trace_duplicate) {
            ++effective_distinct_schedules_;
        }
        traces.push_back(trace);
    }
}

template <typename T>
uint64_t SerialScheduleEnsemble<T>::bounded_random(
    uint64_t range,
    std::mt19937_64& rng) {
    if (range == 0) {
        LDPC_THROW("bounded random range must be positive");
    }
    // Lemire-style rejection around modulo gives a precisely specified,
    // standard-library-independent bounded draw from mt19937_64.
    const uint64_t threshold = static_cast<uint64_t>(-range) % range;
    for (;;) {
        const uint64_t value = rng();
        if (value >= threshold) {
            return value % range;
        }
    }
}

template <typename T>
void SerialScheduleEnsemble<T>::fisher_yates(
    std::vector<int>& order,
    std::mt19937_64& rng) {
    for (size_t remaining = order.size(); remaining > 1; --remaining) {
        const size_t picked = static_cast<size_t>(
            bounded_random(static_cast<uint64_t>(remaining), rng));
        std::swap(order[remaining - 1], order[picked]);
    }
}

template <typename T>
std::vector<SerialEnsembleMember>
SerialScheduleEnsemble<T>::generate_members(
    const PCM& pcm,
    int member_count,
    uint64_t seed,
    const std::vector<SerialEnsembleAxis>& axes,
    int member_cap) {
    if (member_count < 1 || member_count > member_cap) {
        const std::string message =
            "serial ensemble: ensemble_size must be in [1, " +
            std::to_string(member_cap) + "]";
        LDPC_THROW(message);
    }
    if (!axes.empty() && axes.size() != 1 &&
        axes.size() != static_cast<size_t>(member_count)) {
        LDPC_THROW("axes must contain one entry or one entry per member");
    }
    const auto axis_for = [&](int member_id) {
        if (axes.empty()) {
            return SerialEnsembleAxis::HorizontalChecks;
        }
        if (axes.size() == 1) {
            return axes.front();
        }
        return axes[static_cast<size_t>(member_id)];
    };

    std::mt19937_64 rng(seed);
    std::vector<SerialEnsembleMember> generated;
    generated.reserve(static_cast<size_t>(member_count));
    for (int member_id = 0; member_id < member_count; ++member_id) {
        SerialEnsembleMember candidate;
        candidate.axis = axis_for(member_id);
        if (candidate.axis != SerialEnsembleAxis::HorizontalChecks &&
            candidate.axis != SerialEnsembleAxis::VerticalBits) {
            LDPC_THROW("axes contains an invalid serial ensemble axis");
        }
        const int dimension =
            candidate.axis == SerialEnsembleAxis::HorizontalChecks
                ? pcm.check_count
                : pcm.bit_count;
        candidate.order.resize(static_cast<size_t>(dimension));
        std::iota(candidate.order.begin(), candidate.order.end(), 0);

        if (member_id == 0) {
            generated.push_back(std::move(candidate));
            continue;
        }

        size_t schedules_on_axis = 0;
        for (const auto& prior : generated) {
            schedules_on_axis += prior.axis == candidate.axis ? 1U : 0U;
        }
        // Prove that another distinct schedule exists before rejection
        // sampling.
        const size_t required_capacity = schedules_on_axis + 1U;
        if (ensemble_detail::saturating_factorial(dimension, required_capacity) < required_capacity) {
            LDPC_THROW(
                "unable to generate the requested number of distinct serial schedules");
        }

        // Re-run the seeded unbiased shuffle after a collision. Conditional on
        // not matching a prior descriptor, rejection sampling is uniform over
        // the unused permutations; a lexicographic successor would bias the
        // generated ensemble in the small spaces where collisions are common.
        do {
            std::iota(candidate.order.begin(), candidate.order.end(), 0);
            fisher_yates(candidate.order, rng);
        } while (std::any_of(
            generated.begin(), generated.end(),
            [&](const SerialEnsembleMember& prior) {
                return prior == candidate;
            }));
        generated.push_back(std::move(candidate));
    }
    return generated;
}

namespace layered_detail {

// The layered request's two validity conditions and the plan they guard, in
// one place for layered_layer_count() and generate_layered_members(), so one
// entry point cannot quietly accept a request the other rejects.
//
// Returns the shared layer plan: the plan owns
// the transpose, the colouring the spec names (axis_layering::build_colouring)
// and the layer blocks, so the generator, the
// fingerprint and both tilers read one decomposition of a given (matrix,
// axis) instead of each rebuilding their own.
inline std::shared_ptr<const axis_layering::AxisLayerPlan>
build_validated_plan(const PCM& pcm,
                     SerialEnsembleAxis axis,
                     SerialEnsembleColouringSpec colouring,
                     axis_layering::AxisLayerPlanCache* cache,
                     const std::vector<std::vector<int>>* layers = nullptr) {
    if (axis != SerialEnsembleAxis::HorizontalChecks &&
        axis != SerialEnsembleAxis::VerticalBits) {
        LDPC_THROW("axes contains an invalid serial ensemble axis");
    }
    // The strategy names which colouring, so it is still validated when the
    // caller supplied the partition: a request that names a strategy this
    // build does not have is a mistake worth reporting either way, and the
    // field is recorded in provenance.
    validate_colouring_spec(colouring);
    const bool horizontal = axis == SerialEnsembleAxis::HorizontalChecks;
    // Null means "no partition was supplied"; an empty list means one was and
    // it covers nothing, which the plan's exact-cover rule refuses by name.
    // Collapsing the two here would make `layers=[]` silently mean the
    // colouring.
    if (cache != nullptr) {
        return cache->get(pcm, horizontal, layers, colouring);
    }
    return axis_layering::AxisLayerPlan::build(pcm, horizontal, layers, colouring);
}

}  // namespace layered_detail

template <typename T>
int SerialScheduleEnsemble<T>::layered_layer_count(
    const PCM& pcm,
    SerialEnsembleAxis axis,
    SerialEnsembleColouringSpec colouring,
    const std::vector<std::vector<int>>* layers) {
    const auto plan = layered_detail::build_validated_plan(
        pcm, axis, colouring, nullptr, layers);
    return plan->layer_count();
}

template <typename T>
std::vector<SerialEnsembleMember>
SerialScheduleEnsemble<T>::generate_layered_members(
    const PCM& pcm,
    int member_count,
    uint64_t seed,
    SerialEnsembleAxis axis,
    SerialEnsembleColouringSpec colouring,
    int* out_layer_count,
    const std::vector<std::vector<int>>* layers,
    int member_cap) {
    // The bound and the message of generate_members:
    // the cap belongs to the ensemble, so both ways of
    // making its members refuse in the same words.
    if (member_count < 1 || member_count > member_cap) {
        const std::string message =
            "serial ensemble: ensemble_size must be in [1, " +
            std::to_string(member_cap) + "]";
        LDPC_THROW(message);
    }
    const bool horizontal = axis == SerialEnsembleAxis::HorizontalChecks;
    // One member is one path: Auto resolves as a single decoder's does.
    if (member_count == 1)
        colouring = single_path_colouring(colouring, horizontal, layers != nullptr);
    const auto plan = layered_detail::build_validated_plan(
        pcm, axis, colouring, nullptr, layers);
    const axis_layering::Colouring& built = plan->colouring();
    const int layer_count = static_cast<int>(built.layers.size());
    if (out_layer_count != nullptr) {
        *out_layer_count = layer_count;
    }

    // The diversity ceiling is L!: layered members differ only
    // by layer order. Reported so the caller sees the
    // ceiling before rejection sampling hangs on it.
    const std::size_t capacity = ensemble_detail::saturating_factorial(
        layer_count, static_cast<std::size_t>(member_count));
    if (capacity < static_cast<std::size_t>(member_count)) {
        const std::string message =
            "layered ensemble_size " + std::to_string(member_count) +
            " exceeds the " + std::to_string(capacity) +
            " distinct layer orders available from L = " +
            std::to_string(layer_count) + " layers";
        LDPC_THROW(message);
    }

    const int dimension = horizontal ? pcm.check_count : pcm.bit_count;
    std::mt19937_64 rng(seed);
    std::vector<std::vector<int>> used_layer_orders;
    used_layer_orders.reserve(static_cast<std::size_t>(member_count));
    std::vector<SerialEnsembleMember> generated;
    generated.reserve(static_cast<std::size_t>(member_count));
    std::vector<int> layer_order(static_cast<std::size_t>(layer_count));

    for (int member_id = 0; member_id < member_count; ++member_id) {
        std::iota(layer_order.begin(), layer_order.end(), 0);
        if (member_id > 0) {
            // The only randomised quantity is the layer order. Within-layer
            // positions stay in ascending unit index for every member, because
            // permuting them would produce trace-equivalent clones wearing
            // distinct fingerprints. Rejection sampling matches
            // generate_members: uniform over the unused layer orders.
            do {
                std::iota(layer_order.begin(), layer_order.end(), 0);
                fisher_yates(layer_order, rng);
            } while (std::find(used_layer_orders.begin(),
                               used_layer_orders.end(),
                               layer_order) != used_layer_orders.end());
        }
        used_layer_orders.push_back(layer_order);

        SerialEnsembleMember member;
        member.axis = axis;
        member.order.reserve(static_cast<std::size_t>(dimension));
        for (const int layer : layer_order) {
            const auto& units = built.layers[static_cast<std::size_t>(layer)];
            member.order.insert(member.order.end(), units.begin(), units.end());
        }
        if (member.order.size() != static_cast<std::size_t>(dimension)) {
            LDPC_THROW("layered colouring did not partition the axis");
        }
        generated.push_back(std::move(member));
    }
    return generated;
}

}  // namespace ldpc

#endif  // LDPC_DECODERS_ENSEMBLE_SERIAL_ENSEMBLE_MEMBERS_TPP
