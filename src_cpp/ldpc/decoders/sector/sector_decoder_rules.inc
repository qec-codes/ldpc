// sector_decoder_rules.inc
//
// SectorDecoder<T>'s interface rules: the exact binary-parity (boxplus) rule in
// the phi domain with its hard checks and the quantised visit, and the code
// interface of the integer paths (the node-lane bank, code aggregate and
// publication, the thresholds and the deferred publication).
//
// A fragment of sector_decoder.tpp, included at its own site inside namespace
// ldpc; it is not a self-contained header.

// ---------------------------------------------------------------------------
// exact binary-parity (boxplus) rule
// ---------------------------------------------------------------------------
// The exact rule is evaluated in the phi domain (sector_numerics.hpp): the
// XOR-LLR of a set is sign-product x phi(sum of phis) and every exclusion is
// formed from disjoint prefix/suffix sums, never a subtraction from a total.
// Zeros are counted rather than summed so a zero's exclusion stays finite.
template <typename T>
void SectorDecoder<T>::build_initial_tables() {
    std::vector<double> prefix;
    for (int s = 0; s < 2; ++s) {
        const SectorGraph& g = model_->sector(s);
        const int *const ptr = g.group_parent_ptr.data(), *const ind = g.group_parent_ind.data();
        if (installed_llrs_.empty())
            sector_detail::initial_local_priors<T>(*model_, options_, s, alpha0_[s],
                {excl0_mag_[s], excl0_phi_[s], excl0_wide_llr_[s], excl0_neg_[s], prefix}, float_interface());
        for (int a = 0; a < g.columns && !installed_llrs_.empty(); ++a) {  // the same walks over the touched groups alone
            if (!touched_[s][static_cast<std::size_t>(a)]) continue;
            const double* const llr = model_->llr().data();
            std::uint8_t* const negative = float_interface() ? excl0_neg_[s].data() : nullptr;
            if (options_.interface_rule == SectorInterfaceRule::MinSum)
                sector_detail::prepare_minsum_initial_priors(1, ptr + a, ind, llr, options_.llr_cap,
                    alpha0_[s].data() + a, excl0_mag_[s].data(), negative);
            else
                sector_detail::prepare_exact_initial_priors<T>(1, ptr + a, ind, llr, options_.llr_cap,
                    options_.llr_cap > T(60) ? sector_detail::ExactExclusion::WideLlr : sector_detail::ExactExclusion::Phi,
                    alpha0_[s].data() + a, excl0_phi_[s].data(), excl0_wide_llr_[s].data(), negative, prefix);
        }
        // the exact phi form's cycle-0 coefficient classes, read by the float
        // lanes, and the all-groups layout with the classes over it, which the
        // width-1 all-groups route reads
        if constexpr (std::is_same_v<T, float>) {
            if (excl0_phi_[s].empty()) continue;
            sector_detail::ExclusionClasses<T>& classes = excl0_classes_[s];
            if (installed_llrs_.empty())
                sector_detail::prepare_exclusion_classes(g.columns, ptr, ind, excl0_phi_[s].data(), classes);
            for (int a = 0; a < g.columns && !installed_llrs_.empty(); ++a) {
                if (!touched_[s][static_cast<std::size_t>(a)]) continue;
                std::fill(classes.member.begin() + ptr[a], classes.member.begin() + ptr[a + 1], 0);
                std::fill(classes.end.begin() + ptr[a], classes.end.begin() + ptr[a + 1], 0);
                std::fill(classes.phi.begin() + ptr[a], classes.phi.begin() + ptr[a + 1], T(0));
                sector_detail::classify_exclusion_group(a, ptr[a], ptr[a + 1], ind, excl0_phi_[s].data(), classes);
            }
            exact_lanes_[s] = sector_detail::prepare_exact_group_lanes<T>(g.columns, g.group_parent_ptr.data(),
                g.group_parent_ind.data(), model_->llr().data(), excl0_phi_[s].data(), excl0_neg_[s].data(),
                excl0_classes_[s]);
        }
    }
    cycle0_positive_ = options_.interface_rule == SectorInterfaceRule::Exact &&
                       std::all_of(lambda_t_.begin(), lambda_t_.end(), [](T lambda) { return lambda > T(0); });
    for (int s = 0; s < 2; ++s)
        cycle0_positive_ &= std::none_of(excl0_neg_[s].begin(), excl0_neg_[s].end(), [](std::uint8_t x) { return x != 0U; });
}

template <typename T>
void SectorDecoder<T>::build_integer_initial_priors() {
    for (int s = 0; s < 2; ++s) {
        initial_priors_i16_[s].clear(); initial_headroom_i16_[s].clear(); initial_priors_i8_[s].clear();
    }
    path_prior_index_.assign(static_cast<std::size_t>(options_.paths), 0);
    // One entry per distinct fraction of a format, built from its first path's numerics.
    const auto prepare = [&](SerialEnsembleMessagePrecision precision, const auto& build) {
        std::vector<int> fractions;
        for (std::size_t path = 0; path < path_precisions_.size(); ++path) {
            if (path_precisions_[path] != precision) continue;
            const auto& numeric = path_numerics(path);
            const int fraction = precision == SerialEnsembleMessagePrecision::Int16 ? numeric.q16.frac_bits : numeric.q8.frac_bits;
            const auto found = std::find(fractions.begin(), fractions.end(), fraction);
            path_prior_index_[path] = static_cast<std::size_t>(found - fractions.begin());
            if (found != fractions.end()) continue;
            fractions.push_back(fraction);
            build(numeric, fractions.size() - 1U);
        }
    };
    // One code interface per format, with its all-groups lanes where they run: made once, then written in place.
    const auto set_interface = [&]<typename Q>(auto& interfaces, auto& lanes,
                                               std::vector<sector_detail::CodeClassLanes<Q>>& classes, const auto& q,
                                               std::size_t at) {
        const bool minsum = options_.interface_rule == SectorInterfaceRule::MinSum, made = at < interfaces.size();
        if (made) sector_detail::set_code_priors(*model_, q, minsum, interfaces[at]);
        else interfaces.push_back(sector_detail::make_sector_code_interface(*model_, q, minsum));
        if (!std::is_same_v<T, float> || options_.interface_rule != SectorInterfaceRule::Exact) return;
        const auto& code = interfaces[at];
        if (!made) classes.resize(2U * at + 2U);
        for (int s = 0; s < 2; ++s) {
            const SectorGraph& g = model_->sector(s);
            if (made) {
                sector_detail::set_code_group_lanes(model_->parent_count(), code.lambda.data(), code.excl_phi[s].data(),
                    code.negative[s].data(), code.table, lanes[2U * at + static_cast<std::size_t>(s)]);
                continue;
            }
            // the parents with no group in the other sector, which that sector's publications never write
            std::vector<std::uint8_t> lone(static_cast<std::size_t>(model_->parent_count()));
            for (std::size_t j = 0; j < lone.size(); ++j) lone[j] = model_->group_of(1 - s)[j] < 0;
            lanes.push_back(sector_detail::prepare_code_group_lanes(g.columns, g.group_parent_ptr.data(),
                code.initial_order[s].data(), model_->parent_count(), code.lambda.data(), code.excl_phi[s].data(),
                code.negative[s].data(), code.table, lone.data()));
        }
        // each sector's class form, with the pull index of the other sector's lanes
        for (int s = 0; s < 2; ++s) {
            const SectorGraph& g = model_->sector(s);
            const auto& consumer = lanes[2U * at + static_cast<std::size_t>(1 - s)];
            auto& form = classes[2U * at + static_cast<std::size_t>(s)];
            sector_detail::set_code_class_lanes(g.columns, g.group_parent_ptr.data(), code.initial_order[s].data(),
                model_->parent_count(), code.lambda.data(), code.excl_phi[s].data(), code.negative[s].data(),
                consumer.lanes, form);
        }
    };
    // the interface on each int16 format's codes
    prepare(SerialEnsembleMessagePrecision::Int16, [&](const auto& numeric, std::size_t at) {
        if (sector_int16_codes(options_))
            set_interface(code16_interfaces_, code_lanes16_, code_classes16_, numeric.q16, at);
    });
    prepare(SerialEnsembleMessagePrecision::Int8, [&](const auto& numeric, std::size_t at) {
        set_interface(code_interfaces_, code_lanes_, code_classes_, numeric.q8, at);
    });
    // An integer marginal visit installs its path's own floating marginal (path_alpha0: a hard path keeps the exact
    // rule beside min-sum soft paths) at the path's own scale: one block per format and distinct (fraction, rule
    // table), each int16 block with its headroom (initial_headroom_i16_).
    const auto marginal_blocks = [&](SerialEnsembleMessagePrecision precision, std::vector<std::size_t>& block,
                                     const auto& add) {
        std::vector<std::pair<int, int>> keys;
        block.assign(static_cast<std::size_t>(options_.paths), 0);
        for (int path = 0; path < options_.paths; ++path) {
            if (path_precisions_[static_cast<std::size_t>(path)] != precision) continue;
            const auto& numeric = path_numerics(static_cast<std::size_t>(path));
            const int fraction = precision == SerialEnsembleMessagePrecision::Int16 ? numeric.q16.frac_bits : numeric.q8.frac_bits;
            const std::pair<int, int> key{fraction, path_table_[static_cast<std::size_t>(path)]};
            const auto found = std::find(keys.begin(), keys.end(), key);
            block[static_cast<std::size_t>(path)] = static_cast<std::size_t>(found - keys.begin());
            if (found != keys.end()) continue;
            keys.push_back(key);
            for (int s = 0; s < 2; ++s) add(numeric, s, path_alpha0(path, s));
        }
    };
    marginal_blocks(SerialEnsembleMessagePrecision::Int16, path_i16_marginal_, [&](const auto& numeric, int s, const T* alpha) {
        const auto& q = numeric.q16;
        const std::size_t first = initial_priors_i16_[s].size();
        initial_priors_i16_[s].resize(first + alpha0_[s].size());
        sector_detail::quantize_priors(q, alpha, alpha0_[s].size(), q.storage_cap, initial_priors_i16_[s].data() + first);
        initial_headroom_i16_[s].push_back(static_cast<std::uint8_t>(
            (std::int64_t{model_->local_graph(s).max_col_degree} + 1) * q.cap <= q.storage_cap));
    });
    marginal_blocks(SerialEnsembleMessagePrecision::Int8, path_i8_marginal_, [&](const auto& numeric, int s, const T* alpha) {
        const std::size_t first = initial_priors_i8_[s].size();
        initial_priors_i8_[s].resize(first + alpha0_[s].size());
        sector_detail::quantize_priors(numeric.q8, alpha, alpha0_[s].size(), numeric.q8.storage_cap,
                                       initial_priors_i8_[s].data() + first);
    });
}

template <typename T>
void SectorDecoder<T>::exact_aggregate(Workspace& ws, int s, std::uint32_t lanes) const {
    const SectorGraph& g = model_->sector(s);
    const int W = ws.width;
    const T cap = options_.llr_cap;
    T* alpha = ws.sector[s].new_prior.data();
    const T* m = ws.cavity.data();
    double* mphi = ws.cavity_phi.data();
    const double inf = std::numeric_limits<double>::infinity();
    for (int a = 0; a < g.columns; ++a) {
        const int k0 = g.group_parent_ptr[static_cast<std::size_t>(a)];
        const int k1 = g.group_parent_ptr[static_cast<std::size_t>(a) + 1];
        const std::size_t ao = static_cast<std::size_t>(a) * static_cast<std::size_t>(W);
        T* out = alpha + ao;
        if (k1 - k0 == 1) {
            const T* src = m + static_cast<std::size_t>(g.group_parent_ind[static_cast<std::size_t>(k0)]) * static_cast<std::size_t>(W);
            for (int l = 0; l < W; ++l) out[l] = src[l];
            continue;
        }
        for (int l = 0; l < W; ++l) {
            if (!((lanes >> l) & 1U)) continue;
            // Cache phis once. Exclusions use separate prefix/suffix sums:
            // even double loses strong siblings when subtracting a weak
            // member's phi from a total.
            double S = 0.0;
            std::uint8_t parity = 0;
            int zc = 0;
            int zj = -1;
            for (int k = k0; k < k1; ++k) {
                const int j = g.group_parent_ind[static_cast<std::size_t>(k)];
                const std::size_t o = static_cast<std::size_t>(j) * static_cast<std::size_t>(W) + static_cast<std::size_t>(l);
                const T mv = m[o];
                if (mv == T(0)) {
                    if (++zc == 1) zj = j;
                    mphi[o] = inf;
                } else {
                    const double p = sector_detail::phi_of<double>(std::fabs(static_cast<double>(mv)));
                    mphi[o] = p;
                    S += p;
                    parity ^= mv < T(0) ? 1U : 0U;
                }
            }
            ws.group_parity[ao + static_cast<std::size_t>(l)] = parity;
            ws.group_zero[ao + static_cast<std::size_t>(l)] = zc;
            ws.group_zero_j[ao + static_cast<std::size_t>(l)] = zj;
            if (zc) {
                out[l] = T(0);
            } else {
                const T mag = std::min(static_cast<T>(sector_detail::phi_of<double>(S)), cap);
                out[l] = parity ? -mag : mag;
            }
        }
    }
}

template <typename T>
void SectorDecoder<T>::exact_extrinsic(Workspace& ws, int s, std::uint32_t lanes, bool initial, T* out) const {
    const SectorGraph& g = model_->sector(s);
    const int W = ws.width;
    const T cap = options_.llr_cap;
    const T* E = ws.sector[s].evidence.data();
    if (initial) {
        exact_extrinsic_initial(ws, s, lanes, out);
        return;
    }
    for (int a = 0; a < g.columns; ++a) {
        const int k0 = g.group_parent_ptr[static_cast<std::size_t>(a)];
        const int k1 = g.group_parent_ptr[static_cast<std::size_t>(a) + 1];
        const std::size_t ao = static_cast<std::size_t>(a) * static_cast<std::size_t>(W);
        const T* e = E + ao;
        if (k1 - k0 == 1) {
            T* dst = out + static_cast<std::size_t>(g.group_parent_ind[static_cast<std::size_t>(k0)]) * static_cast<std::size_t>(W);
            for (int l = 0; l < W; ++l) dst[l] = std::clamp(e[l], -cap, cap);
            continue;
        }
        for (int l = 0; l < W; ++l) {
            if (!((lanes >> l) & 1U)) continue;
            const std::size_t slot = ao + static_cast<std::size_t>(l);
            sector_detail::parity_extrinsic(k1 - k0, g.group_parent_ind.data() + k0,
                ws.cavity.data(), ws.cavity_phi.data(), W, l, e[l], cap,
                ws.group_parity[slot], ws.group_zero[slot], ws.group_zero_j[slot],
                ws.exact_prefix.data(), out);
        }
    }
}

// Cycle 0 of either exact math: the boxplus of the evidence with each
// member's prepared exclusion of the other priors, on the lane kernel (under
// the lane exact math's flush-to-zero, which leaves every bit unchanged).
template <typename T>
void SectorDecoder<T>::exact_extrinsic_initial(Workspace& ws, int s, std::uint32_t lanes, T* out,
                                               const LaneVector<int>* listed) const {
    assert(float_interface());
    const SectorGraph& g = model_->sector(s);
    sector_simd::ExactInitialArgs<T> xa;
    xa.columns = g.columns;
    xa.group_parent_ptr = g.group_parent_ptr.data();
    xa.group_parent_ind = g.group_parent_ind.data();
    xa.evidence = ws.sector[s].evidence.data();
    xa.excl_phi = excl0_phi_[s].data();
    xa.excl_neg = excl0_neg_[s].data();
    const sector_detail::ExclusionClasses<T>& classes = excl0_classes_[s];
    if (!classes.count.empty()) {
        xa.class_count = classes.count.data();
        xa.class_member = classes.member.data();
        xa.class_end = classes.end.data();
        xa.class_phi = classes.phi.data();
    }
    set_exact_lanes(ws, s, xa);
    xa.cap = options_.llr_cap;
    xa.active_mask = lanes;
    xa.out = out;
    if (listed) {
        xa.group_list = listed->data();
        xa.group_list_count = static_cast<int>(listed->size());
    }
    xa.flush_subnormals = exact_lane_;
    ws.kernels->exact_extrinsic_initial(xa);
}

// exact_math = Lane: the consuming visit's aggregate and extrinsic on the
// float lane kernels of the workspace's table (sector_kernels.inc). The
// per-group aggregate forms each cavity from `lane_other` and caches the
// member phis and lane masks, in member order, that the extrinsic of the
// same visit reads (the local visit runs between); the width-1 all-groups
// route reads the parent pass's cavity and caches phis in padded member order.
template <typename T>
void SectorDecoder<T>::exact_aggregate_lane(Workspace& ws, int s, std::uint32_t lanes) const {
    const SectorGraph& g = model_->sector(s);
    sector_simd::ExactLaneArgs<T> xa;
    xa.columns = g.columns;
    xa.group_parent_ptr = g.group_parent_ptr.data();
    xa.group_parent_ind = g.group_parent_ind.data();
    xa.lambda = lambda_t_.data();
    xa.other = ws.lane_other;
    xa.member_phi = ws.lane_member_phi.data();
    xa.member_mask = ws.lane_member_mask.data();
    xa.cavity = ws.cavity.data();
    xa.cavity_phi = ws.lane_cavity_phi.data();
    xa.alpha = ws.sector[s].new_prior.data();
    xa.cap = options_.llr_cap;
    xa.active_mask = lanes;
    set_exact_lanes(ws, s, xa);
    if (!ws.lane_cavity_min.empty()) xa.bucket_cavity_min = ws.lane_cavity_min.data();
    ws.kernels->exact_aggregate(xa);
}

template <typename T>
void SectorDecoder<T>::exact_extrinsic_lane(Workspace& ws, int s, std::uint32_t lanes, bool initial, T* out) const {
    if (initial) exact_extrinsic_initial(ws, s, lanes, out);
    else exact_extrinsic_chunks(ws, s, lanes, out, nullptr);
}

template <typename T>
void SectorDecoder<T>::exact_extrinsic_chunks(Workspace& ws, int s, std::uint32_t lanes, T* out,
                                              const LaneVector<int>* chunks) const {
    const SectorGraph& g = model_->sector(s);
    sector_simd::ExactLaneArgs<T> xa;
    xa.columns = g.columns;
    xa.group_parent_ptr = g.group_parent_ptr.data();
    xa.group_parent_ind = g.group_parent_ind.data();
    xa.member_phi = ws.lane_member_phi.data();
    xa.member_mask = ws.lane_member_mask.data();
    xa.cavity = ws.cavity.data();
    xa.cavity_phi = ws.lane_cavity_phi.data();
    xa.evidence = ws.sector[s].evidence.data();
    xa.prefix = ws.lane_prefix.data();
    xa.out = out;
    xa.cap = options_.llr_cap;
    xa.active_mask = lanes;
    set_exact_lanes(ws, s, xa);
    if (chunks) {
        xa.bucket_list = chunks->data();
        xa.bucket_list_count = static_cast<int>(chunks->size());
    }
    ws.kernels->exact_extrinsic(xa);
}

// Direct boxplus fallback for caps outside the SIMD phi approximation's
// range. Bound at construction, so ordinary cap-30 groups retain their
// cached-phi route and perform no additional numerical range checks.
template <typename T>
void SectorDecoder<T>::exact_aggregate_boxplus(Workspace& ws, int s, std::uint32_t lanes) const {
    const SectorGraph& graph = model_->sector(s);
    const std::size_t width = static_cast<std::size_t>(ws.width);
    for (int group = 0; group < graph.columns; ++group) {
        const std::size_t g = static_cast<std::size_t>(group);
        for (int lane = 0; lane < ws.width; ++lane) {
            if (!((lanes >> lane) & 1U)) continue;
            double value = std::numeric_limits<double>::infinity();
            for (int edge = graph.group_parent_ptr[g]; edge < graph.group_parent_ptr[g + 1]; ++edge) {
                const std::size_t parent = static_cast<std::size_t>(graph.group_parent_ind[static_cast<std::size_t>(edge)]);
                value = sector_detail::soft_xor(value, static_cast<double>(ws.cavity[parent * width + static_cast<std::size_t>(lane)]));
            }
            ws.sector[s].new_prior[g * width + static_cast<std::size_t>(lane)] =
                static_cast<T>(std::clamp(value, -static_cast<double>(options_.llr_cap),
                                          static_cast<double>(options_.llr_cap)));
        }
    }
}

template <typename T>
void SectorDecoder<T>::exact_extrinsic_boxplus(Workspace& ws, int s, std::uint32_t lanes,
                                               bool initial, T* output) const {
    assert(float_interface());
    const SectorGraph& graph = model_->sector(s);
    const std::size_t width = static_cast<std::size_t>(ws.width);
    const double cap = static_cast<double>(options_.llr_cap);
    for (int group = 0; group < graph.columns; ++group) {
        const std::size_t g = static_cast<std::size_t>(group);
        const int begin = graph.group_parent_ptr[g], end = graph.group_parent_ptr[g + 1];
        for (int lane = 0; lane < ws.width; ++lane) {
            if (!((lanes >> lane) & 1U)) continue;
            const T evidence = ws.sector[s].evidence[g * width + static_cast<std::size_t>(lane)];
            if (initial) {
                const double ev = std::clamp(static_cast<double>(evidence), -cap, cap);
                for (int edge = begin; edge < end; ++edge) {
                    const std::size_t parent = static_cast<std::size_t>(graph.group_parent_ind[static_cast<std::size_t>(edge)]);
                    output[parent * width + static_cast<std::size_t>(lane)] = static_cast<T>(std::clamp(
                        sector_detail::soft_xor(ev, excl0_wide_llr_[s][parent]), -cap, cap));
                }
            } else {
                sector_detail::parity_extrinsic_boxplus(end - begin, graph.group_parent_ind.data() + begin,
                    ws.cavity.data(), ws.width, lane, evidence, options_.llr_cap,
                    ws.exact_prefix.data(), output);
            }
        }
    }
}

template <typename T>
template <typename Run>
void SectorDecoder<T>::write_hard_bytes(Workspace& ws, int s, const Run& run) const {
    SectorState& st = ws.sector[s];
    const auto call = [&](const auto& kernels, const auto& posterior) {
        sector_simd::HardCheckArgs<typename std::decay_t<decltype(posterior)>::value_type> a;
        a.geo = geometry(model_->local_graph(s));
        a.posterior = posterior.data();
        a.syndrome = st.syndrome_mask.data();
        a.hard = st.hard.data();
        run(kernels, a);
    };
    if (ws.precision == SerialEnsembleMessagePrecision::Int16) call(st.i16.kernels, st.i16.posterior);
    else if (ws.precision == SerialEnsembleMessagePrecision::Int8) call(st.i8.kernels, st.i8.posterior);
    else call(*ws.kernels, st.posterior);
    st.hard_valid = true;
}

template <typename T>
void SectorDecoder<T>::sector_hard_check(Workspace& ws, int s) const {
    SectorState& st = ws.sector[s];
    write_hard_bytes(ws, s, [&](const auto& kernels, auto& args) {
        kernels.hard_check(args);
        st.satisfied = args.satisfied_mask;
    });
    st.satisfied_known = ws.width >= 32 ? ~0U : (1U << ws.width) - 1U;
    ++ws.counters.hard_checks;
}

// Current proof is from BP or an intervisit solver. Before a repaired
// write, all lanes' proof/hard bytes are established, so a subset consumer
// cannot trigger the full-width check and overwrite the solution. A prior
// installation or tile load invalidates hard, proof and attempt masks together.
template <typename T>
void SectorDecoder<T>::invalidate_hard_state(SectorState& st) noexcept {
    st.satisfied_known = 0;
    st.hard_valid = false;
    st.repair_attempted = 0;
}

// A visit whose last executed iteration ended in its own local check (a check
// every `check_interval` iterations, or the check at which every lane retired)
// has established the satisfied set of every lane it traversed: a lane retired
// at an earlier check was satisfied there and never stored to afterwards.
template <typename T>
void SectorDecoder<T>::record_local_check(SectorState& st, int width, int check_interval,
                                          int iterations_executed, std::uint32_t satisfied_mask,
                                          std::uint32_t lanes) noexcept {
    if (check_interval <= 0 || iterations_executed <= 0 || iterations_executed % check_interval != 0) return;
    const std::uint32_t all = width >= 32 ? ~0U : (1U << width) - 1U;
    st.satisfied = satisfied_mask & lanes & all;
    st.satisfied_known = lanes & all;
}

template <typename T>
void SectorDecoder<T>::ensure_satisfied(Workspace& ws, int s, std::uint32_t lanes) const {
    if (lanes & ~ws.sector[s].satisfied_known) sector_hard_check(ws, s);
}

template <typename T>
void SectorDecoder<T>::ensure_hard_bytes(Workspace& ws, int s) const {
    if (ws.sector[s].hard_valid) return;
    write_hard_bytes(ws, s, [](const auto& kernels, auto& args) { kernels.export_hard(args); });
}

template <typename T>
template <typename Q>
void SectorDecoder<T>::quantized_visit(Workspace& ws, int path, int s,
    bool warm, bool initial, int iterations, std::uint32_t lanes, IntegerState<Q>& state, int installed) const {
    const auto& g = model_->local_graph(s);
    auto& st = ws.sector[s];
    const auto& q = state.quantization;
    const std::size_t own = order_index(path, s);
    const SectorAxis axis = sector_path_axis(options_, path, s);
    const bool horizontal = axis == SectorAxis::Horizontal;
    int node = -1;
    bool node_avx2 = false;
    if constexpr (std::is_same_v<Q, std::int16_t>) {
        // The node lane's bounds are the int16 rails: admitted at the full
        // storage cap only, on the object the visit's own table permits.
        // A visit the arrival team's tickets can cut (it polls the team's settled test) keeps the row lanes; without
        // correction_limit there are no tickets and the cutoff is inert.
        const bool tickets = options_.arrival_cutoff && options_.correction_limit > 0;
        if (horizontal && ws.width == 1 && !ws.node_c2b.empty() && !ws.posterior32.empty() &&
            q.storage_cap == std::numeric_limits<std::int16_t>::max() && !(tickets && ws.visit_stop)) {
            const bool avx512 = state.kernels.isa == runtime::CpuSimdBackend::Avx512 &&
                                ensemble_simd::horizontal_node_lane_i16_avx512_usable();
#if defined(__aarch64__)
            // The NEON object's eight-lane layouts (build_node_lane_bank) run on the NEON tables only.
            if (state.kernels.isa == runtime::CpuSimdBackend::Neon &&
                ensemble_simd::horizontal_node_lane_i16_neon_usable())
                node = node_layout_of_order_[own];
#endif
            if (avx512 || ensemble_simd::horizontal_node_lane_i16_avx2_usable())
                node = node_layout_of_order_[own];
            node_avx2 = !avx512;
        }
        // A warm visit preserves messages across a change of order.
        // A cold visit starts with zero input in the new order.
        if (state.message_layout != node) {
            if (warm) reorder_messages(state, node, ws.node_c2b.data(), g.edge_count);
            else state.message_layout = node;
        }
    }
    const int* message_edges = g.csc_edge.data();
    int message_extent = g.edge_count;
    if constexpr (std::is_same_v<Q, std::int16_t>) {
        if (state.message_layout >= 0) {
            const auto& layout = node_layouts_[static_cast<std::size_t>(state.message_layout)];
            message_edges = message_csc(state.message_layout, g);
            message_extent = layout.slot_count * layout.width;
        }
    }
    sector_detail::MarginalTable::Slot slot;
    const std::uint64_t* packed_columns = nullptr;
    std::uint64_t packed_syndrome = 0;
    if constexpr (std::is_same_v<Q, std::int16_t>) {
        if (ws.marginals && horizontal && node < 0 && lanes == 1 && !ws.pass_stop && iterations > 0) {
            packed_columns = ws.marginals[s].columns();
            packed_syndrome = sector_detail::MarginalTable::pack(st.syndrome_bytes.data(), g.rows);
            if (initial && !warm) slot = ws.marginals[s].find(packed_syndrome, path, iterations);
        }
    }
    const bool reuse = slot.ready();
    bool messages_zero = false;
    // A cold visit from the path's initial codes on a layout with reads starts from their numbered row.
    const Q* numbered_prior = nullptr;
    if constexpr (std::is_same_v<Q, std::int16_t>)
        if (initial && !warm && iterations > 0 && node >= 0 && !node_priors_[static_cast<std::size_t>(node)].empty())
            numbered_prior = node_priors_[static_cast<std::size_t>(node)].data();
    if (!reuse) {
        // A cold install clears the messages its first iteration reads.
        // A warm install folds in CSC order with per-edge saturation.
        // The `installed` leading columns are the aggregate's already (every
        // column under an int16 hard path's delta, hard_reweight_prior)
        const std::size_t skip = static_cast<std::size_t>(installed) * static_cast<std::size_t>(ws.width);
        sector_simd::QuantizedInstallArgs<Q, T> ia;
        ia.columns = numbered_prior ? 0 : g.columns - installed;
        // The initial node iteration supplies zero for each old message and
        // writes every active slot before any check or warm visit.
        ia.edges = !warm && node >= 0 && iterations > 0 ? 0 : message_extent;
        ia.posterior = state.posterior.data() + skip;
        ia.messages = state.messages.data();
        ia.new_prior = initial || installed ? nullptr : st.new_prior.data();
        ia.initial_prior = initial ? state.initial_prior : nullptr;
        if (!ws.hard && (std::is_same_v<Q, std::int8_t> || ws.code16))
            ia.code_prior = state.code_alpha.data() + skip;
        ia.csc_ptr = g.csc_ptr.data() + installed;
        ia.csc_edge = message_edges;
        ia.quantization = &q;
        ia.warm = warm;
        // A cold install ahead of the multi-lane pair iteration in an order naming every row leaves the messages
        // unwritten: the visit's first iteration reads them as zero and writes every one (LocalVisitArgs::messages_zero).
        // At width 1 the same holds for the row-lane word iteration (iteration_words, which binds as the pair visit there).
        // (The node-lane visit's cold install already writes no message: its initial round stands for them.)
        if constexpr (std::is_same_v<Q, std::int16_t>) {
            ia.defer_message_zero = !warm && horizontal && node < 0 && iterations > 0 &&
                                    state.kernels.local_visit_h_minsum != nullptr &&
                                    state.kernels.local_visit_h_minsum ==
                                        sector_simd::select_sector_pair_visit_i16(state.kernels) &&
                                    order_full_[own] != 0U;
        }
        // An int16 code path's warm consuming visit after an install from the path's initial codes, under their
        // headroom: the posterior is those codes plus the stored messages exactly, so adding the change of prior
        // gives the CSC refold's codes.
        if constexpr (std::is_same_v<Q, std::int16_t>) {
            if (warm && !initial && ws.code16 && state.prior_headroom &&
                state.installed_prior != nullptr && state.installed_prior == state.initial_prior) {
                if (state.initial_aggregate) ia.columns = 0;  // every prior delta is zero
                else ia.previous_prior = state.initial_prior;
            }
        }
        if (ia.columns > 0 || (!warm && !numbered_prior)) {  // a warm install of no column changes nothing
            if constexpr (std::is_same_v<T, float>) state.kernels.install_quantized_f32(ia);
            else state.kernels.install_quantized_f64(ia);
        }
        messages_zero = ia.defer_message_zero;
    }
    state.installed_prior = initial || (ws.code16 && state.initial_aggregate) ? state.initial_prior : nullptr;
    sector_simd::LocalVisitArgs<Q> va;
    va.geo = geometry(g);
    va.geo.packed_columns = packed_columns; va.geo.packed_syndrome = packed_syndrome;
    va.tile.posterior = state.posterior.data(); va.tile.messages = state.messages.data();
    va.tile.syndrome = st.syndrome_mask.data();
    va.tile.syndrome_bytes = st.syndrome_bytes.empty() ? nullptr : st.syndrome_bytes.data();
    va.tile.posterior32 = ws.posterior32.empty() ? nullptr : ws.posterior32.data();
    va.tile.row_stash = ws.row_stash.empty() ? nullptr : ws.row_stash.data();
    va.tf.cap = q.cap; va.tf.offset = q.offset; va.tf.clamp = q.clamp;
    va.tf.normalization_q15 = q.normalization_q15; va.tf.storage_cap = q.storage_cap;
    va.tf.default_transform = q.offset == 0 && q.clamp == 0 && q.normalization_q15 == 0;
    va.order = orders_[own].data(); va.iterations = iterations; va.check_interval = options_.local_check_interval;
    va.active_mask = lanes;
    va.stop = slot ? nullptr : ws.visit_stop;  // a visit the marginal table keeps runs whole
    va.stop_context = ws.visit_stop_context;
    if constexpr (std::is_same_v<Q, std::int16_t>) {
        if (ws.width == 1 && !row_links_.empty() && !row_links_[own].empty())
            va.posterior_links = row_links_[own].data();
    }
    // The row body of this axis (the node lanes above are horizontal only).
    const auto visit_kernel = horizontal ? state.kernels.local_visit_h_minsum
        : axis == SectorAxis::Flooding ? state.kernels.local_visit_f_minsum : state.kernels.local_visit_v_minsum;
    if constexpr (std::is_same_v<Q, std::int16_t>) va.scratch = ws.scratch16.data();
    else va.scratch = ws.scratch8.data();
    va.messages_zero = messages_zero;
    // A new prior generation: the visit's own round-minimum plane of codes, folded at each completed iteration.
    if (options_.llr_history == LlrHistoryMode::RoundMinimum) {
        st.history_rounds = 0;
        va.history = state.history.data();
        // (a visit whose result the marginal table keeps leaves the plane whole: the slot copies it)
        va.defer_history_copy = !slot;
    }
    va.numbered_prior = numbered_prior;
#ifndef NDEBUG
    // The pair iteration's invariant at the one point every producer's messages reach an iteration.
    if constexpr (std::is_same_v<Q, std::int16_t>) {
        if (!reuse && node < 0 && horizontal && !messages_zero &&
            state.kernels.local_visit_h_minsum == sector_simd::select_sector_pair_visit_i16(state.kernels)) {
            const int bound = i16_message_bound();
            for (const Q m : state.messages) assert(m >= -bound && m <= bound);
        }
    }
#endif
#ifdef LDPC_SECTOR_TRACE_TESTING
    ensure_code_rows(ws);  // the trace reads the other sector's publication in parent order
    sector_detail::HardReweightAccess::visit(*this, ws, path, s, va, [&](auto& args) {
        if constexpr (std::is_same_v<Q, std::int16_t>) {
            if (node >= 0) node_lane_visit(args, ws, state.kernels, node, node_avx2, !warm);
        }
        if (node < 0) visit_kernel(args);
    });
#else
    if constexpr (std::is_same_v<Q, std::int16_t>) {
        if (reuse) {
            slot.restore(va);
            ws.counters.reused_iterations += va.active_lane_iterations;
            ws.counters.reused_edge_iterations += va.active_lane_iterations * static_cast<std::uint64_t>(g.edge_count);
        } else if (node >= 0) {
            node_lane_visit(va, ws, state.kernels, node, node_avx2, !warm);
        } else {
            visit_kernel(va);
            if (slot) slot.save(va);
        }
    } else {
        visit_kernel(va);
    }
#endif
    state.history_on_posterior = va.history_on_posterior;
    state.history_number = va.history_number;
    // The kernels test the settled flag inside an iteration and between iterations; once more after the last one, so a
    // path settled during it skips the export too.
    if (!va.stopped && va.stop && va.stop(va.stop_context)) va.stopped = true;
    // A settled team path abandons the visit: nothing reads its state, so neither the check nor the export runs.
    if (va.stopped) {
        ws.visit_stopped = true;
        return;
    }
    record_local_check(st, ws.width, va.check_interval, va.iterations_executed, va.satisfied_mask, lanes);
    if (options_.llr_history == LlrHistoryMode::RoundMinimum) st.history_rounds = va.iterations_executed;
#ifdef LDPC_SECTOR_TRACE_TESTING
    sector_detail::HardReweightAccess::complete_visit(*this, ws, path, s);
#endif
    ++ws.counters.local_visits;
    ws.counters.iterations_executed += static_cast<std::uint64_t>(va.iterations_executed);
    ws.counters.active_lane_iterations += va.active_lane_iterations;
    ws.counters.local_edge_iterations += static_cast<std::uint64_t>(g.edge_count) * static_cast<std::uint64_t>(va.iterations_executed);
    if (ws.hard) {
        // A hard visit publishes nothing, so nothing reads its evidence; an
        // integer posterior lies within its rails, so there is nothing to validate.
    } else if (std::is_same_v<Q, std::int8_t> || ws.code16) {
        // the code interface's evidence: the code sum (int64 where int32 could wrap), saturated at C
        sector_simd::CodeEvidenceArgs<Q> ea;
        ea.columns = model_->sector(s).columns;
        ea.messages = state.messages.data();
        ea.csc_ptr = g.csc_ptr.data();
        ea.csc_edge = message_edges;
        ea.evidence = state.code_evidence.data();
        ea.cap = q.cap;
        // An int16 code path under its headroom proof reaches no rail, so its posterior is exactly the installed
        // prior (the initial codes, or the aggregate's) plus the stored messages, whatever their order.
        if constexpr (std::is_same_v<Q, std::int16_t>) {
            if (ws.code16 && state.prior_headroom) {
                ea.posterior = state.posterior.data();
                ea.prior = initial ? state.initial_prior : state.code_alpha.data();
                ea.prior_lanes = !initial;
            }
        }
        state.kernels.export_codes(ea);
    } else {
        // evidence in physical units: the CSC sum of the dequantised messages
        // (Kernels<Q>, lane-wide; one scaling of the int32 code sum where
        // that is exact), without integer saturation
        sector_simd::DequantizedEvidenceArgs<Q, T> ea;
        ea.columns = model_->sector(s).columns;
        ea.messages = state.messages.data();
        ea.csc_ptr = g.csc_ptr.data();
        ea.csc_edge = message_edges;
        ea.scale = static_cast<T>(q.dequant_scale);
        ea.evidence = st.evidence.data();
        ea.integer_sum = state.integer_evidence;
        if constexpr (std::is_same_v<T, float>) state.kernels.export_dequantized_f32(ea);
        else state.kernels.export_dequantized_f64(ea);
    }
}

// ---------------------------------------------------------------------------
// the code interface (sector_phi_table.hpp): cavities, aggregate, evidence,
// publication and beliefs are codes of the path's local format (an int8
// path, or an int16 path under sector_int16_codes)
// ---------------------------------------------------------------------------

// The int16 node-lane visit. A horizontal int16 path at width 1 visits its
// order's rows through the BP node-lane object (bp/cpu/simd/node_lane_layout.hpp):
// sixteen (eight on NEON) column-disjoint rows of one dependency wave per
// register. Its arithmetic is the sector rule (sector_quantization.hpp)
// under these bindings, so the visit's messages, posterior, stop and counters
// are the row-lane visit's byte for byte (a settled team path leaves this
// visit at its next tile where the row lanes leave within sixteen rows;
// neither is read):
//   incoming  sat(P - R) at the int16 rail (the node lane's fp_symmetric
//             subtraction; admitted only where storage_cap is that rail);
//   magnitude offset (floored at zero), the Q15 normalisation, then the clamp
//             and the family cap as one outgoing clamp min(clamp, cap);
//   minima    by value, so the slot that holds min1 receives min2, as the row
//             lanes' equality blend does (equal minima give equal messages);
//   update    one widened P + new - old saturated at the rail.
// Rows of a wave share no column, so the wave order is the serial order's
// result exactly. Rows repeating a column are declined at construction; under
// the arrival cutoff a visit on the path team, whose tickets race, keeps the
// row lanes (quantized_visit), while the tiled route (a batch, or one shot on
// one worker) admits in path order and takes the layouts. A path's messages stay in its layout's
// slot order between visits (IntegerState::message_layout): install and export
// read them through the layout's CSC slot map, and a change of order re-stores
// them once.
template <typename T>
void SectorDecoder<T>::build_node_lane_bank() {
    node_layout_of_order_.assign(orders_.size(), -1);
    const int width = static_cast<int>(ensemble_simd::horizontal_node_lane_i16_vector_width());
#if defined(__aarch64__)
    if ((width != static_cast<int>(ensemble_simd::kHorizontalVectorWidthAvx512) &&
         width != static_cast<int>(ensemble_simd::kHorizontalVectorWidthNeonI16)) ||
#else
    if (width != static_cast<int>(ensemble_simd::kHorizontalVectorWidthAvx512) ||
#endif
        !ensemble_simd::horizontal_node_lane_i16_compiled() ||
        !ensemble_simd::horizontal_node_lane_i16_runtime_available())
        return;
    bool admitted[2] = {false, false}, short_rows[2] = {false, false};
    for (int s = 0; s < 2; ++s) {
        const SectorGraph& g = model_->local_graph(s);
        bool ok = g.rows > 0 && g.columns > 0;
        std::vector<int> stamp(static_cast<std::size_t>(g.columns), -1);
        for (int r = 0; ok && r < g.rows; ++r) {
            short_rows[s] |= g.csr_ptr[static_cast<std::size_t>(r) + 1] - g.csr_ptr[static_cast<std::size_t>(r)] < 2;
            for (int e = g.csr_ptr[static_cast<std::size_t>(r)]; ok && e < g.csr_ptr[static_cast<std::size_t>(r) + 1]; ++e) {
                int& seen = stamp[static_cast<std::size_t>(g.csr_ind[static_cast<std::size_t>(e)])];
                ok = seen != r;
                seen = r;
            }
        }
        admitted[s] = ok;
    }
    // The node lanes read by register (NodeLaneReads), the edge rows by link on the x86 objects.
    using Reads = ensemble_simd::detail::NodeLaneReads;
#if defined(__aarch64__)
    const bool node_reads = sector_int16_codes(options_) && node_lane_round_row() &&
                            ensemble_simd::horizontal_node_lane_i16_neon_usable();
    const bool row_links = false;
    const auto registers = Reads::kNeon;
#else
    const bool avx2 = single_kernels_.isa == runtime::CpuSimdBackend::Avx2;
    const bool node_reads = sector_int16_codes(options_) &&
                            (avx2 ? ensemble_simd::horizontal_node_lane_i16_avx2_usable()
                                  : single_kernels_.isa == runtime::CpuSimdBackend::Avx512 &&
                                        ensemble_simd::horizontal_node_lane_i16_avx512_usable());
    const bool row_links = node_reads;
    const auto registers = avx2 ? Reads::kAvx2 : Reads::kAvx512;
#endif
    // A slot costs less beside the edge row where it reads whole registers, and pays up to 5 lanes an edge, but not where
    // both sectors are small enough for the edge row's table of first visits (MarginalTable).
    const bool tabled = std::max(model_->local_graph(0).rows, model_->local_graph(1).rows) <= sector_detail::MarginalTable::row_limit;
    // The rows of a tile in each sector, which the reads of its first order decide; 0 before it.
    int tile_rows[2] = {0, 0};
    for (std::size_t i = 0; i < orders_.size(); ++i) {
        const int s = static_cast<int>(i % 2U);
        const int path = static_cast<int>(i / 2U);
        const SectorGraph& g = model_->local_graph(s);
        if (!admitted[s] || path_precisions_[static_cast<std::size_t>(path)] != SerialEnsembleMessagePrecision::Int16 ||
            sector_path_axis(options_, path, s) != SectorAxis::Horizontal ||
            orders_[i].size() != static_cast<std::size_t>(g.rows))
            continue;
        // A row of one entry sends the largest message. The lanes take the least magnitude of an idle lane in place of
        // the second minimum, which the path's transform must bring to no less.
        const auto& q = path_numerics(static_cast<std::size_t>(path)).q16;
        const auto largest = q.finish_min_sum(0, false, true);
        if (short_rows[s] && q.finish_min_sum(q.storage_cap - largest, false) != largest) continue;
        const bool headroom = initial_headroom_i16_[s][path_i16_marginal_[static_cast<std::size_t>(path)]] != 0U;
        const bool reads = node_reads && headroom, deep = reads && !tabled, wide = reads && tile_rows[s] > width;
        const auto tiles_of = [&](int rows) {
            ensemble_simd::detail::NodeLaneLayout tiles;
            ensemble_simd::detail::build_node_lane_layout(g.rows, g.columns, g.csr_ptr.data(), g.csr_ind.data(),
                                                          orders_[i].data(), rows, tiles);
            return tiles;
        };
        // The sector's edge and CSC maps store padded positions as int. An order outside
        // their range keeps the CSR visit.
        const auto positions_fit = [](const ensemble_simd::detail::NodeLaneLayout& tiles) {
            return ensemble_simd::lane_positions_fit(static_cast<std::size_t>(tiles.slot_count),
                                                     static_cast<std::size_t>(tiles.width));
        };
        auto layout = tiles_of(wide ? 2 * width : width);
        if (!positions_fit(layout)) continue;
        // The ensemble's int16 adoption rule on this order's own geometry.
        ensemble_simd::HorizontalNodeLanePolicyInput policy;
        policy.compiled = true;
        policy.runtime_available = true;
        policy.shot_count = 1;
        policy.member_count = 1;
        policy.check_count = static_cast<std::size_t>(g.rows);
        policy.vector_width = static_cast<std::size_t>(width);
        policy.shape.total_waves = static_cast<std::size_t>(layout.wave_count);
        policy.shape.total_padded_lanes =
            static_cast<std::size_t>(layout.slot_count) * static_cast<std::size_t>(layout.width);
        policy.shape.total_edges = static_cast<std::size_t>(g.edge_count);
        policy.shape.total_units = static_cast<std::size_t>(g.rows);
        std::vector<int> pooled = layout.wave_units;
        ensemble_simd::detail::summarise_wave_units(pooled, policy.shape);
        policy.mean_wave_denominator = 0;
        const std::size_t columns = static_cast<std::size_t>(g.columns);
        policy.padding_ceiling_numerator = deep ? 5U : ensemble_simd::kNodeLaneI16PaddingCeilingNumerator;
        policy.padding_ceiling_denominator = deep ? 1U : ensemble_simd::kNodeLaneI16PaddingCeilingDenominator;
        policy.mean_row_degree_ceiling = ensemble_simd::kNodeLaneI16MeanRowDegreeCeiling;
        const bool nodes = wide || ensemble_simd::horizontal_node_lane_policy(policy).adopt;
        // Each position reads its column's last update. No row or tile
        // contains a repeated column. Untouched columns keep their input.
        const std::size_t extent = nodes ? layout.slot_col.size() : static_cast<std::size_t>(g.edge_count);
        // The CSR edge of each position of the slots.
        std::vector<int> edges;
        if (nodes && reads) {
            const auto by_register = [&](ensemble_simd::detail::NodeLaneLayout& tiles, Reads::Registers most,
                                         std::vector<int>& placed) {
                const bool numbered = g.rows <= bp_detail::kProbeFoldRowsMax &&
                                      columns + 2U * static_cast<std::size_t>(tiles.width) <= (std::size_t{1} << 16);
                return ensemble_simd::detail::build_node_lane_reads(g.columns, g.csr_ptr.data(), g.csr_ind.data(),
                                                                    numbered, most, tiles, placed);
            };
            const std::size_t cost = by_register(layout, wide ? Reads::kAvx512Wide : registers, edges);
            // Tiles of twice as many rows where the reads of the sector's first order cost less in them. A 512-bit
            // register counts eight fifths of a 256-bit one.
            if (registers == Reads::kAvx512 && tile_rows[s] == 0) {
                auto twice = tiles_of(2 * width);
                std::vector<int> placed;
                if (positions_fit(twice) && 8U * by_register(twice, Reads::kAvx512Wide, placed) <= 5U * cost) {
                    layout = std::move(twice);
                    edges = std::move(placed);
                }
            }
            tile_rows[s] = layout.width;
        } else if (!nodes && row_links && headroom && columns + extent <= (std::size_t{1} << 16)) {
            if (row_links_.empty()) row_links_.resize(orders_.size());
            auto& links = row_links_[i];
            links.resize(extent + columns + kSpareRowLinks);
            auto* const last = links.data() + extent;
            for (std::size_t c = 0; c < columns; ++c) last[c] = static_cast<std::uint16_t>(c);
            // Each position reads its column's last update, in the visit's permutation of the checks.
            for (const int row : orders_[i]) {
                const auto r = static_cast<std::size_t>(row);
                for (int edge = g.csr_ptr[r]; edge < g.csr_ptr[r + 1]; ++edge) {
                    const auto e = static_cast<std::size_t>(edge);
                    links[e] = std::exchange(last[g.csr_ind[e]], static_cast<std::uint16_t>(columns + e));
                }
            }
        }
        if (!nodes) continue;
        node_lanes_filled_ &= wide ||
                              policy.shape.total_padded_lanes * ensemble_simd::kNodeLaneI16PaddingCeilingDenominator <=
                                  policy.shape.total_edges * ensemble_simd::kNodeLaneI16PaddingCeilingNumerator;
        const int lanes = layout.width;
        if (edges.empty()) {
            // Slot (tile, j) of a lane holds its row's j-th CSR edge.
            edges.assign(extent, -1);
            for (std::size_t t = 0, w = static_cast<std::size_t>(lanes); t < static_cast<std::size_t>(layout.tile_count); ++t)
                for (std::size_t l = 0; l < w; ++l)
                    for (int j = 0; j < layout.tile_degree[t * w + l]; ++j)
                        edges[static_cast<std::size_t>(layout.tile_slot_begin[t] + j) * w + l] =
                            g.csr_ptr[static_cast<std::size_t>(layout.tile_row[t * w + l])] + j;
        }
        std::vector<int> slot(static_cast<std::size_t>(g.edge_count), -1);
        bool mapped = true;
        for (std::size_t at = 0; mapped && at < edges.size(); ++at) {
            if (edges[at] < 0) continue;
            int& held = slot[static_cast<std::size_t>(edges[at])];
            mapped = held < 0 && layout.slot_col[at] == g.csr_ind[static_cast<std::size_t>(edges[at])];
            held = static_cast<int>(at);
        }
        if (!mapped || std::find(slot.begin(), slot.end(), -1) != slot.end()) continue;
        std::vector<int> csc(g.csc_edge.size());
        for (std::size_t k = 0; k < csc.size(); ++k)
            csc[k] = slot[static_cast<std::size_t>(g.csc_edge[k])];
        node_slot_extent_[s] = std::max(node_slot_extent_[s],
                                        static_cast<std::size_t>(layout.slot_count) * static_cast<std::size_t>(lanes));
        node_layout_of_order_[i] = static_cast<int>(node_layouts_.size());
        // The padded slot map (node_lane_iteration_padded_avx2_i16): an inactive lane reads and writes the spare
        // staged word at g.columns (Workspace::posterior32 holds one past the widest sector).
        std::vector<int> padded;
        if (layout.reads.kinds.empty()) padded = layout.slot_col;
        for (int k = 0; !padded.empty() && k < layout.slot_count; ++k)
            for (int l = 0; l < lanes; ++l)
                if (!((layout.slot_active[static_cast<std::size_t>(k)] >> l) & 1U))
                    padded[static_cast<std::size_t>(k) * static_cast<std::size_t>(lanes) + static_cast<std::size_t>(l)] = g.columns;
        node_slot_col_padded_.push_back(std::move(padded));
        // Each row's tile-syndrome bit (tile * 32 + lane), for the sparse per-shot build; empty (the dense
        // build) where a lane count exceeds 32 or a row sits in two lanes.
        std::vector<int> row_bit(static_cast<std::size_t>(g.rows), -1);
        bool sparse_ok = lanes <= 32;
        for (int t = 0; sparse_ok && t < layout.tile_count; ++t)
            for (int l = 0; l < lanes; ++l) {
                const int row = layout.tile_row[static_cast<std::size_t>(t) * static_cast<std::size_t>(lanes) +
                                                static_cast<std::size_t>(l)];
                if (row < 0) continue;
                if (row >= g.rows || row_bit[static_cast<std::size_t>(row)] >= 0) {
                    sparse_ok = false;
                    break;
                }
                row_bit[static_cast<std::size_t>(row)] = t * 32 + l;
            }
        if (!sparse_ok) row_bit.clear();
        node_row_bit_.push_back(std::move(row_bit));
        node_layouts_.push_back(std::move(layout));
        node_slot_of_edge_.push_back(std::move(slot));
        node_csc_slot_.push_back(std::move(csc));
    }
    set_node_priors();
}

template <typename T>
void SectorDecoder<T>::set_node_priors() {
    node_priors_.resize(node_layouts_.size());
    for (std::size_t i = 0; i < node_layout_of_order_.size(); ++i) {
        if (node_layout_of_order_[i] < 0) continue;
        const auto at = static_cast<std::size_t>(node_layout_of_order_[i]), s = i % 2U;
        const auto& reads = node_layouts_[at].reads;
        if (reads.kinds.empty()) continue;
        const std::int16_t* const codes = initial_priors_i16_[s].data() + path_i16_marginal_[i / 2U] * alpha0_[s].size();
        node_priors_[at].assign(reads.base, std::numeric_limits<std::int16_t>::max());
        for (std::size_t c = 0; c < alpha0_[s].size(); ++c)
            node_priors_[at][c] = codes[reads.column.empty() ? c : reads.column[c]];
    }
}

namespace sector_detail {

// The node-lane visit on a layout with reads, on the staged words `P`. Between iterations the columns have the layout's
// own numbers (NodeLaneReads), and the round minimum keeps them (LocalVisitArgs::history_number); the last iteration of
// the budget returns its posteriors straight to the columns' order. Without numbers every iteration does, and they are
// staged again for the next.
inline void node_lane_visit_reads(sector_simd::LocalVisitArgs<std::int16_t>& a,
                                  const sector_simd::Kernels<std::int16_t>& kernels,
                                  const ensemble_simd::HorizontalBatchInputI16& input,
                                  const ensemble_simd::detail::NodeLaneLayout& layout,
                                  const std::uint32_t* tile_syndrome, std::int16_t* const P,
                                  std::int16_t* const pass_one, bool use_avx2, bool cold) {
    a.history_on_posterior = false;
    const auto& reads = layout.reads;
    const bool numbered = !reads.column.empty();
    const auto columns = static_cast<std::size_t>(a.geo.columns);
    std::int16_t* const posterior = a.tile.posterior;
    if (a.numbered_prior) {
        std::copy_n(a.numbered_prior, reads.base, P);
    } else {
        if (numbered) ensemble_simd::gather_node_lane_words(P, posterior, reads.column.data(), columns, use_avx2);
        else std::copy_n(posterior, columns, P);
        std::fill(P + columns, P + reads.base, std::numeric_limits<std::int16_t>::max());  // what the idle lanes read
    }
    const auto satisfied = [&](const std::int16_t* values, const std::uint16_t* column_at) {
        sector_simd::Geometry g = a.geo;
        g.column_at = column_at;
        return kernels.local_satisfied_i16(g, values, a.tile.syndrome_bytes);
    };
    assert(!a.history || a.defer_history_copy);
    const auto keep_history = [&](int iterations) {
        if (!a.history) return;
        if (iterations == 1) a.history_on_posterior = true;
        else a.history_number = reads.number.data();
    };
    for (int s = 0; sector_simd::next_iteration(s, a.iterations);) {
        const bool last = s == a.iterations, ordered = last || !numbered;
        a.active_lane_iterations += 1;
        ensemble_simd::run_horizontal_node_lane_round_i16_linked(input, layout, tile_syndrome, P, a.tile.messages,
                                                                 pass_one, cold && s == 1, use_avx2,
                                                                 ordered ? posterior : nullptr);
        a.iterations_executed = s;
        if (!last && a.stop && a.stop(a.stop_context)) {
            a.stopped = true;
            return;  // nothing reads an abandoned visit's posterior
        }
        if (a.check_interval > 0 && s % a.check_interval == 0 &&
            satisfied(ordered ? posterior : P, ordered ? nullptr : reads.column.data()))
            a.satisfied_mask = 1U;
        const bool done = last || a.satisfied_mask != 0U;
        if (!numbered) {
            if (done && s == 1) keep_history(s);
            else if (a.history) sector_simd::fold_staged_history(a.history, posterior, a.geo.columns, s == 1);
            if (done) return;
            std::copy_n(posterior, columns, P);
            continue;
        }
        if (done) {
            // The numbered columns still hold the iteration before the last one.
            if (last && a.history && s == 2) std::copy_n(P, columns, a.history);
            if (!last) ensemble_simd::gather_node_lane_words(posterior, P, reads.number.data(), columns, use_avx2);
            keep_history(s);
            return;
        }
        if (a.history && a.iterations > 2) sector_simd::fold_staged_history(a.history, P, a.geo.columns, s == 1);
    }
}

}  // namespace sector_detail

// The row-lane visit (simd/sector_row_lanes.inc, SectorRowLanesInt::visit) with
// its iteration run on the layout's tiles: the same staging, iteration budget, local
// check and counters.
template <typename T>
void SectorDecoder<T>::node_lane_visit(sector_simd::LocalVisitArgs<std::int16_t>& a, Workspace& ws,
                                       const sector_simd::Kernels<std::int16_t>& kernels,
                                       int layout_index, bool use_avx2, bool cold) const {
    a.satisfied_mask = 0;
    a.iterations_executed = 0;
    a.active_lane_iterations = 0;
    const auto& layout = node_layouts_[static_cast<std::size_t>(layout_index)];
    if (!(a.active_mask & 1U)) return;
    const sector_simd::Geometry& g = a.geo;
    std::int16_t* const posterior = a.tile.posterior;
    std::int16_t* const c2b = a.tile.messages;  // already in this layout's slot order
    // The layout's tile syndrome depends on the shot only (load_tile writes the
    // sector syndrome), so it is built at the layout's first visit of the shot.
    const std::size_t stride = ws.node_tile_syndrome.size() / node_layouts_.size();
    std::uint32_t* const tile_syndrome = ws.node_tile_syndrome.data() + static_cast<std::size_t>(layout_index) * stride;
    std::uint64_t& built = ws.node_tile_shot[static_cast<std::size_t>(layout_index)];
    if (built != ws.loaded_shots) {
        built = ws.loaded_shots;
        const std::size_t w = static_cast<std::size_t>(layout.width);
        const std::vector<int>& row_bit = node_row_bit_[static_cast<std::size_t>(layout_index)];
        if (!row_bit.empty()) {
            // sparse: the syndrome's set rows only
            std::fill_n(tile_syndrome, layout.tile_count, 0U);
            for (const int r : set_positions(a.tile.syndrome_bytes, g.rows, ws.candidate))
                if (const int b = row_bit[static_cast<std::size_t>(r)]; b >= 0) tile_syndrome[b >> 5] |= 1U << (b & 31);
        } else
        for (int t = 0; t < layout.tile_count; ++t) {
            std::uint32_t lanes = 0;
            for (std::size_t l = 0; l < w; ++l) {
                const int row = layout.tile_row[static_cast<std::size_t>(t) * w + l];
                if (row >= 0 && (a.tile.syndrome[row] & 1U)) lanes |= 1U << l;
            }
            tile_syndrome[t] = lanes;
        }
    }
    ensemble_simd::HorizontalBatchInputI16 input;
    input.min_sum_offset = a.tf.offset;
    input.min_sum_clamp = a.tf.clamp > 0 && a.tf.clamp < a.tf.cap ? a.tf.clamp : a.tf.cap;
    input.fixed_point.normalization_q15 = a.tf.normalization_q15;
    input.fixed_point.degree_one_magnitude = a.tf.storage_cap;  // its transform is the clamp (build_node_lane_bank)
    input.cutoff = a.stop ? ws.cutoff : nullptr;  // a visit without a test runs whole
    input.cutoff_path = ws.cutoff_path;
    if (!layout.reads.kinds.empty())
        return sector_detail::node_lane_visit_reads(a, kernels, input, layout, tile_syndrome, ws.posterior16.data(),
                                                    ws.node_pass_one.data(), use_avx2, cold);
    // A local bound: the staged stores below may alias the geometry's fields.
    std::int32_t* const P = ws.posterior32.data();
    const int columns = g.columns;
    for (int c = 0; c < columns; ++c) P[c] = posterior[c];
    // The row lanes' local check, on the byte syndrome row (width 1 always has it).
    const auto unsatisfied = [&]() noexcept { return !kernels.local_satisfied_i32(g, P, a.tile.syndrome_bytes); };
#if defined(__aarch64__)
    // Every decoder whose cap admits NEON runs on the row method (node_lane_round_row).
    const bool row_method = node_lane_round_row();
#endif
    a.history_on_posterior = false;
    for (int s = 0; sector_simd::next_iteration(s, a.iterations);) {
        if (a.history_on_posterior) {
            // the first iteration's plane (LocalVisitArgs::defer_history_copy), before this iteration changes P
            sector_simd::fold_staged_history(a.history, P, g.columns, true);
            a.history_on_posterior = false;
        }
        a.active_lane_iterations += 1;
        // The first cold iteration owns message initialisation.
        const bool initial_round = cold && s == 1;
#if defined(__aarch64__)
        if (!row_method || !ensemble_simd::run_horizontal_node_lane_round_i16_neon_row(
                               input, layout, tile_syndrome, P, c2b, ws.node_pass_one.data(), initial_round))
#endif
        // The AVX2 object runs the padded slot map: no inactive slot word is read (install, export and reorder
        // go through the active slots), so the masked lanes may land on the spare staged word.
        if (!use_avx2 ||
            !ensemble_simd::run_horizontal_node_lane_round_i16_padded(
                input, layout, node_slot_col_padded_[static_cast<std::size_t>(layout_index)].data(), tile_syndrome, P,
                c2b, ws.node_pass_one.data(), initial_round))
            ensemble_simd::run_horizontal_node_lane_round_i16(input, layout, tile_syndrome, P, c2b,
                                                              ws.node_pass_one.data(), initial_round, use_avx2);
        a.iterations_executed = s;
        if (a.history) {
            if (s == 1 && a.defer_history_copy) a.history_on_posterior = true;
            else sector_simd::fold_staged_history(a.history, P, g.columns, s == 1);
        }
        if (s < a.iterations && a.stop && a.stop(a.stop_context)) {
            a.stopped = true;
            break;
        }
        if (a.check_interval > 0 && (s % a.check_interval) == 0 && !unsatisfied()) {
            a.satisfied_mask = 1U;
            break;
        }
    }
    if (a.stopped) return;  // nothing reads an abandoned visit's posterior
    int c = 0;
#if defined(__SSE2__)
    // Every staged value is inside the int16 range (the node lane kernels' stores are widened int16 words), so
    // the saturating pack is the truncation.
    for (; c + 8 <= columns; c += 8)
        _mm_storeu_si128(reinterpret_cast<__m128i*>(posterior + c),
                         _mm_packs_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(P + c)),
                                         _mm_loadu_si128(reinterpret_cast<const __m128i*>(P + c + 4))));
#endif
    for (; c < columns; ++c) posterior[c] = static_cast<std::int16_t>(P[c]);
}

template <typename T>
int SectorDecoder<T>::i16_message_bound() const noexcept {
    int bound = 0;
    for (std::size_t p = 0; p < path_precisions_.size(); ++p) {
        if (path_precisions_[p] != SerialEnsembleMessagePrecision::Int16) continue;
        const auto& q = path_numerics(p).q16;
        if (q.storage_cap != std::numeric_limits<std::int16_t>::max()) return -1;
        bound = std::max(bound, static_cast<int>(q.cap));
    }
    return bound;
}

template <typename T>
bool SectorDecoder<T>::pair_iteration_admitted(const SectorGraph& g) const {
    const int bound = i16_message_bound();
    if (bound < 0 || 2 * bound > std::numeric_limits<std::int16_t>::max()) return false;
    std::vector<int> seen(static_cast<std::size_t>(g.columns), -1);
    for (int r = 0; r < g.rows; ++r)
        for (int e = g.csr_ptr[static_cast<std::size_t>(r)]; e < g.csr_ptr[static_cast<std::size_t>(r) + 1]; ++e) {
            int& last = seen[static_cast<std::size_t>(g.csr_ind[static_cast<std::size_t>(e)])];
            if (last == r) return false;
            last = r;
        }
    return true;
}

template <typename T>
void SectorDecoder<T>::reorder_messages(IntegerState<std::int16_t>& state, int layout, std::int16_t* scratch,
                                        int edges) const {
    std::int16_t* const m = state.messages.data();
    if (state.message_layout < 0) {
        std::copy(m, m + edges, scratch);
    } else {
        const int* const from = node_slot_of_edge_[static_cast<std::size_t>(state.message_layout)].data();
        for (int e = 0; e < edges; ++e) scratch[e] = m[from[e]];
    }
    if (layout < 0) {
        std::copy(scratch, scratch + edges, m);
    } else {
        const auto& slots = node_layouts_[static_cast<std::size_t>(layout)];
        const int* const to = node_slot_of_edge_[static_cast<std::size_t>(layout)].data();
        // The idle lanes of a layout with reads take part in the arithmetic: their messages are bounded like the others.
        if (!slots.reads.kinds.empty()) std::fill_n(m, slots.slot_col.size(), std::int16_t{0});
        for (int e = 0; e < edges; ++e) m[to[e]] = scratch[e];
    }
    state.message_layout = layout;
}

// `settled`: as code_publish's. The caller abandons the visit where its settled test holds, so the pass reads the test
// and may leave the aggregate unfinished.
template <typename T>
template <typename Q>
void SectorDecoder<T>::code_aggregate(Workspace& ws, int s, bool install, bool settled) const {
    ws.quiet_sector = -1;
    const SectorGraph& g = model_->sector(s);
    auto& state = code_state<Q>(ws.sector[s]);
    const auto& code = code_interface<Q>(ws);
    // the min-sum rule's warm install of the group columns (the float
    // route's fused install, on the int8 local state)
    sector_simd::InstallArgs<Q> ia;
    if (install) {
        const SectorGraph& local = model_->local_graph(s);
        ia.columns = local.columns;
        ia.edges = local.edge_count;
        ia.posterior = state.posterior.data();
        ia.messages = state.messages.data();
        ia.csc_ptr = local.csc_ptr.data();
        ia.csc_edge = local.csc_edge.data();
        ia.warm = true;
        ia.storage_cap = state.quantization.storage_cap;
    }
    sector_simd::GroupArgs<Q> ga;
    ga.columns = g.columns;
    ga.group_parent_ptr = g.group_parent_ptr.data();
    ga.group_parent_ind = g.group_parent_ind.data();
    ga.cavity = code_cavity<Q>(ws);
    ga.cavity_phi = ws.code_cavity_phi.data();
    ga.group_min = ws.code_group_min.empty() ? nullptr : ws.code_group_min.data();
    ga.lambda = code.lambda.data();
    ga.other = code_state<Q>(ws.sector[1 - s]).code_n.data();
    ga.alpha = state.code_alpha.data();
    ga.cap = state.quantization.cap;
    ga.table = &code.table;
    ga.install = install ? &ia : nullptr;
    ga.parents = model_->parent_count();
    ga.group_word = state.code_word.empty() ? nullptr : state.code_word.data();
    if (settled) {
        ga.stop = ws.visit_stop;
        ga.stop_context = ws.visit_stop_context;
        ga.stop_members = sector_detail::settled_test_members();
    }
    set_code_lanes(ws, s, ga);
    // The other sector's publication in class form: the all-groups aggregate of the same interface reads the
    // class row through its pull index; any other reader takes the row in parent order.
    assert(!code_state<Q>(ws.sector[1 - s]).code_unwritten);
    if (const auto& other = code_state<Q>(ws.sector[1 - s]); other.code_class_of) {
        const auto* classes = code_classes<Q>(ws);
        if (ga.bucket_chunk && classes && other.code_class_of == classes + (1 - s)) {
            ga.pull_row = other.code_class.data();
            ga.bucket_pull = other.code_class_of->pull.data();
        } else {
            ensure_code_row<Q>(ws, 1 - s);
        }
    }
    (options_.interface_rule == SectorInterfaceRule::MinSum ? state.kernels.minsum_aggregate
                                                            : state.kernels.code_aggregate)(ga);
}

template <typename T>
template <typename Q>
const sector_detail::CodeClassLanes<Q>* SectorDecoder<T>::code_classes(const Workspace& ws) const noexcept {
    const auto* const lanes = group_lanes<Q>(ws);
    const auto beside = [&](const auto& all_lanes, const auto& all_classes) -> const sector_detail::CodeClassLanes<Q>* {
        if (lanes == nullptr || ws.width != 1 || ws.code_lane_stage.empty() || all_classes.empty()) return nullptr;
        return all_classes.data() + (lanes - all_lanes.data());
    };
    if constexpr (std::is_same_v<Q, std::int8_t>) return beside(code_lanes_, code_classes_);
    else return beside(code_lanes16_, code_classes16_);
}

template <typename T>
template <typename Q>
void SectorDecoder<T>::ensure_code_row(Workspace& ws, int s) const {
    auto& state = code_state<Q>(ws.sector[s]);
    if (!state.code_class_of) return;
    const sector_detail::CodeClassLanes<Q>& classes = *state.code_class_of;
    state.code_dirty_valid = false;
    sector_simd::GroupArgs<Q> ga;
    ga.out = state.code_n.data();
    ga.class_row = state.code_class.data();
    ga.class_member_count = classes.member_count;
    ga.class_parent = classes.parent.data();
    ga.class_slot = classes.slot.data();
    state.kernels.code_class_expand(ga);
    state.code_class_of = nullptr;
}

template <typename T>
void SectorDecoder<T>::ensure_code_rows(Workspace& ws) const {
    for (int s = 0; s < 2; ++s) {
        ensure_code_row<std::int16_t>(ws, s);
        ensure_code_row<std::int8_t>(ws, s);
    }
}

// `settled`: the caller abandons the path where its settled test holds, so the pass reads the test and may leave
// the publication unfinished (a consuming visit's install, a checkpoint's deferred threshold). Every other
// publication runs whole.
template <typename T>
template <typename Q>
void SectorDecoder<T>::code_publish(Workspace& ws, int s, bool initial, const LaneVector<int>* listed,
                                    bool settled) const {
    const SectorGraph& g = model_->sector(s);
    auto& state = code_state<Q>(ws.sector[s]);
    const auto& code = code_interface<Q>(ws);
    // A full reader (including the independent checkpoint probe) needs
    // every member's cavity, even in groups the sign screen omitted.
    if (!initial && ws.quiet_sector == s) {
        publish_pending(ws, 1 - s);
        code_aggregate<Q>(ws, s, false);
    }
    state.code_dirty_valid = false;  // any writer but the threshold's listed one (which restores it) loses the record
    // A full cycle-0 publication of the deferred route stays in class form: one message per class in the
    // sector's class row, which the consuming aggregate pulls from and ensure_code_row expands for any other
    // reader. Every other publication writes the parent-order row.
    if (const auto* classes = code_classes<Q>(ws); classes && initial && !listed && ws.defer &&
            state.kernels.code_class_initial && !state.code_class.empty()) {
        const sector_detail::CodeClassLanes<Q>& x = classes[s];
        sector_simd::GroupArgs<Q> ca;
        ca.columns = g.columns;
        ca.evidence = state.code_evidence.data();
        ca.table = &code.table;
        ca.bucket_stage = ws.code_lane_stage.data();
        ca.class_slots = x.slots;
        ca.class_inverses = x.inverses;
        ca.class_chunks = x.chunks();
        ca.class_chunk = x.chunk.data();
        ca.class_group = x.group.data();
        ca.class_excl_phi = x.excl_phi.data();
        ca.class_parity = x.parity.data();
        ca.class_zero = x.zero.data();
        ca.class_members = x.members.data();
        ca.class_single = x.single.data();
        ca.class_row = state.code_class.data();
        if (settled) {
            ca.stop = ws.visit_stop;
            ca.stop_context = ws.visit_stop_context;
            ca.stop_members = sector_detail::settled_test_members();
        }
        bool cut = false;
        ca.class_cut = &cut;
        state.kernels.code_class_initial(ca);
        // A pass the settled test cut leaves the class row unfinished: the publication is in neither form (its
        // path is abandoned, and the sector's next writer defines the row).
        state.code_class_of = cut ? nullptr : &x;
        state.code_unwritten = cut;
        return;
    }
    state.code_class_of = nullptr;
    state.code_unwritten = false;
    sector_simd::GroupArgs<Q> ga;
    ga.columns = g.columns;
    ga.group_parent_ptr = g.group_parent_ptr.data();
    ga.group_parent_ind = g.group_parent_ind.data();
    ga.cavity = code_cavity<Q>(ws);
    ga.evidence = state.code_evidence.data();
    ga.out = state.code_n.data();
    ga.cap = state.quantization.cap;
    ga.table = &code.table;
    ga.prefix = ws.code_prefix.data();
    ga.cavity_phi = ws.code_cavity_phi.data();
    ga.excl_mag = code.excl_mag[s].data();
    ga.excl_phi = code.excl_phi[s].data();
    ga.excl_neg = code.negative[s].data();
    ga.parents = model_->parent_count();
    ga.group_word = state.code_word.empty() ? nullptr : state.code_word.data();
    if (settled) {
        ga.stop = ws.visit_stop;
        ga.stop_context = ws.visit_stop_context;
        ga.stop_members = sector_detail::settled_test_members();
    }
    set_code_lanes(ws, s, ga);
    if (listed && (initial || ws.width > 1)) {
        ga.group_list = listed->data();
        ga.group_list_count = static_cast<int>(listed->size());
    } else if (listed) {
        ga.bucket_list = listed->data();
        ga.bucket_list_count = static_cast<int>(listed->size());
    }
    // The multi-lane cycle-0 pass of the exact rule reads its members in the interface's exclusion order.
    if (initial && ws.width > 1 && options_.interface_rule != SectorInterfaceRule::MinSum &&
        code.initial_order[s].size() == g.group_parent_ind.size()) {
        ga.group_parent_ind = code.initial_order[s].data();
        // (and that order's runs of equal exclusions, for a table with the run body)
        if (code.initial_row[s].size() == g.group_parent_ind.size() &&
            code.initial_run_ptr[s].size() == static_cast<std::size_t>(g.columns) + 1U) {
            ga.initial_run_ptr = code.initial_run_ptr[s].data();
            ga.initial_run_phi = code.initial_run_phi[s].data();
            ga.initial_run_inv = code.initial_run_inv[s].data();
            ga.initial_row = code.initial_row[s].data();
        }
    }
    const auto& k = state.kernels;
    (options_.interface_rule == SectorInterfaceRule::MinSum
        ? (initial ? k.minsum_extrinsic_initial : k.minsum_extrinsic)
        : (initial ? k.code_extrinsic_initial : k.code_extrinsic))(ga);
}

template <typename T>
void SectorDecoder<T>::prepare_quiet_exchanges(Workspace& ws, std::size_t shots) {
#ifndef LDPC_SECTOR_TRACE_TESTING
    if (quiet_shots_ < 0) return;
    quiet_shots_ += static_cast<std::int64_t>(shots);
    if (!installed_llrs_.empty() && quiet_shots_ < kQuietShots) return;
    quiet_shots_ = -1;
    if (ws.quiet_change.empty()) return;
    quiet_exchanges_.resize(code_lanes16_.size());
    const std::uint8_t* const quiet[16] = {model_->syndrome_shift().data()};  // no detection event once shifted
    const auto counters = ws.counters;
    for (int path = 0; path < options_.paths; ++path) {
        // The last visit of the path reads the evidence of the visit before it in the other sector.
        const auto& visits = pass_plan_->visits(path);
        if (visits.size() < 2 || visits.back().marginal) continue;
        const int s = 1 - visits.back().sector;
        const auto last = std::find_if(visits.rbegin(), visits.rend(), [s](const auto& visit) { return visit.sector == s; });
        if (last == visits.rend() || !last->marginal || model_->sector(s).columns == 0) continue;
        bind_path(ws, path);
        if (!ws.code16 || !ws.defer) continue;
        auto& exchange = quiet_exchanges_[static_cast<std::size_t>(ws.code_lanes16 - code_lanes16_.data() + s)];
        if (exchange.columns != 0) continue;  // the paths of one interface share the first one's quiet shot
        load_tile(ws, quiet, 1);
        run_sector_visit(ws, path, s, nullptr, false, true, last->iterations, 1U, false);
        exchange = sector_detail::make_quiet_exchange(*model_, s, *ws.code16, ws.sector[s].i16.code_evidence.data());
    }
    ws.counters = counters;
#else
    static_cast<void>(ws), static_cast<void>(shots);  // the trace seams read the dense rows
#endif
}

#ifdef LDPC_SECTOR_SPLIT_TESTING
template <typename T>
void SectorDecoder<T>::quiet_reference(const Workspace& ws, int t, std::vector<int>& alpha, std::vector<int>& belief) const {
    const auto& code = *ws.code16;
    const auto& table = code.table;
    const auto phi = [&](int m) { return static_cast<int>(table.phi[static_cast<std::size_t>(std::abs(m))]); };
    const auto each_group = [&](int s, const auto& take) {
        const SectorGraph& g = model_->sector(s);
        for (int a = 0; a < g.columns; ++a) {
            const auto k0 = static_cast<std::size_t>(g.group_parent_ptr[static_cast<std::size_t>(a)]);
            const auto k1 = static_cast<std::size_t>(g.group_parent_ptr[static_cast<std::size_t>(a) + 1U]);
            take(a, int(ws.sector[s].i16.code_evidence[static_cast<std::size_t>(a)]),
                 std::span<const int>(g.group_parent_ind.data() + k0, k1 - k0));
        }
    };
    belief.assign(code.lambda.begin(), code.lambda.end());
    each_group(1 - t, [&](int, int e, std::span<const int> members) {
        for (const int j : members) {
            const auto at = static_cast<std::size_t>(j);
            belief[at] += sector_detail::first_cycle_message(table, code.excl_phi[1 - t][at], e, members.size() == 1U);
        }
    });
    alpha.clear();
    each_group(t, [&](int, int e, std::span<const int> members) {
        std::vector<int> cavity;
        int sum = 0, zeros = 0, parity = 0;
        for (const int j : members) {
            const int m = cavity.emplace_back(std::clamp(belief[static_cast<std::size_t>(j)], -table.C, table.C));
            sum += phi(m), zeros += m == 0, parity ^= m < 0;
        }
        const bool alone = members.size() == 1U;
        alpha.push_back(alone ? cavity[0] : zeros ? 0 : parity ? -table.inv(sum) : table.inv(sum));
        for (std::size_t k = 0; k < members.size(); ++k) {
            const int m = cavity[k], magnitude = zeros + (e == 0) > (m == 0) ? 0 : table.inv(sum + phi(e) - phi(m));
            belief[static_cast<std::size_t>(members[k])] += alone ? e : (parity ^ (m < 0) ^ (e < 0)) ? -magnitude : magnitude;
        }
    });
}
#endif

template <typename T>
bool SectorDecoder<T>::quiet_aggregate(Workspace& ws, int s) const {
    ws.quiet_sector = -1;
    // A tile of several shots has no rows for it.
    if (quiet_exchanges_.empty() || ws.quiet_change.empty() || !ws.code16 || !ws.defer || !ws.pending_initial[1 - s]) return false;
    const auto& tables = quiet_exchanges_[static_cast<std::size_t>(ws.code_lanes16 - code_lanes16_.data() + 1 - s)];
    if (tables.columns == 0) return false;
    const auto& kernels = ws.sector[s].i16.kernels;
    const sector_detail::SectorPhiTable16& table = ws.code16->table;
    const auto phi = [&](int m) { return static_cast<std::int32_t>(table.phi[static_cast<std::size_t>(std::abs(m))]); };
    const std::int16_t* const evidence = ws.sector[1 - s].i16.code_evidence.data();
    sector_simd::QuietArgs a;
    a.tables = &tables;
    a.table = &table;
    a.evidence = evidence;
    a.change = ws.quiet_change.data();
    a.marks = ws.quiet_marks.data();
    a.marked = ws.quiet_marked.data();
    a.alpha = ws.sector[s].i16.code_alpha.data();
    a.limit = ws.quiet_limit.data();
    a.top = ws.code16->exact_bound - 1;
    a.stop = ws.visit_stop;
    a.stop_context = ws.visit_stop_context;
    a.block = std::clamp(sector_detail::settled_test_members() / 16 * 16, 32, a.block);
    a.last = tables.records;
    if (ws.share && ws.share->path < ws.share->leaders) {
        // Two halves of the records, in pairs of screens. The second goes to rows of its own, which join the first here.
        sector_simd::QuietArgs b = a;
        a.last = b.first = a.last / 128 * 64;
        b.change = ws.quiet_more_change.data();
        b.marks = ws.quiet_more_marks.data();
        b.marked = ws.quiet_more_marked.data();
        ws.share->halves().run(2, ws.share->member, [&](int half, int) {
            sector_simd::QuietArgs mine = half ? b : a;  // the kernel writes to it at every mark: on the member's stack
            kernels.quiet_terms(mine);
            (half ? b : a) = mine;
        });
        a.cut |= b.cut;
        a.more = b.change;
        for (int i = 0; i < b.marked_count; ++i) {
            const std::uint8_t marks = std::exchange(b.marks[b.marked[i]], std::uint8_t{0});
            sector_simd::quiet_mark(a, b.marked[i], marks & 1U, marks & 2U);
        }
    } else {
        kernels.quiet_terms(a);
    }
    ws.quiet_sector = s;
    ws.counters.interface_group_publications += static_cast<std::uint64_t>(model_->sector(1 - s).columns);
    if (a.cut) {  // the caller abandons the visit
        std::fill(ws.quiet_change.begin(), ws.quiet_change.end(), 0);
        if (a.more) std::fill(ws.quiet_more_change.begin(), ws.quiet_more_change.end(), 0);
        for (int i = 0; i < a.marked_count; ++i) ws.quiet_marks[static_cast<std::size_t>(a.marked[i])] = 0U;
        return true;
    }
    // The cavity of a member that has a group for itself.
    const auto cavity = [&](const sector_detail::QuietExchange::Lone& x) -> int {
        const int e = evidence[x.group];
        if (e >= x.low && e <= x.high) return x.quiet;
        return std::min(x.prior + sector_detail::first_cycle_message(table, x.excl, e, x.sent_alone), table.C);
    };
    for (const auto& x : tables.sent) {
        const int m = cavity(x);
        a.change[x.reader] += phi(m) - phi(x.quiet);
        if (m <= 0) sector_simd::quiet_mark(a, x.reader, m < 0, m < 0 ? 0U : 2U);
    }
    a.first = 0;
    a.last = tables.columns;
    kernels.quiet_priors(a);
    // The checkpoint takes every group with a cavity that is not positive: no evidence reaches this limit.
    constexpr auto always = std::numeric_limits<std::int16_t>::max();
    for (const auto& x : tables.read) {
        const int m = cavity(x);
        a.alpha[x.reader] = static_cast<std::int16_t>(m);
        a.limit[x.reader] = m <= 0 ? always : static_cast<std::int16_t>(-std::min(m, a.top));
    }
    for (int i = 0; i < a.marked_count; ++i) {
        const int c = a.marked[i];
        const std::uint8_t marks = std::exchange(a.marks[c], std::uint8_t{0});
        if (marks & 3U) a.alpha[c] = static_cast<std::int16_t>(marks & 2U ? 0 : -a.alpha[c]);
        a.limit[c] = always;
    }
#ifdef LDPC_SECTOR_SPLIT_TESTING
    std::vector<int> want, belief;
    quiet_reference(ws, s, want, belief);
    want.resize(static_cast<std::size_t>(model_->local_graph(s).columns));  // an auxiliary column's prior is 0
    sector_split_seam::quiet_checks[0].fetch_add(1, std::memory_order_relaxed);
    if (!std::equal(want.begin(), want.end(), a.alpha)) sector_split_seam::threshold_mismatches.fetch_add(1, std::memory_order_relaxed);
#endif
    return true;
}

// A publication has two readers: the next consuming visit, which needs all of it, and a checkpoint's threshold,
// which needs only the sign of lambda + n_X + n_Z. So a code path publishes when a consuming visit reads
// (publish_pending), and for a checkpoint only what can hold a negative belief, the other messages left at zero; a
// path that stops at the checkpoint never runs the rest. No message exceeds Inv(Phi[|E|]) (or |E| for a singleton),
// and with every lambda_q positive a group's messages take its evidence's sign unless a cavity is not positive, so:
// after initial visits a parent's belief can be negative only if lambda falls below the negative bounds of its two
// groups, and after a consuming visit only in a group with a negative sign among its evidence and cavities and a
// cavity (which holds lambda + n_other) below the bound. A parent of neither stays positive with its other message
// at zero, so the threshold is the full publication's, bit for bit. The route needs the exact rule's lanes and reads
// no message outside these two readers: no intervisit repair or full fallback.
template <typename T>
template <typename Q>
bool SectorDecoder<T>::defers_publication(const Workspace& ws) const noexcept {
    const auto* lanes = group_lanes<Q>(ws);
    // One shot of a model with a single populated sector lists its groups alone. In a tile their whole rows cost less.
    const auto listed = [&](int s) {
        return !lanes[s].lanes.chunk.empty() || (ws.width == 1 && model_->sector(s).columns == 0);
    };
    return lanes && (ws.width > 1 || !ws.code_lane_stage.empty()) && lanes[0].positive && lanes[1].positive &&
           listed(0) && listed(1) &&
           options_.intervisit_repair == SectorIntervisitRepair::Off && options_.fallback == SectorFallback::None;
}

// Both visits used independent marginals, all parent priors are positive and each
// outgoing message has its group's evidence sign. Write b_s for the bound on the
// negative contribution of sector s. A negative belief requires lambda < b_0 + b_1,
// hence 2 b_s > lambda for at least one sector. The group's least prior screens
// all its members. When both sectors qualify we inspect the parent in sector 0.
//
// Only this checkpoint reads the signs, so the message rows stay pending for the next consumer.
template <typename T>
template <typename Q>
void SectorDecoder<T>::initial_threshold(Workspace& ws) const {
    sector_simd::FirstThresholdArgs<Q> a;
    a.code = &code_interface<Q>(ws);
    for (int s = 0; s < 2; ++s) {
        a.columns[s] = model_->sector(s).columns;
        a.evidence[s] = code_state<Q>(ws.sector[s]).code_evidence.data();
        a.group_parent_ptr[s] = model_->sector(s).group_parent_ptr.data();
    }
    a.groups = ws.negative_groups[a.columns[0] < a.columns[1]].data();
    a.parents = ws.nonzero_parents.data();  // free until the list below is applied
    a.stop = ws.visit_stop;
    a.stop_context = ws.visit_stop_context;
    a.stop_members = sector_detail::settled_test_members();
    code_state<Q>(ws.sector[0]).kernels.first_threshold(a);
    ws.mask_next.clear();
    if (a.cut) return;
    ws.counters.interface_group_publications += static_cast<std::uint64_t>(a.listed);
    ws.mask_next.assign(a.parents, a.parents + a.count);
    ws.threshold_sector = 2;
}

template <typename T>
template <typename Q>
void SectorDecoder<T>::publish_threshold(Workspace& ws) const {
    const auto* lanes = group_lanes<Q>(ws);
    const auto& code = code_interface<Q>(ws);
    const std::int32_t* bound = code.message_bound.data();
    const auto mark = [&](int s, int at) {
        std::uint8_t& marked = ws.publish_marked[s][static_cast<std::size_t>(at)];
        if (marked) return;
        marked = 1U;
        ws.publish_list[s].push_back(at);
    };
    const int W = ws.width;
    // A feedback checkpoint can determine every sign directly from its
    // aggregate. Keep cancellable publications in slices with the same polls.
    if (W == 1 && (ws.quiet_sector >= 0 || (!ws.pass_stop && ws.pending[0] != ws.pending[1]))) {
        const int t = ws.quiet_sector >= 0 ? ws.quiet_sector : ws.pending[0] ? 0 : 1;
        if (!ws.pending_initial[t]) {
            auto& state = code_state<Q>(ws.sector[t]);
            assert(state.quantization.cap == code.table.C);
            state.code_class_of = nullptr;
            state.code_unwritten = true;
            ws.threshold_sector = t;
            return;
        }
    }
    const bool initial = ws.pending[0] && ws.pending[1] && ws.pending_initial[0] && ws.pending_initial[1];
    const bool direct = W == 1 && initial;
    assert(!direct || code_state<Q>(ws.sector[0]).quantization.cap == code.table.C);
    for (int s = 0; s < 2; ++s) {
        if (!ws.pending[s]) continue;
        auto& state = code_state<Q>(ws.sector[s]);
        state.code_class_of = nullptr;  // the row is in parent order
        state.code_unwritten = direct;
        if (!state.code_unwritten) {
            // A row last written by a listed threshold publication is cleared over just those groups' parents.
            const SectorGraph& g = model_->sector(s);
            const auto Wz = static_cast<std::size_t>(W);
            if (state.code_dirty_valid && state.code_dirty.size() * 8U < static_cast<std::size_t>(g.columns)) {
                const int* ptr = g.group_parent_ptr.data();
                const int* ind = g.group_parent_ind.data();
                Q* row = state.code_n.data();
                if (Wz * sizeof(Q) == 16U) {
                    // a parent's lanes are sixteen bytes: one store each
                    for (const int a : state.code_dirty)
                        for (int k = ptr[a]; k < ptr[a + 1]; ++k) {
                            constexpr std::array<std::uint64_t, 2> zero16{};
                            std::memcpy(row + static_cast<std::size_t>(ind[k]) * Wz, zero16.data(), 16U);
                        }
                } else {
                    for (const int a : state.code_dirty)
                        for (int k = ptr[a]; k < ptr[a + 1]; ++k)
                            std::fill_n(row + static_cast<std::size_t>(ind[k]) * Wz, Wz, Q(0));
                }
            } else {
                std::fill(state.code_n.begin(), state.code_n.end(), Q(0));
            }
            state.code_dirty.clear();
            state.code_dirty_valid = true;
        } else {
            state.code_dirty_valid = false;
        }
        ws.publish_list[s].clear();
    }
    sector_detail::seam_pass(3);
    // The consuming branch's tile at once, on a width known at compile time where it is the full sixteen.
    const auto consuming_marks = [&]<int L>() {
        // Each group's least cavity per lane, folded over its parents' contiguous lane rows (a group without
        // parents can hold no negative belief); a group is marked when any lane can (the lanes' tests are
        // independent, so testing every lane marks what the first qualifying lane did).
        const int WL = L ? L : W;
        const std::size_t Wz = static_cast<std::size_t>(WL);
        const Q* cavity = code_cavity<Q>(ws);
        std::int32_t folded[16];
        for (int s = 0; s < 2; ++s) {
            if (!ws.pending[s]) continue;
            const SectorGraph& g = model_->sector(s);
            const Q* evidence = code_state<Q>(ws.sector[s]).code_evidence.data();
            const int* ptr = g.group_parent_ptr.data();
            const int* ind = g.group_parent_ind.data();
            // After a consuming visit of s, its aggregate (this visit's, the last writer of these cavities: any
            // later visit publishes or drops the pending sector) kept every group's least cavity.
            const std::int32_t* kept = !ws.pending_initial[s] && !ws.code_group_min.empty()
                ? ws.code_group_min.data() : nullptr;
            for (int a = 0; a < g.columns; ++a) {
                const int k0 = ptr[a], k1 = ptr[a + 1];
                if (k0 == k1) continue;
                const std::int32_t* least = folded;
                const Q* ev = evidence + static_cast<std::size_t>(a) * Wz;
                unsigned candidate = 0;
#if defined(__SSE2__)
                if constexpr (L == 16 && std::is_same_v<Q, std::int16_t>) {
                    // The sixteen-lane int16 tile (an AVX-512 process) in SSE2 registers: GCC unrolls the
                    // constant-trip lane loops below into scalar code through the stack. The same fold, tests
                    // and candidate bits (every least is an int16 cavity or a minimum of them, so least <= 0
                    // is least - 1 < 0).
                    const auto ld = [](const void* p) { return _mm_loadu_si128(static_cast<const __m128i*>(p)); };
                    if (kept) {
                        least = kept + static_cast<std::size_t>(a) * Wz;
                    } else {
                        const Q* first = cavity + static_cast<std::size_t>(ind[k0]) * Wz;
                        __m128i lo = ld(first), hi = ld(first + 8);
                        for (int k = k0 + 1; k < k1; ++k) {
                            const Q* row = cavity + static_cast<std::size_t>(ind[k]) * Wz;
                            lo = _mm_min_epi16(lo, ld(row));
                            hi = _mm_min_epi16(hi, ld(row + 8));
                        }
                        auto* out = reinterpret_cast<__m128i*>(folded);
                        _mm_storeu_si128(out + 0, _mm_unpacklo_epi16(lo, _mm_srai_epi16(lo, 15)));
                        _mm_storeu_si128(out + 1, _mm_unpackhi_epi16(lo, _mm_srai_epi16(lo, 15)));
                        _mm_storeu_si128(out + 2, _mm_unpacklo_epi16(hi, _mm_srai_epi16(hi, 15)));
                        _mm_storeu_si128(out + 3, _mm_unpackhi_epi16(hi, _mm_srai_epi16(hi, 15)));
                    }
                    const __m128i e0 = ld(ev), e1 = ld(ev + 8), one = _mm_set1_epi32(1), zero = _mm_setzero_si128();
                    const unsigned negative =
                        static_cast<unsigned>(_mm_movemask_epi8(_mm_packs_epi16(e0, e1)));
                    const unsigned nonpositive = static_cast<unsigned>(_mm_movemask_epi8(_mm_packs_epi16(
                        _mm_packs_epi32(_mm_cmplt_epi32(ld(least), one), _mm_cmplt_epi32(ld(least + 4), one)),
                        _mm_packs_epi32(_mm_cmplt_epi32(ld(least + 8), one), _mm_cmplt_epi32(ld(least + 12), one)))));
                    if ((negative | nonpositive) == 0U) continue;
                    const unsigned zero_evidence = static_cast<unsigned>(_mm_movemask_epi8(
                        _mm_packs_epi16(_mm_cmpeq_epi16(e0, zero), _mm_cmpeq_epi16(e1, zero))));
                    candidate = (negative | nonpositive) & ~zero_evidence & 0xFFFFU;
                } else
#endif
                {
                if (kept) {
                    least = kept + static_cast<std::size_t>(a) * Wz;
                } else {
                    const Q* first = cavity + static_cast<std::size_t>(ind[k0]) * Wz;
                    for (int l = 0; l < WL; ++l) folded[l] = first[l];
                    for (int k = k0 + 1; k < k1; ++k) {
                        const Q* row = cavity + static_cast<std::size_t>(ind[k]) * Wz;
                        for (int l = 0; l < WL; ++l) folded[l] = std::min<std::int32_t>(folded[l], row[l]);
                    }
                }
                // No lane can qualify without a negative evidence or a nonpositive least cavity: the two are
                // folded over the lanes first (a group in several has neither).
                int any_negative = 0;
                std::int32_t any_nonpositive = 0;
                for (int l = 0; l < WL; ++l) {
                    any_negative |= ev[l];
                    any_nonpositive |= least[l] - 1;
                }
                if ((any_negative | any_nonpositive) >= 0) continue;
                for (int l = 0; l < WL; ++l)
                    candidate |= static_cast<unsigned>(ev[l] != 0 && (ev[l] < 0 || least[l] <= 0)) << l;
                }
                for (; candidate; candidate &= candidate - 1U) {
                    const int l = std::countr_zero(candidate), e = ev[l];
                    if (least[l] < bound[e < 0 ? -e : e]) {
                        mark(s, a);
                        break;
                    }
                }
            }
        }
    };
    if (direct) {
        initial_threshold<Q>(ws);
    } else if (initial) {
        // Across shots the marked groups are the union of the lanes' groups.
        sector_simd::ThresholdArgs<Q> ta;
        for (int s = 0; s < 2; ++s) {
            const SectorGraph& g = model_->sector(s);
            ta.columns[s] = g.columns;
            ta.evidence[s] = code_state<Q>(ws.sector[s]).code_evidence.data();
            ta.group_parent_ptr[s] = g.group_parent_ptr.data();
            ta.group_parent_ind[s] = g.group_parent_ind.data();
            ta.other_group[s] = model_->group_of(1 - s).data();
            ta.scratch[s] = ws.code_threshold_bound.data() +
                (s ? static_cast<std::size_t>(model_->sector(0).columns) * static_cast<std::size_t>(W) : 0U);
            ta.marked[s] = ws.publish_marked[s].data();
            ws.publish_list[s].resize(static_cast<std::size_t>(g.columns));  // within its reserve: no allocation
            ta.list[s] = ws.publish_list[s].data();
        }
        ta.lambda = code.lambda.data();
        ta.bound = bound;
        code_state<Q>(ws.sector[0]).kernels.code_threshold_initial(ta);
        for (int s = 0; s < 2; ++s) ws.publish_list[s].resize(static_cast<std::size_t>(ta.count[s]));
    } else if (W > 1) {
        if (W == 16) consuming_marks.template operator()<16>();
        else if (W == 8) consuming_marks.template operator()<8>();
        else consuming_marks.template operator()<0>();
    } else {
        for (int s = 0; s < 2; ++s) {
            if (!ws.pending[s]) continue;
            const Q* evidence = code_state<Q>(ws.sector[s]).code_evidence.data();
            const auto& x = lanes[s].lanes;
            for (int c = 0; c < x.chunks(); ++c) {
                const int live = x.chunk[static_cast<std::size_t>(3 * c + 1)];
                constexpr int L = sector_detail::kGroupBucketLanes;
                // The aggregate kept each group lane's least cavity code.
                const std::int32_t* least = ws.code_lane_min.data() + static_cast<std::size_t>(c) * L;
                for (int l = 0; l < live; ++l) {
                    const int e = evidence[x.group[static_cast<std::size_t>(c * L + l)]];
                    if (e != 0 && (e < 0 || least[l] <= 0) && least[l] < bound[e < 0 ? -e : e]) {
                        mark(s, c);
                        break;
                    }
                }
            }
        }
    }
    // The settled test may abandon a partially marked path. Always clear every mark.
    for (int s = 0; s < 2; ++s) {
        if (!ws.pending[s]) continue;
        if (!direct && !ws.publish_list[s].empty()) {
            auto& state = code_state<Q>(ws.sector[s]);
            const bool clean = state.code_dirty_valid;
            code_publish<Q>(ws, s, ws.pending_initial[s], &ws.publish_list[s], true);
            // A group-list publication into a clean row writes only the listed groups' parents' rows (the W == 1
            // consuming list names lane chunks, not groups, and keeps no record).
            if (clean && (ws.pending_initial[s] || ws.width > 1)) {
                state.code_dirty.assign(ws.publish_list[s].begin(), ws.publish_list[s].end());
                state.code_dirty_valid = true;
            }
        }
        ws.counters.interface_group_publications += static_cast<std::uint64_t>(ws.publish_list[s].size());
        for (const int at : ws.publish_list[s]) ws.publish_marked[s][static_cast<std::size_t>(at)] = 0U;
    }
    sector_detail::seam_pass(0);
}

// With positive priors, m = clamp(lambda + n_s, -C, C) retains the sign
// of lambda + n_s + n_t when we add n_t. The lower clamp cannot act and
// an upper-clipped value stays non-negative even for n_t = -C.
//
// A group with positive cavities and non-negative evidence cannot change a
// decision. Otherwise |n_t| <= message_bound[|e|], so only smaller cavities
// need a sign test. For those, use the aggregate's cached Phi codes, excluding
// each member in turn. A zero outside the member blocks its message.
//
// A settled team path leaves between two slices of the groups with kThresholdsCut: the mask is then the last
// checkpoint's and every group's mark is cleared.
template <typename T>
template <typename Q>
int SectorDecoder<T>::member_thresholds(Workspace& ws) const {
    if (ws.quiet_sector >= 0) return quiet_thresholds(ws);
    constexpr int L = sector_detail::kGroupBucketLanes;
    const int t = ws.threshold_sector, s = 1 - t;
    const auto* lanes = group_lanes<Q>(ws);
    const auto& x = lanes[t].lanes;
    const std::int32_t* cavity = ws.code_lane_cavity.data();
    const std::int32_t* least = ws.code_lane_min.data();
    const auto& code = code_interface<Q>(ws);
    const auto& table = code.table;
    const auto* bound = code.message_bound.data();
    const auto* phi = ws.code_lane_phi.data();
    const auto* evidence = code_state<Q>(ws.sector[t]).code_evidence.data();
    auto& other = code_state<Q>(ws.sector[s]);
    const sector_detail::CodeClassLanes<Q>& classes = code_classes<Q>(ws)[s];
    const int* group = x.group.data();
    const int* parent_at = x.parent.data();
    auto& found = ws.mask_next;
    found.clear();
    int* const negative = ws.negative_groups[t].data();
    const int negatives = code_state<Q>(ws.sector[t]).kernels.code_threshold_groups(
        evidence, lanes[t].zero_limit.data(), model_->sector(t).columns, negative);
    for (int i = 0; i < negatives; ++i) {
        const int at = lanes[t].lane_of[static_cast<std::size_t>(negative[i])];
        auto& bits = ws.code_lane_negative[static_cast<std::size_t>(at / L)];
        bits = static_cast<std::uint16_t>(bits | (1U << (at % L)));
    }
    sector_detail::seam_pass(4);
    const int stride = 4 * sector_detail::settled_test_members();
    for (int c = 0, members = 0; c < x.chunks(); ++c) {
        const int* chunk = x.chunk.data() + 3 * c;
        const int degree = chunk[0], live = chunk[1];
        if (ws.visit_stop && (members += degree * live) > stride) {
            members = 0;
            if (ws.visit_stop(ws.visit_stop_context)) {
                for (int i = 0; i < negatives; ++i)
                    ws.code_lane_negative[static_cast<std::size_t>(lanes[t].lane_of[static_cast<std::size_t>(negative[i])] / L)] = 0U;
                sector_detail::seam_pass(0);
                return kThresholdsCut;
            }
        }
        const auto* low = least + c * L;
        // Padded lanes repeat a live group. Screen a full vector, then
        // visit only real candidates in ascending lane order.
        auto& bits = ws.code_lane_negative[static_cast<std::size_t>(c)];
        unsigned active = (bits | bp_detail::nonpositive_mask16(low)) & ((1U << live) - 1U);
        bits = 0U;
        for (; active; active &= active - 1U) {
            const int l = std::countr_zero(active);
            const int e = evidence[group[c * L + l]];
            const int limit = bound[std::abs(e)];
            const int base = chunk[2] + l;
            if (low[l] >= limit) continue;
            if (degree == 1) {
                if (low[l] + e < 0) found.push_back(parent_at[base]);
                continue;
            }
            int sum = static_cast<int>(table.phi[static_cast<std::size_t>(std::abs(e))]);
            int zeros = e == 0, parity = e < 0;
            for (int k = 0; k < degree; ++k) {
                const int at = base + k * L;
                sum += phi[at];
                zeros += cavity[at] == 0;
                parity ^= cavity[at] < 0;
            }
            for (int k = 0; k < degree; ++k) {
                const int at = base + k * L;
                const int m = cavity[at];
                if (m >= limit) continue;
                const int magnitude = zeros > (m == 0) ? 0 : table.inv(sum - phi[at]);
                const int message = (parity ^ (m < 0)) ? -magnitude : magnitude;
                if (m + message < 0) found.push_back(parent_at[at]);
            }
        }
    }
    sector_detail::seam_pass(0);
#ifdef LDPC_SECTOR_SPLIT_TESTING
    long cases[3]{};
    for (const int j : found) ++cases[evidence[model_->group_of(t)[static_cast<std::size_t>(j)]] != 0];
#endif
    // the parents of s outside t: the prior plus the other sector's message
    assert(!other.code_unwritten);
    const Q* lambda = code_interface<Q>(ws).lambda.data();
    if (other.code_class_of == &classes) {
        // A class slot's least prior screens its parents, a row of slots at a time.
        for (std::size_t r = 0; r < classes.outside_row.size(); ++r) {
            const std::int32_t* message = other.code_class.data() + classes.outside_row[r];
            unsigned fires = sector_detail::negative_sums(message, classes.outside_least.data() + r * L);
            for (; fires; fires &= fires - 1U) {
                const int l = std::countr_zero(fires);
                const int* range = classes.outside_ptr.data() + r * L + l;
                for (int i = range[0]; i < range[1]; ++i) {
                    const int j = classes.outside_parent[static_cast<std::size_t>(i)];
                    if (lambda[j] + message[l] < 0) found.push_back(j);
                }
            }
        }
    } else {
        ensure_code_row<Q>(ws, s);
        const Q* n = other.code_n.data();
        for (const int j : classes.outside_parent)
            if (lambda[j] + n[j] < 0) found.push_back(j);
    }
#ifdef LDPC_SECTOR_SPLIT_TESTING
    cases[2] = static_cast<long>(found.size()) - cases[0] - cases[1];
#endif
    const int count = apply_listed_thresholds(ws);
#ifdef LDPC_SECTOR_SPLIT_TESTING
    {
        const std::uint16_t* mask = ws.parent_mask.data();
        const auto& applied = ws.mask_list;
        // Compare with both full rows, including every group the bound skipped.
        const std::size_t N = static_cast<std::size_t>(model_->parent_count());
        std::vector<std::int32_t> belief(lambda, lambda + N);
        if (other.code_class_of) {
            const auto& published = *other.code_class_of;
            for (int i = 0; i < published.member_count; ++i)
                belief[static_cast<std::size_t>(published.parent[static_cast<std::size_t>(i)])] +=
                    other.code_class[static_cast<std::size_t>(published.slot[static_cast<std::size_t>(i)])];
        } else {
            for (std::size_t j = 0; j < N; ++j) belief[j] += other.code_n[j];
        }
        auto& state = code_state<Q>(ws.sector[t]);
        auto saved = std::move(state.code_n);
        state.code_n.assign(N, Q(0));
        code_publish<Q>(ws, t, false);
        for (std::size_t j = 0; j < N; ++j) belief[j] += state.code_n[j];
        state.code_n = std::move(saved);
        state.code_unwritten = true;
        LaneVector<int> want;
        bool same = true;
        for (std::size_t j = 0; j < N; ++j) {
            if (belief[j] < 0) want.push_back(static_cast<int>(j));
            same = same && mask[j] == (belief[j] < 0 ? 1U : 0U);
        }
        sector_split_seam::threshold_checks.fetch_add(1, std::memory_order_relaxed);
        if (!same || want != applied) sector_split_seam::threshold_mismatches.fetch_add(1, std::memory_order_relaxed);
        for (int kind = 0; kind < 3; ++kind) sector_split_seam::threshold_cases[kind].fetch_add(cases[kind], std::memory_order_relaxed);
    }
#endif
    return count;
}

// The signs of member_thresholds after a quiet aggregate, whose cavities stand in no row. In a group without a mark every
// cavity is positive. Then only negative evidence E changes a decision, and only where |E| exceeds the group's prior A or
// reaches the first code L whose message can exceed it: a message below -m_j leaves |E| >= |message| > m_j, and below L
// that gives m_j >= A. So the groups to look at have E < -min(A, L - 1) or a mark, which quiet_limit says. Their cavities
// follow from the evidence of the members' groups in the other sector.
template <typename T>
int SectorDecoder<T>::quiet_thresholds(Workspace& ws) const {
    const int t = ws.quiet_sector, s = 1 - t;
    const auto& code = *ws.code16;
    const auto& tables = quiet_exchanges_[static_cast<std::size_t>(ws.code_lanes16 - code_lanes16_.data() + s)];
    const sector_detail::SectorPhiTable16& table = code.table;
    const std::int16_t* const evidence = ws.sector[t].i16.code_evidence.data();
    const std::int16_t* const sent = ws.sector[s].i16.code_evidence.data();
    const int *const ptr = model_->sector(t).group_parent_ptr.data(), *const from = model_->sector(s).group_parent_ptr.data();
    const auto phi = [&](int m) { return static_cast<std::int32_t>(table.phi[static_cast<std::size_t>(std::abs(m))]); };
    const auto& kernels = ws.sector[t].i16.kernels;
    auto& found = ws.mask_next;
    found.clear();
    int* const groups = ws.negative_groups[t].data();
    const int count = kernels.code_threshold_groups(evidence, ws.quiet_limit.data(), model_->sector(t).columns, groups);
    std::int32_t* const cavity = ws.code_prefix.data();  // [max group size], and as many terms behind
    std::int32_t* const term = cavity + model_->census().max_group_size;
    sector_detail::seam_pass(4);
    const int stride = 4 * sector_detail::settled_test_members();
    for (int i = 0, members = 0; i < count; ++i) {
        const int a = groups[i], e = evidence[a], first = ptr[a], degree = ptr[a + 1] - first;
        if (ws.visit_stop && (members += degree) > stride) {
            members = 0;
            if (ws.visit_stop(ws.visit_stop_context)) {
                sector_detail::seam_pass(0);
                return kThresholdsCut;
            }
        }
        const int limit = code.message_bound[static_cast<std::size_t>(std::abs(e))];
        const int* const member = code.initial_order[t].data() + first;
        const int* const other = code.initial_other[t].data() + first;
        const std::int16_t* const prior = code.initial_prior[t].data() + first;
        int least = table.C, sum = phi(e), zeros = e == 0, parity = e < 0;
        for (int k = 0; k < degree; ++k) {
            const int b = other[k], f = sent[b];
            const int message = f == 0 ? 0 : sector_detail::first_cycle_message(
                table, code.excl_phi[s][static_cast<std::size_t>(member[k])], f, from[b + 1] - from[b] == 1);
            const int m = std::clamp(prior[k] + message, -table.C, table.C);
            cavity[k] = m;
            term[k] = phi(m);
            least = std::min(least, m);
            sum += term[k];
            zeros += m == 0;
            parity ^= m < 0;
        }
        if (least >= limit) continue;
        for (int k = 0; k < degree; ++k) {
            const int m = cavity[k];
            if (m >= limit) continue;
            const int magnitude = degree == 1 ? std::abs(e) : zeros > (m == 0) ? 0 : table.inv(sum - term[k]);
            if (m + (parity ^ (m < 0) ? -magnitude : magnitude) < 0) found.push_back(member[k]);
        }
    }
    sector_detail::seam_pass(0);
    // the parents of s outside t: the prior plus the other sector's message
    int* const senders = ws.negative_groups[s].data();
    const int outside = kernels.code_threshold_groups(sent, tables.outside_limit.data(), model_->sector(s).columns, senders);
    for (int i = 0; i < outside; ++i) {
        const auto b = static_cast<std::size_t>(senders[i]);
        for (int k = tables.outside_ptr[b]; k < tables.outside_ptr[b + 1U]; ++k)
            if (const auto& x = tables.outside[static_cast<std::size_t>(k)]; sent[b] < x.limit) found.push_back(x.parent);
    }
    const int negative_parents = apply_listed_thresholds(ws);
#ifdef LDPC_SECTOR_SPLIT_TESTING
    std::vector<int> priors, belief;
    quiet_reference(ws, t, priors, belief);
    LaneVector<int> want;
    for (std::size_t j = 0; j < belief.size(); ++j)
        if (belief[j] < 0) want.push_back(static_cast<int>(j));
    bool same = want == ws.mask_list;
    for (std::size_t j = 0; j < belief.size(); ++j) same = same && ws.parent_mask[j] == (belief[j] < 0 ? 1U : 0U);
    sector_split_seam::threshold_checks.fetch_add(1, std::memory_order_relaxed);
    sector_split_seam::quiet_checks[1].fetch_add(1, std::memory_order_relaxed);
    if (!same) sector_split_seam::threshold_mismatches.fetch_add(1, std::memory_order_relaxed);
#endif
    return negative_parents;
}

// The parents a listed threshold found (mask_next), as parent_mask's words and its ascending nonzero list: the
// previous list's words are cleared (the whole array after a dense pass), the new ones set.
template <typename T>
int SectorDecoder<T>::apply_listed_thresholds(Workspace& ws) const {
    std::uint16_t* mask = ws.parent_mask.data();
    if (ws.mask_listed) {
        for (const int j : ws.mask_list) mask[static_cast<std::size_t>(j)] = 0U;
    } else {
        std::fill(ws.parent_mask.begin(), ws.parent_mask.end(), std::uint16_t{0});
    }
    ws.mask_list.swap(ws.mask_next);
    std::sort(ws.mask_list.begin(), ws.mask_list.end());
    for (const int j : ws.mask_list) mask[static_cast<std::size_t>(j)] = 1U;
    ws.mask_listed = true;
    std::copy(ws.mask_list.begin(), ws.mask_list.end(), ws.nonzero_parents.begin());
    return static_cast<int>(ws.mask_list.size());
}

// The first checkpoint's sparse mask. The test build publishes both complete
// rows independently and checks every parent, including those the bound skipped.
template <typename T>
template <typename Q>
int SectorDecoder<T>::listed_thresholds(Workspace& ws) const {
    const int count = apply_listed_thresholds(ws);
#ifdef LDPC_SECTOR_SPLIT_TESTING
    const auto& code = code_interface<Q>(ws);
    const std::size_t N = code.lambda.size();
    std::vector<int> belief(code.lambda.begin(), code.lambda.end());
    LaneVector<int> want;
    std::vector<int> bounds[2];
    for (int s = 0; s < 2; ++s) {
        auto& state = code_state<Q>(ws.sector[s]);
        const auto columns = static_cast<std::size_t>(model_->sector(s).columns);
        LaneVector<int> all(columns);
        std::iota(all.begin(), all.end(), 0);
        auto saved = std::move(state.code_n);
        state.code_n.assign(N, Q(0));
        code_publish<Q>(ws, s, true, &all);
        for (std::size_t j = 0; j < N; ++j) belief[j] += state.code_n[j];
        state.code_n = std::move(saved);
        state.code_unwritten = true;
        for (std::size_t a = 0; a < columns; ++a) {
            const int e = state.code_evidence[a];
            bounds[s].push_back(e < 0 ? code.message_bound[static_cast<std::size_t>(-e)] : 0);
        }
    }
    bool same = true;
    long cases[2] = {};
    for (std::size_t j = 0; j < N; ++j) {
        if (belief[j] < 0) want.push_back(static_cast<int>(j));
        same = same && ws.parent_mask[j] == (belief[j] < 0 ? 1U : 0U);
        const int a = model_->group_of(0)[j], b = model_->group_of(1)[j];
        const int x = a < 0 ? 0 : bounds[0][static_cast<std::size_t>(a)];
        const int z = b < 0 ? 0 : bounds[1][static_cast<std::size_t>(b)];
        if (code.lambda[j] < x + z) ++cases[code.lambda[j] < 2 * std::min(x, z)];
    }
    for (int s = 0; s < 2; ++s) sector_split_seam::threshold_cases[4 + s].fetch_add(cases[s], std::memory_order_relaxed);
    sector_split_seam::threshold_checks.fetch_add(1, std::memory_order_relaxed);
    if (!same || want != ws.mask_list) sector_split_seam::threshold_mismatches.fetch_add(1, std::memory_order_relaxed);
    sector_split_seam::threshold_cases[3].fetch_add(count, std::memory_order_relaxed);
#endif
    return count;
}

// A float exact path's publication waits for its reader as a code path's publication does: the next consuming
// visit publishes it in full, before its own aggregate overwrites the visit scratch a consuming publication reads,
// and a checkpoint publishes only what can hold a negative belief (publish_float_threshold). With every prior positive,
// and so every exclusion (cycle0_positive_), member j of group a receives sign(E_a) min(phi(phi(e) + x_j), cap), e =
// min(|E_a|, cap), from the lane phi of sector_phi.inc, and a singleton receives its clipped evidence. The bound:
// for every float e in [0, 60] and every float s >= phi(e), phi(s) >= 0 and min(phi(s), 60) <= e (1 + 2^-11) +
// 2^-15 (tests/cpp/sector_lane_kernels.cpp, test_deferred_message_bound, over every float with
// LDPC_SECTOR_PHI_EXHAUSTIVE=1). So only negative evidence sends a negative message, of magnitude at most the
// threshold's bound e (1 + 2^-10) + 2^-14 (in float, above the checked one by more than its two roundings). A
// parent whose positive prior is at least the bounds of its two groups (less one rounding of their sum) then has
// lambda + n_X + n_Z >= 0 and so (lambda + n_X) + n_Z >= 0 in float, every rounding being monotone, whichever of
// its messages are published; publishing both groups of every other parent gives the full publication's
// thresholds bit for bit. A consuming publication's message is the same bound's in magnitude (its phi argument adds
// the other members' phis to phi(e)); its threshold is in publish_float_threshold. The route needs the lane math
// under that cap and a width-1 vector table (the scalar table publishes every group, as the code route's does),
// and no other reader of the messages: no intervisit repair or full fallback. A consuming
// publication waits only where its aggregate kept the least cavities (the all-groups layout).
template <typename T>
bool SectorDecoder<T>::defers_float_publication(const Workspace& ws, int path) const noexcept {
    return std::is_same_v<T, float> && cycle0_positive_ && ws.width == 1 &&
           ws.kernels->group_bucket_lanes == sector_detail::kGroupBucketLanes &&
           ws.precision == SerialEnsembleMessagePrecision::Float && !ws.hard &&
           path_rule_[static_cast<std::size_t>(path)] == SectorInterfaceRule::Exact && exact_lane_ &&
           options_.llr_cap <= T(60) &&
           options_.intervisit_repair == SectorIntervisitRepair::Off && options_.fallback == SectorFallback::None;
}

template <typename T>
void SectorDecoder<T>::publish_float_threshold(Workspace& ws) const {
    assert(float_interface());
    const T cap = options_.llr_cap;
    if (ws.pending[0] != ws.pending[1] && !ws.pending_initial[ws.pending[0] ? 0 : 1]) {
        // After a consuming visit of s (the other sector's publication is in full): member j's message is at most
        // the bound of e = min(|E_a|, cap) in magnitude and negative only with negative evidence or a non-positive
        // cavity among the members, so with E_a zero, or E_a and every cavity positive, or every cavity (lambda +
        // n_other, clipped) at least the bound, j's belief (lambda + n_X) + n_Z keeps its sign without the group's
        // messages. Each listed chunk (the width-1 aggregate's least cavities) is published whole.
        const int s = ws.pending[0] ? 0 : 1;
        const auto& x = exact_lanes_[s].lanes;
        constexpr int L = sector_detail::kGroupBucketLanes;
        const T* evidence = ws.sector[s].evidence.data();
        const T* least = ws.lane_cavity_min.data();
        auto& chunks = ws.publish_list[s];
        chunks.clear();
        std::uint64_t groups = 0;
        for (int c = 0; c < x.chunks(); ++c) {
            const int live = x.chunk[static_cast<std::size_t>(3 * c + 1)];
            for (int l = 0; l < live; ++l) {
                const T e = evidence[x.group[static_cast<std::size_t>(c * L + l)]], m = least[c * L + l];
                if (e != T(0) && (e < T(0) || m <= T(0)) &&
                    m < std::min(std::fabs(e), cap) * (T(1) + T(1) / T(1024)) + T(1) / T(16384)) {
                    chunks.push_back(c);
                    groups += static_cast<std::uint64_t>(live);
                    break;
                }
            }
        }
        std::fill(ws.n[s].begin(), ws.n[s].end(), T(0));
        if (!chunks.empty()) exact_extrinsic_chunks(ws, s, 1U, ws.n[s].data(), &chunks);
        ws.counters.interface_group_publications += groups;
        return;
    }
    if (!(ws.pending[0] && ws.pending[1] && ws.pending_initial[0] && ws.pending_initial[1])) {
        publish_pending(ws, 0);
        publish_pending(ws, 1);
        return;
    }
    // the largest negative message of a group with this evidence (zero for non-negative evidence)
    const auto bound = [cap](T evidence) {
        return evidence < T(0) ? std::min(-evidence, cap) * (T(1) + T(1) / T(1024)) + T(1) / T(16384) : T(0);
    };
    const auto mark = [&](int s, int at) {
        std::uint8_t& marked = ws.publish_marked[s][static_cast<std::size_t>(at)];
        if (marked) return;
        marked = 1U;
        ws.publish_list[s].push_back(at);
    };
    int negatives[2] = {0, 0};
    for (int s = 0; s < 2; ++s) {
        std::fill(ws.n[s].begin(), ws.n[s].end(), T(0));
        ws.publish_list[s].clear();
        // Branch-free, as publish_threshold's list: negative evidence follows no order a predictor can.
        const T* evidence = ws.sector[s].evidence.data();
        int* listed = ws.negative_groups[s].data();
        const int columns = model_->sector(s).columns;
        int count = 0;
        for (int a = 0; a < columns; ++a) {
            listed[count] = a;
            count += evidence[a] < T(0);
        }
        negatives[s] = count;
    }
    for (int s = 0; s < 2; ++s) {
        const SectorGraph& g = model_->sector(s);
        const int* other = model_->group_of(1 - s).data();
        const T* mine = ws.sector[s].evidence.data();
        const T* theirs = ws.sector[1 - s].evidence.data();
        const int* groups = ws.negative_groups[s].data();
        const int* ptr = g.group_parent_ptr.data();
        const int* ind = g.group_parent_ind.data();
        const T* lambda = lambda_t_.data();
        for (int i = 0; i < negatives[s]; ++i) {
            const int a = groups[i];
            const T limit = bound(mine[a]);
            for (int k = ptr[a], end = ptr[a + 1]; k < end; ++k) {
                const int j = ind[k], b = other[j];
                if (lambda[j] >= limit + (b >= 0 ? bound(theirs[b]) : T(0))) continue;
                mark(s, a);
                if (b >= 0) mark(1 - s, b);
            }
        }
    }
    for (int s = 0; s < 2; ++s) {
        if (!ws.publish_list[s].empty()) exact_extrinsic_initial(ws, s, 1U, ws.n[s].data(), &ws.publish_list[s]);
        ws.counters.interface_group_publications += static_cast<std::uint64_t>(ws.publish_list[s].size());
        for (const int at : ws.publish_list[s]) ws.publish_marked[s][static_cast<std::size_t>(at)] = 0U;
    }
}

template <typename T>
void SectorDecoder<T>::publish_pending(Workspace& ws, int s, bool settled) const {
    if (!ws.pending[s]) return;
    ws.pending[s] = false;
    if (ws.code16) code_publish<std::int16_t>(ws, s, ws.pending_initial[s], nullptr, settled);
    else if (ws.code) code_publish<std::int8_t>(ws, s, ws.pending_initial[s], nullptr, settled);
    else (this->*exact_publish_)(ws, s, 1U, ws.pending_initial[s], ws.n[s].data());  // a float path's (width 1)
    if (ws.quiet_sector != 1 - s)  // quiet_aggregate has counted the groups it read
        ws.counters.interface_group_publications += static_cast<std::uint64_t>(model_->sector(s).columns);
}
