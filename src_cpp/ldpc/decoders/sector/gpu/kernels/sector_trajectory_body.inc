// Shared recurrence for ordinary and typed-history entries. Integer code
// interfaces keep feedback and threshold decisions on the path's grid.
// The private history sidecar has a distinct entry name and signature. Include
// only through sector_kernels.cuh; keep both forms in this one source.
#ifdef LDPC_SECTOR_HISTORY_INSTANTIATION
template <class Group, SectorInterfaceRule Interface, bool NodeWaves, bool CaptureWork, typename Code, bool PerPath, bool Resumable = false, class Exchange = UniformExchange, bool Preempt = false, typename Real, class History = NoVisitHistory>
__device__ __forceinline__ void history_trajectory_body(const Plan<Real> &p, Storage<Real> storage,
#else
template <class Group, SectorInterfaceRule Interface, bool NodeWaves, bool CaptureWork, typename Code, bool PerPath, bool Resumable = false, class Exchange = UniformExchange, bool Preempt = false, typename Real>
__device__ __forceinline__ void trajectory_body(const Plan<Real> &p, Storage<Real> storage,
#endif
                                                const std::uint8_t *syndromes,
                                                std::size_t slot,
                                                std::size_t scratch_slot,
                                                std::size_t posterior_slot,
                                                std::size_t code_scratch_slot,
                                                int *error, SegmentState segments = {},
#ifdef LDPC_SECTOR_HISTORY_INSTANTIATION
                                                const Exchange &exchange = {}, History history = {}) {
#else
                                                const Exchange &exchange = {}) {
#endif
    constexpr bool ExactLaunch = Interface != SectorInterfaceRule::MinSum;
    constexpr bool Lane = Interface == ExactLaneInterface;
    constexpr bool LanesByParent = publishes_by_parent(Exchange::per_path, Lane, NodeWaves, CaptureWork,
                                                       PerPath, Preempt, Group::width);
    // The batch tasks among them keep a consuming visit's cavities in the order of the factors that read them.
    constexpr bool SlotFrames = LanesByParent && Group::width == 128;
    // A soft path that ends on its third visit stores no publication there (publish_slots' Decides). Its sector's row
    // holds the first visit's transforms, then the parity of each factor's cavities; behind them, the cavities' signs.
    constexpr bool BySign = SlotFrames && Exchange::three_visits;
    using Sum = ExactSum<Lane>;
    // The elements of a factor the float exact interface takes at once on the batch-one task, whose latency is its
    // walks'.
    constexpr int kExactChunk = Lane && std::is_floating_point_v<Code> && Group::width >= 512 ? 4 : 1;
    // A batch task whose visits install and publish in one launch stores no prefix and no transform a parent: its
    // publication rebuilds both from the cavities it loads, in the installation's order. A batch is bound by the
    // bytes a task moves. The per-path exchange takes every such instance; the other float entries those on node
    // waves without work capture, the ones whose registers hold their blocks a multiprocessor.
    constexpr bool Rebuild = Lane && std::is_floating_point_v<Code> &&
        rebuilds_exact_sums(Exchange::per_path, NodeWaves, CaptureWork, Resumable, Preempt, Group::width);
    // The parents of a factor the marginal publication takes at once on the 128-lane node-wave task of an integer
    // store on one normalisation, without work capture: a parent's exclusion and sign loads do not depend on another
    // parent's, so a chunk's are in flight together and a warp waits for them once. Four parents: the chunk whose
    // registers stay within four blocks a multiprocessor on every such task. The same tasks (kMarginalChunk > 1)
    // keep each sector's local proof while its posterior stands and let a checkpoint read a failed proof's
    // projection as it stands (checkpoint's Kept form).
    constexpr int kMarginalChunk =
        !Lane || !std::is_integral_v<Code> || Group::width != 128 || Resumable || !NodeWaves || CaptureWork || PerPath ? 1 : 4;
    // A resumable task tests a float visit's posterior once, where the visit ends: a finite one has finite messages.
    // Codes are finite. The other tasks test it where they publish.
    constexpr bool ProvesFinite = std::is_floating_point_v<Code> && !Resumable;
    unsigned flags = 0;
    if constexpr (Resumable) {
        flags = segments.flags[slot];
        if (flags & SegmentState::Done) return;
    }
    const std::size_t shot = slot / p.paths;
    const int path = int(slot % p.paths), lane = Group::rank();
    const auto numeric = local_numerics<Code, PerPath>(p, path);
    const bool hard_path = exchange.hard(path);
    // A hard path never reads or writes feedback. Keep the base pointers
    // in bounds even when the cohort has no soft path.
    const auto feedback_slot = Exchange::per_path
        ? (hard_path ? std::size_t(0) : shot * p.soft_count + p.soft_index[path]) : scratch_slot;
    // A per-path exchange launch of the exact rule runs a min-sum record on the min-sum rule.
    const bool Exact = ExactLaunch && !exchange.minsum(path);
    const auto *target = p.detectors ? syndromes + shot * p.detectors : syndromes;
    constexpr bool ScalarPointers = std::is_integral_v<Code> || SlotFrames;
    SectorPointers<Code *, ScalarPointers> post;
    SectorPointers<Code *, ScalarPointers> messages;
    SectorPointers<std::uint8_t *, ScalarPointers> local_target;
    if constexpr (ScalarPointers) {
        post = {static_cast<Code *>(storage.posterior[0]) + posterior_slot * p.sector[0].columns,
                static_cast<Code *>(storage.posterior[1]) + posterior_slot * p.sector[1].columns};
        messages = {static_cast<Code *>(storage.messages[0]) + code_scratch_slot * p.sector[0].edges,
                    static_cast<Code *>(storage.messages[1]) + code_scratch_slot * p.sector[1].edges};
        local_target = {storage.local_target[0] + scratch_slot * p.sector[0].rows,
                        storage.local_target[1] + scratch_slot * p.sector[1].rows};
    } else {
        for (int s = 0; s < 2; ++s) {
            local_target[s] = storage.local_target[s] + scratch_slot * p.sector[s].rows;
            post[s] = static_cast<Code *>(storage.posterior[s]) +
                posterior_slot * p.sector[s].columns;
            messages[s] = static_cast<Code *>(storage.messages[s]) +
                code_scratch_slot * p.sector[s].edges;
        }
    }
    auto* cache = p.cache_rows ? static_cast<CacheRecord<Code>*>(storage.row_cache) +
        code_scratch_slot * p.cache_rows : nullptr;
    auto* saved = p.saved_codes ? static_cast<Code*>(storage.saved_messages) +
        code_scratch_slot * p.saved_codes : nullptr;
    auto* dirty = p.cache_rows ? storage.dirty_rows + scratch_slot * p.cache_rows : nullptr;
    constexpr bool Coded = std::is_same_v<Code, std::int8_t> || std::is_same_v<Code, std::int16_t>;
    constexpr bool StoreSums = ExactLaunch && !Coded && !Rebuild;
    auto *cavity_phi = StoreSums ? reinterpret_cast<Sum *>(storage.cavity_phi) + feedback_slot * p.parents : nullptr;
    auto *prefix = StoreSums ? reinterpret_cast<Sum *>(storage.prefix) + feedback_slot * p.parents : nullptr;
    // An int16 path's record has the int16 form. An exact launch always has one: the owner admits the exact rule with
    // llr_cap <= 60 only, the CPU's rule for the int16 code interface. A min-sum launch has one under that rule and
    // runs the floating interface elsewhere. An int8 path always has one.
    using PathCode = std::conditional_t<std::is_same_v<Code, std::int16_t>, CodeInterface16<Real>, CodeInterface<Real>>;
    using CavityCode = std::conditional_t<std::is_same_v<Code, std::int16_t>, std::int16_t, std::int8_t>;
    const auto *records = reinterpret_cast<const PathCode *>(p.code);
    const auto *code = Coded && records ? &records[path] : nullptr;
    const bool coded = std::is_same_v<Code, std::int16_t> && !ExactLaunch ? code && code->table : Coded;
    const auto offset = feedback_slot * p.parents * (coded ? p.feedback_bytes : sizeof(Real));
    const auto row = [&](int s) { return sector_pointer<Code>(storage.publication, s) + offset; };
    const auto pub = [&](int s) { return reinterpret_cast<Real *>(row(s)); };
    const auto qpub = [&](int s) { return reinterpret_cast<CavityCode *>(row(s)); };
    auto *cavity_frame = storage.cavity + (SlotFrames ? feedback_slot * p.cavity_stride * sizeof(Real) : offset);
    auto *cavity = coded ? nullptr : reinterpret_cast<Real *>(cavity_frame);
    auto *code_cavity = coded ? reinterpret_cast<CavityCode *>(cavity_frame) : nullptr;
    const Real cap = coded ? code->cap : p.cap;
    const std::size_t words = row_words(p.parents);
    auto *threshold = storage.threshold + slot * words;
    auto *best = storage.best + slot * words;
    auto *lift = storage.lift + scratch_slot * words;
    auto *residual = storage.residual + scratch_slot * residual_bytes(p);
    auto *parity = residual + group_bytes(p.groups);  // a local proof's rows
    auto &result = storage.results[slot];
    const bool initialize = !Resumable || !(flags & SegmentState::Initialized);
    std::size_t visit_index = p.schedule_ptr[path];
    // The path's two opening visits publish in one walk over the parents, at the checkpoint behind them.
    const bool opening = LanesByParent && Exact && !hard_path && opens_on_marginals(p, path);
    if (initialize) {
#ifdef LDPC_SECTOR_HISTORY_INSTANTIATION
        if constexpr (History::enabled) history.template reset_all<Group>(slot);
#endif
        if (!hard_path && !opening)
            for (int s = 0; s < 2; ++s)
                for (int j = lane; j < p.parents; j += Group::width) {
                    if (coded) qpub(s)[j] = 0;
                    else pub(s)[j] = 0;
                }
        if (lane == 0) {
            result = SectorResult{};
            if (p.correction_limit) store_path_conv(storage.path_conv + slot, INT_MAX);
        }
        bool nonzero = false;
        for (int d = lane; d < p.detectors; d += Group::width)
            nonzero |= (target[d] ^ p.shift[d]) != 0;
        const bool zero = !Group::any(nonzero);
        if (zero) {
            for (std::size_t w = lane; w < words; w += Group::width)
                best[w] = 0;
            if (lane == 0)
                result = SectorResult{SectorRoute::ZeroSyndrome, true, -1, -1, 0};
            if (!p.negative) {
                if (lane == 0) result.proved = true;  // answered without BP: nothing to repair
                if constexpr (Resumable) if (lane == 0) {
                    result.paths_started = 1;
                    segments.flags[slot] = SegmentState::Initialized | SegmentState::Done;
                    segments.cursor[slot] = p.schedule_ptr[path + 1];
                }
                return;
            }
        }
        Group::sync();
        for (int s = 0; s < 2; ++s)
            prepare_local_target<Group>(p, p.sector[s], target, local_target[s]);
        if constexpr (Resumable) {
            flags |= SegmentState::Initialized;
            if (lane == 0) result.paths_started = 1;
            for (std::size_t w = lane; w < words; w += Group::width) best[w] = threshold[w] = 0;
        }
    }
    bool path_valid = Resumable && (flags & SegmentState::PathValid);
    bool cut = false;  // the limit stopped this path
    // The local proofs that stand (kMarginalChunk > 1): bit s, sector s's is known; bit 2 + s, its value. A visit's prior
    // installation and each iteration void sector s's.
    [[maybe_unused]] unsigned proofs = 0;
    if constexpr (Resumable) if (!initialize) visit_index = segments.cursor[slot];
    for (; visit_index < p.schedule_ptr[path + 1]; ++visit_index) {
        const auto visit = p.schedule[visit_index];
        const int s = visit.sector;
        Graph<Real> g = p.sector[s];
        exchange.rule_tables(g, s, path);
        bool pending = Resumable && (flags & SegmentState::Pending);
        // A hard path paused before this visit's prior: import the source sector's auxiliary solve, then install.
        bool resumed = false;
        if constexpr (Exchange::per_path) if (pending) {
            const int source = 1 - s, columns = p.sector[source].columns;
            if (sector_pointer<Code>(segments.active, source)[slot] && sector_pointer<Code>(segments.satisfied, source)[slot]) {
                auto *row = sector_pointer<Code>(segments.hard, source) + slot * columns;
                for (int column = lane; column < columns; column += Group::width)
                    row[column] = sector_pointer<Code>(segments.correction, source)[slot * columns + column];
                flags |= SegmentState::Satisfied0 << source;
            }
            flags &= ~SegmentState::Pending;
            pending = false;
            resumed = true;
            Group::sync();
        }
        if (!pending) {
#ifdef LDPC_SECTOR_HISTORY_INSTANTIATION
            if constexpr (History::enabled) history.template reset<Group>(s, slot);
#endif
            if constexpr (Resumable)
                flags &= ~((SegmentState::Known0 | SegmentState::Satisfied0 | SegmentState::Attempted0) << s);
            if constexpr (kMarginalChunk > 1) proofs &= ~(5U << s);
            // The frame held the first opening visit's transforms. The visit publishes for every parent in a group.
            if constexpr (LanesByParent && !BySign)
                if (opening && visit_index == p.schedule_ptr[path] + 2)
                    for (int k = lane; k < g.outsiders; k += Group::width) pub(s)[g.outside[k]] = 0;
            if (!visit.marginal && !hard_path && !(SlotFrames && Exact))
                for (int j = lane; j < p.parents; j += Group::width) {
                    if (coded) {
                        const int prior = int(code->lambda[j]) + PathCode::value(qpub(1 - s)[j]);
                        const int limit = code->table->C;
                        code_cavity[j] = CavityCode(max(-limit, min(prior, limit)));
                    } else cavity[j] = clip(add_rn(p.prior[j], pub(1 - s)[j]), cap);
                }
            if constexpr (BySign)
                if (!visit.marginal && !hard_path)
                    for (std::size_t w = lane; w < words; w += Group::width)
                        threshold[w] = reinterpret_cast<const unsigned *>(pub(s))[g.columns + w];
            Group::sync();
            // The certified source row of a hard consuming visit: the source's local proof, else its auxiliary
            // solve. The visit pauses for that solve whenever the source sector has a repair, so every live path
            // of a launch waits at the same visit and the host's stage runs the sectors their pauses name. A
            // path whose only pause this is continues when its local proof already certifies the source row:
            // the stage would copy that row and solve nothing, and no later stage of the path needs alignment.
            const std::uint8_t *row = nullptr;
            Real *last = nullptr;
            if constexpr (Exchange::per_path) if (hard_path) {
                const int source = 1 - s;
                const bool certified = exchange.sole_pause(path) && (flags & (SegmentState::Satisfied0 << source));
                if (!visit.marginal && !resumed && exchange.solver[source] && !certified) {
                    if (lane == 0) {
                        segments.flags[slot] = flags | SegmentState::Pending | (path_valid ? SegmentState::PathValid : 0U);
                        segments.cursor[slot] = visit_index;
                    }
                    return;
                }
                if (!visit.marginal && (flags & (SegmentState::Satisfied0 << source)))
                    row = sector_pointer<Code>(segments.hard, source) + slot * p.sector[source].columns;
                if (row) exchange.template reach<Group>(s, row, p.sector[source].original_columns, residual, g.original_columns);
                if (exchange.prior[s]) last = exchange.prior[s] + posterior_slot * g.columns;
            }
            // A sparse warm consuming visit of a hard path refolds only the columns whose prior changed.
            const bool sparse = last && !visit.marginal && exchange.warm(p, path) && !visit.initial;
            for (int factor = lane; factor < g.columns; factor += Group::width) {
                const int group = g.factor_order[factor];
                if constexpr (Coded) if (coded && !hard_path) {
                    int value = 0;
                    if (group < g.original_columns) {
                        if (visit.marginal) value = code->alpha0[s][group];
                        else if (!Exact) {
                            int minimum = code->table->C;
                            unsigned parity = 0;
                            for (int e = g.groups[group]; e < g.groups[group + 1]; ++e) {
                                const int x = code_cavity[g.parents[e]];
                                minimum = min(x < 0 ? -x : x, minimum);
                                parity ^= x <= 0;
                            }
                            value = parity ? -minimum : minimum;
                        } else if (g.groups[group + 1] - g.groups[group] == 1)
                            value = code_cavity[g.parents[g.groups[group]]];
                        else {
                            int sum = 0;
                            unsigned sign = 0, zeros = 0;
                            for (int e = g.groups[group]; e < g.groups[group + 1]; ++e) {
                                const int x = code_cavity[g.parents[e]];
                                sum += code_phi(*code, x);
                                zeros += x == 0;
                                sign ^= x < 0;
                            }
                            const int magnitude = zeros ? 0 : code->table->inv(sum);
                            value = sign ? -magnitude : magnitude;
                        }
                    }
                    post[s][group] = install_code_prior(p, numeric, g, group, messages[s], value,
                                                       exchange.warm(p, path) && !visit.initial);
                    continue;
                }
                Real value;
                if (group >= g.original_columns)
                    value = 0;  // deterministic auxiliary: no independent physical prior
                else if (hard_path)
                    value = exchange.lowered(s, group, path, row && residual[group] ? row : nullptr);
                else if (visit.marginal)
                    value = g.alpha0[group];
                else if (!Exact) {
                    Real minimum = std::numeric_limits<Real>::max();
                    unsigned parity = 0;
                    for (int e = g.groups[group]; e < g.groups[group + 1]; ++e) {
                        const Real x = cavity[g.parents[e]];
                        minimum = vmin(local_abs(x), minimum);
                        parity ^= x <= 0;
                    }
                    const Real magnitude = vmin(minimum, cap);
                    value = parity ? -magnitude : magnitude;
                } else if constexpr (SlotFrames)
                    value = install_slots<BySign>(p, g, factor, g.groups[group + 1] - g.groups[group], pub(1 - s), cavity,
                                                  BySign ? reinterpret_cast<int *>(pub(s)) + factor : nullptr);
                else {
                    if (g.groups[group + 1] - g.groups[group] == 1)
                        value = cavity[g.parents[g.groups[group]]];
                    else {
                        Sum sum = 0;
                        unsigned sign = 0, zeros = 0;
                        // Only the sum runs in order: a chunk's loads and transforms overlap.
                        for (int e = g.groups[group]; e < g.groups[group + 1]; e += kExactChunk) {
                            const int count = min(kExactChunk, g.groups[group + 1] - e);
                            int j[kExactChunk];
                            Real x[kExactChunk];
                            Sum phi[kExactChunk];
#pragma unroll
                            for (int k = 0; k < kExactChunk; ++k)
                                if (k < count) j[k] = g.parents[e + k];
#pragma unroll
                            for (int k = 0; k < kExactChunk; ++k)
                                if (k < count) x[k] = cavity[j[k]];
#pragma unroll
                            for (int k = 0; k < kExactChunk; ++k)
                                if (k < count) phi[k] = x[k] == 0 ? Sum(INFINITY) : exact_phi<Lane>(local_abs(x[k]));
#pragma unroll
                            for (int k = 0; k < kExactChunk; ++k)
                                if (k < count) {
                                    if constexpr (StoreSums) {
                                        prefix[j[k]] = sum;
                                        cavity_phi[j[k]] = phi[k];
                                    }
                                    if (x[k] == 0)
                                        ++zeros;
                                    else {
                                        sum = add_rn(sum, phi[k]);
                                        sign ^= x[k] < 0;
                                    }
                                }
                        }
                        const Real mag = vmin(Real(exact_phi<Lane>(sum)), p.cap);
                        value = zeros ? 0 : sign ? -mag : mag;
                    }
                }
                if (last) {
                    const bool kept = sparse && value == last[group];
                    last[group] = value;
                    if (kept) continue;
                }
                post[s][group] = install_prior(p, numeric, g, group, messages[s], value,
                                               exchange.warm(p, path) && !visit.initial);
            }
            if (!exchange.warm(p, path) || visit.initial)
                for (int e = lane; e < g.edges; e += Group::width)
                    messages[s][e] = 0;
            Group::sync();
            // A warm prior reinstall can change every P-R, even when priors are
            // fixed. Cache lifetime is one visit; no previous rounding history is reused.
            if (exchange.vertical(g, path)) {
                rebuild_vertical_cache<Group>(p, numeric, g, post[s], messages[s], local_target[s], cache);
                if constexpr (CaptureWork) if (lane == 0) result.vertical.build_edges += unsigned(g.edges);
            }
            bool proof_known = false, proof = false;
            [[maybe_unused]] bool left = false;
            for (int iteration = 0; iteration < visit.iterations;) {
                ++iteration;
                if constexpr (kMarginalChunk > 1) proofs &= ~(5U << s);
                if constexpr (Preempt) {
                    if (exchange.vertical(g, path)) {
                        const VisitStop stop{p.arrival ? storage.path_conv + shot * p.paths : nullptr, path,
                                             p.correction_limit, p.checkpoints};
                        left = iteration_vertical_preempt<Group, CaptureWork>(p, numeric, g, path, post[s],
                            messages[s], local_target[s], cache, saved, dirty, result, stop);
                        if (left) break;
                    } else
                        run_iteration<Group, NodeWaves, CaptureWork>(p, numeric, g, path, post[s], messages[s], local_target[s], result, cache, saved, dirty, false);
                } else
                    run_iteration<Group, NodeWaves, CaptureWork>(p, numeric, g, path, post[s], messages[s], local_target[s], result, cache, saved, dirty,
                                                                   exchange.vertical(g, path));
                // llr_history = round_minimum: a floating history folds on the walk of the local proof.
                Code *folded = nullptr;
#ifdef LDPC_SECTOR_HISTORY_INSTANTIATION
                if constexpr (History::enabled)
                    history.template fold<Group>(s, posterior_slot, slot, g.columns, post[s], visit_index, iteration);
                else if constexpr (std::is_same_v<Code, Real>)
#else
                if constexpr (std::is_same_v<Code, Real>)
#endif
                    if (storage.history[s]) folded = storage.history[s] + posterior_slot * g.columns;
                const bool due = p.check_interval > 0 && iteration % p.check_interval == 0;
                if (due || folded) {
                    const bool ok = local_proof<Group>(g, post[s], local_target[s], parity, folded, iteration == 1);
                    if constexpr (kMarginalChunk > 1) proofs |= (1U | unsigned(ok) << 2) << s;
                    if constexpr (Resumable) { proof_known = true; proof = ok; }
                    if (ok && due) break;
                } else if constexpr (Resumable) proof_known = false;
            }
            // Left early (iteration_vertical_preempt): K lower paths converged, so this path stops as if cut at a
            // checkpoint.
            if constexpr (Preempt)
                if (left) {
                    cut = true;
                    break;
                }
            if constexpr (Resumable) {
                bool invalid = false;
                auto *hard = sector_pointer<Code>(segments.hard, s) + slot * g.columns;
                for (int column = lane; column < g.columns; column += Group::width) {
                    const Code value = post[s][column];
                    if constexpr (std::is_floating_point_v<Code>) invalid |= !isfinite(value);
                    hard[column] = value <= 0;
                }
                Group::sync();
                if (std::is_floating_point_v<Code> && Group::any(invalid)) {
                    if (lane == 0) {
                        atomicExch(error, 1);
                        segments.flags[slot] = flags | SegmentState::Done;
                    }
                    return;
                }
                if (!proof_known) proof = local_proof<Group>(g, post[s], local_target[s], parity);
                flags |= SegmentState::Known0 << s;
                if (proof) flags |= SegmentState::Satisfied0 << s;
                // Every intervisit visit pauses here (BP complete; it has not published yet). The float MinSum family
                // pauses unconditionally, which frees registers; elsewhere the test on the cursor, never null in a
                // segmented launch, keeps the in-kernel publication path the compiler allocates for, where an
                // unconditional return costs registers. A per-path exchange launch has no
                // intervisit repair and runs on.
                constexpr bool keyed = std::is_same_v<Real, float> && Interface == SectorInterfaceRule::MinSum;
                if (!Exchange::per_path && (keyed || segments.cursor)) {
                    if (lane == 0) {
                        segments.flags[slot] = flags | SegmentState::Pending | (path_valid ? SegmentState::PathValid : 0U);
                        segments.cursor[slot] = visit_index;
                    }
                    return;
                }
            }
        } else if constexpr (Resumable) {
            // The solver owns the same local matrix and target proof.
            // Import all columns, including auxiliaries, before publication. Only the
            // pending visit's own sector's solver I/O is read: the host launches a
            // stage's chain for a sector only when some path pauses on it.
            if ((p.proof_sector < 0 || s == p.proof_sector) && sector_pointer<Code>(segments.active, s)[slot] && sector_pointer<Code>(segments.satisfied, s)[slot]) {
                auto *hard = sector_pointer<Code>(segments.hard, s) + slot * g.columns;
                for (int column = lane; column < g.columns; column += Group::width)
                    hard[column] = sector_pointer<Code>(segments.correction, s)[slot * g.columns + column];
                flags |= SegmentState::Satisfied0 << s;
            }
            flags &= ~SegmentState::Pending;
            Group::sync();
        }
        const bool by_parent = LanesByParent && visit.marginal && Exact && !hard_path;
        const bool by_slot = SlotFrames && !visit.marginal && Exact && !hard_path;
        if constexpr (SlotFrames)
            if (by_slot)
                publish_slots<Group, BySign>(p, numeric, g, messages[s], cavity, pub(BySign ? 1 - s : s),
                                             BySign ? reinterpret_cast<const int *>(pub(s)) : nullptr, s == 0, threshold);
        const int opened = opening && visit_index < p.schedule_ptr[path] + 2 ? int(visit_index - p.schedule_ptr[path]) + 1 : 0;
        if constexpr (LanesByParent)
            if (by_parent) {
                // The first opening visit's transforms wait in its own sector's frame, the others' in the idle cavity.
                float *transforms = opened == 1 ? pub(s) : cavity;
                marginal_transforms<Group>(p, numeric, g, messages[s], transforms);
                if (opened == 2) {
                    const float *const both[2] = {s ? pub(0) : transforms, s ? transforms : pub(1)};
                    publish_marginals<Group, BySign>(
                        p, both, s, pub(s), threshold,
                        BySign ? reinterpret_cast<unsigned *>(pub(1 - s)) + p.sector[1 - s].columns : nullptr);
                } else if (!opened)
                    publish_marginal<Group>(p, g, transforms, pub(s));
            }
        // Two lanes share each degree-two factor: one ordered CSC beta fold,
        // then independent exclusion transforms and publication stores. Every
        // active pair executes its own masked shuffle; no reduction association
        // is changed, and no parent occurs in two groups of this sector. A hard path publishes nothing.
        // On slot frames the walks above take every exact path.
        for (int factor = lane / 2; factor < (hard_path || by_parent || by_slot ? 0 : g.pair_factors); factor += Group::width / 2) {
            if constexpr (SlotFrames) __builtin_assume(!Exact);
            const int group = g.factor_order[factor], begin = g.groups[group];
            const int side = lane & 1, j = g.parents[begin + side];
            const unsigned pair_mask = 3U << ((lane & 31) & ~1);
            if constexpr (Coded) if (coded) {
                int ev = side == 0 ? code_evidence(p, numeric, g, group, messages[s], *code) : 0;
                ev = __shfl_sync(pair_mask, ev, 0, 2);
                const int other_value = visit.marginal ? 0 : code_cavity[g.parents[begin + 1 - side]];
                CavityCode magnitude;
                if (!Exact) {
                    const int exclusion = visit.marginal ? int(code->exclusion[s][j])
                                                        : (other_value < 0 ? -other_value : other_value);
                    const unsigned negative = visit.marginal ? code->negative[s][j] : unsigned(other_value <= 0);
                    magnitude = PathCode::encode(min(ev < 0 ? -ev : ev, exclusion), negative ^ unsigned(ev <= 0));
                } else if (ev == 0) magnitude = 0;
                else if (visit.marginal) {
                    const unsigned negative = code->negative[s][j];
                    magnitude = negative & 2U ? 0
                        : code->inverse(code->excl_phi[s][j] + code_phi(*code, ev), unsigned(ev < 0) ^ (negative & 1U));
                } else {
                    magnitude = other_value == 0 ? 0 : code->inverse(code_phi(*code, ev) + code_phi(*code, other_value),
                                                               unsigned(ev < 0) ^ unsigned(other_value < 0));
                }
                qpub(s)[j] = magnitude;
                continue;
            }
            Real evidence = 0;
            if (side == 0) {
                evidence = add_check_messages(p, numeric, g, group, messages[s]);
                if constexpr (ProvesFinite)
                    if (!isfinite(Real(post[s][group])) || !isfinite(evidence)) atomicExch(error, 1);
            }
            evidence = __shfl_sync(pair_mask, evidence, 0, 2);
            const Real ev = clip(evidence, cap);
            Real magnitude;
            if (!Exact) {
                const Real other_value = visit.marginal ? 0 : cavity[g.parents[begin + 1 - side]];
                const Real exclusion = !visit.marginal ? local_abs(other_value)
                    : g.exclusion[j];
                const unsigned negative = !visit.marginal ? unsigned(other_value <= 0)
                    : g.exclusion_negative[j];
                magnitude = vmin(vmin(local_abs(evidence), exclusion), cap);
                if (negative ^ unsigned(evidence <= 0)) magnitude = -magnitude;
            } else if (ev == 0) magnitude = 0;
            else if (visit.marginal) {
                const Real eph = initial_phi(local_abs(ev));
                magnitude = vmin(initial_phi(add_rn(eph, g.exclusion[j])), p.cap);
                if (unsigned(ev < 0) ^ g.exclusion_negative[j]) magnitude = -magnitude;
            } else {
                const int other_parent = g.parents[begin + 1 - side];
                const Real other_value = cavity[other_parent];
                const Sum ev_phi = exact_phi<Lane>(local_abs(ev));
                // Literal prefix + reverse suffix evaluation of the general
                // loop: retain its leading zero additions and zero skip.
                Sum rest;
                if constexpr (Rebuild) {
                    // The second parent's prefix is the first's transform added to zero.
                    const Sum other_phi = other_value == 0 ? Sum(0) : exact_phi<Lane>(local_abs(other_value));
                    rest = side ? add_rn(other_value == 0 ? Sum(0) : add_rn(Sum(0), other_phi), ev_phi)
                        : add_rn(Sum(0), other_value == 0 ? ev_phi : add_rn(ev_phi, other_phi));
                } else
                    rest = side ? add_rn(prefix[j], ev_phi)
                        : add_rn(Sum(0), other_value == 0 ? ev_phi : add_rn(ev_phi, cavity_phi[other_parent]));
                magnitude = other_value == 0 ? 0 : vmin(Real(exact_phi<Lane>(rest)), p.cap);
                if (other_value != 0 && (unsigned(ev < 0) ^ unsigned(other_value < 0))) magnitude = -magnitude;
            }
            pub(s)[j] = magnitude;
        }
        for (int factor = g.pair_factors + lane; factor < (hard_path || by_parent || by_slot ? 0 : g.columns); factor += Group::width) {
            if constexpr (SlotFrames) __builtin_assume(!Exact);
            const int group = g.factor_order[factor];
            if constexpr (Coded) if (coded) {
                const int begin = g.groups[group], end = g.groups[group + 1];
                const int ev = code_evidence(p, numeric, g, group, messages[s], *code);
                int low = code->table->C, second = low, total = 0;
                unsigned parity = 0, strict_parity = 0, zeros = 0;
                if (!visit.marginal) {
                    if (Exact && end - begin > 1 && ev != 0) {
                        total = code_phi(*code, ev);
                        strict_parity = ev < 0;
                    }
                    for (int e = begin; e < end; ++e) {
                        const int value = code_cavity[g.parents[e]];
                        if (!Exact) {
                            const int magnitude = value < 0 ? -value : value;
                            second = min(max(magnitude, low), second);
                            low = min(magnitude, low);
                            parity ^= value <= 0;
                        } else {
                            zeros += value == 0;
                            strict_parity ^= value < 0;
                            total += code_phi(*code, value);
                        }
                    }
                }
                const int ev_phi = Exact && visit.marginal && end - begin > 1 && ev != 0 ? code_phi(*code, ev) : 0;
                if constexpr (kMarginalChunk > 1)
                    if (Exact && visit.marginal && end - begin > 1 && ev != 0) {
                        for (int top = end; top > begin; top -= kMarginalChunk) {
                            const int count = min(kMarginalChunk, top - begin);
                            int j[kMarginalChunk], sum[kMarginalChunk];
                            unsigned negative[kMarginalChunk];
#pragma unroll
                            for (int k = 0; k < kMarginalChunk; ++k)
                                if (k < count) j[k] = g.parents[top - 1 - k];
#pragma unroll
                            for (int k = 0; k < kMarginalChunk; ++k)
                                if (k < count) {
                                    negative[k] = code->negative[s][j[k]];
                                    sum[k] = code->excl_phi[s][j[k]] + ev_phi;
                                }
#pragma unroll
                            for (int k = 0; k < kMarginalChunk; ++k)
                                if (k < count) {
                                    const CavityCode magnitude = negative[k] & 2U ? 0
                                        : code->inverse(sum[k], unsigned(ev < 0) ^ (negative[k] & 1U));
                                    qpub(s)[j[k]] = magnitude;
                                }
                        }
                        continue;
                    }
                for (int e = end; e-- > begin;) {
                    const int j = g.parents[e], value = visit.marginal ? 0 : code_cavity[j];
                    CavityCode magnitude;
                    if (!Exact) {
                        const int absolute = value < 0 ? -value : value;
                        const int exclusion = visit.marginal ? int(code->exclusion[s][j]) : (absolute == low ? second : low);
                        const unsigned negative = visit.marginal ? code->negative[s][j] : parity ^ unsigned(value <= 0);
                        magnitude = PathCode::encode(min(ev < 0 ? -ev : ev, exclusion), negative ^ unsigned(ev <= 0));
                    } else if (end - begin == 1)
                        magnitude = PathCode::encode(ev < 0 ? -ev : ev, unsigned(ev < 0));
                    else if (ev == 0) magnitude = 0;
                    else if (visit.marginal) {
                        const unsigned negative = code->negative[s][j];
                        magnitude = negative & 2U ? 0
                            : code->inverse(code->excl_phi[s][j] + ev_phi, unsigned(ev < 0) ^ (negative & 1U));
                    } else {
                        // The table bounds the group and its evidence to int32, so exclusion is exact.
                        const int rest = total - code_phi(*code, value);
                        magnitude = zeros - unsigned(value == 0) ? 0
                            : code->inverse(rest, strict_parity ^ unsigned(value < 0));
                    }
                    qpub(s)[j] = magnitude;
                }
                continue;
            }
            Real low = std::numeric_limits<Real>::max(), second = std::numeric_limits<Real>::max();
            unsigned parity = 0;
            const int begin = g.groups[group], end = g.groups[group + 1];
            if (!Exact && !visit.marginal) {
                for (int e = begin; e < end; ++e) {
                    const Real value = cavity[g.parents[e]], magnitude = local_abs(value);
                    second = vmin(vmax(magnitude, low), second);
                    low = vmin(magnitude, low);
                    parity ^= value <= 0;
                }
            }
            const Real evidence = add_check_messages(p, numeric, g, group, messages[s]);
            if constexpr (ProvesFinite)
                if (!isfinite(Real(post[s][group])) || !isfinite(evidence)) atomicExch(error, 1);
            Sum suffix = 0;
            unsigned strict_parity = 0, zeros = 0;
            const Real ev = clip(evidence, cap);
            if constexpr (Rebuild)
                if (Exact && !visit.marginal && end - begin > 1 && ev != 0) {
                    // The prefixes a lane holds at once. It takes the factor's parents in runs of that many from
                    // the last, each run's prefixes by one fold from the factor's first parent; the first fold
                    // also counts the zeros and the signs. The suffix runs on across the runs.
                    constexpr int kPrefixRun = 16;
                    Sum before[kPrefixRun];
                    suffix = exact_phi<Lane>(local_abs(ev));
                    strict_parity = ev < 0;
                    for (int top = end; top > begin; top -= kPrefixRun) {
                        const int low = max(begin, top - kPrefixRun);
                        Sum sum = 0;
                        for (int e = begin; e < top; ++e) {
                            const Real x = cavity[g.parents[e]];
                            if (top == end) {
                                zeros += x == 0;
                                strict_parity ^= x < 0;
                            }
                            if (e >= low) before[e - low] = sum;
                            if (x != 0) sum = add_rn(sum, exact_phi<Lane>(local_abs(x)));
                        }
                        for (int e = top; e-- > low;) {
                            const int j = g.parents[e];
                            const Real value = cavity[j];
                            const Sum rest = add_rn(before[e - low], suffix);
                            if (value != 0) suffix = add_rn(suffix, exact_phi<Lane>(local_abs(value)));
                            const bool excluded = zeros - unsigned(value == 0);
                            Real magnitude = excluded ? 0 : vmin(Real(exact_phi<Lane>(rest)), p.cap);
                            if (!excluded && (strict_parity ^ unsigned(value < 0))) magnitude = -magnitude;
                            pub(s)[j] = magnitude;
                        }
                    }
                    continue;
                }
            if (Exact && !visit.marginal && end - begin > 1 && ev != 0) {
                suffix = exact_phi<Lane>(local_abs(ev));
                strict_parity = ev < 0;
                for (int e = begin; e < end; ++e) {
                    const Real x = cavity[g.parents[e]];
                    zeros += x == 0;
                    strict_parity ^= x < 0;
                }
            }
            if constexpr (ExactLaunch && !Coded && kExactChunk > 1)
                if (Exact && !visit.marginal && end - begin > 1 && ev != 0) {
                    // Only the suffix runs in order: a chunk's loads and transforms overlap.
                    for (int top = end; top > begin; top -= kExactChunk) {
                        const int count = min(kExactChunk, top - begin);
                        int j[kExactChunk];
                        Real value[kExactChunk];
                        Sum rest[kExactChunk], phi[kExactChunk];
#pragma unroll
                        for (int k = 0; k < kExactChunk; ++k)
                            if (k < count) j[k] = g.parents[top - 1 - k];
#pragma unroll
                        for (int k = 0; k < kExactChunk; ++k)
                            if (k < count) {
                                value[k] = cavity[j[k]];
                                rest[k] = prefix[j[k]];
                                phi[k] = cavity_phi[j[k]];
                            }
#pragma unroll
                        for (int k = 0; k < kExactChunk; ++k)
                            if (k < count) {
                                rest[k] = add_rn(rest[k], suffix);
                                if (value[k] != 0) suffix = add_rn(suffix, phi[k]);
                            }
#pragma unroll
                        for (int k = 0; k < kExactChunk; ++k)
                            if (k < count) {
                                const bool excluded = zeros - unsigned(value[k] == 0);
                                Real magnitude = excluded ? 0 : vmin(Real(exact_phi<Lane>(rest[k])), p.cap);
                                if (!excluded && (strict_parity ^ unsigned(value[k] < 0))) magnitude = -magnitude;
                                pub(s)[j[k]] = magnitude;
                            }
                    }
                    continue;
                }
            for (int e = end; e-- > begin;) {
                const int j = g.parents[e];
                const Real value = visit.marginal ? 0 : cavity[j];
                Real magnitude;
                if (!Exact) {
                    const Real exclusion = !visit.marginal ? (local_abs(value) == low ? second : low)
                        : g.exclusion[j];
                    const unsigned negative = !visit.marginal ? parity ^ unsigned(value <= 0)
                        : g.exclusion_negative[j];
                    magnitude = vmin(vmin(local_abs(evidence), exclusion), cap);
                    if (negative ^ unsigned(evidence <= 0))
                        magnitude = -magnitude;
                } else {
                    if (end - begin == 1)
                        magnitude = ev;
                    else if (ev == 0)
                        magnitude = 0;
                    else if (visit.marginal) {
                        const Real eph = initial_phi(local_abs(ev));
                        magnitude = vmin(
                            initial_phi(add_rn(eph, g.exclusion[j])),
                            p.cap);
                        if (unsigned(ev < 0) ^ g.exclusion_negative[j])
                            magnitude = -magnitude;
                    } else {
                        const Sum rest = add_rn(prefix[j], suffix);
                        if (value != 0)
                            suffix = add_rn(suffix, cavity_phi[j]);
                        magnitude = zeros - unsigned(value == 0)
                                        ? 0
                                        : vmin(Real(exact_phi<Lane>(rest)), p.cap);
                        if (!(zeros - unsigned(value == 0)) &&
                            (strict_parity ^ unsigned(value < 0)))
                            magnitude = -magnitude;
                    }
                }
                pub(s)[j] = magnitude;
            }
        }
        Group::sync();
        if (visit.checkpoint >= 0) {
            constexpr bool KeepProof = Resumable ? LanesByParent : kMarginalChunk > 1;
            const auto *hx = Resumable ? segments.hard[0] + slot * p.sector[0].columns : nullptr;
            const auto *hz = Resumable ? segments.hard[1] + slot * p.sector[1].columns : nullptr;
            // Three signed codes fit exactly in int32, with the same sign as their scaled sum.
            if (hard_path) prior_row<Group>(p, threshold);
            else if (opened == 2 || BySign) {}  // publish_marginals and publish_slots left the decisions
            else if (coded) {
                struct Codes { int prior, x, z; };
                pack_bits<Group>(p.parents, threshold,
                    [&](int j) { return Codes{code->lambda[j], qpub(0)[j], qpub(1)[j]}; }, [](const Codes &c) {
                        return c.prior + PathCode::value(CavityCode(c.x)) + PathCode::value(CavityCode(c.z)) < 0;
                    });
            } else {
                struct Sum3 { Real prior, x, z; };
                pack_bits<Group>(p.parents, threshold,
                    [&](int j) { return Sum3{p.prior[j], pub(0)[j], pub(1)[j]}; },
                    [](const Sum3 &t) { return add_rn(add_rn(t.prior, t.x), t.z) < 0; });
            }
            const bool valid = checkpoint<Group, Code, Real, Resumable, KeepProof>(
                p, target, path, visit.checkpoint, post[0], post[1], local_target[0], local_target[1],
                threshold, lift, residual, best, result, hx, hz, flags, kMarginalChunk > 1 ? &proofs : nullptr);
            path_valid |= valid;
            // Plan::first_stage: a path that proved nothing at checkpoint 0 keeps its proof-sector posterior there
            // and, priced, the other sector's publication.
            if (p.first_stage && visit.checkpoint == 0) {
                const int s = p.proof_sector;
                if (!valid) {
                    auto *frame = static_cast<Code *>(storage.stage0_post) + slot * p.sector[s].columns;
                    const Code *source = post[s];
#ifdef LDPC_SECTOR_HISTORY_INSTANTIATION
                    if constexpr (History::enabled)
                        source = repair_codes<Code>(history, s, posterior_slot, slot, p.sector[s].columns, source);
                    else if constexpr (std::is_same_v<Code, Real>)
#else
                    if constexpr (std::is_same_v<Code, Real>)
#endif
                        if (storage.history[s]) {
                            // A floating history keeps the final posterior beside its frame: the proof and the
                            // correction seed read the final state, the repair LLRs the history (save_first_stage).
                            source = storage.history[s] + posterior_slot * p.sector[s].columns;
                            auto *final_frame = static_cast<Code *>(storage.stage0_final) + slot * p.sector[s].columns;
                            for (int c = lane; c < p.sector[s].columns; c += Group::width) final_frame[c] = post[s][c];
                        }
                    for (int c = lane; c < p.sector[s].columns; c += Group::width) frame[c] = source[c];
#ifdef LDPC_SECTOR_HISTORY_INSTANTIATION
                    if constexpr (History::enabled)
                        for (int c = lane; c < p.sector[s].columns; c += Group::width)
                            history.checkpoint_final[slot * p.sector[s].columns + c] = post[s][c];
#endif
                    // A per-path exchange's frame may be the publication's own, where no later visit rewrites it, as
                    // on every path that decides by sign.
                    if (!BySign && p.priced && !hard_path &&
                        (!Exchange::per_path || storage.stage0_pub != reinterpret_cast<Real *>(storage.publication[1 - s]))) {
                        const auto saved = shot * p.soft_count + p.soft_index[path];
                        for (int j = lane; j < p.parents; j += Group::width)
                            storage.stage0_pub[saved * p.parents + j] = coded
                                ? PathCode::physical(qpub(1 - s)[j], code->step) : pub(1 - s)[j];
                    }
                }
                if (lane == 0) storage.stage0_saved[slot] = !valid;
            }
            // Concurrent first-valid paths (no prefix this launch): the selection
            // takes the lowest proved path, so a path records its proof and stops
            // once a lower path has one. A stale read only delays the stop.
            if (p.first_path && !p.prefix) {
                int lowest = 0;
                if (lane == 0)
                    lowest = path_valid ? atomicMin(storage.lowest_valid + shot, path)
                                        : atomicAdd(storage.lowest_valid + shot, 0);
                if (Group::broadcast(lowest) < path)
                    break;
            }
            // correction_limit: a path that may stop with a proof converges at this checkpoint (it counts for
            // every later one too); any other path stops once K paths have converged by this checkpoint, since it
            // could only converge after the shot's cutoff. A stale count only delays that stop. Under arrival the
            // count is the raced flag only: a path stops once K lower paths converged (it can no longer be
            // admitted), and the admission is decided in path order after the join.
            if (p.correction_limit) {
                int stop = 0;
                if (lane == 0) {
                    int *count = storage.conv_count + shot * p.checkpoints;
                    if (path_valid && visit.can_stop) {
                        store_path_conv(storage.path_conv + slot, visit.checkpoint);
                        if (p.arrival)
                            atomicAdd(count, 1);  // admission is in path order after the join
                        else
                            for (int c = visit.checkpoint; c < p.checkpoints; ++c)
                                atomicAdd(count + c, 1);
                    } else if (p.arrival)
                        stop = lower_converged(p, storage.path_conv, shot, path) >= p.correction_limit;
                    else
                        stop = atomicAdd(count + visit.checkpoint, 0) >= p.correction_limit;
                }
                if (Group::broadcast(stop)) {
                    cut = true;
                    break;
                }
            }
            if (path_valid && p.first_valid && visit.can_stop)
                break;
        }
    }
    if constexpr (Resumable) if (lane == 0) {
        segments.flags[slot] = flags | SegmentState::Done | (path_valid ? SegmentState::PathValid : 0U);
        segments.cursor[slot] = p.schedule_ptr[path + 1];
    }
    if (p.correction_limit && p.arrival && !path_valid && !cut && lane == 0)
        store_path_conv(storage.path_conv + slot, kArrivalRepair);
    if (!result.valid)
        for (std::size_t w = lane; w < words; w += Group::width)
            best[w] = threshold[w];
}
