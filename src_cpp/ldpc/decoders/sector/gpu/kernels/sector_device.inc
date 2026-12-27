// The device half of the CUDA sector decoder: the trajectory helpers and the
// kernels sector_decoder.cu launches (the trajectories, whole or one advance of
// a per-path exchange launch; the per-path and auxiliary repair admission, one problem a
// (shot, path), and the row repair's gather, one a (shot, row); the lift;
// finalise).
// Included inside sector_kernels.cuh's namespace, after the
// Plan<Real>/Graph<Real>/Storage<Real>/PhiOps records every signature here takes.
// Task shapes are explicitly instantiated once each; this fragment is not a
// standalone header. Repair/finalisation helpers compile only in the owner,
// beside host preparation and the PIMPL in sector_decoder.cu.
// Real is the physical interface and repair precision; Code independently
// selects floating or narrow integer local storage. Integer arithmetic delegates
// to the same policy as CPU, including ordered saturation and Q15 rounding.
// Uniform owners carry no local policy: these overloads retain direct kernel-
// parameter accesses. Only heterogeneous owners hold a typed policy across
// visits. Both use the same update and scheduling bodies below.
struct UniformNumerics {};
template <typename Code, bool PerPath, typename Real>
__device__ auto local_numerics(const Plan<Real> &p, int path) {
    if constexpr (!PerPath) return UniformNumerics{};
    else if constexpr (std::is_floating_point_v<Code>) return p.path_numerics[path].normalization;
    else if constexpr (std::is_same_v<Code, std::int16_t>) return p.path_numerics[path].q16;
    else return p.path_numerics[path].q8;
}
template <typename Code, typename Numeric, typename Real>
__device__ const auto &quantization(const Plan<Real> &p, const Numeric &numeric) {
    if constexpr (std::is_same_v<Numeric, UniformNumerics>) {
        if constexpr (std::is_same_v<Code, std::int16_t>) return p.q16;
        else return p.q8;
    } else return numeric;
}
template <typename Code, typename Numeric, typename Real>
__device__ auto incoming(const Plan<Real> &p, const Numeric &numeric, Code posterior, Code message) {
    if constexpr (std::is_floating_point_v<Code>) return sub_rn(posterior, message);
    else return int(quantization<Code>(p, numeric).incoming(posterior, message));
}
template <typename Code, typename Numeric, typename Real>
__device__ Code update_posterior(const Plan<Real> &p, const Numeric &numeric, Code posterior, Code message, Code old) {
    if constexpr (std::is_floating_point_v<Code>) return add_rn(posterior, sub_rn(message, old));
    else return quantization<Code>(p, numeric).update_posterior(posterior, message, old);
}
template <typename Code, typename Numeric, typename Real>
__device__ Real physical_value(const Plan<Real> &p, const Numeric &numeric, Code value) {
    if constexpr (std::is_floating_point_v<Code>) return value;
    else return quantization<Code>(p, numeric).template dequantize<Real>(value);
}
template <typename Code, typename Wide, typename Numeric, typename Real>
__device__ Code finish_message(const Plan<Real> &p, const Numeric &numeric,
                               Wide magnitude, bool negative, bool degree_one) {
    if constexpr (std::is_floating_point_v<Code>) {
        Real value;
        if constexpr (std::is_same_v<Numeric, UniformNumerics>)
            value = transform(magnitude, p, p.normalization);
        else value = transform(magnitude, p, numeric);
        return negative ? -value : value;
    } else return quantization<Code>(p, numeric).finish_min_sum(magnitude, negative, degree_one);
}
// Bit words over the parents (row_words): a warp ballots 32 consecutive parents into one word. `load(j)` reads what
// `test` decides on; a lane loads four of its parents before it decides them, so their reads overlap. An index past
// the last parent reads the last one and leaves its bit clear.
template <class Group, class Load, class Test>
__device__ __forceinline__ void pack_bits(int parents, unsigned *row, Load load, Test test) {
    constexpr int warps = Group::width / 32, ahead = 4;
    const int warp = Group::rank() >> 5, bit = Group::rank() & 31, words = int(row_words(parents));
    for (int first = warp; first < words; first += ahead * warps) {
        decltype(load(0)) held[ahead];
#pragma unroll
        for (int k = 0; k < ahead; ++k) held[k] = load(min(32 * (first + k * warps) + bit, parents - 1));
#pragma unroll
        for (int k = 0; k < ahead; ++k) {
            const int w = first + k * warps;
            const unsigned word = __ballot_sync(warp_mask, 32 * w + bit < parents && test(held[k]));
            if (bit == 0 && w < words) row[w] = word;
        }
    }
}
// f0 = [lambda < 0], the priors' own decisions.
template <class Group, typename Real>
__device__ void prior_row(const Plan<Real> &p, unsigned *row) {
    if (p.negative)
        pack_bits<Group>(p.parents, row, [&](int j) { return p.lambda[j]; }, [](double value) { return value < 0; });
    else
        for (std::size_t w = Group::rank(); w < row_words(p.parents); w += Group::width) row[w] = 0;
}
// Lanes flip distinct parents of a row and distinct or equal groups of a residual frame; either can share a word.
__device__ inline void flip_parent(unsigned *row, int j) { atomicXor(row + (j >> 5), 1U << (j & 31)); }
__device__ inline void flip_byte(std::uint8_t *u, int a) {
    atomicXor(reinterpret_cast<unsigned *>(u) + (a >> 2), 1U << 8 * (a & 3));
}
// The parent whose bit alone separates two rows ranks the row without it first, as the parents' bytes would rank.
__device__ inline bool precedes(unsigned a, unsigned b) { return ((a ^ b) & (0U - (a ^ b)) & b) != 0; }
// sum_j lambda_j over a row's parents in ascending order, on one warp: it marks the nonzero words 32 at a time and its
// lane zero, which alone holds the sum, adds their entries.
template <typename Real>
__device__ double row_cost(const Plan<Real> &p, const unsigned *row, int lane) {
    const int words = int(row_words(p.parents));
    double cost = 0;
    for (int first = 0; first < words; first += 32) {
        unsigned nonzero = __ballot_sync(warp_mask, first + lane < words && row[first + lane] != 0);
        if (lane == 0)
            for (; nonzero; nonzero &= nonzero - 1) {
                const int w = first + __ffs(nonzero) - 1;
                for (unsigned selected = row[w]; selected; selected &= selected - 1)
                    cost = __dadd_rn(cost, p.lambda[32 * w + __ffs(selected) - 1]);
            }
    }
    return cost;
}
template <class Group>
__device__ void clear_bytes(std::uint8_t *u, std::size_t bytes) {
    for (std::size_t w = Group::rank(); w < bytes / 4; w += Group::width) reinterpret_cast<unsigned *>(u)[w] = 0;
    Group::sync();
}
// A * row: each group's parity of its parents' decisions, both sectors in residual order (X groups, then Z groups) in
// the residual frame `u`. A parent lies in at most one group a sector, so the row's set bits name every group they
// flip; Fold XORs into u. `Rows` flips each such group's original rows with it, which leaves H * row in the second part
// of the frame, sector 0's rows first. The caller joins before u is read.
template <class Group = SectorWarpGroup, bool Fold = false, bool Rows = false, typename Real>
__device__ void project_groups(const Plan<Real> &p, const unsigned *row, std::uint8_t *u) {
    if constexpr (!Fold) clear_bytes<Group>(u, Rows ? residual_bytes(p) : group_bytes(p.groups));
    for (std::size_t w = Group::rank(); w < row_words(p.parents); w += Group::width)
        for (unsigned set = row[w]; set; set &= set - 1)
            for (int s = 0, base = 0, first = 0; s < 2;
                 base += p.sector[s].original_columns, first += p.sector[s].proof_rows, ++s) {
                const Graph<Real> &g = p.sector[s];
                const int item = g.group_terms[32 * w + __ffs(set) - 1].item;
                if (!item) continue;
                const int a = (item < 0 ? -item : item) - 1;
                flip_byte(u, base + a);
                if constexpr (Rows)
                    for (int k = g.proof_ptr[a]; k < g.proof_ptr[a + 1]; ++k)
                        flip_byte(u + group_bytes(p.groups), first + g.proof_ind[k]);
            }
}
// The original-syndrome proof H f XOR shift == target, through the factorisation H_s = Hbar_s A_s that the model verifies
// at construction, from the set parents alone. It leaves A f in `u`, the trajectory's residual scratch, which no lane of
// the caller reads or writes before this call's barriers or without one behind them. `sector_bad`: whether this lane's
// rows of the proof sector alone fail.
template <class Group = SectorWarpGroup, typename Real>
__device__ bool original_proof(const Plan<Real> &p, const std::uint8_t *target, const unsigned *row, std::uint8_t *u,
                               bool *sector_bad = nullptr) {
    project_groups<Group, false, true>(p, row, u);
    Group::sync();
    const std::uint8_t *parity = u + group_bytes(p.groups);
    bool bad = false;
    for (int s = 0; s < 2; parity += p.sector[s].proof_rows, ++s) {
        const Graph<Real> &g = p.sector[s];
        bool mine = false;
        for (int r = Group::rank(); r < g.proof_rows; r += Group::width) {
            const int detector = g.proof_detectors[r];
            mine |= (parity[r] ^ p.shift[detector] ^ target[detector]) != 0;
        }
        bad |= mine;
        if (sector_bad && s == p.proof_sector) *sector_bad = mine;
    }
    return !Group::any(bad);
}
// Prepare once per trajectory: the physical target remains immutable, row-XOR
// operations run in their recorded order, and auxiliary definitions target zero.
template <class Group = SectorWarpGroup, typename Real>
__device__ void prepare_local_target(const Plan<Real> &p, const Graph<Real> &g,
                                      const std::uint8_t *original, std::uint8_t *target) {
    for (int r = Group::rank(); r < g.rows; r += Group::width) {
        const int detector = g.detectors[r];
        target[r] = detector < 0 ? 0 : original[detector] ^ p.shift[detector];
    }
    Group::sync();
    if (Group::rank() == 0)
        for (int i = 0; i < g.row_xor_count; ++i) {
            const auto step = g.row_xors[i];
            target[step.target] ^= target[step.source];
        }
    Group::sync();
}
// H * decisions == target on a sector's local rows, a decision being a posterior at or below zero. Few are set, so the
// lane that finds one flips its rows in `parity`, a scratch of a byte a row in whole words, and no lane walks a row.
// The same walk folds an iteration's posterior into `history` (decoders/core/llr_history.hpp), where there is one: the
// `first` iteration copies, a later one stores what is strictly smaller.
template <class Group = SectorWarpGroup, typename Code, typename Real>
__device__ bool local_proof(const Graph<Real> &g, const Code *posterior, const std::uint8_t *target, std::uint8_t *parity,
                            Code *history = nullptr, bool first = true) {
    constexpr int ahead = 4;
    clear_bytes<Group>(parity, group_bytes(g.rows));
    for (int base = Group::rank(); base < g.columns; base += ahead * Group::width) {
        Code value[ahead], held[ahead];
#pragma unroll
        for (int k = 0; k < ahead; ++k) {
            const int column = min(base + k * Group::width, g.columns - 1);
            value[k] = posterior[column];
            if (history && !first) held[k] = history[column];
        }
#pragma unroll
        for (int k = 0; k < ahead; ++k) {
            const int column = base + k * Group::width;
            if (column >= g.columns) break;
            if (history && (first || value[k] < held[k])) history[column] = value[k];
            if (value[k] <= 0)
                for (int e = g.csc_ptr[column]; e < g.csc_ptr[column + 1]; ++e) flip_byte(parity, g.csc_row[e]);
        }
    }
    Group::sync();
    bool bad = false;
    for (int r = Group::rank(); r < g.rows; r += Group::width) bad |= parity[r] != target[r];
    return !Group::any(bad);
}
// Sector s's local proof where `proofs` keeps the proofs that stand (bit s: known, bit 2 + s: its value, clear
// while unknown): the kept value, else the proof, which is then kept.
template <class Group = SectorWarpGroup, typename Code, typename Real>
__device__ bool kept_local_proof(const Graph<Real> &g, const Code *posterior, const std::uint8_t *target,
                                 std::uint8_t *parity, unsigned *proofs, int s) {
    const bool ok = *proofs >> s & 1U ? bool(*proofs >> (2 + s) & 1U) : local_proof<Group>(g, posterior, target, parity);
    *proofs |= (1U | unsigned(ok) << 2) << s;
    return ok;
}
// Ranks by (tier, cost, content): a candidate certifying the logical sector alone (`sector_only`) ranks after
// every whole-syndrome proof.
template <class Group = SectorWarpGroup, typename Real>
__device__ bool cheaper(const Plan<Real> &p, const unsigned *row, const unsigned *best,
                        double cost, bool sector_only, const SectorResult &result) {
    const int lane = Group::rank();
    // Snapshot before any lane can publish a replacement result. A uniform
    // decision also keeps every lane present for the cooperative tie scan.
    const int state = Group::broadcast(lane == 0 ? int(result.valid) | int(result.sector_only) << 1 : 0);
    const double incumbent = Group::broadcast(lane == 0 ? result.cost : 0);
    if (!(state & 1))
        return true;
    if ((state >> 1) != int(sector_only))
        return !sector_only;
    if (cost < incumbent)
        return true;
    if (cost != incumbent)
        return false;
    // A tie usually repeats the incumbent's row, so the scan reads it all: every lane at once, the lowest differing
    // word deciding.
    unsigned at = UINT_MAX;
    for (unsigned w = lane; w < row_words(p.parents); w += Group::width)
        if (row[w] != best[w]) {
            at = w;
            break;
        }
    at = __reduce_min_sync(warp_mask, at);
    if constexpr (Group::width > 32) {
        __shared__ unsigned scratch;
        unsigned &lowest = *Group::leader(&scratch);
        if (lane == 0) lowest = UINT_MAX;
        Group::sync();
        if ((lane & 31) == 0 && at != UINT_MAX) atomicMin(&lowest, at);
        Group::sync();
        at = lowest;
    }
    // Every lane has read best[at] before consider() overwrites it, so no lane reads a copied word and every lane
    // takes the same branch. A wider group's broadcast holds that barrier; a warp's is a shuffle, which orders no
    // memory access and which the compiler drops for a value all lanes share.
    const bool wins = at != UINT_MAX && precedes(row[at], best[at]);
    if constexpr (Group::width == 32) Group::sync();
    return Group::broadcast(int(wins)) != 0;
}
// Offer `row` to the incumbent. A whole-syndrome proof costs sum_j lambda_j row_j; a logical-sector proof
// (SectorOnly) `row` = the canonical lift of `u`, sector s's group bits, and costs sum_{u_a = 1} alpha0_{s,a}.
// Both sums run in double in ascending index order.
template <class Group = SectorWarpGroup, bool SectorOnly = false, typename Real>
__device__ void consider(const Plan<Real> &p, const unsigned *row, unsigned *best,
                         SectorResult &result, SectorRoute route, int path, int checkpoint,
                         const std::uint8_t *u = nullptr) {
    const int lane = Group::rank();
    const Graph<Real> &g = p.sector[SectorOnly ? p.proof_sector : 0];
    const int count = g.original_columns;
    double cost = 0;
    if constexpr (!SectorOnly) {
        if (lane < 32) cost = row_cost(p, row, lane);
    } else if constexpr (Group::width == 32) {
        for (int first = 0; first < count; first += 32) {
            const int j = first + lane;
            auto selected = __ballot_sync(warp_mask, j < count && u[j]);
            // Skip zero entries cooperatively; selected entries are still added
            // by lane zero in the exact ascending order.
            if (lane == 0)
                while (selected) {
                    const int bit = __ffs(selected) - 1;
                    cost = __dadd_rn(cost, double(g.alpha0[first + bit]));
                    selected &= selected - 1;
                }
        }
    } else {
        // A wider group takes the ballots of a block of 32 x warps chunks at
        // once (warp w the chunks w, w + warps, ..., each lane's reads all in
        // flight) into shared words; the first warp then marks the nonzero
        // words by ballot, and lane zero adds the selected entries of those
        // words alone, in the exact ascending order. On the 512-thread task
        // only the `used` words holding a remaining entry are formed and
        // scanned; warp w forms its `planes` of them (a warp-uniform count),
        // and the unwritten tail of `words` is never read. Narrower tasks keep
        // every word: there a bound costs registers across residency steps.
        constexpr int warps = Group::width / 32, words_per_block = 32 * warps;
        constexpr bool bounded = Group::width >= 512;
        __shared__ unsigned scratch[words_per_block];
        unsigned *words = Group::leader(scratch);
        const int warp = lane >> 5, warp_lane = lane & 31;
        for (int base = 0; base < count; base += 32 * words_per_block) {
            const int used = bounded ? min(words_per_block, (count - base + 31) >> 5) : words_per_block;
            const int planes = !bounded ? 32 : warp < used ? (used - warp + warps - 1) / warps : 0;
            unsigned flags = 0;
            // A plane at or past `planes` holds no entry below `count`, so the load guard covers it.
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                const int j = base + 32 * (warp + i * warps) + warp_lane;
                flags |= unsigned(j < count && u[j]) << i;
            }
            // A full block keeps its 32 unrolled ballots; a partial one runs only its planes.
            if (planes == 32) {
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    const unsigned selected = __ballot_sync(warp_mask, (flags >> i) & 1U);
                    if (warp_lane == 0) words[warp + i * warps] = selected;
                }
            } else
                for (int i = 0; i < planes; ++i) {
                    const unsigned selected = __ballot_sync(warp_mask, (flags >> i) & 1U);
                    if (warp_lane == 0) words[warp + i * warps] = selected;
                }
            Group::sync();
            if (warp == 0)
                for (int first = 0; first < used; first += 32) {
                    unsigned nonzero =
                        __ballot_sync(warp_mask, (!bounded || first + warp_lane < used) && words[first + warp_lane] != 0);
                    if (lane == 0)
                        for (; nonzero; nonzero &= nonzero - 1) {
                            const int w = first + __ffs(nonzero) - 1;
                            for (unsigned selected = words[w]; selected; selected &= selected - 1) {
                                const int bit = base + 32 * w + __ffs(selected) - 1;
                                cost = __dadd_rn(cost, double(g.alpha0[bit]));
                            }
                        }
                }
            Group::sync();
        }
    }
    cost = Group::broadcast(cost);
    if (cheaper<Group>(p, row, best, cost, SectorOnly, result)) {
        if (lane == 0) {
            // Writes the fields of the proof alone. Those that count entered paths and work keep
            // their values, with no copy to save and restore on the checkpoint and repair paths.
            result.route = route;
            result.valid = true;
            result.sector_only = SectorOnly;
            result.path = path;
            result.checkpoint = checkpoint;
            result.cost = cost;
            result.repairs = 0;
        }
        for (std::size_t w = lane; w < row_words(p.parents); w += Group::width)
            best[w] = row[w];
        Group::sync();
    }
}
// proof = logical_sector: the canonical lift of `u`, sector s's group bits, into `lift`: f0 = [lambda < 0]
// with the cheapest member of each group whose f0 parity differs from u_a flipped (SectorModel::canonical_lift),
// offered as a logical-sector proof. `u` is visible to every lane on entry.
template <class Group = SectorWarpGroup, typename Real>
__device__ void consider_sector(const Plan<Real> &p, const std::uint8_t *u, unsigned *lift, unsigned *best,
                                SectorResult &result, SectorRoute route, int path, int checkpoint) {
    prior_row<Group>(p, lift);
    Group::sync();
    for (int a = Group::rank(); a < p.sector[p.proof_sector].original_columns; a += Group::width)
        if ((u[a] & 1U) != unsigned(p.proof_lift[a] & 1))
            flip_parent(lift, p.proof_lift[a] >> 1);
    Group::sync();
    consider<Group, true>(p, lift, best, result, route, path, checkpoint, u);
}
template <typename Wide> __device__ Wide local_min(Wide a, Wide b) { return min(a, b); }
template <typename Wide> __device__ Wide local_max(Wide a, Wide b) { return max(a, b); }
template <typename Wide> __device__ Wide local_abs(Wide a) {
    if constexpr (std::is_same_v<Wide, float>) return fabsf(a);
    else if constexpr (std::is_same_v<Wide, double>) return fabs(a);
    else return a < 0 ? -a : a;
}
// Initial Exact publication follows the CPU scalar type: only float uses
// the shared Phi polynomial; double keeps its libm phi expression tree.
template <typename Real>
__device__ Real initial_phi(Real magnitude) {
    if constexpr (std::is_same_v<Real, float>)
        return sector_detail::Phi<PhiOps>::phi(magnitude);
    else
        return sector_detail::phi_of<double>(magnitude);
}
template <typename Interface>
__device__ __forceinline__ int code_phi(const Interface &code, int x) {
    return int(code.table->phi[x < 0 ? -x : x]);
}
// An int16 path's interface on codes (../shared/sector_phi_table.hpp, SectorPhiTable16: host-built by the CPU's own
// builders and uploaded). The device reads Phi by code and Inv by the bucket of the sum and one compare, as the host
// table does. CodeInterface16 has CodeInterface's layout, so a plan's one record array holds either form a path.
struct CodeTable16 {
    int f{}, F{}, C{}, B{};
    const std::uint32_t *phi{};       // [C + 1]
    const std::int32_t *inv_entry{};  // [buckets][2]: the bucket's base Inv, then its step
    __device__ int inv(std::int32_t s) const {
        const std::uint32_t u = std::uint32_t(s);
        int b;
        if (u < (1U << B)) b = int(u);
        else {
            const int e = 31 - __clz(int(u));
            b = ((e - B + 1) << B) + int((u >> (e - B)) & ((1U << B) - 1U));
        }
        return inv_entry[2 * b] - (s >= inv_entry[2 * b + 1] ? 1 : 0);
    }
};
template <class Real> using CodeInterface16 = CodeInterface<Real, std::int16_t, CodeTable16>;
static_assert(sizeof(CodeInterface16<float>) == sizeof(CodeInterface<float>) &&
              sizeof(CodeInterface16<double>) == sizeof(CodeInterface<double>));
template <typename Wide> using RowSummary = sector_detail::VerticalRowSummary<Wide>;
template <typename Code> using CacheCodec = sector_detail::VerticalCacheCodec<Code>;
template <typename Code> using CacheRecord = typename CacheCodec<Code>::Record;
template <typename Code> using WideOf = std::conditional_t<std::is_floating_point_v<Code>, Code, int>;
// A row's incoming values, folded in any order: the two least magnitudes, ties included, and the signs' parity.
template <typename Code> struct RowFold {
    using Wide = WideOf<Code>;
    Wide low = std::numeric_limits<Code>::max(), second = low;
    unsigned parity = 0;
    __device__ __forceinline__ void add(Wide value) {
        const Wide magnitude = local_abs(value);
        second = local_min(local_max(magnitude, low), second);
        low = local_min(magnitude, low);
        parity ^= value <= 0;
    }
    __device__ __forceinline__ void merge(Wide other_low, Wide other_second) {
        second = local_min(local_min(second, other_second), local_max(low, other_low));
        low = local_min(low, other_low);
    }
};
// The summary of a row that one thread reads.
template <typename Code, typename Numeric, typename Real>
__device__ auto row_summary(const Plan<Real> &p, const Numeric &numeric, const Graph<Real> &g, int row, const Code *posterior,
                            const Code *messages, const std::uint8_t *target) {
    RowFold<Code> fold;
    for (int edge = g.ptr[row]; edge < g.ptr[row + 1]; ++edge)
        fold.add(incoming(p, numeric, posterior[g.ind[edge]], messages[edge]));
    return RowSummary<WideOf<Code>>{fold.low, fold.second, fold.parity ^ target[row]};
}
// One update of the row of every subgroup of a warp: `width` lanes, a power of two aligned in the warp and no wider than the
// subgroup before, each with every width-th edge. The whole warp takes one path whatever its widths, and a lane without a
// row (degree 0) only passes values on, so no exchange needs a mask of its own. A lane keeps its first two edges' state in
// registers from the fold to the update and reloads the few beyond them. No other lane writes them in between: a row's
// columns are distinct and a tile's rows share none.
template <class Group, typename Code, typename Numeric, typename Real>
__device__ void iteration_row(const Plan<Real> &p, const Numeric &numeric, const Graph<Real> &g, TileRow at, Code *posterior,
                              Code *messages, const std::uint8_t *target) {
    constexpr int Held = 2;
    const int lane = Group::rank() & (at.width - 1), degree = at.degree, widest = __shfl_sync(warp_mask, at.width, 0);
    Code *const message_of = messages + at.begin + lane;
    const int *const column_of = g.ind + at.begin + lane;
    int column[Held]{};
    Code before[Held]{}, old[Held]{};
    WideOf<Code> q[Held]{};
#pragma unroll
    for (int k = 0; k < Held; ++k)
        if (lane + k * at.width < degree) column[k] = column_of[k * at.width];
#pragma unroll
    for (int k = 0; k < Held; ++k)
        if (lane + k * at.width < degree) {
            before[k] = posterior[column[k]];
            old[k] = message_of[k * at.width];
        }
    RowFold<Code> fold;
#pragma unroll
    for (int k = 0; k < Held; ++k)
        if (lane + k * at.width < degree) fold.add(q[k] = incoming(p, numeric, before[k], old[k]));
#pragma unroll 1
    for (int k = Held * at.width; lane + k < degree; k += at.width)
        fold.add(incoming(p, numeric, posterior[column_of[k]], message_of[k]));
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        if (delta >= widest) break;
        const auto low = __shfl_xor_sync(warp_mask, fold.low, delta), second = __shfl_xor_sync(warp_mask, fold.second, delta);
        if (delta < at.width) fold.merge(low, second);
    }
    const unsigned signs = __ballot_sync(warp_mask, fold.parity & 1U) >> (Group::rank() & 31 & -at.width);
    if (!degree) return;
    const unsigned parity = (unsigned(__popc(signs & (warp_mask >> (32 - at.width)))) ^ target[at.row]) & 1U;
    const Code first_message = finish_message<Code>(p, numeric, fold.low, false, degree == 1);
    const Code second_message = finish_message<Code>(p, numeric, fold.second, false, degree == 1);
    const auto update = [&](int k, int column, Code before, Code old, WideOf<Code> q) {
        Code message = local_abs(q) == fold.low ? second_message : first_message;
        if (parity ^ unsigned(q <= 0)) message = -message;
        posterior[column] = update_posterior(p, numeric, before, message, old);
        message_of[k] = message;
    };
#pragma unroll
    for (int k = 0; k < Held; ++k)
        if (lane + k * at.width < degree) update(k * at.width, column[k], before[k], old[k], q[k]);
#pragma unroll 1
    for (int k = Held * at.width; lane + k < degree; k += at.width) {
        const int column = column_of[k];
        const Code before = posterior[column], old = message_of[k];
        update(k, column, before, old, incoming(p, numeric, before, old));
    }
}
template <class Group, typename Code, typename Numeric, typename Real>
__device__ void rebuild_vertical_cache(const Plan<Real>& p, const Numeric &numeric, const Graph<Real>& g, const Code* posterior,
        const Code* messages, const std::uint8_t* target,
        CacheRecord<Code>* cache) {
    for (int row = Group::rank(); row < g.rows; row += Group::width)
        cache[row] = CacheCodec<Code>::pack(row_summary(p, numeric, g, row, posterior, messages, target));
    Group::sync();
}
// One lane owns a complete column and its exact CSC fold. Columns in a tile
// share no check. Every incident cache is refreshed from the final posterior,
// even if its outgoing check message did not change. Uncertain removals are
// deferred until all column commits join, then rebuilt by their owning lanes.
template <class Group, bool CaptureWork, typename Code, typename Numeric, typename Real>
__device__ void vertical_cached_tile(const Plan<Real>& p, const Numeric &numeric, const Graph<Real>& g, const ColumnTile& tile,
        Code* posterior, Code* messages, const std::uint8_t* target,
        CacheRecord<Code>* cache,
        Code* saved, std::uint8_t* dirty, SectorVerticalWork& work) {
    const int lane = Group::rank();
    if (lane < tile.count) {
        const int column = tile.columns[lane], begin = g.csc_ptr[column], end = g.csc_ptr[column + 1];
        const int scratch = tile.saved_begin[lane];
        const Code start = posterior[column];
        Code value = start;
        for (int k = begin; k < end; ++k) {
            const int row = g.csc_row[k], edge = g.csc_edge[k];
            const Code old = messages[edge];
            saved[scratch + k - begin] = old;
            const auto q = incoming(p, numeric, start, old);
            const auto summary = CacheCodec<Code>::unpack(cache[row]);
            const auto magnitude = local_abs(q) == summary.low ? summary.second : summary.low;
            const Code message = finish_message<Code>(p, numeric, magnitude,
                summary.parity ^ unsigned(q <= 0), g.ptr[row + 1] - g.ptr[row] == 1);
            value = update_posterior(p, numeric, value, message, old);
            messages[edge] = message;
        }
        posterior[column] = value;
        for (int k = begin; k < end; ++k) {
            const int row = g.csc_row[k], edge = g.csc_edge[k];
            const auto before = incoming(p, numeric, start, saved[scratch + k - begin]);
            const auto after = incoming(p, numeric, value, messages[edge]);
            const auto old_magnitude = local_abs(before), new_magnitude = local_abs(after);
            auto summary = CacheCodec<Code>::unpack(cache[row]);
            bool old_minimum = false;
            if constexpr (CaptureWork)
                old_minimum = old_magnitude == summary.low || old_magnitude == summary.second;
            dirty[row] = !sector_detail::replace_vertical_incoming(summary,
                old_magnitude, unsigned(before <= 0), new_magnitude, unsigned(after <= 0));
            cache[row] = CacheCodec<Code>::pack(summary);
            if constexpr (CaptureWork) {
                if (!dirty[row] && old_minimum)
                    work.avoided_rescan_edges += unsigned(g.ptr[row + 1] - g.ptr[row]);
            }
        }
    }
    Group::sync();
    if (lane < tile.count) {
        const int column = tile.columns[lane];
        for (int k = g.csc_ptr[column]; k < g.csc_ptr[column + 1]; ++k) {
            const int row = g.csc_row[k];
            if (dirty[row]) {
                cache[row] = CacheCodec<Code>::pack(row_summary(p, numeric, g, row, posterior, messages, target));
                if constexpr (CaptureWork) {
                    ++work.rescanned_rows;
                    work.rescanned_edges += unsigned(g.ptr[row + 1] - g.ptr[row]);
                }
            }
        }
    }
    Group::sync();
    if constexpr (CaptureWork) if (lane == 0 && tile.count > 1) {
        ++work.tiles;
        work.columns += unsigned(tile.count);
    }
}
// Every exit publishes the executed iteration prefix when statistics are enabled.
template <class Group, bool CaptureWork>
__device__ __forceinline__ void capture_vertical_work(SectorVerticalWork work, SectorResult &result) {
    if constexpr (CaptureWork) {
        work.rescanned_rows = Group::sum(work.rescanned_rows);
        work.rescanned_edges = Group::sum(work.rescanned_edges);
        work.avoided_rescan_edges = Group::sum(work.avoided_rescan_edges);
        if (Group::rank() == 0) result.vertical.add(work);
    }
}
template <class Group, bool CaptureWork, typename Code, typename Numeric, typename Real>
__device__ void iteration_vertical_cached(const Plan<Real>& p, const Numeric &numeric, const Graph<Real>& g, int path,
        Code* posterior, Code* messages, const std::uint8_t* target,
        CacheRecord<Code>* cache,
        Code* saved, std::uint8_t* dirty, SectorResult& result) {
    SectorVerticalWork work;
    for (auto index = g.column_tile_ptr[path]; index < g.column_tile_ptr[path + 1]; ++index)
        vertical_cached_tile<Group, CaptureWork>(p, numeric, g, g.column_tiles[index], posterior, messages,
            target, cache, saved, dirty, work);
    capture_vertical_work<Group, CaptureWork>(work, result);
}
// Arrival on a cohort with a vertical path (the Preempt instance of reweight_trajectories): the vertical
// iteration leaves early, every eight column tiles, once K lower paths of its shot have converged. Such a path can no
// longer be admitted, so its state is never read.
struct VisitStop {
    const int *conv{};
    int path{}, limit{}, checkpoints{};
};
template <class Group, bool CaptureWork, typename Code, typename Numeric, typename Real>
__device__ bool iteration_vertical_preempt(const Plan<Real>& p, const Numeric &numeric, const Graph<Real>& g, int path,
        Code* posterior, Code* messages, const std::uint8_t* target, CacheRecord<Code>* cache, Code* saved,
        std::uint8_t* dirty, SectorResult& result, const VisitStop &stop) {
    SectorVerticalWork work;
    const auto first = g.column_tile_ptr[path];
    for (auto index = first; index < g.column_tile_ptr[path + 1]; ++index) {
        if (stop.conv && index > first && ((index - first) & 7) == 0) {
            int lower = 0;
            if (Group::rank() == 0)
                for (int k = 0; k < stop.path; ++k)
                    lower += *static_cast<const volatile int *>(stop.conv + k) < stop.checkpoints;
            if (Group::broadcast(lower >= stop.limit)) {
                capture_vertical_work<Group, CaptureWork>(work, result);
                return true;
            }
        }
        vertical_cached_tile<Group, CaptureWork>(p, numeric, g, g.column_tiles[index], posterior, messages,
            target, cache, saved, dirty, work);
    }
    capture_vertical_work<Group, CaptureWork>(work, result);
    return false;
}
template <class Group, bool NodeWaves, bool CaptureWork, typename Code, typename Numeric, typename Real>
__device__ void run_iteration(const Plan<Real> &p, const Numeric &numeric, const Graph<Real> &g, int path, Code *posterior, Code *messages,
                      const std::uint8_t *target, SectorResult &result,
                      CacheRecord<Code>* cache,
                      Code* saved, std::uint8_t* dirty, bool vertical) {
    // Vertical paths run the cached column tiles on every route; NodeWaves selects
    // only the horizontal row waves below.
    if (vertical) {
        iteration_vertical_cached<Group, CaptureWork>(p, numeric, g, path, posterior, messages, target, cache, saved, dirty, result);
        return;
    }
    if constexpr (!NodeWaves) {
        for (int index = 0; index < g.rows; ++index) {
            const int row = g.orders[g.order_ptr[path] + static_cast<std::size_t>(index)];
            if (Group::rank() < 32)
                iteration_row<Group>(p, numeric, g, {row, g.ptr[row], g.ptr[row + 1] - g.ptr[row], 32}, posterior, messages,
                                     target);
            Group::sync();
        }
    } else {
        const int lane = Group::rank();
        unsigned tiles = 0, rows = 0;
        const RowTileView cut = g.row_tiles;
        const auto end = cut.ptr[path + 1];
        for (auto index = cut.ptr[path]; index < end; ++index) {
            const RowTile tile = cut.tiles[index];
            const unsigned place = cut.places[tile.places + (lane >> 2)];
            TileRow row{0, 0, 0, 4};
            if (place != sector_detail::RowTiles::kNoRow) row = cut.rows[tile.first + place];
            iteration_row<Group>(p, numeric, g, row, posterior, messages, target);
            // The rows of a wave share no column: its warps meet at its end alone, those without a row included.
            if (tile.joins) Group::sync();
            if constexpr (CaptureWork) if (lane == 0 && tile.count() > 1) {
                ++tiles;
                rows += unsigned(tile.count());
            }
        }
        if constexpr (CaptureWork) if (lane == 0) {
            result.node_wave_tiles += tiles;
            result.node_wave_rows += rows;
        }
    }
}
// Every partial sum fits the float significand when integer_evidence is set.
template <typename Real, typename Code>
__device__ int sum_codes(const Graph<Real> &g, int column, const Code *messages) {
    int sum = 0;
    for (int e = g.csc_ptr[column]; e < g.csc_ptr[column + 1]; ++e)
        sum += int(messages[g.csc_edge[e]]);
    return sum;
}
// Only a floating prior enters the ordered sum. Integer evidence starts at zero. The loads of `Ahead` messages overlap.
template <int Ahead = 1, typename Code, typename Numeric, typename Real>
__device__ Real add_check_messages(const Plan<Real> &p, const Numeric &numeric, const Graph<Real> &g,
                                   int column, const Code *messages, Real initial = 0) {
    if constexpr (!std::is_floating_point_v<Code>) {
        if (p.integer_evidence)
            return mul_rn(Real(sum_codes(g, column, messages)), Real(quantization<Code>(p, numeric).dequant_scale));
    }
    if constexpr (Ahead == 1) {
        for (int e = g.csc_ptr[column]; e < g.csc_ptr[column + 1]; ++e)
            initial = add_rn(initial, physical_value(p, numeric, messages[g.csc_edge[e]]));
    } else {
        const int end = g.csc_ptr[column + 1];
        for (int e = g.csc_ptr[column]; e < end; e += Ahead) {
            int edge[Ahead];
            Code message[Ahead];
#pragma unroll
            for (int k = 0; k < Ahead; ++k) edge[k] = g.csc_edge[min(e + k, end - 1)];
#pragma unroll
            for (int k = 0; k < Ahead; ++k) message[k] = messages[edge[k]];
#pragma unroll
            for (int k = 0; k < Ahead; ++k)
                if (e + k < end) initial = add_rn(initial, physical_value(p, numeric, message[k]));
        }
    }
    return initial;
}
// One signed transform per original group of a fixed-marginal visit: its evidence, or phi of it with the evidence's sign
// where the group has several parents. The floored phi is positive across the capped range, so zero denotes zero
// evidence. A group holds a parent and a parent lies in at most one group of a sector, so an idle parent frame holds
// a sector's transforms. The visit has found its posterior finite, and with it every message and their sums.
template <class Group, class Numeric>
__device__ void marginal_transforms(const Plan<float> &p, const Numeric &numeric, const Graph<float> &g,
                                    const float *messages, float *transforms) {
    for (int a = Group::rank(); a < g.original_columns; a += Group::width) {
        const float ev = clip(add_check_messages<4>(p, numeric, g, a, messages), p.cap);
        float value = ev;
        if (g.groups[a + 1] - g.groups[a] > 1 && ev != 0) {
            value = initial_phi(local_abs(ev));
            if (ev < 0) value = -value;
        }
        transforms[a] = value;
    }
    Group::sync();
}
// A parent's publication in a fixed-marginal visit, from its sector's table: load, then gather. A parent in no group
// publishes zero.
struct MarginalMessage {
    GroupTerm<float> term;
    float transform;
    __device__ __forceinline__ void load(const Graph<float> &g, int j) { term = g.group_terms[j]; }
    __device__ __forceinline__ void gather(const float *transforms) { transform = transforms[max(abs(term.item), 1) - 1]; }
    __device__ __forceinline__ bool may_be_negative() const { return signbit(transform) || signbit(term.exclusion); }
    __device__ __forceinline__ float value(float cap) const {
        if (term.item <= 0 || transform == 0) return term.item < 0 ? transform : 0;
        const float magnitude = vmin(initial_phi(add_rn(local_abs(transform), local_abs(term.exclusion))), cap);
        return signbit(transform) != signbit(term.exclusion) ? -magnitude : magnitude;
    }
};
template <class Group>
__device__ void publish_marginal(const Plan<float> &p, const Graph<float> &g, const float *transforms, float *publication) {
    for (int j = Group::rank(); j < p.parents; j += Group::width) {
        MarginalMessage message;
        message.load(g, j);
        message.gather(transforms);
        if (message.term.item) publication[j] = message.value(p.cap);
    }
}
// A consuming visit's prior and publication of the lane exact rule on a frame in slot order (Graph::slot_ptr). The prior
// of factor `factor`, a group of `count` parents, is the aggregate of their cavities lambda + publication. It leaves
// each cavity's transform in the frame, phi of its magnitude with its sign; the floored phi is positive up to the lane
// rule's largest cap, so zero denotes a zero cavity. With `Parity`, `parity` receives the cavities' sign parity (bit 0)
// and whether one is zero (bit 1).
template <bool Parity = false>
__device__ inline float install_slots(const Plan<float> &p, const Graph<float> &g, int factor, int count,
                                      const float *publication, float *transforms, int *parity = nullptr) {
    const int base = g.slot_ptr[factor] >> 1, step = g.slot_ptr[factor] & 1 ? 1 : 32;
    float sum = 0;
    unsigned negative = 0, zeros = 0;
    for (int slot = base; slot < base + step * count; slot += step) {
        const Slot<float> at = g.slots[slot];
        const float cavity = clip(add_rn(at.prior, publication[at.parent]), p.cap);
        if (count == 1) {
            if constexpr (Parity) *parity = int(cavity < 0) | int(cavity == 0) << 1;
            return cavity;
        }
        const float phi = cavity == 0 ? 0 : exact_phi<true>(local_abs(cavity));
        zeros += cavity == 0;
        negative ^= cavity < 0;
        sum = add_rn(sum, phi);
        transforms[slot] = cavity < 0 ? -phi : phi;
    }
    if constexpr (Parity) *parity = int(negative) | int(zeros != 0) << 1;
    const float magnitude = vmin(exact_phi<true>(sum), p.cap);
    return zeros ? 0 : negative ? -magnitude : magnitude;
}
// With `Decides` nothing but this visit's checkpoint reads the messages, and it needs only the sign of each parent's sum:
// `publication` is the other sector's, `threshold` holds the cavities' signs, and no message is stored. A message has
// its cavity's sign where the evidence has the sign of the cavities' parity (`parity`, from install_slots), so the sum
// has it too. The other factors sum prior and both messages in sector order (`first`: this is sector 0).
template <class Group, bool Decides = false, class Numeric>
__device__ void publish_slots(const Plan<float> &p, const Numeric &numeric, const Graph<float> &g,
                              const float *messages, const float *transforms, float *publication,
                              const int *parity = nullptr, bool first = false, unsigned *threshold = nullptr) {
    const auto publish = [&](int parent, int slot, float message) {
        if constexpr (Decides) {
            const Slot<float> at = g.slots[slot];  // read late: the task has no register to spare
            const float prior = at.prior, from = publication[at.parent];
            const float sum = first ? add_rn(add_rn(prior, message), from) : add_rn(add_rn(prior, from), message);
            const unsigned bit = 1U << (at.parent & 31);
            if (sum < 0) atomicOr(threshold + (at.parent >> 5), bit);
            else atomicAnd(threshold + (at.parent >> 5), ~bit);
        } else publication[parent] = message;
    };
    for (int factor = Group::rank(); factor < g.columns; factor += Group::width) {
        const int group = g.factor_order[factor], count = g.groups[group + 1] - g.groups[group];
        if (count == 0) continue;
        const float evidence = add_check_messages<4>(p, numeric, g, group, messages);
        if constexpr (Decides) if (evidence == 0 || parity[factor] == int(evidence < 0)) continue;
        const float ev = clip(evidence, p.cap);
        const int base = g.slot_ptr[factor] >> 1, step = g.slot_ptr[factor] & 1 ? 1 : 32;
        if (count < 2 || (!Decides && ev == 0)) {
            for (int k = 0; k < count; ++k) publish(g.slots[base + step * k].parent, base + step * k, count == 1 ? ev : 0);
            continue;
        }
        // The prefixes a lane holds at once. Those of a larger factor wait where its messages go. With Decides, which
        // stores no message, the lane takes the parents in runs of that many from the last, each run's prefixes by one
        // fold from the factor's first parent. The first fold also counts the zeros and the signs. The suffix runs on
        // across the runs. A zero cavity's transform leaves either sum as it is.
        constexpr int held = 16;
        const bool stored = !Decides && count > held;
        const int run = stored ? count : held;
        float before[held], suffix = exact_phi<true>(local_abs(ev));
        unsigned negative = ev < 0, zeros = 0;
        for (int top = count; top > 0; top -= run) {
            const int low = max(0, top - run);
            float sum = 0;
            for (int k = 0; k < top; ++k) {
                const float transform = transforms[base + step * k];
                if (top == count) {
                    zeros += transform == 0;
                    negative ^= transform < 0;
                }
                if (stored) publication[g.slots[base + step * k].parent] = sum;
                else if (k >= low) before[k - low] = sum;
                sum = add_rn(sum, local_abs(transform));
            }
            for (int k = top; k-- > low;) {
                const int parent = Decides ? 0 : g.slots[base + step * k].parent;  // with Decides `publish` reads it
                const float transform = transforms[base + step * k];
                const float rest = add_rn(stored ? publication[parent] : before[k - low], suffix);
                suffix = add_rn(suffix, local_abs(transform));
                const bool excluded = zeros - unsigned(transform == 0);
                float magnitude = excluded ? 0 : vmin(exact_phi<true>(rest), p.cap);
                if (!excluded && (negative ^ unsigned(transform < 0))) magnitude = -magnitude;
                publish(parent, base + step * k, magnitude);
            }
        }
    }
}
// Whether a path opens with a fixed-marginal visit of each sector and its first checkpoint behind them, and nothing but
// that checkpoint reads the first one's publication: the next visit, if any, consumes the other sector's.
template <typename Real>
__device__ bool opens_on_marginals(const Plan<Real> &p, int path) {
    const auto *visit = p.schedule + p.schedule_ptr[path];
    const auto visits = p.schedule_ptr[path + 1] - p.schedule_ptr[path];
    return visits >= 2 && visit[0].marginal && visit[1].marginal && visit[0].sector != visit[1].sector &&
        visit[0].checkpoint < 0 && visit[1].checkpoint >= 0 &&
        (visits == 2 || (!visit[2].marginal && visit[2].sector == visit[0].sector)) &&
        !(p.priced && p.proof_sector == visit[1].sector);
}
// The first checkpoint of a path that opens with a fixed-marginal visit of each sector, in one walk over the parents:
// the decisions [lambda + x + z < 0] as bit words, and the publication of the sector visited last. The first one's
// has no other reader. transforms[s]: sector s's. With `Signs`, `signs` receives [lambda + publication < 0], the signs of
// the next visit's cavities.
template <class Group, bool Signs = false>
__device__ void publish_marginals(const Plan<float> &p, const float *const (&transforms)[2], int last, float *publication,
                                  unsigned *threshold, unsigned *signs = nullptr) {
    const int bit = Group::rank() & 31, words = int(row_words(p.parents));
    for (int w = Group::rank() >> 5; w < words; w += Group::width / 32) {
        const int j = 32 * w + bit;
        bool below = false, negative = false;
        if (j < p.parents) {
            MarginalMessage published, unread;
            published.load(p.sector[last], j);
            unread.load(p.sector[1 - last], j);
            published.gather(transforms[last]);
            unread.gather(transforms[1 - last]);
            const float prior = p.prior[j], message = published.value(p.cap);
            publication[j] = message;
            // The sum is negative only where one of its terms is; elsewhere the unread message has no part in it.
            const float other = prior < 0 || message < 0 || unread.may_be_negative() ? unread.value(p.cap) : 0;
            below = add_rn(add_rn(prior, last ? other : message), last ? message : other) < 0;
            if constexpr (Signs) negative = add_rn(prior, message) < 0;
        }
        const unsigned word = __ballot_sync(warp_mask, below);
        if (bit == 0) threshold[w] = word;
        if constexpr (Signs) {
            const unsigned row = __ballot_sync(warp_mask, negative);
            if (bit == 0) signs[w] = row;
        }
    }
}
// The owner certifies exact int32 evidence folds by degree and storage cap. The exceptional
// large-degree route retains its ordered physical fold, then enters codes once after clipping.
// Both routes are finite because every stored message is a bounded integer.
// One form for int8 codes (CodeInterface) and int16 codes (CodeInterface16).
template <typename Numeric, typename Real, typename Code, typename Interface>
__device__ int code_evidence(const Plan<Real> &p, const Numeric &numeric, const Graph<Real> &g, int column,
                            const Code *messages, const Interface &code) {
    const int cap = code.table->C;
    if (p.integer_evidence) return max(-cap, min(sum_codes(g, column, messages), cap));
    const Real evidence = add_check_messages(p, numeric, g, column, messages);
    return int(mul_rn(clip(evidence, code.cap), code.scale));
}
// The prior is already bounded; each warm CSC addition retains its own saturation. One form for int8 and int16
// codes.
template <typename Numeric, typename Real, typename Code>
__device__ Code install_code_prior(const Plan<Real> &p, const Numeric &numeric, const Graph<Real> &g, int column,
                                   const Code *messages, int prior, bool warm) {
    auto value = Code(prior);
    if (warm)
        for (int e = g.csc_ptr[column]; e < g.csc_ptr[column + 1]; ++e)
            value = quantization<Code>(p, numeric).add_message(value, messages[g.csc_edge[e]]);
    return value;
}
template <typename Code, typename Numeric, typename Real>
__device__ Code install_prior(const Plan<Real> &p, const Numeric &numeric, const Graph<Real> &g, int column,
                              const Code *messages, Real prior, bool warm) {
    if constexpr (std::is_floating_point_v<Code>) {
        return warm ? add_check_messages(p, numeric, g, column, messages, prior) : prior;
    } else {
        Code value;
        if constexpr (std::is_same_v<Real, float>) {
            // Quantization::quantize in float: x 2^f is exact and a clamp at an integer bound commutes
            // with round-half-even; NaN takes -cap and a nonzero below half a step its own sign's step.
            const auto &q = quantization<Code>(p, numeric);
            const float scaled = rintf(__fmul_rn(prior, __int_as_float((127 + q.frac_bits) << 23)));
            value = scaled >= q.storage_cap ? q.storage_cap : scaled > -q.storage_cap ? Code(scaled) : Code(-q.storage_cap);
            if (value == 0 && prior != 0) value = prior > 0 ? 1 : -1;
        } else value = quantization<Code>(p, numeric).quantize(prior);
        return install_code_prior(p, numeric, g, column, messages, value, warm);
    }
}
// Canonical forest lift of A f = u from `seed`. The caller has folded the seed's parity into `residual` (u XOR A*seed,
// boundary 0; project_groups with Fold). A tree edge flips where the groups behind it have an odd residual, so each odd
// group flips the edges on its way to its root and hands its parity to that root; a closed component whose root ends odd
// has no solution. The leading sync, after the seed copy, publishes the caller's fold to every lane before the walk
// reads it.
template <class Group = SectorWarpGroup, typename Real>
__device__ bool peel(const Plan<Real> &p, const unsigned *seed, unsigned *lift, std::uint8_t *residual) {
    for (std::size_t w = Group::rank(); w < row_words(p.parents); w += Group::width) lift[w] = seed[w];
    Group::sync();
    for (int v = Group::rank(); v < p.groups; v += Group::width) {
        int root = v;
        if (!residual[v]) continue;
        for (int up; (up = p.tree_parents[root]) >= 0; root = up) flip_parent(lift, p.tree_edges[root]);
        if (root != v) flip_byte(residual, root);  // a root's own lane leaves its byte alone
    }
    Group::sync();
    bool odd = false;
    for (int k = Group::rank(); k < p.closed_components; k += Group::width) odd |= residual[p.closed_roots[k]] != 0;
    return !Group::any(odd);
}
// Cached trajectories read their local proofs from the segment flags. Other Kept trajectories hold them in proofs.
template <class Group, typename Code, typename Real, bool Cached, bool Kept>
__device__ bool checkpoint(const Plan<Real> &p, const std::uint8_t *target, int path, int index,
                           Code *px, Code *pz,
                           const std::uint8_t *tx, const std::uint8_t *tz, unsigned *threshold,
                           unsigned *lift, std::uint8_t *residual, unsigned *best,
                           SectorResult &result, const std::uint8_t *hx, const std::uint8_t *hz,
                           unsigned flags, unsigned *proofs) {
    // A publication never carries a solve: only a lift reading a sector's current solver output (satisfied
    // and attempted, Attempted0 == Satisfied0 << 2) is a repair.
    const bool repaired_lift = Cached &&
        bool(flags & (flags >> 2) & (SegmentState::Satisfied0 | SegmentState::Satisfied0 << 1));
    Group::sync();
    // The proof leaves A*threshold in `residual`, the seed parity the lift starts from, and this lane's verdict on the
    // proof sector's rows.
    bool sector_bad = false;
    bool valid = original_proof<Group>(p, target, threshold, residual, &sector_bad);
    if (valid)
        consider<Group>(p, threshold, best, result, SectorRoute::Threshold, path, index);
    if (valid && Group::rank() == 0) result.proved = true;
    std::uint8_t *parity = residual + group_bytes(p.groups);
    const bool x_ok = (Kept && !Cached) ? kept_local_proof<Group>(p.sector[0], px, tx, parity, proofs, 0)
        : Cached ? bool(flags & SegmentState::Satisfied0) : local_proof<Group>(p.sector[0], px, tx, parity);
    const bool z_ok = (Kept && !Cached) ? kept_local_proof<Group>(p.sector[1], pz, tz, parity, proofs, 1)
        : Cached ? bool(flags & (SegmentState::Satisfied0 << 1)) : local_proof<Group>(p.sector[1], pz, tz, parity);
    if (x_ok && z_ok) {
        // Both execution routes use the same canonical forest and seed. The proof's
        // last reads of `residual` precede the seeding writes by a group barrier (the
        // Cached route has no local proof between them).
        Group::sync();
        for (int g = Group::rank(); g < p.sector[0].original_columns; g += Group::width)
            residual[g] ^= Cached ? hx[g] : px[g] <= 0;
        for (int g = Group::rank(); g < p.sector[1].original_columns; g += Group::width)
            residual[p.sector[0].original_columns + g] ^= Cached ? hz[g] : pz[g] <= 0;
        if (Group::rank() == 0)
            residual[p.groups] = 0;
        Group::sync();
        bool feasible = peel<Group>(p, threshold, lift, residual);
        // Two certified local rows and an exact lift satisfy the original syndrome through
        // H_s = Hbar_s A_s; debug builds re-prove it. peel's closing barrier publishes `lift`.
#ifndef NDEBUG
        if (feasible && !original_proof<Group>(p, target, lift, residual))
            feasible = false;
#endif
        if (feasible) {
            consider<Group>(p, lift, best, result,
                repaired_lift ? SectorRoute::SectorRepair : SectorRoute::Lift, path, index);
            if (Group::rank() == 0) result.proved = true;
            valid = true;
        }
    }
    if (p.proof_sector >= 0 && !valid) {
        // proof = logical_sector (tier 2): the thresholds' groups u_s satisfy sector s's original rows (route T);
        // sector s is locally satisfied after a visit consuming the other sector's publication (route L).
        const int s = p.proof_sector;
        const Graph<Real> &g = p.sector[s];
        const bool local = (s ? z_ok : x_ok) &&
            (p.schedule[p.schedule_ptr[path] + std::size_t(index) + 1].consumed >> s & 1U);
        std::uint8_t *u = residual + (s ? p.sector[0].original_columns : 0);
        for (int route = 0; route < 1 + local; ++route) {
            // The failed proof left its verdict on sector s's rows in `sector_bad`, and the thresholds' projection in
            // `residual`, which stands unless the lift ran in between (both local proofs held).
            if (!route && Group::any(sector_bad)) continue;
            Group::sync();
            if (!route && x_ok && z_ok) project_groups<Group>(p, threshold, residual);
            for (int a = Group::rank(); route && a < g.original_columns; a += Group::width) {
                if constexpr (Cached) u[a] = (s ? hz : hx)[a];
                else u[a] = (s ? pz : px)[a] <= 0;
            }
            Group::sync();
            const bool repaired = route && Cached && bool(flags & (flags >> 2) & (SegmentState::Satisfied0 << s));
            consider_sector<Group>(p, u, lift, best, result,
                !route ? SectorRoute::Threshold : repaired ? SectorRoute::SectorRepair : SectorRoute::Lift,
                path, index);
            valid = true;
        }
        if (valid && Group::rank() == 0) result.proved = true;
    }
    Group::sync();
    return valid;
}
// The exchange of a launch without per-path records: every path runs the launch's prior policy (feedback or
// fixed marginals) and warm setting.
struct UniformExchange {
    static constexpr bool per_path = false, three_visits = false;
    __device__ static constexpr bool hard(int) { return false; }
    __device__ static constexpr bool minsum(int) { return false; }
    template <typename Real> __device__ static bool vertical(const Graph<Real> &g, int path) { return g.vertical[path]; }
    template <typename Real> __device__ static void rule_tables(Graph<Real> &, int, int) {}
    template <typename Real> __device__ static bool warm(const Plan<Real> &p, int) { return p.warm; }
    template <class Group> __device__ static void reach(int, const std::uint8_t *, int, std::uint8_t *, int) {}
    __device__ static int lowered(int, int, int, const std::uint8_t *) { return 0; }
};
// The per-path exchange records (SectorOptions::path_exchanges) of reweight_trajectories: per path its policy,
// warm visits and interface rule (a min-sum path of an exact launch reads the min-sum cycle-0 tables). A
// prior_policy = hard_reweight path
// (shared/sector_reweight_plan.hpp) publishes nothing and installs at each consuming visit its cycle-0 marginal
// lowered by the rules of the other sector's latest certified group row.
template <typename Real> struct PathExchanges {
    static constexpr bool per_path = true;
    // Every soft path visits one sector on its fixed marginals, then the other, and ends on a visit of the first that
    // consumes the second.
    static constexpr bool three_visits = false;
    const std::uint8_t *policy{};  // [paths]: bit 0 hard_reweight, bit 1 warm, bit 2 the min-sum rule
    // The min-sum rule's cycle-0 marginal [local columns], other members' minimum magnitude and sign parity
    // [parents] of each sector: set when an exact launch has a min-sum path.
    const Real *minsum_alpha0[2]{}, *minsum_exclusion[2]{};
    const std::uint8_t *minsum_negative[2]{};
    const int *targets{};          // [paths]: a hard path's prepared targets set
    const Real *alpha0[2]{};       // a hard path's cycle-0 marginal (the exact rule's) [local columns]
    // Per target group b of sector t, entries ptr[t][b] to ptr[t][b + 1]: its rules' source groups (of 1 - t) in
    // (source, rule) order; per targets set the prepared targets in that order ([set * rules[t] + entry]).
    const int *ptr[2]{}, *source[2]{};
    const Real *target[2]{};
    // Per source group a of sector 1 - t, the target groups of its rules, reached[t][reached_ptr[t][a]] onwards.
    const int *reached_ptr[2]{}, *reached[2]{};
    int rules[2]{};
    // Each slot's last installed hard prior [slot][local columns]; null unless a warm hard path refolds sparsely.
    Real *prior[2]{};
    // Sector s has an order-0 repair, so a hard path pauses before each visit consuming its row.
    bool solver[2]{};
    __device__ bool hard(int path) const { return policy[path] & 1U; }
    __device__ bool warm(const Plan<Real> &, int path) const { return policy[path] & 2U; }
    __device__ bool minsum(int path) const { return policy[path] & 4U; }
    __device__ static bool vertical(const Graph<Real> &g, int path) { return g.vertical[path]; }
    // bit 3: a hard path with exactly one pause, which a certified source row lets it skip (the trajectory body)
    __device__ bool sole_pause(int path) const { return policy[path] & 8U; }
    __device__ void rule_tables(Graph<Real> &g, int s, int path) const {
        if (!minsum(path) || !minsum_alpha0[s]) return;
        g.alpha0 = minsum_alpha0[s];
        g.exclusion = minsum_exclusion[s];
        g.exclusion_negative = minsum_negative[s];
    }
    // Sets a byte of `open` for every group of sector t that a rule of the certified source row u (`sources` groups)
    // may lower. The set source groups are few, and only a group so marked walks its rules.
    template <class Group>
    __device__ void reach(int t, const std::uint8_t *u, int sources, std::uint8_t *open, int targets) const {
        clear_bytes<Group>(open, group_bytes(targets));
        for (int a = Group::rank(); a < sources; a += Group::width)
            if (u[a] & 1U)
                for (int k = reached_ptr[t][a]; k < reached_ptr[t][a + 1]; ++k) open[reached[t][k]] = 1;
        Group::sync();
    }
    // Group b of sector t: alpha0_b, lowered by the active rules of the certified source row u (null: none) to
    // the minimum of their targets. One thread owns b, so no update is shared and none depends on scheduling.
    __device__ Real lowered(int t, int b, int path, const std::uint8_t *u) const {
        Real value = alpha0[t][b];
        if (!u) return value;
        const int *from = source[t];
        const Real *v = target[t] + std::size_t(targets[path]) * std::size_t(rules[t]);
        for (int k = ptr[t][b]; k < ptr[t][b + 1]; ++k)
            if ((u[from[k]] & 1U) && v[k] < value) value = v[k];
        return value;
    }
};
// The records of a cohort without a vertical path or a min-sum path: its instances carry neither's code.
template <typename Real> struct PlainPathExchanges : PathExchanges<Real> {
    __device__ static constexpr bool minsum(int) { return false; }
    __device__ static constexpr bool vertical(const Graph<Real> &, int) { return false; }
    __device__ static void rule_tables(Graph<Real> &, int, int) {}
};
template <typename Real> struct ThreeVisitExchanges : PlainPathExchanges<Real> {
    static constexpr bool three_visits = true;
};
// Under arrival a path that ran to its end unproved while fewer than K tickets were taken latches this path_conv
// value: its terminal repair runs, and its repaired candidate competes beside the admitted convergences.
constexpr int kArrivalRepair = INT_MAX - 1;
// Integer trajectories and the slot-frame tasks select a sector from two scalar pointers. The other floating
// trajectories keep their raw pointer arrays and their initialisation order.
template <typename Pointer> struct ScalarSectorPointers {
    Pointer first, second;
    __device__ __forceinline__ Pointer operator[](int sector) const { return sector ? second : first; }
};
template <typename Pointer, bool Scalar>
using SectorPointers = std::conditional_t<Scalar, ScalarSectorPointers<Pointer>, Pointer[2]>;
template <typename Code, typename Pointer>
__device__ __forceinline__ Pointer sector_pointer(const Pointer (&values)[2], int sector) {
    if constexpr (std::is_integral_v<Code>) return sector ? values[1] : values[0];
    else return values[sector];
}
// Borrow integer storage through the gather chain so dynamic sector reads address
// the caller's record without an address-taken copy of its pointer arrays.
template <typename Code, typename Real>
using RepairStorage = std::conditional_t<std::is_integral_v<Code>, const Storage<Real> &, Storage<Real>>;
// A trajectory's stores of its convergence word. Under Plan::arrival other paths load the word while this
// one runs (lower_converged), so both sides are strong operations of the PTX memory model, a volatile store here and
// a volatile load there: a plain store read so is a data race by the model's definition, although either value the
// load can return was stored.
__device__ __forceinline__ void store_path_conv(int *word, int value) { *static_cast<volatile int *>(word) = value; }
// Plan::arrival: how many paths below `path` converged (a convergence checkpoint), read while they may run.
template <typename Real>
__device__ __forceinline__ int lower_converged(const Plan<Real> &p, const int *path_conv, std::size_t shot, int path) {
    int lower = 0;
    for (int k = 0; k < path; ++k)
        lower += *static_cast<const volatile int *>(path_conv + shot * p.paths + k) < p.checkpoints;
    return lower;
}
#include "sector_trajectory_body.inc"
template <class Group, SectorInterfaceRule Interface, bool NodeWaves, bool CaptureWork, typename Code, bool PerPath, typename Real>
__device__ __forceinline__ void trajectory(const Plan<Real> &p, Storage<Real> storage,
                                           const std::uint8_t *syndromes,
                                           std::size_t slot, std::size_t scratch_slot, int *error) {
    trajectory_body<Group, Interface, NodeWaves, CaptureWork, Code, PerPath>(
        p, storage, syndromes, slot, scratch_slot, slot, scratch_slot, error);
}
__device__ __forceinline__ void* advance_bytes(
        void* base, std::size_t stride, std::size_t slot) {
    return stride ? static_cast<void*>(static_cast<std::uint8_t*>(base) + stride * slot)
                  : base;
}
template <class Group, SectorInterfaceRule Interface, bool OrderedPrefix, bool NodeWaves, bool CaptureWork, typename Code, bool Resumable = false, typename Real>
__device__ __forceinline__ void mixed_trajectory(
        const Plan<Real> &p, const MixedStorage<Real> &mixed, const std::uint8_t *syndromes,
        std::size_t slot, std::size_t common_scratch_slot, int type, int *error, SegmentState segments = {}) {
    const std::size_t shot = slot / p.paths;
    const int path = int(slot % p.paths);
    const auto compact_slot = shot * std::size_t(mixed.paths_per_type[type]) +
        std::size_t(mixed.path_type_indices[path]);
    const auto code_scratch_slot = OrderedPrefix ? std::size_t(0) : compact_slot;
    Storage<Real> storage = mixed.common;
    for (int sector = 0; sector < 2; ++sector) {
        storage.posterior[sector] = mixed.typed[type].posterior[sector];
        if constexpr (OrderedPrefix)
            storage.messages[sector] = advance_bytes(
                mixed.typed[type].messages[sector], mixed.messages_stride[sector], shot);
        else
            storage.messages[sector] = mixed.typed[type].messages[sector];
    }
    if constexpr (OrderedPrefix) {
        storage.row_cache = advance_bytes(
            mixed.typed[type].row_cache, mixed.row_cache_stride, shot);
        storage.saved_messages = advance_bytes(
            mixed.typed[type].saved_messages, mixed.saved_stride, shot);
    } else {
        storage.row_cache = mixed.typed[type].row_cache;
        storage.saved_messages = mixed.typed[type].saved_messages;
    }
    trajectory_body<Group, Interface, NodeWaves, CaptureWork, Code, true, Resumable>(
        p, storage, syndromes, slot, common_scratch_slot, compact_slot,
        code_scratch_slot, error, segments);
}
template <class Group, SectorInterfaceRule Interface, bool OrderedPrefix, bool NodeWaves, bool CaptureWork, typename Real>
__device__ __forceinline__ void dispatch_mixed_trajectory(
        const Plan<Real> &p, const MixedStorage<Real> &storage, const std::uint8_t *syndromes,
        std::size_t slot, std::size_t common_scratch_slot, int *error) {
    const int path = int(slot % p.paths);
    const int type = storage.path_types[path];
    // A complete task group owns one path, so this switch is warp-uniform for
    // 32-thread tasks and CTA-uniform for 64/128-thread tasks.
    if (type == 0)
        mixed_trajectory<Group, Interface, OrderedPrefix, NodeWaves, CaptureWork, Real>(
            p, storage, syndromes, slot, common_scratch_slot, type, error);
    else if (type == 1)
        mixed_trajectory<Group, Interface, OrderedPrefix, NodeWaves, CaptureWork, std::int16_t>(
            p, storage, syndromes, slot, common_scratch_slot, type, error);
    else
        mixed_trajectory<Group, Interface, OrderedPrefix, NodeWaves, CaptureWork, std::int8_t>(
            p, storage, syndromes, slot, common_scratch_slot, type, error);
}
// A prefix task owns one shot, so no inter-task cutoff or host survivor
// transfer is needed. All-failed shots retain every path's posterior and thresholds.
// The lane-free i16 MinSum float task at 128 threads is held to six blocks per SM (80 registers), one more
// than ptxas allocates unbounded, and the lane-free int8 exact-lane warp task to twenty blocks per SM (96
// registers). Each further term names one opt-in instance by every template argument and holds it to the
// next residency step above its unbounded allocation. A (0, 0) pair emits no directive.
template <typename Real, SectorInterfaceRule Interface, bool OrderedPrefix, bool NodeWaves, typename Code, int TaskThreads, bool PerPath, bool CaptureWork>
inline constexpr int trajectory_min_blocks = std::is_same_v<Real, float> && !OrderedPrefix && !NodeWaves && !PerPath
    ? (Interface == SectorInterfaceRule::MinSum && std::is_same_v<Code, std::int16_t> && TaskThreads == 128 ? 6
       : Interface == ExactLaneInterface && std::is_same_v<Code, std::int8_t> && TaskThreads == 32 ? 20 : 0)
    // The per-path i16 MinSum warp task: twenty-four blocks per SM (80 registers).
    : std::is_same_v<Real, float> && Interface == SectorInterfaceRule::MinSum && !OrderedPrefix && !NodeWaves &&
      std::is_same_v<Code, std::int16_t> && TaskThreads == 32 && PerPath && !CaptureWork ? 24
    // The ordered-prefix i16 MinSum node-wave task at 128 threads: five blocks per SM (96 registers).
    : std::is_same_v<Real, float> && Interface == SectorInterfaceRule::MinSum && OrderedPrefix && NodeWaves &&
      std::is_same_v<Code, std::int16_t> && TaskThreads == 128 && !PerPath && !CaptureWork ? 5
    // The work-counting per-path float MinSum node-wave task at 128 threads: seven blocks per SM (72 registers).
    : std::is_same_v<Real, float> && Interface == SectorInterfaceRule::MinSum && !OrderedPrefix && NodeWaves &&
      std::is_same_v<Code, float> && TaskThreads == 128 && PerPath && CaptureWork ? 7
    // The ordered-prefix float64 MinSum task at 128 threads: five blocks per SM (96 registers).
    : std::is_same_v<Real, double> && Interface == SectorInterfaceRule::MinSum && OrderedPrefix && !NodeWaves &&
      std::is_same_v<Code, double> && TaskThreads == 128 && !PerPath && !CaptureWork ? 5
    // The ordered-prefix i16 MinSum node-wave task at 64 threads: ten blocks per SM (96 registers).
    : std::is_same_v<Real, float> && Interface == SectorInterfaceRule::MinSum && OrderedPrefix && NodeWaves &&
      std::is_same_v<Code, std::int16_t> && TaskThreads == 64 && !PerPath && !CaptureWork ? 10
    : 0;
template <typename Real, SectorInterfaceRule Interface, bool OrderedPrefix, bool NodeWaves, typename Code, int TaskThreads = 32, bool PerPath = false, bool CaptureWork = false>
__global__ void __launch_bounds__(trajectory_min_blocks<Real, Interface, OrderedPrefix, NodeWaves, Code, TaskThreads, PerPath, CaptureWork> ? TaskThreads : 0,
                                  trajectory_min_blocks<Real, Interface, OrderedPrefix, NodeWaves, Code, TaskThreads, PerPath, CaptureWork>)
trajectories(Plan<Real> p, Storage<Real> storage, const std::uint8_t *syndromes,
                             std::size_t shots, int *error) {
    static_assert(listed_kernel<trajectories<Real, Interface, OrderedPrefix,
        NodeWaves, Code, TaskThreads, PerPath, CaptureWork>>, "Update the sector kernel census");
    using Group = SectorTaskGroup<TaskThreads>;
    static_assert(!CaptureWork || NodeWaves);
    const std::size_t index = blockIdx.x;
    const int lane = Group::rank();
    const std::size_t shot = OrderedPrefix ? index : index / std::size_t(p.paths);
    if (shot >= shots)
        return;
    if constexpr (OrderedPrefix) {
        // A path the prefix never starts holds no stale convergence or repair latch.
        for (int path = lane; path < p.paths; path += Group::width) {
            storage.results[shot * p.paths + path] = SectorResult{};
            if (p.correction_limit) storage.path_conv[shot * p.paths + path] = INT_MAX;
        }
        if (lane == 0)
            storage.repair_count[shot] = 0;
        Group::sync();
        for (int path = 0; path < p.paths; ++path) {
            const auto slot = shot * p.paths + path;
            trajectory<Group, Interface, NodeWaves, CaptureWork, Code, PerPath>(p, storage, syndromes, slot, shot, error);
            Group::sync();
            int valid = 0;
            if (lane == 0) {
                storage.results[slot].paths_started = 1;
                // Under arrival the shot stops once K paths (in path order) converged, or at path 0's answer of
                // the all-zero shifted syndrome without BP.
                valid = p.arrival ? storage.conv_count[shot * p.checkpoints] >= p.correction_limit ||
                                        (!p.negative && storage.results[slot].route == SectorRoute::ZeroSyndrome)
                                  : storage.results[slot].valid;
            }
            // Check only after the complete path, preserving its checkpoint
            // candidates, minimum feedback and negative-prior zero seed.
            if (Group::broadcast(valid))
                break;
        }
    } else {
        const std::size_t slot = index;
        if (slot % p.paths == 0 && lane == 0)
            storage.repair_count[shot] = 0;
        trajectory<Group, Interface, NodeWaves, CaptureWork, Code, PerPath>(p, storage, syndromes, slot, slot, error);
        if (lane == 0)
            storage.results[slot].paths_started = 1;
    }
}
// The float32 mixed-storage node-wave tasks at 128 threads without work capture, on the double and lane exact
// rules (the lane one with and without an ordered prefix), are held to four blocks per SM (128 registers): their
// int16 paths run the code interface, whose unbounded allocation (138 to 140 registers) leaves three.
template <typename Real, SectorInterfaceRule Interface, bool OrderedPrefix, bool NodeWaves, int TaskThreads, bool CaptureWork>
inline constexpr int mixed_min_blocks = std::is_same_v<Real, float> && NodeWaves && TaskThreads == 128 && !CaptureWork &&
    ((Interface == SectorInterfaceRule::Exact && !OrderedPrefix) || Interface == ExactLaneInterface) ? 4 : 0;
template <typename Real, SectorInterfaceRule Interface, bool OrderedPrefix, bool NodeWaves,
          int TaskThreads = 32, bool CaptureWork = false>
__global__ void __launch_bounds__(mixed_min_blocks<Real, Interface, OrderedPrefix, NodeWaves, TaskThreads, CaptureWork> ? TaskThreads : 0,
                                  mixed_min_blocks<Real, Interface, OrderedPrefix, NodeWaves, TaskThreads, CaptureWork>)
mixed_trajectories(Plan<Real> p, MixedStorage<Real> storage,
                                   const std::uint8_t *syndromes,
                                   std::size_t shots, int *error) {
    static_assert(listed_kernel<mixed_trajectories<Real, Interface,
        OrderedPrefix, NodeWaves, TaskThreads, CaptureWork>>, "Update the sector kernel census");
    using Group = SectorTaskGroup<TaskThreads>;
    static_assert(!CaptureWork || NodeWaves);
    const std::size_t index = blockIdx.x;
    const std::size_t shot = OrderedPrefix ? index : index / p.paths;
    const int lane = Group::rank();
    if (shot >= shots)
        return;
    if constexpr (OrderedPrefix) {
        for (int path = lane; path < p.paths; path += Group::width) {
            storage.common.results[shot * p.paths + path] = SectorResult{};
            if (p.correction_limit) storage.common.path_conv[shot * p.paths + path] = INT_MAX;
        }
        if (lane == 0)
            storage.common.repair_count[shot] = 0;
        Group::sync();
        for (int path = 0; path < p.paths; ++path) {
            const auto slot = shot * p.paths + path;
            dispatch_mixed_trajectory<Group, Interface, OrderedPrefix, NodeWaves, CaptureWork>(
                p, storage, syndromes, slot, shot, error);
            Group::sync();
            int valid = 0;
            if (lane == 0) {
                storage.common.results[slot].paths_started = 1;
                valid = p.arrival ? storage.common.conv_count[shot * p.checkpoints] >= p.correction_limit ||
                                        (!p.negative && storage.common.results[slot].route == SectorRoute::ZeroSyndrome)
                                  : storage.common.results[slot].valid;
            }
            if (Group::broadcast(valid))
                break;
        }
    } else {
        if (index % p.paths == 0 && lane == 0)
            storage.common.repair_count[shot] = 0;
        dispatch_mixed_trajectory<Group, Interface, OrderedPrefix, NodeWaves, CaptureWork>(
            p, storage, syndromes, index, index, error);
        if (lane == 0)
            storage.common.results[index].paths_started = 1;
    }
}
// Static retained frames advance only to selected BP-complete boundaries.
// The next launch imports that boundary's solver proof and publishes once.
// Each term names one opt-in instance by every template argument and holds it to the next residency step
// above its unbounded allocation; a (0, 0) pair emits no directive.
template <typename Real, SectorInterfaceRule Interface, bool NodeWaves, typename Code, int TaskThreads, bool PerPath, bool CaptureWork>
inline constexpr int segmented_min_blocks =
    // The lane-free int8 exact-lane task at 128 threads: five blocks per SM (96 registers).
    std::is_same_v<Real, float> && Interface == ExactLaneInterface && !NodeWaves && std::is_same_v<Code, std::int8_t> &&
    TaskThreads == 128 && !PerPath && !CaptureWork ? 5
    // The lane-free float Exact task at 128 threads: six blocks per SM (80 registers).
    : std::is_same_v<Real, float> && Interface == SectorInterfaceRule::Exact && !NodeWaves && std::is_same_v<Code, float> &&
    TaskThreads == 128 && !PerPath && !CaptureWork ? 6
    // The per-path float MinSum task at 128 threads: six blocks per SM (80 registers).
    : std::is_same_v<Real, float> && Interface == SectorInterfaceRule::MinSum && !NodeWaves && std::is_same_v<Code, float> &&
    TaskThreads == 128 && PerPath && !CaptureWork ? 6
    // The per-path float MinSum task at 64 threads: twelve blocks per SM (80 registers).
    : std::is_same_v<Real, float> && Interface == SectorInterfaceRule::MinSum && !NodeWaves && std::is_same_v<Code, float> &&
    TaskThreads == 64 && PerPath && !CaptureWork ? 12
    // The per-path float MinSum warp task: twenty-four blocks per SM (80 registers).
    : std::is_same_v<Real, float> && Interface == SectorInterfaceRule::MinSum && !NodeWaves && std::is_same_v<Code, float> &&
    TaskThreads == 32 && PerPath && !CaptureWork ? 24
    : 0;
template <typename Real, SectorInterfaceRule Interface, bool NodeWaves, typename Code,
          int TaskThreads = 32, bool PerPath = false, bool CaptureWork = false>
__global__ void __launch_bounds__(segmented_min_blocks<Real, Interface, NodeWaves, Code, TaskThreads, PerPath, CaptureWork> ? TaskThreads : 0,
                                  segmented_min_blocks<Real, Interface, NodeWaves, Code, TaskThreads, PerPath, CaptureWork>)
segmented_trajectories(Plan<Real> p, Storage<Real> storage, SegmentState segments,
        const std::uint8_t *input, std::size_t shots, int *error) {
    static_assert(listed_kernel<segmented_trajectories<Real, Interface,
        NodeWaves, Code, TaskThreads, PerPath, CaptureWork>>, "Update the sector kernel census");
    using Group = SectorTaskGroup<TaskThreads>;
    static_assert(!CaptureWork || NodeWaves);
    const std::size_t slot = blockIdx.x;
    const std::size_t shot = slot / p.paths;
    if (shot >= shots) return;
    if (slot % p.paths == 0 && Group::rank() == 0 && !(segments.flags[slot] & SegmentState::Initialized))
        storage.repair_count[shot] = 0;
    trajectory_body<Group, Interface, NodeWaves, CaptureWork, Code, PerPath, true>(
        p, storage, input, slot, slot, slot, slot, error, segments);
}
template <typename Real, SectorInterfaceRule Interface, bool NodeWaves,
          int TaskThreads = 32, bool CaptureWork = false>
__global__ void mixed_segmented_trajectories(Plan<Real> p, MixedStorage<Real> mixed, SegmentState segments,
        const std::uint8_t *input, std::size_t shots, int *error) {
    static_assert(listed_kernel<mixed_segmented_trajectories<Real, Interface,
        NodeWaves, TaskThreads, CaptureWork>>, "Update the sector kernel census");
    using Group = SectorTaskGroup<TaskThreads>;
    static_assert(!CaptureWork || NodeWaves);
    const std::size_t slot = blockIdx.x;
    const std::size_t shot = slot / p.paths;
    if (shot >= shots) return;
    if (slot % p.paths == 0 && Group::rank() == 0 && !(segments.flags[slot] & SegmentState::Initialized))
        mixed.common.repair_count[shot] = 0;
    const int type = mixed.path_types[slot % p.paths];
    if (type == 0)
        mixed_trajectory<Group, Interface, false, NodeWaves, CaptureWork, Real, true>(
            p, mixed, input, slot, slot, type, error, segments);
    else if (type == 1)
        mixed_trajectory<Group, Interface, false, NodeWaves, CaptureWork, std::int16_t, true>(
            p, mixed, input, slot, slot, type, error, segments);
    else
        mixed_trajectory<Group, Interface, false, NodeWaves, CaptureWork, std::int8_t, true>(
            p, mixed, input, slot, slot, type, error, segments);
}

// A register-allocation variant of the same body for cache-resident horizontal visits.
template <typename Real>
__global__ __launch_bounds__(128, 6) void bounded_segmented_trajectories(
        Plan<Real> p, Storage<Real> storage, SegmentState segments,
        const std::uint8_t *input, std::size_t shots, int *error) {
    static_assert(std::is_same_v<Real, float> && listed_kernel<bounded_segmented_trajectories<Real>>,
                  "Update the sector kernel census");
    using Group = SectorTaskGroup<128>;
    const std::size_t slot = blockIdx.x, shot = slot / p.paths;
    if (shot >= shots) return;
    if (slot % p.paths == 0 && Group::rank() == 0 && !(segments.flags[slot] & SegmentState::Initialized))
        storage.repair_count[shot] = 0;
    trajectory_body<Group, ExactLaneInterface, true, false, Real, false, true>(
        p, storage, input, slot, slot, slot, slot, error, segments);
}
// Per-path exchange records and prior_policy = hard_reweight: every (shot, path) of the cohort is a task over the
// segmented frames, in floating local state. A soft path runs to its end in the first advance; a hard path
// pauses before each visit consuming a sector with a repair, and the host runs that sector's auxiliary solves
// (prepare_auxiliary_repair) between advances.
// Preempt: the cohort has a vertical path under path-order arrival (iteration_vertical_preempt); every other launch takes
// the instance without it.
// The float32 lane Exact task on node waves (one numeric policy) holds three 128-thread blocks a multiprocessor, 168
// registers, or one 512-thread block, 128: the batch-one task runs only where its registers leave room for 512 threads.
// A (0, 0) pair emits no directive.
template <typename Real, SectorInterfaceRule Interface, bool NodeWaves, int TaskThreads, bool PerPath, bool CaptureWork, bool Preempt>
inline constexpr int reweight_min_blocks = std::is_same_v<Real, float> && Interface == ExactLaneInterface && NodeWaves &&
    !PerPath && !CaptureWork && !Preempt ? (TaskThreads == 128 ? 3 : TaskThreads == 512) : 0;
template <typename Real, SectorInterfaceRule Interface, bool NodeWaves, int TaskThreads = 32, bool PerPath = false,
          bool CaptureWork = false, bool Preempt = false>
__global__ void __launch_bounds__(reweight_min_blocks<Real, Interface, NodeWaves, TaskThreads, PerPath, CaptureWork, Preempt> ? TaskThreads : 0,
                                  reweight_min_blocks<Real, Interface, NodeWaves, TaskThreads, PerPath, CaptureWork, Preempt>)
reweight_trajectories(Plan<Real> p, Storage<Real> storage, SegmentState segments,
        PathExchanges<Real> exchange, const std::uint8_t *input, std::size_t shots, int *error) {
    static_assert(listed_kernel<reweight_trajectories<Real, Interface, NodeWaves, TaskThreads, PerPath, CaptureWork,
                                                      Preempt>>,
                  "Update the sector kernel census");
    using Group = SectorTaskGroup<TaskThreads>;
    static_assert(!CaptureWork || NodeWaves);
    const std::size_t slot = blockIdx.x;
    const std::size_t shot = slot / p.paths;
    if (shot >= shots) return;
    if (slot % p.paths == 0 && Group::rank() == 0 && !(segments.flags[slot] & SegmentState::Initialized))
        storage.repair_count[shot] = 0;
    trajectory_body<Group, Interface, NodeWaves, CaptureWork, Real, PerPath, true, PathExchanges<Real>, Preempt>(
        p, storage, input, slot, slot, slot, slot, error, segments, exchange);
}

// A register-allocation variant of the same body for a launch that fills the device: the float32 lane Exact task on
// node waves (128 threads, one numeric policy, no work capture, no preemption) held to kBoundedReweightBlocks blocks
// a multiprocessor. A task waits on memory for most of its cycles, so such a launch gains by the tasks the device
// holds; a launch the device holds at once keeps the unbounded entry and its shorter task.
// A cohort without a vertical path or a min-sum path takes the instance on PlainPathExchanges: every task pays for the
// code and the registers of both, run or not. Of these, a cohort of three-visit soft paths takes ThreeVisitExchanges
// for a launch of more than four times the tasks the device holds: its tasks load and store fewer frames and gain by
// more blocks.
// A call's first launch has every slot of its paths to run and a block for each, on a grid of paths by shots: a slot that
// comes from the block's index leaves the addresses to the registers its threads share.
template <class Exchange> inline constexpr int kBoundedReweightBlocks = Exchange::three_visits ? 7 : 5;
template <typename Real, class Exchange>
__global__ __launch_bounds__(128, kBoundedReweightBlocks<Exchange>) void bounded_reweight_trajectories(
        Plan<Real> p, Storage<Real> storage, SegmentState segments, Exchange exchange,
        const std::uint8_t *input, int *error) {
    static_assert(std::is_same_v<Real, float> && listed_kernel<bounded_reweight_trajectories<Real, Exchange>>,
                  "Update the sector kernel census");
    using Group = SectorTaskGroup<128>;
    const std::size_t shot = blockIdx.y, slot = shot * p.paths + blockIdx.x;
    if (blockIdx.x == 0 && Group::rank() == 0 && !(segments.flags[slot] & SegmentState::Initialized))
        storage.repair_count[shot] = 0;
    trajectory_body<Group, ExactLaneInterface, true, false, Real, false, true, Exchange, false>(
        p, storage, input, slot, slot, slot, slot, error, segments, exchange);
}
// The other launches of such a call find most slots done or held. Their grid is the tasks the device holds, and a block
// runs listed slots (list_live_slots) one after another until none is left, where a block of its own for each slot would
// cost most of the launch's time. No slot's work reads another's, so the order they are taken in changes no answer.
template <typename Real, class Exchange>
__global__ __launch_bounds__(128, kBoundedReweightBlocks<Exchange>) void listed_reweight_trajectories(
        Plan<Real> p, Storage<Real> storage, SegmentState segments, Exchange exchange,
        const std::uint8_t *input, SlotList list, int *error) {
    static_assert(std::is_same_v<Real, float> && listed_kernel<listed_reweight_trajectories<Real, Exchange>>,
                  "Update the sector kernel census");
    using Group = SectorTaskGroup<128>;
    __shared__ unsigned taken;
    // A block's first slot is the one of its own index, and `next` hands out those behind the grid's.
    for (unsigned at = blockIdx.x; at < *list.count(); at = taken) {
        const std::size_t slot = list.slots()[at];
        if (slot % p.paths == 0 && Group::rank() == 0 && !(segments.flags[slot] & SegmentState::Initialized))
            storage.repair_count[slot / p.paths] = 0;
        trajectory_body<Group, ExactLaneInterface, true, false, Real, false, true, Exchange, false>(
            p, storage, input, slot, slot, slot, slot, error, segments, exchange);
        Group::sync();
        if (Group::rank() == 0) taken = gridDim.x + atomicAdd(list.next(), 1U);
        Group::sync();
    }
}

// The cluster batch-one form of reweight_trajectories: a (shot, path) task is a cluster of four 512-thread CTAs
// (SectorTaskGroup<2048>), each CTA held to the 512-thread register budget, 128 a thread, with or without work
// capture. Its body is the CTA entry's.
template <typename Real, SectorInterfaceRule Interface, bool PerPath = false, bool CaptureWork = false>
__global__ void __launch_bounds__(512, 1) cluster_reweight_trajectories(Plan<Real> p, Storage<Real> storage,
        SegmentState segments, PathExchanges<Real> exchange, const std::uint8_t *input, std::size_t shots, int *error) {
    static_assert(listed_kernel<cluster_reweight_trajectories<Real, Interface, PerPath, CaptureWork>>,
                  "Update the sector kernel census");
    using Group = SectorTaskGroup<2048>;
    const std::size_t slot = Group::task();
    const std::size_t shot = slot / p.paths;
    if (shot >= shots) return;
    if (slot % p.paths == 0 && Group::rank() == 0 && !(segments.flags[slot] & SegmentState::Initialized))
        storage.repair_count[shot] = 0;
    trajectory_body<Group, Interface, true, CaptureWork, Real, PerPath, true, PathExchanges<Real>, false>(
        p, storage, input, slot, slot, slot, slot, error, segments, exchange);
}

// The branch entries: one branch of a branched batch-one launch (the owner's branch_launch) of the float32 lane Exact
// per-path exchange cohort on node waves. Hard = false runs the cohort's soft paths and Hard = true its hard paths;
// a task of the other kind returns at once, so the two launches of a call run beside each other on two streams. The
// host clears the shots' repair counters before both, so neither entry does. The bodies are the 512-thread entry's
// and the cluster entry's; every launch that does not branch runs those entries, whose instances this leaves as they
// are.
template <bool Hard, bool PerPath = false, bool CaptureWork = false>
__global__ void __launch_bounds__(512, 1) branch_reweight_trajectories(Plan<float> p, Storage<float> storage,
        SegmentState segments, PathExchanges<float> exchange, const std::uint8_t *input, std::size_t shots, int *error) {
    static_assert(listed_kernel<branch_reweight_trajectories<Hard, PerPath, CaptureWork>>,
                  "Update the sector kernel census");
    using Group = SectorTaskGroup<512>;
    const std::size_t slot = blockIdx.x;
    if (slot / p.paths >= shots || exchange.hard(int(slot % p.paths)) != Hard) return;
    trajectory_body<Group, ExactLaneInterface, true, CaptureWork, float, PerPath, true, PathExchanges<float>, false>(
        p, storage, input, slot, slot, slot, slot, error, segments, exchange);
}
template <bool Hard, bool PerPath = false, bool CaptureWork = false>
__global__ void __launch_bounds__(512, 1) cluster_branch_reweight_trajectories(Plan<float> p, Storage<float> storage,
        SegmentState segments, PathExchanges<float> exchange, const std::uint8_t *input, std::size_t shots, int *error) {
    static_assert(listed_kernel<cluster_branch_reweight_trajectories<Hard, PerPath, CaptureWork>>,
                  "Update the sector kernel census");
    using Group = SectorTaskGroup<2048>;
    const std::size_t slot = Group::task();
    if (slot / p.paths >= shots || exchange.hard(int(slot % p.paths)) != Hard) return;
    trajectory_body<Group, ExactLaneInterface, true, CaptureWork, float, PerPath, true, PathExchanges<float>, false>(
        p, storage, input, slot, slot, slot, slot, error, segments, exchange);
}
#ifndef LDPC_SECTOR_THREADS
// Repair admission for one problem, a (shot, path) pair, with no host survivor
// list or posterior download. A launch covers `count` paths from `first`, and
// problem = shot * count + (path - first) indexes its target, LLR, correction and
// flag rows. The per-path repair (every path in one chain) repairs each path
// whose own BP proved nothing, from its own state, all paths of all shots
// concurrently; sector 1 is solved only when sector 0 was satisfied or
// repaired, as on the CPU.
// One typed input gather for terminal and intervisit solver entries.
#include "sector_gather_repair_body.inc"
template <typename Real>
__device__ __forceinline__ bool limit_decided(const Plan<Real> &p, const Storage<Real> &state, std::size_t shot) {
    if (!p.correction_limit) return false;
    const int *count = state.conv_count + shot * p.checkpoints;
    return p.arrival ? count[0] > 0 : count[p.checkpoints - 1] >= p.correction_limit;
}
// The votes on the commits of a shot's proofs (SectorOptions::commit_votes): the paths [0, n) that take part in the shot,
// up to the first by which `votes` proofs, the cheapest so far among them, commit the same, or for negative `votes` by
// which those lead the other paths so far by as many; 0 where none of the `ran` paths settles it. It is the CPU's rule in
// path order (SectorDecoder::settled_lanes). Every warp of the CTA enters. A step reads the votes of as many paths, a
// warp a path, and warp 0 counts them in order; its lane i keeps the word of path i, and the words of a larger cohort's
// later paths are read again where a cheaper proof asks for them. A lane loads kVotedWords words of a row together. It
// stays out of line: most shots pass it by, and one shot feels each instruction line it loads.
inline constexpr int kVotedWords = 8;
template <int Words>
__device__ __noinline__ int voted_paths(const SectorResult *records, const unsigned *rows, const std::uint64_t *commits,
                                        int width, int votes, int ran) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const auto voted = [&](int path) { return records[path].proved && records[path].valid; };
    const auto word_of = [&](int path) {
        const unsigned *row = rows + std::size_t(path) * width;
        std::uint64_t word = 0;
        for (int first = lane; first < width; first += 32 * Words) {
            unsigned set[Words];
#pragma unroll
            for (int u = 0; u < Words; ++u) set[u] = first + 32 * u < width ? row[first + 32 * u] : 0U;
#pragma unroll
            for (int u = 0; u < Words; ++u)
                for (; set[u]; set[u] &= set[u] - 1) word ^= commits[32 * (first + 32 * u) + __ffs(set[u]) - 1];
        }
        for (int offset = 16; offset; offset >>= 1) word ^= __shfl_xor_sync(warp_mask, word, offset);
        return word;
    };
    __shared__ std::uint64_t words[32];
    __shared__ double costs[32];
    __shared__ int tiers[32], settled;  // tier -1: the path gives no vote
    sector_detail::CommitVote best;
    std::uint64_t own = 0;
    bool kept = false;
    int same = 0, found = 0;
    for (int first = 0; first < ran && !found; first += warps) {
        const int mine = first + warp;
        const bool gives = mine < ran && voted(mine);
        const std::uint64_t word = gives ? word_of(mine) : 0;
        if (lane == 0) {
            words[warp] = word;
            costs[warp] = gives ? records[mine].cost : 0;
            tiers[warp] = gives ? records[mine].sector_only : -1;
        }
        __syncthreads();
        if (warp == 0) {
            for (int m = first; m < min(first + warps, ran) && !found; ++m) {
                if (tiers[m - first] < 0) continue;
                const sector_detail::CommitVote vote{costs[m - first], words[m - first], std::uint8_t(tiers[m - first])};
                if (same && !vote.precedes(best)) same += vote.word == best.word;
                else {
                    best = vote;
                    same = 1 + __popc(__ballot_sync(warp_mask, kept && own == vote.word));
                    for (int i = 32; i < m; ++i) same += voted(i) && word_of(i) == vote.word;
                }
                if (lane == m) { own = vote.word; kept = true; }
                if (votes < 0 ? 2 * same - (m + 1) >= -votes : same >= votes) found = m + 1;
            }
            if (lane == 0) settled = found;
        }
        __syncthreads();
        found = settled;
        __syncthreads();
    }
    return found;
}
template <typename Real>
__device__ __forceinline__ int voted_paths(const Plan<Real> &p, const Storage<Real> &state, std::size_t shot, int votes, int ran) {
    const std::size_t width = row_words(p.parents), slot = shot * p.paths;
    return voted_paths<kVotedWords>(state.results + slot, state.best + slot * width, p.commit_words(), int(width), votes, ran);
}
// The outranked terminal repair, the CPU's rule: under proof = logical_sector with cost selection and no
// correction_limit a repaired candidate certifies the logical sector alone and ranks after every whole-syndrome
// candidate, so a shot of which any path holds one (or the zero correction a shifted-zero target seeds) solves no
// terminal repair. The paths have joined and a repair files no whole-syndrome candidate, so the records read here
// are final. Under Plan::votes only the paths that take part in the shot are repaired, and only theirs outrank: those up
// to the votes-th proof always do, and the words are read where that proof leaves the question open. The joint repair
// (Plan::joint) compares the ends of a shot that the votes leave open, and there a whole-syndrome candidate outranks the
// paths behind it alone.
template <typename Real>
__device__ __forceinline__ bool repair_outranked(const Plan<Real> &p, const Storage<Real> &state, std::size_t shot, int path) {
    const bool ranked = p.proof_sector >= 0 && !p.first_path && !p.correction_limit;
    if (!ranked && !p.votes) return false;
    const SectorResult *held = state.results + shot * p.paths;
    if (p.joint) {
        int proofs = 0;
        bool behind = false, cut = false;
        for (int k = 0; k < p.paths; ++k) {
            behind |= k < path && held[k].valid && !held[k].sector_only;
            cut |= held[k].proved && !held[k].valid;
            proofs += held[k].proved && held[k].valid;
        }
        if (behind) return true;
        if (!cut && !(p.votes && proofs >= abs(p.votes) && voted_paths(p, state, shot, p.votes, p.paths))) return false;
    }
    int k = 0;
    for (int proofs = 0; k < p.paths; ++k) {
        if (ranked && held[k].valid && !held[k].sector_only) return true;
        if (p.votes && held[k].proved && held[k].valid && ++proofs == abs(p.votes)) break;
    }
    if (k == p.paths) return false;
    const int settled = voted_paths(p, state, shot, p.votes, p.paths), part = settled ? settled : p.paths;
    bool outranked = path >= part;
    for (++k; k < part; ++k) outranked |= ranked && held[k].valid && !held[k].sector_only;
    return outranked;
}
// Whether a (shot, path)'s terminal repair may compete: under arrival the path latched kArrivalRepair, otherwise
// K convergences did not decide the shot and no whole-syndrome candidate outranks it (repair_outranked).
template <typename Real>
__device__ __forceinline__ bool repair_open(const Plan<Real> &p, const Storage<Real> &state, std::size_t shot,
                                            std::size_t slot) {
    if (p.correction_limit && p.arrival)
        return state.path_conv[slot] == kArrivalRepair &&
               lower_converged(p, state.path_conv, shot, int(slot % p.paths)) < p.correction_limit;
    return !limit_decided(p, state, shot) && !repair_outranked(p, state, shot, int(slot % p.paths));
}
#include "sector_prepare_repair_body.inc"
template <typename Real, typename Code, bool PerPath>
__global__ void prepare_repair(Plan<Real> p, Storage<Real> state, const std::uint8_t *input, int first,
                               int count, int sector, std::uint8_t *target, Real *llrs,
                               std::uint8_t *correction, std::uint8_t *satisfied,
                               std::uint8_t *active, const std::uint8_t *previous,
                               bool solver_exists) {
    const std::size_t problem = blockIdx.x, shot = problem / std::size_t(count);
    const int path = first + int(problem % std::size_t(count));
    prepare_repair_body<Code, PerPath>(
        p, state, input, shot, problem, shot * p.paths + path, path, sector, target, llrs,
        correction, satisfied, active, previous, solver_exists);
}
// Every path of heterogeneous local storage at once: each problem
// reads its path's storage type and compact slot. A block owns one problem, so
// the type switch is block-uniform.
template <typename Real>
__global__ void prepare_mixed_every_repair(
        Plan<Real> p, MixedStorage<Real> mixed, const std::uint8_t *input, int sector,
        std::uint8_t *target, Real *llrs, std::uint8_t *correction, std::uint8_t *satisfied,
        std::uint8_t *active, const std::uint8_t *previous, bool solver_exists) {
    const std::size_t problem = blockIdx.x, shot = problem / std::size_t(p.paths);
    const int path = int(problem % std::size_t(p.paths)), type = mixed.path_types[path];
    Storage<Real> typed = mixed.common;
    for (int s = 0; s < 2; ++s)
        typed.posterior[s] = mixed.typed[type].posterior[s];
    const std::size_t slot = shot * std::size_t(mixed.paths_per_type[type]) +
        std::size_t(mixed.path_type_indices[path]);
    if (type == 0)
        prepare_repair_body<Real, true>(p, typed, input, shot, problem, slot, path, sector, target, llrs,
                                        correction, satisfied, active, previous, solver_exists);
    else if (type == 1)
        prepare_repair_body<std::int16_t, true>(p, typed, input, shot, problem, slot, path, sector, target,
                                                llrs, correction, satisfied, active, previous, solver_exists);
    else
        prepare_repair_body<std::int8_t, true>(p, typed, input, shot, problem, slot, path, sector, target,
                                               llrs, correction, satisfied, active, previous, solver_exists);
}
// Selected boundaries use independent paused-sector admission. Terminal
// admission keeps its per-path and sector-one dependency predicates.
// Both consume the current hard/proof/attempt cache without multiplying local H.
// `Source`: a hard path's pause before a consuming visit names the other sector, the one its row comes from.
#include "sector_prepare_segmented_repair_body.inc"
template <typename Real, typename Code, bool PerPath, bool Selected>
__global__ void prepare_segmented_repair(Plan<Real> p, Storage<Real> state, SegmentState segments,
        const std::uint8_t *input, int first, int count, int sector, std::uint8_t *target,
        Real *llrs, std::uint8_t *correction, std::uint8_t *satisfied, std::uint8_t *active,
        const std::uint8_t *previous, bool solver_exists, const int *error) {
    const std::size_t problem = blockIdx.x, shot = problem / std::size_t(count);
    const int path = first + int(problem % std::size_t(count));
    prepare_segmented_repair_body<Code, PerPath, Selected>(p, state, segments, input, shot, problem,
        shot * p.paths + path, path, sector, target, llrs, correction, satisfied, active, previous, solver_exists, error);
}
// The auxiliary solves of a stage of reweight_trajectories: each hard path paused before a visit consuming
// `sector`'s row and not yet certified there.
template <typename Real, bool PerPath>
__global__ void prepare_auxiliary_repair(Plan<Real> p, Storage<Real> state, SegmentState segments,
        const std::uint8_t *input, int sector, std::uint8_t *target, Real *llrs, std::uint8_t *correction,
        std::uint8_t *satisfied, std::uint8_t *active, bool solver_exists, const int *error) {
    const std::size_t problem = blockIdx.x, shot = problem / std::size_t(p.paths);
    const int path = int(problem % std::size_t(p.paths));
    prepare_segmented_repair_body<Real, PerPath, true, Real, true>(p, state, segments, input, shot, problem,
        problem, path, sector, target, llrs, correction, satisfied, active, nullptr, solver_exists, error);
}
template <typename Real, bool Selected>
__global__ void prepare_mixed_segmented_repair(Plan<Real> p, MixedStorage<Real> mixed, SegmentState segments,
        const std::uint8_t *input, int first, int count, int sector, std::uint8_t *target,
        Real *llrs, std::uint8_t *correction, std::uint8_t *satisfied, std::uint8_t *active,
        const std::uint8_t *previous, bool solver_exists, const int *error) {
    const std::size_t problem = blockIdx.x, shot = problem / std::size_t(count);
    const int path = first + int(problem % std::size_t(count)), type = mixed.path_types[path];
    Storage<Real> typed = mixed.common;
    for (int s = 0; s < 2; ++s) typed.posterior[s] = mixed.typed[type].posterior[s];
    const std::size_t slot = shot * std::size_t(mixed.paths_per_type[type]) + std::size_t(mixed.path_type_indices[path]);
    if (type == 0)
        prepare_segmented_repair_body<Real, true, Selected>(p, typed, segments, input, shot, problem, slot,
            path, sector, target, llrs, correction, satisfied, active, previous, solver_exists, error);
    else if (type == 1)
        prepare_segmented_repair_body<std::int16_t, true, Selected>(p, typed, segments, input, shot, problem, slot,
            path, sector, target, llrs, correction, satisfied, active, previous, solver_exists, error);
    else
        prepare_segmented_repair_body<std::int8_t, true, Selected>(p, typed, segments, input, shot, problem, slot,
            path, sector, target, llrs, correction, satisfied, active, previous, solver_exists, error);
}
// Row repair of a shot no path proved (paths > 1 under first-valid selection, or the complete-round limit),
// the CPU's arithmetic in the same order: a row over every path's terminal local posterior of `sector`, the
// first-two row (the L2-normalised mean of paths 0 and 1) or the combined row (every path, by the SECS rule
// alpha0 + 1.5/M sum clip(P - alpha0, +-8)). A path's L2 norm is one lane's sequential
// double sum of squares (sector_detail::l2_inverse on an extreme row). One warp a problem; problem = row *
// shots + shot, so a row's problems are one contiguous block finish_repair reads. The launch for sector 0 also
// writes the paths' strict-majority threshold seed into path 0's threshold and best frames (the lift seed and
// an unresolved shot's answer).
template <typename Real, typename Read>
__device__ __forceinline__ void gather_row_body(
        const Plan<Real> &p, Storage<Real> state, const std::uint8_t *input, std::size_t shot,
        std::size_t problem, int sector, bool first_two, bool seed, Read &&read, std::uint8_t *target,
        Real *llrs, std::uint8_t *correction, std::uint8_t *satisfied, std::uint8_t *active,
        const std::uint8_t *previous, bool solver_exists) {
    __shared__ double inverse[32];
    const int lane = lane_index();
    const Graph<Real> g = p.sector[sector];
    bool needed = true;
    for (int k = 0; k < p.paths; ++k) needed &= !state.results[shot * p.paths + k].valid;
    if (seed && needed) {
        const std::size_t first = shot * p.paths;
        const std::size_t words = row_words(p.parents);
        for (std::size_t w = lane; w < words; w += 32) {
            unsigned majority = 0;
            for (int bit = 0; bit < 32; ++bit) {
                int votes = 0;
                for (int k = 0; k < p.paths; ++k) votes += state.threshold[(first + k) * words + w] >> bit & 1U;
                majority |= unsigned(2 * votes > p.paths) << bit;
            }
            state.threshold[first * words + w] = state.best[first * words + w] = majority;
        }
    }
    if (sector == 1 && p.proof_sector < 0) needed &= previous[problem] != 0;
    if (lane == 0) {
        active[problem] = 0;
        satisfied[problem] = 0;
    }
    if (!needed) return;
    const int paths = first_two ? min(p.paths, 2) : p.paths;
    const bool secs = !first_two;
    Real *row = llrs + problem * g.columns;
    for (int c = lane; c < g.columns; c += 32) row[c] = 0;
    for (int base = 0; base < paths; base += 32) {
        const int k = base + lane;
        double inv = 1.0;
        if (!secs && k < paths) {
            double sum = 0.0;
            for (int c = 0; c < g.columns; ++c) {
                const double value = read(k, c);
                sum += value * value;
            }
            inv = sector_detail::l2_inverse(sum, g.columns, [&](int c) { return read(k, c); });
        }
        // A row too small for its inverse (l2_inverse's +infinity) takes tiny_row_inverse, its entries scaled.
        const bool tiny = inv > std::numeric_limits<double>::max();
        if (tiny) inv = sector_detail::tiny_row_inverse(g.columns, [&](int c) { return read(k, c); });
        inverse[lane] = inv;
        const unsigned tiny_lanes = __ballot_sync(warp_mask, tiny);
        __syncwarp(warp_mask);
        if (tiny_lanes) {
            // A group holding such a row sums in the same path order, those rows' entries scaled first.
            for (int c = lane; c < g.columns; c += 32) {
                Real sum = row[c];
                for (int j = 0; j < 32 && base + j < paths; ++j) {
                    const Real value = read(base + j, c);
                    const double scale = tiny_lanes >> j & 1u ? sector_detail::kTinyRowScale : 1.0;
                    sum += Real(double(value) * scale * inverse[j]);
                }
                row[c] = sum;
            }
            __syncwarp(warp_mask);
            continue;
        }
        for (int c = lane; c < g.columns; c += 32) {
            Real sum = row[c];
            for (int j = 0; j < 32 && base + j < paths; ++j) {
                const Real value = read(base + j, c);
                if (secs) {
                    const Real term = value - g.alpha0[c];
                    sum += term < Real(-8) ? Real(-8) : Real(8) < term ? Real(8) : term;
                } else {
                    sum += Real(double(value) * inverse[j]);
                }
            }
            row[c] = sum;
        }
        __syncwarp(warp_mask);
    }
    const auto *original = p.detectors ? input + shot * p.detectors : input;
    prepare_local_target(p, g, original, target + problem * g.rows);
    for (int c = lane; c < g.columns; c += 32) {
        const Real value = bp::sanitize_handoff_llr(
            secs ? g.alpha0[c] + Real(1.5) / Real(paths) * row[c] : row[c] / Real(paths));
        row[c] = value;
        correction[problem * g.columns + c] = value <= 0;
    }
    __syncwarp(warp_mask);
    const bool ok = local_proof(g, row, target + problem * g.rows,
                                state.residual + problem * residual_bytes(p) + group_bytes(p.groups));
    if (lane == 0) {
        satisfied[problem] = ok;
        active[problem] = !ok && solver_exists;
        if (!ok && solver_exists) atomicAdd(state.repair_count + shot, 1);
    }
}
// `first_two`: row 0 is the first-two row (row 1, when present, is the combined row, the SECS row).
template <typename Real, typename Code, bool PerPath>
__global__ void gather_rows(Plan<Real> p, Storage<Real> state, const std::uint8_t *input, std::size_t shots,
                            int sector, bool first_two, std::uint8_t *target, Real *llrs,
                            std::uint8_t *correction, std::uint8_t *satisfied, std::uint8_t *active,
                            const std::uint8_t *previous, bool solver_exists) {
    const std::size_t problem = blockIdx.x, shot = problem % shots;
    const int row = int(problem / shots);
    const Graph<Real> g = p.sector[sector];
    const auto *post = static_cast<const Code *>(state.posterior[sector]);
    gather_row_body(p, state, input, shot, problem, sector, row == 0 && first_two,
        sector == max(p.proof_sector, 0) && row == 0,
        [&](int path, int column) {
            return physical_value(p, local_numerics<Code, PerPath>(p, path),
                                  post[(shot * p.paths + path) * g.columns + column]);
        }, target, llrs, correction, satisfied, active, previous, solver_exists);
}
// The rows over heterogeneous local storage: each path reads its own storage type and compact slot.
template <typename Real>
__global__ void gather_mixed_rows(Plan<Real> p, MixedStorage<Real> mixed, const std::uint8_t *input,
                                  std::size_t shots, int sector, bool first_two, std::uint8_t *target,
                                  Real *llrs, std::uint8_t *correction, std::uint8_t *satisfied,
                                  std::uint8_t *active, const std::uint8_t *previous, bool solver_exists) {
    const std::size_t problem = blockIdx.x, shot = problem % shots;
    const int row = int(problem / shots);
    const Graph<Real> g = p.sector[sector];
    gather_row_body(p, mixed.common, input, shot, problem, sector, row == 0 && first_two,
        sector == max(p.proof_sector, 0) && row == 0, [&](int path, int column) -> Real {
            const int type = mixed.path_types[path];
            const std::size_t slot = shot * std::size_t(mixed.paths_per_type[type]) +
                std::size_t(mixed.path_type_indices[path]);
            const void *base = mixed.typed[type].posterior[sector];
            if (type == 0)
                return static_cast<const Real *>(base)[slot * g.columns + column];
            if (type == 1)
                return physical_value(p, local_numerics<std::int16_t, true>(p, path),
                                      static_cast<const std::int16_t *>(base)[slot * g.columns + column]);
            return physical_value(p, local_numerics<std::int8_t, true>(p, path),
                                  static_cast<const std::int8_t *>(base)[slot * g.columns + column]);
        }, target, llrs, correction, satisfied, active, previous, solver_exists);
}
// The group price of ensemble_b_price: abar_a, the exact group aggregate of clip(lambda_j + mean_j) over the parents j of
// group a, mean_j the mean in path order of the shot's `saved` publications. One warp takes the group's parents 32 at a
// time, and every lane adds their phi terms in ascending order by shuffle, so the double sum keeps the CPU's order.
template <typename Real>
__device__ __forceinline__ double aggregate_price(const Plan<Real> &p, const Storage<Real> &state, std::size_t shot,
                                                  const Graph<Real> &g, int saved, int a) {
    const int lane = threadIdx.x & 31, end = g.groups[a + 1];
    double sum = 0;
    unsigned negative = 0;
    for (int base = g.groups[a]; base < end; base += 32) {
        double term = 0;
        bool below = false;
        if (base + lane < end) {
            const int j = g.parents[base + lane];
            double mean = 0;
            for (int k = 0; k < p.paths; ++k) {
                const int index = p.soft_index[k];
                if (index >= 0 && state.stage0_saved[shot * p.paths + k])
                    mean += double(state.stage0_pub[(shot * p.soft_count + index) * p.parents + j]);
            }
            if (saved > 1) mean /= saved;
            const double m = fmin(fmax(p.lambda[j] + mean, -double(p.cap)), double(p.cap));
            below = m < 0.0;
            term = sector_detail::phi_of<double>(fabs(m));
        }
        negative ^= __popc(__ballot_sync(warp_mask, below)) & 1U;
        for (int i = 0; i < min(32, end - base); ++i) sum += __shfl_sync(warp_mask, term, i);
    }
    const double magnitude = sector_detail::phi_of<double>(sum);
    return negative ? -magnitude : magnitude;
}
// Lifts one problem's two sector solutions and proves them on the original
// syndrome. Concurrent paths of a shot own their own slots; an ordered prefix's
// row repair (one problem a shot) shares the shot's scratch, and its per-path
// repair (every path of a shot at once) a slot's. One TaskThreads
// group a problem: a warp, or a whole 512-thread CTA for a launch of fewer
// problems than multiprocessors; the lift and proof are group-strided, so the
// width moves no byte.
template <typename Real, int TaskThreads>
__global__ void finish_repair(Plan<Real> p, Storage<Real> state, const std::uint8_t *input, int first,
                              int count, const std::uint8_t *x, const std::uint8_t *z,
                              const std::uint8_t *x_ok, const std::uint8_t *z_ok) {
    using Group = SectorTaskGroup<TaskThreads>;
    const std::size_t problem = blockIdx.x, shot = problem / std::size_t(count);
    const int path = first + int(problem % std::size_t(count));
    const std::size_t slot = shot * p.paths + path;
    const std::size_t scratch_slot = p.prefix && count == 1 ? shot : slot;
    auto *candidate = state.lift + scratch_slot * row_words(p.parents);
    if (p.proof_sector >= 0) {
        // proof = logical_sector: sector s's solution alone, lifted canonically.
        const int s = p.proof_sector;
        if (!(s ? z_ok : x_ok)[problem]) return;
        const auto *u = (s ? z : x) + problem * p.sector[s].columns;
        const bool first_stage = state.stage0_select != nullptr;  // a checkpoint-0 candidate
        // Read while the shot's other blocks store their results: a record's flag byte has one writer, its own block,
        // which stores back the `proved` it loaded (set by the trajectories alone), so every load finds the same bit.
        // A saved path's mark likewise reads as saved before and after its block turns 1 into 2.
        bool priced = p.priced;
        for (int k = 0; priced && k < p.paths; ++k) priced = !state.results[shot * p.paths + k].proved;
        if (priced) {
            // The group price (ensemble_b_price), only on a shot no path's BP proved: the sum, over the groups u flips
            // (ascending), of aggregate_price; the slot keeps the cheaper price (a tie keeps the earlier candidate).
            // On a one-warp task that warp prices the groups in turn; on a wider one each warp prices one flipped
            // group of every `warps`, and rank 0 adds the groups' terms in ascending order.
            double price = 0;
            const int lane = Group::rank() & 31;
            const Graph<Real> &g = p.sector[s];
            int saved = 0;
            for (int k = 0; k < p.paths; ++k) saved += p.soft_index[k] >= 0 && state.stage0_saved[shot * p.paths + k];
            const auto group_price = [&](int a) { return aggregate_price(p, state, shot, g, saved, a); };
            if constexpr (Group::width == 32) {
                for (int first = 0; first < g.original_columns; first += 32)
                    for (unsigned flips = __ballot_sync(warp_mask, first + lane < g.original_columns && (u[first + lane] & 1U));
                         flips; flips &= flips - 1)
                        price += group_price(first + __ffs(flips) - 1);
            } else {
                // A block of 32 x warps groups a step: warp w ballots chunk w, and the block's flipped groups go
                // to the warps in turn. `terms` holds one term a flipped group, in ascending group order.
                constexpr int warps = Group::width / 32;
                __shared__ unsigned flipped[warps];
                __shared__ double terms[32 * warps];
                const int warp = Group::rank() >> 5;
                for (int block = 0; block < g.original_columns; block += 32 * warps) {
                    const int first = block + 32 * warp;
                    const unsigned flips = __ballot_sync(warp_mask, first + lane < g.original_columns && (u[first + lane] & 1U));
                    if (lane == 0) flipped[warp] = flips;
                    Group::sync();
                    int count = 0;
                    for (int word = 0; word < warps; ++word)
                        for (unsigned rest = flipped[word]; rest; rest &= rest - 1, ++count)
                            if (count % warps == warp) {
                                const double term = group_price(block + 32 * word + __ffs(rest) - 1);
                                if (lane == 0) terms[count] = term;
                            }
                    Group::sync();
                    if (Group::rank() == 0)
                        for (int i = 0; i < count; ++i) price += terms[i];
                    Group::sync();
                }
            }
            if (Group::rank() == 0) {
                // The slot's incumbent is a repair this call priced, or the zero correction a shifted-zero
                // target seeds under a prior above one half. The seed is a whole-syndrome candidate: it has no
                // price and outranks every repair, as on the CPU, which prices no seeded shot.
                const SectorResult &held = state.results[slot];
                if (held.valid && (!held.sector_only || !(price < state.price[slot]))) price = NAN;
                else state.results[slot].valid = false;
            }
            price = Group::broadcast(price);
            Group::sync();
            if (isnan(price)) return;
            consider_sector<Group>(p, u, candidate, state.best + slot * row_words(p.parents), state.results[slot],
                SectorRoute::SectorRepair, path, first_stage ? 0 : p.last_checkpoint[path]);
            if (Group::rank() == 0) {
                state.price[slot] = price;
                if (first_stage) state.stage0_saved[slot] = 2;  // the finaliser's tie order: terminal repairs first
            }
            return;
        }
        consider_sector<Group>(p, u, candidate, state.best + slot * row_words(p.parents), state.results[slot],
            SectorRoute::SectorRepair, path, first_stage ? 0 : p.last_checkpoint[path]);
        return;
    }
    if (!x_ok[problem] || !z_ok[problem])
        return;
    auto *residual = state.residual + scratch_slot * residual_bytes(p);
    for (int group = Group::rank(); group < p.sector[0].original_columns; group += Group::width)
        residual[group] = x[problem * p.sector[0].columns + group];
    for (int group = Group::rank(); group < p.sector[1].original_columns; group += Group::width)
        residual[p.sector[0].original_columns + group] = z[problem * p.sector[1].columns + group];
    if (Group::rank() == 0)
        residual[p.groups] = 0;
    const auto *seed = state.threshold + slot * row_words(p.parents);
    Group::sync();
    project_groups<Group, true>(p, seed, residual);
    // Two certified local rows and an exact lift satisfy the original syndrome through
    // H_s = Hbar_s A_s; debug builds re-prove it. peel's closing barrier publishes `candidate`.
    bool lifted = peel<Group>(p, seed, candidate, residual);
#ifndef NDEBUG
    if (lifted && !original_proof<Group>(p, p.detectors ? input + shot * p.detectors : input, candidate, residual))
        lifted = false;
#endif
    if (lifted)
        consider<Group>(p, candidate, state.best + slot * row_words(p.parents), state.results[slot],
                        SectorRoute::SectorRepair, path, p.last_checkpoint[path]);
}
// cheaper()'s content order on one warp: whether `row` precedes `best`. A step reads `Words` words a lane before
// deciding them, so it overlaps many loads. Every lane returns the same answer.
template <int Words>
__device__ bool content_before(const unsigned *row, const unsigned *best, int words, int lane) {
    for (int first = lane; first - lane < words; first += 32 * Words) {
        unsigned a[Words], b[Words];
#pragma unroll
        for (int u = 0; u < Words; ++u) {
            a[u] = first + 32 * u < words ? row[first + 32 * u] : 0U;
            b[u] = first + 32 * u < words ? best[first + 32 * u] : 0U;
        }
#pragma unroll
        for (int u = 0; u < Words; ++u) {
            const auto different = __ballot_sync(warp_mask, a[u] != b[u]);
            if (different)
                return __shfl_sync(warp_mask, int(precedes(a[u], b[u])), __ffs(different) - 1);
        }
    }
    return false;
}
// Copies `count` bytes to `target`, eight at a time where the target is aligned, a share a filler. The source starts
// on an eight-byte boundary and no byte past its end is read.
__device__ __forceinline__ void copy_bytes(std::uint8_t *target, const std::uint8_t *source, int count, int filler,
                                           int fillers) {
    const int head = min(count, int(-std::uintptr_t(target) & 7U)), words = max(0, count / 8 - (head != 0));
    const auto *from = reinterpret_cast<const std::uint64_t *>(source);
    for (int i = filler; i < words; i += fillers)
        *reinterpret_cast<std::uint64_t *>(target + head + 8 * std::size_t(i)) =
            head ? from[i] >> 8 * head | from[i + 1] << (64 - 8 * head) : from[i];
    for (int i = filler; i < count - 8 * words; i += fillers) {
        const int byte = i < head ? i : 8 * words + i;
        target[byte] = source[byte];
    }
}
// The finaliser's content scan reads 4 words a lane a step.
inline constexpr int kFinaliseWords = 4;
// One CTA a shot, 32 or 256 threads (the owner's launch shape). Warp 0 ranks the paths by tier and cost; on a
// wider CTA the other warps meanwhile fill the physical row's fixed map. Paths tied on both rank by content, a
// warp a comparison: the paths of a shot usually agree, and each comparison then reads the whole row. Warp 0
// publishes the result record, and every thread joins for the parent scatter or the logical rows. `Reset` (the
// batch-one host call, which skips those
// per-call resets): after its last read each CTA returns its shot's call state (the error word (shot 0, once
// published), the proved-path minimum and the segment flags (`segment_flags`, null when unsegmented)) to the
// values the resets write. `Votes` (Plan::votes): the winner of all paths stands where it takes part in the shot; the
// votes are counted where it lies behind the votes-th proof, and the paths that do take part then compete again.
template <typename Real, bool CaptureWork, bool Reset = false, bool Votes = false>
__global__ void finalise(Plan<Real> p, Storage<Real> storage, std::size_t shots, std::uint8_t *output,
                         SectorResult *results, bool logical, int *error,
                         int *packed_error, unsigned *segment_flags = nullptr) {
    const std::size_t shot = blockIdx.x;
    if (shot >= shots)
        return;
    const int thread = lane_index(), width = int(blockDim.x), lane = thread & 31;
    const SectorResult *records = storage.results + shot * p.paths;
    const std::size_t words = row_words(p.parents);
    __shared__ int chosen, better, tied_cutoff;
    __shared__ unsigned proofs;  // the first 32 paths that proved a correction
    __shared__ double tied_cost;
    __shared__ bool tied, tied_sector_only, shot_priced, chosen_valid;
    int part = p.paths;  // the paths that compete
    for (bool again = true; again;) {
        again = false;
        if (thread < 32) {
            int selected = p.canonical;
            bool valid = false, selected_sector_only = false, ties = false;
            double selected_cost = 0;
            int selected_bank = 0;
            // correction_limit: the cutoff is the earliest checkpoint by which K paths converged (none: every
            // valid path competes); a path that converged later, or was cut before converging, does not. Under arrival,
            // once a path converged, a path's candidate (its convergence, or its repair latched as kArrivalRepair)
            // competes iff fewer than K lower paths converged.
            int cutoff = INT_MAX;
            if (p.arrival && storage.conv_count[shot * p.checkpoints] > 0)
                cutoff = INT_MAX - 1;
            // Plan::priced: a shot no path's BP proved ranks its repaired candidates by price.
            bool priced = p.priced;
            for (int first = 0; priced && first < p.paths; first += 32)
                priced = !__any_sync(warp_mask, first + lane < p.paths && records[first + lane].proved);
            if (lane == 0) shot_priced = priced;
            for (int c = 0; p.correction_limit && !p.arrival && c < p.checkpoints && cutoff == INT_MAX; ++c)
                if (storage.conv_count[shot * p.checkpoints + c] >= p.correction_limit)
                    cutoff = c;
            // Paths compete in ascending order by cheaper()'s rule (tier, cost; content below). A lane reads its
            // path's record, and the competing paths of each 32 are taken from the ballot in order.
            for (int first = 0; first < part && !(valid && p.first_path); first += 32) {
                const int mine = first + lane;
                bool admitted = false, sector_only = false, voted = false;
                double cost = 0;
                int bank = 0;
                if (mine < part) {
                    const auto &record = records[mine];
                    admitted = record.valid &&
                        (p.arrival ? lower_converged(p, storage.path_conv, shot, mine) < p.correction_limit
                                           : !(p.correction_limit && storage.path_conv[shot * p.paths + mine] > cutoff));
                    sector_only = record.sector_only;
                    voted = Votes && record.valid && record.proved;
                    // A price belongs to an admitted repair; a seeded zero correction competes on its cost.
                    cost = priced && admitted && sector_only ? storage.price[shot * p.paths + mine] : record.cost;
                    bank = priced && storage.stage0_saved[shot * p.paths + mine] == 2;
                }
                if constexpr (Votes) if (!first) {
                    const unsigned those = __ballot_sync(warp_mask, voted);
                    if (lane == 0) proofs = those;
                }
                for (unsigned competing = __ballot_sync(warp_mask, admitted); competing; competing &= competing - 1) {
                    const int source = __ffs(competing) - 1, path = first + source;
                    const double candidate_cost = __shfl_sync(warp_mask, cost, source);
                    const bool candidate_sector_only = __shfl_sync(warp_mask, int(sector_only), source);
                    const int candidate_bank = __shfl_sync(warp_mask, bank, source);
                    bool take = !valid;
                    if (valid) {
                        if (candidate_sector_only != selected_sector_only)
                            take = !candidate_sector_only;
                        else if (candidate_cost != selected_cost)
                            take = candidate_cost < selected_cost;
                        else if (priced)  // an equal price keeps the earlier offer: terminal repairs, then checkpoint 0
                            take = candidate_bank < selected_bank;
                        else
                            ties = true;
                    }
                    if (take) {
                        selected = path;
                        selected_bank = candidate_bank;
                        selected_cost = candidate_cost;
                        selected_sector_only = candidate_sector_only;
                        ties = false;
                    }
                    valid = true;
                    if (p.first_path)
                        break;
                }
            }
            if (lane == 0) {
                chosen = selected;
                chosen_valid = valid;
                better = INT_MAX;
                tied = ties;
                tied_cost = selected_cost;
                tied_sector_only = selected_sector_only;
                tied_cutoff = cutoff;
            }
        }
        // The fixed map holds every deterministic column's bit and zero for the others; the parent scatter then writes the
        // set parents alone. A one-warp CTA writes the map after the selection, the other warps of a wider one during it.
        const int filler = width == 32 ? thread : thread - 32, fillers = width == 32 ? 32 : width - 32;
        if (!logical && filler >= 0 && part == p.paths) copy_bytes(output + shot * p.inputs, p.fixed, p.inputs, filler, fillers);
        __syncthreads();
        // The content order among the paths tied with the lowest. A round compares every tied path above `chosen` with
        // it, a warp a path in ascending order until one precedes it; the lowest that does takes its place and only
        // later paths can still beat it. A one-warp CTA is the plain ascending walk.
        for (bool walking = tied; walking;) {
            const auto *best = storage.best + (shot * p.paths + chosen) * words;
            for (int path = chosen + 1 + thread / 32; path < part; path += width / 32) {
                const auto &record = records[path];
                if (record.valid && record.sector_only == tied_sector_only && record.cost == tied_cost &&
                    (p.arrival ? lower_converged(p, storage.path_conv, shot, path) < p.correction_limit
                                       : !(p.correction_limit && storage.path_conv[shot * p.paths + path] > tied_cutoff)) &&
                    content_before<kFinaliseWords>(storage.best + (shot * p.paths + path) * words, best, int(words), lane)) {
                    if (lane == 0) atomicMin(&better, path);
                    break;
                }
            }
            __syncthreads();
            walking = better != INT_MAX;
            __syncthreads();
            if (walking && thread == 0) {
                chosen = better;
                better = INT_MAX;
            }
            __syncthreads();
        }
        if constexpr (Votes)
            if (part == p.paths && (chosen >= 32 || __popc(proofs & ((1U << chosen) - 1U)) >= abs(p.votes))) {
                const int settled = voted_paths(p, storage, shot, p.votes, p.paths);
                again = settled && settled <= chosen;
                if (again) part = settled;
                __syncthreads();
            }
    }
    const auto *row = storage.best + (shot * p.paths + chosen) * words;
    // A priced shot publishes its winner's configuration cost, sum_j lambda_j row_j in ascending order.
    double priced_cost = 0;
    if (thread < 32 && shot_priced && chosen_valid) priced_cost = row_cost(p, row, lane);
    if (thread < 32) {
        // Lanes sum the entered paths; integer sums do not depend on their order.
        unsigned started = 0;
        for (int path = lane; path < p.paths; path += 32)
            started += records[path].paths_started;
        started = __reduce_add_sync(warp_mask, started);
        if (lane == 0) {
            // Trajectories and repairs have joined at kernel boundaries. The host
            // route publishes its error beside the results without another copy.
            if (!shot && packed_error)
                *packed_error = *error;
            results[shot] = records[chosen];
            if (shot_priced && chosen_valid) results[shot].cost = priced_cost;
            results[shot].paths_started = std::uint16_t(started);
            if constexpr (CaptureWork) {
                std::uint64_t tiles = 0, rows = 0;
                SectorVerticalWork vertical;
                for (int path = 0; path < p.paths; ++path) {
                    vertical.add(records[path].vertical);
                    tiles += records[path].node_wave_tiles;
                    rows += records[path].node_wave_rows;
                }
                results[shot].vertical = vertical;
                results[shot].node_wave_tiles = tiles;
                results[shot].node_wave_rows = rows;
            }
            results[shot].repairs = storage.repair_count[shot];
        }
    }
    if (logical) {
        project_hard_logicals(BitRow{row}, p.observables ? output + shot * p.observables : output,
                              p.obs_ptr, p.obs_ind, p.observables, p.logical_shift);
    } else {
        for (std::size_t word = thread; word < words; word += width)
            for (unsigned set = row[word]; set; set &= set - 1)
                output[shot * p.inputs + p.original[32 * word + __ffs(set) - 1]] = 1;
    }
    if constexpr (Reset) {
        if (thread == 0) {
            if (!shot) *error = 0;
            if (p.first_path && !p.prefix) storage.lowest_valid[shot] = 0x7f7f7f7f;
        }
        for (int path = thread; segment_flags && path < p.paths; path += width)
            segment_flags[shot * p.paths + path] = 0;
    }
}
#endif // LDPC_SECTOR_THREADS
