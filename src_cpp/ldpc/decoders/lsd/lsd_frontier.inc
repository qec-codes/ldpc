// lsd_frontier.inc
//
// LsdDecoder<T>'s per-shot bookkeeping (epoch-stamped check ownership, cluster
// membership) and its candidate frontier: the boundary rescan and the lazy
// per-cluster heap with its shards, the low-key marks of a shot, and the two
// selectors that must return the same (key, rank, bit) minimum.
//
// Included once inside namespace ldpc by lsd_decoder.tpp; not a
// self-contained header.

// ---------------------------------------------------------------------------
// Per-shot bookkeeping. check_owner_/check_stamp_ and queued_ are
// epoch-stamped: an entry is live iff its stamp equals epoch_, so resetting
// between shots costs O(defects). growth_keys_ is written in full: the growth
// loop reads it once per edge, so the conversion of a key is paid once here.
// ---------------------------------------------------------------------------

template <typename T>
void LsdDecoder<T>::begin_shot(std::span<const T> llrs) {
    const T* const llr = llrs.data();
    lsd_detail::KeyBits<T>* const keys = growth_keys_.data();
    const size_t bits = growth_keys_.size();
    for (size_t bit = 0; bit < bits; ++bit) keys[bit] = lsd_detail::growth_key(llr[bit]);
    basis_pool_.used = 0;
    ++epoch_;
    if (epoch_ == 0) {
        // Unreachable in practice (2^32 shots on one decoder object), but a
        // wrap must not let a stale stamp alias the live epoch.
        std::fill(check_stamp_.begin(), check_stamp_.end(), 0U);
        std::fill(row_best_.begin(), row_best_.end(), lsd_detail::RowBest<T>{});
        if (refine_) std::fill(refine_->row_next.begin(), refine_->row_next.end(), lsd_detail::RowNext{});
        std::fill(queued_.begin(), queued_.end(), lsd_detail::QueuedSlot{0U, -1});
        epoch_ = 1;
    }
}

template <typename T>
int LsdDecoder<T>::check_owner(int check) const noexcept {
    return check_stamp_[static_cast<size_t>(check)] == epoch_
        ? check_owner_[static_cast<size_t>(check)]
        : -1;
}

template <typename T>
void LsdDecoder<T>::adopt_check(int check, int id) noexcept {
    check_stamp_[static_cast<size_t>(check)] = epoch_;
    check_owner_[static_cast<size_t>(check)] = id;
    in_boundary_[static_cast<size_t>(check)] = 0U;
}

template <typename T>
void LsdDecoder<T>::set_check_owner(int check, int id) noexcept {
    check_owner_[static_cast<size_t>(check)] = id;
}

template <typename T>
void LsdDecoder<T>::reserve_cluster(lsd_detail::Cluster& cluster) {
    grow_from_spares(cluster.bits, kListKeep, bits_spares_);
    grow_from_spares(cluster.checks, kListKeep, checks_spares_);
    grow_from_spares(cluster.boundary_checks, kListKeep, boundary_spares_);
}

template <typename T>
void LsdDecoder<T>::add_check_to_cluster(lsd_detail::Cluster& cluster,
                                         int check,
                                         bool boundary,
                                         const detail::SyndromeView* syndrome) {
    if (cluster.checks.size() == cluster.checks.capacity()) {
        grow_from_spares(cluster.checks, cluster.checks.size() + 1U, checks_spares_);
    }
    cluster.checks.push_back(check);
    if (boundary) {
        if (cluster.boundary_checks.size() == cluster.boundary_checks.capacity()) {
            grow_from_spares(cluster.boundary_checks, cluster.boundary_checks.size() + 1U,
                             boundary_spares_);
        }
        cluster.boundary_checks.push_back(check);
        in_boundary_[static_cast<size_t>(check)] = 1U;
    }
    // The elimination residual accumulates defects as their checks join, so it
    // is the cluster-restricted syndrome of cluster.checks without a rebuild
    // before each solve.
    if (syndrome != nullptr &&
        ((*syndrome)[static_cast<size_t>(check)] & 1U) != 0U) {
        cluster.solver.add_defect(check);
        if (enum_x_ > 0) {
            // The enumeration reads the cluster's defects directly; the solver
            // keeps accumulating them anyway so a cluster that outgrows the
            // window needs no replay of its syndrome, only of its columns.
            cluster.defects.push_back(check);
        }
    }
    // Heap growth: once a cluster is heap-active, a check contributes its
    // candidates exactly once, when it joins; entries are invalidated lazily
    // at pop. Scan-mode clusters queue nothing: their selection rescans.
    if (cluster.heap_active) {
        push_row_candidates(cluster, check);
    }
}

// Queue every candidate `check`'s row can reach.
template <typename T>
void LsdDecoder<T>::push_row_candidates(lsd_detail::Cluster& cluster, int check) {
    const int bit_count = data_->bit_count;
    const int shift = tie_shift_;
    const int* const row_ind = data_->row_ind.data();
    const int begin = data_->row_ptr[static_cast<size_t>(check)];
    const int end = data_->row_ptr[static_cast<size_t>(check) + 1U];
    const lsd_detail::KeyBits<T>* const keys = growth_keys_.data();
    const int* const col_ptr = data_->col_ptr.data();
    const int cluster_id = cluster.id;
    lsd_detail::QueuedSlot* queued = queued_.data();
    const uint32_t epoch = epoch_;
    // Which structure this cluster is queueing into is a property of
    // the cluster: one heap everywhere, except the dominant
    // cluster of an admitted cluster-parallel solve, whose heap is
    // temporarily partitioned into exact shards.
    std::vector<lsd_detail::CandidateEntry>* const single =
        cluster.sharded() ? nullptr : &cluster.candidates;
    std::vector<lsd_detail::CandidateEntry>* const shard_base =
        cluster.sharded() ? cluster.shards.data() : nullptr;
    const size_t shard_width = cluster.shards.size();
    if (single != nullptr) {
        // One capacity check a row: a row queues at most its
        // degree, and a heap that outgrows its buffer takes a candidate spare.
        grow_from_spares(*single, single->size() + static_cast<size_t>(end - begin), candidate_spares_);
    }
    // A cluster on the low-key queue queues a row's marked candidates only;
    // the rest of the row waits, listed in boundary_checks, for
    // queue_deferred_rows.
    const lsd_detail::KeyBits<T> past = low_queue_ && !cluster.spilled ? lsd_detail::key_bits(low_queue_tau_)
                                                                       : lsd_detail::kOwnedKey<T>;
    // A few columns of a row are queued: they are gathered first, without a
    // branch on each key.
    constexpr int kGathered = 64;
    int gathered[kGathered];
    for (int edge = begin; edge < end;) {
        int count = 0;
        for (const int stop = std::min(end, edge + kGathered); edge < stop; ++edge) {
            const int bit = row_ind[edge];
            gathered[count] = bit;
            count += keys[bit] < past ? 1 : 0;
        }
        for (int at = 0; at < count; ++at) {
            const int bit = gathered[at];
            lsd_detail::QueuedSlot& slot = queued[static_cast<size_t>(bit)];
            if (slot.stamp == epoch && slot.owner == cluster_id) {
                continue;  // the identical (key, rank, bit) tuple is already here
            }
            slot.stamp = epoch;
            slot.owner = cluster_id;
            const int rank = lsd_detail::cyclic_rank(bit, bit_count, shift);
            // Append only, no per-entry sift. The tail past heap_clean is
            // repaired in one batch at the next selection,
            // which costs min(k log4 n, n).
            const lsd_detail::CandidateEntry entry{lsd_detail::entry_key(keys[bit], rank), rank, bit};
            LDPC_PREFETCH(col_ptr + bit);
            if (single != nullptr) {
                single->push_back(entry);
            } else {
                shard_base[static_cast<size_t>(bit) % shard_width].push_back(entry);
            }
        }
    }
}

// Restore the heap property after append-only pushes. The first heap_clean
// entries already form a heap (appends never disturb a prefix, and any prefix
// of a 4-ary heap is itself a 4-ary heap: dropping a suffix drops
// parent/child pairs and never breaks one, so a stale-high heap_clean
// clamped to size() stays correct after pops). Repair choice: sift each
// appended entry up (k sift-ups, what an eager push would have paid) when the
// tail is small, or one Floyd build (O(n)) when the tail dominates, as it
// does after a promotion, a merge splice, or a burst of row adoptions. Either
// repair yields a heap over the same entry multiset, and pops take successive
// (key, rank, bit)-minima of that multiset, so selection is unchanged.
template <typename T>
void LsdDecoder<T>::heapify_range(std::vector<lsd_detail::CandidateEntry>& heap,
                                  size_t& clean_slot) {
    const size_t size = heap.size();
    const size_t clean = std::min(clean_slot, size);
    const size_t appended = size - clean;
    if (appended == 0) {
        clean_slot = size;
        return;
    }
    lsd_detail::CandidateEntry* const entries = heap.data();
    if (appended < clean) {
        for (size_t index = clean; index < size; ++index) {
            lsd_detail::candidate_sift_up(entries, index);
        }
    } else {
        lsd_detail::candidate_heap_make(entries, size);
    }
    clean_slot = size;
}

// A cluster's single heap is one such range. A shard is another; the repair
// rule is the same for both, which is why it is written once.
template <typename T>
void LsdDecoder<T>::heapify_candidates(lsd_detail::Cluster& cluster) {
    heapify_range(cluster.candidates, cluster.heap_clean);
}

// Clean one shard's stale top and peek it, exactly what heap_best_candidate
// does to the single heap, on a range one worker owns outright.
template <typename T>
int LsdDecoder<T>::peek_shard(lsd_detail::Cluster& cluster, size_t shard,
                              lsd_detail::CandidateEntry& out) {
    std::vector<lsd_detail::CandidateEntry>& heap = cluster.shards[shard];
    heapify_range(heap, cluster.shard_clean[shard]);
    while (!heap.empty() && owned(heap.front().bit)) {
        lsd_detail::candidate_heap_pop(heap.data(), heap.size());
        heap.pop_back();
    }
    cluster.shard_clean[shard] = heap.size();
    if (heap.empty()) {
        return 0;
    }
    out = heap.front();
    return 1;
}

// Split one cluster's heap into `shards` sub-heaps, by bit, so that a bit
// always lands in the same shard however often it is queued and whichever
// cluster's heap it arrives in through a merge. The split is a partition of
// the multiset (nothing is dropped, nothing is duplicated, and no key is
// approximated), so the union still holds exactly what the single heap held.
// The clean prefixes start at zero and each shard's first selection repairs
// itself in one Floyd build, which is the same repair a promotion pays.
template <typename T>
void LsdDecoder<T>::split_cluster_into_shards(lsd_detail::Cluster& cluster,
                                              int shards) {
    const size_t width = static_cast<size_t>(shards);
    cluster.shards.assign(width, std::vector<lsd_detail::CandidateEntry>{});
    cluster.shard_clean.assign(width, 0);
    for (const lsd_detail::CandidateEntry& entry : cluster.candidates) {
        cluster.shards[static_cast<size_t>(entry.bit) % width].push_back(entry);
    }
    cluster.candidates.clear();
    cluster.heap_clean = 0;
}

// One worker's share of the sharded cluster's selection.
template <typename T>
void LsdDecoder<T>::select_heap_shard(int cluster_id, int shard) {
    lsd_detail::Cluster& cluster = clusters_[static_cast<size_t>(cluster_id)];
    lsd_detail::ShardResult& out = shard_results_[static_cast<size_t>(shard)];
    out.have = peek_shard(cluster, static_cast<size_t>(shard), out.entry) != 0;
}

// The minimum of the shards' tops, under the same order the shards are built
// on, written into the selection slot the apply phase reads. This is the whole
// of what the round's serial step has to do for a
// sharded cluster, and it is O(shards).
template <typename T>
void LsdDecoder<T>::reduce_shard_selection() {
    if (shard_target_ < 0) {
        return;
    }
#ifdef LDPC_LSD_TRACE
    lsd_detail::trace_bump(lsd_detail::trace_heap_selections());
#endif
    ++parallel_stats_.sharded_rounds;
    bool have = false;
    lsd_detail::CandidateEntry best{};
    for (int shard = 0; shard < shard_width_; ++shard) {
        const lsd_detail::ShardResult& result =
            shard_results_[static_cast<size_t>(shard)];
        if (!result.have) {
            continue;
        }
        if (!have || lsd_detail::candidate_cheaper(result.entry, best)) {
            best = result.entry;
            have = true;
        }
    }
    selected_bits_[static_cast<size_t>(shard_target_)] = have ? best.bit : -1;
    shard_target_ = -1;
}

// The population proxy carried into the round summary: real estimated visits
// for a scan, retained occupancy for a lazy heap. The admission predicate
// distinguishes the two before deciding whether that occupancy can be split.
template <typename T>
double LsdDecoder<T>::cluster_work(const lsd_detail::Cluster& cluster) const noexcept {
    return cluster.heap_active
               ? static_cast<double>(cluster.candidate_count())
               : static_cast<double>(cluster.boundary_checks.size()) *
                     mean_row_degree_;
}

// This round's dominant cluster: the heap-mode frozen cluster with the most
// candidates, if that is worth splitting for. Sharding is confined to the
// single-candidate heap path on purpose: the bucket paths pop K distinct
// candidates and restore them, which is a different contract from a peek, and
// the scan path has no heap to split.
template <typename T>
void LsdDecoder<T>::choose_shard_target() {
    shard_target_ = -1;
    if (shard_width_ <= 1 || bucket_mode_) {
        return;
    }
    double best_work = shard_gate_;
    for (int id : frozen_ids_) {
        const lsd_detail::Cluster& cluster = clusters_[static_cast<size_t>(id)];
        if (!cluster.heap_active) {
            continue;
        }
        const double work = cluster_work(cluster);
        if (work >= best_work) {
            best_work = work;
            shard_target_ = id;
        }
    }
    if (shard_target_ < 0) {
        return;
    }
    lsd_detail::Cluster& cluster = clusters_[static_cast<size_t>(shard_target_)];
    // Split once, at this solve's team width. The width cannot change under a
    // solve (the team is opened once and held), but a cluster carrying a
    // split from a narrower team would index past its
    // own shards, so the width is checked.
    if (!cluster.sharded() ||
        cluster.shards.size() != static_cast<size_t>(shard_width_)) {
        split_cluster_into_shards(cluster, shard_width_);
    }
}

// The one-time scan-to-heap promotion: identical pruning side effects to a
// scan selection (so the boundary list stays the list a scan would have left),
// plus a push of every surviving candidate.
template <typename T>
void LsdDecoder<T>::promote_cluster_to_heap(lsd_detail::Cluster& cluster,
                                            std::span<const T> llrs) {
#ifdef LDPC_LSD_TRACE
    lsd_detail::trace_bump(lsd_detail::trace_promotions());
#endif
    cluster.heap_active = true;
    // The low-key queue serves the single-bit peek of the serial order-0
    // growth; every other heap queues whole rows from the start. The first
    // such promotion of a shot samples the queue threshold.
    const bool growing = refine_ && refine_->growing;
    if (low_queue_allowed_ && !bucket_mode_ && !growing && !low_queue_tried_) {
        low_queue_tried_ = true;
        low_queue_ = sample_low_key(llrs, kLowQueueKeysPerDefect, low_queue_tau_);
    }
    cluster.spilled = !low_queue_ || growing;
    cluster.candidates.clear();
    cluster.heap_clean = 0;
    cluster.shards.clear();
    cluster.shard_clean.clear();
    size_t retained = 0;
    const size_t boundary_count = cluster.boundary_checks.size();
    for (size_t boundary_index = 0; boundary_index < boundary_count; ++boundary_index) {
        const int check = cluster.boundary_checks[boundary_index];
        bool still_boundary = false;
        for (int edge = data_->row_ptr[static_cast<size_t>(check)];
             edge < data_->row_ptr[static_cast<size_t>(check + 1)];
             ++edge) {
            const int bit = data_->row_ind[static_cast<size_t>(edge)];
            if (!owned(bit)) {
                still_boundary = true;
                break;
            }
        }
        if (still_boundary) {
            push_row_candidates(cluster, check);
            cluster.boundary_checks[retained++] = check;
        } else {
            in_boundary_[static_cast<size_t>(check)] = 0U;
        }
    }
    cluster.boundary_checks.resize(retained);
}

// The low-key index. A shot takes up to two thresholds, each an order statistic
// of an evenly spaced sample of its row aimed at a number of bits a defect: the
// scan threshold low_tau_ (kLowKeysPerDefect, at seeding) and the queue
// threshold low_queue_tau_ (kLowQueueKeysPerDefect, at the first heap
// promotion). A bit whose key comes before a threshold is marked for it.
//
// A threshold is an ordered key, so lsd_detail::key_cheaper(key, tau) is
// `key < tau`: a NaN key and a key equal to tau (either zero for a zero tau)
// stay unmarked, and key_bits(marked) < key_bits(tau) <= key_bits(unmarked).
// Every marked candidate therefore precedes every unmarked one in the
// (key, rank, bit) order whatever their ranks. That is all the two selection
// forms use: a boundary row's minimum is its cheapest unowned marked bit while
// it has one (mark_low_rows, find_best_candidate), and a heap holding every
// marked candidate of its rows has the cluster's minimum on top while that top
// is marked (heap_best_candidate). The gate, the sample and the targets decide
// what a selection costs and never which bit it returns.
//
// sample_low_key sets one threshold and returns whether it is usable: ordered,
// with something sampled before it (a row with too few distinct low keys keeps
// the plain selection).
template <typename T>
bool LsdDecoder<T>::sample_low_key(std::span<const T> llrs, size_t per_defect, T& tau) const {
    const size_t bits = static_cast<size_t>(data_->bit_count);
    if (bits == 0U) {
        return false;
    }
    const T* const keys = llrs.data();
    const size_t samples = std::min(bits, kLowIndexSamples);
    const size_t stride = bits / samples;
    // The target's share of the sample: at least one, at most kLowIndexMaxRank
    // (the kept keys below are sorted by insertion) and a quarter of it.
    const size_t wanted = static_cast<size_t>(live_clusters_) * per_defect;
    const size_t rank = std::min(
        samples - 1U,
        std::clamp<size_t>(wanted * samples / bits, 1U,
                           std::max<size_t>(1U, std::min(samples / 4U, kLowIndexMaxRank))));
    // The rank + 1 cheapest sampled keys, kept sorted by insertion; a key that
    // does not beat the last kept one is rejected in one comparison. Once that
    // last kept key is ordered (`settled`), "does not beat it" is `!(key <
    // last)`: key_cheaper against an ordered key is `<`.
    T kept[kLowIndexMaxRank + 1U];
    size_t count = 0;
    bool settled = false;
    T last = T(0);
    for (size_t index = 0; index < samples; ++index) {
        const T key = keys[index * stride];
        if (settled && !(key < last)) {
            continue;
        }
        if (count == rank + 1U && !lsd_detail::key_cheaper(key, kept[rank])) {
            continue;
        }
        size_t pos = count == rank + 1U ? rank : count;
        while (pos > 0U && lsd_detail::key_cheaper(key, kept[pos - 1U])) {
            kept[pos] = kept[pos - 1U];
            --pos;
        }
        kept[pos] = key;
        count += count == rank + 1U ? 0U : 1U;
        if (count == rank + 1U) {
            last = kept[rank];
            settled = !std::isnan(last);
        }
    }
    tau = kept[rank];
#ifdef LDPC_LSD_TRACE
    lsd_detail::trace_bump(lsd_detail::trace_low_marks());
#endif
    return !std::isnan(tau) && kept[0] < tau;
}

// The scan half of the index: every row's kLowRowKept cheapest bits with a key
// before low_tau_, whoever owns them (low_rows_), by one read of every key.
template <typename T>
void LsdDecoder<T>::mark_low_rows(std::span<const T> llrs) {
    const size_t bits = static_cast<size_t>(data_->bit_count);
    const T* const keys = llrs.data();
    const T tau = low_tau_;
    std::fill(low_rows_.begin(), low_rows_.end(), lsd_detail::RowLow<T>{});
    lsd_detail::RowLow<T>* const rows = low_rows_.data();
    const int* const col_ptr = data_->col_ptr.data();
    const int* const col_ind = data_->col_ind.data();
    const int bit_count = data_->bit_count;
    const int tie_shift = tie_shift_;
    // A marked bit enters the kept bits of every row that holds it.
    const auto mark = [&](size_t at) {
        const int tie = lsd_detail::cyclic_rank(static_cast<int>(at), bit_count, tie_shift);
        const lsd_detail::CandidateImage<T> image{lsd_detail::key_bits(keys[at]), tie};
        for (int entry = col_ptr[at]; entry < col_ptr[at + 1U]; ++entry) {
            lsd_detail::RowLow<T>& low = rows[col_ind[entry]];
            int slot = lsd_detail::kLowRowKept - 1;
            if (!lsd_detail::image_cheaper(image, low.image[slot])) {
                continue;
            }
            for (; slot > 0 && lsd_detail::image_cheaper(image, low.image[slot - 1]); --slot) {
                low.image[slot] = low.image[slot - 1];
                low.bit[slot] = low.bit[slot - 1];
            }
            low.image[slot] = image;
            low.bit[slot] = static_cast<int>(at);
        }
    };
    // The marked bits are few, so a block is first asked whether it holds any
    // and walked only then. The question is a reduction of all-ones masks,
    // which compiles to one compare and one OR a vector of keys.
    size_t bit = 0;
    for (; bit + kLowIndexBlock <= bits; bit += kLowIndexBlock) {
        unsigned any = 0U;
        for (size_t at = 0; at < kLowIndexBlock; ++at) {
            any |= keys[bit + at] < tau ? ~0U : 0U;
        }
        if (any == 0U) {
            continue;
        }
        for (size_t at = bit; at < bit + kLowIndexBlock; ++at) {
            if (keys[at] < tau) {
                mark(at);
            }
        }
    }
    for (; bit < bits; ++bit) {
        if (keys[bit] < tau) {
            mark(bit);
        }
    }
}

// A boundary row's minimum among its marked candidates, into `row`: the first
// of the row's kept marked bits that the cluster does not own. They are the
// row's cheapest marked bits in order, and every marked candidate precedes
// every unmarked one, so that bit is the row's minimum. With every kept bit
// owned the row may still hold a marked candidate the index did not keep, and
// the caller walks the row. Returns whether a kept bit answered.
template <typename T>
bool LsdDecoder<T>::marked_minimum(int check, lsd_detail::RowBest<T>& row) const noexcept {
    const lsd_detail::RowLow<T>& low = low_rows_[static_cast<size_t>(check)];
    for (int slot = 0; slot < lsd_detail::kLowRowKept; ++slot) {
        const int bit = low.bit[slot];
        if (bit < 0) {
            break;
        }
        if (!owned(bit)) {
            row.image = low.image[slot];
            row.bit = bit;
#ifdef LDPC_LSD_TRACE
            lsd_detail::trace_bump(lsd_detail::trace_low_row_hits());
#endif
            return true;
        }
    }
    return false;
}

// The same for the refinement's two-best rescan. The first two unowned kept
// bits are the row's two cheapest candidates. With one left, the runner-up is
// a bit the index did not keep; it stays "none", which the promotion in
// find_best_candidate answers by a rescan.
template <typename T>
bool LsdDecoder<T>::marked_pair(int check, lsd_detail::RowBest<T>& row, int& next_bit) const noexcept {
    if (!marked_minimum(check, row)) {
        return false;
    }
    const lsd_detail::RowLow<T>& low = low_rows_[static_cast<size_t>(check)];
    bool past_minimum = false;
    for (int slot = 0; slot < lsd_detail::kLowRowKept && low.bit[slot] >= 0; ++slot) {
        if (low.bit[slot] == row.bit) {
            past_minimum = true;
        } else if (past_minimum && !owned(low.bit[slot])) {
            next_bit = low.bit[slot];
            break;
        }
    }
    return true;
}

// The scan gate. Trying a row's kept marked bits before walking it pays on
// wide rows only, and marking the rows (one read of every key, after a sample
// whose keys cost kLowIndexSampleCost read keys each) must cost less than the
// scans it shortens: defects x mean row weight against that many keys.
// A negative gate (the parity suites') marks every shot.
template <typename T>
bool LsdDecoder<T>::low_scan_pays() const noexcept {
    if (low_index_gate_ < 0.0) {
        return true;
    }
    if (mean_row_degree_ < kLowIndexRowWeight) {
        return false;
    }
    const double bits = static_cast<double>(data_->bit_count);
    const double samples = std::min(bits, static_cast<double>(kLowIndexSamples));
    return static_cast<double>(live_clusters_) * mean_row_degree_ >=
           low_index_gate_ * (bits + kLowIndexSampleCost * samples);
}

// Queue what the low-key queue left out: every boundary row in full. A
// heap-mode cluster's boundary list holds every row it has queued from, and
// the push skips a bit this cluster has already queued, so afterwards the heap
// holds the cluster's complete candidate multiset and the cluster queues whole
// rows from then on.
template <typename T>
void LsdDecoder<T>::queue_deferred_rows(lsd_detail::Cluster& cluster) {
#ifdef LDPC_LSD_TRACE
    lsd_detail::trace_bump(lsd_detail::trace_low_spills());
#endif
    cluster.spilled = true;
    for (const int check : cluster.boundary_checks) {
        push_row_candidates(cluster, check);
    }
}

template <typename T>
int LsdDecoder<T>::tie_rank(int bit) const noexcept {
    return bit < 0 ? bit : lsd_detail::cyclic_rank(bit, data_->bit_count, tie_shift_);
}

template <typename T>
template <bool kRunnerUp>
int LsdDecoder<T>::find_best_candidate(lsd_detail::Cluster& cluster) {
    // Growth and merges only remove candidates. A row minimum, or the
    // runner-up when its minimum leaves, stays exact until it too is owned.
    using Minima = lsd_detail::RowMinima<T>;
    using Key = lsd_detail::KeyBits<T>;
    constexpr Key kOwned = lsd_detail::kOwnedKey<T>;
    const int bit_count = data_->bit_count;
    const int* const row_ptr = data_->row_ptr.data();
    const int* const row_ind = data_->row_ind.data();
    const Key* const keys = growth_keys_.data();
    lsd_detail::RowBest<T>* const kept = row_best_.data();
    const std::uint32_t epoch = epoch_;
    const int tie_shift = tie_shift_;
    const auto image_of = [&](int bit, Key key) {
        return lsd_detail::CandidateImage<T>{key, lsd_detail::cyclic_rank(bit, bit_count, tie_shift)};
    };
    // The bit a least image stands for, -1 for none().
    const auto bit_of = [&](const typename Minima::Image& image) {
        if (!Minima::before(image, Minima::none())) return -1;
        const int bit = Minima::rank(image) - tie_shift;
        return bit < 0 ? bit + bit_count : bit;
    };
    // The cheapest free column of a part of a row, and the next one for the
    // runner-up. The first of equal keys stands, which has the lower rank.
    struct Cheapest {
        Key key = kOwned, next_key = kOwned;
        int bit = -1, next = -1;
    };
    const auto look = [&](Cheapest& part, int bit) {
        const Key key = keys[bit];
        const bool first = key < part.key;
        if constexpr (kRunnerUp) {
            const bool second = key < part.next_key;
            part.next = first ? part.bit : second ? bit : part.next;
            part.next_key = first ? part.key : second ? key : part.next_key;
        }
        part.bit = first ? bit : part.bit;
        part.key = first ? key : part.key;
    };
    const auto scan = [&](int check, lsd_detail::RowBest<T>& row, int& second) {
        row = {{}, -1, epoch};
        if (low_scan_) {
            if constexpr (kRunnerUp) {
                if (marked_pair(check, row, second)) return;
            } else if (marked_minimum(check, row)) return;
        }
        // Two halves of the row that do not wait for each other.
        const int* const bits = row_ind + row_ptr[check];
        const int weight = row_ptr[check + 1] - row_ptr[check], half = weight / 2;
        Cheapest low, high;
        for (int at = 0; at < half; ++at) {
            look(low, bits[at]);
            look(high, bits[half + at]);
        }
        if (weight % 2 != 0) look(high, bits[weight - 1]);
        const bool upper = high.key < low.key;
        const Cheapest& best = upper ? high : low;
        if constexpr (kRunnerUp) {
            if (upper) second = high.next_key < low.key ? high.next : low.bit;
            else second = high.key < low.next_key ? high.bit : low.next;
        }
        if (best.bit < 0) return;
        row.bit = best.bit;
        row.image = image_of(best.bit, best.key);
        LDPC_PREFETCH(data_->col_ptr.data() + best.bit);
    };
    const auto stale = [&](const lsd_detail::RowBest<T>& row) {
        return row.stamp != epoch || (row.bit >= 0 && keys[row.bit] == kOwned);
    };

    if constexpr (kRunnerUp) {
        // The refinement's pick reads the images of the cluster's RowMinima.
        // Candidates only ever leave, so a kept image is never later than its
        // row's minimum: the least of all is the cluster's best candidate
        // while its bit is free, and a bit that has joined the cluster is
        // renewed in its own rows alone.
        Minima& minima = row_minima_[static_cast<size_t>(cluster.id)];
        lsd_detail::RowNext* const nexts = refine_->row_next.data();
        const std::vector<int>& rows = cluster.boundary_checks;
        const auto present = [&](int check) {
            auto& row = kept[check];
            if (stale(row)) {
                int second = -1;
                auto& next = nexts[check];
                if (row.stamp == epoch && next.stamp == epoch && next.bit >= 0 && !owned(next.bit)) {
                    row.bit = next.bit;
                    row.image = image_of(row.bit, keys[row.bit]);
                } else {
                    scan(check, row, second);
                }
                next.bit = second;
                next.stamp = epoch;
            }
            return Minima::image(row.image);
        };
        for (size_t at = minima.images.size(); at < rows.size(); ++at) {
            nexts[rows[at]].at = static_cast<int>(at);
            minima.push(present(rows[at]));
        }
        for (;;) {
            const auto least = minima.least();
            const int bit = bit_of(least);
            if (bit < 0 || !owned(bit)) return bit;
            for (int entry = data_->col_ptr[static_cast<size_t>(bit)]; entry < data_->col_ptr[static_cast<size_t>(bit) + 1U]; ++entry) {
                const int check = data_->col_ind[static_cast<size_t>(entry)];
                const size_t at = static_cast<size_t>(nexts[check].at);
                if (at < rows.size() && rows[at] == check && !Minima::before(least, minima.images[at]))
                    minima.set(at, present(check));
            }
        }
    } else {
        // The image is key_cheaper's order as integers, which is what makes this
        // scan's winner independent of the order the boundary is walked in, and
        // the same winner the candidate heap pops.
        auto least = Minima::none();
        std::vector<int>& rows = cluster.boundary_checks;
        size_t retained = 0;
        for (const int check : rows) {
            auto& row = kept[check];
            if (stale(row)) {
                int second = -1;
                scan(check, row, second);
            }
            if (row.bit < 0) {
                in_boundary_[static_cast<size_t>(check)] = 0U;
                continue;
            }
            rows[retained++] = check;
            const auto image = Minima::image(row.image);
            least = Minima::before(image, least) ? image : least;
        }
        rows.resize(retained);
        const int bit = bit_of(least);
        if (bit >= 0) expect_column(bit);
        return bit;
    }
}

// The scan-path bucket. It prunes the boundary list and clears in_boundary_
// exactly as find_best_candidate does, and emits the prefix of the
// (key, rank, bit)-sorted distinct candidates that the heap bucket pops, so
// the promotion point cannot change a decoding.
//
// The bits_per_step cheapest distinct candidates are kept by insertion
// into a sorted K-entry prefix of scratch.entries. A candidate that does not
// beat the current K-th entry is rejected in one comparison, which is the
// common case; a repeated bit carries the identical (key, rank) and is found
// among the kept entries. A NaN growth key comes after every ordered one, as
// everywhere else in this decoder.
template <typename T>
void LsdDecoder<T>::collect_candidate_bucket(lsd_detail::Cluster& cluster,
                                             std::vector<int>& selected_bits,
                                             lsd_detail::SelectionScratch& scratch) {
    using Entry = lsd_detail::CandidateEntry;
    selected_bits.clear();
    const size_t boundary_count = cluster.boundary_checks.size();
    if (boundary_count == 0) {
        return;
    }
    const int bit_count = data_->bit_count, tie_shift = tie_shift_;
    const lsd_detail::KeyBits<T>* const keys = growth_keys_.data();
    const int* const row_ptr = data_->row_ptr.data();
    const int* const row_ind = data_->row_ind.data();
    size_t retained = 0;

    const int limit = refine_ && refine_->bucket_limit > 0 ? refine_->bucket_limit : options_.bits_per_step;
    std::vector<Entry>& entries = scratch.entries;
    if (entries.size() < static_cast<size_t>(limit)) {
        entries.resize(static_cast<size_t>(limit));
    }
    Entry* const top = entries.data();
    int count = 0;
    for (size_t boundary_index = 0; boundary_index < boundary_count; ++boundary_index) {
        const int check = cluster.boundary_checks[boundary_index];
        bool still_boundary = false;
        for (int edge = row_ptr[check]; edge < row_ptr[check + 1]; ++edge) {
            const int bit = row_ind[edge];
            if (keys[bit] == lsd_detail::kOwnedKey<T>) {
                continue;
            }
            still_boundary = true;
            const int rank = lsd_detail::cyclic_rank(bit, bit_count, tie_shift);
            const Entry entry{lsd_detail::entry_key(keys[bit], rank), rank, bit};
            if (count == limit && !lsd_detail::candidate_cheaper(entry, top[limit - 1])) {
                continue;
            }
            // Walk down past every kept entry this one beats; a kept entry
            // with the same bit carries the same (key, rank), so the walk stops
            // at or above it and the scan below finds it.
            int pos = count;
            while (pos > 0 && lsd_detail::candidate_cheaper(entry, top[pos - 1])) {
                --pos;
            }
            bool duplicate = false;
            for (int j = 0; j < pos; ++j) {
                if (top[j].bit == bit) {
                    duplicate = true;
                    break;
                }
            }
            if (duplicate) {
                continue;
            }
            const int last = count < limit ? count : limit - 1;
            for (int j = last; j > pos; --j) {
                top[j] = top[j - 1];
            }
            top[pos] = entry;
            count += count < limit ? 1 : 0;
        }
        if (still_boundary) {
            cluster.boundary_checks[retained++] = check;
        } else {
            in_boundary_[static_cast<size_t>(check)] = 0U;
        }
    }
    cluster.boundary_checks.resize(retained);
    selected_bits.reserve(static_cast<size_t>(count));
    for (int index = 0; index < count; ++index) {
        selected_bits.push_back(top[index].bit);
    }
}

// Clean stale entries off the heap top, then peek: the minimum stays queued,
// so if this round's admission is frustrated (the cluster went valid or was
// absorbed before its turn), the candidate is simply still there next round.
// Stale means owned: a column joins with every check it holds, so an owned
// candidate is this cluster's own, and membership is permanent (merges splice
// the heap along), so dropping is final and safe.
//
// The low-key queue (sample_low_key). A cluster that has not spilled queued only
// the marked candidates of its rows, every one of them, so a marked cleaned top
// is the cluster's minimum. An unmarked or missing top means no marked
// candidate is left: the deferred rows queue once and the top of the complete
// heap is the minimum, as it is for a cluster that queued whole rows all along.
template <typename T>
int LsdDecoder<T>::heap_best_candidate(lsd_detail::Cluster& cluster) {
#ifdef LDPC_LSD_TRACE
    lsd_detail::trace_bump(lsd_detail::trace_heap_selections());
#endif
    // A cluster that was split in an earlier parallel round and is not this
    // round's dominant one still has its shards, and folds them here:
    // serially, on whichever thread got this cluster. Same tops, same order,
    // same bit.
    if (cluster.sharded()) {
        bool have = false;
        lsd_detail::CandidateEntry best{};
        for (size_t shard = 0; shard < cluster.shards.size(); ++shard) {
            lsd_detail::CandidateEntry top{};
            if (peek_shard(cluster, shard, top) == 0) {
                continue;
            }
            if (!have || lsd_detail::candidate_cheaper(top, best)) {
                best = top;
                have = true;
            }
        }
        return have ? best.bit : -1;
    }
    heapify_candidates(cluster);
    auto& heap = cluster.candidates;
    const auto drop_stale_top = [&]() {
        while (!heap.empty() && owned(heap.front().bit)) {
            lsd_detail::candidate_heap_pop(heap.data(), heap.size());
            heap.pop_back();
        }
        cluster.heap_clean = heap.size();
    };
    drop_stale_top();
    if (!cluster.spilled &&
        (heap.empty() || heap.front().key >= lsd_detail::entry_key(lsd_detail::key_bits(low_queue_tau_), 0))) {
        queue_deferred_rows(cluster);
        heapify_candidates(cluster);
        drop_stale_top();
    }
    // The top and its children are the likeliest columns of the next steps.
    for (size_t at = 0; at < std::min(heap.size(), lsd_detail::kCandidateHeapArity + 1U); ++at) expect_column(heap[at].bit);
    return heap.empty() ? -1 : heap.front().bit;
}

// Pop the bits_per_step cheapest distinct valid candidates, then push every
// popped live entry straight back. The pop sequence is (key, rank, bit)-sorted,
// which is exactly the order the scan path's insertion emits, and duplicate entries
// for a bit are identical tuples, so skipping them changes nothing. Restoring
// before the apply phase is what keeps the two paths interchangeable: the apply
// phase may consume none, some or all of a bucket, and a cluster's heap must
// never end a round missing a candidate the scan would still have offered.
template <typename T>
void LsdDecoder<T>::heap_collect_bucket(lsd_detail::Cluster& cluster,
                                        std::vector<int>& selected_bits,
                                        lsd_detail::SelectionScratch& scratch) {
#ifdef LDPC_LSD_TRACE
    lsd_detail::trace_bump(lsd_detail::trace_heap_buckets());
#endif
    // A bucket pops from the cluster's complete candidate multiset.
    if (!cluster.spilled) {
        queue_deferred_rows(cluster);
    }
    std::vector<lsd_detail::CandidateEntry>& popped = scratch.popped;
    selected_bits.clear();
    popped.clear();
    heapify_candidates(cluster);
    auto& heap = cluster.candidates;
    const int limit = refine_ && refine_->bucket_limit > 0 ? refine_->bucket_limit : options_.bits_per_step;
    while (static_cast<int>(selected_bits.size()) < limit && !heap.empty()) {
        const lsd_detail::CandidateEntry entry = heap.front();
        lsd_detail::candidate_heap_pop(heap.data(), heap.size());
        heap.pop_back();
        if (owned(entry.bit)) {
            continue;  // stale, and permanently so
        }
        popped.push_back(entry);
        bool duplicate = false;
        for (int chosen : selected_bits) {
            if (chosen == entry.bit) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) {
            continue;
        }
        selected_bits.push_back(entry.bit);
    }
    for (const lsd_detail::CandidateEntry& entry : popped) {
        heap.push_back(entry);
        lsd_detail::candidate_heap_push(heap.data(), heap.size());
    }
    cluster.heap_clean = heap.size();
}
