// gpu/kernels/ensemble_device.inc
//
// The kernels of the CUDA ensemble. A fragment of ensemble_decoder.cu, included
// inside its anonymous namespace after the helpers for member state,
// denominators, scores and publication.
//
// Each member is a serial BP decoder (the rounds of bp_device.cuh). The cutoff
// after complete rounds, the selection by prior NLL with ties to the lowest
// member, and the aggregate of a failed shot are the rules of
// SerialScheduleEnsemble<T> (serial_schedule_ensemble.tpp), and every route
// must publish its payload.
//
// Member state is stored by path, path = shot * M + member: one contiguous slot
// holds the posterior, the messages and the hard and sign bytes (member_state).
//
// The kernels:
//
// - member_loop_*: one block a path, up to 128 members. member_cluster_*: the
//   same body for one shot, with a cluster of blocks a member.
// - member_refill_*: the same body on blocks that claim one path after another.
// - member_slot_* and member_word_*: refill with several shots of one member in
//   a block, for integer vertical cohorts (slots) and horizontal ones (words).
// - *_all_*: no bound between members, for a RoundBoundary cohort with
//   correction_limit == member_count. Each member runs to its own first proof
//   or its budget.
// - *_code_*: the integer stores under round_minimum.
// - ensemble_kernel and ensemble_terminal_kernel: the join after the members,
//   which applies the cutoff, scores, picks the winner and builds the
//   aggregate; the second works on the rows that refill exports.
// - failure_denominators and spread_failure_aggregate: the aggregate as two
//   launches of its own, when a launch has at least two shots and fewer than
//   the device has multiprocessors.
// - initialize_member_bounds, publish_single_member, hand_over_history: the
//   reset for each shot, and the output of a single member.

// The caller supplies lanes [0, stride), and filters cancelled and late
// members, bounded integer posteriors and finite round-zero priors before it
// reads the payload. This check stays out of the unrolled score loop: that
// separates the register lifetimes of the two without changing the order of the
// additions.
template<class T, int Stride = 32>
__device__ __forceinline__ void validate_candidate_posterior(
    const T* posterior, int n, int lane, int* errors, int stride = Stride) {
  static_assert(Stride > 0);
  bool invalid = false;
  for (int bit = lane; bit < n; bit += stride)
    invalid |= !isfinite(posterior[bit]);
  if (invalid) atomicExch(errors, 1);
}
// llr_history = round_minimum at one member (decode_device's direct bypass): a
// failed shot's row becomes its owner's round-minimum plane, the row the CPU's
// one-member bypass hands over; a converged shot keeps its posterior.
template <class T>
__global__ void hand_over_history(T* rows, const T* history, const uint8_t* converged, int n) {
  const size_t shot = blockIdx.x;
  if (converged[shot]) return;
  for (int b = threadIdx.x; b < n; b += blockDim.x) rows[shot * size_t(n) + b] = history[shot * size_t(n) + b];
}
template<class T, bool CaptureWork>
__global__ void publish_single_member(const uint8_t *physical, uint8_t *output,
                                      const uint8_t *success, int *selected,
                                      int n, const int *logical_ptr,
                                      const int *logical_ind, int logical_count,
                                      const int* rounds, gpu::WorkCount* work,
                                      const T* posterior, int* errors, bool bounded) {
  const size_t shot = blockIdx.x;
  // Positive-round floating Direct BP can overflow on success or failure; a
  // bounded integer posterior is q * 2^-f, finite by construction. Its only
  // zero-round route publishes validated finite priors; no norm is needed.
  if (rounds[shot] != 0 && !bounded)
    validate_candidate_posterior<T, 128>(n ? posterior + shot * n : posterior,
                                       n, int(threadIdx.x), errors);
  if (threadIdx.x == 0)
    selected[shot] = success[shot] ? 0 : -1;
  if constexpr (CaptureWork) if (threadIdx.x == 0) {
    auto* row = work + shot * gpu::WorkFieldCount;
    row[gpu::ExecutedMemberRounds] = rounds[shot];
    row[gpu::PublishedMemberRounds] = rounds[shot];
    row[gpu::AdmittedCandidates] = success[shot];
    row[gpu::PublishedShotRounds] = rounds[shot];
  }
  if (logical_ptr)
    publish_hard(n ? physical + shot * n : physical,
                 logical_count ? output + shot * logical_count : output,
                 n, logical_ptr, logical_ind, logical_count);
}
// The candidate score is the CPU's prior_nll_sum: a sequential double
// accumulation in bit order whose last ulp decides an exact tie. Keep that add
// sequence and change only what the adds wait for. A gather by the hard byte
// stalls twice per eight bits: once on the member's hard byte, then again on
// the cost the byte selects, because the second address cannot be formed
// until the first arrives. Here a run of hard bytes is read ahead into
// registers, and both cost columns are read at a warp-uniform address that does
// not depend on them, so the whole run's loads are in flight at once and the
// byte only selects between two values already held.
__device__ __forceinline__ double ordered_score(const uint8_t *hard,
                                                const double *scores, int n) {
  constexpr int run = 32;
  double sum = 0;
  int b = 0;
  for (; b + run <= n; b += run) {
    uint8_t staged[run];
#pragma unroll
    for (int i = 0; i < run; ++i)
      staged[i] = hard[b + i];
#pragma unroll
    for (int i = 0; i < run; ++i) {
      const double zero_cost = scores[b + i];
      const double one_cost = scores[n + b + i];
      sum += staged[i] ? one_cost : zero_cost;
    }
  }
  for (; b < n; ++b)
    sum += scores[(hard[b] ? n : 0) + b];
  return sum;
}
#include "sparse_fixed_score.cuh"
// No reader: a float shot with no aggregate to publish (so no second row)
// needs its failure denominators for the error flag alone, and finite floats
// squared in double cannot overflow their sum, so each is finite exactly when
// its row is: the join scans the rows instead and runs no denominator. One
// predicate for the join and the host's launches.
template <class T>
__host__ __device__ constexpr bool unread_failure(const T* aggregate) {
  return std::is_same_v<T, float> && !aggregate;
}
// A failed shot's failure member: its posterior row and its denominator, in
// the join's shared memory, or in a record (shot, failure member) of a spread
// launch (the row recorded by the join, the denominator by
// failure_denominators), which stays put until the workspace's next launch.
template <class T> struct FailedRow {
  const T* row;
  double denom;
};
// A failed shot's published aggregate at bit `b`: the failure members'
// posteriors under their L2 denominators, in the CPU's operation order (double
// division). A negative denominator is a row whose norm overflowed or is
// subnormal (failure_denominator): its terms are (P / scale) / -d for the scale
// its magnitude names (l2_scaled_root_factor).
template <class T>
__device__ __forceinline__ T failure_value(int aggregated_members, const FailedRow<T>* failed, int b) {
  double sum = 0;
  for (int m = 0; m < aggregated_members; ++m) {
    const double d = failed[m].denom;
    if (d != 0)
      sum += d > 0 ? double(failed[m].row[b]) / d
                   : double(failed[m].row[b]) * ensemble_detail::l2_scaled_root_factor(d) / -d;
  }
  return T(sum * (1.0 / double(aggregated_members)));
}
// A failure member's L2 denominator over its row: one warp, whose every lane
// calls it and whose lane 0 holds the result. A fixed-order tree in double,
// and that order is the contract: lane j sums the squares of bits j + 32i in
// four partial sums (i mod 4, the tail into the first), adds them in pairs,
// then the warp's xor butterfly; the root's square root.
template <class T>
__device__ __forceinline__ double failure_denominator(const T* row, int n, int lane) {
  // Finite squares that overflow double are summed again divided by
  // kL2OverflowScale, in the same order, and the root comes back negated;
  // nonzero squares that sum below the normal range are summed again divided
  // by kL2UnderflowScale and the root is scaled back, or comes back negated
  // where the norm would be subnormal; as the CPU's
  // serial_ensemble_l2_denominator does (failure_value).
  const auto squares = [&](double scale) {
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int b = lane;
    for (; b + 96 < n; b += 128) {
      const double v0 = row[b] / scale, v1 = row[b + 32] / scale, v2 = row[b + 64] / scale,
                   v3 = row[b + 96] / scale;
      s0 += v0 * v0; s1 += v1 * v1; s2 += v2 * v2; s3 += v3 * v3;
    }
    for (; b < n; b += 32) {
      const double v = row[b] / scale;
      s0 += v * v;
    }
    double sum = (s0 + s1) + (s2 + s3);
    for (int offset = 16; offset; offset /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    return sum;
  };
  const double sum = squares(1.0);
  if (isfinite(sum)) {
    if (sum < std::numeric_limits<double>::min()) {
      const double scaled = squares(ensemble_detail::kL2UnderflowScale);
      if (scaled > 0) {
        const double root = sqrt(scaled), norm = ensemble_detail::kL2UnderflowScale * root;
        return norm >= std::numeric_limits<double>::min() ? norm : -root;
      }
    }
    return sqrt(sum);
  }
  return -sqrt(squares(ensemble_detail::kL2OverflowScale));
}
// A failed shot's failure records (FailedRow), in the join's order: under the
// further rows (`all`, failure_aggregate = Both above two members) the
// `failure_members` members' final posteriors, then members 0 and 1's
// round-minimum planes where `planes`; otherwise the first-two members' rows,
// their planes where `planes`. The published (first-two) row averages two
// records from `published_record`, the final first-two row the first two and
// the all-member row the first `failure_members`. One rule for the join and the
// host's launches.
__host__ __device__ constexpr int failure_record_count(int failure_members, bool all, bool planes) {
  return all ? failure_members + (planes ? int(ensemble_detail::kFinalPosteriorTailRows) : 0)
             : (failure_members < 2 ? failure_members : 2);
}
__host__ __device__ constexpr int failure_published_record(int failure_members, bool all, bool planes) {
  return all && planes ? failure_members : 0;
}
// The per-bit pass of a failed shot over bits first, first + step, ...: the
// published row, the mean of `published_members` records from `published`,
// the final first-two row (`final_two`), the mean of the first two records,
// and the all-member row (`all`), the mean of the first `all_members` records
// (failure_value each), each value flagged where non-finite. `aggregate`,
// `final_two` and `all` are the shot's rows or null.
template <class T>
__device__ __forceinline__ void failure_bits(int published_members, const FailedRow<T>* published,
                                             int all_members, const FailedRow<T>* records, int n,
                                             int first, int step, T* aggregate, T* final_two, T* all,
                                             int* errors) {
  for (int b = first; b < n; b += step) {
    const T value = failure_value(published_members, published, b);
    if (!isfinite(value))
      atomicExch(errors, 1);
    if (aggregate)
      aggregate[b] = value;
    if (final_two) {
      const T pair = failure_value(2, records, b);
      if (!isfinite(pair))
        atomicExch(errors, 1);
      final_two[b] = pair;
    }
    if (all) {
      const T mean = failure_value(all_members, records, b);
      if (!isfinite(mean))
        atomicExch(errors, 1);
      all[b] = mean;
    }
  }
}
// The SECS row of a spread launch's failed shot (failure_aggregate = secs;
// grid (shots, bit slices)), after its readers: ensemble_detail::secs_value
// over the members' summed deficits, from the prior under the prior bound their
// terms were taken against (gpu::bp_prior); a shot with a winner leaves at
// once. A one-shot or a wide launch's join writes the same row itself.
template <class T>
__global__ void secs_rows(const int* selections, const int* sums, const T* prior, int n, int members,
                          T* second) {
  const size_t shot = blockIdx.x;
  if (selections[shot] >= 0) return;
  for (int b = int(blockIdx.y * blockDim.x + threadIdx.x); b < n; b += int(gridDim.y * blockDim.x))
    second[shot * n + b] = ensemble_detail::secs_value(bp::saturate_llr(prior[b], bp::prior_bound<T>()),
                                                       sums[shot * n + b], members);
}
template <class T, int MaxThreads, bool GeneralK = false, bool CaptureWork = false,
          bool TerminalStore = false>
__device__ __forceinline__ void ensemble_shot(size_t shot, size_t slot,
    const gpu::BpDevicePlan<T> *plans, const int *axes, int members, int limit,
    int failure_members, const double *scores,
    const uint8_t *syndromes, uint8_t *corrections, T *aggregate,
    uint8_t *success, int *rounds, int *selections, T *values, uint8_t *bytes,
    std::int16_t *quantized, std::int8_t *quantized_i8, bp::RowSummary<T> *rows,
    bp::RowSummary<std::int16_t> *quantized_rows, int *errors,
    std::int8_t *vertical_i8, bp::RowSummary<std::int8_t> *rows_i8,
    const int *logical_ptr, const int *logical_ind, int logical_count,
    const uint8_t *prepared_done, const int *prepared_rounds,
    const long long *fixed_scores, long long *score_out, gpu::WorkCount* work, T* terminal_posterior = nullptr, uint8_t* terminal_hard = nullptr,
    FailedRow<T>* failed = nullptr,
    uint8_t* witness = nullptr,
    bool winner_posterior = true, const int* secs_sums = nullptr, const T* secs_prior = nullptr,
    T* secs_row = nullptr, const T* history = nullptr, T* all_rows = nullptr,
    T* final_two_rows = nullptr) {
  const int member = threadIdx.x / 32, lane = threadIdx.x % 32;
  // The join runs no BP: its warps stride the members (up to
  // kEnsembleMemberCap, a warp a member up to 32), and warps past the cohort
  // (a one-shot block at the member-block width) serve the block-strided
  // publication and aggregation only, reading member zero's shape.
  const int warps = int(blockDim.x) / 32;
  const bool cohort = member < members;
  const int own = cohort ? member : 0;
  const auto p = plans[own];
  const int output_width = logical_ptr ? logical_count : p.n;
  uint8_t *published_hard = output_width ? corrections + shot * output_width : corrections;
  auto read_state = [&](size_t path) {
    if constexpr (TerminalStore) {
      gpu::BpDeviceState<T> result{};
      result.posterior = terminal_posterior + path * p.n;
      result.hard = terminal_hard + path * p.n;
      return result;
    } else {
      return member_state(values, bytes, quantized, quantized_i8,
          path, p.n, p.e, p.m, rows, quantized_rows, vertical_i8, rows_i8);
    }
  };
  // The join holds up to the member cap.
  constexpr int slots = int(gpu::kEnsembleMemberCap);
  __shared__ int done[slots], member_rounds[slots], stop, winner, admitted;
  __shared__ FailedRow<T> failure[slots + int(ensemble_detail::kFinalPosteriorTailRows)];
  // The candidate scores under either rule. A launch runs one of them (the
  // table pointer is the gate and it is fixed for the decoder's
  // lifetime), so the two share their bytes. The
  // double member holds floating scores; the integer member holds fixed-point
  // sums. A null table selects Double.
  __shared__ union { double real[slots]; long long fixed[slots]; } score;
  const bool integer_scores = fixed_scores != nullptr;
  if (threadIdx.x == 0) {
    stop = 0;
    winner = -1;
    // Define the inactive tail of shared convergence and iteration scans
    // before the initialisation join.
    const int padding = (4 - (members & 3)) & 3;
    if (padding > 0) {
      done[members] = 0;
      member_rounds[members] = 0;
    }
    if (padding > 1) {
      done[members + 1] = 0;
      member_rounds[members + 1] = 0;
    }
    if (padding > 2) {
      done[members + 2] = 0;
      member_rounds[members + 2] = 0;
    }
  }
  gpu::WorkCount executed_rounds = 0;
  for (int m = threadIdx.x; m < members; m += blockDim.x) {
    done[m] = prepared_done[shot * members + m];
    member_rounds[m] = prepared_rounds[shot * members + m];
  }
  __syncthreads();
  if constexpr (CaptureWork) if (threadIdx.x == 0)
    for (int m = 0; m < members; ++m)
      executed_rounds += max(0, member_rounds[m]);
  // Independent members may overshoot the final K-th convergence round.
  // Reconstruct that complete-round cutoff only after all payloads join.
  if (threadIdx.x < 32) {
    // Shot rounds: the budget.
    const int round_limit = p.budget;
    int value[kMemberSlots];
    for (int slot = 0; slot < kMemberSlots; ++slot) {
      const int m = int(threadIdx.x) + 32 * slot;
      value[slot] = m < members && done[m] ? min(member_rounds[m], round_limit) : round_limit;
    }
    const int cutoff = ensemble_gpu_detail::warp_cutoff_round<GeneralK>(value, limit, round_limit);
    // The admitted candidates (the filter below), counted here from the same
    // pre-filter shared values, so no thread rescans the members.
    int candidates = 0;
    for (int slot = 0; slot < kMemberSlots; ++slot) {
      const int m = int(threadIdx.x) + 32 * slot;
      candidates += __popc(__ballot_sync(0xffffffffu, m < members && done[m] && member_rounds[m] <= cutoff));
    }
    if (!threadIdx.x) {
      stop = cutoff;
      admitted = candidates;
    }
  }
  __syncthreads();
  for (int m = threadIdx.x; m < members; m += blockDim.x) {
    done[m] = done[m] && member_rounds[m] <= stop;
    member_rounds[m] = min(member_rounds[m], stop);
  }
  __syncthreads();
  const int live = admitted;
  // The candidate teams, where the block has at least two warps a member
  // (ensemble_gpu_detail::candidate_teams, decided from the cohort before any
  // rank scan):
  // `teams` teams of `team` = warps / live warps, and the k-th admitted
  // candidate in ascending member order takes team k mod teams, whose lanes
  // scan its native posterior and sum its integer score. The OR and the
  // integer sum have one value in any order, so the bytes are those of a warp a
  // candidate, which is the rule otherwise: the warps stride the members. Every
  // thread computes `teamed` from shared values and the block width, so the
  // barrier inside is uniform; every guard reads only shared values and the
  // warp's team or candidate, so it is warp-uniform and the full-mask shuffles
  // inside are legal.
  //
  // The cutoff has excluded candidates beyond it. The
  // score/publication join below also completes this validation, so no extra
  // barrier is needed.
  //
  // Round zero forces every member's hard vector to zero. Their prior
  // costs are equal, so member-ID selection needs no repeated sum. A lone
  // survivor is the argmin of a one-element set, so its cost is not summed
  // either. Both rules keep that shortcut and both admit on `done`.
  const bool teamed = ensemble_gpu_detail::candidate_teams(warps, members, live);
  if (teamed) {
    const int team = warps / live, teams = warps / team;
    const int own_team = member / team, team_lane = (member % team) * 32 + lane;
    for (int candidate = 0, rank = 0; candidate < members; ++candidate)
      if (done[candidate] && rank++ % teams == own_team && member_rounds[candidate] != 0 &&
          plans[candidate].message_bits == 0)
        validate_candidate_posterior(read_state(slot * members + candidate).posterior, p.n, team_lane,
                                     errors, team * 32);
    if (integer_scores) {
      // The shortcuts, and the base each summed candidate starts from; then
      // each team adds its warps' sums.
      for (int m = threadIdx.x; m < members; m += blockDim.x)
        score.fixed[m] = !done[m] ? std::numeric_limits<long long>::max()
                       : live > 1 && member_rounds[m] != 0 ? fixed_scores[p.n] : 0;
      __syncthreads();
      for (int candidate = 0, rank = 0; candidate < members; ++candidate)
        if (done[candidate] && rank++ % teams == own_team && live > 1 && member_rounds[candidate] != 0) {
          const long long s = sparse_fixed_score(read_state(slot * members + candidate).hard, fixed_scores,
                                                 p.n, team_lane, team * 32);
          if (!lane) atomicAdd(reinterpret_cast<unsigned long long*>(&score.fixed[candidate]),
                               static_cast<unsigned long long>(s));
        }
    }
  } else {
    for (int candidate = member; candidate < members; candidate += warps)
      if (done[candidate] && member_rounds[candidate] != 0 && plans[candidate].message_bits == 0)
        validate_candidate_posterior(read_state(slot * members + candidate).posterior, p.n, lane, errors);
    if (integer_scores)
      for (int candidate = member; candidate < members; candidate += warps) {
        long long s = 0;
        if (live > 1 && done[candidate] && member_rounds[candidate] != 0)
          s = fixed_scores[p.n] + sparse_fixed_score(read_state(slot * members + candidate).hard,
                                                     fixed_scores, p.n, lane, 32);
        if (!lane) {
          score.fixed[candidate] = done[candidate] ? s : std::numeric_limits<long long>::max();
          if (score_out) score_out[shot * members + candidate] = score.fixed[candidate];
        }
      }
  }
  if (!integer_scores) for (int candidate = threadIdx.x; candidate < members; candidate += blockDim.x) {
    const auto candidate_state = read_state(slot * members + candidate);
    double s = 0;
    if (live > 1 && done[candidate] && member_rounds[candidate] != 0)
      s = ordered_score(candidate_state.hard, scores, p.n);
    score.real[candidate] = done[candidate] ? s : std::numeric_limits<double>::infinity();
    if (score_out)
      score_out[shot * members + candidate] = __double_as_longlong(score.real[candidate]);
  }
  __syncthreads();
  if (teamed && integer_scores && score_out)
    for (int m = threadIdx.x; m < members; m += blockDim.x)
      score_out[shot * members + m] = score.fixed[m];
  if (threadIdx.x == 0) {
    // One scan, one comparison rule; ascending `m` retains the lowest member
    // ID on an exact tie under both, matching the CPU finaliser.
    if (integer_scores) {
      for (int m = 0; m < members; ++m)
        if (done[m] && (winner < 0 || score.fixed[m] < score.fixed[winner]))
          winner = m;
    } else
      for (int m = 0; m < members; ++m)
        if (done[m] && (winner < 0 || score.real[m] < score.real[winner]))
          winner = m;
    selections[shot] = winner;
    success[shot] = winner >= 0;
    int used = 0;
    for (int m = 0; m < members; ++m)
      used = max(used, member_rounds[m]);
    rounds[shot] = used;
    if constexpr (CaptureWork) {
      gpu::WorkCount published = 0, candidates = 0;
      for (int m = 0; m < members; ++m) {
        published += max(0, member_rounds[m]);
        candidates += done[m] != 0;
      }
      auto* row = work + shot * gpu::WorkFieldCount;
      row[gpu::ExecutedMemberRounds] = executed_rounds;
      row[gpu::PublishedMemberRounds] = published;
      row[gpu::AdmittedCandidates] = candidates;
      row[gpu::PublishedShotRounds] = used;
    }
  }
  __syncthreads();
  if (winner >= 0) {
    const auto selected = read_state(slot * members + winner);
    publish_hard(selected.hard, published_hard, p.n, logical_ptr, logical_ind, logical_count);
    if (witness) publish_hard(selected.hard, witness + shot * p.n, p.n, nullptr, nullptr, 0);
    // `winner_posterior` false: the caller reads the aggregate of failed shots
    // only (a repair pipeline that exports no posterior), so a winner's row is
    // not copied.
    if (aggregate && winner_posterior)
      for (int b = threadIdx.x; b < p.n; b += blockDim.x)
        aggregate[shot * p.n + b] = selected.posterior[b];
    return;
  }
  // The failure handoff averages the configured failure members (0 upwards);
  // candidate admission and winner selection above still consider all members.
  // A launch of two or more shots, fewer than the device has multiprocessors
  // (`failed`), records the members' rows for failure_denominators and the
  // per-bit pass, which follow it across the device; a one-shot or a wider
  // launch's join runs both itself, its warps striding the failure members, a
  // warp a denominator. Both run one
  // arithmetic (failure_denominator, failure_bits), so a shot's aggregate never
  // depends on its launch's size. With no reader (unread_failure) the block
  // scans the failure members' floating rows (a bounded integer row is finite).
  // `history` (llr_history = round_minimum): members 0 and 1 hand their
  // round-minimum planes (member_loop_body) to the first-two row in place of
  // their final rows. `all_rows` and `final_two_rows` (the all-member and the
  // final first-two row, failure_aggregate = Both above two members): the
  // records are every failure member's final row, then the planes
  // (failure_record_count).
  const bool all_row = all_rows != nullptr;
  const int records = failure_record_count(failure_members, all_row, history != nullptr);
  const int published_record = failure_published_record(failure_members, all_row, history != nullptr);
  const auto failure_row = [&](int r) -> const T* {
    if (all_row)
      return r < failure_members ? read_state(slot * members + r).posterior
                                 : history + (shot * 2 + size_t(r - failure_members)) * size_t(p.n);
    return history && r < 2 ? history + (shot * 2 + size_t(r)) * size_t(p.n) : read_state(slot * members + r).posterior;
  };
  if (unread_failure(aggregate)) {
    bool invalid = false;
    for (int m = 0; m < records; ++m)
      // A tail record is member m - failure_members's plane (failure_row).
      if (!plans[all_row && m >= failure_members ? m - failure_members : m].message_bits) {
        const T* row = failure_row(m);
        for (int b = threadIdx.x; b < p.n; b += blockDim.x) invalid |= !isfinite(row[b]);
      }
    if (invalid) atomicExch(errors, 1);
  } else if (failed) {
    for (int m = threadIdx.x; m < records; m += blockDim.x)
      failed[shot * records + m].row = failure_row(m);
  } else {
    for (int m = member; m < records; m += warps) {
      const T* row = failure_row(m);
      const double d = failure_denominator(row, p.n, lane);
      if (!lane) {
        failure[m] = FailedRow<T>{row, d};
        if (!isfinite(d))
          atomicExch(errors, 1);
      }
    }
    __syncthreads();
    // Each value is a mean of ratios of magnitude at most one (a denominator
    // is the norm of that very row), finite exactly when the denominators are:
    // with nothing to publish, there is no pass.
    if (aggregate)
      failure_bits(records - published_record < 2 ? records - published_record : 2,
                   failure + published_record, failure_members, failure, p.n, int(threadIdx.x),
                   int(blockDim.x), aggregate + shot * p.n,
                   all_row && final_two_rows ? final_two_rows + shot * p.n : nullptr,
                   all_row ? all_rows + shot * p.n : nullptr,
                   errors);
  }
  // The SECS row where this join runs the failure pass itself (`secs_row`: a
  // one-shot or a wide launch; a spread launch's secs_rows follows its readers):
  // secs_rows' arithmetic, each thread after its own bits' aggregate, so under
  // Combined the row lands over the published one as it does there.
  if (secs_row && !failed)
    for (int b = threadIdx.x; b < p.n; b += blockDim.x)
      secs_row[shot * p.n + b] = ensemble_detail::secs_value(
          bp::saturate_llr(secs_prior[b], bp::prior_bound<T>()), secs_sums[shot * p.n + b], members);
  const auto first = read_state(slot * members);
  publish_hard(first.hard, published_hard, p.n, logical_ptr, logical_ind, logical_count);
  if (witness) publish_hard(first.hard, witness + shot * p.n, p.n, nullptr, nullptr, 0);
}
template <class T, int MaxThreads, bool GeneralK = false, bool CaptureWork = false>
__global__ __launch_bounds__(MaxThreads, 1) void ensemble_kernel(
    const gpu::BpDevicePlan<T> *plans, const int *axes, int members, int limit,
    int failure_members, const double *scores,
    const uint8_t *syndromes, uint8_t *corrections, T *aggregate,
    uint8_t *success, int *rounds, int *selections, T *values, uint8_t *bytes,
    std::int16_t *quantized, std::int8_t *quantized_i8, bp::RowSummary<T> *rows,
    bp::RowSummary<std::int16_t> *quantized_rows, int *errors,
    std::int8_t *vertical_i8, bp::RowSummary<std::int8_t> *rows_i8,
    const int *logical_ptr, const int *logical_ind, int logical_count,
    const uint8_t *prepared_done, const int *prepared_rounds,
    const long long *fixed_scores, long long *score_out, gpu::WorkCount* work,
    FailedRow<T>* failed, uint8_t* witness = nullptr, bool winner_posterior = true,
    const int* secs_sums = nullptr, const T* secs_prior = nullptr, T* secs_row = nullptr,
    const T* history = nullptr, T* all_rows = nullptr, T* final_two_rows = nullptr) {
  ensemble_shot<T,MaxThreads,GeneralK,CaptureWork,false>(
      blockIdx.x, blockIdx.x, plans, axes, members, limit, failure_members, scores, syndromes,
      corrections, aggregate, success, rounds, selections, values, bytes, quantized, quantized_i8,
      rows, quantized_rows, errors, vertical_i8, rows_i8, logical_ptr,
      logical_ind, logical_count, prepared_done, prepared_rounds, fixed_scores, score_out, work,
      nullptr, nullptr, failed, witness, winner_posterior,
      secs_sums, secs_prior, secs_row, history, all_rows, final_two_rows);
}
template<class T, int MaxThreads, bool GeneralK, bool CaptureWork>
__global__ __launch_bounds__(MaxThreads,1) void ensemble_terminal_kernel(
    const gpu::BpDevicePlan<T> *plans, const int *axes, int members, int limit,
    int failure_members, const double *scores,
    const uint8_t *syndromes, uint8_t *corrections, T *aggregate,
    uint8_t *success, int *rounds, int *selections, T *values, uint8_t *bytes,
    std::int16_t *quantized, std::int8_t *quantized_i8, bp::RowSummary<T> *rows,
    bp::RowSummary<std::int16_t> *quantized_rows, int *errors,
    std::int8_t *vertical_i8, bp::RowSummary<std::int8_t> *rows_i8,
    const int *logical_ptr, const int *logical_ind, int logical_count,
    const uint8_t *prepared_done, const int *prepared_rounds,
    const long long *fixed_scores, long long *score_out, gpu::WorkCount* work,
    T* terminal_posterior, uint8_t* terminal_hard, FailedRow<T>* failed,
    uint8_t* witness = nullptr, bool winner_posterior = true, const int* secs_sums = nullptr,
    const T* secs_prior = nullptr, T* secs_row = nullptr, const T* history = nullptr,
    T* all_rows = nullptr, T* final_two_rows = nullptr) {
  ensemble_shot<T,MaxThreads,GeneralK,CaptureWork,true>(
      blockIdx.x, blockIdx.x, plans, axes, members, limit, failure_members, scores, syndromes,
      corrections, aggregate, success, rounds, selections, values, bytes, quantized, quantized_i8,
      rows, quantized_rows, errors, vertical_i8, rows_i8, logical_ptr,
      logical_ind, logical_count, prepared_done, prepared_rounds, fixed_scores, score_out, work,
      terminal_posterior, terminal_hard, failed, witness, winner_posterior,
      secs_sums, secs_prior, secs_row, history, all_rows, final_two_rows);
}
// The failure denominators of a spread launch, after its join: a warp a
// (shot, failure record) record, grid (shots, failure records), each on its
// own multiprocessor where the device has room, so the members' chains run in
// parallel; a shot with a winner leaves at once. failure_denominator's
// arithmetic; a non-finite denominator sets the error word.
template <class T>
__global__ void __launch_bounds__(32) failure_denominators(FailedRow<T>* failed, const int* selections,
    int n, int records, int* errors) {
  const size_t shot = blockIdx.x;
  if (selections[shot] >= 0) return;
  FailedRow<T>& record = failed[shot * records + blockIdx.y];
  const double d = failure_denominator(record.row, n, int(threadIdx.x));
  if (!threadIdx.x) {
    record.denom = d;
    if (!isfinite(d))
      atomicExch(errors, 1);
  }
}
// The per-bit pass of a spread launch's failed shots, after
// failure_denominators where an aggregate reads it: failure_bits over a grid of
// (shots, bit slices), the records laid out as the join's
// (failure_record_count). Shots with a winner were published by the join.
template <class T>
__global__ void spread_failure_aggregate(const FailedRow<T>* failed, const int* selections,
                                         int n, int failure_members, int records, int published_record,
                                         T* aggregate, T* final_two, T* all, int* errors) {
  const size_t shot = blockIdx.x;
  if (selections[shot] >= 0) return;
  const FailedRow<T>* const own = failed + shot * records;
  failure_bits(records - published_record < 2 ? records - published_record : 2, own + published_record,
               failure_members, own, n, int(blockIdx.y * blockDim.x + threadIdx.x),
               int(gridDim.y * blockDim.x), aggregate ? aggregate + shot * n : nullptr,
               all && final_two ? final_two + shot * n : nullptr, all ? all + shot * n : nullptr, errors);
}
// The further-row pick ('both'), a 256-thread block a repaired shot: of a
// shot's `row_count` solves (the first-two row's, the SECS row's, the final
// first-two row's, the all-member row's), the first-two one is kept, and a
// later one replaces the
// kept one where it was solved (its `active` row mark: it differed from every
// earlier row), satisfies the syndrome and either the kept one does not or it
// costs strictly less prior NLL under the candidate selection's own score
// rule. A tie keeps the earlier row. Stacked (`adjacent` false): row k of shot
// s is k shots + s, the row marks are per row and a shot whose first mark is 0
// was not repaired; the kept row goes to `out`. `adjacent` (the gathered
// queue): a shot's rows are row_count shot + k, and the kept row is written over
// the others in place (`out` is `rows`), so any queued row scatters the same
// correction.
// Integer scores reduce over the block (exact: int64 is associative); each
// Double score stays one ordered serial sum, the rows' on separate threads.
__global__ void __launch_bounds__(256) pick_cheaper(uint8_t* out, uint8_t* out_ok,
    const uint8_t* rows, const uint8_t* ok, uint8_t* active, size_t shots, int n,
    const double* scores, const long long* fixed_scores, bool adjacent, int row_count) {
  constexpr int kRows = 4;
  __shared__ long long warp_sums[kRows][8];
  __shared__ double costs[kRows];
  const size_t shot = blockIdx.x;
  const auto row_of = [&](int k) { return adjacent ? size_t(row_count) * shot + k : size_t(k) * shots + shot; };
  if (!adjacent && !active[row_of(0)]) return;
  bool solved[kRows] = {};
  for (int k = 0; k < row_count; ++k) solved[k] = k == 0 || (active[row_of(k)] != 0 && ok[row_of(k)] != 0);
  bool any = false;
  for (int k = 1; k < row_count; ++k) any |= solved[k];
  int kept = 0;
  if (any) {
    if (fixed_scores) {
      // A row's support's deltas: the base cancels between any two rows.
      long long sum[kRows] = {};
      for (int bit = threadIdx.x; bit < n; bit += blockDim.x)
        for (int k = 0; k < row_count; ++k)
          if (rows[row_of(k) * n + bit]) sum[k] += fixed_scores[bit];
      for (int k = 0; k < row_count; ++k) {
        for (int offset = 16; offset; offset /= 2) sum[k] += __shfl_xor_sync(0xffffffffu, sum[k], offset);
        if (!(threadIdx.x & 31)) warp_sums[k][threadIdx.x / 32] = sum[k];
      }
      __syncthreads();
      if (threadIdx.x == 0)
        for (int k = 0; k < row_count; ++k) {
          long long total = 0;
          for (unsigned warp = 0; warp < blockDim.x / 32; ++warp) total += warp_sums[k][warp];
          warp_sums[k][0] = total;
        }
    } else {
      if (threadIdx.x % 32 == 0 && int(threadIdx.x / 32) < row_count && solved[threadIdx.x / 32])
        costs[threadIdx.x / 32] = ordered_score(rows + row_of(int(threadIdx.x / 32)) * n, scores, n);
    }
    __syncthreads();
    bool kept_ok = ok[row_of(0)] != 0;
    for (int k = 1; k < row_count; ++k) {
      if (!solved[k]) continue;
      const bool cheaper = fixed_scores ? warp_sums[k][0] < warp_sums[kept][0] : costs[k] < costs[kept];
      if (!kept_ok || cheaper) {
        kept = k;
        kept_ok = true;
      }
    }
  }
  const bool kept_ok = kept != 0 || ok[row_of(0)] != 0;
  // In place, each thread writes only the bits it read; the scores were read
  // before the reduction's barrier, and every thread's flags before this one.
  const uint8_t* const source = rows + row_of(kept) * n;
  if (adjacent) {
    for (int k = 0; k < row_count; ++k)
      if (k != kept)
        for (int bit = threadIdx.x; bit < n; bit += blockDim.x) out[row_of(k) * n + bit] = source[bit];
    __syncthreads();
    if (!threadIdx.x)
      for (int k = 0; k < row_count; ++k) out_ok[row_of(k)] = kept_ok;
  } else {
    for (int bit = threadIdx.x; bit < n; bit += blockDim.x) out[shot * n + bit] = source[bit];
    __syncthreads();
    if (!threadIdx.x) out_ok[shot] = kept_ok;
  }
}
template<class T> struct MemberWorkspace {
  T *values;
  uint8_t *bytes;
  std::int16_t *quantized;
  std::int8_t *quantized_i8;
  bp::RowSummary<T> *rows;
  bp::RowSummary<std::int16_t> *quantized_rows;
  std::int8_t *vertical_i8;
  bp::RowSummary<std::int8_t> *rows_i8;
  // The launched entry's dynamic shared layout (Impl::MemberShared): a vertical
  // member's rescan queue of `queue` rows, then, `staged`, a floating member's
  // row summaries.
  int queue = 0;
  bool staged = false;
  // failure_aggregate = secs: the launch's SECS sums, shot-major (null: none).
  int* secs = nullptr;
  // llr_history = round_minimum: failure members 0 and 1's round-minimum planes,
  // n values each at (shot x 2 + member) x n (null: none; member_loop_body). An
  // integer store's are its own codes, int8 or int16, at the same index: the
  // CodeHistory instances read them through the casts of code_plane.
  T* history = nullptr;
  // Where the join reads the further rows (failure_record_count), an integer
  // store's planes dequantise into these rows, n values at (shot x 2 + member)
  // x n, and the members' rows keep their final posteriors (null: the planes
  // dequantise over those rows).
  T* plane_rows = nullptr;
  __device__ gpu::BpDeviceState<T> state(size_t path, const gpu::BpDevicePlan<T>& p, int axis) const {
    auto result = member_state(values, bytes, quantized, quantized_i8, path,
        p.n, p.e, p.m, rows, quantized_rows, vertical_i8, rows_i8);
    // A horizontal member reads posterior and c2b only: in a mixed cohort it
    // writes no b2c (only vertical rounds read it).
    if (axis == 0) {
      result.b2c = nullptr;
      result.quantized_b2c = nullptr;
      result.quantized_b2c_i8 = nullptr;
      result.row_summaries = nullptr;
      result.quantized_row_summaries = nullptr;
      result.quantized_row_summaries_i8 = nullptr;
    }
    return result;
  }
};
// One complete CTA owns this member or, clustered, one thread-block cluster
// whose blocks share its lanes (lane, width). These helpers share BP
// work only; each executor publishes its own convergence and cutoff metadata.
template<class T, bool Clustered = false>
__device__ __forceinline__ bool initialize_member(const gpu::BpDevicePlan<T>& p,
    gpu::BpDeviceState<T>& state, const uint8_t* target,
    int lane = threadIdx.x, int width = blockDim.x) {
  bool nonzero = false;
  for (int r = lane; r < p.m; r += width) nonzero |= target[r] != 0;
  const bool any = gpu::bp_shot_any<Clustered>(nonzero) || !p.allow_zero_syndrome_shortcut;
  // A qualified zero target (CTA-uniform) runs no round and no SECS: only its
  // prior posterior and zero hard row are read, so it builds no b2c messages
  // and no vertical row summaries (bp_initialize skips null arrays).
  auto initial = state;
  if (!any) {
    initial.b2c = nullptr;
    initial.quantized_b2c = nullptr;
    initial.quantized_b2c_i8 = nullptr;
    initial.row_summaries = nullptr;
    initial.quantized_row_summaries = nullptr;
    initial.quantized_row_summaries_i8 = nullptr;
  }
  gpu::bp_initialize<T, BpCheckUpdate::MinSum>(p, initial, lane, width);
  if (!any)
    for (int b = lane; b < p.n; b += width) state.hard[b] = 0;
  return any;
}
// IntegerWindow: the instance an integer vertical cohort launches compiles the
// integer rounds' register window; every other instance compiles without it.
// HWindow: the window instances (VWindow) a mixed-axis cohort at one
// candidate launches (the member loop's and member refill's) also run its
// horizontal members' own round; the all-vertical window instances run
// vertical members alone.
// ctx: the member's wave context. A member that left the round at a wave join
// has no hard bits for it: it tests nothing and returns true with ctx->left
// set, and its caller records nothing for the round.
// fold: a horizontal member's round folds its check (gpu::bp_fold_words; the
// launch's `fold`, Impl::fold), else it walks the rows. The round seeds the words
// with the target, a warp packing 32 checks with one ballot, before its first
// wave's barrier; its hard scan folds them. Only the generic instances fold
// (Fold): a clustered member's columns span the cluster's blocks, whose words
// would each hold part of the parity, and the window instances and vertical
// rounds, whose own work dominates the round, keep the walk.
// Paired: a horizontal member's narrow waves run paired (gpu::bp_round's Paired).
template<class T, bool Clustered = false, bool VWindow = false, bool IntegerWindow = false, bool HWindow = false,
         bool Paired = false, bool PairedCodes = false>
__device__ __forceinline__ bool update_member(const gpu::BpDevicePlan<T>& p,
    gpu::BpDeviceState<T>& state, const uint8_t* target, int axis, bool first_round, bool last,
    int lane = threadIdx.x, int width = blockDim.x, gpu::BpWaveContext* ctx = nullptr, bool fold = false) {
  static_assert(!VWindow || (std::is_same_v<T,float> && !Clustered));
  constexpr bool Fold = !Clustered && !VWindow && !IntegerWindow;
  const bool folds = Fold && fold && axis == 0;
  if (folds)
    for (int w = lane / 32; w < (p.m + 31) / 32; w += width / 32) {
      const int r = 32 * w + (lane & 31);
      const unsigned bits = __ballot_sync(0xffffffffu, r < p.m && target[r] != 0);
      if ((lane & 31) == 0) gpu::bp_fold_words()[w] = bits;
    }
  if (HWindow && axis == 0)
    gpu::bp_round<T, BpSchedule::SerialHorizontalCheckwise, BpCheckUpdate::MinSum>(
        p, state, target, lane, width, first_round, last, {}, nullptr, ctx);
  else if constexpr (VWindow)
    gpu::bp_round<T,BpSchedule::SerialVerticalBitwise,BpCheckUpdate::MinSum,
                  true,false,false,true>(p,state,target,lane,width,first_round,last,{},nullptr,ctx);
  else if (axis == 0)
    gpu::bp_round<T, BpSchedule::SerialHorizontalCheckwise, BpCheckUpdate::MinSum, false, false, false, false, Fold,
                  Paired, PairedCodes>(
        p, state, target, lane, width, first_round, last, {}, nullptr, ctx, folds);
  else
    gpu::bp_round<T, BpSchedule::SerialVerticalBitwise, BpCheckUpdate::MinSum,
                  false, false, false, IntegerWindow>(p, state, target, lane, width, first_round, last, {},
                                                      nullptr, ctx);
  if (ctx && ctx->left) return true;
  if (folds) {
    bool mismatch = false;
    for (int w = lane; w < (p.m + 31) / 32; w += width) mismatch |= gpu::bp_fold_words()[w] != 0;
    return gpu::bp_shot_any<Clustered>(mismatch);
  }
  return gpu::bp_shot_any<Clustered>(gpu::bp_mismatch(p, state, target, lane, width));
}
// Every layer (convergence_check = EveryLayer: floating horizontal members, a
// CTA a member). The block keeps one parity bit a check (the parity of the
// strict hard decision XOR the target, the direct owner's tracked words) in
// dynamic shared memory and tests them after every dependency wave, so a
// layered member stops at the first layer boundary where they clear. The
// round's arithmetic is bp_round's, wave for wave. `fused`: every wave takes
// the warp route at this width, so the warp waves flip the words as they
// write the posteriors (bp_add_posterior's tracked form) and the hard bits are
// published once, at the exit. Otherwise every row runs on the thread route
// (the warp route's arithmetic, row for row) and its thread patches the hard
// bits and words of the row's own columns, which no other row of its wave has.
template <class T>
__device__ __forceinline__ bool every_layer_fused(const gpu::BpDevicePlan<T>& p, int width) {
  for (int w = 1; w <= p.waves; ++w)
    if (!gpu::bp_horizontal_warp_route(p, w, width)) return false;
  return true;
}
// The words of the member's initial posterior, a warp packing 32 checks with
// one ballot (the block is whole warps). The row walk also needs the strict
// hard bits, which bp_initialize leaves banded.
template <class T>
__device__ void every_layer_start(const gpu::BpDevicePlan<T>& p, gpu::BpDeviceState<T>& state,
    const uint8_t* target, bool fused, unsigned* words, int lane, int width) {
  if (!fused)
    for (int c = lane; c < p.n; c += width) state.hard[c] = bp::negative_sign(state.posterior[c]);
  for (int w = lane / 32; w < (p.m + 31) / 32; w += width / 32) {
    const int r = 32 * w + (lane & 31);
    bool odd = false;
    if (r < p.m) {
      odd = target[r] != 0;
      for (int k = p.csr_ptr[r]; k < p.csr_ptr[r + 1]; ++k)
        odd ^= bp::negative_sign(state.posterior[p.csr_ind[k]]);
    }
    const unsigned bits = __ballot_sync(0xffffffffu, odd);
    if ((lane & 31) == 0) words[w] = bits;
  }
  __syncthreads();
}
// One round that stops at the first wave boundary where the words clear;
// returns whether the member still mismatches. first_round: the member's first
// round, whose old messages are +0 and unread. Poll (the arrival cutoff): the
// member also reads its shot's bound at every wave through `context`
// (bp_wave_open issues the read, bp_wave_join stores it before the wave's
// join) and, still mismatching, leaves at that boundary once the round lies
// beyond it (`context->left`); a member the wave proves takes its ticket first.
template <class T, bool Poll = false>
__device__ bool every_layer_round(const gpu::BpDevicePlan<T>& p, gpu::BpDeviceState<T>& state,
    const uint8_t* target, bool fused, unsigned* words, int lane, int width, bool first_round,
    [[maybe_unused]] gpu::BpWaveContext* context = nullptr) {
  const int count = (p.m + 31) / 32;
  for (int w = 1; w <= p.waves; ++w) {
    if constexpr (Poll) gpu::bp_wave_open(context, lane);
    const int begin = p.wave_begin[w], end = p.wave_begin[w + 1];
    if (fused) {
      if (first_round)
        gpu::bp_horizontal_warp_wave<T, true, true>(p, state, target, begin, end, lane, width, words);
      else
        gpu::bp_horizontal_warp_wave<T, true>(p, state, target, begin, end, lane, width, words);
    } else
      for (int j = begin + lane; j < end; j += width) {
        const int r = p.order[j];
        if (first_round)
          gpu::bp_row<T, BpSchedule::SerialHorizontalCheckwise, BpCheckUpdate::MinSum, true>(p, state, target, r);
        else
          gpu::bp_row<T, BpSchedule::SerialHorizontalCheckwise, BpCheckUpdate::MinSum>(p, state, target, r);
        for (int k = p.csr_ptr[r]; k < p.csr_ptr[r + 1]; ++k) {
          const int c = p.csr_ind[k];
          const uint8_t sign = bp::negative_sign(state.posterior[c]);
          if (sign == state.hard[c]) continue;
          state.hard[c] = sign;
          gpu::bp_flip_checks(p, words, c);
        }
      }
    if constexpr (Poll) gpu::bp_wave_join(context, lane, width);
    else __syncthreads();
    bool mismatch = false;
    for (int i = lane; i < count; i += width) mismatch |= words[i] != 0;
    if (!__syncthreads_or(mismatch)) return false;
    if constexpr (Poll) if (gpu::bp_wave_left(context)) return true;
  }
  return true;
}
// The SECS hook: an unconverged member at the end of its round
// ensemble_detail::secs_round(budget) adds each bit's deficit (2048 - term;
// the term from its native posterior, or an integer member's codes) to its
// shot's int32 sums (red; integer addition is order-free). A term saturated at
// +8, most of them, adds nothing. A member that converges, or leaves at a wave
// join, belongs to a shot with a candidate, whose sums nobody reads.
// `Floating`/`Integer`: what the instance's members are known to be at compile
// time. A shape's canonical instance carries the hook behind its runtime gate
// (`workspace.secs`, null on a first_two launch), cold; the shapes
// secs_twin_shape() names would lose a residency step or grow by more than four
// registers that way, so the hook compiles only into their `Secs` twins.
template<class T, bool GeneralK, bool ExportTerminal, bool Clustered, bool EveryLayer,
         bool VWindow, bool IntegerWindow, bool HWindow, bool Arrival>
constexpr bool secs_twin_shape() {
  // The shapes the hook would cost a residency step or more than 4 registers, and every cluster.
  constexpr bool f32 = std::is_same_v<T, float>;
  constexpr bool plain = !Clustered && !EveryLayer && !VWindow && !IntegerWindow && !HWindow;
  return EveryLayer || Clustered ||
         (IntegerWindow && !Arrival && (ExportTerminal ? !f32 || GeneralK : f32 && GeneralK)) ||
         (VWindow && ExportTerminal && !GeneralK) ||
         (f32 && GeneralK && !ExportTerminal && plain && !Arrival) ||
         (ExportTerminal && !GeneralK && plain && !Arrival && !f32);
}
// The member entries' shapes, as their launches name them.
template<class T, bool GeneralK, bool EveryLayer, bool VWindow, bool IntegerWindow, bool HWindow>
inline constexpr bool loop_secs_twin = secs_twin_shape<T, GeneralK, false, false, EveryLayer, VWindow,
                                                       IntegerWindow, HWindow, false>();
template<class T, bool GeneralK, bool EveryLayer, bool VWindow, bool IntegerWindow, bool HWindow>
inline constexpr bool loop_arrival_secs_twin = secs_twin_shape<T, GeneralK, false, false, EveryLayer,
                                                               VWindow, IntegerWindow, HWindow, true>();
template<class T, bool GeneralK, bool EveryLayer, bool IntegerWindow, bool VWindow, bool HWindow>
inline constexpr bool refill_secs_twin = secs_twin_shape<T, GeneralK, true, false, EveryLayer, VWindow,
                                                         IntegerWindow, HWindow, false>();
template<class T, bool GeneralK, bool EveryLayer, bool IntegerWindow, bool VWindow, bool HWindow>
inline constexpr bool refill_arrival_secs_twin = secs_twin_shape<T, GeneralK, true, false, EveryLayer, VWindow,
                                                                 IntegerWindow, HWindow, true>();
template<class T, bool GeneralK, bool Arrival>
inline constexpr bool cluster_secs_twin = secs_twin_shape<T, GeneralK, false, true, false, false, false, false,
                                                          Arrival>();
// The batch-one route's member cluster instances never carry the hook (see
// secs_twin_shape): first_two batch-one entries contain no SECS work.
static_assert(cluster_secs_twin<float, false, false> && cluster_secs_twin<float, true, false> &&
              cluster_secs_twin<float, false, true> && cluster_secs_twin<float, true, true> &&
              cluster_secs_twin<double, false, false> && cluster_secs_twin<double, true, false> &&
              cluster_secs_twin<double, false, true> && cluster_secs_twin<double, true, true>);
template<class T, bool Floating = false, bool Integer = false>
__device__ __forceinline__ void secs_accumulate(const gpu::BpDevicePlan<T>& p,
    const gpu::BpDeviceState<T>& state, int* sums, int lane, int width) {
  if (!Floating && (Integer || p.message_bits)) {
    const bool wide = p.message_bits == 16;
    const void* codes = wide ? static_cast<const void*>(state.quantized_posterior) : state.quantized_posterior_i8;
    const void* prior = wide ? static_cast<const void*>(p.quantized_prior) : p.quantized_prior_i8;
    for (int b = lane; b < p.n; b += width) {
      const int extrinsic = wide ? static_cast<const std::int16_t*>(codes)[b] - static_cast<const std::int16_t*>(prior)[b]
                                 : static_cast<const std::int8_t*>(codes)[b] - static_cast<const std::int8_t*>(prior)[b];
      if (const int deficit = ensemble_detail::secs_deficit(ensemble_detail::secs_code_term(extrinsic, p.fractional_bits)))
        atomicAdd(sums + b, deficit);
    }
  } else if (!Integer) {
    for (int b = lane; b < p.n; b += width)
      // The extrinsic against the prior the round started from (gpu::bp_prior).
      if (const int deficit = ensemble_detail::secs_deficit(ensemble_detail::secs_term(state.posterior[b] - gpu::bp_prior(p, b))))
        atomicAdd(sums + b, deficit);
  }
}
// The member's lanes (its CTA's, or a clustered member's (lane, width))
// publish its payload once, when it reaches its terminal round. Floating
// members publish per iteration.
template<class T>
__device__ __forceinline__ void publish_member_posterior(const gpu::BpDevicePlan<T>& p,
    const gpu::BpDeviceState<T>& state, int lane = threadIdx.x, int width = blockDim.x) {
  if (p.message_bits)
    gpu::bp_fixed_export_posterior(p, state, state.posterior, lane, width);
}
// The integer stores' planes (llr_history = round_minimum, the code-plane
// instances): the row of failure member 0 or 1 in the launch's planes, in the
// store's own codes. Dequantisation is a positive scale, so it commutes with the
// minimum; a code plane's rule is core/llr_history.hpp's on codes, the first
// completed round copying and every later one keeping the smaller code.
template<class Code>
__device__ __forceinline__ Code* code_plane(void* planes, size_t shot, int member, int n) {
  return static_cast<Code*>(planes) + (shot * 2 + size_t(member)) * size_t(n);
}
template<class Code>
__device__ __forceinline__ void fold_code_plane(Code* plane, const Code* codes, bool first, int n, int lane, int width) {
  #pragma unroll 1
  for (int c = lane; c < n; c += width) {
    const int now = codes[c];
    plane[c] = Code(first ? now : min(now, int(plane[c])));
  }
}
template<class T, class Code>
__device__ __forceinline__ void publish_code_plane(const Code* plane, T* row, T step, int n, int lane, int width) {
  for (int c = lane; c < n; c += width) row[c] = T(plane[c]) * step;
}
// Only convergence rounds/bounds cross independent CTA ownership. Candidate
// payloads are read after the kernel join; device-scoped relaxed atomics suffice.
using DeviceInt = cuda::atomic_ref<int, cuda::thread_scope_device>;
// The shot's bound as this member's lanes all read it: thread 0 of the CTA
// (clustered: of rank 0) loads it and the rest take that one value, so every
// block of a cluster makes the same break decision.
template<bool Clustered>
__device__ __forceinline__ int member_bound(int* bound, int& shared_bound, int rank) {
  if (!threadIdx.x && !rank)
    shared_bound = DeviceInt(*bound).load(cuda::memory_order_relaxed);
  if constexpr (Clustered) {
    const auto cluster = gpu::shot_cluster();
    cluster.sync();
    return *cluster.map_shared_rank(&shared_bound, 0);
  }
  __syncthreads();
  return shared_bound;
}
// A launch's per-shot round bounds and, above one candidate, each path's first
// convergence round. The call's first launch also clears the ensemble error
// word here (`errors`, null on later launches), where a memset node would, and
// every launch its SECS sums (`secs_count` ints, grid-strided; zero: none).
__device__ __forceinline__ void clear_secs_sums(int* secs, size_t secs_count, size_t index) {
  for (; index < secs_count; index += size_t(gridDim.x) * blockDim.x) secs[index] = 0;
}
template <bool GeneralK, bool Secs = false>
__global__ void initialize_member_bounds(int* bounds, int shots, int budget,
                                        int* first_rounds, int members, int* errors,
                                        int* secs, size_t secs_count) {
  const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (errors && !index) *errors = 0;
  if constexpr (Secs) clear_secs_sums(secs, secs_count, index);
  if (index < size_t(shots)) bounds[index] = budget;
  if constexpr (GeneralK)
    if (index < size_t(shots) * size_t(members))
      first_rounds[index] = std::numeric_limits<int>::max();
}
// Arrival's twin of the above: each shot's bound, and its arrival counter
// zeroed (arrival keeps no first-convergence rounds); a non-null `errors`
// word is cleared by the first thread.
template <bool Secs = false>
__global__ void initialize_arrival_bounds(int* bounds, int* arrivals, int shots, int budget, int* errors,
                                          int* secs, size_t secs_count) {
  const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (errors && !index) *errors = 0;
  if constexpr (Secs) clear_secs_sums(secs, secs_count, index);
  if (index < size_t(shots)) { bounds[index] = budget; arrivals[index] = 0; }
}
// Arrival (member_cutoff = arrival): `first_rounds` is the shot's arrival
// counter, from which thread 0 takes this proof's ticket. The first K tickets
// are the shot's candidates and the K-th lowers the bound to 0, so the shot's
// running members leave at their next wave join or check; a later ticket
// clears its member's `done` byte (this thread's own write, or one a barrier
// ordered before it), so the finaliser admits exactly the first K provers. A
// round-0 proof (a zero target: every member at once) stays a candidate.
template <bool GeneralK, bool Arrival = false>
__device__ __forceinline__ void publish_member_bound(
    int* bound, int* first_rounds, int members, int member,
    int round, int limit, int budget, uint8_t* done = nullptr) {
  if constexpr (Arrival) {
    if (!threadIdx.x) {
      const int ticket = DeviceInt(*first_rounds).fetch_add(1, cuda::memory_order_relaxed);
      if (ticket + 1 >= limit) DeviceInt(*bound).fetch_min(0, cuda::memory_order_relaxed);
      if (ticket >= limit && round) *done = 0;
    }
    return;
  }
  if (threadIdx.x >= 32) return;
  int candidate = round;
  if constexpr (GeneralK) {
    const int lane = threadIdx.x;
    // Each convergence round is written once. Include our own round directly;
    // another member's stale atomic snapshot only permits additional work.
    if (lane == member % 32)
      DeviceInt(first_rounds[member]).store(round, cuda::memory_order_relaxed);
    int value[kMemberSlots];
    for (int slot = 0; slot < kMemberSlots; ++slot) {
      const int m = lane + 32 * slot;
      value[slot] = m == member ? round : m < members
          ? min(budget, DeviceInt(first_rounds[m]).load(cuda::memory_order_relaxed))
          : budget;
    }
    candidate = ensemble_gpu_detail::warp_cutoff_round<true>(value, limit, budget);
  }
  if (!threadIdx.x) DeviceInt(*bound).fetch_min(candidate, cuda::memory_order_relaxed);
}
// Paths freeze at first convergence; stale
// bounds permit extra work alone.
// Clustered: one batch-one member on a thread-block cluster (horizontal
// min-sum, floating or integer), its blocks sharing the member's lanes; only
// rank 0's thread 0 writes the member's metadata and publishes its bound, and
// every break decision is the cluster's one value.
// EveryLayer: the member tests after every wave (every_layer_round), its words
// in the launch's dynamic shared memory; a member stopping inside round r
// still converged in round r, so the bound and the cutoff are unchanged.
// Arrival: `first_rounds` holds the launch's arrival counters, a shot's being
// its members' convergences so far (publish_member_bound).
// AllMembers (correction_limit == member_count, either cutoff, RoundBoundary):
// no cutoff can fall below a running member's round, so the member reads no
// bound and publishes none, and runs to its own first proof or its budget;
// `stopped` and `first_rounds` are unread. A member-scope join after the SECS
// hook orders its posterior reads before the next round's first wave.
// CodeBits: a code-plane instance's store, 16 or 8: its round alone is compiled
// (bp_round's integer dispatch, on the format the launch names), a vertical one
// only where the cohort has vertical members (IntegerWindow).
template<class T, bool GeneralK, bool ExportTerminal = false, bool Clustered = false, bool EveryLayer = false,
         bool VWindow = false, bool IntegerWindow = false, bool HWindow = false,
         bool Arrival = false, bool Secs = false, bool AllMembers = false, bool Paired = false,
         int CodeBits = 0>
__device__ __forceinline__ void member_loop_body(size_t path, size_t slot,
    const gpu::BpDevicePlan<T>* plans, const int* axes, int members,
    int limit, const uint8_t* syndromes, MemberWorkspace<T> workspace,
    uint8_t* done, int* rounds, int* stopped, int* first_rounds,
    T* terminal_posterior = nullptr, uint8_t* terminal_hard = nullptr,
    int failure_members = 2, bool fold = false) {
  static_assert(!VWindow || (std::is_same_v<T,float> && !Clustered && !EveryLayer));
  static_assert(!Clustered || !ExportTerminal);
  static_assert(!EveryLayer || !Clustered);
  static_assert(!IntegerWindow || (!VWindow && !EveryLayer && !Clustered));
  static_assert(!HWindow || (VWindow && !GeneralK));
  static_assert(!AllMembers || (GeneralK && !Arrival && !EveryLayer));
  static_assert(!CodeBits || (std::is_same_v<T, float> && !EveryLayer && !VWindow && !HWindow));
  using Code = std::conditional_t<CodeBits == 8, std::int8_t, std::int16_t>;
  int rank, blocks;
  gpu::bp_cluster_shape<Clustered>(rank, blocks);
  const size_t shot = path / members;
  const int member = path % members;
  const int lane = rank * int(blockDim.x) + int(threadIdx.x), width = blocks * int(blockDim.x);
  __shared__ int next_bound;
  const auto p = plans[member];
  auto state = workspace.state(slot, p, axes[member]);
  const auto* target = p.m ? syndromes + shot * p.m : syndromes;
  // The launch's dynamic shared memory holds EveryLayer's parity words, or a
  // vertical member's rescan queue and, staged, a floating member's row
  // summaries (built there by the initialisation, never copied back: no route
  // publishes them). An independent member, and an arrival cluster through
  // rank 0's slots, re-reads its shot's bound at every wave join; the counters
  // are zeroed before the initialisation's barriers. A complete-round cluster
  // reads it once a round (member_bound): a round past the cutoff changes no
  // published byte, and every block reading rank 0's slot at every join costs
  // a batch-one call more than the partial round it saves. The queue always
  // points at the shared base (one shared-address register); capacity 0 uses
  // none.
  extern __shared__ __align__(16) unsigned char member_shared[];
  __shared__ int seen[2];
  gpu::BpWaveContext context{};
  if constexpr (!AllMembers && (!Clustered || Arrival)) {
    context.bound = stopped + shot;
    context.seen = seen;
    if constexpr (Clustered) context.seen = gpu::shot_cluster().map_shared_rank(seen, 0);
  }
  if constexpr (!EveryLayer && !Clustered) {
    context.rows = reinterpret_cast<int*>(member_shared);
    if (axes[member]) context.capacity = workspace.queue;
    context.counts = context.rows + context.capacity;
    if (lane < 3 && context.capacity) context.counts[lane] = 0;
    if (workspace.staged && axes[member] && !p.message_bits)
      state.row_summaries = reinterpret_cast<bp::RowSummary<T>*>(member_shared + gpu::bp_queue_bytes(workspace.queue));
  } else {
    // Horizontal members only (MemberWorkspace::state's axis-0 rule, known
    // here at compile time): no b2c and no row caches to build.
    state.b2c = nullptr;
    state.quantized_b2c = nullptr;
    state.quantized_b2c_i8 = nullptr;
    state.row_summaries = nullptr;
    state.quantized_row_summaries = nullptr;
    state.quantized_row_summaries_i8 = nullptr;
  }
  const bool any = initialize_member<T, Clustered>(p, state, target, lane, width);
  [[maybe_unused]] bool fused = false;
  [[maybe_unused]] unsigned* words = nullptr;
  if constexpr (EveryLayer) {
    words = reinterpret_cast<unsigned*>(member_shared);
    fused = every_layer_fused(p, width);
    if (any) every_layer_start(p, state, target, fused, words, lane, width);
  }
  bool published = false, converged = !any;
  if (!lane) {
    done[path] = !any;
    rounds[path] = 0;
  }
  if constexpr (!AllMembers)
    if (!any && !rank) publish_member_bound<GeneralK, Arrival>(stopped + shot,
        Arrival ? first_rounds + shot : first_rounds ? first_rounds + shot * members : nullptr,
        members, member, 0, limit, p.budget);
  int bound = 0;
  if constexpr (!AllMembers) bound = member_bound<Clustered>(stopped + shot, next_bound, rank);
  for (int round = 1; round <= p.budget; ++round) {
    if (converged || (!AllMembers && round > bound)) break; // Include the entire bound round.
    {
      const bool last = round == p.budget;
      context.round = round;
      bool failed;
      if constexpr (EveryLayer)
        failed = every_layer_round<T, Arrival>(p, state, target, fused, words, lane, width, round == 1, &context);
      else failed = update_member<T,Clustered,VWindow,IntegerWindow,HWindow,Paired && !CodeBits,Paired && CodeBits>(
          p, state, target, axes[member], round == 1, last, lane, width, &context, fold);
      // Left at a wave join, beyond its shot's bound: nothing to record, and the
      // normal exit below (no admitted member reads what it leaves).
      if (context.left) break;
      if constexpr (Secs || !secs_twin_shape<T, GeneralK, ExportTerminal, Clustered, EveryLayer,
                                             VWindow, IntegerWindow, HWindow, Arrival>())
        if (failed && round == ensemble_detail::secs_round(p.budget) && (Secs || workspace.secs)) [[unlikely]] {
          secs_accumulate<T, EveryLayer || VWindow, IntegerWindow>(p, state, workspace.secs + shot * size_t(p.n),
                                                                   lane, width);
          if constexpr (AllMembers) gpu::bp_barrier(width);
        }
      // The round-minimum planes (workspace.history; core/llr_history.hpp): failure
      // members 0 and 1 fold every completed round's posterior, the first round
      // copying, history_min after it. Only a failed shot's join reads them, in
      // place of the members' final rows, and a failed shot's members run every
      // round. The fold reads what the round's last join published; the next
      // round's writes stay behind the round's bound join or, without one (the
      // all-member entries), the fold's own.
      // An integer store's cohort runs the code-plane instances: their fold follows
      // the round's bound, below.
      if constexpr (!CodeBits && !IntegerWindow)
        if (workspace.history && member < 2) [[unlikely]] {
          // Four bits a lane a step, every load issued before any store (a plane's
          // bits are distinct, so one round trip serves four of them), where the
          // registers allow: float member loops. Refill and double instances,
          // which that would cost a residency step, fold a bit at a time.
          constexpr int kStep = std::is_same_v<T, float> && !ExportTerminal ? 4 : 1;
          T* const plane = workspace.history + (shot * 2 + size_t(member)) * size_t(p.n);
          const bool first = round == 1;
          #pragma unroll 1
          for (int c = lane; c < p.n; c += kStep * width) {
            T held[kStep], now[kStep];
            #pragma unroll
            for (int i = 0; i < kStep; ++i)
              if (c + i * width < p.n) {
                now[i] = state.posterior[c + i * width];
                held[i] = first ? now[i] : plane[c + i * width];
              }
            #pragma unroll
            for (int i = 0; i < kStep; ++i)
              if (c + i * width < p.n) plane[c + i * width] = first ? now[i] : history_min(held[i], now[i]);
          }
          if constexpr (AllMembers) gpu::bp_barrier(width);
        }
      published |= last;
      converged = !failed;
      if (!lane) {
        done[path] = !failed;
        rounds[path] = round;
      }
      if constexpr (!AllMembers)
        if (!failed && !rank) publish_member_bound<GeneralK, Arrival>(stopped + shot,
            Arrival ? first_rounds + shot : first_rounds ? first_rounds + shot * members : nullptr,
            members, member, round, limit, p.budget, done + path);
    }
    if constexpr (!AllMembers) bound = member_bound<Clustered>(stopped + shot, next_bound, rank);
    // A code plane's fold, off a proved member's and a decided shot's path: only a
    // failed shot's failure members read it, and they run every round. The fold's
    // join keeps the next round's writes behind its reads.
    if constexpr (CodeBits)
      if (member < 2 && !converged && (AllMembers || round == p.budget || round + 1 <= bound)) [[unlikely]] {
        const Code* codes;
        if constexpr (CodeBits == 8) codes = state.quantized_posterior_i8; else codes = state.quantized_posterior;
        fold_code_plane(code_plane<Code>(workspace.history, shot, member, p.n), codes, round == 1, p.n, lane, width);
        gpu::bp_barrier(width);
      }
  }
  // Whichever of convergence, the shot's stop and the budget ended this loop,
  // the member leaves it exactly once; the final budgeted iteration already published.
  // A fused EveryLayer member publishes its strict hard bits here, once.
  if constexpr (EveryLayer)
    if (fused && any) {
      for (int c = lane; c < p.n; c += width) state.hard[c] = bp::negative_sign(state.posterior[c]);
      __syncthreads();
    }
  // A failure member that ran its budget unproved hands over its plane: the one
  // dequantisation, in place of the row its last iteration published, or into its
  // plane row (workspace.plane_rows) beside that row. Its lanes wrote the plane
  // and that row, so the join's read of the row needs no barrier here.
  if constexpr (CodeBits)
    if (member < 2 && published && !converged)
      publish_code_plane(code_plane<Code>(workspace.history, shot, member, p.n),
                         workspace.plane_rows ? workspace.plane_rows + (shot * 2 + size_t(member)) * size_t(p.n)
                                              : state.posterior,
                         p.dequant_step, p.n, lane, width);
  if constexpr (ExportTerminal) {
    // The joined finaliser reads a converged candidate for scoring/selection.
    // If none is admitted, only the configured failure members supply LLRs
    // and only member 0 supplies the hard fallback. Never export dead upper-member rows. A
    // speculative convergence past the eventual cutoff is conservatively
    // exported: another CTA can still lower that cutoff after this task ends.
    const bool candidate = converged;
    const bool needs_posterior = candidate || member < failure_members;
    const bool needs_hard = candidate || member == 0;
    // An integer member not published at its budget round dequantises straight
    // into its terminal row (the one multiply publish_member_posterior makes);
    // nothing reads its state.posterior after this export.
    const bool direct = needs_posterior && !published && p.message_bits;
    if (direct) gpu::bp_fixed_export_posterior(p, state, terminal_posterior + path * p.n, lane, width);
    for (int bit = threadIdx.x; bit < p.n; bit += blockDim.x) {
      if (needs_posterior && !direct) terminal_posterior[path * p.n + bit] = state.posterior[bit];
      if (needs_hard) terminal_hard[path * p.n + bit] = state.hard[bit];
    }
  } else if (!published) publish_member_posterior(p, state, lane, width);
  gpu::bp_shot_leave<Clustered>();
}
// Secs (every entry below): the twin that takes the members' SECS deficits,
// instantiated for the secs_twin_shape() shapes only.
// Paired (this entry and the arrival entry): the one-shot instance of an f32
// horizontal floating cohort, its narrow waves run paired (update_member).
//
// The member loop. Inside a block there are three joins: the end of a wave, the
// vote on the round's mismatches and the broadcast of the bound; in a cluster
// (member_cluster_kernel) they span the cluster. Members share only a relaxed
// atomic bound of device scope. A stale bound costs extra work and never
// excludes a candidate that was in time.
//
// Every member re-reads its shot's bound at each wave join and leaves a round
// beyond it (gpu::BpWaveContext). The exceptions are complete-round clusters
// and complete-round EveryLayer members, which read it once a round, and
// members of an all-member entry, which never do.
//
// - A one-shot call of an f32 horizontal cohort runs the Paired instances: the
//   heaviest rows of a narrow wave get a pair of warps and a named barrier each
//   (gpu::bp_horizontal_paired_wave).
// - A vertical member above the rescan-queue gate queues its rescans in the
//   launch's dynamic shared memory; a floating one keeps its row summaries
//   after the queue.
// - With convergence_check = EveryLayer the test runs after every wave. The
//   check-parity words are in dynamic shared memory, and a vote follows each
//   wave's join.
template<class T, bool GeneralK = false,
         bool EveryLayer = false, bool VWindow = false, bool IntegerWindow = false, bool HWindow = false,
         bool Secs = false, bool Paired = false>
__global__ void member_loop_kernel(
    const gpu::BpDevicePlan<T>* plans, const int* axes, int members, int shots,
    int limit, const uint8_t* syndromes, MemberWorkspace<T> workspace,
    uint8_t* done, int* rounds, int* stopped, int* first_rounds, bool fold = false) {
  static_assert(!Paired || (std::is_same_v<T, float> && !EveryLayer && !VWindow && !IntegerWindow));
  const size_t path = blockIdx.x;
  member_loop_body<T,GeneralK,false,false,EveryLayer,VWindow,IntegerWindow,HWindow,false,Secs,false,Paired>(
      path, path, plans, axes, members, limit, syndromes, workspace, done, rounds, stopped, first_rounds, nullptr,
      nullptr, 2, fold);
}
// The arrival entries (member_cutoff = arrival): the loop, cluster, refill,
// slot and word entries' twins, on the same bodies, `first_rounds` carrying the
// launch's arrival counters. The complete-round entries stay as they are.
template<class T, bool GeneralK, bool EveryLayer, bool VWindow, bool IntegerWindow,
         bool HWindow, bool Secs = false, bool Paired = false>
__global__ void member_loop_arrival_kernel(
    const gpu::BpDevicePlan<T>* plans, const int* axes, int members, int shots,
    int limit, const uint8_t* syndromes, MemberWorkspace<T> workspace,
    uint8_t* done, int* rounds, int* stopped, int* arrivals, bool fold = false) {
  static_assert(!Paired || (std::is_same_v<T, float> && !EveryLayer && !VWindow && !IntegerWindow));
  const size_t path = blockIdx.x;
  member_loop_body<T,GeneralK,false,false,EveryLayer,VWindow,IntegerWindow,HWindow,true,Secs,false,Paired>(
      path, path, plans, axes, members, limit, syndromes, workspace, done, rounds, stopped, arrivals, nullptr,
      nullptr, 2, fold);
}
// One batch-one member a thread-block cluster (launched with cluster dims):
// cluster c holds path c.
template<class T, bool GeneralK, bool Secs = false, int CodeBits = 0>
__global__ void member_cluster_kernel(
    const gpu::BpDevicePlan<T>* plans, const int* axes, int members,
    int limit, const uint8_t* syndromes, MemberWorkspace<T> workspace,
    uint8_t* done, int* rounds, int* stopped, int* first_rounds) {
  int rank, blocks;
  gpu::bp_cluster_shape<true>(rank, blocks);
  const size_t path = blockIdx.x / unsigned(blocks);
  member_loop_body<T,GeneralK,false,true,false,false,false,false,false,Secs,false,false,CodeBits>(path, path,
      plans, axes, members, limit, syndromes, workspace, done, rounds, stopped, first_rounds);
}
template<class T, bool GeneralK, bool Secs = false, int CodeBits = 0>
__global__ void member_cluster_arrival_kernel(
    const gpu::BpDevicePlan<T>* plans, const int* axes, int members,
    int limit, const uint8_t* syndromes, MemberWorkspace<T> workspace,
    uint8_t* done, int* rounds, int* stopped, int* arrivals) {
  int rank, blocks;
  gpu::bp_cluster_shape<true>(rank, blocks);
  const size_t path = blockIdx.x / unsigned(blocks);
  member_loop_body<T,GeneralK,false,true,false,false,false,false,true,Secs,false,false,CodeBits>(path, path,
      plans, axes, members, limit, syndromes, workspace, done, rounds, stopped, arrivals);
}
// Independent member tasks never wait for another CTA. A slot is reusable
// after its immutable terminal hard/LLR state and original-path metadata are
// published; the separate finaliser is the global join and canonical selector.
// VWindow: the native-f32 column-window instance; HWindow its
// mixed-axis form. Arrival: the arrival cutoff's tasks, whose `first_rounds`
// are the shots' arrivals. AllMembers: the all-member tasks (member_loop_body).
template<class T, bool GeneralK, bool EveryLayer = false,
         bool IntegerWindow = false, bool VWindow = false, bool HWindow = false,
         bool Secs = false, bool Arrival = false, bool AllMembers = false, int CodeBits = 0>
__device__ __forceinline__ void member_refill_tasks(
    const gpu::BpDevicePlan<T>* plans, const int* axes, int members, int shots,
    int limit, const uint8_t* syndromes, MemberWorkspace<T> workspace,
    uint8_t* done, int* rounds, int* stopped, int* first_rounds,
    T* terminal_posterior, uint8_t* terminal_hard, unsigned long long* cursor,
    int failure_members, bool fold) {
  __shared__ unsigned long long next;
  const size_t jobs = size_t(shots) * size_t(members);
  for (size_t task = blockIdx.x; task < jobs; task = size_t(next)) {
    member_loop_body<T,GeneralK,true,false,EveryLayer,VWindow,IntegerWindow,HWindow,Arrival,Secs,AllMembers,
                     false,CodeBits>(
      task, blockIdx.x, plans, axes, members, limit, syndromes, workspace, done, rounds, stopped, first_rounds,
      terminal_posterior, terminal_hard, failure_members, fold);
    __syncthreads();
    if (!threadIdx.x) next = gridDim.x + atomicAdd(cursor, 1ULL);
    __syncthreads();
  }
}
// Refill: persistent blocks claim paths in shot-major order and export the
// terminal rows (candidates and the configured failure members) before they
// reuse a slot. No block waits for another. The grid is the host's group count,
// at most k x S under the L2 cap. A native-f32 window cohort's instance takes
// the vertical column window, as the loop's does.
template<class T, bool GeneralK, bool EveryLayer = false,
         bool IntegerWindow = false, bool VWindow = false, bool HWindow = false,
         bool Secs = false>
__global__ void member_refill_kernel(
    const gpu::BpDevicePlan<T>* plans, const int* axes, int members, int shots,
    int limit, const uint8_t* syndromes, MemberWorkspace<T> workspace,
    uint8_t* done, int* rounds, int* stopped, int* first_rounds,
    T* terminal_posterior, uint8_t* terminal_hard, unsigned long long* cursor,
    int failure_members, bool fold = false) {
  member_refill_tasks<T,GeneralK,EveryLayer,IntegerWindow,VWindow,HWindow,Secs>(
      plans, axes, members, shots, limit, syndromes, workspace, done, rounds, stopped, first_rounds,
      terminal_posterior, terminal_hard, cursor, failure_members, fold);
}
// The SECS-row twin of the native-f32 vertical-window refill at K = 1 (its only
// form), held to the canonical entry's 128 registers: the uncapped twin takes
// more than 128 on some targets,
// where at 256 threads a multiprocessor then holds one of the two groups the
// launch is sized for (the canonical entry's occupancy), halving the members
// in flight. Both entries run one task loop (member_refill_tasks); the
// canonical entry's code is unchanged by it.
inline constexpr int kWindowSecsRegisters = 128;
template<class T>
__global__ void __maxnreg__(kWindowSecsRegisters) member_refill_window_secs_kernel(
    const gpu::BpDevicePlan<T>* plans, const int* axes, int members, int shots,
    int limit, const uint8_t* syndromes, MemberWorkspace<T> workspace,
    uint8_t* done, int* rounds, int* stopped, int* first_rounds,
    T* terminal_posterior, uint8_t* terminal_hard, unsigned long long* cursor,
    int failure_members) {
  member_refill_tasks<T,false,false,false,true,false,true>(
      plans, axes, members, shots, limit, syndromes, workspace, done, rounds, stopped, first_rounds,
      terminal_posterior, terminal_hard, cursor, failure_members, false);
}
template<class T, bool GeneralK, bool EveryLayer, bool IntegerWindow, bool VWindow, bool HWindow,
         bool Secs = false>
__global__ void member_refill_arrival_kernel(
    const gpu::BpDevicePlan<T>* plans, const int* axes, int members, int shots,
    int limit, const uint8_t* syndromes, MemberWorkspace<T> workspace,
    uint8_t* done, int* rounds, int* stopped, int* arrivals,
    T* terminal_posterior, uint8_t* terminal_hard, unsigned long long* cursor,
    int failure_members, bool fold = false) {
  member_refill_tasks<T,GeneralK,EveryLayer,IntegerWindow,VWindow,HWindow,Secs,true>(
      plans, axes, members, shots, limit, syndromes, workspace, done, rounds, stopped, arrivals,
      terminal_posterior, terminal_hard, cursor, failure_members, fold);
}
// The all-member entries (correction_limit == member_count, under either
// cutoff, RoundBoundary): the loop, cluster and refill entries' twins on the same bodies,
// whose members read no bound, take no ticket and publish no round (each
// runs to its own first proof or its budget, the rows both cutoffs leave at
// K = M), so they take no bound or counter arrays. The joined finaliser's
// general-K instance recomputes the cutoff and admits every prover. The
// cutoffs' entries stay as they are; the shot slots and words, the per-shot
// publication twins and EveryLayer members keep them at K = M.
template<class T, bool VWindow, bool IntegerWindow, bool Secs = false>
__global__ void member_loop_all_kernel(
    const gpu::BpDevicePlan<T>* plans, const int* axes, int members, const uint8_t* syndromes,
    MemberWorkspace<T> workspace, uint8_t* done, int* rounds, bool fold = false) {
  const size_t path = blockIdx.x;
  member_loop_body<T,true,false,false,false,VWindow,IntegerWindow,false,false,Secs,true>(
      path, path, plans, axes, members, members, syndromes, workspace, done, rounds, nullptr, nullptr, nullptr,
      nullptr, 2, fold);
}
template<class T, bool Secs = false, int CodeBits = 0>
__global__ void member_cluster_all_kernel(
    const gpu::BpDevicePlan<T>* plans, const int* axes, int members, const uint8_t* syndromes,
    MemberWorkspace<T> workspace, uint8_t* done, int* rounds) {
  int rank, blocks;
  gpu::bp_cluster_shape<true>(rank, blocks);
  const size_t path = blockIdx.x / unsigned(blocks);
  member_loop_body<T,true,false,true,false,false,false,false,false,Secs,true,false,CodeBits>(path, path,
      plans, axes, members, members, syndromes, workspace, done, rounds, nullptr, nullptr);
}
template<class T, bool IntegerWindow, bool VWindow, bool Secs = false>
__global__ void member_refill_all_kernel(
    const gpu::BpDevicePlan<T>* plans, const int* axes, int members, int shots, const uint8_t* syndromes,
    MemberWorkspace<T> workspace, uint8_t* done, int* rounds, T* terminal_posterior, uint8_t* terminal_hard,
    unsigned long long* cursor, int failure_members, bool fold = false) {
  member_refill_tasks<T,true,false,IntegerWindow,VWindow,false,Secs,false,true>(
      plans, axes, members, shots, members, syndromes, workspace, done, rounds, nullptr, nullptr,
      terminal_posterior, terminal_hard, cursor, failure_members, fold);
}
// The code-plane entries (an integer store under llr_history = round_minimum): the
// loop and refill entries' twins, the integer default route: the same bodies, the
// same rounds and SECS rule (Secs as the entries above), and the plane fold, per
// store (CodeBits). They take no launch bound either, so a twin compiles as its
// plain entry does; the entries above keep their own code. Two integer-window shapes
// are bounded to the 512-thread member block instead (member_*_window_code_kernel):
// unbounded they pass 128 registers where the plain entries hold them.
template<class T, bool GeneralK, bool IntegerWindow, int CodeBits, bool Secs = false>
__global__ void member_loop_code_kernel(
    const gpu::BpDevicePlan<T>* plans, const int* axes, int members, int shots,
    int limit, const uint8_t* syndromes, MemberWorkspace<T> workspace,
    uint8_t* done, int* rounds, int* stopped, int* first_rounds, bool fold = false) {
  const size_t path = blockIdx.x;
  member_loop_body<T,GeneralK,false,false,false,false,IntegerWindow,false,false,Secs,false,false,CodeBits>(
      path, path, plans, axes, members, limit, syndromes, workspace, done, rounds, stopped, first_rounds, nullptr,
      nullptr, 2, fold);
}
template<class T, bool GeneralK, bool IntegerWindow, int CodeBits, bool Secs = false>
__global__ void member_loop_arrival_code_kernel(
    const gpu::BpDevicePlan<T>* plans, const int* axes, int members, int shots,
    int limit, const uint8_t* syndromes, MemberWorkspace<T> workspace,
    uint8_t* done, int* rounds, int* stopped, int* arrivals, bool fold = false) {
  const size_t path = blockIdx.x;
  member_loop_body<T,GeneralK,false,false,false,false,IntegerWindow,false,true,Secs,false,false,CodeBits>(
      path, path, plans, axes, members, limit, syndromes, workspace, done, rounds, stopped, arrivals, nullptr,
      nullptr, 2, fold);
}
template<class T, bool IntegerWindow, int CodeBits, bool Secs = false>
__global__ void member_loop_all_code_kernel(
    const gpu::BpDevicePlan<T>* plans, const int* axes, int members, const uint8_t* syndromes,
    MemberWorkspace<T> workspace, uint8_t* done, int* rounds, bool fold = false) {
  const size_t path = blockIdx.x;
  member_loop_body<T,true,false,false,false,false,IntegerWindow,false,false,Secs,true,false,CodeBits>(
      path, path, plans, axes, members, members, syndromes, workspace, done, rounds, nullptr, nullptr, nullptr,
      nullptr, 2, fold);
}
template<class T, bool GeneralK, bool IntegerWindow, int CodeBits, bool Secs = false>
__global__ void member_refill_code_kernel(
    const gpu::BpDevicePlan<T>* plans, const int* axes, int members, int shots,
    int limit, const uint8_t* syndromes, MemberWorkspace<T> workspace,
    uint8_t* done, int* rounds, int* stopped, int* first_rounds,
    T* terminal_posterior, uint8_t* terminal_hard, unsigned long long* cursor,
    int failure_members, bool fold = false) {
  member_refill_tasks<T,GeneralK,false,IntegerWindow,false,false,Secs,false,false,CodeBits>(
      plans, axes, members, shots, limit, syndromes, workspace, done, rounds, stopped, first_rounds,
      terminal_posterior, terminal_hard, cursor, failure_members, fold);
}
template<class T, bool GeneralK, bool IntegerWindow, int CodeBits, bool Secs = false>
__global__ void member_refill_arrival_code_kernel(
    const gpu::BpDevicePlan<T>* plans, const int* axes, int members, int shots,
    int limit, const uint8_t* syndromes, MemberWorkspace<T> workspace,
    uint8_t* done, int* rounds, int* stopped, int* arrivals,
    T* terminal_posterior, uint8_t* terminal_hard, unsigned long long* cursor,
    int failure_members, bool fold = false) {
  member_refill_tasks<T,GeneralK,false,IntegerWindow,false,false,Secs,true,false,CodeBits>(
      plans, axes, members, shots, limit, syndromes, workspace, done, rounds, stopped, arrivals,
      terminal_posterior, terminal_hard, cursor, failure_members, fold);
}
template<class T, bool IntegerWindow, int CodeBits, bool Secs = false>
__global__ void member_refill_all_code_kernel(
    const gpu::BpDevicePlan<T>* plans, const int* axes, int members, int shots, const uint8_t* syndromes,
    MemberWorkspace<T> workspace, uint8_t* done, int* rounds, T* terminal_posterior, uint8_t* terminal_hard,
    unsigned long long* cursor, int failure_members, bool fold = false) {
  member_refill_tasks<T,true,false,IntegerWindow,false,false,Secs,false,true,CodeBits>(
      plans, axes, members, shots, members, syndromes, workspace, done, rounds, nullptr, nullptr,
      terminal_posterior, terminal_hard, cursor, failure_members, fold);
}
// The paired one-shot twins of a horizontal integer store: the entries above with the
// integer rounds' narrow waves paired. A SECS-row K >= 2 launch has none: it would
// pass the 512-thread block's 128 registers.
template<class T, bool GeneralK, int CodeBits>
__global__ void member_loop_paired_code_kernel(
    const gpu::BpDevicePlan<T>* plans, const int* axes, int members, int shots,
    int limit, const uint8_t* syndromes, MemberWorkspace<T> workspace,
    uint8_t* done, int* rounds, int* stopped, int* first_rounds, bool fold = false) {
  const size_t path = blockIdx.x;
  member_loop_body<T,GeneralK,false,false,false,false,false,false,false,false,false,true,CodeBits>(
      path, path, plans, axes, members, limit, syndromes, workspace, done, rounds, stopped, first_rounds, nullptr,
      nullptr, 2, fold);
}
template<class T, bool GeneralK, int CodeBits, bool Secs = false>
__global__ void member_loop_arrival_paired_code_kernel(
    const gpu::BpDevicePlan<T>* plans, const int* axes, int members, int shots,
    int limit, const uint8_t* syndromes, MemberWorkspace<T> workspace,
    uint8_t* done, int* rounds, int* stopped, int* arrivals, bool fold = false) {
  const size_t path = blockIdx.x;
  member_loop_body<T,GeneralK,false,false,false,false,false,false,true,Secs,false,true,CodeBits>(
      path, path, plans, axes, members, limit, syndromes, workspace, done, rounds, stopped, arrivals, nullptr,
      nullptr, 2, fold);
}
template<class T, int CodeBits>
__global__ void __launch_bounds__(512) member_loop_window_code_kernel(
    const gpu::BpDevicePlan<T>* plans, const int* axes, int members, int shots,
    int limit, const uint8_t* syndromes, MemberWorkspace<T> workspace,
    uint8_t* done, int* rounds, int* stopped, int* first_rounds, bool fold = false) {
  const size_t path = blockIdx.x;
  member_loop_body<T,true,false,false,false,false,true,false,false,true,false,false,CodeBits>(
      path, path, plans, axes, members, limit, syndromes, workspace, done, rounds, stopped, first_rounds, nullptr,
      nullptr, 2, fold);
}
template<class T, int CodeBits>
__global__ void __launch_bounds__(512) member_refill_all_window_code_kernel(
    const gpu::BpDevicePlan<T>* plans, const int* axes, int members, int shots, const uint8_t* syndromes,
    MemberWorkspace<T> workspace, uint8_t* done, int* rounds, T* terminal_posterior, uint8_t* terminal_hard,
    unsigned long long* cursor, int failure_members, bool fold = false) {
  member_refill_tasks<T,true,false,true,false,false,false,false,true,CodeBits>(
      plans, axes, members, shots, members, syndromes, workspace, done, rounds, nullptr, nullptr,
      terminal_posterior, terminal_hard, cursor, failure_members, fold);
}
// Shot slots: one integer vertical member a CTA (CTA b serves member
// b % members, so the host's grid is a multiple of the cohort), Slots of its
// shots at once. Each slot's posterior, b2c and hard bytes interleave at
// x * Slots + slot in the CTA's region of `pool` (hard bytes, then posterior
// and b2c codes); its row summaries interleave behind the rescan queue in
// dynamic shared memory (bp_integer_vertical_slot_round). At every round
// boundary a slot independently retires (converged, its budget, or its
// shot's bound below the next round) exports its terminal rows under member
// refill's rule (a candidate, a failure member's posterior, member 0's hard
// bits), and claims its member's next shot from the member's cursor. A claim
// writes fresh done/rounds; a zero target publishes round 0 under the
// shortcut (zero hard bits) without a round; a convergence publishes the
// slot's own shot bound from the whole first warp. Every slot's posterior and hard bytes hold prior codes before
// the first round, so the check's word loads read only defined bytes; a slot
// exports before it is reinitialised. The queue's clock runs across rounds.
// Words: the shot words form, one horizontal member's four shots a lane of every
// posterior, c2b and hard word (bp_i8_horizontal_word_round, or its int16 twin,
// whose hard bytes are padded to an even column count: the words behind them are
// eight bytes). Its
// region holds c2b where the vertical form holds b2c; its only shared memory
// is the syndrome table, m words whose byte j is slot j's target bit, written
// at each started claim. A started claim zeroes its c2b bytes, the old
// messages the scalar round's first round reads, so every byte lane keeps its
// own first round; the cold initialisation zeroes every c2b byte and the table.
// CodeHistory: failure members 0 and 1's slots fold into their shots' code planes
// in `planes` after every completed round, and a slot that leaves unproved
// exports its plane; the code planes are the member loops' (code_plane).
template<class T, bool GeneralK, int Slots, bool I8, bool Words = false, bool Arrival = false, bool CodeHistory = false>
__device__ __forceinline__ void member_slot_body(const gpu::BpDevicePlan<T>* plans, int members,
    int shots, int limit, const uint8_t* syndromes, int queue, uint8_t* done, int* rounds,
    int* stopped, int* first_rounds, T* terminal_posterior, uint8_t* terminal_hard,
    unsigned long long* cursors, uint8_t* pool, int failure_members, int* secs, void* planes = nullptr,
    T* plane_rows = nullptr) {
  using Code = std::conditional_t<I8, std::int8_t, std::int16_t>;
  using Word = std::conditional_t<Slots == 4, unsigned, unsigned short>;
  static_assert(sizeof(Word) == Slots);
  const int member = int(blockIdx.x) % members, slot = int(threadIdx.x) % Slots;
  const int lane = int(threadIdx.x) / Slots, lanes = int(blockDim.x) / Slots;
  const auto& p = plans[member];
  const Code* prior;
  if constexpr (I8) prior = p.quantized_prior_i8; else prior = p.quantized_prior;
  const int n = p.n, hard_n = Words && !I8 ? n + (n & 1) : n;
  uint8_t* hard = pool + size_t(blockIdx.x) * Slots * (size_t(hard_n) + (size_t(n) + size_t(p.e)) * sizeof(Code));
  Code* posterior = reinterpret_cast<Code*>(hard + Slots * hard_n);
  Code* b2c = posterior + Slots * n;
  extern __shared__ __align__(16) unsigned char member_shared[];
  gpu::BpWaveContext context{};
  context.rows = reinterpret_cast<int*>(member_shared);
  context.capacity = queue;
  context.counts = context.rows + queue;
  auto* summaries = reinterpret_cast<bp::RowSummary<Code>*>(member_shared + gpu::bp_queue_bytes(queue));
  [[maybe_unused]] auto* table = reinterpret_cast<unsigned*>(member_shared);
  gpu::BpDeviceState<T> state{};
  state.hard = hard;
  if constexpr (Words) {
    static_assert(Slots == 4);
    if constexpr (I8) { state.quantized_posterior_i8 = posterior; state.quantized_c2b_i8 = b2c; }
    else { state.quantized_posterior = posterior; state.quantized_c2b = b2c; }
  } else if constexpr (I8) {
    state.quantized_posterior_i8 = posterior; state.quantized_b2c_i8 = b2c;
    state.quantized_row_summaries_i8 = summaries;
  } else {
    state.quantized_posterior = posterior; state.quantized_b2c = b2c;
    state.quantized_row_summaries = summaries;
  }
  // A slot's shot (-1: none), its rounds, and its boundary flags; `vote` is the
  // claim's nonzero-target vote and the round's mismatch vote.
  __shared__ int shot[Slots], ran[Slots], leaving[Slots], claimed[Slots], start[Slots];
  __shared__ int candidate[Slots], zero[Slots], vote[Slots];
  if (threadIdx.x < Slots) {
    shot[slot] = -1; leaving[slot] = 1;
    claimed[slot] = start[slot] = candidate[slot] = zero[slot] = vote[slot] = 0;
  }
  if (!Words && threadIdx.x < 3) context.counts[threadIdx.x] = 0;
  for (int x = threadIdx.x; x < Slots * n; x += blockDim.x) {
    const Code value = prior[x / Slots];
    posterior[x] = value;
    hard[x] = value <= 0;
  }
  if constexpr (Words) {
    for (int x = threadIdx.x; x < Slots * p.e; x += blockDim.x) b2c[x] = 0;
    for (int r = threadIdx.x; r < p.m; r += blockDim.x) table[r] = 0;
  }
  __syncthreads();
  const int warp = int(threadIdx.x) / 32, warps = (int(blockDim.x) + 31) / 32, edge_lane = int(threadIdx.x) & 31;
  for (;;) {
    // The boundary: export, claim and initialise until every slot runs a shot
    // or has none left; round-0 paths cycle here without a round.
    for (;;) {
      if (leaving[slot] && shot[slot] >= 0) {
        const size_t row = (size_t(shot[slot]) * size_t(members) + size_t(member)) * size_t(n);
        bool from_plane = false;
        if constexpr (CodeHistory) from_plane = member < 2 && !candidate[slot] && ran[slot] > 0;
        // The plane goes over the member's row, or (plane_rows: the all-member row
        // reads the final rows) into its plane row beside it.
        if (from_plane) {
          if constexpr (CodeHistory)
            publish_code_plane(code_plane<Code>(planes, size_t(shot[slot]), member, n),
                               plane_rows ? plane_rows + (size_t(shot[slot]) * 2 + size_t(member)) * size_t(n)
                                          : terminal_posterior + row,
                               p.dequant_step, n, lane, lanes);
        }
        if ((!from_plane || plane_rows) && (candidate[slot] || member < failure_members))
          for (int c = lane; c < n; c += lanes)
            terminal_posterior[row + c] = T(posterior[c * Slots + slot]) * p.dequant_step;
        if (candidate[slot] || member == 0)
          for (int c = lane; c < n; c += lanes)
            terminal_hard[row + c] = zero[slot] ? 0 : hard[c * Slots + slot];
      }
      __syncthreads();
      if (threadIdx.x < Slots && leaving[slot]) {
        const unsigned long long next = atomicAdd(cursors + member, 1ULL);
        shot[slot] = next < (unsigned long long)shots ? int(next) : -1;
        claimed[slot] = shot[slot] >= 0;
        leaving[slot] = candidate[slot] = zero[slot] = vote[slot] = 0;
      }
      __syncthreads();
      bool any_claimed = false;
      for (int q = 0; q < Slots; ++q) any_claimed |= claimed[q] != 0;
      if (!any_claimed) break;
      if (claimed[slot]) {
        const uint8_t* target = syndromes + size_t(shot[slot]) * size_t(p.m);
        bool nonzero = false;
        for (int r = lane; r < p.m; r += lanes) nonzero |= target[r] != 0;
        if (nonzero) vote[slot] = 1;
        for (int c = lane; c < n; c += lanes) posterior[c * Slots + slot] = prior[c];
      }
      __syncthreads();
      if (threadIdx.x < Slots && claimed[slot]) {
        const size_t path = size_t(shot[slot]) * size_t(members) + size_t(member);
        const bool any = vote[slot] || !p.allow_zero_syndrome_shortcut;
        done[path] = !any;
        rounds[path] = 0;
        ran[slot] = 0;
        candidate[slot] = zero[slot] = !any;
        leaving[slot] = !any;
        start[slot] = !leaving[slot];
        claimed[slot] = vote[slot] = 0;
      }
      __syncthreads();
      for (int q = 0; q < Slots; ++q)
        if (zero[q]) publish_member_bound<GeneralK, Arrival>(stopped + shot[q], Arrival ? first_rounds + shot[q]
            : first_rounds ? first_rounds + size_t(shot[q]) * size_t(members) : nullptr,
            members, member, 0, limit, p.budget);
    }
    bool live = false;
    for (int q = 0; q < Slots; ++q) live |= shot[q] >= 0;
    if (!live) return;
    if constexpr (Words) {
      if (start[slot]) {
        for (int k = lane; k < p.e; k += lanes) b2c[size_t(k) * Slots + slot] = 0;
        const uint8_t* target = syndromes + size_t(shot[slot]) * size_t(p.m);
        for (int r = lane; r < p.m; r += lanes) reinterpret_cast<uint8_t*>(table)[r * Slots + slot] = target[r] != 0;
      }
      __syncthreads();
    } else {
      if (start[slot])
        for (int k = lane; k < p.e; k += lanes) b2c[size_t(k) * Slots + slot] = prior[p.csr_ind[k]];
      __syncthreads();
      for (int q = 0; q < Slots; ++q)
        if (start[q]) gpu::bp_build_summaries<Slots>(p, b2c, summaries, int(threadIdx.x), int(blockDim.x), q);
      __syncthreads();
    }
    if (threadIdx.x < Slots) start[slot] = 0;
    const bool active = shot[slot] >= 0;
    if constexpr (Words) {
      if constexpr (I8) gpu::bp_i8_horizontal_word_round<T>(p, state, table, int(blockDim.x));
      else gpu::bp_i16_horizontal_word_round<T>(p, state, table, int(blockDim.x));
    } else
      gpu::bp_integer_vertical_slot_round<T, I8, Slots>(p, state,
          syndromes + (active ? size_t(shot[slot]) * size_t(p.m) : 0), active, &context);
    // The check: a warp a row XORs the row's hard words, byte q slot q's parity.
    const auto* words = reinterpret_cast<const Word*>(hard);
    for (int r = warp; r < p.m; r += warps) {
      unsigned parity = 0;
      for (int k = p.csr_ptr[r] + edge_lane; k < p.csr_ptr[r + 1]; k += 32) parity ^= words[p.csr_ind[k]];
      parity = gpu::bp_warp_xor(parity);
      if (edge_lane < Slots && shot[edge_lane] >= 0 &&
          ((parity >> (8 * edge_lane)) & 1u) != unsigned(syndromes[size_t(shot[edge_lane]) * size_t(p.m) + r] != 0))
        vote[edge_lane] = 1;
    }
    __syncthreads();
    if (threadIdx.x < Slots && shot[slot] >= 0) {
      const size_t path = size_t(shot[slot]) * size_t(members) + size_t(member);
      ++ran[slot];
      done[path] = !vote[slot];
      rounds[path] = ran[slot];
      candidate[slot] = !vote[slot];
      vote[slot] = 0;
    }
    __syncthreads();
    if (secs)  // The SECS hook (secs_accumulate) for each slot at its round s
      for (int q = 0; q < Slots; ++q)
        if (shot[q] >= 0 && !candidate[q] && ran[q] == ensemble_detail::secs_round(p.budget))
          for (int c = threadIdx.x; c < n; c += blockDim.x)
            if (const int deficit = ensemble_detail::secs_deficit(ensemble_detail::secs_code_term(
                    posterior[c * Slots + q] - prior[c], p.fractional_bits)))
              atomicAdd(secs + size_t(shot[q]) * size_t(n) + c, deficit);
    if constexpr (CodeHistory)
      if (member < 2)
        for (int q = 0; q < Slots; ++q)
          if (shot[q] >= 0 && !candidate[q]) {
            Code* const plane = code_plane<Code>(planes, size_t(shot[q]), member, n);
            for (int c = threadIdx.x; c < n; c += blockDim.x) {
              const int now = posterior[c * Slots + q];
              plane[c] = Code(ran[q] == 1 ? now : min(now, int(plane[c])));
            }
          }
    for (int q = 0; q < Slots; ++q)
      if (shot[q] >= 0 && candidate[q]) publish_member_bound<GeneralK, Arrival>(stopped + shot[q], Arrival
          ? first_rounds + shot[q] : first_rounds ? first_rounds + size_t(shot[q]) * size_t(members) : nullptr,
          members, member, ran[q], limit, p.budget, done + size_t(shot[q]) * size_t(members) + size_t(member));
    if (threadIdx.x < Slots && shot[slot] >= 0)
      leaving[slot] = candidate[slot] || ran[slot] >= p.budget ||
          ran[slot] + 1 > DeviceInt(stopped[shot[slot]]).load(cuda::memory_order_relaxed);
    __syncthreads();
  }
}
// The shot-slot entry: Slots (4 or 2) shots of one member a CTA at the
// host's slot width, at most 128 threads for four slots and 256 for two.
template<class T, bool GeneralK, int Slots, bool CodeHistory = false>
__global__ __launch_bounds__(Slots == 4 ? 128 : 256, Slots == 4 ? 8 : 2) void member_slot_kernel(
    const gpu::BpDevicePlan<T>* plans, int members, int shots, int limit, const uint8_t* syndromes,
    int queue, uint8_t* done, int* rounds, int* stopped, int* first_rounds, T* terminal_posterior,
    uint8_t* terminal_hard, unsigned long long* cursors, uint8_t* pool, int failure_members, int* secs,
    void* planes = nullptr, T* plane_rows = nullptr) {
  if (plans[0].message_bits == 8)
    member_slot_body<T,GeneralK,Slots,true,false,false,CodeHistory>(plans, members, shots, limit, syndromes, queue,
        done, rounds, stopped, first_rounds, terminal_posterior, terminal_hard, cursors, pool, failure_members, secs,
        planes, plane_rows);
  else
    member_slot_body<T,GeneralK,Slots,false,false,false,CodeHistory>(plans, members, shots, limit, syndromes, queue,
        done, rounds, stopped, first_rounds, terminal_posterior, terminal_hard, cursors, pool, failure_members, secs,
        planes, plane_rows);
}
// The shot-word entry: four shots of one horizontal int8 or int16 member a CTA at
// the host's word width (64 to 256 threads).
template<class T, bool GeneralK, bool CodeHistory = false, bool I8 = true>
__global__ __launch_bounds__(256, 5) void member_word_kernel(
    const gpu::BpDevicePlan<T>* plans, int members, int shots, int limit, const uint8_t* syndromes,
    uint8_t* done, int* rounds, int* stopped, int* first_rounds, T* terminal_posterior,
    uint8_t* terminal_hard, unsigned long long* cursors, uint8_t* pool, int failure_members, int* secs,
    void* planes = nullptr, T* plane_rows = nullptr) {
  member_slot_body<T,GeneralK,4,I8,true,false,CodeHistory>(plans, members, shots, limit, syndromes, 0, done, rounds,
      stopped, first_rounds, terminal_posterior, terminal_hard, cursors, pool, failure_members, secs, planes, plane_rows);
}
template<class T, bool GeneralK, int Slots, bool CodeHistory = false>
__global__ __launch_bounds__(Slots == 4 ? 128 : 256, Slots == 4 ? 8 : 2) void member_slot_arrival_kernel(
    const gpu::BpDevicePlan<T>* plans, int members, int shots, int limit, const uint8_t* syndromes,
    int queue, uint8_t* done, int* rounds, int* stopped, int* arrivals, T* terminal_posterior,
    uint8_t* terminal_hard, unsigned long long* cursors, uint8_t* pool, int failure_members, int* secs,
    void* planes = nullptr, T* plane_rows = nullptr) {
  if (plans[0].message_bits == 8)
    member_slot_body<T,GeneralK,Slots,true,false,true,CodeHistory>(plans, members, shots, limit, syndromes, queue, done,
        rounds, stopped, arrivals, terminal_posterior, terminal_hard, cursors, pool, failure_members, secs, planes, plane_rows);
  else
    member_slot_body<T,GeneralK,Slots,false,false,true,CodeHistory>(plans, members, shots, limit, syndromes, queue, done,
        rounds, stopped, arrivals, terminal_posterior, terminal_hard, cursors, pool, failure_members, secs, planes, plane_rows);
}
template<class T, bool GeneralK, bool CodeHistory = false, bool I8 = true>
__global__ __launch_bounds__(256, 5) void member_word_arrival_kernel(
    const gpu::BpDevicePlan<T>* plans, int members, int shots, int limit, const uint8_t* syndromes,
    uint8_t* done, int* rounds, int* stopped, int* arrivals, T* terminal_posterior,
    uint8_t* terminal_hard, unsigned long long* cursors, uint8_t* pool, int failure_members, int* secs,
    void* planes = nullptr, T* plane_rows = nullptr) {
  member_slot_body<T,GeneralK,4,I8,true,true,CodeHistory>(plans, members, shots, limit, syndromes, 0, done, rounds,
      stopped, arrivals, terminal_posterior, terminal_hard, cursors, pool, failure_members, secs, planes, plane_rows);
}
