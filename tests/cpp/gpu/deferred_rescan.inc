// The row rescans that a vertical round queues, the bound that a member checks at the join of its waves, and the first read
// of a round's messages (run deferred-rescan). None moves a published byte: graphs of more than 32 edges a check, from which
// the queue runs, and sparser ones agree with the CPU. Included once in member_refill.cpp.

// `layers` layers of `rows` rows of adjacent columns, each layer shifted half a row.
PCM tiled_graph(int layers, int rows, int degree) {
  std::vector<std::vector<int>> out;
  for (int layer = 0; layer < layers; ++layer)
    for (int row = 0; row < rows; ++row) {
      out.emplace_back();
      for (int edge = 0; edge < degree; ++edge) out.back().push_back((row * degree + edge + layer * (degree / 2)) % (rows * degree));
      std::sort(out.back().begin(), out.back().end());
    }
  return pcm_from_rows(rows * degree, out);
}

// One shot and a batch on the member loop, and the batch on refill.
template <class T> void expect_routes(const Problem<T>& f, gpu::PipelineOptions<T> o, size_t batch, Tally& met, const std::string& tag) {
  const auto rows = rows_of(f, o, met);
  for (const auto& [refill, shots] : {std::pair{false, size_t(1)}, {false, batch}, {true, batch}}) {
    o.gpu.member_refill_slots = refill;
    auto owner = owner_of(f.h, f.prior, o);
    expect(owner.execution_info(shots).route == (refill ? kRefill : kLoop), tag + ": route");
    decode_rows(owner, f.targets, rows, shots, text(tag, " refill ", refill, " shots ", shots));
  }
}
// The direct decoder of one member, its messages in the shared memory of a block where they fit, and in global memory.
template <class T> void expect_direct(const Problem<T>& f, const SerialEnsembleMember& one, int bits, Tally& met, const std::string& tag) {
  auto o = recipe<T>({one}, 1, bits);
  const auto rows = rows_of(f, o, met);
  const bool fits = size_t(f.h.check_count) * 2 * (bits ? size_t(bits) / 8 : sizeof(T)) <= 48 * 1024;
  for (auto staging : {GpuBpStaging::Auto, GpuBpStaging::Global}) {
    o.gpu.bp_staging = staging;
    BpDecoderGpu<T> owner(f.h, f.prior, o.bp, o.gpu, one.order);
    expect_equal(std::string(owner.staging_info().mode), staging == GpuBpStaging::Auto && fits ? "rows" : "global", tag + ": staging");
    for (size_t shots : {1, 64}) decode_rows(owner, f.targets, rows, shots, text(tag, " direct, shots ", shots));
  }
}

// Every format, columns on both sides of nine edges, vertical members in layers and in random orders, whose waves a round
// take every residue mod 3 and with it every phase of the queue's clock, and members of both axes. `bounded` keeps the
// density of the rows on a smaller graph.
template <class T> void rescan_formats(bool bounded, Tally& met) {
  const size_t batch = bounded ? 8 : 64;
  struct Columns { int (*degree)(int); const char* name; };
  for (const Columns& columns : {Columns{few_edges, "short"}, {[](int) { return 10; }, "long"}, {[](int bit) { return bit % 3 ? 4 : 11; }, "short and long"}}) {
    const Problem<T> f(bounded ? degree_graph(240, 12, columns.degree) : degree_graph(600, 30, columns.degree));
    expect(f.h.edge_count > 32 * f.h.check_count, "rows that queue their rescans");
    const bool all = columns.degree == few_edges;
    for (int bits : stores<T>()) {
      if (bits == 16 && !all) continue;
      const auto tag = text("rescan, ", columns.name, " columns, bits ", bits);
      const auto two = layered(f.h, 2, kVertical);
      expect_direct(f, two.front(), bits, met, tag);
      expect_routes(f, recipe<T>(two, 1, bits), batch, met, tag);
      if (!all) continue;
      const auto random = SerialScheduleEnsemble<float>::generate_members(f.h, bounded ? 4 : 8, 69, {kVertical});
      for (const auto& one : random) met(text("a round of waves ", wave_sizes(f.h, one).size() % 3, " mod 3"));
      expect_routes(f, recipe<T>(random, 1, bits), batch, met, tag + " random orders");
      if (bits == 16 || std::is_same_v<T, double>) continue;
      auto mixed = recipe<T>(SerialScheduleEnsemble<float>::generate_members(f.h, 4, 70, {kHorizontal, kVertical, kHorizontal, kVertical}), 1, bits);
      mixed.llr_history = LlrHistoryMode::RoundMinimum;
      expect_routes(f, mixed, batch, met, tag + " mixed axes");
    }
  }
  const Problem<T> sparse(degree_graph(64, 40, nine_edges));
  expect(sparse.h.edge_count <= 32 * sparse.h.check_count, "rows that queue nothing");
  expect_direct(sparse, layered(sparse.h, 1, kVertical).front(), 0, met, "rescan, sparse rows");
}

// Pairs of checks that share 33 columns, one column of every pair a wave: a wave touches more rows than the shared memory
// of a block can queue.
void rescan_wide() {
  int shared = 0;
  require(cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0) == cudaSuccess && shared > 0, "the shared memory of a block");
  const int pairs = std::max(13000, shared / int(2 * sizeof(int)) + 1);
  std::vector<std::vector<int>> checks;
  for (int check = 0; check < 2 * pairs; ++check) std::iota(checks.emplace_back(33).begin(), checks.back().end(), 33 * (check / 2));
  const PCM h = pcm_from_rows(33 * pairs, checks);
  std::mt19937 rng(20261005);
  const auto prior = random_priors<float>(rng, h.bit_count, 40, -8, 16);
  Rows targets{error_syndrome(h, rng, 4000), error_syndrome(h, rng, 20000), Row(size_t(h.check_count))};
  for (auto& value : targets.back()) value = rng() % 4 == 0;
  Members members(2, {kVertical, {}});
  for (int k = 0; k < 33; ++k)
    for (int pair = 0; pair < pairs; ++pair) members[0].order.push_back(33 * pair + k), members[1].order.push_back(33 * pair + 32 - k);
  for (const auto& one : members) expect(wave_sizes(h, one) == std::vector<int>(33, pairs), "the widest waves");
  auto o = recipe<float>(members, 1, 0, 4);
  o.bp.max_iterations = 3;
  o.llr_history = LlrHistoryMode::RoundMinimum;
  auto one = o;
  one.members.resize(1);
  one.llr_history = LlrHistoryMode::Final;  // the direct decoder keeps no history
  BpDecoderGpu<float> direct(h, prior, o.bp, o.gpu, members.front().order);
  const auto single = cpu_rows(h, prior, one, targets), rows = cpu_rows(h, prior, o, targets);
  for (size_t shots : {1, 3}) decode_rows(direct, targets, single, shots, "the widest waves, direct");
  auto owner = owner_of(h, prior, o);
  expect(owner.execution_info(1).route == kLoop, "the widest waves: route");
  for (size_t t = 0; t < targets.size(); ++t) decode_rows(owner, targets, rows, 1, "the widest waves", nullptr, t);
}

// The queue takes no slot of a member's workspace: a graph that queues has as many as one that does not.
void rescan_occupancy() {
  for (int bits : {0, 8}) for (int k : {1, 2}) for (int threads : {128, 256}) {
    if (bits && k == 2) continue;
    std::vector<std::pair<size_t, size_t>> slots;
    for (const PCM& h : {degree_graph(600, 30, few_edges), degree_graph(64, 40, nine_edges)}) {
      auto o = recipe<float>(layered(h, 2, kVertical), k, bits, 1024);
      o.gpu.cooperative_threads = o.gpu.member_threads = threads;
      o.gpu.member_refill_slots = kNoCap;
      const auto plan = owner_of(h, Problem<float>(h).prior, o, 0).workspace_plan();
      slots.emplace_back(plan.member_slots, plan.refill_slots);
    }
    expect(slots[0] == slots[1] && slots[0].first && slots[0].second, text("workspaces of rows that queue, bits ", bits, " K ", k, " threads ", threads));
  }
}

// Members that leave inside a round: member 0 converges in round 1, while the others, on weaker messages, still run. The
// vertical one takes its natural order, hundreds of waves a round; the horizontal ones run on clusters of blocks.
void rescan_bound(Tally& met) {
  for (bool vertical : {true, false}) {
    const Problem<float> f(vertical ? degree_graph(600, 30, few_edges) : tiled_graph(4, 256, 32));
    const int count = vertical ? 8 : 4;
    auto o = recipe<float>(layered(f.h, count, vertical ? kVertical : kHorizontal), 1, 0, 1);
    std::iota(o.members[0].order.begin(), o.members[0].order.end(), 0);
    o.member_min_sum_normalizations.assign(size_t(count), .125F);
    o.member_min_sum_normalizations[0] = 1.F;
    o.gpu.collect_statistics = true;
    const Rows targets = find_targets(f, o, 20261005, 1, 2, 3, [&](auto&& row) {
      int first = 0;
      for (int m = 0; m < count; ++m) first += row(size_t(m)).converged && row(size_t(m)).rounds == 1;
      return first == 1 && row(0).converged && row(0).rounds == 1;
    });
    const auto rows = rows_of(f.h, f.prior, o, targets, met);
    auto owner = owner_of(f.h, f.prior, o);
    if (vertical) {
      const auto info = owner.execution_info(1);
      expect(info.route == kLoop && info.threads_per_member == info.threads_per_block && info.blocks == size_t(count), "a member a block");
    } else {
      expect_clusters(owner, size_t(count));
    }
    for (size_t t = 0; t < targets.size(); ++t) {
      decode_rows(owner, targets, rows, 1, text("a member leaves inside a round, vertical ", vertical), nullptr, t);
      gpu::WorkCount work[gpu::WorkFieldCount]{};
      require(cudaMemcpy(work, owner.device_work_counters(), sizeof(work), cudaMemcpyDeviceToHost) == cudaSuccess, "the counters");
      expect(work[gpu::PublishedMemberRounds] == rows[t].member_rounds && work[gpu::ExecutedMemberRounds] >= work[gpu::PublishedMemberRounds], "member rounds");
    }
  }
}

// Two members converge in the cutoff round, and the slow one, with hundreds of waves a round, costs less. When the fast one
// lowers the bound of the shot to this round, the slow one must still finish it.
void rescan_cutoff_tie(Tally& met) {
  const PCM h = degree_graph(600, 30, few_edges);
  std::mt19937 rng(20261006);
  const auto prior = random_priors<float>(rng, h.bit_count, 32, -16, 16);
  auto o = recipe<float>(layered(h, 4, kVertical), 1, 0, 1);
  std::iota(o.members[3].order.begin(), o.members[3].order.end(), 0);
  o.bp.max_iterations = 6;
  o.member_min_sum_normalizations = {.875F, .875F, .875F, 1.F};
  Rows targets;
  for (unsigned seed : {241452, 433620}) {  // of a search for such ties, at cutoffs of 1 and 3 rounds
    rng.seed(1000003u * seed + 7u);
    targets.push_back(error_syndrome(h, rng, 2 + seed % 9));
  }
  const auto alone = single_rows(h, prior, o, targets);
  const auto rows = rows_of(h, prior, o, targets, met);
  for (size_t t : {0, 1})
    require(rows[t].selected == 3 && alone[3][t].rounds == rows[t].rounds && std::any_of(alone.begin(), alone.end() - 1, [&](const auto& other) {
      return other[t].converged && other[t].rounds == rows[t].rounds && other[t].correction != rows[t].correction;
    }), "a tie in the cutoff round");
  auto owner = owner_of(h, prior, o);
  expect(owner.execution_info(1).route == kLoop, "a tie in the cutoff round: route");
  for (size_t t : {0, 1, 0, 1}) decode_rows(owner, targets, rows, 1, "a tie in the cutoff round", nullptr, t);
}

// The first round of a call reads each message as +0, whatever the call before it left there: two calls on one decoder, the
// second with its targets turned by one, so that the first round of a slot follows another target's last. At budgets of 0
// (the priors), 1 and 2 rounds; with the shortcut of a zero syndrome open and closed.
template <class Owner, class T>
void expect_two_calls(Owner&& owner, const Rows& targets, const std::vector<Expected<T>>& rows, size_t shots, const std::string& tag) {
  for (size_t first : {0, 1}) decode_rows(owner, targets, rows, shots, text(tag, ", call ", first), nullptr, first);
}
template <class T>
std::vector<Expected<T>> direct_rows(const PCM& h, const std::vector<T>& prior, const BpOptions<T>& bp, const Rows& targets) {
  auto cpu = scalar_bp(h, BpChannelInput<T>::from_llrs(prior), bp);
  std::vector<Expected<T>> rows;
  for (const Row& target : targets) rows.push_back({answer(cpu, target)});
  return rows;
}
template <class T> void first_round(Tally& met) {
  for (bool sparse : {false, true}) {  // horizontal rows take warps above eight edges a check, and threads below
    const Problem<T> f(sparse ? degree_graph(120, 90, [](int) { return 3; }) : degree_graph(600, 30, few_edges));
    expect((f.h.edge_count <= 8 * f.h.check_count) == sparse, "both routes of a horizontal row");
    const int threads = sparse ? 32 : 128;
    for (bool shortcut : {false, true}) for (auto schedule : {BpSchedule::SerialHorizontalCheckwise, BpSchedule::Flooding, BpSchedule::SingleScanFlooding})
      for (auto update : {BpCheckUpdate::MinSum, BpCheckUpdate::ProductSum}) for (int budget : {0, 1, 2}) {
        auto prior = f.prior;
        if (shortcut) for (auto& value : prior) value = std::abs(value);
        BpOptions<T> bp;
        bp.schedule = schedule;
        bp.check_update = update;
        bp.max_iterations = budget;
        bp.layered = schedule == BpSchedule::SerialHorizontalCheckwise;
        GpuOptions g;
        g.chunk_shots = 64;
        g.cooperative_threads = threads;
        g.allow_approximate_math = update == BpCheckUpdate::ProductSum;
        expect_two_calls(BpDecoderGpu<T>(f.h, prior, bp, g), f.targets, direct_rows(f.h, prior, bp, f.targets), f.targets.size(),
                         text("first round, sparse ", sparse, " schedule ", int(schedule), " update ", int(update), " budget ", budget));
      }
    for (int bits : stores<T>()) for (int budget : {1, 2}) {
      const auto tag = text("first round, sparse ", sparse, " bits ", bits, " budget ", budget);
      auto o = recipe<T>(layered(f.h, 4, kHorizontal), 1, bits);
      o.bp.max_iterations = budget;
      auto one = o;
      one.members.resize(1);
      one.gpu.cooperative_threads = threads;
      if (bits) expect_two_calls(BpDecoderGpu<T>(f.h, f.prior, one.bp, one.gpu, one.members[0].order), f.targets, rows_of(f, one, met), f.targets.size(), tag);
      const auto rows = rows_of(f, o, met);
      for (const auto& [refill, shots] : {std::pair{false, size_t(1)}, {false, size_t(64)}, {true, size_t(64)}}) {
        o.gpu.member_refill_slots = refill;
        auto owner = owner_of(f.h, f.prior, o);
        const auto way = owner.execution_info(shots).route;
        met("first round on the member loop", way == kLoop), met("first round on refill", way == kRefill);
        expect_two_calls(owner, f.targets, rows, shots, text(tag, " members, shots ", shots));
      }
    }
  }
}
// Four waves of 256 rows of 32 edges at more than three shots a multiprocessor keep their messages compressed.
void first_round_compressed() {
  const PCM h = tiled_graph(4, 256, 32);
  std::mt19937 rng(20261006);
  const auto prior = random_priors<float>(rng, h.bit_count, 40, -8, 16);
  Rows targets;
  for (size_t weight : {0, 1, 3, 8, 24}) targets.push_back(error_syndrome(h, rng, weight));
  for (int budget : {1, 2}) {
    BpOptions<float> bp;
    bp.schedule = BpSchedule::SerialHorizontalCheckwise;
    bp.layered = true;
    bp.max_iterations = budget;
    GpuOptions g;
    g.chunk_shots = 3 * card().sms + 9;
    BpDecoderGpu<float> owner(h, prior, bp, g);
    expect(owner.staging_info().wide_shots == card().sms && owner.staging_info().batch_threads >= 512, "messages that are compressed");
    expect_two_calls(owner, targets, direct_rows(h, prior, bp, targets), g.chunk_shots, "first round, compressed messages");
  }
}

void run_deferred_rescan(bool bounded) {
  Tally met;
  rescan_formats<float>(bounded, met), rescan_formats<double>(bounded, met);
  met.expect_met({"a failed shot"});
  if (bounded) return;
  met.expect_met({"a round of waves 1 mod 3", "a round of waves 2 mod 3"});
  rescan_wide();
  rescan_occupancy();
  rescan_bound(met);
  rescan_cutoff_tie(met);
  first_round<float>(met), first_round<double>(met);
  first_round_compressed();
  met.expect_met({"a later member wins", "first round on the member loop", "first round on refill"});
}
