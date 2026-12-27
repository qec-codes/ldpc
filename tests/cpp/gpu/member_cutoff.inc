// The arrival cutoff (run member-cutoff): the first K members to converge, in the order of the clock, are the candidates of a
// shot and stop the others. Which member it selects depends on the schedule of the device, so that a shot is held to what
// each member does alone; where no member can be stopped, to the complete round. Included once in member_refill.cpp.

constexpr auto kRound = GpuMemberCutoff::CompleteRound, kArrival = GpuMemberCutoff::Arrival;

struct Counted : Call<float> {
  gpu::WorkCounters work{};
  bool operator==(const Counted& other) const { return Call<float>::operator==(other) && work == other.work; }
};
Counted counted_call(gpu::Pipeline<float>& device, const Rows& targets, size_t shots, size_t first = 0, const PCM* logical = nullptr) {
  Counted call{call_of(device, cycled(targets, shots, first), shots, logical)};
  if (const auto* work = device.work_counters()) call.work = *work;
  return call;
}
gpu::Pipeline<float> pipeline_of(const Problem<float>& f, gpu::PipelineOptions<float> o, GpuMemberCutoff cutoff) {
  o.member_cutoff = cutoff;
  return gpu::Pipeline<float>(f.h, f.prior, o, &f.logical);
}
// Where fewer than K members converge alone, the shot of the complete round. Otherwise the selected member converges alone
// with these very bits, and the shot stops no earlier than it does, nor than the complete round.
void expect_arrival(const Call<float>& got, const Call<float>& round, const std::vector<std::vector<Expected<float>>>& alone,
                    int k, size_t first, const PCM* logical, const std::string& tag) {
  const size_t shots = got.rounds.size(), width = got.output.size() / shots;
  for (size_t shot = 0; shot < shots; ++shot) {
    const size_t t = (first + shot) % alone.front().size();
    const auto converging = std::count_if(alone.begin(), alone.end(), [&](const auto& rows) { return rows[t].converged; });
    const Row bits = cut(got.output, shot, width);
    const int m = got.selected[shot];
    if (converging < k) {
      expect(bits == cut(round.output, shot, width) && got.converged[shot] == round.converged[shot] && got.rounds[shot] == round.rounds[shot] &&
                 m == round.selected[shot], text(tag, ", shot ", shot, ": fewer than K converge"));
      continue;
    }
    require(m >= 0 && size_t(m) < alone.size(), tag + ": a selected member");
    const auto& own = alone[size_t(m)][t];
    expect(got.converged[shot] && round.converged[shot] && own.converged && got.rounds[shot] >= std::max(round.rounds[shot], own.rounds) &&
               bits == (logical ? syndrome_of(*logical, own.correction) : own.correction), text(tag, ", shot ", shot, ": member ", m));
  }
}
// Physical and logical calls under both cutoffs; a call of one shot takes every target. `way` is the route and the kernel of
// the first call, which runs a cluster of blocks a member where `cluster` says so and the device has them.
void expect_cutoffs(const Problem<float>& f, const gpu::PipelineOptions<float>& o, const std::vector<size_t>& calls, const std::string& way,
                    const std::string& what, bool cluster = false) {
  const auto tag = text("arrival, ", what, ", bits ", o.gpu.message_bits, " K ", o.correction_limit);
  const auto alone = single_rows(f.h, f.prior, o, f.targets);
  auto round = pipeline_of(f, o, kRound), arrival = pipeline_of(f, o, kArrival);
  const auto field = [&](const gpu::Pipeline<float>& device, const char* name) { return route(device, calls.front(), name); };
  expect_equal(field(arrival, "head.route") + ' ' + field(arrival, "head.member_kernel"), way, tag);
  expect((std::stoi(field(arrival, "head.threads_per_member")) > std::stoi(field(arrival, "head.threads_per_block"))) ==
             (cluster && configured_cluster_blocks(arrival.path_capacity()) > 1), tag + ": clusters");
  const auto named = [](const gpu::Pipeline<float>& device) {
    std::string value;
    for (const auto& [key, text] : device.inference_record().fields)
      if (key == "member_cutoff") value = text;
    return value;
  };
  expect(field(arrival, "head.member_cutoff") == "arrival" && field(round, "head.member_cutoff").empty() && named(arrival) == "1" && named(round).empty(),
         tag + ": what the records name");
  for (size_t shots : calls)
    for (size_t first = 0; first < (shots == 1 ? f.targets.size() : 1); ++first)
      for (const PCM* logical : {static_cast<const PCM*>(nullptr), &f.logical})
        expect_arrival(counted_call(arrival, f.targets, shots, first, logical), counted_call(round, f.targets, shots, first, logical), alone, o.correction_limit, first, logical, tag);
}
// Every member runs to its own end at K = M, under either cutoff, on entries of its own: the CPU's cohort.
void expect_all_members(const Problem<float>& f, gpu::PipelineOptions<float> o, size_t shots, const std::string& way, const std::string& what, bool cluster = false) {
  Tally met;
  for (auto cutoff : {kRound, kArrival}) {
    const auto tag = text("all members, ", what, ", bits ", o.gpu.message_bits, " members ", o.members.size(), " cutoff ", int(cutoff));
    o.member_cutoff = cutoff;
    for (int below : {1, 0}) {
      o.correction_limit = int(o.members.size()) - below;
      expect(owner_of(f.h, f.prior, o).execution_info(shots).all_members == !below, tag + ": which K takes them");
    }
    const auto rows = rows_of(f, o, met);
    gpu::Pipeline<float> device(f.h, f.prior, o, &f.logical);
    expect_equal(route(device, shots), way, tag);
    expect((std::stoi(route(device, shots, "head.threads_per_member")) > std::stoi(route(device, shots, "head.threads_per_block"))) ==
               (cluster && configured_cluster_blocks(device.path_capacity()) > 1), tag + ": clusters");
    for (size_t first = 0; first < (shots == 1 ? f.targets.size() : 1); ++first)
      for (const PCM* logical : {static_cast<const PCM*>(nullptr), &f.logical}) decode_rows(device, f.targets, rows, shots, tag, logical, first);
  }
}

gpu::PipelineOptions<float> clustered(int members, int k = 1, int bits = 0, size_t chunk = 4) {
  auto o = recipe<float>(layer_members(4, 256, members), k, bits, chunk);
  o.bp.max_iterations = 6;
  o.bp.min_sum_normalization = .75F;
  return o;
}
gpu::PipelineOptions<float> horizontal(int bits, int members, int k) {
  auto o = word_options(8, bits, members, k);
  o.gpu.chunk_shots = 64;
  return o;
}
template <class Options> Options on_refill(Options o, size_t slots = 3) { return o.gpu.member_refill_slots = slots, o; }
const char* const kOnLoop = "independent-members generic";
const char* const kOnRefill = "member-refill generic";

void cutoff_routes() {
  const Problem<float> wide(layer_graph(4, 256, 48, 20261005)), h(word_graph(8)), v(slot_graph(false));
  auto positive_h = h, positive_v = v;
  for (auto* f : {&positive_h, &positive_v})
    for (auto& value : f->prior) value = std::abs(value);
  for (int k : {1, 2}) {
    for (int bits : {0, 8}) {
      const std::string kernel = bits ? " generic" : " native-f32-vertical-window";
      expect_cutoffs(wide, clustered(8, k, bits), {1}, kOnLoop, "clusters", true);
      expect_cutoffs(h, horizontal(bits, 8, k), {64, 7}, kOnLoop, "horizontal");
      expect_cutoffs(h, on_refill(horizontal(bits, 8, k)), {64}, kOnRefill, "horizontal, refill");
      auto o = slot_options(v.h, bits, 8, k);
      o.gpu.chunk_shots = 64;
      expect_cutoffs(v, o, {64}, "independent-members" + kernel, "vertical");
      expect_cutoffs(v, on_refill(o), {64}, "member-refill" + kernel, "vertical, refill");
    }
    auto mixed = slot_options(v.h, 0, 4, k);
    mixed.members = with_one_horizontal(v.h, mixed.members, 69);
    mixed.gpu.chunk_shots = 64;
    const std::string kernel = k == 1 ? " native-f32-vertical-window" : " generic";
    expect_cutoffs(v, mixed, {64}, "independent-members" + kernel, "mixed axes");
    expect_cutoffs(v, on_refill(mixed), {64}, "member-refill" + kernel, "mixed axes, refill");
    // Packed shots; the shortcut of a zero syndrome, whose members all converge in round 0; and one round.
    const Problem<float> h16(word_graph(16));
    const auto words16 = word_options(16, 8, k);
    expect_cutoffs(h16, words16, {words16.gpu.chunk_shots, 64}, "member-refill shot-words", "words");
    for (bool one_round : {false, true}) {
      auto loop = horizontal(0, 8, k), words = word_options(8, 8, k), slots = slot_options(v.h, 8, 8, k);
      if (one_round) loop.bp.max_iterations = words.bp.max_iterations = slots.bp.max_iterations = 1;
      const auto what = [&](const char* form) { return text(form, one_round ? ", one round" : ", zero syndromes"); };
      if (!one_round) expect_cutoffs(positive_h, loop, {64}, kOnLoop, what("horizontal"));
      else expect_cutoffs(h, loop, {64}, kOnLoop, what("horizontal"));
      for (const auto* f : std::vector<const Problem<float>*>{&h, &positive_h})
        if (!one_round || f == &h) expect_cutoffs(*f, words, {words.gpu.chunk_shots, 64}, "member-refill shot-words", what("words"));
      for (const auto* f : std::vector<const Problem<float>*>{&v, &positive_v})
        if (!one_round || f == &v) expect_cutoffs(*f, slots, {slots.gpu.chunk_shots, 64}, "member-refill shot-slots", what("slots"));
    }
  }
  // A count beyond one warp of members.
  expect_cutoffs(h, horizontal(0, 64, 33), {64}, kOnLoop, "33 of 64");
  expect_cutoffs(h, on_refill(horizontal(0, 64, 33), 5), {64}, kOnRefill, "33 of 64, refill");
  // Member 1 leaves its cluster at a wave, when member 0 converges in round 1.
  auto pair = clustered(2, 1, 0, 1);
  pair.member_min_sum_normalizations = {1.F, .125F};
  auto race = wide;
  race.targets = find_targets(wide, pair, 20261009, 1, 4, 1, [](auto&& row) {
    return row(0).converged && row(0).rounds == 1 && !(row(1).converged && row(1).rounds <= 1);
  });
  expect_cutoffs(race, pair, {1}, kOnLoop, "a cluster that leaves", true);
}

// What a complete round publishes, with its work, where nothing may stop early: one member that converges at K = 2, and K = M
// under a check at every round and after every layer.
void cutoff_open() {
  const Problem<float> f(word_graph(8));
  auto two = horizontal(0, 8, 2), all = horizontal(0, 4, 4);
  two.gpu.collect_statistics = all.gpu.collect_statistics = true;
  const Rows lone = find_targets(f, two, 20261008, 2, 7, 1, [](auto&& row) {
    int converging = 0;
    for (size_t m = 0; m < 8; ++m) converging += row(m).converged;
    return converging == 1;
  });
  for (const auto& [o, targets, shots] : {std::tuple{two, lone, size_t(1)}, {two, lone, size_t(64)}, {all, f.targets, size_t(64)}}) {
    auto round = pipeline_of(f, o, kRound), arrival = pipeline_of(f, o, kArrival);
    expect(counted_call(arrival, targets, shots) == counted_call(round, targets, shots), text("a shot that stays open, K ", o.correction_limit, " shots ", shots));
  }
}

// The K-th proof stops the others. On targets that member 0 alone converges on, in round 1, the members run far fewer rounds
// than their budget; under a check after every layer the others, with over a hundred waves a round, leave inside their first.
void cutoff_stops() {
  for (bool every_layer : {false, true}) {
    Problem<float> f(layer_graph(4, every_layer ? 64 : 256, 48, 20261005));
    auto o = clustered(4, 1, 0, 64);
    o.bp.max_iterations = 5;
    o.member_min_sum_normalizations = {1.F, .125F, .125F, .125F};
    o.gpu.collect_statistics = true;
    if (every_layer) {
      std::mt19937 rng(20261028);
      o.members = shuffled(f.h, 4, rng, [](int) { return false; });
      o.members[0] = layer_members(4, 64, 1).front();
    }
    const Rows lone = find_targets(f, o, 20261109, 1, 4, 4, [](auto&& row) {
      return row(0).converged && row(0).rounds == 1 && !row(1).converged && !row(2).converged && !row(3).converged;
    });
    if (every_layer) o.convergence_check = kEveryLayer;
    auto arrival = pipeline_of(f, o, kArrival);
    size_t rounds = 0;
    for (size_t first = 0; first < 4; ++first) {
      const auto call = counted_call(arrival, lone, 64, first);
      rounds += call.work[gpu::ExecutedMemberRounds];
      for (size_t shot = 0; shot < 64; ++shot)
        expect(call.converged[shot] && syndrome_of(f.h, cut(call.output, shot, size_t(f.h.bit_count))) == lone[(first + shot) % 4], "the first proof");
    }
    // 256 shots at one round of member 0 and five of each other would be 16 rounds a shot.
    expect(double(rounds) < 256 * (every_layer ? 2. : .8 * 16), text("the first proof stops the others, every layer ", every_layer, ": ", rounds, " rounds"));
    if (!every_layer) continue;
    o.correction_limit = 4;
    auto all = pipeline_of(f, o, kArrival), round = pipeline_of(f, o, kRound);
    expect(counted_call(all, f.targets, 64) == counted_call(round, f.targets, 64), "every layer at K = M");
  }
}

// Eight equal members converge in one round, and K of them are candidates. All eight are for a zero syndrome under its
// shortcut, which selects member 0.
void cutoff_candidates() {
  Problem<float> f(layer_graph(4, 256, 48, 20261005));
  auto o = clustered(8, 1, 0, 64);
  o.members.assign(8, o.members.front());
  o.bp.min_sum_normalization = 1.F;
  o.gpu.collect_statistics = true;
  f.targets = find_targets(f, o, 20261028, 1, 3, 8, [](auto&& row) { return row(0).converged; });
  f.targets.insert(f.targets.begin(), Row(size_t(f.h.check_count)));
  for (bool shortcut : {false, true}) {
    if (shortcut) for (auto& value : f.prior) value = std::abs(value);
    for (int k : {1, 2}) {
      o.correction_limit = k;
      auto arrival = pipeline_of(f, o, kArrival), round = pipeline_of(f, o, kRound);
      const auto call = counted_call(arrival, f.targets, 64);
      expect_arrival(call, counted_call(round, f.targets, 64), single_rows(f.h, f.prior, o, f.targets), k, 0, nullptr, "equal members");
      size_t candidates = 0, converged = 0;
      for (size_t shot = 0; shot < 64; ++shot) {
        const bool zero = shortcut && shot % f.targets.size() == 0;
        candidates += zero ? 8 : call.converged[shot] ? size_t(k) : 0;
        converged += call.converged[shot] && !zero;
        if (zero) expect(call.selected[shot] == 0 && call.rounds[shot] == 0, "a zero syndrome under its shortcut");
      }
      expect(converged && call.work[gpu::AdmittedCandidates] == candidates, text("candidates of equal members, K ", k));
    }
  }
}

// complete_round is the default; arrival adds its counters, four bytes a shot; one member ignores it; another value is
// refused; and refill of vertical int8 members keeps to 256 threads a block, which the entries of arrival need.
void cutoff_default() {
  const Problem<float> f(word_graph(8));
  auto o = horizontal(0, 8, 1);
  const auto under = [&](GpuMemberCutoff cutoff) { return o.member_cutoff = cutoff, owner_of(f.h, f.prior, o, 0); };
  const Row input = cycled(f.targets, 64);
  const auto name = [](const auto& owner) { return std::string(owner.execution_info(64).member_cutoff); };
  SerialScheduleEnsembleGpu<float> plain(f.h, f.prior, o.members, o.bp, o.correction_limit, o.gpu);
  auto round = under(kRound), arrival = under(kArrival);
  expect(kDefaultGpuMemberCutoff == kRound && gpu::PipelineOptions<float>{}.member_cutoff == kRound && name(plain) == "complete_round" && name(round) == "complete_round" &&
             name(arrival) == "arrival", "the default cutoff");
  for (auto* owner : {&plain, &round, &arrival}) (void)call_of(*owner, input, 64);
  expect(plain.device_workspace_bytes() == round.device_workspace_bytes() && arrival.device_workspace_bytes() == round.device_workspace_bytes() + 64 * sizeof(int), "the memory of arrival");
  expect_refusal([&] { under(GpuMemberCutoff(7)); }, "unsupported CUDA member_cutoff", "another cutoff");
  o.members.resize(1);
  auto direct = under(kRound), ignored = under(kArrival);
  expect(call_of(direct, input, 64) == call_of(ignored, input, 64) && name(ignored) == "complete_round" && direct.device_workspace_bytes() == ignored.device_workspace_bytes(),
         "one member ignores arrival");
  const Problem<float> v(slot_graph(false));
  auto heavy = on_refill(slot_options(v.h, 8, 4, 1));
  heavy.gpu.chunk_shots = 64;
  heavy.member_cutoff = kArrival;
  auto owner = owner_of(v.h, v.prior, heavy, 0);
  expect(owner.execution_info(64).route == kRefill && owner.execution_info(64).threads_per_block <= 256, "the width of arrival's refill");
  (void)call_of(owner, cycled(v.targets, 64), 64);
}

// The word that a launch sets on an error belongs to its call: one left set before the call is cleared.
void cutoff_error_word() {
  const PCM h(4, 6, {0, 2, 4, 6, 8}, {0, 1, 2, 3, 2, 4, 2, 5});
  const float most = std::numeric_limits<float>::max() / 3.F;
  for (size_t slots : {0, 1}) {
    auto o = cohort<float>(Members(2, member(h, false)), 1, 2);
    o.member_cutoff = kArrival;
    o.member_min_sum_normalizations = {.25F, 1.F};
    o.gpu.member_refill_slots = slots;
    gpu::Pipeline<float> fresh(h, {8.F, 1.F, most, most / 2, most, most}, o), device(h, {8.F, 1.F, most, most / 2, most, most}, o);
    expect_equal(route(device, 3), slots ? "member-refill" : "independent-members", "the word of an error: route");
    const Row input{1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0};
    const auto want = call_of(fresh, input, 3);
    (void)call_of(device, input, 3);
    for (int call = 0; call < 3; ++call) {
      gpu::check(cudaMemset(const_cast<int*>(device.device_error()), 0xff, sizeof(int)), "set the word of an error");
      expect(call_of(device, input, 3) == want, "a call after an error");
    }
  }
}

// Words whose table of 20,000 checks passes 48 KiB of shared memory, for which arrival's entry asks by itself; a pipeline
// captures no batch.
void cutoff_large_table() {
  const int rows = 4000, degree = int(std::min<size_t>(4, card().l2 / (4 * card().sms * 7 * size_t(rows))));
  require(degree > 0, "words in the L2 cache");
  const Problem<float> f(word_graph(rows, degree));
  const auto o = word_options(rows, 8, 2, 1);
  const size_t shots = o.gpu.chunk_shots;
  auto round = pipeline_of(f, o, kRound), arrival = pipeline_of(f, o, kArrival);
  expect_equal(route(arrival, shots, "head.member_kernel"), "shot-words", "a large table");
  const auto alone = single_rows(f.h, f.prior, o, f.targets);
  const auto want = counted_call(round, f.targets, shots);
  for (int call = 0; call < 2; ++call) expect_arrival(counted_call(arrival, f.targets, shots), want, alone, 1, 0, nullptr, "a large table");
  expect(arrival.graph_captures() == 0 && arrival.graph_launches() == 0, "a batch is not captured");
}

void cutoff_all_members() {
  const Problem<float> f(word_graph(8)), v(slot_graph(false));
  expect_all_members(Problem<float>(layer_graph(4, 256, 48, 20261005)), clustered(8), 1, "independent-members", "clusters", true);
  for (int bits : {0, 8}) {
    expect_all_members(f, horizontal(bits, 8, 8), 64, "independent-members", "horizontal");
    expect_all_members(f, on_refill(horizontal(bits, 8, 8)), 64, "member-refill", "horizontal, refill");
  }
  for (int bits : {8, 16}) {
    auto o = slot_options(v.h, bits, 4, 4);
    o.gpu.chunk_shots = 64;
    expect_all_members(v, o, 64, "independent-members", "vertical");
    expect_all_members(v, on_refill(o), 64, "member-refill", "vertical, refill");
  }
  for (int members : {63, 64, 65, 127, 128}) expect_all_members(f, horizontal(0, members, members), 64, "independent-members", "the warps of the join");
  auto positive = f;
  for (auto& value : positive.prior) value = std::abs(value);
  expect_all_members(positive, horizontal(0, 8, 8), 64, "independent-members", "zero syndromes");
  // Words and a check after every layer keep the entries of their cutoff.
  auto every = horizontal(0, 8, 8);
  every.convergence_check = kEveryLayer;
  const auto words = word_options(8, 8, 8);
  const auto info = owner_of(f.h, f.prior, words, 0).execution_info(words.gpu.chunk_shots);
  expect(!info.all_members && info.member_kernel == kWords && !owner_of(f.h, f.prior, every, 0).execution_info(64).all_members, "who takes no entry of all members");
}

// Every entry on small graphs and at two rounds.
void cutoff_bounded() {
  const Problem<float> f(layer_graph(3, 6, 8, 20261014)), wide(layer_graph(4, 256, 48, 20261005)), v(slot_graph(false));
  for (int bits : {0, 8}) {
    auto o = horizontal(bits, 4, 1);
    o.members = layer_members(3, 6, 4);
    o.bp.max_iterations = 2;
    o.gpu.chunk_shots = 8;
    expect_cutoffs(f, o, {8}, kOnLoop, "bounded");
    expect_cutoffs(f, on_refill(o), {8}, kOnRefill, "bounded, refill");
    if (bits) continue;
    expect_all_members(f, o, 8, "independent-members", "bounded");
    expect_all_members(f, on_refill(o), 8, "member-refill", "bounded, refill");
  }
  auto two = clustered(2);
  two.bp.max_iterations = 2;
  expect_all_members(wide, two, 1, "independent-members", "bounded, clusters", true);
  for (int bits : {8, 16}) {
    const int rows = bits == 16 ? 9 : 6;
    auto words = word_options(rows, bits, 2, 1);
    words.members = layer_members(3, rows, 2);
    words.bp.max_iterations = 2;
    expect_cutoffs(Problem<float>(layer_graph(3, rows, 8, 20261014)), words, {words.gpu.chunk_shots}, "member-refill shot-words", "bounded, words");
  }
  auto slots = slot_options(v.h, 8, 2, 1);
  slots.bp.max_iterations = 2;
  expect_cutoffs(v, slots, {slots.gpu.chunk_shots}, "member-refill shot-slots", "bounded, slots");
}

void run_member_cutoff(bool bounded) {
  if (bounded) return cutoff_bounded();
  cutoff_default();
  cutoff_open();
  cutoff_routes();
  cutoff_stops();
  cutoff_candidates();
  cutoff_error_word();
  cutoff_large_table();
  cutoff_all_members();
}
