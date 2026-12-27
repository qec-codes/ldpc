// Several shots in one block (runs shot-slots and shot-words): a large launch of an integer cohort runs one member a block on
// Q shots at once. Vertical members take slots, four of narrow waves or two of wide ones; horizontal members take words of
// four shots, a byte a shot in int8 and 16 bits in int16. Every shot agrees with the CPU, on either side of the least call
// that packs, and so do the cohorts that do not pack. Included once in member_refill.cpp.

constexpr auto kSlots = GpuEnsembleMemberKernel::ShotSlots, kWords = GpuEnsembleMemberKernel::ShotWords;

// Shots of a call above the least one that packs on any device: two waves of four shots a block, or sixteen on the at most
// eight blocks a multiprocessor of the int16 words.
size_t many_shots(size_t members, bool int16_words = false) {
  int blocks = 0;
  require(cudaDeviceGetAttribute(&blocks, cudaDevAttrMaxBlocksPerMultiprocessor, 0) == cudaSuccess && blocks > 0, "the blocks of a multiprocessor");
  const size_t tasks = 4 * card().sms * (int16_words ? 16 * 8 : 2 * size_t(blocks));
  return (std::max<size_t>(32768, tasks) + members - 1) / members;
}
// Rows of about a hundred edges, whose waves are narrow (four slots) or wide (two).
PCM slot_graph(bool wide) {
  return wide ? degree_graph(2400, 80, [](int bit) { return bit % 4 ? 1 : 3; }) : degree_graph(600, 30, few_edges);
}
gpu::PipelineOptions<float> slot_options(const PCM& h, int bits, int members, int k) {
  return recipe<float>(layered(h, members, kVertical), k, bits, many_shots(size_t(members)));
}
// Five waves of `rows` rows: 4, 8 and 16 a wave take 64, 128 and 256 threads; int16 packs on 256 alone.
PCM word_graph(int rows, int degree) { return layer_graph(5, rows, degree, 20261007); }
PCM word_graph(int bits) { return bits == 16 ? word_graph(16, 60) : word_graph(8, 100); }
gpu::PipelineOptions<float> word_options(int rows, int bits, int members, int k) {
  auto o = recipe<float>(layer_members(5, rows, members), k, bits, many_shots(size_t(members), bits == 16));
  if (bits == 8) o.gpu.fractional_bits = 4;
  return o;
}
gpu::PipelineOptions<float> word_options(int bits, int members, int k) { return word_options(bits == 16 ? 16 : 8, bits, members, k); }

// The least call that packs Q shots a block: two waves of the blocks' shots, sixteen for the int16 words.
size_t least_packed(const SerialScheduleEnsembleGpu<float>& owner, const gpu::PipelineOptions<float>& o, size_t q) {
  const bool int16_words = o.members.front().axis == kHorizontal && o.gpu.message_bits == 16;
  const size_t members = o.members.size(), blocks = owner.execution_info(many_shots(members, int16_words)).blocks;
  return ((int16_words ? 16 : 2) * q * blocks + members - 1) / members;
}
// Calls on one decoder, the first a large one, each against the CPU: a cohort with `q` slots packs from its least call on,
// one with none never.
void expect_packed(const Problem<float>& f, const gpu::PipelineOptions<float>& o, std::vector<size_t> calls, size_t q, Tally& met,
                   const std::string& tag, size_t budget = kBudget) {
  const auto rows = rows_of(f, o, met);
  auto owner = owner_of(f.h, f.prior, o, budget);
  const auto info = owner.execution_info(calls.front());
  const auto form = o.members.front().axis == kHorizontal ? kWords : kSlots;
  const size_t least = least_packed(owner, o, std::max<size_t>(q, 1));
  if (q) {
    expect(info.member_kernel == form && info.route == kRefill && info.blocks % o.members.size() == 0 && info.workspace_slots == info.blocks * q &&
               std::string(info.workspace_slot_unit) == "path" && size_t(info.threads_per_member) * q == size_t(info.threads_per_block) && least > 1,
           tag + ": a packed launch, " + shape(info));
    calls.push_back(least - 1);
  }
  for (size_t shots : calls) {
    const auto kernel = owner.execution_info(shots).member_kernel;
    expect(q && shots >= least ? kernel == form : kernel != kSlots && kernel != kWords, text(tag, ": which calls pack, shots ", shots));
    decode_rows(owner, f.targets, rows, shots, text(tag, ", shots ", shots));
  }
}
// A store narrower than its bytes has no CPU: packed shots publish what member refill does.
void expect_as_refill(const Problem<float>& f, gpu::PipelineOptions<float> o, int integer_bits, const std::string& tag) {
  o.gpu.integer_bits = integer_bits;
  auto packed = owner_of(f.h, f.prior, o);
  o.gpu.member_refill_slots = 64;
  auto refill = owner_of(f.h, f.prior, o);
  const size_t shots = o.gpu.chunk_shots;
  const auto kernel = packed.execution_info(shots).member_kernel;
  expect((kernel == kSlots || kernel == kWords) && refill.execution_info(shots).member_kernel == kGeneric, tag + ": which call packs");
  expect(call_of(packed, cycled(f.targets, shots), shots) == call_of(refill, cycled(f.targets, shots), shots), tag);
}
// What both forms do alike, on eight members: rows of round minima, the shortcut of a zero syndrome (positive priors), also
// where priors are zero, one round, members with numbers of their own, narrow stores, and two launches in a call, or a
// second one below the least that packs.
void expect_forms(const Problem<float>& f, const gpu::PipelineOptions<float>& o, size_t q, Tally& met, const std::string& tag) {
  const size_t many = o.gpu.chunk_shots;
  auto changed = o;
  changed.llr_history = LlrHistoryMode::RoundMinimum;
  expect_packed(f, changed, {many, 64}, q, met, tag + ", round minima");
  auto positive = f;
  for (auto& value : positive.prior) value = std::abs(value);
  expect_packed(positive, o, {many}, q, met, tag + ", positive priors");
  for (size_t bit = 0; bit < positive.prior.size(); bit += 7) positive.prior[bit] = 0;
  expect_packed(positive, o, {many}, q, met, tag + ", zero priors");
  changed = o;
  changed.bp.max_iterations = 1;
  expect_packed(f, changed, {many}, q, met, tag + ", one round");
  changed = o;
  changed.correction_limit = 2;
  changed.member_min_sum_normalizations = {.5F, .75F, .875F, 1.F, .625F, .75F, .875F, 1.F};
  changed.member_min_sum_offsets = {0.F, .25F, 0.F, .5F, 0.F, .25F, 0.F, .5F};
  if (o.gpu.message_bits == 8) changed.gpu.fractional_bits = 3;
  else changed.bp.min_sum_clamp = 4;
  expect_packed(f, changed, {many}, q, met, tag + ", numbers of each member");
  if (o.gpu.message_bits == 8) expect_as_refill(f, changed, 3, tag + ", a narrow store");
  expect_packed(f, o, {2 * many, many + 64}, q, met, tag + ", two launches");
}

void run_shot_slots(bool bounded) {
  Tally met;
  for (bool wide : {false, true}) {
    const Problem<float> f(slot_graph(wide));
    const size_t q = wide ? 2 : 4;
    const auto o = slot_options(f.h, 8, 8, 1);
    const auto tag = text("slots of ", wide ? "wide" : "narrow", " waves");
    if (bounded) {  // the least call that packs, and small ones
      const size_t least = least_packed(owner_of(f.h, f.prior, o), o, q);
      require(least > 64, "small calls below the least that packs");
      expect_packed(f, o, {least, least, 64, 1}, q, met, tag);
      continue;
    }
    for (const auto& [bits, members, k] : {std::tuple{8, 2, 1}, {8, 8, 2}, {16, 8, 8}, {16, 2, 1}}) {
      const auto each = slot_options(f.h, bits, members, k);
      expect_packed(f, each, {each.gpu.chunk_shots, each.gpu.chunk_shots, 64, 1}, q, met, text(tag, ", bits ", bits, " members ", members, " K ", k));
    }
    for (int bits : {8, 16}) expect_forms(f, slot_options(f.h, bits, 8, 1), q, met, text(tag, ", bits ", bits));
  }
  if (bounded) return;

  // A budget that holds a chunk on the member loop, and no slots; twice that, which holds them; and the least that does, which
  // also covers what the call keeps.
  const Problem<float> f(slot_graph(false));
  const auto o = slot_options(f.h, 8, 8, 1);
  const size_t many = o.gpu.chunk_shots;
  const auto plan = owner_of(f.h, f.prior, o).workspace_plan();
  size_t low = many * (plan.shot_state_bytes + plan.shot_io_bytes), high = low + many * plan.shot_state_bytes;
  expect_packed(f, o, {many}, 0, met, "slots, a budget without them", low);
  expect_packed(f, o, {many}, 4, met, "slots, a budget with them", high);
  while (high - low > 1) {
    const size_t middle = low + (high - low) / 2;
    (owner_of(f.h, f.prior, o, middle).execution_info(many).member_kernel == kSlots ? high : low) = middle;
  }
  auto least = owner_of(f.h, f.prior, o, high);
  const size_t constructed = least.device_workspace_bytes();
  decode_rows(least, f.targets, rows_of(f, o, met), many, "slots, the least budget");
  expect(least.device_workspace_bytes() - constructed <= high, "slots, memory within the least budget");

  // Cohorts without slots: a floating store, members of both axes, a column of eleven edges, light rows, configured refill.
  expect_packed(f, slot_options(f.h, 0, 8, 1), {many}, 0, met, "no slots, floating");
  for (int horizontal : {1, 2}) {
    auto mixed = slot_options(f.h, 8, 16, 1);
    std::ranges::copy(layered(f.h, horizontal, kHorizontal), mixed.members.begin());
    expect_packed(f, mixed, {mixed.gpu.chunk_shots}, 0, met, "no slots, mixed axes");
  }
  for (const PCM& h : {degree_graph(64, 40, nine_edges), degree_graph(600, 30, [](int bit) { return bit % 3 ? 4 : 11; })})
    expect_packed(Problem<float>(h), slot_options(h, 8, 8, 1), {many}, 0, met, "no slots, light rows or long columns");
  auto refill = o;
  refill.gpu.member_refill_slots = 64;
  expect_packed(f, refill, {many}, 0, met, "no slots, configured refill");
  {
    // Where the L2 cache caps the blocks, narrow waves, which would take slots on fewer than 256 threads, stay on refill.
    const Problem<float> big(degree_graph(13500, 200, nine_edges));
    const auto [sms, l2] = card();
    auto wide = recipe<float>(layered(big.h, 8, kVertical), 1, 8, 32 * sms + 8);
    require(std::bit_ceil(unsigned(4 * widest_wave(big.h, wide.members))) < 256, "narrow waves");
    const size_t round = size_t(big.h.edge_count) + 2 * size_t(big.h.bit_count) + size_t(big.h.check_count) * sizeof(bp::RowSummary<std::int8_t>);
    const size_t blocks = std::max<size_t>(1, l2 / (sms * round)) * sms, shots = wide.gpu.chunk_shots;
    const auto owner = owner_of(big.h, big.prior, wide, size_t(64) << 30);
    wide.gpu.member_refill_slots = kNoCap;
    const int threads = owner_of(big.h, big.prior, wide, size_t(64) << 30).execution_info(shots).threads_per_member;
    require(blocks < owner.workspace_plan().refill_slots, "blocks that the L2 cache caps");
    expect_equal(shape(owner.execution_info(shots)), shape(kRefill, blocks, owner.workspace_plan().refill_slots, threads), "narrow waves under the L2 cap");
  }
  met.expect_met({"a failed shot", "a cutoff before the budget", "a later member wins", "a vertical int8 member wins"});
}

// Rows of one and of two edges beside the heavy ones: the magnitude of a single edge, and ties of the minimum.
Problem<float> with_short_rows(Members& members, int rows) {
  const PCM base = layer_graph(5, rows, 800 / rows, 20261009);
  auto ptr = base.csr_ptr;
  auto ind = base.csr_ind;
  for (int extra = 0; extra < 6; ++extra) {
    const int column = (extra * 131 + 7) % base.bit_count;
    ind.push_back(column);
    if (extra >= 3) ind.push_back((column + 17) % base.bit_count);
    ptr.push_back(int(ind.size()));
    for (auto& one : members) one.order.push_back(base.check_count + extra);
  }
  return Problem<float>(PCM(base.check_count + 6, base.bit_count, ptr, ind));
}
void run_shot_words() {
  Tally met;
  const auto packed = [&](const Problem<float>& f, const gpu::PipelineOptions<float>& o, std::vector<size_t> calls, const std::string& tag, size_t q = 4) {
    calls.insert(calls.begin(), o.gpu.chunk_shots);
    expect_packed(f, o, calls, q, met, text("words, ", tag, ", bits ", o.gpu.message_bits, " members ", o.members.size(), " K ", o.correction_limit));
  };
  for (const auto& [bits, rows, degree] : {std::tuple{8, 4, 330}, {8, 8, 100}, {8, 16, 60}, {16, 16, 60}}) {
    const Problem<float> f(word_graph(rows, degree));
    for (const auto& [members, k] : {std::pair{2, 1}, {16, 1}, {8, 2}, {4, 4}}) {
      auto o = word_options(rows, bits, members, k);
      packed(f, o, {o.gpu.chunk_shots, 64, 1}, text(rows, " rows a wave"));
      o.llr_history = LlrHistoryMode::RoundMinimum;
      packed(f, o, {64}, text(rows, " rows a wave, round minima"));
    }
  }
  const Problem<float> two(layer_graph(2, 1, 60, 20261008));  // a table of two checks
  for (int members : {2, 4}) {
    auto o = word_options(8, members, 1);
    o.members = layer_members(2, 1, members);
    packed(two, o, {}, "two checks");
  }
  for (const auto& [bits, k, fraction] : {std::tuple{8, 1, 4}, {8, 1, 0}, {8, 2, 0}, {16, 2, 6}}) {
    auto o = word_options(bits, 8, k);
    const auto f = with_short_rows(o.members, bits == 16 ? 16 : 8);
    o.gpu.fractional_bits = fraction;
    packed(f, o, {}, text("short rows, F ", fraction));
  }
  for (int bits : {8, 16}) {
    const Problem<float> f(word_graph(bits));
    const auto o = word_options(bits, 8, 1);
    const size_t many = o.gpu.chunk_shots;
    if (bits == 8) expect(peak_of(f, o) >= 7.9375, "no int8 posterior at its ceiling");
    expect_forms(f, o, 4, met, text("words, bits ", bits));
    auto sparse = f;  // lanes that stay idle, or never take a shot
    sparse.targets.assign(200, f.targets.front());
    sparse.targets[137] = f.targets[3];
    packed(sparse, o, {}, "zero syndromes but one");
    // A pipeline captures the call of one shot alone.
    auto captured = o;
    captured.gpu.use_cuda_graph = captured.gpu.stream_chunks = true;
    gpu::Pipeline<float> device(f.h, f.prior, captured, &f.logical);
    const auto rows = rows_of(f, captured, met);
    for (size_t shots : {size_t(64), many, size_t(64), many, size_t(1), many}) decode_rows(device, f.targets, rows, shots, "words in a pipeline");
    expect(device.graph_captures() == 1 && device.graph_launches() == 0, "words in a pipeline: which calls are captured");
  }
  {
    // int16 at F = 8: posteriors at the ceiling, where a difference takes 17 bits; an odd number of columns; narrow stores.
    Problem<float> f(word_graph(16));
    for (int integer_bits : {3, 1}) expect_as_refill(f, word_options(16, 8, 2), integer_bits, text("words, int16 with I ", integer_bits));
    auto o = word_options(16, 8, 1);
    o.gpu.fractional_bits = 8;
    for (auto& value : f.prior) value *= 40;
    expect(peak_of(f, o) >= 127.99, "no int16 posterior at its ceiling");
    packed(f, o, {64}, "large priors");
    const Problem<float> odd(layer_graph(5, 9, 61, 20261223));
    require(odd.h.bit_count % 2, "an odd number of columns");
    packed(odd, word_options(9, 16, 4, 1), {64}, "an odd number of columns");
  }
  // Cohorts without words: floating, int16 on waves of eight rows, a horizontal member beside vertical ones, configured refill;
  // a matrix without bits; and one whose words, 2n + e bytes for int8 and 3n + 2e for int16, leave less than one block a
  // multiprocessor in the L2 cache, two for int16.
  const Problem<float> f(word_graph(8));
  packed(f, word_options(8, 0, 8, 1), {}, "floating", 0);
  packed(f, word_options(8, 16, 8, 1), {}, "eight rows a wave", 0);
  auto mixed = word_options(8, 16, 1), refill = word_options(8, 8, 1), empty = word_options(8, 4, 1);
  std::ranges::copy(layered(f.h, 15, kVertical), mixed.members.begin() + 1);
  packed(f, mixed, {}, "mixed axes", 0);
  refill.gpu.member_refill_slots = 64;
  packed(f, refill, {}, "configured refill", 0);
  for (auto& one : empty.members) one.order = {0};
  expect(owner_of(PCM(1, 0, {0, 0}, {}), std::vector<float>{}, empty).execution_info(empty.gpu.chunk_shots).member_kernel != kWords, "words of no bits");
  const size_t share = card().l2 / (4 * card().sms);
  for (const auto& [bits, blocks] : {std::pair{8, 0}, {16, 1}, {16, 3}}) {
    const size_t third = share * (blocks == 3 ? 1 : 2) / 3;
    const PCM h = bits == 8 ? word_graph(8, int(share / (2 * 8 + 40) + 1)) : word_graph(16, int(third / (3 * 16 + 2 * 80)));
    const size_t n = size_t(h.bit_count), e = size_t(h.edge_count);
    require(share / (bits == 8 ? 2 * n + e : 3 * n + 2 * e) == size_t(blocks), "words in the L2 cache");
    const auto o = word_options(bits, 4, 1);
    const auto kernel = owner_of(h, std::vector<float>(n, 2.F), o, size_t(1) << 40).execution_info(o.gpu.chunk_shots).member_kernel;
    expect((kernel == kWords) == (blocks == 3), text("words of ", bits, " bits, ", blocks, " blocks a multiprocessor in the L2 cache"));
  }
  met.expect_met({"a failed shot", "a cutoff before the budget", "a later member wins", "a horizontal int8 member wins"});
}

// The least packed call of either form, whose failed shots hand on round minima (run launch-policy).
void packed_history(Tally& met) {
  for (bool words : {false, true}) {
    const Problem<float> f(words ? word_graph(8) : slot_graph(false));
    auto o = words ? word_options(8, 2, 1) : slot_options(f.h, 16, 2, 1);
    o.bp.max_iterations = 2;
    o.llr_history = LlrHistoryMode::RoundMinimum;
    auto owner = owner_of(f.h, f.prior, o);
    const size_t least = least_packed(owner, o, 4);
    expect(owner.execution_info(least).member_kernel == (words ? kWords : kSlots), "the least packed call");
    decode_rows(owner, f.targets, rows_of(f, o, met), least, "round minima of packed shots");
  }
}
