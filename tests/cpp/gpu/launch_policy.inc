// How a cohort is launched (run launch-policy): the route, the blocks, the workspaces, the threads a member and the kernel
// that a call reads back, from the sizes of the device, and the CPU's rows on each. Included once in member_refill.cpp.

std::string shape(GpuEnsembleRoute way, size_t blocks, size_t slots, int threads, GpuEnsembleMemberKernel kernel = kGeneric) {
  return text(gpu_ensemble_route_name(way), ", ", blocks, " blocks, ", slots, " workspaces, ", threads, " threads, ", gpu_ensemble_member_kernel_name(kernel));
}
std::string shape(const GpuEnsembleExecutionInfo& info) {
  return shape(info.route, info.blocks, info.workspace_slots, info.threads_per_member, info.member_kernel);
}
// The workspaces of member refill on this device, whole blocks a multiprocessor, without a cap and with tasks enough.
size_t refill_capacity(const Problem<float>& f, gpu::PipelineOptions<float> o) {
  o.gpu.member_refill_slots = kNoCap;
  const size_t slots = owner_of(f.h, f.prior, o).workspace_plan().refill_slots;
  require(slots && slots % card().sms == 0 && slots < o.gpu.chunk_shots * o.members.size(), "the workspaces of member refill");
  return slots;
}
// Vertical members behind one horizontal one.
Members with_one_horizontal(const PCM& h, Members members, unsigned seed) {
  members.front() = layered(h, 1, kHorizontal, seed).front();
  return members;
}

// One shot runs each member on a cluster of blocks: the size that the member's own decoder names, halved until every member
// has one at once (43 members stand just above a quarter of 170 multiprocessors), or less where the device holds less. Two
// and four shots keep clusters while the multiprocessors hold them all.
void policy_clusters(Tally& met) {
  const Problem<float> f(layer_graph(4, 256, 48, 20261005));
  for (int bits : {0, 16, 8}) for (size_t members : {2, 43}) {
    const auto tag = text("clusters, bits ", bits, " members ", members);
    auto o = recipe<float>(layer_members(4, 256, int(members)), 1, bits, 4);
    o.bp.max_iterations = 6;
    o.bp.min_sum_normalization = .75F;
    o.llr_history = LlrHistoryMode::RoundMinimum;
    auto alone = o;
    alone.gpu.cooperative_threads = 32;
    size_t blocks = size_t(BpDecoderGpu<float>(f.h, f.prior, o.bp, alone.gpu, o.members[0].order).staging_info().one_shot_cluster_blocks);
    auto owner = owner_of(f.h, f.prior, o);
    const auto one = owner.execution_info(1);
    if (!cluster_build()) {
      expect(blocks == 1 && one.threads_per_member <= 512, tag + ": a build without clusters");
      continue;
    }
    expect(blocks >= 4, tag + ": the decoder of a member earns a cluster");
    while (blocks > 1 && blocks * members > card().sms) blocks /= 2;
    const size_t size = size_t(one.threads_per_member) / 512;
    expect(one.route == kLoop && one.threads_per_block == 512 && size >= 2 && size <= blocks && std::has_single_bit(size) &&
               one.threads_per_member == int(size * 512) && one.blocks == size * members, tag + ": one shot, " + shape(one));
    const auto rows = rows_of(f, o, met);
    for (size_t t = 0; t < rows.size(); ++t) decode_rows(owner, f.targets, rows, 1, tag, nullptr, t);
    for (size_t shots : {2, 4}) {
      const auto few = owner.execution_info(shots);
      const size_t less = few.threads_per_block == 512 ? size_t(few.threads_per_member) / 512 : 1;
      expect(less <= size && std::has_single_bit(less) && (members > 2 || less > 1) && (less == 1 || shots * members * less <= card().sms) &&
                 few.blocks == shots * members * less, text(tag, ", shots ", shots, ": ", shape(few)));
      decode_rows(owner, f.targets, rows, shots, text(tag, ", shots ", shots));
    }
  }
}

// A task whose round reads more than its share of the L2 cache caps the blocks a multiprocessor at k, below what the
// kernel's registers allow. From 2 k tasks a multiprocessor on, or one above the workspaces if that is less, a call takes
// member refill on k blocks each; below it stays on the member loop.
void policy_l2_cap(Tally& met) {
  const size_t sms = card().sms, chunk = 96;
  const auto options = [&](int layers, int rows, int members, size_t shots) {
    auto o = recipe<float>(layer_members(layers, rows, members), 1, 0, shots);
    o.gpu.use_cuda_graph = false;
    o.gpu.member_threads = 128;
    return o;
  };
  const auto most = [&](const PCM& h) { return 2 * card().l2 / (sms * (4 * size_t(h.edge_count) + 5 * size_t(h.bit_count))); };
  const Problem<float> f(layer_graph(5, 600, 50, 20261006));
  const auto o = options(5, 600, 8, chunk);
  const size_t capacity = refill_capacity(f, o), groups = std::max<size_t>(most(f.h), 1) * sms;
  require(groups < capacity, "a graph whose rounds the L2 cache caps");
  const size_t edge = std::min(2 * groups, capacity + 1), below = (edge - 1) / 8, above = below + 1;
  const auto rows = rows_of(f, o, met);
  auto owner = owner_of(f.h, f.prior, o);
  expect_equal(shape(owner.execution_info(below)), shape(kLoop, below * 8, below, 128), "below the edge of the L2 cap");
  expect_equal(shape(owner.execution_info(above)), shape(kRefill, std::min(groups, above * 8), std::max<size_t>(8, capacity), 128), "at the edge of the L2 cap");
  for (size_t shots : {below, above}) decode_rows(owner, f.targets, rows, shots, "the edge of the L2 cap");

  // Four members meet the edge at a whole number of shots.
  const auto four = owner_of(f.h, f.prior, options(5, 600, 4, chunk));
  require(edge % 4 == 0 && chunk * 4 > edge, "four members at the edge");
  expect_equal(shape(four.execution_info(edge / 4 - 1)), shape(kLoop, edge - 4, edge / 4 - 1, 128), "four members below the edge");
  expect_equal(shape(four.execution_info(edge / 4)), shape(kRefill, std::min(groups, edge), std::min(capacity, chunk * 4), 128), "four members at the edge");

  // Lighter rounds, whose edge is one task above the workspaces: after a larger call neither side of it grows the memory.
  const Problem<float> g(layer_graph(4, 500, 30, 20261009));
  const auto light = options(4, 500, 8, 128);
  const size_t light_groups = most(g.h) * sms, within = capacity / 8;
  require(light_groups < capacity && 2 * light_groups > capacity, "a graph whose edge lies above the workspaces");
  auto capped = owner_of(g.h, g.prior, light);
  const auto light_rows = rows_of(g, light, met);
  decode_rows(capped, g.targets, light_rows, 128, "a call under the L2 cap");
  const size_t bytes = capped.device_workspace_bytes();
  expect_equal(shape(capped.execution_info(within + 1)), shape(kRefill, std::min(light_groups, (within + 1) * 8), capacity, 128), "a shot above the workspaces");
  expect_equal(shape(capped.execution_info(within)), shape(kLoop, within * 8, within, 128), "within the workspaces");
  for (size_t shots : {within + 1, within}) {
    decode_rows(capped, g.targets, light_rows, shots, "about the workspaces");
    expect_equal(capped.device_workspace_bytes(), bytes, "memory of a warm call about the workspaces");
  }

  // Each chunk of a call is launched by its own number of tasks.
  gpu::Pipeline<float> device(f.h, f.prior, o);
  const auto field = [&](const char* name) { return route(device, chunk + 10, name); };
  expect(field("admitted_chunk_shots") == std::to_string(chunk) && field("ensemble_plan.whole_shots") == std::to_string(chunk), "a plan that holds the chunk");
  const size_t cluster = field("tail.threads_per_block") == "512" ? std::stoull(field("tail.threads_per_member")) / 512 : 1;
  expect_equal(field("head.route") + ' ' + field("head.blocks") + ' ' + field("tail.route") + ' ' + field("tail.blocks"),
               text("member-refill ", std::min(groups, chunk * 8), " independent-members ", 80 * cluster), "a full chunk and a tail of ten shots");
  decode_rows(device, f.targets, rows, chunk + 10, "a full chunk and a tail");

  // A budget of the chunk's state alone cuts one call into launches of refill; the last, below the edge, stays on refill.
  auto limited = o;
  limited.gpu.chunk_shots = (capacity + 7) / 8 + 1;
  const auto whole = owner.workspace_plan();
  auto bounded = owner_of(f.h, f.prior, limited, limited.gpu.chunk_shots * (whole.shot_state_bytes + whole.shot_io_bytes));
  const auto plan = bounded.workspace_plan();
  require(plan.refill_shots > 1, "a budget of two shots of refill");
  const size_t shots = (below / plan.refill_shots + 1) * plan.refill_shots + 1;
  require(plan.whole_shots == limited.gpu.chunk_shots && shots <= plan.whole_shots && shots * 8 >= edge, "a call of several launches");
  expect_equal(shape(bounded.execution_info(shots)), shape(kRefill, std::min(groups, plan.refill_shots * 8), std::max<size_t>(8, capacity), 128), "a call that the budget cuts");
  expect_equal(bounded.execution_info(shots).launch_shots, plan.refill_shots, "shots a launch");
  decode_rows(bounded, f.targets, rows, shots, "a call that the budget cuts");
}

// Vertical members under the same cap take refill on the register window, at 256 threads, since as many of them still run at
// once; so does a cohort with a horizontal member. The configured width moves nothing.
void policy_vertical_cap(Tally& met) {
  const size_t sms = card().sms;
  const Problem<float> f(layer_graph(5, 600, 50, 20261008));
  require(4 * size_t(f.h.edge_count) + 5 * size_t(f.h.bit_count) > card().l2 / sms, "a round above its share of the L2 cache");
  auto o = recipe<float>(layered(f.h, 8, kVertical, 41), 1, 0, 128);
  const size_t shots = 2 * sms / 8 + 1, blocks = std::min(sms, shots * 8);
  auto owner = owner_of(f.h, f.prior, o);
  expect_equal(shape(owner.execution_info(shots)), shape(kRefill, blocks, std::max<size_t>(8, refill_capacity(f, o)), 256, kWindow), "vertical members under the L2 cap");
  decode_rows(owner, f.targets, rows_of(f, o, met), shots, "vertical members under the L2 cap");
  auto narrow = o;
  narrow.gpu.cooperative_threads = 64;
  configured_width_twin(owner_of(f.h, f.prior, narrow), owner, {1, shots}, "vertical members under the L2 cap");
  o.members = with_one_horizontal(f.h, o.members, 41);
  auto mixed = owner_of(f.h, f.prior, o);
  const auto info = mixed.execution_info(shots);
  expect(info.route == kRefill && info.member_kernel == kWindow && info.blocks == blocks, "mixed axes under the L2 cap: " + shape(info));
  decode_rows(mixed, f.targets, rows_of(f, o, met), shots, "mixed axes under the L2 cap");
}

// Which cohorts take the register window, on the member loop and on refill with one and two blocks: vertical members at any
// K, unless a column has ten edges; with a horizontal member at K = 1 alone.
void policy_window(Tally& met) {
  const auto f = cutoff_problem<float>();
  const PCM ten = degree_graph(16, 10, [](int) { return 10; });
  for (int width : {128, 256}) for (int k : {1, 4}) for (size_t slots : {1, 2}) {
    auto o = recipe<float>(layered(f.h, 4, kVertical), k, 0, 8);
    o.member_min_sum_normalizations = {.5F, .75F, .875F, 1.F};
    o.gpu.cooperative_threads = o.gpu.member_threads = width;
    o.gpu.member_refill_slots = slots;
    auto owner = owner_of(f.h, f.prior, o);
    expect_equal(shape(owner.execution_info(7)), shape(kRefill, slots, 4, width, kWindow), "vertical members on refill");
    decode_rows(owner, f.targets, rows_of(f, o, met), 7, "vertical members on refill");
    o.members = layered(ten, 4, kVertical);
    expect_equal(shape(owner_of(ten, std::vector<float>(16, 1.F), o).execution_info(7)), shape(kRefill, slots, 4, width), "ten edges a column on refill");
  }
  auto members = SerialScheduleEnsemble<float>::generate_members(f.h, 1, 69, {kHorizontal});
  for (auto& one : SerialScheduleEnsemble<float>::generate_members(f.h, 7, 69, {kVertical})) members.push_back(std::move(one));
  for (int k : {1, 2}) for (bool refill : {false, true}) {
    auto o = recipe<float>(members, k);
    o.gpu.member_threads = 128;
    o.gpu.member_refill_slots = refill;
    auto owner = owner_of(f.h, f.prior, o);
    const auto rows = rows_of(f, o, met);
    for (size_t shots : {1, 64}) {
      const bool groups = refill && shots > 1;
      expect_equal(shape(owner.execution_info(shots)), shape(groups ? kRefill : kLoop, groups ? 1 : shots * 8, groups ? 8 : shots, 128, k == 1 ? kWindow : kGeneric), "mixed axes");
      decode_rows(owner, f.targets, rows, shots, text("mixed axes, K ", k, " refill ", refill));
    }
  }
}

// The threads a member. A launch starts at the width of its waves: twice the widest one of the vertical members, or 32 a row
// of the horizontal ones, a power of two. It widens up to 256 while no fewer members run at once, so that a small launch
// takes 256 and one shot 512 where the device's blocks hold them.
void policy_widths(Tally& met) {
  const auto options = [](Members members, int bits = 0, int k = 1) { return recipe<float>(std::move(members), k, bits, 8); };
  const auto decode = [&](const Problem<float>& f, const gpu::PipelineOptions<float>& o, const std::string& tag) {
    auto owner = owner_of(f.h, f.prior, o);
    const auto rows = rows_of(f, o, met);
    for (size_t shots : {1, 8}) decode_rows(owner, f.targets, rows, shots, tag);
    return std::pair{owner.execution_info(1), owner.execution_info(8)};
  };
  // Horizontal rows of 40 edges, six and three a wave, take warps; rows of six edges take threads.
  const Problem<float> busy(layer_graph(6, 6, 40, 20261007)), thin(layer_graph(6, 3, 40, 20261007)), sparse(layer_graph(6, 6, 6, 20261007));
  for (int bits : {0, 16, 8}) for (int threads : {128, 256}) {
    int widest = 0;
    for (const auto* f : {&busy, &thin, &sparse}) {
      auto o = options(layer_members(6, f == &thin ? 3 : 6, 4), bits);
      o.gpu.cooperative_threads = threads;
      const auto tag = text("widths, horizontal, bits ", bits, " edges ", f->h.edge_count);
      const auto [one, batch] = decode(*f, o, tag);
      if (f == &busy) widest = one.threads_per_member;
      expect((widest == 512 || widest == 256) && one.threads_per_member == (f == &sparse ? 256 : widest) && one.finalizer_threads == one.threads_per_member &&
                 one.threads_per_block == one.threads_per_member && one.route == kLoop && one.blocks == 4, tag + ": one shot, " + shape(one));
      expect(batch.route == kLoop && batch.threads_per_member == 256, tag + ": a batch, " + shape(batch));
    }
  }
  const auto wave_width = [&](const Problem<float>& f, const Members& members) {
    return std::clamp(int(std::bit_ceil(unsigned(2 * widest_wave(f.h, members)))), 32, 128);
  };
  const Problem<float> narrow(degree_graph(64, 40, nine_edges)), middle(layer_graph(4, 24, 12, 20261008)), wide(layer_graph(4, 64, 12, 20261008));
  // A launch that fills the device takes the width at which most of its members run at once, from the wave's width on.
  const auto filled = [&](const Problem<float>& f, gpu::PipelineOptions<float> o, int wave) {
    o.gpu.chunk_shots = 2048;
    const bool refill = o.members.front().axis == kVertical;
    const auto running = [&](int width) {
      auto pinned = o;
      pinned.gpu.member_threads = width;
      const auto owner = owner_of(f.h, f.prior, pinned);
      return refill ? owner.execution_info(2048).blocks : std::min(2048 * o.members.size(), owner.workspace_plan().member_slots);
    };
    int want = wave;
    while (want < 256 && running(2 * want) && running(2 * want) >= running(want)) want *= 2;
    auto owner = owner_of(f.h, f.prior, o);
    const auto info = owner.execution_info(2048);
    expect(info.route == (refill ? kRefill : kLoop) && info.threads_per_member == want, text("a full launch, wants ", want, ": ", shape(info)));
    decode_rows(owner, f.targets, rows_of(f, o, met), 2048, "a full launch");
    return want;
  };
  for (const auto* f : {&narrow, &middle, &wide}) {
    const Members vertical = layered(f->h, 4, kVertical);
    for (const auto& [bits, k, mixed] : {std::tuple{0, 1, false}, {0, 4, false}, {0, 1, true}, {16, 1, false}, {8, 1, false}}) {
      const auto [one, batch] = decode(*f, options(mixed ? with_one_horizontal(f->h, vertical, 69) : vertical, bits, k), text("widths, vertical, bits ", bits));
      for (const auto& info : {one, batch}) expect(info.threads_per_member == 256 && info.member_kernel == (bits ? kGeneric : kWindow), "widths, vertical: " + shape(info));
    }
    met(text("waves for ", wave_width(*f, vertical), " threads"));
    filled(*f, options(vertical), wave_width(*f, vertical));
    // Three workspaces cycle a batch at 256 threads.
    auto capped = options(vertical);
    capped.gpu.member_refill_slots = 3;
    auto owner = owner_of(f->h, f->prior, capped);
    const auto info = owner.execution_info(8);
    expect(info.route == kRefill && info.blocks == 3 && info.threads_per_member == 256, "three workspaces: " + shape(info));
    decode_rows(owner, f->targets, rows_of(*f, capped, met), 8, "three workspaces");
  }
  expect_equal(filled(Problem<float>(layer_graph(6, 2, 40, 20261007)), options(layer_members(6, 2, 4)), 64), 64, "a full launch of two rows a wave");
  {
    // Refill that a budget plans keeps the width of its waves, since at twice that width fewer members run at once.
    auto o = options(layered(middle.h, 4, kVertical));
    o.gpu.chunk_shots = 2048;
    const int wave = wave_width(middle, o.members);
    const auto plan = owner_of(middle.h, middle.prior, o).workspace_plan();
    const size_t slots = refill_capacity(middle, o), launch = slots / 2;
    auto wider = o;
    wider.gpu.member_threads = 2 * wave;
    require(refill_capacity(middle, wider) < slots && launch + 1 < o.gpu.chunk_shots, "fewer workspaces at twice the width");
    auto owner = owner_of(middle.h, middle.prior, o, std::max<size_t>(4, slots) * (plan.shot_state_bytes / 4) +
                                                         launch * 4 * size_t(middle.h.bit_count) * (sizeof(float) + 1) + o.gpu.chunk_shots * plan.shot_io_bytes);
    const auto info = owner.execution_info(launch);
    expect(info.route == kRefill && info.launch_shots == launch && info.blocks == slots && info.threads_per_member == wave, "refill that a budget plans: " + shape(info));
    decode_rows(owner, middle.targets, rows_of(middle, o, met), launch, "refill that a budget plans");
  }
  // A check after every layer keeps the configured width.
  auto every = options(layer_members(6, 6, 4));
  every.convergence_check = kEveryLayer;
  for (int threads : {128, 256}) {
    every.gpu.cooperative_threads = threads;
    expect_equal(owner_of(busy.h, busy.prior, every).execution_info(8).threads_per_member, threads, "widths under a check after every layer");
  }
  // member_threads pins the width, but not the cluster of one shot, and is refused where it would set nothing.
  for (int pin : {32, 64, 128, 256}) for (bool vertical : {false, true}) {
    const auto& f = vertical ? middle : busy;
    auto o = options(vertical ? layered(f.h, 4, kVertical) : layer_members(6, 6, 4));
    o.gpu.member_threads = pin;
    const auto [one, batch] = decode(f, o, "widths by member_threads");
    expect(one.threads_per_member == pin && batch.threads_per_member == pin, text("member_threads ", pin, ": ", shape(one), "; ", shape(batch)));
  }
  {
    const Problem<float> f(layer_graph(4, 256, 48, 20261005));
    const size_t full = card().sms;
    auto o = recipe<float>(layer_members(4, 256, 2), 1, 0, full);
    o.gpu.member_threads = 64;
    const auto owner = owner_of(f.h, f.prior, o);
    if (!cluster_build()) expect(owner.execution_info(1).threads_per_member <= 512, "a build without clusters");
    else expect(owner.execution_info(1).threads_per_block == 512 && owner.execution_info(1).threads_per_member > 512 && owner.execution_info(8).threads_per_member > 512 &&
                    owner.execution_info(full).launch_shots == full && owner.execution_info(full).threads_per_member == 64, "member_threads beside clusters");
  }
  for (int pin : {16, 48, 512}) {
    auto o = options(layer_members(6, 6, 4));
    o.gpu.member_threads = pin;
    expect_refusal([&] { owner_of(busy.h, busy.prior, o); }, "CUDA member_threads must be 0 or a power of two in [32, 256]", "member_threads");
  }
  every.gpu.member_threads = 64;
  auto one = options(layer_members(6, 6, 1));
  one.gpu.member_threads = 64;
  for (const auto* o : {&every, &one})
    expect_refusal([&] { gpu::Pipeline<float>(busy.h, busy.prior, *o); }, "CUDA member_threads pins the members of a cohort", "member_threads");
}

// The register window reads less of a round than the generic update, so that the L2 cache may cap the one and not the other.
// Vertical members then stay on the member loop up to their workspaces and refill above, at each K. With a horizontal member
// the window runs on the blocks of the generic launch for a call within two waves of the member loop, and on the member loop
// above.
void policy_window_grids(Tally& met) {
  const auto [sms, l2] = card();
  const size_t generic_row = 4 * (3 * 4 * 25 + 25) + 25 + 4 * sizeof(bp::RowSummary<float>);
  const int layer = int(std::min<size_t>(200, l2 / sms / (2 * generic_row)));  // at most two generic rounds a multiprocessor
  const Problem<float> f(layer_graph(4, layer, 25, 20261009));
  const size_t n = size_t(f.h.bit_count), e = size_t(f.h.edge_count), summaries = size_t(f.h.check_count) * sizeof(bp::RowSummary<float>);
  const auto rounds = [&, sms = sms, l2 = l2](size_t bytes) { return l2 / (sms * bytes); };
  const size_t window = rounds(4 * (e + n) + n + summaries), generic = rounds(4 * (3 * e + n) + n);
  require(window >= 4 && generic >= 1 && generic <= 2 && generic == rounds(4 * (3 * e + n) + n + summaries), "a graph that parts the two caps");
  const size_t shots = 64;
  auto o = recipe<float>(layered(f.h, 16, kVertical, 41), 1, 0, shots);
  require(widest_wave(f.h, o.members) >= 64, "waves for 128 threads");
  for (int k : {1, 2, 4}) {
    auto at_k = o;
    at_k.correction_limit = k;
    at_k.gpu.chunk_shots = 4 * shots;
    auto owner = owner_of(f.h, f.prior, at_k);
    const auto plan = owner.workspace_plan();
    const size_t within = plan.refill_slots / 16, two_waves = 2 * plan.member_slots / 16;
    require(within && two_waves + 1 < at_k.gpu.chunk_shots, "calls on both sides of the workspaces");
    const auto rows = rows_of(f, at_k, met);
    for (size_t call : {within, within + 1, two_waves + 1, at_k.gpu.chunk_shots}) {
      const bool refill = call * 16 > plan.refill_slots;
      const auto info = owner.execution_info(call);
      expect(info.route == (refill ? kRefill : kLoop) && info.member_kernel == kWindow && (refill || info.blocks == call * 16), text("vertical window, K ", k, " shots ", call, ": ", shape(info)));
      decode_rows(owner, f.targets, rows, call, text("vertical window, K ", k));
    }
  }
  o.members = with_one_horizontal(f.h, o.members, 41);
  o.gpu.chunk_shots = 4 * shots;
  auto mixed = owner_of(f.h, f.prior, o);
  auto large = o;
  large.gpu.chunk_shots = 4096;
  const size_t blocks = refill_capacity(f, large) / sms, two_waves = 2 * mixed.workspace_plan().member_slots / 16;
  require(window >= blocks && two_waves * 16 >= 2 * generic * sms && two_waves < o.gpu.chunk_shots, "a window that the L2 cache does not cap");
  const auto near = mixed.execution_info(two_waves), far = mixed.execution_info(two_waves + 1);
  const bool planned = mixed.workspace_plan().refill_slots;  // none where the window holds its own blocks
  expect(near.member_kernel == kWindow && near.route == (planned ? kRefill : kLoop) && near.blocks == (planned ? std::min(generic, blocks) * sms : two_waves * 16),
         "mixed window within two waves: " + shape(near));
  expect(far.member_kernel == kWindow && far.route == kLoop && far.blocks == (two_waves + 1) * 16, "mixed window above two waves: " + shape(far));
  const auto rows = rows_of(f, o, met);
  for (size_t call : {two_waves, two_waves + 1}) decode_rows(mixed, f.targets, rows, call, "mixed window");
  o.gpu.cooperative_threads = o.gpu.member_threads = 256;
  o.gpu.member_refill_slots = 2 * sms;
  auto pinned = owner_of(f.h, f.prior, o);
  const auto info = pinned.execution_info(shots);
  expect(info.route == kRefill && info.blocks == 2 * sms && info.threads_per_member == 256 && (info.member_kernel == kGeneric || info.member_kernel == kWindow),
         "mixed axes at 256 threads: " + shape(info));
  decode_rows(pinned, f.targets, rows, shots, "mixed axes at 256 threads");
}

// One shot of a horizontal cohort gives each row of a wave two warps where the block has them, on six rows a wave or on four.
// It publishes what one warp a row does, equal minima (priors are sixteenths), priors above the bound of a message and int8
// posteriors at their ceiling included. A first arrival may choose another member and must prove its syndrome.
void policy_paired(Tally& met) {
  struct Fixture { int bits; float scale; int budget; };
  for (const Fixture& x : {Fixture{0, 1, 5}, {0, std::ldexp(1.F, 100), 5}, {16, 1, 5}, {8, 1, 5}, {8, 8, 30}})
    for (int k : {1, 2}) for (auto cutoff : {GpuMemberCutoff::CompleteRound, GpuMemberCutoff::Arrival}) {
      const auto tag = text("two warps a row, bits ", x.bits, " scale ", x.scale, " K ", k, " cutoff ", int(cutoff));
      for (const auto& [rows, threads] : {std::pair{6, 0}, {4, 0}, {4, 256}}) {
        Problem<float> f(layer_graph(6, rows, 40, 20261007));
        for (auto& value : f.prior) value *= x.scale;
        auto o = recipe<float>(layer_members(6, rows, 4), k, x.bits, 8);
        o.member_cutoff = cutoff;
        o.bp.max_iterations = x.budget;
        o.gpu.member_threads = threads;
        if (x.bits) o.llr_history = LlrHistoryMode::RoundMinimum;
        auto paired = owner_of(f.h, f.prior, o);
        if (!paired.execution_info(1).paired_rows && !threads) continue;  // fewer rows, then the narrower block
        o.gpu.paired_rows = false;
        auto plain = owner_of(f.h, f.prior, o);
        expect(paired.execution_info(1).paired_rows && !paired.execution_info(8).paired_rows && !plain.execution_info(1).paired_rows, tag + ": which calls pair");
        const bool arrival = cutoff == GpuMemberCutoff::Arrival;
        const auto want = arrival || x.scale != 1 ? std::vector<Expected<float>>{} : rows_of(f, o, met);
        for (size_t t = 0; t < f.targets.size(); ++t) {
          const auto call = call_of(paired, f.targets[t], 1);
          if (arrival) expect(!call.converged[0] || syndrome_of(f.h, call.output) == f.targets[t], tag + ": syndrome");
          else expect(call == call_of(plain, f.targets[t], 1), tag);
          if (!want.empty()) decode_rows(paired, f.targets, want, 1, tag, nullptr, t);
        }
        break;
      }
    }
}

// The rows of round minima. A failed shot hands on the mean of those of members 0 and 1, on each entry: one shot and a batch,
// K = 1, 2 and all under both cutoffs, refill with one workspace and with a wide join, one member; in every format. The rows
// differ from those of the last round. `bounded` takes the integer stores alone, with few calls.
template <class T> void policy_history(bool bounded, Tally& met) {
  const Problem<T> f(layer_graph(6, 6, 40, 20261007));
  const size_t wide = 2 * card().sms + 3;
  struct Case { GpuMemberCutoff cutoff; int k, members; bool refill; };
  constexpr auto round = GpuMemberCutoff::CompleteRound, arrival = GpuMemberCutoff::Arrival;
  const std::vector<Case> every{{round, 1, 4, false}, {round, 4, 4, false}, {arrival, 4, 4, false}, {round, 1, 4, true}, {round, 1, 1, false}},
      more{{round, 1, 2, false}, {round, 2, 4, false}, {arrival, 1, 4, false}, {round, 2, 4, true}, {arrival, 1, 4, true}, {arrival, 2, 4, false},
           {arrival, 2, 4, true}, {round, 4, 4, true}};
  for (int bits : stores<T>()) for (bool vertical : {false, true}) for (const auto* cases : {&every, &more}) for (const Case& c : *cases) {
    if (bits ? c.members == 1 : bounded || vertical || cases == &more) continue;
    const auto tag = text("round minima, bits ", bits, " vertical ", vertical, " cutoff ", int(c.cutoff), " K ", c.k, " members ", c.members, " refill ", c.refill);
    auto o = recipe<T>(vertical ? layered(f.h, c.members, kVertical) : layer_members(6, 6, c.members), c.k, bits, c.refill ? wide : 8);
    o.member_cutoff = c.cutoff;
    o.gpu.member_refill_slots = c.refill;
    auto last = owner_of(f.h, f.prior, o);
    o.llr_history = LlrHistoryMode::RoundMinimum;
    auto owner = owner_of(f.h, f.prior, o);
    expect(!c.refill || owner.execution_info(8).route == kRefill, tag + ": route");
    auto complete = o;  // the failed shots of an arrival cohort are those of the complete round
    if (c.k < c.members) complete.member_cutoff = round;
    const auto rows = rows_of(f, complete, met);
    bool moved = false;
    const auto call = [&](size_t shots, size_t first) {
      const Row input = cycled(f.targets, shots, first);
      const auto got = call_of(owner, input, shots), other = call_of(last, input, shots);
      for (size_t shot = 0; shot < shots; ++shot) {
        const auto& row = rows[(first + shot) % rows.size()];
        expect(bool(got.converged[shot]) == row.converged, tag + ": convergence");
        if (row.converged) continue;
        const auto posterior = cut(got.posterior, shot, row.posterior.size());
        expect(close(posterior, row.posterior), tag + ": the row of a failed shot");
        moved |= posterior != cut(other.posterior, shot, row.posterior.size());
      }
    };
    for (size_t t = 0; t < (bounded ? 1 : rows.size()); ++t) call(1, t);
    call(8, 0);
    if (c.refill && !bounded) call(wide, 0);
    expect(bounded || moved, tag + ": the rows are those of the last round");
  }
}
// Those rows count in a budget: one that holds a chunk of whole launches without them holds fewer shots a launch with them,
// and publishes the same.
void policy_history_budget() {
  const Problem<float> f(layer_graph(6, 6, 40, 20261007));
  for (int bits : {0, 16, 8}) for (size_t chunk : {64, 512}) for (auto history : {LlrHistoryMode::Final, LlrHistoryMode::RoundMinimum}) {
    auto o = recipe<float>(layer_members(6, 6, 2), 1, bits, chunk);
    const auto plan = owner_of(f.h, f.prior, o).workspace_plan();
    o.llr_history = history;
    auto wide = owner_of(f.h, f.prior, o), tight = owner_of(f.h, f.prior, o, chunk * (plan.shot_state_bytes + plan.shot_io_bytes) + 1);
    const auto tag = text("round minima in a budget, bits ", bits, " chunk ", chunk, " history ", int(history));
    expect((tight.workspace_plan().whole_shots == chunk) == (history == LlrHistoryMode::Final) && tight.workspace_plan().whole_shots <= chunk, tag + ": plan");
    const Row input = cycled(f.targets, chunk);
    expect(call_of(wide, input, chunk) == call_of(tight, input, chunk), tag);
  }
}
void packed_history(Tally& met);  // packed_shots.inc

void run_launch_policy(bool bounded) {
  Tally met;
  policy_history<float>(bounded, met);
  packed_history(met);
  if (bounded) return;
  policy_history<double>(false, met);
  policy_history_budget();
  policy_clusters(met);
  policy_l2_cap(met);
  policy_vertical_cap(met);
  policy_window(met);
  policy_widths(met);
  policy_window_grids(met);
  policy_paired(met);
  met.expect_met({"a failed shot", "a later member wins", "waves for 32 threads", "waves for 64 threads", "waves for 128 threads"});
}
