// The SECS row, a further row that a failed shot hands to a repair (runs secs and secs-capped): the sum over the members of
// what each adds to the priors at its round s. It agrees with the terms of the CPU's members, and is the same in every byte
// for a batch, one shot, refill, smaller chunks and packed shots. Included once in member_refill.cpp.

// Decodes `shots` targets, `at_once` a launch, and reads the further rows of each shot: SECS, the first two members' last
// rows, and that of all members.
struct Further : Call<float> { std::vector<float> rows[3]; };
Further further_call(SerialScheduleEnsembleGpu<float>& owner, const Rows& targets, size_t shots, size_t at_once) {
  const size_t n = size_t(owner.bit_count());
  Further all;
  gpu::Stream stream;
  gpu::Buffer<uint8_t> input, output, converged;
  gpu::Buffer<float> posterior, further;
  gpu::Buffer<int> rounds, selected;
  output.reserve(at_once * n), posterior.reserve(at_once * n), further.reserve(3 * at_once * n);
  converged.reserve(at_once), rounds.reserve(at_once), selected.reserve(at_once);
  for (size_t first = 0; first < shots; first += at_once) {
    const size_t count = std::min(at_once, shots - first);
    const Row flat = cycled(targets, count, first);
    input.upload(flat.data(), flat.size(), stream);
    gpu::check(cudaMemsetAsync(further.data(), 0xFF, 3 * count * n * sizeof(float), stream), "set the further rows to no number");
    owner.decode_device(input.data(), output.data(), posterior.data(), converged.data(), rounds.data(), selected.data(), count, stream,
                        nullptr, nullptr, 0, further.data());
    const auto append = [&](auto& to, const auto* from, size_t size) {
      const size_t old = to.size();
      to.resize(old + size);
      gpu::check(cudaMemcpyAsync(to.data() + old, from, size * sizeof(*from), cudaMemcpyDeviceToHost, stream), "read a row");
    };
    append(all.output, output.data(), count * n);
    append(all.posterior, posterior.data(), count * n);
    append(all.selected, selected.data(), count);
    for (size_t kind : {0, 1, 2}) append(all.rows[kind], further.data() + kind * count * n, count * n);
    stream.synchronize();
  }
  return all;
}
// The first `shots` shots of both agree in every byte of what a repair reads. Returns how many of them fail.
size_t expect_same_further(const Further& a, const Further& b, size_t shots, const std::string& tag) {
  const size_t n = a.output.size() / a.selected.size();
  size_t failed = 0;
  for (size_t shot = 0; shot < shots; ++shot) {
    bool same = a.selected[shot] == b.selected[shot] && cut(a.output, shot, n) == cut(b.output, shot, n);
    if (a.selected[shot] == -1 && ++failed)
      for (size_t kind : {0, 1, 2}) same = same && same_bits(cut(a.rows[kind], shot, n), cut(b.rows[kind], shot, n));
    expect(same, text(tag, ", shot ", shot, ": further rows"));
  }
  return failed;
}

// The CPU's SECS rows: each member alone up to its round s, its terms summed on their grid. A shot counts where the row of the
// first two members agrees with the CPU's too, since the order of a sum may move a posterior.
void expect_secs(const PCM& h, const std::vector<float>& prior, const gpu::PipelineOptions<float>& o, const Rows& targets, const Further& got, const std::string& tag) {
  const size_t n = prior.size();
  auto one = o;
  one.correction_limit = 1;
  one.llr_history = LlrHistoryMode::Final;
  one.bp.max_iterations = ensemble_detail::secs_round(o.bp.max_iterations);
  std::vector<std::vector<Expected<float>>> members;
  for (const auto& each : o.members) one.members = {each}, members.push_back(cpu_rows(h, prior, one, targets));
  const auto options = [&] { auto cpu = cpu_options(o); return cpu.llr_history = o.llr_history, cpu; }();
  SerialScheduleEnsemble<float> twin(h, BpChannelInput<float>::from_llrs(prior), o.members, options);
  const auto within = [](const std::vector<float>& a, const std::vector<float>& b, float bound) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [&](float x, float y) { return std::abs(x - y) <= bound; });
  };
  size_t held = 0, other = 0;
  for (size_t t = 0; t < targets.size(); ++t) {
    if (got.selected[t] != -1) continue;
    twin.decode(targets[t]);
    if (twin.last_converged() || !within(twin.last_aggregate_llrs(), cut(got.posterior, t, n), 1e-4F)) {
      ++other;
      continue;
    }
    std::vector<int> sums(n);
    for (const auto& rows : members) ensemble_detail::secs_add_deficits(sums.data(), rows[t].posterior.data(), prior.data(), n, 1);
    std::vector<float> want;
    for (size_t bit = 0; bit < n; ++bit) want.push_back(ensemble_detail::secs_value(prior[bit], sums[bit], int(o.members.size())));
    expect(within(want, cut(got.rows[0], t, n), 1.5F * std::ldexp(1.F, -9) + 1e-4F), text(tag, ", shot ", t, ": SECS row"));
    ++held;
  }
  expect(held && other * 10 <= held + other, text(tag, ": ", held, " rows held, ", other, " others"));
}
// Syndromes of errors on seven bits in a hundred, on which most shots of a code of weight three fail.
Rows noisy_targets(const PCM& h, unsigned seed, size_t count) {
  std::mt19937 rng(seed);
  Rows targets;
  while (targets.size() < count) {
    Row error(size_t(h.bit_count));
    for (auto& bit : error) bit = rng() % 100 < 7;
    const Row target = syndrome_of(h, error);
    if (std::ranges::count(target, 1)) targets.push_back(target);
  }
  return targets;
}
SerialScheduleEnsembleGpu<float> secs_owner(const PCM& h, const std::vector<float>& prior, const gpu::PipelineOptions<float>& o, size_t budget = 0) {
  return owner_of(h, prior, o, budget, SerialEnsembleFailureAggregate::Both);
}

// `bounded`: fewer targets, and neither the integer stores nor the repair queue of several chunks.
void run_secs(bool bounded) {
  const PCM h = weight_three_pcm(150, 300, 20261008);
  std::mt19937 rng(18);
  const auto prior = random_priors<float>(rng, h.bit_count, 40, -8, 16);
  const Rows targets = noisy_targets(h, 19, bounded ? 64 : 400);
  const size_t shots = targets.size();
  const auto options = [&](int members, std::vector<SerialEnsembleAxis> axes) {
    auto o = recipe<float>(SerialScheduleEnsemble<float>::generate_members(h, members, 7, axes), 1, 0, 2048);
    o.gpu.use_cuda_graph = false;
    return o;
  };
  for (const auto& [axis, budget, k] : {std::tuple{kHorizontal, 5, 1}, {kVertical, 5, 1}, {kVertical, 1, 1}, {kHorizontal, 5, 16}, {kVertical, 5, 16}}) {
    const auto tag = text("SECS, vertical ", axis == kVertical, " budget ", budget, " K ", k);
    auto o = options(16, {axis});
    o.bp.max_iterations = budget;
    o.correction_limit = k;
    o.llr_history = LlrHistoryMode::RoundMinimum;
    auto owner = secs_owner(h, prior, o);
    const auto batch = further_call(owner, targets, shots, shots);
    expect_secs(h, prior, o, targets, batch, tag);
    expect_same_further(batch, further_call(owner, targets, shots, 1), shots, tag + ", one shot");
    auto refill = o, chunked = o;
    refill.gpu.member_refill_slots = 24;
    chunked.gpu.chunk_shots = 256;
    auto refilled = secs_owner(h, prior, refill), small = secs_owner(h, prior, chunked);
    expect(refilled.execution_info(shots).route == kRefill, tag + ", refill: route");
    expect_same_further(batch, further_call(refilled, targets, shots, shots), shots, tag + ", refill");
    expect_same_further(batch, further_call(small, targets, shots, 256), shots, tag + ", chunks");
  }
  // A failed shot's four rows are repaired together, a chunk at once, in a queue of 66 rounded up to whole shots, or in the
  // queue that the decoder plans over several chunks: the same corrections from as many solves.
  {
    auto o = options(16, {});
    o.repair = gpu::Repair::Lsd;
    o.gpu.chunk_shots = 128;
    o.failure_aggregate = SerialEnsembleFailureAggregate::Both;
    gpu::Pipeline<float> planned(h, prior, o);
    o.repair_batch_shots = 0;
    gpu::Pipeline<float> chunk(h, prior, o);
    o.repair_batch_shots = 66;
    gpu::Pipeline<float> queued(h, prior, o);
    expect(queued.options().failure_aggregate == SerialEnsembleFailureAggregate::Both && queued.options().repair_batch_shots == 68 &&
               queued.inference_record().fingerprint() == chunk.inference_record().fingerprint(), "SECS, a queue by request");
    if (!bounded) expect(route(chunk, shots, "repair_owner_chunk_shots") == "512" && route(planned, shots, "host_repair_accumulation") == "1", "SECS, a queue by plan");
    const auto want = call_of(chunk, joined(targets), shots);
    for (auto* device : {&queued, &planned}) {
      if (bounded && device == &planned) continue;
      expect(call_of(*device, joined(targets), shots).output == want.output && device->repair_invocations() == chunk.repair_invocations(), "SECS, a queue's corrections");
      expect(bounded || device->repair_batch_flushes() > 0, "SECS, a queue that is used");
    }
  }
  // On an integer store round minima move the published row of a failed shot, and no further row.
  for (int bits : {16, 8}) for (auto axis : {kHorizontal, kVertical}) for (int k : {1, 2, 4}) for (size_t slots : {0, 2}) {
    if (bounded) break;
    const auto tag = text("SECS, bits ", bits, " vertical ", axis == kVertical, " K ", k, " slots ", slots);
    auto o = options(4, {axis});
    o.correction_limit = k;
    o.gpu.message_bits = bits;
    o.gpu.fractional_bits = bits == 8 ? 2 : 6;
    o.gpu.member_refill_slots = slots;
    auto last = secs_owner(h, prior, o);
    o.llr_history = LlrHistoryMode::RoundMinimum;
    auto minima = secs_owner(h, prior, o);
    const auto a = further_call(minima, targets, shots, shots), b = further_call(last, targets, shots, shots);
    expect_same_further(a, b, shots, tag + ", round minima");
    expect_same_further(further_call(minima, targets, 32, 1), further_call(minima, targets, 32, 32), 32, tag + ", one shot");
    bool moved = false;
    for (size_t shot = 0; shot < shots; ++shot) moved |= a.selected[shot] == -1 && !same_bits(cut(a.posterior, shot, prior.size()), cut(b.posterior, shot, prior.size()));
    expect(moved, tag + ": round minima that move a row");
  }
  // At K = 2 one shot gives a row two warps under the arrival cutoff, not under the complete round.
  for (int rows : {6, 4}) {
    const Problem<float> f(layer_graph(6, rows, 40, 20261007));
    auto o = recipe<float>(layer_members(6, rows, 4), 2, 8);
    o.llr_history = LlrHistoryMode::RoundMinimum;
    if (rows == 4) o.gpu.member_threads = 256;
    expect(!secs_owner(f.h, f.prior, o).execution_info(1).paired_rows, "SECS, two warps a row under the complete round");
    o.member_cutoff = GpuMemberCutoff::Arrival;
    const bool paired = secs_owner(f.h, f.prior, o).execution_info(1).paired_rows;
    if (rows == 6 && !paired) continue;  // the device's block is narrower: four rows
    expect(paired, "SECS, two warps a row under arrival");
    break;
  }
  if (bounded) return;
  for (int form : {0, 8, 16}) {  // int16 slots, words of int8 and of int16
    const Problem<float> f(form ? word_graph(form) : slot_graph(false));
    const auto o = form ? word_options(form, 16, 1) : slot_options(f.h, 16, 16, 1);
    auto owner = secs_owner(f.h, f.prior, o);
    const size_t many = o.gpu.chunk_shots;
    expect(owner.execution_info(many).member_kernel == (form ? kWords : kSlots), "SECS, packed shots");
    const auto packed = further_call(owner, f.targets, many, many), single = further_call(owner, f.targets, f.targets.size(), 1);
    expect(expect_same_further(single, packed, f.targets.size(), text("SECS, packed shots, form ", form)) > 0, "SECS, a packed shot that fails");
  }
}

// Where the register window with the SECS row holds at most half the blocks that a launch of refill asks for, the launch
// takes the twin compiled for fewer registers. The probe makes this so on any device. Its rows are those of one shot, which
// runs the member loop; and an owner whose budget cuts its calls below the threshold takes the usual entry.
void run_secs_capped(bool bounded) {
  struct Probe {
    Probe() { secs_uncapped_resident_probe = 1; }
    ~Probe() { secs_uncapped_resident_probe = 0; }
  } probe;
  for (const auto& [degree, shots] : bounded ? std::vector<std::pair<int, size_t>>{{4, 22}, {4, 24}, {4, 28}, {4, 32}, {4, 40}, {4, 48}}
                                             : std::vector<std::pair<int, size_t>>{{4, 48}, {4, 64}, {5, 64}}) {
    const PCM h = degree_graph(10496, 252, degree == 4 ? [](int) { return 4; } : [](int) { return 5; });
    const size_t n = size_t(h.bit_count);
    std::mt19937 rng(19);
    const auto prior = random_priors<float>(rng, h.bit_count, 40, -8, 16);
    auto o = recipe<float>(SerialScheduleEnsemble<float>::generate_members(h, 16, 7, {kVertical}), 1, 0, 2048);
    o.bp.max_iterations = 2;
    o.gpu.use_cuda_graph = false;
    auto owner = secs_owner(h, prior, o);
    const auto info = owner.execution_info(shots);
    if (!info.member_register_cap || info.route != kRefill) continue;
    const Rows targets = noisy_targets(h, 19, shots);
    const size_t compared = bounded ? 4 : 16;
    expect(expect_same_further(further_call(owner, targets, compared, 1), further_call(owner, targets, shots, shots), compared, "SECS, fewer registers") > 0,
           "SECS, fewer registers: a shot that fails");
    const size_t threshold = 2 * size_t(info.secs_uncapped_resident) * card().sms, launch = (threshold - 1) / 16, call = 2 * launch + 8;
    const auto plan = owner.workspace_plan();
    auto held = secs_owner(h, prior, o, o.gpu.chunk_shots * plan.shot_io_bytes + launch * (16 * n * (sizeof(float) + 1) + n * sizeof(int)) +
                                            plan.shot_state_bytes / 16 * std::max<size_t>(16, plan.refill_slots));
    const auto less = held.execution_info(call);
    expect(info.secs_uncapped_resident >= 1 && less.route == kRefill && less.launch_shots == launch && less.secs_uncapped_resident == info.secs_uncapped_resident &&
               less.blocks < threshold && !less.member_register_cap, "SECS, launches below the threshold: " + shape(less));
    expect_same_further(further_call(held, targets, call, call), further_call(owner, targets, call, call), call, "SECS, launches below the threshold");
    return;
  }
  throw Skip("no graph of the list takes the entry with fewer registers on this device");
}
