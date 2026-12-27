// The width of an integer store below its bytes, integer_bits and posterior_integer_bits (run integer-bits). The CPU has the
// full widths alone. A width that is named equals the one left out, against the CPU; int16 at the widths of int8, which
// never freezes a posterior, publishes what int8 does without the freeze. Included once in member_refill.cpp.

std::vector<int> prior_codes(const BpDecoderGpu<float>& owner) {
  const auto plan = owner.device_plan();
  const auto read = [&](const auto* codes) {
    std::vector<std::remove_cvref_t<decltype(*codes)>> raw(size_t(plan.n));
    require(cudaMemcpy(raw.data(), codes, raw.size() * sizeof(*codes), cudaMemcpyDeviceToHost) == cudaSuccess, "read the codes of the priors");
    return std::vector<int>(raw.begin(), raw.end());
  };
  return plan.message_bits == 8 ? read(plan.quantized_prior_i8) : read(plan.quantized_prior);
}

void run_integer_bits() {
  struct Width { int bits, fraction, integer = -1, posterior = -1; bool sticky = false; };
  bool ceiling = false;
  for (int degree : {9, 10}) {
    const Problem<float> f(degree_graph(64, 40, degree == 9 ? nine_edges : [](int) { return 10; }));
    const size_t shots = f.targets.size();
    for (auto schedule : {BpSchedule::SerialHorizontalCheckwise, BpSchedule::SerialVerticalBitwise, BpSchedule::Flooding}) {
      const auto direct = [&](const Width& w) {
        BpOptions<float> bp;
        bp.max_iterations = 8;
        bp.schedule = schedule;
        bp.min_sum_normalization = .875F;
        GpuOptions g;
        g.chunk_shots = 17;
        g.message_bits = w.bits;
        g.fractional_bits = w.fraction;
        g.integer_bits = w.integer;
        g.posterior_integer_bits = w.posterior;
        g.sticky_posterior = w.sticky;
        return BpDecoderGpu<float>(f.h, f.prior, bp, g);
      };
      const auto tag = [&](const char* what, const Width& w) {
        return text(what, ": degree ", degree, " schedule ", int(schedule), " bits ", w.bits, " F ", w.fraction, " I ", w.integer, " J ", w.posterior);
      };
      const auto expect_same = [&](BpDecoderGpu<float> a, BpDecoderGpu<float> b, const std::string& what) {
        const auto call = call_of(a, joined(f.targets), shots);
        expect(prior_codes(a) == prior_codes(b) && call == call_of(b, joined(f.targets), shots), what);
        return call;
      };
      const bool serial = schedule != BpSchedule::Flooding;
      for (const Width& w : std::vector<Width>{{8, 2, 5, 5, serial}, {8, 1, 6, 6, serial}, {16, 6, 9, 9, serial}})
        expect_same(direct(w), direct({w.bits, w.fraction, -1, -1, serial}), tag("the full width by name", w));
      for (const Width& w : std::vector<Width>{{8, 2, 5}, {8, 2, 3}, {8, 1, 4}, {8, 0, 4}, {8, 6, 1}, {8, 4, 0}, {8, 2, 3, 5}, {8, 1, 4, 6}, {8, 0, 4, 7}, {8, 4, 0, 3}}) {
        auto narrow = direct(w), wide = direct({16, w.fraction, w.integer, w.posterior});
        for (const auto* owner : {&narrow, &wide})
          expect(owner->device_plan().quantized_max == (1 << (w.fraction + w.integer)) - 1 &&
                     owner->device_plan().posterior_max == (1 << (w.fraction + (w.posterior < 0 ? w.integer : w.posterior))) - 1, tag("the ceilings", w));
        expect_same(std::move(narrow), std::move(wide), tag("int16 at the width of int8", w));
      }
      if (!serial) continue;
      auto on = direct({16, 2, 3, -1, true});
      expect(!on.device_plan().sticky_posterior, "an int16 plan freezes no posterior");
      const auto call = expect_same(std::move(on), direct({16, 2, 3}), tag("int16 never freezes", {16, 2, 3}));
      ceiling |= std::ranges::any_of(call.posterior, [](float value) { return std::abs(value) == 31.F / 4.F; });
    }
  }
  expect(ceiling, "no int16 posterior at its ceiling");

  // Cohorts: each member takes the width, on every route.
  const Problem<float> f(degree_graph(64, 40, nine_edges));
  Tally met;
  const auto options = [&](const Members& members, int k, int bits, int fraction, int integer, int posterior) {
    auto o = recipe<float>(members, k, bits, 17);
    o.bp.max_iterations = 6;
    o.gpu.fractional_bits = fraction;
    o.gpu.integer_bits = integer;
    o.gpu.posterior_integer_bits = posterior;
    for (size_t m = 0; m < members.size(); ++m) o.member_min_sum_normalizations.push_back(std::vector<float>{.5F, .75F, .875F, 1.F}[m % 4]);
    return o;
  };
  panel(f, options(layered(f.h, 4, kVertical), 1, 8, 2, 5, 5), met);
  panel(f, options(layered(f.h, 4, kVertical), 2, 16, 6, 9, -1), met);
  panel(f, options(layered(f.h, 4, kHorizontal), 2, 8, 1, 6, 6), met);
  panel(f, options({member(f.h, false), member(f.h, true, 1), member(f.h, false, 2), member(f.h, true, 3)}, 2, 8, 2, 5, -1), met);
  auto many = options(layered(f.h, 32, kVertical), 3, 8, 2, 5, -1);
  many.score_arithmetic = SerialEnsembleScoreArithmetic::Double;
  panel(f, many, met);
  for (auto axis : {kHorizontal, kVertical}) for (const auto& [fraction, integer, posterior] : {std::tuple{2, 3, 5}, {1, 4, -1}}) {
    std::vector<Call<float>> calls;
    for (int bits : {8, 16}) {
      auto o = options(layered(f.h, 2, axis), 1, bits, fraction, integer, posterior);
      o.gpu.sticky_posterior = bits == 16;
      gpu::Pipeline<float> device(f.h, f.prior, o);
      expect_equal(route(device, f.targets.size()), "independent-members", "members at the width of int8: route");
      calls.push_back(call_of(device, joined(f.targets), f.targets.size()));
    }
    expect(calls[0] == calls[1], text("int16 members at the width of int8, F ", fraction, " I ", integer));
  }
  // Members share the codes of their priors where their ceilings are equal, and only there.
  for (int bits : {8, 16}) {
    BpOptions<float> bp;
    bp.max_iterations = 4;
    bp.schedule = BpSchedule::SerialHorizontalCheckwise;
    GpuOptions full, narrow;
    full.message_bits = bits;
    full.fractional_bits = bits == 8 ? 2 : 6;
    narrow = full;
    narrow.integer_bits = 3;
    BpDecoderGpu<float> source(f.h, f.prior, bp, full), alone(f.h, f.prior, bp, narrow);
    const auto shared = source.shared_member(bp, {}, narrow), same = source.shared_member(bp, {}, full);
    expect(shared.device_plan().quantized_max == alone.device_plan().quantized_max && prior_codes(shared) == prior_codes(alone) &&
               prior_codes(shared) != prior_codes(source), "a member at another ceiling has its own codes");
    const auto codes = [](const BpDecoderGpu<float>& owner) { return std::pair{owner.device_plan().quantized_prior_i8, owner.device_plan().quantized_prior}; };
    expect(codes(same) == codes(source) && codes(shared) != codes(source), "members at one ceiling share the codes");
  }
}
