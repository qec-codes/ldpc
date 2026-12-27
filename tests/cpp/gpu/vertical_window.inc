// The register windows of vertical members (runs vertical-window and integer-vertical-window): a column of at most nine edges
// keeps its prefixes and messages in registers, a longer one in arrays. Included once in member_refill.cpp.

// Native float32: which columns take the window, and what it publishes, eager and in overlapping chunks, against the CPU.
void run_vertical_window() {
  // The degree is that of the matrix, also where a caller hands over derived columns that are stale.
  for (int degree : {9, 10})
    for (const char* columns : {"none", "right", "stale"}) {
      PCM h = pcm_where(degree, 16, [](int, int) { return true; });
      auto o = recipe<float>(layered(h, 4, kVertical), 4);
      if (*columns != 'n') h.ensure_csc();
      if (*columns == 's') std::fill(h.csc_ptr.begin(), h.csc_ptr.end() - 1, 0);
      expect((owner_of(h, std::vector<float>(16, 1.F), o).execution_info(1).member_kernel == kWindow) == (degree == 9),
             text("the window at ", degree, " edges a column, derived columns: ", columns));
    }
  const auto f = cutoff_problem<float>();
  Tally met;
  for (int width : {128, 256}) for (int k : {1, 4}) for (bool stream : {false, true}) {
    auto o = recipe<float>(layered(f.h, 4, kVertical), k, 0, 3);
    o.score_arithmetic = SerialEnsembleScoreArithmetic::Double;
    o.gpu.cooperative_threads = o.gpu.member_threads = width;
    o.gpu.stream_chunks = stream;
    o.member_min_sum_normalizations = {.5F, .75F, .875F, 1.F};
    o.member_min_sum_offsets = {0.F, .125F, .25F, .5F};
    auto rows = rows_of(f, o, met);
    for (auto& row : rows)
      if (row.converged) row.match = Match::Bits;
    gpu::Pipeline<float> device(f.h, f.prior, o, &f.logical);
    for (size_t shots : {7, 1}) for (const PCM* logical : {static_cast<const PCM*>(nullptr), &f.logical}) {
      const auto tag = text("vertical window, width ", width, " K ", k, " stream ", stream, " shots ", shots);
      for (const std::string part : {"head", "tail"}) {
        if (part == "tail" && shots <= 3) continue;
        expect_equal(route(device, shots, part + ".route"), "independent-members", tag);
        expect_equal(route(device, shots, part + ".threads_per_member"), std::to_string(width), tag);
        expect_equal(route(device, shots, part + ".member_kernel"), "native-f32-vertical-window", tag);
      }
      const auto call = decode_rows(device, f.targets, rows, shots, tag, logical);
      (void)call_of(device, cycled(f.targets, shots), shots, logical);  // warms both slots of chunks that overlap
      expect_warm(device, cycled(f.targets, shots), shots, logical, call, tag);
    }
    expect(device.graph_launches() > 0, "vertical window: graphs");
  }
  met.expect_met({"a failed shot", "a cutoff before the budget", "a later member wins"});
}

// The integer stores, with every column on one side of the bound and with both in one kernel; members in layers, with one
// column a wave, beside horizontal ones, and all horizontal, which launch no window. Then one shot of sixteen members at a
// long budget.
void run_integer_vertical_window(bool bounded) {
  enum Orders { Layers, Columns, Mixed, Rows };
  struct Case { int (*degree)(int); int bits, fraction, members, k; Orders orders; bool sticky = true, short_run = false; };
  const auto nine = nine_edges;
  const auto ten = [](int) { return 10; };
  const auto both = [](int bit) { return bit % 5 == 0 ? 10 : bit % 7 == 3 ? 4 : 9; };
  Tally met;
  double peak = 0;
  const auto scales = [](int members) {
    std::vector<float> out;
    for (int m = 0; m < members; ++m) out.push_back(std::vector<float>{.5F, .75F, .875F, 1.F}[size_t(m % 4)]);
    return out;
  };
  for (const Case& c : std::vector<Case>{{nine, 8, 2, 4, 1, Layers, true, true}, {nine, 8, 2, 4, 2, Layers, false}, {nine, 16, 6, 4, 1, Layers},
                                         {nine, 16, 8, 4, 2, Layers}, {nine, 8, 2, 32, 3, Layers}, {nine, 16, 6, 32, 3, Layers}, {ten, 8, 2, 4, 2, Layers},
                                         {ten, 16, 6, 4, 1, Layers, true, true}, {both, 8, 2, 4, 1, Layers}, {both, 16, 6, 4, 2, Layers, true, true},
                                         {nine, 8, 2, 4, 2, Mixed, true, true}, {nine, 16, 6, 4, 1, Mixed}, {nine, 8, 2, 4, 1, Columns}, {nine, 16, 6, 4, 2, Columns},
                                         {both, 8, 2, 4, 1, Rows, true, true}}) {
    if (bounded && !c.short_run) continue;
    const Problem<float> f(degree_graph(64, 40, c.degree));
    Members members = c.orders == Layers ? layered(f.h, c.members, kVertical) : Members{};
    for (int m = int(members.size()); m < c.members; ++m) {
      members.push_back(member(f.h, c.orders == Columns || (c.orders == Mixed && m % 2), m));
      if (m % 3 == 1) std::reverse(members.back().order.begin(), members.back().order.end());
    }
    auto o = recipe<float>(members, c.k, c.bits, 17);
    o.bp.max_iterations = 6;
    o.gpu.fractional_bits = c.fraction;
    o.gpu.sticky_posterior = c.sticky;
    o.score_arithmetic = c.k == 3 ? SerialEnsembleScoreArithmetic::Double : SerialEnsembleScoreArithmetic::Integer;
    o.member_min_sum_normalizations = scales(c.members);
    if (c.bits == 8) peak = std::max(peak, peak_of(f, o));
    panel(f, o, met, bounded ? std::vector<size_t>{1, 18, 1} : std::vector<size_t>{1, 34, 18, 1});
  }
  expect(peak >= 31.75, "no int8 posterior at its ceiling");
  if (!bounded)
    for (int bits : {8, 16}) {
      const Problem<float> f(degree_graph(64, 40, nine));
      auto o = recipe<float>(layered(f.h, 16, kVertical), 1, bits);
      o.bp.max_iterations = 40;
      o.member_min_sum_normalizations = scales(16);
      const auto rows = rows_of(f, o, met);
      gpu::Pipeline<float> device(f.h, f.prior, o, &f.logical);
      expect_equal(route(device, 1), "independent-members", "sixteen members at one shot");
      for (size_t t = 0; t < rows.size(); ++t) decode_rows(device, f.targets, rows, 1, text("sixteen members at one shot, bits ", bits), nullptr, t);
    }
  met.expect_met({"a failed shot", "a cutoff before the budget", "a later member wins", "a vertical int8 member wins"});
}
