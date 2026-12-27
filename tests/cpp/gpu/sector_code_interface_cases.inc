// Independent code-interface oracle for the production prefix snapshots. The
// literal recurrence excludes each parent by enumeration and calls Inv's
// reference definition, so prefix/suffix, pair-lane and install bugs disagree.
static std::shared_ptr<SectorModel> code_interface_model() {
    SectorModelInput input;
    input.detector_count = 6; input.observable_count = 1;
    input.detector_sector = {0, 0, 0, 1, 1, 1};
    input.parent_det_ptr = {0}; input.parent_obs_ptr = {0};
    const std::vector<std::vector<int>> supports = {
        {0, 3}, {0, 4}, {0, 5}, {0, 3, 4}, {1, 3}, {1, 4}, {2, 5},
        {0, 1, 3, 5}, {0, 1, 3, 5}, {0, 2, 4, 5}, {1, 2, 3}, {2, 3, 4}};
    const double probabilities[] = {.5, .6, .02, .3, .12, .8, .04, .49, .51, .001, .2, .7};
    for (std::size_t j = 0; j < supports.size(); ++j) {
        input.probabilities.push_back(probabilities[j]);
        input.parent_det_ind.insert(input.parent_det_ind.end(), supports[j].begin(), supports[j].end());
        input.parent_det_ptr.push_back(int(input.parent_det_ind.size()));
        if (j % 3 == 0) input.parent_obs_ind.push_back(0);
        input.parent_obs_ptr.push_back(int(input.parent_obs_ind.size()));
    }
    return std::make_shared<SectorModel>(std::move(input));
}
template <typename Real>
static void code_interface_cases(bool bounded) {
    const auto model = code_interface_model();
    int degrees[3]{};
    for (int s = 0; s < 2; ++s) {
        const auto& graph = model->sector(s);
        for (int c = 0; c < graph.columns; ++c) {
            const int degree = graph.group_parent_ptr[c + 1] - graph.group_parent_ptr[c];
            ++degrees[std::min(degree, 3) - 1];
        }
    }
    require(degrees[0] && degrees[1] && degrees[2], "code interface fixture omits singleton, pair or general factors");
    std::size_t values = 0, payloads = 0, negative_zeros = 0, positive_zeros = 0;
    // int8 fractions 0 to 3 and int16 fractions 5 to 8, each at llr_cap 60 and at a small cap.
    for (const auto precision : {SerialEnsembleMessagePrecision::Int8, SerialEnsembleMessagePrecision::Int16})
    for (const auto rule : {SectorInterfaceRule::MinSum, SectorInterfaceRule::Exact})
    for (const int paths : {1, 2, 8})
    for (const int step_index : {0, 1, 2, 3})
    for (const auto axis : {SectorAxis::Horizontal, SectorAxis::Vertical}) {
        if (bounded && (step_index != 1 || axis != SectorAxis::Horizontal)) continue;
        const bool int16 = precision == SerialEnsembleMessagePrecision::Int16;
        const int fraction = step_index + (int16 ? 5 : 0);
        SectorOptions<Real> options;
        options.message_precision = precision;
        options.message_frac_bits = fraction;
        options.llr_cap = step_index % 2 ? Real(60) : Real(2);
        options.paths = paths; options.passes = 4; options.iterations_per_sector = 3;
        options.iterations_per_pass = {1, 2, 3, 1}; options.direction = SectorDirection::XFirst;
        options.interface_rule = rule; options.exact_math = SectorExactMath::Double;
        options.axis = axis; options.layered = false; options.node_lane_mode = SectorNodeLaneMode::Off;
        options.stop_at_first_valid = false; options.stop_at_first_valid_path = false;
        options.local_check_interval = 0; options.repair = SectorRepair::None;
        options.llr_history = LlrHistoryMode::Final;
        for (int path = 0; path < paths; ++path) for (int s = 0; s < 2; ++s) {
            const auto& graph = model->local_graph(s);
            std::vector<int> order(std::size_t(axis == SectorAxis::Horizontal ? graph.rows : graph.columns));
            std::iota(order.begin(), order.end(), 0);
            std::rotate(order.begin(), order.begin() + path % int(order.size()), order.end());
            options.explicit_orders.push_back(std::move(order));
        }
        const int shots = bounded ? 3 : 8;
        const int parents = model->parent_count(), checks = model->detector_count();
        std::vector<std::uint8_t> input(std::size_t(shots * checks));
        for (int shot = 0; shot < shots; ++shot) for (int d = 0; d < checks; ++d)
            input[shot * checks + d] = std::uint8_t(((37U * shot + 13U) >> d) & 1U);
        auto snapshots = gpu::sector_code_interface_snapshots<Real>(model, options, input);
        if (paths == 2 && step_index == 1 && axis == SectorAxis::Horizontal) {
            // The ordered physical evidence fold (the owner's large-degree route) equals the int32 fold.
            const auto fallback = gpu::sector_code_interface_snapshots<Real>(model, options, input, false);
            const auto same = [](Real a, Real b) { return a == b && std::signbit(a) == std::signbit(b); };
            require(fallback.size() == snapshots.size(), "code interface evidence fallback misses a prefix");
            for (std::size_t k = 0; k < snapshots.size(); ++k)
                require(fallback[k].posterior == snapshots[k].posterior &&
                        std::equal(fallback[k].publication.begin(), fallback[k].publication.end(),
                                   snapshots[k].publication.begin(), snapshots[k].publication.end(), same),
                        "code interface physical evidence fold differs from the int32 fold");
        }
        for (const auto& snapshot : snapshots) {
            const int s = snapshot.visit % 2, columns = model->local_graph(s).columns;
            for (int shot = 0; shot < shots; ++shot) for (int path = 0; path < paths; ++path) {
                auto local = options;
                local.paths = 1; local.passes = snapshot.visit + 1;
                local.iterations_per_pass.resize(std::size_t(local.passes));
                if (snapshot.installed) local.iterations_per_pass.back() = 0;
                local.explicit_orders = {options.explicit_orders[2 * path], options.explicit_orders[2 * path + 1]};
                const auto target = std::span<const std::uint8_t>(input).subspan(std::size_t(shot * checks), checks);
                std::vector<sector_multipass_reference::VisitTrace> trace;
                if (int16) (void)sector_multipass_reference::run<std::int16_t, Real>(*model, local, target, &trace);
                else (void)sector_multipass_reference::run<std::int8_t, Real>(*model, local, target, &trace);
                require(trace.size() == std::size_t(local.passes), "code interface oracle skips a visit");
                const auto& expected = trace.back();
                const auto slot = std::size_t(shot * paths + path);
                const Real step = Real(1) / Real(1 << fraction);
                for (int c = 0; c < columns; ++c) {
                    if (Real(snapshot.posterior[slot * columns + c]) * step != expected.posterior[c])
                        throw std::runtime_error("code interface installed/posterior code differs from literal recurrence: visit " +
                            std::to_string(snapshot.visit) + " column " + std::to_string(c));
                    ++values;
                }
                for (int j = 0; j < parents; ++j) {
                    const Real wanted = expected.publication[j] == 0 && expected.publication_negative_zero[j]
                        ? -Real(0) : Real(expected.publication[j]);
                    const Real actual = snapshot.publication[slot * parents + j];
                    negative_zeros += wanted == 0 && std::signbit(wanted);
                    positive_zeros += wanted == 0 && !std::signbit(wanted);
                    if (actual != wanted || std::signbit(actual) != std::signbit(wanted))
                        throw std::runtime_error("code interface publication differs from literal exclusion: visit " +
                            std::to_string(snapshot.visit) + " parent " + std::to_string(j));
                    ++values;
                }
            }
        }
        gpu::SectorExecution execution;
        execution.chunk_shots = shots; execution.cooperative_threads = 128; execution.collect_statistics = true;
        gpu::SectorDecoderT<Real> decoder(model, options, execution);
        SectorDecoder<Real> cpu(model, options);
        const int bits = model->input_parent_count();
        std::vector<std::uint8_t> actual(std::size_t(shots * bits)), maintained(actual.size());
        decoder.batch_decode_flat(input, shots, actual);
        for (int shot = 0; shot < shots; ++shot) {
            const auto target = std::span<const std::uint8_t>(input).subspan(std::size_t(shot * checks), checks);
            const auto& row = cpu.decode(target, 1);
            std::copy(row.begin(), row.end(), maintained.begin() + shot * bits);
        }
        require(actual == maintained, "code interface payload differs from maintained CPU code route");
        for (int shot = 0; shot < shots; ++shot) {
            const auto target = std::span<const std::uint8_t>(input).subspan(std::size_t(shot * checks), checks);
            const auto ref = sector_multipass_reference::run_paths(*model, options, target);
            const auto& got = decoder.results()[shot];
            require(std::equal(ref.bits.begin(), ref.bits.end(), actual.begin() + shot * bits),
                    "code interface payload differs from independent path recurrence");
            require(got.valid == ref.valid && got.route == ref.route && got.cost == ref.cost &&
                    got.path == ref.path && got.checkpoint == ref.checkpoint && got.repairs == ref.repairs,
                    "code interface route, cost or solve count differs from independent recurrence");
            ++payloads;
        }
    }
    require(negative_zeros > 0 && positive_zeros > 0, "code interface misses a signed-zero boundary");
    require(values > 0 && payloads > 0, "code interface oracle panel is empty");
    std::cout << "code interface f" << sizeof(Real) * 8 << ": " << values << " intermediate values, "
              << payloads << " CPU/literal payloads; singleton=" << degrees[0] << " pair=" << degrees[1]
              << " general=" << degrees[2] << " negative-zero=" << negative_zeros << " positive-zero=" << positive_zeros << '\n';
}
