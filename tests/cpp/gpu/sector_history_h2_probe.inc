// Compact typed rows and lifecycle qualification inside SectorHistoryProbe.
// Host arithmetic selects each canonical generation before dequantisation;
// production gathers and complete paths are checked independently of one another.
template <typename Real> static void h2_rows(bool mixed, int paths) {
    using Precision = SerialEnsembleMessagePrecision;
    for (auto precision : {Precision::Int8, Precision::Int16})
    for (auto aggregate : {SerialEnsembleFailureAggregate::FirstTwo,
                          SerialEnsembleFailureAggregate::Combined, SerialEnsembleFailureAggregate::Both}) {
        auto m = model();
        SectorOptions<Real> options;
        options.paths = paths; options.stop_at_first_valid_path = true;
        options.message_precision = precision; options.llr_history = LlrHistoryMode::RoundMinimum;
        options.failure_aggregate = aggregate;
        options.interface_rule = SectorInterfaceRule::MinSum;
        for (int path = 0; path < paths; ++path) {
            const auto type = mixed ? (path % 3 == 0 ? Precision::Float : path % 3 == 1 ? precision
                : precision == Precision::Int8 ? Precision::Int16 : Precision::Int8) : precision;
            if (mixed) options.path_message_precisions.push_back(type);
            options.path_message_frac_bits.push_back(type == Precision::Float ? 0 : type == Precision::Int8 ? path % 4 : 5 + path % 4);
        }
        SectorExecution execution; execution.chunk_shots = 3; execution.use_cuda_graph = false;
        SectorDecoderT<Real> owner(m, options, execution);
        auto& p = *owner.impl_;
        constexpr int shots = 3;
        p.reserve(shots);
        p.reset_call_state(shots, p.stream);
        const auto slots = std::size_t(shots * paths);
        auto final_options = options;
        final_options.llr_history = LlrHistoryMode::Final;
        SectorDecoderT<Real> final_owner(m, final_options, execution);
        final_owner.impl_->reserve(shots);
        const auto history_bytes = mixed ? p.mixed_layout.posterior_bytes[0] + p.mixed_layout.posterior_bytes[1]
            : slots * std::size_t(p.plan.sector[0].columns + p.plan.sector[1].columns) *
                (precision == Precision::Int8 ? sizeof(std::int8_t) : sizeof(std::int16_t));
        require(owner.device_workspace_bytes() == final_owner.device_workspace_bytes() +
            history_bytes + 2 * slots * sizeof(int), "H2 compact history workspace accounting differs");
        const auto* plane = p.visit_history[0].data();
        const auto offsets = p.mixed_layout.posterior_offset;
        p.reserve(1);
        require(plane == p.visit_history[0].data() && offsets == p.mixed_layout.posterior_offset,
            "H2 warm smaller call changes retained compact offsets");
        std::array<std::vector<Real>, 2> selected;
        std::vector<int> counts(slots);
        std::vector<SectorResult> results(slots);
        std::vector<unsigned> threshold(slots * row_words(p.plan.parents));
        std::vector<std::uint8_t> targets(shots * p.plan.detectors);
        for (std::size_t slot = 0; slot < slots; ++slot)
            for (int j = 0; j < p.plan.parents; j += 3)
                threshold[slot * row_words(p.plan.parents) + std::size_t(j >> 5)] |= 1U << (j & 31);
        for (std::size_t j = 0; j < targets.size(); ++j) targets[j] = (j % 4) == 0;
        Buffer<std::uint8_t> input; input.upload(targets.data(), targets.size(), p.stream);
        for (int generation = 0; generation < 2; ++generation) {
            for (int sector = 0; sector < 2; ++sector) {
                const int columns = p.plan.sector[sector].columns;
                selected[sector].resize(slots * columns);
                for (std::size_t slot = 0; slot < slots; ++slot) {
                    const int path = int(slot % paths), shot = int(slot / paths);
                    const auto type = sector_path_message_precision(options, path);
                    const int index = type == Precision::Float ? 0 : type == Precision::Int16 ? 1 : 2;
                    const std::size_t code_slot = mixed ? std::size_t(shot * p.mixed_layout.paths_per_type[index] +
                        p.host_path_storage_indices[std::size_t(path)]) : slot;
                    const std::size_t offset = mixed ? p.mixed_layout.posterior_offset[index][sector] : 0;
                    counts[slot] = (int(slot) + sector + generation) % 3 == 0 ? 0 : 2;
                    const auto upload = [&]<typename Code>() {
                        std::vector<Code> final(columns), held(columns);
                        for (int c = 0; c < columns; ++c) {
                            final[c] = Code(3 + (int(slot) + c) % 7);
                            held[c] = counts[slot] ? Code(-1 - (int(slot) + c + sector) % 11)
                                                  : Code(std::numeric_limits<Code>::max());
                            const Code value = counts[slot] ? held[c] : final[c];
                            selected[sector][slot * columns + c] = std::is_integral_v<Code>
                                ? std::ldexp(Real(value), -options.path_message_frac_bits[std::size_t(path)]) : Real(value);
                        }
                        check(cudaMemcpyAsync(p.posterior[sector].data() + offset + code_slot * columns * sizeof(Code),
                            final.data(), columns * sizeof(Code), cudaMemcpyHostToDevice, p.stream), "H2 final rows");
                        if (generation == 0 || counts[slot])
                            check(cudaMemcpyAsync(p.visit_history[sector].data() + offset + code_slot * columns * sizeof(Code),
                                held.data(), columns * sizeof(Code), cudaMemcpyHostToDevice, p.stream), "H2 poisoned/stale rows");
                        check(cudaStreamSynchronize(p.stream), "H2 typed upload join");
                    };
                    if (type == Precision::Float) upload.template operator()<Real>();
                    else if (type == Precision::Int16) upload.template operator()<std::int16_t>();
                    else upload.template operator()<std::int8_t>();
                }
                p.history_completed[sector].upload(counts.data(), counts.size(), p.stream);
            }
            p.path_results.upload(results.data(), results.size(), p.stream);
            p.threshold.upload(threshold.data(), threshold.size(), p.stream);
            check(cudaMemsetAsync(p.repair_count.data(), 0, shots * sizeof(int), p.stream), "H2 row counts");
            if (mixed) p.launch_mixed_rows(input.data(), shots, p.stream);
            else if (precision == Precision::Int16) p.template launch_uniform_rows<std::int16_t, true>(input.data(), shots, p.stream);
            else p.template launch_uniform_rows<std::int8_t, true>(input.data(), shots, p.stream);
            check(cudaGetLastError(), "H2 row gather launch");
            const int rows = p.repair_rows();
            std::vector<int> wanted_solves(shots), solves(shots);
            std::vector<std::uint8_t> previous(rows * shots, 1);
            for (int sector = 0; sector < 2; ++sector) {
                const auto& graph = m->local_graph(sector);
                const int columns = graph.columns;
                std::vector<Real> actual(std::size_t(rows * shots * columns)), alpha(columns);
                std::vector<std::uint8_t> good(rows * shots);
                p.repair_llrs[sector].download(actual.data(), actual.size(), p.stream);
                p.repair_ok[sector].download(good.data(), good.size(), p.stream);
                check(cudaMemcpyAsync(alpha.data(), p.plan.sector[sector].alpha0, columns * sizeof(Real),
                    cudaMemcpyDeviceToHost, p.stream), "H2 alpha0");
                check(cudaStreamSynchronize(p.stream), "H2 row readback");
                for (int row = 0; row < rows; ++row) for (int shot = 0; shot < shots; ++shot) {
                    const int problem = row * shots + shot;
                    if (!previous[problem]) continue;
                    const bool first = row == 0 && options.failure_aggregate != SerialEnsembleFailureAggregate::Combined;
                    const bool secs = !first;
                    const int members = first ? 2 : paths;
                    std::vector<Real> expected(columns);
                    for (int path = 0; path < members; ++path) {
                        const auto* values = selected[sector].data() + (shot * paths + path) * columns;
                        double squares = 0;
                        for (int c = 0; c < columns; ++c) squares += double(values[c]) * double(values[c]);
                        const double inverse = squares > 0 ? 1 / std::sqrt(squares) : 1;
                        for (int c = 0; c < columns; ++c)
                            expected[c] += secs ? std::clamp(values[c] - alpha[c], Real(-8), Real(8)) : Real(double(values[c]) * inverse);
                    }
                    std::vector<std::uint8_t> shifted(p.plan.detectors), target(graph.rows);
                    for (int d = 0; d < p.plan.detectors; ++d) shifted[d] = targets[shot * p.plan.detectors + d] ^ m->syndrome_shift()[d];
                    m->initialise_local_syndrome(sector, shifted.data(), target.data());
                    for (int c = 0; c < columns; ++c) {
                        expected[c] = secs ? alpha[c] + Real(1.5) / Real(members) * expected[c] : expected[c] / Real(members);
                        require(actual[problem * columns + c] == expected[c], "H2 row selects the wrong plane, compact slot or path scale");
                    }
                    bool satisfied = true;
                    for (int r = 0; r < graph.rows; ++r) {
                        auto parity = target[r];
                        for (int e = graph.csr_ptr[r]; e < graph.csr_ptr[r + 1]; ++e) parity ^= expected[graph.csr_ind[e]] <= 0;
                        satisfied &= parity == 0;
                    }
                    wanted_solves[shot] += !satisfied;
                }
                previous = good;
            }
            p.repair_count.download(solves.data(), solves.size(), p.stream);
            check(cudaStreamSynchronize(p.stream), "H2 solves join");
            require(solves == wanted_solves, "H2 row solve count changes");
        }
    }
}

template <typename Real> static void h2_literal(bool bounded, SectorInterfaceRule interface, SectorExactMath math) {
    using Precision = SerialEnsembleMessagePrecision;
    auto m = model();
    for (auto direction : {SectorDirection::XFirst, SectorDirection::ZFirst})
    for (int paths : {2, 8}) for (int format : {0, 1, 2})
    for (int mode = direction == SectorDirection::ZFirst; mode < 13; ++mode) {
        const bool rows = mode != 0;
        SectorOptions<Real> options;
        options.paths = paths; options.passes = 4; options.iterations_per_pass = {3, 1, 3, 2};
        options.stop_at_first_valid = false; options.stop_at_first_valid_path = rows;
        options.local_check_interval = 0; options.layered = false;
        // The recurrence runs XFirst/ZFirst only, so the fixture names each start. ZFirst runs the row
        // modes: mode 0 is the checkpoint-0 bank's route, whose equal-cost Exact metadata tie is not H2's.
        options.direction = direction;
        const bool logical = !rows || mode > 6;
        options.proof = logical ? SectorProof::LogicalSector : SectorProof::Syndrome;
        options.ensemble_b_price = false;
        if (rows) {
            options.failure_aggregate = (mode - 1) % 3 == 0 ? SerialEnsembleFailureAggregate::FirstTwo
                : (mode - 1) % 3 == 1 ? SerialEnsembleFailureAggregate::Combined : SerialEnsembleFailureAggregate::Both;
        }
        options.interface_rule = interface; options.exact_math = math;
        options.llr_history = LlrHistoryMode::RoundMinimum;
        options.message_precision = format == 0 ? Precision::Int8 : Precision::Int16;
        for (int path = 0; path < paths; ++path) {
            const auto precision = format == 2 ? (path % 3 == 0 ? Precision::Float : path % 3 == 1 ? Precision::Int8 : Precision::Int16)
                                               : options.message_precision;
            if (format == 2) options.path_message_precisions.push_back(precision);
            options.path_message_frac_bits.push_back(precision == Precision::Float ? 0 : precision == Precision::Int8 ? path % 4 : 5 + path % 4);
            options.path_min_sum_normalizations.push_back(path & 1 ? .875f : .5f);
        }
        SectorExecution execution; execution.chunk_shots = 3;
        execution.cooperative_threads = mode % 3 == 0 ? 32 : mode % 3 == 1 ? 64 : 128;
        options.node_lane_mode = mode & 1 ? SectorNodeLaneMode::Force : SectorNodeLaneMode::Off;
        execution.collect_statistics = (mode & 3) == 3;
        SectorDecoderT<Real> owner(m, options, execution);
        const int shots = bounded ? 8 : 64;
        std::vector<std::uint8_t> targets(std::size_t(shots * m->detector_count())), actual(std::size_t(shots * (logical ? m->observable_count() : m->input_parent_count())));
        std::vector<sector_multipass_reference::Result> reference;
        for (int shot = 0; shot < shots; ++shot) {
            auto target = std::span<std::uint8_t>(targets).subspan(std::size_t(shot * m->detector_count()), m->detector_count());
            for (int d = 0; d < m->detector_count(); ++d) target[d] = std::uint8_t(((shot * 13 + 7) >> d) & 1);
            reference.push_back(sector_multipass_reference::run_paths(*m, options, target, owner.impl_->host_orders, true));
        }
        for (int replay = 0; replay < 2; ++replay) {
            owner.batch_decode_flat(targets, shots, actual, logical);
            for (int shot = 0; shot < shots; ++shot) {
                const auto& ref = reference[shot]; const auto& got = owner.results()[shot];
                const auto& expected = logical ? ref.logical : ref.bits;
                require(std::equal(expected.begin(), expected.end(), actual.begin() + shot * expected.size()),
                    "H2 P2/P8 physical output differs from independent CUDA-rule recurrence");
                require(got.valid == ref.valid && got.sector_only == ref.sector_only && got.route == ref.route && got.path == ref.path &&
                    got.checkpoint == ref.checkpoint && got.cost == ref.cost && got.repairs == ref.repairs,
                    "H2 P2/P8 selection or solve count differs from independent CUDA-rule recurrence");
            }
        }
    }
}

template <typename Real> static void h2_banks(bool bounded, SectorInterfaceRule interface, SectorExactMath math) {
    constexpr std::array<double, 13> probabilities{
        .11408, .57776000000000005, .88688, .35024000000000005,
        .48848000000000003, .19952, .25712000000000002, .15151999999999999,
        .87056, .13711999999999999, .24176, .2072, .64207999999999998};
    const auto m = model(probabilities);
    literal_checkpoints<std::int8_t, Real>(m, bounded, interface, math);
    literal_checkpoints<std::int16_t, Real>(m, bounded, interface, math);
}
static void h2_run(bool bounded) {
    for (int paths : {2, 8}) for (bool mixed : {false, true}) h2_rows<float>(mixed, paths);
    const auto run = [&](SectorInterfaceRule interface, SectorExactMath math) {
        h2_banks<float>(bounded, interface, math);
        h2_literal<float>(bounded, interface, math);
    };
    run(SectorInterfaceRule::MinSum, SectorExactMath::Auto);
    run(SectorInterfaceRule::Exact, SectorExactMath::Lane);
    run(SectorInterfaceRule::Exact, SectorExactMath::Double);
}
