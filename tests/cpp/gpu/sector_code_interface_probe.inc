// Read intermediate int8 and int16 interface publications and installed local codes from
// the ordinary production entries. Prefix replays retain the actual allocation,
// tables and recurrence; no duplicate device interface supplies the observations.
struct SectorCodeProbe {
    template <typename Real, SectorInterfaceRule Interface, typename Code>
    static std::vector<SectorCodeSnapshot<Real>> snapshots(std::shared_ptr<const SectorModel> model,
            const SectorOptions<Real>& options, const std::vector<std::uint8_t>& targets, bool integer_evidence) {
        const auto shots = targets.size() / std::size_t(model->detector_count());
        SectorExecution execution;
        execution.cooperative_threads = 128; execution.chunk_shots = shots; execution.use_cuda_graph = false;
        SectorDecoderT<Real> owner(model, options, execution);
        auto& p = *owner.impl_;
        p.reserve(shots);
        const auto slots = shots * std::size_t(options.paths);
        Buffer<std::uint8_t> input;
        input.upload(targets.data(), targets.size(), p.stream);
        Buffer<SectorPassPlan::Visit> schedule;
        Buffer<std::size_t> pointers;
        std::vector<SectorCodeSnapshot<Real>> output;
        for (int visit = 0; visit < options.passes; ++visit) for (bool installed : {true, false}) {
            std::vector<SectorPassPlan::Visit> prefix;
            std::vector<std::size_t> ptr{0};
            for (int path = 0; path < options.paths; ++path) {
                const auto& visits = p.passes->visits(path);
                prefix.insert(prefix.end(), visits.begin(), visits.begin() + visit + 1);
                if (installed) prefix.back().iterations = 0;
                ptr.push_back(prefix.size());
            }
            schedule.upload(prefix.data(), prefix.size(), p.stream);
            pointers.upload(ptr.data(), ptr.size(), p.stream);
            auto plan = p.plan;
            plan.schedule = schedule.data(); plan.schedule_ptr = pointers.data();
            plan.integer_evidence = plan.integer_evidence && integer_evidence;
            p.reset_call_state(shots, p.stream);
            // A prefix before the first checkpoint has no threshold publisher.
            check(cudaMemsetAsync(p.threshold.data(), 0, slots * row_words(plan.parents) * sizeof(unsigned), p.stream), "code probe threshold");
            trajectories<Real, Interface, false, false, Code, 128, false, false>
                <<<unsigned(slots), 128, 0, p.stream>>>(plan, p.storage(), input.data(), shots, p.error.data());
            check(cudaGetLastError(), "code interface prefix");
            const int sector = prefix[std::size_t(visit)].sector;
            auto& row = output.emplace_back();
            row.visit = visit; row.installed = installed;
            std::vector<Code> posterior(slots * std::size_t(plan.sector[sector].columns));
            row.publication.resize(slots * std::size_t(plan.parents));
            check(cudaMemcpyAsync(posterior.data(), p.posterior[sector].data(), posterior.size() * sizeof(Code),
                cudaMemcpyDeviceToHost, p.stream), "code interface posterior");
            std::vector<Code> published(row.publication.size());
            check(cudaMemcpyAsync(published.data(), p.publication[sector].data(), published.size() * sizeof(Code),
                cudaMemcpyDeviceToHost, p.stream), "code interface publication");
            int error = 0;
            p.error.download(&error, 1, p.stream);
            check(cudaStreamSynchronize(p.stream), "code interface prefix join");
            if (error) throw std::runtime_error("code interface prefix reports invalid state");
            row.posterior.assign(posterior.begin(), posterior.end());
            for (std::size_t j = 0; j < published.size(); ++j) {
                const int raw = published[j];
                row.publication[j] = (raw < 0 ? -Real(-1 - raw) : Real(raw)) / Real(1 << options.message_frac_bits);
            }
        }
        return output;
    }
};
template <typename Real>
std::vector<SectorCodeSnapshot<Real>> sector_code_interface_snapshots(std::shared_ptr<const SectorModel> model,
        const SectorOptions<Real>& options, const std::vector<std::uint8_t>& targets, bool integer_evidence) {
    const bool int16 = options.message_precision == SerialEnsembleMessagePrecision::Int16;
    if (options.interface_rule == SectorInterfaceRule::MinSum)
        return int16 ? SectorCodeProbe::snapshots<Real, SectorInterfaceRule::MinSum, std::int16_t>(model, options, targets, integer_evidence)
                     : SectorCodeProbe::snapshots<Real, SectorInterfaceRule::MinSum, std::int8_t>(model, options, targets, integer_evidence);
    return int16 ? SectorCodeProbe::snapshots<Real, SectorInterfaceRule::Exact, std::int16_t>(model, options, targets, integer_evidence)
                 : SectorCodeProbe::snapshots<Real, SectorInterfaceRule::Exact, std::int8_t>(model, options, targets, integer_evidence);
}
template std::vector<SectorCodeSnapshot<float>> sector_code_interface_snapshots(
    std::shared_ptr<const SectorModel>, const SectorOptions<float>&, const std::vector<std::uint8_t>&, bool);
