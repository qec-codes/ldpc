// readback/decoder_counters.inc
//
// Build the `counters` dict for CPU decoders. Copy the state while holding
// the owner's call lock once, then build the Python dict with the GIL held.
//
// Bindings include this file inside namespace ldpc_py. It is not a
// self-contained header.

template <typename Decoder>
static nb::dict decoder_counters(const Decoder& decoder) {
    struct Snapshot {
        ldpc::SerialEnsembleCounters ensemble{};
        uint64_t preparations = 0, size = 0, active = 0, growth = 0, bytes = 0;
        uint64_t offered = 0, granted = 0, opened = 0;
        double seconds = 0;
        std::string reason;
    };
    const auto data = OwnerCall(&decoder).released([&] {
        Snapshot result;
        if constexpr (requires { decoder.preparations_performed(); }) {
            result.preparations = decoder.preparations_performed();
            if constexpr (requires { decoder.ensemble_counters(); })
                result.ensemble = decoder.ensemble_counters();
            else
                result.ensemble = decoder.counters();
            result.ensemble.path_capacity = decoder.last_path_capacity();
        }
        if constexpr (requires { decoder.postprocess_active_workers(); }) {
            result.size = decoder.postprocess_pool_size();
            result.active = decoder.postprocess_active_workers();
            result.growth = decoder.postprocess_pool_growth_count();
            result.bytes = decoder.postprocess_retained_bytes();
            result.seconds = decoder.postprocess_solve_seconds();
            result.reason = decoder.postprocess_budget_decline_reason();
            result.offered = decoder.postprocess_parallel_budgets_offered();
            result.granted = decoder.postprocess_parallel_budgets_granted();
            result.opened = decoder.postprocess_parallel_teams_opened();
        } else if constexpr (requires { decoder.batch_worker_pool_size(); }) {
            result.size = decoder.batch_worker_pool_size();
            result.active = decoder.batch_worker_active_workers();
            result.growth = decoder.batch_worker_pool_growth_count();
        }
        return result;
    });
    nb::dict result;
    if constexpr (requires { decoder.preparations_performed(); }) {
        auto record = nb::cast(data.ensemble, nb::rv_policy::copy);
        for (auto key : nb::module_::import_("builtins").attr("dir")(record)) {
            const auto name = nb::cast<std::string>(key);
            if (!name.starts_with('_')) result[key] = record.attr(name.c_str());
        }
        result["preparations_performed"] = data.preparations;
    }
    if constexpr (requires { decoder.postprocess_active_workers(); }) {
        result["repair_pool_size"] = data.size;
        result["repair_active_workers"] = data.active;
        result["repair_pool_growth_count"] = data.growth;
        result["repair_retained_bytes"] = data.bytes;
        result["repair_solve_seconds"] = data.seconds;
        result["repair_budget_decline_reason"] = data.reason;
        result["repair_parallel_budgets_offered"] = data.offered;
        result["repair_parallel_budgets_granted"] = data.granted;
        result["repair_parallel_teams_opened"] = data.opened;
    } else if constexpr (requires { decoder.batch_worker_pool_size(); }) {
        result["active_workers"] = data.active;
        result["pool_size"] = data.size;
        result["pool_growth_count"] = data.growth;
    }
    return result;
}
