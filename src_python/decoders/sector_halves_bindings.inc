// decoders/sector_halves_bindings.inc
//
// Bind `_SectorHalvesF32` and `_SectorHalvesF64` (bind_sector_halves) over two `_SectorDecoder` instances. Each half
// keeps separate read-back properties and mutable call state, so every call on the pair acquires both halves' call
// locks.
//
// ldpc_sector_bindings.cpp includes this file inside its anonymous namespace. It is not a self-contained header.

template <typename T>
struct BoundHalves : ldpc::SectorHalves<T> {
    BoundHalves(std::shared_ptr<ldpc::SectorDecoder<T>> first, std::shared_ptr<ldpc::SectorDecoder<T>> second)
        : ldpc::SectorHalves<T>(first, second), locks{first.get(), second.get()} {
        ldpc_py::distinct_owners(locks);
    }
    // Match SectorDecoder::batch_decode, where `logical` selects the output kind.
    void batch_decode(ldpc::detail::SyndromeRowsView syndromes, ldpc::detail::MutableRowsView out, std::uint8_t* routes,
                      int num_threads, bool logical, bool bit_packed) {
        if (logical) this->batch_decode_logical(syndromes, out, routes, num_threads, bit_packed);
        else ldpc::SectorHalves<T>::batch_decode(syndromes, out, routes, num_threads, bit_packed);
    }
    std::vector<const void*> locks;
};
template <typename T>
const ldpc::SectorModel& model_of(const BoundHalves<T>& self) { return self.half(0).model(); }
template <typename T, class F>
decltype(auto) released_call(const BoundHalves<T>& self, F&& f) { return ldpc_py::lock_all(self.locks, std::forward<F>(f)); }

template <typename T>
void bind_sector_halves(nb::module_& m, const char* name) {
    using Halves = BoundHalves<T>;
    using Half = ldpc::SectorDecoder<T>;
    auto cls = nb::class_<Halves>(m, name,
        "Run two ``_SectorDecoder`` halves for ``ldpc.Vibe`` when both sectors have observables and each observable\n"
        "uses only one sector. Half ``h`` proves sector ``h``, yielding one combined row of predictions.")
        .def("__init__", [](Halves* self, std::shared_ptr<Half> first, std::shared_ptr<Half> second) {
            refusing([&] { new (self) Halves(std::move(first), std::move(second)); });
        }, "first"_a, "second"_a)
        .def_prop_ro("last_results", [](const Halves& self) {
            const auto r = released_call(self, [&] {
                return std::make_pair(self.half(0).last_result(), self.half(1).last_result());
            });
            return nb::make_tuple(shot_result_dict(r.first), shot_result_dict(r.second));
        }, "Each half's record of the last single-shot call.")
        .def_prop_ro("counters", [](const Halves& self) {
            return counters_dict<T>(released_call(self, [&] { return self.counters(); }),
                                    self.half(0).options().lsd.lsd_refine > 0);
        }, "Sum the last call's work across both halves, counting each shot once.")
        .def("batch_uses_single_route", [](const Halves& self, std::size_t shots) {
            return released_call(self, [&] { return self.batch_uses_single_route(shots); });
        }, "shots"_a, "Return whether this batch size at the automatic thread count uses the one-shot route.");
    bind_sector_entries(cls,
        "Decode a (shots, detectors) batch and return (rows, route bytes), using the later route of the two halves\n"
        "per shot. With bit_packed, syndromes and rows hold eight values per byte, lowest bit first.",
        "Update parent priors in both halves with log((1 - p) / p) for each parent.");
}
