// ldpc_order_bindings.cpp
//
// Bind ldpc._order, which provides float32 and float64 BpOsdDecoder and
// BpLsdDecoder classes with higher-order OSD-E, OSD-CS, LSD-E and LSD-CS
// repair (ldpc/decoders/higher_order/). Reuse decoders/decoder_bindings.inc
// and share PCM, enums and BatchDetails through nanobind's type registry.
// Python's order_module imports ldpc._core first and configures the separate
// CPU runtime linked into this module.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <tuple>

#include "ldpc/ldpc.hpp"
#include "ldpc/decoders/higher_order/higher_order_decoder.hpp"

#include "call/array_output.hpp"
#include "call/channel_input.hpp"
#include "call/packed_view.hpp"
#include "readback/batch_details.hpp"
#include "ldpc/runtime/cpu_topology.hpp"
#include "ldpc/runtime/memory_budget.hpp"
#include "ldpc/decoders/core/detail/packed_byte_codec.hpp"
#include "ldpc/decoders/pipelines/bp_simd_lsd_decoder.hpp"
#include "ldpc/decoders/pipelines/bp_simd_osd_decoder.hpp"
#include "call/call_state.hpp"
#include "readback/route_readback.hpp"
#include "readback/quantization_readback.hpp"
#include "readback/path_capacity_readback.hpp"
#include "call/syndrome_input.hpp"
#include "readback/team_narrowing_readback.hpp"

namespace nb = nanobind;
using namespace nb::literals;

#include "call/syndrome_rows.inc"

namespace ldpc_py {

#include "decoders/decoder_bindings.inc"

// explain() reports the lane and the order-0 solve's route (bp_bindings.inc).
template <class T, class Order0> struct RouteLaneOf<ldpc::BpHigherOrderDecoder<T, Order0>> { using type = T; };
template <class T> struct RouteRepairKind<ldpc::BpLsdHigherOrderDecoder<T>> : std::integral_constant<int, 1> {};
template <class T> struct RouteRepairKind<ldpc::BpOsdHigherOrderDecoder<T>> : std::integral_constant<int, 2> {};

// Append the higher-order method and order keywords to the order-0 solver
// options.
template <class Options, auto kStock>
struct HigherOrderKeywords;
template <class Options, class StockOptions, typename... Args, StockOptions (*kStock)(Args...)>
struct HigherOrderKeywords<Options, kStock> {
    static Options options(Args... args, const std::string& method, int order) {
        Options options{kStock(args...)};
        options.method = method.ends_with("_E") ? ldpc::OrderMethod::Exhaustive : ldpc::OrderMethod::CombinationSweep;
        options.order = order;
        return options;
    }
};

// Extend BpOsdBindingTraits<T> or BpLsdBindingTraits<T>, keeping their base
// docstrings, keywords and read-backs.
template <typename T, class Stock, class DecoderT>
struct HigherOrderTraits : Stock {
    using Decoder = DecoderT;
    static constexpr bool kOsd = std::is_same_v<Stock, BpOsdBindingTraits<T>>;
    static constexpr const char* kMethod = kOsd ? "osd_method" : "lsd_method";
    static constexpr const char* kOrder = kOsd ? "osd_order" : "lsd_order";
    struct Solver : HigherOrderKeywords<typename Decoder::Options, &Stock::Solver::options> {
        static auto solver_args() {
            return std::tuple_cat(Stock::Solver::solver_args(), std::make_tuple(nb::arg(kMethod), nb::arg(kOrder)));
        }
    };
    static constexpr auto kInvocations = &Decoder::repair_invocations;
    static std::string doc() {
        const std::string name = kOsd ? "OSD" : "LSD";
        return Stock::doc() + kMethod + " : str\n    '" + name + "_E' tries every subset of the first " + kOrder +
               " free columns " + (kOsd ? "" : "of each cluster ") + "on the order-0\n    solution. '" + name +
               "_CS' tries each free column individually and every pair of the\n    first " + kOrder +
               ". Both keep the syndrome satisfied and never cost more than\n    order 0. A positive "
               "refinement then starts from the search's correction " +
               (kOsd ? "on\n    every repaired shot.\n"
                     : "in\n    each cluster where that correction weighs 40 or more in log((1 - p) / p).\n") + kOrder +
               " : int\n    Set the search order, at least 1, and at most 20 with '" + name + "_E'.\n";
    }
    static void bind_solver_readbacks(nb::class_<Decoder>& cls) {
        if constexpr (!kOsd) {
            cls.def_prop_ro("bits_per_step", [](const Decoder& self) { return self.repair().bits_per_step; },
                            "The configured frontier width of the order-0 solve.")
                .def_prop_ro("_candidate_tie_shift",
                             [](const Decoder& self) { return self.repair().candidate_tie_shift; })
                .def_prop_ro("_small_cluster_enum_max_bits", [](const Decoder&) { return 0; });
        }
        cls.def_prop_ro("refinement", [](const Decoder& self) -> int {
                if constexpr (kOsd) return self.repair().osd_refine;
                else return self.repair().lsd_refine;
            }, "Return the nullspace witness limit for post-search refinement (0 runs only the search).")
            .def_prop_ro(kMethod, [](const Decoder& self) {
                return std::string(kOsd ? "OSD_" : "LSD_") +
                       (self.repair().method == ldpc::OrderMethod::Exhaustive ? "E" : "CS");
            }, "The configured search.")
            .def_prop_ro(kOrder, [](const Decoder& self) { return self.repair().order; }, "The configured order.");
    }
};

template <typename T>
static void bind_higher_orders(nb::module_& m, const char* osd, const char* lsd) {
    bind_bp_repair_decoder<T, HigherOrderTraits<T, BpOsdBindingTraits<T>, ldpc::BpOsdHigherOrderDecoder<T>>>(m, osd);
    bind_bp_repair_decoder<T, HigherOrderTraits<T, BpLsdBindingTraits<T>, ldpc::BpLsdHigherOrderDecoder<T>>>(m, lsd);
}

}  // namespace ldpc_py

NB_MODULE(_order, m) {
    m.doc() = "The higher-order OSD and LSD repairs behind ldpc.BpOsdDecoder and ldpc.BpLsdDecoder.";
    ldpc_py::fork_hook();
    ldpc_py::numpy_rows.load();
    // Expose this module's separate CPU runtime and OpenMP pool state
    // (runtime/cpu_topology.hpp) so order_module can coordinate fork handling
    // with ldpc._core.
    m.def(
        "_configure_runtime_cpu_topology",
        [](const std::vector<int>& startup_cpus, bool openmp_binding_requested) {
            ldpc::runtime::configure_python_startup_affinity(startup_cpus.data(), startup_cpus.size(),
                                                             openmp_binding_requested);
        },
        "startup_cpus"_a, "openmp_binding_requested"_a, "Seed this module's native topology resolver.");
    m.def("_openmp_pool_opened", []() { return ldpc::runtime::openmp_pool_opened.load(std::memory_order_relaxed); },
          "Whether this module has opened an OpenMP team of two or more threads.");
    m.def(
        "_openmp_child_serial",
        []() { ldpc::runtime::openmp_child_serial.store(true, std::memory_order_relaxed); },
        "Restrict this module's OpenMP teams to one thread in a forked child.");
    ldpc_py::bind_higher_orders<float>(m, "_BpOsdHigherOrderF32", "_BpLsdHigherOrderF32");
    ldpc_py::bind_higher_orders<double>(m, "_BpOsdHigherOrderF64", "_BpLsdHigherOrderF64");
}
