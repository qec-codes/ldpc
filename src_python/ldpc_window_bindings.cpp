// ldpc_window_bindings.cpp
//
// Bind the private sliding-window plan (_WindowPlan) and outer decoder
// (_WindowDecoder) behind ldpc.window.
//
// _WindowDecoder keeps the Python inner decoders alive while borrowing their
// C++ engines. A NumPy batch crosses this boundary once, and all window work
// runs without the GIL.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include "call/array_output.hpp"
#include "ldpc/ldpc.hpp"
#include "ldpc/decoders/sector/sector_decoder.hpp"
#include "ldpc/decoders/window/window_inner.hpp"
#include "call/call_state.hpp"
#include "call/packed_view.hpp"
#include "call/syndrome_input.hpp"
#if defined(LDPC_HAS_CUDA)
#include "ldpc/decoders/window/gpu/window_decoder.hpp"
#include "ldpc/decoders/sector/gpu/sector_decoder.hpp"
#endif
#include <algorithm>
#include <limits>
#include <optional>
#include <utility>

namespace nb = nanobind;
using namespace nb::literals;
#if defined(LDPC_HAS_CUDA)
namespace ldpc_py {
ldpc::gpu::Pipeline<float>* window_gpu_engine_f32(nb::handle, std::vector<CudaWindowLease>&);
ldpc::gpu::Pipeline<double>* window_gpu_engine_f64(nb::handle, std::vector<CudaWindowLease>&);
ldpc::gpu::SectorDecoder* window_gpu_sector_engine(nb::handle, std::vector<CudaWindowLease>&);
ldpc::gpu::SectorDecoderT<double>* window_gpu_sector_engine_f64(nb::handle, std::vector<CudaWindowLease>&);
}
#endif

namespace {
using Bytes = nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>>;
using Row = nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>>;
using Flags = nb::ndarray<nb::numpy, bool, nb::ndim<1>>;
using Indices = nb::ndarray<nb::numpy, int, nb::ndim<1>>;

// Multi-window ensembles repair only failure_aggregate rows and reject
// repair_each_member=True. A single window over the whole matrix runs its
// inner decoder directly.
void refuse_member_repair_inner(nb::handle object, const char* where) {
    if (nb::hasattr(object, "repair_each_member") && nb::cast<bool>(object.attr("repair_each_member")))
        throw nb::value_error((std::string(where) + ": repair_each_member=True runs only on a full window").c_str());
}

template<class D>
bool try_inner(nb::handle object, std::unique_ptr<ldpc::WindowInner>& result) {
    D* decoder = nullptr;
    if (!nb::try_cast(object, decoder, false) || !decoder) return false;
    result = ldpc::make_window_inner(*decoder);
    return true;
}

template<class T>
bool float_inner(nb::handle o, std::unique_ptr<ldpc::WindowInner>& result) {
    return try_inner<ldpc::BpDecoder<T>>(o, result) ||
           try_inner<ldpc::OsdDecoder<T>>(o, result) ||
           try_inner<ldpc::LsdDecoder<T>>(o, result) ||
           try_inner<ldpc::BpOsdDecoder<T>>(o, result) ||
           try_inner<ldpc::BpLsdDecoder<T>>(o, result) ||
           try_inner<ldpc::SerialScheduleEnsemble<T>>(o, result) ||
           try_inner<ldpc::EnsembleOsdDecoder<T>>(o, result) ||
           try_inner<ldpc::EnsembleLsdDecoder<T>>(o, result) ||
           try_inner<ldpc::SectorDecoder<T>>(o, result);
}

// Direct integer lanes share one matcher for finite and repeating windows.
template<class T>
bool direct_inner(nb::handle o, std::unique_ptr<ldpc::WindowInner>& result) {
    return try_inner<ldpc::BpSimdDecoder<T>>(o, result) ||
           try_inner<ldpc::BpSimdLsdDecoder<T>>(o, result) ||
           try_inner<ldpc::BpSimdOsdDecoder<T>>(o, result);
}

struct BoundWindow {
    std::shared_ptr<const ldpc::WindowPlan> plan;
    nb::list inner_owners;
    std::optional<ldpc::PCM> logical;
    std::unique_ptr<ldpc::WindowDecoder> cpu;
    ldpc_py::CudaCallState call_state;
    std::vector<ldpc_py::CudaWindowLease> cuda_leases;
    // Distinct CPU inner decoders locked during window calls.
    std::vector<const void*> cpu_inners;
#if defined(LDPC_HAS_CUDA)
    std::unique_ptr<ldpc::gpu::SlidingWindowDecoder<float>> gpu32;
    std::unique_ptr<ldpc::gpu::SlidingWindowDecoder<double>> gpu64;
#endif
    std::size_t shots = 0, unresolved = 0;
    std::size_t requested_chunk_shots = 0;
    bool full_bypass = false;
    // Validation errors happen before the C++ decoder resets its counters.
    // Hide stale counters until a new call enters the C++ decoder.
    bool cpu_counters_current = false;
    // True when counters come from a CPU stream session, which tracks shots
    // and unresolved shots itself (batch calls use the fields above).
    bool cpu_stream_counters = false;

    BoundWindow(std::shared_ptr<const ldpc::WindowPlan> p, nb::list inners, nb::object obs,
                std::size_t chunk_shots, nb::object proof_model)
        : plan(std::move(p)), requested_chunk_shots(chunk_shots) {
        if (!plan) throw nb::value_error("window plan must not be None");
        if (chunk_shots > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw nb::value_error("window chunk_shots must not exceed INT_MAX");
        for (auto inner : inners) inner_owners.append(inner);
        if (!obs.is_none()) {
            logical = nb::cast<ldpc::PCM>(obs);
            if (logical->bit_count != plan->bit_count())
                throw nb::value_error("logical_observables must have one column per original fault");
        }
        // For proof='logical_sector', validate the enclosing SectorModel and
        // its proof sector's original rows here first so errors raise
        // ValueError.
        const ldpc::SectorModel* proof = nullptr;
        if (!proof_model.is_none()) {
            proof = &nb::cast<const ldpc::SectorModel&>(proof_model);
            try {
                (void)ldpc::sector_detail::logical_sector_scope(*proof, plan->materialise_pcm(),
                                                                logical ? &*logical : nullptr);
            } catch (const std::runtime_error& error) {
                throw nb::value_error(error.what());
            }
        }
        if (inner_owners.size() != plan->window_count())
            throw nb::value_error("window requires exactly one inner decoder per planned window");
#if defined(LDPC_HAS_CUDA)
        std::vector<ldpc::gpu::Pipeline<float>*> f32;
        std::vector<ldpc::gpu::Pipeline<double>*> f64;
        std::vector<ldpc::gpu::SectorDecoder*> sectors;
        std::vector<ldpc::gpu::SectorDecoderT<double>*> sectors64;
        for (auto o : inner_owners) {
            if (auto* v = ldpc_py::window_gpu_engine_f32(o, cuda_leases)) f32.push_back(v);
            if (auto* v = ldpc_py::window_gpu_engine_f64(o, cuda_leases)) f64.push_back(v);
            if (auto* sector = ldpc_py::window_gpu_sector_engine(o, cuda_leases)) sectors.push_back(sector);
            if (auto* sector = ldpc_py::window_gpu_sector_engine_f64(o, cuda_leases)) sectors64.push_back(sector);
        }
        if (!f32.empty() || !f64.empty() || !sectors.empty() || !sectors64.empty()) {
            if (proof && sectors.size() != inner_owners.size() && sectors64.size() != inner_owners.size())
                throw nb::value_error("window: a proof model applies to sector inners only");
            if (sectors.size() == inner_owners.size() || sectors64.size() == inner_owners.size()) {
                if (sectors.size() == inner_owners.size())
                    gpu32 = std::make_unique<ldpc::gpu::SlidingWindowDecoder<float>>(
                        plan, std::move(sectors), logical ? &*logical : nullptr, chunk_shots, proof);
                else
                    gpu64 = std::make_unique<ldpc::gpu::SlidingWindowDecoder<double>>(
                        plan, std::move(sectors64), logical ? &*logical : nullptr, chunk_shots, proof);
                return;
            }
            if (f32.size() == inner_owners.size())
                gpu32 = std::make_unique<ldpc::gpu::SlidingWindowDecoder<float>>(
                    plan, std::move(f32), logical ? &*logical : nullptr, chunk_shots);
            else if (f64.size() == inner_owners.size())
                gpu64 = std::make_unique<ldpc::gpu::SlidingWindowDecoder<double>>(
                    plan, std::move(f64), logical ? &*logical : nullptr, chunk_shots);
            else throw nb::value_error("all window inners must share the CPU/CUDA backend and CUDA tail precision");
            return;
        }
#endif
        std::vector<std::unique_ptr<ldpc::WindowInner>> adapters;
        for (auto o : inner_owners) {
            if (nb::hasattr(o, "logical_only") && nb::cast<bool>(o.attr("logical_only")))
                throw nb::value_error("window inner decoder must return physical corrections");
            if (!plan->full_window()) refuse_member_repair_inner(o, "window");
            std::unique_ptr<ldpc::WindowInner> adapter;
            if (!float_inner<float>(o, adapter) && !float_inner<double>(o, adapter) &&
                !direct_inner<std::int8_t>(o, adapter) &&
                !direct_inner<std::int16_t>(o, adapter))
                throw nb::value_error("unsupported window inner decoder; use a native floating, integer BP/repair or sector decoder");
            cpu_inners.push_back(nb::inst_ptr<void>(o));
            adapters.push_back(std::move(adapter));
        }
        ldpc_py::distinct_owners(cpu_inners);
        cpu = std::make_unique<ldpc::WindowDecoder>(plan, std::move(adapters),
            chunk_shots ? chunk_shots : 1024, logical ? &*logical : nullptr, proof);
        if (!chunk_shots) cpu->follow_workers_with_chunk();
        call_state.cpu_owner = true;
    }

    struct Decoded {
        ldpc_py::OutputBuf<uint8_t> output;
        ldpc_py::OutputBuf<bool> flags;
        std::size_t shots = 0, width = 0;
    };

    void begin_call(int threads, bool logical_output) {
        if (cpu) {
            cpu_counters_current = cpu_stream_counters = false;
            shots = unresolved = 0;
            full_bypass = false;
        }
        if (threads < 0) throw nb::value_error("num_threads must be non-negative");
        if (!cpu && threads > 1)
            throw nb::value_error(("num_threads=" + std::to_string(threads) + " is unsupported on a CUDA window: "
                                   "device work is sized by chunk_shots and cooperative_threads (pass 0 or 1)").c_str());
        if (logical_output && !logical)
            throw nb::value_error("logical_observables must be configured for logical output");
        if (!logical_output)
            if (const char* refusal = physical_refusal()) throw nb::value_error(refusal);
    }
    // Return 'syndrome' (every original row) or 'logical_sector'.
    std::string proof_scope() const { return physical_refusal() ? "logical_sector" : "syndrome"; }
    // Return the error message when proof='logical_sector' forbids physical
    // corrections, or nullptr when physical output is allowed.
    const char* physical_refusal() const {
        if (cpu) return cpu->physical_refusal();
#if defined(LDPC_HAS_CUDA)
        if (gpu32) return gpu32->physical_refusal();
        if (gpu64) return gpu64->physical_refusal();
#endif
        return nullptr;
    }

    // Decode `input.shots` rows of `input.checks` detectors. `binary` marks
    // inputs already checked for 0/1 values, and `packed` packs one bit per
    // value with byte strides.
    Decoded run(ldpc::detail::SyndromeRowsView input, bool binary, int threads, bool logical_output, bool packed = false) {
        const std::size_t count = input.shots;
        const auto values = static_cast<std::size_t>(logical_output ? logical->check_count : plan->bit_count());
        const auto width = packed ? (values + 7) / 8 : values;
        const auto entries = ldpc::detail::checked_rows_extent(width, count, width);
        auto output = ldpc_py::alloc_output<uint8_t>(entries);
        auto flags = ldpc_py::alloc_output<bool>(count);
        ldpc_py::lock_all(cpu_inners, [&] {
            shots = count;
            full_bypass = false;
            unresolved = 0;
            const std::vector<uint8_t>* status = nullptr;
            std::vector<uint8_t> cpu_status;
            if (cpu) {
                cpu_status.resize(count);
                cpu_counters_current = true;
                cpu->batch_decode(input, {output.get(), width, count, values}, cpu_status.data(),
                                  threads, logical_output, binary, packed);
                status = &cpu_status;
            }
#if defined(LDPC_HAS_CUDA)
            else {
                const std::size_t row = packed ? (input.checks + 7) / 8 : input.checks;
                const std::span<const uint8_t> rows{input.data, count ? (count - 1) * input.stride + row : 0};
                const std::span<uint8_t> made{output.get(), entries};
                const auto decode = [&](auto& engine) {
                    if (packed) engine.batch_decode_packed(rows, input.stride, count, made, logical_output, false);
                    else engine.batch_decode_flat(rows, count, made, logical_output, false);
                    status = &engine.satisfied();
                };
                if (gpu32) decode(*gpu32);
                else decode(*gpu64);
            }
#endif
            for (std::size_t i = 0; i < count; ++i) {
                flags[i] = (*status)[i] != 0;
                unresolved += !flags[i];
            }
            full_bypass = count != 0 && plan->full_window() && !logical_output;
        });
        return {std::move(output), std::move(flags), count, width};
    }

    static constexpr const char* kSyndromeType = "syndromes must be a binary integer or boolean matrix";
    // Decode one shot (dimensions=1) or a batch (2), one byte per detector.
    Decoded run_bytes(const nb::object& input, int dimensions, int threads, bool logical_output) {
        static constexpr const char *one = "syndrome must be a one-dimensional array",
                                    *batch = "syndromes must be a two-dimensional batch",
                                    *width = "syndrome width must match the original matrix";
        static constexpr ldpc_py::SyndromeWords words[2] = {{one, kSyndromeType, one, width},
                                                            {batch, kSyndromeType, batch, width}};
        const auto checks = static_cast<std::size_t>(plan->check_count());
        const auto rows = ldpc_py::read_syndromes(input, dimensions, checks, words[dimensions - 1]);
        return run({rows.data, checks, rows.shots, checks}, rows.binary, threads, logical_output);
    }

    nb::tuple batch(nb::object input, int threads, bool logical_output, bool bit_packed) {
        ldpc_py::CudaCallGuard guard(&call_state, &cuda_leases);
        begin_call(threads, logical_output);
        Decoded done;
        if (bit_packed) {
            const auto checks = static_cast<std::size_t>(plan->check_count());
            const ldpc_py::PackedRows rows = ldpc_py::read_packed_rows(input, checks);
            done = run({rows.data, rows.stride, rows.shots, checks}, true, threads, logical_output, true);
        } else {
            done = run_bytes(input, 2, threads, logical_output);
        }
        return nb::make_tuple(
            ldpc_py::adopt_block<uint8_t, Bytes>(std::move(done.output), {done.shots, done.width}),
            ldpc_py::adopt_block<bool, Flags>(std::move(done.flags), {done.shots}));
    }

    // Decode a single shot as a batch of one.
    nb::tuple decode_row(nb::object input, int threads, bool logical_output) {
        ldpc_py::CudaCallGuard guard(&call_state, &cuda_leases);
        begin_call(threads, logical_output);
        Decoded done = run_bytes(input, 1, threads, logical_output);
        const bool flag = done.flags.get()[0];
        return nb::make_tuple(ldpc_py::adopt_row(std::move(done.output), done.width).array, flag);
    }

    nb::dict counters() const {
        call_state.require_idle();
        nb::dict d;
        d["shots"] = shots; d["unresolved"] = unresolved;
        d["full_window_bypass"] = full_bypass;
        if (cpu) {
            const auto current = cpu_counters_current ? cpu->counters() : ldpc::WindowCounters{};
            if (cpu_stream_counters) {
                d["shots"] = current.shots;
                d["unresolved"] = current.unresolved;
            }
            d["full_window_bypass"] = current.full_window_bypass;
            d["window_calls"] = current.window_calls;
            d["threads"] = current.threads;
            d["failed_windows"] = current.failed_windows;
            d["lsd_invocations"] = current.lsd_invocations;
            d["osd_invocations"] = current.osd_invocations;
        }
#if defined(LDPC_HAS_CUDA)
        if (gpu32 || gpu64) {
            d["graph_launches"] = gpu32 ? gpu32->graph_launches() : gpu64->graph_launches();
            d["graph_captures"] = gpu32 ? gpu32->graph_captures() : gpu64->graph_captures();
        }
#endif
        return d;
    }
    std::size_t workspace_bytes() const {
        call_state.require_idle();
        if (cpu) return cpu->workspace_bytes();
#if defined(LDPC_HAS_CUDA)
        if (gpu32) return gpu32->window_workspace_bytes();
        if (gpu64) return gpu64->window_workspace_bytes();
#endif
        return 0;
    }
    std::size_t device_bytes_held() const {
        call_state.require_idle();
#if defined(LDPC_HAS_CUDA)
        if (gpu32) return gpu32->device_workspace_bytes();
        if (gpu64) return gpu64->device_workspace_bytes();
#endif
        return 0;
    }
    void trim() {
#if defined(LDPC_HAS_CUDA)
        if (gpu32 || gpu64) {
            ldpc_py::CudaCallGuard guard(&call_state, &cuda_leases);
            ldpc_py::GilRelease release;
            if (gpu32) gpu32->trim();
            else gpu64->trim();
            return;
        }
#endif
        throw nb::value_error("trim() releases CUDA sector window storage; this window has none");
    }
    nb::dict composed_chunk_record() const {
        call_state.require_idle();
        nb::dict out;
#if defined(LDPC_HAS_CUDA)
        if (gpu32 || gpu64) {
            const auto& r = gpu32 ? gpu32->composed_chunk_record() : gpu64->composed_chunk_record();
            out["lo"] = r.lo;
            out["hi"] = r.hi;
            out["budget"] = r.budget;
            out["chunk"] = r.chunk;
            out["growth"] = r.growth;
        }
#endif
        return out;
    }
    std::size_t resolved_chunk_shots() const {
        call_state.require_idle();
        if (cpu) return cpu->batch_chunk_size();
#if defined(LDPC_HAS_CUDA)
        if (gpu32) return gpu32->chunk_shots();
        if (gpu64) return gpu64->chunk_shots();
#endif
        return 0;
    }

    // Report whether the stream publishes physical corrections per commit.
    template<class Owner>
    static bool stream_publishes(const Owner& owner) {
        if constexpr (requires { owner.stream_publishes_corrections(); }) return owner.stream_publishes_corrections();
        else return true;
    }

    template<class Result, class Action>
    Result stream_call(Action&& action) {
        ldpc_py::CudaCallGuard guard(&call_state, &cuda_leases);
        if (cpu) return action(*cpu);
#if defined(LDPC_HAS_CUDA)
        if (gpu32) return action(*gpu32);
        return action(*gpu64);
#else
        throw nb::value_error("window owner has no backend");
#endif
    }

    // Generation ID of the active stream, returned by start_stream and passed
    // to each stream call. Checked under the GIL with the call guard held, so
    // stale calls fail, closing a closed stream is a no-op, and an old stream
    // object cannot affect a later session.
    std::uint64_t stream_generation = 0;
    template<class Result, class Action>
    Result session_call(std::uint64_t generation, Action&& action) {
        return stream_call<Result>([&](auto& owner) -> Result {
            if (generation != stream_generation) throw std::runtime_error("window stream is closed");
            return action(owner);
        });
    }

    std::uint64_t start_stream(std::size_t count, int threads, bool publish_corrections) {
        if (threads < 0) throw nb::value_error("num_threads must be non-negative");
        if (publish_corrections && physical_refusal())
            throw nb::value_error("window: a logical-sector window streams with publish_corrections=False: its "
                                  "commitments' physical corrections certify the proof sector only");
        if (cpu) {
            stream_call<void>([&](auto&) {
                ldpc_py::GilRelease release;
                cpu->start_stream(count, threads, publish_corrections);
            });
            cpu_counters_current = cpu_stream_counters = true;
            return ++stream_generation;
        }
        if (threads > 1)
            throw nb::value_error(("num_threads=" + std::to_string(threads) + " is unsupported on a CUDA window: "
                                   "device work is sized by chunk_shots and cooperative_threads (pass 0 or 1)").c_str());
#if defined(LDPC_HAS_CUDA)
        stream_call<void>([&](auto&) {
            ldpc_py::GilRelease release;
            if (gpu32) gpu32->start_stream(count, publish_corrections);
            else gpu64->start_stream(count, publish_corrections);
        });
#endif
        return ++stream_generation;
    }

    nb::object stream_next_round(std::uint64_t generation) {
        return session_call<nb::object>(generation, [](auto& gpu) -> nb::object {
            const int round = gpu.stream_next_round();
            return round < 0 ? nb::none() : nb::cast(round);
        });
    }

    Indices stream_next_rows(std::uint64_t generation) {
        return session_call<Indices>(generation, [](auto& gpu) {
            const auto& rows = gpu.stream_next_rows();
            return ldpc_py::copy_output<int, Indices>(rows);
        });
    }

    void stream_push_round(std::uint64_t generation, int round, nb::object input) {
        session_call<void>(generation, [&](auto& gpu) {
            static constexpr const char* shape = "round input must have shape (shots, len(next_rows))";
            const auto rows = ldpc_py::read_syndromes(input, 2, gpu.stream_next_rows().size(),
                                                      {shape, kSyndromeType, shape, shape});
            if (rows.shots != gpu.stream_shots()) throw nb::value_error(shape);
            ldpc_py::GilRelease release;
            gpu.stream_push_round(round, {rows.data, rows.shots * rows.detectors});
        });
    }

    bool stream_decode_ready(std::uint64_t generation) {
        if (cpu) {
            ldpc_py::CudaCallGuard guard(&call_state, &cuda_leases);
            if (generation != stream_generation) throw std::runtime_error("window stream is closed");
            return cpu->stream_ready() && ldpc_py::lock_all(cpu_inners, [&] { return cpu->stream_decode_ready(); });
        }
        return session_call<bool>(generation, [](auto& gpu) {
            ldpc_py::GilRelease release;
            return gpu.stream_decode_ready();
        });
    }

    nb::dict stream_pop_committed(std::uint64_t generation) {
        return session_call<nb::dict>(generation, [](auto& gpu) {
            const auto& pending = gpu.stream_pending();
            const auto count = gpu.stream_shots(), columns = pending.columns.size();
            const auto logical_width = gpu.stream_logical_count();
            // Return zero correction rows when publish_corrections is False.
            const std::size_t rows = stream_publishes(gpu) ? count : 0;
            if (pending.corrections.size() != ldpc::detail::checked_rows_extent(columns, rows, columns) ||
                pending.logical_delta.size() != ldpc::detail::checked_rows_extent(logical_width, count, logical_width) ||
                pending.satisfied.size() != count)
                throw std::logic_error("invalid native window commitment shape");
            nb::dict result;
            result["window"] = pending.window;
            result["columns"] = ldpc_py::new_array<int>(pending.columns.data(), {columns});
            result["corrections"] = ldpc_py::new_array<uint8_t>(pending.corrections.data(), {rows, columns});
            result["logical_delta"] = ldpc_py::new_array<uint8_t>(pending.logical_delta.data(), {count, logical_width});
            result["satisfied"] = ldpc_py::new_array<bool>(pending.satisfied.data(), {count});
            result["final"] = pending.final;
            // Acknowledge the commit only after all output arrays are created.
            gpu.stream_acknowledge();
            return result;
        });
    }

    nb::tuple stream_finish(std::uint64_t generation) {
        return session_call<nb::tuple>(generation, [](auto& gpu) {
            const auto count = gpu.stream_shots(), width = gpu.stream_logical_count();
            const auto size = ldpc::detail::checked_rows_extent(width, count, width);
            std::vector<uint8_t> logical_output(size), status(count);
            {
                ldpc_py::GilRelease release;
                gpu.stream_finish(logical_output, status);
            }
            return nb::make_tuple(ldpc_py::new_array<uint8_t>(logical_output.data(), {count, width}),
                                  ldpc_py::new_array<bool>(status.data(), {count}));
        });
    }

    // Push the next round and pop every window commitment it completes.
    nb::list stream_push(std::uint64_t generation, nb::object input) {
        const nb::object round = stream_next_round(generation);
        if (round.is_none()) throw nb::value_error("every round is in; finish() returns the predictions");
        stream_push_round(generation, nb::cast<int>(round), std::move(input));
        nb::list commits;
        while (stream_decode_ready(generation)) commits.append(stream_pop_committed(generation));
        return commits;
    }

    // Ignore stale generations under the GIL before taking the call guard.
    void stream_close(std::uint64_t generation) {
        if (generation != stream_generation) return;
        stream_call<void>([](auto& gpu) {
            ldpc_py::GilRelease release;
            gpu.stream_close();
        });
    }

    std::size_t stream_shots(std::uint64_t generation) {
        return session_call<std::size_t>(generation, [](auto& gpu) { return gpu.stream_shots(); });
    }
    std::size_t stream_workspace_bytes(std::uint64_t generation) {
        return session_call<std::size_t>(generation, [](auto& gpu) { return gpu.stream_workspace_bytes(); });
    }
    std::size_t stream_row_capacity(std::uint64_t generation) {
        return session_call<std::size_t>(generation, [](auto& gpu) { return gpu.stream_row_capacity(); });
    }
};
}

void ldpc_bind_window(nb::module_& m) {
    static const char* kDocWindowPlan = "Immutable native temporal window plan.";
    nb::class_<ldpc::WindowPlan>(m, "_WindowPlan", kDocWindowPlan)
        .def(nb::init<const ldpc::PCM&, std::vector<int>, int, int, int>(),
             "pcm"_a, "detector_rounds"_a, "rounds"_a, "window"_a, "commit"_a, kDocWindowPlan)
        .def_prop_ro("pcm", [](const ldpc::WindowPlan& p) { return p.materialise_pcm(); },
            "A fresh copy of the original check matrix.")
        .def_prop_ro("check_count", &ldpc::WindowPlan::check_count, "Rows of the original matrix.")
        .def_prop_ro("bit_count", &ldpc::WindowPlan::bit_count, "Columns of the original matrix.")
        .def_prop_ro("rounds", &ldpc::WindowPlan::round_count, "Number of detector rounds.")
        .def_prop_ro("window", &ldpc::WindowPlan::window_size, "Rounds per window.")
        .def_prop_ro("commit", &ldpc::WindowPlan::commit, "Rounds committed per window step.")
        .def_prop_ro("full_window", &ldpc::WindowPlan::full_window, "Whether one window covers every round.")
        .def_prop_ro("window_count", &ldpc::WindowPlan::window_count,
            "Number of windows.")
        .def_prop_ro("windows", [](const ldpc::WindowPlan& p) {
            nb::list result;
            for (std::size_t index = 0; index < p.window_count(); ++index) {
                ldpc::WindowSlice w = p.materialise(index);
                nb::dict d;
                d["pcm"] = nb::cast(std::move(w.pcm));
                d["rows"] = nb::cast(w.rows); d["columns"] = nb::cast(w.columns);
                d["commit_local_columns"] = nb::cast(w.commit_local_columns);
                d["retire_local_rows"] = nb::cast(w.retire_local_rows);
                d["begin"] = w.begin; d["end"] = w.end; d["commit_end"] = w.commit_end;
                result.append(d);
            }
            return result;
        }, "Fresh copies of each window's matrix, rows, columns, commit and retire maps, and the "
           "begin, end and commit_end rounds.");
    static const char* kDocWindowDecoder = R"doc(Execute a sliding-window plan with the inner decoders prepared by ldpc.window.

Parameters
----------
plan : _WindowPlan
    Plan over the original detector matrix.
inners : list
    One native inner decoder per window. Windows can share an inner decoder.
logical_observables : PCM or None, shape (observable_count, bit_count), default=None
    Observable matrix over the original faults.
chunk_shots : int, default=0
    Outer batch limit in shots. Zero selects automatic chunk sizing.
proof_model : _SectorModel or None, default=None
    Supply the enclosing model for ``proof='logical_sector'``. Each flag
    then certifies the original rows of the sector that supports the
    observables. Otherwise the flag certifies the whole original syndrome.
)doc";
    nb::class_<BoundWindow>(m, "_WindowDecoder", kDocWindowDecoder)
        .def(nb::init<std::shared_ptr<const ldpc::WindowPlan>, nb::list, nb::object, std::size_t, nb::object>(),
             "plan"_a, "inners"_a, "logical_observables"_a = nb::none(), "chunk_shots"_a = 0,
             "proof_model"_a = nb::none(), kDocWindowDecoder)
        .def("batch_decode", &BoundWindow::batch, "syndromes"_a, "num_threads"_a = 0,
             "logical_output"_a = false, "bit_packed"_a = false,
             "Return corrections (or logical rows if ``logical_output`` is True) and proof flags for the "
             "``proof_scope`` rows. With ``bit_packed=True``, inputs and outputs pack eight values per "
             "byte, lowest bit first.")
        .def_prop_ro("proof_scope", &BoundWindow::proof_scope,
             "Return which rows the flags prove, either 'syndrome' (every original row) or 'logical_sector' "
             "(the proof sector's original rows on the enclosing model).")
        .def("_decode_row", &BoundWindow::decode_row, "syndrome"_a.none(), "num_threads"_a = 0,
             "logical_output"_a = false, "Decode one shot and return its output row and proof flag.")
        .def("start_stream", [](BoundWindow& self, std::size_t shots, int num_threads, bool publish_corrections) {
                 const std::uint64_t generation = self.start_stream(shots, num_threads, publish_corrections);
                 // Box the generation under the GIL. If boxing fails, close the
                 // new session without overwriting the exception so no session
                 // leaks.
                 try {
                     return nb::int_(generation);
                 } catch (...) {
                     try { self.stream_close(generation); } catch (...) {}
                     throw;
                 }
             }, "shots"_a, "num_threads"_a = 0,
             "publish_corrections"_a = true, R"doc(Open a session that accepts one detector round at a time.

Parameters
----------
shots : int
    Shots in the session.
num_threads : int, default=0
    Worker count on the CPU. Zero selects the automatic count.
publish_corrections : bool, default=True
    Publish physical corrections at each commitment. A logical-sector
    proof requires ``False`` and returns an empty ``(0, columns)`` block.

Returns
-------
int
    Generation number for subsequent calls. Closing a stale generation
    leaves the active session open. Other calls require the active generation.
)doc")
        .def("stream_next_round", &BoundWindow::stream_next_round, "generation"_a,
            "Return the next non-empty detector round, or None once all input is supplied.")
        .def("stream_next_rows", &BoundWindow::stream_next_rows, "generation"_a,
             nb::rv_policy::move, "Return original detector-row indices expected by the next push, in order.")
        .def("stream_push", &BoundWindow::stream_push, "generation"_a, "syndromes"_a,
            "Push the next round, decode every completed window, and return their commitments.")
        .def("stream_push_round", &BoundWindow::stream_push_round, "generation"_a, "round"_a, "syndromes"_a,
            "Push one round's detector values, shape (shots, len(stream_next_rows)).")
        .def("stream_decode_ready", &BoundWindow::stream_decode_ready, "generation"_a,
            "Decode one ready window, or return False if more rounds are needed.")
        .def("stream_pop_committed", &BoundWindow::stream_pop_committed, "generation"_a,
            "Pop the pending commitment: window, columns, corrections, logical_delta, satisfied and final.")
        .def("stream_finish", &BoundWindow::stream_finish, "generation"_a,
            "Return cumulative logical bits and final proof flags after all commits.")
        .def("stream_close", &BoundWindow::stream_close, "generation"_a,
             "Close the active session for `generation` and release its lease while keeping buffers for reuse. "
             "Stale generations are ignored.")
        .def("stream_shots", &BoundWindow::stream_shots, "generation"_a, "Shots in the open live session.")
        .def("stream_workspace_bytes", &BoundWindow::stream_workspace_bytes, "generation"_a,
            "Return retained stream bytes (CPU rows and pending packets, or CUDA device and pinned storage). "
            "Storage is kept after close.")
        .def("stream_row_capacity", &BoundWindow::stream_row_capacity, "generation"_a,
            "Return active detector-row slots per shot, set at CPU construction or CUDA stream "
            "preparation (0 before then).")
        .def_prop_ro("counters", &BoundWindow::counters,
            "Counters of the most recent batch call or CPU live session: shots, unresolved shots and per-window statistics.")
        .def_prop_ro("workspace_bytes", &BoundWindow::workspace_bytes, "Bytes of retained window workspace.")
        .def_ro("chunk_shots", &BoundWindow::requested_chunk_shots,
            "Return the requested batch chunk size (0 chooses automatically).")
        .def_prop_ro("resolved_chunk_shots", &BoundWindow::resolved_chunk_shots,
            "On CPU, the requested chunk size or the automatic minimum of 1,024 shots. "
            "Automatic staging can grow to 256 shots per worker within 64 MiB, "
            "subject to that minimum. On CUDA, the resolved outer chunk respects "
            "both the window cap and the smallest inner limit.")
        .def_prop_ro("device_bytes_held", &BoundWindow::device_bytes_held,
                     "Mutable device bytes held by the window and its distinct inners. "
                     "Zero on the CPU and after trim().")
        .def("trim", &BoundWindow::trim, R"doc(Release a CUDA sector window's mutable storage.

The window releases outer buffers, transport storage, closed session
storage and each distinct inner's mutable buffers. Immutable maps stay
in memory. The next call sizes its chunk from the available memory.

Raises
------
ValueError
    For a window without CUDA sector inners.
RuntimeError
    While a live stream over any of its inners is open.
)doc")
        .def_prop_ro("composed_chunk_record", &BoundWindow::composed_chunk_record,
                     R"doc(Report the most recent CUDA window chunk calculation.

Returns
-------
dict
    ``lo`` and ``hi`` bound the outer chunk using the inner limits and
    window cap. ``chunk`` is the largest size in that range whose buffer
    growth fits ``budget``. ``growth`` reports that cost across the outer
    buffers and distinct inners. A named sector window ``memory_budget``
    limits growth to the bytes left after retained device storage. Only
    the automatic allowance falls back to ``lo`` if none fits. Before the
    first composition the fields are zero. CPU windows return an empty
    dictionary.
)doc")
        .def_prop_ro("backend", [](const BoundWindow& d) { return d.cpu ? "cpu" : "cuda"; },
            "'cpu' or 'cuda'.");
}
