# C++ test programs

These programs test internals that Python cannot reach, including individual kernel calls, per-call work and memory, injected
faults and C++-only APIs. Decoder outputs are tested in Python.

`tests/cpp/test_cpp_programs.py` builds and runs each program with the arguments and environment variables defined in
`CMakeLists.txt`. To build and run them manually:

```bash
cmake -S . -B build/tests -DLDPC_BUILD_CPP_TESTS=ON
cmake --build build/tests --parallel
ctest --test-dir build/tests --output-on-failure
```

Each program prints any failures and ends with `PASS` or `FAIL`, or exits with status 77 if the processor lacks what it
tests. Shared helpers in `support/` provide assertions (`check.hpp`), matrices and syndromes (`pcm_fixtures.hpp`), random
numbers (`parity_support.hpp`) and two-sector models (`sector_model_input.hpp`).

## Matrices, priors and packed bits

| Program | What it tests |
| --- | --- |
| `axis_layer_plan` | Row and column layers that a kernel updates together |
| `decision_parity` | All implementations of the syndrome check H x = s |
| `fixed_point_codes` | Fixed-point message encodings and int8 sign packing |
| `layer_groups` | Balanced layer groups and member update orders in an ensemble |
| `output_ownership` | Releasing output buffers once, even after an exception |
| `packed_logical_projection_plan` | All implementations of observable projection from packed corrections |
| `pcm_graph` | Check-matrix representation and edge ordering |
| `prior_rank` | Integer codes that preserve prior ordering among identical columns |
| `quantization_report` | Fixed-point prior quantisation reports |

## Belief propagation

| Program | What it tests |
| --- | --- |
| `bp_execution_plan` | Kernel selection and how many shots a batch decodes in parallel |
| `bp_horizontal_edge_parity` | Horizontal BP kernels that map SIMD lanes to row edges |
| `bp_layered_axis_switch` | Schedule changes on a layered BP decoder |
| `bp_round_minimum_history` | Per-bit minimum posteriors across BP iterations for repair |
| `bp_row_summary` | Row summaries after every update |
| `bp_vertical_sweeps` | Bit-by-bit vertical BP sweeps |
| `direct_bp_logical_policy` | Batch decoding that returns observables only |
| `int8_row_rounds` | Single rounds of the int8 row kernels |
| `interframe_refill_signed_zero_parity` | Refilling free SIMD lanes with new shots and signed zeros |

## OSD, LSD and repair pipelines

| Program | What it tests |
| --- | --- |
| `batch_shot_failure_probe` | Isolating a failed shot from the rest of its batch |
| `direct_worker_pool_rule` | Worker-pool sizing for batch decoding |
| `higher_order_decoder` | Higher-order OSD and LSD searches against dense references |
| `logical_reconfigure_fault` | Leaving the decoder unchanged when updating observables fails |
| `lsd_refine_parity` | LSD-0 refinement |
| `lsd_retention` | State retained by an LSD decoder between solves |
| `lsd_solver_parity` | Single-threaded and multi-threaded LSD-0 against a reference solver |
| `maintained_native_batch_adoption` | When batches switch to the multi-shot SIMD BP engine |
| `osd_solver_parity` | OSD-0 and refinement against reference Gaussian elimination |
| `repair_handoff_sanitize` | Sanitising non-finite posteriors before passing them to repair |
| `standalone_flat_preflight` | Input checks and error order for standalone OSD and LSD batches |

## Ensembles

| Program | What it tests |
| --- | --- |
| `ensemble_flat_batch_io` | Padded rows, empty batches and per-call allocations |
| `ensemble_i8_backend_transition` | Disabling int8 SIMD kernels when capped to scalar |
| `ensemble_int8_unfrozen_parity` | Int8 message storage with updating posteriors |
| `ensemble_integer_posterior` | Clearing integer tile state between shots |
| `ensemble_logical_materialisation` | Computing observables without writing a full correction |
| `ensemble_member_sets` | Member sets up to 128 members and per-shot stopping rounds |
| `ensemble_pipeline_race_probe` | Parallel regions under a race detector |
| `ensemble_pipeline_regressions` | Single-shot regressions in ensemble repair pipelines |
| `ensemble_pool_rule` | Creation and release of the repair worker pool |
| `ensemble_refusals` | Validation of unsupported ensemble options |
| `ensemble_rules_probe` | Internal scoring and repair rules hidden from public outputs |
| `ensemble_zero_finaliser` | Batches of all-zero syndromes |
| `member_visit_order` | Order in which kernels visit ensemble members |
| `node_lane_rounds` | Within-shot SIMD kernels that decode one shot across all lanes |
| `serial_ensemble_arrival` | Stopping at the first member that finds a valid solution |
| `serial_ensemble_async_cohort` | Starting new members asynchronously as others finish |
| `serial_ensemble_auto_policy_probe` | Automatic kernel and chunk selection |
| `serial_ensemble_chunk_peak` | Peak memory usage of a call |
| `serial_ensemble_compact_finaliser` | Compact batch finaliser against dense output |
| `serial_ensemble_history` | Posterior history rows passed to repair |
| `serial_ensemble_kernels` | All SIMD ensemble kernels against the scalar implementation |
| `serial_ensemble_member_team_pace` | Decoding one shot across a team of threads |
| `serial_ensemble_score_scale` | Exact integer candidate scoring |
| `serial_ensemble_source_consumer` | Using `ldpc` from an external CMake project |

## Sector passing and windows

| Program | What it tests |
| --- | --- |
| `sector_chunk_rule` | Maximum chunk size within a memory budget |
| `sector_code_interface` | Passing integer messages between sectors |
| `sector_decoder_probe` | End-to-end shots on every route, lifting, repair and work counters |
| `sector_early_end` | Early path termination and two threads sharing one pass |
| `sector_flooding_probe` | Flooding schedule in a sector pass |
| `sector_halves_probe` | Splitting paths into two halves when observables separate by sector |
| `sector_hard_reweight_probe` | Updating priors from hard decisions in the other sector |
| `sector_integer_history_probe` | Integer posterior history during a pass |
| `sector_interface_approx_probe` | Min-sum approximation between sectors |
| `sector_joint_loops` | Scalar and AVX2 joint repair loops against a reference solver |
| `sector_joint_repair` | Joint repair of both sectors against a reference solver |
| `sector_lane_kernels` | All SIMD sector kernels against the scalar implementation |
| `sector_lsd_options` | LSD options for single-sector repair |
| `sector_pair_iteration_probe` | Packing two row edges into one int16 register |
| `sector_path_arrival_probe` | Stopping at the first path with a certified solution |
| `sector_proof_scope` | Lifetime of a certified sector solution |
| `sector_regressions` | Overlapping rows and integer encoding limits |
| `sector_repair_price_probe` | Group costs during sector repair |
| `sector_reweight_plan_probe` | Precomputed plan for updating priors between sectors |
| `sector_rewrite_probe` | Solution equivalence after graph rewriting |
| `sector_round_minimum_history_probe` | Minimum per-bit posterior during a pass |
| `window_decoder_probe` | Sliding windows wrapping an exhaustive decoder, and long-stream work |
| `window_plan_oracle` | Compact window plans against an explicit reference plan |

## Hardware, threads and memory

| Program | What it tests |
| --- | --- |
| `batch_one_persistent_team_probe` | Persistent worker teams kept per thread for single shots |
| `cpu_topology_runtime` | Core and cache topology parsing, even when OpenMP binds threads |
| `memory_budget` | Memory budget detection, including inside containers |
| `simd_kernel_policy` | Instruction-set selection for each execution route |
| `spin_barrier_liveness` | Spin-barrier completion, even with more threads than cores |
| `team_core_placement` | Core placement for thread teams smaller than the machine |

## CUDA

`gpu/` contains the CUDA test programs. `parity`, `repair_parity`, `sector_parity` and `window_parity` compare end-to-end
decoding with the CPU. Each remaining program tests one kernel or memory rule, stated in its top comment.
