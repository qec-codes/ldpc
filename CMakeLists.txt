cmake_minimum_required(VERSION 3.18...3.30)

project(ldpc
    DESCRIPTION "Decoders for quantum and classical LDPC codes, on CPUs and with CUDA"
    LANGUAGES CXX)

if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "ldpc builds for 64-bit targets only.")
endif()

option(LDPC_NATIVE_MARCH
    "Build a host-specific, non-portable binary with -march=native" OFF)
option(LDPC_DISABLE_SIMD
    "Compile out all optional CPU SIMD objects and adoption" OFF)
option(LDPC_ENABLE_CUDA
    "Build the optional CUDA decoder library and Python backend" OFF)
option(LDPC_BUILD_CPP_TESTS
    "Build the stand-alone tests/cpp verification suites and register them with ctest"
    OFF)
option(LDPC_BUILD_CLI
    "Build the program ldpc-decode, which decodes files of shots without Python" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Headers included across targets contain vector code, so LDPC_DISABLE_SIMD sets
# a directory-wide compile definition.
if(LDPC_DISABLE_SIMD)
    add_compile_definitions(LDPC_NO_ISA_DISPATCH)
endif()

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR
   AND APPLE
   AND CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|AppleClang)$"
   AND NOT OpenMP_omp_LIBRARY)
    foreach(_ldpc_libomp_prefix IN ITEMS "/opt/homebrew/opt/libomp" "/usr/local/opt/libomp")
        if(EXISTS "${_ldpc_libomp_prefix}/include/omp.h"
           AND EXISTS "${_ldpc_libomp_prefix}/lib/libomp.dylib")
            list(APPEND CMAKE_PREFIX_PATH "${_ldpc_libomp_prefix}")
            set(OpenMP_ROOT "${_ldpc_libomp_prefix}" CACHE PATH "Homebrew libomp prefix")
            set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${_ldpc_libomp_prefix}/include"
                CACHE STRING "OpenMP CXX flags" FORCE)
            set(OpenMP_CXX_LIB_NAMES "omp" CACHE STRING "OpenMP CXX library names" FORCE)
            set(OpenMP_omp_LIBRARY "${_ldpc_libomp_prefix}/lib/libomp.dylib"
                CACHE FILEPATH "OpenMP runtime library" FORCE)
            break()
        endif()
    endforeach()
endif()

find_package(OpenMP)
find_package(Threads REQUIRED)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR
   AND NOT CMAKE_CONFIGURATION_TYPES
   AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

include(CheckCXXCompilerFlag)
include(CheckCXXSourceCompiles)

# The compiler ID by itself does not distinguish clang++ from clang-cl. Do not
# pass GNU driver flags to MSVC-style frontends, and detect the target
# architecture from predefined macros, which also work in cross-builds.
set(_ldpc_gnu_style_frontend OFF)
if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$"
   AND NOT (CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC"))
    set(_ldpc_gnu_style_frontend ON)
endif()
set(_ldpc_msvc_style_frontend OFF)
if(MSVC OR CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
    set(_ldpc_msvc_style_frontend ON)
endif()
# CheckCXX* caches its results. Clear target-sensitive probes on every configure
# so reusing a build directory with a different target, architecture list or ABI
# flag does not keep a stale x86-64 or AVX result.
unset(_ldpc_compiler_targets_x86_64 CACHE)
check_cxx_source_compiles(
    "
#if !defined(__x86_64__) && !defined(_M_X64)
#error compiler target is not x86-64
#endif
static_assert(sizeof(void*) == 8, \"compiler target is not 64-bit x86\");
int main() { return 0; }
"
    _ldpc_compiler_targets_x86_64)

# Probe for AArch64 in the same way. Advanced SIMD (NEON) is mandatory on
# AArch64, so checking the target is enough and no compiler flag or runtime
# feature check is needed.
unset(_ldpc_compiler_targets_aarch64_neon CACHE)
check_cxx_source_compiles(
    "
#if !defined(__aarch64__) && !defined(_M_ARM64)
#error compiler target is not AArch64
#endif
#if !defined(__ARM_NEON)
#error compiler target has no Advanced SIMD
#endif
#include <arm_neon.h>
int main() {
    const float32x4_t v = vdupq_n_f32(1.0f);
    return vgetq_lane_f32(v, 0) > 0.0f ? 0 : 1;
}
"
    _ldpc_compiler_targets_aarch64_neon)

set(_ldpc_release_extra_flags)
set(_ldpc_native_march_enabled OFF)
if(_ldpc_gnu_style_frontend)
    list(APPEND _ldpc_release_extra_flags "-O3" "-funroll-loops")
endif()
if(_ldpc_gnu_style_frontend AND LDPC_NATIVE_MARCH)
    unset(_ldpc_has_march_native CACHE)
    check_cxx_compiler_flag("-march=native" _ldpc_has_march_native)
    if(_ldpc_has_march_native)
        list(APPEND _ldpc_release_extra_flags "-march=native")
        set(_ldpc_native_march_enabled ON)
    endif()
endif()
# Apply project tuning as directory compile options so cached toolchain flags
# remain unchanged when CMake reconfigures.
foreach(_ldpc_release_flag IN LISTS _ldpc_release_extra_flags)
    add_compile_options(
        "$<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:${_ldpc_release_flag}>")
endforeach()
# Work around GCC bug 123416, which drops a store still read by a called function (12.5, 13.4, 14.3, 15.1, 15.2 and
# versions in between). Targets linking ldpc::core inherit this flag too.
set(_ldpc_no_modref
    "$<$<AND:$<COMPILE_LANG_AND_ID:CXX,GNU>,$<VERSION_GREATER_EQUAL:$<CXX_COMPILER_VERSION>,12>>:-fno-ipa-modref>")
add_compile_options("${_ldpc_no_modref}")

add_library(ldpc_core INTERFACE)
add_library(ldpc::core ALIAS ldpc_core)
target_include_directories(ldpc_core INTERFACE src_cpp)
target_compile_features(ldpc_core INTERFACE cxx_std_20)
target_compile_options(ldpc_core INTERFACE "${_ldpc_no_modref}")
if(WIN32)
    # Link Windows wait-on-address support for the thread teams (decoders/core/detail/persistent_team.hpp).
    target_link_libraries(ldpc_core INTERFACE synchronization)
endif()
if(_ldpc_gnu_style_frontend)
    # Header-template decoder arithmetic is part of the byte-parity contract.
    # Put these target options after caller/toolchain flags so an inherited
    # -ffast-math cannot silently relax sign, NaN, or reassociation semantics.
    target_compile_options(ldpc_core INTERFACE
        "$<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math>"
        "$<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>")
    # GCC's compiler driver also interprets -ffast-math while linking and may
    # select fast-math startup state (including FTZ/DAZ). Cancel an inherited
    # flag late on every C++ consumer link as well as on each compilation.
    target_link_options(ldpc_core INTERFACE
        "$<$<LINK_LANGUAGE:CXX>:-fno-fast-math>")
elseif(_ldpc_msvc_style_frontend)
    target_compile_options(ldpc_core INTERFACE
        "$<$<COMPILE_LANGUAGE:CXX>:/fp:precise>")
endif()
# Compile CPU kernels into one static library so ISA-specific code stays in
# separate translation units. The Python module and public headers keep the
# baseline ISA when LDPC_NATIVE_MARCH=OFF (the default) and keep a single
# object layout in all builds. Each instruction set is enabled only on its own
# source files and called through runtime dispatch compiled without those flags.
#
# This library collects every ISA-flagged object in the project so they share
# one link dependency and one CPUID probe while keeping per-file ISA flags
# isolated.
add_library(ldpc_cpu_kernels STATIC
    src_cpp/ldpc/runtime/backend_registry.cpp
    src_cpp/ldpc/runtime/cpu_topology.cpp
    src_cpp/ldpc/runtime/memory_budget.cpp
    src_cpp/ldpc/runtime/memory/probe.cpp
    src_cpp/ldpc/decoders/isa_neutral_std.cpp
    src_cpp/ldpc/decoders/bp/scalar_executor.cpp
    src_cpp/ldpc/decoders/bp/simd_executor_dispatch.cpp
    src_cpp/ldpc/decoders/ensemble/simd/serial_ensemble_scalar.cpp
    src_cpp/ldpc/decoders/ensemble/simd/serial_ensemble_anyaxis.cpp
    src_cpp/ldpc/decoders/ensemble/simd/serial_ensemble_dispatch.cpp
    src_cpp/ldpc/decoders/ensemble/simd/serial_ensemble_vertical_i16.cpp
    src_cpp/ldpc/decoders/bp/cpu/simd/horizontal_edge.cpp
    src_cpp/ldpc/decoders/bp/cpu/simd/horizontal_wave.cpp
    src_cpp/ldpc/decoders/bp/cpu/simd/vertical_wave.cpp
    src_cpp/ldpc/decoders/bp/cpu/simd/vertical_wave_i16.cpp
    src_cpp/ldpc/decoders/sector/sector_priors.cpp
    src_cpp/ldpc/decoders/sector/simd/sector_simd.cpp)
add_library(ldpc::cpu_kernels ALIAS ldpc_cpu_kernels)
target_link_libraries(ldpc_cpu_kernels PRIVATE Threads::Threads)
set_target_properties(ldpc_cpu_kernels PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES)
target_include_directories(ldpc_cpu_kernels PRIVATE src_cpp)
target_compile_features(ldpc_cpu_kernels PRIVATE cxx_std_20)
if(_ldpc_gnu_style_frontend)
    target_compile_options(ldpc_cpu_kernels PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math>"
        "$<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>")
elseif(_ldpc_msvc_style_frontend)
    target_compile_options(ldpc_cpu_kernels PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:/fp:precise>")
endif()
if(LDPC_DISABLE_SIMD)
    target_compile_definitions(ldpc_cpu_kernels PRIVATE LDPC_DISABLE_SIMD=1)
endif()
target_link_libraries(ldpc_core INTERFACE ldpc_cpu_kernels)

# ldpc_cpu_objects(<definition> <flags> <source>...) compiles sources under src_cpp/ldpc/decoders for one instruction
# set and defines <definition>=1 so dispatchers know those kernels are built. Pass only the ISA flags checked by the
# kernel's runtime probe.
function(ldpc_cpu_objects definition flags)
    list(TRANSFORM ARGN PREPEND "src_cpp/ldpc/decoders/" OUTPUT_VARIABLE sources)
    target_sources(ldpc_cpu_kernels PRIVATE ${sources})
    set_source_files_properties(${sources} PROPERTIES COMPILE_OPTIONS "${flags};-ffp-contract=off")
    target_compile_definitions(ldpc_cpu_kernels PRIVATE ${definition}=1)
endfunction()

# Per-file flags such as -mavx2 cannot compile an arm64+x86_64 universal object, so universal binaries use the scalar
# kernels.
set(_ldpc_vector_objects OFF)
if(NOT LDPC_DISABLE_SIMD AND _ldpc_gnu_style_frontend AND NOT (APPLE AND "${CMAKE_OSX_ARCHITECTURES}" MATCHES ";"))
    set(_ldpc_vector_objects ON)
endif()
if(_ldpc_vector_objects AND _ldpc_compiler_targets_x86_64)
    unset(_ldpc_has_avx2 CACHE)
    check_cxx_compiler_flag("-mavx2 -mfma -mbmi2" _ldpc_has_avx2)
    if(_ldpc_has_avx2)
        ldpc_cpu_objects(LDPC_HAVE_SERIAL_ENSEMBLE_AVX2 "-mavx2" ensemble/simd/serial_ensemble_avx2.cpp
            ensemble/simd/serial_ensemble_avx2_f64.cpp ensemble/simd/serial_ensemble_avx2_i16.cpp)
        ldpc_cpu_objects(LDPC_BP_SIMD_AVX2 "-mavx2;-mfma;-mbmi2" bp/simd_executor_avx2.cpp)
        target_compile_definitions(ldpc_cpu_kernels INTERFACE LDPC_BP_SIMD_AVX2=1)
        ldpc_cpu_objects(LDPC_HAVE_SECTOR_AVX2 "-mavx2;-mfma;-mbmi2" sector/simd/sector_simd_avx2.cpp)
        ldpc_cpu_objects(LDPC_HAVE_BP_HORIZONTAL_EDGE_AVX2 "-mavx2" bp/cpu/simd/horizontal_edge_avx2.cpp)
        ldpc_cpu_objects(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_AVX2 "-mavx2"
            ensemble/simd/serial_ensemble_vertical_avx2.cpp)
        ldpc_cpu_objects(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16 "-mavx2"
            ensemble/simd/serial_ensemble_vertical_crossshot_i16.cpp)
        ldpc_cpu_objects(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX2 "-mavx2"
            bp/cpu/simd/serial_ensemble_nodelane_i16_avx2.cpp ensemble/simd/serial_ensemble_edge_i16_avx2.cpp)
        ldpc_cpu_objects(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_AVX2 "-mavx2"
            bp/cpu/simd/serial_ensemble_nodelane_i8_avx2.cpp)
        ldpc_cpu_objects(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX2 "-mavx2" bp/cpu/simd/serial_ensemble_nodelane_avx2.cpp)
        ldpc_cpu_objects(LDPC_HAVE_BP_VERTICAL_WAVE_I16_AVX2 "-mavx2" bp/cpu/simd/vertical_wave_i16_avx2.cpp)
    endif()
    # CPU support beyond AVX512F and AVX512DQ varies, so each kernel specifies any extra extensions it requires.
    unset(_ldpc_has_avx512 CACHE)
    check_cxx_compiler_flag("-mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx512cd" _ldpc_has_avx512)
    if(_ldpc_has_avx512)
        set(_ldpc_avx512 "-mavx512f;-mavx512dq")
        ldpc_cpu_objects(LDPC_HAVE_SERIAL_ENSEMBLE_AVX512 "${_ldpc_avx512}"
            ensemble/simd/serial_ensemble_avx512.cpp ensemble/simd/serial_ensemble_avx512_f64.cpp)
        ldpc_cpu_objects(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_AVX512 "${_ldpc_avx512}"
            bp/cpu/simd/serial_ensemble_nodelane_avx512.cpp bp/cpu/simd/serial_ensemble_nodelane_avx512_f64.cpp)
        ldpc_cpu_objects(LDPC_HAVE_SERIAL_ENSEMBLE_I16_AVX512 "${_ldpc_avx512};-mavx512bw"
            ensemble/simd/serial_ensemble_avx512_i16.cpp)
        ldpc_cpu_objects(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16_AVX512 "${_ldpc_avx512};-mavx512bw"
            ensemble/simd/serial_ensemble_vertical_crossshot_avx512_i16.cpp)
        ldpc_cpu_objects(LDPC_BP_SIMD_AVX512 "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl" bp/simd_executor_avx512.cpp)
        target_compile_definitions(ldpc_cpu_kernels INTERFACE LDPC_BP_SIMD_AVX512=1)
        ldpc_cpu_objects(LDPC_HAVE_SECTOR_AVX512 "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512cd"
            sector/simd/sector_simd_avx512.cpp)
        ldpc_cpu_objects(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_AVX512 "${_ldpc_avx512};-mavx512bw;-mavx512vl"
            bp/cpu/simd/serial_ensemble_nodelane_i16_avx512.cpp
            bp/cpu/simd/serial_ensemble_nodelane_i16_avx512_w32.cpp ensemble/simd/serial_ensemble_edge_i16_avx512.cpp)
        ldpc_cpu_objects(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_AVX512 "${_ldpc_avx512};-mavx512bw;-mavx512vl"
            bp/cpu/simd/serial_ensemble_nodelane_i8_avx512.cpp)
        ldpc_cpu_objects(LDPC_HAVE_BP_VERTICAL_WAVE_I16_AVX512 "${_ldpc_avx512};-mavx512bw;-mavx512vl"
            bp/cpu/simd/vertical_wave_i16_avx512.cpp)
        ldpc_cpu_objects(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_AVX512 "${_ldpc_avx512}"
            ensemble/simd/serial_ensemble_vertical_avx512.cpp)
    endif()
endif()
# NEON is mandatory on AArch64, so its objects need no flag or runtime check.
if(_ldpc_vector_objects AND _ldpc_compiler_targets_aarch64_neon)
    ldpc_cpu_objects(LDPC_BP_SIMD_NEON "" bp/simd_executor_neon.cpp)
    target_compile_definitions(ldpc_cpu_kernels INTERFACE LDPC_BP_SIMD_NEON=1)
    ldpc_cpu_objects(LDPC_HAVE_BP_HORIZONTAL_EDGE_NEON "" bp/cpu/simd/horizontal_edge_neon.cpp)
    ldpc_cpu_objects(LDPC_HAVE_BP_VERTICAL_WAVE_I16_NEON "" bp/cpu/simd/vertical_wave_i16_neon.cpp)
    ldpc_cpu_objects(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_NEON "" bp/cpu/simd/serial_ensemble_nodelane_neon.cpp)
    ldpc_cpu_objects(LDPC_HAVE_SERIAL_ENSEMBLE_I16_NEON "" ensemble/simd/serial_ensemble_neon_i16.cpp)
    ldpc_cpu_objects(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_CROSSSHOT_I16_NEON ""
        ensemble/simd/serial_ensemble_vertical_crossshot_neon_i16.cpp)
    ldpc_cpu_objects(LDPC_HAVE_SERIAL_ENSEMBLE_NEON "" ensemble/simd/serial_ensemble_neon.cpp)
    ldpc_cpu_objects(LDPC_HAVE_SERIAL_ENSEMBLE_VERTICAL_NEON "" ensemble/simd/serial_ensemble_vertical_neon.cpp)
    ldpc_cpu_objects(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I16_NEON ""
        bp/cpu/simd/serial_ensemble_nodelane_i16_neon.cpp ensemble/simd/serial_ensemble_edge_i16_neon.cpp)
    ldpc_cpu_objects(LDPC_HAVE_SERIAL_ENSEMBLE_NODELANE_I8_NEON "" bp/cpu/simd/serial_ensemble_nodelane_i8_neon.cpp)
    ldpc_cpu_objects(LDPC_HAVE_SECTOR_NEON "" sector/simd/sector_simd_neon.cpp)
endif()

if(_ldpc_native_march_enabled)
    message(STATUS
        "ldpc: LDPC_NATIVE_MARCH is ON; the resulting binary is "
        "host-specific and outside the baseline-ISA portability guarantee")
elseif(LDPC_NATIVE_MARCH)
    message(WARNING
        "ldpc: LDPC_NATIVE_MARCH was requested, but this compiler does "
        "not accept -march=native; retaining the portable baseline ISA")
endif()
# Outside Release builds, per-ISA objects emit out-of-line copies of shared
# inline helpers (scalar quantisation, table lookups, BP numerics and standard
# library templates), and the linker uses one ISA's copy across all routes.
# tools/lint/run_isa_comdat_gate.sh checks this.
if(_ldpc_vector_objects AND _ldpc_compiler_targets_x86_64 AND _ldpc_has_avx2
   AND NOT CMAKE_BUILD_TYPE STREQUAL "Release")
    message(WARNING
        "ldpc: the AVX2/AVX-512 objects are built and the build type is "
        "'${CMAKE_BUILD_TYPE}', not Release. Outside Release a shared inline "
        "helper compiled for one ISA can run on every route, and a host "
        "without that ISA stops with SIGILL. Build with "
        "CMAKE_BUILD_TYPE=Release (the Release configuration on a "
        "multi-config generator), or set LDPC_DISABLE_SIMD=ON.")
endif()


if(OpenMP_CXX_FOUND)
    target_link_libraries(ldpc_cpu_kernels PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(ldpc_core INTERFACE OpenMP::OpenMP_CXX)
    message(STATUS "ldpc: OpenMP enabled")
else()
    message(STATUS "ldpc: OpenMP not found; batch decode will run serially")
endif()

# Build the C++ test programs and register their ctest runs. tests/cpp/test_cpp_programs.py builds these targets in a
# separate directory and runs each one as a pytest case. This block runs only when ldpc is the top-level CMake project.
if(LDPC_BUILD_CPP_TESTS AND CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    enable_testing()
    # Build ldpc_<name> and register ctest <name> for each tests/cpp/<name>.cpp entry. Add "skip" when exit code 77
    # indicates a missing build option or CPU feature (otherwise 77 fails), and "assert" to keep assert() active in
    # Release builds. Every target inherits the strict floating-point flags from ldpc::core.
    set(_ldpc_cpp_suites
        "axis_layer_plan"
        "batch_one_persistent_team_probe|skip"
        "batch_shot_failure_probe"
        "bp_execution_plan"
        "bp_horizontal_edge_parity|skip"
        "bp_layered_axis_switch"
        "bp_round_minimum_history|assert"
        "bp_row_summary"
        "bp_vertical_sweeps"
        "cpu_topology_runtime|skip"
        "decision_parity"
        "direct_bp_logical_policy"
        "direct_worker_pool_rule"
        "ensemble_flat_batch_io"
        "ensemble_i8_backend_transition|skip"
        "ensemble_int8_unfrozen_parity"
        "ensemble_integer_posterior|skip"
        "ensemble_logical_materialisation"
        "ensemble_member_sets"
        "ensemble_pipeline_race_probe"
        "ensemble_pipeline_regressions"
        "ensemble_pool_rule"
        "ensemble_refusals"
        "ensemble_rules_probe"
        "ensemble_zero_finaliser"
        "fixed_point_codes"
        "gpu/repair_batch_plan"
        "higher_order_decoder|assert"
        "int8_row_rounds|skip"
        "interframe_refill_signed_zero_parity|skip"
        "layer_groups"
        "logical_reconfigure_fault"
        "lsd_refine_parity"
        "lsd_retention"
        "lsd_solver_parity"
        "maintained_native_batch_adoption"
        "member_visit_order|skip"
        "memory_budget"
        "node_lane_rounds"
        "osd_solver_parity|assert"
        "output_ownership|assert"
        "packed_logical_projection_plan"
        "pcm_graph"
        "prior_rank"
        "quantization_report"
        "repair_handoff_sanitize"
        "sector_chunk_rule"
        "sector_code_interface|assert"
        "sector_decoder_probe|assert"
        "sector_early_end|assert"
        "sector_flooding_probe|assert"
        "sector_halves_probe|assert"
        "sector_hard_reweight_probe"
        "sector_integer_history_probe"
        "sector_interface_approx_probe"
        "sector_joint_loops"
        "sector_joint_repair|assert"
        "sector_lane_kernels|assert"
        "sector_lsd_options"
        "sector_pair_iteration_probe|skip|assert"
        "sector_path_arrival_probe|skip"
        "sector_proof_scope"
        "sector_regressions"
        "sector_repair_price_probe"
        "sector_reweight_plan_probe"
        "sector_rewrite_probe"
        "sector_round_minimum_history_probe"
        "serial_ensemble_arrival"
        "serial_ensemble_async_cohort|skip"
        "serial_ensemble_auto_policy_probe|assert"
        "serial_ensemble_chunk_peak|skip"
        "serial_ensemble_compact_finaliser|assert|skip"
        "serial_ensemble_history|skip"
        "serial_ensemble_kernels|skip"
        "serial_ensemble_member_team_pace|skip"
        "serial_ensemble_score_scale"
        "serial_ensemble_source_consumer|assert"
        "simd_kernel_policy"
        "spin_barrier_liveness"
        "standalone_flat_preflight"
        "team_core_placement|skip"
        "window_decoder_probe"
        "window_plan_oracle")

    foreach(_ldpc_cpp_suite IN LISTS _ldpc_cpp_suites)
        string(REPLACE "|" ";" _ldpc_suite_flags "${_ldpc_cpp_suite}")
        list(POP_FRONT _ldpc_suite_flags _ldpc_suite_source)
        string(REPLACE "/" "_" _ldpc_suite_test "${_ldpc_suite_source}")
        set(_ldpc_suite_target "ldpc_${_ldpc_suite_test}")
        add_executable(${_ldpc_suite_target} "tests/cpp/${_ldpc_suite_source}.cpp")
        target_link_libraries(${_ldpc_suite_target} PRIVATE ldpc::core)
        if(_ldpc_gnu_style_frontend)
            target_compile_options(${_ldpc_suite_target} PRIVATE
                -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion)
        endif()
        if("assert" IN_LIST _ldpc_suite_flags)
            target_compile_options(${_ldpc_suite_target} PRIVATE -UNDEBUG)
        endif()
        add_test(NAME ${_ldpc_suite_test} COMMAND ${_ldpc_suite_target})
        if("skip" IN_LIST _ldpc_suite_flags)
            set_tests_properties(${_ldpc_suite_test} PROPERTIES SKIP_RETURN_CODE 77)
        endif()
    endforeach()

    # Visit replay and repair-row observation exist only in these test binaries.
    target_compile_definitions(ldpc_sector_integer_history_probe PRIVATE
        LDPC_SECTOR_TRACE_TESTING=1)
    target_compile_definitions(ldpc_sector_flooding_probe PRIVATE
        LDPC_SECTOR_TRACE_TESTING=1)

    # Direct BP tests link the same baseline and ISA executor objects as the
    # Python extension via ldpc::core. No separate test copy is compiled.
    target_compile_definitions(ldpc_direct_worker_pool_rule PRIVATE
        LDPC_DIRECT_SIMD_POOL_TESTING=1)
    target_compile_definitions(ldpc_maintained_native_batch_adoption PRIVATE
        LDPC_DIRECT_SIMD_POOL_TESTING=1
        LDPC_MAINTAINED_NATIVE_BATCH_TESTING=1)
    target_compile_definitions(ldpc_pcm_graph PRIVATE
        LDPC_PCM_GRAPH_TESTING=1)
    # Enable a friend declaration (emitting no code) so the probe can pass a
    # hostile posterior row directly to the pipelines' private repair entry.
    target_compile_definitions(ldpc_repair_handoff_sanitize PRIVATE
        LDPC_REPAIR_HANDOFF_TESTING=1)
    # Enable a friend declaration (emitting no code) so the test can compare
    # the BP stage's round-minimum history plane against a replay reference.
    target_compile_definitions(ldpc_bp_round_minimum_history PRIVATE
        LDPC_ROUND_HISTORY_TESTING=1)
    # Enable two test hooks defined only on this target. The first adds a friend
    # declaration on SerialScheduleEnsemble (emitting no code) to expose each
    # member's prior-NLL storage. The second compiles the repair-solve spy (its
    # log, mutex and four recording calls in the LSD/OSD adapters) into this
    # binary only. Neither is included in shipped builds.
    target_compile_definitions(ldpc_ensemble_rules_probe PRIVATE
        LDPC_MEMBER_TEAM_SCORE_TESTING=1
        LDPC_ENSEMBLE_REPAIR_SPY=1)

    # This test interposes GOMP_parallel in its own binary to count how many
    # threads a nested OpenMP region requests, regardless of runtime limits. It
    # uses dlsym(RTLD_NEXT, ...) to call libgomp's real entry point and
    # --export-dynamic so every linker resolves calls to the wrapper.
    target_link_libraries(ldpc_serial_ensemble_async_cohort
        PRIVATE ${CMAKE_DL_LIBS})
    set_target_properties(ldpc_serial_ensemble_async_cohort PROPERTIES
        ENABLE_EXPORTS ON)
    # The chunk-peak suite reaches the real fopen the same way.
    target_link_libraries(ldpc_serial_ensemble_chunk_peak
        PRIVATE ${CMAKE_DL_LIBS})

    # ldpc_cpp_run(<name> <program> [SKIP] [PRINTS <regex>] [ARGS ...] [ENV ...]) adds another ctest run. SKIP treats
    # exit code 77 as skipped. PRINTS passes when the output matches <regex> regardless of exit code, though an abort
    # still fails.
    function(ldpc_cpp_run name program)
        cmake_parse_arguments(PARSE_ARGV 2 run "SKIP" "PRINTS" "ARGS;ENV")
        add_test(NAME ${name} COMMAND ldpc_${program} ${run_ARGS})
        set_tests_properties(${name} PROPERTIES ENVIRONMENT "${run_ENV}")
        if(run_SKIP)
            set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
        endif()
        if(DEFINED run_PRINTS)
            set_tests_properties(${name} PROPERTIES PASS_REGULAR_EXPRESSION "${run_PRINTS}")
        endif()
    endfunction()

    # Check that injecting corruption makes the probe report a failure.
    ldpc_cpp_run(sector_integer_history_corruption sector_integer_history_probe ARGS --corrupt-shadow
        PRINTS "history fold")

    # Test mixed soft and hard sector paths with per-path fractions or check rules. _res restores the prior residual.
    ldpc_cpp_run(sector_integer_history_mixed_fractions sector_integer_history_probe ARGS --arm b8h_f12)
    ldpc_cpp_run(sector_integer_history_mixed_rules sector_integer_history_probe ARGS --arm b8h_mr)
    ldpc_cpp_run(sector_integer_history_mixed_rules_i16 sector_integer_history_probe ARGS --arm b16h_mr)
    ldpc_cpp_run(sector_integer_history_mixed_rules_residual sector_integer_history_probe ARGS --arm b16h_mr_res)

    # Force narrower kernels on a CPU that would otherwise select wider ones.
    ldpc_cpp_run(serial_ensemble_kernels_avx2_cap serial_ensemble_kernels SKIP ENV LDPC_SIMD_BACKEND=avx2)
    ldpc_cpp_run(node_lane_rounds_avx2_cap node_lane_rounds ENV LDPC_SIMD_BACKEND=avx2)
    ldpc_cpp_run(sector_round_minimum_history_probe_avx2_cap sector_round_minimum_history_probe
        ENV LDPC_SIMD_BACKEND=avx2)
    ldpc_cpp_run(quantization_report_scalar_cap quantization_report ENV LDPC_SIMD_BACKEND=scalar)
    ldpc_cpp_run(sector_decoder_probe_scalar_cap sector_decoder_probe ENV LDPC_SIMD_BACKEND=scalar)
    ldpc_cpp_run(sector_early_end_scalar_cap sector_early_end ENV LDPC_SIMD_BACKEND=scalar)
    ldpc_cpp_run(bp_round_minimum_history_scalar_cap bp_round_minimum_history ENV LDPC_SIMD_BACKEND=scalar)
    ldpc_cpp_run(sector_round_minimum_history_probe_scalar_cap sector_round_minimum_history_probe
        ENV LDPC_SIMD_BACKEND=scalar)

    # Test thread teams with CPU binding, thread limits, active waiting and small machines.
    set(cores OMP_PROC_BIND=close OMP_PLACES=cores)
    set(threads OMP_PROC_BIND=close OMP_PLACES=threads)
    ldpc_cpp_run(cpu_topology_runtime_bound_cores cpu_topology_runtime SKIP ARGS --places ENV ${cores})
    ldpc_cpp_run(cpu_topology_runtime_places_alone cpu_topology_runtime SKIP ARGS --places ENV OMP_PLACES=threads)
    ldpc_cpp_run(cpu_topology_runtime_bound_leader cpu_topology_runtime SKIP
        ARGS --bound ENV ${cores} OMP_WAIT_POLICY=active)
    ldpc_cpp_run(team_core_placement_bound team_core_placement SKIP ARGS --bound ENV ${threads})
    ldpc_cpp_run(team_core_placement_spread team_core_placement SKIP ARGS --spread ENV ${threads})
    ldpc_cpp_run(ensemble_member_team_placement ensemble_rules_probe SKIP ARGS --placement ENV ${threads})
    ldpc_cpp_run(persistent_team_placement spin_barrier_liveness SKIP ARGS --placement)
    ldpc_cpp_run(spin_wait_wake_latency spin_barrier_liveness SKIP ARGS --wake-latency)
    set_tests_properties(batch_one_persistent_team_probe
        PROPERTIES ENVIRONMENT "OMP_PROC_BIND=false;OMP_DYNAMIC=false;OMP_WAIT_POLICY=passive")
    ldpc_cpp_run(batch_one_persistent_team_active batch_one_persistent_team_probe SKIP
        ARGS --active ENV OMP_PROC_BIND=false OMP_WAIT_POLICY=active)
    ldpc_cpp_run(batch_one_persistent_team_bound batch_one_persistent_team_probe SKIP ARGS --bound ENV ${cores})
    # Set a timeout because a team that fails to decline hangs.
    set_tests_properties(batch_one_persistent_team_probe batch_one_persistent_team_active batch_one_persistent_team_bound
        PROPERTIES TIMEOUT 300)
    set_tests_properties(lsd_solver_parity PROPERTIES ENVIRONMENT OMP_WAIT_POLICY=passive)
    ldpc_cpp_run(serial_ensemble_arrival_one_thread serial_ensemble_arrival ENV OMP_THREAD_LIMIT=1)
    ldpc_cpp_run(serial_ensemble_member_team_pace_thread_limit serial_ensemble_member_team_pace SKIP
        ENV OMP_THREAD_LIMIT=2)
    ldpc_cpp_run(sector_path_team_thread_limit sector_repair_price_probe SKIP ARGS --omp-env ENV OMP_THREAD_LIMIT=2)
    ldpc_cpp_run(sector_path_team_bound_places sector_repair_price_probe SKIP ARGS --omp-env ENV ${cores})
    ldpc_cpp_run(sector_owner_budget_fork sector_repair_price_probe SKIP ARGS --fork-budget)
    set(halves OMP_DYNAMIC=false OMP_NUM_THREADS=8)
    ldpc_cpp_run(sector_halves_close sector_halves_probe ENV ${halves} ${threads} OMP_THREAD_LIMIT=8)
    list(APPEND halves OMP_PROC_BIND=spread OMP_PLACES=cores)
    ldpc_cpp_run(sector_halves_spread_1 sector_halves_probe ENV ${halves} OMP_THREAD_LIMIT=1)
    ldpc_cpp_run(sector_halves_spread_5 sector_halves_probe ENV ${halves} OMP_THREAD_LIMIT=5)
    ldpc_cpp_run(sector_halves_spread_8 sector_halves_probe ENV ${halves} OMP_THREAD_LIMIT=8)
    ldpc_cpp_run(async_cohort_one_thread serial_ensemble_async_cohort SKIP ENV OMP_NUM_THREADS=1)
    ldpc_cpp_run(async_cohort_two_threads serial_ensemble_async_cohort SKIP ENV OMP_NUM_THREADS=2)
    ldpc_cpp_run(async_cohort_four_threads serial_ensemble_async_cohort SKIP ENV OMP_NUM_THREADS=4)
endif()

if(LDPC_ENABLE_CUDA)
    include(cmake/cuda.cmake)
endif()
if(LDPC_BUILD_CLI)
    add_subdirectory(cli)
endif()

if(SKBUILD)
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(nanobind CONFIG REQUIRED)
    if(MINGW)
        # Python 3.10 and 3.11 headers detect 64-bit Windows only under MSVC. Under MinGW they otherwise assume 32-bit
        # Windows and silently use the wrong object layout (checked in ldpc_bindings.cpp).
        add_compile_definitions(MS_WIN64)
    endif()

    set(LDPC_PYTHON_BUILD_DIR ${CMAKE_CURRENT_BINARY_DIR}/python)
    set(LDPC_PYTHON_PKG_DIR ${LDPC_PYTHON_BUILD_DIR}/ldpc)

    file(MAKE_DIRECTORY ${LDPC_PYTHON_PKG_DIR})
    file(COPY ${PROJECT_SOURCE_DIR}/python/ldpc/
        DESTINATION ${LDPC_PYTHON_PKG_DIR})

    # The binding sources instantiate the public decoder templates. Baseline and
    # ISA-specific BP executor objects are compiled once in ldpc_cpu_kernels and
    # linked transitively through ldpc_core.
    set(_ldpc_module_sources
        src_python/ldpc_bindings.cpp
        src_python/ldpc_sector_bindings.cpp
        src_python/ldpc_window_bindings.cpp)

    # Decoder templates are instantiated in the binding translation unit, so
    # nanobind's default trailing -Os would override the project's Release
    # optimisation flags for most of the decoder implementation.
    #
    # NOSTRIP disables link-time stripping in `nanobind_add_module`, which
    # otherwise passes `-Wl,-s` via `nanobind_strip()`. scikit-build-core still
    # strips on install (`install.strip`, default TRUE). When stripped, `nm`
    # reports "no symbols" and `perf` attributes samples to `_core.so[+0x...]`
    # offsets without kernel function names.
    #
    # Installed wheels stay stripped, while local builds with
    # `pip install . --config-settings=install.strip=false` keep symbols for
    # profiling. Keeping symbols only adds metadata and does not change the
    # generated instructions.
    #
    # NB_SUPPRESS_WARNINGS marks the nanobind and Python include directories as
    # system headers so compiler warnings apply only to ldpc's sources without
    # changing the generated code.
    nanobind_add_module(_core NOMINSIZE NOSTRIP NB_SUPPRESS_WARNINGS ${_ldpc_module_sources})
    get_target_property(_ldpc_vector_backends ldpc_cpu_kernels INTERFACE_COMPILE_DEFINITIONS)
    if(NOT _ldpc_vector_backends)
        set(_ldpc_vector_backends "none")
    endif()
    message(STATUS "ldpc: vector backends built -- ${_ldpc_vector_backends} (selected at runtime beside the scalar one)")
    target_include_directories(_core PRIVATE ${PROJECT_SOURCE_DIR}/src_cpp)
    target_link_libraries(_core PRIVATE ldpc_core)
    if(LDPC_ENABLE_CUDA)
        target_link_libraries(_core PRIVATE ldpc_cuda)
    endif()
    set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${LDPC_PYTHON_PKG_DIR})

    # ldpc._order provides higher-order OSD and LSD repairs and loads only when a decoder uses a positive order,
    # keeping that code out of _core. Linking the same library gives _order a separate copy of its process state.
    # _order shares _core's PCM and enum types via nanobind's type registry because both modules build with the same
    # nanobind checkout and compiler and the package imports _core first.
    nanobind_add_module(_order NOMINSIZE NOSTRIP NB_SUPPRESS_WARNINGS src_python/ldpc_order_bindings.cpp)
    target_include_directories(_order PRIVATE ${PROJECT_SOURCE_DIR}/src_cpp)
    target_link_libraries(_order PRIVATE ldpc_core)
    set_target_properties(_order PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${LDPC_PYTHON_PKG_DIR})

    # Standalone binary matrix operations use the header-only packed primitives.
    nanobind_add_module(_mod2 NOMINSIZE NOSTRIP NB_SUPPRESS_WARNINGS src_python/ldpc_mod2_bindings.cpp)
    target_include_directories(_mod2 PRIVATE ${PROJECT_SOURCE_DIR}/src_cpp)
    target_link_libraries(_mod2 PRIVATE ldpc_cpu_kernels)
    # The short elimination loops run faster on x86 when each loop fits in one cache line.
    check_cxx_compiler_flag("-falign-loops=64" _ldpc_has_falign_loops)
    if(_ldpc_compiler_targets_x86_64 AND _ldpc_has_falign_loops)
        target_compile_options(_mod2 PRIVATE -falign-loops=64)
    endif()
    set_target_properties(_mod2 PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${LDPC_PYTHON_PKG_DIR})
    nanobind_add_stub(ldpc_mod2_stub
        MODULE _mod2
        OUTPUT ${LDPC_PYTHON_PKG_DIR}/_mod2.pyi
        PYTHON_PATH $<TARGET_FILE_DIR:_mod2>
        DEPENDS _mod2)
    install(FILES ${LDPC_PYTHON_PKG_DIR}/_mod2.pyi DESTINATION ldpc)

    if(MINGW)
        # Python on Windows searches for DLLs in the module's directory rather than on PATH. Link the C++ runtime
        # statically into each module and copy one OpenMP runtime DLL into the package directory.
        if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            message(FATAL_ERROR "On Windows the package builds with Clang and its OpenMP runtime (llvm-mingw), not with "
                                "${CMAKE_CXX_COMPILER_ID}.")
        endif()
        foreach(_ldpc_module IN ITEMS _core _order _mod2)
            target_link_options(${_ldpc_module} PRIVATE -static-libstdc++ -static-libgcc)
        endforeach()
        if(OpenMP_CXX_FOUND AND OpenMP_omp_LIBRARY)
            get_filename_component(_ldpc_openmp_folder "${OpenMP_omp_LIBRARY}" DIRECTORY)
            get_filename_component(_ldpc_openmp_name "${OpenMP_omp_LIBRARY}" NAME_WE)
            set(_ldpc_openmp_dll "${_ldpc_openmp_folder}/../bin/${_ldpc_openmp_name}.dll")
            file(COPY ${_ldpc_openmp_dll} DESTINATION ${LDPC_PYTHON_PKG_DIR})
            install(FILES ${_ldpc_openmp_dll} DESTINATION ldpc)
        endif()
    endif()

    install(TARGETS _core _order _mod2 LIBRARY DESTINATION ldpc)
    install(DIRECTORY ${PROJECT_SOURCE_DIR}/python/ldpc/ DESTINATION ldpc
        FILES_MATCHING PATTERN "*.py" PATTERN "py.typed" PATTERN "_central.pyi")

    nanobind_add_stub(
        ldpc_core_stub
        # Import the freshly built extension as a top-level module from its
        # package directory.  Importing ``ldpc._core`` here can be intercepted
        # by an existing editable-install finder before normal sys.path
        # resolution, which silently generates a stale stub from site-packages.
        # TARGET_FILE_DIR also follows the per-configuration subdirectory used
        # by Visual Studio, Xcode, and Ninja Multi-Config generators.
        MODULE _core
        OUTPUT ${LDPC_PYTHON_PKG_DIR}/_core.pyi
        PYTHON_PATH $<TARGET_FILE_DIR:_core>
        # Concrete C++ decoders are bound with leading underscores because the
        # public Python classes wrap them. INCLUDE_PRIVATE keeps those classes in
        # _core.pyi so `py.typed` exposes type annotations for decode methods
        # instead of only enums and PCM.
        INCLUDE_PRIVATE
        DEPENDS _core
    )
    install(FILES ${LDPC_PYTHON_PKG_DIR}/_core.pyi DESTINATION ldpc)

    # Generate _order.pyi by importing the build tree's _core as a top-level module first (as above) so PCM and enum
    # annotations resolve, then rewriting _core references to ldpc._core.
    add_custom_command(
        OUTPUT ${LDPC_PYTHON_PKG_DIR}/_order.pyi
        COMMAND ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/cmake/side_module_stub.py $<TARGET_FILE_DIR:_order>
                _order ${LDPC_PYTHON_PKG_DIR}/_order.pyi
        DEPENDS _core _order ${PROJECT_SOURCE_DIR}/cmake/side_module_stub.py
        COMMENT "Generating the _order stub"
        VERBATIM)
    add_custom_target(ldpc_order_stub ALL DEPENDS ${LDPC_PYTHON_PKG_DIR}/_order.pyi)
    install(FILES ${LDPC_PYTHON_PKG_DIR}/_order.pyi DESTINATION ldpc)
endif()
