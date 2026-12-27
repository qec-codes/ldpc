# Build the optional CUDA library separately so CUDA sources never enter the CPU
# kernel target. Compute capability 8.0 (sm_80) and CUDA 13.0 are the minimum
# versions. CMake rejects older toolkits and targets below 8.0, and
# require_supported_device (core/gpu/runtime.hpp) rejects older GPUs during
# preparation. 8.x builds run without thread-block clusters (core/gpu/cluster.cuh).
if(CMAKE_VERSION VERSION_LESS 3.24)
    message(FATAL_ERROR "LDPC_ENABLE_CUDA requires CMake 3.24 or newer, which lists the visible GPUs "
                        "(found ${CMAKE_VERSION})")
endif()
include(CheckLanguage)
check_language(CUDA)
if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR "LDPC_ENABLE_CUDA requires a CUDA toolkit; set CMAKE_CUDA_COMPILER to its bin/nvcc")
endif()
# If CMAKE_CUDA_ARCHITECTURES is unset, compile machine code (NNN-real) without
# PTX for each visible 8.0+ GPU, avoiding compilation on first load. When no
# 8.0+ GPU is visible, compile for CUDA 13's major architectures 9.0, 10.0, 11.0
# and 12.0 (8.x targets must be set explicitly). Each major image runs on later
# minor revisions of that major version, though compiling four images takes
# longer and enlarges the library (docs/gpu.md). A GPU whose architecture was
# not compiled into the build fails with "no kernel image is available for
# execution on the device". Set CMAKE_CUDA_ARCHITECTURES for that GPU, or pass
# plain NNN to embed PTX too. CMake detects GPUs inside enable_language(CUDA),
# so default selection follows it and caches the explicit list instead of
# "native", which would make nvcc require a visible GPU on every compile.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(ldpc_cuda_default_architectures ON)
endif()
enable_language(CUDA)
if(ldpc_cuda_default_architectures)
    # CMake formats detected GPUs as NNN-real entries. Ignore an empty value or
    # diagnostic text recorded when no GPU responds.
    set(ldpc_cuda_detected "")
    if(CMAKE_CUDA_ARCHITECTURES_NATIVE MATCHES "^[0-9]+[a-z]?-real(;[0-9]+[a-z]?-real)*$")
        string(REPLACE "-real" "" ldpc_cuda_detected "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
        list(FILTER ldpc_cuda_detected INCLUDE REGEX "^([89][0-9]|[1-9][0-9][0-9])")
    endif()
    if(ldpc_cuda_detected)
        list(REMOVE_DUPLICATES ldpc_cuda_detected)
        list(SORT ldpc_cuda_detected COMPARE NATURAL)
        list(TRANSFORM ldpc_cuda_detected APPEND "-real")
        set(CMAKE_CUDA_ARCHITECTURES "${ldpc_cuda_detected}" CACHE STRING "CUDA architectures" FORCE)
        message(STATUS "CUDA architectures (default, the visible GPUs): "
                       "${CMAKE_CUDA_ARCHITECTURES}")
    else()
        set(CMAKE_CUDA_ARCHITECTURES "90-real;100-real;110-real;120-real" CACHE STRING "CUDA architectures" FORCE)
        message(STATUS "CUDA architectures (default, no visible 8.0+ GPU: CUDA 13's major set from 9.0): "
                       "${CMAKE_CUDA_ARCHITECTURES}")
    endif()
endif()
find_package(CUDAToolkit REQUIRED)
if(CUDAToolkit_VERSION VERSION_LESS 13.0)
    message(FATAL_ERROR "LDPC_ENABLE_CUDA requires CUDA 13.0 or newer; ${CMAKE_CUDA_COMPILER} is CUDA "
                        "${CUDAToolkit_VERSION}")
endif()
# "native" selects the visible GPUs. In CUDA 13, all, all-major and OFF include
# targets below 8.0 and are rejected below.
set(ldpc_cuda_targets "${CMAKE_CUDA_ARCHITECTURES}")
if(ldpc_cuda_targets STREQUAL "native")
    string(REPLACE "-real" "" ldpc_cuda_targets "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
endif()
foreach(ldpc_cuda_target IN LISTS ldpc_cuda_targets)
    if(NOT ldpc_cuda_target MATCHES "^([0-9]+)" OR CMAKE_MATCH_1 LESS 80)
        message(FATAL_ERROR "CUDA architecture ${ldpc_cuda_target} (CMAKE_CUDA_ARCHITECTURES="
                            "${CMAKE_CUDA_ARCHITECTURES}) targets compute capability below 8.0, the "
                            "oldest this library builds for; name architectures 80 and newer")
    endif()
endforeach()
set(ldpc_cuda_sector_trajectory_sources
    ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders/sector/gpu/sector_trajectories_w1.cu
    ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders/sector/gpu/sector_trajectories_t64.cu
    ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders/sector/gpu/sector_trajectories_t128.cu
    ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders/sector/gpu/sector_trajectories_t512.cu
    ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders/sector/gpu/sector_trajectories_c4.cu
    ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders/sector/gpu/sector_history_w1.cu
    ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders/sector/gpu/sector_history_t64.cu
    ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders/sector/gpu/sector_history_t128.cu
    ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders/sector/gpu/sector_history_t512.cu
    ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders/sector/gpu/sector_mixed_history_w1.cu
    ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders/sector/gpu/sector_mixed_history_t64.cu
    ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders/sector/gpu/sector_mixed_history_t128.cu)
set(ldpc_cuda_sector_sources
    ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders/sector/gpu/sector_decoder.cu
    ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders/sector/gpu/sector_history_repair.cu
    ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders/sector/gpu/sector_joint.cu
    ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders/sector/gpu/sector_mixed_history_repair.cu
    ${ldpc_cuda_sector_trajectory_sources})
if(LDPC_BUILD_CPP_TESTS)
    list(APPEND ldpc_cuda_sector_sources ${PROJECT_SOURCE_DIR}/tests/cpp/gpu/sector_history_probe.cu)
endif()
add_library(ldpc_cuda STATIC
    ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders/bp/gpu/bp_decoder.cu
    ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders/osd/gpu/osd_decoder.cu
    ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders/lsd/gpu/lsd_decoder.cu
    ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders/ensemble/gpu/ensemble_decoder.cu
    ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders/pipelines/gpu/pipeline_decoder.cu
    ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders/window/gpu/window_decoder.cu
    ${ldpc_cuda_sector_sources})
add_library(ldpc::cuda ALIAS ldpc_cuda)
target_include_directories(ldpc_cuda PUBLIC ${PROJECT_SOURCE_DIR}/src_cpp)
target_link_libraries(ldpc_cuda PUBLIC CUDA::cudart)
target_compile_features(ldpc_cuda PUBLIC cxx_std_20)
set_target_properties(ldpc_cuda PROPERTIES
    CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
target_compile_options(ldpc_cuda PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--fmad=false;--ftz=false;--prec-div=true;--prec-sqrt=true;--Werror=cross-execution-space-call;-Xcompiler=-fno-fast-math;-Xcompiler=-ffp-contract=off>")
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 12)
    target_compile_options(ldpc_cuda PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-ipa-modref>")
endif()
target_compile_definitions(ldpc_cuda PUBLIC LDPC_HAS_CUDA=1)
target_link_libraries(ldpc_cuda INTERFACE $<LINK_ONLY:ldpc::core>)
# Sector task shapes compile in separate units while extern templates keep
# launch selection in the owner. Each specialisation has exactly one host stub,
# so weak stub linkage is intentional (no relocatable device code or device LTO).
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    set_property(SOURCE ${ldpc_cuda_sector_sources} APPEND PROPERTY COMPILE_OPTIONS
        "--static-global-template-stub=false")
endif()
# The build tool already parallelises the device optimisers. Cap ptxas threads
# per unit so a second thread pool does not multiply the -j memory usage.
set(LDPC_CUDA_SECTOR_ASSEMBLY_THREADS "1" CACHE STRING
    "Maximum ptxas split-compilation threads per sector translation unit")
if(NOT LDPC_CUDA_SECTOR_ASSEMBLY_THREADS MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "LDPC_CUDA_SECTOR_ASSEMBLY_THREADS must be a positive integer")
endif()
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA"
   AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "13.4")
    # Compress the large shape payloads for size. Leave the owner's first-decode
    # kernels at the default compression mode so lazy module loading stays fast.
    set_property(SOURCE ${ldpc_cuda_sector_trajectory_sources}
        APPEND PROPERTY COMPILE_OPTIONS "--compress-mode=size")
    set_property(SOURCE ${ldpc_cuda_sector_sources}
        APPEND PROPERTY COMPILE_OPTIONS
        "-Xptxas=--split-compile=${LDPC_CUDA_SECTOR_ASSEMBLY_THREADS}")
endif()
# Build tests/cpp/gpu program ldpc_cuda_<name> and register ctest cuda_<name>_<run> for each entry in its runs table
# (runs.hpp), or cuda_<name> when there is no table. Runs exit with 77 and are skipped when no GPU is present. WRAPS
# lists CUDA runtime functions wrapped at link time.
function(ldpc_cuda_program name)
    cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "SOURCES;DEFINES;WRAPS")
    set(program ldpc_cuda_${name})
    add_executable(${program})
    foreach(source IN LISTS arg_SOURCES)
        cmake_path(ABSOLUTE_PATH source BASE_DIRECTORY ${PROJECT_SOURCE_DIR}/tests/cpp/gpu NORMALIZE)
        target_sources(${program} PRIVATE ${source})
        file(READ ${source} text)
        string(REGEX MATCH "constexpr Run runs.*" table "${text}")
        string(REGEX MATCHALL "{\"[a-z0-9-]+\"," rows "${table}")
        list(APPEND runs ${rows})
        set_property(DIRECTORY ${PROJECT_SOURCE_DIR} APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${source})
    endforeach()
    set_target_properties(${program} PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    target_include_directories(${program} PRIVATE ${PROJECT_SOURCE_DIR}/tests/cpp/gpu)
    target_compile_options(${program} PRIVATE ${_ldpc_cuda_test_options})
    target_compile_definitions(${program} PRIVATE ${arg_DEFINES})
    target_link_libraries(${program} PRIVATE ldpc::core ldpc::cuda)
    list(TRANSFORM arg_WRAPS PREPEND "LINKER:--wrap=")
    target_link_options(${program} PRIVATE ${arg_WRAPS})
    if(NOT runs)
        add_test(NAME cuda_${name} COMMAND ${program})
        set_tests_properties(cuda_${name} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    endif()
    foreach(row IN LISTS runs)
        string(REGEX REPLACE "[{\",]" "" run "${row}")
        string(REPLACE "-" "_" test "cuda_${name}_${run}")
        add_test(NAME ${test} COMMAND ${program} ${run})
        set_tests_properties(${test} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    endforeach()
endfunction()

# Link-time --wrap replacement of CUDA runtime functions requires GNU ld or lld on Linux.
if(LDPC_BUILD_CPP_TESTS AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # Include the probe kernels from tests/cpp/gpu in these two units in test builds only.
    set(_ldpc_cuda_owners ${PROJECT_SOURCE_DIR}/src_cpp/ldpc/decoders)
    set_property(SOURCE ${_ldpc_cuda_owners}/sector/gpu/sector_decoder.cu
        ${_ldpc_cuda_owners}/ensemble/gpu/ensemble_decoder.cu
        APPEND PROPERTY COMPILE_DEFINITIONS LDPC_SECTOR_TEST_PROBES=1)
    set_property(SOURCE ${_ldpc_cuda_owners}/sector/gpu/sector_decoder.cu
        APPEND PROPERTY INCLUDE_DIRECTORIES ${PROJECT_SOURCE_DIR}/tests/cpp/gpu)
    # Linking ldpc::cuda defines LDPC_HAS_CUDA and enables the CUDA section of this CPU test.
    target_link_libraries(ldpc_ensemble_refusals PRIVATE ldpc::cuda)
    get_target_property(_ldpc_cuda_test_options ldpc_cuda COMPILE_OPTIONS)

    # Compile a minimal launch and inspect it with nm to find which runtime launch symbol nvcc emits. The CUDA version
    # is not enough because CUDA 13.0 stubs already call __cudaLaunchKernel. LDPC_CUDA_LAUNCH_WRAP_INTERNAL selects
    # which symbol the test wraps.
    set(_ldpc_launch_probe ${CMAKE_CURRENT_BINARY_DIR}/ldpc_launch_symbol_probe)
    file(WRITE ${_ldpc_launch_probe}/probe.cu
      "__global__ void ldpc_probe(int* p) { *p = 1; }\nvoid ldpc_probe_launch(int* p) { ldpc_probe<<<1, 1>>>(p); }\n")
    separate_arguments(_ldpc_launch_flags NATIVE_COMMAND "${CMAKE_CUDA_FLAGS}")
    if(CMAKE_CUDA_HOST_COMPILER)
      list(APPEND _ldpc_launch_flags -ccbin ${CMAKE_CUDA_HOST_COMPILER})
    endif()
    execute_process(COMMAND ${CMAKE_CUDA_COMPILER} ${_ldpc_launch_flags} -c probe.cu -o probe.o
      WORKING_DIRECTORY ${_ldpc_launch_probe} RESULT_VARIABLE _ldpc_launch_rc ERROR_VARIABLE _ldpc_launch_err
      OUTPUT_QUIET)
    if(_ldpc_launch_rc EQUAL 0)
      execute_process(COMMAND ${CMAKE_NM} -u probe.o WORKING_DIRECTORY ${_ldpc_launch_probe}
        RESULT_VARIABLE _ldpc_launch_rc OUTPUT_VARIABLE _ldpc_launch_undefined ERROR_VARIABLE _ldpc_launch_err)
    endif()
    if(NOT _ldpc_launch_rc EQUAL 0)
      message(FATAL_ERROR "The kernel-launch symbol probe failed: ${_ldpc_launch_err}")
    elseif(_ldpc_launch_undefined MATCHES "U __cudaLaunchKernel\n")
      set(_ldpc_launch_symbol __cudaLaunchKernel)
      set(_ldpc_launch_internal 1)
    elseif(_ldpc_launch_undefined MATCHES "U cudaLaunchKernel\n")
      set(_ldpc_launch_symbol cudaLaunchKernel)
      set(_ldpc_launch_internal 0)
    else()
      message(FATAL_ERROR "The kernel-launch probe calls neither __cudaLaunchKernel nor cudaLaunchKernel:\n"
        "${_ldpc_launch_undefined}")
    endif()
    message(STATUS "CUDA kernel-launch stubs call ${_ldpc_launch_symbol}; the test launch wraps follow it")

    foreach(name IN ITEMS bp_storage chunk_stream host_preflight parity repair_parity mapped_result_boundary
            configuration_records long_budget_members device_input runtime_version_messages)
        ldpc_cuda_program(${name} SOURCES ${name}.cpp)
    endforeach()
    foreach(name IN ITEMS integer_warp_reduce floating_warp_reduce vertical_summary ensemble_cutoff logical_projection
            lsd_key_order handoff_sanitize launch_error_recovery)
        ldpc_cuda_program(${name} SOURCES ${name}.cu)
    endforeach()
    ldpc_cuda_program(round_minimum_history SOURCES round_minimum_history.cpp cluster_build.cu)
    ldpc_cuda_program(sector_proof_scope SOURCES ../sector_proof_scope.cpp DEFINES LDPC_TEST_SECTOR_CUDA=1)
    ldpc_cuda_program(bp_staging SOURCES bp_staging.cpp cluster_build.cu)
    ldpc_cuda_program(capabilities SOURCES capabilities.cpp WRAPS cudaDeviceGetAttribute)
    ldpc_cuda_program(repair_batch SOURCES repair_batch.cpp WRAPS cudaMemGetInfo)
    ldpc_cuda_program(allocation_audit SOURCES allocation_audit.cpp WRAPS cudaMalloc cudaFree cudaMemGetInfo)
    ldpc_cuda_program(member_refill SOURCES member_refill.cpp cluster_build.cu
        WRAPS cudaGetDevice cudaSetDevice cudaStreamCreateWithFlags cudaFuncGetAttributes cudaFuncSetAttribute)
    ldpc_cuda_program(sector_parity SOURCES sector_parity.cpp cluster_build.cu
        WRAPS cudaMalloc cudaMallocHost cudaHostAlloc cudaFree cudaMemGetInfo)
    ldpc_cuda_program(sector_failure_recovery SOURCES sector_failure_recovery.cpp
        DEFINES LDPC_CUDA_LAUNCH_WRAP_INTERNAL=${_ldpc_launch_internal}
        WRAPS cudaMalloc cudaEventRecord cudaStreamWaitEvent ${_ldpc_launch_symbol})
    ldpc_cuda_program(window_workspace SOURCES window_workspace.cu WRAPS cudaMemGetInfo)
    ldpc_cuda_program(window_parity SOURCES window_parity.cpp WRAPS cudaMallocHost)
    ldpc_cuda_program(window_stream_recovery SOURCES window_stream_recovery.cpp
        WRAPS cudaMallocHost cudaFreeHost cudaMemcpyAsync)
    # Recompile each unit with a test macro to include tests for its internal functions and counters. ldpc_cuda
    # excludes these definitions.
    ldpc_cuda_program(window_stream_lookup SOURCES ${_ldpc_cuda_owners}/window/gpu/window_decoder.cu
        DEFINES LDPC_CUDA_WINDOW_LOOKUP_TEST=1)
    ldpc_cuda_program(window_finite_logical SOURCES ${_ldpc_cuda_owners}/window/gpu/window_decoder.cu
        DEFINES LDPC_CUDA_WINDOW_FINITE_TEST=1)
    ldpc_cuda_program(ensemble_finalizer SOURCES ${_ldpc_cuda_owners}/ensemble/gpu/ensemble_decoder.cu
        DEFINES LDPC_CUDA_ENSEMBLE_TEST=1)
endif()
