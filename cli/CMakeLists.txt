# The program ldpc-decode, built with -DLDPC_BUILD_CLI=ON. It uses the same library and compiler flags as the Python package
# and needs no Python.
find_package(OpenMP REQUIRED COMPONENTS CXX)
add_executable(ldpc-decode ldpc_decode.cpp)
target_link_libraries(ldpc-decode PRIVATE ldpc::core)
if(MINGW)
    enable_language(RC)
    target_sources(ldpc-decode PRIVATE ldpc_decode.rc)
endif()
if(LDPC_ENABLE_CUDA)
    target_link_libraries(ldpc-decode PRIVATE ldpc::cuda)
endif()
set_target_properties(ldpc-decode PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
