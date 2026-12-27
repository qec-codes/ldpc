cmake_minimum_required(VERSION 3.18...3.30)

project(ldpc_source_consumer LANGUAGES CXX)

if(NOT LDPC_SOURCE_DIR)
    message(FATAL_ERROR "LDPC_SOURCE_DIR must name the ldpc source tree")
endif()

add_subdirectory("${LDPC_SOURCE_DIR}" ldpc EXCLUDE_FROM_ALL)

add_executable(ldpc_source_consumer
    ../serial_ensemble_source_consumer.cpp)
target_link_libraries(ldpc_source_consumer PRIVATE ldpc::core)
