cmake_minimum_required(VERSION 3.24)
project(GCORE
    VERSION 0.3.0
    DESCRIPTION "General Computational Resource Engine"
    LANGUAGES CXX
)
option(GCORE_ENABLE_CUDA "Detect an available CUDA compiler for future CUDA targets" ON)
option(GCORE_BUILD_TESTS "Build GCORE unit tests" ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_library(gcore_core
    src/runtime/runtime.cpp
    src/ir/graph.cpp
    src/linear/tensor.cpp
    src/linear/ops.cpp
    src/execution/cpu_executor.cpp
    src/memory/host_memory_resource.cpp
)
add_library(GCORE::core ALIAS gcore_core)
target_include_directories(gcore_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(gcore_core PUBLIC cxx_std_17)
if(MSVC)
    target_compile_options(gcore_core PRIVATE /W4 /permissive-)
else()
    target_compile_options(gcore_core PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(GCORE_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        message(STATUS "CUDA compiler detected: ${CMAKE_CUDA_COMPILER}")
        message(STATUS "CUDA execution targets are not enabled in this increment.")
    else()
        message(STATUS "CUDA compiler not found; continuing with the host-only runtime.")
    endif()
endif()
if(GCORE_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
