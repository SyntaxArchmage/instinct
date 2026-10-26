cmake_minimum_required(VERSION 3.16)
project(instinct LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()
include(CTest)
add_library(instinct_warnings INTERFACE)
target_compile_options(instinct_warnings INTERFACE -Wall -Wextra)

option(INSTINCT_WITH_BENCHMARK "Build the ggml-backed benchmark reference and tool" OFF)
option(INSTINCT_WITH_BENCHMARK_E2E
       "Also build the llama.cpp logits reference (requires model weights)" OFF)

if(INSTINCT_WITH_BENCHMARK_E2E AND NOT INSTINCT_WITH_BENCHMARK)
  message(FATAL_ERROR "INSTINCT_WITH_BENCHMARK_E2E requires INSTINCT_WITH_BENCHMARK=ON")
endif()

if(INSTINCT_WITH_BENCHMARK)
  add_subdirectory(benchmark)
endif()

add_subdirectory(inference)
