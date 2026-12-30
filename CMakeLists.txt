cmake_minimum_required(VERSION 3.16)
project(instinct LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()
include(CTest)
if(BUILD_TESTING)
  # The readout harness is pure-stdlib and subprocess-only; it must not be
  # gated on the optional benchmark/llama.cpp build.
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME benchmark.harness
             COMMAND Python3::Interpreter
                     "${CMAKE_CURRENT_SOURCE_DIR}/benchmark/harness/test_bench.py")
    add_test(NAME benchmark.kv-cache-readout
             COMMAND Python3::Interpreter
                     "${CMAKE_CURRENT_SOURCE_DIR}/benchmark/harness/test_kv_cache_bench.py")
    add_test(NAME benchmark.cache-retention
             COMMAND Python3::Interpreter
                     "${CMAKE_CURRENT_SOURCE_DIR}/benchmark/harness/test_cache_retention.py")
    add_test(NAME benchmark.approx-reuse
             COMMAND Python3::Interpreter
                     "${CMAKE_CURRENT_SOURCE_DIR}/benchmark/harness/test_approx_reuse.py")
    add_test(NAME benchmark.server-compare
             COMMAND Python3::Interpreter
                     "${CMAKE_CURRENT_SOURCE_DIR}/benchmark/harness/test_server_compare.py")
    add_test(NAME benchmark.server-parity
             COMMAND Python3::Interpreter
                     "${CMAKE_CURRENT_SOURCE_DIR}/benchmark/harness/test_server_parity.py")
    # The end-to-end gate: the real server and CLI over the build under test,
    # short greedy budget, ephemeral port. It self-skips (77) without a model.
    add_test(NAME benchmark.server-parity-e2e
             COMMAND Python3::Interpreter
                     "${CMAKE_CURRENT_SOURCE_DIR}/benchmark/harness/server_parity.py"
                     --engine-build "${CMAKE_BINARY_DIR}"
                     --backend cuda
                     --prompt-tokens 16
                     --max-new-tokens 8)
    set_tests_properties(benchmark.server-parity-e2e PROPERTIES
                         SKIP_RETURN_CODE 77)
    add_test(NAME benchmark.server-matrix
             COMMAND Python3::Interpreter
                     "${CMAKE_CURRENT_SOURCE_DIR}/benchmark/harness/test_server_matrix.py")
    add_test(NAME benchmark.server-matrix-report
             COMMAND Python3::Interpreter
                     "${CMAKE_CURRENT_SOURCE_DIR}/benchmark/harness/test_server_matrix_report.py")
    add_test(NAME rsi.record
             COMMAND Python3::Interpreter
                     "${CMAKE_CURRENT_SOURCE_DIR}/rsi/inference/test_record_run.py")
    add_test(NAME rsi.loop
             COMMAND Python3::Interpreter
                     "${CMAKE_CURRENT_SOURCE_DIR}/rsi/inference/test_loop.py")
  endif()
endif()
add_library(instinct_warnings INTERFACE)
target_compile_options(instinct_warnings INTERFACE -Wall -Wextra)

option(INSTINCT_WITH_BENCHMARK "Build the ggml-backed benchmark reference and tool" OFF)
option(INSTINCT_WITH_BENCHMARK_E2E
       "Also build the llama.cpp logits reference (requires model weights)" OFF)
option(INSTINCT_WITH_CUDA "Build the CUDA kernel backend" OFF)
set(CROQTILE_ROOT "" CACHE PATH "CroqTile checkout (contains runtime/choreo.h)")
set(CUTLASS_ROOT "" CACHE PATH "CUTLASS checkout; empty = CROQTILE_ROOT/extern/cutlass")
option(INSTINCT_HOST_EXTENTS "Use layer-major extents for paged host KV copies" OFF)
option(INSTINCT_LAYER_RELOAD "Overlap paged host KV reload with layer computation" OFF)
option(INSTINCT_PROACTIVE_BACKUP "Back up full paged KV blocks after serial forward" OFF)
option(INSTINCT_KV_RESIDENCY "Manage cached prompt KV with branch residency boundaries" OFF)
option(INSTINCT_RELOAD_TIMING "Record per-layer KV reload completion and copy counts (diagnostic)" OFF)
option(INSTINCT_PAGEABLE_ANCHORS "Use pageable memory for synchronous fixed-state host backups" OFF)
option(INSTINCT_KV_ADMISSION "Queue interleaved requests against the actual paged KV capacity" ${INSTINCT_WITH_CUDA})
option(INSTINCT_KV_TOUCH "Refresh KV residency recency after cached-state clones" OFF)
option(INSTINCT_KV_ADMISSION_SHARED "Credit verified physical sharing for exact cached admission" OFF)
option(INSTINCT_KV_ADMISSION_PREFIX "Credit verified cached prefixes before fresh-token admission" OFF)
if(INSTINCT_KV_ADMISSION_PREFIX AND NOT INSTINCT_KV_ADMISSION_SHARED)
  message(FATAL_ERROR "INSTINCT_KV_ADMISSION_PREFIX requires shared KV admission")
endif()
option(INSTINCT_DEDUP_CANCEL "Poll deadlines and disconnects while waiting for in-flight prefixes" OFF)
option(INSTINCT_TINY_PREFILL_SPLIT "Split deep two-token paged prefill attention" ${INSTINCT_WITH_CUDA})
if(INSTINCT_TINY_PREFILL_SPLIT AND NOT INSTINCT_WITH_CUDA)
  message(FATAL_ERROR "INSTINCT_TINY_PREFILL_SPLIT requires CUDA")
endif()
if(INSTINCT_DEDUP_CANCEL AND (NOT INSTINCT_WITH_CUDA OR NOT INSTINCT_KV_ADMISSION))
  message(FATAL_ERROR "INSTINCT_DEDUP_CANCEL requires CUDA and KV admission")
endif()
option(INSTINCT_DEDUP_ALIGNED "Align foreground paged dedup checkpoints to compatible prefill chunks" OFF)
option(INSTINCT_DEDUP_DEADLINE "Reject aligned dedup sources unlikely to reach a checkpoint before deadline" OFF)
if(INSTINCT_DEDUP_DEADLINE AND NOT INSTINCT_DEDUP_ALIGNED)
  message(FATAL_ERROR "INSTINCT_DEDUP_DEADLINE requires aligned dedup checkpoints")
endif()
if(INSTINCT_DEDUP_ALIGNED AND (NOT INSTINCT_WITH_CUDA OR NOT INSTINCT_DEDUP_CANCEL))
  message(FATAL_ERROR "INSTINCT_DEDUP_ALIGNED requires CUDA and dedup cancellation")
endif()
if(INSTINCT_KV_ADMISSION_SHARED AND (NOT INSTINCT_WITH_CUDA OR NOT INSTINCT_KV_RESIDENCY OR NOT INSTINCT_KV_ADMISSION))
  message(FATAL_ERROR "INSTINCT_KV_ADMISSION_SHARED requires CUDA, KV residency and KV admission")
endif()
if(INSTINCT_KV_TOUCH AND (NOT INSTINCT_WITH_CUDA OR NOT INSTINCT_KV_RESIDENCY))
  message(FATAL_ERROR "INSTINCT_KV_TOUCH requires CUDA and KV residency")
endif()
if(INSTINCT_PAGEABLE_ANCHORS AND NOT INSTINCT_WITH_CUDA)
  message(FATAL_ERROR "INSTINCT_PAGEABLE_ANCHORS requires CUDA")
endif()
if(INSTINCT_RELOAD_TIMING AND (NOT INSTINCT_WITH_CUDA OR NOT INSTINCT_LAYER_RELOAD))
  message(FATAL_ERROR "INSTINCT_RELOAD_TIMING requires CUDA and layer reload")
endif()
if(INSTINCT_KV_RESIDENCY AND (NOT INSTINCT_PROACTIVE_BACKUP OR NOT INSTINCT_LAYER_RELOAD))
  message(FATAL_ERROR "INSTINCT_KV_RESIDENCY requires proactive backup and layer reload")
endif()
if(INSTINCT_PROACTIVE_BACKUP AND NOT INSTINCT_HOST_EXTENTS)
  message(FATAL_ERROR "INSTINCT_PROACTIVE_BACKUP requires INSTINCT_HOST_EXTENTS")
endif()
if(INSTINCT_LAYER_RELOAD AND NOT INSTINCT_HOST_EXTENTS)
  message(FATAL_ERROR "INSTINCT_LAYER_RELOAD requires INSTINCT_HOST_EXTENTS")
endif()
if(INSTINCT_WITH_CUDA)
  if(CMAKE_VERSION VERSION_LESS 3.18)
    message(FATAL_ERROR "INSTINCT_WITH_CUDA requires CMake >= 3.18")
  endif()
  find_package(CUDAToolkit REQUIRED)
  set(CMAKE_CUDA_COMPILER "${CUDAToolkit_NVCC_EXECUTABLE}")
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_ARCHITECTURES "90" CACHE STRING "CUDA architectures to build")
  enable_language(CUDA)
endif()

# One CUTLASS path for detection and use; the derived value stays out of the cache.
if(NOT CUTLASS_ROOT AND CROQTILE_ROOT)
  set(CUTLASS_ROOT "${CROQTILE_ROOT}/extern/cutlass")
endif()

# The faster SM90 arms, and the f16 pool FA3 needs, default to ON when their
# external headers are configured on the first configure of a build directory.
set(fa3_default OFF)
set(croqtile_default OFF)
if(INSTINCT_WITH_CUDA AND CMAKE_CUDA_ARCHITECTURES MATCHES "90"
   AND EXISTS "${CUTLASS_ROOT}/include/cute/tensor.hpp")
  set(fa3_default ON)
  if(EXISTS "${CROQTILE_ROOT}/runtime/choreo.h")
    set(croqtile_default ON)
  endif()
endif()
option(INSTINCT_KV_F16 "Store the paged KV pool in f16 instead of f32" ${fa3_default})
if(INSTINCT_KV_F16)
  # Every translation unit that sees the pool must agree on its element.
  add_compile_definitions(INSTINCT_KV_F16=1)
else()
  set(fa3_default OFF)
endif()
option(INSTINCT_WITH_CROQTILE
       "Build the CroqTile-generated kernel arms (requires CROQTILE_ROOT)" ${croqtile_default})
option(INSTINCT_WITH_FA3
       "Paged attention through the vendored FlashAttention-3 (SM90, f16 pool)" ${fa3_default})
if(INSTINCT_WITH_CROQTILE AND NOT INSTINCT_WITH_CUDA)
  message(FATAL_ERROR "INSTINCT_WITH_CROQTILE requires INSTINCT_WITH_CUDA=ON")
endif()

if(INSTINCT_WITH_BENCHMARK_E2E AND NOT INSTINCT_WITH_BENCHMARK)
  message(FATAL_ERROR "INSTINCT_WITH_BENCHMARK_E2E requires INSTINCT_WITH_BENCHMARK=ON")
endif()

if(INSTINCT_WITH_BENCHMARK)
  add_subdirectory(benchmark)
endif()

add_subdirectory(inference)
