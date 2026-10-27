# benchmark owns the external reference dependency; no other module sees ggml.
# The default build adds ggml only; the opt-in E2E build adds llama.cpp for the
# llama-logits reference dump backend.
if(INSTINCT_WITH_BENCHMARK_E2E)
  if(NOT EXISTS "${CMAKE_SOURCE_DIR}/third_party/llama.cpp/CMakeLists.txt")
    message(FATAL_ERROR
      "INSTINCT_WITH_BENCHMARK_E2E=ON requires third_party/llama.cpp; run benchmark/setup_llama_cpp.sh first")
  endif()
  set(GGML_CUDA OFF CACHE BOOL "ggml: use CUDA" FORCE)
  # The reference's own logits shift with the CPU code path chosen at compile
  # time, so pin the build type and native tuning the parity numbers were
  # measured with; llama-logits reports the value it was built with.
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
  set(GGML_NATIVE ON CACHE BOOL "ggml: tune for the build machine" FORCE)
  add_subdirectory("${CMAKE_SOURCE_DIR}/third_party/llama.cpp"
                   "${CMAKE_BINARY_DIR}/third_party/llama.cpp")
else()
  if(NOT EXISTS "${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/CMakeLists.txt")
    message(FATAL_ERROR
      "INSTINCT_WITH_BENCHMARK=ON requires third_party/llama.cpp; run benchmark/setup_llama_cpp.sh first")
  endif()
  set(GGML_CUDA OFF CACHE BOOL "ggml: use CUDA" FORCE)
  add_subdirectory("${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml"
                   "${CMAKE_BINARY_DIR}/third_party/llama.cpp/ggml")
endif()

add_library(instinct_benchmark STATIC src/compare.cpp src/reference_ggml.cpp)
target_include_directories(instinct_benchmark PUBLIC include)
target_link_libraries(instinct_benchmark PRIVATE ggml instinct_warnings)

# The only sanctioned way for tests to reach the reference: it carries the
# include path, the INSTINCT_HAVE_BENCHMARK definition, and test fixtures.
add_library(instinct_benchmark_test INTERFACE)
target_link_libraries(instinct_benchmark_test INTERFACE instinct_benchmark)
target_include_directories(instinct_benchmark_test INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
target_compile_definitions(instinct_benchmark_test INTERFACE INSTINCT_HAVE_BENCHMARK=1)

add_executable(benchmark-tool tool/main.cpp)
target_link_libraries(benchmark-tool PRIVATE instinct_benchmark instinct_warnings)

# End-to-end logits reference: llama.cpp itself, same token IDs as the engine.
if(INSTINCT_WITH_BENCHMARK_E2E)
  add_executable(llama-logits tool/llama_logits.cpp)
  target_link_libraries(llama-logits PRIVATE llama instinct_warnings)
  # The reference's numeric output depends on its compile flags (llama.cpp's
  # -O2 and -O3 CPU builds disagree), so the dump tool reports its build type.
  target_compile_definitions(llama-logits PRIVATE
    INSTINCT_REF_BUILD_TYPE="${CMAKE_BUILD_TYPE}")
endif()

if(BUILD_TESTING)
  add_executable(test_benchmark_reference tests/test_reference.cpp)
  target_include_directories(test_benchmark_reference PRIVATE tests)
  target_link_libraries(test_benchmark_reference PRIVATE instinct_benchmark instinct_warnings)
  add_test(NAME benchmark.reference COMMAND test_benchmark_reference)
endif()
