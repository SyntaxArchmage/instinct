# benchmark owns the external reference dependency; no other module sees ggml.
# Only ggml is added: the reference library never uses llama's model code.
if(NOT EXISTS "${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/CMakeLists.txt")
  message(FATAL_ERROR
    "INSTINCT_WITH_BENCHMARK=ON requires third_party/llama.cpp; run benchmark/setup_llama_cpp.sh first")
endif()
set(GGML_CUDA OFF CACHE BOOL "ggml: use CUDA" FORCE)
add_subdirectory("${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml"
                 "${CMAKE_BINARY_DIR}/third_party/llama.cpp/ggml")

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

if(BUILD_TESTING)
  add_executable(test_benchmark_reference tests/test_reference.cpp)
  target_include_directories(test_benchmark_reference PRIVATE tests)
  target_link_libraries(test_benchmark_reference PRIVATE instinct_benchmark instinct_warnings)
  add_test(NAME benchmark.reference COMMAND test_benchmark_reference)
endif()
