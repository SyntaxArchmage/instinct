# Target names: libraries/tests snake_case, executables kebab-case.
add_library(instinct_loader STATIC src/loader/gguf.cpp)
target_include_directories(instinct_loader PUBLIC include)
target_link_libraries(instinct_loader PRIVATE instinct_warnings)

add_executable(instinct-gguf-inspect apps/instinct-gguf-inspect/main.cpp)
target_link_libraries(instinct-gguf-inspect PRIVATE instinct_loader instinct_warnings)

if(BUILD_TESTING)
  add_executable(test_gguf tests/unit/test_gguf.cpp)
  target_link_libraries(test_gguf PRIVATE instinct_loader instinct_warnings)
  add_test(NAME loader.gguf COMMAND test_gguf)
endif()
