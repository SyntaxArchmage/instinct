find_package(Threads REQUIRED)

# Target names: libraries/tests snake_case, executables kebab-case.
add_library(instinct_loader STATIC src/loader/gguf.cpp src/loader/file.cpp)
target_include_directories(instinct_loader PUBLIC include)
target_link_libraries(instinct_loader PRIVATE instinct_warnings)

# Vendored cJSON (MIT, third_party/cjson/PROVENANCE.md). Plain C source.
add_library(instinct_cjson STATIC ${CMAKE_SOURCE_DIR}/third_party/cjson/cJSON.c)
target_include_directories(instinct_cjson PUBLIC ${CMAKE_SOURCE_DIR}/third_party/cjson)
target_compile_options(instinct_cjson PRIVATE -w)

if(INSTINCT_WITH_CUDA)
  add_library(instinct_kernel_cuda STATIC src/kernel/cuda/rms_norm.cu
                                        src/kernel/cuda/linear.cu
                                        src/kernel/cuda/rope.cu
                                        src/kernel/cuda/attention.cu
                                        src/kernel/cuda/paged_attention.cu
                                        src/kernel/cuda/gdn_step.cu
                                        src/kernel/cuda/elementwise.cu
                                        src/kernel/cuda/conv1d.cu
                                        src/kernel/cuda/l2_normalize.cu
                                        src/kernel/cuda/embedding.cu
                                        src/kernel/cuda/argmax.cu
                                        src/kernel/plan/plan.cpp)
  target_include_directories(instinct_kernel_cuda PRIVATE src include)
  target_link_libraries(instinct_kernel_cuda PUBLIC CUDA::cudart PRIVATE instinct_warnings)

  if(INSTINCT_WITH_CROQTILE)
    set(CROQTILE_ROOT "" CACHE PATH "CroqTile checkout (contains runtime/choreo.h)")
    if(NOT EXISTS "${CROQTILE_ROOT}/runtime/choreo.h")
      message(FATAL_ERROR
              "INSTINCT_WITH_CROQTILE requires CROQTILE_ROOT to a CroqTile checkout "
              "(got '${CROQTILE_ROOT}')")
    endif()
    set(CUTLASS_ROOT "${CROQTILE_ROOT}/extern/cutlass" CACHE PATH "CUTLASS checkout")
    if(NOT EXISTS "${CUTLASS_ROOT}/include/cute/tensor.hpp")
      message(FATAL_ERROR
              "INSTINCT_WITH_CROQTILE requires CUTLASS_ROOT with cute headers "
              "(got '${CUTLASS_ROOT}')")
    endif()
    # The generated kernel is SM90a-only. Build the arm as its own object
    # library so the rest of the CUDA backend keeps the configured
    # CUDA_ARCHITECTURES, then link the objects into the backend.
    add_library(instinct_kernel_croqtile OBJECT src/kernel/croqtile/linear_arm.cu)
    target_include_directories(instinct_kernel_croqtile PRIVATE
                               src include "${CROQTILE_ROOT}/runtime"
                               "${CUTLASS_ROOT}/include")
    target_compile_definitions(instinct_kernel_croqtile PRIVATE
                               CUTLASS_ENABLE_TENSOR_CORE_MMA=1
                               __CHOREO_TARGET_CUTE__ __USE_CUDA_TYPE__)
    target_compile_options(instinct_kernel_croqtile PRIVATE
                           $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    set_target_properties(instinct_kernel_croqtile PROPERTIES
                          CUDA_ARCHITECTURES 90a)
    target_sources(instinct_kernel_cuda PRIVATE
                   $<TARGET_OBJECTS:instinct_kernel_croqtile>)
    target_compile_definitions(instinct_kernel_cuda PUBLIC INSTINCT_WITH_CROQTILE=1)
  endif()

  # FlashAttention-3 forward kernels (third_party/flash-attention), with the
  # flags SGLang builds them with. SM90a only, so its own object library.
  if(INSTINCT_WITH_FA3)
    set(CUTLASS_ROOT "" CACHE PATH "CUTLASS checkout")
    if(NOT INSTINCT_KV_F16 OR NOT EXISTS "${CUTLASS_ROOT}/include/cute/tensor.hpp")
      message(FATAL_ERROR "INSTINCT_WITH_FA3 requires INSTINCT_KV_F16 and CUTLASS_ROOT")
    endif()
    set(FA3_DIR ${CMAKE_SOURCE_DIR}/third_party/flash-attention/hopper)
    file(GLOB FA3_INSTANTIATIONS ${FA3_DIR}/instantiations/*.cu)
    add_library(instinct_kernel_fa3 OBJECT src/kernel/cuda/fa3_attention.cu
                                           ${FA3_DIR}/flash_fwd_combine.cu
                                           ${FA3_DIR}/flash_prepare_scheduler.cu
                                           ${FA3_INSTANTIATIONS})
    target_include_directories(instinct_kernel_fa3 PRIVATE src include ${FA3_DIR}
                               "${CUTLASS_ROOT}/include"
                               "${CUTLASS_ROOT}/tools/util/include")
    target_compile_definitions(instinct_kernel_fa3 PRIVATE INSTINCT_WITH_FA3=1
                               CUTE_USE_PACKED_TUPLE=1 CUTLASS_ENABLE_TENSOR_CORE_MMA=1
                               CUTLASS_DEBUG_TRACE_LEVEL=0 CUTLASS_ENABLE_GDC_FOR_SM90
                               CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
                               FLASHATTENTION_DISABLE_BACKWARD FLASHATTENTION_DISABLE_DROPOUT
                               FLASHATTENTION_DISABLE_UNEVEN_K FLASHATTENTION_DISABLE_APPENDKV
                               FLASHATTENTION_DISABLE_SPARSE_MASK FLASHATTENTION_DISABLE_SOFTCAP
                               FLASHATTENTION_DISABLE_LOCAL FLASHATTENTION_DISABLE_HDIMDIFF64_256
                               FLASHATTENTION_VARLEN_ONLY_SPLIT_PAGED_SOFTCAP)
    target_compile_options(instinct_kernel_fa3 PRIVATE
                           $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr
                           --expt-extended-lambda --use_fast_math>)
    set_target_properties(instinct_kernel_fa3 PROPERTIES CUDA_ARCHITECTURES 90a)
    target_sources(instinct_kernel_cuda PRIVATE $<TARGET_OBJECTS:instinct_kernel_fa3>)
    target_compile_definitions(instinct_kernel_cuda PUBLIC INSTINCT_WITH_FA3=1)
  endif()

  add_library(instinct_runtime_cuda STATIC src/runtime/cuda/device_buffer.cpp
                                          src/runtime/cuda/pinned_buffer.cpp
                                          src/runtime/cuda/device_matrix.cpp
                                          src/runtime/cuda/module_loading.cpp)
  target_include_directories(instinct_runtime_cuda PRIVATE src include)
  target_link_libraries(instinct_runtime_cuda PRIVATE CUDA::cudart instinct_warnings)
endif()

add_library(instinct_kernel STATIC src/kernel/cpu/dequant.cpp src/kernel/cpu/ops.cpp
                                   src/kernel/cpu/thread_pool.cpp)
target_include_directories(instinct_kernel PUBLIC include)
target_link_libraries(instinct_kernel PRIVATE Threads::Threads instinct_warnings)

add_library(instinct_runtime STATIC src/runtime/sampler.cpp src/runtime/kv_cache_config.cpp)
target_include_directories(instinct_runtime PUBLIC include)
target_link_libraries(instinct_runtime PRIVATE instinct_warnings instinct_cjson)

# Scheduler bookkeeping (paged KV blocks). Pure CPU and model-agnostic: it
# owns no KV memory, and a grep test (tests/unit/test_scheduler_boundary.py)
# keeps it from including kernel/, models/ or frontend/.
add_library(instinct_scheduler STATIC src/scheduler/kv_blocks.cpp
                                      src/scheduler/sequence.cpp
                                      src/scheduler/scheduler.cpp
                                      src/scheduler/prefix_cache.cpp
                                      src/scheduler/radix_block_cache.cpp
                                      src/scheduler/prompt_trie.cpp)
target_include_directories(instinct_scheduler PUBLIC include)
target_link_libraries(instinct_scheduler PRIVATE instinct_warnings)

add_library(instinct_models STATIC
  models/qwen3.8-27b/config.cpp
  models/qwen3.8-27b/kv_geometry.cpp
  models/qwen3.8-27b/chat_template.cpp
  models/qwen3.8-27b/full_attention.cpp
  models/qwen3.8-27b/swiglu_mlp.cpp
  models/qwen3.8-27b/gdn.cpp
  models/qwen3.8-27b/weights.cpp
  models/qwen3.8-27b/model.cpp)
target_include_directories(instinct_models PUBLIC models)
target_link_libraries(instinct_models PUBLIC instinct_loader instinct_kernel PRIVATE instinct_warnings)

if(INSTINCT_WITH_CUDA)
  add_library(instinct_models_cuda STATIC models/qwen3.8-27b/cuda/swiglu_mlp.cu
                                          models/qwen3.8-27b/cuda/attention.cu
                                          models/qwen3.8-27b/cuda/gdn.cu
                                          models/qwen3.8-27b/cuda/batch/batch.cu
                                          models/qwen3.8-27b/cuda/model.cu)
  target_include_directories(instinct_models_cuda PUBLIC src PRIVATE models include)
  target_link_libraries(instinct_models_cuda PUBLIC instinct_models instinct_kernel_cuda
                        instinct_runtime_cuda PRIVATE CUDA::cudart instinct_warnings)
  if(INSTINCT_HOST_EXTENTS)
    target_compile_definitions(instinct_models_cuda PUBLIC INSTINCT_HOST_EXTENTS=1)
  endif()
  if(INSTINCT_LAYER_RELOAD)
    target_compile_definitions(instinct_models_cuda PUBLIC INSTINCT_LAYER_RELOAD=1)
  endif()
  if(INSTINCT_PROACTIVE_BACKUP)
    target_compile_definitions(instinct_models_cuda PUBLIC INSTINCT_PROACTIVE_BACKUP=1)
  endif()
  if(INSTINCT_KV_RESIDENCY)
    target_compile_definitions(instinct_models_cuda PUBLIC INSTINCT_KV_RESIDENCY=1)
  endif()
  if(INSTINCT_RELOAD_TIMING)
    target_compile_definitions(instinct_models_cuda PUBLIC INSTINCT_RELOAD_TIMING=1)
  endif()
  if(INSTINCT_PAGEABLE_ANCHORS)
    target_compile_definitions(instinct_models_cuda PUBLIC INSTINCT_PAGEABLE_ANCHORS=1)
  endif()
  if(INSTINCT_KV_TOUCH)
    target_compile_definitions(instinct_models_cuda PUBLIC INSTINCT_KV_TOUCH=1)
  endif()
  if(INSTINCT_KV_ADMISSION_SHARED)
    target_compile_definitions(instinct_models_cuda PUBLIC INSTINCT_KV_ADMISSION_SHARED=1)
  endif()
  if(INSTINCT_KV_ADMISSION_PREFIX)
    target_compile_definitions(instinct_models_cuda PUBLIC INSTINCT_KV_ADMISSION_PREFIX=1)
  endif()
  if(INSTINCT_DEDUP_CANCEL)
    target_compile_definitions(instinct_models_cuda PUBLIC INSTINCT_DEDUP_CANCEL=1)
  endif()
  if(INSTINCT_TINY_PREFILL_SPLIT)
    target_compile_definitions(instinct_models_cuda PUBLIC INSTINCT_TINY_PREFILL_SPLIT=1)
  endif()
endif()

add_library(instinct_frontend INTERFACE)
target_include_directories(instinct_frontend INTERFACE include)
target_link_libraries(instinct_frontend INTERFACE instinct_runtime)

# The interleaving executor is frontend code that drives the scheduler
# (include/frontend/interleave.h). A separate target so the plain frontend
# library does not drag the scheduler into every consumer: whoever includes the
# header links this instead.
add_library(instinct_interleave INTERFACE)
target_include_directories(instinct_interleave INTERFACE include)
target_link_libraries(instinct_interleave INTERFACE instinct_frontend instinct_scheduler)

# Engine binaries embed the commit they were built from (and whether that tree
# was clean) so the readout gate can refuse a stale binary instead of
# attributing its numbers to HEAD. The stamp target runs on every build but
# only rewrites the header when its content changes, so an unchanged commit
# does not trigger a recompile.
set(INSTINCT_BUILD_STAMP_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(INSTINCT_BUILD_STAMP "${INSTINCT_BUILD_STAMP_DIR}/instinct-build-stamp.h")
add_custom_target(instinct_build_stamp ALL
  COMMAND "${CMAKE_COMMAND}"
          "-DREPO_ROOT=${PROJECT_SOURCE_DIR}"
          "-DOUTPUT=${INSTINCT_BUILD_STAMP}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/build-stamp.cmake"
  BYPRODUCTS "${INSTINCT_BUILD_STAMP}"
  COMMENT "Stamping engine build commit"
  VERBATIM)

add_executable(gguf-inspect apps/gguf-inspect/main.cpp)
target_link_libraries(gguf-inspect PRIVATE instinct_loader instinct_warnings)

add_executable(instinct-cli apps/cli/main.cpp)
target_link_libraries(instinct-cli PRIVATE instinct_frontend instinct_models instinct_loader
                      instinct_warnings)

add_executable(instinct-server apps/server/main.cpp)
if(INSTINCT_DEDUP_DEADLINE)
  target_compile_definitions(instinct-server PRIVATE INSTINCT_DEDUP_DEADLINE=1)
endif()
if(INSTINCT_DEDUP_ALIGNED)
  target_compile_definitions(instinct-server PRIVATE INSTINCT_DEDUP_ALIGNED=1)
endif()
if(INSTINCT_KV_ADMISSION)
  target_compile_definitions(instinct-server PRIVATE INSTINCT_KV_ADMISSION=1)
endif()
# The executor drives InterleavedSessions over a Scheduler, so the server needs
# both headers and the scheduler's bookkeeping objects linked in.
target_link_libraries(instinct-server PRIVATE instinct_interleave instinct_models
                      instinct_loader instinct_warnings)

foreach(target instinct-cli instinct-server)
  add_dependencies(${target} instinct_build_stamp)
  target_include_directories(${target} PRIVATE
                             "${CMAKE_CURRENT_SOURCE_DIR}/apps"
                             "${INSTINCT_BUILD_STAMP_DIR}")
endforeach()

if(INSTINCT_WITH_CUDA)
  foreach(target instinct-cli instinct-server)
    target_compile_definitions(${target} PRIVATE INSTINCT_HAVE_CUDA=1)
    target_link_libraries(${target} PRIVATE instinct_models_cuda)
  endforeach()
endif()

if(BUILD_TESTING)
  add_executable(test_gguf tests/unit/test_gguf.cpp)
  target_link_libraries(test_gguf PRIVATE instinct_loader instinct_warnings)
  add_test(NAME loader.gguf COMMAND test_gguf)

  add_executable(test_file tests/unit/test_file.cpp)
  target_link_libraries(test_file PRIVATE instinct_loader instinct_warnings)
  add_test(NAME loader.file COMMAND test_file)

  add_executable(test_dequant tests/unit/test_dequant.cpp)
  target_link_libraries(test_dequant PRIVATE instinct_kernel instinct_warnings)
  add_test(NAME kernel.dequant COMMAND test_dequant)

  add_executable(test_kernel_ops tests/unit/test_kernel_ops.cpp)
  target_link_libraries(test_kernel_ops PRIVATE instinct_kernel instinct_warnings)
  add_test(NAME kernel.ops COMMAND test_kernel_ops)

  add_executable(test_kv_blocks tests/unit/test_kv_blocks.cpp)
  target_link_libraries(test_kv_blocks PRIVATE instinct_scheduler instinct_warnings)
  add_test(NAME scheduler.kv_blocks COMMAND test_kv_blocks)
  add_executable(test_kv_cache_config tests/unit/test_kv_cache_config.cpp)
  target_link_libraries(test_kv_cache_config PRIVATE instinct_runtime instinct_warnings)
  add_test(NAME runtime.kv_cache_config COMMAND test_kv_cache_config)
  add_executable(test_prompt_trie tests/unit/test_prompt_trie.cpp)
  target_link_libraries(test_prompt_trie PRIVATE instinct_scheduler instinct_warnings)
  add_test(NAME scheduler.prompt_trie COMMAND test_prompt_trie)

  add_executable(test_sequence tests/unit/test_sequence.cpp)
  target_link_libraries(test_sequence PRIVATE instinct_scheduler instinct_warnings)
  add_test(NAME scheduler.sequence COMMAND test_sequence)

  add_executable(test_scheduler_loop tests/unit/test_scheduler_loop.cpp)
  target_link_libraries(test_scheduler_loop PRIVATE instinct_scheduler instinct_warnings)
  add_test(NAME scheduler.loop COMMAND test_scheduler_loop)

  add_executable(test_prefix_cache tests/unit/test_prefix_cache.cpp)
  target_link_libraries(test_prefix_cache PRIVATE instinct_scheduler instinct_warnings)
  add_test(NAME scheduler.prefix_cache COMMAND test_prefix_cache)

  add_executable(test_radix_block_cache tests/unit/test_radix_block_cache.cpp)
  target_link_libraries(test_radix_block_cache PRIVATE instinct_scheduler instinct_warnings)
  add_test(NAME scheduler.radix_block_cache COMMAND test_radix_block_cache)
  add_executable(test_residency_tree tests/unit/test_residency_tree.cpp)
  target_link_libraries(test_residency_tree PRIVATE instinct_scheduler instinct_warnings)
  add_test(NAME scheduler.residency_tree COMMAND test_residency_tree)
  add_executable(test_kv_claims tests/unit/test_kv_claims.cpp)
  target_link_libraries(test_kv_claims PRIVATE instinct_scheduler instinct_warnings)
  add_test(NAME scheduler.kv_claims COMMAND test_kv_claims)

  # The boundary is only real if something checks it: the scheduler may see
  # the standard library and its own headers, nothing else in inference/.
  add_test(NAME scheduler.boundary
           COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/tests/unit/test_scheduler_boundary.py")

  if(INSTINCT_WITH_CUDA)
    add_executable(probe_cuda_retention tests/unit/probe_cuda_retention.cpp)
    target_link_libraries(probe_cuda_retention PRIVATE CUDA::cudart instinct_warnings)

    add_executable(test_cuda_host_extents tests/unit/test_cuda_host_extents.cpp)
    target_include_directories(test_cuda_host_extents PRIVATE src models)
    target_link_libraries(test_cuda_host_extents PRIVATE instinct_models_cuda instinct_warnings)
    add_test(NAME model.cuda_host_extents COMMAND test_cuda_host_extents)
    set_tests_properties(model.cuda_host_extents PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(test_cuda_layer_reload tests/unit/test_cuda_layer_reload.cpp)
    target_include_directories(test_cuda_layer_reload PRIVATE src models)
    target_link_libraries(test_cuda_layer_reload PRIVATE instinct_models_cuda instinct_scheduler instinct_warnings)
    add_test(NAME model.cuda_layer_reload COMMAND test_cuda_layer_reload)
    set_tests_properties(model.cuda_layer_reload PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(test_cuda_residency tests/unit/test_cuda_residency.cpp)
    target_include_directories(test_cuda_residency PRIVATE src models)
    target_link_libraries(test_cuda_residency PRIVATE instinct_models_cuda instinct_scheduler instinct_runtime instinct_warnings)
    add_test(NAME model.cuda_residency COMMAND test_cuda_residency)
    set_tests_properties(model.cuda_residency PROPERTIES SKIP_RETURN_CODE 77)

    foreach(name cuda_rms_norm cuda_linear cuda_rope cuda_attention
                 cuda_paged_attention cuda_gdn_step cuda_elementwise cuda_conv1d
                 cuda_l2_normalize cuda_embedding cuda_argmax cuda_fa3_attention)
      set(target test_${name})
      add_executable(${target} tests/unit/${target}.cpp)
      target_include_directories(${target} PRIVATE src)
      target_link_libraries(${target} PRIVATE instinct_kernel_cuda instinct_kernel
                            instinct_runtime_cuda CUDA::cudart instinct_warnings)
      add_test(NAME kernel.${name} COMMAND ${target})
      set_tests_properties(kernel.${name} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()

    add_executable(test_kernel_plan tests/unit/test_kernel_plan.cpp)
    target_include_directories(test_kernel_plan PRIVATE src)
    target_link_libraries(test_kernel_plan PRIVATE instinct_kernel_cuda
                          instinct_kernel instinct_runtime_cuda CUDA::cudart
                          instinct_warnings)
    add_test(NAME kernel.plan COMMAND test_kernel_plan)
    set_tests_properties(kernel.plan PROPERTIES SKIP_RETURN_CODE 77)

    if(INSTINCT_WITH_CROQTILE)
      # The pipelined 5120 arm's standalone gate includes both generated
      # kernels itself and links only the runtime, so the arm object is not
      # duplicated. It must compile as CUDA despite the .cpp suffix.
      add_executable(test_croqtile_pipe tests/unit/test_croqtile_pipe.cpp)
      set_source_files_properties(tests/unit/test_croqtile_pipe.cpp
                                  PROPERTIES LANGUAGE CUDA)
      target_include_directories(test_croqtile_pipe PRIVATE
                                 src include "${CROQTILE_ROOT}/runtime"
                                 "${CUTLASS_ROOT}/include")
      target_compile_definitions(test_croqtile_pipe PRIVATE
                                 CUTLASS_ENABLE_TENSOR_CORE_MMA=1
                                 __CHOREO_TARGET_CUTE__ __USE_CUDA_TYPE__
                                 INSTINCT_CROQTILE_PIPE_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/src/kernel/croqtile/generated/q4_0_wgmma_5120_pipe.cu"
                                 INSTINCT_CROQTILE_SPLIT2_PIPE_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/src/kernel/croqtile/generated/q4_0_wgmma_17408_split2_pipe.cu"
                                 INSTINCT_CROQTILE_5120_SPLIT2_PIPE_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/src/kernel/croqtile/generated/q4_0_wgmma_5120_split2_pipe.cu"
                                 INSTINCT_CROQTILE_5120_B3_PIPE_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/src/kernel/croqtile/generated/q4_0_wgmma_5120_split2_b3.cu"
                                 INSTINCT_CROQTILE_5120_F16P_PIPE_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/src/kernel/croqtile/generated/q4_0_wgmma_5120_split2_b3_f16p_pipe.cu"
                                 INSTINCT_CROQTILE_ARM_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/src/kernel/croqtile/linear_arm.cu"
                                 INSTINCT_CROQTILE_PAIR8_F16P_PIPE_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/src/kernel/croqtile/generated/q4_0_wgmma_5120_split8_f16p_pipe.cu"
                                 INSTINCT_CROQTILE_DOWN4_PIPE_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/src/kernel/croqtile/generated/q4_0_wgmma_17408_split4_pipe.cu"
                                 INSTINCT_CROQTILE_DOWN4_F16P_PIPE_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/src/kernel/croqtile/generated/q4_0_wgmma_17408_split4_f16p_pipe.cu"
                                 INSTINCT_CROQTILE_SPLIT4_PIPE_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/src/kernel/croqtile/generated/q4_0_wgmma_5120_split4_pipe.cu"
                                 INSTINCT_CROQTILE_Q41_PIPE_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/src/kernel/croqtile/generated/q4_1_wgmma_17408_split2_pipe.cu"
                                 INSTINCT_CROQTILE_Q41_4_PIPE_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/src/kernel/croqtile/generated/q4_1_wgmma_17408_split4_pipe.cu"
                                 INSTINCT_CROQTILE_WO_PIPE_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/src/kernel/croqtile/generated/q4_0_wgmma_6144_split4_pipe.cu"
                                 INSTINCT_CROQTILE_WO_F16P_PIPE_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/src/kernel/croqtile/generated/q4_0_wgmma_6144_split4_f16p_pipe.cu"
                                 INSTINCT_CROQTILE_Q41_4_F16P_PIPE_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/src/kernel/croqtile/generated/q4_1_wgmma_17408_split4_f16p_pipe.cu"
                                 INSTINCT_CROQTILE_F16_PIPE_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/src/kernel/croqtile/generated/f16_gemm_6144_split4_pipe.cu"
                                 INSTINCT_CROQTILE_F16P_PIPE_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/src/kernel/croqtile/generated/f16_gemm_6144_split4_f16p_pipe.cu"
                                 INSTINCT_CROQTILE_Q5K_PIPE_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/src/kernel/croqtile/generated/f16_gemm_6144_split4_q5k.cu")
      target_compile_options(test_croqtile_pipe PRIVATE
                             $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
      set_target_properties(test_croqtile_pipe PROPERTIES CUDA_ARCHITECTURES 90a)
      target_link_libraries(test_croqtile_pipe PRIVATE instinct_runtime_cuda
                            CUDA::cudart instinct_warnings)
      add_test(NAME kernel.croqtile_pipe COMMAND test_croqtile_pipe)
      set_tests_properties(kernel.croqtile_pipe PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    add_executable(test_cuda_device_buffer tests/unit/test_cuda_device_buffer.cpp)
    target_include_directories(test_cuda_device_buffer PRIVATE src)
    target_link_libraries(test_cuda_device_buffer PRIVATE instinct_runtime_cuda
                          CUDA::cudart instinct_warnings)
    add_test(NAME runtime.cuda_device_buffer COMMAND test_cuda_device_buffer)
    set_tests_properties(runtime.cuda_device_buffer PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test_cuda_device_matrix tests/unit/test_cuda_device_matrix.cpp)
    target_include_directories(test_cuda_device_matrix PRIVATE src include)
    target_link_libraries(test_cuda_device_matrix PRIVATE instinct_runtime_cuda
                          CUDA::cudart instinct_warnings)
    add_test(NAME runtime.cuda_device_matrix COMMAND test_cuda_device_matrix)
    set_tests_properties(runtime.cuda_device_matrix PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test_cuda_real_matrix tests/unit/test_cuda_real_matrix.cpp)
    target_include_directories(test_cuda_real_matrix PRIVATE src)
    target_link_libraries(test_cuda_real_matrix PRIVATE instinct_kernel_cuda
                          instinct_runtime_cuda instinct_kernel instinct_loader
                          CUDA::cudart instinct_warnings)
    add_test(NAME kernel.cuda_real_matrix COMMAND test_cuda_real_matrix)
    set_tests_properties(kernel.cuda_real_matrix PROPERTIES SKIP_RETURN_CODE 77)

    foreach(name cuda_swiglu_mlp cuda_real_mlp cuda_attention_block cuda_real_attention
                 cuda_gdn_block cuda_real_gdn cuda_real_model)
      set(target test_${name})
      add_executable(${target} tests/unit/${target}.cpp)
      target_link_libraries(${target} PRIVATE instinct_models_cuda instinct_warnings)
      add_test(NAME models.${name} COMMAND ${target})
      set_tests_properties(models.${name} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
    target_link_libraries(test_cuda_real_model PRIVATE instinct_frontend
                                                  instinct_interleave)
    add_executable(approx-reuse-probe EXCLUDE_FROM_ALL tests/numeric/approx_reuse.cpp)
    target_link_libraries(approx-reuse-probe PRIVATE instinct_models_cuda
                                                     instinct_frontend instinct_warnings)
  endif()

  add_executable(test_kv_geometry tests/unit/test_kv_geometry.cpp)
  target_link_libraries(test_kv_geometry PRIVATE instinct_models instinct_warnings)
  add_test(NAME models.kv_geometry COMMAND test_kv_geometry)

  add_executable(test_qwen38_config tests/unit/test_qwen38_config.cpp)
  target_link_libraries(test_qwen38_config PRIVATE instinct_models instinct_warnings)
  add_test(NAME models.qwen38_config COMMAND test_qwen38_config)

  add_executable(test_qwen38_chat_template tests/unit/test_qwen38_chat_template.cpp)
  target_link_libraries(test_qwen38_chat_template PRIVATE instinct_models instinct_warnings)
  add_test(NAME models.qwen38_chat_template COMMAND test_qwen38_chat_template)

  add_executable(test_qwen38_attention tests/unit/test_qwen38_attention.cpp)
  target_link_libraries(test_qwen38_attention PRIVATE instinct_models instinct_warnings)
  add_test(NAME models.qwen38_attention COMMAND test_qwen38_attention)

  add_executable(test_qwen38_mlp tests/unit/test_qwen38_mlp.cpp)
  target_link_libraries(test_qwen38_mlp PRIVATE instinct_models instinct_warnings)
  add_test(NAME models.qwen38_mlp COMMAND test_qwen38_mlp)

  add_executable(test_qwen38_gdn tests/unit/test_qwen38_gdn.cpp)
  target_link_libraries(test_qwen38_gdn PRIVATE instinct_models instinct_warnings)
  add_test(NAME models.qwen38_gdn COMMAND test_qwen38_gdn)

  add_executable(test_qwen38_weights tests/unit/test_qwen38_weights.cpp)
  target_link_libraries(test_qwen38_weights PRIVATE instinct_models instinct_warnings)
  add_test(NAME models.qwen38_weights COMMAND test_qwen38_weights)

  add_executable(test_qwen38_model tests/unit/test_qwen38_model.cpp)
  target_link_libraries(test_qwen38_model PRIVATE instinct_models instinct_warnings)
  add_test(NAME models.qwen38_model COMMAND test_qwen38_model)

  add_executable(test_sampler tests/unit/test_sampler.cpp)
  target_link_libraries(test_sampler PRIVATE instinct_runtime instinct_warnings)
  add_test(NAME runtime.sampler COMMAND test_sampler)

  add_executable(test_generate tests/unit/test_generate.cpp)
  target_link_libraries(test_generate PRIVATE instinct_frontend instinct_models
                        instinct_warnings)
  add_test(NAME frontend.generate COMMAND test_generate)

  add_executable(test_prefill_cache tests/unit/test_prefill_cache.cpp)
  target_link_libraries(test_prefill_cache PRIVATE instinct_frontend instinct_scheduler
                        instinct_warnings)
  add_test(NAME frontend.prefill_cache COMMAND test_prefill_cache)

  add_executable(test_interleave tests/unit/test_interleave.cpp)
  target_link_libraries(test_interleave PRIVATE instinct_interleave instinct_models
                        instinct_warnings)
  add_test(NAME frontend.interleave COMMAND test_interleave)

  add_executable(test_http tests/unit/test_http.cpp)
  target_link_libraries(test_http PRIVATE instinct_frontend instinct_warnings)
  add_test(NAME frontend.http COMMAND test_http)

  add_executable(test_score tests/unit/test_score.cpp)
  target_link_libraries(test_score PRIVATE instinct_frontend instinct_models
                        instinct_warnings)
  add_test(NAME frontend.score COMMAND test_score)

  # Operator-level parity only; model block tests use independent fixtures.
  if(INSTINCT_WITH_BENCHMARK)
    foreach(target test_dequant test_kernel_ops)
      target_link_libraries(${target} PRIVATE instinct_benchmark_test)
    endforeach()
  endif()
endif()
