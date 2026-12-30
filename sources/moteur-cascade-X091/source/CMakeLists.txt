cmake_minimum_required(VERSION 3.24)

if(DEFINED CMAKE_CUDA_COMPILER)
  file(TO_CMAKE_PATH "${CMAKE_CUDA_COMPILER}" normalized_nvcc)
  set(CMAKE_CUDA_COMPILER "${normalized_nvcc}" CACHE FILEPATH "CUDA compiler" FORCE)
endif()

project(GapMinerCudaExecutor LANGUAGES CXX CUDA)

set(GAPMINER_CUDA_ARCHITECTURES "86" CACHE STRING
    "Semicolon-separated CUDA compute capabilities embedded as native code")
set(GAPMINER_CUDA_PTX_MIN_CC "86" CACHE STRING
    "Minimum virtual compute capability embedded for forward JIT, or 0")
set(GMP_ROOT "" CACHE PATH "Root containing include/gmp.h and a link library")
set(GMP_RUNTIME_DLL "" CACHE FILEPATH "GMP runtime DLL copied beside the CUDA plugin")
option(GAPMINER_CUDA_WIZZ_S512_ONLY
  "Compile only the qualified WIZZ S512 768-bit/TPI8/W5 CUDA path"
  OFF)
option(GAPMINER_CUDA_WIZZ_S1024_ONLY
  "Compile only the qualified WIZZ S1024 1280-bit/TPI8/W5 CUDA path"
  OFF)
if(GAPMINER_CUDA_WIZZ_S512_ONLY AND GAPMINER_CUDA_WIZZ_S1024_ONLY)
  message(FATAL_ERROR "Only one WIZZ single-shift CUDA specialization may be enabled")
endif()
option(GAPMINER_CUDA_NATIVE_CIOS_CANDIDATE
  "Use the experimental one-thread/candidate native CIOS S512 backend"
  OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES ${GAPMINER_CUDA_ARCHITECTURES})

find_path(GMP_INCLUDE_DIR
  NAMES gmp.h
  HINTS "${GMP_ROOT}"
  PATH_SUFFIXES include)
find_library(GMP_LIBRARY
  NAMES gmp libgmp-10 libgmp
  HINTS "${GMP_ROOT}"
  PATH_SUFFIXES lib lib64)

if(NOT GMP_INCLUDE_DIR OR NOT GMP_LIBRARY)
  message(FATAL_ERROR
    "GMP was not found. Set GMP_ROOT to a self-contained root with "
    "include/gmp.h and a host-toolchain-compatible import/static library.")
endif()

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cgbn/include/cgbn/cgbn.h")
  message(FATAL_ERROR
    "Pinned CGBN source is missing. Initialize third_party/cgbn first.")
endif()

# RC3:CUDA-IMAGES — derive discovery from the images actually requested.
# CMake's -real/-virtual suffixes are not numeric architecture identifiers.
set(gapminer_native_ccs "")
set(GAPMINER_CUDA_PTX_MIN_CC 0)
foreach(gapminer_cc IN LISTS GAPMINER_CUDA_ARCHITECTURES)
  if(NOT gapminer_cc MATCHES "^([0-9]+)(-real|-virtual)?$")
    message(FATAL_ERROR "Use explicit CUDA capabilities, e.g. 86-real;86-virtual")
  endif()
  set(gapminer_cc_number "${CMAKE_MATCH_1}")
  set(gapminer_cc_kind "${CMAKE_MATCH_2}")
  if(NOT gapminer_cc_kind STREQUAL "-virtual")
    list(APPEND gapminer_native_ccs "${gapminer_cc_number}")
  endif()
  if(NOT gapminer_cc_kind STREQUAL "-real")
    if(GAPMINER_CUDA_PTX_MIN_CC EQUAL 0 OR gapminer_cc_number LESS GAPMINER_CUDA_PTX_MIN_CC)
      set(GAPMINER_CUDA_PTX_MIN_CC "${gapminer_cc_number}")
    endif()
  endif()
endforeach()
list(REMOVE_DUPLICATES gapminer_native_ccs)
string(JOIN "," GAPMINER_CUDA_NATIVE_CC_LIST ${gapminer_native_ccs})

add_library(gapminer-cuda SHARED
  src/gpu/cuda/CudaExecutorPlugin.cu
  src/gpu/ExactHostPrpBatchValidator.cpp
  src/gpu/GapcoinConsensusPrpValidator.cpp)

# Standalone, bounded GPU-CRT benchmark.  It is deliberately separate from
# the proven mining host and never opens RPC or submits network work.
add_executable(gapminer-gpu-crt-bench
  src/gpu/cuda/CudaCrtPipeline.cu)

# Isolated X088 replay: fixed authentic work, one complete 512-row cohort.
# It has no RPC/share submission path.
add_executable(gapminer-x088-five-slice-replay EXCLUDE_FROM_ALL
  tools/x088-five-slice-replay.cpp
  src/gpu/plugin/v2/GpuJobBuilder.cpp)
target_include_directories(gapminer-x088-five-slice-replay PRIVATE "${GMP_INCLUDE_DIR}")
target_link_libraries(gapminer-x088-five-slice-replay PRIVATE "${GMP_LIBRARY}")

# Compile-time-isolated exact OFF/ON replay. The source includes the production
# pipeline evaluator directly, but its capture surface does not exist in the
# plugin or the normal benchmark object code.
add_executable(gapminer-speculative-retirement-replay EXCLUDE_FROM_ALL
  tools/gpu-crt-speculative-retirement-replay.cu)

add_executable(gapminer-pacer-finalize-contract-test
  tools/e03d-pacer-finalize-contract-test.cpp)

add_executable(gapminer-pacer-negative-plane-contract-test
  tools/e03d-pacer-negative-plane-contract-test.cpp)

# First closed Riecoin CUDA vertical slice.  This deliberately remains an
# offline executable: it owns a finite Stella-v1-style factor domain, emits a
# lossless survivor bitmap, differentially checks it on the host, and runs the
# exact GMP oracle.  It cannot open RPC or submit network work.
add_executable(riecoin-cuda-sieve-prototype EXCLUDE_FROM_ALL
  tools/riecoin-cuda-sieve-prototype.cu)

target_include_directories(gapminer-cuda PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cgbn/include"
  "${GMP_INCLUDE_DIR}")

target_include_directories(gapminer-gpu-crt-bench PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cgbn/include"
  "${GMP_INCLUDE_DIR}")

target_include_directories(gapminer-speculative-retirement-replay PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cgbn/include"
  "${GMP_INCLUDE_DIR}")

target_include_directories(riecoin-cuda-sieve-prototype PRIVATE
  "${GMP_INCLUDE_DIR}")

target_link_libraries(gapminer-cuda PRIVATE "${GMP_LIBRARY}")
target_link_libraries(gapminer-gpu-crt-bench PRIVATE "${GMP_LIBRARY}")
target_link_libraries(gapminer-speculative-retirement-replay PRIVATE
  "${GMP_LIBRARY}" bcrypt)
target_link_libraries(riecoin-cuda-sieve-prototype PRIVATE "${GMP_LIBRARY}")

target_compile_definitions(gapminer-cuda PRIVATE
  GAPMINER_CUDA_PLUGIN_BUILD=1
  GAPMINER_CUDA_NATIVE_CC_LIST="${GAPMINER_CUDA_NATIVE_CC_LIST}"
  GAPMINER_CUDA_PTX_MIN_CC=${GAPMINER_CUDA_PTX_MIN_CC}
  GAPMINER_CUDA_WIZZ_S512_ONLY=$<BOOL:${GAPMINER_CUDA_WIZZ_S512_ONLY}>
  GAPMINER_CUDA_WIZZ_S1024_ONLY=$<BOOL:${GAPMINER_CUDA_WIZZ_S1024_ONLY}>
  GAPMINER_CUDA_NATIVE_CIOS_CANDIDATE=$<BOOL:${GAPMINER_CUDA_NATIVE_CIOS_CANDIDATE}>)

target_compile_options(gapminer-cuda PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3>
  $<$<COMPILE_LANGUAGE:CUDA>:--threads=0>
  $<$<COMPILE_LANGUAGE:CUDA>:--split-compile=8>
  $<$<COMPILE_LANGUAGE:CUDA>:--default-stream=per-thread>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-lineinfo>)

if(NOT GAPMINER_CUDA_WIZZ_S512_ONLY AND NOT GAPMINER_CUDA_WIZZ_S1024_ONLY)
  target_compile_options(gapminer-cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>)
endif()

target_compile_options(gapminer-gpu-crt-bench PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3>
  $<$<COMPILE_LANGUAGE:CUDA>:--threads=0>
  $<$<COMPILE_LANGUAGE:CUDA>:--split-compile=0>
  $<$<COMPILE_LANGUAGE:CUDA>:--default-stream=per-thread>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-lineinfo>)

target_compile_options(gapminer-speculative-retirement-replay PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3>
  $<$<COMPILE_LANGUAGE:CUDA>:--threads=0>
  $<$<COMPILE_LANGUAGE:CUDA>:--split-compile=0>
  $<$<COMPILE_LANGUAGE:CUDA>:--default-stream=per-thread>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-lineinfo>)

target_compile_options(riecoin-cuda-sieve-prototype PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3>
  $<$<COMPILE_LANGUAGE:CUDA>:--default-stream=per-thread>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-lineinfo>)

set_target_properties(gapminer-cuda PROPERTIES
  PREFIX ""
  OUTPUT_NAME "gapminer-cuda"
  CUDA_SEPARABLE_COMPILATION OFF
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

set_target_properties(gapminer-gpu-crt-bench PROPERTIES
  OUTPUT_NAME "gapminer-gpu-crt-bench"
  CUDA_SEPARABLE_COMPILATION OFF
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

set_target_properties(gapminer-speculative-retirement-replay PROPERTIES
  OUTPUT_NAME "gapminer-speculative-retirement-replay"
  CUDA_SEPARABLE_COMPILATION OFF
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

set_target_properties(riecoin-cuda-sieve-prototype PROPERTIES
  OUTPUT_NAME "riecoin-cuda-sieve-prototype"
  CUDA_SEPARABLE_COMPILATION OFF
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

set_target_properties(gapminer-pacer-finalize-contract-test PROPERTIES
  OUTPUT_NAME "gapminer-pacer-finalize-contract-test"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

set_target_properties(gapminer-pacer-negative-plane-contract-test PROPERTIES
  OUTPUT_NAME "gapminer-pacer-negative-plane-contract-test"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

if(GMP_RUNTIME_DLL)
  if(NOT EXISTS "${GMP_RUNTIME_DLL}")
    message(FATAL_ERROR "GMP_RUNTIME_DLL does not exist: ${GMP_RUNTIME_DLL}")
  endif()
  add_custom_command(TARGET gapminer-cuda POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${GMP_RUNTIME_DLL}"
            "$<TARGET_FILE_DIR:gapminer-cuda>/libgmp-10.dll"
    VERBATIM)
  add_custom_command(TARGET gapminer-gpu-crt-bench POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${GMP_RUNTIME_DLL}"
            "$<TARGET_FILE_DIR:gapminer-gpu-crt-bench>/libgmp-10.dll"
    VERBATIM)
  add_custom_command(TARGET gapminer-speculative-retirement-replay POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${GMP_RUNTIME_DLL}"
            "$<TARGET_FILE_DIR:gapminer-speculative-retirement-replay>/libgmp-10.dll"
    VERBATIM)
  add_custom_command(TARGET riecoin-cuda-sieve-prototype POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${GMP_RUNTIME_DLL}"
            "$<TARGET_FILE_DIR:riecoin-cuda-sieve-prototype>/libgmp-10.dll"
    VERBATIM)
endif()
