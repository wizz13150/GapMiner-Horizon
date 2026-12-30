cmake_minimum_required(VERSION 3.20)
project(CrosscoinX008Host LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_EXTENSIONS ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(FROZEN "${CMAKE_CURRENT_SOURCE_DIR}/source")
set(DEPS "${CMAKE_CURRENT_SOURCE_DIR}/build-deps/ucrt64")
set(TC "C:/Gapcoin/toolchain/msys64/ucrt64")
file(GLOB_RECURSE HOST_SRC "${FROZEN}/src/*.cpp")
list(FILTER HOST_SRC EXCLUDE REGEX "/(GPUFermat|HybridSieve|main_cuda|CudaBenchmarkMain)\\.cpp$")
list(FILTER HOST_SRC EXCLUDE REGEX "/cuda/tests/CudaArchitecturePolicyTest\\.cpp$")
set(EV "${FROZEN}/src/Evolution/src")
add_executable(gapminer ${HOST_SRC}
 "${EV}/C-Utils/Sort/src/sort.c"
 "${EV}/C-Utils/Thread-Clients/src/thread-client.c"
 "${EV}/C-Utils/Thread-Clients/src/thread-clients.c"
 "${EV}/evolution.c")
target_compile_definitions(gapminer PRIVATE WINDOWS _WIN32_WINNT=0x0601 CPU_ONLY GAPMINER_GPU_HOST)
target_include_directories(gapminer PRIVATE "${DEPS}/include" "${TC}/include")
target_compile_options(gapminer PRIVATE -O3 -march=x86-64 -mtune=generic -pthread
 "$<$<COMPILE_LANGUAGE:CXX>:-fpermissive>")
set_source_files_properties("${FROZEN}/src/Prp/CpuFeatures.cpp" PROPERTIES COMPILE_OPTIONS "-mxsave")
set_source_files_properties("${FROZEN}/src/Prp/Avx512Fermat.cpp" PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512dq;-mavx512ifma")
target_link_libraries(gapminer PRIVATE "${DEPS}/lib/libcrypto.dll.a" "${TC}/lib/libmpfr.dll.a"
 "${TC}/lib/libgmp.dll.a" "${DEPS}/lib/libcurl.dll.a" "${DEPS}/lib/libjansson.dll.a" ws2_32 winpthread)
target_link_options(gapminer PRIVATE -s)
