cmake_minimum_required(VERSION 3.22)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(GapcoinFrontierClientP0 VERSION 0.1.0 LANGUAGES CXX)
  find_package(Qt6 6.2 REQUIRED COMPONENTS Core Gui Network Widgets)
endif()

# The standalone Horizon UI does not link a node/wallet. Reuse Core's audited
# curve implementation, with static precomputation, without acquiring runtime APIs.
if(NOT TARGET secp256k1)
  enable_language(C)
  set(SECP256K1_BUILD_BENCHMARK OFF CACHE BOOL "" FORCE)
  set(SECP256K1_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(SECP256K1_BUILD_EXHAUSTIVE_TESTS OFF CACHE BOOL "" FORCE)
  set(SECP256K1_BUILD_CTIME_TESTS OFF CACHE BOOL "" FORCE)
  set(SECP256K1_INSTALL OFF CACHE BOOL "" FORCE)
  set(SECP256K1_ENABLE_MODULE_EXTRAKEYS ON CACHE BOOL "" FORCE)
  set(SECP256K1_ENABLE_MODULE_SCHNORRSIG ON CACHE BOOL "" FORCE)
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../secp256k1"
                   "${CMAKE_CURRENT_BINARY_DIR}/vanity-secp256k1" EXCLUDE_FROM_ALL)
endif()
add_library(horizon-riecoin-vanity STATIC
  riecoin_vanity.cpp riecoin_vanity.h
  riecoin_vanity_cuda.cpp riecoin_vanity_cuda.h riecoin_vanity_gpu_math.h
  "${CMAKE_CURRENT_SOURCE_DIR}/../../bech32.cpp"
)
target_include_directories(horizon-riecoin-vanity PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../..")
target_compile_features(horizon-riecoin-vanity PUBLIC cxx_std_20)
target_link_libraries(horizon-riecoin-vanity PUBLIC Qt6::Core PRIVATE secp256k1)
set(RIECOIN_VANITY_CUDA_IMAGE "" CACHE FILEPATH "Offline-built vanity CUDA fatbin; empty keeps CPU-only build")
if(RIECOIN_VANITY_CUDA_IMAGE)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/riecoin_vanity_gpu_kernel.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/riecoin_vanity_gpu_math.h"
    "${RIECOIN_VANITY_CUDA_IMAGE}.manifest")
  if(NOT EXISTS "${RIECOIN_VANITY_CUDA_IMAGE}.manifest")
    message(FATAL_ERROR "Build the vanity CUDA image with riecoin_vanity_gpu_build.ps1 first")
  endif()
  file(STRINGS "${RIECOIN_VANITY_CUDA_IMAGE}.manifest" vanity_cuda_manifest)
  file(SHA256 "${RIECOIN_VANITY_CUDA_IMAGE}" vanity_cuda_image_sha)
  file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/riecoin_vanity_gpu_kernel.cu" vanity_cuda_kernel_sha)
  file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/riecoin_vanity_gpu_math.h" vanity_cuda_math_sha)
  set(vanity_cuda_expected "${vanity_cuda_image_sha};${vanity_cuda_kernel_sha};${vanity_cuda_math_sha}")
  if(NOT "${vanity_cuda_manifest}" STREQUAL "${vanity_cuda_expected}")
    message(FATAL_ERROR "Stale or changed vanity CUDA image: rebuild its exact sources")
  endif()
  set_source_files_properties("${RIECOIN_VANITY_CUDA_IMAGE}" PROPERTIES QT_RESOURCE_ALIAS kernel.bin)
  qt_add_resources(horizon-riecoin-vanity riecoin_vanity_kernel
    PREFIX "/riecoin/vanity" FILES "${RIECOIN_VANITY_CUDA_IMAGE}")
  target_compile_definitions(horizon-riecoin-vanity PRIVATE RIECOIN_VANITY_PTX_EMBEDDED=1)
endif()
if(WIN32)
  target_link_libraries(horizon-riecoin-vanity PRIVATE bcrypt advapi32)
endif()

set(FRONTIER_MAIN_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp"
    CACHE FILEPATH "Frontier client main translation unit")

# Read-only journals, disposable bounded background index; static to avoid a new
# QtSql plugin/DLL requirement in the deployed Horizon package.
if(MINGW)
  find_library(RIECOIN_ARCHIVE_SQLITE NAMES libsqlite3.a REQUIRED)
else()
  find_library(RIECOIN_ARCHIVE_SQLITE NAMES sqlite3 REQUIRED)
endif()
find_path(RIECOIN_ARCHIVE_SQLITE_INCLUDE sqlite3.h REQUIRED)
add_library(horizon-riecoin-archive STATIC
  riecoin_result_archive.cpp riecoin_result_archive.h
  riecoin_constellation_density.cpp riecoin_constellation_density.h
  riecoin_constellation_graph.cpp riecoin_constellation_graph.h
  riecoin_result_archive_workspace.cpp riecoin_result_archive_workspace.h)
target_include_directories(horizon-riecoin-archive PRIVATE "${RIECOIN_ARCHIVE_SQLITE_INCLUDE}")
target_compile_features(horizon-riecoin-archive PUBLIC cxx_std_20)
target_link_libraries(horizon-riecoin-archive PUBLIC Qt6::Core Qt6::Gui Qt6::Widgets PRIVATE "${RIECOIN_ARCHIVE_SQLITE}")
add_executable(frontier-riecoin-archive-test riecoin_result_archive_test.cpp)
target_link_libraries(frontier-riecoin-archive-test PRIVATE horizon-riecoin-archive)
target_compile_definitions(frontier-riecoin-archive-test PRIVATE
  RIECOIN_ARCHIVE_REAL_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/riecoin_result_archive_real_fixture.json")
if(MINGW)
  target_link_options(frontier-riecoin-archive-test PRIVATE -static-libgcc -static-libstdc++)
endif()
enable_testing()
add_test(NAME frontier-riecoin-archive-test COMMAND frontier-riecoin-archive-test)

add_executable(frontier-riecoin-density-test riecoin_constellation_density_test.cpp)
target_link_libraries(frontier-riecoin-density-test PRIVATE horizon-riecoin-archive "${RIECOIN_ARCHIVE_SQLITE}")
target_include_directories(frontier-riecoin-density-test PRIVATE "${RIECOIN_ARCHIVE_SQLITE_INCLUDE}")
target_compile_definitions(frontier-riecoin-density-test PRIVATE
  RIECOIN_ARCHIVE_REAL_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/riecoin_result_archive_real_fixture.json")
if(MINGW)
  target_link_options(frontier-riecoin-density-test PRIVATE -static-libgcc -static-libstdc++)
endif()
add_test(NAME frontier-riecoin-density-test COMMAND frontier-riecoin-density-test)

add_executable(frontier-riecoin-external-observer-test riecoin_external_observer_test.cpp riecoin_external_observer.cpp)
target_link_libraries(frontier-riecoin-external-observer-test PRIVATE Qt6::Core)
target_compile_features(frontier-riecoin-external-observer-test PRIVATE cxx_std_20)
if(MINGW)
  target_link_options(frontier-riecoin-external-observer-test PRIVATE -static-libgcc -static-libstdc++)
endif()
add_test(NAME frontier-riecoin-external-observer-test COMMAND frontier-riecoin-external-observer-test)
add_executable(frontier-riecoin-measured-yield-test riecoin_measured_yield_test.cpp)
target_link_libraries(frontier-riecoin-measured-yield-test PRIVATE Qt6::Core)
target_compile_features(frontier-riecoin-measured-yield-test PRIVATE cxx_std_20)
add_test(NAME frontier-riecoin-measured-yield-test COMMAND frontier-riecoin-measured-yield-test)

add_executable(frontier-riecoin-availability-test riecoin_availability_test.cpp)
target_link_libraries(frontier-riecoin-availability-test PRIVATE Qt6::Core)
target_compile_features(frontier-riecoin-availability-test PRIVATE cxx_std_20)
if(MINGW)
  target_link_options(frontier-riecoin-availability-test PRIVATE -static-libgcc -static-libstdc++)
endif()
add_test(NAME frontier-riecoin-availability-test COMMAND frontier-riecoin-availability-test)

add_executable(frontier-riecoin-card-layout-test riecoin_card_layout_test.cpp riecoin_external_observer.cpp)
target_link_libraries(frontier-riecoin-card-layout-test PRIVATE Qt6::Core Qt6::Gui Qt6::Widgets ${RIECOIN_ARCHIVE_SQLITE})
target_compile_features(frontier-riecoin-card-layout-test PRIVATE cxx_std_20)
if(MINGW)
  target_link_options(frontier-riecoin-card-layout-test PRIVATE -static-libgcc -static-libstdc++)
endif()
add_test(NAME frontier-riecoin-card-layout-test COMMAND frontier-riecoin-card-layout-test)

add_executable(frontier-riecoin-canary-stage-control-test riecoin_canary_stage_control_test.cpp)
target_link_libraries(frontier-riecoin-canary-stage-control-test PRIVATE Qt6::Core)
target_compile_features(frontier-riecoin-canary-stage-control-test PRIVATE cxx_std_20)
if(MINGW)
  target_link_options(frontier-riecoin-canary-stage-control-test PRIVATE -static-libgcc -static-libstdc++)
endif()
add_test(NAME frontier-riecoin-canary-stage-control-test COMMAND frontier-riecoin-canary-stage-control-test
  "${CMAKE_CURRENT_SOURCE_DIR}/riecoin_cuda_workspace.cpp")

add_executable(frontier-client-p0 WIN32
  riecoin_external_observer.cpp
  riecoin_external_observer.h
  archive_export_workspace.cpp
  archive_export_workspace.h
  frontier_assets.qrc
  benchmark_workspace.cpp
  benchmark_workspace.h
  legacy_benchmark_runner.cpp
  legacy_benchmark_runner.h
  blockchain_science_workspace.cpp
  blockchain_science_workspace.h
  candidate_archive.h
  device_control_sidecar.cpp
  device_control_sidecar.h
  diamond_runtime.cpp
  diamond_runtime.h
  gpu_controller_ui.cpp
  gpu_controller_ui.h
  device_provenance.h
  device_strip_layout.h
  direct_block_index.cpp
  direct_block_index.h
  display_rate.h
  gap_event_geometry.h
  gap_science_workspace.cpp
  gap_science_workspace.h
  device_provenance.h
  ${FRONTIER_MAIN_SOURCE}
  horizon_graph_model.cpp
  horizon_graph_model.h
  frontier_startup.cpp
  frontier_startup.h
  graph_view.h
  horizon_workspace_style.h
  merit_threshold.h
  miner_selection.h
  pool_workspace.cpp
  pool_workspace.h
  riecoin_cuda_workspace.cpp
  riecoin_cuda_workspace.h
  riecoin_vanity_workspace.cpp
  riecoin_vanity_workspace.h
  prime_gap_list_catalog.cpp
  prime_gap_list_catalog.h
  prime_gap_signal.h
  producer_rail.h
  proof_state.h
  proof_timeline.h
  verifier_progress.h
  verifier_display_state.h
  run_filter.h
    run_kpi.h
    rate_window.h
    search_geometry.h
  timeline_clock.h
  tooltip_layout.h
  telemetry.cpp
  telemetry.h
  target_curve.cpp
  target_curve.h
)

set_target_properties(frontier-client-p0 PROPERTIES AUTORCC ON)
target_include_directories(frontier-client-p0 PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
)

if(WIN32)
  set(FRONTIER_ICON_PATH
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../share/pixmaps/frontier/gapcoin-frontier-app-icon-v1.ico"
  )
  configure_file(frontier-client.rc.in frontier-client.rc @ONLY)
  target_sources(frontier-client-p0 PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/frontier-client.rc"
  )
endif()

target_compile_features(frontier-client-p0 PRIVATE cxx_std_20)
if(MINGW)
  # Keep the giant UI-only translation unit within the bounded build window.
  # Mining kernels remain in the separately optimized CUDA plugin.
  set_source_files_properties(${FRONTIER_MAIN_SOURCE} PROPERTIES
    COMPILE_OPTIONS "$<$<CONFIG:Release>:-O1>"
  )
endif()
target_link_libraries(frontier-client-p0 PRIVATE
  horizon-riecoin-vanity
  horizon-riecoin-archive
  Qt6::Core
  Qt6::Gui
  Qt6::Network
  Qt6::Widgets
)

if(MINGW)
  target_link_options(frontier-client-p0 PRIVATE -static-libgcc -static-libstdc++)
endif()

set_target_properties(frontier-client-p0 PROPERTIES
  OUTPUT_NAME "GapMiner-Horizon"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

install(TARGETS frontier-client-p0 RUNTIME DESTINATION bin)

add_executable(frontier-riecoin-vanity-test riecoin_vanity_test.cpp)
target_include_directories(frontier-riecoin-vanity-test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../..")
target_link_libraries(frontier-riecoin-vanity-test PRIVATE horizon-riecoin-vanity)
target_compile_definitions(frontier-riecoin-vanity-test PRIVATE
  RIECOIN_VANITY_ORACLE="${CMAKE_CURRENT_SOURCE_DIR}/riecoin_vanity_core_oracle.py")
add_executable(frontier-riecoin-vanity-workspace-test
  riecoin_vanity_workspace_test.cpp riecoin_vanity_workspace.cpp riecoin_vanity_workspace.h)
target_link_libraries(frontier-riecoin-vanity-workspace-test PRIVATE
  horizon-riecoin-vanity Qt6::Gui Qt6::Widgets)
if(MINGW)
  target_link_options(frontier-riecoin-vanity-test PRIVATE -static-libgcc -static-libstdc++)
  target_link_options(frontier-riecoin-vanity-workspace-test PRIVATE -static-libgcc -static-libstdc++)
endif()
enable_testing()
add_test(NAME frontier-riecoin-vanity-test COMMAND frontier-riecoin-vanity-test)
add_test(NAME frontier-riecoin-vanity-workspace-test COMMAND frontier-riecoin-vanity-workspace-test)
add_executable(frontier-riecoin-vanity-gpu-test riecoin_vanity_gpu_test.cpp)
target_link_libraries(frontier-riecoin-vanity-gpu-test PRIVATE horizon-riecoin-vanity secp256k1)
if(MINGW)
  target_link_options(frontier-riecoin-vanity-gpu-test PRIVATE -static-libgcc -static-libstdc++)
endif()
# Default is a strictly CPU-only oracle test. GPU execution is explicit CLI opt-in.
add_test(NAME frontier-riecoin-vanity-gpu-oracle COMMAND frontier-riecoin-vanity-gpu-test)

add_executable(frontier-run-filter-test
  candidate_archive.h
  device_strip_layout.h
  run_filter_test.cpp
  run_filter.h
  run_kpi.h
  miner_selection.h
  prime_gap_signal.h
  producer_rail.h
  proof_state.h
  verifier_progress.h
)
target_compile_features(frontier-run-filter-test PRIVATE cxx_std_20)
if(MINGW)
  target_link_options(frontier-run-filter-test PRIVATE -static)
endif()
enable_testing()
add_test(NAME frontier-run-filter-test COMMAND frontier-run-filter-test)

add_executable(frontier-display-rate-test
  display_rate_test.cpp
  display_rate.h
)
target_compile_features(frontier-display-rate-test PRIVATE cxx_std_20)
if(MINGW)
  target_link_options(frontier-display-rate-test PRIVATE -static)
endif()
add_test(NAME frontier-display-rate-test COMMAND frontier-display-rate-test)

add_executable(frontier-graph-lod-test
  graph_lod_test.cpp
  candidate_archive.h
  graph_view.h
)
target_compile_features(frontier-graph-lod-test PRIVATE cxx_std_20)
if(MINGW)
  target_link_options(frontier-graph-lod-test PRIVATE -static)
endif()
add_test(NAME frontier-graph-lod-test COMMAND frontier-graph-lod-test)

add_executable(frontier-verifier-display-state-test
  verifier_display_state_test.cpp
  verifier_display_state.h
  verifier_progress.h
)
target_compile_features(frontier-verifier-display-state-test PRIVATE cxx_std_20)
if(MINGW)
  target_link_options(frontier-verifier-display-state-test PRIVATE -static)
endif()
add_test(NAME frontier-verifier-display-state-test COMMAND frontier-verifier-display-state-test)

add_executable(frontier-telemetry-receipt-test
  telemetry_receipt_test.cpp
  telemetry.cpp
  telemetry.h
  rate_window.h
  run_filter.h
)
target_compile_features(frontier-telemetry-receipt-test PRIVATE cxx_std_20)
target_link_libraries(frontier-telemetry-receipt-test PRIVATE Qt6::Core)
if(MINGW)
  target_link_options(frontier-telemetry-receipt-test PRIVATE -static-libgcc -static-libstdc++)
endif()
add_test(NAME frontier-telemetry-receipt-test COMMAND frontier-telemetry-receipt-test)

add_executable(frontier-verification-stage-counts-test
  verification_stage_counts_test.cpp
  verification_stage_counts.h
)
target_compile_features(frontier-verification-stage-counts-test PRIVATE cxx_std_17)
add_test(NAME frontier-verification-stage-counts-test COMMAND frontier-verification-stage-counts-test)

add_executable(frontier-riecoin-archive-idle-test riecoin_archive_service_idle_test.cpp)
target_link_libraries(frontier-riecoin-archive-idle-test PRIVATE horizon-riecoin-archive)
target_compile_features(frontier-riecoin-archive-idle-test PRIVATE cxx_std_20)
add_test(NAME frontier-riecoin-archive-idle-test COMMAND frontier-riecoin-archive-idle-test)

add_executable(frontier-timeline-clock-test
  timeline_clock_test.cpp
  timeline_clock.h
  tooltip_layout.h
  graph_view.h
  merit_threshold.h
  rate_window.h
  search_geometry.h
)
target_compile_features(frontier-timeline-clock-test PRIVATE cxx_std_20)
target_link_libraries(frontier-timeline-clock-test PRIVATE Qt6::Core)
if(MINGW)
  target_link_options(frontier-timeline-clock-test PRIVATE -static-libgcc -static-libstdc++)
endif()
add_test(NAME frontier-timeline-clock-test COMMAND frontier-timeline-clock-test)

add_executable(frontier-target-curve-test
  target_curve_test.cpp
  target_curve.cpp
  target_curve.h
)
target_compile_features(frontier-target-curve-test PRIVATE cxx_std_20)
target_link_libraries(frontier-target-curve-test PRIVATE Qt6::Core)
if(MINGW)
  target_link_options(frontier-target-curve-test PRIVATE -static-libgcc -static-libstdc++)
endif()
add_test(NAME frontier-target-curve-test COMMAND frontier-target-curve-test)

add_executable(frontier-device-control-sidecar-test
  device_control_sidecar_test.cpp
  device_control_sidecar.cpp
  device_control_sidecar.h
)
target_compile_features(frontier-device-control-sidecar-test PRIVATE cxx_std_20)
target_link_libraries(frontier-device-control-sidecar-test PRIVATE Qt6::Core)
if(MINGW)
  target_link_options(frontier-device-control-sidecar-test PRIVATE -static-libgcc -static-libstdc++)
endif()
add_test(NAME frontier-device-control-sidecar-test COMMAND frontier-device-control-sidecar-test)

add_executable(frontier-gpu-controller-ui-test
  gpu_controller_ui_test.cpp
  gpu_controller_ui.cpp
  gpu_controller_ui.h
)
target_compile_features(frontier-gpu-controller-ui-test PRIVATE cxx_std_20)
target_link_libraries(frontier-gpu-controller-ui-test PRIVATE Qt6::Core)
if(MINGW)
  target_link_options(frontier-gpu-controller-ui-test PRIVATE -static-libgcc -static-libstdc++)
endif()
add_test(NAME frontier-gpu-controller-ui-test COMMAND frontier-gpu-controller-ui-test)

add_executable(frontier-ui-standard-contract-test
  ui_standard_contract_test.cpp
  display_rate.h
  telemetry.cpp
  telemetry.h
  rate_window.h
  run_filter.h
)
target_compile_features(frontier-ui-standard-contract-test PRIVATE cxx_std_20)
target_link_libraries(frontier-ui-standard-contract-test PRIVATE Qt6::Core)
if(MINGW)
  target_link_options(frontier-ui-standard-contract-test PRIVATE -static-libgcc -static-libstdc++)
endif()
add_test(NAME frontier-ui-standard-contract-test COMMAND frontier-ui-standard-contract-test)

add_executable(frontier-gap-science-workspace-test
  gap_science_workspace_test.cpp
  gap_science_workspace.cpp
  gap_science_workspace.h
  prime_gap_list_catalog.cpp
  prime_gap_list_catalog.h
)
target_compile_features(frontier-gap-science-workspace-test PRIVATE cxx_std_20)
target_link_libraries(frontier-gap-science-workspace-test PRIVATE
  Qt6::Core
  Qt6::Gui
  Qt6::Widgets
)
if(MINGW)
  target_link_options(frontier-gap-science-workspace-test PRIVATE -static-libgcc -static-libstdc++)
endif()
add_test(NAME frontier-gap-science-workspace-test COMMAND frontier-gap-science-workspace-test)

add_executable(frontier-prime-gap-list-catalog-test
  prime_gap_list_catalog_test.cpp
  prime_gap_list_catalog.cpp
  prime_gap_list_catalog.h
)
target_compile_features(frontier-prime-gap-list-catalog-test PRIVATE cxx_std_20)
target_link_libraries(frontier-prime-gap-list-catalog-test PRIVATE Qt6::Core)
if(MINGW)
  target_link_options(frontier-prime-gap-list-catalog-test PRIVATE -static-libgcc -static-libstdc++)
endif()
add_test(NAME frontier-prime-gap-list-catalog-test COMMAND frontier-prime-gap-list-catalog-test)

add_executable(frontier-benchmark-workspace-test
  benchmark_workspace_test.cpp
  benchmark_workspace.cpp
  benchmark_workspace.h
)
target_compile_features(frontier-benchmark-workspace-test PRIVATE cxx_std_20)
target_link_libraries(frontier-benchmark-workspace-test PRIVATE
  Qt6::Core
  Qt6::Gui
  Qt6::Widgets
)
if(MINGW)
  target_link_options(frontier-benchmark-workspace-test PRIVATE -static-libgcc -static-libstdc++)
endif()
add_test(NAME frontier-benchmark-workspace-test COMMAND frontier-benchmark-workspace-test)

add_executable(frontier-legacy-benchmark-runner-test
  legacy_benchmark_runner_test.cpp
  legacy_benchmark_runner.cpp
  legacy_benchmark_runner.h
  benchmark_workspace.cpp
  benchmark_workspace.h
)
target_compile_features(frontier-legacy-benchmark-runner-test PRIVATE cxx_std_20)
target_link_libraries(frontier-legacy-benchmark-runner-test PRIVATE
  Qt6::Core
  Qt6::Gui
  Qt6::Widgets
)
if(MINGW)
  target_link_options(frontier-legacy-benchmark-runner-test PRIVATE -static-libgcc -static-libstdc++)
endif()
add_test(NAME frontier-legacy-benchmark-runner-test COMMAND frontier-legacy-benchmark-runner-test)

add_executable(frontier-pool-workspace-test
  pool_workspace_test.cpp
  pool_workspace.cpp
  pool_workspace.h
)
target_compile_features(frontier-pool-workspace-test PRIVATE cxx_std_20)
target_link_libraries(frontier-pool-workspace-test PRIVATE
  Qt6::Core
  Qt6::Gui
  Qt6::Widgets
)
if(MINGW)
  target_link_options(frontier-pool-workspace-test PRIVATE -static-libgcc -static-libstdc++)
endif()
add_test(NAME frontier-pool-workspace-test COMMAND frontier-pool-workspace-test)

add_executable(frontier-archive-export-workspace-test
  archive_export_workspace_test.cpp
  archive_export_workspace.cpp
  archive_export_workspace.h
  gap_science_workspace.cpp
  gap_science_workspace.h
  prime_gap_list_catalog.cpp
  prime_gap_list_catalog.h
)
target_compile_features(frontier-archive-export-workspace-test PRIVATE cxx_std_20)
target_link_libraries(frontier-archive-export-workspace-test PRIVATE
  Qt6::Core
  Qt6::Gui
  Qt6::Widgets
)
if(MINGW)
  target_link_options(frontier-archive-export-workspace-test PRIVATE -static-libgcc -static-libstdc++)
endif()
add_test(NAME frontier-archive-export-workspace-test COMMAND frontier-archive-export-workspace-test)

add_executable(frontier-direct-block-index-test
  direct_block_index_test.cpp
  direct_block_index.cpp
  direct_block_index.h
)
target_compile_features(frontier-direct-block-index-test PRIVATE cxx_std_20)
target_link_libraries(frontier-direct-block-index-test PRIVATE Qt6::Core)
if(MINGW)
  target_link_options(frontier-direct-block-index-test PRIVATE -static-libgcc -static-libstdc++)
endif()
add_test(NAME frontier-direct-block-index-test COMMAND frontier-direct-block-index-test)

add_executable(frontier-horizon-graph-model-test
  horizon_graph_model_test.cpp
  horizon_graph_model.cpp
  horizon_graph_model.h
)
target_compile_features(frontier-horizon-graph-model-test PRIVATE cxx_std_20)
target_link_libraries(frontier-horizon-graph-model-test PRIVATE Qt6::Core)
if(MINGW)
  target_link_options(frontier-horizon-graph-model-test PRIVATE -static-libgcc -static-libstdc++)
endif()
add_test(NAME frontier-horizon-graph-model-test COMMAND frontier-horizon-graph-model-test)

# Release is the configuration shipped and exercised before packaging.  C/C++
# assert() must remain active in every test executable; otherwise -DNDEBUG
# silently removes both checks and side-effecting fixture operations.
set(HORIZON_REGRESSION_TEST_TARGETS
  frontier-run-filter-test
  frontier-display-rate-test
  frontier-graph-lod-test
  frontier-verifier-display-state-test
  frontier-telemetry-receipt-test
  frontier-timeline-clock-test
  frontier-target-curve-test
  frontier-device-control-sidecar-test
  frontier-gpu-controller-ui-test
  frontier-ui-standard-contract-test
  frontier-gap-science-workspace-test
  frontier-prime-gap-list-catalog-test
  frontier-benchmark-workspace-test
  frontier-pool-workspace-test
  frontier-archive-export-workspace-test
  frontier-direct-block-index-test
  frontier-horizon-graph-model-test
)
foreach(horizon_test_target IN LISTS HORIZON_REGRESSION_TEST_TARGETS)
  if(MSVC)
    target_compile_options(${horizon_test_target} PRIVATE /UNDEBUG)
  else()
    target_compile_options(${horizon_test_target} PRIVATE -UNDEBUG)
  endif()
endforeach()
