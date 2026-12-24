cmake_minimum_required(VERSION 3.20)
project(nam_trainer VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU" OR CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
  message(FATAL_ERROR "GCC 12+ or Clang is required (the kernels use GCC vector extensions). "
                      "On Windows use MinGW GCC or the clang++ driver.")
endif()

# SIMD is chosen at build time. -march=native uses everything the build machine's CPU has (AVX-512 on a Zen 5), and the
# binary then stops with an illegal instruction on an older CPU; programs check this at start (src/cpu_check.h) and say
# so. A binary meant to be copied to other machines (a static build, or a cross-compile) defaults to AVX2 and FMA only.
option(PNAM_STATIC "Link the runtime libraries into the binaries, for distribution (Linux, Windows)" OFF)
if(PNAM_STATIC OR CMAKE_CROSSCOMPILING)
  set(PNAM_NATIVE_DEFAULT OFF)
else()
  set(PNAM_NATIVE_DEFAULT ON)
endif()
option(PNAM_NATIVE "Tune for the build machine (-march/-mcpu=native); the default is off for a static or cross build" ${PNAM_NATIVE_DEFAULT})
option(PNAM_AVX512 "x86-64: use 16-wide AVX-512 kernels" OFF)
option(PNAM_GPU "Build the Vulkan training tier (--device vulkan)" OFF)
if(PNAM_STATIC AND NOT APPLE)
  add_link_options(-static)
endif()

set(SIMD_FLAGS "")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64" OR CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
  if(PNAM_NATIVE AND NOT CMAKE_OSX_ARCHITECTURES)
    set(SIMD_FLAGS -march=native)
  else()
    set(SIMD_FLAGS -mavx2 -mfma)
  endif()
  if(PNAM_AVX512)
    list(APPEND SIMD_FLAGS -mavx512f -DPNAM_AVX512)
  endif()
elseif(PNAM_NATIVE)
  set(SIMD_FLAGS -mcpu=native)
endif()

if(SIMD_FLAGS)
  string(REPLACE ";" " " PNAM_SIMD_TEXT "${SIMD_FLAGS}")
  message(STATUS "SIMD flags: ${PNAM_SIMD_TEXT}")
endif()

find_package(Threads REQUIRED)

add_library(pffft STATIC third_party/pffft/pffft.c)
target_include_directories(pffft SYSTEM PUBLIC third_party/pffft)
target_compile_options(pffft PRIVATE ${SIMD_FLAGS} -O3 -ffast-math)
if(UNIX)
  target_link_libraries(pffft PUBLIC m)
endif()

add_library(pnam STATIC
  src/align.cpp src/audio_io.cpp src/checkpoint.cpp src/dataset.cpp src/engine.cpp src/export.cpp src/init.cpp src/json.cpp
  src/guard.cpp src/loss.cpp src/mapped_file.cpp src/model.cpp src/optim.cpp src/options.cpp src/report.cpp src/rng.cpp
  src/scan.cpp src/schedule.cpp src/spectral.cpp src/trainer.cpp)
target_include_directories(pnam PUBLIC src)
target_compile_options(pnam PUBLIC ${SIMD_FLAGS} PRIVATE -Wall -Wextra -Wno-unknown-pragmas -Wno-psabi)
# only the numeric kernels use -ffast-math; the rest keeps IEEE NaN/Inf checks
set_source_files_properties(src/model.cpp src/loss.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffast-math")
target_link_libraries(pnam PUBLIC pffft Threads::Threads)
if(PNAM_GPU)
  find_package(Vulkan REQUIRED)
  target_sources(pnam PRIVATE src/gpu_tier.cpp)
  target_compile_definitions(pnam PUBLIC PNAM_WITH_GPU=1 PNAM_GPU_SHADER_DIR="${CMAKE_CURRENT_SOURCE_DIR}/src/gpu_shaders")
  target_link_libraries(pnam PUBLIC Vulkan::Vulkan)
endif()

add_custom_target(pnam-version
  BYPRODUCTS ${CMAKE_CURRENT_BINARY_DIR}/generated/pnam_version.h
  COMMAND ${CMAKE_COMMAND} -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR} -DVERSION=${PROJECT_VERSION}
          -DOUT=${CMAKE_CURRENT_BINARY_DIR}/generated/pnam_version.h -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/version.cmake
  VERBATIM)
add_executable(pnam-train src/main.cpp)
add_executable(pnam-render tools/render.cpp)
foreach(exe pnam-train pnam-render)
  target_link_libraries(${exe} PRIVATE pnam)
  target_include_directories(${exe} PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
  add_dependencies(${exe} pnam-version)
endforeach()
add_executable(pnam-toy-dataset tools/toy_dataset.cpp)
target_link_libraries(pnam-toy-dataset PRIVATE pnam)

include(CTest)
if(BUILD_TESTING)
  add_executable(pnam-tests tests/tests.cpp)
  target_link_libraries(pnam-tests PRIVATE pnam)
  foreach(group model loss init rng features reports feature_runs optim schedule plateau sampling export runs resume options align guard bestgate scan)
    add_test(NAME ${group} COMMAND pnam-tests ${group} ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures
             $<TARGET_FILE:pnam-toy-dataset> ${CMAKE_CURRENT_BINARY_DIR}/test_work_${group})
  endforeach()
  # The other kernel layout (planar on ARM, interleaved on x86) is built into its own test binary and must give the
  # same results against the PyTorch fixtures, including training and resume.
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64" OR CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
    set(PNAM_ALT_PLANAR 0)
  else()
    set(PNAM_ALT_PLANAR 1)
  endif()
  add_executable(pnam-tests-alt tests/tests.cpp src/model.cpp)
  target_compile_definitions(pnam-tests-alt PRIVATE PNAM_PLANAR=${PNAM_ALT_PLANAR})
  target_compile_options(pnam-tests-alt PRIVATE ${SIMD_FLAGS} -Wno-unknown-pragmas -Wno-psabi)
  set_source_files_properties(src/model.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffast-math")
  target_link_libraries(pnam-tests-alt PRIVATE pnam)
  foreach(group model runs resume feature_runs)
    add_test(NAME alt_${group} COMMAND pnam-tests-alt ${group} ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures
             $<TARGET_FILE:pnam-toy-dataset> ${CMAKE_CURRENT_BINARY_DIR}/test_work_alt_${group})
  endforeach()
  add_test(NAME end_to_end
           COMMAND ${CMAKE_COMMAND} -DTRAIN=$<TARGET_FILE:pnam-train> -DTOY=$<TARGET_FILE:pnam-toy-dataset>
                   -DRENDER=$<TARGET_FILE:pnam-render> -DWORK=${CMAKE_CURRENT_BINARY_DIR}/test_work_e2e
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/end_to_end.cmake)
endif()
