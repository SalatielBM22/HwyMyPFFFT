cmake_minimum_required(VERSION 3.22)

project(HwyMyPFFFT
  VERSION 0.1.0
  DESCRIPTION "Direct C++20 port of marton78/pffft powered by Google Highway SIMD"
  LANGUAGES C CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(HWYMYPFFFT_STATIC_DISPATCH "Compile Highway with HWY_COMPILE_ONLY_STATIC" OFF)
option(HWYMYPFFFT_BUILD_TESTS "Build unit and parity tests against upstream marton78/pffft" ON)
option(HWYMYPFFFT_BUILD_BENCHMARKS "Build single-process interleaved benchmarks" ON)
option(HWYMYPFFFT_BUILD_C_API "Build thin extern \"C\" ABI wrapper" ON)
option(HWYMYPFFFT_ENABLE_SANITIZERS "Enable ASan + UBSan on GCC/Clang" OFF)

include(FetchContent)

# Pin Google Highway release tag
set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
  highway
  GIT_REPOSITORY https://github.com/google/highway.git
  GIT_TAG 1.4.0
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(highway)

# Core HwyMyPFFFT library
add_library(hwymypffft STATIC
  src/pffft_hwy.cpp
)
add_library(HwyMyPFFFT::hwymypffft ALIAS hwymypffft)

target_include_directories(hwymypffft
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(hwymypffft
  PUBLIC
    hwy
)

if(HWYMYPFFFT_STATIC_DISPATCH)
  target_compile_definitions(hwymypffft PUBLIC HWY_COMPILE_ONLY_STATIC)
endif()

if(HWYMYPFFFT_BUILD_C_API)
  target_compile_definitions(hwymypffft PUBLIC HWYMYPFFFT_HAS_C_API=1)
endif()

function(hwymypffft_apply_compile_options target_name)
  if(MSVC)
    target_compile_options(${target_name} PRIVATE /W4)
  else()
    # Never enable -ffast-math globally (preserves IEEE 754 semantics and avoids crtfastmath.o)
    target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
    if(HWYMYPFFFT_ENABLE_SANITIZERS)
      target_compile_options(${target_name} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
      target_link_options(${target_name} PRIVATE -fsanitize=address,undefined)
    endif()
  endif()
endfunction()

hwymypffft_apply_compile_options(hwymypffft)

# Upstream marton78/pffft reference oracle (tests & benchmarks only)
if(HWYMYPFFFT_BUILD_TESTS OR HWYMYPFFFT_BUILD_BENCHMARKS)
  set(PFFFT_USE_SIMD ON CACHE BOOL "" FORCE)
  set(PFFFT_USE_TYPE_FLOAT ON CACHE BOOL "" FORCE)
  set(PFFFT_USE_TYPE_DOUBLE ON CACHE BOOL "" FORCE)
  set(PFFFT_ENABLE_BENCHMARKS OFF CACHE BOOL "" FORCE)
  set(PFFFT_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(PFFFT_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)

  FetchContent_Declare(
    pffft_upstream
    GIT_REPOSITORY https://github.com/marton78/pffft.git
    GIT_TAG 4d219e1fa29609b74b6026aa41b902b91d67db1c
    GIT_SHALLOW FALSE
  )
  FetchContent_MakeAvailable(pffft_upstream)
endif()

if(HWYMYPFFFT_BUILD_TESTS)
  enable_testing()
  add_executable(hwymypffft_tests
    tests/test_smoke.cpp
  )
  target_link_libraries(hwymypffft_tests
    PRIVATE
      HwyMyPFFFT::hwymypffft
      PFFFT
  )
  hwymypffft_apply_compile_options(hwymypffft_tests)
  add_test(NAME hwymypffft_smoke COMMAND hwymypffft_tests)
endif()

if(HWYMYPFFFT_BUILD_BENCHMARKS)
  add_executable(hwymypffft_bench
    bench/bench_fft.cpp
  )
  target_link_libraries(hwymypffft_bench
    PRIVATE
      HwyMyPFFFT::hwymypffft
      PFFFT
  )
  hwymypffft_apply_compile_options(hwymypffft_bench)
endif()
