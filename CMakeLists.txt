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
option(HWYMYPFFFT_BUILD_PFFFT_COMPAT "Build HwyMyPFFFT::pffft, the pffft.h API" ON)
option(HWYMYPFFFT_BUILD_PFFASTCONV "Build HwyMyPFFFT::pffastconv (needs the pffft.h API)" ON)
option(HWYMYPFFFT_BUILD_EXT "Build optional HwyMyPFFFT::ext (ND, DCT/DST I-IV, Hartley, long double via pocketfft)" OFF)
option(HWYMYPFFFT_ENABLE_SVE "Also build the SVE2_128, SVE2 and SVE targets on ARM64" OFF)
option(HWYMYPFFFT_ENABLE_SANITIZERS "Enable ASan + UBSan on GCC/Clang" OFF)
option(HWYMYPFFFT_INSTALL "Install the library, its CMake package and Highway"
  ${PROJECT_IS_TOP_LEVEL})

include(GNUInstallDirs)
include(FetchContent)

# Pin Google Highway release tag
set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
# The exported target links hwy, so installing this library installs Highway.
# Without that, a parent project or -D keeps its own choice.
if(HWYMYPFFFT_INSTALL)
  set(HWY_ENABLE_INSTALL ON CACHE BOOL "" FORCE)
else()
  set(HWY_ENABLE_INSTALL OFF CACHE BOOL "")
endif()
set(HWYMYPFFFT_HIGHWAY_VERSION 1.4.0)

FetchContent_Declare(
  highway
  GIT_REPOSITORY https://github.com/google/highway.git
  GIT_TAG ${HWYMYPFFFT_HIGHWAY_VERSION}
  GIT_SHALLOW TRUE
)
# Highway writes CMAKE_PROJECT_VERSION, which is this project's, into libhwy.pc.
set(_project_version ${CMAKE_PROJECT_VERSION})
set(CMAKE_PROJECT_VERSION ${HWYMYPFFFT_HIGHWAY_VERSION})
FetchContent_MakeAvailable(highway)
set(CMAKE_PROJECT_VERSION ${_project_version})

# Treat third-party Highway headers as SYSTEM so -Wpedantic stays strict on HwyMyPFFFT only
get_target_property(_hwy_inc hwy INTERFACE_INCLUDE_DIRECTORIES)
if(_hwy_inc)
  set_target_properties(hwy PROPERTIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${_hwy_inc}")
endif()

# Core HwyMyPFFFT library: strictly real-time (noexcept, zero-alloc execution,
# zero mutex, zero std::complex, Highway SIMD only).
add_library(hwymypffft_core STATIC
  src/pffft_hwy.cpp
  src/bluestein.cpp
)
add_library(HwyMyPFFFT::core ALIAS hwymypffft_core)
# So that a shared library (a plugin, a language binding) can link it.
set_target_properties(hwymypffft_core PROPERTIES
  EXPORT_NAME core
  POSITION_INDEPENDENT_CODE ON
)

target_include_directories(hwymypffft_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(hwymypffft_core
  PUBLIC
    hwy
)

# The public headers need C++20, whatever the consumer's default standard is.
target_compile_features(hwymypffft_core PUBLIC cxx_std_20)

if(HWYMYPFFFT_STATIC_DISPATCH)
  target_compile_definitions(hwymypffft_core PUBLIC HWY_COMPILE_ONLY_STATIC)
endif()

if(HWYMYPFFFT_ENABLE_SVE)
  target_compile_definitions(hwymypffft_core PUBLIC HWYMYPFFFT_ENABLE_SVE=1)
endif()

if(HWYMYPFFFT_BUILD_C_API)
  target_sources(hwymypffft_core PRIVATE src/c_api.cpp)
  target_compile_definitions(hwymypffft_core PUBLIC HWYMYPFFFT_HAS_C_API=1)
endif()

# Backward-compatible umbrella alias forwarding solely to HwyMyPFFFT::core.
add_library(hwymypffft INTERFACE)
add_library(HwyMyPFFFT::hwymypffft ALIAS hwymypffft)
target_link_libraries(hwymypffft INTERFACE hwymypffft_core)

function(hwymypffft_apply_compile_options target_name)
  if(MSVC)
    target_compile_options(${target_name} PRIVATE /W4)
  else()
    # Never enable -ffast-math globally (preserves IEEE 754 semantics and avoids crtfastmath.o)
    target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
    if(HWYMYPFFFT_ENABLE_SANITIZERS)
      target_compile_options(${target_name} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
      # PUBLIC: whoever links the static library needs the sanitizer runtime too.
      target_link_options(${target_name} PUBLIC -fsanitize=address,undefined)
    endif()
  endif()
endfunction()

hwymypffft_apply_compile_options(hwymypffft_core)

# Optional decoupled extension library (ND, DCT/DST I-IV, Hartley, long double)
# backed privately by vendored mreineck/pocketfft (2b80f5e8, BSD-3-Clause).
# Never linked by hwymypffft_core.
if(HWYMYPFFFT_BUILD_EXT)
  add_library(hwymypffft_ext STATIC
    src/ext/ext_f32_f64.cpp
    src/ext/ext_long_double.cpp
  )
  add_library(HwyMyPFFFT::ext ALIAS hwymypffft_ext)
  set_target_properties(hwymypffft_ext PROPERTIES
    EXPORT_NAME ext
    POSITION_INDEPENDENT_CODE ON
  )
  target_include_directories(hwymypffft_ext
    PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_include_directories(hwymypffft_ext SYSTEM PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/pocketfft
  )
  target_link_libraries(hwymypffft_ext PUBLIC hwymypffft_core)
  target_compile_features(hwymypffft_ext PUBLIC cxx_std_20)
  hwymypffft_apply_compile_options(hwymypffft_ext)
endif()

# Upstream's own API (pffft.h, pffft_double.h, pffft.hpp) over Plan<T>. It has
# upstream's symbol names, so a binary links this or upstream PFFFT, not both.
if(HWYMYPFFFT_BUILD_PFFFT_COMPAT)
  add_library(hwymypffft_pffft STATIC
    compat/src/pffft.cpp
    compat/src/pffft_double.cpp
    compat/src/pffft_types.cpp
  )
  add_library(HwyMyPFFFT::pffft ALIAS hwymypffft_pffft)
  set_target_properties(hwymypffft_pffft PROPERTIES
    EXPORT_NAME pffft
    POSITION_INDEPENDENT_CODE ON
  )
  target_include_directories(hwymypffft_pffft PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/compat/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/hwymypffft/compat>
  )
  target_include_directories(hwymypffft_pffft PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_definitions(hwymypffft_pffft PUBLIC PFFFT_STATIC_DEFINE)
  # PRIVATE: a program written for PFFFT keeps its own language standard and
  # include path. It still links the library and what that one needs.
  target_link_libraries(hwymypffft_pffft PRIVATE hwymypffft)
  hwymypffft_apply_compile_options(hwymypffft_pffft)
endif()

# Upstream's fast convolution. Its source uses nothing but pffft.h, so it is
# built as it is.
if(HWYMYPFFFT_BUILD_PFFFT_COMPAT AND HWYMYPFFFT_BUILD_PFFASTCONV)
  add_library(hwymypffft_pffastconv STATIC compat/upstream/pffastconv.c)
  add_library(HwyMyPFFFT::pffastconv ALIAS hwymypffft_pffastconv)
  set_target_properties(hwymypffft_pffastconv PROPERTIES
    C_STANDARD 99
    EXPORT_NAME pffastconv
    POSITION_INDEPENDENT_CODE ON
  )
  target_include_directories(hwymypffft_pffastconv PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/compat/include/pffft)
  target_compile_definitions(hwymypffft_pffastconv PUBLIC PFFASTCONV_STATIC_DEFINE)
  target_link_libraries(hwymypffft_pffastconv PUBLIC hwymypffft_pffft)
  if(HWYMYPFFFT_ENABLE_SANITIZERS AND NOT MSVC)
    target_compile_options(hwymypffft_pffastconv PRIVATE
      -fsanitize=address,undefined -fno-omit-frame-pointer)
  endif()
endif()

# Upstream marton78/pffft reference oracle (tests & benchmarks only)
if(HWYMYPFFFT_BUILD_TESTS OR HWYMYPFFFT_BUILD_BENCHMARKS)
  set(PFFFT_USE_SIMD ON CACHE BOOL "" FORCE)
  set(PFFFT_USE_TYPE_FLOAT ON CACHE BOOL "" FORCE)
  set(PFFFT_USE_TYPE_DOUBLE ON CACHE BOOL "" FORCE)
  set(PFFFT_ENABLE_BENCHMARKS OFF CACHE BOOL "" FORCE)
  set(PFFFT_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(PFFFT_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
  # The oracle is never part of what this project installs. A parent project
  # keeps its own choice about its own copy.
  foreach(_option INSTALL_PFFFT INSTALL_PFDSP INSTALL_PFFASTCONV)
    if(PROJECT_IS_TOP_LEVEL)
      set(${_option} OFF CACHE BOOL "" FORCE)
    else()
      set(${_option} OFF CACHE BOOL "")
    endif()
  endforeach()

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

  add_executable(hwymypffft_parity
    tests/test_parity.cpp
  )
  target_link_libraries(hwymypffft_parity
    PRIVATE
      HwyMyPFFFT::hwymypffft
      PFFFT
  )
  hwymypffft_apply_compile_options(hwymypffft_parity)
  add_test(NAME hwymypffft_parity COMMAND hwymypffft_parity)

  add_executable(hwymypffft_ergun
    tests/test_ergun.cpp
  )
  target_link_libraries(hwymypffft_ergun
    PRIVATE
      HwyMyPFFFT::hwymypffft
  )
  hwymypffft_apply_compile_options(hwymypffft_ergun)
  add_test(NAME hwymypffft_ergun COMMAND hwymypffft_ergun)

  if(HWYMYPFFFT_BUILD_C_API)
    add_executable(hwymypffft_c_api
      tests/test_c_api.c
    )
    target_link_libraries(hwymypffft_c_api
      PRIVATE
        HwyMyPFFFT::hwymypffft
    )
    hwymypffft_apply_compile_options(hwymypffft_c_api)
    add_test(NAME hwymypffft_c_api COMMAND hwymypffft_c_api)
  endif()

  add_executable(hwymypffft_contract_rt
    tests/test_contract_rt.cpp
  )
  target_link_libraries(hwymypffft_contract_rt
    PRIVATE
      HwyMyPFFFT::hwymypffft
  )
  hwymypffft_apply_compile_options(hwymypffft_contract_rt)
  add_test(NAME hwymypffft_contract_rt COMMAND hwymypffft_contract_rt)

  add_executable(hwymypffft_dispatch_policy
    tests/test_dispatch_policy.cpp
  )
  target_link_libraries(hwymypffft_dispatch_policy
    PRIVATE
      HwyMyPFFFT::hwymypffft
  )
  target_include_directories(hwymypffft_dispatch_policy
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
  )
  hwymypffft_apply_compile_options(hwymypffft_dispatch_policy)
  add_test(NAME hwymypffft_dispatch_policy COMMAND hwymypffft_dispatch_policy)

  add_executable(hwymypffft_widths
    tests/test_widths.cpp
  )
  target_include_directories(hwymypffft_widths
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_link_libraries(hwymypffft_widths
    PRIVATE
      HwyMyPFFFT::hwymypffft
      PFFFT
  )
  hwymypffft_apply_compile_options(hwymypffft_widths)
  add_test(NAME hwymypffft_widths COMMAND hwymypffft_widths)

  add_executable(hwymypffft_split tests/test_split.cpp)
  target_include_directories(hwymypffft_split PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(hwymypffft_split PRIVATE HwyMyPFFFT::hwymypffft PFFFT)
  hwymypffft_apply_compile_options(hwymypffft_split)
  add_test(NAME hwymypffft_split COMMAND hwymypffft_split)

  find_package(Threads REQUIRED)
  add_executable(hwymypffft_zero_phase
    tests/test_zero_phase.cpp
  )
  target_link_libraries(hwymypffft_zero_phase
    PRIVATE
      HwyMyPFFFT::hwymypffft
  )
  hwymypffft_apply_compile_options(hwymypffft_zero_phase)
  add_test(NAME hwymypffft_zero_phase COMMAND hwymypffft_zero_phase)

  if(HWYMYPFFFT_BUILD_PFFFT_COMPAT)
    # Upstream's own tests, unchanged, against this library instead of PFFFT.
    foreach(_precision FLOAT DOUBLE)
      string(TOLOWER ${_precision} _name)
      add_executable(hwymypffft_upstream_${_name}
        ${pffft_upstream_SOURCE_DIR}/tests/test_pffft.c
        tests/pffft/upstream_validate.c
      )
      target_compile_definitions(hwymypffft_upstream_${_name}
        PRIVATE PFFFT_ENABLE_${_precision} _USE_MATH_DEFINES)
      target_link_libraries(hwymypffft_upstream_${_name} PRIVATE HwyMyPFFFT::pffft)
      if(NOT MSVC)
        target_link_libraries(hwymypffft_upstream_${_name} PRIVATE m)
      endif()
      add_test(NAME hwymypffft_upstream_${_name} COMMAND hwymypffft_upstream_${_name})
    endforeach()

    add_executable(hwymypffft_upstream_cpp ${pffft_upstream_SOURCE_DIR}/tests/test_pffft.cpp)
    target_compile_definitions(hwymypffft_upstream_cpp
      PRIVATE PFFFT_ENABLE_FLOAT PFFFT_ENABLE_DOUBLE _USE_MATH_DEFINES)
    target_link_libraries(hwymypffft_upstream_cpp PRIVATE HwyMyPFFFT::pffft)
    add_test(NAME hwymypffft_upstream_cpp COMMAND hwymypffft_upstream_cpp)

    if(HWYMYPFFFT_BUILD_PFFASTCONV)
      add_executable(hwymypffft_upstream_fastconv
        ${pffft_upstream_SOURCE_DIR}/tests/test_pffastconv.c
        tests/pffft/upstream_validate.c)
      target_compile_definitions(hwymypffft_upstream_fastconv PRIVATE PFFFT_ENABLE_FLOAT)
      add_executable(hwymypffft_upstream_fastconv_direct
        ${pffft_upstream_SOURCE_DIR}/tests/test_pffastconv_direct.c)
      foreach(_test hwymypffft_upstream_fastconv hwymypffft_upstream_fastconv_direct)
        target_compile_definitions(${_test} PRIVATE _USE_MATH_DEFINES)
        target_link_libraries(${_test} PRIVATE HwyMyPFFFT::pffastconv)
        if(NOT MSVC)
          target_link_libraries(${_test} PRIVATE m)
        endif()
      endforeach()
      # Upstream's quick run, without the timings: 124 to 144 taps.
      add_test(NAME hwymypffft_upstream_fastconv
        COMMAND hwymypffft_upstream_fastconv --no-bench --quick)
      add_test(NAME hwymypffft_upstream_fastconv_sym
        COMMAND hwymypffft_upstream_fastconv --no-bench --quick --sym)
      add_test(NAME hwymypffft_upstream_fastconv_direct
        COMMAND hwymypffft_upstream_fastconv_direct)

      add_executable(hwymypffft_pffastconv_modes tests/test_pffastconv_modes.c)
      target_link_libraries(hwymypffft_pffastconv_modes PRIVATE HwyMyPFFFT::pffastconv)
      if(NOT MSVC)
        target_link_libraries(hwymypffft_pffastconv_modes PRIVATE m)
      endif()
      hwymypffft_apply_compile_options(hwymypffft_pffastconv_modes)
      add_test(NAME hwymypffft_pffastconv_modes COMMAND hwymypffft_pffastconv_modes)
    endif()

    add_executable(hwymypffft_pffft_compat
      tests/test_pffft_compat.cpp tests/pffft/bad_enum.c)
    target_link_libraries(hwymypffft_pffft_compat
      PRIVATE HwyMyPFFFT::pffft HwyMyPFFFT::hwymypffft Threads::Threads)
    hwymypffft_apply_compile_options(hwymypffft_pffft_compat)
    add_test(NAME hwymypffft_pffft_compat COMMAND hwymypffft_pffft_compat)
  endif()

  add_executable(hwymypffft_threads
    tests/test_threads.cpp
  )
  target_link_libraries(hwymypffft_threads
    PRIVATE
      HwyMyPFFFT::hwymypffft
      Threads::Threads
  )
  hwymypffft_apply_compile_options(hwymypffft_threads)
  add_test(NAME hwymypffft_threads COMMAND hwymypffft_threads)

  add_executable(hwymypffft_bluestein
    tests/test_bluestein.cpp
  )
  target_link_libraries(hwymypffft_bluestein
    PRIVATE
      HwyMyPFFFT::core
      Threads::Threads
  )
  target_include_directories(hwymypffft_bluestein
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
  )
  hwymypffft_apply_compile_options(hwymypffft_bluestein)
  add_test(NAME hwymypffft_bluestein COMMAND hwymypffft_bluestein)

  add_executable(hwymypffft_cplx_ordered
    tests/test_cplx_ordered.cpp
  )
  target_link_libraries(hwymypffft_cplx_ordered
    PRIVATE
      HwyMyPFFFT::core
  )
  hwymypffft_apply_compile_options(hwymypffft_cplx_ordered)
  add_test(NAME hwymypffft_cplx_ordered COMMAND hwymypffft_cplx_ordered)

  add_executable(hwymypffft_real_ordered_split
    tests/test_real_ordered_split.cpp
  )
  target_include_directories(hwymypffft_real_ordered_split
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_link_libraries(hwymypffft_real_ordered_split
    PRIVATE
      HwyMyPFFFT::core
  )
  hwymypffft_apply_compile_options(hwymypffft_real_ordered_split)
  add_test(NAME hwymypffft_real_ordered_split COMMAND hwymypffft_real_ordered_split)

  add_executable(hwymypffft_double4
    tests/test_double4.cpp
  )
  target_include_directories(hwymypffft_double4
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_link_libraries(hwymypffft_double4
    PRIVATE
      HwyMyPFFFT::core
      PFFFT
  )
  hwymypffft_apply_compile_options(hwymypffft_double4)
  add_test(NAME hwymypffft_double4 COMMAND hwymypffft_double4)

  if(HWYMYPFFFT_BUILD_EXT)
    add_executable(hwymypffft_ext_tests
      tests/test_ext.cpp
    )
    target_link_libraries(hwymypffft_ext_tests
      PRIVATE
        HwyMyPFFFT::ext
    )
    hwymypffft_apply_compile_options(hwymypffft_ext_tests)
    add_test(NAME hwymypffft_ext_tests COMMAND hwymypffft_ext_tests)
  endif()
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
  target_include_directories(hwymypffft_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  hwymypffft_apply_compile_options(hwymypffft_bench)

  # The test starts the benchmark from Python, so it needs a native build.
  if(HWYMYPFFFT_BUILD_TESTS AND NOT CMAKE_CROSSCOMPILING)
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
      # Every Highway target this CPU runs is timed briefly, past the SNR gate.
      add_test(NAME hwymypffft_bench_isa
        COMMAND ${Python3_EXECUTABLE} -m unittest -v test_bench_isa
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/scripts)
      set_tests_properties(hwymypffft_bench_isa PROPERTIES
        ENVIRONMENT "BENCH_BIN=$<TARGET_FILE:hwymypffft_bench>;PYTHONDONTWRITEBYTECODE=1")
    endif()
  endif()
endif()

if(HWYMYPFFFT_INSTALL)
  include(cmake/install.cmake)
endif()
