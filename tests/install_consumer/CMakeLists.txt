# A user of the installed package: nothing here points at the source tree.
# Built by scripts/check_install.py.
cmake_minimum_required(VERSION 3.22)
# A C program links a C++ library, so both languages are enabled.
project(hwymypffft_install_consumer LANGUAGES C CXX)

find_package(HwyMyPFFFT 0.1 CONFIG REQUIRED)

add_executable(consumer_cpp main.cpp)
target_link_libraries(consumer_cpp PRIVATE HwyMyPFFFT::hwymypffft)

add_executable(consumer_core main.cpp)
target_link_libraries(consumer_core PRIVATE HwyMyPFFFT::core)

option(CONSUMER_C "Also build the C consumer (needs the C wrapper)" ON)
if(CONSUMER_C)
  add_executable(consumer_c main.c)
  target_link_libraries(consumer_c PRIVATE HwyMyPFFFT::hwymypffft)
endif()

option(CONSUMER_PFFFT "Also build the pffft.h consumer (needs HwyMyPFFFT::pffft)" ON)
if(CONSUMER_PFFFT)
  add_executable(consumer_pffft pffft.c)
  target_link_libraries(consumer_pffft PRIVATE HwyMyPFFFT::pffft)
  if(NOT MSVC)
    target_link_libraries(consumer_pffft PRIVATE m)
  endif()
  add_executable(consumer_pffft_cpp pffft.cpp)
  target_link_libraries(consumer_pffft_cpp PRIVATE HwyMyPFFFT::pffft)
  set_target_properties(consumer_pffft_cpp PROPERTIES CXX_STANDARD 14 CXX_EXTENSIONS OFF)
endif()

option(CONSUMER_PFFASTCONV "Also build the PFFASTCONV consumer (needs HwyMyPFFFT::pffastconv)" ON)
if(CONSUMER_PFFASTCONV)
  add_executable(consumer_pffastconv pffastconv.c)
  target_link_libraries(consumer_pffastconv PRIVATE HwyMyPFFFT::pffastconv)
  if(NOT MSVC)
    target_link_libraries(consumer_pffastconv PRIVATE m)
  endif()
endif()

option(CONSUMER_EXT "Also build the ext consumer (needs HwyMyPFFFT::ext)" OFF)
if(CONSUMER_EXT)
  add_executable(consumer_ext ext.cpp)
  target_link_libraries(consumer_ext PRIVATE HwyMyPFFFT::ext)
endif()

# A plugin or a language binding links the static library into a shared one.
add_library(consumer_shared SHARED main.cpp)
target_link_libraries(consumer_shared PRIVATE HwyMyPFFFT::hwymypffft)
