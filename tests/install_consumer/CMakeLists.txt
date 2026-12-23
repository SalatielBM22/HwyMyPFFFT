# A user of the installed package: nothing here points at the source tree.
# Built by scripts/check_install.py.
cmake_minimum_required(VERSION 3.22)
# A C program links a C++ library, so both languages are enabled.
project(hwymypffft_install_consumer LANGUAGES C CXX)

find_package(HwyMyPFFFT 0.1 CONFIG REQUIRED)

add_executable(consumer_cpp main.cpp)
target_link_libraries(consumer_cpp PRIVATE HwyMyPFFFT::hwymypffft)

add_executable(consumer_c main.c)
target_link_libraries(consumer_c PRIVATE HwyMyPFFFT::hwymypffft)
