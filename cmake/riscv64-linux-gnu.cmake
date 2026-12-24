# Cross build for RISC-V with the vector extension, run under QEMU. CI uses it:
#   cmake -S . -B build-rv -DCMAKE_TOOLCHAIN_FILE=cmake/riscv64-linux-gnu.cmake
# Needs clang, g++-riscv64-linux-gnu and qemu-user.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR riscv64)

set(CMAKE_C_COMPILER clang)
set(CMAKE_CXX_COMPILER clang++)
set(CMAKE_C_COMPILER_TARGET riscv64-linux-gnu)
set(CMAKE_CXX_COMPILER_TARGET riscv64-linux-gnu)
set(CMAKE_C_FLAGS_INIT "-march=rv64gcv")
set(CMAKE_CXX_FLAGS_INIT "-march=rv64gcv")
# Static, so that QEMU needs no RISC-V system root to run a test.
set(CMAKE_EXE_LINKER_FLAGS_INIT "-static")

# -cpu max: the cross libc of newer distributions is built for the RVA23
# profile, whose extensions the plain rv64 model leaves out.
set(HWYMYPFFFT_QEMU_VLEN 128 CACHE STRING "Vector length in bits that QEMU emulates")
find_program(HWYMYPFFFT_QEMU NAMES qemu-riscv64 qemu-riscv64-static REQUIRED)
set(CMAKE_CROSSCOMPILING_EMULATOR
    "${HWYMYPFFFT_QEMU};-cpu;max,vlen=${HWYMYPFFFT_QEMU_VLEN}")
