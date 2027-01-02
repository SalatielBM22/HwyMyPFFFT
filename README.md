# HwyMyPFFFT

[![CI](https://github.com/SalatielBM22/HwyMyPFFFT/actions/workflows/ci.yml/badge.svg)](https://github.com/SalatielBM22/HwyMyPFFFT/actions/workflows/ci.yml)
[![Benchmarks](https://github.com/SalatielBM22/HwyMyPFFFT/actions/workflows/bench.yml/badge.svg)](https://github.com/SalatielBM22/HwyMyPFFFT/actions/workflows/bench.yml)
[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)

A C++20 port of [PFFFT](https://github.com/marton78/pffft) with the hand-written intrinsics replaced by [Google Highway](https://github.com/google/highway). One binary holds kernels for several SIMD targets and picks one at run time: SSE2 to AVX-512 on x86-64, NEON on ARM64.

- Real and complex transforms, `float` and `double`: native Highway 5-smooth `Plan<T>` (`2^a·3^b·5^c`, multiples of 16 complex / 32 real) and arbitrary-length zero-allocation `GeneralPlan<T>` (Smooth × Prime fused-chirp and Bluestein over `Plan<T>`).
- Convolution on the unordered (SIMD-internal) spectrum layout, as in PFFFT.
- Strict real-time core (`HwyMyPFFFT::core`, alias `HwyMyPFFFT::hwymypffft`): `noexcept`, zero heap allocation during transforms, zero mutex, zero `std::complex`, and no alignment required beyond that of the scalar type.
- Optional decoupled extension target (`HwyMyPFFFT::ext`, `HWYMYPFFFT_BUILD_EXT=ON`) over vendored `third_party/pocketfft`: arbitrary-rank ND `c2c`/`r2c`/`c2r` (delegating 5-smooth `float`/`double` axes to `HwyMyPFFFT::core`), DCT/DST types I–IV, genuine/separable Hartley, and `long double`.
- C++20 API with a C wrapper, and [`pffft.h` itself](#replacing-pffft) for programs written for PFFFT.

## Speed against PFFFT

Upstream's time divided by this library's, so **above 1.00 this library is faster**. It is not faster everywhere: check the [results by size](docs/benchmarks/README.md) for the sizes and CPUs you care about.

<!-- BENCH_SYNC:START -->
| Machine | Target | float real | float complex | float convolution | double real | double complex |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| CI arm64 · Neoverse-V3 | `NEON_BF16` | 0.98 | **1.08** | **1.02** | 0.93 | **1.07** |
| CI x86-64 · Intel(R) Xeon(R) 6975P-C | `AVX3_SPR` | **1.21** | **1.30** | **1.43** | **1.10** | **1.15** |
| Cortex-A78 | `NEON` | 0.92 | 0.88 | 0.97 | 0.87 | 0.88 |
<!-- BENCH_SYNC:END -->

![Speed relative to PFFFT on the x86-64 runner, by operation and size](docs/benchmarks/ci/x86-64/speedup.png)

## Quick Start

You need CMake 3.22 or newer, a C++20 compiler and network access at configure time (`FetchContent` downloads Highway 1.4.0).

```cmake
set(HWYMYPFFFT_BUILD_TESTS OFF CACHE BOOL "")       # tests and benchmarks default to ON
set(HWYMYPFFFT_BUILD_BENCHMARKS OFF CACHE BOOL "")  # and fetch upstream PFFFT
include(FetchContent)
FetchContent_Declare(hwymypffft
  GIT_REPOSITORY https://github.com/SalatielBM22/HwyMyPFFFT.git
  GIT_TAG main)  # pin a commit SHA for reproducible builds
FetchContent_MakeAvailable(hwymypffft)
target_link_libraries(app PRIVATE HwyMyPFFFT::hwymypffft)
```

C++:

```cpp
#include <cmath>
#include <cstdio>
#include <vector>

#include "hwymypffft/hwymypffft.hpp"

int main() {
  constexpr std::size_t kN = 1024;
  hwymypffft::Plan<float> plan;  // allocates once; threads may share it
  if (hwymypffft::Plan<float>::try_create(kN, hwymypffft::TransformKind::kReal, plan) !=
      hwymypffft::Status::kOk) {
    return 1;
  }

  std::vector<float> time(kN), freq(kN), back(kN);
  for (std::size_t i = 0; i < kN; ++i) {
    time[i] = std::cos(2.0f * 3.14159265f * 8.0f * static_cast<float>(i) / kN);
  }

  // Ordered real spectrum: [DC, Nyquist, re1, im1, re2, im2, ...].
  if (plan.transform_ordered(time.data(), freq.data(), nullptr,
                             hwymypffft::Direction::kForward) != hwymypffft::Status::kOk ||
      plan.transform_ordered(freq.data(), back.data(), nullptr,
                             hwymypffft::Direction::kBackward) != hwymypffft::Status::kOk) {
    return 1;
  }

  // Transforms are unscaled: backward(forward(x)) == N * x.
  std::printf("target=%s bin8=%.1f roundtrip[0]=%.1f\n", plan.active_target_name(), freq[16],
              back[0] / kN);
  return 0;
}
```

C (see [`c_api.h`](include/hwymypffft/c_api.h)). The library itself is C++, so a C project must enable both languages: `project(app LANGUAGES C CXX)`.

```c
#include <stdio.h>

#include "hwymypffft/c_api.h"

int main(void) {
  enum { N = 256 };
  float x[N] = {1.0f}, X[N];
  hwymypffft_plan_f32* plan = hwymypffft_new_plan_f32(N, HWYMYPFFFT_REAL);
  if (!plan) return 1;
  int status = hwymypffft_transform_ordered_f32(plan, x, X, NULL, HWYMYPFFFT_FORWARD);
  printf("status=%d dc=%.1f\n", status, X[0]);
  hwymypffft_destroy_plan_f32(plan);
  return status;
}
```

## Installing

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DHWYMYPFFFT_BUILD_TESTS=OFF -DHWYMYPFFFT_BUILD_BENCHMARKS=OFF
cmake --build build -j
cmake --install build --prefix /opt/hwymypffft
```

This installs the library, its headers, the license notices and the Highway it was built against. The CMake package can be moved; Highway's `libhwy.pc` records the `CMAKE_INSTALL_PREFIX` given at configure time, so set it there if you use pkg-config. A project then uses `find_package(HwyMyPFFFT CONFIG REQUIRED)`, links `HwyMyPFFFT::core` or `HwyMyPFFFT::hwymypffft` (and optionally `HwyMyPFFFT::ext` when built with `-DHWYMYPFFFT_BUILD_EXT=ON`, or `HwyMyPFFFT::pffft`) and is configured with `-DCMAKE_PREFIX_PATH=/opt/hwymypffft`. [`tests/install_consumer`](tests/install_consumer) is a complete example.

## Using it

- **Sizes (`Plan<T>` vs `GeneralPlan<T>`).** `Plan<T>` handles native 5-smooth sizes up to 2^26 (prime factors 2, 3 and 5; multiples of 32 real, 16 complex — `is_valid_transform_size` / `next_valid_transform_size`). `GeneralPlan<T>` handles arbitrary lengths (`1 <= N <= 2^26` when padded `M <= 2^26`) via native delegation, Smooth × Prime fused-chirp, or zero-alloc Bluestein, using standard Hermitian `2·(N/2 + 1)` real spectra.
- **Optional extensions (`HwyMyPFFFT::ext`).** Enable `-DHWYMYPFFFT_BUILD_EXT=ON` and include `"hwymypffft/ext/ext.hpp"` for ND `c2c_nd`/`r2c_nd`/`c2r_nd` (hybrid `core` 5-smooth delegation + vendored `pocketfft`), `dct_nd`/`dst_nd` (types I–IV), `hartley_nd` (genuine and separable), and `long double`. `HwyMyPFFFT::core` never depends on `pocketfft`.
- **Buffers.** `N` scalars for real data, `2N` interleaved scalars for complex data.
- **Scaling.** Transforms are unscaled: backward after forward multiplies by `N`.
- **Ordered and unordered.** `transform_ordered` gives the usual bin order. `transform_unordered` skips the reordering and gives a layout that depends on the SIMD width; use it for convolution, and `reorder` to convert.
- **Convolution.** `zconvolve_accumulate` does `out += scale * A * B` and `zconvolve_no_accu` does `out = scale * A * B`, on unordered spectra from the same plan.
- **Zero-phase filters.** A linear-phase filter centred at t = 0 has a real spectrum: `zconvert_zero_phase` prepares it once and `zconvolve_zero_phase` applies it (real plans).
- **Errors.** Every call returns a `Status`; nothing throws.
- **Threads.** Threads may share a plan. Give each one its own `scratch` of `scratch_elements()` scalars. With `nullptr`, or a `scratch` that is also the input or output, the work area is on the stack up to 16 KiB; above that the plan's own buffer is used, and a second caller gets `Status::kPlanBusy`. Creating, moving or destroying a plan needs exclusive access to it.

## Replacing PFFFT

Link `HwyMyPFFFT::pffft` in place of PFFFT. `pffft/pffft.h`, `pffft/pffft_double.h` and `pffft/pffft.hpp` are upstream's headers, unchanged, and upstream's own tests of them run against this library. They install under `include/hwymypffft/compat/`, so a PFFFT in the same prefix keeps its own. Both use the same symbol names: link one or the other into a binary. The library is C++, so a CMake project written in C enables both (`LANGUAGES C CXX`).

What differs:

- Sizes above 2^26 are refused. `pffft_is_valid_size` returns 0 for them; `pffft_nearest_transform_size` returns 2^26 looking down and 0 looking up.
- There is nothing to tune: `pffft_tuning_t` is accepted and its thresholds ignored. The one SIMD variant is the Highway target, which `pffft_simd_arch()` names.
- `pffft_simd_size()` is 4, but the unordered layout follows the real vector width. Do not exchange unordered spectra with a PFFFT build; ordered ones are the same.
- Results agree with upstream's to rounding, not bit for bit.
- Buffers need no alignment.
- With `work == NULL`, arrays above 16 KiB use the setup's own buffer, and the stack only while another thread holds it. Smaller ones take 16 to 18 KiB of stack whatever `N`, where upstream takes in proportion to `N`: on a thread with a small stack, pass `work`.

## Fast convolution

`HwyMyPFFFT::pffastconv` is upstream's `PFFASTCONV`, its source unchanged, over that library: FIR filtering of a long `float` signal in FFT-sized blocks. Include `pffft/pffastconv.h` and link it; the `pffft.h` library comes with it, and so does the need for `LANGUAGES C CXX`. Upstream's two tests of it run here. `pffastconv_simd_size()` is 4, like `pffft_simd_size()`, so the block sizes it picks match an upstream build with 4-lane SIMD.

Two things its header does not say, both true of upstream's build as well:

- Arguments are not checked: `filterLen` must be at least 1. `pffastconv_new_setup` returns `NULL` above 2^25 + 1 taps (2^24 + 1 with `PFFASTCONV_CPLX_SINGLE_FFT`).
- With `PFFASTCONV_CPLX_SINGLE_FFT` the direct input and output flags are honoured, not ignored: those buffers then hold `2 * blockLen` floats.

## Build options

| CMake option | Default | Effect |
| :--- | :---: | :--- |
| `HWYMYPFFFT_STATIC_DISPATCH` | `OFF` | One target, fixed by the compiler flags. For AVX2 use `-march=x86-64-v3 -maes -mpclmul`; without the last two Highway picks SSSE3. |
| `HWYMYPFFFT_ENABLE_SVE` | `OFF` | Also allow `SVE2_128`, `SVE2` and `SVE` on ARM64; which get built depends on the compiler (Clang 21: only `SVE2_128`). Off because `SVE2_128` was slower than NEON where measured. GCC with SVE enabled in its flags keeps them regardless. |
| `HWYMYPFFFT_BUILD_C_API` | `ON` | The C wrapper. |
| `HWYMYPFFFT_BUILD_PFFFT_COMPAT` | `ON` | `HwyMyPFFFT::pffft`, the `pffft.h` API. |
| `HWYMYPFFFT_BUILD_PFFASTCONV` | `ON` | `HwyMyPFFFT::pffastconv`; needs the one above. |
| `HWYMYPFFFT_BUILD_EXT` | `OFF` | Optional `HwyMyPFFFT::ext` (ND, DCT/DST I–IV, Hartley, `long double`) over vendored `third_party/pocketfft`. |
| `HWYMYPFFFT_INSTALL` | `ON` at top level | Install rules, for the library and Highway. `OFF` when another project includes this one. |
| `HWYMYPFFFT_BUILD_TESTS`, `HWYMYPFFFT_BUILD_BENCHMARKS` | `ON` | Both also download upstream PFFFT. |
| `HWYMYPFFFT_ENABLE_SANITIZERS` | `OFF` | ASan + UBSan. |

## What it does not do

- None of upstream's `PFDSP`.
- Upstream's eight-lane complex kernels, added after the ported commit (`4d219e1`), are not ported as written. Two of their ideas are here, and on some `float` sizes the newest upstream is still faster ([known gaps](docs/ARCHITECTURE.md#known-performance-gaps)).
- RISC-V and WebAssembly are tested for correct results only, under QEMU and Node; their speed has not been measured. WebAssembly needs `-msimd128`, or Highway falls back to emulated vectors.

## Verification

```bash
cmake -S . -B build-rel -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-rel -j
ctest --test-dir build-rel --output-on-failure
```

The tests compare results with upstream PFFFT in both precisions and check the error contracts, allocation-free execution, Bluestein/Smooth×Prime parity, optional `ext` transforms and shared plans. `scripts/verify_oracle_mpmath.py` compares against a 199-bit `mpmath` reference oracle (including 53/64/113-bit `long double` via lossless C99 hex-float parsing), and `scripts/audit_asm.py` inspects the hot loops in `libhwymypffft_core.a`.

- [Architecture](docs/ARCHITECTURE.md): layout, target separation, dispatch, memory and threads
- [Benchmarks](docs/benchmarks/README.md): method and results
- [Assembly audit](docs/AUDIT.md): what is gated and what is not
- [Third-party notices](THIRD_PARTY_NOTICES.md), [Contributing](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md)

## License

BSD 3-Clause, keeping the notices of PFFFT (Julien Pommier, Márton Danóczy, Hayati Ayguen, Dario Mambro) and FFTPACK. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
