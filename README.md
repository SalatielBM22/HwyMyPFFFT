# HwyMyPFFFT

Direct **C++20** port of [`marton78/pffft`](https://github.com/marton78/pffft) (Pretty Fast FFT, commit `4d219e1fa29609b74b6026aa41b902b91d67db1c`) powered by [**Google Highway (`hwy` 1.4.0)**](https://github.com/google/highway) as its sole SIMD backend.

## Highlights

- **Single Portable SIMD Codebase:** Replaces `marton78/pffft`'s 286 KB macro-heavy `pffft_priv_impl.h`, C preprocessor precision duplication, and per-ISA intrinsics (`src/simd/*`, `src/variants/*`) with modular C++20 templates (`<= 600 LOC` per file) parameterized by `hn::CappedTag<T, N>` (native width up to 512 bits, or fewer lanes) — zero raw ISA intrinsics outside Google Highway.
- **Dynamic & Static Dispatch:** Runtime SIMD target selection via `HWY_EXPORT` / `HWY_DYNAMIC_DISPATCH` / `HWY_DYNAMIC_DISPATCH_T` by default, or compile-time static dispatch via `-DHWYMYPFFFT_STATIC_DISPATCH=ON` (`HWY_COMPILE_ONLY_STATIC`).
- **Unified `float` & `double` Support:** Complete complex and real forward/backward transforms ($N = 2^a 3^b 5^c$, $N \ge 32$), `ordered` ↔ `unordered` AoSoA reorder, and shuffle-free `zconvolve_accumulate` / `zconvolve_no_accu`.
- **128-Bit Block & VLA Safety:** Uses `hn::LoadInterleaved2`/`StoreInterleaved2`, `hn::Reverse`, and explicit 128-bit-block-aware `Transpose2x2`/`4x4`/`8x8` (`InterleaveLowerBlocks`/`InterleaveUpperBlocks`/`ConcatLowerLower`/`ConcatUpperUpper`) plus a fixed-size tile on the stack for `lanes >= 16`, with zero runtime-sized stack arrays (vectors are capped at 512 bits).
- **Width Follows $N$:** on targets wider than four lanes, a plan whose $N$ is not a multiple of $2W^2$ (real) or $W^2$ (complex) runs narrower: eight lanes on sixteen-lane targets (AVX-512 `float`) if $N$ allows, otherwise `hn::CappedTag<T, 4>`. Every valid PFFFT size (`N >= 32`) is covered.
- **Real-Time Safe & Contract-Checked:** Zero heap allocations during execution (`alloc_count == 0`), `-fno-exceptions`-friendly `Status` enum, type-tagged `UnorderedSpectrumView<T>` preventing cross-plan/cross-ISA spectrum mismatch, no alignment assumptions beyond `alignof(T)` on caller buffers (`hn::LoadU`/`StoreU`), and `+256 B` cache-line coloring of the plan's internal buffer (arrays above 16 KiB) to mitigate 4K-aliasing. **Thread-safety:** threads may share a `Plan<T>`. With a caller `scratch` buffer, transforms never touch shared memory; with `nullptr` scratch (and for in-place `reorder`) the work area is on the stack up to 16 KiB, and above that the plan's buffer serves one call at a time, the others getting `Status::kPlanBusy`. `reorder` takes no `scratch`: between threads sharing a plan, reorder above 16 KiB into an output separate from the input, which touches no shared memory.
- **Strict IEEE 754 Discipline:** Never enables `-ffast-math` globally (zero `crtfastmath.o` linkage); all twiddles (pass, finalize, real edge-block, and wide VLA tile tables) are pre-computed in `double` during `Plan<T>::try_create` using 64-bit integer quadrant+octant reduction with exact $0, \pm 1, \pm 1/\sqrt{2}$ anchors (Schatzman 1996) — zero runtime `cos`/`sin` calls in hot paths.

## Quick Start

**Requirements:** CMake >= 3.22, a C++20 compiler (CI uses Clang), and network access at configure time (`FetchContent` downloads Highway 1.4.0).

As a subproject (the target requires C++20 and passes that on to yours):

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

C (see [`c_api.h`](include/hwymypffft/c_api.h); `reorder` and `zconvolve_no_accu` are not exposed yet). The library itself is C++, so a C project must enable both languages: `project(app LANGUAGES C CXX)`.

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

## Supported ISA Matrix

| ISA / Highway Target | `float` Lanes | `double` Lanes | Small-$N$ Fallback | Verification Status |
| :--- | :---: | :---: | :---: | :--- |
| **ARM NEON / NEON_WITHOUT_AES** | 4 | 2 | N/A (`W <= 4`) | `CI_TESTED` on Neoverse-N2 and V3 ([benchmarks](docs/BENCHMARKS.md) with numerical gate); `HOST_TESTED` on Cortex-A78/A55 (Dynamic + Static + ASan/UBSan) |
| **ARM NEON_BF16** | 4 | 2 | N/A (`W <= 4`) | `CI_TESTED` on Neoverse-N2 and V3 (tests and benchmarks); also the default on SVE2 cores with 128-bit vectors |
| **x86-64 AVX2+FMA** | 8 | 4 | `CappedTag<T, 4>` for `float` | `CI_TESTED` (dynamic and static dispatch; benchmarks; asm audit with a [stack budget](docs/AUDIT.md)) |
| **x86-64 SSE2 / SSSE3 / SSE4** | 4 | 2 | N/A | `CI_TESTED` (benchmarks with numerical gate, `N = 64 … 1048576`; not audited) |
| **x86-64 AVX-512** | 16 | 8 | `float`: `CappedTag<T, 8>`, then `<T, 4>`; `double`: `<T, 4>` | `MANUAL` (tests and benchmark gate on an Intel Xeon, 2026-12-23; in CI only when the runner CPU has it; audit not clean) |
| **ARM SVE_256** | 8 | 4 | `CappedTag<T, 4>` for `float` | `MANUAL` (tests under QEMU, 2026-12-23) |
| **ARM SVE2_128 / SVE2 / SVE** | 4 or VLA | 2 or VLA | as above by width | Off by default (`-DHWYMYPFFFT_ENABLE_SVE=ON`); `SVE2_128` kernels took 12–14% longer than `NEON` |
| **RISC-V RVV** | VLA | VLA | by width, as above | `CROSS_ARCH_PORTABLE` (zero VLA stack arrays; vectors capped at 512 bits) |
| **SCALAR** | 1 | 1 | N/A | `CI_TESTED` (full test suite with `HWY_COMPILE_ONLY_SCALAR`) |
| **WASM SIMD128 / EMU128** | 4 | 2 | N/A | `MULTI_WIDTH_VERIFIED` (`W = 1, 2, 4` verified via `hwymypffft_widths`) |

## Modular Architecture (Anti-God-File)

| Upstream (`marton78/pffft`) | HwyMyPFFFT | LOC | Responsibility |
| :--- | :--- | :---: | :--- |
| `include/pffft/*.h`, `pffft.hpp` | `include/hwymypffft/{error,spectrum,plan,hwymypffft}.hpp`, `c_api.h` | 327 | Public C++20 contract, `UnorderedSpectrumView<T>`, thin C ABI |
| `src/pffft_common.c` | `src/plan_setup.hpp` | 310 | $2^a 3^b 5^c$ factorization, Schatzman octant-reduced twiddles, pass geometry |
| `src/simd/*` | `src/kernels/simd_ops-inl.hpp` | 306 | Complex FMA (`MulAdd`/`NegMulAdd`), `VLoad`/`VStore`, 128-bit-safe `Transpose2x2/4x4/8x8` |
| `src/pffft_priv_impl.h` (`passf*`/`passb*`) | `src/kernels/radices_cplx-inl.hpp` | 581 | Complex radix-2, 3, 4, 5, 6, 8 forward/backward passes |
| `src/pffft_priv_impl.h` (`radf*`/`radb*`) | `src/kernels/radices_real_{fwd,bwd}-inl.hpp`, `radices_real-inl.hpp` | 528 / 578 / 145 | Native real forward & backward radix-2, 3, 4, 5, 6, 8 passes |
| `src/pffft_priv_impl.h` (finalize/preprocess) | `src/kernels/finalize_{cplx,real}-inl.hpp`, `finalize-inl.hpp` | 379 / 382 / 16 | 2D Cooley-Tukey combine/split (`W = 1, 2, 4, 8` + VLA tile) |
| `src/pffft_priv_impl.h` (`pffft_zreorder`) | `src/kernels/reorder-inl.hpp` | 169 | Generalized `ordered` ↔ `unordered` permutation via `Load/StoreInterleaved2` + `Reverse` |
| `src/pffft_priv_impl.h` (`zconvolve_*`) | `src/kernels/convolve-inl.hpp` | 140 | Shuffle-free AoSoA `zconvolve_accumulate` & `zconvolve_no_accu` with real DC/Nyquist fixup |
| `src/pffft_dispatch.*`, `src/variants/*` | `src/pffft_hwy-inl.hpp`, `src/pffft_hwy.cpp`, `src/c_api.cpp`, `src/{width,target}_policy.hpp` | 346 / 450 / 176 / 29 / 15 | `foreach_target.h`, `HWY_EXPORT_T`, `Plan<T>`, 4K-coloring, C ABI wrapper, width rule and ARM64 target list |

## Build & Verification

### 1. Release Build (Dynamic Dispatch, Default)
```bash
cmake -S . -B build-rel -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-rel -j
ctest --test-dir build-rel --output-on-failure
```

### 2. Sanitizers Build (ASan + UBSan)
```bash
cmake -S . -B build-asan -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DHWYMYPFFFT_ENABLE_SANITIZERS=ON
cmake --build build-asan -j
ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  ctest --test-dir build-asan --output-on-failure
```

### 3. Static Dispatch Build (`HWY_COMPILE_ONLY_STATIC`)
```bash
# x86-64 AVX2: Highway needs AES and PCLMUL too, otherwise it silently selects SSSE3.
# On AArch64 drop the two CMAKE_*_FLAGS lines.
cmake -S . -B build-static -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DHWYMYPFFFT_STATIC_DISPATCH=ON \
  -DCMAKE_C_FLAGS="-march=x86-64-v3 -maes -mpclmul" \
  -DCMAKE_CXX_FLAGS="-march=x86-64-v3 -maes -mpclmul"
cmake --build build-static -j
ctest --test-dir build-static --output-on-failure
```

On ARM64 the `SVE2_128`, `SVE2` and `SVE` targets are left out by default, so cores with 128-bit SVE2 run the faster NEON kernels; `SVE_256` is still built. SVE wider than 256 bits therefore runs NEON as well, which has not been measured. `-DHWYMYPFFFT_ENABLE_SVE=ON` builds all of them. A build that defines `HWY_DISABLED_TARGETS` itself keeps its own list, and a GCC build whose flags already enable SVE (for example `-mcpu=native` on Neoverse) keeps the SVE targets, because GCC cannot compile the NEON ones under those flags.

### 4. Test Suite & Oracles
Eight test executables (seven with `-DHWYMYPFFFT_BUILD_C_API=OFF`) run under Release Dynamic, Release Static, and ASan+UBSan:
- `hwymypffft_smoke`: Public API smoke & basic contract checks.
- `hwymypffft_parity`: Full upstream `marton78/pffft` parity (`N = 32..65536`, 24 complex + 23 real mixed-radix $2^a 3^b 5^c$ sizes, `float` & `double`, in-place & out-of-place, unaligned `+1` scalar offset buffers, Parseval identity, circular convolution via `zconvolve_accumulate` and `zconvolve_no_accu`).
- `hwymypffft_ergun`: Ergün (1995) $O(N \log N)$ algebraic verification (impulse, linearity, circular time-shift), 5 BMOA numerical stress families (catastrophic cancellation, dynamic range $10^6$, mixed magnitudes, near-subnormal/zero, Nyquist alternating), and dyadic tone bit-exactness.
- `hwymypffft_contract_rt`: Error contracts (`InvalidSize`, `NullPointer`, `IncompatibleSpectrum`, `InvalidArgument`, their order, null spectrum data, a failed `try_create` keeping the plan, C API opaque handles), zero-heap-allocation proof (`alloc_count == 0` via custom `operator new`), and runtime `hwy::DisableTargets` target-switching verification (complex `N = 128` only, so the 16-lane kernels are not exercised by it).
- `hwymypffft_c_api`: the error contract of the C API, compiled as C: null pointers, out-of-range `kind` and `direction`, untouched outputs.
- `hwymypffft_widths`: Multi-width kernel verification (`W = 1, 2, 4` for `float`; `W = 1, 2` for `double`; real & complex) against upstream `marton78/pffft`.
- `hwymypffft_dispatch_policy`: the width rule for targets of 1, 2, 4, 8 and 16 lanes on any host, the lane count plans really get on this one, and, on SVE2 hardware, that a default build does not dispatch to it.
- `hwymypffft_threads`: one plan shared by four threads; every result must be bit-identical to the single-thread one.

One more CTest entry, `hwymypffft_bench_isa`, runs the benchmark briefly on every target the CPU offers, with its numerical gate (native builds with benchmarks on; needs Python 3).

#### 169-Bit Quantized-Input Oracle (`mpmath`, `dps=50`)
Evaluated on exact quantized input bytes $x_q$ (never pre-quantized analytical spectra):
```bash
pip install mpmath
python3 scripts/verify_oracle_mpmath.py --parity-bin build-rel/hwymypffft_parity
```
Measured results (36/36 PASS across `N in {32, 64, 96, 128, 160, 256}`, `complex fwd/bwd` & `real fwd`):
- **`float` (`f32`):** SNR `139.34 – 143.26 dB`, `max_eps = 0.69 – 1.10`
- **`double` (`f64`):** SNR `314.53 – 321.76 dB`, `max_eps = 0.32 – 1.14`

#### Loop-Scoped Assembly Audit (`llvm-objdump`)

Policy, budget and blind spots: [`docs/AUDIT.md`](docs/AUDIT.md).

```bash
# x86-64 (as in CI)
python3 scripts/audit_asm.py \
  --archive build-rel/libhwymypffft.a \
  --compile-commands build-rel/compile_commands.json \
  --namespace "hwymypffft::N_AVX2::" --arch x86_64 \
  --budget scripts/spill_budget.json

# AArch64 (run manually)
python3 scripts/audit_asm.py \
  --archive build-rel/libhwymypffft.a \
  --compile-commands build-rel/compile_commands.json \
  --namespace "hwymypffft::N_NEON::" --arch aarch64

python3 -m unittest discover -s scripts -p 'test_*.py'
```

- **x86-64 AVX2:** 95 hot kernels. No `vzeroupper`, calls or indirect branches inside loops. 10 kernels have stack traffic, capped by `scripts/spill_budget.json`.
- **AArch64 NEON:** 74 hot kernels with no vector stack traffic, calls or indirect branches in loops (Clang 21.1.8 on Android/Termux, 2026-12-22; not in CI).

## Benchmarks (Single-Process Fisher-Yates A/A Protocol)

### Every SIMD target (CI, x86-64 and ARM64)

```bash
python3 scripts/bench_isa.py --bench-bin build-rel/hwymypffft_bench --cpu 1
```

Each runnable Highway target is timed against the upstream variant of the same width. Method, CI results and known gaps: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

![Each SIMD target against upstream PFFFT, one panel per CPU](docs/bench/targets.png)

Above 1.00 this library is faster. Per-operation charts are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md#charts).

### Single target on a phone

Reproduce pinned on a performance core (example: CPU 7, ARM Cortex-A78 @ 2.5 GHz):
```bash
python3 scripts/run_bench.py \
  --bench-bin build-rel/hwymypffft_bench \
  --out-dir bench/out \
  --cpu 7 --rounds 31 --rt-samples 2500 --build-dir build-rel
```
Raw CSV and hardware/SHA/compiler metadata are stored in [`bench/out/results.csv`](bench/out/results.csv) and [`bench/out/manifest.json`](bench/out/manifest.json).

> **Provenance:** the published numbers were recorded from a pre-release working tree (manifest: commit `2518845` plus uncommitted changes) and have not been re-measured; the table below predates the large-`N` change described in its notes. Current x86-64 and ARM64 numbers are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

### Measured Results on ARM64 Cortex-A78 (Core 7, `NEON`, 31 Fisher-Yates Rounds, 2500 RT Samples)
Values rounded per ABNT NBR 5891:2014; `Ratio = median(PFFFT) / median(HwyMyPFFFT)` (`> 1.00x` favors HwyMyPFFFT); `A/A` is the independent-allocation noise floor between two identical `HwyMyPFFFT` instances.

#### `float` (`f32`, `lanes = 4`)
| Op | $N$ | HwyMyPFFFT med (IQR) ns | `marton78/pffft` med (IQR) ns | Ratio | A/A Drift | Hwy RT `p50 / p99 / p99.9` ns | Gate SNR |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | ---: |
| `real ordered_fwd` | 64 | 98.1 (49.3) | 88.8 (44.0) | 0.90x | 0.29% | 77 / 231 / 231 | 198.9 dB |
| `real ordered_fwd` | 256 | 286.2 (0.8) | 278.6 (0.4) | 0.97x | 0.20% | 308 / 539 / 539 | 187.2 dB |
| `real ordered_fwd` | 1024 | 1303.3 (2.2) | 1267.8 (0.8) | 0.97x | 0.12% | 1308 / 1462 / 1616 | 198.4 dB |
| `real ordered_fwd` | 4096 | 6230.8 (24.7) | 5996.1 (10.8) | 0.96x | 0.06% | 6692 / 6770 / 11962 | 195.8 dB |
| `real unordered_fwd` | 256 | 258.5 (0.3) | 247.5 (0.4) | 0.96x | 0.00% | 308 / 308 / 462 | 138.1 dB |
| `real unordered_fwd` | 1024 | 1174.8 (1.3) | 1147.0 (1.1) | 0.98x | 0.03% | 1231 / 1231 / 1462 | 136.2 dB |
| `real unordered_fwd` | 4096 | 5695.9 (5.4) | 5517.0 (10.7) | 0.97x | 0.22% | 6154 / 6385 / 10925 | 135.0 dB |
| `complex unordered_fwd` | 1024 | 2525.1 (48.7) | 2527.5 (0.8) | **1.00x** | 1.80% | 2539 / 2693 / 5234 | 135.2 dB |
| `complex unordered_fwd` | 2048 | 5353.8 (43.6) | 5393.2 (6.8) | **1.01x** | 0.13% | 5538 / 5539 / 5924 | 135.9 dB |
| `complex unordered_fwd` | 4096 | 12153.9 (38.4) | 12169.2 (17.3) | **1.00x** | 0.13% | 12308 / 12539 / 24616 | 135.3 dB |
| `real zconvolve_acc` | 1024 | 228.7 (0.6) | 217.3 (0.3) | 0.95x | 0.24% | 307 / 308 / 308 | 350.0 dB |
| `real zconvolve_acc` | 4096 | 886.1 (3.6) | 860.6 (0.9) | 0.97x | 0.49% | 1308 / 1462 / 2463 | 350.0 dB |
| `real zconvolve_acc` | 16384 | 5003.1 (94.2) | 4979.6 (84.0) | **1.00x** | 0.63% | 5000 / 5231 / 10123 | 350.0 dB |
| `real unordered_fwd` | 16384 | 33274.9 (126.4) | 28835.1 (82.4) | 0.87x | 0.53% | 36307 / 40342 / 54809 | 134.9 dB |
| `real unordered_fwd` | 65536 | 206134.8 (9990.4) | 146154.0 (10086.4) | 0.71x | 0.16% | 194769 / 215001 / 222424 | 134.3 dB |

#### `double` (`f64`, Highway native `lanes = 2` vs upstream `pf_neon_double.h` 2x-packed `SIMD_SZ = 4`)
| Op | $N$ | HwyMyPFFFT med (IQR) ns | `marton78/pffft` med (IQR) ns | Ratio | A/A Drift | Hwy RT `p50 / p99 / p99.9` ns | Gate SNR |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | ---: |
| `complex unordered_fwd` | 64 | 197.0 (0.5) | 192.9 (0.8) | 0.98x | 0.17% | 307 / 308 / 308 | 313.8 dB |
| `complex unordered_fwd` | 256 | 967.8 (0.3) | 945.6 (0.5) | 0.98x | 0.06% | 1000 / 1154 / 1154 | 311.4 dB |
| `complex unordered_fwd` | 1024 | 4814.5 (61.1) | 4686.3 (5.3) | 0.97x | 0.13% | 5000 / 5154 / 11885 | 310.2 dB |
| `real ordered_fwd` | 1024 | 2423.8 (5.4) | 2100.8 (2.3) | 0.87x | 0.57% | 2462 / 2693 / 3000 | 313.0 dB |
| `real ordered_fwd` | 4096 | 12858.3 (87.1) | 10817.8 (54.7) | 0.84x | 0.16% | 13231 / 13769 / 28002 | 312.0 dB |

**Microarchitectural notes:**
- For `N = 256 … 4096` (L1D/L2 resident) the ratio to hand-written NEON `marton78/pffft` is **0.87x–1.01x** in `float` and **0.84x–0.98x** in `double`, with dynamic dispatch and no raw intrinsics.
- From 32 KiB of data on, the radix-4 passes on AArch64 store whole 64-byte lines (upstream's `PF_LINES` idea). On a Cortex-A78 core (Motorola Edge 40 Neo, MT6879), min of 5 runs of unordered `float` transforms (real and complex, both directions), the ratio went from 0.69x–0.88x to 0.94x–1.01x at `N = 65536` and from 0.58x–0.71x to 0.85x–1.07x at `N = 262144`.
- What remains at large `N` comes from upstream splitting arrays above 256 KiB (its default on that device) into cache-sized blocks, which the port does not do yet. With the split turned off through `pffft_new_setup_tuned`, upstream is at most 4% faster than the port at `N = 262144 … 1048576`.
- For `double` on AArch64 NEON, upstream `pf_neon_double.h` packs 2× `float64x2_t` (`SIMD_SZ = 4`) while Highway's `ScalableTag<double>` uses native 128-bit (`lanes = 2`), adding one radix pass; on AVX2/AVX-512/SVE-256+, Highway scales natively to 4 and 8 `double` lanes automatically.

## Roadmap

- [x] **Phase 1:** Repository scaffolding, CMake + `FetchContent` pinning (`highway` 1.4.0 & `marton78/pffft`), public C++20/C contracts, Highway dynamic dispatch skeleton, and AoSoA `zconvolve_*` kernels.
- [x] **Phase 2:** Direct modular port of `marton78/pffft` (`pffft_common.c` + `pffft_priv_impl.h`) with full `float` parity against upstream `PFFFT`, Ergün verification, ASan+UBSan, and `alloc_count == 0`.
- [x] **Phase 3:** Scalable `hn::ScalableTag<T>` generalization (`float` & `double`, `W = 1, 2, 4, 8, >= 16`), 128-bit block-aware transposes, VLA safety, small-$N$ `CappedTag<T, 4>` fallback, dynamic (`DisableTargets`) & static (`HWY_COMPILE_ONLY_STATIC`) dispatch, and loop-scoped assembly audit.
- [x] **Phase 4:** Mixed-radix ($2^a 3^b 5^c$, $N = 32 \dots 65536$) parity suite, 5-family BMOA stress tests, 169-bit `mpmath` quantized-input oracle (`f32` & `f64`), single-process Fisher-Yates A/A + RT latency benchmarks (`results.csv` + `manifest.json`), and documentation.

## Open Items

- The assembly audit runs in CI for x86-64 AVX2 only; NEON is audited by hand and AVX-512 is not clean.
- Speed gaps to upstream measured in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md): large `N` on Intel Xeon (`float` transforms 0.58–0.79 at `N = 1048576`), convolution at `N = 64`, `float` on SSE targets, `double` on `AVX2` (every size) and AVX-512 (most sizes).
- Upstream's splitting of large arrays into cache-sized blocks is not ported.
- Untried ideas from [`JuliaMath/FFTL.jl`](https://github.com/JuliaMath/FFTL.jl): radix-8 in the middle passes on ARM, and `FCMLA` (needs another data layout). No FFTL code or technique is in this library.
- The C ABI lacks `reorder` and `zconvolve_no_accu`.
- No `install()` rules or CMake package config.

## License

BSD 3-Clause License (preserving the original PFFFT license by Julien Pommier, Márton Danóczy, and FFTPACK by Paul N. Swarztrauber). See [`LICENSE`](LICENSE), which also carries the notices of Hayati Ayguen and Dario Mambro and the UCAR FFTPACK license.
