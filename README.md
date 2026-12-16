# HwyMyPFFFT

Direct **C++20** port of [`marton78/pffft`](https://github.com/marton78/pffft) (Pretty Fast FFT, commit `4d219e1fa29609b74b6026aa41b902b91d67db1c`) powered by [**Google Highway (`hwy` 1.4.0)**](https://github.com/google/highway) as its sole SIMD backend.

## Highlights

- **Single Portable SIMD Codebase:** Replaces `marton78/pffft`'s 286 KB macro-heavy `pffft_priv_impl.h`, C preprocessor precision duplication, and per-ISA intrinsics (`src/simd/*`, `src/variants/*`) with modular C++20 templates (`<= 500 LOC` per file) parameterized by `hn::ScalableTag<T>` and `hn::CappedTag<T, 4>` — zero raw ISA intrinsics outside Google Highway.
- **Dynamic & Static Dispatch:** Runtime SIMD target selection via `HWY_EXPORT` / `HWY_DYNAMIC_DISPATCH` / `HWY_DYNAMIC_DISPATCH_T` by default, or compile-time static dispatch via `-DHWYMYPFFFT_STATIC_DISPATCH=ON` (`HWY_COMPILE_ONLY_STATIC`).
- **Unified `float` & `double` Support:** Complete complex and real forward/backward transforms ($N = 2^a 3^b 5^c$, $N \ge 32$), `ordered` ↔ `unordered` AoSoA reorder, and shuffle-free `zconvolve_accumulate` / `zconvolve_no_accu`.
- **128-Bit Block & VLA Safety:** Uses `hn::LoadInterleaved2`/`StoreInterleaved2`, `hn::Reverse`, and explicit 128-bit-block-aware `Transpose2x2`/`4x4`/`8x8` (`InterleaveLowerBlocks`/`InterleaveUpperBlocks`/`ConcatLowerLower`/`ConcatUpperUpper`) plus pre-allocated L1 tile scratch for VLA targets (`lanes >= 16`) with zero runtime-sized stack arrays.
- **Automatic Small-$N$ Fallback:** On wide SIMD targets ($W > 4$, e.g., AVX2 `float`, AVX-512, wide SVE), plans where $N \bmod (2W^2) \ne 0$ (real) or $N \bmod W^2 \ne 0$ (complex) automatically route to `hn::CappedTag<T, 4>` (128-bit), preserving 100% coverage of valid PFFFT sizes (`N >= 32`).
- **Real-Time Safe & Contract-Checked:** Zero heap allocations during execution (`alloc_count == 0`), `-fno-exceptions`-friendly `Status` enum, type-tagged `UnorderedSpectrumView<T>` preventing cross-plan/cross-ISA spectrum mismatch, no alignment assumptions beyond `alignof(T)` on caller buffers (`hn::LoadU`/`StoreU`), and `+256 B` internal scratch cache-line coloring to mitigate 4K-aliasing for arrays $\ge 4\text{ KiB}$. **Thread-safety:** a single `Plan<T>` owns mutable internal scratch (`scratch`/`tile_scratch`) and must not execute `transform_*` or in-place `reorder` concurrently across threads; instantiate one `Plan<T>` per worker thread (while `zconvolve_*` is stateless).
- **Strict IEEE 754 Discipline:** Never enables `-ffast-math` globally (zero `crtfastmath.o` linkage); all twiddles (pass, finalize, real edge-block, and wide VLA tile tables) are pre-computed in `double` during `Plan<T>::try_create` using 64-bit integer quadrant+octant reduction with exact $0, \pm 1, \pm 1/\sqrt{2}$ anchors (Schatzman 1996) — zero runtime `cos`/`sin` calls in hot paths.

## Supported ISA Matrix

| ISA / Highway Target | `float` Lanes | `double` Lanes | Small-$N$ Fallback | Verification Status |
| :--- | :---: | :---: | :---: | :--- |
| **ARM NEON / NEON_WITHOUT_AES** | 4 | 2 | N/A (`W <= 4`) | `HOST_TESTED` (ARM64 Cortex-A78/A55, Clang 21.1.8, Dynamic + Static + ASan/UBSan + `DisableTargets`) |
| **ARM NEON_BF16 / SVE2_128** | 4 | 2 | N/A (`W <= 4`) | `COMPILED_IN_DISPATCH` (compiled in multi-target binary on host) |
| **x86-64 SSE4.2 / AVX2+FMA** | 4 / 8 | 2 / 4 | `CappedTag<T, 4>` for `W = 8` | `CROSS_ARCH_PORTABLE` (128-bit block-safe `Transpose4x4`/`8x8`; register-budgeted for 16 YMM) |
| **x86-64 AVX-512** | 16 | 8 | `CappedTag<T, 4>` | `CROSS_ARCH_PORTABLE` (`DftWideInTile` L1 tile + 4-block `Transpose8x8`) |
| **ARM SVE / SVE2 / RISC-V RVV** | VLA | VLA | `CappedTag<T, 4>` | `CROSS_ARCH_PORTABLE` (zero VLA stack arrays; pre-allocated `tile_scratch`) |
| **WASM SIMD128 / EMU128 / SCALAR** | 4 / 1 | 2 / 1 | N/A | `MULTI_WIDTH_VERIFIED` (`W = 1, 2, 4` verified via `hwymypffft_widths`) |

## Modular Architecture (Anti-God-File)

| Upstream (`marton78/pffft`) | HwyMyPFFFT | LOC | Responsibility |
| :--- | :--- | :---: | :--- |
| `include/pffft/*.h`, `pffft.hpp` | `include/hwymypffft/{error,spectrum,plan,hwymypffft}.hpp`, `c_api.h` | 274 | Public C++20 contract, `UnorderedSpectrumView<T>`, thin C ABI |
| `src/pffft_common.c` | `src/plan_setup.hpp` | 294 | $2^a 3^b 5^c$ factorization, Schatzman octant-reduced twiddles, pass geometry |
| `src/simd/*` | `src/kernels/simd_ops-inl.hpp` | 255 | Complex FMA (`MulAdd`/`NegMulAdd`), `VLoad`/`VStore`, 128-bit-safe `Transpose2x2/4x4/8x8` |
| `src/pffft_priv_impl.h` (`passf*`/`passb*`) | `src/kernels/radices_cplx-inl.hpp` | 499 | Complex radix-2, 3, 4, 5, 6, 8 forward/backward passes |
| `src/pffft_priv_impl.h` (`radf*`/`radb*`) | `src/kernels/radices_real_{fwd,bwd}-inl.hpp`, `radices_real-inl.hpp` | 391 / 439 / 133 | Native real forward & backward radix-2, 3, 4, 5, 6, 8 passes |
| `src/pffft_priv_impl.h` (finalize/preprocess) | `src/kernels/finalize_{cplx,real}-inl.hpp`, `finalize-inl.hpp` | 370 / 383 / 16 | 2D Cooley-Tukey combine/split (`W = 1, 2, 4, 8` + VLA tile) |
| `src/pffft_priv_impl.h` (`pffft_zreorder`) | `src/kernels/reorder-inl.hpp` | 169 | Generalized `ordered` ↔ `unordered` permutation via `Load/StoreInterleaved2` + `Reverse` |
| `src/pffft_priv_impl.h` (`zconvolve_*`) | `src/kernels/convolve-inl.hpp` | 140 | Shuffle-free AoSoA `zconvolve_accumulate` & `zconvolve_no_accu` with real DC/Nyquist fixup |
| `src/pffft_dispatch.*`, `src/variants/*` | `src/pffft_hwy-inl.hpp`, `src/pffft_hwy.cpp`, `src/c_api.cpp` | 263 / 423 / 127 | `foreach_target.h`, `HWY_EXPORT_T`, `Plan<T>`, 4K-coloring, C ABI wrapper |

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
cmake -S . -B build-static -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DHWYMYPFFFT_STATIC_DISPATCH=ON
cmake --build build-static -j
ctest --test-dir build-static --output-on-failure
```

### 4. Test Suite & Oracles
All 5 CTest executables pass across Release Dynamic, Release Static, and ASan+UBSan:
- `hwymypffft_smoke`: Public API smoke & basic contract checks.
- `hwymypffft_parity`: Full upstream `marton78/pffft` parity (`N = 32..65536`, 24 complex + 23 real mixed-radix $2^a 3^b 5^c$ sizes, `float` & `double`, in-place & out-of-place, unaligned `+1` scalar offset buffers, Parseval identity, circular convolution via `zconvolve_accumulate` and `zconvolve_no_accu`).
- `hwymypffft_ergun`: Ergün (1995) $O(N \log N)$ algebraic verification (impulse, linearity, circular time-shift), 5 BMOA numerical stress families (catastrophic cancellation, dynamic range $10^6$, mixed magnitudes, near-subnormal/zero, Nyquist alternating), and dyadic tone bit-exactness.
- `hwymypffft_contract_rt`: Error contracts (`InvalidSize`, `NullPointer`, `IncompatibleSpectrum`, C API opaque handles), zero-heap-allocation proof (`alloc_count == 0` via custom `operator new`), and runtime `hwy::DisableTargets` target-switching verification.
- `hwymypffft_widths`: Multi-width kernel verification (`W = 1, 2, 4` for `float`; `W = 1, 2` for `double`; real & complex) against upstream `marton78/pffft`.

#### 169-Bit Quantized-Input Oracle (`mpmath`, `dps=50`)
Evaluated on exact quantized input bytes $x_q$ (never pre-quantized analytical spectra):
```bash
python3 scripts/verify_oracle_mpmath.py --parity-bin build-rel/hwymypffft_parity
```
Measured results (36/36 PASS across `N in {32, 64, 96, 128, 160, 256}`, `complex fwd/bwd` & `real fwd`):
- **`float` (`f32`):** SNR `139.34 – 143.26 dB`, `max_eps = 0.69 – 1.10`
- **`double` (`f64`):** SNR `314.53 – 321.76 dB`, `max_eps = 0.32 – 1.14`

#### Loop-Scoped Assembly Audit (`llvm-objdump`)
```bash
python3 scripts/audit_asm.py \
  --archive build-rel/libhwymypffft.a \
  --namespace "hwymypffft::N_NEON::" \
  --compile-commands build-rel/compile_commands.json \
  --arch aarch64
```
Measured result on ARM64 (`Clang 21.1.8`, `-O3 -DNDEBUG`): **66/66 hot kernels PASS** — **0** 128-bit vector register spills (`str/stp/ldr/ldp q*`), **0** calls inside hot loops, **0** `-ffast-math`/`crtfastmath.o` flags, max stack frame `160 B` (`RadB5`), native `fmla`/`fmls` emitted across all butterflies and `zconvolve_*` (16-instruction zero-spill inner loop).

## Benchmarks (Single-Process Fisher-Yates A/A Protocol)

Reproduce pinned on a performance core (example: CPU 7, ARM Cortex-A78 @ 2.5 GHz):
```bash
python3 scripts/run_bench.py \
  --bench-bin build-rel/hwymypffft_bench \
  --out-dir bench/out \
  --cpu 7 --rounds 31 --rt-samples 2500 --build-dir build-rel
```
Raw CSV and hardware/SHA/compiler metadata are stored in [`bench/out/results.csv`](bench/out/results.csv) and [`bench/out/manifest.json`](bench/out/manifest.json).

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
- Across real-time audio buffer sizes ($N = 256 \dots 4096$, L1D/L2 resident), portable Highway `HwyMyPFFFT` reaches **0.95x–1.01x** of hand-written ARM NEON `marton78/pffft` with dynamic dispatch and zero raw intrinsics.
- Above L1D ($N = 16384, 65536$), upstream `marton78/pffft` (`4d219e1f`) activates `PF_ON` software prefetching and `PF_LINES` 64-byte cache-line store unrolling, accounting for the `0.71x–0.87x` gap at 64K — a clean target for future L2-blocked radix-4 passes.
- For `double` on AArch64 NEON, upstream `pf_neon_double.h` packs 2× `float64x2_t` (`SIMD_SZ = 4`) while Highway's `ScalableTag<double>` uses native 128-bit (`lanes = 2`), adding one radix pass; on AVX2/AVX-512/SVE-256+, Highway scales natively to 4 and 8 `double` lanes automatically.

## Roadmap

- [x] **Phase 1:** Repository scaffolding, CMake + `FetchContent` pinning (`highway` 1.4.0 & `marton78/pffft`), public C++20/C contracts, Highway dynamic dispatch skeleton, and AoSoA `zconvolve_*` kernels.
- [x] **Phase 2:** Direct modular port of `marton78/pffft` (`pffft_common.c` + `pffft_priv_impl.h`) with full `float` parity against upstream `PFFFT`, Ergün verification, ASan+UBSan, and `alloc_count == 0`.
- [x] **Phase 3:** Scalable `hn::ScalableTag<T>` generalization (`float` & `double`, `W = 1, 2, 4, 8, >= 16`), 128-bit block-aware transposes, VLA safety, small-$N$ `CappedTag<T, 4>` fallback, dynamic (`DisableTargets`) & static (`HWY_COMPILE_ONLY_STATIC`) dispatch, and loop-scoped assembly audit.
- [x] **Phase 4:** Mixed-radix ($2^a 3^b 5^c$, $N = 32 \dots 65536$) parity suite, 5-family BMOA stress tests, 169-bit `mpmath` quantized-input oracle (`f32` & `f64`), single-process Fisher-Yates A/A + RT latency benchmarks (`results.csv` + `manifest.json`), and documentation.

## License

BSD 3-Clause License (preserving the original PFFFT license by Julien Pommier, Márton Danóczy, and FFTPACK by Paul N. Swarztrauber). See [`LICENSE`](LICENSE).
