# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). No version has been released yet; the CMake project version is 0.1.0.

## [Unreleased]

### Added

- Added optional `HwyMyPFFFT::ext` CMake target (`HWYMYPFFFT_BUILD_EXT=OFF` by default, decoupled from `HwyMyPFFFT::core`) backed privately by vendored `third_party/pocketfft` (`mreineck/pocketfft` @ `2b80f5e8`, BSD-3-Clause, exception-to-`Status` boundary with `Status::kInternalError = 10` and `POCKETFFT_NO_VECTORS` for extended types): arbitrary-rank ND `c2c`/`r2c`/`c2r` delegating 5-smooth 1D `float`/`double` axes to `HwyMyPFFFT::core` Highway SIMD, DCT/DST types I–IV, genuine and separable Hartley transforms, and `long double` support parameterized by `std::numeric_limits<long double>::digits` (53 / 64 / 113 bits) with zero `std::complex` in public headers; documented all third-party origins in `THIRD_PARTY_NOTICES.md`.
- Separated the real-time core CMake target as `HwyMyPFFFT::core` (`libhwymypffft_core.a`, strictly `noexcept`, zero-allocation execution, zero mutex, zero `std::complex`, Highway SIMD only), while keeping `HwyMyPFFFT::hwymypffft` as a backward-compatible interface target forwarding solely to `HwyMyPFFFT::core`.
- Added `hwymypffft::GeneralPlan<T>` (`include/hwymypffft/bluestein.hpp`), `next_valid_transform_size`, and corresponding C ABI entry points (`hwymypffft_general_plan_{f32,f64}`, `hwymypffft_next_valid_size`) providing arbitrary-length real-time zero-allocation 1D complex and Hermitian real DFTs via native 5-smooth delegation, mixed Smooth × Prime Cooley–Tukey with fused twiddle-chirp phase, and zero-alloc Bluestein convolution with overflow-safe modular integer chirp phase over `Plan<T>`.
- Port of PFFFT (`4d219e1`) to C++20 on Google Highway: real and complex transforms in `float` and `double`, ordered and unordered spectra, spectral convolution, C wrapper.
- Run-time dispatch across Highway targets, with a width that follows `N` (native, eight lanes, four lanes).
- Benchmarks against upstream on every SIMD target, with generated tables and charts under `docs/benchmarks/`; runs on `main` publish their results.
- Assembly audit of the hot loops, a 169-bit reference check and a copyright-header check.
- `cmake --install` and a CMake package: `find_package(HwyMyPFFFT CONFIG)` with the `HwyMyPFFFT::hwymypffft` target. The static library is position-independent, so a shared library can link it, and a sanitizer build hands the runtime on to whoever links it.
- C wrapper: `reorder` and `zconvolve_no_accu`.
- Complex transforms of 16 points, the smallest size upstream takes.
- Zero-phase filtering: `Plan::zconvert_zero_phase` and `Plan::zconvolve_zero_phase`.
- `HwyMyPFFFT::pffft`, the `pffft.h`, `pffft_double.h` and `pffft.hpp` API over this library, tested with upstream's own tests.
- `HwyMyPFFFT::pffastconv`, upstream's `PFFASTCONV` fast convolution, built over that library and tested with upstream's own tests.
- CI runs the tests on RISC-V vectors (cross build under QEMU, 128, 256 and 512 bits) and on WebAssembly SIMD128 (Emscripten, Node).
- The benchmark also times sizes with factors of 3 and 5, reported apart in `mixed.csv`.
- CI builds and tests on Windows (MSVC) and macOS (Apple Silicon); the benchmark now compiles with MSVC.

### Changed

- Capped composed split leaf blocks at `kMaxSplitLeaves = 24` in `SplitLevels` to avoid 64-stream L2 set aliasing and L1 dTLB thrash on 16 MiB (`N = 1048576` `double` complex) transforms; added cross-lane-free 128-bit pair load/store helpers (`*Interleaved2*Fast`) for 256-bit x86 `Simd<double, 4>` eliminating `vperm2f128`/`vinsertf128`/`vpermpd` shuffles in ordered finalize, preprocess, reorder, and interleaved radix-4 passes; eliminated 4 YMM STLF stalls on `RealFinalizeOrdered` block 0; silenced the GCC `-Wpedantic` `unsigned __int128` warning in `src/bluestein_math.hpp`; updated `docs/ARCHITECTURE.md` and `THIRD_PARTY_NOTICES.md` §2.
- Extended the AArch64 NEON `Double4Pair` (`2 × CappedTag<double, 2>`) tier to all non-split (`<= 512 KiB`) real and complex `double` transforms with odd 2-adic valuation $v_2(N)$ (e.g., `96`, `128`, `160`, `480`, `1536`, `48000` real), with complete radices 2/3/4/5/6/8, fused ordered finalize/preprocess, and complex spectral convolution, leaving even-$v_2(N)$ sizes (`64..1M`, `960`, `4800`, `19200`) untouched on native `W = 2`; unified `kRealSplitAboveBytes` to `512 KiB` on ARM64 now that composed real splitting removes the extra gather/spread sweep.
- Ordered backward real transforms fuse backward reorder and preprocess (`RealPreprocessOrdered`) on fixed-width 2-lane and 4-lane tiers (and 8-lane tiers on 32-register targets), split real transforms fuse the deinterleave/interleave sweep with the leaf `ido == 1` radix-8 or paired radix-4 pass (`SplitRealDeinComposed` / `SplitRealInterComposed`), and `RadB4` stages its middle-loop stores and twiddle broadcasts to eliminate the 2 stack spills on 16-register SSE4 targets (`float` and `double`), all with bit-for-bit identical results.
- Ordered complex transforms fuse `CplxFinalize`/`CplxFinalizeSplit` and `CplxPreprocess` with `RunReorder` (`CplxFinalizeOrdered`, `CplxFinalizeSplitOrdered`, `CplxPreprocessOrdered`) on fixed-width 2, 4, and 16-lane tiers (and 8-lane tiers on 32-register targets), eliminating the separate full-array reorder pass with bit-for-bit identical results.
- `PassCplx8` emits L1d set-aliasing write prefetches on 32-register x86-64 (AVX-512) targets when `l1ido * lanes * sizeof(T)` is a 4 KiB multiple.
- On 16-lane AVX-512 targets, real `float` plans for `N = 512` and `N = 1024` (`dk <= 2`) dispatch to the 8-lane EVEX256 in-register finalize tier instead of the 16-lane L1-tiled finalize path.
- Ordered forward real transforms fuse finalize and reorder (`RealFinalizeOrdered`) on fixed-width 2-lane and 4-lane tiers (and 8-lane tiers on 32-register targets), writing directly into ordered output segments with bit-for-bit identical results and zero extra full-array reorder pass.
- Isolated AArch64 NEON prototype for `N = 96` real `double` transforms using a logical 4-lane Highway vector pair (`2 × CappedTag<double, 2>`, `HWY_ARCH_ARM_A64 && (HWY_TARGET & HWY_ALL_NEON) != 0`, never enabled on x86-64 SSE* or SVE2_128), reducing `n_sub` from 48 (3 passes) to 24 (2 passes `[4, 6]`) with `RealFinalizeEdges4` and 64-byte interleaved reorder.
- Spectral convolution (`zconvolve_accumulate`, `zconvolve_no_accu`) unrolls two blocks per iteration on 32-vector-register targets (ARM64 NEON/SVE and x86-64 AVX-512+), and the C / `pffft.h` convolution wrappers read `spectrum_layout()` once per call instead of once per operand.
- `SpectrumLayoutTag` is now packed into 8 bytes (`UnorderedSpectrumView` and `ConstUnorderedSpectrumView` shrink from 32 to 16 bytes, keeping value passing without partial-byte STLF stalls), and real spectral convolution / zero-phase kernels write block 0 once with full-width vector stores instead of patching lane 0 with scalar stores.
- Real radix-3 and 5 passes and the forward radix-4 pass address their vectors by element offsets, which an x86-64 address can scale by itself. The results are bit for bit the same. On one shared x86-64 Xeon (AVX2 and AVX3, `float`), real transforms that run four lanes wide, such as `N = 480` and `4800`, are about 1.1 to 1.4 times as fast, forward and backward (medians of 21 interleaved runs on a host whose A/A spread is wide). On one Cortex-A78 their times did not change.
- Complex transforms take less time: the first radix-4 pass reads the interleaved input, the last backward pass writes the interleaved output, and the 8-lane `float` finalize loads its rows in halves. The results are bit for bit the same. On one x86-64 Xeon with AVX2: forward 9 to 25% faster, backward up to 16%, forward real `float` up to 10%. On one Cortex-A78: complex 2 to 11% faster up to 32768 points and real unchanged; longer transforms timed too unevenly to say.
- Complex and real transforms whose array is over 512 KiB and at most 16 MiB (real ones on ARM64: over 2 MiB) run block by block, as upstream's split transforms do, in less time. The results are bit for bit those of this library's unsplit passes.
- The default ARM64 build no longer includes the `SVE2_128`, `SVE2` and `SVE` targets (`HWYMYPFFFT_ENABLE_SVE` restores them).
- Real transforms that run four lanes wide (every `float` one on 128-bit targets, every `double` one on AVX2, and on wider targets those whose `N` allows no more) compute their edge bins as written-out sums in `T`, as upstream does, instead of with the table loops that accumulate in `double`. Their results are no longer bit for bit those of earlier commits. Against a reference DFT at `N` = 32, 64, 96 and 160 the SNR of the whole spectrum moves by 0.4 dB at most (both directions, `float` and `double`); in `float` the worst error over 1000 random inputs stays within 1.8 eps of the peak, as before, while the forward edge bins taken alone lose up to 1 dB. Short transforms gain the most. On one Cortex-A78, `float`, forward / backward: `N = 32` 1.18 / 1.25 times as fast, `N = 96` 1.08 / 1.08, `N = 480` 1.01 / 1.02, `N = 4800` unchanged (medians of 7 alternating runs, A/A within 0.4%).

### Fixed

- A plan can be shared between threads; a busy internal buffer is reported as `Status::kPlanBusy`.
- Argument errors are reported in a fixed order, and a failed `try_create` leaves the existing plan intact.
- The scalar-only build compiles and passes the tests.
- `cmake --install` no longer installs upstream PFFFT, which is only a test oracle, into the prefix.
