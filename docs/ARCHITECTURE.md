# Architecture

A direct port of [`marton78/pffft`](https://github.com/marton78/pffft) at commit `4d219e1fa29609b74b6026aa41b902b91d67db1c`, with Google Highway 1.4.0 as the only SIMD backend. There are no intrinsics outside Highway.

## Layout

| Here | What it does | Upstream |
| :--- | :--- | :--- |
| `include/hwymypffft/{plan,bluestein,spectrum,error,hwymypffft}.hpp`, `c_api.h` | Public C++20 core API and C wrapper (zero `<complex>`) | `include/pffft/` + HwyMyPFFFT additions |
| `src/plan_setup.hpp` | Factorization, twiddle tables, pass geometry | `src/pffft_common.c` |
| `src/bluestein*.{hpp,cpp}` | `GeneralPlan<T>`: zero-alloc Bluestein & Smooth × Prime fused-chirp over `Plan<T>` | HwyMyPFFFT original (Knopp et al. 2026) |
| `src/kernels/simd_ops-inl.hpp` | Complex arithmetic, loads and stores, transposes | `src/simd/` |
| `src/kernels/radices_cplx-inl.hpp` | Complex passes: radix 2, 3, 5, 6, 8, and the loop over passes | `passf*` / `passb*` |
| `src/kernels/radices_cplx4-inl.hpp` | Complex radix 4, which can read or write interleaved data | `passf4` / `passb4`, `split_top4_il_ps` |
| `src/kernels/split_cplx-inl.hpp` | Long complex transforms, block by block | `cfft_split_ps` |
| `src/kernels/split_real-inl.hpp` | Long real transforms, composed leaf-fused split (`SplitRealDeinComposed` / `SplitRealInterComposed`) | `rfft_split_ps` |
| `src/kernels/radices_real*-inl.hpp` | Real passes, forward and backward | `radf*` / `radb*` |
| `src/kernels/finalize*-inl.hpp` | Finalize/preprocess (incl. fused ordered real/complex finalize & preprocess) | finalize / preprocess |
| `src/kernels/double4_*-inl.hpp` | AArch64 NEON logical 4-lane `Double4Pair` (`2 × CappedTag<double, 2>`) odd-$v_2(N)$ tier | HwyMyPFFFT original |
| `src/kernels/reorder-inl.hpp` | Ordered and unordered layouts | `pffft_zreorder` |
| `src/kernels/convolve-inl.hpp` | Spectral multiply, with single-write vector block 0 and 32-reg `KB=2` unroll | `zconvolve_*` |
| `src/kernels/zero_phase-inl.hpp` | Zero-phase conversion and multiply | `zconvert_zp`, `zconvolve_zp` |
| `src/pffft_hwy-inl.hpp`, `src/pffft_hwy.cpp`, `src/c_api.cpp` | Per-target entry points, dispatch, `Plan<T>`, C ABI | `pffft_dispatch.*`, `src/variants/` |
| `include/hwymypffft/ext/{ext,nd,r2r}.hpp`, `src/ext/*` | Optional `HwyMyPFFFT::ext`: ND (hybrid `core` 5-smooth delegation), DCT/DST I–IV, Hartley, `long double` | Over vendored `third_party/pocketfft` |
| `third_party/pocketfft/` | Verbatim `mreineck/pocketfft` (`2b80f5e8`, BSD-3-Clause), private to `HwyMyPFFFT::ext` | `mreineck/pocketfft` |
| `compat/include/pffft/`, `compat/src/` | `HwyMyPFFFT::pffft`: upstream's headers, verbatim, over `Plan<T>` | `pffft.h` |
| `compat/upstream/` | `HwyMyPFFFT::pffastconv`: upstream's source, verbatim, over the library above | `pffastconv.c` |

## Target separation and ABI boundaries

- **`HwyMyPFFFT::core` (`libhwymypffft_core.a`)**: strictly real-time (`noexcept`, zero heap allocations during execution, zero `std::mutex`, zero `std::complex`, zero `pocketfft` dependency). Links only Google Highway. `HwyMyPFFFT::hwymypffft` is an `INTERFACE` target forwarding solely to `HwyMyPFFFT::core` for backward compatibility.
- **`HwyMyPFFFT::ext` (`libhwymypffft_ext.a`, gated by `HWYMYPFFFT_BUILD_EXT=OFF`)**: optional target linking `HwyMyPFFFT::core` and privately wrapping vendored `third_party/pocketfft` (`SYSTEM PRIVATE`, never exposed in public headers, never compiled with `POCKETFFT_NO_EXCEPTIONS` which calls `std::abort()`). All C++ exceptions are caught and mapped to `Status` (`kAllocationFailed`, `kInvalidArgument`, `kInternalError`). `ext_long_double.cpp` enables `POCKETFFT_NO_VECTORS` for portable 53/64/113-bit `long double`.
- **Forward compatibility (`Double64`)**: no public header in `core` or `ext` includes `<complex>` or uses `std::complex<T>` (ISO C++20 `[complex.numbers.general]/2` leaves non-standard specializations unspecified). All complex buffers use raw interleaved `T*` arrays.

## Width and dispatch

Highway compiles the kernels once per target (`foreach_target.h`) and picks one at run time (`HWY_EXPORT` / `HWY_DYNAMIC_DISPATCH`). `-DHWYMYPFFFT_STATIC_DISPATCH=ON` compiles a single target instead.

A plan cannot always use the target's full width: the decomposition over `W` lanes needs `N` to be a multiple of `2·W²` (real) or `W²` (complex). `src/width_policy.hpp` picks the widest width that fits:

1. the target's own width;
2. eight lanes, on targets wider than eight;
3. four lanes.

Targets of four lanes or fewer always run at their own width. So on AVX-512 `float` (16 lanes), a real transform runs 16 wide if `N` is a multiple of 512, eight wide if a multiple of 128, and four wide otherwise. Vectors are capped at 512 bits.

On ARM64 the `SVE2_128`, `SVE2` and `SVE` targets are not built by default: on 128-bit SVE2 cores they were slower than NEON ([measurement](benchmarks/snapshots/2026-12-23/README.md)). `SVE_256` is not left out, but Highway 1.4.0 builds it only with GCC or Clang 22 and later, and it has not been run on such a CPU. `src/target_policy.hpp` lists the builds this does not apply to.

## Long transforms

A pass with `l1 == 1` leaves independent blocks behind it, and what is left is each block's own DFT, with the same twiddles. A plan whose array is over 512 KiB and at most 16 MiB therefore finishes one block before it starts the next, so that a block that fits a cache level stays in it, splitting again while a block is over 512 KiB, has more than two passes left, and stays within `kMaxSplitLeaves = 24` leaf blocks (preventing 64-stream L2 set aliasing and L1 dTLB thrash on 16 MiB arrays). A transform running with one lane, as in a scalar-only build, is never split. The results are bit for bit those of the unsplit passes (`hwymypffft_split`, `hwymypffft_real_ordered_split`).

Complex blocks are decimated in frequency both ways, so their results are interleaved by the sweep that follows anyway: the finalize (or fused ordered finalize) going forward, the final interleave going backward. Long real transforms fuse the deinterleave/interleave sweep with the leaf `ido == 1` radix-8 or paired radix-4 pass (`SplitRealDeinComposed` / `SplitRealInterComposed`), falling back to separate gather/spread sweeps for other leaf radices.

The bounds are measurements on x86-64 (`EPYC 7763`) and ARM64 (`Neoverse-N2/V3`, `Cortex-A78`): splitting gains from 1 MiB to 16 MiB, gains nothing where the array and its scratch already fit L2, and loses in complex `double` at 64 MiB. With composed leaf-fused real splitting removing the extra gather/spread sweep, real arrays split above 512 KiB on both x86-64 and ARM64.

## The ends of a complex transform

The kernels work on separate real and imaginary vectors and the caller's array is interleaved. A radix-4 first pass of a forward transform reads it as it is, and a radix-4 or radix-8 last pass of a backward transform writes it, so neither needs a sweep of its own; other factorizations, and a backward transform that runs block by block, keep the sweep. The 8-lane `float` finalize loads each pair of rows into one vector, half from each, which takes fewer shuffles than loading whole rows. Storing halves on the way back was measured and is slower. The results are bit for bit what the separate sweeps gave.

## Vector-length rules

- `InterleaveLower` and `InterleaveUpper` work inside each 128-bit block, not across the whole vector. AoS↔SoA uses `LoadInterleaved2` / `StoreInterleaved2`; transposes add explicit block permutations.
- On SVE and RVV, `Lanes(d)` is a run-time value, so no stack array is sized with it. The 16-lane finalize path uses a tile of fixed size.

## Memory

- `Plan<T>::try_create` does every allocation and returns a `Status`; it never throws. Transform, reorder and convolution calls allocate nothing.
- Twiddle factors are computed in `double` when the plan is created, using 64-bit quadrant and octant reduction with exact anchors at 0, ±1 and ±1/√2. No `cos` or `sin` runs in a transform.
- Caller buffers are read and written with unaligned loads and stores. The plan's own buffers are aligned. Its internal work area, which exists above 16 KiB, starts 256 bytes past that alignment to reduce 4K aliasing with page-aligned caller buffers.
- On ARM64, radix-4 passes over 32 KiB or more store whole cache lines.
- `-ffast-math` is never enabled.

## Threads

Creating, moving or destroying a plan needs exclusive access; everything else may run on a shared plan.

| Call | Shared memory it touches |
| :--- | :--- |
| transform with a caller `scratch` | none |
| transform with `nullptr` scratch, or in-place `reorder` | none up to 16 KiB (stack); above that the plan's buffer, one caller at a time, others get `kPlanBusy` |
| `reorder` into a separate output | none |
| `zconvolve_*`, zero-phase calls | none; concurrent calls need their own outputs |
| `pffft_transform` and `_ordered` with `work == NULL` | as with a `nullptr` scratch, but a caller that finds the buffer taken works on its own stack instead |

## Known performance gaps

Measured against upstream on hosted runners ([results](benchmarks/README.md), [five-CPU snapshot](benchmarks/snapshots/2026-12-23/README.md)):

- Complex `float` against the eight-lane kernels upstream added after the ported commit: on one AVX-512 Xeon, the newest upstream (`c136dfb`) was still up to 1.4× faster at 4096 to 65536 points.
- `float` on the 16-register SSE targets (`N >= 16384` real and small `zconvolve_acc`), and even-$v_2(N)$ `double` sizes where the Highway vector is narrower than upstream's 4-wide pair layout (odd-$v_2(N)$ non-split `double` sizes on AArch64 NEON use the `Double4Pair` 4-lane tier).
- Small mixed sizes forced down to 4 lanes on wide x86-64 targets (e.g. `f32` complex `N = 480` on AVX2).

[`JuliaMath/FFTL.jl`](https://github.com/JuliaMath/FFTL.jl) / Knopp et al. (2026) was studied clean-room: the Smooth × Prime fused-chirp Bluestein decomposition is implemented from first principles in `src/bluestein.cpp`; radix-8 in middle passes on ARM and `FCMLA` remain untried.
