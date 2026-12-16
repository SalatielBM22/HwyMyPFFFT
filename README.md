# HwyMyPFFFT

Direct **C++20** port of [`marton78/pffft`](https://github.com/marton78/pffft) (Pretty Fast FFT) powered by [**Google Highway (`hwy` 1.4.0)**](https://github.com/google/highway) as its sole SIMD backend.

## Why HwyMyPFFFT?

Upstream `marton78/pffft` achieves exceptional small-to-medium FFT and unordered spectral convolution performance for real-time audio, but relies on C preprocessor precision duplication (`pffft_precision_impl.h`, `pffft_names.h`), a 286 KB macro-heavy implementation header (`pffft_priv_impl.h`), and hand-maintained per-ISA headers (`src/simd/*`, `src/variants/*`, `pffft_dispatch.*`).

**HwyMyPFFFT** is a direct, pragmatic port of `marton78/pffft` (pinned at commit `4d219e1fa29609b74b6026aa41b902b91d67db1c`) into modern **C++20** with **Google Highway**:
- **Single Portable SIMD Codebase:** Replaces per-ISA intrinsics with `hn::ScalableTag<T>` kernels supporting **SSE4.2, AVX2+FMA, AVX-512, ARM NEON, ARM SVE/SVE2, RISC-V RVV, and WASM SIMD128**.
- **Runtime Dynamic Dispatch:** Uses `HWY_EXPORT` and `HWY_DYNAMIC_DISPATCH` by default, with optional `HWY_COMPILE_ONLY_STATIC` via `-DHWYMYPFFFT_STATIC_DISPATCH=ON`.
- **Float & Double Support:** Unified C++20 templates over `float` and `double`.
- **Small-$N$ Automatic Fallback:** Automatically routes transforms whose size $N$ falls below the minimum stage width of wide vectors (AVX2/AVX-512/SVE) to a `hn::CappedTag<T, 4>` (128-bit) backend so all valid PFFFT sizes ($N = 2^a 3^b 5^c$, $N \ge 32$) remain supported.
- **Real-Time Safe:** Zero heap allocations during `transform_*` and `zconvolve_*`, no exceptions or locks in the hot path, and no alignment assumptions beyond `alignof(T)` on caller buffers (`hn::LoadU`/`hn::StoreU` at public boundaries).

## Upstream-to-HwyMyPFFFT File Mapping

| Upstream (`marton78/pffft`) | HwyMyPFFFT | Responsibility |
| :--- | :--- | :--- |
| `include/pffft/pffft.h`, `pffft_double.h`, `pffft.hpp` | `include/hwymypffft/plan.hpp`, `spectrum.hpp`, `error.hpp`, `c_api.h` | Public C++20 API, type-tagged unordered spectrum view, thin C ABI |
| `src/simd/*` (`pf_sse1_float.h`, `pf_neon_float.h`, `pf_rvv_impl.h`, ...) | `src/kernels/simd_ops-inl.hpp` | Complex FMA ops, AoS↔SoA (`LoadInterleaved2`/`StoreInterleaved2`), 128-bit block-aware transposes |
| `src/pffft_priv_impl.h` (complex butterflies) | `src/kernels/radices_cplx-inl.hpp` | Radix-2, 3, 4, 5 complex forward/backward passes |
| `src/pffft_priv_impl.h` (real passes) | `src/kernels/radices_real-inl.hpp` | Native real forward/backward passes (`radf*` / `radb*`) |
| `src/pffft_priv_impl.h` (reorder) | `src/kernels/reorder-inl.hpp` | `ordered` ↔ `unordered` AoSoA lane permutation |
| `src/pffft_priv_impl.h` (`zconvolve_*`) | `src/kernels/convolve-inl.hpp` | Shuffle-free AoSoA `zconvolve_accumulate` and `zconvolve_no_accu` |
| `src/pffft_dispatch.*`, `src/variants/*` | `src/pffft_hwy-inl.hpp` + `src/pffft_hwy.cpp` | `HWY_EXPORT` / `HWY_DYNAMIC_DISPATCH` & small-$N$ `CappedTag<T, 4>` fallback |

## Repository Structure

```text
HwyMyPFFFT/
├── CMakeLists.txt
├── LICENSE
├── AGENTS.md
├── README.md
├── include/hwymypffft/
│   ├── hwymypffft.hpp      # Umbrella public header
│   ├── error.hpp           # Status codes (no-exceptions compatible)
│   ├── spectrum.hpp        # UnorderedSpectrumView<T> with (N, layout_tag) metadata
│   ├── plan.hpp            # Plan<T> setup, scratch sizing, transform & convolution API
│   └── c_api.h             # Optional thin extern "C" ABI wrapper
├── src/
│   ├── pffft_hwy.cpp       # Highway foreach_target + HWY_EXPORT / HWY_DYNAMIC_DISPATCH
│   ├── pffft_hwy-inl.hpp   # Per-target kernel aggregator
│   └── kernels/
│       ├── simd_ops-inl.hpp
│       ├── radices_cplx-inl.hpp
│       ├── radices_real-inl.hpp
│       ├── reorder-inl.hpp
│       └── convolve-inl.hpp
├── tests/
│   └── test_smoke.cpp      # Parity & contract verification against marton78/pffft
├── bench/
│   └── bench_fft.cpp       # Single-process Fisher-Yates interleaved benchmark
└── scripts/
    └── oracle_mpmath.py    # 169-bit mpmath quantized-input reference oracle
```

## Build & Run

```bash
# Configure (fetches google/highway 1.4.0 and marton78/pffft for tests/bench)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Run tests
ctest --test-dir build --output-on-failure

# Run Debug build with ASan + UBSan
cmake -S . -B build-asan -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DHWYMYPFFFT_ENABLE_SANITIZERS=ON
cmake --build build-asan -j
ctest --test-dir build-asan --output-on-failure

# Run benchmark
./build/hwymypffft_bench
```

## Roadmap

- [x] **Phase 1:** Repository scaffolding, CMake + `FetchContent` pinning (`highway` 1.4.0 & `marton78/pffft`), public C++20/C contracts, Highway dynamic dispatch skeleton, and AoSoA `zconvolve_*` kernels.
- [ ] **Phase 2:** Direct port of `marton78/pffft` (`pffft_common.c` + `pffft_priv_impl.h`) at 128 bits (`hn::FixedTag<float, 4>` / `hn::CappedTag<T, 4>`) with parity against upstream `PFFFT`.
- [ ] **Phase 3:** Scalable `hn::ScalableTag<T>` generalization (`float` & `double`), 128-bit block-aware transposes, VLA safety audit, and small-$N$ fallback activation.
- [ ] **Phase 4:** Full mixed-radix ($2^a 3^b 5^c$, $N = 32 \dots 65536$) parity suite, `mpmath` 169-bit `double` verification, loop-scoped assembly audit, and single-process Fisher-Yates A/A benchmarks.

## License

BSD 3-Clause License (preserving the original PFFFT license by Julien Pommier, Márton Danóczy, and FFTPACK by Paul N. Swarztrauber). See [`LICENSE`](LICENSE).
