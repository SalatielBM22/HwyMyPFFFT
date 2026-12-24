# HwyMyPFFFT Agent Guidelines

Build commands, test procedures and conventions for this repository. It is a **direct port** (not a clean-room rewrite) of [`marton78/pffft`](https://github.com/marton78/pffft) at commit `4d219e1fa29609b74b6026aa41b902b91d67db1c` to C++20, with [Google Highway](https://github.com/google/highway) 1.4.0 as the only SIMD backend. BSD 3-Clause.

## Build Commands

```bash
# Release, dynamic dispatch (the default)
cmake -S . -B build-rel -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-rel -j

# ASan + UBSan
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DHWYMYPFFFT_ENABLE_SANITIZERS=ON
cmake --build build-asan -j

# Static dispatch for AVX2. Without -maes -mpclmul Highway silently picks SSSE3.
cmake -S . -B build-static -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DHWYMYPFFFT_STATIC_DISPATCH=ON \
  -DCMAKE_C_FLAGS="-march=x86-64-v3 -maes -mpclmul" \
  -DCMAKE_CXX_FLAGS="-march=x86-64-v3 -maes -mpclmul"
cmake --build build-static -j

# Scalar target only
cmake -S . -B build-scalar -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS=-DHWY_COMPILE_ONLY_SCALAR -DCMAKE_CXX_FLAGS=-DHWY_COMPILE_ONLY_SCALAR
cmake --build build-scalar -j
```

Options: `HWYMYPFFFT_BUILD_TESTS`, `HWYMYPFFFT_BUILD_BENCHMARKS`, `HWYMYPFFFT_BUILD_C_API`, `HWYMYPFFFT_BUILD_PFFFT_COMPAT`, `HWYMYPFFFT_BUILD_PFFASTCONV` (all `ON`), `HWYMYPFFFT_INSTALL` (`ON` at top level), `HWYMYPFFFT_ENABLE_SVE`, `HWYMYPFFFT_STATIC_DISPATCH`, `HWYMYPFFFT_ENABLE_SANITIZERS` (all `OFF`). The configure step downloads Highway and upstream PFFFT.

## Test Commands

```bash
ctest --test-dir build-rel --output-on-failure

# One test
ctest --test-dir build-rel -R hwymypffft_parity --output-on-failure

# With sanitizers
ASAN_OPTIONS=halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  ctest --test-dir build-asan --output-on-failure
```

| CTest name | What it checks |
| :--- | :--- |
| `hwymypffft_smoke` | public API basics |
| `hwymypffft_parity` | results against upstream PFFFT, both precisions, mixed radix, unaligned buffers |
| `hwymypffft_ergun` | algebraic identities (impulse, linearity, shift) and numerical stress inputs |
| `hwymypffft_c_api` | the C wrapper, compiled as C: error contract, reorder and convolution results |
| `hwymypffft_contract_rt` | error order, no allocation in execution, run-time target switching |
| `hwymypffft_split` | split complex and real transforms give bit for bit what the unsplit ones give, on every width; the split policy; plans past the threshold against upstream |
| `hwymypffft_widths` | every kernel width the target has, from 1 lane up, against upstream; whole-line radix-4 stores |
| `hwymypffft_dispatch_policy` | the width rule and the ARM64 target list |
| `hwymypffft_threads` | one plan shared by four threads, bit-identical results |
| `hwymypffft_zero_phase` | zero-phase filtering against a direct circular convolution, on every target |
| `hwymypffft_upstream_{float,double,cpp}` | upstream's own `test_pffft.c` and `test_pffft.cpp`, run against `HwyMyPFFFT::pffft` |
| `hwymypffft_pffft_compat` | what that library does differently: size helpers, names, a shared setup with `work == NULL` |
| `hwymypffft_upstream_fastconv{,_sym,_direct}` | upstream's own `PFFASTCONV` tests, as its quick run: 124 to 144 taps (two of those lengths with `--sym`) |
| `hwymypffft_pffastconv_modes` | what those leave out: one-FFT complex data, correlation, blocks up to 8192, against a direct convolution |
| `hwymypffft_bench_isa` | the benchmark on every target the CPU has, with its SNR gate |

Script checks:

```bash
python3 -m unittest discover -s scripts -p 'test_*.py'   # chart images are skipped without matplotlib
python3 scripts/check_headers.py
python3 scripts/sync_bench_docs.py --check
python3 scripts/check_quickstart.py --highway build-rel/_deps/highway-src
python3 scripts/check_install.py --build build-rel
python3 scripts/verify_oracle_mpmath.py --parity-bin build-rel/hwymypffft_parity   # needs mpmath
```

## Which check a change needs

| Change | Required |
| :--- | :--- |
| Anything | `ctest` (release and ASan + UBSan) and the script checks |
| Kernels, plan setup, twiddles, radix order, scaling | the mpmath oracle; `float` SNR above 120 dB and Parseval error below 1e-5 against upstream |
| Kernels, compiler flags | the assembly audit on x86-64 AVX2 and ARM64 NEON |
| Width or target policy | `hwymypffft_dispatch_policy` and `hwymypffft_widths`, plus a benchmark on a CPU with that width |
| Anything that claims speed | an old-against-new benchmark on one host (below) |
| README code blocks | `check_quickstart.py` |
| Public headers, CMake targets or install rules | `check_install.py` |
| `compat/` | the `upstream_*`, `pffft_compat` and `pffastconv_modes` tests, and `check_install.py` |

`hwymypffft_parity` compares both precisions with upstream (`float` SNR above 120 dB, `double` above 290 dB). The reference for accuracy is the 50-digit oracle, `scripts/verify_oracle_mpmath.py`, which works from the quantized input bytes: do not settle a `double` question with another double-precision library. The oracle covers complex transforms in both directions and real forward, at `N` = 32, 64, 96, 128, 160 and 256, and complex ones also at 16 and 48; real backward and larger sizes rest on the parity and round-trip tests.

## Assembly audit

```bash
python3 scripts/audit_asm.py --archive build-rel/libhwymypffft.a \
  --compile-commands build-rel/compile_commands.json \
  --namespace "hwymypffft::N_AVX2::" --arch x86_64 --budget scripts/spill_budget.json

python3 scripts/audit_asm.py --archive build-rel/libhwymypffft.a \
  --compile-commands build-rel/compile_commands.json \
  --namespace "hwymypffft::N_NEON::" --arch aarch64 --budget scripts/spill_budget.json
```

Inside loops: no `vzeroupper`, calls or indirect branches, and no vector stack traffic beyond `scripts/spill_budget.json`. **Never raise a budget entry without a stated reason and a measurement.** Moving a spill behind a pointer hides it from the audit and is not a fix. The counts in that file come from the Clang of the `ubuntu-26.04` image (21.1.8). Other versions differ: Clang 18.1.3 exceeds them. Policy and blind spots: `docs/AUDIT.md`.

## Targets and width

- `W`-lane execution needs `N` to be a multiple of `2·W²` (real) or `W²` (complex). `src/width_policy.hpp` picks the native width, then eight lanes, then four. Change the rule there, not in kernels.
- The ARM64 default build leaves out `SVE2_128`, `SVE2` and `SVE` (`src/target_policy.hpp`). Include that header before any Highway header in every translation unit that must agree with the library.
- `InterleaveLower` / `InterleaveUpper` work inside 128-bit blocks. Use `LoadInterleaved2` / `StoreInterleaved2` for AoS↔SoA and explicit block permutations for transposes.
- `Lanes(d)` is a run-time value on SVE and RVV: never size a stack array with it.

## Benchmarking

```bash
python3 scripts/bench_isa.py --bench-bin build-rel/hwymypffft_bench --cpu 1   # to bench/out/isa/
./build-rel/hwymypffft_bench --list-targets
./build-rel/hwymypffft_bench --target NEON --sizes 1024,65536 --cpu 7
```

- Ratios are upstream time over ours. The library is interleaved with upstream in random order, with a second instance of itself as the A/A probe; per-call p50, p99 and p99.9 are recorded.
- A ratio means little without the A/A drift of the same run, and hosted runners are noisy: hosts of one CPU model can differ by more than 25%. To judge a change, run old and new on the same machine.
- Pin to a performance core on big.LITTLE parts.
- Published numbers live in `docs/benchmarks/`. The tables between `BENCH_SYNC` markers are generated: run `scripts/sync_bench_docs.py`, do not edit them.
- On `main`, the `Benchmarks` workflow commits `docs/benchmarks/ci/*` itself. Do not commit CI reports by hand, except to seed a new directory.
- Adding a host: `docs/benchmarks/README.md`, "Measuring a machine".

## Code Style Guidelines

### Language and files

- C++20, no extensions; the C wrapper's header must compile as C.
- `include/hwymypffft/` public headers, `src/kernels/*-inl.hpp` per-target code, `tests/test_*.cpp`, `bench/`, `scripts/*.py`.
- `compat/include/pffft/` holds upstream's headers and `compat/upstream/` its sources that need only those headers: both verbatim, take them from upstream and never edit them. `compat/src/` implements the headers over `Plan<T>`.
- Keep a source file at 150–400 lines; split it above 600. Never recreate upstream's single large implementation header.
- Every C or C++ file starts with the copyright lines that `scripts/check_headers.py` requires. Ported files keep the upstream authors.

### Naming

- Types `PascalCase` (`Plan`, `Status`), public methods `snake_case` (`try_create`, `transform_ordered`).
- Enumerators and constants `kCamelCase` (`kForward`, `kMinTransformSize`).
- Kernel functions `PascalCase` (`RunReorder`, `PassCplx8`).
- Macros `HWYMYPFFFT_UPPER_CASE`; C symbols `hwymypffft_*` with an `_f32` / `_f64` suffix.

### Includes and layout

- Per-target headers use the `HWY_TARGET_TOGGLE` guard and live in `namespace hwymypffft::HWY_NAMESPACE`, with `namespace hn = hwy::HWY_NAMESPACE`.
- Project includes are written from the repository root (`"src/width_policy.hpp"`, `"hwymypffft/plan.hpp"`).
- Two-space indent, lines up to about 100 columns.

### Errors and memory

- Return `Status`; never throw. Check arguments before writing any output.
- Allocate only in `Plan<T>::try_create`. No allocation in transforms, reorder or convolution.
- Assume only `alignof(T)` for caller buffers: `LoadU` / `StoreU`, and `HWY_RESTRICT` where buffers cannot overlap.
- No `-ffast-math`, `-Ofast` or `-funsafe-math-optimizations`.
- No stubs or placeholder paths in library code.

### Comments

Say why, and what is not obvious from the code: the layout of a buffer, the reason for a limit, the measurement behind a choice. Name the upstream function a kernel ports.

## Platform notes

- **GCC with SVE enabled** (for example `-mcpu=native` on Neoverse) cannot compile the NEON targets, so such a build keeps the SVE ones.
- **Android (Termux)** builds natively with Clang; pin benchmarks to a big core with `--cpu`.
- **CI images**: the jobs that audit assembly or publish benchmarks run on `ubuntu-26.04`, because the spill budget and the published numbers depend on the compiler version.

## Git and pull requests

- Conventional commit messages in English (`fix:`, `feat:`, `perf:`, `docs:`, `build:`, `test:`), with a body that says why.
- No tool or AI attribution trailers.
- A pull request states what was run and what was not, and adds a line to `CHANGELOG.md` for any change a user can see.
