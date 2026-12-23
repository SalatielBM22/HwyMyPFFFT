# Benchmarks

`hwymypffft_bench` links this library and upstream `marton78/pffft` in one process and interleaves them in random order, with a second copy of this library as an A/A noise probe.

## Every SIMD target

The library picks a Highway target at run time, so one binary holds several. `scripts/bench_isa.py` times each target the CPU can run:

```bash
cmake -S . -B build-rel -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build-rel -j
python3 scripts/bench_isa.py --bench-bin build-rel/hwymypffft_bench --cpu 1
```

It writes one CSV per target, a combined `results.csv` and `summary.md` to `bench/out/isa/`. A single target: `hwymypffft_bench --list-targets`, then `--target NAME --sizes 1024,65536`.

Upstream dispatches on its own, so each target is compared with the upstream variant of the same width:

| Target of this library | Upstream variant |
| :--- | :--- |
| SSE2, SSSE3, SSE4 | SSE baseline |
| AVX2, AVX3 and wider | x86-64-v3 (AVX2+FMA); upstream has no AVX-512 variant |
| NEON and SVE targets | NEON |

`double` on NEON and on the SSE targets is not like for like: upstream works four values wide there, on two 128-bit registers, while this library works two wide.

## What fails a run

A run fails on a wrong result or a wrong target, never on speed.

- Before timing, each cell must reach 120 dB SNR in `float` or 290 dB in `double`: ordered transforms and convolution against upstream, unordered transforms by round trip.
- The plan must report the requested target.
- Convolution cells use noise inputs. With the two tones used by the other cells, a `float` convolution cannot meet 120 dB at large `N`: at `N = 16384` on AVX2 the port measured 124.0 dB and upstream 118.6 dB against a `double` reference (119.3 dB against each other).

CTest runs a short version (`hwymypffft_bench_isa`, `N = 128` and `16384`).

## CI

The `Benchmarks` workflow runs on pull requests and pushes to `main`, on an x86-64 and an ARM64 runner, with `N = 64 … 1048576`. The report is in the run summary; CSV files are attached as artifacts.

Hosted runners are shared virtual machines and their CPU model changes between runs. Read ratios next to the A/A drift: medians of about 1% or less, with single cells up to 16% in the two runs tabled below and 25% on the Xeon 8370C.

## Charts

`scripts/plot_bench.py` draws these from the raw CSV files in [`docs/bench/data/`](bench/data), listed in `runs.csv`. They hold the two CI runs tabled below and one more, [51178312939](https://github.com/SalatielBM22/HwyMyPFFFT/actions/runs/51178312939), which landed on a third x86-64 CPU, an Intel Xeon Platinum 8370C.

```bash
python3 scripts/plot_bench.py    # needs matplotlib
```

![Each SIMD target against upstream PFFFT, one panel per CPU](bench/targets.png)

![float: each operation, every CPU on its dispatch target](bench/float.png)

![double: each operation, every CPU on its dispatch target](bench/double.png)

**Dispatch picks a slow target on the Xeon 8370C.** It selects `AVX3_DL`, which on that machine takes more time than this library's own `AVX2` target in 44 of 64 cells (over 5% more), 1.37 times as long on geometric mean. The worst cell, `float` complex unordered at `N = 256`, takes 804 ns on `AVX3_DL`, 179 ns on `AVX2` and 344 ns on `SSE2`. On the Xeon 6975P-C, `AVX3_SPR` is ahead of `AVX2` on geometric mean (0.94 times as long). In the code measured here, the extra time was in the `float` finalize and preprocess step: its 16-lane path transposed with a scalar loop that Clang turned into gather and scatter instructions, and ran a generic 16-point DFT. Both have since been replaced; the Xeon 8370C has not been measured again, and the tables below predate the change.

## Snapshot: 2026-12-22

Two CI runs of the same library code, Clang 21.1.8, on the CPUs the hosted runners happened to have: [51170999419](https://github.com/SalatielBM22/HwyMyPFFFT/actions/runs/51170999419) and [51174661773](https://github.com/SalatielBM22/HwyMyPFFFT/actions/runs/51174661773). Ratio = upstream median time / this library's median time, **above 1.00 this library is faster**. Each cell is the lowest and highest ratio over `N = 256 … 1048576`.

### x86-64

**AMD EPYC 7763**

| Operations | AVX2 | SSE4 | SSSE3 | SSE2 |
| :--- | :---: | :---: | :---: | :---: |
| `float` real transforms | 0.97–1.36 | 0.73–0.92 | 0.73–0.90 | 0.73–0.93 |
| `float` complex transforms | 1.05–1.32 | 0.87–1.01 | 0.85–0.98 | 0.86–0.99 |
| `float` convolution | 1.03–1.68 | 0.74–0.99 | 0.74–1.00 | 0.74–1.00 |
| `double` real, ordered | 0.76–0.84 | 0.75–0.89 | 0.73–0.90 | 0.69–0.93 |
| `double` complex | 0.73–1.02 | 0.70–1.00 | 0.73–1.02 | 0.71–1.00 |

**Intel Xeon 6975P-C** (dispatch picks `AVX3_SPR`; the ranges for `AVX3_DL` and `AVX3` end within 0.07 of its ranges)

| Operations | AVX3_SPR | AVX2 | SSE4 | SSSE3 | SSE2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `float` real transforms | 0.67–0.99 | 0.52–1.25 | 0.46–0.92 | 0.46–0.89 | 0.47–0.92 |
| `float` complex transforms | 0.54–1.23 | 0.57–1.39 | 0.57–0.98 | 0.56–0.98 | 0.55–0.99 |
| `float` convolution | 0.68–2.07 | 1.00–1.85 | 0.73–1.00 | 0.71–1.13 | 0.71–1.03 |
| `double` real, ordered | 0.58–1.37 | 0.41–0.91 | 0.51–0.90 | 0.51–0.92 | 0.51–0.90 |
| `double` complex | 0.53–1.49 | 0.49–0.90 | 0.54–1.06 | 0.53–1.06 | 0.53–0.95 |

### ARM64

**Neoverse-N2**

| Operations | SVE2_128 | NEON_BF16 | NEON | NEON_WITHOUT_AES |
| :--- | :---: | :---: | :---: | :---: |
| `float` real transforms | 0.80–0.96 | 0.86–1.03 | 0.84–1.05 | 0.84–1.06 |
| `float` complex transforms | 0.83–0.93 | 0.91–1.08 | 0.93–1.09 | 0.93–1.08 |
| `float` convolution | 0.79–0.99 | 0.91–1.03 | 0.91–1.01 | 0.91–1.04 |
| `double` real, ordered | 0.78–0.81 | 0.84–0.94 | 0.87–0.95 | 0.87–0.94 |
| `double` complex | 0.76–0.88 | 0.79–0.97 | 0.79–1.00 | 0.78–0.98 |

**Neoverse-V3**

| Operations | SVE2_128 | NEON_BF16 | NEON | NEON_WITHOUT_AES |
| :--- | :---: | :---: | :---: | :---: |
| `float` real transforms | 0.67–0.93 | 0.73–1.00 | 0.72–1.00 | 0.72–1.00 |
| `float` complex transforms | 0.65–0.91 | 0.74–1.04 | 0.73–1.05 | 0.74–1.05 |
| `float` convolution | 0.85–0.95 | 0.97–1.05 | 0.96–1.04 | 0.97–1.06 |
| `double` real, ordered | 0.69–0.82 | 0.72–0.91 | 0.72–0.90 | 0.72–0.90 |
| `double` complex | 0.80–0.88 | 0.90–1.02 | 0.90–1.06 | 0.90–1.00 |

### What stands out

- On x86-64 the result depends on the CPU. `float` on AVX2 is mostly ahead on the EPYC, but on the Xeon it falls behind at large `N`: at `N = 1048576` the `float` transforms run at 0.52–0.72 on `AVX3_SPR` and `AVX2`.
- At `N = 64`, convolution is behind everywhere: 0.41–0.53 on x86-64 and 0.71–0.92 on ARM64.
- On both ARM64 CPUs dynamic dispatch picks `SVE2_128`, which is slower than the `NEON` target on the same machine in all 64 cells on Neoverse-N2 and 63 of 64 on Neoverse-V3 (the exception is `float` convolution at `N = 1048576`).
- `float` on the SSE targets and `double` on x86-64 trail upstream at most sizes.
