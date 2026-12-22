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

Hosted runners are shared virtual machines and their CPU model changes between runs. Read ratios next to the A/A drift: typically under 1%, with single cells above 10%.

## Snapshot: 2026-12-22

[CI run 51170999419](https://github.com/SalatielBM22/HwyMyPFFFT/actions/runs/51170999419), Clang 21.1.8. Ratio = upstream median time / this library's median time, **above 1.00 this library is faster**. Each cell is the lowest and highest ratio over `N = 256 … 1048576`.

**x86-64, AMD EPYC 7763**

| Operations | AVX2 | SSE4 | SSSE3 | SSE2 |
| :--- | :---: | :---: | :---: | :---: |
| `float` real transforms | 0.97–1.36 | 0.73–0.92 | 0.73–0.90 | 0.73–0.93 |
| `float` complex transforms | 1.05–1.32 | 0.87–1.01 | 0.85–0.98 | 0.86–0.99 |
| `float` convolution | 1.03–1.68 | 0.74–0.99 | 0.74–1.00 | 0.74–1.00 |
| `double` real, ordered | 0.76–0.84 | 0.75–0.89 | 0.73–0.90 | 0.69–0.93 |
| `double` complex | 0.73–1.02 | 0.70–1.00 | 0.73–1.02 | 0.71–1.00 |

**ARM64, Neoverse-N2**

| Operations | SVE2_128 | NEON_BF16 | NEON | NEON_WITHOUT_AES |
| :--- | :---: | :---: | :---: | :---: |
| `float` real transforms | 0.80–0.96 | 0.86–1.03 | 0.84–1.05 | 0.84–1.06 |
| `float` complex transforms | 0.83–0.93 | 0.91–1.08 | 0.93–1.09 | 0.93–1.08 |
| `float` convolution | 0.79–0.99 | 0.91–1.03 | 0.91–1.01 | 0.91–1.04 |
| `double` real, ordered | 0.78–0.81 | 0.84–0.94 | 0.87–0.95 | 0.87–0.94 |
| `double` complex | 0.76–0.88 | 0.79–0.97 | 0.79–1.00 | 0.78–0.98 |

What stands out:

- At `N = 64`, convolution is well behind: 0.48–0.53 on x86-64 and 0.71–0.81 on ARM64.
- On Neoverse-N2, dynamic dispatch picks `SVE2_128`, which is slower than the `NEON` target on the same machine.
- `float` on the SSE targets and `double` on x86-64 trail upstream at most sizes.
