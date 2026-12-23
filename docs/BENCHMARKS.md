# Benchmarks

`hwymypffft_bench` links this library and upstream `marton78/pffft` in one process and interleaves them in random order, with a second copy of this library as an A/A noise probe.

## Every SIMD target

The library picks a Highway target at run time, so one binary holds several. `scripts/bench_isa.py` times each target the CPU can run:

```bash
cmake -S . -B build-rel -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build-rel -j
python3 scripts/bench_isa.py --bench-bin build-rel/hwymypffft_bench --cpu 1
```

It writes one CSV per target, a combined `results.csv` and `summary.md` to `bench/out/isa/`. A single target: `hwymypffft_bench --list-targets`, then `--target NAME --sizes 1024,65536`.

Upstream dispatches on its own, so each target is compared with the closest upstream variant:

| Target of this library | Upstream variant |
| :--- | :--- |
| SSE2, SSSE3, SSE4 | SSE baseline |
| AVX2, AVX3 and wider | x86-64-v3 (AVX2+FMA); upstream has no AVX-512 variant |
| NEON and SVE targets | NEON |

`double` on NEON, `SVE2_128` and the SSE targets is not like for like: upstream works four values wide there, on two 128-bit registers, while this library works two wide.

Width also depends on `N`. When a target has more than four lanes and `N` is not a multiple of 2·W² (real) or W² (complex), with W the lane count, the transform runs narrower. A sixteen-lane target (AVX-512 `float`) uses eight lanes if `N` is a multiple of 128 (real) or 64 (complex), and four otherwise; an eight-lane one uses four: 128-bit in `float`, 256-bit in `double`. On x86-64 and ARM64 upstream's `float` kernels are 128-bit; its `double` kernels are 256-bit on x86-64-v3.

The three-run tables below were measured before the eight-lane tier and before `SVE2_128` stopped being built by default: their AVX-512 columns at the sizes that changed width, and their `SVE2_128` column, describe the earlier behaviour.

## What fails a run

A run fails on a wrong result or a wrong target, never on speed.

- Before timing, each cell must reach 120 dB SNR in `float` or 290 dB in `double`: ordered transforms and convolution against upstream, unordered transforms by round trip.
- The plan must report the requested target.
- Convolution cells use noise inputs. With the two tones used by the other cells, a `float` convolution cannot meet 120 dB at large `N`: at `N = 16384` on AVX2 the port measured 124.0 dB and upstream 118.6 dB against a `double` reference (119.3 dB against each other).

CTest runs a short version (`hwymypffft_bench_isa`, `N = 128` and `16384`).

## CI

The `Benchmarks` workflow runs on pull requests and pushes to `main`, on an x86-64 and an ARM64 runner, with `N = 64 … 1048576`. The report is in the run summary; CSV files are attached as artifacts.

Hosted runners are shared virtual machines and their CPU model changes between runs. Read ratios next to the A/A drift: in the runs charted here the median over a run is 1% or less and single cells reach 29%.

The drift does not cover the difference between hosts. Two hosts of the same CPU model can disagree by far more: the EPYC 7763 run tabled below has `float` complex on `AVX2` at 0.89 (ordered) and 0.93 (unordered) on geometric mean over `N = 64 … 65536`, while three other 7763 hosts measured 1.09–1.13 and 1.18–1.23 with the same code ([run 51250039024](https://github.com/SalatielBM22/HwyMyPFFFT/actions/runs/51250039024)). To judge a change, time both versions on one host.

## Charts

`scripts/plot_bench.py` draws these from the raw CSV files in [`docs/bench/data/`](bench/data), listed with their run in `runs.csv`. They hold the five CPUs of the snapshot below.

```bash
python3 scripts/plot_bench.py    # needs matplotlib
```

![Each SIMD target against upstream PFFFT, one panel per CPU](bench/targets.png)

![float: each operation, every CPU on its dispatch target](bench/float.png)

![double: each operation, every CPU on its dispatch target](bench/double.png)

## Snapshot: 2026-12-23

Three CI runs with the same kernels, Clang 21.1.8, on the CPUs the hosted runners happened to have: [51234944162](https://github.com/SalatielBM22/HwyMyPFFFT/actions/runs/51234944162), [51226947426](https://github.com/SalatielBM22/HwyMyPFFFT/actions/runs/51226947426) and [51233606845](https://github.com/SalatielBM22/HwyMyPFFFT/actions/runs/51233606845). Ratio = upstream median time / this library's median time, **above 1.00 this library is faster**. Each cell is the lowest and highest ratio over `N = 256 … 1048576`. The first column of each table is the target dynamic dispatch picks on that CPU. `AVX3_DL` and `AVX3` are in the CSV files but not in the tables; the ends of their ranges are within 0.19 (EPYC 9V74) and 0.08 (Xeon) of the dispatch target's.

### x86-64

**AMD EPYC 7763** (see the note on hosts above)

| Operations | AVX2 | SSE4 | SSSE3 | SSE2 |
| :--- | :---: | :---: | :---: | :---: |
| `float` real transforms | 0.88–1.43 | 0.69–0.92 | 0.67–0.92 | 0.69–0.91 |
| `float` complex transforms | 0.81–1.02 | 0.85–0.98 | 0.86–0.98 | 0.84–0.98 |
| `float` convolution | 1.00–1.67 | 0.73–1.02 | 0.74–1.00 | 0.72–1.00 |
| `double` real, ordered | 0.70–0.94 | 0.75–0.88 | 0.73–0.89 | 0.69–0.89 |
| `double` complex | 0.76–0.95 | 0.77–1.01 | 0.80–1.01 | 0.73–0.98 |

**AMD EPYC 9V74**

| Operations | AVX3_ZEN4 | AVX2 | SSE4 | SSSE3 | SSE2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `float` real transforms | 0.76–1.36 | 1.14–1.48 | 0.73–0.91 | 0.76–0.90 | 0.75–0.91 |
| `float` complex transforms | 1.00–1.38 | 0.95–1.29 | 0.84–1.00 | 0.85–1.01 | 0.84–1.00 |
| `float` convolution | 0.78–1.65 | 0.90–1.75 | 0.75–1.01 | 0.75–1.01 | 0.74–0.99 |
| `double` real, ordered | 0.77–1.04 | 0.77–0.91 | 0.75–0.90 | 0.75–0.90 | 0.73–0.86 |
| `double` complex | 0.75–1.11 | 0.58–0.96 | 0.61–1.03 | 0.63–1.02 | 0.59–0.98 |

**Intel Xeon 6973P-C**

| Operations | AVX3_SPR | AVX2 | SSE4 | SSSE3 | SSE2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `float` real transforms | 0.68–1.22 | 0.58–1.34 | 0.53–0.90 | 0.52–0.88 | 0.52–0.90 |
| `float` complex transforms | 0.63–1.43 | 0.62–1.47 | 0.58–0.97 | 0.59–0.96 | 0.60–0.97 |
| `float` convolution | 0.67–1.82 | 0.94–1.58 | 0.70–1.01 | 0.72–0.99 | 0.72–1.04 |
| `double` real, ordered | 0.63–1.30 | 0.46–0.86 | 0.57–0.93 | 0.59–0.92 | 0.57–0.91 |
| `double` complex | 0.56–1.36 | 0.52–0.90 | 0.59–1.05 | 0.60–1.08 | 0.58–0.96 |

### ARM64

**Neoverse-N2**

| Operations | SVE2_128 | NEON_BF16 | NEON | NEON_WITHOUT_AES |
| :--- | :---: | :---: | :---: | :---: |
| `float` real transforms | 0.81–0.96 | 0.88–1.04 | 0.87–1.05 | 0.88–1.05 |
| `float` complex transforms | 0.84–0.93 | 0.93–1.08 | 0.94–1.08 | 0.92–1.16 |
| `float` convolution | 0.80–1.01 | 0.91–1.02 | 0.90–1.00 | 0.90–1.00 |
| `double` real, ordered | 0.78–0.81 | 0.87–0.95 | 0.87–0.95 | 0.87–0.94 |
| `double` complex | 0.77–0.88 | 0.87–0.97 | 0.81–0.97 | 0.87–0.97 |

**Neoverse-V3**

| Operations | SVE2_128 | NEON_BF16 | NEON | NEON_WITHOUT_AES |
| :--- | :---: | :---: | :---: | :---: |
| `float` real transforms | 0.67–0.93 | 0.72–1.00 | 0.71–1.00 | 0.71–1.00 |
| `float` complex transforms | 0.66–0.92 | 0.76–1.05 | 0.75–1.05 | 0.74–1.05 |
| `float` convolution | 0.85–0.98 | 0.97–1.02 | 0.99–1.02 | 0.97–1.01 |
| `double` real, ordered | 0.69–0.82 | 0.71–0.90 | 0.71–0.90 | 0.72–0.90 |
| `double` complex | 0.79–0.88 | 0.90–1.03 | 0.89–1.03 | 0.90–1.02 |

### What stands out

- On x86-64 the result depends on the CPU. At `N = 1048576`, `float` transforms on the dispatch target and on `AVX2` run at 1.10–1.20 on the EPYC 9V74, 0.89–1.11 on the EPYC 7763 and 0.58–0.79 on the Xeon.
- At `N = 64`, convolution is behind on every CPU and target: 0.41–0.52 on x86-64 and 0.71–0.92 on ARM64.
- On both ARM64 CPUs dynamic dispatch picked `SVE2_128`, which is slower than the `NEON` target on the same machine in all 64 cells of each: it took 12–14% longer on geometric mean, and under 1% longer in two cells. The default build now leaves out the SVE targets that can be picked on 128-bit vectors (`-DHWYMYPFFFT_ENABLE_SVE=ON` restores them).
- From `N = 256` up, `float` and `double` on the SSE targets trail upstream in most cells, and so does `double` on `AVX2`: all 21 cells on each of the three x86-64 CPUs.

### Eight-lane tier on AVX-512

One local measurement, not a CI run: a 2-vCPU cloud VM on an Intel Xeon (family 6, model 207), Clang 20.1.2, target `AVX3_SPR`, seven runs alternating the builds before and after the change. Each cell is how many times faster the `float` call became (median time relative to upstream before, divided by the same after).

| Transform | Lanes | Ordered forward | Unordered forward | Convolution |
| :--- | :---: | :---: | :---: | :---: |
| complex, `N = 64` | 4 → 8 | 1.33 | 1.41 | |
| complex, `N = 128` | 4 → 8 | 1.42 | 1.41 | |
| complex, `N = 384` | 4 → 8 | 1.65 | 1.67 | |
| real, `N = 128` | 4 → 8 | 0.89 | 0.94 | 1.41 |
| real, `N = 256` | 4 → 8 | 1.40 | 1.43 | 1.58 |
| real, `N = 384` | 4 → 8 | 1.29 | 1.39 | 1.43 |
| real, `N = 768` | 4 → 8 | 1.77 | 1.93 | 1.49 |

Real `N = 128` is the smallest size eight lanes can take: its transforms came out 6–11% slower and its convolution 41% faster. Cells whose width did not change ran between 0.80 and 1.08, which is the noise of this machine.

### AVX-512 since the previous snapshot

The 16-lane `float` finalize and preprocess path used to transpose with a scalar loop that Clang turned into gathers and scatters. On an EPYC 9V74, over the 26 `float` transform cells that run 16 lanes wide, `AVX3_ZEN4` and `AVX3_DL` took 1.63–1.66 times as long as `AVX2` on geometric mean before the fix ([run 51210983400](https://github.com/SalatielBM22/HwyMyPFFFT/actions/runs/51210983400)) and 1.03 times after it ([run 51226947426](https://github.com/SalatielBM22/HwyMyPFFFT/actions/runs/51226947426)), with single cells from 0.91 to 1.26. The Xeon Platinum 8370C, where `AVX3_DL` trailed `AVX2` by 1.37 times on geometric mean ([run 51178312939](https://github.com/SalatielBM22/HwyMyPFFFT/actions/runs/51178312939)), has not been measured since.
