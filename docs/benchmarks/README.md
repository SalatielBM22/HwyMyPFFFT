# Benchmarks

Every ratio here is **upstream PFFFT's median time divided by this library's**: above 1.00, HwyMyPFFFT is faster. Upstream is `marton78/pffft` at the pinned commit, built in the same binary.

## Results

<!-- BENCH_SYNC:START -->
### CI arm64 · Neoverse-N2

Commit `f1cd9f8`, 2026-12-25, Ubuntu clang version 21.1.8 (6ubuntu1), 15 rounds, CI run [51746532193](https://github.com/SalatielBM22/HwyMyPFFFT/actions/runs/51746532193).
Files: [results.csv](ci/arm64/results.csv) · [manifest.json](ci/arm64/manifest.json) · [summary.md](ci/arm64/summary.md)

Dispatch target `NEON_BF16`, geometric mean (lowest to highest) over all sizes:

|  | float real | float complex | float convolution | double real | double complex |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ratio | 0.96 (0.75–1.06) | **1.03** (0.93–1.12) | 0.95 (0.80–1.01) | 0.88 (0.74–0.94) | 0.96 (0.90–1.01) |

A/A noise: median 0.34%, worst cell 2.4%.

![Throughput: CI arm64 · Neoverse-N2](ci/arm64/throughput.png)

![Speed relative to PFFFT: CI arm64 · Neoverse-N2](ci/arm64/speedup.png)

![Every SIMD target: CI arm64 · Neoverse-N2](ci/arm64/targets.png)

### CI x86-64 · AMD EPYC 9V45 96-Core Processor

Commit `f1cd9f8`, 2026-12-25, Ubuntu clang version 21.1.8 (6ubuntu1), 15 rounds, CI run [51746532193](https://github.com/SalatielBM22/HwyMyPFFFT/actions/runs/51746532193).
Files: [results.csv](ci/x86-64/results.csv) · [manifest.json](ci/x86-64/manifest.json) · [summary.md](ci/x86-64/summary.md)

Dispatch target `AVX3_ZEN4`, geometric mean (lowest to highest) over all sizes:

|  | float real | float complex | float convolution | double real | double complex |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ratio | **1.22** (0.77–1.84) | **1.33** (0.89–2.02) | **1.36** (0.48–3.30) | **1.05** (0.84–1.61) | **1.24** (0.84–1.68) |

A/A noise: median 1.63%, worst cell 32.8%.

![Throughput: CI x86-64 · AMD EPYC 9V45 96-Core Processor](ci/x86-64/throughput.png)

![Speed relative to PFFFT: CI x86-64 · AMD EPYC 9V45 96-Core Processor](ci/x86-64/speedup.png)

![Every SIMD target: CI x86-64 · AMD EPYC 9V45 96-Core Processor](ci/x86-64/targets.png)

### Cortex-A78

Commit `9d76ec3`, 2026-12-23, clang version 21.1.8, 15 rounds, measured by hand, pinned to CPU 7.
Files: [results.csv](hosts/cortex-a78/results.csv) · [manifest.json](hosts/cortex-a78/manifest.json) · [summary.md](hosts/cortex-a78/summary.md)

Dispatch target `NEON`, geometric mean (lowest to highest) over all sizes:

|  | float real | float complex | float convolution | double real | double complex |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ratio | 0.92 (0.69–1.10) | 0.88 (0.56–1.04) | 0.97 (0.81–1.03) | 0.87 (0.77–0.94) | 0.88 (0.71–1.23) |

A/A noise: median 0.36%, worst cell 12.2%.

![Throughput: Cortex-A78](hosts/cortex-a78/throughput.png)

![Speed relative to PFFFT: Cortex-A78](hosts/cortex-a78/speedup.png)

![Every SIMD target: Cortex-A78](hosts/cortex-a78/targets.png)
<!-- BENCH_SYNC:END -->

## Where the data lives

| Directory | What it holds | Written by |
| :--- | :--- | :--- |
| `ci/x86-64/`, `ci/arm64/` | the latest run of `main` on each hosted runner | the `Benchmarks` workflow |
| `hosts/<machine>/` | runs on real hardware | you, with the commands below |
| `snapshots/<date>/` | frozen records | nothing regenerates them |

A report directory holds `results.csv` (one row per type, operation, size and target, with medians, A/A drift, tail latencies and the SNR gate), `mixed.csv` (the same columns for the mixed sizes), `manifest.json` (commit, compiler, CPU, Highway and PFFFT revisions, settings), `summary.md` and three charts. The tables above and in the main README are generated from `results.csv` and `manifest.json`: do not edit them by hand.

## Measuring a machine

```bash
cmake -S . -B build-rel -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-rel -j
python3 scripts/bench_isa.py --bench-bin build-rel/hwymypffft_bench --cpu 1 \
  --label my-machine --out-dir docs/benchmarks/hosts/my-machine
python3 scripts/plot_bench.py docs/benchmarks/hosts/my-machine   # needs matplotlib
python3 scripts/sync_bench_docs.py
```

Pin with `--cpu` to a performance core on big.LITTLE parts. Without `--out-dir` the report goes to `bench/out/isa/`, which git ignores, as it does the per-target CSV files.

One target, or a few sizes: `hwymypffft_bench --list-targets`, then `--target NAME --sizes 1024,65536`. Run by hand like this, the binary has its own, longer defaults (31 rounds, 2500 samples, up to `N = 65536`, 16384 for `double`).

## Method

- One process links both libraries and interleaves them in Fisher-Yates random order. A second instance of this library, with its own buffers, is the A/A noise probe.
- `bench_isa.py` times eight sizes, `N = 64 … 1048576`, each four times the previous, with 15 rounds and 200 per-call samples per cell.
- It then times `N = 96, 480, 960, 1536, 4800, 19200, 48000`, sizes with factors of 3 and 5, several of which run four lanes wide. They go to `mixed.csv` and to their own tables in `summary.md`, and no mean in these documents includes them.
- The library holds several Highway targets and each one the CPU runs is forced in turn. Upstream dispatches on its own, so each target is compared with the closest upstream variant:

| Target of this library | Upstream variant |
| :--- | :--- |
| SSE2, SSSE3, SSE4 | SSE baseline |
| AVX2, AVX3 and wider | built for x86-64-v3: AVX for `double`, the four-wide SSE code for `float` |
| NEON and SVE targets | NEON |

`float` cells cover real and complex transforms, ordered and unordered, and spectral convolution. `double` cells cover real ordered and complex ordered and unordered; `double` real unordered and `double` convolution are not timed.

`double` on NEON, `SVE2_128` and the SSE targets is not like for like: upstream works four values wide there, on two 128-bit registers, while this library works two wide. The reverse holds for `float` on AVX2 and wider: upstream stays four wide while this library goes to eight or sixteen.

The width also depends on `N`, so a wide target does not always run at full width. See [the width rule](../ARCHITECTURE.md#width-and-dispatch).

## What fails a run

A run fails on a wrong result or a wrong target, never on speed.

- Before timing, each cell must reach 120 dB SNR in `float` or 290 dB in `double`: ordered transforms and convolution against upstream, unordered transforms by round trip.
- The plan must report the requested target.
- Convolution cells use noise inputs. With the two tones of the other cells a `float` convolution cannot reach 120 dB at large `N`: at `N = 16384` on AVX2 the port measured 124.0 dB and upstream 118.6 dB against a `double` reference.

CTest runs a short version (`hwymypffft_bench_isa`, `N = 128` and `16384`).

## Reading the numbers

- Hosted runners are shared virtual machines and their CPU model changes between runs. A table that moved between two commits may only mean the runner changed: check `manifest.json`.
- A/A drift is the noise floor inside one run. It does not cover the difference between two hosts of the same CPU model, which can exceed 25% ([run 51250039024](https://github.com/SalatielBM22/HwyMyPFFFT/actions/runs/51250039024)).
- To judge a change, time the old and the new build on one host.
