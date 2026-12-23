# Benchmarks

Every ratio here is **upstream PFFFT's median time divided by this library's**: above 1.00, HwyMyPFFFT is faster. Upstream is `marton78/pffft` at the pinned commit, built in the same binary.

## Results

<!-- BENCH_SYNC:START -->
No benchmark data is committed yet.
<!-- BENCH_SYNC:END -->

## Where the data lives

| Directory | What it holds | Written by |
| :--- | :--- | :--- |
| `ci/x86-64/`, `ci/arm64/` | the latest run of `main` on each hosted runner | the `Benchmarks` workflow |
| `hosts/<machine>/` | runs on real hardware | you, with the commands below |
| `snapshots/<date>/` | frozen records | nothing regenerates them |

A report directory holds `results.csv` (one row per type, operation, size and target, with medians, A/A drift, tail latencies and the SNR gate), `manifest.json` (commit, compiler, CPU, Highway and PFFFT revisions, settings), `summary.md` and three charts. The tables above and in the main README are generated from `results.csv` and `manifest.json`: do not edit them by hand.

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

One target, or a few sizes: `hwymypffft_bench --list-targets`, then `--target NAME --sizes 1024,65536`.

## Method

- One process links both libraries and interleaves them in Fisher-Yates random order. A second instance of this library, with its own buffers, is the A/A noise probe.
- Sizes `N = 64 … 1048576`; 15 rounds and 200 per-call samples per cell unless told otherwise.
- The library holds several Highway targets and each one the CPU runs is forced in turn. Upstream dispatches on its own, so each target is compared with the closest upstream variant:

| Target of this library | Upstream variant |
| :--- | :--- |
| SSE2, SSSE3, SSE4 | SSE baseline |
| AVX2, AVX3 and wider | x86-64-v3 (AVX2+FMA) |
| NEON and SVE targets | NEON |

`double` on NEON, `SVE2_128` and the SSE targets is not like for like: upstream works four values wide there, on two 128-bit registers, while this library works two wide.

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
