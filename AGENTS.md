# AGENTS.md — HwyMyPFFFT Engineering Specification

## Project Identity & Scope
- **Repository:** `SalatielBM22/HwyMyPFFFT`
- **Nature:** **Direct port** (not clean-room) of [`marton78/pffft`](https://github.com/marton78/pffft) (commit `4d219e1fa29609b74b6026aa41b902b91d67db1c`) into modern **C++20** using **Google Highway (`hwy` 1.4.0)** as the sole SIMD backend.
- **License:** BSD 3-Clause (preserve upstream PFFFT copyright headers in all ported files).

## Mandatory Technical Invariants

1. **Modular File Budget (Anti-God-File):**
   - Never recreate upstream's 286 KB `pffft_priv_impl.h` monolith. Keep every header/source module focused (`150–400` LOC target; split if exceeding `600` LOC) under `include/hwymypffft/` and `src/kernels/*-inl.hpp`.
2. **Google Highway 128-Bit Block & VLA Rules:**
   - In AVX2/AVX-512, `hn::InterleaveLower` / `hn::InterleaveUpper` operate **within each 128-bit block**, not across the full vector. Use `hn::LoadInterleaved2` / `hn::StoreInterleaved2` for AoS↔SoA and explicit cross-block permutations (`InterleaveLowerBlocks`/`InterleaveUpperBlocks` in Highway 1.4.0 or 128-bit block decomposition) for `lanes x lanes` transposes.
   - For Scalable Vector Extension targets (**ARM SVE/SVE2, RISC-V RVV**), `hn::Lanes(d)` is a **runtime value**, never `constexpr`. Never declare stack arrays sized with `hn::Lanes(d)`.
3. **Small-$N$ Automatic Fallback:**
   - A plan runs `W` lanes wide only when `N` is a multiple of `2W^2` (real) or `W^2` (complex). Otherwise `Plan<T>::try_create` must dispatch it narrower: to `hn::CappedTag<T, 8>` on targets with more than 8 lanes when `N` allows eight, and to `hn::CappedTag<T, 4>` otherwise (e.g., real `N = 32, 64` on AVX2/AVX-512). The rule lives in `src/width_policy.hpp`.
   - On ARM64 the default build leaves out `SVE2_128`, `SVE2` and `SVE` (measured slower than NEON on 128-bit cores); see `src/target_policy.hpp` for the builds it does not apply to.
4. **Real-Time Memory & Boundary Safety:**
   - Zero heap allocations during `transform_unordered`, `transform_ordered`, `zconvolve_accumulate`, `zconvolve_no_accu`, and `reorder`.
   - Never assume caller buffers are aligned beyond `alignof(T)`: use `hn::LoadU` / `hn::StoreU` on public input/output pointers, `HWY_RESTRICT` on non-overlapping pointers, and `hwy::AllocateAligned<T>` for internal twiddles/scratch.
   - Never enable global `-ffast-math` (prevents `crtfastmath.o` linkage and preserves IEEE 754 semantics).
5. **Verification & Benchmarking Discipline:**
   - Gate all PRs/phases on `RelWithDebInfo` with `-DHWYMYPFFFT_ENABLE_SANITIZERS=ON` (ASan + UBSan) and `ctest`.
   - Validate `float` against `marton78/pffft` (`SNR > 120 dB`, Parseval `< 1e-5`) and `double` against `scripts/oracle_mpmath.py` (`dps=50`, 169-bit over quantized input bytes).
   - Gate hot loops with `scripts/audit_asm.py`: zero `vzeroupper`, calls and indirect branches inside loops; zero vector stack traffic except the entries in `scripts/spill_budget.json`. Never raise a budget entry without a stated reason and a measurement (see `docs/AUDIT.md`).
   - Run single-process Fisher-Yates interleaved rounds with an independent-allocation A/A noise band and per-call tail percentiles (`p50`, `p99`, `p99.9`).
