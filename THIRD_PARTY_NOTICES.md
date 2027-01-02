# Third-Party Notices

`HwyMyPFFFT` is licensed under the BSD 3-Clause License ([LICENSE](LICENSE)) and follows a strict clean-room policy: no GPL-licensed code (such as FFTW source code) is read, copied, or linked.

The project derives from, vendors, or depends on the following permissively licensed third-party components:

## 1. PFFFT & FFTPACK v4 (Derived & Compatibility Headers)
- **Upstream**: [`marton78/pffft`](https://github.com/marton78/pffft) pinned at commit `4d219e1fa29609b74b6026aa41b902b91d67db1c` (derived from Julien Pommier's PFFFT and Paul N. Swarztrauber's FFTPACK v4 / NCAR UCAR).
- **License**: BSD-like (PFFFT & FFTPACK notices preserved in [LICENSE](LICENSE); `pffastconv` notice in [compat/upstream/LICENSE.pffastconv](compat/upstream/LICENSE.pffastconv)).
- **Location**: Ported Highway kernels in `src/`, verbatim compatibility headers/sources in `compat/include/pffft/` and `compat/upstream/`.

## 2. pocketfft (Vendored, Optional `HwyMyPFFFT::ext` Only)
- **Upstream**: [`mreineck/pocketfft`](https://github.com/mreineck/pocketfft) (`cpp` branch, commit `2b80f5e8f323e5c5f5aa8f4f579265d9c364728d`).
- **License**: BSD 3-Clause ([third_party/pocketfft/LICENSE.md](third_party/pocketfft/LICENSE.md)); header-internal notices also record BSD 3-Clause copyright/permission for odd-sized DCT-IV (`T_dcst4`, Matteo Frigo, Steven G. Johnson, and Massachusetts Institute of Technology), `prev_good_size` search (Tan Ping Liang, Peter Bell), and integer-overflow safeguards in `good_size` (Cris Luengo).
- **Location**: Vendored verbatim in `third_party/pocketfft/`:
  - `pocketfft_hdronly.h` (`sha256: c24d4e4ad1bc3a4b58fe658b90f3675588d5cb73787fb728e439fa1135c1fe5d`)
  - `LICENSE.md` (`sha256: a85ca13fdf90160b64a0698215868c13b74d835ad0a4e2ba44713b8c5058a056`)
- **Scope**: Included privately (`SYSTEM PRIVATE`) only by `src/ext/` when `HWYMYPFFFT_BUILD_EXT=ON`. Never included in public headers and never linked by `HwyMyPFFFT::core`.

## 3. Google Highway (Build & Install Dependency)
- **Upstream**: [`google/highway`](https://github.com/google/highway) tag `1.4.0`.
- **License**: Apache-2.0 / BSD-3-Clause (installed under `share/licenses/hwy/LICENSE` when `HWYMYPFFFT_INSTALL=ON`).
- **Scope**: Sole SIMD backend for `HwyMyPFFFT::core`.

## 4. Algorithmic References Studied Clean-Room
- **FFTL.jl / Knopp et al. (2026)** (`JuliaMath/FFTL.jl`, MIT License; arXiv `2612.00427v1`, lines 1558–1594): the mixed Smooth × Prime Cooley–Tukey decomposition with fused twiddle-chirp phase implemented from first principles in `src/bluestein.cpp` and `src/bluestein_math.hpp`. No source code from `FFTL.jl` is copied into this repository.
