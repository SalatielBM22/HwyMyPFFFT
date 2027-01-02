// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Based on FFTPACKv4 by Paul N. Swarztrauber (NCAR, 1985).
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Target-agnostic plan setup: factorization (2^a 3^b 5^c with trailing 6/8
// fusion), Schatzman-stable integer-reduced twiddle tables, and precomputed
// pass geometry (direct port of marton78/pffft src/pffft_priv_impl.h).

#pragma once

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <hwy/detect_compiler_arch.h>

#include "hwymypffft/plan.hpp"

namespace hwymypffft {
namespace detail {

inline constexpr std::size_t kIfacMaxSize = 32;
inline constexpr std::size_t kDefaultRadix6MaxBytes = 32768;

inline constexpr double kPi = 3.141592653589793238462643383279502884;
inline constexpr double kSqrt2 = 1.414213562373095048801688724209698079;
inline constexpr double kSqrt1_2 = 0.707106781186547524400844362104849039;

struct PassGeom {
  std::size_t ip = 0;
  std::size_t l1 = 0;
  std::size_t ido = 0;
  std::size_t wa_offset = 0;
};

// Exact integer quadrant + octant reduction for cos(2*pi*m/n), sin(2*pi*m/n)
// with exact anchors for 0, +/-1, and +/-1/sqrt(2) (Schatzman 1996 / pffft).
template <typename T>
inline void CosSin2Pi(std::int64_t m, std::int64_t n, T& c_out, T& s_out) noexcept {
  m %= n;
  if (m < 0) m += n;
  const std::int64_t q = (4 * m) / n;
  std::int64_t r = 4 * m - q * n;  // 0 <= r < n, angle = (q + r/n) * pi/2
  bool swap = false;
  if (2 * r > n) {
    r = n - r;
    swap = true;
  }

  double cx = 1.0;
  double sx = 0.0;
  if (r == 0) {
    cx = 1.0;
    sx = 0.0;
  } else if (2 * r == n) {
    cx = kSqrt1_2;
    sx = kSqrt1_2;
  } else {
    const double x = (0.5 * kPi * static_cast<double>(r)) / static_cast<double>(n);
    cx = std::cos(x);
    sx = std::sin(x);
  }
  if (swap) {
    const double t = cx;
    cx = sx;
    sx = t;
  }

  switch (q) {
    case 0:
      c_out = static_cast<T>(cx);
      s_out = static_cast<T>(sx);
      break;
    case 1:
      c_out = static_cast<T>(-sx);
      s_out = static_cast<T>(cx);
      break;
    case 2:
      c_out = static_cast<T>(-cx);
      s_out = static_cast<T>(-sx);
      break;
    default:
      c_out = static_cast<T>(sx);
      s_out = static_cast<T>(-cx);
      break;
  }
}

// Direct port of marton78/pffft decompose().
inline int Decompose(int n, int* ifac, const int* ntryh) noexcept {
  int nl = n;
  int nf = 0;
  for (int j = 0; ntryh[j] != 0; ++j) {
    const int ntry = ntryh[j];
    while (nl != 1) {
      const int nq = nl / ntry;
      const int nr = nl - ntry * nq;
      if (nr == 0) {
        if (2 + nf >= static_cast<int>(kIfacMaxSize)) {
          return -1;
        }
        ifac[2 + nf++] = ntry;
        nl = nq;
        if (ntry == 2 && nf != 1) {
          for (int i = 2; i <= nf; ++i) {
            const int ib = nf - i + 2;
            ifac[ib + 1] = ifac[ib];
          }
          ifac[2] = 2;
        }
      } else {
        break;
      }
    }
  }
  ifac[0] = n;
  ifac[1] = nf;
  return nf;
}

// Direct port of marton78/pffft rffti1_ps().
template <typename T>
inline bool InitRealTwiddles(int n_sub,
                             T* wa,
                             int* ifac,
                             std::size_t lanes,
                             std::size_t radix6_max = kDefaultRadix6MaxBytes) noexcept {
  static constexpr int kTryReal[] = {4, 2, 3, 5, 0};
  int nf = Decompose(n_sub, ifac, kTryReal);
  if (nf <= 0) return false;

  // Merge leading (2, 4) into trailing 8 (or (2, 3) into trailing 6 for L1 sizes).
  if (nf >= 2 && ifac[2] == 2 && ifac[3] == 4) {
    int i3 = 0;
    if (static_cast<std::size_t>(n_sub) * lanes * sizeof(T) <= radix6_max) {
      for (int k1 = 4; k1 <= nf + 1; ++k1) {
        if (ifac[k1] == 3) {
          i3 = k1;
          break;
        }
      }
    }
    if (i3 != 0) {
      for (int k1 = 2; k1 < i3 - 1; ++k1) ifac[k1] = ifac[k1 + 1];
      for (int k1 = i3 - 1; k1 < nf; ++k1) ifac[k1] = ifac[k1 + 2];
      ifac[nf] = 6;
    } else {
      for (int k1 = 2; k1 < nf; ++k1) ifac[k1] = ifac[k1 + 2];
      ifac[nf] = 8;
    }
    ifac[1] = --nf;
  }

  int is = 0;
  const int nfm1 = nf - 1;
  int l1 = 1;
  for (int k1 = 1; k1 <= nfm1; ++k1) {
    const int ip = ifac[k1 + 1];
    int ld = 0;
    const int l2 = l1 * ip;
    const int ido = n_sub / l2;
    const int ipm = ip - 1;
    for (int j = 1; j <= ipm; ++j) {
      int i = is;
      int fi = 0;
      ld += l1;
      for (int ii = 3; ii <= ido; ii += 2) {
        i += 2;
        fi += 1;
        CosSin2Pi<T>(static_cast<std::int64_t>(fi) * static_cast<std::int64_t>(ld),
                     static_cast<std::int64_t>(n_sub), wa[i - 2], wa[i - 1]);
      }
      is += ido;
    }
    l1 = l2;
  }

  int prod = 1;
  for (int k = 0; k < ifac[1]; ++k) prod *= ifac[2 + k];
  return prod == n_sub;
}

// Direct port of marton78/pffft cffti1_ps().
template <typename T>
inline bool InitComplexTwiddles(int n_sub, T* wa, int* ifac) noexcept {
  static constexpr int kTryComplex[] = {5, 3, 4, 2, 0};
  int nf = Decompose(n_sub, ifac, kTryComplex);
  if (nf <= 0) return false;

  // Merge leading 2 with 3 -> trailing 6, or with trailing 4 -> trailing 8.
  if (nf >= 2 && ifac[2] == 2) {
    int k3 = 0;
    for (int k1 = 3; k1 <= nf + 1; ++k1) {
      if (ifac[k1] == 3) k3 = k1;
    }
    if (k3 != 0) {
      int m = 2;
      for (int k1 = 3; k1 <= nf + 1; ++k1) {
        if (k1 != k3) ifac[m++] = ifac[k1];
      }
      ifac[m] = 6;
      ifac[1] = --nf;
    } else if (ifac[nf + 1] == 4) {
      for (int k1 = 2; k1 <= nf; ++k1) ifac[k1] = ifac[k1 + 1];
      ifac[nf] = 8;
      ifac[1] = --nf;
    }
  }

  int i = 1;
  int l1 = 1;
  for (int k1 = 1; k1 <= nf; ++k1) {
    const int ip = ifac[k1 + 1];
    int ld = 0;
    const int l2 = l1 * ip;
    const int ido = n_sub / l2;
    const int idot = ido + ido + 2;
    const int ipm = ip - 1;
    for (int j = 1; j <= ipm; ++j) {
      const int i1 = i;
      int fi = 0;
      wa[i - 1] = T{1};
      wa[i] = T{0};
      ld += l1;
      for (int ii = 4; ii <= idot; ii += 2) {
        i += 2;
        fi += 1;
        CosSin2Pi<T>(static_cast<std::int64_t>(fi) * static_cast<std::int64_t>(ld),
                     static_cast<std::int64_t>(n_sub), wa[i - 1], wa[i]);
      }
      if (ip > 16) {
        wa[i1 - 1] = wa[i - 1];
        wa[i1] = wa[i];
      }
    }
    l1 = l2;
  }

  int prod = 1;
  for (int k = 0; k < ifac[1]; ++k) prod *= ifac[2 + k];
  return prod == n_sub;
}

// Generalization of marton78/pffft finalize/preprocess twiddle table `e` for
// arbitrary power-of-two SIMD width `lanes`.
// Layout: for block b in [0, ncvec/lanes), row m in [0, lanes-1), lane j in [0, lanes):
//   re at e[(2 * (b * (lanes - 1) + m) + 0) * lanes + j] =  cos(2*pi*(m+1)*(b*lanes+j)/N)
//   im at e[(2 * (b * (lanes - 1) + m) + 1) * lanes + j] = -sin(2*pi*(m+1)*(b*lanes+j)/N)
template <typename T>
inline void InitFinalizeTwiddles(std::size_t n,
                                 std::size_t ncvec,
                                 std::size_t lanes,
                                 T* e) noexcept {
  if (lanes <= 1u) return;
  const std::size_t m_count = lanes - 1u;
  for (std::size_t k = 0; k < ncvec; ++k) {
    const std::size_t b = k / lanes;
    const std::size_t j = k % lanes;
    for (std::size_t m = 0; m < m_count; ++m) {
      T c_val{};
      T s_val{};
      CosSin2Pi<T>(static_cast<std::int64_t>(m + 1u) * static_cast<std::int64_t>(k),
                   static_cast<std::int64_t>(n), c_val, s_val);
      const std::size_t pair_idx = b * m_count + m;
      e[(2u * pair_idx + 0u) * lanes + j] = c_val;
      e[(2u * pair_idx + 1u) * lanes + j] = -s_val;
    }
  }
}

// Precomputes exact double-precision twiddle table for 2*lanes angles:
//   w_tw[2*m + 0] = cos(2*pi*m / (2*lanes))
//   w_tw[2*m + 1] = sin(2*pi*m / (2*lanes))
// Covers all runtime angles needed by RealFinalize/RealPreprocess edge blocks
// (W = 2 and W >= 8; four lanes write them out) and DftWideInTile (W >= 16
// AVX-512/SVE/RVV) with zero std::cos/std::sin calls in hot execution paths.
inline void InitWideTwiddles(std::size_t lanes, double* w_tw) noexcept {
  const std::size_t period = 2u * lanes;
  for (std::size_t m = 0; m < period; ++m) {
    CosSin2Pi<double>(static_cast<std::int64_t>(m),
                      static_cast<std::int64_t>(period),
                      w_tw[2u * m + 0u],
                      w_tw[2u * m + 1u]);
  }
}

// Precomputes (ip, l1, ido, wa_offset) for each pass so execution performs zero
// integer divisions per pass (direct port of marton78/pffft pass_plan).
inline void BuildPassPlan(std::size_t n_sub,
                          const int* ifac,
                          bool is_complex,
                          PassGeom* passes) noexcept {
  const std::size_t nf = static_cast<std::size_t>(ifac[1]);
  std::size_t l1 = 1;
  std::size_t iw = 0;
  const std::size_t scale = is_complex ? 2u : 1u;
  for (std::size_t k = 0; k < nf; ++k) {
    const std::size_t ip = static_cast<std::size_t>(ifac[k + 2]);
    const std::size_t ido = n_sub / (ip * l1);
    passes[k].ip = ip;
    passes[k].l1 = l1;
    passes[k].ido = ido;
    passes[k].wa_offset = iw;
    iw += (ip - 1u) * ido * scale;
    l1 *= ip;
  }
}

// Transforms of arrays from over kSplitAboveBytes to kSplitUpToBytes run
// block by block. Measured on an x86 server and an ARM64 phone, splitting
// gains from 1 MiB to 16 MiB (up to 1.45x), loses at 64 MiB in double
// (0.82x to 0.95x) and gains nothing where the array and the scratch fit L2.
inline constexpr std::size_t kSplitAboveBytes = std::size_t{512} << 10;
inline constexpr std::size_t kSplitUpToBytes = std::size_t{16} << 20;

// With composed real splitting (SplitRealDeinComposed / SplitRealInterComposed
// fusing the deinterleave/interleave sweep with the leaf ido == 1 pass), the
// extra sweep overhead is eliminated, so real arrays use kSplitAboveBytes on
// all architectures (verified on x86-64 EPYC 7763 and ARM64 Neoverse-V3).
inline constexpr std::size_t kRealSplitAboveBytes = kSplitAboveBytes;

// Whether a double-precision plan on 128-bit AArch64 NEON (native_lanes == 2)
// should use the logical 4-lane Double4Pair tier (2 x CappedTag<double, 2>).
// Restricts dispatch to non-split sizes with odd v_2(N), where W = 4 turns an
// even 2-adic valuation of n_sub = N/2 into an odd valuation of N/4 so (2,3)->6
// or (2,4)->8 fusion eliminates one full FFT pass, leaving even-v_2(N) sizes
// (64..1M, 960, 4800, 19200) and large split arrays untouched on native W = 2.
constexpr bool UseDouble4Pair(std::size_t n,
                              TransformKind kind,
                              std::size_t native_lanes,
                              bool supports_d4) noexcept {
  if (!supports_d4 || native_lanes != 2u || n == 0u) return false;
  const bool real = (kind == TransformKind::kReal);
  const std::size_t min_mult = real ? 32u : 16u;
  if ((n % min_mult) != 0u) return false;
  if ((static_cast<unsigned>(std::countr_zero(n)) & 1u) == 0u) return false;
  const std::size_t total_scalars = real ? n : (2u * n);
  return total_scalars * sizeof(double) <= kSplitAboveBytes;
}

// The split_bytes of a plan whose array takes array_bytes.
constexpr std::size_t SplitThreshold(std::size_t array_bytes, bool real) noexcept {
  const std::size_t above = real ? kRealSplitAboveBytes : kSplitAboveBytes;
  const bool splits = array_bytes > above && array_bytes <= kSplitUpToBytes;
  return splits ? kSplitAboveBytes : static_cast<std::size_t>(-1);
}

// Cap composed split leaf blocks to avoid multi-stream L2 set aliasing and
// L1 dTLB thrash in CplxFinalizeSplit* and SplitReal*Composed (e.g. 16 MiB
// f64 complex splitting into 64 x 256 KiB blocks at 3 levels instead of
// 16 x 1 MiB blocks at 2 levels, or 5 x 5 = 25 blocks).
inline constexpr std::size_t kMaxSplitLeaves = 24u;

// How many times a long transform is split into blocks: while a block takes
// more than split_bytes, has more than two passes ahead of it, and does not
// exceed kMaxSplitLeaves leaf blocks.
inline std::size_t SplitLevels(std::size_t block_bytes,
                               std::size_t nf,
                               const PassGeom* passes,
                               std::size_t split_bytes) noexcept {
  std::size_t levels = 0;
  std::size_t leaves = 1;
  while (levels + 2u < nf && block_bytes > split_bytes &&
         leaves * passes[levels].ip <= kMaxSplitLeaves) {
    leaves *= passes[levels].ip;
    block_bytes /= passes[levels].ip;
    ++levels;
  }
  return levels;
}

}  // namespace detail
}  // namespace hwymypffft
