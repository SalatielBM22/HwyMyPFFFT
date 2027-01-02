// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Overflow-safe integer modular arithmetic and exact chirp/twiddle phase
// helpers for Bluestein and mixed Smooth x Prime transforms.

#pragma once

#include <cstddef>
#include <cstdint>

#include "hwymypffft/plan.hpp"
#include "src/plan_setup.hpp"

namespace hwymypffft {
namespace detail {

// Portable overflow-free (a * b) % mod for arbitrary 64-bit unsigned integers
// (used on MSVC / 32-bit targets without __uint128_t, and directly unit-tested).
[[nodiscard]] constexpr std::uint64_t MulModPortable(std::uint64_t a,
                                                     std::uint64_t b,
                                                     std::uint64_t mod) noexcept {
  a %= mod;
  b %= mod;
  if (a <= 0xFFFFFFFFULL && b <= 0xFFFFFFFFULL) {
    return (a * b) % mod;
  }
  std::uint64_t res = 0u;
  while (b > 0u) {
    if ((b & 1ULL) != 0u) {
      res = (res >= mod - a) ? (res - (mod - a)) : (res + a);
    }
    b >>= 1u;
    if (b > 0u) {
      a = (a >= mod - a) ? (a - (mod - a)) : (a + a);
    }
  }
  return res;
}

[[nodiscard]] constexpr std::uint64_t MulMod(std::uint64_t a,
                                             std::uint64_t b,
                                             std::uint64_t mod) noexcept {
#if defined(__SIZEOF_INT128__)
  __extension__ using Uint128 = unsigned __int128;
  return static_cast<std::uint64_t>((static_cast<Uint128>(a % mod) * static_cast<Uint128>(b % mod)) %
                                    static_cast<Uint128>(mod));
#else
  return MulModPortable(a, b, mod);
#endif
}

struct SmoothPrimeSplit {
  std::size_t smooth = 1u;
  std::size_t prime = 1u;
  bool is_smooth_prime = false;
};

// Factors n = smooth * prime where smooth = 2^a * 3^b * 5^c.
// Sets is_smooth_prime = true when smooth is a valid native complex Plan size
// (a >= 4, so smooth >= 16 and smooth % 16 == 0) and prime > 1.
[[nodiscard]] constexpr SmoothPrimeSplit ExtractSmoothPrime(std::size_t n) noexcept {
  if (n == 0u) {
    return {};
  }
  std::size_t q = n;
  std::size_t s = 1u;
  std::size_t pow2 = 0u;
  while ((q % 2u) == 0u) {
    q /= 2u;
    s *= 2u;
    ++pow2;
  }
  while ((q % 3u) == 0u) {
    q /= 3u;
    s *= 3u;
  }
  while ((q % 5u) == 0u) {
    q /= 5u;
    s *= 5u;
  }
  const bool valid_sp = (pow2 >= 4u) && (q > 1u) &&
                        is_valid_transform_size(s, TransformKind::kComplex);
  return {s, q, valid_sp};
}

// Computes exact forward chirp exp(-i * pi * n^2 / q) using modular integer
// phase (n^2 mod 2q) and octant-reduced CosSin2Pi.
template <typename T>
inline void BluesteinChirp(std::size_t n, std::size_t q, T& re_out, T& im_out) noexcept {
  const std::uint64_t mod = 2ULL * static_cast<std::uint64_t>(q);
  const std::uint64_t phase = MulMod(static_cast<std::uint64_t>(n),
                                     static_cast<std::uint64_t>(n), mod);
  double c = 1.0;
  double s = 0.0;
  CosSin2Pi<double>(static_cast<std::int64_t>(phase), static_cast<std::int64_t>(mod), c, s);
  re_out = static_cast<T>(c);
  im_out = static_cast<T>(-s);
}

// Computes exact fused Smooth x Prime twiddle * pre-chirp factor:
//   exp(-i * 2*pi * n2 * k1 / N) * exp(-i * pi * n2^2 / q)
//   = exp(-i * 2*pi * ((n2 * (2*k1 + s*n2)) mod 2N) / (2N))
// (Knopp et al. 2026, 2612.00427v1, lines 1558-1594).
template <typename T>
inline void FusedTwiddleChirp(std::size_t n2,
                              std::size_t k1,
                              std::size_t s_smooth,
                              std::size_t total_n,
                              T& re_out,
                              T& im_out) noexcept {
  const std::uint64_t mod = 2ULL * static_cast<std::uint64_t>(total_n);
  const std::uint64_t term_s = MulMod(static_cast<std::uint64_t>(s_smooth),
                                      static_cast<std::uint64_t>(n2), mod);
  const std::uint64_t term_k = (2ULL * static_cast<std::uint64_t>(k1)) % mod;
  const std::uint64_t sum = (term_k >= mod - term_s) ? (term_k - (mod - term_s))
                                                     : (term_k + term_s);
  const std::uint64_t phase = MulMod(static_cast<std::uint64_t>(n2), sum, mod);
  double c = 1.0;
  double s = 0.0;
  CosSin2Pi<double>(static_cast<std::int64_t>(phase), static_cast<std::int64_t>(mod), c, s);
  re_out = static_cast<T>(c);
  im_out = static_cast<T>(-s);
}

}  // namespace detail
}  // namespace hwymypffft
