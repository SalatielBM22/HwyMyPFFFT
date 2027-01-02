// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Real-valued Hermitian R2C/C2R wrappers over complex GeneralPlan<T>:
// half-size even reduction (N = 2*H) and Hermitian odd embedding (N = 2*H + 1).

#pragma once

#include <cstddef>
#include <cstring>

#include "hwymypffft/bluestein.hpp"

namespace hwymypffft {
namespace detail {

template <typename T>
inline Status RunRealEvenHalf(std::size_t n,
                              const GeneralPlan<T>& sub_complex,
                              const T* tw,
                              const T* input,
                              T* output,
                              T* work,
                              Direction dir) noexcept {
  const std::size_t h = n / 2u;
  T* z_buf = work;  // 2*h == n scalars
  T* sub_scratch = work + n;

  if (dir == Direction::kForward) {
    const Status st = sub_complex.transform(input, z_buf, sub_scratch, Direction::kForward);
    if (st != Status::kOk) return st;

    const T z0r = z_buf[0];
    const T z0i = z_buf[1];
    output[0] = z0r + z0i;
    output[1] = T{0};
    output[n] = z0r - z0i;
    output[n + 1u] = T{0};

    for (std::size_t k = 1u; k <= h / 2u; ++k) {
      const std::size_t km = h - k;
      const T a = z_buf[2u * k];
      const T b = z_buf[2u * k + 1u];
      const T c = z_buf[2u * km];
      const T d = z_buf[2u * km + 1u];

      const T er = T{0.5} * (a + c);
      const T ei = T{0.5} * (b - d);
      const T or_ = T{0.5} * (b + d);
      const T oi = T{0.5} * (c - a);

      const T ck = tw[2u * k];
      const T sk = tw[2u * k + 1u];
      const T tr = ck * or_ + sk * oi;
      const T ti = ck * oi - sk * or_;

      output[2u * k] = er + tr;
      output[2u * k + 1u] = ei + ti;
      if (km != k) {
        output[2u * km] = er - tr;
        output[2u * km + 1u] = -ei + ti;
      }
    }
    return Status::kOk;
  }

  // Backward (C2R, unscaled: C2R(R2C(x)) == N * x).
  const T dc = input[0];
  const T nyq = input[n];
  z_buf[0] = dc + nyq;
  z_buf[1] = dc - nyq;

  for (std::size_t k = 1u; k <= h / 2u; ++k) {
    const std::size_t km = h - k;
    const T xr = input[2u * k];
    const T xi = input[2u * k + 1u];
    const T yr = input[2u * km];
    const T yi = -input[2u * km + 1u];  // conj(X_{H-k})

    const T er2 = xr + yr;
    const T ei2 = xi + yi;
    const T dr = xr - yr;
    const T di = xi - yi;

    const T ck = tw[2u * k];
    const T sk = tw[2u * k + 1u];
    // 2*O_k = (ck + i*sk) * (dr + i*di), then i*(2*O_k) = (-o2i) + i*(o2r).
    const T o2r = ck * dr - sk * di;
    const T o2i = ck * di + sk * dr;

    z_buf[2u * k] = er2 - o2i;
    z_buf[2u * k + 1u] = ei2 + o2r;
    if (km != k) {
      // 2*Z_{H-k} = conj(2*E_k) + i*conj(2*O_k) = (er2 + o2i) + i*(-ei2 + o2r).
      z_buf[2u * km] = er2 + o2i;
      z_buf[2u * km + 1u] = -ei2 + o2r;
    }
  }
  return sub_complex.transform(z_buf, output, sub_scratch, Direction::kBackward);
}

template <typename T>
inline Status RunRealOddEmbed(std::size_t n,
                              const GeneralPlan<T>& sub_complex,
                              const T* input,
                              T* output,
                              T* work,
                              Direction dir) noexcept {
  T* cplx_in = work;
  T* cplx_out = work + 2u * n;
  T* sub_scratch = work + 4u * n;
  const std::size_t half = n / 2u;

  if (dir == Direction::kForward) {
    for (std::size_t i = 0u; i < n; ++i) {
      cplx_in[2u * i] = input[i];
      cplx_in[2u * i + 1u] = T{0};
    }
    const Status st = sub_complex.transform(cplx_in, cplx_out, sub_scratch, Direction::kForward);
    if (st != Status::kOk) return st;
    std::memcpy(output, cplx_out, 2u * (half + 1u) * sizeof(T));
    output[1] = T{0};
    return Status::kOk;
  }

  cplx_in[0] = input[0];
  cplx_in[1] = T{0};
  for (std::size_t k = 1u; k <= half; ++k) {
    const T re = input[2u * k];
    const T im = input[2u * k + 1u];
    cplx_in[2u * k] = re;
    cplx_in[2u * k + 1u] = im;
    cplx_in[2u * (n - k)] = re;
    cplx_in[2u * (n - k) + 1u] = -im;
  }
  const Status st = sub_complex.transform(cplx_in, cplx_out, sub_scratch, Direction::kBackward);
  if (st != Status::kOk) return st;
  for (std::size_t i = 0u; i < n; ++i) {
    output[i] = cplx_out[2u * i];
  }
  return Status::kOk;
}

}  // namespace detail
}  // namespace hwymypffft
