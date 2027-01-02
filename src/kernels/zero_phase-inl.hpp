// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Port of upstream's zero-phase helpers (zconvert_zp, zconvolve_zp) for real
// transforms: a linear-phase filter centred at t = 0 has a purely real spectrum,
// so convolving with it takes a multiplication per scalar instead of a complex one.

#if defined(HWYMYPFFFT_KERNELS_ZERO_PHASE_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYMYPFFFT_KERNELS_ZERO_PHASE_INL_HPP_
#undef HWYMYPFFFT_KERNELS_ZERO_PHASE_INL_HPP_
#else
#define HWYMYPFFFT_KERNELS_ZERO_PHASE_INL_HPP_
#endif

#include <cstddef>

#include "src/kernels/simd_ops-inl.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// The layout is that of ZConvolveAccumulateKernel: blocks of [lanes real | lanes
// imag], with the real Nyquist value in the first imaginary lane (at [lanes]);
// scalar FFTPACK order for lanes == 1, with Nyquist at [total - 1].

// Real parts times factor, imaginary parts zero, Nyquist times factor.
// in may be out.
template <class D, typename T = hn::TFromD<D>>
HWY_INLINE void ZConvertZeroPhaseKernel(D d, const T* in, T* out, std::size_t total,
                                        T factor) noexcept {
  const std::size_t lanes = hn::Lanes(d);
  if (lanes == 1u) {
    out[0] = in[0] * factor;
    out[total - 1u] = in[total - 1u] * factor;
    for (std::size_t k = 1u; k + 1u < total; k += 2u) {
      out[k] = in[k] * factor;
      out[k + 1u] = T{0};
    }
    return;
  }
  const std::size_t block_stride = 2u * lanes;
  const auto vfactor = hn::Set(d, factor);
  const auto zero = hn::Zero(d);
  std::size_t idx = 0u;
  if (total >= block_stride) {
    // Write block 0 once with full-width vector stores so the Nyquist lane is
    // not patched by a scalar store (avoids STLF stalls on the following stage).
    const auto in_r = hn::LoadU(d, in);
    const auto in_i = hn::LoadU(d, in + lanes);
    hn::StoreU(hn::Mul(in_r, vfactor), d, out);
    hn::StoreU(hn::IfThenElseZero(hn::FirstN(d, 1u), hn::Mul(in_i, vfactor)), d, out + lanes);
    idx = block_stride;
  }
  for (; idx + block_stride <= total; idx += block_stride) {
    hn::StoreU(hn::Mul(hn::LoadU(d, in + idx), vfactor), d, out + idx);
    hn::StoreU(zero, d, out + idx + lanes);
  }
}

// out = x * zp, where zp comes from the kernel above. Any two may be the same.
template <class D, typename T = hn::TFromD<D>>
HWY_INLINE void ZConvolveZeroPhaseKernel(D d, const T* x, const T* zp, T* out,
                                         std::size_t total) noexcept {
  const std::size_t lanes = hn::Lanes(d);
  if (lanes == 1u) {
    out[0] = x[0] * zp[0];
    out[total - 1u] = x[total - 1u] * zp[total - 1u];
    for (std::size_t k = 1u; k + 1u < total; k += 2u) {
      const T gain = zp[k];
      const T xi = x[k + 1u];
      out[k] = x[k] * gain;
      out[k + 1u] = xi * gain;
    }
    return;
  }
  const std::size_t block_stride = 2u * lanes;
  std::size_t idx = 0u;
  if (total >= block_stride) {
    const auto gain_r = hn::LoadU(d, zp);
    const auto gain_i = hn::IfThenElse(hn::FirstN(d, 1u), hn::LoadU(d, zp + lanes), gain_r);
    const auto xr = hn::LoadU(d, x);
    const auto xi = hn::LoadU(d, x + lanes);
    hn::StoreU(hn::Mul(xr, gain_r), d, out);
    hn::StoreU(hn::Mul(xi, gain_i), d, out + lanes);
    idx = block_stride;
  }
  for (; idx + block_stride <= total; idx += block_stride) {
    const auto gain = hn::LoadU(d, zp + idx);
    const auto xr = hn::LoadU(d, x + idx);
    const auto xi = hn::LoadU(d, x + idx + lanes);
    hn::StoreU(hn::Mul(xr, gain), d, out + idx);
    hn::StoreU(hn::Mul(xi, gain), d, out + idx + lanes);
  }
}

template <typename T>
void ZConvertZeroPhaseScalable(const T* in, T* out, std::size_t total, T factor) {
  ZConvertZeroPhaseKernel(WideTag<T>(), in, out, total, factor);
}

template <typename T>
void ZConvertZeroPhaseCapped4(const T* in, T* out, std::size_t total, T factor) {
  ZConvertZeroPhaseKernel(hn::CappedTag<T, 4>(), in, out, total, factor);
}

template <typename T>
void ZConvertZeroPhaseCapped8(const T* in, T* out, std::size_t total, T factor) {
  if constexpr (kHasEightLaneTier<T>) {
    ZConvertZeroPhaseKernel(hn::CappedTag<T, 8>(), in, out, total, factor);
  } else {
    ZConvertZeroPhaseScalable<T>(in, out, total, factor);
  }
}

template <typename T>
void ZConvolveZeroPhaseScalable(const T* x, const T* zp, T* out, std::size_t total) {
  ZConvolveZeroPhaseKernel(WideTag<T>(), x, zp, out, total);
}

template <typename T>
void ZConvolveZeroPhaseCapped4(const T* x, const T* zp, T* out, std::size_t total) {
  ZConvolveZeroPhaseKernel(hn::CappedTag<T, 4>(), x, zp, out, total);
}

template <typename T>
void ZConvolveZeroPhaseCapped8(const T* x, const T* zp, T* out, std::size_t total) {
  if constexpr (kHasEightLaneTier<T>) {
    ZConvolveZeroPhaseKernel(hn::CappedTag<T, 8>(), x, zp, out, total);
  } else {
    ZConvolveZeroPhaseScalable<T>(x, zp, out, total);
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_KERNELS_ZERO_PHASE_INL_HPP_
