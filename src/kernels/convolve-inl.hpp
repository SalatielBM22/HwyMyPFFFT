// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Direct port of marton78/pffft unordered AoSoA spectral convolution.

#if defined(HWYMYPFFFT_KERNELS_CONVOLVE_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYMYPFFFT_KERNELS_CONVOLVE_INL_HPP_
#undef HWYMYPFFFT_KERNELS_CONVOLVE_INL_HPP_
#else
#define HWYMYPFFFT_KERNELS_CONVOLVE_INL_HPP_
#endif

#include <cstddef>

#include "hwymypffft/plan.hpp"
#include "src/kernels/simd_ops-inl.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// Unordered AoSoA layout: blocks of [lanes real | lanes imag].
// For real transforms with lanes >= 2, lane 0 of block 0 holds real DC (a[0])
// and real Nyquist (a[lanes]), which multiply independently as real scalars.
// For lanes == 1 (scalar FFTPACK order), DC is at [0] and Nyquist at [N-1].
// Uses LoadU/StoreU so caller buffers need only alignof(T) alignment.
template <class D, typename T = hn::TFromD<D>>
HWY_INLINE void ZConvolveAccumulateKernel(D d,
                                          const T* a,
                                          const T* b,
                                          T* out,
                                          std::size_t total_scalars,
                                          TransformKind kind,
                                          T scale) noexcept {
  const std::size_t lanes = hn::Lanes(d);
  if (lanes == 1u && kind == TransformKind::kReal) {
    out[0] += a[0] * b[0] * scale;
    out[total_scalars - 1u] += a[total_scalars - 1u] * b[total_scalars - 1u] * scale;
    for (std::size_t k = 1u; k + 1u < total_scalars; k += 2u) {
      const T ar = a[k];
      const T ai = a[k + 1u];
      const T br = b[k];
      const T bi = b[k + 1u];
      out[k] += (ar * br - ai * bi) * scale;
      out[k + 1u] += (ar * bi + ai * br) * scale;
    }
    return;
  }

  const std::size_t block_stride = 2u * lanes;
  const auto vscale = hn::Set(d, scale);
  std::size_t idx = 0u;

  if (kind == TransformKind::kReal && total_scalars >= block_stride) {
    // Block 0 of a real spectrum packs real DC in lane 0 of `r` and real
    // Nyquist in lane 0 of `i`, which multiply independently rather than as a
    // complex pair. Blend lane 0 in vector registers so block 0 is written once
    // with full-width vector stores (avoiding scalar-over-vector STLF stalls).
    const auto ar = hn::LoadU(d, a);
    const auto ai = hn::LoadU(d, a + lanes);
    const auto br = hn::LoadU(d, b);
    const auto bi = hn::LoadU(d, b + lanes);
    const auto acc_r = hn::LoadU(d, out);
    const auto acc_i = hn::LoadU(d, out + lanes);

    const auto lane0 = hn::FirstN(d, 1u);
    const auto ar_br = hn::Mul(ar, br);
    const auto ai_bi = hn::Mul(ai, bi);
    const auto prod_r = hn::IfThenElse(lane0, ar_br, hn::NegMulAdd(ai, bi, ar_br));
    const auto prod_i = hn::IfThenElse(lane0, ai_bi, hn::MulAdd(ai, br, hn::Mul(ar, bi)));

    hn::StoreU(hn::MulAdd(prod_r, vscale, acc_r), d, out);
    hn::StoreU(hn::MulAdd(prod_i, vscale, acc_i), d, out + lanes);
    idx = block_stride;
  }

  for (; idx + block_stride <= total_scalars; idx += block_stride) {
    const auto ar = hn::LoadU(d, a + idx);
    const auto ai = hn::LoadU(d, a + idx + lanes);
    const auto br = hn::LoadU(d, b + idx);
    const auto bi = hn::LoadU(d, b + idx + lanes);
    auto acc_r = hn::LoadU(d, out + idx);
    auto acc_i = hn::LoadU(d, out + idx + lanes);

    ComplexMulAccScaled(d, ar, ai, br, bi, vscale, acc_r, acc_i);

    hn::StoreU(acc_r, d, out + idx);
    hn::StoreU(acc_i, d, out + idx + lanes);
  }
}

template <class D, typename T = hn::TFromD<D>>
HWY_INLINE void ZConvolveNoAccuKernel(D d,
                                      const T* a,
                                      const T* b,
                                      T* out,
                                      std::size_t total_scalars,
                                      TransformKind kind,
                                      T scale) noexcept {
  const std::size_t lanes = hn::Lanes(d);
  if (lanes == 1u && kind == TransformKind::kReal) {
    out[0] = a[0] * b[0] * scale;
    out[total_scalars - 1u] = a[total_scalars - 1u] * b[total_scalars - 1u] * scale;
    for (std::size_t k = 1u; k + 1u < total_scalars; k += 2u) {
      const T ar = a[k];
      const T ai = a[k + 1u];
      const T br = b[k];
      const T bi = b[k + 1u];
      out[k] = (ar * br - ai * bi) * scale;
      out[k + 1u] = (ar * bi + ai * br) * scale;
    }
    return;
  }

  const std::size_t block_stride = 2u * lanes;
  const auto vscale = hn::Set(d, scale);
  std::size_t idx = 0u;

  if (kind == TransformKind::kReal && total_scalars >= block_stride) {
    const auto ar = hn::LoadU(d, a);
    const auto ai = hn::LoadU(d, a + lanes);
    const auto br = hn::LoadU(d, b);
    const auto bi = hn::LoadU(d, b + lanes);

    const auto lane0 = hn::FirstN(d, 1u);
    const auto ar_br = hn::Mul(ar, br);
    const auto ai_bi = hn::Mul(ai, bi);
    const auto prod_r = hn::IfThenElse(lane0, ar_br, hn::NegMulAdd(ai, bi, ar_br));
    const auto prod_i = hn::IfThenElse(lane0, ai_bi, hn::MulAdd(ai, br, hn::Mul(ar, bi)));

    hn::StoreU(hn::Mul(prod_r, vscale), d, out);
    hn::StoreU(hn::Mul(prod_i, vscale), d, out + lanes);
    idx = block_stride;
  }

  for (; idx + block_stride <= total_scalars; idx += block_stride) {
    const auto ar = hn::LoadU(d, a + idx);
    const auto ai = hn::LoadU(d, a + idx + lanes);
    const auto br = hn::LoadU(d, b + idx);
    const auto bi = hn::LoadU(d, b + idx + lanes);

    hn::VFromD<D> out_r;
    hn::VFromD<D> out_i;
    ComplexMulScaled(d, ar, ai, br, bi, vscale, out_r, out_i);

    hn::StoreU(out_r, d, out + idx);
    hn::StoreU(out_i, d, out + idx + lanes);
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_KERNELS_CONVOLVE_INL_HPP_
