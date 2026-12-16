// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Direct port of marton78/pffft unordered AoSoA spectral convolution.

#include <cstddef>

#include "src/kernels/simd_ops-inl.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// Unordered AoSoA layout: blocks of [lanes real | lanes imag].
// Total interleaved complex scalars = n_complex_pairs (each pair = 2 * T).
// Uses LoadU/StoreU so caller buffers need only alignof(T) alignment.
template <class D, typename T = hn::TFromD<D>>
HWY_INLINE void ZConvolveAccumulateKernel(D d,
                                          const T* HWY_RESTRICT a,
                                          const T* HWY_RESTRICT b,
                                          T* HWY_RESTRICT out,
                                          std::size_t total_scalars,
                                          T scale) noexcept {
  const std::size_t lanes = hn::Lanes(d);
  const std::size_t block_stride = 2u * lanes;
  const auto vscale = hn::Set(d, scale);

  std::size_t idx = 0;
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
                                      const T* HWY_RESTRICT a,
                                      const T* HWY_RESTRICT b,
                                      T* HWY_RESTRICT out,
                                      std::size_t total_scalars,
                                      T scale) noexcept {
  const std::size_t lanes = hn::Lanes(d);
  const std::size_t block_stride = 2u * lanes;
  const auto vscale = hn::Set(d, scale);

  std::size_t idx = 0;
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
