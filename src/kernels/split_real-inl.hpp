// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Copyright (c) 2004 the University Corporation for Atmospheric Research ("UCAR").
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Long real transforms, block by block. The first pass of the factorisation
// joins p independent DFTs of the remaining factors. Going forward they are
// computed first, from input gathered into adjacent blocks; going backward the
// pass comes first and its blocks' results are interleaved at the end.

#if defined(HWYMYPFFFT_KERNELS_SPLIT_REAL_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYMYPFFFT_KERNELS_SPLIT_REAL_INL_HPP_
#undef HWYMYPFFFT_KERNELS_SPLIT_REAL_INL_HPP_
#else
#define HWYMYPFFFT_KERNELS_SPLIT_REAL_INL_HPP_
#endif

#include <cstddef>

#include "src/kernels/radices_real-inl.hpp"
#include "src/kernels/split_cplx-inl.hpp"
#include "src/plan_setup.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// Forward passes nf-1 down to `first` over one block of `scalars` values, the
// input already gathered at src, split `levels` more times. The result is in
// dst when the number of passes, nf - first, is odd and in src when even.
template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void RunRealForwardBlock(D d,
                                      std::size_t first,
                                      std::size_t levels,
                                      std::size_t nf,
                                      const detail::PassGeom* passes,
                                      T* src,
                                      T* dst,
                                      std::size_t scalars,
                                      const T* twiddles) noexcept {
  // The product of the radices of the levels above this block.
  const std::size_t above = passes[first].l1;
  if (levels == 0u) {
    for (std::size_t k = nf; k-- > first;) {
      RunRealForwardPass(d, passes[k], passes[k].l1 / above, src, dst, twiddles);
      T* const written = dst;
      dst = src;
      src = written;
    }
    return;
  }
  const std::size_t p = passes[first].ip;
  const std::size_t block = scalars / p;
  for (std::size_t b = 0; b < p; ++b) {
    RunRealForwardBlock(d, first + 1u, levels - 1u, nf, passes, src + b * block,
                        dst + b * block, block, twiddles);
  }
  const bool in_dst = ((nf - first - 1u) & 1u) != 0u;
  RunRealForwardPass(d, passes[first], 1u, in_dst ? dst : src, in_dst ? src : dst, twiddles);
}

// Backward passes `first` up to nf-1 over one block, split `levels` more times.
// The blocks' results stay side by side: in dst when nf - first is odd.
template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void RunRealBackwardBlock(D d,
                                       std::size_t first,
                                       std::size_t levels,
                                       std::size_t nf,
                                       const detail::PassGeom* passes,
                                       T* src,
                                       T* dst,
                                       std::size_t scalars,
                                       const T* twiddles) noexcept {
  const std::size_t above = passes[first].l1;
  if (levels == 0u) {
    for (std::size_t k = first; k < nf; ++k) {
      RunRealBackwardPass(d, passes[k], passes[k].l1 / above, src, dst, twiddles);
      T* const written = dst;
      dst = src;
      src = written;
    }
    return;
  }
  const std::size_t p = passes[first].ip;
  RunRealBackwardPass(d, passes[first], 1u, src, dst, twiddles);
  const std::size_t block = scalars / p;
  for (std::size_t b = 0; b < p; ++b) {
    RunRealBackwardBlock(d, first + 1u, levels - 1u, nf, passes, dst + b * block,
                         src + b * block, block, twiddles);
  }
}

// Vector k of `in` to its place among the blocks.
template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void GatherBlocks(D d,
                               std::size_t count,
                               SplitOrder order,
                               const T* HWY_RESTRICT in,
                               T* HWY_RESTRICT blocks) noexcept {
  for (std::size_t k = 0; k < count; ++k) {
    VStore(VLoad(d, in, k), d, blocks, order.NextPosition());
  }
}

// The reverse: the blocks' results, back in their order.
template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void SpreadBlocks(D d,
                               std::size_t count,
                               SplitOrder order,
                               const T* HWY_RESTRICT blocks,
                               T* HWY_RESTRICT out) noexcept {
  for (std::size_t k = 0; k < count; ++k) {
    VStore(VLoad(d, blocks, order.NextPosition()), d, out, k);
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_KERNELS_SPLIT_REAL_INL_HPP_
