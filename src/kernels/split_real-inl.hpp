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

// Whether the leaf pass (passes[nf - 1], ido == 1) can be fused with the
// multi-level deinterleave / interleave sweep (marton78/pffft 4d219e1
// split_real_dein_composed / split_real_inter_composed).
HWY_INLINE bool CanFuseRealSplit(std::size_t levels,
                                 std::size_t nf,
                                 const detail::PassGeom* passes,
                                 std::size_t count) noexcept {
  if (levels == 0u || nf <= levels + 1u) return false;
  const detail::PassGeom& leaf = passes[nf - 1u];
  if (leaf.ido != 1u) return false;
  if (leaf.ip == 8u) return true;
  if (leaf.ip == 4u) {
    std::size_t p_prod = 1u;
    for (std::size_t l = 0u; l < levels; ++l) p_prod *= passes[l].ip;
    const std::size_t l1_leaf = (count / p_prod) / 4u;
    return (l1_leaf & 1u) == 0u;
  }
  return false;
}

// Fused forward deinterleave + leaf first pass (RadF8 or 2x RadF4, ido == 1),
// writing 8 consecutive SIMD vectors (2-4 full cache lines) per leaf block.
template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void SplitRealDeinComposed(D d,
                                        std::size_t count,
                                        std::size_t levels,
                                        std::size_t nf,
                                        const detail::PassGeom* passes,
                                        const T* HWY_RESTRICT in,
                                        T* HWY_RESTRICT dst) noexcept {
  const std::size_t w = hn::Lanes(d);
  const std::size_t p1 = passes[0].ip;
  const std::size_t m1 = count / p1;
  std::size_t p_total = p1;
  for (std::size_t l = 1u; l < levels; ++l) p_total *= passes[l].ip;
  const std::size_t groups = p_total / p1;
  const std::size_t r = passes[nf - 1u].ip;

  SplitOrder hi(levels > 1u ? levels - 1u : 0u, passes + 1, m1);

  if (r == 8u) {
    const auto vminus_hsqt2 = hn::Set(d, static_cast<T>(-detail::kSqrt1_2));
    const std::size_t l1 = (count / p_total) / 8u;
    const std::size_t ls = p_total * l1;
    for (std::size_t k = 0; k < l1; ++k) {
      const T* cc = in + (p_total * k) * w;
      for (std::size_t jh = 0; jh < groups; ++jh) {
        const std::size_t base = (levels > 1u) ? hi.NextPosition() : (8u * k);
        T* ch = dst + base * w;
        for (std::size_t j = 0; j < p1; ++j, cc += w, ch += m1 * w) {
          const auto x0 = VLoad(d, cc, 0u),       x1 = VLoad(d, cc, 1u * ls);
          const auto x2 = VLoad(d, cc, 2u * ls),  x3 = VLoad(d, cc, 3u * ls);
          const auto x4 = VLoad(d, cc, 4u * ls),  x5 = VLoad(d, cc, 5u * ls);
          const auto x6 = VLoad(d, cc, 6u * ls),  x7 = VLoad(d, cc, 7u * ls);
          const auto a0 = hn::Add(x0, x4), a1 = hn::Add(x1, x5);
          const auto a2 = hn::Add(x2, x6), a3 = hn::Add(x3, x7);
          const auto b0 = hn::Sub(x0, x4), b1 = hn::Sub(x1, x5);
          const auto b2 = hn::Sub(x2, x6), b3 = hn::Sub(x3, x7);
          const auto s02 = hn::Add(a0, a2), s13 = hn::Add(a1, a3);
          const auto t1 = hn::Mul(vminus_hsqt2, hn::Sub(b3, b1));
          const auto t2 = hn::Mul(vminus_hsqt2, hn::Add(b1, b3));
          VStore(hn::Add(s02, s13), d, ch, 0u);
          VStore(hn::Add(b0, t1),   d, ch, 1u);
          VStore(hn::Sub(t2, b2),   d, ch, 2u);
          VStore(hn::Sub(a0, a2),   d, ch, 3u);
          VStore(hn::Sub(a3, a1),   d, ch, 4u);
          VStore(hn::Sub(b0, t1),   d, ch, 5u);
          VStore(hn::Add(b2, t2),   d, ch, 6u);
          VStore(hn::Sub(s02, s13), d, ch, 7u);
        }
      }
      if (levels > 1u) hi.Advance(7u);
    }
    return;
  }

  // r == 4u, l1 even: two rows per block at a time -> 8 consecutive vectors.
  const std::size_t l1 = (count / p_total) / 4u;
  const std::size_t ls = p_total * l1;
  for (std::size_t k = 0; k < l1; k += 2u) {
    const T* cc = in + (p_total * k) * w;
    for (std::size_t jh = 0; jh < groups; ++jh) {
      const std::size_t base = (levels > 1u) ? hi.NextPosition() : (4u * k);
      T* ch = dst + base * w;
      for (std::size_t j = 0; j < p1; ++j, cc += w, ch += m1 * w) {
        {
          const auto a0 = VLoad(d, cc, 0u),      a1 = VLoad(d, cc, ls);
          const auto a2 = VLoad(d, cc, 2u * ls), a3 = VLoad(d, cc, 3u * ls);
          const auto tr1 = hn::Add(a1, a3), tr2 = hn::Add(a0, a2);
          VStore(hn::Add(tr1, tr2), d, ch, 0u);
          VStore(hn::Sub(a0, a2),   d, ch, 1u);
          VStore(hn::Sub(a3, a1),   d, ch, 2u);
          VStore(hn::Sub(tr2, tr1), d, ch, 3u);
        }
        {
          const auto a0 = VLoad(d, cc, p_total),           a1 = VLoad(d, cc, p_total + ls);
          const auto a2 = VLoad(d, cc, p_total + 2u * ls), a3 = VLoad(d, cc, p_total + 3u * ls);
          const auto tr1 = hn::Add(a1, a3), tr2 = hn::Add(a0, a2);
          VStore(hn::Add(tr1, tr2), d, ch, 4u);
          VStore(hn::Sub(a0, a2),   d, ch, 5u);
          VStore(hn::Sub(a3, a1),   d, ch, 6u);
          VStore(hn::Sub(tr2, tr1), d, ch, 7u);
        }
      }
    }
    if (levels > 1u) hi.Advance(7u);
  }
}

// Fused backward leaf last pass (RadB8 or 2x RadB4, ido == 1) + interleave,
// reading 8 consecutive SIMD vectors (2-4 full cache lines) per leaf block.
template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void SplitRealInterComposed(D d,
                                         std::size_t count,
                                         std::size_t levels,
                                         std::size_t nf,
                                         const detail::PassGeom* passes,
                                         const T* HWY_RESTRICT src,
                                         T* HWY_RESTRICT out) noexcept {
  const std::size_t w = hn::Lanes(d);
  const std::size_t p1 = passes[0].ip;
  const std::size_t m1 = count / p1;
  std::size_t p_total = p1;
  for (std::size_t l = 1u; l < levels; ++l) p_total *= passes[l].ip;
  const std::size_t groups = p_total / p1;
  const std::size_t r = passes[nf - 1u].ip;

  SplitOrder hi(levels > 1u ? levels - 1u : 0u, passes + 1, m1);
  const auto vtwo = hn::Set(d, static_cast<T>(2.0));

  if (r == 8u) {
    const auto vsqrt2 = hn::Set(d, static_cast<T>(detail::kSqrt2));
    const std::size_t l1 = (count / p_total) / 8u;
    const std::size_t ls = p_total * l1;
    for (std::size_t k = 0; k < l1; ++k) {
      T* ch = out + (p_total * k) * w;
      for (std::size_t jh = 0; jh < groups; ++jh) {
        const std::size_t base = (levels > 1u) ? hi.NextPosition() : (8u * k);
        const T* cc = src + base * w;
        for (std::size_t j = 0; j < p1; ++j, ch += w, cc += m1 * w) {
          const auto x0 = VLoad(d, cc, 0u), r1 = VLoad(d, cc, 1u);
          const auto i1 = VLoad(d, cc, 2u), r2 = VLoad(d, cc, 3u);
          const auto i2 = VLoad(d, cc, 4u), r3 = VLoad(d, cc, 5u);
          const auto i3 = VLoad(d, cc, 6u), x4 = VLoad(d, cc, 7u);
          const auto s = hn::Add(x0, x4), diff = hn::Sub(x0, x4);
          const auto r2x2 = hn::Mul(vtwo, r2), i2x2 = hn::Mul(vtwo, i2);
          const auto e0 = hn::Add(s, r2x2), e2 = hn::Sub(s, r2x2);
          const auto e1 = hn::Sub(diff, i2x2), e3 = hn::Add(diff, i2x2);
          const auto p = hn::Sub(r1, r3), q = hn::Add(i1, i3);
          const auto o0 = hn::Mul(vtwo, hn::Add(r1, r3));
          const auto o2 = hn::Mul(vtwo, hn::Sub(i3, i1));
          const auto o1 = hn::Mul(vsqrt2, hn::Sub(p, q));
          const auto o3 = hn::Mul(vsqrt2, hn::Add(p, q));
          VStore(hn::Add(e0, o0), d, ch, 0u);
          VStore(hn::Sub(e0, o0), d, ch, 4u * ls);
          VStore(hn::Add(e1, o1), d, ch, 1u * ls);
          VStore(hn::Sub(e1, o1), d, ch, 5u * ls);
          VStore(hn::Add(e2, o2), d, ch, 2u * ls);
          VStore(hn::Sub(e2, o2), d, ch, 6u * ls);
          VStore(hn::Sub(e3, o3), d, ch, 3u * ls);
          VStore(hn::Add(e3, o3), d, ch, 7u * ls);
        }
      }
      if (levels > 1u) hi.Advance(7u);
    }
    return;
  }

  // r == 4u, l1 even: two rows per block at a time -> 8 consecutive vectors.
  const std::size_t l1 = (count / p_total) / 4u;
  const std::size_t ls = p_total * l1;
  for (std::size_t k = 0; k < l1; k += 2u) {
    T* ch = out + (p_total * k) * w;
    for (std::size_t jh = 0; jh < groups; ++jh) {
      const std::size_t base = (levels > 1u) ? hi.NextPosition() : (4u * k);
      const T* cc = src + base * w;
      for (std::size_t j = 0; j < p1; ++j, ch += w, cc += m1 * w) {
        {
          const auto a = VLoad(d, cc, 0u),  b = VLoad(d, cc, 3u);
          const auto c = VLoad(d, cc, 2u),  dv = VLoad(d, cc, 1u);
          const auto tr3 = hn::Mul(vtwo, dv), tr4 = hn::Mul(vtwo, c);
          const auto tr2 = hn::Add(a, b),     tr1 = hn::Sub(a, b);
          VStore(hn::Add(tr2, tr3), d, ch, 0u);
          VStore(hn::Sub(tr1, tr4), d, ch, ls);
          VStore(hn::Sub(tr2, tr3), d, ch, 2u * ls);
          VStore(hn::Add(tr1, tr4), d, ch, 3u * ls);
        }
        {
          const auto a = VLoad(d, cc, 4u),  b = VLoad(d, cc, 7u);
          const auto c = VLoad(d, cc, 6u),  dv = VLoad(d, cc, 5u);
          const auto tr3 = hn::Mul(vtwo, dv), tr4 = hn::Mul(vtwo, c);
          const auto tr2 = hn::Add(a, b),     tr1 = hn::Sub(a, b);
          VStore(hn::Add(tr2, tr3), d, ch, p_total);
          VStore(hn::Sub(tr1, tr4), d, ch, p_total + ls);
          VStore(hn::Sub(tr2, tr3), d, ch, p_total + 2u * ls);
          VStore(hn::Add(tr1, tr4), d, ch, p_total + 3u * ls);
        }
      }
    }
    if (levels > 1u) hi.Advance(7u);
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_KERNELS_SPLIT_REAL_INL_HPP_
