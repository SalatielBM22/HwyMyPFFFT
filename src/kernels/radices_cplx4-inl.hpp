// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Based on FFTPACKv4 by Paul N. Swarztrauber (NCAR, 1985).
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Complex radix-4 butterflies (marton78/pffft). PassCplx4 can read or write the
// caller's interleaved layout, so that the first or last pass of a transform
// does the deinterleave or interleave on the way.

#if defined(HWYMYPFFFT_KERNELS_RADICES_CPLX4_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYMYPFFFT_KERNELS_RADICES_CPLX4_INL_HPP_
#undef HWYMYPFFFT_KERNELS_RADICES_CPLX4_INL_HPP_
#else
#define HWYMYPFFFT_KERNELS_RADICES_CPLX4_INL_HPP_
#endif

#include <cstddef>

#include "src/kernels/simd_ops-inl.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// The radix-4 butterfly of the (re, im) vector pair i of a row. Outputs are
// the twiddled (re, im) pairs of output blocks 0..3.
template <int kFsign, bool kPairsIn = false, class D, typename T = hn::TFromD<D>,
          class V = hn::VFromD<D>>
HWY_INLINE void PassCplx4Butterfly(D d,
                                   const T* HWY_RESTRICT cc,
                                   std::size_t i,
                                   std::size_t ido,
                                   V wr1, V wi1, V wr2, V wi2, V wr3, V wi3,
                                   V& o0r, V& o0i, V& o1r, V& o1i,
                                   V& o2r, V& o2i, V& o3r, V& o3i) noexcept {
  V c0r, c0i, c1r, c1i, c2r, c2i, c3r, c3i;
  LoadCplx<kPairsIn>(d, cc, i, c0r, c0i);
  LoadCplx<kPairsIn>(d, cc, i + ido, c1r, c1i);
  LoadCplx<kPairsIn>(d, cc, i + 2u * ido, c2r, c2i);
  LoadCplx<kPairsIn>(d, cc, i + 3u * ido, c3r, c3i);

  const auto tr1 = hn::Sub(c0r, c2r);
  const auto tr2 = hn::Add(c0r, c2r);
  const auto ti1 = hn::Sub(c0i, c2i);
  const auto ti2 = hn::Add(c0i, c2i);
  const auto tr4 = hn::Sub(c3i, c1i);
  const auto ti4 = hn::Sub(c1r, c3r);
  const auto tr3 = hn::Add(c1r, c3r);
  const auto ti3 = hn::Add(c1i, c3i);

  o0r = hn::Add(tr2, tr3);
  o0i = hn::Add(ti2, ti3);

  o1r = AddFsign<kFsign>(tr1, tr4);
  o1i = AddFsign<kFsign>(ti1, ti4);
  ComplexMulFsign<kFsign>(d, o1r, o1i, wr1, wi1);

  o2r = hn::Sub(tr2, tr3);
  o2i = hn::Sub(ti2, ti3);
  ComplexMulFsign<kFsign>(d, o2r, o2i, wr2, wi2);

  o3r = SubFsign<kFsign>(tr1, tr4);
  o3i = SubFsign<kFsign>(ti1, ti4);
  ComplexMulFsign<kFsign>(d, o3r, o3i, wr3, wi3);
}

// With kPairsIn, cc is the caller's interleaved array (a first pass); with
// kPairsOut, ch is (a last pass).
template <int kFsign, bool kPairsIn = false, bool kPairsOut = false, class D,
          typename T = hn::TFromD<D>>
HWY_NOINLINE void PassCplx4(D d,
                            std::size_t ido,
                            std::size_t l1,
                            const T* HWY_RESTRICT cc,
                            T* HWY_RESTRICT ch,
                            const T* HWY_RESTRICT wa1,
                            const T* HWY_RESTRICT wa2,
                            const T* HWY_RESTRICT wa3) noexcept {
  const std::size_t lanes = hn::Lanes(d);
  const std::size_t l1ido = l1 * ido;
  const std::size_t ido_s = ido * lanes;
  const std::size_t l1ido_s = l1ido * lanes;

  if (ido == 2u) {
    for (std::size_t k = 0; k < l1ido; k += 2u, ch += 2u * lanes, cc += 8u * lanes) {
      hn::VFromD<D> c0r, c0i, c1r, c1i, c2r, c2i, c3r, c3i;
      LoadCplx<kPairsIn>(d, cc, 0u, c0r, c0i);
      LoadCplx<kPairsIn>(d, cc, 2u, c1r, c1i);
      LoadCplx<kPairsIn>(d, cc, 4u, c2r, c2i);
      LoadCplx<kPairsIn>(d, cc, 6u, c3r, c3i);

      const auto tr1 = hn::Sub(c0r, c2r);
      const auto tr2 = hn::Add(c0r, c2r);
      const auto ti1 = hn::Sub(c0i, c2i);
      const auto ti2 = hn::Add(c0i, c2i);
      const auto ti4 = hn::Sub(c1r, c3r);
      const auto tr4 = hn::Sub(c3i, c1i);
      const auto tr3 = hn::Add(c1r, c3r);
      const auto ti3 = hn::Add(c1i, c3i);

      StoreCplx<kPairsOut>(d, hn::Add(tr2, tr3), hn::Add(ti2, ti3), ch, 0u);
      StoreCplx<kPairsOut>(d, AddFsign<kFsign>(tr1, tr4), AddFsign<kFsign>(ti1, ti4),
                           ch + l1ido_s, 0u);
      StoreCplx<kPairsOut>(d, hn::Sub(tr2, tr3), hn::Sub(ti2, ti3), ch + 2u * l1ido_s, 0u);
      StoreCplx<kPairsOut>(d, SubFsign<kFsign>(tr1, tr4), SubFsign<kFsign>(ti1, ti4),
                           ch + 3u * l1ido_s, 0u);
    }
    return;
  }

  for (std::size_t k = 0; k < l1ido; k += ido, ch += ido_s, cc += 4u * ido_s) {
    for (std::size_t i = 0; i + 1u < ido; i += 2u) {
      hn::VFromD<D> o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i;
      PassCplx4Butterfly<kFsign, kPairsIn>(d, cc, i, ido,
                                           hn::Set(d, wa1[i]), hn::Set(d, wa1[i + 1]),
                                           hn::Set(d, wa2[i]), hn::Set(d, wa2[i + 1]),
                                           hn::Set(d, wa3[i]), hn::Set(d, wa3[i + 1]),
                                           o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i);
      StoreCplx<kPairsOut>(d, o0r, o0i, ch, i);
      StoreCplx<kPairsOut>(d, o1r, o1i, ch + l1ido_s, i);
      StoreCplx<kPairsOut>(d, o2r, o2i, ch + 2u * l1ido_s, i);
      StoreCplx<kPairsOut>(d, o3r, o3i, ch + 3u * l1ido_s, i);
    }
  }
}

// PassCplx4 writing each output row in whole 64-byte lines (two butterflies per
// step); bit-identical to it. Falls back to PassCplx4 unless vectors are 16
// bytes and ido is a multiple of the 4 vectors of a line.
template <int kFsign, class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void PassCplx4Lines(D d,
                                 std::size_t ido,
                                 std::size_t l1,
                                 const T* HWY_RESTRICT cc,
                                 T* HWY_RESTRICT ch,
                                 const T* HWY_RESTRICT wa1,
                                 const T* HWY_RESTRICT wa2,
                                 const T* HWY_RESTRICT wa3) noexcept {
  const std::size_t lanes = hn::Lanes(d);
  if ((ido % 4u) != 0u || lanes * sizeof(T) != 16u) {
    PassCplx4<kFsign>(d, ido, l1, cc, ch, wa1, wa2, wa3);
    return;
  }
  const std::size_t l1ido = l1 * ido;
  const std::size_t ido_s = ido * lanes;
  const std::size_t l1ido_s = l1ido * lanes;

  for (std::size_t k = 0; k < l1ido; k += ido, ch += ido_s, cc += 4u * ido_s) {
    for (std::size_t i = 0; i < ido; i += 4u) {
      hn::VFromD<D> p0r, p0i, p1r, p1i, p2r, p2i, p3r, p3i;
      hn::VFromD<D> q0r, q0i, q1r, q1i, q2r, q2i, q3r, q3i;
      hn::VFromD<D> wr1, wi1, wr2, wi2, wr3, wi3;
      StepTwiddle<0>(d, wa1 + i, wr1, wi1);
      StepTwiddle<0>(d, wa2 + i, wr2, wi2);
      StepTwiddle<0>(d, wa3 + i, wr3, wi3);
      PassCplx4Butterfly<kFsign>(d, cc, i, ido, wr1, wi1, wr2, wi2, wr3, wi3,
                                 p0r, p0i, p1r, p1i, p2r, p2i, p3r, p3i);
      StepTwiddle<1>(d, wa1 + i, wr1, wi1);
      StepTwiddle<1>(d, wa2 + i, wr2, wi2);
      StepTwiddle<1>(d, wa3 + i, wr3, wi3);
      PassCplx4Butterfly<kFsign>(d, cc, i + 2u, ido, wr1, wi1, wr2, wi2, wr3, wi3,
                                 q0r, q0i, q1r, q1i, q2r, q2i, q3r, q3i);
      VStore(p0r, d, ch, i);
      VStore(p0i, d, ch, i + 1);
      VStore(q0r, d, ch, i + 2);
      VStore(q0i, d, ch, i + 3);
      VStore(p1r, d, ch + l1ido_s, i);
      VStore(p1i, d, ch + l1ido_s, i + 1);
      VStore(q1r, d, ch + l1ido_s, i + 2);
      VStore(q1i, d, ch + l1ido_s, i + 3);
      VStore(p2r, d, ch + 2u * l1ido_s, i);
      VStore(p2i, d, ch + 2u * l1ido_s, i + 1);
      VStore(q2r, d, ch + 2u * l1ido_s, i + 2);
      VStore(q2i, d, ch + 2u * l1ido_s, i + 3);
      VStore(p3r, d, ch + 3u * l1ido_s, i);
      VStore(p3i, d, ch + 3u * l1ido_s, i + 1);
      VStore(q3r, d, ch + 3u * l1ido_s, i + 2);
      VStore(q3i, d, ch + 3u * l1ido_s, i + 3);
    }
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_KERNELS_RADICES_CPLX4_INL_HPP_
