// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Based on FFTPACKv4 by Paul N. Swarztrauber (NCAR, 1985).
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Direct port of marton78/pffft complex radix-2, 3, 4, 5, 6, 8 butterflies
// parameterized over Google Highway ScalableTag<T> / CappedTag<T, 4>.

#if defined(HWYMYPFFFT_KERNELS_RADICES_CPLX_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYMYPFFFT_KERNELS_RADICES_CPLX_INL_HPP_
#undef HWYMYPFFFT_KERNELS_RADICES_CPLX_INL_HPP_
#else
#define HWYMYPFFFT_KERNELS_RADICES_CPLX_INL_HPP_
#endif

#include <cstddef>

#include "hwymypffft/plan.hpp"
#include "src/kernels/simd_ops-inl.hpp"
#include "src/plan_setup.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <int kFsign, class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void PassCplx2(D d,
                            std::size_t ido,
                            std::size_t l1,
                            const T* HWY_RESTRICT cc,
                            T* HWY_RESTRICT ch,
                            const T* HWY_RESTRICT wa1) noexcept {
  const std::size_t lanes = hn::Lanes(d);
  const std::size_t l1ido = l1 * ido;
  const std::size_t ido_s = ido * lanes;
  const std::size_t l1ido_s = l1ido * lanes;

  if (ido <= 2u) {
    for (std::size_t k = 0; k < l1ido; k += ido, ch += ido_s, cc += 2u * ido_s) {
      const auto c0r = VLoad(d, cc, 0);
      const auto c1r = VLoad(d, cc, ido);
      const auto c0i = VLoad(d, cc, 1);
      const auto c1i = VLoad(d, cc, ido + 1);
      VStore(hn::Add(c0r, c1r), d, ch, 0);
      VStore(hn::Sub(c0r, c1r), d, ch, l1ido);
      VStore(hn::Add(c0i, c1i), d, ch, 1);
      VStore(hn::Sub(c0i, c1i), d, ch, l1ido + 1);
    }
    return;
  }

  for (std::size_t k = 0; k < l1ido; k += ido, ch += ido_s, cc += 2u * ido_s) {
    for (std::size_t i = 0; i + 1u < ido; i += 2u) {
      const auto c0r = VLoad(d, cc, i);
      const auto c1r = VLoad(d, cc, i + ido);
      const auto c0i = VLoad(d, cc, i + 1);
      const auto c1i = VLoad(d, cc, i + ido + 1);
      auto tr2 = hn::Sub(c0r, c1r);
      auto ti2 = hn::Sub(c0i, c1i);
      VStore(hn::Add(c0r, c1r), d, ch, i);
      VStore(hn::Add(c0i, c1i), d, ch, i + 1);
      ComplexMulFsign<kFsign>(d, tr2, ti2, hn::Set(d, wa1[i]), hn::Set(d, wa1[i + 1]));
      VStore(tr2, d, ch + l1ido_s, i);
      VStore(ti2, d, ch + l1ido_s, i + 1);
    }
  }
}

template <int kFsign, class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void PassCplx3(D d,
                            std::size_t ido,
                            std::size_t l1,
                            const T* HWY_RESTRICT cc,
                            T* HWY_RESTRICT ch,
                            const T* HWY_RESTRICT wa1,
                            const T* HWY_RESTRICT wa2) noexcept {
  const std::size_t lanes = hn::Lanes(d);
  const std::size_t l1ido = l1 * ido;
  const std::size_t ido_s = ido * lanes;
  const std::size_t l1ido_s = l1ido * lanes;
  const auto vtaur = hn::Set(d, static_cast<T>(-0.5));
  const auto vtaui = hn::Set(d, static_cast<T>(0.86602540378443864676 * static_cast<double>(kFsign)));

  for (std::size_t k = 0; k < l1ido; k += ido, cc += 3u * ido_s, ch += ido_s) {
    for (std::size_t i = 0; i + 1u < ido; i += 2u) {
      const auto c0r = VLoad(d, cc, i);
      const auto c0i = VLoad(d, cc, i + 1);
      const auto c1r = VLoad(d, cc, i + ido);
      const auto c1i = VLoad(d, cc, i + ido + 1);
      const auto c2r = VLoad(d, cc, i + 2u * ido);
      const auto c2i = VLoad(d, cc, i + 2u * ido + 1);

      const auto tr2 = hn::Add(c1r, c2r);
      const auto cr2 = hn::MulAdd(vtaur, tr2, c0r);
      VStore(hn::Add(c0r, tr2), d, ch, i);
      const auto ti2 = hn::Add(c1i, c2i);
      const auto ci2 = hn::MulAdd(vtaur, ti2, c0i);
      VStore(hn::Add(c0i, ti2), d, ch, i + 1);

      const auto cr3 = hn::Mul(vtaui, hn::Sub(c1r, c2r));
      const auto ci3 = hn::Mul(vtaui, hn::Sub(c1i, c2i));
      auto dr2 = hn::Sub(cr2, ci3);
      auto dr3 = hn::Add(cr2, ci3);
      auto di2 = hn::Add(ci2, cr3);
      auto di3 = hn::Sub(ci2, cr3);

      ComplexMulFsign<kFsign>(d, dr2, di2, hn::Set(d, wa1[i]), hn::Set(d, wa1[i + 1]));
      VStore(dr2, d, ch + l1ido_s, i);
      VStore(di2, d, ch + l1ido_s, i + 1);

      ComplexMulFsign<kFsign>(d, dr3, di3, hn::Set(d, wa2[i]), hn::Set(d, wa2[i + 1]));
      VStore(dr3, d, ch + 2u * l1ido_s, i);
      VStore(di3, d, ch + 2u * l1ido_s, i + 1);
    }
  }
}

// The radix-4 butterfly of the (re, im) vector pair i of a row. Outputs are
// the twiddled (re, im) pairs of output blocks 0..3.
template <int kFsign, class D, typename T = hn::TFromD<D>, class V = hn::VFromD<D>>
HWY_INLINE void PassCplx4Butterfly(D d,
                                   const T* HWY_RESTRICT cc,
                                   std::size_t i,
                                   std::size_t ido,
                                   V wr1, V wi1, V wr2, V wi2, V wr3, V wi3,
                                   V& o0r, V& o0i, V& o1r, V& o1i,
                                   V& o2r, V& o2i, V& o3r, V& o3i) noexcept {
  const auto c0r = VLoad(d, cc, i);
  const auto c0i = VLoad(d, cc, i + 1);
  const auto c1r = VLoad(d, cc, i + ido);
  const auto c1i = VLoad(d, cc, i + ido + 1);
  const auto c2r = VLoad(d, cc, i + 2u * ido);
  const auto c2i = VLoad(d, cc, i + 2u * ido + 1);
  const auto c3r = VLoad(d, cc, i + 3u * ido);
  const auto c3i = VLoad(d, cc, i + 3u * ido + 1);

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

template <int kFsign, class D, typename T = hn::TFromD<D>>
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
      const auto c0r = VLoad(d, cc, 0);
      const auto c0i = VLoad(d, cc, 1);
      const auto c1r = VLoad(d, cc, 2);
      const auto c1i = VLoad(d, cc, 3);
      const auto c2r = VLoad(d, cc, 4);
      const auto c2i = VLoad(d, cc, 5);
      const auto c3r = VLoad(d, cc, 6);
      const auto c3i = VLoad(d, cc, 7);

      const auto tr1 = hn::Sub(c0r, c2r);
      const auto tr2 = hn::Add(c0r, c2r);
      const auto ti1 = hn::Sub(c0i, c2i);
      const auto ti2 = hn::Add(c0i, c2i);
      const auto ti4 = hn::Sub(c1r, c3r);
      const auto tr4 = hn::Sub(c3i, c1i);
      const auto tr3 = hn::Add(c1r, c3r);
      const auto ti3 = hn::Add(c1i, c3i);

      VStore(hn::Add(tr2, tr3), d, ch, 0);
      VStore(hn::Add(ti2, ti3), d, ch, 1);
      VStore(AddFsign<kFsign>(tr1, tr4), d, ch + l1ido_s, 0);
      VStore(AddFsign<kFsign>(ti1, ti4), d, ch + l1ido_s, 1);
      VStore(hn::Sub(tr2, tr3), d, ch + 2u * l1ido_s, 0);
      VStore(hn::Sub(ti2, ti3), d, ch + 2u * l1ido_s, 1);
      VStore(SubFsign<kFsign>(tr1, tr4), d, ch + 3u * l1ido_s, 0);
      VStore(SubFsign<kFsign>(ti1, ti4), d, ch + 3u * l1ido_s, 1);
    }
    return;
  }

  for (std::size_t k = 0; k < l1ido; k += ido, ch += ido_s, cc += 4u * ido_s) {
    for (std::size_t i = 0; i + 1u < ido; i += 2u) {
      hn::VFromD<D> o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i;
      PassCplx4Butterfly<kFsign>(d, cc, i, ido,
                                 hn::Set(d, wa1[i]), hn::Set(d, wa1[i + 1]),
                                 hn::Set(d, wa2[i]), hn::Set(d, wa2[i + 1]),
                                 hn::Set(d, wa3[i]), hn::Set(d, wa3[i + 1]),
                                 o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i);
      VStore(o0r, d, ch, i);
      VStore(o0i, d, ch, i + 1);
      VStore(o1r, d, ch + l1ido_s, i);
      VStore(o1i, d, ch + l1ido_s, i + 1);
      VStore(o2r, d, ch + 2u * l1ido_s, i);
      VStore(o2i, d, ch + 2u * l1ido_s, i + 1);
      VStore(o3r, d, ch + 3u * l1ido_s, i);
      VStore(o3i, d, ch + 3u * l1ido_s, i + 1);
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

template <int kFsign, class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void PassCplx5(D d,
                            std::size_t ido,
                            std::size_t l1,
                            const T* HWY_RESTRICT cc,
                            T* HWY_RESTRICT ch,
                            const T* HWY_RESTRICT wa1,
                            const T* HWY_RESTRICT wa2,
                            const T* HWY_RESTRICT wa3,
                            const T* HWY_RESTRICT wa4) noexcept {
  const std::size_t lanes = hn::Lanes(d);
  const std::size_t l1ido = l1 * ido;
  const std::size_t ido_s = ido * lanes;
  const std::size_t l1ido_s = l1ido * lanes;

  const auto vtr11 = hn::Set(d, static_cast<T>(0.30901699437494742410));
  const auto vti11 = hn::Set(d, static_cast<T>(0.95105651629515357212 * static_cast<double>(kFsign)));
  const auto vtr12 = hn::Set(d, static_cast<T>(-0.80901699437494742410));
  const auto vti12 = hn::Set(d, static_cast<T>(0.58778525229247312917 * static_cast<double>(kFsign)));

  for (std::size_t k = 0; k < l1; ++k, cc += 5u * ido_s, ch += ido_s) {
    for (std::size_t i = 0; i + 1u < ido; i += 2u) {
      const auto x1r = VLoad(d, cc, i);
      const auto x1i = VLoad(d, cc, i + 1);
      const auto x2r = VLoad(d, cc, i + ido);
      const auto x2i = VLoad(d, cc, i + ido + 1);
      const auto x3r = VLoad(d, cc, i + 2u * ido);
      const auto x3i = VLoad(d, cc, i + 2u * ido + 1);
      const auto x4r = VLoad(d, cc, i + 3u * ido);
      const auto x4i = VLoad(d, cc, i + 3u * ido + 1);
      const auto x5r = VLoad(d, cc, i + 4u * ido);
      const auto x5i = VLoad(d, cc, i + 4u * ido + 1);

      const auto ti5 = hn::Sub(x2i, x5i);
      const auto ti2 = hn::Add(x2i, x5i);
      const auto ti4 = hn::Sub(x3i, x4i);
      const auto ti3 = hn::Add(x3i, x4i);
      const auto tr5 = hn::Sub(x2r, x5r);
      const auto tr2 = hn::Add(x2r, x5r);
      const auto tr4 = hn::Sub(x3r, x4r);
      const auto tr3 = hn::Add(x3r, x4r);

      VStore(hn::Add(x1r, hn::Add(tr2, tr3)), d, ch, i);
      VStore(hn::Add(x1i, hn::Add(ti2, ti3)), d, ch, i + 1);

      const auto cr2 = hn::Add(x1r, hn::MulAdd(vtr11, tr2, hn::Mul(vtr12, tr3)));
      const auto ci2 = hn::Add(x1i, hn::MulAdd(vtr11, ti2, hn::Mul(vtr12, ti3)));
      const auto cr3 = hn::Add(x1r, hn::MulAdd(vtr12, tr2, hn::Mul(vtr11, tr3)));
      const auto ci3 = hn::Add(x1i, hn::MulAdd(vtr12, ti2, hn::Mul(vtr11, ti3)));
      const auto cr5 = hn::MulAdd(vti11, tr5, hn::Mul(vti12, tr4));
      const auto ci5 = hn::MulAdd(vti11, ti5, hn::Mul(vti12, ti4));
      const auto cr4 = hn::NegMulAdd(vti11, tr4, hn::Mul(vti12, tr5));
      const auto ci4 = hn::NegMulAdd(vti11, ti4, hn::Mul(vti12, ti5));

      auto dr3 = hn::Sub(cr3, ci4);
      auto dr4 = hn::Add(cr3, ci4);
      auto di3 = hn::Add(ci3, cr4);
      auto di4 = hn::Sub(ci3, cr4);
      auto dr5 = hn::Add(cr2, ci5);
      auto dr2 = hn::Sub(cr2, ci5);
      auto di5 = hn::Sub(ci2, cr5);
      auto di2 = hn::Add(ci2, cr5);

      ComplexMulFsign<kFsign>(d, dr2, di2, hn::Set(d, wa1[i]), hn::Set(d, wa1[i + 1]));
      VStore(dr2, d, ch + l1ido_s, i);
      VStore(di2, d, ch + l1ido_s, i + 1);

      ComplexMulFsign<kFsign>(d, dr3, di3, hn::Set(d, wa2[i]), hn::Set(d, wa2[i + 1]));
      VStore(dr3, d, ch + 2u * l1ido_s, i);
      VStore(di3, d, ch + 2u * l1ido_s, i + 1);

      ComplexMulFsign<kFsign>(d, dr4, di4, hn::Set(d, wa3[i]), hn::Set(d, wa3[i + 1]));
      VStore(dr4, d, ch + 3u * l1ido_s, i);
      VStore(di4, d, ch + 3u * l1ido_s, i + 1);

      ComplexMulFsign<kFsign>(d, dr5, di5, hn::Set(d, wa4[i]), hn::Set(d, wa4[i + 1]));
      VStore(dr5, d, ch + 4u * l1ido_s, i);
      VStore(di5, d, ch + 4u * l1ido_s, i + 1);
    }
  }
}

// Good-Thomas twiddle-free complex radix-6 pass (ido == 1 / idot == 2).
template <int kFsign, class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void PassCplx6(D d,
                            std::size_t l1,
                            const T* HWY_RESTRICT cc,
                            T* HWY_RESTRICT ch) noexcept {
  const std::size_t lanes = hn::Lanes(d);
  const std::size_t l1ido = 2u * l1;
  const std::size_t l1ido_s = l1ido * lanes;
  const auto vtaur = hn::Set(d, static_cast<T>(-0.5));
  const auto vtaui = hn::Set(d, static_cast<T>(0.86602540378443864676));

  for (std::size_t k = 0; k < l1ido; k += 2u, cc += 12u * lanes, ch += 2u * lanes) {
    const auto x0r = VLoad(d, cc, 0);
    const auto x0i = VLoad(d, cc, 1);
    const auto x1r = VLoad(d, cc, 2);
    const auto x1i = VLoad(d, cc, 3);
    const auto x2r = VLoad(d, cc, 4);
    const auto x2i = VLoad(d, cc, 5);
    const auto x3r = VLoad(d, cc, 6);
    const auto x3i = VLoad(d, cc, 7);
    const auto x4r = VLoad(d, cc, 8);
    const auto x4i = VLoad(d, cc, 9);
    const auto x5r = VLoad(d, cc, 10);
    const auto x5i = VLoad(d, cc, 11);

    const auto s0r = hn::Add(x0r, x3r);
    const auto s0i = hn::Add(x0i, x3i);
    const auto s1r = hn::Add(x2r, x5r);
    const auto s1i = hn::Add(x2i, x5i);
    const auto s2r = hn::Add(x4r, x1r);
    const auto s2i = hn::Add(x4i, x1i);
    const auto d0r = hn::Sub(x0r, x3r);
    const auto d0i = hn::Sub(x0i, x3i);
    const auto d1r = hn::Sub(x2r, x5r);
    const auto d1i = hn::Sub(x2i, x5i);
    const auto d2r = hn::Sub(x4r, x1r);
    const auto d2i = hn::Sub(x4i, x1i);

    {
      const auto tr = hn::Add(s1r, s2r);
      const auto ti = hn::Add(s1i, s2i);
      const auto cr = hn::MulAdd(vtaur, tr, s0r);
      const auto ci = hn::MulAdd(vtaur, ti, s0i);
      const auto ur = hn::Mul(vtaui, hn::Sub(s1r, s2r));
      const auto ui = hn::Mul(vtaui, hn::Sub(s1i, s2i));
      VStore(hn::Add(s0r, tr), d, ch, 0);
      VStore(hn::Add(s0i, ti), d, ch, 1);
      VStore(SubFsign<kFsign>(cr, ui), d, ch + 4u * l1ido_s, 0);
      VStore(AddFsign<kFsign>(ci, ur), d, ch + 4u * l1ido_s, 1);
      VStore(AddFsign<kFsign>(cr, ui), d, ch + 2u * l1ido_s, 0);
      VStore(SubFsign<kFsign>(ci, ur), d, ch + 2u * l1ido_s, 1);
    }
    {
      const auto tr = hn::Add(d1r, d2r);
      const auto ti = hn::Add(d1i, d2i);
      const auto cr = hn::MulAdd(vtaur, tr, d0r);
      const auto ci = hn::MulAdd(vtaur, ti, d0i);
      const auto ur = hn::Mul(vtaui, hn::Sub(d1r, d2r));
      const auto ui = hn::Mul(vtaui, hn::Sub(d1i, d2i));
      VStore(hn::Add(d0r, tr), d, ch + 3u * l1ido_s, 0);
      VStore(hn::Add(d0i, ti), d, ch + 3u * l1ido_s, 1);
      VStore(SubFsign<kFsign>(cr, ui), d, ch + 1u * l1ido_s, 0);
      VStore(AddFsign<kFsign>(ci, ur), d, ch + 1u * l1ido_s, 1);
      VStore(AddFsign<kFsign>(cr, ui), d, ch + 5u * l1ido_s, 0);
      VStore(SubFsign<kFsign>(ci, ur), d, ch + 5u * l1ido_s, 1);
    }
  }
}

// Twiddle-free complex radix-8 pass (ido == 1 / idot == 2).
template <int kFsign, class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void PassCplx8(D d,
                            std::size_t l1,
                            const T* HWY_RESTRICT cc,
                            T* HWY_RESTRICT ch) noexcept {
  const std::size_t lanes = hn::Lanes(d);
  const std::size_t l1ido = 2u * l1;
  const std::size_t l1ido_s = l1ido * lanes;
  const auto vk8 = hn::Set(d, static_cast<T>(detail::kSqrt1_2));
  const auto vnk8 = hn::Set(d, static_cast<T>(-detail::kSqrt1_2));

  for (std::size_t k = 0; k < l1ido; k += 2u, cc += 16u * lanes, ch += 2u * lanes) {
    const auto x0r = VLoad(d, cc, 0);
    const auto x0i = VLoad(d, cc, 1);
    const auto x1r = VLoad(d, cc, 2);
    const auto x1i = VLoad(d, cc, 3);
    const auto x2r = VLoad(d, cc, 4);
    const auto x2i = VLoad(d, cc, 5);
    const auto x3r = VLoad(d, cc, 6);
    const auto x3i = VLoad(d, cc, 7);
    const auto x4r = VLoad(d, cc, 8);
    const auto x4i = VLoad(d, cc, 9);
    const auto x5r = VLoad(d, cc, 10);
    const auto x5i = VLoad(d, cc, 11);
    const auto x6r = VLoad(d, cc, 12);
    const auto x6i = VLoad(d, cc, 13);
    const auto x7r = VLoad(d, cc, 14);
    const auto x7i = VLoad(d, cc, 15);

    const auto s0r = hn::Add(x0r, x4r), s0i = hn::Add(x0i, x4i);
    const auto s1r = hn::Add(x1r, x5r), s1i = hn::Add(x1i, x5i);
    const auto s2r = hn::Add(x2r, x6r), s2i = hn::Add(x2i, x6i);
    const auto s3r = hn::Add(x3r, x7r), s3i = hn::Add(x3i, x7i);
    const auto d0r = hn::Sub(x0r, x4r), d0i = hn::Sub(x0i, x4i);
    auto d1r = hn::Sub(x1r, x5r), d1i = hn::Sub(x1i, x5i);
    const auto d2r = hn::Sub(x2r, x6r), d2i = hn::Sub(x2i, x6i);
    auto d3r = hn::Sub(x3r, x7r), d3i = hn::Sub(x3i, x7i);

    {
      const auto a = d1r, b = d1i;
      d1r = hn::Mul(vk8, SubFsign<kFsign>(a, b));
      d1i = hn::Mul(vk8, AddFsign<kFsign>(b, a));
    }
    {
      const auto a = d3r, b = d3i;
      d3r = hn::Mul(vnk8, AddFsign<kFsign>(a, b));
      d3i = hn::Mul(vnk8, SubFsign<kFsign>(b, a));
    }

    {
      const auto t1r = hn::Sub(s0r, s2r), t1i = hn::Sub(s0i, s2i);
      const auto t2r = hn::Add(s0r, s2r), t2i = hn::Add(s0i, s2i);
      const auto t4i = hn::Sub(s1r, s3r), t4r = hn::Sub(s3i, s1i);
      const auto t3r = hn::Add(s1r, s3r), t3i = hn::Add(s1i, s3i);
      VStore(hn::Add(t2r, t3r), d, ch, 0);
      VStore(hn::Add(t2i, t3i), d, ch, 1);
      VStore(AddFsign<kFsign>(t1r, t4r), d, ch + 2u * l1ido_s, 0);
      VStore(AddFsign<kFsign>(t1i, t4i), d, ch + 2u * l1ido_s, 1);
      VStore(hn::Sub(t2r, t3r), d, ch + 4u * l1ido_s, 0);
      VStore(hn::Sub(t2i, t3i), d, ch + 4u * l1ido_s, 1);
      VStore(SubFsign<kFsign>(t1r, t4r), d, ch + 6u * l1ido_s, 0);
      VStore(SubFsign<kFsign>(t1i, t4i), d, ch + 6u * l1ido_s, 1);
    }
    {
      const auto t1r = AddFsign<kFsign>(d0r, d2i), t1i = SubFsign<kFsign>(d0i, d2r);
      const auto t2r = SubFsign<kFsign>(d0r, d2i), t2i = AddFsign<kFsign>(d0i, d2r);
      const auto t4i = hn::Sub(d1r, d3r), t4r = hn::Sub(d3i, d1i);
      const auto t3r = hn::Add(d1r, d3r), t3i = hn::Add(d1i, d3i);
      VStore(hn::Add(t2r, t3r), d, ch + 1u * l1ido_s, 0);
      VStore(hn::Add(t2i, t3i), d, ch + 1u * l1ido_s, 1);
      VStore(AddFsign<kFsign>(t1r, t4r), d, ch + 3u * l1ido_s, 0);
      VStore(AddFsign<kFsign>(t1i, t4i), d, ch + 3u * l1ido_s, 1);
      VStore(hn::Sub(t2r, t3r), d, ch + 5u * l1ido_s, 0);
      VStore(hn::Sub(t2i, t3i), d, ch + 5u * l1ido_s, 1);
      VStore(SubFsign<kFsign>(t1r, t4r), d, ch + 7u * l1ido_s, 0);
      VStore(SubFsign<kFsign>(t1i, t4i), d, ch + 7u * l1ido_s, 1);
    }
  }
}

// One pass over l1 groups of pass.ido rows. l1 is pass.l1 when the pass covers
// the whole array and smaller when it covers one block of a split transform.
template <int kFsign, class D, typename T = hn::TFromD<D>>
HWY_INLINE void RunComplexPass(D d,
                               const detail::PassGeom& pass,
                               std::size_t l1,
                               const T* HWY_RESTRICT in,
                               T* HWY_RESTRICT out,
                               const T* twiddles) noexcept {
  const std::size_t idot = 2u * pass.ido;
  const T* wa = twiddles + pass.wa_offset;

  switch (pass.ip) {
    case 8:
      PassCplx8<kFsign>(d, l1, in, out);
      break;
    case 6:
      PassCplx6<kFsign>(d, l1, in, out);
      break;
    case 5:
      PassCplx5<kFsign>(d, idot, l1, in, out, wa, wa + idot, wa + 2u * idot, wa + 3u * idot);
      break;
    case 4:
      if constexpr (HWY_ARCH_ARM_A64) {
        if (4u * l1 * idot * hn::Lanes(d) * sizeof(T) >= kWholeLineMinBytes) {
          PassCplx4Lines<kFsign>(d, idot, l1, in, out, wa, wa + idot, wa + 2u * idot);
          break;
        }
      }
      PassCplx4<kFsign>(d, idot, l1, in, out, wa, wa + idot, wa + 2u * idot);
      break;
    case 3:
      PassCplx3<kFsign>(d, idot, l1, in, out, wa, wa + idot);
      break;
    case 2:
      PassCplx2<kFsign>(d, idot, l1, in, out, wa);
      break;
    default:
      break;
  }
}

template <int kFsign, class D, typename T = hn::TFromD<D>>
HWY_INLINE T* RunComplexPasses(D d,
                               std::size_t nf,
                               const detail::PassGeom* passes,
                               const T* input_readonly,
                               T* work1,
                               T* work2,
                               const T* twiddles) noexcept {
  const T* in = input_readonly;
  T* out = (in == work2) ? work1 : work2;

  for (std::size_t k = 0; k < nf; ++k) {
    RunComplexPass<kFsign>(d, passes[k], passes[k].l1, in, out, twiddles);
    if (out == work2) {
      out = work1;
      in = work2;
    } else {
      out = work2;
      in = work1;
    }
  }
  return const_cast<T*>(in);
}

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_KERNELS_RADICES_CPLX_INL_HPP_
