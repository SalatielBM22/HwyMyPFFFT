// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Based on FFTPACKv4 by Paul N. Swarztrauber (NCAR, 1985).
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Real backward radix-2/3/4/5/6/8 passes over Double4Pair (logical 4-lane
// double: 2 x CappedTag<double, 2>) for 32-register AArch64 NEON.

#if defined(HWYMYPFFFT_KERNELS_DOUBLE4_REAL_BWD_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYMYPFFFT_KERNELS_DOUBLE4_REAL_BWD_INL_HPP_
#undef HWYMYPFFFT_KERNELS_DOUBLE4_REAL_BWD_INL_HPP_
#else
#define HWYMYPFFFT_KERNELS_DOUBLE4_REAL_BWD_INL_HPP_
#endif

#include <atomic>
#include <cstddef>

#include "src/kernels/double4_real_fwd-inl.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

#if HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE

template <typename D2 = Double2Tag>
HWY_NOINLINE void RadB2Double4(std::size_t ido, std::size_t l1,
                               const double* HWY_RESTRICT cc, double* HWY_RESTRICT ch,
                               const double* HWY_RESTRICT wa1) noexcept {
  const D2 d2;
  const Double2Vec vminus_two = hn::Set(d2, -2.0);
  const std::size_t l1ido = l1 * ido;
  for (std::size_t k = 0; k < l1ido; k += ido) {
    const Vec4D a = D4Load(d2, cc, 2u * k), b = D4Load(d2, cc, 2u * (k + ido) - 1u);
    D4Store(D4Add(a, b), d2, ch, k);
    D4Store(D4Sub(a, b), d2, ch, k + l1ido);
  }
  if (ido < 2u) return;
  if (ido != 2u) {
    for (std::size_t k = 0; k < l1ido; k += ido) {
      for (std::size_t i = 2u; i < ido; i += 2u) {
        const Vec4D a = D4Load(d2, cc, i - 1u + 2u * k);
        const Vec4D b = D4Load(d2, cc, 2u * (k + ido) - i - 1u);
        const Vec4D c = D4Load(d2, cc, i + 2u * k);
        const Vec4D dv = D4Load(d2, cc, 2u * (k + ido) - i);
        D4Store(D4Add(a, b), d2, ch, i - 1u + k);
        Vec4D tr2 = D4Sub(a, b);
        D4Store(D4Sub(c, dv), d2, ch, i + k);
        Vec4D ti2 = D4Add(c, dv);
        D4ComplexMulS(d2, tr2, ti2, hn::Set(d2, wa1[i - 2u]), hn::Set(d2, wa1[i - 1u]), tr2, ti2);
        D4Store(tr2, d2, ch, i - 1u + k + l1ido);
        D4Store(ti2, d2, ch, i + k + l1ido);
      }
    }
    if ((ido & 1u) == 1u) return;
  }
  for (std::size_t k = 0; k < l1ido; k += ido) {
    const Vec4D a = D4Load(d2, cc, 2u * k + ido - 1u), b = D4Load(d2, cc, 2u * k + ido);
    D4Store(D4Add(a, a), d2, ch, k + ido - 1u);
    D4Store(D4MulS(vminus_two, b), d2, ch, k + ido - 1u + l1ido);
  }
}

HWY_INLINE void RadB3StepH(Double2Tag d2, const double* HWY_RESTRICT in, double* HWY_RESTRICT out,
                           std::size_t ido, std::size_t l1ido, std::size_t i,
                           Double2Vec vtaur, Double2Vec vtaui, Double2Vec w1r, Double2Vec w1i,
                           Double2Vec w2r, Double2Vec w2i, std::size_t h) noexcept {
  const std::size_t ic = ido - i;
  const Double2Vec a0r = D4LoadH(d2, in, i - 1u, h), a0i = D4LoadH(d2, in, i, h);
  const Double2Vec a1r = D4LoadH(d2, in, ido + ic - 1u, h), a1i = D4LoadH(d2, in, ido + ic, h);
  const Double2Vec a2r = D4LoadH(d2, in, 2u * ido + i - 1u, h), a2i = D4LoadH(d2, in, 2u * ido + i, h);
  const Double2Vec tr2 = hn::Add(a2r, a1r), cr2 = hn::MulAdd(vtaur, tr2, a0r);
  D4StoreH(hn::Add(a0r, tr2), d2, out, i - 1u, h);
  const Double2Vec ti2 = hn::Sub(a2i, a1i), ci2 = hn::MulAdd(vtaur, ti2, a0i);
  D4StoreH(hn::Add(a0i, ti2), d2, out, i, h);
  const Double2Vec cr3 = hn::Mul(vtaui, hn::Sub(a2r, a1r)), ci3 = hn::Mul(vtaui, hn::Add(a2i, a1i));
  Double2Vec dr2 = hn::Sub(cr2, ci3), dr3 = hn::Add(cr2, ci3);
  Double2Vec di2 = hn::Add(ci2, cr3), di3 = hn::Sub(ci2, cr3);
  ComplexMul(d2, dr2, di2, w1r, w1i, dr2, di2);
  D4StoreH(dr2, d2, out, l1ido + i - 1u, h);
  D4StoreH(di2, d2, out, l1ido + i, h);
  ComplexMul(d2, dr3, di3, w2r, w2i, dr3, di3);
  D4StoreH(dr3, d2, out, 2u * l1ido + i - 1u, h);
  D4StoreH(di3, d2, out, 2u * l1ido + i, h);
}

template <typename D2 = Double2Tag>
HWY_NOINLINE void RadB3Double4(std::size_t ido, std::size_t l1,
                               const double* HWY_RESTRICT cc, double* HWY_RESTRICT ch,
                               const double* HWY_RESTRICT wa1,
                               const double* HWY_RESTRICT wa2) noexcept {
  const D2 d2;
  const Double2Vec vtaur = hn::Set(d2, -0.5);
  const Double2Vec vtaui = hn::Set(d2, 0.86602540378443864676);
  const Double2Vec vtaui_2 = hn::Set(d2, 1.7320508075688772935);
  const Double2Vec vminus_taui_2 = hn::Set(d2, -1.7320508075688772935);
  for (std::size_t k = 0; k < l1; ++k) {
    const Vec4D c0 = D4Load(d2, cc, 3u * k * ido);
    const Vec4D c1 = D4Load(d2, cc, ido - 1u + (3u * k + 1u) * ido);
    const Vec4D tr2 = D4Add(c1, c1), cr2 = D4MulAddS(vtaur, tr2, c0);
    D4Store(D4Add(c0, tr2), d2, ch, k * ido);
    const Vec4D ci3 = D4MulS(vtaui_2, D4Load(d2, cc, (3u * k + 2u) * ido));
    D4Store(D4Sub(cr2, ci3), d2, ch, (k + l1) * ido);
    D4Store(D4Add(cr2, ci3), d2, ch, (k + 2u * l1) * ido);
  }
  if (ido == 1u) return;
  const bool even = ((ido & 1u) == 0u);
  const std::size_t l1ido = l1 * ido;
  for (std::size_t k = 0; k < l1; ++k) {
    const double* HWY_RESTRICT in = cc + 12u * k * ido;
    double* HWY_RESTRICT out = ch + 4u * k * ido;
    for (std::size_t i = 2u; i < ido; i += 2u) {
      const Double2Vec w1r = hn::Set(d2, wa1[i - 2u]), w1i = hn::Set(d2, wa1[i - 1u]);
      const Double2Vec w2r = hn::Set(d2, wa2[i - 2u]), w2i = hn::Set(d2, wa2[i - 1u]);
      RadB3StepH(d2, in, out, ido, l1ido, i, vtaur, vtaui, w1r, w1i, w2r, w2i, 0u);
      RadB3StepH(d2, in, out, ido, l1ido, i, vtaur, vtaui, w1r, w1i, w2r, w2i, 2u);
    }
    if (even) {
      const Vec4D r = D4Load(d2, cc, ido - 1u + 3u * k * ido);
      const Vec4D im = D4Load(d2, cc, (3u * k + 1u) * ido);
      const Vec4D q = D4Load(d2, cc, ido - 1u + (3u * k + 2u) * ido);
      const Vec4D diff = D4Sub(r, q), w = D4MulS(vminus_taui_2, im);
      D4Store(D4Add(D4Add(r, r), q), d2, ch, ido - 1u + k * ido);
      D4Store(D4Add(diff, w), d2, ch, ido - 1u + (k + l1) * ido);
      D4Store(D4Sub(w, diff), d2, ch, ido - 1u + (k + 2u * l1) * ido);
    }
  }
}

HWY_INLINE void RadB4StepH(Double2Tag d2, const double* HWY_RESTRICT cc, double* HWY_RESTRICT ch,
                           std::size_t base, std::size_t k, std::size_t ido, std::size_t l1ido,
                           std::size_t i, const double* HWY_RESTRICT wa1,
                           const double* HWY_RESTRICT wa2, const double* HWY_RESTRICT wa3,
                           std::size_t h) noexcept {
  const Double2Vec p_i0 = D4LoadH(d2, cc, base + i - 1u, h);
  const Double2Vec p_4i0 = D4LoadH(d2, cc, base + 4u * ido - i - 1u, h);
  const Double2Vec p_2pi0 = D4LoadH(d2, cc, base + 2u * ido + i - 1u, h);
  const Double2Vec p_2mi0 = D4LoadH(d2, cc, base + 2u * ido - i - 1u, h);
  const Double2Vec tr1 = hn::Sub(p_i0, p_4i0), tr2 = hn::Add(p_i0, p_4i0);
  const Double2Vec ti4 = hn::Sub(p_2pi0, p_2mi0), tr3 = hn::Add(p_2pi0, p_2mi0);
  D4StoreH(hn::Add(tr2, tr3), d2, ch, k + i - 1u, h);
  Double2Vec cr3 = hn::Sub(tr2, tr3);
  const Double2Vec p_i1 = D4LoadH(d2, cc, base + i, h);
  const Double2Vec p_4i1 = D4LoadH(d2, cc, base + 4u * ido - i, h);
  const Double2Vec p_2pi1 = D4LoadH(d2, cc, base + 2u * ido + i, h);
  const Double2Vec p_2mi1 = D4LoadH(d2, cc, base + 2u * ido - i, h);
  const Double2Vec ti3 = hn::Sub(p_2pi1, p_2mi1), tr4 = hn::Add(p_2pi1, p_2mi1);
  Double2Vec cr2 = hn::Sub(tr1, tr4), cr4 = hn::Add(tr1, tr4);
  const Double2Vec ti1 = hn::Add(p_i1, p_4i1), ti2 = hn::Sub(p_i1, p_4i1);
  D4StoreH(hn::Add(ti2, ti3), d2, ch, k + i, h);
  Double2Vec ci3 = hn::Sub(ti2, ti3), ci2 = hn::Add(ti1, ti4), ci4 = hn::Sub(ti1, ti4);
  ComplexMul(d2, cr2, ci2, hn::Set(d2, wa1[i - 2u]), hn::Set(d2, wa1[i - 1u]), cr2, ci2);
  D4StoreH(cr2, d2, ch, k + i - 1u + l1ido, h);
  D4StoreH(ci2, d2, ch, k + i + l1ido, h);
  ComplexMul(d2, cr3, ci3, hn::Set(d2, wa2[i - 2u]), hn::Set(d2, wa2[i - 1u]), cr3, ci3);
  D4StoreH(cr3, d2, ch, k + i - 1u + 2u * l1ido, h);
  D4StoreH(ci3, d2, ch, k + i + 2u * l1ido, h);
  ComplexMul(d2, cr4, ci4, hn::Set(d2, wa3[i - 2u]), hn::Set(d2, wa3[i - 1u]), cr4, ci4);
  D4StoreH(cr4, d2, ch, k + i - 1u + 3u * l1ido, h);
  D4StoreH(ci4, d2, ch, k + i + 3u * l1ido, h);
}

template <typename D2 = Double2Tag>
HWY_NOINLINE void RadB4Double4(std::size_t ido, std::size_t l1,
                               const double* HWY_RESTRICT cc, double* HWY_RESTRICT ch,
                               const double* HWY_RESTRICT wa1, const double* HWY_RESTRICT wa2,
                               const double* HWY_RESTRICT wa3) noexcept {
  const D2 d2;
  const Double2Vec vminus_sqrt2 = hn::Set(d2, -detail::kSqrt2);
  const Double2Vec vtwo = hn::Set(d2, 2.0);
  const std::size_t l1ido = l1 * ido;
  for (std::size_t k = 0; k < l1ido; k += ido) {
    const Vec4D a = D4Load(d2, cc, 4u * k), b = D4Load(d2, cc, 4u * k + 4u * ido - 1u);
    const Vec4D c = D4Load(d2, cc, 4u * k + 2u * ido), dv = D4Load(d2, cc, 4u * k + 2u * ido - 1u);
    const Vec4D tr3 = D4MulS(vtwo, dv), tr2 = D4Add(a, b);
    const Vec4D tr1 = D4Sub(a, b), tr4 = D4MulS(vtwo, c);
    D4Store(D4Add(tr2, tr3), d2, ch, k);
    D4Store(D4Sub(tr1, tr4), d2, ch, k + l1ido);
    D4Store(D4Sub(tr2, tr3), d2, ch, k + 2u * l1ido);
    D4Store(D4Add(tr1, tr4), d2, ch, k + 3u * l1ido);
  }
  if (ido < 2u) return;
  if (ido != 2u) {
    for (std::size_t k = 0; k < l1ido; k += ido) {
      const std::size_t base = 4u * k;
      for (std::size_t i = 2u; i < ido; i += 2u) {
        RadB4StepH(d2, cc, ch, base, k, ido, l1ido, i, wa1, wa2, wa3, 0u);
        RadB4StepH(d2, cc, ch, base, k, ido, l1ido, i, wa1, wa2, wa3, 2u);
      }
    }
    if ((ido & 1u) == 1u) return;
  }
  for (std::size_t k = 0; k < l1ido; k += ido) {
    const std::size_t i0 = 4u * k + ido;
    const Vec4D c = D4Load(d2, cc, i0 - 1u), dv = D4Load(d2, cc, i0 + 2u * ido - 1u);
    const Vec4D a = D4Load(d2, cc, i0), b = D4Load(d2, cc, i0 + 2u * ido);
    const Vec4D tr1 = D4Sub(c, dv), tr2 = D4Add(c, dv);
    const Vec4D ti1 = D4Add(b, a), ti2 = D4Sub(b, a);
    D4Store(D4Add(tr2, tr2), d2, ch, ido - 1u + k);
    D4Store(D4MulS(vminus_sqrt2, D4Sub(ti1, tr1)), d2, ch, ido - 1u + k + l1ido);
    D4Store(D4Add(ti2, ti2), d2, ch, ido - 1u + k + 2u * l1ido);
    D4Store(D4MulS(vminus_sqrt2, D4Add(ti1, tr1)), d2, ch, ido - 1u + k + 3u * l1ido);
  }
}

HWY_INLINE void RadB5StepH(Double2Tag d2, const double* HWY_RESTRICT in, double* HWY_RESTRICT out,
                           std::size_t ido, std::size_t l1ido, std::size_t i,
                           const double* HWY_RESTRICT wa1, const double* HWY_RESTRICT wa2,
                           const double* HWY_RESTRICT wa3, const double* HWY_RESTRICT wa4,
                           Double2Vec vtr11, Double2Vec vti11, Double2Vec vtr12, Double2Vec vti12,
                           std::size_t h) noexcept {
  const std::size_t ic = ido + 2u - i;
  const Double2Vec c1r = D4LoadH(d2, in, i - 2u, h), c1i = D4LoadH(d2, in, i - 1u, h);
  const Double2Vec c3r = D4LoadH(d2, in, 2u * ido + i - 2u, h);
  const Double2Vec c3i = D4LoadH(d2, in, 2u * ido + i - 1u, h);
  const Double2Vec c2r = D4LoadH(d2, in, ido + ic - 2u, h);
  const Double2Vec c2i = D4LoadH(d2, in, ido + ic - 1u, h);
  const Double2Vec c5r = D4LoadH(d2, in, 4u * ido + i - 2u, h);
  const Double2Vec c5i = D4LoadH(d2, in, 4u * ido + i - 1u, h);
  const Double2Vec c4r = D4LoadH(d2, in, 3u * ido + ic - 2u, h);
  const Double2Vec c4i = D4LoadH(d2, in, 3u * ido + ic - 1u, h);
  const Double2Vec ti5 = hn::Add(c3i, c2i), ti2 = hn::Sub(c3i, c2i);
  const Double2Vec ti4 = hn::Add(c5i, c4i), ti3 = hn::Sub(c5i, c4i);
  const Double2Vec tr5 = hn::Sub(c3r, c2r), tr2 = hn::Add(c3r, c2r);
  const Double2Vec tr4 = hn::Sub(c5r, c4r), tr3 = hn::Add(c5r, c4r);
  D4StoreH(hn::Add(c1r, hn::Add(tr2, tr3)), d2, out, i - 2u, h);
  D4StoreH(hn::Add(c1i, hn::Add(ti2, ti3)), d2, out, i - 1u, h);
  const Double2Vec cr2 = hn::Add(c1r, hn::MulAdd(vtr11, tr2, hn::Mul(vtr12, tr3)));
  const Double2Vec ci2 = hn::Add(c1i, hn::MulAdd(vtr11, ti2, hn::Mul(vtr12, ti3)));
  const Double2Vec cr3 = hn::Add(c1r, hn::MulAdd(vtr12, tr2, hn::Mul(vtr11, tr3)));
  const Double2Vec ci3 = hn::Add(c1i, hn::MulAdd(vtr12, ti2, hn::Mul(vtr11, ti3)));
  const Double2Vec cr5 = hn::MulAdd(vti11, tr5, hn::Mul(vti12, tr4));
  const Double2Vec ci5 = hn::MulAdd(vti11, ti5, hn::Mul(vti12, ti4));
  const Double2Vec cr4 = hn::NegMulAdd(vti11, tr4, hn::Mul(vti12, tr5));
  const Double2Vec ci4 = hn::NegMulAdd(vti11, ti4, hn::Mul(vti12, ti5));
  Double2Vec dr3 = hn::Sub(cr3, ci4), dr4 = hn::Add(cr3, ci4);
  Double2Vec di3 = hn::Add(ci3, cr4), di4 = hn::Sub(ci3, cr4);
  Double2Vec dr5 = hn::Add(cr2, ci5), dr2 = hn::Sub(cr2, ci5);
  Double2Vec di5 = hn::Sub(ci2, cr5), di2 = hn::Add(ci2, cr5);
  ComplexMul(d2, dr2, di2, hn::Set(d2, wa1[i - 3u]), hn::Set(d2, wa1[i - 2u]), dr2, di2);
  D4StoreH(dr2, d2, out, l1ido + i - 2u, h);
  D4StoreH(di2, d2, out, l1ido + i - 1u, h);
  ComplexMul(d2, dr3, di3, hn::Set(d2, wa2[i - 3u]), hn::Set(d2, wa2[i - 2u]), dr3, di3);
  D4StoreH(dr3, d2, out, 2u * l1ido + i - 2u, h);
  D4StoreH(di3, d2, out, 2u * l1ido + i - 1u, h);
  ComplexMul(d2, dr4, di4, hn::Set(d2, wa3[i - 3u]), hn::Set(d2, wa3[i - 2u]), dr4, di4);
  D4StoreH(dr4, d2, out, 3u * l1ido + i - 2u, h);
  D4StoreH(di4, d2, out, 3u * l1ido + i - 1u, h);
  ComplexMul(d2, dr5, di5, hn::Set(d2, wa4[i - 3u]), hn::Set(d2, wa4[i - 2u]), dr5, di5);
  D4StoreH(dr5, d2, out, 4u * l1ido + i - 2u, h);
  D4StoreH(di5, d2, out, 4u * l1ido + i - 1u, h);
}

template <typename D2 = Double2Tag>
HWY_NOINLINE void RadB5Double4(std::size_t ido, std::size_t l1,
                               const double* HWY_RESTRICT cc, double* HWY_RESTRICT ch,
                               const double* HWY_RESTRICT wa1, const double* HWY_RESTRICT wa2,
                               const double* HWY_RESTRICT wa3,
                               const double* HWY_RESTRICT wa4) noexcept {
  const D2 d2;
  const Double2Vec vtr11 = hn::Set(d2, 0.30901699437494742410);
  const Double2Vec vti11 = hn::Set(d2, 0.95105651629515357212);
  const Double2Vec vtr12 = hn::Set(d2, -0.80901699437494742410);
  const Double2Vec vti12 = hn::Set(d2, 0.58778525229247312917);
  const Double2Vec vminus_ti11 = hn::Set(d2, -0.95105651629515357212);
  auto cc_idx = [ido](std::size_t a1, std::size_t a2, std::size_t a3) noexcept {
    return ((a3 - 1u) * 5u + (a2 - 1u)) * ido + (a1 - 1u);
  };
  auto ch_idx = [ido, l1](std::size_t a1, std::size_t a2, std::size_t a3) noexcept {
    return ((a3 - 1u) * l1 + (a2 - 1u)) * ido + (a1 - 1u);
  };
  for (std::size_t k = 1u; k <= l1; ++k) {
    for (std::size_t h : {std::size_t{0}, std::size_t{2}}) {
      const Double2Vec c1 = D4LoadH(d2, cc, cc_idx(1u, 1u, k), h);
      const Double2Vec c3 = D4LoadH(d2, cc, cc_idx(1u, 3u, k), h);
      const Double2Vec c5 = D4LoadH(d2, cc, cc_idx(1u, 5u, k), h);
      const Double2Vec c2 = D4LoadH(d2, cc, cc_idx(ido, 2u, k), h);
      const Double2Vec c4 = D4LoadH(d2, cc, cc_idx(ido, 4u, k), h);
      const Double2Vec ti5 = hn::Add(c3, c3), ti4 = hn::Add(c5, c5);
      const Double2Vec tr2 = hn::Add(c2, c2), tr3 = hn::Add(c4, c4);
      D4StoreH(hn::Add(c1, hn::Add(tr2, tr3)), d2, ch, ch_idx(1u, k, 1u), h);
      const Double2Vec cr2 = hn::Add(c1, hn::MulAdd(vtr11, tr2, hn::Mul(vtr12, tr3)));
      const Double2Vec cr3 = hn::Add(c1, hn::MulAdd(vtr12, tr2, hn::Mul(vtr11, tr3)));
      const Double2Vec ci5 = hn::MulAdd(vti11, ti5, hn::Mul(vti12, ti4));
      const Double2Vec ci4 = hn::NegMulAdd(vti11, ti4, hn::Mul(vti12, ti5));
      D4StoreH(hn::Sub(cr2, ci5), d2, ch, ch_idx(1u, k, 2u), h);
      D4StoreH(hn::Sub(cr3, ci4), d2, ch, ch_idx(1u, k, 3u), h);
      D4StoreH(hn::Add(cr3, ci4), d2, ch, ch_idx(1u, k, 4u), h);
      D4StoreH(hn::Add(cr2, ci5), d2, ch, ch_idx(1u, k, 5u), h);
      if (h == 0u) std::atomic_signal_fence(std::memory_order_seq_cst);
    }
  }
  if (ido == 1u) return;
  const bool even = ((ido & 1u) == 0u);
  const std::size_t l1ido = l1 * ido;
  for (std::size_t k = 1u; k <= l1; ++k) {
    const double* HWY_RESTRICT in = cc + 20u * (k - 1u) * ido;
    double* HWY_RESTRICT out = ch + 4u * (k - 1u) * ido;
    for (std::size_t i = 3u; i <= ido; i += 2u) {
      RadB5StepH(d2, in, out, ido, l1ido, i, wa1, wa2, wa3, wa4, vtr11, vti11, vtr12, vti12, 0u);
      std::atomic_signal_fence(std::memory_order_seq_cst);
      RadB5StepH(d2, in, out, ido, l1ido, i, wa1, wa2, wa3, wa4, vtr11, vti11, vtr12, vti12, 2u);
    }
    if (even) {
      for (std::size_t h : {std::size_t{0}, std::size_t{2}}) {
        const Double2Vec q = D4LoadH(d2, cc, cc_idx(ido, 5u, k), h);
        const Double2Vec a0 = D4LoadH(d2, cc, cc_idx(ido, 1u, k), h);
        const Double2Vec b0 = D4LoadH(d2, cc, cc_idx(1u, 2u, k), h);
        const Double2Vec a1 = D4LoadH(d2, cc, cc_idx(ido, 3u, k), h);
        const Double2Vec b1 = D4LoadH(d2, cc, cc_idx(1u, 4u, k), h);
        const Double2Vec r0 = hn::Add(a0, a0), i0 = hn::Add(b0, b0);
        const Double2Vec r1 = hn::Add(a1, a1), i1 = hn::Add(b1, b1);
        const Double2Vec p1 = hn::Add(q, hn::MulAdd(vtr12, r0, hn::Mul(vtr11, r1)));
        const Double2Vec p2 = hn::Add(q, hn::MulAdd(vtr11, r0, hn::Mul(vtr12, r1)));
        const Double2Vec s1 = hn::NegMulAdd(vti12, i0, hn::Mul(vminus_ti11, i1));
        const Double2Vec s2 = hn::NegMulAdd(vti11, i0, hn::Mul(vti12, i1));
        D4StoreH(hn::Add(q, hn::Add(r0, r1)), d2, ch, ch_idx(ido, k, 1u), h);
        D4StoreH(hn::Sub(s1, p1), d2, ch, ch_idx(ido, k, 2u), h);
        D4StoreH(hn::Add(s2, p2), d2, ch, ch_idx(ido, k, 3u), h);
        D4StoreH(hn::Sub(s2, p2), d2, ch, ch_idx(ido, k, 4u), h);
        D4StoreH(hn::Add(s1, p1), d2, ch, ch_idx(ido, k, 5u), h);
        if (h == 0u) std::atomic_signal_fence(std::memory_order_seq_cst);
      }
    }
  }
}

template <typename D2 = Double2Tag>
HWY_NOINLINE void RadB6Double4(std::size_t l1, const double* HWY_RESTRICT cc,
                               double* HWY_RESTRICT ch) noexcept {
  const D2 d2;
  const Double2Vec vtwo = hn::Set(d2, 2.0);
  const Double2Vec vsqrt3 = hn::Set(d2, 1.7320508075688772935);
  for (std::size_t k = 0; k < l1; ++k) {
    const std::size_t base = 6u * k;
    const Vec4D x0 = D4Load(d2, cc, base + 0u), r1 = D4Load(d2, cc, base + 1u);
    const Vec4D i1 = D4Load(d2, cc, base + 2u), r2 = D4Load(d2, cc, base + 3u);
    const Vec4D i2 = D4Load(d2, cc, base + 4u), x3 = D4Load(d2, cc, base + 5u);
    const Vec4D u0 = D4MulAddS(vtwo, r2, x0), a = D4Sub(x0, r2), b = D4MulS(vsqrt3, i2);
    const Vec4D v0 = D4MulAddS(vtwo, r1, x3), c = D4Sub(x3, r1), dv = D4MulS(vsqrt3, i1);
    const Vec4D u1 = D4Add(a, b), u2 = D4Sub(a, b), v1 = D4Sub(c, dv), v2 = D4Add(c, dv);
    D4Store(D4Add(u0, v0), d2, ch, k);
    D4Store(D4Sub(u0, v0), d2, ch, k + 3u * l1);
    D4Store(D4Add(u1, v1), d2, ch, k + 2u * l1);
    D4Store(D4Sub(u1, v1), d2, ch, k + 5u * l1);
    D4Store(D4Add(u2, v2), d2, ch, k + 4u * l1);
    D4Store(D4Sub(u2, v2), d2, ch, k + l1);
  }
}

template <typename D2 = Double2Tag>
HWY_NOINLINE void RadB8Double4(std::size_t l1, const double* HWY_RESTRICT cc,
                               double* HWY_RESTRICT ch) noexcept {
  const D2 d2;
  const Double2Vec vtwo = hn::Set(d2, 2.0);
  const Double2Vec vsqrt2 = hn::Set(d2, detail::kSqrt2);
  for (std::size_t k = 0; k < l1; ++k) {
    const std::size_t base = 8u * k;
    for (std::size_t h : {std::size_t{0}, std::size_t{2}}) {
      const Double2Vec x0 = D4LoadH(d2, cc, base + 0u, h), r1 = D4LoadH(d2, cc, base + 1u, h);
      const Double2Vec i1 = D4LoadH(d2, cc, base + 2u, h), r2 = D4LoadH(d2, cc, base + 3u, h);
      const Double2Vec i2 = D4LoadH(d2, cc, base + 4u, h), r3 = D4LoadH(d2, cc, base + 5u, h);
      const Double2Vec i3 = D4LoadH(d2, cc, base + 6u, h), x4 = D4LoadH(d2, cc, base + 7u, h);
      const Double2Vec s = hn::Add(x0, x4), diff = hn::Sub(x0, x4);
      const Double2Vec r2x2 = hn::Mul(vtwo, r2), i2x2 = hn::Mul(vtwo, i2);
      const Double2Vec e0 = hn::Add(s, r2x2), e2 = hn::Sub(s, r2x2);
      const Double2Vec e1 = hn::Sub(diff, i2x2), e3 = hn::Add(diff, i2x2);
      const Double2Vec p = hn::Sub(r1, r3), q = hn::Add(i1, i3);
      const Double2Vec o0 = hn::Mul(vtwo, hn::Add(r1, r3));
      const Double2Vec o2 = hn::Mul(vtwo, hn::Sub(i3, i1));
      const Double2Vec o1 = hn::Mul(vsqrt2, hn::Sub(p, q));
      const Double2Vec o3 = hn::Mul(vsqrt2, hn::Add(p, q));
      D4StoreH(hn::Add(e0, o0), d2, ch, k, h);
      D4StoreH(hn::Sub(e0, o0), d2, ch, k + 4u * l1, h);
      D4StoreH(hn::Add(e1, o1), d2, ch, k + l1, h);
      D4StoreH(hn::Sub(e1, o1), d2, ch, k + 5u * l1, h);
      D4StoreH(hn::Add(e2, o2), d2, ch, k + 2u * l1, h);
      D4StoreH(hn::Sub(e2, o2), d2, ch, k + 6u * l1, h);
      D4StoreH(hn::Sub(e3, o3), d2, ch, k + 3u * l1, h);
      D4StoreH(hn::Add(e3, o3), d2, ch, k + 7u * l1, h);
    }
  }
}

#endif  // HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_KERNELS_DOUBLE4_REAL_BWD_INL_HPP_
