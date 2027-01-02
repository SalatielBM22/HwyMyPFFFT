// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Based on FFTPACKv4 by Paul N. Swarztrauber (NCAR, 1985).
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Real forward and backward radix-2/3/4/5/6/8 passes over Double4Pair (logical
// 4-lane double: 2 x CappedTag<double, 2>) for 32-register AArch64 NEON.
// Every butterfly runs independent 128-bit .lo (offset 0) and .hi (offset 2)
// halves so peak live NEON VREGS stays <= 16 (guaranteed zero spills).

#if defined(HWYMYPFFFT_KERNELS_DOUBLE4_REAL_FWD_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYMYPFFFT_KERNELS_DOUBLE4_REAL_FWD_INL_HPP_
#undef HWYMYPFFFT_KERNELS_DOUBLE4_REAL_FWD_INL_HPP_
#else
#define HWYMYPFFFT_KERNELS_DOUBLE4_REAL_FWD_INL_HPP_
#endif

#include <atomic>
#include <cstddef>

#include "src/kernels/double4_pair-inl.hpp"
#include "src/plan_setup.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

#if HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE

HWY_INLINE Double2Vec D4LoadH(Double2Tag d2, const double* ptr, std::size_t vec,
                              std::size_t half) noexcept {
  return hn::LoadU(d2, ptr + 4u * vec + half);
}

HWY_INLINE void D4StoreH(Double2Vec v, Double2Tag d2, double* ptr, std::size_t vec,
                         std::size_t half) noexcept {
  hn::StoreU(v, d2, ptr + 4u * vec + half);
}

template <typename D2 = Double2Tag>
HWY_NOINLINE void RadF2Double4(std::size_t ido, std::size_t l1,
                               const double* HWY_RESTRICT cc, double* HWY_RESTRICT ch,
                               const double* HWY_RESTRICT wa1) noexcept {
  const D2 d2;
  const std::size_t l1ido = l1 * ido;
  for (std::size_t k = 0; k < l1ido; k += ido) {
    const Vec4D a = D4Load(d2, cc, k), b = D4Load(d2, cc, k + l1ido);
    D4Store(D4Add(a, b), d2, ch, 2u * k);
    D4Store(D4Sub(a, b), d2, ch, 2u * (k + ido) - 1u);
  }
  if (ido < 2u) return;
  if (ido != 2u) {
    for (std::size_t k = 0; k < l1ido; k += ido) {
      for (std::size_t i = 2u; i < ido; i += 2u) {
        Vec4D tr2 = D4Load(d2, cc, i - 1u + k + l1ido), ti2 = D4Load(d2, cc, i + k + l1ido);
        const Vec4D br = D4Load(d2, cc, i - 1u + k), bi = D4Load(d2, cc, i + k);
        D4ComplexMulConjS(d2, tr2, ti2, hn::Set(d2, wa1[i - 2u]), hn::Set(d2, wa1[i - 1u]),
                          tr2, ti2);
        D4Store(D4Add(bi, ti2), d2, ch, i + 2u * k);
        D4Store(D4Sub(ti2, bi), d2, ch, 2u * (k + ido) - i);
        D4Store(D4Add(br, tr2), d2, ch, i - 1u + 2u * k);
        D4Store(D4Sub(br, tr2), d2, ch, 2u * (k + ido) - i - 1u);
      }
    }
    if ((ido & 1u) == 1u) return;
  }
  for (std::size_t k = 0; k < l1ido; k += ido) {
    D4Store(D4Neg(D4Load(d2, cc, ido - 1u + k + l1ido)), d2, ch, 2u * k + ido);
    D4Store(D4Load(d2, cc, k + ido - 1u), d2, ch, 2u * k + ido - 1u);
  }
}

HWY_INLINE void RadF3StepH(Double2Tag d2, const double* HWY_RESTRICT in, double* HWY_RESTRICT out,
                           std::size_t ido, std::size_t l1ido, std::size_t i,
                           Double2Vec vtaur, Double2Vec vtaui, Double2Vec w1r, Double2Vec w1i,
                           Double2Vec w2r, Double2Vec w2i, std::size_t h) noexcept {
  const std::size_t ic = ido - i;
  Double2Vec dr2 = D4LoadH(d2, in, l1ido + i - 1u, h), di2 = D4LoadH(d2, in, l1ido + i, h);
  ComplexMulConj(d2, dr2, di2, w1r, w1i, dr2, di2);
  Double2Vec dr3 = D4LoadH(d2, in, 2u * l1ido + i - 1u, h), di3 = D4LoadH(d2, in, 2u * l1ido + i, h);
  ComplexMulConj(d2, dr3, di3, w2r, w2i, dr3, di3);
  const Double2Vec c0r = D4LoadH(d2, in, i - 1u, h), c0i = D4LoadH(d2, in, i, h);
  const Double2Vec cr2 = hn::Add(dr2, dr3), ci2 = hn::Add(di2, di3);
  D4StoreH(hn::Add(c0r, cr2), d2, out, i - 1u, h);
  D4StoreH(hn::Add(c0i, ci2), d2, out, i, h);
  const Double2Vec tr2 = hn::MulAdd(vtaur, cr2, c0r), ti2 = hn::MulAdd(vtaur, ci2, c0i);
  const Double2Vec tr3 = hn::Mul(vtaui, hn::Sub(di2, di3)), ti3 = hn::Mul(vtaui, hn::Sub(dr3, dr2));
  D4StoreH(hn::Add(tr2, tr3), d2, out, 2u * ido + i - 1u, h);
  D4StoreH(hn::Sub(tr2, tr3), d2, out, ido + ic - 1u, h);
  D4StoreH(hn::Add(ti2, ti3), d2, out, 2u * ido + i, h);
  D4StoreH(hn::Sub(ti3, ti2), d2, out, ido + ic, h);
}

template <typename D2 = Double2Tag>
HWY_NOINLINE void RadF3Double4(std::size_t ido, std::size_t l1,
                               const double* HWY_RESTRICT cc, double* HWY_RESTRICT ch,
                               const double* HWY_RESTRICT wa1,
                               const double* HWY_RESTRICT wa2) noexcept {
  const D2 d2;
  const Double2Vec vtaur = hn::Set(d2, -0.5);
  const Double2Vec vtaui = hn::Set(d2, 0.86602540378443864676);
  const Double2Vec vminus_taui = hn::Set(d2, -0.86602540378443864676);
  for (std::size_t k = 0; k < l1; ++k) {
    const Vec4D c0 = D4Load(d2, cc, k * ido), c1 = D4Load(d2, cc, (k + l1) * ido);
    const Vec4D c2 = D4Load(d2, cc, (k + 2u * l1) * ido);
    const Vec4D cr2 = D4Add(c1, c2);
    D4Store(D4Add(c0, cr2), d2, ch, 3u * k * ido);
    D4Store(D4MulS(vtaui, D4Sub(c2, c1)), d2, ch, (3u * k + 2u) * ido);
    D4Store(D4MulAddS(vtaur, cr2, c0), d2, ch, ido - 1u + (3u * k + 1u) * ido);
  }
  if (ido == 1u) return;
  const bool even = ((ido & 1u) == 0u);
  const std::size_t l1ido = l1 * ido;
  for (std::size_t k = 0; k < l1; ++k) {
    const double* HWY_RESTRICT in = cc + 4u * k * ido;
    double* HWY_RESTRICT out = ch + 12u * k * ido;
    for (std::size_t i = 2u; i < ido; i += 2u) {
      const Double2Vec w1r = hn::Set(d2, wa1[i - 2u]), w1i = hn::Set(d2, wa1[i - 1u]);
      const Double2Vec w2r = hn::Set(d2, wa2[i - 2u]), w2i = hn::Set(d2, wa2[i - 1u]);
      RadF3StepH(d2, in, out, ido, l1ido, i, vtaur, vtaui, w1r, w1i, w2r, w2i, 0u);
      RadF3StepH(d2, in, out, ido, l1ido, i, vtaur, vtaui, w1r, w1i, w2r, w2i, 2u);
    }
    if (even) {
      const Vec4D x0 = D4Load(d2, cc, ido - 1u + k * ido);
      const Vec4D x1 = D4Load(d2, cc, ido - 1u + (k + l1) * ido);
      const Vec4D x2 = D4Load(d2, cc, ido - 1u + (k + 2u * l1) * ido);
      const Vec4D diff = D4Sub(x2, x1);
      D4Store(D4MulAddS(vtaur, diff, x0), d2, ch, ido - 1u + 3u * k * ido);
      D4Store(D4MulS(vminus_taui, D4Add(x1, x2)), d2, ch, (3u * k + 1u) * ido);
      D4Store(D4Add(x0, diff), d2, ch, ido - 1u + (3u * k + 2u) * ido);
    }
  }
}

HWY_INLINE void RadF4StepH(Double2Tag d2, const double* HWY_RESTRICT in, double* HWY_RESTRICT out,
                           std::size_t ido, std::size_t l1ido, std::size_t i,
                           const double* HWY_RESTRICT wa1, const double* HWY_RESTRICT wa2,
                           const double* HWY_RESTRICT wa3, std::size_t h) noexcept {
  const std::size_t ic = ido - i;
  Double2Vec cr2 = D4LoadH(d2, in, i - 1u + l1ido, h), ci2 = D4LoadH(d2, in, i + l1ido, h);
  ComplexMulConj(d2, cr2, ci2, hn::Set(d2, wa1[i - 2u]), hn::Set(d2, wa1[i - 1u]), cr2, ci2);
  Double2Vec cr3 = D4LoadH(d2, in, i - 1u + 2u * l1ido, h), ci3 = D4LoadH(d2, in, i + 2u * l1ido, h);
  ComplexMulConj(d2, cr3, ci3, hn::Set(d2, wa2[i - 2u]), hn::Set(d2, wa2[i - 1u]), cr3, ci3);
  Double2Vec cr4 = D4LoadH(d2, in, i - 1u + 3u * l1ido, h), ci4 = D4LoadH(d2, in, i + 3u * l1ido, h);
  ComplexMulConj(d2, cr4, ci4, hn::Set(d2, wa3[i - 2u]), hn::Set(d2, wa3[i - 1u]), cr4, ci4);
  const Double2Vec p0 = D4LoadH(d2, in, i - 1u, h), p1 = D4LoadH(d2, in, i, h);
  const Double2Vec tr1 = hn::Add(cr2, cr4), tr4 = hn::Sub(cr4, cr2);
  const Double2Vec tr2 = hn::Add(p0, cr3), tr3 = hn::Sub(p0, cr3);
  D4StoreH(hn::Add(tr1, tr2), d2, out, i - 1u, h);
  D4StoreH(hn::Sub(tr2, tr1), d2, out, ic - 1u + 3u * ido, h);
  const Double2Vec ti1 = hn::Add(ci2, ci4), ti4 = hn::Sub(ci2, ci4);
  D4StoreH(hn::Add(ti4, tr3), d2, out, i - 1u + 2u * ido, h);
  D4StoreH(hn::Sub(tr3, ti4), d2, out, ic - 1u + ido, h);
  const Double2Vec ti2 = hn::Add(p1, ci3), ti3 = hn::Sub(p1, ci3);
  D4StoreH(hn::Add(ti1, ti2), d2, out, i, h);
  D4StoreH(hn::Sub(ti1, ti2), d2, out, ic + 3u * ido, h);
  D4StoreH(hn::Add(tr4, ti3), d2, out, i + 2u * ido, h);
  D4StoreH(hn::Sub(tr4, ti3), d2, out, ic + ido, h);
}

template <typename D2 = Double2Tag>
HWY_NOINLINE void RadF4Double4(std::size_t ido, std::size_t l1,
                               const double* HWY_RESTRICT cc, double* HWY_RESTRICT ch,
                               const double* HWY_RESTRICT wa1, const double* HWY_RESTRICT wa2,
                               const double* HWY_RESTRICT wa3) noexcept {
  const D2 d2;
  const Double2Vec vminus_hsqt2 = hn::Set(d2, -detail::kSqrt1_2);
  const std::size_t l1ido = l1 * ido;
  for (std::size_t k = 0; k < l1ido; k += ido) {
    const Vec4D a0 = D4Load(d2, cc, k), a1 = D4Load(d2, cc, k + l1ido);
    const Vec4D a2 = D4Load(d2, cc, k + 2u * l1ido), a3 = D4Load(d2, cc, k + 3u * l1ido);
    const Vec4D tr1 = D4Add(a1, a3), tr2 = D4Add(a0, a2);
    D4Store(D4Sub(a0, a2), d2, ch, 4u * k + 2u * ido - 1u);
    D4Store(D4Sub(a3, a1), d2, ch, 4u * k + 2u * ido);
    D4Store(D4Add(tr1, tr2), d2, ch, 4u * k);
    D4Store(D4Sub(tr2, tr1), d2, ch, 4u * k + 4u * ido - 1u);
  }
  if (ido < 2u) return;
  if (ido != 2u) {
    for (std::size_t k = 0; k < l1ido; k += ido) {
      const double* HWY_RESTRICT in = cc + 4u * k;
      double* HWY_RESTRICT out = ch + 16u * k;
      for (std::size_t i = 2u; i < ido; i += 2u) {
        RadF4StepH(d2, in, out, ido, l1ido, i, wa1, wa2, wa3, 0u);
        RadF4StepH(d2, in, out, ido, l1ido, i, wa1, wa2, wa3, 2u);
      }
    }
    if ((ido & 1u) == 1u) return;
  }
  for (std::size_t k = 0; k < l1ido; k += ido) {
    const Vec4D a = D4Load(d2, cc, ido - 1u + k + l1ido);
    const Vec4D b = D4Load(d2, cc, ido - 1u + k + 3u * l1ido);
    const Vec4D c = D4Load(d2, cc, ido - 1u + k);
    const Vec4D dv = D4Load(d2, cc, ido - 1u + k + 2u * l1ido);
    const Vec4D ti1 = D4MulS(vminus_hsqt2, D4Add(a, b));
    const Vec4D tr1 = D4MulS(vminus_hsqt2, D4Sub(b, a));
    D4Store(D4Add(tr1, c), d2, ch, ido - 1u + 4u * k);
    D4Store(D4Sub(c, tr1), d2, ch, ido - 1u + 4u * k + 2u * ido);
    D4Store(D4Sub(ti1, dv), d2, ch, 4u * k + ido);
    D4Store(D4Add(ti1, dv), d2, ch, 4u * k + 3u * ido);
  }
}

HWY_INLINE void RadF5StepH(Double2Tag d2, const double* HWY_RESTRICT in, double* HWY_RESTRICT out,
                           std::size_t ido, std::size_t l1ido, std::size_t i,
                           const double* HWY_RESTRICT wa1, const double* HWY_RESTRICT wa2,
                           const double* HWY_RESTRICT wa3, const double* HWY_RESTRICT wa4,
                           Double2Vec vtr11, Double2Vec vti11, Double2Vec vtr12, Double2Vec vti12,
                           std::size_t h) noexcept {
  const std::size_t ic = ido + 2u - i;
  Double2Vec dr2, di2, dr3, di3, dr4, di4, dr5, di5;
  ComplexMulConj(d2, hn::Set(d2, wa1[i - 3u]), hn::Set(d2, wa1[i - 2u]),
                 D4LoadH(d2, in, l1ido + i - 2u, h), D4LoadH(d2, in, l1ido + i - 1u, h), dr2, di2);
  ComplexMulConj(d2, hn::Set(d2, wa2[i - 3u]), hn::Set(d2, wa2[i - 2u]),
                 D4LoadH(d2, in, 2u * l1ido + i - 2u, h), D4LoadH(d2, in, 2u * l1ido + i - 1u, h),
                 dr3, di3);
  ComplexMulConj(d2, hn::Set(d2, wa3[i - 3u]), hn::Set(d2, wa3[i - 2u]),
                 D4LoadH(d2, in, 3u * l1ido + i - 2u, h), D4LoadH(d2, in, 3u * l1ido + i - 1u, h),
                 dr4, di4);
  ComplexMulConj(d2, hn::Set(d2, wa4[i - 3u]), hn::Set(d2, wa4[i - 2u]),
                 D4LoadH(d2, in, 4u * l1ido + i - 2u, h), D4LoadH(d2, in, 4u * l1ido + i - 1u, h),
                 dr5, di5);
  const Double2Vec cr2 = hn::Add(dr2, dr5), ci5 = hn::Sub(dr5, dr2);
  const Double2Vec cr5 = hn::Sub(di2, di5), ci2 = hn::Add(di2, di5);
  const Double2Vec cr3 = hn::Add(dr3, dr4), ci4 = hn::Sub(dr4, dr3);
  const Double2Vec cr4 = hn::Sub(di3, di4), ci3 = hn::Add(di3, di4);
  const Double2Vec c1r = D4LoadH(d2, in, i - 2u, h), c1i = D4LoadH(d2, in, i - 1u, h);
  D4StoreH(hn::Add(c1r, hn::Add(cr2, cr3)), d2, out, i - 2u, h);
  D4StoreH(hn::Sub(c1i, hn::Add(ci2, ci3)), d2, out, i - 1u, h);
  const Double2Vec tr2 = hn::Add(c1r, hn::MulAdd(vtr11, cr2, hn::Mul(vtr12, cr3)));
  const Double2Vec ti2 = hn::Sub(c1i, hn::MulAdd(vtr11, ci2, hn::Mul(vtr12, ci3)));
  const Double2Vec tr3 = hn::Add(c1r, hn::MulAdd(vtr12, cr2, hn::Mul(vtr11, cr3)));
  const Double2Vec ti3 = hn::Sub(c1i, hn::MulAdd(vtr12, ci2, hn::Mul(vtr11, ci3)));
  const Double2Vec tr5 = hn::MulAdd(vti11, cr5, hn::Mul(vti12, cr4));
  const Double2Vec ti5 = hn::MulAdd(vti11, ci5, hn::Mul(vti12, ci4));
  const Double2Vec tr4 = hn::NegMulAdd(vti11, cr4, hn::Mul(vti12, cr5));
  const Double2Vec ti4 = hn::NegMulAdd(vti11, ci4, hn::Mul(vti12, ci5));
  D4StoreH(hn::Sub(tr2, tr5), d2, out, 2u * ido + i - 2u, h);
  D4StoreH(hn::Add(tr2, tr5), d2, out, ido + ic - 2u, h);
  D4StoreH(hn::Add(ti2, ti5), d2, out, 2u * ido + i - 1u, h);
  D4StoreH(hn::Sub(ti5, ti2), d2, out, ido + ic - 1u, h);
  D4StoreH(hn::Sub(tr3, tr4), d2, out, 4u * ido + i - 2u, h);
  D4StoreH(hn::Add(tr3, tr4), d2, out, 3u * ido + ic - 2u, h);
  D4StoreH(hn::Add(ti3, ti4), d2, out, 4u * ido + i - 1u, h);
  D4StoreH(hn::Sub(ti4, ti3), d2, out, 3u * ido + ic - 1u, h);
}

template <typename D2 = Double2Tag>
HWY_NOINLINE void RadF5Double4(std::size_t ido, std::size_t l1,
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
  auto cc_idx = [ido, l1](std::size_t a1, std::size_t a2, std::size_t a3) noexcept {
    return ((a3 - 1u) * l1 + (a2 - 1u)) * ido + (a1 - 1u);
  };
  auto ch_idx = [ido](std::size_t a1, std::size_t a2, std::size_t a3) noexcept {
    return ((a3 - 1u) * 5u + (a2 - 1u)) * ido + (a1 - 1u);
  };
  for (std::size_t k = 1u; k <= l1; ++k) {
    for (std::size_t h : {std::size_t{0}, std::size_t{2}}) {
      const Double2Vec c1 = D4LoadH(d2, cc, cc_idx(1u, k, 1u), h);
      const Double2Vec c2 = D4LoadH(d2, cc, cc_idx(1u, k, 2u), h);
      const Double2Vec c3 = D4LoadH(d2, cc, cc_idx(1u, k, 3u), h);
      const Double2Vec c4 = D4LoadH(d2, cc, cc_idx(1u, k, 4u), h);
      const Double2Vec c5 = D4LoadH(d2, cc, cc_idx(1u, k, 5u), h);
      const Double2Vec cr2 = hn::Add(c5, c2), ci5 = hn::Sub(c5, c2);
      const Double2Vec cr3 = hn::Add(c4, c3), ci4 = hn::Sub(c4, c3);
      D4StoreH(hn::Add(c1, hn::Add(cr2, cr3)), d2, ch, ch_idx(1u, 1u, k), h);
      D4StoreH(hn::Add(c1, hn::MulAdd(vtr11, cr2, hn::Mul(vtr12, cr3))), d2, ch,
               ch_idx(ido, 2u, k), h);
      D4StoreH(hn::MulAdd(vti11, ci5, hn::Mul(vti12, ci4)), d2, ch, ch_idx(1u, 3u, k), h);
      D4StoreH(hn::Add(c1, hn::MulAdd(vtr12, cr2, hn::Mul(vtr11, cr3))), d2, ch,
               ch_idx(ido, 4u, k), h);
      D4StoreH(hn::NegMulAdd(vti11, ci4, hn::Mul(vti12, ci5)), d2, ch, ch_idx(1u, 5u, k), h);
      // Compiler-only scheduling barrier prevents LLVM from interleaving the
      // h=2 loads across h=0 stores and spilling NEON V-registers.
      if (h == 0u) std::atomic_signal_fence(std::memory_order_seq_cst);
    }
  }
  if (ido == 1u) return;
  const bool even = ((ido & 1u) == 0u);
  const std::size_t l1ido = l1 * ido;
  for (std::size_t k = 1u; k <= l1; ++k) {
    const double* HWY_RESTRICT in = cc + 4u * (k - 1u) * ido;
    double* HWY_RESTRICT out = ch + 20u * (k - 1u) * ido;
    for (std::size_t i = 3u; i <= ido; i += 2u) {
      RadF5StepH(d2, in, out, ido, l1ido, i, wa1, wa2, wa3, wa4, vtr11, vti11, vtr12, vti12, 0u);
      std::atomic_signal_fence(std::memory_order_seq_cst);
      RadF5StepH(d2, in, out, ido, l1ido, i, wa1, wa2, wa3, wa4, vtr11, vti11, vtr12, vti12, 2u);
    }
    if (even) {
      for (std::size_t h : {std::size_t{0}, std::size_t{2}}) {
        const Double2Vec x0 = D4LoadH(d2, cc, cc_idx(ido, k, 1u), h);
        const Double2Vec x1 = D4LoadH(d2, cc, cc_idx(ido, k, 2u), h);
        const Double2Vec x2 = D4LoadH(d2, cc, cc_idx(ido, k, 3u), h);
        const Double2Vec x3 = D4LoadH(d2, cc, cc_idx(ido, k, 4u), h);
        const Double2Vec x4 = D4LoadH(d2, cc, cc_idx(ido, k, 5u), h);
        const Double2Vec a = hn::Sub(x4, x1), b = hn::Sub(x2, x3);
        const Double2Vec c = hn::Add(x1, x4), dv = hn::Add(x2, x3);
        D4StoreH(hn::Add(x0, hn::MulAdd(vtr12, a, hn::Mul(vtr11, b))), d2, ch,
                 ch_idx(ido, 1u, k), h);
        D4StoreH(hn::NegMulAdd(vti12, c, hn::Mul(vminus_ti11, dv)), d2, ch, ch_idx(1u, 2u, k), h);
        D4StoreH(hn::Add(x0, hn::MulAdd(vtr11, a, hn::Mul(vtr12, b))), d2, ch,
                 ch_idx(ido, 3u, k), h);
        D4StoreH(hn::NegMulAdd(vti11, c, hn::Mul(vti12, dv)), d2, ch, ch_idx(1u, 4u, k), h);
        D4StoreH(hn::Add(x0, hn::Add(a, b)), d2, ch, ch_idx(ido, 5u, k), h);
        if (h == 0u) std::atomic_signal_fence(std::memory_order_seq_cst);
      }
    }
  }
}

template <typename D2 = Double2Tag>
HWY_NOINLINE void RadF6Double4(std::size_t l1, const double* HWY_RESTRICT cc,
                               double* HWY_RESTRICT ch) noexcept {
  const D2 d2;
  const Double2Vec vtaur = hn::Set(d2, -0.5);
  const Double2Vec vtaui = hn::Set(d2, 0.86602540378443864676);
  for (std::size_t k = 0; k < l1; ++k) {
    const Vec4D x0 = D4Load(d2, cc, k), x1 = D4Load(d2, cc, k + l1);
    const Vec4D x2 = D4Load(d2, cc, k + 2u * l1), x3 = D4Load(d2, cc, k + 3u * l1);
    const Vec4D x4 = D4Load(d2, cc, k + 4u * l1), x5 = D4Load(d2, cc, k + 5u * l1);
    const Vec4D u0 = D4Add(x0, x3), u1 = D4Add(x2, x5), u2 = D4Add(x4, x1);
    const Vec4D v0 = D4Sub(x0, x3), v1 = D4Sub(x2, x5), v2 = D4Sub(x4, x1);
    const Vec4D su = D4Add(u1, u2), sv = D4Add(v1, v2);
    const std::size_t base = 6u * k;
    D4Store(D4Add(u0, su), d2, ch, base + 0u);
    D4Store(D4MulAddS(vtaur, sv, v0), d2, ch, base + 1u);
    D4Store(D4MulS(vtaui, D4Sub(v2, v1)), d2, ch, base + 2u);
    D4Store(D4MulAddS(vtaur, su, u0), d2, ch, base + 3u);
    D4Store(D4MulS(vtaui, D4Sub(u1, u2)), d2, ch, base + 4u);
    D4Store(D4Add(v0, sv), d2, ch, base + 5u);
  }
}

template <typename D2 = Double2Tag>
HWY_NOINLINE void RadF8Double4(std::size_t l1, const double* HWY_RESTRICT cc,
                               double* HWY_RESTRICT ch) noexcept {
  const D2 d2;
  const Double2Vec vminus_hsqt2 = hn::Set(d2, -detail::kSqrt1_2);
  for (std::size_t k = 0; k < l1; ++k) {
    for (std::size_t h : {std::size_t{0}, std::size_t{2}}) {
      const Double2Vec x0 = D4LoadH(d2, cc, k, h), x1 = D4LoadH(d2, cc, k + l1, h);
      const Double2Vec x2 = D4LoadH(d2, cc, k + 2u * l1, h), x3 = D4LoadH(d2, cc, k + 3u * l1, h);
      const Double2Vec x4 = D4LoadH(d2, cc, k + 4u * l1, h), x5 = D4LoadH(d2, cc, k + 5u * l1, h);
      const Double2Vec x6 = D4LoadH(d2, cc, k + 6u * l1, h), x7 = D4LoadH(d2, cc, k + 7u * l1, h);
      const Double2Vec a0 = hn::Add(x0, x4), a1 = hn::Add(x1, x5);
      const Double2Vec a2 = hn::Add(x2, x6), a3 = hn::Add(x3, x7);
      const Double2Vec b0 = hn::Sub(x0, x4), b1 = hn::Sub(x1, x5);
      const Double2Vec b2 = hn::Sub(x2, x6), b3 = hn::Sub(x3, x7);
      const Double2Vec s02 = hn::Add(a0, a2), s13 = hn::Add(a1, a3);
      const Double2Vec t1 = hn::Mul(vminus_hsqt2, hn::Sub(b3, b1));
      const Double2Vec t2 = hn::Mul(vminus_hsqt2, hn::Add(b1, b3));
      const std::size_t base = 8u * k;
      D4StoreH(hn::Add(s02, s13), d2, ch, base + 0u, h);
      D4StoreH(hn::Add(b0, t1), d2, ch, base + 1u, h);
      D4StoreH(hn::Sub(t2, b2), d2, ch, base + 2u, h);
      D4StoreH(hn::Sub(a0, a2), d2, ch, base + 3u, h);
      D4StoreH(hn::Sub(a3, a1), d2, ch, base + 4u, h);
      D4StoreH(hn::Sub(b0, t1), d2, ch, base + 5u, h);
      D4StoreH(hn::Add(b2, t2), d2, ch, base + 6u, h);
      D4StoreH(hn::Sub(s02, s13), d2, ch, base + 7u, h);
    }
  }
}


#endif  // HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_KERNELS_DOUBLE4_REAL_FWD_INL_HPP_
