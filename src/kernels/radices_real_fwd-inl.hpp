// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Based on FFTPACKv4 by Paul N. Swarztrauber (NCAR, 1985).
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Direct port of marton78/pffft real forward passes (radf2/3/4/5/6/8).

#if defined(HWYMYPFFFT_KERNELS_RADICES_REAL_FWD_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYMYPFFFT_KERNELS_RADICES_REAL_FWD_INL_HPP_
#undef HWYMYPFFFT_KERNELS_RADICES_REAL_FWD_INL_HPP_
#else
#define HWYMYPFFFT_KERNELS_RADICES_REAL_FWD_INL_HPP_
#endif

#include <cstddef>

#include "src/kernels/simd_ops-inl.hpp"
#include "src/plan_setup.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void RadF2(D d,
                        std::size_t ido,
                        std::size_t l1,
                        const T* HWY_RESTRICT cc,
                        T* HWY_RESTRICT ch,
                        const T* HWY_RESTRICT wa1) noexcept {
  const std::size_t l1ido = l1 * ido;
  for (std::size_t k = 0; k < l1ido; k += ido) {
    const auto a = VLoad(d, cc, k);
    const auto b = VLoad(d, cc, k + l1ido);
    VStore(hn::Add(a, b), d, ch, 2u * k);
    VStore(hn::Sub(a, b), d, ch, 2u * (k + ido) - 1u);
  }
  if (ido < 2u) return;
  if (ido != 2u) {
    for (std::size_t k = 0; k < l1ido; k += ido) {
      for (std::size_t i = 2u; i < ido; i += 2u) {
        auto tr2 = VLoad(d, cc, i - 1u + k + l1ido);
        auto ti2 = VLoad(d, cc, i + k + l1ido);
        const auto br = VLoad(d, cc, i - 1u + k);
        const auto bi = VLoad(d, cc, i + k);
        ComplexMulConj(d, tr2, ti2, hn::Set(d, wa1[i - 2u]), hn::Set(d, wa1[i - 1u]), tr2, ti2);
        VStore(hn::Add(bi, ti2), d, ch, i + 2u * k);
        VStore(hn::Sub(ti2, bi), d, ch, 2u * (k + ido) - i);
        VStore(hn::Add(br, tr2), d, ch, i - 1u + 2u * k);
        VStore(hn::Sub(br, tr2), d, ch, 2u * (k + ido) - i - 1u);
      }
    }
    if ((ido & 1u) == 1u) return;
  }
  for (std::size_t k = 0; k < l1ido; k += ido) {
    VStore(hn::Neg(VLoad(d, cc, ido - 1u + k + l1ido)), d, ch, 2u * k + ido);
    VStore(VLoad(d, cc, k + ido - 1u), d, ch, 2u * k + ido - 1u);
  }
}

template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void RadF3(D d,
                        std::size_t ido,
                        std::size_t l1,
                        const T* HWY_RESTRICT cc,
                        T* HWY_RESTRICT ch,
                        const T* HWY_RESTRICT wa1,
                        const T* HWY_RESTRICT wa2) noexcept {
  const auto vtaur = hn::Set(d, static_cast<T>(-0.5));
  const auto vtaui = hn::Set(d, static_cast<T>(0.86602540378443864676));
  const auto vminus_taui = hn::Set(d, static_cast<T>(-0.86602540378443864676));

  for (std::size_t k = 0; k < l1; ++k) {
    const auto c0 = VLoad(d, cc, k * ido);
    const auto c1 = VLoad(d, cc, (k + l1) * ido);
    const auto c2 = VLoad(d, cc, (k + 2u * l1) * ido);
    const auto cr2 = hn::Add(c1, c2);
    VStore(hn::Add(c0, cr2), d, ch, 3u * k * ido);
    VStore(hn::Mul(vtaui, hn::Sub(c2, c1)), d, ch, (3u * k + 2u) * ido);
    VStore(hn::MulAdd(vtaur, cr2, c0), d, ch, ido - 1u + (3u * k + 1u) * ido);
  }
  if (ido == 1u) return;

  const bool even = ((ido & 1u) == 0u);
  for (std::size_t k = 0; k < l1; ++k) {
    for (std::size_t i = 2u; i < ido; i += 2u) {
      const std::size_t ic = ido - i;
      auto dr2 = VLoad(d, cc, i - 1u + (k + l1) * ido);
      auto di2 = VLoad(d, cc, i + (k + l1) * ido);
      ComplexMulConj(d, dr2, di2, hn::Set(d, wa1[i - 2u]), hn::Set(d, wa1[i - 1u]), dr2, di2);

      auto dr3 = VLoad(d, cc, i - 1u + (k + 2u * l1) * ido);
      auto di3 = VLoad(d, cc, i + (k + 2u * l1) * ido);
      ComplexMulConj(d, dr3, di3, hn::Set(d, wa2[i - 2u]), hn::Set(d, wa2[i - 1u]), dr3, di3);

      const auto c0r = VLoad(d, cc, i - 1u + k * ido);
      const auto c0i = VLoad(d, cc, i + k * ido);
      const auto cr2 = hn::Add(dr2, dr3);
      const auto ci2 = hn::Add(di2, di3);
      VStore(hn::Add(c0r, cr2), d, ch, i - 1u + 3u * k * ido);
      VStore(hn::Add(c0i, ci2), d, ch, i + 3u * k * ido);

      const auto tr2 = hn::MulAdd(vtaur, cr2, c0r);
      const auto ti2 = hn::MulAdd(vtaur, ci2, c0i);
      const auto tr3 = hn::Mul(vtaui, hn::Sub(di2, di3));
      const auto ti3 = hn::Mul(vtaui, hn::Sub(dr3, dr2));
      VStore(hn::Add(tr2, tr3), d, ch, i - 1u + (3u * k + 2u) * ido);
      VStore(hn::Sub(tr2, tr3), d, ch, ic - 1u + (3u * k + 1u) * ido);
      VStore(hn::Add(ti2, ti3), d, ch, i + (3u * k + 2u) * ido);
      VStore(hn::Sub(ti3, ti2), d, ch, ic + (3u * k + 1u) * ido);
    }
    if (even) {
      const auto x0 = VLoad(d, cc, ido - 1u + k * ido);
      const auto x1 = VLoad(d, cc, ido - 1u + (k + l1) * ido);
      const auto x2 = VLoad(d, cc, ido - 1u + (k + 2u * l1) * ido);
      const auto diff = hn::Sub(x2, x1);
      VStore(hn::MulAdd(vtaur, diff, x0), d, ch, ido - 1u + 3u * k * ido);
      VStore(hn::Mul(vminus_taui, hn::Add(x1, x2)), d, ch, (3u * k + 1u) * ido);
      VStore(hn::Add(x0, diff), d, ch, ido - 1u + (3u * k + 2u) * ido);
    }
  }
}

template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void RadF4(D d,
                        std::size_t ido,
                        std::size_t l1,
                        const T* HWY_RESTRICT cc,
                        T* HWY_RESTRICT ch,
                        const T* HWY_RESTRICT wa1,
                        const T* HWY_RESTRICT wa2,
                        const T* HWY_RESTRICT wa3) noexcept {
  const auto vminus_hsqt2 = hn::Set(d, static_cast<T>(-detail::kSqrt1_2));
  const std::size_t l1ido = l1 * ido;

  for (std::size_t k = 0; k < l1ido; k += ido) {
    const auto a0 = VLoad(d, cc, k);
    const auto a1 = VLoad(d, cc, k + l1ido);
    const auto a2 = VLoad(d, cc, k + 2u * l1ido);
    const auto a3 = VLoad(d, cc, k + 3u * l1ido);
    const auto tr1 = hn::Add(a1, a3);
    const auto tr2 = hn::Add(a0, a2);
    VStore(hn::Sub(a0, a2), d, ch, 4u * k + 2u * ido - 1u);
    VStore(hn::Sub(a3, a1), d, ch, 4u * k + 2u * ido);
    VStore(hn::Add(tr1, tr2), d, ch, 4u * k);
    VStore(hn::Sub(tr2, tr1), d, ch, 4u * k + 4u * ido - 1u);
  }
  if (ido < 2u) return;

  if (ido != 2u) {
    for (std::size_t k = 0; k < l1ido; k += ido) {
      for (std::size_t i = 2u; i < ido; i += 2u) {
        const std::size_t ic = ido - i;
        const std::size_t pc = k + i - 1u;

        auto cr2 = VLoad(d, cc, pc + l1ido);
        auto ci2 = VLoad(d, cc, pc + l1ido + 1u);
        ComplexMulConj(d, cr2, ci2, hn::Set(d, wa1[i - 2u]), hn::Set(d, wa1[i - 1u]), cr2, ci2);

        auto cr3 = VLoad(d, cc, pc + 2u * l1ido);
        auto ci3 = VLoad(d, cc, pc + 2u * l1ido + 1u);
        ComplexMulConj(d, cr3, ci3, hn::Set(d, wa2[i - 2u]), hn::Set(d, wa2[i - 1u]), cr3, ci3);

        auto cr4 = VLoad(d, cc, pc + 3u * l1ido);
        auto ci4 = VLoad(d, cc, pc + 3u * l1ido + 1u);
        ComplexMulConj(d, cr4, ci4, hn::Set(d, wa3[i - 2u]), hn::Set(d, wa3[i - 1u]), cr4, ci4);

        const auto p0 = VLoad(d, cc, pc);
        const auto p1 = VLoad(d, cc, pc + 1u);

        const auto tr1 = hn::Add(cr2, cr4);
        const auto tr4 = hn::Sub(cr4, cr2);
        const auto tr2 = hn::Add(p0, cr3);
        const auto tr3 = hn::Sub(p0, cr3);
        VStore(hn::Add(tr1, tr2), d, ch, i - 1u + 4u * k);
        VStore(hn::Sub(tr2, tr1), d, ch, ic - 1u + 4u * k + 3u * ido);

        const auto ti1 = hn::Add(ci2, ci4);
        const auto ti4 = hn::Sub(ci2, ci4);
        VStore(hn::Add(ti4, tr3), d, ch, i - 1u + 4u * k + 2u * ido);
        VStore(hn::Sub(tr3, ti4), d, ch, ic - 1u + 4u * k + ido);

        const auto ti2 = hn::Add(p1, ci3);
        const auto ti3 = hn::Sub(p1, ci3);
        VStore(hn::Add(ti1, ti2), d, ch, i + 4u * k);
        VStore(hn::Sub(ti1, ti2), d, ch, ic + 4u * k + 3u * ido);
        VStore(hn::Add(tr4, ti3), d, ch, i + 4u * k + 2u * ido);
        VStore(hn::Sub(tr4, ti3), d, ch, ic + 4u * k + ido);
      }
    }
    if ((ido & 1u) == 1u) return;
  }

  for (std::size_t k = 0; k < l1ido; k += ido) {
    const auto a = VLoad(d, cc, ido - 1u + k + l1ido);
    const auto b = VLoad(d, cc, ido - 1u + k + 3u * l1ido);
    const auto c = VLoad(d, cc, ido - 1u + k);
    const auto dv = VLoad(d, cc, ido - 1u + k + 2u * l1ido);
    const auto ti1 = hn::Mul(vminus_hsqt2, hn::Add(a, b));
    const auto tr1 = hn::Mul(vminus_hsqt2, hn::Sub(b, a));
    VStore(hn::Add(tr1, c), d, ch, ido - 1u + 4u * k);
    VStore(hn::Sub(c, tr1), d, ch, ido - 1u + 4u * k + 2u * ido);
    VStore(hn::Sub(ti1, dv), d, ch, 4u * k + ido);
    VStore(hn::Add(ti1, dv), d, ch, 4u * k + 3u * ido);
  }
}

template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void RadF5(D d,
                        std::size_t ido,
                        std::size_t l1,
                        const T* HWY_RESTRICT cc,
                        T* HWY_RESTRICT ch,
                        const T* HWY_RESTRICT wa1,
                        const T* HWY_RESTRICT wa2,
                        const T* HWY_RESTRICT wa3,
                        const T* HWY_RESTRICT wa4) noexcept {
  const auto vtr11 = hn::Set(d, static_cast<T>(0.30901699437494742410));
  const auto vti11 = hn::Set(d, static_cast<T>(0.95105651629515357212));
  const auto vtr12 = hn::Set(d, static_cast<T>(-0.80901699437494742410));
  const auto vti12 = hn::Set(d, static_cast<T>(0.58778525229247312917));
  const auto vminus_ti11 = hn::Set(d, static_cast<T>(-0.95105651629515357212));

  // Zero-based index helpers (avoiding FFTPACK's negative pointer offset UB).
  auto cc_idx = [ido, l1](std::size_t a1, std::size_t a2, std::size_t a3) noexcept {
    return ((a3 - 1u) * l1 + (a2 - 1u)) * ido + (a1 - 1u);
  };
  auto ch_idx = [ido](std::size_t a1, std::size_t a2, std::size_t a3) noexcept {
    return ((a3 - 1u) * 5u + (a2 - 1u)) * ido + (a1 - 1u);
  };

  for (std::size_t k = 1u; k <= l1; ++k) {
    const auto c1 = VLoad(d, cc, cc_idx(1u, k, 1u));
    const auto c2 = VLoad(d, cc, cc_idx(1u, k, 2u));
    const auto c3 = VLoad(d, cc, cc_idx(1u, k, 3u));
    const auto c4 = VLoad(d, cc, cc_idx(1u, k, 4u));
    const auto c5 = VLoad(d, cc, cc_idx(1u, k, 5u));
    const auto cr2 = hn::Add(c5, c2);
    const auto ci5 = hn::Sub(c5, c2);
    const auto cr3 = hn::Add(c4, c3);
    const auto ci4 = hn::Sub(c4, c3);
    VStore(hn::Add(c1, hn::Add(cr2, cr3)), d, ch, ch_idx(1u, 1u, k));
    VStore(hn::Add(c1, hn::MulAdd(vtr11, cr2, hn::Mul(vtr12, cr3))), d, ch, ch_idx(ido, 2u, k));
    VStore(hn::MulAdd(vti11, ci5, hn::Mul(vti12, ci4)), d, ch, ch_idx(1u, 3u, k));
    VStore(hn::Add(c1, hn::MulAdd(vtr12, cr2, hn::Mul(vtr11, cr3))), d, ch, ch_idx(ido, 4u, k));
    VStore(hn::NegMulAdd(vti11, ci4, hn::Mul(vti12, ci5)), d, ch, ch_idx(1u, 5u, k));
  }
  if (ido == 1u) return;

  const bool even = ((ido & 1u) == 0u);
  const std::size_t idp2 = ido + 2u;
  for (std::size_t k = 1u; k <= l1; ++k) {
    for (std::size_t i = 3u; i <= ido; i += 2u) {
      const std::size_t ic = idp2 - i;
      hn::VFromD<D> dr2, di2, dr3, di3, dr4, di4, dr5, di5;
      ComplexMulConj(d, hn::Set(d, wa1[i - 3u]), hn::Set(d, wa1[i - 2u]),
                     VLoad(d, cc, cc_idx(i - 1u, k, 2u)), VLoad(d, cc, cc_idx(i, k, 2u)),
                     dr2, di2);
      ComplexMulConj(d, hn::Set(d, wa2[i - 3u]), hn::Set(d, wa2[i - 2u]),
                     VLoad(d, cc, cc_idx(i - 1u, k, 3u)), VLoad(d, cc, cc_idx(i, k, 3u)),
                     dr3, di3);
      ComplexMulConj(d, hn::Set(d, wa3[i - 3u]), hn::Set(d, wa3[i - 2u]),
                     VLoad(d, cc, cc_idx(i - 1u, k, 4u)), VLoad(d, cc, cc_idx(i, k, 4u)),
                     dr4, di4);
      ComplexMulConj(d, hn::Set(d, wa4[i - 3u]), hn::Set(d, wa4[i - 2u]),
                     VLoad(d, cc, cc_idx(i - 1u, k, 5u)), VLoad(d, cc, cc_idx(i, k, 5u)),
                     dr5, di5);

      const auto cr2 = hn::Add(dr2, dr5);
      const auto ci5 = hn::Sub(dr5, dr2);
      const auto cr5 = hn::Sub(di2, di5);
      const auto ci2 = hn::Add(di2, di5);
      const auto cr3 = hn::Add(dr3, dr4);
      const auto ci4 = hn::Sub(dr4, dr3);
      const auto cr4 = hn::Sub(di3, di4);
      const auto ci3 = hn::Add(di3, di4);

      const auto c1r = VLoad(d, cc, cc_idx(i - 1u, k, 1u));
      const auto c1i = VLoad(d, cc, cc_idx(i, k, 1u));
      VStore(hn::Add(c1r, hn::Add(cr2, cr3)), d, ch, ch_idx(i - 1u, 1u, k));
      VStore(hn::Sub(c1i, hn::Add(ci2, ci3)), d, ch, ch_idx(i, 1u, k));

      const auto tr2 = hn::Add(c1r, hn::MulAdd(vtr11, cr2, hn::Mul(vtr12, cr3)));
      const auto ti2 = hn::Sub(c1i, hn::MulAdd(vtr11, ci2, hn::Mul(vtr12, ci3)));
      const auto tr3 = hn::Add(c1r, hn::MulAdd(vtr12, cr2, hn::Mul(vtr11, cr3)));
      const auto ti3 = hn::Sub(c1i, hn::MulAdd(vtr12, ci2, hn::Mul(vtr11, ci3)));
      const auto tr5 = hn::MulAdd(vti11, cr5, hn::Mul(vti12, cr4));
      const auto ti5 = hn::MulAdd(vti11, ci5, hn::Mul(vti12, ci4));
      const auto tr4 = hn::NegMulAdd(vti11, cr4, hn::Mul(vti12, cr5));
      const auto ti4 = hn::NegMulAdd(vti11, ci4, hn::Mul(vti12, ci5));

      VStore(hn::Sub(tr2, tr5), d, ch, ch_idx(i - 1u, 3u, k));
      VStore(hn::Add(tr2, tr5), d, ch, ch_idx(ic - 1u, 2u, k));
      VStore(hn::Add(ti2, ti5), d, ch, ch_idx(i, 3u, k));
      VStore(hn::Sub(ti5, ti2), d, ch, ch_idx(ic, 2u, k));
      VStore(hn::Sub(tr3, tr4), d, ch, ch_idx(i - 1u, 5u, k));
      VStore(hn::Add(tr3, tr4), d, ch, ch_idx(ic - 1u, 4u, k));
      VStore(hn::Add(ti3, ti4), d, ch, ch_idx(i, 5u, k));
      VStore(hn::Sub(ti4, ti3), d, ch, ch_idx(ic, 4u, k));
    }
    if (even) {
      const auto x0 = VLoad(d, cc, cc_idx(ido, k, 1u));
      const auto x1 = VLoad(d, cc, cc_idx(ido, k, 2u));
      const auto x2 = VLoad(d, cc, cc_idx(ido, k, 3u));
      const auto x3 = VLoad(d, cc, cc_idx(ido, k, 4u));
      const auto x4 = VLoad(d, cc, cc_idx(ido, k, 5u));
      const auto a = hn::Sub(x4, x1);
      const auto b = hn::Sub(x2, x3);
      const auto c = hn::Add(x1, x4);
      const auto dv = hn::Add(x2, x3);
      VStore(hn::Add(x0, hn::MulAdd(vtr12, a, hn::Mul(vtr11, b))), d, ch, ch_idx(ido, 1u, k));
      VStore(hn::NegMulAdd(vti12, c, hn::Mul(vminus_ti11, dv)), d, ch, ch_idx(1u, 2u, k));
      VStore(hn::Add(x0, hn::MulAdd(vtr11, a, hn::Mul(vtr12, b))), d, ch, ch_idx(ido, 3u, k));
      VStore(hn::NegMulAdd(vti11, c, hn::Mul(vti12, dv)), d, ch, ch_idx(1u, 4u, k));
      VStore(hn::Add(x0, hn::Add(a, b)), d, ch, ch_idx(ido, 5u, k));
    }
  }
}

template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void RadF6(D d,
                        std::size_t l1,
                        const T* HWY_RESTRICT cc,
                        T* HWY_RESTRICT ch) noexcept {
  const auto vtaur = hn::Set(d, static_cast<T>(-0.5));
  const auto vtaui = hn::Set(d, static_cast<T>(0.86602540378443864676));
  for (std::size_t k = 0; k < l1; ++k) {
    const auto x0 = VLoad(d, cc, k);
    const auto x1 = VLoad(d, cc, k + l1);
    const auto x2 = VLoad(d, cc, k + 2u * l1);
    const auto x3 = VLoad(d, cc, k + 3u * l1);
    const auto x4 = VLoad(d, cc, k + 4u * l1);
    const auto x5 = VLoad(d, cc, k + 5u * l1);

    const auto u0 = hn::Add(x0, x3), u1 = hn::Add(x2, x5), u2 = hn::Add(x4, x1);
    const auto v0 = hn::Sub(x0, x3), v1 = hn::Sub(x2, x5), v2 = hn::Sub(x4, x1);
    const auto su = hn::Add(u1, u2), sv = hn::Add(v1, v2);
    const std::size_t base = 6u * k;
    VStore(hn::Add(u0, su), d, ch, base + 0u);
    VStore(hn::MulAdd(vtaur, sv, v0), d, ch, base + 1u);
    VStore(hn::Mul(vtaui, hn::Sub(v2, v1)), d, ch, base + 2u);
    VStore(hn::MulAdd(vtaur, su, u0), d, ch, base + 3u);
    VStore(hn::Mul(vtaui, hn::Sub(u1, u2)), d, ch, base + 4u);
    VStore(hn::Add(v0, sv), d, ch, base + 5u);
  }
}

template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void RadF8(D d,
                        std::size_t l1,
                        const T* HWY_RESTRICT cc,
                        T* HWY_RESTRICT ch) noexcept {
  const auto vminus_hsqt2 = hn::Set(d, static_cast<T>(-detail::kSqrt1_2));
  for (std::size_t k = 0; k < l1; ++k) {
    const auto x0 = VLoad(d, cc, k);
    const auto x1 = VLoad(d, cc, k + l1);
    const auto x2 = VLoad(d, cc, k + 2u * l1);
    const auto x3 = VLoad(d, cc, k + 3u * l1);
    const auto x4 = VLoad(d, cc, k + 4u * l1);
    const auto x5 = VLoad(d, cc, k + 5u * l1);
    const auto x6 = VLoad(d, cc, k + 6u * l1);
    const auto x7 = VLoad(d, cc, k + 7u * l1);

    const auto a0 = hn::Add(x0, x4), a1 = hn::Add(x1, x5);
    const auto a2 = hn::Add(x2, x6), a3 = hn::Add(x3, x7);
    const auto b0 = hn::Sub(x0, x4), b1 = hn::Sub(x1, x5);
    const auto b2 = hn::Sub(x2, x6), b3 = hn::Sub(x3, x7);
    const auto s02 = hn::Add(a0, a2), s13 = hn::Add(a1, a3);
    const auto t1 = hn::Mul(vminus_hsqt2, hn::Sub(b3, b1));
    const auto t2 = hn::Mul(vminus_hsqt2, hn::Add(b1, b3));

    const std::size_t base = 8u * k;
    VStore(hn::Add(s02, s13), d, ch, base + 0u);
    VStore(hn::Add(b0, t1), d, ch, base + 1u);
    VStore(hn::Sub(t2, b2), d, ch, base + 2u);
    VStore(hn::Sub(a0, a2), d, ch, base + 3u);
    VStore(hn::Sub(a3, a1), d, ch, base + 4u);
    VStore(hn::Sub(b0, t1), d, ch, base + 5u);
    VStore(hn::Add(b2, t2), d, ch, base + 6u);
    VStore(hn::Sub(s02, s13), d, ch, base + 7u);
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_KERNELS_RADICES_REAL_FWD_INL_HPP_
