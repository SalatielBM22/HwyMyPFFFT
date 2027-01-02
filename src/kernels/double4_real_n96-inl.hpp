// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Based on FFTPACKv4 by Paul N. Swarztrauber (NCAR, 1985).
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Isolated N = 96 real double transform prototype over Double4Pair (logical
// 4-lane vector: 2 x CappedTag<double, 2>, n_sub = 24 -> [Rad4, Rad6] passes).
// Dispatched only on AArch64 NEON; templated so non-NEON targets emit zero code
// in libhwymypffft.a while test_widths can validate bit accuracy on any host.

#if defined(HWYMYPFFFT_KERNELS_DOUBLE4_REAL_N96_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYMYPFFFT_KERNELS_DOUBLE4_REAL_N96_INL_HPP_
#undef HWYMYPFFFT_KERNELS_DOUBLE4_REAL_N96_INL_HPP_
#else
#define HWYMYPFFFT_KERNELS_DOUBLE4_REAL_N96_INL_HPP_
#endif

#include <cstddef>
#include <cstring>

#include "hwymypffft/error.hpp"
#include "hwymypffft/plan.hpp"
#include "src/kernels/double4_pair-inl.hpp"
#include "src/kernels/finalize_real-inl.hpp"
#include "src/plan_setup.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

#if HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE

template <typename D2 = Double2Tag>
HWY_NOINLINE void RadF6Double4(std::size_t l1,
                               const double* HWY_RESTRICT cc,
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
HWY_NOINLINE void RadF4Double4(std::size_t ido,
                               std::size_t l1,
                               const double* HWY_RESTRICT cc,
                               double* HWY_RESTRICT ch,
                               const double* HWY_RESTRICT wa1,
                               const double* HWY_RESTRICT wa2,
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
        const std::size_t ic = ido - i;
        Vec4D cr2 = D4Load(d2, in, i - 1u + l1ido), ci2 = D4Load(d2, in, i + l1ido);
        D4ComplexMulConjS(d2, cr2, ci2, hn::Set(d2, wa1[i - 2u]), hn::Set(d2, wa1[i - 1u]),
                          cr2, ci2);
        Vec4D cr3 = D4Load(d2, in, i - 1u + 2u * l1ido), ci3 = D4Load(d2, in, i + 2u * l1ido);
        D4ComplexMulConjS(d2, cr3, ci3, hn::Set(d2, wa2[i - 2u]), hn::Set(d2, wa2[i - 1u]),
                          cr3, ci3);
        Vec4D cr4 = D4Load(d2, in, i - 1u + 3u * l1ido), ci4 = D4Load(d2, in, i + 3u * l1ido);
        D4ComplexMulConjS(d2, cr4, ci4, hn::Set(d2, wa3[i - 2u]), hn::Set(d2, wa3[i - 1u]),
                          cr4, ci4);
        const Vec4D p0 = D4Load(d2, in, i - 1u), p1 = D4Load(d2, in, i);
        const Vec4D tr1 = D4Add(cr2, cr4), tr4 = D4Sub(cr4, cr2);
        const Vec4D tr2 = D4Add(p0, cr3), tr3 = D4Sub(p0, cr3);
        D4Store(D4Add(tr1, tr2), d2, out, i - 1u);
        D4Store(D4Sub(tr2, tr1), d2, out, ic - 1u + 3u * ido);
        const Vec4D ti1 = D4Add(ci2, ci4), ti4 = D4Sub(ci2, ci4);
        D4Store(D4Add(ti4, tr3), d2, out, i - 1u + 2u * ido);
        D4Store(D4Sub(tr3, ti4), d2, out, ic - 1u + ido);
        const Vec4D ti2 = D4Add(p1, ci3), ti3 = D4Sub(p1, ci3);
        D4Store(D4Add(ti1, ti2), d2, out, i);
        D4Store(D4Sub(ti1, ti2), d2, out, ic + 3u * ido);
        D4Store(D4Add(tr4, ti3), d2, out, i + 2u * ido);
        D4Store(D4Sub(tr4, ti3), d2, out, ic + ido);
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

template <typename D2 = Double2Tag>
HWY_NOINLINE void RadB4Double4(std::size_t ido,
                               std::size_t l1,
                               const double* HWY_RESTRICT cc,
                               double* HWY_RESTRICT ch,
                               const double* HWY_RESTRICT wa1,
                               const double* HWY_RESTRICT wa2,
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
        const Vec4D p_i0 = D4Load(d2, cc, base + i - 1u), p_i1 = D4Load(d2, cc, base + i);
        const Vec4D p_4i0 = D4Load(d2, cc, base + 4u * ido - i - 1u);
        const Vec4D p_4i1 = D4Load(d2, cc, base + 4u * ido - i);
        const Vec4D p_2pi0 = D4Load(d2, cc, base + 2u * ido + i - 1u);
        const Vec4D p_2pi1 = D4Load(d2, cc, base + 2u * ido + i);
        const Vec4D p_2mi0 = D4Load(d2, cc, base + 2u * ido - i - 1u);
        const Vec4D p_2mi1 = D4Load(d2, cc, base + 2u * ido - i);

        const Vec4D tr1 = D4Sub(p_i0, p_4i0), tr2 = D4Add(p_i0, p_4i0);
        const Vec4D ti4 = D4Sub(p_2pi0, p_2mi0), tr3 = D4Add(p_2pi0, p_2mi0);
        D4Store(D4Add(tr2, tr3), d2, ch, k + i - 1u);
        Vec4D cr3 = D4Sub(tr2, tr3);

        const Vec4D ti3 = D4Sub(p_2pi1, p_2mi1), tr4 = D4Add(p_2pi1, p_2mi1);
        Vec4D cr2 = D4Sub(tr1, tr4), cr4 = D4Add(tr1, tr4);
        const Vec4D ti1 = D4Add(p_i1, p_4i1), ti2 = D4Sub(p_i1, p_4i1);
        D4Store(D4Add(ti2, ti3), d2, ch, k + i);
        Vec4D ci3 = D4Sub(ti2, ti3), ci2 = D4Add(ti1, ti4), ci4 = D4Sub(ti1, ti4);

        D4ComplexMulS(d2, cr2, ci2, hn::Set(d2, wa1[i - 2u]), hn::Set(d2, wa1[i - 1u]), cr2, ci2);
        D4Store(cr2, d2, ch, k + i - 1u + l1ido);
        D4Store(ci2, d2, ch, k + i + l1ido);
        D4ComplexMulS(d2, cr3, ci3, hn::Set(d2, wa2[i - 2u]), hn::Set(d2, wa2[i - 1u]), cr3, ci3);
        D4Store(cr3, d2, ch, k + i - 1u + 2u * l1ido);
        D4Store(ci3, d2, ch, k + i + 2u * l1ido);
        D4ComplexMulS(d2, cr4, ci4, hn::Set(d2, wa3[i - 2u]), hn::Set(d2, wa3[i - 1u]), cr4, ci4);
        D4Store(cr4, d2, ch, k + i - 1u + 3u * l1ido);
        D4Store(ci4, d2, ch, k + i + 3u * l1ido);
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

template <typename D2 = Double2Tag>
HWY_NOINLINE void RadB6Double4(std::size_t l1,
                               const double* HWY_RESTRICT cc,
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

HWY_INLINE void RealFinalizeHalfD2(Double2Tag d2, Double2Vec r0, Double2Vec r1, Double2Vec r2,
                                   Double2Vec r3, Double2Vec i0, Double2Vec i1, Double2Vec i2,
                                   Double2Vec i3, const double* HWY_RESTRICT eb_ptr,
                                   double* HWY_RESTRICT out_block, std::size_t lane_off) noexcept {
  ComplexMul(d2, r1, i1, hn::LoadU(d2, eb_ptr + 0u + lane_off),
             hn::LoadU(d2, eb_ptr + 4u + lane_off), r1, i1);
  ComplexMul(d2, r2, i2, hn::LoadU(d2, eb_ptr + 8u + lane_off),
             hn::LoadU(d2, eb_ptr + 12u + lane_off), r2, i2);
  ComplexMul(d2, r3, i3, hn::LoadU(d2, eb_ptr + 16u + lane_off),
             hn::LoadU(d2, eb_ptr + 20u + lane_off), r3, i3);
  const Double2Vec sr0 = hn::Add(r0, r2), sr1 = hn::Add(r1, r3);
  hn::StoreU(hn::Add(sr0, sr1), d2, out_block + 0u + lane_off);
  hn::StoreU(hn::Sub(sr0, sr1), d2, out_block + 24u + lane_off);
  const Double2Vec si0 = hn::Add(i0, i2), si1 = hn::Add(i1, i3);
  hn::StoreU(hn::Add(si0, si1), d2, out_block + 4u + lane_off);
  hn::StoreU(hn::Sub(si1, si0), d2, out_block + 28u + lane_off);
  const Double2Vec dr0 = hn::Sub(r0, r2), di1 = hn::Sub(i3, i1);
  hn::StoreU(hn::Add(dr0, di1), d2, out_block + 8u + lane_off);
  hn::StoreU(hn::Sub(dr0, di1), d2, out_block + 16u + lane_off);
  const Double2Vec dr1 = hn::Sub(r3, r1), di0 = hn::Sub(i0, i2);
  hn::StoreU(hn::Sub(dr1, di0), d2, out_block + 12u + lane_off);
  hn::StoreU(hn::Add(dr1, di0), d2, out_block + 20u + lane_off);
}

HWY_INLINE void RealFinalizeBlockD4(Double2Tag d2, Vec4D r0, Vec4D i0,
                                    const double* HWY_RESTRICT in_rest,
                                    const double* HWY_RESTRICT eb_ptr,
                                    double* HWY_RESTRICT out_block) noexcept {
  Vec4D r1 = D4Load(d2, in_rest, 0u), r2 = D4Load(d2, in_rest, 2u), r3 = D4Load(d2, in_rest, 4u);
  D4Transpose4x4(d2, r0, r1, r2, r3);
  Vec4D i1 = D4Load(d2, in_rest, 1u), i2 = D4Load(d2, in_rest, 3u), i3 = D4Load(d2, in_rest, 5u);
  D4Transpose4x4(d2, i0, i1, i2, i3);
  // Process .lo and .hi halves independently to keep peak live VREGS <= 20 (0 spills on NEON).
  RealFinalizeHalfD2(d2, r0.lo, r1.lo, r2.lo, r3.lo, i0.lo, i1.lo, i2.lo, i3.lo, eb_ptr, out_block,
                     0u);
  RealFinalizeHalfD2(d2, r0.hi, r1.hi, r2.hi, r3.hi, i0.hi, i1.hi, i2.hi, i3.hi, eb_ptr, out_block,
                     2u);
}

template <typename D2 = Double2Tag>
HWY_NOINLINE void RealFinalizeDouble4(std::size_t ncvec, const double* HWY_RESTRICT in,
                                      double* HWY_RESTRICT out,
                                      const double* HWY_RESTRICT e) noexcept {
  const D2 d2;
  const std::size_t dk = ncvec / 4u;
  const Vec4D zero = D4Zero(d2);
  RealFinalizeBlockD4(d2, zero, zero, in + 4u, e, out);
  RealFinalizeEdges4(in, in + (2u * ncvec - 1u) * 4u, out);
  for (std::size_t b = 1u; b < dk; ++b) {
    RealFinalizeBlockD4(d2, D4Load(d2, in, 8u * b - 1u), D4Load(d2, in, 8u * b),
                        in + (8u * b + 1u) * 4u, e + b * 24u, out + 32u * b);
  }
}

// Processes one 128-bit half (lane_off = 0 for .lo -> rows 0..1, lane_off = 2
// for .hi -> rows 2..3), transposes its two real and two imaginary output rows,
// and stores them directly so zero VREGS carry over between halves (<= 14 peak).
HWY_INLINE void RealPreprocessHalfD2(Double2Tag d2, const double* HWY_RESTRICT in_block,
                                     const double* HWY_RESTRICT eb_ptr, std::size_t lane_off,
                                     double* HWY_RESTRICT out_block, bool skip_first_row,
                                     std::size_t row0_vec, std::size_t row1_vec) noexcept {
  const Double2Vec a0 = hn::LoadU(d2, in_block + 0u + lane_off);
  const Double2Vec b0 = hn::LoadU(d2, in_block + 4u + lane_off);
  const Double2Vec a1 = hn::LoadU(d2, in_block + 8u + lane_off);
  const Double2Vec b1 = hn::LoadU(d2, in_block + 12u + lane_off);
  const Double2Vec a2 = hn::LoadU(d2, in_block + 16u + lane_off);
  const Double2Vec b2 = hn::LoadU(d2, in_block + 20u + lane_off);
  const Double2Vec a3 = hn::LoadU(d2, in_block + 24u + lane_off);
  const Double2Vec b3 = hn::LoadU(d2, in_block + 28u + lane_off);
  const Double2Vec sr0 = hn::Add(a0, a3), dr0 = hn::Sub(a0, a3);
  const Double2Vec sr1 = hn::Add(a1, a2), dr1 = hn::Sub(a1, a2);
  const Double2Vec si0 = hn::Add(b0, b3), di0 = hn::Sub(b0, b3);
  const Double2Vec si1 = hn::Add(b1, b2), di1 = hn::Sub(b1, b2);
  Double2Vec r0 = hn::Add(sr0, sr1);
  Double2Vec r2 = hn::Sub(sr0, sr1);
  Double2Vec r1 = hn::Sub(dr0, si1);
  Double2Vec r3 = hn::Add(dr0, si1);
  Double2Vec i0 = hn::Sub(di0, di1);
  Double2Vec i2 = hn::Add(di0, di1);
  Double2Vec i1 = hn::Sub(si0, dr1);
  Double2Vec i3 = hn::Add(si0, dr1);
  ComplexMulConj(d2, r1, i1, hn::LoadU(d2, eb_ptr + 0u + lane_off),
                 hn::LoadU(d2, eb_ptr + 4u + lane_off), r1, i1);
  ComplexMulConj(d2, r2, i2, hn::LoadU(d2, eb_ptr + 8u + lane_off),
                 hn::LoadU(d2, eb_ptr + 12u + lane_off), r2, i2);
  ComplexMulConj(d2, r3, i3, hn::LoadU(d2, eb_ptr + 16u + lane_off),
                 hn::LoadU(d2, eb_ptr + 20u + lane_off), r3, i3);
  if (!skip_first_row) {
    D4Store({hn::InterleaveLower(d2, r0, r1), hn::InterleaveLower(d2, r2, r3)}, d2, out_block,
            row0_vec);
    D4Store({hn::InterleaveLower(d2, i0, i1), hn::InterleaveLower(d2, i2, i3)}, d2, out_block,
            row0_vec + 1u);
  }
  D4Store({hn::InterleaveUpper(d2, r0, r1), hn::InterleaveUpper(d2, r2, r3)}, d2, out_block,
          row1_vec);
  D4Store({hn::InterleaveUpper(d2, i0, i1), hn::InterleaveUpper(d2, i2, i3)}, d2, out_block,
          row1_vec + 1u);
}

HWY_INLINE void RealPreprocessBlockD4(Double2Tag d2, const double* HWY_RESTRICT in_block,
                                      const double* HWY_RESTRICT eb_ptr,
                                      double* HWY_RESTRICT out_block, bool first) noexcept {
  const std::size_t off = first ? 0u : 2u;
  RealPreprocessHalfD2(d2, in_block, eb_ptr, 0u, out_block, first, 0u, off);
  RealPreprocessHalfD2(d2, in_block, eb_ptr, 2u, out_block, false, off + 2u, off + 4u);
}

template <typename D2 = Double2Tag>
HWY_NOINLINE void RealPreprocessDouble4(std::size_t ncvec, const double* HWY_RESTRICT in,
                                        double* HWY_RESTRICT out,
                                        const double* HWY_RESTRICT e) noexcept {
  const D2 d2;
  const std::size_t dk = ncvec / 4u;
  double xr[4], xi[4];
  for (std::size_t q = 0; q < 4u; ++q) {
    xr[q] = in[(2u * q + 0u) * 4u];
    xi[q] = in[(2u * q + 1u) * 4u];
  }
  RealPreprocessBlockD4(d2, in, e, out + 4u, true);
  // Edges write vectors 0 and (2*ncvec - 1), disjoint from blocks b = 1..dk-1.
  RealPreprocessEdges4(xr, xi, out, out + (2u * ncvec - 1u) * 4u);
  for (std::size_t b = 1u; b < dk; ++b) {
    RealPreprocessBlockD4(d2, in + 32u * b, e + b * 24u, out + (8u * b - 1u) * 4u, false);
  }
}

template <typename D2 = Double2Tag>
HWY_NOINLINE Status RunReorderDouble4(const double* HWY_RESTRICT in, double* HWY_RESTRICT out,
                                      std::size_t n, Direction dir) noexcept {
  const D2 d2;
  const std::size_t dk = ((n / 2u) / 4u) / 4u;
  const std::size_t seg_pairs = 4u * dk, seg_scalars = 2u * seg_pairs;
  if (dir == Direction::kForward) {
    for (std::size_t h = 0; h < 2u; ++h) {
      double* seg_out = out + (2u * h) * seg_scalars;
      const std::size_t slot = 4u * h;
      for (std::size_t b = 0; b < dk; ++b) {
        D4StoreInterleaved2(d2, D4Load(d2, in, 8u * b + slot), D4Load(d2, in, 8u * b + slot + 1u),
                            seg_out + 8u * b);
      }
    }
    for (std::size_t h = 0; h < 2u; ++h) {
      double* seg_out = out + (2u * h + 1u) * seg_scalars;
      const std::size_t slot = 4u * h + 2u;
      const double *re0 = in + 4u * slot, *im0 = in + 4u * (slot + 1u);
      seg_out[0] = re0[0];
      seg_out[1] = im0[0];
      for (std::size_t j = 1u; j < 4u; ++j) {
        const std::size_t dst_pair = seg_pairs - j;
        seg_out[2u * dst_pair] = re0[j];
        seg_out[2u * dst_pair + 1u] = im0[j];
      }
      for (std::size_t b = 1u; b < dk; ++b) {
        const std::size_t dst_pair = seg_pairs - (b + 1u) * 4u + 1u;
        D4StoreInterleaved2(d2, D4Reverse(d2, D4Load(d2, in, 8u * b + slot)),
                            D4Reverse(d2, D4Load(d2, in, 8u * b + slot + 1u)),
                            seg_out + 2u * dst_pair);
      }
    }
  } else {
    for (std::size_t h = 0; h < 2u; ++h) {
      const double* seg_in = in + (2u * h) * seg_scalars;
      const std::size_t slot = 4u * h;
      for (std::size_t b = 0; b < dk; ++b) {
        Vec4D re, im;
        D4LoadInterleaved2(d2, seg_in + 8u * b, re, im);
        D4Store(re, d2, out, 8u * b + slot);
        D4Store(im, d2, out, 8u * b + slot + 1u);
      }
    }
    for (std::size_t h = 0; h < 2u; ++h) {
      const double* seg_in = in + (2u * h + 1u) * seg_scalars;
      const std::size_t slot = 4u * h + 2u;
      double *re0 = out + 4u * slot, *im0 = out + 4u * (slot + 1u);
      re0[0] = seg_in[0];
      im0[0] = seg_in[1];
      for (std::size_t j = 1u; j < 4u; ++j) {
        const std::size_t src_pair = seg_pairs - j;
        re0[j] = seg_in[2u * src_pair];
        im0[j] = seg_in[2u * src_pair + 1u];
      }
      for (std::size_t b = 1u; b < dk; ++b) {
        const std::size_t src_pair = seg_pairs - (b + 1u) * 4u + 1u;
        Vec4D rev_re, rev_im;
        D4LoadInterleaved2(d2, seg_in + 2u * src_pair, rev_re, rev_im);
        D4Store(D4Reverse(d2, rev_re), d2, out, 8u * b + slot);
        D4Store(D4Reverse(d2, rev_im), d2, out, 8u * b + slot + 1u);
      }
    }
  }
  return Status::kOk;
}

HWY_INLINE Status TransformRealDouble4Proto(const double* input, double* output, double* scratch,
                                            const double* e_twiddles, const double* pass_twiddles,
                                            std::size_t n, std::size_t ncvec, std::size_t nf,
                                            const detail::PassGeom* passes, Direction dir,
                                            bool ordered) noexcept {
  HWY_DASSERT(n == 96u && ncvec == 12u && nf == 2u);
  HWY_DASSERT(passes[0].ip == 4u && passes[0].l1 == 1u && passes[0].ido == 6u);
  HWY_DASSERT(passes[1].ip == 6u && passes[1].l1 == 4u && passes[1].ido == 1u);
  (void)nf;
  double* buff[2] = {output, scratch};
  int ib = 0;
  const double* wa0 = pass_twiddles + passes[0].wa_offset;
  const std::size_t ido0 = passes[0].ido;
  if (dir == Direction::kForward) {
    ib = ordered ? 0 : 1;
    double *work1 = buff[ib], *work2 = buff[!ib];
    double* pass_out = (input == work2) ? work1 : work2;
    double* pass_other = (pass_out == work2) ? work1 : work2;
    RadF6Double4(passes[1].l1, input, pass_out);
    RadF4Double4(ido0, passes[0].l1, pass_out, pass_other, wa0, wa0 + ido0, wa0 + 2u * ido0);
    ib = (pass_other == buff[0]) ? 0 : 1;
    RealFinalizeDouble4(ncvec, buff[ib], buff[!ib], e_twiddles);
    ib = !ib;
    if (ordered) {
      RunReorderDouble4(buff[ib], buff[!ib], n, Direction::kForward);
      ib = !ib;
    }
  } else {
    ib = 0;
    const double* pre_in = input;
    if (ordered) {
      if (input == buff[!ib]) ib = !ib;
      RunReorderDouble4(input, buff[!ib], n, Direction::kBackward);
      pre_in = buff[!ib];
    } else if (input == buff[ib]) {
      ib = !ib;
    }
    RealPreprocessDouble4(ncvec, pre_in, buff[ib], e_twiddles);
    double* pass_out = (buff[ib] == buff[1]) ? buff[0] : buff[1];
    double* pass_other = (pass_out == buff[1]) ? buff[0] : buff[1];
    RadB4Double4(ido0, passes[0].l1, buff[ib], pass_out, wa0, wa0 + ido0, wa0 + 2u * ido0);
    RadB6Double4(passes[1].l1, pass_out, pass_other);
    ib = (pass_other == buff[0]) ? 0 : 1;
  }
  if (buff[ib] != output) std::memcpy(output, buff[ib], n * sizeof(double));
  return Status::kOk;
}

#endif  // HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_KERNELS_DOUBLE4_REAL_N96_INL_HPP_
