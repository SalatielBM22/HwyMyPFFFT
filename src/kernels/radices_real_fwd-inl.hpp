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
  const std::size_t lanes = hn::Lanes(d);
  const std::size_t leg_in = l1 * ido * lanes, leg_out = ido * lanes;
  for (std::size_t k = 0; k < l1; ++k) {
    // Row bases plus element offsets: x86 scales an index by sizeof(T), not by a vector.
    const T* HWY_RESTRICT in = cc + k * ido * lanes;
    T* HWY_RESTRICT out = ch + 3u * k * ido * lanes;
    for (std::size_t i = 2u; i < ido; i += 2u) {
      const std::size_t ic = ido - i;
      const std::size_t x = i * lanes, xc = ic * lanes;
      auto dr2 = hn::LoadU(d, in + leg_in + x - lanes);
      auto di2 = hn::LoadU(d, in + leg_in + x);
      ComplexMulConj(d, dr2, di2, hn::Set(d, wa1[i - 2u]), hn::Set(d, wa1[i - 1u]), dr2, di2);

      auto dr3 = hn::LoadU(d, in + 2u * leg_in + x - lanes);
      auto di3 = hn::LoadU(d, in + 2u * leg_in + x);
      ComplexMulConj(d, dr3, di3, hn::Set(d, wa2[i - 2u]), hn::Set(d, wa2[i - 1u]), dr3, di3);

      const auto c0r = hn::LoadU(d, in + x - lanes);
      const auto c0i = hn::LoadU(d, in + x);
      const auto cr2 = hn::Add(dr2, dr3);
      const auto ci2 = hn::Add(di2, di3);
      hn::StoreU(hn::Add(c0r, cr2), d, out + x - lanes);
      hn::StoreU(hn::Add(c0i, ci2), d, out + x);

      const auto tr2 = hn::MulAdd(vtaur, cr2, c0r);
      const auto ti2 = hn::MulAdd(vtaur, ci2, c0i);
      const auto tr3 = hn::Mul(vtaui, hn::Sub(di2, di3));
      const auto ti3 = hn::Mul(vtaui, hn::Sub(dr3, dr2));
      hn::StoreU(hn::Add(tr2, tr3), d, out + 2u * leg_out + x - lanes);
      hn::StoreU(hn::Sub(tr2, tr3), d, out + leg_out + xc - lanes);
      hn::StoreU(hn::Add(ti2, ti3), d, out + 2u * leg_out + x);
      hn::StoreU(hn::Sub(ti3, ti2), d, out + leg_out + xc);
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

// The twiddled radix-4 butterfly of element i (even) of row k. `at` is the
// offset of vector k + i - 1 and `stride` that of l1ido vectors, both in scalars.
// Outputs are the (re, im) pairs of output blocks 0..3.
template <class D, typename T = hn::TFromD<D>, class V = hn::VFromD<D>>
HWY_INLINE void RadF4Butterfly(D d,
                               const T* HWY_RESTRICT cc,
                               std::size_t at,
                               std::size_t stride,
                               V wr1, V wi1, V wr2, V wi2, V wr3, V wi3,
                               V& o0r, V& o0i, V& o1r, V& o1i,
                               V& o2r, V& o2i, V& o3r, V& o3i) noexcept {
  const std::size_t lanes = hn::Lanes(d);
  auto cr2 = hn::LoadU(d, cc + at + stride);
  auto ci2 = hn::LoadU(d, cc + at + stride + lanes);
  ComplexMulConj(d, cr2, ci2, wr1, wi1, cr2, ci2);

  auto cr3 = hn::LoadU(d, cc + at + 2u * stride);
  auto ci3 = hn::LoadU(d, cc + at + 2u * stride + lanes);
  ComplexMulConj(d, cr3, ci3, wr2, wi2, cr3, ci3);

  auto cr4 = hn::LoadU(d, cc + at + 3u * stride);
  auto ci4 = hn::LoadU(d, cc + at + 3u * stride + lanes);
  ComplexMulConj(d, cr4, ci4, wr3, wi3, cr4, ci4);

  const auto p0 = hn::LoadU(d, cc + at);
  const auto p1 = hn::LoadU(d, cc + at + lanes);

  const auto tr1 = hn::Add(cr2, cr4);
  const auto tr4 = hn::Sub(cr4, cr2);
  const auto tr2 = hn::Add(p0, cr3);
  const auto tr3 = hn::Sub(p0, cr3);
  o0r = hn::Add(tr1, tr2);
  o3r = hn::Sub(tr2, tr1);

  const auto ti1 = hn::Add(ci2, ci4);
  const auto ti4 = hn::Sub(ci2, ci4);
  o2r = hn::Add(ti4, tr3);
  o1r = hn::Sub(tr3, ti4);

  const auto ti2 = hn::Add(p1, ci3);
  const auto ti3 = hn::Sub(p1, ci3);
  o0i = hn::Add(ti1, ti2);
  o3i = hn::Sub(ti1, ti2);
  o2i = hn::Add(tr4, ti3);
  o1i = hn::Sub(tr4, ti3);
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
    const std::size_t lanes = hn::Lanes(d);
    for (std::size_t k = 0; k < l1ido; k += ido) {
      const T* HWY_RESTRICT in = cc + k * lanes;
      T* HWY_RESTRICT out = ch + 4u * k * lanes;
      for (std::size_t i = 2u; i < ido; i += 2u) {
        const std::size_t ic = ido - i;
        const std::size_t x = i * lanes, xc = ic * lanes;
        hn::VFromD<D> o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i;
        RadF4Butterfly(d, in, x - lanes, l1ido * lanes,
                       hn::Set(d, wa1[i - 2u]), hn::Set(d, wa1[i - 1u]),
                       hn::Set(d, wa2[i - 2u]), hn::Set(d, wa2[i - 1u]),
                       hn::Set(d, wa3[i - 2u]), hn::Set(d, wa3[i - 1u]),
                       o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i);
        hn::StoreU(o0r, d, out + x - lanes);
        hn::StoreU(o3r, d, out + xc - lanes + 3u * ido * lanes);
        hn::StoreU(o2r, d, out + x - lanes + 2u * ido * lanes);
        hn::StoreU(o1r, d, out + xc - lanes + ido * lanes);
        hn::StoreU(o0i, d, out + x);
        hn::StoreU(o3i, d, out + xc + 3u * ido * lanes);
        hn::StoreU(o2i, d, out + x + 2u * ido * lanes);
        hn::StoreU(o1i, d, out + xc + ido * lanes);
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

// RadF4 with the inner loop writing each output block in whole 64-byte lines,
// so the core need not read a line it is about to overwrite. The output is
// bit-identical to RadF4; only the store order differs. Each step runs two
// butterflies and carries one vector per block into the next line. Falls back
// to RadF4 unless vectors are 16 bytes and ido is a multiple of the 4 vectors
// of a line. After radf4_rows_ps of marton78/pffft.
template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void RadF4Lines(D d,
                             std::size_t ido,
                             std::size_t l1,
                             const T* HWY_RESTRICT cc,
                             T* HWY_RESTRICT ch,
                             const T* HWY_RESTRICT wa1,
                             const T* HWY_RESTRICT wa2,
                             const T* HWY_RESTRICT wa3) noexcept {
  const std::size_t lanes = hn::Lanes(d);
  if ((ido % 4u) != 0u || hn::Lanes(d) * sizeof(T) != 16u) {
    RadF4(d, ido, l1, cc, ch, wa1, wa2, wa3);
    return;
  }
  const auto vminus_hsqt2 = hn::Set(d, static_cast<T>(-detail::kSqrt1_2));
  const std::size_t l1ido = l1 * ido;

  for (std::size_t k = 0; k < l1ido; k += ido) {
    // s0..s3: output blocks of this row. s0 and s2 fill from the front, s1 and
    // s3 from the back.
    const std::size_t s0 = 4u * k;
    const std::size_t s1 = s0 + ido;
    const std::size_t s2 = s1 + ido;
    const std::size_t s3 = s2 + ido;

    // i = 0: s0[0], s2[0], s1[ido-1], s3[ido-1]
    const auto a0 = VLoad(d, cc, k);
    const auto a1 = VLoad(d, cc, k + l1ido);
    const auto a2 = VLoad(d, cc, k + 2u * l1ido);
    const auto a3 = VLoad(d, cc, k + 3u * l1ido);
    const auto sum13 = hn::Add(a1, a3);
    const auto sum02 = hn::Add(a0, a2);
    auto x0 = hn::Add(sum13, sum02);
    auto x1 = hn::Sub(a0, a2);
    auto x2 = hn::Sub(a3, a1);
    auto x3 = hn::Sub(sum02, sum13);

    hn::VFromD<D> p0r, p0i, p1r, p1i, p2r, p2i, p3r, p3i;
    for (std::size_t i = 2u; i < ido - 2u; i += 4u) {
      const std::size_t ic = ido - i;
      hn::VFromD<D> q0r, q0i, q1r, q1i, q2r, q2i, q3r, q3i;
      hn::VFromD<D> wr1, wi1, wr2, wi2, wr3, wi3;
      StepTwiddle<0>(d, wa1 + i - 2u, wr1, wi1);
      StepTwiddle<0>(d, wa2 + i - 2u, wr2, wi2);
      StepTwiddle<0>(d, wa3 + i - 2u, wr3, wi3);
      RadF4Butterfly(d, cc, (k + i - 1u) * lanes, l1ido * lanes, wr1, wi1, wr2, wi2, wr3, wi3,
                     p0r, p0i, p1r, p1i, p2r, p2i, p3r, p3i);
      StepTwiddle<1>(d, wa1 + i - 2u, wr1, wi1);
      StepTwiddle<1>(d, wa2 + i - 2u, wr2, wi2);
      StepTwiddle<1>(d, wa3 + i - 2u, wr3, wi3);
      RadF4Butterfly(d, cc, (k + i + 1u) * lanes, l1ido * lanes, wr1, wi1, wr2, wi2, wr3, wi3,
                     q0r, q0i, q1r, q1i, q2r, q2i, q3r, q3i);
      // four whole lines, each written in one go
      VStore(x0, d, ch, s0 + i - 2u);
      VStore(p0r, d, ch, s0 + i - 1u);
      VStore(p0i, d, ch, s0 + i);
      VStore(q0r, d, ch, s0 + i + 1u);
      VStore(x2, d, ch, s2 + i - 2u);
      VStore(p2r, d, ch, s2 + i - 1u);
      VStore(p2i, d, ch, s2 + i);
      VStore(q2r, d, ch, s2 + i + 1u);
      VStore(q1i, d, ch, s1 + ic - 2u);
      VStore(p1r, d, ch, s1 + ic - 1u);
      VStore(p1i, d, ch, s1 + ic);
      VStore(x1, d, ch, s1 + ic + 1u);
      VStore(q3i, d, ch, s3 + ic - 2u);
      VStore(p3r, d, ch, s3 + ic - 1u);
      VStore(p3i, d, ch, s3 + ic);
      VStore(x3, d, ch, s3 + ic + 1u);
      x0 = q0i;
      x1 = q1r;
      x2 = q2i;
      x3 = q3r;
    }

    // The last pair, i = ido-2, and the element ido-1 close every line.
    hn::VFromD<D> wr1, wi1, wr2, wi2, wr3, wi3;
    StepTwiddle<0>(d, wa1 + ido - 4u, wr1, wi1);
    StepTwiddle<0>(d, wa2 + ido - 4u, wr2, wi2);
    StepTwiddle<0>(d, wa3 + ido - 4u, wr3, wi3);
    RadF4Butterfly(d, cc, (k + ido - 3u) * lanes, l1ido * lanes, wr1, wi1, wr2, wi2, wr3, wi3,
                   p0r, p0i, p1r, p1i, p2r, p2i, p3r, p3i);
    const auto a = VLoad(d, cc, ido - 1u + k + l1ido);
    const auto b = VLoad(d, cc, ido - 1u + k + 3u * l1ido);
    const auto c = VLoad(d, cc, ido - 1u + k);
    const auto dv = VLoad(d, cc, ido - 1u + k + 2u * l1ido);
    const auto ti1 = hn::Mul(vminus_hsqt2, hn::Add(a, b));
    const auto tr1 = hn::Mul(vminus_hsqt2, hn::Sub(b, a));

    VStore(x0, d, ch, s0 + ido - 4u);
    VStore(p0r, d, ch, s0 + ido - 3u);
    VStore(p0i, d, ch, s0 + ido - 2u);
    VStore(hn::Add(tr1, c), d, ch, s0 + ido - 1u);
    VStore(x2, d, ch, s2 + ido - 4u);
    VStore(p2r, d, ch, s2 + ido - 3u);
    VStore(p2i, d, ch, s2 + ido - 2u);
    VStore(hn::Sub(c, tr1), d, ch, s2 + ido - 1u);
    VStore(hn::Sub(ti1, dv), d, ch, s1);
    VStore(p1r, d, ch, s1 + 1u);
    VStore(p1i, d, ch, s1 + 2u);
    VStore(x1, d, ch, s1 + 3u);
    VStore(hn::Add(ti1, dv), d, ch, s3);
    VStore(p3r, d, ch, s3 + 1u);
    VStore(p3i, d, ch, s3 + 2u);
    VStore(x3, d, ch, s3 + 3u);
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
  const std::size_t lanes = hn::Lanes(d);
  const std::size_t leg_in = l1 * ido * lanes, leg_out = ido * lanes;
  for (std::size_t k = 1u; k <= l1; ++k) {
    // Row bases plus element offsets: x86 scales an index by sizeof(T), not by a vector.
    const T* HWY_RESTRICT in = cc + (k - 1u) * ido * lanes;
    T* HWY_RESTRICT out = ch + (k - 1u) * 5u * ido * lanes;
    for (std::size_t i = 3u; i <= ido; i += 2u) {
      const std::size_t ic = idp2 - i;
      const std::size_t x = i * lanes, xc = ic * lanes;
      hn::VFromD<D> dr2, di2, dr3, di3, dr4, di4, dr5, di5;
      ComplexMulConj(d, hn::Set(d, wa1[i - 3u]), hn::Set(d, wa1[i - 2u]),
                     hn::LoadU(d, in + leg_in + x - 2u * lanes),
                     hn::LoadU(d, in + leg_in + x - lanes),
                     dr2, di2);
      ComplexMulConj(d, hn::Set(d, wa2[i - 3u]), hn::Set(d, wa2[i - 2u]),
                     hn::LoadU(d, in + 2u * leg_in + x - 2u * lanes),
                     hn::LoadU(d, in + 2u * leg_in + x - lanes),
                     dr3, di3);
      ComplexMulConj(d, hn::Set(d, wa3[i - 3u]), hn::Set(d, wa3[i - 2u]),
                     hn::LoadU(d, in + 3u * leg_in + x - 2u * lanes),
                     hn::LoadU(d, in + 3u * leg_in + x - lanes),
                     dr4, di4);
      ComplexMulConj(d, hn::Set(d, wa4[i - 3u]), hn::Set(d, wa4[i - 2u]),
                     hn::LoadU(d, in + 4u * leg_in + x - 2u * lanes),
                     hn::LoadU(d, in + 4u * leg_in + x - lanes),
                     dr5, di5);

      const auto cr2 = hn::Add(dr2, dr5);
      const auto ci5 = hn::Sub(dr5, dr2);
      const auto cr5 = hn::Sub(di2, di5);
      const auto ci2 = hn::Add(di2, di5);
      const auto cr3 = hn::Add(dr3, dr4);
      const auto ci4 = hn::Sub(dr4, dr3);
      const auto cr4 = hn::Sub(di3, di4);
      const auto ci3 = hn::Add(di3, di4);

      const auto c1r = hn::LoadU(d, in + x - 2u * lanes);
      const auto c1i = hn::LoadU(d, in + x - lanes);
      hn::StoreU(hn::Add(c1r, hn::Add(cr2, cr3)), d, out + x - 2u * lanes);
      hn::StoreU(hn::Sub(c1i, hn::Add(ci2, ci3)), d, out + x - lanes);

      const auto tr2 = hn::Add(c1r, hn::MulAdd(vtr11, cr2, hn::Mul(vtr12, cr3)));
      const auto ti2 = hn::Sub(c1i, hn::MulAdd(vtr11, ci2, hn::Mul(vtr12, ci3)));
      const auto tr3 = hn::Add(c1r, hn::MulAdd(vtr12, cr2, hn::Mul(vtr11, cr3)));
      const auto ti3 = hn::Sub(c1i, hn::MulAdd(vtr12, ci2, hn::Mul(vtr11, ci3)));
      const auto tr5 = hn::MulAdd(vti11, cr5, hn::Mul(vti12, cr4));
      const auto ti5 = hn::MulAdd(vti11, ci5, hn::Mul(vti12, ci4));
      const auto tr4 = hn::NegMulAdd(vti11, cr4, hn::Mul(vti12, cr5));
      const auto ti4 = hn::NegMulAdd(vti11, ci4, hn::Mul(vti12, ci5));

      hn::StoreU(hn::Sub(tr2, tr5), d, out + 2u * leg_out + x - 2u * lanes);
      hn::StoreU(hn::Add(tr2, tr5), d, out + leg_out + xc - 2u * lanes);
      hn::StoreU(hn::Add(ti2, ti5), d, out + 2u * leg_out + x - lanes);
      hn::StoreU(hn::Sub(ti5, ti2), d, out + leg_out + xc - lanes);
      hn::StoreU(hn::Sub(tr3, tr4), d, out + 4u * leg_out + x - 2u * lanes);
      hn::StoreU(hn::Add(tr3, tr4), d, out + 3u * leg_out + xc - 2u * lanes);
      hn::StoreU(hn::Add(ti3, ti4), d, out + 4u * leg_out + x - lanes);
      hn::StoreU(hn::Sub(ti4, ti3), d, out + 3u * leg_out + xc - lanes);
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
