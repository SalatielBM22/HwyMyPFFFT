// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Based on FFTPACKv4 by Paul N. Swarztrauber (NCAR, 1985).
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Direct port of marton78/pffft real backward passes (radb2/3/4/5/6/8).

#if defined(HWYMYPFFFT_KERNELS_RADICES_REAL_BWD_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYMYPFFFT_KERNELS_RADICES_REAL_BWD_INL_HPP_
#undef HWYMYPFFFT_KERNELS_RADICES_REAL_BWD_INL_HPP_
#else
#define HWYMYPFFFT_KERNELS_RADICES_REAL_BWD_INL_HPP_
#endif

#include <atomic>
#include <cstddef>

#include "src/kernels/simd_ops-inl.hpp"
#include "src/plan_setup.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void RadB2(D d,
                        std::size_t ido,
                        std::size_t l1,
                        const T* HWY_RESTRICT cc,
                        T* HWY_RESTRICT ch,
                        const T* HWY_RESTRICT wa1) noexcept {
  const auto vminus_two = hn::Set(d, static_cast<T>(-2.0));
  const std::size_t l1ido = l1 * ido;
  for (std::size_t k = 0; k < l1ido; k += ido) {
    const auto a = VLoad(d, cc, 2u * k);
    const auto b = VLoad(d, cc, 2u * (k + ido) - 1u);
    VStore(hn::Add(a, b), d, ch, k);
    VStore(hn::Sub(a, b), d, ch, k + l1ido);
  }
  if (ido < 2u) return;
  if (ido != 2u) {
    for (std::size_t k = 0; k < l1ido; k += ido) {
      for (std::size_t i = 2u; i < ido; i += 2u) {
        const auto a = VLoad(d, cc, i - 1u + 2u * k);
        const auto b = VLoad(d, cc, 2u * (k + ido) - i - 1u);
        const auto c = VLoad(d, cc, i + 2u * k);
        const auto dv = VLoad(d, cc, 2u * (k + ido) - i);
        VStore(hn::Add(a, b), d, ch, i - 1u + k);
        auto tr2 = hn::Sub(a, b);
        VStore(hn::Sub(c, dv), d, ch, i + k);
        auto ti2 = hn::Add(c, dv);
        ComplexMul(d, tr2, ti2, hn::Set(d, wa1[i - 2u]), hn::Set(d, wa1[i - 1u]), tr2, ti2);
        VStore(tr2, d, ch, i - 1u + k + l1ido);
        VStore(ti2, d, ch, i + k + l1ido);
      }
    }
    if ((ido & 1u) == 1u) return;
  }
  for (std::size_t k = 0; k < l1ido; k += ido) {
    const auto a = VLoad(d, cc, 2u * k + ido - 1u);
    const auto b = VLoad(d, cc, 2u * k + ido);
    VStore(hn::Add(a, a), d, ch, k + ido - 1u);
    VStore(hn::Mul(vminus_two, b), d, ch, k + ido - 1u + l1ido);
  }
}

template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void RadB3(D d,
                        std::size_t ido,
                        std::size_t l1,
                        const T* HWY_RESTRICT cc,
                        T* HWY_RESTRICT ch,
                        const T* HWY_RESTRICT wa1,
                        const T* HWY_RESTRICT wa2) noexcept {
  const auto vtaur = hn::Set(d, static_cast<T>(-0.5));
  const auto vtaui = hn::Set(d, static_cast<T>(0.86602540378443864676));
  const auto vtaui_2 = hn::Set(d, static_cast<T>(1.7320508075688772935));
  const auto vminus_taui_2 = hn::Set(d, static_cast<T>(-1.7320508075688772935));

  for (std::size_t k = 0; k < l1; ++k) {
    const auto c0 = VLoad(d, cc, 3u * k * ido);
    const auto c1 = VLoad(d, cc, ido - 1u + (3u * k + 1u) * ido);
    const auto tr2 = hn::Add(c1, c1);
    const auto cr2 = hn::MulAdd(vtaur, tr2, c0);
    VStore(hn::Add(c0, tr2), d, ch, k * ido);
    const auto ci3 = hn::Mul(vtaui_2, VLoad(d, cc, (3u * k + 2u) * ido));
    VStore(hn::Sub(cr2, ci3), d, ch, (k + l1) * ido);
    VStore(hn::Add(cr2, ci3), d, ch, (k + 2u * l1) * ido);
  }
  if (ido == 1u) return;

  const bool even = ((ido & 1u) == 0u);
  const std::size_t lanes = hn::Lanes(d);
  const std::size_t leg_in = ido * lanes, leg_out = l1 * ido * lanes;
  for (std::size_t k = 0; k < l1; ++k) {
    // Row bases plus element offsets: x86 scales an index by sizeof(T), not by a vector.
    const T* HWY_RESTRICT in = cc + 3u * k * ido * lanes;
    T* HWY_RESTRICT out = ch + k * ido * lanes;
    for (std::size_t i = 2u; i < ido; i += 2u) {
      const std::size_t ic = ido - i;
      const std::size_t x = i * lanes, xc = ic * lanes;
      const auto a0r = hn::LoadU(d, in + x - lanes);
      const auto a0i = hn::LoadU(d, in + x);
      const auto a1r = hn::LoadU(d, in + leg_in + xc - lanes);
      const auto a1i = hn::LoadU(d, in + leg_in + xc);
      const auto a2r = hn::LoadU(d, in + 2u * leg_in + x - lanes);
      const auto a2i = hn::LoadU(d, in + 2u * leg_in + x);

      const auto tr2 = hn::Add(a2r, a1r);
      const auto cr2 = hn::MulAdd(vtaur, tr2, a0r);
      hn::StoreU(hn::Add(a0r, tr2), d, out + x - lanes);
      const auto ti2 = hn::Sub(a2i, a1i);
      const auto ci2 = hn::MulAdd(vtaur, ti2, a0i);
      hn::StoreU(hn::Add(a0i, ti2), d, out + x);

      const auto cr3 = hn::Mul(vtaui, hn::Sub(a2r, a1r));
      const auto ci3 = hn::Mul(vtaui, hn::Add(a2i, a1i));
      auto dr2 = hn::Sub(cr2, ci3);
      auto dr3 = hn::Add(cr2, ci3);
      auto di2 = hn::Add(ci2, cr3);
      auto di3 = hn::Sub(ci2, cr3);

      ComplexMul(d, dr2, di2, hn::Set(d, wa1[i - 2u]), hn::Set(d, wa1[i - 1u]), dr2, di2);
      hn::StoreU(dr2, d, out + leg_out + x - lanes);
      hn::StoreU(di2, d, out + leg_out + x);

      ComplexMul(d, dr3, di3, hn::Set(d, wa2[i - 2u]), hn::Set(d, wa2[i - 1u]), dr3, di3);
      hn::StoreU(dr3, d, out + 2u * leg_out + x - lanes);
      hn::StoreU(di3, d, out + 2u * leg_out + x);
    }
    if (even) {
      const auto r = VLoad(d, cc, ido - 1u + 3u * k * ido);
      const auto im = VLoad(d, cc, (3u * k + 1u) * ido);
      const auto q = VLoad(d, cc, ido - 1u + (3u * k + 2u) * ido);
      const auto diff = hn::Sub(r, q);
      const auto w = hn::Mul(vminus_taui_2, im);
      VStore(hn::Add(hn::Add(r, r), q), d, ch, ido - 1u + k * ido);
      VStore(hn::Add(diff, w), d, ch, ido - 1u + (k + l1) * ido);
      VStore(hn::Sub(w, diff), d, ch, ido - 1u + (k + 2u * l1) * ido);
    }
  }
}

// The twiddled radix-4 butterfly of element i (even) of the row at
// cc + base. Outputs are the (re, im) pairs of output blocks 0..3.
template <class D, typename T = hn::TFromD<D>, class V = hn::VFromD<D>>
HWY_INLINE void RadB4Butterfly(D d,
                               const T* HWY_RESTRICT cc,
                               std::size_t base,
                               std::size_t ido,
                               std::size_t i,
                               V wr1, V wi1, V wr2, V wi2, V wr3, V wi3,
                               V& o0r, V& o0i, V& o1r, V& o1i,
                               V& o2r, V& o2i, V& o3r, V& o3i) noexcept {
  const auto p_i0 = VLoad(d, cc, base + i - 1u);
  const auto p_i1 = VLoad(d, cc, base + i);
  const auto p_4i0 = VLoad(d, cc, base + 4u * ido - i - 1u);
  const auto p_4i1 = VLoad(d, cc, base + 4u * ido - i);
  const auto p_2pi0 = VLoad(d, cc, base + 2u * ido + i - 1u);
  const auto p_2pi1 = VLoad(d, cc, base + 2u * ido + i);
  const auto p_2mi0 = VLoad(d, cc, base + 2u * ido - i - 1u);
  const auto p_2mi1 = VLoad(d, cc, base + 2u * ido - i);

  const auto tr1 = hn::Sub(p_i0, p_4i0);
  const auto tr2 = hn::Add(p_i0, p_4i0);
  const auto ti4 = hn::Sub(p_2pi0, p_2mi0);
  const auto tr3 = hn::Add(p_2pi0, p_2mi0);
  o0r = hn::Add(tr2, tr3);
  auto cr3 = hn::Sub(tr2, tr3);

  const auto ti3 = hn::Sub(p_2pi1, p_2mi1);
  const auto tr4 = hn::Add(p_2pi1, p_2mi1);
  auto cr2 = hn::Sub(tr1, tr4);
  auto cr4 = hn::Add(tr1, tr4);

  const auto ti1 = hn::Add(p_i1, p_4i1);
  const auto ti2 = hn::Sub(p_i1, p_4i1);
  o0i = hn::Add(ti2, ti3);
  auto ci3 = hn::Sub(ti2, ti3);
  auto ci2 = hn::Add(ti1, ti4);
  auto ci4 = hn::Sub(ti1, ti4);

  ComplexMul(d, cr2, ci2, wr1, wi1, o1r, o1i);
  ComplexMul(d, cr3, ci3, wr2, wi2, o2r, o2i);
  ComplexMul(d, cr4, ci4, wr3, wi3, o3r, o3i);
}

template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void RadB4(D d,
                        std::size_t ido,
                        std::size_t l1,
                        const T* HWY_RESTRICT cc,
                        T* HWY_RESTRICT ch,
                        const T* HWY_RESTRICT wa1,
                        const T* HWY_RESTRICT wa2,
                        const T* HWY_RESTRICT wa3) noexcept {
  const auto vminus_sqrt2 = hn::Set(d, static_cast<T>(-detail::kSqrt2));
  const auto vtwo = hn::Set(d, static_cast<T>(2.0));
  const std::size_t l1ido = l1 * ido;

  for (std::size_t k = 0; k < l1ido; k += ido) {
    const auto a = VLoad(d, cc, 4u * k);
    const auto b = VLoad(d, cc, 4u * k + 4u * ido - 1u);
    const auto c = VLoad(d, cc, 4u * k + 2u * ido);
    const auto dv = VLoad(d, cc, 4u * k + 2u * ido - 1u);
    const auto tr3 = hn::Mul(vtwo, dv);
    const auto tr2 = hn::Add(a, b);
    const auto tr1 = hn::Sub(a, b);
    const auto tr4 = hn::Mul(vtwo, c);
    VStore(hn::Add(tr2, tr3), d, ch, k);
    VStore(hn::Sub(tr1, tr4), d, ch, k + l1ido);
    VStore(hn::Sub(tr2, tr3), d, ch, k + 2u * l1ido);
    VStore(hn::Add(tr1, tr4), d, ch, k + 3u * l1ido);
  }
  if (ido < 2u) return;

  if (ido != 2u) {
    for (std::size_t k = 0; k < l1ido; k += ido) {
      const std::size_t base = 4u * k;
      for (std::size_t i = 2u; i < ido; i += 2u) {
        // Staged loads, immediate stores, and just-in-time twiddle broadcasts
        // keep peak live vector pressure <= 10 (0 spills on 16-XMM SSE4).
        const auto p_i0 = VLoad(d, cc, base + i - 1u), p_4i0 = VLoad(d, cc, base + 4u * ido - i - 1u);
        const auto p_2pi0 = VLoad(d, cc, base + 2u * ido + i - 1u), p_2mi0 = VLoad(d, cc, base + 2u * ido - i - 1u);
        const auto tr1 = hn::Sub(p_i0, p_4i0), tr2 = hn::Add(p_i0, p_4i0);
        const auto ti4 = hn::Sub(p_2pi0, p_2mi0), tr3 = hn::Add(p_2pi0, p_2mi0);
        VStore(hn::Add(tr2, tr3), d, ch, k + i - 1u);
        auto cr3 = hn::Sub(tr2, tr3);
        const auto p_i1 = VLoad(d, cc, base + i), p_4i1 = VLoad(d, cc, base + 4u * ido - i);
        const auto p_2pi1 = VLoad(d, cc, base + 2u * ido + i), p_2mi1 = VLoad(d, cc, base + 2u * ido - i);
        const auto ti3 = hn::Sub(p_2pi1, p_2mi1), tr4 = hn::Add(p_2pi1, p_2mi1);
        auto cr2 = hn::Sub(tr1, tr4), cr4 = hn::Add(tr1, tr4);
        const auto ti1 = hn::Add(p_i1, p_4i1), ti2 = hn::Sub(p_i1, p_4i1);
        VStore(hn::Add(ti2, ti3), d, ch, k + i);
        auto ci3 = hn::Sub(ti2, ti3);
        auto ci2 = hn::Add(ti1, ti4), ci4 = hn::Sub(ti1, ti4);
        ComplexMul(d, cr2, ci2, hn::Set(d, wa1[i - 2u]), hn::Set(d, wa1[i - 1u]), cr2, ci2);
        VStore(cr2, d, ch, k + i - 1u + l1ido);       VStore(ci2, d, ch, k + i + l1ido);
        ComplexMul(d, cr3, ci3, hn::Set(d, wa2[i - 2u]), hn::Set(d, wa2[i - 1u]), cr3, ci3);
        VStore(cr3, d, ch, k + i - 1u + 2u * l1ido);  VStore(ci3, d, ch, k + i + 2u * l1ido);
        ComplexMul(d, cr4, ci4, hn::Set(d, wa3[i - 2u]), hn::Set(d, wa3[i - 1u]), cr4, ci4);
        VStore(cr4, d, ch, k + i - 1u + 3u * l1ido);  VStore(ci4, d, ch, k + i + 3u * l1ido);
      }
    }
    if ((ido & 1u) == 1u) return;
  }

  for (std::size_t k = 0; k < l1ido; k += ido) {
    const std::size_t i0 = 4u * k + ido;
    const auto c = VLoad(d, cc, i0 - 1u);
    const auto dv = VLoad(d, cc, i0 + 2u * ido - 1u);
    const auto a = VLoad(d, cc, i0);
    const auto b = VLoad(d, cc, i0 + 2u * ido);
    const auto tr1 = hn::Sub(c, dv);
    const auto tr2 = hn::Add(c, dv);
    const auto ti1 = hn::Add(b, a);
    const auto ti2 = hn::Sub(b, a);
    VStore(hn::Add(tr2, tr2), d, ch, ido - 1u + k);
    VStore(hn::Mul(vminus_sqrt2, hn::Sub(ti1, tr1)), d, ch, ido - 1u + k + l1ido);
    VStore(hn::Add(ti2, ti2), d, ch, ido - 1u + k + 2u * l1ido);
    VStore(hn::Mul(vminus_sqrt2, hn::Add(ti1, tr1)), d, ch, ido - 1u + k + 3u * l1ido);
  }
}

// RadB4 writing each output row in whole 64-byte lines; bit-identical to it.
// Each step runs two butterflies and carries one vector per block into the next
// line. Falls back to RadB4 unless vectors are 16 bytes and ido is a multiple
// of the 4 vectors of a line. After radb4_rows_ps of marton78/pffft.
template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void RadB4Lines(D d,
                             std::size_t ido,
                             std::size_t l1,
                             const T* HWY_RESTRICT cc,
                             T* HWY_RESTRICT ch,
                             const T* HWY_RESTRICT wa1,
                             const T* HWY_RESTRICT wa2,
                             const T* HWY_RESTRICT wa3) noexcept {
  if ((ido % 4u) != 0u || hn::Lanes(d) * sizeof(T) != 16u) {
    RadB4(d, ido, l1, cc, ch, wa1, wa2, wa3);
    return;
  }
  const auto vminus_sqrt2 = hn::Set(d, static_cast<T>(-detail::kSqrt2));
  const auto vtwo = hn::Set(d, static_cast<T>(2.0));
  const std::size_t l1ido = l1 * ido;

  for (std::size_t k = 0; k < l1ido; k += ido) {
    const std::size_t base = 4u * k;
    // the rows this butterfly row writes, one per output block
    const std::size_t o0 = k;
    const std::size_t o1 = k + l1ido;
    const std::size_t o2 = k + 2u * l1ido;
    const std::size_t o3 = k + 3u * l1ido;

    // element 0 of each row
    const auto a = VLoad(d, cc, base);
    const auto b = VLoad(d, cc, base + 4u * ido - 1u);
    const auto c = VLoad(d, cc, base + 2u * ido);
    const auto dv = VLoad(d, cc, base + 2u * ido - 1u);
    const auto t3 = hn::Mul(vtwo, dv);
    const auto t2 = hn::Add(a, b);
    const auto t1 = hn::Sub(a, b);
    const auto t4 = hn::Mul(vtwo, c);
    auto x0 = hn::Add(t2, t3);
    auto x1 = hn::Sub(t1, t4);
    auto x2 = hn::Sub(t2, t3);
    auto x3 = hn::Add(t1, t4);

    hn::VFromD<D> p0r, p0i, p1r, p1i, p2r, p2i, p3r, p3i;
    for (std::size_t i = 2u; i < ido - 2u; i += 4u) {
      hn::VFromD<D> q0r, q0i, q1r, q1i, q2r, q2i, q3r, q3i;
      hn::VFromD<D> wr1, wi1, wr2, wi2, wr3, wi3;
      StepTwiddle<0>(d, wa1 + i - 2u, wr1, wi1);
      StepTwiddle<0>(d, wa2 + i - 2u, wr2, wi2);
      StepTwiddle<0>(d, wa3 + i - 2u, wr3, wi3);
      RadB4Butterfly(d, cc, base, ido, i, wr1, wi1, wr2, wi2, wr3, wi3,
                     p0r, p0i, p1r, p1i, p2r, p2i, p3r, p3i);
      StepTwiddle<1>(d, wa1 + i - 2u, wr1, wi1);
      StepTwiddle<1>(d, wa2 + i - 2u, wr2, wi2);
      StepTwiddle<1>(d, wa3 + i - 2u, wr3, wi3);
      RadB4Butterfly(d, cc, base, ido, i + 2u, wr1, wi1, wr2, wi2, wr3, wi3,
                     q0r, q0i, q1r, q1i, q2r, q2i, q3r, q3i);
      // four whole lines, each written in one go
      VStore(x0, d, ch, o0 + i - 2u);
      VStore(p0r, d, ch, o0 + i - 1u);
      VStore(p0i, d, ch, o0 + i);
      VStore(q0r, d, ch, o0 + i + 1u);
      VStore(x1, d, ch, o1 + i - 2u);
      VStore(p1r, d, ch, o1 + i - 1u);
      VStore(p1i, d, ch, o1 + i);
      VStore(q1r, d, ch, o1 + i + 1u);
      VStore(x2, d, ch, o2 + i - 2u);
      VStore(p2r, d, ch, o2 + i - 1u);
      VStore(p2i, d, ch, o2 + i);
      VStore(q2r, d, ch, o2 + i + 1u);
      VStore(x3, d, ch, o3 + i - 2u);
      VStore(p3r, d, ch, o3 + i - 1u);
      VStore(p3i, d, ch, o3 + i);
      VStore(q3r, d, ch, o3 + i + 1u);
      x0 = q0i;
      x1 = q1i;
      x2 = q2i;
      x3 = q3i;
    }

    // The last pair, i = ido-2, and the element ido-1 close every line.
    hn::VFromD<D> wr1, wi1, wr2, wi2, wr3, wi3;
    // Compiler-only fence: without it the tail twiddle loads are hoisted out of
    // the row loop and one of them ends up spilled (f64x2, checked by the audit).
    std::atomic_signal_fence(std::memory_order_seq_cst);
    StepTwiddle<0>(d, wa1 + ido - 4u, wr1, wi1);
    StepTwiddle<0>(d, wa2 + ido - 4u, wr2, wi2);
    StepTwiddle<0>(d, wa3 + ido - 4u, wr3, wi3);
    RadB4Butterfly(d, cc, base, ido, ido - 2u, wr1, wi1, wr2, wi2, wr3, wi3,
                   p0r, p0i, p1r, p1i, p2r, p2i, p3r, p3i);
    const std::size_t i0 = base + ido;
    const auto lc = VLoad(d, cc, i0 - 1u);
    const auto ld = VLoad(d, cc, i0 + 2u * ido - 1u);
    const auto la = VLoad(d, cc, i0);
    const auto lb = VLoad(d, cc, i0 + 2u * ido);
    const auto tr1 = hn::Sub(lc, ld);
    const auto tr2 = hn::Add(lc, ld);
    const auto ti1 = hn::Add(lb, la);
    const auto ti2 = hn::Sub(lb, la);

    VStore(x0, d, ch, o0 + ido - 4u);
    VStore(p0r, d, ch, o0 + ido - 3u);
    VStore(p0i, d, ch, o0 + ido - 2u);
    VStore(hn::Add(tr2, tr2), d, ch, o0 + ido - 1u);
    VStore(x1, d, ch, o1 + ido - 4u);
    VStore(p1r, d, ch, o1 + ido - 3u);
    VStore(p1i, d, ch, o1 + ido - 2u);
    VStore(hn::Mul(vminus_sqrt2, hn::Sub(ti1, tr1)), d, ch, o1 + ido - 1u);
    VStore(x2, d, ch, o2 + ido - 4u);
    VStore(p2r, d, ch, o2 + ido - 3u);
    VStore(p2i, d, ch, o2 + ido - 2u);
    VStore(hn::Add(ti2, ti2), d, ch, o2 + ido - 1u);
    VStore(x3, d, ch, o3 + ido - 4u);
    VStore(p3r, d, ch, o3 + ido - 3u);
    VStore(p3i, d, ch, o3 + ido - 2u);
    VStore(hn::Mul(vminus_sqrt2, hn::Add(ti1, tr1)), d, ch, o3 + ido - 1u);
  }
}

template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void RadB5(D d,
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

  auto cc_idx = [ido](std::size_t a1, std::size_t a2, std::size_t a3) noexcept {
    return ((a3 - 1u) * 5u + (a2 - 1u)) * ido + (a1 - 1u);
  };
  auto ch_idx = [ido, l1](std::size_t a1, std::size_t a2, std::size_t a3) noexcept {
    return ((a3 - 1u) * l1 + (a2 - 1u)) * ido + (a1 - 1u);
  };

  for (std::size_t k = 1u; k <= l1; ++k) {
    const auto c1 = VLoad(d, cc, cc_idx(1u, 1u, k));
    const auto c3 = VLoad(d, cc, cc_idx(1u, 3u, k));
    const auto c5 = VLoad(d, cc, cc_idx(1u, 5u, k));
    const auto c2 = VLoad(d, cc, cc_idx(ido, 2u, k));
    const auto c4 = VLoad(d, cc, cc_idx(ido, 4u, k));
    const auto ti5 = hn::Add(c3, c3);
    const auto ti4 = hn::Add(c5, c5);
    const auto tr2 = hn::Add(c2, c2);
    const auto tr3 = hn::Add(c4, c4);
    VStore(hn::Add(c1, hn::Add(tr2, tr3)), d, ch, ch_idx(1u, k, 1u));
    const auto cr2 = hn::Add(c1, hn::MulAdd(vtr11, tr2, hn::Mul(vtr12, tr3)));
    const auto cr3 = hn::Add(c1, hn::MulAdd(vtr12, tr2, hn::Mul(vtr11, tr3)));
    const auto ci5 = hn::MulAdd(vti11, ti5, hn::Mul(vti12, ti4));
    const auto ci4 = hn::NegMulAdd(vti11, ti4, hn::Mul(vti12, ti5));
    VStore(hn::Sub(cr2, ci5), d, ch, ch_idx(1u, k, 2u));
    VStore(hn::Sub(cr3, ci4), d, ch, ch_idx(1u, k, 3u));
    VStore(hn::Add(cr3, ci4), d, ch, ch_idx(1u, k, 4u));
    VStore(hn::Add(cr2, ci5), d, ch, ch_idx(1u, k, 5u));
  }
  if (ido == 1u) return;

  const bool even = ((ido & 1u) == 0u);
  const std::size_t idp2 = ido + 2u;
  const std::size_t lanes = hn::Lanes(d);
  const std::size_t leg_in = ido * lanes, leg_out = l1 * ido * lanes;
  for (std::size_t k = 1u; k <= l1; ++k) {
    // Row bases plus element offsets: x86 scales an index by sizeof(T), not by a vector.
    const T* HWY_RESTRICT in = cc + (k - 1u) * 5u * ido * lanes;
    T* HWY_RESTRICT out = ch + (k - 1u) * ido * lanes;
    for (std::size_t i = 3u; i <= ido; i += 2u) {
      const std::size_t ic = idp2 - i;
      const std::size_t x = i * lanes, xc = ic * lanes;
      const auto c1r = hn::LoadU(d, in + x - 2u * lanes);
      const auto c1i = hn::LoadU(d, in + x - lanes);
      const auto c3r = hn::LoadU(d, in + 2u * leg_in + x - 2u * lanes);
      const auto c3i = hn::LoadU(d, in + 2u * leg_in + x - lanes);
      const auto c2r = hn::LoadU(d, in + leg_in + xc - 2u * lanes);
      const auto c2i = hn::LoadU(d, in + leg_in + xc - lanes);
      const auto c5r = hn::LoadU(d, in + 4u * leg_in + x - 2u * lanes);
      const auto c5i = hn::LoadU(d, in + 4u * leg_in + x - lanes);
      const auto c4r = hn::LoadU(d, in + 3u * leg_in + xc - 2u * lanes);
      const auto c4i = hn::LoadU(d, in + 3u * leg_in + xc - lanes);

      const auto ti5 = hn::Add(c3i, c2i);
      const auto ti2 = hn::Sub(c3i, c2i);
      const auto ti4 = hn::Add(c5i, c4i);
      const auto ti3 = hn::Sub(c5i, c4i);
      const auto tr5 = hn::Sub(c3r, c2r);
      const auto tr2 = hn::Add(c3r, c2r);
      const auto tr4 = hn::Sub(c5r, c4r);
      const auto tr3 = hn::Add(c5r, c4r);

      hn::StoreU(hn::Add(c1r, hn::Add(tr2, tr3)), d, out + x - 2u * lanes);
      hn::StoreU(hn::Add(c1i, hn::Add(ti2, ti3)), d, out + x - lanes);

      const auto cr2 = hn::Add(c1r, hn::MulAdd(vtr11, tr2, hn::Mul(vtr12, tr3)));
      const auto ci2 = hn::Add(c1i, hn::MulAdd(vtr11, ti2, hn::Mul(vtr12, ti3)));
      const auto cr3 = hn::Add(c1r, hn::MulAdd(vtr12, tr2, hn::Mul(vtr11, tr3)));
      const auto ci3 = hn::Add(c1i, hn::MulAdd(vtr12, ti2, hn::Mul(vtr11, ti3)));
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

      ComplexMul(d, dr2, di2, hn::Set(d, wa1[i - 3u]), hn::Set(d, wa1[i - 2u]), dr2, di2);
      ComplexMul(d, dr3, di3, hn::Set(d, wa2[i - 3u]), hn::Set(d, wa2[i - 2u]), dr3, di3);
      ComplexMul(d, dr4, di4, hn::Set(d, wa3[i - 3u]), hn::Set(d, wa3[i - 2u]), dr4, di4);
      ComplexMul(d, dr5, di5, hn::Set(d, wa4[i - 3u]), hn::Set(d, wa4[i - 2u]), dr5, di5);

      hn::StoreU(dr2, d, out + leg_out + x - 2u * lanes);
      hn::StoreU(di2, d, out + leg_out + x - lanes);
      hn::StoreU(dr3, d, out + 2u * leg_out + x - 2u * lanes);
      hn::StoreU(di3, d, out + 2u * leg_out + x - lanes);
      hn::StoreU(dr4, d, out + 3u * leg_out + x - 2u * lanes);
      hn::StoreU(di4, d, out + 3u * leg_out + x - lanes);
      hn::StoreU(dr5, d, out + 4u * leg_out + x - 2u * lanes);
      hn::StoreU(di5, d, out + 4u * leg_out + x - lanes);
    }
    if (even) {
      const auto q = VLoad(d, cc, cc_idx(ido, 5u, k));
      const auto a0 = VLoad(d, cc, cc_idx(ido, 1u, k));
      const auto b0 = VLoad(d, cc, cc_idx(1u, 2u, k));
      const auto a1 = VLoad(d, cc, cc_idx(ido, 3u, k));
      const auto b1 = VLoad(d, cc, cc_idx(1u, 4u, k));
      const auto r0 = hn::Add(a0, a0);
      const auto i0 = hn::Add(b0, b0);
      const auto r1 = hn::Add(a1, a1);
      const auto i1 = hn::Add(b1, b1);
      const auto p1 = hn::Add(q, hn::MulAdd(vtr12, r0, hn::Mul(vtr11, r1)));
      const auto p2 = hn::Add(q, hn::MulAdd(vtr11, r0, hn::Mul(vtr12, r1)));
      const auto s1 = hn::NegMulAdd(vti12, i0, hn::Mul(vminus_ti11, i1));
      const auto s2 = hn::NegMulAdd(vti11, i0, hn::Mul(vti12, i1));
      VStore(hn::Add(q, hn::Add(r0, r1)), d, ch, ch_idx(ido, k, 1u));
      VStore(hn::Sub(s1, p1), d, ch, ch_idx(ido, k, 2u));
      VStore(hn::Add(s2, p2), d, ch, ch_idx(ido, k, 3u));
      VStore(hn::Sub(s2, p2), d, ch, ch_idx(ido, k, 4u));
      VStore(hn::Add(s1, p1), d, ch, ch_idx(ido, k, 5u));
    }
  }
}

template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void RadB6(D d,
                        std::size_t l1,
                        const T* HWY_RESTRICT cc,
                        T* HWY_RESTRICT ch) noexcept {
  const auto vtwo = hn::Set(d, static_cast<T>(2.0));
  const auto vsqrt3 = hn::Set(d, static_cast<T>(1.7320508075688772935));
  for (std::size_t k = 0; k < l1; ++k) {
    const std::size_t base = 6u * k;
    const auto x0 = VLoad(d, cc, base + 0u);
    const auto r1 = VLoad(d, cc, base + 1u);
    const auto i1 = VLoad(d, cc, base + 2u);
    const auto r2 = VLoad(d, cc, base + 3u);
    const auto i2 = VLoad(d, cc, base + 4u);
    const auto x3 = VLoad(d, cc, base + 5u);

    const auto u0 = hn::MulAdd(vtwo, r2, x0);
    const auto a = hn::Sub(x0, r2);
    const auto b = hn::Mul(vsqrt3, i2);
    const auto v0 = hn::MulAdd(vtwo, r1, x3);
    const auto c = hn::Sub(x3, r1);
    const auto dv = hn::Mul(vsqrt3, i1);

    const auto u1 = hn::Add(a, b), u2 = hn::Sub(a, b);
    const auto v1 = hn::Sub(c, dv), v2 = hn::Add(c, dv);
    VStore(hn::Add(u0, v0), d, ch, k);
    VStore(hn::Sub(u0, v0), d, ch, k + 3u * l1);
    VStore(hn::Add(u1, v1), d, ch, k + 2u * l1);
    VStore(hn::Sub(u1, v1), d, ch, k + 5u * l1);
    VStore(hn::Add(u2, v2), d, ch, k + 4u * l1);
    VStore(hn::Sub(u2, v2), d, ch, k + l1);
  }
}

template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void RadB8(D d,
                        std::size_t l1,
                        const T* HWY_RESTRICT cc,
                        T* HWY_RESTRICT ch) noexcept {
  const auto vtwo = hn::Set(d, static_cast<T>(2.0));
  const auto vsqrt2 = hn::Set(d, static_cast<T>(detail::kSqrt2));
  for (std::size_t k = 0; k < l1; ++k) {
    const std::size_t base = 8u * k;
    const auto x0 = VLoad(d, cc, base + 0u);
    const auto r1 = VLoad(d, cc, base + 1u);
    const auto i1 = VLoad(d, cc, base + 2u);
    const auto r2 = VLoad(d, cc, base + 3u);
    const auto i2 = VLoad(d, cc, base + 4u);
    const auto r3 = VLoad(d, cc, base + 5u);
    const auto i3 = VLoad(d, cc, base + 6u);
    const auto x4 = VLoad(d, cc, base + 7u);

    const auto s = hn::Add(x0, x4), diff = hn::Sub(x0, x4);
    const auto r2x2 = hn::Mul(vtwo, r2), i2x2 = hn::Mul(vtwo, i2);
    const auto e0 = hn::Add(s, r2x2), e2 = hn::Sub(s, r2x2);
    const auto e1 = hn::Sub(diff, i2x2), e3 = hn::Add(diff, i2x2);
    const auto p = hn::Sub(r1, r3), q = hn::Add(i1, i3);
    const auto o0 = hn::Mul(vtwo, hn::Add(r1, r3));
    const auto o2 = hn::Mul(vtwo, hn::Sub(i3, i1));
    const auto o1 = hn::Mul(vsqrt2, hn::Sub(p, q));
    const auto o3 = hn::Mul(vsqrt2, hn::Add(p, q));

    VStore(hn::Add(e0, o0), d, ch, k);
    VStore(hn::Sub(e0, o0), d, ch, k + 4u * l1);
    VStore(hn::Add(e1, o1), d, ch, k + l1);
    VStore(hn::Sub(e1, o1), d, ch, k + 5u * l1);
    VStore(hn::Add(e2, o2), d, ch, k + 2u * l1);
    VStore(hn::Sub(e2, o2), d, ch, k + 6u * l1);
    VStore(hn::Sub(e3, o3), d, ch, k + 3u * l1);
    VStore(hn::Add(e3, o3), d, ch, k + 7u * l1);
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_KERNELS_RADICES_REAL_BWD_INL_HPP_
