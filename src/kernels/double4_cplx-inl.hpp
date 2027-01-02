// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Based on FFTPACKv4 by Paul N. Swarztrauber (NCAR, 1985).
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Complex double radices (2/3/4/5/6/8), fused/unfused finalize & preprocess,
// reorder, and driver over Double4Pair (logical 4-lane vector: 2 x CappedTag<double, 2>)
// for odd-v_2(N) sizes on 32-register AArch64 NEON.

#if defined(HWYMYPFFFT_KERNELS_DOUBLE4_CPLX_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYMYPFFFT_KERNELS_DOUBLE4_CPLX_INL_HPP_
#undef HWYMYPFFFT_KERNELS_DOUBLE4_CPLX_INL_HPP_
#else
#define HWYMYPFFFT_KERNELS_DOUBLE4_CPLX_INL_HPP_
#endif

#include <atomic>
#include <cstddef>
#include <cstring>

#include "hwymypffft/error.hpp"
#include "hwymypffft/plan.hpp"
#include "src/kernels/double4_real_fwd-inl.hpp"
#include "src/kernels/radices_cplx-inl.hpp"
#include "src/plan_setup.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

#if HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE

template <bool kPairs>
HWY_INLINE void D4LoadCplxH(Double2Tag d2, const double* ptr, std::size_t vec, std::size_t h,
                            Double2Vec& re, Double2Vec& im) noexcept {
  if constexpr (kPairs) {
    hn::LoadInterleaved2(d2, ptr + 4u * vec + 2u * h, re, im);
  } else {
    re = D4LoadH(d2, ptr, vec, h);
    im = D4LoadH(d2, ptr, vec + 1u, h);
  }
}

template <bool kPairs>
HWY_INLINE void D4StoreCplxH(Double2Tag d2, Double2Vec re, Double2Vec im, double* ptr,
                             std::size_t vec, std::size_t h) noexcept {
  if constexpr (kPairs) {
    hn::StoreInterleaved2(re, im, d2, ptr + 4u * vec + 2u * h);
  } else {
    D4StoreH(re, d2, ptr, vec, h);
    D4StoreH(im, d2, ptr, vec + 1u, h);
  }
}

template <int kFsign, typename D2 = Double2Tag>
HWY_NOINLINE void PassCplx2Double4(std::size_t ido, std::size_t l1,
                                   const double* HWY_RESTRICT cc, double* HWY_RESTRICT ch,
                                   const double* HWY_RESTRICT wa1) noexcept {
  const D2 d2;
  const std::size_t l1ido = l1 * ido, ido_s = 4u * ido, l1ido_s = 4u * l1ido;
  if (ido <= 2u) {
    for (std::size_t k = 0; k < l1ido; k += ido, ch += ido_s, cc += 2u * ido_s) {
      const Vec4D c0r = D4Load(d2, cc, 0u), c1r = D4Load(d2, cc, ido);
      const Vec4D c0i = D4Load(d2, cc, 1u), c1i = D4Load(d2, cc, ido + 1u);
      D4Store(D4Add(c0r, c1r), d2, ch, 0u);
      D4Store(D4Sub(c0r, c1r), d2, ch, l1ido);
      D4Store(D4Add(c0i, c1i), d2, ch, 1u);
      D4Store(D4Sub(c0i, c1i), d2, ch, l1ido + 1u);
    }
    return;
  }
  for (std::size_t k = 0; k < l1ido; k += ido, ch += ido_s, cc += 2u * ido_s) {
    for (std::size_t i = 0; i + 1u < ido; i += 2u) {
      const Double2Vec wr = hn::Set(d2, wa1[i]), wi = hn::Set(d2, wa1[i + 1u]);
      for (std::size_t h : {std::size_t{0}, std::size_t{2}}) {
        const Double2Vec c0r = D4LoadH(d2, cc, i, h), c1r = D4LoadH(d2, cc, i + ido, h);
        const Double2Vec c0i = D4LoadH(d2, cc, i + 1u, h), c1i = D4LoadH(d2, cc, i + ido + 1u, h);
        Double2Vec tr2 = hn::Sub(c0r, c1r), ti2 = hn::Sub(c0i, c1i);
        D4StoreH(hn::Add(c0r, c1r), d2, ch, i, h);
        D4StoreH(hn::Add(c0i, c1i), d2, ch, i + 1u, h);
        ComplexMulFsign<kFsign>(d2, tr2, ti2, wr, wi);
        D4StoreH(tr2, d2, ch + l1ido_s, i, h);
        D4StoreH(ti2, d2, ch + l1ido_s, i + 1u, h);
      }
    }
  }
}

template <int kFsign, typename D2 = Double2Tag>
HWY_NOINLINE void PassCplx3Double4(std::size_t ido, std::size_t l1,
                                   const double* HWY_RESTRICT cc, double* HWY_RESTRICT ch,
                                   const double* HWY_RESTRICT wa1,
                                   const double* HWY_RESTRICT wa2) noexcept {
  const D2 d2;
  const std::size_t l1ido = l1 * ido, ido_s = 4u * ido, l1ido_s = 4u * l1ido;
  const Double2Vec vtaur = hn::Set(d2, -0.5);
  const Double2Vec vtaui = hn::Set(d2, 0.86602540378443864676 * static_cast<double>(kFsign));
  for (std::size_t k = 0; k < l1ido; k += ido, cc += 3u * ido_s, ch += ido_s) {
    for (std::size_t i = 0; i + 1u < ido; i += 2u) {
      const Double2Vec w1r = hn::Set(d2, wa1[i]), w1i = hn::Set(d2, wa1[i + 1u]);
      const Double2Vec w2r = hn::Set(d2, wa2[i]), w2i = hn::Set(d2, wa2[i + 1u]);
      for (std::size_t h : {std::size_t{0}, std::size_t{2}}) {
        const Double2Vec c0r = D4LoadH(d2, cc, i, h), c0i = D4LoadH(d2, cc, i + 1u, h);
        const Double2Vec c1r = D4LoadH(d2, cc, i + ido, h), c1i = D4LoadH(d2, cc, i + ido + 1u, h);
        const Double2Vec c2r = D4LoadH(d2, cc, i + 2u * ido, h);
        const Double2Vec c2i = D4LoadH(d2, cc, i + 2u * ido + 1u, h);
        const Double2Vec tr2 = hn::Add(c1r, c2r), cr2 = hn::MulAdd(vtaur, tr2, c0r);
        D4StoreH(hn::Add(c0r, tr2), d2, ch, i, h);
        const Double2Vec ti2 = hn::Add(c1i, c2i), ci2 = hn::MulAdd(vtaur, ti2, c0i);
        D4StoreH(hn::Add(c0i, ti2), d2, ch, i + 1u, h);
        const Double2Vec cr3 = hn::Mul(vtaui, hn::Sub(c1r, c2r));
        const Double2Vec ci3 = hn::Mul(vtaui, hn::Sub(c1i, c2i));
        Double2Vec dr2 = hn::Sub(cr2, ci3), dr3 = hn::Add(cr2, ci3);
        Double2Vec di2 = hn::Add(ci2, cr3), di3 = hn::Sub(ci2, cr3);
        ComplexMulFsign<kFsign>(d2, dr2, di2, w1r, w1i);
        D4StoreH(dr2, d2, ch + l1ido_s, i, h);
        D4StoreH(di2, d2, ch + l1ido_s, i + 1u, h);
        ComplexMulFsign<kFsign>(d2, dr3, di3, w2r, w2i);
        D4StoreH(dr3, d2, ch + 2u * l1ido_s, i, h);
        D4StoreH(di3, d2, ch + 2u * l1ido_s, i + 1u, h);
      }
    }
  }
}

template <int kFsign, bool kPairsIn = false, bool kPairsOut = false, typename D2 = Double2Tag>
HWY_NOINLINE void PassCplx4Double4(std::size_t ido, std::size_t l1,
                                   const double* HWY_RESTRICT cc, double* HWY_RESTRICT ch,
                                   const double* HWY_RESTRICT wa1, const double* HWY_RESTRICT wa2,
                                   const double* HWY_RESTRICT wa3) noexcept {
  const D2 d2;
  const std::size_t l1ido = l1 * ido, ido_s = 4u * ido, l1ido_s = 4u * l1ido;
  if (ido == 2u) {
    for (std::size_t k = 0; k < l1ido; k += 2u, ch += 8u, cc += 32u) {
      for (std::size_t h : {std::size_t{0}, std::size_t{2}}) {
        Double2Vec c0r, c0i, c1r, c1i, c2r, c2i, c3r, c3i;
        D4LoadCplxH<kPairsIn>(d2, cc, 0u, h, c0r, c0i);
        D4LoadCplxH<kPairsIn>(d2, cc, 2u, h, c1r, c1i);
        D4LoadCplxH<kPairsIn>(d2, cc, 4u, h, c2r, c2i);
        D4LoadCplxH<kPairsIn>(d2, cc, 6u, h, c3r, c3i);
        const Double2Vec tr1 = hn::Sub(c0r, c2r), tr2 = hn::Add(c0r, c2r);
        const Double2Vec ti1 = hn::Sub(c0i, c2i), ti2 = hn::Add(c0i, c2i);
        const Double2Vec ti4 = hn::Sub(c1r, c3r), tr4 = hn::Sub(c3i, c1i);
        const Double2Vec tr3 = hn::Add(c1r, c3r), ti3 = hn::Add(c1i, c3i);
        D4StoreCplxH<kPairsOut>(d2, hn::Add(tr2, tr3), hn::Add(ti2, ti3), ch, 0u, h);
        D4StoreCplxH<kPairsOut>(d2, AddFsign<kFsign>(tr1, tr4), AddFsign<kFsign>(ti1, ti4),
                                ch + l1ido_s, 0u, h);
        D4StoreCplxH<kPairsOut>(d2, hn::Sub(tr2, tr3), hn::Sub(ti2, ti3), ch + 2u * l1ido_s, 0u,
                                h);
        D4StoreCplxH<kPairsOut>(d2, SubFsign<kFsign>(tr1, tr4), SubFsign<kFsign>(ti1, ti4),
                                ch + 3u * l1ido_s, 0u, h);
      }
    }
    return;
  }
  for (std::size_t k = 0; k < l1ido; k += ido, ch += ido_s, cc += 4u * ido_s) {
    for (std::size_t i = 0; i + 1u < ido; i += 2u) {
      const Double2Vec w1r = hn::Set(d2, wa1[i]), w1i = hn::Set(d2, wa1[i + 1u]);
      const Double2Vec w2r = hn::Set(d2, wa2[i]), w2i = hn::Set(d2, wa2[i + 1u]);
      const Double2Vec w3r = hn::Set(d2, wa3[i]), w3i = hn::Set(d2, wa3[i + 1u]);
      for (std::size_t h : {std::size_t{0}, std::size_t{2}}) {
        Double2Vec c0r, c0i, c1r, c1i, c2r, c2i, c3r, c3i;
        D4LoadCplxH<kPairsIn>(d2, cc, i, h, c0r, c0i);
        D4LoadCplxH<kPairsIn>(d2, cc, i + ido, h, c1r, c1i);
        D4LoadCplxH<kPairsIn>(d2, cc, i + 2u * ido, h, c2r, c2i);
        D4LoadCplxH<kPairsIn>(d2, cc, i + 3u * ido, h, c3r, c3i);
        const Double2Vec tr1 = hn::Sub(c0r, c2r), tr2 = hn::Add(c0r, c2r);
        const Double2Vec ti1 = hn::Sub(c0i, c2i), ti2 = hn::Add(c0i, c2i);
        const Double2Vec tr4 = hn::Sub(c3i, c1i), ti4 = hn::Sub(c1r, c3r);
        const Double2Vec tr3 = hn::Add(c1r, c3r), ti3 = hn::Add(c1i, c3i);
        D4StoreCplxH<kPairsOut>(d2, hn::Add(tr2, tr3), hn::Add(ti2, ti3), ch, i, h);
        Double2Vec o1r = AddFsign<kFsign>(tr1, tr4), o1i = AddFsign<kFsign>(ti1, ti4);
        ComplexMulFsign<kFsign>(d2, o1r, o1i, w1r, w1i);
        D4StoreCplxH<kPairsOut>(d2, o1r, o1i, ch + l1ido_s, i, h);
        Double2Vec o2r = hn::Sub(tr2, tr3), o2i = hn::Sub(ti2, ti3);
        ComplexMulFsign<kFsign>(d2, o2r, o2i, w2r, w2i);
        D4StoreCplxH<kPairsOut>(d2, o2r, o2i, ch + 2u * l1ido_s, i, h);
        Double2Vec o3r = SubFsign<kFsign>(tr1, tr4), o3i = SubFsign<kFsign>(ti1, ti4);
        ComplexMulFsign<kFsign>(d2, o3r, o3i, w3r, w3i);
        D4StoreCplxH<kPairsOut>(d2, o3r, o3i, ch + 3u * l1ido_s, i, h);
      }
    }
  }
}

template <int kFsign, typename D2 = Double2Tag>
HWY_NOINLINE void PassCplx5Double4(std::size_t ido, std::size_t l1,
                                   const double* HWY_RESTRICT cc, double* HWY_RESTRICT ch,
                                   const double* HWY_RESTRICT wa1, const double* HWY_RESTRICT wa2,
                                   const double* HWY_RESTRICT wa3,
                                   const double* HWY_RESTRICT wa4) noexcept {
  const D2 d2;
  const std::size_t l1ido = l1 * ido, ido_s = 4u * ido, l1ido_s = 4u * l1ido;
  const Double2Vec vtr11 = hn::Set(d2, 0.30901699437494742410);
  const Double2Vec vti11 = hn::Set(d2, 0.95105651629515357212 * static_cast<double>(kFsign));
  const Double2Vec vtr12 = hn::Set(d2, -0.80901699437494742410);
  const Double2Vec vti12 = hn::Set(d2, 0.58778525229247312917 * static_cast<double>(kFsign));
  for (std::size_t k = 0; k < l1; ++k, cc += 5u * ido_s, ch += ido_s) {
    for (std::size_t i = 0; i + 1u < ido; i += 2u) {
      for (std::size_t h : {std::size_t{0}, std::size_t{2}}) {
        const Double2Vec x1r = D4LoadH(d2, cc, i, h), x1i = D4LoadH(d2, cc, i + 1u, h);
        const Double2Vec x2r = D4LoadH(d2, cc, i + ido, h), x2i = D4LoadH(d2, cc, i + ido + 1u, h);
        const Double2Vec x3r = D4LoadH(d2, cc, i + 2u * ido, h);
        const Double2Vec x3i = D4LoadH(d2, cc, i + 2u * ido + 1u, h);
        const Double2Vec x4r = D4LoadH(d2, cc, i + 3u * ido, h);
        const Double2Vec x4i = D4LoadH(d2, cc, i + 3u * ido + 1u, h);
        const Double2Vec x5r = D4LoadH(d2, cc, i + 4u * ido, h);
        const Double2Vec x5i = D4LoadH(d2, cc, i + 4u * ido + 1u, h);
        const Double2Vec ti5 = hn::Sub(x2i, x5i), ti2 = hn::Add(x2i, x5i);
        const Double2Vec ti4 = hn::Sub(x3i, x4i), ti3 = hn::Add(x3i, x4i);
        const Double2Vec tr5 = hn::Sub(x2r, x5r), tr2 = hn::Add(x2r, x5r);
        const Double2Vec tr4 = hn::Sub(x3r, x4r), tr3 = hn::Add(x3r, x4r);
        D4StoreH(hn::Add(x1r, hn::Add(tr2, tr3)), d2, ch, i, h);
        D4StoreH(hn::Add(x1i, hn::Add(ti2, ti3)), d2, ch, i + 1u, h);
        const Double2Vec cr2 = hn::Add(x1r, hn::MulAdd(vtr11, tr2, hn::Mul(vtr12, tr3)));
        const Double2Vec ci2 = hn::Add(x1i, hn::MulAdd(vtr11, ti2, hn::Mul(vtr12, ti3)));
        const Double2Vec cr3 = hn::Add(x1r, hn::MulAdd(vtr12, tr2, hn::Mul(vtr11, tr3)));
        const Double2Vec ci3 = hn::Add(x1i, hn::MulAdd(vtr12, ti2, hn::Mul(vtr11, ti3)));
        const Double2Vec cr5 = hn::MulAdd(vti11, tr5, hn::Mul(vti12, tr4));
        const Double2Vec ci5 = hn::MulAdd(vti11, ti5, hn::Mul(vti12, ti4));
        const Double2Vec cr4 = hn::NegMulAdd(vti11, tr4, hn::Mul(vti12, tr5));
        const Double2Vec ci4 = hn::NegMulAdd(vti11, ti4, hn::Mul(vti12, ti5));
        Double2Vec dr3 = hn::Sub(cr3, ci4), dr4 = hn::Add(cr3, ci4);
        Double2Vec di3 = hn::Add(ci3, cr4), di4 = hn::Sub(ci3, cr4);
        Double2Vec dr5 = hn::Add(cr2, ci5), dr2 = hn::Sub(cr2, ci5);
        Double2Vec di5 = hn::Sub(ci2, cr5), di2 = hn::Add(ci2, cr5);
        ComplexMulFsign<kFsign>(d2, dr2, di2, hn::Set(d2, wa1[i]), hn::Set(d2, wa1[i + 1u]));
        D4StoreH(dr2, d2, ch + l1ido_s, i, h);
        D4StoreH(di2, d2, ch + l1ido_s, i + 1u, h);
        ComplexMulFsign<kFsign>(d2, dr3, di3, hn::Set(d2, wa2[i]), hn::Set(d2, wa2[i + 1u]));
        D4StoreH(dr3, d2, ch + 2u * l1ido_s, i, h);
        D4StoreH(di3, d2, ch + 2u * l1ido_s, i + 1u, h);
        ComplexMulFsign<kFsign>(d2, dr4, di4, hn::Set(d2, wa3[i]), hn::Set(d2, wa3[i + 1u]));
        D4StoreH(dr4, d2, ch + 3u * l1ido_s, i, h);
        D4StoreH(di4, d2, ch + 3u * l1ido_s, i + 1u, h);
        ComplexMulFsign<kFsign>(d2, dr5, di5, hn::Set(d2, wa4[i]), hn::Set(d2, wa4[i + 1u]));
        D4StoreH(dr5, d2, ch + 4u * l1ido_s, i, h);
        D4StoreH(di5, d2, ch + 4u * l1ido_s, i + 1u, h);
        // Compiler-only barrier prevents LLVM from interleaving h=2 loads across h=0 stores.
        if (h == 0u) std::atomic_signal_fence(std::memory_order_seq_cst);
      }
    }
  }
}

template <int kFsign, typename D2 = Double2Tag>
HWY_NOINLINE void PassCplx6Double4(std::size_t l1, const double* HWY_RESTRICT cc,
                                   double* HWY_RESTRICT ch) noexcept {
  const D2 d2;
  const std::size_t l1ido = 2u * l1, l1ido_s = 4u * l1ido;
  const Double2Vec vtaur = hn::Set(d2, -0.5);
  const Double2Vec vtaui = hn::Set(d2, 0.86602540378443864676);
  for (std::size_t k = 0; k < l1ido; k += 2u, cc += 48u, ch += 8u) {
    for (std::size_t h : {std::size_t{0}, std::size_t{2}}) {
      const Double2Vec x0r = D4LoadH(d2, cc, 0u, h), x0i = D4LoadH(d2, cc, 1u, h);
      const Double2Vec x1r = D4LoadH(d2, cc, 2u, h), x1i = D4LoadH(d2, cc, 3u, h);
      const Double2Vec x2r = D4LoadH(d2, cc, 4u, h), x2i = D4LoadH(d2, cc, 5u, h);
      const Double2Vec x3r = D4LoadH(d2, cc, 6u, h), x3i = D4LoadH(d2, cc, 7u, h);
      const Double2Vec x4r = D4LoadH(d2, cc, 8u, h), x4i = D4LoadH(d2, cc, 9u, h);
      const Double2Vec x5r = D4LoadH(d2, cc, 10u, h), x5i = D4LoadH(d2, cc, 11u, h);
      const Double2Vec s0r = hn::Add(x0r, x3r), s0i = hn::Add(x0i, x3i);
      const Double2Vec s1r = hn::Add(x2r, x5r), s1i = hn::Add(x2i, x5i);
      const Double2Vec s2r = hn::Add(x4r, x1r), s2i = hn::Add(x4i, x1i);
      const Double2Vec d0r = hn::Sub(x0r, x3r), d0i = hn::Sub(x0i, x3i);
      const Double2Vec d1r = hn::Sub(x2r, x5r), d1i = hn::Sub(x2i, x5i);
      const Double2Vec d2r = hn::Sub(x4r, x1r), d2i = hn::Sub(x4i, x1i);
      {
        const Double2Vec tr = hn::Add(s1r, s2r), ti = hn::Add(s1i, s2i);
        const Double2Vec cr = hn::MulAdd(vtaur, tr, s0r), ci = hn::MulAdd(vtaur, ti, s0i);
        const Double2Vec ur = hn::Mul(vtaui, hn::Sub(s1r, s2r));
        const Double2Vec ui = hn::Mul(vtaui, hn::Sub(s1i, s2i));
        D4StoreH(hn::Add(s0r, tr), d2, ch, 0u, h);
        D4StoreH(hn::Add(s0i, ti), d2, ch, 1u, h);
        D4StoreH(SubFsign<kFsign>(cr, ui), d2, ch + 4u * l1ido_s, 0u, h);
        D4StoreH(AddFsign<kFsign>(ci, ur), d2, ch + 4u * l1ido_s, 1u, h);
        D4StoreH(AddFsign<kFsign>(cr, ui), d2, ch + 2u * l1ido_s, 0u, h);
        D4StoreH(SubFsign<kFsign>(ci, ur), d2, ch + 2u * l1ido_s, 1u, h);
      }
      {
        const Double2Vec tr = hn::Add(d1r, d2r), ti = hn::Add(d1i, d2i);
        const Double2Vec cr = hn::MulAdd(vtaur, tr, d0r), ci = hn::MulAdd(vtaur, ti, d0i);
        const Double2Vec ur = hn::Mul(vtaui, hn::Sub(d1r, d2r));
        const Double2Vec ui = hn::Mul(vtaui, hn::Sub(d1i, d2i));
        D4StoreH(hn::Add(d0r, tr), d2, ch + 3u * l1ido_s, 0u, h);
        D4StoreH(hn::Add(d0i, ti), d2, ch + 3u * l1ido_s, 1u, h);
        D4StoreH(SubFsign<kFsign>(cr, ui), d2, ch + 1u * l1ido_s, 0u, h);
        D4StoreH(AddFsign<kFsign>(ci, ur), d2, ch + 1u * l1ido_s, 1u, h);
        D4StoreH(AddFsign<kFsign>(cr, ui), d2, ch + 5u * l1ido_s, 0u, h);
        D4StoreH(SubFsign<kFsign>(ci, ur), d2, ch + 5u * l1ido_s, 1u, h);
      }
      if (h == 0u) std::atomic_signal_fence(std::memory_order_seq_cst);
    }
  }
}

template <int kFsign, bool kPairsOut = false, typename D2 = Double2Tag>
HWY_NOINLINE void PassCplx8Double4(std::size_t l1, const double* HWY_RESTRICT cc,
                                   double* HWY_RESTRICT ch) noexcept {
  const D2 d2;
  const std::size_t l1ido = 2u * l1, l1ido_s = 4u * l1ido;
  const Double2Vec vk8 = hn::Set(d2, detail::kSqrt1_2), vnk8 = hn::Set(d2, -detail::kSqrt1_2);
  for (std::size_t k = 0; k < l1ido; k += 2u, cc += 64u, ch += 8u) {
    for (std::size_t h : {std::size_t{0}, std::size_t{2}}) {
      const Double2Vec x0r = D4LoadH(d2, cc, 0u, h), x0i = D4LoadH(d2, cc, 1u, h);
      const Double2Vec x1r = D4LoadH(d2, cc, 2u, h), x1i = D4LoadH(d2, cc, 3u, h);
      const Double2Vec x2r = D4LoadH(d2, cc, 4u, h), x2i = D4LoadH(d2, cc, 5u, h);
      const Double2Vec x3r = D4LoadH(d2, cc, 6u, h), x3i = D4LoadH(d2, cc, 7u, h);
      const Double2Vec x4r = D4LoadH(d2, cc, 8u, h), x4i = D4LoadH(d2, cc, 9u, h);
      const Double2Vec x5r = D4LoadH(d2, cc, 10u, h), x5i = D4LoadH(d2, cc, 11u, h);
      const Double2Vec x6r = D4LoadH(d2, cc, 12u, h), x6i = D4LoadH(d2, cc, 13u, h);
      const Double2Vec x7r = D4LoadH(d2, cc, 14u, h), x7i = D4LoadH(d2, cc, 15u, h);
      const Double2Vec s0r = hn::Add(x0r, x4r), s0i = hn::Add(x0i, x4i);
      const Double2Vec s1r = hn::Add(x1r, x5r), s1i = hn::Add(x1i, x5i);
      const Double2Vec s2r = hn::Add(x2r, x6r), s2i = hn::Add(x2i, x6i);
      const Double2Vec s3r = hn::Add(x3r, x7r), s3i = hn::Add(x3i, x7i);
      const Double2Vec d0r = hn::Sub(x0r, x4r), d0i = hn::Sub(x0i, x4i);
      Double2Vec d1r = hn::Sub(x1r, x5r), d1i = hn::Sub(x1i, x5i);
      const Double2Vec d2r = hn::Sub(x2r, x6r), d2i = hn::Sub(x2i, x6i);
      Double2Vec d3r = hn::Sub(x3r, x7r), d3i = hn::Sub(x3i, x7i);
      {
        const Double2Vec a = d1r, b = d1i;
        d1r = hn::Mul(vk8, SubFsign<kFsign>(a, b));
        d1i = hn::Mul(vk8, AddFsign<kFsign>(b, a));
      }
      {
        const Double2Vec a = d3r, b = d3i;
        d3r = hn::Mul(vnk8, AddFsign<kFsign>(a, b));
        d3i = hn::Mul(vnk8, SubFsign<kFsign>(b, a));
      }
      {
        const Double2Vec t1r = hn::Sub(s0r, s2r), t1i = hn::Sub(s0i, s2i);
        const Double2Vec t2r = hn::Add(s0r, s2r), t2i = hn::Add(s0i, s2i);
        const Double2Vec t4i = hn::Sub(s1r, s3r), t4r = hn::Sub(s3i, s1i);
        const Double2Vec t3r = hn::Add(s1r, s3r), t3i = hn::Add(s1i, s3i);
        D4StoreCplxH<kPairsOut>(d2, hn::Add(t2r, t3r), hn::Add(t2i, t3i), ch, 0u, h);
        D4StoreCplxH<kPairsOut>(d2, AddFsign<kFsign>(t1r, t4r), AddFsign<kFsign>(t1i, t4i),
                                ch + 2u * l1ido_s, 0u, h);
        D4StoreCplxH<kPairsOut>(d2, hn::Sub(t2r, t3r), hn::Sub(t2i, t3i), ch + 4u * l1ido_s, 0u,
                                h);
        D4StoreCplxH<kPairsOut>(d2, SubFsign<kFsign>(t1r, t4r), SubFsign<kFsign>(t1i, t4i),
                                ch + 6u * l1ido_s, 0u, h);
      }
      {
        const Double2Vec t1r = AddFsign<kFsign>(d0r, d2i), t1i = SubFsign<kFsign>(d0i, d2r);
        const Double2Vec t2r = SubFsign<kFsign>(d0r, d2i), t2i = AddFsign<kFsign>(d0i, d2r);
        const Double2Vec t4i = hn::Sub(d1r, d3r), t4r = hn::Sub(d3i, d1i);
        const Double2Vec t3r = hn::Add(d1r, d3r), t3i = hn::Add(d1i, d3i);
        D4StoreCplxH<kPairsOut>(d2, hn::Add(t2r, t3r), hn::Add(t2i, t3i), ch + 1u * l1ido_s, 0u,
                                h);
        D4StoreCplxH<kPairsOut>(d2, AddFsign<kFsign>(t1r, t4r), AddFsign<kFsign>(t1i, t4i),
                                ch + 3u * l1ido_s, 0u, h);
        D4StoreCplxH<kPairsOut>(d2, hn::Sub(t2r, t3r), hn::Sub(t2i, t3i), ch + 5u * l1ido_s, 0u,
                                h);
        D4StoreCplxH<kPairsOut>(d2, SubFsign<kFsign>(t1r, t4r), SubFsign<kFsign>(t1i, t4i),
                                ch + 7u * l1ido_s, 0u, h);
      }
      if (h == 0u) std::atomic_signal_fence(std::memory_order_seq_cst);
    }
  }
}

template <bool kOrdered>
HWY_INLINE void CplxFinalizeHalfD2(Double2Tag d2, Double2Vec r0, Double2Vec r1, Double2Vec r2,
                                   Double2Vec r3, Double2Vec i0, Double2Vec i1, Double2Vec i2,
                                   Double2Vec i3, const double* HWY_RESTRICT eb,
                                   double* HWY_RESTRICT out, std::size_t b, std::size_t dk,
                                   std::size_t lane_off) noexcept {
  ComplexMul(d2, r1, i1, hn::LoadU(d2, eb + 0u + lane_off), hn::LoadU(d2, eb + 4u + lane_off), r1,
             i1);
  ComplexMul(d2, r2, i2, hn::LoadU(d2, eb + 8u + lane_off), hn::LoadU(d2, eb + 12u + lane_off), r2,
             i2);
  ComplexMul(d2, r3, i3, hn::LoadU(d2, eb + 16u + lane_off), hn::LoadU(d2, eb + 20u + lane_off), r3,
             i3);
  const Double2Vec sr0 = hn::Add(r0, r2), dr0 = hn::Sub(r0, r2);
  const Double2Vec sr1 = hn::Add(r1, r3), dr1 = hn::Sub(r1, r3);
  const Double2Vec si0 = hn::Add(i0, i2), di0 = hn::Sub(i0, i2);
  const Double2Vec si1 = hn::Add(i1, i3), di1 = hn::Sub(i1, i3);
  const auto emit = [&](Double2Vec re, Double2Vec im, std::size_t q) {
    if constexpr (kOrdered) {
      hn::StoreInterleaved2(re, im, d2, out + 8u * (b + q * dk) + 2u * lane_off);
    } else {
      D4StoreH(re, d2, out, 8u * b + 2u * q, lane_off);
      D4StoreH(im, d2, out, 8u * b + 2u * q + 1u, lane_off);
    }
  };
  emit(hn::Add(sr0, sr1), hn::Add(si0, si1), 0u);
  emit(hn::Add(dr0, di1), hn::Sub(di0, dr1), 1u);
  emit(hn::Sub(sr0, sr1), hn::Sub(si0, si1), 2u);
  emit(hn::Sub(dr0, di1), hn::Add(di0, dr1), 3u);
}

template <bool kOrdered, typename D2 = Double2Tag>
HWY_NOINLINE void CplxFinalizeDouble4(std::size_t ncvec, const double* HWY_RESTRICT in,
                                      double* HWY_RESTRICT out,
                                      const double* HWY_RESTRICT e) noexcept {
  const D2 d2;
  const std::size_t dk = ncvec / 4u;
  for (std::size_t b = 0; b < dk; ++b) {
    const double* inb = in + 32u * b;
    const double* eb = e + 24u * b;
    Vec4D r0 = D4Load(d2, inb, 0u), r1 = D4Load(d2, inb, 2u);
    Vec4D r2 = D4Load(d2, inb, 4u), r3 = D4Load(d2, inb, 6u);
    D4Transpose4x4(d2, r0, r1, r2, r3);
    Vec4D i0 = D4Load(d2, inb, 1u), i1 = D4Load(d2, inb, 3u);
    Vec4D i2 = D4Load(d2, inb, 5u), i3 = D4Load(d2, inb, 7u);
    D4Transpose4x4(d2, i0, i1, i2, i3);
    CplxFinalizeHalfD2<kOrdered>(d2, r0.lo, r1.lo, r2.lo, r3.lo, i0.lo, i1.lo, i2.lo, i3.lo, eb,
                                 out, b, dk, 0u);
    std::atomic_signal_fence(std::memory_order_seq_cst);
    CplxFinalizeHalfD2<kOrdered>(d2, r0.hi, r1.hi, r2.hi, r3.hi, i0.hi, i1.hi, i2.hi, i3.hi, eb,
                                 out, b, dk, 2u);
  }
}

template <bool kOrdered, typename D2 = Double2Tag>
HWY_NOINLINE void CplxPreprocessDouble4(std::size_t ncvec, const double* HWY_RESTRICT in,
                                        double* HWY_RESTRICT out,
                                        const double* HWY_RESTRICT e) noexcept {
  const D2 d2;
  const std::size_t dk = ncvec / 4u;
  for (std::size_t b = 0; b < dk; ++b) {
    const double* eb = e + 24u * b;
    double* outb = out + 32u * b;
    for (std::size_t lane_off : {std::size_t{0}, std::size_t{2}}) {
      Double2Vec a0, b0, a1, b1, a2, b2, a3, b3;
      const auto load_q = [&](std::size_t q, Double2Vec& re, Double2Vec& im) {
        if constexpr (kOrdered) {
          hn::LoadInterleaved2(d2, in + 8u * (b + q * dk) + 2u * lane_off, re, im);
        } else {
          re = D4LoadH(d2, in, 8u * b + 2u * q, lane_off);
          im = D4LoadH(d2, in, 8u * b + 2u * q + 1u, lane_off);
        }
      };
      load_q(0u, a0, b0);
      load_q(1u, a1, b1);
      load_q(2u, a2, b2);
      load_q(3u, a3, b3);
      const Double2Vec sr0 = hn::Add(a0, a2), dr0 = hn::Sub(a0, a2);
      const Double2Vec sr1 = hn::Add(a1, a3), dr1 = hn::Sub(a1, a3);
      const Double2Vec si0 = hn::Add(b0, b2), di0 = hn::Sub(b0, b2);
      const Double2Vec si1 = hn::Add(b1, b3), di1 = hn::Sub(b1, b3);
      Double2Vec r0 = hn::Add(sr0, sr1), i0 = hn::Add(si0, si1);
      Double2Vec r1 = hn::Sub(dr0, di1), i1 = hn::Add(di0, dr1);
      Double2Vec r2 = hn::Sub(sr0, sr1), i2 = hn::Sub(si0, si1);
      Double2Vec r3 = hn::Add(dr0, di1), i3 = hn::Sub(di0, dr1);
      ComplexMulConj(d2, r1, i1, hn::LoadU(d2, eb + 0u + lane_off),
                     hn::LoadU(d2, eb + 4u + lane_off), r1, i1);
      ComplexMulConj(d2, r2, i2, hn::LoadU(d2, eb + 8u + lane_off),
                     hn::LoadU(d2, eb + 12u + lane_off), r2, i2);
      ComplexMulConj(d2, r3, i3, hn::LoadU(d2, eb + 16u + lane_off),
                     hn::LoadU(d2, eb + 20u + lane_off), r3, i3);
      const std::size_t r0v = (lane_off == 0u) ? 0u : 4u;
      const std::size_t r1v = (lane_off == 0u) ? 2u : 6u;
      D4Store({hn::InterleaveLower(d2, r0, r1), hn::InterleaveLower(d2, r2, r3)}, d2, outb, r0v);
      D4Store({hn::InterleaveLower(d2, i0, i1), hn::InterleaveLower(d2, i2, i3)}, d2, outb,
              r0v + 1u);
      D4Store({hn::InterleaveUpper(d2, r0, r1), hn::InterleaveUpper(d2, r2, r3)}, d2, outb, r1v);
      D4Store({hn::InterleaveUpper(d2, i0, i1), hn::InterleaveUpper(d2, i2, i3)}, d2, outb,
              r1v + 1u);
    }
  }
}

template <typename D2 = Double2Tag>
HWY_NOINLINE Status RunReorderCplxDouble4(const double* HWY_RESTRICT in, double* HWY_RESTRICT out,
                                          std::size_t n, Direction dir) noexcept {
  const D2 d2;
  const std::size_t ncvec = n / 4u, dk = ncvec / 4u;
  if (dir == Direction::kForward) {
    for (std::size_t k = 0; k < ncvec; ++k) {
      const std::size_t kk = (k / 4u) + (k % 4u) * dk;
      D4StoreInterleaved2(d2, D4Load(d2, in, 2u * k), D4Load(d2, in, 2u * k + 1u), out + 8u * kk);
    }
  } else {
    for (std::size_t k = 0; k < ncvec; ++k) {
      const std::size_t kk = (k / 4u) + (k % 4u) * dk;
      Vec4D re, im;
      D4LoadInterleaved2(d2, in + 8u * kk, re, im);
      D4Store(re, d2, out, 2u * k);
      D4Store(im, d2, out, 2u * k + 1u);
    }
  }
  return Status::kOk;
}

template <int kFsign>
HWY_INLINE double* RunComplexPassesDouble4(std::size_t nf, const detail::PassGeom* passes,
                                           const double* input_readonly, double* work1,
                                           double* work2, const double* twiddles,
                                           bool from_pairs, bool to_pairs) noexcept {
  const double* in = input_readonly;
  double* out = (from_pairs || in == work2) ? work1 : work2;
  for (std::size_t k = 0; k < nf; ++k) {
    const std::size_t idot = 2u * passes[k].ido, l1 = passes[k].l1;
    const double* wa = twiddles + passes[k].wa_offset;
    if (from_pairs && k == 0u) {
      PassCplx4Double4<kFsign, true, false>(idot, l1, in, out, wa, wa + idot, wa + 2u * idot);
    } else if (to_pairs && k + 1u == nf && passes[k].ip == 4u) {
      PassCplx4Double4<kFsign, false, true>(idot, l1, in, out, wa, wa + idot, wa + 2u * idot);
    } else if (to_pairs && k + 1u == nf) {
      PassCplx8Double4<kFsign, true>(l1, in, out);
    } else {
      switch (passes[k].ip) {
        case 8: PassCplx8Double4<kFsign, false>(l1, in, out); break;
        case 6: PassCplx6Double4<kFsign>(l1, in, out); break;
        case 5:
          PassCplx5Double4<kFsign>(idot, l1, in, out, wa, wa + idot, wa + 2u * idot,
                                   wa + 3u * idot);
          break;
        case 4:
          PassCplx4Double4<kFsign, false, false>(idot, l1, in, out, wa, wa + idot, wa + 2u * idot);
          break;
        case 3: PassCplx3Double4<kFsign>(idot, l1, in, out, wa, wa + idot); break;
        case 2: PassCplx2Double4<kFsign>(idot, l1, in, out, wa); break;
        default: break;
      }
    }
    if (out == work2) {
      out = work1;
      in = work2;
    } else {
      out = work2;
      in = work1;
    }
  }
  return const_cast<double*>(in);
}

HWY_INLINE Status TransformComplexDouble4(const double* input, double* output, double* scratch,
                                          const double* e_twiddles, const double* pass_twiddles,
                                          std::size_t n, std::size_t ncvec, std::size_t nf,
                                          const detail::PassGeom* passes, Direction dir,
                                          bool ordered) noexcept {
  const Double2Tag d2;
  const bool nf_odd = (nf & 1u) != 0u;
  double* buff[2] = {output, scratch};
  int ib = 0;
  if (dir == Direction::kForward) {
    ib = nf_odd ? 0 : 1;
    const bool from_pairs = FirstPassReadsPairs(nf, passes) && input != buff[!ib];
    double* tmp = buff[ib];
    for (std::size_t k = 0; !from_pairs && k < ncvec; ++k) {
      Vec4D re, im;
      D4LoadInterleaved2(d2, input + 8u * k, re, im);
      D4Store(re, d2, tmp, 2u * k);
      D4Store(im, d2, tmp, 2u * k + 1u);
    }
    double* res = RunComplexPassesDouble4<-1>(nf, passes, from_pairs ? input : tmp, buff[!ib],
                                              buff[ib], pass_twiddles, from_pairs, false);
    ib = (res == buff[0]) ? 0 : 1;
    if (ordered) {
      CplxFinalizeDouble4<true>(ncvec, buff[ib], buff[!ib], e_twiddles);
    } else {
      CplxFinalizeDouble4<false>(ncvec, buff[ib], buff[!ib], e_twiddles);
    }
    ib = !ib;
  } else {
    ib = nf_odd ? 1 : 0;
    if (input == buff[ib]) ib = !ib;
    if (ordered) {
      CplxPreprocessDouble4<true>(ncvec, input, buff[ib], e_twiddles);
    } else {
      CplxPreprocessDouble4<false>(ncvec, input, buff[ib], e_twiddles);
    }
    const bool to_pairs = LastPassWritesPairs(nf, passes);
    double* res =
        RunComplexPassesDouble4<+1>(nf, passes, buff[ib], buff[0], buff[1], pass_twiddles, false,
                                    to_pairs);
    ib = (res == buff[0]) ? 0 : 1;
    for (std::size_t k = 0; !to_pairs && k < ncvec; ++k) {
      D4StoreInterleaved2(d2, D4Load(d2, buff[ib], 2u * k), D4Load(d2, buff[ib], 2u * k + 1u),
                          buff[ib] + 8u * k);
    }
  }
  if (buff[ib] != output) std::memcpy(output, buff[ib], 2u * n * sizeof(double));
  return Status::kOk;
}

#endif  // HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_KERNELS_DOUBLE4_CPLX_INL_HPP_
