// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Based on FFTPACKv4 by Paul N. Swarztrauber (NCAR, 1985).
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Complex 2D Cooley-Tukey finalize / preprocess combine passes (direct port of
// marton78/pffft CPLX_FINALIZE / CPLX_PREPROCESS) for lanes = 1, 2, 4, 8 in
// registers and VLA-safe L1-tiled fallback for lanes >= 16.

#if defined(HWYMYPFFFT_KERNELS_FINALIZE_CPLX_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYMYPFFFT_KERNELS_FINALIZE_CPLX_INL_HPP_
#undef HWYMYPFFFT_KERNELS_FINALIZE_CPLX_INL_HPP_
#else
#define HWYMYPFFFT_KERNELS_FINALIZE_CPLX_INL_HPP_
#endif

#include <cstddef>

#include "src/kernels/simd_ops-inl.hpp"
#include "src/plan_setup.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// In-register 8-point complex DFT across 8 vector pairs (kFsign = -1 fwd, +1 bwd).
template <int kFsign, class D, class V = hn::VFromD<D>, typename T = hn::TFromD<D>>
HWY_INLINE void Dft8InReg(D d,
                          V& x0r, V& x0i, V& x1r, V& x1i,
                          V& x2r, V& x2i, V& x3r, V& x3i,
                          V& x4r, V& x4i, V& x5r, V& x5i,
                          V& x6r, V& x6i, V& x7r, V& x7i) noexcept {
  const auto vk8 = hn::Set(d, static_cast<T>(detail::kSqrt1_2));
  const auto vnk8 = hn::Set(d, static_cast<T>(-detail::kSqrt1_2));

  const V s0r = hn::Add(x0r, x4r), s0i = hn::Add(x0i, x4i);
  const V s1r = hn::Add(x1r, x5r), s1i = hn::Add(x1i, x5i);
  const V s2r = hn::Add(x2r, x6r), s2i = hn::Add(x2i, x6i);
  const V s3r = hn::Add(x3r, x7r), s3i = hn::Add(x3i, x7i);
  const V d0r = hn::Sub(x0r, x4r), d0i = hn::Sub(x0i, x4i);
  V d1r = hn::Sub(x1r, x5r), d1i = hn::Sub(x1i, x5i);
  const V d2r = hn::Sub(x2r, x6r), d2i = hn::Sub(x2i, x6i);
  V d3r = hn::Sub(x3r, x7r), d3i = hn::Sub(x3i, x7i);

  {
    const V a = d1r, b = d1i;
    d1r = hn::Mul(vk8, SubFsign<kFsign>(a, b));
    d1i = hn::Mul(vk8, AddFsign<kFsign>(b, a));
  }
  {
    const V a = d3r, b = d3i;
    d3r = hn::Mul(vnk8, AddFsign<kFsign>(a, b));
    d3i = hn::Mul(vnk8, SubFsign<kFsign>(b, a));
  }

  {
    const V t1r = hn::Sub(s0r, s2r), t1i = hn::Sub(s0i, s2i);
    const V t2r = hn::Add(s0r, s2r), t2i = hn::Add(s0i, s2i);
    const V t4i = hn::Sub(s1r, s3r), t4r = hn::Sub(s3i, s1i);
    const V t3r = hn::Add(s1r, s3r), t3i = hn::Add(s1i, s3i);
    x0r = hn::Add(t2r, t3r);          x0i = hn::Add(t2i, t3i);
    x2r = AddFsign<kFsign>(t1r, t4r); x2i = AddFsign<kFsign>(t1i, t4i);
    x4r = hn::Sub(t2r, t3r);          x4i = hn::Sub(t2i, t3i);
    x6r = SubFsign<kFsign>(t1r, t4r); x6i = SubFsign<kFsign>(t1i, t4i);
  }
  {
    const V t1r = AddFsign<kFsign>(d0r, d2i), t1i = SubFsign<kFsign>(d0i, d2r);
    const V t2r = SubFsign<kFsign>(d0r, d2i), t2i = AddFsign<kFsign>(d0i, d2r);
    const V t4i = hn::Sub(d1r, d3r), t4r = hn::Sub(d3i, d1i);
    const V t3r = hn::Add(d1r, d3r), t3i = hn::Add(d1i, d3i);
    x1r = hn::Add(t2r, t3r);          x1i = hn::Add(t2i, t3i);
    x3r = AddFsign<kFsign>(t1r, t4r); x3i = AddFsign<kFsign>(t1i, t4i);
    x5r = hn::Sub(t2r, t3r);          x5i = hn::Sub(t2i, t3i);
    x7r = SubFsign<kFsign>(t1r, t4r); x7i = SubFsign<kFsign>(t1i, t4i);
  }
}

// Generic VLA-safe size-W radix-2 Cooley-Tukey DFT across W rows of W-lane vectors
// stored in `tr[row*W ..]` and `ti[row*W ..]` (pre-allocated aligned tile_scratch).
// Uses precomputed `w_twiddles` (2*W pairs of cos/sin at 2*pi*m/(2*W)) so zero
// trigonometric calls occur during transform execution.
template <int kFsign, class D, typename T = hn::TFromD<D>>
HWY_INLINE void DftWideInTile(D d,
                              T* HWY_RESTRICT tr,
                              T* HWY_RESTRICT ti,
                              const double* HWY_RESTRICT w_twiddles) noexcept {
  const std::size_t w = hn::Lanes(d);
  const std::size_t period = 2u * w;
  for (std::size_t i = 1u, j = 0u; i < w; ++i) {
    std::size_t bit = w >> 1u;
    for (; (j & bit) != 0u; bit >>= 1u) j ^= bit;
    j ^= bit;
    if (i < j) {
      const auto ri = VLoad(d, tr, i), rj = VLoad(d, tr, j);
      const auto ii = VLoad(d, ti, i), ij = VLoad(d, ti, j);
      VStore(rj, d, tr, i); VStore(ri, d, tr, j);
      VStore(ij, d, ti, i); VStore(ii, d, ti, j);
    }
  }
  for (std::size_t len = 2u; len <= w; len <<= 1u) {
    const std::size_t half = len >> 1u;
    const std::size_t step = period / len;
    for (std::size_t start = 0u; start < w; start += len) {
      for (std::size_t k = 0u; k < half; ++k) {
        const std::size_t idx = k * step;
        const T c_val = static_cast<T>(w_twiddles[2u * idx + 0u]);
        const T s_val = static_cast<T>(w_twiddles[2u * idx + 1u]);
        const auto vc = hn::Set(d, c_val);
        const auto vs = hn::Set(d, (kFsign < 0) ? -s_val : s_val);
        const auto ur = VLoad(d, tr, start + k);
        const auto ui = VLoad(d, ti, start + k);
        auto vr = VLoad(d, tr, start + k + half);
        auto vi = VLoad(d, ti, start + k + half);
        ComplexMul(d, vr, vi, vc, vs, vr, vi);
        VStore(hn::Add(ur, vr), d, tr, start + k);
        VStore(hn::Add(ui, vi), d, ti, start + k);
        VStore(hn::Sub(ur, vr), d, tr, start + k + half);
        VStore(hn::Sub(ui, vi), d, ti, start + k + half);
      }
    }
  }
}

template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void CplxFinalize(D d,
                               std::size_t ncvec,
                               const T* HWY_RESTRICT in,
                               T* HWY_RESTRICT out,
                               const T* HWY_RESTRICT e,
                               const double* HWY_RESTRICT w_twiddles,
                               T* HWY_RESTRICT tile_scratch) noexcept {
  const std::size_t w = hn::Lanes(d);
  if (w == 1u) {
    for (std::size_t k = 0; k < 2u * ncvec; ++k) out[k] = in[k];
    return;
  }
  const std::size_t dk = ncvec / w;

  if constexpr (hn::MaxLanes(D{}) >= 2u) {
  if (w == 2u) {
    for (std::size_t b = 0; b < dk; ++b) {
      const std::size_t base = 4u * b, eb = 2u * b;
      auto r0 = VLoad(d, in, base + 0u), i0 = VLoad(d, in, base + 1u);
      auto r1 = VLoad(d, in, base + 2u), i1 = VLoad(d, in, base + 3u);
      Transpose2x2(d, r0, r1);
      Transpose2x2(d, i0, i1);
      ComplexMul(d, r1, i1, VLoad(d, e, eb + 0u), VLoad(d, e, eb + 1u), r1, i1);
      VStore(hn::Add(r0, r1), d, out, base + 0u);
      VStore(hn::Add(i0, i1), d, out, base + 1u);
      VStore(hn::Sub(r0, r1), d, out, base + 2u);
      VStore(hn::Sub(i0, i1), d, out, base + 3u);
    }
    return;
  }
  }

  if constexpr (hn::MaxLanes(D{}) >= 4u) {
  if (w == 4u) {
    for (std::size_t b = 0; b < dk; ++b) {
      const std::size_t base = 8u * b, eb = 6u * b;
      auto r0 = VLoad(d, in, base + 0u), i0 = VLoad(d, in, base + 1u);
      auto r1 = VLoad(d, in, base + 2u), i1 = VLoad(d, in, base + 3u);
      auto r2 = VLoad(d, in, base + 4u), i2 = VLoad(d, in, base + 5u);
      auto r3 = VLoad(d, in, base + 6u), i3 = VLoad(d, in, base + 7u);
      Transpose4x4(d, r0, r1, r2, r3);
      Transpose4x4(d, i0, i1, i2, i3);
      ComplexMul(d, r1, i1, VLoad(d, e, eb + 0u), VLoad(d, e, eb + 1u), r1, i1);
      ComplexMul(d, r2, i2, VLoad(d, e, eb + 2u), VLoad(d, e, eb + 3u), r2, i2);
      ComplexMul(d, r3, i3, VLoad(d, e, eb + 4u), VLoad(d, e, eb + 5u), r3, i3);
      const auto sr0 = hn::Add(r0, r2), dr0 = hn::Sub(r0, r2);
      const auto sr1 = hn::Add(r1, r3), dr1 = hn::Sub(r1, r3);
      const auto si0 = hn::Add(i0, i2), di0 = hn::Sub(i0, i2);
      const auto si1 = hn::Add(i1, i3), di1 = hn::Sub(i1, i3);
      VStore(hn::Add(sr0, sr1), d, out, base + 0u);
      VStore(hn::Add(si0, si1), d, out, base + 1u);
      VStore(hn::Add(dr0, di1), d, out, base + 2u);
      VStore(hn::Sub(di0, dr1), d, out, base + 3u);
      VStore(hn::Sub(sr0, sr1), d, out, base + 4u);
      VStore(hn::Sub(si0, si1), d, out, base + 5u);
      VStore(hn::Sub(dr0, di1), d, out, base + 6u);
      VStore(hn::Add(di0, dr1), d, out, base + 7u);
    }
    return;
  }
  }

  if constexpr (hn::MaxLanes(D{}) >= 8u) {
  if (w == 8u) {
    for (std::size_t b = 0; b < dk; ++b) {
      const std::size_t base = 16u * b, eb = 14u * b;
      auto r0 = VLoad(d, in, base + 0u),  i0 = VLoad(d, in, base + 1u);
      auto r1 = VLoad(d, in, base + 2u),  i1 = VLoad(d, in, base + 3u);
      auto r2 = VLoad(d, in, base + 4u),  i2 = VLoad(d, in, base + 5u);
      auto r3 = VLoad(d, in, base + 6u),  i3 = VLoad(d, in, base + 7u);
      auto r4 = VLoad(d, in, base + 8u),  i4 = VLoad(d, in, base + 9u);
      auto r5 = VLoad(d, in, base + 10u), i5 = VLoad(d, in, base + 11u);
      auto r6 = VLoad(d, in, base + 12u), i6 = VLoad(d, in, base + 13u);
      auto r7 = VLoad(d, in, base + 14u), i7 = VLoad(d, in, base + 15u);
      Transpose8x8(d, r0, r1, r2, r3, r4, r5, r6, r7);
      Transpose8x8(d, i0, i1, i2, i3, i4, i5, i6, i7);
      ComplexMul(d, r1, i1, VLoad(d, e, eb + 0u),  VLoad(d, e, eb + 1u),  r1, i1);
      ComplexMul(d, r2, i2, VLoad(d, e, eb + 2u),  VLoad(d, e, eb + 3u),  r2, i2);
      ComplexMul(d, r3, i3, VLoad(d, e, eb + 4u),  VLoad(d, e, eb + 5u),  r3, i3);
      ComplexMul(d, r4, i4, VLoad(d, e, eb + 6u),  VLoad(d, e, eb + 7u),  r4, i4);
      ComplexMul(d, r5, i5, VLoad(d, e, eb + 8u),  VLoad(d, e, eb + 9u),  r5, i5);
      ComplexMul(d, r6, i6, VLoad(d, e, eb + 10u), VLoad(d, e, eb + 11u), r6, i6);
      ComplexMul(d, r7, i7, VLoad(d, e, eb + 12u), VLoad(d, e, eb + 13u), r7, i7);
      Dft8InReg<-1>(d, r0, i0, r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7);
      VStore(r0, d, out, base + 0u);  VStore(i0, d, out, base + 1u);
      VStore(r1, d, out, base + 2u);  VStore(i1, d, out, base + 3u);
      VStore(r2, d, out, base + 4u);  VStore(i2, d, out, base + 5u);
      VStore(r3, d, out, base + 6u);  VStore(i3, d, out, base + 7u);
      VStore(r4, d, out, base + 8u);  VStore(i4, d, out, base + 9u);
      VStore(r5, d, out, base + 10u); VStore(i5, d, out, base + 11u);
      VStore(r6, d, out, base + 12u); VStore(i6, d, out, base + 13u);
      VStore(r7, d, out, base + 14u); VStore(i7, d, out, base + 15u);
    }
    return;
  }
  }

  T* tr = tile_scratch;
  T* ti = tile_scratch + w * w;
  for (std::size_t b = 0; b < dk; ++b) {
    const std::size_t base = 2u * w * b, eb = 2u * (w - 1u) * b;
    for (std::size_t j = 0; j < w; ++j) {
      const T* src_r = in + (base + 2u * j) * w;
      const T* src_i = in + (base + 2u * j + 1u) * w;
      for (std::size_t c = 0; c < w; ++c) {
        tr[c * w + j] = src_r[c];
        ti[c * w + j] = src_i[c];
      }
    }
    for (std::size_t c = 1u; c < w; ++c) {
      auto rc = VLoad(d, tr, c), ic = VLoad(d, ti, c);
      ComplexMul(d, rc, ic, VLoad(d, e, eb + 2u * (c - 1u)),
                 VLoad(d, e, eb + 2u * (c - 1u) + 1u), rc, ic);
      VStore(rc, d, tr, c); VStore(ic, d, ti, c);
    }
    DftWideInTile<-1>(d, tr, ti, w_twiddles);
    for (std::size_t q = 0; q < w; ++q) {
      VStore(VLoad(d, tr, q), d, out, base + 2u * q);
      VStore(VLoad(d, ti, q), d, out, base + 2u * q + 1u);
    }
  }
}

template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void CplxPreprocess(D d,
                                 std::size_t ncvec,
                                 const T* HWY_RESTRICT in,
                                 T* HWY_RESTRICT out,
                                 const T* HWY_RESTRICT e,
                                 const double* HWY_RESTRICT w_twiddles,
                                 T* HWY_RESTRICT tile_scratch) noexcept {
  const std::size_t w = hn::Lanes(d);
  if (w == 1u) {
    for (std::size_t k = 0; k < 2u * ncvec; ++k) out[k] = in[k];
    return;
  }
  const std::size_t dk = ncvec / w;

  if constexpr (hn::MaxLanes(D{}) >= 2u) {
  if (w == 2u) {
    for (std::size_t b = 0; b < dk; ++b) {
      const std::size_t base = 4u * b, eb = 2u * b;
      const auto a0r = VLoad(d, in, base + 0u), a0i = VLoad(d, in, base + 1u);
      const auto a1r = VLoad(d, in, base + 2u), a1i = VLoad(d, in, base + 3u);
      auto r0 = hn::Add(a0r, a1r), i0 = hn::Add(a0i, a1i);
      auto r1 = hn::Sub(a0r, a1r), i1 = hn::Sub(a0i, a1i);
      ComplexMulConj(d, r1, i1, VLoad(d, e, eb + 0u), VLoad(d, e, eb + 1u), r1, i1);
      Transpose2x2(d, r0, r1);
      Transpose2x2(d, i0, i1);
      VStore(r0, d, out, base + 0u); VStore(i0, d, out, base + 1u);
      VStore(r1, d, out, base + 2u); VStore(i1, d, out, base + 3u);
    }
    return;
  }
  }

  if constexpr (hn::MaxLanes(D{}) >= 4u) {
  if (w == 4u) {
    for (std::size_t b = 0; b < dk; ++b) {
      const std::size_t base = 8u * b, eb = 6u * b;
      auto r0 = VLoad(d, in, base + 0u), i0 = VLoad(d, in, base + 1u);
      auto r1 = VLoad(d, in, base + 2u), i1 = VLoad(d, in, base + 3u);
      auto r2 = VLoad(d, in, base + 4u), i2 = VLoad(d, in, base + 5u);
      auto r3 = VLoad(d, in, base + 6u), i3 = VLoad(d, in, base + 7u);
      const auto sr0 = hn::Add(r0, r2), dr0 = hn::Sub(r0, r2);
      const auto sr1 = hn::Add(r1, r3), dr1 = hn::Sub(r1, r3);
      const auto si0 = hn::Add(i0, i2), di0 = hn::Sub(i0, i2);
      const auto si1 = hn::Add(i1, i3), di1 = hn::Sub(i1, i3);
      r0 = hn::Add(sr0, sr1); i0 = hn::Add(si0, si1);
      r1 = hn::Sub(dr0, di1); i1 = hn::Add(di0, dr1);
      r2 = hn::Sub(sr0, sr1); i2 = hn::Sub(si0, si1);
      r3 = hn::Add(dr0, di1); i3 = hn::Sub(di0, dr1);
      ComplexMulConj(d, r1, i1, VLoad(d, e, eb + 0u), VLoad(d, e, eb + 1u), r1, i1);
      ComplexMulConj(d, r2, i2, VLoad(d, e, eb + 2u), VLoad(d, e, eb + 3u), r2, i2);
      ComplexMulConj(d, r3, i3, VLoad(d, e, eb + 4u), VLoad(d, e, eb + 5u), r3, i3);
      Transpose4x4(d, r0, r1, r2, r3);
      Transpose4x4(d, i0, i1, i2, i3);
      VStore(r0, d, out, base + 0u); VStore(i0, d, out, base + 1u);
      VStore(r1, d, out, base + 2u); VStore(i1, d, out, base + 3u);
      VStore(r2, d, out, base + 4u); VStore(i2, d, out, base + 5u);
      VStore(r3, d, out, base + 6u); VStore(i3, d, out, base + 7u);
    }
    return;
  }
  }

  if constexpr (hn::MaxLanes(D{}) >= 8u) {
  if (w == 8u) {
    for (std::size_t b = 0; b < dk; ++b) {
      const std::size_t base = 16u * b, eb = 14u * b;
      auto r0 = VLoad(d, in, base + 0u),  i0 = VLoad(d, in, base + 1u);
      auto r1 = VLoad(d, in, base + 2u),  i1 = VLoad(d, in, base + 3u);
      auto r2 = VLoad(d, in, base + 4u),  i2 = VLoad(d, in, base + 5u);
      auto r3 = VLoad(d, in, base + 6u),  i3 = VLoad(d, in, base + 7u);
      auto r4 = VLoad(d, in, base + 8u),  i4 = VLoad(d, in, base + 9u);
      auto r5 = VLoad(d, in, base + 10u), i5 = VLoad(d, in, base + 11u);
      auto r6 = VLoad(d, in, base + 12u), i6 = VLoad(d, in, base + 13u);
      auto r7 = VLoad(d, in, base + 14u), i7 = VLoad(d, in, base + 15u);
      Dft8InReg<+1>(d, r0, i0, r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7);
      ComplexMulConj(d, r1, i1, VLoad(d, e, eb + 0u),  VLoad(d, e, eb + 1u),  r1, i1);
      ComplexMulConj(d, r2, i2, VLoad(d, e, eb + 2u),  VLoad(d, e, eb + 3u),  r2, i2);
      ComplexMulConj(d, r3, i3, VLoad(d, e, eb + 4u),  VLoad(d, e, eb + 5u),  r3, i3);
      ComplexMulConj(d, r4, i4, VLoad(d, e, eb + 6u),  VLoad(d, e, eb + 7u),  r4, i4);
      ComplexMulConj(d, r5, i5, VLoad(d, e, eb + 8u),  VLoad(d, e, eb + 9u),  r5, i5);
      ComplexMulConj(d, r6, i6, VLoad(d, e, eb + 10u), VLoad(d, e, eb + 11u), r6, i6);
      ComplexMulConj(d, r7, i7, VLoad(d, e, eb + 12u), VLoad(d, e, eb + 13u), r7, i7);
      Transpose8x8(d, r0, r1, r2, r3, r4, r5, r6, r7);
      Transpose8x8(d, i0, i1, i2, i3, i4, i5, i6, i7);
      VStore(r0, d, out, base + 0u);  VStore(i0, d, out, base + 1u);
      VStore(r1, d, out, base + 2u);  VStore(i1, d, out, base + 3u);
      VStore(r2, d, out, base + 4u);  VStore(i2, d, out, base + 5u);
      VStore(r3, d, out, base + 6u);  VStore(i3, d, out, base + 7u);
      VStore(r4, d, out, base + 8u);  VStore(i4, d, out, base + 9u);
      VStore(r5, d, out, base + 10u); VStore(i5, d, out, base + 11u);
      VStore(r6, d, out, base + 12u); VStore(i6, d, out, base + 13u);
      VStore(r7, d, out, base + 14u); VStore(i7, d, out, base + 15u);
    }
    return;
  }
  }

  T* tr = tile_scratch;
  T* ti = tile_scratch + w * w;
  for (std::size_t b = 0; b < dk; ++b) {
    const std::size_t base = 2u * w * b, eb = 2u * (w - 1u) * b;
    for (std::size_t q = 0; q < w; ++q) {
      VStore(VLoad(d, in, base + 2u * q), d, tr, q);
      VStore(VLoad(d, in, base + 2u * q + 1u), d, ti, q);
    }
    DftWideInTile<+1>(d, tr, ti, w_twiddles);
    for (std::size_t c = 1u; c < w; ++c) {
      auto rc = VLoad(d, tr, c), ic = VLoad(d, ti, c);
      ComplexMulConj(d, rc, ic, VLoad(d, e, eb + 2u * (c - 1u)),
                     VLoad(d, e, eb + 2u * (c - 1u) + 1u), rc, ic);
      VStore(rc, d, tr, c); VStore(ic, d, ti, c);
    }
    for (std::size_t j = 0; j < w; ++j) {
      T* dst_r = out + (base + 2u * j) * w;
      T* dst_i = out + (base + 2u * j + 1u) * w;
      for (std::size_t c = 0; c < w; ++c) {
        dst_r[c] = tr[c * w + j];
        dst_i[c] = ti[c * w + j];
      }
    }
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_KERNELS_FINALIZE_CPLX_INL_HPP_
