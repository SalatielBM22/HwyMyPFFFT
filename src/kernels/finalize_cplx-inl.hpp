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

template <class D, class V, typename T = hn::TFromD<D>>
HWY_INLINE void Butterfly16(D d, T* HWY_RESTRICT tr, T* HWY_RESTRICT ti, std::size_t k,
                            V er, V ei, V or_, V oi,
                            const double* HWY_RESTRICT w_twiddles, int fsign) noexcept {
  const T c_val = static_cast<T>(w_twiddles[4u * k + 0u]);
  const T s_val = static_cast<T>(w_twiddles[4u * k + 1u]);
  ComplexMul(d, or_, oi, hn::Set(d, c_val), hn::Set(d, (fsign < 0) ? -s_val : s_val), or_, oi);
  VStore(hn::Add(er, or_), d, tr, k);      VStore(hn::Add(ei, oi), d, ti, k);
  VStore(hn::Sub(er, or_), d, tr, k + 8u); VStore(hn::Sub(ei, oi), d, ti, k + 8u);
}

// DFT of the 16 rows held in `tr[row*16 ..]` / `ti[row*16 ..]`, lane by lane:
// two in-register DFT-8s (even and odd rows) and one radix-2 step. Only `float`
// on 16-lane targets gets here; narrower widths have their own paths.
// `w_twiddles` holds cos/sin at 2*pi*m/32, so W16^k sits at pair 2*k.
template <int kFsign, class D, typename T = hn::TFromD<D>>
HWY_INLINE void DftWideInTile(D d,
                              T* HWY_RESTRICT tr,
                              T* HWY_RESTRICT ti,
                              const double* HWY_RESTRICT w_twiddles) noexcept {
  if constexpr (hn::MaxLanes(D{}) >= 16u) {
    static_assert(hn::MaxLanes(D{}) <= 16u, "DftWideInTile is written for 16 lanes");
    HWY_DASSERT(hn::Lanes(d) == 16u);
    auto e0r = VLoad(d, tr, 0u), e0i = VLoad(d, ti, 0u);
    auto o0r = VLoad(d, tr, 1u), o0i = VLoad(d, ti, 1u);
    auto e1r = VLoad(d, tr, 2u), e1i = VLoad(d, ti, 2u);
    auto o1r = VLoad(d, tr, 3u), o1i = VLoad(d, ti, 3u);
    auto e2r = VLoad(d, tr, 4u), e2i = VLoad(d, ti, 4u);
    auto o2r = VLoad(d, tr, 5u), o2i = VLoad(d, ti, 5u);
    auto e3r = VLoad(d, tr, 6u), e3i = VLoad(d, ti, 6u);
    auto o3r = VLoad(d, tr, 7u), o3i = VLoad(d, ti, 7u);
    auto e4r = VLoad(d, tr, 8u), e4i = VLoad(d, ti, 8u);
    auto o4r = VLoad(d, tr, 9u), o4i = VLoad(d, ti, 9u);
    auto e5r = VLoad(d, tr, 10u), e5i = VLoad(d, ti, 10u);
    auto o5r = VLoad(d, tr, 11u), o5i = VLoad(d, ti, 11u);
    auto e6r = VLoad(d, tr, 12u), e6i = VLoad(d, ti, 12u);
    auto o6r = VLoad(d, tr, 13u), o6i = VLoad(d, ti, 13u);
    auto e7r = VLoad(d, tr, 14u), e7i = VLoad(d, ti, 14u);
    auto o7r = VLoad(d, tr, 15u), o7i = VLoad(d, ti, 15u);
    Dft8InReg<kFsign>(d, e0r, e0i, e1r, e1i, e2r, e2i, e3r, e3i, e4r, e4i, e5r, e5i, e6r, e6i, e7r, e7i);
    Dft8InReg<kFsign>(d, o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i, o4r, o4i, o5r, o5i, o6r, o6i, o7r, o7i);
    VStore(hn::Add(e0r, o0r), d, tr, 0u); VStore(hn::Add(e0i, o0i), d, ti, 0u);
    VStore(hn::Sub(e0r, o0r), d, tr, 8u); VStore(hn::Sub(e0i, o0i), d, ti, 8u);
    Butterfly16(d, tr, ti, 1u, e1r, e1i, o1r, o1i, w_twiddles, kFsign);
    Butterfly16(d, tr, ti, 2u, e2r, e2i, o2r, o2i, w_twiddles, kFsign);
    Butterfly16(d, tr, ti, 3u, e3r, e3i, o3r, o3i, w_twiddles, kFsign);
    Butterfly16(d, tr, ti, 5u, e5r, e5i, o5r, o5i, w_twiddles, kFsign);
    Butterfly16(d, tr, ti, 6u, e6r, e6i, o6r, o6i, w_twiddles, kFsign);
    Butterfly16(d, tr, ti, 7u, e7r, e7i, o7r, o7i, w_twiddles, kFsign);
    VStore(SubFsign<kFsign>(e4r, o4i), d, tr, 4u);  VStore(AddFsign<kFsign>(e4i, o4r), d, ti, 4u);
    VStore(AddFsign<kFsign>(e4r, o4i), d, tr, 12u); VStore(SubFsign<kFsign>(e4i, o4r), d, ti, 12u);
  }
}

// The (re, im) vector pairs of an array, as a finalize reads them.
template <typename T>
struct PairsInOrder {
  const T* in;
  std::size_t scalars;  // in one pair
  HWY_INLINE const T* Pair(std::size_t k) const noexcept { return in + k * scalars; }
};

// Fixed-width targets fuse CplxFinalize/CplxPreprocess with ordered reorder
// without spilling: w = 2, 4, 16 on all targets, and w = 8 on >=32-reg ISAs
// (excludes 16-YMM AVX2 f32 W=8 to keep spill_budget.json untouched).
template <class D>
inline constexpr bool kFuseCplxOrdered =
    (HWY_TARGET != HWY_SCALAR) && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE &&
    (hn::MaxLanes(D{}) == 2u || hn::MaxLanes(D{}) == 4u || hn::MaxLanes(D{}) == 16u ||
     (hn::MaxLanes(D{}) == 8u && HWY_REGISTERS >= 32));

template <bool kOrdered, class D, class V, typename T = hn::TFromD<D>>
HWY_INLINE void StoreCplxFin(D d, V re, V im, T* HWY_RESTRICT out, std::size_t base,
                             std::size_t b, std::size_t q, std::size_t dk,
                             std::size_t w) noexcept {
  if constexpr (kOrdered) {
    StoreInterleaved2Fast(re, im, d, out + 2u * (b + q * dk) * w);
  } else {
    VStore(re, d, out, base + 2u * q);
    VStore(im, d, out, base + 2u * q + 1u);
  }
}

template <bool kOrdered, class D, class V, typename T = hn::TFromD<D>>
HWY_INLINE void LoadCplxPre(D d, const T* HWY_RESTRICT in, std::size_t base, std::size_t b,
                            std::size_t q, std::size_t dk, std::size_t w, V& re, V& im) noexcept {
  if constexpr (kOrdered) {
    LoadInterleaved2Fast(d, in + 2u * (b + q * dk) * w, re, im);
  } else {
    re = VLoad(d, in, base + 2u * q);
    im = VLoad(d, in, base + 2u * q + 1u);
  }
}

// `source.Pair(k)` returns the k-th pair and is called once per k, in order:
// PairsInOrder for an array, a cursor over a split transform's blocks otherwise.
// Inlined into one named kernel per source, so the audit sees each.
template <bool kOrdered = false, class D, class Source, typename T = hn::TFromD<D>>
HWY_INLINE void CplxFinalizeFrom(D d,
                                 std::size_t ncvec,
                                 Source source,
                                 T* HWY_RESTRICT out,
                                 const T* HWY_RESTRICT e,
                                 const double* HWY_RESTRICT w_twiddles,
                                 T* HWY_RESTRICT tile_scratch) noexcept {
  const std::size_t w = hn::Lanes(d);
  if (w == 1u) {
    for (std::size_t k = 0; k < ncvec; ++k) {
      const T* const pair = source.Pair(k);
      out[2u * k] = pair[0];
      out[2u * k + 1u] = pair[1];
    }
    return;
  }
  const std::size_t dk = ncvec / w;

  if constexpr (hn::MaxLanes(D{}) >= 2u) {
  if (w == 2u) {
    for (std::size_t b = 0; b < dk; ++b) {
      const std::size_t base = 4u * b, eb = 2u * b;
      const std::size_t k = 2u * b;
      const T* const p0 = source.Pair(k + 0u);
      const T* const p1 = source.Pair(k + 1u);
      auto r0 = VLoad(d, p0, 0), i0 = VLoad(d, p0, 1);
      auto r1 = VLoad(d, p1, 0), i1 = VLoad(d, p1, 1);
      Transpose2x2(d, r0, r1);
      Transpose2x2(d, i0, i1);
      ComplexMul(d, r1, i1, VLoad(d, e, eb + 0u), VLoad(d, e, eb + 1u), r1, i1);
      StoreCplxFin<kOrdered>(d, hn::Add(r0, r1), hn::Add(i0, i1), out, base, b, 0u, dk, w);
      StoreCplxFin<kOrdered>(d, hn::Sub(r0, r1), hn::Sub(i0, i1), out, base, b, 1u, dk, w);
    }
    return;
  }
  }

  if constexpr (hn::MaxLanes(D{}) >= 4u) {
  if (w == 4u) {
    for (std::size_t b = 0; b < dk; ++b) {
      const std::size_t base = 8u * b, eb = 6u * b;
      const std::size_t k = 4u * b;
      const T* const p0 = source.Pair(k + 0u);
      const T* const p1 = source.Pair(k + 1u);
      const T* const p2 = source.Pair(k + 2u);
      const T* const p3 = source.Pair(k + 3u);
      auto r0 = VLoad(d, p0, 0), i0 = VLoad(d, p0, 1);
      auto r1 = VLoad(d, p1, 0), i1 = VLoad(d, p1, 1);
      auto r2 = VLoad(d, p2, 0), i2 = VLoad(d, p2, 1);
      auto r3 = VLoad(d, p3, 0), i3 = VLoad(d, p3, 1);
      Transpose4x4(d, r0, r1, r2, r3);
      Transpose4x4(d, i0, i1, i2, i3);
      ComplexMul(d, r1, i1, VLoad(d, e, eb + 0u), VLoad(d, e, eb + 1u), r1, i1);
      ComplexMul(d, r2, i2, VLoad(d, e, eb + 2u), VLoad(d, e, eb + 3u), r2, i2);
      ComplexMul(d, r3, i3, VLoad(d, e, eb + 4u), VLoad(d, e, eb + 5u), r3, i3);
      const auto sr0 = hn::Add(r0, r2), dr0 = hn::Sub(r0, r2);
      const auto sr1 = hn::Add(r1, r3), dr1 = hn::Sub(r1, r3);
      const auto si0 = hn::Add(i0, i2), di0 = hn::Sub(i0, i2);
      const auto si1 = hn::Add(i1, i3), di1 = hn::Sub(i1, i3);
      StoreCplxFin<kOrdered>(d, hn::Add(sr0, sr1), hn::Add(si0, si1), out, base, b, 0u, dk, w);
      StoreCplxFin<kOrdered>(d, hn::Add(dr0, di1), hn::Sub(di0, dr1), out, base, b, 1u, dk, w);
      StoreCplxFin<kOrdered>(d, hn::Sub(sr0, sr1), hn::Sub(si0, si1), out, base, b, 2u, dk, w);
      StoreCplxFin<kOrdered>(d, hn::Sub(dr0, di1), hn::Add(di0, dr1), out, base, b, 3u, dk, w);
    }
    return;
  }
  }

  if constexpr (hn::MaxLanes(D{}) >= 8u) {
  if (w == 8u) {
    for (std::size_t b = 0; b < dk; ++b) {
      const std::size_t base = 16u * b, eb = 14u * b;
      const std::size_t k = 8u * b;
      // Pair() steps through a split transform, so the order matters.
      const T* const row[8] = {source.Pair(k + 0u), source.Pair(k + 1u), source.Pair(k + 2u),
                               source.Pair(k + 3u), source.Pair(k + 4u), source.Pair(k + 5u),
                               source.Pair(k + 6u), source.Pair(k + 7u)};
      hn::VFromD<D> r0, r1, r2, r3, r4, r5, r6, r7, i0, i1, i2, i3, i4, i5, i6, i7;
      LoadTranspose8x8(d, row, 0u, r0, r1, r2, r3, r4, r5, r6, r7);
      LoadTranspose8x8(d, row, w, i0, i1, i2, i3, i4, i5, i6, i7);
      ComplexMul(d, r1, i1, VLoad(d, e, eb + 0u),  VLoad(d, e, eb + 1u),  r1, i1);
      ComplexMul(d, r2, i2, VLoad(d, e, eb + 2u),  VLoad(d, e, eb + 3u),  r2, i2);
      ComplexMul(d, r3, i3, VLoad(d, e, eb + 4u),  VLoad(d, e, eb + 5u),  r3, i3);
      ComplexMul(d, r4, i4, VLoad(d, e, eb + 6u),  VLoad(d, e, eb + 7u),  r4, i4);
      ComplexMul(d, r5, i5, VLoad(d, e, eb + 8u),  VLoad(d, e, eb + 9u),  r5, i5);
      ComplexMul(d, r6, i6, VLoad(d, e, eb + 10u), VLoad(d, e, eb + 11u), r6, i6);
      ComplexMul(d, r7, i7, VLoad(d, e, eb + 12u), VLoad(d, e, eb + 13u), r7, i7);
      Dft8InReg<-1>(d, r0, i0, r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7);
      StoreCplxFin<kOrdered>(d, r0, i0, out, base, b, 0u, dk, w);
      StoreCplxFin<kOrdered>(d, r1, i1, out, base, b, 1u, dk, w);
      StoreCplxFin<kOrdered>(d, r2, i2, out, base, b, 2u, dk, w);
      StoreCplxFin<kOrdered>(d, r3, i3, out, base, b, 3u, dk, w);
      StoreCplxFin<kOrdered>(d, r4, i4, out, base, b, 4u, dk, w);
      StoreCplxFin<kOrdered>(d, r5, i5, out, base, b, 5u, dk, w);
      StoreCplxFin<kOrdered>(d, r6, i6, out, base, b, 6u, dk, w);
      StoreCplxFin<kOrdered>(d, r7, i7, out, base, b, 7u, dk, w);
    }
    return;
  }
  }

  T* tr = tile_scratch;
  T* ti = tile_scratch + w * w;
  for (std::size_t b = 0; b < dk; ++b) {
    const std::size_t base = 2u * w * b, eb = 2u * (w - 1u) * b;
    const T* rows[hn::MaxLanes(D{})];
    for (std::size_t j = 0; j < w; ++j) rows[j] = source.Pair(b * w + j);
    TransposeByOctets(d, w, [&](std::size_t j) { return rows[j]; },
                      [&](std::size_t c) { return tr + c * w; });
    TransposeByOctets(d, w, [&](std::size_t j) { return rows[j] + w; },
                      [&](std::size_t c) { return ti + c * w; });
    for (std::size_t c = 1u; c < w; ++c) {
      auto rc = VLoad(d, tr, c), ic = VLoad(d, ti, c);
      ComplexMul(d, rc, ic, VLoad(d, e, eb + 2u * (c - 1u)),
                 VLoad(d, e, eb + 2u * (c - 1u) + 1u), rc, ic);
      VStore(rc, d, tr, c); VStore(ic, d, ti, c);
    }
    DftWideInTile<-1>(d, tr, ti, w_twiddles);
    for (std::size_t q = 0; q < w; ++q) {
      StoreCplxFin<kOrdered>(d, VLoad(d, tr, q), VLoad(d, ti, q), out, base, b, q, dk, w);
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
  CplxFinalizeFrom<false>(d, ncvec, PairsInOrder<T>{in, 2u * hn::Lanes(d)}, out, e, w_twiddles,
                          tile_scratch);
}

template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void CplxFinalizeOrdered(D d,
                                      std::size_t ncvec,
                                      const T* HWY_RESTRICT in,
                                      T* HWY_RESTRICT out,
                                      const T* HWY_RESTRICT e,
                                      const double* HWY_RESTRICT w_twiddles,
                                      T* HWY_RESTRICT tile_scratch) noexcept {
  CplxFinalizeFrom<true>(d, ncvec, PairsInOrder<T>{in, 2u * hn::Lanes(d)}, out, e, w_twiddles,
                         tile_scratch);
}

template <bool kOrdered, class D, typename T = hn::TFromD<D>>
HWY_INLINE void CplxPreprocessImpl(D d,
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
      hn::VFromD<D> a0r, a0i, a1r, a1i;
      LoadCplxPre<kOrdered>(d, in, base, b, 0u, dk, w, a0r, a0i);
      LoadCplxPre<kOrdered>(d, in, base, b, 1u, dk, w, a1r, a1i);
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
      hn::VFromD<D> r0, i0, r1, i1, r2, i2, r3, i3;
      LoadCplxPre<kOrdered>(d, in, base, b, 0u, dk, w, r0, i0);
      LoadCplxPre<kOrdered>(d, in, base, b, 1u, dk, w, r1, i1);
      LoadCplxPre<kOrdered>(d, in, base, b, 2u, dk, w, r2, i2);
      LoadCplxPre<kOrdered>(d, in, base, b, 3u, dk, w, r3, i3);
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
      hn::VFromD<D> r0, i0, r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7;
      LoadCplxPre<kOrdered>(d, in, base, b, 0u, dk, w, r0, i0);
      LoadCplxPre<kOrdered>(d, in, base, b, 1u, dk, w, r1, i1);
      LoadCplxPre<kOrdered>(d, in, base, b, 2u, dk, w, r2, i2);
      LoadCplxPre<kOrdered>(d, in, base, b, 3u, dk, w, r3, i3);
      LoadCplxPre<kOrdered>(d, in, base, b, 4u, dk, w, r4, i4);
      LoadCplxPre<kOrdered>(d, in, base, b, 5u, dk, w, r5, i5);
      LoadCplxPre<kOrdered>(d, in, base, b, 6u, dk, w, r6, i6);
      LoadCplxPre<kOrdered>(d, in, base, b, 7u, dk, w, r7, i7);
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
      hn::VFromD<D> rq, iq;
      LoadCplxPre<kOrdered>(d, in, base, b, q, dk, w, rq, iq);
      VStore(rq, d, tr, q);
      VStore(iq, d, ti, q);
    }
    DftWideInTile<+1>(d, tr, ti, w_twiddles);
    for (std::size_t c = 1u; c < w; ++c) {
      auto rc = VLoad(d, tr, c), ic = VLoad(d, ti, c);
      ComplexMulConj(d, rc, ic, VLoad(d, e, eb + 2u * (c - 1u)),
                     VLoad(d, e, eb + 2u * (c - 1u) + 1u), rc, ic);
      VStore(rc, d, tr, c); VStore(ic, d, ti, c);
    }
    TransposeByOctets(d, w, [&](std::size_t c) { return tr + c * w; },
                      [&](std::size_t j) { return out + (base + 2u * j) * w; });
    TransposeByOctets(d, w, [&](std::size_t c) { return ti + c * w; },
                      [&](std::size_t j) { return out + (base + 2u * j + 1u) * w; });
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
  CplxPreprocessImpl<false>(d, ncvec, in, out, e, w_twiddles, tile_scratch);
}

template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void CplxPreprocessOrdered(D d,
                                        std::size_t ncvec,
                                        const T* HWY_RESTRICT in,
                                        T* HWY_RESTRICT out,
                                        const T* HWY_RESTRICT e,
                                        const double* HWY_RESTRICT w_twiddles,
                                        T* HWY_RESTRICT tile_scratch) noexcept {
  CplxPreprocessImpl<true>(d, ncvec, in, out, e, w_twiddles, tile_scratch);
}

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_KERNELS_FINALIZE_CPLX_INL_HPP_
