// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Based on FFTPACKv4 by Paul N. Swarztrauber (NCAR, 1985).
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Direct port of marton78/pffft complex radix-2, 3, 5, 6, 8 butterflies (radix
// 4: radices_cplx4-inl.hpp) and the drivers over the passes,
// parameterized over Google Highway ScalableTag<T> / CappedTag<T, 4>.

#if defined(HWYMYPFFFT_KERNELS_RADICES_CPLX_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYMYPFFFT_KERNELS_RADICES_CPLX_INL_HPP_
#undef HWYMYPFFFT_KERNELS_RADICES_CPLX_INL_HPP_
#else
#define HWYMYPFFFT_KERNELS_RADICES_CPLX_INL_HPP_
#endif

#include <cstddef>

#include "hwymypffft/plan.hpp"
#include "src/kernels/radices_cplx4-inl.hpp"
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

template <typename T>
HWY_INLINE void PrefetchWriteLine(T* ptr) noexcept {
#if HWY_ARCH_X86 && (defined(__GNUC__) || defined(__clang__))
  __builtin_prefetch(ptr, 1, 3);
#else
  (void)ptr;
#endif
}

template <int kFsign, bool kPairsOut, bool kPrefetch, class D, typename T = hn::TFromD<D>>
HWY_INLINE void PassCplx8Body(D d,
                              std::size_t l1ido,
                              std::size_t l1ido_s,
                              const T* HWY_RESTRICT cc,
                              T* HWY_RESTRICT ch) noexcept {
  const std::size_t lanes = hn::Lanes(d);
  const auto vk8 = hn::Set(d, static_cast<T>(detail::kSqrt1_2));
  const auto vnk8 = hn::Set(d, static_cast<T>(-detail::kSqrt1_2));

  for (std::size_t k = 0; k < l1ido; k += 2u, cc += 16u * lanes, ch += 2u * lanes) {
    if constexpr (kPrefetch) {
      if (k + 2u < l1ido) {
        T* const pf_base = ch + 2u * lanes;
        PrefetchWriteLine(pf_base);
        PrefetchWriteLine(pf_base + 1u * l1ido_s);
        PrefetchWriteLine(pf_base + 2u * l1ido_s);
        PrefetchWriteLine(pf_base + 3u * l1ido_s);
        PrefetchWriteLine(pf_base + 4u * l1ido_s);
        PrefetchWriteLine(pf_base + 5u * l1ido_s);
        PrefetchWriteLine(pf_base + 6u * l1ido_s);
        PrefetchWriteLine(pf_base + 7u * l1ido_s);
      }
    }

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
      StoreCplx<kPairsOut>(d, hn::Add(t2r, t3r), hn::Add(t2i, t3i), ch, 0u);
      StoreCplx<kPairsOut>(d, AddFsign<kFsign>(t1r, t4r), AddFsign<kFsign>(t1i, t4i),
                           ch + 2u * l1ido_s, 0u);
      StoreCplx<kPairsOut>(d, hn::Sub(t2r, t3r), hn::Sub(t2i, t3i), ch + 4u * l1ido_s, 0u);
      StoreCplx<kPairsOut>(d, SubFsign<kFsign>(t1r, t4r), SubFsign<kFsign>(t1i, t4i),
                           ch + 6u * l1ido_s, 0u);
    }
    {
      const auto t1r = AddFsign<kFsign>(d0r, d2i), t1i = SubFsign<kFsign>(d0i, d2r);
      const auto t2r = SubFsign<kFsign>(d0r, d2i), t2i = AddFsign<kFsign>(d0i, d2r);
      const auto t4i = hn::Sub(d1r, d3r), t4r = hn::Sub(d3i, d1i);
      const auto t3r = hn::Add(d1r, d3r), t3i = hn::Add(d1i, d3i);
      StoreCplx<kPairsOut>(d, hn::Add(t2r, t3r), hn::Add(t2i, t3i), ch + 1u * l1ido_s, 0u);
      StoreCplx<kPairsOut>(d, AddFsign<kFsign>(t1r, t4r), AddFsign<kFsign>(t1i, t4i),
                           ch + 3u * l1ido_s, 0u);
      StoreCplx<kPairsOut>(d, hn::Sub(t2r, t3r), hn::Sub(t2i, t3i), ch + 5u * l1ido_s, 0u);
      StoreCplx<kPairsOut>(d, SubFsign<kFsign>(t1r, t4r), SubFsign<kFsign>(t1i, t4i),
                           ch + 7u * l1ido_s, 0u);
    }
  }
}

// Twiddle-free complex radix-8 pass (ido == 1 / idot == 2).
// With kPairsOut, ch is the caller's interleaved array (a last pass).
// On 32-register x86-64 targets (AVX-512), emits write prefetches one line
// ahead when the 8 strided output streams alias the same 4 KiB L1d set
// (marton78/pffft commit c60bccb).
template <int kFsign, bool kPairsOut = false, class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void PassCplx8(D d,
                            std::size_t l1,
                            const T* HWY_RESTRICT cc,
                            T* HWY_RESTRICT ch) noexcept {
  const std::size_t lanes = hn::Lanes(d);
  const std::size_t l1ido = 2u * l1;
  const std::size_t l1ido_s = l1ido * lanes;
#if HWY_ARCH_X86 && (defined(__GNUC__) || defined(__clang__))
  if constexpr (HWY_REGISTERS >= 32) {
    const std::size_t l1ido_bytes = l1ido_s * sizeof(T);
    if (HWY_UNLIKELY(l1ido_bytes >= 4096u && (l1ido_bytes % 4096u) == 0u)) {
      PassCplx8Body<kFsign, kPairsOut, true>(d, l1ido, l1ido_s, cc, ch);
      return;
    }
  }
#endif
  PassCplx8Body<kFsign, kPairsOut, false>(d, l1ido, l1ido_s, cc, ch);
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

// Whether a transform's first pass can read the caller's interleaved (re, im)
// scalars, and its last pass can write them. Only radix 4 reads them; radix 4
// and 8 write them.
HWY_INLINE bool FirstPassReadsPairs(std::size_t nf, const detail::PassGeom* passes) noexcept {
  return nf != 0u && passes[0].ip == 4u;
}

HWY_INLINE bool LastPassWritesPairs(std::size_t nf, const detail::PassGeom* passes) noexcept {
  return nf != 0u && (passes[nf - 1u].ip == 4u || passes[nf - 1u].ip == 8u);
}

// The passes of a transform, alternating between work1 and work2, and the array
// that holds the result. from_pairs: the input is interleaved and is not work1,
// which the first pass writes. to_pairs: the last pass writes interleaved. Each
// needs the matching FirstPassReadsPairs or LastPassWritesPairs, and saves the
// sweep that would deinterleave or interleave on its own. When there is only
// one pass, a caller sets only one of the two.
template <int kFsign, class D, typename T = hn::TFromD<D>>
HWY_INLINE T* RunComplexPasses(D d,
                               std::size_t nf,
                               const detail::PassGeom* passes,
                               const T* input_readonly,
                               T* work1,
                               T* work2,
                               const T* twiddles,
                               bool from_pairs = false,
                               bool to_pairs = false) noexcept {
  const T* in = input_readonly;
  T* out = (from_pairs || in == work2) ? work1 : work2;

  for (std::size_t k = 0; k < nf; ++k) {
    const std::size_t idot = 2u * passes[k].ido;
    const std::size_t l1 = passes[k].l1;
    const T* wa = twiddles + passes[k].wa_offset;
    if (from_pairs && k == 0u) {
      PassCplx4<kFsign, true>(d, idot, l1, in, out, wa, wa + idot, wa + 2u * idot);
    } else if (to_pairs && k + 1u == nf && passes[k].ip == 4u) {
      PassCplx4<kFsign, false, true>(d, idot, l1, in, out, wa, wa + idot, wa + 2u * idot);
    } else if (to_pairs && k + 1u == nf) {
      PassCplx8<kFsign, true>(d, l1, in, out);
    } else {
      RunComplexPass<kFsign>(d, passes[k], l1, in, out, twiddles);
    }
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
