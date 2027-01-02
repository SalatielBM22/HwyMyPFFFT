// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Based on FFTPACKv4 by Paul N. Swarztrauber (NCAR, 1985).
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Logical 4-lane double vector (2 x 128-bit Google Highway vectors) primitives
// and spectral convolution / zero-phase kernels for the isolated AArch64 NEON
// N = 96 real prototype. Pure Highway; zero raw intrinsics; never dispatched on
// 16-XMM x86-64 SSE* or SVE2_128.

#if defined(HWYMYPFFFT_KERNELS_DOUBLE4_PAIR_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYMYPFFFT_KERNELS_DOUBLE4_PAIR_INL_HPP_
#undef HWYMYPFFFT_KERNELS_DOUBLE4_PAIR_INL_HPP_
#else
#define HWYMYPFFFT_KERNELS_DOUBLE4_PAIR_INL_HPP_
#endif

#include <cstddef>

#include "hwymypffft/plan.hpp"
#include "src/kernels/simd_ops-inl.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// Strictly isolated to 128-bit AArch64 NEON (32 vector registers). Excludes
// SVE2_128, SVE_256, SCALAR, EMU128, and all x86-64 / WASM / RVV targets.
inline constexpr bool kUseDouble4Pair =
#if HWY_ARCH_ARM_A64 && ((HWY_TARGET & HWY_ALL_NEON) != 0)
    (hn::MaxLanes(WideTag<double>()) == 2u);
#else
    false;
#endif

#if HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE

using Double2Tag = hn::CappedTag<double, 2>;
using Double2Vec = hn::VFromD<Double2Tag>;

struct Vec4D {
  Double2Vec lo;
  Double2Vec hi;
  // Explicit constructors inherit HWY_BEFORE_NAMESPACE target attributes on Clang
  // (implicitly defaulted constructors omit them and fail on ARM64 NEON).
  HWY_INLINE Vec4D() noexcept {}
  HWY_INLINE Vec4D(Double2Vec l, Double2Vec h) noexcept : lo(l), hi(h) {}
  Vec4D(const Vec4D&) = default;
  Vec4D& operator=(const Vec4D&) = default;
};

HWY_INLINE Vec4D D4Zero(Double2Tag d2) noexcept {
  const Double2Vec z = hn::Zero(d2);
  return {z, z};
}

HWY_INLINE Vec4D D4Load(Double2Tag d2, const double* ptr, std::size_t vec_idx) noexcept {
  const double* p = ptr + 4u * vec_idx;
  return {hn::LoadU(d2, p), hn::LoadU(d2, p + 2u)};
}

HWY_INLINE void D4Store(Vec4D v, Double2Tag d2, double* ptr, std::size_t vec_idx) noexcept {
  double* p = ptr + 4u * vec_idx;
  hn::StoreU(v.lo, d2, p);
  hn::StoreU(v.hi, d2, p + 2u);
}

HWY_INLINE Vec4D D4Add(Vec4D a, Vec4D b) noexcept {
  return {hn::Add(a.lo, b.lo), hn::Add(a.hi, b.hi)};
}

HWY_INLINE Vec4D D4Sub(Vec4D a, Vec4D b) noexcept {
  return {hn::Sub(a.lo, b.lo), hn::Sub(a.hi, b.hi)};
}

HWY_INLINE Vec4D D4Neg(Vec4D a) noexcept {
  return {hn::Neg(a.lo), hn::Neg(a.hi)};
}

HWY_INLINE Vec4D D4MulS(Double2Vec s, Vec4D a) noexcept {
  return {hn::Mul(s, a.lo), hn::Mul(s, a.hi)};
}

HWY_INLINE Vec4D D4MulAddS(Double2Vec s, Vec4D a, Vec4D c) noexcept {
  return {hn::MulAdd(s, a.lo, c.lo), hn::MulAdd(s, a.hi, c.hi)};
}

HWY_INLINE void D4ComplexMulS(Double2Tag d2, Vec4D ar, Vec4D ai, Double2Vec br, Double2Vec bi,
                              Vec4D& out_r, Vec4D& out_i) noexcept {
  ComplexMul(d2, ar.lo, ai.lo, br, bi, out_r.lo, out_i.lo);
  ComplexMul(d2, ar.hi, ai.hi, br, bi, out_r.hi, out_i.hi);
}

HWY_INLINE void D4ComplexMulConjS(Double2Tag d2, Vec4D ar, Vec4D ai, Double2Vec br, Double2Vec bi,
                                  Vec4D& out_r, Vec4D& out_i) noexcept {
  ComplexMulConj(d2, ar.lo, ai.lo, br, bi, out_r.lo, out_i.lo);
  ComplexMulConj(d2, ar.hi, ai.hi, br, bi, out_r.hi, out_i.hi);
}

HWY_INLINE void D4ComplexMul(Double2Tag d2, Vec4D ar, Vec4D ai, Vec4D br, Vec4D bi,
                             Vec4D& out_r, Vec4D& out_i) noexcept {
  ComplexMul(d2, ar.lo, ai.lo, br.lo, bi.lo, out_r.lo, out_i.lo);
  ComplexMul(d2, ar.hi, ai.hi, br.hi, bi.hi, out_r.hi, out_i.hi);
}

HWY_INLINE void D4ComplexMulConj(Double2Tag d2, Vec4D ar, Vec4D ai, Vec4D br, Vec4D bi,
                                 Vec4D& out_r, Vec4D& out_i) noexcept {
  ComplexMulConj(d2, ar.lo, ai.lo, br.lo, bi.lo, out_r.lo, out_i.lo);
  ComplexMulConj(d2, ar.hi, ai.hi, br.hi, bi.hi, out_r.hi, out_i.hi);
}

// 4x4 in-register transpose: InterleaveLower/Upper lower to trn1/trn2.2d on NEON.
HWY_INLINE void D4Transpose4x4(Double2Tag d2, Vec4D& r0, Vec4D& r1, Vec4D& r2, Vec4D& r3) noexcept {
  const Double2Vec t0lo = hn::InterleaveLower(d2, r0.lo, r1.lo);
  const Double2Vec t2lo = hn::InterleaveUpper(d2, r0.lo, r1.lo);
  const Double2Vec t0hi = hn::InterleaveLower(d2, r0.hi, r1.hi);
  const Double2Vec t2hi = hn::InterleaveUpper(d2, r0.hi, r1.hi);
  const Double2Vec t1lo = hn::InterleaveLower(d2, r2.lo, r3.lo);
  const Double2Vec t3lo = hn::InterleaveUpper(d2, r2.lo, r3.lo);
  const Double2Vec t1hi = hn::InterleaveLower(d2, r2.hi, r3.hi);
  const Double2Vec t3hi = hn::InterleaveUpper(d2, r2.hi, r3.hi);
  r0 = {t0lo, t1lo};
  r1 = {t2lo, t3lo};
  r2 = {t0hi, t1hi};
  r3 = {t2hi, t3hi};
}

HWY_INLINE void D4StoreInterleaved2(Double2Tag d2, Vec4D re, Vec4D im, double* ptr) noexcept {
  hn::StoreInterleaved2(re.lo, im.lo, d2, ptr);
  hn::StoreInterleaved2(re.hi, im.hi, d2, ptr + 4u);
}

HWY_INLINE void D4LoadInterleaved2(Double2Tag d2, const double* ptr, Vec4D& re, Vec4D& im) noexcept {
  hn::LoadInterleaved2(d2, ptr, re.lo, im.lo);
  hn::LoadInterleaved2(d2, ptr + 4u, re.hi, im.hi);
}

HWY_INLINE Vec4D D4Reverse(Double2Tag d2, Vec4D v) noexcept {
  return {hn::Reverse(d2, v.hi), hn::Reverse(d2, v.lo)};
}

// Single-write real block 0 (blend only on .lo lane 0; .hi is purely complex)
// for kReal, or pure complex from block 0 for kComplex, followed by KB=2
// aliasing-safe unrolled blocks + 1-block tail.
template <typename D2 = Double2Tag>
HWY_NOINLINE void ZConvolveAccumulateDouble4(const double* a,
                                             const double* b,
                                             double* out,
                                             std::size_t total_scalars,
                                             double scale,
                                             TransformKind kind = TransformKind::kReal) noexcept {
  const D2 d2;
  const Double2Vec vscale = hn::Set(d2, scale);
  std::size_t idx = 0u;
  if (kind == TransformKind::kReal && total_scalars >= 8u) {
    const Vec4D ar = D4Load(d2, a, 0u), ai = D4Load(d2, a, 1u);
    const Vec4D br = D4Load(d2, b, 0u), bi = D4Load(d2, b, 1u);
    Vec4D acc_r = D4Load(d2, out, 0u), acc_i = D4Load(d2, out, 1u);

    const auto lane0 = hn::FirstN(d2, 1u);
    const Double2Vec ar_br = hn::Mul(ar.lo, br.lo);
    const Double2Vec ai_bi = hn::Mul(ai.lo, bi.lo);
    const Double2Vec pr_lo = hn::IfThenElse(lane0, ar_br, hn::NegMulAdd(ai.lo, bi.lo, ar_br));
    const Double2Vec pi_lo =
        hn::IfThenElse(lane0, ai_bi, hn::MulAdd(ai.lo, br.lo, hn::Mul(ar.lo, bi.lo)));
    acc_r.lo = hn::MulAdd(pr_lo, vscale, acc_r.lo);
    acc_i.lo = hn::MulAdd(pi_lo, vscale, acc_i.lo);
    ComplexMulAccScaled(d2, ar.hi, ai.hi, br.hi, bi.hi, vscale, acc_r.hi, acc_i.hi);
    D4Store(acc_r, d2, out, 0u);
    D4Store(acc_i, d2, out, 1u);
    idx = 8u;
  }
  for (; idx + 16u <= total_scalars; idx += 16u) {
    const Vec4D ar0 = D4Load(d2, a + idx, 0u), ai0 = D4Load(d2, a + idx, 1u);
    const Vec4D br0 = D4Load(d2, b + idx, 0u), bi0 = D4Load(d2, b + idx, 1u);
    Vec4D acc_r0 = D4Load(d2, out + idx, 0u), acc_i0 = D4Load(d2, out + idx, 1u);
    ComplexMulAccScaled(d2, ar0.lo, ai0.lo, br0.lo, bi0.lo, vscale, acc_r0.lo, acc_i0.lo);
    ComplexMulAccScaled(d2, ar0.hi, ai0.hi, br0.hi, bi0.hi, vscale, acc_r0.hi, acc_i0.hi);

    const Vec4D ar1 = D4Load(d2, a + idx, 2u), ai1 = D4Load(d2, a + idx, 3u);
    const Vec4D br1 = D4Load(d2, b + idx, 2u), bi1 = D4Load(d2, b + idx, 3u);
    Vec4D acc_r1 = D4Load(d2, out + idx, 2u), acc_i1 = D4Load(d2, out + idx, 3u);
    ComplexMulAccScaled(d2, ar1.lo, ai1.lo, br1.lo, bi1.lo, vscale, acc_r1.lo, acc_i1.lo);
    ComplexMulAccScaled(d2, ar1.hi, ai1.hi, br1.hi, bi1.hi, vscale, acc_r1.hi, acc_i1.hi);

    D4Store(acc_r0, d2, out + idx, 0u);
    D4Store(acc_i0, d2, out + idx, 1u);
    D4Store(acc_r1, d2, out + idx, 2u);
    D4Store(acc_i1, d2, out + idx, 3u);
  }
  if (idx + 8u <= total_scalars) {
    const Vec4D ar = D4Load(d2, a + idx, 0u), ai = D4Load(d2, a + idx, 1u);
    const Vec4D br = D4Load(d2, b + idx, 0u), bi = D4Load(d2, b + idx, 1u);
    Vec4D acc_r = D4Load(d2, out + idx, 0u), acc_i = D4Load(d2, out + idx, 1u);
    ComplexMulAccScaled(d2, ar.lo, ai.lo, br.lo, bi.lo, vscale, acc_r.lo, acc_i.lo);
    ComplexMulAccScaled(d2, ar.hi, ai.hi, br.hi, bi.hi, vscale, acc_r.hi, acc_i.hi);
    D4Store(acc_r, d2, out + idx, 0u);
    D4Store(acc_i, d2, out + idx, 1u);
  }
}

template <typename D2 = Double2Tag>
HWY_NOINLINE void ZConvolveNoAccuDouble4(const double* a,
                                         const double* b,
                                         double* out,
                                         std::size_t total_scalars,
                                         double scale,
                                         TransformKind kind = TransformKind::kReal) noexcept {
  const D2 d2;
  const Double2Vec vscale = hn::Set(d2, scale);
  std::size_t idx = 0u;
  if (kind == TransformKind::kReal && total_scalars >= 8u) {
    const Vec4D ar = D4Load(d2, a, 0u), ai = D4Load(d2, a, 1u);
    const Vec4D br = D4Load(d2, b, 0u), bi = D4Load(d2, b, 1u);
    const auto lane0 = hn::FirstN(d2, 1u);
    const Double2Vec ar_br = hn::Mul(ar.lo, br.lo);
    const Double2Vec ai_bi = hn::Mul(ai.lo, bi.lo);
    Vec4D out_r, out_i;
    out_r.lo = hn::Mul(hn::IfThenElse(lane0, ar_br, hn::NegMulAdd(ai.lo, bi.lo, ar_br)), vscale);
    out_i.lo = hn::Mul(
        hn::IfThenElse(lane0, ai_bi, hn::MulAdd(ai.lo, br.lo, hn::Mul(ar.lo, bi.lo))), vscale);
    ComplexMulScaled(d2, ar.hi, ai.hi, br.hi, bi.hi, vscale, out_r.hi, out_i.hi);
    D4Store(out_r, d2, out, 0u);
    D4Store(out_i, d2, out, 1u);
    idx = 8u;
  }
  for (; idx + 16u <= total_scalars; idx += 16u) {
    Vec4D out_r0, out_i0, out_r1, out_i1;
    const Vec4D ar0 = D4Load(d2, a + idx, 0u), ai0 = D4Load(d2, a + idx, 1u);
    const Vec4D br0 = D4Load(d2, b + idx, 0u), bi0 = D4Load(d2, b + idx, 1u);
    ComplexMulScaled(d2, ar0.lo, ai0.lo, br0.lo, bi0.lo, vscale, out_r0.lo, out_i0.lo);
    ComplexMulScaled(d2, ar0.hi, ai0.hi, br0.hi, bi0.hi, vscale, out_r0.hi, out_i0.hi);

    const Vec4D ar1 = D4Load(d2, a + idx, 2u), ai1 = D4Load(d2, a + idx, 3u);
    const Vec4D br1 = D4Load(d2, b + idx, 2u), bi1 = D4Load(d2, b + idx, 3u);
    ComplexMulScaled(d2, ar1.lo, ai1.lo, br1.lo, bi1.lo, vscale, out_r1.lo, out_i1.lo);
    ComplexMulScaled(d2, ar1.hi, ai1.hi, br1.hi, bi1.hi, vscale, out_r1.hi, out_i1.hi);

    D4Store(out_r0, d2, out + idx, 0u);
    D4Store(out_i0, d2, out + idx, 1u);
    D4Store(out_r1, d2, out + idx, 2u);
    D4Store(out_i1, d2, out + idx, 3u);
  }
  if (idx + 8u <= total_scalars) {
    const Vec4D ar = D4Load(d2, a + idx, 0u), ai = D4Load(d2, a + idx, 1u);
    const Vec4D br = D4Load(d2, b + idx, 0u), bi = D4Load(d2, b + idx, 1u);
    Vec4D out_r, out_i;
    ComplexMulScaled(d2, ar.lo, ai.lo, br.lo, bi.lo, vscale, out_r.lo, out_i.lo);
    ComplexMulScaled(d2, ar.hi, ai.hi, br.hi, bi.hi, vscale, out_r.hi, out_i.hi);
    D4Store(out_r, d2, out + idx, 0u);
    D4Store(out_i, d2, out + idx, 1u);
  }
}

template <typename D2 = Double2Tag>
HWY_NOINLINE void ZConvertZeroPhaseDouble4(const double* in,
                                           double* out,
                                           std::size_t total_scalars,
                                           double factor) noexcept {
  const D2 d2;
  const Double2Vec vfactor = hn::Set(d2, factor);
  const Double2Vec zero = hn::Zero(d2);
  std::size_t idx = 0u;
  if (total_scalars >= 8u) {
    const Vec4D in_r = D4Load(d2, in, 0u);
    const Double2Vec in_i_lo = hn::LoadU(d2, in + 4u);
    D4Store(D4MulS(vfactor, in_r), d2, out, 0u);
    hn::StoreU(hn::IfThenElseZero(hn::FirstN(d2, 1u), hn::Mul(in_i_lo, vfactor)), d2, out + 4u);
    hn::StoreU(zero, d2, out + 6u);
    idx = 8u;
  }
  for (; idx + 8u <= total_scalars; idx += 8u) {
    D4Store(D4MulS(vfactor, D4Load(d2, in + idx, 0u)), d2, out + idx, 0u);
    D4Store({zero, zero}, d2, out + idx, 1u);
  }
}

template <typename D2 = Double2Tag>
HWY_NOINLINE void ZConvolveZeroPhaseDouble4(const double* x,
                                            const double* zp,
                                            double* out,
                                            std::size_t total_scalars) noexcept {
  const D2 d2;
  std::size_t idx = 0u;
  if (total_scalars >= 8u) {
    const Vec4D gain_r = D4Load(d2, zp, 0u);
    const Double2Vec gain_i_lo =
        hn::IfThenElse(hn::FirstN(d2, 1u), hn::LoadU(d2, zp + 4u), gain_r.lo);
    const Vec4D xr = D4Load(d2, x, 0u), xi = D4Load(d2, x, 1u);
    D4Store({hn::Mul(xr.lo, gain_r.lo), hn::Mul(xr.hi, gain_r.hi)}, d2, out, 0u);
    D4Store({hn::Mul(xi.lo, gain_i_lo), hn::Mul(xi.hi, gain_r.hi)}, d2, out, 1u);
    idx = 8u;
  }
  for (; idx + 8u <= total_scalars; idx += 8u) {
    const Vec4D gain = D4Load(d2, zp + idx, 0u);
    const Vec4D xr = D4Load(d2, x + idx, 0u), xi = D4Load(d2, x + idx, 1u);
    D4Store({hn::Mul(xr.lo, gain.lo), hn::Mul(xr.hi, gain.hi)}, d2, out + idx, 0u);
    D4Store({hn::Mul(xi.lo, gain.lo), hn::Mul(xi.hi, gain.hi)}, d2, out + idx, 1u);
  }
}

#endif  // HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_KERNELS_DOUBLE4_PAIR_INL_HPP_
