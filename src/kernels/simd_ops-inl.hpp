// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Core Google Highway SIMD primitives for HwyMyPFFFT:
// - FMA complex arithmetic (matching pffft VCPLXMUL / VCPLXMULCONJ / SVMADD / SVMSUB)
// - 128-bit-block-safe 2x2, 4x4, and 8x8 in-register transposes, and an 8x8
//   transpose that loads half rows
// - VLA-safe tiled transpose fallback for lanes >= 16 (AVX-512 f32, SVE/RVV)

#if defined(HWYMYPFFFT_KERNELS_SIMD_OPS_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYMYPFFFT_KERNELS_SIMD_OPS_INL_HPP_
#undef HWYMYPFFFT_KERNELS_SIMD_OPS_INL_HPP_
#else
#define HWYMYPFFFT_KERNELS_SIMD_OPS_INL_HPP_
#endif

#include <cstddef>
#include <cstdint>

#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// Widest vector the transforms use: 512 bits. It bounds the finalize tile, which
// lives on the stack. Only scalable targets wider than that are affected.
template <typename T>
using WideTag = hn::CappedTag<T, 64u / sizeof(T)>;

// Targets sixteen lanes wide have an eight-lane tier between their own width and
// the four-lane fallback. try_create only picks it on them, so elsewhere its
// entry points forward to the native-width kernels, which are the same width.
template <typename T>
inline constexpr bool kHasEightLaneTier = hn::MaxLanes(WideTag<T>()) > 8u;

// Unaligned vector load/store indexed in units of `hn::Lanes(d)`.
// Safe for arbitrary caller buffers aligned only to alignof(T).
template <class D, typename T = hn::TFromD<D>>
HWY_INLINE hn::VFromD<D> VLoad(D d, const T* ptr, std::size_t vec_idx) noexcept {
  return hn::LoadU(d, ptr + vec_idx * hn::Lanes(d));
}

template <class D, class V = hn::VFromD<D>, typename T = hn::TFromD<D>>
HWY_INLINE void VStore(V v, D d, T* ptr, std::size_t vec_idx) noexcept {
  hn::StoreU(v, d, ptr + vec_idx * hn::Lanes(d));
}

// Cross-lane-free interleaved pair load/store for 256-bit x86 double vectors
// (4 doubles = two 128-bit halves): pure Highway InterleaveLower/InterleaveUpper
// + 128-bit LowerHalf/UpperHalf/Combine avoid vperm2f128/vinsertf128/vpermpd
// cross-lane shuffles while staying bit-for-bit identical and unaligned-safe.
// Preprocessor guard skips name lookup of non-scalar ops under HWY_SCALAR.
template <class D, class V = hn::VFromD<D>, typename T = hn::TFromD<D>>
HWY_INLINE void StoreInterleaved2Fast(V re, V im, D d, T* HWY_RESTRICT dst) noexcept {
#if HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE && HWY_ARCH_X86
  if constexpr (sizeof(T) == 8 && HWY_MAX_LANES_D(D) == 4) {
    const hn::Half<D> dh;
    const V lo = hn::InterleaveLower(d, re, im);  // [re0, im0 | re2, im2]
    const V hi = hn::InterleaveUpper(d, re, im);  // [re1, im1 | re3, im3]
    hn::StoreU(hn::LowerHalf(dh, lo), dh, dst);
    hn::StoreU(hn::LowerHalf(dh, hi), dh, dst + 2u);
    hn::StoreU(hn::UpperHalf(dh, lo), dh, dst + 4u);
    hn::StoreU(hn::UpperHalf(dh, hi), dh, dst + 6u);
    return;
  }
#endif
  hn::StoreInterleaved2(re, im, d, dst);
}

template <class D, class V = hn::VFromD<D>, typename T = hn::TFromD<D>>
HWY_INLINE void StoreInterleaved2RevFast(V re, V im, D d, T* HWY_RESTRICT dst) noexcept {
#if HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE && HWY_ARCH_X86
  if constexpr (sizeof(T) == 8 && HWY_MAX_LANES_D(D) == 4) {
    const hn::Half<D> dh;
    const V lo = hn::InterleaveLower(d, re, im);  // [re0, im0 | re2, im2]
    const V hi = hn::InterleaveUpper(d, re, im);  // [re1, im1 | re3, im3]
    hn::StoreU(hn::UpperHalf(dh, hi), dh, dst);
    hn::StoreU(hn::UpperHalf(dh, lo), dh, dst + 2u);
    hn::StoreU(hn::LowerHalf(dh, hi), dh, dst + 4u);
    hn::StoreU(hn::LowerHalf(dh, lo), dh, dst + 6u);
    return;
  }
#endif
  hn::StoreInterleaved2(hn::Reverse(d, re), hn::Reverse(d, im), d, dst);
}

template <class D, class V = hn::VFromD<D>, typename T = hn::TFromD<D>>
HWY_INLINE void LoadInterleaved2Fast(D d, const T* HWY_RESTRICT src, V& re, V& im) noexcept {
#if HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE && HWY_ARCH_X86
  if constexpr (sizeof(T) == 8 && HWY_MAX_LANES_D(D) == 4) {
    const hn::Half<D> dh;
    const V lo = hn::Combine(d, hn::LoadU(dh, src + 4u), hn::LoadU(dh, src));
    const V hi = hn::Combine(d, hn::LoadU(dh, src + 6u), hn::LoadU(dh, src + 2u));
    re = hn::InterleaveLower(d, lo, hi);
    im = hn::InterleaveUpper(d, lo, hi);
    return;
  }
#endif
  hn::LoadInterleaved2(d, src, re, im);
}

template <class D, class V = hn::VFromD<D>, typename T = hn::TFromD<D>>
HWY_INLINE void LoadInterleaved2RevFast(D d, const T* HWY_RESTRICT src, V& re, V& im) noexcept {
#if HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE && HWY_ARCH_X86
  if constexpr (sizeof(T) == 8 && HWY_MAX_LANES_D(D) == 4) {
    const hn::Half<D> dh;
    const V lo = hn::Combine(d, hn::LoadU(dh, src + 2u), hn::LoadU(dh, src + 6u));
    const V hi = hn::Combine(d, hn::LoadU(dh, src), hn::LoadU(dh, src + 4u));
    re = hn::InterleaveLower(d, lo, hi);
    im = hn::InterleaveUpper(d, lo, hi);
    return;
  }
#endif
  hn::LoadInterleaved2(d, src, re, im);
  re = hn::Reverse(d, re);
  im = hn::Reverse(d, im);
}

// The (re, im) vectors i and i + 1 of a pass's input or output. With kPairs they
// are 2 * Lanes(d) interleaved scalars, the caller's layout, at the same
// address as the two split vectors.
template <bool kPairs, class D, class V = hn::VFromD<D>, typename T = hn::TFromD<D>>
HWY_INLINE void LoadCplx(D d, const T* ptr, std::size_t i, V& re, V& im) noexcept {
  if constexpr (kPairs) {
    LoadInterleaved2Fast(d, ptr + i * hn::Lanes(d), re, im);
  } else {
    re = VLoad(d, ptr, i);
    im = VLoad(d, ptr, i + 1u);
  }
}

template <bool kPairs, class D, class V = hn::VFromD<D>, typename T = hn::TFromD<D>>
HWY_INLINE void StoreCplx(D d, V re, V im, T* ptr, std::size_t i) noexcept {
  if constexpr (kPairs) {
    StoreInterleaved2Fast(re, im, d, ptr + i * hn::Lanes(d));
  } else {
    VStore(re, d, ptr, i);
    VStore(im, d, ptr, i + 1u);
  }
}

// Radix-4 passes over arrays of at least this many bytes store whole cache
// lines. The drivers enable it on AArch64 only, where it has been measured.
constexpr std::size_t kWholeLineMinBytes = 32u * 1024u;

// Broadcast twiddle (re, im) of butterfly kWhich (0 or 1) of a two-butterfly
// step; `wa` points at the real part for the first butterfly. With 16-byte float
// vectors one load covers both butterflies, so a step holds one register per leg
// instead of four. The line kernels need that to keep their loops off the stack.
template <int kWhich, class D, typename T = hn::TFromD<D>, class V = hn::VFromD<D>>
HWY_INLINE void StepTwiddle(D d, const T* HWY_RESTRICT wa, V& wr, V& wi) noexcept {
  if constexpr (HWY_MAX_LANES_D(D) * sizeof(T) < 16u) {
    // narrower vectors never take the line kernels; this only has to compile
    wr = hn::Set(d, wa[2 * kWhich]);
    wi = hn::Set(d, wa[2 * kWhich + 1]);
  } else if constexpr (sizeof(T) == 4) {
    const auto t = hn::LoadU(d, wa);
    wr = hn::Broadcast<2 * kWhich>(t);
    wi = hn::Broadcast<2 * kWhich + 1>(t);
  } else {
    const auto t = hn::LoadU(d, wa + 2 * kWhich);
    wr = hn::Broadcast<0>(t);
    wi = hn::Broadcast<1>(t);
  }
}

// c + scalar * v  (matches pffft SVMADD(f, v, c))
template <class D, class V = hn::VFromD<D>, typename T = hn::TFromD<D>>
HWY_INLINE V SvmAdd(D d, T scalar, V v, V c) noexcept {
  return hn::MulAdd(hn::Set(d, scalar), v, c);
}

// c - scalar * v  (matches pffft SVMSUB(f, v, c) = c - f * v)
template <class D, class V = hn::VFromD<D>, typename T = hn::TFromD<D>>
HWY_INLINE V SvmSub(D d, T scalar, V v, V c) noexcept {
  return hn::NegMulAdd(hn::Set(d, scalar), v, c);
}

// Compile-time sign-directed add/sub (matches pffft VADD_FSIGN / VSUB_FSIGN).
template <int kFsign, class V>
HWY_INLINE V AddFsign(V a, V b) noexcept {
  if constexpr (kFsign < 0) {
    return hn::Sub(a, b);
  } else {
    return hn::Add(a, b);
  }
}

template <int kFsign, class V>
HWY_INLINE V SubFsign(V a, V b) noexcept {
  if constexpr (kFsign < 0) {
    return hn::Add(a, b);
  } else {
    return hn::Sub(a, b);
  }
}

// Complex multiply using native Highway FMA primitives (safe when out aliases a):
//   out_re = ar * br - ai * bi
//   out_im = ar * bi + ai * br
template <class D, class V = hn::VFromD<D>>
HWY_INLINE void ComplexMul(D /*d*/, V ar, V ai, V br, V bi, V& out_re, V& out_im) noexcept {
  const V tmp = hn::Mul(ar, bi);
  out_re = hn::NegMulAdd(ai, bi, hn::Mul(ar, br));
  out_im = hn::MulAdd(ai, br, tmp);
}

// Conjugate complex multiply (matches pffft VCPLXMULCONJ, safe when out aliases a):
//   out_re = ar * br + ai * bi
//   out_im = ai * br - ar * bi
template <class D, class V = hn::VFromD<D>>
HWY_INLINE void ComplexMulConj(D /*d*/, V ar, V ai, V br, V bi, V& out_re, V& out_im) noexcept {
  const V tmp = hn::Mul(ai, bi);
  out_im = hn::NegMulAdd(ar, bi, hn::Mul(ai, br));
  out_re = hn::MulAdd(ar, br, tmp);
}

// Complex multiply with compile-time imaginary sign on twiddle (br + i * kFsign * bi):
//   kFsign < 0: out = a * conj(b)
//   kFsign > 0: out = a * b
template <int kFsign, class D, class V = hn::VFromD<D>>
HWY_INLINE void ComplexMulFsign(D d, V& ar, V& ai, V br, V bi) noexcept {
  if constexpr (kFsign < 0) {
    ComplexMulConj(d, ar, ai, br, bi, ar, ai);
  } else {
    ComplexMul(d, ar, ai, br, bi, ar, ai);
  }
}

// Complex multiply-accumulate with scalar gain:
//   acc_re += scale * (ar * br - ai * bi)
//   acc_im += scale * (ar * bi + ai * br)
template <class D, class V = hn::VFromD<D>>
HWY_INLINE void ComplexMulAccScaled(D d, V ar, V ai, V br, V bi, V vscale,
                                    V& acc_re, V& acc_im) noexcept {
  V prod_re;
  V prod_im;
  ComplexMul(d, ar, ai, br, bi, prod_re, prod_im);
  acc_re = hn::MulAdd(prod_re, vscale, acc_re);
  acc_im = hn::MulAdd(prod_im, vscale, acc_im);
}

// Complex multiply-store with scalar gain:
//   out_re = scale * (ar * br - ai * bi)
//   out_im = scale * (ar * bi + ai * br)
template <class D, class V = hn::VFromD<D>>
HWY_INLINE void ComplexMulScaled(D d, V ar, V ai, V br, V bi, V vscale,
                                 V& out_re, V& out_im) noexcept {
  V prod_re;
  V prod_im;
  ComplexMul(d, ar, ai, br, bi, prod_re, prod_im);
  out_re = hn::Mul(prod_re, vscale);
  out_im = hn::Mul(prod_im, vscale);
}

// 2x2 in-register transpose (for lanes == 2, e.g. 128-bit double on NEON/SSE2/WASM).
template <class D, class V = hn::VFromD<D>>
HWY_INLINE void Transpose2x2([[maybe_unused]] D d,
                             [[maybe_unused]] V& r0,
                             [[maybe_unused]] V& r1) noexcept {
#if HWY_TARGET != HWY_SCALAR  // no interleave or concat ops there
  if constexpr (hn::MaxLanes(D{}) >= 2u) {
    const V t0 = hn::InterleaveLower(d, r0, r1);
    const V t1 = hn::InterleaveUpper(d, r0, r1);
    r0 = t0;
    r1 = t1;
  }
#endif
}

// 4x4 in-register transpose (for lanes == 4):
// Respects Highway's 128-bit-block semantics for BOTH:
//   - float (4 x 32b = 128b = 1 block): NEON, SSE4.2, WASM128, CappedTag<float, 4>
//   - double (4 x 64b = 256b = 2 blocks): AVX2, SVE-256, CappedTag<double, 4>
template <class D, class V = hn::VFromD<D>, typename T = hn::TFromD<D>>
HWY_INLINE void Transpose4x4([[maybe_unused]] D d,
                             [[maybe_unused]] V& r0,
                             [[maybe_unused]] V& r1,
                             [[maybe_unused]] V& r2,
                             [[maybe_unused]] V& r3) noexcept {
#if HWY_TARGET != HWY_SCALAR  // no interleave or concat ops there
  if constexpr (hn::MaxLanes(D{}) >= 4u) {
    const V t0 = hn::InterleaveLower(d, r0, r1);
    const V t1 = hn::InterleaveUpper(d, r0, r1);
    const V t2 = hn::InterleaveLower(d, r2, r3);
    const V t3 = hn::InterleaveUpper(d, r2, r3);
    if constexpr (sizeof(T) == 4) {
      // 1 block of 128 bits: t0=[r00,r10,r01,r11], t1=[r02,r12,r03,r13]
      r0 = hn::ConcatLowerLower(d, t2, t0);
      r1 = hn::ConcatUpperUpper(d, t2, t0);
      r2 = hn::ConcatLowerLower(d, t3, t1);
      r3 = hn::ConcatUpperUpper(d, t3, t1);
    } else {
      // 2 blocks of 128 bits (AVX2 double): t0=[r00,r10|r02,r12], t1=[r01,r11|r03,r13]
      r0 = hn::ConcatLowerLower(d, t2, t0);
      r1 = hn::ConcatLowerLower(d, t3, t1);
      r2 = hn::ConcatUpperUpper(d, t2, t0);
      r3 = hn::ConcatUpperUpper(d, t3, t1);
    }
  }
#endif
}

// 8x8 in-register transpose (for lanes == 8):
// Respects Highway's 128-bit-block semantics for BOTH:
//   - float (8 x 32b = 256b = 2 blocks): AVX2 float, SVE-256 float
//   - double (8 x 64b = 512b = 4 blocks): AVX-512 double, SVE-512 double
// Staged to keep live register footprint <= 12 vector regs on AVX2 (16 YMM).
template <class D, class V = hn::VFromD<D>, typename T = hn::TFromD<D>>
HWY_INLINE void Transpose8x8([[maybe_unused]] D d,
                             [[maybe_unused]] V& r0,
                             [[maybe_unused]] V& r1,
                             [[maybe_unused]] V& r2,
                             [[maybe_unused]] V& r3,
                             [[maybe_unused]] V& r4,
                             [[maybe_unused]] V& r5,
                             [[maybe_unused]] V& r6,
                             [[maybe_unused]] V& r7) noexcept {
#if HWY_TARGET != HWY_SCALAR  // no interleave or concat ops there
  if constexpr (hn::MaxLanes(D{}) >= 8u) {
    if constexpr (sizeof(T) == 4) {
      // 2 blocks of 4 floats (256-bit)
      const hn::Repartition<std::uint64_t, D> d64;
      const V a0 = hn::InterleaveLower(d, r0, r1);
      const V a1 = hn::InterleaveUpper(d, r0, r1);
      const V a2 = hn::InterleaveLower(d, r2, r3);
      const V a3 = hn::InterleaveUpper(d, r2, r3);
      const V b0 = hn::BitCast(d, hn::InterleaveLower(d64, hn::BitCast(d64, a0), hn::BitCast(d64, a2)));
      const V b1 = hn::BitCast(d, hn::InterleaveUpper(d64, hn::BitCast(d64, a0), hn::BitCast(d64, a2)));
      const V b2 = hn::BitCast(d, hn::InterleaveLower(d64, hn::BitCast(d64, a1), hn::BitCast(d64, a3)));
      const V b3 = hn::BitCast(d, hn::InterleaveUpper(d64, hn::BitCast(d64, a1), hn::BitCast(d64, a3)));

      const V a4 = hn::InterleaveLower(d, r4, r5);
      const V a5 = hn::InterleaveUpper(d, r4, r5);
      const V a6 = hn::InterleaveLower(d, r6, r7);
      const V a7 = hn::InterleaveUpper(d, r6, r7);
      const V b4 = hn::BitCast(d, hn::InterleaveLower(d64, hn::BitCast(d64, a4), hn::BitCast(d64, a6)));
      const V b5 = hn::BitCast(d, hn::InterleaveUpper(d64, hn::BitCast(d64, a4), hn::BitCast(d64, a6)));
      const V b6 = hn::BitCast(d, hn::InterleaveLower(d64, hn::BitCast(d64, a5), hn::BitCast(d64, a7)));
      const V b7 = hn::BitCast(d, hn::InterleaveUpper(d64, hn::BitCast(d64, a5), hn::BitCast(d64, a7)));

      r0 = hn::ConcatLowerLower(d, b4, b0);
      r1 = hn::ConcatLowerLower(d, b5, b1);
      r2 = hn::ConcatLowerLower(d, b6, b2);
      r3 = hn::ConcatLowerLower(d, b7, b3);
      r4 = hn::ConcatUpperUpper(d, b4, b0);
      r5 = hn::ConcatUpperUpper(d, b5, b1);
      r6 = hn::ConcatUpperUpper(d, b6, b2);
      r7 = hn::ConcatUpperUpper(d, b7, b3);
    } else {
      // 4 blocks of 2 doubles (512-bit)
      const V a0 = hn::InterleaveLower(d, r0, r1);
      const V a1 = hn::InterleaveUpper(d, r0, r1);
      const V a2 = hn::InterleaveLower(d, r2, r3);
      const V a3 = hn::InterleaveUpper(d, r2, r3);
      const V b0 = hn::InterleaveLowerBlocks(d, a0, a2);
      const V b1 = hn::InterleaveLowerBlocks(d, a1, a3);
      const V b2 = hn::InterleaveUpperBlocks(d, a0, a2);
      const V b3 = hn::InterleaveUpperBlocks(d, a1, a3);

      const V a4 = hn::InterleaveLower(d, r4, r5);
      const V a5 = hn::InterleaveUpper(d, r4, r5);
      const V a6 = hn::InterleaveLower(d, r6, r7);
      const V a7 = hn::InterleaveUpper(d, r6, r7);
      const V b4 = hn::InterleaveLowerBlocks(d, a4, a6);
      const V b5 = hn::InterleaveLowerBlocks(d, a5, a7);
      const V b6 = hn::InterleaveUpperBlocks(d, a4, a6);
      const V b7 = hn::InterleaveUpperBlocks(d, a5, a7);

      r0 = hn::ConcatLowerLower(d, b4, b0);
      r1 = hn::ConcatLowerLower(d, b5, b1);
      r2 = hn::ConcatUpperUpper(d, b4, b0);
      r3 = hn::ConcatUpperUpper(d, b5, b1);
      r4 = hn::ConcatLowerLower(d, b6, b2);
      r5 = hn::ConcatLowerLower(d, b7, b3);
      r6 = hn::ConcatUpperUpper(d, b6, b2);
      r7 = hn::ConcatUpperUpper(d, b7, b3);
    }
  }
#endif
}

// dst_row(c)[j] = src_row(j)[c] for j, c in [0, w), w a multiple of 8: the
// strided copies of the wide finalize, done as 8x8 transposes of half rows.
template <class D, class Src, class Dst, typename T = hn::TFromD<D>>
HWY_INLINE void TransposeByOctets(D, std::size_t w, Src src_row, Dst dst_row) noexcept {
  const hn::CappedTag<T, 8> dh;
  for (std::size_t jq = 0; jq < w; jq += 8u) {
    for (std::size_t cq = 0; cq < w; cq += 8u) {
      auto r0 = hn::LoadU(dh, src_row(jq + 0u) + cq), r1 = hn::LoadU(dh, src_row(jq + 1u) + cq);
      auto r2 = hn::LoadU(dh, src_row(jq + 2u) + cq), r3 = hn::LoadU(dh, src_row(jq + 3u) + cq);
      auto r4 = hn::LoadU(dh, src_row(jq + 4u) + cq), r5 = hn::LoadU(dh, src_row(jq + 5u) + cq);
      auto r6 = hn::LoadU(dh, src_row(jq + 6u) + cq), r7 = hn::LoadU(dh, src_row(jq + 7u) + cq);
      Transpose8x8(dh, r0, r1, r2, r3, r4, r5, r6, r7);
      hn::StoreU(r0, dh, dst_row(cq + 0u) + jq); hn::StoreU(r1, dh, dst_row(cq + 1u) + jq);
      hn::StoreU(r2, dh, dst_row(cq + 2u) + jq); hn::StoreU(r3, dh, dst_row(cq + 3u) + jq);
      hn::StoreU(r4, dh, dst_row(cq + 4u) + jq); hn::StoreU(r5, dh, dst_row(cq + 5u) + jq);
      hn::StoreU(r6, dh, dst_row(cq + 6u) + jq); hn::StoreU(r7, dh, dst_row(cq + 7u) + jq);
    }
  }
}

// The 4x4 transpose inside each 128-bit block of float vectors.
template <class D, class V = hn::VFromD<D>>
HWY_INLINE void TransposeBlocks4x4([[maybe_unused]] D d,
                                   [[maybe_unused]] V& r0,
                                   [[maybe_unused]] V& r1,
                                   [[maybe_unused]] V& r2,
                                   [[maybe_unused]] V& r3) noexcept {
#if HWY_TARGET != HWY_SCALAR  // no interleave ops there
  const hn::Repartition<std::uint64_t, D> d64;
  const auto t0 = hn::BitCast(d64, hn::InterleaveLower(d, r0, r1));
  const auto t1 = hn::BitCast(d64, hn::InterleaveUpper(d, r0, r1));
  const auto t2 = hn::BitCast(d64, hn::InterleaveLower(d, r2, r3));
  const auto t3 = hn::BitCast(d64, hn::InterleaveUpper(d, r2, r3));
  r0 = hn::BitCast(d, hn::InterleaveLower(d64, t0, t2));
  r1 = hn::BitCast(d, hn::InterleaveUpper(d64, t0, t2));
  r2 = hn::BitCast(d, hn::InterleaveLower(d64, t1, t3));
  r3 = hn::BitCast(d, hn::InterleaveUpper(d64, t1, t3));
#endif
}

// Loads the 8 rows of 8 elements at row[m] + at and transposes them: c_j lane m
// is row[m][at + j]. Lanes(d) must be 8. For float, rows m and m + 4 meet in one
// vector as they are loaded, which leaves 16 shuffles inside 128-bit blocks
// where loading whole rows takes 24, half of them across blocks.
template <class D, class V = hn::VFromD<D>, typename T = hn::TFromD<D>>
HWY_INLINE void LoadTranspose8x8(D d, const T* const (&row)[8], std::size_t at,
                                 V& c0, V& c1, V& c2, V& c3,
                                 V& c4, V& c5, V& c6, V& c7) noexcept {
#if HWY_TARGET != HWY_SCALAR  // no halves there
  // Half<D> is 4 lanes only for a tag capped at 8.
  if constexpr (sizeof(T) == 4 && hn::MaxLanes(D{}) == 8u) {
    const hn::Half<D> dh;
    const auto join = [&](std::size_t m, std::size_t j) {
      return hn::Combine(d, hn::LoadU(dh, row[m + 4u] + at + j), hn::LoadU(dh, row[m] + at + j));
    };
    c0 = join(0u, 0u); c1 = join(1u, 0u); c2 = join(2u, 0u); c3 = join(3u, 0u);
    TransposeBlocks4x4(d, c0, c1, c2, c3);
    c4 = join(0u, 4u); c5 = join(1u, 4u); c6 = join(2u, 4u); c7 = join(3u, 4u);
    TransposeBlocks4x4(d, c4, c5, c6, c7);
    return;
  }
#endif
  c0 = hn::LoadU(d, row[0] + at); c1 = hn::LoadU(d, row[1] + at);
  c2 = hn::LoadU(d, row[2] + at); c3 = hn::LoadU(d, row[3] + at);
  c4 = hn::LoadU(d, row[4] + at); c5 = hn::LoadU(d, row[5] + at);
  c6 = hn::LoadU(d, row[6] + at); c7 = hn::LoadU(d, row[7] + at);
  Transpose8x8(d, c0, c1, c2, c3, c4, c5, c6, c7);
}

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_KERNELS_SIMD_OPS_INL_HPP_
