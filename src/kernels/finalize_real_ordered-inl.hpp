// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Based on FFTPACKv4 by Paul N. Swarztrauber (NCAR, 1985).
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Fused ordered real finalize (RealFinalize + forward RunReorder) and
// preprocess (backward RunReorder + RealPreprocess) for fixed-width w = 2, 4
// and 32-register w = 8 tiers, eliminating the separate full-array reorder
// sweep while remaining bit-for-bit identical (std::memcmp == 0).

#if defined(HWYMYPFFFT_KERNELS_FINALIZE_REAL_ORDERED_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYMYPFFFT_KERNELS_FINALIZE_REAL_ORDERED_INL_HPP_
#undef HWYMYPFFFT_KERNELS_FINALIZE_REAL_ORDERED_INL_HPP_
#else
#define HWYMYPFFFT_KERNELS_FINALIZE_REAL_ORDERED_INL_HPP_
#endif

#include <cstddef>

#include "src/kernels/finalize_real-inl.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// Whether RealFinalizeOrdered / RealPreprocessOrdered fuse finalize/preprocess
// with reorder in registers without introducing spills (all w=2/4 fixed-width
// targets, plus w=8 on 32-register targets like AVX-512; excludes scalar,
// 16-YMM AVX2 f32 w=8, SVE, and scalable VLA targets).
template <class D>
inline constexpr bool kFuseRealOrdered =
    (HWY_TARGET != HWY_SCALAR) && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE &&
    ((hn::MaxLanes(D{}) == 2u) || (hn::MaxLanes(D{}) == 4u) ||
     (hn::MaxLanes(D{}) == 8u && HWY_REGISTERS >= 32));

// Fused RealFinalize + forward RunReorder for w = 2, 4 (and w = 8 on 32-reg
// ISAs), writing directly into the ascending and mirrored output segments to
// eliminate a full-array DRAM read/write pass on ordered forward real FFTs.
template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void RealFinalizeOrdered(D d,
                                      std::size_t ncvec,
                                      const T* HWY_RESTRICT in,
                                      T* HWY_RESTRICT out,
                                      const T* HWY_RESTRICT e,
                                      const double* HWY_RESTRICT w_twiddles,
                                      T* HWY_RESTRICT tile_scratch) noexcept {
  const std::size_t w = hn::Lanes(d);
  const std::size_t dk = ncvec / w;
  const std::size_t seg_pairs = dk * w;
  const std::size_t seg_scalars = 2u * seg_pairs;

  // Block 0: run exact finalize + edge bins into tile_scratch + w, then scatter
  // into segment headers/tails for bit-for-bit identity with RealFinalize+Reorder.
  hn::StoreU(hn::Zero(d), d, tile_scratch);
  const T* zero_ptr = tile_scratch;
  T* blk0 = tile_scratch + w;
  RealFinalizeBlock(d, zero_ptr, zero_ptr, in + w, e, w_twiddles, blk0, static_cast<T*>(nullptr));
  RealFinalizeEdges(w, in, in + (2u * ncvec - 1u) * w, w_twiddles, blk0);

  for (std::size_t h = 0; h < w / 2u; ++h) {
    // Scalar copy for block 0 avoids narrow-store (RealFinalizeEdges) -> wide-load
    // STLF stalls on tile_scratch while staying bit-for-bit identical.
    T* even_out = out + (2u * h) * seg_scalars;
    const T* re_even = blk0 + (4u * h) * w;
    const T* im_even = blk0 + (4u * h + 1u) * w;
    for (std::size_t j = 0; j < w; ++j) {
      even_out[2u * j] = re_even[j];
      even_out[2u * j + 1u] = im_even[j];
    }
    T* odd_out = out + (2u * h + 1u) * seg_scalars;
    const T* re0 = blk0 + (4u * h + 2u) * w;
    const T* im0 = blk0 + (4u * h + 3u) * w;
    odd_out[0] = re0[0];
    odd_out[1] = im0[0];
    for (std::size_t j = 1u; j < w; ++j) {
      const std::size_t dst_pair = seg_pairs - j;
      odd_out[2u * dst_pair] = re0[j];
      odd_out[2u * dst_pair + 1u] = im0[j];
    }
  }

  if constexpr (hn::MaxLanes(D{}) == 2u) {
    if (w == 2u) {
      T* seg0 = out;
      T* seg1_rev = out + 2u * seg_scalars - 2u;
      for (std::size_t b = 1u; b < dk; ++b) {
        const T* inb = in + (4u * b - 1u) * 2u;
        const T* eb = e + b * 4u;
        auto r0 = VLoad(d, inb, 0u), i0 = VLoad(d, inb, 1u);
        auto r1 = VLoad(d, inb, 2u), i1 = VLoad(d, inb, 3u);
        Transpose2x2(d, r0, r1);
        Transpose2x2(d, i0, i1);
        ComplexMul(d, r1, i1, VLoad(d, eb, 0u), VLoad(d, eb, 1u), r1, i1);
        hn::StoreInterleaved2(hn::Add(r0, r1), hn::Add(i0, i1), d, seg0 + 4u * b);
        hn::StoreInterleaved2(hn::Reverse(d, hn::Sub(r0, r1)), hn::Reverse(d, hn::Sub(i1, i0)), d,
                              seg1_rev - 4u * b);
      }
      return;
    }
  }

  if constexpr (hn::MaxLanes(D{}) == 4u) {
    if (w == 4u) {
      T* seg0 = out;
      T* seg1_rev = out + 2u * seg_scalars - 6u;
      T* seg2 = out + 2u * seg_scalars;
      T* seg3_rev = out + 4u * seg_scalars - 6u;
      for (std::size_t b = 1u; b < dk; ++b) {
        const T* inb = in + (8u * b - 1u) * 4u;
        const T* eb = e + b * 24u;
        auto r0 = VLoad(d, inb, 0u), i0 = VLoad(d, inb, 1u);
        auto r1 = VLoad(d, inb, 2u), i1 = VLoad(d, inb, 3u);
        auto r2 = VLoad(d, inb, 4u), i2 = VLoad(d, inb, 5u);
        auto r3 = VLoad(d, inb, 6u), i3 = VLoad(d, inb, 7u);
        Transpose4x4(d, r0, r1, r2, r3);
        Transpose4x4(d, i0, i1, i2, i3);
        ComplexMul(d, r1, i1, VLoad(d, eb, 0u), VLoad(d, eb, 1u), r1, i1);
        ComplexMul(d, r2, i2, VLoad(d, eb, 2u), VLoad(d, eb, 3u), r2, i2);
        ComplexMul(d, r3, i3, VLoad(d, eb, 4u), VLoad(d, eb, 5u), r3, i3);
        const auto sr0 = hn::Add(r0, r2), dr0 = hn::Sub(r0, r2);
        const auto sr1 = hn::Add(r1, r3), dr1 = hn::Sub(r3, r1);
        const auto si0 = hn::Add(i0, i2), di0 = hn::Sub(i0, i2);
        const auto si1 = hn::Add(i1, i3), di1 = hn::Sub(i3, i1);
        StoreInterleaved2Fast(hn::Add(sr0, sr1), hn::Add(si0, si1), d, seg0 + 8u * b);
        StoreInterleaved2RevFast(hn::Sub(sr0, sr1), hn::Sub(si1, si0), d, seg3_rev - 8u * b);
        StoreInterleaved2RevFast(hn::Add(dr0, di1), hn::Sub(dr1, di0), d, seg1_rev - 8u * b);
        StoreInterleaved2Fast(hn::Sub(dr0, di1), hn::Add(dr1, di0), d, seg2 + 8u * b);
      }
      return;
    }
  }

  if constexpr (hn::MaxLanes(D{}) == 8u && HWY_REGISTERS >= 32) {
    if (w == 8u) {
      T* seg0 = out;
      T* seg1_rev = out + 2u * seg_scalars - 14u;
      T* seg2 = out + 2u * seg_scalars;
      T* seg3_rev = out + 4u * seg_scalars - 14u;
      T* seg4 = out + 4u * seg_scalars;
      T* seg5_rev = out + 6u * seg_scalars - 14u;
      T* seg6 = out + 6u * seg_scalars;
      T* seg7_rev = out + 8u * seg_scalars - 14u;
      for (std::size_t b = 1u; b < dk; ++b) {
        const T* in0 = in + (16u * b - 1u) * 8u;
        const T* in1 = in + (16u * b) * 8u;
        const T* in_rest = in + (16u * b + 1u) * 8u;
        const T* eb = e + b * 112u;
        const T* const re_row[8] = {in0,
                                    in_rest + 0u * 8u,  in_rest + 2u * 8u,  in_rest + 4u * 8u,
                                    in_rest + 6u * 8u,  in_rest + 8u * 8u,  in_rest + 10u * 8u,
                                    in_rest + 12u * 8u};
        const T* const im_row[8] = {in1,
                                    in_rest + 1u * 8u,  in_rest + 3u * 8u,  in_rest + 5u * 8u,
                                    in_rest + 7u * 8u,  in_rest + 9u * 8u,  in_rest + 11u * 8u,
                                    in_rest + 13u * 8u};
        hn::VFromD<D> r0, r1, r2, r3, r4, r5, r6, r7, i0, i1, i2, i3, i4, i5, i6, i7;
        LoadTranspose8x8(d, re_row, 0u, r0, r1, r2, r3, r4, r5, r6, r7);
        LoadTranspose8x8(d, im_row, 0u, i0, i1, i2, i3, i4, i5, i6, i7);
        ComplexMul(d, r1, i1, VLoad(d, eb, 0u),  VLoad(d, eb, 1u),  r1, i1);
        ComplexMul(d, r2, i2, VLoad(d, eb, 2u),  VLoad(d, eb, 3u),  r2, i2);
        ComplexMul(d, r3, i3, VLoad(d, eb, 4u),  VLoad(d, eb, 5u),  r3, i3);
        ComplexMul(d, r4, i4, VLoad(d, eb, 6u),  VLoad(d, eb, 7u),  r4, i4);
        ComplexMul(d, r5, i5, VLoad(d, eb, 8u),  VLoad(d, eb, 9u),  r5, i5);
        ComplexMul(d, r6, i6, VLoad(d, eb, 10u), VLoad(d, eb, 11u), r6, i6);
        ComplexMul(d, r7, i7, VLoad(d, eb, 12u), VLoad(d, eb, 13u), r7, i7);
        Dft8InReg<-1>(d, r0, i0, r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7);
        hn::StoreInterleaved2(r0, i0, d, seg0 + 16u * b);
        hn::StoreInterleaved2(hn::Reverse(d, r7), hn::Reverse(d, hn::Neg(i7)), d,
                              seg1_rev - 16u * b);
        hn::StoreInterleaved2(r1, i1, d, seg2 + 16u * b);
        hn::StoreInterleaved2(hn::Reverse(d, r6), hn::Reverse(d, hn::Neg(i6)), d,
                              seg3_rev - 16u * b);
        hn::StoreInterleaved2(r2, i2, d, seg4 + 16u * b);
        hn::StoreInterleaved2(hn::Reverse(d, r5), hn::Reverse(d, hn::Neg(i5)), d,
                              seg5_rev - 16u * b);
        hn::StoreInterleaved2(r3, i3, d, seg6 + 16u * b);
        hn::StoreInterleaved2(hn::Reverse(d, r4), hn::Reverse(d, hn::Neg(i4)), d,
                              seg7_rev - 16u * b);
      }
      return;
    }
  }
}

// Fused backward RunReorder + RealPreprocess for w = 2, 4 (and w = 8 on 32-reg
// ISAs), reading directly from ascending and mirrored ordered input segments to
// eliminate a full-array DRAM read/write pass on ordered backward real FFTs.
template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void RealPreprocessOrdered(D d,
                                        std::size_t ncvec,
                                        const T* HWY_RESTRICT in,
                                        T* HWY_RESTRICT out,
                                        const T* HWY_RESTRICT e,
                                        const double* HWY_RESTRICT w_twiddles,
                                        T* HWY_RESTRICT tile_scratch) noexcept {
  const std::size_t w = hn::Lanes(d);
  const std::size_t dk = ncvec / w;
  const std::size_t seg_pairs = dk * w;
  const std::size_t seg_scalars = 2u * seg_pairs;

  // Block 0: unpack edge/first-block vectors into tile_scratch + 2*w (fits
  // inside tile_scratch[2*kMaxW*kMaxW + 2*kMaxW]), capture xr/xi, and run
  // RealPreprocessBlock(first=true) into out + w.
  T* xr = tile_scratch;
  T* xi = tile_scratch + w;
  T* blk0 = tile_scratch + 2u * w;
  for (std::size_t h = 0; h < w / 2u; ++h) {
    const T* even_in = in + (2u * h) * seg_scalars;
    hn::VFromD<D> re;
    hn::VFromD<D> im;
    hn::LoadInterleaved2(d, even_in, re, im);
    VStore(re, d, blk0, 4u * h);
    VStore(im, d, blk0, 4u * h + 1u);

    const T* odd_in = in + (2u * h + 1u) * seg_scalars;
    T* re0 = blk0 + (4u * h + 2u) * w;
    T* im0 = blk0 + (4u * h + 3u) * w;
    re0[0] = odd_in[0];
    im0[0] = odd_in[1];
    for (std::size_t j = 1u; j < w; ++j) {
      const std::size_t src_pair = seg_pairs - j;
      re0[j] = odd_in[2u * src_pair];
      im0[j] = odd_in[2u * src_pair + 1u];
    }
  }
  for (std::size_t q = 0; q < w; ++q) {
    xr[q] = blk0[(2u * q + 0u) * w];
    xi[q] = blk0[(2u * q + 1u) * w];
  }
  RealPreprocessBlock(d, blk0, e, w_twiddles, out + w, true, static_cast<T*>(nullptr));

  if constexpr (hn::MaxLanes(D{}) == 2u) {
    if (w == 2u) {
      const T* seg0 = in;
      const T* seg1_rev = in + 2u * seg_scalars - 2u;
      for (std::size_t b = 1u; b < dk; ++b) {
        const T* eb = e + b * 4u;
        T* outb = out + (4u * b - 1u) * 2u;
        hn::VFromD<D> z0r, z0i, rev_r1, rev_i1;
        hn::LoadInterleaved2(d, seg0 + 4u * b, z0r, z0i);
        hn::LoadInterleaved2(d, seg1_rev - 4u * b, rev_r1, rev_i1);
        const auto z1r = hn::Reverse(d, rev_r1);
        const auto z1i = hn::Neg(hn::Reverse(d, rev_i1));
        auto r0 = hn::Add(z0r, z1r), i0 = hn::Add(z0i, z1i);
        auto r1 = hn::Sub(z0r, z1r), i1 = hn::Sub(z0i, z1i);
        ComplexMulConj(d, r1, i1, VLoad(d, eb, 0u), VLoad(d, eb, 1u), r1, i1);
        Transpose2x2(d, r0, r1);
        Transpose2x2(d, i0, i1);
        VStore(r0, d, outb, 0u);
        VStore(i0, d, outb, 1u);
        VStore(r1, d, outb, 2u);
        VStore(i1, d, outb, 3u);
      }
    }
  } else if constexpr (hn::MaxLanes(D{}) == 4u) {
    if (w == 4u) {
      const T* seg0 = in;
      const T* seg1_rev = in + 2u * seg_scalars - 6u;
      const T* seg2 = in + 2u * seg_scalars;
      const T* seg3_rev = in + 4u * seg_scalars - 6u;
      for (std::size_t b = 1u; b < dk; ++b) {
        const T* eb = e + b * 24u;
        T* outb = out + (8u * b - 1u) * 4u;
        hn::VFromD<D> r0, i0, r1, i1, r2, i2, r3, i3;
        LoadInterleaved2Fast(d, seg0 + 8u * b, r0, i0);
        LoadInterleaved2RevFast(d, seg1_rev - 8u * b, r1, i1);
        LoadInterleaved2Fast(d, seg2 + 8u * b, r2, i2);
        LoadInterleaved2RevFast(d, seg3_rev - 8u * b, r3, i3);
        const auto sr0 = hn::Add(r0, r3), dr0 = hn::Sub(r0, r3);
        const auto sr1 = hn::Add(r1, r2), dr1 = hn::Sub(r1, r2);
        const auto si0 = hn::Add(i0, i3), di0 = hn::Sub(i0, i3);
        const auto si1 = hn::Add(i1, i2), di1 = hn::Sub(i1, i2);
        r0 = hn::Add(sr0, sr1); r2 = hn::Sub(sr0, sr1);
        r1 = hn::Sub(dr0, si1); r3 = hn::Add(dr0, si1);
        i0 = hn::Sub(di0, di1); i2 = hn::Add(di0, di1);
        i1 = hn::Sub(si0, dr1); i3 = hn::Add(si0, dr1);
        ComplexMulConj(d, r1, i1, VLoad(d, eb, 0u), VLoad(d, eb, 1u), r1, i1);
        ComplexMulConj(d, r2, i2, VLoad(d, eb, 2u), VLoad(d, eb, 3u), r2, i2);
        ComplexMulConj(d, r3, i3, VLoad(d, eb, 4u), VLoad(d, eb, 5u), r3, i3);
        Transpose4x4(d, r0, r1, r2, r3);
        Transpose4x4(d, i0, i1, i2, i3);
        VStore(r0, d, outb, 0u); VStore(i0, d, outb, 1u);
        VStore(r1, d, outb, 2u); VStore(i1, d, outb, 3u);
        VStore(r2, d, outb, 4u); VStore(i2, d, outb, 5u);
        VStore(r3, d, outb, 6u); VStore(i3, d, outb, 7u);
      }
    }
  } else if constexpr (hn::MaxLanes(D{}) == 8u && HWY_REGISTERS >= 32) {
    if (w == 8u) {
      const T* seg0 = in;
      const T* seg1_rev = in + 2u * seg_scalars - 14u;
      const T* seg2 = in + 2u * seg_scalars;
      const T* seg3_rev = in + 4u * seg_scalars - 14u;
      const T* seg4 = in + 4u * seg_scalars;
      const T* seg5_rev = in + 6u * seg_scalars - 14u;
      const T* seg6 = in + 6u * seg_scalars;
      const T* seg7_rev = in + 8u * seg_scalars - 14u;
      for (std::size_t b = 1u; b < dk; ++b) {
        const T* eb = e + b * 112u;
        T* outb = out + (16u * b - 1u) * 8u;
        hn::VFromD<D> r0, i0, r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7;
        hn::LoadInterleaved2(d, seg0 + 16u * b, r0, i0);
        hn::LoadInterleaved2(d, seg1_rev - 16u * b, r7, i7);
        r7 = hn::Reverse(d, r7);
        i7 = hn::Neg(hn::Reverse(d, i7));
        hn::LoadInterleaved2(d, seg2 + 16u * b, r1, i1);
        hn::LoadInterleaved2(d, seg3_rev - 16u * b, r6, i6);
        r6 = hn::Reverse(d, r6);
        i6 = hn::Neg(hn::Reverse(d, i6));
        hn::LoadInterleaved2(d, seg4 + 16u * b, r2, i2);
        hn::LoadInterleaved2(d, seg5_rev - 16u * b, r5, i5);
        r5 = hn::Reverse(d, r5);
        i5 = hn::Neg(hn::Reverse(d, i5));
        hn::LoadInterleaved2(d, seg6 + 16u * b, r3, i3);
        hn::LoadInterleaved2(d, seg7_rev - 16u * b, r4, i4);
        r4 = hn::Reverse(d, r4);
        i4 = hn::Neg(hn::Reverse(d, i4));
        Dft8InReg<+1>(d, r0, i0, r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7);
        ComplexMulConj(d, r1, i1, VLoad(d, eb, 0u),  VLoad(d, eb, 1u),  r1, i1);
        ComplexMulConj(d, r2, i2, VLoad(d, eb, 2u),  VLoad(d, eb, 3u),  r2, i2);
        ComplexMulConj(d, r3, i3, VLoad(d, eb, 4u),  VLoad(d, eb, 5u),  r3, i3);
        ComplexMulConj(d, r4, i4, VLoad(d, eb, 6u),  VLoad(d, eb, 7u),  r4, i4);
        ComplexMulConj(d, r5, i5, VLoad(d, eb, 8u),  VLoad(d, eb, 9u),  r5, i5);
        ComplexMulConj(d, r6, i6, VLoad(d, eb, 10u), VLoad(d, eb, 11u), r6, i6);
        ComplexMulConj(d, r7, i7, VLoad(d, eb, 12u), VLoad(d, eb, 13u), r7, i7);
        Transpose8x8(d, r0, r1, r2, r3, r4, r5, r6, r7);
        Transpose8x8(d, i0, i1, i2, i3, i4, i5, i6, i7);
        VStore(r0, d, outb, 0u);  VStore(i0, d, outb, 1u);
        VStore(r1, d, outb, 2u);  VStore(i1, d, outb, 3u);
        VStore(r2, d, outb, 4u);  VStore(i2, d, outb, 5u);
        VStore(r3, d, outb, 6u);  VStore(i3, d, outb, 7u);
        VStore(r4, d, outb, 8u);  VStore(i4, d, outb, 9u);
        VStore(r5, d, outb, 10u); VStore(i5, d, outb, 11u);
        VStore(r6, d, outb, 12u); VStore(i6, d, outb, 13u);
        VStore(r7, d, outb, 14u); VStore(i7, d, outb, 15u);
      }
    }
  }

  RealPreprocessEdges(w, xr, xi, w_twiddles, out, out + (2u * ncvec - 1u) * w);
}

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_KERNELS_FINALIZE_REAL_ORDERED_INL_HPP_
