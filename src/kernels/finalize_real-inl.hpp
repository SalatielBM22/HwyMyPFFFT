// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Based on FFTPACKv4 by Paul N. Swarztrauber (NCAR, 1985).
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Real 2D Cooley-Tukey finalize / preprocess combine passes (direct port of
// marton78/pffft REAL_FINALIZE / REAL_PREPROCESS) for lanes = 1, 2, 4, 8 in
// registers and VLA-safe L1-tiled fallback for lanes >= 16.

#if defined(HWYMYPFFFT_KERNELS_FINALIZE_REAL_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYMYPFFFT_KERNELS_FINALIZE_REAL_INL_HPP_
#undef HWYMYPFFFT_KERNELS_FINALIZE_REAL_INL_HPP_
#else
#define HWYMYPFFFT_KERNELS_FINALIZE_REAL_INL_HPP_
#endif

#include <cstddef>

#include "src/kernels/finalize_cplx-inl.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// The DFT-8 edge bins for four lanes, written out in T as upstream computes
// them (REAL_FINALIZE_EDGE, REAL_PREPROCESS_EDGE). The double-precision table
// loops of the other widths cost up to a fifth of a short real transform here.
template <typename T>
HWY_INLINE void RealFinalizeEdges4(const T* HWY_RESTRICT cr,
                                   const T* HWY_RESTRICT ci,
                                   T* HWY_RESTRICT out) noexcept {
  const T r = static_cast<T>(0.70710678118654752440);
  const T c0 = cr[0], c1 = cr[1], c2 = cr[2], c3 = cr[3];
  const T v0 = ci[0], v2 = ci[2];
  const T sum = r * (ci[1] + ci[3]), diff = r * (ci[1] - ci[3]);
  out[0] = (c0 + c2) + (c1 + c3);
  out[4] = (c0 + c2) - (c1 + c3);
  out[8] = v0 + diff;
  out[12] = -v2 - sum;
  out[16] = c0 - c2;
  out[20] = c3 - c1;
  out[24] = v0 - diff;
  out[28] = v2 - sum;
}

template <typename T>
HWY_INLINE void RealPreprocessEdges4(const T* HWY_RESTRICT xr,
                                     const T* HWY_RESTRICT xi,
                                     T* HWY_RESTRICT out_cr,
                                     T* HWY_RESTRICT out_ci) noexcept {
  const T r2 = static_cast<T>(1.41421356237309504880);
  const T two = static_cast<T>(2);
  const T sum0 = xr[0] + xi[0], diff0 = xr[0] - xi[0];
  const T diff13 = xr[1] - xr[3], sum13 = xi[1] + xi[3];
  out_cr[0] = sum0 + two * xr[2];
  out_cr[1] = diff0 - two * xi[2];
  out_cr[2] = sum0 - two * xr[2];
  out_cr[3] = diff0 + two * xi[2];
  out_ci[0] = two * (xr[1] + xr[3]);
  out_ci[1] = r2 * (diff13 - sum13);
  out_ci[2] = two * (xi[3] - xi[1]);
  out_ci[3] = -r2 * (diff13 + sum13);
}

template <class D, typename T = hn::TFromD<D>>
HWY_INLINE void RealFinalizeBlock(D d,
                                  const T* in0_ptr,
                                  const T* in1_ptr,
                                  const T* in_rest,
                                  const T* eb_ptr,
                                  const double* HWY_RESTRICT w_twiddles,
                                  T* out_block,
                                  T* tile_scratch) noexcept {
  const std::size_t w = hn::Lanes(d);
  if constexpr (hn::MaxLanes(D{}) >= 2u) {
  if (w == 2u) {
    auto r0 = hn::LoadU(d, in0_ptr), i0 = hn::LoadU(d, in1_ptr);
    auto r1 = VLoad(d, in_rest, 0u), i1 = VLoad(d, in_rest, 1u);
    Transpose2x2(d, r0, r1);
    Transpose2x2(d, i0, i1);
    ComplexMul(d, r1, i1, VLoad(d, eb_ptr, 0u), VLoad(d, eb_ptr, 1u), r1, i1);
    VStore(hn::Add(r0, r1), d, out_block, 0u);
    VStore(hn::Add(i0, i1), d, out_block, 1u);
    VStore(hn::Sub(r0, r1), d, out_block, 2u);
    VStore(hn::Sub(i1, i0), d, out_block, 3u);
    return;
  }
  }

  if constexpr (hn::MaxLanes(D{}) >= 4u) {
  if (w == 4u) {
    auto r0 = hn::LoadU(d, in0_ptr), i0 = hn::LoadU(d, in1_ptr);
    auto r1 = VLoad(d, in_rest, 0u), i1 = VLoad(d, in_rest, 1u);
    auto r2 = VLoad(d, in_rest, 2u), i2 = VLoad(d, in_rest, 3u);
    auto r3 = VLoad(d, in_rest, 4u), i3 = VLoad(d, in_rest, 5u);
    Transpose4x4(d, r0, r1, r2, r3);
    Transpose4x4(d, i0, i1, i2, i3);
    ComplexMul(d, r1, i1, VLoad(d, eb_ptr, 0u), VLoad(d, eb_ptr, 1u), r1, i1);
    ComplexMul(d, r2, i2, VLoad(d, eb_ptr, 2u), VLoad(d, eb_ptr, 3u), r2, i2);
    ComplexMul(d, r3, i3, VLoad(d, eb_ptr, 4u), VLoad(d, eb_ptr, 5u), r3, i3);
    const auto sr0 = hn::Add(r0, r2), dr0 = hn::Sub(r0, r2);
    const auto sr1 = hn::Add(r1, r3), dr1 = hn::Sub(r3, r1);
    const auto si0 = hn::Add(i0, i2), di0 = hn::Sub(i0, i2);
    const auto si1 = hn::Add(i1, i3), di1 = hn::Sub(i3, i1);
    VStore(hn::Add(sr0, sr1), d, out_block, 0u);
    VStore(hn::Add(si0, si1), d, out_block, 1u);
    VStore(hn::Add(dr0, di1), d, out_block, 2u);
    VStore(hn::Sub(dr1, di0), d, out_block, 3u);
    VStore(hn::Sub(dr0, di1), d, out_block, 4u);
    VStore(hn::Add(dr1, di0), d, out_block, 5u);
    VStore(hn::Sub(sr0, sr1), d, out_block, 6u);
    VStore(hn::Sub(si1, si0), d, out_block, 7u);
    return;
  }
  }

  if constexpr (hn::MaxLanes(D{}) >= 8u) {
  if (w == 8u) {
    const T* const re_row[8] = {in0_ptr,
                                in_rest + 0u * w,  in_rest + 2u * w, in_rest + 4u * w,
                                in_rest + 6u * w,  in_rest + 8u * w, in_rest + 10u * w,
                                in_rest + 12u * w};
    const T* const im_row[8] = {in1_ptr,
                                in_rest + 1u * w,  in_rest + 3u * w, in_rest + 5u * w,
                                in_rest + 7u * w,  in_rest + 9u * w, in_rest + 11u * w,
                                in_rest + 13u * w};
    hn::VFromD<D> r0, r1, r2, r3, r4, r5, r6, r7, i0, i1, i2, i3, i4, i5, i6, i7;
    LoadTranspose8x8(d, re_row, 0u, r0, r1, r2, r3, r4, r5, r6, r7);
    LoadTranspose8x8(d, im_row, 0u, i0, i1, i2, i3, i4, i5, i6, i7);
    ComplexMul(d, r1, i1, VLoad(d, eb_ptr, 0u),  VLoad(d, eb_ptr, 1u),  r1, i1);
    ComplexMul(d, r2, i2, VLoad(d, eb_ptr, 2u),  VLoad(d, eb_ptr, 3u),  r2, i2);
    ComplexMul(d, r3, i3, VLoad(d, eb_ptr, 4u),  VLoad(d, eb_ptr, 5u),  r3, i3);
    ComplexMul(d, r4, i4, VLoad(d, eb_ptr, 6u),  VLoad(d, eb_ptr, 7u),  r4, i4);
    ComplexMul(d, r5, i5, VLoad(d, eb_ptr, 8u),  VLoad(d, eb_ptr, 9u),  r5, i5);
    ComplexMul(d, r6, i6, VLoad(d, eb_ptr, 10u), VLoad(d, eb_ptr, 11u), r6, i6);
    ComplexMul(d, r7, i7, VLoad(d, eb_ptr, 12u), VLoad(d, eb_ptr, 13u), r7, i7);
    Dft8InReg<-1>(d, r0, i0, r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7);
    VStore(r0, d, out_block, 0u);  VStore(i0, d, out_block, 1u);
    VStore(r7, d, out_block, 2u);  VStore(hn::Neg(i7), d, out_block, 3u);
    VStore(r1, d, out_block, 4u);  VStore(i1, d, out_block, 5u);
    VStore(r6, d, out_block, 6u);  VStore(hn::Neg(i6), d, out_block, 7u);
    VStore(r2, d, out_block, 8u);  VStore(i2, d, out_block, 9u);
    VStore(r5, d, out_block, 10u); VStore(hn::Neg(i5), d, out_block, 11u);
    VStore(r3, d, out_block, 12u); VStore(i3, d, out_block, 13u);
    VStore(r4, d, out_block, 14u); VStore(hn::Neg(i4), d, out_block, 15u);
    return;
  }
  }

  T* tr = tile_scratch;
  T* ti = tile_scratch + w * w;
  TransposeByOctets(
      d, w, [&](std::size_t j) { return j == 0u ? in0_ptr : in_rest + (2u * (j - 1u)) * w; },
      [&](std::size_t c) { return tr + c * w; });
  TransposeByOctets(
      d, w, [&](std::size_t j) { return j == 0u ? in1_ptr : in_rest + (2u * j - 1u) * w; },
      [&](std::size_t c) { return ti + c * w; });
  for (std::size_t c = 1u; c < w; ++c) {
    auto rc = VLoad(d, tr, c), ic = VLoad(d, ti, c);
    ComplexMul(d, rc, ic, VLoad(d, eb_ptr, 2u * (c - 1u)),
               VLoad(d, eb_ptr, 2u * (c - 1u) + 1u), rc, ic);
    VStore(rc, d, tr, c); VStore(ic, d, ti, c);
  }
  DftWideInTile<-1>(d, tr, ti, w_twiddles);
  for (std::size_t h = 0; h < w / 2u; ++h) {
    VStore(VLoad(d, tr, h), d, out_block, 4u * h + 0u);
    VStore(VLoad(d, ti, h), d, out_block, 4u * h + 1u);
    VStore(VLoad(d, tr, w - 1u - h), d, out_block, 4u * h + 2u);
    VStore(hn::Neg(VLoad(d, ti, w - 1u - h)), d, out_block, 4u * h + 3u);
  }
}

template <typename T>
HWY_INLINE void RealFinalizeEdges(std::size_t w,
                                  const T* HWY_RESTRICT cr,
                                  const T* HWY_RESTRICT ci,
                                  const double* HWY_RESTRICT w_twiddles,
                                  T* HWY_RESTRICT out) noexcept {
  if (w == 4u) {
    RealFinalizeEdges4(cr, ci, out);
    return;
  }
  const std::size_t period = 2u * w;
  double sum_dc = 0.0, sum_nyq = 0.0;
  for (std::size_t c = 0; c < w; ++c) {
    const double v = static_cast<double>(cr[c]);
    sum_dc += v;
    sum_nyq += ((c & 1u) == 0u) ? v : -v;
  }
  out[0u * w] = static_cast<T>(sum_dc);
  out[1u * w] = static_cast<T>(sum_nyq);

  for (std::size_t h = 1u; h < w / 2u; ++h) {
    double re = 0.0, im = 0.0;
    for (std::size_t c = 0; c < w; ++c) {
      const std::size_t idx = (2u * c * h) % period;
      const double cv = w_twiddles[2u * idx + 0u];
      const double sv = w_twiddles[2u * idx + 1u];
      const double v = static_cast<double>(cr[c]);
      re += v * cv;
      im -= v * sv;
    }
    out[(4u * h + 0u) * w] = static_cast<T>(re);
    out[(4u * h + 1u) * w] = static_cast<T>(im);
  }

  for (std::size_t h = 0u; h < w / 2u; ++h) {
    double re = 0.0, im = 0.0;
    for (std::size_t c = 0; c < w; ++c) {
      const std::size_t idx = (c * (2u * h + 1u)) % period;
      const double cv = w_twiddles[2u * idx + 0u];
      const double sv = w_twiddles[2u * idx + 1u];
      const double v = static_cast<double>(ci[c]);
      re += v * cv;
      im -= v * sv;
    }
    out[(4u * h + 2u) * w] = static_cast<T>(re);
    out[(4u * h + 3u) * w] = static_cast<T>(im);
  }
}

template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void RealFinalize(D d,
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
  const std::size_t blk_vecs = 2u * w;
  const std::size_t e_stride = 2u * (w - 1u) * w;

  hn::StoreU(hn::Zero(d), d, tile_scratch);
  const T* zero_ptr = tile_scratch;
  T* work_tile = tile_scratch + w;

  const T* cr = in;
  const T* ci = in + (2u * ncvec - 1u) * w;
  RealFinalizeBlock(d, zero_ptr, zero_ptr, in + w, e, w_twiddles, out, work_tile);
  RealFinalizeEdges(w, cr, ci, w_twiddles, out);

  for (std::size_t b = 1u; b < dk; ++b) {
    RealFinalizeBlock(d, in + (blk_vecs * b - 1u) * w, in + (blk_vecs * b) * w,
                      in + (blk_vecs * b + 1u) * w, e + b * e_stride, w_twiddles,
                      out + (blk_vecs * b) * w, work_tile);
  }
}

// Whether RealFinalizeOrdered fuses finalize + forward reorder in registers
// without introducing spills (all w=2/4 fixed-width targets, plus w=8 on
// 32-register targets like AVX-512; excludes 16-YMM AVX2 f32 w=8 and VLA).
template <class D>
inline constexpr bool kFuseRealFinalizeOrdered =
    !HWY_HAVE_SCALABLE &&
    ((hn::MaxLanes(D{}) == 2u) || (hn::MaxLanes(D{}) == 4u) ||
     (hn::MaxLanes(D{}) == 8u && HWY_REGISTERS >= 32));

// Fused RealFinalize + forward RunReorder for w = 2, 4 (and w = 8 on 32-reg
// ISAs), writing directly into the ascending and mirrored output segments to
// eliminate a full-array DRAM read/write pass on large ordered real transforms.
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
    T* even_out = out + (2u * h) * seg_scalars;
    hn::StoreInterleaved2(VLoad(d, blk0, 4u * h), VLoad(d, blk0, 4u * h + 1u), d, even_out);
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
        hn::StoreInterleaved2(hn::Add(sr0, sr1), hn::Add(si0, si1), d, seg0 + 8u * b);
        hn::StoreInterleaved2(hn::Reverse(d, hn::Sub(sr0, sr1)),
                              hn::Reverse(d, hn::Sub(si1, si0)), d, seg3_rev - 8u * b);
        hn::StoreInterleaved2(hn::Reverse(d, hn::Add(dr0, di1)),
                              hn::Reverse(d, hn::Sub(dr1, di0)), d, seg1_rev - 8u * b);
        hn::StoreInterleaved2(hn::Sub(dr0, di1), hn::Add(dr1, di0), d, seg2 + 8u * b);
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

template <class D, typename T = hn::TFromD<D>>
HWY_INLINE void RealPreprocessBlock(D d,
                                    const T* in_block,
                                    const T* eb_ptr,
                                    const double* HWY_RESTRICT w_twiddles,
                                    T* out_block,
                                    bool first,
                                    T* tile_scratch) noexcept {
  const std::size_t w = hn::Lanes(d);
  if constexpr (hn::MaxLanes(D{}) >= 2u) {
  if (w == 2u) {
    const auto z0r = VLoad(d, in_block, 0u), z0i = VLoad(d, in_block, 1u);
    const auto z1r = VLoad(d, in_block, 2u), z1i = hn::Neg(VLoad(d, in_block, 3u));
    auto r0 = hn::Add(z0r, z1r), i0 = hn::Add(z0i, z1i);
    auto r1 = hn::Sub(z0r, z1r), i1 = hn::Sub(z0i, z1i);
    ComplexMulConj(d, r1, i1, VLoad(d, eb_ptr, 0u), VLoad(d, eb_ptr, 1u), r1, i1);
    Transpose2x2(d, r0, r1);
    Transpose2x2(d, i0, i1);
    std::size_t o = 0u;
    if (!first) { VStore(r0, d, out_block, o++); VStore(i0, d, out_block, o++); }
    VStore(r1, d, out_block, o++); VStore(i1, d, out_block, o++);
    return;
  }
  }

  if constexpr (hn::MaxLanes(D{}) >= 4u) {
  if (w == 4u) {
    auto r0 = VLoad(d, in_block, 0u), i0 = VLoad(d, in_block, 1u);
    auto r1 = VLoad(d, in_block, 2u), i1 = VLoad(d, in_block, 3u);
    auto r2 = VLoad(d, in_block, 4u), i2 = VLoad(d, in_block, 5u);
    auto r3 = VLoad(d, in_block, 6u), i3 = VLoad(d, in_block, 7u);
    const auto sr0 = hn::Add(r0, r3), dr0 = hn::Sub(r0, r3);
    const auto sr1 = hn::Add(r1, r2), dr1 = hn::Sub(r1, r2);
    const auto si0 = hn::Add(i0, i3), di0 = hn::Sub(i0, i3);
    const auto si1 = hn::Add(i1, i2), di1 = hn::Sub(i1, i2);
    r0 = hn::Add(sr0, sr1); r2 = hn::Sub(sr0, sr1);
    r1 = hn::Sub(dr0, si1); r3 = hn::Add(dr0, si1);
    i0 = hn::Sub(di0, di1); i2 = hn::Add(di0, di1);
    i1 = hn::Sub(si0, dr1); i3 = hn::Add(si0, dr1);
    ComplexMulConj(d, r1, i1, VLoad(d, eb_ptr, 0u), VLoad(d, eb_ptr, 1u), r1, i1);
    ComplexMulConj(d, r2, i2, VLoad(d, eb_ptr, 2u), VLoad(d, eb_ptr, 3u), r2, i2);
    ComplexMulConj(d, r3, i3, VLoad(d, eb_ptr, 4u), VLoad(d, eb_ptr, 5u), r3, i3);
    Transpose4x4(d, r0, r1, r2, r3);
    Transpose4x4(d, i0, i1, i2, i3);
    std::size_t o = 0u;
    if (!first) { VStore(r0, d, out_block, o++); VStore(i0, d, out_block, o++); }
    VStore(r1, d, out_block, o++); VStore(i1, d, out_block, o++);
    VStore(r2, d, out_block, o++); VStore(i2, d, out_block, o++);
    VStore(r3, d, out_block, o++); VStore(i3, d, out_block, o++);
    return;
  }
  }

  if constexpr (hn::MaxLanes(D{}) >= 8u) {
  if (w == 8u) {
    auto r0 = VLoad(d, in_block, 0u),  i0 = VLoad(d, in_block, 1u);
    auto r7 = VLoad(d, in_block, 2u),  i7 = hn::Neg(VLoad(d, in_block, 3u));
    auto r1 = VLoad(d, in_block, 4u),  i1 = VLoad(d, in_block, 5u);
    auto r6 = VLoad(d, in_block, 6u),  i6 = hn::Neg(VLoad(d, in_block, 7u));
    auto r2 = VLoad(d, in_block, 8u),  i2 = VLoad(d, in_block, 9u);
    auto r5 = VLoad(d, in_block, 10u), i5 = hn::Neg(VLoad(d, in_block, 11u));
    auto r3 = VLoad(d, in_block, 12u), i3 = VLoad(d, in_block, 13u);
    auto r4 = VLoad(d, in_block, 14u), i4 = hn::Neg(VLoad(d, in_block, 15u));
    Dft8InReg<+1>(d, r0, i0, r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7);
    ComplexMulConj(d, r1, i1, VLoad(d, eb_ptr, 0u),  VLoad(d, eb_ptr, 1u),  r1, i1);
    ComplexMulConj(d, r2, i2, VLoad(d, eb_ptr, 2u),  VLoad(d, eb_ptr, 3u),  r2, i2);
    ComplexMulConj(d, r3, i3, VLoad(d, eb_ptr, 4u),  VLoad(d, eb_ptr, 5u),  r3, i3);
    ComplexMulConj(d, r4, i4, VLoad(d, eb_ptr, 6u),  VLoad(d, eb_ptr, 7u),  r4, i4);
    ComplexMulConj(d, r5, i5, VLoad(d, eb_ptr, 8u),  VLoad(d, eb_ptr, 9u),  r5, i5);
    ComplexMulConj(d, r6, i6, VLoad(d, eb_ptr, 10u), VLoad(d, eb_ptr, 11u), r6, i6);
    ComplexMulConj(d, r7, i7, VLoad(d, eb_ptr, 12u), VLoad(d, eb_ptr, 13u), r7, i7);
    Transpose8x8(d, r0, r1, r2, r3, r4, r5, r6, r7);
    Transpose8x8(d, i0, i1, i2, i3, i4, i5, i6, i7);
    std::size_t o = 0u;
    if (!first) { VStore(r0, d, out_block, o++); VStore(i0, d, out_block, o++); }
    VStore(r1, d, out_block, o++); VStore(i1, d, out_block, o++);
    VStore(r2, d, out_block, o++); VStore(i2, d, out_block, o++);
    VStore(r3, d, out_block, o++); VStore(i3, d, out_block, o++);
    VStore(r4, d, out_block, o++); VStore(i4, d, out_block, o++);
    VStore(r5, d, out_block, o++); VStore(i5, d, out_block, o++);
    VStore(r6, d, out_block, o++); VStore(i6, d, out_block, o++);
    VStore(r7, d, out_block, o++); VStore(i7, d, out_block, o++);
    return;
  }
  }

  T* tr = tile_scratch;
  T* ti = tile_scratch + w * w;
  for (std::size_t h = 0; h < w / 2u; ++h) {
    VStore(VLoad(d, in_block, 4u * h + 0u), d, tr, h);
    VStore(VLoad(d, in_block, 4u * h + 1u), d, ti, h);
    VStore(VLoad(d, in_block, 4u * h + 2u), d, tr, w - 1u - h);
    VStore(hn::Neg(VLoad(d, in_block, 4u * h + 3u)), d, ti, w - 1u - h);
  }
  DftWideInTile<+1>(d, tr, ti, w_twiddles);
  for (std::size_t c = 1u; c < w; ++c) {
    auto rc = VLoad(d, tr, c), ic = VLoad(d, ti, c);
    ComplexMulConj(d, rc, ic, VLoad(d, eb_ptr, 2u * (c - 1u)),
                   VLoad(d, eb_ptr, 2u * (c - 1u) + 1u), rc, ic);
    VStore(rc, d, tr, c); VStore(ic, d, ti, c);
  }
  // The first block has no row 0 in the output: it goes to a spare row instead.
  HWY_ALIGN T spare[hn::MaxLanes(D{})];
  const std::size_t skip = first ? 1u : 0u;
  TransposeByOctets(d, w, [&](std::size_t c) { return tr + c * w; }, [&](std::size_t j) {
    return j < skip ? spare : out_block + (2u * (j - skip)) * w;
  });
  TransposeByOctets(d, w, [&](std::size_t c) { return ti + c * w; }, [&](std::size_t j) {
    return j < skip ? spare : out_block + (2u * (j - skip) + 1u) * w;
  });
}

template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void RealPreprocess(D d,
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
  const std::size_t blk_vecs = 2u * w;
  const std::size_t e_stride = 2u * (w - 1u) * w;
  const std::size_t period = 2u * w;

  T* xr = tile_scratch;
  T* xi = tile_scratch + w;
  T* work_tile = tile_scratch + 2u * w;
  for (std::size_t q = 0; q < w; ++q) {
    xr[q] = in[(2u * q + 0u) * w];
    xi[q] = in[(2u * q + 1u) * w];
  }

  RealPreprocessBlock(d, in, e, w_twiddles, out + w, true, work_tile);
  for (std::size_t b = 1u; b < dk; ++b) {
    RealPreprocessBlock(d, in + (blk_vecs * b) * w, e + b * e_stride, w_twiddles,
                        out + (blk_vecs * b - 1u) * w, false, work_tile);
  }

  T* out_cr = out;
  T* out_ci = out + (2u * ncvec - 1u) * w;
  if (w == 4u) {
    RealPreprocessEdges4(xr, xi, out_cr, out_ci);
    return;
  }

  const double xr0 = static_cast<double>(xr[0]);
  const double xi0 = static_cast<double>(xi[0]);
  for (std::size_t c = 0; c < w; ++c) {
    double cr_c = xr0 + (((c & 1u) == 0u) ? xi0 : -xi0);
    for (std::size_t h = 1u; h < w / 2u; ++h) {
      const std::size_t idx = (2u * c * h) % period;
      const double cv = w_twiddles[2u * idx + 0u];
      const double sv = w_twiddles[2u * idx + 1u];
      cr_c += 2.0 * (static_cast<double>(xr[2u * h]) * cv -
                     static_cast<double>(xi[2u * h]) * sv);
    }
    out_cr[c] = static_cast<T>(cr_c);

    double ci_c = 0.0;
    for (std::size_t h = 0u; h < w / 2u; ++h) {
      const std::size_t idx = (c * (2u * h + 1u)) % period;
      const double cv = w_twiddles[2u * idx + 0u];
      const double sv = w_twiddles[2u * idx + 1u];
      ci_c += 2.0 * (static_cast<double>(xr[2u * h + 1u]) * cv -
                     static_cast<double>(xi[2u * h + 1u]) * sv);
    }
    out_ci[c] = static_cast<T>(ci_c);
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_KERNELS_FINALIZE_REAL_INL_HPP_
