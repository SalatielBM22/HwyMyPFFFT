// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Based on FFTPACKv4 by Paul N. Swarztrauber (NCAR, 1985).
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Real double transform driver, fused/unfused finalize & preprocess, and
// reorder over Double4Pair (logical 4-lane vector: 2 x CappedTag<double, 2>)
// for odd-v_2(N) sizes on 32-register AArch64 NEON.

#if defined(HWYMYPFFFT_KERNELS_DOUBLE4_REAL_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYMYPFFFT_KERNELS_DOUBLE4_REAL_INL_HPP_
#undef HWYMYPFFFT_KERNELS_DOUBLE4_REAL_INL_HPP_
#else
#define HWYMYPFFFT_KERNELS_DOUBLE4_REAL_INL_HPP_
#endif

#include <cstddef>
#include <cstring>

#include "hwymypffft/error.hpp"
#include "hwymypffft/plan.hpp"
#include "src/kernels/double4_real_bwd-inl.hpp"
#include "src/kernels/finalize_real-inl.hpp"
#include "src/plan_setup.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

#if HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE

HWY_INLINE void RealFinalizeHalfD2(Double2Tag d2, Double2Vec r0, Double2Vec r1, Double2Vec r2,
                                   Double2Vec r3, Double2Vec i0, Double2Vec i1, Double2Vec i2,
                                   Double2Vec i3, const double* HWY_RESTRICT eb_ptr,
                                   double* HWY_RESTRICT out_block, std::size_t lane_off) noexcept {
  ComplexMul(d2, r1, i1, hn::LoadU(d2, eb_ptr + 0u + lane_off),
             hn::LoadU(d2, eb_ptr + 4u + lane_off), r1, i1);
  ComplexMul(d2, r2, i2, hn::LoadU(d2, eb_ptr + 8u + lane_off),
             hn::LoadU(d2, eb_ptr + 12u + lane_off), r2, i2);
  ComplexMul(d2, r3, i3, hn::LoadU(d2, eb_ptr + 16u + lane_off),
             hn::LoadU(d2, eb_ptr + 20u + lane_off), r3, i3);
  const Double2Vec sr0 = hn::Add(r0, r2), sr1 = hn::Add(r1, r3);
  hn::StoreU(hn::Add(sr0, sr1), d2, out_block + 0u + lane_off);
  hn::StoreU(hn::Sub(sr0, sr1), d2, out_block + 24u + lane_off);
  const Double2Vec si0 = hn::Add(i0, i2), si1 = hn::Add(i1, i3);
  hn::StoreU(hn::Add(si0, si1), d2, out_block + 4u + lane_off);
  hn::StoreU(hn::Sub(si1, si0), d2, out_block + 28u + lane_off);
  const Double2Vec dr0 = hn::Sub(r0, r2), di1 = hn::Sub(i3, i1);
  hn::StoreU(hn::Add(dr0, di1), d2, out_block + 8u + lane_off);
  hn::StoreU(hn::Sub(dr0, di1), d2, out_block + 16u + lane_off);
  const Double2Vec dr1 = hn::Sub(r3, r1), di0 = hn::Sub(i0, i2);
  hn::StoreU(hn::Sub(dr1, di0), d2, out_block + 12u + lane_off);
  hn::StoreU(hn::Add(dr1, di0), d2, out_block + 20u + lane_off);
}

HWY_INLINE void RealFinalizeBlockD4(Double2Tag d2, Vec4D r0, Vec4D i0,
                                    const double* HWY_RESTRICT in_rest,
                                    const double* HWY_RESTRICT eb_ptr,
                                    double* HWY_RESTRICT out_block) noexcept {
  Vec4D r1 = D4Load(d2, in_rest, 0u), r2 = D4Load(d2, in_rest, 2u), r3 = D4Load(d2, in_rest, 4u);
  D4Transpose4x4(d2, r0, r1, r2, r3);
  Vec4D i1 = D4Load(d2, in_rest, 1u), i2 = D4Load(d2, in_rest, 3u), i3 = D4Load(d2, in_rest, 5u);
  D4Transpose4x4(d2, i0, i1, i2, i3);
  RealFinalizeHalfD2(d2, r0.lo, r1.lo, r2.lo, r3.lo, i0.lo, i1.lo, i2.lo, i3.lo, eb_ptr, out_block,
                     0u);
  RealFinalizeHalfD2(d2, r0.hi, r1.hi, r2.hi, r3.hi, i0.hi, i1.hi, i2.hi, i3.hi, eb_ptr, out_block,
                     2u);
}

template <typename D2 = Double2Tag>
HWY_NOINLINE void RealFinalizeDouble4(std::size_t ncvec, const double* HWY_RESTRICT in,
                                      double* HWY_RESTRICT out,
                                      const double* HWY_RESTRICT e) noexcept {
  const D2 d2;
  const std::size_t dk = ncvec / 4u;
  const Vec4D zero = D4Zero(d2);
  RealFinalizeBlockD4(d2, zero, zero, in + 4u, e, out);
  RealFinalizeEdges4(in, in + (2u * ncvec - 1u) * 4u, out);
  for (std::size_t b = 1u; b < dk; ++b) {
    RealFinalizeBlockD4(d2, D4Load(d2, in, 8u * b - 1u), D4Load(d2, in, 8u * b),
                        in + (8u * b + 1u) * 4u, e + b * 24u, out + 32u * b);
  }
}

HWY_INLINE void RealFinalizeOrderedHalfD2(Double2Tag d2, Double2Vec r0, Double2Vec r1,
                                          Double2Vec r2, Double2Vec r3, Double2Vec i0,
                                          Double2Vec i1, Double2Vec i2, Double2Vec i3,
                                          const double* HWY_RESTRICT eb, double* seg0_b,
                                          double* seg1_rev_b, double* seg2_b, double* seg3_rev_b,
                                          std::size_t lane_off) noexcept {
  ComplexMul(d2, r1, i1, hn::LoadU(d2, eb + 0u + lane_off), hn::LoadU(d2, eb + 4u + lane_off), r1,
             i1);
  ComplexMul(d2, r2, i2, hn::LoadU(d2, eb + 8u + lane_off), hn::LoadU(d2, eb + 12u + lane_off), r2,
             i2);
  ComplexMul(d2, r3, i3, hn::LoadU(d2, eb + 16u + lane_off), hn::LoadU(d2, eb + 20u + lane_off), r3,
             i3);
  const std::size_t even_off = 2u * lane_off;
  const std::size_t rev_off = 4u - 2u * lane_off;
  const Double2Vec sr0 = hn::Add(r0, r2), sr1 = hn::Add(r1, r3);
  const Double2Vec si0 = hn::Add(i0, i2), si1 = hn::Add(i1, i3);
  hn::StoreInterleaved2(hn::Add(sr0, sr1), hn::Add(si0, si1), d2, seg0_b + even_off);
  hn::StoreInterleaved2(hn::Reverse(d2, hn::Sub(sr0, sr1)), hn::Reverse(d2, hn::Sub(si1, si0)), d2,
                        seg3_rev_b + rev_off);
  const Double2Vec dr0 = hn::Sub(r0, r2), dr1 = hn::Sub(r3, r1);
  const Double2Vec di0 = hn::Sub(i0, i2), di1 = hn::Sub(i3, i1);
  hn::StoreInterleaved2(hn::Reverse(d2, hn::Add(dr0, di1)), hn::Reverse(d2, hn::Sub(dr1, di0)), d2,
                        seg1_rev_b + rev_off);
  hn::StoreInterleaved2(hn::Sub(dr0, di1), hn::Add(dr1, di0), d2, seg2_b + even_off);
}

template <typename D2 = Double2Tag>
HWY_NOINLINE void RealFinalizeOrderedDouble4(std::size_t ncvec, const double* HWY_RESTRICT in,
                                             double* HWY_RESTRICT out,
                                             const double* HWY_RESTRICT e) noexcept {
  const D2 d2;
  const std::size_t dk = ncvec / 4u;
  const std::size_t seg_pairs = 4u * dk, seg_scalars = 2u * seg_pairs;
  HWY_ALIGN double blk0[32];
  const Vec4D zero = D4Zero(d2);
  RealFinalizeBlockD4(d2, zero, zero, in + 4u, e, blk0);
  RealFinalizeEdges4(in, in + (2u * ncvec - 1u) * 4u, blk0);
  for (std::size_t h = 0; h < 2u; ++h) {
    D4StoreInterleaved2(d2, D4Load(d2, blk0, 4u * h), D4Load(d2, blk0, 4u * h + 1u),
                        out + (2u * h) * seg_scalars);
    double* odd_out = out + (2u * h + 1u) * seg_scalars;
    const double *re0 = blk0 + 4u * (4u * h + 2u), *im0 = blk0 + 4u * (4u * h + 3u);
    odd_out[0] = re0[0];
    odd_out[1] = im0[0];
    for (std::size_t j = 1u; j < 4u; ++j) {
      const std::size_t dst_pair = seg_pairs - j;
      odd_out[2u * dst_pair] = re0[j];
      odd_out[2u * dst_pair + 1u] = im0[j];
    }
  }
  double* seg0 = out;
  double* seg1_rev = out + 2u * seg_scalars - 6u;
  double* seg2 = out + 2u * seg_scalars;
  double* seg3_rev = out + 4u * seg_scalars - 6u;
  for (std::size_t b = 1u; b < dk; ++b) {
    const double* inb = in + (8u * b - 1u) * 4u;
    const double* eb = e + b * 24u;
    Vec4D r0 = D4Load(d2, inb, 0u), r1 = D4Load(d2, inb, 2u);
    Vec4D r2 = D4Load(d2, inb, 4u), r3 = D4Load(d2, inb, 6u);
    D4Transpose4x4(d2, r0, r1, r2, r3);
    Vec4D i0 = D4Load(d2, inb, 1u), i1 = D4Load(d2, inb, 3u);
    Vec4D i2 = D4Load(d2, inb, 5u), i3 = D4Load(d2, inb, 7u);
    D4Transpose4x4(d2, i0, i1, i2, i3);
    RealFinalizeOrderedHalfD2(d2, r0.lo, r1.lo, r2.lo, r3.lo, i0.lo, i1.lo, i2.lo, i3.lo, eb,
                              seg0 + 8u * b, seg1_rev - 8u * b, seg2 + 8u * b, seg3_rev - 8u * b,
                              0u);
    RealFinalizeOrderedHalfD2(d2, r0.hi, r1.hi, r2.hi, r3.hi, i0.hi, i1.hi, i2.hi, i3.hi, eb,
                              seg0 + 8u * b, seg1_rev - 8u * b, seg2 + 8u * b, seg3_rev - 8u * b,
                              2u);
  }
}

HWY_INLINE void RealPreprocessCoreD2(Double2Tag d2, Double2Vec a0, Double2Vec b0, Double2Vec a1,
                                     Double2Vec b1, Double2Vec a2, Double2Vec b2, Double2Vec a3,
                                     Double2Vec b3, const double* HWY_RESTRICT eb_ptr,
                                     std::size_t lane_off, double* HWY_RESTRICT out_block,
                                     bool skip_first_row, std::size_t row0_vec,
                                     std::size_t row1_vec) noexcept {
  const Double2Vec sr0 = hn::Add(a0, a3), dr0 = hn::Sub(a0, a3);
  const Double2Vec sr1 = hn::Add(a1, a2), dr1 = hn::Sub(a1, a2);
  const Double2Vec si0 = hn::Add(b0, b3), di0 = hn::Sub(b0, b3);
  const Double2Vec si1 = hn::Add(b1, b2), di1 = hn::Sub(b1, b2);
  Double2Vec r0 = hn::Add(sr0, sr1), r2 = hn::Sub(sr0, sr1);
  Double2Vec r1 = hn::Sub(dr0, si1), r3 = hn::Add(dr0, si1);
  Double2Vec i0 = hn::Sub(di0, di1), i2 = hn::Add(di0, di1);
  Double2Vec i1 = hn::Sub(si0, dr1), i3 = hn::Add(si0, dr1);
  ComplexMulConj(d2, r1, i1, hn::LoadU(d2, eb_ptr + 0u + lane_off),
                 hn::LoadU(d2, eb_ptr + 4u + lane_off), r1, i1);
  ComplexMulConj(d2, r2, i2, hn::LoadU(d2, eb_ptr + 8u + lane_off),
                 hn::LoadU(d2, eb_ptr + 12u + lane_off), r2, i2);
  ComplexMulConj(d2, r3, i3, hn::LoadU(d2, eb_ptr + 16u + lane_off),
                 hn::LoadU(d2, eb_ptr + 20u + lane_off), r3, i3);
  if (!skip_first_row) {
    D4Store({hn::InterleaveLower(d2, r0, r1), hn::InterleaveLower(d2, r2, r3)}, d2, out_block,
            row0_vec);
    D4Store({hn::InterleaveLower(d2, i0, i1), hn::InterleaveLower(d2, i2, i3)}, d2, out_block,
            row0_vec + 1u);
  }
  D4Store({hn::InterleaveUpper(d2, r0, r1), hn::InterleaveUpper(d2, r2, r3)}, d2, out_block,
          row1_vec);
  D4Store({hn::InterleaveUpper(d2, i0, i1), hn::InterleaveUpper(d2, i2, i3)}, d2, out_block,
          row1_vec + 1u);
}

HWY_INLINE void RealPreprocessBlockD4(Double2Tag d2, const double* HWY_RESTRICT in_block,
                                      const double* HWY_RESTRICT eb_ptr,
                                      double* HWY_RESTRICT out_block, bool first) noexcept {
  const std::size_t off = first ? 0u : 2u;
  for (std::size_t lane_off : {std::size_t{0}, std::size_t{2}}) {
    const std::size_t r0v = (lane_off == 0u) ? 0u : (off + 2u);
    const std::size_t r1v = (lane_off == 0u) ? off : (off + 4u);
    RealPreprocessCoreD2(d2, hn::LoadU(d2, in_block + 0u + lane_off),
                         hn::LoadU(d2, in_block + 4u + lane_off),
                         hn::LoadU(d2, in_block + 8u + lane_off),
                         hn::LoadU(d2, in_block + 12u + lane_off),
                         hn::LoadU(d2, in_block + 16u + lane_off),
                         hn::LoadU(d2, in_block + 20u + lane_off),
                         hn::LoadU(d2, in_block + 24u + lane_off),
                         hn::LoadU(d2, in_block + 28u + lane_off), eb_ptr, lane_off, out_block,
                         first && (lane_off == 0u), r0v, r1v);
  }
}

template <typename D2 = Double2Tag>
HWY_NOINLINE void RealPreprocessDouble4(std::size_t ncvec, const double* HWY_RESTRICT in,
                                        double* HWY_RESTRICT out,
                                        const double* HWY_RESTRICT e) noexcept {
  const D2 d2;
  const std::size_t dk = ncvec / 4u;
  double xr[4], xi[4];
  for (std::size_t q = 0; q < 4u; ++q) {
    xr[q] = in[(2u * q + 0u) * 4u];
    xi[q] = in[(2u * q + 1u) * 4u];
  }
  RealPreprocessBlockD4(d2, in, e, out + 4u, true);
  RealPreprocessEdges4(xr, xi, out, out + (2u * ncvec - 1u) * 4u);
  for (std::size_t b = 1u; b < dk; ++b) {
    RealPreprocessBlockD4(d2, in + 32u * b, e + b * 24u, out + (8u * b - 1u) * 4u, false);
  }
}

template <typename D2 = Double2Tag>
HWY_NOINLINE void RealPreprocessOrderedDouble4(std::size_t ncvec, const double* HWY_RESTRICT in,
                                               double* HWY_RESTRICT out,
                                               const double* HWY_RESTRICT e) noexcept {
  const D2 d2;
  const std::size_t dk = ncvec / 4u;
  const std::size_t seg_pairs = 4u * dk, seg_scalars = 2u * seg_pairs;
  HWY_ALIGN double blk0[32];
  for (std::size_t h = 0; h < 2u; ++h) {
    Vec4D re, im;
    D4LoadInterleaved2(d2, in + (2u * h) * seg_scalars, re, im);
    D4Store(re, d2, blk0, 4u * h);
    D4Store(im, d2, blk0, 4u * h + 1u);
    const double* odd_in = in + (2u * h + 1u) * seg_scalars;
    double *re0 = blk0 + 4u * (4u * h + 2u), *im0 = blk0 + 4u * (4u * h + 3u);
    re0[0] = odd_in[0];
    im0[0] = odd_in[1];
    for (std::size_t j = 1u; j < 4u; ++j) {
      const std::size_t src_pair = seg_pairs - j;
      re0[j] = odd_in[2u * src_pair];
      im0[j] = odd_in[2u * src_pair + 1u];
    }
  }
  double xr[4], xi[4];
  for (std::size_t q = 0; q < 4u; ++q) {
    xr[q] = blk0[(2u * q + 0u) * 4u];
    xi[q] = blk0[(2u * q + 1u) * 4u];
  }
  RealPreprocessBlockD4(d2, blk0, e, out + 4u, true);
  RealPreprocessEdges4(xr, xi, out, out + (2u * ncvec - 1u) * 4u);

  const double* seg0 = in;
  const double* seg1_rev = in + 2u * seg_scalars - 6u;
  const double* seg2 = in + 2u * seg_scalars;
  const double* seg3_rev = in + 4u * seg_scalars - 6u;
  for (std::size_t b = 1u; b < dk; ++b) {
    const double* eb = e + b * 24u;
    double* outb = out + (8u * b - 1u) * 4u;
    for (std::size_t lane_off : {std::size_t{0}, std::size_t{2}}) {
      const std::size_t even_off = 2u * lane_off;
      const std::size_t rev_off = 4u - 2u * lane_off;
      Double2Vec a0, b0, a1, b1, a2, b2, a3, b3;
      hn::LoadInterleaved2(d2, seg0 + 8u * b + even_off, a0, b0);
      hn::LoadInterleaved2(d2, seg1_rev - 8u * b + rev_off, a1, b1);
      a1 = hn::Reverse(d2, a1);
      b1 = hn::Reverse(d2, b1);
      hn::LoadInterleaved2(d2, seg2 + 8u * b + even_off, a2, b2);
      hn::LoadInterleaved2(d2, seg3_rev - 8u * b + rev_off, a3, b3);
      a3 = hn::Reverse(d2, a3);
      b3 = hn::Reverse(d2, b3);
      const std::size_t r0v = (lane_off == 0u) ? 0u : 4u;
      const std::size_t r1v = (lane_off == 0u) ? 2u : 6u;
      RealPreprocessCoreD2(d2, a0, b0, a1, b1, a2, b2, a3, b3, eb, lane_off, outb, false, r0v,
                           r1v);
    }
  }
}

template <typename D2 = Double2Tag>
HWY_NOINLINE Status RunReorderRealDouble4(const double* HWY_RESTRICT in, double* HWY_RESTRICT out,
                                          std::size_t n, Direction dir) noexcept {
  const D2 d2;
  const std::size_t dk = ((n / 2u) / 4u) / 4u;
  const std::size_t seg_pairs = 4u * dk, seg_scalars = 2u * seg_pairs;
  if (dir == Direction::kForward) {
    for (std::size_t h = 0; h < 2u; ++h) {
      double* seg_out = out + (2u * h) * seg_scalars;
      const std::size_t slot = 4u * h;
      for (std::size_t b = 0; b < dk; ++b) {
        D4StoreInterleaved2(d2, D4Load(d2, in, 8u * b + slot), D4Load(d2, in, 8u * b + slot + 1u),
                            seg_out + 8u * b);
      }
    }
    for (std::size_t h = 0; h < 2u; ++h) {
      double* seg_out = out + (2u * h + 1u) * seg_scalars;
      const std::size_t slot = 4u * h + 2u;
      const double *re0 = in + 4u * slot, *im0 = in + 4u * (slot + 1u);
      seg_out[0] = re0[0];
      seg_out[1] = im0[0];
      for (std::size_t j = 1u; j < 4u; ++j) {
        const std::size_t dst_pair = seg_pairs - j;
        seg_out[2u * dst_pair] = re0[j];
        seg_out[2u * dst_pair + 1u] = im0[j];
      }
      for (std::size_t b = 1u; b < dk; ++b) {
        const std::size_t dst_pair = seg_pairs - (b + 1u) * 4u + 1u;
        D4StoreInterleaved2(d2, D4Reverse(d2, D4Load(d2, in, 8u * b + slot)),
                            D4Reverse(d2, D4Load(d2, in, 8u * b + slot + 1u)),
                            seg_out + 2u * dst_pair);
      }
    }
  } else {
    for (std::size_t h = 0; h < 2u; ++h) {
      const double* seg_in = in + (2u * h) * seg_scalars;
      const std::size_t slot = 4u * h;
      for (std::size_t b = 0; b < dk; ++b) {
        Vec4D re, im;
        D4LoadInterleaved2(d2, seg_in + 8u * b, re, im);
        D4Store(re, d2, out, 8u * b + slot);
        D4Store(im, d2, out, 8u * b + slot + 1u);
      }
    }
    for (std::size_t h = 0; h < 2u; ++h) {
      const double* seg_in = in + (2u * h + 1u) * seg_scalars;
      const std::size_t slot = 4u * h + 2u;
      double *re0 = out + 4u * slot, *im0 = out + 4u * (slot + 1u);
      re0[0] = seg_in[0];
      im0[0] = seg_in[1];
      for (std::size_t j = 1u; j < 4u; ++j) {
        const std::size_t src_pair = seg_pairs - j;
        re0[j] = seg_in[2u * src_pair];
        im0[j] = seg_in[2u * src_pair + 1u];
      }
      for (std::size_t b = 1u; b < dk; ++b) {
        const std::size_t src_pair = seg_pairs - (b + 1u) * 4u + 1u;
        Vec4D rev_re, rev_im;
        D4LoadInterleaved2(d2, seg_in + 2u * src_pair, rev_re, rev_im);
        D4Store(D4Reverse(d2, rev_re), d2, out, 8u * b + slot);
        D4Store(D4Reverse(d2, rev_im), d2, out, 8u * b + slot + 1u);
      }
    }
  }
  return Status::kOk;
}

template <typename D2 = Double2Tag>
HWY_INLINE Status RunReorderDouble4(const double* HWY_RESTRICT in, double* HWY_RESTRICT out,
                                    std::size_t n, Direction dir) noexcept {
  return RunReorderRealDouble4<D2>(in, out, n, dir);
}

HWY_INLINE void RunRealForwardPassDouble4(const detail::PassGeom& pass, const double* in,
                                          double* out, const double* twiddles) noexcept {
  const std::size_t ido = pass.ido, l1 = pass.l1;
  const double* wa = twiddles + pass.wa_offset;
  switch (pass.ip) {
    case 8: RadF8Double4(l1, in, out); break;
    case 6: RadF6Double4(l1, in, out); break;
    case 5: RadF5Double4(ido, l1, in, out, wa, wa + ido, wa + 2u * ido, wa + 3u * ido); break;
    case 4: RadF4Double4(ido, l1, in, out, wa, wa + ido, wa + 2u * ido); break;
    case 3: RadF3Double4(ido, l1, in, out, wa, wa + ido); break;
    case 2: RadF2Double4(ido, l1, in, out, wa); break;
    default: break;
  }
}

HWY_INLINE void RunRealBackwardPassDouble4(const detail::PassGeom& pass, const double* in,
                                           double* out, const double* twiddles) noexcept {
  const std::size_t ido = pass.ido, l1 = pass.l1;
  const double* wa = twiddles + pass.wa_offset;
  switch (pass.ip) {
    case 8: RadB8Double4(l1, in, out); break;
    case 6: RadB6Double4(l1, in, out); break;
    case 5: RadB5Double4(ido, l1, in, out, wa, wa + ido, wa + 2u * ido, wa + 3u * ido); break;
    case 4: RadB4Double4(ido, l1, in, out, wa, wa + ido, wa + 2u * ido); break;
    case 3: RadB3Double4(ido, l1, in, out, wa, wa + ido); break;
    case 2: RadB2Double4(ido, l1, in, out, wa); break;
    default: break;
  }
}

HWY_INLINE Status TransformRealDouble4(const double* input, double* output, double* scratch,
                                       const double* e_twiddles, const double* pass_twiddles,
                                       std::size_t n, std::size_t ncvec, std::size_t nf,
                                       const detail::PassGeom* passes, Direction dir,
                                       bool ordered) noexcept {
  const bool nf_odd = (nf & 1u) != 0u;
  double* buff[2] = {output, scratch};
  int ib = 0;
  if (dir == Direction::kForward) {
    ib = nf_odd ? 0 : 1;
    const double* in = input;
    double* out = (in == buff[!ib]) ? buff[ib] : buff[!ib];
    for (std::size_t k = nf; k-- > 0;) {
      RunRealForwardPassDouble4(passes[k], in, out, pass_twiddles);
      if (out == buff[!ib]) {
        out = buff[ib];
        in = buff[!ib];
      } else {
        out = buff[!ib];
        in = buff[ib];
      }
    }
    ib = (in == buff[0]) ? 0 : 1;
    if (ordered) {
      RealFinalizeOrderedDouble4(ncvec, buff[ib], buff[!ib], e_twiddles);
    } else {
      RealFinalizeDouble4(ncvec, buff[ib], buff[!ib], e_twiddles);
    }
    ib = !ib;
  } else {
    ib = nf_odd ? 1 : 0;
    if (input == buff[ib]) ib = !ib;
    if (ordered) {
      RealPreprocessOrderedDouble4(ncvec, input, buff[ib], e_twiddles);
    } else {
      RealPreprocessDouble4(ncvec, input, buff[ib], e_twiddles);
    }
    const double* in = buff[ib];
    double* out = (in == buff[1]) ? buff[0] : buff[1];
    for (std::size_t k = 0; k < nf; ++k) {
      RunRealBackwardPassDouble4(passes[k], in, out, pass_twiddles);
      if (out == buff[1]) {
        out = buff[0];
        in = buff[1];
      } else {
        out = buff[1];
        in = buff[0];
      }
    }
    ib = (in == buff[0]) ? 0 : 1;
  }
  if (buff[ib] != output) std::memcpy(output, buff[ib], n * sizeof(double));
  return Status::kOk;
}

HWY_INLINE Status TransformRealDouble4Proto(const double* input, double* output, double* scratch,
                                            const double* e_twiddles, const double* pass_twiddles,
                                            std::size_t n, std::size_t ncvec, std::size_t nf,
                                            const detail::PassGeom* passes, Direction dir,
                                            bool ordered) noexcept {
  return TransformRealDouble4(input, output, scratch, e_twiddles, pass_twiddles, n, ncvec, nf,
                              passes, dir, ordered);
}

#endif  // HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_KERNELS_DOUBLE4_REAL_INL_HPP_
