// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Based on FFTPACKv4 by Paul N. Swarztrauber (NCAR, 1985).
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Generalized ordered <-> unordered AoSoA permutation (direct port of
// marton78/pffft pffft_zreorder) using 128-bit-block-safe and VLA-safe
// Google Highway LoadInterleaved2 / StoreInterleaved2 / Reverse primitives.

#if defined(HWYMYPFFFT_KERNELS_REORDER_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYMYPFFFT_KERNELS_REORDER_INL_HPP_
#undef HWYMYPFFFT_KERNELS_REORDER_INL_HPP_
#else
#define HWYMYPFFFT_KERNELS_REORDER_INL_HPP_
#endif

#include <cstddef>

#include "hwymypffft/error.hpp"
#include "hwymypffft/plan.hpp"
#include "src/kernels/simd_ops-inl.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE Status RunReorder(D d,
                               const T* HWY_RESTRICT in,
                               T* HWY_RESTRICT out,
                               std::size_t n,
                               TransformKind kind,
                               Direction dir) noexcept {
  const std::size_t w = hn::Lanes(d);

  if (w == 1u) {
    if (kind == TransformKind::kComplex) {
      for (std::size_t k = 0; k < 2u * n; ++k) out[k] = in[k];
    } else if (dir == Direction::kForward) {
      const T x_nyq = in[n - 1u];
      for (std::size_t k = n - 1u; k > 1u; --k) out[k] = in[k - 1u];
      out[0] = in[0];
      out[1] = x_nyq;
    } else {
      const T x_nyq = in[1];
      for (std::size_t k = 1u; k < n - 1u; ++k) out[k] = in[k + 1u];
      out[0] = in[0];
      out[n - 1u] = x_nyq;
    }
    return Status::kOk;
  }

  if constexpr (hn::MaxLanes(D{}) >= 2u) {
  if (kind == TransformKind::kComplex) {
    const std::size_t ncvec = n / w;
    const std::size_t dk = ncvec / w;
    if (dir == Direction::kForward) {
      for (std::size_t k = 0; k < ncvec; ++k) {
        const std::size_t kk = (k / w) + (k % w) * dk;
        const auto re = VLoad(d, in, 2u * k);
        const auto im = VLoad(d, in, 2u * k + 1u);
        hn::StoreInterleaved2(re, im, d, out + 2u * kk * w);
      }
    } else {
      for (std::size_t k = 0; k < ncvec; ++k) {
        const std::size_t kk = (k / w) + (k % w) * dk;
        hn::VFromD<D> re;
        hn::VFromD<D> im;
        hn::LoadInterleaved2(d, in + 2u * kk * w, re, im);
        VStore(re, d, out, 2u * k);
        VStore(im, d, out, 2u * k + 1u);
      }
    }
    return Status::kOk;
  }

  // Real transform ordered <-> unordered reorder for arbitrary even power-of-two w >= 2.
  const std::size_t ncvec = (n / 2u) / w;
  const std::size_t dk = ncvec / w;
  const std::size_t blk_vecs = 2u * w;
  const std::size_t seg_pairs = dk * w;     // complex pairs per segment
  const std::size_t seg_scalars = 2u * seg_pairs;  // = n / w

  if (dir == Direction::kForward) {
    // Even segments 2*h: forward ascending order.
    for (std::size_t h = 0; h < w / 2u; ++h) {
      T* seg_out = out + (2u * h) * seg_scalars;
      const std::size_t slot_vec = 4u * h;
      for (std::size_t b = 0; b < dk; ++b) {
        const auto re = VLoad(d, in, b * blk_vecs + slot_vec);
        const auto im = VLoad(d, in, b * blk_vecs + slot_vec + 1u);
        hn::StoreInterleaved2(re, im, d, seg_out + 2u * b * w);
      }
    }
    // Odd segments 2*h + 1: mirrored order [0, M-1, M-2, ..., 1].
    for (std::size_t h = 0; h < w / 2u; ++h) {
      T* seg_out = out + (2u * h + 1u) * seg_scalars;
      const std::size_t slot_vec = 4u * h + 2u;
      // Block 0: pair 0 -> index 0, pairs 1..w-1 -> indices M-1 .. M-(w-1).
      {
        const T* re0 = in + slot_vec * w;
        const T* im0 = in + (slot_vec + 1u) * w;
        seg_out[0] = re0[0];
        seg_out[1] = im0[0];
        for (std::size_t j = 1u; j < w; ++j) {
          const std::size_t dst_pair = seg_pairs - j;
          seg_out[2u * dst_pair] = re0[j];
          seg_out[2u * dst_pair + 1u] = im0[j];
        }
      }
      // Blocks 1..dk-1: contiguous reversed vector stores via Reverse + StoreInterleaved2.
      for (std::size_t b = 1u; b < dk; ++b) {
        const auto rev_re = hn::Reverse(d, VLoad(d, in, b * blk_vecs + slot_vec));
        const auto rev_im = hn::Reverse(d, VLoad(d, in, b * blk_vecs + slot_vec + 1u));
        const std::size_t dst_pair = seg_pairs - (b + 1u) * w + 1u;
        hn::StoreInterleaved2(rev_re, rev_im, d, seg_out + 2u * dst_pair);
      }
    }
  } else {
    // Backward: ordered -> unordered.
    for (std::size_t h = 0; h < w / 2u; ++h) {
      const T* seg_in = in + (2u * h) * seg_scalars;
      const std::size_t slot_vec = 4u * h;
      for (std::size_t b = 0; b < dk; ++b) {
        hn::VFromD<D> re;
        hn::VFromD<D> im;
        hn::LoadInterleaved2(d, seg_in + 2u * b * w, re, im);
        VStore(re, d, out, b * blk_vecs + slot_vec);
        VStore(im, d, out, b * blk_vecs + slot_vec + 1u);
      }
    }
    for (std::size_t h = 0; h < w / 2u; ++h) {
      const T* seg_in = in + (2u * h + 1u) * seg_scalars;
      const std::size_t slot_vec = 4u * h + 2u;
      // Block 0
      {
        T* re0 = out + slot_vec * w;
        T* im0 = out + (slot_vec + 1u) * w;
        re0[0] = seg_in[0];
        im0[0] = seg_in[1];
        for (std::size_t j = 1u; j < w; ++j) {
          const std::size_t src_pair = seg_pairs - j;
          re0[j] = seg_in[2u * src_pair];
          im0[j] = seg_in[2u * src_pair + 1u];
        }
      }
      // Blocks 1..dk-1
      for (std::size_t b = 1u; b < dk; ++b) {
        const std::size_t src_pair = seg_pairs - (b + 1u) * w + 1u;
        hn::VFromD<D> rev_re;
        hn::VFromD<D> rev_im;
        hn::LoadInterleaved2(d, seg_in + 2u * src_pair, rev_re, rev_im);
        VStore(hn::Reverse(d, rev_re), d, out, b * blk_vecs + slot_vec);
        VStore(hn::Reverse(d, rev_im), d, out, b * blk_vecs + slot_vec + 1u);
      }
    }
  }
  }  // if constexpr (hn::MaxLanes(D{}) >= 2u)
  return Status::kOk;
}

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_KERNELS_REORDER_INL_HPP_
