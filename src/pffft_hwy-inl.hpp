// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Per-target Google Highway kernel entry points (re-included by foreach_target.h).

#if defined(HWYMYPFFFT_PFFFT_HWY_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYMYPFFFT_PFFFT_HWY_INL_HPP_
#undef HWYMYPFFFT_PFFFT_HWY_INL_HPP_
#else
#define HWYMYPFFFT_PFFFT_HWY_INL_HPP_
#endif

#include <cstddef>
#include <cstring>

#include "src/kernels/convolve-inl.hpp"
#include "src/kernels/double4_cplx-inl.hpp"
#include "src/kernels/double4_real-inl.hpp"
#include "src/kernels/finalize-inl.hpp"
#include "src/kernels/radices_cplx-inl.hpp"
#include "src/kernels/radices_real-inl.hpp"
#include "src/kernels/reorder-inl.hpp"
#include "src/kernels/split_cplx-inl.hpp"
#include "src/kernels/split_real-inl.hpp"
#include "src/kernels/zero_phase-inl.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <typename T>
std::size_t QueryActiveLanes() {
  const WideTag<T> d;
  return hn::Lanes(d);
}

template <typename T>
std::size_t QueryCapped4Lanes() {
  const hn::CappedTag<T, 4> d;
  return hn::Lanes(d);
}

inline const char* QueryTargetName() {
  return hwy::TargetName(HWY_TARGET);
}

inline bool QuerySupportsDouble4Pair() {
  return kUseDouble4Pair;
}

inline Status TransformDouble4Proto(const double* in,
                                    double* out,
                                    double* scratch,
                                    const double* e_twiddles,
                                    const double* pass_twiddles,
                                    const double* /*w_twiddles*/,
                                    std::size_t n,
                                    std::size_t ncvec,
                                    std::size_t nf,
                                    const detail::PassGeom* passes,
                                    TransformKind kind,
                                    Direction dir,
                                    bool ordered,
                                    std::size_t /*split_bytes*/) {
#if HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE
  if constexpr (kUseDouble4Pair) {
    if (kind == TransformKind::kReal) {
      return TransformRealDouble4(in, out, scratch, e_twiddles, pass_twiddles, n, ncvec, nf,
                                  passes, dir, ordered);
    }
    return TransformComplexDouble4(in, out, scratch, e_twiddles, pass_twiddles, n, ncvec, nf,
                                   passes, dir, ordered);
  }
#endif
  (void)in; (void)out; (void)scratch; (void)e_twiddles; (void)pass_twiddles;
  (void)n; (void)ncvec; (void)nf; (void)passes; (void)kind; (void)dir; (void)ordered;
  return Status::kInvalidArgument;
}

inline Status ReorderDouble4Proto(const double* HWY_RESTRICT in,
                                  double* HWY_RESTRICT out,
                                  std::size_t n,
                                  TransformKind kind,
                                  Direction dir) {
#if HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE
  if constexpr (kUseDouble4Pair) {
    if (kind == TransformKind::kReal) {
      return RunReorderRealDouble4(in, out, n, dir);
    }
    return RunReorderCplxDouble4(in, out, n, dir);
  }
#endif
  (void)in; (void)out; (void)n; (void)kind; (void)dir;
  return Status::kInvalidArgument;
}

inline void ZConvolveAccDouble4Proto(const double* a,
                                     const double* b,
                                     double* out,
                                     std::size_t total_scalars,
                                     TransformKind kind,
                                     double scale) {
#if HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE
  if constexpr (kUseDouble4Pair) {
    ZConvolveAccumulateDouble4(a, b, out, total_scalars, scale, kind);
    return;
  }
#endif
  (void)a; (void)b; (void)out; (void)total_scalars; (void)kind; (void)scale;
}

inline void ZConvolveNoAccuDouble4Proto(const double* a,
                                        const double* b,
                                        double* out,
                                        std::size_t total_scalars,
                                        TransformKind kind,
                                        double scale) {
#if HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE
  if constexpr (kUseDouble4Pair) {
    ZConvolveNoAccuDouble4(a, b, out, total_scalars, scale, kind);
    return;
  }
#endif
  (void)a; (void)b; (void)out; (void)total_scalars; (void)kind; (void)scale;
}

inline void ZConvertZpDouble4Proto(const double* in,
                                   double* out,
                                   std::size_t total,
                                   double factor) {
#if HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE
  if constexpr (kUseDouble4Pair) {
    ZConvertZeroPhaseDouble4(in, out, total, factor);
    return;
  }
#endif
  (void)in;
  (void)out;
  (void)total;
  (void)factor;
}

inline void ZConvolveZpDouble4Proto(const double* x,
                                    const double* zp,
                                    double* out,
                                    std::size_t total) {
#if HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE
  if constexpr (kUseDouble4Pair) {
    ZConvolveZeroPhaseDouble4(x, zp, out, total);
    return;
  }
#endif
  (void)x;
  (void)zp;
  (void)out;
  (void)total;
}

template <typename T>
void ZConvolveAccumulateScalable(const T* a,
                                  const T* b,
                                  T* out,
                                  std::size_t total_scalars,
                                  TransformKind kind,
                                  T scale) {
  const WideTag<T> d;
  ZConvolveAccumulateKernel(d, a, b, out, total_scalars, kind, scale);
}

template <typename T>
void ZConvolveAccumulateCapped4(const T* a,
                                const T* b,
                                T* out,
                                std::size_t total_scalars,
                                TransformKind kind,
                                T scale) {
  const hn::CappedTag<T, 4> d;
  ZConvolveAccumulateKernel(d, a, b, out, total_scalars, kind, scale);
}

template <typename T>
void ZConvolveAccumulateCapped8(const T* a,
                                const T* b,
                                T* out,
                                std::size_t total_scalars,
                                TransformKind kind,
                                T scale) {
  if constexpr (kHasEightLaneTier<T>) {
    const hn::CappedTag<T, 8> d;
    ZConvolveAccumulateKernel(d, a, b, out, total_scalars, kind, scale);
  } else {
    ZConvolveAccumulateScalable<T>(a, b, out, total_scalars, kind, scale);
  }
}

template <typename T>
void ZConvolveNoAccuScalable(const T* a,
                             const T* b,
                             T* out,
                             std::size_t total_scalars,
                             TransformKind kind,
                             T scale) {
  const WideTag<T> d;
  ZConvolveNoAccuKernel(d, a, b, out, total_scalars, kind, scale);
}

template <typename T>
void ZConvolveNoAccuCapped4(const T* a,
                           const T* b,
                           T* out,
                           std::size_t total_scalars,
                           TransformKind kind,
                           T scale) {
  const hn::CappedTag<T, 4> d;
  ZConvolveNoAccuKernel(d, a, b, out, total_scalars, kind, scale);
}

template <typename T>
void ZConvolveNoAccuCapped8(const T* a,
                           const T* b,
                           T* out,
                           std::size_t total_scalars,
                           TransformKind kind,
                           T scale) {
  if constexpr (kHasEightLaneTier<T>) {
    const hn::CappedTag<T, 8> d;
    ZConvolveNoAccuKernel(d, a, b, out, total_scalars, kind, scale);
  } else {
    ZConvolveNoAccuScalable<T>(a, b, out, total_scalars, kind, scale);
  }
}

// Unified transform driver (direct port of marton78/pffft transform_body).
// Supports forward/backward, ordered/unordered, real/complex, in-place/out-of-place.
template <class D, typename T = hn::TFromD<D>>
HWY_INLINE Status TransformInternal(D d,
                                    const T* input,
                                    T* output,
                                    T* scratch,
                                    const T* e_twiddles,
                                    const T* pass_twiddles,
                                    const double* w_twiddles,
                                    std::size_t n,
                                    std::size_t ncvec,
                                    std::size_t nf,
                                    const detail::PassGeom* passes,
                                    TransformKind kind,
                                    Direction dir,
                                    bool ordered,
                                    std::size_t split_bytes) noexcept {
  const std::size_t w = hn::Lanes(d);
  const std::size_t total_scalars = (kind == TransformKind::kReal) ? n : (2u * n);
  const bool nf_odd = (nf & 1u) != 0u;
  T* buff[2] = {output, scratch};
  int ib = 0;

  // On the stack so that a plan stays read-only while it runs.
  constexpr std::size_t kMaxW = hn::MaxLanes(D{});
  HWY_ALIGN T tile_scratch[2u * kMaxW * kMaxW + 2u * kMaxW];

  if (w == 1u) {
    const bool do_reorder = ordered && (kind == TransformKind::kReal);
    ib = ((nf_odd ? 1 : 0) ^ (do_reorder ? 1 : 0));
    if (dir == Direction::kForward) {
      T* res = (kind == TransformKind::kReal)
                   ? RunRealForwardPasses(d, nf, passes, input, buff[ib], buff[!ib], pass_twiddles)
                   : RunComplexPasses<-1>(d, nf, passes, input, buff[ib], buff[!ib], pass_twiddles);
      ib = (res == buff[0]) ? 0 : 1;
      if (do_reorder) {
        RunReorder(d, buff[ib], buff[!ib], n, kind, Direction::kForward);
        ib = !ib;
      }
    } else {
      if (input == buff[ib]) ib = !ib;
      const T* in_ptr = input;
      if (do_reorder) {
        RunReorder(d, input, buff[!ib], n, kind, Direction::kBackward);
        in_ptr = buff[!ib];
      }
      T* res = (kind == TransformKind::kReal)
                   ? RunRealBackwardPasses(d, nf, passes, in_ptr, buff[ib], buff[!ib], pass_twiddles)
                   : RunComplexPasses<+1>(d, nf, passes, in_ptr, buff[ib], buff[!ib], pass_twiddles);
      ib = (res == buff[0]) ? 0 : 1;
    }
    if (buff[ib] != output) {
      std::memcpy(output, buff[ib], total_scalars * sizeof(T));
    }
    return Status::kOk;
  }

  // A split transform leaves its blocks side by side: the next sweep over
  // them, CplxFinalize or the final interleave, reads them in order.
  const std::size_t levels = detail::SplitLevels(total_scalars * sizeof(T), nf, passes,
                                                 split_bytes);
  const int split = (levels != 0u) ? 1 : 0;

  if (dir == Direction::kForward) {
    const bool fused_real_ord =
        ordered && (kind == TransformKind::kReal) && kFuseRealOrdered<D> &&
        (w == 2u || w == 4u || w == 8u);
    const bool fused_cplx_ord =
        ordered && (kind == TransformKind::kComplex) && kFuseCplxOrdered<D>;
    const bool fused_real_split =
        (split != 0) && (kind == TransformKind::kReal) &&
        CanFuseRealSplit(levels, nf, passes, total_scalars / w);
    const bool do_post_reorder = ordered && !fused_real_ord && !fused_cplx_ord;
    ib = (nf_odd ? 0 : 1) ^ (do_post_reorder ? 1 : 0) ^ (fused_real_split ? 1 : 0);
    if (kind == TransformKind::kReal) {
      if (split != 0) {
        if (input == buff[ib]) ib = !ib;  // the gather is a permutation
        if (fused_real_split) {
          SplitRealDeinComposed(d, total_scalars / w, levels, nf, passes, input, buff[ib]);
          RunRealForwardBlock(d, 0u, levels, nf - 1u, passes, buff[ib], buff[!ib], total_scalars,
                              pass_twiddles);
          ib ^= static_cast<int>((nf - 1u) & 1u);
        } else {
          GatherBlocks(d, total_scalars / w, SplitOrder(levels, passes, total_scalars / w), input,
                       buff[ib]);
          RunRealForwardBlock(d, 0u, levels, nf, passes, buff[ib], buff[!ib], total_scalars,
                              pass_twiddles);
          ib ^= static_cast<int>(nf & 1u);
        }
      } else {
        T* res = RunRealForwardPasses(d, nf, passes, input, buff[ib], buff[!ib], pass_twiddles);
        ib = (res == buff[0]) ? 0 : 1;
      }
      if constexpr (kFuseRealOrdered<D>) {
        if (fused_real_ord) {
          RealFinalizeOrdered(d, ncvec, buff[ib], buff[!ib], e_twiddles, w_twiddles, tile_scratch);
          ib = !ib;
        } else {
          RealFinalize(d, ncvec, buff[ib], buff[!ib], e_twiddles, w_twiddles, tile_scratch);
          ib = !ib;
        }
      } else {
        RealFinalize(d, ncvec, buff[ib], buff[!ib], e_twiddles, w_twiddles, tile_scratch);
        ib = !ib;
      }
    } else {
      // The first pass reads the interleaved input itself where it can: its
      // radix allows it and, in place, it does not write over the input.
      // Otherwise a sweep splits the input into tmp first.
      const bool from_pairs = FirstPassReadsPairs(nf, passes) && input != buff[!ib];
      T* tmp = buff[ib];
      for (std::size_t k = 0; !from_pairs && k < ncvec; ++k) {
        hn::VFromD<D> re;
        hn::VFromD<D> im;
        LoadInterleaved2Fast(d, input + 2u * k * w, re, im);
        VStore(re, d, tmp, 2u * k);
        VStore(im, d, tmp, 2u * k + 1u);
      }
      if (split != 0) {
        RunComplexSplit<-1>(d, levels, nf, passes, tmp, buff[!ib], total_scalars, pass_twiddles,
                            from_pairs ? input : nullptr);
        ib ^= static_cast<int>(nf & 1u);
        if constexpr (kFuseCplxOrdered<D>) {
          if (fused_cplx_ord) {
            CplxFinalizeSplitOrdered(
                d, ncvec, PairsOfBlocks<T>{buff[ib], w, SplitOrder(levels, passes, ncvec)},
                buff[!ib], e_twiddles, w_twiddles, tile_scratch);
          } else {
            CplxFinalizeSplit(d, ncvec,
                              PairsOfBlocks<T>{buff[ib], w, SplitOrder(levels, passes, ncvec)},
                              buff[!ib], e_twiddles, w_twiddles, tile_scratch);
          }
        } else {
          CplxFinalizeSplit(d, ncvec,
                            PairsOfBlocks<T>{buff[ib], w, SplitOrder(levels, passes, ncvec)},
                            buff[!ib], e_twiddles, w_twiddles, tile_scratch);
        }
      } else {
        T* res = RunComplexPasses<-1>(d, nf, passes, from_pairs ? input : tmp, buff[!ib], buff[ib],
                                      pass_twiddles, from_pairs);
        ib = (res == buff[0]) ? 0 : 1;
        if constexpr (kFuseCplxOrdered<D>) {
          if (fused_cplx_ord) {
            CplxFinalizeOrdered(d, ncvec, buff[ib], buff[!ib], e_twiddles, w_twiddles,
                                tile_scratch);
          } else {
            CplxFinalize(d, ncvec, buff[ib], buff[!ib], e_twiddles, w_twiddles, tile_scratch);
          }
        } else {
          CplxFinalize(d, ncvec, buff[ib], buff[!ib], e_twiddles, w_twiddles, tile_scratch);
        }
      }
      ib = !ib;
    }
    if (do_post_reorder) {
      RunReorder(d, buff[ib], buff[!ib], n, kind, Direction::kForward);
      ib = !ib;
    }
  } else {
    const bool fused_cplx_pre =
        ordered && (kind == TransformKind::kComplex) && kFuseCplxOrdered<D>;
    const bool fused_real_pre =
        ordered && (kind == TransformKind::kReal) && kFuseRealOrdered<D> &&
        (w == 2u || w == 4u || w == 8u);
    const bool fused_real_split =
        (split != 0) && (kind == TransformKind::kReal) &&
        CanFuseRealSplit(levels, nf, passes, total_scalars / w);
    ib = (nf_odd ? 1 : 0) ^ split ^ (fused_real_split ? 1 : 0);
    const T* pre_in = input;
    if (ordered && !fused_cplx_pre && !fused_real_pre) {
      if (input == buff[!ib]) ib = !ib;
      RunReorder(d, input, buff[!ib], n, kind, Direction::kBackward);
      pre_in = buff[!ib];
    } else {
      if (input == buff[ib]) ib = !ib;
    }

    if (kind == TransformKind::kReal) {
      if constexpr (kFuseRealOrdered<D>) {
        if (fused_real_pre) {
          RealPreprocessOrdered(d, ncvec, pre_in, buff[ib], e_twiddles, w_twiddles, tile_scratch);
        } else {
          RealPreprocess(d, ncvec, pre_in, buff[ib], e_twiddles, w_twiddles, tile_scratch);
        }
      } else {
        RealPreprocess(d, ncvec, pre_in, buff[ib], e_twiddles, w_twiddles, tile_scratch);
      }
      if (split != 0) {
        if (fused_real_split) {
          RunRealBackwardBlock(d, 0u, levels, nf - 1u, passes, buff[ib], buff[!ib], total_scalars,
                               pass_twiddles);
          const int res = ib ^ static_cast<int>((nf - 1u) & 1u);
          SplitRealInterComposed(d, total_scalars / w, levels, nf, passes, buff[res],
                                 buff[res ^ 1]);
          ib = res ^ 1;
        } else {
          RunRealBackwardBlock(d, 0u, levels, nf, passes, buff[ib], buff[!ib], total_scalars,
                               pass_twiddles);
          const int res = ib ^ static_cast<int>(nf & 1u);
          SpreadBlocks(d, total_scalars / w, SplitOrder(levels, passes, total_scalars / w),
                       buff[res], buff[res ^ 1]);
          ib = res ^ 1;
        }
      } else {
        T* res = RunRealBackwardPasses(d, nf, passes, buff[ib], buff[0], buff[1], pass_twiddles);
        ib = (res == buff[0]) ? 0 : 1;
      }
    } else {
      if constexpr (kFuseCplxOrdered<D>) {
        if (fused_cplx_pre) {
          CplxPreprocessOrdered(d, ncvec, pre_in, buff[ib], e_twiddles, w_twiddles, tile_scratch);
        } else {
          CplxPreprocess(d, ncvec, pre_in, buff[ib], e_twiddles, w_twiddles, tile_scratch);
        }
      } else {
        CplxPreprocess(d, ncvec, pre_in, buff[ib], e_twiddles, w_twiddles, tile_scratch);
      }
      if (split != 0) {
        RunComplexSplit<+1>(d, levels, nf, passes, buff[ib], buff[!ib], total_scalars,
                            pass_twiddles);
        const int res = ib ^ static_cast<int>(nf & 1u);
        const T* blocks = buff[res];
        T* ordered_out = buff[res ^ 1];
        SplitOrder order(levels, passes, ncvec);
        for (std::size_t k = 0; k < ncvec; ++k) {
          const std::size_t pos = order.NextPosition();
          const auto re = VLoad(d, blocks, 2u * pos);
          const auto im = VLoad(d, blocks, 2u * pos + 1u);
          StoreInterleaved2Fast(re, im, d, ordered_out + 2u * k * w);
        }
        ib = res ^ 1;
      } else {
        const bool to_pairs = LastPassWritesPairs(nf, passes);
        T* res = RunComplexPasses<+1>(d, nf, passes, buff[ib], buff[0], buff[1], pass_twiddles,
                                      false, to_pairs);
        ib = (res == buff[0]) ? 0 : 1;
        for (std::size_t k = 0; !to_pairs && k < ncvec; ++k) {
          const auto re = VLoad(d, buff[ib], 2u * k);
          const auto im = VLoad(d, buff[ib], 2u * k + 1u);
          StoreInterleaved2Fast(re, im, d, buff[ib] + 2u * k * w);
        }
      }
    }
  }

  if (buff[ib] != output) {
    std::memcpy(output, buff[ib], total_scalars * sizeof(T));
  }
  return Status::kOk;
}

template <typename T>
Status TransformScalable(const T* in,
                         T* out,
                         T* scratch,
                         const T* e_twiddles,
                         const T* pass_twiddles,
                         const double* w_twiddles,
                         std::size_t n,
                         std::size_t ncvec,
                         std::size_t nf,
                         const detail::PassGeom* passes,
                         TransformKind kind,
                         Direction dir,
                         bool ordered,
                         std::size_t split_bytes) {
  const WideTag<T> d;
  return TransformInternal(d, in, out, scratch, e_twiddles, pass_twiddles,
                           w_twiddles, n, ncvec, nf, passes, kind, dir, ordered, split_bytes);
}

template <typename T>
Status TransformCapped4(const T* in,
                        T* out,
                        T* scratch,
                        const T* e_twiddles,
                        const T* pass_twiddles,
                        const double* w_twiddles,
                        std::size_t n,
                        std::size_t ncvec,
                        std::size_t nf,
                        const detail::PassGeom* passes,
                        TransformKind kind,
                        Direction dir,
                        bool ordered,
                        std::size_t split_bytes) {
  const hn::CappedTag<T, 4> d;
  return TransformInternal(d, in, out, scratch, e_twiddles, pass_twiddles,
                           w_twiddles, n, ncvec, nf, passes, kind, dir, ordered, split_bytes);
}

template <typename T>
Status TransformCapped8(const T* in,
                        T* out,
                        T* scratch,
                        const T* e_twiddles,
                        const T* pass_twiddles,
                        const double* w_twiddles,
                        std::size_t n,
                        std::size_t ncvec,
                        std::size_t nf,
                        const detail::PassGeom* passes,
                        TransformKind kind,
                        Direction dir,
                        bool ordered,
                        std::size_t split_bytes) {
  if constexpr (kHasEightLaneTier<T>) {
    const hn::CappedTag<T, 8> d;
    return TransformInternal(d, in, out, scratch, e_twiddles, pass_twiddles,
                             w_twiddles, n, ncvec, nf, passes, kind, dir, ordered, split_bytes);
  } else {
    return TransformScalable<T>(in, out, scratch, e_twiddles, pass_twiddles,
                                w_twiddles, n, ncvec, nf, passes, kind, dir, ordered, split_bytes);
  }
}

template <typename T>
Status ReorderScalable(const T* HWY_RESTRICT in,
                       T* HWY_RESTRICT out,
                       std::size_t n,
                       TransformKind kind,
                       Direction dir) {
  const WideTag<T> d;
  return RunReorder(d, in, out, n, kind, dir);
}

template <typename T>
Status ReorderCapped4(const T* HWY_RESTRICT in,
                      T* HWY_RESTRICT out,
                      std::size_t n,
                      TransformKind kind,
                      Direction dir) {
  const hn::CappedTag<T, 4> d;
  return RunReorder(d, in, out, n, kind, dir);
}

template <typename T>
Status ReorderCapped8(const T* HWY_RESTRICT in,
                      T* HWY_RESTRICT out,
                      std::size_t n,
                      TransformKind kind,
                      Direction dir) {
  if constexpr (kHasEightLaneTier<T>) {
    const hn::CappedTag<T, 8> d;
    return RunReorder(d, in, out, n, kind, dir);
  } else {
    return ReorderScalable<T>(in, out, n, kind, dir);
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_PFFFT_HWY_INL_HPP_
