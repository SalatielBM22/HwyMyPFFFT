// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Per-target Google Highway kernel entry points (re-included by foreach_target.h).

#include <cstddef>

#include "src/kernels/convolve-inl.hpp"
#include "src/kernels/radices_cplx-inl.hpp"
#include "src/kernels/radices_real-inl.hpp"
#include "src/kernels/reorder-inl.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <typename T>
std::size_t QueryActiveLanes() noexcept {
  const hn::ScalableTag<T> d;
  return hn::Lanes(d);
}

inline const char* QueryTargetName() noexcept {
  return hwy::TargetName(HWY_TARGET);
}

template <typename T>
void ZConvolveAccumulateScalable(const T* HWY_RESTRICT a,
                                  const T* HWY_RESTRICT b,
                                  T* HWY_RESTRICT out,
                                  std::size_t total_scalars,
                                  T scale) noexcept {
  const hn::ScalableTag<T> d;
  ZConvolveAccumulateKernel(d, a, b, out, total_scalars, scale);
}

template <typename T>
void ZConvolveAccumulateCapped4(const T* HWY_RESTRICT a,
                                const T* HWY_RESTRICT b,
                                T* HWY_RESTRICT out,
                                std::size_t total_scalars,
                                T scale) noexcept {
  const hn::CappedTag<T, 4> d;
  ZConvolveAccumulateKernel(d, a, b, out, total_scalars, scale);
}

template <typename T>
void ZConvolveNoAccuScalable(const T* HWY_RESTRICT a,
                             const T* HWY_RESTRICT b,
                             T* HWY_RESTRICT out,
                             std::size_t total_scalars,
                             T scale) noexcept {
  const hn::ScalableTag<T> d;
  ZConvolveNoAccuKernel(d, a, b, out, total_scalars, scale);
}

template <typename T>
void ZConvolveNoAccuCapped4(const T* HWY_RESTRICT a,
                           const T* HWY_RESTRICT b,
                           T* HWY_RESTRICT out,
                           std::size_t total_scalars,
                           T scale) noexcept {
  const hn::CappedTag<T, 4> d;
  ZConvolveNoAccuKernel(d, a, b, out, total_scalars, scale);
}

template <typename T>
Status TransformUnorderedScalable(const T* HWY_RESTRICT in,
                                  T* HWY_RESTRICT out,
                                  T* HWY_RESTRICT scratch,
                                  const T* HWY_RESTRICT twiddles,
                                  std::size_t n,
                                  TransformKind kind,
                                  Direction dir) noexcept {
  const hn::ScalableTag<T> d;
  if (kind == TransformKind::kReal) {
    return RunRealPasses(d, in, out, scratch, twiddles, n, dir);
  }
  return RunComplexButterflies(d, in, out, scratch, twiddles, n, dir);
}

template <typename T>
Status TransformUnorderedCapped4(const T* HWY_RESTRICT in,
                                 T* HWY_RESTRICT out,
                                 T* HWY_RESTRICT scratch,
                                 const T* HWY_RESTRICT twiddles,
                                 std::size_t n,
                                 TransformKind kind,
                                 Direction dir) noexcept {
  const hn::CappedTag<T, 4> d;
  if (kind == TransformKind::kReal) {
    return RunRealPasses(d, in, out, scratch, twiddles, n, dir);
  }
  return RunComplexButterflies(d, in, out, scratch, twiddles, n, dir);
}

template <typename T>
Status ReorderScalable(const T* HWY_RESTRICT in,
                       T* HWY_RESTRICT out,
                       std::size_t n,
                       TransformKind kind,
                       Direction dir) noexcept {
  const hn::ScalableTag<T> d;
  return RunReorder(d, in, out, n, kind, dir);
}

template <typename T>
Status ReorderCapped4(const T* HWY_RESTRICT in,
                      T* HWY_RESTRICT out,
                      std::size_t n,
                      TransformKind kind,
                      Direction dir) noexcept {
  const hn::CappedTag<T, 4> d;
  return RunReorder(d, in, out, n, kind, dir);
}

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();
