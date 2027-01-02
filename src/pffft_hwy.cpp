// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Translation unit orchestrating Google Highway dynamic/static dispatch.

#include "src/target_policy.hpp"  // before any Highway header

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <memory>
#include <new>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/pffft_hwy-inl.hpp"
#include <hwy/foreach_target.h>  // IWYU pragma: keep
#include <hwy/highway.h>
#include <hwy/aligned_allocator.h>

#include "hwymypffft/hwymypffft.hpp"
#include "src/pffft_hwy-inl.hpp"
#include "src/width_policy.hpp"

#if HWY_ONCE
namespace hwymypffft {
namespace {

constexpr bool is_direction(Direction dir) noexcept {
  return dir == Direction::kForward || dir == Direction::kBackward;
}

HWY_EXPORT(QueryTargetName);
HWY_EXPORT(QuerySupportsDouble4Pair);
HWY_EXPORT(TransformDouble4Proto);
HWY_EXPORT(ReorderDouble4Proto);
HWY_EXPORT(ZConvolveAccDouble4Proto);
HWY_EXPORT(ZConvolveNoAccuDouble4Proto);
HWY_EXPORT(ZConvertZpDouble4Proto);
HWY_EXPORT(ZConvolveZpDouble4Proto);
HWY_EXPORT_T(QueryActiveLanesF32, QueryActiveLanes<float>);
HWY_EXPORT_T(QueryActiveLanesF64, QueryActiveLanes<double>);
HWY_EXPORT_T(QueryCapped4LanesF32, QueryCapped4Lanes<float>);
HWY_EXPORT_T(QueryCapped4LanesF64, QueryCapped4Lanes<double>);

HWY_EXPORT_T(ZConvolveAccScalableF32, ZConvolveAccumulateScalable<float>);
HWY_EXPORT_T(ZConvolveAccCapped4F32, ZConvolveAccumulateCapped4<float>);
HWY_EXPORT_T(ZConvolveAccCapped8F32, ZConvolveAccumulateCapped8<float>);
HWY_EXPORT_T(ZConvolveAccScalableF64, ZConvolveAccumulateScalable<double>);
HWY_EXPORT_T(ZConvolveAccCapped4F64, ZConvolveAccumulateCapped4<double>);

HWY_EXPORT_T(ZConvolveNoAccuScalableF32, ZConvolveNoAccuScalable<float>);
HWY_EXPORT_T(ZConvolveNoAccuCapped4F32, ZConvolveNoAccuCapped4<float>);
HWY_EXPORT_T(ZConvolveNoAccuCapped8F32, ZConvolveNoAccuCapped8<float>);
HWY_EXPORT_T(ZConvolveNoAccuScalableF64, ZConvolveNoAccuScalable<double>);
HWY_EXPORT_T(ZConvolveNoAccuCapped4F64, ZConvolveNoAccuCapped4<double>);

HWY_EXPORT_T(ZConvertZpScalableF32, ZConvertZeroPhaseScalable<float>);
HWY_EXPORT_T(ZConvertZpCapped4F32, ZConvertZeroPhaseCapped4<float>);
HWY_EXPORT_T(ZConvertZpCapped8F32, ZConvertZeroPhaseCapped8<float>);
HWY_EXPORT_T(ZConvertZpScalableF64, ZConvertZeroPhaseScalable<double>);
HWY_EXPORT_T(ZConvertZpCapped4F64, ZConvertZeroPhaseCapped4<double>);
HWY_EXPORT_T(ZConvolveZpScalableF32, ZConvolveZeroPhaseScalable<float>);
HWY_EXPORT_T(ZConvolveZpCapped4F32, ZConvolveZeroPhaseCapped4<float>);
HWY_EXPORT_T(ZConvolveZpCapped8F32, ZConvolveZeroPhaseCapped8<float>);
HWY_EXPORT_T(ZConvolveZpScalableF64, ZConvolveZeroPhaseScalable<double>);
HWY_EXPORT_T(ZConvolveZpCapped4F64, ZConvolveZeroPhaseCapped4<double>);

HWY_EXPORT_T(TransformScalableF32, TransformScalable<float>);
HWY_EXPORT_T(TransformCapped4F32, TransformCapped4<float>);
HWY_EXPORT_T(TransformCapped8F32, TransformCapped8<float>);
HWY_EXPORT_T(TransformScalableF64, TransformScalable<double>);
HWY_EXPORT_T(TransformCapped4F64, TransformCapped4<double>);

HWY_EXPORT_T(ReorderScalableF32, ReorderScalable<float>);
HWY_EXPORT_T(ReorderCapped4F32, ReorderCapped4<float>);
HWY_EXPORT_T(ReorderCapped8F32, ReorderCapped8<float>);
HWY_EXPORT_T(ReorderScalableF64, ReorderScalable<double>);
HWY_EXPORT_T(ReorderCapped4F64, ReorderCapped4<double>);

template <typename T>
std::size_t active_scalable_lanes() noexcept {
  if constexpr (std::is_same_v<T, float>) {
    return HWY_DYNAMIC_DISPATCH_T(QueryActiveLanesF32)();
  } else {
    return HWY_DYNAMIC_DISPATCH_T(QueryActiveLanesF64)();
  }
}

template <typename T>
std::size_t active_capped4_lanes() noexcept {
  if constexpr (std::is_same_v<T, float>) {
    return HWY_DYNAMIC_DISPATCH_T(QueryCapped4LanesF32)();
  } else {
    return HWY_DYNAMIC_DISPATCH_T(QueryCapped4LanesF64)();
  }
}

template <typename T>
std::size_t scalars_per_transform(std::size_t n, TransformKind kind) noexcept {
  return (kind == TransformKind::kReal) ? n : (2u * n);
}

// 4K-aliasing mitigation (cache-line coloring): shift internal scratch by
// +256 bytes (4 cache lines, keeping 64-byte alignment) when transform arrays
// are >= 4 KiB so ping-pong passes do not 4K-alias page-aligned caller buffers.
constexpr std::size_t k4KColorBytes = 256;

// Calls without a usable caller scratch work on the stack up to this size, so a
// plan can be shared. Larger ones borrow the plan's buffer, one call at a time.
constexpr std::size_t kStackScratchBytes = 16u * 1024u;

template <typename T, typename Fn>
HWY_NOINLINE Status with_stack_scratch(const Fn& fn) noexcept {
  alignas(64) T buffer[kStackScratchBytes / sizeof(T)];
  return fn(buffer);
}

template <typename T, typename Fn>
Status with_internal_scratch(std::size_t count, std::atomic_flag& busy, T* plan_buffer,
                             const Fn& fn) noexcept {
  if (count * sizeof(T) <= kStackScratchBytes) {
    return with_stack_scratch<T>(fn);
  }
  if (busy.test_and_set(std::memory_order_acquire)) {
    return Status::kPlanBusy;
  }
  const Status status = fn(plan_buffer);
  busy.clear(std::memory_order_release);
  return status;
}

// Kernels of the target a plan was created for. Resolved once by try_create:
// the plan's lane count, twiddles and pass geometry are only valid for them,
// and calls skip Highway's per-call target lookup.
template <typename T>
struct KernelTable {
  decltype(&HWY_STATIC_DISPATCH(TransformScalable<T>)) transform = nullptr;
  decltype(&HWY_STATIC_DISPATCH(ReorderScalable<T>)) reorder = nullptr;
  decltype(&HWY_STATIC_DISPATCH(ZConvolveAccumulateScalable<T>)) zconvolve_accumulate = nullptr;
  decltype(&HWY_STATIC_DISPATCH(ZConvolveNoAccuScalable<T>)) zconvolve_no_accu = nullptr;
  decltype(&HWY_STATIC_DISPATCH(ZConvertZeroPhaseScalable<T>)) zconvert_zp = nullptr;
  decltype(&HWY_STATIC_DISPATCH(ZConvolveZeroPhaseScalable<T>)) zconvolve_zp = nullptr;
};

// Call only after a dispatched call has initialised Highway's chosen target.
template <typename T>
KernelTable<T> resolve_kernels(detail::KernelWidth width) noexcept {
  if constexpr (std::is_same_v<T, float>) {
    if (width == detail::KernelWidth::kFour) {
      return {HWY_DYNAMIC_POINTER_T(TransformCapped4F32), HWY_DYNAMIC_POINTER_T(ReorderCapped4F32),
              HWY_DYNAMIC_POINTER_T(ZConvolveAccCapped4F32),
              HWY_DYNAMIC_POINTER_T(ZConvolveNoAccuCapped4F32),
              HWY_DYNAMIC_POINTER_T(ZConvertZpCapped4F32), HWY_DYNAMIC_POINTER_T(ZConvolveZpCapped4F32)};
    }
    if (width == detail::KernelWidth::kEight) {
      return {HWY_DYNAMIC_POINTER_T(TransformCapped8F32), HWY_DYNAMIC_POINTER_T(ReorderCapped8F32),
              HWY_DYNAMIC_POINTER_T(ZConvolveAccCapped8F32),
              HWY_DYNAMIC_POINTER_T(ZConvolveNoAccuCapped8F32),
              HWY_DYNAMIC_POINTER_T(ZConvertZpCapped8F32), HWY_DYNAMIC_POINTER_T(ZConvolveZpCapped8F32)};
    }
    return {HWY_DYNAMIC_POINTER_T(TransformScalableF32), HWY_DYNAMIC_POINTER_T(ReorderScalableF32),
            HWY_DYNAMIC_POINTER_T(ZConvolveAccScalableF32),
            HWY_DYNAMIC_POINTER_T(ZConvolveNoAccuScalableF32),
              HWY_DYNAMIC_POINTER_T(ZConvertZpScalableF32), HWY_DYNAMIC_POINTER_T(ZConvolveZpScalableF32)};
  } else {
    if (width == detail::KernelWidth::kFour) {
      return {HWY_DYNAMIC_POINTER_T(TransformCapped4F64), HWY_DYNAMIC_POINTER_T(ReorderCapped4F64),
              HWY_DYNAMIC_POINTER_T(ZConvolveAccCapped4F64),
              HWY_DYNAMIC_POINTER_T(ZConvolveNoAccuCapped4F64),
              HWY_DYNAMIC_POINTER_T(ZConvertZpCapped4F64), HWY_DYNAMIC_POINTER_T(ZConvolveZpCapped4F64)};
    }
    return {HWY_DYNAMIC_POINTER_T(TransformScalableF64), HWY_DYNAMIC_POINTER_T(ReorderScalableF64),
            HWY_DYNAMIC_POINTER_T(ZConvolveAccScalableF64),
            HWY_DYNAMIC_POINTER_T(ZConvolveNoAccuScalableF64),
              HWY_DYNAMIC_POINTER_T(ZConvertZpScalableF64), HWY_DYNAMIC_POINTER_T(ZConvolveZpScalableF64)};
  }
}

}  // namespace

const char* dispatched_target_name() noexcept { return HWY_DYNAMIC_DISPATCH(QueryTargetName)(); }

template <typename T>
struct Plan<T>::Impl {
  std::size_t n = 0;
  TransformKind kind = TransformKind::kReal;
  std::size_t lanes = 4;
  SpectrumLayoutTag layout{};
  std::size_t ncvec = 0;
  std::size_t nf = 0;
  detail::KernelWidth width = detail::KernelWidth::kNative;
  KernelTable<T> kernels;
  std::size_t scratch_count = 0;
  std::size_t split_bytes = 0;
  const char* target_name = "unknown";
  int ifac[detail::kIfacMaxSize]{};
  detail::PassGeom passes[detail::kIfacMaxSize]{};
  hwy::AlignedFreeUniquePtr<T[]> e_twiddles;
  hwy::AlignedFreeUniquePtr<T[]> pass_twiddles;
  hwy::AlignedFreeUniquePtr<double[]> w_twiddles;
  hwy::AlignedFreeUniquePtr<T[]> scratch_storage;
  T* scratch_ptr = nullptr;  // null when every call fits on the stack
  std::atomic_flag scratch_busy;
};

template <typename T>
Plan<T>::Plan() noexcept = default;

template <typename T>
Plan<T>::~Plan() noexcept = default;

template <typename T>
Plan<T>::Plan(Plan&&) noexcept = default;

template <typename T>
Plan<T>& Plan<T>::operator=(Plan&&) noexcept = default;

template <typename T>
Status Plan<T>::try_create(std::size_t n, TransformKind kind, Plan& out_plan) noexcept {
  if (kind != TransformKind::kReal && kind != TransformKind::kComplex) {
    return Status::kInvalidArgument;
  }
  if (!is_valid_transform_size(n, kind)) {
    return Status::kInvalidSize;
  }

  const std::size_t native_lanes = active_scalable_lanes<T>();
  const bool use_double4_proto =
      std::is_same_v<T, double> &&
      detail::UseDouble4Pair(n, kind, native_lanes,
                             HWY_DYNAMIC_DISPATCH(QuerySupportsDouble4Pair)());
  const detail::KernelWidth width =
      use_double4_proto ? detail::KernelWidth::kNative
                        : detail::choose_kernel_width(n, kind, native_lanes);
  std::size_t effective_lanes = use_double4_proto ? 4u : native_lanes;
  if (!use_double4_proto) {
    if (width == detail::KernelWidth::kEight) {
      effective_lanes = 8u;
    } else if (width == detail::KernelWidth::kFour) {
      effective_lanes = active_capped4_lanes<T>();
    }
  }

  auto impl = std::unique_ptr<Impl>(new (std::nothrow) Impl());
  if (!impl) {
    return Status::kAllocationFailed;
  }

  impl->n = n;
  impl->kind = kind;
  impl->lanes = effective_lanes;
  impl->layout = SpectrumLayoutTag(n, effective_lanes, kind == TransformKind::kReal);
  impl->width = width;
  if constexpr (std::is_same_v<T, double>) {
    if (use_double4_proto) {
      impl->kernels = {HWY_DYNAMIC_POINTER(TransformDouble4Proto),
                       HWY_DYNAMIC_POINTER(ReorderDouble4Proto),
                       HWY_DYNAMIC_POINTER(ZConvolveAccDouble4Proto),
                       HWY_DYNAMIC_POINTER(ZConvolveNoAccuDouble4Proto),
                       HWY_DYNAMIC_POINTER(ZConvertZpDouble4Proto),
                       HWY_DYNAMIC_POINTER(ZConvolveZpDouble4Proto)};
    } else {
      impl->kernels = resolve_kernels<T>(width);
    }
  } else {
    impl->kernels = resolve_kernels<T>(width);
  }
  impl->ncvec = ((kind == TransformKind::kReal) ? (n / 2u) : n) / effective_lanes;
  impl->scratch_count = scalars_per_transform<T>(n, kind);
  impl->target_name = HWY_DYNAMIC_DISPATCH(QueryTargetName)();

  const std::size_t n_sub = n / effective_lanes;
  const std::size_t e_count =
      (effective_lanes > 1u) ? (2u * impl->ncvec * (effective_lanes - 1u)) : 1u;
  const std::size_t tw_count = 2u * impl->ncvec + 4u;
  const std::size_t w_tw_count = 4u * effective_lanes;

  const std::size_t scratch_bytes = impl->scratch_count * sizeof(T);
  const bool needs_buffer = scratch_bytes > kStackScratchBytes;
  const std::size_t color_elems = k4KColorBytes / sizeof(T);

  impl->e_twiddles = hwy::AllocateAligned<T>(e_count);
  impl->pass_twiddles = hwy::AllocateAligned<T>(tw_count);
  impl->w_twiddles = hwy::AllocateAligned<double>(w_tw_count);
  if (needs_buffer) {
    impl->scratch_storage = hwy::AllocateAligned<T>(impl->scratch_count + color_elems);
  }
  if (!impl->e_twiddles || !impl->pass_twiddles || !impl->w_twiddles ||
      (needs_buffer && !impl->scratch_storage)) {
    return Status::kAllocationFailed;
  }
  if (needs_buffer) {
    impl->scratch_ptr = impl->scratch_storage.get() + color_elems;
  }

  std::memset(impl->pass_twiddles.get(), 0, tw_count * sizeof(T));
  detail::InitFinalizeTwiddles<T>(n, impl->ncvec, effective_lanes, impl->e_twiddles.get());
  detail::InitWideTwiddles(effective_lanes, impl->w_twiddles.get());

  const bool ok = (kind == TransformKind::kReal)
                      ? detail::InitRealTwiddles<T>(static_cast<int>(n_sub),
                                                    impl->pass_twiddles.get(),
                                                    impl->ifac,
                                                    effective_lanes)
                      : detail::InitComplexTwiddles<T>(static_cast<int>(n_sub),
                                                       impl->pass_twiddles.get(),
                                                       impl->ifac);
  if (!ok) {
    return Status::kInvalidSize;
  }

  impl->nf = static_cast<std::size_t>(impl->ifac[1]);
  detail::BuildPassPlan(n_sub, impl->ifac, kind == TransformKind::kComplex, impl->passes);
  // A real array is n values, a complex one 2n.
  const bool real = kind == TransformKind::kReal;
  impl->split_bytes = detail::SplitThreshold((real ? n : 2u * n) * sizeof(T), real);

  out_plan.impl_ = std::move(impl);
  return Status::kOk;
}

template <typename T>
std::size_t Plan<T>::size() const noexcept {
  return impl_ ? impl_->n : 0u;
}

template <typename T>
TransformKind Plan<T>::kind() const noexcept {
  return impl_ ? impl_->kind : TransformKind::kReal;
}

template <typename T>
std::size_t Plan<T>::simd_lanes() const noexcept {
  return impl_ ? impl_->lanes : 0u;
}

template <typename T>
bool Plan<T>::uses_128bit_fallback() const noexcept {
  return impl_ && impl_->width == detail::KernelWidth::kFour;
}

template <typename T>
std::size_t Plan<T>::scratch_elements() const noexcept {
  return impl_ ? impl_->scratch_count : 0u;
}

template <typename T>
std::size_t Plan<T>::alignment_bytes() const noexcept {
  return HWY_ALIGNMENT;
}

template <typename T>
SpectrumLayoutTag Plan<T>::spectrum_layout() const noexcept {
  return impl_ ? impl_->layout : SpectrumLayoutTag{};
}

template <typename T>
const char* Plan<T>::active_target_name() const noexcept {
  return impl_ ? impl_->target_name : "uninitialized";
}

template <typename T>
Status Plan<T>::transform_unordered(const T* input,
                                    UnorderedSpectrumView<T> output,
                                    T* scratch,
                                    Direction dir) const noexcept {
  if (!impl_) {
    return Status::kNullPointer;
  }
  if (!is_direction(dir)) {
    return Status::kInvalidArgument;
  }
  if (input == nullptr || output.data == nullptr) {
    return Status::kNullPointer;
  }
  if (!output.is_valid_for(spectrum_layout())) {
    return Status::kIncompatibleSpectrum;
  }
  const auto run = [&](T* work) {
    return impl_->kernels.transform(
        input, output.data, work, impl_->e_twiddles.get(), impl_->pass_twiddles.get(),
        impl_->w_twiddles.get(), impl_->n, impl_->ncvec, impl_->nf, impl_->passes, impl_->kind,
        dir, false, impl_->split_bytes);
  };
  if (scratch != nullptr && scratch != output.data && scratch != input) {
    return run(scratch);
  }
  return with_internal_scratch<T>(impl_->scratch_count, impl_->scratch_busy, impl_->scratch_ptr,
                                  run);
}

template <typename T>
Status Plan<T>::transform_ordered(const T* input,
                                  T* output,
                                  T* scratch,
                                  Direction dir) const noexcept {
  if (!impl_) {
    return Status::kNullPointer;
  }
  if (!is_direction(dir)) {
    return Status::kInvalidArgument;
  }
  if (input == nullptr || output == nullptr) {
    return Status::kNullPointer;
  }
  const auto run = [&](T* work) {
    return impl_->kernels.transform(
        input, output, work, impl_->e_twiddles.get(), impl_->pass_twiddles.get(),
        impl_->w_twiddles.get(), impl_->n, impl_->ncvec, impl_->nf, impl_->passes, impl_->kind,
        dir, true, impl_->split_bytes);
  };
  if (scratch != nullptr && scratch != output && scratch != input) {
    return run(scratch);
  }
  return with_internal_scratch<T>(impl_->scratch_count, impl_->scratch_busy, impl_->scratch_ptr,
                                  run);
}

template <typename T>
Status Plan<T>::reorder(ConstUnorderedSpectrumView<T> input,
                        T* output,
                        Direction dir) const noexcept {
  if (!impl_) {
    return Status::kNullPointer;
  }
  if (!is_direction(dir)) {
    return Status::kInvalidArgument;
  }
  if (input.data == nullptr || output == nullptr) {
    return Status::kNullPointer;
  }
  if (!input.is_valid_for(spectrum_layout())) {
    return Status::kIncompatibleSpectrum;
  }
  if (input.data != output) {
    return impl_->kernels.reorder(input.data, output, impl_->n, impl_->kind, dir);
  }
  return with_internal_scratch<T>(
      impl_->scratch_count, impl_->scratch_busy, impl_->scratch_ptr, [&](T* work) {
        const Status st = impl_->kernels.reorder(input.data, work, impl_->n, impl_->kind, dir);
        if (st == Status::kOk) {
          std::memcpy(output, work, impl_->scratch_count * sizeof(T));
        }
        return st;
      });
}

template <typename T>
Status Plan<T>::zconvolve_accumulate(ConstUnorderedSpectrumView<T> dft_a,
                                       ConstUnorderedSpectrumView<T> dft_b,
                                       UnorderedSpectrumView<T> out,
                                       T scale) const noexcept {
  if (!impl_) [[unlikely]] {
    return Status::kNullPointer;
  }
  if (dft_a.data == nullptr || dft_b.data == nullptr || out.data == nullptr) [[unlikely]] {
    return Status::kNullPointer;
  }
  const std::uint64_t expected = impl_->layout.packed;
  if (((dft_a.layout.packed ^ expected) |
       (dft_b.layout.packed ^ expected) |
       (out.layout.packed ^ expected)) != 0u) [[unlikely]] {
    return Status::kIncompatibleSpectrum;
  }

  impl_->kernels.zconvolve_accumulate(dft_a.data, dft_b.data, out.data, impl_->scratch_count,
                                      impl_->kind, scale);
  return Status::kOk;
}

template <typename T>
Status Plan<T>::zconvolve_no_accu(ConstUnorderedSpectrumView<T> dft_a,
                                    ConstUnorderedSpectrumView<T> dft_b,
                                    UnorderedSpectrumView<T> out,
                                    T scale) const noexcept {
  if (!impl_) [[unlikely]] {
    return Status::kNullPointer;
  }
  if (dft_a.data == nullptr || dft_b.data == nullptr || out.data == nullptr) [[unlikely]] {
    return Status::kNullPointer;
  }
  const std::uint64_t expected = impl_->layout.packed;
  if (((dft_a.layout.packed ^ expected) |
       (dft_b.layout.packed ^ expected) |
       (out.layout.packed ^ expected)) != 0u) [[unlikely]] {
    return Status::kIncompatibleSpectrum;
  }

  impl_->kernels.zconvolve_no_accu(dft_a.data, dft_b.data, out.data, impl_->scratch_count,
                                   impl_->kind, scale);
  return Status::kOk;
}

template <typename T>
Status Plan<T>::zconvert_zero_phase(ConstUnorderedSpectrumView<T> input,
                                    UnorderedSpectrumView<T> output,
                                    T scale) const noexcept {
  if (!impl_) [[unlikely]] {
    return Status::kNullPointer;
  }
  if (impl_->kind != TransformKind::kReal) [[unlikely]] {
    return Status::kInvalidArgument;
  }
  if (input.data == nullptr || output.data == nullptr) [[unlikely]] {
    return Status::kNullPointer;
  }
  const std::uint64_t expected = impl_->layout.packed;
  if (((input.layout.packed ^ expected) | (output.layout.packed ^ expected)) != 0u) [[unlikely]] {
    return Status::kIncompatibleSpectrum;
  }
  // 1/N here, so that forward, convolve, backward has unit gain.
  impl_->kernels.zconvert_zp(input.data, output.data, impl_->scratch_count,
                             scale / static_cast<T>(impl_->n));
  return Status::kOk;
}

template <typename T>
Status Plan<T>::zconvolve_zero_phase(ConstUnorderedSpectrumView<T> x,
                                     ConstUnorderedSpectrumView<T> zero_phase,
                                     UnorderedSpectrumView<T> out) const noexcept {
  if (!impl_) [[unlikely]] {
    return Status::kNullPointer;
  }
  if (impl_->kind != TransformKind::kReal) [[unlikely]] {
    return Status::kInvalidArgument;
  }
  if (x.data == nullptr || zero_phase.data == nullptr || out.data == nullptr) [[unlikely]] {
    return Status::kNullPointer;
  }
  const std::uint64_t expected = impl_->layout.packed;
  if (((x.layout.packed ^ expected) |
       (zero_phase.layout.packed ^ expected) |
       (out.layout.packed ^ expected)) != 0u) [[unlikely]] {
    return Status::kIncompatibleSpectrum;
  }
  impl_->kernels.zconvolve_zp(x.data, zero_phase.data, out.data, impl_->scratch_count);
  return Status::kOk;
}

template class Plan<float>;
template class Plan<double>;

}  // namespace hwymypffft
#endif  // HWY_ONCE
