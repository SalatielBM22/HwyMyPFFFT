// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Translation unit orchestrating Google Highway dynamic/static dispatch.

#include <algorithm>
#include <cstddef>
#include <memory>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/pffft_hwy-inl.hpp"
#include <hwy/foreach_target.h>  // IWYU pragma: keep
#include <hwy/highway.h>
#include <hwy/aligned_allocator.h>

#include "hwymypffft/hwymypffft.hpp"
#include "src/pffft_hwy-inl.hpp"

#if HWY_ONCE
namespace hwymypffft {
namespace {

HWY_EXPORT(QueryTargetName);
HWY_EXPORT_T(QueryActiveLanesF32, QueryActiveLanes<float>);
HWY_EXPORT_T(QueryActiveLanesF64, QueryActiveLanes<double>);

HWY_EXPORT_T(ZConvolveAccScalableF32, ZConvolveAccumulateScalable<float>);
HWY_EXPORT_T(ZConvolveAccCapped4F32, ZConvolveAccumulateCapped4<float>);
HWY_EXPORT_T(ZConvolveAccScalableF64, ZConvolveAccumulateScalable<double>);
HWY_EXPORT_T(ZConvolveAccCapped4F64, ZConvolveAccumulateCapped4<double>);

HWY_EXPORT_T(ZConvolveNoAccuScalableF32, ZConvolveNoAccuScalable<float>);
HWY_EXPORT_T(ZConvolveNoAccuCapped4F32, ZConvolveNoAccuCapped4<float>);
HWY_EXPORT_T(ZConvolveNoAccuScalableF64, ZConvolveNoAccuScalable<double>);
HWY_EXPORT_T(ZConvolveNoAccuCapped4F64, ZConvolveNoAccuCapped4<double>);

HWY_EXPORT_T(TransformUnorderedScalableF32, TransformUnorderedScalable<float>);
HWY_EXPORT_T(TransformUnorderedCapped4F32, TransformUnorderedCapped4<float>);
HWY_EXPORT_T(TransformUnorderedScalableF64, TransformUnorderedScalable<double>);
HWY_EXPORT_T(TransformUnorderedCapped4F64, TransformUnorderedCapped4<double>);

HWY_EXPORT_T(ReorderScalableF32, ReorderScalable<float>);
HWY_EXPORT_T(ReorderCapped4F32, ReorderCapped4<float>);
HWY_EXPORT_T(ReorderScalableF64, ReorderScalable<double>);
HWY_EXPORT_T(ReorderCapped4F64, ReorderCapped4<double>);

template <typename T>
std::size_t active_scalable_lanes() noexcept {
  if constexpr (std::is_same_v<T, float>) {
    return HWY_DYNAMIC_DISPATCH(QueryActiveLanesF32)();
  } else {
    return HWY_DYNAMIC_DISPATCH(QueryActiveLanesF64)();
  }
}

template <typename T>
std::size_t scalars_per_transform(std::size_t n, TransformKind kind) noexcept {
  return (kind == TransformKind::kReal) ? n : (2u * n);
}

}  // namespace

template <typename T>
struct Plan<T>::Impl {
  std::size_t n = 0;
  TransformKind kind = TransformKind::kReal;
  std::size_t lanes = 4;
  bool use_128bit_fallback = false;
  std::size_t scratch_count = 0;
  const char* target_name = "unknown";
  hwy::AlignedFreeUniquePtr<T[]> twiddles;
  hwy::AlignedFreeUniquePtr<T[]> scratch;
};

template <typename T>
Plan<T>::~Plan() noexcept = default;

template <typename T>
Plan<T>::Plan(Plan&&) noexcept = default;

template <typename T>
Plan<T>& Plan<T>::operator=(Plan&&) noexcept = default;

template <typename T>
Status Plan<T>::try_create(std::size_t n, TransformKind kind, Plan& out_plan) noexcept {
  out_plan.impl_.reset();
  if (!is_valid_transform_size(n, kind)) {
    return Status::kInvalidSize;
  }

  const std::size_t native_lanes = active_scalable_lanes<T>();
  // PFFFT requires at least 8 complex lanes per stage (2 * 4-lane blocks for
  // real, 4-lane blocks for complex). If N is too small for wide vectors, fall
  // back automatically to a 128-bit CappedTag<T, 4> backend.
  const std::size_t min_n_for_native =
      (kind == TransformKind::kReal) ? (8u * native_lanes) : (4u * native_lanes);
  const bool fallback_128 = (native_lanes > 4u) && (n < min_n_for_native);
  const std::size_t effective_lanes = fallback_128 ? std::min<std::size_t>(4u, native_lanes)
                                                   : native_lanes;

  auto impl = std::make_unique<Impl>();
  if (!impl) {
    return Status::kAllocationFailed;
  }

  impl->n = n;
  impl->kind = kind;
  impl->lanes = effective_lanes;
  impl->use_128bit_fallback = fallback_128;
  impl->scratch_count = scalars_per_transform<T>(n, kind);
  impl->target_name = HWY_DYNAMIC_DISPATCH(QueryTargetName)();

  impl->twiddles = hwy::AllocateAligned<T>(impl->scratch_count);
  impl->scratch = hwy::AllocateAligned<T>(impl->scratch_count);
  if (!impl->twiddles || !impl->scratch) {
    return Status::kAllocationFailed;
  }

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
  return impl_ ? impl_->use_128bit_fallback : false;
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
  if (!impl_) {
    return SpectrumLayoutTag{};
  }
  return SpectrumLayoutTag{
      impl_->n,
      impl_->lanes,
      impl_->kind == TransformKind::kReal,
  };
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
  if (!impl_ || input == nullptr) {
    return Status::kNullPointer;
  }
  if (!output.is_valid_for(spectrum_layout())) {
    return Status::kIncompatibleSpectrum;
  }
  T* active_scratch = (scratch != nullptr) ? scratch : impl_->scratch.get();

  if constexpr (std::is_same_v<T, float>) {
    if (impl_->use_128bit_fallback) {
      return HWY_DYNAMIC_DISPATCH(TransformUnorderedCapped4F32)(
          input, output.data, active_scratch, impl_->twiddles.get(),
          impl_->n, impl_->kind, dir);
    }
    return HWY_DYNAMIC_DISPATCH(TransformUnorderedScalableF32)(
        input, output.data, active_scratch, impl_->twiddles.get(),
        impl_->n, impl_->kind, dir);
  } else {
    if (impl_->use_128bit_fallback) {
      return HWY_DYNAMIC_DISPATCH(TransformUnorderedCapped4F64)(
          input, output.data, active_scratch, impl_->twiddles.get(),
          impl_->n, impl_->kind, dir);
    }
    return HWY_DYNAMIC_DISPATCH(TransformUnorderedScalableF64)(
        input, output.data, active_scratch, impl_->twiddles.get(),
        impl_->n, impl_->kind, dir);
  }
}

template <typename T>
Status Plan<T>::transform_ordered(const T* input,
                                  T* output,
                                  T* scratch,
                                  Direction dir) const noexcept {
  if (!impl_ || input == nullptr || output == nullptr) {
    return Status::kNullPointer;
  }
  T* active_scratch = (scratch != nullptr) ? scratch : impl_->scratch.get();
  UnorderedSpectrumView<T> tmp_view{active_scratch, spectrum_layout()};
  const Status st = transform_unordered(input, tmp_view, output, dir);
  if (st != Status::kOk) {
    return st;
  }
  return reorder(tmp_view, output, dir);
}

template <typename T>
Status Plan<T>::reorder(ConstUnorderedSpectrumView<T> input,
                        T* output,
                        Direction dir) const noexcept {
  if (!impl_ || output == nullptr) {
    return Status::kNullPointer;
  }
  if (!input.is_valid_for(spectrum_layout())) {
    return Status::kIncompatibleSpectrum;
  }
  if constexpr (std::is_same_v<T, float>) {
    if (impl_->use_128bit_fallback) {
      return HWY_DYNAMIC_DISPATCH(ReorderCapped4F32)(
          input.data, output, impl_->n, impl_->kind, dir);
    }
    return HWY_DYNAMIC_DISPATCH(ReorderScalableF32)(
        input.data, output, impl_->n, impl_->kind, dir);
  } else {
    if (impl_->use_128bit_fallback) {
      return HWY_DYNAMIC_DISPATCH(ReorderCapped4F64)(
          input.data, output, impl_->n, impl_->kind, dir);
    }
    return HWY_DYNAMIC_DISPATCH(ReorderScalableF64)(
        input.data, output, impl_->n, impl_->kind, dir);
  }
}

template <typename T>
Status Plan<T>::zconvolve_accumulate(ConstUnorderedSpectrumView<T> dft_a,
                                       ConstUnorderedSpectrumView<T> dft_b,
                                       UnorderedSpectrumView<T> out,
                                       T scale) const noexcept {
  if (!impl_) {
    return Status::kNullPointer;
  }
  const SpectrumLayoutTag expected = spectrum_layout();
  if (!dft_a.is_valid_for(expected) ||
      !dft_b.is_valid_for(expected) ||
      !out.is_valid_for(expected)) {
    return Status::kIncompatibleSpectrum;
  }
  const std::size_t total_scalars = scalars_per_transform<T>(impl_->n, impl_->kind);

  if constexpr (std::is_same_v<T, float>) {
    if (impl_->use_128bit_fallback) {
      HWY_DYNAMIC_DISPATCH(ZConvolveAccCapped4F32)(
          dft_a.data, dft_b.data, out.data, total_scalars, scale);
    } else {
      HWY_DYNAMIC_DISPATCH(ZConvolveAccScalableF32)(
          dft_a.data, dft_b.data, out.data, total_scalars, scale);
    }
  } else {
    if (impl_->use_128bit_fallback) {
      HWY_DYNAMIC_DISPATCH(ZConvolveAccCapped4F64)(
          dft_a.data, dft_b.data, out.data, total_scalars, scale);
    } else {
      HWY_DYNAMIC_DISPATCH(ZConvolveAccScalableF64)(
          dft_a.data, dft_b.data, out.data, total_scalars, scale);
    }
  }
  return Status::kOk;
}

template <typename T>
Status Plan<T>::zconvolve_no_accu(ConstUnorderedSpectrumView<T> dft_a,
                                    ConstUnorderedSpectrumView<T> dft_b,
                                    UnorderedSpectrumView<T> out,
                                    T scale) const noexcept {
  if (!impl_) {
    return Status::kNullPointer;
  }
  const SpectrumLayoutTag expected = spectrum_layout();
  if (!dft_a.is_valid_for(expected) ||
      !dft_b.is_valid_for(expected) ||
      !out.is_valid_for(expected)) {
    return Status::kIncompatibleSpectrum;
  }
  const std::size_t total_scalars = scalars_per_transform<T>(impl_->n, impl_->kind);

  if constexpr (std::is_same_v<T, float>) {
    if (impl_->use_128bit_fallback) {
      HWY_DYNAMIC_DISPATCH(ZConvolveNoAccuCapped4F32)(
          dft_a.data, dft_b.data, out.data, total_scalars, scale);
    } else {
      HWY_DYNAMIC_DISPATCH(ZConvolveNoAccuScalableF32)(
          dft_a.data, dft_b.data, out.data, total_scalars, scale);
    }
  } else {
    if (impl_->use_128bit_fallback) {
      HWY_DYNAMIC_DISPATCH(ZConvolveNoAccuCapped4F64)(
          dft_a.data, dft_b.data, out.data, total_scalars, scale);
    } else {
      HWY_DYNAMIC_DISPATCH(ZConvolveNoAccuScalableF64)(
          dft_a.data, dft_b.data, out.data, total_scalars, scale);
    }
  }
  return Status::kOk;
}

template class Plan<float>;
template class Plan<double>;

#if defined(HWYMYPFFFT_HAS_C_API)
struct ::hwymypffft_plan_f32 {
  Plan<float> cpp_plan;
};

struct ::hwymypffft_plan_f64 {
  Plan<double> cpp_plan;
};

extern "C" {

hwymypffft_plan_f32* hwymypffft_new_plan_f32(size_t n, hwymypffft_transform_kind kind) {
  auto* wrapper = new (std::nothrow) hwymypffft_plan_f32();
  if (!wrapper) return nullptr;
  const auto cpp_kind =
      (kind == HWYMYPFFFT_REAL) ? TransformKind::kReal : TransformKind::kComplex;
  if (Plan<float>::try_create(n, cpp_kind, wrapper->cpp_plan) != Status::kOk) {
    delete wrapper;
    return nullptr;
  }
  return wrapper;
}

void hwymypffft_destroy_plan_f32(hwymypffft_plan_f32* plan) {
  delete plan;
}

int hwymypffft_transform_unordered_f32(const hwymypffft_plan_f32* plan,
                                       const float* input,
                                       float* output,
                                       float* scratch,
                                       hwymypffft_direction dir) {
  if (!plan) return static_cast<int>(Status::kNullPointer);
  const auto cpp_dir =
      (dir == HWYMYPFFFT_FORWARD) ? Direction::kForward : Direction::kBackward;
  return static_cast<int>(plan->cpp_plan.transform_unordered(
      input, plan->cpp_plan.bind_spectrum(output), scratch, cpp_dir));
}

int hwymypffft_transform_ordered_f32(const hwymypffft_plan_f32* plan,
                                     const float* input,
                                     float* output,
                                     float* scratch,
                                     hwymypffft_direction dir) {
  if (!plan) return static_cast<int>(Status::kNullPointer);
  const auto cpp_dir =
      (dir == HWYMYPFFFT_FORWARD) ? Direction::kForward : Direction::kBackward;
  return static_cast<int>(plan->cpp_plan.transform_ordered(input, output, scratch, cpp_dir));
}

int hwymypffft_zconvolve_accumulate_f32(const hwymypffft_plan_f32* plan,
                                        const float* dft_a,
                                        const float* dft_b,
                                        float* out,
                                        float scale) {
  if (!plan) return static_cast<int>(Status::kNullPointer);
  return static_cast<int>(plan->cpp_plan.zconvolve_accumulate(
      plan->cpp_plan.bind_spectrum(dft_a),
      plan->cpp_plan.bind_spectrum(dft_b),
      plan->cpp_plan.bind_spectrum(out),
      scale));
}

hwymypffft_plan_f64* hwymypffft_new_plan_f64(size_t n, hwymypffft_transform_kind kind) {
  auto* wrapper = new (std::nothrow) hwymypffft_plan_f64();
  if (!wrapper) return nullptr;
  const auto cpp_kind =
      (kind == HWYMYPFFFT_REAL) ? TransformKind::kReal : TransformKind::kComplex;
  if (Plan<double>::try_create(n, cpp_kind, wrapper->cpp_plan) != Status::kOk) {
    delete wrapper;
    return nullptr;
  }
  return wrapper;
}

void hwymypffft_destroy_plan_f64(hwymypffft_plan_f64* plan) {
  delete plan;
}

int hwymypffft_transform_unordered_f64(const hwymypffft_plan_f64* plan,
                                       const double* input,
                                       double* output,
                                       double* scratch,
                                       hwymypffft_direction dir) {
  if (!plan) return static_cast<int>(Status::kNullPointer);
  const auto cpp_dir =
      (dir == HWYMYPFFFT_FORWARD) ? Direction::kForward : Direction::kBackward;
  return static_cast<int>(plan->cpp_plan.transform_unordered(
      input, plan->cpp_plan.bind_spectrum(output), scratch, cpp_dir));
}

int hwymypffft_transform_ordered_f64(const hwymypffft_plan_f64* plan,
                                     const double* input,
                                     double* output,
                                     double* scratch,
                                     hwymypffft_direction dir) {
  if (!plan) return static_cast<int>(Status::kNullPointer);
  const auto cpp_dir =
      (dir == HWYMYPFFFT_FORWARD) ? Direction::kForward : Direction::kBackward;
  return static_cast<int>(plan->cpp_plan.transform_ordered(input, output, scratch, cpp_dir));
}

int hwymypffft_zconvolve_accumulate_f64(const hwymypffft_plan_f64* plan,
                                        const double* dft_a,
                                        const double* dft_b,
                                        double* out,
                                        double scale) {
  if (!plan) return static_cast<int>(Status::kNullPointer);
  return static_cast<int>(plan->cpp_plan.zconvolve_accumulate(
      plan->cpp_plan.bind_spectrum(dft_a),
      plan->cpp_plan.bind_spectrum(dft_b),
      plan->cpp_plan.bind_spectrum(out),
      scale));
}

}  // extern "C"
#endif  // HWYMYPFFFT_HAS_C_API

}  // namespace hwymypffft
#endif  // HWY_ONCE
