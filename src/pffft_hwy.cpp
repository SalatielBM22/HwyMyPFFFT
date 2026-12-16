// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Translation unit orchestrating Google Highway dynamic/static dispatch.

#include <algorithm>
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

#if HWY_ONCE
namespace hwymypffft {
namespace {

HWY_EXPORT(QueryTargetName);
HWY_EXPORT_T(QueryActiveLanesF32, QueryActiveLanes<float>);
HWY_EXPORT_T(QueryActiveLanesF64, QueryActiveLanes<double>);
HWY_EXPORT_T(QueryCapped4LanesF32, QueryCapped4Lanes<float>);
HWY_EXPORT_T(QueryCapped4LanesF64, QueryCapped4Lanes<double>);

HWY_EXPORT_T(ZConvolveAccScalableF32, ZConvolveAccumulateScalable<float>);
HWY_EXPORT_T(ZConvolveAccCapped4F32, ZConvolveAccumulateCapped4<float>);
HWY_EXPORT_T(ZConvolveAccScalableF64, ZConvolveAccumulateScalable<double>);
HWY_EXPORT_T(ZConvolveAccCapped4F64, ZConvolveAccumulateCapped4<double>);

HWY_EXPORT_T(ZConvolveNoAccuScalableF32, ZConvolveNoAccuScalable<float>);
HWY_EXPORT_T(ZConvolveNoAccuCapped4F32, ZConvolveNoAccuCapped4<float>);
HWY_EXPORT_T(ZConvolveNoAccuScalableF64, ZConvolveNoAccuScalable<double>);
HWY_EXPORT_T(ZConvolveNoAccuCapped4F64, ZConvolveNoAccuCapped4<double>);

HWY_EXPORT_T(TransformScalableF32, TransformScalable<float>);
HWY_EXPORT_T(TransformCapped4F32, TransformCapped4<float>);
HWY_EXPORT_T(TransformScalableF64, TransformScalable<double>);
HWY_EXPORT_T(TransformCapped4F64, TransformCapped4<double>);

HWY_EXPORT_T(ReorderScalableF32, ReorderScalable<float>);
HWY_EXPORT_T(ReorderCapped4F32, ReorderCapped4<float>);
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

}  // namespace

template <typename T>
struct Plan<T>::Impl {
  std::size_t n = 0;
  TransformKind kind = TransformKind::kReal;
  std::size_t lanes = 4;
  std::size_t ncvec = 0;
  std::size_t nf = 0;
  bool use_128bit_fallback = false;
  std::size_t scratch_count = 0;
  const char* target_name = "unknown";
  int ifac[detail::kIfacMaxSize]{};
  detail::PassGeom passes[detail::kIfacMaxSize]{};
  hwy::AlignedFreeUniquePtr<T[]> e_twiddles;
  hwy::AlignedFreeUniquePtr<T[]> pass_twiddles;
  hwy::AlignedFreeUniquePtr<double[]> w_twiddles;
  hwy::AlignedFreeUniquePtr<T[]> scratch_storage;
  T* scratch_ptr = nullptr;
  hwy::AlignedFreeUniquePtr<T[]> tile_scratch;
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
  out_plan.impl_.reset();
  if (!is_valid_transform_size(n, kind)) {
    return Status::kInvalidSize;
  }

  const std::size_t native_lanes = active_scalable_lanes<T>();
  // PFFFT's 2D W-way decomposition requires dk = Ncvec / W >= 1 integer:
  //   Real:    N % (2 * W * W) == 0
  //   Complex: N % (W * W) == 0
  // On wide SIMD targets (W > 4: AVX2 f32, AVX-512, SVE), sizes that do not
  // divide 2*W^2 / W^2 fall back automatically to CappedTag<T, 4> (128-bit).
  const std::size_t req_native_mult =
      (kind == TransformKind::kReal) ? (2u * native_lanes * native_lanes)
                                     : (native_lanes * native_lanes);
  const bool fallback_128 = (native_lanes > 4u) && ((n % req_native_mult) != 0u);
  const std::size_t effective_lanes =
      fallback_128 ? active_capped4_lanes<T>() : native_lanes;

  auto impl = std::unique_ptr<Impl>(new (std::nothrow) Impl());
  if (!impl) {
    return Status::kAllocationFailed;
  }

  impl->n = n;
  impl->kind = kind;
  impl->lanes = effective_lanes;
  impl->use_128bit_fallback = fallback_128;
  impl->ncvec = ((kind == TransformKind::kReal) ? (n / 2u) : n) / effective_lanes;
  impl->scratch_count = scalars_per_transform<T>(n, kind);
  impl->target_name = HWY_DYNAMIC_DISPATCH(QueryTargetName)();

  const std::size_t n_sub = n / effective_lanes;
  const std::size_t e_count =
      (effective_lanes > 1u) ? (2u * impl->ncvec * (effective_lanes - 1u)) : 1u;
  const std::size_t tw_count = 2u * impl->ncvec + 4u;
  const std::size_t w_tw_count = 4u * effective_lanes;
  const std::size_t tile_count = 2u * effective_lanes * effective_lanes + 2u * effective_lanes;

  const std::size_t scratch_bytes = impl->scratch_count * sizeof(T);
  const std::size_t color_elems = (scratch_bytes >= 4096u) ? (k4KColorBytes / sizeof(T)) : 0u;

  impl->e_twiddles = hwy::AllocateAligned<T>(e_count);
  impl->pass_twiddles = hwy::AllocateAligned<T>(tw_count);
  impl->w_twiddles = hwy::AllocateAligned<double>(w_tw_count);
  impl->scratch_storage = hwy::AllocateAligned<T>(impl->scratch_count + color_elems);
  impl->tile_scratch = hwy::AllocateAligned<T>(tile_count);
  if (!impl->e_twiddles || !impl->pass_twiddles || !impl->w_twiddles ||
      !impl->scratch_storage || !impl->tile_scratch) {
    return Status::kAllocationFailed;
  }
  impl->scratch_ptr = impl->scratch_storage.get() + color_elems;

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
  T* active_scratch = (scratch != nullptr) ? scratch : impl_->scratch_ptr;
  if (active_scratch == output.data || active_scratch == input) {
    active_scratch = impl_->scratch_ptr;
  }

  if constexpr (std::is_same_v<T, float>) {
    if (impl_->use_128bit_fallback) {
      return HWY_DYNAMIC_DISPATCH_T(TransformCapped4F32)(
          input, output.data, active_scratch, impl_->e_twiddles.get(),
          impl_->pass_twiddles.get(), impl_->w_twiddles.get(), impl_->tile_scratch.get(),
          impl_->n, impl_->ncvec, impl_->nf, impl_->passes, impl_->kind, dir, false);
    }
    return HWY_DYNAMIC_DISPATCH_T(TransformScalableF32)(
        input, output.data, active_scratch, impl_->e_twiddles.get(),
        impl_->pass_twiddles.get(), impl_->w_twiddles.get(), impl_->tile_scratch.get(),
        impl_->n, impl_->ncvec, impl_->nf, impl_->passes, impl_->kind, dir, false);
  } else {
    if (impl_->use_128bit_fallback) {
      return HWY_DYNAMIC_DISPATCH_T(TransformCapped4F64)(
          input, output.data, active_scratch, impl_->e_twiddles.get(),
          impl_->pass_twiddles.get(), impl_->w_twiddles.get(), impl_->tile_scratch.get(),
          impl_->n, impl_->ncvec, impl_->nf, impl_->passes, impl_->kind, dir, false);
    }
    return HWY_DYNAMIC_DISPATCH_T(TransformScalableF64)(
        input, output.data, active_scratch, impl_->e_twiddles.get(),
        impl_->pass_twiddles.get(), impl_->w_twiddles.get(), impl_->tile_scratch.get(),
        impl_->n, impl_->ncvec, impl_->nf, impl_->passes, impl_->kind, dir, false);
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
  T* active_scratch = (scratch != nullptr) ? scratch : impl_->scratch_ptr;
  if (active_scratch == output || active_scratch == input) {
    active_scratch = impl_->scratch_ptr;
  }

  if constexpr (std::is_same_v<T, float>) {
    if (impl_->use_128bit_fallback) {
      return HWY_DYNAMIC_DISPATCH_T(TransformCapped4F32)(
          input, output, active_scratch, impl_->e_twiddles.get(),
          impl_->pass_twiddles.get(), impl_->w_twiddles.get(), impl_->tile_scratch.get(),
          impl_->n, impl_->ncvec, impl_->nf, impl_->passes, impl_->kind, dir, true);
    }
    return HWY_DYNAMIC_DISPATCH_T(TransformScalableF32)(
        input, output, active_scratch, impl_->e_twiddles.get(),
        impl_->pass_twiddles.get(), impl_->w_twiddles.get(), impl_->tile_scratch.get(),
        impl_->n, impl_->ncvec, impl_->nf, impl_->passes, impl_->kind, dir, true);
  } else {
    if (impl_->use_128bit_fallback) {
      return HWY_DYNAMIC_DISPATCH_T(TransformCapped4F64)(
          input, output, active_scratch, impl_->e_twiddles.get(),
          impl_->pass_twiddles.get(), impl_->w_twiddles.get(), impl_->tile_scratch.get(),
          impl_->n, impl_->ncvec, impl_->nf, impl_->passes, impl_->kind, dir, true);
    }
    return HWY_DYNAMIC_DISPATCH_T(TransformScalableF64)(
        input, output, active_scratch, impl_->e_twiddles.get(),
        impl_->pass_twiddles.get(), impl_->w_twiddles.get(), impl_->tile_scratch.get(),
        impl_->n, impl_->ncvec, impl_->nf, impl_->passes, impl_->kind, dir, true);
  }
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
  const bool in_place = (input.data == output);
  T* dst = in_place ? impl_->scratch_ptr : output;

  Status st = Status::kOk;
  if constexpr (std::is_same_v<T, float>) {
    if (impl_->use_128bit_fallback) {
      st = HWY_DYNAMIC_DISPATCH_T(ReorderCapped4F32)(input.data, dst, impl_->n, impl_->kind, dir);
    } else {
      st = HWY_DYNAMIC_DISPATCH_T(ReorderScalableF32)(input.data, dst, impl_->n, impl_->kind, dir);
    }
  } else {
    if (impl_->use_128bit_fallback) {
      st = HWY_DYNAMIC_DISPATCH_T(ReorderCapped4F64)(input.data, dst, impl_->n, impl_->kind, dir);
    } else {
      st = HWY_DYNAMIC_DISPATCH_T(ReorderScalableF64)(input.data, dst, impl_->n, impl_->kind, dir);
    }
  }

  if (st == Status::kOk && in_place) {
    std::memcpy(output, dst, impl_->scratch_count * sizeof(T));
  }
  return st;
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
  const std::size_t total_scalars = impl_->scratch_count;

  if constexpr (std::is_same_v<T, float>) {
    if (impl_->use_128bit_fallback) {
      HWY_DYNAMIC_DISPATCH_T(ZConvolveAccCapped4F32)(
          dft_a.data, dft_b.data, out.data, total_scalars, impl_->kind, scale);
    } else {
      HWY_DYNAMIC_DISPATCH_T(ZConvolveAccScalableF32)(
          dft_a.data, dft_b.data, out.data, total_scalars, impl_->kind, scale);
    }
  } else {
    if (impl_->use_128bit_fallback) {
      HWY_DYNAMIC_DISPATCH_T(ZConvolveAccCapped4F64)(
          dft_a.data, dft_b.data, out.data, total_scalars, impl_->kind, scale);
    } else {
      HWY_DYNAMIC_DISPATCH_T(ZConvolveAccScalableF64)(
          dft_a.data, dft_b.data, out.data, total_scalars, impl_->kind, scale);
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
  const std::size_t total_scalars = impl_->scratch_count;

  if constexpr (std::is_same_v<T, float>) {
    if (impl_->use_128bit_fallback) {
      HWY_DYNAMIC_DISPATCH_T(ZConvolveNoAccuCapped4F32)(
          dft_a.data, dft_b.data, out.data, total_scalars, impl_->kind, scale);
    } else {
      HWY_DYNAMIC_DISPATCH_T(ZConvolveNoAccuScalableF32)(
          dft_a.data, dft_b.data, out.data, total_scalars, impl_->kind, scale);
    }
  } else {
    if (impl_->use_128bit_fallback) {
      HWY_DYNAMIC_DISPATCH_T(ZConvolveNoAccuCapped4F64)(
          dft_a.data, dft_b.data, out.data, total_scalars, impl_->kind, scale);
    } else {
      HWY_DYNAMIC_DISPATCH_T(ZConvolveNoAccuScalableF64)(
          dft_a.data, dft_b.data, out.data, total_scalars, impl_->kind, scale);
    }
  }
  return Status::kOk;
}

template class Plan<float>;
template class Plan<double>;

}  // namespace hwymypffft
#endif  // HWY_ONCE
