// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Optional thin extern "C" ABI wrapper over hwymypffft::Plan<T>.

#include <cstring>
#include <new>
#include <type_traits>

#include "hwymypffft/bluestein.hpp"
#include "hwymypffft/c_api.h"
#include "hwymypffft/plan.hpp"

struct hwymypffft_plan_f32 {
  hwymypffft::Plan<float> cpp_plan;
};

struct hwymypffft_plan_f64 {
  hwymypffft::Plan<double> cpp_plan;
};

struct hwymypffft_general_plan_f32 {
  hwymypffft::GeneralPlan<float> cpp_plan;
};

struct hwymypffft_general_plan_f64 {
  hwymypffft::GeneralPlan<double> cpp_plan;
};

namespace {

// A C caller can pass any integer as an enum. Reading such a value through the
// enum type is undefined in C++, so the checks look at its representation.
template <typename Enum>
long long raw_value(const Enum& value) noexcept {
  std::underlying_type_t<Enum> raw{};
  std::memcpy(&raw, &value, sizeof raw);
  return static_cast<long long>(raw);
}

bool to_kind(const hwymypffft_transform_kind& in, hwymypffft::TransformKind& out) noexcept {
  switch (raw_value(in)) {
    case HWYMYPFFFT_REAL:
      out = hwymypffft::TransformKind::kReal;
      return true;
    case HWYMYPFFFT_COMPLEX:
      out = hwymypffft::TransformKind::kComplex;
      return true;
    default:
      return false;
  }
}

bool to_direction(const hwymypffft_direction& in, hwymypffft::Direction& out) noexcept {
  switch (raw_value(in)) {
    case HWYMYPFFFT_FORWARD:
      out = hwymypffft::Direction::kForward;
      return true;
    case HWYMYPFFFT_BACKWARD:
      out = hwymypffft::Direction::kBackward;
      return true;
    default:
      return false;
  }
}

}  // namespace

extern "C" {

hwymypffft_plan_f32* hwymypffft_new_plan_f32(size_t n, hwymypffft_transform_kind kind) {
  hwymypffft::TransformKind cpp_kind{};
  if (!to_kind(kind, cpp_kind)) return nullptr;
  auto* wrapper = new (std::nothrow) hwymypffft_plan_f32();
  if (!wrapper) return nullptr;
  if (hwymypffft::Plan<float>::try_create(n, cpp_kind, wrapper->cpp_plan) !=
      hwymypffft::Status::kOk) {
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
  if (!plan) return static_cast<int>(hwymypffft::Status::kNullPointer);
  hwymypffft::Direction cpp_dir{};
  if (!to_direction(dir, cpp_dir)) {
    return static_cast<int>(hwymypffft::Status::kInvalidArgument);
  }
  return static_cast<int>(plan->cpp_plan.transform_unordered(
      input, plan->cpp_plan.bind_spectrum(output), scratch, cpp_dir));
}

int hwymypffft_transform_ordered_f32(const hwymypffft_plan_f32* plan,
                                     const float* input,
                                     float* output,
                                     float* scratch,
                                     hwymypffft_direction dir) {
  if (!plan) return static_cast<int>(hwymypffft::Status::kNullPointer);
  hwymypffft::Direction cpp_dir{};
  if (!to_direction(dir, cpp_dir)) {
    return static_cast<int>(hwymypffft::Status::kInvalidArgument);
  }
  return static_cast<int>(plan->cpp_plan.transform_ordered(input, output, scratch, cpp_dir));
}

int hwymypffft_zconvolve_accumulate_f32(const hwymypffft_plan_f32* plan,
                                        const float* dft_a,
                                        const float* dft_b,
                                        float* out,
                                        float scale) {
  if (!plan) return static_cast<int>(hwymypffft::Status::kNullPointer);
  const hwymypffft::SpectrumLayoutTag tag = plan->cpp_plan.spectrum_layout();
  return static_cast<int>(plan->cpp_plan.zconvolve_accumulate(
      {dft_a, tag}, {dft_b, tag}, {out, tag}, scale));
}

int hwymypffft_zconvolve_no_accu_f32(const hwymypffft_plan_f32* plan,
                                     const float* dft_a,
                                     const float* dft_b,
                                     float* out,
                                     float scale) {
  if (!plan) return static_cast<int>(hwymypffft::Status::kNullPointer);
  const hwymypffft::SpectrumLayoutTag tag = plan->cpp_plan.spectrum_layout();
  return static_cast<int>(plan->cpp_plan.zconvolve_no_accu(
      {dft_a, tag}, {dft_b, tag}, {out, tag}, scale));
}

int hwymypffft_reorder_f32(const hwymypffft_plan_f32* plan,
                           const float* input,
                           float* output,
                           hwymypffft_direction dir) {
  if (!plan) return static_cast<int>(hwymypffft::Status::kNullPointer);
  hwymypffft::Direction cpp_dir{};
  if (!to_direction(dir, cpp_dir)) {
    return static_cast<int>(hwymypffft::Status::kInvalidArgument);
  }
  return static_cast<int>(
      plan->cpp_plan.reorder(plan->cpp_plan.bind_spectrum(input), output, cpp_dir));
}

hwymypffft_plan_f64* hwymypffft_new_plan_f64(size_t n, hwymypffft_transform_kind kind) {
  hwymypffft::TransformKind cpp_kind{};
  if (!to_kind(kind, cpp_kind)) return nullptr;
  auto* wrapper = new (std::nothrow) hwymypffft_plan_f64();
  if (!wrapper) return nullptr;
  if (hwymypffft::Plan<double>::try_create(n, cpp_kind, wrapper->cpp_plan) !=
      hwymypffft::Status::kOk) {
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
  if (!plan) return static_cast<int>(hwymypffft::Status::kNullPointer);
  hwymypffft::Direction cpp_dir{};
  if (!to_direction(dir, cpp_dir)) {
    return static_cast<int>(hwymypffft::Status::kInvalidArgument);
  }
  return static_cast<int>(plan->cpp_plan.transform_unordered(
      input, plan->cpp_plan.bind_spectrum(output), scratch, cpp_dir));
}

int hwymypffft_transform_ordered_f64(const hwymypffft_plan_f64* plan,
                                     const double* input,
                                     double* output,
                                     double* scratch,
                                     hwymypffft_direction dir) {
  if (!plan) return static_cast<int>(hwymypffft::Status::kNullPointer);
  hwymypffft::Direction cpp_dir{};
  if (!to_direction(dir, cpp_dir)) {
    return static_cast<int>(hwymypffft::Status::kInvalidArgument);
  }
  return static_cast<int>(plan->cpp_plan.transform_ordered(input, output, scratch, cpp_dir));
}

int hwymypffft_zconvolve_accumulate_f64(const hwymypffft_plan_f64* plan,
                                        const double* dft_a,
                                        const double* dft_b,
                                        double* out,
                                        double scale) {
  if (!plan) return static_cast<int>(hwymypffft::Status::kNullPointer);
  const hwymypffft::SpectrumLayoutTag tag = plan->cpp_plan.spectrum_layout();
  return static_cast<int>(plan->cpp_plan.zconvolve_accumulate(
      {dft_a, tag}, {dft_b, tag}, {out, tag}, scale));
}

int hwymypffft_zconvolve_no_accu_f64(const hwymypffft_plan_f64* plan,
                                     const double* dft_a,
                                     const double* dft_b,
                                     double* out,
                                     double scale) {
  if (!plan) return static_cast<int>(hwymypffft::Status::kNullPointer);
  const hwymypffft::SpectrumLayoutTag tag = plan->cpp_plan.spectrum_layout();
  return static_cast<int>(plan->cpp_plan.zconvolve_no_accu(
      {dft_a, tag}, {dft_b, tag}, {out, tag}, scale));
}

int hwymypffft_reorder_f64(const hwymypffft_plan_f64* plan,
                           const double* input,
                           double* output,
                           hwymypffft_direction dir) {
  if (!plan) return static_cast<int>(hwymypffft::Status::kNullPointer);
  hwymypffft::Direction cpp_dir{};
  if (!to_direction(dir, cpp_dir)) {
    return static_cast<int>(hwymypffft::Status::kInvalidArgument);
  }
  return static_cast<int>(
      plan->cpp_plan.reorder(plan->cpp_plan.bind_spectrum(input), output, cpp_dir));
}

size_t hwymypffft_next_valid_size(size_t min_n, hwymypffft_transform_kind kind) {
  hwymypffft::TransformKind cpp_kind{};
  if (!to_kind(kind, cpp_kind)) return 0u;
  return hwymypffft::next_valid_transform_size(min_n, cpp_kind);
}

hwymypffft_general_plan_f32* hwymypffft_new_general_plan_f32(size_t n,
                                                             hwymypffft_transform_kind kind) {
  hwymypffft::TransformKind cpp_kind{};
  if (!to_kind(kind, cpp_kind)) return nullptr;
  auto* wrapper = new (std::nothrow) hwymypffft_general_plan_f32();
  if (!wrapper) return nullptr;
  if (hwymypffft::GeneralPlan<float>::try_create(n, cpp_kind, wrapper->cpp_plan) !=
      hwymypffft::Status::kOk) {
    delete wrapper;
    return nullptr;
  }
  return wrapper;
}

void hwymypffft_destroy_general_plan_f32(hwymypffft_general_plan_f32* plan) {
  delete plan;
}

size_t hwymypffft_general_scratch_elements_f32(const hwymypffft_general_plan_f32* plan) {
  return plan ? plan->cpp_plan.scratch_elements() : 0u;
}

int hwymypffft_general_transform_f32(const hwymypffft_general_plan_f32* plan,
                                     const float* input,
                                     float* output,
                                     float* scratch,
                                     hwymypffft_direction dir) {
  if (!plan) return static_cast<int>(hwymypffft::Status::kNullPointer);
  hwymypffft::Direction cpp_dir{};
  if (!to_direction(dir, cpp_dir)) {
    return static_cast<int>(hwymypffft::Status::kInvalidArgument);
  }
  return static_cast<int>(plan->cpp_plan.transform(input, output, scratch, cpp_dir));
}

hwymypffft_general_plan_f64* hwymypffft_new_general_plan_f64(size_t n,
                                                             hwymypffft_transform_kind kind) {
  hwymypffft::TransformKind cpp_kind{};
  if (!to_kind(kind, cpp_kind)) return nullptr;
  auto* wrapper = new (std::nothrow) hwymypffft_general_plan_f64();
  if (!wrapper) return nullptr;
  if (hwymypffft::GeneralPlan<double>::try_create(n, cpp_kind, wrapper->cpp_plan) !=
      hwymypffft::Status::kOk) {
    delete wrapper;
    return nullptr;
  }
  return wrapper;
}

void hwymypffft_destroy_general_plan_f64(hwymypffft_general_plan_f64* plan) {
  delete plan;
}

size_t hwymypffft_general_scratch_elements_f64(const hwymypffft_general_plan_f64* plan) {
  return plan ? plan->cpp_plan.scratch_elements() : 0u;
}

int hwymypffft_general_transform_f64(const hwymypffft_general_plan_f64* plan,
                                     const double* input,
                                     double* output,
                                     double* scratch,
                                     hwymypffft_direction dir) {
  if (!plan) return static_cast<int>(hwymypffft::Status::kNullPointer);
  hwymypffft::Direction cpp_dir{};
  if (!to_direction(dir, cpp_dir)) {
    return static_cast<int>(hwymypffft::Status::kInvalidArgument);
  }
  return static_cast<int>(plan->cpp_plan.transform(input, output, scratch, cpp_dir));
}

}  // extern "C"
