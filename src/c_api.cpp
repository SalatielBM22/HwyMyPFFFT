// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Optional thin extern "C" ABI wrapper over hwymypffft::Plan<T>.

#include <new>

#include "hwymypffft/c_api.h"
#include "hwymypffft/plan.hpp"

struct hwymypffft_plan_f32 {
  hwymypffft::Plan<float> cpp_plan;
};

struct hwymypffft_plan_f64 {
  hwymypffft::Plan<double> cpp_plan;
};

extern "C" {

hwymypffft_plan_f32* hwymypffft_new_plan_f32(size_t n, hwymypffft_transform_kind kind) {
  auto* wrapper = new (std::nothrow) hwymypffft_plan_f32();
  if (!wrapper) return nullptr;
  const auto cpp_kind = (kind == HWYMYPFFFT_REAL) ? hwymypffft::TransformKind::kReal
                                                  : hwymypffft::TransformKind::kComplex;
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
  const auto cpp_dir = (dir == HWYMYPFFFT_FORWARD) ? hwymypffft::Direction::kForward
                                                   : hwymypffft::Direction::kBackward;
  return static_cast<int>(plan->cpp_plan.transform_unordered(
      input, plan->cpp_plan.bind_spectrum(output), scratch, cpp_dir));
}

int hwymypffft_transform_ordered_f32(const hwymypffft_plan_f32* plan,
                                     const float* input,
                                     float* output,
                                     float* scratch,
                                     hwymypffft_direction dir) {
  if (!plan) return static_cast<int>(hwymypffft::Status::kNullPointer);
  const auto cpp_dir = (dir == HWYMYPFFFT_FORWARD) ? hwymypffft::Direction::kForward
                                                   : hwymypffft::Direction::kBackward;
  return static_cast<int>(plan->cpp_plan.transform_ordered(input, output, scratch, cpp_dir));
}

int hwymypffft_zconvolve_accumulate_f32(const hwymypffft_plan_f32* plan,
                                        const float* dft_a,
                                        const float* dft_b,
                                        float* out,
                                        float scale) {
  if (!plan) return static_cast<int>(hwymypffft::Status::kNullPointer);
  return static_cast<int>(plan->cpp_plan.zconvolve_accumulate(
      plan->cpp_plan.bind_spectrum(dft_a),
      plan->cpp_plan.bind_spectrum(dft_b),
      plan->cpp_plan.bind_spectrum(out),
      scale));
}

hwymypffft_plan_f64* hwymypffft_new_plan_f64(size_t n, hwymypffft_transform_kind kind) {
  auto* wrapper = new (std::nothrow) hwymypffft_plan_f64();
  if (!wrapper) return nullptr;
  const auto cpp_kind = (kind == HWYMYPFFFT_REAL) ? hwymypffft::TransformKind::kReal
                                                  : hwymypffft::TransformKind::kComplex;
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
  const auto cpp_dir = (dir == HWYMYPFFFT_FORWARD) ? hwymypffft::Direction::kForward
                                                   : hwymypffft::Direction::kBackward;
  return static_cast<int>(plan->cpp_plan.transform_unordered(
      input, plan->cpp_plan.bind_spectrum(output), scratch, cpp_dir));
}

int hwymypffft_transform_ordered_f64(const hwymypffft_plan_f64* plan,
                                     const double* input,
                                     double* output,
                                     double* scratch,
                                     hwymypffft_direction dir) {
  if (!plan) return static_cast<int>(hwymypffft::Status::kNullPointer);
  const auto cpp_dir = (dir == HWYMYPFFFT_FORWARD) ? hwymypffft::Direction::kForward
                                                   : hwymypffft::Direction::kBackward;
  return static_cast<int>(plan->cpp_plan.transform_ordered(input, output, scratch, cpp_dir));
}

int hwymypffft_zconvolve_accumulate_f64(const hwymypffft_plan_f64* plan,
                                        const double* dft_a,
                                        const double* dft_b,
                                        double* out,
                                        double scale) {
  if (!plan) return static_cast<int>(hwymypffft::Status::kNullPointer);
  return static_cast<int>(plan->cpp_plan.zconvolve_accumulate(
      plan->cpp_plan.bind_spectrum(dft_a),
      plan->cpp_plan.bind_spectrum(dft_b),
      plan->cpp_plan.bind_spectrum(out),
      scale));
}

}  // extern "C"
