// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// The bodies of the pffft.h functions, written once for both precisions. A
// Setup is the header's opaque struct (PFFFT_Setup or PFFFTD_Setup), which
// pffft.cpp and pffft_double.cpp define as a holder of a Plan<T>.
//
// The headers' functions return nothing where Plan<T> returns a Status: a call
// with bad arguments does nothing.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <type_traits>

#if defined(_MSC_VER)
#include <malloc.h>
#define HWYMYPFFFT_ALLOCA _alloca
#else
#define HWYMYPFFFT_ALLOCA __builtin_alloca
#endif

#include "hwymypffft/plan.hpp"
#include "pffft/pffft_types.h"

namespace hwymypffft::compat {

// What pffft_simd_size() returns. Callers derive the smallest sizes from it, 16
// complex and 32 real, so it is upstream's 4 whatever the vector width here.
inline constexpr int kSimdSize = 4;

// A C caller can pass any integer as an enum, and reading such a value through
// the enum type is undefined in C++: look at its representation.
template <typename Enum>
long long raw_value(const Enum& value) noexcept {
  std::underlying_type_t<Enum> raw{};
  std::memcpy(&raw, &value, sizeof raw);
  return static_cast<long long>(raw);
}

inline bool to_kind(const pffft_transform_t& in, TransformKind& out) noexcept {
  const long long raw = raw_value(in);
  if (raw != PFFFT_REAL && raw != PFFFT_COMPLEX) return false;
  out = raw == PFFFT_REAL ? TransformKind::kReal : TransformKind::kComplex;
  return true;
}

inline bool to_direction(const pffft_direction_t& in, Direction& out) noexcept {
  const long long raw = raw_value(in);
  if (raw != PFFFT_FORWARD && raw != PFFFT_BACKWARD) return false;
  out = raw == PFFFT_FORWARD ? Direction::kForward : Direction::kBackward;
  return true;
}

template <typename Setup>
Setup* new_setup(int n, const pffft_transform_t& transform) noexcept {
  TransformKind kind{};
  if (n <= 0 || !to_kind(transform, kind)) return nullptr;
  Setup* setup = new (std::nothrow) Setup();
  if (setup == nullptr) return nullptr;
  if (setup->plan.try_create(static_cast<std::size_t>(n), kind, setup->plan) != Status::kOk) {
    delete setup;
    return nullptr;
  }
  return setup;
}

// The thresholds of a tuning choose among upstream code paths that this port
// does not have, so only a size of 0 (not set) or a missing variant can fail.
template <typename Setup>
Setup* new_setup_tuned(int n,
                       const pffft_transform_t& transform,
                       const pffft_tuning_t* tuning) noexcept {
  if (tuning != nullptr) {
    if (tuning->size == 0) return nullptr;
    const bool has_variant =
        tuning->size >= offsetof(pffft_tuning_t, variant) + sizeof tuning->variant;
    if (has_variant && tuning->variant != 0 && tuning->variant != 1) return nullptr;
  }
  return new_setup<Setup>(n, transform);
}

// Every threshold at "never", the best variant, and no radix-6 pass.
inline void default_tuning(pffft_tuning_t* tuning, std::size_t size) noexcept {
  if (tuning == nullptr || size < sizeof tuning->size) return;
  constexpr auto kNever = static_cast<std::size_t>(-1);
  pffft_tuning_t t{};
  t.split_max_real = t.split_max_complex = kNever;
  t.prefetch_min_real = t.prefetch_min_complex = kNever;
  t.whole_lines_min_real = t.whole_lines_min_complex = kNever;
  t.split_level_sweeps_min_real = t.split_level_sweeps_min_complex = kNever;
  t.wide_rows_min_real = t.wide_rows_min_complex = kNever;
  t.wide_rows_max_real = t.wide_rows_max_complex = kNever;
  // The caller's struct may be older (shorter) or newer (longer) than this one.
  t.size = std::min(size, sizeof t);
  std::memcpy(tuning, &t, t.size);
}

// Runs a transform whose caller may have passed no work array. Above 16 KiB the
// plan then lends its own buffer to one call at a time, and pffft_transform()
// cannot report that it was taken: that call works on its own stack instead, as
// upstream does whenever work is NULL.
template <typename T, typename Fn>
void run_with_work(const Plan<T>& plan, T* work, const Fn& run) noexcept {
  if (run(work) != Status::kPlanBusy) return;
  constexpr std::size_t kAlign = 64;
  void* raw = HWYMYPFFFT_ALLOCA(plan.scratch_elements() * sizeof(T) + kAlign);
  const auto address = reinterpret_cast<std::uintptr_t>(raw);
  static_cast<void>(run(reinterpret_cast<T*>((address + kAlign - 1) & ~(kAlign - 1))));
}

template <typename T>
void transform(const Plan<T>& plan,
               const T* input,
               T* output,
               T* work,
               const pffft_direction_t& direction,
               bool ordered) noexcept {
  Direction dir{};
  if (!to_direction(direction, dir)) return;
  run_with_work(plan, work, [&](T* scratch) {
    return ordered ? plan.transform_ordered(input, output, scratch, dir)
                   : plan.transform_unordered(input, plan.bind_spectrum(output), scratch, dir);
  });
}

template <typename T>
void reorder(const Plan<T>& plan,
             const T* input,
             T* output,
             const pffft_direction_t& direction) noexcept {
  Direction dir{};
  if (!to_direction(direction, dir)) return;
  static_cast<void>(plan.reorder(plan.bind_spectrum(input), output, dir));
}

template <typename T>
void zconvolve_accumulate(const Plan<T>& plan, const T* a, const T* b, T* ab, T scale) noexcept {
  static_cast<void>(plan.zconvolve_accumulate(plan.bind_spectrum(a), plan.bind_spectrum(b),
                                              plan.bind_spectrum(ab), scale));
}

template <typename T>
void zconvolve_scale(const Plan<T>& plan, const T* a, const T* b, T* ab, T scale) noexcept {
  static_cast<void>(plan.zconvolve_no_accu(plan.bind_spectrum(a), plan.bind_spectrum(b),
                                           plan.bind_spectrum(ab), scale));
}

// The headers report these two as 0 on success, nonzero for a complex setup.
template <typename T>
int zconvert_zp(const Plan<T>& plan, const T* in, T* out, T scale) noexcept {
  return plan.zconvert_zero_phase(plan.bind_spectrum(in), plan.bind_spectrum(out), scale) ==
                 Status::kOk
             ? 0
             : 1;
}

template <typename T>
int zconvolve_zp(const Plan<T>& plan, const T* x, const T* zero_phase, T* out) noexcept {
  return plan.zconvolve_zero_phase(plan.bind_spectrum(x), plan.bind_spectrum(zero_phase),
                                   plan.bind_spectrum(out)) == Status::kOk
             ? 0
             : 1;
}

inline int min_fft_size(const pffft_transform_t& transform) noexcept {
  TransformKind kind{};
  if (!to_kind(transform, kind)) return 1;  // upstream's answer
  return (kind == TransformKind::kReal ? 2 : 1) * kSimdSize * kSimdSize;
}

inline int is_valid_size(int n, const pffft_transform_t& transform) noexcept {
  TransformKind kind{};
  return n > 0 && to_kind(transform, kind) &&
         is_valid_transform_size(static_cast<std::size_t>(n), kind);
}

// The nearest valid size at or above n (higher) or at or below it. A lower n
// than the smallest size gives that size either way. 0 when there is none:
// nothing above kMaxTransformSize is valid here, unlike upstream.
inline int nearest_transform_size(int n, const pffft_transform_t& transform, int higher) noexcept {
  TransformKind kind{};
  if (!to_kind(transform, kind)) return 0;
  constexpr int kLargest = static_cast<int>(kMaxTransformSize);
  const int step = min_fft_size(transform);
  n = std::max(n, step);
  if (n > kLargest) {
    if (higher != 0) return 0;
    n = kLargest;
  }
  // n <= 2^26 and the largest size is itself a multiple of step: no overflow.
  n = step * ((higher != 0 ? n + step - 1 : n) / step);
  while (n >= step && n <= kLargest) {
    if (is_valid_transform_size(static_cast<std::size_t>(n), kind)) return n;
    n += higher != 0 ? step : -step;
  }
  return 0;
}

}  // namespace hwymypffft::compat
