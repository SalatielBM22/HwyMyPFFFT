// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Which vector width a plan uses, as a rule of the size and the target's width
// alone, so that it can be tested on any host.
#pragma once

#include <cstddef>

#include "hwymypffft/plan.hpp"

namespace hwymypffft::detail {

enum class KernelWidth { kNative, kEight, kFour };

// PFFFT's W-way decomposition needs N % (2 * W * W) == 0 (real) or
// N % (W * W) == 0 (complex). A plan takes the widest tier its size allows: the
// target's own width, then eight lanes on targets wider than eight, then four.
// Targets of four lanes or fewer always run at their own width.
constexpr KernelWidth choose_kernel_width(std::size_t n, TransformKind kind,
                                          std::size_t native_lanes) noexcept {
  const std::size_t per_lane_square = (kind == TransformKind::kReal) ? 2u : 1u;
  const auto fits = [&](std::size_t lanes) { return n % (per_lane_square * lanes * lanes) == 0u; };
  // On 16-lane AVX-512 targets, real N <= 1024 (dk <= 2) runs faster in the
  // 8-lane EVEX256 in-register finalize path (32 YMMs, 0 spills) than the
  // 16-lane L1-tiled finalize and O(W^2) edge loop (measured on AMD EPYC
  // 9V74/9V45 and Intel Xeon 6973P-C).
  const bool wide_real_too_small =
      (kind == TransformKind::kReal) && (native_lanes >= 16u) &&
      (n <= 4u * native_lanes * native_lanes);
  if (native_lanes <= 4u || (fits(native_lanes) && !wide_real_too_small)) {
    return KernelWidth::kNative;
  }
  if (native_lanes > 8u && fits(8u)) return KernelWidth::kEight;
  return KernelWidth::kFour;
}

}  // namespace hwymypffft::detail
