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
  if (native_lanes <= 4u || fits(native_lanes)) return KernelWidth::kNative;
  if (native_lanes > 8u && fits(8u)) return KernelWidth::kEight;
  return KernelWidth::kFour;
}

}  // namespace hwymypffft::detail
