// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Forward and backward through the installed C++ API gives N times the input.

#include <cmath>
#include <cstdio>
#include <vector>

#include "hwymypffft/hwymypffft.hpp"

int main() {
  constexpr std::size_t n = 256;
  hwymypffft::Plan<float> plan;
  if (hwymypffft::Plan<float>::try_create(n, hwymypffft::TransformKind::kReal, plan) !=
      hwymypffft::Status::kOk) {
    return 1;
  }
  std::vector<float> in(n), spectrum(n), out(n);
  for (std::size_t i = 0; i < n; ++i) in[i] = static_cast<float>(i % 7) - 3.0f;
  if (plan.transform_ordered(in.data(), spectrum.data(), nullptr,
                             hwymypffft::Direction::kForward) != hwymypffft::Status::kOk ||
      plan.transform_ordered(spectrum.data(), out.data(), nullptr,
                             hwymypffft::Direction::kBackward) != hwymypffft::Status::kOk) {
    return 3;
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (std::fabs(out[i] / static_cast<float>(n) - in[i]) > 1e-4f) return 2;
  }
  std::printf("cpp ok target=%s\n", plan.active_target_name());
  return 0;
}
