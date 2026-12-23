// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "hwymypffft/hwymypffft.hpp"
#include "pffft/pffft.h"

namespace {

bool check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return false;
  }
  return true;
}

template <typename T>
bool test_zconvolve_aosoa() {
  hwymypffft::Plan<T> plan;
  const auto st = hwymypffft::Plan<T>::try_create(256, hwymypffft::TransformKind::kComplex, plan);
  if (!check(st == hwymypffft::Status::kOk, "Plan<T>::try_create(256, kComplex)")) {
    return false;
  }

  const std::size_t lanes = plan.simd_lanes();
  const std::size_t total = 2u * plan.size();
  std::vector<T> a(total);
  std::vector<T> b(total);
  std::vector<T> out(total, T{1});
  std::vector<T> ref(total, T{1});

  for (std::size_t i = 0; i < total; ++i) {
    a[i] = static_cast<T>(0.25 * static_cast<double>((i % 17) - 8));
    b[i] = static_cast<T>(0.125 * static_cast<double>((i % 13) - 6));
  }

  const T scale = static_cast<T>(0.5);
  const std::size_t block_stride = 2u * lanes;
  for (std::size_t base = 0; base + block_stride <= total; base += block_stride) {
    for (std::size_t lane = 0; lane < lanes; ++lane) {
      const T ar = a[base + lane];
      const T ai = a[base + lanes + lane];
      const T br = b[base + lane];
      const T bi = b[base + lanes + lane];
      ref[base + lane] += scale * (ar * br - ai * bi);
      ref[base + lanes + lane] += scale * (ar * bi + ai * br);
    }
  }

  const auto conv_st = plan.zconvolve_accumulate(
      plan.bind_spectrum(a.data()),
      plan.bind_spectrum(b.data()),
      plan.bind_spectrum(out.data()),
      scale);
  if (!check(conv_st == hwymypffft::Status::kOk, "zconvolve_accumulate status")) {
    return false;
  }

  for (std::size_t i = 0; i < total; ++i) {
    const double diff = std::abs(static_cast<double>(out[i]) - static_cast<double>(ref[i]));
    if (!check(diff < 1e-6, "zconvolve_accumulate numerical parity")) {
      return false;
    }
  }
  return true;
}

}  // namespace

int main() {
  hwymypffft::Plan<float> invalid_plan;
  if (!check(hwymypffft::Plan<float>::try_create(17, hwymypffft::TransformKind::kReal, invalid_plan) ==
                 hwymypffft::Status::kInvalidSize,
             "reject prime size N=17")) {
    return 1;
  }

  hwymypffft::Plan<float> small_plan;
  if (!check(hwymypffft::Plan<float>::try_create(32, hwymypffft::TransformKind::kReal, small_plan) ==
                 hwymypffft::Status::kOk,
             "accept N=32 real plan")) {
    return 1;
  }
  std::printf("Active Highway target: %s (N=32 lanes=%zu, 128bit_fallback=%s)\n",
              small_plan.active_target_name(),
              small_plan.simd_lanes(),
              small_plan.uses_128bit_fallback() ? "true" : "false");

  // Verify upstream marton78/pffft oracle links cleanly
  PFFFT_Setup* upstream = pffft_new_setup(32, PFFFT_REAL);
  if (!check(upstream != nullptr, "upstream pffft_new_setup(32, PFFFT_REAL)")) {
    return 1;
  }
  pffft_destroy_setup(upstream);

  if (!test_zconvolve_aosoa<float>() || !test_zconvolve_aosoa<double>()) {
    return 1;
  }

  std::printf("All Phase 1 smoke & contract tests passed.\n");
  return 0;
}
