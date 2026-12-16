#include <chrono>
#include <cstdio>
#include <vector>

#include "hwymypffft/hwymypffft.hpp"
#include "pffft/pffft.h"

int main() {
  constexpr std::size_t kN = 1024;
  constexpr std::size_t kIters = 10000;

  hwymypffft::Plan<float> plan;
  if (hwymypffft::Plan<float>::try_create(kN, hwymypffft::TransformKind::kComplex, plan) !=
      hwymypffft::Status::kOk) {
    std::fprintf(stderr, "Failed to create HwyMyPFFFT plan\n");
    return 1;
  }

  std::vector<float> a(2u * kN, 0.5f);
  std::vector<float> b(2u * kN, 0.25f);
  std::vector<float> out(2u * kN, 0.0f);

  const auto va = plan.bind_spectrum(a.data());
  const auto vb = plan.bind_spectrum(b.data());
  const auto vout = plan.bind_spectrum(out.data());

  const auto t0 = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < kIters; ++i) {
    (void)plan.zconvolve_accumulate(va, vb, vout, 1.0f);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double ns_per_call =
      std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(kIters);

  std::printf("HwyMyPFFFT target=%s lanes=%zu N=%zu zconvolve_accumulate: %.2f ns/call\n",
              plan.active_target_name(), plan.simd_lanes(), kN, ns_per_call);
  return 0;
}
