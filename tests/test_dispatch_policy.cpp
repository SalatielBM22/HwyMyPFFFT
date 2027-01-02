// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Which vector width and target a plan gets: the widest width its size allows,
// and on ARM64 the target that measured fastest.

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <type_traits>

#include "hwymypffft/hwymypffft.hpp"
#include "src/plan_setup.hpp"
#include "src/target_policy.hpp"
#include "src/width_policy.hpp"

namespace {

using hwymypffft::Plan;
using hwymypffft::Status;
using hwymypffft::TransformKind;
using hwymypffft::detail::choose_kernel_width;
using hwymypffft::detail::KernelWidth;

// Lanes expected for one size on a target whose own width is 16 and 8 lanes.
// Narrower targets always use their own width.
struct Case {
  std::size_t n;
  TransformKind kind;
  std::size_t on16;
  std::size_t on8;
};

constexpr TransformKind kReal = TransformKind::kReal;
constexpr TransformKind kComplex = TransformKind::kComplex;

// float: eight lanes need N % 128 (real) or N % 64 (complex), sixteen need
// N % 512 (and N > 1024 so dk >= 3, avoiding tiled finalize overhead at
// N = 512 and 1024) or N % 256 (complex).
constexpr Case kFloatCases[] = {
    {64, kReal, 4, 4},     {96, kReal, 4, 4},     {128, kReal, 8, 8},    {256, kReal, 8, 8},
    {384, kReal, 8, 8},    {512, kReal, 8, 8},    {768, kReal, 8, 8},    {1024, kReal, 8, 8},
    {1536, kReal, 16, 8},  {2048, kReal, 16, 8},  {32, kComplex, 4, 4},  {64, kComplex, 8, 8},
    {128, kComplex, 8, 8}, {256, kComplex, 16, 8},
};

// double: eight lanes need N % 128 (real) or N % 64 (complex), and every valid
// size divides for four. Its native width is at most eight, so both columns
// hold the eight-lane expectation.
constexpr Case kDoubleCases[] = {
    {64, kReal, 4, 4},     {128, kReal, 8, 8},    {192, kReal, 4, 4},    {256, kReal, 8, 8},
    {32, kComplex, 4, 4},  {64, kComplex, 8, 8},  {96, kComplex, 4, 4},
};

template <typename T, std::size_t Count>
bool check_widths(const Case (&cases)[Count], const char* type) {
  Plan<T> wide;
  if (Plan<T>::try_create(4096, kReal, wide) != Status::kOk) {
    std::fprintf(stderr, "FAIL: %s: cannot create the reference plan\n", type);
    return false;
  }
  const std::size_t native = wide.simd_lanes();  // 4096 divides for every width
  const bool is_arm64_neon =
#if HWY_ARCH_ARM_A64
      (std::strncmp(wide.active_target_name(), "NEON", 4) == 0);
#else
      false;
#endif
  bool ok = true;
  for (const Case& c : cases) {
    std::size_t want = native >= 16u ? c.on16 : (native == 8u ? c.on8 : native);
    if constexpr (std::is_same_v<T, double>) {
      if (hwymypffft::detail::UseDouble4Pair(c.n, c.kind, native, is_arm64_neon)) {
        want = 4u;
      }
    }
    Plan<T> plan;
    const bool made = Plan<T>::try_create(c.n, c.kind, plan) == Status::kOk;
    if (!made || plan.simd_lanes() != want) {
      std::fprintf(stderr, "FAIL: %s %s N=%zu on %s: %zu lanes, want %zu\n", type,
                   c.kind == kReal ? "real" : "complex", c.n, wide.active_target_name(),
                   made ? plan.simd_lanes() : 0u, want);
      ok = false;
    } else if (plan.uses_128bit_fallback() != (want < native && want == 4u)) {
      std::fprintf(stderr, "FAIL: %s N=%zu: uses_128bit_fallback() is wrong\n", type, c.n);
      ok = false;
    }
  }
  return ok;
}

// At 128 bits the SVE2 kernels took 12-14% longer than the NEON ones
// (docs/benchmarks/snapshots/2026-12-23/README.md), so the default build does not
// dispatch to SVE there.
// Builds that src/target_policy.hpp leaves alone are not held to that.
bool check_arm_target() {
#if !defined(HWYMYPFFFT_SVE_LEFT_OUT)
  return true;
#else
  Plan<float> plan;
  if (Plan<float>::try_create(4096, kReal, plan) != Status::kOk) return false;
  const char* name = plan.active_target_name();
  for (const char* sve : {"SVE", "SVE2", "SVE2_128"}) {
    if (std::strcmp(name, sve) == 0) {
      std::fprintf(stderr, "FAIL: default build dispatched to %s\n", name);
      return false;
    }
  }
  return true;
#endif
}

// The same tables against the rule itself, for every target width, so that hosts
// without AVX-512 check the eight-lane tier too.
template <std::size_t N>
bool check_rule(const Case (&cases)[N], const char* type) {
  bool ok = true;
  for (const Case& c : cases) {
    for (const std::size_t native : {std::size_t{1}, std::size_t{2}, std::size_t{4},
                                     std::size_t{8}, std::size_t{16}}) {
      const std::size_t want = native >= 16u ? c.on16 : (native == 8u ? c.on8 : native);
      const KernelWidth width = choose_kernel_width(c.n, c.kind, native);
      const std::size_t got = width == KernelWidth::kNative  ? native
                              : width == KernelWidth::kEight ? 8u
                                                             : 4u;
      if (got != want) {
        std::fprintf(stderr, "FAIL: rule for %s %s N=%zu, %zu native lanes: %zu, want %zu\n", type,
                     c.kind == kReal ? "real" : "complex", c.n, native, got, want);
        ok = false;
      }
    }
  }
  return ok;
}

}  // namespace

int main() {
  const bool floats = check_widths<float>(kFloatCases, "float");
  const bool doubles = check_widths<double>(kDoubleCases, "double");
  const bool arm = check_arm_target();
  const bool rule_floats = check_rule(kFloatCases, "float");
  const bool rule_doubles = check_rule(kDoubleCases, "double");
  if (!floats || !doubles || !arm || !rule_floats || !rule_doubles) return 1;
  Plan<float> plan;
  (void)Plan<float>::try_create(4096, kReal, plan);
  std::printf("Dispatch policy tests passed (%s, %zu float lanes).\n", plan.active_target_name(),
              plan.simd_lanes());
  return 0;
}
