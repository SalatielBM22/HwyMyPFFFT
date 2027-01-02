// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Long transforms are split into blocks. Splitting changes only the order of
// the work, so it has to give bit for bit what the breadth-first passes give;
// a small threshold forces several levels at sizes cheap to test. Plans are
// then checked against upstream at sizes the real threshold splits.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "src/target_policy.hpp"  // the kernels under test must be the library's

// One copy of the comparison per target, so that every vector width runs.
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "tests/test_split.cpp"
#include <hwy/foreach_target.h>  // IWYU pragma: keep
#include <hwy/aligned_allocator.h>
#include <hwy/highway.h>

#include "hwymypffft/plan.hpp"
#include "pffft/pffft.h"
#include "pffft/pffft_double.h"
#include "src/pffft_hwy-inl.hpp"

#ifndef HWYMYPFFFT_TESTS_TEST_SPLIT_ONCE_
#define HWYMYPFFFT_TESTS_TEST_SPLIT_ONCE_
namespace split_test {

using hwymypffft::Direction;
using hwymypffft::TransformKind;

constexpr std::size_t kNever = SIZE_MAX;

template <typename T>
std::vector<T> signal(std::size_t count) {
  std::vector<T> x(count);
  for (std::size_t i = 0; i < count; ++i) {
    x[i] = static_cast<T>(std::sin(0.17 * static_cast<double>(i) + 0.3) +
                          0.25 * std::cos(1.9 * static_cast<double>(i)));
  }
  return x;
}

}  // namespace split_test
#endif  // HWYMYPFFFT_TESTS_TEST_SPLIT_ONCE_

HWY_BEFORE_NAMESPACE();
namespace split_test {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <class D, typename T = hn::TFromD<D>>
bool same_bits(D d, std::size_t n, TransformKind kind) {
  const std::size_t w = hn::Lanes(d);
  const bool real = kind == TransformKind::kReal;
  if (n % ((real ? 2u : 1u) * w * w) != 0u) return true;
  const std::size_t count = (real ? 1u : 2u) * n;
  const std::size_t ncvec = (real ? n / 2u : n) / w;
  const std::size_t n_sub = n / w;

  int ifac[hwymypffft::detail::kIfacMaxSize]{};
  hwymypffft::detail::PassGeom passes[hwymypffft::detail::kIfacMaxSize]{};
  auto e_tw = hwy::AllocateAligned<T>((w > 1u) ? (2u * ncvec * (w - 1u)) : 1u);
  auto p_tw = hwy::AllocateAligned<T>(2u * ncvec + 4u);
  auto w_tw = hwy::AllocateAligned<double>(4u * w);
  auto scratch = hwy::AllocateAligned<T>(count);
  std::memset(p_tw.get(), 0, (2u * ncvec + 4u) * sizeof(T));
  hwymypffft::detail::InitFinalizeTwiddles<T>(n, ncvec, w, e_tw.get());
  hwymypffft::detail::InitWideTwiddles(w, w_tw.get());
  const bool factored =
      real ? hwymypffft::detail::InitRealTwiddles<T>(static_cast<int>(n_sub), p_tw.get(), ifac, w)
           : hwymypffft::detail::InitComplexTwiddles<T>(static_cast<int>(n_sub), p_tw.get(), ifac);
  if (!factored) {
    std::printf("FAIL: no factors for N=%zu width %zu\n", n, w);
    return false;
  }
  const std::size_t nf = static_cast<std::size_t>(ifac[1]);
  hwymypffft::detail::BuildPassPlan(n_sub, ifac, !real, passes);
  // Otherwise the comparison below would set unsplit against unsplit.
  if (nf >= 3u && hwymypffft::detail::SplitLevels(count * sizeof(T), nf, passes, 64u) == 0u) {
    std::printf("FAIL: N=%zu width %zu does not split\n", n, w);
    return false;
  }

  const std::vector<T> in = signal<T>(count);
  const auto run = [&](std::size_t split, Direction dir, bool ordered, bool in_place) {
    std::vector<T> out = in_place ? in : std::vector<T>(count);
    hwymypffft::HWY_NAMESPACE::TransformInternal(
        d, in_place ? out.data() : in.data(), out.data(), scratch.get(), e_tw.get(), p_tw.get(),
        w_tw.get(), n, ncvec, nf, passes, kind, dir, ordered, split);
    return out;
  };

  for (const Direction dir : {Direction::kForward, Direction::kBackward}) {
    for (const bool ordered : {false, true}) {
      for (const bool in_place : {false, true}) {
        const std::vector<T> expected = run(kNever, dir, ordered, in_place);
        for (const std::size_t split : {std::size_t{64}, std::size_t{1024}, std::size_t{16384}}) {
          const std::vector<T> got = run(split, dir, ordered, in_place);
          if (std::memcmp(got.data(), expected.data(), count * sizeof(T)) != 0) {
            std::printf("FAIL: N=%zu width %zu dir %d ordered %d in place %d threshold %zu\n", n,
                        w, static_cast<int>(dir), ordered, in_place, split);
            return false;
          }
        }
      }
    }
  }
  return true;
}

// The widest tag of the target and the narrower tiers below it. A width of one
// never splits.
template <typename T>
bool all_widths() {
  // Powers of two, and sizes with factors 3 and 5.
  for (const std::size_t n : {256u, 1024u, 4096u, 8192u, 2304u, 6400u, 3840u, 16384u, 65536u}) {
    for (const TransformKind kind : {TransformKind::kComplex, TransformKind::kReal}) {
      if (!same_bits(hn::CappedTag<T, 2>{}, n, kind) ||
          !same_bits(hn::CappedTag<T, 4>{}, n, kind) ||
          !same_bits(hn::CappedTag<T, 8>{}, n, kind) ||
          !same_bits(hwymypffft::HWY_NAMESPACE::WideTag<T>{}, n, kind)) {
        return false;
      }
    }
  }
  return true;
}

bool AllWidthsMatch() {
#if HWY_TARGET != HWY_SCALAR
  return all_widths<float>() && all_widths<double>();
#else
  return true;  // one lane never splits
#endif
}

}  // namespace HWY_NAMESPACE
}  // namespace split_test
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace split_test {

HWY_EXPORT(AllWidthsMatch);

// The other ways to call a plan give the bits of the out-of-place ordered
// transform: in place, with the plan's own work area, from buffers that are not
// vector aligned, and through the unordered layout.
template <typename T>
bool same_through_the_api(const hwymypffft::Plan<T>& plan, const std::vector<T>& in,
                          const T* expected, Direction dir) {
  const std::size_t count = in.size();
  const std::size_t bytes = count * sizeof(T);
  auto work = hwy::AllocateAligned<T>(count);
  auto buffer = hwy::AllocateAligned<T>(count + 1u);
  auto spectrum = hwy::AllocateAligned<T>(count);
  const auto check = [&](hwymypffft::Status status, const T* got, const char* what) {
    if (status == hwymypffft::Status::kOk && std::memcmp(got, expected, bytes) == 0) return true;
    std::printf("FAIL: N=%zu %s dir %d %s\n", plan.size(), plan.active_target_name(),
                static_cast<int>(dir), what);
    return false;
  };

  for (T* const own : {buffer.get(), buffer.get() + 1}) {  // aligned, then not
    std::memcpy(own, in.data(), bytes);
    if (!check(plan.transform_ordered(own, own, nullptr, dir), own, "in place")) return false;
  }

  // The same transform through the unordered layout, in place.
  const hwymypffft::SpectrumLayoutTag layout = plan.spectrum_layout();
  T* const own = buffer.get();
  if (dir == Direction::kForward) {
    std::memcpy(own, in.data(), bytes);
    const hwymypffft::UnorderedSpectrumView<T> same{own, layout};
    if (plan.transform_unordered(own, same, work.get(), dir) != hwymypffft::Status::kOk) {
      return check(hwymypffft::Status::kPlanBusy, own, "unordered forward");
    }
    return check(plan.reorder(same, spectrum.get(), dir), spectrum.get(), "unordered forward");
  }
  // Backward: `in`, taken as an ordered spectrum, moved to the unordered layout.
  const hwymypffft::ConstUnorderedSpectrumView<T> ordered{in.data(), layout};
  if (plan.reorder(ordered, own, dir) != hwymypffft::Status::kOk) {
    return check(hwymypffft::Status::kPlanBusy, own, "reorder backward");
  }
  const hwymypffft::UnorderedSpectrumView<T> same{own, layout};
  return check(plan.transform_unordered(own, same, nullptr, dir), own, "unordered backward");
}

// A size past the threshold, through the public API, against upstream.
template <typename T, class Setup, class NewSetup, class Transform, class Destroy>
bool matches_upstream(std::size_t n, TransformKind kind, NewSetup new_setup, Transform transform,
                      Destroy destroy, double min_snr) {
  const bool real = kind == TransformKind::kReal;
  hwymypffft::Plan<T> plan;
  if (hwymypffft::Plan<T>::try_create(n, kind, plan) != hwymypffft::Status::kOk) {
    std::printf("FAIL: no plan for N=%zu\n", n);
    return false;
  }
  const std::size_t count = (real ? 1u : 2u) * n;
  const std::vector<T> in = signal<T>(count);
  auto out = hwy::AllocateAligned<T>(count);
  auto ref = hwy::AllocateAligned<T>(count);
  auto aligned_in = hwy::AllocateAligned<T>(count);
  auto work = hwy::AllocateAligned<T>(count);
  std::memcpy(aligned_in.get(), in.data(), count * sizeof(T));
  Setup* setup = new_setup(static_cast<int>(n), real ? PFFFT_REAL : PFFFT_COMPLEX);

  bool ok = true;
  for (const Direction dir : {Direction::kForward, Direction::kBackward}) {
    ok = ok && plan.transform_ordered(in.data(), out.get(), work.get(), dir) ==
                   hwymypffft::Status::kOk;
    transform(setup, aligned_in.get(), ref.get(), work.get(),
              dir == Direction::kForward ? PFFFT_FORWARD : PFFFT_BACKWARD);
    double signal_energy = 0.0, error_energy = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
      const double r = static_cast<double>(ref[i]);
      const double e = static_cast<double>(out[i]) - r;
      signal_energy += r * r;
      error_energy += e * e;
    }
    const double snr = 10.0 * std::log10(signal_energy / (error_energy + 1e-300));
    if (!(snr >= min_snr)) {
      std::printf("FAIL: N=%zu %s dir %d SNR %.1f dB\n", n, plan.active_target_name(),
                  static_cast<int>(dir), snr);
      ok = false;
    }
    ok = same_through_the_api(plan, in, out.get(), dir) && ok;
  }
  destroy(setup);
  return ok;
}

// Which plans split: only arrays where splitting measured faster.
bool policy_holds() {
  using hwymypffft::detail::SplitThreshold;
  constexpr std::size_t kMiB = std::size_t{1} << 20;
  hwymypffft::detail::PassGeom passes[4] = {{4, 1, 16, 0}, {4, 4, 4, 0}, {4, 16, 1, 0}, {}};
  hwymypffft::detail::PassGeom longer[5] = {{4, 1, 64, 0}, {4, 4, 16, 0}, {4, 16, 4, 0},
                                            {4, 64, 1, 0}, {}};
  hwymypffft::detail::PassGeom passes5[5] = {{4, 1, 256, 0}, {4, 4, 64, 0}, {4, 16, 16, 0},
                                             {4, 64, 4, 0}, {4, 256, 1, 0}};
  hwymypffft::detail::PassGeom fives[4] = {{5, 1, 125, 0}, {5, 5, 25, 0}, {5, 25, 5, 0},
                                           {5, 125, 1, 0}};
  using hwymypffft::detail::kRealSplitAboveBytes;
  const bool ok = SplitThreshold(kMiB / 2, false) == kNever &&
                  SplitThreshold(kMiB, false) == kMiB / 2 &&
                  SplitThreshold(16 * kMiB, false) == kMiB / 2 &&
                  SplitThreshold(16 * kMiB + 1, false) == kNever &&
                  SplitThreshold(kRealSplitAboveBytes, true) == kNever &&
                  SplitThreshold(kRealSplitAboveBytes + 1, true) == kMiB / 2 &&
                  SplitThreshold(16 * kMiB + 1, true) == kNever &&
                  // three passes split once, two never
                  hwymypffft::detail::SplitLevels(8 * kMiB, 3, passes, kMiB / 2) == 1u &&
                  hwymypffft::detail::SplitLevels(8 * kMiB, 2, passes, kMiB / 2) == 0u &&
                  hwymypffft::detail::SplitLevels(kMiB / 2, 3, passes, kMiB / 2) == 0u &&
                  hwymypffft::detail::SplitLevels(kMiB / 2 + 1, 3, passes, kMiB / 2) == 1u &&
                  // and again while a block is still too large, capped at kMaxSplitLeaves (24)
                  hwymypffft::detail::SplitLevels(8 * kMiB, 4, longer, kMiB / 2) == 2u &&
                  hwymypffft::detail::SplitLevels(16 * kMiB, 5, passes5, kMiB / 2) == 2u &&
                  hwymypffft::detail::SplitLevels(16 * kMiB, 4, fives, kMiB / 2) == 1u;
  if (!ok) std::printf("FAIL: split policy\n");
  return ok;
}

bool on_current_target() {
  // 3 * 5 * 2^14 complex or 2^16 real points are past every threshold without
  // being a power of two. 2^20 complex and 2^21 real points split twice or
  // more: 16 MiB of doubles, the largest that splits.
  for (const TransformKind kind : {TransformKind::kComplex, TransformKind::kReal}) {
    const bool real = kind == TransformKind::kReal;
    const std::size_t mixed = std::size_t{15} << (real ? 16 : 14);
    const std::size_t largest = std::size_t{1} << (real ? 21 : 20);
    for (const std::size_t n : {mixed, largest}) {
      if (!matches_upstream<float, PFFFT_Setup>(n, kind, pffft_new_setup, pffft_transform_ordered,
                                                pffft_destroy_setup, 120.0) ||
          !matches_upstream<double, PFFFTD_Setup>(n, kind, pffftd_new_setup,
                                                  pffftd_transform_ordered,
                                                  pffftd_destroy_setup, 290.0)) {
        return false;
      }
    }
  }
  return true;
}

}  // namespace split_test

int main() {
  using namespace split_test;
  if (!policy_holds()) return 1;
  const std::int64_t all_targets = hwy::SupportedTargets();
  for (std::int64_t t = all_targets; t != 0; t &= (t - 1)) {
    hwy::DisableTargets(all_targets & ~(t & -t));
    const bool ok = HWY_DYNAMIC_DISPATCH(AllWidthsMatch)() && on_current_target();
    hwy::DisableTargets(0);
    if (!ok) return 1;
  }
  std::printf("OK: split and breadth-first transforms agree.\n");
  return 0;
}
#endif  // HWY_ONCE
