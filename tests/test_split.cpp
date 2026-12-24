// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Long complex transforms are split into blocks. Splitting changes only the
// order of the work, so it has to give bit for bit what the breadth-first
// passes give; a small threshold forces several levels at sizes cheap to test.
// Plans are then checked against upstream at a size the real threshold splits.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "src/target_policy.hpp"  // the kernels under test must be the library's

#include <hwy/aligned_allocator.h>
#include <hwy/highway.h>

#include "hwymypffft/plan.hpp"
#include "pffft/pffft.h"
#include "pffft/pffft_double.h"
#include "src/pffft_hwy-inl.hpp"

namespace {

namespace hn = hwy::HWY_NAMESPACE;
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

template <class D, typename T = hn::TFromD<D>>
bool same_bits(D d, std::size_t n) {
  const std::size_t w = hn::Lanes(d);
  if (n % (w * w) != 0u) return true;
  const std::size_t count = 2u * n;
  const std::size_t ncvec = n / w;

  int ifac[hwymypffft::detail::kIfacMaxSize]{};
  hwymypffft::detail::PassGeom passes[hwymypffft::detail::kIfacMaxSize]{};
  auto e_tw = hwy::AllocateAligned<T>((w > 1u) ? (2u * ncvec * (w - 1u)) : 1u);
  auto p_tw = hwy::AllocateAligned<T>(2u * ncvec + 4u);
  auto w_tw = hwy::AllocateAligned<double>(4u * w);
  auto scratch = hwy::AllocateAligned<T>(count);
  std::memset(p_tw.get(), 0, (2u * ncvec + 4u) * sizeof(T));
  hwymypffft::detail::InitFinalizeTwiddles<T>(n, ncvec, w, e_tw.get());
  hwymypffft::detail::InitWideTwiddles(w, w_tw.get());
  if (!hwymypffft::detail::InitComplexTwiddles<T>(static_cast<int>(ncvec), p_tw.get(), ifac)) {
    std::printf("FAIL: no factors for N=%zu width %zu\n", n, w);
    return false;
  }
  const std::size_t nf = static_cast<std::size_t>(ifac[1]);
  hwymypffft::detail::BuildPassPlan(ncvec, ifac, true, passes);

  const std::vector<T> in = signal<T>(count);
  const auto run = [&](std::size_t split, Direction dir, bool ordered, bool in_place) {
    std::vector<T> out = in_place ? in : std::vector<T>(count);
    hwymypffft::HWY_NAMESPACE::TransformInternal(
        d, in_place ? out.data() : in.data(), out.data(), scratch.get(), e_tw.get(), p_tw.get(),
        w_tw.get(), n, ncvec, nf, passes, TransformKind::kComplex, dir, ordered, split);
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

template <typename T>
bool all_widths() {
  // Powers of two, and factors 3 and 5 so every radix takes a turn as the split.
  for (const std::size_t n : {256u, 1024u, 4096u, 8192u, 2304u, 6400u, 3840u, 16384u, 65536u}) {
    if (!same_bits(hn::CappedTag<T, 1>{}, n) || !same_bits(hn::CappedTag<T, 2>{}, n) ||
        !same_bits(hwymypffft::HWY_NAMESPACE::WideTag<T>{}, n)) {
      return false;
    }
  }
  return true;
}

// A size past the threshold, through the public API, against upstream.
template <typename T, class Setup, class NewSetup, class Transform, class Destroy>
bool matches_upstream(std::size_t n, NewSetup new_setup, Transform transform, Destroy destroy,
                      double min_snr) {
  hwymypffft::Plan<T> plan;
  if (hwymypffft::Plan<T>::try_create(n, TransformKind::kComplex, plan) !=
      hwymypffft::Status::kOk) {
    std::printf("FAIL: no plan for N=%zu\n", n);
    return false;
  }
  const std::size_t count = 2u * n;
  const std::vector<T> in = signal<T>(count);
  auto out = hwy::AllocateAligned<T>(count);
  auto ref = hwy::AllocateAligned<T>(count);
  auto aligned_in = hwy::AllocateAligned<T>(count);
  auto work = hwy::AllocateAligned<T>(count);
  std::memcpy(aligned_in.get(), in.data(), count * sizeof(T));
  Setup* setup = new_setup(static_cast<int>(n), PFFFT_COMPLEX);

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
  }
  destroy(setup);
  return ok;
}

// Which plans split: only arrays where splitting measured faster.
bool policy_holds() {
  using hwymypffft::detail::SplitThreshold;
  constexpr std::size_t kMiB = std::size_t{1} << 20;
  hwymypffft::detail::PassGeom passes[4] = {{4, 1, 16, 0}, {4, 4, 4, 0}, {4, 16, 1, 0}, {}};
  const bool ok = SplitThreshold(kMiB) == kMiB / 2 && SplitThreshold(16 * kMiB) == kMiB / 2 &&
                  SplitThreshold(16 * kMiB + 1) == kNever &&
                  // three passes split once, two never
                  hwymypffft::detail::SplitLevels(8 * kMiB, 3, passes, kMiB / 2) == 1u &&
                  hwymypffft::detail::SplitLevels(8 * kMiB, 2, passes, kMiB / 2) == 0u &&
                  hwymypffft::detail::SplitLevels(kMiB / 2, 3, passes, kMiB / 2) == 0u;
  if (!ok) std::printf("FAIL: split policy\n");
  return ok;
}

bool on_current_target() {
  // 3 * 5 * 2^14 points: about 2 MiB of floats, 4 MiB of doubles.
  constexpr std::size_t kLong = 245760;
  return matches_upstream<float, PFFFT_Setup>(kLong, pffft_new_setup, pffft_transform_ordered,
                                              pffft_destroy_setup, 120.0) &&
         matches_upstream<double, PFFFTD_Setup>(kLong, pffftd_new_setup, pffftd_transform_ordered,
                                                pffftd_destroy_setup, 280.0);
}

}  // namespace

int main() {
  if (!policy_holds() || !all_widths<float>() || !all_widths<double>()) return 1;
  const std::int64_t all_targets = hwy::SupportedTargets();
  for (std::int64_t t = all_targets; t != 0; t &= (t - 1)) {
    hwy::DisableTargets(all_targets & ~(t & -t));
    const bool ok = on_current_target();
    hwy::DisableTargets(0);
    if (!ok) return 1;
  }
  std::printf("OK: split and breadth-first transforms agree.\n");
  return 0;
}
