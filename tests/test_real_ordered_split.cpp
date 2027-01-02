// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Bit-for-bit (std::memcmp == 0) proof for:
// 1. Fused RealFinalizeOrdered / RealPreprocessOrdered vs unordered + reorder
//    across aligned/unaligned, in-place/out-of-place, f32/f64, N = 32..1048576.
// 2. Composed fused real split (SplitRealDeinComposed / SplitRealInterComposed)
//    vs unsplit breadth-first passes across levels = 1, 2, 3, leaf radix 8,
//    leaf radix 4 (even l1), and fallback leaf radix 3/5/6, forward/backward,
//    ordered/unordered, in-place/out-of-place, across all Highway targets.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "src/target_policy.hpp"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "tests/test_real_ordered_split.cpp"
#include <hwy/foreach_target.h>  // IWYU pragma: keep
#include <hwy/aligned_allocator.h>
#include <hwy/highway.h>

#include "hwymypffft/plan.hpp"
#include "src/pffft_hwy-inl.hpp"

#ifndef HWYMYPFFFT_TESTS_TEST_REAL_ORDERED_SPLIT_ONCE_
#define HWYMYPFFFT_TESTS_TEST_REAL_ORDERED_SPLIT_ONCE_
namespace real_os_test {

struct SplitMix64 {
  std::uint64_t state;
  explicit SplitMix64(std::uint64_t seed) : state(seed) {}
  std::uint64_t next_u64() {
    state += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  double next_signed() {
    const double u =
        static_cast<double>(next_u64() >> 11) * (1.0 / static_cast<double>(1ULL << 53));
    return 2.0 * u - 1.0;
  }
};

struct Coverage {
  bool saw_l1 = false;
  bool saw_l2 = false;
  bool saw_l3 = false;
  bool saw_fused_r8 = false;
  bool saw_fused_r4 = false;
  bool saw_fallback = false;
};

}  // namespace real_os_test
#endif  // HWYMYPFFFT_TESTS_TEST_REAL_ORDERED_SPLIT_ONCE_

HWY_BEFORE_NAMESPACE();
namespace real_os_test {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <class D, typename T = hn::TFromD<D>>
bool check_real_split_levels(D d, std::size_t n, Coverage& cov) {
  using hwymypffft::Direction;
  using hwymypffft::TransformKind;

  const std::size_t w = hn::Lanes(d);
  if (w < 2u || (n % (2u * w * w)) != 0u) return true;
  const std::size_t ncvec = (n / 2u) / w;
  const std::size_t n_sub = n / w;

  int ifac[hwymypffft::detail::kIfacMaxSize]{};
  hwymypffft::detail::PassGeom passes[hwymypffft::detail::kIfacMaxSize]{};
  auto e_tw = hwy::AllocateAligned<T>(2u * ncvec * (w - 1u));
  auto p_tw = hwy::AllocateAligned<T>(2u * ncvec + 4u);
  auto w_tw = hwy::AllocateAligned<double>(4u * w);
  auto scratch = hwy::AllocateAligned<T>(n);
  std::memset(p_tw.get(), 0, (2u * ncvec + 4u) * sizeof(T));
  hwymypffft::detail::InitFinalizeTwiddles<T>(n, ncvec, w, e_tw.get());
  hwymypffft::detail::InitWideTwiddles(w, w_tw.get());
  if (!hwymypffft::detail::InitRealTwiddles<T>(static_cast<int>(n_sub), p_tw.get(), ifac, w)) {
    std::fprintf(stderr, "FAIL: InitRealTwiddles N=%zu w=%zu\n", n, w);
    return false;
  }
  const std::size_t nf = static_cast<std::size_t>(ifac[1]);
  hwymypffft::detail::BuildPassPlan(n_sub, ifac, false, passes);

  std::vector<T> in(n);
  SplitMix64 rng(0xB41E0001ULL + n * 13u + sizeof(T) * 5u + w);
  for (std::size_t i = 0; i < n; ++i) in[i] = static_cast<T>(rng.next_signed());

  const auto run = [&](std::size_t split_bytes, Direction dir, bool ordered, bool in_place) {
    std::vector<T> out = in_place ? in : std::vector<T>(n, T{0});
    hwymypffft::HWY_NAMESPACE::TransformInternal(
        d, in_place ? out.data() : in.data(), out.data(), scratch.get(), e_tw.get(), p_tw.get(),
        w_tw.get(), n, ncvec, nf, passes, TransformKind::kReal, dir, ordered, split_bytes);
    return out;
  };

  // Sweep thresholds that explicitly exercise levels = 1, 2, 3.
  const std::size_t total_bytes = n * sizeof(T);
  const std::size_t thresholds[] = {
      total_bytes / 2u,
      total_bytes / 8u,
      total_bytes / 32u,
      std::size_t{64},
  };

  for (const Direction dir : {Direction::kForward, Direction::kBackward}) {
    for (const bool ordered : {false, true}) {
      for (const bool in_place : {false, true}) {
        const std::vector<T> ref = run(SIZE_MAX, dir, ordered, in_place);
        for (const std::size_t thr : thresholds) {
          const std::size_t lv = hwymypffft::detail::SplitLevels(total_bytes, nf, passes, thr);
          if (lv == 0u) continue;
          if (lv == 1u) cov.saw_l1 = true;
          if (lv == 2u) cov.saw_l2 = true;
          if (lv >= 3u) cov.saw_l3 = true;
          const bool fused = hwymypffft::HWY_NAMESPACE::CanFuseRealSplit(lv, nf, passes, n_sub);
          if (fused) {
            if (passes[nf - 1u].ip == 8u) cov.saw_fused_r8 = true;
            if (passes[nf - 1u].ip == 4u) cov.saw_fused_r4 = true;
          } else {
            cov.saw_fallback = true;
          }
          const std::vector<T> got = run(thr, dir, ordered, in_place);
          if (std::memcmp(got.data(), ref.data(), total_bytes) != 0) {
            std::fprintf(
                stderr,
                "FAIL: split real mismatch N=%zu T=%zu w=%zu lv=%zu fused=%d r=%zu dir=%d ord=%d ip=%d\n",
                n, sizeof(T), w, lv, fused ? 1 : 0, passes[nf - 1u].ip, static_cast<int>(dir),
                ordered ? 1 : 0, in_place ? 1 : 0);
            return false;
          }
        }
      }
    }
  }
  return true;
}

template <typename T>
bool check_all_split_widths(Coverage& cov) {
  // Sizes covering leaf radix-4 (even powers of 2 -> 4096, 16384),
  // leaf radix-8 (odd powers of 2 -> 8192, 32768),
  // and fallback leaf radix-3/5/6 (4800, 19200, 38400, 12288, 20000).
  const std::size_t sizes[] = {
      4096u, 8192u, 12288u, 16384u, 19200u, 20000u, 32768u, 38400u, 65536u,
  };
  for (std::size_t n : sizes) {
    if (!check_real_split_levels(hn::CappedTag<T, 2>{}, n, cov) ||
        !check_real_split_levels(hn::CappedTag<T, 4>{}, n, cov) ||
        !check_real_split_levels(hn::CappedTag<T, 8>{}, n, cov) ||
        !check_real_split_levels(hwymypffft::HWY_NAMESPACE::WideTag<T>{}, n, cov)) {
      return false;
    }
  }
  return true;
}

bool CheckSplitTarget(Coverage* cov) {
#if HWY_TARGET != HWY_SCALAR
  return check_all_split_widths<float>(*cov) && check_all_split_widths<double>(*cov);
#else
  (void)cov;
  return true;
#endif
}

}  // namespace HWY_NAMESPACE
}  // namespace real_os_test
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace real_os_test {

HWY_EXPORT(CheckSplitTarget);

template <typename T>
bool check_public_real_ordered(std::size_t n) {
  using hwymypffft::Direction;
  using hwymypffft::Plan;
  using hwymypffft::Status;
  using hwymypffft::TransformKind;

  Plan<T> plan;
  if (Plan<T>::try_create(n, TransformKind::kReal, plan) != Status::kOk) {
    std::fprintf(stderr, "FAIL: try_create N=%zu T=%zu\n", n, sizeof(T));
    return false;
  }

  for (std::size_t offset : {std::size_t{0}, std::size_t{1}}) {
    std::vector<T> in_raw(n + 3u, T{0});
    std::vector<T> ref_unord(n, T{0});
    std::vector<T> ref_ord(n, T{0});
    std::vector<T> fused_raw(n + 3u, T{0});
    std::vector<T> ip_raw(n + 3u, T{0});
    std::vector<T> scratch(plan.scratch_elements(), T{0});

    T* in = in_raw.data() + offset;
    T* fused = fused_raw.data() + offset;
    T* ip = ip_raw.data() + offset;

    SplitMix64 rng(0xD00D0001ULL + n * 29u + sizeof(T) * 11u + offset);
    for (std::size_t i = 0; i < n; ++i) in[i] = static_cast<T>(rng.next_signed());

    // Forward: ordered vs unordered + reorder.
    if (plan.transform_unordered(in, plan.bind_spectrum(ref_unord.data()), scratch.data(),
                                 Direction::kForward) != Status::kOk ||
        plan.reorder(plan.bind_spectrum(static_cast<const T*>(ref_unord.data())), ref_ord.data(),
                     Direction::kForward) != Status::kOk ||
        plan.transform_ordered(in, fused, scratch.data(), Direction::kForward) != Status::kOk) {
      std::fprintf(stderr, "FAIL: fwd call N=%zu T=%zu\n", n, sizeof(T));
      return false;
    }
    if (std::memcmp(fused, ref_ord.data(), n * sizeof(T)) != 0) {
      std::fprintf(stderr, "FAIL: real fwd oop mismatch N=%zu T=%zu target=%s off=%zu\n", n,
                   sizeof(T), plan.active_target_name(), offset);
      return false;
    }
    std::memcpy(ip, in, n * sizeof(T));
    if (plan.transform_ordered(ip, ip, scratch.data(), Direction::kForward) != Status::kOk ||
        std::memcmp(ip, ref_ord.data(), n * sizeof(T)) != 0) {
      std::fprintf(stderr, "FAIL: real fwd ip mismatch N=%zu T=%zu target=%s off=%zu\n", n,
                   sizeof(T), plan.active_target_name(), offset);
      return false;
    }

    // Backward: ordered vs reorder(bwd) + unordered(bwd).
    std::vector<T> bwd_unord_in(n, T{0});
    std::vector<T> bwd_ref(n, T{0});
    if (plan.reorder(plan.bind_spectrum(static_cast<const T*>(ref_ord.data())),
                     bwd_unord_in.data(), Direction::kBackward) != Status::kOk ||
        plan.transform_unordered(bwd_unord_in.data(), plan.bind_spectrum(bwd_ref.data()),
                                 scratch.data(), Direction::kBackward) != Status::kOk ||
        plan.transform_ordered(ref_ord.data(), fused, scratch.data(), Direction::kBackward) !=
            Status::kOk) {
      std::fprintf(stderr, "FAIL: bwd call N=%zu T=%zu\n", n, sizeof(T));
      return false;
    }
    if (std::memcmp(fused, bwd_ref.data(), n * sizeof(T)) != 0) {
      std::fprintf(stderr, "FAIL: real bwd oop mismatch N=%zu T=%zu target=%s off=%zu\n", n,
                   sizeof(T), plan.active_target_name(), offset);
      return false;
    }
    std::memcpy(ip, ref_ord.data(), n * sizeof(T));
    if (plan.transform_ordered(ip, ip, scratch.data(), Direction::kBackward) != Status::kOk ||
        std::memcmp(ip, bwd_ref.data(), n * sizeof(T)) != 0) {
      std::fprintf(stderr, "FAIL: real bwd ip mismatch N=%zu T=%zu target=%s off=%zu\n", n,
                   sizeof(T), plan.active_target_name(), offset);
      return false;
    }
  }
  return true;
}

}  // namespace real_os_test

int main() {
  using namespace real_os_test;

  const std::size_t small_and_medium[] = {
      32u,   64u,   96u,   128u,  160u,  192u,  256u,  320u,  480u,  512u,
      960u,  1024u, 1536u, 2048u, 4096u, 4800u, 8192u, 16384u, 65536u,
  };
  const std::size_t large_split[] = {
      262144u, 524288u, 1048576u, 3u * 131072u, 5u * 65536u,
  };

  Coverage cov{};
  const auto targets = hwy::SupportedAndGeneratedTargets();
  for (std::int64_t target : targets) {
    hwy::SetSupportedTargetsForTest(target);
    if (!HWY_DYNAMIC_DISPATCH(CheckSplitTarget)(&cov)) {
      hwy::SetSupportedTargetsForTest(0);
      return 1;
    }
    for (std::size_t n : small_and_medium) {
      if (!check_public_real_ordered<float>(n) || !check_public_real_ordered<double>(n)) {
        hwy::SetSupportedTargetsForTest(0);
        return 1;
      }
    }
    for (std::size_t n : large_split) {
      if (!check_public_real_ordered<float>(n) || !check_public_real_ordered<double>(n)) {
        hwy::SetSupportedTargetsForTest(0);
        return 1;
      }
    }
  }
  hwy::SetSupportedTargetsForTest(0);

  // With kMaxSplitLeaves == 24 and min real SIMD radix >= 3 (3^3 = 27 > 24),
  // valid SIMD real splits reach levels 1 and 2 (<= 20 leaves).
  const bool has_simd =
      (targets.size() > 1u) || (targets.size() == 1u && targets[0] != HWY_SCALAR);
  if (has_simd && !(cov.saw_l1 && cov.saw_l2 && cov.saw_fused_r8 &&
                    cov.saw_fused_r4 && cov.saw_fallback)) {
    std::fprintf(stderr,
                 "FAIL: incomplete split coverage l1=%d l2=%d r8=%d r4=%d fb=%d\n",
                 cov.saw_l1, cov.saw_l2, cov.saw_fused_r8, cov.saw_fused_r4,
                 cov.saw_fallback);
    return 1;
  }

  std::printf(
      "All fused real ordered preprocess & composed split bit-exact tests PASSED (%zu targets).\n",
      targets.size());
  return 0;
}
#endif  // HWY_ONCE
