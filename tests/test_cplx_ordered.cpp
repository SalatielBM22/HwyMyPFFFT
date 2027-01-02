// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Bit-for-bit (std::memcmp == 0) proof that fused CplxFinalizeOrdered,
// CplxFinalizeSplitOrdered, and CplxPreprocessOrdered match separate
// unordered + reorder across aligned/unaligned, in-place/out-of-place,
// split/unsplit, from_pairs/!from_pairs, to_pairs/!to_pairs, f32/f64, and all
// Highway targets supported on the host.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include <hwy/targets.h>

#include "hwymypffft/plan.hpp"

namespace {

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

template <typename T>
bool check_size_bit_exact(std::size_t n) {
  using hwymypffft::Direction;
  using hwymypffft::Plan;
  using hwymypffft::Status;
  using hwymypffft::TransformKind;

  Plan<T> plan;
  if (Plan<T>::try_create(n, TransformKind::kComplex, plan) != Status::kOk) {
    std::fprintf(stderr, "FAIL: try_create N=%zu T=%zu\n", n, sizeof(T));
    return false;
  }

  const std::size_t scalars = 2u * n;
  for (std::size_t offset : {std::size_t{0}, std::size_t{1}}) {
    std::vector<T> in_raw(scalars + 3u, T{0});
    std::vector<T> ref_unord(scalars, T{0});
    std::vector<T> ref_ord(scalars, T{0});
    std::vector<T> fused_raw(scalars + 3u, T{0});
    std::vector<T> ip_raw(scalars + 3u, T{0});
    std::vector<T> scratch(plan.scratch_elements(), T{0});

    T* in = in_raw.data() + offset;
    T* fused = fused_raw.data() + offset;
    T* ip = ip_raw.data() + offset;

    SplitMix64 rng(0xC01F0001ULL + n * 17u + sizeof(T) * 7u + offset);
    for (std::size_t i = 0u; i < scalars; ++i) {
      in[i] = static_cast<T>(rng.next_signed());
    }

    // Forward: compare transform_ordered vs transform_unordered + reorder.
    if (plan.transform_unordered(in, plan.bind_spectrum(ref_unord.data()), scratch.data(),
                                 Direction::kForward) != Status::kOk ||
        plan.reorder(plan.bind_spectrum(static_cast<const T*>(ref_unord.data())), ref_ord.data(),
                     Direction::kForward) != Status::kOk ||
        plan.transform_ordered(in, fused, scratch.data(), Direction::kForward) != Status::kOk) {
      std::fprintf(stderr, "FAIL: fwd call N=%zu T=%zu\n", n, sizeof(T));
      return false;
    }
    if (std::memcmp(fused, ref_ord.data(), scalars * sizeof(T)) != 0) {
      std::fprintf(stderr, "FAIL: fwd out-of-place bit mismatch N=%zu T=%zu target=%s off=%zu\n",
                   n, sizeof(T), plan.active_target_name(), offset);
      return false;
    }

    // Forward in-place.
    std::memcpy(ip, in, scalars * sizeof(T));
    if (plan.transform_ordered(ip, ip, scratch.data(), Direction::kForward) != Status::kOk ||
        std::memcmp(ip, ref_ord.data(), scalars * sizeof(T)) != 0) {
      std::fprintf(stderr, "FAIL: fwd in-place bit mismatch N=%zu T=%zu target=%s off=%zu\n",
                   n, sizeof(T), plan.active_target_name(), offset);
      return false;
    }

    // Backward: compare transform_ordered(ref_ord) vs reorder(bwd) + transform_unordered(bwd).
    std::vector<T> bwd_unord_in(scalars, T{0});
    std::vector<T> bwd_ref(scalars, T{0});
    if (plan.reorder(plan.bind_spectrum(static_cast<const T*>(ref_ord.data())),
                     bwd_unord_in.data(), Direction::kBackward) != Status::kOk ||
        plan.transform_unordered(bwd_unord_in.data(), plan.bind_spectrum(bwd_ref.data()),
                                 scratch.data(), Direction::kBackward) != Status::kOk ||
        plan.transform_ordered(ref_ord.data(), fused, scratch.data(), Direction::kBackward) !=
            Status::kOk) {
      std::fprintf(stderr, "FAIL: bwd call N=%zu T=%zu\n", n, sizeof(T));
      return false;
    }
    if (std::memcmp(fused, bwd_ref.data(), scalars * sizeof(T)) != 0) {
      std::fprintf(stderr, "FAIL: bwd out-of-place bit mismatch N=%zu T=%zu target=%s off=%zu\n",
                   n, sizeof(T), plan.active_target_name(), offset);
      return false;
    }

    // Backward in-place.
    std::memcpy(ip, ref_ord.data(), scalars * sizeof(T));
    if (plan.transform_ordered(ip, ip, scratch.data(), Direction::kBackward) != Status::kOk ||
        std::memcmp(ip, bwd_ref.data(), scalars * sizeof(T)) != 0) {
      std::fprintf(stderr, "FAIL: bwd in-place bit mismatch N=%zu T=%zu target=%s off=%zu\n",
                   n, sizeof(T), plan.active_target_name(), offset);
      return false;
    }
  }
  return true;
}

}  // namespace

int main() {
  // Covers:
  // - radix-4 first/last (from_pairs/to_pairs): 16, 64, 256, 1024, 4096
  // - radix-8 last (to_pairs + PassCplx8): 32, 128, 512, 2048, 8192, 32768, 131072 (split + L1 alias)
  // - radix-3/5/6 (!from_pairs / !to_pairs): 48, 80, 96, 160, 240, 480, 960, 1536, 4800
  // - split complex (> 512 KiB): 65536 (f64 = 1 MiB), 131072 (f32 = 1 MiB, f64 = 2 MiB)
  const std::size_t sizes[] = {
      16u,   32u,   48u,   64u,   80u,   96u,    128u,   160u,   240u,  256u,
      480u,  512u,  960u,  1024u, 1536u, 2048u,  4096u,  4800u,  8192u, 32768u,
      65536u, 131072u,
  };

  const auto targets = hwy::SupportedAndGeneratedTargets();
  for (std::int64_t target : targets) {
    hwy::SetSupportedTargetsForTest(target);
    for (std::size_t n : sizes) {
      if (!check_size_bit_exact<float>(n) || !check_size_bit_exact<double>(n)) {
        hwy::SetSupportedTargetsForTest(0);
        return 1;
      }
    }
  }
  hwy::SetSupportedTargetsForTest(0);

  std::printf("All fused complex ordered finalize/preprocess bit-exact tests PASSED (%zu targets).\n",
              targets.size());
  return 0;
}
