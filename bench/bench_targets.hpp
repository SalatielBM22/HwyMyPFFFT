// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Forces one Highway target, so a single binary can be timed per ISA, and picks
// the upstream PFFFT SIMD variant of the same vector width.
#pragma once

#include <cstdint>
#include <cstring>

#include <hwy/highway.h>
#include <hwy/targets.h>

namespace bench {

// Targets this binary was compiled with and this CPU can run (bits, best first).
inline std::int64_t runnable_targets() noexcept {
  return hwy::SupportedTargets() & HWY_TARGETS;
}

// Makes `name` the only dispatchable target. False if it cannot run here.
inline bool force_target(const char* name) noexcept {
  const std::int64_t supported = hwy::SupportedTargets();
  for (std::int64_t t = runnable_targets(); t != 0; t &= (t - 1)) {
    const std::int64_t bit = t & -t;
    if (std::strcmp(hwy::TargetName(bit), name) == 0) {
      hwy::DisableTargets(supported & ~bit);
      return true;
    }
  }
  return false;
}

// pffft_tuning_t::variant for a forced target. Upstream dispatches by itself:
// x86-64 builds hold the SSE baseline (1) and an AVX2+FMA variant, which 0 (its
// default choice) takes on a CPU that runs it. Other builds have one variant.
inline int upstream_variant_for(const char* name) noexcept {
#if HWY_ARCH_X86_64
  for (const char* narrow : {"SSE2", "SSSE3", "SSE4"}) {
    if (std::strcmp(name, narrow) == 0) return 1;
  }
#else
  (void)name;
#endif
  return 0;
}

}  // namespace bench
