// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Direct port target for marton78/pffft ordered <-> unordered AoSoA permutation.

#include <cstddef>

#include "hwymypffft/error.hpp"
#include "hwymypffft/plan.hpp"
#include "src/kernels/simd_ops-inl.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <class D, typename T = hn::TFromD<D>>
HWY_INLINE Status RunReorder(D /*d*/,
                             const T* HWY_RESTRICT /*in*/,
                             T* HWY_RESTRICT /*out*/,
                             std::size_t /*n*/,
                             TransformKind /*kind*/,
                             Direction /*dir*/) noexcept {
  // Phase 2/3 port target: pffft_zreorder / pffft_real_finalize / preprocess
  // using 128-bit-block-safe Highway permutations (VLA-safe for SVE/RVV).
  return Status::kNotImplemented;
}

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();
