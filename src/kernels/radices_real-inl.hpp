// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Direct port target for marton78/pffft real passes (radf2/3/4/5 & radb2/3/4/5).

#include <cstddef>

#include "hwymypffft/error.hpp"
#include "hwymypffft/plan.hpp"
#include "src/kernels/simd_ops-inl.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <class D, typename T = hn::TFromD<D>>
HWY_INLINE Status RunRealPasses(D /*d*/,
                                const T* HWY_RESTRICT /*in*/,
                                T* HWY_RESTRICT /*out*/,
                                T* HWY_RESTRICT /*scratch*/,
                                const T* HWY_RESTRICT /*twiddles*/,
                                std::size_t /*n*/,
                                Direction /*dir*/) noexcept {
  // Phase 2 port target: radf2 / radf3 / radf4 / radf5 and radb* from
  // marton78/pffft (src/pffft_priv_impl.h) parameterized over ScalableTag<T>.
  return Status::kNotImplemented;
}

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();
