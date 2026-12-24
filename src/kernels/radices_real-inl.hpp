// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Based on FFTPACKv4 by Paul N. Swarztrauber (NCAR, 1985).
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Real FFT pass drivers aggregating forward (radf*) and backward (radb*) stages.

#if defined(HWYMYPFFFT_KERNELS_RADICES_REAL_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYMYPFFFT_KERNELS_RADICES_REAL_INL_HPP_
#undef HWYMYPFFFT_KERNELS_RADICES_REAL_INL_HPP_
#else
#define HWYMYPFFFT_KERNELS_RADICES_REAL_INL_HPP_
#endif

#include <cstddef>

#include "src/kernels/radices_real_bwd-inl.hpp"
#include "src/kernels/radices_real_fwd-inl.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// One forward pass over l1 groups, which may be fewer than the pass has in the
// full-length transform: a split runs it block by block.
template <class D, typename T = hn::TFromD<D>>
HWY_INLINE void RunRealForwardPass(D d,
                                   const detail::PassGeom& pass,
                                   std::size_t l1,
                                   const T* in,
                                   T* out,
                                   const T* twiddles) noexcept {
  const std::size_t ip = pass.ip;
  const std::size_t ido = pass.ido;
  const T* wa = twiddles + pass.wa_offset;

  switch (ip) {
    case 8:
      RadF8(d, l1, in, out);
      break;
    case 6:
      RadF6(d, l1, in, out);
      break;
    case 5:
      RadF5(d, ido, l1, in, out, wa, wa + ido, wa + 2u * ido, wa + 3u * ido);
      break;
    case 4:
      if constexpr (HWY_ARCH_ARM_A64) {
        if (4u * l1 * ido * hn::Lanes(d) * sizeof(T) >= kWholeLineMinBytes) {
          RadF4Lines(d, ido, l1, in, out, wa, wa + ido, wa + 2u * ido);
          break;
        }
      }
      RadF4(d, ido, l1, in, out, wa, wa + ido, wa + 2u * ido);
      break;
    case 3:
      RadF3(d, ido, l1, in, out, wa, wa + ido);
      break;
    case 2:
      RadF2(d, ido, l1, in, out, wa);
      break;
    default:
      break;
  }
}

template <class D, typename T = hn::TFromD<D>>
HWY_INLINE T* RunRealForwardPasses(D d,
                                   std::size_t nf,
                                   const detail::PassGeom* passes,
                                   const T* input_readonly,
                                   T* work1,
                                   T* work2,
                                   const T* twiddles) noexcept {
  const T* in = input_readonly;
  T* out = (in == work2) ? work1 : work2;

  for (std::size_t k = nf; k-- > 0;) {
    RunRealForwardPass(d, passes[k], passes[k].l1, in, out, twiddles);

    if (out == work2) {
      out = work1;
      in = work2;
    } else {
      out = work2;
      in = work1;
    }
  }
  return const_cast<T*>(in);
}

// One backward pass over l1 groups, which may be fewer than the pass has in the
// full-length transform: a split runs it block by block.
template <class D, typename T = hn::TFromD<D>>
HWY_INLINE void RunRealBackwardPass(D d,
                                    const detail::PassGeom& pass,
                                    std::size_t l1,
                                    const T* in,
                                    T* out,
                                    const T* twiddles) noexcept {
  const std::size_t ip = pass.ip;
  const std::size_t ido = pass.ido;
  const T* wa = twiddles + pass.wa_offset;

  switch (ip) {
    case 8:
      RadB8(d, l1, in, out);
      break;
    case 6:
      RadB6(d, l1, in, out);
      break;
    case 5:
      RadB5(d, ido, l1, in, out, wa, wa + ido, wa + 2u * ido, wa + 3u * ido);
      break;
    case 4:
      if constexpr (HWY_ARCH_ARM_A64) {
        if (4u * l1 * ido * hn::Lanes(d) * sizeof(T) >= kWholeLineMinBytes) {
          RadB4Lines(d, ido, l1, in, out, wa, wa + ido, wa + 2u * ido);
          break;
        }
      }
      RadB4(d, ido, l1, in, out, wa, wa + ido, wa + 2u * ido);
      break;
    case 3:
      RadB3(d, ido, l1, in, out, wa, wa + ido);
      break;
    case 2:
      RadB2(d, ido, l1, in, out, wa);
      break;
    default:
      break;
  }
}

template <class D, typename T = hn::TFromD<D>>
HWY_INLINE T* RunRealBackwardPasses(D d,
                                    std::size_t nf,
                                    const detail::PassGeom* passes,
                                    const T* input_readonly,
                                    T* work1,
                                    T* work2,
                                    const T* twiddles) noexcept {
  const T* in = input_readonly;
  T* out = (in == work2) ? work1 : work2;

  for (std::size_t k = 0; k < nf; ++k) {
    RunRealBackwardPass(d, passes[k], passes[k].l1, in, out, twiddles);

    if (out == work2) {
      out = work1;
      in = work2;
    } else {
      out = work2;
      in = work1;
    }
  }
  return const_cast<T*>(in);
}

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_KERNELS_RADICES_REAL_INL_HPP_
