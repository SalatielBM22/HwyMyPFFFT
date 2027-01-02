// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Long complex transforms run block by block (cfft_split_ps of marton78/pffft
// 4d219e1). A pass with l1 == 1 leaves p independent blocks behind it, and
// the rest of the transform is each block's own DFT with the same twiddles,
// which depend only on ido and ido * l1. Running a block to its end while it
// is in cache, instead of each pass over the whole array, saves most of the
// trips to memory. The results are bit for bit those of the breadth-first
// passes, one block after another; SplitOrder says where each element is.

#if defined(HWYMYPFFFT_KERNELS_SPLIT_CPLX_INL_HPP_) == defined(HWY_TARGET_TOGGLE)
#ifdef HWYMYPFFFT_KERNELS_SPLIT_CPLX_INL_HPP_
#undef HWYMYPFFFT_KERNELS_SPLIT_CPLX_INL_HPP_
#else
#define HWYMYPFFFT_KERNELS_SPLIT_CPLX_INL_HPP_
#endif

#include <cstddef>
#include <cstdint>

#include "src/kernels/finalize_cplx-inl.hpp"
#include "src/kernels/radices_cplx-inl.hpp"
#include "src/plan_setup.hpp"

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// Passes first..nf-1 over the block of `scalars` values at src, split `levels`
// more times. They alternate between src and dst, so the result is in dst when
// their number is odd and in src when it is even. With pairs, pass `first` (radix
// 4, levels > 0) reads the block from there, interleaved, and not from src.
template <int kFsign, class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void RunComplexBlock(D d,
                                  std::size_t first,
                                  std::size_t levels,
                                  std::size_t nf,
                                  const detail::PassGeom* passes,
                                  T* src,
                                  T* dst,
                                  std::size_t scalars,
                                  const T* twiddles,
                                  const T* pairs = nullptr) noexcept {
  if (levels == 0u) {
    std::size_t l1 = 1;
    for (std::size_t k = first; k < nf; ++k) {
      RunComplexPass<kFsign>(d, passes[k], l1, src, dst, twiddles);
      l1 *= passes[k].ip;
      T* const written = dst;
      dst = src;
      src = written;
    }
    return;
  }
  const std::size_t p = passes[first].ip;
  if (pairs != nullptr) {
    const std::size_t idot = 2u * passes[first].ido;
    const T* wa = twiddles + passes[first].wa_offset;
    PassCplx4<kFsign, true>(d, idot, 1u, pairs, dst, wa, wa + idot, wa + 2u * idot);
  } else {
    RunComplexPass<kFsign>(d, passes[first], 1u, src, dst, twiddles);
  }
  const std::size_t block = scalars / p;
  for (std::size_t b = 0; b < p; ++b) {
    RunComplexBlock<kFsign>(d, first + 1u, levels - 1u, nf, passes, dst + b * block,
                            src + b * block, block, twiddles);
  }
}

template <int kFsign, class D, typename T = hn::TFromD<D>>
HWY_INLINE void RunComplexSplit(D d,
                                std::size_t levels,
                                std::size_t nf,
                                const detail::PassGeom* passes,
                                T* src,
                                T* dst,
                                std::size_t scalars,
                                const T* twiddles,
                                const T* pairs = nullptr) noexcept {
  RunComplexBlock<kFsign>(d, 0u, levels, nf, passes, src, dst, scalars, twiddles, pairs);
}

// Where the elements of a split transform lie, in their order. Element
// k = j1 + p1*(j2 + p2*(... + pL*m)) is at pair j1*M1 + ... + jL*ML + m, M
// the length of the blocks of each level.
class SplitOrder {
 public:
  HWY_INLINE SplitOrder(std::size_t levels, const detail::PassGeom* passes,
                        std::size_t count) noexcept
      : levels_(levels) {
    std::size_t length = count;
    for (std::size_t l = 0; l < levels; ++l) {
      radix_[l] = static_cast<std::uint8_t>(passes[l].ip);
      length /= passes[l].ip;
      block_[l] = length;
      digit_[l] = 0;
    }
  }

  // The position of element k on the k-th call.
  HWY_INLINE std::size_t NextPosition() noexcept {
    const std::size_t here = pos_;
    std::size_t l = 0;
    for (; l < levels_; ++l) {
      pos_ += block_[l];
      if (++digit_[l] < radix_[l]) break;
      pos_ -= radix_[l] * block_[l];
      digit_[l] = 0;
    }
    if (l == levels_) ++pos_;
    return here;
  }

  // Advances the element-within-block offset after a full cycle of leaf groups.
  HWY_INLINE void Advance(std::size_t delta) noexcept { pos_ += delta; }

 private:
  std::size_t levels_;
  std::size_t pos_ = 0;
  std::size_t block_[detail::kIfacMaxSize];
  // A radix is at most 8, so a byte holds it and its digit. The cursor is
  // passed by value.
  std::uint8_t radix_[detail::kIfacMaxSize];
  std::uint8_t digit_[detail::kIfacMaxSize];
};

// A CplxFinalize source over the blocks a split forward transform left. It
// takes the pairs in order, so the cursor does not need to be told which.
template <typename T>
struct PairsOfBlocks {
  const T* blocks;
  std::size_t lanes;
  SplitOrder order;
  HWY_INLINE const T* Pair(std::size_t) noexcept {
    return blocks + 2u * lanes * order.NextPosition();
  }
};

template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void CplxFinalizeSplit(D d,
                                    std::size_t ncvec,
                                    PairsOfBlocks<T> source,
                                    T* HWY_RESTRICT out,
                                    const T* HWY_RESTRICT e,
                                    const double* HWY_RESTRICT w_twiddles,
                                    T* HWY_RESTRICT tile_scratch) noexcept {
  CplxFinalizeFrom<false>(d, ncvec, source, out, e, w_twiddles, tile_scratch);
}

template <class D, typename T = hn::TFromD<D>>
HWY_NOINLINE void CplxFinalizeSplitOrdered(D d,
                                           std::size_t ncvec,
                                           PairsOfBlocks<T> source,
                                           T* HWY_RESTRICT out,
                                           const T* HWY_RESTRICT e,
                                           const double* HWY_RESTRICT w_twiddles,
                                           T* HWY_RESTRICT tile_scratch) noexcept {
  CplxFinalizeFrom<true>(d, ncvec, source, out, e, w_twiddles, tile_scratch);
}

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();

#endif  // HWYMYPFFFT_KERNELS_SPLIT_CPLX_INL_HPP_
