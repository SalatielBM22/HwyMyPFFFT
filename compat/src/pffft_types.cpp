// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Copyright (c) 2020-2026 Márton Danóczy (marton78/pffft)
// Copyright (c) 2013 Julien Pommier (pommier@modartt.com)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// The helpers of pffft_types.h, and their pffftd_ names from pffft_double.h.

#include <new>

#include "pffft/pffft.h"
#include "pffft/pffft_double.h"

namespace {

// One cache line, the alignment upstream promises.
constexpr std::align_val_t kAlignment{64};

void* aligned_new(size_t bytes) noexcept {
  return ::operator new(bytes, kAlignment, std::nothrow);
}

void aligned_delete(void* p) noexcept { ::operator delete(p, kAlignment); }

// Upstream's bit trick, kept for what it gives outside the powers of two: 0 for
// 0, where std::bit_ceil gives 1.
int next_power_of_two(int n) noexcept {
  unsigned v = static_cast<unsigned>(n) - 1u;
  for (unsigned shift = 1; shift <= 16; shift *= 2) v |= v >> shift;
  return static_cast<int>(v + 1u);
}

int is_power_of_two(int n) noexcept { return n != 0 && (n & (n - 1)) == 0; }

}  // namespace

void* pffft_aligned_malloc(size_t nb_bytes) { return aligned_new(nb_bytes); }
void pffft_aligned_free(void* p) { aligned_delete(p); }
int pffft_next_power_of_two(int N) { return next_power_of_two(N); }
int pffft_is_power_of_two(int N) { return is_power_of_two(N); }

void* pffftd_aligned_malloc(size_t nb_bytes) { return aligned_new(nb_bytes); }
void pffftd_aligned_free(void* p) { aligned_delete(p); }
int pffftd_next_power_of_two(int N) { return next_power_of_two(N); }
int pffftd_is_power_of_two(int N) { return is_power_of_two(N); }
