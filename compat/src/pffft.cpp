// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Single precision half of HwyMyPFFFT::pffft: the functions pffft.h declares.

#include <cstdio>

#include "compat/src/api.hpp"
#include "pffft/pffft.h"

struct PFFFT_Setup {
  hwymypffft::Plan<float> plan;
};

namespace compat = hwymypffft::compat;

PFFFT_Setup* pffft_new_setup(int N, pffft_transform_t transform) {
  return compat::new_setup<PFFFT_Setup>(N, transform);
}

PFFFT_Setup* pffft_new_setup_tuned(int N, pffft_transform_t transform, const pffft_tuning_t* tuning) {
  return compat::new_setup_tuned<PFFFT_Setup>(N, transform, tuning);
}

void pffft_destroy_setup(PFFFT_Setup* setup) { delete setup; }

void pffft_default_tuning(pffft_tuning_t* tuning, size_t size) {
  compat::default_tuning(tuning, size);
}

// There is no table of CPUs here: only the target says how a setup runs.
int pffft_cpu_describe(char* buf, int len) {
  return std::snprintf(buf, len > 0 ? static_cast<size_t>(len) : 0u,
                       "HwyMyPFFFT, Highway target %s, no CPU-specific tuning",
                       hwymypffft::dispatched_target_name());
}

void pffft_transform(const PFFFT_Setup* setup, const float* input, float* output, float* work,
                pffft_direction_t direction) {
  if (setup != nullptr) compat::transform(setup->plan, input, output, work, direction, false);
}

void pffft_transform_ordered(const PFFFT_Setup* setup, const float* input, float* output, float* work,
                        pffft_direction_t direction) {
  if (setup != nullptr) compat::transform(setup->plan, input, output, work, direction, true);
}

void pffft_zreorder(const PFFFT_Setup* setup, const float* input, float* output,
               pffft_direction_t direction) {
  if (setup != nullptr) compat::reorder(setup->plan, input, output, direction);
}

void pffft_zconvolve_accumulate(const PFFFT_Setup* setup, const float* dft_a, const float* dft_b,
                           float* dft_ab, float scaling) {
  if (setup != nullptr) compat::zconvolve_accumulate(setup->plan, dft_a, dft_b, dft_ab, scaling);
}

void pffft_zconvolve_scale(const PFFFT_Setup* setup, const float* dft_a, const float* dft_b,
                      float* dft_ab, float scaling) {
  if (setup != nullptr) compat::zconvolve_scale(setup->plan, dft_a, dft_b, dft_ab, scaling);
}

void pffft_zconvolve_no_accu(const PFFFT_Setup* setup, const float* dft_a, const float* dft_b,
                        float* dft_ab, float scaling) {
  if (setup != nullptr) compat::zconvolve_scale(setup->plan, dft_a, dft_b, dft_ab, scaling);
}

void pffft_zconvolve(const PFFFT_Setup* setup, const float* dft_a, const float* dft_b, float* dft_ab) {
  if (setup != nullptr) compat::zconvolve_scale(setup->plan, dft_a, dft_b, dft_ab, float{1});
}

int pffft_zconvert_zp(const PFFFT_Setup* setup, const float* in, float* out, float scaling) {
  return setup != nullptr ? compat::zconvert_zp(setup->plan, in, out, scaling) : -1;
}

int pffft_zconvolve_zp(const PFFFT_Setup* setup, const float* dft_x, const float* dft_hzp,
                   float* dft_ab) {
  return setup != nullptr ? compat::zconvolve_zp(setup->plan, dft_x, dft_hzp, dft_ab) : -1;
}

int pffft_simd_size(void) { return compat::kSimdSize; }

// One variant: the Highway target that setups made now run on.
const char* pffft_simd_arch(void) { return hwymypffft::dispatched_target_name(); }

const char* pffft_default_variant(void) { return hwymypffft::dispatched_target_name(); }

const char* pffft_variant_name(int k) {
  return k == 1 ? hwymypffft::dispatched_target_name() : nullptr;
}

const char* pffft_variant_in_use(const PFFFT_Setup* setup) {
  return setup != nullptr ? setup->plan.active_target_name() : nullptr;
}

int pffft_min_fft_size(pffft_transform_t transform) { return compat::min_fft_size(transform); }

int pffft_is_valid_size(int N, pffft_transform_t cplx) { return compat::is_valid_size(N, cplx); }

int pffft_nearest_transform_size(int N, pffft_transform_t cplx, int higher) {
  return compat::nearest_transform_size(N, cplx, higher);
}
