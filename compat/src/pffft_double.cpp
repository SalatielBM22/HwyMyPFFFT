// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Double precision half of HwyMyPFFFT::pffft: the functions pffft_double.h declares.

#include <cstdio>

#include "compat/src/api.hpp"
#include "pffft/pffft_double.h"

struct PFFFTD_Setup {
  hwymypffft::Plan<double> plan;
};

namespace compat = hwymypffft::compat;

PFFFTD_Setup* pffftd_new_setup(int N, pffft_transform_t transform) {
  return compat::new_setup<PFFFTD_Setup>(N, transform);
}

PFFFTD_Setup* pffftd_new_setup_tuned(int N, pffft_transform_t transform, const pffft_tuning_t* tuning) {
  return compat::new_setup_tuned<PFFFTD_Setup>(N, transform, tuning);
}

void pffftd_destroy_setup(PFFFTD_Setup* setup) { delete setup; }

void pffftd_default_tuning(pffft_tuning_t* tuning, size_t size) {
  compat::default_tuning(tuning, size);
}

// There is no table of CPUs here: only the target says how a setup runs.
int pffftd_cpu_describe(char* buf, int len) {
  return std::snprintf(buf, len > 0 ? static_cast<size_t>(len) : 0u,
                       "HwyMyPFFFT, Highway target %s, no CPU-specific tuning",
                       hwymypffft::dispatched_target_name());
}

void pffftd_transform(const PFFFTD_Setup* setup, const double* input, double* output, double* work,
                 pffft_direction_t direction) {
  if (setup != nullptr) compat::transform(setup->plan, input, output, work, direction, false);
}

void pffftd_transform_ordered(const PFFFTD_Setup* setup, const double* input, double* output, double* work,
                         pffft_direction_t direction) {
  if (setup != nullptr) compat::transform(setup->plan, input, output, work, direction, true);
}

void pffftd_zreorder(const PFFFTD_Setup* setup, const double* input, double* output,
                pffft_direction_t direction) {
  if (setup != nullptr) compat::reorder(setup->plan, input, output, direction);
}

void pffftd_zconvolve_accumulate(const PFFFTD_Setup* setup, const double* dft_a, const double* dft_b,
                            double* dft_ab, double scaling) {
  if (setup != nullptr) compat::zconvolve_accumulate(setup->plan, dft_a, dft_b, dft_ab, scaling);
}

void pffftd_zconvolve_scale(const PFFFTD_Setup* setup, const double* dft_a, const double* dft_b,
                       double* dft_ab, double scaling) {
  if (setup != nullptr) compat::zconvolve_scale(setup->plan, dft_a, dft_b, dft_ab, scaling);
}

void pffftd_zconvolve_no_accu(const PFFFTD_Setup* setup, const double* dft_a, const double* dft_b,
                         double* dft_ab, double scaling) {
  if (setup != nullptr) compat::zconvolve_scale(setup->plan, dft_a, dft_b, dft_ab, scaling);
}

void pffftd_zconvolve(const PFFFTD_Setup* setup, const double* dft_a, const double* dft_b, double* dft_ab) {
  if (setup != nullptr) compat::zconvolve_scale(setup->plan, dft_a, dft_b, dft_ab, double{1});
}

int pffftd_zconvert_zp(const PFFFTD_Setup* setup, const double* in, double* out, double scaling) {
  return setup != nullptr ? compat::zconvert_zp(setup->plan, in, out, scaling) : -1;
}

int pffftd_zconvolve_zp(const PFFFTD_Setup* setup, const double* dft_x, const double* dft_hzp,
                    double* dft_ab) {
  return setup != nullptr ? compat::zconvolve_zp(setup->plan, dft_x, dft_hzp, dft_ab) : -1;
}

int pffftd_simd_size(void) { return compat::kSimdSize; }

// One variant: the Highway target that setups made now run on.
const char* pffftd_simd_arch(void) { return hwymypffft::dispatched_target_name(); }

const char* pffftd_default_variant(void) { return hwymypffft::dispatched_target_name(); }

const char* pffftd_variant_name(int k) {
  return k == 1 ? hwymypffft::dispatched_target_name() : nullptr;
}

const char* pffftd_variant_in_use(const PFFFTD_Setup* setup) {
  return setup != nullptr ? setup->plan.active_target_name() : nullptr;
}

int pffftd_min_fft_size(pffft_transform_t transform) { return compat::min_fft_size(transform); }

int pffftd_is_valid_size(int N, pffft_transform_t cplx) { return compat::is_valid_size(N, cplx); }

int pffftd_nearest_transform_size(int N, pffft_transform_t cplx, int higher) {
  return compat::nearest_transform_size(N, cplx, higher);
}
