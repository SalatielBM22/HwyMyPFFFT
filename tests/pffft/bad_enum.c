// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// In C an enum holds any integer; in C++ loading one outside its range is
// undefined. So the calls with a value that names nothing are written here.

#include <stddef.h>

#include "pffft/pffft.h"

// 0, or the number of the first check that failed.
int hwymypffft_test_bad_enums(void) {
  float x[64];
  float y[64];
  for (int i = 0; i < 64; ++i) {
    x[i] = 1.0f;
    y[i] = 7.0f;
  }
  const pffft_transform_t no_kind = (pffft_transform_t)5;
  if (pffft_new_setup(64, no_kind) != NULL) return 1;
  if (pffft_is_valid_size(64, no_kind)) return 2;
  if (pffft_min_fft_size(no_kind) != 1) return 3;
  if (pffft_nearest_transform_size(64, no_kind, 1) != 0) return 4;

  PFFFT_Setup* setup = pffft_new_setup(64, PFFFT_REAL);
  if (setup == NULL) return 5;
  pffft_transform_ordered(setup, x, y, NULL, (pffft_direction_t)5);
  pffft_destroy_setup(setup);
  for (int i = 0; i < 64; ++i) {
    if (y[i] != 7.0f) return 6;
  }
  return 0;
}
