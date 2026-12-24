/* Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
 * Licensed under BSD 3-Clause License (see LICENSE).
 *
 * A program written for PFFFT, built against the installed HwyMyPFFFT::pffft. */

#include <math.h>
#include <stdio.h>

#include "pffft/pffft.h"

#define N 256

int main(void) {
  float* x = (float*)pffft_aligned_malloc(N * sizeof(float));
  float* y = (float*)pffft_aligned_malloc(N * sizeof(float));
  float* z = (float*)pffft_aligned_malloc(N * sizeof(float));
  PFFFT_Setup* setup = pffft_new_setup(N, PFFFT_REAL);
  if (x == NULL || y == NULL || z == NULL || setup == NULL) return 1;
  for (int i = 0; i < N; ++i) x[i] = (float)(i % 7 - 3);
  pffft_transform(setup, x, y, NULL, PFFFT_FORWARD);
  pffft_transform(setup, y, z, NULL, PFFFT_BACKWARD);
  for (int i = 0; i < N; ++i) {
    if (fabsf(z[i] / N - x[i]) > 1e-4f) return 2;
  }
  pffft_destroy_setup(setup);
  pffft_aligned_free(x);
  pffft_aligned_free(y);
  pffft_aligned_free(z);
  printf("pffft ok\n");
  return 0;
}
