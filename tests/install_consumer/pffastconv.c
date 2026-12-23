/* Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
 * Licensed under BSD 3-Clause License (see LICENSE).
 *
 * A program written for PFFASTCONV, built against the installed
 * HwyMyPFFFT::pffastconv. */

#include <math.h>
#include <stdio.h>

#include "pffft/pffastconv.h"

#define TAPS 8
#define LEN 512

int main(void) {
  float h[TAPS], x[LEN], y[LEN];
  int block = 0;
  for (int k = 0; k < TAPS; ++k) h[k] = (float)(k + 1);
  for (int i = 0; i < LEN; ++i) x[i] = (float)(i % 5 - 2);
  PFFASTCONV_Setup* setup = pffastconv_new_setup(h, TAPS, &block, 0);
  if (setup == NULL) return 1;
  const int produced = pffastconv_apply(setup, x, LEN, y, 1);
  if (produced != LEN - TAPS + 1) return 2;
  for (int i = 0; i < produced; ++i) {
    float direct = 0.0f;
    for (int k = 0; k < TAPS; ++k) direct += x[i + k] * h[TAPS - 1 - k];
    if (!(fabsf(y[i] - direct) <= 1e-3f)) return 3; /* fails on NaN */
  }
  pffastconv_destroy_setup(setup);
  printf("pffastconv ok\n");
  return 0;
}
