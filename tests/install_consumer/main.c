/* Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
 * Licensed under BSD 3-Clause License (see LICENSE).
 *
 * The installed C API, compiled and linked from a C program. */

#include <math.h>
#include <stdio.h>

#include "hwymypffft/c_api.h"

#define N 256

int main(void) {
  static float in[N], spectrum[N], ordered[N], out[N];
  hwymypffft_plan_f32* plan = hwymypffft_new_plan_f32(N, HWYMYPFFFT_REAL);
  if (plan == NULL) return 1;
  for (int i = 0; i < N; ++i) in[i] = (float)(i % 7 - 3);
  if (hwymypffft_transform_unordered_f32(plan, in, spectrum, NULL, HWYMYPFFFT_FORWARD) != 0 ||
      hwymypffft_reorder_f32(plan, spectrum, ordered, HWYMYPFFFT_FORWARD) != 0 ||
      hwymypffft_transform_ordered_f32(plan, ordered, out, NULL, HWYMYPFFFT_BACKWARD) != 0) {
    return 2;
  }
  hwymypffft_destroy_plan_f32(plan);
  for (int i = 0; i < N; ++i) {
    if (fabsf(out[i] / N - in[i]) > 1e-4f) return 3;
  }
  printf("c ok\n");
  return 0;
}
