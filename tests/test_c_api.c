/*
 * Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
 * Licensed under BSD 3-Clause License (see LICENSE).
 *
 * Error contract of the C API, compiled as C: only there can a caller hand an
 * out-of-range value to an enum parameter without undefined behaviour.
 */

#include <stddef.h>
#include <stdio.h>

#include "hwymypffft/c_api.h"

#define N 128
#define SENTINEL 123.0

enum { OK = 0, NULL_POINTER = 2, INVALID_ARGUMENT = 9, BAD_COUNT = 5 };

/* 256 and 257 would pass a check that narrowed the value to 8 bits first. */
static const int bad_values[BAD_COUNT] = {2, 7, -1, 256, 257};

static int failures = 0;

static void expect(int actual, int wanted, const char* what) {
  if (actual != wanted) {
    fprintf(stderr, "FAIL: %s: got %d, want %d\n", what, actual, wanted);
    ++failures;
  }
}

#define DEFINE_CONTRACT_TEST(T, SFX)                                                         \
  static int untouched_##SFX(const T* buffer) {                                              \
    for (int i = 0; i < N; ++i) {                                                            \
      if (buffer[i] != (T)SENTINEL) return 0;                                                \
    }                                                                                        \
    return 1;                                                                                \
  }                                                                                          \
                                                                                             \
  static void test_##SFX(void) {                                                             \
    static T in[N], out[N], spec_a[N], spec_b[N];                                            \
    const hwymypffft_direction fwd = HWYMYPFFFT_FORWARD;                                     \
    hwymypffft_plan_##SFX* p = hwymypffft_new_plan_##SFX(N, HWYMYPFFFT_REAL);                \
    hwymypffft_plan_##SFX* bad_plan;                                                         \
    for (int i = 0; i < N; ++i) {                                                            \
      in[i] = (T)1;                                                                          \
      out[i] = spec_a[i] = spec_b[i] = (T)SENTINEL;                                          \
    }                                                                                        \
    expect(p != NULL, 1, #SFX " plan creation");                                             \
    if (p == NULL) return;                                                                   \
                                                                                             \
    for (int i = 0; i < BAD_COUNT; ++i) {                                                    \
      /* With -fshort-enums the large values do not fit the enum. */                         \
      if (bad_values[i] > 255 && sizeof(hwymypffft_direction) == 1) continue;                \
      bad_plan = hwymypffft_new_plan_##SFX(N, (hwymypffft_transform_kind)bad_values[i]);     \
      expect(bad_plan == NULL, 1, #SFX " invalid kind is rejected");                         \
      hwymypffft_destroy_plan_##SFX(bad_plan);                                               \
      expect(hwymypffft_transform_ordered_##SFX(p, in, out, NULL,                            \
                                                (hwymypffft_direction)bad_values[i]),        \
             INVALID_ARGUMENT, #SFX " ordered, invalid direction");                          \
      expect(hwymypffft_transform_unordered_##SFX(p, in, out, NULL,                          \
                                                  (hwymypffft_direction)bad_values[i]),      \
             INVALID_ARGUMENT, #SFX " unordered, invalid direction");                        \
    }                                                                                        \
    expect(untouched_##SFX(out), 1, #SFX " output untouched after invalid direction");       \
                                                                                             \
    expect(hwymypffft_transform_ordered_##SFX(NULL, in, out, NULL, fwd), NULL_POINTER,       \
           #SFX " ordered, null plan");                                                      \
    expect(hwymypffft_transform_ordered_##SFX(p, NULL, out, NULL, fwd), NULL_POINTER,        \
           #SFX " ordered, null input");                                                     \
    expect(hwymypffft_transform_ordered_##SFX(p, in, NULL, NULL, fwd), NULL_POINTER,         \
           #SFX " ordered, null output");                                                    \
    expect(hwymypffft_transform_unordered_##SFX(NULL, in, out, NULL, fwd), NULL_POINTER,     \
           #SFX " unordered, null plan");                                                    \
    expect(hwymypffft_transform_unordered_##SFX(p, NULL, out, NULL, fwd), NULL_POINTER,      \
           #SFX " unordered, null input");                                                   \
    expect(hwymypffft_transform_unordered_##SFX(p, in, NULL, NULL, fwd), NULL_POINTER,       \
           #SFX " unordered, null output");                                                  \
    expect(hwymypffft_zconvolve_accumulate_##SFX(NULL, spec_a, spec_b, out, (T)1),           \
           NULL_POINTER, #SFX " zconvolve, null plan");                                      \
    expect(hwymypffft_zconvolve_accumulate_##SFX(p, NULL, spec_b, out, (T)1), NULL_POINTER,  \
           #SFX " zconvolve, null dft_a");                                                   \
    expect(hwymypffft_zconvolve_accumulate_##SFX(p, spec_a, NULL, out, (T)1), NULL_POINTER,  \
           #SFX " zconvolve, null dft_b");                                                   \
    expect(hwymypffft_zconvolve_accumulate_##SFX(p, spec_a, spec_b, NULL, (T)1),             \
           NULL_POINTER, #SFX " zconvolve, null out");                                       \
    expect(untouched_##SFX(out), 1, #SFX " output untouched after null arguments");          \
                                                                                             \
    expect(hwymypffft_transform_unordered_##SFX(p, in, spec_a, NULL, fwd), OK,               \
           #SFX " unordered, valid call");                                                   \
    expect(hwymypffft_transform_ordered_##SFX(p, in, out, NULL, HWYMYPFFFT_BACKWARD), OK,    \
           #SFX " ordered backward, valid call");                                            \
    hwymypffft_destroy_plan_##SFX(p);                                                        \
  }

DEFINE_CONTRACT_TEST(float, f32)
DEFINE_CONTRACT_TEST(double, f64)

int main(void) {
  test_f32();
  test_f64();
  if (failures != 0) return 1;
  printf("All C API error contract tests passed.\n");
  return 0;
}
