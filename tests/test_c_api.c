/*
 * Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
 * Licensed under BSD 3-Clause License (see LICENSE).
 *
 * The C API, compiled as C. Error contract first: only C lets a caller hand an
 * out-of-range value to an enum parameter without undefined behaviour. Then what
 * reorder and the convolutions compute.
 */

#include <math.h>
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

/* Deterministic, non-symmetric input so a wrong permutation cannot pass. */
static double sample(int i) {
  return (double)((i * 37) % 101 - 50) / 50.0;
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
      expect(hwymypffft_reorder_##SFX(p, in, out, (hwymypffft_direction)bad_values[i]),      \
             INVALID_ARGUMENT, #SFX " reorder, invalid direction");                          \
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
    expect(hwymypffft_reorder_##SFX(NULL, in, out, fwd), NULL_POINTER,                       \
           #SFX " reorder, null plan");                                                      \
    expect(hwymypffft_reorder_##SFX(p, NULL, out, fwd), NULL_POINTER,                        \
           #SFX " reorder, null input");                                                     \
    expect(hwymypffft_reorder_##SFX(p, in, NULL, fwd), NULL_POINTER,                         \
           #SFX " reorder, null output");                                                    \
    expect(hwymypffft_zconvolve_no_accu_##SFX(NULL, spec_a, spec_b, out, (T)1),              \
           NULL_POINTER, #SFX " zconvolve_no_accu, null plan");                              \
    expect(hwymypffft_zconvolve_no_accu_##SFX(p, NULL, spec_b, out, (T)1), NULL_POINTER,     \
           #SFX " zconvolve_no_accu, null dft_a");                                           \
    expect(hwymypffft_zconvolve_no_accu_##SFX(p, spec_a, NULL, out, (T)1), NULL_POINTER,     \
           #SFX " zconvolve_no_accu, null dft_b");                                           \
    expect(hwymypffft_zconvolve_no_accu_##SFX(p, spec_a, spec_b, NULL, (T)1),                \
           NULL_POINTER, #SFX " zconvolve_no_accu, null out");                               \
    expect(untouched_##SFX(out), 1, #SFX " output untouched after null arguments");          \
                                                                                             \
    expect(hwymypffft_transform_unordered_##SFX(p, in, spec_a, NULL, fwd), OK,               \
           #SFX " unordered, valid call");                                                   \
    expect(hwymypffft_transform_ordered_##SFX(p, in, out, NULL, HWYMYPFFFT_BACKWARD), OK,    \
           #SFX " ordered backward, valid call");                                            \
    hwymypffft_destroy_plan_##SFX(p);                                                        \
  }

#define DEFINE_BEHAVIOUR_TEST(T, SFX, TOL)                                                   \
  static int close_##SFX(const T* a, const T* b, int count) {                                \
    for (int i = 0; i < count; ++i) {                                                        \
      if (!(fabs((double)a[i] - (double)b[i]) <= (TOL))) return 0; /* NaN fails too */       \
    }                                                                                        \
    return 1;                                                                                \
  }                                                                                          \
                                                                                             \
  static void behaviour_##SFX(hwymypffft_transform_kind kind) {                              \
    static T in[2 * N], unordered[2 * N], ordered[2 * N], work[2 * N], out[2 * N];            \
    static T in_b[2 * N], unordered_b[2 * N];                                                \
    const int count = kind == HWYMYPFFFT_REAL ? N : 2 * N;                                   \
    hwymypffft_plan_##SFX* p = hwymypffft_new_plan_##SFX(N, kind);                           \
    expect(p != NULL, 1, #SFX " plan creation");                                             \
    if (p == NULL) return;                                                                   \
    for (int i = 0; i < count; ++i) in[i] = (T)sample(i);                                    \
                                                                                             \
    expect(hwymypffft_transform_unordered_##SFX(p, in, unordered, NULL,                      \
                                                HWYMYPFFFT_FORWARD),                         \
           OK, #SFX " unordered forward");                                                   \
    expect(hwymypffft_transform_ordered_##SFX(p, in, ordered, NULL, HWYMYPFFFT_FORWARD), OK, \
           #SFX " ordered forward");                                                         \
    expect(hwymypffft_reorder_##SFX(p, unordered, out, HWYMYPFFFT_FORWARD), OK,              \
           #SFX " reorder forward");                                                         \
    expect(close_##SFX(out, ordered, count), 1,                                              \
           #SFX " reorder forward gives the ordered spectrum");                              \
    expect(hwymypffft_reorder_##SFX(p, ordered, work, HWYMYPFFFT_BACKWARD), OK,              \
           #SFX " reorder backward");                                                        \
    expect(close_##SFX(work, unordered, count), 1,                                           \
           #SFX " reorder backward gives the unordered spectrum");                           \
    for (int i = 0; i < count; ++i) work[i] = unordered[i];                                  \
    expect(hwymypffft_reorder_##SFX(p, work, work, HWYMYPFFFT_FORWARD), OK,                  \
           #SFX " reorder in place");                                                        \
    expect(close_##SFX(work, ordered, count), 1, #SFX " in place matches out of place");     \
                                                                                             \
    /* no_accu overwrites: accumulating into zeros must give the same numbers. Two           \
     * different spectra, so that a swapped or repeated operand shows. */                    \
    for (int i = 0; i < count; ++i) in_b[i] = (T)sample(count - 1 - i);                      \
    expect(hwymypffft_transform_unordered_##SFX(p, in_b, unordered_b, NULL,                  \
                                                HWYMYPFFFT_FORWARD),                         \
           OK, #SFX " second spectrum");                                                     \
    for (int i = 0; i < count; ++i) {                                                        \
      work[i] = (T)0;                                                                        \
      out[i] = (T)SENTINEL;                                                                  \
    }                                                                                        \
    expect(hwymypffft_zconvolve_accumulate_##SFX(p, unordered, unordered_b, work, (T)0.5),   \
           OK, #SFX " zconvolve_accumulate");                                                \
    expect(hwymypffft_zconvolve_no_accu_##SFX(p, unordered, unordered_b, out, (T)0.5), OK,   \
           #SFX " zconvolve_no_accu");                                                       \
    expect(close_##SFX(out, work, count), 1, #SFX " no_accu replaces the output");           \
    hwymypffft_destroy_plan_##SFX(p);                                                        \
  }

DEFINE_CONTRACT_TEST(float, f32)
DEFINE_CONTRACT_TEST(double, f64)
DEFINE_BEHAVIOUR_TEST(float, f32, 1e-2)
DEFINE_BEHAVIOUR_TEST(double, f64, 1e-9)

int main(void) {
  test_f32();
  test_f64();
  behaviour_f32(HWYMYPFFFT_REAL);
  behaviour_f32(HWYMYPFFFT_COMPLEX);
  behaviour_f64(HWYMYPFFFT_REAL);
  behaviour_f64(HWYMYPFFFT_COMPLEX);
  if (failures != 0) return 1;
  printf("All C API tests passed.\n");
  return 0;
}
