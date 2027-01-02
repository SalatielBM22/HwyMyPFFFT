/* Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
 * Licensed under BSD 3-Clause License (see LICENSE). */
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Thin C ABI over hwymypffft::Plan<T>.
 *
 * Sizes: N <= 2^26, prime factors 2, 3 and 5 only; N must be a multiple of 32
 * for real transforms and of 16 for complex transforms.
 *
 * Buffers hold N scalars (real) or 2*N interleaved scalars (complex) and need
 * only the natural alignment of the scalar type. `scratch` has the same length.
 * With NULL the work area is on the stack up to 16 KiB; above that the plan's
 * own buffer is used, one call at a time. Transforms are unscaled: backward
 * after forward multiplies by N.
 *
 * Functions returning int give a hwymypffft::Status value: 0 ok, 2 null
 * pointer, 8 plan busy (another thread holds the plan's buffer), 9 invalid
 * direction. Nothing is written on an error. A null plan is reported before the
 * direction, and the direction before a null buffer.
 *
 * Threads may share a plan. Pass your own `scratch` to rule out result 8;
 * reorder takes none, so give it an output other than its input for that.
 */

typedef struct hwymypffft_plan_f32 hwymypffft_plan_f32;
typedef struct hwymypffft_plan_f64 hwymypffft_plan_f64;

typedef enum hwymypffft_direction {
  HWYMYPFFFT_FORWARD = 0,
  HWYMYPFFFT_BACKWARD = 1
} hwymypffft_direction;

typedef enum hwymypffft_transform_kind {
  HWYMYPFFFT_REAL = 0,
  HWYMYPFFFT_COMPLEX = 1
} hwymypffft_transform_kind;

/* Returns NULL for an invalid size or kind, or on allocation failure. */
hwymypffft_plan_f32* hwymypffft_new_plan_f32(size_t n, hwymypffft_transform_kind kind);
void hwymypffft_destroy_plan_f32(hwymypffft_plan_f32* plan);
/* Spectrum in the SIMD-width-dependent internal layout, for zconvolve only. */
int hwymypffft_transform_unordered_f32(const hwymypffft_plan_f32* plan,
                                         const float* input,
                                         float* output,
                                         float* scratch,
                                         hwymypffft_direction dir);
/* Real spectra are ordered as [DC, Nyquist, re1, im1, ...]. */
int hwymypffft_transform_ordered_f32(const hwymypffft_plan_f32* plan,
                                       const float* input,
                                       float* output,
                                       float* scratch,
                                       hwymypffft_direction dir);
/*
 * out += scale * dft_a * dft_b, all three in the unordered layout. out may be
 * dft_a or dft_b (same pointer); partial overlap is not supported.
 */
int hwymypffft_zconvolve_accumulate_f32(const hwymypffft_plan_f32* plan,
                                          const float* dft_a,
                                          const float* dft_b,
                                          float* out,
                                          float scale);
/* out = scale * dft_a * dft_b: overwrites out instead of adding to it. Same
 * overlap rule. */
int hwymypffft_zconvolve_no_accu_f32(const hwymypffft_plan_f32* plan,
                                       const float* dft_a,
                                       const float* dft_b,
                                       float* out,
                                       float scale);
/*
 * Converts a spectrum between the two layouts, without transforming: forward goes
 * from unordered to ordered, backward the other way. output may be input (same
 * pointer); partial overlap is not supported. Takes no scratch: in place above
 * 16 KiB it uses the plan's buffer and can return 8.
 */
int hwymypffft_reorder_f32(const hwymypffft_plan_f32* plan,
                             const float* input,
                             float* output,
                             hwymypffft_direction dir);

/* The f64 functions follow the contracts of the f32 ones above. */
hwymypffft_plan_f64* hwymypffft_new_plan_f64(size_t n, hwymypffft_transform_kind kind);
void hwymypffft_destroy_plan_f64(hwymypffft_plan_f64* plan);
int hwymypffft_transform_unordered_f64(const hwymypffft_plan_f64* plan,
                                         const double* input,
                                         double* output,
                                         double* scratch,
                                         hwymypffft_direction dir);
int hwymypffft_transform_ordered_f64(const hwymypffft_plan_f64* plan,
                                       const double* input,
                                       double* output,
                                       double* scratch,
                                       hwymypffft_direction dir);
int hwymypffft_zconvolve_accumulate_f64(const hwymypffft_plan_f64* plan,
                                          const double* dft_a,
                                          const double* dft_b,
                                          double* out,
                                          double scale);
int hwymypffft_zconvolve_no_accu_f64(const hwymypffft_plan_f64* plan,
                                       const double* dft_a,
                                       const double* dft_b,
                                       double* out,
                                       double scale);
int hwymypffft_reorder_f64(const hwymypffft_plan_f64* plan,
                             const double* input,
                             double* output,
                             hwymypffft_direction dir);

/*
 * Arbitrary-length real-time 1D plans (hwymypffft::GeneralPlan<T>):
 *   - Native 5-smooth sizes delegate directly to Plan<T>.
 *   - Other sizes use Smooth x Prime or zero-alloc Bluestein over Plan<T>.
 *   - Real spectra use standard interleaved Hermitian layout of 2*(N/2 + 1)
 *     scalars: [Re(0), 0, Re(1), Im(1), ..., Re(N/2), Im(N/2)].
 *   - Transforms are unscaled: backward after forward multiplies by N.
 */
typedef struct hwymypffft_general_plan_f32 hwymypffft_general_plan_f32;
typedef struct hwymypffft_general_plan_f64 hwymypffft_general_plan_f64;

/* Smallest native 5-smooth size >= min_n, or 0 if invalid / out of range. */
size_t hwymypffft_next_valid_size(size_t min_n, hwymypffft_transform_kind kind);

hwymypffft_general_plan_f32* hwymypffft_new_general_plan_f32(size_t n,
                                                             hwymypffft_transform_kind kind);
void hwymypffft_destroy_general_plan_f32(hwymypffft_general_plan_f32* plan);
size_t hwymypffft_general_scratch_elements_f32(const hwymypffft_general_plan_f32* plan);
int hwymypffft_general_transform_f32(const hwymypffft_general_plan_f32* plan,
                                     const float* input,
                                     float* output,
                                     float* scratch,
                                     hwymypffft_direction dir);

hwymypffft_general_plan_f64* hwymypffft_new_general_plan_f64(size_t n,
                                                             hwymypffft_transform_kind kind);
void hwymypffft_destroy_general_plan_f64(hwymypffft_general_plan_f64* plan);
size_t hwymypffft_general_scratch_elements_f64(const hwymypffft_general_plan_f64* plan);
int hwymypffft_general_transform_f64(const hwymypffft_general_plan_f64* plan,
                                     const double* input,
                                     double* output,
                                     double* scratch,
                                     hwymypffft_direction dir);

#ifdef __cplusplus
}
#endif
