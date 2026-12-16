#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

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

hwymypffft_plan_f32* hwymypffft_new_plan_f32(size_t n, hwymypffft_transform_kind kind);
void hwymypffft_destroy_plan_f32(hwymypffft_plan_f32* plan);
int hwymypffft_transform_unordered_f32(const hwymypffft_plan_f32* plan,
                                         const float* input,
                                         float* output,
                                         float* scratch,
                                         hwymypffft_direction dir);
int hwymypffft_transform_ordered_f32(const hwymypffft_plan_f32* plan,
                                       const float* input,
                                       float* output,
                                       float* scratch,
                                       hwymypffft_direction dir);
int hwymypffft_zconvolve_accumulate_f32(const hwymypffft_plan_f32* plan,
                                          const float* dft_a,
                                          const float* dft_b,
                                          float* out,
                                          float scale);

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

#ifdef __cplusplus
}
#endif
