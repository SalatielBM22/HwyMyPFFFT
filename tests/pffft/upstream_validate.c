// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Upstream's test_pffft.c also links the self-test of upstream's SIMD macros
// (--test-simd), which this port does not have. These definitions stand in so
// that the rest of that test builds unchanged; they are not part of the library.
// CTest never passes --test-simd, and they report one error, so that a run
// that does cannot pass without having tested anything.

#include <stdio.h>

static int no_macro_test(FILE* out) {
  fprintf(out, "this port has no SIMD macro self-test\n");
  return 1;
}

#ifdef PFFFT_ENABLE_FLOAT
int validate_pffft_simd_ex(FILE* out) { return no_macro_test(out); }
int validate_pffft_simd_variant_ex(int k, FILE* out) {
  (void)k;
  return no_macro_test(out);
}
#else
int validate_pffftd_simd_ex(FILE* out) { return no_macro_test(out); }
int validate_pffftd_simd_variant_ex(int k, FILE* out) {
  (void)k;
  return no_macro_test(out);
}
#endif
