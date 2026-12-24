/* Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
 * Licensed under BSD 3-Clause License (see LICENSE).
 *
 * HwyMyPFFFT::pffastconv in every input mode and several block sizes, against a
 * direct convolution. Upstream's test computes the single-FFT flag and then
 * does not pass it, and stops at blocks of 512, so neither is covered there. */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "pffft/pffastconv.h"

#define MAX_BLOCK 8192
#define MAX_SAMPLES (3 * MAX_BLOCK + 37)
#define SENTINEL 12345.0f

enum mode { REAL, TWO_FFTS, SINGLE_FFT, MODES };
static const char* const kModeName[MODES] = {"real", "complex", "complex, one FFT"};
static const int kModeFlags[MODES] = {0, PFFASTCONV_CPLX_INP_OUT,
                                      PFFASTCONV_CPLX_INP_OUT | PFFASTCONV_CPLX_SINGLE_FFT};

static float input[2 * MAX_SAMPLES];
static float output[2 * MAX_SAMPLES];
static float taps[MAX_BLOCK];

/* Deterministic values in [-1, 1). */
static float noise(unsigned* state) {
  *state = *state * 1664525u + 1013904223u;
  return (float)(*state >> 8) / 8388608.0f - 1.0f;
}

/* Sample `n` of the result for one component, filter read the way the flag asks. */
static double direct(int n, int step, int part, int len, int correlation) {
  double sum = 0.0;
  for (int i = 0; i < len; ++i) {
    const float h = taps[correlation ? i : len - 1 - i];
    sum += (double)input[step * (n + i) + part] * h;
  }
  return sum;
}

static int run(enum mode mode, int correlation, int len, int request, int flush, int in_place) {
  const int step = mode == REAL ? 1 : 2;
  const int flags = kModeFlags[mode] | (correlation ? PFFASTCONV_CORRELATION : 0) |
                    (in_place ? PFFASTCONV_DIRECT_INP | PFFASTCONV_DIRECT_OUT : 0);
  int block = request;
  unsigned state = 1u + (unsigned)(len * 31 + request);
  for (int i = 0; i < len; ++i) taps[i] = noise(&state);

  PFFASTCONV_Setup* setup = pffastconv_new_setup(taps, len, &block, flags);
  if (setup == NULL || block < request || block < len || block > MAX_BLOCK) {
    printf("FAIL: %s, %d taps, block %d: no usable setup\n", kModeName[mode], len, request);
    return 1;
  }

  /* The direct flags take a single block, zeroed past the input. */
  const int samples = in_place ? block - 3 : 3 * block + 37;
  const int valid = block - len + 1;
  int expected = samples >= len ? samples - len + 1 : 0;
  if (!flush) expected = samples >= block ? ((samples - block) / valid + 1) * valid : 0;

  for (int i = 0; i < 2 * MAX_SAMPLES; ++i) {
    input[i] = i < step * samples ? noise(&state) : 0.0f;
    output[i] = SENTINEL;
  }

  const int produced = pffastconv_apply(setup, input, samples, output, flush);
  pffastconv_destroy_setup(setup);

  int bad = produced != expected;
  const float tolerance = 2e-4f * (float)sqrt((double)len);
  /* Written so that a NaN fails. */
  for (int n = 0; !bad && n < produced; ++n)
    for (int part = 0; part < step; ++part) {
      const float ref = (float)direct(n, step, part, len, correlation);
      if (!(fabsf(output[step * n + part] - ref) <= tolerance)) bad = 2;
    }
  /* Without the direct flags nothing past the result may be written. */
  for (int i = step * produced; !bad && !in_place && i < 2 * MAX_SAMPLES; ++i)
    if (output[i] != SENTINEL) bad = 3;

  if (bad)
    printf("FAIL: %s%s, %d taps, block %d, flush %d, direct %d: %s (%d of %d samples)\n",
           kModeName[mode], correlation ? " correlation" : "", len, block, flush, in_place,
           bad == 1 ? "count" : bad == 2 ? "value" : "wrote past the end", produced, expected);
  return bad != 0;
}

int main(void) {
  static const int kTaps[] = {1, 2, 17, 64, 129};
  static const int kBlocks[] = {0, 512, MAX_BLOCK};
  int cases = 0, failures = 0;

  for (int mode = REAL; mode < MODES; ++mode)
    for (int correlation = 0; correlation < 2; ++correlation)
      for (size_t t = 0; t < sizeof(kTaps) / sizeof(kTaps[0]); ++t)
        for (size_t b = 0; b < sizeof(kBlocks) / sizeof(kBlocks[0]); ++b)
          for (int flush = 0; flush < 2; ++flush)
            /* The header says two-FFT complex data ignores the direct flags. */
            for (int in_place = 0; in_place < (mode == TWO_FFTS ? 1 : 2); ++in_place) {
              failures += run((enum mode)mode, correlation, kTaps[t], kBlocks[b], flush, in_place);
              ++cases;
            }

  int block = 0;
  if (pffastconv_new_setup(taps, 4, &block, PFFASTCONV_CPLX_FILTER) != NULL) {
    printf("FAIL: a complex filter, which is not implemented, was accepted\n");
    ++failures;
  }

  if (failures == 0) printf("OK: %d cases\n", cases);
  return failures != 0;
}
