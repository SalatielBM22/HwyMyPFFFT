// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// An older C++ program written for PFFFT: linking the installed
// HwyMyPFFFT::pffft must not raise its language standard.

#include <cstdio>

// As with upstream, pffft.hpp declares double only when asked for it.
#define PFFFT_ENABLE_FLOAT
#define PFFFT_ENABLE_DOUBLE
#include "pffft/pffft.hpp"

#if !defined(_MSC_VER)
static_assert(__cplusplus < 201703L, "HwyMyPFFFT::pffft raised the language standard");
#endif

int main() {
  pffft::Fft<float> single(256);
  pffft::Fft<double> twice(256);
  if (!single.isValid() || !twice.isValid()) return 1;
  std::puts("pffft cpp ok");
  return 0;
}
