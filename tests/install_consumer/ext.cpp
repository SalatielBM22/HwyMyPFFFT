// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).

#include <cstdio>

#include "hwymypffft/ext/ext.hpp"

int main() {
  const std::size_t shape[2] = {4u, 8u};
  double in[32]{};
  double out[32]{};
  in[0] = 1.0;
  if (hwymypffft::ext::dct_nd<double>(shape, 2u, hwymypffft::ext::DctType::kII, in, out) !=
      hwymypffft::Status::kOk) {
    return 1;
  }
  std::printf("ext ok ld_digits=%zu\n", hwymypffft::ext::long_double_mantissa_digits());
  return 0;
}
