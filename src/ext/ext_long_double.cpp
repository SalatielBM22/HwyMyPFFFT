// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// long double implementations for HwyMyPFFFT::ext with POCKETFFT_NO_VECTORS
// enabled for portable extended precision (53-bit MSVC/macOS ARM64, 64-bit
// Linux x86-64 x87, 113-bit Linux AArch64/RISC-V binary128).

#ifndef POCKETFFT_NO_VECTORS
#define POCKETFFT_NO_VECTORS 1
#endif

#include <cstddef>
#include <limits>

#include "hwymypffft/ext/ext.hpp"
#include "src/ext/pocketfft_bridge.hpp"

namespace hwymypffft {
namespace ext {

std::size_t long_double_mantissa_digits() noexcept {
  return static_cast<std::size_t>(std::numeric_limits<long double>::digits);
}

template <>
Status c2c_nd<long double>(const std::size_t* shape,
                           std::size_t rank,
                           const long double* input,
                           long double* output,
                           Direction dir,
                           long double scale) noexcept {
  return detail::RunPocketfftC2C<long double>(shape, rank, input, output, dir, scale);
}

template <>
Status r2c_nd<long double>(const std::size_t* shape,
                           std::size_t rank,
                           const long double* input,
                           long double* output,
                           long double scale) noexcept {
  return detail::RunPocketfftR2C<long double>(shape, rank, input, output, scale);
}

template <>
Status c2r_nd<long double>(const std::size_t* shape,
                           std::size_t rank,
                           const long double* input,
                           long double* output,
                           long double scale) noexcept {
  return detail::RunPocketfftC2R<long double>(shape, rank, input, output, scale);
}

template <>
Status dct_nd<long double>(const std::size_t* shape,
                           std::size_t rank,
                           DctType type,
                           const long double* input,
                           long double* output,
                           bool ortho,
                           long double scale) noexcept {
  return detail::RunPocketfftDct<long double>(shape, rank, type, input, output, ortho, scale);
}

template <>
Status dst_nd<long double>(const std::size_t* shape,
                           std::size_t rank,
                           DstType type,
                           const long double* input,
                           long double* output,
                           bool ortho,
                           long double scale) noexcept {
  return detail::RunPocketfftDst<long double>(shape, rank, type, input, output, ortho, scale);
}

template <>
Status hartley_nd<long double>(const std::size_t* shape,
                               std::size_t rank,
                               const long double* input,
                               long double* output,
                               HartleyMode mode,
                               long double scale) noexcept {
  return detail::RunPocketfftHartley<long double>(shape, rank, input, output, mode, scale);
}

}  // namespace ext
}  // namespace hwymypffft
