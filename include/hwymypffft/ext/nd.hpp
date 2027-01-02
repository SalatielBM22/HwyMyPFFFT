// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
#pragma once

#include <cstddef>

#include "hwymypffft/error.hpp"
#include "hwymypffft/plan.hpp"

namespace hwymypffft {
namespace ext {

// Returns true when an axis of length `axis_len` and transform kind `kind`
// executes on HwyMyPFFFT::core's Highway SIMD kernels for float/double.
[[nodiscard]] constexpr bool axis_uses_core_simd(std::size_t axis_len,
                                                 TransformKind kind) noexcept {
  return is_valid_transform_size(axis_len, kind);
}

// Returns std::numeric_limits<long double>::digits on the active platform
// (53 on MSVC/macOS ARM64, 64 on Linux x86-64 x87, 113 on Linux AArch64/RISC-V).
[[nodiscard]] std::size_t long_double_mantissa_digits() noexcept;

// Multi-dimensional complex-to-complex DFT (row-major C order, arbitrary rank >= 1).
//
// Buffers are interleaved scalar arrays of 2 * prod(shape) elements (no
// std::complex in the public ABI, keeping the boundary open for v0.3.0 Double64).
// In-place (input == output) is supported.
//
// For float and double, every axis whose length satisfies
// is_valid_transform_size(shape[a], TransformKind::kComplex) delegates to
// HwyMyPFFFT::core (Highway SIMD Plan<T>); other axes and long double execute
// via the private pocketfft backend. All backend exceptions are translated into
// Status (noexcept).
template <typename T>
[[nodiscard]] Status c2c_nd(const std::size_t* shape,
                            std::size_t rank,
                            const T* input,
                            T* output,
                            Direction dir,
                            T scale = T{1}) noexcept;

// Multi-dimensional real-to-complex DFT (row-major C order, rank >= 1).
//
// `input` holds prod(shape) real scalars.
// `output` holds prod(shape[0..rank-2]) * (shape[rank-1]/2 + 1) interleaved
// complex pairs (2 * ... scalars) with Hermitian symmetry along the last axis.
// Must be out-of-place (input != output).
template <typename T>
[[nodiscard]] Status r2c_nd(const std::size_t* shape,
                            std::size_t rank,
                            const T* input,
                            T* output,
                            T scale = T{1}) noexcept;

// Multi-dimensional complex-to-real inverse DFT (row-major C order, rank >= 1).
//
// `shape` is the real output shape (prod(shape) scalars).
// `input` holds prod(shape[0..rank-2]) * (shape[rank-1]/2 + 1) interleaved
// Hermitian complex pairs and is never mutated.
// Must be out-of-place (input != output). Unscaled c2r_nd(r2c_nd(x)) == prod(shape) * x.
template <typename T>
[[nodiscard]] Status c2r_nd(const std::size_t* shape,
                            std::size_t rank,
                            const T* input,
                            T* output,
                            T scale = T{1}) noexcept;

template <>
[[nodiscard]] Status c2c_nd<float>(const std::size_t*, std::size_t, const float*, float*, Direction,
                                   float) noexcept;
template <>
[[nodiscard]] Status c2c_nd<double>(const std::size_t*, std::size_t, const double*, double*,
                                    Direction, double) noexcept;
template <>
[[nodiscard]] Status c2c_nd<long double>(const std::size_t*, std::size_t, const long double*,
                                         long double*, Direction, long double) noexcept;

template <>
[[nodiscard]] Status r2c_nd<float>(const std::size_t*, std::size_t, const float*, float*,
                                   float) noexcept;
template <>
[[nodiscard]] Status r2c_nd<double>(const std::size_t*, std::size_t, const double*, double*,
                                    double) noexcept;
template <>
[[nodiscard]] Status r2c_nd<long double>(const std::size_t*, std::size_t, const long double*,
                                         long double*, long double) noexcept;

template <>
[[nodiscard]] Status c2r_nd<float>(const std::size_t*, std::size_t, const float*, float*,
                                   float) noexcept;
template <>
[[nodiscard]] Status c2r_nd<double>(const std::size_t*, std::size_t, const double*, double*,
                                    double) noexcept;
template <>
[[nodiscard]] Status c2r_nd<long double>(const std::size_t*, std::size_t, const long double*,
                                         long double*, long double) noexcept;

}  // namespace ext
}  // namespace hwymypffft
