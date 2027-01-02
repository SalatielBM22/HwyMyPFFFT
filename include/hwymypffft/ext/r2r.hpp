// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
#pragma once

#include <cstddef>
#include <cstdint>

#include "hwymypffft/error.hpp"

namespace hwymypffft {
namespace ext {

enum class DctType : std::uint8_t {
  kI = 1,
  kII = 2,
  kIII = 3,
  kIV = 4,
};

enum class DstType : std::uint8_t {
  kI = 1,
  kII = 2,
  kIII = 3,
  kIV = 4,
};

enum class HartleyMode : std::uint8_t {
  // Genuine multi-dimensional DHT: sum x_n * cas(2*pi * (k . n / N)), cas = cos + sin.
  kGenuine = 0,
  // Separable 1D DHT applied independently along each axis.
  kSeparable = 1,
};

// Multi-dimensional real-to-real Discrete Cosine Transform (types I-IV).
// DCT-I requires every axis length >= 2 (returns kInvalidSize otherwise).
// When `ortho == true`, endpoint orthogonality weights (sqrt(2) / 1/sqrt(2))
// are applied following pocketfft / SciPy conventions; overall scaling is
// controlled explicitly by `scale`. In-place (input == output) is supported.
template <typename T>
[[nodiscard]] Status dct_nd(const std::size_t* shape,
                            std::size_t rank,
                            DctType type,
                            const T* input,
                            T* output,
                            bool ortho = false,
                            T scale = T{1}) noexcept;

// Multi-dimensional real-to-real Discrete Sine Transform (types I-IV).
// In-place (input == output) is supported.
template <typename T>
[[nodiscard]] Status dst_nd(const std::size_t* shape,
                            std::size_t rank,
                            DstType type,
                            const T* input,
                            T* output,
                            bool ortho = false,
                            T scale = T{1}) noexcept;

// Multi-dimensional real-to-real Discrete Hartley Transform (cas = cos + sin).
// In 1D, kGenuine and kSeparable coincide. In-place is supported.
template <typename T>
[[nodiscard]] Status hartley_nd(const std::size_t* shape,
                                std::size_t rank,
                                const T* input,
                                T* output,
                                HartleyMode mode = HartleyMode::kGenuine,
                                T scale = T{1}) noexcept;

template <typename T>
[[nodiscard]] inline Status dct_1d(std::size_t n,
                                   DctType type,
                                   const T* input,
                                   T* output,
                                   bool ortho = false,
                                   T scale = T{1}) noexcept {
  return dct_nd<T>(&n, 1u, type, input, output, ortho, scale);
}

template <typename T>
[[nodiscard]] inline Status dst_1d(std::size_t n,
                                   DstType type,
                                   const T* input,
                                   T* output,
                                   bool ortho = false,
                                   T scale = T{1}) noexcept {
  return dst_nd<T>(&n, 1u, type, input, output, ortho, scale);
}

template <typename T>
[[nodiscard]] inline Status hartley_1d(std::size_t n,
                                       const T* input,
                                       T* output,
                                       T scale = T{1}) noexcept {
  return hartley_nd<T>(&n, 1u, input, output, HartleyMode::kGenuine, scale);
}

template <>
[[nodiscard]] Status dct_nd<float>(const std::size_t*, std::size_t, DctType, const float*, float*,
                                   bool, float) noexcept;
template <>
[[nodiscard]] Status dct_nd<double>(const std::size_t*, std::size_t, DctType, const double*,
                                    double*, bool, double) noexcept;
template <>
[[nodiscard]] Status dct_nd<long double>(const std::size_t*, std::size_t, DctType,
                                         const long double*, long double*, bool,
                                         long double) noexcept;

template <>
[[nodiscard]] Status dst_nd<float>(const std::size_t*, std::size_t, DstType, const float*, float*,
                                   bool, float) noexcept;
template <>
[[nodiscard]] Status dst_nd<double>(const std::size_t*, std::size_t, DstType, const double*,
                                    double*, bool, double) noexcept;
template <>
[[nodiscard]] Status dst_nd<long double>(const std::size_t*, std::size_t, DstType,
                                         const long double*, long double*, bool,
                                         long double) noexcept;

template <>
[[nodiscard]] Status hartley_nd<float>(const std::size_t*, std::size_t, const float*, float*,
                                       HartleyMode, float) noexcept;
template <>
[[nodiscard]] Status hartley_nd<double>(const std::size_t*, std::size_t, const double*, double*,
                                        HartleyMode, double) noexcept;
template <>
[[nodiscard]] Status hartley_nd<long double>(const std::size_t*, std::size_t, const long double*,
                                             long double*, HartleyMode, long double) noexcept;

}  // namespace ext
}  // namespace hwymypffft
