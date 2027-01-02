// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Private pocketfft bridge (NEVER included by public headers).
// - Never defines POCKETFFT_NO_EXCEPTIONS (which calls std::abort()).
// - Translates all C++ exceptions into hwymypffft::Status at the ext boundary.
// - Confines std::complex<T> reinterpret_cast strictly to float/double/long
//   double inside private TUs (ISO C++20 [complex.numbers.general]/4).

#pragma once

#include <complex>
#include <cstddef>
#include <limits>
#include <new>
#include <stdexcept>

#ifndef POCKETFFT_NO_MULTITHREADING
#define POCKETFFT_NO_MULTITHREADING 1
#endif
#if defined(POCKETFFT_NO_EXCEPTIONS)
#error "POCKETFFT_NO_EXCEPTIONS must never be defined (it calls std::abort())"
#endif

#include <pocketfft_hdronly.h>

#include "hwymypffft/error.hpp"
#include "hwymypffft/ext/nd.hpp"
#include "hwymypffft/ext/r2r.hpp"

namespace hwymypffft {
namespace ext {
namespace detail {

constexpr bool is_direction(Direction dir) noexcept {
  return dir == Direction::kForward || dir == Direction::kBackward;
}

constexpr bool is_dct_type(DctType t) noexcept {
  return t == DctType::kI || t == DctType::kII || t == DctType::kIII || t == DctType::kIV;
}

constexpr bool is_dst_type(DstType t) noexcept {
  return t == DstType::kI || t == DstType::kII || t == DstType::kIII || t == DstType::kIV;
}

constexpr bool is_hartley_mode(HartleyMode m) noexcept {
  return m == HartleyMode::kGenuine || m == HartleyMode::kSeparable;
}

// Validates shape != nullptr, rank >= 1, all dims >= 1, and checks overflow of
// element product * elem_bytes within ptrdiff_t (required by pocketfft strides).
inline Status ValidateShape(const std::size_t* shape,
                            std::size_t rank,
                            std::size_t elem_bytes,
                            std::size_t& total_elems_out) noexcept {
  if (shape == nullptr) return Status::kNullPointer;
  if (rank == 0u) return Status::kInvalidSize;

  std::size_t total = 1u;
  const std::size_t max_elems =
      static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / elem_bytes;
  for (std::size_t i = 0u; i < rank; ++i) {
    if (shape[i] == 0u) return Status::kInvalidSize;
    if (shape[i] > max_elems / total) return Status::kInvalidSize;
    total *= shape[i];
  }
  total_elems_out = total;
  return Status::kOk;
}

inline pocketfft::stride_t MakeRowMajorStrides(const pocketfft::shape_t& shp,
                                               std::size_t elem_bytes) {
  pocketfft::stride_t strides(shp.size());
  std::ptrdiff_t cur = static_cast<std::ptrdiff_t>(elem_bytes);
  for (std::size_t i = shp.size(); i-- > 0u;) {
    strides[i] = cur;
    cur *= static_cast<std::ptrdiff_t>(shp[i]);
  }
  return strides;
}

inline pocketfft::shape_t AllAxes(std::size_t rank) {
  pocketfft::shape_t axes(rank);
  for (std::size_t i = 0u; i < rank; ++i) axes[i] = i;
  return axes;
}

template <typename Fn>
inline Status TranslatePocketfftExceptions(Fn&& fn) noexcept {
  try {
    return fn();
  } catch (const std::bad_alloc&) {
    return Status::kAllocationFailed;
  } catch (const std::invalid_argument&) {
    return Status::kInvalidArgument;
  } catch (...) {
    return Status::kInternalError;
  }
}

template <typename T>
inline Status RunPocketfftC2C(const std::size_t* shape,
                              std::size_t rank,
                              const T* input,
                              T* output,
                              Direction dir,
                              T scale) noexcept {
  if (!is_direction(dir)) return Status::kInvalidArgument;
  if (input == nullptr || output == nullptr) return Status::kNullPointer;
  std::size_t total = 0u;
  const Status vs = ValidateShape(shape, rank, sizeof(std::complex<T>), total);
  if (vs != Status::kOk) return vs;

  return TranslatePocketfftExceptions([&]() -> Status {
    const pocketfft::shape_t shp(shape, shape + rank);
    const pocketfft::stride_t st = MakeRowMajorStrides(shp, sizeof(std::complex<T>));
    const pocketfft::shape_t axes = AllAxes(rank);
    pocketfft::c2c<T>(shp, st, st, axes, dir == Direction::kForward,
                      reinterpret_cast<const std::complex<T>*>(input),
                      reinterpret_cast<std::complex<T>*>(output), scale, 1u);
    return Status::kOk;
  });
}

template <typename T>
inline Status RunPocketfftR2C(const std::size_t* shape,
                              std::size_t rank,
                              const T* input,
                              T* output,
                              T scale) noexcept {
  if (input == nullptr || output == nullptr) return Status::kNullPointer;
  if (input == output) return Status::kInvalidArgument;
  std::size_t total = 0u;
  const Status vs = ValidateShape(shape, rank, sizeof(std::complex<T>), total);
  if (vs != Status::kOk) return vs;

  return TranslatePocketfftExceptions([&]() -> Status {
    const pocketfft::shape_t shp_in(shape, shape + rank);
    pocketfft::shape_t shp_out = shp_in;
    shp_out.back() = shp_in.back() / 2u + 1u;
    const pocketfft::stride_t st_in = MakeRowMajorStrides(shp_in, sizeof(T));
    const pocketfft::stride_t st_out = MakeRowMajorStrides(shp_out, sizeof(std::complex<T>));
    const pocketfft::shape_t axes = AllAxes(rank);
    pocketfft::r2c<T>(shp_in, st_in, st_out, axes, pocketfft::FORWARD, input,
                      reinterpret_cast<std::complex<T>*>(output), scale, 1u);
    return Status::kOk;
  });
}

template <typename T>
inline Status RunPocketfftC2R(const std::size_t* shape,
                              std::size_t rank,
                              const T* input,
                              T* output,
                              T scale) noexcept {
  if (input == nullptr || output == nullptr) return Status::kNullPointer;
  if (input == output) return Status::kInvalidArgument;
  std::size_t total = 0u;
  const Status vs = ValidateShape(shape, rank, sizeof(std::complex<T>), total);
  if (vs != Status::kOk) return vs;

  return TranslatePocketfftExceptions([&]() -> Status {
    const pocketfft::shape_t shp_out(shape, shape + rank);
    pocketfft::shape_t shp_in = shp_out;
    shp_in.back() = shp_out.back() / 2u + 1u;
    const pocketfft::stride_t st_in = MakeRowMajorStrides(shp_in, sizeof(std::complex<T>));
    const pocketfft::stride_t st_out = MakeRowMajorStrides(shp_out, sizeof(T));
    const pocketfft::shape_t axes = AllAxes(rank);
    pocketfft::c2r<T>(shp_out, st_in, st_out, axes, pocketfft::BACKWARD,
                      reinterpret_cast<const std::complex<T>*>(input), output, scale, 1u);
    return Status::kOk;
  });
}

template <typename T>
inline Status RunPocketfftDct(const std::size_t* shape,
                              std::size_t rank,
                              DctType type,
                              const T* input,
                              T* output,
                              bool ortho,
                              T scale) noexcept {
  if (!is_dct_type(type)) return Status::kInvalidArgument;
  if (input == nullptr || output == nullptr) return Status::kNullPointer;
  std::size_t total = 0u;
  const Status vs = ValidateShape(shape, rank, sizeof(T), total);
  if (vs != Status::kOk) return vs;
  if (type == DctType::kI) {
    for (std::size_t i = 0u; i < rank; ++i) {
      if (shape[i] < 2u) return Status::kInvalidSize;
    }
  }

  return TranslatePocketfftExceptions([&]() -> Status {
    const pocketfft::shape_t shp(shape, shape + rank);
    const pocketfft::stride_t st = MakeRowMajorStrides(shp, sizeof(T));
    const pocketfft::shape_t axes = AllAxes(rank);
    pocketfft::dct<T>(shp, st, st, axes, static_cast<int>(type), input, output, scale, ortho, 1u);
    return Status::kOk;
  });
}

template <typename T>
inline Status RunPocketfftDst(const std::size_t* shape,
                              std::size_t rank,
                              DstType type,
                              const T* input,
                              T* output,
                              bool ortho,
                              T scale) noexcept {
  if (!is_dst_type(type)) return Status::kInvalidArgument;
  if (input == nullptr || output == nullptr) return Status::kNullPointer;
  std::size_t total = 0u;
  const Status vs = ValidateShape(shape, rank, sizeof(T), total);
  if (vs != Status::kOk) return vs;

  return TranslatePocketfftExceptions([&]() -> Status {
    const pocketfft::shape_t shp(shape, shape + rank);
    const pocketfft::stride_t st = MakeRowMajorStrides(shp, sizeof(T));
    const pocketfft::shape_t axes = AllAxes(rank);
    pocketfft::dst<T>(shp, st, st, axes, static_cast<int>(type), input, output, scale, ortho, 1u);
    return Status::kOk;
  });
}

template <typename T>
inline Status RunPocketfftHartley(const std::size_t* shape,
                                  std::size_t rank,
                                  const T* input,
                                  T* output,
                                  HartleyMode mode,
                                  T scale) noexcept {
  if (!is_hartley_mode(mode)) return Status::kInvalidArgument;
  if (input == nullptr || output == nullptr) return Status::kNullPointer;
  std::size_t total = 0u;
  const Status vs = ValidateShape(shape, rank, sizeof(T), total);
  if (vs != Status::kOk) return vs;

  return TranslatePocketfftExceptions([&]() -> Status {
    const pocketfft::shape_t shp(shape, shape + rank);
    const pocketfft::stride_t st = MakeRowMajorStrides(shp, sizeof(T));
    const pocketfft::shape_t axes = AllAxes(rank);
    if (mode == HartleyMode::kSeparable) {
      pocketfft::r2r_separable_fht<T>(shp, st, st, axes, input, output, scale, 1u);
    } else {
      pocketfft::r2r_genuine_fht<T>(shp, st, st, axes, input, output, scale, 1u);
    }
    return Status::kOk;
  });
}

}  // namespace detail
}  // namespace ext
}  // namespace hwymypffft
