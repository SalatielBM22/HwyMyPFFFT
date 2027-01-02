// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
#pragma once

#include <cstdint>

namespace hwymypffft {

enum class Status : std::uint8_t {
  kOk = 0,
  kInvalidSize = 1,
  kNullPointer = 2,
  kInsufficientScratch = 3,
  kMisalignedBuffer = 4,
  kIncompatibleSpectrum = 5,
  kAllocationFailed = 6,
  kNotImplemented = 7,
  kPlanBusy = 8,
  kInvalidArgument = 9,
  kInternalError = 10,
};

[[nodiscard]] constexpr const char* status_message(Status status) noexcept {
  switch (status) {
    case Status::kOk:
      return "ok";
    case Status::kInvalidSize:
      return "invalid transform size (N <= 2^26 with factors in {2, 3, 5}; a multiple of 32 if real, 16 if complex)";
    case Status::kNullPointer:
      return "null buffer pointer";
    case Status::kInsufficientScratch:
      return "scratch buffer smaller than plan.scratch_elements()";
    case Status::kMisalignedBuffer:
      return "internal or scratch buffer alignment requirement not met";
    case Status::kIncompatibleSpectrum:
      return "unordered spectrum metadata does not match target plan";
    case Status::kAllocationFailed:
      return "aligned memory allocation failed";
    case Status::kNotImplemented:
      return "kernel stage pending port from marton78/pffft";
    case Status::kPlanBusy:
      return "another thread is using the plan's internal buffer; pass your own scratch, or reorder into a separate output";
    case Status::kInvalidArgument:
      return "transform kind or direction is not one of the enumerators";
    case Status::kInternalError:
      return "unexpected internal backend error";
  }
  return "unknown status";
}

}  // namespace hwymypffft
