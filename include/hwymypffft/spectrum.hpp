// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
#pragma once

#include <cstddef>
#include <cstdint>

namespace hwymypffft {

// Identifies the internal AoSoA lane-block layout of an unordered spectrum so
// spectra generated under one plan/ISA width cannot be silently mixed with an
// incompatible plan.
struct SpectrumLayoutTag {
  std::size_t size_n = 0;
  std::size_t simd_lanes = 0;
  bool is_real = false;

  [[nodiscard]] constexpr bool operator==(const SpectrumLayoutTag&) const noexcept = default;
};

template <typename T>
struct UnorderedSpectrumView {
  T* data = nullptr;
  SpectrumLayoutTag layout{};

  [[nodiscard]] constexpr bool is_valid_for(const SpectrumLayoutTag& expected) const noexcept {
    return data != nullptr && layout == expected;
  }
};

template <typename T>
struct ConstUnorderedSpectrumView {
  const T* data = nullptr;
  SpectrumLayoutTag layout{};

  constexpr ConstUnorderedSpectrumView() noexcept = default;
  constexpr ConstUnorderedSpectrumView(const T* ptr, SpectrumLayoutTag tag) noexcept
      : data(ptr), layout(tag) {}
  constexpr ConstUnorderedSpectrumView(UnorderedSpectrumView<T> mutable_view) noexcept
      : data(mutable_view.data), layout(mutable_view.layout) {}

  [[nodiscard]] constexpr bool is_valid_for(const SpectrumLayoutTag& expected) const noexcept {
    return data != nullptr && layout == expected;
  }
};

}  // namespace hwymypffft
