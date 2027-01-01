// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace hwymypffft {

// Identifies the internal AoSoA lane-block layout of an unordered spectrum so
// spectra generated under one plan/ISA width cannot be silently mixed with an
// incompatible plan. Packed into 8 bytes so spectrum views fit in 16 bytes
// (two GP registers on SysV AMD64 and AAPCS64, with no partial-byte STLF).
struct SpectrumLayoutTag {
  static constexpr std::uint64_t kMaxSizeN = (std::uint64_t{1} << 48) - 1u;
  static constexpr std::uint64_t kMaxSimdLanes = (std::uint64_t{1} << 15) - 1u;

  // Bit layout: [63:16] size_n, [15:1] simd_lanes, [0] is_real.
  // Zero is the invalid sentinel (default-constructed or out-of-range inputs).
  std::uint64_t packed = 0;

  constexpr SpectrumLayoutTag() noexcept = default;
  constexpr SpectrumLayoutTag(std::size_t size_n,
                              std::size_t simd_lanes,
                              bool is_real) noexcept {
    const auto n64 = static_cast<std::uint64_t>(size_n);
    const auto lanes64 = static_cast<std::uint64_t>(simd_lanes);
    if (n64 <= kMaxSizeN && lanes64 <= kMaxSimdLanes) {
      packed = (n64 << 16) | (lanes64 << 1) | (is_real ? std::uint64_t{1} : std::uint64_t{0});
    } else {
      packed = 0u;
    }
  }

  [[nodiscard]] constexpr std::size_t size_n() const noexcept {
    return static_cast<std::size_t>(packed >> 16);
  }
  [[nodiscard]] constexpr std::size_t simd_lanes() const noexcept {
    return static_cast<std::size_t>((packed >> 1) & kMaxSimdLanes);
  }
  [[nodiscard]] constexpr bool is_real() const noexcept {
    return (packed & std::uint64_t{1}) != 0u;
  }

  [[nodiscard]] constexpr bool operator==(const SpectrumLayoutTag&) const noexcept = default;
};

template <typename T>
struct UnorderedSpectrumView {
  T* data = nullptr;
  SpectrumLayoutTag layout{};

  [[nodiscard]] constexpr bool is_valid_for(SpectrumLayoutTag expected) const noexcept {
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

  [[nodiscard]] constexpr bool is_valid_for(SpectrumLayoutTag expected) const noexcept {
    return data != nullptr && layout == expected;
  }
};

static_assert(sizeof(SpectrumLayoutTag) == 8u);
static_assert(std::is_trivially_copyable_v<SpectrumLayoutTag>);
static_assert(std::is_standard_layout_v<SpectrumLayoutTag>);
static_assert(sizeof(UnorderedSpectrumView<float>) <= 16u &&
              (sizeof(void*) != 8u || sizeof(UnorderedSpectrumView<float>) == 16u));
static_assert(sizeof(ConstUnorderedSpectrumView<float>) <= 16u &&
              (sizeof(void*) != 8u || sizeof(ConstUnorderedSpectrumView<float>) == 16u));
static_assert(sizeof(UnorderedSpectrumView<double>) <= 16u &&
              (sizeof(void*) != 8u || sizeof(UnorderedSpectrumView<double>) == 16u));
static_assert(sizeof(ConstUnorderedSpectrumView<double>) <= 16u &&
              (sizeof(void*) != 8u || sizeof(ConstUnorderedSpectrumView<double>) == 16u));
static_assert(std::is_trivially_copyable_v<UnorderedSpectrumView<float>>);
static_assert(std::is_trivially_copyable_v<ConstUnorderedSpectrumView<float>>);
static_assert(std::is_trivially_copyable_v<UnorderedSpectrumView<double>>);
static_assert(std::is_trivially_copyable_v<ConstUnorderedSpectrumView<double>>);
static_assert(std::is_standard_layout_v<UnorderedSpectrumView<float>>);
static_assert(std::is_standard_layout_v<ConstUnorderedSpectrumView<float>>);

}  // namespace hwymypffft
