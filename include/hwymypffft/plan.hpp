// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "hwymypffft/error.hpp"
#include "hwymypffft/spectrum.hpp"

namespace hwymypffft {

enum class Direction : std::uint8_t {
  kForward = 0,
  kBackward = 1,
};

enum class TransformKind : std::uint8_t {
  kReal = 0,
  kComplex = 1,
};

// Smallest complex size; a real transform starts at 32.
inline constexpr std::size_t kMinTransformSize = 16;
inline constexpr std::size_t kMaxTransformSize = (std::size_t{1} << 26);
static_assert(static_cast<std::uint64_t>(kMaxTransformSize) <= SpectrumLayoutTag::kMaxSizeN);

[[nodiscard]] constexpr bool is_valid_transform_size(std::size_t n,
                                                     TransformKind kind) noexcept {
  if (kind != TransformKind::kReal && kind != TransformKind::kComplex) {
    return false;
  }
  if (n < kMinTransformSize || n > kMaxTransformSize) {
    return false;
  }
  // PFFFT requires N to be a multiple of 32 for real transforms and 16 for
  // complex transforms, with prime factors only in {2, 3, 5}.
  const std::size_t required_multiple = (kind == TransformKind::kReal) ? 32u : 16u;
  if ((n % required_multiple) != 0) {
    return false;
  }
  std::size_t rem = n;
  while ((rem % 2u) == 0u) rem /= 2u;
  while ((rem % 3u) == 0u) rem /= 3u;
  while ((rem % 5u) == 0u) rem /= 5u;
  return rem == 1u;
}

// Smallest native 5-smooth transform size >= min_n (<= kMaxTransformSize), or 0
// if kind is invalid or no valid size fits within kMaxTransformSize.
[[nodiscard]] constexpr std::size_t next_valid_transform_size(std::size_t min_n,
                                                              TransformKind kind) noexcept {
  if (kind != TransformKind::kReal && kind != TransformKind::kComplex) {
    return 0u;
  }
  const std::size_t required_multiple = (kind == TransformKind::kReal) ? 32u : 16u;
  if (min_n <= required_multiple) {
    return required_multiple;
  }
  if (min_n > kMaxTransformSize) {
    return 0u;
  }
  std::size_t best = kMaxTransformSize + 1u;
  const std::size_t max_base = kMaxTransformSize / required_multiple;
  for (std::size_t p5 = 1u; p5 <= max_base;) {
    for (std::size_t p35 = p5; p35 <= max_base;) {
      std::size_t val = p35 * required_multiple;
      while (val < min_n && val <= kMaxTransformSize / 2u) {
        val *= 2u;
      }
      if (val >= min_n && val <= kMaxTransformSize && val < best) {
        best = val;
      }
      if (p35 > max_base / 3u) break;
      p35 *= 3u;
    }
    if (p5 > max_base / 5u) break;
    p5 *= 5u;
  }
  return (best <= kMaxTransformSize) ? best : 0u;
}

// The name of the Highway target that a plan created now would run on.
[[nodiscard]] const char* dispatched_target_name() noexcept;

template <typename T>
class Plan {
 public:
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                "hwymypffft::Plan<T> supports only float and double");

  struct Impl;

  Plan() noexcept;
  ~Plan() noexcept;

  Plan(Plan&&) noexcept;
  Plan& operator=(Plan&&) noexcept;

  Plan(const Plan&) = delete;
  Plan& operator=(const Plan&) = delete;

  // Fallible factory: allocates aligned twiddle tables and internal scratch once.
  // Never throws; returns Status::kOk and populates `out_plan` on success. On
  // failure `out_plan` is left as it was, so replacing a plan holds both for a
  // moment; assign `Plan{}` first if that peak matters. A bad `kind` is reported
  // before a bad `n`.
  [[nodiscard]] static Status try_create(std::size_t n,
                                         TransformKind kind,
                                         Plan& out_plan) noexcept;

  [[nodiscard]] bool is_valid() const noexcept { return impl_ != nullptr; }
  [[nodiscard]] std::size_t size() const noexcept;
  [[nodiscard]] TransformKind kind() const noexcept;
  [[nodiscard]] std::size_t simd_lanes() const noexcept;
  // True when the size did not allow the target's own width and the plan runs
  // four lanes wide (128-bit float, 256-bit double).
  [[nodiscard]] bool uses_128bit_fallback() const noexcept;
  [[nodiscard]] std::size_t scratch_elements() const noexcept;
  [[nodiscard]] std::size_t alignment_bytes() const noexcept;
  [[nodiscard]] SpectrumLayoutTag spectrum_layout() const noexcept;
  [[nodiscard]] const char* active_target_name() const noexcept;

  [[nodiscard]] UnorderedSpectrumView<T> bind_spectrum(T* buffer) const noexcept {
    return UnorderedSpectrumView<T>{buffer, spectrum_layout()};
  }

  [[nodiscard]] ConstUnorderedSpectrumView<T> bind_spectrum(const T* buffer) const noexcept {
    return ConstUnorderedSpectrumView<T>{buffer, spectrum_layout()};
  }

  // Real-time safe execution entry points (zero heap allocations, noexcept).
  //
  // Argument errors are reported in this order: empty plan (kNullPointer),
  // direction (kInvalidArgument), null data (kNullPointer), spectrum layout
  // (kIncompatibleSpectrum). Nothing is written when one is reported.
  //
  // Thread safety: any number of threads may share one Plan<T>.
  //   - With a `scratch` buffer of their own (scratch_elements() scalars, not
  //     the input or output buffer), transforms never touch shared memory.
  //   - With `scratch` == nullptr (or aliasing input/output), and for in-place
  //     reorder, the work area is on the stack when it is at most 16 KiB. Above
  //     that the call borrows the plan's buffer and returns Status::kPlanBusy,
  //     leaving the output untouched, if another thread holds it. reorder takes
  //     no scratch: with a separate output it never touches shared memory.
  //   - zconvolve_* is stateless (concurrent calls need distinct outputs).
  // Creating, moving or destroying a plan still needs exclusive access.
  [[nodiscard]] Status transform_unordered(const T* input,
                                           UnorderedSpectrumView<T> output,
                                           T* scratch,
                                           Direction dir) const noexcept;

  [[nodiscard]] Status transform_ordered(const T* input,
                                         T* output,
                                         T* scratch,
                                         Direction dir) const noexcept;

  [[nodiscard]] Status reorder(ConstUnorderedSpectrumView<T> input,
                               T* output,
                               Direction dir) const noexcept;

  // Accumulates: out += scale * (dft_a * dft_b) in AoSoA unordered layout.
  [[nodiscard]] Status zconvolve_accumulate(ConstUnorderedSpectrumView<T> dft_a,
                                            ConstUnorderedSpectrumView<T> dft_b,
                                            UnorderedSpectrumView<T> out,
                                            T scale) const noexcept;

  // Overwrites: out = scale * (dft_a * dft_b) in AoSoA unordered layout.
  [[nodiscard]] Status zconvolve_no_accu(ConstUnorderedSpectrumView<T> dft_a,
                                         ConstUnorderedSpectrumView<T> dft_b,
                                         UnorderedSpectrumView<T> out,
                                         T scale) const noexcept;

  // Zero-phase filtering, for real plans (kInvalidArgument otherwise): a
  // linear-phase filter centred at t = 0, its left-hand taps wrapped to the end
  // of the block, has a real spectrum.
  //
  // zconvert_zero_phase keeps the real parts of such a filter's unordered
  // spectrum, scaled by scale / N, and zeroes the imaginary ones; the Nyquist
  // value, which shares a lane with them, is kept. The result is only meaningful
  // to zconvolve_zero_phase. input may be output.
  [[nodiscard]] Status zconvert_zero_phase(ConstUnorderedSpectrumView<T> input,
                                           UnorderedSpectrumView<T> output,
                                           T scale) const noexcept;

  // out = x * zero_phase. With scale == 1 in the conversion, forward, this and
  // backward give the circular convolution at unit gain. All may be the same.
  [[nodiscard]] Status zconvolve_zero_phase(ConstUnorderedSpectrumView<T> x,
                                            ConstUnorderedSpectrumView<T> zero_phase,
                                            UnorderedSpectrumView<T> out) const noexcept;

 private:
  std::unique_ptr<Impl> impl_;
};

extern template class Plan<float>;
extern template class Plan<double>;

}  // namespace hwymypffft
