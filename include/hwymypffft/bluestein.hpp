// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
#pragma once

#include <cstddef>
#include <memory>
#include <type_traits>

#include "hwymypffft/error.hpp"
#include "hwymypffft/plan.hpp"

namespace hwymypffft {

// Returns true when GeneralPlan<T> can construct an arbitrary-length plan of
// size n (1 <= n <= kMaxTransformSize) whose internal Bluestein padded size M
// fits within kMaxTransformSize.
[[nodiscard]] constexpr bool is_valid_general_transform_size(std::size_t n,
                                                             TransformKind kind) noexcept {
  if (kind != TransformKind::kReal && kind != TransformKind::kComplex) {
    return false;
  }
  if (n == 0u || n > kMaxTransformSize) {
    return false;
  }
  if (is_valid_transform_size(n, kind)) {
    return true;
  }
  std::size_t cplx_n = n;
  if (kind == TransformKind::kReal) {
    if (n <= 2u) {
      return true;
    }
    if ((n % 2u) == 0u) {
      cplx_n = n / 2u;
    }
  }
  if (cplx_n == 1u || is_valid_transform_size(cplx_n, TransformKind::kComplex)) {
    return true;
  }
  // Extract the largest 5-smooth factor s = 2^a * 3^b * 5^c dividing cplx_n.
  std::size_t q = cplx_n;
  std::size_t pow2 = 0u;
  while ((q % 2u) == 0u) {
    q /= 2u;
    ++pow2;
  }
  while ((q % 3u) == 0u) q /= 3u;
  while ((q % 5u) == 0u) q /= 5u;

  const std::size_t bluestein_len = (pow2 >= 4u && q > 1u) ? q : cplx_n;
  if (bluestein_len > (kMaxTransformSize + 1u) / 2u) {
    return false;
  }
  return next_valid_transform_size(2u * bluestein_len - 1u, TransformKind::kComplex) != 0u;
}

// Arbitrary-length real-time 1D DFT plan (zero heap allocations during
// transform, noexcept, no std::mutex, no std::complex in ABI).
//
// Execution paths chosen automatically at try_create time:
//   - Native 5-smooth fast path: delegates directly to Highway Plan<T>.
//   - Mixed Smooth x Prime (N = s * q, s native 5-smooth >= 16, q > 1):
//     Cooley-Tukey decomposition with fused twiddle-chirp phase and
//     unordered Highway Plan<T> Bluestein convolution of length M >= 2*q - 1.
//   - Pure Bluestein: zero-alloc chirp-z convolution over the smallest valid
//     5-smooth complex Plan<T> of size M >= 2*N - 1.
//   - Real transforms: standard interleaved Hermitian spectrum of N/2 + 1
//     complex pairs (2 * (N/2 + 1) scalars: [Re(0), 0, Re(1), Im(1), ...,
//     Re(N/2), Im(N/2)]). Even sizes use half-size complex reduction; odd sizes
//     use Hermitian embedding. Backward after forward multiplies by N.
template <typename T>
class GeneralPlan {
 public:
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                "hwymypffft::GeneralPlan<T> supports only float and double");

  struct Impl;

  GeneralPlan() noexcept;
  ~GeneralPlan() noexcept;

  GeneralPlan(GeneralPlan&&) noexcept;
  GeneralPlan& operator=(GeneralPlan&&) noexcept;

  GeneralPlan(const GeneralPlan&) = delete;
  GeneralPlan& operator=(const GeneralPlan&) = delete;

  // Fallible factory: performs all allocations up front and never throws.
  // On failure out_plan is left unchanged.
  [[nodiscard]] static Status try_create(std::size_t n,
                                         TransformKind kind,
                                         GeneralPlan& out_plan) noexcept;

  [[nodiscard]] bool is_valid() const noexcept { return impl_ != nullptr; }
  [[nodiscard]] std::size_t size() const noexcept;
  [[nodiscard]] TransformKind kind() const noexcept;
  [[nodiscard]] std::size_t input_elements(Direction dir) const noexcept;
  [[nodiscard]] std::size_t output_elements(Direction dir) const noexcept;
  [[nodiscard]] std::size_t scratch_elements() const noexcept;
  [[nodiscard]] std::size_t alignment_bytes() const noexcept;
  [[nodiscard]] bool uses_native_fast_path() const noexcept;
  [[nodiscard]] bool uses_smooth_prime_factorization() const noexcept;
  [[nodiscard]] std::size_t bluestein_padded_size() const noexcept;

  // Real-time safe execution (zero heap allocations, noexcept).
  //
  // Thread safety matches Plan<T>:
  //   - Pass a caller-owned `scratch` of at least scratch_elements() scalars
  //     (distinct from input and output) for lock-free concurrent execution.
  //   - With `scratch == nullptr` (or aliasing input/output), uses stack up to
  //     16 KiB or borrows the plan's internal buffer (returning Status::kPlanBusy
  //     if contended).
  //   - In-place execution (input == output) is supported provided the buffer
  //     holds at least max(input_elements(dir), output_elements(dir)) scalars.
  [[nodiscard]] Status transform(const T* input,
                                 T* output,
                                 T* scratch,
                                 Direction dir) const noexcept;

 private:
  std::unique_ptr<Impl> impl_;
};

extern template class GeneralPlan<float>;
extern template class GeneralPlan<double>;

}  // namespace hwymypffft
