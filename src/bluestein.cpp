// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Zero-allocation real-time arbitrary-length 1D DFT/RFFT over Highway Plan<T>:
// native 5-smooth delegation, mixed Smooth x Prime Cooley-Tukey with fused
// twiddle-chirp (Knopp et al. 2026, 2612.00427v1, lines 1558-1594), pure
// Bluestein over unordered Plan<T> + zconvolve_no_accu, and half-size even /
// Hermitian odd real transforms.

#include "hwymypffft/bluestein.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <memory>
#include <new>

#include <hwy/aligned_allocator.h>
#include <hwy/base.h>

#include "src/bluestein_math.hpp"
#include "src/bluestein_real.hpp"

namespace hwymypffft {
namespace {

constexpr std::size_t kStackScratchBytes = 16u * 1024u;
constexpr std::size_t k4KColorBytes = 256u;

constexpr bool is_direction(Direction dir) noexcept {
  return dir == Direction::kForward || dir == Direction::kBackward;
}

template <typename T, typename Fn>
HWY_NOINLINE Status with_stack_scratch(const Fn& fn) noexcept {
  alignas(64) T buffer[kStackScratchBytes / sizeof(T)];
  return fn(buffer);
}

template <typename T, typename Fn>
Status with_internal_scratch(std::size_t count,
                             std::atomic_flag& busy,
                             T* plan_buffer,
                             const Fn& fn) noexcept {
  if (count == 0u) {
    return fn(nullptr);
  }
  if (count * sizeof(T) <= kStackScratchBytes) {
    return with_stack_scratch<T>(fn);
  }
  if (busy.test_and_set(std::memory_order_acquire)) {
    return Status::kPlanBusy;
  }
  const Status st = fn(plan_buffer);
  busy.clear(std::memory_order_release);
  return st;
}

enum class Strategy : std::uint8_t {
  kTrivial = 0,          // N == 1 (real/complex) or N == 2 (real)
  kNativeFast = 1,       // Direct delegation to native 5-smooth Plan<T>
  kPureBluestein = 2,    // Complex Bluestein of length N via M >= 2*N - 1
  kSmoothPrime = 3,      // Complex N = s * q (s native 5-smooth, q > 1)
  kRealEvenHalf = 4,     // Real even N = 2 * H via GeneralPlan<T>(H, kComplex)
  kRealOddEmbed = 5,     // Real odd N >= 3 via GeneralPlan<T>(N, kComplex)
};

// Populates chirp[0..2q-1] (exp(-i*pi*n^2/q)) and precomputes the unordered
// spectrum b_unordered[0..2M-1] of the conjugate wrap-around filter
// b[n] = b[M-n] = exp(+i*pi*n^2/q) using m_plan.
template <typename T>
Status InitBluesteinTables(std::size_t q,
                           std::size_t m,
                           const Plan<T>& m_plan,
                           hwy::AlignedFreeUniquePtr<T[]>& chirp_out,
                           hwy::AlignedFreeUniquePtr<T[]>& b_unordered_out) noexcept {
  chirp_out = hwy::AllocateAligned<T>(2u * q);
  b_unordered_out = hwy::AllocateAligned<T>(2u * m);
  auto b_time = hwy::AllocateAligned<T>(2u * m);
  auto work = hwy::AllocateAligned<T>(2u * m);
  if (!chirp_out || !b_unordered_out || !b_time || !work) {
    return Status::kAllocationFailed;
  }

  std::memset(b_time.get(), 0, 2u * m * sizeof(T));
  for (std::size_t n = 0u; n < q; ++n) {
    T cr{};
    T ci{};
    detail::BluesteinChirp<T>(n, q, cr, ci);
    chirp_out[2u * n] = cr;
    chirp_out[2u * n + 1u] = ci;
    // Convolution kernel is conjugate of forward chirp: exp(+i*pi*n^2/q).
    b_time[2u * n] = cr;
    b_time[2u * n + 1u] = -ci;
    if (n > 0u) {
      b_time[2u * (m - n)] = cr;
      b_time[2u * (m - n) + 1u] = -ci;
    }
  }

  return m_plan.transform_unordered(
      b_time.get(), m_plan.bind_spectrum(b_unordered_out.get()), work.get(), Direction::kForward);
}

template <typename T>
inline void ComplexMulStore(T ar, T ai, T br, T bi, T& out_r, T& out_i) noexcept {
  out_r = ar * br - ai * bi;
  out_i = ar * bi + ai * br;
}

}  // namespace

template <typename T>
struct GeneralPlan<T>::Impl {
  std::size_t n = 0u;
  TransformKind kind = TransformKind::kReal;
  Strategy strategy = Strategy::kTrivial;
  std::size_t s_smooth = 0u;
  std::size_t q_prime = 0u;
  std::size_t m_padded = 0u;
  std::size_t scratch_count = 0u;

  Plan<T> native_plan;  // Used by kNativeFast and Stage 1 of kSmoothPrime
  Plan<T> m_plan;       // Padded Bluestein complex plan (size m_padded)
  GeneralPlan<T> sub_complex;  // Used by kRealEvenHalf (H) and kRealOddEmbed (N)

  hwy::AlignedFreeUniquePtr<T[]> chirp;          // 2*q scalars: exp(-i*pi*n^2/q)
  hwy::AlignedFreeUniquePtr<T[]> b_unordered;    // 2*M scalars: DFT_M(conj(chirp))
  hwy::AlignedFreeUniquePtr<T[]> fused_twiddle;  // 2*N scalars for kSmoothPrime: C[n2 * s + k1]
  hwy::AlignedFreeUniquePtr<T[]> real_twiddle;   // 2*(H/2 + 1) scalars for kRealEvenHalf
  hwy::AlignedFreeUniquePtr<T[]> scratch_storage;
  T* scratch_ptr = nullptr;
  std::atomic_flag scratch_busy;

  Status RunPureBluestein(const T* input, T* output, T* work, Direction dir) const noexcept {
    const std::size_t q = n;
    const std::size_t m = m_padded;
    T* work_a = work;
    T* spec_a = work + 2u * m;
    T* m_scratch = work + 4u * m;
    const T* c = chirp.get();
    const bool backward = (dir == Direction::kBackward);

    for (std::size_t i = 0u; i < q; ++i) {
      const T xr = input[2u * i];
      const T xi = backward ? -input[2u * i + 1u] : input[2u * i + 1u];
      ComplexMulStore(xr, xi, c[2u * i], c[2u * i + 1u], work_a[2u * i], work_a[2u * i + 1u]);
    }
    if (m > q) {
      std::memset(work_a + 2u * q, 0, 2u * (m - q) * sizeof(T));
    }

    Status st = m_plan.transform_unordered(
        work_a, m_plan.bind_spectrum(spec_a), m_scratch, Direction::kForward);
    if (st != Status::kOk) return st;

    const T inv_m = T{1} / static_cast<T>(m);
    st = m_plan.zconvolve_no_accu(
        m_plan.bind_spectrum(static_cast<const T*>(spec_a)),
        m_plan.bind_spectrum(static_cast<const T*>(b_unordered.get())),
        m_plan.bind_spectrum(spec_a), inv_m);
    if (st != Status::kOk) return st;

    st = m_plan.transform_unordered(
        spec_a, m_plan.bind_spectrum(work_a), m_scratch, Direction::kBackward);
    if (st != Status::kOk) return st;

    for (std::size_t k = 0u; k < q; ++k) {
      T yr{};
      T yi{};
      ComplexMulStore(work_a[2u * k], work_a[2u * k + 1u], c[2u * k], c[2u * k + 1u], yr, yi);
      output[2u * k] = yr;
      output[2u * k + 1u] = backward ? -yi : yi;
    }
    return Status::kOk;
  }

  Status RunSmoothPrime(const T* input, T* output, T* work, Direction dir) const noexcept {
    const std::size_t s = s_smooth;
    const std::size_t q = q_prime;
    const std::size_t m = m_padded;
    const bool backward = (dir == Direction::kBackward);

    T* y_buf = work;  // Transposed Y[k1 * q + n2], 2*N scalars
    T* tail = work + 2u * n;
    T* line_in = tail;
    T* line_out = tail + 2u * s;
    T* s_scratch = tail + 4u * s;
    const T* fused = fused_twiddle.get();

    // Stage 1: peel smooth part s off q interleaved lines + fused twiddle-chirp.
    for (std::size_t n2 = 0u; n2 < q; ++n2) {
      for (std::size_t n1 = 0u; n1 < s; ++n1) {
        const std::size_t idx = q * n1 + n2;
        line_in[2u * n1] = input[2u * idx];
        line_in[2u * n1 + 1u] = backward ? -input[2u * idx + 1u] : input[2u * idx + 1u];
      }
      const Status st =
          native_plan.transform_ordered(line_in, line_out, s_scratch, Direction::kForward);
      if (st != Status::kOk) return st;

      const T* c_row = fused + 2u * (n2 * s);
      for (std::size_t k1 = 0u; k1 < s; ++k1) {
        const std::size_t dst = k1 * q + n2;
        ComplexMulStore(line_out[2u * k1], line_out[2u * k1 + 1u],
                        c_row[2u * k1], c_row[2u * k1 + 1u],
                        y_buf[2u * dst], y_buf[2u * dst + 1u]);
      }
    }

    // Stage 2: s length-q Bluestein convolutions via unordered m_plan.
    T* work_m = tail;
    T* spec_m = tail + 2u * m;
    T* m_scratch = tail + 4u * m;
    const T* c = chirp.get();
    const T inv_m = T{1} / static_cast<T>(m);

    for (std::size_t k1 = 0u; k1 < s; ++k1) {
      const T* src = y_buf + 2u * (k1 * q);
      std::memcpy(work_m, src, 2u * q * sizeof(T));
      if (m > q) {
        std::memset(work_m + 2u * q, 0, 2u * (m - q) * sizeof(T));
      }

      Status st = m_plan.transform_unordered(
          work_m, m_plan.bind_spectrum(spec_m), m_scratch, Direction::kForward);
      if (st != Status::kOk) return st;

      st = m_plan.zconvolve_no_accu(
          m_plan.bind_spectrum(static_cast<const T*>(spec_m)),
          m_plan.bind_spectrum(static_cast<const T*>(b_unordered.get())),
          m_plan.bind_spectrum(spec_m), inv_m);
      if (st != Status::kOk) return st;

      st = m_plan.transform_unordered(
          spec_m, m_plan.bind_spectrum(work_m), m_scratch, Direction::kBackward);
      if (st != Status::kOk) return st;

      for (std::size_t k2 = 0u; k2 < q; ++k2) {
        T yr{};
        T yi{};
        ComplexMulStore(work_m[2u * k2], work_m[2u * k2 + 1u], c[2u * k2], c[2u * k2 + 1u], yr, yi);
        const std::size_t dst = s * k2 + k1;
        output[2u * dst] = yr;
        output[2u * dst + 1u] = backward ? -yi : yi;
      }
    }
    return Status::kOk;
  }
};

template <typename T>
GeneralPlan<T>::GeneralPlan() noexcept = default;

template <typename T>
GeneralPlan<T>::~GeneralPlan() noexcept = default;

template <typename T>
GeneralPlan<T>::GeneralPlan(GeneralPlan&&) noexcept = default;

template <typename T>
GeneralPlan<T>& GeneralPlan<T>::operator=(GeneralPlan&&) noexcept = default;

template <typename T>
Status GeneralPlan<T>::try_create(std::size_t n,
                                  TransformKind kind,
                                  GeneralPlan& out_plan) noexcept {
  if (kind != TransformKind::kReal && kind != TransformKind::kComplex) {
    return Status::kInvalidArgument;
  }
  if (!is_valid_general_transform_size(n, kind)) {
    return Status::kInvalidSize;
  }

  auto impl = std::unique_ptr<Impl>(new (std::nothrow) Impl());
  if (!impl) {
    return Status::kAllocationFailed;
  }
  impl->n = n;
  impl->kind = kind;

  if (n == 1u || (kind == TransformKind::kReal && n == 2u)) {
    impl->strategy = Strategy::kTrivial;
    impl->scratch_count = 0u;
  } else if (is_valid_transform_size(n, kind)) {
    impl->strategy = Strategy::kNativeFast;
    const Status st = Plan<T>::try_create(n, kind, impl->native_plan);
    if (st != Status::kOk) return st;
    // Real C2R requires a separate packed buffer (n scalars) alongside Plan's work (n scalars)
    // so const input is never mutated and transform_ordered never aliases input/scratch.
    impl->scratch_count =
        (kind == TransformKind::kReal) ? (2u * n) : impl->native_plan.scratch_elements();
  } else if (kind == TransformKind::kReal) {
    if ((n % 2u) == 0u) {
      impl->strategy = Strategy::kRealEvenHalf;
      const std::size_t h = n / 2u;
      const Status st = GeneralPlan<T>::try_create(h, TransformKind::kComplex, impl->sub_complex);
      if (st != Status::kOk) return st;
      impl->s_smooth = impl->sub_complex.impl_->s_smooth;
      impl->q_prime = impl->sub_complex.impl_->q_prime;
      impl->m_padded = impl->sub_complex.impl_->m_padded;

      const std::size_t tw_bins = h / 2u + 1u;
      impl->real_twiddle = hwy::AllocateAligned<T>(2u * tw_bins);
      if (!impl->real_twiddle) return Status::kAllocationFailed;
      for (std::size_t k = 0u; k < tw_bins; ++k) {
        double c = 1.0;
        double s = 0.0;
        detail::CosSin2Pi<double>(static_cast<std::int64_t>(k), static_cast<std::int64_t>(n), c, s);
        impl->real_twiddle[2u * k] = static_cast<T>(c);
        impl->real_twiddle[2u * k + 1u] = static_cast<T>(s);
      }
      impl->scratch_count = n + impl->sub_complex.scratch_elements();
    } else {
      impl->strategy = Strategy::kRealOddEmbed;
      const Status st = GeneralPlan<T>::try_create(n, TransformKind::kComplex, impl->sub_complex);
      if (st != Status::kOk) return st;
      impl->s_smooth = impl->sub_complex.impl_->s_smooth;
      impl->q_prime = impl->sub_complex.impl_->q_prime;
      impl->m_padded = impl->sub_complex.impl_->m_padded;
      impl->scratch_count = 4u * n + impl->sub_complex.scratch_elements();
    }
  } else {
    // Arbitrary complex N (not native 5-smooth, N > 1).
    const detail::SmoothPrimeSplit sp = detail::ExtractSmoothPrime(n);
    if (sp.is_smooth_prime) {
      impl->strategy = Strategy::kSmoothPrime;
      impl->s_smooth = sp.smooth;
      impl->q_prime = sp.prime;
      impl->m_padded = next_valid_transform_size(2u * sp.prime - 1u, TransformKind::kComplex);
      if (impl->m_padded == 0u) return Status::kInvalidSize;

      Status st = Plan<T>::try_create(sp.smooth, TransformKind::kComplex, impl->native_plan);
      if (st != Status::kOk) return st;
      st = Plan<T>::try_create(impl->m_padded, TransformKind::kComplex, impl->m_plan);
      if (st != Status::kOk) return st;

      st = InitBluesteinTables<T>(sp.prime, impl->m_padded, impl->m_plan,
                                  impl->chirp, impl->b_unordered);
      if (st != Status::kOk) return st;

      impl->fused_twiddle = hwy::AllocateAligned<T>(2u * n);
      if (!impl->fused_twiddle) return Status::kAllocationFailed;
      for (std::size_t n2 = 0u; n2 < sp.prime; ++n2) {
        for (std::size_t k1 = 0u; k1 < sp.smooth; ++k1) {
          const std::size_t idx = n2 * sp.smooth + k1;
          detail::FusedTwiddleChirp<T>(n2, k1, sp.smooth, n,
                                       impl->fused_twiddle[2u * idx],
                                       impl->fused_twiddle[2u * idx + 1u]);
        }
      }
      impl->scratch_count = 2u * n + std::max(6u * sp.smooth, 6u * impl->m_padded);
    } else {
      impl->strategy = Strategy::kPureBluestein;
      impl->q_prime = n;
      impl->m_padded = next_valid_transform_size(2u * n - 1u, TransformKind::kComplex);
      if (impl->m_padded == 0u) return Status::kInvalidSize;

      Status st = Plan<T>::try_create(impl->m_padded, TransformKind::kComplex, impl->m_plan);
      if (st != Status::kOk) return st;

      st = InitBluesteinTables<T>(n, impl->m_padded, impl->m_plan,
                                  impl->chirp, impl->b_unordered);
      if (st != Status::kOk) return st;
      impl->scratch_count = 6u * impl->m_padded;
    }
  }

  if (impl->scratch_count * sizeof(T) > kStackScratchBytes) {
    const std::size_t color_elems = k4KColorBytes / sizeof(T);
    impl->scratch_storage = hwy::AllocateAligned<T>(impl->scratch_count + color_elems);
    if (!impl->scratch_storage) {
      return Status::kAllocationFailed;
    }
    impl->scratch_ptr = impl->scratch_storage.get() + color_elems;
  }

  out_plan.impl_ = std::move(impl);
  return Status::kOk;
}

template <typename T>
std::size_t GeneralPlan<T>::size() const noexcept {
  return impl_ ? impl_->n : 0u;
}

template <typename T>
TransformKind GeneralPlan<T>::kind() const noexcept {
  return impl_ ? impl_->kind : TransformKind::kReal;
}

template <typename T>
std::size_t GeneralPlan<T>::input_elements(Direction dir) const noexcept {
  if (!impl_ || !is_direction(dir)) return 0u;
  if (impl_->kind == TransformKind::kComplex) return 2u * impl_->n;
  return (dir == Direction::kForward) ? impl_->n : (2u * (impl_->n / 2u + 1u));
}

template <typename T>
std::size_t GeneralPlan<T>::output_elements(Direction dir) const noexcept {
  if (!impl_ || !is_direction(dir)) return 0u;
  if (impl_->kind == TransformKind::kComplex) return 2u * impl_->n;
  return (dir == Direction::kForward) ? (2u * (impl_->n / 2u + 1u)) : impl_->n;
}

template <typename T>
std::size_t GeneralPlan<T>::scratch_elements() const noexcept {
  return impl_ ? impl_->scratch_count : 0u;
}

template <typename T>
std::size_t GeneralPlan<T>::alignment_bytes() const noexcept {
  return HWY_ALIGNMENT;
}

template <typename T>
bool GeneralPlan<T>::uses_native_fast_path() const noexcept {
  return impl_ && impl_->strategy == Strategy::kNativeFast;
}

template <typename T>
bool GeneralPlan<T>::uses_smooth_prime_factorization() const noexcept {
  if (!impl_) return false;
  if (impl_->strategy == Strategy::kSmoothPrime) return true;
  if (impl_->strategy == Strategy::kRealEvenHalf || impl_->strategy == Strategy::kRealOddEmbed) {
    return impl_->sub_complex.uses_smooth_prime_factorization();
  }
  return false;
}

template <typename T>
std::size_t GeneralPlan<T>::bluestein_padded_size() const noexcept {
  return impl_ ? impl_->m_padded : 0u;
}

template <typename T>
Status GeneralPlan<T>::transform(const T* input,
                                 T* output,
                                 T* scratch,
                                 Direction dir) const noexcept {
  if (!impl_) return Status::kNullPointer;
  if (!is_direction(dir)) return Status::kInvalidArgument;
  if (input == nullptr || output == nullptr) return Status::kNullPointer;

  const auto run = [&](T* work) noexcept -> Status {
    switch (impl_->strategy) {
      case Strategy::kTrivial:
        if (impl_->kind == TransformKind::kComplex) {
          output[0] = input[0];
          output[1] = input[1];
        } else if (impl_->n == 1u) {
          output[0] = input[0];
          if (dir == Direction::kForward) output[1] = T{0};
        } else {
          // Real N == 2
          if (dir == Direction::kForward) {
            const T a = input[0];
            const T b = input[1];
            output[0] = a + b;
            output[1] = T{0};
            output[2] = a - b;
            output[3] = T{0};
          } else {
            const T dc = input[0];
            const T nyq = input[2];
            output[0] = dc + nyq;
            output[1] = dc - nyq;
          }
        }
        return Status::kOk;

      case Strategy::kNativeFast:
        if (impl_->kind == TransformKind::kComplex) {
          return impl_->native_plan.transform_ordered(input, output, work, dir);
        }
        if (dir == Direction::kForward) {
          const Status st =
              impl_->native_plan.transform_ordered(input, output, work, Direction::kForward);
          if (st != Status::kOk) return st;
          const T nyq = output[1];
          output[1] = T{0};
          output[impl_->n] = nyq;
          output[impl_->n + 1u] = T{0};
          return Status::kOk;
        } else {
          // C2R: pack Hermitian input into scratch[0..n-1] without mutating const input,
          // and pass scratch[n..2n-1] as non-aliasing Plan work buffer.
          T* packed = work;
          T* plan_work = work + impl_->n;
          packed[0] = input[0];
          packed[1] = input[impl_->n];
          std::memcpy(packed + 2u, input + 2u, (impl_->n - 2u) * sizeof(T));
          return impl_->native_plan.transform_ordered(packed, output, plan_work, Direction::kBackward);
        }

      case Strategy::kPureBluestein:
        return impl_->RunPureBluestein(input, output, work, dir);

      case Strategy::kSmoothPrime:
        return impl_->RunSmoothPrime(input, output, work, dir);

      case Strategy::kRealEvenHalf:
        return detail::RunRealEvenHalf(impl_->n, impl_->sub_complex, impl_->real_twiddle.get(),
                                       input, output, work, dir);

      case Strategy::kRealOddEmbed:
        return detail::RunRealOddEmbed(impl_->n, impl_->sub_complex, input, output, work, dir);
    }
    return Status::kInvalidArgument;
  };

  if (scratch != nullptr && scratch != input && scratch != output) {
    return run(scratch);
  }
  return with_internal_scratch<T>(impl_->scratch_count, impl_->scratch_busy, impl_->scratch_ptr,
                                  run);
}

template class GeneralPlan<float>;
template class GeneralPlan<double>;

}  // namespace hwymypffft
