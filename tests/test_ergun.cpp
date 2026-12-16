// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// O(N log N) algebraic FFT verifier (Ergün 1995) + 5 BMOA stress families +
// bit-exact dyadic tone checks across float and double, real and complex.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "hwymypffft/hwymypffft.hpp"

namespace {

constexpr double kTau = 6.283185307179586476925286766559005768;

struct Rng {
  std::uint64_t s;
  explicit Rng(std::uint64_t seed) : s(seed) {}
  std::uint64_t next_u64() {
    s += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  double next_signed() {
    return 2.0 * (static_cast<double>(next_u64() >> 11) / static_cast<double>(1ULL << 53)) - 1.0;
  }
};

// 5 BMOA deterministic stress families (scientific-dsp-engineering Gate 2).
enum class StressFamily : int {
  kCancellation = 0,
  kLargeDynamicRange = 1,
  kMixedMagnitude = 2,
  kNearThreshold = 3,
  kStepImpulseNearZero = 4,
};

template <typename T>
std::vector<T> gen_stress_signal(std::size_t n, StressFamily fam, std::uint64_t seed) {
  Rng rng(seed);
  std::vector<T> v(n, T{0});
  const double nf = static_cast<double>(n);
  switch (fam) {
    case StressFamily::kCancellation:
      for (std::size_t i = 0; i < n; ++i) {
        const double base = 1e2 * std::cos(kTau * 3.0 * static_cast<double>(i) / nf);
        const double eps = (std::is_same_v<T, float> ? 1e-4 : 1e-10) * rng.next_signed();
        v[i] = static_cast<T>((i & 1u) ? (-base + eps) : (base + eps));
      }
      break;
    case StressFamily::kLargeDynamicRange:
      for (std::size_t i = 0; i < n; ++i) {
        const double r = rng.next_signed();
        switch (i % 4u) {
          case 0: v[i] = static_cast<T>(1e3 * r); break;
          case 1: v[i] = static_cast<T>(1e-3 * r); break;
          case 2: v[i] = static_cast<T>(1e-6 * r); break;
          default: v[i] = static_cast<T>(r); break;
        }
      }
      break;
    case StressFamily::kMixedMagnitude:
      for (std::size_t i = 0; i < n; ++i) {
        const double t = static_cast<double>(i) / nf;
        v[i] = static_cast<T>(2.5 + 0.7 * std::sin(kTau * t + 0.2) +
                              1e-4 * rng.next_signed());
      }
      break;
    case StressFamily::kNearThreshold: {
      const double scale = std::is_same_v<T, float> ? 1e-18 : 1e-120;
      for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<T>(scale * rng.next_signed());
      break;
    }
    case StressFamily::kStepImpulseNearZero:
      for (std::size_t i = 0; i < n; ++i) {
        v[i] = static_cast<T>((i < n / 2u ? 1.5 : -0.5) + static_cast<double>(i) / nf);
      }
      v[(rng.next_u64() % n)] += static_cast<T>(0.25);
      break;
  }
  return v;
}

double rms_rel_err(const std::vector<double>& dut, const std::vector<double>& ref) {
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < dut.size(); ++i) {
    const double d = dut[i] - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return (den == 0.0) ? std::sqrt(num) : std::sqrt(num / den);
}

template <typename T>
double schatzman_tol(std::size_t n, double factor) {
  const double eps = static_cast<double>(std::numeric_limits<T>::epsilon());
  return factor * eps * std::sqrt(std::log2(static_cast<double>(n)));
}

template <typename T>
bool verify_ergun_complex(std::size_t n) {
  hwymypffft::Plan<T> plan;
  if (hwymypffft::Plan<T>::try_create(n, hwymypffft::TransformKind::kComplex, plan) !=
      hwymypffft::Status::kOk) {
    return false;
  }
  const double tol = schatzman_tol<T>(n, 32.0);

  // 1. Unit impulse: DFT(delta_0) == (1, 0) for all k
  std::vector<T> delta(2u * n, T{0}), out(2u * n, T{0});
  delta[0] = T{1};
  if (plan.transform_ordered(delta.data(), out.data(), nullptr, hwymypffft::Direction::kForward) !=
      hwymypffft::Status::kOk) {
    return false;
  }
  std::vector<double> dut_d(2u * n), ref_d(2u * n, 0.0);
  for (std::size_t k = 0; k < n; ++k) {
    dut_d[2u * k] = static_cast<double>(out[2u * k]);
    dut_d[2u * k + 1u] = static_cast<double>(out[2u * k + 1u]);
    ref_d[2u * k] = 1.0;
  }
  if (rms_rel_err(dut_d, ref_d) > tol) {
    std::fprintf(stderr, "FAIL: Ergun complex impulse N=%zu f%zu\n", n, sizeof(T) * 8u);
    return false;
  }

  // 2. Linearity & 3. Circular Shift across all 5 BMOA stress families
  const T alpha = static_cast<T>(0.73125);
  const T beta = static_cast<T>(-1.1875);
  std::vector<T> fx(2u * n), fy(2u * n), fxy(2u * n), fshift(2u * n);

  for (int fi = 0; fi < 5; ++fi) {
    const auto fam = static_cast<StressFamily>(fi);
    auto x = gen_stress_signal<T>(2u * n, fam, 0x1000ULL + n * 31u + static_cast<std::uint64_t>(fi));
    auto y = gen_stress_signal<T>(2u * n, fam, 0x2000ULL + n * 37u + static_cast<std::uint64_t>(fi));
    std::vector<T> xy(2u * n);
    for (std::size_t i = 0; i < 2u * n; ++i) xy[i] = alpha * x[i] + beta * y[i];

    (void)plan.transform_ordered(x.data(), fx.data(), nullptr, hwymypffft::Direction::kForward);
    (void)plan.transform_ordered(y.data(), fy.data(), nullptr, hwymypffft::Direction::kForward);
    (void)plan.transform_ordered(xy.data(), fxy.data(), nullptr, hwymypffft::Direction::kForward);

    std::vector<double> dut_lin(2u * n), ref_lin(2u * n);
    for (std::size_t i = 0; i < 2u * n; ++i) {
      dut_lin[i] = static_cast<double>(fxy[i]);
      ref_lin[i] = static_cast<double>(alpha) * static_cast<double>(fx[i]) +
                   static_cast<double>(beta) * static_cast<double>(fy[i]);
    }
    const double err_lin = rms_rel_err(dut_lin, ref_lin);
    if (err_lin > tol) {
      std::fprintf(stderr, "FAIL: Ergun complex linearity N=%zu fam=%d f%zu err=%.3e > %.3e\n",
                   n, fi, sizeof(T) * 8u, err_lin, tol);
      return false;
    }

    // Circular shift by +1: x_shift[j] = x[(j + n - 1) % n]
    std::vector<T> x_shift(2u * n);
    for (std::size_t j = 0; j < n; ++j) {
      const std::size_t src = (j + n - 1u) % n;
      x_shift[2u * j] = x[2u * src];
      x_shift[2u * j + 1u] = x[2u * src + 1u];
    }
    (void)plan.transform_ordered(x_shift.data(), fshift.data(), nullptr,
                                 hwymypffft::Direction::kForward);
    std::vector<double> dut_sh(2u * n), ref_sh(2u * n);
    for (std::size_t k = 0; k < n; ++k) {
      dut_sh[2u * k] = static_cast<double>(fshift[2u * k]);
      dut_sh[2u * k + 1u] = static_cast<double>(fshift[2u * k + 1u]);
      const double ang = -kTau * static_cast<double>(k) / static_cast<double>(n);
      const double c = std::cos(ang), s = std::sin(ang);
      const double ar = static_cast<double>(fx[2u * k]);
      const double ai = static_cast<double>(fx[2u * k + 1u]);
      ref_sh[2u * k] = ar * c - ai * s;
      ref_sh[2u * k + 1u] = ar * s + ai * c;
    }
    const double err_sh = rms_rel_err(dut_sh, ref_sh);
    if (err_sh > tol) {
      std::fprintf(stderr, "FAIL: Ergun complex shift N=%zu fam=%d f%zu err=%.3e > %.3e\n",
                   n, fi, sizeof(T) * 8u, err_sh, tol);
      return false;
    }
  }
  return true;
}

template <typename T>
bool verify_ergun_real(std::size_t n) {
  hwymypffft::Plan<T> plan;
  if (hwymypffft::Plan<T>::try_create(n, hwymypffft::TransformKind::kReal, plan) !=
      hwymypffft::Status::kOk) {
    return false;
  }
  const double tol = schatzman_tol<T>(n, 36.0);

  // 1. Unit impulse: [DC=1, Nyq=1, Re(1)=1, Im(1)=0, ...]
  std::vector<T> delta(n, T{0}), out(n, T{0});
  delta[0] = T{1};
  (void)plan.transform_ordered(delta.data(), out.data(), nullptr, hwymypffft::Direction::kForward);
  std::vector<double> dut_d(n), ref_d(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) dut_d[i] = static_cast<double>(out[i]);
  ref_d[0] = 1.0;
  ref_d[1] = 1.0;
  for (std::size_t k = 1u; k < n / 2u; ++k) ref_d[2u * k] = 1.0;
  if (rms_rel_err(dut_d, ref_d) > tol) {
    std::fprintf(stderr, "FAIL: Ergun real impulse N=%zu f%zu\n", n, sizeof(T) * 8u);
    return false;
  }

  const T alpha = static_cast<T>(0.625);
  const T beta = static_cast<T>(-1.375);
  std::vector<T> fx(n), fy(n), fxy(n), fshift(n);

  for (int fi = 0; fi < 5; ++fi) {
    const auto fam = static_cast<StressFamily>(fi);
    auto x = gen_stress_signal<T>(n, fam, 0x3000ULL + n * 41u + static_cast<std::uint64_t>(fi));
    auto y = gen_stress_signal<T>(n, fam, 0x4000ULL + n * 43u + static_cast<std::uint64_t>(fi));
    std::vector<T> xy(n);
    for (std::size_t i = 0; i < n; ++i) xy[i] = alpha * x[i] + beta * y[i];

    (void)plan.transform_ordered(x.data(), fx.data(), nullptr, hwymypffft::Direction::kForward);
    (void)plan.transform_ordered(y.data(), fy.data(), nullptr, hwymypffft::Direction::kForward);
    (void)plan.transform_ordered(xy.data(), fxy.data(), nullptr, hwymypffft::Direction::kForward);

    std::vector<double> dut_lin(n), ref_lin(n);
    for (std::size_t i = 0; i < n; ++i) {
      dut_lin[i] = static_cast<double>(fxy[i]);
      ref_lin[i] = static_cast<double>(alpha) * static_cast<double>(fx[i]) +
                   static_cast<double>(beta) * static_cast<double>(fy[i]);
    }
    const double err_lin = rms_rel_err(dut_lin, ref_lin);
    if (err_lin > tol) {
      std::fprintf(stderr, "FAIL: Ergun real linearity N=%zu fam=%d f%zu err=%.3e > %.3e\n",
                   n, fi, sizeof(T) * 8u, err_lin, tol);
      return false;
    }

    std::vector<T> x_shift(n);
    for (std::size_t j = 0; j < n; ++j) x_shift[j] = x[(j + n - 1u) % n];
    (void)plan.transform_ordered(x_shift.data(), fshift.data(), nullptr,
                                 hwymypffft::Direction::kForward);

    std::vector<double> dut_sh(n), ref_sh(n);
    for (std::size_t i = 0; i < n; ++i) dut_sh[i] = static_cast<double>(fshift[i]);
    ref_sh[0] = static_cast<double>(fx[0]);
    ref_sh[1] = -static_cast<double>(fx[1]);  // exp(-i*pi) = -1 at Nyquist
    for (std::size_t k = 1u; k < n / 2u; ++k) {
      const double ang = -kTau * static_cast<double>(k) / static_cast<double>(n);
      const double c = std::cos(ang), s = std::sin(ang);
      const double ar = static_cast<double>(fx[2u * k]);
      const double ai = static_cast<double>(fx[2u * k + 1u]);
      ref_sh[2u * k] = ar * c - ai * s;
      ref_sh[2u * k + 1u] = ar * s + ai * c;
    }
    const double err_sh = rms_rel_err(dut_sh, ref_sh);
    if (err_sh > tol) {
      std::fprintf(stderr, "FAIL: Ergun real shift N=%zu fam=%d f%zu err=%.3e > %.3e\n",
                   n, fi, sizeof(T) * 8u, err_sh, tol);
      return false;
    }
  }
  return true;
}

// Bit-exact dyadic tones on power-of-two sizes where twiddles are in {+1,-1,+i,-i}.
template <typename T>
bool verify_dyadic_bit_exact(std::size_t n) {
  hwymypffft::Plan<T> plan;
  if (hwymypffft::Plan<T>::try_create(n, hwymypffft::TransformKind::kComplex, plan) !=
      hwymypffft::Status::kOk) {
    return false;
  }
  std::vector<T> inp(2u * n), out(2u * n);
  for (std::size_t k : {std::size_t{0}, n / 4u, n / 2u, 3u * (n / 4u)}) {
    const std::size_t q = (k * 4u) / n;
    for (std::size_t idx = 0; idx < n; ++idx) {
      const std::size_t ph = (q * idx) & 3u;
      inp[2u * idx] = (ph == 0u) ? T{1} : (ph == 2u ? T{-1} : T{0});
      inp[2u * idx + 1u] = (ph == 1u) ? T{1} : (ph == 3u ? T{-1} : T{0});
    }
    (void)plan.transform_ordered(inp.data(), out.data(), nullptr, hwymypffft::Direction::kForward);
    for (std::size_t bin = 0; bin < n; ++bin) {
      const T exp_re = (bin == k) ? static_cast<T>(n) : T{0};
      if (out[2u * bin] != exp_re || out[2u * bin + 1u] != T{0}) {
        std::fprintf(stderr, "FAIL: dyadic bit-exact N=%zu k=%zu bin=%zu got=(%.17g, %.17g)\n",
                     n, k, bin, static_cast<double>(out[2u * bin]),
                     static_cast<double>(out[2u * bin + 1u]));
        return false;
      }
    }
  }
  return true;
}

}  // namespace

int main() {
  const std::size_t sizes[] = {
      32, 64, 96, 128, 160, 192, 256, 384, 480, 512, 1024, 2048, 4096, 16384, 65536};
  for (std::size_t n : sizes) {
    if (!verify_ergun_complex<float>(n) || !verify_ergun_complex<double>(n) ||
        !verify_ergun_real<float>(n) || !verify_ergun_real<double>(n)) {
      return 1;
    }
  }
  for (std::size_t n : {std::size_t{32}, std::size_t{64}, std::size_t{256},
                        std::size_t{1024}, std::size_t{4096}}) {
    if (!verify_dyadic_bit_exact<float>(n) || !verify_dyadic_bit_exact<double>(n)) {
      return 1;
    }
  }
  std::printf("All Ergun O(N log N) algebraic, 5-family BMOA stress & dyadic bit-exact tests passed.\n");
  return 0;
}
