// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Zero-phase convolution: with a filter centred at t = 0 (left-hand taps wrapped
// to the end of the block), forward, zconvert_zero_phase, zconvolve_zero_phase and
// backward give the circular convolution at unit gain, on every compiled target.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <hwy/highway.h>

#include "hwymypffft/hwymypffft.hpp"

namespace {

using hwymypffft::Direction;
using hwymypffft::Plan;
using hwymypffft::Status;
using hwymypffft::TransformKind;

bool check(bool condition, const char* what, std::size_t n = 0) {
  if (!condition) std::printf("FAIL: %s (N=%zu)\n", what, n);
  return condition;
}

// A symmetric low-pass of five taps a side: h[-k] == h[k].
template <typename T>
std::vector<T> centred_filter(std::size_t n) {
  std::vector<T> h(n, T{0});
  h[0] = T(0.5);
  for (std::size_t k = 1; k <= 5; ++k) {
    h[k] = h[n - k] = T(0.25) / static_cast<T>(k * k);
  }
  return h;
}

template <typename T>
std::vector<T> circular_convolution(const std::vector<T>& x, const std::vector<T>& h) {
  const std::size_t n = x.size();
  std::vector<T> y(n);
  for (std::size_t i = 0; i < n; ++i) {
    double sum = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      sum += static_cast<double>(h[j]) * static_cast<double>(x[(i + n - j) % n]);
    }
    y[i] = static_cast<T>(sum);
  }
  return y;
}

template <typename T>
bool close_to(const std::vector<T>& a, const std::vector<T>& b, double tolerance) {
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!(std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])) <= tolerance)) {
      return false;  // NaN fails too
    }
  }
  return true;
}

template <typename T>
bool test_size(std::size_t n, double tolerance) {
  Plan<T> plan;
  if (!check(Plan<T>::try_create(n, TransformKind::kReal, plan) == Status::kOk, "plan", n)) {
    return false;
  }
  std::vector<T> x(n);
  for (std::size_t i = 0; i < n; ++i) x[i] = static_cast<T>((i * 37u % 101u) / 101.0 - 0.5);
  const std::vector<T> h = centred_filter<T>(n);
  // The filter alone does not fix the Nyquist bin: give the signal content there.
  for (std::size_t i = 0; i < n; ++i) x[i] += (i % 2u == 0u) ? T(0.25) : T(-0.25);

  std::vector<T> X(n), H(n), Hzp(n), Y(n), y(n);
  const auto xs = plan.bind_spectrum(X.data());
  bool ok =
      plan.transform_unordered(x.data(), xs, nullptr, Direction::kForward) == Status::kOk &&
      plan.transform_unordered(h.data(), plan.bind_spectrum(H.data()), nullptr,
                               Direction::kForward) == Status::kOk &&
      plan.zconvert_zero_phase(plan.bind_spectrum(static_cast<const T*>(H.data())),
                               plan.bind_spectrum(Hzp.data()), T{1}) == Status::kOk &&
      plan.zconvolve_zero_phase(xs, plan.bind_spectrum(static_cast<const T*>(Hzp.data())),
                                plan.bind_spectrum(Y.data())) == Status::kOk &&
      plan.transform_unordered(Y.data(), plan.bind_spectrum(y.data()), nullptr,
                               Direction::kBackward) == Status::kOk;
  if (!check(ok, "pipeline status", n) ||
      !check(close_to(y, circular_convolution(x, h), tolerance), "circular convolution", n)) {
    return false;
  }

  // In place: the conversion over its input, the product over the signal spectrum.
  const std::vector<T> signal = X;
  ok = plan.zconvert_zero_phase(plan.bind_spectrum(static_cast<const T*>(H.data())),
                                plan.bind_spectrum(H.data()), T{1}) == Status::kOk &&
       plan.zconvolve_zero_phase(xs, plan.bind_spectrum(static_cast<const T*>(H.data())), xs) ==
           Status::kOk;
  if (!check(ok && H == Hzp && X == Y, "in place matches out of place", n)) return false;

  // The product over the filter spectrum, then all three the same.
  std::vector<T> over_filter = Hzp, all = Hzp, squared(n);
  const auto view = [&](std::vector<T>& v) { return plan.bind_spectrum(v.data()); };
  const auto read = [&](const std::vector<T>& v) { return plan.bind_spectrum(v.data()); };
  ok = plan.zconvolve_zero_phase(read(signal), read(over_filter), view(over_filter)) ==
           Status::kOk &&
       plan.zconvolve_zero_phase(read(Hzp), read(Hzp), view(squared)) == Status::kOk &&
       plan.zconvolve_zero_phase(read(all), read(all), view(all)) == Status::kOk;
  return check(ok && over_filter == Y && all == squared, "output over the filter", n);
}

// A filter that is not centred has imaginary parts. The conversion zeroes every
// one and keeps the Nyquist value, which sits among them, scaled like the rest.
template <typename T>
bool test_conversion_layout(std::size_t n, double tolerance) {
  Plan<T> plan;
  if (!check(Plan<T>::try_create(n, TransformKind::kReal, plan) == Status::kOk, "plan", n)) {
    return false;
  }
  std::vector<T> h(n, T{0}), H(n), Hzp(n, T{7});
  h[1] = T(1);
  h[3] = T(-0.5);
  h[n / 4] = T(0.25);
  const T scale = T(3);
  const T* spectrum = H.data();
  if (!check(plan.transform_unordered(h.data(), plan.bind_spectrum(H.data()), nullptr,
                                      Direction::kForward) == Status::kOk &&
                 plan.zconvert_zero_phase(plan.bind_spectrum(spectrum),
                                          plan.bind_spectrum(Hzp.data()), scale) == Status::kOk,
             "conversion status", n)) {
    return false;
  }
  // Blocks of [lanes real | lanes imaginary]; FFTPACK order for one lane.
  const std::size_t lanes = plan.simd_lanes();
  const double factor = static_cast<double>(scale) / static_cast<double>(n);
  bool had_imaginary = false;
  for (std::size_t i = 0; i < n; ++i) {
    const bool nyquist = i == (lanes == 1u ? n - 1u : lanes);
    const bool imaginary =
        !nyquist && (lanes == 1u ? i != 0u && i % 2u == 0u : i % (2u * lanes) >= lanes);
    if (imaginary) {
      had_imaginary = had_imaginary || H[i] != T{0};
      if (!check(Hzp[i] == T{0}, "imaginary part zeroed", n)) return false;
    } else if (!check(std::abs(static_cast<double>(Hzp[i]) - factor * static_cast<double>(H[i])) <=
                          tolerance,
                      "real part scaled", n)) {
      return false;
    }
  }
  return check(had_imaginary, "the filter has imaginary parts", n);
}

template <typename T>
bool test_errors() {
  Plan<T> real_plan, complex_plan, empty;
  if (Plan<T>::try_create(64, TransformKind::kReal, real_plan) != Status::kOk ||
      Plan<T>::try_create(64, TransformKind::kComplex, complex_plan) != Status::kOk) {
    return check(false, "plans");
  }
  std::vector<T> in(128, T{1}), out(128, T{9});
  const std::vector<T> untouched = out;
  const T* cin = in.data();
  bool ok = check(complex_plan.zconvert_zero_phase(complex_plan.bind_spectrum(cin),
                                                   complex_plan.bind_spectrum(out.data()),
                                                   T{1}) == Status::kInvalidArgument,
                  "conversion needs a real plan");
  ok = ok && check(complex_plan.zconvolve_zero_phase(
                       complex_plan.bind_spectrum(cin), complex_plan.bind_spectrum(cin),
                       complex_plan.bind_spectrum(out.data())) == Status::kInvalidArgument,
                   "convolution needs a real plan");
  ok = ok && check(empty.zconvert_zero_phase(real_plan.bind_spectrum(cin),
                                             real_plan.bind_spectrum(out.data()),
                                             T{1}) == Status::kNullPointer,
                   "empty plan");
  ok = ok && check(real_plan.zconvolve_zero_phase(real_plan.bind_spectrum(cin),
                                                  real_plan.bind_spectrum(
                                                      static_cast<const T*>(nullptr)),
                                                  real_plan.bind_spectrum(out.data())) ==
                       Status::kNullPointer,
                   "null filter");
  ok = ok && check(real_plan.zconvert_zero_phase(complex_plan.bind_spectrum(cin),
                                                 real_plan.bind_spectrum(out.data()),
                                                 T{1}) == Status::kIncompatibleSpectrum,
                   "spectrum of another plan");
  return ok && check(out == untouched, "rejected calls leave the output untouched");
}

bool run_on_current_target() {
  for (const std::size_t n : {32u, 64u, 96u, 128u, 160u, 384u, 512u, 1024u}) {
    if (!test_size<float>(n, 1e-4) || !test_size<double>(n, 1e-12) ||
        !test_conversion_layout<float>(n, 1e-6) || !test_conversion_layout<double>(n, 1e-14)) {
      return false;
    }
  }
  return test_errors<float>() && test_errors<double>();
}

}  // namespace

int main() {
  const std::int64_t all_targets = hwy::SupportedTargets();
  for (std::int64_t t = all_targets; t != 0; t &= (t - 1)) {
    hwy::DisableTargets(all_targets & ~(t & -t));
    const bool ok = run_on_current_target();
    hwy::DisableTargets(0);
    if (!ok) return 1;
  }
  std::printf("Zero-phase convolution passed on every supported target.\n");
  return 0;
}
