// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Contract error-path tests, zero-heap-allocation real-time proof, C API
// verification, and Highway Dynamic Dispatch target-switching tests.

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include <hwy/aligned_allocator.h>
#include <hwy/targets.h>

#include "hwymypffft/hwymypffft.hpp"

namespace {

std::atomic<bool> g_count_allocs{false};
std::atomic<std::size_t> g_alloc_count{0};

}  // namespace

#if !defined(__SANITIZE_ADDRESS__)
#if defined(__has_feature)
#if !__has_feature(address_sanitizer)
#define HWYMYPFFFT_OVERRIDE_NEW 1
#endif
#else
#define HWYMYPFFFT_OVERRIDE_NEW 1
#endif
#endif

#if defined(HWYMYPFFFT_OVERRIDE_NEW)
void* operator new(std::size_t sz) {
  if (g_count_allocs.load(std::memory_order_relaxed)) {
    g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
  }
  void* p = std::malloc(sz ? sz : 1u);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#endif

namespace {

bool check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return false;
  }
  return true;
}

bool test_error_contracts() {
  hwymypffft::Plan<float> p;
  if (!check(hwymypffft::Plan<float>::try_create(0, hwymypffft::TransformKind::kReal, p) ==
                 hwymypffft::Status::kInvalidSize, "reject N=0") ||
      !check(hwymypffft::Plan<float>::try_create(16, hwymypffft::TransformKind::kComplex, p) ==
                 hwymypffft::Status::kInvalidSize, "reject N=16 < 32") ||
      !check(hwymypffft::Plan<float>::try_create(48, hwymypffft::TransformKind::kReal, p) ==
                 hwymypffft::Status::kInvalidSize, "reject N=48 for real") ||
      !check(hwymypffft::Plan<float>::try_create(48, hwymypffft::TransformKind::kComplex, p) ==
                 hwymypffft::Status::kOk, "accept N=48 for complex") ||
      !check(hwymypffft::Plan<float>::try_create(70, hwymypffft::TransformKind::kComplex, p) ==
                 hwymypffft::Status::kInvalidSize, "reject prime factor 7") ||
      !check(hwymypffft::Plan<float>::try_create(std::size_t{1} << 27, hwymypffft::TransformKind::kReal, p) ==
                 hwymypffft::Status::kInvalidSize, "reject N > 2^26")) {
    return false;
  }

  // Null pointers & uninitialized plan
  hwymypffft::Plan<float> empty;
  float dummy[64]{};
  if (!check(empty.transform_ordered(dummy, dummy, nullptr, hwymypffft::Direction::kForward) ==
                 hwymypffft::Status::kNullPointer, "uninitialized plan returns kNullPointer") ||
      !check(p.transform_ordered(nullptr, dummy, nullptr, hwymypffft::Direction::kForward) ==
                 hwymypffft::Status::kNullPointer, "null input returns kNullPointer") ||
      !check(p.transform_ordered(dummy, nullptr, nullptr, hwymypffft::Direction::kForward) ==
                 hwymypffft::Status::kNullPointer, "null output returns kNullPointer")) {
    return false;
  }

  // Incompatible UnorderedSpectrumView metadata (size, kind, lanes)
  hwymypffft::Plan<float> p64_real, p128_real, p64_cplx;
  if (!check(hwymypffft::Plan<float>::try_create(64, hwymypffft::TransformKind::kReal, p64_real) ==
                 hwymypffft::Status::kOk, "create p64_real") ||
      !check(hwymypffft::Plan<float>::try_create(128, hwymypffft::TransformKind::kReal, p128_real) ==
                 hwymypffft::Status::kOk, "create p128_real") ||
      !check(hwymypffft::Plan<float>::try_create(64, hwymypffft::TransformKind::kComplex, p64_cplx) ==
                 hwymypffft::Status::kOk, "create p64_cplx")) {
    return false;
  }
  std::vector<float> buf(256, 0.0f);
  if (!check(p64_real.transform_unordered(buf.data(), p128_real.bind_spectrum(buf.data()), nullptr,
                                          hwymypffft::Direction::kForward) ==
                 hwymypffft::Status::kIncompatibleSpectrum, "mismatch size_n") ||
      !check(p64_real.transform_unordered(buf.data(), p64_cplx.bind_spectrum(buf.data()), nullptr,
                                          hwymypffft::Direction::kForward) ==
                 hwymypffft::Status::kIncompatibleSpectrum, "mismatch is_real") ||
      !check(p64_real.zconvolve_accumulate(
                 p64_real.bind_spectrum(static_cast<const float*>(buf.data())),
                 p128_real.bind_spectrum(static_cast<const float*>(buf.data())),
                 p64_real.bind_spectrum(buf.data()), 1.0f) ==
                 hwymypffft::Status::kIncompatibleSpectrum, "zconvolve mismatch")) {
    return false;
  }
  return true;
}

template <typename T>
bool test_zero_heap_allocations() {
  hwymypffft::Plan<T> plan_r, plan_c;
  if (!check(hwymypffft::Plan<T>::try_create(256, hwymypffft::TransformKind::kReal, plan_r) ==
                 hwymypffft::Status::kOk, "RT plan_r") ||
      !check(hwymypffft::Plan<T>::try_create(256, hwymypffft::TransformKind::kComplex, plan_c) ==
                 hwymypffft::Status::kOk, "RT plan_c")) {
    return false;
  }
  std::vector<T> in(512, T{1}), out(512, T{0}), u1(512, T{0}), u2(512, T{0}), uacc(512, T{0});

  g_alloc_count.store(0u, std::memory_order_relaxed);
  g_count_allocs.store(true, std::memory_order_relaxed);

  const bool ok =
      plan_r.transform_ordered(in.data(), out.data(), nullptr, hwymypffft::Direction::kForward) ==
          hwymypffft::Status::kOk &&
      plan_r.transform_ordered(out.data(), in.data(), nullptr, hwymypffft::Direction::kBackward) ==
          hwymypffft::Status::kOk &&
      plan_r.transform_unordered(in.data(), plan_r.bind_spectrum(u1.data()), nullptr,
                                 hwymypffft::Direction::kForward) == hwymypffft::Status::kOk &&
      plan_r.reorder(plan_r.bind_spectrum(static_cast<const T*>(u1.data())), out.data(),
                     hwymypffft::Direction::kForward) == hwymypffft::Status::kOk &&
      plan_r.zconvolve_no_accu(plan_r.bind_spectrum(static_cast<const T*>(u1.data())),
                               plan_r.bind_spectrum(static_cast<const T*>(u1.data())),
                               plan_r.bind_spectrum(uacc.data()), T{0.5}) ==
          hwymypffft::Status::kOk &&
      plan_r.zconvolve_accumulate(plan_r.bind_spectrum(static_cast<const T*>(u1.data())),
                                  plan_r.bind_spectrum(static_cast<const T*>(u1.data())),
                                  plan_r.bind_spectrum(uacc.data()), T{0.5}) ==
          hwymypffft::Status::kOk &&
      plan_c.transform_ordered(in.data(), out.data(), nullptr, hwymypffft::Direction::kForward) ==
          hwymypffft::Status::kOk &&
      plan_c.transform_unordered(in.data(), plan_c.bind_spectrum(u2.data()), nullptr,
                                 hwymypffft::Direction::kForward) == hwymypffft::Status::kOk &&
      plan_c.zconvolve_accumulate(plan_c.bind_spectrum(static_cast<const T*>(u2.data())),
                                  plan_c.bind_spectrum(static_cast<const T*>(u2.data())),
                                  plan_c.bind_spectrum(uacc.data()), T{0.5}) ==
          hwymypffft::Status::kOk;

  g_count_allocs.store(false, std::memory_order_relaxed);
  const std::size_t allocs = g_alloc_count.load(std::memory_order_relaxed);
  return check(ok, "RT operations succeeded") &&
         check(allocs == 0u, "zero heap allocations during RT execution");
}

bool test_c_api() {
  hwymypffft_plan_f32* p32 = hwymypffft_new_plan_f32(128, HWYMYPFFFT_REAL);
  hwymypffft_plan_f64* p64 = hwymypffft_new_plan_f64(128, HWYMYPFFFT_COMPLEX);
  if (!check(p32 != nullptr && p64 != nullptr, "C API plan creation") ||
      !check(hwymypffft_new_plan_f32(17, HWYMYPFFFT_REAL) == nullptr, "C API rejects N=17")) {
    return false;
  }
  std::vector<float> f_in(128, 1.0f), f_out(128, 0.0f);
  std::vector<double> d_in(256, 1.0), d_out(256, 0.0);
  const int st1 = hwymypffft_transform_ordered_f32(p32, f_in.data(), f_out.data(), nullptr,
                                                   HWYMYPFFFT_FORWARD);
  const int st2 = hwymypffft_transform_ordered_f64(p64, d_in.data(), d_out.data(), nullptr,
                                                   HWYMYPFFFT_FORWARD);
  const bool ok = check(st1 == 0 && st2 == 0, "C API transform status") &&
                  check(std::abs(f_out[0] - 128.0f) < 1e-4f, "C API f32 DC == 128") &&
                  check(std::abs(d_out[0] - 128.0) < 1e-11, "C API f64 DC == 128");
  hwymypffft_destroy_plan_f32(p32);
  hwymypffft_destroy_plan_f64(p64);
  return ok;
}

bool test_dynamic_dispatch_switching() {
  const std::int64_t all_targets = hwy::SupportedTargets();
  std::vector<std::int64_t> bits;
  for (std::int64_t t = all_targets; t != 0; t &= (t - 1)) {
    bits.push_back(t & -t);
  }
  std::vector<float> inp(256);
  for (std::size_t i = 0; i < inp.size(); ++i) inp[i] = std::sin(0.13f * static_cast<float>(i));

  std::vector<float> ref_out(256);
  bool have_ref = false;
  for (std::int64_t target_bit : bits) {
    hwy::DisableTargets(all_targets & ~target_bit);
    hwymypffft::Plan<float> plan;
    if (!check(hwymypffft::Plan<float>::try_create(128, hwymypffft::TransformKind::kComplex, plan) ==
                   hwymypffft::Status::kOk, "plan under forced target")) {
      hwy::DisableTargets(0);
      return false;
    }
    std::vector<float> out(256);
    (void)plan.transform_ordered(inp.data(), out.data(), nullptr, hwymypffft::Direction::kForward);
    std::printf("  Dispatch target tested: %s (lanes=%zu)\n",
                plan.active_target_name(), plan.simd_lanes());
    if (!have_ref) {
      ref_out = out;
      have_ref = true;
    } else {
      for (std::size_t i = 0; i < out.size(); ++i) {
        if (std::abs(out[i] - ref_out[i]) > 1e-4f) {
          hwy::DisableTargets(0);
          return check(false, "cross-target dispatch parity mismatch");
        }
      }
    }
  }
  hwy::DisableTargets(0);
  return check(have_ref, "at least one Highway target exercised");
}

// A plan is bound to the SIMD target it was created for: its spectrum layout
// (lane count), twiddles and pass geometry are only valid for that target's
// kernels. Changing the active target afterwards must not affect the plan.
template <typename T>
bool test_plan_keeps_creation_target() {
  const std::int64_t all_targets = hwy::SupportedTargets();
  std::int64_t last = 0;  // highest set bit: the least capable target
  for (std::int64_t t = all_targets; t != 0; t &= (t - 1)) last = t & -t;

  constexpr std::size_t n = 512;
  for (const auto kind : {hwymypffft::TransformKind::kReal, hwymypffft::TransformKind::kComplex}) {
    hwymypffft::Plan<T> plan;
    if (!check(hwymypffft::Plan<T>::try_create(n, kind, plan) == hwymypffft::Status::kOk,
               "plan for target binding")) {
      return false;
    }
    const std::size_t size = (kind == hwymypffft::TransformKind::kReal) ? n : 2 * n;
    const auto run = [&plan, size]() {
      auto in = hwy::AllocateAligned<T>(size);
      auto spec = hwy::AllocateAligned<T>(size);
      auto acc = hwy::AllocateAligned<T>(size);
      auto prod = hwy::AllocateAligned<T>(size);
      auto canon = hwy::AllocateAligned<T>(size);
      std::vector<T> out(5 * size, T{0});
      for (std::size_t i = 0; i < size; ++i) {
        in[i] = static_cast<T>(std::sin(0.13 * static_cast<double>(i)));
        acc[i] = T{0};
      }
      const auto cs = plan.bind_spectrum(static_cast<const T*>(spec.get()));
      (void)plan.transform_ordered(in.get(), out.data(), nullptr, hwymypffft::Direction::kForward);
      (void)plan.transform_unordered(in.get(), plan.bind_spectrum(spec.get()), nullptr,
                                     hwymypffft::Direction::kForward);
      (void)plan.zconvolve_accumulate(cs, cs, plan.bind_spectrum(acc.get()), T{0.5});
      (void)plan.zconvolve_no_accu(cs, cs, plan.bind_spectrum(prod.get()), T{0.5});
      (void)plan.reorder(cs, canon.get(), hwymypffft::Direction::kForward);
      std::memcpy(out.data() + size, spec.get(), size * sizeof(T));
      std::memcpy(out.data() + 2 * size, acc.get(), size * sizeof(T));
      std::memcpy(out.data() + 3 * size, prod.get(), size * sizeof(T));
      std::memcpy(out.data() + 4 * size, canon.get(), size * sizeof(T));
      return out;
    };
    const std::vector<T> before = run();
    hwy::DisableTargets(all_targets & ~last);
    const std::vector<T> after = run();
    hwy::DisableTargets(0);
    if (!check(std::memcmp(before.data(), after.data(), before.size() * sizeof(T)) == 0,
               "plan keeps its creation target after the active target changes")) {
      return false;
    }
  }
  return true;
}

}  // namespace

int main() {
  if (!test_error_contracts() ||
      !test_zero_heap_allocations<float>() ||
      !test_zero_heap_allocations<double>() ||
      !test_c_api() ||
      !test_dynamic_dispatch_switching() ||
      !test_plan_keeps_creation_target<float>() ||
      !test_plan_keeps_creation_target<double>()) {
    return 1;
  }
  std::printf("All contract, RT zero-allocation, C API, and dynamic dispatch tests passed.\n");
  return 0;
}
