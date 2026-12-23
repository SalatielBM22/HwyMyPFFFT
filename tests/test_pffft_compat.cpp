// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// What HwyMyPFFFT::pffft does differently from upstream PFFFT, or what
// upstream's own tests (run against the same library) do not look at.

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <latch>
#include <thread>
#include <vector>

#include "hwymypffft/plan.hpp"
#include "pffft/pffft.h"
#include "pffft/pffft_double.h"

extern "C" int hwymypffft_test_bad_enums(void);

namespace {

int failures = 0;

void check(bool ok, const char* what, long long detail = 0) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s (%lld)\n", what, detail);
    ++failures;
  }
}

// A size is valid exactly when a setup of that size can be made.
void test_sizes() {
  for (const pffft_transform_t kind : {PFFFT_REAL, PFFFT_COMPLEX}) {
    for (int n = -1; n <= 4096; ++n) {
      PFFFT_Setup* f = pffft_new_setup(n, kind);
      PFFFTD_Setup* d = pffftd_new_setup(n, kind);
      check((pffft_is_valid_size(n, kind) != 0) == (f != nullptr), "is_valid_size, float", n);
      check((pffftd_is_valid_size(n, kind) != 0) == (d != nullptr), "is_valid_size, double", n);
      pffft_destroy_setup(f);
      pffftd_destroy_setup(d);
    }
  }
  check(pffft_min_fft_size(PFFFT_REAL) == 32 && pffft_min_fft_size(PFFFT_COMPLEX) == 16, "min size");
  check(pffftd_min_fft_size(PFFFT_REAL) == 32 && pffftd_min_fft_size(PFFFT_COMPLEX) == 16,
        "min size, double");
  check(pffft_simd_size() == 4 && pffftd_simd_size() == 4, "simd_size");

  constexpr int kLargest = 1 << 26;
  check(pffft_nearest_transform_size(17, PFFFT_COMPLEX, 1) == 32, "nearest higher, complex");
  check(pffft_nearest_transform_size(17, PFFFT_COMPLEX, 0) == 16, "nearest lower, complex");
  check(pffft_nearest_transform_size(1, PFFFT_REAL, 0) == 32, "nearest below the minimum");
  check(pffft_nearest_transform_size(100, PFFFT_REAL, 1) == 128, "nearest higher, real");
  check(pffftd_nearest_transform_size(100, PFFFT_REAL, 0) == 96, "nearest lower, double");
  check(pffft_nearest_transform_size(kLargest, PFFFT_REAL, 1) == kLargest, "largest size");
  check(pffft_nearest_transform_size(kLargest + 1, PFFFT_REAL, 0) == kLargest, "lower of too large");
  check(pffft_nearest_transform_size(kLargest + 1, PFFFT_REAL, 1) == 0, "nothing higher than 2^26");
  // 2^5 * 3^3 * 5^7, a size upstream accepts.
  check(pffft_is_valid_size(67500000, PFFFT_REAL) == 0, "no size above 2^26 is valid");
}

void test_names() {
  hwymypffft::Plan<float> plan;
  check(hwymypffft::Plan<float>::try_create(64, hwymypffft::TransformKind::kReal, plan) ==
            hwymypffft::Status::kOk,
        "plan");
  PFFFT_Setup* setup = pffft_new_setup(64, PFFFT_REAL);
  const char* target = plan.active_target_name();
  for (const char* name : {pffft_simd_arch(), pffft_default_variant(), pffft_variant_name(1),
                           pffft_variant_in_use(setup), pffftd_simd_arch(),
                           pffftd_default_variant(), pffftd_variant_name(1)}) {
    check(name != nullptr && std::strcmp(name, target) == 0, "the Highway target's name");
  }
  pffft_destroy_setup(setup);

  const int length = pffft_cpu_describe(nullptr, 0);
  check(length > 0 && pffftd_cpu_describe(nullptr, 0) == length, "cpu_describe length", length);
  char text[8];
  std::memset(text, 'x', sizeof text);
  check(pffft_cpu_describe(text, static_cast<int>(sizeof text)) == length, "cpu_describe return");
  check(text[7] == '\0' && std::strlen(text) == 7, "cpu_describe truncates and terminates");
}

void test_helpers() {
  for (const std::size_t bytes : {std::size_t{0}, std::size_t{1}, std::size_t{4096}}) {
    void* a = pffft_aligned_malloc(bytes);
    void* b = pffftd_aligned_malloc(bytes);
    check(a != nullptr && reinterpret_cast<std::uintptr_t>(a) % 64 == 0, "aligned_malloc");
    check(b != nullptr && reinterpret_cast<std::uintptr_t>(b) % 64 == 0, "pffftd_aligned_malloc");
    pffft_aligned_free(a);
    pffftd_aligned_free(b);
  }
  pffft_aligned_free(nullptr);
  check(pffft_next_power_of_two(0) == 0 && pffft_next_power_of_two(1000) == 1024, "next_power_of_two");
  check(pffft_is_power_of_two(0) == 0 && pffftd_is_power_of_two(64) == 1, "is_power_of_two");
  check(pffft_is_power_of_two(INT_MIN) == 0 && pffftd_is_power_of_two(-64) == 0,
        "negative numbers are not powers of two");
}

// A null setup does nothing; values that name no kind or direction are tried
// from C, in pffft/bad_enum.c.
void test_bad_arguments() {
  std::vector<float> x(64, 1.0f);
  std::vector<float> y(64, 7.0f);
  pffft_transform(nullptr, x.data(), y.data(), nullptr, PFFFT_FORWARD);
  check(y == std::vector<float>(64, 7.0f), "output untouched");
  PFFFT_Setup* setup = pffft_new_setup(64, PFFFT_REAL);
  check(pffft_zconvert_zp(nullptr, x.data(), y.data(), 1.0f) == -1, "zconvert_zp(NULL)");
  check(pffft_zconvolve_zp(nullptr, x.data(), x.data(), y.data()) == -1, "zconvolve_zp(NULL)");
  PFFFT_Setup* complex_setup = pffft_new_setup(32, PFFFT_COMPLEX);
  check(pffft_zconvert_zp(complex_setup, x.data(), y.data(), 1.0f) == -1, "zconvert_zp, complex");
  check(pffft_zconvolve_zp(complex_setup, x.data(), x.data(), y.data()) == -1,
        "zconvolve_zp, complex");
  pffft_destroy_setup(complex_setup);
  check(pffft_variant_in_use(nullptr) == nullptr, "variant_in_use(NULL)");
  PFFFT_Setup* tuned = pffft_new_setup_tuned(64, PFFFT_REAL, nullptr);
  check(tuned != nullptr, "tuning NULL is the default");
  pffft_destroy_setup(tuned);
  pffft_destroy_setup(setup);
  pffft_destroy_setup(nullptr);
  const int bad = hwymypffft_test_bad_enums();
  check(bad == 0, "bad enum values", bad);
}

// Upstream lets threads share a setup even with work == NULL. Here the plan's
// own buffer serves one call at a time above 16 KiB, and pffft_transform() has
// no way to say it was taken: every call still has to produce its output.
void test_shared_setup_without_work() {
  constexpr int kN = 8192;  // complex: 64 KiB of float
  constexpr std::size_t kLen = 2 * kN;
  PFFFT_Setup* setup = pffft_new_setup(kN, PFFFT_COMPLEX);
  // A different signal per thread: a work area that two calls share would show.
  constexpr int kThreads = 4;
  std::vector<float> work(kLen);
  std::vector<std::vector<float>> x(kThreads, std::vector<float>(kLen));
  std::vector<std::vector<float>> expected(kThreads, std::vector<float>(kLen));
  for (int t = 0; t < kThreads; ++t) {
    for (std::size_t i = 0; i < kLen; ++i) {
      x[t][i] = std::sin(0.37f * static_cast<float>(i) + static_cast<float>(t));
    }
    pffft_transform(setup, x[t].data(), expected[t].data(), work.data(), PFFFT_FORWARD);
  }

  int wrong[kThreads] = {0, 0, 0, 0};
  std::latch start(kThreads);
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      std::vector<float> out(kLen);
      start.arrive_and_wait();  // so that the calls overlap
      for (int i = 0; i < 400; ++i) {
        std::memset(out.data(), 0, kLen * sizeof(float));
        pffft_transform(setup, x[t].data(), out.data(), nullptr, PFFFT_FORWARD);
        if (out != expected[t]) ++wrong[t];
      }
    });
  }
  for (std::thread& thread : threads) thread.join();
  check(wrong[0] + wrong[1] + wrong[2] + wrong[3] == 0, "shared setup, work == NULL",
        wrong[0] + wrong[1] + wrong[2] + wrong[3]);
  pffft_destroy_setup(setup);
}

}  // namespace

int main() {
  test_sizes();
  test_names();
  test_helpers();
  test_bad_arguments();
  test_shared_setup_without_work();
  if (failures != 0) return 1;
  std::puts("pffft.h compatibility tests passed.");
  return 0;
}
