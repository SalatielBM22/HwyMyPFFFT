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
#include <limits>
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
namespace {
std::atomic<bool> g_fail_allocs{false};
}  // namespace

void* operator new(std::size_t sz) {
  if (g_count_allocs.load(std::memory_order_relaxed)) {
    g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
  }
  void* p = g_fail_allocs.load(std::memory_order_relaxed) ? nullptr
                                                          : std::malloc(sz ? sz : 1u);
  if (!p) throw std::bad_alloc();
  return p;
}
void* operator new(std::size_t sz, const std::nothrow_t&) noexcept {
  try {
    return ::operator new(sz);
  } catch (const std::bad_alloc&) {
    return nullptr;
  }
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
                 hwymypffft::Status::kOk, "accept N=16 for complex") ||
      !check(hwymypffft::Plan<float>::try_create(8, hwymypffft::TransformKind::kComplex, p) ==
                 hwymypffft::Status::kInvalidSize, "reject N=8") ||
      !check(hwymypffft::Plan<float>::try_create(16, hwymypffft::TransformKind::kReal, p) ==
                 hwymypffft::Status::kInvalidSize, "reject N=16 for real") ||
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

// A null data pointer is reported as such, whichever entry point receives it,
// not as a layout mismatch.
template <typename T>
bool test_null_spectrum_data() {
  using hwymypffft::Direction;
  using hwymypffft::Status;
  hwymypffft::Plan<T> plan;
  if (!check(hwymypffft::Plan<T>::try_create(128, hwymypffft::TransformKind::kReal, plan) ==
                 Status::kOk, "plan for null spectrum checks")) {
    return false;
  }
  std::vector<T> buf(128, T{0});
  const auto spec = plan.bind_spectrum(buf.data());
  const auto cspec = plan.bind_spectrum(static_cast<const T*>(buf.data()));
  const auto none = plan.bind_spectrum(static_cast<T*>(nullptr));
  const auto cnone = plan.bind_spectrum(static_cast<const T*>(nullptr));
  return check(plan.transform_unordered(buf.data(), none, nullptr, Direction::kForward) ==
                   Status::kNullPointer, "unordered: null output") &&
         check(plan.reorder(cnone, buf.data(), Direction::kForward) == Status::kNullPointer,
               "reorder: null input") &&
         check(plan.zconvolve_accumulate(cnone, cspec, spec, T{1}) == Status::kNullPointer,
               "zconvolve_accumulate: null dft_a") &&
         check(plan.zconvolve_accumulate(cspec, cnone, spec, T{1}) == Status::kNullPointer,
               "zconvolve_accumulate: null dft_b") &&
         check(plan.zconvolve_accumulate(cspec, cspec, none, T{1}) == Status::kNullPointer,
               "zconvolve_accumulate: null out") &&
         check(plan.zconvolve_no_accu(cnone, cspec, spec, T{1}) == Status::kNullPointer,
               "zconvolve_no_accu: null dft_a") &&
         check(plan.zconvolve_no_accu(cspec, cnone, spec, T{1}) == Status::kNullPointer,
               "zconvolve_no_accu: null dft_b") &&
         check(plan.zconvolve_no_accu(cspec, cspec, none, T{1}) == Status::kNullPointer,
               "zconvolve_no_accu: null out");
}

// With several bad arguments the first one in the documented order wins:
// empty plan, direction, null data, spectrum layout.
template <typename T>
bool test_error_precedence() {
  using hwymypffft::Direction;
  using hwymypffft::Status;
  hwymypffft::Plan<T> empty;
  hwymypffft::Plan<T> plan;
  if (!check(hwymypffft::Plan<T>::try_create(128, hwymypffft::TransformKind::kReal, plan) ==
                 Status::kOk, "plan for precedence checks")) {
    return false;
  }
  std::vector<T> buf(128, T{0});
  const auto bad_dir = static_cast<Direction>(7);
  const auto spec = plan.bind_spectrum(buf.data());
  const auto cspec = plan.bind_spectrum(static_cast<const T*>(buf.data()));
  // Null data and a layout that matches no plan.
  const hwymypffft::UnorderedSpectrumView<T> blank{};
  const hwymypffft::ConstUnorderedSpectrumView<T> cblank{};
  return check(empty.transform_ordered(buf.data(), buf.data(), nullptr, bad_dir) ==
                   Status::kNullPointer, "empty plan before direction") &&
         check(plan.transform_ordered(nullptr, buf.data(), nullptr, bad_dir) ==
                   Status::kInvalidArgument, "direction before null data") &&
         check(plan.transform_unordered(buf.data(), blank, nullptr, Direction::kForward) ==
                   Status::kNullPointer, "unordered: null data before layout") &&
         check(plan.reorder(cblank, buf.data(), Direction::kForward) == Status::kNullPointer,
               "reorder: null data before layout") &&
         check(plan.zconvolve_accumulate(cblank, cspec, spec, T{1}) == Status::kNullPointer,
               "zconvolve_accumulate: null data before layout") &&
         check(plan.zconvolve_no_accu(cspec, cspec, blank, T{1}) == Status::kNullPointer,
               "zconvolve_no_accu: null data before layout");
}

// try_create only replaces `out_plan` when it succeeds.
bool test_failed_create_keeps_plan() {
  using hwymypffft::Status;
  hwymypffft::Plan<float> plan;
  if (!check(hwymypffft::Plan<float>::try_create(256, hwymypffft::TransformKind::kReal, plan) ==
                 Status::kOk, "plan to be kept")) {
    return false;
  }
  std::vector<float> in(256, 1.0f), out(256, 0.0f);
#if defined(HWYMYPFFFT_OVERRIDE_NEW)
  g_fail_allocs.store(true, std::memory_order_relaxed);
  const Status oom =
      hwymypffft::Plan<float>::try_create(512, hwymypffft::TransformKind::kReal, plan);
  g_fail_allocs.store(false, std::memory_order_relaxed);
  if (!check(oom == Status::kAllocationFailed && plan.size() == 256u,
             "allocation failure keeps the old plan")) {
    return false;
  }
#endif
  return check(hwymypffft::Plan<float>::try_create(17, hwymypffft::TransformKind::kReal, plan) ==
                   Status::kInvalidSize, "invalid size is rejected") &&
         check(plan.is_valid() && plan.size() == 256u, "failed create keeps the old plan") &&
         check(plan.transform_ordered(in.data(), out.data(), nullptr,
                                      hwymypffft::Direction::kForward) == Status::kOk &&
                   std::abs(out[0] - 256.0f) < 1e-3f,
               "kept plan still transforms");
}

// Out-of-range enumerators are rejected before anything is written. The C++
// enums have a fixed underlying type, so these casts are well defined.
template <typename T>
bool test_invalid_enumerators() {
  using hwymypffft::Direction;
  using hwymypffft::Status;
  using hwymypffft::TransformKind;
  const auto bad_kind = static_cast<TransformKind>(7);
  const auto bad_dir = static_cast<Direction>(7);
  hwymypffft::Plan<T> plan;
  if (!check(!hwymypffft::is_valid_transform_size(48, bad_kind), "no size is valid for kind=7") ||
      !check(hwymypffft::Plan<T>::try_create(48, bad_kind, plan) == Status::kInvalidArgument &&
                 !plan.is_valid(), "try_create rejects kind=7") ||
      !check(hwymypffft::Plan<T>::try_create(16384, TransformKind::kReal, plan) == Status::kOk,
             "large plan") ||
      !check(hwymypffft::Plan<T>::try_create(48, bad_kind, plan) == Status::kInvalidArgument &&
                 plan.size() == 16384u, "rejected kind keeps the plan")) {
    return false;
  }
  const std::vector<T> in(16384, T{1});
  std::vector<T> out(16384, T{9});
  const auto cin = plan.bind_spectrum(in.data());
  const bool rejected =
      check(plan.transform_ordered(in.data(), out.data(), nullptr, bad_dir) ==
                Status::kInvalidArgument, "ordered rejects dir=7") &&
      check(plan.transform_unordered(in.data(), plan.bind_spectrum(out.data()), nullptr,
                                     bad_dir) == Status::kInvalidArgument,
            "unordered rejects dir=7") &&
      check(plan.reorder(cin, out.data(), bad_dir) == Status::kInvalidArgument,
            "reorder rejects dir=7") &&
      check(plan.reorder(plan.bind_spectrum(static_cast<const T*>(out.data())), out.data(),
                         bad_dir) == Status::kInvalidArgument, "in-place reorder rejects dir=7") &&
      check(out == std::vector<T>(16384, T{9}), "rejected calls leave the output untouched");
  // A rejected call must not keep the plan's buffer borrowed.
  return rejected &&
         check(plan.transform_ordered(in.data(), out.data(), nullptr, Direction::kForward) ==
                   Status::kOk, "plan still usable after rejected calls");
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
      plan_r.zconvert_zero_phase(plan_r.bind_spectrum(static_cast<const T*>(u1.data())),
                                 plan_r.bind_spectrum(uacc.data()), T{1}) ==
          hwymypffft::Status::kOk &&
      plan_r.zconvolve_zero_phase(plan_r.bind_spectrum(static_cast<const T*>(u1.data())),
                                  plan_r.bind_spectrum(static_cast<const T*>(uacc.data())),
                                  plan_r.bind_spectrum(u1.data())) == hwymypffft::Status::kOk &&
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

#if defined(HWYMYPFFFT_HAS_C_API)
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
#endif

// Every compiled target gives the same spectrum, at the two smallest complex
// sizes and at a common one.
bool test_dynamic_dispatch_switching() {
  const std::int64_t all_targets = hwy::SupportedTargets();
  std::vector<std::int64_t> bits;
  for (std::int64_t t = all_targets; t != 0; t &= (t - 1)) {
    bits.push_back(t & -t);
  }
  bool have_ref = false;
  for (const std::size_t n : {std::size_t{16}, std::size_t{48}, std::size_t{128}}) {
    std::vector<float> inp(2u * n);
    for (std::size_t i = 0; i < inp.size(); ++i) inp[i] = std::sin(0.13f * static_cast<float>(i));

    std::vector<float> ref_out(2u * n);
    have_ref = false;
    for (std::int64_t target_bit : bits) {
      hwy::DisableTargets(all_targets & ~target_bit);
      hwymypffft::Plan<float> plan;
      if (!check(hwymypffft::Plan<float>::try_create(n, hwymypffft::TransformKind::kComplex, plan) ==
                     hwymypffft::Status::kOk, "plan under forced target")) {
        hwy::DisableTargets(0);
        return false;
      }
      std::vector<float> out(2u * n);
      if (!check(plan.transform_ordered(inp.data(), out.data(), nullptr,
                                        hwymypffft::Direction::kForward) == hwymypffft::Status::kOk,
                 "transform under forced target")) {
        hwy::DisableTargets(0);
        return false;
      }
      std::printf("  Dispatch target tested: %s (N=%zu, lanes=%zu)\n",
                  plan.active_target_name(), n, plan.simd_lanes());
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

bool test_spectrum_tag_packing() {
  using hwymypffft::SpectrumLayoutTag;
  const SpectrumLayoutTag empty{};
  if (!check(empty.packed == 0u && empty.size_n() == 0u && empty.simd_lanes() == 0u &&
                 !empty.is_real(),
             "default SpectrumLayoutTag is zero sentinel")) {
    return false;
  }
  const SpectrumLayoutTag t_real(hwymypffft::kMaxTransformSize, 16u, true);
  const SpectrumLayoutTag t_cplx(64u, 4u, false);
  if (!check(t_real.size_n() == hwymypffft::kMaxTransformSize && t_real.simd_lanes() == 16u &&
                 t_real.is_real(),
             "SpectrumLayoutTag real round-trip") ||
      !check(t_cplx.size_n() == 64u && t_cplx.simd_lanes() == 4u && !t_cplx.is_real(),
             "SpectrumLayoutTag complex round-trip") ||
      !check(t_real != t_cplx && t_real == SpectrumLayoutTag(hwymypffft::kMaxTransformSize, 16u, true),
             "SpectrumLayoutTag equality")) {
    return false;
  }
  // Out-of-range lane count (and size on 64-bit) collapses to the invalid zero sentinel.
  const SpectrumLayoutTag bad_lanes(64u, static_cast<std::size_t>(SpectrumLayoutTag::kMaxSimdLanes) + 1u,
                                    true);
  if (!check(bad_lanes.packed == 0u, "SpectrumLayoutTag overflow lanes -> sentinel")) {
    return false;
  }
  if constexpr (sizeof(std::size_t) >= 8u) {
    const SpectrumLayoutTag bad_n(static_cast<std::size_t>(SpectrumLayoutTag::kMaxSizeN) + 1u, 4u,
                                  true);
    if (!check(bad_n.packed == 0u, "SpectrumLayoutTag overflow size_n -> sentinel")) {
      return false;
    }
  }
  return true;
}

// Verify block-0 DC/Nyquist isolation (no NaN/Inf cross-lane leakage), complex
// lanes 1..lanes-1 in block 0, and aliasing (out == a, out == b, out == a == b).
template <typename T>
bool test_zconvolve_block0_and_aliasing() {
  using hwymypffft::Plan;
  using hwymypffft::Status;
  using hwymypffft::TransformKind;

  for (const std::size_t n : {std::size_t{32}, std::size_t{64}, std::size_t{96}, std::size_t{256}}) {
    Plan<T> plan;
    if (!check(Plan<T>::try_create(n, TransformKind::kReal, plan) == Status::kOk,
               "block0 test plan")) {
      return false;
    }
    const std::size_t lanes = plan.simd_lanes();
    const std::size_t nyq_idx = (lanes == 1u) ? (n - 1u) : lanes;
    const T scale = T(0.25);

    std::vector<T> a(n), b(n), init_out(n);
    for (std::size_t i = 0; i < n; ++i) {
      a[i] = static_cast<T>(0.5 * static_cast<double>((i % 11u)) - 2.0);
      b[i] = static_cast<T>(0.25 * static_cast<double>((i % 7u)) - 0.75);
      init_out[i] = static_cast<T>(0.125 * static_cast<double>((i % 5u)) - 0.25);
    }

    // Reference out-of-place accumulate and no_accu.
    std::vector<T> ref_acc = init_out;
    std::vector<T> ref_noacc(n, T{0});
    if (!check(plan.zconvolve_accumulate(plan.bind_spectrum(static_cast<const T*>(a.data())),
                                         plan.bind_spectrum(static_cast<const T*>(b.data())),
                                         plan.bind_spectrum(ref_acc.data()), scale) == Status::kOk &&
                   plan.zconvolve_no_accu(plan.bind_spectrum(static_cast<const T*>(a.data())),
                                          plan.bind_spectrum(static_cast<const T*>(b.data())),
                                          plan.bind_spectrum(ref_noacc.data()), scale) ==
                       Status::kOk,
               "zconvolve reference status")) {
      return false;
    }

    // Check DC, Nyquist, and block-0 complex lanes against exact scalar math.
    const double tol = std::is_same_v<T, float> ? 1e-5 : 1e-12;
    const double exp_dc_no = static_cast<double>(a[0]) * static_cast<double>(b[0]) * static_cast<double>(scale);
    const double exp_nyq_no =
        static_cast<double>(a[nyq_idx]) * static_cast<double>(b[nyq_idx]) * static_cast<double>(scale);
    if (!check(std::abs(static_cast<double>(ref_noacc[0]) - exp_dc_no) <= tol &&
                   std::abs(static_cast<double>(ref_noacc[nyq_idx]) - exp_nyq_no) <= tol &&
                   std::abs(static_cast<double>(ref_acc[0]) -
                            (static_cast<double>(init_out[0]) + exp_dc_no)) <= tol &&
                   std::abs(static_cast<double>(ref_acc[nyq_idx]) -
                            (static_cast<double>(init_out[nyq_idx]) + exp_nyq_no)) <= tol,
               "block0 DC/Nyquist numerical check")) {
      return false;
    }
    if (lanes >= 2u) {
      for (std::size_t lane = 1u; lane < lanes; ++lane) {
        const double ar = a[lane], ai = a[lanes + lane];
        const double br = b[lane], bi = b[lanes + lane];
        const double pr = (ar * br - ai * bi) * static_cast<double>(scale);
        const double pi = (ar * bi + ai * br) * static_cast<double>(scale);
        if (!check(std::abs(static_cast<double>(ref_noacc[lane]) - pr) <= tol &&
                       std::abs(static_cast<double>(ref_noacc[lanes + lane]) - pi) <= tol &&
                       std::abs(static_cast<double>(ref_acc[lane]) -
                                (static_cast<double>(init_out[lane]) + pr)) <= tol &&
                       std::abs(static_cast<double>(ref_acc[lanes + lane]) -
                                (static_cast<double>(init_out[lanes + lane]) + pi)) <= tol,
                   "block0 complex lanes 1..W-1 check")) {
          return false;
        }
      }
    }

    // Aliasing: out == a, out == b, out == a == b for both accumulate and no_accu.
    std::vector<T> out_eq_a = a;
    std::vector<T> out_eq_b = b;
    std::vector<T> out_eq_ab = a;
    std::vector<T> ref_self_noacc(n, T{0});
    if (!check(plan.zconvolve_no_accu(plan.bind_spectrum(static_cast<const T*>(out_eq_a.data())),
                                      plan.bind_spectrum(static_cast<const T*>(b.data())),
                                      plan.bind_spectrum(out_eq_a.data()), scale) == Status::kOk &&
                   out_eq_a == ref_noacc,
               "zconvolve_no_accu aliasing out == a") ||
        !check(plan.zconvolve_no_accu(plan.bind_spectrum(static_cast<const T*>(a.data())),
                                      plan.bind_spectrum(static_cast<const T*>(out_eq_b.data())),
                                      plan.bind_spectrum(out_eq_b.data()), scale) == Status::kOk &&
                   out_eq_b == ref_noacc,
               "zconvolve_no_accu aliasing out == b") ||
        !check(plan.zconvolve_no_accu(plan.bind_spectrum(static_cast<const T*>(a.data())),
                                      plan.bind_spectrum(static_cast<const T*>(a.data())),
                                      plan.bind_spectrum(ref_self_noacc.data()), scale) ==
                       Status::kOk &&
                   plan.zconvolve_no_accu(
                       plan.bind_spectrum(static_cast<const T*>(out_eq_ab.data())),
                       plan.bind_spectrum(static_cast<const T*>(out_eq_ab.data())),
                       plan.bind_spectrum(out_eq_ab.data()), scale) == Status::kOk &&
                   out_eq_ab == ref_self_noacc,
               "zconvolve_no_accu aliasing out == a == b")) {
      return false;
    }

    std::vector<T> acc_eq_a = a, ref_acc_a = a;
    std::vector<T> acc_eq_b = b, ref_acc_b = b;
    std::vector<T> acc_eq_ab = a, ref_acc_ab = a;
    if (!check(plan.zconvolve_accumulate(plan.bind_spectrum(static_cast<const T*>(a.data())),
                                         plan.bind_spectrum(static_cast<const T*>(b.data())),
                                         plan.bind_spectrum(ref_acc_a.data()), scale) ==
                       Status::kOk &&
                   plan.zconvolve_accumulate(
                       plan.bind_spectrum(static_cast<const T*>(acc_eq_a.data())),
                       plan.bind_spectrum(static_cast<const T*>(b.data())),
                       plan.bind_spectrum(acc_eq_a.data()), scale) == Status::kOk &&
                   acc_eq_a == ref_acc_a,
               "zconvolve_accumulate aliasing out == a") ||
        !check(plan.zconvolve_accumulate(plan.bind_spectrum(static_cast<const T*>(a.data())),
                                         plan.bind_spectrum(static_cast<const T*>(b.data())),
                                         plan.bind_spectrum(ref_acc_b.data()), scale) ==
                       Status::kOk &&
                   plan.zconvolve_accumulate(
                       plan.bind_spectrum(static_cast<const T*>(a.data())),
                       plan.bind_spectrum(static_cast<const T*>(acc_eq_b.data())),
                       plan.bind_spectrum(acc_eq_b.data()), scale) == Status::kOk &&
                   acc_eq_b == ref_acc_b,
               "zconvolve_accumulate aliasing out == b") ||
        !check(plan.zconvolve_accumulate(plan.bind_spectrum(static_cast<const T*>(a.data())),
                                         plan.bind_spectrum(static_cast<const T*>(a.data())),
                                         plan.bind_spectrum(ref_acc_ab.data()), scale) ==
                       Status::kOk &&
                   plan.zconvolve_accumulate(
                       plan.bind_spectrum(static_cast<const T*>(acc_eq_ab.data())),
                       plan.bind_spectrum(static_cast<const T*>(acc_eq_ab.data())),
                       plan.bind_spectrum(acc_eq_ab.data()), scale) == Status::kOk &&
                   acc_eq_ab == ref_acc_ab,
               "zconvolve_accumulate aliasing out == a == b")) {
      return false;
    }

    // NaN/Inf isolation between DC and Nyquist in block 0 (must not leak across).
    const T nan_val = std::numeric_limits<T>::quiet_NaN();
    const T inf_val = std::numeric_limits<T>::infinity();
    for (const T poison : {nan_val, inf_val}) {
      std::vector<T> pa = a, pb = b;
      pa[nyq_idx] = poison;
      pb[nyq_idx] = poison;
      std::vector<T> o_acc = init_out, o_noacc(n, T{0});
      if (!check(plan.zconvolve_accumulate(plan.bind_spectrum(static_cast<const T*>(pa.data())),
                                           plan.bind_spectrum(static_cast<const T*>(pb.data())),
                                           plan.bind_spectrum(o_acc.data()), scale) == Status::kOk &&
                     plan.zconvolve_no_accu(plan.bind_spectrum(static_cast<const T*>(pa.data())),
                                            plan.bind_spectrum(static_cast<const T*>(pb.data())),
                                            plan.bind_spectrum(o_noacc.data()), scale) ==
                         Status::kOk &&
                     std::isfinite(o_acc[0]) && std::isfinite(o_noacc[0]) &&
                     std::abs(static_cast<double>(o_noacc[0]) - exp_dc_no) <= tol &&
                     std::abs(static_cast<double>(o_acc[0]) -
                              (static_cast<double>(init_out[0]) + exp_dc_no)) <= tol,
                 "DC isolated from Nyquist NaN/Inf")) {
        return false;
      }

      pa = a;
      pb = b;
      pa[0] = poison;
      pb[0] = poison;
      o_acc = init_out;
      std::fill(o_noacc.begin(), o_noacc.end(), T{0});
      if (!check(plan.zconvolve_accumulate(plan.bind_spectrum(static_cast<const T*>(pa.data())),
                                           plan.bind_spectrum(static_cast<const T*>(pb.data())),
                                           plan.bind_spectrum(o_acc.data()), scale) == Status::kOk &&
                     plan.zconvolve_no_accu(plan.bind_spectrum(static_cast<const T*>(pa.data())),
                                            plan.bind_spectrum(static_cast<const T*>(pb.data())),
                                            plan.bind_spectrum(o_noacc.data()), scale) ==
                         Status::kOk &&
                     std::isfinite(o_acc[nyq_idx]) && std::isfinite(o_noacc[nyq_idx]) &&
                     std::abs(static_cast<double>(o_noacc[nyq_idx]) - exp_nyq_no) <= tol &&
                     std::abs(static_cast<double>(o_acc[nyq_idx]) -
                              (static_cast<double>(init_out[nyq_idx]) + exp_nyq_no)) <= tol,
                 "Nyquist isolated from DC NaN/Inf")) {
        return false;
      }
    }
  }

  // Complex convolution covering KB=2 without tail (even block counts: N=16, 48, 64),
  // full scalar reference parity, and aliasing (out == a, out == b, out == a == b).
  for (const std::size_t n : {std::size_t{16}, std::size_t{48}, std::size_t{64}}) {
    Plan<T> plan;
    if (!check(Plan<T>::try_create(n, TransformKind::kComplex, plan) == Status::kOk,
               "complex zconvolve plan")) {
      return false;
    }
    const std::size_t lanes = plan.simd_lanes();
    const std::size_t total = 2u * n;
    const T scale = T(0.25);

    std::vector<T> a(total), b(total), init_out(total);
    for (std::size_t i = 0; i < total; ++i) {
      a[i] = static_cast<T>(0.5 * static_cast<double>((i % 13u)) - 2.5);
      b[i] = static_cast<T>(0.25 * static_cast<double>((i % 9u)) - 1.0);
      init_out[i] = static_cast<T>(0.125 * static_cast<double>((i % 7u)) - 0.375);
    }

    std::vector<T> ref_acc = init_out;
    std::vector<T> ref_noacc(total, T{0});
    if (!check(plan.zconvolve_accumulate(plan.bind_spectrum(static_cast<const T*>(a.data())),
                                         plan.bind_spectrum(static_cast<const T*>(b.data())),
                                         plan.bind_spectrum(ref_acc.data()), scale) == Status::kOk &&
                   plan.zconvolve_no_accu(plan.bind_spectrum(static_cast<const T*>(a.data())),
                                          plan.bind_spectrum(static_cast<const T*>(b.data())),
                                          plan.bind_spectrum(ref_noacc.data()), scale) ==
                       Status::kOk,
               "complex zconvolve reference status")) {
      return false;
    }

    const double tol = std::is_same_v<T, float> ? 1e-5 : 1e-12;
    const std::size_t block_stride = 2u * lanes;
    for (std::size_t base = 0; base + block_stride <= total; base += block_stride) {
      for (std::size_t lane = 0; lane < lanes; ++lane) {
        const double ar = a[base + lane], ai = a[base + lanes + lane];
        const double br = b[base + lane], bi = b[base + lanes + lane];
        const double pr = (ar * br - ai * bi) * static_cast<double>(scale);
        const double pi = (ar * bi + ai * br) * static_cast<double>(scale);
        if (!check(std::abs(static_cast<double>(ref_noacc[base + lane]) - pr) <= tol &&
                       std::abs(static_cast<double>(ref_noacc[base + lanes + lane]) - pi) <= tol &&
                       std::abs(static_cast<double>(ref_acc[base + lane]) -
                                (static_cast<double>(init_out[base + lane]) + pr)) <= tol &&
                       std::abs(static_cast<double>(ref_acc[base + lanes + lane]) -
                                (static_cast<double>(init_out[base + lanes + lane]) + pi)) <= tol,
                   "complex zconvolve scalar parity")) {
          return false;
        }
      }
    }

    std::vector<T> no_a = a, no_b = b, no_ab = a, ref_self_no(total, T{0});
    std::vector<T> acc_a = a, ref_acc_a = a, acc_b = b, ref_acc_b = b, acc_ab = a, ref_acc_ab = a;
    if (!check(plan.zconvolve_no_accu(plan.bind_spectrum(static_cast<const T*>(no_a.data())),
                                      plan.bind_spectrum(static_cast<const T*>(b.data())),
                                      plan.bind_spectrum(no_a.data()), scale) == Status::kOk &&
                   no_a == ref_noacc,
               "complex zconvolve_no_accu aliasing out == a") ||
        !check(plan.zconvolve_no_accu(plan.bind_spectrum(static_cast<const T*>(a.data())),
                                      plan.bind_spectrum(static_cast<const T*>(no_b.data())),
                                      plan.bind_spectrum(no_b.data()), scale) == Status::kOk &&
                   no_b == ref_noacc,
               "complex zconvolve_no_accu aliasing out == b") ||
        !check(plan.zconvolve_no_accu(plan.bind_spectrum(static_cast<const T*>(a.data())),
                                      plan.bind_spectrum(static_cast<const T*>(a.data())),
                                      plan.bind_spectrum(ref_self_no.data()), scale) ==
                       Status::kOk &&
                   plan.zconvolve_no_accu(plan.bind_spectrum(static_cast<const T*>(no_ab.data())),
                                          plan.bind_spectrum(static_cast<const T*>(no_ab.data())),
                                          plan.bind_spectrum(no_ab.data()), scale) == Status::kOk &&
                   no_ab == ref_self_no,
               "complex zconvolve_no_accu aliasing out == a == b") ||
        !check(plan.zconvolve_accumulate(plan.bind_spectrum(static_cast<const T*>(a.data())),
                                         plan.bind_spectrum(static_cast<const T*>(b.data())),
                                         plan.bind_spectrum(ref_acc_a.data()), scale) ==
                       Status::kOk &&
                   plan.zconvolve_accumulate(
                       plan.bind_spectrum(static_cast<const T*>(acc_a.data())),
                       plan.bind_spectrum(static_cast<const T*>(b.data())),
                       plan.bind_spectrum(acc_a.data()), scale) == Status::kOk &&
                   acc_a == ref_acc_a,
               "complex zconvolve_accumulate aliasing out == a") ||
        !check(plan.zconvolve_accumulate(plan.bind_spectrum(static_cast<const T*>(a.data())),
                                         plan.bind_spectrum(static_cast<const T*>(b.data())),
                                         plan.bind_spectrum(ref_acc_b.data()), scale) ==
                       Status::kOk &&
                   plan.zconvolve_accumulate(
                       plan.bind_spectrum(static_cast<const T*>(a.data())),
                       plan.bind_spectrum(static_cast<const T*>(acc_b.data())),
                       plan.bind_spectrum(acc_b.data()), scale) == Status::kOk &&
                   acc_b == ref_acc_b,
               "complex zconvolve_accumulate aliasing out == b") ||
        !check(plan.zconvolve_accumulate(plan.bind_spectrum(static_cast<const T*>(a.data())),
                                         plan.bind_spectrum(static_cast<const T*>(a.data())),
                                         plan.bind_spectrum(ref_acc_ab.data()), scale) ==
                       Status::kOk &&
                   plan.zconvolve_accumulate(
                       plan.bind_spectrum(static_cast<const T*>(acc_ab.data())),
                       plan.bind_spectrum(static_cast<const T*>(acc_ab.data())),
                       plan.bind_spectrum(acc_ab.data()), scale) == Status::kOk &&
                   acc_ab == ref_acc_ab,
               "complex zconvolve_accumulate aliasing out == a == b")) {
      return false;
    }
  }
  return true;
}

}  // namespace

int main() {
  if (!test_error_contracts() ||
      !test_spectrum_tag_packing() ||
      !test_zconvolve_block0_and_aliasing<float>() ||
      !test_zconvolve_block0_and_aliasing<double>() ||
      !test_null_spectrum_data<float>() ||
      !test_null_spectrum_data<double>() ||
      !test_error_precedence<float>() ||
      !test_error_precedence<double>() ||
      !test_failed_create_keeps_plan() ||
      !test_invalid_enumerators<float>() ||
      !test_invalid_enumerators<double>() ||
      !test_zero_heap_allocations<float>() ||
      !test_zero_heap_allocations<double>() ||
      !test_dynamic_dispatch_switching() ||
      !test_plan_keeps_creation_target<float>() ||
      !test_plan_keeps_creation_target<double>()) {
    return 1;
  }
#if defined(HWYMYPFFFT_HAS_C_API)
  if (!test_c_api()) return 1;
#endif
  std::printf("All contract, RT zero-allocation and dynamic dispatch tests passed.\n");
  return 0;
}
