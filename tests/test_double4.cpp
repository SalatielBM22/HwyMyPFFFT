// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Exhaustive verification of Double4Pair (2 x CappedTag<double, 2>) real and
// complex kernels (radices 2/3/4/5/6/8, fused ordered finalize/preprocess,
// reorder, spectral convolution in kReal + kComplex modes) and the
// UseDouble4Pair dispatch policy across odd-v_2(N) sizes 96..48000.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "src/target_policy.hpp"

#include <hwy/aligned_allocator.h>
#include <hwy/highway.h>

#include "hwymypffft/plan.hpp"
#include "pffft/pffft_double.h"
#include "src/pffft_hwy-inl.hpp"

namespace {

using hwymypffft::Direction;
using hwymypffft::Status;
using hwymypffft::TransformKind;

struct SplitMix64 {
  std::uint64_t state;
  explicit SplitMix64(std::uint64_t seed) : state(seed) {}
  std::uint64_t next_u64() {
    state += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  double next_signed() {
    const double u =
        static_cast<double>(next_u64() >> 11) * (1.0 / static_cast<double>(1ULL << 53));
    return 2.0 * u - 1.0;
  }
};

bool check_dispatch_policy() {
  using hwymypffft::detail::UseDouble4Pair;
  // Must reject non-NEON, non-2-lane, zero, non-multiples, even v_2(N), and > 512 KiB.
  if (UseDouble4Pair(96u, TransformKind::kReal, 2u, false) ||
      UseDouble4Pair(96u, TransformKind::kReal, 4u, true) ||
      UseDouble4Pair(0u, TransformKind::kReal, 2u, true) ||
      UseDouble4Pair(16u, TransformKind::kReal, 2u, true) ||
      UseDouble4Pair(48000u, TransformKind::kComplex, 2u, true)) {
    std::fprintf(stderr, "FAIL: UseDouble4Pair accepted forbidden case\n");
    return false;
  }
  for (std::size_t even_n :
       {64u, 256u, 960u, 1024u, 4096u, 4800u, 16384u, 19200u, 65536u, 262144u, 1048576u}) {
    if (UseDouble4Pair(even_n, TransformKind::kReal, 2u, true) ||
        UseDouble4Pair(even_n, TransformKind::kComplex, 2u, true)) {
      std::fprintf(stderr, "FAIL: UseDouble4Pair accepted even-v2 N=%zu\n", even_n);
      return false;
    }
  }
  for (std::size_t odd_n : {32u, 96u, 128u, 160u, 480u, 1536u, 48000u}) {
    if (!UseDouble4Pair(odd_n, TransformKind::kReal, 2u, true)) {
      std::fprintf(stderr, "FAIL: UseDouble4Pair rejected odd-v2 real N=%zu\n", odd_n);
      return false;
    }
  }
  for (std::size_t odd_n : {32u, 96u, 128u, 160u, 480u, 1536u}) {
    if (!UseDouble4Pair(odd_n, TransformKind::kComplex, 2u, true)) {
      std::fprintf(stderr, "FAIL: UseDouble4Pair rejected odd-v2 complex N=%zu\n", odd_n);
      return false;
    }
  }
  return true;
}

#if HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE
double compute_snr_db(const double* got, const double* ref, std::size_t count) {
  double sig = 0.0, err = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    sig += ref[i] * ref[i];
    const double d = got[i] - ref[i];
    err += d * d;
  }
  return (err == 0.0) ? 350.0 : (10.0 * std::log10(sig / err));
}

bool check_double4_size(std::size_t n, TransformKind kind) {
  namespace k = hwymypffft::HWY_NAMESPACE;
  const bool real = (kind == TransformKind::kReal);
  const std::size_t count = real ? n : (2u * n);
  const std::size_t ncvec = (real ? (n / 2u) : n) / 4u;
  const std::size_t n_sub = n / 4u;

  int ifac[hwymypffft::detail::kIfacMaxSize]{};
  hwymypffft::detail::PassGeom passes[hwymypffft::detail::kIfacMaxSize]{};
  auto e_tw = hwy::AllocateAligned<double>(2u * ncvec * 3u);
  auto p_tw = hwy::AllocateAligned<double>(2u * ncvec + 4u);
  auto scratch = hwy::AllocateAligned<double>(count);
  std::memset(p_tw.get(), 0, (2u * ncvec + 4u) * sizeof(double));
  hwymypffft::detail::InitFinalizeTwiddles<double>(n, ncvec, 4u, e_tw.get());
  const bool ok =
      real ? hwymypffft::detail::InitRealTwiddles<double>(static_cast<int>(n_sub), p_tw.get(),
                                                          ifac, 4u)
           : hwymypffft::detail::InitComplexTwiddles<double>(static_cast<int>(n_sub), p_tw.get(),
                                                             ifac);
  if (!ok) {
    std::fprintf(stderr, "FAIL: InitTwiddles N=%zu real=%d\n", n, real ? 1 : 0);
    return false;
  }
  const std::size_t nf = static_cast<std::size_t>(ifac[1]);
  hwymypffft::detail::BuildPassPlan(n_sub, ifac, !real, passes);

  auto run_d4 = [&](const double* in, double* out, Direction dir, bool ordered) {
    return real ? k::TransformRealDouble4(in, out, scratch.get(), e_tw.get(), p_tw.get(), n, ncvec,
                                          nf, passes, dir, ordered)
                : k::TransformComplexDouble4(in, out, scratch.get(), e_tw.get(), p_tw.get(), n,
                                             ncvec, nf, passes, dir, ordered);
  };
  auto reorder_d4 = [&](const double* in, double* out, Direction dir) {
    return real ? k::RunReorderRealDouble4(in, out, n, dir)
                : k::RunReorderCplxDouble4(in, out, n, dir);
  };

  SplitMix64 rng(0xD4000001ULL + n * 31u + (real ? 1u : 7u));
  std::vector<double> in_raw(count + 3u, 0.0), in2_raw(count + 3u, 0.0);
  double* in = in_raw.data() + 1u;  // deliberately unaligned
  double* in2 = in2_raw.data() + 1u;
  for (std::size_t i = 0; i < count; ++i) {
    in[i] = rng.next_signed();
    in2[i] = rng.next_signed();
  }

  std::vector<double> ord_fwd(count), unord_fwd(count), reord_fwd(count), ip(count);
  if (run_d4(in, ord_fwd.data(), Direction::kForward, true) != Status::kOk ||
      run_d4(in, unord_fwd.data(), Direction::kForward, false) != Status::kOk ||
      reorder_d4(unord_fwd.data(), reord_fwd.data(), Direction::kForward) != Status::kOk) {
    std::fprintf(stderr, "FAIL: fwd call N=%zu real=%d\n", n, real ? 1 : 0);
    return false;
  }
  if (std::memcmp(ord_fwd.data(), reord_fwd.data(), count * sizeof(double)) != 0) {
    std::fprintf(stderr, "FAIL: fwd fused ordered != unordered+reorder N=%zu real=%d\n", n,
                 real ? 1 : 0);
    return false;
  }
  std::memcpy(ip.data(), in, count * sizeof(double));
  if (run_d4(ip.data(), ip.data(), Direction::kForward, true) != Status::kOk ||
      std::memcmp(ip.data(), ord_fwd.data(), count * sizeof(double)) != 0) {
    std::fprintf(stderr, "FAIL: fwd in-place mismatch N=%zu real=%d\n", n, real ? 1 : 0);
    return false;
  }

  // Backward: fused ordered vs reorder(bwd) + unordered(bwd), out-of-place & in-place.
  std::vector<double> ord_bwd(count), bwd_in_unord(count), ref_bwd(count);
  if (reorder_d4(ord_fwd.data(), bwd_in_unord.data(), Direction::kBackward) != Status::kOk ||
      run_d4(bwd_in_unord.data(), ref_bwd.data(), Direction::kBackward, false) != Status::kOk ||
      run_d4(ord_fwd.data(), ord_bwd.data(), Direction::kBackward, true) != Status::kOk) {
    std::fprintf(stderr, "FAIL: bwd call N=%zu real=%d\n", n, real ? 1 : 0);
    return false;
  }
  if (std::memcmp(ord_bwd.data(), ref_bwd.data(), count * sizeof(double)) != 0) {
    std::fprintf(stderr, "FAIL: bwd fused ordered != reorder+unordered N=%zu real=%d\n", n,
                 real ? 1 : 0);
    return false;
  }
  std::memcpy(ip.data(), ord_fwd.data(), count * sizeof(double));
  if (run_d4(ip.data(), ip.data(), Direction::kBackward, true) != Status::kOk ||
      std::memcmp(ip.data(), ord_bwd.data(), count * sizeof(double)) != 0) {
    std::fprintf(stderr, "FAIL: bwd in-place mismatch N=%zu real=%d\n", n, real ? 1 : 0);
    return false;
  }

  // Compare against upstream PFFFTD (SNR >= 300 dB) + round-trip check.
  PFFFTD_Setup* pf = pffftd_new_setup(static_cast<int>(n), real ? PFFFT_REAL : PFFFT_COMPLEX);
  double* pf_in = static_cast<double*>(pffftd_aligned_malloc(count * sizeof(double)));
  double* pf_out = static_cast<double*>(pffftd_aligned_malloc(count * sizeof(double)));
  double* pf_w = static_cast<double*>(pffftd_aligned_malloc(count * sizeof(double)));
  std::memcpy(pf_in, in, count * sizeof(double));
  pffftd_transform_ordered(pf, pf_in, pf_out, pf_w, PFFFT_FORWARD);
  const double fwd_snr = compute_snr_db(ord_fwd.data(), pf_out, count);
  std::vector<double> scaled_rt(count);
  for (std::size_t i = 0; i < count; ++i) scaled_rt[i] = ord_bwd[i] / static_cast<double>(n);
  const double rt_snr = compute_snr_db(scaled_rt.data(), in, count);
  pffftd_aligned_free(pf_w);
  pffftd_aligned_free(pf_out);
  pffftd_aligned_free(pf_in);
  pffftd_destroy_setup(pf);
  if (fwd_snr < 300.0 || rt_snr < 300.0) {
    std::fprintf(stderr, "FAIL: N=%zu real=%d fwd_SNR=%.2f rt_SNR=%.2f\n", n, real ? 1 : 0,
                 fwd_snr, rt_snr);
    return false;
  }

  // Spectral convolution (no_accu & accumulate) for both kReal and kComplex on small/medium N.
  if (n <= 480u) {
    std::vector<double> spec_b(count), conv_spec(count, 0.0), conv_time(count), acc_spec(count, 0.25);
    run_d4(in2, spec_b.data(), Direction::kForward, false);
    const double scale = 1.0 / static_cast<double>(n);
    k::ZConvolveNoAccuDouble4(unord_fwd.data(), spec_b.data(), conv_spec.data(), count, scale, kind);
    k::ZConvolveAccumulateDouble4(unord_fwd.data(), spec_b.data(), acc_spec.data(), count, scale,
                                  kind);
    run_d4(conv_spec.data(), conv_time.data(), Direction::kBackward, false);
    for (std::size_t i = 0; i < count; ++i) {
      if (std::abs(acc_spec[i] - (0.25 + conv_spec[i])) > 1e-12) {
        std::fprintf(stderr, "FAIL: zconvolve acc mismatch N=%zu real=%d idx=%zu\n", n,
                     real ? 1 : 0, i);
        return false;
      }
    }
    if (real) {
      for (std::size_t i = 0; i < n; ++i) {
        double ref = 0.0;
        for (std::size_t j = 0; j < n; ++j) ref += in[j] * in2[(i + n - j) % n];
        if (std::abs(conv_time[i] - ref) > 1e-10) {
          std::fprintf(stderr, "FAIL: real circular conv mismatch N=%zu idx=%zu\n", n, i);
          return false;
        }
      }
    } else {
      for (std::size_t i = 0; i < n; ++i) {
        double rr = 0.0, ri = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
          const std::size_t m = (i + n - j) % n;
          rr += in[2u * j] * in2[2u * m] - in[2u * j + 1u] * in2[2u * m + 1u];
          ri += in[2u * j] * in2[2u * m + 1u] + in[2u * j + 1u] * in2[2u * m];
        }
        if (std::abs(conv_time[2u * i] - rr) > 1e-10 ||
            std::abs(conv_time[2u * i + 1u] - ri) > 1e-10) {
          std::fprintf(stderr, "FAIL: complex circular conv mismatch N=%zu idx=%zu\n", n, i);
          return false;
        }
      }
    }
  }
  return true;
}
#endif

}  // namespace

int main() {
  if (!check_dispatch_policy()) return 1;
#if HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE
  for (std::size_t n : {32u, 96u, 128u, 160u, 480u, 1536u, 48000u}) {
    if (!check_double4_size(n, TransformKind::kReal)) return 1;
  }
  for (std::size_t n : {32u, 96u, 128u, 160u, 480u, 1536u, 48000u}) {
    if (!check_double4_size(n, TransformKind::kComplex)) return 1;
  }
#endif
  std::printf("All Double4Pair real & complex kernel and policy tests PASSED.\n");
  return 0;
}
