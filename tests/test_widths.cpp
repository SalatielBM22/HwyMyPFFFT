// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Explicit multi-width SIMD verification: tests W=1 (scalar), W=2, W=4
// Highway kernel paths (TransformInternal, CplxFinalize/Preprocess,
// RealFinalize/Preprocess, RunReorder, ZConvolve*) on both float and double
// against upstream marton78/pffft, verifying width-agnostic scalability.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "src/target_policy.hpp"  // the kernels under test must be the library's

#include <hwy/aligned_allocator.h>
#include <hwy/highway.h>

#include "hwymypffft/plan.hpp"
#include "pffft/pffft.h"
#include "pffft/pffft_double.h"
#include "src/pffft_hwy-inl.hpp"

namespace {

namespace hn = hwy::HWY_NAMESPACE;

template <class D, typename T = hn::TFromD<D>>
bool test_width_transform(D d, std::size_t n, hwymypffft::TransformKind kind) {
  const std::size_t w = hn::Lanes(d);
  const std::size_t req_mult = (kind == hwymypffft::TransformKind::kReal) ? (2u * w * w) : (w * w);
  if ((n % req_mult) != 0u) return true;

  const std::size_t count = (kind == hwymypffft::TransformKind::kReal) ? n : (2u * n);
  const std::size_t ncvec = ((kind == hwymypffft::TransformKind::kReal) ? (n / 2u) : n) / w;
  const std::size_t n_sub = n / w;

  int ifac[hwymypffft::detail::kIfacMaxSize]{};
  hwymypffft::detail::PassGeom passes[hwymypffft::detail::kIfacMaxSize]{};
  auto e_tw = hwy::AllocateAligned<T>((w > 1u) ? (2u * ncvec * (w - 1u)) : 1u);
  auto p_tw = hwy::AllocateAligned<T>(2u * ncvec + 4u);
  auto w_tw = hwy::AllocateAligned<double>(4u * w);
  auto scratch = hwy::AllocateAligned<T>(count);
  std::memset(p_tw.get(), 0, (2u * ncvec + 4u) * sizeof(T));

  hwymypffft::detail::InitFinalizeTwiddles<T>(n, ncvec, w, e_tw.get());
  hwymypffft::detail::InitWideTwiddles(w, w_tw.get());
  const bool ok_tw = (kind == hwymypffft::TransformKind::kReal)
                         ? hwymypffft::detail::InitRealTwiddles<T>(static_cast<int>(n_sub),
                                                                   p_tw.get(), ifac, w)
                         : hwymypffft::detail::InitComplexTwiddles<T>(static_cast<int>(n_sub),
                                                                      p_tw.get(), ifac);
  if (!ok_tw) {
    std::fprintf(stderr, "FAIL: width=%zu init twiddles N=%zu kind=%d\n",
                 w, n, static_cast<int>(kind));
    return false;
  }
  const std::size_t nf = static_cast<std::size_t>(ifac[1]);
  hwymypffft::detail::BuildPassPlan(n_sub, ifac, kind == hwymypffft::TransformKind::kComplex, passes);

  std::vector<T> in(count), out(count), rt(count);
  for (std::size_t i = 0; i < count; ++i) {
    in[i] = static_cast<T>(std::sin(0.17 * static_cast<double>(i) + 0.3));
  }

  hwymypffft::HWY_NAMESPACE::TransformInternal(
      d, in.data(), out.data(), scratch.get(), e_tw.get(), p_tw.get(), w_tw.get(),
      n, ncvec, nf, passes, kind, hwymypffft::Direction::kForward, true, SIZE_MAX);

  hwymypffft::HWY_NAMESPACE::TransformInternal(
      d, out.data(), rt.data(), scratch.get(), e_tw.get(), p_tw.get(), w_tw.get(),
      n, ncvec, nf, passes, kind, hwymypffft::Direction::kBackward, true, SIZE_MAX);

  // Compare against upstream pffft_transform_ordered / pffftd_transform_ordered
  const pffft_transform_t pf_kind =
      (kind == hwymypffft::TransformKind::kReal) ? PFFFT_REAL : PFFFT_COMPLEX;
  std::vector<double> ref(count);
  if constexpr (std::is_same_v<T, float>) {
    PFFFT_Setup* pf = pffft_new_setup(static_cast<int>(n), pf_kind);
    float* pf_in = static_cast<float*>(pffft_aligned_malloc(count * sizeof(float)));
    float* pf_out = static_cast<float*>(pffft_aligned_malloc(count * sizeof(float)));
    float* pf_w = static_cast<float*>(pffft_aligned_malloc(count * sizeof(float)));
    std::memcpy(pf_in, in.data(), count * sizeof(float));
    pffft_transform_ordered(pf, pf_in, pf_out, pf_w, PFFFT_FORWARD);
    for (std::size_t i = 0; i < count; ++i) ref[i] = static_cast<double>(pf_out[i]);
    pffft_aligned_free(pf_w);
    pffft_aligned_free(pf_out);
    pffft_aligned_free(pf_in);
    pffft_destroy_setup(pf);
  } else {
    PFFFTD_Setup* pf = pffftd_new_setup(static_cast<int>(n), pf_kind);
    double* pf_in = static_cast<double*>(pffftd_aligned_malloc(count * sizeof(double)));
    double* pf_out = static_cast<double*>(pffftd_aligned_malloc(count * sizeof(double)));
    double* pf_w = static_cast<double*>(pffftd_aligned_malloc(count * sizeof(double)));
    std::memcpy(pf_in, in.data(), count * sizeof(double));
    pffftd_transform_ordered(pf, pf_in, pf_out, pf_w, PFFFT_FORWARD);
    for (std::size_t i = 0; i < count; ++i) ref[i] = pf_out[i];
    pffftd_aligned_free(pf_w);
    pffftd_aligned_free(pf_out);
    pffftd_aligned_free(pf_in);
    pffftd_destroy_setup(pf);
  }

  double sig = 0.0, err = 0.0, rt_err = 0.0, in_sq = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double r = ref[i];
    const double df = static_cast<double>(out[i]) - r;
    sig += r * r;
    err += df * df;
    const double iv = static_cast<double>(in[i]);
    const double drt = static_cast<double>(rt[i]) / static_cast<double>(n) - iv;
    in_sq += iv * iv;
    rt_err += drt * drt;
  }
  const double snr = (err == 0.0) ? 350.0 : (10.0 * std::log10(sig / err));
  const double rt_snr = (rt_err == 0.0) ? 350.0 : (10.0 * std::log10(in_sq / rt_err));
  const double min_snr = std::is_same_v<T, float> ? 120.0 : 290.0;
  if (snr < min_snr || rt_snr < min_snr) {
    std::fprintf(stderr, "FAIL: width=%zu f%zu N=%zu kind=%d SNR=%.2f rt_SNR=%.2f\n",
                 w, sizeof(T) * 8u, n, static_cast<int>(kind), snr, rt_snr);
    return false;
  }
  return true;
}

// Whole-cache-line stores only change the order in which a radix-4 pass writes
// its output, so each variant must be bit-identical to the plain pass, both for
// row lengths that fill lines (multiples of 4 vectors) and for those that fall
// back to the plain loop.
template <class D, class Plain, class Lines, typename T = hn::TFromD<D>>
bool test_whole_lines(D d, const char* name, std::size_t ido, std::size_t l1, Plain plain_pass,
                      Lines lines_pass) {
  const std::size_t w = hn::Lanes(d);
  const std::size_t count = 4u * l1 * ido * w;
  auto cc = hwy::AllocateAligned<T>(count);
  auto plain = hwy::AllocateAligned<T>(count);
  auto lines = hwy::AllocateAligned<T>(count);
  auto wa = hwy::AllocateAligned<T>(3u * ido);
  for (std::size_t i = 0; i < count; ++i) {
    cc[i] = static_cast<T>(std::sin(0.17 * static_cast<double>(i) + 0.3));
    plain[i] = T{0};
    lines[i] = T{0};
  }
  for (std::size_t i = 0; i < 3u * ido; ++i) {
    wa[i] = static_cast<T>(std::cos(0.11 * static_cast<double>(i) + 0.7));
  }
  plain_pass(cc.get(), plain.get(), wa.get(), wa.get() + ido, wa.get() + 2u * ido);
  lines_pass(cc.get(), lines.get(), wa.get(), wa.get() + ido, wa.get() + 2u * ido);
  if (std::memcmp(plain.get(), lines.get(), count * sizeof(T)) != 0) {
    std::fprintf(stderr, "FAIL: %s whole-line output differs, width=%zu f%zu ido=%zu l1=%zu\n",
                 name, w, sizeof(T) * 8u, ido, l1);
    return false;
  }
  return true;
}

template <class D, typename T = hn::TFromD<D>>
bool test_radix4_whole_lines(D d) {
  namespace k = hwymypffft::HWY_NAMESPACE;
  for (const std::size_t ido : {1u, 2u, 4u, 6u, 8u, 12u, 16u, 64u}) {
    for (const std::size_t l1 : {1u, 2u, 5u}) {
      const auto f = [&](auto pass) {
        return [=](const T* cc, T* ch, const T* w1, const T* w2, const T* w3) {
          pass(d, ido, l1, cc, ch, w1, w2, w3);
        };
      };
      bool ok = test_whole_lines(d, "RadF4", ido, l1, f([](auto... a) { k::RadF4(a...); }),
                                 f([](auto... a) { k::RadF4Lines(a...); })) &&
                test_whole_lines(d, "RadB4", ido, l1, f([](auto... a) { k::RadB4(a...); }),
                                 f([](auto... a) { k::RadB4Lines(a...); }));
      // complex passes take the row length in vectors (re, im), always even
      if (ido % 2u == 0u) {
        ok = ok &&
             test_whole_lines(d, "PassCplx4 forward", ido, l1,
                              f([](auto... a) { k::PassCplx4<-1>(a...); }),
                              f([](auto... a) { k::PassCplx4Lines<-1>(a...); })) &&
             test_whole_lines(d, "PassCplx4 backward", ido, l1,
                              f([](auto... a) { k::PassCplx4<+1>(a...); }),
                              f([](auto... a) { k::PassCplx4Lines<+1>(a...); }));
      }
      if (!ok) return false;
    }
  }
  return true;
}

}  // namespace

int main() {
  if (!test_radix4_whole_lines(hn::CappedTag<float, 4>{}) ||
      !test_radix4_whole_lines(hn::CappedTag<double, 2>{}) ||
      !test_radix4_whole_lines(hn::ScalableTag<float>{})) {
    return 1;
  }
  const std::size_t sizes[] = {16, 32, 48, 64, 96, 128, 160, 192, 256, 384, 512, 1024};
  for (std::size_t n : sizes) {
    for (auto kind : {hwymypffft::TransformKind::kComplex, hwymypffft::TransformKind::kReal}) {
      if (!hwymypffft::is_valid_transform_size(n, kind)) continue;
      if (!test_width_transform(hn::CappedTag<float, 1>{}, n, kind) ||
          !test_width_transform(hn::CappedTag<float, 2>{}, n, kind) ||
          !test_width_transform(hn::CappedTag<float, 4>{}, n, kind) ||
          !test_width_transform(hn::CappedTag<double, 1>{}, n, kind) ||
          !test_width_transform(hn::CappedTag<double, 2>{}, n, kind)) {
        return 1;
      }
      if constexpr (hn::MaxLanes(hn::ScalableTag<float>{}) >= 8u) {
        if (!test_width_transform(hn::CappedTag<float, 8>{}, n, kind)) return 1;
      }
      if constexpr (hn::MaxLanes(hn::ScalableTag<double>{}) >= 4u) {
        if (!test_width_transform(hn::CappedTag<double, 4>{}, n, kind)) return 1;
      }
      if constexpr (hn::MaxLanes(hn::ScalableTag<float>{}) >= 16u) {
        if (!test_width_transform(hn::CappedTag<float, 16>{}, n, kind)) return 1;
      }
      if constexpr (hn::MaxLanes(hn::ScalableTag<double>{}) >= 8u) {
        if (!test_width_transform(hn::CappedTag<double, 8>{}, n, kind)) return 1;
      }
    }
  }
  std::printf("All multi-width (up to native lanes; f32 & f64; real & complex) kernel tests passed.\n");
  return 0;
}
