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

#if HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE
// Direct validation of the logical 4-lane double prototype (2 x CappedTag<double, 2>)
// on any host with 2-lane double vectors (including x86-64), checking pass order,
// unaligned ordered/unordered/in-place transforms, reorder, convolution (block-0
// DC/Nyquist + aliasing + KB=2), and zero-phase filtering against upstream pffftd.
bool test_double4_n96_real_proto() {
  namespace k = hwymypffft::HWY_NAMESPACE;
  constexpr std::size_t n = 96u;
  constexpr std::size_t w = 4u;
  constexpr std::size_t ncvec = (n / 2u) / w;
  constexpr std::size_t n_sub = n / w;

  int ifac[hwymypffft::detail::kIfacMaxSize]{};
  hwymypffft::detail::PassGeom passes[hwymypffft::detail::kIfacMaxSize]{};
  auto e_tw = hwy::AllocateAligned<double>(2u * ncvec * (w - 1u));
  auto p_tw = hwy::AllocateAligned<double>(2u * ncvec + 4u);
  auto scratch = hwy::AllocateAligned<double>(n);
  std::memset(p_tw.get(), 0, (2u * ncvec + 4u) * sizeof(double));
  hwymypffft::detail::InitFinalizeTwiddles<double>(n, ncvec, w, e_tw.get());
  if (!hwymypffft::detail::InitRealTwiddles<double>(static_cast<int>(n_sub), p_tw.get(), ifac, w)) {
    std::fprintf(stderr, "FAIL: double4 proto InitRealTwiddles(24)\n");
    return false;
  }
  const std::size_t nf = static_cast<std::size_t>(ifac[1]);
  hwymypffft::detail::BuildPassPlan(n_sub, ifac, false, passes);
  if (nf != 2u || passes[0].ip != 4u || passes[0].l1 != 1u || passes[0].ido != 6u ||
      passes[1].ip != 6u || passes[1].l1 != 4u || passes[1].ido != 1u) {
    std::fprintf(stderr, "FAIL: double4 proto unexpected pass plan for n_sub=24\n");
    return false;
  }

  // Offset by +1 double to verify unaligned LoadU/StoreU safety.
  std::vector<double> in_raw(n + 3u, 0.0), out_raw(n + 3u, 0.0), rt_raw(n + 3u, 0.0);
  std::vector<double> unord_raw(n + 3u, 0.0), reord_raw(n + 3u, 0.0), in2_raw(n + 3u, 0.0);
  double* in = in_raw.data() + 1;
  double* out = out_raw.data() + 1;
  double* rt = rt_raw.data() + 1;
  double* unord = unord_raw.data() + 1;
  double* reord = reord_raw.data() + 1;
  double* in2 = in2_raw.data() + 1;
  for (std::size_t i = 0; i < n; ++i) {
    in[i] = std::sin(0.17 * static_cast<double>(i) + 0.3);
    in2[i] = std::cos(0.11 * static_cast<double>(i) - 0.4);
  }

  k::TransformRealDouble4Proto(in, out, scratch.get(), e_tw.get(), p_tw.get(), n, ncvec, nf,
                               passes, hwymypffft::Direction::kForward, true);
  k::TransformRealDouble4Proto(out, rt, scratch.get(), e_tw.get(), p_tw.get(), n, ncvec, nf,
                               passes, hwymypffft::Direction::kBackward, true);
  k::TransformRealDouble4Proto(in, unord, scratch.get(), e_tw.get(), p_tw.get(), n, ncvec, nf,
                               passes, hwymypffft::Direction::kForward, false);
  k::RunReorderDouble4(unord, reord, n, hwymypffft::Direction::kForward);

  // In-place ordered forward + backward check.
  std::vector<double> ip(in, in + n);
  k::TransformRealDouble4Proto(ip.data(), ip.data(), scratch.get(), e_tw.get(), p_tw.get(), n,
                               ncvec, nf, passes, hwymypffft::Direction::kForward, true);
  if (std::memcmp(ip.data(), out, n * sizeof(double)) != 0 ||
      std::memcmp(reord, out, n * sizeof(double)) != 0) {
    std::fprintf(stderr, "FAIL: double4 proto in-place or reorder mismatch\n");
    return false;
  }

  PFFFTD_Setup* pf = pffftd_new_setup(static_cast<int>(n), PFFFT_REAL);
  double* pf_in = static_cast<double*>(pffftd_aligned_malloc(n * sizeof(double)));
  double* pf_out = static_cast<double*>(pffftd_aligned_malloc(n * sizeof(double)));
  double* pf_w = static_cast<double*>(pffftd_aligned_malloc(n * sizeof(double)));
  std::memcpy(pf_in, in, n * sizeof(double));
  pffftd_transform_ordered(pf, pf_in, pf_out, pf_w, PFFFT_FORWARD);

  double sig = 0.0, err = 0.0, rt_err = 0.0, in_sq = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sig += pf_out[i] * pf_out[i];
    const double d = out[i] - pf_out[i];
    err += d * d;
    in_sq += in[i] * in[i];
    const double drt = rt[i] / static_cast<double>(n) - in[i];
    rt_err += drt * drt;
  }
  pffftd_aligned_free(pf_w);
  pffftd_aligned_free(pf_out);
  pffftd_aligned_free(pf_in);
  pffftd_destroy_setup(pf);

  const double snr = (err == 0.0) ? 350.0 : (10.0 * std::log10(sig / err));
  const double rt_snr = (rt_err == 0.0) ? 350.0 : (10.0 * std::log10(in_sq / rt_err));
  if (snr < 310.0 || rt_snr < 310.0) {
    std::fprintf(stderr, "FAIL: double4 proto N=96 real SNR=%.2f rt_SNR=%.2f\n", snr, rt_snr);
    return false;
  }

  // Verify spectral convolution (no_accu, accumulate, aliasing out==a) vs circular convolution.
  std::vector<double> spec_b(n), conv_spec(n, 0.0), conv_time(n), acc_spec(n, 0.5);
  k::TransformRealDouble4Proto(in2, spec_b.data(), scratch.get(), e_tw.get(), p_tw.get(), n, ncvec,
                               nf, passes, hwymypffft::Direction::kForward, false);
  const double scale = 1.0 / static_cast<double>(n);
  k::ZConvolveNoAccuDouble4(unord, spec_b.data(), conv_spec.data(), n, scale);
  std::vector<double> alias_spec(unord, unord + n);
  k::ZConvolveNoAccuDouble4(alias_spec.data(), spec_b.data(), alias_spec.data(), n, scale);
  k::ZConvolveAccumulateDouble4(unord, spec_b.data(), acc_spec.data(), n, scale);
  k::TransformRealDouble4Proto(conv_spec.data(), conv_time.data(), scratch.get(), e_tw.get(),
                               p_tw.get(), n, ncvec, nf, passes, hwymypffft::Direction::kBackward,
                               false);
  for (std::size_t i = 0; i < n; ++i) {
    double ref = 0.0;
    for (std::size_t j = 0; j < n; ++j) ref += in[j] * in2[(i + n - j) % n];
    if (std::abs(conv_time[i] - ref) > 1e-11 ||
        std::abs(alias_spec[i] - conv_spec[i]) > 1e-13 ||
        std::abs(acc_spec[i] - (0.5 + conv_spec[i])) > 1e-13) {
      std::fprintf(stderr, "FAIL: double4 proto zconvolve mismatch at %zu\n", i);
      return false;
    }
  }

  // Verify zero-phase convert + convolve on a symmetric linear-phase kernel.
  std::vector<double> h(n, 0.0), H(n), Hzp(n), y_spec(n), y_time(n);
  h[0] = 0.5;
  h[1] = 0.25;
  h[n - 1u] = 0.25;
  k::TransformRealDouble4Proto(h.data(), H.data(), scratch.get(), e_tw.get(), p_tw.get(), n, ncvec,
                               nf, passes, hwymypffft::Direction::kForward, false);
  k::ZConvertZeroPhaseDouble4(H.data(), Hzp.data(), n, scale);
  k::ZConvolveZeroPhaseDouble4(unord, Hzp.data(), y_spec.data(), n);
  k::TransformRealDouble4Proto(y_spec.data(), y_time.data(), scratch.get(), e_tw.get(), p_tw.get(),
                               n, ncvec, nf, passes, hwymypffft::Direction::kBackward, false);
  for (std::size_t i = 0; i < n; ++i) {
    const double ref = 0.5 * in[i] + 0.25 * in[(i + n - 1u) % n] + 0.25 * in[(i + 1u) % n];
    if (std::abs(y_time[i] - ref) > 1e-11) {
      std::fprintf(stderr, "FAIL: double4 proto zero-phase mismatch at %zu\n", i);
      return false;
    }
  }
  return true;
}
#endif

template <class D, typename T = hn::TFromD<D>>
bool test_real_finalize_ordered(D d) {
  namespace k = hwymypffft::HWY_NAMESPACE;
  if constexpr (!k::kFuseRealFinalizeOrdered<D>) {
    (void)d;
    return true;
  } else {
    const std::size_t w = hn::Lanes(d);
    if (w != 2u && w != 4u && w != 8u) return true;
    constexpr std::size_t kMaxW = hn::MaxLanes(D{});
    HWY_ALIGN T tile_scratch[2u * kMaxW * kMaxW + 2u * kMaxW];

    for (const std::size_t dk : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{5}}) {
      const std::size_t ncvec = dk * w;
      const std::size_t n = 2u * w * ncvec;
      auto e_tw = hwy::AllocateAligned<T>(2u * ncvec * (w - 1u));
      auto w_tw = hwy::AllocateAligned<double>(4u * w);
      hwymypffft::detail::InitFinalizeTwiddles<T>(n, ncvec, w, e_tw.get());
      hwymypffft::detail::InitWideTwiddles(w, w_tw.get());

      for (const std::size_t misalign : {std::size_t{0}, std::size_t{1}}) {
        std::vector<T> in_raw(n + 3u), tmp_raw(n + 3u), ref_raw(n + 3u), fused_raw(n + 3u);
        T* in = in_raw.data() + misalign;
        T* tmp = tmp_raw.data() + misalign;
        T* ref = ref_raw.data() + misalign;
        T* fused = fused_raw.data() + misalign;
        for (std::size_t i = 0; i < n; ++i) {
          in[i] = static_cast<T>(std::sin(0.23 * static_cast<double>(i) + 0.17) -
                                 0.5 * std::cos(0.11 * static_cast<double>(i)));
        }
        k::RealFinalize(d, ncvec, in, tmp, e_tw.get(), w_tw.get(), tile_scratch);
        k::RunReorder(d, tmp, ref, n, hwymypffft::TransformKind::kReal,
                      hwymypffft::Direction::kForward);
        k::RealFinalizeOrdered(d, ncvec, in, fused, e_tw.get(), w_tw.get(), tile_scratch);
        if (std::memcmp(ref, fused, n * sizeof(T)) != 0) {
          std::fprintf(stderr,
                       "FAIL: RealFinalizeOrdered mismatch w=%zu dk=%zu misalign=%zu\n",
                       w, dk, misalign);
          return false;
        }
      }
    }

    // Verify TransformInternal parity (unsplit + forced split, out-of-place + in-place).
    const std::size_t n = 16u * w * w;  // dk = 8, nf >= 4
    const std::size_t ncvec = (n / 2u) / w;
    const std::size_t n_sub = n / w;
    int ifac[hwymypffft::detail::kIfacMaxSize]{};
    hwymypffft::detail::PassGeom passes[hwymypffft::detail::kIfacMaxSize]{};
    auto e_tw = hwy::AllocateAligned<T>(2u * ncvec * (w - 1u));
    auto p_tw = hwy::AllocateAligned<T>(2u * ncvec + 4u);
    auto w_tw = hwy::AllocateAligned<double>(4u * w);
    auto scratch = hwy::AllocateAligned<T>(n);
    std::memset(p_tw.get(), 0, (2u * ncvec + 4u) * sizeof(T));
    hwymypffft::detail::InitFinalizeTwiddles<T>(n, ncvec, w, e_tw.get());
    hwymypffft::detail::InitWideTwiddles(w, w_tw.get());
    if (!hwymypffft::detail::InitRealTwiddles<T>(static_cast<int>(n_sub), p_tw.get(), ifac, w)) {
      return false;
    }
    const std::size_t nf = static_cast<std::size_t>(ifac[1]);
    hwymypffft::detail::BuildPassPlan(n_sub, ifac, false, passes);

    std::vector<T> in(n), unord(n), reord(n), ord_oop(n), ord_ip(n);
    for (std::size_t i = 0; i < n; ++i) {
      in[i] = static_cast<T>(std::sin(0.19 * static_cast<double>(i) + 0.4));
    }
    for (const std::size_t split_bytes : {static_cast<std::size_t>(-1), std::size_t{256}}) {
      k::TransformInternal(d, in.data(), unord.data(), scratch.get(), e_tw.get(), p_tw.get(),
                           w_tw.get(), n, ncvec, nf, passes, hwymypffft::TransformKind::kReal,
                           hwymypffft::Direction::kForward, false, split_bytes);
      k::RunReorder(d, unord.data(), reord.data(), n, hwymypffft::TransformKind::kReal,
                    hwymypffft::Direction::kForward);
      k::TransformInternal(d, in.data(), ord_oop.data(), scratch.get(), e_tw.get(), p_tw.get(),
                           w_tw.get(), n, ncvec, nf, passes, hwymypffft::TransformKind::kReal,
                           hwymypffft::Direction::kForward, true, split_bytes);
      ord_ip = in;
      k::TransformInternal(d, ord_ip.data(), ord_ip.data(), scratch.get(), e_tw.get(), p_tw.get(),
                           w_tw.get(), n, ncvec, nf, passes, hwymypffft::TransformKind::kReal,
                           hwymypffft::Direction::kForward, true, split_bytes);
      if (std::memcmp(reord.data(), ord_oop.data(), n * sizeof(T)) != 0 ||
          std::memcmp(reord.data(), ord_ip.data(), n * sizeof(T)) != 0) {
        std::fprintf(stderr, "FAIL: TransformInternal fused real ordered mismatch w=%zu split=%zu\n",
                     w, split_bytes);
        return false;
      }
    }
    return true;
  }
}

}  // namespace

int main() {
#if HWY_TARGET != HWY_SCALAR && !HWY_HAVE_SCALABLE && !HWY_TARGET_IS_SVE
  if constexpr (hn::MaxLanes(hn::CappedTag<double, 2>{}) == 2u) {
    if (!test_double4_n96_real_proto()) return 1;
  }
#endif
  if (!test_real_finalize_ordered(hn::CappedTag<float, 2>{}) ||
      !test_real_finalize_ordered(hn::CappedTag<float, 4>{}) ||
      !test_real_finalize_ordered(hn::CappedTag<double, 2>{})) {
    return 1;
  }
  if constexpr (hn::MaxLanes(hn::ScalableTag<double>{}) >= 4u) {
    if (!test_real_finalize_ordered(hn::CappedTag<double, 4>{})) return 1;
  }
  if constexpr (hn::MaxLanes(hn::ScalableTag<float>{}) >= 8u) {
    if (!test_real_finalize_ordered(hn::CappedTag<float, 8>{})) return 1;
  }
  if constexpr (hn::MaxLanes(hn::ScalableTag<double>{}) >= 8u) {
    if (!test_real_finalize_ordered(hn::CappedTag<double, 8>{})) return 1;
  }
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
