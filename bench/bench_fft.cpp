// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Gate 5 Anti-Artifact Single-Process Benchmark Harness:
// - Links HwyMyPFFFT and upstream marton78/pffft in the same process.
// - Pre-timing numerical SNR gate on every cell (f32 > 120 dB, f64 > 290 dB).
// - Globally Fisher-Yates interleaved rounds (default 31) across:
//     * HwyMyPFFFT
//     * HwyMyPFFFT_AA (independent allocation A/A noise-floor band)
//     * marton78/pffft
// - Per-call RT tail latencies (p50, p95, p99, p99.9, max in ns; >= 2000 samples).
// - Emits CSV to --csv <path> for reproducible post-processing.
// - --target <NAME> times one Highway target (--list-targets), against the
//   upstream variant of the same width; --sizes <n,n,...> picks the sizes.

#include "src/target_policy.hpp"  // lists the targets the library has

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

#include <hwy/aligned_allocator.h>

#include "bench/bench_targets.hpp"
#include "hwymypffft/hwymypffft.hpp"
#include "pffft/pffft.h"
#include "pffft/pffft_double.h"

namespace {

using Clock = std::chrono::steady_clock;

template <typename T>
inline void do_not_optimize(const T* ptr) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
  // MSVC has no inline asm on x64: publish the pointer, then fence the compiler.
  static const void* volatile sink;
  sink = ptr;
  std::atomic_signal_fence(std::memory_order_seq_cst);
#else
  asm volatile("" : : "r"(ptr) : "memory");
#endif
}

enum class BenchOp {
  kOrderedFwd,
  kUnorderedFwd,
  kZConvolveAcc,
};

const char* op_name(BenchOp op) {
  switch (op) {
    case BenchOp::kOrderedFwd: return "ordered_fwd";
    case BenchOp::kUnorderedFwd: return "unordered_fwd";
    case BenchOp::kZConvolveAcc: return "zconvolve_acc";
  }
  return "unknown";
}

struct Stats {
  double median = 0.0;
  double iqr = 0.0;
};

struct RtPercentiles {
  double p50 = 0.0;
  double p95 = 0.0;
  double p99 = 0.0;
  double p999 = 0.0;
  double max = 0.0;
};

double percentile_sorted(const std::vector<double>& v, double q) {
  if (v.empty()) return 0.0;
  const double pos = q * static_cast<double>(v.size() - 1u);
  const std::size_t idx = static_cast<std::size_t>(pos);
  const double frac = pos - static_cast<double>(idx);
  if (idx + 1u >= v.size()) return v.back();
  return v[idx] * (1.0 - frac) + v[idx + 1u] * frac;
}

Stats summarize_rounds(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  Stats s;
  s.median = percentile_sorted(v, 0.50);
  s.iqr = percentile_sorted(v, 0.75) - percentile_sorted(v, 0.25);
  return s;
}

RtPercentiles summarize_rt(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  RtPercentiles r;
  r.p50 = percentile_sorted(v, 0.50);
  r.p95 = percentile_sorted(v, 0.95);
  r.p99 = percentile_sorted(v, 0.99);
  r.p999 = percentile_sorted(v, 0.999);
  r.max = v.empty() ? 0.0 : v.back();
  return r;
}

template <typename T>
double compute_snr_db(const T* test, const T* ref, std::size_t count) {
  double sig = 0.0;
  double err = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double r = static_cast<double>(ref[i]);
    const double d = static_cast<double>(test[i]) - r;
    sig += r * r;
    err += d * d;
  }
  if (err == 0.0) return 350.0;
  return 10.0 * std::log10(sig / err);
}

// Thin traits wrapper around upstream marton78/pffft (float + double)
template <typename T>
struct UpstreamPffft;

template <>
struct UpstreamPffft<float> {
  PFFFT_Setup* setup = nullptr;
  float* in = nullptr;
  float* b = nullptr;
  float* out = nullptr;
  float* work = nullptr;
  std::size_t count = 0;

  void init(std::size_t n, hwymypffft::TransformKind kind, int variant) {
    count = (kind == hwymypffft::TransformKind::kReal) ? n : (2u * n);
    pffft_tuning_t tuning{};
    pffft_default_tuning(&tuning, sizeof(tuning));
    tuning.variant = variant;
    setup = pffft_new_setup_tuned(
        static_cast<int>(n), kind == hwymypffft::TransformKind::kReal ? PFFFT_REAL : PFFFT_COMPLEX,
        &tuning);
    in = static_cast<float*>(pffft_aligned_malloc(count * sizeof(float)));
    b = static_cast<float*>(pffft_aligned_malloc(count * sizeof(float)));
    out = static_cast<float*>(pffft_aligned_malloc(count * sizeof(float)));
    work = static_cast<float*>(pffft_aligned_malloc(count * sizeof(float)));
  }
  ~UpstreamPffft() {
    if (work) pffft_aligned_free(work);
    if (out) pffft_aligned_free(out);
    if (b) pffft_aligned_free(b);
    if (in) pffft_aligned_free(in);
    if (setup) pffft_destroy_setup(setup);
  }
  void ordered_fwd() { pffft_transform_ordered(setup, in, out, work, PFFFT_FORWARD); }
  void unordered_fwd() { pffft_transform(setup, in, out, work, PFFFT_FORWARD); }
  void zconvolve_acc(float scale) { pffft_zconvolve_accumulate(setup, in, b, out, scale); }
  const char* variant_name() const { return pffft_variant_in_use(setup); }
};

template <>
struct UpstreamPffft<double> {
  PFFFTD_Setup* setup = nullptr;
  double* in = nullptr;
  double* b = nullptr;
  double* out = nullptr;
  double* work = nullptr;
  std::size_t count = 0;

  void init(std::size_t n, hwymypffft::TransformKind kind, int variant) {
    count = (kind == hwymypffft::TransformKind::kReal) ? n : (2u * n);
    pffft_tuning_t tuning{};
    pffftd_default_tuning(&tuning, sizeof(tuning));
    tuning.variant = variant;
    setup = pffftd_new_setup_tuned(
        static_cast<int>(n), kind == hwymypffft::TransformKind::kReal ? PFFFT_REAL : PFFFT_COMPLEX,
        &tuning);
    in = static_cast<double*>(pffftd_aligned_malloc(count * sizeof(double)));
    b = static_cast<double*>(pffftd_aligned_malloc(count * sizeof(double)));
    out = static_cast<double*>(pffftd_aligned_malloc(count * sizeof(double)));
    work = static_cast<double*>(pffftd_aligned_malloc(count * sizeof(double)));
  }
  ~UpstreamPffft() {
    if (work) pffftd_aligned_free(work);
    if (out) pffftd_aligned_free(out);
    if (b) pffftd_aligned_free(b);
    if (in) pffftd_aligned_free(in);
    if (setup) pffftd_destroy_setup(setup);
  }
  void ordered_fwd() { pffftd_transform_ordered(setup, in, out, work, PFFFT_FORWARD); }
  void unordered_fwd() { pffftd_transform(setup, in, out, work, PFFFT_FORWARD); }
  void zconvolve_acc(double scale) { pffftd_zconvolve_accumulate(setup, in, b, out, scale); }
  const char* variant_name() const { return pffftd_variant_in_use(setup); }
};

struct BenchConfig {
  std::size_t rounds = 31;
  std::size_t rt_samples = 2500;
  std::uint64_t seed = 0x5EED1234ULL;
  FILE* csv = nullptr;
  const char* target = nullptr;  // forced Highway target, if any
  int ref_variant = 0;           // upstream pffft_tuning_t::variant
};

template <typename T>
bool run_cell(std::size_t n,
              hwymypffft::TransformKind kind,
              BenchOp op,
              const BenchConfig& cfg,
              std::mt19937_64& rng) {
  const std::size_t count = (kind == hwymypffft::TransformKind::kReal) ? n : (2u * n);
  const char* dtype_str = std::is_same_v<T, float> ? "f32" : "f64";
  const char* kind_str = (kind == hwymypffft::TransformKind::kReal) ? "real" : "complex";

  hwymypffft::Plan<T> plan_a;
  hwymypffft::Plan<T> plan_aa;
  if (hwymypffft::Plan<T>::try_create(n, kind, plan_a) != hwymypffft::Status::kOk ||
      hwymypffft::Plan<T>::try_create(n, kind, plan_aa) != hwymypffft::Status::kOk) {
    std::fprintf(stderr, "FAIL: plan creation %s %s N=%zu\n", dtype_str, kind_str, n);
    return false;
  }

  if (cfg.target != nullptr && std::strcmp(plan_a.active_target_name(), cfg.target) != 0) {
    std::fprintf(stderr, "FAIL: asked for target %s, plan got %s\n", cfg.target,
                 plan_a.active_target_name());
    return false;
  }

  // Independent allocations for HwyMyPFFFT (A), HwyMyPFFFT_AA (A'), and upstream PFFFT
  auto in_a = hwy::AllocateAligned<T>(count);
  auto b_a = hwy::AllocateAligned<T>(count);
  auto out_a = hwy::AllocateAligned<T>(count);
  auto work_a = hwy::AllocateAligned<T>(count);

  // Separate padding between A and A' allocations to prevent accidental identical cache-set aliasing
  auto pad_aa = hwy::AllocateAligned<T>(192u);
  auto in_aa = hwy::AllocateAligned<T>(count);
  auto b_aa = hwy::AllocateAligned<T>(count);
  auto out_aa = hwy::AllocateAligned<T>(count);
  auto work_aa = hwy::AllocateAligned<T>(count);
  (void)pad_aa;

  UpstreamPffft<T> pf;
  pf.init(n, kind, cfg.ref_variant);
  if (pf.setup == nullptr) {
    std::fprintf(stderr, "FAIL: upstream setup %s %s N=%zu variant=%d\n", dtype_str, kind_str, n,
                 cfg.ref_variant);
    return false;
  }

  // Convolution is gated on noise: two tonal signals convolve to a result whose
  // float error is above the 120 dB limit at large N, upstream's own included.
  std::mt19937 signal(0x5EEDu);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  for (std::size_t i = 0; i < count; ++i) {
    T v1 = static_cast<T>(std::sin(0.11 * static_cast<double>(i) + 0.3) +
                          0.4 * std::cos(0.37 * static_cast<double>(i)));
    T v2 = static_cast<T>(std::cos(0.19 * static_cast<double>(i) - 0.7));
    if (op == BenchOp::kZConvolveAcc) {
      v1 = static_cast<T>(uniform(signal));
      v2 = static_cast<T>(uniform(signal));
    }
    in_a[i] = in_aa[i] = pf.in[i] = v1;
    b_a[i] = b_aa[i] = pf.b[i] = v2;
    out_a[i] = out_aa[i] = pf.out[i] = T(0);
  }

  auto va_in = plan_a.bind_spectrum(in_a.get());
  auto va_b = plan_a.bind_spectrum(b_a.get());
  auto va_out = plan_a.bind_spectrum(out_a.get());
  auto vaa_in = plan_aa.bind_spectrum(in_aa.get());
  auto vaa_b = plan_aa.bind_spectrum(b_aa.get());
  auto vaa_out = plan_aa.bind_spectrum(out_aa.get());
  const T scale = static_cast<T>(1.0 / static_cast<double>(n));

  // === Pre-timing Numerical Gate (G2/G5) ===
  const double min_snr = std::is_same_v<T, float> ? 120.0 : 290.0;
  double gate_snr = 0.0;
  if (op == BenchOp::kOrderedFwd) {
    (void)plan_a.transform_ordered(in_a.get(), out_a.get(), work_a.get(), hwymypffft::Direction::kForward);
    pf.ordered_fwd();
    gate_snr = compute_snr_db(out_a.get(), pf.out, count);
  } else if (op == BenchOp::kUnorderedFwd) {
    auto rt = hwy::AllocateAligned<T>(count);
    (void)plan_a.transform_unordered(in_a.get(), va_out, work_a.get(), hwymypffft::Direction::kForward);
    (void)plan_a.transform_unordered(out_a.get(), plan_a.bind_spectrum(rt.get()), work_a.get(),
                                     hwymypffft::Direction::kBackward);
    for (std::size_t i = 0; i < count; ++i) rt[i] *= scale;
    gate_snr = compute_snr_db(rt.get(), in_a.get(), count);
  } else {
    // Prepare real unordered spectra for both engines, convolve, inverse, and compare
    auto sa = hwy::AllocateAligned<T>(count);
    auto sb = hwy::AllocateAligned<T>(count);
    auto sc = hwy::AllocateAligned<T>(count);
    auto conv_hwy = hwy::AllocateAligned<T>(count);
    std::memset(sc.get(), 0, count * sizeof(T));
    (void)plan_a.transform_unordered(in_a.get(), plan_a.bind_spectrum(sa.get()), work_a.get(),
                                     hwymypffft::Direction::kForward);
    (void)plan_a.transform_unordered(b_a.get(), plan_a.bind_spectrum(sb.get()), work_a.get(),
                                     hwymypffft::Direction::kForward);
    (void)plan_a.zconvolve_accumulate(plan_a.bind_spectrum(sa.get()),
                                      plan_a.bind_spectrum(sb.get()),
                                      plan_a.bind_spectrum(sc.get()), scale);
    (void)plan_a.transform_unordered(sc.get(), plan_a.bind_spectrum(conv_hwy.get()), work_a.get(),
                                     hwymypffft::Direction::kBackward);

    auto pf_sa = hwy::AllocateAligned<T>(count);
    auto pf_sb = hwy::AllocateAligned<T>(count);
    auto pf_sc = hwy::AllocateAligned<T>(count);
    auto conv_pf = hwy::AllocateAligned<T>(count);
    std::memset(pf_sc.get(), 0, count * sizeof(T));
    if constexpr (std::is_same_v<T, float>) {
      pffft_transform(pf.setup, pf.in, pf_sa.get(), pf.work, PFFFT_FORWARD);
      pffft_transform(pf.setup, pf.b, pf_sb.get(), pf.work, PFFFT_FORWARD);
      pffft_zconvolve_accumulate(pf.setup, pf_sa.get(), pf_sb.get(), pf_sc.get(), scale);
      pffft_transform(pf.setup, pf_sc.get(), conv_pf.get(), pf.work, PFFFT_BACKWARD);
    } else {
      pffftd_transform(pf.setup, pf.in, pf_sa.get(), pf.work, PFFFT_FORWARD);
      pffftd_transform(pf.setup, pf.b, pf_sb.get(), pf.work, PFFFT_FORWARD);
      pffftd_zconvolve_accumulate(pf.setup, pf_sa.get(), pf_sb.get(), pf_sc.get(), scale);
      pffftd_transform(pf.setup, pf_sc.get(), conv_pf.get(), pf.work, PFFFT_BACKWARD);
    }
    gate_snr = compute_snr_db(conv_hwy.get(), conv_pf.get(), count);
    // Re-zero accumulators for timing
    std::memset(out_a.get(), 0, count * sizeof(T));
    std::memset(out_aa.get(), 0, count * sizeof(T));
    std::memset(pf.out, 0, count * sizeof(T));
  }

  if (gate_snr < min_snr) {
    std::fprintf(stderr, "GATE FAIL: %s %s %s N=%zu SNR=%.2f dB (< %.1f)\n",
                 dtype_str, kind_str, op_name(op), n, gate_snr, min_snr);
    return false;
  }

  auto run_hwy = [&]() {
    if (op == BenchOp::kOrderedFwd) {
      (void)plan_a.transform_ordered(in_a.get(), out_a.get(), work_a.get(), hwymypffft::Direction::kForward);
    } else if (op == BenchOp::kUnorderedFwd) {
      (void)plan_a.transform_unordered(in_a.get(), va_out, work_a.get(), hwymypffft::Direction::kForward);
    } else {
      (void)plan_a.zconvolve_accumulate(va_in, va_b, va_out, scale);
    }
    do_not_optimize(out_a.get());
  };

  auto run_hwy_aa = [&]() {
    if (op == BenchOp::kOrderedFwd) {
      (void)plan_aa.transform_ordered(in_aa.get(), out_aa.get(), work_aa.get(), hwymypffft::Direction::kForward);
    } else if (op == BenchOp::kUnorderedFwd) {
      (void)plan_aa.transform_unordered(in_aa.get(), vaa_out, work_aa.get(), hwymypffft::Direction::kForward);
    } else {
      (void)plan_aa.zconvolve_accumulate(vaa_in, vaa_b, vaa_out, scale);
    }
    do_not_optimize(out_aa.get());
  };

  auto run_pf = [&]() {
    if (op == BenchOp::kOrderedFwd) {
      pf.ordered_fwd();
    } else if (op == BenchOp::kUnorderedFwd) {
      pf.unordered_fwd();
    } else {
      pf.zconvolve_acc(scale);
    }
    do_not_optimize(pf.out);
  };

  // Warmup + calibrate batch size so each interleaved round runs ~250 us
  for (std::size_t i = 0; i < 32u; ++i) {
    run_hwy();
    run_hwy_aa();
    run_pf();
  }
  const auto cal0 = Clock::now();
  for (std::size_t i = 0; i < 16u; ++i) run_hwy();
  const double cal_ns = std::chrono::duration<double, std::nano>(Clock::now() - cal0).count() / 16.0;
  std::size_t batch = static_cast<std::size_t>(std::max(1.0, 250000.0 / std::max(cal_ns, 50.0)));
  batch = std::clamp<std::size_t>(batch, 4u, 8192u);

  // === Fisher-Yates Interleaved Rounds ===
  std::vector<double> r_hwy(cfg.rounds), r_aa(cfg.rounds), r_pf(cfg.rounds);
  std::array<int, 3> order{0, 1, 2};
  for (std::size_t r = 0; r < cfg.rounds; ++r) {
    for (std::size_t i = 2u; i > 0u; --i) {
      std::uniform_int_distribution<std::size_t> dist(0u, i);
      std::swap(order[i], order[dist(rng)]);
    }
    for (int who : order) {
      if (op == BenchOp::kZConvolveAcc) {
        if (who == 0) std::memset(out_a.get(), 0, count * sizeof(T));
        else if (who == 1) std::memset(out_aa.get(), 0, count * sizeof(T));
        else std::memset(pf.out, 0, count * sizeof(T));
      }
      const auto t0 = Clock::now();
      if (who == 0) {
        for (std::size_t it = 0; it < batch; ++it) run_hwy();
      } else if (who == 1) {
        for (std::size_t it = 0; it < batch; ++it) run_hwy_aa();
      } else {
        for (std::size_t it = 0; it < batch; ++it) run_pf();
      }
      const double ns =
          std::chrono::duration<double, std::nano>(Clock::now() - t0).count() /
          static_cast<double>(batch);
      if (who == 0) r_hwy[r] = ns;
      else if (who == 1) r_aa[r] = ns;
      else r_pf[r] = ns;
    }
  }

  // === Per-call RT Tail Latency Percentiles (>= 2000 samples) ===
  std::vector<double> rt_hwy(cfg.rt_samples), rt_pf(cfg.rt_samples);
  for (std::size_t s = 0; s < cfg.rt_samples; ++s) {
    const auto a0 = Clock::now();
    run_hwy();
    rt_hwy[s] = std::chrono::duration<double, std::nano>(Clock::now() - a0).count();

    const auto b0 = Clock::now();
    run_pf();
    rt_pf[s] = std::chrono::duration<double, std::nano>(Clock::now() - b0).count();
  }

  const Stats st_hwy = summarize_rounds(r_hwy);
  const Stats st_aa = summarize_rounds(r_aa);
  const Stats st_pf = summarize_rounds(r_pf);
  const RtPercentiles p_hwy = summarize_rt(rt_hwy);
  const RtPercentiles p_pf = summarize_rt(rt_pf);

  const double speedup = st_pf.median / st_hwy.median;
  const double aa_drift_pct = 100.0 * std::abs(st_hwy.median - st_aa.median) / st_hwy.median;

  std::printf(
      "%-3s %-7s %-13s %5zu | %8.1f (%5.1f) | %8.1f (%5.1f) | %5.2fx | AA %4.2f%% | "
      "RT p50/p99/p99.9: %7.0f/%7.0f/%8.0f ns | SNR %5.1f\n",
      dtype_str, kind_str, op_name(op), n,
      st_hwy.median, st_hwy.iqr, st_pf.median, st_pf.iqr,
      speedup, aa_drift_pct,
      p_hwy.p50, p_hwy.p99, p_hwy.p999, gate_snr);

  if (cfg.csv != nullptr) {
    std::fprintf(
        cfg.csv,
        "%s,%s,%s,%zu,%s,%zu,%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.3f,"
        "%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%s\n",
        dtype_str, kind_str, op_name(op), n,
        plan_a.active_target_name(), plan_a.simd_lanes(), cfg.rounds,
        st_hwy.median, st_hwy.iqr, st_aa.median, st_aa.iqr, st_pf.median, st_pf.iqr,
        speedup, aa_drift_pct,
        p_hwy.p50, p_hwy.p95, p_hwy.p99, p_hwy.p999, p_hwy.max,
        p_pf.p50, p_pf.p95, p_pf.p99, p_pf.p999, p_pf.max,
        gate_snr, pf.variant_name());
    std::fflush(cfg.csv);
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  BenchConfig cfg;
  int pin_cpu = -1;
  std::string csv_path;
  std::vector<std::size_t> sizes;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) {
      cfg.rounds = static_cast<std::size_t>(std::strtoull(argv[++i], nullptr, 10));
    } else if (std::strcmp(argv[i], "--rt-samples") == 0 && i + 1 < argc) {
      cfg.rt_samples = static_cast<std::size_t>(std::strtoull(argv[++i], nullptr, 10));
    } else if (std::strcmp(argv[i], "--cpu") == 0 && i + 1 < argc) {
      pin_cpu = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--csv") == 0 && i + 1 < argc) {
      csv_path = argv[++i];
    } else if (std::strcmp(argv[i], "--target") == 0 && i + 1 < argc) {
      cfg.target = argv[++i];
    } else if (std::strcmp(argv[i], "--sizes") == 0 && i + 1 < argc) {
      for (const char* p = argv[++i]; *p != '\0';) {
        char* end = nullptr;
        sizes.push_back(static_cast<std::size_t>(std::strtoull(p, &end, 10)));
        if (end == p || (*end != ',' && *end != '\0')) {
          std::fprintf(stderr, "ERROR: --sizes wants n,n,...\n");
          return 2;
        }
        p = (*end == ',') ? end + 1 : end;
      }
    } else if (std::strcmp(argv[i], "--list-targets") == 0) {
      for (std::int64_t t = bench::runnable_targets(); t != 0; t &= (t - 1)) {
        std::printf("%s\n", hwy::TargetName(t & -t));
      }
      return 0;
    }
  }

  if (cfg.target != nullptr) {
    if (!bench::force_target(cfg.target)) {
      std::fprintf(stderr, "ERROR: target %s is not available here (see --list-targets)\n",
                   cfg.target);
      return 2;
    }
    cfg.ref_variant = bench::upstream_variant_for(cfg.target);
  }

#if defined(__linux__)
  if (pin_cpu >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(pin_cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
      std::fprintf(stderr, "WARN: sched_setaffinity(cpu=%d) failed; continuing unpinned.\n", pin_cpu);
    }
  }
#else
  (void)pin_cpu;
#endif

  if (!csv_path.empty()) {
    cfg.csv = std::fopen(csv_path.c_str(), "w");
    if (!cfg.csv) {
      std::fprintf(stderr, "ERROR: cannot open CSV output %s\n", csv_path.c_str());
      return 1;
    }
    std::fprintf(
        cfg.csv,
        "dtype,kind,op,n,target,lanes,rounds,hwy_med_ns,hwy_iqr_ns,aa_med_ns,aa_iqr_ns,"
        "pffft_med_ns,pffft_iqr_ns,speedup,aa_drift_pct,"
        "hwy_p50_ns,hwy_p95_ns,hwy_p99_ns,hwy_p999_ns,hwy_max_ns,"
        "pffft_p50_ns,pffft_p95_ns,pffft_p99_ns,pffft_p999_ns,pffft_max_ns,gate_snr_db,"
        "ref_variant\n");
  }

  hwymypffft::Plan<float> probe;
  (void)hwymypffft::Plan<float>::try_create(64, hwymypffft::TransformKind::kReal, probe);
  std::printf("HwyMyPFFFT vs marton78/pffft | target=%s | f32_lanes=%zu | rounds=%zu | rt_samples=%zu | cpu=%d\n",
              probe.active_target_name(), probe.simd_lanes(), cfg.rounds, cfg.rt_samples, pin_cpu);
  std::printf("%-3s %-7s %-13s %5s | %-16s | %-16s | %-6s | %-8s | %-38s | %s\n",
              "typ", "kind", "op", "N", "Hwy med (IQR)ns", "PFFFT med(IQR)ns",
              "Ratio", "A/A", "Hwy RT p50/p99/p99.9", "GateSNR");

  std::mt19937_64 rng(cfg.seed);
  std::vector<std::size_t> f64_sizes = sizes;
  if (sizes.empty()) {
    sizes = {64, 128, 256, 512, 1024, 2048, 4096, 16384, 65536};
    f64_sizes = {64, 256, 1024, 4096, 16384};
  }

  for (std::size_t n : sizes) {
    if (!run_cell<float>(n, hwymypffft::TransformKind::kReal, BenchOp::kOrderedFwd, cfg, rng) ||
        !run_cell<float>(n, hwymypffft::TransformKind::kReal, BenchOp::kUnorderedFwd, cfg, rng) ||
        !run_cell<float>(n, hwymypffft::TransformKind::kComplex, BenchOp::kOrderedFwd, cfg, rng) ||
        !run_cell<float>(n, hwymypffft::TransformKind::kComplex, BenchOp::kUnorderedFwd, cfg, rng) ||
        !run_cell<float>(n, hwymypffft::TransformKind::kReal, BenchOp::kZConvolveAcc, cfg, rng)) {
      if (cfg.csv) std::fclose(cfg.csv);
      return 1;
    }
  }
  for (std::size_t n : f64_sizes) {
    if (!run_cell<double>(n, hwymypffft::TransformKind::kReal, BenchOp::kOrderedFwd, cfg, rng) ||
        !run_cell<double>(n, hwymypffft::TransformKind::kComplex, BenchOp::kOrderedFwd, cfg, rng) ||
        !run_cell<double>(n, hwymypffft::TransformKind::kComplex, BenchOp::kUnorderedFwd, cfg, rng)) {
      if (cfg.csv) std::fclose(cfg.csv);
      return 1;
    }
  }

  if (cfg.csv) std::fclose(cfg.csv);
  return 0;
}
