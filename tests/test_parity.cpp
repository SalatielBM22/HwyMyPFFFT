// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Full parity suite against upstream marton78/pffft (float & double),
// covering mixed-radix sizes 2^a 3^b 5^c from N=16 to N=65536, in-place &
// out-of-place, unaligned caller buffers, ordered/unordered/reorder, Parseval,
// and real/complex unordered spectral convolution.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "hwymypffft/hwymypffft.hpp"
#include "pffft/pffft.h"
#include "pffft/pffft_double.h"

namespace {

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
    const double u = static_cast<double>(next_u64() >> 11) * (1.0 / static_cast<double>(1ULL << 53));
    return 2.0 * u - 1.0;
  }
};

struct Metrics {
  double snr_db = 0.0;
  double rms_rel = 0.0;
  double max_abs = 0.0;
};

template <typename T>
Metrics compute_metrics(const T* dut, const T* ref, std::size_t count) {
  double sig = 0.0;
  double err = 0.0;
  double max_a = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double r = static_cast<double>(ref[i]);
    const double d = static_cast<double>(dut[i]) - r;
    sig += r * r;
    err += d * d;
    if (std::abs(d) > max_a) max_a = std::abs(d);
  }
  Metrics m;
  m.max_abs = max_a;
  if (sig == 0.0) {
    m.rms_rel = std::sqrt(err);
    m.snr_db = (err == 0.0) ? 350.0 : 0.0;
  } else {
    m.rms_rel = std::sqrt(err / sig);
    m.snr_db = (err == 0.0) ? 350.0 : (10.0 * std::log10(sig / err));
  }
  return m;
}

template <typename T>
double parseval_rel_error(const T* time_buf, const T* freq_buf, std::size_t n,
                          hwymypffft::TransformKind kind) {
  const std::size_t count = (kind == hwymypffft::TransformKind::kReal) ? n : (2u * n);
  double e_time = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double v = static_cast<double>(time_buf[i]);
    e_time += v * v;
  }
  double e_freq = 0.0;
  if (kind == hwymypffft::TransformKind::kComplex) {
    for (std::size_t i = 0; i < count; ++i) {
      const double v = static_cast<double>(freq_buf[i]);
      e_freq += v * v;
    }
  } else {
    // Ordered real spectrum: [DC, Nyq, Re(1), Im(1), ..., Re(N/2-1), Im(N/2-1)]
    const double dc = static_cast<double>(freq_buf[0]);
    const double nyq = static_cast<double>(freq_buf[1]);
    e_freq += dc * dc + nyq * nyq;
    for (std::size_t i = 2u; i < n; ++i) {
      const double v = static_cast<double>(freq_buf[i]);
      e_freq += 2.0 * v * v;
    }
  }
  e_freq /= static_cast<double>(n);
  return (e_time == 0.0) ? std::abs(e_freq) : (std::abs(e_time - e_freq) / e_time);
}

bool check_pffft_parity_f32(std::size_t n, hwymypffft::TransformKind kind) {
  hwymypffft::Plan<float> plan;
  if (hwymypffft::Plan<float>::try_create(n, kind, plan) != hwymypffft::Status::kOk) {
    std::fprintf(stderr, "FAIL: f32 try_create N=%zu kind=%d\n", n, static_cast<int>(kind));
    return false;
  }
  const pffft_transform_t pf_kind =
      (kind == hwymypffft::TransformKind::kReal) ? PFFFT_REAL : PFFFT_COMPLEX;
  PFFFT_Setup* pf = pffft_new_setup(static_cast<int>(n), pf_kind);
  if (!pf) {
    std::fprintf(stderr, "FAIL: upstream pffft_new_setup N=%zu\n", n);
    return false;
  }

  const std::size_t count = (kind == hwymypffft::TransformKind::kReal) ? n : (2u * n);
  // Deliberately offset HwyMyPFFFT buffers by +1 scalar to prove unaligned LoadU/StoreU safety.
  std::vector<float> in_raw(count + 3u, 0.0f);
  std::vector<float> out_raw(count + 3u, 0.0f);
  std::vector<float> unord_raw(count + 3u, 0.0f);
  std::vector<float> rt_raw(count + 3u, 0.0f);
  float* in = in_raw.data() + 1;
  float* out = out_raw.data() + 1;
  float* unord = unord_raw.data() + 1;
  float* rt = rt_raw.data() + 1;

  SplitMix64 rng(0x12345678ULL + n * 17u + static_cast<std::uint64_t>(kind));
  for (std::size_t i = 0; i < count; ++i) in[i] = static_cast<float>(rng.next_signed());

  float* pf_in = static_cast<float*>(pffft_aligned_malloc(count * sizeof(float)));
  float* pf_out = static_cast<float*>(pffft_aligned_malloc(count * sizeof(float)));
  float* pf_work = static_cast<float*>(pffft_aligned_malloc(count * sizeof(float)));
  std::memcpy(pf_in, in, count * sizeof(float));

  // 1. Forward ordered vs upstream marton78/pffft
  if (plan.transform_ordered(in, out, nullptr, hwymypffft::Direction::kForward) !=
      hwymypffft::Status::kOk) {
    std::fprintf(stderr, "FAIL: f32 transform_ordered fwd N=%zu\n", n);
    return false;
  }
  pffft_transform_ordered(pf, pf_in, pf_out, pf_work, PFFFT_FORWARD);

  const Metrics m_fwd = compute_metrics(out, pf_out, count);
  const double pars = parseval_rel_error(in, out, n, kind);
  if (m_fwd.snr_db < 120.0 || pars >= 1e-5) {
    std::fprintf(stderr, "FAIL: f32 fwd N=%zu kind=%d SNR=%.2f dB parseval=%.3e\n",
                 n, static_cast<int>(kind), m_fwd.snr_db, pars);
    return false;
  }

  // 2. Forward unordered + reorder matches ordered
  if (plan.transform_unordered(in, plan.bind_spectrum(unord), nullptr,
                               hwymypffft::Direction::kForward) != hwymypffft::Status::kOk ||
      plan.reorder(plan.bind_spectrum(static_cast<const float*>(unord)), rt,
                   hwymypffft::Direction::kForward) != hwymypffft::Status::kOk) {
    std::fprintf(stderr, "FAIL: f32 unordered+reorder N=%zu\n", n);
    return false;
  }
  const Metrics m_reord = compute_metrics(rt, out, count);
  if (m_reord.snr_db < 130.0) {
    std::fprintf(stderr, "FAIL: f32 reorder mismatch N=%zu SNR=%.2f dB\n", n, m_reord.snr_db);
    return false;
  }

  // 3. Backward ordered round-trip + in-place check
  if (plan.transform_ordered(out, rt, nullptr, hwymypffft::Direction::kBackward) !=
      hwymypffft::Status::kOk) {
    std::fprintf(stderr, "FAIL: f32 bwd ordered N=%zu\n", n);
    return false;
  }
  const float inv_n = 1.0f / static_cast<float>(n);
  for (std::size_t i = 0; i < count; ++i) rt[i] *= inv_n;
  const Metrics m_rt = compute_metrics(rt, in, count);
  if (m_rt.snr_db < 120.0) {
    std::fprintf(stderr, "FAIL: f32 round-trip N=%zu kind=%d SNR=%.2f dB\n",
                 n, static_cast<int>(kind), m_rt.snr_db);
    return false;
  }

  // 4. In-place forward + in-place backward ordered
  std::memcpy(rt, in, count * sizeof(float));
  if (plan.transform_ordered(rt, rt, nullptr, hwymypffft::Direction::kForward) !=
          hwymypffft::Status::kOk ||
      compute_metrics(rt, out, count).snr_db < 130.0 ||
      plan.transform_ordered(rt, rt, nullptr, hwymypffft::Direction::kBackward) !=
          hwymypffft::Status::kOk) {
    std::fprintf(stderr, "FAIL: f32 in-place N=%zu kind=%d\n", n, static_cast<int>(kind));
    return false;
  }
  for (std::size_t i = 0; i < count; ++i) rt[i] *= inv_n;
  if (compute_metrics(rt, in, count).snr_db < 120.0) {
    std::fprintf(stderr, "FAIL: f32 in-place round-trip N=%zu kind=%d\n", n, static_cast<int>(kind));
    return false;
  }

  pffft_aligned_free(pf_work);
  pffft_aligned_free(pf_out);
  pffft_aligned_free(pf_in);
  pffft_destroy_setup(pf);
  return true;
}

bool check_pffft_parity_f64(std::size_t n, hwymypffft::TransformKind kind) {
  hwymypffft::Plan<double> plan;
  if (hwymypffft::Plan<double>::try_create(n, kind, plan) != hwymypffft::Status::kOk) {
    std::fprintf(stderr, "FAIL: f64 try_create N=%zu kind=%d\n", n, static_cast<int>(kind));
    return false;
  }
  const pffft_transform_t pf_kind =
      (kind == hwymypffft::TransformKind::kReal) ? PFFFT_REAL : PFFFT_COMPLEX;
  PFFFTD_Setup* pf = pffftd_new_setup(static_cast<int>(n), pf_kind);
  if (!pf) {
    std::fprintf(stderr, "FAIL: upstream pffftd_new_setup N=%zu\n", n);
    return false;
  }

  const std::size_t count = (kind == hwymypffft::TransformKind::kReal) ? n : (2u * n);
  std::vector<double> in_raw(count + 3u, 0.0);
  std::vector<double> out_raw(count + 3u, 0.0);
  std::vector<double> unord_raw(count + 3u, 0.0);
  std::vector<double> rt_raw(count + 3u, 0.0);
  double* in = in_raw.data() + 1;
  double* out = out_raw.data() + 1;
  double* unord = unord_raw.data() + 1;
  double* rt = rt_raw.data() + 1;

  SplitMix64 rng(0xCAFEBABEULL + n * 29u + static_cast<std::uint64_t>(kind));
  for (std::size_t i = 0; i < count; ++i) in[i] = rng.next_signed();

  double* pf_in = static_cast<double*>(pffftd_aligned_malloc(count * sizeof(double)));
  double* pf_out = static_cast<double*>(pffftd_aligned_malloc(count * sizeof(double)));
  double* pf_work = static_cast<double*>(pffftd_aligned_malloc(count * sizeof(double)));
  std::memcpy(pf_in, in, count * sizeof(double));

  if (plan.transform_ordered(in, out, nullptr, hwymypffft::Direction::kForward) !=
      hwymypffft::Status::kOk) {
    std::fprintf(stderr, "FAIL: f64 transform_ordered fwd N=%zu\n", n);
    return false;
  }
  pffftd_transform_ordered(pf, pf_in, pf_out, pf_work, PFFFT_FORWARD);

  const Metrics m_fwd = compute_metrics(out, pf_out, count);
  const double pars = parseval_rel_error(in, out, n, kind);
  if (m_fwd.snr_db < 290.0 || pars >= 1e-13) {
    std::fprintf(stderr, "FAIL: f64 fwd N=%zu kind=%d SNR=%.2f dB parseval=%.3e\n",
                 n, static_cast<int>(kind), m_fwd.snr_db, pars);
    return false;
  }

  // Unordered + reorder + backward round-trip + in-place
  if (plan.transform_unordered(in, plan.bind_spectrum(unord), nullptr,
                               hwymypffft::Direction::kForward) != hwymypffft::Status::kOk ||
      plan.reorder(plan.bind_spectrum(static_cast<const double*>(unord)), rt,
                   hwymypffft::Direction::kForward) != hwymypffft::Status::kOk ||
      compute_metrics(rt, out, count).snr_db < 300.0) {
    std::fprintf(stderr, "FAIL: f64 unordered+reorder N=%zu kind=%d\n", n, static_cast<int>(kind));
    return false;
  }

  std::memcpy(rt, in, count * sizeof(double));
  if (plan.transform_ordered(rt, rt, nullptr, hwymypffft::Direction::kForward) !=
          hwymypffft::Status::kOk ||
      plan.transform_ordered(rt, rt, nullptr, hwymypffft::Direction::kBackward) !=
          hwymypffft::Status::kOk) {
    std::fprintf(stderr, "FAIL: f64 in-place N=%zu\n", n);
    return false;
  }
  const double inv_n = 1.0 / static_cast<double>(n);
  for (std::size_t i = 0; i < count; ++i) rt[i] *= inv_n;
  if (compute_metrics(rt, in, count).snr_db < 290.0) {
    std::fprintf(stderr, "FAIL: f64 in-place round-trip N=%zu kind=%d\n", n, static_cast<int>(kind));
    return false;
  }

  pffftd_aligned_free(pf_work);
  pffftd_aligned_free(pf_out);
  pffftd_aligned_free(pf_in);
  pffftd_destroy_setup(pf);
  return true;
}

template <typename T>
bool check_circular_convolution(std::size_t n, hwymypffft::TransformKind kind) {
  hwymypffft::Plan<T> plan;
  if (hwymypffft::Plan<T>::try_create(n, kind, plan) != hwymypffft::Status::kOk) return false;
  const std::size_t count = (kind == hwymypffft::TransformKind::kReal) ? n : (2u * n);
  std::vector<T> x(count), h(count), ux(count), uh(count), uacc(count, T{0}), y(count);
  SplitMix64 rng(0x55AAULL + n * 13u + static_cast<std::uint64_t>(kind));
  for (std::size_t i = 0; i < count; ++i) {
    x[i] = static_cast<T>(rng.next_signed());
    h[i] = static_cast<T>(rng.next_signed());
  }

  const T scale = T{1} / static_cast<T>(n);
  if (plan.transform_unordered(x.data(), plan.bind_spectrum(ux.data()), nullptr,
                               hwymypffft::Direction::kForward) != hwymypffft::Status::kOk ||
      plan.transform_unordered(h.data(), plan.bind_spectrum(uh.data()), nullptr,
                               hwymypffft::Direction::kForward) != hwymypffft::Status::kOk ||
      plan.zconvolve_no_accu(plan.bind_spectrum(static_cast<const T*>(ux.data())),
                             plan.bind_spectrum(static_cast<const T*>(uh.data())),
                             plan.bind_spectrum(uacc.data()), scale) != hwymypffft::Status::kOk ||
      plan.zconvolve_accumulate(plan.bind_spectrum(static_cast<const T*>(ux.data())),
                                plan.bind_spectrum(static_cast<const T*>(uh.data())),
                                plan.bind_spectrum(uacc.data()), scale) != hwymypffft::Status::kOk ||
      plan.transform_unordered(uacc.data(), plan.bind_spectrum(y.data()), nullptr,
                               hwymypffft::Direction::kBackward) != hwymypffft::Status::kOk) {
    std::fprintf(stderr, "FAIL: zconvolve pipeline N=%zu kind=%d\n", n, static_cast<int>(kind));
    return false;
  }

  // Reference = 2 * circular_conv(x, h) (no_accu + accumulate)
  std::vector<T> ref(count, T{0});
  if (kind == hwymypffft::TransformKind::kReal) {
    for (std::size_t i = 0; i < n; ++i) {
      double acc = 0.0;
      for (std::size_t j = 0; j < n; ++j) {
        acc += static_cast<double>(x[j]) * static_cast<double>(h[(i + n - j) % n]);
      }
      ref[i] = static_cast<T>(2.0 * acc);
    }
  } else {
    for (std::size_t i = 0; i < n; ++i) {
      double acc_r = 0.0, acc_i = 0.0;
      for (std::size_t j = 0; j < n; ++j) {
        const std::size_t idx = (i + n - j) % n;
        const double xr = static_cast<double>(x[2u * j]);
        const double xi = static_cast<double>(x[2u * j + 1u]);
        const double hr = static_cast<double>(h[2u * idx]);
        const double hi = static_cast<double>(h[2u * idx + 1u]);
        acc_r += xr * hr - xi * hi;
        acc_i += xr * hi + xi * hr;
      }
      ref[2u * i] = static_cast<T>(2.0 * acc_r);
      ref[2u * i + 1u] = static_cast<T>(2.0 * acc_i);
    }
  }

  const Metrics m = compute_metrics(y.data(), ref.data(), count);
  const double min_snr = std::is_same_v<T, float> ? 115.0 : 280.0;
  if (m.snr_db < min_snr) {
    std::fprintf(stderr, "FAIL: circular conv N=%zu kind=%d f%zu SNR=%.2f dB\n",
                 n, static_cast<int>(kind), sizeof(T) * 8u, m.snr_db);
    return false;
  }
  return true;
}

template <typename T>
void dump_oracle_case(const std::filesystem::path& dir, std::size_t n,
                      hwymypffft::TransformKind kind, hwymypffft::Direction dir_enum) {
  hwymypffft::Plan<T> plan;
  if (hwymypffft::Plan<T>::try_create(n, kind, plan) != hwymypffft::Status::kOk) std::abort();
  const std::size_t count = (kind == hwymypffft::TransformKind::kReal) ? n : (2u * n);
  std::vector<T> in(count), out(count);
  SplitMix64 rng(0x99887766ULL + n * 31u + static_cast<std::uint64_t>(kind) * 7u);
  for (std::size_t i = 0; i < count; ++i) in[i] = static_cast<T>(rng.next_signed());
  if (plan.transform_ordered(in.data(), out.data(), nullptr, dir_enum) != hwymypffft::Status::kOk) {
    std::abort();
  }
  const std::string tag = std::string(std::is_same_v<T, float> ? "f32_" : "f64_") +
                          (kind == hwymypffft::TransformKind::kReal ? "real_" : "complex_") +
                          (dir_enum == hwymypffft::Direction::kForward ? "fwd_" : "bwd_") +
                          std::to_string(n);
  std::ofstream fin(dir / (tag + "_in.bin"), std::ios::binary);
  fin.write(reinterpret_cast<const char*>(in.data()), static_cast<std::streamsize>(count * sizeof(T)));
  std::ofstream fout(dir / (tag + "_out.bin"), std::ios::binary);
  fout.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(count * sizeof(T)));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::strcmp(argv[1], "--dump-oracle-dir") == 0) {
    const std::filesystem::path dir(argv[2]);
    std::filesystem::create_directories(dir);
    for (std::size_t n : {16u, 48u}) {
      dump_oracle_case<float>(dir, n, hwymypffft::TransformKind::kComplex, hwymypffft::Direction::kForward);
      dump_oracle_case<float>(dir, n, hwymypffft::TransformKind::kComplex, hwymypffft::Direction::kBackward);
      dump_oracle_case<double>(dir, n, hwymypffft::TransformKind::kComplex, hwymypffft::Direction::kForward);
      dump_oracle_case<double>(dir, n, hwymypffft::TransformKind::kComplex, hwymypffft::Direction::kBackward);
    }
    for (std::size_t n : {32u, 64u, 96u, 128u, 160u, 256u}) {
      dump_oracle_case<float>(dir, n, hwymypffft::TransformKind::kComplex, hwymypffft::Direction::kForward);
      dump_oracle_case<float>(dir, n, hwymypffft::TransformKind::kComplex, hwymypffft::Direction::kBackward);
      dump_oracle_case<float>(dir, n, hwymypffft::TransformKind::kReal, hwymypffft::Direction::kForward);
      dump_oracle_case<double>(dir, n, hwymypffft::TransformKind::kComplex, hwymypffft::Direction::kForward);
      dump_oracle_case<double>(dir, n, hwymypffft::TransformKind::kComplex, hwymypffft::Direction::kBackward);
      dump_oracle_case<double>(dir, n, hwymypffft::TransformKind::kReal, hwymypffft::Direction::kForward);
    }
    return 0;
  }

  const std::size_t cplx_sizes[] = {
      16, 32, 48, 64, 80, 96, 128, 160, 192, 240, 256, 320, 384, 480,
      512, 768, 1024, 1536, 2048, 3072, 4096, 8192, 16384, 32768, 65536};
  const std::size_t real_sizes[] = {
      32, 64, 96, 128, 160, 192, 256, 320, 384, 480, 512, 640, 768,
      960, 1024, 1536, 2048, 3072, 4096, 8192, 16384, 32768, 65536};

  for (std::size_t n : cplx_sizes) {
    if (!check_pffft_parity_f32(n, hwymypffft::TransformKind::kComplex) ||
        !check_pffft_parity_f64(n, hwymypffft::TransformKind::kComplex)) {
      return 1;
    }
  }
  for (std::size_t n : real_sizes) {
    if (!check_pffft_parity_f32(n, hwymypffft::TransformKind::kReal) ||
        !check_pffft_parity_f64(n, hwymypffft::TransformKind::kReal)) {
      return 1;
    }
  }
  for (std::size_t n : {16u, 48u}) {  // complex only: a real transform needs 32
    if (!check_circular_convolution<float>(n, hwymypffft::TransformKind::kComplex) ||
        !check_circular_convolution<double>(n, hwymypffft::TransformKind::kComplex)) {
      return 1;
    }
  }
  for (std::size_t n : {32u, 64u, 96u, 128u, 160u, 256u, 384u, 512u}) {
    if (!check_circular_convolution<float>(n, hwymypffft::TransformKind::kComplex) ||
        !check_circular_convolution<double>(n, hwymypffft::TransformKind::kComplex) ||
        !check_circular_convolution<float>(n, hwymypffft::TransformKind::kReal) ||
        !check_circular_convolution<double>(n, hwymypffft::TransformKind::kReal)) {
      return 1;
    }
  }

  std::printf("All upstream marton78/pffft parity, Parseval, in-place, unaligned & convolution tests passed (N=16..65536, f32 & f64).\n");
  return 0;
}
