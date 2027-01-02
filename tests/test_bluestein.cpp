// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Tests for hwymypffft::GeneralPlan<T>: arbitrary-length zero-alloc Bluestein,
// mixed Smooth x Prime fused-chirp factorization, native 5-smooth delegation,
// even/odd Hermitian R2C/C2R, overflow-safe modular arithmetic, C ABI,
// thread-safety, zero-allocation RT proof, and 169-bit mpmath oracle dump.

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <new>
#include <string>
#include <thread>
#include <vector>

#include "hwymypffft/hwymypffft.hpp"
#include "src/bluestein_math.hpp"

namespace {

std::atomic<bool> g_count_allocs{false};
std::atomic<std::size_t> g_alloc_count{0};

}  // namespace

#if !defined(__SANITIZE_ADDRESS__)
#if defined(__has_feature)
#if !__has_feature(address_sanitizer)
#define HWYMYPFFFT_BLUESTEIN_OVERRIDE_NEW 1
#endif
#else
#define HWYMYPFFFT_BLUESTEIN_OVERRIDE_NEW 1
#endif
#endif

#if defined(HWYMYPFFFT_BLUESTEIN_OVERRIDE_NEW)
void* operator new(std::size_t sz) {
  if (g_count_allocs.load(std::memory_order_relaxed)) {
    g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
  }
  void* p = std::malloc(sz ? sz : 1u);
  if (!p) throw std::bad_alloc();
  return p;
}
void* operator new(std::size_t sz, const std::nothrow_t&) noexcept {
  if (g_count_allocs.load(std::memory_order_relaxed)) {
    g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
  }
  return std::malloc(sz ? sz : 1u);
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

constexpr long double kPiLd = 3.141592653589793238462643383279502884L;

void ref_dft_complex(const long double* in, long double* out, std::size_t n, int sign) {
  for (std::size_t k = 0u; k < n; ++k) {
    long double sr = 0.0L;
    long double si = 0.0L;
    for (std::size_t j = 0u; j < n; ++j) {
      const long double angle =
          static_cast<long double>(sign) * 2.0L * kPiLd *
          static_cast<long double>((static_cast<std::uint64_t>(k) * j) % n) /
          static_cast<long double>(n);
      const long double c = std::cos(angle);
      const long double s = std::sin(angle);
      const long double xr = in[2u * j];
      const long double xi = in[2u * j + 1u];
      sr += xr * c - xi * s;
      si += xr * s + xi * c;
    }
    out[2u * k] = sr;
    out[2u * k + 1u] = si;
  }
}

template <typename T>
double snr_db_vs_ld(const T* dut, const long double* ref, std::size_t count) {
  long double sig = 0.0L;
  long double err = 0.0L;
  for (std::size_t i = 0u; i < count; ++i) {
    const long double r = ref[i];
    const long double d = static_cast<long double>(dut[i]) - r;
    sig += r * r;
    err += d * d;
  }
  if (err == 0.0L) return 350.0;
  if (sig == 0.0L) return 0.0;
  return static_cast<double>(10.0L * std::log10(sig / err));
}

bool test_math_helpers() {
  using hwymypffft::TransformKind;
  if (!check(hwymypffft::next_valid_transform_size(1u, TransformKind::kComplex) == 16u,
             "next_valid(1, cplx) == 16") ||
      !check(hwymypffft::next_valid_transform_size(33u, TransformKind::kComplex) == 48u,
             "next_valid(33, cplx) == 48") ||
      !check(hwymypffft::next_valid_transform_size(199u, TransformKind::kComplex) == 240u,
             "next_valid(199, cplx) == 240") ||
      !check(hwymypffft::next_valid_transform_size(2017u, TransformKind::kComplex) == 2048u,
             "next_valid(2017, cplx) == 2048") ||
      !check(hwymypffft::next_valid_transform_size(33u, TransformKind::kReal) == 64u,
             "next_valid(33, real) == 64") ||
      !check(hwymypffft::next_valid_transform_size(hwymypffft::kMaxTransformSize + 1u,
                                                   TransformKind::kComplex) == 0u,
             "next_valid(>max) == 0")) {
    return false;
  }

  // Test portable overflow-free MulModPortable against exact large moduli (> 2^32).
  struct ModCase {
    std::uint64_t a;
    std::uint64_t b;
    std::uint64_t mod;
    std::uint64_t expected;
  };
  const ModCase cases[] = {
      {123456789ULL, 987654321ULL, 1000000007ULL, 259106859ULL},
      {(1ULL << 40) + 12345ULL, (1ULL << 40) + 12345ULL, (1ULL << 41) + 7ULL, 549908126512ULL},
      {0xFFFFFFFFFFFFFFFBULL, 0xFFFFFFFFFFFFFFFDULL, 0xFFFFFFFFFFFFFFFFULL, 8ULL},
      {(1ULL << 62) + 3ULL, (1ULL << 62) + 5ULL, (1ULL << 63) - 25ULL, (1ULL << 61) + 265ULL},
  };
  for (const auto& tc : cases) {
    const std::uint64_t got_p = hwymypffft::detail::MulModPortable(tc.a, tc.b, tc.mod);
    const std::uint64_t got = hwymypffft::detail::MulMod(tc.a, tc.b, tc.mod);
    if (got_p != tc.expected || got != tc.expected) {
      std::fprintf(stderr, "FAIL: MulMod(%llu, %llu, %llu): portable=%llu fast=%llu exp=%llu\n",
                   static_cast<unsigned long long>(tc.a), static_cast<unsigned long long>(tc.b),
                   static_cast<unsigned long long>(tc.mod),
                   static_cast<unsigned long long>(got_p),
                   static_cast<unsigned long long>(got),
                   static_cast<unsigned long long>(tc.expected));
      return false;
    }
  }

  const auto sp112 = hwymypffft::detail::ExtractSmoothPrime(112u);
  const auto sp624 = hwymypffft::detail::ExtractSmoothPrime(624u);
  const auto sp97 = hwymypffft::detail::ExtractSmoothPrime(97u);
  const auto sp100 = hwymypffft::detail::ExtractSmoothPrime(100u);
  if (!check(sp112.is_smooth_prime && sp112.smooth == 16u && sp112.prime == 7u, "112 = 16*7") ||
      !check(sp624.is_smooth_prime && sp624.smooth == 48u && sp624.prime == 13u, "624 = 48*13") ||
      !check(!sp97.is_smooth_prime && sp97.prime == 97u, "97 is prime") ||
      !check(!sp100.is_smooth_prime && sp100.smooth == 100u && sp100.prime == 1u, "100 not sp")) {
    return false;
  }
  return true;
}

template <typename T>
bool check_complex_size(std::size_t n) {
  using hwymypffft::Direction;
  using hwymypffft::GeneralPlan;
  using hwymypffft::Status;
  using hwymypffft::TransformKind;

  GeneralPlan<T> plan;
  if (!check(GeneralPlan<T>::try_create(n, TransformKind::kComplex, plan) == Status::kOk,
             "create complex GeneralPlan")) {
    return false;
  }
  if (!check(plan.size() == n && plan.kind() == TransformKind::kComplex &&
                 plan.input_elements(Direction::kForward) == 2u * n &&
                 plan.output_elements(Direction::kForward) == 2u * n,
             "complex metadata")) {
    return false;
  }

  // Offset by +1 scalar to exercise unaligned access.
  std::vector<T> in_raw(2u * n + 3u, T{0});
  std::vector<T> out_raw(2u * n + 3u, T{0});
  std::vector<T> rt_raw(2u * n + 3u, T{0});
  std::vector<T> scratch(plan.scratch_elements() + 1u, T{0});
  T* in = in_raw.data() + 1;
  T* out = out_raw.data() + 1;
  T* rt = rt_raw.data() + 1;

  SplitMix64 rng(0xB10E57E1ULL + n * 31u + sizeof(T));
  std::vector<long double> in_ld(2u * n), ref_fwd(2u * n), ref_bwd(2u * n);
  for (std::size_t i = 0u; i < 2u * n; ++i) {
    in[i] = static_cast<T>(rng.next_signed());
    in_ld[i] = static_cast<long double>(in[i]);
  }

  if (!check(plan.transform(in, out, scratch.data(), Direction::kForward) == Status::kOk,
             "complex fwd out-of-place") ||
      !check(plan.transform(out, rt, nullptr, Direction::kBackward) == Status::kOk,
             "complex bwd internal scratch")) {
    return false;
  }

  const double min_snr = (sizeof(T) == 4) ? 115.0 : 280.0;
  if (n <= 650u) {
    ref_dft_complex(in_ld.data(), ref_fwd.data(), n, -1);
    const double snr_f = snr_db_vs_ld(out, ref_fwd.data(), 2u * n);
    if (snr_f < min_snr) {
      std::fprintf(stderr, "FAIL: cplx fwd T=%zu N=%zu SNR=%.2f dB\n", sizeof(T), n, snr_f);
      return false;
    }

    // Backward directly on input vs reference +1 DFT.
    std::vector<T> bwd_out(2u * n);
    if (!check(plan.transform(in, bwd_out.data(), scratch.data(), Direction::kBackward) ==
                   Status::kOk,
               "complex direct bwd")) {
      return false;
    }
    ref_dft_complex(in_ld.data(), ref_bwd.data(), n, +1);
    const double snr_b = snr_db_vs_ld(bwd_out.data(), ref_bwd.data(), 2u * n);
    if (snr_b < min_snr) {
      std::fprintf(stderr, "FAIL: cplx bwd T=%zu N=%zu SNR=%.2f dB\n", sizeof(T), n, snr_b);
      return false;
    }
  }

  // Roundtrip check: bwd(fwd(x)) == N * x.
  std::vector<long double> expected_rt(2u * n);
  for (std::size_t i = 0u; i < 2u * n; ++i) {
    expected_rt[i] = static_cast<long double>(n) * in_ld[i];
  }
  const double snr_rt = snr_db_vs_ld(rt, expected_rt.data(), 2u * n);
  if (snr_rt < min_snr - 5.0) {
    std::fprintf(stderr, "FAIL: cplx roundtrip T=%zu N=%zu SNR=%.2f dB\n", sizeof(T), n, snr_rt);
    return false;
  }

  // In-place check (input == output).
  std::vector<T> ip(in, in + 2u * n);
  if (!check(plan.transform(ip.data(), ip.data(), scratch.data(), Direction::kForward) ==
                 Status::kOk,
             "complex in-place fwd")) {
    return false;
  }
  for (std::size_t i = 0u; i < 2u * n; ++i) {
    if (std::abs(ip[i] - out[i]) > static_cast<T>((sizeof(T) == 4) ? 1e-5 : 1e-12)) {
      std::fprintf(stderr, "FAIL: cplx in-place mismatch T=%zu N=%zu at %zu\n", sizeof(T), n, i);
      return false;
    }
  }
  return true;
}

template <typename T>
bool check_real_size(std::size_t n) {
  using hwymypffft::Direction;
  using hwymypffft::GeneralPlan;
  using hwymypffft::Status;
  using hwymypffft::TransformKind;

  GeneralPlan<T> plan;
  if (!check(GeneralPlan<T>::try_create(n, TransformKind::kReal, plan) == Status::kOk,
             "create real GeneralPlan")) {
    return false;
  }
  const std::size_t spec_elems = 2u * (n / 2u + 1u);
  if (!check(plan.input_elements(Direction::kForward) == n &&
                 plan.output_elements(Direction::kForward) == spec_elems &&
                 plan.input_elements(Direction::kBackward) == spec_elems &&
                 plan.output_elements(Direction::kBackward) == n,
             "real metadata")) {
    return false;
  }

  std::vector<T> in_raw(spec_elems + 3u, T{0});
  std::vector<T> spec_raw(spec_elems + 3u, T{0});
  std::vector<T> rt_raw(spec_elems + 3u, T{0});
  std::vector<T> scratch(plan.scratch_elements() + 1u, T{0});
  T* in = in_raw.data() + 1;
  T* spec = spec_raw.data() + 1;
  T* rt = rt_raw.data() + 1;

  SplitMix64 rng(0x52EA1F00ULL + n * 53u + sizeof(T));
  std::vector<long double> in_ld(2u * n, 0.0L);
  for (std::size_t i = 0u; i < n; ++i) {
    in[i] = static_cast<T>(rng.next_signed());
    in_ld[2u * i] = static_cast<long double>(in[i]);
  }

  if (!check(plan.transform(in, spec, scratch.data(), Direction::kForward) == Status::kOk,
             "real R2C fwd")) {
    return false;
  }
  // Verify Hermitian DC/Nyquist imaginary bins are zero.
  if (!check(spec[1] == T{0}, "DC imag == 0")) return false;
  if ((n % 2u) == 0u && !check(spec[n + 1u] == T{0}, "Nyquist imag == 0")) return false;

  // Snapshot const spec to prove C2R never mutates const input (reviewer condition #1).
  const std::vector<T> spec_copy(spec, spec + spec_elems);
  if (!check(plan.transform(spec, rt, scratch.data(), Direction::kBackward) == Status::kOk,
             "real C2R bwd")) {
    return false;
  }
  if (!check(std::memcmp(spec, spec_copy.data(), spec_elems * sizeof(T)) == 0,
             "real C2R must not mutate const input")) {
    return false;
  }

  const double min_snr = (sizeof(T) == 4) ? 115.0 : 280.0;
  if (n <= 650u) {
    std::vector<long double> ref_full(2u * n);
    ref_dft_complex(in_ld.data(), ref_full.data(), n, -1);
    const double snr_f = snr_db_vs_ld(spec, ref_full.data(), spec_elems);
    if (snr_f < min_snr) {
      std::fprintf(stderr, "FAIL: real R2C T=%zu N=%zu SNR=%.2f dB\n", sizeof(T), n, snr_f);
      return false;
    }
  }

  std::vector<long double> expected_rt(n);
  for (std::size_t i = 0u; i < n; ++i) {
    expected_rt[i] = static_cast<long double>(n) * in_ld[2u * i];
  }
  const double snr_rt = snr_db_vs_ld(rt, expected_rt.data(), n);
  if (snr_rt < min_snr - 5.0) {
    std::fprintf(stderr, "FAIL: real roundtrip T=%zu N=%zu SNR=%.2f dB\n", sizeof(T), n, snr_rt);
    return false;
  }

  // In-place R2C + C2R on a buffer of size spec_elems.
  std::vector<T> ip(spec_elems, T{0});
  std::memcpy(ip.data(), in, n * sizeof(T));
  if (!check(plan.transform(ip.data(), ip.data(), nullptr, Direction::kForward) == Status::kOk,
             "real in-place R2C") ||
      !check(plan.transform(ip.data(), ip.data(), nullptr, Direction::kBackward) == Status::kOk,
             "real in-place C2R")) {
    return false;
  }
  const double snr_ip = snr_db_vs_ld(ip.data(), expected_rt.data(), n);
  if (snr_ip < min_snr - 5.0) {
    std::fprintf(stderr, "FAIL: real in-place rt T=%zu N=%zu SNR=%.2f dB\n", sizeof(T), n, snr_ip);
    return false;
  }
  return true;
}

bool test_zero_alloc_and_contracts() {
  using hwymypffft::Direction;
  using hwymypffft::GeneralPlan;
  using hwymypffft::Status;
  using hwymypffft::TransformKind;

  GeneralPlan<float> bad;
  if (!check(GeneralPlan<float>::try_create(0u, TransformKind::kComplex, bad) ==
                 Status::kInvalidSize, "reject N=0") ||
      !check(GeneralPlan<float>::try_create(hwymypffft::kMaxTransformSize + 1u,
                                            TransformKind::kComplex, bad) ==
                 Status::kInvalidSize, "reject N>max") ||
      !check(GeneralPlan<float>::try_create(17u, static_cast<TransformKind>(99), bad) ==
                 Status::kInvalidArgument, "reject bad kind")) {
    return false;
  }

  float dummy[32]{};
  if (!check(bad.transform(dummy, dummy, nullptr, Direction::kForward) == Status::kNullPointer,
             "empty plan -> kNullPointer")) {
    return false;
  }

  // Zero-allocation execution proof across all strategies (native, Smooth x Prime, pure, real odd/even).
  const std::pair<std::size_t, TransformKind> rt_cases[] = {
      {64u, TransformKind::kReal},      // native fast path
      {128u, TransformKind::kComplex},  // native fast path
      {112u, TransformKind::kComplex},  // Smooth x Prime (16 * 7)
      {624u, TransformKind::kComplex},  // Smooth x Prime (48 * 13)
      {97u, TransformKind::kComplex},   // pure Bluestein prime
      {224u, TransformKind::kReal},     // even real -> Smooth x Prime (112)
      {97u, TransformKind::kReal},      // odd real -> pure Bluestein
  };
  for (const auto& [n, kind] : rt_cases) {
    GeneralPlan<double> p;
    if (!check(GeneralPlan<double>::try_create(n, kind, p) == Status::kOk, "rt plan create")) {
      return false;
    }
    const std::size_t max_io =
        std::max(p.input_elements(Direction::kForward), p.output_elements(Direction::kForward));
    std::vector<double> in(max_io, 1.0);
    std::vector<double> out(max_io, 0.0);
    std::vector<double> scratch(p.scratch_elements(), 0.0);

    g_alloc_count.store(0u, std::memory_order_relaxed);
    g_count_allocs.store(true, std::memory_order_release);
    const Status sf = p.transform(in.data(), out.data(), scratch.data(), Direction::kForward);
    const Status sb = p.transform(out.data(), in.data(), scratch.data(), Direction::kBackward);
    const Status si = p.transform(in.data(), out.data(), nullptr, Direction::kForward);
    g_count_allocs.store(false, std::memory_order_release);

    if (!check(sf == Status::kOk && sb == Status::kOk && si == Status::kOk, "rt calls ok")) {
      return false;
    }
#if defined(HWYMYPFFFT_BLUESTEIN_OVERRIDE_NEW)
    const std::size_t allocs = g_alloc_count.load(std::memory_order_relaxed);
    if (allocs != 0u) {
      std::fprintf(stderr, "FAIL: RT alloc violation N=%zu kind=%d allocs=%zu\n",
                   n, static_cast<int>(kind), allocs);
      return false;
    }
#endif
  }

  // Concurrent lock-free execution on shared plan with caller scratch.
  GeneralPlan<double> shared;
  if (!check(GeneralPlan<double>::try_create(352u, TransformKind::kComplex, shared) == Status::kOk,
             "create shared 352 Smooth x Prime") ||
      !check(shared.uses_smooth_prime_factorization(), "352 uses Smooth x Prime")) {
    return false;
  }
  std::atomic<bool> thread_ok{true};
  std::vector<std::thread> workers;
  for (int t = 0; t < 4; ++t) {
    workers.emplace_back([&, t]() {
      std::vector<double> in(2u * 352u, static_cast<double>(t + 1));
      std::vector<double> out(2u * 352u, 0.0);
      std::vector<double> sc(shared.scratch_elements(), 0.0);
      for (int iter = 0; iter < 8; ++iter) {
        if (shared.transform(in.data(), out.data(), sc.data(), Direction::kForward) != Status::kOk ||
            shared.transform(out.data(), in.data(), sc.data(), Direction::kBackward) != Status::kOk) {
          thread_ok.store(false, std::memory_order_relaxed);
        }
      }
    });
  }
  for (auto& w : workers) w.join();
  if (!check(thread_ok.load(), "concurrent caller-scratch GeneralPlan")) return false;

#if defined(HWYMYPFFFT_HAS_C_API)
  if (!check(hwymypffft_next_valid_size(33u, HWYMYPFFFT_COMPLEX) == 48u, "C next_valid_size")) {
    return false;
  }
  hwymypffft_general_plan_f32* cp = hwymypffft_new_general_plan_f32(19u, HWYMYPFFFT_REAL);
  if (!check(cp != nullptr, "C new_general_plan_f32")) return false;
  std::vector<float> cin(19u, 1.0f), cout(20u, 0.0f), crt(19u, 0.0f);
  std::vector<float> csc(hwymypffft_general_scratch_elements_f32(cp) + 1u, 0.0f);
  const int r1 = hwymypffft_general_transform_f32(cp, cin.data(), cout.data(), csc.data(),
                                                  HWYMYPFFFT_FORWARD);
  const int r2 = hwymypffft_general_transform_f32(cp, cout.data(), crt.data(), csc.data(),
                                                  HWYMYPFFFT_BACKWARD);
  hwymypffft_destroy_general_plan_f32(cp);
  if (!check(r1 == 0 && r2 == 0 && std::abs(cout[0] - 19.0f) < 1e-4f &&
                 std::abs(crt[0] - 19.0f) < 1e-4f,
             "C general_transform_f32 roundtrip")) {
    return false;
  }
#endif
  return true;
}

template <typename T>
bool dump_oracle_dtype(const std::filesystem::path& dir, const char* tag) {
  using hwymypffft::Direction;
  using hwymypffft::GeneralPlan;
  using hwymypffft::Status;
  using hwymypffft::TransformKind;

  auto write_bin = [&](const std::string& name, const T* data, std::size_t count) -> bool {
    std::ofstream ofs(dir / name, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(data),
              static_cast<std::streamsize>(count * sizeof(T)));
    return ofs.good();
  };

  const std::size_t cplx_sizes[] = {17u, 97u, 112u, 257u, 352u, 624u};
  for (std::size_t n : cplx_sizes) {
    GeneralPlan<T> plan;
    if (GeneralPlan<T>::try_create(n, TransformKind::kComplex, plan) != Status::kOk) return false;
    std::vector<T> in(2u * n), out(2u * n), sc(plan.scratch_elements() + 1u);
    SplitMix64 rng(0xD0000001ULL + n * 19u + sizeof(T));
    for (auto& v : in) v = static_cast<T>(rng.next_signed());

    for (Direction dir : {Direction::kForward, Direction::kBackward}) {
      if (plan.transform(in.data(), out.data(), sc.data(), dir) != Status::kOk) return false;
      const char* dtag = (dir == Direction::kForward) ? "fwd" : "bwd";
      const std::string stem = std::string("bluestein_") + tag + "_complex_" + dtag + "_" +
                               std::to_string(n);
      if (!write_bin(stem + "_in.bin", in.data(), 2u * n) ||
          !write_bin(stem + "_out.bin", out.data(), 2u * n)) {
        return false;
      }
    }
  }

  const std::size_t real_sizes[] = {19u, 70u, 96u, 112u, 127u, 224u, 352u, 624u};
  for (std::size_t n : real_sizes) {
    GeneralPlan<T> plan;
    if (GeneralPlan<T>::try_create(n, TransformKind::kReal, plan) != Status::kOk) return false;
    const std::size_t spec_n = 2u * (n / 2u + 1u);
    std::vector<T> in(n), spec(spec_n), back(n), sc(plan.scratch_elements() + 1u);
    SplitMix64 rng(0xD0000002ULL + n * 23u + sizeof(T));
    for (auto& v : in) v = static_cast<T>(rng.next_signed());

    if (plan.transform(in.data(), spec.data(), sc.data(), Direction::kForward) != Status::kOk) {
      return false;
    }
    const std::string stem_f = std::string("bluestein_") + tag + "_real_fwd_" + std::to_string(n);
    if (!write_bin(stem_f + "_in.bin", in.data(), n) ||
        !write_bin(stem_f + "_out.bin", spec.data(), spec_n)) {
      return false;
    }

    // Generate clean quantized Hermitian input for C2R backward oracle test.
    std::vector<T> h_in(spec_n, T{0});
    h_in[0] = static_cast<T>(rng.next_signed());
    h_in[1] = T{0};
    for (std::size_t k = 1u; k <= n / 2u; ++k) {
      h_in[2u * k] = static_cast<T>(rng.next_signed());
      h_in[2u * k + 1u] = ((n % 2u) == 0u && k == n / 2u) ? T{0} : static_cast<T>(rng.next_signed());
    }
    if (plan.transform(h_in.data(), back.data(), sc.data(), Direction::kBackward) != Status::kOk) {
      return false;
    }
    const std::string stem_b = std::string("bluestein_") + tag + "_real_bwd_" + std::to_string(n);
    if (!write_bin(stem_b + "_in.bin", h_in.data(), spec_n) ||
        !write_bin(stem_b + "_out.bin", back.data(), n)) {
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--dump-oracle-dir") == 0 && i + 1 < argc) {
      const std::filesystem::path dir(argv[i + 1]);
      std::filesystem::create_directories(dir);
      if (!dump_oracle_dtype<float>(dir, "f32") || !dump_oracle_dtype<double>(dir, "f64")) {
        std::fprintf(stderr, "FAIL: Bluestein oracle dump failed\n");
        return 1;
      }
      return 0;
    }
  }

  if (!test_math_helpers() || !test_zero_alloc_and_contracts()) {
    return 1;
  }

  const std::size_t sizes[] = {
      1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 15u, 16u, 17u, 19u,
      25u, 31u, 32u, 37u, 42u, 48u, 64u, 70u, 96u, 97u, 100u, 112u, 120u, 127u,
      128u, 176u, 200u, 224u, 256u, 257u, 352u, 624u, 896u, 1009u,
  };
  for (std::size_t n : sizes) {
    if (!check_complex_size<float>(n) || !check_complex_size<double>(n) ||
        !check_real_size<float>(n) || !check_real_size<double>(n)) {
      return 1;
    }
  }

  // Verify strategy selection flags explicitly.
  hwymypffft::GeneralPlan<double> p_nat, p_sp, p_prime;
  if (!check(hwymypffft::GeneralPlan<double>::try_create(128u, hwymypffft::TransformKind::kComplex,
                                                         p_nat) == hwymypffft::Status::kOk &&
                 p_nat.uses_native_fast_path() && p_nat.bluestein_padded_size() == 0u,
             "128 uses native fast path") ||
      !check(hwymypffft::GeneralPlan<double>::try_create(624u, hwymypffft::TransformKind::kComplex,
                                                         p_sp) == hwymypffft::Status::kOk &&
                 !p_sp.uses_native_fast_path() && p_sp.uses_smooth_prime_factorization() &&
                 p_sp.bluestein_padded_size() == 32u,
             "624 (48*13) uses Smooth x Prime with M=32") ||
      !check(hwymypffft::GeneralPlan<double>::try_create(97u, hwymypffft::TransformKind::kComplex,
                                                         p_prime) == hwymypffft::Status::kOk &&
                 !p_prime.uses_native_fast_path() && !p_prime.uses_smooth_prime_factorization() &&
                 p_prime.bluestein_padded_size() == 240u,
             "97 uses pure Bluestein with M=240")) {
    return 1;
  }

  std::printf("All GeneralPlan<T> (Bluestein / Smooth x Prime / RT zero-alloc) tests PASSED.\n");
  return 0;
}
