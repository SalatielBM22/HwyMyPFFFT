// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Tests for optional HwyMyPFFFT::ext (ND c2c/r2c/c2r with core 5-smooth
// delegation, DCT/DST I-IV, Hartley genuine/separable, long double across
// 53/64/113-bit platforms, exception-to-Status boundary, and 199-bit oracle dump).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "hwymypffft/bluestein.hpp"
#include "hwymypffft/ext/ext.hpp"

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
  long double next_signed_ld() {
    const long double hi =
        static_cast<long double>(next_u64()) * (1.0L / 18446744073709551616.0L);
    const long double lo =
        static_cast<long double>(next_u64()) * (1.0L / (18446744073709551616.0L * 18446744073709551616.0L));
    return 2.0L * (hi + lo) - 1.0L;
  }
};

template <typename T>
double min_snr_db_for_type() {
  constexpr int digits = std::numeric_limits<T>::digits;
  if constexpr (digits <= 24) {
    return 115.0;  // binary32
  } else if constexpr (digits <= 53) {
    return 280.0;  // binary64 (double or 53-bit long double on MSVC/macOS ARM64)
  } else if constexpr (digits <= 64) {
    return 345.0;  // x87 80-bit extended (Linux x86-64)
  } else {
    return 630.0;  // binary128 quad (Linux AArch64 / RISC-V)
  }
}

template <typename T>
double rel_l2_snr_db(const T* dut, const T* ref, std::size_t count) {
  long double sig = 0.0L;
  long double err = 0.0L;
  for (std::size_t i = 0u; i < count; ++i) {
    const long double r = static_cast<long double>(ref[i]);
    const long double d = static_cast<long double>(dut[i]) - r;
    sig += r * r;
    err += d * d;
  }
  if (err == 0.0L) return 750.0;
  if (sig == 0.0L) return 0.0;
  return static_cast<double>(10.0L * std::log10(sig / err));
}

bool test_error_contracts() {
  using namespace hwymypffft;
  const std::size_t shp2[2] = {4u, 8u};
  const std::size_t bad_zero[2] = {4u, 0u};
  const std::size_t one = 1u;
  double buf[64]{};

  if (!check(ext::c2c_nd<double>(nullptr, 2u, buf, buf, Direction::kForward) == Status::kNullPointer,
             "null shape") ||
      !check(ext::c2c_nd<double>(shp2, 0u, buf, buf, Direction::kForward) == Status::kInvalidSize,
             "rank 0") ||
      !check(ext::c2c_nd<double>(bad_zero, 2u, buf, buf, Direction::kForward) == Status::kInvalidSize,
             "zero dim") ||
      !check(ext::c2c_nd<double>(shp2, 2u, nullptr, buf, Direction::kForward) == Status::kNullPointer,
             "null input") ||
      !check(ext::c2c_nd<double>(shp2, 2u, buf, buf, static_cast<Direction>(99)) ==
                 Status::kInvalidArgument,
             "bad direction") ||
      !check(ext::r2c_nd<double>(shp2, 2u, buf, buf) == Status::kInvalidArgument,
             "r2c in-place rejected") ||
      !check(ext::c2r_nd<double>(shp2, 2u, buf, buf) == Status::kInvalidArgument,
             "c2r in-place rejected") ||
      !check(ext::dct_nd<double>(&one, 1u, ext::DctType::kI, buf, buf) == Status::kInvalidSize,
             "DCT-I N=1 rejected without abort") ||
      !check(ext::dct_nd<double>(shp2, 2u, static_cast<ext::DctType>(9), buf, buf) ==
                 Status::kInvalidArgument,
             "bad DCT type") ||
      !check(ext::dst_nd<double>(shp2, 2u, static_cast<ext::DstType>(0), buf, buf) ==
                 Status::kInvalidArgument,
             "bad DST type") ||
      !check(ext::hartley_nd<double>(shp2, 2u, buf, buf, static_cast<ext::HartleyMode>(5)) ==
                 Status::kInvalidArgument,
             "bad Hartley mode")) {
    return false;
  }
  if (!check(ext::axis_uses_core_simd(32u, TransformKind::kReal) &&
                 ext::axis_uses_core_simd(16u, TransformKind::kComplex) &&
                 !ext::axis_uses_core_simd(17u, TransformKind::kComplex),
             "axis_uses_core_simd flags")) {
    return false;
  }
  const std::size_t ld_bits = ext::long_double_mantissa_digits();
  if (!check(ld_bits == 53u || ld_bits == 64u || ld_bits == 113u || ld_bits >= 53u,
             "long_double_mantissa_digits valid")) {
    return false;
  }
  return true;
}

// Cross-check 2D c2c_nd against separable 1D GeneralPlan<double> to prove
// hybrid core 5-smooth delegation + pocketfft non-5-smooth axes match exactly.
bool test_hybrid_nd_vs_general_plan() {
  using namespace hwymypffft;
  const std::pair<std::size_t, std::size_t> shapes[] = {
      {16u, 32u},  // pure 5-smooth (both axes on core Highway SIMD)
      {32u, 17u},  // outer core + inner pocketfft
      {17u, 64u},  // outer pocketfft + inner core
      {7u, 11u},   // pure prime (both axes on pocketfft)
  };
  for (const auto& [r, c] : shapes) {
    const std::size_t shp[2] = {r, c};
    const std::size_t total = r * c;
    std::vector<double> in(2u * total), out(2u * total), ref(2u * total);
    SplitMix64 rng(0xE1700001ULL + r * 31u + c * 17u);
    for (auto& v : in) v = static_cast<double>(rng.next_signed_ld());

    if (!check(ext::c2c_nd<double>(shp, 2u, in.data(), out.data(), Direction::kForward) ==
                   Status::kOk,
               "c2c_nd 2D fwd")) {
      return false;
    }

    // Separable reference using GeneralPlan<double>: rows then cols.
    GeneralPlan<double> pr, pc;
    if (!check(GeneralPlan<double>::try_create(r, TransformKind::kComplex, pr) == Status::kOk &&
                   GeneralPlan<double>::try_create(c, TransformKind::kComplex, pc) == Status::kOk,
               "GeneralPlan ref create")) {
      return false;
    }
    std::vector<double> tmp(2u * total);
    for (std::size_t i = 0u; i < r; ++i) {
      if (pc.transform(in.data() + i * 2u * c, tmp.data() + i * 2u * c, nullptr,
                       Direction::kForward) != Status::kOk) {
        return false;
      }
    }
    std::vector<double> col_in(2u * r), col_out(2u * r);
    for (std::size_t j = 0u; j < c; ++j) {
      for (std::size_t i = 0u; i < r; ++i) {
        col_in[2u * i] = tmp[(i * c + j) * 2u];
        col_in[2u * i + 1u] = tmp[(i * c + j) * 2u + 1u];
      }
      if (pr.transform(col_in.data(), col_out.data(), nullptr, Direction::kForward) != Status::kOk) {
        return false;
      }
      for (std::size_t i = 0u; i < r; ++i) {
        ref[(i * c + j) * 2u] = col_out[2u * i];
        ref[(i * c + j) * 2u + 1u] = col_out[2u * i + 1u];
      }
    }

    const double snr = rel_l2_snr_db(out.data(), ref.data(), 2u * total);
    if (snr < 285.0) {
      std::fprintf(stderr, "FAIL: hybrid 2D c2c (%zux%zu) SNR=%.2f dB\n", r, c, snr);
      return false;
    }
  }
  return true;
}

template <typename T>
bool test_nd_roundtrips() {
  using namespace hwymypffft;
  const double min_snr = min_snr_db_for_type<T>();
  const std::vector<std::vector<std::size_t>> shapes = {
      {32u}, {17u}, {16u, 32u}, {32u, 17u}, {17u, 64u}, {7u, 11u}, {16u, 7u, 32u}, {5u, 7u, 9u},
  };

  for (const auto& shp : shapes) {
    std::size_t total = 1u;
    for (std::size_t d : shp) total *= d;

    // 1. c2c roundtrip (out-of-place and in-place, with scaling).
    std::vector<T> in(2u * total), freq(2u * total), rt(2u * total);
    SplitMix64 rng(0xC2C00001ULL + total * 13u + sizeof(T));
    for (auto& v : in) v = static_cast<T>(rng.next_signed_ld());
    const T inv_n = T{1} / static_cast<T>(total);

    if (!check(ext::c2c_nd<T>(shp.data(), shp.size(), in.data(), freq.data(),
                              Direction::kForward) == Status::kOk &&
                   ext::c2c_nd<T>(shp.data(), shp.size(), freq.data(), rt.data(),
                                  Direction::kBackward, inv_n) == Status::kOk,
               "c2c_nd roundtrip")) {
      return false;
    }
    const double snr_c = rel_l2_snr_db(rt.data(), in.data(), 2u * total);
    if (snr_c < min_snr) {
      std::fprintf(stderr, "FAIL: c2c_nd rt digits=%d total=%zu SNR=%.2f < %.1f\n",
                   std::numeric_limits<T>::digits, total, snr_c, min_snr);
      return false;
    }

    // In-place c2c.
    std::vector<T> ip = in;
    if (!check(ext::c2c_nd<T>(shp.data(), shp.size(), ip.data(), ip.data(),
                              Direction::kForward) == Status::kOk &&
                   ext::c2c_nd<T>(shp.data(), shp.size(), ip.data(), ip.data(),
                                  Direction::kBackward, inv_n) == Status::kOk,
               "c2c_nd in-place")) {
      return false;
    }
    if (rel_l2_snr_db(ip.data(), in.data(), 2u * total) < min_snr) return false;

    // 2. r2c + c2r roundtrip + const input non-mutation check.
    const std::size_t n_last = shp.back();
    const std::size_t h_last = n_last / 2u + 1u;
    const std::size_t spec_cplx = (total / n_last) * h_last;
    std::vector<T> rin(total), rspec(2u * spec_cplx), rrt(total);
    for (auto& v : rin) v = static_cast<T>(rng.next_signed_ld());

    if (!check(ext::r2c_nd<T>(shp.data(), shp.size(), rin.data(), rspec.data()) == Status::kOk,
               "r2c_nd fwd")) {
      return false;
    }
    const std::vector<T> rspec_copy = rspec;
    if (!check(ext::c2r_nd<T>(shp.data(), shp.size(), rspec.data(), rrt.data(), inv_n) ==
                   Status::kOk,
               "c2r_nd bwd")) {
      return false;
    }
    if (!check(std::memcmp(rspec.data(), rspec_copy.data(), rspec.size() * sizeof(T)) == 0,
               "c2r_nd must not mutate const input")) {
      return false;
    }
    const double snr_r = rel_l2_snr_db(rrt.data(), rin.data(), total);
    if (snr_r < min_snr) {
      std::fprintf(stderr, "FAIL: r2c/c2r_nd rt digits=%d total=%zu SNR=%.2f < %.1f\n",
                   std::numeric_limits<T>::digits, total, snr_r, min_snr);
      return false;
    }
  }
  return true;
}

template <typename T>
bool test_r2r_roundtrips() {
  using namespace hwymypffft;
  const double min_snr = min_snr_db_for_type<T>() - 10.0;
  const std::size_t sizes[] = {2u, 7u, 8u, 17u, 32u, 64u, 97u};

  for (std::size_t n : sizes) {
    std::vector<T> in(n), mid(n), rt(n);
    SplitMix64 rng(0xDC570001ULL + n * 29u + sizeof(T));
    for (auto& v : in) v = static_cast<T>(rng.next_signed_ld());

    for (bool ortho : {false, true}) {
      // DCT-I self-inverse: scale = 1 / (2*(n-1))
      const T s1 = T{1} / static_cast<T>(2u * (n - 1u));
      if (!check(ext::dct_1d<T>(n, ext::DctType::kI, in.data(), mid.data(), ortho) == Status::kOk &&
                     ext::dct_1d<T>(n, ext::DctType::kI, mid.data(), rt.data(), ortho, s1) ==
                         Status::kOk,
                 "DCT-I roundtrip") ||
          rel_l2_snr_db(rt.data(), in.data(), n) < min_snr) {
        return false;
      }

      // DCT-II -> DCT-III: scale = 1 / (2*n)
      const T s2 = T{1} / static_cast<T>(2u * n);
      if (!check(ext::dct_1d<T>(n, ext::DctType::kII, in.data(), mid.data(), ortho) == Status::kOk &&
                     ext::dct_1d<T>(n, ext::DctType::kIII, mid.data(), rt.data(), ortho, s2) ==
                         Status::kOk,
                 "DCT-II/III roundtrip") ||
          rel_l2_snr_db(rt.data(), in.data(), n) < min_snr) {
        return false;
      }

      // DCT-IV self-inverse: scale = 1 / (2*n)
      if (!check(ext::dct_1d<T>(n, ext::DctType::kIV, in.data(), mid.data(), ortho) == Status::kOk &&
                     ext::dct_1d<T>(n, ext::DctType::kIV, mid.data(), rt.data(), ortho, s2) ==
                         Status::kOk,
                 "DCT-IV roundtrip") ||
          rel_l2_snr_db(rt.data(), in.data(), n) < min_snr) {
        return false;
      }

      // DST-I self-inverse: scale = 1 / (2*(n+1))
      const T ss1 = T{1} / static_cast<T>(2u * (n + 1u));
      if (!check(ext::dst_1d<T>(n, ext::DstType::kI, in.data(), mid.data(), ortho) == Status::kOk &&
                     ext::dst_1d<T>(n, ext::DstType::kI, mid.data(), rt.data(), ortho, ss1) ==
                         Status::kOk,
                 "DST-I roundtrip") ||
          rel_l2_snr_db(rt.data(), in.data(), n) < min_snr) {
        return false;
      }

      // DST-II -> DST-III: scale = 1 / (2*n)
      if (!check(ext::dst_1d<T>(n, ext::DstType::kII, in.data(), mid.data(), ortho) == Status::kOk &&
                     ext::dst_1d<T>(n, ext::DstType::kIII, mid.data(), rt.data(), ortho, s2) ==
                         Status::kOk,
                 "DST-II/III roundtrip") ||
          rel_l2_snr_db(rt.data(), in.data(), n) < min_snr) {
        return false;
      }

      // DST-IV self-inverse: scale = 1 / (2*n)
      if (!check(ext::dst_1d<T>(n, ext::DstType::kIV, in.data(), mid.data(), ortho) == Status::kOk &&
                     ext::dst_1d<T>(n, ext::DstType::kIV, mid.data(), rt.data(), ortho, s2) ==
                         Status::kOk,
                 "DST-IV roundtrip") ||
          rel_l2_snr_db(rt.data(), in.data(), n) < min_snr) {
        return false;
      }
    }

    // Hartley 1D self-inverse: H(H(x)) == n * x.
    const T sh = T{1} / static_cast<T>(n);
    if (!check(ext::hartley_1d<T>(n, in.data(), mid.data()) == Status::kOk &&
                   ext::hartley_1d<T>(n, mid.data(), rt.data(), sh) == Status::kOk,
               "Hartley 1D roundtrip") ||
        rel_l2_snr_db(rt.data(), in.data(), n) < min_snr) {
      return false;
    }
  }

  // 2D Hartley genuine & separable self-inverse checks.
  const std::size_t shp[2] = {7u, 11u};
  const std::size_t n2 = 77u;
  std::vector<T> in2(n2), mid2(n2), rt2(n2);
  SplitMix64 rng(0x4A772D01ULL + sizeof(T));
  for (auto& v : in2) v = static_cast<T>(rng.next_signed_ld());
  const T inv = T{1} / static_cast<T>(n2);
  for (auto mode : {ext::HartleyMode::kGenuine, ext::HartleyMode::kSeparable}) {
    if (!check(ext::hartley_nd<T>(shp, 2u, in2.data(), mid2.data(), mode) == Status::kOk &&
                   ext::hartley_nd<T>(shp, 2u, mid2.data(), rt2.data(), mode, inv) == Status::kOk,
               "Hartley 2D roundtrip") ||
        rel_l2_snr_db(rt2.data(), in2.data(), n2) < min_snr) {
      return false;
    }
  }
  return true;
}

template <typename T>
bool write_oracle_vec(const std::filesystem::path& path, const T* data, std::size_t count) {
  if constexpr (std::is_same_v<T, long double>) {
    std::ofstream ofs(path);
    char buf[128];
    for (std::size_t i = 0u; i < count; ++i) {
      std::snprintf(buf, sizeof(buf), "%.40La\n", data[i]);
      ofs << buf;
    }
    return ofs.good();
  } else {
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(data),
              static_cast<std::streamsize>(count * sizeof(T)));
    return ofs.good();
  }
}

template <typename T>
bool dump_ext_oracle_dtype(const std::filesystem::path& dir, const char* tag) {
  using namespace hwymypffft;
  const char* ext_suf = std::is_same_v<T, long double> ? ".hex" : ".bin";

  // 1. ND 2D c2c (16x7 hybrid, 32x16 pure core)
  const std::pair<std::size_t, std::size_t> c2c_shapes[] = {{16u, 7u}, {32u, 16u}};
  for (const auto& [r, c] : c2c_shapes) {
    const std::size_t shp[2] = {r, c};
    std::vector<T> in(2u * r * c), out(2u * r * c);
    SplitMix64 rng(0xE0010000ULL + r * 37u + c * 13u + sizeof(T));
    for (auto& v : in) v = static_cast<T>(rng.next_signed_ld());
    if (ext::c2c_nd<T>(shp, 2u, in.data(), out.data(), Direction::kForward) != Status::kOk) {
      return false;
    }
    const std::string stem =
        std::string("ext_") + tag + "_c2c2d_" + std::to_string(r) + "x" + std::to_string(c);
    if (!write_oracle_vec(dir / (stem + "_in" + ext_suf), in.data(), in.size()) ||
        !write_oracle_vec(dir / (stem + "_out" + ext_suf), out.data(), out.size())) {
      return false;
    }
  }

  // 2. ND 2D r2c (17x32 hybrid with core real axis, 7x11 pure prime)
  const std::pair<std::size_t, std::size_t> r2c_shapes[] = {{17u, 32u}, {7u, 11u}};
  for (const auto& [r, c] : r2c_shapes) {
    const std::size_t shp[2] = {r, c};
    const std::size_t spec_n = 2u * r * (c / 2u + 1u);
    std::vector<T> in(r * c), out(spec_n);
    SplitMix64 rng(0xE0020000ULL + r * 41u + c * 19u + sizeof(T));
    for (auto& v : in) v = static_cast<T>(rng.next_signed_ld());
    if (ext::r2c_nd<T>(shp, 2u, in.data(), out.data()) != Status::kOk) return false;
    const std::string stem =
        std::string("ext_") + tag + "_r2c2d_" + std::to_string(r) + "x" + std::to_string(c);
    if (!write_oracle_vec(dir / (stem + "_in" + ext_suf), in.data(), in.size()) ||
        !write_oracle_vec(dir / (stem + "_out" + ext_suf), out.data(), out.size())) {
      return false;
    }
  }

  // 3. DCT I-IV & DST I-IV (including 32, 64, 127 for O(sqrt(log N)) verification)
  const std::size_t r2r_sizes[] = {8u, 17u, 32u, 64u, 127u};
  for (std::size_t n : r2r_sizes) {
    std::vector<T> in(n), out(n);
    SplitMix64 rng(0xE0030000ULL + n * 53u + sizeof(T));
    for (auto& v : in) v = static_cast<T>(rng.next_signed_ld());
    for (int t = 1; t <= 4; ++t) {
      for (bool ortho : {false, true}) {
        if (ext::dct_1d<T>(n, static_cast<ext::DctType>(t), in.data(), out.data(), ortho) !=
            Status::kOk) {
          return false;
        }
        const std::string sd = std::string("ext_") + tag + "_dct" + std::to_string(t) +
                               (ortho ? "_ortho_" : "_raw_") + std::to_string(n);
        if (!write_oracle_vec(dir / (sd + "_in" + ext_suf), in.data(), n) ||
            !write_oracle_vec(dir / (sd + "_out" + ext_suf), out.data(), n)) {
          return false;
        }

        if (ext::dst_1d<T>(n, static_cast<ext::DstType>(t), in.data(), out.data(), ortho) !=
            Status::kOk) {
          return false;
        }
        const std::string ss = std::string("ext_") + tag + "_dst" + std::to_string(t) +
                               (ortho ? "_ortho_" : "_raw_") + std::to_string(n);
        if (!write_oracle_vec(dir / (ss + "_in" + ext_suf), in.data(), n) ||
            !write_oracle_vec(dir / (ss + "_out" + ext_suf), out.data(), n)) {
          return false;
        }
      }
    }
  }

  // 4. Hartley 1D (17, 64, 97) & 2D genuine (7x11)
  for (std::size_t n : {17u, 64u, 97u}) {
    std::vector<T> in(n), out(n);
    SplitMix64 rng(0xE0040000ULL + n * 61u + sizeof(T));
    for (auto& v : in) v = static_cast<T>(rng.next_signed_ld());
    if (ext::hartley_1d<T>(n, in.data(), out.data()) != Status::kOk) return false;
    const std::string sh = std::string("ext_") + tag + "_hartley1d_" + std::to_string(n);
    if (!write_oracle_vec(dir / (sh + "_in" + ext_suf), in.data(), n) ||
        !write_oracle_vec(dir / (sh + "_out" + ext_suf), out.data(), n)) {
      return false;
    }
  }
  {
    const std::size_t shp[2] = {7u, 11u};
    std::vector<T> in(77u), out(77u);
    SplitMix64 rng(0xE0050000ULL + sizeof(T));
    for (auto& v : in) v = static_cast<T>(rng.next_signed_ld());
    if (ext::hartley_nd<T>(shp, 2u, in.data(), out.data(), ext::HartleyMode::kGenuine) !=
        Status::kOk) {
      return false;
    }
    const std::string sh2 = std::string("ext_") + tag + "_hartley2d_7x11";
    if (!write_oracle_vec(dir / (sh2 + "_in" + ext_suf), in.data(), 77u) ||
        !write_oracle_vec(dir / (sh2 + "_out" + ext_suf), out.data(), 77u)) {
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
      {
        std::ofstream ofs(dir / "ld_digits.txt");
        ofs << hwymypffft::ext::long_double_mantissa_digits() << "\n";
      }
      if (!dump_ext_oracle_dtype<float>(dir, "f32") ||
          !dump_ext_oracle_dtype<double>(dir, "f64") ||
          !dump_ext_oracle_dtype<long double>(dir, "ld")) {
        std::fprintf(stderr, "FAIL: ext oracle dump failed\n");
        return 1;
      }
      return 0;
    }
  }

  if (!test_error_contracts() || !test_hybrid_nd_vs_general_plan() ||
      !test_nd_roundtrips<float>() || !test_nd_roundtrips<double>() ||
      !test_nd_roundtrips<long double>() ||
      !test_r2r_roundtrips<float>() || !test_r2r_roundtrips<double>() ||
      !test_r2r_roundtrips<long double>()) {
    return 1;
  }

  std::printf("All HwyMyPFFFT::ext tests PASSED (long double mantissa digits = %zu).\n",
              hwymypffft::ext::long_double_mantissa_digits());
  return 0;
}
