// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// float and double implementations for HwyMyPFFFT::ext.
// Multi-dimensional transforms delegate every 5-smooth 1D axis to
// HwyMyPFFFT::core (Highway SIMD Plan<T>) and remaining axes to pocketfft.

#include <cstddef>
#include <cstring>
#include <vector>

#include "hwymypffft/ext/ext.hpp"
#include "hwymypffft/plan.hpp"
#include "src/ext/pocketfft_bridge.hpp"

namespace hwymypffft {
namespace ext {
namespace {

// Executes a single complex axis `axis` of a row-major tensor `data` in-place
// using HwyMyPFFFT::core's Highway SIMD Plan<T>.
template <typename T>
Status RunCoreComplexAxis(const std::size_t* shape,
                          std::size_t rank,
                          std::size_t axis,
                          T* data,
                          Direction dir) {
  const std::size_t axis_len = shape[axis];
  Plan<T> plan;
  const Status ps = Plan<T>::try_create(axis_len, TransformKind::kComplex, plan);
  if (ps != Status::kOk) return ps;

  std::size_t outer = 1u;
  for (std::size_t i = 0u; i < axis; ++i) outer *= shape[i];
  std::size_t inner = 1u;
  for (std::size_t i = axis + 1u; i < rank; ++i) inner *= shape[i];

  std::vector<T> scratch(plan.scratch_elements());
  if (inner == 1u) {
    // Contiguous innermost axis: run Plan<T> directly in-place on each row.
    for (std::size_t o = 0u; o < outer; ++o) {
      T* row = data + o * axis_len * 2u;
      const Status st = plan.transform_ordered(row, row, scratch.data(), dir);
      if (st != Status::kOk) return st;
    }
    return Status::kOk;
  }

  // Strided outer axis: gather -> Plan<T> -> scatter per 1D line.
  std::vector<T> line_in(2u * axis_len);
  std::vector<T> line_out(2u * axis_len);
  const std::size_t block_stride = axis_len * inner;
  for (std::size_t o = 0u; o < outer; ++o) {
    T* base_o = data + o * block_stride * 2u;
    for (std::size_t in_idx = 0u; in_idx < inner; ++in_idx) {
      for (std::size_t k = 0u; k < axis_len; ++k) {
        const std::size_t off = (k * inner + in_idx) * 2u;
        line_in[2u * k] = base_o[off];
        line_in[2u * k + 1u] = base_o[off + 1u];
      }
      const Status st = plan.transform_ordered(line_in.data(), line_out.data(), scratch.data(), dir);
      if (st != Status::kOk) return st;
      for (std::size_t k = 0u; k < axis_len; ++k) {
        const std::size_t off = (k * inner + in_idx) * 2u;
        base_o[off] = line_out[2u * k];
        base_o[off + 1u] = line_out[2u * k + 1u];
      }
    }
  }
  return Status::kOk;
}

// Hybrid multi-axis complex DFT on an existing in-place buffer `data` over
// axes `0 .. num_axes - 1`. Delegates every 5-smooth axis to core Plan<T> and
// runs all remaining axes in one pocketfft::c2c call (applying `scale` once).
template <typename T>
Status RunHybridComplexAxesInPlace(const std::size_t* shape,
                                   std::size_t rank,
                                   std::size_t num_axes,
                                   std::size_t total_complex,
                                   T* data,
                                   Direction dir,
                                   T scale) {
  pocketfft::shape_t pf_axes;
  pf_axes.reserve(num_axes);

  for (std::size_t a = 0u; a < num_axes; ++a) {
    if (is_valid_transform_size(shape[a], TransformKind::kComplex)) {
      const Status st = RunCoreComplexAxis<T>(shape, rank, a, data, dir);
      if (st != Status::kOk) return st;
    } else {
      pf_axes.push_back(a);
    }
  }

  if (!pf_axes.empty()) {
    const pocketfft::shape_t shp(shape, shape + rank);
    const pocketfft::stride_t strides = detail::MakeRowMajorStrides(shp, sizeof(std::complex<T>));
    pocketfft::c2c<T>(shp, strides, strides, pf_axes, dir == Direction::kForward,
                      reinterpret_cast<const std::complex<T>*>(data),
                      reinterpret_cast<std::complex<T>*>(data), scale, 1u);
  } else if (scale != T{1}) {
    const std::size_t scalars = 2u * total_complex;
    for (std::size_t i = 0u; i < scalars; ++i) {
      data[i] *= scale;
    }
  }
  return Status::kOk;
}

template <typename T>
Status RunHybridC2C(const std::size_t* shape,
                    std::size_t rank,
                    const T* input,
                    T* output,
                    Direction dir,
                    T scale) noexcept {
  if (!detail::is_direction(dir)) return Status::kInvalidArgument;
  if (input == nullptr || output == nullptr) return Status::kNullPointer;
  std::size_t total = 0u;
  const Status vs = detail::ValidateShape(shape, rank, sizeof(std::complex<T>), total);
  if (vs != Status::kOk) return vs;

  return detail::TranslatePocketfftExceptions([&]() -> Status {
    if (input != output) {
      std::memcpy(output, input, 2u * total * sizeof(T));
    }
    return RunHybridComplexAxesInPlace<T>(shape, rank, rank, total, output, dir, scale);
  });
}

template <typename T>
Status RunHybridR2C(const std::size_t* shape,
                    std::size_t rank,
                    const T* input,
                    T* output,
                    T scale) noexcept {
  if (input == nullptr || output == nullptr) return Status::kNullPointer;
  if (input == output) return Status::kInvalidArgument;
  std::size_t total_real = 0u;
  const Status vs = detail::ValidateShape(shape, rank, sizeof(std::complex<T>), total_real);
  if (vs != Status::kOk) return vs;

  return detail::TranslatePocketfftExceptions([&]() -> Status {
    const std::size_t n_last = shape[rank - 1u];
    const std::size_t h_last = n_last / 2u + 1u;
    const std::size_t outer = total_real / n_last;

    std::vector<std::size_t> spec_shape(shape, shape + rank);
    spec_shape[rank - 1u] = h_last;
    const std::size_t total_spec = outer * h_last;

    bool scaled = false;
    if (is_valid_transform_size(n_last, TransformKind::kReal)) {
      Plan<T> plan;
      const Status ps = Plan<T>::try_create(n_last, TransformKind::kReal, plan);
      if (ps != Status::kOk) return ps;
      std::vector<T> scratch(plan.scratch_elements());
      for (std::size_t o = 0u; o < outer; ++o) {
        const T* row_in = input + o * n_last;
        T* row_out = output + o * (2u * h_last);
        const Status st =
            plan.transform_ordered(row_in, row_out, scratch.data(), Direction::kForward);
        if (st != Status::kOk) return st;
        // O(1) PFFFT ordered [DC, Nyq, Re1, Im1, ...] -> Hermitian [DC, 0, Re1, Im1, ..., Nyq, 0].
        const T nyq = row_out[1];
        row_out[1] = T{0};
        row_out[n_last] = nyq;
        row_out[n_last + 1u] = T{0};
      }
    } else {
      const pocketfft::shape_t shp_in(shape, shape + rank);
      const pocketfft::shape_t shp_out(spec_shape.begin(), spec_shape.end());
      const pocketfft::stride_t st_in = detail::MakeRowMajorStrides(shp_in, sizeof(T));
      const pocketfft::stride_t st_out =
          detail::MakeRowMajorStrides(shp_out, sizeof(std::complex<T>));
      pocketfft::r2c<T>(shp_in, st_in, st_out, rank - 1u, pocketfft::FORWARD, input,
                        reinterpret_cast<std::complex<T>*>(output), scale, 1u);
      scaled = true;
    }

    const T rem_scale = scaled ? T{1} : scale;
    if (rank > 1u) {
      return RunHybridComplexAxesInPlace<T>(spec_shape.data(), rank, rank - 1u, total_spec, output,
                                            Direction::kForward, rem_scale);
    }
    if (rem_scale != T{1}) {
      const std::size_t scalars = 2u * total_spec;
      for (std::size_t i = 0u; i < scalars; ++i) output[i] *= rem_scale;
    }
    return Status::kOk;
  });
}

template <typename T>
Status RunHybridC2R(const std::size_t* shape,
                    std::size_t rank,
                    const T* input,
                    T* output,
                    T scale) noexcept {
  if (input == nullptr || output == nullptr) return Status::kNullPointer;
  if (input == output) return Status::kInvalidArgument;
  std::size_t total_real = 0u;
  const Status vs = detail::ValidateShape(shape, rank, sizeof(std::complex<T>), total_real);
  if (vs != Status::kOk) return vs;

  return detail::TranslatePocketfftExceptions([&]() -> Status {
    const std::size_t n_last = shape[rank - 1u];
    const std::size_t h_last = n_last / 2u + 1u;
    const std::size_t outer = total_real / n_last;

    std::vector<std::size_t> spec_shape(shape, shape + rank);
    spec_shape[rank - 1u] = h_last;
    const std::size_t total_spec = outer * h_last;

    // Work on a temporary copy for outer axes so const input is never mutated.
    const T* c2r_src = input;
    std::vector<T> tmp_spec;
    if (rank > 1u) {
      tmp_spec.assign(input, input + 2u * total_spec);
      const Status st = RunHybridComplexAxesInPlace<T>(
          spec_shape.data(), rank, rank - 1u, total_spec, tmp_spec.data(), Direction::kBackward,
          T{1});
      if (st != Status::kOk) return st;
      c2r_src = tmp_spec.data();
    }

    if (is_valid_transform_size(n_last, TransformKind::kReal)) {
      Plan<T> plan;
      const Status ps = Plan<T>::try_create(n_last, TransformKind::kReal, plan);
      if (ps != Status::kOk) return ps;
      std::vector<T> packed(n_last);
      std::vector<T> scratch(plan.scratch_elements());
      for (std::size_t o = 0u; o < outer; ++o) {
        const T* row_in = c2r_src + o * (2u * h_last);
        T* row_out = output + o * n_last;
        packed[0] = row_in[0];
        packed[1] = row_in[n_last];
        std::memcpy(packed.data() + 2u, row_in + 2u, (n_last - 2u) * sizeof(T));
        const Status st =
            plan.transform_ordered(packed.data(), row_out, scratch.data(), Direction::kBackward);
        if (st != Status::kOk) return st;
        if (scale != T{1}) {
          for (std::size_t j = 0u; j < n_last; ++j) row_out[j] *= scale;
        }
      }
      return Status::kOk;
    }

    const pocketfft::shape_t shp_out(shape, shape + rank);
    const pocketfft::shape_t shp_in(spec_shape.begin(), spec_shape.end());
    const pocketfft::stride_t st_in = detail::MakeRowMajorStrides(shp_in, sizeof(std::complex<T>));
    const pocketfft::stride_t st_out = detail::MakeRowMajorStrides(shp_out, sizeof(T));
    pocketfft::c2r<T>(shp_out, st_in, st_out, rank - 1u, pocketfft::BACKWARD,
                      reinterpret_cast<const std::complex<T>*>(c2r_src), output, scale, 1u);
    return Status::kOk;
  });
}

}  // namespace

template <>
Status c2c_nd<float>(const std::size_t* shape, std::size_t rank, const float* input, float* output,
                     Direction dir, float scale) noexcept {
  return RunHybridC2C<float>(shape, rank, input, output, dir, scale);
}

template <>
Status c2c_nd<double>(const std::size_t* shape, std::size_t rank, const double* input,
                      double* output, Direction dir, double scale) noexcept {
  return RunHybridC2C<double>(shape, rank, input, output, dir, scale);
}

template <>
Status r2c_nd<float>(const std::size_t* shape, std::size_t rank, const float* input, float* output,
                     float scale) noexcept {
  return RunHybridR2C<float>(shape, rank, input, output, scale);
}

template <>
Status r2c_nd<double>(const std::size_t* shape, std::size_t rank, const double* input,
                      double* output, double scale) noexcept {
  return RunHybridR2C<double>(shape, rank, input, output, scale);
}

template <>
Status c2r_nd<float>(const std::size_t* shape, std::size_t rank, const float* input, float* output,
                     float scale) noexcept {
  return RunHybridC2R<float>(shape, rank, input, output, scale);
}

template <>
Status c2r_nd<double>(const std::size_t* shape, std::size_t rank, const double* input,
                      double* output, double scale) noexcept {
  return RunHybridC2R<double>(shape, rank, input, output, scale);
}

template <>
Status dct_nd<float>(const std::size_t* shape, std::size_t rank, DctType type, const float* input,
                     float* output, bool ortho, float scale) noexcept {
  return detail::RunPocketfftDct<float>(shape, rank, type, input, output, ortho, scale);
}

template <>
Status dct_nd<double>(const std::size_t* shape, std::size_t rank, DctType type, const double* input,
                      double* output, bool ortho, double scale) noexcept {
  return detail::RunPocketfftDct<double>(shape, rank, type, input, output, ortho, scale);
}

template <>
Status dst_nd<float>(const std::size_t* shape, std::size_t rank, DstType type, const float* input,
                     float* output, bool ortho, float scale) noexcept {
  return detail::RunPocketfftDst<float>(shape, rank, type, input, output, ortho, scale);
}

template <>
Status dst_nd<double>(const std::size_t* shape, std::size_t rank, DstType type, const double* input,
                      double* output, bool ortho, double scale) noexcept {
  return detail::RunPocketfftDst<double>(shape, rank, type, input, output, ortho, scale);
}

template <>
Status hartley_nd<float>(const std::size_t* shape, std::size_t rank, const float* input,
                         float* output, HartleyMode mode, float scale) noexcept {
  return detail::RunPocketfftHartley<float>(shape, rank, input, output, mode, scale);
}

template <>
Status hartley_nd<double>(const std::size_t* shape, std::size_t rank, const double* input,
                          double* output, HartleyMode mode, double scale) noexcept {
  return detail::RunPocketfftHartley<double>(shape, rank, input, output, mode, scale);
}

}  // namespace ext
}  // namespace hwymypffft
