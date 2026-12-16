// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Based on marton78/pffft (BSD 3-Clause License).

// Include-guarded per Highway target pass (no #pragma once).
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace hwymypffft {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// Complex multiply using native Highway FMA primitives:
//   out_re = ar * br - ai * bi
//   out_im = ar * bi + ai * br
template <class D, class V = hn::VFromD<D>>
HWY_INLINE void ComplexMul(D /*d*/, V ar, V ai, V br, V bi, V& out_re, V& out_im) {
  out_re = hn::NegMulAdd(ai, bi, hn::Mul(ar, br));
  out_im = hn::MulAdd(ai, br, hn::Mul(ar, bi));
}

// Complex multiply-accumulate with scalar gain:
//   acc_re += scale * (ar * br - ai * bi)
//   acc_im += scale * (ar * bi + ai * br)
template <class D, class V = hn::VFromD<D>>
HWY_INLINE void ComplexMulAccScaled(D d, V ar, V ai, V br, V bi, V vscale,
                                    V& acc_re, V& acc_im) {
  V prod_re;
  V prod_im;
  ComplexMul(d, ar, ai, br, bi, prod_re, prod_im);
  acc_re = hn::MulAdd(prod_re, vscale, acc_re);
  acc_im = hn::MulAdd(prod_im, vscale, acc_im);
}

// Complex multiply-store with scalar gain:
//   out_re = scale * (ar * br - ai * bi)
//   out_im = scale * (ar * bi + ai * br)
template <class D, class V = hn::VFromD<D>>
HWY_INLINE void ComplexMulScaled(D d, V ar, V ai, V br, V bi, V vscale,
                                 V& out_re, V& out_im) {
  V prod_re;
  V prod_im;
  ComplexMul(d, ar, ai, br, bi, prod_re, prod_im);
  out_re = hn::Mul(prod_re, vscale);
  out_im = hn::Mul(prod_im, vscale);
}

}  // namespace HWY_NAMESPACE
}  // namespace hwymypffft
HWY_AFTER_NAMESPACE();
