// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// Which Highway targets the library is built for. Include this before any Highway
// header, in every translation unit that has to agree with the library.
#pragma once

// On ARM64 cores with 128-bit SVE2 (Neoverse N2 and V3) the SVE2_128 kernels took
// 12-14% longer than the NEON ones, so the SVE targets that dispatch could pick
// there are left out. SVE_256 stays. SVE wider than 256 bits therefore runs NEON
// too; that case has not been measured.
//
// The list is not touched, and Highway decides as usual, when
// - the build opts in with HWYMYPFFFT_ENABLE_SVE;
// - the build defines HWY_DISABLED_TARGETS itself; or
// - GCC already compiles with SVE (-march or -mcpu), because it then cannot
//   compile the NEON targets.
#if !(defined(HWYMYPFFFT_ENABLE_SVE) && HWYMYPFFFT_ENABLE_SVE) && !defined(HWY_DISABLED_TARGETS) && \
    !(defined(__ARM_FEATURE_SVE) && defined(__GNUC__) && !defined(__clang__))
#define HWY_DISABLED_TARGETS (HWY_SVE2_128 | HWY_SVE2 | HWY_SVE)
#define HWYMYPFFFT_SVE_LEFT_OUT 1
#endif
