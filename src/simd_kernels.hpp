#ifndef NCS_EXT_SIMD_KERNELS_HPP
#define NCS_EXT_SIMD_KERNELS_HPP

#include "NcsLdlFactorExport.h"
#include "platform_arch.hpp"

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_SVE
#define HWCAP_SVE (1UL << 22)
#endif
#endif
#if defined(__GNUC__) && __has_include(<arm_sve.h>)
#include <arm_sve.h>
#define NCS_HAS_ARM_SVE_HEADER 1
#endif
#endif

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ncs_ext {

struct PullSegment {
    int64_t sendRowPos;
    int32_t rowPos;
    int32_t len;
};

struct SimdKernels {
    const char* isaName;

    // Single-RHS (nRhs == 1) micro-kernels
    void (*unitLowerTrsv1)(int m, const double* panel, int lda, double* w) noexcept;
    void (*unitLowerTransTrsv1)(int m, const double* panel, int lda, double* x) noexcept;
    void (*l21GemvScatter1[4])(int m, int lda, int rBeg, int rEnd,
                               const double* panel, const double* curX,
                               const int32_t* rowIds, double* x,
                               int colHi, const int32_t* colToTop,
                               double* topBuf, int& topDirtyLo, int& topDirtyHi) noexcept;
    void (*l21GemvToBuf1)(int m, int lda, const double* panel, const double* curX, double* outBuf) noexcept;
    void (*l21TransGatherGemv1)(int m, int lda, int rBeg, int rEnd,
                                const double* panel, const int32_t* rowIds,
                                const double* x, double* uBuf, double* wOut) noexcept;

    // Multi-RHS (row-major yP: n x nRhs) micro-kernels
    void (*forwardDiagMulti)(int bj, int m, int lda, int nRhs,
                             const NcsLdlFactorData& f, const double* panel,
                             int swapBeg, int swapEnd, int p2x2Beg, int p2x2End,
                             double* curX, double* w) noexcept;
    void (*l21GemmScatterMulti[4])(int m, int lda, int rBeg, int rEnd, int nRhs,
                                   const double* panel, const double* curX,
                                   const int32_t* rowIds, double* yP,
                                   int colHi, const int32_t* colToTop,
                                   double* topBuf, int& topDirtyLo, int& topDirtyHi) noexcept;
    void (*l21GemmToBufMulti)(int m, int lda, int nRhs,
                              const double* panel, const double* curX, double* outBuf) noexcept;
    void (*l21TransGatherGemmMulti)(int m, int lda, int rBeg, int rEnd, int nRhs,
                                    const double* panel, const int32_t* rowIds,
                                    const double* yP, double* uBuf, double* wOut) noexcept;
    void (*backwardDiagMulti)(int bj, int m, int lda, int nRhs, bool applyUpdate,
                              const NcsLdlFactorData& f, const double* panel,
                              int swapBeg, int swapEnd, int p2x2Beg, int p2x2End,
                              double* curX, const double* w) noexcept;
    void (*applyPullMulti)(int pBeg, int pEnd, int nRhs,
                           const PullSegment* pullSegs, const int32_t* supRowIds,
                           const double* sendBuf, double* yP) noexcept;

    // Fused backup + AXPY for iterative refinement:
    // if (prev != nullptr) prev[i] = sol[i]; sol[i] += corr[i];
    void (*backupAndAxpy)(int64_t len, double* sol, double* prev, const double* corr) noexcept;
};

// ============================================================================
// Common Scatter Helper for Single-RHS Chunked Register-Blocked Kernels
// ============================================================================
template <int Mode>
inline void ScatterTmpChunk1(int r0, int cnt, const double* __restrict tmp,
                             const int32_t* __restrict rowIds,
                             double* __restrict x,
                             int colHi,
                             const int32_t* __restrict colToTop,
                             double* __restrict topBuf,
                             int& topDirtyLo, int& topDirtyHi) noexcept {
    if constexpr (Mode == 0) {
        for (int k = 0; k < cnt; ++k) {
            if (k + 12 < cnt) PrefetchReadT0(&x[rowIds[r0 + k + 12]]);
            x[rowIds[r0 + k]] -= tmp[k];
        }
    } else if constexpr (Mode == 1) {
        int k = 0;
        while (k < cnt && rowIds[r0 + k] < colHi) {
            x[rowIds[r0 + k]] -= tmp[k];
            ++k;
        }
        for (; k < cnt; ++k) {
            int tc = colToTop[rowIds[r0 + k]];
            if (tc < topDirtyLo) topDirtyLo = tc;
            if (tc > topDirtyHi) topDirtyHi = tc;
            topBuf[tc] += tmp[k];
        }
    } else if constexpr (Mode == 2) {
        int k = 0;
        while (k < cnt && rowIds[r0 + k] < colHi) {
            x[rowIds[r0 + k]] -= tmp[k];
            ++k;
        }
        for (; k < cnt; ++k) AtomicSubDouble(&x[rowIds[r0 + k]], tmp[k]);
    } else {
        for (int k = 0; k < cnt; ++k) AtomicSubDouble(&x[rowIds[r0 + k]], tmp[k]);
    }
}

template <int Mode>
inline bool HandleSmallML21Scatter1(int m, int lda, int rBeg, int rEnd,
                                    const double* __restrict panel,
                                    const double* __restrict curX,
                                    const int32_t* __restrict rowIds,
                                    double* __restrict x,
                                    int colHi,
                                    const int32_t* __restrict colToTop,
                                    double* __restrict topBuf,
                                    int& topDirtyLo, int& topDirtyHi) noexcept {
    if (m == 1) {
        const double x0 = curX[0];
        if (x0 == 0.0) return true;
        const double* c0 = panel;
        if constexpr (Mode == 0) {
            for (int r = rBeg; r < rEnd; ++r) x[rowIds[r]] -= c0[r] * x0;
        } else if constexpr (Mode == 1) {
            int r = rBeg;
            while (r < rEnd && rowIds[r] < colHi) { x[rowIds[r]] -= c0[r] * x0; ++r; }
            for (; r < rEnd; ++r) {
                int tc = colToTop[rowIds[r]];
                if (tc < topDirtyLo) topDirtyLo = tc;
                if (tc > topDirtyHi) topDirtyHi = tc;
                topBuf[tc] += c0[r] * x0;
            }
        } else if constexpr (Mode == 2) {
            int r = rBeg;
            while (r < rEnd && rowIds[r] < colHi) { x[rowIds[r]] -= c0[r] * x0; ++r; }
            for (; r < rEnd; ++r) AtomicSubDouble(&x[rowIds[r]], c0[r] * x0);
        } else {
            for (int r = rBeg; r < rEnd; ++r) AtomicSubDouble(&x[rowIds[r]], c0[r] * x0);
        }
        return true;
    }
    if (m == 2) {
        const double x0 = curX[0], x1 = curX[1];
        if (x0 == 0.0 && x1 == 0.0) return true;
        const double* c0 = panel;
        const double* c1 = panel + lda;
        if constexpr (Mode == 0) {
            for (int r = rBeg; r < rEnd; ++r) x[rowIds[r]] -= (c0[r] * x0 + c1[r] * x1);
        } else if constexpr (Mode == 1) {
            int r = rBeg;
            while (r < rEnd && rowIds[r] < colHi) { x[rowIds[r]] -= (c0[r] * x0 + c1[r] * x1); ++r; }
            for (; r < rEnd; ++r) {
                int tc = colToTop[rowIds[r]];
                if (tc < topDirtyLo) topDirtyLo = tc;
                if (tc > topDirtyHi) topDirtyHi = tc;
                topBuf[tc] += (c0[r] * x0 + c1[r] * x1);
            }
        } else if constexpr (Mode == 2) {
            int r = rBeg;
            while (r < rEnd && rowIds[r] < colHi) { x[rowIds[r]] -= (c0[r] * x0 + c1[r] * x1); ++r; }
            for (; r < rEnd; ++r) AtomicSubDouble(&x[rowIds[r]], c0[r] * x0 + c1[r] * x1);
        } else {
            for (int r = rBeg; r < rEnd; ++r) AtomicSubDouble(&x[rowIds[r]], c0[r] * x0 + c1[r] * x1);
        }
        return true;
    }
    return false;
}

// ============================================================================
// 1. Universal Register-Blocked Scalar Backend (All Architectures)
// ============================================================================
namespace k_scalar {

inline void UnitLowerTrsv1(int m, const double* __restrict panel, int lda, double* __restrict w) noexcept {
    int col = 0;
    for (; col + 4 <= m; col += 4) {
        const double* c0 = panel + (size_t)(col + 0) * lda;
        const double* c1 = panel + (size_t)(col + 1) * lda;
        const double* c2 = panel + (size_t)(col + 2) * lda;
        const double* c3 = panel + (size_t)(col + 3) * lda;

        double w0 = w[col + 0];
        double w1 = w[col + 1] - c0[col + 1] * w0;
        double w2 = w[col + 2] - c0[col + 2] * w0 - c1[col + 2] * w1;
        double w3 = w[col + 3] - c0[col + 3] * w0 - c1[col + 3] * w1 - c2[col + 3] * w2;
        w[col + 1] = w1;
        w[col + 2] = w2;
        w[col + 3] = w3;

        for (int row = col + 4; row < m; ++row) {
            w[row] -= (c0[row] * w0 + c1[row] * w1 + c2[row] * w2 + c3[row] * w3);
        }
    }
    for (; col < m; ++col) {
        const double wc = w[col];
        if (wc == 0.0) continue;
        const double* c0 = panel + (size_t)col * lda;
        for (int row = col + 1; row < m; ++row) w[row] -= c0[row] * wc;
    }
}

inline void UnitLowerTransTrsv1(int m, const double* __restrict panel, int lda, double* __restrict x) noexcept {
    int col = m - 1;
    for (; col >= 3; col -= 4) {
        const int c3i = col, c2i = col - 1, c1i = col - 2, c0i = col - 3;
        const double* c0 = panel + (size_t)c0i * lda;
        const double* c1 = panel + (size_t)c1i * lda;
        const double* c2 = panel + (size_t)c2i * lda;
        const double* c3 = panel + (size_t)c3i * lda;

        double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
        for (int row = c3i + 1; row < m; ++row) {
            const double xr = x[row];
            d0 += c0[row] * xr;
            d1 += c1[row] * xr;
            d2 += c2[row] * xr;
            d3 += c3[row] * xr;
        }
        double x3 = x[c3i] - d3; x[c3i] = x3;
        double x2 = x[c2i] - d2 - c2[c3i] * x3; x[c2i] = x2;
        double x1 = x[c1i] - d1 - c1[c3i] * x3 - c1[c2i] * x2; x[c1i] = x1;
        double x0 = x[c0i] - d0 - c0[c3i] * x3 - c0[c2i] * x2 - c0[c1i] * x1; x[c0i] = x0;
    }
    for (; col >= 0; --col) {
        const double* c0 = panel + (size_t)col * lda;
        double d0 = 0.0;
        for (int row = col + 1; row < m; ++row) d0 += c0[row] * x[row];
        x[col] -= d0;
    }
}

template <int Mode>
void L21GemvScatter1(int m, int lda, int rBeg, int rEnd,
                     const double* __restrict panel, const double* __restrict curX,
                     const int32_t* __restrict rowIds, double* __restrict x,
                     int colHi, const int32_t* __restrict colToTop,
                     double* __restrict topBuf, int& topDirtyLo, int& topDirtyHi) noexcept {
    if (rBeg >= rEnd) return;
    if (HandleSmallML21Scatter1<Mode>(m, lda, rBeg, rEnd, panel, curX, rowIds, x, colHi, colToTop, topBuf, topDirtyLo, topDirtyHi)) {
        return;
    }
    alignas(64) double tmp[32];
    int r0 = rBeg;
    for (; r0 + 32 <= rEnd; r0 += 32) {
        std::memset(tmp, 0, sizeof(tmp));
        int col = 0;
        for (; col + 4 <= m; col += 4) {
            const double x0 = curX[col + 0], x1 = curX[col + 1], x2 = curX[col + 2], x3 = curX[col + 3];
            const double* p0 = panel + (size_t)col * lda + r0;
            const double* p1 = p0 + lda, *p2 = p1 + lda, *p3 = p2 + lda;
            for (int k = 0; k < 32; ++k) {
                tmp[k] += p0[k] * x0 + p1[k] * x1 + p2[k] * x2 + p3[k] * x3;
            }
        }
        for (; col < m; ++col) {
            const double x0 = curX[col];
            const double* p0 = panel + (size_t)col * lda + r0;
            for (int k = 0; k < 32; ++k) tmp[k] += p0[k] * x0;
        }
        ScatterTmpChunk1<Mode>(r0, 32, tmp, rowIds, x, colHi, colToTop, topBuf, topDirtyLo, topDirtyHi);
    }
    if (r0 < rEnd) {
        const int rem = rEnd - r0;
        std::memset(tmp, 0, (size_t)rem * sizeof(double));
        for (int col = 0; col < m; ++col) {
            const double x0 = curX[col];
            const double* p0 = panel + (size_t)col * lda + r0;
            for (int k = 0; k < rem; ++k) tmp[k] += p0[k] * x0;
        }
        ScatterTmpChunk1<Mode>(r0, rem, tmp, rowIds, x, colHi, colToTop, topBuf, topDirtyLo, topDirtyHi);
    }
}

inline void L21GemvToBuf1(int m, int lda, const double* __restrict panel,
                          const double* __restrict curX, double* __restrict outBuf) noexcept {
    const int cnt = lda - m;
    if (cnt <= 0) return;
    std::memset(outBuf, 0, (size_t)cnt * sizeof(double));
    int col = 0;
    for (; col + 4 <= m; col += 4) {
        const double x0 = curX[col + 0], x1 = curX[col + 1], x2 = curX[col + 2], x3 = curX[col + 3];
        const double* p0 = panel + (size_t)(col + 0) * lda + m;
        const double* p1 = p0 + lda, *p2 = p1 + lda, *p3 = p2 + lda;
        for (int k = 0; k < cnt; ++k) outBuf[k] += p0[k] * x0 + p1[k] * x1 + p2[k] * x2 + p3[k] * x3;
    }
    for (; col < m; ++col) {
        const double x0 = curX[col];
        const double* p0 = panel + (size_t)col * lda + m;
        for (int k = 0; k < cnt; ++k) outBuf[k] += p0[k] * x0;
    }
}

inline void L21TransGatherGemv1(int m, int lda, int rBeg, int rEnd,
                                const double* __restrict panel, const int32_t* __restrict rowIds,
                                const double* __restrict x, double* __restrict uBuf, double* __restrict wOut) noexcept {
    const int cnt = rEnd - rBeg;
    if (cnt <= 0) {
        std::memset(wOut, 0, (size_t)m * sizeof(double));
        return;
    }
    if (m == 1) {
        const double* c0 = panel + rBeg;
        double s0 = 0.0;
        for (int k = 0; k < cnt; ++k) s0 += c0[k] * x[rowIds[rBeg + k]];
        wOut[0] = s0;
        return;
    }
    for (int k = 0; k < cnt; ++k) {
        if (k + 16 < cnt) PrefetchReadT0(&x[rowIds[rBeg + k + 16]]);
        uBuf[k] = x[rowIds[rBeg + k]];
    }
    int col = 0;
    for (; col + 4 <= m; col += 4) {
        const double* c0 = panel + (size_t)(col + 0) * lda + rBeg;
        const double* c1 = c0 + lda, *c2 = c1 + lda, *c3 = c2 + lda;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int k = 0; k < cnt; ++k) {
            const double uk = uBuf[k];
            s0 += c0[k] * uk; s1 += c1[k] * uk; s2 += c2[k] * uk; s3 += c3[k] * uk;
        }
        wOut[col + 0] = s0; wOut[col + 1] = s1; wOut[col + 2] = s2; wOut[col + 3] = s3;
    }
    for (; col < m; ++col) {
        const double* c0 = panel + (size_t)col * lda + rBeg;
        double s0 = 0.0;
        for (int k = 0; k < cnt; ++k) s0 += c0[k] * uBuf[k];
        wOut[col] = s0;
    }
}

inline void ForwardDiagMulti(int bj, int m, int lda, int nRhs,
                             const NcsLdlFactorData& f, const double* __restrict panel,
                             int swapBeg, int swapEnd, int p2x2Beg, int p2x2End,
                             double* __restrict curX, double* __restrict w) noexcept {
    for (int s = swapBeg; s < swapEnd; ++s) {
        double* r1 = curX + (size_t)f.swaps[2 * s] * nRhs;
        double* r2 = curX + (size_t)f.swaps[2 * s + 1] * nRhs;
        for (int c = 0; c < nRhs; ++c) std::swap(r1[c], r2[c]);
    }
    std::memcpy(w, curX, (size_t)m * nRhs * sizeof(double));
    for (int col = 0; col < m; ++col) {
        const double* lCol = panel + (size_t)col * lda;
        const double* wCol = w + (size_t)col * nRhs;
        for (int row = col + 1; row < m; ++row) {
            const double lij = lCol[row];
            if (lij == 0.0) continue;
            double* wRow = w + (size_t)row * nRhs;
            for (int c = 0; c < nRhs; ++c) wRow[c] -= lij * wCol[c];
        }
    }
    for (int i = 0; i < m; ++i) {
        const double di = f.diagInv[bj + i];
        double* xi = curX + (size_t)i * nRhs;
        const double* wi = w + (size_t)i * nRhs;
        for (int c = 0; c < nRhs; ++c) xi[c] = di * wi[c];
    }
    for (int k = p2x2Beg; k < p2x2End; ++k) {
        const int j2 = f.row2x2[k] - bj;
        const double q = f.q2x2[k];
        double* x0 = curX + (size_t)j2 * nRhs;
        double* x1 = curX + (size_t)(j2 + 1) * nRhs;
        const double* w0 = w + (size_t)j2 * nRhs;
        const double* w1 = w + (size_t)(j2 + 1) * nRhs;
        for (int c = 0; c < nRhs; ++c) {
            x0[c] += q * w1[c];
            x1[c] += q * w0[c];
        }
    }
}

template <int Mode>
void L21GemmScatterMulti(int m, int lda, int rBeg, int rEnd, int nRhs,
                         const double* __restrict panel, const double* __restrict curX,
                         const int32_t* __restrict rowIds, double* __restrict yP,
                         int colHi, const int32_t* __restrict colToTop,
                         double* __restrict topBuf, int& topDirtyLo, int& topDirtyHi) noexcept {
    if (rBeg >= rEnd) return;
    for (int c0 = 0; c0 < nRhs; c0 += 8) {
        const int cRem = std::min(8, nRhs - c0);
        for (int r0 = rBeg; r0 < rEnd; ++r0) {
            double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int col = 0; col < m; ++col) {
                const double lv = panel[(size_t)col * lda + r0];
                const double* xv = curX + (size_t)col * nRhs + c0;
                for (int c = 0; c < cRem; ++c) acc[c] += lv * xv[c];
            }
            const int row = rowIds[r0];
            if constexpr (Mode == 0) {
                double* dst = yP + (size_t)row * nRhs + c0;
                for (int c = 0; c < cRem; ++c) dst[c] -= acc[c];
            } else if constexpr (Mode == 1) {
                if (row < colHi) {
                    double* dst = yP + (size_t)row * nRhs + c0;
                    for (int c = 0; c < cRem; ++c) dst[c] -= acc[c];
                } else {
                    int tc = colToTop[row];
                    if (tc < topDirtyLo) topDirtyLo = tc;
                    if (tc > topDirtyHi) topDirtyHi = tc;
                    double* dst = topBuf + (size_t)tc * nRhs + c0;
                    for (int c = 0; c < cRem; ++c) dst[c] += acc[c];
                }
            } else if constexpr (Mode == 2) {
                double* dst = yP + (size_t)row * nRhs + c0;
                if (row < colHi) {
                    for (int c = 0; c < cRem; ++c) dst[c] -= acc[c];
                } else {
                    for (int c = 0; c < cRem; ++c) AtomicSubDouble(dst + c, acc[c]);
                }
            } else {
                double* dst = yP + (size_t)row * nRhs + c0;
                for (int c = 0; c < cRem; ++c) AtomicSubDouble(dst + c, acc[c]);
            }
        }
    }
}

inline void L21GemmToBufMulti(int m, int lda, int nRhs,
                              const double* __restrict panel, const double* __restrict curX,
                              double* __restrict outBuf) noexcept {
    if (lda <= m) return;
    std::memset(outBuf, 0, (size_t)(lda - m) * nRhs * sizeof(double));
    for (int col = 0; col < m; ++col) {
        const double* xv = curX + (size_t)col * nRhs;
        const double* p = panel + (size_t)col * lda + m;
        for (int r = 0; r < lda - m; ++r) {
            const double lv = p[r];
            double* dst = outBuf + (size_t)r * nRhs;
            for (int c = 0; c < nRhs; ++c) dst[c] += lv * xv[c];
        }
    }
}

inline void L21TransGatherGemmMulti(int m, int lda, int rBeg, int rEnd, int nRhs,
                                    const double* __restrict panel, const int32_t* __restrict rowIds,
                                    const double* __restrict yP, double* __restrict uBuf,
                                    double* __restrict wOut) noexcept {
    const int cnt = rEnd - rBeg;
    std::memset(wOut, 0, (size_t)m * nRhs * sizeof(double));
    if (cnt <= 0) return;
    for (int k = 0; k < cnt; ++k) {
        if (k + 12 < cnt) PrefetchReadT0(yP + (size_t)rowIds[rBeg + k + 12] * nRhs);
        std::memcpy(uBuf + (size_t)k * nRhs, yP + (size_t)rowIds[rBeg + k] * nRhs, (size_t)nRhs * sizeof(double));
    }
    for (int col = 0; col < m; ++col) {
        const double* lCol = panel + (size_t)col * lda + rBeg;
        double* wRow = wOut + (size_t)col * nRhs;
        for (int k = 0; k < cnt; ++k) {
            const double lv = lCol[k];
            const double* uk = uBuf + (size_t)k * nRhs;
            for (int c = 0; c < nRhs; ++c) wRow[c] += lv * uk[c];
        }
    }
}

inline void BackwardDiagMulti(int bj, int m, int lda, int nRhs, bool applyUpdate,
                              const NcsLdlFactorData& f, const double* __restrict panel,
                              int swapBeg, int swapEnd, int p2x2Beg, int p2x2End,
                              double* __restrict curX, const double* __restrict w) noexcept {
    if (applyUpdate) {
        for (int i = 0; i < m; ++i) {
            const double di = f.diagInv[bj + i];
            double* xi = curX + (size_t)i * nRhs;
            const double* wi = w + (size_t)i * nRhs;
            for (int c = 0; c < nRhs; ++c) xi[c] -= di * wi[c];
        }
        for (int k = p2x2Beg; k < p2x2End; ++k) {
            const int j2 = f.row2x2[k] - bj;
            const double q = f.q2x2[k];
            double* x0 = curX + (size_t)j2 * nRhs;
            double* x1 = curX + (size_t)(j2 + 1) * nRhs;
            const double* w0 = w + (size_t)j2 * nRhs;
            const double* w1 = w + (size_t)(j2 + 1) * nRhs;
            for (int c = 0; c < nRhs; ++c) {
                x0[c] -= q * w1[c];
                x1[c] -= q * w0[c];
            }
        }
    }
    for (int col = m - 1; col >= 0; --col) {
        const double* lCol = panel + (size_t)col * lda;
        double* xCol = curX + (size_t)col * nRhs;
        for (int row = col + 1; row < m; ++row) {
            const double lij = lCol[row];
            if (lij == 0.0) continue;
            const double* xRow = curX + (size_t)row * nRhs;
            for (int c = 0; c < nRhs; ++c) xCol[c] -= lij * xRow[c];
        }
    }
    for (int s = swapEnd - 1; s >= swapBeg; --s) {
        double* r1 = curX + (size_t)f.swaps[2 * s] * nRhs;
        double* r2 = curX + (size_t)f.swaps[2 * s + 1] * nRhs;
        for (int c = 0; c < nRhs; ++c) std::swap(r1[c], r2[c]);
    }
}

inline void ApplyPullMulti(int pBeg, int pEnd, int nRhs,
                           const PullSegment* __restrict pullSegs,
                           const int32_t* __restrict supRowIds,
                           const double* __restrict sendBuf,
                           double* __restrict yP) noexcept {
    for (int p = pBeg; p < pEnd; ++p) {
        const PullSegment& seg = pullSegs[p];
        const double* __restrict sBase = sendBuf + (size_t)seg.sendRowPos * nRhs;
        const int32_t* __restrict rPtr = supRowIds + seg.rowPos;
        const int len = seg.len;
        for (int k = 0; k < len; ++k) {
            double* __restrict dst = yP + (size_t)rPtr[k] * nRhs;
            const double* __restrict src = sBase + (size_t)k * nRhs;
            for (int c = 0; c < nRhs; ++c) dst[c] -= src[c];
        }
    }
}

inline void BackupAndAxpy(int64_t len, double* __restrict sol,
                          double* __restrict prev, const double* __restrict corr) noexcept {
    if (prev) {
        for (int64_t i = 0; i < len; ++i) {
            const double s = sol[i];
            prev[i] = s;
            sol[i] = s + corr[i];
        }
    } else {
        for (int64_t i = 0; i < len; ++i) sol[i] += corr[i];
    }
}

inline SimdKernels MakeTable() noexcept {
    return SimdKernels{
        "scalar-blocked",
        UnitLowerTrsv1,
        UnitLowerTransTrsv1,
        {L21GemvScatter1<0>, L21GemvScatter1<1>, L21GemvScatter1<2>, L21GemvScatter1<3>},
        L21GemvToBuf1,
        L21TransGatherGemv1,
        ForwardDiagMulti,
        {L21GemmScatterMulti<0>, L21GemmScatterMulti<1>, L21GemmScatterMulti<2>, L21GemmScatterMulti<3>},
        L21GemmToBufMulti,
        L21TransGatherGemmMulti,
        BackwardDiagMulti,
        ApplyPullMulti,
        BackupAndAxpy
    };
}

} // namespace k_scalar

#if defined(__x86_64__) || defined(_M_X64)
// ============================================================================
// 2. x86_64 AVX2 + FMA Backend (Intel Haswell..SapphireRapids / AMD Zen1..Zen5)
// ============================================================================
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx2,fma")
#endif
namespace k_avx2 {

inline double Hsum256(__m256d v) noexcept {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}

inline void UnitLowerTrsv1(int m, const double* __restrict panel, int lda, double* __restrict w) noexcept {
    int col = 0;
    for (; col + 4 <= m; col += 4) {
        const double* c0 = panel + (size_t)(col + 0) * lda;
        const double* c1 = panel + (size_t)(col + 1) * lda;
        const double* c2 = panel + (size_t)(col + 2) * lda;
        const double* c3 = panel + (size_t)(col + 3) * lda;

        double w0 = w[col + 0];
        double w1 = w[col + 1] - c0[col + 1] * w0;
        double w2 = w[col + 2] - c0[col + 2] * w0 - c1[col + 2] * w1;
        double w3 = w[col + 3] - c0[col + 3] * w0 - c1[col + 3] * w1 - c2[col + 3] * w2;
        w[col + 1] = w1;
        w[col + 2] = w2;
        w[col + 3] = w3;

        __m256d vw0 = _mm256_set1_pd(w0);
        __m256d vw1 = _mm256_set1_pd(w1);
        __m256d vw2 = _mm256_set1_pd(w2);
        __m256d vw3 = _mm256_set1_pd(w3);

        int row = col + 4;
        for (; row + 4 <= m; row += 4) {
            __m256d vw = _mm256_loadu_pd(w + row);
            vw = _mm256_fnmadd_pd(_mm256_loadu_pd(c0 + row), vw0, vw);
            vw = _mm256_fnmadd_pd(_mm256_loadu_pd(c1 + row), vw1, vw);
            vw = _mm256_fnmadd_pd(_mm256_loadu_pd(c2 + row), vw2, vw);
            vw = _mm256_fnmadd_pd(_mm256_loadu_pd(c3 + row), vw3, vw);
            _mm256_storeu_pd(w + row, vw);
        }
        for (; row < m; ++row) {
            w[row] -= (c0[row] * w0 + c1[row] * w1 + c2[row] * w2 + c3[row] * w3);
        }
    }
    for (; col < m; ++col) {
        const double wc = w[col];
        if (wc == 0.0) continue;
        const double* c0 = panel + (size_t)col * lda;
        __m256d vwc = _mm256_set1_pd(wc);
        int row = col + 1;
        for (; row + 4 <= m; row += 4) {
            __m256d vw = _mm256_loadu_pd(w + row);
            vw = _mm256_fnmadd_pd(_mm256_loadu_pd(c0 + row), vwc, vw);
            _mm256_storeu_pd(w + row, vw);
        }
        for (; row < m; ++row) w[row] -= c0[row] * wc;
    }
}

inline void UnitLowerTransTrsv1(int m, const double* __restrict panel, int lda, double* __restrict x) noexcept {
    int col = m - 1;
    for (; col >= 3; col -= 4) {
        const int c3i = col, c2i = col - 1, c1i = col - 2, c0i = col - 3;
        const double* c0 = panel + (size_t)c0i * lda;
        const double* c1 = panel + (size_t)c1i * lda;
        const double* c2 = panel + (size_t)c2i * lda;
        const double* c3 = panel + (size_t)c3i * lda;

        __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
        __m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
        int row = c3i + 1;
        for (; row + 4 <= m; row += 4) {
            __m256d vx = _mm256_loadu_pd(x + row);
            s0 = _mm256_fmadd_pd(_mm256_loadu_pd(c0 + row), vx, s0);
            s1 = _mm256_fmadd_pd(_mm256_loadu_pd(c1 + row), vx, s1);
            s2 = _mm256_fmadd_pd(_mm256_loadu_pd(c2 + row), vx, s2);
            s3 = _mm256_fmadd_pd(_mm256_loadu_pd(c3 + row), vx, s3);
        }
        double d0 = Hsum256(s0), d1 = Hsum256(s1), d2 = Hsum256(s2), d3 = Hsum256(s3);
        for (; row < m; ++row) {
            const double xr = x[row];
            d0 += c0[row] * xr; d1 += c1[row] * xr; d2 += c2[row] * xr; d3 += c3[row] * xr;
        }
        double x3 = x[c3i] - d3; x[c3i] = x3;
        double x2 = x[c2i] - d2 - c2[c3i] * x3; x[c2i] = x2;
        double x1 = x[c1i] - d1 - c1[c3i] * x3 - c1[c2i] * x2; x[c1i] = x1;
        double x0 = x[c0i] - d0 - c0[c3i] * x3 - c0[c2i] * x2 - c0[c1i] * x1; x[c0i] = x0;
    }
    for (; col >= 0; --col) {
        const double* c0 = panel + (size_t)col * lda;
        __m256d s0 = _mm256_setzero_pd();
        int row = col + 1;
        for (; row + 4 <= m; row += 4) {
            s0 = _mm256_fmadd_pd(_mm256_loadu_pd(c0 + row), _mm256_loadu_pd(x + row), s0);
        }
        double d0 = Hsum256(s0);
        for (; row < m; ++row) d0 += c0[row] * x[row];
        x[col] -= d0;
    }
}

template <int Mode>
void L21GemvScatter1(int m, int lda, int rBeg, int rEnd,
                     const double* __restrict panel, const double* __restrict curX,
                     const int32_t* __restrict rowIds, double* __restrict x,
                     int colHi, const int32_t* __restrict colToTop,
                     double* __restrict topBuf, int& topDirtyLo, int& topDirtyHi) noexcept {
    if (rBeg >= rEnd) return;
    if (HandleSmallML21Scatter1<Mode>(m, lda, rBeg, rEnd, panel, curX, rowIds, x, colHi, colToTop, topBuf, topDirtyLo, topDirtyHi)) {
        return;
    }
    alignas(64) double tmp[32];
    int r0 = rBeg;
    // L1-resident 256-row strip with 4-col outer sweep: eliminates L1 dTLB thrashing on wide dense panels
    if (m >= 16 && (rEnd - r0) >= 256) {
        alignas(64) double tmp256[256];
        for (; r0 + 256 <= rEnd; r0 += 256) {
            int col = 0;
            for (; col + 4 <= m; col += 4) {
                __m256d vx0 = _mm256_set1_pd(curX[col + 0]), vx1 = _mm256_set1_pd(curX[col + 1]);
                __m256d vx2 = _mm256_set1_pd(curX[col + 2]), vx3 = _mm256_set1_pd(curX[col + 3]);
                const double* p0 = panel + (size_t)col * lda + r0;
                const double* p1 = p0 + lda, *p2 = p1 + lda, *p3 = p2 + lda;
                if (col == 0) {
                    for (int rr = 0; rr < 256; rr += 32) {
                        __m256d a0 = _mm256_mul_pd(_mm256_loadu_pd(p0 + rr +  0), vx0);
                        __m256d a1 = _mm256_mul_pd(_mm256_loadu_pd(p0 + rr +  4), vx0);
                        __m256d a2 = _mm256_mul_pd(_mm256_loadu_pd(p0 + rr +  8), vx0);
                        __m256d a3 = _mm256_mul_pd(_mm256_loadu_pd(p0 + rr + 12), vx0);
                        __m256d a4 = _mm256_mul_pd(_mm256_loadu_pd(p0 + rr + 16), vx0);
                        __m256d a5 = _mm256_mul_pd(_mm256_loadu_pd(p0 + rr + 20), vx0);
                        __m256d a6 = _mm256_mul_pd(_mm256_loadu_pd(p0 + rr + 24), vx0);
                        __m256d a7 = _mm256_mul_pd(_mm256_loadu_pd(p0 + rr + 28), vx0);

                        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + rr +  0), vx1, a0);
                        a1 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + rr +  4), vx1, a1);
                        a2 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + rr +  8), vx1, a2);
                        a3 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + rr + 12), vx1, a3);
                        a4 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + rr + 16), vx1, a4);
                        a5 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + rr + 20), vx1, a5);
                        a6 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + rr + 24), vx1, a6);
                        a7 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + rr + 28), vx1, a7);

                        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + rr +  0), vx2, a0);
                        a1 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + rr +  4), vx2, a1);
                        a2 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + rr +  8), vx2, a2);
                        a3 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + rr + 12), vx2, a3);
                        a4 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + rr + 16), vx2, a4);
                        a5 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + rr + 20), vx2, a5);
                        a6 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + rr + 24), vx2, a6);
                        a7 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + rr + 28), vx2, a7);

                        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + rr +  0), vx3, a0);
                        a1 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + rr +  4), vx3, a1);
                        a2 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + rr +  8), vx3, a2);
                        a3 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + rr + 12), vx3, a3);
                        a4 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + rr + 16), vx3, a4);
                        a5 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + rr + 20), vx3, a5);
                        a6 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + rr + 24), vx3, a6);
                        a7 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + rr + 28), vx3, a7);

                        _mm256_store_pd(tmp256 + rr +  0, a0); _mm256_store_pd(tmp256 + rr +  4, a1);
                        _mm256_store_pd(tmp256 + rr +  8, a2); _mm256_store_pd(tmp256 + rr + 12, a3);
                        _mm256_store_pd(tmp256 + rr + 16, a4); _mm256_store_pd(tmp256 + rr + 20, a5);
                        _mm256_store_pd(tmp256 + rr + 24, a6); _mm256_store_pd(tmp256 + rr + 28, a7);
                    }
                } else {
                    for (int rr = 0; rr < 256; rr += 32) {
                        __m256d a0 = _mm256_load_pd(tmp256 + rr +  0), a1 = _mm256_load_pd(tmp256 + rr +  4);
                        __m256d a2 = _mm256_load_pd(tmp256 + rr +  8), a3 = _mm256_load_pd(tmp256 + rr + 12);
                        __m256d a4 = _mm256_load_pd(tmp256 + rr + 16), a5 = _mm256_load_pd(tmp256 + rr + 20);
                        __m256d a6 = _mm256_load_pd(tmp256 + rr + 24), a7 = _mm256_load_pd(tmp256 + rr + 28);

                        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + rr +  0), vx0, a0);
                        a1 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + rr +  4), vx0, a1);
                        a2 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + rr +  8), vx0, a2);
                        a3 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + rr + 12), vx0, a3);
                        a4 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + rr + 16), vx0, a4);
                        a5 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + rr + 20), vx0, a5);
                        a6 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + rr + 24), vx0, a6);
                        a7 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + rr + 28), vx0, a7);

                        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + rr +  0), vx1, a0);
                        a1 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + rr +  4), vx1, a1);
                        a2 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + rr +  8), vx1, a2);
                        a3 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + rr + 12), vx1, a3);
                        a4 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + rr + 16), vx1, a4);
                        a5 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + rr + 20), vx1, a5);
                        a6 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + rr + 24), vx1, a6);
                        a7 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + rr + 28), vx1, a7);

                        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + rr +  0), vx2, a0);
                        a1 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + rr +  4), vx2, a1);
                        a2 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + rr +  8), vx2, a2);
                        a3 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + rr + 12), vx2, a3);
                        a4 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + rr + 16), vx2, a4);
                        a5 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + rr + 20), vx2, a5);
                        a6 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + rr + 24), vx2, a6);
                        a7 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + rr + 28), vx2, a7);

                        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + rr +  0), vx3, a0);
                        a1 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + rr +  4), vx3, a1);
                        a2 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + rr +  8), vx3, a2);
                        a3 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + rr + 12), vx3, a3);
                        a4 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + rr + 16), vx3, a4);
                        a5 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + rr + 20), vx3, a5);
                        a6 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + rr + 24), vx3, a6);
                        a7 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + rr + 28), vx3, a7);

                        _mm256_store_pd(tmp256 + rr +  0, a0); _mm256_store_pd(tmp256 + rr +  4, a1);
                        _mm256_store_pd(tmp256 + rr +  8, a2); _mm256_store_pd(tmp256 + rr + 12, a3);
                        _mm256_store_pd(tmp256 + rr + 16, a4); _mm256_store_pd(tmp256 + rr + 20, a5);
                        _mm256_store_pd(tmp256 + rr + 24, a6); _mm256_store_pd(tmp256 + rr + 28, a7);
                    }
                }
            }
            for (; col < m; ++col) {
                __m256d vx0 = _mm256_set1_pd(curX[col]);
                const double* p0 = panel + (size_t)col * lda + r0;
                for (int rr = 0; rr < 256; rr += 32) {
                    _mm256_store_pd(tmp256 + rr +  0, _mm256_fmadd_pd(_mm256_loadu_pd(p0 + rr +  0), vx0, _mm256_load_pd(tmp256 + rr +  0)));
                    _mm256_store_pd(tmp256 + rr +  4, _mm256_fmadd_pd(_mm256_loadu_pd(p0 + rr +  4), vx0, _mm256_load_pd(tmp256 + rr +  4)));
                    _mm256_store_pd(tmp256 + rr +  8, _mm256_fmadd_pd(_mm256_loadu_pd(p0 + rr +  8), vx0, _mm256_load_pd(tmp256 + rr +  8)));
                    _mm256_store_pd(tmp256 + rr + 12, _mm256_fmadd_pd(_mm256_loadu_pd(p0 + rr + 12), vx0, _mm256_load_pd(tmp256 + rr + 12)));
                    _mm256_store_pd(tmp256 + rr + 16, _mm256_fmadd_pd(_mm256_loadu_pd(p0 + rr + 16), vx0, _mm256_load_pd(tmp256 + rr + 16)));
                    _mm256_store_pd(tmp256 + rr + 20, _mm256_fmadd_pd(_mm256_loadu_pd(p0 + rr + 20), vx0, _mm256_load_pd(tmp256 + rr + 20)));
                    _mm256_store_pd(tmp256 + rr + 24, _mm256_fmadd_pd(_mm256_loadu_pd(p0 + rr + 24), vx0, _mm256_load_pd(tmp256 + rr + 24)));
                    _mm256_store_pd(tmp256 + rr + 28, _mm256_fmadd_pd(_mm256_loadu_pd(p0 + rr + 28), vx0, _mm256_load_pd(tmp256 + rr + 28)));
                }
            }
            ScatterTmpChunk1<Mode>(r0, 256, tmp256, rowIds, x, colHi, colToTop, topBuf, topDirtyLo, topDirtyHi);
        }
    }
    // 32-row x 4-column register-blocked AVX2 kernel (8 accumulators + 4 broadcasts = 12 of 16 YMM regs)
    for (; r0 + 32 <= rEnd; r0 += 32) {
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
        __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
        __m256d a4 = _mm256_setzero_pd(), a5 = _mm256_setzero_pd();
        __m256d a6 = _mm256_setzero_pd(), a7 = _mm256_setzero_pd();

        int col = 0;
        for (; col + 4 <= m; col += 4) {
            __m256d vx0 = _mm256_set1_pd(curX[col + 0]);
            __m256d vx1 = _mm256_set1_pd(curX[col + 1]);
            __m256d vx2 = _mm256_set1_pd(curX[col + 2]);
            __m256d vx3 = _mm256_set1_pd(curX[col + 3]);
            const double* p0 = panel + (size_t)col * lda + r0;
            const double* p1 = p0 + lda, *p2 = p1 + lda, *p3 = p2 + lda;

            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 +  0), vx0, a0);
            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 +  4), vx0, a1);
            a2 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 +  8), vx0, a2);
            a3 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 12), vx0, a3);
            a4 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 16), vx0, a4);
            a5 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 20), vx0, a5);
            a6 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 24), vx0, a6);
            a7 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 28), vx0, a7);

            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 +  0), vx1, a0);
            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 +  4), vx1, a1);
            a2 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 +  8), vx1, a2);
            a3 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + 12), vx1, a3);
            a4 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + 16), vx1, a4);
            a5 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + 20), vx1, a5);
            a6 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + 24), vx1, a6);
            a7 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + 28), vx1, a7);

            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 +  0), vx2, a0);
            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 +  4), vx2, a1);
            a2 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 +  8), vx2, a2);
            a3 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + 12), vx2, a3);
            a4 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + 16), vx2, a4);
            a5 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + 20), vx2, a5);
            a6 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + 24), vx2, a6);
            a7 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + 28), vx2, a7);

            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 +  0), vx3, a0);
            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 +  4), vx3, a1);
            a2 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 +  8), vx3, a2);
            a3 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + 12), vx3, a3);
            a4 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + 16), vx3, a4);
            a5 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + 20), vx3, a5);
            a6 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + 24), vx3, a6);
            a7 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + 28), vx3, a7);
        }
        for (; col < m; ++col) {
            __m256d vx0 = _mm256_set1_pd(curX[col]);
            const double* p0 = panel + (size_t)col * lda + r0;
            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 +  0), vx0, a0);
            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 +  4), vx0, a1);
            a2 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 +  8), vx0, a2);
            a3 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 12), vx0, a3);
            a4 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 16), vx0, a4);
            a5 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 20), vx0, a5);
            a6 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 24), vx0, a6);
            a7 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 28), vx0, a7);
        }
        _mm256_store_pd(tmp +  0, a0); _mm256_store_pd(tmp +  4, a1);
        _mm256_store_pd(tmp +  8, a2); _mm256_store_pd(tmp + 12, a3);
        _mm256_store_pd(tmp + 16, a4); _mm256_store_pd(tmp + 20, a5);
        _mm256_store_pd(tmp + 24, a6); _mm256_store_pd(tmp + 28, a7);
        ScatterTmpChunk1<Mode>(r0, 32, tmp, rowIds, x, colHi, colToTop, topBuf, topDirtyLo, topDirtyHi);
    }
    for (; r0 + 8 <= rEnd; r0 += 8) {
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
        int col = 0;
        for (; col + 2 <= m; col += 2) {
            __m256d vx0 = _mm256_set1_pd(curX[col]), vx1 = _mm256_set1_pd(curX[col + 1]);
            const double* p0 = panel + (size_t)col * lda + r0;
            const double* p1 = p0 + lda;
            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 0), vx0, a0);
            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 4), vx0, a1);
            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + 0), vx1, a0);
            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + 4), vx1, a1);
        }
        for (; col < m; ++col) {
            __m256d vx0 = _mm256_set1_pd(curX[col]);
            const double* p0 = panel + (size_t)col * lda + r0;
            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 0), vx0, a0);
            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 4), vx0, a1);
        }
        _mm256_store_pd(tmp + 0, a0);
        _mm256_store_pd(tmp + 4, a1);
        ScatterTmpChunk1<Mode>(r0, 8, tmp, rowIds, x, colHi, colToTop, topBuf, topDirtyLo, topDirtyHi);
    }
    if (r0 < rEnd) {
        const int rem = rEnd - r0;
        for (int k = 0; k < rem; ++k) tmp[k] = 0.0;
        for (int col = 0; col < m; ++col) {
            const double vx = curX[col];
            const double* p0 = panel + (size_t)col * lda + r0;
            for (int k = 0; k < rem; ++k) tmp[k] += p0[k] * vx;
        }
        ScatterTmpChunk1<Mode>(r0, rem, tmp, rowIds, x, colHi, colToTop, topBuf, topDirtyLo, topDirtyHi);
    }
}

inline void L21GemvToBuf1(int m, int lda, const double* __restrict panel,
                          const double* __restrict curX, double* __restrict outBuf) noexcept {
    const int cnt = lda - m;
    if (cnt <= 0) return;
    int r0 = m;
    for (; r0 + 32 <= lda; r0 += 32) {
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
        __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
        __m256d a4 = _mm256_setzero_pd(), a5 = _mm256_setzero_pd();
        __m256d a6 = _mm256_setzero_pd(), a7 = _mm256_setzero_pd();
        int col = 0;
        for (; col + 4 <= m; col += 4) {
            __m256d vx0 = _mm256_set1_pd(curX[col + 0]), vx1 = _mm256_set1_pd(curX[col + 1]);
            __m256d vx2 = _mm256_set1_pd(curX[col + 2]), vx3 = _mm256_set1_pd(curX[col + 3]);
            const double* p0 = panel + (size_t)col * lda + r0;
            const double* p1 = p0 + lda, *p2 = p1 + lda, *p3 = p2 + lda;
            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 +  0), vx0, a0);
            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 +  4), vx0, a1);
            a2 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 +  8), vx0, a2);
            a3 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 12), vx0, a3);
            a4 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 16), vx0, a4);
            a5 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 20), vx0, a5);
            a6 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 24), vx0, a6);
            a7 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 28), vx0, a7);

            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 +  0), vx1, a0);
            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 +  4), vx1, a1);
            a2 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 +  8), vx1, a2);
            a3 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + 12), vx1, a3);
            a4 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + 16), vx1, a4);
            a5 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + 20), vx1, a5);
            a6 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + 24), vx1, a6);
            a7 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + 28), vx1, a7);

            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 +  0), vx2, a0);
            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 +  4), vx2, a1);
            a2 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 +  8), vx2, a2);
            a3 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + 12), vx2, a3);
            a4 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + 16), vx2, a4);
            a5 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + 20), vx2, a5);
            a6 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + 24), vx2, a6);
            a7 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + 28), vx2, a7);

            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 +  0), vx3, a0);
            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 +  4), vx3, a1);
            a2 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 +  8), vx3, a2);
            a3 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + 12), vx3, a3);
            a4 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + 16), vx3, a4);
            a5 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + 20), vx3, a5);
            a6 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + 24), vx3, a6);
            a7 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + 28), vx3, a7);
        }
        for (; col < m; ++col) {
            __m256d vx0 = _mm256_set1_pd(curX[col]);
            const double* p0 = panel + (size_t)col * lda + r0;
            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 +  0), vx0, a0);
            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 +  4), vx0, a1);
            a2 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 +  8), vx0, a2);
            a3 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 12), vx0, a3);
            a4 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 16), vx0, a4);
            a5 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 20), vx0, a5);
            a6 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 24), vx0, a6);
            a7 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + 28), vx0, a7);
        }
        double* dst = outBuf + (r0 - m);
        _mm256_storeu_pd(dst +  0, a0); _mm256_storeu_pd(dst +  4, a1);
        _mm256_storeu_pd(dst +  8, a2); _mm256_storeu_pd(dst + 12, a3);
        _mm256_storeu_pd(dst + 16, a4); _mm256_storeu_pd(dst + 20, a5);
        _mm256_storeu_pd(dst + 24, a6); _mm256_storeu_pd(dst + 28, a7);
    }
    for (; r0 + 4 <= lda; r0 += 4) {
        __m256d a0 = _mm256_setzero_pd();
        for (int col = 0; col < m; ++col) {
            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(panel + (size_t)col * lda + r0), _mm256_set1_pd(curX[col]), a0);
        }
        _mm256_storeu_pd(outBuf + (r0 - m), a0);
    }
    for (; r0 < lda; ++r0) {
        double s = 0.0;
        for (int col = 0; col < m; ++col) s += panel[(size_t)col * lda + r0] * curX[col];
        outBuf[r0 - m] = s;
    }
}

inline void L21TransGatherGemv1(int m, int lda, int rBeg, int rEnd,
                                const double* __restrict panel, const int32_t* __restrict rowIds,
                                const double* __restrict x, double* __restrict uBuf, double* __restrict wOut) noexcept {
    const int cnt = rEnd - rBeg;
    if (cnt <= 0) {
        std::memset(wOut, 0, (size_t)m * sizeof(double));
        return;
    }
    if (m == 1) {
        const double* c0 = panel + rBeg;
        double s0 = 0.0;
        for (int k = 0; k < cnt; ++k) s0 += c0[k] * x[rowIds[rBeg + k]];
        wOut[0] = s0;
        return;
    }
    if (m == 2) {
        const double* c0 = panel + rBeg;
        const double* c1 = panel + lda + rBeg;
        double s0 = 0.0, s1 = 0.0;
        for (int k = 0; k < cnt; ++k) {
            const double xv = x[rowIds[rBeg + k]];
            s0 += c0[k] * xv; s1 += c1[k] * xv;
        }
        wOut[0] = s0; wOut[1] = s1;
        return;
    }
    for (int k = 0; k < cnt; ++k) {
        if (k + 20 < cnt) PrefetchReadT0(&x[rowIds[rBeg + k + 20]]);
        uBuf[k] = x[rowIds[rBeg + k]];
    }
    int col = 0;
    for (; col + 8 <= m; col += 8) {
        const double* c0 = panel + (size_t)(col + 0) * lda + rBeg;
        const double* c1 = panel + (size_t)(col + 1) * lda + rBeg;
        const double* c2 = panel + (size_t)(col + 2) * lda + rBeg;
        const double* c3 = panel + (size_t)(col + 3) * lda + rBeg;
        const double* c4 = panel + (size_t)(col + 4) * lda + rBeg;
        const double* c5 = panel + (size_t)(col + 5) * lda + rBeg;
        const double* c6 = panel + (size_t)(col + 6) * lda + rBeg;
        const double* c7 = panel + (size_t)(col + 7) * lda + rBeg;

        __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
        __m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
        __m256d s4 = _mm256_setzero_pd(), s5 = _mm256_setzero_pd();
        __m256d s6 = _mm256_setzero_pd(), s7 = _mm256_setzero_pd();

        int k = 0;
        for (; k + 4 <= cnt; k += 4) {
            __m256d vu = _mm256_load_pd(uBuf + k);
            s0 = _mm256_fmadd_pd(_mm256_loadu_pd(c0 + k), vu, s0);
            s1 = _mm256_fmadd_pd(_mm256_loadu_pd(c1 + k), vu, s1);
            s2 = _mm256_fmadd_pd(_mm256_loadu_pd(c2 + k), vu, s2);
            s3 = _mm256_fmadd_pd(_mm256_loadu_pd(c3 + k), vu, s3);
            s4 = _mm256_fmadd_pd(_mm256_loadu_pd(c4 + k), vu, s4);
            s5 = _mm256_fmadd_pd(_mm256_loadu_pd(c5 + k), vu, s5);
            s6 = _mm256_fmadd_pd(_mm256_loadu_pd(c6 + k), vu, s6);
            s7 = _mm256_fmadd_pd(_mm256_loadu_pd(c7 + k), vu, s7);
        }
        double d0 = Hsum256(s0), d1 = Hsum256(s1), d2 = Hsum256(s2), d3 = Hsum256(s3);
        double d4 = Hsum256(s4), d5 = Hsum256(s5), d6 = Hsum256(s6), d7 = Hsum256(s7);
        for (; k < cnt; ++k) {
            const double uk = uBuf[k];
            d0 += c0[k] * uk; d1 += c1[k] * uk; d2 += c2[k] * uk; d3 += c3[k] * uk;
            d4 += c4[k] * uk; d5 += c5[k] * uk; d6 += c6[k] * uk; d7 += c7[k] * uk;
        }
        wOut[col + 0] = d0; wOut[col + 1] = d1; wOut[col + 2] = d2; wOut[col + 3] = d3;
        wOut[col + 4] = d4; wOut[col + 5] = d5; wOut[col + 6] = d6; wOut[col + 7] = d7;
    }
    for (; col + 4 <= m; col += 4) {
        const double* c0 = panel + (size_t)(col + 0) * lda + rBeg;
        const double* c1 = c0 + lda, *c2 = c1 + lda, *c3 = c2 + lda;
        __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
        __m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
        int k = 0;
        for (; k + 4 <= cnt; k += 4) {
            __m256d vu = _mm256_load_pd(uBuf + k);
            s0 = _mm256_fmadd_pd(_mm256_loadu_pd(c0 + k), vu, s0);
            s1 = _mm256_fmadd_pd(_mm256_loadu_pd(c1 + k), vu, s1);
            s2 = _mm256_fmadd_pd(_mm256_loadu_pd(c2 + k), vu, s2);
            s3 = _mm256_fmadd_pd(_mm256_loadu_pd(c3 + k), vu, s3);
        }
        double d0 = Hsum256(s0), d1 = Hsum256(s1), d2 = Hsum256(s2), d3 = Hsum256(s3);
        for (; k < cnt; ++k) {
            const double uk = uBuf[k];
            d0 += c0[k] * uk; d1 += c1[k] * uk; d2 += c2[k] * uk; d3 += c3[k] * uk;
        }
        wOut[col + 0] = d0; wOut[col + 1] = d1; wOut[col + 2] = d2; wOut[col + 3] = d3;
    }
    for (; col < m; ++col) {
        const double* c0 = panel + (size_t)col * lda + rBeg;
        __m256d s0 = _mm256_setzero_pd();
        int k = 0;
        for (; k + 4 <= cnt; k += 4) {
            s0 = _mm256_fmadd_pd(_mm256_loadu_pd(c0 + k), _mm256_load_pd(uBuf + k), s0);
        }
        double d0 = Hsum256(s0);
        for (; k < cnt; ++k) d0 += c0[k] * uBuf[k];
        wOut[col] = d0;
    }
}

inline void ForwardDiagMulti(int bj, int m, int lda, int nRhs,
                             const NcsLdlFactorData& f, const double* __restrict panel,
                             int swapBeg, int swapEnd, int p2x2Beg, int p2x2End,
                             double* __restrict curX, double* __restrict w) noexcept {
    for (int s = swapBeg; s < swapEnd; ++s) {
        double* r1 = curX + (size_t)f.swaps[2 * s] * nRhs;
        double* r2 = curX + (size_t)f.swaps[2 * s + 1] * nRhs;
        for (int c = 0; c < nRhs; ++c) std::swap(r1[c], r2[c]);
    }
    std::memcpy(w, curX, (size_t)m * nRhs * sizeof(double));
    for (int col = 0; col < m; ++col) {
        const double* lCol = panel + (size_t)col * lda;
        const double* wCol = w + (size_t)col * nRhs;
        for (int row = col + 1; row < m; ++row) {
            const double lij = lCol[row];
            if (lij == 0.0) continue;
            double* wRow = w + (size_t)row * nRhs;
            __m256d vl = _mm256_set1_pd(lij);
            int c = 0;
            for (; c + 4 <= nRhs; c += 4) {
                __m256d vw = _mm256_loadu_pd(wRow + c);
                vw = _mm256_fnmadd_pd(vl, _mm256_loadu_pd(wCol + c), vw);
                _mm256_storeu_pd(wRow + c, vw);
            }
            for (; c < nRhs; ++c) wRow[c] -= lij * wCol[c];
        }
    }
    for (int i = 0; i < m; ++i) {
        const double di = f.diagInv[bj + i];
        double* xi = curX + (size_t)i * nRhs;
        const double* wi = w + (size_t)i * nRhs;
        for (int c = 0; c < nRhs; ++c) xi[c] = di * wi[c];
    }
    for (int k = p2x2Beg; k < p2x2End; ++k) {
        const int j2 = f.row2x2[k] - bj;
        const double q = f.q2x2[k];
        double* x0 = curX + (size_t)j2 * nRhs;
        double* x1 = curX + (size_t)(j2 + 1) * nRhs;
        const double* w0 = w + (size_t)j2 * nRhs;
        const double* w1 = w + (size_t)(j2 + 1) * nRhs;
        for (int c = 0; c < nRhs; ++c) {
            x0[c] += q * w1[c];
            x1[c] += q * w0[c];
        }
    }
}

template <int Mode>
void L21GemmScatterMulti(int m, int lda, int rBeg, int rEnd, int nRhs,
                         const double* __restrict panel, const double* __restrict curX,
                         const int32_t* __restrict rowIds, double* __restrict yP,
                         int colHi, const int32_t* __restrict colToTop,
                         double* __restrict topBuf, int& topDirtyLo, int& topDirtyHi) noexcept {
    if (rBeg >= rEnd) return;
    int c0 = 0;
    for (; c0 + 4 <= nRhs; c0 += 4) {
        int r0 = rBeg;
        for (; r0 + 8 <= rEnd; r0 += 8) {
            __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
            __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
            __m256d a4 = _mm256_setzero_pd(), a5 = _mm256_setzero_pd();
            __m256d a6 = _mm256_setzero_pd(), a7 = _mm256_setzero_pd();
            for (int col = 0; col < m; ++col) {
                __m256d vx = _mm256_loadu_pd(curX + (size_t)col * nRhs + c0);
                const double* p = panel + (size_t)col * lda + r0;
                a0 = _mm256_fmadd_pd(_mm256_set1_pd(p[0]), vx, a0);
                a1 = _mm256_fmadd_pd(_mm256_set1_pd(p[1]), vx, a1);
                a2 = _mm256_fmadd_pd(_mm256_set1_pd(p[2]), vx, a2);
                a3 = _mm256_fmadd_pd(_mm256_set1_pd(p[3]), vx, a3);
                a4 = _mm256_fmadd_pd(_mm256_set1_pd(p[4]), vx, a4);
                a5 = _mm256_fmadd_pd(_mm256_set1_pd(p[5]), vx, a5);
                a6 = _mm256_fmadd_pd(_mm256_set1_pd(p[6]), vx, a6);
                a7 = _mm256_fmadd_pd(_mm256_set1_pd(p[7]), vx, a7);
            }
            alignas(32) double out[8][4];
            _mm256_store_pd(out[0], a0); _mm256_store_pd(out[1], a1);
            _mm256_store_pd(out[2], a2); _mm256_store_pd(out[3], a3);
            _mm256_store_pd(out[4], a4); _mm256_store_pd(out[5], a5);
            _mm256_store_pd(out[6], a6); _mm256_store_pd(out[7], a7);
            for (int k = 0; k < 8; ++k) {
                const int row = rowIds[r0 + k];
                if constexpr (Mode == 0) {
                    double* dst = yP + (size_t)row * nRhs + c0;
                    _mm256_storeu_pd(dst, _mm256_sub_pd(_mm256_loadu_pd(dst), _mm256_load_pd(out[k])));
                } else if constexpr (Mode == 1) {
                    if (row < colHi) {
                        double* dst = yP + (size_t)row * nRhs + c0;
                        _mm256_storeu_pd(dst, _mm256_sub_pd(_mm256_loadu_pd(dst), _mm256_load_pd(out[k])));
                    } else {
                        int tc = colToTop[row];
                        if (tc < topDirtyLo) topDirtyLo = tc;
                        if (tc > topDirtyHi) topDirtyHi = tc;
                        double* dst = topBuf + (size_t)tc * nRhs + c0;
                        _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst), _mm256_load_pd(out[k])));
                    }
                } else if constexpr (Mode == 2) {
                    double* dst = yP + (size_t)row * nRhs + c0;
                    if (row < colHi) {
                        _mm256_storeu_pd(dst, _mm256_sub_pd(_mm256_loadu_pd(dst), _mm256_load_pd(out[k])));
                    } else {
                        for (int c = 0; c < 4; ++c) AtomicSubDouble(dst + c, out[k][c]);
                    }
                } else {
                    double* dst = yP + (size_t)row * nRhs + c0;
                    for (int c = 0; c < 4; ++c) AtomicSubDouble(dst + c, out[k][c]);
                }
            }
        }
        for (; r0 < rEnd; ++r0) {
            __m256d a0 = _mm256_setzero_pd();
            for (int col = 0; col < m; ++col) {
                a0 = _mm256_fmadd_pd(_mm256_set1_pd(panel[(size_t)col * lda + r0]),
                                     _mm256_loadu_pd(curX + (size_t)col * nRhs + c0), a0);
            }
            alignas(32) double out0[4];
            _mm256_store_pd(out0, a0);
            const int row = rowIds[r0];
            if constexpr (Mode == 0) {
                double* dst = yP + (size_t)row * nRhs + c0;
                _mm256_storeu_pd(dst, _mm256_sub_pd(_mm256_loadu_pd(dst), a0));
            } else if constexpr (Mode == 1) {
                if (row < colHi) {
                    double* dst = yP + (size_t)row * nRhs + c0;
                    _mm256_storeu_pd(dst, _mm256_sub_pd(_mm256_loadu_pd(dst), a0));
                } else {
                    int tc = colToTop[row];
                    if (tc < topDirtyLo) topDirtyLo = tc;
                    if (tc > topDirtyHi) topDirtyHi = tc;
                    double* dst = topBuf + (size_t)tc * nRhs + c0;
                    _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst), a0));
                }
            } else if constexpr (Mode == 2) {
                double* dst = yP + (size_t)row * nRhs + c0;
                if (row < colHi) _mm256_storeu_pd(dst, _mm256_sub_pd(_mm256_loadu_pd(dst), a0));
                else for (int c = 0; c < 4; ++c) AtomicSubDouble(dst + c, out0[c]);
            } else {
                double* dst = yP + (size_t)row * nRhs + c0;
                for (int c = 0; c < 4; ++c) AtomicSubDouble(dst + c, out0[c]);
            }
        }
    }
    if (c0 < nRhs) {
        const int cRem = nRhs - c0;
        for (int r0 = rBeg; r0 < rEnd; ++r0) {
            double out0[4] = {0, 0, 0, 0};
            for (int col = 0; col < m; ++col) {
                const double lv = panel[(size_t)col * lda + r0];
                const double* xv = curX + (size_t)col * nRhs + c0;
                for (int c = 0; c < cRem; ++c) out0[c] += lv * xv[c];
            }
            const int row = rowIds[r0];
            if constexpr (Mode == 0) {
                double* dst = yP + (size_t)row * nRhs + c0;
                for (int c = 0; c < cRem; ++c) dst[c] -= out0[c];
            } else if constexpr (Mode == 1) {
                if (row < colHi) {
                    double* dst = yP + (size_t)row * nRhs + c0;
                    for (int c = 0; c < cRem; ++c) dst[c] -= out0[c];
                } else {
                    int tc = colToTop[row];
                    if (tc < topDirtyLo) topDirtyLo = tc;
                    if (tc > topDirtyHi) topDirtyHi = tc;
                    double* dst = topBuf + (size_t)tc * nRhs + c0;
                    for (int c = 0; c < cRem; ++c) dst[c] += out0[c];
                }
            } else if constexpr (Mode == 2) {
                double* dst = yP + (size_t)row * nRhs + c0;
                if (row < colHi) for (int c = 0; c < cRem; ++c) dst[c] -= out0[c];
                else for (int c = 0; c < cRem; ++c) AtomicSubDouble(dst + c, out0[c]);
            } else {
                double* dst = yP + (size_t)row * nRhs + c0;
                for (int c = 0; c < cRem; ++c) AtomicSubDouble(dst + c, out0[c]);
            }
        }
    }
}

inline void L21GemmToBufMulti(int m, int lda, int nRhs,
                              const double* __restrict panel, const double* __restrict curX,
                              double* __restrict outBuf) noexcept {
    if (lda <= m) return;
    int c0 = 0;
    for (; c0 + 4 <= nRhs; c0 += 4) {
        int r0 = m;
        for (; r0 + 8 <= lda; r0 += 8) {
            __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
            __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
            __m256d a4 = _mm256_setzero_pd(), a5 = _mm256_setzero_pd();
            __m256d a6 = _mm256_setzero_pd(), a7 = _mm256_setzero_pd();
            for (int col = 0; col < m; ++col) {
                __m256d vx = _mm256_loadu_pd(curX + (size_t)col * nRhs + c0);
                const double* p = panel + (size_t)col * lda + r0;
                a0 = _mm256_fmadd_pd(_mm256_set1_pd(p[0]), vx, a0);
                a1 = _mm256_fmadd_pd(_mm256_set1_pd(p[1]), vx, a1);
                a2 = _mm256_fmadd_pd(_mm256_set1_pd(p[2]), vx, a2);
                a3 = _mm256_fmadd_pd(_mm256_set1_pd(p[3]), vx, a3);
                a4 = _mm256_fmadd_pd(_mm256_set1_pd(p[4]), vx, a4);
                a5 = _mm256_fmadd_pd(_mm256_set1_pd(p[5]), vx, a5);
                a6 = _mm256_fmadd_pd(_mm256_set1_pd(p[6]), vx, a6);
                a7 = _mm256_fmadd_pd(_mm256_set1_pd(p[7]), vx, a7);
            }
            const size_t base = (size_t)(r0 - m) * nRhs + c0;
            _mm256_storeu_pd(outBuf + base + (size_t)0 * nRhs, a0);
            _mm256_storeu_pd(outBuf + base + (size_t)1 * nRhs, a1);
            _mm256_storeu_pd(outBuf + base + (size_t)2 * nRhs, a2);
            _mm256_storeu_pd(outBuf + base + (size_t)3 * nRhs, a3);
            _mm256_storeu_pd(outBuf + base + (size_t)4 * nRhs, a4);
            _mm256_storeu_pd(outBuf + base + (size_t)5 * nRhs, a5);
            _mm256_storeu_pd(outBuf + base + (size_t)6 * nRhs, a6);
            _mm256_storeu_pd(outBuf + base + (size_t)7 * nRhs, a7);
        }
        for (; r0 < lda; ++r0) {
            __m256d a0 = _mm256_setzero_pd();
            for (int col = 0; col < m; ++col) {
                a0 = _mm256_fmadd_pd(_mm256_set1_pd(panel[(size_t)col * lda + r0]),
                                     _mm256_loadu_pd(curX + (size_t)col * nRhs + c0), a0);
            }
            _mm256_storeu_pd(outBuf + (size_t)(r0 - m) * nRhs + c0, a0);
        }
    }
    if (c0 < nRhs) {
        const int cRem = nRhs - c0;
        for (int r0 = m; r0 < lda; ++r0) {
            double acc[4] = {0, 0, 0, 0};
            for (int col = 0; col < m; ++col) {
                const double lv = panel[(size_t)col * lda + r0];
                const double* xv = curX + (size_t)col * nRhs + c0;
                for (int c = 0; c < cRem; ++c) acc[c] += lv * xv[c];
            }
            double* dst = outBuf + (size_t)(r0 - m) * nRhs + c0;
            for (int c = 0; c < cRem; ++c) dst[c] = acc[c];
        }
    }
}

inline void L21TransGatherGemmMulti(int m, int lda, int rBeg, int rEnd, int nRhs,
                                    const double* __restrict panel, const int32_t* __restrict rowIds,
                                    const double* __restrict yP, double* __restrict uBuf,
                                    double* __restrict wOut) noexcept {
    const int cnt = rEnd - rBeg;
    std::memset(wOut, 0, (size_t)m * nRhs * sizeof(double));
    if (cnt <= 0) return;
    for (int k = 0; k < cnt; ++k) {
        if (k + 12 < cnt) PrefetchReadT0(yP + (size_t)rowIds[rBeg + k + 12] * nRhs);
        std::memcpy(uBuf + (size_t)k * nRhs, yP + (size_t)rowIds[rBeg + k] * nRhs, (size_t)nRhs * sizeof(double));
    }
    int c0 = 0;
    for (; c0 + 4 <= nRhs; c0 += 4) {
        int col = 0;
        for (; col + 4 <= m; col += 4) {
            const double* l0 = panel + (size_t)(col + 0) * lda + rBeg;
            const double* l1 = l0 + lda, *l2 = l1 + lda, *l3 = l2 + lda;
            __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
            __m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
            for (int k = 0; k < cnt; ++k) {
                __m256d vu = _mm256_loadu_pd(uBuf + (size_t)k * nRhs + c0);
                s0 = _mm256_fmadd_pd(_mm256_set1_pd(l0[k]), vu, s0);
                s1 = _mm256_fmadd_pd(_mm256_set1_pd(l1[k]), vu, s1);
                s2 = _mm256_fmadd_pd(_mm256_set1_pd(l2[k]), vu, s2);
                s3 = _mm256_fmadd_pd(_mm256_set1_pd(l3[k]), vu, s3);
            }
            _mm256_storeu_pd(wOut + (size_t)(col + 0) * nRhs + c0, s0);
            _mm256_storeu_pd(wOut + (size_t)(col + 1) * nRhs + c0, s1);
            _mm256_storeu_pd(wOut + (size_t)(col + 2) * nRhs + c0, s2);
            _mm256_storeu_pd(wOut + (size_t)(col + 3) * nRhs + c0, s3);
        }
        for (; col < m; ++col) {
            const double* l0 = panel + (size_t)col * lda + rBeg;
            __m256d s0 = _mm256_setzero_pd();
            for (int k = 0; k < cnt; ++k) {
                s0 = _mm256_fmadd_pd(_mm256_set1_pd(l0[k]), _mm256_loadu_pd(uBuf + (size_t)k * nRhs + c0), s0);
            }
            _mm256_storeu_pd(wOut + (size_t)col * nRhs + c0, s0);
        }
    }
    if (c0 < nRhs) {
        const int cRem = nRhs - c0;
        for (int col = 0; col < m; ++col) {
            const double* l0 = panel + (size_t)col * lda + rBeg;
            double* wRow = wOut + (size_t)col * nRhs + c0;
            for (int k = 0; k < cnt; ++k) {
                const double lv = l0[k];
                const double* uk = uBuf + (size_t)k * nRhs + c0;
                for (int c = 0; c < cRem; ++c) wRow[c] += lv * uk[c];
            }
        }
    }
}

inline void BackwardDiagMulti(int bj, int m, int lda, int nRhs, bool applyUpdate,
                              const NcsLdlFactorData& f, const double* __restrict panel,
                              int swapBeg, int swapEnd, int p2x2Beg, int p2x2End,
                              double* __restrict curX, const double* __restrict w) noexcept {
    if (applyUpdate) {
        for (int i = 0; i < m; ++i) {
            const double di = f.diagInv[bj + i];
            double* xi = curX + (size_t)i * nRhs;
            const double* wi = w + (size_t)i * nRhs;
            for (int c = 0; c < nRhs; ++c) xi[c] -= di * wi[c];
        }
        for (int k = p2x2Beg; k < p2x2End; ++k) {
            const int j2 = f.row2x2[k] - bj;
            const double q = f.q2x2[k];
            double* x0 = curX + (size_t)j2 * nRhs;
            double* x1 = curX + (size_t)(j2 + 1) * nRhs;
            const double* w0 = w + (size_t)j2 * nRhs;
            const double* w1 = w + (size_t)(j2 + 1) * nRhs;
            for (int c = 0; c < nRhs; ++c) {
                x0[c] -= q * w1[c];
                x1[c] -= q * w0[c];
            }
        }
    }
    for (int col = m - 1; col >= 0; --col) {
        const double* lCol = panel + (size_t)col * lda;
        double* xCol = curX + (size_t)col * nRhs;
        for (int row = col + 1; row < m; ++row) {
            const double lij = lCol[row];
            if (lij == 0.0) continue;
            const double* xRow = curX + (size_t)row * nRhs;
            __m256d vl = _mm256_set1_pd(lij);
            int c = 0;
            for (; c + 4 <= nRhs; c += 4) {
                __m256d vx = _mm256_loadu_pd(xCol + c);
                vx = _mm256_fnmadd_pd(vl, _mm256_loadu_pd(xRow + c), vx);
                _mm256_storeu_pd(xCol + c, vx);
            }
            for (; c < nRhs; ++c) xCol[c] -= lij * xRow[c];
        }
    }
    for (int s = swapEnd - 1; s >= swapBeg; --s) {
        double* r1 = curX + (size_t)f.swaps[2 * s] * nRhs;
        double* r2 = curX + (size_t)f.swaps[2 * s + 1] * nRhs;
        for (int c = 0; c < nRhs; ++c) std::swap(r1[c], r2[c]);
    }
}

inline void ApplyPullMulti(int pBeg, int pEnd, int nRhs,
                           const PullSegment* __restrict pullSegs,
                           const int32_t* __restrict supRowIds,
                           const double* __restrict sendBuf,
                           double* __restrict yP) noexcept {
    for (int p = pBeg; p < pEnd; ++p) {
        const PullSegment& seg = pullSegs[p];
        const double* __restrict sBase = sendBuf + (size_t)seg.sendRowPos * nRhs;
        const int32_t* __restrict rPtr = supRowIds + seg.rowPos;
        const int len = seg.len;
        for (int k = 0; k < len; ++k) {
            double* __restrict dst = yP + (size_t)rPtr[k] * nRhs;
            const double* __restrict src = sBase + (size_t)k * nRhs;
            int c = 0;
            for (; c + 4 <= nRhs; c += 4) {
                _mm256_storeu_pd(dst + c, _mm256_sub_pd(_mm256_loadu_pd(dst + c), _mm256_loadu_pd(src + c)));
            }
            for (; c < nRhs; ++c) dst[c] -= src[c];
        }
    }
}

inline void BackupAndAxpy(int64_t len, double* __restrict sol,
                          double* __restrict prev, const double* __restrict corr) noexcept {
    int64_t i = 0;
    if (prev) {
        for (; i + 4 <= len; i += 4) {
            __m256d vs = _mm256_loadu_pd(sol + i);
            _mm256_storeu_pd(prev + i, vs);
            _mm256_storeu_pd(sol + i, _mm256_add_pd(vs, _mm256_loadu_pd(corr + i)));
        }
        for (; i < len; ++i) {
            const double s = sol[i];
            prev[i] = s;
            sol[i] = s + corr[i];
        }
    } else {
        for (; i + 4 <= len; i += 4) {
            _mm256_storeu_pd(sol + i, _mm256_add_pd(_mm256_loadu_pd(sol + i), _mm256_loadu_pd(corr + i)));
        }
        for (; i < len; ++i) sol[i] += corr[i];
    }
}

} // namespace k_avx2
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC pop_options
#endif

inline SimdKernels MakeAvx2Table() noexcept {
    return SimdKernels{
        "x86-avx2-fma",
        k_avx2::UnitLowerTrsv1,
        k_avx2::UnitLowerTransTrsv1,
        {k_avx2::L21GemvScatter1<0>, k_avx2::L21GemvScatter1<1>, k_avx2::L21GemvScatter1<2>, k_avx2::L21GemvScatter1<3>},
        k_avx2::L21GemvToBuf1,
        k_avx2::L21TransGatherGemv1,
        k_avx2::ForwardDiagMulti,
        {k_avx2::L21GemmScatterMulti<0>, k_avx2::L21GemmScatterMulti<1>, k_avx2::L21GemmScatterMulti<2>, k_avx2::L21GemmScatterMulti<3>},
        k_avx2::L21GemmToBufMulti,
        k_avx2::L21TransGatherGemmMulti,
        k_avx2::BackwardDiagMulti,
        k_avx2::ApplyPullMulti,
        k_avx2::BackupAndAxpy
    };
}

// ============================================================================
// 3. x86_64 AVX-512F + FMA Backend (Zen 4 / Zen 5 / Skylake-SP..GraniteRapids)
// ============================================================================
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx512f,fma")
#endif
namespace k_avx512 {

inline void UnitLowerTrsv1(int m, const double* __restrict panel, int lda, double* __restrict w) noexcept {
    int col = 0;
    for (; col + 4 <= m; col += 4) {
        const double* c0 = panel + (size_t)(col + 0) * lda;
        const double* c1 = panel + (size_t)(col + 1) * lda;
        const double* c2 = panel + (size_t)(col + 2) * lda;
        const double* c3 = panel + (size_t)(col + 3) * lda;

        double w0 = w[col + 0];
        double w1 = w[col + 1] - c0[col + 1] * w0;
        double w2 = w[col + 2] - c0[col + 2] * w0 - c1[col + 2] * w1;
        double w3 = w[col + 3] - c0[col + 3] * w0 - c1[col + 3] * w1 - c2[col + 3] * w2;
        w[col + 1] = w1;
        w[col + 2] = w2;
        w[col + 3] = w3;

        __m512d vw0 = _mm512_set1_pd(w0);
        __m512d vw1 = _mm512_set1_pd(w1);
        __m512d vw2 = _mm512_set1_pd(w2);
        __m512d vw3 = _mm512_set1_pd(w3);

        int row = col + 4;
        for (; row + 8 <= m; row += 8) {
            __m512d vw = _mm512_loadu_pd(w + row);
            vw = _mm512_fnmadd_pd(_mm512_loadu_pd(c0 + row), vw0, vw);
            vw = _mm512_fnmadd_pd(_mm512_loadu_pd(c1 + row), vw1, vw);
            vw = _mm512_fnmadd_pd(_mm512_loadu_pd(c2 + row), vw2, vw);
            vw = _mm512_fnmadd_pd(_mm512_loadu_pd(c3 + row), vw3, vw);
            _mm512_storeu_pd(w + row, vw);
        }
        if (row < m) {
            __mmask8 mask = (__mmask8)((1u << (m - row)) - 1u);
            __m512d vw = _mm512_maskz_loadu_pd(mask, w + row);
            vw = _mm512_fnmadd_pd(_mm512_maskz_loadu_pd(mask, c0 + row), vw0, vw);
            vw = _mm512_fnmadd_pd(_mm512_maskz_loadu_pd(mask, c1 + row), vw1, vw);
            vw = _mm512_fnmadd_pd(_mm512_maskz_loadu_pd(mask, c2 + row), vw2, vw);
            vw = _mm512_fnmadd_pd(_mm512_maskz_loadu_pd(mask, c3 + row), vw3, vw);
            _mm512_mask_storeu_pd(w + row, mask, vw);
        }
    }
    for (; col < m; ++col) {
        const double wc = w[col];
        if (wc == 0.0) continue;
        const double* c0 = panel + (size_t)col * lda;
        int row = col + 1;
        __m512d vwc = _mm512_set1_pd(wc);
        for (; row + 8 <= m; row += 8) {
            __m512d vw = _mm512_loadu_pd(w + row);
            vw = _mm512_fnmadd_pd(_mm512_loadu_pd(c0 + row), vwc, vw);
            _mm512_storeu_pd(w + row, vw);
        }
        for (; row < m; ++row) w[row] -= c0[row] * wc;
    }
}

inline void UnitLowerTransTrsv1(int m, const double* __restrict panel, int lda, double* __restrict x) noexcept {
    int col = m - 1;
    for (; col >= 3; col -= 4) {
        const int c3i = col, c2i = col - 1, c1i = col - 2, c0i = col - 3;
        const double* c0 = panel + (size_t)c0i * lda;
        const double* c1 = panel + (size_t)c1i * lda;
        const double* c2 = panel + (size_t)c2i * lda;
        const double* c3 = panel + (size_t)c3i * lda;

        __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
        __m512d s2 = _mm512_setzero_pd(), s3 = _mm512_setzero_pd();

        int row = c3i + 1;
        for (; row + 8 <= m; row += 8) {
            __m512d vx = _mm512_loadu_pd(x + row);
            s0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0 + row), vx, s0);
            s1 = _mm512_fmadd_pd(_mm512_loadu_pd(c1 + row), vx, s1);
            s2 = _mm512_fmadd_pd(_mm512_loadu_pd(c2 + row), vx, s2);
            s3 = _mm512_fmadd_pd(_mm512_loadu_pd(c3 + row), vx, s3);
        }
        double d0 = _mm512_reduce_add_pd(s0), d1 = _mm512_reduce_add_pd(s1);
        double d2 = _mm512_reduce_add_pd(s2), d3 = _mm512_reduce_add_pd(s3);
        for (; row < m; ++row) {
            double xr = x[row];
            d0 += c0[row] * xr; d1 += c1[row] * xr; d2 += c2[row] * xr; d3 += c3[row] * xr;
        }
        double x3 = x[c3i] - d3; x[c3i] = x3;
        double x2 = x[c2i] - d2 - c2[c3i] * x3; x[c2i] = x2;
        double x1 = x[c1i] - d1 - c1[c3i] * x3 - c1[c2i] * x2; x[c1i] = x1;
        double x0 = x[c0i] - d0 - c0[c3i] * x3 - c0[c2i] * x2 - c0[c1i] * x1; x[c0i] = x0;
    }
    for (; col >= 0; --col) {
        const double* c0 = panel + (size_t)col * lda;
        __m512d s0 = _mm512_setzero_pd();
        int row = col + 1;
        for (; row + 8 <= m; row += 8) {
            s0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0 + row), _mm512_loadu_pd(x + row), s0);
        }
        double d0 = _mm512_reduce_add_pd(s0);
        for (; row < m; ++row) d0 += c0[row] * x[row];
        x[col] -= d0;
    }
}

template <int Mode>
void L21GemvScatter1(int m, int lda, int rBeg, int rEnd,
                     const double* __restrict panel, const double* __restrict curX,
                     const int32_t* __restrict rowIds, double* __restrict x,
                     int colHi, const int32_t* __restrict colToTop,
                     double* __restrict topBuf, int& topDirtyLo, int& topDirtyHi) noexcept {
    if (rBeg >= rEnd) return;
    if (HandleSmallML21Scatter1<Mode>(m, lda, rBeg, rEnd, panel, curX, rowIds, x, colHi, colToTop, topBuf, topDirtyLo, topDirtyHi)) {
        return;
    }
    alignas(64) double tmp[64];
    int r0 = rBeg;
    // L1-resident 256-row strip with 4-col outer sweep: eliminates L1 dTLB thrashing on wide dense panels
    if (m >= 16 && (rEnd - r0) >= 256) {
        alignas(64) double tmp256[256];
        for (; r0 + 256 <= rEnd; r0 += 256) {
            int col = 0;
            for (; col + 4 <= m; col += 4) {
                __m512d vx0 = _mm512_set1_pd(curX[col + 0]), vx1 = _mm512_set1_pd(curX[col + 1]);
                __m512d vx2 = _mm512_set1_pd(curX[col + 2]), vx3 = _mm512_set1_pd(curX[col + 3]);
                const double* p0 = panel + (size_t)col * lda + r0;
                const double* p1 = p0 + lda, *p2 = p1 + lda, *p3 = p2 + lda;
                if (col == 0) {
                    for (int rr = 0; rr < 256; rr += 64) {
                        __m512d a0 = _mm512_mul_pd(_mm512_loadu_pd(p0 + rr +  0), vx0);
                        __m512d a1 = _mm512_mul_pd(_mm512_loadu_pd(p0 + rr +  8), vx0);
                        __m512d a2 = _mm512_mul_pd(_mm512_loadu_pd(p0 + rr + 16), vx0);
                        __m512d a3 = _mm512_mul_pd(_mm512_loadu_pd(p0 + rr + 24), vx0);
                        __m512d a4 = _mm512_mul_pd(_mm512_loadu_pd(p0 + rr + 32), vx0);
                        __m512d a5 = _mm512_mul_pd(_mm512_loadu_pd(p0 + rr + 40), vx0);
                        __m512d a6 = _mm512_mul_pd(_mm512_loadu_pd(p0 + rr + 48), vx0);
                        __m512d a7 = _mm512_mul_pd(_mm512_loadu_pd(p0 + rr + 56), vx0);

                        a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + rr +  0), vx1, a0);
                        a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + rr +  8), vx1, a1);
                        a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + rr + 16), vx1, a2);
                        a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + rr + 24), vx1, a3);
                        a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + rr + 32), vx1, a4);
                        a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + rr + 40), vx1, a5);
                        a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + rr + 48), vx1, a6);
                        a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + rr + 56), vx1, a7);

                        a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + rr +  0), vx2, a0);
                        a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + rr +  8), vx2, a1);
                        a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + rr + 16), vx2, a2);
                        a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + rr + 24), vx2, a3);
                        a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + rr + 32), vx2, a4);
                        a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + rr + 40), vx2, a5);
                        a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + rr + 48), vx2, a6);
                        a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + rr + 56), vx2, a7);

                        a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + rr +  0), vx3, a0);
                        a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + rr +  8), vx3, a1);
                        a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + rr + 16), vx3, a2);
                        a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + rr + 24), vx3, a3);
                        a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + rr + 32), vx3, a4);
                        a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + rr + 40), vx3, a5);
                        a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + rr + 48), vx3, a6);
                        a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + rr + 56), vx3, a7);

                        _mm512_store_pd(tmp256 + rr +  0, a0); _mm512_store_pd(tmp256 + rr +  8, a1);
                        _mm512_store_pd(tmp256 + rr + 16, a2); _mm512_store_pd(tmp256 + rr + 24, a3);
                        _mm512_store_pd(tmp256 + rr + 32, a4); _mm512_store_pd(tmp256 + rr + 40, a5);
                        _mm512_store_pd(tmp256 + rr + 48, a6); _mm512_store_pd(tmp256 + rr + 56, a7);
                    }
                } else {
                    for (int rr = 0; rr < 256; rr += 64) {
                        __m512d a0 = _mm512_load_pd(tmp256 + rr +  0), a1 = _mm512_load_pd(tmp256 + rr +  8);
                        __m512d a2 = _mm512_load_pd(tmp256 + rr + 16), a3 = _mm512_load_pd(tmp256 + rr + 24);
                        __m512d a4 = _mm512_load_pd(tmp256 + rr + 32), a5 = _mm512_load_pd(tmp256 + rr + 40);
                        __m512d a6 = _mm512_load_pd(tmp256 + rr + 48), a7 = _mm512_load_pd(tmp256 + rr + 56);

                        a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + rr +  0), vx0, a0);
                        a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + rr +  8), vx0, a1);
                        a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + rr + 16), vx0, a2);
                        a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + rr + 24), vx0, a3);
                        a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + rr + 32), vx0, a4);
                        a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + rr + 40), vx0, a5);
                        a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + rr + 48), vx0, a6);
                        a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + rr + 56), vx0, a7);

                        a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + rr +  0), vx1, a0);
                        a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + rr +  8), vx1, a1);
                        a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + rr + 16), vx1, a2);
                        a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + rr + 24), vx1, a3);
                        a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + rr + 32), vx1, a4);
                        a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + rr + 40), vx1, a5);
                        a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + rr + 48), vx1, a6);
                        a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + rr + 56), vx1, a7);

                        a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + rr +  0), vx2, a0);
                        a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + rr +  8), vx2, a1);
                        a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + rr + 16), vx2, a2);
                        a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + rr + 24), vx2, a3);
                        a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + rr + 32), vx2, a4);
                        a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + rr + 40), vx2, a5);
                        a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + rr + 48), vx2, a6);
                        a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + rr + 56), vx2, a7);

                        a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + rr +  0), vx3, a0);
                        a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + rr +  8), vx3, a1);
                        a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + rr + 16), vx3, a2);
                        a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + rr + 24), vx3, a3);
                        a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + rr + 32), vx3, a4);
                        a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + rr + 40), vx3, a5);
                        a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + rr + 48), vx3, a6);
                        a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + rr + 56), vx3, a7);

                        _mm512_store_pd(tmp256 + rr +  0, a0); _mm512_store_pd(tmp256 + rr +  8, a1);
                        _mm512_store_pd(tmp256 + rr + 16, a2); _mm512_store_pd(tmp256 + rr + 24, a3);
                        _mm512_store_pd(tmp256 + rr + 32, a4); _mm512_store_pd(tmp256 + rr + 40, a5);
                        _mm512_store_pd(tmp256 + rr + 48, a6); _mm512_store_pd(tmp256 + rr + 56, a7);
                    }
                }
            }
            for (; col < m; ++col) {
                __m512d vx0 = _mm512_set1_pd(curX[col]);
                const double* p0 = panel + (size_t)col * lda + r0;
                for (int rr = 0; rr < 256; rr += 64) {
                    _mm512_store_pd(tmp256 + rr +  0, _mm512_fmadd_pd(_mm512_loadu_pd(p0 + rr +  0), vx0, _mm512_load_pd(tmp256 + rr +  0)));
                    _mm512_store_pd(tmp256 + rr +  8, _mm512_fmadd_pd(_mm512_loadu_pd(p0 + rr +  8), vx0, _mm512_load_pd(tmp256 + rr +  8)));
                    _mm512_store_pd(tmp256 + rr + 16, _mm512_fmadd_pd(_mm512_loadu_pd(p0 + rr + 16), vx0, _mm512_load_pd(tmp256 + rr + 16)));
                    _mm512_store_pd(tmp256 + rr + 24, _mm512_fmadd_pd(_mm512_loadu_pd(p0 + rr + 24), vx0, _mm512_load_pd(tmp256 + rr + 24)));
                    _mm512_store_pd(tmp256 + rr + 32, _mm512_fmadd_pd(_mm512_loadu_pd(p0 + rr + 32), vx0, _mm512_load_pd(tmp256 + rr + 32)));
                    _mm512_store_pd(tmp256 + rr + 40, _mm512_fmadd_pd(_mm512_loadu_pd(p0 + rr + 40), vx0, _mm512_load_pd(tmp256 + rr + 40)));
                    _mm512_store_pd(tmp256 + rr + 48, _mm512_fmadd_pd(_mm512_loadu_pd(p0 + rr + 48), vx0, _mm512_load_pd(tmp256 + rr + 48)));
                    _mm512_store_pd(tmp256 + rr + 56, _mm512_fmadd_pd(_mm512_loadu_pd(p0 + rr + 56), vx0, _mm512_load_pd(tmp256 + rr + 56)));
                }
            }
            ScatterTmpChunk1<Mode>(r0, 256, tmp256, rowIds, x, colHi, colToTop, topBuf, topDirtyLo, topDirtyHi);
        }
    }
    for (; r0 + 64 <= rEnd; r0 += 64) {
        __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
        __m512d a2 = _mm512_setzero_pd(), a3 = _mm512_setzero_pd();
        __m512d a4 = _mm512_setzero_pd(), a5 = _mm512_setzero_pd();
        __m512d a6 = _mm512_setzero_pd(), a7 = _mm512_setzero_pd();

        int col = 0;
        for (; col + 4 <= m; col += 4) {
            __m512d vx0 = _mm512_set1_pd(curX[col + 0]), vx1 = _mm512_set1_pd(curX[col + 1]);
            __m512d vx2 = _mm512_set1_pd(curX[col + 2]), vx3 = _mm512_set1_pd(curX[col + 3]);
            const double* p0 = panel + (size_t)col * lda + r0;
            const double* p1 = p0 + lda, *p2 = p1 + lda, *p3 = p2 + lda;

            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 +  0), vx0, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 +  8), vx0, a1);
            a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 16), vx0, a2);
            a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 24), vx0, a3);
            a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 32), vx0, a4);
            a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 40), vx0, a5);
            a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 48), vx0, a6);
            a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 56), vx0, a7);

            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 +  0), vx1, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 +  8), vx1, a1);
            a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 16), vx1, a2);
            a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 24), vx1, a3);
            a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 32), vx1, a4);
            a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 40), vx1, a5);
            a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 48), vx1, a6);
            a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 56), vx1, a7);

            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 +  0), vx2, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 +  8), vx2, a1);
            a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 16), vx2, a2);
            a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 24), vx2, a3);
            a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 32), vx2, a4);
            a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 40), vx2, a5);
            a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 48), vx2, a6);
            a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 56), vx2, a7);

            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 +  0), vx3, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 +  8), vx3, a1);
            a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 16), vx3, a2);
            a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 24), vx3, a3);
            a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 32), vx3, a4);
            a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 40), vx3, a5);
            a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 48), vx3, a6);
            a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 56), vx3, a7);
        }
        for (; col < m; ++col) {
            __m512d vx0 = _mm512_set1_pd(curX[col]);
            const double* p0 = panel + (size_t)col * lda + r0;
            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 +  0), vx0, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 +  8), vx0, a1);
            a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 16), vx0, a2);
            a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 24), vx0, a3);
            a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 32), vx0, a4);
            a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 40), vx0, a5);
            a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 48), vx0, a6);
            a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 56), vx0, a7);
        }
        _mm512_store_pd(tmp +  0, a0); _mm512_store_pd(tmp +  8, a1);
        _mm512_store_pd(tmp + 16, a2); _mm512_store_pd(tmp + 24, a3);
        _mm512_store_pd(tmp + 32, a4); _mm512_store_pd(tmp + 40, a5);
        _mm512_store_pd(tmp + 48, a6); _mm512_store_pd(tmp + 56, a7);
        ScatterTmpChunk1<Mode>(r0, 64, tmp, rowIds, x, colHi, colToTop, topBuf, topDirtyLo, topDirtyHi);
    }
    for (; r0 + 16 <= rEnd; r0 += 16) {
        __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
        int col = 0;
        for (; col + 2 <= m; col += 2) {
            __m512d vx0 = _mm512_set1_pd(curX[col]), vx1 = _mm512_set1_pd(curX[col + 1]);
            const double* p0 = panel + (size_t)col * lda + r0;
            const double* p1 = p0 + lda;
            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 0), vx0, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 8), vx0, a1);
            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 0), vx1, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 8), vx1, a1);
        }
        for (; col < m; ++col) {
            __m512d vx0 = _mm512_set1_pd(curX[col]);
            const double* p0 = panel + (size_t)col * lda + r0;
            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 0), vx0, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 8), vx0, a1);
        }
        _mm512_store_pd(tmp + 0, a0);
        _mm512_store_pd(tmp + 8, a1);
        ScatterTmpChunk1<Mode>(r0, 16, tmp, rowIds, x, colHi, colToTop, topBuf, topDirtyLo, topDirtyHi);
    }
    if (r0 < rEnd) {
        const int rem = rEnd - r0;
        if (rem >= 8) {
            const int rem2 = rem - 8;
            __mmask8 mask = (__mmask8)((1u << rem2) - 1u);
            __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
            for (int col = 0; col < m; ++col) {
                __m512d vx0 = _mm512_set1_pd(curX[col]);
                const double* p0 = panel + (size_t)col * lda + r0;
                a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p0), vx0, a0);
                if (rem2 > 0) a1 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, p0 + 8), vx0, a1);
            }
            _mm512_store_pd(tmp, a0);
            if (rem2 > 0) _mm512_mask_storeu_pd(tmp + 8, mask, a1);
        } else {
            __mmask8 mask = (__mmask8)((1u << rem) - 1u);
            __m512d a0 = _mm512_setzero_pd();
            for (int col = 0; col < m; ++col) {
                __m512d vx0 = _mm512_set1_pd(curX[col]);
                const double* p0 = panel + (size_t)col * lda + r0;
                a0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, p0), vx0, a0);
            }
            _mm512_mask_storeu_pd(tmp, mask, a0);
        }
        ScatterTmpChunk1<Mode>(r0, rem, tmp, rowIds, x, colHi, colToTop, topBuf, topDirtyLo, topDirtyHi);
    }
}

inline void L21GemvToBuf1(int m, int lda, const double* __restrict panel,
                          const double* __restrict curX, double* __restrict outBuf) noexcept {
    const int cnt = lda - m;
    if (cnt <= 0) return;
    if (m == 1) {
        const double x0 = curX[0];
        if (x0 == 0.0) {
            std::memset(outBuf, 0, (size_t)cnt * sizeof(double));
            return;
        }
        const double* c0 = panel + m;
        __m512d vx0 = _mm512_set1_pd(x0);
        int k = 0;
        for (; k + 8 <= cnt; k += 8) _mm512_storeu_pd(outBuf + k, _mm512_mul_pd(_mm512_loadu_pd(c0 + k), vx0));
        for (; k < cnt; ++k) outBuf[k] = c0[k] * x0;
        return;
    }
    int r0 = m;
    for (; r0 + 64 <= lda; r0 += 64) {
        __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
        __m512d a2 = _mm512_setzero_pd(), a3 = _mm512_setzero_pd();
        __m512d a4 = _mm512_setzero_pd(), a5 = _mm512_setzero_pd();
        __m512d a6 = _mm512_setzero_pd(), a7 = _mm512_setzero_pd();
        int col = 0;
        for (; col + 4 <= m; col += 4) {
            __m512d vx0 = _mm512_set1_pd(curX[col + 0]), vx1 = _mm512_set1_pd(curX[col + 1]);
            __m512d vx2 = _mm512_set1_pd(curX[col + 2]), vx3 = _mm512_set1_pd(curX[col + 3]);
            const double* p0 = panel + (size_t)col * lda + r0;
            const double* p1 = p0 + lda, *p2 = p1 + lda, *p3 = p2 + lda;
            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 +  0), vx0, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 +  8), vx0, a1);
            a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 16), vx0, a2);
            a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 24), vx0, a3);
            a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 32), vx0, a4);
            a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 40), vx0, a5);
            a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 48), vx0, a6);
            a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 56), vx0, a7);

            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 +  0), vx1, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 +  8), vx1, a1);
            a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 16), vx1, a2);
            a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 24), vx1, a3);
            a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 32), vx1, a4);
            a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 40), vx1, a5);
            a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 48), vx1, a6);
            a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p1 + 56), vx1, a7);

            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 +  0), vx2, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 +  8), vx2, a1);
            a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 16), vx2, a2);
            a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 24), vx2, a3);
            a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 32), vx2, a4);
            a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 40), vx2, a5);
            a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 48), vx2, a6);
            a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p2 + 56), vx2, a7);

            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 +  0), vx3, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 +  8), vx3, a1);
            a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 16), vx3, a2);
            a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 24), vx3, a3);
            a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 32), vx3, a4);
            a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 40), vx3, a5);
            a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 48), vx3, a6);
            a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p3 + 56), vx3, a7);
        }
        for (; col < m; ++col) {
            __m512d vx0 = _mm512_set1_pd(curX[col]);
            const double* p0 = panel + (size_t)col * lda + r0;
            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 +  0), vx0, a0);
            a1 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 +  8), vx0, a1);
            a2 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 16), vx0, a2);
            a3 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 24), vx0, a3);
            a4 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 32), vx0, a4);
            a5 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 40), vx0, a5);
            a6 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 48), vx0, a6);
            a7 = _mm512_fmadd_pd(_mm512_loadu_pd(p0 + 56), vx0, a7);
        }
        double* dst = outBuf + (r0 - m);
        _mm512_storeu_pd(dst +  0, a0); _mm512_storeu_pd(dst +  8, a1);
        _mm512_storeu_pd(dst + 16, a2); _mm512_storeu_pd(dst + 24, a3);
        _mm512_storeu_pd(dst + 32, a4); _mm512_storeu_pd(dst + 40, a5);
        _mm512_storeu_pd(dst + 48, a6); _mm512_storeu_pd(dst + 56, a7);
    }
    for (; r0 + 8 <= lda; r0 += 8) {
        __m512d a0 = _mm512_setzero_pd();
        for (int col = 0; col < m; ++col) {
            a0 = _mm512_fmadd_pd(_mm512_loadu_pd(panel + (size_t)col * lda + r0), _mm512_set1_pd(curX[col]), a0);
        }
        _mm512_storeu_pd(outBuf + (r0 - m), a0);
    }
    if (r0 < lda) {
        const int rem = lda - r0;
        __mmask8 mask = (__mmask8)((1u << rem) - 1u);
        __m512d a0 = _mm512_setzero_pd();
        for (int col = 0; col < m; ++col) {
            a0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, panel + (size_t)col * lda + r0), _mm512_set1_pd(curX[col]), a0);
        }
        _mm512_mask_storeu_pd(outBuf + (r0 - m), mask, a0);
    }
}

inline void L21TransGatherGemv1(int m, int lda, int rBeg, int rEnd,
                                const double* __restrict panel, const int32_t* __restrict rowIds,
                                const double* __restrict x, double* __restrict uBuf, double* __restrict wOut) noexcept {
    const int cnt = rEnd - rBeg;
    if (cnt <= 0) {
        std::memset(wOut, 0, (size_t)m * sizeof(double));
        return;
    }
    if (m == 1) {
        const double* c0 = panel + rBeg;
        double s0 = 0.0;
        for (int k = 0; k < cnt; ++k) s0 += c0[k] * x[rowIds[rBeg + k]];
        wOut[0] = s0;
        return;
    }
    if (m == 2) {
        const double* c0 = panel + rBeg;
        const double* c1 = panel + lda + rBeg;
        double s0 = 0.0, s1 = 0.0;
        for (int k = 0; k < cnt; ++k) {
            const double xv = x[rowIds[rBeg + k]];
            s0 += c0[k] * xv; s1 += c1[k] * xv;
        }
        wOut[0] = s0; wOut[1] = s1;
        return;
    }
    for (int k = 0; k < cnt; ++k) {
        if (k + 20 < cnt) PrefetchReadT0(&x[rowIds[rBeg + k + 20]]);
        uBuf[k] = x[rowIds[rBeg + k]];
    }
    int col = 0;
    for (; col + 8 <= m; col += 8) {
        const double* c0 = panel + (size_t)(col + 0) * lda + rBeg;
        const double* c1 = panel + (size_t)(col + 1) * lda + rBeg;
        const double* c2 = panel + (size_t)(col + 2) * lda + rBeg;
        const double* c3 = panel + (size_t)(col + 3) * lda + rBeg;
        const double* c4 = panel + (size_t)(col + 4) * lda + rBeg;
        const double* c5 = panel + (size_t)(col + 5) * lda + rBeg;
        const double* c6 = panel + (size_t)(col + 6) * lda + rBeg;
        const double* c7 = panel + (size_t)(col + 7) * lda + rBeg;

        __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
        __m512d s2 = _mm512_setzero_pd(), s3 = _mm512_setzero_pd();
        __m512d s4 = _mm512_setzero_pd(), s5 = _mm512_setzero_pd();
        __m512d s6 = _mm512_setzero_pd(), s7 = _mm512_setzero_pd();

        int k = 0;
        for (; k + 8 <= cnt; k += 8) {
            __m512d vu = _mm512_load_pd(uBuf + k);
            s0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0 + k), vu, s0);
            s1 = _mm512_fmadd_pd(_mm512_loadu_pd(c1 + k), vu, s1);
            s2 = _mm512_fmadd_pd(_mm512_loadu_pd(c2 + k), vu, s2);
            s3 = _mm512_fmadd_pd(_mm512_loadu_pd(c3 + k), vu, s3);
            s4 = _mm512_fmadd_pd(_mm512_loadu_pd(c4 + k), vu, s4);
            s5 = _mm512_fmadd_pd(_mm512_loadu_pd(c5 + k), vu, s5);
            s6 = _mm512_fmadd_pd(_mm512_loadu_pd(c6 + k), vu, s6);
            s7 = _mm512_fmadd_pd(_mm512_loadu_pd(c7 + k), vu, s7);
        }
        if (k < cnt) {
            __mmask8 mask = (__mmask8)((1u << (cnt - k)) - 1u);
            __m512d vu = _mm512_maskz_load_pd(mask, uBuf + k);
            s0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c0 + k), vu, s0);
            s1 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c1 + k), vu, s1);
            s2 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c2 + k), vu, s2);
            s3 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c3 + k), vu, s3);
            s4 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c4 + k), vu, s4);
            s5 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c5 + k), vu, s5);
            s6 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c6 + k), vu, s6);
            s7 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c7 + k), vu, s7);
        }
        wOut[col + 0] = _mm512_reduce_add_pd(s0); wOut[col + 1] = _mm512_reduce_add_pd(s1);
        wOut[col + 2] = _mm512_reduce_add_pd(s2); wOut[col + 3] = _mm512_reduce_add_pd(s3);
        wOut[col + 4] = _mm512_reduce_add_pd(s4); wOut[col + 5] = _mm512_reduce_add_pd(s5);
        wOut[col + 6] = _mm512_reduce_add_pd(s6); wOut[col + 7] = _mm512_reduce_add_pd(s7);
    }
    for (; col + 4 <= m; col += 4) {
        const double* c0 = panel + (size_t)(col + 0) * lda + rBeg;
        const double* c1 = c0 + lda, *c2 = c1 + lda, *c3 = c2 + lda;
        __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
        __m512d s2 = _mm512_setzero_pd(), s3 = _mm512_setzero_pd();
        int k = 0;
        for (; k + 8 <= cnt; k += 8) {
            __m512d vu = _mm512_load_pd(uBuf + k);
            s0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0 + k), vu, s0);
            s1 = _mm512_fmadd_pd(_mm512_loadu_pd(c1 + k), vu, s1);
            s2 = _mm512_fmadd_pd(_mm512_loadu_pd(c2 + k), vu, s2);
            s3 = _mm512_fmadd_pd(_mm512_loadu_pd(c3 + k), vu, s3);
        }
        if (k < cnt) {
            __mmask8 mask = (__mmask8)((1u << (cnt - k)) - 1u);
            __m512d vu = _mm512_maskz_load_pd(mask, uBuf + k);
            s0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c0 + k), vu, s0);
            s1 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c1 + k), vu, s1);
            s2 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c2 + k), vu, s2);
            s3 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c3 + k), vu, s3);
        }
        wOut[col + 0] = _mm512_reduce_add_pd(s0); wOut[col + 1] = _mm512_reduce_add_pd(s1);
        wOut[col + 2] = _mm512_reduce_add_pd(s2); wOut[col + 3] = _mm512_reduce_add_pd(s3);
    }
    for (; col < m; ++col) {
        const double* c0 = panel + (size_t)col * lda + rBeg;
        __m512d s0 = _mm512_setzero_pd();
        int k = 0;
        for (; k + 8 <= cnt; k += 8) s0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0 + k), _mm512_load_pd(uBuf + k), s0);
        double d0 = _mm512_reduce_add_pd(s0);
        for (; k < cnt; ++k) d0 += c0[k] * uBuf[k];
        wOut[col] = d0;
    }
}

inline void ForwardDiagMulti(int bj, int m, int lda, int nRhs,
                             const NcsLdlFactorData& f, const double* __restrict panel,
                             int swapBeg, int swapEnd, int p2x2Beg, int p2x2End,
                             double* __restrict curX, double* __restrict w) noexcept {
    for (int s = swapBeg; s < swapEnd; ++s) {
        double* r1 = curX + (size_t)f.swaps[2 * s] * nRhs;
        double* r2 = curX + (size_t)f.swaps[2 * s + 1] * nRhs;
        for (int c = 0; c < nRhs; ++c) std::swap(r1[c], r2[c]);
    }
    std::memcpy(w, curX, (size_t)m * nRhs * sizeof(double));
    int col = 0;
    for (; col + 4 <= m; col += 4) {
        const double* c0 = panel + (size_t)(col + 0) * lda;
        const double* c1 = c0 + lda, *c2 = c1 + lda, *c3 = c2 + lda;
        double* wc0 = w + (size_t)(col + 0) * nRhs;
        double* wc1 = w + (size_t)(col + 1) * nRhs;
        double* wc2 = w + (size_t)(col + 2) * nRhs;
        double* wc3 = w + (size_t)(col + 3) * nRhs;
        const __m512d vl10 = _mm512_set1_pd(c0[col + 1]);
        const __m512d vl20 = _mm512_set1_pd(c0[col + 2]), vl21 = _mm512_set1_pd(c1[col + 2]);
        const __m512d vl30 = _mm512_set1_pd(c0[col + 3]), vl31 = _mm512_set1_pd(c1[col + 3]), vl32 = _mm512_set1_pd(c2[col + 3]);
        for (int c = 0; c < nRhs; c += 8) {
            const int cRem = std::min(8, nRhs - c);
            const __mmask8 mask = (cRem == 8) ? 0xFF : (__mmask8)((1u << cRem) - 1u);
            __m512d vw0 = _mm512_maskz_loadu_pd(mask, wc0 + c);
            __m512d vw1 = _mm512_fnmadd_pd(vl10, vw0, _mm512_maskz_loadu_pd(mask, wc1 + c));
            __m512d vw2 = _mm512_fnmadd_pd(vl21, vw1, _mm512_fnmadd_pd(vl20, vw0, _mm512_maskz_loadu_pd(mask, wc2 + c)));
            __m512d vw3 = _mm512_fnmadd_pd(vl32, vw2, _mm512_fnmadd_pd(vl31, vw1, _mm512_fnmadd_pd(vl30, vw0, _mm512_maskz_loadu_pd(mask, wc3 + c))));
            _mm512_mask_storeu_pd(wc1 + c, mask, vw1);
            _mm512_mask_storeu_pd(wc2 + c, mask, vw2);
            _mm512_mask_storeu_pd(wc3 + c, mask, vw3);
            for (int row = col + 4; row < m; ++row) {
                double* wr = w + (size_t)row * nRhs + c;
                __m512d vwr = _mm512_maskz_loadu_pd(mask, wr);
                vwr = _mm512_fnmadd_pd(_mm512_set1_pd(c0[row]), vw0, vwr);
                vwr = _mm512_fnmadd_pd(_mm512_set1_pd(c1[row]), vw1, vwr);
                vwr = _mm512_fnmadd_pd(_mm512_set1_pd(c2[row]), vw2, vwr);
                vwr = _mm512_fnmadd_pd(_mm512_set1_pd(c3[row]), vw3, vwr);
                _mm512_mask_storeu_pd(wr, mask, vwr);
            }
        }
    }
    for (; col < m; ++col) {
        const double* lCol = panel + (size_t)col * lda;
        const double* wCol = w + (size_t)col * nRhs;
        for (int row = col + 1; row < m; ++row) {
            const double lij = lCol[row];
            if (lij == 0.0) continue;
            double* wRow = w + (size_t)row * nRhs;
            __m512d vl = _mm512_set1_pd(lij);
            for (int c = 0; c < nRhs; c += 8) {
                const int cRem = std::min(8, nRhs - c);
                const __mmask8 mask = (cRem == 8) ? 0xFF : (__mmask8)((1u << cRem) - 1u);
                __m512d vw = _mm512_maskz_loadu_pd(mask, wRow + c);
                vw = _mm512_fnmadd_pd(vl, _mm512_maskz_loadu_pd(mask, wCol + c), vw);
                _mm512_mask_storeu_pd(wRow + c, mask, vw);
            }
        }
    }
    for (int i = 0; i < m; ++i) {
        const __m512d vdi = _mm512_set1_pd(f.diagInv[bj + i]);
        double* xi = curX + (size_t)i * nRhs;
        const double* wi = w + (size_t)i * nRhs;
        for (int c = 0; c < nRhs; c += 8) {
            const int cRem = std::min(8, nRhs - c);
            const __mmask8 mask = (cRem == 8) ? 0xFF : (__mmask8)((1u << cRem) - 1u);
            _mm512_mask_storeu_pd(xi + c, mask, _mm512_mul_pd(vdi, _mm512_maskz_loadu_pd(mask, wi + c)));
        }
    }
    for (int k = p2x2Beg; k < p2x2End; ++k) {
        const int j2 = f.row2x2[k] - bj;
        const __m512d vq = _mm512_set1_pd(f.q2x2[k]);
        double* x0 = curX + (size_t)j2 * nRhs;
        double* x1 = curX + (size_t)(j2 + 1) * nRhs;
        const double* w0 = w + (size_t)j2 * nRhs;
        const double* w1 = w + (size_t)(j2 + 1) * nRhs;
        for (int c = 0; c < nRhs; c += 8) {
            const int cRem = std::min(8, nRhs - c);
            const __mmask8 mask = (cRem == 8) ? 0xFF : (__mmask8)((1u << cRem) - 1u);
            _mm512_mask_storeu_pd(x0 + c, mask, _mm512_fmadd_pd(vq, _mm512_maskz_loadu_pd(mask, w1 + c), _mm512_maskz_loadu_pd(mask, x0 + c)));
            _mm512_mask_storeu_pd(x1 + c, mask, _mm512_fmadd_pd(vq, _mm512_maskz_loadu_pd(mask, w0 + c), _mm512_maskz_loadu_pd(mask, x1 + c)));
        }
    }
}

template <int Mode>
void L21GemmScatterMulti(int m, int lda, int rBeg, int rEnd, int nRhs,
                         const double* __restrict panel, const double* __restrict curX,
                         const int32_t* __restrict rowIds, double* __restrict yP,
                         int colHi, const int32_t* __restrict colToTop,
                         double* __restrict topBuf, int& topDirtyLo, int& topDirtyHi) noexcept {
    if (rBeg >= rEnd) return;
    for (int c0 = 0; c0 < nRhs; c0 += 8) {
        const int cRem = std::min(8, nRhs - c0);
        const __mmask8 cMask = (cRem == 8) ? 0xFF : (__mmask8)((1u << cRem) - 1u);
        int r0 = rBeg;
        for (; r0 + 8 <= rEnd; r0 += 8) {
            __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
            __m512d a2 = _mm512_setzero_pd(), a3 = _mm512_setzero_pd();
            __m512d a4 = _mm512_setzero_pd(), a5 = _mm512_setzero_pd();
            __m512d a6 = _mm512_setzero_pd(), a7 = _mm512_setzero_pd();
            for (int col = 0; col < m; ++col) {
                __m512d vx = _mm512_maskz_loadu_pd(cMask, curX + (size_t)col * nRhs + c0);
                const double* p = panel + (size_t)col * lda + r0;
                a0 = _mm512_fmadd_pd(_mm512_set1_pd(p[0]), vx, a0);
                a1 = _mm512_fmadd_pd(_mm512_set1_pd(p[1]), vx, a1);
                a2 = _mm512_fmadd_pd(_mm512_set1_pd(p[2]), vx, a2);
                a3 = _mm512_fmadd_pd(_mm512_set1_pd(p[3]), vx, a3);
                a4 = _mm512_fmadd_pd(_mm512_set1_pd(p[4]), vx, a4);
                a5 = _mm512_fmadd_pd(_mm512_set1_pd(p[5]), vx, a5);
                a6 = _mm512_fmadd_pd(_mm512_set1_pd(p[6]), vx, a6);
                a7 = _mm512_fmadd_pd(_mm512_set1_pd(p[7]), vx, a7);
            }
            alignas(64) double out[8][8];
            _mm512_store_pd(out[0], a0); _mm512_store_pd(out[1], a1);
            _mm512_store_pd(out[2], a2); _mm512_store_pd(out[3], a3);
            _mm512_store_pd(out[4], a4); _mm512_store_pd(out[5], a5);
            _mm512_store_pd(out[6], a6); _mm512_store_pd(out[7], a7);
            for (int k = 0; k < 8; ++k) {
                const int row = rowIds[r0 + k];
                if constexpr (Mode == 0) {
                    double* dst = yP + (size_t)row * nRhs + c0;
                    _mm512_mask_storeu_pd(dst, cMask, _mm512_sub_pd(_mm512_maskz_loadu_pd(cMask, dst), _mm512_load_pd(out[k])));
                } else if constexpr (Mode == 1) {
                    if (row < colHi) {
                        double* dst = yP + (size_t)row * nRhs + c0;
                        _mm512_mask_storeu_pd(dst, cMask, _mm512_sub_pd(_mm512_maskz_loadu_pd(cMask, dst), _mm512_load_pd(out[k])));
                    } else {
                        int tc = colToTop[row];
                        if (tc < topDirtyLo) topDirtyLo = tc;
                        if (tc > topDirtyHi) topDirtyHi = tc;
                        double* dst = topBuf + (size_t)tc * nRhs + c0;
                        _mm512_mask_storeu_pd(dst, cMask, _mm512_add_pd(_mm512_maskz_loadu_pd(cMask, dst), _mm512_load_pd(out[k])));
                    }
                } else if constexpr (Mode == 2) {
                    double* dst = yP + (size_t)row * nRhs + c0;
                    if (row < colHi) {
                        _mm512_mask_storeu_pd(dst, cMask, _mm512_sub_pd(_mm512_maskz_loadu_pd(cMask, dst), _mm512_load_pd(out[k])));
                    } else {
                        for (int c = 0; c < cRem; ++c) AtomicSubDouble(dst + c, out[k][c]);
                    }
                } else {
                    double* dst = yP + (size_t)row * nRhs + c0;
                    for (int c = 0; c < cRem; ++c) AtomicSubDouble(dst + c, out[k][c]);
                }
            }
        }
        for (; r0 < rEnd; ++r0) {
            __m512d a0 = _mm512_setzero_pd();
            for (int col = 0; col < m; ++col) {
                __m512d vx = _mm512_maskz_loadu_pd(cMask, curX + (size_t)col * nRhs + c0);
                a0 = _mm512_fmadd_pd(_mm512_set1_pd(panel[(size_t)col * lda + r0]), vx, a0);
            }
            alignas(64) double out0[8];
            _mm512_store_pd(out0, a0);
            const int row = rowIds[r0];
            if constexpr (Mode == 0) {
                double* dst = yP + (size_t)row * nRhs + c0;
                _mm512_mask_storeu_pd(dst, cMask, _mm512_sub_pd(_mm512_maskz_loadu_pd(cMask, dst), a0));
            } else if constexpr (Mode == 1) {
                if (row < colHi) {
                    double* dst = yP + (size_t)row * nRhs + c0;
                    _mm512_mask_storeu_pd(dst, cMask, _mm512_sub_pd(_mm512_maskz_loadu_pd(cMask, dst), a0));
                } else {
                    int tc = colToTop[row];
                    if (tc < topDirtyLo) topDirtyLo = tc;
                    if (tc > topDirtyHi) topDirtyHi = tc;
                    double* dst = topBuf + (size_t)tc * nRhs + c0;
                    _mm512_mask_storeu_pd(dst, cMask, _mm512_add_pd(_mm512_maskz_loadu_pd(cMask, dst), a0));
                }
            } else if constexpr (Mode == 2) {
                double* dst = yP + (size_t)row * nRhs + c0;
                if (row < colHi) _mm512_mask_storeu_pd(dst, cMask, _mm512_sub_pd(_mm512_maskz_loadu_pd(cMask, dst), a0));
                else for (int c = 0; c < cRem; ++c) AtomicSubDouble(dst + c, out0[c]);
            } else {
                double* dst = yP + (size_t)row * nRhs + c0;
                for (int c = 0; c < cRem; ++c) AtomicSubDouble(dst + c, out0[c]);
            }
        }
    }
}

inline void L21GemmToBufMulti(int m, int lda, int nRhs,
                              const double* __restrict panel, const double* __restrict curX,
                              double* __restrict outBuf) noexcept {
    if (lda <= m) return;
    for (int c0 = 0; c0 < nRhs; c0 += 8) {
        const int cRem = std::min(8, nRhs - c0);
        const __mmask8 cMask = (cRem == 8) ? 0xFF : (__mmask8)((1u << cRem) - 1u);
        int r0 = m;
        for (; r0 + 8 <= lda; r0 += 8) {
            __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
            __m512d a2 = _mm512_setzero_pd(), a3 = _mm512_setzero_pd();
            __m512d a4 = _mm512_setzero_pd(), a5 = _mm512_setzero_pd();
            __m512d a6 = _mm512_setzero_pd(), a7 = _mm512_setzero_pd();
            for (int col = 0; col < m; ++col) {
                __m512d vx = _mm512_maskz_loadu_pd(cMask, curX + (size_t)col * nRhs + c0);
                const double* p = panel + (size_t)col * lda + r0;
                a0 = _mm512_fmadd_pd(_mm512_set1_pd(p[0]), vx, a0);
                a1 = _mm512_fmadd_pd(_mm512_set1_pd(p[1]), vx, a1);
                a2 = _mm512_fmadd_pd(_mm512_set1_pd(p[2]), vx, a2);
                a3 = _mm512_fmadd_pd(_mm512_set1_pd(p[3]), vx, a3);
                a4 = _mm512_fmadd_pd(_mm512_set1_pd(p[4]), vx, a4);
                a5 = _mm512_fmadd_pd(_mm512_set1_pd(p[5]), vx, a5);
                a6 = _mm512_fmadd_pd(_mm512_set1_pd(p[6]), vx, a6);
                a7 = _mm512_fmadd_pd(_mm512_set1_pd(p[7]), vx, a7);
            }
            const size_t base = (size_t)(r0 - m) * nRhs + c0;
            _mm512_mask_storeu_pd(outBuf + base + (size_t)0 * nRhs, cMask, a0);
            _mm512_mask_storeu_pd(outBuf + base + (size_t)1 * nRhs, cMask, a1);
            _mm512_mask_storeu_pd(outBuf + base + (size_t)2 * nRhs, cMask, a2);
            _mm512_mask_storeu_pd(outBuf + base + (size_t)3 * nRhs, cMask, a3);
            _mm512_mask_storeu_pd(outBuf + base + (size_t)4 * nRhs, cMask, a4);
            _mm512_mask_storeu_pd(outBuf + base + (size_t)5 * nRhs, cMask, a5);
            _mm512_mask_storeu_pd(outBuf + base + (size_t)6 * nRhs, cMask, a6);
            _mm512_mask_storeu_pd(outBuf + base + (size_t)7 * nRhs, cMask, a7);
        }
        for (; r0 < lda; ++r0) {
            __m512d a0 = _mm512_setzero_pd();
            for (int col = 0; col < m; ++col) {
                __m512d vx = _mm512_maskz_loadu_pd(cMask, curX + (size_t)col * nRhs + c0);
                a0 = _mm512_fmadd_pd(_mm512_set1_pd(panel[(size_t)col * lda + r0]), vx, a0);
            }
            _mm512_mask_storeu_pd(outBuf + (size_t)(r0 - m) * nRhs + c0, cMask, a0);
        }
    }
}

inline void L21TransGatherGemmMulti(int m, int lda, int rBeg, int rEnd, int nRhs,
                                    const double* __restrict panel, const int32_t* __restrict rowIds,
                                    const double* __restrict yP, double* __restrict uBuf,
                                    double* __restrict wOut) noexcept {
    const int cnt = rEnd - rBeg;
    std::memset(wOut, 0, (size_t)m * nRhs * sizeof(double));
    if (cnt <= 0) return;
    for (int k = 0; k < cnt; ++k) {
        if (k + 12 < cnt) PrefetchReadT0(yP + (size_t)rowIds[rBeg + k + 12] * nRhs);
        std::memcpy(uBuf + (size_t)k * nRhs, yP + (size_t)rowIds[rBeg + k] * nRhs, (size_t)nRhs * sizeof(double));
    }
    for (int c0 = 0; c0 < nRhs; c0 += 8) {
        const int cRem = std::min(8, nRhs - c0);
        const __mmask8 cMask = (cRem == 8) ? 0xFF : (__mmask8)((1u << cRem) - 1u);
        int col = 0;
        for (; col + 4 <= m; col += 4) {
            const double* l0 = panel + (size_t)(col + 0) * lda + rBeg;
            const double* l1 = l0 + lda, *l2 = l1 + lda, *l3 = l2 + lda;
            __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
            __m512d s2 = _mm512_setzero_pd(), s3 = _mm512_setzero_pd();
            for (int k = 0; k < cnt; ++k) {
                __m512d vu = _mm512_maskz_loadu_pd(cMask, uBuf + (size_t)k * nRhs + c0);
                s0 = _mm512_fmadd_pd(_mm512_set1_pd(l0[k]), vu, s0);
                s1 = _mm512_fmadd_pd(_mm512_set1_pd(l1[k]), vu, s1);
                s2 = _mm512_fmadd_pd(_mm512_set1_pd(l2[k]), vu, s2);
                s3 = _mm512_fmadd_pd(_mm512_set1_pd(l3[k]), vu, s3);
            }
            _mm512_mask_storeu_pd(wOut + (size_t)(col + 0) * nRhs + c0, cMask, s0);
            _mm512_mask_storeu_pd(wOut + (size_t)(col + 1) * nRhs + c0, cMask, s1);
            _mm512_mask_storeu_pd(wOut + (size_t)(col + 2) * nRhs + c0, cMask, s2);
            _mm512_mask_storeu_pd(wOut + (size_t)(col + 3) * nRhs + c0, cMask, s3);
        }
        for (; col < m; ++col) {
            const double* l0 = panel + (size_t)col * lda + rBeg;
            __m512d s0 = _mm512_setzero_pd();
            for (int k = 0; k < cnt; ++k) {
                __m512d vu = _mm512_maskz_loadu_pd(cMask, uBuf + (size_t)k * nRhs + c0);
                s0 = _mm512_fmadd_pd(_mm512_set1_pd(l0[k]), vu, s0);
            }
            _mm512_mask_storeu_pd(wOut + (size_t)col * nRhs + c0, cMask, s0);
        }
    }
}

inline void BackwardDiagMulti(int bj, int m, int lda, int nRhs, bool applyUpdate,
                              const NcsLdlFactorData& f, const double* __restrict panel,
                              int swapBeg, int swapEnd, int p2x2Beg, int p2x2End,
                              double* __restrict curX, const double* __restrict w) noexcept {
    if (applyUpdate) {
        for (int i = 0; i < m; ++i) {
            const __m512d vdi = _mm512_set1_pd(f.diagInv[bj + i]);
            double* xi = curX + (size_t)i * nRhs;
            const double* wi = w + (size_t)i * nRhs;
            for (int c = 0; c < nRhs; c += 8) {
                const int cRem = std::min(8, nRhs - c);
                const __mmask8 mask = (cRem == 8) ? 0xFF : (__mmask8)((1u << cRem) - 1u);
                _mm512_mask_storeu_pd(xi + c, mask, _mm512_fnmadd_pd(vdi, _mm512_maskz_loadu_pd(mask, wi + c), _mm512_maskz_loadu_pd(mask, xi + c)));
            }
        }
        for (int k = p2x2Beg; k < p2x2End; ++k) {
            const int j2 = f.row2x2[k] - bj;
            const __m512d vq = _mm512_set1_pd(f.q2x2[k]);
            double* x0 = curX + (size_t)j2 * nRhs;
            double* x1 = curX + (size_t)(j2 + 1) * nRhs;
            const double* w0 = w + (size_t)j2 * nRhs;
            const double* w1 = w + (size_t)(j2 + 1) * nRhs;
            for (int c = 0; c < nRhs; c += 8) {
                const int cRem = std::min(8, nRhs - c);
                const __mmask8 mask = (cRem == 8) ? 0xFF : (__mmask8)((1u << cRem) - 1u);
                _mm512_mask_storeu_pd(x0 + c, mask, _mm512_fnmadd_pd(vq, _mm512_maskz_loadu_pd(mask, w1 + c), _mm512_maskz_loadu_pd(mask, x0 + c)));
                _mm512_mask_storeu_pd(x1 + c, mask, _mm512_fnmadd_pd(vq, _mm512_maskz_loadu_pd(mask, w0 + c), _mm512_maskz_loadu_pd(mask, x1 + c)));
            }
        }
    }
    int col = m - 1;
    for (; col >= 3; col -= 4) {
        const int c3i = col, c2i = col - 1, c1i = col - 2, c0i = col - 3;
        const double* c0 = panel + (size_t)c0i * lda;
        const double* c1 = c0 + lda, *c2 = c1 + lda, *c3 = c2 + lda;
        double* x0 = curX + (size_t)c0i * nRhs;
        double* x1 = curX + (size_t)c1i * nRhs;
        double* x2 = curX + (size_t)c2i * nRhs;
        double* x3 = curX + (size_t)c3i * nRhs;
        const __m512d vl23 = _mm512_set1_pd(c2[c3i]);
        const __m512d vl13 = _mm512_set1_pd(c1[c3i]), vl12 = _mm512_set1_pd(c1[c2i]);
        const __m512d vl03 = _mm512_set1_pd(c0[c3i]), vl02 = _mm512_set1_pd(c0[c2i]), vl01 = _mm512_set1_pd(c0[c1i]);
        for (int c = 0; c < nRhs; c += 8) {
            const int cRem = std::min(8, nRhs - c);
            const __mmask8 mask = (cRem == 8) ? 0xFF : (__mmask8)((1u << cRem) - 1u);
            __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
            __m512d s2 = _mm512_setzero_pd(), s3 = _mm512_setzero_pd();
            for (int row = c3i + 1; row < m; ++row) {
                __m512d vx = _mm512_maskz_loadu_pd(mask, curX + (size_t)row * nRhs + c);
                s0 = _mm512_fmadd_pd(_mm512_set1_pd(c0[row]), vx, s0);
                s1 = _mm512_fmadd_pd(_mm512_set1_pd(c1[row]), vx, s1);
                s2 = _mm512_fmadd_pd(_mm512_set1_pd(c2[row]), vx, s2);
                s3 = _mm512_fmadd_pd(_mm512_set1_pd(c3[row]), vx, s3);
            }
            __m512d vx3 = _mm512_sub_pd(_mm512_maskz_loadu_pd(mask, x3 + c), s3);
            __m512d vx2 = _mm512_fnmadd_pd(vl23, vx3, _mm512_sub_pd(_mm512_maskz_loadu_pd(mask, x2 + c), s2));
            __m512d vx1 = _mm512_fnmadd_pd(vl12, vx2, _mm512_fnmadd_pd(vl13, vx3, _mm512_sub_pd(_mm512_maskz_loadu_pd(mask, x1 + c), s1)));
            __m512d vx0 = _mm512_fnmadd_pd(vl01, vx1, _mm512_fnmadd_pd(vl02, vx2, _mm512_fnmadd_pd(vl03, vx3, _mm512_sub_pd(_mm512_maskz_loadu_pd(mask, x0 + c), s0))));
            _mm512_mask_storeu_pd(x3 + c, mask, vx3);
            _mm512_mask_storeu_pd(x2 + c, mask, vx2);
            _mm512_mask_storeu_pd(x1 + c, mask, vx1);
            _mm512_mask_storeu_pd(x0 + c, mask, vx0);
        }
    }
    for (; col >= 0; --col) {
        const double* lCol = panel + (size_t)col * lda;
        double* xCol = curX + (size_t)col * nRhs;
        for (int row = col + 1; row < m; ++row) {
            const double lij = lCol[row];
            if (lij == 0.0) continue;
            const double* xRow = curX + (size_t)row * nRhs;
            __m512d vl = _mm512_set1_pd(lij);
            for (int c = 0; c < nRhs; c += 8) {
                const int cRem = std::min(8, nRhs - c);
                const __mmask8 mask = (cRem == 8) ? 0xFF : (__mmask8)((1u << cRem) - 1u);
                __m512d vx = _mm512_maskz_loadu_pd(mask, xCol + c);
                vx = _mm512_fnmadd_pd(vl, _mm512_maskz_loadu_pd(mask, xRow + c), vx);
                _mm512_mask_storeu_pd(xCol + c, mask, vx);
            }
        }
    }
    for (int s = swapEnd - 1; s >= swapBeg; --s) {
        double* r1 = curX + (size_t)f.swaps[2 * s] * nRhs;
        double* r2 = curX + (size_t)f.swaps[2 * s + 1] * nRhs;
        for (int c = 0; c < nRhs; ++c) std::swap(r1[c], r2[c]);
    }
}

inline void ApplyPullMulti(int pBeg, int pEnd, int nRhs,
                           const PullSegment* __restrict pullSegs,
                           const int32_t* __restrict supRowIds,
                           const double* __restrict sendBuf,
                           double* __restrict yP) noexcept {
    for (int p = pBeg; p < pEnd; ++p) {
        const PullSegment& seg = pullSegs[p];
        const double* __restrict sBase = sendBuf + (size_t)seg.sendRowPos * nRhs;
        const int32_t* __restrict rPtr = supRowIds + seg.rowPos;
        const int len = seg.len;
        for (int k = 0; k < len; ++k) {
            double* __restrict dst = yP + (size_t)rPtr[k] * nRhs;
            const double* __restrict src = sBase + (size_t)k * nRhs;
            int c = 0;
            for (; c + 8 <= nRhs; c += 8) {
                _mm512_storeu_pd(dst + c, _mm512_sub_pd(_mm512_loadu_pd(dst + c), _mm512_loadu_pd(src + c)));
            }
            if (c < nRhs) {
                __mmask8 mask = (__mmask8)((1u << (nRhs - c)) - 1u);
                __m512d vd = _mm512_maskz_loadu_pd(mask, dst + c);
                vd = _mm512_sub_pd(vd, _mm512_maskz_loadu_pd(mask, src + c));
                _mm512_mask_storeu_pd(dst + c, mask, vd);
            }
        }
    }
}

inline void BackupAndAxpy(int64_t len, double* __restrict sol,
                          double* __restrict prev, const double* __restrict corr) noexcept {
    int64_t i = 0;
    if (prev) {
        for (; i + 8 <= len; i += 8) {
            __m512d vs = _mm512_loadu_pd(sol + i);
            _mm512_storeu_pd(prev + i, vs);
            _mm512_storeu_pd(sol + i, _mm512_add_pd(vs, _mm512_loadu_pd(corr + i)));
        }
        if (i < len) {
            __mmask8 mask = (__mmask8)((1u << (len - i)) - 1u);
            __m512d vs = _mm512_maskz_loadu_pd(mask, sol + i);
            _mm512_mask_storeu_pd(prev + i, mask, vs);
            _mm512_mask_storeu_pd(sol + i, mask, _mm512_add_pd(vs, _mm512_maskz_loadu_pd(mask, corr + i)));
        }
    } else {
        for (; i + 8 <= len; i += 8) {
            _mm512_storeu_pd(sol + i, _mm512_add_pd(_mm512_loadu_pd(sol + i), _mm512_loadu_pd(corr + i)));
        }
        for (; i < len; ++i) sol[i] += corr[i];
    }
}

} // namespace k_avx512
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC pop_options
#endif

inline SimdKernels MakeAvx512Table() noexcept {
    return SimdKernels{
        "x86-avx512f",
        k_avx512::UnitLowerTrsv1,
        k_avx512::UnitLowerTransTrsv1,
        {k_avx512::L21GemvScatter1<0>, k_avx512::L21GemvScatter1<1>, k_avx512::L21GemvScatter1<2>, k_avx512::L21GemvScatter1<3>},
        k_avx512::L21GemvToBuf1,
        k_avx512::L21TransGatherGemv1,
        k_avx512::ForwardDiagMulti,
        {k_avx512::L21GemmScatterMulti<0>, k_avx512::L21GemmScatterMulti<1>, k_avx512::L21GemmScatterMulti<2>, k_avx512::L21GemmScatterMulti<3>},
        k_avx512::L21GemmToBufMulti,
        k_avx512::L21TransGatherGemmMulti,
        k_avx512::BackwardDiagMulti,
        k_avx512::ApplyPullMulti,
        k_avx512::BackupAndAxpy
    };
}
#endif // __x86_64__

#if defined(__aarch64__) || defined(_M_ARM64)
// ============================================================================
// 4. ARM64 (aarch64) ASIMD / NEON Backend (Kunpeng 920 / Graviton / Apple M)
// ============================================================================
namespace k_neon {

inline void UnitLowerTrsv1(int m, const double* __restrict panel, int lda, double* __restrict w) noexcept {
    int col = 0;
    for (; col + 4 <= m; col += 4) {
        const double* c0 = panel + (size_t)(col + 0) * lda;
        const double* c1 = panel + (size_t)(col + 1) * lda;
        const double* c2 = panel + (size_t)(col + 2) * lda;
        const double* c3 = panel + (size_t)(col + 3) * lda;

        double w0 = w[col + 0];
        double w1 = w[col + 1] - c0[col + 1] * w0;
        double w2 = w[col + 2] - c0[col + 2] * w0 - c1[col + 2] * w1;
        double w3 = w[col + 3] - c0[col + 3] * w0 - c1[col + 3] * w1 - c2[col + 3] * w2;
        w[col + 1] = w1;
        w[col + 2] = w2;
        w[col + 3] = w3;

        float64x2_t vw0 = vdupq_n_f64(w0);
        float64x2_t vw1 = vdupq_n_f64(w1);
        float64x2_t vw2 = vdupq_n_f64(w2);
        float64x2_t vw3 = vdupq_n_f64(w3);

        int row = col + 4;
        for (; row + 2 <= m; row += 2) {
            float64x2_t vw = vld1q_f64(w + row);
            vw = vfmsq_f64(vw, vld1q_f64(c0 + row), vw0);
            vw = vfmsq_f64(vw, vld1q_f64(c1 + row), vw1);
            vw = vfmsq_f64(vw, vld1q_f64(c2 + row), vw2);
            vw = vfmsq_f64(vw, vld1q_f64(c3 + row), vw3);
            vst1q_f64(w + row, vw);
        }
        if (row < m) {
            w[row] -= (c0[row] * w0 + c1[row] * w1 + c2[row] * w2 + c3[row] * w3);
        }
    }
    for (; col < m; ++col) {
        const double wc = w[col];
        if (wc == 0.0) continue;
        const double* c0 = panel + (size_t)col * lda;
        float64x2_t vwc = vdupq_n_f64(wc);
        int row = col + 1;
        for (; row + 2 <= m; row += 2) {
            vst1q_f64(w + row, vfmsq_f64(vld1q_f64(w + row), vld1q_f64(c0 + row), vwc));
        }
        if (row < m) w[row] -= c0[row] * wc;
    }
}

inline void UnitLowerTransTrsv1(int m, const double* __restrict panel, int lda, double* __restrict x) noexcept {
    int col = m - 1;
    for (; col >= 3; col -= 4) {
        const int c3i = col, c2i = col - 1, c1i = col - 2, c0i = col - 3;
        const double* c0 = panel + (size_t)c0i * lda;
        const double* c1 = panel + (size_t)c1i * lda;
        const double* c2 = panel + (size_t)c2i * lda;
        const double* c3 = panel + (size_t)c3i * lda;

        float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
        float64x2_t s2 = vdupq_n_f64(0.0), s3 = vdupq_n_f64(0.0);
        int row = c3i + 1;
        for (; row + 2 <= m; row += 2) {
            float64x2_t vx = vld1q_f64(x + row);
            s0 = vfmaq_f64(s0, vld1q_f64(c0 + row), vx);
            s1 = vfmaq_f64(s1, vld1q_f64(c1 + row), vx);
            s2 = vfmaq_f64(s2, vld1q_f64(c2 + row), vx);
            s3 = vfmaq_f64(s3, vld1q_f64(c3 + row), vx);
        }
        double d0 = vaddvq_f64(s0), d1 = vaddvq_f64(s1);
        double d2 = vaddvq_f64(s2), d3 = vaddvq_f64(s3);
        if (row < m) {
            const double xr = x[row];
            d0 += c0[row] * xr; d1 += c1[row] * xr; d2 += c2[row] * xr; d3 += c3[row] * xr;
        }
        double x3 = x[c3i] - d3; x[c3i] = x3;
        double x2 = x[c2i] - d2 - c2[c3i] * x3; x[c2i] = x2;
        double x1 = x[c1i] - d1 - c1[c3i] * x3 - c1[c2i] * x2; x[c1i] = x1;
        double x0 = x[c0i] - d0 - c0[c3i] * x3 - c0[c2i] * x2 - c0[c1i] * x1; x[c0i] = x0;
    }
    for (; col >= 0; --col) {
        const double* c0 = panel + (size_t)col * lda;
        float64x2_t s0 = vdupq_n_f64(0.0);
        int row = col + 1;
        for (; row + 2 <= m; row += 2) s0 = vfmaq_f64(s0, vld1q_f64(c0 + row), vld1q_f64(x + row));
        double d0 = vaddvq_f64(s0);
        if (row < m) d0 += c0[row] * x[row];
        x[col] -= d0;
    }
}

template <int Mode>
void L21GemvScatter1(int m, int lda, int rBeg, int rEnd,
                     const double* __restrict panel, const double* __restrict curX,
                     const int32_t* __restrict rowIds, double* __restrict x,
                     int colHi, const int32_t* __restrict colToTop,
                     double* __restrict topBuf, int& topDirtyLo, int& topDirtyHi) noexcept {
    if (rBeg >= rEnd) return;
    if (HandleSmallML21Scatter1<Mode>(m, lda, rBeg, rEnd, panel, curX, rowIds, x, colHi, colToTop, topBuf, topDirtyLo, topDirtyHi)) {
        return;
    }
    alignas(64) double tmp[16];
    int r0 = rBeg;
    // 16-row x 4-column register-blocked ARM64 NEON kernel (8 accum + 4 bcast = 12 of 32 v-regs)
    for (; r0 + 16 <= rEnd; r0 += 16) {
        float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
        float64x2_t a2 = vdupq_n_f64(0.0), a3 = vdupq_n_f64(0.0);
        float64x2_t a4 = vdupq_n_f64(0.0), a5 = vdupq_n_f64(0.0);
        float64x2_t a6 = vdupq_n_f64(0.0), a7 = vdupq_n_f64(0.0);

        int col = 0;
        for (; col + 4 <= m; col += 4) {
            float64x2_t vx0 = vdupq_n_f64(curX[col + 0]), vx1 = vdupq_n_f64(curX[col + 1]);
            float64x2_t vx2 = vdupq_n_f64(curX[col + 2]), vx3 = vdupq_n_f64(curX[col + 3]);
            const double* p0 = panel + (size_t)col * lda + r0;
            const double* p1 = p0 + lda, *p2 = p1 + lda, *p3 = p2 + lda;

            a0 = vfmaq_f64(a0, vld1q_f64(p0 +  0), vx0); a1 = vfmaq_f64(a1, vld1q_f64(p0 +  2), vx0);
            a2 = vfmaq_f64(a2, vld1q_f64(p0 +  4), vx0); a3 = vfmaq_f64(a3, vld1q_f64(p0 +  6), vx0);
            a4 = vfmaq_f64(a4, vld1q_f64(p0 +  8), vx0); a5 = vfmaq_f64(a5, vld1q_f64(p0 + 10), vx0);
            a6 = vfmaq_f64(a6, vld1q_f64(p0 + 12), vx0); a7 = vfmaq_f64(a7, vld1q_f64(p0 + 14), vx0);

            a0 = vfmaq_f64(a0, vld1q_f64(p1 +  0), vx1); a1 = vfmaq_f64(a1, vld1q_f64(p1 +  2), vx1);
            a2 = vfmaq_f64(a2, vld1q_f64(p1 +  4), vx1); a3 = vfmaq_f64(a3, vld1q_f64(p1 +  6), vx1);
            a4 = vfmaq_f64(a4, vld1q_f64(p1 +  8), vx1); a5 = vfmaq_f64(a5, vld1q_f64(p1 + 10), vx1);
            a6 = vfmaq_f64(a6, vld1q_f64(p1 + 12), vx1); a7 = vfmaq_f64(a7, vld1q_f64(p1 + 14), vx1);

            a0 = vfmaq_f64(a0, vld1q_f64(p2 +  0), vx2); a1 = vfmaq_f64(a1, vld1q_f64(p2 +  2), vx2);
            a2 = vfmaq_f64(a2, vld1q_f64(p2 +  4), vx2); a3 = vfmaq_f64(a3, vld1q_f64(p2 +  6), vx2);
            a4 = vfmaq_f64(a4, vld1q_f64(p2 +  8), vx2); a5 = vfmaq_f64(a5, vld1q_f64(p2 + 10), vx2);
            a6 = vfmaq_f64(a6, vld1q_f64(p2 + 12), vx2); a7 = vfmaq_f64(a7, vld1q_f64(p2 + 14), vx2);

            a0 = vfmaq_f64(a0, vld1q_f64(p3 +  0), vx3); a1 = vfmaq_f64(a1, vld1q_f64(p3 +  2), vx3);
            a2 = vfmaq_f64(a2, vld1q_f64(p3 +  4), vx3); a3 = vfmaq_f64(a3, vld1q_f64(p3 +  6), vx3);
            a4 = vfmaq_f64(a4, vld1q_f64(p3 +  8), vx3); a5 = vfmaq_f64(a5, vld1q_f64(p3 + 10), vx3);
            a6 = vfmaq_f64(a6, vld1q_f64(p3 + 12), vx3); a7 = vfmaq_f64(a7, vld1q_f64(p3 + 14), vx3);
        }
        for (; col < m; ++col) {
            float64x2_t vx0 = vdupq_n_f64(curX[col]);
            const double* p0 = panel + (size_t)col * lda + r0;
            a0 = vfmaq_f64(a0, vld1q_f64(p0 +  0), vx0); a1 = vfmaq_f64(a1, vld1q_f64(p0 +  2), vx0);
            a2 = vfmaq_f64(a2, vld1q_f64(p0 +  4), vx0); a3 = vfmaq_f64(a3, vld1q_f64(p0 +  6), vx0);
            a4 = vfmaq_f64(a4, vld1q_f64(p0 +  8), vx0); a5 = vfmaq_f64(a5, vld1q_f64(p0 + 10), vx0);
            a6 = vfmaq_f64(a6, vld1q_f64(p0 + 12), vx0); a7 = vfmaq_f64(a7, vld1q_f64(p0 + 14), vx0);
        }
        vst1q_f64(tmp +  0, a0); vst1q_f64(tmp +  2, a1);
        vst1q_f64(tmp +  4, a2); vst1q_f64(tmp +  6, a3);
        vst1q_f64(tmp +  8, a4); vst1q_f64(tmp + 10, a5);
        vst1q_f64(tmp + 12, a6); vst1q_f64(tmp + 14, a7);
        ScatterTmpChunk1<Mode>(r0, 16, tmp, rowIds, x, colHi, colToTop, topBuf, topDirtyLo, topDirtyHi);
    }
    if (r0 < rEnd) {
        const int rem = rEnd - r0;
        for (int k = 0; k < rem; ++k) tmp[k] = 0.0;
        for (int col = 0; col < m; ++col) {
            const double vx = curX[col];
            const double* p0 = panel + (size_t)col * lda + r0;
            for (int k = 0; k < rem; ++k) tmp[k] += p0[k] * vx;
        }
        ScatterTmpChunk1<Mode>(r0, rem, tmp, rowIds, x, colHi, colToTop, topBuf, topDirtyLo, topDirtyHi);
    }
}

inline void L21GemvToBuf1(int m, int lda, const double* __restrict panel,
                          const double* __restrict curX, double* __restrict outBuf) noexcept {
    const int cnt = lda - m;
    if (cnt <= 0) return;
    int r0 = m;
    for (; r0 + 16 <= lda; r0 += 16) {
        float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
        float64x2_t a2 = vdupq_n_f64(0.0), a3 = vdupq_n_f64(0.0);
        float64x2_t a4 = vdupq_n_f64(0.0), a5 = vdupq_n_f64(0.0);
        float64x2_t a6 = vdupq_n_f64(0.0), a7 = vdupq_n_f64(0.0);
        int col = 0;
        for (; col + 4 <= m; col += 4) {
            float64x2_t vx0 = vdupq_n_f64(curX[col + 0]), vx1 = vdupq_n_f64(curX[col + 1]);
            float64x2_t vx2 = vdupq_n_f64(curX[col + 2]), vx3 = vdupq_n_f64(curX[col + 3]);
            const double* p0 = panel + (size_t)col * lda + r0;
            const double* p1 = p0 + lda, *p2 = p1 + lda, *p3 = p2 + lda;
            a0 = vfmaq_f64(a0, vld1q_f64(p0 +  0), vx0); a1 = vfmaq_f64(a1, vld1q_f64(p0 +  2), vx0);
            a2 = vfmaq_f64(a2, vld1q_f64(p0 +  4), vx0); a3 = vfmaq_f64(a3, vld1q_f64(p0 +  6), vx0);
            a4 = vfmaq_f64(a4, vld1q_f64(p0 +  8), vx0); a5 = vfmaq_f64(a5, vld1q_f64(p0 + 10), vx0);
            a6 = vfmaq_f64(a6, vld1q_f64(p0 + 12), vx0); a7 = vfmaq_f64(a7, vld1q_f64(p0 + 14), vx0);

            a0 = vfmaq_f64(a0, vld1q_f64(p1 +  0), vx1); a1 = vfmaq_f64(a1, vld1q_f64(p1 +  2), vx1);
            a2 = vfmaq_f64(a2, vld1q_f64(p1 +  4), vx1); a3 = vfmaq_f64(a3, vld1q_f64(p1 +  6), vx1);
            a4 = vfmaq_f64(a4, vld1q_f64(p1 +  8), vx1); a5 = vfmaq_f64(a5, vld1q_f64(p1 + 10), vx1);
            a6 = vfmaq_f64(a6, vld1q_f64(p1 + 12), vx1); a7 = vfmaq_f64(a7, vld1q_f64(p1 + 14), vx1);

            a0 = vfmaq_f64(a0, vld1q_f64(p2 +  0), vx2); a1 = vfmaq_f64(a1, vld1q_f64(p2 +  2), vx2);
            a2 = vfmaq_f64(a2, vld1q_f64(p2 +  4), vx2); a3 = vfmaq_f64(a3, vld1q_f64(p2 +  6), vx2);
            a4 = vfmaq_f64(a4, vld1q_f64(p2 +  8), vx2); a5 = vfmaq_f64(a5, vld1q_f64(p2 + 10), vx2);
            a6 = vfmaq_f64(a6, vld1q_f64(p2 + 12), vx2); a7 = vfmaq_f64(a7, vld1q_f64(p2 + 14), vx2);

            a0 = vfmaq_f64(a0, vld1q_f64(p3 +  0), vx3); a1 = vfmaq_f64(a1, vld1q_f64(p3 +  2), vx3);
            a2 = vfmaq_f64(a2, vld1q_f64(p3 +  4), vx3); a3 = vfmaq_f64(a3, vld1q_f64(p3 +  6), vx3);
            a4 = vfmaq_f64(a4, vld1q_f64(p3 +  8), vx3); a5 = vfmaq_f64(a5, vld1q_f64(p3 + 10), vx3);
            a6 = vfmaq_f64(a6, vld1q_f64(p3 + 12), vx3); a7 = vfmaq_f64(a7, vld1q_f64(p3 + 14), vx3);
        }
        for (; col < m; ++col) {
            float64x2_t vx0 = vdupq_n_f64(curX[col]);
            const double* p0 = panel + (size_t)col * lda + r0;
            a0 = vfmaq_f64(a0, vld1q_f64(p0 +  0), vx0); a1 = vfmaq_f64(a1, vld1q_f64(p0 +  2), vx0);
            a2 = vfmaq_f64(a2, vld1q_f64(p0 +  4), vx0); a3 = vfmaq_f64(a3, vld1q_f64(p0 +  6), vx0);
            a4 = vfmaq_f64(a4, vld1q_f64(p0 +  8), vx0); a5 = vfmaq_f64(a5, vld1q_f64(p0 + 10), vx0);
            a6 = vfmaq_f64(a6, vld1q_f64(p0 + 12), vx0); a7 = vfmaq_f64(a7, vld1q_f64(p0 + 14), vx0);
        }
        double* dst = outBuf + (r0 - m);
        vst1q_f64(dst +  0, a0); vst1q_f64(dst +  2, a1);
        vst1q_f64(dst +  4, a2); vst1q_f64(dst +  6, a3);
        vst1q_f64(dst +  8, a4); vst1q_f64(dst + 10, a5);
        vst1q_f64(dst + 12, a6); vst1q_f64(dst + 14, a7);
    }
    for (; r0 < lda; ++r0) {
        double s = 0.0;
        for (int col = 0; col < m; ++col) s += panel[(size_t)col * lda + r0] * curX[col];
        outBuf[r0 - m] = s;
    }
}

inline void L21TransGatherGemv1(int m, int lda, int rBeg, int rEnd,
                                const double* __restrict panel, const int32_t* __restrict rowIds,
                                const double* __restrict x, double* __restrict uBuf, double* __restrict wOut) noexcept {
    const int cnt = rEnd - rBeg;
    if (cnt <= 0) {
        std::memset(wOut, 0, (size_t)m * sizeof(double));
        return;
    }
    if (m == 1) {
        const double* c0 = panel + rBeg;
        double s0 = 0.0;
        for (int k = 0; k < cnt; ++k) s0 += c0[k] * x[rowIds[rBeg + k]];
        wOut[0] = s0;
        return;
    }
    for (int k = 0; k < cnt; ++k) {
        if (k + 20 < cnt) PrefetchReadT0(&x[rowIds[rBeg + k + 20]]);
        uBuf[k] = x[rowIds[rBeg + k]];
    }
    int col = 0;
    for (; col + 8 <= m; col += 8) {
        const double* c0 = panel + (size_t)(col + 0) * lda + rBeg;
        const double* c1 = c0 + lda, *c2 = c1 + lda, *c3 = c2 + lda;
        const double* c4 = c3 + lda, *c5 = c4 + lda, *c6 = c5 + lda, *c7 = c6 + lda;
        float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0), s2 = vdupq_n_f64(0.0), s3 = vdupq_n_f64(0.0);
        float64x2_t s4 = vdupq_n_f64(0.0), s5 = vdupq_n_f64(0.0), s6 = vdupq_n_f64(0.0), s7 = vdupq_n_f64(0.0);
        int k = 0;
        for (; k + 2 <= cnt; k += 2) {
            float64x2_t vu = vld1q_f64(uBuf + k);
            s0 = vfmaq_f64(s0, vld1q_f64(c0 + k), vu); s1 = vfmaq_f64(s1, vld1q_f64(c1 + k), vu);
            s2 = vfmaq_f64(s2, vld1q_f64(c2 + k), vu); s3 = vfmaq_f64(s3, vld1q_f64(c3 + k), vu);
            s4 = vfmaq_f64(s4, vld1q_f64(c4 + k), vu); s5 = vfmaq_f64(s5, vld1q_f64(c5 + k), vu);
            s6 = vfmaq_f64(s6, vld1q_f64(c6 + k), vu); s7 = vfmaq_f64(s7, vld1q_f64(c7 + k), vu);
        }
        double d0 = vaddvq_f64(s0), d1 = vaddvq_f64(s1), d2 = vaddvq_f64(s2), d3 = vaddvq_f64(s3);
        double d4 = vaddvq_f64(s4), d5 = vaddvq_f64(s5), d6 = vaddvq_f64(s6), d7 = vaddvq_f64(s7);
        if (k < cnt) {
            const double uk = uBuf[k];
            d0 += c0[k] * uk; d1 += c1[k] * uk; d2 += c2[k] * uk; d3 += c3[k] * uk;
            d4 += c4[k] * uk; d5 += c5[k] * uk; d6 += c6[k] * uk; d7 += c7[k] * uk;
        }
        wOut[col + 0] = d0; wOut[col + 1] = d1; wOut[col + 2] = d2; wOut[col + 3] = d3;
        wOut[col + 4] = d4; wOut[col + 5] = d5; wOut[col + 6] = d6; wOut[col + 7] = d7;
    }
    for (; col < m; ++col) {
        const double* c0 = panel + (size_t)col * lda + rBeg;
        float64x2_t s0 = vdupq_n_f64(0.0);
        int k = 0;
        for (; k + 2 <= cnt; k += 2) s0 = vfmaq_f64(s0, vld1q_f64(c0 + k), vld1q_f64(uBuf + k));
        double d0 = vaddvq_f64(s0);
        if (k < cnt) d0 += c0[k] * uBuf[k];
        wOut[col] = d0;
    }
}

inline void ForwardDiagMulti(int bj, int m, int lda, int nRhs,
                             const NcsLdlFactorData& f, const double* __restrict panel,
                             int swapBeg, int swapEnd, int p2x2Beg, int p2x2End,
                             double* __restrict curX, double* __restrict w) noexcept {
    for (int s = swapBeg; s < swapEnd; ++s) {
        double* r1 = curX + (size_t)f.swaps[2 * s] * nRhs;
        double* r2 = curX + (size_t)f.swaps[2 * s + 1] * nRhs;
        for (int c = 0; c < nRhs; ++c) std::swap(r1[c], r2[c]);
    }
    std::memcpy(w, curX, (size_t)m * nRhs * sizeof(double));
    for (int col = 0; col < m; ++col) {
        const double* lCol = panel + (size_t)col * lda;
        const double* wCol = w + (size_t)col * nRhs;
        for (int row = col + 1; row < m; ++row) {
            const double lij = lCol[row];
            if (lij == 0.0) continue;
            double* wRow = w + (size_t)row * nRhs;
            float64x2_t vl = vdupq_n_f64(lij);
            int c = 0;
            for (; c + 2 <= nRhs; c += 2) {
                vst1q_f64(wRow + c, vfmsq_f64(vld1q_f64(wRow + c), vl, vld1q_f64(wCol + c)));
            }
            if (c < nRhs) wRow[c] -= lij * wCol[c];
        }
    }
    for (int i = 0; i < m; ++i) {
        const double di = f.diagInv[bj + i];
        double* xi = curX + (size_t)i * nRhs;
        const double* wi = w + (size_t)i * nRhs;
        for (int c = 0; c < nRhs; ++c) xi[c] = di * wi[c];
    }
    for (int k = p2x2Beg; k < p2x2End; ++k) {
        const int j2 = f.row2x2[k] - bj;
        const double q = f.q2x2[k];
        double* x0 = curX + (size_t)j2 * nRhs;
        double* x1 = curX + (size_t)(j2 + 1) * nRhs;
        const double* w0 = w + (size_t)j2 * nRhs;
        const double* w1 = w + (size_t)(j2 + 1) * nRhs;
        for (int c = 0; c < nRhs; ++c) {
            x0[c] += q * w1[c];
            x1[c] += q * w0[c];
        }
    }
}

template <int Mode>
void L21GemmScatterMulti(int m, int lda, int rBeg, int rEnd, int nRhs,
                         const double* __restrict panel, const double* __restrict curX,
                         const int32_t* __restrict rowIds, double* __restrict yP,
                         int colHi, const int32_t* __restrict colToTop,
                         double* __restrict topBuf, int& topDirtyLo, int& topDirtyHi) noexcept {
    if (rBeg >= rEnd) return;
    int c0 = 0;
    for (; c0 + 2 <= nRhs; c0 += 2) {
        int r0 = rBeg;
        for (; r0 + 8 <= rEnd; r0 += 8) {
            float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0);
            float64x2_t a2 = vdupq_n_f64(0.0), a3 = vdupq_n_f64(0.0);
            float64x2_t a4 = vdupq_n_f64(0.0), a5 = vdupq_n_f64(0.0);
            float64x2_t a6 = vdupq_n_f64(0.0), a7 = vdupq_n_f64(0.0);
            for (int col = 0; col < m; ++col) {
                float64x2_t vx = vld1q_f64(curX + (size_t)col * nRhs + c0);
                const double* p = panel + (size_t)col * lda + r0;
                a0 = vfmaq_n_f64(a0, vx, p[0]); a1 = vfmaq_n_f64(a1, vx, p[1]);
                a2 = vfmaq_n_f64(a2, vx, p[2]); a3 = vfmaq_n_f64(a3, vx, p[3]);
                a4 = vfmaq_n_f64(a4, vx, p[4]); a5 = vfmaq_n_f64(a5, vx, p[5]);
                a6 = vfmaq_n_f64(a6, vx, p[6]); a7 = vfmaq_n_f64(a7, vx, p[7]);
            }
            alignas(16) double out[8][2];
            vst1q_f64(out[0], a0); vst1q_f64(out[1], a1);
            vst1q_f64(out[2], a2); vst1q_f64(out[3], a3);
            vst1q_f64(out[4], a4); vst1q_f64(out[5], a5);
            vst1q_f64(out[6], a6); vst1q_f64(out[7], a7);
            for (int k = 0; k < 8; ++k) {
                const int row = rowIds[r0 + k];
                if constexpr (Mode == 0) {
                    double* dst = yP + (size_t)row * nRhs + c0;
                    vst1q_f64(dst, vsubq_f64(vld1q_f64(dst), vld1q_f64(out[k])));
                } else if constexpr (Mode == 1) {
                    if (row < colHi) {
                        double* dst = yP + (size_t)row * nRhs + c0;
                        vst1q_f64(dst, vsubq_f64(vld1q_f64(dst), vld1q_f64(out[k])));
                    } else {
                        int tc = colToTop[row];
                        if (tc < topDirtyLo) topDirtyLo = tc;
                        if (tc > topDirtyHi) topDirtyHi = tc;
                        double* dst = topBuf + (size_t)tc * nRhs + c0;
                        vst1q_f64(dst, vaddq_f64(vld1q_f64(dst), vld1q_f64(out[k])));
                    }
                } else if constexpr (Mode == 2) {
                    double* dst = yP + (size_t)row * nRhs + c0;
                    if (row < colHi) vst1q_f64(dst, vsubq_f64(vld1q_f64(dst), vld1q_f64(out[k])));
                    else { AtomicSubDouble(dst, out[k][0]); AtomicSubDouble(dst + 1, out[k][1]); }
                } else {
                    double* dst = yP + (size_t)row * nRhs + c0;
                    AtomicSubDouble(dst, out[k][0]); AtomicSubDouble(dst + 1, out[k][1]);
                }
            }
        }
        for (; r0 < rEnd; ++r0) {
            float64x2_t a0 = vdupq_n_f64(0.0);
            for (int col = 0; col < m; ++col) {
                a0 = vfmaq_n_f64(a0, vld1q_f64(curX + (size_t)col * nRhs + c0), panel[(size_t)col * lda + r0]);
            }
            alignas(16) double out0[2];
            vst1q_f64(out0, a0);
            const int row = rowIds[r0];
            if constexpr (Mode == 0) {
                double* dst = yP + (size_t)row * nRhs + c0;
                vst1q_f64(dst, vsubq_f64(vld1q_f64(dst), a0));
            } else if constexpr (Mode == 1) {
                if (row < colHi) {
                    double* dst = yP + (size_t)row * nRhs + c0;
                    vst1q_f64(dst, vsubq_f64(vld1q_f64(dst), a0));
                } else {
                    int tc = colToTop[row];
                    if (tc < topDirtyLo) topDirtyLo = tc;
                    if (tc > topDirtyHi) topDirtyHi = tc;
                    double* dst = topBuf + (size_t)tc * nRhs + c0;
                    vst1q_f64(dst, vaddq_f64(vld1q_f64(dst), a0));
                }
            } else if constexpr (Mode == 2) {
                double* dst = yP + (size_t)row * nRhs + c0;
                if (row < colHi) vst1q_f64(dst, vsubq_f64(vld1q_f64(dst), a0));
                else { AtomicSubDouble(dst, out0[0]); AtomicSubDouble(dst + 1, out0[1]); }
            } else {
                double* dst = yP + (size_t)row * nRhs + c0;
                AtomicSubDouble(dst, out0[0]); AtomicSubDouble(dst + 1, out0[1]);
            }
        }
    }
    if (c0 < nRhs) {
        for (int r0 = rBeg; r0 < rEnd; ++r0) {
            double s = 0.0;
            for (int col = 0; col < m; ++col) s += panel[(size_t)col * lda + r0] * curX[(size_t)col * nRhs + c0];
            const int row = rowIds[r0];
            if constexpr (Mode == 0) {
                yP[(size_t)row * nRhs + c0] -= s;
            } else if constexpr (Mode == 1) {
                if (row < colHi) yP[(size_t)row * nRhs + c0] -= s;
                else {
                    int tc = colToTop[row];
                    if (tc < topDirtyLo) topDirtyLo = tc;
                    if (tc > topDirtyHi) topDirtyHi = tc;
                    topBuf[(size_t)tc * nRhs + c0] += s;
                }
            } else if constexpr (Mode == 2) {
                if (row < colHi) yP[(size_t)row * nRhs + c0] -= s;
                else AtomicSubDouble(&yP[(size_t)row * nRhs + c0], s);
            } else {
                AtomicSubDouble(&yP[(size_t)row * nRhs + c0], s);
            }
        }
    }
}

inline void L21GemmToBufMulti(int m, int lda, int nRhs,
                              const double* __restrict panel, const double* __restrict curX,
                              double* __restrict outBuf) noexcept {
    if (lda <= m) return;
    int c0 = 0;
    for (; c0 + 2 <= nRhs; c0 += 2) {
        for (int r0 = m; r0 < lda; ++r0) {
            float64x2_t a0 = vdupq_n_f64(0.0);
            for (int col = 0; col < m; ++col) {
                a0 = vfmaq_n_f64(a0, vld1q_f64(curX + (size_t)col * nRhs + c0), panel[(size_t)col * lda + r0]);
            }
            vst1q_f64(outBuf + (size_t)(r0 - m) * nRhs + c0, a0);
        }
    }
    if (c0 < nRhs) {
        for (int r0 = m; r0 < lda; ++r0) {
            double s = 0.0;
            for (int col = 0; col < m; ++col) s += panel[(size_t)col * lda + r0] * curX[(size_t)col * nRhs + c0];
            outBuf[(size_t)(r0 - m) * nRhs + c0] = s;
        }
    }
}

inline void L21TransGatherGemmMulti(int m, int lda, int rBeg, int rEnd, int nRhs,
                                    const double* __restrict panel, const int32_t* __restrict rowIds,
                                    const double* __restrict yP, double* __restrict uBuf,
                                    double* __restrict wOut) noexcept {
    const int cnt = rEnd - rBeg;
    std::memset(wOut, 0, (size_t)m * nRhs * sizeof(double));
    if (cnt <= 0) return;
    for (int k = 0; k < cnt; ++k) {
        if (k + 12 < cnt) PrefetchReadT0(yP + (size_t)rowIds[rBeg + k + 12] * nRhs);
        std::memcpy(uBuf + (size_t)k * nRhs, yP + (size_t)rowIds[rBeg + k] * nRhs, (size_t)nRhs * sizeof(double));
    }
    int c0 = 0;
    for (; c0 + 2 <= nRhs; c0 += 2) {
        int col = 0;
        for (; col + 4 <= m; col += 4) {
            const double* l0 = panel + (size_t)(col + 0) * lda + rBeg;
            const double* l1 = l0 + lda, *l2 = l1 + lda, *l3 = l2 + lda;
            float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
            float64x2_t s2 = vdupq_n_f64(0.0), s3 = vdupq_n_f64(0.0);
            for (int k = 0; k < cnt; ++k) {
                float64x2_t vu = vld1q_f64(uBuf + (size_t)k * nRhs + c0);
                s0 = vfmaq_n_f64(s0, vu, l0[k]); s1 = vfmaq_n_f64(s1, vu, l1[k]);
                s2 = vfmaq_n_f64(s2, vu, l2[k]); s3 = vfmaq_n_f64(s3, vu, l3[k]);
            }
            vst1q_f64(wOut + (size_t)(col + 0) * nRhs + c0, s0);
            vst1q_f64(wOut + (size_t)(col + 1) * nRhs + c0, s1);
            vst1q_f64(wOut + (size_t)(col + 2) * nRhs + c0, s2);
            vst1q_f64(wOut + (size_t)(col + 3) * nRhs + c0, s3);
        }
        for (; col < m; ++col) {
            const double* l0 = panel + (size_t)col * lda + rBeg;
            float64x2_t s0 = vdupq_n_f64(0.0);
            for (int k = 0; k < cnt; ++k) s0 = vfmaq_n_f64(s0, vld1q_f64(uBuf + (size_t)k * nRhs + c0), l0[k]);
            vst1q_f64(wOut + (size_t)col * nRhs + c0, s0);
        }
    }
    if (c0 < nRhs) {
        for (int col = 0; col < m; ++col) {
            const double* l0 = panel + (size_t)col * lda + rBeg;
            double s = 0.0;
            for (int k = 0; k < cnt; ++k) s += l0[k] * uBuf[(size_t)k * nRhs + c0];
            wOut[(size_t)col * nRhs + c0] = s;
        }
    }
}

inline void BackwardDiagMulti(int bj, int m, int lda, int nRhs, bool applyUpdate,
                              const NcsLdlFactorData& f, const double* __restrict panel,
                              int swapBeg, int swapEnd, int p2x2Beg, int p2x2End,
                              double* __restrict curX, const double* __restrict w) noexcept {
    if (applyUpdate) {
        for (int i = 0; i < m; ++i) {
            const double di = f.diagInv[bj + i];
            double* xi = curX + (size_t)i * nRhs;
            const double* wi = w + (size_t)i * nRhs;
            for (int c = 0; c < nRhs; ++c) xi[c] -= di * wi[c];
        }
        for (int k = p2x2Beg; k < p2x2End; ++k) {
            const int j2 = f.row2x2[k] - bj;
            const double q = f.q2x2[k];
            double* x0 = curX + (size_t)j2 * nRhs;
            double* x1 = curX + (size_t)(j2 + 1) * nRhs;
            const double* w0 = w + (size_t)j2 * nRhs;
            const double* w1 = w + (size_t)(j2 + 1) * nRhs;
            for (int c = 0; c < nRhs; ++c) {
                x0[c] -= q * w1[c];
                x1[c] -= q * w0[c];
            }
        }
    }
    for (int col = m - 1; col >= 0; --col) {
        const double* lCol = panel + (size_t)col * lda;
        double* xCol = curX + (size_t)col * nRhs;
        for (int row = col + 1; row < m; ++row) {
            const double lij = lCol[row];
            if (lij == 0.0) continue;
            const double* xRow = curX + (size_t)row * nRhs;
            float64x2_t vl = vdupq_n_f64(lij);
            int c = 0;
            for (; c + 2 <= nRhs; c += 2) {
                vst1q_f64(xCol + c, vfmsq_f64(vld1q_f64(xCol + c), vl, vld1q_f64(xRow + c)));
            }
            if (c < nRhs) xCol[c] -= lij * xRow[c];
        }
    }
    for (int s = swapEnd - 1; s >= swapBeg; --s) {
        double* r1 = curX + (size_t)f.swaps[2 * s] * nRhs;
        double* r2 = curX + (size_t)f.swaps[2 * s + 1] * nRhs;
        for (int c = 0; c < nRhs; ++c) std::swap(r1[c], r2[c]);
    }
}

inline void ApplyPullMulti(int pBeg, int pEnd, int nRhs,
                           const PullSegment* __restrict pullSegs,
                           const int32_t* __restrict supRowIds,
                           const double* __restrict sendBuf,
                           double* __restrict yP) noexcept {
    for (int p = pBeg; p < pEnd; ++p) {
        const PullSegment& seg = pullSegs[p];
        const double* __restrict sBase = sendBuf + (size_t)seg.sendRowPos * nRhs;
        const int32_t* __restrict rPtr = supRowIds + seg.rowPos;
        const int len = seg.len;
        for (int k = 0; k < len; ++k) {
            double* __restrict dst = yP + (size_t)rPtr[k] * nRhs;
            const double* __restrict src = sBase + (size_t)k * nRhs;
            int c = 0;
            for (; c + 2 <= nRhs; c += 2) {
                vst1q_f64(dst + c, vsubq_f64(vld1q_f64(dst + c), vld1q_f64(src + c)));
            }
            if (c < nRhs) dst[c] -= src[c];
        }
    }
}

inline void BackupAndAxpy(int64_t len, double* __restrict sol,
                          double* __restrict prev, const double* __restrict corr) noexcept {
    int64_t i = 0;
    if (prev) {
        for (; i + 2 <= len; i += 2) {
            float64x2_t vs = vld1q_f64(sol + i);
            vst1q_f64(prev + i, vs);
            vst1q_f64(sol + i, vaddq_f64(vs, vld1q_f64(corr + i)));
        }
        if (i < len) {
            const double s = sol[i];
            prev[i] = s;
            sol[i] = s + corr[i];
        }
    } else {
        for (; i + 2 <= len; i += 2) {
            vst1q_f64(sol + i, vaddq_f64(vld1q_f64(sol + i), vld1q_f64(corr + i)));
        }
        if (i < len) sol[i] += corr[i];
    }
}

inline SimdKernels MakeTable() noexcept {
    return SimdKernels{
        "arm64-neon",
        UnitLowerTrsv1,
        UnitLowerTransTrsv1,
        {L21GemvScatter1<0>, L21GemvScatter1<1>, L21GemvScatter1<2>, L21GemvScatter1<3>},
        L21GemvToBuf1,
        L21TransGatherGemv1,
        ForwardDiagMulti,
        {L21GemmScatterMulti<0>, L21GemmScatterMulti<1>, L21GemmScatterMulti<2>, L21GemmScatterMulti<3>},
        L21GemmToBufMulti,
        L21TransGatherGemmMulti,
        BackwardDiagMulti,
        ApplyPullMulti,
        BackupAndAxpy
    };
}

} // namespace k_neon

#if defined(NCS_HAS_ARM_SVE_HEADER)
// ============================================================================
// 5. ARM64 SVE Predicated Vector-Length-Agnostic Backend (256b/512b SVE CPUs)
// ============================================================================
#pragma GCC push_options
#pragma GCC target("+sve")
namespace k_sve {

inline int GetSveDoubleLanes() noexcept {
    return (int)svcntd();
}

inline void UnitLowerTrsv1(int m, const double* __restrict panel, int lda, double* __restrict w) noexcept {
    const int vl = (int)svcntd();
    int col = 0;
    for (; col + 4 <= m; col += 4) {
        const double* c0 = panel + (size_t)(col + 0) * lda;
        const double* c1 = panel + (size_t)(col + 1) * lda;
        const double* c2 = panel + (size_t)(col + 2) * lda;
        const double* c3 = panel + (size_t)(col + 3) * lda;

        double w0 = w[col + 0];
        double w1 = w[col + 1] - c0[col + 1] * w0;
        double w2 = w[col + 2] - c0[col + 2] * w0 - c1[col + 2] * w1;
        double w3 = w[col + 3] - c0[col + 3] * w0 - c1[col + 3] * w1 - c2[col + 3] * w2;
        w[col + 1] = w1; w[col + 2] = w2; w[col + 3] = w3;

        svfloat64_t vw0 = svdup_n_f64(w0), vw1 = svdup_n_f64(w1);
        svfloat64_t vw2 = svdup_n_f64(w2), vw3 = svdup_n_f64(w3);

        for (int row = col + 4; row < m; row += vl) {
            svbool_t pg = svwhilelt_b64(row, m);
            svfloat64_t vw = svld1_f64(pg, w + row);
            vw = svmls_f64_x(pg, vw, svld1_f64(pg, c0 + row), vw0);
            vw = svmls_f64_x(pg, vw, svld1_f64(pg, c1 + row), vw1);
            vw = svmls_f64_x(pg, vw, svld1_f64(pg, c2 + row), vw2);
            vw = svmls_f64_x(pg, vw, svld1_f64(pg, c3 + row), vw3);
            svst1_f64(pg, w + row, vw);
        }
    }
    for (; col < m; ++col) {
        const double wc = w[col];
        if (wc == 0.0) continue;
        const double* c0 = panel + (size_t)col * lda;
        svfloat64_t vwc = svdup_n_f64(wc);
        for (int row = col + 1; row < m; row += vl) {
            svbool_t pg = svwhilelt_b64(row, m);
            svst1_f64(pg, w + row, svmls_f64_x(pg, svld1_f64(pg, w + row), svld1_f64(pg, c0 + row), vwc));
        }
    }
}

inline void UnitLowerTransTrsv1(int m, const double* __restrict panel, int lda, double* __restrict x) noexcept {
    const int vl = (int)svcntd();
    const svbool_t ptrue = svptrue_b64();
    int col = m - 1;
    for (; col >= 3; col -= 4) {
        const int c3i = col, c2i = col - 1, c1i = col - 2, c0i = col - 3;
        const double* c0 = panel + (size_t)c0i * lda;
        const double* c1 = panel + (size_t)c1i * lda;
        const double* c2 = panel + (size_t)c2i * lda;
        const double* c3 = panel + (size_t)c3i * lda;

        svfloat64_t s0 = svdup_n_f64(0.0), s1 = svdup_n_f64(0.0);
        svfloat64_t s2 = svdup_n_f64(0.0), s3 = svdup_n_f64(0.0);
        for (int row = c3i + 1; row < m; row += vl) {
            svbool_t pg = svwhilelt_b64(row, m);
            svfloat64_t vx = svld1_f64(pg, x + row);
            s0 = svmla_f64_m(pg, s0, svld1_f64(pg, c0 + row), vx);
            s1 = svmla_f64_m(pg, s1, svld1_f64(pg, c1 + row), vx);
            s2 = svmla_f64_m(pg, s2, svld1_f64(pg, c2 + row), vx);
            s3 = svmla_f64_m(pg, s3, svld1_f64(pg, c3 + row), vx);
        }
        double d0 = svaddv_f64(ptrue, s0), d1 = svaddv_f64(ptrue, s1);
        double d2 = svaddv_f64(ptrue, s2), d3 = svaddv_f64(ptrue, s3);
        double x3 = x[c3i] - d3; x[c3i] = x3;
        double x2 = x[c2i] - d2 - c2[c3i] * x3; x[c2i] = x2;
        double x1 = x[c1i] - d1 - c1[c3i] * x3 - c1[c2i] * x2; x[c1i] = x1;
        double x0 = x[c0i] - d0 - c0[c3i] * x3 - c0[c2i] * x2 - c0[c1i] * x1; x[c0i] = x0;
    }
    for (; col >= 0; --col) {
        const double* c0 = panel + (size_t)col * lda;
        svfloat64_t s0 = svdup_n_f64(0.0);
        for (int row = col + 1; row < m; row += vl) {
            svbool_t pg = svwhilelt_b64(row, m);
            s0 = svmla_f64_m(pg, s0, svld1_f64(pg, c0 + row), svld1_f64(pg, x + row));
        }
        x[col] -= svaddv_f64(ptrue, s0);
    }
}

template <int Mode>
void L21GemvScatter1(int m, int lda, int rBeg, int rEnd,
                     const double* __restrict panel, const double* __restrict curX,
                     const int32_t* __restrict rowIds, double* __restrict x,
                     int colHi, const int32_t* __restrict colToTop,
                     double* __restrict topBuf, int& topDirtyLo, int& topDirtyHi) noexcept {
    if (rBeg >= rEnd) return;
    if (HandleSmallML21Scatter1<Mode>(m, lda, rBeg, rEnd, panel, curX, rowIds, x, colHi, colToTop, topBuf, topDirtyLo, topDirtyHi)) {
        return;
    }
    const int vl = (int)svcntd();
    const int step4 = 4 * vl;
    const svbool_t ptrue = svptrue_b64();
    int r0 = rBeg;

    // L1-resident 256-row strip with 4-column outer sweep:
    // touches only 4 memory pages at a time (eliminates L1 dTLB thrashing on wide dense panels)
    // and streams 2 KB sequentially per column while preserving exact column summation order.
    if (m >= 16 && (rEnd - r0) >= 256 && step4 <= 256 && (256 % step4) == 0) {
        alignas(64) double tmp256[256];
        for (; r0 + 256 <= rEnd; r0 += 256) {
            int col = 0;
            for (; col + 4 <= m; col += 4) {
                svfloat64_t vx0 = svdup_n_f64(curX[col + 0]), vx1 = svdup_n_f64(curX[col + 1]);
                svfloat64_t vx2 = svdup_n_f64(curX[col + 2]), vx3 = svdup_n_f64(curX[col + 3]);
                const double* p0 = panel + (size_t)col * lda + r0;
                const double* p1 = p0 + lda, *p2 = p1 + lda, *p3 = p2 + lda;
                if (col == 0) {
                    for (int rr = 0; rr < 256; rr += step4) {
                        svfloat64_t a0 = svmul_f64_x(ptrue, svld1_f64(ptrue, p0 + rr + 0 * vl), vx0);
                        svfloat64_t a1 = svmul_f64_x(ptrue, svld1_f64(ptrue, p0 + rr + 1 * vl), vx0);
                        svfloat64_t a2 = svmul_f64_x(ptrue, svld1_f64(ptrue, p0 + rr + 2 * vl), vx0);
                        svfloat64_t a3 = svmul_f64_x(ptrue, svld1_f64(ptrue, p0 + rr + 3 * vl), vx0);

                        a0 = svmla_f64_x(ptrue, a0, svld1_f64(ptrue, p1 + rr + 0 * vl), vx1);
                        a1 = svmla_f64_x(ptrue, a1, svld1_f64(ptrue, p1 + rr + 1 * vl), vx1);
                        a2 = svmla_f64_x(ptrue, a2, svld1_f64(ptrue, p1 + rr + 2 * vl), vx1);
                        a3 = svmla_f64_x(ptrue, a3, svld1_f64(ptrue, p1 + rr + 3 * vl), vx1);

                        a0 = svmla_f64_x(ptrue, a0, svld1_f64(ptrue, p2 + rr + 0 * vl), vx2);
                        a1 = svmla_f64_x(ptrue, a1, svld1_f64(ptrue, p2 + rr + 1 * vl), vx2);
                        a2 = svmla_f64_x(ptrue, a2, svld1_f64(ptrue, p2 + rr + 2 * vl), vx2);
                        a3 = svmla_f64_x(ptrue, a3, svld1_f64(ptrue, p2 + rr + 3 * vl), vx2);

                        a0 = svmla_f64_x(ptrue, a0, svld1_f64(ptrue, p3 + rr + 0 * vl), vx3);
                        a1 = svmla_f64_x(ptrue, a1, svld1_f64(ptrue, p3 + rr + 1 * vl), vx3);
                        a2 = svmla_f64_x(ptrue, a2, svld1_f64(ptrue, p3 + rr + 2 * vl), vx3);
                        a3 = svmla_f64_x(ptrue, a3, svld1_f64(ptrue, p3 + rr + 3 * vl), vx3);

                        svst1_f64(ptrue, tmp256 + rr + 0 * vl, a0);
                        svst1_f64(ptrue, tmp256 + rr + 1 * vl, a1);
                        svst1_f64(ptrue, tmp256 + rr + 2 * vl, a2);
                        svst1_f64(ptrue, tmp256 + rr + 3 * vl, a3);
                    }
                } else {
                    for (int rr = 0; rr < 256; rr += step4) {
                        svfloat64_t a0 = svld1_f64(ptrue, tmp256 + rr + 0 * vl);
                        svfloat64_t a1 = svld1_f64(ptrue, tmp256 + rr + 1 * vl);
                        svfloat64_t a2 = svld1_f64(ptrue, tmp256 + rr + 2 * vl);
                        svfloat64_t a3 = svld1_f64(ptrue, tmp256 + rr + 3 * vl);

                        a0 = svmla_f64_x(ptrue, a0, svld1_f64(ptrue, p0 + rr + 0 * vl), vx0);
                        a1 = svmla_f64_x(ptrue, a1, svld1_f64(ptrue, p0 + rr + 1 * vl), vx0);
                        a2 = svmla_f64_x(ptrue, a2, svld1_f64(ptrue, p0 + rr + 2 * vl), vx0);
                        a3 = svmla_f64_x(ptrue, a3, svld1_f64(ptrue, p0 + rr + 3 * vl), vx0);

                        a0 = svmla_f64_x(ptrue, a0, svld1_f64(ptrue, p1 + rr + 0 * vl), vx1);
                        a1 = svmla_f64_x(ptrue, a1, svld1_f64(ptrue, p1 + rr + 1 * vl), vx1);
                        a2 = svmla_f64_x(ptrue, a2, svld1_f64(ptrue, p1 + rr + 2 * vl), vx1);
                        a3 = svmla_f64_x(ptrue, a3, svld1_f64(ptrue, p1 + rr + 3 * vl), vx1);

                        a0 = svmla_f64_x(ptrue, a0, svld1_f64(ptrue, p2 + rr + 0 * vl), vx2);
                        a1 = svmla_f64_x(ptrue, a1, svld1_f64(ptrue, p2 + rr + 1 * vl), vx2);
                        a2 = svmla_f64_x(ptrue, a2, svld1_f64(ptrue, p2 + rr + 2 * vl), vx2);
                        a3 = svmla_f64_x(ptrue, a3, svld1_f64(ptrue, p2 + rr + 3 * vl), vx2);

                        a0 = svmla_f64_x(ptrue, a0, svld1_f64(ptrue, p3 + rr + 0 * vl), vx3);
                        a1 = svmla_f64_x(ptrue, a1, svld1_f64(ptrue, p3 + rr + 1 * vl), vx3);
                        a2 = svmla_f64_x(ptrue, a2, svld1_f64(ptrue, p3 + rr + 2 * vl), vx3);
                        a3 = svmla_f64_x(ptrue, a3, svld1_f64(ptrue, p3 + rr + 3 * vl), vx3);

                        svst1_f64(ptrue, tmp256 + rr + 0 * vl, a0);
                        svst1_f64(ptrue, tmp256 + rr + 1 * vl, a1);
                        svst1_f64(ptrue, tmp256 + rr + 2 * vl, a2);
                        svst1_f64(ptrue, tmp256 + rr + 3 * vl, a3);
                    }
                }
            }
            for (; col < m; ++col) {
                svfloat64_t vx0 = svdup_n_f64(curX[col]);
                const double* p0 = panel + (size_t)col * lda + r0;
                for (int rr = 0; rr < 256; rr += step4) {
                    svfloat64_t a0 = svmla_f64_x(ptrue, svld1_f64(ptrue, tmp256 + rr + 0 * vl), svld1_f64(ptrue, p0 + rr + 0 * vl), vx0);
                    svfloat64_t a1 = svmla_f64_x(ptrue, svld1_f64(ptrue, tmp256 + rr + 1 * vl), svld1_f64(ptrue, p0 + rr + 1 * vl), vx0);
                    svfloat64_t a2 = svmla_f64_x(ptrue, svld1_f64(ptrue, tmp256 + rr + 2 * vl), svld1_f64(ptrue, p0 + rr + 2 * vl), vx0);
                    svfloat64_t a3 = svmla_f64_x(ptrue, svld1_f64(ptrue, tmp256 + rr + 3 * vl), svld1_f64(ptrue, p0 + rr + 3 * vl), vx0);
                    svst1_f64(ptrue, tmp256 + rr + 0 * vl, a0);
                    svst1_f64(ptrue, tmp256 + rr + 1 * vl, a1);
                    svst1_f64(ptrue, tmp256 + rr + 2 * vl, a2);
                    svst1_f64(ptrue, tmp256 + rr + 3 * vl, a3);
                }
            }
            ScatterTmpChunk1<Mode>(r0, 256, tmp256, rowIds, x, colHi, colToTop, topBuf, topDirtyLo, topDirtyHi);
        }
    }

    const int blockRows = std::min(64, step4);
    alignas(64) double tmp[64];
    for (; r0 + blockRows <= rEnd; r0 += blockRows) {
        svfloat64_t a0 = svdup_n_f64(0.0), a1 = svdup_n_f64(0.0);
        svfloat64_t a2 = svdup_n_f64(0.0), a3 = svdup_n_f64(0.0);
        int col = 0;
        for (; col + 4 <= m; col += 4) {
            svfloat64_t vx0 = svdup_n_f64(curX[col + 0]), vx1 = svdup_n_f64(curX[col + 1]);
            svfloat64_t vx2 = svdup_n_f64(curX[col + 2]), vx3 = svdup_n_f64(curX[col + 3]);
            const double* p0 = panel + (size_t)col * lda + r0;
            const double* p1 = p0 + lda, *p2 = p1 + lda, *p3 = p2 + lda;
            a0 = svmla_f64_x(ptrue, a0, svld1_f64(ptrue, p0 + 0 * vl), vx0);
            a1 = svmla_f64_x(ptrue, a1, svld1_f64(ptrue, p0 + 1 * vl), vx0);
            a2 = svmla_f64_x(ptrue, a2, svld1_f64(ptrue, p0 + 2 * vl), vx0);
            a3 = svmla_f64_x(ptrue, a3, svld1_f64(ptrue, p0 + 3 * vl), vx0);

            a0 = svmla_f64_x(ptrue, a0, svld1_f64(ptrue, p1 + 0 * vl), vx1);
            a1 = svmla_f64_x(ptrue, a1, svld1_f64(ptrue, p1 + 1 * vl), vx1);
            a2 = svmla_f64_x(ptrue, a2, svld1_f64(ptrue, p1 + 2 * vl), vx1);
            a3 = svmla_f64_x(ptrue, a3, svld1_f64(ptrue, p1 + 3 * vl), vx1);

            a0 = svmla_f64_x(ptrue, a0, svld1_f64(ptrue, p2 + 0 * vl), vx2);
            a1 = svmla_f64_x(ptrue, a1, svld1_f64(ptrue, p2 + 1 * vl), vx2);
            a2 = svmla_f64_x(ptrue, a2, svld1_f64(ptrue, p2 + 2 * vl), vx2);
            a3 = svmla_f64_x(ptrue, a3, svld1_f64(ptrue, p2 + 3 * vl), vx2);

            a0 = svmla_f64_x(ptrue, a0, svld1_f64(ptrue, p3 + 0 * vl), vx3);
            a1 = svmla_f64_x(ptrue, a1, svld1_f64(ptrue, p3 + 1 * vl), vx3);
            a2 = svmla_f64_x(ptrue, a2, svld1_f64(ptrue, p3 + 2 * vl), vx3);
            a3 = svmla_f64_x(ptrue, a3, svld1_f64(ptrue, p3 + 3 * vl), vx3);
        }
        for (; col < m; ++col) {
            svfloat64_t vx0 = svdup_n_f64(curX[col]);
            const double* p0 = panel + (size_t)col * lda + r0;
            a0 = svmla_f64_x(ptrue, a0, svld1_f64(ptrue, p0 + 0 * vl), vx0);
            a1 = svmla_f64_x(ptrue, a1, svld1_f64(ptrue, p0 + 1 * vl), vx0);
            a2 = svmla_f64_x(ptrue, a2, svld1_f64(ptrue, p0 + 2 * vl), vx0);
            a3 = svmla_f64_x(ptrue, a3, svld1_f64(ptrue, p0 + 3 * vl), vx0);
        }
        svst1_f64(ptrue, tmp + 0 * vl, a0);
        svst1_f64(ptrue, tmp + 1 * vl, a1);
        svst1_f64(ptrue, tmp + 2 * vl, a2);
        svst1_f64(ptrue, tmp + 3 * vl, a3);
        ScatterTmpChunk1<Mode>(r0, blockRows, tmp, rowIds, x, colHi, colToTop, topBuf, topDirtyLo, topDirtyHi);
    }
    for (; r0 < rEnd; r0 += vl) {
        const int rem = std::min(vl, rEnd - r0);
        svbool_t pg = svwhilelt_b64(0, rem);
        svfloat64_t a0 = svdup_n_f64(0.0);
        for (int col = 0; col < m; ++col) {
            a0 = svmla_f64_m(pg, a0, svld1_f64(pg, panel + (size_t)col * lda + r0), svdup_n_f64(curX[col]));
        }
        svst1_f64(pg, tmp, a0);
        ScatterTmpChunk1<Mode>(r0, rem, tmp, rowIds, x, colHi, colToTop, topBuf, topDirtyLo, topDirtyHi);
    }
}

inline void L21GemvToBuf1(int m, int lda, const double* __restrict panel,
                          const double* __restrict curX, double* __restrict outBuf) noexcept {
    const int cnt = lda - m;
    if (cnt <= 0) return;
    const int vl = (int)svcntd();
    const int step4 = 4 * vl;
    const svbool_t ptrue = svptrue_b64();
    int k = 0;
    for (; k + step4 <= cnt; k += step4) {
        svfloat64_t a0 = svdup_n_f64(0.0), a1 = svdup_n_f64(0.0);
        svfloat64_t a2 = svdup_n_f64(0.0), a3 = svdup_n_f64(0.0);
        int col = 0;
        for (; col + 4 <= m; col += 4) {
            svfloat64_t vx0 = svdup_n_f64(curX[col + 0]), vx1 = svdup_n_f64(curX[col + 1]);
            svfloat64_t vx2 = svdup_n_f64(curX[col + 2]), vx3 = svdup_n_f64(curX[col + 3]);
            const double* p0 = panel + (size_t)col * lda + m + k;
            const double* p1 = p0 + lda, *p2 = p1 + lda, *p3 = p2 + lda;
            a0 = svmla_f64_x(ptrue, a0, svld1_f64(ptrue, p0 + 0 * vl), vx0);
            a1 = svmla_f64_x(ptrue, a1, svld1_f64(ptrue, p0 + 1 * vl), vx0);
            a2 = svmla_f64_x(ptrue, a2, svld1_f64(ptrue, p0 + 2 * vl), vx0);
            a3 = svmla_f64_x(ptrue, a3, svld1_f64(ptrue, p0 + 3 * vl), vx0);

            a0 = svmla_f64_x(ptrue, a0, svld1_f64(ptrue, p1 + 0 * vl), vx1);
            a1 = svmla_f64_x(ptrue, a1, svld1_f64(ptrue, p1 + 1 * vl), vx1);
            a2 = svmla_f64_x(ptrue, a2, svld1_f64(ptrue, p1 + 2 * vl), vx1);
            a3 = svmla_f64_x(ptrue, a3, svld1_f64(ptrue, p1 + 3 * vl), vx1);

            a0 = svmla_f64_x(ptrue, a0, svld1_f64(ptrue, p2 + 0 * vl), vx2);
            a1 = svmla_f64_x(ptrue, a1, svld1_f64(ptrue, p2 + 1 * vl), vx2);
            a2 = svmla_f64_x(ptrue, a2, svld1_f64(ptrue, p2 + 2 * vl), vx2);
            a3 = svmla_f64_x(ptrue, a3, svld1_f64(ptrue, p2 + 3 * vl), vx2);

            a0 = svmla_f64_x(ptrue, a0, svld1_f64(ptrue, p3 + 0 * vl), vx3);
            a1 = svmla_f64_x(ptrue, a1, svld1_f64(ptrue, p3 + 1 * vl), vx3);
            a2 = svmla_f64_x(ptrue, a2, svld1_f64(ptrue, p3 + 2 * vl), vx3);
            a3 = svmla_f64_x(ptrue, a3, svld1_f64(ptrue, p3 + 3 * vl), vx3);
        }
        for (; col < m; ++col) {
            svfloat64_t vx0 = svdup_n_f64(curX[col]);
            const double* p0 = panel + (size_t)col * lda + m + k;
            a0 = svmla_f64_x(ptrue, a0, svld1_f64(ptrue, p0 + 0 * vl), vx0);
            a1 = svmla_f64_x(ptrue, a1, svld1_f64(ptrue, p0 + 1 * vl), vx0);
            a2 = svmla_f64_x(ptrue, a2, svld1_f64(ptrue, p0 + 2 * vl), vx0);
            a3 = svmla_f64_x(ptrue, a3, svld1_f64(ptrue, p0 + 3 * vl), vx0);
        }
        svst1_f64(ptrue, outBuf + k + 0 * vl, a0);
        svst1_f64(ptrue, outBuf + k + 1 * vl, a1);
        svst1_f64(ptrue, outBuf + k + 2 * vl, a2);
        svst1_f64(ptrue, outBuf + k + 3 * vl, a3);
    }
    for (; k < cnt; k += vl) {
        svbool_t pg = svwhilelt_b64(k, cnt);
        svfloat64_t a0 = svdup_n_f64(0.0);
        for (int col = 0; col < m; ++col) {
            a0 = svmla_f64_m(pg, a0, svld1_f64(pg, panel + (size_t)col * lda + m + k), svdup_n_f64(curX[col]));
        }
        svst1_f64(pg, outBuf + k, a0);
    }
}

inline void L21TransGatherGemv1(int m, int lda, int rBeg, int rEnd,
                                const double* __restrict panel, const int32_t* __restrict rowIds,
                                const double* __restrict x, double* __restrict uBuf, double* __restrict wOut) noexcept {
    const int cnt = rEnd - rBeg;
    if (cnt <= 0) {
        std::memset(wOut, 0, (size_t)m * sizeof(double));
        return;
    }
    if (m == 1) {
        const double* c0 = panel + rBeg;
        double s0 = 0.0;
        for (int k = 0; k < cnt; ++k) s0 += c0[k] * x[rowIds[rBeg + k]];
        wOut[0] = s0;
        return;
    }
    for (int k = 0; k < cnt; ++k) {
        if (k + 20 < cnt) PrefetchReadT0(&x[rowIds[rBeg + k + 20]]);
        uBuf[k] = x[rowIds[rBeg + k]];
    }
    const int vl = (int)svcntd();
    const svbool_t ptrue = svptrue_b64();
    std::memset(wOut, 0, (size_t)m * sizeof(double));
    // L1-tiled kBlock = 512 keeps uBuf[k0..k0+512] (4 KB) hot in L1d across all m columns,
    // and 8-col unrolling halves uBuf load bandwidth.
    for (int k0 = 0; k0 < cnt; k0 += 512) {
        const int kEnd = std::min(k0 + 512, cnt);
        int col = 0;
        for (; col + 8 <= m; col += 8) {
            const double* c0 = panel + (size_t)(col + 0) * lda + rBeg;
            const double* c1 = c0 + lda, *c2 = c1 + lda, *c3 = c2 + lda;
            const double* c4 = c3 + lda, *c5 = c4 + lda, *c6 = c5 + lda, *c7 = c6 + lda;
            svfloat64_t s0 = svdup_n_f64(0.0), s1 = svdup_n_f64(0.0);
            svfloat64_t s2 = svdup_n_f64(0.0), s3 = svdup_n_f64(0.0);
            svfloat64_t s4 = svdup_n_f64(0.0), s5 = svdup_n_f64(0.0);
            svfloat64_t s6 = svdup_n_f64(0.0), s7 = svdup_n_f64(0.0);
            for (int k = k0; k < kEnd; k += vl) {
                svbool_t pg = svwhilelt_b64(k, kEnd);
                svfloat64_t vu = svld1_f64(pg, uBuf + k);
                s0 = svmla_f64_m(pg, s0, svld1_f64(pg, c0 + k), vu);
                s1 = svmla_f64_m(pg, s1, svld1_f64(pg, c1 + k), vu);
                s2 = svmla_f64_m(pg, s2, svld1_f64(pg, c2 + k), vu);
                s3 = svmla_f64_m(pg, s3, svld1_f64(pg, c3 + k), vu);
                s4 = svmla_f64_m(pg, s4, svld1_f64(pg, c4 + k), vu);
                s5 = svmla_f64_m(pg, s5, svld1_f64(pg, c5 + k), vu);
                s6 = svmla_f64_m(pg, s6, svld1_f64(pg, c6 + k), vu);
                s7 = svmla_f64_m(pg, s7, svld1_f64(pg, c7 + k), vu);
            }
            wOut[col + 0] += svaddv_f64(ptrue, s0);
            wOut[col + 1] += svaddv_f64(ptrue, s1);
            wOut[col + 2] += svaddv_f64(ptrue, s2);
            wOut[col + 3] += svaddv_f64(ptrue, s3);
            wOut[col + 4] += svaddv_f64(ptrue, s4);
            wOut[col + 5] += svaddv_f64(ptrue, s5);
            wOut[col + 6] += svaddv_f64(ptrue, s6);
            wOut[col + 7] += svaddv_f64(ptrue, s7);
        }
        for (; col + 4 <= m; col += 4) {
            const double* c0 = panel + (size_t)(col + 0) * lda + rBeg;
            const double* c1 = c0 + lda, *c2 = c1 + lda, *c3 = c2 + lda;
            svfloat64_t s0 = svdup_n_f64(0.0), s1 = svdup_n_f64(0.0);
            svfloat64_t s2 = svdup_n_f64(0.0), s3 = svdup_n_f64(0.0);
            for (int k = k0; k < kEnd; k += vl) {
                svbool_t pg = svwhilelt_b64(k, kEnd);
                svfloat64_t vu = svld1_f64(pg, uBuf + k);
                s0 = svmla_f64_m(pg, s0, svld1_f64(pg, c0 + k), vu);
                s1 = svmla_f64_m(pg, s1, svld1_f64(pg, c1 + k), vu);
                s2 = svmla_f64_m(pg, s2, svld1_f64(pg, c2 + k), vu);
                s3 = svmla_f64_m(pg, s3, svld1_f64(pg, c3 + k), vu);
            }
            wOut[col + 0] += svaddv_f64(ptrue, s0);
            wOut[col + 1] += svaddv_f64(ptrue, s1);
            wOut[col + 2] += svaddv_f64(ptrue, s2);
            wOut[col + 3] += svaddv_f64(ptrue, s3);
        }
        for (; col < m; ++col) {
            const double* c0 = panel + (size_t)col * lda + rBeg;
            svfloat64_t s0 = svdup_n_f64(0.0);
            for (int k = k0; k < kEnd; k += vl) {
                svbool_t pg = svwhilelt_b64(k, kEnd);
                s0 = svmla_f64_m(pg, s0, svld1_f64(pg, c0 + k), svld1_f64(pg, uBuf + k));
            }
            wOut[col] += svaddv_f64(ptrue, s0);
        }
    }
}

inline void ForwardDiagMulti(int bj, int m, int lda, int nRhs,
                             const NcsLdlFactorData& f, const double* __restrict panel,
                             int swapBeg, int swapEnd, int p2x2Beg, int p2x2End,
                             double* __restrict curX, double* __restrict w) noexcept {
    const int vl = (int)svcntd();
    for (int s = swapBeg; s < swapEnd; ++s) {
        double* r1 = curX + (size_t)f.swaps[2 * s] * nRhs;
        double* r2 = curX + (size_t)f.swaps[2 * s + 1] * nRhs;
        for (int c = 0; c < nRhs; ++c) std::swap(r1[c], r2[c]);
    }
    std::memcpy(w, curX, (size_t)m * nRhs * sizeof(double));
    int col = 0;
    for (; col + 4 <= m; col += 4) {
        const double* c0 = panel + (size_t)(col + 0) * lda;
        const double* c1 = c0 + lda;
        const double* c2 = c1 + lda;
        const double* c3 = c2 + lda;
        double* wc0 = w + (size_t)(col + 0) * nRhs;
        double* wc1 = w + (size_t)(col + 1) * nRhs;
        double* wc2 = w + (size_t)(col + 2) * nRhs;
        double* wc3 = w + (size_t)(col + 3) * nRhs;
        const svfloat64_t vl10 = svdup_n_f64(c0[col + 1]);
        const svfloat64_t vl20 = svdup_n_f64(c0[col + 2]), vl21 = svdup_n_f64(c1[col + 2]);
        const svfloat64_t vl30 = svdup_n_f64(c0[col + 3]), vl31 = svdup_n_f64(c1[col + 3]), vl32 = svdup_n_f64(c2[col + 3]);
        for (int c = 0; c < nRhs; c += vl) {
            svbool_t pg = svwhilelt_b64(c, nRhs);
            svfloat64_t vw0 = svld1_f64(pg, wc0 + c);
            svfloat64_t vw1 = svmls_f64_x(pg, svld1_f64(pg, wc1 + c), vl10, vw0);
            svfloat64_t vw2 = svmls_f64_x(pg, svmls_f64_x(pg, svld1_f64(pg, wc2 + c), vl20, vw0), vl21, vw1);
            svfloat64_t vw3 = svmls_f64_x(pg, svmls_f64_x(pg, svmls_f64_x(pg, svld1_f64(pg, wc3 + c), vl30, vw0), vl31, vw1), vl32, vw2);
            svst1_f64(pg, wc1 + c, vw1);
            svst1_f64(pg, wc2 + c, vw2);
            svst1_f64(pg, wc3 + c, vw3);
            for (int row = col + 4; row < m; ++row) {
                double* wr = w + (size_t)row * nRhs + c;
                svfloat64_t vwr = svld1_f64(pg, wr);
                vwr = svmls_f64_x(pg, vwr, svdup_n_f64(c0[row]), vw0);
                vwr = svmls_f64_x(pg, vwr, svdup_n_f64(c1[row]), vw1);
                vwr = svmls_f64_x(pg, vwr, svdup_n_f64(c2[row]), vw2);
                vwr = svmls_f64_x(pg, vwr, svdup_n_f64(c3[row]), vw3);
                svst1_f64(pg, wr, vwr);
            }
        }
    }
    for (; col < m; ++col) {
        const double* lCol = panel + (size_t)col * lda;
        const double* wCol = w + (size_t)col * nRhs;
        for (int row = col + 1; row < m; ++row) {
            const double lij = lCol[row];
            if (lij == 0.0) continue;
            double* wRow = w + (size_t)row * nRhs;
            svfloat64_t vlij = svdup_n_f64(lij);
            for (int c = 0; c < nRhs; c += vl) {
                svbool_t pg = svwhilelt_b64(c, nRhs);
                svst1_f64(pg, wRow + c, svmls_f64_x(pg, svld1_f64(pg, wRow + c), vlij, svld1_f64(pg, wCol + c)));
            }
        }
    }
    for (int i = 0; i < m; ++i) {
        svfloat64_t vdi = svdup_n_f64(f.diagInv[bj + i]);
        double* xi = curX + (size_t)i * nRhs;
        const double* wi = w + (size_t)i * nRhs;
        for (int c = 0; c < nRhs; c += vl) {
            svbool_t pg = svwhilelt_b64(c, nRhs);
            svst1_f64(pg, xi + c, svmul_f64_x(pg, vdi, svld1_f64(pg, wi + c)));
        }
    }
    for (int k = p2x2Beg; k < p2x2End; ++k) {
        const int j2 = f.row2x2[k] - bj;
        svfloat64_t vq = svdup_n_f64(f.q2x2[k]);
        double* x0 = curX + (size_t)j2 * nRhs;
        double* x1 = curX + (size_t)(j2 + 1) * nRhs;
        const double* w0 = w + (size_t)j2 * nRhs;
        const double* w1 = w + (size_t)(j2 + 1) * nRhs;
        for (int c = 0; c < nRhs; c += vl) {
            svbool_t pg = svwhilelt_b64(c, nRhs);
            svst1_f64(pg, x0 + c, svmla_f64_x(pg, svld1_f64(pg, x0 + c), vq, svld1_f64(pg, w1 + c)));
            svst1_f64(pg, x1 + c, svmla_f64_x(pg, svld1_f64(pg, x1 + c), vq, svld1_f64(pg, w0 + c)));
        }
    }
}

template <int Mode>
void L21GemmScatterMulti(int m, int lda, int rBeg, int rEnd, int nRhs,
                         const double* __restrict panel, const double* __restrict curX,
                         const int32_t* __restrict rowIds, double* __restrict yP,
                         int colHi, const int32_t* __restrict colToTop,
                         double* __restrict topBuf, int& topDirtyLo, int& topDirtyHi) noexcept {
    (void)colHi; (void)colToTop; (void)topBuf; (void)topDirtyLo; (void)topDirtyHi;
    if (rBeg >= rEnd) return;
    const int vl = (int)svcntd();
    alignas(64) double out8[8][32];
    for (int c0 = 0; c0 < nRhs; c0 += vl) {
        const int cRem = std::min(vl, nRhs - c0);
        svbool_t pg = svwhilelt_b64(0, cRem);
        int r0 = rBeg;
        // 8-row x VL register-blocked GEMM micro-kernel (8x reuse of curX, 8 independent FMA chains)
        for (; r0 + 8 <= rEnd; r0 += 8) {
            svfloat64_t a0 = svdup_n_f64(0.0), a1 = svdup_n_f64(0.0);
            svfloat64_t a2 = svdup_n_f64(0.0), a3 = svdup_n_f64(0.0);
            svfloat64_t a4 = svdup_n_f64(0.0), a5 = svdup_n_f64(0.0);
            svfloat64_t a6 = svdup_n_f64(0.0), a7 = svdup_n_f64(0.0);
            for (int col = 0; col < m; ++col) {
                svfloat64_t vx = svld1_f64(pg, curX + (size_t)col * nRhs + c0);
                const double* p = panel + (size_t)col * lda + r0;
                a0 = svmla_f64_x(pg, a0, vx, svdup_n_f64(p[0]));
                a1 = svmla_f64_x(pg, a1, vx, svdup_n_f64(p[1]));
                a2 = svmla_f64_x(pg, a2, vx, svdup_n_f64(p[2]));
                a3 = svmla_f64_x(pg, a3, vx, svdup_n_f64(p[3]));
                a4 = svmla_f64_x(pg, a4, vx, svdup_n_f64(p[4]));
                a5 = svmla_f64_x(pg, a5, vx, svdup_n_f64(p[5]));
                a6 = svmla_f64_x(pg, a6, vx, svdup_n_f64(p[6]));
                a7 = svmla_f64_x(pg, a7, vx, svdup_n_f64(p[7]));
            }
            if constexpr (Mode == 0) {
                auto subStore = [&](int k, svfloat64_t av) {
                    double* dst = yP + (size_t)rowIds[r0 + k] * nRhs + c0;
                    svst1_f64(pg, dst, svsub_f64_x(pg, svld1_f64(pg, dst), av));
                };
                subStore(0, a0); subStore(1, a1); subStore(2, a2); subStore(3, a3);
                subStore(4, a4); subStore(5, a5); subStore(6, a6); subStore(7, a7);
            } else {
                svst1_f64(pg, out8[0], a0); svst1_f64(pg, out8[1], a1);
                svst1_f64(pg, out8[2], a2); svst1_f64(pg, out8[3], a3);
                svst1_f64(pg, out8[4], a4); svst1_f64(pg, out8[5], a5);
                svst1_f64(pg, out8[6], a6); svst1_f64(pg, out8[7], a7);
                for (int k = 0; k < 8; ++k) {
                    const int row = rowIds[r0 + k];
                    if constexpr (Mode == 1) {
                        if (row < colHi) {
                            double* dst = yP + (size_t)row * nRhs + c0;
                            svst1_f64(pg, dst, svsub_f64_x(pg, svld1_f64(pg, dst), svld1_f64(pg, out8[k])));
                        } else {
                            int tc = colToTop[row];
                            if (tc < topDirtyLo) topDirtyLo = tc;
                            if (tc > topDirtyHi) topDirtyHi = tc;
                            double* dst = topBuf + (size_t)tc * nRhs + c0;
                            svst1_f64(pg, dst, svadd_f64_x(pg, svld1_f64(pg, dst), svld1_f64(pg, out8[k])));
                        }
                    } else if constexpr (Mode == 2) {
                        double* dst = yP + (size_t)row * nRhs + c0;
                        if (row < colHi) svst1_f64(pg, dst, svsub_f64_x(pg, svld1_f64(pg, dst), svld1_f64(pg, out8[k])));
                        else for (int c = 0; c < cRem; ++c) AtomicSubDouble(dst + c, out8[k][c]);
                    } else {
                        double* dst = yP + (size_t)row * nRhs + c0;
                        for (int c = 0; c < cRem; ++c) AtomicSubDouble(dst + c, out8[k][c]);
                    }
                }
            }
        }
        for (; r0 < rEnd; ++r0) {
            svfloat64_t a0 = svdup_n_f64(0.0);
            for (int col = 0; col < m; ++col) {
                a0 = svmla_f64_x(pg, a0, svld1_f64(pg, curX + (size_t)col * nRhs + c0),
                                 svdup_n_f64(panel[(size_t)col * lda + r0]));
            }
            const int row = rowIds[r0];
            if constexpr (Mode == 0) {
                double* dst = yP + (size_t)row * nRhs + c0;
                svst1_f64(pg, dst, svsub_f64_x(pg, svld1_f64(pg, dst), a0));
            } else if constexpr (Mode == 1) {
                if (row < colHi) {
                    double* dst = yP + (size_t)row * nRhs + c0;
                    svst1_f64(pg, dst, svsub_f64_x(pg, svld1_f64(pg, dst), a0));
                } else {
                    int tc = colToTop[row];
                    if (tc < topDirtyLo) topDirtyLo = tc;
                    if (tc > topDirtyHi) topDirtyHi = tc;
                    double* dst = topBuf + (size_t)tc * nRhs + c0;
                    svst1_f64(pg, dst, svadd_f64_x(pg, svld1_f64(pg, dst), a0));
                }
            } else if constexpr (Mode == 2) {
                double* dst = yP + (size_t)row * nRhs + c0;
                if (row < colHi) svst1_f64(pg, dst, svsub_f64_x(pg, svld1_f64(pg, dst), a0));
                else {
                    svst1_f64(pg, out8[0], a0);
                    for (int c = 0; c < cRem; ++c) AtomicSubDouble(dst + c, out8[0][c]);
                }
            } else {
                double* dst = yP + (size_t)row * nRhs + c0;
                svst1_f64(pg, out8[0], a0);
                for (int c = 0; c < cRem; ++c) AtomicSubDouble(dst + c, out8[0][c]);
            }
        }
    }
}

inline void L21GemmToBufMulti(int m, int lda, int nRhs,
                              const double* __restrict panel, const double* __restrict curX,
                              double* __restrict outBuf) noexcept {
    if (lda <= m) return;
    const int vl = (int)svcntd();
    for (int c0 = 0; c0 < nRhs; c0 += vl) {
        svbool_t pg = svwhilelt_b64(c0, nRhs);
        int r0 = m;
        for (; r0 + 8 <= lda; r0 += 8) {
            svfloat64_t a0 = svdup_n_f64(0.0), a1 = svdup_n_f64(0.0);
            svfloat64_t a2 = svdup_n_f64(0.0), a3 = svdup_n_f64(0.0);
            svfloat64_t a4 = svdup_n_f64(0.0), a5 = svdup_n_f64(0.0);
            svfloat64_t a6 = svdup_n_f64(0.0), a7 = svdup_n_f64(0.0);
            for (int col = 0; col < m; ++col) {
                svfloat64_t vx = svld1_f64(pg, curX + (size_t)col * nRhs + c0);
                const double* p = panel + (size_t)col * lda + r0;
                a0 = svmla_f64_x(pg, a0, vx, svdup_n_f64(p[0]));
                a1 = svmla_f64_x(pg, a1, vx, svdup_n_f64(p[1]));
                a2 = svmla_f64_x(pg, a2, vx, svdup_n_f64(p[2]));
                a3 = svmla_f64_x(pg, a3, vx, svdup_n_f64(p[3]));
                a4 = svmla_f64_x(pg, a4, vx, svdup_n_f64(p[4]));
                a5 = svmla_f64_x(pg, a5, vx, svdup_n_f64(p[5]));
                a6 = svmla_f64_x(pg, a6, vx, svdup_n_f64(p[6]));
                a7 = svmla_f64_x(pg, a7, vx, svdup_n_f64(p[7]));
            }
            const int base = r0 - m;
            svst1_f64(pg, outBuf + (size_t)(base + 0) * nRhs + c0, a0);
            svst1_f64(pg, outBuf + (size_t)(base + 1) * nRhs + c0, a1);
            svst1_f64(pg, outBuf + (size_t)(base + 2) * nRhs + c0, a2);
            svst1_f64(pg, outBuf + (size_t)(base + 3) * nRhs + c0, a3);
            svst1_f64(pg, outBuf + (size_t)(base + 4) * nRhs + c0, a4);
            svst1_f64(pg, outBuf + (size_t)(base + 5) * nRhs + c0, a5);
            svst1_f64(pg, outBuf + (size_t)(base + 6) * nRhs + c0, a6);
            svst1_f64(pg, outBuf + (size_t)(base + 7) * nRhs + c0, a7);
        }
        for (; r0 < lda; ++r0) {
            svfloat64_t a0 = svdup_n_f64(0.0);
            for (int col = 0; col < m; ++col) {
                a0 = svmla_f64_x(pg, a0, svld1_f64(pg, curX + (size_t)col * nRhs + c0),
                                 svdup_n_f64(panel[(size_t)col * lda + r0]));
            }
            svst1_f64(pg, outBuf + (size_t)(r0 - m) * nRhs + c0, a0);
        }
    }
}

inline void L21TransGatherGemmMulti(int m, int lda, int rBeg, int rEnd, int nRhs,
                                    const double* __restrict panel, const int32_t* __restrict rowIds,
                                    const double* __restrict yP, double* __restrict uBuf,
                                    double* __restrict wOut) noexcept {
    const int cnt = rEnd - rBeg;
    std::memset(wOut, 0, (size_t)m * nRhs * sizeof(double));
    if (cnt <= 0) return;
    for (int k = 0; k < cnt; ++k) {
        if (k + 12 < cnt) PrefetchReadT0(yP + (size_t)rowIds[rBeg + k + 12] * nRhs);
        std::memcpy(uBuf + (size_t)k * nRhs, yP + (size_t)rowIds[rBeg + k] * nRhs, (size_t)nRhs * sizeof(double));
    }
    const int vl = (int)svcntd();
    for (int c0 = 0; c0 < nRhs; c0 += vl) {
        svbool_t pg = svwhilelt_b64(c0, nRhs);
        int col = 0;
        for (; col + 4 <= m; col += 4) {
            const double* l0 = panel + (size_t)(col + 0) * lda + rBeg;
            const double* l1 = l0 + lda, *l2 = l1 + lda, *l3 = l2 + lda;
            svfloat64_t s0 = svdup_n_f64(0.0), s1 = svdup_n_f64(0.0);
            svfloat64_t s2 = svdup_n_f64(0.0), s3 = svdup_n_f64(0.0);
            for (int k = 0; k < cnt; ++k) {
                svfloat64_t vu = svld1_f64(pg, uBuf + (size_t)k * nRhs + c0);
                s0 = svmla_f64_x(pg, s0, vu, svdup_n_f64(l0[k]));
                s1 = svmla_f64_x(pg, s1, vu, svdup_n_f64(l1[k]));
                s2 = svmla_f64_x(pg, s2, vu, svdup_n_f64(l2[k]));
                s3 = svmla_f64_x(pg, s3, vu, svdup_n_f64(l3[k]));
            }
            svst1_f64(pg, wOut + (size_t)(col + 0) * nRhs + c0, s0);
            svst1_f64(pg, wOut + (size_t)(col + 1) * nRhs + c0, s1);
            svst1_f64(pg, wOut + (size_t)(col + 2) * nRhs + c0, s2);
            svst1_f64(pg, wOut + (size_t)(col + 3) * nRhs + c0, s3);
        }
        for (; col < m; ++col) {
            const double* l0 = panel + (size_t)col * lda + rBeg;
            svfloat64_t s0 = svdup_n_f64(0.0);
            for (int k = 0; k < cnt; ++k) {
                s0 = svmla_f64_x(pg, s0, svld1_f64(pg, uBuf + (size_t)k * nRhs + c0), svdup_n_f64(l0[k]));
            }
            svst1_f64(pg, wOut + (size_t)col * nRhs + c0, s0);
        }
    }
}

inline void BackwardDiagMulti(int bj, int m, int lda, int nRhs, bool applyUpdate,
                              const NcsLdlFactorData& f, const double* __restrict panel,
                              int swapBeg, int swapEnd, int p2x2Beg, int p2x2End,
                              double* __restrict curX, const double* __restrict w) noexcept {
    const int vl = (int)svcntd();
    if (applyUpdate) {
        for (int i = 0; i < m; ++i) {
            svfloat64_t vdi = svdup_n_f64(f.diagInv[bj + i]);
            double* xi = curX + (size_t)i * nRhs;
            const double* wi = w + (size_t)i * nRhs;
            for (int c = 0; c < nRhs; c += vl) {
                svbool_t pg = svwhilelt_b64(c, nRhs);
                svst1_f64(pg, xi + c, svmls_f64_x(pg, svld1_f64(pg, xi + c), vdi, svld1_f64(pg, wi + c)));
            }
        }
        for (int k = p2x2Beg; k < p2x2End; ++k) {
            const int j2 = f.row2x2[k] - bj;
            svfloat64_t vq = svdup_n_f64(f.q2x2[k]);
            double* x0 = curX + (size_t)j2 * nRhs;
            double* x1 = curX + (size_t)(j2 + 1) * nRhs;
            const double* w0 = w + (size_t)j2 * nRhs;
            const double* w1 = w + (size_t)(j2 + 1) * nRhs;
            for (int c = 0; c < nRhs; c += vl) {
                svbool_t pg = svwhilelt_b64(c, nRhs);
                svst1_f64(pg, x0 + c, svmls_f64_x(pg, svld1_f64(pg, x0 + c), vq, svld1_f64(pg, w1 + c)));
                svst1_f64(pg, x1 + c, svmls_f64_x(pg, svld1_f64(pg, x1 + c), vq, svld1_f64(pg, w0 + c)));
            }
        }
    }
    int col = m - 1;
    for (; col >= 3; col -= 4) {
        const int c3i = col, c2i = col - 1, c1i = col - 2, c0i = col - 3;
        const double* c0 = panel + (size_t)c0i * lda;
        const double* c1 = c0 + lda, *c2 = c1 + lda, *c3 = c2 + lda;
        double* x0 = curX + (size_t)c0i * nRhs;
        double* x1 = curX + (size_t)c1i * nRhs;
        double* x2 = curX + (size_t)c2i * nRhs;
        double* x3 = curX + (size_t)c3i * nRhs;
        const svfloat64_t vl23 = svdup_n_f64(c2[c3i]);
        const svfloat64_t vl13 = svdup_n_f64(c1[c3i]), vl12 = svdup_n_f64(c1[c2i]);
        const svfloat64_t vl03 = svdup_n_f64(c0[c3i]), vl02 = svdup_n_f64(c0[c2i]), vl01 = svdup_n_f64(c0[c1i]);
        for (int c = 0; c < nRhs; c += vl) {
            svbool_t pg = svwhilelt_b64(c, nRhs);
            svfloat64_t s0 = svdup_n_f64(0.0), s1 = svdup_n_f64(0.0);
            svfloat64_t s2 = svdup_n_f64(0.0), s3 = svdup_n_f64(0.0);
            for (int row = c3i + 1; row < m; ++row) {
                svfloat64_t vx = svld1_f64(pg, curX + (size_t)row * nRhs + c);
                s0 = svmla_f64_x(pg, s0, vx, svdup_n_f64(c0[row]));
                s1 = svmla_f64_x(pg, s1, vx, svdup_n_f64(c1[row]));
                s2 = svmla_f64_x(pg, s2, vx, svdup_n_f64(c2[row]));
                s3 = svmla_f64_x(pg, s3, vx, svdup_n_f64(c3[row]));
            }
            svfloat64_t vx3 = svsub_f64_x(pg, svld1_f64(pg, x3 + c), s3);
            svfloat64_t vx2 = svmls_f64_x(pg, svsub_f64_x(pg, svld1_f64(pg, x2 + c), s2), vl23, vx3);
            svfloat64_t vx1 = svmls_f64_x(pg, svmls_f64_x(pg, svsub_f64_x(pg, svld1_f64(pg, x1 + c), s1), vl13, vx3), vl12, vx2);
            svfloat64_t vx0 = svmls_f64_x(pg, svmls_f64_x(pg, svmls_f64_x(pg, svsub_f64_x(pg, svld1_f64(pg, x0 + c), s0), vl03, vx3), vl02, vx2), vl01, vx1);
            svst1_f64(pg, x3 + c, vx3);
            svst1_f64(pg, x2 + c, vx2);
            svst1_f64(pg, x1 + c, vx1);
            svst1_f64(pg, x0 + c, vx0);
        }
    }
    for (; col >= 0; --col) {
        const double* lCol = panel + (size_t)col * lda;
        double* xCol = curX + (size_t)col * nRhs;
        for (int row = col + 1; row < m; ++row) {
            const double lij = lCol[row];
            if (lij == 0.0) continue;
            const double* xRow = curX + (size_t)row * nRhs;
            svfloat64_t vlij = svdup_n_f64(lij);
            for (int c = 0; c < nRhs; c += vl) {
                svbool_t pg = svwhilelt_b64(c, nRhs);
                svst1_f64(pg, xCol + c, svmls_f64_x(pg, svld1_f64(pg, xCol + c), vlij, svld1_f64(pg, xRow + c)));
            }
        }
    }
    for (int s = swapEnd - 1; s >= swapBeg; --s) {
        double* r1 = curX + (size_t)f.swaps[2 * s] * nRhs;
        double* r2 = curX + (size_t)f.swaps[2 * s + 1] * nRhs;
        for (int c = 0; c < nRhs; ++c) std::swap(r1[c], r2[c]);
    }
}

inline void ApplyPullMulti(int pBeg, int pEnd, int nRhs,
                           const PullSegment* __restrict pullSegs,
                           const int32_t* __restrict supRowIds,
                           const double* __restrict sendBuf,
                           double* __restrict yP) noexcept {
    const int vl = (int)svcntd();
    for (int p = pBeg; p < pEnd; ++p) {
        const PullSegment& seg = pullSegs[p];
        const double* __restrict sBase = sendBuf + (size_t)seg.sendRowPos * nRhs;
        const int32_t* __restrict rPtr = supRowIds + seg.rowPos;
        const int len = seg.len;
        for (int k = 0; k < len; ++k) {
            double* __restrict dst = yP + (size_t)rPtr[k] * nRhs;
            const double* __restrict src = sBase + (size_t)k * nRhs;
            for (int c = 0; c < nRhs; c += vl) {
                svbool_t pg = svwhilelt_b64(c, nRhs);
                svst1_f64(pg, dst + c, svsub_f64_x(pg, svld1_f64(pg, dst + c), svld1_f64(pg, src + c)));
            }
        }
    }
}

inline void BackupAndAxpy(int64_t len, double* __restrict sol,
                          double* __restrict prev, const double* __restrict corr) noexcept {
    const int64_t vl = (int64_t)svcntd();
    if (prev) {
        for (int64_t i = 0; i < len; i += vl) {
            svbool_t pg = svwhilelt_b64(i, len);
            svfloat64_t vs = svld1_f64(pg, sol + i);
            svst1_f64(pg, prev + i, vs);
            svst1_f64(pg, sol + i, svadd_f64_x(pg, vs, svld1_f64(pg, corr + i)));
        }
    } else {
        for (int64_t i = 0; i < len; i += vl) {
            svbool_t pg = svwhilelt_b64(i, len);
            svst1_f64(pg, sol + i, svadd_f64_x(pg, svld1_f64(pg, sol + i), svld1_f64(pg, corr + i)));
        }
    }
}

} // namespace k_sve
#pragma GCC pop_options

inline SimdKernels MakeSveTable() noexcept {
    return SimdKernels{
        "arm64-sve",
        k_sve::UnitLowerTrsv1,
        k_sve::UnitLowerTransTrsv1,
        {k_sve::L21GemvScatter1<0>, k_sve::L21GemvScatter1<1>, k_sve::L21GemvScatter1<2>, k_sve::L21GemvScatter1<3>},
        k_sve::L21GemvToBuf1,
        k_sve::L21TransGatherGemv1,
        k_sve::ForwardDiagMulti,
        {k_sve::L21GemmScatterMulti<0>, k_sve::L21GemmScatterMulti<1>, k_sve::L21GemmScatterMulti<2>, k_sve::L21GemmScatterMulti<3>},
        k_sve::L21GemmToBufMulti,
        k_sve::L21TransGatherGemmMulti,
        k_sve::BackwardDiagMulti,
        k_sve::ApplyPullMulti,
        k_sve::BackupAndAxpy
    };
}
#endif // NCS_HAS_ARM_SVE_HEADER
#endif // __aarch64__

// ============================================================================
// Runtime Hardware ISA Detection & Dynamic Override Dispatcher
// ============================================================================
struct CpuIsaCaps {
    bool hasAvx512 = false;
    bool hasAvx2 = false;
    bool hasSve = false;
    bool hasSveWide = false;
    bool hasNeon = false;

    static CpuIsaCaps detect() noexcept {
        CpuIsaCaps c;
#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
        __builtin_cpu_init();
        c.hasAvx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
        c.hasAvx512 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma");
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
        c.hasNeon = true;
#if defined(__linux__) && defined(NCS_HAS_ARM_SVE_HEADER)
        unsigned long hwcap = getauxval(AT_HWCAP);
        if ((hwcap & HWCAP_SVE) != 0) {
            c.hasSve = true;
            c.hasSveWide = (k_sve::GetSveDoubleLanes() >= 4);
        }
#endif
#endif
        return c;
    }
};

inline bool StrCaseEqPrefix(const char* s, const char* pat) noexcept {
    if (!s || !pat) return false;
    while (*pat) {
        char a = *s++;
        char b = *pat++;
        if (a >= 'A' && a <= 'Z') a = (char)(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = (char)(b - 'A' + 'a');
        if (a != b) return false;
    }
    return true;
}

inline const SimdKernels& GetSimdKernels() noexcept {
    static const CpuIsaCaps caps = CpuIsaCaps::detect();
    static const SimdKernels tblScalar = k_scalar::MakeTable();
#if defined(__x86_64__) || defined(_M_X64)
    static const SimdKernels tblAvx2 = MakeAvx2Table();
    static const SimdKernels tblAvx512 = MakeAvx512Table();
#elif defined(__aarch64__) || defined(_M_ARM64)
    static const SimdKernels tblNeon = k_neon::MakeTable();
#if defined(NCS_HAS_ARM_SVE_HEADER)
    static const SimdKernels tblSve = MakeSveTable();
#endif
#endif

    const char* env = std::getenv("NCS_EXTERNAL_LDL_ISA");
    if (env && *env && !StrCaseEqPrefix(env, "auto")) {
        if (StrCaseEqPrefix(env, "scalar") || StrCaseEqPrefix(env, "generic") || env[0] == '0') {
            return tblScalar;
        }
#if defined(__x86_64__) || defined(_M_X64)
        if (StrCaseEqPrefix(env, "avx512") && caps.hasAvx512) return tblAvx512;
        if (StrCaseEqPrefix(env, "avx2") && caps.hasAvx2) return tblAvx2;
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(NCS_HAS_ARM_SVE_HEADER)
        if (StrCaseEqPrefix(env, "sve") && caps.hasSve) return tblSve;
#endif
        if (StrCaseEqPrefix(env, "neon") || StrCaseEqPrefix(env, "asimd")) return tblNeon;
#endif
    }

#if defined(__x86_64__) || defined(_M_X64)
    if (caps.hasAvx512) return tblAvx512;
    if (caps.hasAvx2) return tblAvx2;
    return tblScalar;
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(NCS_HAS_ARM_SVE_HEADER)
    if (caps.hasSveWide) return tblSve;
#endif
    return tblNeon;
#else
    return tblScalar;
#endif
}

} // namespace ncs_ext

#endif // NCS_EXT_SIMD_KERNELS_HPP
