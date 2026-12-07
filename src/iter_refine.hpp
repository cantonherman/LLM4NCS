#ifndef NCS_EXT_ITER_REFINE_HPP
#define NCS_EXT_ITER_REFINE_HPP

#include "NcsLdlExtRefine.h"
#include "platform_arch.hpp"
#include "simd_kernels.hpp"
#include "solve_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

namespace ncs_ext {

// ============================================================================
// Matrix Metadata & LRU Cache (||A||_inf + NNZ-Balanced Thread Partition)
// ============================================================================
struct MatrixMetaFingerprint {
    int32_t n = 0;
    int32_t useLongPtr = 0;
    int64_t nnz = 0;
    const void* rowPtrAddr = nullptr;
    const int32_t* colAddr = nullptr;
    const double* valAddr = nullptr;
    uint64_t sampleHash = 0;
    int numThreads = 1;

    template <typename PtrT>
    static uint64_t computeSampleHash(int32_t n, const PtrT* rowPtr,
                                      const int32_t* colIdx, const double* vals) noexcept {
        uint64_t h = 0x9E3779B97F4A7C15ULL ^ (uint64_t)n;
        const int64_t nnz = (int64_t)rowPtr[n];
        h ^= (uint64_t)nnz * 0xBF58476D1CE4E5B9ULL;
        const int rStep = std::max(1, n / 64);
        for (int i = 0; i <= n; i += rStep) {
            h ^= (uint64_t)rowPtr[i];
            h *= 0x94D049BB133111EBULL;
        }
        if (nnz > 0) {
            const int64_t nzStep = std::max<int64_t>(1, nnz / 64);
            for (int64_t k = 0; k < nnz; k += nzStep) {
                uint64_t vbits = 0;
                std::memcpy(&vbits, &vals[k], sizeof(double));
                h ^= vbits ^ ((uint64_t)(uint32_t)colIdx[k] << 17);
                h *= 0x94D049BB133111EBULL;
                h ^= (h >> 31);
            }
            uint64_t vlast = 0;
            std::memcpy(&vlast, &vals[nnz - 1], sizeof(double));
            h ^= vlast ^ (uint64_t)(uint32_t)colIdx[nnz - 1];
        }
        return h;
    }

    bool operator==(const MatrixMetaFingerprint& o) const noexcept {
        return n == o.n && useLongPtr == o.useLongPtr && nnz == o.nnz &&
               rowPtrAddr == o.rowPtrAddr && colAddr == o.colAddr && valAddr == o.valAddr &&
               sampleHash == o.sampleHash && numThreads == o.numThreads;
    }
};

struct MatrixMeta {
    MatrixMetaFingerprint fp;
    double aInfNorm = 0.0;
    std::vector<int32_t> partRows;    // Length numThreads + 1: NNZ-balanced row ranges
    std::vector<int32_t> partMaxCol;  // Length numThreads: max column index touched in partition t
};

template <typename PtrT>
std::shared_ptr<const MatrixMeta> BuildMatrixMetaTyped(const NcsLdlUpperCsrMatrix& mat,
                                                       const PtrT* __restrict rowPtr,
                                                       int T,
                                                       const std::vector<int>& cpuMap) {
    const int n = mat.n;
    const int32_t* __restrict colIdx = mat.colIndices;
    const double* __restrict vals = mat.values;

    auto meta = std::make_shared<MatrixMeta>();
    meta->fp.n = n;
    meta->fp.useLongPtr = mat.useLongPtr;
    meta->fp.nnz = (n > 0) ? (int64_t)rowPtr[n] : 0;
    meta->fp.rowPtrAddr = static_cast<const void*>(rowPtr);
    meta->fp.colAddr = colIdx;
    meta->fp.valAddr = vals;
    meta->fp.sampleHash = (n > 0) ? MatrixMetaFingerprint::computeSampleHash(n, rowPtr, colIdx, vals) : 0;
    meta->fp.numThreads = T;

    if (n <= 0) {
        meta->partRows.assign(T + 1, 0);
        meta->partMaxCol.assign(T, -1);
        return meta;
    }

    // 1. NNZ-balanced row partition across T threads
    std::vector<int64_t> prefixWeight((size_t)n + 1, 0);
    for (int i = 0; i < n; ++i) {
        const int64_t deg = (int64_t)rowPtr[i + 1] - (int64_t)rowPtr[i];
        prefixWeight[i + 1] = prefixWeight[i] + deg + 2;
    }
    const int64_t totalW = prefixWeight[n];
    meta->partRows.resize(T + 1, 0);
    meta->partRows[0] = 0;
    meta->partRows[T] = n;
    for (int t = 1; t < T; ++t) {
        const int64_t target = (totalW * t) / T;
        auto it = std::lower_bound(prefixWeight.begin() + meta->partRows[t - 1], prefixWeight.end(), target);
        int idx = (int)(it - prefixWeight.begin());
        meta->partRows[t] = std::clamp(idx, meta->partRows[t - 1], n);
    }

    // 2. Compute symmetric ||A||_inf = max_i sum_j |A_ij| and per-partition maxCol
    meta->partMaxCol.assign(T, -1);
    std::vector<double> rowAbsSum((size_t)n, 0.0);

    if (T <= 1 || meta->fp.nnz < 32768) {
        for (int t = 0; t < T; ++t) {
            int maxC = -1;
            const int rBeg = meta->partRows[t];
            const int rEnd = meta->partRows[t + 1];
            for (int i = rBeg; i < rEnd; ++i) {
                double s = rowAbsSum[i];
                const int64_t pBeg = (int64_t)rowPtr[i];
                const int64_t pEnd = (int64_t)rowPtr[i + 1];
                for (int64_t p = pBeg; p < pEnd; ++p) {
                    const int j = colIdx[p];
                    if (j < i) continue;
                    const double av = std::abs(vals[p]);
                    s += av;
                    if (j > i) {
                        rowAbsSum[j] += av;
                        if (j >= rEnd && j > maxC) maxC = j;
                    }
                }
                rowAbsSum[i] = s;
            }
            meta->partMaxCol[t] = maxC;
        }
        double norm = 0.0;
        for (int i = 0; i < n; ++i) {
            if (rowAbsSum[i] > norm) norm = rowAbsSum[i];
        }
        meta->aInfNorm = norm;
    } else {
        std::vector<double> haloAbs((size_t)n, 0.0);
        std::vector<double> tMax(T, 0.0);
        SpinBarrier bar;
        bar.reset(T);

        GetSpinPool().parallelRun(T, cpuMap, [&](int tid, int /*numT*/) {
            int phase = 0;
            const int rBeg = meta->partRows[tid];
            const int rEnd = meta->partRows[tid + 1];
            int maxC = -1;

            for (int i = rBeg; i < rEnd; ++i) {
                double s = rowAbsSum[i];
                const int64_t pBeg = (int64_t)rowPtr[i];
                const int64_t pEnd = (int64_t)rowPtr[i + 1];
                for (int64_t p = pBeg; p < pEnd; ++p) {
                    const int j = colIdx[p];
                    if (j < i) continue;
                    const double av = std::abs(vals[p]);
                    s += av;
                    if (j > i) {
                        if (j < rEnd) {
                            rowAbsSum[j] += av;
                        } else {
                            if (j > maxC) maxC = j;
                            AtomicAddDouble(&haloAbs[j], av);
                        }
                    }
                }
                rowAbsSum[i] = s;
            }
            meta->partMaxCol[tid] = maxC;
            bar.wait(phase);

            double localMax = 0.0;
            for (int i = rBeg; i < rEnd; ++i) {
                const double tot = rowAbsSum[i] + haloAbs[i];
                if (tot > localMax) localMax = tot;
            }
            tMax[tid] = localMax;
        });

        double norm = 0.0;
        for (int t = 0; t < T; ++t) {
            if (tMax[t] > norm) norm = tMax[t];
        }
        meta->aInfNorm = norm;
    }

    return meta;
}

inline std::shared_ptr<const MatrixMeta> GetOrBuildMatrixMeta(const NcsLdlUpperCsrMatrix& mat,
                                                              int T,
                                                              const std::vector<int>& cpuMap) {
    MatrixMetaFingerprint probe;
    probe.n = mat.n;
    probe.useLongPtr = mat.useLongPtr;
    if (mat.useLongPtr != 0) {
        probe.nnz = (mat.n > 0) ? mat.rowPtr64[mat.n] : 0;
        probe.rowPtrAddr = static_cast<const void*>(mat.rowPtr64);
        probe.sampleHash = (mat.n > 0) ? MatrixMetaFingerprint::computeSampleHash(mat.n, mat.rowPtr64, mat.colIndices, mat.values) : 0;
    } else {
        probe.nnz = (mat.n > 0) ? (int64_t)mat.rowPtr32[mat.n] : 0;
        probe.rowPtrAddr = static_cast<const void*>(mat.rowPtr32);
        probe.sampleHash = (mat.n > 0) ? MatrixMetaFingerprint::computeSampleHash(mat.n, mat.rowPtr32, mat.colIndices, mat.values) : 0;
    }
    probe.colAddr = mat.colIndices;
    probe.valAddr = mat.values;
    probe.numThreads = T;

    static std::mutex cacheMtx;
    static std::vector<std::shared_ptr<const MatrixMeta>> cache;
    {
        std::lock_guard<std::mutex> lk(cacheMtx);
        for (size_t i = 0; i < cache.size(); ++i) {
            if (cache[i]->fp == probe) {
                auto hit = cache[i];
                if (i > 0) {
                    cache.erase(cache.begin() + (ptrdiff_t)i);
                    cache.insert(cache.begin(), hit);
                }
                return hit;
            }
        }
    }

    auto built = (mat.useLongPtr != 0)
                     ? BuildMatrixMetaTyped<int64_t>(mat, mat.rowPtr64, T, cpuMap)
                     : BuildMatrixMetaTyped<int32_t>(mat, mat.rowPtr32, T, cpuMap);
    {
        std::lock_guard<std::mutex> lk(cacheMtx);
        cache.insert(cache.begin(), built);
        if (cache.size() > 8) cache.pop_back();
    }
    return built;
}

// ============================================================================
// Per-Active-RHS Metric Bundle Computed in Fused Single-Pass SpMV
// ============================================================================
struct ColEvalMetrics {
    double maxAbsR = 0.0;
    double maxAbsX = 0.0;
    double maxAbsB = 0.0;
    double sumSqR  = 0.0;
    double sumSqB  = 0.0;
    double maxBerr = 0.0;
};

// Fused computation of:
//   residualOut[:, a] = B[:, activeCols[a]] - A * X[:, activeCols[a]]   (contiguous n x nAct col-major)
//   (|A| * |X| + |B|) componentwise backward error berr
//   ||r||_inf, ||x||_inf, ||b||_inf, ||r||_2, ||b||_2
template <typename PtrT>
void ComputeFusedResidualAndBerrTyped(const NcsLdlUpperCsrMatrix& mat,
                                      const PtrT* __restrict rowPtr,
                                      const MatrixMeta& meta,
                                      int T,
                                      bool deterministic,
                                      const std::vector<int>& cpuMap,
                                      const int* __restrict activeCols,
                                      int nAct,
                                      const double* __restrict bOrig,
                                      const double* __restrict sol,
                                      double* __restrict residualOut,
                                      ColEvalMetrics* __restrict metricsOut,
                                      Workspace& ws) {
    const int n = mat.n;
    const int32_t* __restrict colIdx = mat.colIndices;
    const double* __restrict vals = mat.values;
    const double safeMin = 64.0 * std::numeric_limits<double>::min();

    for (int a = 0; a < nAct; ++a) metricsOut[a] = ColEvalMetrics{};
    if (n <= 0 || nAct <= 0) return;

    // Single-thread fast path
    if (T <= 1) {
        ws.refLocalAx.ensure((size_t)n * (size_t)nAct);
        ws.refLocalAbsAx.ensure((size_t)n * (size_t)nAct);
        double* __restrict axBuf = ws.refLocalAx.data;
        double* __restrict absAxBuf = ws.refLocalAbsAx.data;
        std::memset(axBuf, 0, (size_t)n * (size_t)nAct * sizeof(double));
        std::memset(absAxBuf, 0, (size_t)n * (size_t)nAct * sizeof(double));

        if (nAct == 1) {
            const int c = activeCols[0];
            const double* __restrict xCol = sol + (size_t)c * n;
            const double* __restrict bCol = bOrig + (size_t)c * n;
            for (int i = 0; i < n; ++i) {
                const double xi = xCol[i];
                const double axi = std::abs(xi);
                double sAx = axBuf[i];
                double sAbs = absAxBuf[i];
                const int64_t pBeg = (int64_t)rowPtr[i];
                const int64_t pEnd = (int64_t)rowPtr[i + 1];
                for (int64_t p = pBeg; p < pEnd; ++p) {
                    const int j = colIdx[p];
                    const double v = vals[p];
                    const double av = std::abs(v);
                    if (j == i) {
                        sAx += v * xi;
                        sAbs += av * axi;
                    } else if (j > i) {
                        sAx += v * xCol[j];
                        sAbs += av * std::abs(xCol[j]);
                        axBuf[j] += v * xi;
                        absAxBuf[j] += av * axi;
                    }
                }
                const double bi = bCol[i];
                const double ri = bi - sAx;
                residualOut[i] = ri;

                const double absR = std::abs(ri);
                const double absB = std::abs(bi);
                const double denom = sAbs + absB;
                const double rb = (denom > safeMin) ? (absR / denom) : ((absR > 0.0) ? (absR / (denom + safeMin)) : 0.0);

                if (absR > metricsOut[0].maxAbsR) metricsOut[0].maxAbsR = absR;
                if (axi > metricsOut[0].maxAbsX) metricsOut[0].maxAbsX = axi;
                if (absB > metricsOut[0].maxAbsB) metricsOut[0].maxAbsB = absB;
                if (rb > metricsOut[0].maxBerr) metricsOut[0].maxBerr = rb;
                metricsOut[0].sumSqR += ri * ri;
                metricsOut[0].sumSqB += bi * bi;
            }
        } else {
            for (int i = 0; i < n; ++i) {
                const int64_t pBeg = (int64_t)rowPtr[i];
                const int64_t pEnd = (int64_t)rowPtr[i + 1];
                double* __restrict rowAx = axBuf + (size_t)i * nAct;
                double* __restrict rowAbs = absAxBuf + (size_t)i * nAct;
                for (int64_t p = pBeg; p < pEnd; ++p) {
                    const int j = colIdx[p];
                    const double v = vals[p];
                    const double av = std::abs(v);
                    if (j == i) {
                        for (int a = 0; a < nAct; ++a) {
                            const double xi = sol[(size_t)activeCols[a] * n + i];
                            rowAx[a] += v * xi;
                            rowAbs[a] += av * std::abs(xi);
                        }
                    } else if (j > i) {
                        double* __restrict dstAx = axBuf + (size_t)j * nAct;
                        double* __restrict dstAbs = absAxBuf + (size_t)j * nAct;
                        for (int a = 0; a < nAct; ++a) {
                            const double* xCol = sol + (size_t)activeCols[a] * n;
                            const double xi = xCol[i];
                            const double xj = xCol[j];
                            rowAx[a] += v * xj;
                            rowAbs[a] += av * std::abs(xj);
                            dstAx[a] += v * xi;
                            dstAbs[a] += av * std::abs(xi);
                        }
                    }
                }
                for (int a = 0; a < nAct; ++a) {
                    const int c = activeCols[a];
                    const double xi = sol[(size_t)c * n + i];
                    const double bi = bOrig[(size_t)c * n + i];
                    const double ri = bi - rowAx[a];
                    residualOut[(size_t)a * n + i] = ri;

                    const double absR = std::abs(ri);
                    const double absX = std::abs(xi);
                    const double absB = std::abs(bi);
                    const double denom = rowAbs[a] + absB;
                    const double rb = (denom > safeMin) ? (absR / denom) : ((absR > 0.0) ? (absR / (denom + safeMin)) : 0.0);

                    if (absR > metricsOut[a].maxAbsR) metricsOut[a].maxAbsR = absR;
                    if (absX > metricsOut[a].maxAbsX) metricsOut[a].maxAbsX = absX;
                    if (absB > metricsOut[a].maxAbsB) metricsOut[a].maxAbsB = absB;
                    if (rb > metricsOut[a].maxBerr) metricsOut[a].maxBerr = rb;
                    metricsOut[a].sumSqR += ri * ri;
                    metricsOut[a].sumSqB += bi * bi;
                }
            }
        }
        return;
    }

    // Parallel execution on PersistentSpinPool
    // Each thread owns rows [partRows[tid], partRows[tid+1]) exclusively in refLocalAx / refLocalAbsAx.
    // Off-diagonal writes with j < rEnd accumulate lock-free into refLocalAx!
    // Only cross-partition writes (j >= rEnd) touch halo buffers:
    //   - Non-deterministic: single-pass lock-free AtomicAddDouble into refHaloAx / refHaloAbsAx.
    //   - Deterministic: strip-mined per-thread private window (zero atomics, fixed t=0..T-1 reduction order, bounded memory <= 64 MB).
    const size_t totalEntries = (size_t)n * (size_t)nAct;
    ws.refLocalAx.ensure(totalEntries);
    ws.refLocalAbsAx.ensure(totalEntries);
    if ((int)ws.refThreadMetrics.size() < T) ws.refThreadMetrics.resize(T);
    for (int t = 0; t < T; ++t) {
        ws.refThreadMetrics[t].ensure((size_t)nAct * 6 + 8);
    }

    double* __restrict localAx = ws.refLocalAx.data;
    double* __restrict localAbs = ws.refLocalAbsAx.data;

    if (!deterministic) {
        ws.refHaloAx.ensure(totalEntries);
        ws.refHaloAbsAx.ensure(totalEntries);
        double* __restrict haloAx = ws.refHaloAx.data;
        double* __restrict haloAbs = ws.refHaloAbsAx.data;

        ws.barrier.reset(T);
        GetSpinPool().parallelRun(T, cpuMap, [&](int tid, int /*numT*/) {
            int barPhase = 0;
            const int rBeg = meta.partRows[tid];
            const int rEnd = meta.partRows[tid + 1];
            if (rBeg < rEnd) {
                std::memset(localAx + (size_t)rBeg * nAct, 0, (size_t)(rEnd - rBeg) * nAct * sizeof(double));
                std::memset(localAbs + (size_t)rBeg * nAct, 0, (size_t)(rEnd - rBeg) * nAct * sizeof(double));
                std::memset(haloAx + (size_t)rBeg * nAct, 0, (size_t)(rEnd - rBeg) * nAct * sizeof(double));
                std::memset(haloAbs + (size_t)rBeg * nAct, 0, (size_t)(rEnd - rBeg) * nAct * sizeof(double));
            }
            ws.barrier.wait(barPhase);

            if (nAct == 1) {
                const int c = activeCols[0];
                const double* __restrict xCol = sol + (size_t)c * n;
                for (int i = rBeg; i < rEnd; ++i) {
                    const double xi = xCol[i];
                    const double axi = std::abs(xi);
                    double sAx = localAx[i];
                    double sAbs = localAbs[i];
                    const int64_t pBeg = (int64_t)rowPtr[i];
                    const int64_t pEnd = (int64_t)rowPtr[i + 1];
                    for (int64_t p = pBeg; p < pEnd; ++p) {
                        if (p + 12 < pEnd) PrefetchReadT0(&xCol[colIdx[p + 12]]);
                        const int j = colIdx[p];
                        const double v = vals[p];
                        const double av = std::abs(v);
                        if (j == i) {
                            sAx += v * xi;
                            sAbs += av * axi;
                        } else if (j > i) {
                            const double xj = xCol[j];
                            sAx += v * xj;
                            sAbs += av * std::abs(xj);
                            if (j < rEnd) {
                                localAx[j] += v * xi;
                                localAbs[j] += av * axi;
                            } else {
                                AtomicAddDouble(&haloAx[j], v * xi);
                                AtomicAddDouble(&haloAbs[j], av * axi);
                            }
                        }
                    }
                    localAx[i] = sAx;
                    localAbs[i] = sAbs;
                }
            } else {
                for (int i = rBeg; i < rEnd; ++i) {
                    const int64_t pBeg = (int64_t)rowPtr[i];
                    const int64_t pEnd = (int64_t)rowPtr[i + 1];
                    double* __restrict rowAx = localAx + (size_t)i * nAct;
                    double* __restrict rowAbs = localAbs + (size_t)i * nAct;
                    for (int64_t p = pBeg; p < pEnd; ++p) {
                        const int j = colIdx[p];
                        const double v = vals[p];
                        const double av = std::abs(v);
                        if (j == i) {
                            for (int a = 0; a < nAct; ++a) {
                                const double xi = sol[(size_t)activeCols[a] * n + i];
                                rowAx[a] += v * xi;
                                rowAbs[a] += av * std::abs(xi);
                            }
                        } else if (j > i) {
                            if (j < rEnd) {
                                double* __restrict dstAx = localAx + (size_t)j * nAct;
                                double* __restrict dstAbs = localAbs + (size_t)j * nAct;
                                for (int a = 0; a < nAct; ++a) {
                                    const double* xCol = sol + (size_t)activeCols[a] * n;
                                    const double xi = xCol[i];
                                    const double xj = xCol[j];
                                    rowAx[a] += v * xj;
                                    rowAbs[a] += av * std::abs(xj);
                                    dstAx[a] += v * xi;
                                    dstAbs[a] += av * std::abs(xi);
                                }
                            } else {
                                double* __restrict dstAx = haloAx + (size_t)j * nAct;
                                double* __restrict dstAbs = haloAbs + (size_t)j * nAct;
                                for (int a = 0; a < nAct; ++a) {
                                    const double* xCol = sol + (size_t)activeCols[a] * n;
                                    const double xi = xCol[i];
                                    const double xj = xCol[j];
                                    rowAx[a] += v * xj;
                                    rowAbs[a] += av * std::abs(xj);
                                    AtomicAddDouble(&dstAx[a], v * xi);
                                    AtomicAddDouble(&dstAbs[a], av * std::abs(xi));
                                }
                            }
                        }
                    }
                }
            }
            ws.barrier.wait(barPhase);

            // Reduce halo + compute residual & per-thread metrics on owned rows [rBeg, rEnd)
            double* __restrict tm = ws.refThreadMetrics[tid].data;
            std::memset(tm, 0, (size_t)nAct * 6 * sizeof(double));

            if (nAct == 1) {
                const int c = activeCols[0];
                const double* __restrict xCol = sol + (size_t)c * n;
                const double* __restrict bCol = bOrig + (size_t)c * n;
                double mAbsR = 0.0, mAbsX = 0.0, mAbsB = 0.0, sSqR = 0.0, sSqB = 0.0, mBerr = 0.0;
                for (int i = rBeg; i < rEnd; ++i) {
                    const double totAx = localAx[i] + haloAx[i];
                    const double totAbs = localAbs[i] + haloAbs[i];
                    const double xi = xCol[i];
                    const double bi = bCol[i];
                    const double ri = bi - totAx;
                    residualOut[i] = ri;

                    const double absR = std::abs(ri);
                    const double absX = std::abs(xi);
                    const double absB = std::abs(bi);
                    const double denom = totAbs + absB;
                    const double rb = (denom > safeMin) ? (absR / denom) : ((absR > 0.0) ? (absR / (denom + safeMin)) : 0.0);

                    if (absR > mAbsR) mAbsR = absR;
                    if (absX > mAbsX) mAbsX = absX;
                    if (absB > mAbsB) mAbsB = absB;
                    if (rb > mBerr) mBerr = rb;
                    sSqR += ri * ri;
                    sSqB += bi * bi;
                }
                tm[0] = mAbsR; tm[1] = mAbsX; tm[2] = mAbsB;
                tm[3] = sSqR;  tm[4] = sSqB;  tm[5] = mBerr;
            } else {
                for (int i = rBeg; i < rEnd; ++i) {
                    for (int a = 0; a < nAct; ++a) {
                        const int c = activeCols[a];
                        const double totAx = localAx[(size_t)i * nAct + a] + haloAx[(size_t)i * nAct + a];
                        const double totAbs = localAbs[(size_t)i * nAct + a] + haloAbs[(size_t)i * nAct + a];
                        const double xi = sol[(size_t)c * n + i];
                        const double bi = bOrig[(size_t)c * n + i];
                        const double ri = bi - totAx;
                        residualOut[(size_t)a * n + i] = ri;

                        const double absR = std::abs(ri);
                        const double absX = std::abs(xi);
                        const double absB = std::abs(bi);
                        const double denom = totAbs + absB;
                        const double rb = (denom > safeMin) ? (absR / denom) : ((absR > 0.0) ? (absR / (denom + safeMin)) : 0.0);

                        double* m = tm + (size_t)a * 6;
                        if (absR > m[0]) m[0] = absR;
                        if (absX > m[1]) m[1] = absX;
                        if (absB > m[2]) m[2] = absB;
                        m[3] += ri * ri;
                        m[4] += bi * bi;
                        if (rb > m[5]) m[5] = rb;
                    }
                }
            }
        });
    } else {
        // Deterministic bit-exact parallel SpMV + Berr:
        // Use strip-mined private cross-partition window of <= 4M doubles total across T threads (<= 64 MB)
        const int winRows = std::max(16384, std::min(n, (int)(4194304ULL / std::max<size_t>(1, (size_t)T * (size_t)nAct))));
        if ((int)ws.refPrivAx.size() < T) ws.refPrivAx.resize(T);
        if ((int)ws.refPrivAbsAx.size() < T) ws.refPrivAbsAx.resize(T);
        for (int t = 0; t < T; ++t) {
            ws.refPrivAx[t].ensure((size_t)winRows * (size_t)nAct + 8);
            ws.refPrivAbsAx[t].ensure((size_t)winRows * (size_t)nAct + 8);
        }

        ws.barrier.reset(T);
        GetSpinPool().parallelRun(T, cpuMap, [&](int tid, int numT) {
            int barPhase = 0;
            const int rBeg = meta.partRows[tid];
            const int rEnd = meta.partRows[tid + 1];
            if (rBeg < rEnd) {
                std::memset(localAx + (size_t)rBeg * nAct, 0, (size_t)(rEnd - rBeg) * nAct * sizeof(double));
                std::memset(localAbs + (size_t)rBeg * nAct, 0, (size_t)(rEnd - rBeg) * nAct * sizeof(double));
            }
            ws.barrier.wait(barPhase);

            // Pass 1: all row-i sums + intra-partition j < rEnd sums into localAx / localAbs
            for (int i = rBeg; i < rEnd; ++i) {
                const int64_t pBeg = (int64_t)rowPtr[i];
                const int64_t pEnd = (int64_t)rowPtr[i + 1];
                for (int64_t p = pBeg; p < pEnd; ++p) {
                    const int j = colIdx[p];
                    const double v = vals[p];
                    const double av = std::abs(v);
                    if (j == i) {
                        for (int a = 0; a < nAct; ++a) {
                            const double xi = sol[(size_t)activeCols[a] * n + i];
                            localAx[(size_t)i * nAct + a] += v * xi;
                            localAbs[(size_t)i * nAct + a] += av * std::abs(xi);
                        }
                    } else if (j > i) {
                        for (int a = 0; a < nAct; ++a) {
                            const double* xCol = sol + (size_t)activeCols[a] * n;
                            const double xj = xCol[j];
                            localAx[(size_t)i * nAct + a] += v * xj;
                            localAbs[(size_t)i * nAct + a] += av * std::abs(xj);
                            if (j < rEnd) {
                                const double xi = xCol[i];
                                localAx[(size_t)j * nAct + a] += v * xi;
                                localAbs[(size_t)j * nAct + a] += av * std::abs(xi);
                            }
                        }
                    }
                }
            }
            ws.barrier.wait(barPhase);

            // Pass 2: deterministic fixed-order reduction of cross-partition (j >= rEnd) contributions
            for (int wBeg = meta.partRows[1]; wBeg < n; wBeg += winRows) {
                const int wEnd = std::min(n, wBeg + winRows);
                const int wLen = wEnd - wBeg;
                double* __restrict pAx = ws.refPrivAx[tid].data;
                double* __restrict pAbs = ws.refPrivAbsAx[tid].data;
                int dLo = wLen, dHi = -1;

                if (rBeg < wEnd && meta.partMaxCol[tid] >= wBeg) {
                    std::memset(pAx, 0, (size_t)wLen * nAct * sizeof(double));
                    std::memset(pAbs, 0, (size_t)wLen * nAct * sizeof(double));
                    for (int i = rBeg; i < rEnd; ++i) {
                        const int64_t pBeg = (int64_t)rowPtr[i];
                        const int64_t pEnd = (int64_t)rowPtr[i + 1];
                        for (int64_t p = pBeg; p < pEnd; ++p) {
                            const int j = colIdx[p];
                            if (j >= rEnd && j >= wBeg && j < wEnd) {
                                const int off = j - wBeg;
                                if (off < dLo) dLo = off;
                                if (off > dHi) dHi = off;
                                const double v = vals[p];
                                const double av = std::abs(v);
                                for (int a = 0; a < nAct; ++a) {
                                    const double xi = sol[(size_t)activeCols[a] * n + i];
                                    pAx[(size_t)off * nAct + a] += v * xi;
                                    pAbs[(size_t)off * nAct + a] += av * std::abs(xi);
                                }
                            }
                        }
                    }
                }
                ws.dirtyLo[tid] = dLo;
                ws.dirtyHi[tid] = dHi;
                ws.barrier.wait(barPhase);

                const int cBeg = std::max(rBeg, wBeg);
                const int cEnd = std::min(rEnd, wEnd);
                for (int j = cBeg; j < cEnd; ++j) {
                    const int off = j - wBeg;
                    for (int srcT = 0; srcT < numT; ++srcT) {
                        if (off >= ws.dirtyLo[srcT] && off <= ws.dirtyHi[srcT]) {
                            const double* sAx = ws.refPrivAx[srcT].data + (size_t)off * nAct;
                            const double* sAbs = ws.refPrivAbsAx[srcT].data + (size_t)off * nAct;
                            for (int a = 0; a < nAct; ++a) {
                                localAx[(size_t)j * nAct + a] += sAx[a];
                                localAbs[(size_t)j * nAct + a] += sAbs[a];
                            }
                        }
                    }
                }
                ws.barrier.wait(barPhase);
            }

            double* __restrict tm = ws.refThreadMetrics[tid].data;
            std::memset(tm, 0, (size_t)nAct * 6 * sizeof(double));
            for (int i = rBeg; i < rEnd; ++i) {
                for (int a = 0; a < nAct; ++a) {
                    const int c = activeCols[a];
                    const double totAx = localAx[(size_t)i * nAct + a];
                    const double totAbs = localAbs[(size_t)i * nAct + a];
                    const double xi = sol[(size_t)c * n + i];
                    const double bi = bOrig[(size_t)c * n + i];
                    const double ri = bi - totAx;
                    residualOut[(size_t)a * n + i] = ri;

                    const double absR = std::abs(ri);
                    const double absX = std::abs(xi);
                    const double absB = std::abs(bi);
                    const double denom = totAbs + absB;
                    const double rb = (denom > safeMin) ? (absR / denom) : ((absR > 0.0) ? (absR / (denom + safeMin)) : 0.0);

                    double* m = tm + (size_t)a * 6;
                    if (absR > m[0]) m[0] = absR;
                    if (absX > m[1]) m[1] = absX;
                    if (absB > m[2]) m[2] = absB;
                    m[3] += ri * ri;
                    m[4] += bi * bi;
                    if (rb > m[5]) m[5] = rb;
                }
            }
        });
    }

    // Deterministic fixed-order reduction of per-thread scalar metrics (t = 0 .. T-1)
    for (int t = 0; t < T; ++t) {
        const double* tm = ws.refThreadMetrics[t].data;
        for (int a = 0; a < nAct; ++a) {
            const double* m = tm + (size_t)a * 6;
            if (m[0] > metricsOut[a].maxAbsR) metricsOut[a].maxAbsR = m[0];
            if (m[1] > metricsOut[a].maxAbsX) metricsOut[a].maxAbsX = m[1];
            if (m[2] > metricsOut[a].maxAbsB) metricsOut[a].maxAbsB = m[2];
            metricsOut[a].sumSqR += m[3];
            metricsOut[a].sumSqB += m[4];
            if (m[5] > metricsOut[a].maxBerr) metricsOut[a].maxBerr = m[5];
        }
    }
}

inline void ComputeFusedResidualAndBerr(const NcsLdlUpperCsrMatrix& mat,
                                        const MatrixMeta& meta,
                                        int T,
                                        bool deterministic,
                                        const std::vector<int>& cpuMap,
                                        const int* activeCols,
                                        int nAct,
                                        const double* bOrig,
                                        const double* sol,
                                        double* residualOut,
                                        ColEvalMetrics* metricsOut,
                                        Workspace& ws) {
    if ((int)ws.dirtyLo.size() < T) ws.dirtyLo.resize(T, 0);
    if ((int)ws.dirtyHi.size() < T) ws.dirtyHi.resize(T, -1);
    if (mat.useLongPtr != 0) {
        ComputeFusedResidualAndBerrTyped<int64_t>(mat, mat.rowPtr64, meta, T, deterministic, cpuMap,
                                                  activeCols, nAct, bOrig, sol, residualOut, metricsOut, ws);
    } else {
        ComputeFusedResidualAndBerrTyped<int32_t>(mat, mat.rowPtr32, meta, T, deterministic, cpuMap,
                                                  activeCols, nAct, bOrig, sol, residualOut, metricsOut, ws);
    }
}

// ============================================================================
// Complete Solve + Iterative Refinement Engine
// ============================================================================
inline int ExecuteSolveAndRefine(const NcsLdlFactorData& factor,
                                 const NcsLdlUpperCsrMatrix* matrix,
                                 const double* rhs,
                                 double* sol,
                                 int nRhs,
                                 const NcsLdlRefineOptions* userOpts,
                                 NcsLdlRefineStats* statsOut,
                                 int32_t* perRhsStepsOut) {
    NcsLdlRefineOptions opts;
    if (userOpts != nullptr) {
        opts = *userOpts;
    } else {
        NcsLdlRefineOptions_Init(&opts);
    }

    if (statsOut != nullptr) {
        std::memset(statsOut, 0, sizeof(*statsOut));
    }
    if (perRhsStepsOut != nullptr && nRhs > 0) {
        std::memset(perRhsStepsOut, 0, (size_t)nRhs * sizeof(int32_t));
    }
    if (nRhs == 0) {
        return NCS_LDL_RETCODE_SUCCESS;
    }

    const int nOld = factor.nOld;
    int reqThreads = (opts.numThreads > 0) ? opts.numThreads : DefaultThreadCount();
    if (reqThreads < 1) reqThreads = 1;
    const bool deterministic = (opts.deterministic != 0) || EnvDeterministicEnabled();
    const bool verbose = (opts.verbose != 0) || VerboseLogEnabled();

    // Evaluate autoSkipIterRefine contract (matching native cDirectOptions semantics)
    bool skipByAuto = false;
    if (opts.maxIterRefineSteps > 0) {
        if (opts.autoSkipIterRefine > 0) {
            skipByAuto = (opts.numPerturbPivots == 0);
        } else if (opts.autoSkipIterRefine < 0) {
            skipByAuto = (opts.numPerturbPivots == 0 && opts.perturbMagOption != 11);
        }
    }
    const bool runRefine = (opts.maxIterRefineSteps > 0) && !skipByAuto && (factor.n > 0);

    // Validate matrix before touching sol if refinement will actually run
    if (runRefine) {
        if (matrix == nullptr || matrix->n != nOld || matrix->colIndices == nullptr || matrix->values == nullptr) {
            return NCS_LDL_RETCODE_INTERNAL_ERROR;
        }
        if (matrix->useLongPtr != 0) {
            if (matrix->rowPtr64 == nullptr || matrix->rowPtr64[nOld] < 0) return NCS_LDL_RETCODE_INTERNAL_ERROR;
        } else {
            if (matrix->rowPtr32 == nullptr || matrix->rowPtr32[nOld] < 0) return NCS_LDL_RETCODE_INTERNAL_ERROR;
        }
    }

    const SimdKernels& K = GetSimdKernels();
    auto plan = GetOrBuildPlan(factor, reqThreads, deterministic);
    const int effT = std::max(1, plan->effThreads);

    std::unique_lock<std::mutex> wsLock;
    Workspace& ws = AcquireWorkspace(wsLock);

    // Preserve original RHS B when sol aliases rhs (in-place execution) and refinement is active
    const double* bOrig = rhs;
    if (runRefine && sol == rhs) {
        const size_t totalLen = (size_t)nOld * (size_t)nRhs;
        ws.refSavedRhs.ensure(totalLen);
        if (effT <= 1 || totalLen < 32768) {
            std::memcpy(ws.refSavedRhs.data, rhs, totalLen * sizeof(double));
        } else {
            GetSpinPool().parallelRun(effT, plan->cpuMap, [&](int tid, int numT) {
                const size_t chunk = (totalLen + (size_t)numT - 1) / (size_t)numT;
                const size_t beg = std::min(totalLen, (size_t)tid * chunk);
                const size_t end = std::min(totalLen, (size_t)(tid + 1) * chunk);
                if (beg < end) {
                    std::memcpy(ws.refSavedRhs.data + beg, rhs + beg, (end - beg) * sizeof(double));
                }
            });
        }
        bOrig = ws.refSavedRhs.data;
    }

    // Initial LDL^T BackSolve: X^(0) = (L D L^T)^-1 B
    ExecuteSolveDispatch(factor, *plan, K, bOrig, sol, nRhs, ws);

    if (!runRefine) {
        if (statsOut != nullptr && skipByAuto) {
            statsOut->skippedByAutoSkip = 1;
        }
        return NCS_LDL_RETCODE_SUCCESS;
    }

    auto meta = GetOrBuildMatrixMeta(*matrix, effT, plan->cpuMap);
    const double aInfNorm = meta->aInfNorm;
    const bool isLegacy = (opts.strategy == NCS_LDL_REFINE_STRATEGY_LEGACY);
    const double eps = std::numeric_limits<double>::epsilon();

    const double resTarget = isLegacy
                                 ? ((opts.iterRefineThreshold > 0.0) ? opts.iterRefineThreshold : 1e-16)
                                 : std::max((opts.iterRefineThreshold > 0.0) ? opts.iterRefineThreshold : 1e-16, 5.0 * eps);
    const double berrTarget = isLegacy
                                  ? ((opts.berrThreshold > 0.0) ? opts.berrThreshold : std::max(resTarget, 1e-15))
                                  : ((opts.berrThreshold > 0.0) ? std::max(opts.berrThreshold, 5.0 * eps) : resTarget);
    const double degradeFactor = (opts.degradeFactor > 1.0) ? opts.degradeFactor : 10.0;
    const double stagRho = opts.stagnationFactor;

    auto evalResMetric = [&](const ColEvalMetrics& m) noexcept -> double {
        if (isLegacy) {
            const double r2 = std::sqrt(m.sumSqR);
            const double b2 = std::sqrt(m.sumSqB);
            return (b2 > 0.0) ? (r2 / b2) : r2;
        } else {
            const double denom = aInfNorm * m.maxAbsX + m.maxAbsB;
            return (denom > 0.0) ? (m.maxAbsR / denom) : ((m.maxAbsR > 0.0) ? m.maxAbsR : 0.0);
        }
    };

    ws.refResidual.ensure((size_t)nOld * (size_t)nRhs);
    ws.refPrevSol.ensure((size_t)nOld * (size_t)nRhs);
    double* __restrict resBuf = ws.refResidual.data;
    double* __restrict prevBuf = ws.refPrevSol.data;

    std::vector<int> activeCols(nRhs);
    for (int c = 0; c < nRhs; ++c) activeCols[c] = c;

    std::vector<ColEvalMetrics> evalM(nRhs);
    std::vector<double> prevRes(nRhs, 0.0), prevBerr(nRhs, 0.0), prevXNorm(nRhs, 0.0), initXNorm(nRhs, 0.0);
    std::vector<double> finalRes(nRhs, 0.0), finalBerr(nRhs, 0.0);
    std::vector<int32_t> acceptedSteps(nRhs, 0);
    int32_t totalRollbacks = 0;

    // Step 0: Evaluate initial residual r^(0) = B - A X^(0) and backward errors
    ComputeFusedResidualAndBerr(*matrix, *meta, effT, deterministic, plan->cpuMap,
                                activeCols.data(), nRhs, bOrig, sol, resBuf, evalM.data(), ws);

    double worstFirstRes = 0.0, worstFirstBerr = 0.0;
    std::vector<int> nextActive;
    nextActive.reserve(nRhs);
    for (int c = 0; c < nRhs; ++c) {
        const double rm = evalResMetric(evalM[c]);
        const double bm = evalM[c].maxBerr;
        prevRes[c] = finalRes[c] = rm;
        prevBerr[c] = finalBerr[c] = bm;
        prevXNorm[c] = initXNorm[c] = evalM[c].maxAbsX;
        if (rm > worstFirstRes) worstFirstRes = rm;
        if (bm > worstFirstBerr) worstFirstBerr = bm;

        const bool converged = std::isfinite(rm) && std::isfinite(bm) && (rm <= resTarget) && (bm <= berrTarget);
        if (!converged) {
            if ((int)nextActive.size() != c) {
                std::memmove(resBuf + (size_t)nextActive.size() * nOld,
                             resBuf + (size_t)c * nOld,
                             (size_t)nOld * sizeof(double));
            }
            nextActive.push_back(c);
        }
    }
    activeCols.swap(nextActive);

    if (verbose) {
        std::printf("[NCS-Ext-Refine] strategy=%s isa=%s T=%d n=%d nRhs=%d initRes=%.3e initBerr=%.3e active=%d\n",
                    isLegacy ? "legacy" : "improved", K.isaName, effT, nOld, nRhs,
                    worstFirstRes, worstFirstBerr, (int)activeCols.size());
    }

    const int maxSteps = opts.maxIterRefineSteps;
    for (int step = 1; step <= maxSteps && !activeCols.empty(); ++step) {
        const int nAct = (int)activeCols.size();

        // 1. Solve (L D L^T) d^(step) = r^(step-1) in-place on packed nOld x nAct residual buffer
        ExecuteSolveDispatch(factor, *plan, K, resBuf, resBuf, nAct, ws);

        // 2. Fused SIMD backup + candidate update: prevBuf[:, a] = sol[:, c]; sol[:, c] += d[:, a]
        if (effT <= 1 || (size_t)nOld * (size_t)nAct < 16384) {
            for (int a = 0; a < nAct; ++a) {
                const int c = activeCols[a];
                K.backupAndAxpy(nOld,
                                sol + (size_t)c * nOld,
                                prevBuf + (size_t)a * nOld,
                                resBuf + (size_t)a * nOld);
            }
        } else {
            GetSpinPool().parallelRun(effT, plan->cpuMap, [&](int tid, int numT) {
                const int chunk = (nOld + numT - 1) / numT;
                const int iBeg = std::min(nOld, tid * chunk);
                const int iEnd = std::min(nOld, (tid + 1) * chunk);
                if (iBeg < iEnd) {
                    const int64_t len = iEnd - iBeg;
                    for (int a = 0; a < nAct; ++a) {
                        const int c = activeCols[a];
                        K.backupAndAxpy(len,
                                        sol + (size_t)c * nOld + iBeg,
                                        prevBuf + (size_t)a * nOld + iBeg,
                                        resBuf + (size_t)a * nOld + iBeg);
                    }
                }
            });
        }

        // 3. Post-update evaluation (INCLUDING step == maxSteps so final step is verified!)
        evalM.resize(nAct);
        ComputeFusedResidualAndBerr(*matrix, *meta, effT, deterministic, plan->cpuMap,
                                    activeCols.data(), nAct, bOrig, sol, resBuf, evalM.data(), ws);

        // 4. Per-column acceptance, degradation/nullspace rollback, and stagnation check
        nextActive.clear();
        std::vector<std::pair<int, int>> rollbackPairs; // (a, c)
        for (int a = 0; a < nAct; ++a) {
            const int c = activeCols[a];
            const double newRes = evalResMetric(evalM[a]);
            const double newBerr = evalM[a].maxBerr;
            const double newXNorm = evalM[a].maxAbsX;

            bool rollback = (!std::isfinite(newRes) || !std::isfinite(newBerr));
            if (!rollback) {
                if (isLegacy) {
                    if ((prevRes[c] > 0.0 && newRes > prevRes[c] * degradeFactor) ||
                        (prevBerr[c] > 0.0 && newBerr > prevBerr[c] * degradeFactor)) {
                        rollback = true;
                    }
                } else {
                    // Improved strategy rollback rules:
                    // (a) Large jump in either metric beyond degradeFactor when still above target
                    if ((prevRes[c] > 0.0 && newRes > prevRes[c] * degradeFactor && newRes > resTarget) ||
                        (prevBerr[c] > 0.0 && newBerr > prevBerr[c] * degradeFactor && newBerr > berrTarget)) {
                        rollback = true;
                    }
                    // (b) Strict degradation in BOTH normwise eta AND componentwise berr
                    if (newRes > prevRes[c] && newBerr > prevBerr[c]) {
                        rollback = true;
                    }
                    // (c) Singular nullspace blow-up guard: ||x|| grows >1.5x while neither error improves by 2x
                    if (prevXNorm[c] > 0.0 && newXNorm > 1.5 * prevXNorm[c] &&
                        newRes > 0.5 * prevRes[c] && newBerr > 0.5 * prevBerr[c]) {
                        rollback = true;
                    }
                }
            }

            if (rollback) {
                rollbackPairs.emplace_back(a, c);
                ++totalRollbacks;
                if (verbose) {
                    std::printf("[NCS-Ext-Refine] step=%d rhs=%d ROLLBACK (res %.3e->%.3e, berr %.3e->%.3e)\n",
                                step, c, prevRes[c], newRes, prevBerr[c], newBerr);
                }
                continue;
            }

            // Accept candidate X^(step)
            acceptedSteps[c] = step;
            finalRes[c] = newRes;
            finalBerr[c] = newBerr;

            const bool converged = (newRes <= resTarget) && (newBerr <= berrTarget);
            bool stagnated = false;
            if (!isLegacy && stagRho > 0.0 && stagRho < 1.0) {
                if (newRes > stagRho * prevRes[c] && newBerr > stagRho * prevBerr[c]) {
                    stagnated = true;
                }
            }

            prevRes[c] = newRes;
            prevBerr[c] = newBerr;
            prevXNorm[c] = newXNorm;

            if (!converged && !stagnated && step < maxSteps) {
                const int newPos = (int)nextActive.size();
                if (newPos != a) {
                    std::memmove(resBuf + (size_t)newPos * nOld,
                                 resBuf + (size_t)a * nOld,
                                 (size_t)nOld * sizeof(double));
                }
                nextActive.push_back(c);
            }
        }

        // Restore rolled-back columns from prevBuf
        if (!rollbackPairs.empty()) {
            if (effT <= 1 || (size_t)nOld * rollbackPairs.size() < 16384) {
                for (auto [a, c] : rollbackPairs) {
                    std::memcpy(sol + (size_t)c * nOld, prevBuf + (size_t)a * nOld, (size_t)nOld * sizeof(double));
                }
            } else {
                GetSpinPool().parallelRun(effT, plan->cpuMap, [&](int tid, int numT) {
                    const int chunk = (nOld + numT - 1) / numT;
                    const int iBeg = std::min(nOld, tid * chunk);
                    const int iEnd = std::min(nOld, (tid + 1) * chunk);
                    if (iBeg < iEnd) {
                        const size_t bytes = (size_t)(iEnd - iBeg) * sizeof(double);
                        for (auto [a, c] : rollbackPairs) {
                            std::memcpy(sol + (size_t)c * nOld + iBeg, prevBuf + (size_t)a * nOld + iBeg, bytes);
                        }
                    }
                });
            }
        }

        activeCols.swap(nextActive);
    }

    int32_t maxPerf = 0;
    double worstLastRes = 0.0, worstLastBerr = 0.0;
    for (int c = 0; c < nRhs; ++c) {
        if (acceptedSteps[c] > maxPerf) maxPerf = acceptedSteps[c];
        if (finalRes[c] > worstLastRes) worstLastRes = finalRes[c];
        if (finalBerr[c] > worstLastBerr) worstLastBerr = finalBerr[c];
        if (perRhsStepsOut != nullptr) perRhsStepsOut[c] = acceptedSteps[c];
    }

    if (statsOut != nullptr) {
        statsOut->maxStepsPerformed = maxPerf;
        statsOut->numRollbacks = totalRollbacks;
        statsOut->skippedByAutoSkip = 0;
        statsOut->firstResMetric = worstFirstRes;
        statsOut->lastResMetric = worstLastRes;
        statsOut->firstBerr = worstFirstBerr;
        statsOut->lastBerr = worstLastBerr;
    }

    if (verbose) {
        std::printf("[NCS-Ext-Refine] done maxSteps=%d rollbacks=%d lastRes=%.3e lastBerr=%.3e\n",
                    maxPerf, totalRollbacks, worstLastRes, worstLastBerr);
    }

    return NCS_LDL_RETCODE_SUCCESS;
}

} // namespace ncs_ext

#endif // NCS_EXT_ITER_REFINE_HPP
