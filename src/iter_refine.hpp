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
    } else if ((size_t)n * (size_t)T <= 6291456ULL) {
        // v6.0 Zero-atomic deterministic ||A||_inf computation for small/medium n (e.g., mouse_gene)
        std::vector<std::vector<double>> privAbs((size_t)T);
        std::vector<double> tMax(T, 0.0);
        SpinBarrier bar;
        bar.reset(T);

        GetSpinPool().parallelRun(T, cpuMap, [&](int tid, int /*numT*/) {
            int phase = 0;
            privAbs[tid].assign((size_t)n, 0.0);
            double* __restrict pAbs = privAbs[tid].data();
            const int rBeg = meta->partRows[tid];
            const int rEnd = meta->partRows[tid + 1];
            int maxC = -1;

            for (int i = rBeg; i < rEnd; ++i) {
                double s = pAbs[i];
                const int64_t pBeg = (int64_t)rowPtr[i];
                const int64_t pEnd = (int64_t)rowPtr[i + 1];
                for (int64_t p = pBeg; p < pEnd; ++p) {
                    const int j = colIdx[p];
                    if (j < i) continue;
                    const double av = std::abs(vals[p]);
                    s += av;
                    if (j > i) {
                        pAbs[j] += av;
                        if (j >= rEnd && j > maxC) maxC = j;
                    }
                }
                pAbs[i] = s;
            }
            meta->partMaxCol[tid] = maxC;
            bar.wait(phase);

            double localMax = 0.0;
            for (int i = rBeg; i < rEnd; ++i) {
                double tot = 0.0;
                for (int srcT = 0; srcT < tid; ++srcT) {
                    if (i <= meta->partMaxCol[srcT]) tot += privAbs[srcT][i];
                }
                tot += pAbs[i];
                if (tot > localMax) localMax = tot;
            }
            tMax[tid] = localMax;
        });

        double norm = 0.0;
        for (int t = 0; t < T; ++t) {
            if (tMax[t] > norm) norm = tMax[t];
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
        std::fill_n(axBuf, (size_t)n * (size_t)nAct, 0.0);
        std::fill_n(absAxBuf, (size_t)n * (size_t)nAct, 0.0);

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

    // v6.0 Fast Path: Zero-Atomic Single-Pass Cache-Resident SpMV (both det=0 & det=1!)
    // Eliminates AtomicAddDouble contention on dense-row small/medium graphs (e.g., mouse_gene 90ms -> ~3ms)
    // and halves memory traffic in deterministic mode by avoiding 2-pass strip-mining!
    if (totalEntries * (size_t)T <= 6291456ULL) {
        if ((int)ws.refPrivAx.size() < T) ws.refPrivAx.resize(T);
        if ((int)ws.refPrivAbsAx.size() < T) ws.refPrivAbsAx.resize(T);
        ws.barrier.reset(T);
        GetSpinPool().parallelRun(T, cpuMap, [&](int tid, int /*numT*/) {
            int barPhase = 0;
            ws.refPrivAx[tid].ensure(totalEntries + 8);
            ws.refPrivAbsAx[tid].ensure(totalEntries + 8);
            double* __restrict pAx = ws.refPrivAx[tid].data;
            double* __restrict pAbs = ws.refPrivAbsAx[tid].data;
            const int rBeg = meta.partRows[tid];
            const int rEnd = meta.partRows[tid + 1];
            const int maxC = std::max(rEnd - 1, std::min(n - 1, meta.partMaxCol[tid]));
            if (rBeg <= maxC) {
                std::fill_n(pAx + (size_t)rBeg * nAct, (size_t)(maxC - rBeg + 1) * nAct, 0.0);
                std::fill_n(pAbs + (size_t)rBeg * nAct, (size_t)(maxC - rBeg + 1) * nAct, 0.0);
            }
            if (nAct == 1) {
                const int c = activeCols[0];
                const double* __restrict xCol = sol + (size_t)c * n;
                for (int i = rBeg; i < rEnd; ++i) {
                    const double xi = xCol[i];
                    const double axi = std::abs(xi);
                    double sAx = pAx[i];
                    double sAbs = pAbs[i];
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
                            pAx[j] += v * xi;
                            pAbs[j] += av * axi;
                        }
                    }
                    pAx[i] = sAx;
                    pAbs[i] = sAbs;
                }
            } else {
                for (int i = rBeg; i < rEnd; ++i) {
                    const int64_t pBeg = (int64_t)rowPtr[i];
                    const int64_t pEnd = (int64_t)rowPtr[i + 1];
                    double* __restrict rowAx = pAx + (size_t)i * nAct;
                    double* __restrict rowAbs = pAbs + (size_t)i * nAct;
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
                            double* __restrict dstAx = pAx + (size_t)j * nAct;
                            double* __restrict dstAbs = pAbs + (size_t)j * nAct;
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
                }
            }
            ws.barrier.wait(barPhase);

            // Upper-triangular property: row i in [rBeg, rEnd) ONLY receives updates from srcT <= tid!
            // Fixed order srcT = 0 .. tid-1 then tid guarantees 100% bit-exact determinism.
            double* __restrict tm = ws.refThreadMetrics[tid].data;
            std::fill_n(tm, (size_t)nAct * 6, 0.0);
            if (nAct == 1) {
                const int c = activeCols[0];
                const double* __restrict xCol = sol + (size_t)c * n;
                const double* __restrict bCol = bOrig + (size_t)c * n;
                double mAbsR = 0.0, mAbsX = 0.0, mAbsB = 0.0, sSqR = 0.0, sSqB = 0.0, mBerr = 0.0;
                for (int i = rBeg; i < rEnd; ++i) {
                    double totAx = 0.0, totAbs = 0.0;
                    for (int srcT = 0; srcT < tid; ++srcT) {
                        if (i <= meta.partMaxCol[srcT]) {
                            totAx += ws.refPrivAx[srcT].data[i];
                            totAbs += ws.refPrivAbsAx[srcT].data[i];
                        }
                    }
                    totAx += pAx[i];
                    totAbs += pAbs[i];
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
                        double totAx = 0.0, totAbs = 0.0;
                        for (int srcT = 0; srcT < tid; ++srcT) {
                            if (i <= meta.partMaxCol[srcT]) {
                                totAx += ws.refPrivAx[srcT].data[(size_t)i * nAct + a];
                                totAbs += ws.refPrivAbsAx[srcT].data[(size_t)i * nAct + a];
                            }
                        }
                        totAx += pAx[(size_t)i * nAct + a];
                        totAbs += pAbs[(size_t)i * nAct + a];
                        const int c = activeCols[a];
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
    } else if (!deterministic) {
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
                std::fill_n(localAx + (size_t)rBeg * nAct, (size_t)(rEnd - rBeg) * nAct, 0.0);
                std::fill_n(localAbs + (size_t)rBeg * nAct, (size_t)(rEnd - rBeg) * nAct, 0.0);
                std::fill_n(haloAx + (size_t)rBeg * nAct, (size_t)(rEnd - rBeg) * nAct, 0.0);
                std::fill_n(haloAbs + (size_t)rBeg * nAct, (size_t)(rEnd - rBeg) * nAct, 0.0);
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
            std::fill_n(tm, (size_t)nAct * 6, 0.0);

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
                std::fill_n(localAx + (size_t)rBeg * nAct, (size_t)(rEnd - rBeg) * nAct, 0.0);
                std::fill_n(localAbs + (size_t)rBeg * nAct, (size_t)(rEnd - rBeg) * nAct, 0.0);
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
                    std::fill_n(pAx, (size_t)wLen * nAct, 0.0);
                    std::fill_n(pAbs, (size_t)wLen * nAct, 0.0);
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
            std::fill_n(tm, (size_t)nAct * 6, 0.0);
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
// v6.0 Separator-Theorem Permuted Subtree CSR & Unified Subtree-Pipelined IR
// ============================================================================
// Exploits the elimination-tree separator theorem: in A_P = P * A * P^T, disjoint
// bottom subtrees S_k, S_k' have ZERO edges between them (crossSubtreeEdges == 0).
// Therefore each subtree S_k runs:
//   botBwd(S_k) -> Fused Backup+Axpy(S_k) -> Local SpMV(S_k) -> [Early step-1 botFwd(S_k)]
// back-to-back in L1/L2 cache with ZERO atomics, ZERO intermediate Step 0-2 / Step 5
// permutations, ONE persistent SpinPool::parallelRun, and 100% det=1 bit-exactness!
struct PermutedSubtreeCsr {
    MatrixMetaFingerprint matFp;
    SymbolicFingerprint symFp;
    bool valid = false;
    double aInfNorm = 0.0;
    std::vector<int64_t> rowPtr;      // n + 1 (upper triangle of P A P^T: p <= q)
    std::vector<int32_t> colIdx;
    std::vector<double> vals;
    std::vector<int32_t> topPartRows; // T + 1: NNZ-balanced split of [0..nTopCols)
};

template <typename PtrT>
std::shared_ptr<const PermutedSubtreeCsr> BuildPermutedSubtreeCsrTyped(
    const NcsLdlUpperCsrMatrix& mat, const PtrT* __restrict rowPtr,
    const NcsLdlFactorData& f, const SymbolicPlan& sp,
    int T, const std::vector<int>& cpuMap) {
    auto pcsr = std::make_shared<PermutedSubtreeCsr>();
    pcsr->matFp.n = mat.n;
    pcsr->matFp.useLongPtr = mat.useLongPtr;
    pcsr->matFp.nnz = (mat.n > 0) ? (int64_t)rowPtr[mat.n] : 0;
    pcsr->matFp.rowPtrAddr = static_cast<const void*>(rowPtr);
    pcsr->matFp.colAddr = mat.colIndices;
    pcsr->matFp.valAddr = mat.values;
    pcsr->matFp.sampleHash = (mat.n > 0) ? MatrixMetaFingerprint::computeSampleHash(mat.n, rowPtr, mat.colIndices, mat.values) : 0;
    pcsr->matFp.numThreads = T;
    pcsr->symFp = sp.fp;

    const int n = f.n;
    if (n <= 0 || mat.n != n || !sp.identityOldToNew || sp.allSubtrees.empty() || sp.nTopCols <= 0) {
        return pcsr;
    }

    const int32_t* __restrict perm = f.perm;
    const int32_t* __restrict colIdxIn = mat.colIndices;
    const double* __restrict valsIn = mat.values;

    // Map permuted col p -> bottom subtree id (-1 for TopTree)
    std::vector<int32_t> colToTree((size_t)n, -1);
    for (int ti = 0; ti < (int)sp.allSubtrees.size(); ++ti) {
        const auto& st = sp.allSubtrees[ti];
        for (int p = st.colLo; p < st.colHi; ++p) colToTree[p] = ti;
    }

    std::unique_ptr<std::atomic<int32_t>[]> deg(new std::atomic<int32_t>[n]);
    std::atomic<int> crossEdge{0};

    // Pass 1: count permuted upper-triangle row degrees & verify separator theorem
    GetSpinPool().parallelRun(T, cpuMap, [&](int tid, int numT) {
        const int chunk = (n + numT - 1) / numT;
        const int iBeg = std::min(n, tid * chunk);
        const int iEnd = std::min(n, (tid + 1) * chunk);
        for (int p = iBeg; p < iEnd; ++p) deg[p].store(0, std::memory_order_relaxed);
    });

    GetSpinPool().parallelRun(T, cpuMap, [&](int tid, int numT) {
        const int chunk = (n + numT - 1) / numT;
        const int iBeg = std::min(n, tid * chunk);
        const int iEnd = std::min(n, (tid + 1) * chunk);
        for (int i = iBeg; i < iEnd; ++i) {
            const int pi = perm[i];
            const int64_t pBeg = (int64_t)rowPtr[i];
            const int64_t pEnd = (int64_t)rowPtr[i + 1];
            for (int64_t k = pBeg; k < pEnd; ++k) {
                const int j = colIdxIn[k];
                if (j < i) continue;
                const int pj = perm[j];
                const int rp = (pi <= pj) ? pi : pj;
                const int cp = (pi <= pj) ? pj : pi;
                const int tr = colToTree[rp];
                const int tc = colToTree[cp];
                if ((tr >= 0 && tc >= 0 && tr != tc) || (tr < 0 && tc >= 0)) {
                    crossEdge.store(1, std::memory_order_relaxed);
                }
                deg[rp].fetch_add(1, std::memory_order_relaxed);
            }
        }
    });

    if (crossEdge.load(std::memory_order_relaxed) != 0) {
        return pcsr; // Non-separator edge detected; safely fall back
    }

    pcsr->rowPtr.resize((size_t)n + 1, 0);
    for (int p = 0; p < n; ++p) {
        pcsr->rowPtr[p + 1] = pcsr->rowPtr[p] + deg[p].load(std::memory_order_relaxed);
    }
    const int64_t totalNnz = pcsr->rowPtr[n];
    pcsr->colIdx.resize((size_t)totalNnz);
    pcsr->vals.resize((size_t)totalNnz);

    std::unique_ptr<std::atomic<int64_t>[]> wPos(new std::atomic<int64_t>[n]);
    GetSpinPool().parallelRun(T, cpuMap, [&](int tid, int numT) {
        const int chunk = (n + numT - 1) / numT;
        const int pBeg = std::min(n, tid * chunk);
        const int pEnd = std::min(n, (tid + 1) * chunk);
        for (int p = pBeg; p < pEnd; ++p) wPos[p].store(pcsr->rowPtr[p], std::memory_order_relaxed);
    });

    // Pass 2: scatter permuted upper-triangle entries into rowPtr segments
    GetSpinPool().parallelRun(T, cpuMap, [&](int tid, int numT) {
        const int chunk = (n + numT - 1) / numT;
        const int iBeg = std::min(n, tid * chunk);
        const int iEnd = std::min(n, (tid + 1) * chunk);
        for (int i = iBeg; i < iEnd; ++i) {
            const int pi = perm[i];
            const int64_t pBeg = (int64_t)rowPtr[i];
            const int64_t pEnd = (int64_t)rowPtr[i + 1];
            for (int64_t k = pBeg; k < pEnd; ++k) {
                const int j = colIdxIn[k];
                if (j < i) continue;
                const int pj = perm[j];
                const int rp = (pi <= pj) ? pi : pj;
                const int cp = (pi <= pj) ? pj : pi;
                const int64_t dst = wPos[rp].fetch_add(1, std::memory_order_relaxed);
                pcsr->colIdx[dst] = cp;
                pcsr->vals[dst] = valsIn[k];
            }
        }
    });

    // Pass 3: sort each row p by column index ascending (deterministic CSR order) & compute ||A||_inf
    std::vector<double> rowAbsSum((size_t)n, 0.0);
    GetSpinPool().parallelRun(T, cpuMap, [&](int tid, int numT) {
        const int chunk = (n + numT - 1) / numT;
        const int pBeg = std::min(n, tid * chunk);
        const int pEnd = std::min(n, (tid + 1) * chunk);
        std::vector<std::pair<int32_t, double>> tmp;
        for (int p = pBeg; p < pEnd; ++p) {
            const int64_t beg = pcsr->rowPtr[p];
            const int64_t end = pcsr->rowPtr[p + 1];
            const int64_t len = end - beg;
            if (len > 1) {
                // Fast insertion sort for small rows, std::sort for wide rows
                if (len <= 32) {
                    for (int64_t a = beg + 1; a < end; ++a) {
                        int32_t cKey = pcsr->colIdx[a];
                        double vKey = pcsr->vals[a];
                        int64_t b = a - 1;
                        while (b >= beg && pcsr->colIdx[b] > cKey) {
                            pcsr->colIdx[b + 1] = pcsr->colIdx[b];
                            pcsr->vals[b + 1] = pcsr->vals[b];
                            --b;
                        }
                        pcsr->colIdx[b + 1] = cKey;
                        pcsr->vals[b + 1] = vKey;
                    }
                } else {
                    tmp.resize((size_t)len);
                    for (int64_t a = 0; a < len; ++a) tmp[a] = {pcsr->colIdx[beg + a], pcsr->vals[beg + a]};
                    std::sort(tmp.begin(), tmp.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
                    for (int64_t a = 0; a < len; ++a) {
                        pcsr->colIdx[beg + a] = tmp[a].first;
                        pcsr->vals[beg + a] = tmp[a].second;
                    }
                }
            }
            double sumP = 0.0;
            for (int64_t a = beg; a < end; ++a) {
                const int q = pcsr->colIdx[a];
                const double av = std::abs(pcsr->vals[a]);
                sumP += av;
                if (q != p) AtomicAddDouble(&rowAbsSum[q], av);
            }
            if (sumP != 0.0) AtomicAddDouble(&rowAbsSum[p], sumP);
        }
    });

    double aInf = 0.0;
    for (int p = 0; p < n; ++p) {
        if (rowAbsSum[p] > aInf) aInf = rowAbsSum[p];
    }
    pcsr->aInfNorm = aInf;

    // Partition TopTree rows [0..nTopCols) evenly by NNZ for static deterministic topCsr sweep
    const int nTop = sp.nTopCols;
    std::vector<int64_t> topPrefix((size_t)nTop + 1, 0);
    for (int tc = 0; tc < nTop; ++tc) {
        const int p = sp.topToCol[tc];
        topPrefix[tc + 1] = topPrefix[tc] + (pcsr->rowPtr[p + 1] - pcsr->rowPtr[p]) + 2;
    }
    const int64_t totTopW = topPrefix[nTop];
    pcsr->topPartRows.resize((size_t)T + 1, 0);
    pcsr->topPartRows[0] = 0;
    pcsr->topPartRows[T] = nTop;
    for (int t = 1; t < T; ++t) {
        const int64_t target = (totTopW * t) / T;
        auto it = std::lower_bound(topPrefix.begin() + pcsr->topPartRows[t - 1], topPrefix.end(), target);
        pcsr->topPartRows[t] = std::clamp((int)(it - topPrefix.begin()), pcsr->topPartRows[t - 1], nTop);
    }

    pcsr->valid = true;
    return pcsr;
}

inline std::shared_ptr<const PermutedSubtreeCsr> GetOrBuildPermutedSubtreeCsr(
    const NcsLdlUpperCsrMatrix& mat, const NcsLdlFactorData& f, const SymbolicPlan& sp,
    int T, const std::vector<int>& cpuMap) {
    MatrixMetaFingerprint mfp;
    mfp.n = mat.n;
    mfp.useLongPtr = mat.useLongPtr;
    mfp.numThreads = T;
    if (mat.useLongPtr != 0) {
        mfp.nnz = (mat.n > 0) ? mat.rowPtr64[mat.n] : 0;
        mfp.rowPtrAddr = static_cast<const void*>(mat.rowPtr64);
        mfp.sampleHash = (mat.n > 0) ? MatrixMetaFingerprint::computeSampleHash(mat.n, mat.rowPtr64, mat.colIndices, mat.values) : 0;
    } else {
        mfp.nnz = (mat.n > 0) ? (int64_t)mat.rowPtr32[mat.n] : 0;
        mfp.rowPtrAddr = static_cast<const void*>(mat.rowPtr32);
        mfp.sampleHash = (mat.n > 0) ? MatrixMetaFingerprint::computeSampleHash(mat.n, mat.rowPtr32, mat.colIndices, mat.values) : 0;
    }
    mfp.colAddr = mat.colIndices;
    mfp.valAddr = mat.values;

    static std::mutex cacheMtx;
    static std::vector<std::shared_ptr<const PermutedSubtreeCsr>> cache;
    {
        std::lock_guard<std::mutex> lk(cacheMtx);
        for (size_t i = 0; i < cache.size(); ++i) {
            if (cache[i]->matFp == mfp && cache[i]->symFp.equals(sp.fp)) {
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
        ? BuildPermutedSubtreeCsrTyped<int64_t>(mat, mat.rowPtr64, f, sp, T, cpuMap)
        : BuildPermutedSubtreeCsrTyped<int32_t>(mat, mat.rowPtr32, f, sp, T, cpuMap);
    {
        std::lock_guard<std::mutex> lk(cacheMtx);
        cache.insert(cache.begin(), built);
        if (cache.size() > 4) cache.pop_back();
    }
    return built;
}

inline int ExecuteSolveAndRefine1Pipelined(const NcsLdlFactorData& f,
                                           const FactorPlan& plan,
                                           const SimdKernels& K,
                                           const PermutedSubtreeCsr& pcsr,
                                           const double* bOrig,
                                           double* solOut,
                                           const NcsLdlRefineOptions& opts,
                                           bool deterministic,
                                           bool verbose,
                                           Workspace& ws,
                                           NcsLdlRefineStats* statsOut,
                                           int32_t* perRhsStepsOut) {
    const SymbolicPlan& sp = *plan.sym;
    const int n = f.n;
    const int T = sp.effThreads;
    const int Ttop = std::clamp(sp.effTopThreads, 1, T);
    const int nTop = sp.nTopCols;
    const bool hasScale = (f.hasScale != 0);
    const auto& botSubtrees = !plan.numaThreadSubtrees.empty() ? plan.numaThreadSubtrees : sp.threadSubtrees;

    const bool isLegacy = (opts.strategy == NCS_LDL_REFINE_STRATEGY_LEGACY);
    const double eps = std::numeric_limits<double>::epsilon();
    const double safeMin = 64.0 * std::numeric_limits<double>::min();
    const double aInfNorm = pcsr.aInfNorm;
    const double resTarget = isLegacy
        ? ((opts.iterRefineThreshold > 0.0) ? opts.iterRefineThreshold : 1e-16)
        : std::max((opts.iterRefineThreshold > 0.0) ? opts.iterRefineThreshold : 1e-16, 5.0 * eps);
    const double berrTarget = isLegacy
        ? ((opts.berrThreshold > 0.0) ? opts.berrThreshold : std::max(resTarget, 1e-15))
        : ((opts.berrThreshold > 0.0) ? std::max(opts.berrThreshold, 5.0 * eps) : resTarget);
    const double degradeFactor = (opts.degradeFactor > 1.0) ? opts.degradeFactor : 10.0;
    const double stagRho = opts.stagnationFactor;
    const int maxSteps = opts.maxIterRefineSteps;

    auto evalResMetric = [&](const ColEvalMetrics& m) noexcept -> double {
        if (isLegacy) {
            const double r2 = std::sqrt(m.sumSqR);
            const double b2 = std::sqrt(m.sumSqB);
            return (b2 > 0.0) ? (r2 / b2) : r2;
        }
        const double denom = aInfNorm * m.maxAbsX + m.maxAbsB;
        return (denom > 0.0) ? (m.maxAbsR / denom) : ((m.maxAbsR > 0.0) ? m.maxAbsR : 0.0);
    };

    // Ensure persistent workspace buffers
    ws.yP.ensure((size_t)n);
    ws.refPermB.ensure((size_t)n);
    ws.refPermX.ensure((size_t)n);
    ws.refPermPrevX.ensure((size_t)n);
    ws.refPermR.ensure((size_t)n);
    ws.refLocalAx.ensure((size_t)n);
    ws.refLocalAbsAx.ensure((size_t)n);

    const bool useV6Send = (sp.v6TotalSendRows > 0);
    if (useV6Send) ws.v6SendBuf.ensure((size_t)sp.v6TotalSendRows + 8);

    if ((int)ws.wPriv.size() < T) ws.wPriv.resize(T);
    if ((int)ws.wAlt.size() < Ttop) ws.wAlt.resize(Ttop);
    if ((int)ws.uPriv.size() < T) ws.uPriv.resize(T);
    if ((int)ws.topPriv.size() < T) ws.topPriv.resize(T);
    if ((int)ws.refTopSpMvAx.size() < T) ws.refTopSpMvAx.resize(T);
    if ((int)ws.refTopSpMvAbs.size() < T) ws.refTopSpMvAbs.resize(T);
    if ((int)ws.refThreadMetrics.size() < T) ws.refThreadMetrics.resize(T);
    for (int t = 0; t < T; ++t) ws.refThreadMetrics[t].ensure(16);
    ws.dirtyLo.assign(T, nTop);
    ws.dirtyHi.assign(T, -1);
    ws.refTopDirtyLo.assign(T, nTop);
    ws.refTopDirtyHi.assign(T, -1);

    const size_t wNeed = (size_t)sp.maxSupSize + 8;
    const size_t uNeed = (size_t)std::max(1, sp.maxRowsRest) + 8;
    const size_t topNeed = (size_t)nTop + 8;

    ws.barrier.reset(T);
    ws.topBarrier.reset(Ttop);
    ws.topGate.resetArrived();
    const int initGateGen = ws.topGate.snapshotGen();
    ws.ensureDynCursors(RequiredDynCursors1(sp));
    if (sp.topDag.nChains > 0) ws.ensureDagState(sp.topDag.nChains, Ttop);
    ws.refIrNeedsNext.val.store(0, std::memory_order_relaxed);

    double* __restrict yP = ws.yP.data;
    double* __restrict bP = ws.refPermB.data;
    double* __restrict xP = ws.refPermX.data;
    double* __restrict prevXP = ws.refPermPrevX.data;
    double* __restrict rP = ws.refPermR.data;
    double* __restrict localAx = ws.refLocalAx.data;
    double* __restrict localAbs = ws.refLocalAbsAx.data;
    double* __restrict v6SendBuf = useV6Send ? ws.v6SendBuf.data : nullptr;

    const int32_t* __restrict inGather = sp.identityOldToNew ? f.permInv : sp.inGatherIdx.data();
    const double* __restrict pScale = hasScale ? plan.getOrBuildPermScale(f) : nullptr;
    const int32_t* __restrict swapOff = plan.swapOffPtr();
    const int32_t* __restrict p2x2Off = plan.p2x2OffPtr();
    const int32_t* __restrict colToTop = sp.colToTop.data();
    const int32_t* __restrict topToCol = sp.topToCol.data();
    const int64_t* __restrict aRowPtr = pcsr.rowPtr.data();
    const int32_t* __restrict aColIdx = pcsr.colIdx.data();
    const double* __restrict aVals = pcsr.vals.data();

    // Shared IR control state updated exclusively by tid == 0 between barriers
    int irAction = 0; // 0 = DONE (use xP), 1 = NEXT_STEP, 2 = ROLLBACK_AND_DONE (use prevXP)
    double firstRes = 0.0, firstBerr = 0.0, prevRes = 0.0, prevBerr = 0.0, prevXNorm = 0.0, prevMaxAbsR = 0.0;
    double finalRes = 0.0, finalBerr = 0.0;
    int32_t acceptedStep = 0;
    int32_t totalRollbacks = 0;

    GetSpinPool().parallelRun(T, plan.cpuMap, [&](int tid, int numT) {
        ws.wPriv[tid].ensure(wNeed);
        if (tid < Ttop) ws.wAlt[tid].ensure(wNeed);
        ws.uPriv[tid].ensure(uNeed);
        if (ws.topPriv[tid].cap < topNeed) {
            ws.topPriv[tid].ensure(topNeed);
            std::fill_n(ws.topPriv[tid].data, ws.topPriv[tid].cap, 0.0);
        }
        if (ws.refTopSpMvAx[tid].cap < topNeed) {
            ws.refTopSpMvAx[tid].ensure(topNeed);
            std::fill_n(ws.refTopSpMvAx[tid].data, ws.refTopSpMvAx[tid].cap, 0.0);
        }
        if (ws.refTopSpMvAbs[tid].cap < topNeed) {
            ws.refTopSpMvAbs[tid].ensure(topNeed);
            std::fill_n(ws.refTopSpMvAbs[tid].data, ws.refTopSpMvAbs[tid].cap, 0.0);
        }

        int barPhase = 0;
        int topBarPhase = 0;
        int gateGen = initGateGen;
        double* __restrict w = ws.wPriv[tid].data;
        double* __restrict uBuf = ws.uPriv[tid].data;
        double* __restrict topBuf = ws.topPriv[tid].data;
        double* __restrict topSpAx = ws.refTopSpMvAx[tid].data;
        double* __restrict topSpAbs = ws.refTopSpMvAbs[tid].data;
        const auto& myTrees = botSubtrees[tid];

        const int topChunk = (nTop + numT - 1) / numT;
        const int tcBeg = std::min(nTop, tid * topChunk);
        const int tcEnd = std::min(nTop, (tid + 1) * topChunk);

        // Helper: cache-blocked TopBuf reduction + fused TopTree yP init from unscaled srcVec (bP or rP)
        auto reduceTopBufAndInitTopY = [&](const double* __restrict srcVec) noexcept {
            if (tcBeg < tcEnd) {
                alignas(64) double acc[256];
                for (int tc0 = tcBeg; tc0 < tcEnd; tc0 += 256) {
                    const int len = std::min(256, tcEnd - tc0);
                    const int tcHi = tc0 + len - 1;
                    bool anyActive = false;
                    for (int t = 0; t < numT; ++t) {
                        const int lo = ws.dirtyLo[t];
                        const int hi = ws.dirtyHi[t];
                        if (lo > tcHi || hi < tc0) continue;
                        const int sBeg = std::max(tc0, lo) - tc0;
                        const int sEnd = std::min(tcHi, hi) - tc0 + 1;
                        double* __restrict src = ws.topPriv[t].data + tc0;
                        if (!anyActive) {
                            std::fill_n(acc, (size_t)len, 0.0);
                            anyActive = true;
                        }
                        for (int k = sBeg; k < sEnd; ++k) {
                            acc[k] += src[k];
                            src[k] = 0.0;
                        }
                    }
                    if (anyActive) {
                        if (!pScale) {
                            for (int k = 0; k < len; ++k) {
                                const int c = topToCol[tc0 + k];
                                yP[c] = (acc[k] != 0.0) ? (srcVec[c] - acc[k]) : srcVec[c];
                            }
                        } else {
                            for (int k = 0; k < len; ++k) {
                                const int c = topToCol[tc0 + k];
                                const double base = srcVec[c] * pScale[c];
                                yP[c] = (acc[k] != 0.0) ? (base - acc[k]) : base;
                            }
                        }
                    } else {
                        if (!pScale) {
                            for (int k = 0; k < len; ++k) {
                                const int c = topToCol[tc0 + k];
                                yP[c] = srcVec[c];
                            }
                        } else {
                            for (int k = 0; k < len; ++k) {
                                const int c = topToCol[tc0 + k];
                                yP[c] = srcVec[c] * pScale[c];
                            }
                        }
                    }
                }
            }
        };

        // --- Initial Step 0: Fused permute bOrig -> bP & Step-0 botFwd (ZERO Step 0-2 barrier!) ---
        PrepareTopTree1Iter(sp, ws, tid, Ttop);
        {
            int myDirtyLo = nTop, myDirtyHi = -1;
            for (const SubtreeRange& st : myTrees) {
                if (!pScale) {
                    for (int p = st.colLo; p < st.colHi; ++p) {
                        if (p + 24 < st.colHi) PrefetchReadT0(&bOrig[inGather[p + 24]]);
                        const double bv = bOrig[inGather[p]];
                        bP[p] = bv;
                        yP[p] = bv;
                    }
                } else {
                    for (int p = st.colLo; p < st.colHi; ++p) {
                        if (p + 24 < st.colHi) PrefetchReadT0(&bOrig[inGather[p + 24]]);
                        const double bv = bOrig[inGather[p]];
                        bP[p] = bv;
                        yP[p] = bv * pScale[p];
                    }
                }
                ExecuteSubtreeFwd1(st, f, sp, swapOff, p2x2Off, K, true,
                                   colToTop, topBuf, yP, w, myDirtyLo, myDirtyHi);
            }
            for (int tc = tcBeg; tc < tcEnd; ++tc) {
                const int c = topToCol[tc];
                bP[c] = bOrig[inGather[c]];
            }
            ws.dirtyLo[tid] = myDirtyLo;
            ws.dirtyHi[tid] = myDirtyHi;
            ws.barrier.wait(barPhase);

            reduceTopBufAndInitTopY(bP);
            ws.barrier.wait(barPhase);
        }

        // Bitmask/array for early cache-hot step-1 botFwd (used only when !deterministic on step 0)
        uint8_t earlyDone[256];
        int earlyDirtyLo = nTop, earlyDirtyHi = -1;
        bool anyEarlyFwd = false;

        // --- Unified Solve + IR Loop (ZERO pool re-entry, ZERO intermediate Step 0-2 / Step 5!) ---
        for (int step = 0; step <= maxSteps; ++step) {
            // 1. Top-Tree Forward + Backward on Ttop threads (excess threads cleanly parked via HybridGate)
            if (Ttop == numT) {
                ExecuteTopTree1(tid, Ttop, topBarPhase, f, sp, swapOff, p2x2Off, K, yP, v6SendBuf, ws);
                ws.barrier.wait(barPhase);
            } else if (tid < Ttop) {
                ExecuteTopTree1(tid, Ttop, topBarPhase, f, sp, swapOff, p2x2Off, K, yP, v6SendBuf, ws);
                ws.topGate.arriveAndOpen(Ttop, gateGen);
            } else {
                ws.topGate.waitParked(gateGen);
            }

            // 2. Finalize TopTree solution xP[TopTree] (unscaled) so bottom subtrees can immediately SpMV!
            if (step == 0) {
                if (!pScale) {
                    for (int tc = tcBeg; tc < tcEnd; ++tc) {
                        const int c = topToCol[tc];
                        xP[c] = yP[c];
                    }
                } else {
                    for (int tc = tcBeg; tc < tcEnd; ++tc) {
                        const int c = topToCol[tc];
                        xP[c] = yP[c] * pScale[c];
                    }
                }
            } else {
                if (!pScale) {
                    for (int tc = tcBeg; tc < tcEnd; ++tc) {
                        const int c = topToCol[tc];
                        prevXP[c] = xP[c];
                        xP[c] += yP[c];
                    }
                } else {
                    for (int tc = tcBeg; tc < tcEnd; ++tc) {
                        const int c = topToCol[tc];
                        prevXP[c] = xP[c];
                        xP[c] += yP[c] * pScale[c];
                    }
                }
            }
            ws.barrier.wait(barPhase);

            // 3. SUBTREE-PIPELINED FUSED: botBwd(st) -> Fused Backup+Axpy(st) -> Local SpMV(st)
            //    [+ Early Cache-Hot step-1 botFwd(st) when !deterministic & non-convergence already proven!]
            const int nMy = (int)myTrees.size();
            const bool allowEarly = (!deterministic && step == 0 && maxSteps >= 1 && nMy <= 256);
            if (allowEarly) {
                std::fill_n(earlyDone, (size_t)nMy, (uint8_t)0);
                earlyDirtyLo = nTop;
                earlyDirtyHi = -1;
                anyEarlyFwd = false;
            }

            int spmvLo = nTop, spmvHi = -1;
            double mAbsR = 0.0, mAbsX = 0.0, mAbsB = 0.0, sSqR = 0.0, sSqB = 0.0, mBerr = 0.0;

            for (int ti = nMy - 1; ti >= 0; --ti) {
                const SubtreeRange& st = myTrees[ti];
                // (a) Backward Solve on subtree st -> yP[colLo..colHi) L1/L2 hot!
                ExecuteSubtreeBwd1(st, f, swapOff, p2x2Off, K, yP, uBuf, w);

                // (b) Fused solution update + zero localAx/localAbs right in L1/L2 cache!
                if (step == 0) {
                    if (!pScale) {
                        for (int p = st.colLo; p < st.colHi; ++p) xP[p] = yP[p];
                    } else {
                        for (int p = st.colLo; p < st.colHi; ++p) xP[p] = yP[p] * pScale[p];
                    }
                } else {
                    if (!pScale) {
                        for (int p = st.colLo; p < st.colHi; ++p) {
                            prevXP[p] = xP[p];
                            xP[p] += yP[p];
                        }
                    } else {
                        for (int p = st.colLo; p < st.colHi; ++p) {
                            prevXP[p] = xP[p];
                            xP[p] += yP[p] * pScale[p];
                        }
                    }
                }
                std::fill_n(localAx + st.colLo, (size_t)(st.colHi - st.colLo), 0.0);
                std::fill_n(localAbs + st.colLo, (size_t)(st.colHi - st.colLo), 0.0);

                // (c) Immediate Local SpMV(st) on L1/L2-hot xP[st] (ZERO atomics, Separator Theorem!)
                const int colHi = st.colHi;
                for (int p = st.colLo; p < colHi; ++p) {
                    const double xp = xP[p];
                    const double axp = std::abs(xp);
                    double sAx = localAx[p];
                    double sAbs = localAbs[p];
                    const int64_t kBeg = aRowPtr[p];
                    const int64_t kEnd = aRowPtr[p + 1];
                    for (int64_t k = kBeg; k < kEnd; ++k) {
                        const int q = aColIdx[k];
                        const double v = aVals[k];
                        const double av = std::abs(v);
                        if (q == p) {
                            sAx += v * xp;
                            sAbs += av * axp;
                        } else if (q < colHi) {
                            const double xq = xP[q];
                            sAx += v * xq;
                            sAbs += av * std::abs(xq);
                            localAx[q] += v * xp;
                            localAbs[q] += av * axp;
                        } else {
                            const double xq = xP[q];
                            sAx += v * xq;
                            sAbs += av * std::abs(xq);
                            const int tc = colToTop[q];
                            if (tc < spmvLo) spmvLo = tc;
                            if (tc > spmvHi) spmvHi = tc;
                            topSpAx[tc] += v * xp;
                            topSpAbs[tc] += av * axp;
                        }
                    }
                    const double bp = bP[p];
                    const double rp = bp - sAx;
                    rP[p] = rp;

                    const double absR = std::abs(rp);
                    const double absB = std::abs(bp);
                    const double denom = sAbs + absB;
                    const double rb = (denom > safeMin) ? (absR / denom)
                                                        : ((absR > 0.0) ? (absR / (denom + safeMin)) : 0.0);
                    if (absR > mAbsR) mAbsR = absR;
                    if (axp > mAbsX) mAbsX = axp;
                    if (absB > mAbsB) mAbsB = absB;
                    if (rb > mBerr) mBerr = rb;
                    sSqR += rp * rp;
                    sSqB += bp * bp;
                }

                // (d) Early non-convergence trigger: fuse step-1 botFwd(st) while L_{st} is STILL L2/L3 hot!
                if (allowEarly) {
                    if (mBerr > berrTarget) {
                        ws.refIrNeedsNext.val.store(1, std::memory_order_relaxed);
                    }
                    if (ws.refIrNeedsNext.val.load(std::memory_order_relaxed) != 0) {
                        if (!pScale) {
                            for (int p = st.colLo; p < st.colHi; ++p) yP[p] = rP[p];
                        } else {
                            for (int p = st.colLo; p < st.colHi; ++p) yP[p] = rP[p] * pScale[p];
                        }
                        ExecuteSubtreeFwd1(st, f, sp, swapOff, p2x2Off, K, true,
                                           colToTop, topBuf, yP, w, earlyDirtyLo, earlyDirtyHi);
                        earlyDone[ti] = 1;
                        anyEarlyFwd = true;
                    }
                }
            }

            // (e) Static NNZ-balanced TopTree-only SpMV slice (ZERO barrier needed before this!)
            const int trBeg = pcsr.topPartRows[tid];
            const int trEnd = pcsr.topPartRows[tid + 1];
            for (int tcP = trBeg; tcP < trEnd; ++tcP) {
                const int p = topToCol[tcP];
                const double xp = xP[p];
                const double axp = std::abs(xp);
                double sAx = 0.0, sAbs = 0.0;
                const int64_t kBeg = aRowPtr[p];
                const int64_t kEnd = aRowPtr[p + 1];
                for (int64_t k = kBeg; k < kEnd; ++k) {
                    const int q = aColIdx[k];
                    const double v = aVals[k];
                    const double av = std::abs(v);
                    if (q == p) {
                        sAx += v * xp;
                        sAbs += av * axp;
                    } else {
                        const double xq = xP[q];
                        sAx += v * xq;
                        sAbs += av * std::abs(xq);
                        const int tcQ = colToTop[q];
                        if (tcQ < spmvLo) spmvLo = tcQ;
                        if (tcQ > spmvHi) spmvHi = tcQ;
                        topSpAx[tcQ] += v * xp;
                        topSpAbs[tcQ] += av * axp;
                    }
                }
                if (sAx != 0.0 || sAbs != 0.0) {
                    if (tcP < spmvLo) spmvLo = tcP;
                    if (tcP > spmvHi) spmvHi = tcP;
                    topSpAx[tcP] += sAx;
                    topSpAbs[tcP] += sAbs;
                }
            }

            ws.refTopDirtyLo[tid] = spmvLo;
            ws.refTopDirtyHi[tid] = spmvHi;
            ws.barrier.wait(barPhase);

            // 4. Cache-blocked deterministic reduction of TopTree SpMV contributions (exact t = 0..numT-1 order)
            if (tcBeg < tcEnd) {
                alignas(64) double accAx[256];
                alignas(64) double accAbs[256];
                for (int tc0 = tcBeg; tc0 < tcEnd; tc0 += 256) {
                    const int len = std::min(256, tcEnd - tc0);
                    const int tcHi = tc0 + len - 1;
                    std::fill_n(accAx, (size_t)len, 0.0);
                    std::fill_n(accAbs, (size_t)len, 0.0);
                    for (int t = 0; t < numT; ++t) {
                        const int lo = ws.refTopDirtyLo[t];
                        const int hi = ws.refTopDirtyHi[t];
                        if (lo > tcHi || hi < tc0) continue;
                        const int sBeg = std::max(tc0, lo) - tc0;
                        const int sEnd = std::min(tcHi, hi) - tc0 + 1;
                        double* __restrict sAx = ws.refTopSpMvAx[t].data + tc0;
                        double* __restrict sAbs = ws.refTopSpMvAbs[t].data + tc0;
                        for (int k = sBeg; k < sEnd; ++k) {
                            accAx[k] += sAx[k];
                            accAbs[k] += sAbs[k];
                            sAx[k] = 0.0;
                            sAbs[k] = 0.0;
                        }
                    }
                    for (int k = 0; k < len; ++k) {
                        const int c = topToCol[tc0 + k];
                        const double xc = xP[c];
                        const double bc = bP[c];
                        const double rc = bc - accAx[k];
                        rP[c] = rc;

                        const double absR = std::abs(rc);
                        const double absX = std::abs(xc);
                        const double absB = std::abs(bc);
                        const double denom = accAbs[k] + absB;
                        const double rb = (denom > safeMin) ? (absR / denom)
                                                            : ((absR > 0.0) ? (absR / (denom + safeMin)) : 0.0);
                        if (absR > mAbsR) mAbsR = absR;
                        if (absX > mAbsX) mAbsX = absX;
                        if (absB > mAbsB) mAbsB = absB;
                        if (rb > mBerr) mBerr = rb;
                        sSqR += rc * rc;
                        sSqB += bc * bc;
                    }
                }
            }

            double* __restrict tm = ws.refThreadMetrics[tid].data;
            tm[0] = mAbsR; tm[1] = mAbsX; tm[2] = mAbsB;
            tm[3] = sSqR;  tm[4] = sSqB;  tm[5] = mBerr;
            ws.barrier.wait(barPhase);

            // 5. Global deterministic metric reduction & acceptance/rollback/stagnation decision (tid == 0)
            if (tid == 0) {
                ColEvalMetrics gm{};
                for (int t = 0; t < numT; ++t) {
                    const double* m = ws.refThreadMetrics[t].data;
                    if (m[0] > gm.maxAbsR) gm.maxAbsR = m[0];
                    if (m[1] > gm.maxAbsX) gm.maxAbsX = m[1];
                    if (m[2] > gm.maxAbsB) gm.maxAbsB = m[2];
                    gm.sumSqR += m[3];
                    gm.sumSqB += m[4];
                    if (m[5] > gm.maxBerr) gm.maxBerr = m[5];
                }
                const double curRes = evalResMetric(gm);
                const double curBerr = gm.maxBerr;
                const double curXNorm = gm.maxAbsX;
                const double curMaxAbsR = gm.maxAbsR;

                if (step == 0) {
                    firstRes = prevRes = finalRes = curRes;
                    firstBerr = prevBerr = finalBerr = curBerr;
                    prevXNorm = curXNorm;
                    prevMaxAbsR = curMaxAbsR;
                    const bool conv = std::isfinite(curRes) && std::isfinite(curBerr) &&
                                      (curRes <= resTarget) && (curBerr <= berrTarget);
                    irAction = (!conv && maxSteps >= 1) ? 1 : 0;
                    if (verbose) {
                        std::printf("[NCS-Ext-Refine-v6-Pipe] strategy=%s isa=%s T=%d Ttop=%d n=%d initRes=%.3e initBerr=%.3e active=%d\n",
                                    isLegacy ? "legacy" : "improved", K.isaName, T, Ttop, n, firstRes, firstBerr, irAction);
                    }
                } else {
                    bool rollback = (!std::isfinite(curRes) || !std::isfinite(curBerr));
                    if (!rollback) {
                        if (isLegacy) {
                            if ((prevRes > 0.0 && curRes > prevRes * degradeFactor) ||
                                (prevBerr > 0.0 && curBerr > prevBerr * degradeFactor)) {
                                rollback = true;
                            }
                        } else {
                            if ((prevRes > 0.0 && curRes > prevRes * degradeFactor && curRes > resTarget) ||
                                (prevBerr > 0.0 && curBerr > prevBerr * degradeFactor && curBerr > berrTarget)) {
                                rollback = true;
                            }
                            if (curRes > prevRes && curBerr > prevBerr) rollback = true;
                            if (prevXNorm > 0.0 && curXNorm > 1.5 * prevXNorm &&
                                curRes > 0.5 * prevRes && curBerr > 0.5 * prevBerr) {
                                rollback = true;
                            }
                            if (prevMaxAbsR > 0.0 && curMaxAbsR > prevMaxAbsR * degradeFactor &&
                                curBerr > berrTarget) {
                                rollback = true;
                            }
                        }
                    }
                    if (rollback) {
                        ++totalRollbacks;
                        irAction = 2; // Restore from prevXP directly into solOut
                        if (verbose) {
                            std::printf("[NCS-Ext-Refine-v6-Pipe] step=%d ROLLBACK (res %.3e->%.3e, berr %.3e->%.3e)\n",
                                        step, prevRes, curRes, prevBerr, curBerr);
                        }
                    } else {
                        acceptedStep = step;
                        finalRes = curRes;
                        finalBerr = curBerr;
                        const bool conv = (curRes <= resTarget) && (curBerr <= berrTarget);
                        bool stagnated = false;
                        if (!isLegacy && stagRho > 0.0 && stagRho < 1.0) {
                            if (curRes > stagRho * prevRes && curBerr > stagRho * prevBerr) stagnated = true;
                        }
                        prevRes = curRes;
                        prevBerr = curBerr;
                        prevXNorm = curXNorm;
                        prevMaxAbsR = curMaxAbsR;
                        irAction = (!conv && !stagnated && step < maxSteps) ? 1 : 0;
                    }
                }
            }
            ws.barrier.wait(barPhase);

            if (irAction != 1) {
                // Defensive cleanup if early step-1 botFwd dirtied topPriv on a degenerate NaN exit
                if (anyEarlyFwd && earlyDirtyLo <= earlyDirtyHi) {
                    std::fill_n(topBuf + earlyDirtyLo, (size_t)(earlyDirtyHi - earlyDirtyLo + 1), 0.0);
                }
                break;
            }

            // 6. Launch next IR step's botFwd directly from rP (skipping any subtrees already early-forwarded!)
            PrepareTopTree1Iter(sp, ws, tid, Ttop);
            int myDirtyLo = anyEarlyFwd ? earlyDirtyLo : nTop;
            int myDirtyHi = anyEarlyFwd ? earlyDirtyHi : -1;
            for (int ti = 0; ti < nMy; ++ti) {
                if (anyEarlyFwd && ti < 256 && earlyDone[ti]) continue;
                const SubtreeRange& st = myTrees[ti];
                if (!pScale) {
                    for (int p = st.colLo; p < st.colHi; ++p) yP[p] = rP[p];
                } else {
                    for (int p = st.colLo; p < st.colHi; ++p) yP[p] = rP[p] * pScale[p];
                }
                ExecuteSubtreeFwd1(st, f, sp, swapOff, p2x2Off, K, true,
                                   colToTop, topBuf, yP, w, myDirtyLo, myDirtyHi);
            }
            anyEarlyFwd = false;
            ws.dirtyLo[tid] = myDirtyLo;
            ws.dirtyHi[tid] = myDirtyHi;
            ws.barrier.wait(barPhase);

            reduceTopBufAndInitTopY(rP);
            ws.barrier.wait(barPhase);
        }

        // 7. Single final un-permute into solOut (directly from prevXP on rollback -> zero rollback copy!)
        const double* __restrict finalSrc = (irAction == 2) ? prevXP : xP;
        const int chunk = (n + numT - 1) / numT;
        const int iBeg = std::min(n, tid * chunk);
        const int iEnd = std::min(n, (tid + 1) * chunk);
        for (int i = iBeg; i < iEnd; ++i) {
            if (i + 24 < iEnd) PrefetchReadT0(&finalSrc[f.perm[i + 24]]);
            solOut[i] = finalSrc[f.perm[i]];
        }
    });

    if (perRhsStepsOut != nullptr) perRhsStepsOut[0] = acceptedStep;
    if (statsOut != nullptr) {
        statsOut->maxStepsPerformed = acceptedStep;
        statsOut->numRollbacks = totalRollbacks;
        statsOut->skippedByAutoSkip = 0;
        statsOut->firstResMetric = firstRes;
        statsOut->lastResMetric = finalRes;
        statsOut->firstBerr = firstBerr;
        statsOut->lastBerr = finalBerr;
    }
    if (verbose) {
        std::printf("[NCS-Ext-Refine-v6-Pipe] done steps=%d rollbacks=%d lastRes=%.3e lastBerr=%.3e\n",
                    acceptedStep, totalRollbacks, finalRes, finalBerr);
    }
    return NCS_LDL_RETCODE_SUCCESS;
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
        *statsOut = NcsLdlRefineStats{};
    }
    if (perRhsStepsOut != nullptr && nRhs > 0) {
        std::fill_n(perRhsStepsOut, (size_t)nRhs, 0);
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

    // v6.0/v6.1 Fast Path: Unified Subtree-Pipelined Solve + Iterative Refinement for Single-RHS
    // Safe for in-place sol == rhs with ZERO refSavedRhs copy because Step 0 permutes rhs -> bP
    // before sol is written at Step 7.
    const SymbolicPlan& sp = *plan->sym;
    const auto& botSubtrees = !plan->numaThreadSubtrees.empty() ? plan->numaThreadSubtrees : sp.threadSubtrees;
    const int64_t matNnz = (runRefine && matrix != nullptr)
        ? ((matrix->useLongPtr != 0) ? matrix->rowPtr64[nOld] : (int64_t)matrix->rowPtr32[nOld])
        : 0;
    if (runRefine && nRhs == 1 && effT > 1 && sp.identityOldToNew && !botSubtrees.empty() &&
        factor.n >= 16384 && sp.nTopCols > 0 && sp.nTopCols * 3 < factor.n &&
        matNnz <= (int64_t)factor.n * 64 &&
        (size_t)sp.nTopCols <= sp.topBufCapDoubles * 2) {
        auto pcsr = GetOrBuildPermutedSubtreeCsr(*matrix, factor, sp, effT, plan->cpuMap);
        if (pcsr && pcsr->valid) {
            return ExecuteSolveAndRefine1Pipelined(factor, *plan, K, *pcsr, rhs, sol,
                                                   opts, deterministic, verbose, ws,
                                                   statsOut, perRhsStepsOut);
        }
    }

    // Preserve original RHS B when sol aliases rhs (in-place execution) on the general path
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
    std::vector<double> prevRes(nRhs, 0.0), prevBerr(nRhs, 0.0), prevXNorm(nRhs, 0.0), prevMaxAbsR(nRhs, 0.0), initXNorm(nRhs, 0.0);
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
        prevMaxAbsR[c] = evalM[c].maxAbsR;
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
            const double newMaxAbsR = evalM[a].maxAbsR;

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
                    // (d) Raw residual explosion guard: catches singular nullspace blow-up where ||x|| grows faster than ||r||
                    if (prevMaxAbsR[c] > 0.0 && newMaxAbsR > prevMaxAbsR[c] * degradeFactor &&
                        newBerr > berrTarget) {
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
            prevMaxAbsR[c] = newMaxAbsR;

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
