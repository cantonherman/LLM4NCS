#ifndef NCS_EXT_SOLVE_PLAN_HPP
#define NCS_EXT_SOLVE_PLAN_HPP

#include "NcsLdlFactorExport.h"
#include "platform_arch.hpp"
#include "simd_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <queue>
#include <utility>
#include <vector>

namespace ncs_ext {

inline uint64_t FastHashBytes(const void* data, size_t nBytes, uint64_t seed = 0x9E3779B97F4A7C15ULL) noexcept {
    if (!data || nBytes == 0) return seed;
    const auto* p8 = static_cast<const uint8_t*>(data);
    uint64_t h = seed ^ (nBytes * 0xBF58476D1CE4E5B9ULL);
    size_t i = 0;
    for (; i + 8 <= nBytes; i += 8) {
        uint64_t v;
        std::memcpy(&v, p8 + i, 8);
        h ^= v;
        h *= 0x94D049BB133111EBULL;
        h ^= (h >> 31);
    }
    if (i < nBytes) {
        uint64_t v = 0;
        std::memcpy(&v, p8 + i, nBytes - i);
        h ^= v;
        h *= 0x94D049BB133111EBULL;
    }
    return h;
}

struct SubtreeRange {
    int supLo;
    int supHi;
    int colHi;
    int64_t work;
};

struct TopLevelGroup {
    std::vector<int> smallNodes;
    std::vector<int32_t> smallTopIdx;
    std::vector<int64_t> smallSendOff;
    std::vector<int> bigNodes;
    std::vector<int32_t> bigTopIdx;
};

struct PlanFingerprint {
    const NcsLdlFactorData* facPtr = nullptr;
    const void* memPtr = nullptr;
    uint64_t memBytes = 0;
    int32_t nOld = 0, n = 0, nSup = 0, num2x2 = 0, numSwapPairs = 0, hasScale = 0;
    int64_t nFacNz = 0;
    const int32_t* supColStart = nullptr;
    const int32_t* supRowPtr = nullptr;
    const double* values = nullptr;
    const double* diagInv = nullptr;
    uint64_t structHash = 0;
    int numThreads = 0;
    bool deterministic = false;
    int affinityMode = 0;

    static uint64_t hashIntArrayBounded(const int32_t* arr, int len, uint64_t h) noexcept {
        if (!arr || len <= 0) return h;
        if (len <= 16384) {
            return FastHashBytes(arr, (size_t)len * sizeof(int32_t), h);
        }
        const int step = len / 4096;
        for (int i = 0; i < len; i += step) {
            h ^= (uint64_t)(uint32_t)arr[i];
            h *= 0x94D049BB133111EBULL;
            h ^= (h >> 31);
        }
        h ^= (uint64_t)(uint32_t)arr[len - 1];
        return h * 0x94D049BB133111EBULL;
    }

    static uint64_t computeHash(const NcsLdlFactorData& f) noexcept {
        uint64_t h = 0x9E3779B97F4A7C15ULL;
        h = hashIntArrayBounded(f.supColStart, f.nSup + 1, h);
        h = hashIntArrayBounded(f.supRowPtr, f.nSup + 1, h);
        h = hashIntArrayBounded(f.supParent, f.nSup, h);
        h = hashIntArrayBounded(f.numSwaps, f.nSup, h);
        h = hashIntArrayBounded(f.row2x2, f.num2x2, h);
        h = hashIntArrayBounded(f.swaps, 2 * f.numSwapPairs, h);
        h = hashIntArrayBounded(f.permInv, f.n, h);
        h = hashIntArrayBounded(f.oldToNew, f.nOld, h);
        if (f.nFacNz > 0 && f.values) {
            int64_t step = std::max<int64_t>(1, f.nFacNz / 64);
            for (int64_t i = 0; i < f.nFacNz; i += step) {
                uint64_t bits;
                std::memcpy(&bits, &f.values[i], 8);
                h ^= bits;
                h *= 0x94D049BB133111EBULL;
            }
        }
        if (f.hasScale != 0 && f.rhsScale && f.n > 0) {
            int step = std::max(1, f.n / 64);
            for (int i = 0; i < f.n; i += step) {
                uint64_t bits;
                std::memcpy(&bits, &f.rhsScale[i], 8);
                h ^= bits;
                h *= 0x94D049BB133111EBULL;
            }
        }
        return h;
    }

    bool matches(const NcsLdlFactorData& f, int th, bool det, int aff) const noexcept {
        if (facPtr != &f || memPtr != f._mem || memBytes != f._memBytes ||
            numThreads != th || deterministic != det || affinityMode != aff) {
            return false;
        }
        if (nOld != f.nOld || n != f.n || nSup != f.nSup || nFacNz != f.nFacNz) return false;
        if (num2x2 != f.num2x2 || numSwapPairs != f.numSwapPairs || hasScale != f.hasScale) return false;
        if (supColStart != f.supColStart || supRowPtr != f.supRowPtr || values != f.values || diagInv != f.diagInv) return false;
        return structHash == computeHash(f);
    }

    static PlanFingerprint make(const NcsLdlFactorData& f, int th, bool det, int aff) noexcept {
        PlanFingerprint fp;
        fp.facPtr = &f;
        fp.memPtr = f._mem;
        fp.memBytes = f._memBytes;
        fp.nOld = f.nOld; fp.n = f.n; fp.nSup = f.nSup;
        fp.num2x2 = f.num2x2; fp.numSwapPairs = f.numSwapPairs; fp.hasScale = f.hasScale;
        fp.nFacNz = f.nFacNz;
        fp.supColStart = f.supColStart; fp.supRowPtr = f.supRowPtr;
        fp.values = f.values; fp.diagInv = f.diagInv;
        fp.structHash = computeHash(f);
        fp.numThreads = th;
        fp.deterministic = det;
        fp.affinityMode = aff;
        return fp;
    }
};

struct FactorPlan {
    PlanFingerprint fp;
    int effThreads = 1;
    bool deterministic = false;
    std::vector<int> cpuMap;
    size_t topBufCapDoubles = 131072;
    bool identityOldToNew = true;

    std::vector<int32_t> inGatherIdx;
    std::vector<double> permScale;

    std::vector<int32_t> swapOff;
    std::vector<int32_t> p2x2Off;
    int maxSupSize = 1;
    int maxRowsRest = 0;

    std::vector<std::vector<SubtreeRange>> threadSubtrees;
    int nTopCols = 0;
    std::vector<int32_t> colToTop;
    std::vector<int32_t> topToCol;

    std::vector<TopLevelGroup> fwdTopLevels;
    std::vector<TopLevelGroup> bwdTopLevels;

    int64_t totalSendRows = 0;
    std::vector<int32_t> topSupPullPtr;
    std::vector<PullSegment> pullSegs;
};

inline std::shared_ptr<const FactorPlan> BuildFactorPlan(const NcsLdlFactorData& f, int reqThreads, bool deterministic) {
    const int affMode = (int)GetAffinityPolicy();
    auto plan = std::make_shared<FactorPlan>();
    plan->fp = PlanFingerprint::make(f, reqThreads, deterministic, affMode);
    plan->deterministic = deterministic;

    plan->identityOldToNew = (f.nOld == f.n);
    std::vector<int32_t> newToOld(f.n, 0);
    for (int iOld = 0; iOld < f.nOld; ++iOld) {
        int iNew = f.oldToNew[iOld];
        if (iNew != iOld) plan->identityOldToNew = false;
        if (iNew >= 0) newToOld[iNew] = iOld;
    }
    plan->inGatherIdx.resize(f.n);
    if (f.hasScale != 0) plan->permScale.resize(f.n);
    for (int p = 0; p < f.n; ++p) {
        int iNew = f.permInv[p];
        plan->inGatherIdx[p] = newToOld[iNew];
        if (f.hasScale != 0) plan->permScale[p] = f.rhsScale[iNew];
    }

    plan->swapOff.resize(f.nSup + 1, 0);
    plan->p2x2Off.resize(f.nSup + 1, 0);
    int64_t totalWork = 0;
    std::vector<int64_t> nodeWork(f.nSup, 0);
    for (int j = 0; j < f.nSup; ++j) {
        plan->swapOff[j + 1] = plan->swapOff[j] + f.numSwaps[j];
        int sz = f.supColStart[j + 1] - f.supColStart[j];
        int nr = f.supRowPtr[j + 1] - f.supRowPtr[j];
        plan->maxSupSize = std::max(plan->maxSupSize, sz);
        plan->maxRowsRest = std::max(plan->maxRowsRest, nr - sz);
        nodeWork[j] = (int64_t)nr * sz + 24;
        totalWork += nodeWork[j];
    }
    for (int k = 0; k < f.num2x2; ++k) {
        int j = f.idSup[f.row2x2[k]];
        plan->p2x2Off[j + 1]++;
    }
    for (int j = 0; j < f.nSup; ++j) {
        plan->p2x2Off[j + 1] += plan->p2x2Off[j];
    }

    int T = std::max(1, reqThreads);
    if (totalWork < 32768 || f.nSup <= 1) {
        plan->effThreads = 1;
        return plan;
    }
    const auto& topo = GetCpuTopology();
    plan->effThreads = T;
    plan->cpuMap = topo.buildDomainAssignment(T);
    plan->topBufCapDoubles = topo.adaptiveTopBufCap(T);

    std::vector<int32_t> subMin(f.nSup), subMax(f.nSup), subCnt(f.nSup, 1);
    std::vector<int64_t> subWork = nodeWork;
    bool postOrdered = true;
    for (int j = 0; j < f.nSup; ++j) {
        subMin[j] = j;
        subMax[j] = j;
        int p = f.supParent[j];
        if (p != f.nSup && (p <= j || p < 0 || p > f.nSup)) postOrdered = false;
    }
    if (postOrdered) {
        for (int j = 0; j < f.nSup; ++j) {
            int p = f.supParent[j];
            if (p < f.nSup) {
                if (subMin[j] < subMin[p]) subMin[p] = subMin[j];
                if (subMax[j] > subMax[p]) subMax[p] = subMax[j];
                subCnt[p] += subCnt[j];
                subWork[p] += subWork[j];
            }
        }
        for (int j = 0; j < f.nSup; ++j) {
            if (subMax[j] != j || (j - subMin[j] + 1) != subCnt[j]) {
                postOrdered = false;
                break;
            }
        }
    }

    std::vector<uint8_t> inBottom(f.nSup, 0);
    std::vector<SubtreeRange> rawSubtrees;

    if (postOrdered) {
        const int64_t wCut = std::max<int64_t>((totalWork * 2) / (5 * T), 8192);
        for (int j = 0; j < f.nSup; ++j) {
            int p = f.supParent[j];
            bool selfSmall = (subWork[j] <= wCut);
            bool parentBigOrRoot = (p == f.nSup) || (subWork[p] > wCut);
            if (selfSmall && parentBigOrRoot) {
                rawSubtrees.push_back({subMin[j], j, f.supColStart[j + 1], subWork[j]});
                for (int s = subMin[j]; s <= j; ++s) inBottom[s] = 1;
            }
        }

        std::vector<SubtreeRange> merged;
        merged.reserve(rawSubtrees.size());
        for (const auto& st : rawSubtrees) {
            if (!merged.empty() &&
                merged.back().supHi + 1 == st.supLo &&
                merged.back().work + st.work <= wCut) {
                merged.back().supHi = st.supHi;
                merged.back().colHi = st.colHi;
                merged.back().work += st.work;
            } else {
                merged.push_back(st);
            }
        }

        std::vector<int> order(merged.size());
        for (size_t i = 0; i < merged.size(); ++i) order[i] = (int)i;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (merged[a].work != merged[b].work) return merged[a].work > merged[b].work;
            return a < b;
        });

        using P = std::pair<int64_t, int>;
        std::priority_queue<P, std::vector<P>, std::greater<P>> pq;
        for (int t = 0; t < T; ++t) pq.push({0, t});

        plan->threadSubtrees.resize(T);
        for (int idx : order) {
            auto [load, tid] = pq.top();
            pq.pop();
            plan->threadSubtrees[tid].push_back(merged[idx]);
            pq.push({load + merged[idx].work, tid});
        }
        for (int t = 0; t < T; ++t) {
            std::sort(plan->threadSubtrees[t].begin(), plan->threadSubtrees[t].end(),
                      [](const SubtreeRange& a, const SubtreeRange& b) { return a.supLo < b.supLo; });
        }
    }

    std::vector<int> topNodes;
    for (int j = 0; j < f.nSup; ++j) {
        if (!inBottom[j]) topNodes.push_back(j);
    }

    if (!topNodes.empty()) {
        plan->colToTop.assign(f.n, -1);
        int topColCursor = 0;
        for (int j : topNodes) {
            int bj = f.supColStart[j], cEnd = f.supColStart[j + 1];
            for (int c = bj; c < cEnd; ++c) {
                plan->colToTop[c] = topColCursor++;
                plan->topToCol.push_back(c);
            }
        }
        plan->nTopCols = topColCursor;

        std::vector<int> fwdLv(f.nSup, -1);
        int maxFwdLv = 0;
        for (int j : topNodes) {
            int lv = 0;
            for (int ci = f.childrenPtr[j]; ci < f.childrenPtr[j + 1]; ++ci) {
                int ch = f.childrenIds[ci];
                if (!inBottom[ch]) lv = std::max(lv, fwdLv[ch] + 1);
            }
            fwdLv[j] = lv;
            maxFwdLv = std::max(maxFwdLv, lv);
        }

        std::vector<int> bwdLv(f.nSup, -1);
        int maxBwdLv = 0;
        for (int idx = (int)topNodes.size() - 1; idx >= 0; --idx) {
            int j = topNodes[idx];
            int p = f.supParent[j];
            int lv = (p == f.nSup || inBottom[p]) ? 0 : (bwdLv[p] + 1);
            bwdLv[j] = lv;
            maxBwdLv = std::max(maxBwdLv, lv);
        }

        auto isBigNode = [&](int j, int levelNodeCount) -> bool {
            int sz = f.supColStart[j + 1] - f.supColStart[j];
            int r = (f.supRowPtr[j + 1] - f.supRowPtr[j]) - sz;
            if (r < 384) return false;
            if (levelNodeCount == 1) return (int64_t)r * sz >= 16384;
            return ((int64_t)r * sz >= 65536) && (levelNodeCount <= 4 || (int64_t)r * sz >= 262144);
        };

        std::vector<std::vector<int>> tmpFwd(maxFwdLv + 1), tmpBwd(maxBwdLv + 1);
        for (int j : topNodes) {
            tmpFwd[fwdLv[j]].push_back(j);
            tmpBwd[bwdLv[j]].push_back(j);
        }

        const int nTopSup = (int)topNodes.size();
        std::vector<int32_t> supToTopIdx;
        if (deterministic) {
            supToTopIdx.assign(f.nSup, -1);
            for (int ti = 0; ti < nTopSup; ++ti) supToTopIdx[topNodes[ti]] = ti;
        }

        plan->fwdTopLevels.resize(maxFwdLv + 1);
        for (int l = 0; l <= maxFwdLv; ++l) {
            int cnt = (int)tmpFwd[l].size();
            auto& grp = plan->fwdTopLevels[l];
            for (int j : tmpFwd[l]) {
                if (isBigNode(j, cnt)) {
                    grp.bigNodes.push_back(j);
                    if (deterministic) grp.bigTopIdx.push_back(supToTopIdx[j]);
                } else {
                    grp.smallNodes.push_back(j);
                    if (deterministic) grp.smallTopIdx.push_back(supToTopIdx[j]);
                }
            }
        }

        if (deterministic) {
            std::vector<int64_t> topSendOff(nTopSup, -1);
            int64_t totalSendRows = 0;
            for (int l = 0; l <= maxFwdLv; ++l) {
                auto& grp = plan->fwdTopLevels[l];
                const size_t nSmall = grp.smallNodes.size();
                grp.smallSendOff.assign(nSmall, -1);
                if (nSmall >= 2) {
                    for (size_t si = 0; si < nSmall; ++si) {
                        int j = grp.smallNodes[si];
                        int m = f.supColStart[j + 1] - f.supColStart[j];
                        int lda = f.supRowPtr[j + 1] - f.supRowPtr[j];
                        if (lda > m) {
                            grp.smallSendOff[si] = totalSendRows;
                            topSendOff[grp.smallTopIdx[si]] = totalSendRows;
                            totalSendRows += (lda - m);
                        }
                    }
                }
            }
            plan->totalSendRows = totalSendRows;

            if (totalSendRows > 0) {
                std::vector<int32_t> pullCounts(nTopSup, 0);
                for (int srcTi = 0; srcTi < nTopSup; ++srcTi) {
                    if (topSendOff[srcTi] < 0) continue;
                    int j = topNodes[srcTi];
                    int m = f.supColStart[j + 1] - f.supColStart[j];
                    int rowStart = f.supRowPtr[j];
                    int lda = f.supRowPtr[j + 1] - rowStart;
                    const int32_t* rowIds = f.supRowIds + rowStart;
                    int r = m;
                    while (r < lda) {
                        int dstSup = f.idSup[rowIds[r]];
                        int dstHi = f.supColStart[dstSup + 1];
                        int dstTi = supToTopIdx[dstSup];
                        if (dstTi >= 0) pullCounts[dstTi]++;
                        ++r;
                        while (r < lda && rowIds[r] < dstHi) ++r;
                    }
                }
                plan->topSupPullPtr.assign(nTopSup + 1, 0);
                for (int ti = 0; ti < nTopSup; ++ti) {
                    plan->topSupPullPtr[ti + 1] = plan->topSupPullPtr[ti] + pullCounts[ti];
                }
                plan->pullSegs.resize(plan->topSupPullPtr[nTopSup]);

                std::vector<int32_t> writePos = plan->topSupPullPtr;
                for (int srcTi = 0; srcTi < nTopSup; ++srcTi) {
                    int64_t baseSend = topSendOff[srcTi];
                    if (baseSend < 0) continue;
                    int j = topNodes[srcTi];
                    int m = f.supColStart[j + 1] - f.supColStart[j];
                    int rowStart = f.supRowPtr[j];
                    int lda = f.supRowPtr[j + 1] - rowStart;
                    const int32_t* rowIds = f.supRowIds + rowStart;
                    int r = m;
                    while (r < lda) {
                        int rStart = r;
                        int dstSup = f.idSup[rowIds[r]];
                        int dstHi = f.supColStart[dstSup + 1];
                        int dstTi = supToTopIdx[dstSup];
                        ++r;
                        while (r < lda && rowIds[r] < dstHi) ++r;
                        if (dstTi >= 0) {
                            plan->pullSegs[writePos[dstTi]++] = PullSegment{
                                baseSend + (rStart - m),
                                rowStart + rStart,
                                r - rStart
                            };
                        }
                    }
                }
            }
        }

        plan->bwdTopLevels.resize(maxBwdLv + 1);
        for (int l = 0; l <= maxBwdLv; ++l) {
            int cnt = (int)tmpBwd[l].size();
            for (int j : tmpBwd[l]) {
                if (isBigNode(j, cnt)) plan->bwdTopLevels[l].bigNodes.push_back(j);
                else plan->bwdTopLevels[l].smallNodes.push_back(j);
            }
        }
    }

    return plan;
}

inline std::shared_ptr<const FactorPlan> GetOrBuildPlan(const NcsLdlFactorData& f, int reqThreads, bool deterministic) {
    const int affMode = (int)GetAffinityPolicy();
    static std::mutex mtx;
    static std::vector<std::shared_ptr<const FactorPlan>> cache;
    {
        std::lock_guard<std::mutex> lock(mtx);
        for (size_t i = 0; i < cache.size(); ++i) {
            if (cache[i]->fp.matches(f, reqThreads, deterministic, affMode)) {
                auto hit = cache[i];
                if (i > 0) {
                    cache.erase(cache.begin() + (ptrdiff_t)i);
                    cache.insert(cache.begin(), hit);
                }
                return hit;
            }
        }
    }
    auto built = BuildFactorPlan(f, reqThreads, deterministic);
    {
        std::lock_guard<std::mutex> lock(mtx);
        cache.insert(cache.begin(), built);
        if (cache.size() > 8) cache.pop_back();
    }
    return built;
}

struct PaddedAtomicInt {
    alignas(64) std::atomic<int> val{0};
};

struct Workspace {
    // Core backsolve buffers
    AlignedBuffer<double> yP;
    AlignedBuffer<double> sendBuf;
    std::vector<AlignedBuffer<double>> wPriv;
    std::vector<AlignedBuffer<double>> uPriv;
    std::vector<AlignedBuffer<double>> topPriv;
    std::vector<int> dirtyLo;
    std::vector<int> dirtyHi;
    SpinBarrier barrier;
    std::unique_ptr<PaddedAtomicInt[]> dynCursors;
    size_t dynCap = 0;

    // Iterative refinement reusable buffers (zero re-malloc across solves)
    AlignedBuffer<double> refSavedRhs;
    AlignedBuffer<double> refResidual;
    AlignedBuffer<double> refPrevSol;
    AlignedBuffer<double> refLocalAx;
    AlignedBuffer<double> refLocalAbsAx;
    AlignedBuffer<double> refHaloAx;
    AlignedBuffer<double> refHaloAbsAx;
    std::vector<AlignedBuffer<double>> refPrivAx;
    std::vector<AlignedBuffer<double>> refPrivAbsAx;
    std::vector<AlignedBuffer<double>> refThreadMetrics;

    void ensureDynCursors(size_t n) {
        if (n > dynCap) {
            dynCursors = std::make_unique<PaddedAtomicInt[]>(n);
            dynCap = n;
        }
        for (size_t i = 0; i < n; ++i) {
            dynCursors[i].val.store(0, std::memory_order_relaxed);
        }
    }
};

inline Workspace& AcquireWorkspace(std::unique_lock<std::mutex>& outLock) {
    static std::mutex wsMtx;
    static Workspace ws;
    outLock = std::unique_lock<std::mutex>(wsMtx, std::try_to_lock);
    if (outLock.owns_lock()) return ws;
    thread_local Workspace tlWs;
    return tlWs;
}

inline void ApplyPullSegments1(int ti, const FactorPlan& plan, const NcsLdlFactorData& f,
                               const double* __restrict sendBuf, double* __restrict yP) noexcept {
    const int pBeg = plan.topSupPullPtr[ti];
    const int pEnd = plan.topSupPullPtr[ti + 1];
    for (int p = pBeg; p < pEnd; ++p) {
        const PullSegment& seg = plan.pullSegs[p];
        const double* __restrict sPtr = sendBuf + seg.sendRowPos;
        const int32_t* __restrict rPtr = f.supRowIds + seg.rowPos;
        const int len = seg.len;
        for (int k = 0; k < len; ++k) {
            yP[rPtr[k]] -= sPtr[k];
        }
    }
}

inline void ExecuteBackSolve1(const NcsLdlFactorData& f, const FactorPlan& plan,
                              const SimdKernels& K,
                              const double* rhsIn, double* solOut, Workspace& ws) {
    const int n = f.n;
    const int nOld = f.nOld;
    const int T = plan.effThreads;
    const bool hasScale = (f.hasScale != 0);

    ws.yP.ensure((size_t)n);
    double* __restrict yP = ws.yP.data;

    const bool useTopBuf = (T > 1 && plan.nTopCols > 0 &&
                            (plan.deterministic || (size_t)plan.nTopCols <= plan.topBufCapDoubles));
    const bool useSendBuf = (T > 1 && plan.deterministic && plan.totalSendRows > 0);
    if (useSendBuf) {
        ws.sendBuf.ensure((size_t)plan.totalSendRows + 8);
    }

    if ((int)ws.wPriv.size() < T) ws.wPriv.resize(T);
    if ((int)ws.uPriv.size() < T) ws.uPriv.resize(T);
    if (useTopBuf) {
        if ((int)ws.topPriv.size() < T) {
            int oldSz = (int)ws.topPriv.size();
            ws.topPriv.resize(T);
            for (int t = oldSz; t < T; ++t) {
                ws.topPriv[t].ensure((size_t)plan.nTopCols + 8);
                std::memset(ws.topPriv[t].data, 0, ws.topPriv[t].cap * sizeof(double));
            }
        }
        ws.dirtyLo.assign(T, plan.nTopCols);
        ws.dirtyHi.assign(T, -1);
    }

    for (int t = 0; t < T; ++t) {
        ws.wPriv[t].ensure((size_t)plan.maxSupSize + 8);
        ws.uPriv[t].ensure((size_t)std::max(1, plan.maxRowsRest) + 8);
        if (useTopBuf && ws.topPriv[t].cap < (size_t)plan.nTopCols + 8) {
            ws.topPriv[t].ensure((size_t)plan.nTopCols + 8);
            std::memset(ws.topPriv[t].data, 0, ws.topPriv[t].cap * sizeof(double));
        }
    }

    const int32_t* __restrict inGather = plan.inGatherIdx.data();
    const double* __restrict pScale = hasScale ? plan.permScale.data() : nullptr;
    const int32_t* __restrict swapOff = plan.swapOff.data();
    const int32_t* __restrict p2x2Off = plan.p2x2Off.data();
    const int32_t* __restrict colToTop = plan.nTopCols > 0 ? plan.colToTop.data() : nullptr;
    const int32_t* __restrict topToCol = plan.nTopCols > 0 ? plan.topToCol.data() : nullptr;

    if (T == 1) {
        double* __restrict w = ws.wPriv[0].data;
        double* __restrict uBuf = ws.uPriv[0].data;
        int dummyLo = 0, dummyHi = -1;

        if (!hasScale) {
            for (int p = 0; p < n; ++p) yP[p] = rhsIn[inGather[p]];
        } else {
            for (int p = 0; p < n; ++p) yP[p] = rhsIn[inGather[p]] * pScale[p];
        }

        for (int j = 0; j < f.nSup; ++j) {
            const int bj = f.supColStart[j];
            const int m = f.supColStart[j + 1] - bj;
            const int rowStart = f.supRowPtr[j];
            const int lda = f.supRowPtr[j + 1] - rowStart;
            const int32_t* rowIds = f.supRowIds + rowStart;
            const double* panel = f.values + f.valPtr[j];
            double* curX = yP + bj;

            if (m == 1 && p2x2Off[j] == p2x2Off[j + 1]) {
                const double x0 = curX[0] * f.diagInv[bj];
                curX[0] = x0;
                if (lda > 1 && x0 != 0.0) {
                    for (int r = 1; r < lda; ++r) yP[rowIds[r]] -= panel[r] * x0;
                }
                continue;
            }

            for (int s = swapOff[j]; s < swapOff[j + 1]; ++s) {
                std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
            }
            std::memcpy(w, curX, (size_t)m * sizeof(double));
            if (m > 1) K.unitLowerTrsv1(m, panel, lda, w);
            for (int i = 0; i < m; ++i) curX[i] = f.diagInv[bj + i] * w[i];
            for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                const int j2 = f.row2x2[k] - bj;
                const double q = f.q2x2[k];
                curX[j2] += q * w[j2 + 1];
                curX[j2 + 1] += q * w[j2];
            }
            if (lda > m) {
                K.l21GemvScatter1[0](m, lda, m, lda, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
            }
        }

        for (int j = f.nSup - 1; j >= 0; --j) {
            const int bj = f.supColStart[j];
            const int m = f.supColStart[j + 1] - bj;
            const int rowStart = f.supRowPtr[j];
            const int lda = f.supRowPtr[j + 1] - rowStart;
            const int32_t* rowIds = f.supRowIds + rowStart;
            const double* panel = f.values + f.valPtr[j];
            double* curX = yP + bj;

            if (m == 1 && p2x2Off[j] == p2x2Off[j + 1]) {
                if (lda > 1) {
                    double s0 = 0.0;
                    for (int r = 1; r < lda; ++r) s0 += panel[r] * yP[rowIds[r]];
                    curX[0] -= f.diagInv[bj] * s0;
                }
                continue;
            }

            if (lda > m) {
                K.l21TransGatherGemv1(m, lda, m, lda, panel, rowIds, yP, uBuf, w);
                for (int i = 0; i < m; ++i) curX[i] -= f.diagInv[bj + i] * w[i];
                for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                    const int j2 = f.row2x2[k] - bj;
                    const double q = f.q2x2[k];
                    curX[j2] -= q * w[j2 + 1];
                    curX[j2 + 1] -= q * w[j2];
                }
            }
            if (m > 1) K.unitLowerTransTrsv1(m, panel, lda, curX);
            for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
            }
        }

        if (plan.identityOldToNew) {
            if (!hasScale) {
                for (int i = 0; i < n; ++i) solOut[i] = yP[f.perm[i]];
            } else {
                for (int i = 0; i < n; ++i) solOut[i] = yP[f.perm[i]] * f.rhsScale[i];
            }
        } else {
            for (int iOld = 0; iOld < nOld; ++iOld) {
                int iNew = f.oldToNew[iOld];
                solOut[iOld] = (iNew < 0) ? 0.0 : (hasScale ? yP[f.perm[iNew]] * f.rhsScale[iNew] : yP[f.perm[iNew]]);
            }
        }
        return;
    }

    ws.barrier.reset(T);
    const size_t nDynPhases = plan.fwdTopLevels.size() + plan.bwdTopLevels.size() + 2;
    ws.ensureDynCursors(nDynPhases);

    GetSpinPool().parallelRun(T, plan.cpuMap, [&](int tid, int numT) {
        int barPhase = 0;
        size_t dynIdx = 0;
        double* __restrict w = ws.wPriv[tid].data;
        double* __restrict uBuf = ws.uPriv[tid].data;
        double* __restrict topBuf = useTopBuf ? ws.topPriv[tid].data : nullptr;
        double* __restrict sendBuf = useSendBuf ? ws.sendBuf.data : nullptr;

        // Steps 0 + 1 + 2: Fused gather + scale + permute with portable software prefetch
        {
            const int chunk = (n + numT - 1) / numT;
            const int pBeg = std::min(n, tid * chunk);
            const int pEnd = std::min(n, (tid + 1) * chunk);
            if (!hasScale) {
                for (int p = pBeg; p < pEnd; ++p) {
                    if (p + 24 < pEnd) PrefetchReadT0(&rhsIn[inGather[p + 24]]);
                    yP[p] = rhsIn[inGather[p]];
                }
            } else {
                for (int p = pBeg; p < pEnd; ++p) {
                    if (p + 24 < pEnd) PrefetchReadT0(&rhsIn[inGather[p + 24]]);
                    yP[p] = rhsIn[inGather[p]] * pScale[p];
                }
            }
        }
        ws.barrier.wait(barPhase);

        // Step 3a: Bottom Independent Subtrees (Forward)
        if (!plan.threadSubtrees.empty()) {
            const auto& myTrees = plan.threadSubtrees[tid];
            int myDirtyLo = plan.nTopCols, myDirtyHi = -1;

            for (const SubtreeRange& st : myTrees) {
                const int colHi = st.colHi;
                for (int j = st.supLo; j <= st.supHi; ++j) {
                    const int bj = f.supColStart[j];
                    const int m = f.supColStart[j + 1] - bj;
                    const int rowStart = f.supRowPtr[j];
                    const int lda = f.supRowPtr[j + 1] - rowStart;
                    const int32_t* rowIds = f.supRowIds + rowStart;
                    const double* panel = f.values + f.valPtr[j];
                    double* curX = yP + bj;

                    if (m == 1 && p2x2Off[j] == p2x2Off[j + 1]) {
                        const double x0 = curX[0] * f.diagInv[bj];
                        curX[0] = x0;
                        if (lda > 1 && x0 != 0.0) {
                            if (plan.nTopCols == 0 || rowIds[lda - 1] < colHi) {
                                for (int r = 1; r < lda; ++r) yP[rowIds[r]] -= panel[r] * x0;
                            } else if (useTopBuf) {
                                int r = 1;
                                while (r < lda && rowIds[r] < colHi) { yP[rowIds[r]] -= panel[r] * x0; ++r; }
                                for (; r < lda; ++r) {
                                    int tc = colToTop[rowIds[r]];
                                    if (tc < myDirtyLo) myDirtyLo = tc;
                                    if (tc > myDirtyHi) myDirtyHi = tc;
                                    topBuf[tc] += panel[r] * x0;
                                }
                            } else {
                                int r = 1;
                                while (r < lda && rowIds[r] < colHi) { yP[rowIds[r]] -= panel[r] * x0; ++r; }
                                for (; r < lda; ++r) AtomicSubDouble(&yP[rowIds[r]], panel[r] * x0);
                            }
                        }
                        continue;
                    }

                    for (int s = swapOff[j]; s < swapOff[j + 1]; ++s) {
                        std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                    }
                    std::memcpy(w, curX, (size_t)m * sizeof(double));
                    if (m > 1) K.unitLowerTrsv1(m, panel, lda, w);
                    for (int i = 0; i < m; ++i) curX[i] = f.diagInv[bj + i] * w[i];
                    for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                        const int j2 = f.row2x2[k] - bj;
                        const double q = f.q2x2[k];
                        curX[j2] += q * w[j2 + 1];
                        curX[j2 + 1] += q * w[j2];
                    }
                    if (lda > m) {
                        if (plan.nTopCols == 0 || rowIds[lda - 1] < colHi) {
                            K.l21GemvScatter1[0](m, lda, m, lda, panel, curX, rowIds, yP, 0, nullptr, nullptr, myDirtyLo, myDirtyHi);
                        } else if (useTopBuf) {
                            K.l21GemvScatter1[1](m, lda, m, lda, panel, curX, rowIds, yP, colHi, colToTop, topBuf, myDirtyLo, myDirtyHi);
                        } else {
                            K.l21GemvScatter1[2](m, lda, m, lda, panel, curX, rowIds, yP, colHi, nullptr, nullptr, myDirtyLo, myDirtyHi);
                        }
                    }
                }
            }

            if (useTopBuf) {
                ws.dirtyLo[tid] = myDirtyLo;
                ws.dirtyHi[tid] = myDirtyHi;
            }
            ws.barrier.wait(barPhase);

            if (useTopBuf) {
                const int nTop = plan.nTopCols;
                const int chunk = (nTop + numT - 1) / numT;
                const int tcBeg = std::min(nTop, tid * chunk);
                const int tcEnd = std::min(nTop, (tid + 1) * chunk);

                if (tcBeg < tcEnd) {
                    for (int tc = tcBeg; tc < tcEnd; ++tc) {
                        double sum = 0.0;
                        for (int t = 0; t < numT; ++t) {
                            if (tc >= ws.dirtyLo[t] && tc <= ws.dirtyHi[t]) {
                                double v = ws.topPriv[t].data[tc];
                                uint64_t bits;
                                std::memcpy(&bits, &v, sizeof(bits));
                                if (bits != 0) {
                                    sum += v;
                                    ws.topPriv[t].data[tc] = 0.0;
                                }
                            }
                        }
                        if (sum != 0.0) yP[topToCol[tc]] -= sum;
                    }
                }
                ws.barrier.wait(barPhase);
            }
        }

        // Step 3b: Top Tree Forward Solve
        int dummyLo = 0, dummyHi = -1;
        for (const TopLevelGroup& grp : plan.fwdTopLevels) {
            if (!grp.smallNodes.empty()) {
                const int nSmall = (int)grp.smallNodes.size();
                auto& cursor = ws.dynCursors[dynIdx++].val;
                if (nSmall == 1) {
                    if (tid == 0) {
                        const int j = grp.smallNodes[0];
                        const int bj = f.supColStart[j];
                        const int m = f.supColStart[j + 1] - bj;
                        const int rowStart = f.supRowPtr[j];
                        const int lda = f.supRowPtr[j + 1] - rowStart;
                        const int32_t* rowIds = f.supRowIds + rowStart;
                        const double* panel = f.values + f.valPtr[j];
                        double* curX = yP + bj;

                        if (useSendBuf) ApplyPullSegments1(grp.smallTopIdx[0], plan, f, sendBuf, yP);
                        for (int s = swapOff[j]; s < swapOff[j + 1]; ++s) std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                        std::memcpy(w, curX, (size_t)m * sizeof(double));
                        if (m > 1) K.unitLowerTrsv1(m, panel, lda, w);
                        for (int i = 0; i < m; ++i) curX[i] = f.diagInv[bj + i] * w[i];
                        for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                            const int j2 = f.row2x2[k] - bj;
                            const double q = f.q2x2[k];
                            curX[j2] += q * w[j2 + 1];
                            curX[j2 + 1] += q * w[j2];
                        }
                        if (lda > m) {
                            K.l21GemvScatter1[0](m, lda, m, lda, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                        }
                    }
                } else {
                    while (true) {
                        int idx = cursor.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= nSmall) break;
                        const int j = grp.smallNodes[idx];
                        const int bj = f.supColStart[j];
                        const int m = f.supColStart[j + 1] - bj;
                        const int rowStart = f.supRowPtr[j];
                        const int lda = f.supRowPtr[j + 1] - rowStart;
                        const int32_t* rowIds = f.supRowIds + rowStart;
                        const double* panel = f.values + f.valPtr[j];
                        double* curX = yP + bj;

                        if (useSendBuf) ApplyPullSegments1(grp.smallTopIdx[idx], plan, f, sendBuf, yP);
                        for (int s = swapOff[j]; s < swapOff[j + 1]; ++s) std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                        std::memcpy(w, curX, (size_t)m * sizeof(double));
                        if (m > 1) K.unitLowerTrsv1(m, panel, lda, w);
                        for (int i = 0; i < m; ++i) curX[i] = f.diagInv[bj + i] * w[i];
                        for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                            const int j2 = f.row2x2[k] - bj;
                            const double q = f.q2x2[k];
                            curX[j2] += q * w[j2 + 1];
                            curX[j2 + 1] += q * w[j2];
                        }
                        if (lda > m) {
                            if (plan.deterministic) {
                                K.l21GemvToBuf1(m, lda, panel, curX, sendBuf + grp.smallSendOff[idx]);
                            } else {
                                K.l21GemvScatter1[3](m, lda, m, lda, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                            }
                        }
                    }
                }
                ws.barrier.wait(barPhase);
            }

            for (size_t bi = 0; bi < grp.bigNodes.size(); ++bi) {
                const int j = grp.bigNodes[bi];
                const int bj = f.supColStart[j];
                const int m = f.supColStart[j + 1] - bj;
                const int rowStart = f.supRowPtr[j];
                const int lda = f.supRowPtr[j + 1] - rowStart;
                const int32_t* rowIds = f.supRowIds + rowStart;
                const double* panel = f.values + f.valPtr[j];
                double* curX = yP + bj;

                if (tid == 0) {
                    if (useSendBuf) ApplyPullSegments1(grp.bigTopIdx[bi], plan, f, sendBuf, yP);
                    for (int s = swapOff[j]; s < swapOff[j + 1]; ++s) std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                    std::memcpy(w, curX, (size_t)m * sizeof(double));
                    if (m > 1) K.unitLowerTrsv1(m, panel, lda, w);
                    for (int i = 0; i < m; ++i) curX[i] = f.diagInv[bj + i] * w[i];
                    for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                        const int j2 = f.row2x2[k] - bj;
                        const double q = f.q2x2[k];
                        curX[j2] += q * w[j2 + 1];
                        curX[j2 + 1] += q * w[j2];
                    }
                }
                ws.barrier.wait(barPhase);

                if (lda > m) {
                    const int rTotal = lda - m;
                    const int nBlocks = (rTotal + 63) / 64;
                    const int bPerT = (nBlocks + numT - 1) / numT;
                    const int rBeg = m + std::min(rTotal, tid * bPerT * 64);
                    const int rEnd = m + std::min(rTotal, (tid + 1) * bPerT * 64);
                    if (rBeg < rEnd) {
                        K.l21GemvScatter1[0](m, lda, rBeg, rEnd, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                    }
                    ws.barrier.wait(barPhase);
                }
            }
        }

        // Step 4a: Top Tree Backward Solve
        for (const TopLevelGroup& grp : plan.bwdTopLevels) {
            for (int j : grp.bigNodes) {
                const int bj = f.supColStart[j];
                const int m = f.supColStart[j + 1] - bj;
                const int rowStart = f.supRowPtr[j];
                const int lda = f.supRowPtr[j + 1] - rowStart;
                const int32_t* rowIds = f.supRowIds + rowStart;
                const double* panel = f.values + f.valPtr[j];
                double* curX = yP + bj;

                if (lda > m) {
                    const int rTotal = lda - m;
                    const int nBlocks = (rTotal + 31) / 32;
                    const int bPerT = (nBlocks + numT - 1) / numT;
                    const int rBeg = m + std::min(rTotal, tid * bPerT * 32);
                    const int rEnd = m + std::min(rTotal, (tid + 1) * bPerT * 32);
                    if (rBeg < rEnd) {
                        K.l21TransGatherGemv1(m, lda, rBeg, rEnd, panel, rowIds, yP, uBuf, w);
                    } else {
                        std::memset(w, 0, (size_t)m * sizeof(double));
                    }
                    ws.barrier.wait(barPhase);

                    if (tid == 0) {
                        double* w0 = ws.wPriv[0].data;
                        for (int t = 1; t < numT; ++t) {
                            const double* wt = ws.wPriv[t].data;
                            for (int i = 0; i < m; ++i) w0[i] += wt[i];
                        }
                        for (int i = 0; i < m; ++i) curX[i] -= f.diagInv[bj + i] * w0[i];
                        for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                            const int j2 = f.row2x2[k] - bj;
                            const double q = f.q2x2[k];
                            curX[j2] -= q * w0[j2 + 1];
                            curX[j2 + 1] -= q * w0[j2];
                        }
                        if (m > 1) K.unitLowerTransTrsv1(m, panel, lda, curX);
                        for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                            std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                        }
                    }
                    ws.barrier.wait(barPhase);
                } else {
                    if (tid == 0) {
                        if (m > 1) K.unitLowerTransTrsv1(m, panel, lda, curX);
                        for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                            std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                        }
                    }
                    ws.barrier.wait(barPhase);
                }
            }

            if (!grp.smallNodes.empty()) {
                const int nSmall = (int)grp.smallNodes.size();
                auto& cursor = ws.dynCursors[dynIdx++].val;
                while (true) {
                    int idx = cursor.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= nSmall) break;
                    const int j = grp.smallNodes[idx];
                    const int bj = f.supColStart[j];
                    const int m = f.supColStart[j + 1] - bj;
                    const int rowStart = f.supRowPtr[j];
                    const int lda = f.supRowPtr[j + 1] - rowStart;
                    const int32_t* rowIds = f.supRowIds + rowStart;
                    const double* panel = f.values + f.valPtr[j];
                    double* curX = yP + bj;

                    if (lda > m) {
                        K.l21TransGatherGemv1(m, lda, m, lda, panel, rowIds, yP, uBuf, w);
                        for (int i = 0; i < m; ++i) curX[i] -= f.diagInv[bj + i] * w[i];
                        for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                            const int j2 = f.row2x2[k] - bj;
                            const double q = f.q2x2[k];
                            curX[j2] -= q * w[j2 + 1];
                            curX[j2 + 1] -= q * w[j2];
                        }
                    }
                    if (m > 1) K.unitLowerTransTrsv1(m, panel, lda, curX);
                    for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                        std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                    }
                }
                ws.barrier.wait(barPhase);
            }
        }

        // Step 4b: Bottom Independent Subtrees Backward Solve
        if (!plan.threadSubtrees.empty()) {
            const auto& myTrees = plan.threadSubtrees[tid];
            for (int ti = (int)myTrees.size() - 1; ti >= 0; --ti) {
                const SubtreeRange& st = myTrees[ti];
                for (int j = st.supHi; j >= st.supLo; --j) {
                    const int bj = f.supColStart[j];
                    const int m = f.supColStart[j + 1] - bj;
                    const int rowStart = f.supRowPtr[j];
                    const int lda = f.supRowPtr[j + 1] - rowStart;
                    const int32_t* rowIds = f.supRowIds + rowStart;
                    const double* panel = f.values + f.valPtr[j];
                    double* curX = yP + bj;

                    if (m == 1 && p2x2Off[j] == p2x2Off[j + 1]) {
                        if (lda > 1) {
                            double s0 = 0.0;
                            for (int r = 1; r < lda; ++r) s0 += panel[r] * yP[rowIds[r]];
                            curX[0] -= f.diagInv[bj] * s0;
                        }
                        continue;
                    }

                    if (lda > m) {
                        K.l21TransGatherGemv1(m, lda, m, lda, panel, rowIds, yP, uBuf, w);
                        for (int i = 0; i < m; ++i) curX[i] -= f.diagInv[bj + i] * w[i];
                        for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                            const int j2 = f.row2x2[k] - bj;
                            const double q = f.q2x2[k];
                            curX[j2] -= q * w[j2 + 1];
                            curX[j2 + 1] -= q * w[j2];
                        }
                    }
                    if (m > 1) K.unitLowerTransTrsv1(m, panel, lda, curX);
                    for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                        std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                    }
                }
            }
            ws.barrier.wait(barPhase);
        }

        // Steps 5 + 6 + 7: Fused unpermute + unscale + expand with portable software prefetch
        if (plan.identityOldToNew) {
            const int chunk = (n + numT - 1) / numT;
            const int iBeg = std::min(n, tid * chunk);
            const int iEnd = std::min(n, (tid + 1) * chunk);
            if (!hasScale) {
                for (int i = iBeg; i < iEnd; ++i) {
                    if (i + 24 < iEnd) PrefetchReadT0(&yP[f.perm[i + 24]]);
                    solOut[i] = yP[f.perm[i]];
                }
            } else {
                for (int i = iBeg; i < iEnd; ++i) {
                    if (i + 24 < iEnd) PrefetchReadT0(&yP[f.perm[i + 24]]);
                    solOut[i] = yP[f.perm[i]] * f.rhsScale[i];
                }
            }
        } else {
            const int chunk = (nOld + numT - 1) / numT;
            const int iBeg = std::min(nOld, tid * chunk);
            const int iEnd = std::min(nOld, (tid + 1) * chunk);
            for (int iOld = iBeg; iOld < iEnd; ++iOld) {
                const int iNew = f.oldToNew[iOld];
                solOut[iOld] = (iNew < 0) ? 0.0 : (hasScale ? yP[f.perm[iNew]] * f.rhsScale[iNew] : yP[f.perm[iNew]]);
            }
        }
    });
}

inline void ExecuteBackSolveMulti(const NcsLdlFactorData& f, const FactorPlan& plan,
                                  const SimdKernels& K,
                                  const double* rhsIn, double* solOut, int nRhs, Workspace& ws) {
    const int n = f.n;
    const int nOld = f.nOld;
    const int T = plan.effThreads;
    const bool hasScale = (f.hasScale != 0);

    ws.yP.ensure((size_t)n * nRhs);
    double* __restrict yP = ws.yP.data;

    const bool useTopBuf = (T > 1 && plan.nTopCols > 0 &&
                            (plan.deterministic || (size_t)plan.nTopCols * nRhs <= plan.topBufCapDoubles));
    const bool useSendBuf = (T > 1 && plan.deterministic && plan.totalSendRows > 0);
    if (useSendBuf) {
        ws.sendBuf.ensure((size_t)plan.totalSendRows * nRhs + 8);
    }

    if ((int)ws.wPriv.size() < T) ws.wPriv.resize(T);
    if ((int)ws.uPriv.size() < T) ws.uPriv.resize(T);
    if (useTopBuf) {
        if ((int)ws.topPriv.size() < T) {
            int oldSz = (int)ws.topPriv.size();
            ws.topPriv.resize(T);
            for (int t = oldSz; t < T; ++t) {
                ws.topPriv[t].ensure((size_t)plan.nTopCols * nRhs + 8);
                std::memset(ws.topPriv[t].data, 0, ws.topPriv[t].cap * sizeof(double));
            }
        }
        ws.dirtyLo.assign(T, plan.nTopCols);
        ws.dirtyHi.assign(T, -1);
    }

    for (int t = 0; t < T; ++t) {
        ws.wPriv[t].ensure((size_t)plan.maxSupSize * nRhs + 8);
        ws.uPriv[t].ensure((size_t)std::max(1, plan.maxRowsRest) * nRhs + 8);
        if (useTopBuf && ws.topPriv[t].cap < (size_t)plan.nTopCols * nRhs + 8) {
            ws.topPriv[t].ensure((size_t)plan.nTopCols * nRhs + 8);
            std::memset(ws.topPriv[t].data, 0, ws.topPriv[t].cap * sizeof(double));
        }
    }

    const int32_t* __restrict inGather = plan.inGatherIdx.data();
    const double* __restrict pScale = hasScale ? plan.permScale.data() : nullptr;
    const int32_t* __restrict swapOff = plan.swapOff.data();
    const int32_t* __restrict p2x2Off = plan.p2x2Off.data();
    const int32_t* __restrict colToTop = plan.nTopCols > 0 ? plan.colToTop.data() : nullptr;
    const int32_t* __restrict topToCol = plan.nTopCols > 0 ? plan.topToCol.data() : nullptr;
    const PullSegment* __restrict pullSegs = plan.pullSegs.data();

    if (T == 1) {
        double* __restrict w = ws.wPriv[0].data;
        double* __restrict uBuf = ws.uPriv[0].data;
        int dummyLo = 0, dummyHi = -1;

        for (int p = 0; p < n; ++p) {
            const int iOld = inGather[p];
            double* dst = yP + (size_t)p * nRhs;
            if (!hasScale) {
                for (int c = 0; c < nRhs; ++c) dst[c] = rhsIn[(size_t)c * nOld + iOld];
            } else {
                const double sc = pScale[p];
                for (int c = 0; c < nRhs; ++c) dst[c] = rhsIn[(size_t)c * nOld + iOld] * sc;
            }
        }

        for (int j = 0; j < f.nSup; ++j) {
            const int bj = f.supColStart[j];
            const int m = f.supColStart[j + 1] - bj;
            const int rowStart = f.supRowPtr[j];
            const int lda = f.supRowPtr[j + 1] - rowStart;
            const int32_t* rowIds = f.supRowIds + rowStart;
            const double* panel = f.values + f.valPtr[j];
            double* curX = yP + (size_t)bj * nRhs;

            K.forwardDiagMulti(bj, m, lda, nRhs, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, w);
            if (lda > m) {
                K.l21GemmScatterMulti[0](m, lda, m, lda, nRhs, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
            }
        }

        for (int j = f.nSup - 1; j >= 0; --j) {
            const int bj = f.supColStart[j];
            const int m = f.supColStart[j + 1] - bj;
            const int rowStart = f.supRowPtr[j];
            const int lda = f.supRowPtr[j + 1] - rowStart;
            const int32_t* rowIds = f.supRowIds + rowStart;
            const double* panel = f.values + f.valPtr[j];
            double* curX = yP + (size_t)bj * nRhs;

            if (lda > m) {
                K.l21TransGatherGemmMulti(m, lda, m, lda, nRhs, panel, rowIds, yP, uBuf, w);
            }
            K.backwardDiagMulti(bj, m, lda, nRhs, lda > m, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, w);
        }

        for (int iOld = 0; iOld < nOld; ++iOld) {
            const int iNew = f.oldToNew[iOld];
            if (iNew < 0) {
                for (int c = 0; c < nRhs; ++c) solOut[(size_t)c * nOld + iOld] = 0.0;
            } else {
                const double* src = yP + (size_t)f.perm[iNew] * nRhs;
                if (!hasScale) {
                    for (int c = 0; c < nRhs; ++c) solOut[(size_t)c * nOld + iOld] = src[c];
                } else {
                    const double sc = f.rhsScale[iNew];
                    for (int c = 0; c < nRhs; ++c) solOut[(size_t)c * nOld + iOld] = src[c] * sc;
                }
            }
        }
        return;
    }

    ws.barrier.reset(T);
    const size_t nDynPhases = plan.fwdTopLevels.size() + plan.bwdTopLevels.size() + 2;
    ws.ensureDynCursors(nDynPhases);

    GetSpinPool().parallelRun(T, plan.cpuMap, [&](int tid, int numT) {
        int barPhase = 0;
        size_t dynIdx = 0;
        double* __restrict w = ws.wPriv[tid].data;
        double* __restrict uBuf = ws.uPriv[tid].data;
        double* __restrict topBuf = useTopBuf ? ws.topPriv[tid].data : nullptr;
        double* __restrict sendBuf = useSendBuf ? ws.sendBuf.data : nullptr;

        {
            const int chunk = (n + numT - 1) / numT;
            const int pBeg = std::min(n, tid * chunk);
            const int pEnd = std::min(n, (tid + 1) * chunk);
            for (int p = pBeg; p < pEnd; ++p) {
                const int iOld = inGather[p];
                double* dst = yP + (size_t)p * nRhs;
                if (!hasScale) {
                    for (int c = 0; c < nRhs; ++c) dst[c] = rhsIn[(size_t)c * nOld + iOld];
                } else {
                    const double sc = pScale[p];
                    for (int c = 0; c < nRhs; ++c) dst[c] = rhsIn[(size_t)c * nOld + iOld] * sc;
                }
            }
        }
        ws.barrier.wait(barPhase);

        if (!plan.threadSubtrees.empty()) {
            const auto& myTrees = plan.threadSubtrees[tid];
            int myDirtyLo = plan.nTopCols, myDirtyHi = -1;

            for (const SubtreeRange& st : myTrees) {
                const int colHi = st.colHi;
                for (int j = st.supLo; j <= st.supHi; ++j) {
                    const int bj = f.supColStart[j];
                    const int m = f.supColStart[j + 1] - bj;
                    const int rowStart = f.supRowPtr[j];
                    const int lda = f.supRowPtr[j + 1] - rowStart;
                    const int32_t* rowIds = f.supRowIds + rowStart;
                    const double* panel = f.values + f.valPtr[j];
                    double* curX = yP + (size_t)bj * nRhs;

                    K.forwardDiagMulti(bj, m, lda, nRhs, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, w);
                    if (lda > m) {
                        if (plan.nTopCols == 0 || rowIds[lda - 1] < colHi) {
                            K.l21GemmScatterMulti[0](m, lda, m, lda, nRhs, panel, curX, rowIds, yP, 0, nullptr, nullptr, myDirtyLo, myDirtyHi);
                        } else if (useTopBuf) {
                            K.l21GemmScatterMulti[1](m, lda, m, lda, nRhs, panel, curX, rowIds, yP, colHi, colToTop, topBuf, myDirtyLo, myDirtyHi);
                        } else {
                            K.l21GemmScatterMulti[2](m, lda, m, lda, nRhs, panel, curX, rowIds, yP, colHi, nullptr, nullptr, myDirtyLo, myDirtyHi);
                        }
                    }
                }
            }

            if (useTopBuf) {
                ws.dirtyLo[tid] = myDirtyLo;
                ws.dirtyHi[tid] = myDirtyHi;
            }
            ws.barrier.wait(barPhase);

            if (useTopBuf) {
                const int nTop = plan.nTopCols;
                const int chunk = (nTop + numT - 1) / numT;
                const int tcBeg = std::min(nTop, tid * chunk);
                const int tcEnd = std::min(nTop, (tid + 1) * chunk);
                if (tcBeg < tcEnd) {
                    for (int tc = tcBeg; tc < tcEnd; ++tc) {
                        double* dst = yP + (size_t)topToCol[tc] * nRhs;
                        for (int t = 0; t < numT; ++t) {
                            if (tc >= ws.dirtyLo[t] && tc <= ws.dirtyHi[t]) {
                                double* src = ws.topPriv[t].data + (size_t)tc * nRhs;
                                for (int c = 0; c < nRhs; ++c) {
                                    double v = src[c];
                                    uint64_t bits;
                                    std::memcpy(&bits, &v, sizeof(bits));
                                    if (bits != 0) {
                                        dst[c] -= v;
                                        src[c] = 0.0;
                                    }
                                }
                            }
                        }
                    }
                }
                ws.barrier.wait(barPhase);
            }
        }

        int dummyLo = 0, dummyHi = -1;
        for (const TopLevelGroup& grp : plan.fwdTopLevels) {
            if (!grp.smallNodes.empty()) {
                const int nSmall = (int)grp.smallNodes.size();
                auto& cursor = ws.dynCursors[dynIdx++].val;
                if (nSmall == 1) {
                    if (tid == 0) {
                        const int j = grp.smallNodes[0];
                        const int bj = f.supColStart[j];
                        const int m = f.supColStart[j + 1] - bj;
                        const int rowStart = f.supRowPtr[j];
                        const int lda = f.supRowPtr[j + 1] - rowStart;
                        const int32_t* rowIds = f.supRowIds + rowStart;
                        const double* panel = f.values + f.valPtr[j];
                        double* curX = yP + (size_t)bj * nRhs;

                        if (useSendBuf) {
                            const int ti = grp.smallTopIdx[0];
                            K.applyPullMulti(plan.topSupPullPtr[ti], plan.topSupPullPtr[ti + 1], nRhs, pullSegs, f.supRowIds, sendBuf, yP);
                        }
                        K.forwardDiagMulti(bj, m, lda, nRhs, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, w);
                        if (lda > m) {
                            K.l21GemmScatterMulti[0](m, lda, m, lda, nRhs, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                        }
                    }
                } else {
                    while (true) {
                        int idx = cursor.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= nSmall) break;
                        const int j = grp.smallNodes[idx];
                        const int bj = f.supColStart[j];
                        const int m = f.supColStart[j + 1] - bj;
                        const int rowStart = f.supRowPtr[j];
                        const int lda = f.supRowPtr[j + 1] - rowStart;
                        const int32_t* rowIds = f.supRowIds + rowStart;
                        const double* panel = f.values + f.valPtr[j];
                        double* curX = yP + (size_t)bj * nRhs;

                        if (useSendBuf) {
                            const int ti = grp.smallTopIdx[idx];
                            K.applyPullMulti(plan.topSupPullPtr[ti], plan.topSupPullPtr[ti + 1], nRhs, pullSegs, f.supRowIds, sendBuf, yP);
                        }
                        K.forwardDiagMulti(bj, m, lda, nRhs, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, w);
                        if (lda > m) {
                            if (plan.deterministic) {
                                K.l21GemmToBufMulti(m, lda, nRhs, panel, curX, sendBuf + (size_t)grp.smallSendOff[idx] * nRhs);
                            } else {
                                K.l21GemmScatterMulti[3](m, lda, m, lda, nRhs, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                            }
                        }
                    }
                }
                ws.barrier.wait(barPhase);
            }
            for (size_t bi = 0; bi < grp.bigNodes.size(); ++bi) {
                const int j = grp.bigNodes[bi];
                const int bj = f.supColStart[j];
                const int m = f.supColStart[j + 1] - bj;
                const int rowStart = f.supRowPtr[j];
                const int lda = f.supRowPtr[j + 1] - rowStart;
                const int32_t* rowIds = f.supRowIds + rowStart;
                const double* panel = f.values + f.valPtr[j];
                double* curX = yP + (size_t)bj * nRhs;

                if (tid == 0) {
                    if (useSendBuf) {
                        const int ti = grp.bigTopIdx[bi];
                        K.applyPullMulti(plan.topSupPullPtr[ti], plan.topSupPullPtr[ti + 1], nRhs, pullSegs, f.supRowIds, sendBuf, yP);
                    }
                    K.forwardDiagMulti(bj, m, lda, nRhs, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, w);
                }
                ws.barrier.wait(barPhase);
                if (lda > m) {
                    const int rTotal = lda - m;
                    const int nBlocks = (rTotal + 15) / 16;
                    const int bPerT = (nBlocks + numT - 1) / numT;
                    const int rBeg = m + std::min(rTotal, tid * bPerT * 16);
                    const int rEnd = m + std::min(rTotal, (tid + 1) * bPerT * 16);
                    if (rBeg < rEnd) {
                        K.l21GemmScatterMulti[0](m, lda, rBeg, rEnd, nRhs, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                    }
                    ws.barrier.wait(barPhase);
                }
            }
        }

        for (const TopLevelGroup& grp : plan.bwdTopLevels) {
            for (int j : grp.bigNodes) {
                const int bj = f.supColStart[j];
                const int m = f.supColStart[j + 1] - bj;
                const int rowStart = f.supRowPtr[j];
                const int lda = f.supRowPtr[j + 1] - rowStart;
                const int32_t* rowIds = f.supRowIds + rowStart;
                const double* panel = f.values + f.valPtr[j];
                double* curX = yP + (size_t)bj * nRhs;

                if (lda > m) {
                    const int rTotal = lda - m;
                    const int nBlocks = (rTotal + 15) / 16;
                    const int bPerT = (nBlocks + numT - 1) / numT;
                    const int rBeg = m + std::min(rTotal, tid * bPerT * 16);
                    const int rEnd = m + std::min(rTotal, (tid + 1) * bPerT * 16);
                    if (rBeg < rEnd) {
                        K.l21TransGatherGemmMulti(m, lda, rBeg, rEnd, nRhs, panel, rowIds, yP, uBuf, w);
                    } else {
                        std::memset(w, 0, (size_t)m * nRhs * sizeof(double));
                    }
                    ws.barrier.wait(barPhase);
                    if (tid == 0) {
                        double* w0 = ws.wPriv[0].data;
                        const size_t len = (size_t)m * nRhs;
                        for (int t = 1; t < numT; ++t) {
                            const double* wt = ws.wPriv[t].data;
                            for (size_t i = 0; i < len; ++i) w0[i] += wt[i];
                        }
                        K.backwardDiagMulti(bj, m, lda, nRhs, true, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, w0);
                    }
                    ws.barrier.wait(barPhase);
                } else {
                    if (tid == 0) {
                        K.backwardDiagMulti(bj, m, lda, nRhs, false, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, nullptr);
                    }
                    ws.barrier.wait(barPhase);
                }
            }
            if (!grp.smallNodes.empty()) {
                const int nSmall = (int)grp.smallNodes.size();
                auto& cursor = ws.dynCursors[dynIdx++].val;
                while (true) {
                    int idx = cursor.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= nSmall) break;
                    const int j = grp.smallNodes[idx];
                    const int bj = f.supColStart[j];
                    const int m = f.supColStart[j + 1] - bj;
                    const int rowStart = f.supRowPtr[j];
                    const int lda = f.supRowPtr[j + 1] - rowStart;
                    const int32_t* rowIds = f.supRowIds + rowStart;
                    const double* panel = f.values + f.valPtr[j];
                    double* curX = yP + (size_t)bj * nRhs;

                    if (lda > m) {
                        K.l21TransGatherGemmMulti(m, lda, m, lda, nRhs, panel, rowIds, yP, uBuf, w);
                    }
                    K.backwardDiagMulti(bj, m, lda, nRhs, lda > m, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, w);
                }
                ws.barrier.wait(barPhase);
            }
        }

        if (!plan.threadSubtrees.empty()) {
            const auto& myTrees = plan.threadSubtrees[tid];
            for (int ti = (int)myTrees.size() - 1; ti >= 0; --ti) {
                const SubtreeRange& st = myTrees[ti];
                for (int j = st.supHi; j >= st.supLo; --j) {
                    const int bj = f.supColStart[j];
                    const int m = f.supColStart[j + 1] - bj;
                    const int rowStart = f.supRowPtr[j];
                    const int lda = f.supRowPtr[j + 1] - rowStart;
                    const int32_t* rowIds = f.supRowIds + rowStart;
                    const double* panel = f.values + f.valPtr[j];
                    double* curX = yP + (size_t)bj * nRhs;

                    if (lda > m) {
                        K.l21TransGatherGemmMulti(m, lda, m, lda, nRhs, panel, rowIds, yP, uBuf, w);
                    }
                    K.backwardDiagMulti(bj, m, lda, nRhs, lda > m, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, w);
                }
            }
            ws.barrier.wait(barPhase);
        }

        {
            const int chunk = (nOld + numT - 1) / numT;
            const int iBeg = std::min(nOld, tid * chunk);
            const int iEnd = std::min(nOld, (tid + 1) * chunk);
            for (int iOld = iBeg; iOld < iEnd; ++iOld) {
                const int iNew = f.oldToNew[iOld];
                if (iNew < 0) {
                    for (int c = 0; c < nRhs; ++c) solOut[(size_t)c * nOld + iOld] = 0.0;
                } else {
                    const double* src = yP + (size_t)f.perm[iNew] * nRhs;
                    if (!hasScale) {
                        for (int c = 0; c < nRhs; ++c) solOut[(size_t)c * nOld + iOld] = src[c];
                    } else {
                        const double sc = f.rhsScale[iNew];
                        for (int c = 0; c < nRhs; ++c) solOut[(size_t)c * nOld + iOld] = src[c] * sc;
                    }
                }
            }
        }
    });
}

inline void ExecuteSolveDispatch(const NcsLdlFactorData& f, const FactorPlan& plan,
                                 const SimdKernels& K,
                                 const double* rhsIn, double* solOut, int nRhs,
                                 Workspace& ws) {
    if (nRhs <= 0) return;
    if (f.n == 0) {
        std::memset(solOut, 0, (size_t)f.nOld * (size_t)nRhs * sizeof(double));
        return;
    }
    if (nRhs == 1) {
        ExecuteBackSolve1(f, plan, K, rhsIn, solOut, ws);
    } else if (plan.deterministic && nRhs > 32) {
        for (int cOff = 0; cOff < nRhs; cOff += 32) {
            const int curRhs = std::min(32, nRhs - cOff);
            const size_t off = (size_t)cOff * (size_t)f.nOld;
            ExecuteBackSolveMulti(f, plan, K, rhsIn + off, solOut + off, curRhs, ws);
        }
    } else {
        ExecuteBackSolveMulti(f, plan, K, rhsIn, solOut, nRhs, ws);
    }
}

inline int DefaultThreadCount() noexcept {
    const char* env = std::getenv("OMP_NUM_THREADS");
    if (env && *env) {
        int v = std::atoi(env);
        if (v > 0) return v;
    }
    return std::max(1, GetCpuTopology().totalAllowed);
}

inline bool EnvDeterministicEnabled() noexcept {
    const char* env = std::getenv("NCS_EXTERNAL_LDL_DETERMINISTIC");
    if (!env || !*env) return false;
    if (env[0] == '0' && env[1] == '\0') return false;
    if ((env[0] == 'f' || env[0] == 'F') && (env[1] == '\0' || env[1] == 'a' || env[1] == 'A')) return false;
    if ((env[0] == 'o' || env[0] == 'O') && (env[1] == 'f' || env[1] == 'F')) return false;
    if ((env[0] == 'n' || env[0] == 'N') && (env[1] == '\0' || env[1] == 'o' || env[1] == 'O')) return false;
    return true;
}

} // namespace ncs_ext

#endif // NCS_EXT_SOLVE_PLAN_HPP
