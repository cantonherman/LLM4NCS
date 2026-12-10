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

inline uint64_t HashIntArrayBounded(const int32_t* arr, int len, uint64_t h) noexcept {
    if (!arr || len <= 0) return h;
    if (len <= 16384) {
        return FastHashBytes(arr, (size_t)len * sizeof(int32_t), h);
    }
    const int step = std::max(1, len / 4096);
    for (int i = 0; i < len; i += step) {
        h ^= (uint64_t)(uint32_t)arr[i];
        h *= 0x94D049BB133111EBULL;
        h ^= (h >> 31);
    }
    h ^= (uint64_t)(uint32_t)arr[len - 1];
    return h * 0x94D049BB133111EBULL;
}

// Exact balanced block range partitioning (eliminates ceiling idle-thread waste)
inline void SplitBlockRange(int rTotal, int blkSize, int tid, int numT, int offset,
                            int& rBeg, int& rEnd) noexcept {
    const int nBlocks = (rTotal + blkSize - 1) / blkSize;
    const int base = nBlocks / numT;
    const int rem = nBlocks % numT;
    const int bBeg = tid * base + std::min(tid, rem);
    const int bEnd = bBeg + base + (tid < rem ? 1 : 0);
    rBeg = offset + std::min(rTotal, bBeg * blkSize);
    rEnd = offset + std::min(rTotal, bEnd * blkSize);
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
    bool smallNoConflict = false;
    std::vector<int> bigNodes;
    std::vector<int32_t> bigTopIdx;
    bool bwdBigBalanced = false;
    bool bwdUseTeams = false;
    std::vector<int32_t> bwdTeamBi;
    std::vector<int32_t> bwdTeamBeg;
    std::vector<int32_t> bwdTeamSize;
};

// Purely symbolic fingerprint: independent of numeric values, swaps, 2x2 pivots, or buffer reallocation.
// Guarantees 100% SymbolicPlan cache hit across repeated Factorize() calls on the same sparsity pattern.
struct SymbolicFingerprint {
    int32_t nOld = 0, n = 0, nSup = 0;
    int64_t nFacNz = 0;
    int numThreads = 0;
    bool deterministic = false;
    int affinityMode = 0;
    uint64_t symHash = 0;

    static uint64_t computeHash(const NcsLdlFactorData& f) noexcept {
        uint64_t h = 0x9E3779B97F4A7C15ULL;
        h = HashIntArrayBounded(f.supColStart, f.nSup + 1, h);
        h = HashIntArrayBounded(f.supRowPtr, f.nSup + 1, h);
        h = HashIntArrayBounded(f.supParent, f.nSup, h);
        h = HashIntArrayBounded(f.permInv, f.n, h);
        h = HashIntArrayBounded(f.oldToNew, f.nOld, h);
        if (f.nSup > 0 && f.supRowPtr && f.supRowIds) {
            h = HashIntArrayBounded(f.supRowIds, f.supRowPtr[f.nSup], h);
        }
        if (f.nSup > 0 && f.childrenPtr) {
            h = HashIntArrayBounded(f.childrenPtr, f.nSup + 1, h);
        }
        return h;
    }

    static SymbolicFingerprint make(const NcsLdlFactorData& f, int th, bool det, int aff) noexcept {
        SymbolicFingerprint fp;
        fp.nOld = f.nOld;
        fp.n = f.n;
        fp.nSup = f.nSup;
        fp.nFacNz = f.nFacNz;
        fp.numThreads = th;
        fp.deterministic = det;
        fp.affinityMode = aff;
        fp.symHash = computeHash(f);
        return fp;
    }

    bool equals(const SymbolicFingerprint& o) const noexcept {
        return nOld == o.nOld && n == o.n && nSup == o.nSup && nFacNz == o.nFacNz &&
               numThreads == o.numThreads && deterministic == o.deterministic &&
               affinityMode == o.affinityMode && symHash == o.symHash;
    }
};

struct SymbolicPlan {
    SymbolicFingerprint fp;
    int effThreads = 1;
    bool deterministic = false;
    std::vector<int> cpuMap;
    size_t topBufCapDoubles = 131072;
    bool identityOldToNew = true;

    std::vector<int32_t> inGatherIdx;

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

struct NumericFingerprint {
    const NcsLdlFactorData* facPtr = nullptr;
    const void* memPtr = nullptr;
    uint64_t memBytes = 0;
    int32_t nOld = 0, n = 0, nSup = 0, num2x2 = 0, numSwapPairs = 0, hasScale = 0;
    int64_t nFacNz = 0;
    const int32_t* supColStart = nullptr;
    const int32_t* supRowPtr = nullptr;
    const int32_t* numSwaps = nullptr;
    const int32_t* row2x2 = nullptr;
    const double* rhsScale = nullptr;
    uint64_t numHash = 0;
    int numThreads = 0;
    bool deterministic = false;
    int affinityMode = 0;

    static uint64_t computeNumHash(const NcsLdlFactorData& f) noexcept {
        uint64_t h = 0xD1B54A32D192ED03ULL;
        h = HashIntArrayBounded(f.numSwaps, f.nSup, h);
        h = HashIntArrayBounded(f.row2x2, f.num2x2, h);
        if (f.hasScale != 0 && f.rhsScale && f.n > 0) {
            const int step = std::max(1, f.n / 64);
            for (int i = 0; i < f.n; i += step) {
                uint64_t bits;
                std::memcpy(&bits, &f.rhsScale[i], sizeof(bits));
                h ^= bits;
                h *= 0x94D049BB133111EBULL;
            }
        }
        return h;
    }

    static NumericFingerprint make(const NcsLdlFactorData& f, int th, bool det, int aff) noexcept {
        NumericFingerprint fp;
        fp.facPtr = &f;
        fp.memPtr = f._mem;
        fp.memBytes = f._memBytes;
        fp.nOld = f.nOld;
        fp.n = f.n;
        fp.nSup = f.nSup;
        fp.num2x2 = f.num2x2;
        fp.numSwapPairs = f.numSwapPairs;
        fp.hasScale = f.hasScale;
        fp.nFacNz = f.nFacNz;
        fp.supColStart = f.supColStart;
        fp.supRowPtr = f.supRowPtr;
        fp.numSwaps = f.numSwaps;
        fp.row2x2 = f.row2x2;
        fp.rhsScale = f.rhsScale;
        fp.numHash = computeNumHash(f);
        fp.numThreads = th;
        fp.deterministic = det;
        fp.affinityMode = aff;
        return fp;
    }

    bool matches(const NcsLdlFactorData& f, int th, bool det, int aff) const noexcept {
        if (facPtr != &f || memPtr != f._mem || memBytes != f._memBytes ||
            numThreads != th || deterministic != det || affinityMode != aff) {
            return false;
        }
        if (nOld != f.nOld || n != f.n || nSup != f.nSup || nFacNz != f.nFacNz) return false;
        if (num2x2 != f.num2x2 || numSwapPairs != f.numSwapPairs || hasScale != f.hasScale) return false;
        if (supColStart != f.supColStart || supRowPtr != f.supRowPtr ||
            numSwaps != f.numSwaps || row2x2 != f.row2x2 || rhsScale != f.rhsScale) return false;
        return numHash == computeNumHash(f);
    }
};

struct FactorPlan {
    NumericFingerprint fp;
    std::shared_ptr<const SymbolicPlan> sym;
    // Public convenience mirrors for callers (e.g. iter_refine.hpp)
    int effThreads = 1;
    bool deterministic = false;
    std::vector<int> cpuMap;

    // Lightweight numeric-phase arrays rebuilt quickly on re-Factorize
    std::vector<double> permScale;
    std::vector<int32_t> swapOff;
    std::vector<int32_t> p2x2Off;
};

inline std::shared_ptr<const SymbolicPlan> BuildSymbolicPlan(const NcsLdlFactorData& f,
                                                             const SymbolicFingerprint& symFp,
                                                             int reqThreads, bool deterministic) {
    auto sp = std::make_shared<SymbolicPlan>();
    sp->fp = symFp;
    sp->deterministic = deterministic;

    int64_t totalWork = 0;
    std::vector<int64_t> nodeWork(f.nSup, 0);
    for (int j = 0; j < f.nSup; ++j) {
        int sz = f.supColStart[j + 1] - f.supColStart[j];
        int nr = f.supRowPtr[j + 1] - f.supRowPtr[j];
        sp->maxSupSize = std::max(sp->maxSupSize, sz);
        sp->maxRowsRest = std::max(sp->maxRowsRest, nr - sz);
        nodeWork[j] = (int64_t)nr * sz + 24;
        totalWork += nodeWork[j];
    }

    int T = std::max(1, reqThreads);
    const auto& topo = GetCpuTopology();
    if (totalWork < 32768 || f.nSup <= 1) {
        sp->effThreads = 1;
    } else {
        sp->effThreads = T;
        sp->cpuMap = topo.buildDomainAssignment(T);
        sp->topBufCapDoubles = topo.adaptiveTopBufCap(T);
    }

    // Build inGatherIdx (parallelized for large n to cut cold-start latency)
    sp->identityOldToNew = (f.nOld == f.n);
    std::vector<int32_t> newToOld(f.n, 0);
    if (sp->effThreads > 1 && f.nOld >= 262144) {
        std::atomic<int> notIdent{sp->identityOldToNew ? 0 : 1};
        GetSpinPool().parallelRun(sp->effThreads, sp->cpuMap, [&](int tid, int numT) {
            const int chunk = (f.nOld + numT - 1) / numT;
            const int beg = std::min(f.nOld, tid * chunk);
            const int end = std::min(f.nOld, (tid + 1) * chunk);
            bool localDiff = false;
            for (int iOld = beg; iOld < end; ++iOld) {
                int iNew = f.oldToNew[iOld];
                if (iNew != iOld) localDiff = true;
                if (iNew >= 0) newToOld[iNew] = iOld;
            }
            if (localDiff) notIdent.store(1, std::memory_order_relaxed);
        });
        sp->identityOldToNew = (notIdent.load(std::memory_order_relaxed) == 0);
    } else {
        for (int iOld = 0; iOld < f.nOld; ++iOld) {
            int iNew = f.oldToNew[iOld];
            if (iNew != iOld) sp->identityOldToNew = false;
            if (iNew >= 0) newToOld[iNew] = iOld;
        }
    }

    sp->inGatherIdx.resize(f.n);
    if (sp->effThreads > 1 && f.n >= 262144) {
        GetSpinPool().parallelRun(sp->effThreads, sp->cpuMap, [&](int tid, int numT) {
            const int chunk = (f.n + numT - 1) / numT;
            const int beg = std::min(f.n, tid * chunk);
            const int end = std::min(f.n, (tid + 1) * chunk);
            for (int p = beg; p < end; ++p) {
                sp->inGatherIdx[p] = newToOld[f.permInv[p]];
            }
        });
    } else {
        for (int p = 0; p < f.n; ++p) {
            sp->inGatherIdx[p] = newToOld[f.permInv[p]];
        }
    }

    if (sp->effThreads <= 1) {
        return sp;
    }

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

        sp->threadSubtrees.resize(T);
        for (int idx : order) {
            auto topItem = pq.top();
            pq.pop();
            sp->threadSubtrees[topItem.second].push_back(merged[idx]);
            pq.push({topItem.first + merged[idx].work, topItem.second});
        }
        for (int t = 0; t < T; ++t) {
            std::sort(sp->threadSubtrees[t].begin(), sp->threadSubtrees[t].end(),
                      [](const SubtreeRange& a, const SubtreeRange& b) { return a.supLo < b.supLo; });
        }
    }

    std::vector<int> topNodes;
    for (int j = 0; j < f.nSup; ++j) {
        if (!inBottom[j]) topNodes.push_back(j);
    }

    if (!topNodes.empty()) {
        sp->colToTop.assign(f.n, -1);
        int topColCursor = 0;
        for (int j : topNodes) {
            int bj = f.supColStart[j], cEnd = f.supColStart[j + 1];
            for (int c = bj; c < cEnd; ++c) {
                sp->colToTop[c] = topColCursor++;
                sp->topToCol.push_back(c);
            }
        }
        sp->nTopCols = topColCursor;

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
            int64_t area = (int64_t)r * sz;
            if (levelNodeCount == 1) return area >= 16384;
            return (area >= 65536) && (levelNodeCount <= 4 || area >= 262144);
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

        sp->fwdTopLevels.resize(maxFwdLv + 1);
        std::vector<int32_t> seenRowLv(f.n, -1);
        for (int l = 0; l <= maxFwdLv; ++l) {
            int cnt = (int)tmpFwd[l].size();
            auto& grp = sp->fwdTopLevels[l];
            for (int j : tmpFwd[l]) {
                if (isBigNode(j, cnt)) {
                    grp.bigNodes.push_back(j);
                    if (deterministic) grp.bigTopIdx.push_back(supToTopIdx[j]);
                } else {
                    grp.smallNodes.push_back(j);
                    if (deterministic) grp.smallTopIdx.push_back(supToTopIdx[j]);
                }
            }
            // Detect conflict-free smallNode levels so non-deterministic forward scatter avoids AtomicSubDouble CAS loops
            if (grp.smallNodes.size() >= 2) {
                bool conflict = false;
                for (int j : grp.smallNodes) {
                    const int m = f.supColStart[j + 1] - f.supColStart[j];
                    const int rowStart = f.supRowPtr[j];
                    const int lda = f.supRowPtr[j + 1] - rowStart;
                    const int32_t* rowIds = f.supRowIds + rowStart;
                    for (int r = m; r < lda; ++r) {
                        const int row = rowIds[r];
                        if (seenRowLv[row] == l) {
                            conflict = true;
                            break;
                        }
                        seenRowLv[row] = l;
                    }
                    if (conflict) break;
                }
                grp.smallNoConflict = !conflict;
            }
        }

        if (deterministic) {
            std::vector<int64_t> topSendOff(nTopSup, -1);
            int64_t totalSendRows = 0;
            for (int l = 0; l <= maxFwdLv; ++l) {
                auto& grp = sp->fwdTopLevels[l];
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
            sp->totalSendRows = totalSendRows;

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
                sp->topSupPullPtr.assign(nTopSup + 1, 0);
                for (int ti = 0; ti < nTopSup; ++ti) {
                    sp->topSupPullPtr[ti + 1] = sp->topSupPullPtr[ti] + pullCounts[ti];
                }
                sp->pullSegs.resize(sp->topSupPullPtr[nTopSup]);

                std::vector<int32_t> writePos = sp->topSupPullPtr;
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
                            sp->pullSegs[writePos[dstTi]++] = PullSegment{
                                baseSend + (rStart - m),
                                rowStart + rStart,
                                r - rStart
                            };
                        }
                    }
                }
            }
        }

        sp->bwdTopLevels.resize(maxBwdLv + 1);
        for (int l = 0; l <= maxBwdLv; ++l) {
            int cnt = (int)tmpBwd[l].size();
            auto& grp = sp->bwdTopLevels[l];
            for (int j : tmpBwd[l]) {
                if (isBigNode(j, cnt)) grp.bigNodes.push_back(j);
                else grp.smallNodes.push_back(j);
            }
            const int nBig = (int)grp.bigNodes.size();
            if (nBig >= 2) {
                std::vector<int64_t> bWork(nBig, 1);
                int64_t sumWork = 0, maxWork = 0;
                for (int bi = 0; bi < nBig; ++bi) {
                    int j = grp.bigNodes[bi];
                    int sz = f.supColStart[j + 1] - f.supColStart[j];
                    int r = (f.supRowPtr[j + 1] - f.supRowPtr[j]) - sz;
                    int64_t w = std::max<int64_t>(1, (int64_t)r * sz + ((int64_t)sz * sz) / 2);
                    bWork[bi] = w;
                    sumWork += w;
                    if (w > maxWork) maxWork = w;
                }
                grp.bwdBigBalanced = (maxWork * 4 * (int64_t)nBig <= sumWork * 5);

                // Greedy bottleneck-minimizing proportional team allocation for 2 <= nBig < T:
                // Handles heterogeneous sibling bigNodes in 2 barriers total (concurrent L21^T + L22^T TRSV).
                if (nBig < T) {
                    std::vector<int> tSz(nBig, 1);
                    int remT = T - nBig;
                    while (remT > 0) {
                        int bestBi = 0;
                        double bestLoad = (double)bWork[0] / (double)tSz[0];
                        for (int bi = 1; bi < nBig; ++bi) {
                            double load = (double)bWork[bi] / (double)tSz[bi];
                            if (load > bestLoad) {
                                bestLoad = load;
                                bestBi = bi;
                            }
                        }
                        tSz[bestBi]++;
                        remT--;
                    }
                    double maxPerT = 0.0;
                    for (int bi = 0; bi < nBig; ++bi) {
                        double load = (double)bWork[bi] / (double)tSz[bi];
                        if (load > maxPerT) maxPerT = load;
                    }
                    const double idealPerT = (double)sumWork / (double)T;
                    if (maxPerT <= 1.22 * idealPerT) {
                        grp.bwdUseTeams = true;
                        grp.bwdTeamBi.resize(T);
                        grp.bwdTeamBeg.resize(T);
                        grp.bwdTeamSize.resize(T);
                        int cur = 0;
                        for (int bi = 0; bi < nBig; ++bi) {
                            for (int k = 0; k < tSz[bi]; ++k) {
                                grp.bwdTeamBi[cur + k] = bi;
                                grp.bwdTeamBeg[cur + k] = cur;
                                grp.bwdTeamSize[cur + k] = tSz[bi];
                            }
                            cur += tSz[bi];
                        }
                    }
                }
            }
        }
    }

    return sp;
}

inline std::shared_ptr<const FactorPlan> BuildNumericPlan(const NcsLdlFactorData& f,
                                                          std::shared_ptr<const SymbolicPlan> sym,
                                                          int reqThreads, bool deterministic, int affMode) {
    auto plan = std::make_shared<FactorPlan>();
    plan->fp = NumericFingerprint::make(f, reqThreads, deterministic, affMode);
    plan->effThreads = sym->effThreads;
    plan->deterministic = sym->deterministic;
    if (plan->effThreads > 1) {
        const size_t facBytes = (f.nFacNz > 0) ? ((size_t)f.nFacNz * sizeof(double)) : 0;
        plan->cpuMap = GetCpuTopology().buildAdaptiveDomainAssignment(plan->effThreads, f.values, facBytes);
    } else {
        plan->cpuMap = sym->cpuMap;
    }
    plan->sym = std::move(sym);

    if (f.hasScale != 0 && f.rhsScale && f.permInv && f.n > 0) {
        plan->permScale.resize((size_t)f.n);
        if (plan->effThreads > 1 && f.n >= 65536) {
            GetSpinPool().parallelRun(plan->effThreads, plan->cpuMap, [&](int tid, int numT) {
                const int chunk = (f.n + numT - 1) / numT;
                const int beg = std::min(f.n, tid * chunk);
                const int end = std::min(f.n, (tid + 1) * chunk);
                for (int p = beg; p < end; ++p) {
                    plan->permScale[p] = f.rhsScale[f.permInv[p]];
                }
            });
        } else {
            for (int p = 0; p < f.n; ++p) {
                plan->permScale[p] = f.rhsScale[f.permInv[p]];
            }
        }
    }

    plan->swapOff.resize((size_t)f.nSup + 1, 0);
    plan->p2x2Off.resize((size_t)f.nSup + 1, 0);
    for (int j = 0; j < f.nSup; ++j) {
        plan->swapOff[j + 1] = plan->swapOff[j] + f.numSwaps[j];
    }
    for (int k = 0; k < f.num2x2; ++k) {
        int j = f.idSup[f.row2x2[k]];
        plan->p2x2Off[j + 1]++;
    }
    for (int j = 0; j < f.nSup; ++j) {
        plan->p2x2Off[j + 1] += plan->p2x2Off[j];
    }
    return plan;
}

inline std::shared_ptr<const FactorPlan> GetOrBuildPlan(const NcsLdlFactorData& f, int reqThreads, bool deterministic) {
    const int affMode = (int)GetAffinityPolicy();
    static std::mutex mtx;
    static std::vector<std::shared_ptr<const FactorPlan>> planCache;
    static std::vector<std::shared_ptr<const SymbolicPlan>> symCache;

    // Fast path 1: exact FactorPlan hit (same factor + unchanged numeric swap/2x2 offsets)
    {
        std::lock_guard<std::mutex> lock(mtx);
        for (size_t i = 0; i < planCache.size(); ++i) {
            if (planCache[i]->fp.matches(f, reqThreads, deterministic, affMode)) {
                auto hit = planCache[i];
                if (i > 0) {
                    planCache.erase(planCache.begin() + (ptrdiff_t)i);
                    planCache.insert(planCache.begin(), hit);
                }
                return hit;
            }
        }
    }

    // Fast path 2: SymbolicPlan cache hit (re-Factorize on same sparsity pattern!)
    const SymbolicFingerprint symFp = SymbolicFingerprint::make(f, reqThreads, deterministic, affMode);
    std::shared_ptr<const SymbolicPlan> symHit;
    {
        std::lock_guard<std::mutex> lock(mtx);
        for (size_t i = 0; i < symCache.size(); ++i) {
            if (symCache[i]->fp.equals(symFp)) {
                symHit = symCache[i];
                if (i > 0) {
                    symCache.erase(symCache.begin() + (ptrdiff_t)i);
                    symCache.insert(symCache.begin(), symHit);
                }
                break;
            }
        }
    }

    if (!symHit) {
        symHit = BuildSymbolicPlan(f, symFp, reqThreads, deterministic);
        std::lock_guard<std::mutex> lock(mtx);
        symCache.insert(symCache.begin(), symHit);
        if (symCache.size() > 8) symCache.pop_back();
    }

    auto built = BuildNumericPlan(f, std::move(symHit), reqThreads, deterministic, affMode);
    {
        std::lock_guard<std::mutex> lock(mtx);
        planCache.insert(planCache.begin(), built);
        if (planCache.size() > 8) planCache.pop_back();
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

inline void ApplyPullSegments1(int ti, const SymbolicPlan& sp, const NcsLdlFactorData& f,
                               const double* __restrict sendBuf, double* __restrict yP) noexcept {
    const int pBeg = sp.topSupPullPtr[ti];
    const int pEnd = sp.topSupPullPtr[ti + 1];
    for (int p = pBeg; p < pEnd; ++p) {
        const PullSegment& seg = sp.pullSegs[p];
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
    const SymbolicPlan& sp = *plan.sym;
    const int n = f.n;
    const int nOld = f.nOld;
    const int T = sp.effThreads;
    const bool hasScale = (f.hasScale != 0);

    ws.yP.ensure((size_t)n);
    double* __restrict yP = ws.yP.data;

    const bool useTopBuf = (T > 1 && sp.nTopCols > 0 &&
                            (sp.deterministic || (size_t)sp.nTopCols <= sp.topBufCapDoubles));
    const bool useSendBuf = (T > 1 && sp.deterministic && sp.totalSendRows > 0);
    if (useSendBuf) {
        ws.sendBuf.ensure((size_t)sp.totalSendRows + 8);
    }

    if ((int)ws.wPriv.size() < T) ws.wPriv.resize(T);
    if ((int)ws.uPriv.size() < T) ws.uPriv.resize(T);
    if (useTopBuf) {
        if ((int)ws.topPriv.size() < T) ws.topPriv.resize(T);
        ws.dirtyLo.assign(T, sp.nTopCols);
        ws.dirtyHi.assign(T, -1);
    }

    const size_t wNeed = (size_t)sp.maxSupSize + 8;
    const size_t uNeed = (size_t)std::max(1, sp.maxRowsRest) + 8;
    const size_t topNeed = useTopBuf ? ((size_t)sp.nTopCols + 8) : 0;

    if (T == 1) {
        ws.wPriv[0].ensure(wNeed);
        ws.uPriv[0].ensure(uNeed);
    }

    const int32_t* __restrict inGather = sp.inGatherIdx.data();
    const double* __restrict pScale = (hasScale && !plan.permScale.empty()) ? plan.permScale.data() : nullptr;
    const int32_t* __restrict swapOff = plan.swapOff.data();
    const int32_t* __restrict p2x2Off = plan.p2x2Off.data();
    const int32_t* __restrict colToTop = sp.nTopCols > 0 ? sp.colToTop.data() : nullptr;
    const int32_t* __restrict topToCol = sp.nTopCols > 0 ? sp.topToCol.data() : nullptr;

    if (T == 1) {
        double* __restrict w = ws.wPriv[0].data;
        double* __restrict uBuf = ws.uPriv[0].data;
        int dummyLo = 0, dummyHi = -1;

        if (!pScale) {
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

        if (sp.identityOldToNew) {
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
    const size_t nDynPhases = sp.fwdTopLevels.size() + sp.bwdTopLevels.size() + 2;
    ws.ensureDynCursors(nDynPhases);

    GetSpinPool().parallelRun(T, plan.cpuMap, [&](int tid, int numT) {
        // Per-thread NUMA-local first-touch allocation for private scratchpads (zero extra barriers)
        ws.wPriv[tid].ensure(wNeed);
        ws.uPriv[tid].ensure(uNeed);
        if (useTopBuf && ws.topPriv[tid].cap < topNeed) {
            ws.topPriv[tid].ensure(topNeed);
            std::fill_n(ws.topPriv[tid].data, ws.topPriv[tid].cap, 0.0);
        }

        int barPhase = 0;
        size_t dynIdx = 0;
        double* __restrict w = ws.wPriv[tid].data;
        double* __restrict uBuf = ws.uPriv[tid].data;
        double* __restrict topBuf = useTopBuf ? ws.topPriv[tid].data : nullptr;
        double* __restrict sendBuf = useSendBuf ? ws.sendBuf.data : nullptr;

        // Steps 0 + 1 + 2: Fused gather + sequential scale + permute
        {
            const int chunk = (n + numT - 1) / numT;
            const int pBeg = std::min(n, tid * chunk);
            const int pEnd = std::min(n, (tid + 1) * chunk);
            if (!pScale) {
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
        if (!sp.threadSubtrees.empty()) {
            const auto& myTrees = sp.threadSubtrees[tid];
            int myDirtyLo = sp.nTopCols, myDirtyHi = -1;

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
                            if (sp.nTopCols == 0 || rowIds[lda - 1] < colHi) {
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
                        if (sp.nTopCols == 0 || rowIds[lda - 1] < colHi) {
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
                const int nTop = sp.nTopCols;
                const int chunk = (nTop + numT - 1) / numT;
                const int tcBeg = std::min(nTop, tid * chunk);
                const int tcEnd = std::min(nTop, (tid + 1) * chunk);

                // Cache-blocked sequential reduction (256 doubles = 2 KB L1-hot tile):
                // Eliminates T-way strided cache/TLB thrashing while preserving exact t=0..numT-1 deterministic order.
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
                            for (int k = 0; k < len; ++k) {
                                if (acc[k] != 0.0) yP[topToCol[tc0 + k]] -= acc[k];
                            }
                        }
                    }
                }
                ws.barrier.wait(barPhase);
            }
        }

        // Step 3b: Top Tree Forward Solve
        int dummyLo = 0, dummyHi = -1;
        for (const TopLevelGroup& grp : sp.fwdTopLevels) {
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

                        if (useSendBuf) ApplyPullSegments1(grp.smallTopIdx[0], sp, f, sendBuf, yP);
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

                        if (useSendBuf) ApplyPullSegments1(grp.smallTopIdx[idx], sp, f, sendBuf, yP);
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
                            if (sp.deterministic) {
                                K.l21GemvToBuf1(m, lda, panel, curX, sendBuf + grp.smallSendOff[idx]);
                            } else if (grp.smallNoConflict) {
                                K.l21GemvScatter1[0](m, lda, m, lda, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                            } else {
                                K.l21GemvScatter1[3](m, lda, m, lda, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                            }
                        }
                    }
                }
                ws.barrier.wait(barPhase);
            }

            if (!grp.bigNodes.empty()) {
                const size_t nBig = grp.bigNodes.size();
                // Phase A: Solve diagonal L22 TRSV of all independent bigNodes at this level IN PARALLEL (1 barrier total)
                for (size_t bi = (size_t)tid; bi < nBig; bi += (size_t)numT) {
                    const int j = grp.bigNodes[bi];
                    const int bj = f.supColStart[j];
                    const int m = f.supColStart[j + 1] - bj;
                    const int lda = f.supRowPtr[j + 1] - f.supRowPtr[j];
                    const double* panel = f.values + f.valPtr[j];
                    double* curX = yP + bj;

                    if (useSendBuf) ApplyPullSegments1(grp.bigTopIdx[bi], sp, f, sendBuf, yP);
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

                // Phase B: Cooperative balanced L21 scatter per bigNode (zero idle-thread ceiling bug, bit-exact deterministic)
                for (size_t bi = 0; bi < nBig; ++bi) {
                    const int j = grp.bigNodes[bi];
                    const int bj = f.supColStart[j];
                    const int m = f.supColStart[j + 1] - bj;
                    const int rowStart = f.supRowPtr[j];
                    const int lda = f.supRowPtr[j + 1] - rowStart;
                    if (lda > m) {
                        const int32_t* rowIds = f.supRowIds + rowStart;
                        const double* panel = f.values + f.valPtr[j];
                        double* curX = yP + bj;
                        int rBeg = 0, rEnd = 0;
                        SplitBlockRange(lda - m, 64, tid, numT, m, rBeg, rEnd);
                        if (rBeg < rEnd) {
                            K.l21GemvScatter1[0](m, lda, rBeg, rEnd, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                        }
                        ws.barrier.wait(barPhase);
                    }
                }
            }
        }

        // Step 4a: Top Tree Backward Solve
        for (const TopLevelGroup& grp : sp.bwdTopLevels) {
            const int nBig = (int)grp.bigNodes.size();
            if (nBig == 1) {
                const int j = grp.bigNodes[0];
                const int bj = f.supColStart[j];
                const int m = f.supColStart[j + 1] - bj;
                const int rowStart = f.supRowPtr[j];
                const int lda = f.supRowPtr[j + 1] - rowStart;
                const int32_t* rowIds = f.supRowIds + rowStart;
                const double* panel = f.values + f.valPtr[j];
                double* curX = yP + bj;

                if (lda > m) {
                    int rBeg = 0, rEnd = 0;
                    SplitBlockRange(lda - m, 32, tid, numT, m, rBeg, rEnd);
                    if (rBeg < rEnd) {
                        K.l21TransGatherGemv1(m, lda, rBeg, rEnd, panel, rowIds, yP, uBuf, w);
                    } else {
                        std::fill_n(w, (size_t)m, 0.0);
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
            } else if (nBig >= numT && grp.bwdBigBalanced) {
                // Enough balanced bigNodes to give each thread whole independent bigNodes (1 barrier total!)
                for (int bi = tid; bi < nBig; bi += numT) {
                    const int j = grp.bigNodes[bi];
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
            } else if (nBig >= 2 && grp.bwdUseTeams) {
                // Proportional bottleneck-balanced disjoint teams (precomputed in SymbolicPlan; 2 barriers total)
                const int myBi = grp.bwdTeamBi[tid];
                const int tBeg = grp.bwdTeamBeg[tid];
                const int lnumT = grp.bwdTeamSize[tid];
                const int ltid = tid - tBeg;
                const int j = grp.bigNodes[myBi];
                const int bj = f.supColStart[j];
                const int m = f.supColStart[j + 1] - bj;
                const int rowStart = f.supRowPtr[j];
                const int lda = f.supRowPtr[j + 1] - rowStart;
                const int32_t* rowIds = f.supRowIds + rowStart;
                const double* panel = f.values + f.valPtr[j];
                double* curX = yP + bj;

                if (lda > m) {
                    int rBeg = 0, rEnd = 0;
                    SplitBlockRange(lda - m, 32, ltid, lnumT, m, rBeg, rEnd);
                    if (rBeg < rEnd) {
                        K.l21TransGatherGemv1(m, lda, rBeg, rEnd, panel, rowIds, yP, uBuf, w);
                    } else {
                        std::fill_n(w, (size_t)m, 0.0);
                    }
                }
                ws.barrier.wait(barPhase);

                if (ltid == 0) {
                    if (lda > m) {
                        double* w0 = ws.wPriv[tBeg].data;
                        for (int t = tBeg + 1; t < tBeg + lnumT; ++t) {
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
                    }
                    if (m > 1) K.unitLowerTransTrsv1(m, panel, lda, curX);
                    for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                        std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                    }
                }
                ws.barrier.wait(barPhase);
            } else if (nBig >= 2) {
                // Heterogeneous sibling bigNodes: all numT threads cooperate on each L21^T (zero starvation),
                // then execute all nBig L22^T TRSV + swaps in parallel in a single phase!
                for (int bi = 0; bi < nBig; ++bi) {
                    const int j = grp.bigNodes[bi];
                    const int bj = f.supColStart[j];
                    const int m = f.supColStart[j + 1] - bj;
                    const int rowStart = f.supRowPtr[j];
                    const int lda = f.supRowPtr[j + 1] - rowStart;
                    if (lda > m) {
                        const int32_t* rowIds = f.supRowIds + rowStart;
                        const double* panel = f.values + f.valPtr[j];
                        double* curX = yP + bj;
                        int rBeg = 0, rEnd = 0;
                        SplitBlockRange(lda - m, 32, tid, numT, m, rBeg, rEnd);
                        if (rBeg < rEnd) {
                            K.l21TransGatherGemv1(m, lda, rBeg, rEnd, panel, rowIds, yP, uBuf, w);
                        } else {
                            std::fill_n(w, (size_t)m, 0.0);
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
                        }
                        ws.barrier.wait(barPhase);
                    }
                }
                for (int bi = tid; bi < nBig; bi += numT) {
                    const int j = grp.bigNodes[bi];
                    const int bj = f.supColStart[j];
                    const int m = f.supColStart[j + 1] - bj;
                    const int lda = f.supRowPtr[j + 1] - f.supRowPtr[j];
                    const double* panel = f.values + f.valPtr[j];
                    double* curX = yP + bj;
                    if (m > 1) K.unitLowerTransTrsv1(m, panel, lda, curX);
                    for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                        std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                    }
                }
                ws.barrier.wait(barPhase);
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
        if (!sp.threadSubtrees.empty()) {
            const auto& myTrees = sp.threadSubtrees[tid];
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
        if (sp.identityOldToNew) {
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
    const SymbolicPlan& sp = *plan.sym;
    const int n = f.n;
    const int nOld = f.nOld;
    const int T = sp.effThreads;
    const bool hasScale = (f.hasScale != 0);

    ws.yP.ensure((size_t)n * nRhs);
    double* __restrict yP = ws.yP.data;

    const bool useTopBuf = (T > 1 && sp.nTopCols > 0 &&
                            (sp.deterministic || (size_t)sp.nTopCols * nRhs <= sp.topBufCapDoubles));
    const bool useSendBuf = (T > 1 && sp.deterministic && sp.totalSendRows > 0);
    if (useSendBuf) {
        ws.sendBuf.ensure((size_t)sp.totalSendRows * nRhs + 8);
    }

    if ((int)ws.wPriv.size() < T) ws.wPriv.resize(T);
    if ((int)ws.uPriv.size() < T) ws.uPriv.resize(T);
    if (useTopBuf) {
        if ((int)ws.topPriv.size() < T) ws.topPriv.resize(T);
        ws.dirtyLo.assign(T, sp.nTopCols);
        ws.dirtyHi.assign(T, -1);
    }

    const size_t wNeed = (size_t)sp.maxSupSize * (size_t)nRhs + 8;
    const size_t uNeed = (size_t)std::max(1, sp.maxRowsRest) * (size_t)nRhs + 8;
    const size_t topNeed = useTopBuf ? ((size_t)sp.nTopCols * (size_t)nRhs + 8) : 0;

    if (T == 1) {
        ws.wPriv[0].ensure(wNeed);
        ws.uPriv[0].ensure(uNeed);
    }

    const int32_t* __restrict inGather = sp.inGatherIdx.data();
    const double* __restrict pScale = (hasScale && !plan.permScale.empty()) ? plan.permScale.data() : nullptr;
    const int32_t* __restrict swapOff = plan.swapOff.data();
    const int32_t* __restrict p2x2Off = plan.p2x2Off.data();
    const int32_t* __restrict colToTop = sp.nTopCols > 0 ? sp.colToTop.data() : nullptr;
    const int32_t* __restrict topToCol = sp.nTopCols > 0 ? sp.topToCol.data() : nullptr;
    const PullSegment* __restrict pullSegs = sp.pullSegs.data();

    if (T == 1) {
        double* __restrict w = ws.wPriv[0].data;
        double* __restrict uBuf = ws.uPriv[0].data;
        int dummyLo = 0, dummyHi = -1;

        for (int p = 0; p < n; ++p) {
            const int iOld = inGather[p];
            double* dst = yP + (size_t)p * nRhs;
            if (!pScale) {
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
    const size_t nDynPhases = sp.fwdTopLevels.size() + sp.bwdTopLevels.size() + 2;
    ws.ensureDynCursors(nDynPhases);

    GetSpinPool().parallelRun(T, plan.cpuMap, [&](int tid, int numT) {
        // Per-thread NUMA-local first-touch allocation for private scratchpads (zero extra barriers)
        ws.wPriv[tid].ensure(wNeed);
        ws.uPriv[tid].ensure(uNeed);
        if (useTopBuf && ws.topPriv[tid].cap < topNeed) {
            ws.topPriv[tid].ensure(topNeed);
            std::fill_n(ws.topPriv[tid].data, ws.topPriv[tid].cap, 0.0);
        }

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
                if (!pScale) {
                    for (int c = 0; c < nRhs; ++c) dst[c] = rhsIn[(size_t)c * nOld + iOld];
                } else {
                    const double sc = pScale[p];
                    for (int c = 0; c < nRhs; ++c) dst[c] = rhsIn[(size_t)c * nOld + iOld] * sc;
                }
            }
        }
        ws.barrier.wait(barPhase);

        if (!sp.threadSubtrees.empty()) {
            const auto& myTrees = sp.threadSubtrees[tid];
            int myDirtyLo = sp.nTopCols, myDirtyHi = -1;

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
                        if (sp.nTopCols == 0 || rowIds[lda - 1] < colHi) {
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
                const int nTop = sp.nTopCols;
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
        for (const TopLevelGroup& grp : sp.fwdTopLevels) {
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
                            K.applyPullMulti(sp.topSupPullPtr[ti], sp.topSupPullPtr[ti + 1], nRhs, pullSegs, f.supRowIds, sendBuf, yP);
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
                            K.applyPullMulti(sp.topSupPullPtr[ti], sp.topSupPullPtr[ti + 1], nRhs, pullSegs, f.supRowIds, sendBuf, yP);
                        }
                        K.forwardDiagMulti(bj, m, lda, nRhs, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, w);
                        if (lda > m) {
                            if (sp.deterministic) {
                                K.l21GemmToBufMulti(m, lda, nRhs, panel, curX, sendBuf + (size_t)grp.smallSendOff[idx] * nRhs);
                            } else if (grp.smallNoConflict) {
                                K.l21GemmScatterMulti[0](m, lda, m, lda, nRhs, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                            } else {
                                K.l21GemmScatterMulti[3](m, lda, m, lda, nRhs, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                            }
                        }
                    }
                }
                ws.barrier.wait(barPhase);
            }

            if (!grp.bigNodes.empty()) {
                const size_t nBig = grp.bigNodes.size();
                // Parallel diagonal TRSM across all independent bigNodes at this level
                for (size_t bi = (size_t)tid; bi < nBig; bi += (size_t)numT) {
                    const int j = grp.bigNodes[bi];
                    const int bj = f.supColStart[j];
                    const int m = f.supColStart[j + 1] - bj;
                    const int lda = f.supRowPtr[j + 1] - f.supRowPtr[j];
                    const double* panel = f.values + f.valPtr[j];
                    double* curX = yP + (size_t)bj * nRhs;

                    if (useSendBuf) {
                        const int ti = grp.bigTopIdx[bi];
                        K.applyPullMulti(sp.topSupPullPtr[ti], sp.topSupPullPtr[ti + 1], nRhs, pullSegs, f.supRowIds, sendBuf, yP);
                    }
                    K.forwardDiagMulti(bj, m, lda, nRhs, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, w);
                }
                ws.barrier.wait(barPhase);

                for (size_t bi = 0; bi < nBig; ++bi) {
                    const int j = grp.bigNodes[bi];
                    const int bj = f.supColStart[j];
                    const int m = f.supColStart[j + 1] - bj;
                    const int rowStart = f.supRowPtr[j];
                    const int lda = f.supRowPtr[j + 1] - rowStart;
                    if (lda > m) {
                        const int32_t* rowIds = f.supRowIds + rowStart;
                        const double* panel = f.values + f.valPtr[j];
                        double* curX = yP + (size_t)bj * nRhs;
                        int rBeg = 0, rEnd = 0;
                        SplitBlockRange(lda - m, 16, tid, numT, m, rBeg, rEnd);
                        if (rBeg < rEnd) {
                            K.l21GemmScatterMulti[0](m, lda, rBeg, rEnd, nRhs, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                        }
                        ws.barrier.wait(barPhase);
                    }
                }
            }
        }

        for (const TopLevelGroup& grp : sp.bwdTopLevels) {
            const int nBig = (int)grp.bigNodes.size();
            if (nBig == 1) {
                const int j = grp.bigNodes[0];
                const int bj = f.supColStart[j];
                const int m = f.supColStart[j + 1] - bj;
                const int rowStart = f.supRowPtr[j];
                const int lda = f.supRowPtr[j + 1] - rowStart;
                const int32_t* rowIds = f.supRowIds + rowStart;
                const double* panel = f.values + f.valPtr[j];
                double* curX = yP + (size_t)bj * nRhs;

                if (lda > m) {
                    int rBeg = 0, rEnd = 0;
                    SplitBlockRange(lda - m, 16, tid, numT, m, rBeg, rEnd);
                    if (rBeg < rEnd) {
                        K.l21TransGatherGemmMulti(m, lda, rBeg, rEnd, nRhs, panel, rowIds, yP, uBuf, w);
                    } else {
                        std::fill_n(w, (size_t)m * (size_t)nRhs, 0.0);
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
            } else if (nBig >= numT && grp.bwdBigBalanced) {
                for (int bi = tid; bi < nBig; bi += numT) {
                    const int j = grp.bigNodes[bi];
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
            } else if (nBig >= 2 && grp.bwdUseTeams) {
                const int myBi = grp.bwdTeamBi[tid];
                const int tBeg = grp.bwdTeamBeg[tid];
                const int lnumT = grp.bwdTeamSize[tid];
                const int ltid = tid - tBeg;
                const int j = grp.bigNodes[myBi];
                const int bj = f.supColStart[j];
                const int m = f.supColStart[j + 1] - bj;
                const int rowStart = f.supRowPtr[j];
                const int lda = f.supRowPtr[j + 1] - rowStart;
                const int32_t* rowIds = f.supRowIds + rowStart;
                const double* panel = f.values + f.valPtr[j];
                double* curX = yP + (size_t)bj * nRhs;

                if (lda > m) {
                    int rBeg = 0, rEnd = 0;
                    SplitBlockRange(lda - m, 16, ltid, lnumT, m, rBeg, rEnd);
                    if (rBeg < rEnd) {
                        K.l21TransGatherGemmMulti(m, lda, rBeg, rEnd, nRhs, panel, rowIds, yP, uBuf, w);
                    } else {
                        std::fill_n(w, (size_t)m * (size_t)nRhs, 0.0);
                    }
                }
                ws.barrier.wait(barPhase);

                if (ltid == 0) {
                    if (lda > m) {
                        double* w0 = ws.wPriv[tBeg].data;
                        const size_t len = (size_t)m * nRhs;
                        for (int t = tBeg + 1; t < tBeg + lnumT; ++t) {
                            const double* wt = ws.wPriv[t].data;
                            for (size_t i = 0; i < len; ++i) w0[i] += wt[i];
                        }
                        K.backwardDiagMulti(bj, m, lda, nRhs, true, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, w0);
                    } else {
                        K.backwardDiagMulti(bj, m, lda, nRhs, false, f, panel, swapOff[j], swapOff[j + 1], p2x2Off[j], p2x2Off[j + 1], curX, nullptr);
                    }
                }
                ws.barrier.wait(barPhase);
            } else if (nBig >= 2) {
                for (int bi = 0; bi < nBig; ++bi) {
                    const int j = grp.bigNodes[bi];
                    const int bj = f.supColStart[j];
                    const int m = f.supColStart[j + 1] - bj;
                    const int rowStart = f.supRowPtr[j];
                    const int lda = f.supRowPtr[j + 1] - rowStart;
                    const int32_t* rowIds = f.supRowIds + rowStart;
                    const double* panel = f.values + f.valPtr[j];
                    double* curX = yP + (size_t)bj * nRhs;
                    if (lda > m) {
                        int rBeg = 0, rEnd = 0;
                        SplitBlockRange(lda - m, 16, tid, numT, m, rBeg, rEnd);
                        if (rBeg < rEnd) {
                            K.l21TransGatherGemmMulti(m, lda, rBeg, rEnd, nRhs, panel, rowIds, yP, uBuf, w);
                        } else {
                            std::fill_n(w, (size_t)m * (size_t)nRhs, 0.0);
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

        if (!sp.threadSubtrees.empty()) {
            const auto& myTrees = sp.threadSubtrees[tid];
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
        std::fill_n(solOut, (size_t)f.nOld * (size_t)nRhs, 0.0);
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
    const char* env = GetEnvWithFallback("NCS_LDL_BACKSOLVE_DETERMINISTIC", "NCS_EXTERNAL_LDL_DETERMINISTIC");
    if (!env || !*env) return false;
    if (env[0] == '0' && env[1] == '\0') return false;
    if ((env[0] == 'f' || env[0] == 'F') && (env[1] == '\0' || env[1] == 'a' || env[1] == 'A')) return false;
    if ((env[0] == 'o' || env[0] == 'O') && (env[1] == 'f' || env[1] == 'F')) return false;
    if ((env[0] == 'n' || env[0] == 'N') && (env[1] == '\0' || env[1] == 'o' || env[1] == 'O')) return false;
    return true;
}

} // namespace ncs_ext

#endif // NCS_EXT_SOLVE_PLAN_HPP
