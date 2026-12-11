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
    int colLo;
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

// v6.0 Single-RHS Barrier-Free Macro-Chain DAG for lower small-node top forest
struct TopMacroChainDag {
    int nChains = 0;
    std::vector<int32_t> chainPtr;       // nChains + 1
    std::vector<int32_t> chainNodes;     // supernode IDs, bottom-to-top within each chain
    std::vector<int32_t> chainTopIdx;    // matching topIdx in [0..nTopSup-1]
    std::vector<int32_t> chainSplitRow;  // first r in [m, lda) with rowIds[r] >= chainColHi (== lda if all internal)
    std::vector<int64_t> chainSendOff;   // offset into v6SendBuf (-1 if all rows internal to chain)
    std::vector<int32_t> chainParent;    // parent chain id or -1 if parent is in upperLevels / root
    std::vector<int32_t> chainInDegree;  // number of child chains
    std::vector<int32_t> childPtr;       // nChains + 1: child chains sorted by descending subtree work
    std::vector<int32_t> childIds;
    std::vector<int32_t> leafChains;     // inDegree == 0, sorted by descending subtree work
    std::vector<int32_t> rootChains;     // chainParent < 0, sorted by descending subtree work
};

// v6.0 Single-RHS Upper Level (runs on effTopThreads with row-partitioned multi-big & critical-path overlap)
struct UpperLevel1 {
    std::vector<int> smallNodes;
    std::vector<int32_t> smallTopIdx;
    std::vector<int64_t> smallSendOff;
    bool smallNoConflict = false;

    std::vector<int> bigNodes;
    std::vector<int32_t> bigTopIdx;

    // Forward multi-big (nBig >= 2): cache-line-aligned disjoint output row partitions (1 barrier total)
    bool fwdUseRowPart = false;
    std::vector<int32_t> fwdRowSliceBeg; // [tid * nBig + bi]
    std::vector<int32_t> fwdRowSliceEnd; // [tid * nBig + bi]

    // Forward single-big priority-split overlap (L21_above(c) overlapped with L22(p))
    bool fwdOverlapNext = false;
    int32_t fwdParentSplit = 0;

    // Backward multi-big scheduling (sized for effTopThreads)
    bool bwdBigBalanced = false;
    bool bwdUseDyn = false;
    bool bwdUseTeams = false;
    std::vector<int32_t> bwdTeamBi;
    std::vector<int32_t> bwdTeamBeg;
    std::vector<int32_t> bwdTeamSize;

    // Backward single-big double-buffered lookahead overlap (L22^T(p) overlapped with child L21^T_above(c))
    bool bwdLookaheadNext = false;
    int32_t bwdNextSplit = 0;
};

// Purely symbolic fingerprint: independent of numeric values, swaps, 2x2 pivots, or buffer reallocation.
// Guarantees 100% SymbolicPlan cache hit across repeated Factorize() calls on the same sparsity pattern.
struct SymbolicFingerprint {
    int32_t nOld = 0, n = 0, nSup = 0;
    int64_t nFacNz = 0;
    int numThreads = 0;
    int topThreadsOv = 0;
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
        fp.topThreadsOv = EnvTopThreadsOverride();
        fp.deterministic = det;
        fp.affinityMode = aff;
        fp.symHash = computeHash(f);
        return fp;
    }

    bool equals(const SymbolicFingerprint& o) const noexcept {
        return nOld == o.nOld && n == o.n && nSup == o.nSup && nFacNz == o.nFacNz &&
               numThreads == o.numThreads && topThreadsOv == o.topThreadsOv &&
               deterministic == o.deterministic && affinityMode == o.affinityMode &&
               symHash == o.symHash;
    }
};

struct SymbolicPlan {
    SymbolicFingerprint fp;
    int effThreads = 1;
    int effTopThreads = 1;
    bool deterministic = false;
    std::vector<int> cpuMap;
    size_t topBufCapDoubles = 131072;
    bool identityOldToNew = true;

    std::vector<int32_t> inGatherIdx;

    int maxSupSize = 1;
    int maxRowsRest = 0;

    std::vector<SubtreeRange> allSubtrees;
    std::vector<std::vector<SubtreeRange>> threadSubtrees;
    int nTopCols = 0;
    std::vector<int32_t> colToTop;
    std::vector<int32_t> topToCol;

    // Classic level-synchronous top schedule (retained intact for ExecuteBackSolveMulti)
    std::vector<TopLevelGroup> fwdTopLevels;
    std::vector<TopLevelGroup> bwdTopLevels;

    int64_t totalSendRows = 0;
    std::vector<int32_t> topSupPullPtr;
    std::vector<PullSegment> pullSegs;

    // v6.0 Single-RHS Dataflow Schedule (Barrier-Free Macro-Chain DAG + Overlapped Upper Levels)
    int64_t topWorkSum = 0;
    int nTopLevels = 0;
    TopMacroChainDag topDag;
    std::vector<UpperLevel1> fwdUpper1;
    std::vector<UpperLevel1> bwdUpper1;
    int64_t v6TotalSendRows = 0;
    std::vector<int32_t> v6PullPtr;
    std::vector<PullSegment> v6PullSegs;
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
    int topThreadsOv = 0;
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
        fp.topThreadsOv = EnvTopThreadsOverride();
        fp.deterministic = det;
        fp.affinityMode = aff;
        return fp;
    }

    bool matches(const NcsLdlFactorData& f, int th, bool det, int aff) const noexcept {
        if (facPtr != &f || memPtr != f._mem || memBytes != f._memBytes ||
            numThreads != th || topThreadsOv != EnvTopThreadsOverride() ||
            deterministic != det || affinityMode != aff) {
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
    int effTopThreads = 1;
    bool deterministic = false;
    std::vector<int> cpuMap;

    // Optional NUMA Owner-Computes bottom subtree placement (multi-NUMA hosts)
    std::vector<std::vector<SubtreeRange>> numaThreadSubtrees;

    // v6.1 Zero-fault recyclable numeric buffers:
    //   - swapOffBuf / p2x2OffBuf are skipped completely (0 bytes, 0.00 ms) when numSwapPairs==0 / num2x2==0
    //   - permScaleBuf is lazily materialized only for multi-step IR callers (0.00 ms on cold 1st BackSolve)
    bool hasSwaps = false;
    bool has2x2 = false;
    AlignedBuffer<int32_t> swapOffBuf;
    AlignedBuffer<int32_t> p2x2OffBuf;
    mutable AlignedBuffer<double> permScaleBuf;
    mutable std::atomic<int> permScaleState{0}; // 0=unbuilt, 1=building, 2=ready

    const int32_t* swapOffPtr() const noexcept { return hasSwaps ? swapOffBuf.data : nullptr; }
    const int32_t* p2x2OffPtr() const noexcept { return has2x2 ? p2x2OffBuf.data : nullptr; }

    // Thread-safe lazy permScale materialization for multi-iteration callers (e.g. iter_refine.hpp)
    const double* getOrBuildPermScale(const NcsLdlFactorData& f) const {
        if (f.hasScale == 0 || !f.rhsScale || !f.permInv || f.n <= 0) return nullptr;
        if (permScaleState.load(std::memory_order_acquire) == 2) return permScaleBuf.data;
        int expected = 0;
        if (permScaleState.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
            permScaleBuf.ensure((size_t)f.n);
            double* __restrict dst = permScaleBuf.data;
            if (effThreads > 1 && f.n >= 262144) {
                GetSpinPool().parallelRun(effThreads, cpuMap, [&](int tid, int numT) {
                    const int chunk = (f.n + numT - 1) / numT;
                    const int beg = std::min(f.n, tid * chunk);
                    const int end = std::min(f.n, (tid + 1) * chunk);
                    for (int p = beg; p < end; ++p) {
                        if (p + 24 < end) PrefetchReadT0(&f.rhsScale[f.permInv[p + 24]]);
                        dst[p] = f.rhsScale[f.permInv[p]];
                    }
                });
            } else {
                for (int p = 0; p < f.n; ++p) {
                    dst[p] = f.rhsScale[f.permInv[p]];
                }
            }
            permScaleState.store(2, std::memory_order_release);
            return dst;
        }
        while (permScaleState.load(std::memory_order_acquire) != 2) CpuSpinPause();
        return permScaleBuf.data;
    }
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

    // Detect identity oldToNew without allocating newToOld/inGatherIdx in the common identity case
    // (saves 334+ MB temporary allocation and cold-start page faults on large-n matrices).
    sp->identityOldToNew = (f.nOld == f.n);
    if (sp->identityOldToNew && f.nOld > 0) {
        if (sp->effThreads > 1 && f.nOld >= 262144) {
            std::atomic<int> notIdent{0};
            GetSpinPool().parallelRun(sp->effThreads, sp->cpuMap, [&](int tid, int numT) {
                const int chunk = (f.nOld + numT - 1) / numT;
                const int beg = std::min(f.nOld, tid * chunk);
                const int end = std::min(f.nOld, (tid + 1) * chunk);
                for (int iOld = beg; iOld < end; ++iOld) {
                    if (f.oldToNew[iOld] != iOld) {
                        notIdent.store(1, std::memory_order_relaxed);
                        break;
                    }
                }
            });
            sp->identityOldToNew = (notIdent.load(std::memory_order_relaxed) == 0);
        } else {
            for (int iOld = 0; iOld < f.nOld; ++iOld) {
                if (f.oldToNew[iOld] != iOld) {
                    sp->identityOldToNew = false;
                    break;
                }
            }
        }
    }

    if (!sp->identityOldToNew) {
        std::vector<int32_t> newToOld(f.n, 0);
        if (sp->effThreads > 1 && f.nOld >= 262144) {
            GetSpinPool().parallelRun(sp->effThreads, sp->cpuMap, [&](int tid, int numT) {
                const int chunk = (f.nOld + numT - 1) / numT;
                const int beg = std::min(f.nOld, tid * chunk);
                const int end = std::min(f.nOld, (tid + 1) * chunk);
                for (int iOld = beg; iOld < end; ++iOld) {
                    int iNew = f.oldToNew[iOld];
                    if (iNew >= 0) newToOld[iNew] = iOld;
                }
            });
        } else {
            for (int iOld = 0; iOld < f.nOld; ++iOld) {
                int iNew = f.oldToNew[iOld];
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
                rawSubtrees.push_back({subMin[j], j, f.supColStart[subMin[j]], f.supColStart[j + 1], subWork[j]});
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
        sp->allSubtrees = merged;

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

        // ====================================================================
        // v6.0 Single-RHS Dataflow Schedule:
        //   1. Elastic effTopThreads (asymmetric top vs. bottom thread budget)
        //   2. Barrier-Free Macro-Chain DAG for lower small-node top forest
        //   3. Row-Partitioned multi-big & Priority-Split / Lookahead single-big overlap
        // ====================================================================
        int64_t topWorkSum = 0;
        int nBigLvCount = 0;
        for (int j : topNodes) topWorkSum += nodeWork[j];
        for (const auto& g : sp->fwdTopLevels) {
            if (!g.bigNodes.empty()) nBigLvCount++;
        }
        sp->topWorkSum = topWorkSum;
        sp->nTopLevels = (int)sp->fwdTopLevels.size();
        const int Ttop = topo.recommendedTopThreads(T, topWorkSum, sp->nTopLevels, nBigLvCount);
        sp->effTopThreads = Ttop;

        std::vector<int32_t> supToTopAll(f.nSup, -1);
        for (int ti = 0; ti < nTopSup; ++ti) supToTopAll[topNodes[ti]] = ti;

        std::vector<uint8_t> isBigSup(f.nSup, 0);
        for (const auto& g : sp->fwdTopLevels) {
            for (int j : g.bigNodes) isBigSup[j] = 1;
        }
        for (const auto& g : sp->bwdTopLevels) {
            for (int j : g.bigNodes) isBigSup[j] = 1;
        }

        // Identify lower small-node forest (nodes with no bigNode ancestor-blocked descendants in topNodes)
        std::vector<uint8_t> hasBigDesc(f.nSup, 0);
        for (int l = 0; l <= maxFwdLv; ++l) {
            for (int j : tmpFwd[l]) {
                uint8_t bd = isBigSup[j];
                if (!bd) {
                    for (int ci = f.childrenPtr[j]; ci < f.childrenPtr[j + 1]; ++ci) {
                        int ch = f.childrenIds[ci];
                        if (!inBottom[ch] && hasBigDesc[ch]) {
                            bd = 1;
                            break;
                        }
                    }
                }
                hasBigDesc[j] = bd;
            }
        }

        std::vector<uint8_t> inDag(f.nSup, 0);
        int nDagNodes = 0;
        int64_t dagWorkSum = 0;
        if (postOrdered) {
            for (int j : topNodes) {
                if (!hasBigDesc[j]) {
                    inDag[j] = 1;
                    nDagNodes++;
                    dagWorkSum += nodeWork[j];
                }
            }
        }
        // Skip DAG runtime overhead on tiny top forests (e.g. boyd1/Spielman) where topWork is negligible
        if (nDagNodes < 8 || dagWorkSum < 32768) {
            std::fill_n(inDag.data(), inDag.size(), (uint8_t)0);
            nDagNodes = 0;
        }

        std::vector<int64_t> v6TopSendOff(nTopSup, -1);
        std::vector<int32_t> v6TopSendStartRow(nTopSup, 0);
        int64_t v6SendCursor = 0;

        // 2. Build Barrier-Free Macro-Chain DAG over inDag nodes
        if (nDagNodes > 0) {
            std::vector<int32_t> dagChildCnt(f.nSup, 0);
            for (int j : topNodes) {
                if (!inDag[j]) continue;
                int p = f.supParent[j];
                if (p < f.nSup && inDag[p]) dagChildCnt[p]++;
            }

            TopMacroChainDag& dag = sp->topDag;
            std::vector<int32_t> supToChain(f.nSup, -1);
            std::vector<int32_t> chainLastSup;
            dag.chainPtr.push_back(0);

            for (int j : topNodes) {
                if (!inDag[j]) continue;
                if (dagChildCnt[j] == 1) continue; // Interior of an existing single-child chain
                const int cid = (int)chainLastSup.size();
                int cur = j;
                while (true) {
                    supToChain[cur] = cid;
                    dag.chainNodes.push_back(cur);
                    dag.chainTopIdx.push_back(supToTopAll[cur]);
                    int p = f.supParent[cur];
                    if (p < f.nSup && inDag[p] && dagChildCnt[p] == 1) {
                        cur = p;
                    } else {
                        break;
                    }
                }
                chainLastSup.push_back(cur);
                dag.chainPtr.push_back((int32_t)dag.chainNodes.size());
            }
            dag.nChains = (int)chainLastSup.size();
            if (dag.nChains < 2) {
                // Single linear chain gets zero parallelism from WorkDeque/DAG; fold back into upperLevels
                dag = TopMacroChainDag{};
                std::fill_n(inDag.data(), inDag.size(), (uint8_t)0);
                nDagNodes = 0;
            }
        }
        if (nDagNodes > 0) {
            TopMacroChainDag& dag = sp->topDag;
            std::vector<int32_t> supToChain(f.nSup, -1);
            std::vector<int32_t> chainLastSup(dag.nChains, -1);
            for (int cid = 0; cid < dag.nChains; ++cid) {
                for (int pos = dag.chainPtr[cid]; pos < dag.chainPtr[cid + 1]; ++pos) {
                    supToChain[dag.chainNodes[pos]] = cid;
                }
                chainLastSup[cid] = dag.chainNodes[dag.chainPtr[cid + 1] - 1];
            }
            dag.chainParent.assign(dag.nChains, -1);
            dag.chainInDegree.assign(dag.nChains, 0);
            dag.chainSplitRow.resize(dag.chainNodes.size(), 0);
            dag.chainSendOff.assign(dag.chainNodes.size(), -1);

            std::vector<int64_t> chainSubWork(dag.nChains, 0);
            for (int cid = 0; cid < dag.nChains; ++cid) {
                const int lastSup = chainLastSup[cid];
                const int chainColHi = f.supColStart[lastSup + 1];
                int p = f.supParent[lastSup];
                int pCid = (p < f.nSup && inDag[p]) ? supToChain[p] : -1;
                dag.chainParent[cid] = pCid;
                if (pCid >= 0) dag.chainInDegree[pCid]++;

                int64_t cw = 0;
                for (int pos = dag.chainPtr[cid]; pos < dag.chainPtr[cid + 1]; ++pos) {
                    const int j = dag.chainNodes[pos];
                    const int ti = dag.chainTopIdx[pos];
                    const int bj = f.supColStart[j];
                    const int m = f.supColStart[j + 1] - bj;
                    const int rowStart = f.supRowPtr[j];
                    const int lda = f.supRowPtr[j + 1] - rowStart;
                    const int32_t* rowIds = f.supRowIds + rowStart;
                    cw += nodeWork[j];

                    int split = lda;
                    if (lda > m && rowIds[lda - 1] >= chainColHi) {
                        split = (int)(std::lower_bound(rowIds + m, rowIds + lda, chainColHi) - rowIds);
                    }
                    dag.chainSplitRow[pos] = split;
                    if (split < lda) {
                        dag.chainSendOff[pos] = v6SendCursor;
                        v6TopSendOff[ti] = v6SendCursor;
                        v6TopSendStartRow[ti] = split;
                        v6SendCursor += (lda - m);
                    }
                }
                chainSubWork[cid] += cw;
                if (pCid >= 0) chainSubWork[pCid] += chainSubWork[cid];
            }

            // Build child chain CSR sorted by descending subtree work (heaviest first for Backward DFS)
            dag.childPtr.assign(dag.nChains + 1, 0);
            for (int cid = 0; cid < dag.nChains; ++cid) {
                if (dag.chainParent[cid] >= 0) dag.childPtr[dag.chainParent[cid] + 1]++;
            }
            for (int cid = 0; cid < dag.nChains; ++cid) dag.childPtr[cid + 1] += dag.childPtr[cid];
            dag.childIds.resize(dag.childPtr[dag.nChains]);
            std::vector<int32_t> cPos = dag.childPtr;
            for (int cid = 0; cid < dag.nChains; ++cid) {
                if (dag.chainParent[cid] >= 0) dag.childIds[cPos[dag.chainParent[cid]]++] = cid;
            }
            auto cmpDescWork = [&](int32_t a, int32_t b) {
                if (chainSubWork[a] != chainSubWork[b]) return chainSubWork[a] > chainSubWork[b];
                return a < b;
            };
            for (int cid = 0; cid < dag.nChains; ++cid) {
                std::sort(dag.childIds.begin() + dag.childPtr[cid],
                          dag.childIds.begin() + dag.childPtr[cid + 1], cmpDescWork);
                if (dag.chainInDegree[cid] == 0) dag.leafChains.push_back(cid);
                if (dag.chainParent[cid] < 0) dag.rootChains.push_back(cid);
            }
            std::sort(dag.leafChains.begin(), dag.leafChains.end(), cmpDescWork);
            std::sort(dag.rootChains.begin(), dag.rootChains.end(), cmpDescWork);
        }

        // 3. Build v6.0 Upper Levels over upperNodes (!inDag[j])
        std::vector<int> upperNodes;
        upperNodes.reserve(nTopSup - nDagNodes);
        for (int j : topNodes) {
            if (!inDag[j]) upperNodes.push_back(j);
        }

        if (!upperNodes.empty()) {
            std::vector<int> uFwdLv(f.nSup, -1), uBwdLv(f.nSup, -1);
            int maxUFwd = 0, maxUBwd = 0;
            for (int j : upperNodes) {
                int lv = 0;
                for (int ci = f.childrenPtr[j]; ci < f.childrenPtr[j + 1]; ++ci) {
                    int ch = f.childrenIds[ci];
                    if (!inBottom[ch] && !inDag[ch]) lv = std::max(lv, uFwdLv[ch] + 1);
                }
                uFwdLv[j] = lv;
                maxUFwd = std::max(maxUFwd, lv);
            }
            for (int idx = (int)upperNodes.size() - 1; idx >= 0; --idx) {
                int j = upperNodes[idx];
                int p = f.supParent[j];
                int lv = (p == f.nSup || inBottom[p] || inDag[p]) ? 0 : (uBwdLv[p] + 1);
                uBwdLv[j] = lv;
                maxUBwd = std::max(maxUBwd, lv);
            }

            std::vector<std::vector<int>> uTmpFwd(maxUFwd + 1), uTmpBwd(maxUBwd + 1);
            for (int j : upperNodes) {
                uTmpFwd[uFwdLv[j]].push_back(j);
                uTmpBwd[uBwdLv[j]].push_back(j);
            }

            sp->fwdUpper1.resize(maxUFwd + 1);
            std::vector<int32_t> seenRowU(f.n, -1);
            std::vector<int64_t> topRowW(sp->nTopCols, 0);
            std::vector<int32_t> touchedTopCols;
            touchedTopCols.reserve(std::min(sp->nTopCols, 65536));

            for (int l = 0; l <= maxUFwd; ++l) {
                auto& grp = sp->fwdUpper1[l];
                for (int j : uTmpFwd[l]) {
                    if (isBigSup[j]) {
                        grp.bigNodes.push_back(j);
                        grp.bigTopIdx.push_back(supToTopAll[j]);
                    } else {
                        grp.smallNodes.push_back(j);
                        grp.smallTopIdx.push_back(supToTopAll[j]);
                    }
                }
                const size_t nSmall = grp.smallNodes.size();
                grp.smallSendOff.assign(nSmall, -1);
                if (nSmall >= 2) {
                    bool conflict = false;
                    for (int j : grp.smallNodes) {
                        const int m = f.supColStart[j + 1] - f.supColStart[j];
                        const int rs = f.supRowPtr[j], lda = f.supRowPtr[j + 1] - rs;
                        const int32_t* rids = f.supRowIds + rs;
                        for (int r = m; r < lda; ++r) {
                            if (seenRowU[rids[r]] == l) { conflict = true; break; }
                            seenRowU[rids[r]] = l;
                        }
                        if (conflict) break;
                    }
                    grp.smallNoConflict = !conflict;
                    // Use zero-atomic Send-Buffer Pull whenever deterministic OR write conflict exists
                    if (deterministic || !grp.smallNoConflict) {
                        for (size_t si = 0; si < nSmall; ++si) {
                            const int j = grp.smallNodes[si];
                            const int ti = grp.smallTopIdx[si];
                            const int m = f.supColStart[j + 1] - f.supColStart[j];
                            const int lda = f.supRowPtr[j + 1] - f.supRowPtr[j];
                            if (lda > m) {
                                grp.smallSendOff[si] = v6SendCursor;
                                v6TopSendOff[ti] = v6SendCursor;
                                v6TopSendStartRow[ti] = m;
                                v6SendCursor += (lda - m);
                            }
                        }
                    }
                }

                // Multi-bigNode (nBig >= 2) cache-line-aligned disjoint output row partition (1 barrier total)
                const int nBig = (int)grp.bigNodes.size();
                if (nBig >= 2 && Ttop >= 2 && sp->nTopCols > 0) {
                    touchedTopCols.clear();
                    int64_t levelWork = 0;
                    for (int bi = 0; bi < nBig; ++bi) {
                        const int j = grp.bigNodes[bi];
                        const int m = f.supColStart[j + 1] - f.supColStart[j];
                        const int rs = f.supRowPtr[j], lda = f.supRowPtr[j + 1] - rs;
                        const int32_t* rids = f.supRowIds + rs;
                        for (int r = m; r < lda; ++r) {
                            const int tc = sp->colToTop[rids[r]];
                            if (tc >= 0) {
                                if (topRowW[tc] == 0) touchedTopCols.push_back(tc);
                                topRowW[tc] += m;
                                levelWork += m;
                            }
                        }
                    }
                    if (levelWork > 0 && !touchedTopCols.empty()) {
                        std::sort(touchedTopCols.begin(), touchedTopCols.end());
                        std::vector<int32_t> cutRow(Ttop + 1, f.n);
                        cutRow[0] = 0;
                        int64_t runW = 0;
                        int nextT = 1;
                        for (int tc : touchedTopCols) {
                            runW += topRowW[tc];
                            topRowW[tc] = 0;
                            while (nextT < Ttop && runW * Ttop >= levelWork * nextT) {
                                int32_t rawR = sp->topToCol[tc] + 1;
                                int32_t alignedR = (rawR + 7) & ~7; // 64B cache-line aligned (8 doubles)
                                if (alignedR < cutRow[nextT - 1]) alignedR = cutRow[nextT - 1];
                                if (alignedR > f.n) alignedR = f.n;
                                cutRow[nextT++] = alignedR;
                            }
                        }
                        while (nextT < Ttop) { cutRow[nextT] = f.n; nextT++; }

                        grp.fwdRowSliceBeg.resize((size_t)Ttop * (size_t)nBig, 0);
                        grp.fwdRowSliceEnd.resize((size_t)Ttop * (size_t)nBig, 0);
                        int activeSlices = 0;
                        int64_t totalSliceRows = 0;
                        int maxLdaLv = 0;
                        std::vector<int64_t> sliceThreadW(Ttop, 0);
                        for (int bi = 0; bi < nBig; ++bi) {
                            const int j = grp.bigNodes[bi];
                            const int m = f.supColStart[j + 1] - f.supColStart[j];
                            const int rs = f.supRowPtr[j], lda = f.supRowPtr[j + 1] - rs;
                            if (lda > maxLdaLv) maxLdaLv = lda;
                            const int32_t* rids = f.supRowIds + rs;
                            int curR = m;
                            for (int t = 0; t < Ttop; ++t) {
                                int endR = (t == Ttop - 1)
                                    ? lda
                                    : (int)(std::lower_bound(rids + curR, rids + lda, cutRow[t + 1]) - rids);
                                grp.fwdRowSliceBeg[(size_t)t * nBig + bi] = curR;
                                grp.fwdRowSliceEnd[(size_t)t * nBig + bi] = endR;
                                if (endR > curR) {
                                    activeSlices++;
                                    const int len = endR - curR;
                                    totalSliceRows += len;
                                    sliceThreadW[t] += (int64_t)len * (int64_t)m;
                                }
                                curR = endR;
                            }
                        }
                        int64_t maxSliceTW = 0, sumSliceTW = 0;
                        for (int t = 0; t < Ttop; ++t) {
                            sumSliceTW += sliceThreadW[t];
                            if (sliceThreadW[t] > maxSliceTW) maxSliceTW = sliceThreadW[t];
                        }
                        // Stride-aware slice granularity guard: keep slices large enough for L1 col-outer kernel
                        // and prevent TLB/stream shattering on giant-lda panels while retaining 1-barrier
                        // row partitioning on wide multi-bigNode levels (e.g. nlpkkt120 at 32t).
                        const int64_t minAvgSlice = std::max<int64_t>(64, (int64_t)maxLdaLv / 128);
                        const int64_t maxImbPct = (nBig >= 8) ? 145 : 125;
                        const bool balancedSlices = (sumSliceTW > 0 && maxSliceTW * 100 <= (sumSliceTW / Ttop + 1) * maxImbPct);
                        if (activeSlices > 0 && totalSliceRows >= (int64_t)activeSlices * minAvgSlice && balancedSlices) {
                            grp.fwdUseRowPart = true;
                        } else {
                            grp.fwdRowSliceBeg.clear();
                            grp.fwdRowSliceEnd.clear();
                        }
                    } else {
                        for (int tc : touchedTopCols) topRowW[tc] = 0;
                    }
                }
            }

            // Detect Forward singleBig priority-split overlap (c -> parent p on next level)
            // v6.1: lowered mp>=8 (unlocks barrier-halving on cond-mat-2005) + exact critical-path cost guard
            // (eliminates tid==0 overload when rows_in_parent is large on 32t / giant 3D separators).
            if (Ttop >= 2) {
                for (int l = 0; l + 1 <= maxUFwd; ++l) {
                    auto& grp = sp->fwdUpper1[l];
                    const auto& nextGrp = sp->fwdUpper1[l + 1];
                    if (grp.bigNodes.size() == 1 && nextGrp.smallNodes.empty() && nextGrp.bigNodes.size() == 1) {
                        const int c = grp.bigNodes[0];
                        const int p = nextGrp.bigNodes[0];
                        if (f.supParent[c] == p) {
                            const int mc = f.supColStart[c + 1] - f.supColStart[c];
                            const int mp = f.supColStart[p + 1] - f.supColStart[p];
                            const int rs = f.supRowPtr[c], lda = f.supRowPtr[c + 1] - rs;
                            if (mp >= 12 && lda > mc) {
                                const int32_t* rids = f.supRowIds + rs;
                                const int pHi = f.supColStart[p + 1];
                                const int split = (int)(std::lower_bound(rids + mc, rids + lda, pHi) - rids);
                                const double wTotal = (double)(lda - mc) * (double)mc;
                                const double wIn = (double)(split - mc) * (double)mc;
                                const double wAbove = (double)(lda - split) * (double)mc;
                                const double wDiag = 0.5 * (double)mp * (double)mp;
                                const double critClassic = wTotal / (double)Ttop + wDiag;
                                const double critOverlap = std::max(wIn + wDiag, wAbove / (double)(Ttop - 1));
                                if (lda - split >= 96 * (Ttop - 1) &&
                                    wIn <= (wTotal / (double)Ttop) * 1.15 + 16384.0 &&
                                    critOverlap <= critClassic + 45000.0) {
                                    grp.fwdOverlapNext = true;
                                    grp.fwdParentSplit = split;
                                }
                            }
                        }
                    }
                }
            }

            // Build bwdUpper1 sized for Ttop
            sp->bwdUpper1.resize(maxUBwd + 1);
            for (int l = 0; l <= maxUBwd; ++l) {
                auto& grp = sp->bwdUpper1[l];
                for (int j : uTmpBwd[l]) {
                    if (isBigSup[j]) grp.bigNodes.push_back(j);
                    else grp.smallNodes.push_back(j);
                }
                const int nBig = (int)grp.bigNodes.size();
                if (nBig >= 2) {
                    std::vector<int64_t> bWork(nBig, 1);
                    int64_t sumW = 0, maxW = 0;
                    for (int bi = 0; bi < nBig; ++bi) {
                        const int j = grp.bigNodes[bi];
                        const int sz = f.supColStart[j + 1] - f.supColStart[j];
                        const int r = (f.supRowPtr[j + 1] - f.supRowPtr[j]) - sz;
                        int64_t w = std::max<int64_t>(1, (int64_t)r * sz + ((int64_t)sz * sz) / 2);
                        bWork[bi] = w;
                        sumW += w;
                        if (w > maxW) maxW = w;
                    }
                    grp.bwdBigBalanced = (maxW * 4 * (int64_t)nBig <= sumW * 5);
                    if (nBig >= Ttop && !grp.bwdBigBalanced &&
                        maxW * 2 * (int64_t)Ttop <= sumW * 3) {
                        // Sort bigNodes descending by work for 1-barrier deterministic dynamic dispatch
                        std::vector<int> ord(nBig);
                        for (int bi = 0; bi < nBig; ++bi) ord[bi] = bi;
                        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                            if (bWork[a] != bWork[b]) return bWork[a] > bWork[b];
                            return a < b;
                        });
                        std::vector<int> sortedBig(nBig);
                        for (int bi = 0; bi < nBig; ++bi) sortedBig[bi] = grp.bigNodes[ord[bi]];
                        grp.bigNodes.swap(sortedBig);
                        grp.bwdUseDyn = true;
                    } else if (nBig < Ttop) {
                        std::vector<int> tSz(nBig, 1);
                        int remT = Ttop - nBig;
                        while (remT > 0) {
                            int bestBi = 0;
                            double bestLoad = (double)bWork[0] / (double)tSz[0];
                            for (int bi = 1; bi < nBig; ++bi) {
                                double load = (double)bWork[bi] / (double)tSz[bi];
                                if (load > bestLoad) { bestLoad = load; bestBi = bi; }
                            }
                            tSz[bestBi]++;
                            remT--;
                        }
                        double maxPerT = 0.0;
                        for (int bi = 0; bi < nBig; ++bi) {
                            double load = (double)bWork[bi] / (double)tSz[bi];
                            if (load > maxPerT) maxPerT = load;
                        }
                        const double idealPerT = (double)sumW / (double)Ttop;
                        if (maxPerT <= 1.35 * idealPerT) {
                            grp.bwdUseTeams = true;
                            grp.bwdTeamBi.resize(Ttop);
                            grp.bwdTeamBeg.resize(Ttop);
                            grp.bwdTeamSize.resize(Ttop);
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

            // Detect Backward singleBig double-buffered lookahead overlap (L22^T(p) overlapped with child L21^T_above(c))
            // v6.1: lowered mp>=8 + exact critical-path cost guard matching forward overlap.
            if (Ttop >= 2) {
                for (int l = 0; l + 1 <= maxUBwd; ++l) {
                    auto& grp = sp->bwdUpper1[l];
                    const auto& nextGrp = sp->bwdUpper1[l + 1];
                    if (grp.bigNodes.size() == 1 && grp.smallNodes.empty() && nextGrp.bigNodes.size() == 1) {
                        const int p = grp.bigNodes[0];
                        const int c = nextGrp.bigNodes[0];
                        const int mp = f.supColStart[p + 1] - f.supColStart[p];
                        const int ldap = f.supRowPtr[p + 1] - f.supRowPtr[p];
                        if (f.supParent[c] == p && mp >= 12 && ldap > mp) {
                            const int mc = f.supColStart[c + 1] - f.supColStart[c];
                            const int rs = f.supRowPtr[c], ldac = f.supRowPtr[c + 1] - rs;
                            if (ldac > mc) {
                                const int32_t* rids = f.supRowIds + rs;
                                const int pHi = f.supColStart[p + 1];
                                const int split = (int)(std::lower_bound(rids + mc, rids + ldac, pHi) - rids);
                                const double wTotal = (double)(ldac - mc) * (double)mc;
                                const double wIn = (double)(split - mc) * (double)mc;
                                const double wAbove = (double)(ldac - split) * (double)mc;
                                const double wDiag = 0.5 * (double)mp * (double)mp;
                                const double critClassic = wTotal / (double)Ttop + wDiag;
                                const double critOverlap = std::max(wIn + wDiag, wAbove / (double)(Ttop - 1));
                                if (ldac - split >= 96 * (Ttop - 1) &&
                                    wIn <= (wTotal / (double)Ttop) * 1.15 + 16384.0 &&
                                    critOverlap <= critClassic + 45000.0) {
                                    grp.bwdLookaheadNext = true;
                                    grp.bwdNextSplit = split;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 4. Build unified v6PullPtr / v6PullSegs across all DAG & upper Send-Buffer writers
        sp->v6TotalSendRows = v6SendCursor;
        if (v6SendCursor > 0) {
            std::vector<int32_t> pullCounts(nTopSup, 0);
            for (int srcTi = 0; srcTi < nTopSup; ++srcTi) {
                if (v6TopSendOff[srcTi] < 0) continue;
                const int j = topNodes[srcTi];
                const int rowStart = f.supRowPtr[j];
                const int lda = f.supRowPtr[j + 1] - rowStart;
                const int32_t* rowIds = f.supRowIds + rowStart;
                int r = v6TopSendStartRow[srcTi];
                while (r < lda) {
                    const int dstSup = f.idSup[rowIds[r]];
                    const int dstHi = f.supColStart[dstSup + 1];
                    const int dstTi = supToTopAll[dstSup];
                    if (dstTi >= 0) pullCounts[dstTi]++;
                    ++r;
                    while (r < lda && rowIds[r] < dstHi) ++r;
                }
            }
            sp->v6PullPtr.assign(nTopSup + 1, 0);
            for (int ti = 0; ti < nTopSup; ++ti) {
                sp->v6PullPtr[ti + 1] = sp->v6PullPtr[ti] + pullCounts[ti];
            }
            sp->v6PullSegs.resize(sp->v6PullPtr[nTopSup]);
            std::vector<int32_t> wPos = sp->v6PullPtr;
            for (int srcTi = 0; srcTi < nTopSup; ++srcTi) {
                const int64_t baseSend = v6TopSendOff[srcTi];
                if (baseSend < 0) continue;
                const int j = topNodes[srcTi];
                const int m = f.supColStart[j + 1] - f.supColStart[j];
                const int rowStart = f.supRowPtr[j];
                const int lda = f.supRowPtr[j + 1] - rowStart;
                const int32_t* rowIds = f.supRowIds + rowStart;
                int r = v6TopSendStartRow[srcTi];
                while (r < lda) {
                    const int rStart = r;
                    const int dstSup = f.idSup[rowIds[r]];
                    const int dstHi = f.supColStart[dstSup + 1];
                    const int dstTi = supToTopAll[dstSup];
                    ++r;
                    while (r < lda && rowIds[r] < dstHi) ++r;
                    if (dstTi >= 0) {
                        sp->v6PullSegs[wPos[dstTi]++] = PullSegment{
                            baseSend + (rStart - m),
                            rowStart + rStart,
                            r - rStart
                        };
                    }
                }
            }
        }
    }

    return sp;
}

inline std::shared_ptr<FactorPlan> BuildNumericPlan(const NcsLdlFactorData& f,
                                                    std::shared_ptr<const SymbolicPlan> sym,
                                                    int reqThreads, bool deterministic, int affMode,
                                                    FactorPlan* recycleFrom = nullptr) {
    auto plan = std::make_shared<FactorPlan>();
    if (recycleFrom) {
        plan->swapOffBuf = std::move(recycleFrom->swapOffBuf);
        plan->p2x2OffBuf = std::move(recycleFrom->p2x2OffBuf);
        plan->permScaleBuf = std::move(recycleFrom->permScaleBuf);
    }
    plan->fp = NumericFingerprint::make(f, reqThreads, deterministic, affMode);
    plan->effThreads = sym->effThreads;
    plan->effTopThreads = sym->effTopThreads;
    plan->deterministic = sym->deterministic;
    const auto& topo = GetCpuTopology();
    if (plan->effThreads > 1) {
        const size_t facBytes = (f.nFacNz > 0) ? ((size_t)f.nFacNz * sizeof(double)) : 0;
        const int64_t l3Doubles = (int64_t)(topo.l3DomainBytes / sizeof(double));
        const int64_t bwThreshold = std::clamp<int64_t>(l3Doubles / 16, 200000LL, 327680LL);
        const int64_t avgTopLv = sym->topWorkSum / (int64_t)std::max(1, sym->nTopLevels);
        const bool localizeLatencyBound =
            (facBytes > 0 && facBytes < 256ULL * 1024ULL * 1024ULL &&
             sym->nTopLevels >= 32 && avgTopLv < bwThreshold);
        plan->cpuMap = topo.buildAdaptiveDomainAssignment(plan->effThreads, f.values, facBytes, localizeLatencyBound);

        // NUMA Owner-Computes bottom subtree placement on multi-NUMA hosts with pinned worker domains
        if (topo.numNumaNodes >= 2 && !sym->allSubtrees.empty() && f.values && f.valPtr) {
            std::vector<int> threadNuma(plan->effThreads, -1);
            std::vector<std::vector<int>> numaThreads(topo.numNumaNodes);
            int mappedNodes = 0;
            for (int t = 0; t < plan->effThreads; ++t) {
                int ni = (t < (int)plan->cpuMap.size()) ? topo.domainToNumaIdx(plan->cpuMap[t]) : -1;
                threadNuma[t] = ni;
                if (ni >= 0 && ni < topo.numNumaNodes) {
                    if (numaThreads[ni].empty()) mappedNodes++;
                    numaThreads[ni].push_back(t);
                }
            }
            if (mappedNodes >= 2) {
                const size_t nSt = sym->allSubtrees.size();
                std::vector<const void*> addrs(nSt);
                int64_t totalBotW = 0;
                for (size_t i = 0; i < nSt; ++i) {
                    int midSup = (sym->allSubtrees[i].supLo + sym->allSubtrees[i].supHi) / 2;
                    addrs[i] = static_cast<const void*>(f.values + f.valPtr[midSup]);
                    totalBotW += sym->allSubtrees[i].work;
                }
                std::vector<int> stNuma;
                if (topo.queryAddressesNumaNodes(addrs, stNuma)) {
                    std::vector<size_t> order(nSt);
                    for (size_t i = 0; i < nSt; ++i) order[i] = i;
                    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                        if (sym->allSubtrees[a].work != sym->allSubtrees[b].work)
                            return sym->allSubtrees[a].work > sym->allSubtrees[b].work;
                        return a < b;
                    });
                    const int64_t avgW = std::max<int64_t>(1, totalBotW / plan->effThreads);
                    const int64_t capW = (avgW * 5) / 4; // 1.25x load-balance guard
                    std::vector<int64_t> tLoad(plan->effThreads, 0);
                    plan->numaThreadSubtrees.resize(plan->effThreads);
                    for (size_t idx : order) {
                        const auto& st = sym->allSubtrees[idx];
                        const int ni = stNuma[idx];
                        int bestT = -1;
                        if (ni >= 0 && ni < topo.numNumaNodes && !numaThreads[ni].empty()) {
                            for (int t : numaThreads[ni]) {
                                if (bestT < 0 || tLoad[t] < tLoad[bestT]) bestT = t;
                            }
                            if (bestT >= 0 && tLoad[bestT] + st.work > capW) {
                                int globBest = 0;
                                for (int t = 1; t < plan->effThreads; ++t) {
                                    if (tLoad[t] < tLoad[globBest]) globBest = t;
                                }
                                if (tLoad[globBest] * 5 < tLoad[bestT] * 4) bestT = globBest;
                            }
                        }
                        if (bestT < 0) {
                            bestT = 0;
                            for (int t = 1; t < plan->effThreads; ++t) {
                                if (tLoad[t] < tLoad[bestT]) bestT = t;
                            }
                        }
                        plan->numaThreadSubtrees[bestT].push_back(st);
                        tLoad[bestT] += st.work;
                    }
                    for (int t = 0; t < plan->effThreads; ++t) {
                        std::sort(plan->numaThreadSubtrees[t].begin(), plan->numaThreadSubtrees[t].end(),
                                  [](const SubtreeRange& a, const SubtreeRange& b) { return a.supLo < b.supLo; });
                    }
                }
            }
        }
    } else {
        plan->cpuMap = sym->cpuMap;
    }
    plan->sym = std::move(sym);

    // v6.1 Zero-cost fast path: skip swapOff / p2x2Off allocation & prefix scans completely
    // when numSwapPairs == 0 / num2x2 == 0; parallelize prefix scans for large nSup otherwise.
    // permScale is never eagerly allocated here (direct prefetched f.rhsScale[f.permInv[p]]
    // eliminates 30-330 ms mmap page-fault storms on cold re-Factorize solves).
    const int nSup = f.nSup;
    if (f.numSwapPairs > 0 && f.numSwaps && nSup > 0) {
        plan->hasSwaps = true;
        plan->swapOffBuf.ensure((size_t)nSup + 1);
        int32_t* __restrict sw = plan->swapOffBuf.data;
        sw[0] = 0;
        if (plan->effThreads > 1 && nSup >= 131072) {
            const int nt = plan->effThreads;
            std::vector<int32_t> chunkSums((size_t)nt + 1, 0);
            GetSpinPool().parallelRun(nt, plan->cpuMap, [&](int tid, int numT) {
                const int ch = (nSup + numT - 1) / numT;
                const int beg = std::min(nSup, tid * ch);
                const int end = std::min(nSup, (tid + 1) * ch);
                int32_t acc = 0;
                for (int j = beg; j < end; ++j) acc += f.numSwaps[j];
                chunkSums[(size_t)tid + 1] = acc;
            });
            for (int t = 1; t <= nt; ++t) chunkSums[t] += chunkSums[t - 1];
            GetSpinPool().parallelRun(nt, plan->cpuMap, [&](int tid, int numT) {
                const int ch = (nSup + numT - 1) / numT;
                const int beg = std::min(nSup, tid * ch);
                const int end = std::min(nSup, (tid + 1) * ch);
                int32_t acc = chunkSums[tid];
                for (int j = beg; j < end; ++j) {
                    acc += f.numSwaps[j];
                    sw[j + 1] = acc;
                }
            });
        } else {
            int32_t acc = 0;
            for (int j = 0; j < nSup; ++j) {
                acc += f.numSwaps[j];
                sw[j + 1] = acc;
            }
        }
    }

    if (f.num2x2 > 0 && f.row2x2 && f.idSup && nSup > 0) {
        plan->has2x2 = true;
        plan->p2x2OffBuf.ensure((size_t)nSup + 1);
        int32_t* __restrict p2 = plan->p2x2OffBuf.data;
        if (plan->effThreads > 1 && nSup >= 131072) {
            const int nt = plan->effThreads;
            GetSpinPool().parallelRun(nt, plan->cpuMap, [&](int tid, int numT) {
                const int len = nSup + 1;
                const int ch = (len + numT - 1) / numT;
                const int beg = std::min(len, tid * ch);
                const int end = std::min(len, (tid + 1) * ch);
                std::fill_n(p2 + beg, (size_t)(end - beg), 0);
            });
            for (int k = 0; k < f.num2x2; ++k) {
                p2[f.idSup[f.row2x2[k]] + 1]++;
            }
            std::vector<int32_t> chunkSums((size_t)nt + 1, 0);
            GetSpinPool().parallelRun(nt, plan->cpuMap, [&](int tid, int numT) {
                const int ch = (nSup + numT - 1) / numT;
                const int beg = std::min(nSup, tid * ch);
                const int end = std::min(nSup, (tid + 1) * ch);
                int32_t acc = 0;
                for (int j = beg; j < end; ++j) acc += p2[j + 1];
                chunkSums[(size_t)tid + 1] = acc;
            });
            for (int t = 1; t <= nt; ++t) chunkSums[t] += chunkSums[t - 1];
            GetSpinPool().parallelRun(nt, plan->cpuMap, [&](int tid, int numT) {
                const int ch = (nSup + numT - 1) / numT;
                const int beg = std::min(nSup, tid * ch);
                const int end = std::min(nSup, (tid + 1) * ch);
                int32_t acc = chunkSums[tid];
                for (int j = beg; j < end; ++j) {
                    acc += p2[j + 1];
                    p2[j + 1] = acc;
                }
            });
        } else {
            std::fill_n(p2, (size_t)nSup + 1, 0);
            for (int k = 0; k < f.num2x2; ++k) {
                p2[f.idSup[f.row2x2[k]] + 1]++;
            }
            for (int j = 0; j < nSup; ++j) {
                p2[j + 1] += p2[j];
            }
        }
    }
    return plan;
}

inline std::shared_ptr<const FactorPlan> GetOrBuildPlan(const NcsLdlFactorData& f, int reqThreads, bool deterministic) {
    const int affMode = (int)GetAffinityPolicy();
    static std::mutex mtx;
    static std::vector<std::shared_ptr<FactorPlan>> planCache;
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
    std::shared_ptr<FactorPlan> deadRecycle;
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
        // Reclaim pre-faulted numeric buffers from a uniquely-owned stale FactorPlan of the same SymbolicPlan
        if (symHit) {
            for (size_t i = 0; i < planCache.size(); ++i) {
                if (planCache[i]->sym.get() == symHit.get() && planCache[i].use_count() == 1) {
                    deadRecycle = std::move(planCache[i]);
                    planCache.erase(planCache.begin() + (ptrdiff_t)i);
                    break;
                }
            }
        }
    }

    if (!symHit) {
        symHit = BuildSymbolicPlan(f, symFp, reqThreads, deterministic);
        std::lock_guard<std::mutex> lock(mtx);
        symCache.insert(symCache.begin(), symHit);
        if (symCache.size() > 8) symCache.pop_back();
    }

    auto built = BuildNumericPlan(f, std::move(symHit), reqThreads, deterministic, affMode, deadRecycle.get());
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
    AlignedBuffer<double> v6SendBuf;
    std::vector<AlignedBuffer<double>> wPriv;
    std::vector<AlignedBuffer<double>> wAlt;
    std::vector<AlignedBuffer<double>> uPriv;
    std::vector<AlignedBuffer<double>> topPriv;
    std::vector<int> dirtyLo;
    std::vector<int> dirtyHi;
    SpinBarrier barrier;
    SpinBarrier topBarrier;
    HybridGate topGate;
    std::unique_ptr<PaddedAtomicInt[]> dynCursors;
    size_t dynCap = 0;

    // v6.0 DAG runtime state
    std::unique_ptr<PaddedAtomicInt[]> dagPending;
    size_t dagPendingCap = 0;
    std::unique_ptr<WorkDeque[]> dagDeques;
    size_t dagDequesCap = 0;
    PaddedAtomicInt dagLeafCursor;
    PaddedAtomicInt dagRemChains;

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
    // v6.0 Subtree-Pipelined Permuted-Space IR scratchpads
    AlignedBuffer<double> refPermB;
    AlignedBuffer<double> refPermX;
    AlignedBuffer<double> refPermPrevX;
    AlignedBuffer<double> refPermR;
    std::vector<AlignedBuffer<double>> refTopSpMvAx;
    std::vector<AlignedBuffer<double>> refTopSpMvAbs;
    std::vector<int> refTopDirtyLo;
    std::vector<int> refTopDirtyHi;
    PaddedAtomicInt refIrNeedsNext;

    void ensureDynCursors(size_t n) {
        if (n > dynCap) {
            dynCursors = std::make_unique<PaddedAtomicInt[]>(n);
            dynCap = n;
        }
        for (size_t i = 0; i < n; ++i) {
            dynCursors[i].val.store(0, std::memory_order_relaxed);
        }
    }

    void ensureDagState(int nChains, int Ttop) {
        if ((size_t)nChains > dagPendingCap) {
            dagPending = std::make_unique<PaddedAtomicInt[]>((size_t)nChains);
            dagPendingCap = (size_t)nChains;
        }
        if ((size_t)Ttop > dagDequesCap) {
            dagDeques = std::make_unique<WorkDeque[]>((size_t)Ttop);
            dagDequesCap = (size_t)Ttop;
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

inline void ApplyV6PullSegments1(int ti, const SymbolicPlan& sp, const NcsLdlFactorData& f,
                                 const double* __restrict sendBuf, double* __restrict yP) noexcept {
    if (sp.v6PullPtr.empty() || ti < 0) return;
    const int pBeg = sp.v6PullPtr[ti];
    const int pEnd = sp.v6PullPtr[ti + 1];
    for (int p = pBeg; p < pEnd; ++p) {
        const PullSegment& seg = sp.v6PullSegs[p];
        const double* __restrict sPtr = sendBuf + seg.sendRowPos;
        const int32_t* __restrict rPtr = f.supRowIds + seg.rowPos;
        const int len = seg.len;
        for (int k = 0; k < len; ++k) {
            yP[rPtr[k]] -= sPtr[k];
        }
    }
}

// Reusable per-subtree Forward helper (used by both ExecuteBackSolve1 and Subtree-Pipelined IR)
inline void ExecuteSubtreeFwd1(const SubtreeRange& st, const NcsLdlFactorData& f, const SymbolicPlan& sp,
                               const int32_t* __restrict swapOff, const int32_t* __restrict p2x2Off,
                               const SimdKernels& K, bool useTopBuf,
                               const int32_t* __restrict colToTop, double* __restrict topBuf,
                               double* __restrict yP, double* __restrict w,
                               int& myDirtyLo, int& myDirtyHi) noexcept {
    const int colHi = st.colHi;
    for (int j = st.supLo; j <= st.supHi; ++j) {
        const int bj = f.supColStart[j];
        const int m = f.supColStart[j + 1] - bj;
        const int rowStart = f.supRowPtr[j];
        const int lda = f.supRowPtr[j + 1] - rowStart;
        const int32_t* rowIds = f.supRowIds + rowStart;
        const double* panel = f.values + f.valPtr[j];
        double* curX = yP + bj;

        if (m == 1 && (!p2x2Off || p2x2Off[j] == p2x2Off[j + 1])) {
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

        if (swapOff) {
            for (int s = swapOff[j]; s < swapOff[j + 1]; ++s) {
                std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
            }
        }
        std::memcpy(w, curX, (size_t)m * sizeof(double));
        if (m > 1) K.unitLowerTrsv1(m, panel, lda, w);
        for (int i = 0; i < m; ++i) curX[i] = f.diagInv[bj + i] * w[i];
        if (p2x2Off) {
            for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                const int j2 = f.row2x2[k] - bj;
                const double q = f.q2x2[k];
                curX[j2] += q * w[j2 + 1];
                curX[j2 + 1] += q * w[j2];
            }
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

// Reusable per-subtree Backward helper (used by both ExecuteBackSolve1 and Subtree-Pipelined IR)
inline void ExecuteSubtreeBwd1(const SubtreeRange& st, const NcsLdlFactorData& f,
                               const int32_t* __restrict swapOff, const int32_t* __restrict p2x2Off,
                               const SimdKernels& K,
                               double* __restrict yP, double* __restrict uBuf, double* __restrict w) noexcept {
    for (int j = st.supHi; j >= st.supLo; --j) {
        const int bj = f.supColStart[j];
        const int m = f.supColStart[j + 1] - bj;
        const int rowStart = f.supRowPtr[j];
        const int lda = f.supRowPtr[j + 1] - rowStart;
        const int32_t* rowIds = f.supRowIds + rowStart;
        const double* panel = f.values + f.valPtr[j];
        double* curX = yP + bj;

        if (m == 1 && (!p2x2Off || p2x2Off[j] == p2x2Off[j + 1])) {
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
            if (p2x2Off) {
                for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                    const int j2 = f.row2x2[k] - bj;
                    const double q = f.q2x2[k];
                    curX[j2] -= q * w[j2 + 1];
                    curX[j2 + 1] -= q * w[j2];
                }
            }
        }
        if (m > 1) K.unitLowerTransTrsv1(m, panel, lda, curX);
        if (swapOff) {
            for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
            }
        }
    }
}

inline size_t RequiredDynCursors1(const SymbolicPlan& sp) noexcept {
    return sp.fwdUpper1.size() + 2 * sp.bwdUpper1.size() + 4;
}

// Reset Top-Tree DAG & dynamic cursors cleanly across Ttop threads BEFORE the barrier preceding ExecuteTopTree1
inline void PrepareTopTree1Iter(const SymbolicPlan& sp, Workspace& ws, int tid, int Ttop) noexcept {
    if (tid >= Ttop) return;
    const size_t nDyn = RequiredDynCursors1(sp);
    for (size_t i = (size_t)tid; i < nDyn; i += (size_t)Ttop) {
        ws.dynCursors[i].val.store(0, std::memory_order_relaxed);
    }
    const int nChains = sp.topDag.nChains;
    if (nChains > 0) {
        const int chunk = (nChains + Ttop - 1) / Ttop;
        const int cBeg = std::min(nChains, tid * chunk);
        const int cEnd = std::min(nChains, (tid + 1) * chunk);
        for (int c = cBeg; c < cEnd; ++c) {
            ws.dagPending[c].val.store(sp.topDag.chainInDegree[c], std::memory_order_relaxed);
        }
        if (tid == 0) {
            ws.dagLeafCursor.val.store(0, std::memory_order_relaxed);
            ws.dagRemChains.val.store(nChains, std::memory_order_relaxed);
        }
    }
}

// v6.0 Asymmetric-Role Top-Tree Forward + Backward Engine (runs ONLY on tid < Ttop using ws.topBarrier)
inline void ExecuteTopTree1(int tid, int Ttop, int& topBarPhase,
                            const NcsLdlFactorData& f, const SymbolicPlan& sp,
                            const int32_t* __restrict swapOff, const int32_t* __restrict p2x2Off,
                            const SimdKernels& K,
                            double* __restrict yP, double* __restrict v6SendBuf,
                            Workspace& ws) noexcept {
    if (tid >= Ttop || sp.nTopCols <= 0) return;

    const bool useV6Send = (sp.v6TotalSendRows > 0 && v6SendBuf != nullptr);
    double* __restrict w = ws.wPriv[tid].data;
    double* __restrict uBuf = ws.uPriv[tid].data;
    int dummyLo = 0, dummyHi = -1;
    size_t dynIdx = 0;

    // ------------------------------------------------------------------------
    // Step 3b-1: Barrier-Free Event-Driven Macro-Chain Forward DAG
    // (Zero global level barriers, zero AtomicSubDouble, 100% deterministic!)
    // ------------------------------------------------------------------------
    const TopMacroChainDag& dag = sp.topDag;
    if (dag.nChains > 0) {
        const int nLeaves = (int)dag.leafChains.size();
        while (true) {
            const int li = ws.dagLeafCursor.val.fetch_add(1, std::memory_order_relaxed);
            if (li >= nLeaves) break;
            int cid = dag.leafChains[li];
            while (cid >= 0) {
                const int pBeg = dag.chainPtr[cid];
                const int pEnd = dag.chainPtr[cid + 1];
                for (int pos = pBeg; pos < pEnd; ++pos) {
                    const int j = dag.chainNodes[pos];
                    const int ti = dag.chainTopIdx[pos];
                    const int bj = f.supColStart[j];
                    const int m = f.supColStart[j + 1] - bj;
                    const int rowStart = f.supRowPtr[j];
                    const int lda = f.supRowPtr[j + 1] - rowStart;
                    const int32_t* rowIds = f.supRowIds + rowStart;
                    const double* panel = f.values + f.valPtr[j];
                    double* curX = yP + bj;

                    if (useV6Send) ApplyV6PullSegments1(ti, sp, f, v6SendBuf, yP);

                    const int split = dag.chainSplitRow[pos];
                    const int64_t sendOff = dag.chainSendOff[pos];

                    if (m == 1 && (!p2x2Off || p2x2Off[j] == p2x2Off[j + 1])) {
                        const double x0 = curX[0] * f.diagInv[bj];
                        curX[0] = x0;
                        if (lda > 1) {
                            if (sendOff < 0) {
                                if (x0 != 0.0) {
                                    for (int r = 1; r < lda; ++r) yP[rowIds[r]] -= panel[r] * x0;
                                }
                            } else {
                                double* __restrict dst = v6SendBuf + sendOff;
                                if (x0 != 0.0) {
                                    for (int r = 1; r < split; ++r) yP[rowIds[r]] -= panel[r] * x0;
                                    for (int r = split; r < lda; ++r) dst[r - 1] = panel[r] * x0;
                                } else {
                                    for (int r = split; r < lda; ++r) dst[r - 1] = 0.0;
                                }
                            }
                        }
                        continue;
                    }

                    if (swapOff) {
                        for (int s = swapOff[j]; s < swapOff[j + 1]; ++s) {
                            std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                        }
                    }
                    std::memcpy(w, curX, (size_t)m * sizeof(double));
                    if (m > 1) K.unitLowerTrsv1(m, panel, lda, w);
                    for (int i = 0; i < m; ++i) curX[i] = f.diagInv[bj + i] * w[i];
                    if (p2x2Off) {
                        for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                            const int j2 = f.row2x2[k] - bj;
                            const double q = f.q2x2[k];
                            curX[j2] += q * w[j2 + 1];
                            curX[j2 + 1] += q * w[j2];
                        }
                    }
                    if (lda > m) {
                        if (sendOff < 0) {
                            K.l21GemvScatter1[0](m, lda, m, lda, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                        } else {
                            double* __restrict dst = v6SendBuf + sendOff;
                            K.l21GemvToBuf1(m, lda, panel, curX, dst);
                            if (split > m) {
                                for (int r = m; r < split; ++r) yP[rowIds[r]] -= dst[r - m];
                            }
                        }
                    }
                }
                const int pCid = dag.chainParent[cid];
                if (pCid < 0) break;
                const int prev = ws.dagPending[pCid].val.fetch_sub(1, std::memory_order_acq_rel);
                if (prev == 1) {
                    cid = pCid; // Last child continues immediately (zero queue, L1/L2 hot!)
                } else {
                    break;
                }
            }
        }
        ws.topBarrier.wait(topBarPhase);
    }

    // ------------------------------------------------------------------------
    // Step 3b-2: Upper Forward Levels (Row-Partitioned Multi-Big + Priority-Split Overlap)
    // ------------------------------------------------------------------------
    auto solveFwdDiagNode = [&](int j, int ti) noexcept {
        const int bj = f.supColStart[j];
        const int m = f.supColStart[j + 1] - bj;
        const int lda = f.supRowPtr[j + 1] - f.supRowPtr[j];
        const double* panel = f.values + f.valPtr[j];
        double* curX = yP + bj;
        if (useV6Send) ApplyV6PullSegments1(ti, sp, f, v6SendBuf, yP);
        if (swapOff) {
            for (int s = swapOff[j]; s < swapOff[j + 1]; ++s) std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
        }
        std::memcpy(w, curX, (size_t)m * sizeof(double));
        if (m > 1) K.unitLowerTrsv1(m, panel, lda, w);
        for (int i = 0; i < m; ++i) curX[i] = f.diagInv[bj + i] * w[i];
        if (p2x2Off) {
            for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                const int j2 = f.row2x2[k] - bj;
                const double q = f.q2x2[k];
                curX[j2] += q * w[j2 + 1];
                curX[j2 + 1] += q * w[j2];
            }
        }
    };

    bool fwdL22Precomputed = false;
    const size_t nFwdU = sp.fwdUpper1.size();
    for (size_t lv = 0; lv < nFwdU; ++lv) {
        const UpperLevel1& grp = sp.fwdUpper1[lv];
        if (!grp.smallNodes.empty()) {
            const int nSmall = (int)grp.smallNodes.size();
            auto& cursor = ws.dynCursors[dynIdx++].val;
            if (nSmall == 1) {
                if (tid == 0) {
                    const int j = grp.smallNodes[0];
                    solveFwdDiagNode(j, grp.smallTopIdx[0]);
                    const int bj = f.supColStart[j], m = f.supColStart[j + 1] - bj;
                    const int rs = f.supRowPtr[j], lda = f.supRowPtr[j + 1] - rs;
                    if (lda > m) {
                        K.l21GemvScatter1[0](m, lda, m, lda, f.values + f.valPtr[j], yP + bj,
                                             f.supRowIds + rs, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                    }
                }
            } else {
                while (true) {
                    const int idx = cursor.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= nSmall) break;
                    const int j = grp.smallNodes[idx];
                    solveFwdDiagNode(j, grp.smallTopIdx[idx]);
                    const int bj = f.supColStart[j], m = f.supColStart[j + 1] - bj;
                    const int rs = f.supRowPtr[j], lda = f.supRowPtr[j + 1] - rs;
                    if (lda > m) {
                        if (grp.smallSendOff[idx] >= 0) {
                            K.l21GemvToBuf1(m, lda, f.values + f.valPtr[j], yP + bj,
                                            v6SendBuf + grp.smallSendOff[idx]);
                        } else {
                            K.l21GemvScatter1[0](m, lda, m, lda, f.values + f.valPtr[j], yP + bj,
                                                 f.supRowIds + rs, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                        }
                    }
                }
            }
            ws.topBarrier.wait(topBarPhase);
        }

        if (!grp.bigNodes.empty()) {
            const int nBig = (int)grp.bigNodes.size();
            if (!fwdL22Precomputed) {
                for (int bi = tid; bi < nBig; bi += Ttop) {
                    solveFwdDiagNode(grp.bigNodes[bi], grp.bigTopIdx[bi]);
                }
                ws.topBarrier.wait(topBarPhase);
            } else {
                fwdL22Precomputed = false;
            }

            if (nBig == 1 && grp.fwdOverlapNext) {
                // Priority-Split Overlap:
                // tid==0 scatters tiny rows_in_parent [m, split) and IMMEDIATELY solves parent L22 TRSV;
                // tid=1..Ttop-1 scatter 95%~99% rows_above_parent [split, lda) concurrently!
                const int c = grp.bigNodes[0];
                const int bj = f.supColStart[c], m = f.supColStart[c + 1] - bj;
                const int rs = f.supRowPtr[c], lda = f.supRowPtr[c + 1] - rs;
                const int32_t* rowIds = f.supRowIds + rs;
                const double* panel = f.values + f.valPtr[c];
                const double* curX = yP + bj;
                const int split = grp.fwdParentSplit;

                if (tid == 0) {
                    if (split > m) {
                        K.l21GemvScatter1[0](m, lda, m, split, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                    }
                    const auto& nextGrp = sp.fwdUpper1[lv + 1];
                    solveFwdDiagNode(nextGrp.bigNodes[0], nextGrp.bigTopIdx[0]);
                } else {
                    int rBeg = 0, rEnd = 0;
                    SplitBlockRange(lda - split, 64, tid - 1, Ttop - 1, split, rBeg, rEnd);
                    if (rBeg < rEnd) {
                        K.l21GemvScatter1[0](m, lda, rBeg, rEnd, panel, curX, rowIds, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                    }
                }
                ws.topBarrier.wait(topBarPhase);
                fwdL22Precomputed = true;
            } else if (nBig >= 2 && grp.fwdUseRowPart) {
                // Disjoint cache-line-aligned output row partition: ALL nBig nodes scatter in 1 barrier total!
                const size_t baseOff = (size_t)tid * (size_t)nBig;
                for (int bi = 0; bi < nBig; ++bi) {
                    const int rBeg = grp.fwdRowSliceBeg[baseOff + bi];
                    const int rEnd = grp.fwdRowSliceEnd[baseOff + bi];
                    if (rBeg < rEnd) {
                        const int j = grp.bigNodes[bi];
                        const int bj = f.supColStart[j], m = f.supColStart[j + 1] - bj;
                        const int rs = f.supRowPtr[j], lda = f.supRowPtr[j + 1] - rs;
                        K.l21GemvScatter1[0](m, lda, rBeg, rEnd, f.values + f.valPtr[j], yP + bj,
                                             f.supRowIds + rs, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                    }
                }
                ws.topBarrier.wait(topBarPhase);
            } else {
                for (int bi = 0; bi < nBig; ++bi) {
                    const int j = grp.bigNodes[bi];
                    const int bj = f.supColStart[j], m = f.supColStart[j + 1] - bj;
                    const int rs = f.supRowPtr[j], lda = f.supRowPtr[j + 1] - rs;
                    if (lda > m) {
                        int rBeg = 0, rEnd = 0;
                        SplitBlockRange(lda - m, 64, tid, Ttop, m, rBeg, rEnd);
                        if (rBeg < rEnd) {
                            K.l21GemvScatter1[0](m, lda, rBeg, rEnd, f.values + f.valPtr[j], yP + bj,
                                                 f.supRowIds + rs, yP, 0, nullptr, nullptr, dummyLo, dummyHi);
                        }
                        ws.topBarrier.wait(topBarPhase);
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Step 4a-1: Upper Backward Levels (Double-Buffered Lookahead Overlap on singleBig chains!)
    // ------------------------------------------------------------------------
    int wSlot = 0;
    bool bwdPrecomputed = false;
    auto getW = [&](int slot, int t) noexcept -> double* {
        return (slot == 0) ? ws.wPriv[t].data : ws.wAlt[t].data;
    };

    const size_t nBwdU = sp.bwdUpper1.size();
    for (size_t lv = 0; lv < nBwdU; ++lv) {
        const UpperLevel1& grp = sp.bwdUpper1[lv];
        const int nBig = (int)grp.bigNodes.size();
        if (nBig == 1) {
            const int j = grp.bigNodes[0];
            const int bj = f.supColStart[j], m = f.supColStart[j + 1] - bj;
            const int rs = f.supRowPtr[j], lda = f.supRowPtr[j + 1] - rs;
            const int32_t* rowIds = f.supRowIds + rs;
            const double* panel = f.values + f.valPtr[j];
            double* curX = yP + bj;

            if (lda > m) {
                if (!bwdPrecomputed) {
                    double* myW = getW(wSlot, tid);
                    int rBeg = 0, rEnd = 0;
                    SplitBlockRange(lda - m, 32, tid, Ttop, m, rBeg, rEnd);
                    if (rBeg < rEnd) {
                        K.l21TransGatherGemv1(m, lda, rBeg, rEnd, panel, rowIds, yP, uBuf, myW);
                    } else {
                        std::fill_n(myW, (size_t)m, 0.0);
                    }
                    ws.topBarrier.wait(topBarPhase);
                }

                if (grp.bwdLookaheadNext) {
                    const int nextSlot = wSlot ^ 1;
                    const int c = sp.bwdUpper1[lv + 1].bigNodes[0];
                    const int cBj = f.supColStart[c], cm = f.supColStart[c + 1] - cBj;
                    const int cRs = f.supRowPtr[c], cLda = f.supRowPtr[c + 1] - cRs;
                    const int32_t* cRowIds = f.supRowIds + cRs;
                    const double* cPanel = f.values + f.valPtr[c];
                    const int cSplit = grp.bwdNextSplit;

                    if (tid == 0) {
                        // 1. Reduce curW[0..Ttop-1], apply D^-1 & 2x2, solve L22^T(p) + swaps
                        double* w0 = getW(wSlot, 0);
                        for (int t = 1; t < Ttop; ++t) {
                            const double* wt = getW(wSlot, t);
                            for (int i = 0; i < m; ++i) w0[i] += wt[i];
                        }
                        for (int i = 0; i < m; ++i) curX[i] -= f.diagInv[bj + i] * w0[i];
                        if (p2x2Off) {
                            for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                                const int j2 = f.row2x2[k] - bj;
                                const double q = f.q2x2[k];
                                curX[j2] -= q * w0[j2 + 1];
                                curX[j2 + 1] -= q * w0[j2];
                            }
                        }
                        if (m > 1) K.unitLowerTransTrsv1(m, panel, lda, curX);
                        if (swapOff) {
                            for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                                std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                            }
                        }
                        // 2. Immediately compute tiny rows_in_parent [cm, cSplit) of child c from L1-hot yP[bj..bj+m)!
                        double* wNext0 = getW(nextSlot, 0);
                        if (cSplit > cm) {
                            K.l21TransGatherGemv1(cm, cLda, cm, cSplit, cPanel, cRowIds, yP, uBuf, wNext0);
                        } else {
                            std::fill_n(wNext0, (size_t)cm, 0.0);
                        }
                    } else {
                        // Concurrently compute 95%~99% rows_above_parent [cSplit, cLda) of child c!
                        double* wNextT = getW(nextSlot, tid);
                        int rBeg = 0, rEnd = 0;
                        SplitBlockRange(cLda - cSplit, 32, tid - 1, Ttop - 1, cSplit, rBeg, rEnd);
                        if (rBeg < rEnd) {
                            K.l21TransGatherGemv1(cm, cLda, rBeg, rEnd, cPanel, cRowIds, yP, uBuf, wNextT);
                        } else {
                            std::fill_n(wNextT, (size_t)cm, 0.0);
                        }
                    }
                    ws.topBarrier.wait(topBarPhase);
                    wSlot = nextSlot;
                    bwdPrecomputed = true;
                } else {
                    if (tid == 0) {
                        double* w0 = getW(wSlot, 0);
                        for (int t = 1; t < Ttop; ++t) {
                            const double* wt = getW(wSlot, t);
                            for (int i = 0; i < m; ++i) w0[i] += wt[i];
                        }
                        for (int i = 0; i < m; ++i) curX[i] -= f.diagInv[bj + i] * w0[i];
                        if (p2x2Off) {
                            for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                                const int j2 = f.row2x2[k] - bj;
                                const double q = f.q2x2[k];
                                curX[j2] -= q * w0[j2 + 1];
                                curX[j2 + 1] -= q * w0[j2];
                            }
                        }
                        if (m > 1) K.unitLowerTransTrsv1(m, panel, lda, curX);
                        if (swapOff) {
                            for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                                std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                            }
                        }
                    }
                    ws.topBarrier.wait(topBarPhase);
                    bwdPrecomputed = false;
                }
            } else {
                if (tid == 0) {
                    if (m > 1) K.unitLowerTransTrsv1(m, panel, lda, curX);
                    if (swapOff) {
                        for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                            std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                        }
                    }
                }
                ws.topBarrier.wait(topBarPhase);
                bwdPrecomputed = false;
            }
        } else if (nBig >= Ttop && grp.bwdBigBalanced) {
            bwdPrecomputed = false;
            for (int bi = tid; bi < nBig; bi += Ttop) {
                const int j = grp.bigNodes[bi];
                const int bj = f.supColStart[j], m = f.supColStart[j + 1] - bj;
                const int rs = f.supRowPtr[j], lda = f.supRowPtr[j + 1] - rs;
                const double* panel = f.values + f.valPtr[j];
                double* curX = yP + bj;
                if (lda > m) {
                    K.l21TransGatherGemv1(m, lda, m, lda, panel, f.supRowIds + rs, yP, uBuf, w);
                    for (int i = 0; i < m; ++i) curX[i] -= f.diagInv[bj + i] * w[i];
                    if (p2x2Off) {
                        for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                            const int j2 = f.row2x2[k] - bj;
                            const double q = f.q2x2[k];
                            curX[j2] -= q * w[j2 + 1];
                            curX[j2 + 1] -= q * w[j2];
                        }
                    }
                }
                if (m > 1) K.unitLowerTransTrsv1(m, panel, lda, curX);
                if (swapOff) {
                    for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                        std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                    }
                }
            }
            ws.topBarrier.wait(topBarPhase);
        } else if (nBig >= Ttop && grp.bwdUseDyn) {
            bwdPrecomputed = false;
            auto& bCursor = ws.dynCursors[dynIdx++].val;
            while (true) {
                const int bi = bCursor.fetch_add(1, std::memory_order_relaxed);
                if (bi >= nBig) break;
                const int j = grp.bigNodes[bi];
                const int bj = f.supColStart[j], m = f.supColStart[j + 1] - bj;
                const int rs = f.supRowPtr[j], lda = f.supRowPtr[j + 1] - rs;
                const double* panel = f.values + f.valPtr[j];
                double* curX = yP + bj;
                if (lda > m) {
                    K.l21TransGatherGemv1(m, lda, m, lda, panel, f.supRowIds + rs, yP, uBuf, w);
                    for (int i = 0; i < m; ++i) curX[i] -= f.diagInv[bj + i] * w[i];
                    if (p2x2Off) {
                        for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                            const int j2 = f.row2x2[k] - bj;
                            const double q = f.q2x2[k];
                            curX[j2] -= q * w[j2 + 1];
                            curX[j2 + 1] -= q * w[j2];
                        }
                    }
                }
                if (m > 1) K.unitLowerTransTrsv1(m, panel, lda, curX);
                if (swapOff) {
                    for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                        std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                    }
                }
            }
            ws.topBarrier.wait(topBarPhase);
        } else if (nBig >= 2 && grp.bwdUseTeams) {
            bwdPrecomputed = false;
            const int myBi = grp.bwdTeamBi[tid];
            const int tBeg = grp.bwdTeamBeg[tid];
            const int lnumT = grp.bwdTeamSize[tid];
            const int ltid = tid - tBeg;
            const int j = grp.bigNodes[myBi];
            const int bj = f.supColStart[j], m = f.supColStart[j + 1] - bj;
            const int rs = f.supRowPtr[j], lda = f.supRowPtr[j + 1] - rs;
            const double* panel = f.values + f.valPtr[j];
            double* curX = yP + bj;

            if (lda > m) {
                int rBeg = 0, rEnd = 0;
                SplitBlockRange(lda - m, 32, ltid, lnumT, m, rBeg, rEnd);
                if (rBeg < rEnd) {
                    K.l21TransGatherGemv1(m, lda, rBeg, rEnd, panel, f.supRowIds + rs, yP, uBuf, w);
                } else {
                    std::fill_n(w, (size_t)m, 0.0);
                }
            }
            ws.topBarrier.wait(topBarPhase);
            if (ltid == 0) {
                if (lda > m) {
                    double* w0 = ws.wPriv[tBeg].data;
                    for (int t = tBeg + 1; t < tBeg + lnumT; ++t) {
                        const double* wt = ws.wPriv[t].data;
                        for (int i = 0; i < m; ++i) w0[i] += wt[i];
                    }
                    for (int i = 0; i < m; ++i) curX[i] -= f.diagInv[bj + i] * w0[i];
                    if (p2x2Off) {
                        for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                            const int j2 = f.row2x2[k] - bj;
                            const double q = f.q2x2[k];
                            curX[j2] -= q * w0[j2 + 1];
                            curX[j2 + 1] -= q * w0[j2];
                        }
                    }
                }
                if (m > 1) K.unitLowerTransTrsv1(m, panel, lda, curX);
                if (swapOff) {
                    for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                        std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                    }
                }
            }
            ws.topBarrier.wait(topBarPhase);
        } else if (nBig >= 2) {
            bwdPrecomputed = false;
            for (int bi = 0; bi < nBig; ++bi) {
                const int j = grp.bigNodes[bi];
                const int bj = f.supColStart[j], m = f.supColStart[j + 1] - bj;
                const int rs = f.supRowPtr[j], lda = f.supRowPtr[j + 1] - rs;
                if (lda > m) {
                    const double* panel = f.values + f.valPtr[j];
                    double* curX = yP + bj;
                    int rBeg = 0, rEnd = 0;
                    SplitBlockRange(lda - m, 32, tid, Ttop, m, rBeg, rEnd);
                    if (rBeg < rEnd) {
                        K.l21TransGatherGemv1(m, lda, rBeg, rEnd, panel, f.supRowIds + rs, yP, uBuf, w);
                    } else {
                        std::fill_n(w, (size_t)m, 0.0);
                    }
                    ws.topBarrier.wait(topBarPhase);
                    if (tid == 0) {
                        double* w0 = ws.wPriv[0].data;
                        for (int t = 1; t < Ttop; ++t) {
                            const double* wt = ws.wPriv[t].data;
                            for (int i = 0; i < m; ++i) w0[i] += wt[i];
                        }
                        for (int i = 0; i < m; ++i) curX[i] -= f.diagInv[bj + i] * w0[i];
                        if (p2x2Off) {
                            for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                                const int j2 = f.row2x2[k] - bj;
                                const double q = f.q2x2[k];
                                curX[j2] -= q * w0[j2 + 1];
                                curX[j2 + 1] -= q * w0[j2];
                            }
                        }
                    }
                    ws.topBarrier.wait(topBarPhase);
                }
            }
            for (int bi = tid; bi < nBig; bi += Ttop) {
                const int j = grp.bigNodes[bi];
                const int bj = f.supColStart[j], m = f.supColStart[j + 1] - bj;
                const int lda = f.supRowPtr[j + 1] - f.supRowPtr[j];
                const double* panel = f.values + f.valPtr[j];
                double* curX = yP + bj;
                if (m > 1) K.unitLowerTransTrsv1(m, panel, lda, curX);
                if (swapOff) {
                    for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                        std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                    }
                }
            }
            ws.topBarrier.wait(topBarPhase);
        }

        if (!grp.smallNodes.empty()) {
            const int nSmall = (int)grp.smallNodes.size();
            auto& cursor = ws.dynCursors[dynIdx++].val;
            while (true) {
                const int idx = cursor.fetch_add(1, std::memory_order_relaxed);
                if (idx >= nSmall) break;
                const int j = grp.smallNodes[idx];
                const int bj = f.supColStart[j], m = f.supColStart[j + 1] - bj;
                const int rs = f.supRowPtr[j], lda = f.supRowPtr[j + 1] - rs;
                const double* panel = f.values + f.valPtr[j];
                double* curX = yP + bj;
                if (lda > m) {
                    K.l21TransGatherGemv1(m, lda, m, lda, panel, f.supRowIds + rs, yP, uBuf, w);
                    for (int i = 0; i < m; ++i) curX[i] -= f.diagInv[bj + i] * w[i];
                    if (p2x2Off) {
                        for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                            const int j2 = f.row2x2[k] - bj;
                            const double q = f.q2x2[k];
                            curX[j2] -= q * w[j2 + 1];
                            curX[j2 + 1] -= q * w[j2];
                        }
                    }
                }
                if (m > 1) K.unitLowerTransTrsv1(m, panel, lda, curX);
                if (swapOff) {
                    for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                        std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                    }
                }
            }
            ws.topBarrier.wait(topBarPhase);
        }
    }

    // ------------------------------------------------------------------------
    // Step 4a-2: Barrier-Free Work-Stealing Macro-Chain Backward DAG
    // (Zero global level barriers, read-only on finalized ancestors, 100% deterministic!)
    // ------------------------------------------------------------------------
    if (dag.nChains > 0) {
        WorkDeque& myDeque = ws.dagDeques[tid];
        myDeque.clear();
        const int nRoots = (int)dag.rootChains.size();
        // Push in reverse so LIFO popBack starts with heaviest rootChains[tid]
        int lastIdx = tid;
        while (lastIdx + Ttop < nRoots) lastIdx += Ttop;
        for (int r = lastIdx; r >= tid && r < nRoots; r -= Ttop) {
            myDeque.buf.push_back(dag.rootChains[r]);
        }
        myDeque.approxSize.store((int)myDeque.buf.size(), std::memory_order_relaxed);
        ws.topBarrier.wait(topBarPhase);

        while (true) {
            int32_t curCid = -1;
            if (!myDeque.popBack(curCid)) {
                bool stole = false;
                for (int s = 1; s < Ttop; ++s) {
                    if (ws.dagDeques[(tid + s) % Ttop].tryStealFront(curCid)) {
                        stole = true;
                        break;
                    }
                }
                if (!stole) {
                    if (ws.dagRemChains.val.load(std::memory_order_acquire) <= 0) break;
                    CpuSpinPause();
                    continue;
                }
            }

            while (curCid >= 0) {
                const int pBeg = dag.chainPtr[curCid];
                const int pEnd = dag.chainPtr[curCid + 1];
                for (int pos = pEnd - 1; pos >= pBeg; --pos) {
                    const int j = dag.chainNodes[pos];
                    const int bj = f.supColStart[j], m = f.supColStart[j + 1] - bj;
                    const int rs = f.supRowPtr[j], lda = f.supRowPtr[j + 1] - rs;
                    const int32_t* rowIds = f.supRowIds + rs;
                    const double* panel = f.values + f.valPtr[j];
                    double* curX = yP + bj;

                    if (m == 1 && (!p2x2Off || p2x2Off[j] == p2x2Off[j + 1])) {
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
                        if (p2x2Off) {
                            for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                                const int j2 = f.row2x2[k] - bj;
                                const double q = f.q2x2[k];
                                curX[j2] -= q * w[j2 + 1];
                                curX[j2 + 1] -= q * w[j2];
                            }
                        }
                    }
                    if (m > 1) K.unitLowerTransTrsv1(m, panel, lda, curX);
                    if (swapOff) {
                        for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                            std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                        }
                    }
                }

                const int cBeg = dag.childPtr[curCid];
                const int cEnd = dag.childPtr[curCid + 1];
                for (int k = cBeg + 1; k < cEnd; ++k) {
                    myDeque.pushBack(dag.childIds[k]);
                }
                const int32_t nextCid = (cBeg < cEnd) ? dag.childIds[cBeg] : -1;
                ws.dagRemChains.val.fetch_sub(1, std::memory_order_acq_rel);
                curCid = nextCid;
            }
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
    const int Ttop = std::clamp(sp.effTopThreads, 1, T);
    const bool hasScale = (f.hasScale != 0);

    ws.yP.ensure((size_t)n);
    double* __restrict yP = ws.yP.data;

    const auto& botSubtrees = !plan.numaThreadSubtrees.empty() ? plan.numaThreadSubtrees : sp.threadSubtrees;
    const bool hasBot = !botSubtrees.empty();
    const bool useTopBuf = (T > 1 && sp.nTopCols > 0 &&
                            (sp.deterministic || (size_t)sp.nTopCols <= sp.topBufCapDoubles));
    const bool fuseInPerm = (T > 1 && hasBot && (sp.nTopCols == 0 || useTopBuf));
    const bool useV6Send = (T > 1 && sp.v6TotalSendRows > 0);
    if (useV6Send) {
        ws.v6SendBuf.ensure((size_t)sp.v6TotalSendRows + 8);
    }

    if ((int)ws.wPriv.size() < T) ws.wPriv.resize(T);
    if ((int)ws.wAlt.size() < Ttop) ws.wAlt.resize(Ttop);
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

    const int32_t* __restrict inGather = sp.identityOldToNew ? f.permInv : sp.inGatherIdx.data();
    const int32_t* __restrict permInv = f.permInv;
    const double* __restrict rhsScale = (hasScale && f.rhsScale) ? f.rhsScale : nullptr;
    const int32_t* __restrict swapOff = plan.swapOffPtr();
    const int32_t* __restrict p2x2Off = plan.p2x2OffPtr();
    const int32_t* __restrict colToTop = sp.nTopCols > 0 ? sp.colToTop.data() : nullptr;
    const int32_t* __restrict topToCol = sp.nTopCols > 0 ? sp.topToCol.data() : nullptr;

    if (T == 1) {
        double* __restrict w = ws.wPriv[0].data;
        double* __restrict uBuf = ws.uPriv[0].data;
        int dummyLo = 0, dummyHi = -1;

        if (!rhsScale) {
            for (int p = 0; p < n; ++p) yP[p] = rhsIn[inGather[p]];
        } else if (sp.identityOldToNew) {
            for (int p = 0; p < n; ++p) {
                const int idx = permInv[p];
                yP[p] = rhsIn[idx] * rhsScale[idx];
            }
        } else {
            for (int p = 0; p < n; ++p) yP[p] = rhsIn[inGather[p]] * rhsScale[permInv[p]];
        }

        for (int j = 0; j < f.nSup; ++j) {
            const int bj = f.supColStart[j];
            const int m = f.supColStart[j + 1] - bj;
            const int rowStart = f.supRowPtr[j];
            const int lda = f.supRowPtr[j + 1] - rowStart;
            const int32_t* rowIds = f.supRowIds + rowStart;
            const double* panel = f.values + f.valPtr[j];
            double* curX = yP + bj;

            if (m == 1 && (!p2x2Off || p2x2Off[j] == p2x2Off[j + 1])) {
                const double x0 = curX[0] * f.diagInv[bj];
                curX[0] = x0;
                if (lda > 1 && x0 != 0.0) {
                    for (int r = 1; r < lda; ++r) yP[rowIds[r]] -= panel[r] * x0;
                }
                continue;
            }

            if (swapOff) {
                for (int s = swapOff[j]; s < swapOff[j + 1]; ++s) {
                    std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                }
            }
            std::memcpy(w, curX, (size_t)m * sizeof(double));
            if (m > 1) K.unitLowerTrsv1(m, panel, lda, w);
            for (int i = 0; i < m; ++i) curX[i] = f.diagInv[bj + i] * w[i];
            if (p2x2Off) {
                for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                    const int j2 = f.row2x2[k] - bj;
                    const double q = f.q2x2[k];
                    curX[j2] += q * w[j2 + 1];
                    curX[j2 + 1] += q * w[j2];
                }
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

            if (m == 1 && (!p2x2Off || p2x2Off[j] == p2x2Off[j + 1])) {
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
                if (p2x2Off) {
                    for (int k = p2x2Off[j]; k < p2x2Off[j + 1]; ++k) {
                        const int j2 = f.row2x2[k] - bj;
                        const double q = f.q2x2[k];
                        curX[j2] -= q * w[j2 + 1];
                        curX[j2 + 1] -= q * w[j2];
                    }
                }
            }
            if (m > 1) K.unitLowerTransTrsv1(m, panel, lda, curX);
            if (swapOff) {
                for (int s = swapOff[j + 1] - 1; s >= swapOff[j]; --s) {
                    std::swap(curX[f.swaps[2 * s]], curX[f.swaps[2 * s + 1]]);
                }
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
    ws.topBarrier.reset(Ttop);
    ws.topGate.resetArrived();
    const int initGateGen = ws.topGate.snapshotGen();
    ws.ensureDynCursors(RequiredDynCursors1(sp));
    if (sp.topDag.nChains > 0) {
        ws.ensureDagState(sp.topDag.nChains, Ttop);
    }

    GetSpinPool().parallelRun(T, plan.cpuMap, [&](int tid, int numT) {
        // Per-thread NUMA-local first-touch allocation for private scratchpads (zero extra barriers)
        ws.wPriv[tid].ensure(wNeed);
        if (tid < Ttop) ws.wAlt[tid].ensure(wNeed);
        ws.uPriv[tid].ensure(uNeed);
        if (useTopBuf && ws.topPriv[tid].cap < topNeed) {
            ws.topPriv[tid].ensure(topNeed);
            std::fill_n(ws.topPriv[tid].data, ws.topPriv[tid].cap, 0.0);
        }

        int barPhase = 0;
        int topBarPhase = 0;
        int gateGen = initGateGen;
        double* __restrict w = ws.wPriv[tid].data;
        double* __restrict uBuf = ws.uPriv[tid].data;
        double* __restrict topBuf = useTopBuf ? ws.topPriv[tid].data : nullptr;
        double* __restrict v6SendBuf = useV6Send ? ws.v6SendBuf.data : nullptr;

        // Prepare DAG/upper counters before the first global barrier (zero extra barriers!)
        PrepareTopTree1Iter(sp, ws, tid, Ttop);

        // Steps 0 + 1 + 2: Either fused per-subtree into Step 3a (0 barriers!) or classic fallback
        if (!fuseInPerm) {
            const int chunk = (n + numT - 1) / numT;
            const int pBeg = std::min(n, tid * chunk);
            const int pEnd = std::min(n, (tid + 1) * chunk);
            if (!rhsScale) {
                for (int p = pBeg; p < pEnd; ++p) {
                    if (p + 24 < pEnd) PrefetchReadT0(&rhsIn[inGather[p + 24]]);
                    yP[p] = rhsIn[inGather[p]];
                }
            } else if (sp.identityOldToNew) {
                for (int p = pBeg; p < pEnd; ++p) {
                    if (p + 24 < pEnd) {
                        const int pf = permInv[p + 24];
                        PrefetchReadT0(&rhsIn[pf]);
                        PrefetchReadT0(&rhsScale[pf]);
                    }
                    const int idx = permInv[p];
                    yP[p] = rhsIn[idx] * rhsScale[idx];
                }
            } else {
                for (int p = pBeg; p < pEnd; ++p) {
                    if (p + 24 < pEnd) {
                        PrefetchReadT0(&rhsIn[inGather[p + 24]]);
                        PrefetchReadT0(&rhsScale[permInv[p + 24]]);
                    }
                    yP[p] = rhsIn[inGather[p]] * rhsScale[permInv[p]];
                }
            }
            ws.barrier.wait(barPhase);
        }

        // Step 3a: Bottom Independent Subtrees (Forward) with fused L1-hot per-subtree input permute
        if (hasBot) {
            const auto& myTrees = botSubtrees[tid];
            int myDirtyLo = sp.nTopCols, myDirtyHi = -1;

            for (const SubtreeRange& st : myTrees) {
                if (fuseInPerm) {
                    if (!rhsScale) {
                        for (int p = st.colLo; p < st.colHi; ++p) {
                            if (p + 24 < st.colHi) PrefetchReadT0(&rhsIn[inGather[p + 24]]);
                            yP[p] = rhsIn[inGather[p]];
                        }
                    } else if (sp.identityOldToNew) {
                        for (int p = st.colLo; p < st.colHi; ++p) {
                            if (p + 24 < st.colHi) {
                                const int pf = permInv[p + 24];
                                PrefetchReadT0(&rhsIn[pf]);
                                PrefetchReadT0(&rhsScale[pf]);
                            }
                            const int idx = permInv[p];
                            yP[p] = rhsIn[idx] * rhsScale[idx];
                        }
                    } else {
                        for (int p = st.colLo; p < st.colHi; ++p) {
                            if (p + 24 < st.colHi) {
                                PrefetchReadT0(&rhsIn[inGather[p + 24]]);
                                PrefetchReadT0(&rhsScale[permInv[p + 24]]);
                            }
                            yP[p] = rhsIn[inGather[p]] * rhsScale[permInv[p]];
                        }
                    }
                }
                ExecuteSubtreeFwd1(st, f, sp, swapOff, p2x2Off, K, useTopBuf,
                                   colToTop, topBuf, yP, w, myDirtyLo, myDirtyHi);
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

                // Cache-blocked reduction + fused TopTree input permute/scale (halves DRAM traffic on yP[TopTree]!)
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
                        if (fuseInPerm) {
                            if (anyActive) {
                                if (!rhsScale) {
                                    for (int k = 0; k < len; ++k) {
                                        const int c = topToCol[tc0 + k];
                                        const double base = rhsIn[inGather[c]];
                                        yP[c] = (acc[k] != 0.0) ? (base - acc[k]) : base;
                                    }
                                } else if (sp.identityOldToNew) {
                                    for (int k = 0; k < len; ++k) {
                                        const int c = topToCol[tc0 + k];
                                        const int idx = permInv[c];
                                        const double base = rhsIn[idx] * rhsScale[idx];
                                        yP[c] = (acc[k] != 0.0) ? (base - acc[k]) : base;
                                    }
                                } else {
                                    for (int k = 0; k < len; ++k) {
                                        const int c = topToCol[tc0 + k];
                                        const double base = rhsIn[inGather[c]] * rhsScale[permInv[c]];
                                        yP[c] = (acc[k] != 0.0) ? (base - acc[k]) : base;
                                    }
                                }
                            } else {
                                if (!rhsScale) {
                                    for (int k = 0; k < len; ++k) {
                                        const int c = topToCol[tc0 + k];
                                        yP[c] = rhsIn[inGather[c]];
                                    }
                                } else if (sp.identityOldToNew) {
                                    for (int k = 0; k < len; ++k) {
                                        const int c = topToCol[tc0 + k];
                                        const int idx = permInv[c];
                                        yP[c] = rhsIn[idx] * rhsScale[idx];
                                    }
                                } else {
                                    for (int k = 0; k < len; ++k) {
                                        const int c = topToCol[tc0 + k];
                                        yP[c] = rhsIn[inGather[c]] * rhsScale[permInv[c]];
                                    }
                                }
                            }
                        } else if (anyActive) {
                            for (int k = 0; k < len; ++k) {
                                if (acc[k] != 0.0) yP[topToCol[tc0 + k]] -= acc[k];
                            }
                        }
                    }
                }
                ws.barrier.wait(barPhase);
            }
        }

        // Steps 3b + 4a: Asymmetric-Role Top-Tree Forward + Backward (ONLY tid < Ttop!)
        // When Ttop < T, excess tid >= Ttop threads park cleanly in HybridGate (0% CPU, max turbo boost)!
        if (sp.nTopCols > 0) {
            if (Ttop == numT) {
                ExecuteTopTree1(tid, Ttop, topBarPhase, f, sp, swapOff, p2x2Off, K, yP, v6SendBuf, ws);
                ws.barrier.wait(barPhase);
            } else if (tid < Ttop) {
                ExecuteTopTree1(tid, Ttop, topBarPhase, f, sp, swapOff, p2x2Off, K, yP, v6SendBuf, ws);
                ws.topGate.arriveAndOpen(Ttop, gateGen);
            } else {
                ws.topGate.waitParked(gateGen);
            }
        }

        // Step 4b: Bottom Independent Subtrees Backward Solve (ALL T threads!)
        if (hasBot) {
            const auto& myTrees = botSubtrees[tid];
            for (int ti = (int)myTrees.size() - 1; ti >= 0; --ti) {
                ExecuteSubtreeBwd1(myTrees[ti], f, swapOff, p2x2Off, K, yP, uBuf, w);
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

    const int32_t* __restrict inGather = sp.identityOldToNew ? f.permInv : sp.inGatherIdx.data();
    const int32_t* __restrict permInv = f.permInv;
    const double* __restrict rhsScale = (hasScale && f.rhsScale) ? f.rhsScale : nullptr;
    const int32_t* __restrict swapOff = plan.swapOffPtr();
    const int32_t* __restrict p2x2Off = plan.p2x2OffPtr();
    const int32_t* __restrict colToTop = sp.nTopCols > 0 ? sp.colToTop.data() : nullptr;
    const int32_t* __restrict topToCol = sp.nTopCols > 0 ? sp.topToCol.data() : nullptr;
    const PullSegment* __restrict pullSegs = sp.pullSegs.data();
    auto swBeg = [&](int j) noexcept -> int { return swapOff ? swapOff[j] : 0; };
    auto swEnd = [&](int j) noexcept -> int { return swapOff ? swapOff[j + 1] : 0; };
    auto p2Beg = [&](int j) noexcept -> int { return p2x2Off ? p2x2Off[j] : 0; };
    auto p2End = [&](int j) noexcept -> int { return p2x2Off ? p2x2Off[j + 1] : 0; };

    if (T == 1) {
        double* __restrict w = ws.wPriv[0].data;
        double* __restrict uBuf = ws.uPriv[0].data;
        int dummyLo = 0, dummyHi = -1;

        for (int p = 0; p < n; ++p) {
            const int iOld = inGather[p];
            double* dst = yP + (size_t)p * nRhs;
            if (!rhsScale) {
                for (int c = 0; c < nRhs; ++c) dst[c] = rhsIn[(size_t)c * nOld + iOld];
            } else {
                const double sc = rhsScale[permInv[p]];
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

            K.forwardDiagMulti(bj, m, lda, nRhs, f, panel, swBeg(j), swEnd(j), p2Beg(j), p2End(j), curX, w);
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
            K.backwardDiagMulti(bj, m, lda, nRhs, lda > m, f, panel, swBeg(j), swEnd(j), p2Beg(j), p2End(j), curX, w);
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
                if (!rhsScale) {
                    for (int c = 0; c < nRhs; ++c) dst[c] = rhsIn[(size_t)c * nOld + iOld];
                } else {
                    const double sc = rhsScale[permInv[p]];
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

                    K.forwardDiagMulti(bj, m, lda, nRhs, f, panel, swBeg(j), swEnd(j), p2Beg(j), p2End(j), curX, w);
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
                        K.forwardDiagMulti(bj, m, lda, nRhs, f, panel, swBeg(j), swEnd(j), p2Beg(j), p2End(j), curX, w);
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
                        K.forwardDiagMulti(bj, m, lda, nRhs, f, panel, swBeg(j), swEnd(j), p2Beg(j), p2End(j), curX, w);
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
                    K.forwardDiagMulti(bj, m, lda, nRhs, f, panel, swBeg(j), swEnd(j), p2Beg(j), p2End(j), curX, w);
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
                        K.backwardDiagMulti(bj, m, lda, nRhs, true, f, panel, swBeg(j), swEnd(j), p2Beg(j), p2End(j), curX, w0);
                    }
                    ws.barrier.wait(barPhase);
                } else {
                    if (tid == 0) {
                        K.backwardDiagMulti(bj, m, lda, nRhs, false, f, panel, swBeg(j), swEnd(j), p2Beg(j), p2End(j), curX, nullptr);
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
                    K.backwardDiagMulti(bj, m, lda, nRhs, lda > m, f, panel, swBeg(j), swEnd(j), p2Beg(j), p2End(j), curX, w);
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
                        K.backwardDiagMulti(bj, m, lda, nRhs, true, f, panel, swBeg(j), swEnd(j), p2Beg(j), p2End(j), curX, w0);
                    } else {
                        K.backwardDiagMulti(bj, m, lda, nRhs, false, f, panel, swBeg(j), swEnd(j), p2Beg(j), p2End(j), curX, nullptr);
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
                            K.backwardDiagMulti(bj, m, lda, nRhs, true, f, panel, swBeg(j), swEnd(j), p2Beg(j), p2End(j), curX, w0);
                        }
                        ws.barrier.wait(barPhase);
                    } else {
                        if (tid == 0) {
                            K.backwardDiagMulti(bj, m, lda, nRhs, false, f, panel, swBeg(j), swEnd(j), p2Beg(j), p2End(j), curX, nullptr);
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
                    K.backwardDiagMulti(bj, m, lda, nRhs, lda > m, f, panel, swBeg(j), swEnd(j), p2Beg(j), p2End(j), curX, w);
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
                    K.backwardDiagMulti(bj, m, lda, nRhs, lda > m, f, panel, swBeg(j), swEnd(j), p2Beg(j), p2End(j), curX, w);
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
