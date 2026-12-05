/* 参考程序 — 串行参考 BackSolve（正确性基准代码，非性能基准）。编译命令见 §3。
 * 求解核心（UpperSymmMatVec / Bucket2x2 / SwapOffsets / Seg / ForwardSolve /
 * BackwardSolve / CompactAndScale / ScatterPermutation / GatherUnscaleExpand /
 * SerialLdlBackSolve）与仓库单元测试的参考实现逐字一致；其后为验证主程序
 *（SelfCheck / RunCase / RunTiming / main）。 */

#include "NcsLdlFactorExport.h"
#include "NCSDirectSolverWrapper.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

using NCS::DIRECT::cDirectOptions;
using NCS::DIRECT::DataType;
using NCS::DIRECT::DirectSolverWrapper;
using NCS::DIRECT::Method;
using NCS::DIRECT::RetCode;
using NCS::DIRECT::SolverOP;
using NCS::DIRECT::DirectSolver_delete;
using NCS::DIRECT::DirectSolver_double;
using NCS::DIRECT::DirectSolver_ExportLdlFactor;
using NCS::DIRECT::DirectSolver_FreeLdlExport;
using NCS::DIRECT::DirectSolver_new;

// Computes b = A * x for a symmetric matrix given by its upper CSR.
void UpperSymmMatVec(int n, const std::vector<int>& ptr, const std::vector<int>& ids,
                     const std::vector<double>& vals, const double* x, double* b)
{
    for (int i = 0; i < n; ++i) {
        b[i] = 0.0;
    }
    for (int i = 0; i < n; ++i) {
        for (int k = ptr[i]; k < ptr[i + 1]; ++k) {
            const int j = ids[k];
            const double v = vals[k];
            if (j == i) {
                b[i] += v * x[i];
            } else {
                b[i] += v * x[j];
                b[j] += v * x[i];
            }
        }
    }
}

// 2x2 buckets per supernode: (local first row, q) pairs.
std::vector<std::vector<std::pair<int, double>>> Bucket2x2(const NcsLdlFactorData& f)
{
    std::vector<std::vector<std::pair<int, double>>> blocks(f.nSup);
    for (int k = 0; k < f.num2x2; ++k) {
        const int j = f.idSup[f.row2x2[k]];
        blocks[j].emplace_back(f.row2x2[k] - f.supColStart[j], f.q2x2[k]);
    }
    return blocks;
}

// Start of each supernode's swap-pair run inside the flattened swaps segment.
std::vector<int> SwapOffsets(const NcsLdlFactorData& f)
{
    std::vector<int> off(f.nSup + 1, 0);
    for (int j = 0; j < f.nSup; ++j) {
        off[j + 1] = off[j] + f.numSwaps[j];
    }
    return off;
}

// Column-major access into the permuted solve vector.
double& Seg(double* x, int n, int c, int i)
{
    return x[static_cast<size_t>(c) * n + i];
}

// Step 3: forward solve, supernodes in column order (unit-lower Trsm, D^-1 with 2x2
// corrections, L21 scatter).
void ForwardSolve(const NcsLdlFactorData& f, double* x, int nRhs)
{
    const auto blocks = Bucket2x2(f);
    const auto swapOff = SwapOffsets(f);
    int maxSupSize = 1;
    for (int j = 0; j < f.nSup; ++j) {
        maxSupSize = std::max(maxSupSize, f.supColStart[j + 1] - f.supColStart[j]);
    }
    std::vector<double> w(maxSupSize);

    for (int j = 0; j < f.nSup; ++j) {
        const int bj = f.supColStart[j];
        const int size = f.supColStart[j + 1] - bj;
        const int rowStart = f.supRowPtr[j];
        const int nRows = f.supRowPtr[j + 1] - rowStart;
        const int32_t* rowIds = f.supRowIds + rowStart;
        const double* vals = f.values + f.valPtr[j];

        // replay the recorded pivot swaps in order
        for (int i = 0; i < f.numSwaps[j]; ++i) {
            const int k1 = f.swaps[2 * (swapOff[j] + i)];
            const int k2 = f.swaps[2 * (swapOff[j] + i) + 1];
            for (int c = 0; c < nRhs; ++c) {
                std::swap(Seg(x, f.n, c, bj + k1), Seg(x, f.n, c, bj + k2));
            }
        }
        for (int c = 0; c < nRhs; ++c) {
            // w = L22^{-1} * seg (unit lower forward substitution)
            for (int i = 0; i < size; ++i) {
                w[i] = Seg(x, f.n, c, bj + i);
            }
            for (int col = 0; col < size; ++col) {
                for (int row = col + 1; row < size; ++row) {
                    w[row] -= vals[row + static_cast<size_t>(col) * nRows] * w[col];
                }
            }
            // seg = D^{-1} * w, with the 2x2 corrections adding the off-diagonal terms
            for (int i = 0; i < size; ++i) {
                Seg(x, f.n, c, bj + i) = f.diagInv[bj + i] * w[i];
            }
            for (const auto& [j2, q] : blocks[j]) {
                Seg(x, f.n, c, bj + j2) += q * w[j2 + 1];
                Seg(x, f.n, c, bj + j2 + 1) += q * w[j2];
            }
            // x[rows below] -= L21 * seg
            for (int r = size; r < nRows; ++r) {
                double t = 0.0;
                for (int col = 0; col < size; ++col) {
                    t += vals[r + static_cast<size_t>(col) * nRows] * Seg(x, f.n, c, bj + col);
                }
                Seg(x, f.n, c, rowIds[r]) -= t;
            }
        }
    }
}

// Step 4: backward solve, supernodes in reverse column order (L21^T gather, D^-1 with
// negated 2x2 corrections, transposed Trsm, reverse swap replay).
void BackwardSolve(const NcsLdlFactorData& f, double* x, int nRhs)
{
    const auto blocks = Bucket2x2(f);
    const auto swapOff = SwapOffsets(f);
    int maxSupSize = 1;
    for (int j = 0; j < f.nSup; ++j) {
        maxSupSize = std::max(maxSupSize, f.supColStart[j + 1] - f.supColStart[j]);
    }
    std::vector<double> w(maxSupSize);

    for (int j = f.nSup - 1; j >= 0; --j) {
        const int bj = f.supColStart[j];
        const int size = f.supColStart[j + 1] - bj;
        const int rowStart = f.supRowPtr[j];
        const int nRows = f.supRowPtr[j + 1] - rowStart;
        const int32_t* rowIds = f.supRowIds + rowStart;
        const double* vals = f.values + f.valPtr[j];

        for (int c = 0; c < nRhs; ++c) {
            if (nRows > size) {
                // w = L21^T * (x rows below)
                for (int col = 0; col < size; ++col) {
                    double t = 0.0;
                    for (int r = size; r < nRows; ++r) {
                        t += vals[r + static_cast<size_t>(col) * nRows] * Seg(x, f.n, c, rowIds[r]);
                    }
                    w[col] = t;
                }
                for (int i = 0; i < size; ++i) {
                    Seg(x, f.n, c, bj + i) -= f.diagInv[bj + i] * w[i];
                }
                for (const auto& [j2, q] : blocks[j]) {
                    Seg(x, f.n, c, bj + j2) -= q * w[j2 + 1];
                    Seg(x, f.n, c, bj + j2 + 1) -= q * w[j2];
                }
            }
            // solve L22^T * z = seg (unit upper: back substitution from the last column)
            for (int col = size - 1; col >= 0; --col) {
                for (int row = col + 1; row < size; ++row) {
                    Seg(x, f.n, c, bj + col) -= vals[row + static_cast<size_t>(col) * nRows] * Seg(x, f.n, c, bj + row);
                }
            }
        }

        // un-replay the swaps in reverse order
        for (int i = f.numSwaps[j] - 1; i >= 0; --i) {
            const int k1 = f.swaps[2 * (swapOff[j] + i)];
            const int k2 = f.swaps[2 * (swapOff[j] + i) + 1];
            for (int c = 0; c < nRhs; ++c) {
                std::swap(Seg(x, f.n, c, bj + k1), Seg(x, f.n, c, bj + k2));
            }
        }
    }
}

// Steps 0 + 1: compact to factor space, applying the row scaling.
void CompactAndScale(const NcsLdlFactorData& f, const double* b, int nRhs, std::vector<double>& y)
{
    const bool hasScale = f.hasScale != 0;
    y.assign(static_cast<size_t>(f.n) * nRhs, 0.0);
    for (int iOld = 0; iOld < f.nOld; ++iOld) {
        const int iNew = f.oldToNew[iOld];
        if (iNew < 0) {
            continue;  // structurally empty row; its rhs entry must be zero
        }
        for (int c = 0; c < nRhs; ++c) {
            const double v = b[static_cast<size_t>(c) * f.nOld + iOld];
            y[static_cast<size_t>(c) * f.n + iNew] = hasScale ? v * f.rhsScale[iNew] : v;
        }
    }
}

// Step 2: (Q b)[perm[j]] = b[j].
void ScatterPermutation(const NcsLdlFactorData& f, const std::vector<double>& y, int nRhs,
                         std::vector<double>& yP)
{
    yP.assign(static_cast<size_t>(f.n) * nRhs, 0.0);
    for (int c = 0; c < nRhs; ++c) {
        for (int j = 0; j < f.n; ++j) {
            yP[static_cast<size_t>(c) * f.n + f.perm[j]] = y[static_cast<size_t>(c) * f.n + j];
        }
    }
}

// Steps 5 + 6 + 7: permutation gather, unscale in factor space, expand to the original
// dimension (removed rows keep zero).
void GatherUnscaleExpand(const NcsLdlFactorData& f, const std::vector<double>& yP, int nRhs, double* x)
{
    const bool hasScale = f.hasScale != 0;
    std::vector<double> xFac(static_cast<size_t>(f.n) * nRhs);
    for (int c = 0; c < nRhs; ++c) {
        for (int j = 0; j < f.n; ++j) {
            xFac[static_cast<size_t>(c) * f.n + f.permInv[j]] = yP[static_cast<size_t>(c) * f.n + j];
        }
        if (hasScale) {
            for (int i = 0; i < f.n; ++i) {
                xFac[static_cast<size_t>(c) * f.n + i] *= f.rhsScale[i];
            }
        }
    }
    for (size_t i = 0; i < static_cast<size_t>(f.nOld) * nRhs; ++i) {
        x[i] = 0.0;
    }
    for (int iOld = 0; iOld < f.nOld; ++iOld) {
        const int iNew = f.oldToNew[iOld];
        if (iNew < 0) {
            continue;
        }
        for (int c = 0; c < nRhs; ++c) {
            x[static_cast<size_t>(c) * f.nOld + iOld] = xFac[static_cast<size_t>(c) * f.n + iNew];
        }
    }
}

/**
 * Serial reference BackSolve on an exported factor snapshot. Implements the documented
 * contract: compaction, row scaling, permutation scatter, forward solve (column order),
 * backward solve (reverse column order), permutation gather, unscaling, expansion.
 */
void SerialLdlBackSolve(const NcsLdlFactorData& f, const double* b, int nRhs, double* x)
{
    std::vector<double> y;
    CompactAndScale(f, b, nRhs, y);

    std::vector<double> yP;
    ScatterPermutation(f, y, nRhs, yP);

    ForwardSolve(f, yP.data(), nRhs);
    BackwardSolve(f, yP.data(), nRhs);

    GatherUnscaleExpand(f, yP, nRhs, x);
}

/**
 * Full comparison cycle on one matrix: factorize, export, solve with the serial reference
 * and with the native BackSolve on the same rhs, and require both to agree with each other
 * and with the exact solution.
 */

/* §2 快照自校验清单的代码化：拿到快照先跑一遍 */
static bool SelfCheck(const NcsLdlFactorData& f)
{
    if (f.magic != NCS_LDL_EXPORT_MAGIC || f.version != NCS_LDL_EXPORT_VERSION ||
        f.scalarType != NCS_LDL_SCALAR_REAL_DOUBLE) {
        return false;
    }
    if (f.supColStart[0] != 0 || f.supColStart[f.nSup] != f.n || f.valPtr[f.nSup] != f.nFacNz) {
        return false;
    }
    for (int j = 0; j < f.nSup; ++j) {
        const int size = f.supColStart[j + 1] - f.supColStart[j];
        const int nRows = f.supRowPtr[j + 1] - f.supRowPtr[j];
        if (f.valPtr[j + 1] - f.valPtr[j] != (long long)nRows * size) {
            return false;
        }
        for (int c = 0; c < size && f.supRowIds[f.supRowPtr[j] + c] != f.supColStart[j] + c; ++c) {
            return false;
        }
    }
    for (int i = 0; i < f.n; ++i) {
        if (f.permInv[f.perm[i]] != i) {
            return false;
        }
    }
    return true;
}

/* 对称矩阵上三角 CSR 乘向量：b = A·x（构造已知真解的 rhs） */
static int gFailures = 0;

/* 一个完整验证用例：分解、导出、自校验、双路求解、逐列判据（§6 正确性判据）。
 * solveAfterDestroy=true 时先销毁求解器再解，验证快照独立性（此时无原生参照）。 */
static void RunCase(const char* name, int n, const std::vector<int>& ptr, const std::vector<int>& ids,
                    const std::vector<double>& vals, int nrhs, const std::vector<double>& xTrue,
                    bool matchingOn, bool solveAfterDestroy)
{
    cDirectOptions opts{};
    opts.matType = NCS::MatType::REAL_SYMMETRIC_INDEFINITE;
    opts.method = Method::SUPERNODAL;
    opts.dataType = DataType::DOUBLE;
    opts.weightedMatching = matchingOn;    /* 匹配缩放在默认 SCOTCH 排序下即生效 */
    opts.maxIterRefineSteps = 0;           /* 关闭精化，与纯三角求解可比（§6） */

    DirectSolverWrapper* solver = DirectSolver_new(opts);
    if (solver == nullptr ||
        DirectSolver_double(SolverOP::Analyze, solver, n, ptr.data(), ids.data(), vals.data(), 0, nullptr) !=
            RetCode::SUCCESS ||
        DirectSolver_double(SolverOP::Factorize, solver, n, ptr.data(), ids.data(), vals.data(), 0, nullptr) !=
            RetCode::SUCCESS) {
        std::printf("%-28s FAIL (setup)\n", name);
        ++gFailures;
        DirectSolver_delete(solver);
        return;
    }
    NcsLdlFactorData* fac = nullptr;
    if (DirectSolver_ExportLdlFactor(solver, &fac) != RetCode::SUCCESS || !SelfCheck(*fac)) {
        std::printf("%-28s FAIL (export/self-check)\n", name);
        ++gFailures;
        DirectSolver_FreeLdlExport(fac);
        DirectSolver_delete(solver);
        return;
    }

    std::vector<double> b((size_t)n * nrhs);
    for (int c = 0; c < nrhs; ++c) {
        UpperSymmMatVec(n, ptr, ids, vals, xTrue.data() + (size_t)c * n, b.data() + (size_t)c * n);
    }

    /* 原生参照必须在销毁求解器之前取得 */
    std::vector<double> xRef;
    if (!solveAfterDestroy) {
        xRef = b;
        DirectSolver_double(SolverOP::BackSolve, solver, n, ptr.data(), ids.data(), vals.data(), nrhs,
                            xRef.data());
    }
    std::vector<double> xExt((size_t)n * nrhs);
    if (solveAfterDestroy) {
        DirectSolver_delete(solver);
    }
    SerialLdlBackSolve(*fac, b.data(), nrhs, xExt.data());
    if (!solveAfterDestroy) {
        DirectSolver_delete(solver);
    }

    /* 逐 rhs 列判据：|ext-ref|/(1+n·‖ref‖∞) <= 1e-12；|ext-true|/(1+n·‖true‖∞) <= 1e-9 */
    double worstRef = 0.0, worstTrue = 0.0;
    for (int c = 0; c < nrhs; ++c) {
        double refNorm = 0.0, trueNorm = 0.0;
        for (int i = 0; i < n; ++i) {
            refNorm = std::max(refNorm, solveAfterDestroy ? 0.0
                       : std::abs(xRef[(size_t)c * n + i]));
            trueNorm = std::max(trueNorm, std::abs(xTrue[(size_t)c * n + i]));
        }
        for (int i = 0; i < n; ++i) {
            if (!solveAfterDestroy) {
                worstRef = std::max(worstRef, std::abs(xExt[(size_t)c * n + i] - xRef[(size_t)c * n + i]) /
                                                    (1.0 + (double)n * refNorm));
            }
            worstTrue = std::max(worstTrue, std::abs(xExt[(size_t)c * n + i] - xTrue[(size_t)c * n + i]) /
                                                (1.0 + (double)n * trueNorm));
        }
    }
    const bool ok = (solveAfterDestroy || worstRef <= 1e-12) && worstTrue <= 1e-9;
    if (!ok) {
        ++gFailures;
    }
    std::printf("%-28s %s  |x-true|/scale=%.3e%s\n", name, ok ? "PASS" : "FAIL", worstTrue,
                solveAfterDestroy ? "  (solver destroyed first)"
                                  : ("  |x-ref|/scale=" + std::to_string(worstRef)).c_str());
    DirectSolver_FreeLdlExport(fac);
}

/* §6 计时协议的参考实现：预热 1 次 + N 轮，报告中位与最优（毫秒） */
static void RunTiming(const NcsLdlFactorData& fac, DirectSolverWrapper* solver, int n,
                      const std::vector<int>& ptr, const std::vector<int>& ids,
                      const std::vector<double>& vals, int nrhs, const std::vector<double>& b)
{
    constexpr int kRounds = 10;
    std::vector<double> x((size_t)n * nrhs);
    std::vector<double> extMs(kRounds), refMs(kRounds);

    SerialLdlBackSolve(fac, b.data(), nrhs, x.data());            /* 预热 */
    DirectSolver_double(SolverOP::BackSolve, solver, n, ptr.data(), ids.data(), vals.data(), nrhs,
                        x.data());
    for (int r = 0; r < kRounds; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        SerialLdlBackSolve(fac, b.data(), nrhs, x.data());
        auto t1 = std::chrono::steady_clock::now();
        DirectSolver_double(SolverOP::BackSolve, solver, n, ptr.data(), ids.data(), vals.data(), nrhs,
                            x.data());
        auto t2 = std::chrono::steady_clock::now();
        extMs[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        refMs[r] = std::chrono::duration<double, std::milli>(t2 - t1).count();
    }
    std::sort(extMs.begin(), extMs.end());
    std::sort(refMs.begin(), refMs.end());
    std::printf("timing n=%d nRhs=%d: ext median=%.3fms best=%.3fms | native median=%.3fms best=%.3fms\n",
                n, nrhs, extMs[kRounds / 2], extMs.front(), refMs[kRounds / 2], refMs.front());
}

int main()
{
    /* 3x3 不定矩阵：2x2 主元 + pivot swap（§6 必测输入类 1、2） */
    const std::vector<int> ptr3 = {0, 2, 4, 5};
    const std::vector<int> ids3 = {1, 2, 1, 2, 2};
    const std::vector<double> vals3 = {2, 4, 1, 4, 15};
    RunCase("indefinite3 (2x2+swaps)", 3, ptr3, ids3, vals3, 1, {1, -1, 2}, false, false);

    /* 匹配缩放：weightedMatching=true，默认 SCOTCH 排序（§6 必测输入类 3） */
    RunCase("indefinite3 matching", 3, ptr3, ids3, vals3, 1, {1, -1, 2}, true, false);

    /* 结构空行：行/列 3、4 全零，rhs 对应位置为 0（§6 必测输入类 4） */
    const std::vector<int> ptr5 = {0, 2, 4, 5, 5, 5};
    RunCase("singular rows (5x5)", 5, ptr5, ids3, vals3, 1, {1, -1, 2, 0, 0}, false, false);

    /* 多 RHS：nRhs=3（§6 必测输入类 5；全量验收另跑 nRhs=17） */
    RunCase("multi rhs x3", 3, ptr3, ids3, vals3, 3, {1, -1, 2, 0.5, 4, -3, 2, 2, 2}, false, false);

    /* 200 阶带状（半带宽 8，对角占优）：多 supernode（§6 必测输入类 6） */
    const int nB = 200;
    std::vector<int> ptrB(nB + 1);
    std::vector<int> idsB;
    std::vector<double> valsB;
    for (int i = 0; i < nB; ++i) {
        for (int j = i; j <= std::min(i + 8, nB - 1); ++j) {
            idsB.push_back(j);
            valsB.push_back(j == i ? 400.0 + i : 1.0 / (1.0 + j - i));
        }
        ptrB[i + 1] = (int)idsB.size();
    }
    std::vector<double> xTrueB(nB);
    for (int i = 0; i < nB; ++i) {
        xTrueB[i] = std::sin(0.37 * i) + 0.1 * i;
    }
    RunCase("banded200", nB, ptrB, idsB, valsB, 1, xTrueB, false, false);

    /* 计时（含原生对照）：分解与导出不进入计时 */
    {
        cDirectOptions opts{};
        opts.matType = NCS::MatType::REAL_SYMMETRIC_INDEFINITE;
        opts.method = Method::SUPERNODAL;
        opts.dataType = DataType::DOUBLE;
        opts.maxIterRefineSteps = 0;
        DirectSolverWrapper* solver = DirectSolver_new(opts);
        DirectSolver_double(SolverOP::Analyze, solver, nB, ptrB.data(), idsB.data(), valsB.data(), 0, nullptr);
        DirectSolver_double(SolverOP::Factorize, solver, nB, ptrB.data(), idsB.data(), valsB.data(), 0, nullptr);
        NcsLdlFactorData* fac = nullptr;
        DirectSolver_ExportLdlFactor(solver, &fac);
        std::vector<double> b(nB);
        UpperSymmMatVec(nB, ptrB, idsB, valsB, xTrueB.data(), b.data());
        RunTiming(*fac, solver, nB, ptrB, idsB, valsB, 1, b);
        /* 快照独立性：销毁求解器后再解一次 */
        std::vector<double> xExt(nB);
        DirectSolver_delete(solver);
        SerialLdlBackSolve(*fac, b.data(), 1, xExt.data());
        double trueNorm = 0.0, worst = 0.0;
        for (int i = 0; i < nB; ++i) {
            trueNorm = std::max(trueNorm, std::abs(xTrueB[i]));
        }
        for (int i = 0; i < nB; ++i) {
            worst = std::max(worst, std::abs(xExt[i] - xTrueB[i]) / (1.0 + (double)nB * trueNorm));
        }
        std::printf("banded200 after destroy: %s  |x-true|/scale=%.3e\n",
                    worst <= 1e-9 ? "PASS" : "FAIL", worst);
        if (worst > 1e-9) {
            ++gFailures;
        }
        DirectSolver_FreeLdlExport(fac);
    }

    std::printf("\n%d failure(s)\n", gFailures);
    return gFailures == 0 ? 0 : 1;
}
