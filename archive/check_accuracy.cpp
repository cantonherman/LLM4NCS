#include "NcsLdlFactorExport.h"
#include "NCSDirectSolverWrapper.h"
#include "mtx_reader.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <omp.h>
#include <utility>
#include <vector>

using namespace NCS::DIRECT;

// Include serial reference functions from harness
void UpperSymmMatVec(int n, const std::vector<int>& ptr, const std::vector<int>& ids,
                     const std::vector<double>& vals, const double* x, double* b) {
    std::fill(b, b + n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int k = ptr[i]; k < ptr[i + 1]; ++k) {
            int j = ids[k]; double v = vals[k];
            if (j == i) b[i] += v * x[i];
            else { b[i] += v * x[j]; b[j] += v * x[i]; }
        }
    }
}

std::vector<std::vector<std::pair<int, double>>> Bucket2x2(const NcsLdlFactorData& f) {
    std::vector<std::vector<std::pair<int, double>>> blocks(f.nSup);
    for (int k = 0; k < f.num2x2; ++k) {
        int j = f.idSup[f.row2x2[k]];
        blocks[j].emplace_back(f.row2x2[k] - f.supColStart[j], f.q2x2[k]);
    }
    return blocks;
}

std::vector<int> SwapOffsets(const NcsLdlFactorData& f) {
    std::vector<int> off(f.nSup + 1, 0);
    for (int j = 0; j < f.nSup; ++j) off[j + 1] = off[j] + f.numSwaps[j];
    return off;
}

inline double& Seg(double* x, int n, int c, int i) { return x[(size_t)c * n + i]; }

void SerialSolve(const NcsLdlFactorData& f, const double* b, int nRhs, double* x) {
    const bool hasScale = f.hasScale != 0;
    std::vector<double> y((size_t)f.n * nRhs, 0.0), yP((size_t)f.n * nRhs, 0.0);
    for (int iOld = 0; iOld < f.nOld; ++iOld) {
        int iNew = f.oldToNew[iOld];
        if (iNew < 0) continue;
        for (int c = 0; c < nRhs; ++c) {
            double v = b[(size_t)c * f.nOld + iOld];
            y[(size_t)c * f.n + iNew] = hasScale ? v * f.rhsScale[iNew] : v;
        }
    }
    for (int c = 0; c < nRhs; ++c)
        for (int j = 0; j < f.n; ++j)
            yP[(size_t)c * f.n + f.perm[j]] = y[(size_t)c * f.n + j];

    auto blocks = Bucket2x2(f);
    auto swapOff = SwapOffsets(f);
    int maxSup = 1;
    for (int j = 0; j < f.nSup; ++j) maxSup = std::max(maxSup, f.supColStart[j + 1] - f.supColStart[j]);
    std::vector<double> w(maxSup);
    double* xp = yP.data();

    for (int j = 0; j < f.nSup; ++j) {
        int bj = f.supColStart[j], size = f.supColStart[j + 1] - bj;
        int rowStart = f.supRowPtr[j], nRows = f.supRowPtr[j + 1] - rowStart;
        const int32_t* rowIds = f.supRowIds + rowStart;
        const double* vals = f.values + f.valPtr[j];
        for (int i = 0; i < f.numSwaps[j]; ++i) {
            int k1 = f.swaps[2 * (swapOff[j] + i)], k2 = f.swaps[2 * (swapOff[j] + i) + 1];
            for (int c = 0; c < nRhs; ++c) std::swap(Seg(xp, f.n, c, bj + k1), Seg(xp, f.n, c, bj + k2));
        }
        for (int c = 0; c < nRhs; ++c) {
            for (int i = 0; i < size; ++i) w[i] = Seg(xp, f.n, c, bj + i);
            for (int col = 0; col < size; ++col)
                for (int row = col + 1; row < size; ++row)
                    w[row] -= vals[row + (size_t)col * nRows] * w[col];
            for (int i = 0; i < size; ++i) Seg(xp, f.n, c, bj + i) = f.diagInv[bj + i] * w[i];
            for (auto [j2, q] : blocks[j]) {
                Seg(xp, f.n, c, bj + j2) += q * w[j2 + 1];
                Seg(xp, f.n, c, bj + j2 + 1) += q * w[j2];
            }
            for (int r = size; r < nRows; ++r) {
                double t = 0.0;
                for (int col = 0; col < size; ++col) t += vals[r + (size_t)col * nRows] * Seg(xp, f.n, c, bj + col);
                Seg(xp, f.n, c, rowIds[r]) -= t;
            }
        }
    }
    for (int j = f.nSup - 1; j >= 0; --j) {
        int bj = f.supColStart[j], size = f.supColStart[j + 1] - bj;
        int rowStart = f.supRowPtr[j], nRows = f.supRowPtr[j + 1] - rowStart;
        const int32_t* rowIds = f.supRowIds + rowStart;
        const double* vals = f.values + f.valPtr[j];
        for (int c = 0; c < nRhs; ++c) {
            if (nRows > size) {
                for (int col = 0; col < size; ++col) {
                    double t = 0.0;
                    for (int r = size; r < nRows; ++r) t += vals[r + (size_t)col * nRows] * Seg(xp, f.n, c, rowIds[r]);
                    w[col] = t;
                }
                for (int i = 0; i < size; ++i) Seg(xp, f.n, c, bj + i) -= f.diagInv[bj + i] * w[i];
                for (auto [j2, q] : blocks[j]) {
                    Seg(xp, f.n, c, bj + j2) -= q * w[j2 + 1];
                    Seg(xp, f.n, c, bj + j2 + 1) -= q * w[j2];
                }
            }
            for (int col = size - 1; col >= 0; --col)
                for (int row = col + 1; row < size; ++row)
                    Seg(xp, f.n, c, bj + col) -= vals[row + (size_t)col * nRows] * Seg(xp, f.n, c, bj + row);
        }
        for (int i = f.numSwaps[j] - 1; i >= 0; --i) {
            int k1 = f.swaps[2 * (swapOff[j] + i)], k2 = f.swaps[2 * (swapOff[j] + i) + 1];
            for (int c = 0; c < nRhs; ++c) std::swap(Seg(xp, f.n, c, bj + k1), Seg(xp, f.n, c, bj + k2));
        }
    }
    std::vector<double> xFac((size_t)f.n * nRhs);
    for (int c = 0; c < nRhs; ++c) {
        for (int j = 0; j < f.n; ++j) xFac[(size_t)c * f.n + f.permInv[j]] = yP[(size_t)c * f.n + j];
        if (hasScale) for (int i = 0; i < f.n; ++i) xFac[(size_t)c * f.n + i] *= f.rhsScale[i];
    }
    std::fill(x, x + (size_t)f.nOld * nRhs, 0.0);
    for (int iOld = 0; iOld < f.nOld; ++iOld) {
        int iNew = f.oldToNew[iOld];
        if (iNew >= 0)
            for (int c = 0; c < nRhs; ++c) x[(size_t)c * f.nOld + iOld] = xFac[(size_t)c * f.n + iNew];
    }
}

int main() {
    for (auto [name, path] : std::vector<std::pair<const char*, const char*>>{
        {"cond-mat-2005", "/data/shared/datasets/SuiteSparse/Newman/cond-mat-2005.mtx.gz"},
        {"tx2010",        "/data/shared/datasets/SuiteSparse/DIMACS10/tx2010.mtx.gz"},
        {"ecology1",      "/data/shared/datasets/SuiteSparse/McRae/ecology1.mtx.gz"},
        {"darcy003",      "/data/shared/datasets/SuiteSparse/GHS_indef/darcy003.mtx.gz"},
        {"boyd2",         "/data/shared/datasets/SuiteSparse/GHS_indef/boyd2.mtx.gz"},
        {"GAP-road",      "/data/shared/datasets/SuiteSparse/GAP/GAP-road.mtx.gz"}
    }) {
        SymCsrMatrix mat = ReadSymmetricMtxGzToUpperCsr(path);
        std::vector<double> xTrue(mat.n, 1.0), b(mat.n, 0.0);
        UpperSymmMatVec(mat.n, mat.indptr, mat.indices, mat.values, xTrue.data(), b.data());

        cDirectOptions opts{};
        opts.matType = NCS::MatType::REAL_SYMMETRIC_INDEFINITE;
        opts.method = Method::SUPERNODAL;
        opts.dataType = DataType::DOUBLE;
        opts.weightedMatching = false;
        opts.maxIterRefineSteps = 0;
        opts.numThreads = 16;
        omp_set_num_threads(16);

        DirectSolverWrapper* solver = DirectSolver_new(opts);
        DirectSolver_double(SolverOP::Analyze, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 0, nullptr);
        if (DirectSolver_double(SolverOP::Factorize, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 0, nullptr) != RetCode::SUCCESS) {
            opts.perturbMagOption = 12;
            DirectSolver_SetOptions(solver, &opts);
            DirectSolver_double(SolverOP::Factorize, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 0, nullptr);
        }
        NcsLdlFactorData* fac = nullptr;
        DirectSolver_ExportLdlFactor(solver, &fac);

        std::vector<double> xRef = b, xExt(mat.n, 0.0);
        DirectSolver_double(SolverOP::BackSolve, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 1, xRef.data());
        SerialSolve(*fac, b.data(), 1, xExt.data());

        double refNorm = 0.0, worstRef = 0.0;
        for (int i = 0; i < mat.n; ++i) refNorm = std::max(refNorm, std::abs(xRef[i]));
        for (int i = 0; i < mat.n; ++i) {
            double diff = std::abs(xExt[i] - xRef[i]) / (1.0 + (double)mat.n * refNorm);
            worstRef = std::max(worstRef, diff);
        }
        std::printf("ACC %-15s | refNorm=%.3e | max_err=%.3e\n", name, refNorm, worstRef);
        std::fflush(stdout);
        DirectSolver_FreeLdlExport(fac);
        DirectSolver_delete(solver);
    }
    return 0;
}
