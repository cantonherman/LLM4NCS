#include "NcsLdlFactorExport.h"
#include "NCSDirectSolverWrapper.h"
#include "mtx_reader.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <omp.h>
#include <vector>

using namespace NCS::DIRECT;

static int gLastCtxThreads = -999;
extern "C" int DummyProbeBacksolve(const NcsLdlFactorData* f, double* rhs, int nRhs,
                                   const NcsLdlBackSolveContext* ctx) {
    gLastCtxThreads = ctx ? ctx->numThreads : -1;
    return NCS_LDL_RETCODE_SUCCESS;
}

void ProfileOne(const std::string& name, const std::string& path) {
    auto tRead0 = std::chrono::steady_clock::now();
    SymCsrMatrix mat = ReadSymmetricMtxGzToUpperCsr(path);
    auto tRead1 = std::chrono::steady_clock::now();
    double readSec = std::chrono::duration<double>(tRead1 - tRead0).count();

    cDirectOptions opts{};
    opts.matType = NCS::MatType::REAL_SYMMETRIC_INDEFINITE;
    opts.method = Method::SUPERNODAL;
    opts.dataType = DataType::DOUBLE;
    opts.numThreads = 32;
    opts.maxIterRefineSteps = 0;

    DirectSolverWrapper* solver = DirectSolver_new(opts);
    auto tAF0 = std::chrono::steady_clock::now();
    RetCode rcA = DirectSolver_double(SolverOP::Analyze, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 0, nullptr);
    RetCode rcF = DirectSolver_double(SolverOP::Factorize, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 0, nullptr);
    auto tAF1 = std::chrono::steady_clock::now();
    if (rcA != RetCode::SUCCESS || rcF != RetCode::SUCCESS) {
        std::printf("[ERR] %s Analyze/Factorize failed (%d, %d)\n", name.c_str(), (int)rcA, (int)rcF);
        DirectSolver_delete(solver);
        return;
    }

    NcsLdlFactorData* fac = nullptr;
    DirectSolver_ExportLdlFactor(solver, &fac);
    const NcsLdlFactorData& f = *fac;

    // 1. Check postorder property & ancestor property
    std::vector<int> subMin(f.nSup), subMax(f.nSup), subCnt(f.nSup, 1);
    std::vector<int64_t> subWork(f.nSup, 0);
    std::vector<int> height(f.nSup, 1);
    int nRoots = 0, nLeaves = 0, maxSize = 0, maxRows = 0;
    bool parentAlwaysGreater = true;
    for (int j = 0; j < f.nSup; ++j) {
        subMin[j] = j;
        subMax[j] = j;
        subWork[j] = f.valPtr[j + 1] - f.valPtr[j];
        int sz = f.supColStart[j + 1] - f.supColStart[j];
        int nr = f.supRowPtr[j + 1] - f.supRowPtr[j];
        maxSize = std::max(maxSize, sz);
        maxRows = std::max(maxRows, nr);
        if (f.childrenPtr[j + 1] == f.childrenPtr[j]) nLeaves++;
        int p = f.supParent[j];
        if (p == f.nSup) {
            nRoots++;
        } else if (p <= j) {
            parentAlwaysGreater = false;
        }
    }
    int maxH = 0;
    // Process in topological order (taskQ backwards: leaves to roots)
    for (int idx = f.nSup - 1; idx >= 0; --idx) {
        int j = f.taskQ[idx];
        maxH = std::max(maxH, height[j]);
        int p = f.supParent[j];
        if (p >= 0 && p < f.nSup) {
            subMin[p] = std::min(subMin[p], subMin[j]);
            subMax[p] = std::max(subMax[p], subMax[j]);
            subCnt[p] += subCnt[j];
            subWork[p] += subWork[j];
            height[p] = std::max(height[p], height[j] + 1);
        }
    }
    bool postOrdered = parentAlwaysGreater;
    for (int j = 0; j < f.nSup && postOrdered; ++j) {
        if (subMax[j] != j || (j - subMin[j] + 1) != subCnt[j]) {
            postOrdered = false;
        }
    }

    // Check if independent subtrees (each <= totalWork / 32) cover how much work
    int64_t thresh = std::max<int64_t>(f.nFacNz / 32, 1);
    int64_t indepWork = 0;
    int indepSups = 0, indepTrees = 0;
    for (int j = 0; j < f.nSup; ++j) {
        int p = f.supParent[j];
        bool selfSmall = (subWork[j] <= thresh);
        bool parentLargeOrRoot = (p == f.nSup) || (subWork[p] > thresh);
        if (selfSmall && parentLargeOrRoot) {
            indepWork += subWork[j];
            indepSups += subCnt[j];
            indepTrees++;
        }
    }

    // Check ctx->numThreads propagation once
    std::vector<double> b(mat.n, 1.0), x(mat.n, 1.0);
    opts.numThreads = 16;
    DirectSolver_SetOptions(solver, &opts);
    DirectSolver_SetExternalLdlBackSolve(solver, DummyProbeBacksolve);
    DirectSolver_double(SolverOP::BackSolve, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 1, x.data());
    int probed16 = gLastCtxThreads;
    DirectSolver_ClearExternalLdlBackSolve(solver);

    // Time native BackSolve at 8, 16, 32 threads (1 warmup + 7 rounds)
    double med8 = 0, med16 = 0, med32 = 0;
    for (int th : {8, 16, 32}) {
        opts.numThreads = th;
        DirectSolver_SetOptions(solver, &opts);
        omp_set_num_threads(th);
        x = b;
        DirectSolver_double(SolverOP::BackSolve, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 1, x.data());
        std::vector<double> tms(7);
        for (int r = 0; r < 7; ++r) {
            x = b;
            auto t0 = std::chrono::steady_clock::now();
            DirectSolver_double(SolverOP::BackSolve, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 1, x.data());
            auto t1 = std::chrono::steady_clock::now();
            tms[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        std::sort(tms.begin(), tms.end());
        if (th == 8) med8 = tms[3];
        if (th == 16) med16 = tms[3];
        if (th == 32) med32 = tms[3];
    }

    std::printf("PROFILE %-16s | n=%8d nOld=%8d nSup=%7d nFacNz=%11lld | post=%d maxSz=%3d maxR=%6d H=%5d leaves=%6d roots=%4d | 2x2=%6d swp=%6d scl=%d | subPct=%.1f%%(%d trees,%d/%d sups) | ctx16=%d | nat_ms(8/16/32)= %.2f / %.2f / %.2f (read=%.2fs AF=%.2fs)\n",
        name.c_str(), f.n, f.nOld, f.nSup, (long long)f.nFacNz,
        postOrdered ? 1 : 0, maxSize, maxRows, maxH, nLeaves, nRoots,
        f.num2x2, f.numSwapPairs, f.hasScale,
        100.0 * (double)indepWork / std::max<int64_t>(1, f.nFacNz), indepTrees, indepSups, f.nSup,
        probed16, med8, med16, med32,
        readSec, std::chrono::duration<double>(tAF1 - tAF0).count());
    std::fflush(stdout);

    DirectSolver_FreeLdlExport(fac);
    DirectSolver_delete(solver);
}

int main() {
    std::vector<std::pair<std::string, std::string>> cases = {
        {"cond-mat-2005", "/data/shared/datasets/SuiteSparse/Newman/cond-mat-2005.mtx.gz"},
        {"pa2010",        "/data/shared/datasets/SuiteSparse/DIMACS10/pa2010.mtx.gz"},
        {"darcy003",      "/data/shared/datasets/SuiteSparse/GHS_indef/darcy003.mtx.gz"},
        {"fl2010",        "/data/shared/datasets/SuiteSparse/DIMACS10/fl2010.mtx.gz"},
        {"ecology1",      "/data/shared/datasets/SuiteSparse/McRae/ecology1.mtx.gz"},
        {"Spielman_k200", "/data/shared/datasets/SuiteSparse/FlowIPM22/Spielman_k200.mtx.gz"},
        {"CurlCurl_2",    "/data/shared/datasets/SuiteSparse/Bodendiek/CurlCurl_2.mtx.gz"},
        {"mouse_gene",    "/data/shared/datasets/SuiteSparse/Belcastro/mouse_gene.mtx.gz"},
        {"Ga19As19H42",   "/data/shared/datasets/SuiteSparse/PARSEC/Ga19As19H42.mtx.gz"},
        {"GAP-road",      "/data/shared/datasets/SuiteSparse/GAP/GAP-road.mtx.gz"},
        {"boyd2",         "/data/shared/datasets/SuiteSparse/GHS_indef/boyd2.mtx.gz"},
        {"boyd1",         "/data/shared/datasets/SuiteSparse/GHS_indef/boyd1.mtx.gz"},
    };
    for (auto& kv : cases) {
        ProfileOne(kv.first, kv.second);
    }
    return 0;
}
