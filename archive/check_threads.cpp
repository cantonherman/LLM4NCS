#include "NcsLdlFactorExport.h"
#include "NCSDirectSolverWrapper.h"
#include "mtx_reader.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <omp.h>
#include <vector>

using namespace NCS::DIRECT;

void UpperSymmMatVec(int n, const std::vector<int>& ptr, const std::vector<int>& ids,
                     const std::vector<double>& vals, const double* x, double* b) {
    std::fill(b, b + n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int k = ptr[i]; k < ptr[i + 1]; ++k) {
            int j = ids[k];
            double v = vals[k];
            if (j == i) b[i] += v * x[i];
            else { b[i] += v * x[j]; b[j] += v * x[i]; }
        }
    }
}

void CheckMat(const char* name, const char* path) {
    SymCsrMatrix mat = ReadSymmetricMtxGzToUpperCsr(path);
    std::vector<double> xTrue(mat.n, 1.0), b(mat.n, 0.0);
    UpperSymmMatVec(mat.n, mat.indptr, mat.indices, mat.values, xTrue.data(), b.data());

    for (int th : {8, 16, 32}) {
        omp_set_num_threads(th);
        cDirectOptions opts{};
        opts.matType = NCS::MatType::REAL_SYMMETRIC_INDEFINITE;
        opts.method = Method::SUPERNODAL;
        opts.dataType = DataType::DOUBLE;
        opts.numThreads = th;
        opts.maxIterRefineSteps = 0;

        DirectSolverWrapper* solver = DirectSolver_new(opts);
        RetCode rcA = DirectSolver_double(SolverOP::Analyze, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 0, nullptr);
        RetCode rcF = DirectSolver_double(SolverOP::Factorize, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 0, nullptr);
        if (rcA != RetCode::SUCCESS || rcF != RetCode::SUCCESS) {
            std::printf("CHECK %-16s th=%2d FAIL rcA=%d rcF=%d\n", name, th, (int)rcA, (int)rcF);
            DirectSolver_delete(solver);
            return;
        }
        std::vector<double> x = b;
        RetCode rcB = DirectSolver_double(SolverOP::BackSolve, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 1, x.data());
        std::vector<double> tms(7);
        for (int r = 0; r < 7; ++r) {
            x = b;
            auto t0 = std::chrono::steady_clock::now();
            DirectSolver_double(SolverOP::BackSolve, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 1, x.data());
            auto t1 = std::chrono::steady_clock::now();
            tms[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        std::sort(tms.begin(), tms.end());
        std::printf("CHECK %-16s th=%2d rcB=%d med=%.3fms best=%.3fms\n", name, th, (int)rcB, tms[3], tms[0]);
        std::fflush(stdout);
        DirectSolver_delete(solver);
    }
}

int main() {
    CheckMat("cond-mat-2005", "/data/shared/datasets/SuiteSparse/Newman/cond-mat-2005.mtx.gz");
    CheckMat("darcy003",      "/data/shared/datasets/SuiteSparse/GHS_indef/darcy003.mtx.gz");
    CheckMat("CurlCurl_2",    "/data/shared/datasets/SuiteSparse/Bodendiek/CurlCurl_2.mtx.gz");
    CheckMat("GAP-road",      "/data/shared/datasets/SuiteSparse/GAP/GAP-road.mtx.gz");
    return 0;
}
