#include "NcsLdlFactorExport.h"
#include "NCSDirectSolverWrapper.h"

#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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

static int gFailures = 0;

void RunVerifyCase(NcsLdlExternalBackSolveFn extFn, const char* name, int n,
                   const std::vector<int>& ptr, const std::vector<int>& ids,
                   const std::vector<double>& vals, int nrhs,
                   const std::vector<double>& xTrue, bool matchingOn, int numThreads) {
    cDirectOptions opts{};
    opts.matType = NCS::MatType::REAL_SYMMETRIC_INDEFINITE;
    opts.method = Method::SUPERNODAL;
    opts.dataType = DataType::DOUBLE;
    opts.weightedMatching = matchingOn;
    opts.maxIterRefineSteps = 0;
    opts.numThreads = numThreads;

    DirectSolverWrapper* solver = DirectSolver_new(opts);
    if (!solver ||
        DirectSolver_double(SolverOP::Analyze, solver, n, ptr.data(), ids.data(), vals.data(), 0, nullptr) != RetCode::SUCCESS ||
        DirectSolver_double(SolverOP::Factorize, solver, n, ptr.data(), ids.data(), vals.data(), 0, nullptr) != RetCode::SUCCESS) {
        std::printf("[FAIL] %-34s setup failed\n", name);
        ++gFailures;
        DirectSolver_delete(solver);
        return;
    }

    std::vector<double> b((size_t)n * nrhs);
    for (int c = 0; c < nrhs; ++c) {
        UpperSymmMatVec(n, ptr, ids, vals, xTrue.data() + (size_t)c * n, b.data() + (size_t)c * n);
    }

    // 1. Native reference
    std::vector<double> xRef = b;
    DirectSolver_ClearExternalLdlBackSolve(solver);
    DirectSolver_double(SolverOP::BackSolve, solver, n, ptr.data(), ids.data(), vals.data(), nrhs, xRef.data());

    // 2. External via injection API
    std::vector<double> xExt = b;
    DirectSolver_SetExternalLdlBackSolve(solver, extFn);
    RetCode rcExt = DirectSolver_double(SolverOP::BackSolve, solver, n, ptr.data(), ids.data(), vals.data(), nrhs, xExt.data());

    double worstRef = 0.0, worstTrue = 0.0;
    for (int c = 0; c < nrhs; ++c) {
        double refNorm = 0.0, trueNorm = 0.0;
        for (int i = 0; i < n; ++i) {
            refNorm = std::max(refNorm, std::abs(xRef[(size_t)c * n + i]));
            trueNorm = std::max(trueNorm, std::abs(xTrue[(size_t)c * n + i]));
        }
        for (int i = 0; i < n; ++i) {
            worstRef = std::max(worstRef, std::abs(xExt[(size_t)c * n + i] - xRef[(size_t)c * n + i]) /
                                              (1.0 + (double)n * refNorm));
            worstTrue = std::max(worstTrue, std::abs(xExt[(size_t)c * n + i] - xTrue[(size_t)c * n + i]) /
                                               (1.0 + (double)n * trueNorm));
        }
    }

    bool ok = (rcExt == RetCode::SUCCESS) && (worstRef <= 1e-12) && (worstTrue <= 1e-9);

    // 3. Verify deterministic parallel bit-exactness (memcmp == 0) via both ctx->reserved[0] and env var
    if (numThreads > 1) {
        NcsLdlFactorData* fac = nullptr;
        if (DirectSolver_ExportLdlFactor(solver, &fac) == RetCode::SUCCESS && fac) {
            const size_t bytes = b.size() * sizeof(double);
            NcsLdlBackSolveContext ctxDet{};
            ctxDet.numThreads = numThreads;
            ctxDet.reserved[0] = 1;
            std::vector<double> xDet0 = b;
            if (extFn(fac, xDet0.data(), nrhs, &ctxDet) != NCS_LDL_RETCODE_SUCCESS) ok = false;
            for (int r = 0; r < 4; ++r) {
                std::vector<double> xDetR = b;
                extFn(fac, xDetR.data(), nrhs, &ctxDet);
                if (std::memcmp(xDet0.data(), xDetR.data(), bytes) != 0) ok = false;
            }
            setenv("NCS_EXTERNAL_LDL_DETERMINISTIC", "1", 1);
            NcsLdlBackSolveContext ctxEnv{};
            ctxEnv.numThreads = numThreads;
            for (int r = 0; r < 4; ++r) {
                std::vector<double> xEnvR = b;
                extFn(fac, xEnvR.data(), nrhs, &ctxEnv);
                if (std::memcmp(xDet0.data(), xEnvR.data(), bytes) != 0) ok = false;
            }
            unsetenv("NCS_EXTERNAL_LDL_DETERMINISTIC");
            DirectSolver_FreeLdlExport(fac);
        }
    }

    if (!ok) ++gFailures;
    std::printf("[%s] %-34s th=%2d nrhs=%2d | err_ref=%.3e err_true=%.3e\n",
                ok ? "PASS" : "FAIL", name, numThreads, nrhs, worstRef, worstTrue);
    DirectSolver_delete(solver);
}

int main(int argc, char** argv) {
    const char* soPath = (argc > 1) ? argv[1] : "/home/lx/backsolve_refac/libncs_ext_backsolve.so";
    void* handle = dlopen(soPath, RTLD_NOW);
    if (!handle) {
        std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 1;
    }
    auto extFn = reinterpret_cast<NcsLdlExternalBackSolveFn>(dlsym(handle, NCS_LDL_EXTERNAL_BACKSOLVE_SYMBOL));
    if (!extFn) {
        std::fprintf(stderr, "dlsym failed: %s\n", dlerror());
        return 1;
    }

    // Contract negotiation checks (bad magic / bad version / null pointer)
    {
        NcsLdlFactorData bad{};
        bad.magic = 0xDEADBEEFu;
        bad.version = NCS_LDL_EXPORT_VERSION;
        bad.scalarType = NCS_LDL_SCALAR_REAL_DOUBLE;
        double dummy = 1.0;
        NcsLdlBackSolveContext ctx{8, {0}};
        int r1 = extFn(&bad, &dummy, 1, &ctx);
        bad.magic = NCS_LDL_EXPORT_MAGIC;
        bad.version = 999u;
        int r2 = extFn(&bad, &dummy, 1, &ctx);
        int r3 = extFn(nullptr, &dummy, 1, &ctx);
        bool ok = (r1 == NCS_LDL_RETCODE_NOT_IMPLEMENTED &&
                   r2 == NCS_LDL_RETCODE_NOT_IMPLEMENTED &&
                   r3 == NCS_LDL_RETCODE_INTERNAL_ERROR);
        if (!ok) ++gFailures;
        std::printf("[%s] Contract guard checks (bad magic=%d, bad ver=%d, null=%d)\n",
                    ok ? "PASS" : "FAIL", r1, r2, r3);
    }

    const std::vector<int> ptr3 = {0, 2, 4, 5};
    const std::vector<int> ids3 = {1, 2, 1, 2, 2};
    const std::vector<double> vals3 = {2, 4, 1, 4, 15};
    const std::vector<int> ptr5 = {0, 2, 4, 5, 5, 5};

    // Banded 3000 with indefinite signs + 2x2 blocks + multiple supernodes
    const int nB = 3000;
    std::vector<int> ptrB(nB + 1, 0);
    std::vector<int> idsB;
    std::vector<double> valsB;
    for (int i = 0; i < nB; ++i) {
        for (int j = i; j <= std::min(i + 24, nB - 1); ++j) {
            idsB.push_back(j);
            if (j == i) {
                valsB.push_back((i % 7 == 0) ? 0.0 : ((i % 2 == 0 ? 1.0 : -1.0) * (50.0 + (i % 13))));
            } else {
                valsB.push_back(std::cos(0.13 * i + 0.07 * j) * 2.5);
            }
        }
        ptrB[i + 1] = (int)idsB.size();
    }

    for (int th : {1, 8, 16, 32}) {
        RunVerifyCase(extFn, "indefinite3 (2x2+swaps)", 3, ptr3, ids3, vals3, 1, {1, -1, 2}, false, th);
        RunVerifyCase(extFn, "indefinite3 matching", 3, ptr3, ids3, vals3, 1, {1, -1, 2}, true, th);
        RunVerifyCase(extFn, "singular rows (5x5)", 5, ptr5, ids3, vals3, 1, {1, -1, 2, 0, 0}, false, th);
        RunVerifyCase(extFn, "multi rhs x3", 3, ptr3, ids3, vals3, 3, {1, -1, 2, 0.5, 4, -3, 2, 2, 2}, true, th);

        for (int nrhs : {1, 3, 17}) {
            std::vector<double> xTrueB((size_t)nB * nrhs);
            for (int c = 0; c < nrhs; ++c) {
                for (int i = 0; i < nB; ++i) {
                    xTrueB[(size_t)c * nB + i] = std::sin(0.37 * i + 0.5 * c) + 0.01 * (i % 97);
                }
            }
            RunVerifyCase(extFn, "indef_banded3000", nB, ptrB, idsB, valsB, nrhs, xTrueB, false, th);
            RunVerifyCase(extFn, "indef_banded3000_match", nB, ptrB, idsB, valsB, nrhs, xTrueB, true, th);
        }
    }

    std::printf("\nTotal failures: %d\n", gFailures);
    dlclose(handle);
    return gFailures == 0 ? 0 : 1;
}
