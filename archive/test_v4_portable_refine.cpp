#include "NcsLdlExtRefine.h"
#include "NCSDirectSolverWrapper.h"
#include "mtx_reader.hpp"

#include <dlfcn.h>
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace NCS::DIRECT;

static int gPass = 0;
static int gFail = 0;

static void CheckCond(bool ok, const char* label, const char* detail = "") {
    if (ok) {
        ++gPass;
        std::printf("[PASS] %-56s %s\n", label, detail);
    } else {
        ++gFail;
        std::printf("[FAIL] %-56s %s\n", label, detail);
    }
}

static void UpperSymmSpMV(int n, const int* rowPtr, const int* colIdx, const double* vals,
                          const double* x, double* y) {
    std::fill(y, y + n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int p = rowPtr[i]; p < rowPtr[i + 1]; ++p) {
            const int j = colIdx[p];
            const double v = vals[p];
            if (j == i) {
                y[i] += v * x[i];
            } else if (j > i) {
                y[i] += v * x[j];
                y[j] += v * x[i];
            }
        }
    }
}

struct RefErrors {
    double etaInf = 0.0;
    double berr = 0.0;
    double rel2 = 0.0;
    double xInf = 0.0;
};

static RefErrors ComputeReferenceErrors(int n, const int* rowPtr, const int* colIdx, const double* vals,
                                        const double* b, const double* x) {
    std::vector<double> ax(n, 0.0), absAx(n, 0.0), rowAbsA(n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int p = rowPtr[i]; p < rowPtr[i + 1]; ++p) {
            const int j = colIdx[p];
            const double v = vals[p];
            const double av = std::abs(v);
            if (j == i) {
                ax[i] += v * x[i];
                absAx[i] += av * std::abs(x[i]);
                rowAbsA[i] += av;
            } else if (j > i) {
                ax[i] += v * x[j];
                ax[j] += v * x[i];
                absAx[i] += av * std::abs(x[j]);
                absAx[j] += av * std::abs(x[i]);
                rowAbsA[i] += av;
                rowAbsA[j] += av;
            }
        }
    }
    double aInf = 0.0, xInf = 0.0, bInf = 0.0, rInf = 0.0, berr = 0.0, sqR = 0.0, sqB = 0.0;
    for (int i = 0; i < n; ++i) {
        aInf = std::max(aInf, rowAbsA[i]);
        xInf = std::max(xInf, std::abs(x[i]));
        bInf = std::max(bInf, std::abs(b[i]));
        const double ri = b[i] - ax[i];
        const double ari = std::abs(ri);
        rInf = std::max(rInf, ari);
        sqR += ri * ri;
        sqB += b[i] * b[i];
        const double denom = absAx[i] + std::abs(b[i]);
        if (denom > 1e-300) {
            berr = std::max(berr, ari / denom);
        }
    }
    RefErrors out;
    out.xInf = xInf;
    out.berr = berr;
    out.etaInf = (aInf * xInf + bInf > 0.0) ? (rInf / (aInf * xInf + bInf)) : 0.0;
    out.rel2 = (sqB > 0.0) ? std::sqrt(sqR / sqB) : std::sqrt(sqR);
    return out;
}

// Deep-copy NcsLdlFactorData into mutable vectors so tests can inject controlled pivot perturbations
struct MutableFactorClone {
    NcsLdlFactorData view{};
    std::vector<uint8_t> rawBlock;
    std::vector<double> mutDiagInv;

    explicit MutableFactorClone(const NcsLdlFactorData* src) {
        view = *src;
        mutDiagInv.assign(src->diagInv, src->diagInv + src->n);
        view.diagInv = mutDiagInv.data();
    }
};

static std::string FindMtxFile(const char* baseName) {
    std::ifstream idx("/data/shared/datasets/SuiteSparse/LDL30_index.csv");
    if (idx.good()) {
        std::string line;
        std::getline(idx, line);
        while (std::getline(idx, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            auto comma = line.find(',');
            if (comma != std::string::npos && line.substr(0, comma) == baseName) {
                std::string p = line.substr(comma + 1);
                struct stat st{};
                if (stat(p.c_str(), &st) == 0) return p;
            }
        }
    }
    return "";
}

int main(int argc, char** argv) {
    const char* soPath = (argc > 1) ? argv[1] : "/home/lx/backsolve_refac/libncs_ext_backsolve.so";
    void* handle = dlopen(soPath, RTLD_NOW);
    if (!handle) {
        std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 1;
    }
    auto backsolveFn = reinterpret_cast<NcsLdlExternalBackSolveFn>(
        dlsym(handle, NCS_LDL_EXTERNAL_BACKSOLVE_SYMBOL));
    auto solveRefineFn = reinterpret_cast<NcsLdlExternalSolveRefineFn>(
        dlsym(handle, NCS_LDL_EXTERNAL_SOLVE_REFINE_SYMBOL));

    if (!backsolveFn || !solveRefineFn) {
        std::fprintf(stderr, "dlsym failed: %s\n", dlerror());
        return 1;
    }

    // ------------------------------------------------------------------------
    // Build synthetic test matrix A (n = 2400, symmetric indefinite with wide cross-edges)
    // ------------------------------------------------------------------------
    const int n = 2400;
    std::vector<int32_t> rowPtr32(n + 1, 0);
    std::vector<int64_t> rowPtr64(n + 1, 0);
    std::vector<int32_t> colIdx;
    std::vector<double> vals;

    for (int i = 0; i < n; ++i) {
        colIdx.push_back(i);
        vals.push_back(((i % 3 == 0) ? -1.0 : 1.0) * (40.0 + (i % 19)));
        for (int j = i + 1; j <= std::min(n - 1, i + 18); ++j) {
            colIdx.push_back(j);
            vals.push_back(0.65 * std::cos(0.11 * i + 0.07 * j));
        }
        if (i + 350 < n) {
            colIdx.push_back(i + 350);
            vals.push_back(0.25 * std::sin(0.05 * i));
        }
        if (i + 1100 < n) {
            colIdx.push_back(i + 1100);
            vals.push_back(-0.18 * std::cos(0.03 * i));
        }
        rowPtr32[i + 1] = (int32_t)colIdx.size();
        rowPtr64[i + 1] = (int64_t)colIdx.size();
    }

    NcsLdlUpperCsrMatrix mat32{n, 0, rowPtr32.data(), nullptr, colIdx.data(), vals.data()};
    NcsLdlUpperCsrMatrix mat64{n, 1, nullptr, rowPtr64.data(), colIdx.data(), vals.data()};

    cDirectOptions cOpts{};
    cOpts.matType = NCS::MatType::REAL_SYMMETRIC_INDEFINITE;
    cOpts.method = Method::SUPERNODAL;
    cOpts.dataType = DataType::DOUBLE;
    cOpts.weightedMatching = true;
    cOpts.maxIterRefineSteps = 0;
    cOpts.numThreads = 8;

    DirectSolverWrapper* solver = DirectSolver_new(cOpts);
    DirectSolver_double(SolverOP::Analyze, solver, n, rowPtr32.data(), colIdx.data(), vals.data(), 0, nullptr);
    DirectSolver_double(SolverOP::Factorize, solver, n, rowPtr32.data(), colIdx.data(), vals.data(), 0, nullptr);

    NcsLdlFactorData* origFac = nullptr;
    DirectSolver_ExportLdlFactor(solver, &origFac);

    // Perturbed clone: inject ~2e-6 relative perturbation on pivots so 0-step berr ~ 1e-6
    MutableFactorClone pertFac(origFac);
    for (int i = 0; i < pertFac.view.n; ++i) {
        pertFac.mutDiagInv[i] *= (1.0 + 2.0e-6 * std::sin(0.7 * i + 1.0));
    }

    std::vector<double> xTrue1(n), b1(n);
    for (int i = 0; i < n; ++i) xTrue1[i] = std::sin(0.23 * i) + 0.5 * std::cos(0.07 * i);
    UpperSymmSpMV(n, rowPtr32.data(), colIdx.data(), vals.data(), xTrue1.data(), b1.data());

    // Verify 0-step perturbed error is indeed ~1e-6
    std::vector<double> xZeroStep(n, 0.0);
    {
        NcsLdlRefineOptions ro;
        NcsLdlRefineOptions_Init(&ro);
        ro.maxIterRefineSteps = 0;
        ro.numThreads = 8;
        solveRefineFn(&pertFac.view, nullptr, b1.data(), xZeroStep.data(), 1, &ro, nullptr, nullptr);
        RefErrors e0 = ComputeReferenceErrors(n, rowPtr32.data(), colIdx.data(), vals.data(), b1.data(), xZeroStep.data());
        char buf[128];
        std::snprintf(buf, sizeof(buf), "0-step eta=%.3e berr=%.3e", e0.etaInf, e0.berr);
        CheckCond(e0.berr > 1e-8 && e0.berr < 1e-4, "Perturbed factor baseline (~1e-6 error)", buf);
    }

    // ------------------------------------------------------------------------
    // Test 1: Multi-ISA + Dual-Channel + Aliased vs Out-of-Place + int32/int64
    // ------------------------------------------------------------------------
    for (const char* isa : {"avx512", "avx2", "scalar"}) {
        setenv("NCS_EXTERNAL_LDL_ISA", isa, 1);
        for (int th : {1, 8, 32}) {
            NcsLdlRefineOptions ro;
            NcsLdlRefineOptions_Init(&ro);
            ro.maxIterRefineSteps = 3;
            ro.autoSkipIterRefine = 0;
            ro.numPerturbPivots = 12;
            ro.numThreads = th;

            // (a) Channel 2 out-of-place (int32)
            std::vector<double> bCopy = b1;
            std::vector<double> solOut(n, -999.0);
            NcsLdlRefineStats stA{};
            int32_t stepsA = -1;
            int rcA = solveRefineFn(&pertFac.view, &mat32, bCopy.data(), solOut.data(), 1, &ro, &stA, &stepsA);
            RefErrors errA = ComputeReferenceErrors(n, rowPtr32.data(), colIdx.data(), vals.data(), b1.data(), solOut.data());
            bool rhsUnchanged = (std::memcmp(bCopy.data(), b1.data(), n * sizeof(double)) == 0);

            // (b) Channel 2 in-place aliased sol == rhs (int64 rowPtr64)
            std::vector<double> solInPlace = b1;
            NcsLdlRefineStats stB{};
            int rcB = solveRefineFn(&pertFac.view, &mat64, solInPlace.data(), solInPlace.data(), 1, &ro, &stB, nullptr);
            RefErrors errB = ComputeReferenceErrors(n, rowPtr32.data(), colIdx.data(), vals.data(), b1.data(), solInPlace.data());

            // (c) Channel 1 via NcsLdlPackRefineContext into ncs_ldl_external_backsolve
            std::vector<double> solChan1 = b1;
            NcsLdlRefineStats stC{};
            int32_t stepsC = -1;
            NcsLdlRefineContextExt ext{
                NCS_LDL_REFINE_EXT_MAGIC,
                NCS_LDL_REFINE_EXT_VERSION,
                &mat32,
                &ro,
                &stC,
                &stepsC
            };
            NcsLdlBackSolveContext bctx{};
            NcsLdlPackRefineContext(&bctx, th, 0, &ext);
            int rcC = backsolveFn(&pertFac.view, solChan1.data(), 1, &bctx);
            RefErrors errC = ComputeReferenceErrors(n, rowPtr32.data(), colIdx.data(), vals.data(), b1.data(), solChan1.data());

            bool ok = (rcA == 0 && rcB == 0 && rcC == 0 && rhsUnchanged &&
                       stA.maxStepsPerformed >= 2 && stepsA == stA.maxStepsPerformed && stepsC == stC.maxStepsPerformed &&
                       errA.etaInf < 2e-15 && errA.berr < 2e-15 &&
                       errB.etaInf < 2e-15 && errB.berr < 2e-15 &&
                       errC.etaInf < 2e-15 && errC.berr < 2e-15);
            char label[128], detail[160];
            std::snprintf(label, sizeof(label), "Dual-channel + int32/64 recovery [isa=%s, T=%d]", isa, th);
            std::snprintf(detail, sizeof(detail), "steps=%d eta=%.2e/%.2e/%.2e berr=%.2e",
                          stA.maxStepsPerformed, errA.etaInf, errB.etaInf, errC.etaInf, errA.berr);
            CheckCond(ok, label, detail);
        }
    }
    unsetenv("NCS_EXTERNAL_LDL_ISA");

    // ------------------------------------------------------------------------
    // Test 2: Multi-RHS Active Column Compaction (nRhs = 9, mixed convergence)
    // ------------------------------------------------------------------------
    {
        const int nrhs = 9;
        std::vector<double> bMulti((size_t)n * nrhs, 0.0);
        // Columns 0, 3, 6 are zero RHS (converge in 0 steps); others are non-trivial RHS
        for (int c = 0; c < nrhs; ++c) {
            if (c % 3 == 0) continue;
            std::vector<double> xt(n);
            for (int i = 0; i < n; ++i) xt[i] = std::cos(0.19 * i + c) - 0.3 * std::sin(0.05 * i * (c + 1));
            UpperSymmSpMV(n, rowPtr32.data(), colIdx.data(), vals.data(), xt.data(), bMulti.data() + (size_t)c * n);
        }

        for (const char* isa : {"avx512", "avx2", "scalar"}) {
            setenv("NCS_EXTERNAL_LDL_ISA", isa, 1);
            std::vector<double> solMulti((size_t)n * nrhs, 0.0);
            NcsLdlRefineOptions ro;
            NcsLdlRefineOptions_Init(&ro);
            ro.maxIterRefineSteps = 3;
            ro.autoSkipIterRefine = 0;
            ro.numThreads = 16;
            NcsLdlRefineStats st{};
            std::vector<int32_t> perSteps(nrhs, -1);

            int rc = solveRefineFn(&pertFac.view, &mat32, bMulti.data(), solMulti.data(), nrhs, &ro, &st, perSteps.data());
            bool ok = (rc == 0 && perSteps[0] == 0 && perSteps[3] == 0 && perSteps[6] == 0);
            double worstBerr = 0.0;
            for (int c = 0; c < nrhs; ++c) {
                if (c % 3 != 0 && perSteps[c] < 2) ok = false;
                RefErrors e = ComputeReferenceErrors(n, rowPtr32.data(), colIdx.data(), vals.data(),
                                                     bMulti.data() + (size_t)c * n, solMulti.data() + (size_t)c * n);
                worstBerr = std::max(worstBerr, e.berr);
            }
            if (worstBerr > 2e-15) ok = false;
            char lbl[128], det[128];
            std::snprintf(lbl, sizeof(lbl), "Multi-RHS compaction nRhs=9 [isa=%s]", isa);
            std::snprintf(det, sizeof(det), "steps=[%d,%d,%d..] worstBerr=%.2e",
                          perSteps[0], perSteps[1], perSteps[2], worstBerr);
            CheckCond(ok, lbl, det);
        }
        unsetenv("NCS_EXTERNAL_LDL_ISA");
    }

    // ------------------------------------------------------------------------
    // Test 3: Final-Step Degradation Rollback Contract (Fixes refine.txt Bug #1)
    // ------------------------------------------------------------------------
    {
        MutableFactorClone badFac(origFac);
        for (int i = 0; i < badFac.view.n; ++i) {
            badFac.mutDiagInv[i] *= -12.0; // Unstable preconditioner: step 1 diverges ~13x (> degradeFactor=10)
        }
        std::vector<double> solZero(n, 0.0);
        {
            NcsLdlRefineOptions ro0;
            NcsLdlRefineOptions_Init(&ro0);
            ro0.maxIterRefineSteps = 0;
            ro0.numThreads = 8;
            ro0.deterministic = 1;
            solveRefineFn(&badFac.view, nullptr, b1.data(), solZero.data(), 1, &ro0, nullptr, nullptr);
        }

        for (int strat : {(int)NCS_LDL_REFINE_STRATEGY_IMPROVED, (int)NCS_LDL_REFINE_STRATEGY_LEGACY}) {
            NcsLdlRefineOptions ro;
            NcsLdlRefineOptions_Init(&ro);
            ro.maxIterRefineSteps = 1; // Critical final-step boundary where refine.txt failed to verify!
            ro.autoSkipIterRefine = 0;
            ro.strategy = strat;
            ro.numThreads = 8;
            ro.deterministic = 1;
            NcsLdlRefineStats st{};
            std::vector<double> solStep1 = b1;
            int rc = solveRefineFn(&badFac.view, &mat32, solStep1.data(), solStep1.data(), 1, &ro, &st, nullptr);
            bool bitExactRollback = (std::memcmp(solStep1.data(), solZero.data(), n * sizeof(double)) == 0);
            bool ok = (rc == 0 && st.numRollbacks == 1 && st.maxStepsPerformed == 0 && bitExactRollback);
            char lbl[128], det[128];
            std::snprintf(lbl, sizeof(lbl), "Final-step degradation rollback [strategy=%s]",
                          strat == 0 ? "improved" : "legacy");
            std::snprintf(det, sizeof(det), "rollbacks=%d steps=%d bitExactRestore=%d",
                          st.numRollbacks, st.maxStepsPerformed, (int)bitExactRollback);
            CheckCond(ok, lbl, det);
        }
    }

    // ------------------------------------------------------------------------
    // Test 4: Singular Nullspace Stagnation & Blow-up Guard (Fixes Bug #3)
    // ------------------------------------------------------------------------
    {
        const int ns = 400;
        // Build positive semidefinite Laplacian-like graph with zero row-sum (1D + ring, rank ns - 1, v_null = all-ones)
        std::vector<int32_t> sp(ns + 1, 0), sc;
        std::vector<double> sv;
        for (int i = 0; i < ns; ++i) {
            int jNext = (i + 1) % ns;
            if (i == 0) {
                sc.push_back(0);     sv.push_back(2.0);
                sc.push_back(1);     sv.push_back(-1.0);
                sc.push_back(ns - 1); sv.push_back(-1.0);
            } else if (i < ns - 1) {
                sc.push_back(i);     sv.push_back(2.0);
                sc.push_back(jNext); sv.push_back(-1.0);
            } else {
                sc.push_back(ns - 1); sv.push_back(2.0);
            }
            sp[i + 1] = (int32_t)sc.size();
        }
        std::vector<double> bs(ns, 0.0);
        for (int i = 0; i < ns; ++i) bs[i] = (i % 2 == 0) ? 1.0 : -1.0; // Orthogonal to all-ones, plus tiny drift
        bs[0] += 1e-12; // Tiny inconsistent component along nullspace

        cDirectOptions sOpts = cOpts;
        sOpts.weightedMatching = false;
        DirectSolverWrapper* sSolver = DirectSolver_new(sOpts);
        DirectSolver_double(SolverOP::Analyze, sSolver, ns, sp.data(), sc.data(), sv.data(), 0, nullptr);
        DirectSolver_double(SolverOP::Factorize, sSolver, ns, sp.data(), sc.data(), sv.data(), 0, nullptr);
        NcsLdlFactorData* sFac = nullptr;
        DirectSolver_ExportLdlFactor(sSolver, &sFac);

        NcsLdlUpperCsrMatrix sMat{ns, 0, sp.data(), nullptr, sc.data(), sv.data()};
        std::vector<double> x0(ns, 0.0), xImp(ns, 0.0);
        NcsLdlRefineOptions ro0;
        NcsLdlRefineOptions_Init(&ro0);
        ro0.maxIterRefineSteps = 0;
        solveRefineFn(sFac, nullptr, bs.data(), x0.data(), 1, &ro0, nullptr, nullptr);
        RefErrors e0 = ComputeReferenceErrors(ns, sp.data(), sc.data(), sv.data(), bs.data(), x0.data());

        NcsLdlRefineOptions roImp;
        NcsLdlRefineOptions_Init(&roImp);
        roImp.maxIterRefineSteps = 5;
        roImp.autoSkipIterRefine = 0;
        roImp.strategy = NCS_LDL_REFINE_STRATEGY_IMPROVED;
        NcsLdlRefineStats stImp{};
        solveRefineFn(sFac, &sMat, bs.data(), xImp.data(), 1, &roImp, &stImp, nullptr);
        RefErrors eImp = ComputeReferenceErrors(ns, sp.data(), sc.data(), sv.data(), bs.data(), xImp.data());

        bool bounded = (eImp.xInf <= 1.6 * std::max(1.0, e0.xInf)) && (stImp.maxStepsPerformed <= 1);
        char det[160];
        std::snprintf(det, sizeof(det), "xInf: %.3e -> %.3e, steps=%d, rollbacks=%d",
                      e0.xInf, eImp.xInf, stImp.maxStepsPerformed, stImp.numRollbacks);
        CheckCond(bounded, "Singular nullspace blow-up & stagnation guard", det);

        DirectSolver_FreeLdlExport(sFac);
        DirectSolver_delete(sSolver);
    }

    // ------------------------------------------------------------------------
    // Test 5: Real Ill-Conditioned Matrix ecology1 (Fixes Bug #2 if file present)
    // ------------------------------------------------------------------------
    {
        std::string ecoPath = FindMtxFile("ecology1");
        if (!ecoPath.empty()) {
            SymCsrMatrix eco = ReadSymmetricMtxGzToUpperCsr(ecoPath);
            cDirectOptions eOpts = cOpts;
            eOpts.numThreads = 16;
            DirectSolverWrapper* eSolver = DirectSolver_new(eOpts);
            DirectSolver_double(SolverOP::Analyze, eSolver, eco.n, eco.indptr.data(), eco.indices.data(), eco.values.data(), 0, nullptr);
            DirectSolver_double(SolverOP::Factorize, eSolver, eco.n, eco.indptr.data(), eco.indices.data(), eco.values.data(), 0, nullptr);
            NcsLdlFactorData* eFac = nullptr;
            DirectSolver_ExportLdlFactor(eSolver, &eFac);

            std::vector<double> bEco(eco.n, 1.0);
            std::vector<double> xEco(eco.n, 0.0);
            NcsLdlUpperCsrMatrix eMat{eco.n, 0, eco.indptr.data(), nullptr, eco.indices.data(), eco.values.data()};

            NcsLdlRefineOptions ro;
            NcsLdlRefineOptions_Init(&ro);
            ro.maxIterRefineSteps = 2;
            ro.autoSkipIterRefine = 0;
            ro.numThreads = 16;
            NcsLdlRefineStats st{};
            solveRefineFn(eFac, &eMat, bEco.data(), xEco.data(), 1, &ro, &st, nullptr);

            RefErrors ee = ComputeReferenceErrors(eco.n, eco.indptr.data(), eco.indices.data(), eco.values.data(), bEco.data(), xEco.data());
            char det[160];
            std::snprintf(det, sizeof(det), "steps=%d firstEta=%.2e lastEta=%.2e lastBerr=%.2e rel2=%.2e",
                          st.maxStepsPerformed, st.firstResMetric, ee.etaInf, ee.berr, ee.rel2);
            CheckCond(st.maxStepsPerformed == 0 && ee.berr < 5e-15 && ee.etaInf < 5e-15,
                      "Real ecology1 normwise-eta immediate convergence", det);

            DirectSolver_FreeLdlExport(eFac);
            DirectSolver_delete(eSolver);
        }
    }

    // ------------------------------------------------------------------------
    // Test 6: autoSkipIterRefine Contract Matrix
    // ------------------------------------------------------------------------
    {
        struct Case { int autoSkip; int nPert; int magOpt; int expSkip; };
        const Case cases[] = {
            {-1, 0, 10, 1}, // default auto: 0 pert & magOpt!=11 -> skip
            {-1, 0, 11, 0}, // default auto: magOpt==11 -> do NOT skip
            {-1, 3, 10, 0}, // default auto: nPert>0 -> do NOT skip
            { 1, 0, 11, 1}, // explicit 1: 0 pert -> skip even if magOpt==11
            { 1, 2, 10, 0}, // explicit 1: nPert>0 -> do NOT skip
            { 0, 0, 10, 0}  // explicit 0: never skip
        };
        bool allOk = true;
        for (const auto& tc : cases) {
            NcsLdlRefineOptions ro;
            NcsLdlRefineOptions_Init(&ro);
            ro.maxIterRefineSteps = 2;
            ro.autoSkipIterRefine = tc.autoSkip;
            ro.numPerturbPivots = tc.nPert;
            ro.perturbMagOption = tc.magOpt;
            ro.numThreads = 4;
            NcsLdlRefineStats st{};
            std::vector<double> solTmp(n, 0.0);
            solveRefineFn(&pertFac.view, &mat32, b1.data(), solTmp.data(), 1, &ro, &st, nullptr);
            if (st.skippedByAutoSkip != tc.expSkip) allOk = false;
            if (tc.expSkip == 1 && st.maxStepsPerformed != 0) allOk = false;
            if (tc.expSkip == 0 && st.maxStepsPerformed == 0) allOk = false;
        }
        CheckCond(allOk, "autoSkipIterRefine (-1/0/1 x perturb x magOpt=10/11)", "6/6 state transitions");
    }

    // ------------------------------------------------------------------------
    // Test 7: Deterministic Bit-Exact Parallel Iterative Refinement (memcmp == 0)
    // ------------------------------------------------------------------------
    for (const char* isa : {"avx512", "avx2", "scalar"}) {
        setenv("NCS_EXTERNAL_LDL_ISA", isa, 1);
        const int nrhs = 5;
        std::vector<double> bDet((size_t)n * nrhs);
        for (int c = 0; c < nrhs; ++c) {
            std::vector<double> xt(n);
            for (int i = 0; i < n; ++i) xt[i] = std::sin(0.31 * i + 0.7 * c);
            UpperSymmSpMV(n, rowPtr32.data(), colIdx.data(), vals.data(), xt.data(), bDet.data() + (size_t)c * n);
        }

        bool detOk = true;
        for (int th : {8, 16, 32}) {
            NcsLdlRefineOptions roDet;
            NcsLdlRefineOptions_Init(&roDet);
            roDet.maxIterRefineSteps = 2;
            roDet.autoSkipIterRefine = 0;
            roDet.numThreads = th;
            roDet.deterministic = 1;

            std::vector<double> refSol((size_t)n * nrhs, 0.0);
            NcsLdlRefineStats refSt{};
            solveRefineFn(&pertFac.view, &mat32, bDet.data(), refSol.data(), nrhs, &roDet, &refSt, nullptr);
            if (refSt.maxStepsPerformed < 2) detOk = false;

            for (int r = 0; r < 5; ++r) {
                // Interleave non-deterministic solve on shared workspace to stress self-cleaning buffers
                NcsLdlRefineOptions roNonDet = roDet;
                roNonDet.deterministic = 0;
                std::vector<double> tmpSol((size_t)n * nrhs, 0.0);
                solveRefineFn(&pertFac.view, &mat32, bDet.data(), tmpSol.data(), nrhs, &roNonDet, nullptr, nullptr);

                // Run deterministic via Channel 1 (packed context)
                std::vector<double> candSol = bDet;
                NcsLdlRefineStats candSt{};
                NcsLdlRefineContextExt ext{NCS_LDL_REFINE_EXT_MAGIC, NCS_LDL_REFINE_EXT_VERSION, &mat64, &roDet, &candSt, nullptr};
                NcsLdlBackSolveContext bctx{};
                NcsLdlPackRefineContext(&bctx, th, 1, &ext);
                backsolveFn(&pertFac.view, candSol.data(), nrhs, &bctx);

                if (std::memcmp(refSol.data(), candSol.data(), refSol.size() * sizeof(double)) != 0) {
                    detOk = false;
                }
            }
        }
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "Bit-exact deterministic refine th={8,16,32} nRhs=5 [isa=%s]", isa);
        CheckCond(detOk, lbl, "memcmp == 0 across Ch1/Ch2 & int32/int64");
    }
    unsetenv("NCS_EXTERNAL_LDL_ISA");

    DirectSolver_FreeLdlExport(origFac);
    DirectSolver_delete(solver);
    dlclose(handle);

    std::printf("\n=== v4 Portable & Iterative Refinement Test Summary: %d PASS, %d FAIL ===\n", gPass, gFail);
    return (gFail == 0) ? 0 : 1;
}
