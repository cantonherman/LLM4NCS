#include "NcsLdlExtRefine.h"
#include "NCSDirectSolverWrapper.h"
#include "mtx_reader.hpp"

#include <dlfcn.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace NCS::DIRECT;

static void DeduplicateUpperCsr(SymCsrMatrix& mat) {
    bool hasDup = false;
    for (int i = 0; i < mat.n && !hasDup; ++i) {
        long long beg = mat.indptr64[i], end = mat.indptr64[i + 1];
        for (long long k = beg + 1; k < end; ++k) {
            if (mat.indices[k] == mat.indices[k - 1]) {
                hasDup = true;
                break;
            }
        }
    }
    if (!hasDup) return;

    std::vector<long long> newPtr64(mat.n + 1, 0);
    std::vector<int> newIdx;
    std::vector<double> newVal;
    newIdx.reserve(mat.nnz);
    newVal.reserve(mat.nnz);

    for (int i = 0; i < mat.n; ++i) {
        long long beg = mat.indptr64[i], end = mat.indptr64[i + 1];
        for (long long k = beg; k < end; ++k) {
            int col = mat.indices[k];
            double val = mat.values[k];
            if (newIdx.size() > (size_t)newPtr64[i] && newIdx.back() == col) {
                newVal.back() += val;
            } else {
                newIdx.push_back(col);
                newVal.push_back(val);
            }
        }
        newPtr64[i + 1] = (long long)newIdx.size();
    }
    mat.nnz = newPtr64[mat.n];
    mat.indptr64 = std::move(newPtr64);
    mat.indices = std::move(newIdx);
    mat.values = std::move(newVal);
    if (mat.nnz <= 2147483647LL) {
        mat.indptr.resize(mat.n + 1);
        for (int i = 0; i <= mat.n; ++i) mat.indptr[i] = (int)mat.indptr64[i];
    }
}

static void SymUpperSpMV(const SymCsrMatrix& mat, int nrhs, const double* x, double* b) {
    const int n = mat.n;
    for (int c = 0; c < nrhs; ++c) {
        const double* xc = x + (size_t)c * n;
        double* bc = b + (size_t)c * n;
        std::fill(bc, bc + n, 0.0);
        for (int i = 0; i < n; ++i) {
            double sum = bc[i];
            const double xi = xc[i];
            long long beg = mat.indptr64[i], end = mat.indptr64[i + 1];
            for (long long k = beg; k < end; ++k) {
                int j = mat.indices[k];
                double v = mat.values[k];
                if (j == i) {
                    sum += v * xi;
                } else if (j > i) {
                    sum += v * xc[j];
                    bc[j] += v * xi;
                }
            }
            bc[i] = sum;
        }
    }
}

struct AccuracyMetrics {
    double etaInf = 0.0;
    double berr = 0.0;
    double rel2 = 0.0;
};

static AccuracyMetrics EvaluateAccuracy(const SymCsrMatrix& mat, int nrhs,
                                        const double* x, const double* b, double aInfNorm) {
    const int n = mat.n;
    std::vector<double> ax((size_t)n * nrhs, 0.0);
    std::vector<double> absAx((size_t)n * nrhs, 0.0);

    for (int c = 0; c < nrhs; ++c) {
        const double* xc = x + (size_t)c * n;
        double* axc = ax.data() + (size_t)c * n;
        double* abac = absAx.data() + (size_t)c * n;
        for (int i = 0; i < n; ++i) {
            const double xi = xc[i];
            const double axi = std::abs(xi);
            double sAx = axc[i], sAbs = abac[i];
            long long beg = mat.indptr64[i], end = mat.indptr64[i + 1];
            for (long long k = beg; k < end; ++k) {
                int j = mat.indices[k];
                double v = mat.values[k];
                double av = std::abs(v);
                if (j == i) {
                    sAx += v * xi;
                    sAbs += av * axi;
                } else if (j > i) {
                    sAx += v * xc[j];
                    sAbs += av * std::abs(xc[j]);
                    axc[j] += v * xi;
                    abac[j] += av * axi;
                }
            }
            axc[i] = sAx;
            abac[i] = sAbs;
        }
    }

    AccuracyMetrics out{};
    for (int c = 0; c < nrhs; ++c) {
        double xInf = 0.0, bInf = 0.0, rInf = 0.0, sqR = 0.0, sqB = 0.0, cBerr = 0.0;
        const double* xc = x + (size_t)c * n;
        const double* bc = b + (size_t)c * n;
        const double* axc = ax.data() + (size_t)c * n;
        const double* abac = absAx.data() + (size_t)c * n;
        for (int i = 0; i < n; ++i) {
            const double ri = bc[i] - axc[i];
            const double ari = std::abs(ri);
            xInf = std::max(xInf, std::abs(xc[i]));
            bInf = std::max(bInf, std::abs(bc[i]));
            rInf = std::max(rInf, ari);
            sqR += ri * ri;
            sqB += bc[i] * bc[i];
            const double denom = abac[i] + std::abs(bc[i]);
            if (denom > 1e-300) {
                cBerr = std::max(cBerr, ari / denom);
            }
        }
        const double etaDenom = aInfNorm * xInf + bInf;
        const double eta = (etaDenom > 0.0) ? (rInf / etaDenom) : 0.0;
        const double r2 = (sqB > 0.0) ? std::sqrt(sqR / sqB) : std::sqrt(sqR);
        out.etaInf = std::max(out.etaInf, eta);
        out.berr = std::max(out.berr, cBerr);
        out.rel2 = std::max(out.rel2, r2);
    }
    return out;
}

static double ComputeMatrixInfNorm(const SymCsrMatrix& mat) {
    std::vector<double> rowSum(mat.n, 0.0);
    for (int i = 0; i < mat.n; ++i) {
        long long beg = mat.indptr64[i], end = mat.indptr64[i + 1];
        for (long long k = beg; k < end; ++k) {
            int j = mat.indices[k];
            double av = std::abs(mat.values[k]);
            if (j == i) rowSum[i] += av;
            else if (j > i) { rowSum[i] += av; rowSum[j] += av; }
        }
    }
    double norm = 0.0;
    for (double v : rowSum) norm = std::max(norm, v);
    return norm;
}

struct MatrixEntry {
    std::string idName;
    std::string category;
    int csvRefSteps = 0;
    std::string shortName;
    std::string path;
    long long expectedFacNz = 0;
};

static std::vector<MatrixEntry> LoadMatrixList(const std::string& ldl30Csv, const std::string& indexCsv) {
    std::vector<std::pair<std::string, std::string>> nameToPath;
    {
        std::ifstream ifs(indexCsv);
        std::string line;
        std::getline(ifs, line);
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            auto comma = line.find(',');
            if (comma != std::string::npos) {
                nameToPath.emplace_back(line.substr(0, comma), line.substr(comma + 1));
            }
        }
    }
    std::vector<MatrixEntry> out;
    std::ifstream ifs(ldl30Csv);
    std::string line;
    std::getline(ifs, line);
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string idName, cat, refSteps, sN, sNnz, sFacNz;
        std::getline(ss, idName, ',');
        std::getline(ss, cat, ',');
        std::getline(ss, refSteps, ',');
        std::getline(ss, sN, ',');
        std::getline(ss, sNnz, ',');
        std::getline(ss, sFacNz, ',');

        auto us = idName.find('_');
        std::string shortName = (us != std::string::npos) ? idName.substr(us + 1) : idName;
        for (auto& kv : nameToPath) {
            if (kv.first == shortName) {
                out.push_back({idName, cat, std::atoi(refSteps.c_str()), shortName, kv.second, std::atoll(sFacNz.c_str())});
                break;
            }
        }
    }
    return out;
}

static double MedianOf(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    std::string mode = "isa"; // "isa" or "refine"
    std::string soPath = "/home/lx/backsolve_refac/libncs_ext_backsolve.so";
    std::string ldlCsv = "/data/lx/backsolve_bench/LDL30.csv";
    std::string indexCsv = "/data/shared/datasets/SuiteSparse/LDL30_index.csv";
    std::string outCsv = "bench_v4_out.csv";
    std::string onlyName = "";
    int nrhs = 1;
    int rounds = 7;
    int factThreads = 32;
    bool appendCsv = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--so" && i + 1 < argc) soPath = argv[++i];
        else if (arg == "--ldl_csv" && i + 1 < argc) ldlCsv = argv[++i];
        else if (arg == "--out" && i + 1 < argc) outCsv = argv[++i];
        else if (arg == "--only" && i + 1 < argc) onlyName = argv[++i];
        else if (arg == "--nrhs" && i + 1 < argc) nrhs = std::atoi(argv[++i]);
        else if (arg == "--rounds" && i + 1 < argc) rounds = std::atoi(argv[++i]);
        else if (arg == "--fact_threads" && i + 1 < argc) factThreads = std::atoi(argv[++i]);
        else if (arg == "--append") appendCsv = true;
    }

    void* handle = dlopen(soPath.c_str(), RTLD_NOW);
    if (!handle) {
        std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 1;
    }
    auto backsolveFn = reinterpret_cast<NcsLdlExternalBackSolveFn>(dlsym(handle, NCS_LDL_EXTERNAL_BACKSOLVE_SYMBOL));
    auto solveRefineFn = reinterpret_cast<NcsLdlExternalSolveRefineFn>(dlsym(handle, NCS_LDL_EXTERNAL_SOLVE_REFINE_SYMBOL));
    if (!backsolveFn || !solveRefineFn) {
        std::fprintf(stderr, "dlsym failed: %s\n", dlerror());
        return 1;
    }

    auto entries = LoadMatrixList(ldlCsv, indexCsv);
    bool writeHeader = !appendCsv;
    if (appendCsv) {
        std::ifstream chk(outCsv);
        if (!chk.good() || chk.peek() == std::ifstream::traits_type::eof()) writeHeader = true;
    }
    FILE* csvFp = std::fopen(outCsv.c_str(), appendCsv ? "a" : "w");

    if (csvFp && writeHeader) {
        if (mode == "isa") {
            std::fprintf(csvFp, "matrix,n,nFacNz,nSup,nRhs,threads,t_nat_ms,t_avx512_ms,t_avx2_ms,t_scalar_ms,spd_avx512,spd_avx2,spd_scalar,eta_avx512,eta_avx2,eta_scalar,pass\n");
        } else {
            std::fprintf(csvFp, "matrix,category,n,nnz,nFacNz,nPerturb,nRhs,threads,"
                                "t_nat_bs0_ms,t_ext_bs0_ms,"
                                "t_nat_ir2_ms,nat_steps,nat_eta,nat_berr,"
                                "t_ext_leg2_ms,leg_steps,leg_eta,leg_berr,"
                                "t_ext_imp_ms,imp_steps,imp_rollbacks,imp_eta,imp_berr,"
                                "spd_leg2_vs_nat,spd_imp_vs_nat\n");
        }
        std::fflush(csvFp);
    }

    std::vector<int> threadList = {8, 16, 32};

    for (const auto& entry : entries) {
        if (!onlyName.empty() && entry.shortName != onlyName && entry.idName != onlyName) continue;

        SymCsrMatrix mat = ReadSymmetricMtxGzToUpperCsr(entry.path);
        DeduplicateUpperCsr(mat);
        const double aInfNorm = ComputeMatrixInfNorm(mat);

        std::vector<double> xTrue((size_t)mat.n * nrhs);
        for (int c = 0; c < nrhs; ++c) {
            for (int i = 0; i < mat.n; ++i) {
                xTrue[(size_t)c * mat.n + i] = 1.0 + 0.01 * ((i + 3 * c) % 17);
            }
        }
        std::vector<double> b((size_t)mat.n * nrhs, 0.0);
        SymUpperSpMV(mat, nrhs, xTrue.data(), b.data());
        std::vector<double>().swap(xTrue);

        omp_set_num_threads(factThreads);
        int usedPerturbMode = 10;
        cDirectOptions opts{};
        opts.matType = NCS::MatType::REAL_SYMMETRIC_INDEFINITE;
        opts.method = Method::SUPERNODAL;
        opts.dataType = DataType::DOUBLE;
        opts.weightedMatching = (mode == "refine");
        opts.stableOrdering = true;
        opts.maxIterRefineSteps = (mode == "refine") ? 2 : 0;
        opts.autoSkipIterRefine = (mode == "refine") ? 0 : -1;
        opts.iterRefineThreshold = 1e-20;
        opts.perturbMagOption = usedPerturbMode;
        opts.numThreads = factThreads;

        DirectSolverWrapper* solver = DirectSolver_new(opts);
        if (DirectSolver_double(SolverOP::Analyze, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 0, nullptr) != RetCode::SUCCESS) {
            std::fprintf(stderr, "Analyze failed on %s\n", entry.idName.c_str());
            DirectSolver_delete(solver);
            continue;
        }
        RetCode rcF = DirectSolver_double(SolverOP::Factorize, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 0, nullptr);
        if (rcF != RetCode::SUCCESS) {
            usedPerturbMode = 12;
            opts.perturbMagOption = 12;
            DirectSolver_SetOptions(solver, &opts);
            rcF = DirectSolver_double(SolverOP::Factorize, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 0, nullptr);
        }
        if (rcF != RetCode::SUCCESS) {
            std::fprintf(stderr, "Factorize failed on %s\n", entry.idName.c_str());
            DirectSolver_delete(solver);
            continue;
        }

        cStats factSt{};
        DirectSolver_GetStats(solver, DataType::DOUBLE, &factSt);
        NcsLdlFactorData* fac = nullptr;
        if (DirectSolver_ExportLdlFactor(solver, &fac) != RetCode::SUCCESS || !fac) {
            std::fprintf(stderr, "ExportLdlFactor failed on %s\n", entry.idName.c_str());
            DirectSolver_delete(solver);
            continue;
        }

        NcsLdlUpperCsrMatrix extMat{
            mat.n,
            mat.indptr.empty() ? 1 : 0,
            mat.indptr.empty() ? nullptr : mat.indptr.data(),
            mat.indptr.empty() ? reinterpret_cast<const int64_t*>(mat.indptr64.data()) : nullptr,
            mat.indices.data(),
            mat.values.data()
        };

        std::vector<double> xWork((size_t)mat.n * nrhs);

        if (mode == "isa") {
            for (int th : threadList) {
                omp_set_num_threads(th);
                opts.numThreads = th;
                opts.maxIterRefineSteps = 0;
                DirectSolver_SetOptions(solver, &opts);
                DirectSolver_ClearExternalLdlBackSolve(solver);

                // Native 0-step warmup + rounds
                std::memcpy(xWork.data(), b.data(), b.size() * sizeof(double));
                DirectSolver_double(SolverOP::BackSolve, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), nrhs, xWork.data());
                AccuracyMetrics accNat = EvaluateAccuracy(mat, nrhs, xWork.data(), b.data(), aInfNorm);

                std::vector<double> tNat(rounds);
                for (int r = 0; r < rounds; ++r) {
                    std::memcpy(xWork.data(), b.data(), b.size() * sizeof(double));
                    auto t0 = std::chrono::steady_clock::now();
                    DirectSolver_double(SolverOP::BackSolve, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), nrhs, xWork.data());
                    auto t1 = std::chrono::steady_clock::now();
                    tNat[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
                }

                auto benchExtIsa = [&](const char* isaName, AccuracyMetrics& accOut) -> double {
                    setenv("NCS_EXTERNAL_LDL_ISA", isaName, 1);
                    NcsLdlBackSolveContext ctx{};
                    ctx.numThreads = th;
                    std::memcpy(xWork.data(), b.data(), b.size() * sizeof(double));
                    backsolveFn(fac, xWork.data(), nrhs, &ctx);
                    accOut = EvaluateAccuracy(mat, nrhs, xWork.data(), b.data(), aInfNorm);

                    std::vector<double> times(rounds);
                    for (int r = 0; r < rounds; ++r) {
                        std::memcpy(xWork.data(), b.data(), b.size() * sizeof(double));
                        auto t0 = std::chrono::steady_clock::now();
                        backsolveFn(fac, xWork.data(), nrhs, &ctx);
                        auto t1 = std::chrono::steady_clock::now();
                        times[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    }
                    unsetenv("NCS_EXTERNAL_LDL_ISA");
                    return MedianOf(times);
                };

                AccuracyMetrics acc512{}, acc2{}, accSc{};
                double medNat = MedianOf(tNat);
                double med512 = benchExtIsa("avx512", acc512);
                double med2   = benchExtIsa("avx2", acc2);
                double medSc  = benchExtIsa("scalar", accSc);

                double tol = std::max(10.0 * accNat.etaInf, 1e-12);
                bool pass = (acc512.etaInf <= tol && acc2.etaInf <= tol && accSc.etaInf <= tol);

                std::printf("ISA %-22s nrhs=%2d th=%2d | nat=%.3fms | avx512=%.3fms(%.2fx) avx2=%.3fms(%.2fx) scalar=%.3fms(%.2fx) | %s\n",
                            entry.idName.c_str(), nrhs, th, medNat,
                            med512, medNat / med512, med2, medNat / med2, medSc, medNat / medSc,
                            pass ? "PASS" : "FAIL");
                std::fflush(stdout);

                if (csvFp) {
                    std::fprintf(csvFp, "%s,%d,%lld,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4e,%.4e,%.4e,%d\n",
                                 entry.idName.c_str(), fac->n, (long long)fac->nFacNz, fac->nSup, nrhs, th,
                                 medNat, med512, med2, medSc,
                                 medNat / med512, medNat / med2, medNat / medSc,
                                 acc512.etaInf, acc2.etaInf, accSc.etaInf, pass ? 1 : 0);
                    std::fflush(csvFp);
                }
            }
        } else {
            // Refine benchmark mode
            for (int th : threadList) {
                omp_set_num_threads(th);

                // 1. 0-step baseline (Native vs Ext)
                opts.numThreads = th;
                opts.maxIterRefineSteps = 0;
                DirectSolver_SetOptions(solver, &opts);
                DirectSolver_ClearExternalLdlBackSolve(solver);

                std::memcpy(xWork.data(), b.data(), b.size() * sizeof(double));
                DirectSolver_double(SolverOP::BackSolve, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), nrhs, xWork.data());
                std::vector<double> tNat0(rounds);
                for (int r = 0; r < rounds; ++r) {
                    std::memcpy(xWork.data(), b.data(), b.size() * sizeof(double));
                    auto t0 = std::chrono::steady_clock::now();
                    DirectSolver_double(SolverOP::BackSolve, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), nrhs, xWork.data());
                    auto t1 = std::chrono::steady_clock::now();
                    tNat0[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
                }

                NcsLdlBackSolveContext ctx0{};
                ctx0.numThreads = th;
                std::memcpy(xWork.data(), b.data(), b.size() * sizeof(double));
                backsolveFn(fac, xWork.data(), nrhs, &ctx0);
                std::vector<double> tExt0(rounds);
                for (int r = 0; r < rounds; ++r) {
                    std::memcpy(xWork.data(), b.data(), b.size() * sizeof(double));
                    auto t0 = std::chrono::steady_clock::now();
                    backsolveFn(fac, xWork.data(), nrhs, &ctx0);
                    auto t1 = std::chrono::steady_clock::now();
                    tExt0[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
                }

                // 2. Native Solve + Iterative Refinement (maxSteps=2, autoSkip=0, thresh=1e-20)
                opts.maxIterRefineSteps = 2;
                opts.autoSkipIterRefine = 0;
                opts.iterRefineThreshold = 1e-20;
                DirectSolver_SetOptions(solver, &opts);

                std::memcpy(xWork.data(), b.data(), b.size() * sizeof(double));
                DirectSolver_double(SolverOP::BackSolve, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), nrhs, xWork.data());
                cStats natIrSt{};
                DirectSolver_GetStats(solver, DataType::DOUBLE, &natIrSt);
                AccuracyMetrics accNatIr = EvaluateAccuracy(mat, nrhs, xWork.data(), b.data(), aInfNorm);

                std::vector<double> tNatIr(rounds);
                for (int r = 0; r < rounds; ++r) {
                    std::memcpy(xWork.data(), b.data(), b.size() * sizeof(double));
                    auto t0 = std::chrono::steady_clock::now();
                    DirectSolver_double(SolverOP::BackSolve, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), nrhs, xWork.data());
                    auto t1 = std::chrono::steady_clock::now();
                    tNatIr[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
                }

                // 3. External Solve + Iterative Refinement (LEGACY 2-step: identical threshold 1e-20)
                NcsLdlRefineOptions roLeg;
                NcsLdlRefineOptions_Init(&roLeg);
                roLeg.maxIterRefineSteps = 2;
                roLeg.autoSkipIterRefine = 0;
                roLeg.iterRefineThreshold = 1e-20;
                roLeg.berrThreshold = 1e-20;
                roLeg.strategy = NCS_LDL_REFINE_STRATEGY_LEGACY;
                roLeg.numThreads = th;
                NcsLdlRefineStats stLeg{};
                solveRefineFn(fac, &extMat, b.data(), xWork.data(), nrhs, &roLeg, &stLeg, nullptr);
                AccuracyMetrics accLeg = EvaluateAccuracy(mat, nrhs, xWork.data(), b.data(), aInfNorm);

                std::vector<double> tExtLeg(rounds);
                for (int r = 0; r < rounds; ++r) {
                    auto t0 = std::chrono::steady_clock::now();
                    solveRefineFn(fac, &extMat, b.data(), xWork.data(), nrhs, &roLeg, &stLeg, nullptr);
                    auto t1 = std::chrono::steady_clock::now();
                    tExtLeg[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
                }

                // 4. External Solve + Iterative Refinement (IMPROVED default strategy, autoSkip=0)
                NcsLdlRefineOptions roImp;
                NcsLdlRefineOptions_Init(&roImp);
                roImp.maxIterRefineSteps = 2;
                roImp.autoSkipIterRefine = 0;
                roImp.numPerturbPivots = factSt.numPerturbPivots;
                roImp.perturbMagOption = usedPerturbMode;
                roImp.strategy = NCS_LDL_REFINE_STRATEGY_IMPROVED;
                roImp.numThreads = th;
                NcsLdlRefineStats stImp{};
                solveRefineFn(fac, &extMat, b.data(), xWork.data(), nrhs, &roImp, &stImp, nullptr);
                AccuracyMetrics accImp = EvaluateAccuracy(mat, nrhs, xWork.data(), b.data(), aInfNorm);

                std::vector<double> tExtImp(rounds);
                for (int r = 0; r < rounds; ++r) {
                    auto t0 = std::chrono::steady_clock::now();
                    solveRefineFn(fac, &extMat, b.data(), xWork.data(), nrhs, &roImp, &stImp, nullptr);
                    auto t1 = std::chrono::steady_clock::now();
                    tExtImp[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
                }

                double medNat0 = MedianOf(tNat0), medExt0 = MedianOf(tExt0);
                double medNatIr = MedianOf(tNatIr);
                double medExtLeg = MedianOf(tExtLeg);
                double medExtImp = MedianOf(tExtImp);
                double spdLeg = medNatIr / std::max(1e-6, medExtLeg);
                double spdImp = medNatIr / std::max(1e-6, medExtImp);

                std::printf("REF %-22s th=%2d nPert=%5d | NatIR=%.3fms(st=%d,eta=%.2e) | ExtLeg=%.3fms(st=%d,%.2fx) | ExtImp=%.3fms(st=%d,rb=%d,eta=%.2e,berr=%.2e,%.2fx)\n",
                            entry.idName.c_str(), th, factSt.numPerturbPivots,
                            medNatIr, natIrSt.numIterRefineSteps, accNatIr.etaInf,
                            medExtLeg, stLeg.maxStepsPerformed, spdLeg,
                            medExtImp, stImp.maxStepsPerformed, stImp.numRollbacks, accImp.etaInf, accImp.berr, spdImp);
                std::fflush(stdout);

                if (csvFp) {
                    std::fprintf(csvFp, "%s,%s,%d,%lld,%lld,%d,%d,%d,"
                                        "%.4f,%.4f,"
                                        "%.4f,%d,%.4e,%.4e,"
                                        "%.4f,%d,%.4e,%.4e,"
                                        "%.4f,%d,%d,%.4e,%.4e,"
                                        "%.4f,%.4f\n",
                                 entry.idName.c_str(), entry.category.c_str(),
                                 mat.n, (long long)mat.nnz, (long long)fac->nFacNz, factSt.numPerturbPivots, nrhs, th,
                                 medNat0, medExt0,
                                 medNatIr, natIrSt.numIterRefineSteps, accNatIr.etaInf, accNatIr.berr,
                                 medExtLeg, stLeg.maxStepsPerformed, accLeg.etaInf, accLeg.berr,
                                 medExtImp, stImp.maxStepsPerformed, stImp.numRollbacks, accImp.etaInf, accImp.berr,
                                 spdLeg, spdImp);
                    std::fflush(csvFp);
                }
            }
        }

        DirectSolver_FreeLdlExport(fac);
        DirectSolver_delete(solver);
    }

    if (csvFp) std::fclose(csvFp);
    dlclose(handle);
    return 0;
}
