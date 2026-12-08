/*
 * Portable dual-metric benchmark & verification harness for NCSolver LDL^T BackSolve (v5.0).
 * Measures BOTH:
 *   1) Steady-state solve latency (same factor, repeated solves, median)
 *   2) First-solve latency immediately after re-Factorize (symbolic plan reuse test)
 * Zero hardcoded paths; all inputs passed via CLI arguments or environment variables.
 *
 * Build example:
 *   g++ -std=c++17 -O3 -Wall -Wextra -Werror -pthread -fopenmp \
 *       -I"${NCS_ROOT}/include" -I. benchmark_v5_dual.cpp \
 *       -L"${NCS_ROOT}/lib" -Wl,-rpath,"${NCS_ROOT}/lib" \
 *       -lNCSolver -ldl -lz -o benchmark_v5_dual
 */

#include "NCSDirectSolverWrapper.h"
#include "NcsLdlFactorExport.h"
#include "mtx_reader.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace NCS::DIRECT;

namespace {

using Clock = std::chrono::steady_clock;

double ElapsedMs(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double Median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t m = v.size() / 2;
    return (v.size() % 2 == 1) ? v[m] : 0.5 * (v[m - 1] + v[m]);
}

void DeduplicateUpperCsr(SymCsrMatrix& mat) {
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
    newIdx.reserve(mat.indices.size());
    newVal.reserve(mat.values.size());
    for (int i = 0; i < mat.n; ++i) {
        long long beg = mat.indptr64[i], end = mat.indptr64[i + 1];
        for (long long k = beg; k < end; ++k) {
            if (!newIdx.empty() && (long long)newIdx.size() > newPtr64[i] && newIdx.back() == mat.indices[k]) {
                newVal.back() += mat.values[k];
            } else {
                newIdx.push_back(mat.indices[k]);
                newVal.push_back(mat.values[k]);
            }
        }
        newPtr64[i + 1] = (long long)newIdx.size();
    }
    mat.indptr64.swap(newPtr64);
    mat.indices.swap(newIdx);
    mat.values.swap(newVal);
    mat.indptr.resize(mat.n + 1);
    for (int i = 0; i <= mat.n; ++i) mat.indptr[i] = (int)mat.indptr64[i];
    mat.nnz = (int64_t)mat.values.size();
}

void ComputeAxSymUpper(const SymCsrMatrix& mat, int nRhs,
                       const std::vector<double>& x, std::vector<double>& y) {
    const int n = mat.n;
    y.assign((size_t)n * (size_t)nRhs, 0.0);
    for (int c = 0; c < nRhs; ++c) {
        const double* xc = x.data() + (size_t)c * (size_t)n;
        double* yc = y.data() + (size_t)c * (size_t)n;
        for (int i = 0; i < n; ++i) {
            double xi = xc[i];
            double sum = 0.0;
            for (long long p = mat.indptr64[i]; p < mat.indptr64[i + 1]; ++p) {
                int j = mat.indices[p];
                double aij = mat.values[p];
                sum += aij * xc[j];
                if (j != i) yc[j] += aij * xi;
            }
            yc[i] += sum;
        }
    }
}

double MaxRelResidual(const SymCsrMatrix& mat, int nRhs,
                      const std::vector<double>& b, const std::vector<double>& x) {
    std::vector<double> ax;
    ComputeAxSymUpper(mat, nRhs, x, ax);
    double maxRel = 0.0;
    const int n = mat.n;
    for (int c = 0; c < nRhs; ++c) {
        double num = 0.0, den = 0.0;
        const size_t off = (size_t)c * (size_t)n;
        for (int i = 0; i < n; ++i) {
            double r = ax[off + i] - b[off + i];
            num += r * r;
            den += b[off + i] * b[off + i];
        }
        double rel = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
        if (rel > maxRel) maxRel = rel;
    }
    return maxRel;
}

void PrintUsage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --matrix <path.mtx[.gz]> [--name <label>] --so <ext.so>\n"
        "          [--threads <T>] [--nrhs <K>] [--rounds <R>] [--refac_rounds <F>]\n"
        "          [--det 0|1] [--header 0|1]\n", prog);
}

} // namespace

int main(int argc, char** argv) {
    std::string matrixPath;
    std::string name;
    std::string soPath;
    int threads = 16;
    int nRhs = 1;
    int rounds = 7;
    int refacRounds = 3;
    int det = 0;
    int printHeader = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nextVal = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--matrix") matrixPath = nextVal("--matrix");
        else if (a == "--name") name = nextVal("--name");
        else if (a == "--so") soPath = nextVal("--so");
        else if (a == "--threads") threads = std::atoi(nextVal("--threads").c_str());
        else if (a == "--nrhs") nRhs = std::atoi(nextVal("--nrhs").c_str());
        else if (a == "--rounds") rounds = std::atoi(nextVal("--rounds").c_str());
        else if (a == "--refac_rounds") refacRounds = std::atoi(nextVal("--refac_rounds").c_str());
        else if (a == "--det") det = std::atoi(nextVal("--det").c_str());
        else if (a == "--header") printHeader = std::atoi(nextVal("--header").c_str());
        else {
            PrintUsage(argv[0]);
            return 2;
        }
    }

    if (matrixPath.empty() || soPath.empty()) {
        PrintUsage(argv[0]);
        return 2;
    }
    if (name.empty()) {
        size_t pos = matrixPath.find_last_of("/\\");
        name = (pos == std::string::npos) ? matrixPath : matrixPath.substr(pos + 1);
    }

    if (det) setenv("NCS_EXTERNAL_LDL_DETERMINISTIC", "1", 1);
    else unsetenv("NCS_EXTERNAL_LDL_DETERMINISTIC");

    void* handle = dlopen(soPath.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        std::fprintf(stderr, "[ERROR] dlopen(%s) failed: %s\n", soPath.c_str(), dlerror());
        return 1;
    }
    auto backsolveFn = reinterpret_cast<NcsLdlExternalBackSolveFn>(dlsym(handle, NCS_LDL_EXTERNAL_BACKSOLVE_SYMBOL));
    if (!backsolveFn) {
        std::fprintf(stderr, "[ERROR] dlsym(%s) failed\n", NCS_LDL_EXTERNAL_BACKSOLVE_SYMBOL);
        dlclose(handle);
        return 1;
    }

    if (printHeader) {
        std::printf("name,n,nnz_upper,threads,nrhs,det,native_steady_ms,ext_steady_ms,speedup_steady,"
                    "native_refac1_ms,ext_refac1_ms,speedup_refac1,native_relres,ext_relres,det_bit_exact\n");
    }

    SymCsrMatrix mat = ReadSymmetricMtxGzToUpperCsr(matrixPath);
    DeduplicateUpperCsr(mat);
    const int n = mat.n;

    std::vector<double> xTrue((size_t)n * (size_t)nRhs);
    for (int c = 0; c < nRhs; ++c) {
        for (int i = 0; i < n; ++i) {
            xTrue[(size_t)c * (size_t)n + i] = std::sin(0.013 * (i + 1) + 0.37 * (c + 1));
        }
    }
    std::vector<double> rhs;
    ComputeAxSymUpper(mat, nRhs, xTrue, rhs);

    cDirectOptions opts{};
    opts.matType = NCS::MatType::REAL_SYMMETRIC_INDEFINITE;
    opts.method = Method::SUPERNODAL;
    opts.dataType = DataType::DOUBLE;
    opts.stableOrdering = true;
    opts.maxIterRefineSteps = 0;
    opts.autoSkipIterRefine = -1;
    opts.perturbMagOption = 10;
    opts.numThreads = threads;
    opts.deterministicParallel = (det != 0);

    DirectSolverWrapper* solver = DirectSolver_new(opts);
    if (!solver) {
        std::fprintf(stderr, "[ERROR] DirectSolver_new failed\n");
        dlclose(handle);
        return 1;
    }

    if (DirectSolver_double(SolverOP::Analyze, solver, mat.n, mat.indptr.data(),
                            mat.indices.data(), mat.values.data(), 0, nullptr) != RetCode::SUCCESS) {
        std::fprintf(stderr, "[ERROR] Analyze failed on %s\n", name.c_str());
        DirectSolver_delete(solver);
        dlclose(handle);
        return 1;
    }

    RetCode rcF = DirectSolver_double(SolverOP::Factorize, solver, mat.n, mat.indptr.data(),
                                      mat.indices.data(), mat.values.data(), 0, nullptr);
    if (rcF != RetCode::SUCCESS) {
        opts.perturbMagOption = 12;
        DirectSolver_SetOptions(solver, &opts);
        rcF = DirectSolver_double(SolverOP::Factorize, solver, mat.n, mat.indptr.data(),
                                  mat.indices.data(), mat.values.data(), 0, nullptr);
        if (rcF != RetCode::SUCCESS) {
            std::fprintf(stderr, "[ERROR] Factorize failed on %s\n", name.c_str());
            DirectSolver_delete(solver);
            dlclose(handle);
            return 1;
        }
    }

    NcsLdlFactorData* fac = nullptr;
    if (DirectSolver_ExportLdlFactor(solver, &fac) != RetCode::SUCCESS || !fac) {
        std::fprintf(stderr, "[ERROR] ExportLdlFactor failed on %s\n", name.c_str());
        DirectSolver_delete(solver);
        dlclose(handle);
        return 1;
    }

    NcsLdlBackSolveContext ctx{};
    ctx.numThreads = threads;

    std::vector<double> xWork = rhs;
    // Warmup Native
    DirectSolver_ClearExternalLdlBackSolve(solver);
    DirectSolver_double(SolverOP::BackSolve, solver, mat.n, mat.indptr.data(),
                        mat.indices.data(), mat.values.data(), nRhs, xWork.data());
    double natRelRes = MaxRelResidual(mat, nRhs, rhs, xWork);

    // Steady Native
    std::vector<double> natSteadyTimes;
    natSteadyTimes.reserve((size_t)rounds);
    for (int r = 0; r < rounds; ++r) {
        xWork = rhs;
        auto t0 = Clock::now();
        DirectSolver_double(SolverOP::BackSolve, solver, mat.n, mat.indptr.data(),
                            mat.indices.data(), mat.values.data(), nRhs, xWork.data());
        auto t1 = Clock::now();
        natSteadyTimes.push_back(ElapsedMs(t0, t1));
    }
    double natSteadyMs = Median(natSteadyTimes);

    // Warmup External (builds initial SymbolicPlan + thread pool)
    xWork = rhs;
    if (backsolveFn(fac, xWork.data(), nRhs, &ctx) != NCS_LDL_RETCODE_SUCCESS) {
        std::fprintf(stderr, "[ERROR] External backsolve warmup failed on %s\n", name.c_str());
        DirectSolver_FreeLdlExport(fac);
        DirectSolver_delete(solver);
        dlclose(handle);
        return 1;
    }
    double extRelRes = MaxRelResidual(mat, nRhs, rhs, xWork);

    // Steady External + deterministic bit-exact check
    std::vector<double> extSteadyTimes;
    extSteadyTimes.reserve((size_t)rounds);
    std::vector<double> refSol;
    int detExact = 1;
    for (int r = 0; r < rounds; ++r) {
        xWork = rhs;
        auto t0 = Clock::now();
        int rc = backsolveFn(fac, xWork.data(), nRhs, &ctx);
        auto t1 = Clock::now();
        if (rc != NCS_LDL_RETCODE_SUCCESS) {
            std::fprintf(stderr, "[ERROR] External backsolve failed on %s\n", name.c_str());
            DirectSolver_FreeLdlExport(fac);
            DirectSolver_delete(solver);
            dlclose(handle);
            return 1;
        }
        extSteadyTimes.push_back(ElapsedMs(t0, t1));
        if (det) {
            if (r == 0) refSol = xWork;
            else if (std::memcmp(refSol.data(), xWork.data(), xWork.size() * sizeof(double)) != 0) {
                detExact = 0;
            }
        }
    }
    double extSteadyMs = Median(extSteadyTimes);
    DirectSolver_FreeLdlExport(fac);

    // Re-Factorize First-Solve benchmark (measures SymbolicPlan reuse on fresh Factorize!)
    std::vector<double> natRefac1Times, extRefac1Times;
    for (int f = 0; f < refacRounds; ++f) {
        DirectSolver_double(SolverOP::Factorize, solver, mat.n, mat.indptr.data(),
                            mat.indices.data(), mat.values.data(), 0, nullptr);
        xWork = rhs;
        auto t0 = Clock::now();
        DirectSolver_double(SolverOP::BackSolve, solver, mat.n, mat.indptr.data(),
                            mat.indices.data(), mat.values.data(), nRhs, xWork.data());
        auto t1 = Clock::now();
        natRefac1Times.push_back(ElapsedMs(t0, t1));

        NcsLdlFactorData* fac2 = nullptr;
        DirectSolver_ExportLdlFactor(solver, &fac2);
        xWork = rhs;
        auto t2 = Clock::now();
        backsolveFn(fac2, xWork.data(), nRhs, &ctx);
        auto t3 = Clock::now();
        extRefac1Times.push_back(ElapsedMs(t2, t3));
        DirectSolver_FreeLdlExport(fac2);
    }
    double natRefac1Ms = natRefac1Times.empty() ? natSteadyMs : Median(natRefac1Times);
    double extRefac1Ms = extRefac1Times.empty() ? extSteadyMs : Median(extRefac1Times);

    double spSteady = (extSteadyMs > 0.0) ? (natSteadyMs / extSteadyMs) : 0.0;
    double spRefac1 = (extRefac1Ms > 0.0) ? (natRefac1Ms / extRefac1Ms) : 0.0;

    std::printf("%s,%d,%lld,%d,%d,%d,%.3f,%.3f,%.2f,%.3f,%.3f,%.2f,%.2e,%.2e,%d\n",
                name.c_str(), n, (long long)mat.nnz, threads, nRhs, det,
                natSteadyMs, extSteadyMs, spSteady,
                natRefac1Ms, extRefac1Ms, spRefac1,
                natRelRes, extRelRes, detExact);

    DirectSolver_delete(solver);
    dlclose(handle);
    return 0;
}
