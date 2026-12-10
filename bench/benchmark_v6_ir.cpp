#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "NCSDirectSolverWrapper.h"
#include "NcsLdlFactorExport.h"
#include "NcsLdlExtRefine.h"
#include "mtx_reader.hpp"

using namespace NCS::DIRECT;
using Clock = std::chrono::steady_clock;

static double Ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

static double Med(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

using IrFn = int (*)(const NcsLdlFactorData*, const NcsLdlUpperCsrMatrix*,
                     const double*, double*, int, const NcsLdlRefineOptions*,
                     NcsLdlRefineStats*, int32_t*);

static void DeduplicateUpperCsr(SymCsrMatrix& mat) {
    bool dup = false;
    for (int i = 0; i < mat.n && !dup; ++i)
        for (long long k = mat.indptr64[i] + 1; k < mat.indptr64[i + 1]; ++k)
            if (mat.indices[k] == mat.indices[k - 1]) { dup = true; break; }
    if (!dup) return;
    std::vector<long long> np(mat.n + 1, 0);
    std::vector<int> ni;
    std::vector<double> nv;
    for (int i = 0; i < mat.n; ++i) {
        for (long long k = mat.indptr64[i]; k < mat.indptr64[i + 1]; ++k) {
            if (!ni.empty() && (long long)ni.size() > np[i] && ni.back() == mat.indices[k]) {
                nv.back() += mat.values[k];
            } else {
                ni.push_back(mat.indices[k]);
                nv.push_back(mat.values[k]);
            }
        }
        np[i + 1] = (long long)ni.size();
    }
    mat.indptr64.swap(np);
    mat.indices.swap(ni);
    mat.values.swap(nv);
    for (int i = 0; i <= mat.n; ++i) mat.indptr[i] = (int)mat.indptr64[i];
    mat.nnz = (int64_t)mat.values.size();
}

static double ComputeBerr(int n, const int64_t* rowPtr, const int32_t* colIdx, const double* vals,
                          const double* b, const double* x) {
    std::vector<double> ax((size_t)n, 0.0), absAx((size_t)n, 0.0);
    for (int i = 0; i < n; ++i) {
        const double xi = x[i], axi = std::abs(xi);
        double s1 = ax[i], s2 = absAx[i];
        for (int64_t p = rowPtr[i]; p < rowPtr[i + 1]; ++p) {
            const int j = colIdx[p];
            const double v = vals[p], av = std::abs(v);
            if (j == i) {
                s1 += v * xi;
                s2 += av * axi;
            } else if (j > i) {
                s1 += v * x[j];
                s2 += av * std::abs(x[j]);
                ax[j] += v * xi;
                absAx[j] += av * axi;
            }
        }
        ax[i] = s1;
        absAx[i] = s2;
    }
    double maxBerr = 0.0;
    const double safeMin = 64.0 * std::numeric_limits<double>::min();
    for (int i = 0; i < n; ++i) {
        const double ri = std::abs(b[i] - ax[i]);
        const double d = absAx[i] + std::abs(b[i]);
        const double rb = (d > safeMin) ? (ri / d) : 0.0;
        if (rb > maxBerr) maxBerr = rb;
    }
    return maxBerr;
}

int main(int argc, char** argv) {
    std::string name, matPath, v52So, v60So, csvAppend;
    int T = 16;
    int det = 0;
    int maxSteps = 2;
    int reps = 5;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--name" && i + 1 < argc) name = argv[++i];
        else if (a == "--path" && i + 1 < argc) matPath = argv[++i];
        else if (a == "--v52-ir-so" && i + 1 < argc) v52So = argv[++i];
        else if (a == "--v60-ir-so" && i + 1 < argc) v60So = argv[++i];
        else if (a == "--threads" && i + 1 < argc) T = std::atoi(argv[++i]);
        else if (a == "--det" && i + 1 < argc) det = std::atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) maxSteps = std::atoi(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (a == "--csv-append" && i + 1 < argc) csvAppend = argv[++i];
    }
    if (name.empty() || matPath.empty() || v52So.empty() || v60So.empty()) {
        std::fprintf(stderr, "Usage: %s --name <n> --path <mtx> --v52-ir-so <so> --v60-ir-so <so> [--threads 16] [--det 0] [--steps 2] [--reps 5] [--csv-append file.csv]\n", argv[0]);
        return 1;
    }

    void* h52 = dlopen(v52So.c_str(), RTLD_NOW | RTLD_LOCAL);
    void* h60 = dlopen(v60So.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h52 || !h60) {
        std::fprintf(stderr, "[ERROR] dlopen failed: %s\n", dlerror());
        return 1;
    }
    IrFn fn52 = reinterpret_cast<IrFn>(dlsym(h52, "ext_solve_refine_entry"));
    IrFn fn60 = reinterpret_cast<IrFn>(dlsym(h60, "ext_solve_refine_entry"));
    if (!fn52 || !fn60) {
        std::fprintf(stderr, "[ERROR] dlsym ext_solve_refine_entry failed\n");
        return 1;
    }

    SymCsrMatrix mat = ReadSymmetricMtxGzToUpperCsr(matPath);
    DeduplicateUpperCsr(mat);
    const int n = mat.n;
    std::vector<int64_t> rowPtr64(mat.indptr64.begin(), mat.indptr64.end());

    std::vector<double> xTrue((size_t)n), rhs((size_t)n, 0.0);
    for (int i = 0; i < n; ++i) xTrue[i] = std::sin(0.013 * (i + 1) + 0.37);
    for (int i = 0; i < n; ++i) {
        const double xi = xTrue[i];
        double s = 0.0;
        for (int64_t p = rowPtr64[i]; p < rowPtr64[i + 1]; ++p) {
            const int j = mat.indices[p];
            const double v = mat.values[p];
            s += v * xTrue[j];
            if (j != i) rhs[j] += v * xi;
        }
        rhs[i] += s;
    }

    // Single isolated DirectSolverWrapper with all options configured BEFORE Factorize
    cDirectOptions dOpts{};
    dOpts.matType = NCS::MatType::REAL_SYMMETRIC_INDEFINITE;
    dOpts.method = Method::SUPERNODAL;
    dOpts.dataType = DataType::DOUBLE;
    dOpts.stableOrdering = true;
    dOpts.numThreads = T;
    dOpts.deterministicParallel = (det != 0);
    dOpts.maxIterRefineSteps = maxSteps;
    dOpts.autoSkipIterRefine = 0;
    dOpts.perturbMagOption = 10;

    DirectSolverWrapper* solver = DirectSolver_new(dOpts);
    DirectSolver_double(SolverOP::Analyze, solver, mat.n, mat.indptr.data(), mat.indices.data(),
                        mat.values.data(), 0, nullptr);
    if (DirectSolver_double(SolverOP::Factorize, solver, mat.n, mat.indptr.data(), mat.indices.data(),
                            mat.values.data(), 0, nullptr) != RetCode::SUCCESS) {
        DirectSolver_delete(solver);
        dOpts.perturbMagOption = 12;
        solver = DirectSolver_new(dOpts);
        DirectSolver_double(SolverOP::Analyze, solver, mat.n, mat.indptr.data(), mat.indices.data(),
                            mat.values.data(), 0, nullptr);
        if (DirectSolver_double(SolverOP::Factorize, solver, mat.n, mat.indptr.data(), mat.indices.data(),
                                mat.values.data(), 0, nullptr) != RetCode::SUCCESS) {
            std::fprintf(stderr, "[SKIP] Factorize failed on %s\n", name.c_str());
            DirectSolver_delete(solver);
            dlclose(h52);
            dlclose(h60);
            return 0;
        }
    }

    NcsLdlFactorData* fac = nullptr;
    DirectSolver_ExportLdlFactor(solver, &fac);
    if (!fac) {
        DirectSolver_delete(solver);
        dlclose(h52);
        dlclose(h60);
        return 1;
    }

    NcsLdlUpperCsrMatrix uMat{};
    uMat.n = n;
    uMat.useLongPtr = 1;
    uMat.rowPtr64 = rowPtr64.data();
    uMat.colIndices = mat.indices.data();
    uMat.values = mat.values.data();

    NcsLdlRefineOptions rOpts;
    NcsLdlRefineOptions_Init(&rOpts);
    rOpts.numThreads = T;
    rOpts.deterministic = det;
    rOpts.maxIterRefineSteps = maxSteps;
    rOpts.autoSkipIterRefine = 0;

    std::vector<double> xNat((size_t)n, 0.0), x52((size_t)n), x60((size_t)n), x60Ref((size_t)n);
    NcsLdlRefineStats st52{}, st60{};

    bool natOk = true;
    try {
        xNat = rhs;
        if (DirectSolver_double(SolverOP::BackSolve, solver, mat.n, mat.indptr.data(), mat.indices.data(),
                                mat.values.data(), 1, xNat.data()) != RetCode::SUCCESS) {
            natOk = false;
        }
    } catch (...) {
        natOk = false;
    }

    // Cold first-solve timing (fresh process -> genuine cold plan + meta + pcsr build!)
    auto c52a = Clock::now();
    fn52(fac, &uMat, rhs.data(), x52.data(), 1, &rOpts, &st52, nullptr);
    double v52Cold = Ms(c52a, Clock::now());

    auto c60a = Clock::now();
    fn60(fac, &uMat, rhs.data(), x60.data(), 1, &rOpts, &st60, nullptr);
    double v60Cold = Ms(c60a, Clock::now());
    x60Ref = x60;

    std::vector<double> tNat, t52, t60;
    int bitExact = 1;
    for (int r = 0; r < reps; ++r) {
        if ((r & 1) == 0) {
            if (natOk) {
                xNat = rhs;
                auto a0 = Clock::now();
                DirectSolver_double(SolverOP::BackSolve, solver, mat.n, mat.indptr.data(), mat.indices.data(),
                                    mat.values.data(), 1, xNat.data());
                tNat.push_back(Ms(a0, Clock::now()));
            }
            auto b0 = Clock::now();
            fn52(fac, &uMat, rhs.data(), x52.data(), 1, &rOpts, &st52, nullptr);
            t52.push_back(Ms(b0, Clock::now()));

            auto c0 = Clock::now();
            fn60(fac, &uMat, rhs.data(), x60.data(), 1, &rOpts, &st60, nullptr);
            t60.push_back(Ms(c0, Clock::now()));
        } else {
            auto c0 = Clock::now();
            fn60(fac, &uMat, rhs.data(), x60.data(), 1, &rOpts, &st60, nullptr);
            t60.push_back(Ms(c0, Clock::now()));

            auto b0 = Clock::now();
            fn52(fac, &uMat, rhs.data(), x52.data(), 1, &rOpts, &st52, nullptr);
            t52.push_back(Ms(b0, Clock::now()));

            if (natOk) {
                xNat = rhs;
                auto a0 = Clock::now();
                DirectSolver_double(SolverOP::BackSolve, solver, mat.n, mat.indptr.data(), mat.indices.data(),
                                    mat.values.data(), 1, xNat.data());
                tNat.push_back(Ms(a0, Clock::now()));
            }
        }
        if (det && std::memcmp(x60.data(), x60Ref.data(), (size_t)n * sizeof(double)) != 0) {
            bitExact = 0;
        }
    }

    double mNat = natOk ? Med(tNat) : -1.0;
    double m52 = Med(t52), m60 = Med(t60);
    double spNat = (natOk && m60 > 0.0) ? (mNat / m60) : 0.0;
    double sp52 = (m60 > 0.0) ? (m52 / m60) : 0.0;
    double bNat = natOk ? ComputeBerr(n, rowPtr64.data(), mat.indices.data(), mat.values.data(), rhs.data(), xNat.data()) : -1.0;
    double b52 = ComputeBerr(n, rowPtr64.data(), mat.indices.data(), mat.values.data(), rhs.data(), x52.data());
    double b60 = ComputeBerr(n, rowPtr64.data(), mat.indices.data(), mat.values.data(), rhs.data(), x60.data());

    std::printf("%-15s %2d %3d | %8.2f %8.2f %8.2f | %6.2fx %6.2fx | %8.2f %8.2f | %2d %2d | %8.1e %8.1e %8.1e | %s\n",
                name.c_str(), T, det, mNat, m52, m60, spNat, sp52, v52Cold, v60Cold,
                st52.maxStepsPerformed, st60.maxStepsPerformed, bNat, b52, b60,
                det ? (bitExact ? "EXACT" : "FAIL") : "N/A");
    std::fflush(stdout);

    if (!csvAppend.empty()) {
        std::ofstream csv(csvAppend, std::ios::app);
        csv << name << "," << n << "," << mat.nnz << "," << T << "," << det << "," << maxSteps << ","
            << mNat << "," << v52Cold << "," << m52 << "," << v60Cold << "," << m60 << ","
            << spNat << "," << sp52 << "," << st52.maxStepsPerformed << "," << st60.maxStepsPerformed << ","
            << bNat << "," << b52 << "," << b60 << "," << (det ? bitExact : -1) << "\n";
    }

    DirectSolver_FreeLdlExport(fac);
    DirectSolver_delete(solver);
    dlclose(h52);
    dlclose(h60);
    return 0;
}
