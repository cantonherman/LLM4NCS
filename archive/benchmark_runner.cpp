#include "NcsLdlFactorExport.h"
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
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace NCS::DIRECT;

// Merge duplicate column entries per row if any exist in upper CSR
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

// Parallel symmetric upper-CSR SpMV: b = A * x (for multi-RHS column-major n x nrhs)
void SymUpperSpMV(const SymCsrMatrix& mat, int nrhs, const double* x, double* b) {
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
                } else {
                    sum += v * xc[j];
                    bc[j] += v * xi;
                }
            }
            bc[i] = sum;
        }
    }
}

// Scaled infinity-norm relative residual: max_c ||A*x_c - b_c||_inf / (||A||_inf * ||x_c||_inf + ||b_c||_inf + 1e-30)
double ComputeRelResidualInf(const SymCsrMatrix& mat, int nrhs, const double* x, const double* b, double aInfNorm) {
    const int n = mat.n;
    std::vector<double> ax((size_t)n * nrhs, 0.0);
    SymUpperSpMV(mat, nrhs, x, ax.data());
    double worstRel = 0.0;
    for (int c = 0; c < nrhs; ++c) {
        double xNorm = 0.0, bNorm = 0.0, rNorm = 0.0;
        const double* xc = x + (size_t)c * n;
        const double* bc = b + (size_t)c * n;
        const double* axc = ax.data() + (size_t)c * n;
        for (int i = 0; i < n; ++i) {
            xNorm = std::max(xNorm, std::abs(xc[i]));
            bNorm = std::max(bNorm, std::abs(bc[i]));
            rNorm = std::max(rNorm, std::abs(axc[i] - bc[i]));
        }
        double denom = aInfNorm * xNorm + bNorm;
        double rel = (denom > 0.0) ? (rNorm / denom) : rNorm;
        worstRel = std::max(worstRel, rel);
    }
    return worstRel;
}

double ComputeMatrixInfNorm(const SymCsrMatrix& mat) {
    std::vector<double> rowSum(mat.n, 0.0);
    for (int i = 0; i < mat.n; ++i) {
        long long beg = mat.indptr64[i], end = mat.indptr64[i + 1];
        for (long long k = beg; k < end; ++k) {
            int j = mat.indices[k];
            double av = std::abs(mat.values[k]);
            if (j == i) rowSum[i] += av;
            else { rowSum[i] += av; rowSum[j] += av; }
        }
    }
    double norm = 0.0;
    for (double v : rowSum) norm = std::max(norm, v);
    return norm;
}

uint64_t GetMemAvailableBytes() {
    std::ifstream f("/proc/meminfo");
    std::string key;
    uint64_t kb = 0;
    while (f >> key >> kb) {
        if (key == "MemAvailable:") return kb * 1024ULL;
        std::string rest;
        std::getline(f, rest);
    }
    return 0;
}

struct MatrixEntry {
    std::string idName; // from LDL30.csv (e.g. 1902_nlpkkt120)
    std::string shortName;
    std::string path;
    long long expectedFacNz = 0;
};

std::vector<MatrixEntry> LoadMatrixList(const std::string& ldl30Csv, const std::string& indexCsv) {
    std::vector<std::pair<std::string, std::string>> nameToPath;
    {
        std::ifstream ifs(indexCsv);
        std::string line;
        std::getline(ifs, line); // header
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            auto comma = line.find(',');
            if (comma == std::string::npos) continue;
            nameToPath.emplace_back(line.substr(0, comma), line.substr(comma + 1));
        }
    }

    std::vector<MatrixEntry> out;
    std::ifstream ifs(ldl30Csv);
    std::string line;
    std::getline(ifs, line); // header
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
        std::string foundPath;
        for (auto& kv : nameToPath) {
            if (kv.first == shortName) { foundPath = kv.second; break; }
        }
        if (!foundPath.empty()) {
            out.push_back({idName, shortName, foundPath, std::atoll(sFacNz.c_str())});
        }
    }
    // Sort ascending by expectedFacNz so small/medium matrices run first!
    std::sort(out.begin(), out.end(), [](const MatrixEntry& a, const MatrixEntry& b) {
        return a.expectedFacNz < b.expectedFacNz;
    });
    return out;
}

int main(int argc, char** argv) {
    std::string soPath = "/home/lx/backsolve_refac/libncs_ext_backsolve.so";
    long long maxFacNzLimit = -1; // -1 = all
    int nrhs = 1;
    int rounds = 10;
    std::string outCsv = "/data/lx/backsolve_bench/bench_results.csv";
    std::string ldlCsv = "/data/lx/backsolve_bench/LDL30.csv";
    std::string onlyName = "";
    bool appendCsv = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--so" && i + 1 < argc) soPath = argv[++i];
        else if (arg == "--ldl_csv" && i + 1 < argc) ldlCsv = argv[++i];
        else if (arg == "--max_fac_nz" && i + 1 < argc) maxFacNzLimit = std::atoll(argv[++i]);
        else if (arg == "--nrhs" && i + 1 < argc) nrhs = std::atoi(argv[++i]);
        else if (arg == "--rounds" && i + 1 < argc) rounds = std::atoi(argv[++i]);
        else if (arg == "--out" && i + 1 < argc) outCsv = argv[++i];
        else if (arg == "--only" && i + 1 < argc) onlyName = argv[++i];
        else if (arg == "--append") appendCsv = true;
    }

    void* handle = dlopen(soPath.c_str(), RTLD_NOW);
    if (!handle) {
        std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 1;
    }
    auto extFn = reinterpret_cast<NcsLdlExternalBackSolveFn>(dlsym(handle, NCS_LDL_EXTERNAL_BACKSOLVE_SYMBOL));
    if (!extFn) {
        std::fprintf(stderr, "dlsym failed: %s\n", dlerror());
        return 1;
    }

    auto entries = LoadMatrixList(ldlCsv, "/data/shared/datasets/SuiteSparse/LDL30_index.csv");
    bool writeHeader = !appendCsv;
    if (appendCsv) {
        std::ifstream chk(outCsv);
        if (!chk.good() || chk.peek() == std::ifstream::traits_type::eof()) writeHeader = true;
    }
    FILE* csvFp = std::fopen(outCsv.c_str(), appendCsv ? "a" : "w");
    if (csvFp && writeHeader) {
        std::fprintf(csvFp, "matrix,n,nFacNz,nSup,nRhs,threads,t_ref_med_ms,t_ref_best_ms,t_ext_med_ms,t_ext_best_ms,t_ext_cold_ms,speedup_med,speedup_best,max_err,rel_res_ref,rel_res_ext,pass\n");
        std::fflush(csvFp);
    }

    std::vector<int> threadList = {8, 16, 32};

    for (const auto& entry : entries) {
        if (!onlyName.empty() && entry.shortName != onlyName && entry.idName != onlyName) continue;
        if (maxFacNzLimit > 0 && entry.expectedFacNz > maxFacNzLimit) continue;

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
        std::vector<double>().swap(xTrue); // free early to save RAM on 72M-row matrices!

        int usedPerturbMode = 10;

        for (int th : threadList) {
            omp_set_num_threads(th);
            cDirectOptions opts{};
            opts.matType = NCS::MatType::REAL_SYMMETRIC_INDEFINITE;
            opts.method = Method::SUPERNODAL;
            opts.dataType = DataType::DOUBLE;
            opts.weightedMatching = false;
            opts.stableOrdering = true;
            opts.maxIterRefineSteps = 0;
            opts.perturbMagOption = usedPerturbMode;
            opts.numThreads = th;

            DirectSolverWrapper* solver = DirectSolver_new(opts);
            RetCode rcA = DirectSolver_double(SolverOP::Analyze, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 0, nullptr);
            if (rcA != RetCode::SUCCESS) {
                std::printf("BENCH_ERR %-22s th=%2d rcA=%d\n", entry.idName.c_str(), th, (int)rcA);
                DirectSolver_delete(solver);
                continue;
            }
            {
                cStats preSt{};
                DirectSolver_GetStats(solver, DataType::DOUBLE, &preSt);
                uint64_t availB = GetMemAvailableBytes();
                uint64_t needDualB = preSt.factorNnz * 16ULL + (2ULL << 30);
                if (availB > 0 && needDualB > availB) {
                    NcsLdlSymbolicData* sym0 = nullptr;
                    DirectSolver_ExportLdlSymbolic(solver, &sym0);
                    std::printf("BENCH_MEM_LIMIT %-22s | n=%d nFacNz=%llu nSup=%d | dual_factor=%.1fGiB > avail=%.1fGiB (Swap=0), skipping OOM\n",
                                entry.idName.c_str(), sym0 ? sym0->n : mat.n,
                                (unsigned long long)preSt.factorNnz, sym0 ? sym0->nSup : 0,
                                (double)needDualB / (1024.0 * 1024.0 * 1024.0),
                                (double)availB / (1024.0 * 1024.0 * 1024.0));
                    std::fflush(stdout);
                    DirectSolver_FreeLdlExport(sym0);
                    DirectSolver_delete(solver);
                    break;
                }
            }
            RetCode rcF = DirectSolver_double(SolverOP::Factorize, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 0, nullptr);
            if (rcF != RetCode::SUCCESS && usedPerturbMode == 10) {
                usedPerturbMode = 12;
                opts.perturbMagOption = 12;
                DirectSolver_SetOptions(solver, &opts);
                rcF = DirectSolver_double(SolverOP::Factorize, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 0, nullptr);
            }
            if (rcF != RetCode::SUCCESS) {
                std::printf("BENCH_ERR %-22s th=%2d rcF=%d\n", entry.idName.c_str(), th, (int)rcF);
                DirectSolver_delete(solver);
                continue;
            }

            // Query factor metadata once via ExportLdlSymbolic (lightweight, doesn't copy 120GB values!)
            NcsLdlSymbolicData* sym = nullptr;
            DirectSolver_ExportLdlSymbolic(solver, &sym);
            cStats st{};
            DirectSolver_GetStats(solver, DataType::DOUBLE, &st);
            const int nFacDim = sym ? sym->n : mat.n;
            const int nSup = sym ? sym->nSup : 0;
            const long long nFacNz = (long long)st.factorNnz;
            DirectSolver_FreeLdlExport(sym);

            // 1. Native BackSolve: 1 warmup + N rounds
            DirectSolver_ClearExternalLdlBackSolve(solver);
            std::vector<double> xRef = b;
            DirectSolver_double(SolverOP::BackSolve, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), nrhs, xRef.data());

            std::vector<double> refTimes(rounds);
            std::vector<double> xWork((size_t)mat.n * nrhs);
            for (int r = 0; r < rounds; ++r) {
                std::memcpy(xWork.data(), b.data(), b.size() * sizeof(double));
                auto t0 = std::chrono::steady_clock::now();
                DirectSolver_double(SolverOP::BackSolve, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), nrhs, xWork.data());
                auto t1 = std::chrono::steady_clock::now();
                refTimes[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }

            // 2. External BackSolve via SetExternalLdlBackSolve on the EXACT SAME solver & factor!
            // Wait: note that on the very first BackSolve after SetExternalLdlBackSolve, does libNCSolver build its internal cached snapshot inside BackSolve?
            // YES! And §6 protocol specifies 1 warmup round before N timed rounds! We also record the cold warmup time separately.
            DirectSolver_SetExternalLdlBackSolve(solver, extFn);
            std::vector<double> xExt = b;
            auto tc0 = std::chrono::steady_clock::now();
            RetCode rcExt = DirectSolver_double(SolverOP::BackSolve, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), nrhs, xExt.data());
            auto tc1 = std::chrono::steady_clock::now();
            double extColdMs = std::chrono::duration<double, std::milli>(tc1 - tc0).count();

            if (rcExt != RetCode::SUCCESS) {
                std::printf("BENCH_ERR %-22s th=%2d rcExt=%d (export/solve memory limit)\n", entry.idName.c_str(), th, (int)rcExt);
                std::fflush(stdout);
                DirectSolver_delete(solver);
                continue;
            }

            std::vector<double> extTimes(rounds);
            for (int r = 0; r < rounds; ++r) {
                std::memcpy(xWork.data(), b.data(), b.size() * sizeof(double));
                auto t0 = std::chrono::steady_clock::now();
                DirectSolver_double(SolverOP::BackSolve, solver, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), nrhs, xWork.data());
                auto t1 = std::chrono::steady_clock::now();
                extTimes[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }

            // Release solver & internal factor snapshot BEFORE allocating residual vector!
            std::vector<double>().swap(xWork);
            DirectSolver_delete(solver);
            solver = nullptr;

            std::sort(refTimes.begin(), refTimes.end());
            std::sort(extTimes.begin(), extTimes.end());
            double tRefMed = refTimes[rounds / 2], tRefBest = refTimes.front();
            double tExtMed = extTimes[rounds / 2], tExtBest = extTimes.front();
            double spdMed = tRefMed / std::max(1e-6, tExtMed);
            double spdBest = tRefBest / std::max(1e-6, tExtBest);

            // Accuracy check per §6
            double worstErr = 0.0;
            for (int c = 0; c < nrhs; ++c) {
                double refNorm = 0.0;
                const double* rCol = xRef.data() + (size_t)c * mat.n;
                const double* eCol = xExt.data() + (size_t)c * mat.n;
                for (int i = 0; i < mat.n; ++i) {
                    if (std::isfinite(rCol[i])) refNorm = std::max(refNorm, std::abs(rCol[i]));
                }
                double scale = 1.0 + (double)mat.n * refNorm;
                for (int i = 0; i < mat.n; ++i) {
                    double d = std::abs(eCol[i] - rCol[i]) / scale;
                    worstErr = std::max(worstErr, d);
                }
            }

            double relResRef = ComputeRelResidualInf(mat, nrhs, xRef.data(), b.data(), aInfNorm);
            double relResExt = ComputeRelResidualInf(mat, nrhs, xExt.data(), b.data(), aInfNorm);
            bool pass = (rcExt == RetCode::SUCCESS) &&
                        ((worstErr <= 1e-12) ||
                         (std::isfinite(worstErr) && relResExt <= std::max(10.0 * relResRef, 1e-12)));

            std::printf("BENCH %-22s | n=%8d nFacNz=%11lld nSup=%7d th=%2d | ref=%.3fms ext=%.3fms | spd=%.2fx (best %.2fx) | err=%.2e resRef=%.2e resExt=%.2e | %s\n",
                        entry.idName.c_str(), nFacDim, nFacNz, nSup, th,
                        tRefMed, tExtMed, spdMed, spdBest,
                        worstErr, relResRef, relResExt, pass ? "PASS" : "FAIL");
            std::fflush(stdout);

            if (csvFp) {
                std::fprintf(csvFp, "%s,%d,%lld,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4e,%.4e,%.4e,%d\n",
                             entry.idName.c_str(), nFacDim, nFacNz, nSup, nrhs, th,
                             tRefMed, tRefBest, tExtMed, tExtBest, extColdMs,
                             spdMed, spdBest, worstErr, relResRef, relResExt, pass ? 1 : 0);
                std::fflush(csvFp);
            }
        }
    }

    if (csvFp) std::fclose(csvFp);
    dlclose(handle);
    return 0;
}
