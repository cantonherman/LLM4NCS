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
#include <string>
#include <vector>

using namespace NCS::DIRECT;

static int gFail = 0;

static void check(bool ok, const char* msg) {
    if (!ok) {
        std::printf("[FAIL] %s\n", msg);
        std::fflush(stdout);
        ++gFail;
    }
}

static std::string LookupMatrixPath(const std::string& shortName) {
    FILE* fp = std::fopen("/data/shared/datasets/SuiteSparse/LDL30_index.csv", "r");
    if (!fp) return "";
    char buf[1024];
    while (std::fgets(buf, sizeof(buf), fp)) {
        std::string line(buf);
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        auto c = line.find(',');
        if (c != std::string::npos && line.substr(0, c) == shortName) {
            std::fclose(fp);
            return line.substr(c + 1);
        }
    }
    std::fclose(fp);
    return "";
}

static void TestMatrixBitExactAndSpeed(NcsLdlExternalBackSolveFn fn, const char* label, const std::string& path, bool checkMultiRhs) {
    SymCsrMatrix mat = ReadSymmetricMtxGzToUpperCsr(path);
    omp_set_num_threads(16);

    // 1. Test bit-exactness across {1, 3, 17, 35} RHS and {8, 16, 32} threads (both ctx->reserved[0] & env var)
    {
        cDirectOptions opts{};
        opts.matType = NCS::MatType::REAL_SYMMETRIC_INDEFINITE;
        opts.method = Method::SUPERNODAL;
        opts.dataType = DataType::DOUBLE;
        opts.weightedMatching = false;
        opts.stableOrdering = true;
        opts.maxIterRefineSteps = 0;
        opts.perturbMagOption = 10;
        opts.numThreads = 16;

        DirectSolverWrapper* s = DirectSolver_new(opts);
        DirectSolver_double(SolverOP::Analyze, s, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 0, nullptr);
        RetCode rcF = DirectSolver_double(SolverOP::Factorize, s, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 0, nullptr);
        if (rcF != RetCode::SUCCESS) {
            opts.perturbMagOption = 12;
            DirectSolver_SetOptions(s, &opts);
            DirectSolver_double(SolverOP::Factorize, s, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 0, nullptr);
        }

        NcsLdlFactorData* fac = nullptr;
        DirectSolver_ExportLdlFactor(s, &fac);

        std::vector<int> rhsList = checkMultiRhs ? std::vector<int>{1, 3, 17, 35} : std::vector<int>{1};
        for (int nrhs : rhsList) {
            std::vector<double> b((size_t)mat.n * nrhs);
            for (size_t i = 0; i < b.size(); ++i) {
                b[i] = std::sin((double)(i + 1) * 0.37) + 1.0;
            }
            const size_t bytes = b.size() * sizeof(double);

            for (int th : {8, 16, 32}) {
                // Interleave non-deterministic and deterministic calls to verify zero workspace/plan pollution!
                unsetenv("NCS_EXTERNAL_LDL_DETERMINISTIC");
                NcsLdlBackSolveContext ctxNonDet{};
                ctxNonDet.numThreads = th;
                ctxNonDet.reserved[0] = 0;
                std::vector<double> nonDetOut = b;
                fn(fac, nonDetOut.data(), nrhs, &ctxNonDet);

                NcsLdlBackSolveContext ctxDet{};
                ctxDet.numThreads = th;
                ctxDet.reserved[0] = 1;

                std::vector<double> refRun = b;
                int rc0 = fn(fac, refRun.data(), nrhs, &ctxDet);
                check(rc0 == NCS_LDL_RETCODE_SUCCESS, "ctx.reserved[0]=1 rc==0");

                int mismatchCtx = 0;
                for (int r = 0; r < 10; ++r) {
                    if (r == 5) {
                        // Interleave a non-deterministic solve mid-stream to verify topPriv / sendBuf self-cleaning!
                        std::vector<double> scratch = b;
                        fn(fac, scratch.data(), nrhs, &ctxNonDet);
                    }
                    std::vector<double> cur = b;
                    fn(fac, cur.data(), nrhs, &ctxDet);
                    if (std::memcmp(refRun.data(), cur.data(), bytes) != 0) {
                        ++mismatchCtx;
                    }
                }

                // Now test via NCS_EXTERNAL_LDL_DETERMINISTIC=1 with ctx->reserved[0] = 0
                setenv("NCS_EXTERNAL_LDL_DETERMINISTIC", "1", 1);
                int mismatchEnv = 0;
                for (int r = 0; r < 6; ++r) {
                    std::vector<double> cur = b;
                    fn(fac, cur.data(), nrhs, &ctxNonDet);
                    if (std::memcmp(refRun.data(), cur.data(), bytes) != 0) {
                        ++mismatchEnv;
                    }
                }
                unsetenv("NCS_EXTERNAL_LDL_DETERMINISTIC");

                if (mismatchCtx != 0 || mismatchEnv != 0) {
                    std::printf("[FAIL] %s nrhs=%d th=%d: mismatchCtx=%d mismatchEnv=%d\n",
                                label, nrhs, th, mismatchCtx, mismatchEnv);
                    ++gFail;
                }
            }
            std::printf("[BIT-EXACT PASS] %-16s nrhs=%2d | th={8,16,32} x 16 runs (ctx & env + interleaved non-det) memcmp == 0\n",
                        label, nrhs);
            std::fflush(stdout);
        }

        DirectSolver_FreeLdlExport(fac);
        DirectSolver_delete(s);
    }

    // 2. Compare Native deterministicParallel=true vs External deterministic=true (8, 16, 32 threads, N=10 rounds)
    for (int th : {8, 16, 32}) {
        omp_set_num_threads(th);
        cDirectOptions opts{};
        opts.matType = NCS::MatType::REAL_SYMMETRIC_INDEFINITE;
        opts.method = Method::SUPERNODAL;
        opts.dataType = DataType::DOUBLE;
        opts.weightedMatching = false;
        opts.stableOrdering = true;
        opts.deterministicParallel = true;
        opts.maxIterRefineSteps = 0;
        opts.perturbMagOption = 10;
        opts.numThreads = th;

        DirectSolverWrapper* s = DirectSolver_new(opts);
        DirectSolver_double(SolverOP::Analyze, s, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 0, nullptr);
        RetCode rcF = DirectSolver_double(SolverOP::Factorize, s, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 0, nullptr);
        if (rcF != RetCode::SUCCESS) {
            opts.perturbMagOption = 12;
            DirectSolver_SetOptions(s, &opts);
            DirectSolver_double(SolverOP::Factorize, s, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 0, nullptr);
        }

        std::vector<double> b(mat.n);
        for (int i = 0; i < mat.n; ++i) b[i] = 1.0 + 0.01 * (i % 17);

        // Native deterministicParallel=true timing
        DirectSolver_ClearExternalLdlBackSolve(s);
        std::vector<double> xNat = b, xWork(mat.n);
        DirectSolver_double(SolverOP::BackSolve, s, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 1, xNat.data());
        std::vector<double> tNat(10);
        for (int r = 0; r < 10; ++r) {
            std::memcpy(xWork.data(), b.data(), b.size() * sizeof(double));
            auto t0 = std::chrono::steady_clock::now();
            DirectSolver_double(SolverOP::BackSolve, s, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 1, xWork.data());
            auto t1 = std::chrono::steady_clock::now();
            tNat[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }

        // External deterministic=false timing
        unsetenv("NCS_EXTERNAL_LDL_DETERMINISTIC");
        DirectSolver_SetExternalLdlBackSolve(s, fn);
        std::vector<double> xExtND = b;
        DirectSolver_double(SolverOP::BackSolve, s, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 1, xExtND.data());
        std::vector<double> tExtND(10);
        for (int r = 0; r < 10; ++r) {
            std::memcpy(xWork.data(), b.data(), b.size() * sizeof(double));
            auto t0 = std::chrono::steady_clock::now();
            DirectSolver_double(SolverOP::BackSolve, s, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 1, xWork.data());
            auto t1 = std::chrono::steady_clock::now();
            tExtND[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }

        // External deterministic=true timing + bit-exact check across all 10 rounds
        setenv("NCS_EXTERNAL_LDL_DETERMINISTIC", "1", 1);
        std::vector<double> xExtDet = b;
        DirectSolver_double(SolverOP::BackSolve, s, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 1, xExtDet.data());
        std::vector<double> tExtDet(10);
        bool allIdentical = true;
        for (int r = 0; r < 10; ++r) {
            std::memcpy(xWork.data(), b.data(), b.size() * sizeof(double));
            auto t0 = std::chrono::steady_clock::now();
            DirectSolver_double(SolverOP::BackSolve, s, mat.n, mat.indptr.data(), mat.indices.data(), mat.values.data(), 1, xWork.data());
            auto t1 = std::chrono::steady_clock::now();
            tExtDet[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (std::memcmp(xExtDet.data(), xWork.data(), mat.n * sizeof(double)) != 0) {
                allIdentical = false;
            }
        }
        unsetenv("NCS_EXTERNAL_LDL_DETERMINISTIC");
        check(allIdentical, "Injected 10-round deterministic timing bit-exact");

        std::sort(tNat.begin(), tNat.end());
        std::sort(tExtND.begin(), tExtND.end());
        std::sort(tExtDet.begin(), tExtDet.end());

        std::printf("[DET-PERF] %-16s th=%2d | NatDet=%.3fms | ExtNonDet=%.3fms | ExtDet=%.3fms | DetSpd_vs_NatDet=%.2fx | memcmp_10runs=%s\n",
                    label, th, tNat[5], tExtND[5], tExtDet[5],
                    tNat[5] / std::max(1e-6, tExtDet[5]),
                    allIdentical ? "EXACT" : "DIFF");
        std::fflush(stdout);
        DirectSolver_delete(s);
    }
}

int main(int argc, char** argv) {
    void* h = dlopen("/home/lx/backsolve_refac/libncs_ext_backsolve.so", RTLD_NOW);
    if (!h) { std::fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
    auto fn = reinterpret_cast<NcsLdlExternalBackSolveFn>(dlsym(h, NCS_LDL_EXTERNAL_BACKSOLVE_SYMBOL));
    if (!fn) { std::fprintf(stderr, "dlsym failed\n"); return 1; }

    std::string target = (argc > 1) ? argv[1] : "";
    struct Item { const char* name; bool multi; };
    std::vector<Item> items = {
        {"mario002", true},
        {"fl2010", true},
        {"cond-mat-2005", true},
        {"boyd2", true},
        {"ecology1", true},
        {"mouse_gene", false},
        {"CurlCurl_2", false},
        {"Ga19As19H42", false},
        {"GAP-road", false},
    };
    for (const auto& it : items) {
        if (!target.empty() && target != it.name) continue;
        TestMatrixBitExactAndSpeed(fn, it.name, LookupMatrixPath(it.name), it.multi);
    }

    std::printf("TOTAL FAILURES (%s): %d\n", target.empty() ? "ALL" : target.c_str(), gFail);
    dlclose(h);
    return gFail == 0 ? 0 : 1;
}
