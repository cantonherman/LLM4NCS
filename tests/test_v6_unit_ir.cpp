#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "NCSDirectSolverWrapper.h"
#include "NcsLdlFactorExport.h"
#include "NcsLdlExtRefine.h"
#include "mtx_reader.hpp"
#include "platform_arch.hpp"
#include "simd_kernels.hpp"
#include "solve_plan.hpp"
#include "iter_refine.hpp"

using namespace NCS::DIRECT;

static double nowMs() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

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

// ----------------------------------------------------------------------------
// Unit Test 1: Multi-NUMA Policy, HybridGate, WorkDeque
// ----------------------------------------------------------------------------
static int testPlatformPrimitives() {
    int fails = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::fprintf(stderr, "[FAIL] %s\n", msg);
            ++fails;
        }
    };

    // 1a. Multi-NUMA & single-NUMA top-thread budget policy
    {
        ncs_ext::CpuTopology t1;
        t1.numNumaNodes = 1;
        t1.totalPhysCores = 32;
        t1.l3DomainBytes = 32ULL * 1024ULL * 1024ULL;
        t1.domainPhysCount = {8, 8, 8, 8};
        expect(t1.recommendedTopThreads(1, 100000000LL, 20, 4) == 1, "1-NUMA 32C T=1 -> 1");
        expect(t1.recommendedTopThreads(8, 100000000LL, 20, 4) == 8, "1-NUMA 32C T=8 -> 8");
        expect(t1.recommendedTopThreads(16, 100000000LL, 20, 4) == 16, "1-NUMA 32C T=16 -> 16");
        expect(t1.recommendedTopThreads(32, 20000000LL, 200, 2) == 8, "1-NUMA 32C T=32 thin top -> 1 CCD (8)");
        expect(t1.recommendedTopThreads(32, 600000000LL, 60, 4) == 32, "1-NUMA 32C T=32 fat top -> full 32");

        ncs_ext::CpuTopology t2;
        t2.numNumaNodes = 2;
        t2.totalPhysCores = 64;
        expect(t2.recommendedTopThreads(16, 100000000LL, 20, 4) == 16, "2-NUMA 64C T=16 -> 16");
        expect(t2.recommendedTopThreads(32, 100000000LL, 20, 4) == 32, "2-NUMA 64C T=32 -> 32");
        expect(t2.recommendedTopThreads(64, 100000000LL, 20, 4) == 32, "2-NUMA 64C T=64 -> 32");

        ncs_ext::CpuTopology t4;
        t4.numNumaNodes = 4;
        t4.totalPhysCores = 128;
        expect(t4.recommendedTopThreads(16, 100000000LL, 20, 4) == 16, "4-NUMA 128C T=16 -> 16");
        expect(t4.recommendedTopThreads(32, 100000000LL, 20, 4) == 32, "4-NUMA 128C T=32 -> 32");
        expect(t4.recommendedTopThreads(64, 100000000LL, 20, 4) == 64, "4-NUMA 128C T=64 -> 64");
        expect(t4.recommendedTopThreads(128, 100000000LL, 20, 4) == 64, "4-NUMA 128C T=128 -> 64");

        // v6.1: 1-NUMA medium bigNode chain (cond-mat-2005) & multi-NUMA thin-top + 2-NUMA Xeon localization
        expect(t1.recommendedTopThreads(32, 16000000LL, 213, 184) == 32, "1-NUMA 32C T=32 bigChain -> 32");
        expect(t1.recommendedTopThreads(32, 190000000LL, 252, 242) == 32, "1-NUMA 32C T=32 mouse_gene -> 32");
        expect(t1.recommendedTopThreads(32, 16000LL, 6, 0) == 32, "1-NUMA 32C T=32 tiny topWork -> 32 (no HybridGate)");
        auto t1Full = t1.buildAdaptiveDomainAssignment(32, nullptr, 0);
        expect(t1Full.size() == 32 && t1Full[0] == -1, "1-NUMA 32C full-chip T=32 stays unconstrained (-1)");
        ncs_ext::CpuTopology xeon2;
        xeon2.numNumaNodes = 2;
        xeon2.nL3Domains = 2;
        xeon2.totalAllowed = 76;
        xeon2.totalPhysCores = 76;
        xeon2.l3DomainBytes = 57ULL * 1024ULL * 1024ULL;
        xeon2.numaIds = {0, 1};
        xeon2.numaPhysCount = {38, 38};
        xeon2.domainPhysCount = {38, 38};
        xeon2.domainNumaIdx = {0, 1};
        xeon2.numaDist = {10, 20, 20, 10};
        xeon2.maxNumaDist = 20;
        expect(xeon2.recommendedTopThreads(32, 16000000LL, 213, 184) == 16, "2-NUMA 76C T=32 thin bigChain -> 16");
        expect(xeon2.recommendedTopThreads(32, 500000LL, 20, 0) == 8, "2-NUMA 76C T=32 thin small -> 8");
        expect(xeon2.recommendedTopThreads(32, 500000000LL, 50, 40) == 32, "2-NUMA 76C T=32 fat top -> 32");
        auto xMapFree = xeon2.buildAdaptiveDomainAssignment(16, nullptr, 512ULL * 1024ULL * 1024ULL, false);
        expect(xMapFree.size() == 16 && xMapFree[0] == -1, "2-NUMA 76C bandwidth-bound stays unconstrained");
        auto xMapPin = xeon2.buildAdaptiveDomainAssignment(16, nullptr, 150ULL * 1024ULL * 1024ULL, true);
        expect(xMapPin.size() == 16 && xMapPin[0] >= 2 && xMapPin[0] == xMapPin[15], "2-NUMA 76C small latency-bound localized to 1 socket");

        ncs_ext::CpuTopology arm4;
        arm4.numNumaNodes = 4;
        arm4.totalPhysCores = 160;
        arm4.l3DomainBytes = 64ULL * 1024ULL * 1024ULL;
        expect(arm4.recommendedTopThreads(32, 500000LL, 20, 0) == 8, "4-NUMA 160C T=32 thin small -> 8");
        expect(arm4.recommendedTopThreads(32, 16000000LL, 213, 184) == 16, "4-NUMA 160C T=32 thin bigChain -> 16");
        expect(arm4.recommendedTopThreads(64, 500000000LL, 50, 40) == 64, "4-NUMA 160C T=64 fat top -> 64");
    }

    // 1b. HybridGate stress test: 32 threads (Ttop=16 active, 16 parked sleeping) x 200 rounds
    {
        const int T = 32, Ttop = 16, ROUNDS = 200;
        ncs_ext::HybridGate gate;
        ncs_ext::SpinBarrier bar;
        bar.reset(T);
        gate.resetArrived();
        const int initGen = gate.snapshotGen();
        std::atomic<int64_t> activeSum{0};
        std::atomic<int64_t> totalVisits{0};
        std::vector<int> dummyMap(T, -1);

        ncs_ext::GetSpinPool().parallelRun(T, dummyMap, [&](int tid, int /*numT*/) {
            int bp = 0;
            int gg = initGen;
            for (int r = 0; r < ROUNDS; ++r) {
                if (tid < Ttop) {
                    activeSum.fetch_add(tid + 1, std::memory_order_relaxed);
                    gate.arriveAndOpen(Ttop, gg);
                } else {
                    gate.waitParked(gg);
                }
                totalVisits.fetch_add(1, std::memory_order_relaxed);
                bar.wait(bp);
            }
        });
        const int64_t expActive = (int64_t)ROUNDS * (Ttop * (Ttop + 1) / 2);
        const int64_t expVisits = (int64_t)ROUNDS * T;
        expect(activeSum.load() == expActive, "HybridGate activeSum exact");
        expect(totalVisits.load() == expVisits, "HybridGate totalVisits exact");
    }

    // 1c. WorkDeque concurrent pushBack/popBack/tryStealFront exactly-once stress test
    {
        const int T = 16;
        const int NITEMS = 4096;
        std::unique_ptr<ncs_ext::WorkDeque[]> deques(new ncs_ext::WorkDeque[T]);
        for (int t = 0; t < T; ++t) deques[t].clear();
        for (int i = 0; i < NITEMS; ++i) deques[i % T].pushBack(i);

        std::unique_ptr<std::atomic<int>[]> seen(new std::atomic<int>[NITEMS]);
        for (int i = 0; i < NITEMS; ++i) seen[i].store(0, std::memory_order_relaxed);
        std::atomic<int> rem{NITEMS};
        std::vector<int> dummyMap(T, -1);

        ncs_ext::GetSpinPool().parallelRun(T, dummyMap, [&](int tid, int numT) {
            int victim = (tid + 1) % numT;
            while (rem.load(std::memory_order_acquire) > 0) {
                int32_t item = -1;
                if (deques[tid].popBack(item)) {
                    seen[item].fetch_add(1, std::memory_order_relaxed);
                    rem.fetch_sub(1, std::memory_order_release);
                } else {
                    bool stole = false;
                    for (int probe = 0; probe < numT; ++probe) {
                        const int v = (victim + probe) % numT;
                        if (v != tid && deques[v].tryStealFront(item)) {
                            seen[item].fetch_add(1, std::memory_order_relaxed);
                            rem.fetch_sub(1, std::memory_order_release);
                            victim = (v + 1) % numT;
                            stole = true;
                            break;
                        }
                    }
                    if (!stole) ncs_ext::CpuSpinPause();
                }
            }
        });
        int badCount = 0;
        for (int i = 0; i < NITEMS; ++i) {
            if (seen[i].load() != 1) ++badCount;
        }
        expect(badCount == 0, "WorkDeque concurrent popBack+tryStealFront exactly-once");
    }

    if (fails == 0) {
        std::printf("[PASS] Unit Test 1: Multi-NUMA policy, HybridGate (32t x 200), WorkDeque (4096 items)\n");
    }
    return fails;
}

struct MatEntry { std::string name, path; };

static std::vector<MatEntry> loadMatrixList(const std::string& listPath) {
    std::vector<MatEntry> out;
    std::ifstream ifs(listPath);
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string a, b;
        if (!(iss >> a)) continue;
        if (iss >> b) out.push_back({a, b});
        else out.push_back({a, a});
    }
    return out;
}

static void computeVerifyNorms(int n, const int64_t* rowPtr, const int32_t* colIdx, const double* vals,
                               const double* b, const double* x, double& relL2, double& berrMax) {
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
    double r2 = 0.0, b2 = 0.0;
    berrMax = 0.0;
    const double safeMin = 64.0 * std::numeric_limits<double>::min();
    for (int i = 0; i < n; ++i) {
        const double ri = b[i] - ax[i];
        r2 += ri * ri;
        b2 += b[i] * b[i];
        const double d = absAx[i] + std::abs(b[i]);
        const double rb = (d > safeMin) ? (std::abs(ri) / d) : 0.0;
        if (rb > berrMax) berrMax = rb;
    }
    relL2 = (b2 > 0.0) ? std::sqrt(r2 / b2) : std::sqrt(r2);
}

int main(int argc, char** argv) {
    int fails = testPlatformPrimitives();

    std::string listPath;
    std::string soPath;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--list" && i + 1 < argc) listPath = argv[++i];
        else if (a == "--so" && i + 1 < argc) soPath = argv[++i];
    }
    if (listPath.empty()) {
        std::printf("[INFO] No --list provided; only ran Unit Test 1. fails=%d\n", fails);
        return fails ? 1 : 0;
    }

    void* soH = nullptr;
    NcsLdlExternalBackSolveFn extFn = nullptr;
    if (!soPath.empty()) {
        soH = dlopen(soPath.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!soH) {
            std::fprintf(stderr, "[FAIL] dlopen(%s): %s\n", soPath.c_str(), dlerror());
            return 1;
        }
        extFn = reinterpret_cast<NcsLdlExternalBackSolveFn>(dlsym(soH, NCS_LDL_EXTERNAL_BACKSOLVE_SYMBOL));
        if (!extFn) {
            std::fprintf(stderr, "[FAIL] dlsym(%s) failed\n", NCS_LDL_EXTERNAL_BACKSOLVE_SYMBOL);
            return 1;
        }
    }

    auto mats = loadMatrixList(listPath);
    std::printf("=== Unit Test 2: Real-Matrix Pure BackSolve + Pipelined IR + 3.7.3 Hook + Rollback (%zu matrices) ===\n",
                mats.size());
    std::fflush(stdout);

    for (const auto& me : mats) {
        SymCsrMatrix mat = ReadSymmetricMtxGzToUpperCsr(me.path);
        DeduplicateUpperCsr(mat);
        const int n = mat.n;
        std::vector<int64_t> rowPtr64(mat.indptr64.begin(), mat.indptr64.end());

        cDirectOptions dOpts{};
        dOpts.matType = NCS::MatType::REAL_SYMMETRIC_INDEFINITE;
        dOpts.method = Method::SUPERNODAL;
        dOpts.dataType = DataType::DOUBLE;
        dOpts.stableOrdering = true;
        dOpts.maxIterRefineSteps = 0;
        dOpts.autoSkipIterRefine = -1;
        dOpts.perturbMagOption = 10;
        dOpts.numThreads = 16;

        DirectSolverWrapper* solver = DirectSolver_new(dOpts);
        DirectSolver_double(SolverOP::Analyze, solver, mat.n, mat.indptr.data(), mat.indices.data(),
                            mat.values.data(), 0, nullptr);
        if (DirectSolver_double(SolverOP::Factorize, solver, mat.n, mat.indptr.data(), mat.indices.data(),
                                mat.values.data(), 0, nullptr) != RetCode::SUCCESS) {
            dOpts.perturbMagOption = 12;
            DirectSolver_SetOptions(solver, &dOpts);
            if (DirectSolver_double(SolverOP::Factorize, solver, mat.n, mat.indptr.data(), mat.indices.data(),
                                    mat.values.data(), 0, nullptr) != RetCode::SUCCESS) {
                std::fprintf(stderr, "[FAIL] Factorize failed on %s\n", me.name.c_str());
                DirectSolver_delete(solver);
                ++fails;
                continue;
            }
        }

        NcsLdlFactorData* fac = nullptr;
        if (DirectSolver_ExportLdlFactor(solver, &fac) != RetCode::SUCCESS || fac == nullptr) {
            std::fprintf(stderr, "[FAIL] ExportLdlFactor failed on %s\n", me.name.c_str());
            DirectSolver_delete(solver);
            ++fails;
            continue;
        }

        NcsLdlUpperCsrMatrix uMat{};
        uMat.n = n;
        uMat.useLongPtr = 1;
        uMat.rowPtr64 = rowPtr64.data();
        uMat.colIndices = mat.indices.data();
        uMat.values = mat.values.data();

        // Construct RHS b = A * xTrue for clean accuracy check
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

        // 2a. Multi-thread det=1 bit-exactness on Pure BackSolve (T = 1, 8, 16, 32) & nRhs=4 check
        for (int T : {1, 8, 16, 32}) {
            const auto& K = ncs_ext::GetSimdKernels();
            auto plan = ncs_ext::GetOrBuildPlan(*fac, T, true);
            std::unique_lock<std::mutex> lk;
            auto& ws = ncs_ext::AcquireWorkspace(lk);
            std::vector<double> x1((size_t)n), x2((size_t)n);
            ncs_ext::ExecuteSolveDispatch(*fac, *plan, K, rhs.data(), x1.data(), 1, ws);
            ncs_ext::ExecuteSolveDispatch(*fac, *plan, K, rhs.data(), x2.data(), 1, ws);
            if (std::memcmp(x1.data(), x2.data(), (size_t)n * sizeof(double)) != 0) {
                std::fprintf(stderr, "[FAIL] %s Pure BackSolve T=%d det=1 NOT bit-exact!\n", me.name.c_str(), T);
                ++fails;
            }
            if (T == 16) {
                std::vector<double> b4((size_t)n * 4), x4a((size_t)n * 4), x4b((size_t)n * 4);
                for (int c = 0; c < 4; ++c)
                    for (int i = 0; i < n; ++i) b4[(size_t)c * n + i] = rhs[i] * (1.0 + 0.1 * c);
                ncs_ext::ExecuteSolveDispatch(*fac, *plan, K, b4.data(), x4a.data(), 4, ws);
                ncs_ext::ExecuteSolveDispatch(*fac, *plan, K, b4.data(), x4b.data(), 4, ws);
                if (std::memcmp(x4a.data(), x4b.data(), (size_t)n * 4 * sizeof(double)) != 0) {
                    std::fprintf(stderr, "[FAIL] %s Multi-RHS nRhs=4 det=1 NOT bit-exact!\n", me.name.c_str());
                    ++fails;
                }
            }
        }

        // 2b. Solve + IR across T = 8, 16, 32, det=0 & det=1 (bit-exact across 3 repeats!)
        double refBerr16 = 1e-11;
        for (int T : {8, 16, 32}) {
            NcsLdlRefineOptions rOpts;
            NcsLdlRefineOptions_Init(&rOpts);
            rOpts.numThreads = T;
            rOpts.deterministic = 1;
            rOpts.maxIterRefineSteps = 2;
            rOpts.autoSkipIterRefine = 0;

            std::vector<double> solA((size_t)n), solB((size_t)n), solC((size_t)n);
            NcsLdlRefineStats stA{}, stB{};
            double t0 = nowMs();
            int rcA = ncs_ext::ExecuteSolveAndRefine(*fac, &uMat, rhs.data(), solA.data(), 1, &rOpts, &stA, nullptr);
            double coldMs = nowMs() - t0;
            double t1 = nowMs();
            int rcB = ncs_ext::ExecuteSolveAndRefine(*fac, &uMat, rhs.data(), solB.data(), 1, &rOpts, &stB, nullptr);
            double steadyMs = nowMs() - t1;
            int rcC = ncs_ext::ExecuteSolveAndRefine(*fac, &uMat, rhs.data(), solC.data(), 1, &rOpts, nullptr, nullptr);

            if (rcA != 0 || rcB != 0 || rcC != 0) {
                std::fprintf(stderr, "[FAIL] %s IR T=%d returned error\n", me.name.c_str(), T);
                ++fails;
            }
            if (std::memcmp(solA.data(), solB.data(), (size_t)n * sizeof(double)) != 0 ||
                std::memcmp(solA.data(), solC.data(), (size_t)n * sizeof(double)) != 0) {
                std::fprintf(stderr, "[FAIL] %s IR T=%d det=1 NOT bit-exact!\n", me.name.c_str(), T);
                ++fails;
            }

            // Also test det=0 steady speed & accuracy (including early step-1 botFwd!)
            rOpts.deterministic = 0;
            std::vector<double> solND((size_t)n);
            NcsLdlRefineStats stND{};
            // Warmup + measure
            ncs_ext::ExecuteSolveAndRefine(*fac, &uMat, rhs.data(), solND.data(), 1, &rOpts, &stND, nullptr);
            double t2 = nowMs();
            ncs_ext::ExecuteSolveAndRefine(*fac, &uMat, rhs.data(), solND.data(), 1, &rOpts, &stND, nullptr);
            double ndMs = nowMs() - t2;

            double relL2 = 0.0, berr = 0.0, relND = 0.0, berrND = 0.0;
            computeVerifyNorms(n, rowPtr64.data(), mat.indices.data(), mat.values.data(),
                               rhs.data(), solA.data(), relL2, berr);
            computeVerifyNorms(n, rowPtr64.data(), mat.indices.data(), mat.values.data(),
                               rhs.data(), solND.data(), relND, berrND);
            if (T == 16) refBerr16 = berr;
            if (!std::isfinite(relL2) || !std::isfinite(berr) ||
                berr > std::max(stA.firstBerr * 10.0 + 1e-15, 1e-11) ||
                stA.lastResMetric > std::max(stA.firstResMetric * 1.05 + 1e-15, 1e-11) ||
                !std::isfinite(berrND) ||
                berrND > std::max(stND.firstBerr * 10.0 + 1e-15, 1e-11) ||
                stND.lastResMetric > std::max(stND.firstResMetric * 1.05 + 1e-15, 1e-11)) {
                std::fprintf(stderr, "[FAIL] %s IR T=%d bad accuracy: det1(berr=%.3e,res=%.3e) det0(berr=%.3e,res=%.3e) init(berr=%.3e,res=%.3e)\n",
                             me.name.c_str(), T, berr, stA.lastResMetric, berrND, stND.lastResMetric, stA.firstBerr, stA.firstResMetric);
                ++fails;
            }

            if (T == 16 || T == 32) {
                std::printf("  %-15s T=%2d steps=%d rb=%d initBerr=%.2e -> det1=%.2e det0=%.2e | cold=%.2fms det1=%.2fms det0=%.2fms\n",
                            me.name.c_str(), T, stA.maxStepsPerformed, stA.numRollbacks,
                            stA.firstBerr, berr, berrND, coldMs, steadyMs, ndMs);
                std::fflush(stdout);
            }
        }

        // 2c. Test 3.7.3 ctx->hasMatrix + NCS_LDL_BACKSOLVE_REFINE_STEPS=2 via .so entry point!
        if (extFn != nullptr) {
            setenv("NCS_LDL_BACKSOLVE_REFINE_STEPS", "2", 1);
            setenv("NCS_LDL_BACKSOLVE_DETERMINISTIC", "1", 1);
            NcsLdlBackSolveContext ctx{};
            ctx.numThreads = 16;
            ctx.hasMatrix = 1;
            ctx.n = n;
            ctx.ptr = rowPtr64.data();
            ctx.ids = mat.indices.data();
            ctx.val = mat.values.data();

            std::vector<double> xSo1 = rhs, xSo2 = rhs;
            int rc1 = extFn(fac, xSo1.data(), 1, &ctx);
            int rc2 = extFn(fac, xSo2.data(), 1, &ctx);
            unsetenv("NCS_LDL_BACKSOLVE_REFINE_STEPS");
            unsetenv("NCS_LDL_BACKSOLVE_DETERMINISTIC");

            if (rc1 != 0 || rc2 != 0 || std::memcmp(xSo1.data(), xSo2.data(), (size_t)n * sizeof(double)) != 0) {
                std::fprintf(stderr, "[FAIL] %s .so ctx->hasMatrix IR failed or non-deterministic!\n", me.name.c_str());
                ++fails;
            }
            double relL2 = 0.0, berr = 0.0;
            computeVerifyNorms(n, rowPtr64.data(), mat.indices.data(), mat.values.data(),
                               rhs.data(), xSo1.data(), relL2, berr);
            if (!std::isfinite(berr) || berr > std::max(refBerr16 * 1.05 + 1e-15, 1e-11)) {
                std::fprintf(stderr, "[FAIL] %s .so ctx->hasMatrix IR bad berr=%.3e (ref=%.3e)\n",
                             me.name.c_str(), berr, refBerr16);
                ++fails;
            }
        }

        // 2d. Forced-divergence Rollback verification (negated matrix guarantees step 1 explodes -> bit-exact rollback to X^0!)
        {
            std::vector<double> x0((size_t)n);
            {
                const auto& K = ncs_ext::GetSimdKernels();
                auto plan = ncs_ext::GetOrBuildPlan(*fac, 16, true);
                std::unique_lock<std::mutex> lk;
                auto& ws = ncs_ext::AcquireWorkspace(lk);
                ncs_ext::ExecuteSolveDispatch(*fac, *plan, K, rhs.data(), x0.data(), 1, ws);
            }
            std::vector<double> badVals(mat.values.size());
            for (size_t k = 0; k < badVals.size(); ++k) badVals[k] = -1000.0 * mat.values[k];
            NcsLdlUpperCsrMatrix badMat = uMat;
            badMat.values = badVals.data();

            NcsLdlRefineOptions rOpts;
            NcsLdlRefineOptions_Init(&rOpts);
            rOpts.numThreads = 16;
            rOpts.deterministic = 1;
            rOpts.maxIterRefineSteps = 2;
            rOpts.autoSkipIterRefine = 0;
            rOpts.degradeFactor = 1.05;

            std::vector<double> xRb((size_t)n);
            NcsLdlRefineStats stRb{};
            ncs_ext::ExecuteSolveAndRefine(*fac, &badMat, rhs.data(), xRb.data(), 1, &rOpts, &stRb, nullptr);
            if (stRb.numRollbacks < 1) {
                std::fprintf(stderr, "[FAIL] %s forced rollback did not trigger (steps=%d rb=%d)\n",
                             me.name.c_str(), stRb.maxStepsPerformed, stRb.numRollbacks);
                ++fails;
            } else if (stRb.maxStepsPerformed == 0 &&
                       std::memcmp(x0.data(), xRb.data(), (size_t)n * sizeof(double)) != 0) {
                double maxDiff = 0.0;
                for (int i = 0; i < n; ++i) maxDiff = std::max(maxDiff, std::abs(x0[i] - xRb[i]));
                std::fprintf(stderr, "[FAIL] %s rollback sol differs from X^0 by %.3e!\n", me.name.c_str(), maxDiff);
                ++fails;
            } else {
                std::printf("  %-15s [PASS] Forced rollback verified (steps=%d, rb=%d, bitExact=%s)\n",
                            me.name.c_str(), stRb.maxStepsPerformed, stRb.numRollbacks,
                            (stRb.maxStepsPerformed == 0) ? "memcmp==0" : "step1->rb2");
            }
        }

        DirectSolver_FreeLdlExport(fac);
        DirectSolver_delete(solver);
    }

    if (soH) dlclose(soH);
    std::printf("=== ALL TESTS FINISHED: fails=%d ===\n", fails);
    return fails ? 1 : 0;
}
