#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "NcsLdlFactorExport.h"
#include "platform_arch.hpp"
#include "simd_kernels.hpp"
#include "solve_plan.hpp"
#include "iter_refine.hpp"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>

namespace {

template <typename T, typename = void>
struct ContextHasMatrixView : std::false_type {};

template <typename T>
struct ContextHasMatrixView<
    T,
    std::void_t<decltype(std::declval<const T&>().hasMatrix),
                decltype(std::declval<const T&>().n),
                decltype(std::declval<const T&>().ptr),
                decltype(std::declval<const T&>().ids),
                decltype(std::declval<const T&>().val)>> : std::true_type {};

[[maybe_unused]] inline int EnvRefineSteps() noexcept {
    const char* v = std::getenv("NCS_LDL_BACKSOLVE_REFINE_STEPS");
    if (!v || !*v) return 0;
    const int k = std::atoi(v);
    return (k > 0) ? k : 0;
}

[[maybe_unused]] inline bool EnvRefineLegacy() noexcept {
    const char* v = std::getenv("NCS_LDL_BACKSOLVE_REFINE_LEGACY");
    return (v && (v[0] == '1' || v[0] == 'y' || v[0] == 'Y'));
}

} // namespace

// Note: Per NCSolver 3.7.3+ ABI contract, NcsLdlBackSolveContext offset +4 is `hasMatrix`
// (never use `reserved[]`). Default mode executes pure BackSolve; when NCSolver 3.7.3+
// supplies the upper-CSR matrix view (`ctx->hasMatrix != 0`) and the caller opts in via
// `NCS_LDL_BACKSOLVE_REFINE_STEPS=K`, v6.0 routes directly into unified pipelined Solve+IR.
extern "C" __attribute__((visibility("default")))
int ncs_ldl_external_backsolve(const NcsLdlFactorData* factor, double* rhs, int nRhs,
                               const NcsLdlBackSolveContext* ctx) {
    if (factor == nullptr) {
        return NCS_LDL_RETCODE_INTERNAL_ERROR;
    }
    if (factor->magic != NCS_LDL_EXPORT_MAGIC ||
        factor->version != NCS_LDL_EXPORT_VERSION ||
        factor->scalarType != NCS_LDL_SCALAR_REAL_DOUBLE) {
        return NCS_LDL_RETCODE_NOT_IMPLEMENTED;
    }
    if (nRhs < 0 || (nRhs > 0 && rhs == nullptr)) {
        return NCS_LDL_RETCODE_INTERNAL_ERROR;
    }
    if (factor->n < 0 || factor->nOld < factor->n || factor->nSup < 0) {
        return NCS_LDL_RETCODE_INTERNAL_ERROR;
    }
    if (nRhs == 0) {
        return NCS_LDL_RETCODE_SUCCESS;
    }
    if (factor->n == 0) {
        std::fill_n(rhs, (size_t)factor->nOld * (size_t)nRhs, 0.0);
        return NCS_LDL_RETCODE_SUCCESS;
    }

    int reqThreads = (ctx != nullptr && ctx->numThreads > 0) ? ctx->numThreads : ncs_ext::DefaultThreadCount();
    if (reqThreads < 1) reqThreads = 1;
    const bool deterministic = ncs_ext::EnvDeterministicEnabled();

    try {
        if constexpr (ContextHasMatrixView<NcsLdlBackSolveContext>::value) {
            const int refineSteps = EnvRefineSteps();
            if (refineSteps > 0 && ctx != nullptr && ctx->hasMatrix != 0 &&
                ctx->n == factor->nOld && ctx->ptr != nullptr &&
                ctx->ids != nullptr && ctx->val != nullptr) {
                NcsLdlUpperCsrMatrix uMat{};
                uMat.n = ctx->n;
                if constexpr (sizeof(*ctx->ptr) == sizeof(int64_t)) {
                    uMat.useLongPtr = 1;
                    uMat.rowPtr64 = reinterpret_cast<const int64_t*>(ctx->ptr);
                } else {
                    uMat.useLongPtr = 0;
                    uMat.rowPtr32 = reinterpret_cast<const int32_t*>(ctx->ptr);
                }
                uMat.colIndices = reinterpret_cast<const int32_t*>(ctx->ids);
                uMat.values = ctx->val;

                NcsLdlRefineOptions rOpts;
                NcsLdlRefineOptions_Init(&rOpts);
                rOpts.numThreads = reqThreads;
                rOpts.deterministic = deterministic ? 1 : 0;
                rOpts.maxIterRefineSteps = refineSteps;
                rOpts.autoSkipIterRefine = 0;
                if (EnvRefineLegacy()) {
                    rOpts.strategy = NCS_LDL_REFINE_STRATEGY_LEGACY;
                }
                return ncs_ext::ExecuteSolveAndRefine(*factor, &uMat, rhs, rhs, nRhs, &rOpts, nullptr, nullptr);
            }
        }

        const ncs_ext::SimdKernels& K = ncs_ext::GetSimdKernels();
        auto plan = ncs_ext::GetOrBuildPlan(*factor, reqThreads, deterministic);
        std::unique_lock<std::mutex> wsLock;
        ncs_ext::Workspace& ws = ncs_ext::AcquireWorkspace(wsLock);
        ncs_ext::ExecuteSolveDispatch(*factor, *plan, K, rhs, rhs, nRhs, ws);
        return NCS_LDL_RETCODE_SUCCESS;
    } catch (...) {
        return NCS_LDL_RETCODE_INTERNAL_ERROR;
    }
}
