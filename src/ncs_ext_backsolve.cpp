#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "NcsLdlFactorExport.h"
#include "platform_arch.hpp"
#include "simd_kernels.hpp"
#include "solve_plan.hpp"

#include <cstring>
#include <mutex>

// Note: Per NCSolver 3.7.3+ ABI contract, NcsLdlBackSolveContext offset +4 is `hasMatrix`
// (no longer `reserved[0]`). This entry point strictly reads only `ctx->numThreads` and
// controls deterministic mode via `NCS_EXTERNAL_LDL_DETERMINISTIC=1`.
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
        std::memset(rhs, 0, (size_t)factor->nOld * (size_t)nRhs * sizeof(double));
        return NCS_LDL_RETCODE_SUCCESS;
    }

    int reqThreads = (ctx != nullptr && ctx->numThreads > 0) ? ctx->numThreads : ncs_ext::DefaultThreadCount();
    if (reqThreads < 1) reqThreads = 1;
    const bool deterministic = ncs_ext::EnvDeterministicEnabled();

    try {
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
