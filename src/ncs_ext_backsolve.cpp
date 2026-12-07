#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "NcsLdlExtRefine.h"
#include "platform_arch.hpp"
#include "simd_kernels.hpp"
#include "solve_plan.hpp"
#include "iter_refine.hpp"

#include <algorithm>
#include <cstring>
#include <mutex>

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

    // Channel 1: If NcsLdlRefineContextExt is packed in ctx->reserved, run full Solve + Iterative Refinement
    const NcsLdlRefineContextExt* refExt = NcsLdlUnpackRefineContext(ctx);
    if (refExt != nullptr) {
        try {
            NcsLdlRefineOptions effOpts;
            if (refExt->options != nullptr) {
                effOpts = *(refExt->options);
            } else {
                NcsLdlRefineOptions_Init(&effOpts);
            }
            if (effOpts.numThreads <= 0 && ctx != nullptr && ctx->numThreads > 0) {
                effOpts.numThreads = ctx->numThreads;
            }
            if (effOpts.deterministic == 0 && ctx != nullptr && ctx->reserved[0] != 0) {
                effOpts.deterministic = ctx->reserved[0];
            }
            return ncs_ext::ExecuteSolveAndRefine(*factor, refExt->matrix, rhs, rhs, nRhs,
                                                  &effOpts, refExt->statsOut, refExt->perRhsStepsOut);
        } catch (...) {
            return NCS_LDL_RETCODE_INTERNAL_ERROR;
        }
    }

    // Pure 7-step LDL^T BackSolve fast path
    if (nRhs == 0) {
        return NCS_LDL_RETCODE_SUCCESS;
    }
    if (factor->n == 0) {
        std::memset(rhs, 0, (size_t)factor->nOld * (size_t)nRhs * sizeof(double));
        return NCS_LDL_RETCODE_SUCCESS;
    }

    int reqThreads = (ctx != nullptr && ctx->numThreads > 0) ? ctx->numThreads : ncs_ext::DefaultThreadCount();
    if (reqThreads < 1) reqThreads = 1;
    const bool deterministic = (ctx != nullptr && ctx->reserved[0] != 0) || ncs_ext::EnvDeterministicEnabled();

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

extern "C" __attribute__((visibility("default")))
int ncs_ldl_external_solve_refine(const NcsLdlFactorData* factor,
                                  const NcsLdlUpperCsrMatrix* matrix,
                                  const double* rhs,
                                  double* sol,
                                  int nRhs,
                                  const NcsLdlRefineOptions* opts,
                                  NcsLdlRefineStats* statsOut,
                                  int32_t* perRhsStepsOut) {
    if (factor == nullptr) {
        return NCS_LDL_RETCODE_INTERNAL_ERROR;
    }
    if (factor->magic != NCS_LDL_EXPORT_MAGIC ||
        factor->version != NCS_LDL_EXPORT_VERSION ||
        factor->scalarType != NCS_LDL_SCALAR_REAL_DOUBLE) {
        return NCS_LDL_RETCODE_NOT_IMPLEMENTED;
    }
    if (nRhs < 0 || (nRhs > 0 && (rhs == nullptr || sol == nullptr))) {
        return NCS_LDL_RETCODE_INTERNAL_ERROR;
    }
    if (factor->n < 0 || factor->nOld < factor->n || factor->nSup < 0) {
        return NCS_LDL_RETCODE_INTERNAL_ERROR;
    }

    try {
        return ncs_ext::ExecuteSolveAndRefine(*factor, matrix, rhs, sol, nRhs,
                                              opts, statsOut, perRhsStepsOut);
    } catch (...) {
        return NCS_LDL_RETCODE_INTERNAL_ERROR;
    }
}
