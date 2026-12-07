/*
 * NcsLdlExtRefine.h
 * Self-contained C/C++ ABI contract for external LDL^T BackSolve + Iterative Refinement.
 * Compatible with both x86_64 and ARM64 (aarch64).
 */

#ifndef NCS_LDL_EXT_REFINE_H
#define NCS_LDL_EXT_REFINE_H

#include "NcsLdlFactorExport.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Magic tag stored in NcsLdlBackSolveContext::reserved[1] when refinement context is attached */
#define NCS_LDL_REFINE_EXT_MAGIC   0x4E435246u /* "NCRF" */
#define NCS_LDL_REFINE_EXT_VERSION 1u

/* Standalone exported symbol for combined solve + iterative refinement */
#define NCS_LDL_EXTERNAL_SOLVE_REFINE_SYMBOL "ncs_ldl_external_solve_refine"

/**
 * Iterative refinement convergence/stopping strategy.
 */
enum NcsLdlRefineStrategy {
    /* Default: Normwise scaled backward error eta = ||b-Ax||_inf / (||A||_inf ||x||_inf + ||b||_inf)
     * paired with componentwise backward error berr, machine-epsilon floor, Arioli-Demmel-Duff
     * stagnation early-stop, nullspace blow-up guard, and final-step rollback verification. */
    NCS_LDL_REFINE_STRATEGY_IMPROVED = 0,

    /* Legacy compatibility mode: unscaled 2-norm relative residual ||b-Ax||_2 / ||b||_2 paired
     * with componentwise berr (matching legacy refine.txt formulas, with final-step rollback fixed). */
    NCS_LDL_REFINE_STRATEGY_LEGACY = 1
};

/**
 * Original symmetric matrix stored in upper-triangular CSR format (col >= row).
 * Supports both 32-bit (int32_t) and 64-bit (int64_t) row pointer arrays.
 */
typedef struct NcsLdlUpperCsrMatrix {
    int32_t        n;          /* Matrix dimension; must equal factor->nOld */
    int32_t        useLongPtr; /* 0: use rowPtr32; 1: use rowPtr64 */
    const int32_t* rowPtr32;   /* Length n + 1 when useLongPtr == 0 */
    const int64_t* rowPtr64;   /* Length n + 1 when useLongPtr == 1 */
    const int32_t* colIndices; /* Upper-triangular column indices (0-based) */
    const double*  values;     /* Upper-triangular nonzero values */
} NcsLdlUpperCsrMatrix;

/**
 * Runtime options controlling iterative refinement.
 */
typedef struct NcsLdlRefineOptions {
    uint32_t structSize;          /* sizeof(NcsLdlRefineOptions) */
    int32_t  maxIterRefineSteps;  /* Max refinement steps (default: 2; <= 0 disables refinement) */
    double   iterRefineThreshold; /* Residual/backward-error target (default: 1e-16) */
    double   berrThreshold;       /* Componentwise berr target (<= 0: auto from iterRefineThreshold) */
    double   degradeFactor;       /* Rollback threshold multiplier when metric worsens (default: 10.0) */
    double   stagnationFactor;    /* Stagnation early-stop ratio rho in (0,1) (default: 0.5; >=1 disables) */
    int32_t  autoSkipIterRefine;  /* -1: auto (skip if numPerturbPivots==0 && perturbMagOption!=11), 0: never skip, 1: skip if numPerturbPivots==0 */
    int32_t  numPerturbPivots;    /* Perturbed pivot count from Factorize stats */
    int32_t  perturbMagOption;    /* Perturbation option used in Factorize (default: 10) */
    int32_t  strategy;            /* NcsLdlRefineStrategy (default: NCS_LDL_REFINE_STRATEGY_IMPROVED) */
    int32_t  numThreads;          /* <= 0: use OMP_NUM_THREADS or hardware concurrency */
    int32_t  deterministic;       /* != 0: enforce bit-exact deterministic parallel execution */
    int32_t  verbose;             /* != 0: log per-step / summary refinement diagnostics to stdout */
} NcsLdlRefineOptions;

/**
 * Output statistics from iterative refinement.
 */
typedef struct NcsLdlRefineStats {
    int32_t maxStepsPerformed; /* Max accepted refinement steps across all RHS (= cStats::numIterRefineSteps) */
    int32_t numRollbacks;      /* Number of RHS columns that triggered degradation rollback */
    int32_t skippedByAutoSkip; /* 1 if refinement was skipped via autoSkipIterRefine */
    int32_t reserved;
    double  firstResMetric;    /* Worst initial residual metric across RHS */
    double  lastResMetric;     /* Worst final accepted residual metric across RHS */
    double  firstBerr;         /* Worst initial componentwise backward error across RHS */
    double  lastBerr;          /* Worst final accepted componentwise backward error across RHS */
} NcsLdlRefineStats;

/**
 * Extension payload attachable to NcsLdlBackSolveContext::reserved via NcsLdlPackRefineContext.
 * Notice: when calling via NcsLdlBackSolveContext, `rhs` passed to ncs_ldl_external_backsolve
 * holds the input RHS B on entry and is overwritten in place with the refined solution X.
 */
typedef struct NcsLdlRefineContextExt {
    uint32_t                    magic;          /* NCS_LDL_REFINE_EXT_MAGIC */
    uint32_t                    version;        /* NCS_LDL_REFINE_EXT_VERSION */
    const NcsLdlUpperCsrMatrix* matrix;         /* Original symmetric upper-CSR matrix A */
    const NcsLdlRefineOptions*  options;        /* Refinement options (NULL -> defaults) */
    NcsLdlRefineStats*          statsOut;       /* Optional output stats (may be NULL) */
    int32_t*                    perRhsStepsOut; /* Optional length-nRhs accepted step counts (may be NULL) */
} NcsLdlRefineContextExt;

/**
 * Initialize NcsLdlRefineOptions with standard defaults.
 */
static inline void NcsLdlRefineOptions_Init(NcsLdlRefineOptions* opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->structSize          = (uint32_t)sizeof(NcsLdlRefineOptions);
    opts->maxIterRefineSteps  = 2;
    opts->iterRefineThreshold = 1e-16;
    opts->berrThreshold       = 0.0; /* auto */
    opts->degradeFactor       = 10.0;
    opts->stagnationFactor    = 0.5;
    opts->autoSkipIterRefine  = -1;
    opts->numPerturbPivots    = 0;
    opts->perturbMagOption    = 10;
    opts->strategy            = NCS_LDL_REFINE_STRATEGY_IMPROVED;
    opts->numThreads          = 0;
    opts->deterministic       = 0;
    opts->verbose             = 0;
}

/**
 * Pack NcsLdlRefineContextExt pointer safely into NcsLdlBackSolveContext::reserved.
 * Layout in ctx->reserved:
 *   reserved[0]    : deterministic flag (0 or 1)
 *   reserved[1]    : NCS_LDL_REFINE_EXT_MAGIC
 *   reserved[2..3] : 64-bit pointer to NcsLdlRefineContextExt (alignment-safe memcpy)
 */
static inline void NcsLdlPackRefineContext(NcsLdlBackSolveContext* ctx,
                                           int32_t numThreads,
                                           int32_t deterministic,
                                           const NcsLdlRefineContextExt* ext) {
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));
    ctx->numThreads  = numThreads;
    ctx->reserved[0] = deterministic;
    if (ext != NULL) {
        uintptr_t rawPtr = (uintptr_t)ext;
        uint64_t  u64Ptr = (uint64_t)rawPtr;
        ctx->reserved[1] = (int32_t)NCS_LDL_REFINE_EXT_MAGIC;
        memcpy(&ctx->reserved[2], &u64Ptr, sizeof(uint64_t));
    }
}

static inline const NcsLdlRefineContextExt* NcsLdlUnpackRefineContext(const NcsLdlBackSolveContext* ctx) {
    if (!ctx || (uint32_t)ctx->reserved[1] != NCS_LDL_REFINE_EXT_MAGIC) {
        return NULL;
    }
    uint64_t u64Ptr = 0;
    memcpy(&u64Ptr, &ctx->reserved[2], sizeof(uint64_t));
    const NcsLdlRefineContextExt* ext = (const NcsLdlRefineContextExt*)(uintptr_t)u64Ptr;
    if (!ext || ext->magic != NCS_LDL_REFINE_EXT_MAGIC || ext->version != NCS_LDL_REFINE_EXT_VERSION) {
        return NULL;
    }
    return ext;
}

/**
 * Standalone entry point performing initial LDL^T BackSolve followed by iterative refinement.
 *
 * @param factor         Exported LDL^T factor snapshot (magic/version validated before dereference)
 * @param matrix         Original symmetric matrix A in upper-triangular CSR (may be NULL if maxIterRefineSteps == 0)
 * @param rhs            Input right-hand side B (nOld x nRhs, column-major)
 * @param sol            Output solution X (nOld x nRhs, column-major); MAY alias `rhs` for in-place execution
 * @param nRhs           Number of right-hand side columns
 * @param opts           Refinement & threading options (NULL uses defaults from NcsLdlRefineOptions_Init)
 * @param statsOut       Optional summary statistics output (may be NULL)
 * @param perRhsStepsOut Optional array of length nRhs receiving accepted refinement steps per column (may be NULL)
 * @return NCS_LDL_RETCODE_SUCCESS (0), NCS_LDL_RETCODE_NOT_IMPLEMENTED (11), or NCS_LDL_RETCODE_INTERNAL_ERROR (8)
 */
int ncs_ldl_external_solve_refine(const NcsLdlFactorData* factor,
                                  const NcsLdlUpperCsrMatrix* matrix,
                                  const double* rhs,
                                  double* sol,
                                  int nRhs,
                                  const NcsLdlRefineOptions* opts,
                                  NcsLdlRefineStats* statsOut,
                                  int32_t* perRhsStepsOut);

typedef int (*NcsLdlExternalSolveRefineFn)(const NcsLdlFactorData* factor,
                                           const NcsLdlUpperCsrMatrix* matrix,
                                           const double* rhs,
                                           double* sol,
                                           int nRhs,
                                           const NcsLdlRefineOptions* opts,
                                           NcsLdlRefineStats* statsOut,
                                           int32_t* perRhsStepsOut);

#ifdef __cplusplus
}
#endif

#endif /* NCS_LDL_EXT_REFINE_H */
