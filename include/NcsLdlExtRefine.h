/*
 * NcsLdlExtRefine.h
 * Self-contained C/C++ ABI contract for unified LDL^T BackSolve + Iterative Refinement.
 * Compatible with x86_64 (AVX-512 / AVX2) and ARM64 (SVE / NEON) as well as direct
 * C++ source-level integration inside NCSolver (direct field-init, ABI-clean).
 */

#ifndef NCS_LDL_EXT_REFINE_H
#define NCS_LDL_EXT_REFINE_H

#include "NcsLdlFactorExport.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Standalone exported symbol for combined solve + iterative refinement */
#define NCS_LDL_EXTERNAL_SOLVE_REFINE_SYMBOL "ncs_ldl_external_solve_refine"

/**
 * Iterative refinement convergence/stopping strategy.
 */
enum NcsLdlRefineStrategy {
    /* Default: Normwise scaled backward error eta = ||b-Ax||_inf / (||A||_inf ||x||_inf + ||b||_inf)
     * paired with componentwise backward error berr, machine-epsilon floor (5*eps), Arioli-Demmel-Duff
     * stagnation early-stop, singular nullspace/raw-residual explosion guard, and final-step rollback verification. */
    NCS_LDL_REFINE_STRATEGY_IMPROVED = 0,

    /* Legacy compatibility mode: unscaled 2-norm relative residual ||b-Ax||_2 / ||b||_2 paired
     * with componentwise berr (matching legacy NCSolver formulas, with final-step rollback verified). */
    NCS_LDL_REFINE_STRATEGY_LEGACY = 1
};

/**
 * Original symmetric matrix stored in upper-triangular CSR format (col >= row).
 * Supports both 32-bit (int32_t) and 64-bit (int64_t) row pointer arrays.
 * Maps 1-to-1 to NCSolver 3.7.3+ NcsLdlBackSolveContext (hasMatrix/n/ptr/ids/val).
 */
typedef struct NcsLdlUpperCsrMatrix {
    int32_t        n;          /* Matrix dimension; must equal factor->nOld */
    int32_t        useLongPtr; /* 0: use rowPtr32; 1: use rowPtr64 */
    const int32_t* rowPtr32;   /* Length n + 1 when useLongPtr == 0 */
    const int64_t* rowPtr64;   /* Length n + 1 when useLongPtr == 1 */
    const int32_t* colIndices; /* Upper-triangular column indices (0-based, i <= j) */
    const double*  values;     /* Upper-triangular nonzero values */
} NcsLdlUpperCsrMatrix;

/**
 * Runtime options controlling iterative refinement.
 * Maps 1-to-1 to NCSolver cDirectOptions + cStats::numPerturbPivots.
 */
typedef struct NcsLdlRefineOptions {
    uint32_t structSize;          /* sizeof(NcsLdlRefineOptions) */
    int32_t  maxIterRefineSteps;  /* Max refinement steps (default: 2; <= 0 disables refinement) */
    double   iterRefineThreshold; /* Residual/backward-error target (default: 1e-16; floored at 5*eps in IMPROVED mode) */
    double   berrThreshold;       /* Componentwise berr target (<= 0: auto from iterRefineThreshold) */
    double   degradeFactor;       /* Rollback threshold multiplier when metric worsens (default: 10.0) */
    double   stagnationFactor;    /* Stagnation early-stop ratio rho in (0,1) (default: 0.5; >=1 disables) */
    int32_t  autoSkipIterRefine;  /* -1: auto (skip if numPerturbPivots==0 && perturbMagOption!=11), 0: never skip, 1: skip if numPerturbPivots==0 */
    int32_t  numPerturbPivots;    /* Perturbed pivot count from Factorize stats (cStats::numPerturbPivots) */
    int32_t  perturbMagOption;    /* Perturbation option used in Factorize (default: 10) */
    int32_t  strategy;            /* NcsLdlRefineStrategy (default: NCS_LDL_REFINE_STRATEGY_IMPROVED) */
    int32_t  numThreads;          /* <= 0: use OMP_NUM_THREADS or hardware concurrency */
    int32_t  deterministic;       /* != 0: enforce bit-exact deterministic parallel execution */
    int32_t  verbose;             /* != 0: log per-step / summary refinement diagnostics to stdout */
} NcsLdlRefineOptions;

/**
 * Output statistics from iterative refinement.
 * maxStepsPerformed maps directly to NCSolver cStats::numIterRefineSteps.
 */
typedef struct NcsLdlRefineStats {
    int32_t maxStepsPerformed; /* Max accepted refinement steps across all RHS (= cStats::numIterRefineSteps) */
    int32_t numRollbacks;      /* Number of RHS columns that triggered degradation rollback */
    int32_t skippedByAutoSkip; /* 1 if refinement was skipped via autoSkipIterRefine */
    int32_t padding;           /* Padding; always 0 */
    double  firstResMetric;    /* Worst initial residual metric across RHS */
    double  lastResMetric;     /* Worst final accepted residual metric across RHS */
    double  firstBerr;         /* Worst initial componentwise backward error across RHS */
    double  lastBerr;          /* Worst final accepted componentwise backward error across RHS */
} NcsLdlRefineStats;

/**
 * Initialize NcsLdlRefineOptions with standard defaults (direct field-by-field initialization).
 */
static inline void NcsLdlRefineOptions_Init(NcsLdlRefineOptions* opts) {
    if (!opts) return;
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
 * Standalone entry point performing initial LDL^T BackSolve followed by iterative refinement.
 *
 * @param factor         Exported LDL^T factor snapshot (magic/version validated before dereference)
 * @param matrix         Original symmetric matrix A in upper-triangular CSR (may be NULL if refinement is disabled/skipped)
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
