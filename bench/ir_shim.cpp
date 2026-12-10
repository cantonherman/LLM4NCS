#include "NcsLdlFactorExport.h"
#include "NcsLdlExtRefine.h"
#include "platform_arch.hpp"
#include "simd_kernels.hpp"
#include "solve_plan.hpp"
#include "iter_refine.hpp"

extern "C" __attribute__((visibility("default")))
int ext_solve_refine_entry(const NcsLdlFactorData* factor,
                           const NcsLdlUpperCsrMatrix* matrix,
                           const double* rhs,
                           double* sol,
                           int nRhs,
                           const NcsLdlRefineOptions* opts,
                           NcsLdlRefineStats* statsOut,
                           int32_t* perRhsStepsOut) {
    if (!factor) return NCS_LDL_RETCODE_INTERNAL_ERROR;
    return ncs_ext::ExecuteSolveAndRefine(*factor, matrix, rhs, sol, nRhs, opts, statsOut, perRhsStepsOut);
}
