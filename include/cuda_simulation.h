#ifndef CUDA_SIMULATION_H
#define CUDA_SIMULATION_H

#ifdef __cplusplus
extern "C" {
#endif

#include "monte_carlo.h"

int cuda_mc_run(
    const CSRGraph *graph,
    const MCConfig *config,
    const NodeState *quarantineMask,
    MCResult *result,
    double *kernelSeconds
);

#ifdef __cplusplus
}
#endif

#endif
