#ifndef MONTE_CARLO_H
#define MONTE_CARLO_H

#include "simulation.h"

typedef struct {
    int initial;
    int steps;
    int probability;
    int runs;
    uint64_t seed;
} MCConfig;

typedef struct {
    uint64_t *stepTotals;
    unsigned int *infectionCounts;
    size_t *runFinals;
} MCResult;

int mc_run(const CSRGraph *graph,
           const MCConfig *config,
           const NodeState *quarantineMask,
           MCResult *result);

void mc_free(MCResult *result);

#endif
