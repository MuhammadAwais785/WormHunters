#ifndef OPENMP_EVAL_H
#define OPENMP_EVAL_H

#include "quarantine.h"

RankedNode *omp_rank_nodes(
    const CSRGraph *graph,
    const unsigned int *riskCounts,
    int byRisk
);

int omp_evaluate(
    const CSRGraph *graph,
    const MCConfig *config,
    NodeState *masks[4],
    MCResult results[4],
    double times[4]
);

#endif
