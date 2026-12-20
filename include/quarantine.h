#ifndef QUARANTINE_H
#define QUARANTINE_H

#include "monte_carlo.h"

typedef enum {
    Q_NONE,
    Q_RANDOM,
    Q_DEGREE,
    Q_RISK
} QuarantineStrategy;

typedef struct {
    int node;
    size_t degree;
    unsigned int infectedRuns;
} RankedNode;

RankedNode *q_rank_nodes(
    const CSRGraph *graph,
    const unsigned int *riskCounts,
    int byRisk
);

int q_make_mask(
    const CSRGraph *graph,
    QuarantineStrategy strategy,
    int budget,
    uint64_t seed,
    const unsigned int *riskCounts,
    NodeState *mask
);

#endif
