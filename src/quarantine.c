#include "quarantine.h"
#include <stdlib.h>
#include <string.h>

static int compare_degree(const void *a, const void *b) {

    const RankedNode *x = a;
    const RankedNode *y = b;

    if (x->degree != y->degree)
        return x->degree > y->degree ? -1 : 1;

    return (x->node > y->node) - (x->node < y->node);
}

static int compare_risk(const void *a, const void *b) {

    const RankedNode *x = a;
    const RankedNode *y = b;

    if (x->infectedRuns != y->infectedRuns)
        return x->infectedRuns >
               y->infectedRuns ? -1 : 1;

    // Tie-break using node degree
    return compare_degree(a, b);
}

RankedNode *q_rank_nodes(
    const CSRGraph *graph,
    const unsigned int *riskCounts,
    int byRisk
) {

    if (byRisk && riskCounts == NULL)
        return NULL;

    RankedNode *ranking = malloc(
        graph->nodeCount * sizeof(RankedNode)
    );

    if (ranking == NULL)
        return NULL;

    for (int i = 0; i < graph->nodeCount; i++) {

        ranking[i].node = i;

        ranking[i].degree =
            graph->rowOffsets[i + 1] -
            graph->rowOffsets[i];

        ranking[i].infectedRuns =
            riskCounts ? riskCounts[i] : 0;
    }

    qsort(ranking, graph->nodeCount,
          sizeof(RankedNode),
          byRisk ? compare_risk : compare_degree);

    return ranking;
}

int q_make_mask(
    const CSRGraph *graph,
    QuarantineStrategy strategy,
    int budget,
    uint64_t seed,
    const unsigned int *riskCounts,
    NodeState *mask
) {

    int n = graph->nodeCount;

    if (budget < 0 || budget > n)
        return 0;

    memset(mask, 0, n * sizeof(NodeState));

    // Strategy 1: No quarantine
    if (strategy == Q_NONE)
        return 1;

    // Strategy 2: Random quarantine
    if (strategy == Q_RANDOM)
        return sim_initialize(mask, n, budget, seed);

    if (strategy != Q_DEGREE && strategy != Q_RISK)
        return 0;

    // Strategy 3 and 4: Degree and risk ranking
    RankedNode *ranking = q_rank_nodes(
        graph, riskCounts, strategy == Q_RISK
    );

    if (ranking == NULL)
        return 0;

    for (int i = 0; i < budget; i++)
        mask[ranking[i].node] = 1;

    free(ranking);

    return 1;
}
