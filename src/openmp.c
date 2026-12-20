#include "openmp_eval.h"
#include <omp.h>
#include <stdlib.h>
#include <stdio.h>

static int compare_degree(const void *a, const void *b) {

    const RankedNode *x = a;
    const RankedNode *y = b;

    if (x->degree != y->degree)
        return x->degree > y->degree ? -1 : 1;

    return (x->node > y->node) -
           (x->node < y->node);
}

static int compare_risk(const void *a, const void *b) {

    const RankedNode *x = a;
    const RankedNode *y = b;

    if (x->infectedRuns != y->infectedRuns)
        return x->infectedRuns >
               y->infectedRuns ? -1 : 1;

    return compare_degree(a, b);
}

static void merge(
    RankedNode *source,
    RankedNode *destination,
    int left, int middle, int right,
    int (*compare)(const void *, const void *)
) {

    int i = left;
    int j = middle;
    int k = left;

    while (i < middle && j < right) {

        if (compare(&source[i], &source[j]) <= 0)
            destination[k++] = source[i++];
        else
            destination[k++] = source[j++];
    }

    while (i < middle)
        destination[k++] = source[i++];

    while (j < right)
        destination[k++] = source[j++];
}

RankedNode *omp_rank_nodes(
    const CSRGraph *graph,
    const unsigned int *riskCounts,
    int byRisk
) {

    int n = graph->nodeCount;

    if (n <= 0 || (byRisk && !riskCounts))
        return NULL;

    RankedNode *ranking = malloc(
        n * sizeof(RankedNode)
    );

    RankedNode *temporary = malloc(
        n * sizeof(RankedNode)
    );

    if (!ranking || !temporary) {
        free(ranking);
        free(temporary);
        return NULL;
    }

    // Dynamic scheduling for node ranking preparation
    #pragma omp parallel for schedule(dynamic, 1024)
    for (int i = 0; i < n; i++) {

        ranking[i].node = i;

        ranking[i].degree =
            graph->rowOffsets[i + 1] -
            graph->rowOffsets[i];

        ranking[i].infectedRuns =
            riskCounts ? riskCounts[i] : 0;
    }

    int (*compare)(const void *, const void *) =
        byRisk ? compare_risk : compare_degree;

    int chunks = omp_get_max_threads() * 4;

    if (chunks > n)
        chunks = n;

    // Parallel chunk sorting
    #pragma omp parallel for schedule(dynamic, 1)
    for (int c = 0; c < chunks; c++) {

        int start = (long long)n * c / chunks;

        int end =
            (long long)n * (c + 1) / chunks;

        qsort(ranking + start, end - start,
              sizeof(RankedNode), compare);
    }

    // Parallel merging of sorted chunks
    for (int width = 1; width < chunks; width *= 2) {

        #pragma omp parallel for schedule(dynamic, 1)
        for (int c = 0; c < chunks; c += 2 * width) {

            int middleChunk = c + width;
            int rightChunk = c + 2 * width;

            if (middleChunk > chunks)
                middleChunk = chunks;

            if (rightChunk > chunks)
                rightChunk = chunks;

            int left =
                (long long)n * c / chunks;

            int middle =
                (long long)n * middleChunk / chunks;

            int right =
                (long long)n * rightChunk / chunks;

            merge(ranking, temporary,
                  left, middle, right, compare);
        }

        RankedNode *swap = ranking;
        ranking = temporary;
        temporary = swap;
    }

    free(temporary);

    return ranking;
}

int omp_evaluate(
    const CSRGraph *graph,
    const MCConfig *config,
    NodeState *masks[4],
    MCResult results[4],
    double times[4]
) {

    int success[4] = {0};

    // Dynamic scheduling of quarantine strategies
    #pragma omp parallel for schedule(dynamic, 1)
    for (int strategy = 0; strategy < 4; strategy++) {

        double start = omp_get_wtime();

        int thread = omp_get_thread_num();

        #pragma omp critical
        {
            printf("Thread %d evaluating strategy %d\n",
                   thread, strategy);
        }

        success[strategy] = mc_run(
            graph, config, masks[strategy],
            &results[strategy]
        );

        times[strategy] = omp_get_wtime() - start;
    }

    for (int i = 0; i < 4; i++) {
        if (!success[i])
            return 0;
    }

    return 1;
}
