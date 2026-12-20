#define _POSIX_C_SOURCE 200809L

#include "monte_carlo.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static FILE *open_csv(const char *prefix,
                      const char *suffix) {

    char filename[512];

    int length = snprintf(filename, sizeof(filename),
                          "%s_%s.csv", prefix, suffix);

    if (length < 0 || length >= (int)sizeof(filename))
        return NULL;

    return fopen(filename, "w");
}

int main(int argc, char *argv[]) {

    if (argc != 8) {
        printf("Usage: graph initial steps probability "
               "runs seed output_prefix\n");
        return 1;
    }

    MCConfig config = {
        .initial = atoi(argv[2]),
        .steps = atoi(argv[3]),
        .probability = atoi(argv[4]),
        .runs = atoi(argv[5]),
        .seed = strtoull(argv[6], NULL, 10)
    };

    CSRGraph graph;

    if (!csr_load(argv[1], &graph))
        return 1;

    MCResult result;

    struct timespec start, end;

    clock_gettime(CLOCK_MONOTONIC, &start);

    // Baseline: No quarantine
    if (!mc_run(&graph, &config, NULL, &result)) {
        csr_free(&graph);
        return 1;
    }

    clock_gettime(CLOCK_MONOTONIC, &end);

    double elapsed =
        (end.tv_sec - start.tv_sec) +
        (end.tv_nsec - start.tv_nsec) / 1e9;

    FILE *runs = open_csv(argv[7], "runs");
    FILE *curve = open_csv(argv[7], "curve");
    FILE *risk = open_csv(argv[7], "risk_counts");

    if (!runs || !curve || !risk) {

        if (runs) fclose(runs);
        if (curve) fclose(curve);
        if (risk) fclose(risk);

        mc_free(&result);
        csr_free(&graph);

        return 1;
    }

    fprintf(runs, "Run,FinalInfected\n");
    fprintf(curve, "Step,AverageInfected\n");
    fprintf(risk, "NodeID,InfectedRuns,TotalRuns\n");

    size_t minimum = result.runFinals[0];
    size_t maximum = result.runFinals[0];

    for (int run = 0; run < config.runs; run++) {

        size_t infected = result.runFinals[run];

        fprintf(runs, "%d,%zu\n", run + 1, infected);

        if (infected < minimum)
            minimum = infected;

        if (infected > maximum)
            maximum = infected;
    }

    for (int step = 0; step <= config.steps; step++) {

        double average =
            (double)result.stepTotals[step] / config.runs;

        fprintf(curve, "%d,%.4f\n", step, average);
    }

    for (int i = 0; i < graph.nodeCount; i++) {

        fprintf(risk, "%d,%u,%d\n",
                i, result.infectionCounts[i], config.runs);
    }

    double average =
        (double)result.stepTotals[config.steps] /
        config.runs;

    printf("Total Nodes: %d\n", graph.nodeCount);
    printf("Monte Carlo Runs: %d\n", config.runs);
    printf("Infection Steps: %d\n", config.steps);
    printf("Minimum Infected: %zu\n", minimum);
    printf("Maximum Infected: %zu\n", maximum);
    printf("Average Infected: %.2f\n", average);

    printf("Average Infection: %.2f%%\n",
           average * 100.0 / graph.nodeCount);

    printf("Execution Time: %.6f seconds\n", elapsed);

    fclose(runs);
    fclose(curve);
    fclose(risk);

    mc_free(&result);
    csr_free(&graph);

    return 0;
}
