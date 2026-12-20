#define _POSIX_C_SOURCE 200809L

#include "quarantine.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static FILE *open_result(const char *prefix,
                         const char *suffix) {

    char filename[512];

    int length = snprintf(
        filename, sizeof(filename),
        "%s_%s.csv", prefix, suffix
    );

    if (length < 0 || length >= (int)sizeof(filename))
        return NULL;

    return fopen(filename, "w");
}

int main(int argc, char *argv[]) {

    if (argc != 10) {
        printf("Usage: graph risk_counts initial steps "
               "probability runs budget seed prefix\n");
        return 1;
    }

    MCConfig config = {
        .initial = atoi(argv[3]),
        .steps = atoi(argv[4]),
        .probability = atoi(argv[5]),
        .runs = atoi(argv[6]),
        .seed = strtoull(argv[8], NULL, 10)
    };

    int budget = atoi(argv[7]);

    CSRGraph graph;

    if (!csr_load(argv[1], &graph))
        return 1;

    int n = graph.nodeCount;

    if (budget < 0 || budget > n) {
        csr_free(&graph);
        return 1;
    }

    unsigned int *riskCounts = calloc(
        n, sizeof(unsigned int)
    );

    NodeState *mask = calloc(n, sizeof(NodeState));

    FILE *riskFile = fopen(argv[2], "r");

    FILE *summary = open_result(argv[9], "summary");
    FILE *curve = open_result(argv[9], "curve");
    FILE *rankFile = open_result(argv[9], "ranking");
    FILE *selected = open_result(argv[9], "selected");

    RankedNode *ranking = NULL;

    int status = 1;

    if (!riskCounts || !mask || !riskFile ||
        !summary || !curve || !rankFile || !selected)
        goto cleanup;

    // Read baseline Monte Carlo risk counts
    char header[256];

    if (!fgets(header, sizeof(header), riskFile))
        goto cleanup;

    int trainingRuns = 0;

    for (int i = 0; i < n; i++) {

        int node, totalRuns;
        unsigned int count;

        if (fscanf(riskFile, "%d,%u,%d",
                   &node, &count, &totalRuns) != 3)
            goto cleanup;

        if (node != i || totalRuns <= 0 ||
            count > (unsigned int)totalRuns)
            goto cleanup;

        if (i == 0)
            trainingRuns = totalRuns;

        if (totalRuns != trainingRuns)
            goto cleanup;

        riskCounts[node] = count;
    }

    // Rank high-risk nodes
    ranking = q_rank_nodes(&graph, riskCounts, 1);

    if (!ranking)
        goto cleanup;

    fprintf(rankFile,
        "Rank,NodeID,Degree,InfectedRuns,TotalRuns,RiskPercent\n");

    int rankLimit = budget > 100 ? budget : 100;

    if (rankLimit > n)
        rankLimit = n;

    printf("Top 5 High-Risk Nodes:\n");

    for (int i = 0; i < rankLimit; i++) {

        double risk = 100.0 *
            ranking[i].infectedRuns / trainingRuns;

        fprintf(rankFile, "%d,%d,%zu,%u,%d,%.4f\n",
                i + 1, ranking[i].node,
                ranking[i].degree,
                ranking[i].infectedRuns,
                trainingRuns, risk);

        if (i < 5) {
            printf("Rank %d: Node %d, Risk %.2f%%, Degree %zu\n",
                   i + 1, ranking[i].node,
                   risk, ranking[i].degree);
        }
    }

    fprintf(summary,
        "Strategy,Budget,AverageInfected,InfectionPercent,"
        "PreventedInfections,ReductionPercent,Seconds\n");

    fprintf(curve, "Strategy,Step,AverageInfected\n");

    fprintf(selected, "Strategy,NodeID\n");

    const char *names[] = {
        "No Quarantine",
        "Random",
        "Degree-Based",
        "Risk-Based"
    };

    double baseline = 0.0;

    // Evaluate each quarantine strategy
    for (int strategy = Q_NONE; strategy <= Q_RISK; strategy++) {

        int actualBudget =
            strategy == Q_NONE ? 0 : budget;

        if (!q_make_mask(
                &graph, (QuarantineStrategy)strategy,
                actualBudget, config.seed,
                riskCounts, mask))
            goto cleanup;

        int selectedCount = 0;

        for (int i = 0; i < n; i++) {
            if (mask[i]) {
                selectedCount++;
                fprintf(selected, "%s,%d\n",
                        names[strategy], i);
            }
        }

        if (selectedCount != actualBudget)
            goto cleanup;

        printf("\nEvaluating: %s\n", names[strategy]);
        fflush(stdout);

        MCResult result;

        struct timespec start, end;

        clock_gettime(CLOCK_MONOTONIC, &start);

        if (!mc_run(&graph, &config, mask, &result))
            goto cleanup;

        clock_gettime(CLOCK_MONOTONIC, &end);

        double elapsed =
            (end.tv_sec - start.tv_sec) +
            (end.tv_nsec - start.tv_nsec) / 1e9;

        double average =
            (double)result.stepTotals[config.steps] /
            config.runs;

        if (strategy == Q_NONE)
            baseline = average;

        double prevented = baseline - average;

        double reduction =
            baseline > 0 ?
            prevented * 100.0 / baseline : 0;

        double infectionPercent = average * 100.0 / n;

        fprintf(summary,
            "%s,%d,%.4f,%.4f,%.4f,%.4f,%.6f\n",
            names[strategy], actualBudget,
            average, infectionPercent,
            prevented, reduction, elapsed);

        for (int step = 0; step <= config.steps; step++) {

            fprintf(curve, "%s,%d,%.4f\n",
                    names[strategy], step,
                    (double)result.stepTotals[step] /
                    config.runs);
        }

        printf("Quarantined Nodes: %d\n", selectedCount);
        printf("Average Infected: %.2f\n", average);
        printf("Infection Percentage: %.2f%%\n", infectionPercent);
        printf("Prevented Infections: %.2f\n", prevented);
        printf("Reduction: %.2f%%\n", reduction);
        printf("Execution Time: %.6f seconds\n", elapsed);

        mc_free(&result);
    }

    status = 0;

cleanup:

    if (riskFile) fclose(riskFile);
    if (summary) fclose(summary);
    if (curve) fclose(curve);
    if (rankFile) fclose(rankFile);
    if (selected) fclose(selected);

    free(ranking);
    free(riskCounts);
    free(mask);
    csr_free(&graph);

    return status;
}
