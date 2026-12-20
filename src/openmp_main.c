#include "openmp_eval.h"
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

static FILE *open_result(const char *prefix,
                         const char *suffix) {

    char path[512];

    int length = snprintf(path, sizeof(path),
                          "%s_%s.csv", prefix, suffix);

    if (length < 0 || length >= (int)sizeof(path))
        return NULL;

    return fopen(path, "w");
}

int main(int argc, char *argv[]) {

    if (argc != 11) {
        printf("Usage: graph risk_counts initial steps "
               "probability runs budget seed threads prefix\n");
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
    int threads = atoi(argv[9]);

    if (threads <= 0)
        return 1;

    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    CSRGraph graph;

    if (!csr_load(argv[1], &graph))
        return 1;

    int n = graph.nodeCount;

    unsigned int *risk = calloc(n, sizeof(unsigned int));

    NodeState *masks[4] = {NULL};

    MCResult results[4] = {0};

    double times[4] = {0};

    RankedNode *degreeRank = NULL;
    RankedNode *riskRank = NULL;

    FILE *input = fopen(argv[2], "r");

    FILE *summary = open_result(argv[10], "summary");
    FILE *curve = open_result(argv[10], "curve");
    FILE *rankFile = open_result(argv[10], "ranking");

    int status = 1;

    if (!risk || !input || !summary ||
        !curve || !rankFile || budget < 0 || budget > n)
        goto cleanup;

    char header[256];

    if (!fgets(header, sizeof(header), input))
        goto cleanup;

    int trainingRuns = 0;

    for (int i = 0; i < n; i++) {

        int node, runs;
        unsigned int count;

        if (fscanf(input, "%d,%u,%d",
                   &node, &count, &runs) != 3)
            goto cleanup;

        if (node != i || runs <= 0 ||
            count > (unsigned int)runs)
            goto cleanup;

        if (i == 0)
            trainingRuns = runs;

        if (runs != trainingRuns)
            goto cleanup;

        risk[node] = count;
    }

    // Measure parallel ranking
    double rankStart = omp_get_wtime();

    degreeRank = omp_rank_nodes(&graph, risk, 0);
    riskRank = omp_rank_nodes(&graph, risk, 1);

    double rankTime = omp_get_wtime() - rankStart;

    if (!degreeRank || !riskRank)
        goto cleanup;

    // Allocate independent quarantine masks
    for (int i = 0; i < 4; i++) {

        masks[i] = calloc(n, sizeof(NodeState));

        if (!masks[i])
            goto cleanup;
    }

    // No quarantine and random quarantine
    if (!q_make_mask(&graph, Q_RANDOM, budget,
                     config.seed, risk, masks[1]))
        goto cleanup;

    // Degree-based and risk-based quarantine
    for (int i = 0; i < budget; i++) {

        masks[2][degreeRank[i].node] = 1;
        masks[3][riskRank[i].node] = 1;
    }

    // Parallel ranking report
    fprintf(rankFile,
        "Rank,NodeID,Degree,InfectedRuns,TotalRuns,RiskPercent\n");

    int rankLimit = budget > 100 ? budget : 100;

    if (rankLimit > n)
        rankLimit = n;

    for (int i = 0; i < rankLimit; i++) {

        double score =
            100.0 * riskRank[i].infectedRuns / trainingRuns;

        fprintf(rankFile, "%d,%d,%zu,%u,%d,%.4f\n",
                i + 1, riskRank[i].node,
                riskRank[i].degree,
                riskRank[i].infectedRuns,
                trainingRuns, score);
    }

    // Parallel strategy evaluation
    double start = omp_get_wtime();

    if (!omp_evaluate(&graph, &config, masks, results, times))
        goto cleanup;

    double wallTime = omp_get_wtime() - start;

    const char *names[] = {
        "No Quarantine",
        "Random",
        "Degree-Based",
        "Risk-Based"
    };

    double baseline =
        (double)results[0].stepTotals[config.steps] /
        config.runs;

    fprintf(summary,
        "Strategy,Budget,AverageInfected,InfectionPercent,"
        "PreventedInfections,ReductionPercent,Seconds\n");

    fprintf(curve, "Strategy,Step,AverageInfected\n");

    printf("\nOpenMP Threads Requested: %d\n", threads);

    for (int s = 0; s < 4; s++) {

        double average =
            (double)results[s].stepTotals[config.steps] /
            config.runs;

        double prevented = baseline - average;

        double reduction =
            baseline > 0 ?
            prevented * 100.0 / baseline : 0;

        printf("%s: %.2f infected, "
               "%.2f%% reduction, %.6f seconds\n",
               names[s], average, reduction, times[s]);

        fprintf(summary,
                "%s,%d,%.4f,%.4f,%.4f,%.4f,%.6f\n",
                names[s],
                s == 0 ? 0 : budget,
                average, average * 100.0 / n,
                prevented, reduction, times[s]);

        for (int step = 0; step <= config.steps; step++) {

            fprintf(curve, "%s,%d,%.4f\n",
                    names[s], step,
                    (double)results[s].stepTotals[step] /
                    config.runs);
        }
    }

    printf("Parallel Ranking Time: %.6f seconds\n", rankTime);
    printf("OpenMP Evaluation Wall Time: %.6f seconds\n",
           wallTime);

    status = 0;

cleanup:

    if (input) fclose(input);
    if (summary) fclose(summary);
    if (curve) fclose(curve);
    if (rankFile) fclose(rankFile);

    for (int i = 0; i < 4; i++) {
        free(masks[i]);
        mc_free(&results[i]);
    }

    free(risk);
    free(degreeRank);
    free(riskRank);
    csr_free(&graph);

    return status;
}
