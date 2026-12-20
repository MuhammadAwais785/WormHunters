#include "cuda_simulation.h"
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <chrono>

static FILE *open_result(
    const char *prefix,
    const char *suffix
) {

    char path[512];

    int length = snprintf(path, sizeof(path),
                          "%s_%s.csv", prefix, suffix);

    if (length < 0 || length >= (int)sizeof(path))
        return NULL;

    return fopen(path, "w");
}

int main(int argc, char *argv[]) {

    if (argc != 8) {

        printf("Usage: graph initial steps probability "
               "runs seed output_prefix\n");

        return 1;
    }

    MCConfig config;

    config.initial = atoi(argv[2]);
    config.steps = atoi(argv[3]);
    config.probability = atoi(argv[4]);
    config.runs = atoi(argv[5]);
    config.seed = strtoull(argv[6], NULL, 10);

    // Verify NVIDIA GPU
    cudaDeviceProp device;

    if (cudaGetDeviceProperties(&device, 0) != cudaSuccess) {

        printf("CUDA GPU unavailable.\n");

        return 1;
    }

    printf("GPU: %s\n", device.name);

    CSRGraph graph;

    if (!csr_load(argv[1], &graph))
        return 1;

    printf("CUDA Blocks: %d\n",
           (graph.nodeCount + 255) / 256);

    printf("Threads per Block: 256\n");

    MCResult result;

    double kernelSeconds = 0;

    auto start = std::chrono::steady_clock::now();

    if (!cuda_mc_run(
            &graph, &config, NULL,
            &result, &kernelSeconds)) {

        csr_free(&graph);

        return 1;
    }

    auto end = std::chrono::steady_clock::now();

    double elapsed =
        std::chrono::duration<double>(end - start).count();

    FILE *runs = open_result(argv[7], "runs");
    FILE *curve = open_result(argv[7], "curve");
    FILE *risk = open_result(argv[7], "risk_counts");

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

    for (int i = 0; i < config.runs; i++)
        fprintf(runs, "%d,%zu\n",
                i + 1, result.runFinals[i]);

    for (int i = 0; i <= config.steps; i++)
        fprintf(curve, "%d,%.4f\n", i,
                (double)result.stepTotals[i] /
                config.runs);

    for (int i = 0; i < graph.nodeCount; i++)
        fprintf(risk, "%d,%u,%d\n",
                i, result.infectionCounts[i],
                config.runs);

    double average =
        (double)result.stepTotals[config.steps] /
        config.runs;

    printf("Total Nodes: %d\n", graph.nodeCount);
    printf("Monte Carlo Runs: %d\n", config.runs);
    printf("Average Infected: %.2f\n", average);
    printf("GPU Kernel Time: %.6f seconds\n", kernelSeconds);
    printf("CUDA Total Execution Time: %.6f seconds\n", elapsed);

    fclose(runs);
    fclose(curve);
    fclose(risk);

    mc_free(&result);
    csr_free(&graph);

    return 0;
}
