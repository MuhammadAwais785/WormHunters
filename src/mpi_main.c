#include "mpi_partition.h"
#include <stdio.h>
#include <stdlib.h>

static FILE *open_result(
    const char *prefix,
    const char *suffix
) {

    char path[512];

    int length = snprintf(
        path, sizeof(path),
        "%s_%s.csv", prefix, suffix
    );

    if (length < 0 || length >= (int)sizeof(path))
        return NULL;

    return fopen(path, "w");
}

int main(int argc, char *argv[]) {

    MPI_Init(&argc, &argv);

    int rank;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    if (argc != 8) {

        if (rank == 0)
            printf("Usage: graph initial steps probability "
                   "runs seed output_prefix\n");

        MPI_Finalize();
        return 1;
    }

    MCConfig config = {
        .initial = atoi(argv[2]),
        .steps = atoi(argv[3]),
        .probability = atoi(argv[4]),
        .runs = atoi(argv[5]),
        .seed = strtoull(argv[6], NULL, 10)
    };

    CSRGraph global = {0};

    // Only rank 0 loads the complete graph
    if (rank == 0) {

        if (!csr_load(argv[1], &global))
            MPI_Abort(MPI_COMM_WORLD, 1);
    }

    Partition p;

    mpi_partition_create(
        rank == 0 ? &global : NULL,
        MPI_COMM_WORLD, &p
    );

    // Release original graph after partitioning
    if (rank == 0)
        csr_free(&global);

    MCResult result;

    MPI_Barrier(MPI_COMM_WORLD);

    double start = MPI_Wtime();

    if (!mpi_mc_run(&p, &config, NULL, &result))
        MPI_Abort(MPI_COMM_WORLD, 1);

    double localTime = MPI_Wtime() - start;

    double elapsed = 0;

    MPI_Reduce(
        &localTime, &elapsed,
        1, MPI_DOUBLE, MPI_MAX,
        0, MPI_COMM_WORLD
    );

    if (rank == 0) {

        FILE *runs = open_result(argv[7], "runs");
        FILE *curve = open_result(argv[7], "curve");
        FILE *risk = open_result(argv[7], "risk_counts");

        if (!runs || !curve || !risk)
            MPI_Abort(MPI_COMM_WORLD, 1);

        fprintf(runs, "Run,FinalInfected\n");
        fprintf(curve, "Step,AverageInfected\n");
        fprintf(risk, "NodeID,InfectedRuns,TotalRuns\n");

        for (int i = 0; i < config.runs; i++)
            fprintf(runs, "%d,%zu\n",
                    i + 1, result.runFinals[i]);

        for (int i = 0; i <= config.steps; i++)
            fprintf(curve, "%d,%.4f\n",
                    i, (double)result.stepTotals[i] /
                    config.runs);

        for (int i = 0; i < p.globalCount; i++)
            fprintf(risk, "%d,%u,%d\n",
                    i, result.infectionCounts[i],
                    config.runs);

        double average =
            (double)result.stepTotals[config.steps] /
            config.runs;

        printf("MPI Processes: %d\n", p.processes);
        printf("Total Nodes: %d\n", p.globalCount);
        printf("Monte Carlo Runs: %d\n", config.runs);
        printf("Average Infected: %.2f\n", average);
        printf("MPI Execution Time: %.6f seconds\n", elapsed);

        fclose(runs);
        fclose(curve);
        fclose(risk);

        mc_free(&result);
    }

    mpi_partition_free(&p);

    MPI_Finalize();

    return 0;
}
