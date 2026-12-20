#define _POSIX_C_SOURCE 200809L

#include "simulation.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int main(int argc, char *argv[]) {

    if (argc != 6) {
        printf("Usage: graph initial steps probability seed\n");
        return 1;
    }

    int initial = atoi(argv[2]);
    int steps = atoi(argv[3]);
    int probability = atoi(argv[4]);

    uint64_t seed = strtoull(argv[5], NULL, 10);

    if (steps < 0 || probability < 0 ||
        probability > 100)
        return 1;

    CSRGraph graph;

    if (!csr_load(argv[1], &graph))
        return 1;

    NodeState *current = malloc(
        graph.nodeCount * sizeof(NodeState)
    );

    NodeState *next = malloc(
        graph.nodeCount * sizeof(NodeState)
    );

    if (!current || !next ||
        !sim_initialize(current, graph.nodeCount,
                        initial, seed)) {

        free(current);
        free(next);
        csr_free(&graph);
        return 1;
    }

    struct timespec start, end;

    clock_gettime(CLOCK_MONOTONIC, &start);

    printf("Step,Infected\n");

    printf("0,%zu\n",
           sim_count_infected(current, graph.nodeCount));

    for (int step = 1; step <= steps; step++) {

        sim_step(&graph, current, next,
                 probability, seed, step);

        // Swap current and next states
        NodeState *temp = current;
        current = next;
        next = temp;

        printf("%d,%zu\n", step,
               sim_count_infected(current,
                                  graph.nodeCount));
    }

    clock_gettime(CLOCK_MONOTONIC, &end);

    double elapsed =
        (end.tv_sec - start.tv_sec) +
        (end.tv_nsec - start.tv_nsec) / 1e9;

    fprintf(stderr, "Execution time: %.6f seconds\n",
            elapsed);

    free(current);
    free(next);
    csr_free(&graph);

    return 0;
}
