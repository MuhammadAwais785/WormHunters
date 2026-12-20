#include "monte_carlo.h"
#include "sim_rng.h"
#include <stdlib.h>
#include <string.h>

void mc_free(MCResult *result) {

    free(result->stepTotals);
    free(result->infectionCounts);
    free(result->runFinals);

    memset(result, 0, sizeof(*result));
}

int mc_run(
    const CSRGraph *graph,
    const MCConfig *config,
    const NodeState *quarantineMask,
    MCResult *result
) {

    memset(result, 0, sizeof(*result));

    int n = graph->nodeCount;

    if (n <= 0 || config->runs <= 0 ||
        config->steps < 0 ||
        config->initial < 0 ||
        config->initial > n ||
        config->probability < 0 ||
        config->probability > 100)
        return 0;

    result->stepTotals = calloc(
        (size_t)config->steps + 1, sizeof(uint64_t)
    );

    result->infectionCounts = calloc(
        n, sizeof(unsigned int)
    );

    result->runFinals = calloc(
        config->runs, sizeof(size_t)
    );

    NodeState *current = malloc(n * sizeof(NodeState));
    NodeState *next = malloc(n * sizeof(NodeState));

    if (!result->stepTotals ||
        !result->infectionCounts ||
        !result->runFinals ||
        !current || !next) {

        free(current);
        free(next);
        mc_free(result);

        return 0;
    }

    // Repeat complete simulation
    for (int run = 0; run < config->runs; run++) {

        uint64_t runSeed = mix64(config->seed + run);

        sim_initialize(current, n,
                       config->initial, runSeed);

        size_t isolatedInitial = 0;

        // Optional quarantine strategy
        if (quarantineMask != NULL) {

            for (int i = 0; i < n; i++) {

                if (quarantineMask[i]) {

                    // Preserve previously infected count
                    if (current[i] == INFECTED) {
                        isolatedInitial++;
                        result->infectionCounts[i]++;
                    }

                    current[i] = QUARANTINED;
                }
            }
        }

        size_t infected =
            sim_count_infected(current, n) +
            isolatedInitial;

        result->stepTotals[0] += infected;

        // Execute infection steps
        for (int step = 1; step <= config->steps; step++) {

            sim_step(graph, current, next,
                     config->probability,
                     runSeed, step);

            NodeState *temp = current;
            current = next;
            next = temp;

            infected =
                sim_count_infected(current, n) +
                isolatedInitial;

            result->stepTotals[step] += infected;
        }

        result->runFinals[run] = infected;

        // Count infection occurrences for risk ranking
        for (int i = 0; i < n; i++) {

            if (current[i] == INFECTED)
                result->infectionCounts[i]++;
        }
    }

    free(current);
    free(next);

    return 1;
}
