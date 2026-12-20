#include "mpi_partition.h"
#include "sim_rng.h"
#include <stdlib.h>
#include <string.h>

static void cpu_step(
    const Partition *p,
    const NodeState *current,
    NodeState *next,
    int probability,
    uint64_t seed,
    int step
) {

    for (int i = 0; i < p->localCount; i++) {

        next[i] = current[i];

        if (current[i] != SUSCEPTIBLE)
            continue;

        // Use globally consistent node IDs
        int globalNode = p->start + i;

        for (size_t j = p->rowOffsets[i];
             j < p->rowOffsets[i + 1]; j++) {

            int slot = p->neighborSlots[j];
            int neighbor = p->neighborIds[j];

            if (current[slot] == INFECTED &&
                infection_trial(
                    seed, step, globalNode,
                    neighbor, probability)) {

                next[i] = INFECTED;
                break;
            }
        }
    }
}

int mpi_mc_run(
    Partition *p,
    const MCConfig *config,
    const NodeState *rootMask,
    MCResult *result
) {

    memset(result, 0, sizeof(*result));

    int n = p->localCount;

    if (config->runs <= 0 || config->steps < 0 ||
        config->initial < 0 ||
        config->initial > p->globalCount ||
        config->probability < 0 ||
        config->probability > 100)
        return 0;

    int stateSize = n + p->ghostCount;

    NodeState *current = malloc(stateSize);
    NodeState *next = malloc(stateSize);
    NodeState *mask = calloc(n, sizeof(NodeState));

    unsigned int *localRisk =
        calloc(n, sizeof(unsigned int));

    NodeState *globalInitial = NULL;

    if (!current || !next || !mask || !localRisk)
        MPI_Abort(p->comm, 1);

    int hasMask = p->rank == 0 && rootMask != NULL;

    MPI_Bcast(&hasMask, 1, MPI_INT, 0, p->comm);

    if (hasMask) {

        MPI_Scatterv(
            rootMask, p->counts, p->displs,
            MPI_UNSIGNED_CHAR,

            mask, n, MPI_UNSIGNED_CHAR,

            0, p->comm
        );
    }

    if (p->rank == 0) {

        globalInitial = malloc(p->globalCount);

        result->stepTotals = calloc(
            (size_t)config->steps + 1,
            sizeof(uint64_t)
        );

        result->runFinals = calloc(
            config->runs, sizeof(size_t)
        );

        result->infectionCounts = calloc(
            p->globalCount, sizeof(unsigned int)
        );

        if (!globalInitial || !result->stepTotals ||
            !result->runFinals || !result->infectionCounts)
            MPI_Abort(p->comm, 1);
    }

    for (int run = 0; run < config->runs; run++) {

        uint64_t runSeed = mix64(config->seed + run);

        // Generate identical initial infections on rank 0
        if (p->rank == 0) {

            sim_initialize(
                globalInitial, p->globalCount,
                config->initial, runSeed
            );
        }

        MPI_Scatterv(
            globalInitial,
            p->counts, p->displs,
            MPI_UNSIGNED_CHAR,

            current, n, MPI_UNSIGNED_CHAR,

            0, p->comm
        );

        size_t isolatedInitial = 0;

        if (hasMask) {

            for (int i = 0; i < n; i++) {

                if (mask[i]) {

                    if (current[i] == INFECTED) {
                        isolatedInitial++;
                        localRisk[i]++;
                    }

                    current[i] = QUARANTINED;
                }
            }
        }

        uint64_t globalInfected = 0;

        for (int step = 0; step <= config->steps; step++) {

            if (step > 0) {

                // Boundary exchange at every step
                mpi_exchange(p, current);

                // Local infection computation
                cpu_step(p, current, next,
                         config->probability,
                         runSeed, step);

                NodeState *temp = current;
                current = next;
                next = temp;
            }

            uint64_t localInfected =
                sim_count_infected(current, n) +
                isolatedInitial;

            // Combine infection counts from all ranks
            MPI_Reduce(
                &localInfected,
                &globalInfected,
                1, MPI_UINT64_T, MPI_SUM,
                0, p->comm
            );

            if (p->rank == 0) {

                result->stepTotals[step] +=
                    globalInfected;
            }
        }

        if (p->rank == 0)
            result->runFinals[run] = globalInfected;

        for (int i = 0; i < n; i++) {

            if (current[i] == INFECTED)
                localRisk[i]++;
        }
    }

    // Combine risk counts from graph partitions
    MPI_Gatherv(
        localRisk, n, MPI_UNSIGNED,

        result->infectionCounts,
        p->counts, p->displs, MPI_UNSIGNED,

        0, p->comm
    );

    free(globalInitial);
    free(current);
    free(next);
    free(mask);
    free(localRisk);

    return 1;
}
