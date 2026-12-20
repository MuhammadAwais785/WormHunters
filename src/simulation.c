#include "simulation.h"
#include "sim_rng.h"
#include <string.h>

int sim_initialize(NodeState *state, int nodes,
                   int initial, uint64_t seed) {

    if (initial < 0 || initial > nodes)
        return 0;

    memset(state, SUSCEPTIBLE, nodes * sizeof(NodeState));

    int remaining = initial;

    // Select unique initial infected nodes
    for (int i = 0; i < nodes && remaining > 0; i++) {

        uint64_t r = mix64(seed ^ (uint64_t)i);

        if (r % (uint64_t)(nodes - i) <
            (uint64_t)remaining) {

            state[i] = INFECTED;
            remaining--;
        }
    }

    return 1;
}

NodeState sim_next_node(
    const CSRGraph *graph,
    const NodeState *current,
    int node, int probability,
    uint64_t seed, int step
) {

    // Infected and quarantined states remain unchanged
    if (current[node] != SUSCEPTIBLE)
        return current[node];

    // Visit neighbors using CSR
    size_t start = graph->rowOffsets[node];
    size_t end = graph->rowOffsets[node + 1];

    for (size_t j = start; j < end; j++) {

        int neighbor = graph->columnIndices[j];

        if (current[neighbor] == INFECTED) {

            if (infection_trial(seed, step, node,
                                neighbor, probability)) {
                return INFECTED;
            }
        }
    }

    return SUSCEPTIBLE;
}

void sim_step(
    const CSRGraph *graph,
    const NodeState *current,
    NodeState *next,
    int probability,
    uint64_t seed,
    int step
) {

    for (int i = 0; i < graph->nodeCount; i++) {

        next[i] = sim_next_node(
            graph, current, i,
            probability, seed, step
        );
    }
}

size_t sim_count_infected(
    const NodeState *state, int nodes
) {

    size_t count = 0;

    for (int i = 0; i < nodes; i++) {
        if (state[i] == INFECTED)
            count++;
    }

    return count;
}
