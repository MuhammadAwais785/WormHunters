#ifndef SIMULATION_H
#define SIMULATION_H

#include "graph.h"
#include <stdint.h>

typedef unsigned char NodeState;

enum {
    SUSCEPTIBLE = 0,
    INFECTED = 1,
    QUARANTINED = 2
};

int sim_initialize(NodeState *state, int nodes,
                   int initial, uint64_t seed);

NodeState sim_next_node(
    const CSRGraph *graph,
    const NodeState *current,
    int node, int probability,
    uint64_t seed, int step
);

void sim_step(
    const CSRGraph *graph,
    const NodeState *current,
    NodeState *next,
    int probability,
    uint64_t seed,
    int step
);

size_t sim_count_infected(
    const NodeState *state, int nodes
);

#endif
