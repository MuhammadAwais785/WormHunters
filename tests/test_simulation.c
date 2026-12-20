#include "simulation.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {

    CSRGraph graph;

    assert(csr_load("tests/simulation_fixture.txt", &graph));

    NodeState current[5] = {1, 0, 0, 0, 0};
    NodeState next[5];

    // Test 1: Zero probability
    sim_step(&graph, current, next, 0, 42, 1);

    assert(sim_count_infected(next, 5) == 1);
    printf("Test 1 - Zero probability: PASSED\n");

    // Test 2: Full probability, one-hop propagation
    sim_step(&graph, current, next, 100, 42, 1);

    assert(next[1] == INFECTED);
    assert(next[2] == SUSCEPTIBLE);

    printf("Test 2 - Synchronous propagation: PASSED\n");

    // Test 3: Second infection step
    memcpy(current, next, sizeof(current));

    sim_step(&graph, current, next, 100, 42, 2);

    assert(next[2] == INFECTED);
    assert(next[3] == SUSCEPTIBLE);

    printf("Test 3 - Multiple infection steps: PASSED\n");

    // Test 4: Quarantined node
    NodeState quarantine[5] = {1, 2, 0, 0, 0};

    sim_step(&graph, quarantine, next, 100, 42, 1);

    assert(next[1] == QUARANTINED);
    assert(next[2] == SUSCEPTIBLE);

    printf("Test 4 - Quarantine isolation: PASSED\n");

    // Test 5: Disconnected node
    assert(next[4] == SUSCEPTIBLE);

    printf("Test 5 - Disconnected node: PASSED\n");

    // Test 6: Initial infected nodes
    assert(sim_initialize(current, 5, 3, 42));
    assert(sim_count_infected(current, 5) == 3);

    printf("Test 6 - Initial infection count: PASSED\n");

    // Test 7: Reproducibility
    assert(sim_initialize(next, 5, 3, 42));
    assert(memcmp(current, next, sizeof(current)) == 0);

    printf("Test 7 - Reproducibility: PASSED\n");

    csr_free(&graph);

    printf("All 7 simulation tests passed.\n");

    return 0;
}
