#include "monte_carlo.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {

    CSRGraph graph;

    assert(csr_load("tests/simulation_fixture.txt", &graph));

    MCConfig config = {
        .initial = 1,
        .steps = 3,
        .probability = 0,
        .runs = 5,
        .seed = 42
    };

    MCResult a, b;

    assert(mc_run(&graph, &config, NULL, &a));

    // Test 1: Zero probability
    for (int i = 0; i < config.runs; i++)
        assert(a.runFinals[i] == 1);

    printf("Test 1 - Zero probability: PASSED\n");

    // Test 2: Risk count consistency
    unsigned int sum = 0;

    for (int i = 0; i < graph.nodeCount; i++)
        sum += a.infectionCounts[i];

    assert(sum == 5);

    printf("Test 2 - Risk count consistency: PASSED\n");

    // Test 3: Reproducibility
    assert(mc_run(&graph, &config, NULL, &b));

    assert(memcmp(a.runFinals, b.runFinals,
                  config.runs * sizeof(size_t)) == 0);

    printf("Test 3 - Reproducibility: PASSED\n");

    mc_free(&a);
    mc_free(&b);

    // Test 4: Full quarantine
    config.probability = 100;

    NodeState mask[5] = {1, 1, 1, 1, 1};

    assert(mc_run(&graph, &config, mask, &a));

    for (int i = 0; i < config.runs; i++)
        assert(a.runFinals[i] == 1);

    printf("Test 4 - Quarantine prevention: PASSED\n");

    mc_free(&a);
    csr_free(&graph);

    printf("All 4 Monte Carlo tests passed.\n");

    return 0;
}
