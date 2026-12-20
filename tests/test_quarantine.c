#include "quarantine.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {

    CSRGraph graph;

    assert(csr_load("tests/simulation_fixture.txt", &graph));

    unsigned int risk[] = {1, 5, 3, 2, 0};

    NodeState mask[5], other[5];

    // Test 1: No quarantine
    assert(q_make_mask(&graph, Q_NONE, 0, 42, risk, mask));

    for (int i = 0; i < 5; i++)
        assert(mask[i] == 0);

    printf("Test 1 - No quarantine: PASSED\n");

    // Test 2: Random quarantine budget
    assert(q_make_mask(&graph, Q_RANDOM, 2, 42, risk, mask));

    int count = 0;

    for (int i = 0; i < 5; i++)
        count += mask[i] != 0;

    assert(count == 2);

    printf("Test 2 - Random budget: PASSED\n");

    // Test 3: Degree-based quarantine
    assert(q_make_mask(&graph, Q_DEGREE, 2, 42, risk, mask));

    assert(mask[1] && mask[2]);

    printf("Test 3 - Degree-based selection: PASSED\n");

    // Test 4: Risk-based quarantine
    assert(q_make_mask(&graph, Q_RISK, 1, 42, risk, mask));

    assert(mask[1]);

    printf("Test 4 - Risk-based selection: PASSED\n");

    // Test 5: Ranking order
    RankedNode *ranking = q_rank_nodes(&graph, risk, 1);

    assert(ranking != NULL);

    for (int i = 1; i < 5; i++)
        assert(ranking[i - 1].infectedRuns >=
               ranking[i].infectedRuns);

    printf("Test 5 - Risk ranking order: PASSED\n");

    free(ranking);

    // Test 6: Random reproducibility
    assert(q_make_mask(&graph, Q_RANDOM, 2, 42, risk, mask));

    assert(q_make_mask(&graph, Q_RANDOM, 2, 42, risk, other));

    assert(memcmp(mask, other, sizeof(mask)) == 0);

    printf("Test 6 - Reproducibility: PASSED\n");

    csr_free(&graph);

    printf("All 6 quarantine tests passed.\n");

    return 0;
}
