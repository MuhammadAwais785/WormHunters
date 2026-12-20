#include "graph.h"
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <string.h>

int main(int argc, char *argv[]) {

    if (argc < 4)
        return 1;

    CSRGraph graph;

    if (!csr_load(argv[1], &graph))
        return 1;

    int expectedNodes = atoi(argv[2]);
    size_t expectedEdges = strtoull(argv[3], NULL, 10);

    // Validate node and edge counts
    assert(graph.nodeCount == expectedNodes);
    assert(graph.edgeCount == expectedEdges);

    // Validate CSR sizes
    assert(graph.rowOffsets[0] == 0);
    assert(graph.adjacencyCount == graph.edgeCount * 2);
    assert(graph.rowOffsets[graph.nodeCount] ==
           graph.adjacencyCount);

    // Validate row offsets
    for (int i = 0; i < graph.nodeCount; i++) {
        assert(graph.rowOffsets[i] <=
               graph.rowOffsets[i + 1]);
    }

    // Validate neighbor IDs
    for (size_t i = 0; i < graph.adjacencyCount; i++) {
        assert(graph.columnIndices[i] >= 0);
        assert(graph.columnIndices[i] <
               graph.nodeCount);
    }

    // Verify exact CSR arrays for the fixture
    if (argc == 5) {

        size_t expectedRows[] = {0, 2, 4, 7, 8};
        int expectedColumns[] = {1, 2, 0, 2, 0, 1, 3, 2};

        assert(graph.nodeCount == 4);
        assert(graph.adjacencyCount == 8);

        assert(memcmp(graph.rowOffsets,
                      expectedRows,
                      sizeof(expectedRows)) == 0);

        assert(memcmp(graph.columnIndices,
                      expectedColumns,
                      sizeof(expectedColumns)) == 0);

        printf("Exact CSR array test: PASSED\n");
    }

    printf("Nodes: %d\n", graph.nodeCount);
    printf("Edges: %zu\n", graph.edgeCount);
    printf("RowOffsets size: %zu\n",
           (size_t)graph.nodeCount + 1);
    printf("ColumnIndices size: %zu\n",
           graph.adjacencyCount);

    printf("CSR validation: PASSED\n");

    csr_free(&graph);

    return 0;
}
