#include "graph.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

void csr_free(CSRGraph *graph) {
    free(graph->rowOffsets);
    free(graph->columnIndices);

    memset(graph, 0, sizeof(*graph));
}

int csr_load(const char *filename, CSRGraph *graph) {

    memset(graph, 0, sizeof(*graph));

    FILE *file = fopen(filename, "r");

    if (file == NULL) {
        perror("Graph file");
        return 0;
    }

    size_t *cursor = NULL;

    // Read total nodes and edges
    if (fscanf(file, "%d %zu",
               &graph->nodeCount,
               &graph->edgeCount) != 2)
        goto fail;

    int n = graph->nodeCount;
    size_t m = graph->edgeCount;

    if (n <= 0 || m > SIZE_MAX / 2 / sizeof(int))
        goto fail;

    // Allocate CSR row offsets
    graph->rowOffsets = calloc(
        (size_t)n + 1, sizeof(size_t)
    );

    if (graph->rowOffsets == NULL)
        goto fail;

    int u, v;

    // Step 1: Calculate degree of each node
    for (size_t i = 0; i < m; i++) {

        if (fscanf(file, "%d %d", &u, &v) != 2)
            goto fail;

        if (u < 0 || u >= n || v < 0 || v >= n)
            goto fail;

        graph->rowOffsets[u + 1]++;
        graph->rowOffsets[v + 1]++;
    }

    // Step 2: Prefix sum
    for (int i = 1; i <= n; i++) {
        graph->rowOffsets[i] +=
            graph->rowOffsets[i - 1];
    }

    graph->adjacencyCount = graph->rowOffsets[n];

    // Step 3: Allocate column indices
    graph->columnIndices = malloc(
        graph->adjacencyCount * sizeof(int)
    );

    if (graph->adjacencyCount > 0 &&
        graph->columnIndices == NULL)
        goto fail;

    cursor = malloc((size_t)n * sizeof(size_t));

    if (cursor == NULL)
        goto fail;

    memcpy(cursor, graph->rowOffsets,
           (size_t)n * sizeof(size_t));

    // Return to beginning of graph file
    rewind(file);

    int headerNodes;
    size_t headerEdges;

    if (fscanf(file, "%d %zu",
               &headerNodes, &headerEdges) != 2 ||
        headerNodes != n || headerEdges != m)
        goto fail;

    // Step 4: Store neighboring nodes
    for (size_t i = 0; i < m; i++) {

        if (fscanf(file, "%d %d", &u, &v) != 2)
            goto fail;

        if (u < 0 || u >= n || v < 0 || v >= n)
            goto fail;

        graph->columnIndices[cursor[u]++] = v;
        graph->columnIndices[cursor[v]++] = u;
    }

    free(cursor);
    fclose(file);

    return 1;

fail:
    printf("CSR graph loading failed.\n");

    free(cursor);
    fclose(file);
    csr_free(graph);

    return 0;
}
