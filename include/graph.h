#ifndef GRAPH_H
#define GRAPH_H

#include <stddef.h>

typedef struct {
    int nodeCount;
    size_t edgeCount;
    size_t adjacencyCount;

    size_t *rowOffsets;
    int *columnIndices;

} CSRGraph;

int csr_load(const char *filename, CSRGraph *graph);
void csr_free(CSRGraph *graph);

#endif
