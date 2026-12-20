#include <stdio.h>
#include <stdlib.h>

typedef struct {
    int u;
    int v;
} Edge;

int main(int argc, char *argv[]) {

    if (argc != 5) {
        printf("Usage: %s input output mapping node_limit\n", argv[0]);
        return 1;
    }

    int limit = atoi(argv[4]);

    FILE *input = fopen(argv[1], "r");

    if (input == NULL) {
        perror("Input file");
        return 1;
    }

    size_t capacity = 1024;
    size_t edgeCount = 0;

    Edge *edges = malloc(capacity * sizeof(Edge));

    if (edges == NULL) {
        fclose(input);
        return 1;
    }

    int maxID = -1;
    int u, v;
    char line[256];

    // Read original edges
    while (fgets(line, sizeof(line), input)) {

        if (line[0] == '#')
            continue;

        if (sscanf(line, "%d %d", &u, &v) != 2)
            continue;

        if (u < 0 || v < 0)
            continue;

        if (edgeCount == capacity) {

            capacity *= 2;

            Edge *temp = realloc(
                edges, capacity * sizeof(Edge)
            );

            if (temp == NULL) {
                free(edges);
                fclose(input);
                return 1;
            }

            edges = temp;
        }

        edges[edgeCount].u = u;
        edges[edgeCount].v = v;
        edgeCount++;

        if (u > maxID)
            maxID = u;

        if (v > maxID)
            maxID = v;
    }

    fclose(input);

    if (maxID < 0) {
        printf("Empty graph.\n");
        free(edges);
        return 1;
    }

    // Create mapping array
    size_t mapSize = (size_t)maxID + 1;

    int *mapping = malloc(mapSize * sizeof(int));

    if (mapping == NULL) {
        free(edges);
        return 1;
    }

    for (size_t i = 0; i < mapSize; i++)
        mapping[i] = -1;

    // Mark existing nodes
    for (size_t i = 0; i < edgeCount; i++) {
        mapping[edges[i].u] = -2;
        mapping[edges[i].v] = -2;
    }

    int totalNodes = 0;
    int selectedNodes = 0;

    // Assign consecutive node IDs
    for (size_t i = 0; i < mapSize; i++) {

        if (mapping[i] == -2) {

            totalNodes++;

            if (limit == 0 || selectedNodes < limit)
                mapping[i] = selectedNodes++;
            else
                mapping[i] = -1;
        }
    }

    if (limit > 0 && selectedNodes != limit) {
        printf("Not enough nodes available.\n");
        free(mapping);
        free(edges);
        return 1;
    }

    // Keep edges between selected nodes
    size_t selectedEdges = 0;

    for (size_t i = 0; i < edgeCount; i++) {

        int a = mapping[edges[i].u];
        int b = mapping[edges[i].v];

        if (a >= 0 && b >= 0) {
            edges[selectedEdges].u = a;
            edges[selectedEdges].v = b;
            selectedEdges++;
        }
    }

    FILE *output = fopen(argv[2], "w");
    FILE *mapFile = fopen(argv[3], "w");

    if (output == NULL || mapFile == NULL) {
        perror("Output file");

        if (output) fclose(output);
        if (mapFile) fclose(mapFile);

        free(mapping);
        free(edges);
        return 1;
    }

    // First line: nodes and edges
    fprintf(output, "%d %zu\n",
            selectedNodes, selectedEdges);

    // Write graph edges
    for (size_t i = 0; i < selectedEdges; i++)
        fprintf(output, "%d %d\n",
                edges[i].u, edges[i].v);

    // Preserve original node IDs
    for (size_t i = 0; i < mapSize; i++) {
        if (mapping[i] >= 0)
            fprintf(mapFile, "%d %zu\n", mapping[i], i);
    }

    fclose(output);
    fclose(mapFile);

    printf("Original Nodes: %d\n", totalNodes);
    printf("Original Edges: %zu\n", edgeCount);
    printf("Selected Nodes: %d\n", selectedNodes);
    printf("Selected Edges: %zu\n", selectedEdges);
    printf("Graph preparation successful.\n");

    free(mapping);
    free(edges);

    return 0;
}
