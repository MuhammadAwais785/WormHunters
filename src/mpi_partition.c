#include "mpi_partition.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <limits.h>

static void *allocate(size_t bytes, MPI_Comm comm) {

    void *ptr = malloc(bytes ? bytes : 1);

    if (!ptr) {
        fprintf(stderr, "Memory allocation failed.\n");
        MPI_Abort(comm, 1);
    }

    return ptr;
}

static int prefix_displacements(
    const int *counts, int *displs, int size
) {

    int total = 0;

    for (int i = 0; i < size; i++) {
        displs[i] = total;
        total += counts[i];
    }

    return total;
}

static int owner(const Partition *p, int node) {

    return (int)(
        ((long long)(node + 1) * p->processes - 1) /
        p->globalCount
    );
}

void mpi_partition_create(
    const CSRGraph *global,
    MPI_Comm comm,
    Partition *p
) {

    memset(p, 0, sizeof(*p));

    p->comm = comm;

    MPI_Comm_rank(comm, &p->rank);
    MPI_Comm_size(comm, &p->processes);

    int size = p->processes;

    if (p->rank == 0) {

        p->globalCount = global->nodeCount;

        if (global->adjacencyCount > INT_MAX)
            MPI_Abort(comm, 1);
    }

    MPI_Bcast(&p->globalCount, 1, MPI_INT, 0, comm);

    int n = p->globalCount;

    if (size > n)
        MPI_Abort(comm, 1);

    p->counts = allocate(size * sizeof(int), comm);
    p->displs = allocate(size * sizeof(int), comm);

    // Divide nodes into contiguous partitions
    for (int r = 0; r < size; r++) {

        int start = (long long)n * r / size;

        int end = (long long)n * (r + 1) / size;

        p->displs[r] = start;
        p->counts[r] = end - start;
    }

    p->start = p->displs[p->rank];
    p->localCount = p->counts[p->rank];

    int *globalDegrees = NULL;
    int *adjCounts = NULL;
    int *adjDispls = NULL;

    if (p->rank == 0) {

        globalDegrees =
            allocate(n * sizeof(int), comm);

        adjCounts =
            allocate(size * sizeof(int), comm);

        adjDispls =
            allocate(size * sizeof(int), comm);

        for (int i = 0; i < n; i++) {

            globalDegrees[i] =
                global->rowOffsets[i + 1] -
                global->rowOffsets[i];
        }

        for (int r = 0; r < size; r++) {

            int start = p->displs[r];

            int end = start + p->counts[r];

            adjDispls[r] = global->rowOffsets[start];

            adjCounts[r] =
                global->rowOffsets[end] -
                global->rowOffsets[start];
        }
    }

    int *degrees = allocate(
        p->localCount * sizeof(int), comm
    );

    // Distribute local node degrees
    MPI_Scatterv(
        globalDegrees,
        p->counts, p->displs, MPI_INT,
        degrees, p->localCount, MPI_INT,
        0, comm
    );

    // Construct local CSR row offsets
    p->rowOffsets = allocate(
        ((size_t)p->localCount + 1) *
        sizeof(size_t), comm
    );

    p->rowOffsets[0] = 0;

    for (int i = 0; i < p->localCount; i++) {

        p->rowOffsets[i + 1] =
            p->rowOffsets[i] + degrees[i];
    }

    p->localAdjCount =
        p->rowOffsets[p->localCount];

    p->neighborIds = allocate(
        p->localAdjCount * sizeof(int), comm
    );

    const int *globalNeighbors =
        p->rank == 0 ? global->columnIndices : NULL;

    // Distribute local CSR adjacency entries
    MPI_Scatterv(
        globalNeighbors,
        adjCounts, adjDispls, MPI_INT,
        p->neighborIds, (int)p->localAdjCount,
        MPI_INT, 0, comm
    );

    free(globalDegrees);
    free(adjCounts);
    free(adjDispls);
    free(degrees);

    // Identify unique remote neighbors
    int *ghostMap = allocate(n * sizeof(int), comm);

    for (int i = 0; i < n; i++)
        ghostMap[i] = -1;

    for (size_t j = 0; j < p->localAdjCount; j++) {

        int node = p->neighborIds[j];

        if (owner(p, node) != p->rank)
            ghostMap[node] = -2;
    }

    p->recvCounts = calloc(size, sizeof(int));
    p->sendCounts = calloc(size, sizeof(int));

    if (!p->recvCounts || !p->sendCounts)
        MPI_Abort(comm, 1);

    p->recvDispls = allocate(size * sizeof(int), comm);
    p->sendDispls = allocate(size * sizeof(int), comm);

    p->ghostCount = 0;

    for (int i = 0; i < n; i++) {

        if (ghostMap[i] == -2) {

            ghostMap[i] = p->ghostCount++;
            p->recvCounts[owner(p, i)]++;
        }
    }

    prefix_displacements(
        p->recvCounts, p->recvDispls, size
    );

    p->ghostIds = allocate(
        p->ghostCount * sizeof(int), comm
    );

    for (int i = 0; i < n; i++) {

        if (ghostMap[i] >= 0)
            p->ghostIds[ghostMap[i]] = i;
    }

    // Exchange boundary requests
    MPI_Alltoall(
        p->recvCounts, 1, MPI_INT,
        p->sendCounts, 1, MPI_INT,
        comm
    );

    p->sendCount = prefix_displacements(
        p->sendCounts, p->sendDispls, size
    );

    p->sendIds = allocate(
        p->sendCount * sizeof(int), comm
    );

    MPI_Alltoallv(
        p->ghostIds,
        p->recvCounts, p->recvDispls, MPI_INT,
        p->sendIds,
        p->sendCounts, p->sendDispls, MPI_INT,
        comm
    );

    // Map adjacency entries to local or ghost slots
    p->neighborSlots = allocate(
        p->localAdjCount * sizeof(int), comm
    );

    for (size_t j = 0; j < p->localAdjCount; j++) {

        int node = p->neighborIds[j];

        if (owner(p, node) == p->rank) {

            p->neighborSlots[j] = node - p->start;

        } else {

            p->neighborSlots[j] =
                p->localCount + ghostMap[node];
        }
    }

    p->sendStates = allocate(
        p->sendCount * sizeof(NodeState), comm
    );

    free(ghostMap);

    printf("Rank %d: Local nodes=%d, "
           "CSR entries=%zu, Ghost nodes=%d\n",
           p->rank, p->localCount,
           p->localAdjCount, p->ghostCount);
}

void mpi_exchange(Partition *p, NodeState *current) {

    // Pack boundary node infection states
    for (int i = 0; i < p->sendCount; i++) {

        int localIndex = p->sendIds[i] - p->start;

        if (localIndex < 0 ||
            localIndex >= p->localCount)
            MPI_Abort(p->comm, 1);

        p->sendStates[i] = current[localIndex];
    }

    // Exchange only required boundary-node states
    MPI_Alltoallv(
        p->sendStates,
        p->sendCounts, p->sendDispls,
        MPI_UNSIGNED_CHAR,

        current + p->localCount,
        p->recvCounts, p->recvDispls,
        MPI_UNSIGNED_CHAR,

        p->comm
    );
}

void mpi_partition_free(Partition *p) {

    free(p->rowOffsets);
    free(p->neighborIds);
    free(p->neighborSlots);

    free(p->counts);
    free(p->displs);

    free(p->recvCounts);
    free(p->recvDispls);

    free(p->sendCounts);
    free(p->sendDispls);

    free(p->ghostIds);
    free(p->sendIds);
    free(p->sendStates);

    memset(p, 0, sizeof(*p));
}
