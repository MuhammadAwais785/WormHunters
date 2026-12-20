#ifndef MPI_PARTITION_H
#define MPI_PARTITION_H

#include "monte_carlo.h"
#include <mpi.h>

typedef struct {

    MPI_Comm comm;

    int rank;
    int processes;

    int globalCount;
    int start;
    int localCount;

    size_t localAdjCount;
    size_t *rowOffsets;

    int *neighborIds;
    int *neighborSlots;

    int *counts;
    int *displs;

    int ghostCount;
    int sendCount;

    int *recvCounts;
    int *recvDispls;

    int *sendCounts;
    int *sendDispls;

    int *ghostIds;
    int *sendIds;

    NodeState *sendStates;

} Partition;

void mpi_partition_create(
    const CSRGraph *global,
    MPI_Comm comm,
    Partition *p
);

void mpi_partition_free(Partition *p);

void mpi_exchange(
    Partition *p,
    NodeState *current
);

int mpi_mc_run(
    Partition *p,
    const MCConfig *config,
    const NodeState *rootMask,
    MCResult *result
);

#endif
