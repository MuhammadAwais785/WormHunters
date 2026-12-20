
#define OMPI_SKIP_MPICXX 1

#include <mpi.h>

extern "C" {
#include "mpi_partition.h"
#include "openmp_eval.h"
}

#include "sim_rng.h"
#include <cuda_runtime.h>
#include <omp.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define BLOCK_SIZE 256

static void gpu_check(cudaError_t err, const char *operation) {

    if (err != cudaSuccess) {
        fprintf(stderr, "%s: %s\n",
                operation, cudaGetErrorString(err));

        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

#define GPU_CHECK(call) gpu_check(call, #call)

template <typename T>
static T *device_allocate(size_t count) {

    T *pointer = nullptr;

    GPU_CHECK(cudaMalloc(
        (void **)&pointer,
        (count ? count : 1) * sizeof(T)
    ));

    return pointer;
}

// ============ GPU BOUNDARY PACKING KERNEL ============

__global__ void pack_boundary(
    int count,
    int start,
    const int *sendIds,
    const NodeState *current,
    NodeState *packed
) {

    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < count)
        packed[i] = current[sendIds[i] - start];
}

// ============ LOCAL CUDA INFECTION KERNEL ============

__global__ void local_infection_kernel(

    int localCount,
    int globalStart,

    const size_t *rows,
    const int *neighborIds,
    const int *neighborSlots,

    const NodeState *current,
    NodeState *next,

    int probability,
    uint64_t seed,
    int step,

    unsigned long long *infectedCount
) {

    int node = blockIdx.x * blockDim.x + threadIdx.x;

    unsigned int infected = 0;

    __shared__ unsigned int counts[BLOCK_SIZE];

    if (node < localCount) {

        NodeState state = current[node];

        if (state == SUSCEPTIBLE) {

            int globalNode = globalStart + node;

            for (size_t j = rows[node];
                 j < rows[node + 1]; j++) {

                int slot = neighborSlots[j];
                int neighbor = neighborIds[j];

                if (current[slot] == INFECTED &&
                    infection_trial(
                        seed, step, globalNode,
                        neighbor, probability)) {

                    state = INFECTED;
                    break;
                }
            }
        }

        next[node] = state;

        infected = state == INFECTED ? 1 : 0;
    }

    counts[threadIdx.x] = infected;

    __syncthreads();

    for (int stride = blockDim.x / 2;
         stride > 0; stride /= 2) {

        if (threadIdx.x < stride) {

            counts[threadIdx.x] +=
                counts[threadIdx.x + stride];
        }

        __syncthreads();
    }

    if (threadIdx.x == 0)
        atomicAdd(infectedCount,
                  (unsigned long long)counts[0]);
}

// ============ GPU RISK ACCUMULATION ============

__global__ void local_risk_kernel(
    int n,
    const NodeState *state,
    unsigned int *risk
) {

    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n && state[i] == INFECTED)
        risk[i]++;
}

// ============ HYBRID MONTE CARLO CONTROLLER ============

static void hybrid_mc_run(
    Partition &p,
    const MCConfig &config,
    const NodeState *rootMask,
    MCResult &result
) {

    memset(&result, 0, sizeof(result));

    int n = p.localCount;
    int slots = n + p.ghostCount;

    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    std::vector<NodeState> mask(n);
    std::vector<NodeState> initial(n);

    std::vector<NodeState> ghosts(
        p.ghostCount ? p.ghostCount : 1
    );

    std::vector<unsigned int> localRisk(n, 0);
    std::vector<unsigned int> gpuRisk(n);

    std::vector<NodeState> globalInitial(
        p.rank == 0 ? p.globalCount : 0
    );

    // MPI distributes quarantine masks
    MPI_Scatterv(
        rootMask,
        p.counts, p.displs, MPI_UNSIGNED_CHAR,
        mask.data(), n, MPI_UNSIGNED_CHAR,
        0, p.comm
    );

    if (p.rank == 0) {

        result.stepTotals = (uint64_t *)calloc(
            (size_t)config.steps + 1,
            sizeof(uint64_t)
        );

        result.runFinals = (size_t *)calloc(
            config.runs, sizeof(size_t)
        );

        result.infectionCounts = (unsigned int *)calloc(
            p.globalCount, sizeof(unsigned int)
        );

        if (!result.stepTotals ||
            !result.runFinals ||
            !result.infectionCounts)
            MPI_Abort(p.comm, 1);
    }

    // GPU memory allocation for local CSR partition
    size_t *dRows =
        device_allocate<size_t>((size_t)n + 1);

    int *dIds =
        device_allocate<int>(p.localAdjCount);

    int *dSlots =
        device_allocate<int>(p.localAdjCount);

    int *dSendIds =
        device_allocate<int>(p.sendCount);

    NodeState *dCurrent =
        device_allocate<NodeState>(slots);

    NodeState *dNext =
        device_allocate<NodeState>(slots);

    NodeState *dPacked =
        device_allocate<NodeState>(p.sendCount);

    unsigned int *dRisk =
        device_allocate<unsigned int>(n);

    unsigned long long *dInfected =
        device_allocate<unsigned long long>(1);

    GPU_CHECK(cudaMemcpy(
        dRows, p.rowOffsets,
        ((size_t)n + 1) * sizeof(size_t),
        cudaMemcpyHostToDevice
    ));

    if (p.localAdjCount) {

        GPU_CHECK(cudaMemcpy(
            dIds, p.neighborIds,
            p.localAdjCount * sizeof(int),
            cudaMemcpyHostToDevice
        ));

        GPU_CHECK(cudaMemcpy(
            dSlots, p.neighborSlots,
            p.localAdjCount * sizeof(int),
            cudaMemcpyHostToDevice
        ));
    }

    if (p.sendCount) {

        GPU_CHECK(cudaMemcpy(
            dSendIds, p.sendIds,
            p.sendCount * sizeof(int),
            cudaMemcpyHostToDevice
        ));
    }

    GPU_CHECK(cudaMemset(
        dRisk, 0, n * sizeof(unsigned int)
    ));

    // Monte Carlo simulation runs
    for (int run = 0; run < config.runs; run++) {

        uint64_t runSeed = mix64(config.seed + run);

        if (p.rank == 0) {

            sim_initialize(
                globalInitial.data(),
                p.globalCount,
                config.initial, runSeed
            );
        }

        // MPI distributes initial infection states
        MPI_Scatterv(
            globalInitial.data(),
            p.counts, p.displs, MPI_UNSIGNED_CHAR,
            initial.data(), n, MPI_UNSIGNED_CHAR,
            0, p.comm
        );

        uint64_t isolated = 0;
        uint64_t active = 0;

        // OpenMP dynamically prepares local states
        #pragma omp parallel for schedule(dynamic, 1024) reduction(+:isolated,active)
        for (int i = 0; i < n; i++) {

            if (mask[i]) {

                if (initial[i] == INFECTED) {
                    isolated++;
                    localRisk[i]++;
                }

                initial[i] = QUARANTINED;

            } else if (initial[i] == INFECTED) {

                active++;
            }
        }

        GPU_CHECK(cudaMemcpy(
            dCurrent, initial.data(),
            n * sizeof(NodeState),
            cudaMemcpyHostToDevice
        ));

        uint64_t globalInfected = 0;

        for (int step = 0; step <= config.steps; step++) {

            uint64_t localInfected = active + isolated;

            if (step > 0) {

                // CUDA packs boundary states
                if (p.sendCount > 0) {

                    int packBlocks =
                        (p.sendCount + BLOCK_SIZE - 1) /
                        BLOCK_SIZE;

                    pack_boundary<<<packBlocks, BLOCK_SIZE>>>(
                        p.sendCount, p.start, dSendIds,
                        dCurrent, dPacked
                    );

                    GPU_CHECK(cudaGetLastError());

                    GPU_CHECK(cudaMemcpy(
                        p.sendStates, dPacked,
                        p.sendCount * sizeof(NodeState),
                        cudaMemcpyDeviceToHost
                    ));
                }

                // MPI boundary-node state exchange
                MPI_Alltoallv(
                    p.sendStates,
                    p.sendCounts, p.sendDispls,
                    MPI_UNSIGNED_CHAR,

                    ghosts.data(),
                    p.recvCounts, p.recvDispls,
                    MPI_UNSIGNED_CHAR,

                    p.comm
                );

                // Transfer only ghost states to GPU
                if (p.ghostCount > 0) {

                    GPU_CHECK(cudaMemcpy(
                        dCurrent + n, ghosts.data(),
                        p.ghostCount * sizeof(NodeState),
                        cudaMemcpyHostToDevice
                    ));
                }

                GPU_CHECK(cudaMemset(
                    dInfected, 0,
                    sizeof(unsigned long long)
                ));

                // GPU calculates local infection states
                local_infection_kernel<<<blocks, BLOCK_SIZE>>>(
                    n, p.start,
                    dRows, dIds, dSlots,
                    dCurrent, dNext,
                    config.probability,
                    runSeed, step,
                    dInfected
                );

                GPU_CHECK(cudaGetLastError());

                unsigned long long count = 0;

                GPU_CHECK(cudaMemcpy(
                    &count, dInfected,
                    sizeof(count),
                    cudaMemcpyDeviceToHost
                ));

                active = count;
                localInfected = active + isolated;

                NodeState *temp = dCurrent;
                dCurrent = dNext;
                dNext = temp;
            }

            // MPI global infection count
            MPI_Reduce(
                &localInfected,
                &globalInfected,
                1, MPI_UINT64_T, MPI_SUM,
                0, p.comm
            );

            if (p.rank == 0)
                result.stepTotals[step] += globalInfected;
        }

        if (p.rank == 0)
            result.runFinals[run] = globalInfected;

        // GPU accumulates risk frequency
        local_risk_kernel<<<blocks, BLOCK_SIZE>>>(
            n, dCurrent, dRisk
        );

        GPU_CHECK(cudaGetLastError());
    }

    GPU_CHECK(cudaMemcpy(
        gpuRisk.data(), dRisk,
        n * sizeof(unsigned int),
        cudaMemcpyDeviceToHost
    ));

    // Combine active and previously isolated infections
    #pragma omp parallel for schedule(dynamic, 1024)
    for (int i = 0; i < n; i++)
        localRisk[i] += gpuRisk[i];

    MPI_Gatherv(
        localRisk.data(), n, MPI_UNSIGNED,
        result.infectionCounts,
        p.counts, p.displs, MPI_UNSIGNED,
        0, p.comm
    );

    GPU_CHECK(cudaFree(dRows));
    GPU_CHECK(cudaFree(dIds));
    GPU_CHECK(cudaFree(dSlots));
    GPU_CHECK(cudaFree(dSendIds));

    GPU_CHECK(cudaFree(dCurrent));
    GPU_CHECK(cudaFree(dNext));
    GPU_CHECK(cudaFree(dPacked));

    GPU_CHECK(cudaFree(dRisk));
    GPU_CHECK(cudaFree(dInfected));
}

// ============ OUTPUT FILE HELPER ============

static FILE *open_result(
    const char *prefix,
    const char *suffix
) {

    char path[512];

    int len = snprintf(path, sizeof(path),
                       "%s_%s.csv", prefix, suffix);

    if (len < 0 || len >= (int)sizeof(path))
        MPI_Abort(MPI_COMM_WORLD, 1);

    FILE *file = fopen(path, "w");

    if (!file)
        MPI_Abort(MPI_COMM_WORLD, 1);

    return file;
}

// ============ HYBRID MAIN PROGRAM ============

int main(int argc, char *argv[]) {

    int provided;

    MPI_Init_thread(
        &argc, &argv, MPI_THREAD_FUNNELED,
        &provided
    );

    if (provided < MPI_THREAD_FUNNELED)
        MPI_Abort(MPI_COMM_WORLD, 1);

    int rank;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    if (argc != 11) {

        if (rank == 0)
            printf("Usage: graph risk_counts initial steps "
                   "probability runs budget seed threads prefix\n");

        MPI_Finalize();
        return 1;
    }

    MCConfig config;

    config.initial = atoi(argv[3]);
    config.steps = atoi(argv[4]);
    config.probability = atoi(argv[5]);
    config.runs = atoi(argv[6]);
    config.seed = strtoull(argv[8], NULL, 10);

    int budget = atoi(argv[7]);
    int threads = atoi(argv[9]);

    if (threads <= 0 || config.runs <= 0 ||
        config.steps < 0 || config.initial < 0 ||
        config.probability < 0 ||
        config.probability > 100)
        MPI_Abort(MPI_COMM_WORLD, 1);

    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    // Assign available NVIDIA GPU
    int devices = 0;

    GPU_CHECK(cudaGetDeviceCount(&devices));

    if (devices == 0)
        MPI_Abort(MPI_COMM_WORLD, 1);

    int deviceID = rank % devices;

    GPU_CHECK(cudaSetDevice(deviceID));

    printf("MPI Rank %d using GPU %d\n", rank, deviceID);

    CSRGraph global = {0};

    std::vector<NodeState> masks[4];

    if (rank == 0) {

        if (!csr_load(argv[1], &global))
            MPI_Abort(MPI_COMM_WORLD, 1);

        int n = global.nodeCount;

        if (budget < 0 || budget > n ||
            config.initial > n)
            MPI_Abort(MPI_COMM_WORLD, 1);

        std::vector<unsigned int> risk(n);

        FILE *input = fopen(argv[2], "r");

        if (!input)
            MPI_Abort(MPI_COMM_WORLD, 1);

        char header[256];

        if (!fgets(header, sizeof(header), input))
            MPI_Abort(MPI_COMM_WORLD, 1);

        int trainingRuns = 0;

        for (int i = 0; i < n; i++) {

            int node, runs;
            unsigned int infected;

            if (fscanf(input, "%d,%u,%d",
                       &node, &infected, &runs) != 3)
                MPI_Abort(MPI_COMM_WORLD, 1);

            if (node != i || runs <= 0 ||
                infected > (unsigned int)runs)
                MPI_Abort(MPI_COMM_WORLD, 1);

            if (i == 0)
                trainingRuns = runs;

            if (runs != trainingRuns)
                MPI_Abort(MPI_COMM_WORLD, 1);

            risk[node] = infected;
        }

        fclose(input);

        // OpenMP-based degree and risk ranking
        double rankStart = omp_get_wtime();

        RankedNode *degree =
            omp_rank_nodes(&global, risk.data(), 0);

        RankedNode *ranking =
            omp_rank_nodes(&global, risk.data(), 1);

        if (!degree || !ranking)
            MPI_Abort(MPI_COMM_WORLD, 1);

        // OpenMP dynamically prepares strategies
        #pragma omp parallel for schedule(dynamic, 1)
        for (int s = 0; s < 4; s++) {

            masks[s].assign(n, 0);

            if (s == 1) {

                sim_initialize(masks[s].data(), n,
                               budget, config.seed);

            } else if (s == 2 || s == 3) {

                RankedNode *order =
                    s == 2 ? degree : ranking;

                for (int i = 0; i < budget; i++)
                    masks[s][order[i].node] = 1;
            }
        }

        FILE *rankFile = open_result(argv[10], "ranking");

        fprintf(rankFile,
            "Rank,NodeID,Degree,InfectedRuns,TotalRuns,RiskPercent\n");

        int limit = budget > 100 ? budget : 100;

        if (limit > n)
            limit = n;

        for (int i = 0; i < limit; i++) {

            fprintf(rankFile,
                "%d,%d,%zu,%u,%d,%.4f\n",
                i + 1, ranking[i].node,
                ranking[i].degree,
                ranking[i].infectedRuns,
                trainingRuns,
                100.0 * ranking[i].infectedRuns /
                trainingRuns);
        }

        fclose(rankFile);

        free(degree);
        free(ranking);

        printf("OpenMP Ranking and Preparation Time: %.6f seconds\n",
               omp_get_wtime() - rankStart);
    }

    // MPI partitions the network
    Partition p;

    mpi_partition_create(
        rank == 0 ? &global : NULL,
        MPI_COMM_WORLD, &p
    );

    if (rank == 0)
        csr_free(&global);

    const char *names[] = {
        "No Quarantine",
        "Random",
        "Degree-Based",
        "Risk-Based"
    };

    MCResult results[4] = {0};

    double times[4] = {0};

    MPI_Barrier(p.comm);

    double totalStart = MPI_Wtime();

    // All MPI ranks evaluate strategies in the same order
    for (int s = 0; s < 4; s++) {

        if (rank == 0) {
            printf("\nHybrid evaluating: %s\n", names[s]);
            fflush(stdout);
        }

        MPI_Barrier(p.comm);

        double start = MPI_Wtime();

        hybrid_mc_run(
            p, config,
            rank == 0 ? masks[s].data() : NULL,
            results[s]
        );

        double localTime = MPI_Wtime() - start;

        MPI_Reduce(
            &localTime, &times[s],
            1, MPI_DOUBLE, MPI_MAX,
            0, p.comm
        );
    }

    double localWall = MPI_Wtime() - totalStart;

    double wallTime = 0;

    MPI_Reduce(
        &localWall, &wallTime,
        1, MPI_DOUBLE, MPI_MAX,
        0, p.comm
    );

    if (rank == 0) {

        FILE *summary = open_result(argv[10], "summary");
        FILE *curve = open_result(argv[10], "curve");

        fprintf(summary,
            "Strategy,Budget,AverageInfected,InfectionPercent,"
            "PreventedInfections,ReductionPercent,Seconds\n");

        fprintf(curve, "Strategy,Step,AverageInfected\n");

        double average[4];
        double prevented[4];
        double reduction[4];

        double baseline =
            (double)results[0].stepTotals[config.steps] /
            config.runs;

        // OpenMP evaluates strategy effectiveness
        #pragma omp parallel for schedule(dynamic, 1)
        for (int s = 0; s < 4; s++) {

            average[s] =
                (double)results[s].stepTotals[config.steps] /
                config.runs;

            prevented[s] = baseline - average[s];

            reduction[s] =
                baseline > 0 ?
                100.0 * prevented[s] / baseline : 0;
        }

        for (int s = 0; s < 4; s++) {

            printf("%s: %.2f infected, %.2f%% reduction, "
                   "%.6f seconds\n",
                   names[s], average[s],
                   reduction[s], times[s]);

            fprintf(summary,
                "%s,%d,%.4f,%.4f,%.4f,%.4f,%.6f\n",
                names[s], s == 0 ? 0 : budget,
                average[s],
                average[s] * 100.0 / p.globalCount,
                prevented[s], reduction[s], times[s]);

            for (int step = 0; step <= config.steps; step++) {

                fprintf(curve, "%s,%d,%.4f\n",
                    names[s], step,
                    (double)results[s].stepTotals[step] /
                    config.runs);
            }

            mc_free(&results[s]);
        }

        printf("Hybrid Evaluation Wall Time: %.6f seconds\n",
               wallTime);

        fclose(summary);
        fclose(curve);
    }

    mpi_partition_free(&p);

    MPI_Finalize();

    return 0;
}
