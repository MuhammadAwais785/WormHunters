#include "cuda_simulation.h"
#include "sim_rng.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define BLOCK_SIZE 256

static void cuda_check(
    cudaError_t error,
    const char *operation
) {

    if (error != cudaSuccess) {
        fprintf(stderr, "%s: %s\n",
                operation, cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }
}

#define CUDA_CHECK(call) cuda_check(call, #call)

// ============ GPU INFECTION KERNEL ============

__global__ void infection_kernel(
    int nodes,

    const size_t *rowOffsets,
    const int *columnIndices,

    const NodeState *current,
    NodeState *next,

    int probability,
    uint64_t seed,
    int step,

    unsigned long long *stepTotals,
    unsigned long long *runFinals,

    int run,
    int finalStep
) {

    int node = blockIdx.x * blockDim.x + threadIdx.x;

    unsigned int infected = 0;

    __shared__ unsigned int blockCounts[BLOCK_SIZE];

    if (node < nodes) {

        NodeState state = current[node];

        // Only susceptible nodes can become infected
        if (state == SUSCEPTIBLE) {

            size_t start = rowOffsets[node];
            size_t end = rowOffsets[node + 1];

            // Visit neighbors using GPU CSR
            for (size_t j = start; j < end; j++) {

                int neighbor = columnIndices[j];

                if (current[neighbor] == INFECTED &&
                    infection_trial(
                        seed, step, node,
                        neighbor, probability)) {

                    state = INFECTED;
                    break;
                }
            }
        }

        next[node] = state;

        infected = state == INFECTED ? 1 : 0;
    }

    // Shared memory reduction
    blockCounts[threadIdx.x] = infected;

    __syncthreads();

    for (int stride = blockDim.x / 2;
         stride > 0; stride /= 2) {

        if (threadIdx.x < stride) {

            blockCounts[threadIdx.x] +=
                blockCounts[threadIdx.x + stride];
        }

        __syncthreads();
    }

    // One atomic operation per thread block
    if (threadIdx.x == 0) {

        unsigned long long total = blockCounts[0];

        atomicAdd(&stepTotals[step], total);

        if (step == finalStep)
            atomicAdd(&runFinals[run], total);
    }
}

// ============ GPU RISK COUNT KERNEL ============

__global__ void risk_count_kernel(
    int nodes,
    const NodeState *state,
    unsigned int *riskCounts
) {

    int node = blockIdx.x * blockDim.x + threadIdx.x;

    if (node < nodes && state[node] == INFECTED)
        riskCounts[node]++;
}

// ============ GPU MONTE CARLO CONTROLLER ============

int cuda_mc_run(
    const CSRGraph *graph,
    const MCConfig *config,
    const NodeState *quarantineMask,
    MCResult *result,
    double *kernelSeconds
) {

    memset(result, 0, sizeof(*result));

    int n = graph->nodeCount;

    if (n <= 0 || config->runs <= 0 ||
        config->steps < 0 ||
        config->initial < 0 ||
        config->initial > n ||
        config->probability < 0 ||
        config->probability > 100)
        return 0;

    int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Host-side result arrays
    result->stepTotals = (uint64_t *)calloc(
        (size_t)config->steps + 1,
        sizeof(uint64_t)
    );

    result->runFinals = (size_t *)calloc(
        config->runs, sizeof(size_t)
    );

    result->infectionCounts = (unsigned int *)calloc(
        n, sizeof(unsigned int)
    );

    if (!result->stepTotals ||
        !result->runFinals ||
        !result->infectionCounts) {

        mc_free(result);
        return 0;
    }

    std::vector<NodeState> hostInitial(n);

    std::vector<unsigned int> gpuRisk(n);

    std::vector<unsigned long long> gpuFinals(config->runs);

    // Device memory pointers
    size_t *dRows = NULL;
    int *dColumns = NULL;

    NodeState *dCurrent = NULL;
    NodeState *dNext = NULL;

    unsigned int *dRisk = NULL;

    unsigned long long *dStepTotals = NULL;
    unsigned long long *dRunFinals = NULL;

    // Allocate CSR graph on GPU
    CUDA_CHECK(cudaMalloc(
        (void **)&dRows,
        ((size_t)n + 1) * sizeof(size_t)
    ));

    size_t columnSize =
        graph->adjacencyCount ?
        graph->adjacencyCount : 1;

    CUDA_CHECK(cudaMalloc(
        (void **)&dColumns,
        columnSize * sizeof(int)
    ));

    CUDA_CHECK(cudaMalloc(
        (void **)&dCurrent,
        n * sizeof(NodeState)
    ));

    CUDA_CHECK(cudaMalloc(
        (void **)&dNext,
        n * sizeof(NodeState)
    ));

    CUDA_CHECK(cudaMalloc(
        (void **)&dRisk,
        n * sizeof(unsigned int)
    ));

    CUDA_CHECK(cudaMalloc(
        (void **)&dStepTotals,
        ((size_t)config->steps + 1) *
        sizeof(unsigned long long)
    ));

    CUDA_CHECK(cudaMalloc(
        (void **)&dRunFinals,
        config->runs * sizeof(unsigned long long)
    ));

    // Copy CSR graph to GPU only once
    CUDA_CHECK(cudaMemcpy(
        dRows, graph->rowOffsets,
        ((size_t)n + 1) * sizeof(size_t),
        cudaMemcpyHostToDevice
    ));

    if (graph->adjacencyCount > 0) {

        CUDA_CHECK(cudaMemcpy(
            dColumns, graph->columnIndices,
            graph->adjacencyCount * sizeof(int),
            cudaMemcpyHostToDevice
        ));
    }

    CUDA_CHECK(cudaMemset(
        dRisk, 0, n * sizeof(unsigned int)
    ));

    CUDA_CHECK(cudaMemset(
        dStepTotals, 0,
        ((size_t)config->steps + 1) *
        sizeof(unsigned long long)
    ));

    CUDA_CHECK(cudaMemset(
        dRunFinals, 0,
        config->runs * sizeof(unsigned long long)
    ));

    cudaEvent_t eventStart, eventEnd;

    CUDA_CHECK(cudaEventCreate(&eventStart));
    CUDA_CHECK(cudaEventCreate(&eventEnd));

    double totalKernelTime = 0.0;

    uint64_t totalIsolated = 0;

    // Execute complete Monte Carlo runs
    for (int run = 0; run < config->runs; run++) {

        uint64_t runSeed = mix64(config->seed + run);

        sim_initialize(hostInitial.data(), n,
                       config->initial, runSeed);

        size_t isolatedInitial = 0;

        if (quarantineMask != NULL) {

            for (int i = 0; i < n; i++) {

                if (quarantineMask[i]) {

                    if (hostInitial[i] == INFECTED) {

                        isolatedInitial++;
                        result->infectionCounts[i]++;
                    }

                    hostInitial[i] = QUARANTINED;
                }
            }
        }

        totalIsolated += isolatedInitial;

        result->stepTotals[0] += config->initial;

        result->runFinals[run] =
            config->steps == 0 ?
            config->initial : isolatedInitial;

        // Transfer initial infection states
        CUDA_CHECK(cudaMemcpy(
            dCurrent, hostInitial.data(),
            n * sizeof(NodeState),
            cudaMemcpyHostToDevice
        ));

        CUDA_CHECK(cudaEventRecord(eventStart));

        // Launch infection kernel for every step
        for (int step = 1; step <= config->steps; step++) {

            infection_kernel<<<blocks, BLOCK_SIZE>>>(
                n,
                dRows, dColumns,
                dCurrent, dNext,
                config->probability,
                runSeed, step,
                dStepTotals, dRunFinals,
                run, config->steps
            );

            CUDA_CHECK(cudaGetLastError());

            // Device pointer swapping
            NodeState *temp = dCurrent;
            dCurrent = dNext;
            dNext = temp;
        }

        // Accumulate infection frequency on GPU
        risk_count_kernel<<<blocks, BLOCK_SIZE>>>(
            n, dCurrent, dRisk
        );

        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaEventRecord(eventEnd));
        CUDA_CHECK(cudaEventSynchronize(eventEnd));

        float milliseconds = 0;

        CUDA_CHECK(cudaEventElapsedTime(
            &milliseconds, eventStart, eventEnd
        ));

        totalKernelTime += milliseconds / 1000.0;
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    // Transfer Monte Carlo results to CPU
    if (config->steps > 0) {

        CUDA_CHECK(cudaMemcpy(
            result->stepTotals + 1,
            dStepTotals + 1,
            config->steps * sizeof(unsigned long long),
            cudaMemcpyDeviceToHost
        ));

        CUDA_CHECK(cudaMemcpy(
            gpuFinals.data(), dRunFinals,
            config->runs * sizeof(unsigned long long),
            cudaMemcpyDeviceToHost
        ));

        for (int step = 1; step <= config->steps; step++)
            result->stepTotals[step] += totalIsolated;

        for (int run = 0; run < config->runs; run++)
            result->runFinals[run] += gpuFinals[run];
    }

    CUDA_CHECK(cudaMemcpy(
        gpuRisk.data(), dRisk,
        n * sizeof(unsigned int),
        cudaMemcpyDeviceToHost
    ));

    for (int i = 0; i < n; i++)
        result->infectionCounts[i] += gpuRisk[i];

    if (kernelSeconds)
        *kernelSeconds = totalKernelTime;

    // Release GPU memory
    CUDA_CHECK(cudaEventDestroy(eventStart));
    CUDA_CHECK(cudaEventDestroy(eventEnd));

    CUDA_CHECK(cudaFree(dRows));
    CUDA_CHECK(cudaFree(dColumns));

    CUDA_CHECK(cudaFree(dCurrent));
    CUDA_CHECK(cudaFree(dNext));

    CUDA_CHECK(cudaFree(dRisk));
    CUDA_CHECK(cudaFree(dStepTotals));
    CUDA_CHECK(cudaFree(dRunFinals));

    return 1;
}
