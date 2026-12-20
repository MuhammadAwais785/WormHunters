# WormHunters

Parallel and Distributed Computing Semester Project

## Problem Statement

WormHunters simulates computer worm propagation across a
network of one million hosts. It estimates infection risk,
identifies high-risk nodes, and evaluates quarantine strategies
using parallel and distributed computing techniques.

The project uses an abstract graph-based infection model.
It does not create or execute an actual computer worm.

## Technologies

- C
- CUDA C/C++
- OpenMP
- MPI
- Python for benchmarking and visualization
- Google Colab
- NVIDIA Tesla T4 GPU

## Datasets

| Dataset | Nodes | Undirected Edges |
|---|---:|---:|
| SNAP Facebook | 4,039 | 88,234 |
| Prepared SNAP YouTube | 1,000,000 | 2,782,786 |

Sources:

- https://snap.stanford.edu/data/ego-Facebook.html
- https://snap.stanford.edu/data/com-Youtube.html

Social network graphs are used as proxy network topologies.

## Project Architecture

1. Dataset acquisition and preprocessing
2. Graph construction using CSR
3. Sequential infection simulation
4. Monte Carlo simulation
5. High-risk node identification
6. Quarantine strategy evaluation
7. OpenMP parallel execution
8. MPI graph partitioning and boundary communication
9. CUDA GPU acceleration
10. Hybrid OpenMP, MPI and CUDA execution
11. Correctness validation
12. Performance benchmarking and visualization

## Parallel Computing

### OpenMP

Dynamic scheduling is used for quarantine strategy evaluation
and parallel risk-ranking operations.

### MPI

The network is partitioned across MPI processes.
Boundary-node infection states are exchanged between processes
during every simulation step.

### CUDA

The graph is stored in CSR format on the GPU.
CUDA kernels execute parallel infection-state updates and
Monte Carlo simulation operations.

### Hybrid

The hybrid implementation combines OpenMP, MPI and CUDA
within a single application.

## Repository Structure

    WormHunters/
    |-- datasets/
    |-- include/
    |-- src/
    |-- tests/
    |-- scripts/
    |-- results/
    |   `-- figures/
    |-- Makefile
    `-- README.md

## Build and Test

Enable a GPU runtime in Google Colab and install the
required C, MPI and CUDA compilation tools.

Prepare datasets:

```bash
make datasets
```

Compile the project:

```bash
make all
```

Run functional tests:

```bash
make test
```

The CUDA build is configured for the Tesla T4 GPU.

## Benchmarking

Generate the baseline Monte Carlo risk data:

```bash
./build/monte_carlo datasets/large_graph.txt \
100 20 30 100 42 results/mc_large
```

Run the benchmark and visualization scripts:

```bash
python3 scripts/benchmark.py
python3 scripts/plot_results.py
```

Generated datasets and raw risk-count files are excluded
from Git and must be regenerated when necessary.

## Quarantine Strategies

- No quarantine
- Random quarantine
- Degree-based quarantine
- Risk-based quarantine

The large graph evaluation uses a quarantine budget
of 10,000 nodes (1% of the network).

## Quarantine Results

100 Monte Carlo runs on one million nodes:

| Strategy | Average Infected | Reduction |
|---|---:|---:|
| No Quarantine | 993199.53 | 0.00% |
| Random | 976813.92 | 1.65% |
| Degree-Based | 622826.33 | 37.29% |
| Risk-Based | 622910.28 | 37.28% |

Degree-based and risk-based quarantine performed similarly
and substantially outperformed random quarantine.

## Performance Results

Three benchmark trials were conducted using 20 Monte Carlo
runs per trial. Reported times are median simulation times.

### Baseline Monte Carlo Simulation

| Implementation | Time (seconds) | Speedup |
|---|---:|---:|
| Sequential | 4.272957 | 1.000x |
| MPI | 4.863647 | 0.878x |
| CUDA | 0.643543 | 6.640x |

### Quarantine Evaluation

| Implementation | Time (seconds) | Speedup |
|---|---:|---:|
| Sequential | 23.656807 | 1.000x |
| OpenMP | 18.667537 | 1.267x |
| Hybrid | 5.615151 | 4.213x |

The two workload groups have separate sequential baselines.

## Results Visualization

### Infection Propagation

![Infection Propagation](results/figures/infection_propagation.png)

### Quarantine Comparison

![Quarantine Comparison](results/figures/quarantine_comparison.png)

### Quarantine Curves

![Quarantine Curves](results/figures/quarantine_curves.png)

### Execution Time

![Execution Time](results/figures/execution_time.png)

### Speedup

![Speedup](results/figures/speedup.png)

### High-Risk Nodes

![High Risk Nodes](results/figures/high_risk_nodes.png)

## Validation

- CSR validation: Passed
- Simulation tests: 7/7 passed
- Monte Carlo tests: 4/4 passed
- Quarantine tests: 6/6 passed
- OpenMP comparisons: 6/6 passed
- MPI comparisons: 9/9 passed
- CUDA comparisons: 9/9 passed
- Hybrid comparisons: 6/6 passed
- Benchmark correctness: All three trials passed

## Limitations

- Experiments were performed on a single Google Colab VM
  with two logical CPU cores and one Tesla T4 GPU.
- MPI processes and hybrid GPU operations share the
  available physical hardware.
- Multi-machine and multi-GPU scalability were not tested.
- Social network topology is a proxy for computer networks.
- Infection probabilities are simulation assumptions,
  not measurements from real-world worm outbreaks.

## Conclusion

WormHunters successfully demonstrates large-scale worm
propagation simulation using CSR, Monte Carlo methods,
OpenMP, MPI and CUDA. GPU acceleration improves simulation
performance, while targeted quarantine reduces the number
of infected hosts under the selected simulation parameters.
