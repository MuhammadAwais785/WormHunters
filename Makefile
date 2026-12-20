.RECIPEPREFIX := >

CC = gcc
MPICC = mpicc
NVCC = nvcc

CFLAGS = -O2 -Wall -Wextra -std=c11 -Iinclude
CUDA_ARCH = sm_75
CUDA_FLAGS = -O3 -arch=$(CUDA_ARCH) -std=c++17 -Iinclude

COMMON = build/csr.o build/simulation.o build/monte_carlo.o

.PHONY: all test datasets clean

all: build/prepare_graph build/test_csr build/sequential \
     build/test_simulation build/monte_carlo \
     build/test_monte_carlo build/quarantine_eval \
     build/test_quarantine build/openmp_eval \
     build/mpi_simulation build/cuda_mc build/hybrid

build:
>mkdir -p build

build/%.o: src/%.c $(wildcard include/*.h) | build
>$(CC) $(CFLAGS) -c $< -o $@

build/openmp.o: src/openmp.c $(wildcard include/*.h) | build
>$(CC) $(CFLAGS) -fopenmp -c $< -o $@

build/mpi_partition.o: src/mpi_partition.c $(wildcard include/*.h) | build
>$(MPICC) $(CFLAGS) -c $< -o $@

build/prepare_graph: src/prepare_graph.c | build
>$(CC) $(CFLAGS) $< -o $@

build/test_csr: tests/test_csr.c build/csr.o
>$(CC) $(CFLAGS) $^ -o $@

build/sequential: src/sequential.c build/csr.o build/simulation.o
>$(CC) $(CFLAGS) $^ -o $@

build/test_simulation: tests/test_simulation.c build/csr.o build/simulation.o
>$(CC) $(CFLAGS) $^ -o $@

build/monte_carlo: src/mc_main.c $(COMMON)
>$(CC) $(CFLAGS) $^ -o $@

build/test_monte_carlo: tests/test_monte_carlo.c $(COMMON)
>$(CC) $(CFLAGS) $^ -o $@

build/quarantine_eval: src/quarantine_eval.c $(COMMON) build/quarantine.o
>$(CC) $(CFLAGS) $^ -o $@

build/test_quarantine: tests/test_quarantine.c $(COMMON) build/quarantine.o
>$(CC) $(CFLAGS) $^ -o $@

build/openmp_eval: src/openmp_main.c $(COMMON) build/quarantine.o build/openmp.o
>$(CC) $(CFLAGS) -fopenmp $^ -o $@

build/mpi_simulation: src/mpi_main.c src/mpi_simulation.c $(COMMON) build/mpi_partition.o
>$(MPICC) $(CFLAGS) $^ -o $@

build/cuda_mc: src/cuda_main.cu src/cuda_simulation.cu $(COMMON)
>$(NVCC) $(CUDA_FLAGS) $^ -o $@

build/hybrid: src/hybrid.cu $(COMMON) build/quarantine.o build/openmp.o build/mpi_partition.o
>$(NVCC) $(CUDA_FLAGS) -Xcompiler=-fopenmp $(shell $(MPICC) --showme:compile) $^ $(shell $(MPICC) --showme:link) -o $@

datasets: build/prepare_graph
>bash scripts/download_datasets.sh
>./build/prepare_graph datasets/facebook.txt datasets/small_graph.txt datasets/small_mapping.txt 0
>./build/prepare_graph datasets/youtube.txt datasets/large_graph.txt datasets/large_mapping.txt 1000000

test: build/test_csr build/test_simulation build/test_monte_carlo build/test_quarantine
>./build/test_csr tests/csr_fixture.txt 4 4 exact
>./build/test_simulation
>./build/test_monte_carlo
>./build/test_quarantine

clean:
>rm -rf build

