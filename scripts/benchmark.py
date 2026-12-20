import csv
import filecmp
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])

TRIALS = 3
RUNS = 20

graph = "datasets/large_graph.txt"
risk = "results/mc_large_risk_counts.csv"

Path("build/benchmark").mkdir(parents=True, exist_ok=True)

mpi = [
    "mpirun",
    "--allow-run-as-root",
    "--oversubscribe",
    "--stdin", "none",
    "-np", "2"
]

baseline_args = [
    graph, "100", "20", "30", str(RUNS), "42"
]

strategy_args = [
    graph, risk, "100", "20", "30",
    str(RUNS), "10000", "2026"
]

records = []

def read_csv(path):

    with open(path) as f:
        return list(csv.DictReader(f))


def execute(group, name, trial, command, prefix, timing_label):

    print(f"Trial {trial}: {group} / {name}", flush=True)

    start = time.perf_counter()

    process = subprocess.run(
        command + [prefix],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL
    )

    wall_time = time.perf_counter() - start

    if process.returncode != 0:

        print(process.stdout)
        print(process.stderr)

        raise RuntimeError(f"{name} execution failed")

    if timing_label == "sum":

        summary = read_csv(prefix + "_summary.csv")

        elapsed = sum(
            float(row["Seconds"]) for row in summary
        )

    else:

        output = process.stdout + process.stderr

        match = re.search(
            re.escape(timing_label) +
            r":\s*([0-9.]+)\s*seconds",
            output
        )

        if not match:
            raise RuntimeError("Timing output missing")

        elapsed = float(match.group(1))

    records.append({
        "Workload": group,
        "Implementation": name,
        "Trial": trial,
        "MonteCarloRuns": RUNS,
        "SimulationSeconds": elapsed,
        "EndToEndSeconds": wall_time
    })

    print(
        f"Simulation: {elapsed:.4f}s, "
        f"End-to-end: {wall_time:.4f}s",
        flush=True
    )


def compare_baseline(reference, actual):

    for suffix in ["runs", "curve", "risk_counts"]:

        assert filecmp.cmp(
            reference + "_" + suffix + ".csv",
            actual + "_" + suffix + ".csv",
            shallow=False
        )


def compare_strategies(reference, actual):

    a = read_csv(reference + "_summary.csv")
    b = read_csv(actual + "_summary.csv")

    for row in a + b:
        row.pop("Seconds", None)

    assert a == b

    for suffix in ["curve", "ranking"]:

        assert filecmp.cmp(
            reference + "_" + suffix + ".csv",
            actual + "_" + suffix + ".csv",
            shallow=False
        )


for trial in range(1, TRIALS + 1):

    print(f"\n===== BENCHMARK TRIAL {trial} =====", flush=True)

    base = "build/benchmark/"

    # Workload 1: Baseline Monte Carlo

    reference = base + "baseline_seq"

    execute(
        "Baseline", "Sequential", trial,
        ["./build/monte_carlo"] + baseline_args,
        reference, "Execution Time"
    )

    actual = base + "baseline_mpi"

    execute(
        "Baseline", "MPI", trial,
        mpi + ["./build/mpi_simulation"] + baseline_args,
        actual, "MPI Execution Time"
    )

    compare_baseline(reference, actual)

    actual = base + "baseline_cuda"

    execute(
        "Baseline", "CUDA", trial,
        ["./build/cuda_mc"] + baseline_args,
        actual, "CUDA Total Execution Time"
    )

    compare_baseline(reference, actual)

    # Workload 2: Quarantine strategy evaluation

    reference = base + "strategy_seq"

    execute(
        "Quarantine", "Sequential", trial,
        ["./build/quarantine_eval"] + strategy_args,
        reference, "sum"
    )

    actual = base + "strategy_openmp"

    execute(
        "Quarantine", "OpenMP", trial,
        ["./build/openmp_eval"] + strategy_args + ["2"],
        actual, "OpenMP Evaluation Wall Time"
    )

    compare_strategies(reference, actual)

    actual = base + "strategy_hybrid"

    execute(
        "Quarantine", "Hybrid", trial,
        mpi + ["./build/hybrid"] + strategy_args + ["2"],
        actual, "Hybrid Evaluation Wall Time"
    )

    compare_strategies(reference, actual)

    print(f"Trial {trial}: Correctness validation PASSED")

# Save all measured timings
with open("results/benchmark_trials.csv", "w") as f:

    writer = csv.DictWriter(
        f, fieldnames=list(records[0].keys())
    )

    writer.writeheader()
    writer.writerows(records)

# Calculate statistics
summary = []

for group, implementations in [
    ("Baseline", ["Sequential", "MPI", "CUDA"]),
    ("Quarantine", ["Sequential", "OpenMP", "Hybrid"])
]:

    baseline = statistics.median(
        r["SimulationSeconds"]
        for r in records
        if r["Workload"] == group
        and r["Implementation"] == "Sequential"
    )

    for name in implementations:

        matches = [
            r for r in records
            if r["Workload"] == group
            and r["Implementation"] == name
        ]

        times = [r["SimulationSeconds"] for r in matches]

        median = statistics.median(times)

        speedup = baseline / median

        if name in ["MPI", "OpenMP"]:
            efficiency = speedup / 2 * 100
        elif name == "Sequential":
            efficiency = 100.0
        else:
            efficiency = ""

        summary.append({
            "Workload": group,
            "Implementation": name,
            "MedianSeconds": round(median, 6),
            "MeanSeconds": round(statistics.mean(times), 6),
            "StdDevSeconds": round(statistics.stdev(times), 6),
            "Speedup": round(speedup, 4),
            "CPUEfficiencyPercent": efficiency,
            "MedianEndToEndSeconds": round(
                statistics.median(
                    r["EndToEndSeconds"] for r in matches
                ), 6
            )
        })

with open("results/benchmark_summary.csv", "w") as f:

    writer = csv.DictWriter(
        f, fieldnames=list(summary[0].keys())
    )

    writer.writeheader()
    writer.writerows(summary)

print("\n===== FINAL BENCHMARK SUMMARY =====")

for row in summary:

    print(
        f'{row["Workload"]} | '
        f'{row["Implementation"]}: '
        f'{row["MedianSeconds"]:.6f}s | '
        f'Speedup: {row["Speedup"]:.3f}x'
    )

print("All benchmark correctness comparisons PASSED.")
