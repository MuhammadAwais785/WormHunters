import csv
import math
import re
import subprocess
import time

from itertools import islice
from pathlib import Path
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]

DATASETS = {
    "Facebook": ("datasets/small_graph.txt", 4039),
    "YouTube": ("datasets/large_graph.txt", 1000000)
}

MPI = [
    "mpirun",
    "--allow-run-as-root",
    "--oversubscribe",
    "--stdin", "none",
    "-np", "2"
]

BASELINE_MODES = [
    "Sequential",
    "MPI",
    "CUDA"
]

QUARANTINE_MODES = [
    "Sequential",
    "OpenMP",
    "Hybrid"
]


def read_csv(path, limit=None):

    with open(path, newline="") as file:

        reader = csv.DictReader(file)

        if limit is not None:
            return list(islice(reader, limit))

        return list(reader)


def execute(command):

    start = time.perf_counter()

    result = subprocess.run(
        [str(arg) for arg in command],
        cwd=ROOT,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=240
    )

    wall_time = time.perf_counter() - start

    output = result.stdout + "\n" + result.stderr

    if result.returncode != 0:
        raise RuntimeError(output[-3000:])

    return output, wall_time


def get_timing(output, label):

    match = re.search(
        re.escape(label) + r":\s*([0-9.]+)\s*seconds",
        output
    )

    if not match:
        raise RuntimeError("Execution timing not found")

    return float(match.group(1))


def run_simulation(
    dataset,
    workload,
    mode,
    initial,
    probability,
    steps,
    runs,
    budget_percent=1
):

    if dataset not in DATASETS:
        raise ValueError("Invalid dataset")

    graph, nodes = DATASETS[dataset]

    initial = int(initial)
    probability = int(probability)
    steps = int(steps)
    runs = int(runs)
    budget_percent = float(budget_percent)

    if not 1 <= initial <= 1000:
        raise ValueError("Invalid initial infection count")

    if not 0 <= probability <= 100:
        raise ValueError("Invalid infection probability")

    if not 1 <= steps <= 50:
        raise ValueError("Invalid simulation steps")

    if not 1 <= runs <= 100:
        raise ValueError("Invalid Monte Carlo runs")

    if not math.isfinite(budget_percent) or not 0 <= budget_percent <= 10:
        raise ValueError("Invalid quarantine budget")

    if workload == "Baseline":
        if mode not in BASELINE_MODES:
            raise ValueError("Invalid baseline execution mode")

    elif workload == "Quarantine":
        if mode not in QUARANTINE_MODES:
            raise ValueError("Invalid quarantine execution mode")

    else:
        raise ValueError("Invalid workload")

    if not (ROOT / graph).exists():
        raise FileNotFoundError("Dataset missing. Run make datasets.")

    folder = ROOT / "build" / "interface_runs" / uuid4().hex

    folder.mkdir(parents=True, exist_ok=True)

    prefix = str(folder / "simulation")

    training_time = 0
    training_output = ""

    if workload == "Baseline":

        args = [
            graph,
            initial,
            steps,
            probability,
            runs,
            42
        ]

        commands = {
            "Sequential": ["./build/monte_carlo"],
            "MPI": MPI + ["./build/mpi_simulation"],
            "CUDA": ["./build/cuda_mc"]
        }

        labels = {
            "Sequential": "Execution Time",
            "MPI": "MPI Execution Time",
            "CUDA": "CUDA Total Execution Time"
        }

        output, wall_time = execute(
            commands[mode] + args + [prefix]
        )

        simulation_time = get_timing(
            output,
            labels[mode]
        )

        curve = read_csv(prefix + "_curve.csv")

        average_infected = float(
            curve[-1]["AverageInfected"]
        )

        summary = [{
            "Implementation": mode,
            "TotalNodes": nodes,
            "AverageInfected": average_infected,
            "InfectionPercent": round(
                average_infected / nodes * 100, 4
            ),
            "Seconds": simulation_time
        }]

        ranking = []

    else:

        training_prefix = str(folder / "training")

        training_output, training_time = execute([
            "./build/monte_carlo",
            graph,
            initial,
            steps,
            probability,
            runs,
            42,
            training_prefix
        ])

        risk_file = training_prefix + "_risk_counts.csv"

        budget = int(nodes * budget_percent / 100)

        args = [
            graph,
            risk_file,
            initial,
            steps,
            probability,
            runs,
            budget,
            2026
        ]

        commands = {
            "Sequential": ["./build/quarantine_eval"],
            "OpenMP": ["./build/openmp_eval"],
            "Hybrid": MPI + ["./build/hybrid"]
        }

        command = commands[mode] + args

        if mode in ["OpenMP", "Hybrid"]:
            command.append("2")

        output, wall_time = execute(
            command + [prefix]
        )

        summary = read_csv(prefix + "_summary.csv")
        curve = read_csv(prefix + "_curve.csv")

        ranking = read_csv(
            prefix + "_ranking.csv",
            limit=10
        )

        if mode == "Sequential":

            simulation_time = sum(
                float(row["Seconds"])
                for row in summary
            )

        elif mode == "OpenMP":

            simulation_time = get_timing(
                output,
                "OpenMP Evaluation Wall Time"
            )

        else:

            simulation_time = get_timing(
                output,
                "Hybrid Evaluation Wall Time"
            )

    return {
        "dataset": dataset,
        "nodes": nodes,
        "workload": workload,
        "mode": mode,
        "runs": runs,
        "steps": steps,
        "probability": probability,
        "simulation_time": simulation_time,
        "training_time": training_time,
        "wall_time": wall_time,
        "total_wall_time": wall_time + training_time,
        "summary": summary,
        "curve": curve,
        "ranking": ranking,
        "output": training_output + "\n" + output,
        "prefix": prefix,
        "result_dir": str(folder)
    }
