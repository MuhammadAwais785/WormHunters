import os
import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

os.chdir(Path(__file__).resolve().parents[1])

Path("results/figures").mkdir(exist_ok=True)

def read_csv(filename):
    with open(filename) as f:
        return list(csv.DictReader(f))

def save(name):

    plt.tight_layout()

    plt.savefig(
        f"results/figures/{name}.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

# Graph 1: Monte Carlo infection propagation

data = read_csv("results/mc_large_curve.csv")

plt.figure(figsize=(9,5))

plt.plot(
    [int(r["Step"]) for r in data],
    [float(r["AverageInfected"]) for r in data],
    marker="o",
    color="#2563eb"
)

plt.title("Monte Carlo Worm Propagation")
plt.xlabel("Infection Step")
plt.ylabel("Average Infected Hosts")
plt.grid(alpha=0.25)

save("infection_propagation")

# Graph 2: Quarantine strategy comparison

data = read_csv("results/hybrid_large_summary.csv")

colors = ["#dc2626", "#f59e0b", "#2563eb", "#16a34a"]

plt.figure(figsize=(9,5))

bars = plt.bar(
    [r["Strategy"] for r in data],
    [float(r["AverageInfected"]) for r in data],
    color=colors
)

plt.bar_label(
    bars,
    labels=[
        f'{float(r["AverageInfected"]):,.0f}'
        for r in data
    ],
    padding=3
)

plt.ylim(0, 1100000)
plt.title("Quarantine Strategy Comparison — 1 Million Hosts")
plt.ylabel("Average Infected Hosts")

save("quarantine_comparison")

# Graph 3: Infection curves with quarantine

data = read_csv("results/hybrid_large_curve.csv")

plt.figure(figsize=(10,6))

for strategy in dict.fromkeys(r["Strategy"] for r in data):

    rows = [r for r in data if r["Strategy"] == strategy]

    plt.plot(
        [int(r["Step"]) for r in rows],
        [float(r["AverageInfected"]) for r in rows],
        label=strategy,
        marker="o",
        markersize=3
    )

plt.title("Infection Propagation Under Quarantine Strategies")
plt.xlabel("Infection Step")
plt.ylabel("Average Infected Hosts")
plt.legend()
plt.grid(alpha=0.25)

save("quarantine_curves")

# Graphs 4 and 5: Performance and speedup

data = read_csv("results/benchmark_summary.csv")

for metric, title, filename, ylabel in [

    ("MedianSeconds", "Median Execution Time",
     "execution_time", "Seconds"),

    ("Speedup", "Parallel Speedup",
     "speedup", "Speedup (x)")

]:

    fig, axes = plt.subplots(1, 2, figsize=(12,5))

    for ax, group in zip(axes, ["Baseline", "Quarantine"]):

        rows = [r for r in data if r["Workload"] == group]

        values = [float(r[metric]) for r in rows]

        bars = ax.bar(
            [r["Implementation"] for r in rows],
            values,
            color=["#64748b", "#2563eb", "#16a34a"]
        )

        ax.bar_label(bars, fmt="%.2f", padding=3)

        ax.set_ylim(0, max(values) * 1.2)

        ax.set_title(group + " Workload")
        ax.set_ylabel(ylabel)

    fig.suptitle(title)

    save(filename)

# Graph 6: High-risk nodes

ranking = read_csv("results/hybrid_large_ranking.csv")[:10]

plt.figure(figsize=(10,6))

labels = [
    f'Node {r["NodeID"]} ({float(r["RiskPercent"]):.0f}% risk)'
    for r in ranking
]

plt.barh(
    labels[::-1],
    [int(r["Degree"]) for r in ranking][::-1],
    color="#dc2626"
)

plt.title("Top 10 High-Risk Nodes")
plt.xlabel("Number of Connections")

save("high_risk_nodes")

print("All 6 result graphs generated successfully.")
