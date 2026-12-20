import argparse
import secrets

from pathlib import Path

import gradio as gr
import pandas as pd

from controller import (
    ROOT,
    run_simulation,
    BASELINE_MODES,
    QUARANTINE_MODES
)

from visualization import (
    infection_chart,
    comparison_chart,
    benchmark_chart
)


CSS = """
.gradio-container {
    max-width: 1450px !important;
    margin: auto !important;
}

#hero {
    background: #0f172a;
    color: white;
    border-radius: 14px;
    padding: 25px 28px;
    margin-bottom: 14px;
}

#hero h1 {
    color: white;
    margin: 0;
    font-size: 36px;
}

#hero p {
    color: #cbd5e1;
    margin: 7px 0;
}

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    gap: 12px;
}

.kpi {
    background: #f8fafc;
    color: #0f172a;
    border: 1px solid #dbe3ef;
    border-radius: 12px;
    padding: 16px;
}

.kpi small {
    color: #475569;
}

.kpi h2 {
    color: #1d4ed8;
    font-size: 23px;
    margin: 7px 0 0;
}

#run-button {
    min-height: 48px;
    font-weight: bold;
}
"""


def metric_cards(result=None):

    if result is None:

        values = [
            ("Network Hosts", "—"),
            ("Simulation Time", "—"),
            ("Monte Carlo Runs", "—"),
            ("Total Execution", "—")
        ]

    else:

        values = [
            ("Network Hosts", f'{result["nodes"]:,}'),
            (
                "Simulation Time",
                f'{result["simulation_time"]:.4f} s'
            ),
            ("Monte Carlo Runs", str(result["runs"])),
            (
                "Total Execution",
                f'{result["total_wall_time"]:.4f} s'
            )
        ]

    cards = ""

    for label, value in values:

        cards += f"""
        <div class="kpi">
            <small>{label}</small>
            <h2>{value}</h2>
        </div>
        """

    return '<div class="kpi-grid">' + cards + '</div>'


def change_workload(workload):

    if workload == "Baseline":

        return (
            gr.update(
                choices=BASELINE_MODES,
                value="CUDA"
            ),
            gr.update(visible=False)
        )

    return (
        gr.update(
            choices=QUARANTINE_MODES,
            value="Hybrid"
        ),
        gr.update(visible=True)
    )


def run_ui(
    dataset,
    workload,
    mode,
    initial,
    probability,
    steps,
    runs,
    budget
):

    try:

        result = run_simulation(
            dataset,
            workload,
            mode,
            initial,
            probability,
            steps,
            runs,
            budget
        )

        summary = pd.DataFrame(result["summary"])
        ranking = pd.DataFrame(result["ranking"])

        folder = Path(result["result_dir"])

        summary_file = folder / "interface_summary.csv"

        summary.to_csv(summary_file, index=False)

        files = [str(summary_file)]

        for suffix in ["_curve.csv", "_ranking.csv", "_runs.csv"]:

            path = Path(result["prefix"] + suffix)

            if path.exists():
                files.append(str(path))

        status = (
            f'**Run completed successfully — {mode}**\n\n'
            f'Dataset: {dataset} | '
            f'Infection steps: {result["steps"]} | '
            f'Probability: {result["probability"]}%'
        )

        if workload == "Quarantine":
            status += (
                f'\n\nRisk training: '
                f'{result["training_time"]:.4f} seconds'
            )

        return (
            status,
            metric_cards(result),
            infection_chart(result),
            comparison_chart(result),
            summary,
            ranking,
            files,
            result["output"]
        )

    except Exception as exc:

        return (
            "**Simulation failed. Check execution log.**",
            metric_cards(),
            None,
            None,
            pd.DataFrame(),
            pd.DataFrame(),
            None,
            str(exc)
        )


def build_app():

    with gr.Blocks(
        theme=gr.themes.Soft(primary_hue="blue"),
        css=CSS,
        title="WormHunters"
    ) as app:

        gr.HTML("""
        <div id="hero">
            <h1>WormHunters</h1>
            <p>Parallel Network Infection and Quarantine Simulator</p>
            <p>OpenMP · MPI · CUDA · 1 Million Hosts</p>
        </div>
        """)

        with gr.Tab("Live Simulation"):

            with gr.Row():

                with gr.Column(scale=1, min_width=280):

                    gr.Markdown("### Simulation Configuration")

                    dataset = gr.Dropdown(
                        choices=["Facebook", "YouTube"],
                        value="YouTube",
                        label="Network Dataset"
                    )

                    workload = gr.Radio(
                        choices=["Baseline", "Quarantine"],
                        value="Baseline",
                        label="Simulation Workload"
                    )

                    mode = gr.Dropdown(
                        choices=BASELINE_MODES,
                        value="CUDA",
                        label="Execution Mode"
                    )

                    initial = gr.Slider(
                        1, 1000,
                        value=100,
                        step=1,
                        label="Initial Infected Hosts"
                    )

                    probability = gr.Slider(
                        0, 100,
                        value=30,
                        step=1,
                        label="Infection Probability (%)"
                    )

                    steps = gr.Slider(
                        1, 50,
                        value=20,
                        step=1,
                        label="Infection Steps"
                    )

                    runs = gr.Slider(
                        1, 100,
                        value=20,
                        step=1,
                        label="Monte Carlo Runs"
                    )

                    budget = gr.Slider(
                        0, 10,
                        value=1,
                        step=0.5,
                        visible=False,
                        label="Quarantine Budget (%)"
                    )

                    run_button = gr.Button(
                        "Run Simulation",
                        variant="primary",
                        elem_id="run-button"
                    )

                with gr.Column(scale=3):

                    status = gr.Markdown(
                        "Ready to execute simulation."
                    )

                    metrics = gr.HTML(metric_cards())

                    infection = gr.Plot()

                    comparison = gr.Plot()

                    gr.Markdown("### Simulation Results")

                    summary = gr.Dataframe(
                        interactive=False
                    )

                    gr.Markdown("### Top High-Risk Nodes")

                    gr.Markdown(
                        "Risk ranking is available for the "
                        "quarantine workload."
                    )

                    ranking = gr.Dataframe(
                        interactive=False
                    )

                    files = gr.File(
                        label="Download Result CSV Files",
                        file_count="multiple"
                    )

                    with gr.Accordion(
                        "Execution Log",
                        open=False
                    ):

                        logs = gr.Textbox(
                            lines=12,
                            interactive=False,
                            show_label=False
                        )

            workload.change(
                change_workload,
                inputs=[workload],
                outputs=[mode, budget]
            )

            dataset.change(
                lambda name: 10 if name == "Facebook" else 100,
                inputs=[dataset],
                outputs=[initial]
            )

            run_button.click(
                run_ui,
                inputs=[
                    dataset,
                    workload,
                    mode,
                    initial,
                    probability,
                    steps,
                    runs,
                    budget
                ],
                outputs=[
                    status,
                    metrics,
                    infection,
                    comparison,
                    summary,
                    ranking,
                    files,
                    logs
                ],
                concurrency_limit=1
            )

        with gr.Tab("Performance Benchmarks"):

            gr.Markdown(
                "### Previously Saved Benchmark Results\n"
                "These results are separate from the live simulation."
            )

            gr.Plot(value=benchmark_chart())

            gr.Dataframe(
                value=pd.read_csv(
                    ROOT / "results/benchmark_summary.csv"
                ),
                interactive=False
            )

        with gr.Tab("Project Overview"):

            gr.Markdown("""
## Project Architecture

1. SNAP network datasets
2. Compressed Sparse Row graph
3. Monte Carlo infection simulation
4. High-risk node ranking
5. Quarantine strategy evaluation
6. Parallel execution and benchmarking

| Technology | Purpose |
|---|---|
| OpenMP | Dynamic scheduling and quarantine evaluation |
| MPI | Graph partitioning and boundary communication |
| CUDA | GPU-accelerated infection computation |
| Hybrid | Combined OpenMP, MPI and CUDA |

The simulator uses an abstract graph-based infection model.
It does not execute an actual computer worm.
            """)

    return app


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--check", action="store_true")
    parser.add_argument("--share", action="store_true")

    args = parser.parse_args()

    app = build_app()

    if args.check:

        for workload, mode in [
            ("Baseline", "CUDA"),
            ("Quarantine", "Hybrid")
        ]:

            result = run_ui(
                "Facebook",
                workload,
                mode,
                10, 30, 4, 3, 1
            )

            assert result[0].startswith(
                "**Run completed"
            ), result[-1]

            assert result[2] is not None
            assert len(result[4]) > 0

            print(f"{mode} interface callback: PASSED")

        print("Frontend integration checks PASSED.")

    else:

        auth = None

        if args.share:

            password = secrets.token_urlsafe(12)

            auth = ("demo", password)

            print("\n===== INTERFACE LOGIN =====")
            print("Username: demo")
            print("Temporary password:", password)
            print("===========================")

        app.queue(
            max_size=4,
            default_concurrency_limit=1
        ).launch(
            share=args.share,
            auth=auth,
            allowed_paths=[
                str(ROOT / "build/interface_runs")
            ]
        )
