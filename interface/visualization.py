import pandas as pd
import plotly.express as px

COLORS = ["#2563eb", "#f59e0b", "#16a34a", "#dc2626"]


def style_chart(fig):

    fig.update_layout(
        template="plotly_white",
        height=370,
        margin=dict(l=20, r=20, t=45, b=20),
        font=dict(family="Arial", size=13),
        legend_title_text=""
    )

    return fig


def infection_chart(result):

    df = pd.DataFrame(result["curve"])

    df["Step"] = pd.to_numeric(df["Step"])
    df["AverageInfected"] = pd.to_numeric(df["AverageInfected"])

    color = "Strategy" if "Strategy" in df.columns else None

    fig = px.line(
        df,
        x="Step",
        y="AverageInfected",
        color=color,
        markers=True,
        color_discrete_sequence=COLORS,
        labels={
            "Step": "Simulation Step",
            "AverageInfected": "Average Infected Hosts"
        },
        title="Infection Propagation"
    )

    return style_chart(fig)


def comparison_chart(result):

    df = pd.DataFrame(result["summary"])

    df["AverageInfected"] = pd.to_numeric(
        df["AverageInfected"]
    )

    if result["workload"] == "Quarantine":

        fig = px.bar(
            df,
            x="Strategy",
            y="AverageInfected",
            color="Strategy",
            color_discrete_sequence=COLORS,
            title="Quarantine Strategy Comparison",
            labels={
                "AverageInfected": "Average Infected Hosts"
            }
        )

    else:

        infected = float(df["AverageInfected"].iloc[0])

        data = pd.DataFrame({
            "State": ["Infected", "Not infected"],
            "Hosts": [
                infected,
                result["nodes"] - infected
            ]
        })

        fig = px.bar(
            data,
            x="State",
            y="Hosts",
            color="State",
            color_discrete_sequence=["#dc2626", "#16a34a"],
            title="Final Network State"
        )

    fig.update_layout(showlegend=False)

    return style_chart(fig)


def benchmark_chart():

    df = pd.read_csv(
        "results/benchmark_summary.csv"
    )

    fig = px.bar(
        df,
        x="Implementation",
        y="Speedup",
        color="Implementation",
        facet_col="Workload",
        text_auto=".2f",
        title="Saved Benchmark Speedup",
        color_discrete_sequence=COLORS
    )

    fig.update_layout(showlegend=False)

    return style_chart(fig)
