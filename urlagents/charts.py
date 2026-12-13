"""All charts (Plotly). The GUI shows them, experiments/make_plots.py saves them for the report."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import ALGORITHMS, LABELS

# [TR] Tüm grafikler (Plotly). Results & Analysis ekranı ve rapor için PNG üreten make_plots.py aynı fonksiyonları kullanır.
# [TR] Yeni bir algoritma eklenirse adı NAMES'e, rengi COLORS'a yazılmalı.
NAMES = {"naive_bayes": "Naive Bayes", "decision_tree": "Decision tree", "random_forest": "Random forest"}
# Fixed colours per algorithm, distinguishable for colour-blind readers
COLORS = {"naive_bayes": "#257de0", "decision_tree": "#f47230", "random_forest": "#00b894"}
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
BLUES = [[0, "#f4f8fd"], [0.5, "#8fbcf0"], [1, "#1c5fae"]]


def style(fig: go.Figure, title: str, height=380, **layout) -> go.Figure:
    fig.update_layout(
        title={"text": title, "font": {"size": 15, "color": INK}, "x": 0, "xref": "paper", "y": 0.97, "yanchor": "top"},
        height=height, font={"family": "Segoe UI, Arial", "size": 12, "color": MUTED},
        plot_bgcolor="white", paper_bgcolor="white", margin={"l": 60, "r": 30, "t": 78, "b": 50},
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom", "font": {"color": INK}},
        barcornerradius=3, hoverlabel={"bgcolor": "white"}, **layout)
    fig.update_xaxes(showgrid=False, linecolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def bars(values: dict[str, float], title: str, unit="", log=False) -> go.Figure:
    """One measure, one bar per category."""
    items = sorted(values.items(), key=lambda kv: kv[1])
    fig = go.Figure(go.Bar(y=[k for k, _ in items], x=[v for _, v in items], orientation="h", marker_color=BLUE,
                           text=[f"{v:,.4g}{unit}" if v < 1000 else f"{v:,.0f}{unit}" for _, v in items],
                           textposition="outside", cliponaxis=False, textfont={"color": INK}, width=0.6,
                           hovertemplate="%{y}: %{x:,}" + unit + "<extra></extra>"))
    style(fig, title, height=110 + 42 * len(items))
    fig.update_layout(margin={"l": 110, "r": 80, "t": 50, "b": 30})
    fig.update_xaxes(type="log" if log else "linear", showticklabels=False)
    return fig


def algorithm_bars(scores: dict[str, dict], columns: dict[str, str], title: str, y_max=1.0, y_title="Score") -> go.Figure:
    """Grouped bars: scores[algorithm][column], one group per column."""
    fig = go.Figure()
    for a in ALGORITHMS:
        y = [scores[a][c] for c in columns]
        fig.add_bar(name=NAMES[a], x=list(columns.values()), y=y, marker_color=COLORS[a],
                    text=[f"{v:.2f}" for v in y], textposition="outside", textfont={"color": INK, "size": 11},
                    hovertemplate="%{x}<br>%{y:.4f}<extra>" + NAMES[a] + "</extra>")
    style(fig, title, bargap=0.25, bargroupgap=0.08)
    fig.update_yaxes(range=[0, y_max * 1.08], title=y_title)
    return fig


def confusion(matrices: dict[str, list]) -> go.Figure:
    """One matrix per algorithm. Colour = share of the true class, text = number of records."""
    fig = make_subplots(1, len(matrices), subplot_titles=[NAMES[a] for a in matrices], horizontal_spacing=0.05,
                        shared_yaxes=True)
    for i, matrix in enumerate(matrices.values(), 1):
        m = np.array(matrix)
        share = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
        fig.add_heatmap(z=share, x=LABELS, y=LABELS, colorscale=BLUES, zmin=0, zmax=1, xgap=2, ygap=2,
                        showscale=False, row=1, col=i, customdata=m, hovertemplate=
                        "true: %{y}<br>predicted: %{x}<br>%{customdata:,} records (%{z:.1%})<extra></extra>")
        for r in range(len(LABELS)):
            for c in range(len(LABELS)):
                fig.add_annotation(x=LABELS[c], y=LABELS[r], text=f"{share[r, c]:.0%}<br>{m[r, c]:,}", showarrow=False,
                                   font={"size": 10, "color": "white" if share[r, c] > 0.6 else INK}, row=1, col=i)
    style(fig, "Confusion matrices on the test data (rows: true class, columns: predicted class)", height=390)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def lines(df: pd.DataFrame, x: str, y: str, title: str, x_title: str, y_title: str, log_y=False) -> go.Figure:
    """One line per algorithm over a parameter or a dataset size."""
    fig = go.Figure()
    for a in [a for a in ALGORITHMS if a in set(df["algorithm"])]:
        part = df[df["algorithm"] == a].sort_values(x)
        fig.add_scatter(x=part[x], y=part[y], name=NAMES[a], mode="lines+markers", line={"color": COLORS[a], "width": 2},
                        marker={"size": 8, "line": {"color": "white", "width": 1.5}},
                        hovertemplate=f"{x_title}: %{{x:,}}<br>{y_title}: %{{y:.4g}}<extra>{NAMES[a]}</extra>")
    style(fig, title, hovermode="closest", showlegend=True)
    ticks = sorted(df[x].unique())
    fig.update_xaxes(title=x_title, tickvals=ticks, ticktext=[f"{t / 1000:.0f}k" if t >= 1000 else f"{t:g}" for t in ticks])
    fig.update_yaxes(title=y_title, type="log" if log_y else "linear", rangemode="normal" if log_y else "tozero")
    if log_y:
        fig.update_yaxes(dtick=1)
    return fig


def before_after(df: pd.DataFrame, setting: str, order: list[str], title: str, y="macro_f1") -> go.Figure:
    """Macro F1 of every algorithm under two settings, e.g. with and without outlier removal."""
    fig = go.Figure()
    for value, color in zip(order, ("#b9c2cc", BLUE)):
        part = df[df[setting] == value].set_index("algorithm").loc[ALGORITHMS]
        fig.add_bar(name=value, x=[NAMES[a] for a in ALGORITHMS], y=part[y], marker_color=color,
                    text=[f"{v:.3f}" for v in part[y]], textposition="outside", textfont={"color": INK},
                    hovertemplate="%{x}: %{y:.4f}<extra>" + value + "</extra>")
    style(fig, title, bargap=0.4, bargroupgap=0.08)
    fig.update_yaxes(range=[0, 1.08], title="Macro F1")
    return fig


def histogram_per_class(df: pd.DataFrame, column: str, title: str, upper: float | None = None) -> go.Figure:
    """Small multiples: the distribution of one number in every class, on a common axis."""
    upper = upper or float(df[column].quantile(0.99)) or 1.0
    edges = np.linspace(min(0.0, float(df[column].min())), upper, 41)
    fig = make_subplots(1, len(LABELS), subplot_titles=LABELS, shared_yaxes=True, horizontal_spacing=0.02)
    for i, label in enumerate(LABELS, 1):
        counts, _ = np.histogram(df.loc[df["label"] == label, column], bins=edges)
        share = counts / max(counts.sum(), 1)
        fig.add_bar(x=(edges[:-1] + edges[1:]) / 2, y=share, marker_color=BLUE, showlegend=False, row=1, col=i,
                    hovertemplate="around %{x:.3g}: %{y:.1%}<extra>" + label + "</extra>")
    style(fig, title, height=290, bargap=0.05)
    fig.update_layout(barcornerradius=0)
    fig.update_yaxes(tickformat=".0%")
    fig.update_yaxes(title="Share of the class", col=1)
    return fig


def step_bars(df: pd.DataFrame, title: str) -> go.Figure:
    """Seconds of every workflow step for every dataset size."""
    fig = go.Figure()
    sizes = sorted(df["percent"].unique())
    shades = ["#cfe0f5", "#8fbcf0", "#257de0"]
    for percent, color in zip(sizes[-3:] if len(sizes) == 3 else [sizes[0], sizes[-2], sizes[-1]], shades):
        part = df[df["percent"] == percent]
        fig.add_bar(name=f"{percent:g}% of the data", x=[s.replace("_", " ") for s in part["step"]], y=part["seconds"],
                    marker_color=color, text=[f"{v:.0f}" if v >= 10 else f"{v:.1f}" for v in part["seconds"]],
                    textposition="outside", textfont={"color": INK, "size": 11},
                    hovertemplate="%{x}: %{y:.1f} s<extra></extra>")
    style(fig, title, bargap=0.25, bargroupgap=0.06)
    fig.update_yaxes(title="Seconds")
    return fig


def agent_bars(df: pd.DataFrame, percent: float) -> go.Figure:
    """Where the time of every agent goes: waiting for the LLM or running tools."""
    part = df[(df["percent"] == percent) & (df["agent"] != "whole run")].iloc[::-1]
    names = [a.removesuffix("_agent").replace("_", " ") for a in part["agent"]]
    fig = go.Figure()
    for column, name, color in (("llm_seconds", "Language model", BLUE), ("tool_seconds", "Tools", "#f47230")):
        fig.add_bar(y=names, x=part[column], name=name, orientation="h", marker_color=color, width=0.6,
                    hovertemplate="%{y}: %{x:.1f} s<extra>" + name + "</extra>")
    for name, calls, total in zip(names, part["llm_calls"], part["llm_seconds"] + part["tool_seconds"]):
        fig.add_annotation(y=name, x=total, text=f"{total:.0f} s, {calls:.0f} LLM calls", showarrow=False,
                           xanchor="left", xshift=6, font={"color": INK, "size": 11})
    style(fig, f"Time and LLM calls per agent ({percent:g}% of the data)", barmode="stack")
    fig.update_layout(margin={"l": 140, "r": 120})
    fig.update_xaxes(title="Seconds", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False)
    return fig


def experiment_figures(data: dict[str, pd.DataFrame]) -> dict[str, go.Figure]:
    """The charts of the performance experiments, from the CSV files in experiments/results."""
    size, f1 = data["dataset_size"], "Macro F1"
    agents = data.get("agent_times")
    extra = {} if agents is None else {f"agent_times_{p:g}": agent_bars(agents, p) for p in sorted(agents["percent"].unique())}
    return extra | {
        "f1_by_size": lines(size, "train_records", "macro_f1", "Quality for different dataset sizes", "Training records", f1),
        "time_by_size": lines(size, "train_records", "train_seconds", "Training time for different dataset sizes (log scale)",
                              "Training records", "Seconds", log_y=True),
        "memory_by_size": lines(size, "train_records", "peak_memory_mb", "Additional memory during training",
                                "Training records", "MB"),
        "step_times": step_bars(data["step_times"], "Tool time of every task for three dataset sizes"),
        "f1_by_depth": lines(data["max_depth"], "max_depth", "macro_f1", "Effect of the tree depth", "max_depth", f1),
        "f1_by_trees": lines(data["n_estimators"], "n_estimators", "macro_f1", "Effect of the number of trees",
                             "n_estimators", f1),
        "outlier_removal": before_after(data["outlier_removal"], "outliers", ["kept", "removed"],
                                        "Effect of removing the outliers from the training data"),
        "scheme_features": before_after(data["scheme_features"], "scheme_features", ["not used", "used"],
                                        "Effect of the http/https features (collection artefact)")}
