"""Saves the charts of the experiments as PNG files for the report:  python experiments/make_plots.py"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from urlagents import charts
from urlagents.config import ALGORITHMS

RESULTS, OUT = ROOT / "experiments" / "results", ROOT / "experiments" / "plots"


def main():
    OUT.mkdir(exist_ok=True)
    data = {f.stem: pd.read_csv(f) for f in RESULTS.glob("*.csv")}
    figures = charts.experiment_figures(data)
    matrix = data["confusion_matrices"]
    figures["confusion_matrices"] = charts.confusion(
        {a: matrix[matrix["algorithm"] == a].drop(columns=["algorithm", "true_class"]).values.tolist() for a in ALGORITHMS})
    for name, figure in figures.items():
        wide = name == "confusion_matrices"
        figure.write_image(OUT / f"{name}.png", width=1100 if wide else 720, height=400, scale=2)
        print(f"plots/{name}.png")


if __name__ == "__main__":
    main()
