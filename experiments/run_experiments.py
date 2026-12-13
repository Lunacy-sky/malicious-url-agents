"""Performance experiments without the LLM (Section 4 of the assignment).

    python experiments/run_experiments.py            all experiments, full dataset (some minutes)
    python experiments/run_experiments.py --max 10   quick check on at most 10% of the data

Writes one CSV per experiment to experiments/results. Make the charts with make_plots.py.
"""
# [PDF 4] Performans analizi -> bu betikteki karşılığı (sonuçlar experiments/results/*.csv):
#   "Execution time of each task agent and of each algorithm for different dataset sizes" -> dataset_size, step_times
#   "Quality measures of each algorithm"                         -> dataset_size, confusion_matrices, cross_validation
#   "Effect of the main parameter of the family"                 -> max_depth, n_estimators
#   "Effect of the outlier detection step: with and without it"  -> outlier_removal
#   "Memory usage and scalability characteristics"               -> dataset_size (peak_memory_mb, model_size_mb)
#   "Statistical significance testing"                           -> mcnemar, cross_validation
#   (ek) http/https özelliklerinin etkisi (data leakage deneyi)    -> scheme_features
#   "Number of LLM calls and time spent by each agent"            -> AYRI betik: run_agent_times.py (gerçek LLM ile)
# [TR] Bu betik LLM KULLANMAZ: ajanların çağırdığı araç fonksiyonlarının aynısını doğrudan çalıştırır
#   (scripts/run_pipeline.py). Böylece deneyler hızlı ve tekrarlanabilir olur.
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.run_pipeline import run_pipeline
from urlagents.config import ALGORITHMS, LABELS, load_config
from urlagents.steps import evaluation, execution, features, outliers
from urlagents.workspace import Workspace

OUT = ROOT / "experiments" / "results"


def result_rows(ws, **setting) -> list[dict]:
    """One row per algorithm: the setting, the scores and the costs of the last run."""
    scores, costs = ws.load_json("6_evaluation.json"), ws.load_json("5_execution.json")
    rows = []
    for name in ALGORITHMS:
        s, c = scores["algorithms"][name], costs[name]
        rows.append({**setting, "algorithm": name, "train_records": c["train_records"],
                     "test_records": scores["test_records"],
                     **{k: s[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")},
                     **{f"f1_{label}": s["per_class"][label]["f1"] for label in LABELS},
                     **{k: c[k] for k in ("train_seconds", "predict_seconds", "peak_memory_mb", "model_size_mb")}})
    return rows


def write(rows: list[dict], name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    print(f"-- {name}.csv written", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max", type=float, default=100, help="largest share of the data in percent")
    limit = parser.parse_args().max
    cfg, ws = load_config(), Workspace("experiments/workspace")

    # 1. Dataset size: time of every step, time, memory and scores of every algorithm
    sizes, steps = [], []
    for percent in [p * limit / 100 for p in (10, 25, 50, 100)]:
        seconds = run_pipeline(ws, cfg, percent)
        records = ws.facts("data_transformation")["load_csv"]["records_loaded"]
        sizes += result_rows(ws, percent=percent, records=records)
        steps += [{"percent": percent, "records": records, "step": s, "seconds": t} for s, t in seconds.items()]
        print(percent, seconds, flush=True)
    write(sizes, "dataset_size")
    write(steps, "step_times")

    # The last run used the largest size; it also gives the cross-validation, the significance tests and the facts.
    full = ws.load_json("6_evaluation.json")
    write([{"algorithm": a, **full["cross_validation"][a]} for a in ALGORITHMS], "cross_validation")
    write([{"pair": pair, **test} for pair, test in full["mcnemar"].items()], "mcnemar")
    write([{"algorithm": a, "true_class": LABELS[i], **dict(zip(LABELS, row))} for a in ALGORITHMS
           for i, row in enumerate(full["algorithms"][a]["confusion_matrix"])], "confusion_matrices")
    ws.save_json(ws.state["facts"], "../results/facts_full_run.json")
    with_removal = result_rows(ws, outliers="removed")

    # 2. Main parameter: depth of the trees, then number of trees
    depth, trees = [], []
    for max_depth in (5, 10, 15, 20, 30, 40):
        execution.train_models(ws, cfg, max_depth=max_depth)
        evaluation.evaluate_models(ws, cfg, cv_folds=0)
        depth += [r for r in result_rows(ws, max_depth=max_depth) if r["algorithm"] != "naive_bayes"]
        print("max_depth", max_depth, flush=True)
    write(depth, "max_depth")
    for n in (10, 25, 50, 100, 200):
        execution.train_models(ws, cfg, n_estimators=n)
        evaluation.evaluate_models(ws, cfg, cv_folds=0)
        trees += [r for r in result_rows(ws, n_estimators=n) if r["algorithm"] == "random_forest"]
        print("n_estimators", n, flush=True)
    write(trees, "n_estimators")

    # 3. With and without outlier removal (same test data)
    outliers.detect_outliers(ws, cfg)
    execution.train_models(ws, cfg)
    evaluation.evaluate_models(ws, cfg, cv_folds=0)
    write(with_removal + result_rows(ws, outliers="kept"), "outlier_removal")

    # 4. With and without the http/https features (the collection artefact described in config.yaml)
    features.extract_url_features(ws, cfg, use_scheme_features=True)
    outliers.detect_outliers(ws, cfg)
    ws.state["outlier_decision"] = "remove"
    outliers.remove_outliers(ws, cfg)
    ws.set_status("outlier_detection", "done")       # agent 5 reads the output of agent 4 only when it is up to date
    execution.train_models(ws, cfg)
    evaluation.evaluate_models(ws, cfg, cv_folds=0)
    without = [{"scheme_features": "not used", **{k: v for k, v in r.items() if k != "outliers"}} for r in with_removal]
    write(without + result_rows(ws, scheme_features="used"), "scheme_features")


if __name__ == "__main__":
    main()
