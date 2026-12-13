"""Runs the six steps without any agent or LLM. Useful to check the tools on their own.

    python scripts/run_pipeline.py --percent 10 [--keep-outliers]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from urlagents.config import load_config
from urlagents.steps import evaluation, execution, features, filtering, outliers, transformation
from urlagents.workspace import STEPS, Workspace


def run_pipeline(ws, cfg, percent=None, remove=True, skip_outliers=False, use_scheme=None, train_args=None, cv=None):
    """Returns the seconds each step needed."""
    ws.reset()

    def outlier_step():
        outliers.detect_outliers(ws, cfg)
        if remove:
            ws.state["outlier_decision"] = "remove"
            outliers.remove_outliers(ws, cfg)

    plan = {
        "data_transformation": lambda: (transformation.load_csv(ws, cfg, percent),
                                        transformation.normalize_urls(ws, cfg), transformation.encode_labels(ws, cfg)),
        "data_filtering": lambda: (filtering.remove_invalid(ws, cfg), filtering.remove_duplicates(ws, cfg),
                                   filtering.split_train_test(ws, cfg)),
        "feature_extraction": lambda: features.extract_url_features(ws, cfg, use_scheme),
        "outlier_detection": outlier_step,
        "algorithm_execution": lambda: execution.train_models(ws, cfg, **(train_args or {})),
        "evaluation": lambda: evaluation.evaluate_models(ws, cfg, cv)}
    seconds = {}
    for step in STEPS:
        if step == "outlier_detection" and skip_outliers:
            continue
        start = time.perf_counter()
        plan[step]()
        seconds[step] = round(time.perf_counter() - start, 2)
        ws.set_status(step, "done")
    return seconds


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--percent", type=float, default=10)
    parser.add_argument("--keep-outliers", action="store_true")
    parser.add_argument("--scheme", action="store_true", help="include the scheme features")
    args = parser.parse_args()
    cfg = load_config()
    ws = Workspace("workspace_pipeline")
    seconds = run_pipeline(ws, cfg, args.percent, not args.keep_outliers, use_scheme=args.scheme)
    print(json.dumps(ws.state["facts"], indent=1))
    print("seconds per step:", seconds)
