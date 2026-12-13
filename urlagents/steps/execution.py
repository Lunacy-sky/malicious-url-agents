"""Agent 5 - Algorithm Execution: train the three classifiers on the same data."""
import json
import os
import subprocess
import sys

from ..config import ALGORITHMS, ROOT

STEP = "algorithm_execution"


def make_classifier(name: str, params: dict, seed: int):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.tree import DecisionTreeClassifier
    if name == "naive_bayes":
        return GaussianNB(**params)
    if name == "decision_tree":
        return DecisionTreeClassifier(**params, class_weight="balanced", random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(**params, class_weight="balanced", n_jobs=-1, random_state=seed)
    raise ValueError(f"Unknown algorithm {name}; choose from {ALGORITHMS}")


def train_models(ws, cfg, max_depth=None, min_samples_leaf=None, n_estimators=None, var_smoothing=None) -> dict:
    """Train all three. Each runs in its own process, so that its peak memory can be measured."""
    params = {name: dict(cfg["algorithms"][name]) for name in ALGORITHMS}
    if max_depth is not None:
        params["decision_tree"]["max_depth"] = params["random_forest"]["max_depth"] = int(max_depth)
    if min_samples_leaf is not None:
        params["decision_tree"]["min_samples_leaf"] = int(min_samples_leaf)
    if n_estimators is not None:
        params["random_forest"]["n_estimators"] = int(n_estimators)
    if var_smoothing is not None:
        params["naive_bayes"]["var_smoothing"] = float(var_smoothing)

    results = {}
    for name in ALGORITHMS:
        job = {"algorithm": name, "params": params[name], "seed": cfg["data"]["random_seed"],
               "train": str(ws.path(ws.train_file())), "test": str(ws.path("3_test.parquet")),
               "model": str(ws.path(f"models/{name}.joblib")), "predictions": str(ws.path(f"5_pred_{name}.parquet"))}
        done = subprocess.run([sys.executable, "-m", "urlagents.steps.train_worker"], input=json.dumps(job),
                              capture_output=True, text=True, cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1"})
        if done.returncode != 0:
            raise RuntimeError(f"{name} failed: {done.stderr.strip().splitlines()[-1]}")
        results[name] = {"parameters": params[name], **json.loads(done.stdout.strip().splitlines()[-1])}
    ws.save_json(results, "5_execution.json")
    return ws.record(STEP, "train_models", {
        "train_records": next(iter(results.values()))["train_records"], "train_file": ws.train_file(),
        "algorithms": {n: {k: v for k, v in r.items() if k != "train_records"} for n, r in results.items()}})
