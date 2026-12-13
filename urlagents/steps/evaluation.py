"""Agent 6 - Evaluation on the hold-out test part."""
from itertools import combinations

import numpy as np
from scipy.stats import binomtest, chi2
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from ..config import ALGORITHMS, LABELS
from .execution import make_classifier
from .features import feature_columns

STEP = "evaluation"


def mcnemar(y, pred_a, pred_b) -> dict:
    """Do two classifiers make a different number of errors on the same test records?"""
    only_a = int(((pred_a == y) & (pred_b != y)).sum())
    only_b = int(((pred_a != y) & (pred_b == y)).sum())
    n = only_a + only_b
    if n == 0:
        return {"only_first_correct": 0, "only_second_correct": 0, "statistic": 0.0, "p_value": 1.0}
    if n < 25:
        statistic, p = float(min(only_a, only_b)), float(binomtest(only_a, n, 0.5).pvalue)
    else:
        statistic = (abs(only_a - only_b) - 1) ** 2 / n          # chi-square with continuity correction
        p = float(chi2.sf(statistic, 1))
    return {"only_first_correct": only_a, "only_second_correct": only_b,
            "statistic": round(statistic, 2), "p_value": p}


def cross_validate(ws, cfg, params: dict, folds: int) -> dict:
    """Macro F1 over k folds of the training data: how much does the score vary?"""
    seed, limit = cfg["data"]["random_seed"], cfg["evaluation"]["cv_max_records"]
    df = ws.load(ws.train_file())
    if len(df) > limit:
        df, _ = train_test_split(df, train_size=limit, stratify=df["y"], random_state=seed)
    x, y = df[feature_columns(df)].to_numpy(), df["y"].to_numpy()
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    out = {"records": len(df), "folds": folds}
    for name in ALGORITHMS:
        scores = cross_val_score(make_classifier(name, params[name], seed), x, y, cv=splitter, scoring="f1_macro")
        out[name] = {"mean": round(float(scores.mean()), 4), "std": round(float(scores.std(ddof=1)), 4)}
    return out


def evaluate_models(ws, cfg, cv_folds=None) -> dict:
    execution = ws.load_json("5_execution.json")
    if execution is None:
        raise FileNotFoundError("No trained models in the workspace. Algorithm execution has to run first.")
    folds = cfg["evaluation"]["cv_folds"] if cv_folds is None else int(cv_folds)
    full, predictions = {"labels": LABELS, "algorithms": {}}, {}
    for name in ALGORITHMS:
        df = ws.load(f"5_pred_{name}.parquet")
        y, pred = df["y"].to_numpy(), df["predicted"].to_numpy()
        predictions[name] = pred
        codes = range(len(LABELS))
        p, r, f, n = precision_recall_fscore_support(y, pred, labels=codes, average=None, zero_division=0)
        full["algorithms"][name] = {
            "accuracy": round(float(accuracy_score(y, pred)), 4), "macro_precision": round(float(p.mean()), 4),
            "macro_recall": round(float(r.mean()), 4), "macro_f1": round(float(f.mean()), 4),
            "per_class": {LABELS[i]: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                                      "f1": round(float(f[i]), 4), "support": int(n[i])} for i in codes},
            "confusion_matrix": confusion_matrix(y, pred, labels=codes).tolist()}
    alpha = cfg["evaluation"]["alpha"]
    full["mcnemar"] = {f"{a} vs {b}": mcnemar(y, predictions[a], predictions[b])
                       for a, b in combinations(ALGORITHMS, 2)}
    for test in full["mcnemar"].values():
        test["significant"] = test["p_value"] < alpha
    if folds >= 2:
        full["cross_validation"] = cross_validate(ws, cfg, {n: execution[n]["parameters"] for n in ALGORITHMS}, folds)
    full["test_records"] = len(y)
    full["majority_class_accuracy"] = round(float(np.bincount(y).max() / len(y)), 4)
    ws.save_json(full, "6_evaluation.json")

    best = max(ALGORITHMS, key=lambda a: full["algorithms"][a]["macro_f1"])
    return ws.record(STEP, "evaluate_models", {
        "test_records": len(y), "majority_class_accuracy": full["majority_class_accuracy"],
        "scores": {n: {k: m[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")}
                   for n, m in full["algorithms"].items()},
        "f1_per_class": {n: {c: v["f1"] for c, v in m["per_class"].items()} for n, m in full["algorithms"].items()},
        "cross_validation_macro_f1": full.get("cross_validation"),
        "mcnemar_significant": {k: v["significant"] for k, v in full["mcnemar"].items()},
        "best_by_macro_f1": best, "output_file": "6_evaluation.json"})
