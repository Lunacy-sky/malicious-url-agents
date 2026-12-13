"""Agent 3 - Feature Extraction: URL text -> numeric feature vector."""
import math
from collections import Counter

import pandas as pd

STEP = "feature_extraction"
SUSPICIOUS_WORDS = ["login", "secure", "account", "update", "bank", "verify", "signin", "confirm"]
SHORTENERS = ["bit.ly", "goo.gl", "tinyurl.com", "t.co", "ow.ly", "is.gd", "buff.ly", "adf.ly",
              "bit.do", "cutt.ly", "tiny.cc", "tr.im", "x.co", "rebrand.ly"]
COUNTED = {"n_dots": ".", "n_hyphens": "-", "n_at": "@", "n_question": "?", "n_equals": "=",
           "n_slashes": "/", "n_percent": "%", "n_ampersands": "&", "n_underscores": "_"}
SCHEME_FEATURES = ["has_scheme", "is_https"]


def entropy(text: str) -> float:
    """Shannon entropy in bits per character: high for random-looking strings."""
    n = len(text)
    return -sum(c / n * math.log2(c / n) for c in Counter(text).values()) if n else 0.0


def build_features(df: pd.DataFrame, use_scheme: bool) -> pd.DataFrame:
    url = df["url"].astype("string[python]").astype(object)
    parts = df["url"].str.extract(r"^(?:[^/?#@]*@)?([^/?#:]*)(?::\d+)?([^?#]*)(?:\?([^#]*))?")
    host, path, query = (parts[i].fillna("") for i in range(3))
    lower = df["url"].str.lower()
    is_ip = host.str.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}")

    f = pd.DataFrame(index=df.index)
    f["url_length"] = df["url"].str.len()
    f["host_length"] = host.str.len()
    f["path_length"] = path.str.len()
    f["query_length"] = query.str.len()
    f["n_digits"] = df["url"].str.count(r"[0-9]")
    f["n_letters"] = df["url"].str.count(r"[A-Za-z]")
    for name, char in COUNTED.items():
        f[name] = [u.count(char) for u in url]
    f["host_is_ip"] = is_ip.astype(int)
    f["is_shortener"] = host.isin(SHORTENERS).astype(int)
    f["n_suspicious_words"] = sum(lower.str.contains(w, regex=False).astype(int) for w in SUSPICIOUS_WORDS)
    f["n_subdomains"] = (host.str.count(r"\.") - 1).clip(lower=0).where(~is_ip, 0)
    f["entropy"] = [entropy(u) for u in url]
    if use_scheme:
        f["has_scheme"] = (df["scheme"] != "none").astype(int)
        f["is_https"] = (df["scheme"] == "https").astype(int)
    return f.astype("float32")


def extract_url_features(ws, cfg, use_scheme_features=None) -> dict:
    use_scheme = cfg["features"]["use_scheme_features"] if use_scheme_features is None else bool(use_scheme_features)
    for part in ("train", "test"):
        df = ws.load(f"2_{part}.parquet").reset_index(drop=True)
        features = build_features(df, use_scheme)
        ws.save(pd.concat([df[["url", "label", "y"]], features], axis=1), f"3_{part}.parquet")
        if part == "train":
            by_class = features.groupby(df["label"]).mean()
            n_train = len(features)
    key = ["url_length", "n_digits", "n_subdomains", "entropy"]
    return ws.record(STEP, "extract_url_features", {
        "feature_count": features.shape[1], "feature_type": "numeric", "features": list(features.columns),
        "scheme_features_used": use_scheme, "train_records": n_train, "test_records": len(features),
        "train_mean_per_class": {c: {k: round(float(by_class.loc[c, k]), 2) for k in key} for c in by_class.index},
        "output_files": ["3_train.parquet", "3_test.parquet"]})


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ("url", "label", "y", "is_outlier", "reason")]
