"""Agent 1 - Data Transformation: raw CSV -> clean, uniform table."""
import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import LABELS, ROOT

STEP = "data_transformation"


def load_csv(ws, cfg, sample_percent=None, file_path=None) -> dict:
    """Read the raw CSV; optionally keep a stratified sample."""
    percent = float(sample_percent or cfg["data"]["sample_percent"])
    if not 0 < percent <= 100:
        raise ValueError("sample_percent must be between 0 and 100")
    file_path = file_path or cfg["data"]["raw_file"]
    df = pd.read_csv(ROOT / file_path, encoding="utf-8", encoding_errors="replace", dtype=str)
    missing_columns = {"url", "type"} - set(df.columns)
    if missing_columns:
        raise ValueError(f"The file must have the columns url and type; missing: {sorted(missing_columns)}")
    in_file = len(df)
    if percent < 100:
        strata = df["type"].fillna("missing")
        df, _ = train_test_split(df, train_size=percent / 100, stratify=strata,
                                 random_state=cfg["data"]["random_seed"])
    ws.save(df[["url", "type"]], "1_loaded.parquet")
    return ws.record(STEP, "load_csv", {
        "file": file_path, "records_in_file": in_file, "sample_percent": percent,
        "records_loaded": len(df), "columns_before": df.shape[1]})


def normalize_urls(ws, cfg) -> dict:
    """Trim, lower-case the host, and move the scheme and the 'www.' prefix out of the URL text."""
    df = ws.load("1_loaded.parquet")
    url = df["url"].fillna("").str.strip()
    scheme = url.str.extract(r"(?i)^(https?)://", expand=False).str.lower().fillna("none")
    url = url.str.replace(r"(?i)^(?:https?://)+", "", regex=True)
    url = url.str.replace(r"(?i)^www\.", "", regex=True)
    host = url.str.extract(r"^([^/?#]*)", expand=False).fillna("")
    rest = url.str.replace(r"^[^/?#]*", "", regex=True)
    out = pd.DataFrame({"url": host.str.lower() + rest, "scheme": scheme,
                        "label": df["type"].fillna("").str.strip().str.lower()})
    ws.save(out, "1_normalized.parquet")
    return ws.record(STEP, "normalize_urls", {
        "records": len(out), "urls_with_scheme_removed": int((scheme != "none").sum()),
        "percent_with_scheme_per_class": {
            k: round(100 * float(v), 1) for k, v in (scheme != "none").groupby(out["label"]).mean().items()}})


def encode_labels(ws, cfg) -> dict:
    """Drop rows without a URL or with an unknown label; map the labels to integers."""
    df = ws.load("1_normalized.parquet")
    usable = (df["url"] != "") & df["label"].isin(LABELS)
    out = df[usable].copy()
    out["y"] = out["label"].map({name: i for i, name in enumerate(LABELS)}).astype("int8")
    ws.save(out, "1_transformed.parquet")
    return ws.record(STEP, "encode_labels", {
        "records_before": len(df), "records_after": len(out), "rows_dropped": int((~usable).sum()),
        "columns_after": out.shape[1], "class_counts": out["label"].value_counts().to_dict(),
        "output_file": "1_transformed.parquet"})
