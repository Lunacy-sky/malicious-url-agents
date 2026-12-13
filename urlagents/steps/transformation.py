"""Agent 1 - Data Transformation: raw CSV -> clean, uniform table."""
# [PDF 2.3 Ajan 1] "Load the raw dataset and convert it into a clean, uniform table (types, encodings, formats,
#   missing values). Report the number of records and features before and after the transformation."
# [TR] Araçlar: load_csv -> normalize_urls -> encode_labels (bu sırayla; session.py sırayı zorlar).
# [TR] Girdi: data/raw/malicious_phish.csv   Çıktı: workspace/1_transformed.parquet
# [TR] Burada LLM YOK: düz pandas kodu. LLM'e yalnızca ws.record(...) ile kaydedilen küçük sözlük gider.
#
# [DEMO] Rapora alan ekleme (Ajan 1): ilgili ws.record(...) sözlüğüne yeni anahtar ekle, ör. load_csv'de:
#     "different_urls": int(df["url"].nunique()),
#   sonra prompts.py -> TASK_AGENTS["data_transformation"]["must_report"] listesine "different_urls" yaz.
#   Not: tam sayı için int(...), ondalık için round(float(...), 4) kullanın (pandas türleri JSON'a çevrilemez).
import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import LABELS, ROOT

STEP = "data_transformation"


def load_csv(ws, cfg, sample_percent=None, file_path=None) -> dict:
    """Read the raw CSV; optionally keep a stratified sample."""
    # [TR] sample_percent verilmezse config.yaml'daki değer (100) kullanılır. "%10 ile çalıştır" -> 10.
    percent = float(sample_percent or cfg["data"]["sample_percent"])
    if not 0 < percent <= 100:
        raise ValueError("sample_percent must be between 0 and 100")
    file_path = file_path or cfg["data"]["raw_file"]
    # [TR] Her şey metin (str) olarak okunur; bozuk karakterler hata vermek yerine değiştirilir (encoding).
    df = pd.read_csv(ROOT / file_path, encoding="utf-8", encoding_errors="replace", dtype=str)
    missing_columns = {"url", "type"} - set(df.columns)
    if missing_columns:
        raise ValueError(f"The file must have the columns url and type; missing: {sorted(missing_columns)}")
    in_file = len(df)
    if percent < 100:
        # [TR] Tabakalı (stratified) örneklem: %10'luk örnekte de sınıf oranları tüm veridekiyle aynı kalır.
        #   PDF 4'teki %10 / %50 / %100 ölçeklenebilirlik deneyleri bu parametreyle yapılır.
        strata = df["type"].fillna("missing")
        df, _ = train_test_split(df, train_size=percent / 100, stratify=strata,
                                 random_state=cfg["data"]["random_seed"])
    ws.save(df[["url", "type"]], "1_loaded.parquet")
    # [TR] ws.record = aracın SONUCU. Hem state.json'a yazılır hem LLM'e JSON olarak döner.
    #   Rapordaki sayılar bu sözlükle karşılaştırılır (number_check.py).
    return ws.record(STEP, "load_csv", {
        "file": file_path, "records_in_file": in_file, "sample_percent": percent,
        "records_loaded": len(df), "columns_before": df.shape[1]})


def normalize_urls(ws, cfg) -> dict:
    """Trim, lower-case the host, and move the scheme and the 'www.' prefix out of the URL text."""
    # [TR] Neden http:// çıkarılıyor? Ham veride defacement URL'lerinin %100'ünde, benign'lerin yalnızca %8'inde
    #   'http://' var. Bu, verinin nasıl toplandığının izi; sayfanın zararlı olup olmadığı değil. Model bunu
    #   "kopya" olarak kullanırdı (data leakage). Önek ayrı 'scheme' sütununda saklanır; kullanılıp
    #   kullanılmayacağına config.yaml -> features.use_scheme_features karar verir (varsayılan: kullanma).
    df = ws.load("1_loaded.parquet")
    url = df["url"].fillna("").str.strip()                               # [TR] baştaki/sondaki boşluklar
    scheme = url.str.extract(r"(?i)^(https?)://", expand=False).str.lower().fillna("none")
    url = url.str.replace(r"(?i)^(?:https?://)+", "", regex=True)        # [TR] http:// veya https:// öneki
    url = url.str.replace(r"(?i)^www\.", "", regex=True)                 # [TR] www. öneki
    host = url.str.extract(r"^([^/?#]*)", expand=False).fillna("")
    rest = url.str.replace(r"^[^/?#]*", "", regex=True)
    # [TR] Yalnızca host küçük harfe çevrilir (alan adları büyük/küçük harf duyarsız; yol kısmı duyarlı olabilir).
    out = pd.DataFrame({"url": host.str.lower() + rest, "scheme": scheme,
                        "label": df["type"].fillna("").str.strip().str.lower()})
    ws.save(out, "1_normalized.parquet")
    return ws.record(STEP, "normalize_urls", {
        "records": len(out), "urls_with_scheme_removed": int((scheme != "none").sum()),
        "percent_with_scheme_per_class": {
            k: round(100 * float(v), 1) for k, v in (scheme != "none").groupby(out["label"]).mean().items()}})


def encode_labels(ws, cfg) -> dict:
    """Drop rows without a URL or with an unknown label; map the labels to integers."""
    # [TR] Eksik değerler: URL'si boş veya etiketi bilinen 4 sınıftan biri olmayan satırlar atılır.
    # [TR] Etiket kodlaması: benign=0, defacement=1, malware=2, phishing=3 (sıra config.py -> LABELS).
    df = ws.load("1_normalized.parquet")
    usable = (df["url"] != "") & df["label"].isin(LABELS)
    out = df[usable].copy()
    out["y"] = out["label"].map({name: i for i, name in enumerate(LABELS)}).astype("int8")
    ws.save(out, "1_transformed.parquet")
    return ws.record(STEP, "encode_labels", {
        "records_before": len(df), "records_after": len(out), "rows_dropped": int((~usable).sum()),
        "columns_after": out.shape[1], "class_counts": out["label"].value_counts().to_dict(),
        "output_file": "1_transformed.parquet"})
