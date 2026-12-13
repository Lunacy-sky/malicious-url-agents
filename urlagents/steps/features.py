"""Agent 3 - Feature Extraction: URL text -> numeric feature vector."""
# [PDF 2.3 Ajan 3] "Build the representation required by the chosen algorithm family (e.g., feature vectors ...).
#   Report the number and type of the extracted features."
# [TR] Denetimli öğrenme için temsil = her URL için 20 SAYISAL özellikten oluşan bir vektör (feature vector).
#   Tüm özellikler yalnızca URL METNİNDEN çıkarılır (sayfa indirilmez) -> hızlı ve hafif (lexical features).
# [TR] Araç: extract_url_features   Girdi: 2_train/2_test.parquet   Çıktı: 3_train/3_test.parquet
#
# [DEMO] "Yeni bir özellik ekle" isteği: build_features içine bir satır, ör.
#     f["n_colons"] = [u.count(":") for u in url]
#   Ajan 3-6 yeniden çalışmalı (yeni analiz başlatın). feature_count otomatik olarak 21 olur.
# [DEMO] "Yeni şüpheli kelime ekle": aşağıdaki SUSPICIOUS_WORDS listesine ekleyin.
# [DEMO] Rapora alan ekleme (Ajan 3), ör. ws.record sözlüğüne:
#     "longest_test_url": int(features["url_length"].max()),
#   (döngüden sonra 'features' test kısmının özellikleridir) + prompts.py -> must_report.
import math
from collections import Counter

import pandas as pd

STEP = "feature_extraction"
# [TR] Oltalama (phishing) URL'lerinde sık geçen kelimeler; kaç tanesinin geçtiği sayılır.
SUSPICIOUS_WORDS = ["login", "secure", "account", "update", "bank", "verify", "signin", "confirm"]
# [TR] Bilinen URL kısaltma servisleri: gerçek adresi gizlerler.
SHORTENERS = ["bit.ly", "goo.gl", "tinyurl.com", "t.co", "ow.ly", "is.gd", "buff.ly", "adf.ly",
              "bit.do", "cutt.ly", "tiny.cc", "tr.im", "x.co", "rebrand.ly"]
# [TR] Sayılan karakterler: özellik adı -> karakter (9 özellik).
COUNTED = {"n_dots": ".", "n_hyphens": "-", "n_at": "@", "n_question": "?", "n_equals": "=",
           "n_slashes": "/", "n_percent": "%", "n_ampersands": "&", "n_underscores": "_"}
SCHEME_FEATURES = ["has_scheme", "is_https"]      # [TR] yalnızca use_scheme_features=true iken (deney)


def entropy(text: str) -> float:
    """Shannon entropy in bits per character: high for random-looking strings."""
    # [TR] H = -Σ p(c)·log2 p(c). Rastgele görünen (otomatik üretilmiş) adreslerde yüksektir.
    n = len(text)
    return -sum(c / n * math.log2(c / n) for c in Counter(text).values()) if n else 0.0


def build_features(df: pd.DataFrame, use_scheme: bool) -> pd.DataFrame:
    # [TR] 20 özellik = 4 uzunluk + 2 (rakam, harf) + 9 karakter sayımı + IP mi + kısaltıcı mı
    #   + şüpheli kelime sayısı + alt alan adı sayısı + entropi.
    url = df["url"].astype("string[python]").astype(object)
    # [TR] URL'yi parçalara ayır: host (alan adı), path (yol), query (? sonrası).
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
    f["host_is_ip"] = is_ip.astype(int)                    # [TR] alan adı yerine IP adresi (şüpheli)
    f["is_shortener"] = host.isin(SHORTENERS).astype(int)
    f["n_suspicious_words"] = sum(lower.str.contains(w, regex=False).astype(int) for w in SUSPICIOUS_WORDS)
    f["n_subdomains"] = (host.str.count(r"\.") - 1).clip(lower=0).where(~is_ip, 0)
    f["entropy"] = [entropy(u) for u in url]
    if use_scheme:
        f["has_scheme"] = (df["scheme"] != "none").astype(int)
        f["is_https"] = (df["scheme"] == "https").astype(int)
    return f.astype("float32")                           # [TR] float32: bellek yarıya iner


def extract_url_features(ws, cfg, use_scheme_features=None) -> dict:
    # [TR] Aynı fonksiyon hem eğitim hem test kısmına uygulanır; özellikler kayıt başına hesaplandığı için
    #   testten eğitime bilgi sızmaz (ortalama/ölçekleme gibi veri genelinden öğrenilen bir adım yok).
    use_scheme = cfg["features"]["use_scheme_features"] if use_scheme_features is None else bool(use_scheme_features)
    for part in ("train", "test"):
        df = ws.load(f"2_{part}.parquet").reset_index(drop=True)
        features = build_features(df, use_scheme)
        ws.save(pd.concat([df[["url", "label", "y"]], features], axis=1), f"3_{part}.parquet")
        if part == "train":
            by_class = features.groupby(df["label"]).mean()
            n_train = len(features)
    key = ["url_length", "n_digits", "n_subdomains", "entropy"]
    # [TR] LLM'e yalnızca özet istatistik gider: özellik adları ve sınıf başına 4 özelliğin ortalaması (PDF 2.6).
    return ws.record(STEP, "extract_url_features", {
        "feature_count": features.shape[1], "feature_type": "numeric", "features": list(features.columns),
        "scheme_features_used": use_scheme, "train_records": n_train, "test_records": len(features),
        "train_mean_per_class": {c: {k: round(float(by_class.loc[c, k]), 2) for k in key} for c in by_class.index},
        "output_files": ["3_train.parquet", "3_test.parquet"]})


def feature_columns(df: pd.DataFrame) -> list[str]:
    # [TR] Modele giren sütunlar: URL metni, etiket ve yardımcı sütunlar HARİÇ her şey.
    return [c for c in df.columns if c not in ("url", "label", "y", "is_outlier", "reason")]
