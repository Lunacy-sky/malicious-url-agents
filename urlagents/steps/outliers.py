"""Agent 4 - Outlier Detection on the training part. The test part stays untouched."""
# [PDF 2.3 Ajan 4] "Detect outliers or noise in the data with a stated method and handle them.
#   Report the method used and the number of outliers found."
# [TR] Yöntem: (1) Isolation Forest, tüm özellikler üzerinde + (2) URL uzunluğunda IQR kuralı. İkisinden
#   birinin işaretlediği kayıt aykırıdır. İki ayrı araç var, çünkü silme KULLANICI ONAYI ister (PDF 2.5):
#     detect_outliers : yalnızca İŞARETLER, hiçbir şey silmez -> ana ajan kullanıcıya "silelim mi?" diye sorar
#     remove_outliers : yalnızca kullanıcı "evet" dediyse çalışır (aşağıdaki PermissionError)
# [TR] Neden yalnızca EĞİTİM verisinde? Test verisi gerçek hayatı temsil eder; zor kayıtları ondan silmek
#   sonucu olduğundan iyi gösterirdi.
# [TR] Neden aykırı silmek en çok Naive Bayes'e yarar? NB her özellik için ortalama/varyans hesaplar,
#   birkaç çok uzun URL bunları bozar. Ağaçlar yalnızca "eşikten büyük mü?" diye bakar, uç değerden etkilenmez.
#
# [DEMO] Rapora alan ekleme (Ajan 4) - gerçek modelle denendi:
#   detect_outliers'daki ws.record sözlüğüne  "longest_url": int(df["url_length"].max()),
#   prompts.py -> TASK_AGENTS["outlier_detection"]["must_report"] listesine "longest_url".
#   outliers_percent zaten kaydediliyor: istenirse yalnızca adını must_report'a eklemek yeter.
# [DEMO] Parametre: "contamination=0.02" -> daha çok kayıt işaretlenir. Ajan 4, 5, 6 yeniden çalışmalı (yeni plan).
from sklearn.ensemble import IsolationForest

from .features import feature_columns

STEP = "outlier_detection"


def detect_outliers(ws, cfg, contamination=None, iqr_factor=None) -> dict:
    """Mark outliers with two rules. Nothing is deleted here."""
    contamination = float(contamination or cfg["outliers"]["contamination"])
    iqr_factor = float(iqr_factor or cfg["outliers"]["iqr_factor"])
    if not 0 < contamination <= 0.5:
        raise ValueError("contamination must be between 0 and 0.5, e.g. 0.01")
    df = ws.load("3_train.parquet")
    # [TR] Isolation Forest: rastgele bölmelerle kayıtları yalıtır; az bölmeyle yalıtılan kayıt "olağan dışı"dır.
    #   contamination = kayıtların ne kadarının aykırı sayılacağı (0.01 = %1).
    forest = IsolationForest(n_estimators=100, contamination=contamination, n_jobs=-1,
                             random_state=cfg["data"]["random_seed"])
    by_forest = forest.fit_predict(df[feature_columns(df)]) == -1        # [TR] -1 = aykırı
    # [TR] IQR kuralı: URL uzunluğu > Q3 + iqr_factor * (Q3 - Q1) ise aykırı (iqr_factor = 3 -> "aşırı uç").
    q1, q3 = df["url_length"].quantile([0.25, 0.75])
    limit = float(q3 + iqr_factor * (q3 - q1))
    by_length = (df["url_length"] > limit).to_numpy()
    df["is_outlier"] = by_forest | by_length

    ws.save(df, "4_flagged.parquet")                                   # [TR] işaretli kopya (silme için)
    ws.save(df.drop(columns="is_outlier"), "4_train.parquet")       # unchanged until the user approves
    ws.state["outlier_decision"] = None                               # [TR] yeni tespit -> yeni karar gerekir
    ws.facts(STEP).pop("remove_outliers", None)
    found = df[df["is_outlier"]]
    return ws.record(STEP, "detect_outliers", {
        "method": "Isolation Forest on all features, plus IQR rule on URL length",
        "contamination": contamination, "iqr_factor": iqr_factor, "url_length_limit": round(limit, 1),
        "train_records": len(df), "outliers_found": len(found),
        "outliers_percent": round(100 * len(found) / len(df), 2),
        "found_by_isolation_forest": int(by_forest.sum()), "found_by_url_length": int(by_length.sum()),
        "outliers_per_class": found["label"].value_counts().to_dict(), "removed": False})


def remove_outliers(ws, cfg) -> dict:
    """Delete the marked records. Refuses to run without the approval of the user."""
    # [TR] Son güvence: LLM ne derse desin, kullanıcı onayı (state.json -> outlier_decision) yoksa silme olmaz.
    #   Bir testte ana ajan "bul ve sil" dedi, ajan bu aracı onaysız çağırdı ve program her seferinde reddetti.
    if ws.state["outlier_decision"] != "remove":
        raise PermissionError("The user has not approved the removal of the outliers.")
    df = ws.load("4_flagged.parquet")
    kept = df[~df["is_outlier"]].drop(columns="is_outlier")
    ws.save(kept, "4_train.parquet")                                  # [TR] Ajan 5 bu dosyayla eğitir
    return ws.record(STEP, "remove_outliers", {
        "train_records_before": len(df), "outliers_removed": len(df) - len(kept),
        "train_records_after": len(kept), "output_file": "4_train.parquet"})
