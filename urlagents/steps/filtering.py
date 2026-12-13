"""Agent 2 - Data Filtering: remove unusable records, then set the test part aside."""
# [PDF 2.3 Ajan 2] "Remove invalid, duplicate and irrelevant records. Where the chosen family requires it,
#   set aside a test (hold-out) part of the data; report the sizes."  -> denetimli öğrenme: hold-out GEREKLİ.
# [TR] Araçlar: remove_invalid -> remove_duplicates -> split_train_test
# [TR] Girdi: 1_transformed.parquet   Çıktı: 2_train.parquet, 2_test.parquet
#
# [DEMO] Rapora alan ekleme (Ajan 2), ör. remove_invalid'de:
#     "invalid_percent": round(100 * float((~valid).mean()), 2),
#   sonra prompts.py -> TASK_AGENTS["data_filtering"]["must_report"] listesine "invalid_percent" yaz.
#   test_size zaten kaydediliyor: istenirse yalnızca adını must_report'a eklemek yeter.
from sklearn.model_selection import train_test_split

STEP = "data_filtering"
# host name or IPv4 address, at least one dot, optional user part and port
# [TR] Geçerli host: en az bir nokta içeren alan adı veya IP. ~4.000 kayıt geçersiz (çoğu başında ' karakteri olan).
VALID_HOST = r"^(?:[^/?#@\s]*@)?[a-z0-9_\-]+(?:\.[a-z0-9_\-]+)+\.?(?::\d+)?(?:[/?#]|$)"


def remove_invalid(ws, cfg) -> dict:
    """Drop URLs whose host cannot be a real host name or IP address."""
    df = ws.load("1_transformed.parquet")
    valid = df["url"].str.contains(VALID_HOST, regex=True)
    ws.save(df[valid], "2_valid.parquet")
    return ws.record(STEP, "remove_invalid", {
        "records_before": len(df), "invalid_removed": int((~valid).sum()), "records_after": int(valid.sum())})


def remove_duplicates(ws, cfg) -> dict:
    """Drop repeated URLs, and every URL that appears with two different labels."""
    # [TR] İki tür temizlik: (1) aynı URL iki farklı etiketle geçiyorsa (çelişkili) TÜM kopyaları atılır,
    #   çünkü hangisinin doğru olduğu bilinemez; (2) tutarlı tekrarlardan yalnızca biri tutulur.
    #   Tekrarlar kalsaydı aynı URL hem eğitimde hem testte olabilir, skor olduğundan iyi görünürdü.
    df = ws.load("2_valid.parquet")
    conflicting = df.groupby("url")["y"].transform("nunique") > 1
    consistent = df[~conflicting]
    unique = consistent.drop_duplicates("url")
    ws.save(unique, "2_unique.parquet")
    return ws.record(STEP, "remove_duplicates", {
        "records_before": len(df), "conflicting_label_rows_removed": int(conflicting.sum()),
        "duplicates_removed": len(consistent) - len(unique), "records_after": len(unique)})


def split_train_test(ws, cfg, test_size=None) -> dict:
    """Stratified hold-out split with a fixed seed. The test part is never used for training."""
    # [TR] Hold-out bölme: %80 eğitim / %20 test (config.yaml -> data.test_size).
    #   stratify=y -> her sınıfın oranı eğitimde ve testte aynı (ör. malware her ikisinde de ~%3,8).
    #   random_state sabit -> her çalıştırmada aynı bölme, algoritmalar AYNI test verisinde karşılaştırılır (PDF 2.4).
    test_size = float(test_size or cfg["data"]["test_size"])
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1, e.g. 0.2")
    df = ws.load("2_unique.parquet")
    train, test = train_test_split(df, test_size=test_size, stratify=df["y"],
                                   random_state=cfg["data"]["random_seed"])
    ws.save(train, "2_train.parquet")
    ws.save(test, "2_test.parquet")
    return ws.record(STEP, "split_train_test", {
        "test_size": test_size, "train_records": len(train), "test_records": len(test),
        "train_per_class": train["label"].value_counts().to_dict(),
        "test_per_class": test["label"].value_counts().to_dict(),
        "output_files": ["2_train.parquet", "2_test.parquet"]})
