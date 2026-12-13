"""Agent 5 - Algorithm Execution: train the three classifiers on the same data."""
# [PDF 2.3 Ajan 5] "Run the three algorithms of the chosen family on the prepared data.
#   Report the parameters and the execution time of each algorithm."
# [PDF 2.4] Üç algoritma, AYNI eğitim verisi ve AYNI test verisi (aynı koşullar):
#   Algoritma 1 - Baseline    : Gaussian Naive Bayes. Olasılıksal; özelliklerin sınıf içinde BAĞIMSIZ ve
#                               normal (Gauss) dağıldığını varsayar. Eğitim O(n·d). Parametre: var_smoothing.
#   Algoritma 2 - Alternative : Karar ağacı (CART). Bağımsızlık varsayımı yok, doğrusal olmayan, yorumlanabilir
#                               kurallar. Eğitim ~O(d·n·log n). Parametreler: max_depth, min_samples_leaf.
#   Algoritma 3 - Advanced    : Random Forest. Bootstrap örneklerle eğitilen T ağacın oylaması (bagging);
#                               her bölmede √d özelliğe bakar. Eğitim ~T × ağaç, paralel. Parametreler:
#                               n_estimators, max_depth. Daha doğru, ama daha çok zaman ve bellek.
# [TR] Girdi: 4_train.parquet (Ajan 4 kapalıysa 3_train.parquet) + 3_test.parquet
#   Çıktı: models/*.joblib, 5_pred_<algoritma>.parquet, 5_execution.json
#
# [DEMO] Parametre değiştirme: sohbetten "Set max_depth to 10 and run only the last two agents again." ->
#   tools.py -> train_models(max_depth=10) -> aşağıdaki train_models. Dosyadan: config.yaml -> algorithms.
# [DEMO] Rapora alan ekleme (Ajan 5), ör. ws.record sözlüğüne:
#     "total_train_seconds": round(sum(r["train_seconds"] for r in results.values()), 2),
#   + prompts.py -> TASK_AGENTS["algorithm_execution"]["must_report"] listesine "total_train_seconds".
# [DEMO] Başka bir algoritma: make_classifier'a bir dal + config.py -> ALGORITHMS + config.yaml + charts.py (ad, renk).
import json
import os
import subprocess
import sys

from ..config import ALGORITHMS, ROOT

STEP = "algorithm_execution"


def make_classifier(name: str, params: dict, seed: int):
    # [TR] config.yaml -> algorithms.<ad> altındaki her satır scikit-learn sınıfına **params ile aynen geçer.
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.tree import DecisionTreeClassifier
    if name == "naive_bayes":
        return GaussianNB(**params)                    # [TR] NB'de sınıf ağırlığı yok
    # [TR] Veri dengesiz (%66 benign). class_weight="balanced": az görülen sınıfın (temizlik sonrası malware ~%4) hatası daha
    #   ağır sayılır (ağırlık = n / (sınıf_sayısı * sınıftaki_kayıt)). Daha çok saldırı yakalanır, karşılığında
    #   daha çok yanlış alarm olur; güvenlikte kaçırılan saldırı daha pahalı olduğu için bunu seçtik.
    if name == "decision_tree":
        return DecisionTreeClassifier(**params, class_weight="balanced", random_state=seed)
    if name == "random_forest":
        # [TR] n_jobs=-1: ağaçlar tüm CPU çekirdeklerinde paralel eğitilir.
        return RandomForestClassifier(**params, class_weight="balanced", n_jobs=-1, random_state=seed)
    raise ValueError(f"Unknown algorithm {name}; choose from {ALGORITHMS}")


def train_models(ws, cfg, max_depth=None, min_samples_leaf=None, n_estimators=None, var_smoothing=None) -> dict:
    """Train all three. Each runs in its own process, so that its peak memory can be measured."""
    # [TR] Önce config.yaml'daki varsayılanlar alınır; sohbetten gelen değerler bunların üzerine yazılır.
    params = {name: dict(cfg["algorithms"][name]) for name in ALGORITHMS}
    if max_depth is not None:
        # [TR] Sohbetten gelen max_depth HEM karar ağacına HEM ormana uygulanır.
        params["decision_tree"]["max_depth"] = params["random_forest"]["max_depth"] = int(max_depth)
    if min_samples_leaf is not None:
        params["decision_tree"]["min_samples_leaf"] = int(min_samples_leaf)
    if n_estimators is not None:
        params["random_forest"]["n_estimators"] = int(n_estimators)
    if var_smoothing is not None:
        params["naive_bayes"]["var_smoothing"] = float(var_smoothing)

    results = {}
    for name in ALGORITHMS:
        # [TR] Her algoritma AYRI bir Python sürecinde eğitilir (train_worker.py). Böylece her birinin
        #   tepe bellek kullanımı (peak memory, PDF 2.4 "resource usage") diğerlerinden bağımsız ölçülür.
        job = {"algorithm": name, "params": params[name], "seed": cfg["data"]["random_seed"],
               "train": str(ws.path(ws.train_file())), "test": str(ws.path("3_test.parquet")),
               "model": str(ws.path(f"models/{name}.joblib")), "predictions": str(ws.path(f"5_pred_{name}.parquet"))}
        done = subprocess.run([sys.executable, "-m", "urlagents.steps.train_worker"], input=json.dumps(job),
                              capture_output=True, text=True, cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1"})
        if done.returncode != 0:
            raise RuntimeError(f"{name} failed: {done.stderr.strip().splitlines()[-1]}")
        # [TR] Sonuç: train_seconds, predict_seconds, peak_memory_mb, model_size_mb (train_worker.py yazar).
        results[name] = {"parameters": params[name], **json.loads(done.stdout.strip().splitlines()[-1])}
    ws.save_json(results, "5_execution.json")
    return ws.record(STEP, "train_models", {
        "train_records": next(iter(results.values()))["train_records"], "train_file": ws.train_file(),
        "algorithms": {n: {k: v for k, v in r.items() if k != "train_records"} for n, r in results.items()}})
