"""Trains one classifier in a separate process: python -m urlagents.steps.train_worker < job.json

A fresh process per algorithm gives a clean peak-memory reading for each of them.
"""
# [TR] Ajan 5'in yardımcısı. execution.py her algoritma için bu dosyayı AYRI bir süreçte çalıştırır.
# [PDF 2.4] "Record execution time, resource usage" + [PDF 4] "Memory usage and scalability":
#   train_seconds  : model.fit süresi          predict_seconds : test kümesinde tahmin süresi
#   peak_memory_mb : eğitim sırasında sürecin belleğindeki en yüksek ARTIŞ (2 ms'de bir ölçülür)
#   model_size_mb  : kaydedilen modelin diskteki boyutu
# [TR] Sonuçlar stdout'a tek satır JSON olarak yazılır; execution.py bu satırı okur.
import json
import sys
import threading
import time
from pathlib import Path

import joblib
import pandas as pd
import psutil

from .execution import make_classifier
from .features import feature_columns


class PeakMemory:
    """Samples the memory of this process while a block runs; .mb = peak minus start."""

    def __enter__(self):
        self.process, self.running = psutil.Process(), True
        self.start = self.peak = self.process.memory_info().rss
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def _sample(self):
        while self.running:
            self.peak = max(self.peak, self.process.memory_info().rss)
            time.sleep(0.002)

    def __exit__(self, *_):
        self.running = False
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.mb = (self.peak - self.start) / 2**20


def main():
    job = json.load(sys.stdin)
    train = pd.read_parquet(job["train"])
    test = pd.read_parquet(job["test"])
    columns = feature_columns(train)
    x, y, x_test = train[columns].to_numpy(), train["y"].to_numpy(), test[columns].to_numpy()
    del train
    model = make_classifier(job["algorithm"], job["params"], job["seed"])

    with PeakMemory() as memory:
        start = time.perf_counter()
        model.fit(x, y)
        train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    predicted = model.predict(x_test)
    predict_seconds = time.perf_counter() - start

    joblib.dump({"model": model, "columns": columns}, job["model"], compress=3)
    pd.DataFrame({"y": test["y"], "predicted": predicted}).to_parquet(job["predictions"], index=False)
    print(json.dumps({"train_records": len(y), "train_seconds": round(train_seconds, 3),
                      "predict_seconds": round(predict_seconds, 3), "peak_memory_mb": round(memory.mb, 1),
                      "model_size_mb": round(Path(job["model"]).stat().st_size / 2**20, 2)}))


if __name__ == "__main__":
    main()
